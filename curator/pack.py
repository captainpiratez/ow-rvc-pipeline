"""
Stage 1c: Apply Review Decisions, Deduplicate, LUFS-Normalize, Analyze F0, and Pack Training Reels.
Usage:
    uv run python pack.py --hero Kiriko --work "e:\Datasets\_work\Kiriko" --out "e:\Datasets\_out"
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import parselmouth
import pyloudnorm as pyln
import soundfile as sf
from tqdm import tqdm

TARGET_SR = 48000
TARGET_LUFS = -18.0
PEAK_CEILING_LINEAR = 10.0 ** (-1.0 / 20.0)  # -1.0 dBTP (~0.89125)
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def hz_to_note(hz: float) -> str:
    if not hz or hz <= 0 or math.isnan(hz):
        return "N/A"
    midi = int(round(69 + 12 * math.log2(hz / 440.0)))
    octave = (midi // 12) - 1
    return f"{NOTE_NAMES[midi % 12]}{octave}"


def normalize_lufs(x: np.ndarray, meter: pyln.Meter, target_lufs: float = TARGET_LUFS) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - np.mean(x)
    if len(x) >= int(0.45 * TARGET_SR):
        try:
            loudness = meter.integrated_loudness(x)
            if math.isfinite(loudness) and loudness > -60.0:
                gain_db = target_lufs - loudness
                gain_db = max(-18.0, min(18.0, gain_db))
                x = x * (10.0 ** (gain_db / 20.0))
        except Exception:
            pass
    else:
        rms = float(np.sqrt(np.mean(x ** 2)))
        if rms > 1e-6:
            target_rms = 10.0 ** ((target_lufs - 3.0) / 20.0)
            x = x * min(8.0, target_rms / rms)

    peak = float(np.max(np.abs(x)))
    if peak > PEAK_CEILING_LINEAR:
        x = x * (PEAK_CEILING_LINEAR / peak)
    return x.astype(np.float32)


def extract_f0_values(x: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=55.0, pitch_ceiling=900.0)
    vals = pitch.selected_array["frequency"]
    return vals[vals > 0]


def norm_subtitle_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def quality_rank(row: dict) -> float:
    ec = float(row["ecapa_sim"]) if row.get("ecapa_sim") not in ("", "nan", None) else 0.7
    ut = float(row["utmos"]) if row.get("utmos") not in ("", "nan", None) else 3.5
    rv = float(row["reverb_delta_db"]) if row.get("reverb_delta_db") not in ("", "nan", None) else 0.0
    if math.isnan(ec): ec = 0.7
    if math.isnan(ut): ut = 3.5
    if math.isnan(rv): rv = 0.0
    return (ec * 2.0) + (ut / 5.0) - (rv / 12.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1c: Pack curated dataset into Applio-ready .zip")
    parser.add_argument("--hero", required=True)
    parser.add_argument("--work", required=True, help="Path to _work/<Hero> directory")
    parser.add_argument("--out", required=True, help="Output directory for curated reels and .zip")
    parser.add_argument("--include-review", action="store_true", help="If no decisions.json, also include REVIEW clips")
    parser.add_argument("--max-dup-takes", type=int, default=2, help="Max identical-subtitle takes to keep")
    parser.add_argument("--max-minutes", type=float, default=25.0, help="Soft duration cap in minutes")
    parser.add_argument("--reel-target-sec", type=float, default=38.0, help="Target duration per packed .wav reel")
    parser.add_argument("--pad-ms", type=float, default=300.0, help="Silence gap between utterances in ms")
    parser.add_argument("--target-lufs", type=float, default=TARGET_LUFS)
    args = parser.parse_args()

    work_dir = Path(args.work)
    out_root = Path(args.out)
    hero_out = out_root / args.hero
    reels_dir = hero_out / "wavs"
    reels_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = work_dir / "manifest.csv"
    decisions_path = work_dir / "decisions.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.csv not found in {work_dir}")

    rows = list(csv.DictReader(open(manifest_path, "r", encoding="utf-8")))
    decisions = {}
    if decisions_path.exists():
        decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
        print(f"Loaded manual review decisions from {decisions_path} ({len(decisions)} entries)")
    else:
        print("No decisions.json found — using automated triage decisions.")

    # Step 1: Select kept rows
    selected = []
    rejected_reasons: dict[str, int] = defaultdict(int)
    for r in rows:
        cid = r["clip_id"]
        orig_dec = r["decision"]
        if cid in decisions:
            final_dec = decisions[cid]
            reason = r["reason"] if final_dec == orig_dec else f"manual_{final_dec.lower()}"
        else:
            if orig_dec == "KEEP" or (orig_dec == "REVIEW" and args.include_review):
                final_dec = "KEEP"
                reason = r["reason"]
            else:
                final_dec = "REJECT"
                reason = r["reason"]

        if final_dec == "KEEP":
            wav_path = r.get("dry_wav") or r.get("stage2_wav")
            if wav_path and Path(wav_path).exists():
                selected.append((r, Path(wav_path)))
            else:
                rejected_reasons["missing_wav"] += 1
        else:
            rejected_reasons[reason] += 1

    # Step 2: Deduplicate identical subtitles (keep top-ranked takes)
    by_text: dict[str, list[tuple[dict, Path]]] = defaultdict(list)
    for item in selected:
        key = norm_subtitle_key(item[0].get("raw_subtitle", "")) or item[0]["clip_id"]
        by_text[key].append(item)

    deduped: list[tuple[dict, Path]] = []
    dup_dropped = 0
    for key, items in by_text.items():
        items.sort(key=lambda it: (it[0].get("is_protected") == "True", quality_rank(it[0])), reverse=True)
        deduped.extend(items[: args.max_dup_takes])
        dup_dropped += max(0, len(items) - args.max_dup_takes)

    if dup_dropped:
        rejected_reasons["duplicate_take"] += dup_dropped

    # Step 3: Soft cap at max_minutes (prioritizing protected + highest quality)
    total_est_s = sum(float(r["trimmed_dur_s"]) for r, _ in deduped)
    if total_est_s > args.max_minutes * 60.0:
        deduped.sort(key=lambda it: (it[0].get("is_protected") == "True", quality_rank(it[0])), reverse=True)
        capped = []
        acc = 0.0
        for it in deduped:
            d = float(it[0]["trimmed_dur_s"])
            if acc + d <= args.max_minutes * 60.0 or it[0].get("is_protected") == "True":
                capped.append(it)
                acc += d
            else:
                rejected_reasons["duration_cap"] += 1
        deduped = capped

    # Deterministic shuffle so skins & registers are evenly distributed across reels
    rng = random.Random(42)
    rng.shuffle(deduped)

    # Step 4: Normalize LUFS, extract F0 stats, and pack into ~35-45s reels
    meter = pyln.Meter(TARGET_SR)
    pad = np.zeros(int(TARGET_SR * args.pad_ms / 1000.0), dtype=np.float32)

    # Clear old reels
    for old in reels_dir.glob("*.wav"):
        old.unlink()

    all_f0: list[np.ndarray] = []
    skin_counts: dict[str, int] = defaultdict(int)
    skin_durs: dict[str, float] = defaultdict(float)

    current_chunks: list[np.ndarray] = []
    current_samples = 0
    reel_idx = 1
    reel_paths: list[Path] = []
    total_speech_s = 0.0

    def flush_reel():
        nonlocal current_chunks, current_samples, reel_idx
        if not current_chunks:
            return
        reel_audio = np.concatenate(current_chunks)
        rpath = reels_dir / f"{args.hero}_reel_{reel_idx:03d}.wav"
        sf.write(str(rpath), reel_audio, TARGET_SR, subtype="PCM_16")
        reel_paths.append(rpath)
        reel_idx += 1
        current_chunks = []
        current_samples = 0

    print(f"Normalizing & packing {len(deduped)} clips for [{args.hero}]...")
    for r, wav_path in tqdm(deduped, desc="Normalize + F0 + Pack"):
        x, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        x = normalize_lufs(x, meter, args.target_lufs)

        f0 = extract_f0_values(x, sr)
        if len(f0) > 0:
            all_f0.append(f0)

        dur = len(x) / TARGET_SR
        total_speech_s += dur
        skin_counts[r["skin"]] += 1
        skin_durs[r["skin"]] += dur

        if current_chunks:
            current_chunks.append(pad)
            current_samples += len(pad)
        current_chunks.append(x)
        current_samples += len(x)

        if current_samples / TARGET_SR >= args.reel_target_sec:
            flush_reel()

    flush_reel()

    # Aggregate F0 stats
    if all_f0:
        f0_cat = np.concatenate(all_f0)
        f0_stats = {
            "p05_hz": round(float(np.percentile(f0_cat, 5)), 1),
            "p05_note": hz_to_note(float(np.percentile(f0_cat, 5))),
            "median_hz": round(float(np.median(f0_cat)), 1),
            "median_note": hz_to_note(float(np.median(f0_cat))),
            "mean_hz": round(float(np.mean(f0_cat)), 1),
            "p95_hz": round(float(np.percentile(f0_cat, 95)), 1),
            "p95_note": hz_to_note(float(np.percentile(f0_cat, 95))),
        }
    else:
        f0_stats = {}

    # Zip the reels for Colab upload
    zip_path = out_root / f"{args.hero}_curated.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rp in reel_paths:
            zf.write(rp, arcname=rp.name)

    zip_mb = round(zip_path.stat().st_size / (1024 * 1024), 2)

    report = {
        "hero": args.hero,
        "total_raw_files": len(rows),
        "kept_clips": len(deduped),
        "rejected_clips": len(rows) - len(deduped),
        "total_speech_min": round(total_speech_s / 60.0, 2),
        "num_reels": len(reel_paths),
        "sample_rate": TARGET_SR,
        "target_lufs": args.target_lufs,
        "zip_path": str(zip_path),
        "zip_size_mb": zip_mb,
        "by_skin": {
            sk: {"clips": skin_counts[sk], "minutes": round(skin_durs[sk] / 60.0, 2)}
            for sk in sorted(skin_counts)
        },
        "f0_pitch_distribution": f0_stats,
        "rejection_breakdown": dict(sorted(rejected_reasons.items(), key=lambda kv: -kv[1])),
    }

    (hero_out / "curation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# {args.hero} — Curated RVC Dataset Report",
        "",
        f"- **Kept Clips:** `{report['kept_clips']}` / `{report['total_raw_files']}`",
        f"- **Curated Speech Duration:** **`{report['total_speech_min']} min`** packed into `{report['num_reels']}` × 48kHz mono WAV reels",
        f"- **Loudness:** `{args.target_lufs} LUFS`, `-1.0 dBTP` ceiling",
        f"- **Pitch (F0) Range:** `{f0_stats.get('p05_hz')} Hz ({f0_stats.get('p05_note')})` — median **`{f0_stats.get('median_hz')} Hz ({f0_stats.get('median_note')})`** — `{f0_stats.get('p95_hz')} Hz ({f0_stats.get('p95_note')})`",
        f"- **Upload Archive:** `{zip_path.name}` (`{zip_mb} MB`)",
        "",
        "## Kept by Skin",
    ]
    for sk, info in report["by_skin"].items():
        md.append(f"- **{sk}:** {info['clips']} clips ({info['minutes']} min)")
    md.append("")
    md.append("## Rejection Breakdown")
    for k, v in report["rejection_breakdown"].items():
        md.append(f"- `{k}`: {v}")

    (hero_out / "curation_report.md").write_text("\n".join(md), encoding="utf-8")

    print("\n================ PACK SUMMARY ================")
    print(f"Hero             : {args.hero}")
    print(f"Kept clips       : {report['kept_clips']} / {report['total_raw_files']}")
    print(f"Curated duration : {report['total_speech_min']} min ({report['num_reels']} reels)")
    print(f"F0 pitch range   : {f0_stats.get('p05_hz')} Hz ({f0_stats.get('p05_note')}) .. median {f0_stats.get('median_hz')} Hz ({f0_stats.get('median_note')}) .. {f0_stats.get('p95_hz')} Hz ({f0_stats.get('p95_note')})")
    print(f"Upload zip ready : {zip_path} ({zip_mb} MB)")
    print("==============================================")


if __name__ == "__main__":
    main()
