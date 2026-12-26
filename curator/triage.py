"""
Stage 1: Automated Overwatch .ogg Dataset Triage & Dry-Vocal Cleanup
Runs locally on NVIDIA GPU (RTX 2070 SUPER 8GB+) in a uv Python 3.12 environment.

Gates:
  1. Metadata & Overwatch stimulus category / subtitle filter
  2. Decode (48kHz mono), DC removal, 70Hz HPF, clipping/RMS check, Silero VAD trim
  3. SpeechBrain ECAPA-TDNN speaker identity + UTMOS22 cleanliness scoring
  4. BS-RoFormer Dereverb (dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt) + reverb delta guard
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

TARGET_SR = 48000
VAD_SR = 16000
DEREVERB_MODEL = "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"

# Known non-speech / combat-grunt Overwatch stimulus categories
JUNK_CATEGORY_KEYWORDS = (
    "Death",
    "Pain",
    "LowHealthBreath",
    "(Melee)",
    "JumpEnd",
    "Jumping",
    "Cough",
    "Knockdown",
    "Stagger",
    "Scream",
    "Electrocuted",
    "DamageOverTime",
    "Unwell",
    "(Laugh)",
)

# Clean Default-skin dialogue categories used to auto-build the hero's speaker centroid
ANCHOR_CATEGORY_KEYWORDS = (
    "MatchTalk",
    "MatchStartTalk",
    "HeroSelect",
    "Voicelines",
    "Elimination",
    "Respawn",
)

# Categories with real singing or special high-value content (never auto-rejected by neural gates; routed to REVIEW instead)
PROTECTED_CATEGORY_KEYWORDS = ("Karaoke",)

# Single-word non-verbal exclamations that occasionally appear inside normal dialogue folders
INTERJECTION_WORDS = {
    "ugh", "hm", "hmm", "hmmm", "hmph", "ow", "agh", "ah", "ahh", "ahhh",
    "ha", "hah", "haha", "hahaha", "whoa", "woah", "oh", "eh", "uh", "uhh",
    "huh", "oof", "tsk", "phew", "shh", "meh", "ouch", "argh", "grr", "yay",
}

PAREN_ONLY_RE = re.compile(r"^\s*\([^)]+\)\s*$")
LANG_PREFIX_RE = re.compile(r"^\s*\(([^)]+)\)\s+(.+)$")


@dataclass
class ClipRecord:
    clip_id: str
    rel_path: str
    abs_path: str
    hero: str
    skin: str
    category: str
    is_default_skin: bool
    is_protected: bool
    raw_subtitle: str
    language_tag: str
    clean_text: str
    raw_dur_s: float = 0.0
    voiced_dur_s: float = 0.0
    trimmed_dur_s: float = 0.0
    rms_db: float = -100.0
    peak_db: float = -100.0
    ecapa_sim: float = float("nan")
    utmos: float = float("nan")
    reverb_delta_db: float = float("nan")
    decision: str = "KEEP"  # KEEP, REVIEW, REJECT
    reason: str = "ok"
    review_bucket: str = ""  # borderline_ecapa, borderline_utmos, borderline_reverb, sanity_check
    stage2_wav: str = ""
    dry_wav: str = ""


def parse_metadata(ogg_path: Path, root: Path, hero: str, flat_layout: bool = False) -> ClipRecord:
    rel = ogg_path.relative_to(root)
    parts = rel.parts
    if flat_layout:
        skin = "Default"
        category = "/".join(parts[:-1]) if len(parts) >= 2 else ""
    else:
        skin = parts[0] if len(parts) >= 2 else "Default"
        category = parts[1] if len(parts) >= 3 else ""
    stem = ogg_path.stem

    if "-" in stem:
        file_id, raw_sub = stem.split("-", 1)
    else:
        file_id, raw_sub = stem, ""

    raw_sub = raw_sub.strip()
    lang_tag = ""
    clean_text = raw_sub
    m = LANG_PREFIX_RE.match(raw_sub)
    if m:
        lang_tag = m.group(1).strip()
        clean_text = m.group(2).strip()

    safe_skin = re.sub(r"[^A-Za-z0-9]+", "_", skin).strip("_")
    clip_id = f"{safe_skin}_{file_id}"

    return ClipRecord(
        clip_id=clip_id,
        rel_path=str(rel).replace("\\", "/"),
        abs_path=str(ogg_path),
        hero=hero,
        skin=skin,
        category=category,
        is_default_skin=(skin.lower() == "default"),
        is_protected=any(k.lower() in category.lower() for k in PROTECTED_CATEGORY_KEYWORDS),
        raw_subtitle=raw_sub,
        language_tag=lang_tag,
        clean_text=clean_text,
    )


def gate1_metadata(rec: ClipRecord) -> None:
    top_cat = rec.category.split("/", 1)[0].lower() if rec.category else ""
    if any(k.lower() in rec.category.lower() for k in JUNK_CATEGORY_KEYWORDS) or top_cat == "melee":
        rec.decision = "REJECT"
        rec.reason = "junk_category"
        return
    if not rec.raw_subtitle:
        rec.decision = "REJECT"
        rec.reason = "no_subtitle"
        return
    if PAREN_ONLY_RE.match(rec.raw_subtitle):
        rec.decision = "REJECT"
        rec.reason = "non_verbal_paren"
        return
    norm_word = re.sub(r"[^a-zA-Z]+", "", rec.clean_text).lower()
    if norm_word in INTERJECTION_WORDS and len(rec.clean_text.split()) <= 1:
        rec.decision = "REJECT"
        rec.reason = "interjection"
        return


def load_audio_mono_48k(path: Path) -> np.ndarray:
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        # Fallback to ffmpeg decode
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-ac", "1", "-ar", str(TARGET_SR), "-f", "f32le", "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, check=True)
        return np.frombuffer(res.stdout, dtype=np.float32).copy()

    mono = data.mean(axis=1).astype(np.float32)
    if sr != TARGET_SR:
        t = torch.from_numpy(mono).unsqueeze(0)
        mono = torchaudio.functional.resample(t, sr, TARGET_SR).squeeze(0).numpy()
    return mono


def highpass_70hz(x: np.ndarray, sr: int = TARGET_SR, cutoff_hz: float = 70.0) -> np.ndarray:
    x = x - float(np.mean(x))
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def is_clipped(x: np.ndarray) -> bool:
    abs_x = np.abs(x)
    clipped_mask = abs_x >= 0.99
    if float(np.mean(clipped_mask)) > 0.003:
        return True
    # Check for >= 6 consecutive flat-top samples
    if np.any(clipped_mask):
        padded = np.concatenate(([0], clipped_mask.astype(np.int8), [0]))
        diffs = np.diff(padded)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        if len(starts) > 0 and int(np.max(ends - starts)) >= 6:
            return True
    return False


def apply_fade(x: np.ndarray, sr: int = TARGET_SR, fade_ms: float = 5.0) -> np.ndarray:
    n = min(int(sr * fade_ms / 1000.0), len(x) // 4)
    if n <= 1:
        return x
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out = x.copy()
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def run_gate2_dsp_vad(
    records: list[ClipRecord],
    stage2_dir: Path,
    min_raw_s: float = 0.70,
    min_voiced_s: float = 0.55,
    min_rms_db: float = -42.0,
    hpf_hz: float = 70.0,
) -> None:
    from silero_vad import get_speech_timestamps, load_silero_vad

    stage2_dir.mkdir(parents=True, exist_ok=True)
    vad_model = load_silero_vad()

    candidates = [r for r in records if r.decision == "KEEP"]
    print(f"\n[Gate 2] Decoding, DSP sanitizing, and Silero VAD trimming ({len(candidates)} files)...")

    for rec in tqdm(candidates, desc="Gate 2 (DSP+VAD)"):
        x = load_audio_mono_48k(Path(rec.abs_path))
        rec.raw_dur_s = len(x) / TARGET_SR

        if rec.raw_dur_s < min_raw_s and not rec.is_protected:
            rec.decision = "REJECT"
            rec.reason = "too_short_raw"
            continue

        x = highpass_70hz(x, TARGET_SR, cutoff_hz=hpf_hz)
        rec.peak_db = float(20.0 * math.log10(max(float(np.max(np.abs(x))), 1e-8)))

        if is_clipped(x) and not rec.is_protected:
            rec.decision = "REJECT"
            rec.reason = "clipped"
            continue

        # Run Silero VAD at 16kHz
        x_16k = torchaudio.functional.resample(
            torch.from_numpy(x).unsqueeze(0), TARGET_SR, VAD_SR
        ).squeeze(0)
        ts = get_speech_timestamps(x_16k, vad_model, sampling_rate=VAD_SR, threshold=0.35)

        if not ts:
            if rec.is_protected:
                start_48k, end_48k = 0, len(x)
                rec.voiced_dur_s = rec.raw_dur_s
            else:
                rec.decision = "REJECT"
                rec.reason = "no_speech_vad"
                continue
        else:
            voiced_samples_16k = sum(seg["end"] - seg["start"] for seg in ts)
            rec.voiced_dur_s = voiced_samples_16k / VAD_SR
            if rec.voiced_dur_s < min_voiced_s and not rec.is_protected:
                rec.decision = "REJECT"
                rec.reason = "too_short_voiced"
                continue

            pad_48k = int(0.10 * TARGET_SR)
            start_48k = max(0, int(ts[0]["start"] * (TARGET_SR / VAD_SR)) - pad_48k)
            end_48k = min(len(x), int(ts[-1]["end"] * (TARGET_SR / VAD_SR)) + pad_48k)

        trimmed = apply_fade(x[start_48k:end_48k], TARGET_SR, fade_ms=5.0)
        rec.trimmed_dur_s = len(trimmed) / TARGET_SR
        rms = float(np.sqrt(np.mean(trimmed ** 2)))
        rec.rms_db = float(20.0 * math.log10(max(rms, 1e-8)))

        if rec.rms_db < min_rms_db and not rec.is_protected:
            rec.decision = "REJECT"
            rec.reason = "too_quiet"
            continue

        out_wav = stage2_dir / f"{rec.clip_id}.wav"
        sf.write(str(out_wav), trimmed, TARGET_SR, subtype="PCM_24")
        rec.stage2_wav = str(out_wav)


def run_gate3_ecapa(
    records: list[ClipRecord],
    model_cache_dir: Path,
    device: str,
    sigma_reject: float = 2.4,
    sigma_review: float = 1.5,
) -> dict:
    from speechbrain.inference.speaker import EncoderClassifier

    candidates = [r for r in records if r.decision == "KEEP" and r.stage2_wav]
    if not candidates:
        return {}

    print(f"\n[Gate 3a] SpeechBrain ECAPA-TDNN speaker verification on {device} ({len(candidates)} files)...")
    savedir = model_cache_dir / "ecapa_voxceleb"
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(savedir),
        run_opts={"device": device},
    )

    embeddings: dict[str, np.ndarray] = {}
    for rec in tqdm(candidates, desc="Gate 3a (ECAPA)"):
        wav, sr = sf.read(rec.stage2_wav, dtype="float32")
        t = torch.from_numpy(wav).unsqueeze(0)
        if sr != VAD_SR:
            t = torchaudio.functional.resample(t, sr, VAD_SR)
        with torch.no_grad():
            emb = classifier.encode_batch(t.to(device)).squeeze().detach().cpu().numpy()
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb = emb / norm
        embeddings[rec.clip_id] = emb

    # Auto-select clean Default-skin anchor clips
    anchor_recs = [
        r for r in candidates
        if r.is_default_skin
        and r.trimmed_dur_s >= 1.4
        and any(k.lower() in r.category.lower() for k in ANCHOR_CATEGORY_KEYWORDS)
    ]
    if len(anchor_recs) < 20:
        anchor_recs = [r for r in candidates if r.is_default_skin and r.trimmed_dur_s >= 1.2]

    anchor_mat = np.stack([embeddings[r.clip_id] for r in anchor_recs], axis=0)
    centroid = anchor_mat.mean(axis=0)
    centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-8)

    anchor_sims = np.array([float(np.dot(embeddings[r.clip_id], centroid)) for r in anchor_recs])
    med = float(np.median(anchor_sims))
    mad = float(np.median(np.abs(anchor_sims - med)))
    robust_std = max(1.4826 * mad, 0.03)

    reject_thr = max(0.30, med - sigma_reject * robust_std)
    review_thr = max(reject_thr + 0.05, med - sigma_review * robust_std)
    non_default_review_thr = min(0.95, med - 1.2 * robust_std)

    print(
        f"  Anchor ({len(anchor_recs)} Default clips): median={med:.3f}, robust_std={robust_std:.3f} "
        f"| reject<{reject_thr:.3f}, review<{review_thr:.3f}, non-default-review<{non_default_review_thr:.3f}"
    )

    for rec in candidates:
        sim = float(np.dot(embeddings[rec.clip_id], centroid))
        rec.ecapa_sim = round(sim, 4)

        if sim < reject_thr:
            if rec.is_protected:
                rec.decision = "REVIEW"
                rec.reason = "protected_low_ecapa"
                rec.review_bucket = "borderline_ecapa"
            else:
                rec.decision = "REJECT"
                rec.reason = "skin_fx_outlier"
        elif sim < review_thr or (not rec.is_default_skin and sim < non_default_review_thr):
            rec.decision = "REVIEW"
            rec.reason = "borderline_ecapa"
            rec.review_bucket = "borderline_ecapa"

    del classifier
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "anchor_count": len(anchor_recs),
        "anchor_median": round(med, 4),
        "anchor_robust_std": round(robust_std, 4),
        "reject_thr": round(reject_thr, 4),
        "review_thr": round(review_thr, 4),
        "non_default_review_thr": round(non_default_review_thr, 4),
    }


def run_gate3_utmos(
    records: list[ClipRecord],
    device: str,
    utmos_reject: float = 2.2,
    utmos_review: float = 3.0,
) -> None:
    candidates = [r for r in records if r.decision in ("KEEP", "REVIEW") and r.stage2_wav]
    if not candidates:
        return

    print(f"\n[Gate 3b] UTMOS22 speech cleanliness scoring on {device} ({len(candidates)} files)...")
    predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    predictor = predictor.to(device).eval()

    for rec in tqdm(candidates, desc="Gate 3b (UTMOS22)"):
        wav, sr = sf.read(rec.stage2_wav, dtype="float32")
        t = torch.from_numpy(wav).unsqueeze(0).to(device)
        with torch.no_grad():
            score = float(predictor(t, sr).item())
        rec.utmos = round(score, 3)

        if rec.decision == "KEEP":
            if score < utmos_reject:
                if rec.is_protected:
                    rec.decision = "REVIEW"
                    rec.reason = "protected_low_utmos"
                    rec.review_bucket = "borderline_utmos"
                else:
                    rec.decision = "REJECT"
                    rec.reason = "low_utmos_quality"
            elif score < utmos_review:
                rec.decision = "REVIEW"
                rec.reason = "borderline_utmos"
                rec.review_bucket = "borderline_utmos"

    del predictor
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def run_gate4_dereverb(
    records: list[ClipRecord],
    dry_dir: Path,
    model_cache_dir: Path,
    delta_review: float = 3.5,
    delta_reject: float = 6.5,
) -> None:
    from audio_separator.separator import Separator

    candidates = [r for r in records if r.decision in ("KEEP", "REVIEW") and r.stage2_wav]
    if not candidates:
        return

    dry_dir.mkdir(parents=True, exist_ok=True)
    tmp_sep_dir = dry_dir.parent / "_tmp_sep"
    tmp_sep_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Gate 4] BS-RoFormer Dereverb ({DEREVERB_MODEL}) on {len(candidates)} files...")
    # Batch-concatenate clips into ~60s buffers (with 0.5s silence guards) so:
    # 1) Every buffer is >= 12s (RoFormer's chunk_size is ~8s; shorter single clips crash overlap_add)
    # 2) Separating ~15 buffers instead of 500 tiny clips is ~10x faster on GPU.
    pending = [r for r in candidates if not (dry_dir / f"{r.clip_id}.wav").exists()]
    if pending:
        separator = Separator(
            log_level=40,  # ERROR only
            model_file_dir=str(model_cache_dir / "audio_separator"),
            output_dir=str(tmp_sep_dir),
            output_format="WAV",
            normalization_threshold=0.99,
        )
        separator.load_model(model_filename=DEREVERB_MODEL)

        guard_samples = int(0.50 * TARGET_SR)
        guard = np.zeros(guard_samples, dtype=np.float32)
        min_buf_samples = int(12.0 * TARGET_SR)
        max_buf_samples = int(60.0 * TARGET_SR)

        batches: list[list[tuple[ClipRecord, np.ndarray]]] = []
        cur_batch: list[tuple[ClipRecord, np.ndarray]] = []
        cur_len = 0

        for rec in pending:
            x, _ = sf.read(rec.stage2_wav, dtype="float32")
            if cur_batch and cur_len + guard_samples + len(x) > max_buf_samples:
                batches.append(cur_batch)
                cur_batch = []
                cur_len = 0
            cur_batch.append((rec, x))
            cur_len += len(x) + guard_samples
        if cur_batch:
            batches.append(cur_batch)

        for b_idx, batch in enumerate(tqdm(batches, desc="Gate 4 (RoFormer batches)")):
            for f in tmp_sep_dir.iterdir():
                if f.is_file():
                    f.unlink()

            parts: list[np.ndarray] = [guard]
            offsets: list[tuple[ClipRecord, int, int]] = []
            cursor = guard_samples
            for rec, x in batch:
                offsets.append((rec, cursor, cursor + len(x)))
                parts.append(x)
                parts.append(guard)
                cursor += len(x) + guard_samples

            buf = np.concatenate(parts)
            if len(buf) < min_buf_samples:
                buf = np.concatenate([buf, np.zeros(min_buf_samples - len(buf), dtype=np.float32)])

            batch_in = tmp_sep_dir / f"_batch_{b_idx:03d}.wav"
            sf.write(str(batch_in), buf, TARGET_SR, subtype="PCM_24")

            out_files = separator.separate(str(batch_in))
            sep_paths = [
                Path(f) if Path(f).is_absolute() else (tmp_sep_dir / f)
                for f in (out_files or [])
            ]
            chosen = next(
                (p for p in sep_paths if "noreverb" in p.name.lower() or "no reverb" in p.name.lower() or "dry" in p.name.lower()),
                sep_paths[0] if sep_paths else None,
            )

            if chosen and chosen.exists():
                dry_buf, dry_sr = sf.read(str(chosen), dtype="float32", always_2d=True)
                dry_mono = dry_buf.mean(axis=1).astype(np.float32)
                if dry_sr != TARGET_SR:
                    dry_mono = torchaudio.functional.resample(
                        torch.from_numpy(dry_mono).unsqueeze(0), dry_sr, TARGET_SR
                    ).squeeze(0).numpy()
                for rec, s_idx, e_idx in offsets:
                    clip_dry = dry_mono[s_idx:min(e_idx, len(dry_mono))]
                    sf.write(str(dry_dir / f"{rec.clip_id}.wav"), clip_dry, TARGET_SR, subtype="PCM_24")
            else:
                for rec, _ in batch:
                    shutil.copy2(rec.stage2_wav, dry_dir / f"{rec.clip_id}.wav")

            batch_in.unlink(missing_ok=True)
            for p in sep_paths:
                p.unlink(missing_ok=True)

        del separator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for rec in candidates:
        out_path = dry_dir / f"{rec.clip_id}.wav"
        rec.dry_wav = str(out_path)

        # Compute reverb energy delta (wet vs dry)
        wet_x, _ = sf.read(rec.stage2_wav, dtype="float32")
        dry_x, _ = sf.read(rec.dry_wav, dtype="float32")
        n = min(len(wet_x), len(dry_x))
        e_wet = float(np.mean(wet_x[:n] ** 2))
        e_dry = float(np.mean(dry_x[:n] ** 2))
        delta_db = max(0.0, 10.0 * math.log10((e_wet + 1e-12) / (e_dry + 1e-12)))
        rec.reverb_delta_db = round(delta_db, 2)

        if rec.decision == "KEEP":
            if delta_db > delta_reject:
                if rec.is_protected:
                    rec.decision = "REVIEW"
                    rec.reason = "protected_heavy_reverb"
                    rec.review_bucket = "borderline_reverb"
                else:
                    rec.decision = "REJECT"
                    rec.reason = "heavy_reverb_delta"
            elif delta_db > delta_review:
                rec.decision = "REVIEW"
                rec.reason = "borderline_reverb"
                rec.review_bucket = "borderline_reverb"

    shutil.rmtree(tmp_sep_dir, ignore_errors=True)


def tag_sanity_check_keeps(records: list[ClipRecord], top_n: int = 10) -> None:
    """Tag the N lowest-scoring KEEP clips so the user can optionally sanity-check them."""
    keeps = [
        r for r in records
        if r.decision == "KEEP"
        and not math.isnan(r.ecapa_sim)
    ]
    if not keeps:
        return

    def suspicion_key(r: ClipRecord) -> float:
        ut = r.utmos if not math.isnan(r.utmos) else 3.5
        rv = r.reverb_delta_db if not math.isnan(r.reverb_delta_db) else 0.0
        # Lower score = more suspicious
        return (r.ecapa_sim * 2.0) + (ut / 5.0) - (rv / 10.0)

    keeps.sort(key=suspicion_key)
    for r in keeps[:top_n]:
        r.review_bucket = "sanity_check"


def write_manifest_and_summary(
    records: list[ClipRecord], work_dir: Path, ecapa_stats: dict
) -> None:
    manifest_path = work_dir / "manifest.csv"
    fieldnames = list(asdict(records[0]).keys()) if records else []
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))

    # Build summary stats
    counts = {"KEEP": 0, "REVIEW": 0, "REJECT": 0}
    durs = {"KEEP": 0.0, "REVIEW": 0.0, "REJECT": 0.0}
    reasons: dict[str, int] = {}
    by_skin: dict[str, dict[str, int]] = {}

    for r in records:
        counts[r.decision] = counts.get(r.decision, 0) + 1
        d = r.trimmed_dur_s if r.trimmed_dur_s > 0 else r.raw_dur_s
        durs[r.decision] = durs.get(r.decision, 0.0) + d
        reasons[r.reason] = reasons.get(r.reason, 0) + 1
        by_skin.setdefault(r.skin, {"KEEP": 0, "REVIEW": 0, "REJECT": 0})
        by_skin[r.skin][r.decision] += 1

    summary = {
        "total_files": len(records),
        "counts": counts,
        "durations_min": {k: round(v / 60.0, 2) for k, v in durs.items()},
        "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "by_skin": by_skin,
        "ecapa_stats": ecapa_stats,
    }
    with open(work_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ TRIAGE SUMMARY ================")
    print(f"Total files scanned : {summary['total_files']}")
    print(f"  KEEP   : {counts['KEEP']:4d} files ({summary['durations_min']['KEEP']:.2f} min)")
    print(f"  REVIEW : {counts['REVIEW']:4d} files ({summary['durations_min']['REVIEW']:.2f} min)")
    print(f"  REJECT : {counts['REJECT']:4d} files ({summary['durations_min']['REJECT']:.2f} min)")
    print("By skin:")
    for sk, sc in by_skin.items():
        print(f"  {sk:22s}: KEEP={sc['KEEP']:4d}, REVIEW={sc['REVIEW']:3d}, REJECT={sc['REJECT']:3d}")
    print("Top reasons:")
    for reason, cnt in list(summary["reasons"].items())[:10]:
        print(f"  {reason:24s}: {cnt}")
    print(f"Manifest saved to: {manifest_path}")
    print("================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 OW2 RVC Dataset Triage & Cleanup")
    parser.add_argument("--hero", required=True, help="Hero name (e.g., Kiriko, Widowmaker)")
    parser.add_argument("--input", required=True, help="Path to raw hero .ogg directory")
    parser.add_argument("--work", required=True, help="Working directory for cleaned wavs and manifest")
    parser.add_argument("--cache", default="e:/Datasets/curator/_models", help="Model cache directory")
    parser.add_argument("--skip-utmos", action="store_true", help="Skip UTMOS22 scoring")
    parser.add_argument("--skip-dereverb", action="store_true", help="Skip BS-RoFormer dereverb")
    parser.add_argument("--ecapa-sigma-reject", type=float, default=3.0)
    parser.add_argument("--ecapa-sigma-review", type=float, default=1.8)
    parser.add_argument("--utmos-reject", type=float, default=2.2)
    parser.add_argument("--utmos-review", type=float, default=3.0)
    parser.add_argument("--reverb-delta-review", type=float, default=3.5)
    parser.add_argument("--reverb-delta-reject", type=float, default=6.5)
    parser.add_argument("--hpf-hz", type=float, default=70.0, help="High-pass filter cutoff in Hz (e.g., 70 female, 55 male)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    work_dir = Path(args.work)
    cache_dir = Path(args.cache)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    flat_layout = not (input_dir / "Default").is_dir()
    print(f"Running Stage 1 Triage for [{args.hero}] on device={device} (flat_layout={flat_layout}, hpf_hz={args.hpf_hz})")

    ogg_files = sorted(input_dir.rglob("*.ogg"))
    if not ogg_files:
        print(f"No .ogg files found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    records = [parse_metadata(p, input_dir, args.hero, flat_layout=flat_layout) for p in ogg_files]

    print(f"[Gate 1] Metadata & stimulus category filter ({len(records)} files)...")
    for r in records:
        gate1_metadata(r)
    kept_g1 = sum(1 for r in records if r.decision == "KEEP")
    print(f"  Passed Gate 1: {kept_g1}/{len(records)}")

    run_gate2_dsp_vad(records, work_dir / "stage2_wav", hpf_hz=args.hpf_hz)

    ecapa_stats = run_gate3_ecapa(
        records,
        cache_dir,
        device=device,
        sigma_reject=args.ecapa_sigma_reject,
        sigma_review=args.ecapa_sigma_review,
    )

    if not args.skip_utmos:
        run_gate3_utmos(
            records,
            device=device,
            utmos_reject=args.utmos_reject,
            utmos_review=args.utmos_review,
        )

    if not args.skip_dereverb:
        run_gate4_dereverb(
            records,
            work_dir / "dry_wav",
            cache_dir,
            delta_review=args.reverb_delta_review,
            delta_reject=args.reverb_delta_reject,
        )

    tag_sanity_check_keeps(records, top_n=10)
    write_manifest_and_summary(records, work_dir, ecapa_stats)


if __name__ == "__main__":
    main()
