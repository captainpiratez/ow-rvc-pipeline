"""
Instant post-triage threshold recalibration (reads manifest.csv + summary.json, no GPU re-run).
Separates Default-skin thresholds from non-Default skin thresholds so clean short Default lines
aren't over-flagged while modulated skin lines (Amaterasu, Medusa, Witch) stay strictly reviewed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def to_float(v: str) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except Exception:
        return float("nan")


def recalibrate(
    work_dir: Path,
    default_utmos_review: float = 2.55,
    default_ecapa_review: float = 0.38,
    skin_utmos_review: float = 3.05,
    reverb_review: float = 3.0,
) -> None:
    manifest_path = work_dir / "manifest.csv"
    summary_path = work_dir / "summary.json"

    rows = list(csv.DictReader(open(manifest_path, "r", encoding="utf-8")))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ecapa_stats = summary.get("ecapa_stats", {})
    non_def_ecapa_rev = float(ecapa_stats.get("non_default_review_thr", 0.54))

    for r in rows:
        # Only recalibrate rows that have a dry_wav (passed Gates 1 & 2 and were dereverbed)
        dry_wav = r.get("dry_wav", "")
        if not dry_wav or not Path(dry_wav).exists():
            continue

        is_def = r.get("is_default_skin") == "True"
        ec = to_float(r.get("ecapa_sim", ""))
        ut = to_float(r.get("utmos", ""))
        rv = to_float(r.get("reverb_delta_db", ""))

        r["decision"] = "KEEP"
        r["reason"] = "ok"
        r["review_bucket"] = ""

        if not math.isnan(rv) and rv > reverb_review:
            r["decision"] = "REVIEW"
            r["reason"] = "borderline_reverb"
            r["review_bucket"] = "borderline_reverb"
        elif not is_def:
            if (not math.isnan(ec) and ec < non_def_ecapa_rev) or (not math.isnan(ut) and ut < skin_utmos_review):
                r["decision"] = "REVIEW"
                r["reason"] = "skin_fx_check"
                r["review_bucket"] = "borderline_ecapa"
        else:
            if not math.isnan(ut) and ut < default_utmos_review:
                r["decision"] = "REVIEW"
                r["reason"] = "borderline_utmos"
                r["review_bucket"] = "borderline_utmos"
            elif not math.isnan(ec) and ec < default_ecapa_review:
                r["decision"] = "REVIEW"
                r["reason"] = "borderline_ecapa"
                r["review_bucket"] = "borderline_ecapa"

    # Re-tag bottom 10 KEEP clips as sanity_check
    keeps = [r for r in rows if r["decision"] == "KEEP" and not math.isnan(to_float(r.get("ecapa_sim", "")))]
    keeps.sort(
        key=lambda r: (to_float(r["ecapa_sim"]) * 2.0)
        + ((to_float(r["utmos"]) if not math.isnan(to_float(r["utmos"])) else 3.5) / 5.0)
    )
    for r in keeps[:10]:
        r["review_bucket"] = "sanity_check"

    # Save updated manifest
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Print updated summary
    counts = {"KEEP": 0, "REVIEW": 0, "REJECT": 0}
    durs = {"KEEP": 0.0, "REVIEW": 0.0, "REJECT": 0.0}
    by_skin: dict[str, dict[str, int]] = {}
    for r in rows:
        dec = r["decision"]
        counts[dec] += 1
        d = to_float(r.get("trimmed_dur_s", "0"))
        if math.isnan(d) or d <= 0:
            d = to_float(r.get("raw_dur_s", "0"))
        durs[dec] += (d if not math.isnan(d) else 0.0)
        sk = r["skin"]
        by_skin.setdefault(sk, {"KEEP": 0, "REVIEW": 0, "REJECT": 0})
        by_skin[sk][dec] += 1

    summary["counts"] = counts
    summary["durations_min"] = {k: round(v / 60.0, 2) for k, v in durs.items()}
    summary["by_skin"] = by_skin
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"=== Recalibrated [{work_dir.name}] ===")
    print(f"  KEEP   : {counts['KEEP']:4d} files ({durs['KEEP']/60:.2f} min)")
    print(f"  REVIEW : {counts['REVIEW']:4d} files ({durs['REVIEW']/60:.2f} min)")
    print(f"  REJECT : {counts['REJECT']:4d} files ({durs['REJECT']/60:.2f} min)")
    for sk, sc in by_skin.items():
        print(f"    {sk:22s}: KEEP={sc['KEEP']:4d}, REVIEW={sc['REVIEW']:3d}, REJECT={sc['REJECT']:3d}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--default-utmos-review", type=float, default=2.55)
    p.add_argument("--default-ecapa-review", type=float, default=0.38)
    p.add_argument("--skin-utmos-review", type=float, default=3.05)
    p.add_argument("--reverb-review", type=float, default=3.0)
    args = p.parse_args()
    recalibrate(
        Path(args.work),
        default_utmos_review=args.default_utmos_review,
        default_ecapa_review=args.default_ecapa_review,
        skin_utmos_review=args.skin_utmos_review,
        reverb_review=args.reverb_review,
    )
