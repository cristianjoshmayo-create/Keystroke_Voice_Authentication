"""
T6 Liveness Detection — evaluate OUR system's PAD on captured samples.

Scores every WAV in ml/antispoof_samples/{genuine, replay, clone, ai_replay}
with backend/utils/pad_features.py (hf4_ratio + spectral_flatness) and reports:

  * per-class mean/min/max/std for hf4 and flat
  * FAR / FRR at the system's current observe-only thresholds
    (OBSERVE_HF4_THRESH, OBSERVE_FLAT_THRESH in pad_features.py)
  * a sweep over a small grid to show how thresholds trade FAR vs FRR
  * EER for each feature individually

Per CLAUDE.md the PAD pipeline is observe-only — this script is the
empirical justification for that and the input to per-user calibration.

Usage:
  python evaluate_t6_liveness.py
  python evaluate_t6_liveness.py --samples ml/antispoof_samples --out_dir chapter4_output/t6_liveness
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from utils.pad_features import (  # type: ignore  # noqa: E402
    compute_pad_features,
    OBSERVE_HF4_THRESH,
    OBSERVE_FLAT_THRESH,
)

CLASSES = ("genuine", "replay", "clone", "ai_replay")
SPOOF_CLASSES = ("replay", "clone", "ai_replay")


def collect(samples_root: Path) -> List[Tuple[Path, str]]:
    out: List[Tuple[Path, str]] = []
    for cls in CLASSES:
        d = samples_root / cls
        if not d.exists():
            print(f"[skip] no folder: {d}")
            continue
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() in {".wav", ".flac", ".mp3", ".m4a"}:
                out.append((f, cls))
    return out


def score_file(path: Path):
    return compute_pad_features(path.read_bytes())


def far_frr(genuine_flags: np.ndarray, spoof_flags: np.ndarray):
    far = float(spoof_flags.mean()) if len(spoof_flags) else float("nan")
    frr = float((~genuine_flags).mean()) if len(genuine_flags) else float("nan")
    return far, frr


def eer_sweep(genuine: np.ndarray, spoof: np.ndarray, higher_is_spoof: bool):
    """Find EER threshold for a single feature."""
    if not len(genuine) or not len(spoof):
        return float("nan"), float("nan")
    lo = float(min(genuine.min(), spoof.min()))
    hi = float(max(genuine.max(), spoof.max()))
    grid = np.linspace(lo, hi, 1001)
    best_thr, best_gap, best_eer = lo, 1e9, 1.0
    for thr in grid:
        if higher_is_spoof:
            far = float((spoof >= thr).mean())
            frr = float((genuine >= thr).mean())  # genuine rejected if >= thr
        else:
            far = float((spoof < thr).mean())
            frr = float((genuine < thr).mean())
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            best_thr = float(thr)
            best_eer = (far + frr) / 2.0
    return best_eer, best_thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=str, default="ml/antispoof_samples")
    ap.add_argument("--out_dir", type=str, default="chapter4_output/t6_liveness")
    args = ap.parse_args()

    samples_root = Path(args.samples)
    if not samples_root.exists():
        raise SystemExit(f"Samples folder not found: {samples_root}")

    files = collect(samples_root)
    if not files:
        raise SystemExit(f"No audio under {samples_root}/{{{','.join(CLASSES)}}}/")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    print(f"[score] {len(files)} files")
    for path, cls in files:
        feat = score_file(path)
        if feat is None:
            print(f"  [skip-unreadable] {cls:<10} {path.name}")
            continue
        rows.append((path, cls, feat["hf4"], feat["flat"], feat["duration_s"]))
        flagged = feat["hf4"] > OBSERVE_HF4_THRESH or feat["flat"] > OBSERVE_FLAT_THRESH
        print(f"  {cls:<10} {path.name:<45} hf4={feat['hf4']:.4f} "
              f"flat={feat['flat']:.4f}  {'FLAG' if flagged else '    '}")

    csv_path = out_dir / "per_file_pad.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "hf4", "flat", "duration_s"])
        for p, c, h, fl, d in rows:
            w.writerow([str(p), c, f"{h:.6f}", f"{fl:.6f}", f"{d:.3f}"])

    # Group arrays
    by_cls: dict = {c: {"hf4": [], "flat": []} for c in CLASSES}
    for _, c, h, fl, _ in rows:
        by_cls[c]["hf4"].append(h)
        by_cls[c]["flat"].append(fl)
    for c in CLASSES:
        by_cls[c]["hf4"] = np.array(by_cls[c]["hf4"])
        by_cls[c]["flat"] = np.array(by_cls[c]["flat"])

    genuine_hf4 = by_cls["genuine"]["hf4"]
    genuine_flat = by_cls["genuine"]["flat"]
    spoof_hf4 = np.concatenate([by_cls[c]["hf4"] for c in SPOOF_CLASSES if len(by_cls[c]["hf4"])])
    spoof_flat = np.concatenate([by_cls[c]["flat"] for c in SPOOF_CLASSES if len(by_cls[c]["flat"])])

    summary = []
    summary.append("=== T6 Liveness Detection — PAD features on captured samples ===\n")
    summary.append("Per-class statistics:")
    summary.append(f"  {'class':<10} {'n':>4}   {'hf4_mean':>9} {'hf4_std':>8}   {'flat_mean':>9} {'flat_std':>8}")
    for c in CLASSES:
        h = by_cls[c]["hf4"]
        fl = by_cls[c]["flat"]
        if not len(h):
            summary.append(f"  {c:<10} {0:>4}   {'-':>9} {'-':>8}   {'-':>9} {'-':>8}")
            continue
        summary.append(
            f"  {c:<10} {len(h):>4}   {h.mean():>9.4f} {h.std():>8.4f}   "
            f"{fl.mean():>9.4f} {fl.std():>8.4f}"
        )

    summary.append("")
    summary.append(f"Observe-only thresholds (current system):")
    summary.append(f"  hf4  > {OBSERVE_HF4_THRESH}")
    summary.append(f"  flat > {OBSERVE_FLAT_THRESH}")
    summary.append("  Decision (combined): FLAG if either threshold is exceeded.\n")

    # Combined decision @ current thresholds
    g_flagged = (genuine_hf4 > OBSERVE_HF4_THRESH) | (genuine_flat > OBSERVE_FLAT_THRESH)
    s_flagged = (spoof_hf4 > OBSERVE_HF4_THRESH) | (spoof_flat > OBSERVE_FLAT_THRESH)
    # ~g_flagged means genuine NOT flagged i.e. accepted as live.
    # We want FRR = genuine flagged as spoof; FAR = spoof not flagged.
    if len(genuine_hf4):
        frr_combined = float(g_flagged.mean())
    else:
        frr_combined = float("nan")
    if len(spoof_hf4):
        far_combined = float((~s_flagged).mean())
    else:
        far_combined = float("nan")

    summary.append(f"Current-threshold performance (combined OR rule):")
    summary.append(f"  FAR (spoof accepted as live)  = {far_combined:.4f}")
    summary.append(f"  FRR (genuine flagged as spoof) = {frr_combined:.4f}\n")

    # Individual feature EER (higher value => spoof)
    eer_h, thr_h = eer_sweep(genuine_hf4, spoof_hf4, higher_is_spoof=True)
    eer_f, thr_f = eer_sweep(genuine_flat, spoof_flat, higher_is_spoof=True)
    summary.append("Single-feature EER (sweep):")
    summary.append(f"  hf4  EER={eer_h:.4f}  at threshold={thr_h:.4f}")
    summary.append(f"  flat EER={eer_f:.4f}  at threshold={thr_f:.4f}\n")

    # Per-spoof-class breakdown @ current thresholds
    summary.append("Per-spoof-class detection rate @ current thresholds:")
    for c in SPOOF_CLASSES:
        h = by_cls[c]["hf4"]
        fl = by_cls[c]["flat"]
        if not len(h):
            summary.append(f"  {c:<10} n=0")
            continue
        flagged = (h > OBSERVE_HF4_THRESH) | (fl > OBSERVE_FLAT_THRESH)
        summary.append(f"  {c:<10} n={len(h):<3}  detected={flagged.mean():.4f}  "
                       f"missed={1 - flagged.mean():.4f}")

    summary.append("")
    summary.append(f"Per-file CSV: {csv_path}")

    text = "\n".join(summary)
    print("\n" + text)
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
