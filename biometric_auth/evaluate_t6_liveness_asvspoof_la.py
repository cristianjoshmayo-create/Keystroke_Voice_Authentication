"""
T6 Liveness Detection — evaluate OUR PAD on ASVspoof 2019 LA-eval.

System under test: backend/utils/pad_features.py
  hf4_ratio        — energy >= 4 kHz / total
  spectral_flatness — librosa mean spectral flatness

We score every bonafide and spoof utterance in the LA eval set and report:
  * per-class mean / std / min / max for hf4 and flat
  * FAR / FRR at the current observe-only thresholds
    (OBSERVE_HF4_THRESH, OBSERVE_FLAT_THRESH from pad_features.py)
  * single-feature EER (hf4-only, flat-only)
  * combined OR-rule EER swept jointly over the two thresholds
  * per-attack (A07..A19) detection rate at production thresholds
  * (optional) ROC + DET curves for the combined score

Note on the dataset: 2019 LA is Logical Access (TTS / VC), not Physical Access.
Our PAD was tuned on replay-through-speaker re-radiation but the same spectral
signatures often appear in vocoder output, so this is a standards-grade public
benchmark of our liveness detector even though it isn't the design target.

Run this on the laptop that holds the dataset (the audio I/O is CPU-only; no
GPU is needed for PAD itself).

Expected dataset layout (default ASVspoof 2019 LA distribution):
  <DATA_ROOT>/LA/
    ASVspoof2019_LA_eval/flac/*.flac
    ASVspoof2019_LA_cm_protocols/
      ASVspoof2019.LA.cm.eval.trl.txt        # has bonafide/spoof key
      (or)  ASVspoof2019.LA.cm.eval.trl.txt + ASVspoof2019.LA.cm.eval.trl.txt
The cm.eval protocol columns (the released format) are:
  speaker  utt_id  -  attack_id  key   (key = bonafide | spoof)

Usage (PowerShell):
  python evaluate_t6_liveness_asvspoof_la.py `
      --data_root D:\datasets\asvspoof2019_LA `
      --limit 0 `
      --out_dir chapter4_output\t6_liveness_la

Quick smoke test (first 200 files):
  python evaluate_t6_liveness_asvspoof_la.py --data_root D:\... --limit 200
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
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


def load_protocol(proto: Path) -> List[Tuple[str, str, str]]:
    """Return list of (utt_id, attack_id, key) from cm.eval.trl protocol."""
    if not proto.exists():
        raise SystemExit(f"Protocol not found: {proto}")
    items = []
    with open(proto, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            utt_id = parts[1]
            attack_id = parts[3]
            key = parts[-1]  # bonafide | spoof
            if key not in ("bonafide", "spoof"):
                continue
            items.append((utt_id, attack_id, key))
    if not items:
        raise SystemExit(f"Empty / unrecognized protocol: {proto}")
    return items


def score_one(path: Path):
    try:
        return compute_pad_features(path.read_bytes())
    except Exception:
        return None


def eer_sweep(genuine: np.ndarray, spoof: np.ndarray, higher_is_spoof: bool):
    if not len(genuine) or not len(spoof):
        return float("nan"), float("nan")
    lo = float(min(genuine.min(), spoof.min()))
    hi = float(max(genuine.max(), spoof.max()))
    grid = np.linspace(lo, hi, 2001)
    best_thr, best_gap, best_eer = lo, 1e9, 1.0
    for thr in grid:
        if higher_is_spoof:
            far = float((spoof >= thr).mean())   # spoof not detected = accepted as live (>= thr means flagged spoof)
            frr = float((genuine >= thr).mean()) # genuine wrongly flagged spoof
            # Re-state: with higher_is_spoof=True, flagging = score >= thr.
            # FAR_spoof_accepted = spoof < thr i.e. not flagged
            far = float((spoof < thr).mean())
            frr = float((genuine >= thr).mean())
        else:
            far = float((spoof >= thr).mean())
            frr = float((genuine < thr).mean())
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            best_thr = float(thr)
            best_eer = (far + frr) / 2.0
    return best_eer, best_thr


def combined_or_eer(genuine_h, genuine_f, spoof_h, spoof_f):
    """
    Joint sweep for combined OR-rule: flag if hf4 > t_h OR flat > t_f.
    Returns best (eer, t_h, t_f) by minimizing |FAR-FRR|.
    """
    if not len(genuine_h) or not len(spoof_h):
        return float("nan"), float("nan"), float("nan")
    h_grid = np.linspace(0.0, max(genuine_h.max(), spoof_h.max()), 41)
    f_grid = np.linspace(0.0, max(genuine_f.max(), spoof_f.max()), 41)
    best = (1.0, h_grid[0], f_grid[0], 1e9)
    for th in h_grid:
        for tf in f_grid:
            g_flag = (genuine_h > th) | (genuine_f > tf)
            s_flag = (spoof_h > th) | (spoof_f > tf)
            frr = float(g_flag.mean())
            far = float((~s_flag).mean())
            eer_val = (far + frr) / 2.0
            gap = abs(far - frr)
            if gap < best[3]:
                best = (eer_val, float(th), float(tf), gap)
    return best[0], best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True,
                    help=r"ASVspoof 2019 LA root (contains LA\ASVspoof2019_LA_eval\flac\)")
    ap.add_argument("--protocol", default=None,
                    help="Override protocol path (defaults to LA cm.eval.trl.txt)")
    ap.add_argument("--audio_dir", default=None,
                    help="Override flac dir (defaults to LA/ASVspoof2019_LA_eval/flac)")
    ap.add_argument("--limit", type=int, default=0,
                    help="Score only the first N utterances (0 = all). Smoke test.")
    ap.add_argument("--out_dir", default="chapter4_output/t6_liveness_la")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    audio_dir = Path(args.audio_dir) if args.audio_dir else (
        data_root / "LA" / "ASVspoof2019_LA_eval" / "flac"
    )
    proto = Path(args.protocol) if args.protocol else (
        data_root / "LA" / "ASVspoof2019_LA_cm_protocols"
        / "ASVspoof2019.LA.cm.eval.trl.txt"
    )

    if not audio_dir.exists():
        raise SystemExit(f"Audio dir not found: {audio_dir}")

    items = load_protocol(proto)
    if args.limit and args.limit > 0:
        items = items[: args.limit]
    print(f"[T6] {len(items):,} utterances from protocol {proto.name}")
    print(f"[T6] audio_dir = {audio_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "per_file_pad.csv"
    bona_h, bona_f = [], []
    spoof_h, spoof_f = [], []
    by_attack: dict = {}

    n_ok = n_fail = 0
    t0 = time.time()
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["utt_id", "attack_id", "key", "hf4", "flat", "duration_s"])
        for i, (utt, atk, key) in enumerate(items, 1):
            path = audio_dir / f"{utt}.flac"
            if not path.exists():
                # try .wav too
                alt = audio_dir / f"{utt}.wav"
                if alt.exists():
                    path = alt
                else:
                    n_fail += 1
                    continue
            feat = score_one(path)
            if feat is None:
                n_fail += 1
                continue
            n_ok += 1
            w.writerow([utt, atk, key, f"{feat['hf4']:.6f}",
                        f"{feat['flat']:.6f}", f"{feat['duration_s']:.3f}"])
            if key == "bonafide":
                bona_h.append(feat["hf4"]); bona_f.append(feat["flat"])
            else:
                spoof_h.append(feat["hf4"]); spoof_f.append(feat["flat"])
                d = by_attack.setdefault(atk, {"hf4": [], "flat": []})
                d["hf4"].append(feat["hf4"]); d["flat"].append(feat["flat"])

            if i % 500 == 0:
                rate = i / max(time.time() - t0, 1e-9)
                eta = (len(items) - i) / rate / 60.0
                print(f"  [{i:6d}/{len(items)}]  {rate:5.1f} files/s  ETA {eta:5.1f} min")

    print(f"[T6] done. scored={n_ok}  failed={n_fail}  in {(time.time()-t0)/60:.1f} min")

    g_h = np.asarray(bona_h);  g_f = np.asarray(bona_f)
    s_h = np.asarray(spoof_h); s_f = np.asarray(spoof_f)

    # Current-system observe-only thresholds, OR rule
    g_flag = (g_h > OBSERVE_HF4_THRESH) | (g_f > OBSERVE_FLAT_THRESH)
    s_flag = (s_h > OBSERVE_HF4_THRESH) | (s_f > OBSERVE_FLAT_THRESH)
    frr_cur = float(g_flag.mean()) if len(g_flag) else float("nan")
    far_cur = float((~s_flag).mean()) if len(s_flag) else float("nan")

    # Single-feature EERs (higher value => spoof)
    eer_h, thr_h = eer_sweep(g_h, s_h, higher_is_spoof=True)
    eer_f, thr_f = eer_sweep(g_f, s_f, higher_is_spoof=True)

    # Combined OR-rule joint EER
    eer_or, th_or, tf_or = combined_or_eer(g_h, g_f, s_h, s_f)

    lines = []
    lines.append("=== T6 Liveness Detection — PAD on ASVspoof 2019 LA-eval ===\n")
    lines.append(f"Bonafide n={len(g_h)}   Spoof n={len(s_h)}")
    if len(g_h):
        lines.append(f"  bonafide  hf4  mean={g_h.mean():.4f}  std={g_h.std():.4f}  "
                     f"min={g_h.min():.4f}  max={g_h.max():.4f}")
        lines.append(f"  bonafide  flat mean={g_f.mean():.4f}  std={g_f.std():.4f}  "
                     f"min={g_f.min():.4f}  max={g_f.max():.4f}")
    if len(s_h):
        lines.append(f"  spoof     hf4  mean={s_h.mean():.4f}  std={s_h.std():.4f}  "
                     f"min={s_h.min():.4f}  max={s_h.max():.4f}")
        lines.append(f"  spoof     flat mean={s_f.mean():.4f}  std={s_f.std():.4f}  "
                     f"min={s_f.min():.4f}  max={s_f.max():.4f}")
    lines.append("")
    lines.append(f"Current observe-only thresholds: hf4>{OBSERVE_HF4_THRESH}  "
                 f"OR  flat>{OBSERVE_FLAT_THRESH}")
    lines.append(f"  FAR (spoof accepted as live)   = {far_cur:.4f}")
    lines.append(f"  FRR (bonafide flagged as spoof) = {frr_cur:.4f}\n")

    lines.append("Single-feature EER (higher => spoof):")
    lines.append(f"  hf4  EER={eer_h:.4f}  at threshold={thr_h:.4f}")
    lines.append(f"  flat EER={eer_f:.4f}  at threshold={thr_f:.4f}\n")

    lines.append("Combined OR-rule joint EER (sweep):")
    lines.append(f"  EER={eer_or:.4f}  at hf4>{th_or:.4f}  OR  flat>{tf_or:.4f}\n")

    lines.append("Per-attack detection @ current thresholds:")
    for atk in sorted(by_attack):
        h = np.asarray(by_attack[atk]["hf4"])
        f = np.asarray(by_attack[atk]["flat"])
        flagged = (h > OBSERVE_HF4_THRESH) | (f > OBSERVE_FLAT_THRESH)
        lines.append(f"  {atk:<5} n={len(h):<4} detect={flagged.mean():.4f}  "
                     f"miss={1-flagged.mean():.4f}  "
                     f"hf4_mean={h.mean():.4f} flat_mean={f.mean():.4f}")

    lines.append("")
    lines.append(f"Per-file scores: {csv_path}")
    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
