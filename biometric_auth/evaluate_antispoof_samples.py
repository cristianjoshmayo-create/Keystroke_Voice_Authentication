"""
T6 — Real-device anti-spoofing on ml/antispoof_samples/.

Scores every WAV in genuine/, replay/, clone/ (and ai_replay/) against
the target user's stored ECAPA-TDNN voice template and reports:

  IAPMR  — Impostor Attack Presentation Match Rate
             fraction of attack utterances scored >= threshold
  APCER  — Attack Presentation Classification Error Rate
             same as IAPMR under the convention "attack accepted = error"
  BPCER  — Bonafide Presentation Classification Error Rate
             fraction of genuine utterances scored < threshold
  HTER   — (APCER + BPCER) / 2

Also computes PAD features (hf4_ratio, spectral_flatness) for each sample
so the chapter can show the observed distribution by class.

Threshold: ml.voice_ecapa.DEFAULT_THRESHOLD (0.68), softened by -0.05 if
the target has <=2 enrollment slots (matches production logic).

The antispoof_test harness saves files without a user label, so this
script assumes ONE target user owns every genuine/replay/clone sample —
default joshmayo1805@gmail.com (override with --user).

Outputs:
  chapter4_output/tables/table_4_5_2_antispoof.csv         (per-class summary)
  chapter4_output/tables/table_4_5_2b_per_sample.csv       (raw per-WAV)
  chapter4_output/raw_csv/t6_scores.csv                    (re-analysis)
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
from pathlib import Path

# Force UTF-8 on stdout/stderr so voice_ecapa.py's emoji logging doesn't crash.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import soundfile as sf
import librosa
# Eagerly load librosa submodules BEFORE speechbrain imports. librosa lazy-loads
# `samplerate`, which during `inspect.stack()` walks frame globals and trips
# SpeechBrain's broken k2_fsa LazyModule. Forcing the load order avoids that.
import librosa.feature   # noqa: F401
import librosa.effects   # noqa: F401
import librosa.core.audio  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "ml"))
sys.path.insert(0, os.path.join(HERE, "backend"))

from reporting.biometric_metrics import (
    apcer_bpcer, auc, eer, iapmr, plot_roc, roc_curve,
)
from ml import voice_ecapa
from backend.utils.pad_features import compute_pad_features


OUT_DIR  = os.path.join(HERE, "chapter4_output")
TBL_DIR  = os.path.join(OUT_DIR, "tables")
FIG_DIR  = os.path.join(OUT_DIR, "figures")
RAW_DIR  = os.path.join(OUT_DIR, "raw_csv")
for d in (TBL_DIR, FIG_DIR, RAW_DIR):
    os.makedirs(d, exist_ok=True)

SAMPLES_ROOT = Path(HERE) / "ml" / "antispoof_samples"
TARGET_SR = 16000


def load_wav_mono_16k(path: Path) -> np.ndarray | None:
    try:
        y, sr = sf.read(str(path), dtype="float32")
    except Exception as e:
        print(f"  ! cannot read {path.name}: {e}")
        return None
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != TARGET_SR:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    if y.size < TARGET_SR // 2:
        return None
    return y.astype(np.float32)


def score_one(wav: np.ndarray, target_user: str) -> tuple[float, dict | None]:
    """Return (cosine_similarity, pad_features) or (-1.0, None) on failure."""
    emb = voice_ecapa.extract_embedding(wav, sr=TARGET_SR)
    if emb is None:
        return -1.0, None
    res = voice_ecapa.predict_voice(target_user, emb)
    sim = float(res.get("similarity", -1.0))
    # Recompute PAD features from the raw bytes.
    buf = io.BytesIO()
    sf.write(buf, wav, TARGET_SR, format="WAV", subtype="PCM_16")
    pad = compute_pad_features(buf.getvalue())
    return sim, pad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="joshmayo1805@gmail.com",
                    help="Target user whose voice template scores every sample.")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Override decision threshold (default = profile's stored threshold).")
    args = ap.parse_args()

    profile = voice_ecapa._load_profile(args.user)
    if profile is None:
        print(f"[T6] ERROR: no voice template for {args.user}")
        sys.exit(1)

    n_enroll = sum(1 for s in profile["embeddings"] if s.get("source") == "enrollment")
    thr = args.threshold if args.threshold is not None \
          else profile.get("threshold", voice_ecapa.DEFAULT_THRESHOLD)
    if args.threshold is None and n_enroll <= 2:
        thr -= 0.05  # mirror production cold-start softening

    print(f"[T6] target={args.user}  threshold={thr:.3f}  enroll_slots={n_enroll}")

    classes = {
        "genuine":   SAMPLES_ROOT / "genuine",
        "replay":    SAMPLES_ROOT / "replay",
        "clone":     SAMPLES_ROOT / "clone",
        "ai_replay": SAMPLES_ROOT / "ai_replay",
    }

    per_sample_rows: list[dict] = []

    raw_path = os.path.join(RAW_DIR, "t6_scores.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as raw_f:
        rw = csv.writer(raw_f)
        rw.writerow(["class", "file", "cosine", "accepted",
                     "hf4_ratio", "spec_flat", "duration_s"])
        for cls, folder in classes.items():
            if not folder.exists():
                continue
            wavs = sorted(folder.glob("*.wav"))
            print(f"\n[T6] {cls}: {len(wavs)} files")
            for wp in wavs:
                wav = load_wav_mono_16k(wp)
                if wav is None:
                    print(f"  - {wp.name}: skipped")
                    continue
                sim, pad = score_one(wav, args.user)
                accepted = sim >= thr
                hf4  = pad["hf4"]        if pad else float("nan")
                flat = pad["flat"]       if pad else float("nan")
                dur  = pad["duration_s"] if pad else float("nan")
                rw.writerow([cls, wp.name, f"{sim:.4f}", int(accepted),
                             f"{hf4:.6f}", f"{flat:.6f}", f"{dur:.3f}"])
                per_sample_rows.append({
                    "class": cls, "file": wp.name, "cosine": sim,
                    "accepted": accepted, "hf4": hf4, "flat": flat, "dur": dur,
                })
                tag = "ACCEPT" if accepted else "REJECT"
                print(f"  {wp.name:40s}  cos={sim:6.3f}  {tag}  "
                      f"hf4={hf4:.4f}  flat={flat:.4f}")

    # ---- Aggregate ----
    by_cls = {}
    for r in per_sample_rows:
        by_cls.setdefault(r["class"], []).append(r)

    gen = by_cls.get("genuine", [])
    if not gen:
        print("[T6] ERROR: no genuine samples — cannot compute BPCER")
        sys.exit(1)
    gen_cos = np.array([r["cosine"] for r in gen])
    n_gen = len(gen)
    n_gen_reject = sum(1 for r in gen if not r["accepted"])
    bpcer_pt = n_gen_reject / n_gen

    rows_out = []
    for cls in ["genuine", "replay", "clone", "ai_replay"]:
        recs = by_cls.get(cls, [])
        if not recs:
            continue
        cos = np.array([r["cosine"] for r in recs])
        n = len(recs)
        n_acc = sum(1 for r in recs if r["accepted"])
        if cls == "genuine":
            iapmr_v = float("nan")
            apcer_v = float("nan")
            err_label = f"BPCER = {bpcer_pt*100:.1f}%"
        else:
            attack_accepted = np.array([r["accepted"] for r in recs])
            iapmr_v = iapmr(attack_accepted)
            # APCER under the same threshold convention.
            apcer_v, _ = apcer_bpcer(gen_cos, cos, thr)
            err_label = f"IAPMR = {iapmr_v*100:.1f}%"
        rows_out.append({
            "class":     cls,
            "n":         n,
            "accepted":  n_acc,
            "rejected":  n - n_acc,
            "cos_mean":  float(cos.mean()),
            "cos_std":   float(cos.std()),
            "cos_min":   float(cos.min()),
            "cos_max":   float(cos.max()),
            "hf4_mean":  float(np.nanmean([r["hf4"]  for r in recs])),
            "flat_mean": float(np.nanmean([r["flat"] for r in recs])),
            "iapmr":     iapmr_v,
            "apcer":     apcer_v,
            "label":     err_label,
        })

    # ---- Table 4.5.2 ----
    tbl = os.path.join(TBL_DIR, "table_4_5_2_antispoof.csv")
    with open(tbl, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "n", "accepted", "rejected",
                    "cos_mean", "cos_std", "cos_min", "cos_max",
                    "hf4_mean", "flat_mean",
                    "IAPMR_pct", "APCER_pct", "note"])
        for r in rows_out:
            w.writerow([
                r["class"], r["n"], r["accepted"], r["rejected"],
                f"{r['cos_mean']:.4f}", f"{r['cos_std']:.4f}",
                f"{r['cos_min']:.4f}",  f"{r['cos_max']:.4f}",
                f"{r['hf4_mean']:.4f}",
                f"{r['flat_mean']:.4f}",
                "" if np.isnan(r["iapmr"]) else f"{r['iapmr']*100:.2f}",
                "" if np.isnan(r["apcer"]) else f"{r['apcer']*100:.2f}",
                r["label"],
            ])
        # Append summary row.
        attacks = [r for r in rows_out if r["class"] != "genuine"]
        if attacks:
            tot_n   = sum(r["n"] for r in attacks)
            tot_acc = sum(r["accepted"] for r in attacks)
            overall_iapmr = tot_acc / tot_n if tot_n else float("nan")
            hter = (overall_iapmr + bpcer_pt) / 2.0
            w.writerow([])
            w.writerow(["SUMMARY (attacks pooled)",
                        tot_n, tot_acc, tot_n - tot_acc,
                        "", "", "", "", "", "",
                        f"{overall_iapmr*100:.2f}",
                        f"{overall_iapmr*100:.2f}",
                        f"BPCER={bpcer_pt*100:.2f}% HTER={hter*100:.2f}%"])
    print(f"\n[T6] wrote {tbl}")

    # ---- Table 4.5.2b: per-sample ----
    tbl2 = os.path.join(TBL_DIR, "table_4_5_2b_per_sample.csv")
    with open(tbl2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "cosine", "accepted",
                    "hf4_ratio", "spec_flat", "duration_s"])
        for r in per_sample_rows:
            w.writerow([
                r["class"], r["file"], f"{r['cosine']:.4f}",
                int(r["accepted"]), f"{r['hf4']:.6f}",
                f"{r['flat']:.6f}", f"{r['dur']:.3f}",
            ])
    print(f"[T6] wrote {tbl2}")

    # ---- ROC: genuine vs all-attack ----
    attack_rows = [r for r in per_sample_rows if r["class"] != "genuine"]
    if attack_rows:
        att_cos = np.array([r["cosine"] for r in attack_rows])
        try:
            eer_v, eer_t = eer(gen_cos, att_cos)
            auc_v = auc(gen_cos, att_cos)
            fig = os.path.join(FIG_DIR, "fig_4_5_1_antispoof_roc.png")
            plot_roc(gen_cos, att_cos, fig,
                     title=f"T6 — ECAPA-cosine: genuine vs replay+clone (EER={eer_v*100:.1f}%, AUC={auc_v:.3f})")
            print(f"[T6] wrote {fig}")
        except Exception as e:
            print(f"[T6] ROC plot skipped: {e}")
            eer_v, auc_v = float("nan"), float("nan")
    else:
        eer_v, auc_v = float("nan"), float("nan")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print(f"  T6 — System-level anti-spoofing (target = {args.user})")
    print("=" * 60)
    for r in rows_out:
        print(f"  {r['class']:10s}  n={r['n']:3d}  accept={r['accepted']:3d}  "
              f"cos={r['cos_mean']:.3f}±{r['cos_std']:.3f}  {r['label']}")
    if not np.isnan(eer_v):
        print(f"\n  ECAPA-only EER (genuine vs attacks): {eer_v*100:.2f}%  AUC={auc_v:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
