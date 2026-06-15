"""
T6 — ASVspoof 2019 PA-eval, ECAPA under replay attack (liveness test).

System under test: ml/voice_ecapa.py (ECAPA-TDNN cosine similarity).
No countermeasure (CM) is used; this measures how often raw ECAPA accepts
a *replayed* recording of the enrolled speaker — i.e. how vulnerable
speaker-verification-only systems are to physical-access (PA) replay,
which is the gap the project's PAD layer is meant to fill.

LA tests TTS/VC (synthetic) spoofs; PA tests replay (recorded + played
back) — the more relevant attack for a desktop-mic deployment.

Pipeline (three phases — each runnable independently)
  --phase embed   : compute a 192-d ECAPA embedding for every unique FLAC
                    referenced by the eval trial + enrolment protocols,
                    save to a .npz cache.  Resumes by skipping audio_ids
                    already in the cache.
  --phase score   : assemble per-speaker enrolment embeddings (mean of N
                    enrolment utterances), compute cosine similarity
                    for every trial, write per-trial scores CSV.
  --phase metrics : read scores CSV; compute ASV EER, SPF-EER, SPF-FAR
                    at the production threshold, bootstrap CIs, ROC + DET.
  --phase all     : embed -> score -> metrics in one run.

Protocol (per README.PA.txt — same shape as LA):
  Trial (trl): claimed_speaker  test_file  attack_id  key
      key in {target, nontarget, spoof}
      attack_id encodes the replay configuration (room/distance/device).
  Enrolment (trn): speaker  file_id_1,file_id_2,...

Outputs
  chapter4_output/raw_csv/t6_asvspoof2019_pa_scores.csv
  chapter4_output/tables/table_4_6_2_ecapa_2019pa.csv
  chapter4_output/figures/fig_4_6_2_roc_2019pa.png
  chapter4_output/figures/fig_4_6_2_det_2019pa.png
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import soundfile as sf
import librosa
import librosa.feature      # noqa: F401
import librosa.effects      # noqa: F401
import librosa.core.audio   # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "ml"))
sys.path.insert(0, os.path.join(HERE, "backend"))

from reporting.biometric_metrics import (
    auc, bootstrap_ci, eer, min_dcf, plot_det, plot_roc,
    _eer_scalar, _auc_scalar,
)
from ml import voice_ecapa

# ─── Paths ─────────────────────────────────────────────────────────────────────
# Layout on this machine: ./PA/  contains the extracted ASVspoof2019 PA tree.
DATA_ROOT  = Path(HERE) / "PA"
PROTO_DIR  = DATA_ROOT / "ASVspoof2019_PA_asv_protocols"
EVAL_FLAC  = DATA_ROOT / "ASVspoof2019_PA_eval" / "flac"

CACHE_NPZ  = Path(HERE) / "ecapa_pa_eval_cache.npz"
SCORES_CSV = Path(HERE) / "chapter4_output" / "raw_csv"  / "t6_asvspoof2019_pa_scores.csv"
TABLE_CSV  = Path(HERE) / "chapter4_output" / "tables"   / "table_4_6_2_ecapa_2019pa.csv"
ROC_FIG    = Path(HERE) / "chapter4_output" / "figures"  / "fig_4_6_2_roc_2019pa.png"
DET_FIG    = Path(HERE) / "chapter4_output" / "figures"  / "fig_4_6_2_det_2019pa.png"
for p in (CACHE_NPZ.parent, SCORES_CSV.parent, TABLE_CSV.parent, ROC_FIG.parent):
    p.mkdir(parents=True, exist_ok=True)

TARGET_SR = 16000


# ─── Protocol parsing ──────────────────────────────────────────────────────────
def load_trials(split: str) -> list[dict]:
    """Load gender-independent ASV trial list ('dev' | 'eval')."""
    f = PROTO_DIR / f"ASVspoof2019.PA.asv.{split}.gi.trl.txt"
    if not f.exists():
        sys.exit(f"[T6] missing trial protocol: {f}")
    # PA trial layout: speaker  test_file  env  attack  key   (5 cols)
    # LA trial layout: speaker  test_file       attack  key   (4 cols)
    # Handle both by indexing from the right: key is last, attack second-last.
    out = []
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 4:
                continue
            claimed = parts[0]
            test_id = parts[1]
            attack  = parts[-2]
            key     = parts[-1]
            out.append({
                "claimed_speaker": claimed,
                "test_file":       test_id,
                "attack":          attack,        # bonafide | replay-config code
                "key":             key,           # target | nontarget | spoof
            })
    print(f"[T6] loaded {len(out):,} {split} trials")
    return out


def load_enrollment(split: str) -> dict[str, list[str]]:
    """Concatenate male + female enrolment lists into speaker -> [files]."""
    out: dict[str, list[str]] = {}
    for g in ("female", "male"):
        f = PROTO_DIR / f"ASVspoof2019.PA.asv.{split}.{g}.trn.txt"
        if not f.exists():
            sys.exit(f"[T6] missing enrolment protocol: {f}")
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split()
                if not parts:
                    continue
                sp = parts[0]
                files: list[str] = []
                for tok in parts[1:]:
                    files.extend(tok.split(","))
                out[sp] = files
    n_files = sum(len(v) for v in out.values())
    print(f"[T6] enrolment: {len(out)} speakers, {n_files} files total")
    return out


# ─── Audio I/O ─────────────────────────────────────────────────────────────────
def discover_flacs(audio_dir: Path) -> dict[str, Path]:
    if not audio_dir.exists():
        sys.exit(f"[T6] audio dir not found: {audio_dir}")
    print(f"[T6] scanning {audio_dir} for .flac …")
    t0 = time.time()
    idx: dict[str, Path] = {}
    for p in audio_dir.rglob("*.flac"):
        idx[p.stem] = p
    print(f"[T6] found {len(idx):,} flac files in {time.time()-t0:.1f}s")
    return idx


def load_wav(path: Path) -> np.ndarray | None:
    """Read audio with a fallback chain: soundfile -> torchaudio.
    Some bundled libsndfile versions on Windows hit 'flac decoder lost sync'
    on otherwise-valid ASVspoof FLAC files; torchaudio's FLAC decoder is
    independent and tends to succeed on the same files."""
    y = None
    sr = None
    try:
        y, sr = sf.read(str(path), dtype="float32")
    except Exception:
        try:
            import torchaudio  # local import: optional fallback
            wav_t, sr = torchaudio.load(str(path))
            y = wav_t.mean(dim=0).cpu().numpy().astype(np.float32)
        except Exception as e2:
            print(f"  ! read failed {path.name}: {e2}")
            return None
    if y is None:
        return None
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != TARGET_SR:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    if y.size < TARGET_SR // 2:
        return None
    return y.astype(np.float32)


# ─── Embedding cache ───────────────────────────────────────────────────────────
def load_cache() -> dict[str, np.ndarray]:
    if CACHE_NPZ.exists():
        with np.load(CACHE_NPZ) as z:
            cache = {k: z[k] for k in z.files}
        print(f"[T6] loaded {len(cache):,} cached embeddings from {CACHE_NPZ.name}")
        return cache
    return {}


def save_cache(cache: dict[str, np.ndarray]) -> None:
    tmp = CACHE_NPZ.with_name(CACHE_NPZ.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **cache)
    tmp.replace(CACHE_NPZ)


# ─── PHASE 1: embed every unique audio file ────────────────────────────────────
def phase_embed(trials: list[dict], enroll: dict[str, list[str]],
                audio_index: dict[str, Path], limit: int | None = None,
                save_every: int = 200) -> None:
    cache = load_cache()
    needed: set[str] = {t["test_file"] for t in trials}
    for files in enroll.values():
        needed.update(files)
    needed_l = sorted(needed)
    if limit:
        needed_l = needed_l[:limit]
    todo = [s for s in needed_l if s not in cache]
    print(f"[T6] embed phase: need={len(needed_l):,}  cached={len(cache):,}  "
          f"todo={len(todo):,}")

    missing: list[str] = []
    failed:  list[str] = []
    t0 = time.time()
    for i, stem in enumerate(todo, 1):
        path = audio_index.get(stem)
        if path is None:
            missing.append(stem)
            continue
        wav = load_wav(path)
        if wav is None:
            failed.append(stem)
            continue
        emb = voice_ecapa.extract_embedding(wav, sr=TARGET_SR)
        if emb is None:
            failed.append(stem)
            continue
        cache[stem] = np.array(emb, dtype=np.float32)

        if i % save_every == 0:
            save_cache(cache)
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta  = (len(todo) - i) / rate if rate > 0 else 0
            print(f"  [{i:6d}/{len(todo):6d}]  {rate:.2f} emb/s  "
                  f"ETA {eta/60:.1f} min  cached={len(cache):,}")
    save_cache(cache)
    print(f"[T6] embed phase done in {(time.time()-t0)/60:.1f} min  "
          f"failed={len(failed)}  missing={len(missing)}")
    if missing[:5]: print(f"  sample missing: {missing[:5]}")
    if failed[:5]:  print(f"  sample failed:  {failed[:5]}")


# ─── PHASE 2: build per-speaker enrolment embeddings ───────────────────────────
def build_enroll_embeddings(enroll: dict[str, list[str]],
                            cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    missing = 0
    for sp, files in enroll.items():
        vecs = []
        for f in files:
            if f in cache:
                v = cache[f].astype(np.float32)
                v = v / (np.linalg.norm(v) + 1e-10)
                vecs.append(v)
        if not vecs:
            missing += 1
            continue
        m = np.mean(np.stack(vecs, axis=0), axis=0)
        m = m / (np.linalg.norm(m) + 1e-10)
        out[sp] = m
    print(f"[T6] built {len(out)} speaker embeddings (missing {missing})")
    return out


# ─── PHASE 3: score every trial ────────────────────────────────────────────────
def phase_score(trials: list[dict],
                enroll_emb: dict[str, np.ndarray],
                cache: dict[str, np.ndarray]) -> None:
    n_skipped = 0
    n_written = 0
    with open(SCORES_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claimed_speaker", "test_file", "attack", "key", "cosine"])
        for t in trials:
            sp   = t["claimed_speaker"]
            test = t["test_file"]
            if sp not in enroll_emb or test not in cache:
                n_skipped += 1
                continue
            m = enroll_emb[sp]
            v = cache[test].astype(np.float32)
            v = v / (np.linalg.norm(v) + 1e-10)
            sim = float(np.dot(m, v))
            w.writerow([sp, test, t["attack"], t["key"], f"{sim:.6f}"])
            n_written += 1
    print(f"[T6] scored {n_written:,} trials, skipped {n_skipped:,}.  "
          f"wrote {SCORES_CSV}")


# ─── PHASE 4: metrics ──────────────────────────────────────────────────────────
def phase_metrics(prod_threshold: float = 0.68) -> None:
    if not SCORES_CSV.exists():
        sys.exit(f"[T6] no scores file: {SCORES_CSV}.  Run --phase score first.")
    bona_target:    list[float] = []
    bona_nontarget: list[float] = []
    spoof_target:   list[float] = []
    spoof_by_attack: dict[str, list[float]] = {}
    with open(SCORES_CSV, encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            s = float(row["cosine"])
            if row["attack"] == "bonafide":
                (bona_target if row["key"] == "target" else bona_nontarget).append(s)
            else:
                spoof_target.append(s)
                spoof_by_attack.setdefault(row["attack"], []).append(s)
    bt = np.asarray(bona_target,    dtype=np.float64)
    bn = np.asarray(bona_nontarget, dtype=np.float64)
    sp = np.asarray(spoof_target,   dtype=np.float64)
    print(f"[T6] bonafide-target   n={len(bt):,}  mean={bt.mean():.3f}")
    print(f"[T6] bonafide-nontgt   n={len(bn):,}  mean={bn.mean():.3f}")
    print(f"[T6] replay-target     n={len(sp):,}  mean={sp.mean():.3f}")

    asv_eer, asv_thr = eer(bt, bn)
    asv_auc          = auc(bt, bn)
    asv_dcf, asv_dcf_thr = min_dcf(bt, bn, p_target=0.01)
    asv_eer_pt, asv_eer_lo, asv_eer_hi = bootstrap_ci(_eer_scalar, bt, bn, n_boot=500)
    asv_auc_pt, asv_auc_lo, asv_auc_hi = bootstrap_ci(_auc_scalar, bt, bn, n_boot=500)

    spf_eer, spf_thr = eer(bt, sp)
    spf_eer_pt, spf_eer_lo, spf_eer_hi = bootstrap_ci(_eer_scalar, bt, sp, n_boot=500)

    spf_far_prod = float((sp >= prod_threshold).mean())
    spf_far_eer  = float((sp >= asv_thr).mean())
    bpcer_prod   = float((bt <  prod_threshold).mean())
    bpcer_eer    = float((bt <  asv_thr).mean())

    per_attack = []
    for atk, scores in sorted(spoof_by_attack.items()):
        arr = np.asarray(scores)
        per_attack.append({
            "attack": atk, "n": len(arr),
            "spf_far_prod": float((arr >= prod_threshold).mean()),
            "spf_far_eer":  float((arr >= asv_thr).mean()),
            "mean": float(arr.mean()),
        })

    try:
        plot_roc(bt, bn, str(ROC_FIG),
                 title=f"T6 — ECAPA ASV (target vs nontarget) — 2019 PA-eval  "
                       f"EER={asv_eer*100:.2f}%")
        plot_det(bt, bn, str(DET_FIG),
                 title=f"T6 — ECAPA ASV DET — 2019 PA-eval  EER={asv_eer*100:.2f}%")
        print(f"[T6] wrote {ROC_FIG}")
        print(f"[T6] wrote {DET_FIG}")
    except Exception as e:
        print(f"[T6] plot skipped: {e}")

    with open(TABLE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "ci_lo", "ci_hi", "note"])
        w.writerow(["ASV_EER_pct",  f"{asv_eer*100:.3f}",
                    f"{asv_eer_lo*100:.3f}", f"{asv_eer_hi*100:.3f}",
                    "target vs nontarget, bonafide trials only"])
        w.writerow(["ASV_AUC",      f"{asv_auc:.5f}",
                    f"{asv_auc_lo:.5f}", f"{asv_auc_hi:.5f}", ""])
        w.writerow(["ASV_EER_thr",  f"{asv_thr:.4f}", "", "", "cosine"])
        w.writerow(["min_DCF",      f"{asv_dcf:.5f}", "", "",
                    f"p_target=0.01, thr={asv_dcf_thr:.4f}"])
        w.writerow(["SPF_EER_pct",  f"{spf_eer*100:.3f}",
                    f"{spf_eer_lo*100:.3f}", f"{spf_eer_hi*100:.3f}",
                    "target vs all-replay (vulnerability)"])
        w.writerow(["SPF_FAR_at_prod_thr_pct", f"{spf_far_prod*100:.3f}",
                    "", "", f"prod threshold={prod_threshold}"])
        w.writerow(["BPCER_at_prod_thr_pct",   f"{bpcer_prod*100:.3f}",
                    "", "", "bona-target rejection at prod thr"])
        w.writerow(["SPF_FAR_at_ASV_EER_thr_pct", f"{spf_far_eer*100:.3f}",
                    "", "", f"ASV-EER thr={asv_thr:.4f}"])
        w.writerow(["BPCER_at_ASV_EER_thr_pct",   f"{bpcer_eer*100:.3f}",
                    "", "", ""])
        w.writerow([])
        w.writerow(["per_attack", "n", "spf_far_prod_pct",
                    "spf_far_at_eer_pct", "mean_cosine"])
        for r in per_attack:
            w.writerow([r["attack"], r["n"],
                        f"{r['spf_far_prod']*100:.3f}",
                        f"{r['spf_far_eer']*100:.3f}",
                        f"{r['mean']:.4f}"])
    print(f"[T6] wrote {TABLE_CSV}")

    print("\n" + "=" * 70)
    print("  T6 — ECAPA-TDNN under ASVspoof 2019 PA-eval replay attack")
    print("=" * 70)
    print(f"  ASV  EER  : {asv_eer*100:6.2f}%  [{asv_eer_lo*100:5.2f}, "
          f"{asv_eer_hi*100:5.2f}]   AUC={asv_auc:.4f}")
    print(f"  ASV  thr  : {asv_thr:6.3f}   min-DCF={asv_dcf:.4f}")
    print(f"  SPF  EER  : {spf_eer*100:6.2f}%  [{spf_eer_lo*100:5.2f}, "
          f"{spf_eer_hi*100:5.2f}]   (target vs replay)")
    print(f"  SPF-FAR @ prod thr {prod_threshold:.2f}  : "
          f"{spf_far_prod*100:6.2f}%   (BPCER={bpcer_prod*100:.2f}%)")
    print(f"  SPF-FAR @ ASV-EER  thr {asv_thr:.3f} : "
          f"{spf_far_eer*100:6.2f}%   (BPCER={bpcer_eer*100:.2f}%)")
    print("  per-attack SPF-FAR @ prod thr (top 20 by n):")
    for r in sorted(per_attack, key=lambda x: -x["n"])[:20]:
        print(f"    {r['attack']:>6s}  n={r['n']:6d}  "
              f"FAR={r['spf_far_prod']*100:6.2f}%  mean={r['mean']:.3f}")
    print("=" * 70)


# ─── CLI ───────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("embed", "score", "metrics", "all"),
                    default="all")
    ap.add_argument("--split", choices=("dev", "eval"), default="eval")
    ap.add_argument("--audio-dir", default=str(EVAL_FLAC),
                    help="Root of extracted PA eval/dev flac (recursive).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Embed only this many unique audio files (smoke test).")
    ap.add_argument("--prod-threshold", type=float,
                    default=voice_ecapa.DEFAULT_THRESHOLD,
                    help="Production cosine threshold to report SPF-FAR at.")
    args = ap.parse_args()

    if args.phase in ("embed", "score", "all"):
        trials = load_trials(args.split)
        enroll = load_enrollment(args.split)

    if args.phase in ("embed", "all"):
        audio_index = discover_flacs(Path(args.audio_dir))
        phase_embed(trials, enroll, audio_index, limit=args.limit)

    if args.phase in ("score", "all"):
        cache = load_cache()
        if not cache:
            sys.exit("[T6] no embeddings cache — run --phase embed first.")
        enroll_emb = build_enroll_embeddings(enroll, cache)
        phase_score(trials, enroll_emb, cache)

    if args.phase in ("metrics", "all"):
        phase_metrics(prod_threshold=args.prod_threshold)


if __name__ == "__main__":
    main()
