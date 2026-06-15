"""
T4' — Voice ML algorithm comparison on ASVspoof 2019 LA-eval bonafide trials.

Answers thesis Objective 3b: "Identify the most suitable ML algorithm
for voice feature extraction and classification".

Earlier draft of this script reported a 2×2 (MFCC|ECAPA) × (cosine|Mahalanobis)
matrix.  This version corrects the framing: MFCC is hand-crafted DSP, not an
ML model, and cosine/Mahalanobis are pure math.  A proper ML algorithm
comparison must have at least one trained ML model in every row.  We compare
seven pipelines, every one of which has a trained ML component.

================================================================
Standards / canonical-source mapping
================================================================
Methodology
    ISO/IEC 19795-1:2021 §10.4 algorithm comparison (technology
    evaluation protocol).  Every candidate uses identical train /
    test partitions, identical input data, and identical metrics.

Dataset
    ASVspoof 2019 LA-eval, BONAFIDE-ONLY trials
    (target ≈ 5,370, nontarget subsampled at 50/speaker).
    Cached ECAPA embeddings and MFCC mean-pool vectors from earlier
    runs (no recomputation of features).

Candidate ML pipelines (seven — feature-extractor × classifier):

  Deep ML feature extractor: ECAPA-TDNN (Desplanques et al. 2020)
    1. ECAPA + cosine similarity            CURRENT PRODUCTION
                                           (ML in the deep feature extractor;
                                            cosine is pure math at score time.)
    2. ECAPA + LDA  (Kenny 2010 style)      ML projection backend.
    3. ECAPA + Random Forest per speaker    Supervised binary classifier.
    4. ECAPA + Gradient Boosting per spkr   Stronger ensemble.
    5. ECAPA + SVM-RBF per speaker          Discriminative kernel classifier.

  Hand-crafted features: MFCC (Davis & Mermelstein 1980)  (no ML here)
                         + ML classifier:
    6. MFCC + Random Forest per speaker     Supervised classical pipeline.
    7. MFCC + Gradient Boosting per speaker Supervised classical pipeline.

(For reference, the GMM-UBM classical SOTA (Reynolds 2000) is *cited* in
the chapter but not re-implemented here — it needs per-frame MFCCs and a
proper MAP-adaptation step, which is out of scope for a thesis-level
comparison when ECAPA already dominates by an order of magnitude.)

Per-speaker classifier training data:
    Positives = the speaker's enrolment-set ECAPA / MFCC vectors (~11).
    Negatives = every OTHER speaker's enrolment-set vectors (~517 total).
Test data = the trial set's test-file vectors.  Strict train/test isolation
(test files were never used to fit any classifier).

Metrics (per ISO/IEC 19795-1):
    EER  — Equal Error Rate (with 95 % bootstrap CI, 500 resamples)
    AUC  — Area Under ROC
================================================================

Outputs (chapter4_output/):
  tables/table_4_3_2_voice_algorithm_comparison.csv
  raw_csv/t4_voice_algorithm_comparison_scores.csv
  figures/fig_4_3_2_voice_algorithm_comparison_eer.png
"""
from __future__ import annotations

import csv
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from reporting.biometric_metrics import (
    auc, bootstrap_ci, eer, _eer_scalar, _auc_scalar,
)
from evaluate_asvspoof2019_la import (
    CACHE_NPZ, load_enrollment, load_trials,
)

OUT_DIR    = Path(HERE) / "chapter4_output"
TBL_PATH   = OUT_DIR / "tables"  / "table_4_3_2_voice_algorithm_comparison.csv"
RAW_PATH   = OUT_DIR / "raw_csv" / "t4_voice_algorithm_comparison_scores.csv"
FIG_PATH   = OUT_DIR / "figures" / "fig_4_3_2_voice_algorithm_comparison_eer.png"
MFCC_CACHE = Path(HERE) / "data" / "asvspoof2019_LA" / "mfcc_eval_cache.npz"
for p in (TBL_PATH.parent, RAW_PATH.parent, FIG_PATH.parent):
    p.mkdir(parents=True, exist_ok=True)

MAX_NONTARGET_PER_SPEAKER = 50
SEED = 42


# ─── Loading caches ────────────────────────────────────────────────────
def load_npz_cache(path: Path, label: str) -> Dict[str, np.ndarray]:
    if not path.exists():
        sys.exit(f"[T4'] {label} cache missing: {path}\n"
                 f"       Run an earlier T4 / T4' script first to build it.")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ─── Subsampling ───────────────────────────────────────────────────────
def build_subsampled_trials(trials: List[Dict],
                            rng: random.Random) -> List[Dict]:
    bona_target    = [t for t in trials if t["attack"] == "bonafide"
                                       and t["key"] == "target"]
    bona_nontarget = [t for t in trials if t["attack"] == "bonafide"
                                       and t["key"] == "nontarget"]
    by_speaker: Dict[str, List[Dict]] = {}
    for t in bona_nontarget:
        by_speaker.setdefault(t["claimed_speaker"], []).append(t)
    sampled_nt: List[Dict] = []
    for sp, ts in by_speaker.items():
        rng.shuffle(ts)
        sampled_nt.extend(ts[:MAX_NONTARGET_PER_SPEAKER])
    out = bona_target + sampled_nt
    print(f"[T4'] subsampled: {len(bona_target):,} target + "
          f"{len(sampled_nt):,} nontarget = {len(out):,} trials")
    return out


# ─── Helpers ───────────────────────────────────────────────────────────
def l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v); return v if n < 1e-10 else v / n


def speaker_mean(enroll: Dict[str, List[str]],
                 cache: Dict[str, np.ndarray],
                 normalise: bool) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for sp, files in enroll.items():
        vs = []
        for f in files:
            if f in cache:
                v = cache[f].astype(np.float32)
                if normalise:
                    v = l2(v)
                vs.append(v)
        if not vs:
            continue
        m = np.mean(np.stack(vs, axis=0), axis=0)
        if normalise:
            m = l2(m)
        out[sp] = m
    return out


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ─── ML training ───────────────────────────────────────────────────────
def build_supervised_classifiers(
    enroll: Dict[str, List[str]],
    cache: Dict[str, np.ndarray],
    clf_factory,
    name: str,
) -> Dict[str, Pipeline]:
    """Per-speaker supervised binary classifier:
        positives = the speaker's enrolment vectors
        negatives = every OTHER speaker's enrolment vectors (pooled)
    """
    # Build a flat (X, sp) corpus of enrolment vectors.
    all_X: List[np.ndarray] = []
    all_sp: List[str] = []
    for sp, files in enroll.items():
        for f in files:
            if f in cache:
                all_X.append(cache[f].astype(np.float32))
                all_sp.append(sp)
    all_X_np = np.stack(all_X, axis=0)
    all_sp_np = np.array(all_sp)

    out: Dict[str, Pipeline] = {}
    for sp in sorted(set(all_sp_np.tolist())):
        mask_pos = all_sp_np == sp
        mask_neg = ~mask_pos
        X_pos = all_X_np[mask_pos]
        X_neg = all_X_np[mask_neg]
        if len(X_pos) < 2 or len(X_neg) < 2:
            continue
        X = np.vstack([X_pos, X_neg])
        y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    clf_factory()),
        ])
        pipe.fit(X, y)
        out[sp] = pipe
    print(f"[T4'] trained {len(out)} per-speaker classifiers: {name}")
    return out


def supervised_score(pipe: Pipeline, x: np.ndarray) -> float:
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return float(pipe.predict_proba(x.reshape(1, -1))[0, 1])
    d = pipe.decision_function(x.reshape(1, -1))
    return float(1.0 / (1.0 + np.exp(-d[0])))


def build_lda(enroll: Dict[str, List[str]],
              cache: Dict[str, np.ndarray]) -> Tuple[LinearDiscriminantAnalysis,
                                                     Dict[str, np.ndarray]]:
    """Global LDA fitted on every enrolment vector with speaker labels.
       Returns the fitted LDA and the projected speaker-mean dict."""
    X: List[np.ndarray] = []
    y: List[str] = []
    for sp, files in enroll.items():
        for f in files:
            if f in cache:
                X.append(cache[f].astype(np.float32))
                y.append(sp)
    X_np = np.stack(X, axis=0)
    y_np = np.array(y)
    lda = LinearDiscriminantAnalysis()
    lda.fit(X_np, y_np)
    # Build projected speaker means.
    speaker_proj: Dict[str, np.ndarray] = {}
    for sp in sorted(set(y_np.tolist())):
        mu = X_np[y_np == sp].mean(axis=0)
        speaker_proj[sp] = l2(lda.transform(mu.reshape(1, -1))[0])
    return lda, speaker_proj


# ─── Main ──────────────────────────────────────────────────────────────
def main() -> None:
    rng = random.Random(SEED)

    print("[T4'] loading protocol + caches …")
    trials = load_trials("eval")
    enroll = load_enrollment("eval")
    ecapa  = load_npz_cache(CACHE_NPZ,   "ECAPA")
    mfcc   = load_npz_cache(MFCC_CACHE,  "MFCC")
    print(f"[T4'] ECAPA cache: {len(ecapa):,}  MFCC cache: {len(mfcc):,}")

    subset = build_subsampled_trials(trials, rng)

    # Cosine/LDA template means.
    ecapa_means = speaker_mean(enroll, ecapa, normalise=True)
    print("[T4'] building LDA on ECAPA …")
    ecapa_lda, ecapa_lda_means = build_lda(enroll, ecapa)
    print("[T4'] LDA fitted on ECAPA — output dim:", ecapa_lda_means[next(iter(ecapa_lda_means))].shape)

    # Supervised classifiers — train once per speaker.
    print("[T4'] training ECAPA supervised classifiers …")
    ecapa_rf  = build_supervised_classifiers(enroll, ecapa,
                lambda: RandomForestClassifier(n_estimators=200,
                    class_weight="balanced", random_state=SEED, n_jobs=-1),
                "ECAPA + RF")
    ecapa_gbm = build_supervised_classifiers(enroll, ecapa,
                lambda: GradientBoostingClassifier(n_estimators=200,
                    max_depth=3, random_state=SEED),
                "ECAPA + GBM")
    ecapa_svm = build_supervised_classifiers(enroll, ecapa,
                lambda: SVC(kernel="rbf", gamma="scale",
                    probability=True, class_weight="balanced",
                    random_state=SEED),
                "ECAPA + SVM-RBF")

    print("[T4'] training MFCC supervised classifiers …")
    mfcc_rf  = build_supervised_classifiers(enroll, mfcc,
                lambda: RandomForestClassifier(n_estimators=200,
                    class_weight="balanced", random_state=SEED, n_jobs=-1),
                "MFCC + RF")
    mfcc_gbm = build_supervised_classifiers(enroll, mfcc,
                lambda: GradientBoostingClassifier(n_estimators=200,
                    max_depth=3, random_state=SEED),
                "MFCC + GBM")

    ALGS = [
        "ECAPA + cosine",
        "ECAPA + LDA",
        "ECAPA + Random Forest",
        "ECAPA + Gradient Boosting",
        "ECAPA + SVM-RBF",
        "MFCC + Random Forest",
        "MFCC + Gradient Boosting",
    ]
    scores: Dict[str, Dict[str, List[float]]] = {
        a: {"target": [], "nontarget": []} for a in ALGS
    }

    raw_rows: List[Tuple[str, str, str, str, float]] = []
    skipped = 0
    for t in subset:
        sp  = t["claimed_speaker"]
        seg = t["test_file"]
        key = t["key"]
        if seg not in ecapa or seg not in mfcc:
            skipped += 1; continue
        if sp not in ecapa_means or sp not in ecapa_lda_means:
            skipped += 1; continue

        ev = l2(ecapa[seg].astype(np.float32))
        mv = mfcc[seg].astype(np.float32)

        # 1. ECAPA + cosine
        s1 = cos(ecapa_means[sp], ev)

        # 2. ECAPA + LDA  (project test vector, cosine in LDA space)
        ev_p = l2(ecapa_lda.transform(ecapa[seg].astype(np.float32).reshape(1, -1))[0])
        s2 = cos(ecapa_lda_means[sp], ev_p)

        # 3, 4, 5  supervised on ECAPA
        s3 = supervised_score(ecapa_rf[sp],  ecapa[seg].astype(np.float32))   if sp in ecapa_rf  else float("nan")
        s4 = supervised_score(ecapa_gbm[sp], ecapa[seg].astype(np.float32))   if sp in ecapa_gbm else float("nan")
        s5 = supervised_score(ecapa_svm[sp], ecapa[seg].astype(np.float32))   if sp in ecapa_svm else float("nan")

        # 6, 7  supervised on MFCC
        s6 = supervised_score(mfcc_rf[sp],   mv)  if sp in mfcc_rf  else float("nan")
        s7 = supervised_score(mfcc_gbm[sp],  mv)  if sp in mfcc_gbm else float("nan")

        for alg, s in zip(ALGS, [s1, s2, s3, s4, s5, s6, s7]):
            if np.isfinite(s):
                scores[alg][key].append(s)
                raw_rows.append((sp, seg, alg, key, s))

    print(f"[T4'] scored {len(raw_rows):,} (trial × algorithm) score rows. "
          f"Skipped: {skipped}")

    # ─── Aggregate ──────────────────────────────────────────────
    agg = []
    for alg in ALGS:
        g = np.asarray(scores[alg]["target"],    dtype=np.float64)
        i = np.asarray(scores[alg]["nontarget"], dtype=np.float64)
        if len(g) < 2 or len(i) < 2:
            continue
        eer_v, _ = eer(g, i); auc_v = auc(g, i)
        eer_pt, eer_lo, eer_hi = bootstrap_ci(_eer_scalar, g, i, n_boot=500)
        auc_pt, auc_lo, auc_hi = bootstrap_ci(_auc_scalar, g, i, n_boot=500)
        # Tag the ML role of every component.
        ml_role = {
            "ECAPA + cosine":             "ML feature extractor (ECAPA)",
            "ECAPA + LDA":                "ML feature extractor + ML linear backend",
            "ECAPA + Random Forest":      "ML feature extractor + ML supervised classifier",
            "ECAPA + Gradient Boosting":  "ML feature extractor + ML supervised classifier",
            "ECAPA + SVM-RBF":            "ML feature extractor + ML supervised classifier",
            "MFCC + Random Forest":       "Hand-crafted features + ML supervised classifier",
            "MFCC + Gradient Boosting":   "Hand-crafted features + ML supervised classifier",
        }[alg]
        agg.append({"algorithm": alg, "ml_role": ml_role,
                    "n_target": len(g), "n_nontarget": len(i),
                    "eer": eer_v, "eer_ci": (eer_lo, eer_hi),
                    "auc": auc_v, "auc_ci": (auc_lo, auc_hi)})

    agg.sort(key=lambda r: r["eer"])
    winner = agg[0]["algorithm"]

    # ─── Raw CSV ────────────────────────────────────────────────
    with open(RAW_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claimed_speaker", "test_file", "algorithm",
                    "label", "score"])
        for sp, seg, alg, lab, s in raw_rows:
            w.writerow([sp, seg, alg, lab, f"{s:.6f}"])
    print(f"[T4'] wrote {RAW_PATH}")

    # ─── Summary table ──────────────────────────────────────────
    with open(TBL_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "algorithm", "ml_role", "iso_standard",
                    "eer_pct", "eer_ci_lo_pct", "eer_ci_hi_pct",
                    "auc", "auc_ci_lo", "auc_ci_hi",
                    "n_target", "n_nontarget", "selected"])
        iso = "ISO 19795-1 §10.4 algorithm comparison"
        for rank, r in enumerate(agg, 1):
            w.writerow([
                rank, r["algorithm"], r["ml_role"], iso,
                f"{r['eer']*100:.3f}",
                f"{r['eer_ci'][0]*100:.3f}", f"{r['eer_ci'][1]*100:.3f}",
                f"{r['auc']:.5f}",
                f"{r['auc_ci'][0]:.5f}", f"{r['auc_ci'][1]:.5f}",
                r["n_target"], r["n_nontarget"],
                "WINNER" if r["algorithm"] == winner else "",
            ])
    print(f"[T4'] wrote {TBL_PATH}")

    # ─── Figure ─────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = [r["algorithm"] for r in agg]
        eers   = [r["eer"]*100 for r in agg]
        lo     = [(r["eer"] - r["eer_ci"][0])*100 for r in agg]
        hi     = [(r["eer_ci"][1] - r["eer"])*100 for r in agg]
        colours = ["#2ca02c" if r["algorithm"] == winner else
                   ("#1f77b4" if r["algorithm"].startswith("ECAPA") else "#ff7f0e")
                   for r in agg]
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        x = np.arange(len(labels))
        ax.bar(x, eers, yerr=[lo, hi], color=colours, capsize=4,
               edgecolor="black", linewidth=0.6)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right",
                                              fontsize=8)
        ax.set_ylabel("EER (%) ± 95 % bootstrap CI")
        ax.set_title("T4' — Voice ML algorithm comparison "
                     "(ASVspoof 2019 LA-eval bonafide)")
        ax.grid(True, axis="y", alpha=0.3)
        for xi, e in zip(x, eers):
            ax.text(xi, e + 0.3, f"{e:.2f}%", ha="center", fontsize=8)
        fig.tight_layout(); fig.savefig(FIG_PATH, dpi=150); plt.close(fig)
        print(f"[T4'] wrote {FIG_PATH}")
    except Exception as e:
        print(f"[T4'] plot skipped: {e}")

    # ─── Console summary ────────────────────────────────────────
    print("\n" + "=" * 100)
    print("  T4' — Voice ML algorithm comparison (ASVspoof 2019 LA-eval bonafide)")
    print("=" * 100)
    print(f"  {'rank':>4}  {'algorithm':<28}  "
          f"{'EER':>22}  {'AUC':>8}  {'sel.':>7}")
    print("  " + "-" * 90)
    for rank, r in enumerate(agg, 1):
        eer_str = (f"{r['eer']*100:6.2f}%  "
                   f"[{r['eer_ci'][0]*100:5.2f}, {r['eer_ci'][1]*100:5.2f}]")
        sel = "WINNER" if r["algorithm"] == winner else ""
        print(f"  {rank:>4}  {r['algorithm']:<28}  {eer_str:>22}  "
              f"{r['auc']:.4f}  {sel:>7}")
    print("=" * 100)
    print(f"  Selected for production: {winner}")
    print("=" * 100)


if __name__ == "__main__":
    main()
