"""
T1' — Keystroke ML algorithm comparison on the CMU benchmark.

Answers thesis Objective 3a: "Identify the most suitable ML algorithm
for keystroke feature extraction and classification" by training six
candidate algorithms on the same data and evaluating them on the same
trials.

================================================================
Standards / canonical-source mapping
================================================================
Methodology
    ISO/IEC 19795-1:2021 §10.4 algorithm comparison (technology
    evaluation protocol).  Every candidate uses identical train /
    test partitions, identical features, and identical metrics.

Dataset
    Killourhy, K. S., & Maxion, R. A. (2009).
    "Comparing Anomaly-Detection Algorithms for Keystroke Dynamics."
    IEEE/IFIP DSN-2009.  DSL-StrongPasswordData.csv.

Candidate algorithms (six, mix of one-class + supervised):
    1. SCALED MANHATTAN
       - Killourhy & Maxion 2009 best-published baseline (~9.6% EER).
       - One-class: trains on genuine reps only.
       - Score = - Σ |x_i − μ_i| / σ_i
    2. MAHALANOBIS DISTANCE
       - Classical distance-based one-class verifier.
       - Score = -sqrt((x-μ)' Σ⁻¹ (x-μ))
    3. RANDOM FOREST (Model B current production)
       - sklearn RandomForestClassifier with 200 estimators.
       - Supervised: 200 genuine + 5 reps × N impostors as negatives.
    4. GRADIENT BOOSTING (GBM)
       - sklearn GradientBoostingClassifier, 200 estimators.
       - Stronger ensemble alternative to RF.
    5. SVM (RBF kernel)
       - Classical discriminative classifier.
    6. k-NEAREST NEIGHBOURS (k=5)
       - Memory-based baseline.

Metrics (per ISO/IEC 19795-1):
    EER (Equal Error Rate)
    AUC (Area Under ROC)
    FAR @ 1 % FRR
    FRR @ 1 % FAR
================================================================

Outputs (chapter4_output/):
  tables/table_4_2_4_algorithm_comparison.csv
  raw_csv/t1_algorithm_comparison_scores.csv
  figures/fig_4_2_4_algorithm_comparison_eer.png
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate_cmu_keystroke import load_cmu_per_rep
from reporting.biometric_metrics import (
    auc, bootstrap_ci, eer, far_at_frr, frr_at_far, _eer_scalar, _auc_scalar,
)

OUT_DIR = os.path.join(HERE, "chapter4_output")
TBL_DIR = os.path.join(OUT_DIR, "tables")
FIG_DIR = os.path.join(OUT_DIR, "figures")
RAW_DIR = os.path.join(OUT_DIR, "raw_csv")
for d in (TBL_DIR, FIG_DIR, RAW_DIR):
    os.makedirs(d, exist_ok=True)


# ─── One-class scorers ──────────────────────────────────────────────────
class ScaledManhattan:
    """K&M 2009 best-published baseline.

      d(x) = Σ |x_i − μ_i| / σ_i
      Score = -d(x)   (higher = closer to genuine centroid)
    """
    name = "Scaled-Manhattan"

    def fit(self, X_gen: np.ndarray) -> "ScaledManhattan":
        self.mu_    = X_gen.mean(axis=0)
        self.sigma_ = X_gen.std(axis=0) + 1e-9
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        dist = np.sum(np.abs(X - self.mu_) / self.sigma_, axis=1)
        return -dist


class Mahalanobis:
    """Mahalanobis distance scorer (one-class, regularised covariance).

      d²(x) = (x − μ)' Σ⁻¹ (x − μ)
      Σ is regularised by adding ε·I (Tikhonov) for numerical stability.
    """
    name = "Mahalanobis"

    def fit(self, X_gen: np.ndarray, eps: float = 1e-3) -> "Mahalanobis":
        self.mu_ = X_gen.mean(axis=0)
        C = np.cov(X_gen, rowvar=False)
        if C.ndim == 0:
            C = np.array([[float(C)]])
        C = C + eps * np.eye(C.shape[0])
        self.Cinv_ = np.linalg.pinv(C)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        diff = X - self.mu_
        # vectorised x' Cinv x
        d2 = np.einsum("ij,jk,ik->i", diff, self.Cinv_, diff)
        d2 = np.clip(d2, 0.0, None)
        return -np.sqrt(d2)


# ─── Supervised scorers ────────────────────────────────────────────────
def _supervised_pipeline(clf) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


class SupervisedWrap:
    """Wraps a supervised sklearn classifier as a scorer.

       Training uses 200 genuine + per-subject 5 impostor reps from every
       other subject (the same partition the production T1 uses).
    """
    def __init__(self, pipe: Pipeline, name: str):
        self.pipe_ = pipe
        self.name  = name

    def fit(self, X_gen: np.ndarray, X_imp: np.ndarray) -> "SupervisedWrap":
        X = np.vstack([X_gen, X_imp])
        y = np.concatenate([np.ones(len(X_gen)), np.zeros(len(X_imp))])
        self.pipe_.fit(X, y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        clf = self.pipe_.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            return self.pipe_.predict_proba(X)[:, 1]
        # SVC without probability=True -> use decision function
        d = self.pipe_.decision_function(X)
        # Map to [0, 1] via sigmoid so threshold semantics align.
        return 1.0 / (1.0 + np.exp(-d))


def build_algorithms() -> Dict[str, callable]:
    """Returns a dict {algorithm_name: factory(X_gen, X_imp) -> scorer}."""
    def make_scaled_manh(X_gen, X_imp):
        return ScaledManhattan().fit(X_gen)

    def make_mahalanobis(X_gen, X_imp):
        return Mahalanobis().fit(X_gen)

    def make_rf(X_gen, X_imp):
        return SupervisedWrap(
            _supervised_pipeline(RandomForestClassifier(
                n_estimators=200, max_depth=None, min_samples_leaf=2,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )), "Random Forest").fit(X_gen, X_imp)

    def make_gbm(X_gen, X_imp):
        return SupervisedWrap(
            _supervised_pipeline(GradientBoostingClassifier(
                n_estimators=200, max_depth=3, random_state=42,
            )), "Gradient Boosting").fit(X_gen, X_imp)

    def make_svm(X_gen, X_imp):
        return SupervisedWrap(
            _supervised_pipeline(SVC(
                kernel="rbf", gamma="scale", probability=True,
                class_weight="balanced", random_state=42,
            )), "SVM-RBF").fit(X_gen, X_imp)

    def make_knn(X_gen, X_imp):
        return SupervisedWrap(
            _supervised_pipeline(KNeighborsClassifier(
                n_neighbors=5, weights="distance", n_jobs=-1,
            )), "k-NN").fit(X_gen, X_imp)

    return {
        "Scaled-Manhattan":   make_scaled_manh,
        "Mahalanobis":        make_mahalanobis,
        "Random Forest":      make_rf,
        "Gradient Boosting":  make_gbm,
        "SVM-RBF":            make_svm,
        "k-NN":               make_knn,
    }


# ─── Per-subject evaluation ────────────────────────────────────────────
def evaluate_subject(
    target: str,
    data: Dict[str, np.ndarray],
    algorithms: Dict[str, callable],
) -> Dict[str, Dict]:
    X_gen = data[target]
    if X_gen.shape[0] < 400:
        return {}
    train_gen = X_gen[:200]
    test_gen  = X_gen[200:400]

    train_imp_rows, test_imp_rows = [], []
    for sub, X in data.items():
        if sub == target or X.shape[0] < 10:
            continue
        train_imp_rows.append(X[:5])
        test_imp_rows.append(X[5:10])
    train_imp = np.vstack(train_imp_rows)
    test_imp  = np.vstack(test_imp_rows)

    results: Dict[str, Dict] = {}
    for name, factory in algorithms.items():
        try:
            scorer = factory(train_gen, train_imp)
            gen_scores = scorer.score(test_gen)
            imp_scores = scorer.score(test_imp)
            eer_v, eer_t = eer(gen_scores, imp_scores)
            auc_v        = auc(gen_scores, imp_scores)
            far_1, _     = far_at_frr(gen_scores, imp_scores, 0.01)
            frr_1, _     = frr_at_far(gen_scores, imp_scores, 0.01)
            results[name] = {
                "eer":             eer_v,
                "eer_thr":         eer_t,
                "auc":             auc_v,
                "far_at_1pct_frr": far_1,
                "frr_at_1pct_far": frr_1,
                "_gen":            gen_scores,
                "_imp":            imp_scores,
            }
        except Exception as e:
            print(f"    ! {name} failed on {target}: {e}")
            results[name] = {"eer": float("nan"), "auc": float("nan"),
                             "far_at_1pct_frr": float("nan"),
                             "frr_at_1pct_far": float("nan"),
                             "_gen": np.array([]), "_imp": np.array([])}
    return results


# ─── Main ──────────────────────────────────────────────────────────────
def main() -> None:
    print("[T1'] Loading CMU per-rep features...")
    data = load_cmu_per_rep()
    subjects = sorted([s for s, v in data.items() if v.shape[0] >= 400])
    print(f"[T1'] Subjects with >=400 reps: {len(subjects)}")

    algorithms = build_algorithms()
    print(f"[T1'] Algorithms to compare: {list(algorithms.keys())}")

    # Per-subject, per-algorithm results.
    per_subject: Dict[str, Dict[str, Dict]] = {}
    pooled_gen: Dict[str, List[np.ndarray]] = defaultdict(list)
    pooled_imp: Dict[str, List[np.ndarray]] = defaultdict(list)

    raw_path = os.path.join(RAW_DIR, "t1_algorithm_comparison_scores.csv")
    raw_f = open(raw_path, "w", newline="", encoding="utf-8")
    raw_w = csv.writer(raw_f)
    raw_w.writerow(["subject", "algorithm", "label", "score"])

    for i, s in enumerate(subjects, 1):
        res = evaluate_subject(s, data, algorithms)
        if not res:
            continue
        per_subject[s] = res
        for name, r in res.items():
            for sc in r["_gen"]:
                raw_w.writerow([s, name, "genuine",  f"{sc:.6f}"])
            for sc in r["_imp"]:
                raw_w.writerow([s, name, "impostor", f"{sc:.6f}"])
            pooled_gen[name].append(r["_gen"])
            pooled_imp[name].append(r["_imp"])
        rep = "  ".join(f"{name}: {r['eer']*100:5.2f}%"
                        for name, r in res.items())
        print(f"  [{i:>2}/{len(subjects)}] {s}: {rep}")

    raw_f.close()
    print(f"[T1'] wrote {raw_path}")

    # ─── Aggregate ──────────────────────────────────────────────
    agg_rows: List[Dict] = []
    for name in algorithms:
        eers = np.array([per_subject[s][name]["eer"] for s in per_subject
                         if np.isfinite(per_subject[s][name]["eer"])])
        aucs = np.array([per_subject[s][name]["auc"] for s in per_subject
                         if np.isfinite(per_subject[s][name]["auc"])])
        far1 = np.array([per_subject[s][name]["far_at_1pct_frr"] for s in per_subject
                         if np.isfinite(per_subject[s][name]["far_at_1pct_frr"])])
        frr1 = np.array([per_subject[s][name]["frr_at_1pct_far"] for s in per_subject
                         if np.isfinite(per_subject[s][name]["frr_at_1pct_far"])])

        pooled_g = np.concatenate(pooled_gen[name]) if pooled_gen[name] else np.array([])
        pooled_i = np.concatenate(pooled_imp[name]) if pooled_imp[name] else np.array([])
        if len(pooled_g) > 1 and len(pooled_i) > 1:
            eer_pt, eer_lo, eer_hi = bootstrap_ci(_eer_scalar, pooled_g, pooled_i, n_boot=500)
            auc_pt, auc_lo, auc_hi = bootstrap_ci(_auc_scalar, pooled_g, pooled_i, n_boot=500)
        else:
            eer_pt = eer_lo = eer_hi = auc_pt = auc_lo = auc_hi = float("nan")

        agg_rows.append({
            "algorithm":    name,
            "n_subjects":   len(eers),
            "mean_eer":     float(eers.mean()) if len(eers) else float("nan"),
            "std_eer":      float(eers.std())  if len(eers) else float("nan"),
            "min_eer":      float(eers.min())  if len(eers) else float("nan"),
            "max_eer":      float(eers.max())  if len(eers) else float("nan"),
            "pooled_eer":   eer_pt, "pooled_eer_lo": eer_lo, "pooled_eer_hi": eer_hi,
            "mean_auc":     float(aucs.mean()) if len(aucs) else float("nan"),
            "pooled_auc":   auc_pt, "pooled_auc_lo": auc_lo, "pooled_auc_hi": auc_hi,
            "mean_far_at_1pct_frr": float(far1.mean()) if len(far1) else float("nan"),
            "mean_frr_at_1pct_far": float(frr1.mean()) if len(frr1) else float("nan"),
        })

    # Rank by pooled EER (lower = better).
    agg_rows.sort(key=lambda r: r["pooled_eer"]
                  if np.isfinite(r["pooled_eer"]) else 1e9)
    winner = agg_rows[0]["algorithm"]

    # ─── Table 4.2.4 ─────────────────────────────────────────────
    tbl_path = os.path.join(TBL_DIR, "table_4_2_4_algorithm_comparison.csv")
    with open(tbl_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "algorithm", "iso_standard",
                    "mean_eer_pct", "std_eer_pct",
                    "pooled_eer_pct", "pooled_eer_ci_lo_pct", "pooled_eer_ci_hi_pct",
                    "mean_auc", "pooled_auc",
                    "mean_far_at_1pct_frr_pct",
                    "mean_frr_at_1pct_far_pct",
                    "n_subjects", "selected"])
        iso = "ISO 19795-1 §10.4 algorithm comparison"
        for rank, r in enumerate(agg_rows, 1):
            w.writerow([
                rank, r["algorithm"], iso,
                f"{r['mean_eer']*100:.3f}", f"{r['std_eer']*100:.3f}",
                f"{r['pooled_eer']*100:.3f}",
                f"{r['pooled_eer_lo']*100:.3f}", f"{r['pooled_eer_hi']*100:.3f}",
                f"{r['mean_auc']:.4f}", f"{r['pooled_auc']:.4f}",
                f"{r['mean_far_at_1pct_frr']*100:.3f}",
                f"{r['mean_frr_at_1pct_far']*100:.3f}",
                r["n_subjects"],
                "WINNER" if r["algorithm"] == winner else "",
            ])
    print(f"[T1'] wrote {tbl_path}")

    # ─── Figure: side-by-side EER bar chart ────────────────────
    fig_path = os.path.join(FIG_DIR, "fig_4_2_4_algorithm_comparison_eer.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [r["algorithm"] for r in agg_rows]
        means  = [r["mean_eer"]*100 for r in agg_rows]
        stds   = [r["std_eer"]*100  for r in agg_rows]
        colours = ["#2ca02c" if r["algorithm"] == winner else "#1f77b4"
                   for r in agg_rows]

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        x = np.arange(len(labels))
        ax.bar(x, means, yerr=stds, color=colours, capsize=4,
               edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylabel("EER (%) ± std across subjects")
        ax.set_title("T1' — Keystroke algorithm comparison on CMU "
                     f"(n={agg_rows[0]['n_subjects']} subjects)")
        ax.grid(True, axis="y", alpha=0.3)
        for xi, m, s in zip(x, means, stds):
            ax.text(xi, m + s + 0.3, f"{m:.2f}%", ha="center",
                    fontsize=9)
        # K&M 2009 reference line at 9.6%
        ax.axhline(9.6, color="grey", linewidth=0.8, linestyle="--",
                   label="K&M 2009 reference (9.6%)")
        ax.legend(loc="upper right")
        fig.tight_layout(); fig.savefig(fig_path, dpi=150); plt.close(fig)
        print(f"[T1'] wrote {fig_path}")
    except Exception as e:
        print(f"[T1'] plot skipped: {e}")

    # ─── Console summary ────────────────────────────────────────
    print("\n" + "=" * 86)
    print(f"  T1' — Keystroke algorithm comparison on CMU "
          f"({len(per_subject)} subjects)")
    print("=" * 86)
    print(f"  {'rank':>4}  {'algorithm':<20}  "
          f"{'pooled EER':>12}  {'mean EER':>10}  {'AUC':>7}  {'sel.':>7}")
    print("  " + "-" * 76)
    for rank, r in enumerate(agg_rows, 1):
        eer_str = (f"{r['pooled_eer']*100:6.2f}%  "
                   f"[{r['pooled_eer_lo']*100:5.2f}, {r['pooled_eer_hi']*100:5.2f}]")
        mean_str = f"{r['mean_eer']*100:6.2f}% ±{r['std_eer']*100:.2f}"
        auc_str  = f"{r['mean_auc']:.4f}"
        sel = "WINNER" if r["algorithm"] == winner else ""
        print(f"  {rank:>4}  {r['algorithm']:<20}  {eer_str:>12}  "
              f"{mean_str}  {auc_str:>7}  {sel:>7}")
    print("=" * 86)
    print(f"  Reference: Killourhy & Maxion 2009 scaled-Manhattan ≈ 9.60 % EER")
    print(f"  Selected for production: {winner}")
    print("=" * 86)


if __name__ == "__main__":
    main()
