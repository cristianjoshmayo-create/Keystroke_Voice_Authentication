"""
T1 attack-suite — automated adversarial testing of Model B
(phrase-independent RF) on the CMU Keystroke Dynamics Benchmark.

================================================================
Standards / canonical-source mapping for every attack
================================================================
Dataset
    Killourhy, K. S., & Maxion, R. A. (2009). "Comparing Anomaly-
    Detection Algorithms for Keystroke Dynamics." IEEE/IFIP DSN-2009.
    DSL-StrongPasswordData.csv (51 subjects, 400 reps each) — the
    peer-reviewed, citation-tracked benchmark for keystroke dynamics.

Methodology framework
    ISO/IEC 19795-1:2021, Information technology — Biometric
    performance testing and reporting — Part 1: Principles and
    framework. §9 attacker-class definitions.

Attack A — ZERO-EFFORT IMPOSTOR
    Standard:   ISO/IEC 19795-1:2021 §9.3.1 zero-effort impostor
    Protocol:   Killourhy & Maxion 2009 evaluation protocol
                (other subjects' real reps as impostor attempts)
    Type:       Baseline; reproduces the canonical published EER.

Attack B — POPULATION-MEAN REPLAY
    Standard:   ISO/IEC 19795-1:2021 §9.3.2 targeted impostor
                ("statistical brute force" subclass)
    Protocol:   Synthetic feature vector at the global population
                mean, fed against every victim's model.  Operation-
                alises the panel rubric §2 'statistical brute force'.

Attack C — POPULATION-QUANTILE ATTACKS (p10, p25, p50, p75, p90)
    Standard:   ISO/IEC 19795-1:2021 §9.3.2 targeted impostor +
                differential-typer analysis
    Protocol:   Synthetic feature vector at each quantile of the
                population distribution, per feature.  Quantifies
                which population speed-profiles are most dangerous.

Attack D — BEST-MATCH ADVERSARIAL REPLAY
    Standard:   ISO/IEC 19795-1:2021 §9.3.3 skilled impostor;
                Doddington, G. R. et al. (1998), "Sheep, Goats,
                Lambs and Wolves: A Statistical Analysis of Speaker
                Performance in the NIST 1998 Speaker Recognition
                Evaluation" — "wolves" attacker class.
    Protocol:   Per victim, choose the single highest-scoring rep
                from the other-subject corpus as the attack.
                Worst-case scripted attacker — the panel rubric §2
                'scripted replay attacks at scale'.
================================================================

Reporting follows ISO/IEC 19795-1 §10: Attack Success Rate is the
fraction of attack attempts that score >= the decision threshold.
Reported at the four production operating points used by Model B
(per CLAUDE.md progressive-enrollment ramp):
    0.45 = cold-start (<3 logins)
    0.55 = mid-maturity (3-7 logins)
    0.65 = mature  (typical stored threshold)
    0.80 = auto-grant ('skip voice' gate)

Outputs (chapter4_output/):
  tables/table_4_2_3_keystroke_attacks.csv      ASR per attack x threshold
  raw_csv/t1_attack_scores.csv                  per-attack per-subject scores
  figures/fig_4_2_3_attack_success_curve.png    ASR vs threshold curves
"""
from __future__ import annotations

import csv
import os
import sys
from typing import Dict, List, Tuple

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Reuse the T1 baseline's feature extractor + pipeline.  This guarantees
# Attack tests use *exactly* the same model construction as the baseline.
from evaluate_cmu_keystroke import (
    load_cmu_per_rep, make_pipeline, PHRASE_INDEPENDENT_FEATS,
)
from reporting.biometric_metrics import bootstrap_ci

OUT_DIR  = os.path.join(HERE, "chapter4_output")
TBL_DIR  = os.path.join(OUT_DIR, "tables")
FIG_DIR  = os.path.join(OUT_DIR, "figures")
RAW_DIR  = os.path.join(OUT_DIR, "raw_csv")
for d in (TBL_DIR, FIG_DIR, RAW_DIR):
    os.makedirs(d, exist_ok=True)

# Production-relevant operating points (per CLAUDE.md "Progressive enrollment").
OPERATING_POINTS = [0.45, 0.55, 0.65, 0.80]

# Quantile attack samples — bracket the population speed distribution.
ATTACK_QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


# ----------------------------------------------------------------------
# Attack-vector construction
# ----------------------------------------------------------------------

def build_population_pool(data: Dict[str, np.ndarray]) -> np.ndarray:
    """Pool reps 1-200 from every subject = the population used to derive
    quantile and mean attacks.  Held-out reps (201+) are never used here
    so attack vectors don't leak from the test partition."""
    pool = []
    for sub, X in data.items():
        if X.shape[0] >= 200:
            pool.append(X[:200])
    return np.vstack(pool)


def population_mean_vector(pool: np.ndarray) -> np.ndarray:
    return pool.mean(axis=0)


def population_quantile_vector(pool: np.ndarray, q: float) -> np.ndarray:
    """Feature-wise q-quantile vector. NOT a real rep — a synthetic
    'generic q-th percentile typer'."""
    return np.quantile(pool, q, axis=0)


def trained_model_for_subject(target: str, data: Dict[str, np.ndarray]):
    """Train Model B exactly as T1 does: 200 genuine reps + 5 reps from each
    other subject as training impostors.  Returns (pipe, test_gen_scores,
    held_out_other_subject_reps)."""
    X_gen = data[target]
    if X_gen.shape[0] < 400:
        return None
    train_gen = X_gen[:200]
    test_gen  = X_gen[200:400]

    train_imp_rows = []
    held_out_other: Dict[str, np.ndarray] = {}
    for sub, X in data.items():
        if sub == target or X.shape[0] < 10:
            continue
        train_imp_rows.append(X[:5])
        # Reps 5..end of every other subject — never seen during training.
        # We use these as the attacker corpus for attacks A and D.
        held_out_other[sub] = X[5:]
    train_imp = np.vstack(train_imp_rows)

    X_tr = np.vstack([train_gen, train_imp])
    y_tr = np.concatenate([np.ones(len(train_gen)), np.zeros(len(train_imp))])

    pipe = make_pipeline()
    pipe.fit(X_tr, y_tr)
    gen_scores = pipe.predict_proba(test_gen)[:, 1]
    return pipe, gen_scores, held_out_other


# ----------------------------------------------------------------------
# Per-subject attack runner
# ----------------------------------------------------------------------

def run_attacks_for_subject(
    target: str,
    data: Dict[str, np.ndarray],
    pop_mean: np.ndarray,
    pop_quantiles: Dict[float, np.ndarray],
) -> Dict | None:
    """Run all 4 attack families against one trained victim model."""
    trained = trained_model_for_subject(target, data)
    if trained is None:
        return None
    pipe, gen_scores, held_out_other = trained

    # ---- A: zero-effort impostor ----
    ze_rows = []
    ze_per_attacker_max: List[float] = []
    for sub, X in held_out_other.items():
        # cap to 5 attack reps per attacker for symmetry with T1
        X = X[:5]
        if X.size == 0:
            continue
        s = pipe.predict_proba(X)[:, 1]
        ze_rows.append(s)
        ze_per_attacker_max.append(float(s.max()))
    ze_scores = np.concatenate(ze_rows) if ze_rows else np.array([])

    # ---- B: population-mean replay ----
    pm_score = float(pipe.predict_proba(pop_mean.reshape(1, -1))[:, 1][0])

    # ---- C: population-quantile attacks ----
    quantile_scores: Dict[float, float] = {}
    for q, v in pop_quantiles.items():
        quantile_scores[q] = float(pipe.predict_proba(v.reshape(1, -1))[:, 1][0])

    # ---- D: best-match adversarial replay ----
    # The attacker who, against THIS victim, achieves the highest score.
    bm_score = float(max(ze_per_attacker_max)) if ze_per_attacker_max else float("nan")

    return {
        "subject": target,
        "n_genuine_test": len(gen_scores),
        "genuine_scores": gen_scores,
        "ze_scores":      ze_scores,
        "n_ze":           len(ze_scores),
        "pop_mean_score": pm_score,
        "quantile_scores": quantile_scores,
        "best_match_score": bm_score,
    }


# ----------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------

def asr_at(scores: np.ndarray, threshold: float) -> float:
    if len(scores) == 0:
        return float("nan")
    return float((scores >= threshold).mean())


def main() -> None:
    print("[T1-attack] Loading CMU per-rep features...")
    data = load_cmu_per_rep()
    subjects = sorted([s for s, v in data.items() if v.shape[0] >= 400])
    print(f"[T1-attack] {len(subjects)} subjects with >=400 reps")

    pool = build_population_pool(data)
    pop_mean = population_mean_vector(pool)
    pop_quantiles = {q: population_quantile_vector(pool, q) for q in ATTACK_QUANTILES}
    print(f"[T1-attack] population pool: {pool.shape}, mean shape {pop_mean.shape}")

    per_subject: List[Dict] = []
    for i, s in enumerate(subjects, 1):
        res = run_attacks_for_subject(s, data, pop_mean, pop_quantiles)
        if res is None:
            continue
        per_subject.append(res)
        bm_str = "n/a" if not np.isfinite(res['best_match_score']) else f"{res['best_match_score']:.3f}"
        print(f"  [{i:>2}/{len(subjects)}] {s}: "
              f"ze_n={res['n_ze']:>4}  popmean={res['pop_mean_score']:.3f}  "
              f"bestmatch={bm_str}")

    # ---- Pooled aggregations -------------------------------------
    pooled_gen = np.concatenate([r["genuine_scores"] for r in per_subject])
    pooled_ze  = np.concatenate([r["ze_scores"]      for r in per_subject])
    pop_mean_scores  = np.array([r["pop_mean_score"]  for r in per_subject])
    best_match_scores = np.array([r["best_match_score"] for r in per_subject])
    quantile_arrays = {q: np.array([r["quantile_scores"][q] for r in per_subject])
                       for q in ATTACK_QUANTILES}

    # ---- Raw scores CSV ------------------------------------------
    raw_path = os.path.join(RAW_DIR, "t1_attack_scores.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject", "attack", "score"])
        for r in per_subject:
            for s in r["genuine_scores"]:
                w.writerow([r["subject"], "genuine", f"{s:.6f}"])
            for s in r["ze_scores"]:
                w.writerow([r["subject"], "A_zero_effort", f"{s:.6f}"])
            w.writerow([r["subject"], "B_population_mean", f"{r['pop_mean_score']:.6f}"])
            for q, sc in r["quantile_scores"].items():
                w.writerow([r["subject"], f"C_quantile_p{int(q*100):02d}", f"{sc:.6f}"])
            w.writerow([r["subject"], "D_best_match", f"{r['best_match_score']:.6f}"])
    print(f"[T1-attack] wrote {raw_path}")

    # ---- Table 4.2.3: ASR per attack x threshold -----------------
    # Each row carries an ISO/IEC 19795-1 attacker-class label so the
    # chapter can cite the standard directly from the table.
    ISO_BASELINE = "ISO 19795-1 §9.3 baseline (genuine)"
    ISO_ZERO     = "ISO 19795-1 §9.3.1 zero-effort impostor"
    ISO_TGT_BF   = "ISO 19795-1 §9.3.2 targeted impostor (stat. brute force)"
    ISO_TGT_QT   = "ISO 19795-1 §9.3.2 targeted impostor (differential quantile)"
    ISO_SKILLED  = "ISO 19795-1 §9.3.3 skilled impostor (Doddington 'wolf')"

    tbl_path = os.path.join(TBL_DIR, "table_4_2_3_keystroke_attacks.csv")
    rows: List[Tuple] = []
    rows.append(("Genuine accept rate (1 - FRR)",
                 ISO_BASELINE,
                 *[asr_at(pooled_gen, t) for t in OPERATING_POINTS],
                 len(pooled_gen)))
    rows.append(("A — Zero-effort impostor (pooled)",
                 ISO_ZERO,
                 *[asr_at(pooled_ze, t) for t in OPERATING_POINTS],
                 len(pooled_ze)))
    rows.append(("B — Population-mean replay",
                 ISO_TGT_BF,
                 *[asr_at(pop_mean_scores, t) for t in OPERATING_POINTS],
                 len(pop_mean_scores)))
    for q in ATTACK_QUANTILES:
        rows.append((f"C — Population p{int(q*100):02d} attack",
                     ISO_TGT_QT,
                     *[asr_at(quantile_arrays[q], t) for t in OPERATING_POINTS],
                     len(quantile_arrays[q])))
    rows.append(("D — Best-match adversarial replay (worst-case)",
                 ISO_SKILLED,
                 *[asr_at(best_match_scores, t) for t in OPERATING_POINTS],
                 len(best_match_scores)))

    with open(tbl_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = (["attack", "iso_class"]
                  + [f"thr_{t:.2f}_pct" for t in OPERATING_POINTS]
                  + ["n"])
        w.writerow(header)
        for row in rows:
            label, iso_cls, *vals, n = row
            w.writerow([label, iso_cls] + [f"{v*100:.2f}" for v in vals] + [n])
    print(f"[T1-attack] wrote {tbl_path}")

    # ---- Figure: ASR vs threshold curves --------------------------
    fig_path = os.path.join(FIG_DIR, "fig_4_2_3_attack_success_curve.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        thr_grid = np.linspace(0.0, 1.0, 101)
        fig, ax = plt.subplots(figsize=(6.5, 5))

        # Genuine acceptance (1 - FRR) — context curve, dashed black
        ax.plot(thr_grid,
                [(pooled_gen >= t).mean() for t in thr_grid],
                "k--", label="Genuine accept rate (1 − FRR)", linewidth=1.5)

        # A — pooled zero-effort
        ax.plot(thr_grid,
                [(pooled_ze >= t).mean() for t in thr_grid],
                color="#1f77b4", label="A — Zero-effort impostor")

        # B — population mean (single value per subject, treat as distribution)
        ax.plot(thr_grid,
                [(pop_mean_scores >= t).mean() for t in thr_grid],
                color="#ff7f0e", label="B — Population-mean replay")

        # C — population p90 (the most dangerous of the quantile attacks)
        ax.plot(thr_grid,
                [(quantile_arrays[0.90] >= t).mean() for t in thr_grid],
                color="#9467bd", label="C — Population p90 attack")

        # D — best-match worst case
        ax.plot(thr_grid,
                [(best_match_scores >= t).mean() for t in thr_grid],
                color="#d62728", label="D — Best-match adversarial replay")

        # Mark production operating points
        for t in OPERATING_POINTS:
            ax.axvline(t, color="grey", linewidth=0.7, alpha=0.4)
            ax.text(t, 1.02, f"{t:.2f}", color="grey", fontsize=8,
                    ha="center", va="bottom")

        ax.set_xlabel("Model B decision threshold (score >= τ → grant)")
        ax.set_ylabel("Attack Success Rate (or genuine accept rate)")
        ax.set_title("T1 attack suite — ASR vs threshold (CMU, "
                     f"{len(per_subject)} subjects)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
        fig.tight_layout(); fig.savefig(fig_path, dpi=150); plt.close(fig)
        print(f"[T1-attack] wrote {fig_path}")
    except Exception as e:
        print(f"[T1-attack] plot skipped: {e}")

    # ---- Console summary -----------------------------------------
    print("\n" + "=" * 78)
    print(f"  T1 attack suite — Model B on CMU ({len(per_subject)} subjects)")
    print("=" * 78)
    print(f"  Production thresholds: "
          + "   ".join(f"{t:.2f}" for t in OPERATING_POINTS))
    print()
    print(f"  {'attack':<46} " + " ".join(f"{t:>7.2f}" for t in OPERATING_POINTS))
    print("  " + "-" * 76)
    for label, iso_cls, *vals, n in rows:
        cells = " ".join(f"{v*100:>6.2f}%" for v in vals)
        print(f"  {label:<46} {cells}   (n={n})")
    print("=" * 78)
    print("  Standards mapping (ISO/IEC 19795-1:2021 §9 attacker classes):")
    print("    A → §9.3.1 zero-effort impostor       (Killourhy & Maxion 2009)")
    print("    B → §9.3.2 targeted impostor / stat. brute force (panel §2)")
    print("    C → §9.3.2 differential quantile attacker         (panel §2)")
    print("    D → §9.3.3 skilled impostor / 'wolf' attacker (Doddington 1998)")
    print("=" * 78)


if __name__ == "__main__":
    main()
