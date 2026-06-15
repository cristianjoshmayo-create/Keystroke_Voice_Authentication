"""
T1 — Keystroke accuracy on the CMU Keystroke Dynamics Benchmark.

Protocol (Killourhy & Maxion 2009 canonical, adapted for a supervised RF):

  For each of the 51 subjects S:
    train_gen = S's first 200 reps
    train_imp = 5 reps from each of the other 50 subjects        (250 reps)
    test_gen  = S's reps 201-400
    test_imp  = reps 6-10 from each of the other 50 subjects     (250 reps)

    Train Model-B-style RF (scaler + RandomForestClassifier with the
    PHRASE_INDEPENDENT_FEATS feature set from ml/train_phrase_independent.py).
    Score = predict_proba(:,1).
    Sweep threshold → per-subject ROC, EER, AUC, FAR@1%FRR, FRR@1%FAR.

Aggregate: mean ± std + 95 % bootstrap CI across the 51 subjects.

Outputs (chapter4_output/):
  tables/table_4_2_1_per_subject.csv
  tables/table_4_2_2_aggregate.csv
  figures/fig_4_2_1_roc.png           (per-subject + mean)
  figures/fig_4_2_2_det.png
  raw_csv/t1_scores.csv               (all genuine/impostor scores)

Reference: Killourhy & Maxion's scaled-Manhattan reports EER ~9.6 %.
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reporting.biometric_metrics import (
    auc, bootstrap_ci, eer, far_at_frr, frr_at_far,
    plot_det, plot_roc, roc_curve, _eer_scalar, _auc_scalar,
)

# ----------------------------------------------------------------------
# CMU schema
# ----------------------------------------------------------------------
KEYS = ["period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return"]
H_COLS  = [f"H.{k}"          for k in KEYS]
DD_COLS = [f"DD.{a}.{b}"     for a, b in zip(KEYS[:-1], KEYS[1:])]
UD_COLS = [f"UD.{a}.{b}"     for a, b in zip(KEYS[:-1], KEYS[1:])]

# Feature set mirrors ml/train_phrase_independent.py:PHRASE_INDEPENDENT_FEATS.
# Features CMU cannot produce (pauses, backspaces, hand alternation, seek
# time) are emitted as constants so they zero out under StandardScaler.
PHRASE_INDEPENDENT_FEATS = [
    "dwell_mean", "dwell_std", "dwell_median", "dwell_min", "dwell_max",
    "flight_mean", "flight_std", "flight_median",
    "p2p_mean", "p2p_std", "r2r_mean", "r2r_std",
    "typing_speed", "typing_speed_cpm", "typing_duration",
    "rhythm_mean", "rhythm_std", "rhythm_cv",
    "pause_count", "pause_mean",
    "backspace_ratio", "backspace_count",
    "hand_alternation_ratio", "same_hand_sequence_mean", "finger_transition_ratio",
    "seek_time_mean", "seek_time_count",
    "shift_lag_mean", "shift_lag_std", "shift_lag_count",
    "dwell_mean_norm", "dwell_std_norm",
    "flight_mean_norm", "flight_std_norm",
    "p2p_std_norm", "r2r_mean_norm", "shift_lag_norm",
]

CSV_PATH = os.path.join(HERE, "ml", "data", "DSL-StrongPasswordData.csv")
OUT_DIR  = os.path.join(HERE, "chapter4_output")
TBL_DIR  = os.path.join(OUT_DIR, "tables")
FIG_DIR  = os.path.join(OUT_DIR, "figures")
RAW_DIR  = os.path.join(OUT_DIR, "raw_csv")
for d in (TBL_DIR, FIG_DIR, RAW_DIR):
    os.makedirs(d, exist_ok=True)


def rep_to_features(row: dict) -> np.ndarray:
    """Convert one CMU CSV row into a phrase-independent feature vector."""
    hold   = np.array([float(row[c]) * 1000 for c in H_COLS])   # ms
    flight = np.array([float(row[c]) * 1000 for c in UD_COLS])
    p2p    = np.array([float(row[c]) * 1000 for c in DD_COLS])

    dwell_mean   = hold.mean();   dwell_std    = hold.std()
    dwell_median = float(np.median(hold))
    dwell_min    = hold.min();    dwell_max    = hold.max()

    flight_mean   = flight.mean();   flight_std    = flight.std()
    flight_median = float(np.median(flight))

    p2p_mean = p2p.mean();   p2p_std  = p2p.std()
    r2r_mean = p2p_mean;     r2r_std  = p2p_std

    typing_duration  = (p2p.sum() + hold.sum()) / 1000.0    # seconds
    typing_speed_cpm = 11.0 / typing_duration * 60.0 if typing_duration > 0 else 0.0
    typing_speed     = typing_speed_cpm / 60.0

    rhythm_mean = p2p_mean;  rhythm_std = p2p_std
    rhythm_cv   = p2p_std / p2p_mean if p2p_mean > 0 else 0.0

    # Shift.r press is index 5 in KEYS — H.Shift.r is its dwell.
    shift_dwell = float(row["H.Shift.r"]) * 1000.0
    shift_lag_mean  = shift_dwell
    shift_lag_std   = 0.0
    shift_lag_count = 1.0

    feats = {
        "dwell_mean": dwell_mean, "dwell_std": dwell_std,
        "dwell_median": dwell_median, "dwell_min": dwell_min, "dwell_max": dwell_max,
        "flight_mean": flight_mean, "flight_std": flight_std, "flight_median": flight_median,
        "p2p_mean": p2p_mean, "p2p_std": p2p_std, "r2r_mean": r2r_mean, "r2r_std": r2r_std,
        "typing_speed": typing_speed, "typing_speed_cpm": typing_speed_cpm,
        "typing_duration": typing_duration,
        "rhythm_mean": rhythm_mean, "rhythm_std": rhythm_std, "rhythm_cv": rhythm_cv,
        # CMU has no info on these — emit constants.
        "pause_count": 0.0, "pause_mean": 0.0,
        "backspace_ratio": 0.0, "backspace_count": 0.0,
        "hand_alternation_ratio": 0.5,
        "same_hand_sequence_mean": 2.0,
        "finger_transition_ratio": 0.6,
        "seek_time_mean": 0.0, "seek_time_count": 0.0,
        "shift_lag_mean": shift_lag_mean,
        "shift_lag_std":  shift_lag_std,
        "shift_lag_count": shift_lag_count,
        "dwell_mean_norm":  dwell_mean  / max(60000.0 / max(typing_speed_cpm, 1), 1),
        "dwell_std_norm":   dwell_std   / max(dwell_mean, 1),
        "flight_mean_norm": flight_mean / max(60000.0 / max(typing_speed_cpm, 1), 1),
        "flight_std_norm":  flight_std  / max(flight_mean, 1),
        "p2p_std_norm":     p2p_std     / max(p2p_mean, 1),
        "r2r_mean_norm":    r2r_mean    / max(60000.0 / max(typing_speed_cpm, 1), 1),
        "shift_lag_norm":   shift_dwell / max(dwell_mean, 1),
    }
    return np.array([feats[n] for n in PHRASE_INDEPENDENT_FEATS], dtype=np.float64)


def load_cmu_per_rep() -> dict[str, np.ndarray]:
    """Return {subject: array of shape (n_reps, n_features)} preserving CSV order."""
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CMU CSV not found at {CSV_PATH}")

    subjects: dict[str, list[np.ndarray]] = defaultdict(list)
    with open(CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            try:
                subjects[row["subject"]].append(rep_to_features(row))
            except (ValueError, KeyError):
                continue
    return {s: np.vstack(v) for s, v in subjects.items()}


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ])


# ----------------------------------------------------------------------
# Per-subject evaluation
# ----------------------------------------------------------------------

def evaluate_subject(target: str, data: dict[str, np.ndarray]) -> dict:
    """K&M-style train/test split for one target subject."""
    X_gen = data[target]
    if X_gen.shape[0] < 400:
        return {}

    train_gen = X_gen[:200]
    test_gen  = X_gen[200:400]

    train_imp_rows, test_imp_rows = [], []
    for sub, X in data.items():
        if sub == target or X.shape[0] < 10:
            continue
        train_imp_rows.append(X[:5])     # reps 1–5
        test_imp_rows.append(X[5:10])    # reps 6–10
    train_imp = np.vstack(train_imp_rows)
    test_imp  = np.vstack(test_imp_rows)

    X_tr = np.vstack([train_gen, train_imp])
    y_tr = np.concatenate([np.ones(len(train_gen)), np.zeros(len(train_imp))])

    pipe = make_pipeline()
    pipe.fit(X_tr, y_tr)

    gen_scores = pipe.predict_proba(test_gen)[:, 1]
    imp_scores = pipe.predict_proba(test_imp)[:, 1]

    eer_v, eer_t = eer(gen_scores, imp_scores)
    auc_v        = auc(gen_scores, imp_scores)
    far_1, _     = far_at_frr(gen_scores, imp_scores, 0.01)
    frr_1, _     = frr_at_far(gen_scores, imp_scores, 0.01)

    return {
        "subject":     target,
        "n_test_gen":  len(test_gen),
        "n_test_imp":  len(test_imp),
        "eer":         eer_v,
        "eer_thr":     eer_t,
        "auc":         auc_v,
        "far_at_1pct_frr": far_1,
        "frr_at_1pct_far": frr_1,
        "_gen":        gen_scores,
        "_imp":        imp_scores,
    }


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main() -> None:
    print("[T1] Loading CMU per-rep features...")
    data = load_cmu_per_rep()
    print(f"[T1] Loaded {len(data)} subjects; rep counts: "
          f"min={min(v.shape[0] for v in data.values())}, "
          f"max={max(v.shape[0] for v in data.values())}")

    subjects = sorted([s for s, v in data.items() if v.shape[0] >= 400])
    print(f"[T1] Subjects with >=400 reps: {len(subjects)}")

    per_subject_rows: list[dict] = []
    all_gen, all_imp = [], []

    raw_path = os.path.join(RAW_DIR, "t1_scores.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as raw_f:
        raw_w = csv.writer(raw_f)
        raw_w.writerow(["subject", "label", "score"])

        for i, s in enumerate(subjects, 1):
            res = evaluate_subject(s, data)
            if not res:
                continue
            per_subject_rows.append(res)
            all_gen.append(res["_gen"])
            all_imp.append(res["_imp"])
            for sc in res["_gen"]: raw_w.writerow([s, "genuine",  f"{sc:.6f}"])
            for sc in res["_imp"]: raw_w.writerow([s, "impostor", f"{sc:.6f}"])
            print(f"  [{i:>2}/{len(subjects)}] {s}: "
                  f"EER={res['eer']*100:6.2f}%  AUC={res['auc']:.4f}  "
                  f"FAR@1%FRR={res['far_at_1pct_frr']*100:5.2f}%")

    # ---------- Table 4.2.1: per-subject ----------
    tbl1 = os.path.join(TBL_DIR, "table_4_2_1_per_subject.csv")
    with open(tbl1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject", "n_test_gen", "n_test_imp",
                    "eer_pct", "eer_threshold", "auc",
                    "far_at_1pct_frr_pct", "frr_at_1pct_far_pct"])
        for r in per_subject_rows:
            w.writerow([
                r["subject"], r["n_test_gen"], r["n_test_imp"],
                f"{r['eer']*100:.3f}", f"{r['eer_thr']:.4f}", f"{r['auc']:.4f}",
                f"{r['far_at_1pct_frr']*100:.3f}",
                f"{r['frr_at_1pct_far']*100:.3f}",
            ])
    print(f"[T1] wrote {tbl1}")

    # ---------- Table 4.2.2: aggregate ----------
    eers = np.array([r["eer"] for r in per_subject_rows])
    aucs = np.array([r["auc"] for r in per_subject_rows])
    far1 = np.array([r["far_at_1pct_frr"] for r in per_subject_rows])
    frr1 = np.array([r["frr_at_1pct_far"] for r in per_subject_rows])

    # Pooled scores for the global ROC and bootstrap CI.
    pooled_gen = np.concatenate(all_gen)
    pooled_imp = np.concatenate(all_imp)
    eer_pt, lo, hi = bootstrap_ci(_eer_scalar, pooled_gen, pooled_imp, n_boot=1000)
    auc_pt, alo, ahi = bootstrap_ci(_auc_scalar, pooled_gen, pooled_imp, n_boot=1000)

    tbl2 = os.path.join(TBL_DIR, "table_4_2_2_aggregate.csv")
    with open(tbl2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std", "min", "max",
                    "pooled", "ci95_lo", "ci95_hi"])
        w.writerow(["EER (%)",
                    f"{eers.mean()*100:.3f}", f"{eers.std()*100:.3f}",
                    f"{eers.min()*100:.3f}",  f"{eers.max()*100:.3f}",
                    f"{eer_pt*100:.3f}", f"{lo*100:.3f}", f"{hi*100:.3f}"])
        w.writerow(["AUC",
                    f"{aucs.mean():.4f}", f"{aucs.std():.4f}",
                    f"{aucs.min():.4f}",  f"{aucs.max():.4f}",
                    f"{auc_pt:.4f}", f"{alo:.4f}", f"{ahi:.4f}"])
        w.writerow(["FAR @ 1% FRR (%)",
                    f"{far1.mean()*100:.3f}", f"{far1.std()*100:.3f}",
                    f"{far1.min()*100:.3f}",  f"{far1.max()*100:.3f}",
                    "", "", ""])
        w.writerow(["FRR @ 1% FAR (%)",
                    f"{frr1.mean()*100:.3f}", f"{frr1.std()*100:.3f}",
                    f"{frr1.min()*100:.3f}",  f"{frr1.max()*100:.3f}",
                    "", "", ""])
        w.writerow(["N subjects", str(len(per_subject_rows)),
                    "", "", "", "", "", ""])
    print(f"[T1] wrote {tbl2}")

    # ---------- Figures ----------
    fig_roc = os.path.join(FIG_DIR, "fig_4_2_1_roc.png")
    plot_roc(pooled_gen, pooled_imp, fig_roc,
             title=f"T1 — CMU Keystroke ROC (pooled across {len(per_subject_rows)} subjects)")
    print(f"[T1] wrote {fig_roc}")

    fig_det = os.path.join(FIG_DIR, "fig_4_2_2_det.png")
    plot_det(pooled_gen, pooled_imp, fig_det,
             title=f"T1 — CMU Keystroke DET (pooled across {len(per_subject_rows)} subjects)")
    print(f"[T1] wrote {fig_det}")

    # ---------- Summary ----------
    print("\n" + "=" * 60)
    print(f"  T1 — Keystroke accuracy on CMU ({len(per_subject_rows)} subjects)")
    print("=" * 60)
    print(f"  Mean EER     : {eers.mean()*100:.3f}% ± {eers.std()*100:.3f}%")
    print(f"  Pooled EER   : {eer_pt*100:.3f}%  (95% CI {lo*100:.3f}–{hi*100:.3f})")
    print(f"  Mean AUC     : {aucs.mean():.4f}")
    print(f"  Pooled AUC   : {auc_pt:.4f}  (95% CI {alo:.4f}–{ahi:.4f})")
    print(f"  Reference    : Killourhy & Maxion 2009 best EER ~9.6% (scaled-Manhattan)")
    print("=" * 60)


if __name__ == "__main__":
    main()
