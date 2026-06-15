# ml/benchmark_model_b.py
#
# Model B (phrase-independent RF) benchmark for the thesis FAR/FRR/EER tables.
#
# Produces three things in one run:
#   1a — Model B EER under the internal-full protocol (synthetic + CMU +
#        cross-user impostors), but projected to the 37 PI features.
#        Stratified 5-fold CV per user.
#   1b — Model B EER under the cross-user-only protocol (other enrolled
#        users only). LOOCV per user.
#   T4 — pooled-across-users FAR/FRR at Model B's deployed thresholds
#        (0.40 hard floor, 0.55 min-fuse cap), from the cross-user pool.
#
# Outputs:
#   results/keystroke_benchmark_modelb_internal.csv          (per-user 1a)
#   results/keystroke_benchmark_modelb_internal_summary.csv  (1a summary)
#   results/keystroke_benchmark_modelb_crossuser.csv         (per-user 1b)
#   results/keystroke_benchmark_modelb_crossuser_summary.csv (1b summary)
#   results/keystroke_benchmark_modelb_thresholds.csv        (T4 pooled)
#
# Run:
#   venv310/Scripts/python.exe ml/benchmark_model_b.py

import os, sys, csv, warnings
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, 'results')
os.makedirs(RESULTS, exist_ok=True)

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'backend'))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, LeaveOneOut
from sklearn.metrics import roc_auc_score, roc_curve

from database.db import SessionLocal
from database.models import User, KeystrokeTemplate
from train_keystroke_rf import (
    FEATURE_NAMES, load_enrollment_samples, load_cmu_impostors,
    generate_impostor_samples, get_active_digraphs, get_active_key_dwells,
    get_phrase_digraph_pairs, get_active_trigraphs,
)
from utils.crypto import decrypt
# Reuse the impostor-zero patch from benchmark_keystroke for protocol 1a
from benchmark_keystroke import patch_impostor_zeros


# Mirrors PHRASE_INDEPENDENT_FEATS in ml/train_phrase_independent.py exactly.
# 4 of these (typing_speed, shift_lag_mean/std/count) are NOT in FEATURE_NAMES;
# they are KeystrokeTemplate columns read via getattr in production Model B.
PI_FEATURES = [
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


def pi_vec_from_row(row):
    """Extract Model B's 37-feature PI vector directly from a KeystrokeTemplate
    row, mirroring train_phrase_independent.py's vec() exactly."""
    return np.array([float(getattr(row, n, 0) or 0) for n in PI_FEATURES])


def load_user_pi(db, user_id):
    rows = (db.query(KeystrokeTemplate)
              .filter(KeystrokeTemplate.user_id == user_id)
              .order_by(KeystrokeTemplate.sample_order.asc())
              .all())
    return np.array([pi_vec_from_row(r) for r in rows]) if rows else np.empty((0, len(PI_FEATURES)))


def make_model_b():
    # Same hyperparameters as train_phrase_independent.py
    return Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ])


def compute_eer(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2), float(fpr[idx]), float(fnr[idx])


# ── Protocol 1a: Internal full impostor pool, PI features ───────────────────
# CMU subjects are NOT included here — 4 of Model B's 37 features
# (typing_speed, shift_lag_mean/std/count) are absent from CMU and would
# have to be zero-padded, which makes the row misleading. Model B's 1a
# uses synthetic + cross-user impostors only. (See thesis footnote.)
def _gen_pi_synthetic(p_mean, p_std, n, seed=42):
    """Tier-stratified synthetic impostors in PI feature space:
    1/3 near (1.5σ shift), 1/3 mid (3σ), 1/3 far (5σ) — mirrors the
    near/shifted/random tiers of generate_impostor_samples."""
    rng = np.random.default_rng(seed)
    d = len(p_mean)
    out = np.zeros((n, d))
    sd = np.maximum(p_std, np.maximum(np.abs(p_mean) * 0.05, 1e-3))
    for i in range(n):
        tier = i % 3
        shift = (1.5, 3.0, 5.0)[tier]
        sign = rng.choice([-1.0, 1.0], size=d)
        jitter = rng.normal(0.0, 1.0, size=d)
        out[i] = p_mean + sign * shift * sd + jitter * sd * 0.5
        # Clamp non-negative-domain features
        out[i] = np.maximum(out[i], 0.0)
    return out


def build_1a_dataset(db, user, per_user_pi):
    g_pi = per_user_pi.get(user.id, {}).get('pi')
    if g_pi is None or len(g_pi) < 3:
        return None
    other_pi_list = [d['pi'] for k, d in per_user_pi.items() if k != user.id]
    other_pi = np.vstack(other_pi_list) if other_pi_list else np.empty((0, len(PI_FEATURES)))

    p_mean = g_pi.mean(axis=0); p_std = g_pi.std(axis=0) + 1e-9
    n_synth = max(0, max(400, len(g_pi) * 80) - len(other_pi))
    syn = _gen_pi_synthetic(p_mean, p_std, n_synth) if n_synth > 0 else np.empty((0, len(PI_FEATURES)))

    imp_pi = np.vstack([other_pi, syn]) if (len(other_pi) or len(syn)) else np.empty((0, len(PI_FEATURES)))
    X = np.vstack([g_pi, imp_pi])
    y = np.array([1] * len(g_pi) + [0] * len(imp_pi))
    return X, y, len(g_pi), len(other_pi), int(syn.shape[0])


def eval_1a(X, y, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    yt_all, ys_all = [], []
    for tr, te in skf.split(X, y):
        m = make_model_b()
        m.fit(X[tr], y[tr])
        s = m.predict_proba(X[te])[:, 1]
        yt_all.extend(y[te].tolist()); ys_all.extend(s.tolist())
    yt = np.array(yt_all); ys = np.array(ys_all)
    eer, far, frr = compute_eer(yt, ys)
    auc = float(roc_auc_score(yt, ys))
    return eer, far, frr, auc


# ── Protocol 1b: Cross-user-only, PI features ──────────────────────────────
def eval_1b(g_pi, imp_pi):
    """Per-user LOOCV genuine + full impostor scoring."""
    yt, ys = [], []
    loo = LeaveOneOut()
    for tr, te in loo.split(g_pi):
        X_tr = np.vstack([g_pi[tr], imp_pi])
        y_tr = np.array([1] * len(tr) + [0] * len(imp_pi))
        m = make_model_b(); m.fit(X_tr, y_tr)
        s = m.predict_proba(g_pi[te])[:, 1]
        yt.extend([1] * len(te)); ys.extend(s.tolist())
    X_full = np.vstack([g_pi, imp_pi])
    y_full = np.array([1] * len(g_pi) + [0] * len(imp_pi))
    m = make_model_b(); m.fit(X_full, y_full)
    s = m.predict_proba(imp_pi)[:, 1]
    yt.extend([0] * len(imp_pi)); ys.extend(s.tolist())
    yt = np.array(yt); ys = np.array(ys)
    eer, far, frr = compute_eer(yt, ys)
    auc = float(roc_auc_score(yt, ys))
    return eer, far, frr, auc, yt, ys


def main():
    db = SessionLocal()
    try:
        users = db.query(User).all()
        print(f"Found {len(users)} users.\n")

        # Preload PI vectors directly from KeystrokeTemplate rows (mirrors
        # train_phrase_independent.py.vec). Reused for both 1a and 1b.
        per_user_pi = {}
        for u in users:
            pi = load_user_pi(db, u.id)
            if len(pi) >= 3:
                per_user_pi[u.id] = {'username': u.username, 'pi': pi}
        print(f"{len(per_user_pi)} users with >=3 samples.\n")

        # ── 1a: internal-full protocol, PI features ─────────────────────────
        print("=" * 60); print("Protocol 1a — internal full impostor pool, PI features"); print("=" * 60)
        rows_1a = []
        for u in users:
            if u.id not in per_user_pi:
                continue
            ds = build_1a_dataset(db, u, per_user_pi)
            if ds is None:
                continue
            X, y, n_g, n_real_imp, n_syn = ds
            try:
                eer, far, frr, auc = eval_1a(X, y)
                rows_1a.append({
                    'user': u.username, 'algorithm': 'ModelB_RF_PI',
                    'n_genuine': n_g, 'n_real_imp': n_real_imp, 'n_syn': n_syn,
                    'features': X.shape[1],
                    'eer': eer, 'far_at_eer': far, 'frr_at_eer': frr, 'auc': auc,
                })
                print(f"  [{u.username:35s}] g={n_g} imp={n_real_imp+n_syn}  "
                      f"EER={eer:.4f}  AUC={auc:.4f}")
            except Exception as e:
                print(f"  [{u.username}] FAILED: {e}")

        # ── 1b: cross-user-only, PI features ───────────────────────────────
        print("\n" + "=" * 60); print("Protocol 1b — cross-user-only, PI features"); print("=" * 60)
        rows_1b = []
        score_pool_yt, score_pool_ys = [], []
        for uid, info in per_user_pi.items():
            g_pi = info['pi']
            imp_pi = np.vstack([d['pi'] for k, d in per_user_pi.items() if k != uid])
            if len(imp_pi) < 3:
                continue
            try:
                eer, far, frr, auc, yt, ys = eval_1b(g_pi, imp_pi)
                rows_1b.append({
                    'user': info['username'], 'algorithm': 'ModelB_RF_PI',
                    'n_genuine': len(g_pi), 'n_impostor': len(imp_pi),
                    'features': len(PI_FEATURES),
                    'eer': eer, 'far_at_eer': far, 'frr_at_eer': frr, 'auc': auc,
                })
                score_pool_yt.extend(yt.tolist()); score_pool_ys.extend(ys.tolist())
                print(f"  [{info['username']:35s}] g={len(g_pi)} imp={len(imp_pi)}  "
                      f"EER={eer:.4f}  AUC={auc:.4f}")
            except Exception as e:
                print(f"  [{info['username']}] FAILED: {e}")
    finally:
        db.close()

    # ── Write results ─────────────────────────────────────────────────────
    def _write_per_user(path, rows):
        if not rows: return
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    def _write_summary(path, rows, label):
        if not rows: return
        eers = np.array([r['eer'] for r in rows])
        fars = np.array([r['far_at_eer'] for r in rows])
        frrs = np.array([r['frr_at_eer'] for r in rows])
        aucs = np.array([r['auc'] for r in rows])
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['algorithm', 'n_users', 'mean_eer', 'std_eer',
                        'min_eer', 'max_eer', 'mean_far', 'mean_frr', 'mean_auc'])
            w.writerow(['ModelB_RF_PI', len(rows),
                        f"{eers.mean():.4f}", f"{eers.std():.4f}",
                        f"{eers.min():.4f}", f"{eers.max():.4f}",
                        f"{fars.mean():.4f}", f"{frrs.mean():.4f}",
                        f"{aucs.mean():.4f}"])
        print(f"\n=== {label} SUMMARY (Model B) ===")
        print(f"  n_users = {len(rows)}")
        print(f"  mean EER = {eers.mean():.4f}  std = {eers.std():.4f}  "
              f"min = {eers.min():.4f}  max = {eers.max():.4f}")
        print(f"  mean FAR@EER = {fars.mean():.4f}  mean FRR@EER = {frrs.mean():.4f}  "
              f"mean AUC = {aucs.mean():.4f}")

    _write_per_user(os.path.join(RESULTS, 'keystroke_benchmark_modelb_internal.csv'), rows_1a)
    _write_summary(os.path.join(RESULTS, 'keystroke_benchmark_modelb_internal_summary.csv'),
                   rows_1a, '1a INTERNAL FULL (PI features)')

    _write_per_user(os.path.join(RESULTS, 'keystroke_benchmark_modelb_crossuser.csv'), rows_1b)
    _write_summary(os.path.join(RESULTS, 'keystroke_benchmark_modelb_crossuser_summary.csv'),
                   rows_1b, '1b CROSS-USER ONLY (PI features)')

    # ── Threshold table (Table 4): pooled cross-user scores ────────────────
    if score_pool_yt:
        yt = np.array(score_pool_yt); ys = np.array(score_pool_ys)
        gen = ys[yt == 1]; imp = ys[yt == 0]
        thr_path = os.path.join(RESULTS, 'keystroke_benchmark_modelb_thresholds.csv')
        with open(thr_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['algorithm', 'threshold', 'far_at_thr', 'frr_at_thr',
                        'n_genuine', 'n_impostor'])
            print(f"\n=== Model B FAR/FRR @ DEPLOYED THRESHOLDS (cross-user pool) ===")
            print(f"{'thr':>5}   {'FAR (impostor accept)':>22}   {'FRR (genuine reject)':>22}")
            for t in (0.40, 0.55):
                far = float((imp >= t).mean())
                frr = float((gen <  t).mean())
                w.writerow(['ModelB_RF_PI', t, f"{far:.4f}", f"{frr:.4f}",
                            int(len(gen)), int(len(imp))])
                print(f"{t:>5.2f}   {far:>22.4f}   {frr:>22.4f}")
        print(f"\nThreshold table -> {thr_path}")


if __name__ == "__main__":
    main()
