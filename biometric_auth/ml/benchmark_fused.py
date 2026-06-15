# ml/benchmark_fused.py
#
# Fused end-to-end system benchmark — applies the production multimodal
# decision rule (backend/routers/auth.py /fuse) to paired cross-user
# (keystroke, voice) score pools and reports system-level FAR/FRR/EER.
#
# Why this exists
# ---------------
# Per-modality benchmarks (keystroke_benchmark_crossuser.csv, voice_benchmark.csv)
# tell us how each modality performs alone. They do NOT tell us how the
# DEPLOYED system performs end-to-end, because the deployed system applies a
# routing rule:
#   ks >= 0.80                  -> ACCEPT (voice skipped)
#   ks <  0.55 && hard-veto      -> DENY  (voice cannot recover)
#   else                         -> /fuse: weighted ks+voice with case A/B
#                                   thresholds, voice floor, ks hard-veto
#
# Methodology (Option A — score-pair Monte Carlo, paired by identity)
# -------------------------------------------------------------------
# For each enrolled user u with both keystroke and ECAPA voice data:
#   GENUINE attempts: cross-user-LOOCV ks genuine scores paired (random,
#       seeded) with u's LOOCV-cosine voice genuine scores. Number of pairs
#       = max(len_ks_g, len_v_g) using sampling-with-replacement on the
#       smaller pool.
#   IMPOSTOR attempts: for each impostor user v != u, ks scores of v's
#       samples against u's content-indep RF paired (random, seeded) with
#       cosine of v's ECAPA samples against u's ECAPA mean. Pair count per
#       impostor = max(n_ks, n_voice) using sampling-with-replacement on
#       the smaller pool. Pairs are paired-by-impostor-identity, not pooled
#       randomly across impostors — preserves the realistic constraint
#       that one attacker contributes both modalities of one attempt.
#
# Decision rule applied to each (ks, voice) pair (mirrors /fuse exactly):
#   - per_user_threshold = 0.55 (Ramp default; matches deployed value)
#   - if ks >= 0.80                              -> ACCEPT (instant grant)
#   - keystroke_passed = (ks >= per_user_threshold)
#   - voice_floor: voice must be >= 0.40 to fuse
#   - Case A (ks_passed):  weights 0.45/0.55, fused threshold 0.58
#   - Case B (ks_failed):  weights 0.35/0.65, fused threshold 0.65,
#                          plus ks hard-veto: ks < 0.45 -> DENY
#   - ks_reliability is treated as 1.0 (default; per-user calibration is a
#     secondary effect documented in the thesis as future work).
#
# Outputs:
#   results/fused_system_summary.csv  — operating-point FAR/FRR + EER curve
#   results/fused_system_pairs.csv    — every (user, label, ks, voice,
#                                       fused, decision) pair
#
# Run:
#   venv310/Scripts/python.exe ml/benchmark_fused.py

import os
import sys
import csv
import pickle
import argparse
import warnings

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
from sklearn.metrics import roc_auc_score, roc_curve

from database.db import SessionLocal
from database.models import User, VoiceTemplate, KeystrokeTemplate, AuthLog
from train_keystroke_rf import FEATURE_NAMES, load_enrollment_samples

# ── Progressive-enrollment constants (mirror backend/routers/auth.py) ─────────
_SOFT_THRESHOLD     = 0.45
_RAMP_THRESHOLD     = 0.55
_SOFT_MATURITY_END  = 3   # below → soft
_RAMP_MATURITY_END  = 7   # below → ramp; at/above → hardened
_HARDEN_SPAN        = 8   # ramps stored threshold in over m=7..15
_DEFAULT_STORED_THRESHOLD = 0.65  # per-user model default if pkl missing


def _keystroke_maturity(db, user_id: int) -> int:
    return db.query(AuthLog).filter(
        AuthLog.user_id == user_id,
        AuthLog.auth_method.in_(("keystroke", "fusion")),
        AuthLog.result == "granted",
    ).count()


def _effective_keystroke_threshold(stored_threshold: float, maturity: int) -> float:
    if maturity < _SOFT_MATURITY_END:
        return _SOFT_THRESHOLD
    if maturity < _RAMP_MATURITY_END:
        return _RAMP_THRESHOLD
    progress = min(1.0, (maturity - _RAMP_MATURITY_END) / _HARDEN_SPAN)
    return _RAMP_THRESHOLD + progress * (float(stored_threshold) - _RAMP_THRESHOLD)


def _load_stored_threshold(username: str) -> float:
    safe = username.replace("@", "_at_").replace(".", "_").replace(" ", "_")
    path = os.path.join(HERE, 'models', f"{safe}_keystroke_rf.pkl")
    try:
        with open(path, 'rb') as f:
            d = pickle.load(f)
        thr = d.get('threshold', None)
        if thr is not None:
            return float(thr)
    except Exception:
        pass
    return _DEFAULT_STORED_THRESHOLD

# Model B PI feature set — mirrors train_phrase_independent.py exactly.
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
MODEL_B_HARD_FLOOR = 0.40   # backend/routers/auth.py PI_HARD_FLOOR
MODEL_B_MINFUSE    = True   # min-fuse cap (backend/routers/auth.py L1035-L1037)

# Same content-independent subset used by benchmark_keystroke_crossuser.py
CONTENT_INDEP_FEATURES = [
    'dwell_mean', 'dwell_std', 'dwell_median', 'dwell_min', 'dwell_max',
    'flight_mean', 'flight_std', 'flight_median',
    'p2p_mean', 'p2p_std',
    'r2r_mean', 'r2r_std',
    'typing_speed_cpm', 'typing_duration',
    'rhythm_mean', 'rhythm_std', 'rhythm_cv',
    'pause_count', 'pause_mean',
    'backspace_ratio', 'backspace_count',
    'hand_alternation_ratio', 'same_hand_sequence_mean',
    'finger_transition_ratio', 'seek_time_mean', 'seek_time_count',
    'dwell_mean_norm', 'dwell_std_norm',
    'flight_mean_norm', 'flight_std_norm',
    'p2p_std_norm', 'r2r_mean_norm',
    'shift_lag_norm',
]
KEEP_IDX = [FEATURE_NAMES.index(n) for n in CONTENT_INDEP_FEATURES]

# Set at runtime by argparse — controls whether project() strips features
USE_FULL_FEATURES = False

# Production decision-rule constants (mirror backend/routers/auth.py)
PER_USER_THRESHOLD = 0.55  # Ramp default (deployed)
INSTANT_GRANT      = 0.80
VOICE_FLOOR        = 0.40
KS_HARD_VETO       = 0.45
CASE_A_WEIGHTS     = (0.45, 0.55)  # (ks, voice)
CASE_A_THRESHOLD   = 0.58
CASE_B_WEIGHTS     = (0.35, 0.65)
CASE_B_THRESHOLD   = 0.65

RNG = np.random.default_rng(42)


def project(vec):
    v = np.asarray(vec, dtype=np.float64)
    base_len = len(FEATURE_NAMES)
    if v.shape[0] < base_len:
        out = np.zeros(base_len)
        out[:v.shape[0]] = v
        v = out
    if USE_FULL_FEATURES:
        return v[:base_len]
    return v[KEEP_IDX]


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).flatten()
    b = np.asarray(b, dtype=np.float64).flatten()
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def load_user_ecapa(username):
    safe = username.replace("@", "_at_").replace(".", "_").replace(" ", "_")
    path = os.path.join(HERE, 'models', f"{safe}_voice_ecapa.pkl")
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        d = pickle.load(f)
    embs = d.get('embeddings')
    if embs is None or len(embs) == 0:
        return None
    out = []
    for e in embs:
        v = e['vec'] if isinstance(e, dict) else e
        out.append(np.asarray(v, dtype=np.float64).flatten())
    return np.array(out)


def make_rf():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3,
            class_weight={0: 2, 1: 1}, random_state=42, n_jobs=-1,
        )),
    ])


def ks_genuine_loocv(g_vec, imp_vec):
    """LOOCV: held-out genuine scored by RF trained on rest+imp."""
    out = []
    for i in range(len(g_vec)):
        keep = np.array([j for j in range(len(g_vec)) if j != i])
        X_tr = np.vstack([g_vec[keep], imp_vec])
        y_tr = np.array([1] * len(keep) + [0] * len(imp_vec))
        m = make_rf()
        m.fit(X_tr, y_tr)
        out.append(float(m.predict_proba(g_vec[i:i+1])[0, 1]))
    return np.array(out)


def ks_per_impostor_scores(g_vec, per_user, target_uid):
    """For each impostor user, return their per-sample RF scores against
    the target's content-indep RF (trained on full target genuine + all
    other-user impostor samples)."""
    target = per_user[target_uid]['vectors']
    imp_all = np.vstack([d['vectors'] for k, d in per_user.items() if k != target_uid])
    X_tr = np.vstack([target, imp_all])
    y_tr = np.array([1] * len(target) + [0] * len(imp_all))
    m = make_rf()
    m.fit(X_tr, y_tr)
    out = {}
    for uid, d in per_user.items():
        if uid == target_uid:
            continue
        s = m.predict_proba(d['vectors'])[:, 1]
        out[uid] = np.asarray(s, dtype=np.float64)
    return out


def voice_genuine_loocv(g_emb):
    out = []
    for i in range(len(g_emb)):
        ref = np.delete(g_emb, i, axis=0)
        if len(ref) == 0:
            continue
        out.append(cosine(g_emb[i], ref.mean(axis=0)))
    return np.clip(np.array(out), 0.0, 1.0)


def voice_per_impostor_scores(g_emb, per_user_voice, target_user):
    ref_mean = g_emb.mean(axis=0)
    out = {}
    for u, embs in per_user_voice.items():
        if u == target_user:
            continue
        scores = np.array([cosine(e, ref_mean) for e in embs])
        out[u] = np.clip(scores, 0.0, 1.0)
    return out


def pair_scores(a, b, n=None):
    """Random pairing with replacement on the smaller pool. Returns aligned arrays."""
    a = np.asarray(a); b = np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return np.empty(0), np.empty(0)
    if n is None:
        n = max(len(a), len(b))
    ai = RNG.integers(0, len(a), n) if len(a) < n else RNG.permutation(len(a))[:n]
    bi = RNG.integers(0, len(b), n) if len(b) < n else RNG.permutation(len(b))[:n]
    return a[ai], b[bi]


def production_decision(ks, voice, ks_pi=None, per_user_thr=None, maturity=None):
    """Return (granted: bool, fused_score: float, case: str).
    Mirrors backend/routers/auth.py /fuse exactly. ks_reliability assumed 1.0.

    `per_user_thr` is the maturity-adjusted progressive-enrollment threshold
    (0.45 soft / 0.55 ramp / hardened). When None, falls back to the global
    PER_USER_THRESHOLD. `maturity` toggles the Case-B early-maturity softening
    (auth.py L2537-2539): maturity < 5 lowers Case-B fused threshold to 0.60.
    """
    ks = float(np.clip(ks, 0.0, 1.0))
    voice = float(np.clip(voice, 0.0, 1.0))
    if ks_pi is not None and ks_pi < MODEL_B_HARD_FLOOR:
        return False, 0.0, "model_b_floor"
    ks_eff = ks if ks_pi is None else min(ks, ks_pi)
    if ks_eff >= INSTANT_GRANT:
        return True, ks_eff, "instant_grant"
    thr_per_user = PER_USER_THRESHOLD if per_user_thr is None else float(per_user_thr)
    keystroke_passed = (ks_eff >= thr_per_user)
    if keystroke_passed:
        ks_w, v_w = CASE_A_WEIGHTS
        thr = CASE_A_THRESHOLD
        case = "A_passed"
        ks_vetoed = False
    else:
        ks_w, v_w = CASE_B_WEIGHTS
        early = (maturity is not None) and (maturity < 5)
        thr = 0.60 if early else CASE_B_THRESHOLD
        case = "B_failed_early" if early else "B_failed"
        ks_vetoed = (ks_eff < KS_HARD_VETO)
    fused = ks_w * ks_eff + v_w * voice
    voice_ok = (voice >= VOICE_FLOOR)
    granted = (fused >= thr) and voice_ok and (not ks_vetoed)
    return bool(granted), float(fused), case


def continuous_score(ks, voice):
    """Monotone-ish continuous score for an EER sweep: max of (ks, fused-A).
    Hard constraints (voice floor, ks hard-veto) zero the score so they
    cannot be undone by lowering the threshold.

    This is the score the parametric EER curve operates on. It is NOT the
    deployed decision rule; it is a single-threshold proxy for sweeping.
    """
    ks = float(np.clip(ks, 0.0, 1.0))
    voice = float(np.clip(voice, 0.0, 1.0))
    fused_a = CASE_A_WEIGHTS[0] * ks + CASE_A_WEIGHTS[1] * voice
    s = max(ks, fused_a)
    if voice < VOICE_FLOOR and ks < INSTANT_GRANT:
        s = 0.0
    if ks < KS_HARD_VETO and ks < PER_USER_THRESHOLD:
        s = 0.0
    return s


def compute_eer(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2), float(fpr[idx]), float(fnr[idx])


def pi_vec_from_row(row):
    return np.array([float(getattr(row, n, 0) or 0) for n in PI_FEATURES])


def load_user_pi_vectors(db, user_id):
    rows = (db.query(KeystrokeTemplate)
              .filter(KeystrokeTemplate.user_id == user_id)
              .order_by(KeystrokeTemplate.sample_order.asc())
              .all())
    return np.array([pi_vec_from_row(r) for r in rows]) if rows else np.empty((0, len(PI_FEATURES)))


def make_rf_b():
    # Mirrors train_phrase_independent.py hyperparameters
    from sklearn.ensemble import RandomForestClassifier as _RF
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', _RF(n_estimators=200, max_depth=None, min_samples_leaf=2,
                    class_weight='balanced', random_state=42, n_jobs=-1)),
    ])


def model_b_genuine_loocv(g_pi, imp_pi):
    out = []
    for i in range(len(g_pi)):
        keep = np.array([j for j in range(len(g_pi)) if j != i])
        X_tr = np.vstack([g_pi[keep], imp_pi])
        y_tr = np.array([1] * len(keep) + [0] * len(imp_pi))
        m = make_rf_b(); m.fit(X_tr, y_tr)
        out.append(float(m.predict_proba(g_pi[i:i+1])[0, 1]))
    return np.array(out)


def model_b_per_impostor_scores(g_pi, per_user_pi, target_uid):
    target = per_user_pi[target_uid]
    imp_all = np.vstack([d for k, d in per_user_pi.items() if k != target_uid])
    X_tr = np.vstack([target, imp_all])
    y_tr = np.array([1] * len(target) + [0] * len(imp_all))
    m = make_rf_b(); m.fit(X_tr, y_tr)
    out = {}
    for uid, d in per_user_pi.items():
        if uid == target_uid:
            continue
        out[uid] = np.clip(m.predict_proba(d)[:, 1], 0.0, 1.0)
    return out


def main():
    global USE_FULL_FEATURES
    ap = argparse.ArgumentParser()
    ap.add_argument('--full-features', action='store_true',
                    help='Use full production feature set (all FEATURE_NAMES) '
                         'instead of the 33 content-independent subset.')
    ap.add_argument('--with-model-b', action='store_true',
                    help='Compute Model B (phrase-independent RF) PI scores and '
                         'apply Model B hard floor + min-fuse veto in the '
                         'production decision rule.')
    ap.add_argument('--suffix', default='',
                    help='Suffix appended to output CSV filenames.')
    args = ap.parse_args()
    USE_FULL_FEATURES = args.full_features
    base_suffix = '_fullfeat' if USE_FULL_FEATURES else ''
    if args.with_model_b:
        base_suffix += '_modelb'
    suffix = args.suffix or base_suffix
    print(f"Feature set: {'FULL production' if USE_FULL_FEATURES else 'content-independent (33)'}")
    print(f"Model B veto: {'ENABLED' if args.with_model_b else 'disabled'}\n")

    db = SessionLocal()
    try:
        users = db.query(User).all()
        print(f"Found {len(users)} users.")
        per_user = {}
        per_user_voice = {}
        per_user_pi = {}  # uid -> ndarray of PI vectors (Model B input)
        for u in users:
            samples = load_enrollment_samples(db, u.id)
            ec = load_user_ecapa(u.username)
            if len(samples) >= 3 and ec is not None and len(ec) >= 2:
                mat = _keystroke_maturity(db, u.id)
                stored_thr = _load_stored_threshold(u.username)
                eff_thr = _effective_keystroke_threshold(stored_thr, mat)
                per_user[u.id] = {
                    'username': u.username,
                    'vectors': np.array([project(v) for v in samples]),
                    'maturity': mat,
                    'stored_threshold': stored_thr,
                    'effective_threshold': eff_thr,
                }
                per_user_voice[u.username] = ec
                if args.with_model_b:
                    per_user_pi[u.id] = load_user_pi_vectors(db, u.id)
        print(f"{len(per_user)} users have BOTH >=3 keystroke and >=2 ECAPA samples.\n")
    finally:
        db.close()

    if len(per_user) < 2:
        print("Need at least 2 users.")
        return

    pair_rows = []  # full (user, label, ks, voice, fused, granted, case)

    for uid, info in per_user.items():
        u = info['username']
        g_ks_vec = info['vectors']
        imp_ks_vec = np.vstack([d['vectors'] for k, d in per_user.items() if k != uid])
        g_voice = per_user_voice[u]
        u_mat = info['maturity']
        u_thr = info['effective_threshold']
        tier = ("SOFT" if u_mat < _SOFT_MATURITY_END else
                "RAMP" if u_mat < _RAMP_MATURITY_END else "HARD")
        print(f"[{u}] ks_g={len(g_ks_vec)} ks_imp={len(imp_ks_vec)} "
              f"voice_g={len(g_voice)} maturity={u_mat} tier={tier} thr={u_thr:.2f}")

        # Genuine ks/voice score pools for u
        ks_g_scores    = ks_genuine_loocv(g_ks_vec, imp_ks_vec)
        voice_g_scores = voice_genuine_loocv(g_voice)

        # Model B: per-target genuine LOOCV PI scores + per-impostor PI scores
        ksb_g_scores = None
        ksb_imp_per = None
        if args.with_model_b and uid in per_user_pi:
            g_pi = per_user_pi[uid]
            imp_pi = np.vstack([per_user_pi[k] for k in per_user_pi if k != uid])
            ksb_g_scores = model_b_genuine_loocv(g_pi, imp_pi)
            ksb_imp_per = model_b_per_impostor_scores(g_pi, per_user_pi, uid)

        # Pair genuine attempts (random with seed)
        ks_g_paired, v_g_paired = pair_scores(ks_g_scores, voice_g_scores)
        if ksb_g_scores is not None:
            ksb_paired, _ = pair_scores(ksb_g_scores, voice_g_scores, n=len(ks_g_paired))
        else:
            ksb_paired = [None] * len(ks_g_paired)
        for ks, vs, kb in zip(ks_g_paired, v_g_paired, ksb_paired):
            granted, fused, case = production_decision(
                ks, vs, kb, per_user_thr=u_thr, maturity=u_mat)
            pair_rows.append({
                'user': u, 'label': 1, 'impostor_id': '',
                'ks': float(ks), 'voice': float(vs),
                'ks_b': float(kb) if kb is not None else '',
                'fused': fused, 'granted': int(granted), 'case': case,
                'maturity': u_mat, 'eff_thr': u_thr,
                'cont_score': continuous_score(ks, vs),
            })

        # Impostor pools — paired by impostor identity
        ks_imp_per = ks_per_impostor_scores(g_ks_vec, per_user, uid)
        voice_imp_per = voice_per_impostor_scores(g_voice, per_user_voice, u)
        common = set(ks_imp_per.keys()) & {
            uid2 for uid2, d in per_user.items() if d['username'] in voice_imp_per
        }
        for v_uid in common:
            v_username = per_user[v_uid]['username']
            ks_v = ks_imp_per[v_uid]
            voice_v = voice_imp_per[v_username]
            ks_p, vs_p = pair_scores(ks_v, voice_v)
            if ksb_imp_per is not None and v_uid in ksb_imp_per:
                kb_p, _ = pair_scores(ksb_imp_per[v_uid], voice_v, n=len(ks_p))
            else:
                kb_p = [None] * len(ks_p)
            for ks, vs, kb in zip(ks_p, vs_p, kb_p):
                granted, fused, case = production_decision(
                    ks, vs, kb, per_user_thr=u_thr, maturity=u_mat)
                pair_rows.append({
                    'user': u, 'label': 0, 'impostor_id': v_username,
                    'ks': float(ks), 'voice': float(vs),
                    'ks_b': float(kb) if kb is not None else '',
                    'fused': fused, 'granted': int(granted), 'case': case,
                    'maturity': u_mat, 'eff_thr': u_thr,
                    'cont_score': continuous_score(ks, vs),
                })

    if not pair_rows:
        print("No pairs produced.")
        return

    # Write per-pair detail
    pairs_path = os.path.join(RESULTS, f'fused_system_pairs{suffix}.csv')
    with open(pairs_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        for r in pair_rows:
            r2 = {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}
            w.writerow(r2)
    print(f"\nPer-pair detail -> {pairs_path}")

    # Aggregate: as-deployed FAR/FRR + parametric EER
    y_true = np.array([r['label'] for r in pair_rows])
    y_grant = np.array([r['granted'] for r in pair_rows])
    y_score = np.array([r['cont_score'] for r in pair_rows])

    n_g = int((y_true == 1).sum())
    n_i = int((y_true == 0).sum())
    far_dep = float(((y_true == 0) & (y_grant == 1)).sum() / max(n_i, 1))
    frr_dep = float(((y_true == 1) & (y_grant == 0)).sum() / max(n_g, 1))

    eer, far_eer, frr_eer = compute_eer(y_true, y_score)
    auc = float(roc_auc_score(y_true, y_score))

    # Always-fused-A baseline EER (no routing): single linear score
    y_fa = np.array([
        CASE_A_WEIGHTS[0] * r['ks'] + CASE_A_WEIGHTS[1] * r['voice']
        for r in pair_rows
    ])
    eer_fa, far_fa, frr_fa = compute_eer(y_true, y_fa)
    auc_fa = float(roc_auc_score(y_true, y_fa))

    summary_path = os.path.join(RESULTS, f'fused_system_summary{suffix}.csv')
    with open(summary_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'value', 'notes'])
        w.writerow(['n_genuine_pairs', n_g, ''])
        w.writerow(['n_impostor_pairs', n_i, ''])
        w.writerow(['n_users', len(per_user), ''])
        w.writerow(['as_deployed_FAR', f"{far_dep:.6f}",
                    f"impostors granted by production rule "
                    f"(thresholds 0.55/0.80, /fuse case A T=0.58, B T=0.65)"])
        w.writerow(['as_deployed_FRR', f"{frr_dep:.6f}",
                    'genuine denied by production rule'])
        w.writerow(['parametric_EER',           f"{eer:.6f}",
                    'sweep on max(ks, 0.45*ks+0.55*voice) with floors/veto enforced'])
        w.writerow(['parametric_FAR_at_EER',    f"{far_eer:.6f}", ''])
        w.writerow(['parametric_FRR_at_EER',    f"{frr_eer:.6f}", ''])
        w.writerow(['parametric_AUC',           f"{auc:.6f}", ''])
        w.writerow(['always_fused_EER',         f"{eer_fa:.6f}",
                    'baseline: 0.45*ks+0.55*voice, no routing'])
        w.writerow(['always_fused_FAR_at_EER',  f"{far_fa:.6f}", ''])
        w.writerow(['always_fused_FRR_at_EER',  f"{frr_fa:.6f}", ''])
        w.writerow(['always_fused_AUC',         f"{auc_fa:.6f}", ''])

    print(f"Summary -> {summary_path}\n")
    print("=== FUSED END-TO-END SYSTEM ===")
    print(f"  users={len(per_user)}  n_genuine_pairs={n_g}  n_impostor_pairs={n_i}")
    print(f"  As-deployed (production rule):")
    print(f"      FAR = {far_dep*100:.3f}%   FRR = {frr_dep*100:.3f}%")
    print(f"  Parametric (sweep continuous score):")
    print(f"      EER = {eer*100:.3f}%   AUC = {auc:.4f}")
    print(f"  Always-fused-A baseline (no routing):")
    print(f"      EER = {eer_fa*100:.3f}%   AUC = {auc_fa:.4f}")


if __name__ == "__main__":
    main()
