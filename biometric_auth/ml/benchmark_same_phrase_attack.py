# ml/benchmark_same_phrase_attack.py
#
# Same-phrase impostor benchmark — replays captured attack samples
# (logs/attack_keystroke_samples.jsonl) through freshly trained Model A
# (full feature RF + Mahalanobis) and Model B (phrase-independent RF) for
# each targeted user, and reports per-modality FAR.
#
# Why this exists
# ---------------
# benchmark_keystroke_crossuser.py uses other-phrase impostor samples (each
# enrolled user types their own randomized phrase). That does NOT exercise
# the realistic threat: an attacker who has stolen the password sees the
# challenge phrase and types THAT phrase. Model A's phrase-specific
# digraph/trigraph/per-pair-flight features become non-zero for the
# attacker too, eroding Model A's discriminative power.
#
# This benchmark uses real same-phrase attack captures (saved by ATTACK_MODE
# in backend/routers/auth.py) and asks: of N captured impostor attempts on
# user U, how many would each model component admit?
#
# Output:
#   results/same_phrase_attack_replay.csv  (per-sample detail)
#   results/same_phrase_attack_summary.csv (per-target FAR for each model)
#
# Run:
#   venv310/Scripts/python.exe ml/benchmark_same_phrase_attack.py

import os, sys, json, csv, warnings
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

from database.db import SessionLocal
from database.models import User, KeystrokeTemplate
from train_keystroke_rf import (
    FEATURE_NAMES, load_enrollment_samples, get_active_digraphs,
    get_active_key_dwells, get_phrase_digraph_pairs, get_active_trigraphs,
)
from utils.crypto import decrypt
from benchmark_model_b import PI_FEATURES, pi_vec_from_row, make_model_b
from benchmark_keystroke import patch_impostor_zeros

DUMP_PATH = os.path.join(ROOT, 'logs', 'attack_keystroke_samples.jsonl')

# Deployed thresholds (mirrors backend/routers/auth.py)
INSTANT_GRANT = 0.80
PER_USER_THR  = 0.55
MAH_FLOOR     = 0.15
PI_FLOOR      = 0.40
PI_MINFUSE    = True


def make_model_a():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3,
            class_weight={0: 2, 1: 1}, random_state=42, n_jobs=-1,
        )),
    ])


def project_to(vec_full, dump_feat_names, target_feat_names):
    """Project an attack sample's feature vector (laid out per its dump's
    feat_names) onto the target's full_feat_names ordering."""
    out = np.zeros(len(target_feat_names))
    name_to_idx = {n: i for i, n in enumerate(dump_feat_names)}
    for j, n in enumerate(target_feat_names):
        i = name_to_idx.get(n)
        if i is not None and i < len(vec_full):
            out[j] = vec_full[i]
    return out


def project_pi(vec_full, dump_feat_names):
    out = np.zeros(len(PI_FEATURES))
    name_to_idx = {n: i for i, n in enumerate(dump_feat_names)}
    for j, n in enumerate(PI_FEATURES):
        i = name_to_idx.get(n)
        if i is not None and i < len(vec_full):
            out[j] = vec_full[i]
    return out


def fuse_keystroke(rf, mah):
    return 0.6 * rf + 0.4 * mah


def main():
    if not os.path.exists(DUMP_PATH):
        print(f"❌ No dump at {DUMP_PATH}"); return
    samples = [json.loads(l) for l in open(DUMP_PATH, encoding='utf-8') if l.strip()]
    print(f"Loaded {len(samples)} attack sample(s) from {DUMP_PATH}\n")
    if not samples:
        return

    targets = sorted({s['username'] for s in samples})
    print(f"Unique targets: {len(targets)}\n")

    db = SessionLocal()
    rows = []
    try:
        for tgt in targets:
            user = db.query(User).filter(User.username == tgt).first()
            if not user:
                print(f"⚠ {tgt}: not in DB, skipping"); continue
            phrase = decrypt(user.phrase or "")
            _, extra_pairs = get_active_digraphs(phrase)
            key_keys = get_active_key_dwells(phrase)
            flight_pair_keys = get_phrase_digraph_pairs(phrase)
            trigraph_keys = get_active_trigraphs(phrase)

            full_feat_names = (
                list(FEATURE_NAMES)
                + [f"extra_{p}"    for p in extra_pairs]
                + [f"key_{k}"      for k in key_keys]
                + [f"flight_{p}"   for p in flight_pair_keys]
                + [f"trigraph_{t}" for t in trigraph_keys]
            )

            # Model A training data: target genuine + other users' samples
            genuine = load_enrollment_samples(
                db, user.id,
                extra_keys=extra_pairs, key_keys=key_keys,
                flight_pair_keys=flight_pair_keys, trigraph_keys=trigraph_keys,
            )
            if len(genuine) < 3:
                print(f"⚠ {tgt}: only {len(genuine)} genuine samples, skipping"); continue

            others = db.query(User).filter(User.id != user.id).all()
            other_imp = []
            for u in others:
                s = load_enrollment_samples(db, u.id)
                if s:
                    other_imp.extend(s)

            base = len(FEATURE_NAMES); full = len(full_feat_names)
            def pad(v):
                v = np.asarray(v, dtype=np.float64)
                if v.shape[0] >= full: return v[:full]
                out = np.zeros(full)
                out[:min(v.shape[0], base)] = v[:min(v.shape[0], base)]
                return out

            g = np.array([pad(v) for v in genuine])
            p_mean = g.mean(axis=0); p_std = g.std(axis=0) + 1e-9
            real_imp_raw = np.array([pad(v) for v in other_imp]) \
                if other_imp else np.empty((0, full))
            real_imp = patch_impostor_zeros(real_imp_raw, full_feat_names, p_mean, p_std)

            X_a = np.vstack([g, real_imp]) if len(real_imp) else g
            y_a = np.array([1] * len(g) + [0] * len(real_imp))
            mdl_a = make_model_a(); mdl_a.fit(X_a, y_a)

            # Model B training data — PI features, target genuine + other users' PI rows
            tgt_rows = (db.query(KeystrokeTemplate)
                          .filter(KeystrokeTemplate.user_id == user.id).all())
            imp_rows = (db.query(KeystrokeTemplate)
                          .filter(KeystrokeTemplate.user_id != user.id).all())
            X_g_pi = np.vstack([pi_vec_from_row(r) for r in tgt_rows])
            X_i_pi = np.vstack([pi_vec_from_row(r) for r in imp_rows])
            X_b = np.vstack([X_g_pi, X_i_pi])
            y_b = np.concatenate([np.ones(len(X_g_pi)), np.zeros(len(X_i_pi))])
            mdl_b = make_model_b(); mdl_b.fit(X_b, y_b)

            # Active-mask Mahalanobis (mirrors auth.py logic)
            active_mask = (p_std > 1e-6) | (np.abs(p_mean) > 1e-6)
            var = p_std ** 2
            safe_var = np.where(var < 1e-10, 1e-10, var)

            attacks = [s for s in samples if s['username'] == tgt]
            print(f"[{tgt}]  genuine={len(g)}  attacks={len(attacks)}")

            for s in attacks:
                vec = np.asarray(s['vec'], dtype=np.float64)
                dump_names = s['feat_names']
                v_a = project_to(vec, dump_names, full_feat_names)
                v_b = project_pi(vec, dump_names)

                rf_a = float(mdl_a.predict_proba(v_a.reshape(1, -1))[0, 1])
                rf_b = float(mdl_b.predict_proba(v_b.reshape(1, -1))[0, 1])

                diff = (v_a - p_mean) * active_mask
                d_sq = float(np.sum(diff ** 2 / safe_var))
                n_active = int(active_mask.sum())
                d_sq_norm = d_sq / max(n_active, 1)
                exponent = float(np.clip(2.5 * (d_sq_norm - 1.0), -500, 500))
                mah = float(1.0 / (1.0 + np.exp(exponent)))

                # Decision-rule outcomes (mirrors auth.py for the keystroke-only path)
                fused_am = fuse_keystroke(rf_a, mah)
                # Model A alone (no Mah, no B): would A grant on its own?
                a_alone_admit = (rf_a >= INSTANT_GRANT) or (rf_a >= PER_USER_THR)
                # Model A + Mahalanobis (no B): a_alone unless mah floor breach
                am_admit = a_alone_admit and (mah >= MAH_FLOOR)
                # Deployed (A + Mah + B): same plus B floor and min-fuse
                if rf_b < PI_FLOOR:
                    deployed_admit = False
                else:
                    conf = min(fused_am, rf_b) if PI_MINFUSE else fused_am
                    deployed_admit = (rf_a >= INSTANT_GRANT and rf_b >= INSTANT_GRANT) \
                                     or (conf >= PER_USER_THR and mah >= MAH_FLOOR)
                # Model B alone: would a hypothetical B-only gate grant?
                b_alone_admit = (rf_b >= PER_USER_THR)

                rows.append({
                    'target': tgt, 'ts': s.get('ts'),
                    'rf_a': f"{rf_a:.4f}", 'rf_b': f"{rf_b:.4f}",
                    'mah': f"{mah:.4f}",
                    'a_alone_admit':    int(a_alone_admit),
                    'a_plus_mah_admit': int(am_admit),
                    'deployed_admit':   int(deployed_admit),
                    'b_alone_admit':    int(b_alone_admit),
                })
                print(f"  rf_a={rf_a:.3f}  rf_b={rf_b:.3f}  mah={mah:.3f}  "
                      f"A={int(a_alone_admit)}  A+Mah={int(am_admit)}  "
                      f"deployed={int(deployed_admit)}  B={int(b_alone_admit)}")
    finally:
        db.close()

    if not rows:
        print("\nNo replays produced."); return

    # Per-sample CSV
    detail = os.path.join(RESULTS, 'same_phrase_attack_replay.csv')
    with open(detail, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # Per-target + overall FAR summary
    by_tgt = {}
    for r in rows:
        by_tgt.setdefault(r['target'], []).append(r)
    summary = os.path.join(RESULTS, 'same_phrase_attack_summary.csv')
    with open(summary, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['target', 'n_attacks',
                    'FAR_modelA_alone', 'FAR_A_plus_Mah',
                    'FAR_deployed_A+Mah+B', 'FAR_modelB_alone'])
        def _far(rs, key):
            return sum(int(r[key]) for r in rs) / max(len(rs), 1)
        for tgt, rs in by_tgt.items():
            w.writerow([tgt, len(rs),
                        f"{_far(rs,'a_alone_admit'):.4f}",
                        f"{_far(rs,'a_plus_mah_admit'):.4f}",
                        f"{_far(rs,'deployed_admit'):.4f}",
                        f"{_far(rs,'b_alone_admit'):.4f}"])
        w.writerow(['__overall__', len(rows),
                    f"{_far(rows,'a_alone_admit'):.4f}",
                    f"{_far(rows,'a_plus_mah_admit'):.4f}",
                    f"{_far(rows,'deployed_admit'):.4f}",
                    f"{_far(rows,'b_alone_admit'):.4f}"])

    print("\n=== SAME-PHRASE ATTACK FAR (lower = better) ===")
    print(f"{'target':<40} {'n':>4} {'A':>8} {'A+Mah':>8} {'deployed':>10} {'B':>8}")
    for tgt, rs in by_tgt.items():
        print(f"{tgt:<40} {len(rs):>4} "
              f"{_far(rs,'a_alone_admit'):>8.4f} "
              f"{_far(rs,'a_plus_mah_admit'):>8.4f} "
              f"{_far(rs,'deployed_admit'):>10.4f} "
              f"{_far(rs,'b_alone_admit'):>8.4f}")
    print(f"{'OVERALL':<40} {len(rows):>4} "
          f"{_far(rows,'a_alone_admit'):>8.4f} "
          f"{_far(rows,'a_plus_mah_admit'):>8.4f} "
          f"{_far(rows,'deployed_admit'):>10.4f} "
          f"{_far(rows,'b_alone_admit'):>8.4f}")
    print(f"\nDetail -> {detail}")
    print(f"Summary -> {summary}")


if __name__ == "__main__":
    main()
