"""
Train a phrase-independent RandomForest (Model B) for one user.

Uses only rhythm/speed/motor features — no digraph timings — so the model
can't be fooled by a same-phrase impostor. Pulls genuine samples from the
DB for the target user and uses every other user's samples as real
impostors.

Usage:
    python ml/train_phrase_independent.py <email>
"""
import os, sys, joblib
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

backend_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"
)
sys.path.insert(0, backend_path)
from database.db import SessionLocal
from database import models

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


def vec(row):
    return np.array([float(getattr(row, n, 0) or 0) for n in PHRASE_INDEPENDENT_FEATS])


def train_for(email):
    safe = email.replace("@", "_at_").replace(".", "_")
    out  = os.path.join(os.path.dirname(__file__), "models", f"{safe}_keystroke_rf_pi.pkl")

    db = SessionLocal()
    user = db.query(models.User).filter(models.User.username == email).first()
    if not user:
        print(f"❌ {email}: user not found"); return None

    gen = (db.query(models.KeystrokeTemplate)
             .filter(models.KeystrokeTemplate.user_id == user.id).all())
    imp = (db.query(models.KeystrokeTemplate)
             .filter(models.KeystrokeTemplate.user_id != user.id).all())
    if len(gen) < 5:
        print(f"⚠️  {email}: only {len(gen)} genuine samples — skipping (need ≥5)")
        return None
    if len(imp) < 10:
        print(f"⚠️  {email}: only {len(imp)} impostor samples available — skipping (need ≥10)")
        return None

    X_gen = np.vstack([vec(r) for r in gen])
    X_imp = np.vstack([vec(r) for r in imp])
    X = np.vstack([X_gen, X_imp])
    y = np.concatenate([np.ones(len(X_gen)), np.zeros(len(X_imp))])

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ])
    pipe.fit(X, y)

    p_gen = pipe.predict_proba(X_gen)[:, 1]
    p_imp = pipe.predict_proba(X_imp)[:, 1]
    print(f"✅ {email}")
    print(f"     genuine : n={len(gen)}  mean={p_gen.mean():.3f}  min={p_gen.min():.3f}")
    print(f"     impostor: n={len(imp)}  mean={p_imp.mean():.3f}  max={p_imp.max():.3f}")

    model_data = {
        "pipeline":      pipe,
        "feature_names": PHRASE_INDEPENDENT_FEATS,
        "n_genuine":     len(gen),
        "n_impostor":    len(imp),
        "self_mean":     float(p_gen.mean()),
        "self_min":      float(p_gen.min()),
        "imp_mean":      float(p_imp.mean()),
        "imp_max":       float(p_imp.max()),
        "model_kind":    "phrase_independent_rf",
    }
    joblib.dump(model_data, out)
    print(f"     saved → {out}")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train_phrase_independent.py <email>")
        sys.exit(1)
    train_for(sys.argv[1])
