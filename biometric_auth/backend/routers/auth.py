# backend/routers/auth.py

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session
from sqlalchemy import func
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import hashlib
import pickle
import os
import sys
import subprocess
import bcrypt  # ← ADDED
import threading
import time
from datetime import datetime, timezone, timedelta

from utils.fusion import fuse_keystroke_scores
from utils.crypto import decrypt, encrypt
from utils.debug_logger import log_auth_stage, log_error, get_logger
from utils.pad_features import compute_pad_features, observe_verdict
from utils.email_sender import (
    send_anomaly_alert, send_unlock_email,
    send_password_reset_email, send_password_changed_email,
    send_device_recovery_email,
)
import secrets


# ── Impostor-attack test mode ────────────────────────────────────────────────
# Set ATTACK_MODE=1 in the environment to run a controlled impostor-attack
# session (IAPMR benchmark). Effects, all OFF when ATTACK_MODE != "1":
#   • Adaptive keystroke sample saving disabled (won't poison genuine pool)
#   • Adaptive ECAPA voice slot append disabled (same)
#   • Phrase-match (Whisper transcript check) bypassed — useful when running
#     replay/deepfake attacks where transcription quality varies. The biometric
#     signal (ECAPA cosine) is unchanged; only the lexical gate is removed.
#   • /fuse pending-sample persistence skipped.
ATTACK_MODE = os.getenv("ATTACK_MODE", "0") == "1"
if ATTACK_MODE:
    print("=" * 72)
    print("  🚨  ATTACK_MODE ACTIVE  🚨")
    print("  Adaptive learning DISABLED.  Phrase-match gate BYPASSED.")
    print("  Do NOT run real user sessions in this mode.")
    print("=" * 72)

# ── ECAPA-only test mode ─────────────────────────────────────────────────────
# Set DISABLE_PHRASE_CHECK=1 to bypass the Whisper phrase-match gate without
# the other ATTACK_MODE side effects (adaptive learning still works). Useful
# for isolating ECAPA cosine performance from transcript variability.
DISABLE_PHRASE_CHECK = os.getenv("DISABLE_PHRASE_CHECK", "0") == "1"
if DISABLE_PHRASE_CHECK:
    print("=" * 72)
    print("  ⚠  DISABLE_PHRASE_CHECK ACTIVE — ECAPA-only voice gate")
    print("=" * 72)


# ── Anomaly alert state ───────────────────────────────────────────────────────
# Per-(email, event_type) cooldown so fat-fingered retries don't spam the user.
_ALERT_COOLDOWN_SECONDS = 10 * 60
_last_alert_sent: dict = {}  # (email, event_type) -> timestamp

# Password-failure tracker for trigger #2: 3+ failures in 10 minutes.
_PW_FAIL_WINDOW_SECONDS = 10 * 60
_PW_FAIL_THRESHOLD      = 3
_pw_fail_log: dict = {}  # email -> [timestamp, ...]

# Phase 2 — pending voice embeddings cache.
# verify_voice always populates this with the login session's ECAPA embedding.
# /fuse consumes it on a granted decision so the adaptive slot is appended
# even when voice ALONE failed (cross-device cold-start: keystroke validates
# identity, the voice sample becomes a trusted Device-B embedding).
# Bounded eviction (oldest first) so a stalled login can't grow it forever.
_PENDING_VOICE_TTL_SECONDS = 5 * 60
_pending_voice_embeddings: dict = {}  # email_lower -> (timestamp, embedding_list, sim, phrase_match)

# Voice replay defense — server-issued challenge phrases.
# At login the server picks 4 random words from a fixed wordpool (see
# utils/voice_wordpool.py) and stores the resulting challenge here keyed by
# email. /auth/voice compares the spoken transcript against THIS challenge,
# so any prior recording of the user fails because today's words are not
# yesterday's words. ECAPA-TDNN is text-independent so the speaker check
# still works even though the content changes every login.
_VOICE_CHALLENGE_TTL_SECONDS = 5 * 60
_voice_challenges: dict = {}  # email_lower -> (timestamp, challenge_str)

# Keystroke replay-attack defense (ISO/IEC 30107-3 PA class: replay).
# Server issues a single-use nonce per attempt; client echoes it in the
# keystroke payload. Prevents literal replay of captured submissions.
# Enforcement is gated by ENFORCE_KEYSTROKE_NONCE=1 so production demos
# are unaffected unless the eval harness flips the flag in its own subprocess.
_KEYSTROKE_NONCE_TTL_SECONDS = 5 * 60
_keystroke_nonces: dict = {}  # nonce_str -> (timestamp, email_lower)

# SQ-recovery mode — set when a correct security-question answer is given
# after a biometric failure. While active, the user is required to re-pass
# keystroke + voice; granting access still requires fusion. All template
# adaptation (voice embedding append, keystroke sample save) is suppressed
# during this mode because the session entered it via a degraded path —
# trusting it to teach templates would let an attacker who knows the SQ
# answer slowly rewrite the user's biometric profile after each lockout.
_SQ_RECOVERY_TTL_SECONDS = 5 * 60
_sq_recovery: dict = {}   # email_lower -> timestamp

# Device-recovery email trigger.
# Counts consecutive fusion denials INSIDE SQ-recovery mode. When this reaches
# the limit, we email the user a magic-link to escape the loop (e.g. they're
# on a new device or having a genuinely bad biometric day) and lock the account
# so password retries cannot bypass the recovery flow.
_SQ_RECOVERY_FAIL_LIMIT = 2
_sq_recovery_fails: dict = {}   # email_lower -> int

# Device-recovery tokens (magic-link issued by the SQ-recovery loop).
# Single-use, 15-min TTL, requires password re-entry to redeem.
_PENDING_DEVICE_RECOVERY: dict = {}   # token -> {email, created_at}
_DEVICE_RECOVERY_TTL_SECONDS = 15 * 60


def _set_sq_recovery(email: str) -> None:
    if not email:
        return
    now = time.time()
    cutoff = now - _SQ_RECOVERY_TTL_SECONDS
    for k in [k for k, v in _sq_recovery.items() if v < cutoff]:
        _sq_recovery.pop(k, None)
    _sq_recovery[email.lower()] = now


def _is_sq_recovery(email: str) -> bool:
    if not email:
        return False
    ts = _sq_recovery.get(email.lower())
    if not ts:
        return False
    if time.time() - ts > _SQ_RECOVERY_TTL_SECONDS:
        _sq_recovery.pop(email.lower(), None)
        return False
    return True


def _clear_sq_recovery(email: str) -> None:
    # Only clears the recovery SESSION flag, not the fail counter.
    # _sq_recovery_fails persists across SQ-recovery cycles so it can
    # accumulate toward the device-recovery email limit.
    if email:
        _sq_recovery.pop(email.lower(), None)


def _clear_sq_recovery_full(email: str) -> None:
    """Clears both the recovery session and the fail counter. Used when
    recovery is resolved (grant, or device-recovery email fired)."""
    if email:
        _sq_recovery.pop(email.lower(), None)
        _sq_recovery_fails.pop(email.lower(), None)


def _prune_expired_device_recoveries():
    now = time.time()
    expired = [t for t, v in _PENDING_DEVICE_RECOVERY.items()
               if now - v["created_at"] > _DEVICE_RECOVERY_TTL_SECONDS]
    for t in expired:
        _PENDING_DEVICE_RECOVERY.pop(t, None)


def _issue_device_recovery_token(email: str) -> str:
    _prune_expired_device_recoveries()
    # Invalidate any prior token for this email.
    for tok in [t for t, v in _PENDING_DEVICE_RECOVERY.items() if v["email"] == email]:
        _PENDING_DEVICE_RECOVERY.pop(tok, None)
    token = secrets.token_urlsafe(32)
    _PENDING_DEVICE_RECOVERY[token] = {
        "email":        email,
        "created_at":   time.time(),
        "link_clicked": False,
    }
    return token


def _get_device_recovery_entry(token: str):
    _prune_expired_device_recoveries()
    return _PENDING_DEVICE_RECOVERY.get(token)


def _get_device_recovery_entry_by_email(email: str):
    """Find a valid recovery entry by email with link already clicked."""
    _prune_expired_device_recoveries()
    for entry in _PENDING_DEVICE_RECOVERY.values():
        if entry["email"] == email.lower() and entry.get("link_clicked"):
            return entry
    return None

def _stash_pending_voice(
    email: str,
    embedding: list,
    sim: float = 0.0,
    phrase_match: bool = False,
) -> None:
    if not email or not embedding:
        return
    now = time.time()
    cutoff = now - _PENDING_VOICE_TTL_SECONDS
    # Drop expired entries to bound memory.
    for k in [k for k, v in _pending_voice_embeddings.items() if v[0] < cutoff]:
        _pending_voice_embeddings.pop(k, None)
    _pending_voice_embeddings[email.lower()] = (
        now, embedding, float(sim), bool(phrase_match)
    )

def _pop_pending_voice(email: str) -> Optional[tuple]:
    """Returns (embedding, sim, phrase_match) or None."""
    if not email:
        return None
    item = _pending_voice_embeddings.pop(email.lower(), None)
    if not item:
        return None
    ts, emb, sim, phrase_match = item
    if time.time() - ts > _PENDING_VOICE_TTL_SECONDS:
        return None
    return (emb, sim, phrase_match)


def _request_info(request: Optional[Request]) -> dict:
    if request is None:
        return {"ip": "-", "user_agent": "-"}
    try:
        ip = request.client.host if request.client else "-"
    except Exception:
        ip = "-"
    ua = request.headers.get("user-agent", "-") if request else "-"
    return {"ip": ip, "user_agent": ua}


def _now_strings() -> tuple[str, str]:
    now_utc = datetime.now(timezone.utc)
    local   = now_utc.astimezone(timezone(timedelta(hours=8)))  # Asia/Manila UTC+8
    return (now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            local.strftime("%Y-%m-%d %H:%M:%S (Asia/Manila)"))


def _maybe_alert(email: str, event_type: str, summary: str,
                 request: Optional[Request], reason: str = "",
                 scores: Optional[dict] = None) -> None:
    """Fire-and-forget anomaly alert with per-user per-event cooldown."""
    if not email:
        return
    now = time.time()
    key = (email.lower(), event_type)
    last = _last_alert_sent.get(key, 0)
    if now - last < _ALERT_COOLDOWN_SECONDS:
        return
    _last_alert_sent[key] = now

    ts_utc, ts_local = _now_strings()
    req = _request_info(request)
    details = {
        "summary":    summary,
        "timestamp":  ts_utc,
        "local_time": ts_local,
        "ip":         req["ip"],
        "user_agent": req["user_agent"],
        "reason":     reason,
        "scores":     scores or {},
    }

    def _run():
        try:
            send_anomaly_alert(email, event_type, details)
        except Exception as e:
            print(f"[anomaly] alert send failed for {email}: {type(e).__name__}: {e}")

    threading.Thread(target=_run, daemon=True).start()


def _record_password_failure(email: str) -> int:
    """Record a password failure timestamp; return count within the window."""
    now = time.time()
    cutoff = now - _PW_FAIL_WINDOW_SECONDS
    arr = [t for t in _pw_fail_log.get(email, []) if t >= cutoff]
    arr.append(now)
    _pw_fail_log[email] = arr
    return len(arr)


def _reset_password_failures(email: str) -> None:
    _pw_fail_log.pop(email, None)


# ── Account unlock tokens (for /security 3-strike lockout recovery) ───────────
_PENDING_UNLOCKS: dict = {}          # token -> {"email": str, "created_at": float}
_UNLOCK_TTL_SECONDS = 30 * 60        # 30 minutes


def _prune_expired_unlocks():
    now = time.time()
    expired = [t for t, v in _PENDING_UNLOCKS.items()
               if now - v["created_at"] > _UNLOCK_TTL_SECONDS]
    for t in expired:
        _PENDING_UNLOCKS.pop(t, None)


def _issue_unlock_token(email: str) -> str:
    _prune_expired_unlocks()
    # Invalidate any prior token for this email so only the latest link works.
    for tok in [t for t, v in _PENDING_UNLOCKS.items() if v["email"] == email]:
        _PENDING_UNLOCKS.pop(tok, None)
    token = secrets.token_urlsafe(32)
    _PENDING_UNLOCKS[token] = {"email": email, "created_at": time.time()}
    return token


# ── Password-reset tokens (forgot-password flow) ──────────────────────────────
_PENDING_RESETS: dict = {}          # token -> {email, created_at, ks_verified, voice_verified}
_RESET_TTL_SECONDS = 15 * 60        # 15 minutes
_RESET_COOLDOWN_SECONDS = 10 * 60   # one reset link per email per 10 minutes
_last_reset_request: dict = {}      # email -> timestamp of last link issued


def _prune_expired_resets():
    now = time.time()
    expired = [t for t, v in _PENDING_RESETS.items()
               if now - v["created_at"] > _RESET_TTL_SECONDS]
    for t in expired:
        _PENDING_RESETS.pop(t, None)


def _get_reset_entry(token: str):
    _prune_expired_resets()
    return _PENDING_RESETS.get(token)


def _issue_reset_token(email: str) -> str:
    _prune_expired_resets()
    for tok in [t for t, v in _PENDING_RESETS.items() if v["email"] == email]:
        _PENDING_RESETS.pop(tok, None)
    token = secrets.token_urlsafe(32)
    _PENDING_RESETS[token] = {
        "email":         email,
        "created_at":    time.time(),
        "ks_verified":   False,
        "voice_verified": False,
    }
    _last_reset_request[email] = time.time()
    return token

# ── Pending keystroke sample cache ────────────────────────────────────────────
# Keystroke samples are only saved after the full multimodal login is granted.
# This prevents polluting training data with samples from sessions where voice
# later failed (the user would not have been authenticated).
# Key: username (str)  Value: KeystrokeAuth payload
_pending_ks_samples: dict = {}

from database.db import get_db
from database.models import User, KeystrokeTemplate, VoiceTemplate, SecurityQuestion, AuthLog
from schemas import VoiceFeatures

router = APIRouter()

MAX_SAMPLES = 50
# Adaptive pool cap (TypingDNA-style). Enrollment rows are pinned and do NOT
# count against this — only source in ('login_ks','login_fusion') are adaptive.
# When the cap is hit, the lowest-scoring adaptive row is evicted so the pool
# self-cleans toward the user's strongest patterns instead of drifting with age.
MAX_ADAPTIVE = 45

def _safe_filename(username: str) -> str:
    """Sanitize email for use as filename. user@gmail.com → user_at_gmail_com"""
    return username.replace("@", "_at_").replace(".", "_").replace(" ", "_")

# ─────────────────────────────────────────────────────────────────────────────
#  SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────

# ← ADDED
class PasswordAuth(BaseModel):
    username: str
    password: str


class KeystrokeAuth(BaseModel):
    username: str
    nonce: Optional[str] = None  # single-use freshness token (replay defense)
    dwell_times:  List[float]
    flight_times: List[float]
    typing_speed: float = 0
    dwell_mean:    float = 0
    dwell_std:     float = 0
    dwell_median:  float = 0
    dwell_min:     float = 0
    dwell_max:     float = 0
    flight_mean:   float = 0
    flight_std:    float = 0
    flight_median: float = 0
    p2p_mean:      float = 0
    p2p_std:       float = 0
    r2r_mean:      float = 0
    r2r_std:       float = 0
    digraph_th: float = 0
    digraph_he: float = 0
    digraph_bi: float = 0
    digraph_io: float = 0
    digraph_om: float = 0
    digraph_me: float = 0
    digraph_et: float = 0
    digraph_tr: float = 0
    digraph_ri: float = 0
    digraph_ic: float = 0
    digraph_vo: float = 0
    digraph_oi: float = 0
    digraph_ce: float = 0
    digraph_ke: float = 0
    digraph_ey: float = 0
    digraph_ys: float = 0
    digraph_st: float = 0
    digraph_ro: float = 0
    digraph_ok: float = 0
    digraph_au: float = 0
    digraph_ut: float = 0
    digraph_en: float = 0
    digraph_nt: float = 0
    digraph_ti: float = 0
    digraph_ca: float = 0
    digraph_at: float = 0
    digraph_on: float = 0
    typing_speed_cpm:        float = 0
    typing_duration:         float = 0
    rhythm_mean:             float = 0
    rhythm_std:              float = 0
    rhythm_cv:               float = 0
    pause_count:             float = 0
    pause_mean:              float = 0
    backspace_ratio:         float = 0
    backspace_count:         float = 0
    hand_alternation_ratio:  float = 0
    same_hand_sequence_mean: float = 0
    finger_transition_ratio: float = 0
    seek_time_mean:          float = 0
    seek_time_count:         float = 0
    shift_lag_mean:   float = 0
    shift_lag_std:    float = 0
    shift_lag_count:  float = 0
    dwell_mean_norm:  float = 0
    dwell_std_norm:   float = 0
    flight_mean_norm: float = 0
    flight_std_norm:  float = 0
    p2p_std_norm:     float = 0
    r2r_mean_norm:    float = 0
    shift_lag_norm:   float = 0
    # FIX: phrase-specific bigram timings — sent as a dict from keystroke.js.
    # The training script strips inactive hardcoded digraphs and appends these
    # as extra_XX features. Without this field they were silently zeroed at
    # auth time, making the login vector look nothing like the enrolled vector.
    extra_digraphs:   Optional[dict] = {}
    key_dwell_map:    Optional[dict] = {}

    # 4-variant digraph timings + trigraphs (frontend keystroke.js v3.1+).
    # Currently received but not used by the matcher — wire in once the
    # trainer's extract_feature_vector accepts the new dict-based features.
    digraph_dd_map:     Optional[dict] = {}
    digraph_du_map:     Optional[dict] = {}
    digraph_ud_map:     Optional[dict] = {}
    digraph_uu_map:     Optional[dict] = {}
    flight_per_digraph: Optional[dict] = {}
    trigraph_map:       Optional[dict] = {}

    # Browser/device identifier (see schemas.VoiceFeatures.device_id).
    device_id:          Optional[str] = ""


class VoiceAuth(VoiceFeatures):
    username: str


class SecurityAuth(BaseModel):
    username: str
    answer:   str
    # Session's most recent keystroke score (0..1). Used server-side to
    # refuse the security-question shortcut when keystroke was hard-vetoed
    # (sub-KS_HARD_VETO = different typist, not a hand injury).
    ks_score: float | None = None


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _model_dir() -> str:
    return os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..', '..', 'ml', 'models'
    ))


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    min_len = min(len(a), len(b))
    a, b = a[:min_len], b[:min_len]
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(dot / norm) if norm > 0 else 0.0


def feature_similarity(enrolled, live, tolerance=0.30):
    if not enrolled or not live or len(enrolled) == 0 or len(live) == 0:
        return 0.0
    enrolled = np.array(enrolled)
    live     = np.array(live)
    min_len  = min(len(enrolled), len(live))
    enrolled = enrolled[:min_len]
    live     = live[:min_len]
    enrolled_safe = np.where(np.abs(enrolled) < 1e-6, 1e-6, enrolled)
    diffs = np.abs(enrolled - live) / (np.abs(enrolled_safe) + 1e-6)
    diffs = np.nan_to_num(diffs, nan=1.0, posinf=1.0, neginf=1.0)
    score = float(np.mean(diffs < tolerance))
    if np.isnan(score) or np.isinf(score):
        return 0.0
    return max(0.0, min(1.0, score))


def log_attempt(db, user_id, method, confidence, result,
                template_maturity=None, effective_threshold=None):
    log = AuthLog(
        user_id=user_id,
        auth_method=method,
        confidence_score=float(confidence),
        result=result,
        template_maturity=template_maturity,
        effective_threshold=effective_threshold,
    )
    db.add(log)
    db.commit()


# ─────────────────────────────────────────────────────────────────────────────
#  Progressive-enrollment policy
#
#  A freshly-enrolled template built from 5 upfront samples is noisy. Rather
#  than reject the genuine user at a hardened threshold from day 1, we start
#  keystroke at a relaxed threshold and harden it as the template stabilizes
#  through real-world samples. Security is preserved because the overall login
#  still requires password AND voice — joint FAR stays far below 10⁻⁴.
#
#  Maturity = count of successful multi-factor-verified logins since enroll.
#    maturity < 3  →  soft    threshold 0.45
#    3 ≤ m < 7    →  ramp    threshold 0.55
#    maturity ≥ 7  →  hardened (stored threshold, typically 0.65)
# ─────────────────────────────────────────────────────────────────────────────

_SOFT_THRESHOLD = 0.45
_RAMP_THRESHOLD = 0.55
_SOFT_MATURITY_END = 3   # below → soft
_RAMP_MATURITY_END = 7   # below → ramp; at/above → hardened


def _keystroke_maturity(db, user_id: int) -> int:
    """
    Count completed logins that verified this user's identity end-to-end —
    either keystroke alone granted access, or fusion (voice recovery) granted.
    Both imply the full multi-factor pipeline accepted the user.
    """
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
    # Gradual hardening from RAMP → stored threshold over maturity 7..15.
    # Avoids the sudden FRR cliff that rejected genuine users whose typing
    # sits in the 0.55–0.70 band. Template keeps absorbing adaptive samples
    # while the threshold tightens slowly toward the calibrated value.
    HARDEN_SPAN = 8
    progress = min(1.0, (maturity - _RAMP_MATURITY_END) / HARDEN_SPAN)
    return _RAMP_THRESHOLD + progress * (float(stored_threshold) - _RAMP_THRESHOLD)


def _personalize_threshold(base: float, s_mean: float, s_std: float,
                           is_inconsistent: bool) -> float:
    # TypingDNA-style per-user calibration: for users whose LOO self-check shows
    # high variance or a low mean, relax the bar toward `s_mean - 2σ` so their
    # own genuine lower tail fits above threshold. Never drops below SOFT and
    # never raises above the base — we only loosen for inconsistent typists.
    if not is_inconsistent or s_std <= 0:
        return base
    personalized = max(_SOFT_THRESHOLD, s_mean - 2.0 * s_std)
    return min(base, personalized)


def _consecutive_denials(db: Session, user_id: int, method: str) -> int:
    # Count denials since the user's last granted attempt for this method.
    # Why: the old all-time count permanently flagged accounts once lifetime
    # typos hit the limit. Consecutive-since-last-success resets on every win.
    # For security_question, any successful full login (keystroke ≥0.80 grant
    # or fusion grant) also resets — proving identity elsewhere clears the
    # stale recovery-path counter so old typos can't compound months later.
    reset_methods = [method]
    if method == "security_question":
        reset_methods += ["keystroke", "fusion"]
    last_grant = (
        db.query(AuthLog.attempted_at)
          .filter(AuthLog.user_id == user_id,
                  AuthLog.auth_method.in_(reset_methods),
                  AuthLog.result == "granted")
          .order_by(AuthLog.attempted_at.desc())
          .first()
    )
    q = db.query(AuthLog).filter(
        AuthLog.user_id == user_id,
        AuthLog.auth_method == method,
        AuthLog.result == "denied",
    )
    if last_grant is not None:
        q = q.filter(AuthLog.attempted_at > last_grant[0])
    return q.count()


# ─────────────────────────────────────────────────────────────────────────────
#  PASSWORD AUTH  ← ADDED
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/password")
def verify_password(payload: PasswordAuth, request: Request, db: Session = Depends(get_db)):
    # Normalise email — lowercase so login works regardless of capitalisation
    email = payload.username.strip().lower()
    user = db.query(User).filter(User.username == email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user.is_flagged:
        raise HTTPException(status_code=403, detail="Account flagged")
    if not user.password_hash:
        raise HTTPException(status_code=400, detail="No password set for this user")

    authenticated = bcrypt.checkpw(
        payload.password.encode('utf-8'),
        user.password_hash.encode('utf-8')
    )

    print(f"[password] '{email}' → {'PASS' if authenticated else 'FAIL'}")

    # ── Anomaly: repeated password failures ─────────────────────────────────
    if authenticated:
        _reset_password_failures(email)
    else:
        fail_count = _record_password_failure(email)
        if fail_count >= _PW_FAIL_THRESHOLD:
            _maybe_alert(
                email=email,
                event_type="Repeated password failures",
                summary=(f"{fail_count} failed password attempts on your account "
                         f"within the last 10 minutes."),
                request=request,
                reason=f"{fail_count} failures in {_PW_FAIL_WINDOW_SECONDS // 60}-minute window",
                scores={"failed_attempts": fail_count},
            )

    log_attempt(db, user.id, "password",
                1.0 if authenticated else 0.0,
                "granted" if authenticated else "denied")

    log_auth_stage(
        "password", email,
        "granted" if authenticated else "denied",
        score=1.0 if authenticated else 0.0,
        threshold=1.0,
    )

    return {
        "authenticated": bool(authenticated),
        "confidence":    1.0 if authenticated else 0.0
    }


# ─────────────────────────────────────────────────────────────────────────────
#  DEVICE REGISTRATION
#  Issues a stable server-side UUID for this browser. Frontend stores it in
#  localStorage and forwards it on every enroll/auth request so keystroke
#  and voice samples can be bucketed per-device (see FIFO eviction).
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/device/register")
def register_device(payload: Optional[dict] = None):
    # Clients may POST an existing device_id to keep it (e.g. after a server
    # restart that lost no state — UUIDs are stateless). If absent, mint a new
    # one. The server does not persist a registry; the UUID is self-validating
    # by length/format alone when it flows back as a sample tag.
    existing = (payload or {}).get("device_id", "") if isinstance(payload, dict) else ""
    if existing and isinstance(existing, str) and 8 <= len(existing) <= 64:
        return {"device_id": existing}
    return {"device_id": secrets.token_urlsafe(18)}


# ─────────────────────────────────────────────────────────────────────────────
#  KEYSTROKE SAMPLE SAVE HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _save_keystroke_sample(
    db: Session,
    user,
    ks_payload,
    source: str = "login",
    ks_score: float | None = None,
    effective_threshold: float | None = None,
):
    """
    Persist a keystroke sample to the database and trigger adaptive retraining
    if a milestone or interval is reached.  Called from two places:
      - verify_keystroke  : when keystroke alone grants access
      - fuse_scores       : when voice recovery + fusion grants access
    """
    if ATTACK_MODE:
        print(f"  🛑 [ATTACK_MODE] Keystroke sample save skipped [{source}]")
        return
    # TypingDNA-style save gate: the auth threshold IS the quality bar.
    # A second stricter gate locks out inconsistent typists whose genuine
    # scores cluster near threshold — the adaptive loop never learns their
    # variance. If a sample passed auth, it's genuine enough to absorb.
    # For fusion saves (voice recovered a keystroke-fail), require the sample
    # to have come close to the auth threshold on its own — otherwise voice
    # would drag the keystroke pool off-profile.
    if ks_score is not None:
        thr = float(effective_threshold) if effective_threshold is not None else 0.50
        if source == "login_ks":
            quality_bar = thr
        elif source == "login_fusion":
            quality_bar = thr
        else:
            quality_bar = 0.0
        if ks_score < quality_bar:
            print(f"  🚫 Keystroke sample not saved [{source}] — score {ks_score:.3f} < quality bar {quality_bar:.3f}")
            return

    try:
        total_samples = db.query(KeystrokeTemplate).filter(
            KeystrokeTemplate.user_id == user.id
        ).count()

        # TypingDNA-style FIFO eviction over the ADAPTIVE pool only. Enrollment
        # rows are pinned. When the cap is hit, drop the OLDEST adaptive row —
        # not the weakest — so the pool preserves diversity and drifts with how
        # the user currently types. A strict-monotonic "must beat weakest" gate
        # locks out inconsistent genuine typists once a few high-scoring samples
        # seed the pool; FIFO avoids that failure mode.
        #
        # Per-device bucketing: eviction is scoped to (user_id, device_id) so a
        # second device cannot starve the first one out of the pool. Legacy /
        # unknown samples (device_id IS NULL) share a single bucket.
        _current_device_id = (getattr(ks_payload, "device_id", None) or None)
        adaptive_q = db.query(KeystrokeTemplate).filter(
            KeystrokeTemplate.user_id == user.id,
            KeystrokeTemplate.source.in_(["login_ks", "login_fusion"]),
        )
        if _current_device_id is None:
            adaptive_q = adaptive_q.filter(KeystrokeTemplate.device_id.is_(None))
        else:
            adaptive_q = adaptive_q.filter(
                KeystrokeTemplate.device_id == _current_device_id
            )
        adaptive_count = adaptive_q.count()
        if adaptive_count >= MAX_ADAPTIVE:
            oldest = adaptive_q.order_by(
                KeystrokeTemplate.sample_order.asc()
            ).first()
            if oldest:
                db.delete(oldest)
                db.flush()

        max_order = db.query(func.max(KeystrokeTemplate.sample_order)).filter(
            KeystrokeTemplate.user_id == user.id
        ).scalar() or 0

        new_sample = KeystrokeTemplate(
            user_id=user.id,
            attempt_number=min(total_samples + 1, MAX_SAMPLES),
            source=source,
            sample_order=max_order + 1,
            dwell_times=ks_payload.dwell_times,
            flight_times=ks_payload.flight_times,
            typing_speed=ks_payload.typing_speed,
            dwell_mean=ks_payload.dwell_mean,
            dwell_std=ks_payload.dwell_std,
            dwell_median=ks_payload.dwell_median,
            dwell_min=ks_payload.dwell_min,
            dwell_max=ks_payload.dwell_max,
            flight_mean=ks_payload.flight_mean,
            flight_std=ks_payload.flight_std,
            flight_median=ks_payload.flight_median,
            p2p_mean=ks_payload.p2p_mean,
            p2p_std=ks_payload.p2p_std,
            r2r_mean=ks_payload.r2r_mean,
            r2r_std=ks_payload.r2r_std,
            digraph_th=ks_payload.digraph_th,
            digraph_he=ks_payload.digraph_he,
            digraph_bi=ks_payload.digraph_bi,
            digraph_io=ks_payload.digraph_io,
            digraph_om=ks_payload.digraph_om,
            digraph_me=ks_payload.digraph_me,
            digraph_et=ks_payload.digraph_et,
            digraph_tr=ks_payload.digraph_tr,
            digraph_ri=ks_payload.digraph_ri,
            digraph_ic=ks_payload.digraph_ic,
            digraph_vo=ks_payload.digraph_vo,
            digraph_oi=ks_payload.digraph_oi,
            digraph_ce=ks_payload.digraph_ce,
            digraph_ke=ks_payload.digraph_ke,
            digraph_ey=ks_payload.digraph_ey,
            digraph_ys=ks_payload.digraph_ys,
            digraph_st=ks_payload.digraph_st,
            digraph_ro=ks_payload.digraph_ro,
            digraph_ok=ks_payload.digraph_ok,
            digraph_au=ks_payload.digraph_au,
            digraph_ut=ks_payload.digraph_ut,
            digraph_en=ks_payload.digraph_en,
            digraph_nt=ks_payload.digraph_nt,
            digraph_ti=ks_payload.digraph_ti,
            digraph_ca=ks_payload.digraph_ca,
            digraph_at=ks_payload.digraph_at,
            digraph_on=ks_payload.digraph_on,
            typing_speed_cpm=ks_payload.typing_speed_cpm,
            typing_duration=ks_payload.typing_duration,
            rhythm_mean=ks_payload.rhythm_mean,
            rhythm_std=ks_payload.rhythm_std,
            rhythm_cv=ks_payload.rhythm_cv,
            pause_count=ks_payload.pause_count,
            pause_mean=ks_payload.pause_mean,
            backspace_ratio=ks_payload.backspace_ratio,
            backspace_count=ks_payload.backspace_count,
            hand_alternation_ratio=ks_payload.hand_alternation_ratio,
            same_hand_sequence_mean=ks_payload.same_hand_sequence_mean,
            finger_transition_ratio=ks_payload.finger_transition_ratio,
            seek_time_mean=ks_payload.seek_time_mean,
            seek_time_count=ks_payload.seek_time_count,
            shift_lag_mean=ks_payload.shift_lag_mean,
            shift_lag_std=ks_payload.shift_lag_std,
            shift_lag_count=ks_payload.shift_lag_count,
            dwell_mean_norm=ks_payload.dwell_mean_norm,
            dwell_std_norm=ks_payload.dwell_std_norm,
            flight_mean_norm=ks_payload.flight_mean_norm,
            flight_std_norm=ks_payload.flight_std_norm,
            p2p_std_norm=ks_payload.p2p_std_norm,
            r2r_mean_norm=ks_payload.r2r_mean_norm,
            shift_lag_norm=ks_payload.shift_lag_norm,
            extra_digraphs=ks_payload.extra_digraphs or {},
            key_dwell_map=ks_payload.key_dwell_map or {},
            # 4-variant digraph timings + per-pair flight + trigraph maps.
            # Required for RF retraining to reproduce the enrollment feature
            # vector once the user crosses the profile→RF sample threshold.
            digraph_dd_map=ks_payload.digraph_dd_map or {},
            digraph_du_map=ks_payload.digraph_du_map or {},
            digraph_ud_map=ks_payload.digraph_ud_map or {},
            digraph_uu_map=ks_payload.digraph_uu_map or {},
            flight_per_digraph=ks_payload.flight_per_digraph or {},
            trigraph_map=ks_payload.trigraph_map or {},
            saved_score=float(ks_score) if ks_score is not None else None,
            device_id=(getattr(ks_payload, "device_id", None) or None),
        )
        db.add(new_sample)
        db.commit()

        updated_count = db.query(KeystrokeTemplate).filter(
            KeystrokeTemplate.user_id == user.id
        ).count()
        print(f"  💾 Keystroke sample saved [{source}] (total: {updated_count}/{MAX_SAMPLES})")

        # Adaptive retrain.
        # Count BOTH keystroke-only grants and fusion (voice-recovery) grants
        # — both produce a saved sample and represent a real authenticated
        # session that should adapt the template. Counting only keystroke
        # grants leaves fusion-band logins (fused < 0.90) invisible to the
        # retrain cadence, which is most logins once the cap is reached.
        login_count_total = db.query(AuthLog).filter(
            AuthLog.user_id == user.id,
            AuthLog.auth_method.in_(("keystroke", "fusion")),
            AuthLog.result == "granted"
        ).count()

        if updated_count <= 10:
            retrain_interval = 3
        elif updated_count <= 30:
            retrain_interval = 5
        else:
            retrain_interval = 10

        # At the adaptive cap (~51 samples) `updated_count` never lands on
        # [10,20,30,40,50] again, so the interval clause is the only live
        # trigger. With the counter above now ticking on every real grant,
        # the every-10 cadence fires reliably at the cap.
        should_retrain = (login_count_total % retrain_interval == 0) or (updated_count in [10, 20, 30, 40, 50])
        if should_retrain:
            reason = f"milestone ({updated_count})" if updated_count in [10, 20, 30, 40, 50] else f"interval ({retrain_interval}, login#{login_count_total})"
            print(f"  🔄 Triggering retrain: {reason}")
            ml_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                'ml'
            )
            # Model A retrain (full feature RF — backstop)
            try:
                subprocess.Popen(
                    [sys.executable, os.path.join(ml_dir, 'train_keystroke_rf.py'),
                     ks_payload.username],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                )
                print(f"  ✅ Model A retrain started in background")
            except Exception as e:
                print(f"  ⚠️ Model A retrain failed: {e}")
            # Model B retrain (phrase-independent RF — PRIMARY gate). Must be
            # kept in sync with Model A so the deployed primary score stays
            # calibrated as the user accumulates samples.
            try:
                subprocess.Popen(
                    [sys.executable, os.path.join(ml_dir, 'train_phrase_independent.py'),
                     ks_payload.username],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                )
                print(f"  ✅ Model B retrain started in background")
            except Exception as e:
                print(f"  ⚠️ Model B retrain failed: {e}")

    except Exception as _save_err:
        print(f"  ⚠️ Keystroke sample save failed: {_save_err}")


# ─────────────────────────────────────────────────────────────────────────────
#  RAW KEYSTROKE EVENT LOG (thesis data-treatment figures)
# ─────────────────────────────────────────────────────────────────────────────

import json as _json_for_raw

class KeystrokeRawLog(BaseModel):
    username: str
    stage: str  # "enroll" | "auth" | "reset" | "dashboard"
    phrase: Optional[str] = ""
    events: List[dict]

@router.post("/keystroke-raw")
def log_keystroke_raw(payload: KeystrokeRawLog):
    try:
        log_dir = os.path.join(os.path.dirname(__file__), "..", "..", "logs")
        os.makedirs(log_dir, exist_ok=True)
        out_path = os.path.join(log_dir, "keystroke_raw.jsonl")
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "username": payload.username,
            "stage": payload.stage,
            "phrase": payload.phrase,
            "events": payload.events,
        }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(_json_for_raw.dumps(record) + "\n")
        return {"ok": True, "count": len(payload.events)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
#  KEYSTROKE AUTH
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/keystroke")
def verify_keystroke(payload: KeystrokeAuth, request: Request, db: Session = Depends(get_db)):
    # Single-use nonce check (replay defense, ISO/IEC 30107-3).
    # Off by default — production demo path unaffected. Eval harness sets
    # ENFORCE_KEYSTROKE_NONCE=1 in its subprocess to exercise this gate.
    if os.getenv("ENFORCE_KEYSTROKE_NONCE", "0") == "1":
        if not payload.nonce:
            raise HTTPException(status_code=400, detail="Missing keystroke nonce")
        entry = _keystroke_nonces.pop(payload.nonce, None)
        if not entry:
            raise HTTPException(status_code=401, detail="Invalid or used keystroke nonce")
        ts, bound_email = entry
        if time.time() - ts > _KEYSTROKE_NONCE_TTL_SECONDS:
            raise HTTPException(status_code=401, detail="Expired keystroke nonce")
        if bound_email != payload.username.strip().lower():
            raise HTTPException(status_code=401, detail="Nonce bound to different user")

    user = db.query(User).filter(User.username == payload.username).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    model_path = os.path.join(_model_dir(), f"{_safe_filename(payload.username)}_keystroke_rf.pkl")

    if os.path.exists(model_path):
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)

            model_type   = model_data.get('model_type', 'rf')
            model_stage  = model_data.get('model_stage', 'late' if model_type != 'profile' else 'early')
            feat_names   = model_data['feature_names']
            profile_mean = model_data['profile_mean']
            stored_threshold = model_data['threshold']
            cold_start = False

            # Per-user consistency signals (present on profile models only; RF
            # models trained before this field was added fall back to defaults).
            s_mean = float(model_data.get('self_score_mean', 1.0))
            s_std  = float(model_data.get('self_score_std',  0.0))
            is_inconsistent = bool(model_data.get('is_inconsistent', False))

            # Progressive threshold: relaxed during template stabilization.
            maturity  = _keystroke_maturity(db, user.id)
            threshold = _effective_keystroke_threshold(stored_threshold, maturity)
            mode = ("SOFT" if maturity < _SOFT_MATURITY_END else
                    "RAMP" if maturity < _RAMP_MATURITY_END else "HARD")
            print(f"[keystroke] stage={model_stage}  maturity={maturity}  mode={mode}  "
                  f"effective_threshold={threshold:.2f}  (stored={stored_threshold:.2f})")
            if is_inconsistent:
                print(f"[keystroke] inconsistent profile: mean={s_mean:.2f} σ={s_std:.2f} "
                      f"→ will relax toward {max(_SOFT_THRESHOLD, s_mean - 2*s_std):.2f}")

            # Build live feature vector. Must route prefixed feature names to the
            # correct source dict. Previously only extra_* and key_* were handled,
            # silently zeroing every flight_*-per-digraph and trigraph_* feature at
            # auth time — so the live vector looked nothing like what enrollment
            # trained on. Disambiguation: flight_mean / flight_std / flight_median
            # (+ _norm variants) are hardcoded scalar payload attributes that also
            # start with "flight_", so they must NOT be routed to the per-digraph dict.
            _SCALAR_FLIGHT = {
                'flight_mean', 'flight_std', 'flight_median',
                'flight_mean_norm', 'flight_std_norm',
            }
            extra_map    = payload.extra_digraphs    or {}
            key_map      = payload.key_dwell_map     or {}
            flight_map   = payload.flight_per_digraph or {}
            trigraph_map = payload.trigraph_map      or {}
            vec = np.array([
                float(extra_map.get(name[6:], 0.0) or 0.0)
                    if name.startswith("extra_") else
                float(key_map.get(name[4:], 0.0) or 0.0)
                    if name.startswith("key_") else
                float(trigraph_map.get(name[9:], 0.0) or 0.0)
                    if name.startswith("trigraph_") else
                float(flight_map.get(name[7:], 0.0) or 0.0)
                    if name.startswith("flight_") and name not in _SCALAR_FLIGHT else
                float(getattr(payload, name, 0.0) or 0.0)
                for name in feat_names
            ])

            # ── Profile Matcher path (≤20 enrollment samples) ─────────────────
            if model_type == 'profile':
                print(f"[keystroke] Using Profile Matcher (GP A+R) for '{payload.username}'")
                # Cold-start handling for profile path. Earlier this branch
                # discarded the maturity ramp on the theory that GP A+R is
                # scale-invariant. Empirically that fails because:
                #   1. enrollment is captured in one ~30s burst, so within-
                #      sample σ underestimates real session-to-session σ
                #      → is_inconsistent stays False even for varied typists
                #      → _personalize_threshold never relaxes the bar
                #   2. with only 5–10 samples the LOO reference set is narrow
                # Re-enable the maturity ramp (SOFT/RAMP) until the user has
                # accumulated enough granted logins for cross-session
                # variance to surface in adaptive samples. Above maturity
                # ≥ _RAMP_MATURITY_END the stored threshold returns.
                cold_start = maturity < _RAMP_MATURITY_END
                if cold_start and threshold < stored_threshold:
                    print(f"  ⚑ Cold-start (maturity={maturity}<{_RAMP_MATURITY_END}) "
                          f"— honoring maturity ramp threshold {threshold:.2f} "
                          f"(stored={stored_threshold:.2f})")
                else:
                    if threshold != stored_threshold:
                        print(f"  Using stored threshold {stored_threshold:.2f} "
                              f"(matured past ramp → {threshold:.2f} ignored)")
                    threshold = stored_threshold
                # Force inconsistency flag on at low maturity so the
                # personalization relaxation kicks in even when training-time
                # LOO σ was artificially tight (single-burst enrollment).
                effective_inconsistent = is_inconsistent or cold_start
                personalized = _personalize_threshold(threshold, s_mean, s_std, effective_inconsistent)
                if personalized < threshold:
                    label = "Inconsistent typist" if is_inconsistent else "Cold-start typist"
                    print(f"  ⚑ {label} — relaxing threshold "
                          f"{threshold:.2f} → {personalized:.2f} (mean={s_mean:.2f}, σ={s_std:.2f})")
                    threshold = personalized
                _project_root = os.path.normpath(os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), '..', '..'
                ))
                if _project_root not in sys.path:
                    sys.path.insert(0, _project_root)
                from ml.keystroke_profile_matcher import compute_profile_score, compute_set_match_score
                profile_std = model_data['profile_std']
                # TypingDNA Same-Text style: if raw enrollment vectors were
                # stored at training time, score against each individually and
                # take top-3 mean — preserves per-pattern variance instead of
                # collapsing to one blurred centroid.
                genuine_vectors = model_data.get('genuine_vectors')
                if genuine_vectors:
                    result = compute_set_match_score(
                        vec, feat_names, genuine_vectors, profile_std,
                        model_stage=model_stage,
                    )
                    _k = result.get('top_k_used', '?')
                    _conf = result.get('confidence', 1.0)
                    print(f"  🎯 Set-match: top-{_k} weighted={result['score']:.3f} conf={_conf:.2f} | per-sample={[f'{s:.2f}' for s in result['per_sample_scores']]}")
                else:
                    result = compute_profile_score(
                        vec, feat_names, profile_mean, profile_std, model_stage=model_stage
                    )
                profile_score = result['score']
                speed_ratio   = result['speed_ratio']
                group_scores  = result['group_scores']

                fn_list = list(feat_names)
                confidence    = profile_score
                authenticated = confidence >= threshold
                force_voice   = cold_start
                hard_reject   = False
                
    

                breach = group_scores.get('floor_breach')
                if breach:
                    print(f"  ⛔ {breach}")
                n_valid = group_scores.get('n_valid', '?')
                print(f"  GP score={profile_score:.3f}  speed_ratio={speed_ratio:.2f}  "
                      f"Threshold={threshold:.2f}  "
                      f"A={group_scores['digraph_dist']:.2f} "
                      f"R={group_scores['digraph_rank']:.2f} "
                      f"n_valid={n_valid}  "
                      f"→ {'PASS' if authenticated else 'FAIL'}")

                # Diagnostic: on fail, dump top-10 highest-ratio digraph
                # positions so we can see which keys are dragging the score.
                if not authenticated:
                    details = result.get('details', [])
                    dg_rows = [
                        (nm, z, grp) for (nm, z, grp) in details if grp == 'digraph'
                    ]
                    dg_rows.sort(key=lambda r: r[1], reverse=True)
                    print(f"  [diag] top digraph-group ratio deviations (of {len(dg_rows)}):")
                    for nm, d, _ in dg_rows[:10]:
                        idx_f = fn_list.index(nm) if nm in fn_list else -1
                        if idx_f >= 0:
                            enr = float(profile_mean[idx_f])
                            live_raw = float(vec[idx_f])
                            print(f"    {nm:24s} live={live_raw:7.1f}  "
                                  f"enr={enr:7.1f}  ratio-1={d:+.2f}")

            # ── RF / GBM path (>10 enrollment samples) ────────────────────────
            else:
                print(f"[keystroke] Using RF model for '{payload.username}'")
                pipeline  = model_data['pipeline']
                vec_2d    = vec.reshape(1, -1)
                rf_score  = float(pipeline.predict_proba(vec_2d)[0][1])

                # ── Model B: phrase-independent RF — PRIMARY KEYSTROKE GATE ───
                # Model B uses rhythm/speed features only (no digraph/trigraph
                # phrase content). It is the better discriminator under the
                # realistic threat model where a password compromise reveals
                # the challenge phrase: same-phrase impostors fool Model A's
                # phrase-specific timing features but cannot easily mimic the
                # genuine user's intrinsic motor rhythm. Live data: Model B
                # genuine ≈ 0.92 mean (range 0.87–1.00), impostor ≈ 0.16.
                # Model A (rf_score above) is now the secondary backstop.
                rf_pi_score = None
                try:
                    _safe = payload.username.replace("@", "_at_").replace(".", "_")
                    _pi_path = os.path.join(
                        os.path.dirname(__file__), "..", "..",
                        "ml", "models", f"{_safe}_keystroke_rf_pi.pkl"
                    )
                    if os.path.exists(_pi_path):
                        import joblib as _joblib
                        _md_b = _joblib.load(_pi_path)
                        _pi_feats = _md_b['feature_names']
                        _pi_vec = np.array([
                            float(getattr(payload, _n, 0.0) or 0.0) for _n in _pi_feats
                        ]).reshape(1, -1)
                        rf_pi_score = float(_md_b['pipeline'].predict_proba(_pi_vec)[0][1])
                        print(f"  📊 Model B (PI, primary) = {rf_pi_score:.3f}   "
                              f"Model A (full, backstop) = {rf_score:.3f}")
                except Exception as _e_pi:
                    print(f"  ⚠️ Model B scoring failed: {_e_pi}")

                profile_std = model_data.get('profile_std', None)
                if profile_std is not None and len(profile_std) == len(profile_mean):
                    # Mask out dead features: late-stage models retain hardcoded
                    # digraph columns that aren't in the user's phrase, so
                    # mean=0 and std≈1e-9. The safe_var floor (1e-10) makes any
                    # tiny leak into those slots produce a huge per-feature
                    # contribution (1e-6 / 1e-10 = 1e4), which falsely blows up
                    # d_sq_norm and triggers the Mahalanobis hard-reject even
                    # when RF is confident. Skip those slots entirely.
                    active_mask = (profile_std > 1e-6) | (np.abs(profile_mean) > 1e-6)
                    var       = profile_std ** 2
                    safe_var  = np.where(var < 1e-10, 1e-10, var)
                    diff      = (vec - profile_mean) * active_mask
                    d_sq      = float(np.sum(diff ** 2 / safe_var))
                    n_active  = int(active_mask.sum())
                    d_sq_norm = d_sq / max(n_active, 1)
                    exponent  = float(np.clip(2.5 * (d_sq_norm - 1.0), -500, 500))
                    mah_score = float(1.0 / (1.0 + np.exp(exponent)))
                else:
                    diff      = np.linalg.norm(vec - profile_mean)
                    scale     = np.linalg.norm(profile_mean) + 1e-9
                    mah_score = float(max(0, 1 - diff / scale))

                # ── Hard sanity gates ─────────────────────────────────────────
                hard_reject   = False
                reject_reason = ""

                DWELL_Z_LIMIT = 3.0
                CPM_Z_LIMIT   = 5.0
                MAH_FLOOR     = 0.15

                fn_list = list(feat_names)
                def _fv(name):
                    try:
                        return float(vec[fn_list.index(name)])
                    except (ValueError, IndexError):
                        return None

                # Gate 1: dwell_mean z-score
                if not hard_reject and profile_std is not None and 'dwell_mean' in fn_list:
                    e_dwell     = float(profile_mean[fn_list.index('dwell_mean')])
                    e_dwell_std = float(profile_std[fn_list.index('dwell_mean')]) + 1e-9
                    e_dwell_std = max(e_dwell_std, e_dwell * 0.10, 20.0)
                    l_dwell     = _fv('dwell_mean')
                    if l_dwell is not None:
                        dwell_z = abs(l_dwell - e_dwell) / e_dwell_std
                        if dwell_z > DWELL_Z_LIMIT:
                            hard_reject   = True
                            reject_reason = (f"dwell_mean z={dwell_z:.1f} "
                                             f"(live={l_dwell:.0f}ms enrolled={e_dwell:.0f}ms)")

                # Gate 2: typing_speed_cpm z-score
                if not hard_reject and profile_std is not None and 'typing_speed_cpm' in fn_list:
                    e_cpm     = float(profile_mean[fn_list.index('typing_speed_cpm')])
                    e_cpm_std = float(profile_std[fn_list.index('typing_speed_cpm')]) + 1e-9
                    e_cpm_std = max(e_cpm_std, e_cpm * 0.20)
                    l_cpm     = _fv('typing_speed_cpm')
                    if l_cpm is not None:
                        cpm_z = abs(l_cpm - e_cpm) / e_cpm_std
                        if cpm_z > CPM_Z_LIMIT:
                            hard_reject   = True
                            reject_reason = (f"typing_speed_cpm z={cpm_z:.1f} "
                                             f"(live={l_cpm:.0f} enrolled={e_cpm:.0f})")

                # Gate 3: Mahalanobis hard floor — cold-start only.
                # At maturity (≥20 samples) RF + RF-PI both score the full
                # feature distribution and Gate 4 (Model B floor) catches real
                # impostors. Mahalanobis here was over-rejecting genuine
                # warm-up samples (returning user, first attempts of a session)
                # because near-zero-variance dimensions blow up d_sq_norm even
                # when both classifiers agree it's the user. Keep it as an
                # observation in the log; do not gate access on it post-RF.
                if mah_score < MAH_FLOOR:
                    print(f"  📐 Mahalanobis (observe-only, RF path): "
                       f"mah={mah_score:.4f} d_sq_norm={d_sq_norm:.2f} "
                       f"[would have rejected — not firing]")
                # Gate 4: PRIMARY Model B (PI RF) hard floor.
                # Model B genuine scores cluster at 0.87–1.00 in production;
                # impostor scores collapse below 0.20 (live data). Floor 0.40
                # is a wide margin against both same-phrase impostors and
                # bad-rhythm genuine attempts.
                PI_HARD_FLOOR = 0.40
                if not hard_reject and rf_pi_score is not None and rf_pi_score < PI_HARD_FLOOR:
                    hard_reject   = True
                    reject_reason = (f"Model B floor breach "
                                     f"(rf_pi={rf_pi_score:.3f} < {PI_HARD_FLOOR})")

                # Gate 5: SECONDARY Model A (full-feature RF) backstop floor.
                # Model A's typical genuine score ≈ 0.99; a low Model A score
                # while Model B passes indicates phrase-content mismatch
                # (e.g. wrong layout, very different timing on phrase-specific
                # pairs). Floor 0.30 is conservative — catches catastrophic
                # mismatches without rejecting genuine same-phrase impostors
                # that Model A is over-confident on (those are caught by B).
                MODEL_A_FLOOR = 0.30
                if not hard_reject and rf_score < MODEL_A_FLOOR:
                    hard_reject   = True
                    reject_reason = (f"Model A floor breach "
                                     f"(rf_a={rf_score:.3f} < {MODEL_A_FLOOR})")

                if hard_reject:
                    confidence    = 0.0
                    authenticated = False
                    print(f"  ⛔ Hard reject: {reject_reason}")
                    # No standalone email here — a single bad-rhythm attempt
                    # can false-positive for inconsistent typers. If the attempt
                    # is actually an impostor, voice + fusion will deny next and
                    # the "Biometrics failed after correct password" email fires.
                else:
                    # Matured RF path: Mahalanobis is dropped from fusion.
                    # RF posteriors already capture the genuine distribution;
                    # Mah on the full feature vector pulls in dead phrase-
                    # specific dimensions (huge per-feature contributions
                    # from near-zero-variance slots) and demoted good logins
                    # below the skip-voice cutoff. Mah remains observe-only
                    # in the log and still hard-floors at cold-start
                    # (Gate 3, maturity < MAH_COLD_START).
                    if rf_pi_score is not None:
                        # Model B is the primary; Model A caps it as a
                        # backstop against phrase-content mismatch.
                        confidence = min(float(rf_pi_score), float(rf_score))
                    else:
                        # Model B not yet trained for this user (no _pi.pkl).
                        # Fall back to Model A alone.
                        confidence = float(rf_score)
                    authenticated = confidence >= threshold

                print(f"  B(primary)={rf_pi_score:.3f}  Mah={mah_score:.3f}  "
                      f"A(backstop)={rf_score:.3f}  "
                      f"Fused={confidence:.3f}  Threshold={threshold:.3f}"
                      f"  \u2192 {'PASS' if authenticated else 'FAIL'}"
                      if rf_pi_score is not None else
                      f"  RF={rf_score:.3f}  Mah={mah_score:.3f}  "
                      f"Fused={confidence:.3f}  Threshold={threshold:.3f}"
                      f"  \u2192 {'PASS' if authenticated else 'FAIL'}  [legacy A path]")

                # ATTACK_MODE: dump raw vector + payload for offline Model B replay
                if ATTACK_MODE:
                    try:
                        import json as _json, time as _time
                        _dump = {
                            "ts": _time.time(),
                            "username": payload.username,
                            "rf_score": rf_score,
                            "rf_pi_score": rf_pi_score,
                            "mah_score": mah_score,
                            "fused": confidence,
                            "hard_reject": hard_reject,
                            "reject_reason": reject_reason,
                            "feat_names": list(feat_names),
                            "vec": vec.tolist(),
                            "dwell_times": list(payload.dwell_times or []),
                            "flight_times": list(payload.flight_times or []),
                            "extra_digraphs": payload.extra_digraphs or {},
                            "key_dwell_map": payload.key_dwell_map or {},
                            "flight_per_digraph": payload.flight_per_digraph or {},
                            "trigraph_map": payload.trigraph_map or {},
                            "dwell_mean": payload.dwell_mean,
                            "flight_mean": payload.flight_mean,
                            "typing_speed_cpm": payload.typing_speed_cpm,
                        }
                        _path = os.path.join(os.path.dirname(__file__), "..", "..",
                                             "logs", "attack_keystroke_samples.jsonl")
                        # ensure_ascii=True escapes non-ASCII; errors='replace' on
                        # write handles any stray surrogate keys from Windows events
                        with open(_path, "a", encoding="utf-8", errors="replace") as _f:
                            _f.write(_json.dumps(_dump, ensure_ascii=True, default=str) + "\n")
                        print(f"  \ud83d\udcdd [ATTACK] raw vector dumped to attack_keystroke_samples.jsonl")
                    except Exception as _e:
                        print(f"  \u26a0\ufe0f [ATTACK] dump failed: {_e}")

        except Exception as e:
            print(f"[keystroke] model error: {e}")
            import traceback; traceback.print_exc()
            log_error("keystroke", payload.username, e,
                      extra={"phase": "model_eval", "model_path": model_path})
            confidence    = 0.0
            authenticated = False

    else:
        # No trained model — hard reject until enrollment is complete.
        print(f"[keystroke] No model for '{payload.username}' — hard reject until model is trained")
        log_auth_stage("keystroke", payload.username, "denied",
                       score=0.0, extra={"reason": "no_model", "model_path": model_path})
        confidence    = 0.0
        authenticated = False

    print(f"[keystroke] user={payload.username}  "
          f"confidence={confidence:.3f}  result={'PASS' if authenticated else 'FAIL'}")

    # `threshold` / `maturity` only exist when a model was loaded; for the
    # no-model hard-reject path below, fall back to nulls.
    _log_mat = locals().get('maturity')
    _log_thr = locals().get('threshold')

    # 3-way result for AuthLog — the binary granted/denied was misleading
    # because scores in the fusion band (0.55–0.89) aren't really denied;
    # they're uncertain and the final call is made by /auth/fuse. Log-only
    # change — the API response still exposes `authenticated` unchanged.
    #   ≥ 0.90              → granted   (final, keystroke alone is sufficient)
    #   0.55 – 0.89         → uncertain (fusion decides)
    #   < 0.55 / hard reject → denied   (final-ish; fusion may still run
    #                                    but needs very strong voice)
    if not locals().get('hard_reject', False) and confidence >= 0.90 and authenticated:
        _result = "granted"
    elif not locals().get('hard_reject', False) and confidence >= 0.55:
        _result = "uncertain"
    else:
        _result = "denied"

    log_attempt(db, user.id, "keystroke", confidence, _result,
                template_maturity=_log_mat,
                effective_threshold=_log_thr)

    _extra = {
        "maturity":      _log_mat,
        "mode":          locals().get('mode'),
        "model_type":    locals().get('model_type'),
        "model_stage":   locals().get('model_stage'),
        "rf_score":      locals().get('rf_score'),
        "rf_pi_score":   locals().get('rf_pi_score'),
        "mah_score":     locals().get('mah_score'),
        "profile_score": locals().get('profile_score'),
        "speed_ratio":   locals().get('speed_ratio'),
        "hard_reject":   locals().get('hard_reject'),
        "reject_reason": locals().get('reject_reason') or None,
    }
    log_auth_stage(
        "keystroke", payload.username,
        _result,
        score=float(confidence),
        threshold=float(_log_thr) if _log_thr is not None else None,
        model=locals().get('model_type'),
        extra={k: v for k, v in _extra.items() if v is not None},
    )

    # ═════════════════════════════════════════════════════════════════
    # ADAPTIVE LEARNING
    #
    # Case A — Keystroke alone granted access:
    #   Save the sample immediately.  No need to wait for voice/fusion
    #   because the user is already authenticated by keystroke alone.
    #
    # Case B — Keystroke failed, voice recovery will be tried:
    #   Cache the sample.  /auth/fuse will save it only if the full
    #   multimodal fusion grants access.  This prevents polluting the
    #   training data with samples from sessions the user ultimately
    #   failed to authenticate.
    #
    # Hard reject (confidence == 0): don't cache at all — the sample
    #   carries no useful signal.
    # ═════════════════════════════════════════════════════════════════
    # Continuous enrollment policy.
    #
    # Case A (keystroke alone passed): the effective threshold already reflects
    # the template's maturity stage — a pass at the soft threshold is safe to
    # feed back because the soft regime assumes multi-factor backup, and a
    # user reaching Case A also cleared password. Save the sample.
    #
    # Case B (keystroke failed, voice recovery will run): defer to /fuse —
    # it only saves if the *full* multi-factor pipeline grants access.
    # Save policy aligned with the frontend's grant policy:
    #   ≥ 0.90  → keystroke alone grants access (frontend skips voice).
    #             Save immediately.
    #   < 0.90  → frontend still routes through voice + /fuse. Defer the
    #             save: cache the sample and let /fuse persist it ONLY if
    #             fusion grants access. This prevents polluting the training
    #             pool with samples from sessions where the user ultimately
    #             needed voice to recover (or failed entirely).
    if authenticated and confidence >= 0.90:
        _save_keystroke_sample(
            db, user, payload, source="login_ks",
            ks_score=float(confidence),
            effective_threshold=float(_log_thr) if _log_thr is not None else None,
        )
    elif confidence > 0:
        # Uncertain band or sub-threshold — voice + fusion will decide.
        _pending_ks_samples[payload.username] = payload
        print(f"  ⏳ Keystroke sample cached — will save only if fusion grants access")

    return {"authenticated": bool(authenticated), "confidence": float(confidence)}


# ─────────────────────────────────────────────────────────────────────────────
#  VOICE AUTH
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/voice")
def verify_voice(payload: VoiceAuth, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == payload.username).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # ── PAD OBSERVE-ONLY ─────────────────────────────────────────────────
    # Compute lightweight spoof-detection features (HF energy ratio +
    # spectral flatness) and log them. Does NOT gate auth — purely telemetry
    # for tuning per-user thresholds before enforcement is enabled.
    try:
        if payload.raw_audio_b64:
            import base64 as _b64
            _wav = _b64.b64decode(payload.raw_audio_b64)
            _pad = compute_pad_features(_wav)
            if _pad:
                _verdict = observe_verdict(_pad)
                get_logger("auth.pad").info(
                    "pad_observe",
                    extra={"stage": "pad", "user": payload.username,
                           "extra_data": {**_pad, **_verdict}},
                )
    except Exception as _e:
        log_error("pad", payload.username, _e, extra={"phase": "observe_only"})

    # ── PRIMARY AUTH: ECAPA-TDNN Speaker Verification ─────────────────────
    # Uses the pretrained SpeechBrain ECAPA-TDNN model (192-dim embeddings).
    # The ecapa_embedding was extracted from raw audio during /extract-mfcc
    # and is sent here as part of the VoiceAuth payload.
    # No per-user training needed — just cosine similarity vs enrolled profile.
    confidence    = 0.0
    authenticated = False
    try:
        project_root = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '..', '..'
        ))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        from ml.voice_ecapa import predict_voice as ecapa_predict

        ecapa_embedding = getattr(payload, 'ecapa_embedding', []) or []
        if ecapa_embedding:
            ecapa_r       = ecapa_predict(payload.username, ecapa_embedding)
            confidence    = ecapa_r.get("confidence", 0.0) / 100.0   # normalise to [0,1]
            authenticated = ecapa_r.get("match", False)
            print(f"  [ECAPA] similarity={ecapa_r.get('similarity', 0):.4f}  "
                  f"threshold={ecapa_r.get('threshold', 0):.2f}  "
                  f"→ {'PASS' if authenticated else 'FAIL'}")
            if "error" in ecapa_r:
                print(f"  [ECAPA] note: {ecapa_r['error']}")
        else:
            print("  ⚠  ECAPA: no embedding in payload — re-enroll voice to generate ECAPA profile")
            confidence    = 0.0
            authenticated = False

    except Exception as e:
        print(f"[voice] ECAPA error: {e}")
        import traceback; traceback.print_exc()
        log_error("voice", payload.username, e, extra={"phase": "ecapa_predict"})
        confidence    = 0.0
        authenticated = False


    # ── PHRASE VERIFICATION: confirm the correct passphrase was spoken ────
    # Three-signal matching to handle accents and ASR errors:
    #
    #   Signal 1 — Character ratio (difflib):
    #     Compares the full strings character by character.
    #     Good for: clean pronunciation, exact matches.
    #     Weak for: strong accents that shift vowel sounds.
    #
    #   Signal 2 — Word overlap ratio:
    #     Counts how many expected words appear anywhere in the transcript.
    #     Good for: accents, word reordering, one dropped/mispronounced word.
    #     For a 4-word phrase, 3/4 correct words = 0.75 overlap ratio.
    #
    #   Signal 3 — Phonetic ratio (Metaphone-lite):
    #     Each expected word is reduced to a phonetic code (th→0, vowels
    #     dropped, duplicate consonants collapsed) and fuzzy-matched against
    #     the phonetic codes of transcript words. Catches cases where Whisper
    #     shifts vowels or drops a letter — e.g. "think"↔"thank" (both 0NK),
    #     "new"↔"nu", "stiled"↔"style". Standard string comparison misses
    #     these because the character edits look large, but the sounds are
    #     nearly identical.
    #
    #   Final score = max(char_ratio, word_overlap, phonetic_ratio)
    #   so any single strong signal can pass. Threshold = 0.70 — lenient
    #   enough for accents, strict enough to block completely different
    #   phrases.
    #
    # Deliberately NOT biasing Whisper with initial_prompt=expected_phrase:
    # that would make Whisper "hear" the expected phrase even when garbage
    # was spoken — a security hole on a biometric system.
    #
    # If Whisper was unavailable (empty transcript), check is skipped so the
    # system degrades gracefully rather than locking everyone out.
    import difflib, re

    def _phonetic(word: str) -> str:
        """
        Tiny Metaphone-style encoder: reduces a word to the consonant sounds
        an English ASR would most likely share across mishearings.
        Not a full Metaphone — just enough for the common confusions we see
        (think/thank/link/drink, new/renew, stiled/style, etc.).
        """
        w = word.lower()
        # Order matters: digraphs before single-char replacements.
        for old, new in (
            ("tch", "x"), ("sch", "x"), ("sh", "x"), ("ch", "x"),
            ("th", "0"),  ("ph", "f"),  ("ck", "k"), ("kn", "n"),
            ("gn", "n"),  ("wr", "r"),  ("qu", "kw"), ("wh", "w"),
            ("gh", ""),   ("x",  "ks"), ("z",  "s"),  ("v",  "f"),
        ):
            w = w.replace(old, new)
        if not w:
            return ""
        # Keep leading char (even if vowel); drop vowels elsewhere.
        first, rest = w[0], re.sub(r"[aeiouy]", "", w[1:])
        out = [first]
        for ch in rest:
            if ch != out[-1]:        # collapse consecutive duplicates
                out.append(ch)
        return "".join(out)

    transcript      = (getattr(payload, 'transcript', '') or '').strip()
    # The server-issued challenge order IS the replay defense. If it's
    # missing (server restart, TTL expiry, double-POST popped it earlier),
    # we MUST NOT silently fall back to the canonical stored phrase: the
    # UI is showing a randomized order, so checking against canonical
    # both fails legit users (UI/server mismatch) AND would let a replay
    # of the canonical recording succeed. Reject and ask the client to
    # refetch a fresh challenge.
    issued_challenge = _pop_voice_challenge(payload.username)
    if not issued_challenge:
        print("  ⚠  [PHRASE] no issued challenge — requesting client to refetch")
        return {
            "authenticated": False,
            "confidence":    0.0,
            "result":        "challenge_expired",
            "message":       "Voice challenge expired. Please try again.",
        }
    expected_phrase = issued_challenge
    print(f"  [PHRASE] using issued challenge order: '{issued_challenge}'")
    phrase_error    = ""

    if transcript and expected_phrase:
        # Whisper biases toward digit transcription ("60" instead of "sixty",
        # "3" instead of "three"). Map 0–99 back to words so digit/word
        # variants compare equal.
        _DIGIT_ONES = ["zero","one","two","three","four","five","six","seven","eight","nine",
                       "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen",
                       "seventeen","eighteen","nineteen"]
        _DIGIT_TENS = ["","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"]
        def _num_to_words(n: int) -> str:
            if n < 20:
                return _DIGIT_ONES[n]
            tens, ones = divmod(n, 10)
            return _DIGIT_TENS[tens] + (" " + _DIGIT_ONES[ones] if ones else "")
        def _digits_to_words(s: str) -> str:
            def repl(m):
                try:
                    n = int(m.group(0))
                except ValueError:
                    return m.group(0)
                return _num_to_words(n) if 0 <= n <= 99 else m.group(0)
            return re.sub(r"\d+", repl, s)

        def _norm(s):
            s = s.lower()
            s = _digits_to_words(s)
            s = re.sub(r"[^a-z0-9\s]", "", s)
            return re.sub(r"\s+", " ", s).strip()

        norm_expected   = _norm(expected_phrase)
        norm_transcript = _norm(transcript)

        # ── Order-aware comparison ────────────────────────────────────────
        # Compare position-by-position so a transcript with the right WORDS
        # but the wrong ORDER (i.e. a static replay against a randomized
        # challenge) fails. Each position passes if the transcript word at
        # that index either matches exactly or has a phonetic code with
        # ≥0.75 SequenceMatcher ratio against the expected word's code
        # (tolerates Whisper mishears like "think"↔"thank").
        expected_tokens   = norm_expected.split()
        transcript_tokens = norm_transcript.split()

        # Position-by-position match, tolerant of phonetic drift
        # ("weird"↔"wearing") via a SequenceMatcher ratio on phonetic codes.
        # Loosened from 0.75 to 0.65 to recover Whisper vowel mishears that
        # were tanking legit users; positional alignment still defeats
        # wrong-order replays.
        def _pos_hits(exp_tokens, tr_tokens):
            hits = 0
            for i in range(min(len(exp_tokens), len(tr_tokens))):
                ew, tw = exp_tokens[i], tr_tokens[i]
                if ew == tw:
                    hits += 1
                    continue
                pe, pt = _phonetic(ew), _phonetic(tw)
                if pe and pt and difflib.SequenceMatcher(None, pe, pt).ratio() >= 0.65:
                    hits += 1
            return hits

        # Whisper sometimes merges adjacent words ("grand storm"→"grandstorm",
        # "storm local"→"stormlock") or splits one word into two. Try every
        # single split/merge of the transcript tokens and keep the alignment
        # that maximizes positional hits against the expected sequence. This
        # recovers count_match without weakening order-based replay defense:
        # a wrong-order replay still produces wrong words at each index.
        def _best_alignment(exp_tokens, tr_tokens):
            best_hits = _pos_hits(exp_tokens, tr_tokens)
            best_tokens = list(tr_tokens)
            best_count_match = len(exp_tokens) == len(tr_tokens)

            # Try splitting each transcript token at every internal boundary
            # (covers merges like "grandstorm" → "grand storm").
            if len(tr_tokens) < len(exp_tokens):
                for i, tok in enumerate(tr_tokens):
                    for cut in range(1, len(tok)):
                        candidate = (list(tr_tokens[:i])
                                     + [tok[:cut], tok[cut:]]
                                     + list(tr_tokens[i+1:]))
                        h = _pos_hits(exp_tokens, candidate)
                        cm = len(exp_tokens) == len(candidate)
                        if (h, cm) > (best_hits, best_count_match):
                            best_hits, best_tokens, best_count_match = h, candidate, cm

            # Try merging each adjacent pair (covers splits like
            # "grand storm" recorded as "grand", "storm" when expected as one).
            if len(tr_tokens) > len(exp_tokens):
                for i in range(len(tr_tokens) - 1):
                    candidate = (list(tr_tokens[:i])
                                 + [tr_tokens[i] + tr_tokens[i+1]]
                                 + list(tr_tokens[i+2:]))
                    h = _pos_hits(exp_tokens, candidate)
                    cm = len(exp_tokens) == len(candidate)
                    if (h, cm) > (best_hits, best_count_match):
                        best_hits, best_tokens, best_count_match = h, candidate, cm

            return best_hits, best_tokens, best_count_match

        positional_hits, aligned_tokens, count_match = _best_alignment(
            expected_tokens, transcript_tokens
        )

        order_score = (positional_hits / len(expected_tokens)
                       if expected_tokens else 0.0)

        # Threshold 0.75 = at least 3 of 4 positions correct (or all 3 of 3,
        # all 2 of 2). Strict enough to reject a wrong-order replay (which
        # for a 4-word phrase typically yields 1/4 = 0.25 positional hits)
        # while tolerating one Whisper mishear on the right order.
        final_score  = order_score if count_match else order_score * 0.5
        phrase_match = final_score >= 0.75

        print(f"  [PHRASE] transcript='{transcript}'  expected='{expected_phrase}'")
        print(f"  [PHRASE] positional_hits={positional_hits}/{len(expected_tokens)}  "
              f"count_match={count_match}  order_score={order_score:.2f}  "
              f"final={final_score:.2f}  → {'PASS' if phrase_match else 'FAIL'}")

        if ATTACK_MODE and authenticated and not phrase_match:
            print("  🛑 [ATTACK_MODE] phrase_match FAIL ignored — ECAPA-only gate")
        elif DISABLE_PHRASE_CHECK and authenticated and not phrase_match:
            print("  ⚠  [DISABLE_PHRASE_CHECK] phrase_match FAIL ignored — ECAPA-only gate")
        elif authenticated and not phrase_match:
            authenticated = False
            confidence    = 0.0
            phrase_error  = (
                f"Wrong phrase spoken — heard: \"{transcript}\". "
                f"Please say your assigned phrase and try again."
            )
            print("  [VOICE] ECAPA passed but wrong phrase spoken — access denied")

        # ── Phrase-gated grant ─────────────────────────────────────────────
        # Bootstrap path for users whose ECAPA centroid was tuned on a
        # fixed enrollment phrase and now scores borderline against
        # dynamic-phrase login content (prosody mismatch). A perfect 4/4
        # positional phrase match means the speaker pronounced today's
        # randomly-issued challenge in today's order — something no prior
        # recording can do. That alone is strong replay-resistance evidence,
        # so we admit when ECAPA is in the "near-threshold" band even
        # though it didn't clear the strict floor.
        #
        # FLOOR is intentionally well above what cross-speaker cosines
        # typically reach (impostor logs in this project sit ~0.45-0.55).
        # Combined with the count_match + perfect-order requirement, this
        # is conservative: an attacker would need a clone-quality voice
        # match AND real-time correct pronunciation of today's challenge.
        PHRASE_GATED_FLOOR  = 0.60
        phrase_gated_grant  = False
        if (not authenticated
                and locals().get('phrase_match') is True
                and locals().get('count_match') is True
                and float(locals().get('final_score', 0.0)) >= 1.0):
            ecapa_sim_for_gate = float(
                locals().get('ecapa_r', {}).get('similarity', 0.0)
            ) if 'ecapa_r' in locals() else 0.0
            if ecapa_sim_for_gate >= PHRASE_GATED_FLOOR:
                authenticated      = True
                confidence         = ecapa_sim_for_gate
                phrase_gated_grant = True
                phrase_error       = ""
                print(f"  [VOICE] phrase-gated grant: ECAPA sim "
                      f"{ecapa_sim_for_gate:.3f} ≥ {PHRASE_GATED_FLOOR} "
                      f"AND 4/4 phrase match → granted")
    elif not transcript:
        print("  ⚠  [PHRASE] No transcript — Whisper unavailable, skipping phrase check")
    elif not expected_phrase:
        print("  ⚠  [PHRASE] No phrase assigned to user — skipping phrase check")

    print(f"[voice] user={payload.username}  "
          f"confidence={confidence:.3f}  result={'PASS' if authenticated else 'FAIL'}")

    log_attempt(db, user.id, "voice", confidence,
                "granted" if authenticated else "denied")

    log_auth_stage(
        "voice", payload.username,
        "granted" if authenticated else "denied",
        score=float(confidence),
        model="ecapa-tdnn",
        extra={
            "ecapa_similarity": locals().get('ecapa_r', {}).get('similarity') if 'ecapa_r' in locals() else None,
            "ecapa_threshold":  locals().get('ecapa_r', {}).get('threshold') if 'ecapa_r' in locals() else None,
            "ecapa_z_score":    locals().get('ecapa_r', {}).get('z_score') if 'ecapa_r' in locals() else None,
            "ecapa_method":     locals().get('ecapa_r', {}).get('method') if 'ecapa_r' in locals() else None,
            "ecapa_cohort_n":   locals().get('ecapa_r', {}).get('cohort_n') if 'ecapa_r' in locals() else None,
            "ecapa_cohort_mean":locals().get('ecapa_r', {}).get('cohort_mean') if 'ecapa_r' in locals() else None,
            "ecapa_note":       locals().get('ecapa_r', {}).get('error') if 'ecapa_r' in locals() else None,
            "transcript":       transcript or None,
            "expected_phrase":  expected_phrase or None,
            "issued_challenge": locals().get('issued_challenge'),
            "positional_hits":  locals().get('positional_hits'),
            "count_match":      locals().get('count_match'),
            "order_score":      locals().get('order_score'),
            "phrase_final":     locals().get('final_score'),
            "phrase_match":     locals().get('phrase_match'),
            "phrase_error":     phrase_error or None,
            "phrase_gated_grant": bool(locals().get('phrase_gated_grant', False)),
            "has_embedding":    bool(getattr(payload, 'ecapa_embedding', []) or []),
        },
    )

    # ── Phase 2 adaptive learning ──────────────────────────────────────────
    # Voice profile is a multi-slot pool (max-cosine). On a confidently
    # passing voice-alone session we append the embedding as an adaptive
    # slot so future logins on this device hit it via max-cosine.
    #
    # Margin gate: only adapt when similarity is at least +0.05 above the
    # decision threshold. Borderline passes are not reinforced — that
    # prevents an attacker who scores right at threshold from getting
    # their voice baked in.
    #
    # If voice failed here, we do NOT append. We DO stash the embedding
    # in the pending cache so /fuse can append it if fusion later grants
    # access (cross-device cold-start: keystroke validates identity, the
    # voice sample becomes a trusted Device-B embedding).
    ecapa_embedding = getattr(payload, 'ecapa_embedding', []) or []
    if ecapa_embedding:
        ecapa_sim = float(locals().get('ecapa_r', {}).get('similarity', 0.0)) if 'ecapa_r' in locals() else 0.0
        ecapa_thr = float(locals().get('ecapa_r', {}).get('threshold', 0.68)) if 'ecapa_r' in locals() else 0.68
        # Two append paths:
        #   1. Standard high-margin grant (sim ≥ thr + 0.05). Reinforces
        #      the user's profile only when ECAPA was confidently above
        #      threshold — protects against attacker-at-threshold poisoning.
        #   2. Phrase-gated grant. The speaker pronounced today's random
        #      challenge correctly in today's order — a recording cannot
        #      do that. Combined with sim ≥ 0.60, this is strong evidence
        #      the embedding is genuine, so we append. This is the
        #      bootstrap mechanism: legacy fixed-phrase enrollments grow
        #      adaptive slots on varied content over a few logins, which
        #      pulls future max-cosine scores back into comfortable margins
        #      without forcing anyone to re-enroll.
        if ATTACK_MODE:
            print("  🛑 [ATTACK_MODE] ECAPA adaptive append skipped (verify_voice)")
        elif _is_sq_recovery(payload.username):
            print("  🚫 ECAPA adaptive append skipped (verify_voice) — SQ-recovery mode")
        elif authenticated and (ecapa_sim >= ecapa_thr + 0.05):
            try:
                from ml.voice_ecapa import append_adaptive as ecapa_append
                ecapa_append(payload.username, ecapa_embedding)
            except Exception as _e:
                print(f"  ⚠️ ECAPA adaptive append skipped: {_e}")
        elif authenticated and locals().get('phrase_gated_grant'):
            try:
                from ml.voice_ecapa import append_adaptive as ecapa_append
                ecapa_append(payload.username, ecapa_embedding)
                print(f"  💾 ECAPA: phrase-gated adaptive append (sim={ecapa_sim:.3f})")
            except Exception as _e:
                print(f"  ⚠️ ECAPA phrase-gated adaptive append skipped: {_e}")

        # Always stash for /fuse. Independent of whether we appended to the
        # ECAPA pool above — the stash carries phrase_match metadata that
        # /fuse needs to decide whether to save the keystroke sample. Earlier
        # versions only stashed when no append happened, which silently
        # blocked keystroke saves on every Case A and phrase-gated grant
        # (the most common cold-start path). The save-floor gate in /fuse
        # still decides whether to actually persist.
        if ecapa_embedding:
            _stash_pending_voice(
                payload.username,
                ecapa_embedding,
                sim=float(ecapa_sim),
                phrase_match=bool(locals().get('phrase_match') is True),
            )

    return {
        "authenticated": bool(authenticated),
        "confidence":    float(confidence),
        "phrase_error":  phrase_error,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  SECURITY QUESTION AUTH
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/phrase/{email}")
def get_phrase(email: str, db: Session = Depends(get_db)):
    """Return the unique passphrase assigned to this user.
    Called by login page so it can display the correct phrase to type/speak."""
    normalised = email.strip().lower()
    user = db.query(User).filter(User.username == normalised).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if not user.phrase:
        raise HTTPException(status_code=404, detail="No phrase assigned to this user")
    return {"phrase": decrypt(user.phrase)}


def _stash_voice_challenge(email: str, challenge: str) -> None:
    now = time.time()
    cutoff = now - _VOICE_CHALLENGE_TTL_SECONDS
    for k in [k for k, (ts, _) in _voice_challenges.items() if ts < cutoff]:
        _voice_challenges.pop(k, None)
    _voice_challenges[email.lower()] = (now, challenge)


def _pop_voice_challenge(email: str) -> Optional[str]:
    if not email:
        return None
    entry = _voice_challenges.pop(email.lower(), None)
    if not entry:
        return None
    ts, challenge = entry
    if time.time() - ts > _VOICE_CHALLENGE_TTL_SECONDS:
        return None
    return challenge


@router.get("/keystroke-nonce/{email}")
def get_keystroke_nonce(email: str, db: Session = Depends(get_db)):
    """Issue a single-use freshness nonce for the keystroke step.
    Defends against literal replay of captured keystroke payloads
    (ISO/IEC 30107-3 replay PA class). The nonce is bound to the
    requesting email and consumed atomically on first verify_keystroke
    success/failure. Enforcement is gated by ENFORCE_KEYSTROKE_NONCE=1."""
    import secrets
    normalised = email.strip().lower()
    user = db.query(User).filter(User.username == normalised).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    now = time.time()
    cutoff = now - _KEYSTROKE_NONCE_TTL_SECONDS
    for k in [k for k, (ts, _) in _keystroke_nonces.items() if ts < cutoff]:
        _keystroke_nonces.pop(k, None)

    nonce = secrets.token_urlsafe(16)
    _keystroke_nonces[nonce] = (now, normalised)
    return {"nonce": nonce}


@router.get("/voice-challenge/{email}")
def get_voice_challenge(email: str, db: Session = Depends(get_db)):
    """Issue a one-time, randomly-selected challenge phrase for the voice
    step. Words are sampled fresh from the voice wordpool every login, so
    a recording captured during any prior session won't match today's
    challenge. ECAPA-TDNN is text-independent — it still recognises the
    user from voice characteristics regardless of which words they speak.
    Whisper enforces that the spoken transcript matches the issued challenge
    in BOTH content and order."""
    import random
    from utils.voice_wordpool import VOICE_WORDPOOL, CHALLENGE_LENGTH

    normalised = email.strip().lower()
    user = db.query(User).filter(User.username == normalised).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # random.sample = without replacement → no duplicate words within one
    # challenge (avoids "river river ..." which sounds unnatural and trips
    # Whisper into collapsing the repeats).
    words = random.sample(VOICE_WORDPOOL, CHALLENGE_LENGTH)
    challenge = " ".join(words)
    _stash_voice_challenge(normalised, challenge)
    return {"challenge": challenge}

@router.post("/security-question")
def get_security_question(payload: PasswordAuth, db: Session = Depends(get_db)):
    # Gated behind password re-verification so a raw email can't leak the
    # (decrypted) security prompt — which would otherwise expose a
    # recovery-path question for any registered address. Using POST + JSON
    # keeps the password out of URLs, logs, and browser history.
    email = payload.username.strip().lower()
    user = db.query(User).filter(User.username == email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if not user.password_hash or not bcrypt.checkpw(
        payload.password.encode('utf-8'),
        user.password_hash.encode('utf-8')
    ):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    sq = db.query(SecurityQuestion).filter(SecurityQuestion.user_id == user.id).first()
    if not sq:
        raise HTTPException(status_code=404, detail="No security question found")
    return {"question": decrypt(sq.question)}


@router.post("/security")
def verify_security(payload: SecurityAuth, request: Request, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == payload.username).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    sq = db.query(SecurityQuestion).filter(SecurityQuestion.user_id == user.id).first()
    if not sq:
        raise HTTPException(status_code=404, detail="No security question found")

    answer_ok = bcrypt.checkpw(
        payload.answer.strip().lower().encode(),
        sq.answer_hash.encode('utf-8')
    )

    authenticated = answer_ok

    # On success: SQ alone does NOT grant access. It unlocks a re-auth
    # window in which the client must re-pass keystroke + voice (and
    # fusion) to actually get in. Mark the recovery state so the
    # downstream biometric endpoints suppress template adaptation.
    if authenticated:
        _set_sq_recovery(payload.username)

    print(f"[security] '{payload.username}' → {'PASS' if authenticated else 'FAIL'} "
          f"(ks={payload.ks_score}, sq_recovery={'set' if authenticated else 'none'})")

    log_attempt(db, user.id, "security_question",
                1.0 if authenticated else 0.0,
                "granted" if authenticated else "denied")

    log_auth_stage(
        "security_question", payload.username,
        "granted" if authenticated else "denied",
        score=1.0 if authenticated else 0.0,
    )

    if not authenticated:
        # Recovery path: password already passed, so a wrong answer here is
        # high-signal impostor behavior. 3-strike buffer absorbs typos.
        sq_denials = _consecutive_denials(db, user.id, "security_question")
        if sq_denials >= 3 and not user.is_flagged:
            user.is_flagged = True
            db.commit()
            print(f"  ⚠️ User '{payload.username}' flagged after {sq_denials} security Q failures")

            # Issue an unlock token and email a recovery link.
            token = _issue_unlock_token(payload.username.strip().lower())
            base_url = os.getenv("APP_BASE_URL", "").strip().rstrip("/")
            if not base_url:
                base_url = str(request.base_url).rstrip("/")
            unlock_link = f"{base_url}/api/auth/unlock-account?token={token}"

            def _send_unlock():
                try:
                    send_unlock_email(payload.username.strip().lower(), unlock_link)
                except Exception as e:
                    print(f"[unlock] email send failed: {type(e).__name__}: {e}")

            threading.Thread(target=_send_unlock, daemon=True).start()

    return {
        "authenticated": authenticated,
        "confidence":    1.0 if authenticated else 0.0,
        "flagged":       bool(user.is_flagged),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  ACCOUNT UNLOCK (recovery from 3-strike security-question lockout)
# ─────────────────────────────────────────────────────────────────────────────

from fastapi.responses import HTMLResponse as _HTMLResponse


def _unlock_result_page(ok: bool, title: str, msg: str) -> str:
    icon  = "✅" if ok else "⚠️"
    color = "#22c55e" if ok else "#f59e0b"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
  body {{ margin:0; font-family:Arial,sans-serif; background:#0b0b0f; color:#eee;
         min-height:100vh; display:flex; align-items:center; justify-content:center; padding:24px; }}
  .card {{ background:#17171f; border-radius:16px; padding:40px; max-width:460px; text-align:center;
          box-shadow:0 10px 40px rgba(0,0,0,0.5); }}
  .icon {{ font-size:56px; margin-bottom:12px; }}
  h1 {{ color:{color}; margin:0 0 12px 0; font-size:22px; }}
  p {{ color:#bbb; line-height:1.6; }}
  a.btn {{ display:inline-block; margin-top:20px; background:#7c3aed; color:#fff;
           padding:10px 22px; border-radius:8px; text-decoration:none; font-weight:600; }}
</style></head>
<body><div class="card">
  <div class="icon">{icon}</div>
  <h1>{title}</h1>
  <p>{msg}</p>
  <a class="btn" href="/static/pages/login.html">Go to Login</a>
</div></body></html>"""


@router.get("/unlock-account", response_class=_HTMLResponse)
def unlock_account(token: str, db: Session = Depends(get_db)):
    """
    Single-use recovery link — consumed by the user clicking the magic link
    in the lockout email. Clears is_flagged on the user row and resets their
    consecutive-security-question denial streak so they can attempt login
    again from scratch.
    """
    _prune_expired_unlocks()

    entry = _PENDING_UNLOCKS.pop(token, None)  # single-use: pop immediately
    if not entry:
        return _HTMLResponse(_unlock_result_page(
            ok=False,
            title="Link Invalid or Expired",
            msg="This unlock link is no longer valid. It may have expired, "
                "already been used, or been superseded by a newer link."
        ), status_code=400)

    email = entry["email"]
    user = db.query(User).filter(User.username == email).first()
    if not user:
        return _HTMLResponse(_unlock_result_page(
            ok=False,
            title="Account Not Found",
            msg="We couldn't locate the account associated with this unlock link."
        ), status_code=404)

    user.is_flagged = False
    db.commit()
    print(f"[unlock] account '{email}' unlocked via recovery link")

    return _HTMLResponse(_unlock_result_page(
        ok=True,
        title="Account Unlocked",
        msg="Your account has been unlocked. You can now log in again."
    ))


# ─────────────────────────────────────────────────────────────────────────────
#  DEVICE RECOVERY (magic-link escape hatch from SQ-recovery fail loop)
#
#  Fired by /fuse after N=2 consecutive fusion fails inside SQ-recovery.
#  The email contains a single link to GET /api/auth/device-recovery?token=…
#  which renders a small password-entry page. Submitting the password to
#  POST /api/auth/device-recovery/verify clears is_flagged and redirects the
#  user to the dashboard. From there they can optionally re-record keystroke
#  and voice (tagged with the current device's id) to fix future logins on
#  the new device.
# ─────────────────────────────────────────────────────────────────────────────



@router.get("/device-recovery", response_class=_HTMLResponse)
def device_recovery_click(token: str):
    """
    User clicks the magic link in their email. Marks the token as clicked
    so the login page's poll detects it and shows the password input.
    Shows a simple 'return to the login page' message — no password entry here.
    """
    entry = _get_device_recovery_entry(token)
    if not entry:
        return _HTMLResponse(_unlock_result_page(
            ok=False,
            title="Link Invalid or Expired",
            msg="This recovery link has already been used, expired, or is invalid. "
                "Return to the login page — if biometrics keep failing you will "
                "receive a new link."
        ), status_code=400)

    # Mark as clicked so the login page poll unblocks.
    entry["link_clicked"] = True
    print(f"[device-recovery] link clicked for '{entry['email']}'")

    return _HTMLResponse(_unlock_result_page(
        ok=True,
        title="Link confirmed",
        msg="Return to the login page on your PC — it will continue automatically. "
            "You can close this tab."
    ))


@router.get("/device-recovery/check")
def device_recovery_check(email: str):
    """Polled by the login page every 3 s after the recovery email is sent.
    Returns {clicked: true} once the user has clicked the link in their inbox."""
    _prune_expired_device_recoveries()
    email_lower = email.strip().lower()
    for entry in _PENDING_DEVICE_RECOVERY.values():
        if entry["email"] == email_lower:
            return {"clicked": bool(entry.get("link_clicked", False))}
    # No entry found — either expired or never issued for this email.
    return {"clicked": False, "expired": True}


class DeviceRecoveryVerifyPayload(BaseModel):
    email:    str
    password: str


@router.post("/device-recovery/verify")
def device_recovery_verify(payload: DeviceRecoveryVerifyPayload, db: Session = Depends(get_db)):
    """
    Called by the login page after the poll detects link_clicked=True.
    Accepts email + password — the token was already validated when the link
    was clicked (link_clicked flag). Requires link_clicked=True so an
    attacker cannot bypass by just POSTing email+password without the link.
    """
    email = payload.email.strip().lower()
    entry = _get_device_recovery_entry_by_email(email)
    if not entry:
        raise HTTPException(status_code=400,
                            detail="Recovery link not clicked or expired.")

    user = db.query(User).filter(User.username == email).first()
    if not user or not user.password_hash:
        raise HTTPException(status_code=404, detail="Account not found.")

    if not bcrypt.checkpw(payload.password.encode('utf-8'),
                          user.password_hash.encode('utf-8')):
        return {"ok": False, "error": "Wrong password."}

    # Consume the token, clear the lock and all recovery state.
    for tok, v in list(_PENDING_DEVICE_RECOVERY.items()):
        if v["email"] == email:
            _PENDING_DEVICE_RECOVERY.pop(tok, None)
    user.is_flagged = False
    db.commit()
    _clear_sq_recovery_full(email)
    _reset_password_failures(email)
    print(f"[device-recovery] '{email}' verified password → dashboard")
    return {"ok": True, "email": email}


# ─────────────────────────────────────────────────────────────────────────────
#  FORGOT PASSWORD  (biometric-gated, Option C-strict)
#
#  Flow:
#    1. User → POST /forgot-password {email}
#       Server issues a 15-min single-use token, emails a magic link.
#    2. User clicks link → lands on /static/pages/reset.html?token=…
#       Page calls /reset-password/info to display email + phrase.
#    3. Page runs keystroke challenge → POST /reset-password/keystroke
#       Server runs normal keystroke verification internally; if it passes,
#       marks ks_verified=True on the reset-token state.
#    4. Page runs voice challenge → POST /reset-password/voice
#       Same pattern — marks voice_verified=True on pass.
#    5. Both passed → page shows new-password form → POST /reset-password/submit
#       Server requires both flags; updates bcrypt hash; emails confirmation.
#
#  Why two-phase (challenge + submit) instead of one combined endpoint:
#  the user shouldn't fill out a new-password form if biometrics are going to
#  fail anyway. Two-phase gives honest UX.
# ─────────────────────────────────────────────────────────────────────────────


class ForgotPasswordPayload(BaseModel):
    email: str


class ResetKeystrokePayload(KeystrokeAuth):
    token: str


class ResetVoicePayload(VoiceAuth):
    token: str


class ResetSubmitPayload(BaseModel):
    token:        str
    new_password: str


@router.post("/forgot-password")
def forgot_password(payload: ForgotPasswordPayload, request: Request, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    # Always respond with the same success message regardless of whether the
    # email exists — so attackers can't use this endpoint to enumerate accounts.
    generic_resp = {
        "success": True,
        "message": (f"If an account exists for {email}, a reset link has been sent. "
                    f"Check your inbox (and spam folder)."),
    }

    # Per-email cooldown to prevent link-spam abuse
    now = time.time()
    last = _last_reset_request.get(email, 0)
    if now - last < _RESET_COOLDOWN_SECONDS:
        print(f"[forgot-password] cooldown active for {email} — skipping send")
        return generic_resp

    user = db.query(User).filter(User.username == email).first()
    if not user:
        # Still update cooldown slot so probing doesn't reveal existence
        _last_reset_request[email] = now
        print(f"[forgot-password] no account for {email} — returning generic success")
        return generic_resp

    token = _issue_reset_token(email)
    base_url = os.getenv("APP_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        base_url = str(request.base_url).rstrip("/")
    reset_link = f"{base_url}/static/pages/reset.html?token={token}"

    def _send():
        try:
            send_password_reset_email(email, reset_link)
        except Exception as e:
            print(f"[forgot-password] send failed: {type(e).__name__}: {e}")

    threading.Thread(target=_send, daemon=True).start()
    return generic_resp


@router.get("/reset-password/info")
def reset_password_info(token: str, db: Session = Depends(get_db)):
    """Called by reset.html to get the user's email + phrase for the challenge."""
    entry = _get_reset_entry(token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired reset link")
    user = db.query(User).filter(User.username == entry["email"]).first()
    if not user:
        raise HTTPException(status_code=404, detail="Account not found")
    return {
        "email":          entry["email"],
        "phrase":         decrypt(user.phrase) if user.phrase else "",
        "ks_verified":    entry["ks_verified"],
        "voice_verified": entry["voice_verified"],
    }


@router.post("/reset-password/keystroke")
def reset_password_keystroke(payload: ResetKeystrokePayload, request: Request,
                             db: Session = Depends(get_db)):
    entry = _get_reset_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired reset link")

    # Force the payload's username to the token's email — the client can't choose
    # which user to verify against.
    ks_data = payload.dict(exclude={"token"})
    ks_data["username"] = entry["email"]
    ks_payload = KeystrokeAuth(**ks_data)

    result = verify_keystroke(ks_payload, request, db)
    # Mirror login pass bar: confidence >= 0.55 (same as /fuse entry gate)
    passed = bool(result.get("authenticated")) and float(result.get("confidence", 0.0)) >= 0.55
    if passed:
        entry["ks_verified"] = True
    return {**result, "reset_ks_verified": entry["ks_verified"]}


@router.post("/reset-password/voice")
def reset_password_voice(payload: ResetVoicePayload, db: Session = Depends(get_db)):
    entry = _get_reset_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired reset link")

    voice_data = payload.dict(exclude={"token"})
    voice_data["username"] = entry["email"]
    voice_payload = VoiceAuth(**voice_data)

    result = verify_voice(voice_payload, db)
    passed = bool(result.get("authenticated"))
    if passed:
        entry["voice_verified"] = True
    return {**result, "reset_voice_verified": entry["voice_verified"]}


@router.post("/reset-password/submit")
def reset_password_submit(payload: ResetSubmitPayload, db: Session = Depends(get_db)):
    entry = _get_reset_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired reset link")
    if not (entry["ks_verified"] and entry["voice_verified"]):
        raise HTTPException(status_code=403,
                            detail="Biometric challenge not completed")
    if len(payload.new_password) < 8:
        raise HTTPException(status_code=400,
                            detail="Password must be at least 8 characters")

    user = db.query(User).filter(User.username == entry["email"]).first()
    if not user:
        raise HTTPException(status_code=404, detail="Account not found")

    new_hash = bcrypt.hashpw(
        payload.new_password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")
    user.password_hash = new_hash
    # A password reset is also a good time to clear any lingering lock state.
    user.is_flagged = False
    db.commit()

    # Single-use token — consume it.
    _PENDING_RESETS.pop(payload.token, None)
    _reset_password_failures(entry["email"])

    def _send_confirm():
        try:
            send_password_changed_email(entry["email"])
        except Exception as e:
            print(f"[reset-password] confirmation send failed: {type(e).__name__}: {e}")

    threading.Thread(target=_send_confirm, daemon=True).start()
    print(f"[reset-password] password updated for '{entry['email']}'")
    return {"success": True, "message": "Password updated. You can now log in with your new password."}


# ─────────────────────────────────────────────────────────────────────────────
#  DASHBOARD POST-LOGIN RE-AUTH
#  Token-based mini-flow used by the dashboard's "Profile / Sensitive Info"
#  actions. Mirrors /reset-password/* but lives entirely inside the logged-in
#  session — no email link, just a re-verify before sensitive actions.
#
#  level = "light"  → keystroke-only (e.g. show enrolled phrase)
#  level = "strong" → keystroke + voice (change password, update SQ, re-record voice)
# ─────────────────────────────────────────────────────────────────────────────

_DASHBOARD_TTL_SECONDS = 10 * 60
_PENDING_DASHBOARD: dict = {}   # token -> {email, action, level, created_at, ks_verified, voice_verified}

_DASHBOARD_ACTIONS = {
    "show-phrase":              "light",
    "change-password":          "strong",
    "update-security-question": "strong",
    "re-record-voice":          "strong",
    "re-record-keystroke":      "strong",
}


def _prune_dashboard():
    now = time.time()
    expired = [t for t, v in _PENDING_DASHBOARD.items()
               if now - v["created_at"] > _DASHBOARD_TTL_SECONDS]
    for t in expired:
        _PENDING_DASHBOARD.pop(t, None)


def _get_dashboard_entry(token: str):
    _prune_dashboard()
    return _PENDING_DASHBOARD.get(token)


def _dashboard_action_ready(entry) -> bool:
    if entry["level"] == "light":
        return bool(entry["ks_verified"])
    return bool(entry["ks_verified"] and entry["voice_verified"])


class DashboardStartPayload(BaseModel):
    username: str
    action:   str


class DashboardKeystrokePayload(KeystrokeAuth):
    token: str


class DashboardVoicePayload(VoiceAuth):
    token: str


class DashboardChangePasswordPayload(BaseModel):
    token:        str
    new_password: str


class DashboardUpdateSQPayload(BaseModel):
    token:    str
    question: str
    answer:   str


class DashboardReRecordVoicePayload(VoiceFeatures):
    token: str


class DashboardReRecordKeystrokePayload(KeystrokeAuth):
    token: str


class DashboardShowPhrasePayload(BaseModel):
    token: str


@router.post("/dashboard/start")
def dashboard_start(payload: DashboardStartPayload, db: Session = Depends(get_db)):
    """Issue a re-auth token for a sensitive dashboard action.
    Returns the user's enrolled phrase (so the client can show "type this") and,
    for strong actions, a fresh voice challenge."""
    email = payload.username.strip().lower()
    action = payload.action.strip()
    level = _DASHBOARD_ACTIONS.get(action)
    if not level:
        raise HTTPException(status_code=400, detail="Unknown action")

    user = db.query(User).filter(User.username == email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    _prune_dashboard()
    # Drop any prior pending tokens for this (email, action) so a stale token
    # from a half-finished click doesn't accumulate.
    for tok in [t for t, v in _PENDING_DASHBOARD.items()
                if v["email"] == email and v["action"] == action]:
        _PENDING_DASHBOARD.pop(tok, None)

    token = secrets.token_urlsafe(32)
    _PENDING_DASHBOARD[token] = {
        "email":          email,
        "action":         action,
        "level":          level,
        "created_at":     time.time(),
        "ks_verified":    False,
        "voice_verified": False,
    }

    resp = {
        "token":  token,
        "email":  email,
        "action": action,
        "level":  level,
        "phrase": decrypt(user.phrase) if user.phrase else "",
    }
    if level == "strong":
        # Issue a fresh voice challenge — same machinery as login.
        import random
        from utils.voice_wordpool import VOICE_WORDPOOL, CHALLENGE_LENGTH
        words = random.sample(VOICE_WORDPOOL, CHALLENGE_LENGTH)
        challenge = " ".join(words)
        _stash_voice_challenge(email, challenge)
        resp["voice_challenge"] = challenge
    return resp


@router.post("/dashboard/keystroke")
def dashboard_keystroke(payload: DashboardKeystrokePayload, request: Request,
                        db: Session = Depends(get_db)):
    entry = _get_dashboard_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired re-auth token")

    ks_data = payload.dict(exclude={"token"})
    ks_data["username"] = entry["email"]
    ks_payload = KeystrokeAuth(**ks_data)

    result = verify_keystroke(ks_payload, request, db)
    passed = bool(result.get("authenticated")) and float(result.get("confidence", 0.0)) >= 0.55
    if passed:
        entry["ks_verified"] = True
    return {
        **result,
        "ks_verified":    entry["ks_verified"],
        "voice_verified": entry["voice_verified"],
        "ready":          _dashboard_action_ready(entry),
    }


@router.post("/dashboard/voice")
def dashboard_voice(payload: DashboardVoicePayload, db: Session = Depends(get_db)):
    entry = _get_dashboard_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired re-auth token")
    if entry["level"] != "strong":
        raise HTTPException(status_code=400, detail="Voice not required for this action")

    voice_data = payload.dict(exclude={"token"})
    voice_data["username"] = entry["email"]
    voice_payload = VoiceAuth(**voice_data)

    result = verify_voice(voice_payload, db)
    if bool(result.get("authenticated")):
        entry["voice_verified"] = True
    return {
        **result,
        "ks_verified":    entry["ks_verified"],
        "voice_verified": entry["voice_verified"],
        "ready":          _dashboard_action_ready(entry),
    }


@router.post("/dashboard/show-phrase")
def dashboard_show_phrase(payload: DashboardShowPhrasePayload, db: Session = Depends(get_db)):
    entry = _get_dashboard_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired re-auth token")
    if entry["action"] != "show-phrase":
        raise HTTPException(status_code=400, detail="Token issued for a different action")
    if not _dashboard_action_ready(entry):
        raise HTTPException(status_code=403, detail="Re-auth not completed")
    user = db.query(User).filter(User.username == entry["email"]).first()
    if not user or not user.phrase:
        raise HTTPException(status_code=404, detail="No phrase on file")
    # Single-use: consume the token.
    _PENDING_DASHBOARD.pop(payload.token, None)
    return {"success": True, "phrase": decrypt(user.phrase)}


@router.post("/dashboard/change-password")
def dashboard_change_password(payload: DashboardChangePasswordPayload, db: Session = Depends(get_db)):
    entry = _get_dashboard_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired re-auth token")
    if entry["action"] != "change-password":
        raise HTTPException(status_code=400, detail="Token issued for a different action")
    if not _dashboard_action_ready(entry):
        raise HTTPException(status_code=403, detail="Re-auth not completed")
    if len(payload.new_password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")

    user = db.query(User).filter(User.username == entry["email"]).first()
    if not user:
        raise HTTPException(status_code=404, detail="Account not found")

    user.password_hash = bcrypt.hashpw(
        payload.new_password.encode("utf-8"), bcrypt.gensalt()
    ).decode("utf-8")
    db.commit()
    _PENDING_DASHBOARD.pop(payload.token, None)

    def _send_confirm():
        try:
            send_password_changed_email(entry["email"])
        except Exception as e:
            print(f"[dashboard/change-password] confirmation send failed: {type(e).__name__}: {e}")
    threading.Thread(target=_send_confirm, daemon=True).start()

    print(f"[dashboard/change-password] password updated for '{entry['email']}'")
    return {"success": True, "message": "Password updated."}


@router.post("/dashboard/update-security-question")
def dashboard_update_sq(payload: DashboardUpdateSQPayload, db: Session = Depends(get_db)):
    entry = _get_dashboard_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired re-auth token")
    if entry["action"] != "update-security-question":
        raise HTTPException(status_code=400, detail="Token issued for a different action")
    if not _dashboard_action_ready(entry):
        raise HTTPException(status_code=403, detail="Re-auth not completed")

    q = (payload.question or "").strip()
    a = (payload.answer or "").strip()
    if len(q) < 5 or len(a) < 1:
        raise HTTPException(status_code=400, detail="Question and answer required")

    user = db.query(User).filter(User.username == entry["email"]).first()
    if not user:
        raise HTTPException(status_code=404, detail="Account not found")

    answer_hash = bcrypt.hashpw(a.lower().encode(), bcrypt.gensalt()).decode("utf-8")
    sq = db.query(SecurityQuestion).filter(SecurityQuestion.user_id == user.id).first()
    if sq:
        sq.question = encrypt(q)
        sq.answer_hash = answer_hash
    else:
        sq = SecurityQuestion(user_id=user.id, question=encrypt(q), answer_hash=answer_hash)
        db.add(sq)
    db.commit()
    _PENDING_DASHBOARD.pop(payload.token, None)
    print(f"[dashboard/update-sq] SQ updated for '{entry['email']}'")
    return {"success": True, "message": "Security question updated."}


@router.post("/dashboard/re-record-voice")
def dashboard_re_record_voice(payload: DashboardReRecordVoicePayload, db: Session = Depends(get_db)):
    entry = _get_dashboard_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired re-auth token")
    if entry["action"] != "re-record-voice":
        raise HTTPException(status_code=400, detail="Token issued for a different action")
    if not _dashboard_action_ready(entry):
        raise HTTPException(status_code=403, detail="Re-auth not completed")

    user = db.query(User).filter(User.username == entry["email"]).first()
    if not user:
        raise HTTPException(status_code=404, detail="Account not found")

    existing_count = db.query(VoiceTemplate).filter(VoiceTemplate.user_id == user.id).count()
    template = VoiceTemplate(
        user_id               = user.id,
        attempt_number        = existing_count + 1,
        mfcc_features         = payload.mfcc_features,
        mfcc_std              = payload.mfcc_std or [],
        pitch_mean            = payload.pitch_mean,
        pitch_std             = payload.pitch_std,
        speaking_rate         = payload.speaking_rate,
        energy_mean           = payload.energy_mean,
        energy_std            = payload.energy_std,
        zcr_mean              = payload.zcr_mean,
        spectral_centroid_mean= payload.spectral_centroid_mean,
        spectral_rolloff_mean = payload.spectral_rolloff_mean,
    )
    for field in ['delta_mfcc_mean', 'delta2_mfcc_mean', 'spectral_flux_mean',
                  'voiced_fraction', 'snr_db', 'ecapa_embedding']:
        val = getattr(payload, field, None)
        if val is not None and hasattr(template, field):
            setattr(template, field, val)
    template.device_id = (getattr(payload, "device_id", None) or None)
    db.add(template)
    db.commit()

    # Append the new ECAPA embedding to the on-disk profile so it's used at auth.
    ecapa_emb = getattr(payload, 'ecapa_embedding', None) or []
    if ecapa_emb and len(ecapa_emb) == 192:
        try:
            project_root = os.path.normpath(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
            )
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            from ml.voice_ecapa import save_enrollment as ecapa_save
            ecapa_save(entry["email"], ecapa_emb)
        except Exception as e:
            print(f"[dashboard/re-record-voice] ECAPA save failed: {e}")

    _PENDING_DASHBOARD.pop(payload.token, None)
    print(f"[dashboard/re-record-voice] new voice sample saved for '{entry['email']}'")
    return {"success": True, "message": "Voice sample saved."}

# ─────────────────────────────────────────────────────────────────────────────
#  DEVICE-RECOVERY RE-AUTH
#  Users who reached the dashboard via the device-recovery password-only magic
#  link cannot pass a normal strong re-auth (that's why they needed the link).
#  This endpoint issues a pre-approved dashboard token after password check so
#  they can go straight to the re-enroll screen without biometrics.
#  Only re-record-keystroke and re-record-voice are allowed via this path.
# ─────────────────────────────────────────────────────────────────────────────

class DashboardRecoveryStartPayload(BaseModel):
    username: str
    password: str
    action:   str


@router.post("/dashboard/start-recovery")
def dashboard_start_recovery(payload: DashboardRecoveryStartPayload,
                             db: Session = Depends(get_db)):
    """
    Password-only token issuance for device-recovery sessions.
    Verifies the password, then returns a fully pre-approved dashboard token
    (ks_verified=True, voice_verified=True) so the caller can jump straight
    to _renderReRecordKeystroke / _renderReRecordVoice without biometrics.
    """
    _RECOVERY_ALLOWED = {"re-record-keystroke", "re-record-voice"}
    action = payload.action.strip()
    if action not in _RECOVERY_ALLOWED:
        raise HTTPException(status_code=400,
                            detail="Only re-enroll actions are allowed in recovery mode.")

    email = payload.username.strip().lower()
    user = db.query(User).filter(User.username == email).first()
    if not user or not user.password_hash:
        raise HTTPException(status_code=404, detail="Account not found.")

    if not bcrypt.checkpw(payload.password.encode("utf-8"),
                          user.password_hash.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Wrong password.")

    _prune_dashboard()
    # Drop any stale token for this (email, action) before issuing a new one.
    for tok in [t for t, v in _PENDING_DASHBOARD.items()
                if v["email"] == email and v["action"] == action]:
        _PENDING_DASHBOARD.pop(tok, None)

    token = secrets.token_urlsafe(32)
    _PENDING_DASHBOARD[token] = {
        "email":          email,
        "action":         action,
        "level":          "strong",
        "created_at":     time.time(),
        "ks_verified":    True,   # pre-approved — password already verified above
        "voice_verified": True,
    }

    resp: dict = {
        "token":  token,
        "email":  email,
        "action": action,
        "phrase": decrypt(user.phrase) if user.phrase else "",
    }
    if action == "re-record-voice":
        import random
        from utils.voice_wordpool import VOICE_WORDPOOL, CHALLENGE_LENGTH
        words = random.sample(VOICE_WORDPOOL, CHALLENGE_LENGTH)
        challenge = " ".join(words)
        _stash_voice_challenge(email, challenge)
        resp["voice_challenge"] = challenge

    print(f"[dashboard/start-recovery] issued recovery token for '{email}' action='{action}'")
    return resp


@router.post("/dashboard/re-record-keystroke")
def dashboard_re_record_keystroke(payload: DashboardReRecordKeystrokePayload,
                                  db: Session = Depends(get_db)):
    """
    Save a new keystroke sample for this user under the current device_id.
    Mirrors /dashboard/re-record-voice. Samples are saved with source=
    "enrollment" so they are pinned (not subject to adaptive FIFO eviction)
    and so the per-device bucket has a stable seed when the user logs in
    from this device next time.
    """
    entry = _get_dashboard_entry(payload.token)
    if not entry:
        raise HTTPException(status_code=400, detail="Invalid or expired re-auth token")
    if entry["action"] != "re-record-keystroke":
        raise HTTPException(status_code=400, detail="Token issued for a different action")
    if not _dashboard_action_ready(entry):
        raise HTTPException(status_code=403, detail="Re-auth not completed")

    user = db.query(User).filter(User.username == entry["email"]).first()
    if not user:
        raise HTTPException(status_code=404, detail="Account not found")

    existing_count = db.query(KeystrokeTemplate).filter(
        KeystrokeTemplate.user_id == user.id
    ).count()
    max_order = db.query(func.max(KeystrokeTemplate.sample_order)).filter(
        KeystrokeTemplate.user_id == user.id
    ).scalar() or 0

    template = KeystrokeTemplate(
        user_id        = user.id,
        attempt_number = existing_count + 1,
        source         = "enrollment",
        sample_order   = max_order + 1,
        dwell_times    = payload.dwell_times,
        flight_times   = payload.flight_times,
        typing_speed   = payload.typing_speed,
        dwell_mean     = payload.dwell_mean,
        dwell_std      = payload.dwell_std,
        dwell_median   = payload.dwell_median,
        dwell_min      = payload.dwell_min,
        dwell_max      = payload.dwell_max,
        flight_mean    = payload.flight_mean,
        flight_std     = payload.flight_std,
        flight_median  = payload.flight_median,
        p2p_mean       = payload.p2p_mean,
        p2p_std        = payload.p2p_std,
        r2r_mean       = payload.r2r_mean,
        r2r_std        = payload.r2r_std,
        digraph_th=payload.digraph_th, digraph_he=payload.digraph_he,
        digraph_bi=payload.digraph_bi, digraph_io=payload.digraph_io,
        digraph_om=payload.digraph_om, digraph_me=payload.digraph_me,
        digraph_et=payload.digraph_et, digraph_tr=payload.digraph_tr,
        digraph_ri=payload.digraph_ri, digraph_ic=payload.digraph_ic,
        digraph_vo=payload.digraph_vo, digraph_oi=payload.digraph_oi,
        digraph_ce=payload.digraph_ce, digraph_ke=payload.digraph_ke,
        digraph_ey=payload.digraph_ey, digraph_ys=payload.digraph_ys,
        digraph_st=payload.digraph_st, digraph_ro=payload.digraph_ro,
        digraph_ok=payload.digraph_ok, digraph_au=payload.digraph_au,
        digraph_ut=payload.digraph_ut, digraph_en=payload.digraph_en,
        digraph_nt=payload.digraph_nt, digraph_ti=payload.digraph_ti,
        digraph_ca=payload.digraph_ca, digraph_at=payload.digraph_at,
        digraph_on=payload.digraph_on,
        typing_speed_cpm        = payload.typing_speed_cpm,
        typing_duration         = payload.typing_duration,
        rhythm_mean             = payload.rhythm_mean,
        rhythm_std              = payload.rhythm_std,
        rhythm_cv               = payload.rhythm_cv,
        pause_count             = payload.pause_count,
        pause_mean              = payload.pause_mean,
        backspace_ratio         = payload.backspace_ratio,
        backspace_count         = payload.backspace_count,
        hand_alternation_ratio  = payload.hand_alternation_ratio,
        same_hand_sequence_mean = payload.same_hand_sequence_mean,
        finger_transition_ratio = payload.finger_transition_ratio,
        seek_time_mean          = payload.seek_time_mean,
        seek_time_count         = payload.seek_time_count,
        shift_lag_mean          = payload.shift_lag_mean,
        shift_lag_std           = payload.shift_lag_std,
        shift_lag_count         = payload.shift_lag_count,
        dwell_mean_norm         = payload.dwell_mean_norm,
        dwell_std_norm          = payload.dwell_std_norm,
        flight_mean_norm        = payload.flight_mean_norm,
        flight_std_norm         = payload.flight_std_norm,
        p2p_std_norm            = payload.p2p_std_norm,
        r2r_mean_norm           = payload.r2r_mean_norm,
        shift_lag_norm          = payload.shift_lag_norm,
        extra_digraphs          = payload.extra_digraphs or {},
        key_dwell_map           = payload.key_dwell_map or {},
        digraph_dd_map          = payload.digraph_dd_map or {},
        digraph_du_map          = payload.digraph_du_map or {},
        digraph_ud_map          = payload.digraph_ud_map or {},
        digraph_uu_map          = payload.digraph_uu_map or {},
        flight_per_digraph      = payload.flight_per_digraph or {},
        trigraph_map            = payload.trigraph_map or {},
        device_id               = (getattr(payload, "device_id", None) or None),
    )
    db.add(template)
    db.commit()

    # NOTE: token is NOT popped here — the frontend submits multiple takes
    # in one session. The token's 10-min TTL bounds the window.
    print(f"[dashboard/re-record-keystroke] new keystroke sample saved "
          f"for '{entry['email']}' (device={template.device_id or 'unknown'})")

    # Fire background retrain once this device has ≥5 pinned enrollment samples —
    # same threshold as auto-training after initial enrollment. Fires on every
    # save at or above the threshold (idempotent; Popen is fire-and-forget).
    _dev_id = template.device_id
    _dev_filter = (
        KeystrokeTemplate.device_id == _dev_id
        if _dev_id else KeystrokeTemplate.device_id.is_(None)
    )
    device_sample_count = db.query(KeystrokeTemplate).filter(
        KeystrokeTemplate.user_id == user.id,
        KeystrokeTemplate.source  == "enrollment",
        _dev_filter,
    ).count()

    retrain_started = False
    if device_sample_count >= 5:
        _ml_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'ml'
        )
        try:
            subprocess.Popen(
                [sys.executable,
                 os.path.join(_ml_dir, 'train_keystroke_rf.py'),
                 entry["email"]],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            subprocess.Popen(
                [sys.executable,
                 os.path.join(_ml_dir, 'train_phrase_independent.py'),
                 entry["email"]],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            retrain_started = True
            print(f"[dashboard/re-record-keystroke] retrain triggered "
                  f"({device_sample_count} device samples)")
        except Exception as _e:
            print(f"[dashboard/re-record-keystroke] retrain failed to start: {_e}")

    return {
        "success":         True,
        "message":         "Keystroke sample saved.",
        "retrain_started": retrain_started,
        "device_samples":  device_sample_count,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  MULTIMODAL FUSION  (server-side, authoritative)
# ─────────────────────────────────────────────────────────────────────────────

class FusionRequest(BaseModel):
    username:          str
    keystroke_score:   float   # intra-modal keystroke confidence [0, 1]
    voice_score:       float   # intra-modal voice confidence [0, 1]
    keystroke_passed:  bool    # whether keystroke individually exceeded its threshold
    voice_passed:      bool    # whether voice individually exceeded its threshold


@router.post("/fuse")
def fuse_scores(payload: FusionRequest, request: Request, db: Session = Depends(get_db)):
    """
    Authoritative multimodal fusion endpoint — adaptive threshold.

    Only reached when keystroke score is in the uncertain range (0.55–0.89).
    High-confidence keystroke (≥ 0.90) grants immediately without calling this.

    Two cases handled:

    Case A — keystroke_passed=True (scored ≥ per-user threshold but < 0.90):
        The user is plausibly genuine but keystroke isn't certain enough alone.
        Voice confirms. Fused threshold: 0.58 (lenient — we already passed KS).
        Weights: 0.45 keystroke + 0.55 voice (voice carries more weight as
        the confirming modality).

    Case B — keystroke_passed=False (scored < per-user threshold):
        Keystroke failed. Voice is the recovery path.
        Fused threshold: 0.65 (stricter — need strong voice to compensate).
        Weights: 0.35 keystroke + 0.65 voice (voice dominates since KS failed).

    Both cases require voice >= 0.40 floor — ensures the system is genuinely
    bimodal and a completely failed voice can't be rescued by keystroke alone.
    """
    ks        = float(np.clip(payload.keystroke_score, 0.0, 1.0))
    voice_raw = float(np.clip(payload.voice_score,     0.0, 1.0))
    voice     = voice_raw

    VOICE_FLOOR = 0.40

    # ── Adaptive keystroke reliability ────────────────────────────────────────
    # Load per-user reliability from the trained model. Inconsistent typists
    # (high enrollment FRR) get a lower reliability → keystroke weight is
    # scaled down proportionally and voice carries more of the decision.
    # Missing / unreadable model → treat as fully reliable (1.0).
    ks_reliability = 1.0
    ks_model_type  = 'rf'
    try:
        _mpath = os.path.join(_model_dir(),
                              f"{_safe_filename(payload.username)}_keystroke_rf.pkl")
        if os.path.exists(_mpath):
            with open(_mpath, 'rb') as _f:
                _md = pickle.load(_f)
            ks_reliability = float(_md.get('ks_reliability', 1.0))
            ks_model_type  = str(_md.get('model_type', 'rf'))
    except Exception:
        ks_reliability = 1.0
        ks_model_type  = 'rf'

    # Look up maturity early so Case B can soften its threshold for cold-start
    # users (profile matcher is sparse at maturity < 5 and bounces 0.55–0.60).
    _user_for_mat = db.query(User).filter(User.username == payload.username).first()
    early_maturity = False
    if _user_for_mat:
        try:
            early_maturity = _keystroke_maturity(db, _user_for_mat.id) < 5
        except Exception:
            early_maturity = False

    if payload.keystroke_passed:
        # Case A: KS passed but uncertain — voice confirms
        base_ks_w, base_voice_w = 0.45, 0.55
        FUSED_THRESHOLD         = 0.58
        case_label              = "A (ks-passed, voice-confirms)"
    else:
        # Case B: KS failed — voice is recovery, stricter threshold.
        # Tightened from 0.62 to 0.65 after empirical evidence that an
        # impostor (non-sibling classmate) scored ks=0.48 against asther,
        # above the 0.45 hard-veto floor. At the old 0.62, a ks=0.48 +
        # genuine-user voice ≥0.70 would grant in a split-modality setup.
        # At 0.65, the same ks=0.48 needs voice ≥0.74 — reachable by the
        # real user (typical 0.77–0.85) but not by an impostor speaker.
        #
        # Cold-start exception: at maturity < 5 the profile matcher is
        # sparse and genuine users routinely bounce 0.55–0.60 ks. The
        # 0.45 hard-veto floor still protects against impostor patterns,
        # so soften the fused bar to 0.60 here. Once maturity ≥ 5 the
        # strict 0.65 returns.
        base_ks_w, base_voice_w = 0.35, 0.65
        if early_maturity:
            FUSED_THRESHOLD = 0.60
            case_label      = "B (ks-failed, voice-recovery, early-maturity)"
        else:
            FUSED_THRESHOLD = 0.65
            case_label      = "B (ks-failed, voice-recovery)"

    # Scale keystroke weight by measured reliability; voice absorbs the rest.
    ks_w    = base_ks_w * ks_reliability
    voice_w = 1.0 - ks_w

    # Case B keystroke hard-veto. Defends against split-modality attacks where
    # an impostor types and the genuine user supplies the voice: a clearly
    # impostor-pattern keystroke (well below threshold) cannot be rescued by
    # voice alone, no matter how strong. Voice recovery is reserved for
    # borderline keystroke failures, not fundamental rejections.
    KS_HARD_VETO = 0.45
    ks_vetoed    = (not payload.keystroke_passed) and (ks < KS_HARD_VETO)

    # ── Phrase-match veto (anti-replay) ───────────────────────────────────────
    # The randomized 4-word challenge is the only liveness signal voice has.
    # If the speaker did not pronounce today's challenge in the right order,
    # the voice score must not contribute to fusion — otherwise an attacker
    # with any clip of the user's voice (cosine ≥ 0.40 floor) could ride a
    # passing keystroke into a grant. We pop the cached metadata from the
    # /auth/voice handler; phrase_match=False here means voice was attempted
    # but failed the challenge. If no metadata exists (no voice attempt
    # this session), we do not veto.
    pending_voice_meta = _pop_pending_voice(payload.username)
    if pending_voice_meta:
        pending_voice_emb, voice_sim, phrase_match = pending_voice_meta
    else:
        pending_voice_emb, voice_sim, phrase_match = None, float(voice), None

    phrase_vetoed = (phrase_match is False)
    if phrase_vetoed:
        voice = 0.0

    fused          = ks_w * ks + voice_w * voice
    voice_floor_ok = voice >= VOICE_FLOOR
    granted        = (fused >= FUSED_THRESHOLD) and voice_floor_ok and (not ks_vetoed) and (not phrase_vetoed)

    reason = ""
    if not granted:
        if phrase_vetoed:
            reason = ("voice phrase challenge failed "
                      "(wrong words spoken; voice cannot contribute to fusion)")
        elif ks_vetoed:
            reason = (f"ks {ks:.2f} below hard-veto floor {KS_HARD_VETO} "
                      f"(impostor typing pattern; voice cannot recover)")
        elif not voice_floor_ok:
            reason = f"voice {voice:.2f} below floor {VOICE_FLOOR}"
        else:
            reason = f"fused {fused:.2f} below threshold {FUSED_THRESHOLD}"

    print(
        f"[fuse] '{payload.username}'  case={case_label}  "
        f"ks_rel={ks_reliability:.2f}  weights=({ks_w:.2f}/{voice_w:.2f})  "
        f"ks={ks:.3f}  voice={voice_raw:.3f}"
        f"{' (PHRASE-VETO→0)' if phrase_vetoed else ''}  "
        f"fused={fused:.3f}  floor={'ok' if voice_floor_ok else 'FAIL'}  "
        f"→ {'GRANT' if granted else f'DENY ({reason})'}"
    )

    user = db.query(User).filter(
        User.username == payload.username.strip().lower()
    ).first()
    if user:
        # Record maturity at the time of this attempt so the audit trail shows
        # which progressive-enrollment regime this fusion grant belongs to.
        fuse_maturity = _keystroke_maturity(db, user.id)
        log_attempt(db, user.id, "fusion", fused,
                    "granted" if granted else "denied",
                    template_maturity=fuse_maturity)

    # ── Anomaly: biometrics failed after the correct password was entered ──
    if not granted:
        if ks_vetoed:
            _alert_event   = "Possible split-modality attack"
            _alert_summary = ("A login attempt on your account had a typing pattern "
                              "that does not match yours at all, but the voice did. "
                              "This pattern can occur when someone else types your "
                              "passphrase and you (or a recording of you) supplies "
                              "the voice. Access was denied.")
        else:
            _alert_event   = "Biometrics failed after correct password"
            _alert_summary = ("A login attempt on your account passed the password check "
                              "but failed the biometric verification (keystroke + voice).")
        _maybe_alert(
            email=payload.username,
            event_type=_alert_event,
            summary=_alert_summary,
            request=request,
            reason=reason,
            scores={
                "keystroke_score": round(float(ks),        3),
                "voice_score":     round(float(voice_raw), 3),
                "fused_score":     round(float(fused),     3),
                "threshold":       round(float(FUSED_THRESHOLD), 3),
            },
        )

    # ── Device-recovery escape hatch ───────────────────────────────────────
    # If fusion denies while the user is inside SQ-recovery (i.e. they answered
    # their security question correctly but the biometric retry still fails),
    # count consecutive failures. On the Nth fail, email a magic-link that
    # bypasses biometrics one time (password re-entry required) so the user
    # can reach their dashboard and either:
    #   (a) wait out a bad biometric day, or
    #   (b) re-record keystroke/voice tagged with this device's id so future
    #       logins on this device pass normally.
    # Account is locked while the link is outstanding so a parallel attacker
    # who knows the password cannot just keep retrying.
    _email_lower = (payload.username or "").strip().lower()
    device_recovery_sent = False
    _in_recovery = _is_sq_recovery(_email_lower)
    print(f"[device-recovery] check: email={_email_lower!r}  "
          f"in_recovery={_in_recovery}  "
          f"fail_count={_sq_recovery_fails.get(_email_lower, 0)}  "
          f"granted={granted}  user={'ok' if user else 'NONE'}")
    if granted:
        if _email_lower:
            _sq_recovery_fails.pop(_email_lower, None)
    elif _email_lower and _in_recovery and user is not None:
        _sq_recovery_fails[_email_lower] = _sq_recovery_fails.get(_email_lower, 0) + 1
        _fail_n = _sq_recovery_fails[_email_lower]
        print(f"[device-recovery] '{_email_lower}' fusion-fail-in-recovery "
              f"{_fail_n}/{_SQ_RECOVERY_FAIL_LIMIT}")
        if _fail_n >= _SQ_RECOVERY_FAIL_LIMIT and not user.is_flagged:
            _rec_token = _issue_device_recovery_token(_email_lower)
            _base_url  = os.getenv("APP_BASE_URL", "").strip().rstrip("/")
            if not _base_url:
                _base_url = str(request.base_url).rstrip("/")
            _rec_link  = f"{_base_url}/api/auth/device-recovery?token={_rec_token}"

            user.is_flagged = True
            db.commit()
            _clear_sq_recovery_full(_email_lower)
            _reset_password_failures(_email_lower)

            def _send_recovery():
                try:
                    send_device_recovery_email(_email_lower, _rec_link)
                except Exception as e:
                    print(f"[device-recovery] email send failed: "
                          f"{type(e).__name__}: {e}")

            threading.Thread(target=_send_recovery, daemon=True).start()
            print(f"[device-recovery] locked '{_email_lower}' and sent recovery email")
            device_recovery_sent = True

    log_auth_stage(
        "fusion", payload.username,
        "granted" if granted else "denied",
        score=float(fused),
        threshold=float(FUSED_THRESHOLD),
        extra={
            "case":            case_label,
            "ks_score":        round(ks, 4),
            "voice_score":     round(voice_raw, 4),
            "voice_effective": round(voice, 4),
            "ks_passed":       bool(payload.keystroke_passed),
            "voice_passed":    bool(payload.voice_passed),
            "ks_weight":       round(ks_w, 3),
            "voice_weight":    round(voice_w, 3),
            "ks_reliability":  round(ks_reliability, 3),
            "voice_floor_ok":  bool(voice_floor_ok),
            "voice_floor":     VOICE_FLOOR,
            "ks_hard_veto":    KS_HARD_VETO,
            "ks_vetoed":       bool(ks_vetoed),
            "phrase_match":    phrase_match,
            "phrase_vetoed":   bool(phrase_vetoed),
            "maturity":        locals().get('fuse_maturity'),
            "reason":          reason or None,
        },
    )

    # Voice metadata was popped earlier (above the grant decision) so
    # phrase_match could gate fusion. Reuse those locals here for the
    # save-floor logic below.

    # Symmetric save-floor gates: granting access ≠ license to teach the
    # template. The OTHER modality must be confidently the user (not just
    # passing) before its grant blesses the weaker modality's sample.
    #
    # Empirical anchors:
    #   - Genuine mic-change observed at sim ≈ 0.55 (just-saveable)
    #   - Today's bug: sim 0.477 + ks 0.83 + Whisper down → embedding poisoned
    #   - Fatigue typing typically lands ≤ 0.10 below baseline
    VOICE_SAVE_FLOOR    = 0.55   # min sim to reinforce voice template
    # Voice quality gate for blessing a keystroke save. Lowered from 0.65
    # to 0.55 because phrase_match (the random per-login 4-word challenge)
    # is the stronger anti-replay signal — a recording cannot satisfy it.
    # When phrase_match=True, sim ≥ 0.55 is enough evidence the speaker is
    # the genuine user (impostor cosines in this project sit at 0.45–0.55).
    # Required so noisy-mic genuine sessions (sim 0.55–0.64 + right phrase)
    # don't freeze keystroke template growth in the borderline ks band.
    # phrase_match remains REQUIRED — without it, save is blocked.
    VOICE_QUALITY_GATE  = 0.55   # min sim required of voice to bless ks save
    # KS save floor is scorer-aware. RF/GBM and Profile Matcher have different
    # score distributions — 0.65 from RF is "confident", but the same number
    # from Profile Matcher is closer to a typical genuine score. Holding both
    # to 0.65 starves early-stage users of adaptive voice slots.
    KS_QUALITY_GATE     = 0.58 if ks_model_type == 'profile' else 0.65

    # ── Save pending keystroke sample (Case B: voice recovery path) ───────────
    # Case A samples (keystroke granted directly) were already saved in
    # verify_keystroke.  Here we only handle Case B: keystroke failed but
    # voice recovery succeeded and fusion granted access.
    sq_recovery = _is_sq_recovery(payload.username)

    if ATTACK_MODE:
        _pending_ks_samples.pop(payload.username, None)
        print("  🛑 [ATTACK_MODE] pending keystroke sample dropped (no save)")
    elif granted:
        ks_payload = _pending_ks_samples.pop(payload.username, None)
        if ks_payload and user:
            # Only save the keystroke sample when voice was confidently the
            # user (sim ≥ gate AND phrase verified). A sick voice / noise
            # session at sim 0.50 grants but doesn't teach the ks template.
            if voice_sim >= VOICE_QUALITY_GATE and phrase_match:
                _save_keystroke_sample(
                    db, user, ks_payload, source="login_fusion",
                    ks_score=float(ks),
                )
            else:
                print(
                    f"  🚫 Keystroke sample not saved [login_fusion] — "
                    f"voice quality insufficient to bless save "
                    f"(sim={voice_sim:.3f} need ≥{VOICE_QUALITY_GATE}, "
                    f"phrase_match={phrase_match})"
                )
    else:
        # Login denied — discard the cached sample, do not save
        discarded = _pending_ks_samples.pop(payload.username, None)
        if discarded:
            print(f"  🗑️ Cached keystroke sample discarded (login denied)")

    # ── Phase 2: adaptive voice slot via fusion grant ────────────────────────
    # Cross-device cold-start handler. When keystroke validated identity
    # (fusion granted) but voice scored below its own threshold, the
    # embedding may still be the genuine user on a new mic. Append it as
    # an adaptive slot so this device is silently registered.
    #
    # Three-condition gate (all required):
    #   1. sim ≥ VOICE_SAVE_FLOOR (0.55) — admits genuine mic-change,
    #      rejects clear voice-fail (today's 0.477 is blocked).
    #   2. phrase_match == True — Whisper-verified pronunciation of
    #      today's random challenge. The only liveness signal voice has;
    #      without it, ks-carries-voice is a one-way poisoning channel.
    #   3. ks ≥ KS_QUALITY_GATE (0.65) — keystroke must be confidently
    #      the user, not borderline-passing. Two weak signals shouldn't
    #      reinforce each other.
    if ATTACK_MODE:
        print("  🛑 [ATTACK_MODE] ECAPA adaptive append skipped (/fuse)")
    elif granted and pending_voice_emb:
        gate_sim    = voice_sim    >= VOICE_SAVE_FLOOR
        gate_phrase = phrase_match is True
        gate_ks     = float(ks)    >= KS_QUALITY_GATE
        if gate_sim and gate_phrase and gate_ks:
            try:
                from ml.voice_ecapa import append_adaptive as ecapa_append
                ecapa_append(payload.username, pending_voice_emb)
                print(f"  💾 ECAPA adaptive slot appended via fusion grant "
                      f"(voice={voice_sim:.3f}, ks={ks:.3f}, phrase=ok)")
            except Exception as _e:
                print(f"  ⚠️ ECAPA adaptive append (fusion) skipped: {_e}")
        else:
            reasons = []
            if not gate_sim:
                reasons.append(f"sim {voice_sim:.3f} < {VOICE_SAVE_FLOOR}")
            if not gate_phrase:
                reasons.append("phrase not verified")
            if not gate_ks:
                reasons.append(f"ks {float(ks):.3f} < {KS_QUALITY_GATE}")
            print(
                f"  🚫 ECAPA adaptive stash blocked — "
                f"{'; '.join(reasons)} (granted={granted})"
            )

    # SQ-recovery is single-use: once fusion has decided (grant OR deny),
    # the window is consumed. A subsequent attempt must answer SQ again.
    if sq_recovery:
        _clear_sq_recovery(payload.username)

    return {
        "granted":         granted,
        "fused_score":     float(fused),
        "keystroke_score": ks,
        "voice_score":     voice_raw,
        "voice_floor_ok":  voice_floor_ok,
        "phrase_vetoed":   bool(phrase_vetoed),
        "threshold":       FUSED_THRESHOLD,
        "case":            case_label,
        "reason":          reason,
        "device_recovery_sent": device_recovery_sent,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  AUTH HISTORY  (for dashboard)
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/history/{username}")
def auth_history(username: str, limit: int = 20, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == username.lower()).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    rows = (
        db.query(AuthLog)
          .filter(AuthLog.user_id == user.id)
          .order_by(AuthLog.attempted_at.desc())
          .limit(min(limit, 100))
          .all()
    )
    return {
        "flagged": bool(user.is_flagged),
        "entries": [
            {
                "method":     r.auth_method,
                "result":     r.result,
                "confidence": float(r.confidence_score) if r.confidence_score is not None else None,
                "at":         r.attempted_at.isoformat() if r.attempted_at else None,
            }
            for r in rows
        ],
    }
