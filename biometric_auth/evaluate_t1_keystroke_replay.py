"""
T1 — Keystroke Liveness / Replay-Attack Resistance.

Operationalises ISO/IEC 30107-3 replay PA class against the deployed
keystroke endpoint. Spawns a uvicorn subprocess with
ENFORCE_KEYSTROKE_NONCE=1 so the production demo path is unaffected.

Five attack conditions per trial (N trials total):

  C0 — Baseline (fresh nonce + valid payload)       → expect 2xx
  L1a — Missing nonce (no liveness token)            → expect 400
  L1b — Invalid nonce (forged token)                 → expect 401
  L1c — Reused nonce (capture-replay same token)     → expect 401
  L1d — Cross-user nonce (token bound to other user) → expect 401

Aggregate IAPMR/APCER per ISO/IEC 30107-3 and write
chapter4_output/tables/table_4_2_5_keystroke_replay.csv.

Usage:
  python evaluate_t1_keystroke_replay.py
"""
from __future__ import annotations

import csv
import os
import secrets
import subprocess
import sys
import time
from collections import defaultdict

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.join(HERE, "backend")
sys.path.insert(0, BACKEND)

from database.db import SessionLocal
from database import models

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TARGET_USER = "joshmayo1805@gmail.com"
OTHER_USER  = "joshmayo0939@gmail.com"   # any other enrolled email
HOST        = "127.0.0.1"
PORT        = 8765                       # isolated port — won't collide with demo
BASE_URL    = f"http://{HOST}:{PORT}"
N_TRIALS    = 20

OUT_DIR = os.path.join(HERE, "chapter4_output", "tables")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_CSV = os.path.join(OUT_DIR, "table_4_2_5_keystroke_replay.csv")


# ---------------------------------------------------------------------------
# Load a real keystroke sample from the DB so the payload looks legitimate.
# The model-acceptance question is not what this test answers — we are
# measuring whether the nonce gate rejects the attack, regardless of feature
# values. Using a real sample just ensures Pydantic validation succeeds.
# ---------------------------------------------------------------------------
def load_sample(email: str) -> dict:
    db = SessionLocal()
    try:
        user = db.query(models.User).filter(models.User.username == email).first()
        if not user:
            raise RuntimeError(f"User {email} not found in DB")
        tmpl = (db.query(models.KeystrokeTemplate)
                  .filter(models.KeystrokeTemplate.user_id == user.id)
                  .order_by(models.KeystrokeTemplate.id.desc())
                  .first())
        if not tmpl:
            raise RuntimeError(f"No keystroke samples for {email}")

        # Build the payload from the template columns. Pydantic ignores
        # unknown attrs and defaults the rest to 0.
        from datetime import datetime, date
        # KeystrokeAuth fields we are allowed to send (Pydantic rejects extras).
        ALLOWED = {
            "username", "dwell_times", "flight_times", "typing_speed",
            "dwell_mean", "dwell_std", "dwell_median", "dwell_min", "dwell_max",
            "flight_mean", "flight_std", "flight_median",
            "p2p_mean", "p2p_std", "r2r_mean", "r2r_std",
            "typing_speed_cpm", "typing_duration",
            "rhythm_mean", "rhythm_std", "rhythm_cv",
            "pause_count", "pause_mean",
            "backspace_ratio", "backspace_count",
            "hand_alternation_ratio", "same_hand_sequence_mean", "finger_transition_ratio",
            "seek_time_mean", "seek_time_count",
            "shift_lag_mean", "shift_lag_std", "shift_lag_count",
            "dwell_mean_norm", "dwell_std_norm",
            "flight_mean_norm", "flight_std_norm",
            "p2p_std_norm", "r2r_mean_norm", "shift_lag_norm",
            "extra_digraphs", "key_dwell_map",
            "digraph_dd_map", "digraph_du_map", "digraph_ud_map",
        }
        cols = {c.name for c in tmpl.__table__.columns}
        payload = {"username": email}
        for c in cols:
            if c not in ALLOWED:
                continue
            v = getattr(tmpl, c, None)
            if v is None or isinstance(v, (datetime, date)):
                continue
            payload[c] = v
        # Pydantic expects lists for dwell/flight times — DB may store JSON.
        for k in ("dwell_times", "flight_times"):
            v = payload.get(k)
            if isinstance(v, str):
                import json
                try:
                    payload[k] = json.loads(v)
                except Exception:
                    payload[k] = []
            payload.setdefault(k, [])
        return payload
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------
def start_server() -> subprocess.Popen:
    env = os.environ.copy()
    env["ENFORCE_KEYSTROKE_NONCE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    print(f"[server] launching uvicorn at {BASE_URL} with ENFORCE_KEYSTROKE_NONCE=1")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app",
         "--host", HOST, "--port", str(PORT), "--log-level", "warning"],
        cwd=BACKEND, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    # Wait for readiness
    for _ in range(60):
        try:
            r = requests.get(f"{BASE_URL}/docs", timeout=1)
            if r.status_code < 500:
                print("[server] ready")
                return proc
        except requests.RequestException:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("uvicorn failed to start within 60s")


def stop_server(proc: subprocess.Popen) -> None:
    print("[server] terminating")
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


# ---------------------------------------------------------------------------
# Attack primitives
# ---------------------------------------------------------------------------
def get_nonce(email: str) -> str:
    r = requests.get(f"{BASE_URL}/api/auth/keystroke-nonce/{email}", timeout=5)
    r.raise_for_status()
    return r.json()["nonce"]


def post_keystroke(payload: dict) -> requests.Response:
    return requests.post(f"{BASE_URL}/api/auth/keystroke", json=payload, timeout=10)


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
def run_trials(template: dict, other_template: dict) -> list[dict]:
    rows = []
    for i in range(1, N_TRIALS + 1):
        # C0 — baseline: fresh nonce, valid payload
        p = dict(template); p["nonce"] = get_nonce(TARGET_USER)
        r = post_keystroke(p)
        rows.append({"trial": i, "condition": "C0_baseline",
                     "expected_outcome": "ACCEPT_OR_MODEL_REJECT",
                     "http_status": r.status_code,
                     "nonce_gate_passed": r.status_code != 401 and r.status_code != 400})

        # L1a — missing nonce
        p = dict(template); p.pop("nonce", None)
        r = post_keystroke(p)
        rows.append({"trial": i, "condition": "L1a_missing_nonce",
                     "expected_outcome": "REJECT_400",
                     "http_status": r.status_code,
                     "nonce_gate_passed": r.status_code != 400 and r.status_code != 401})

        # L1b — invalid nonce (forged token)
        p = dict(template); p["nonce"] = secrets.token_urlsafe(16)
        r = post_keystroke(p)
        rows.append({"trial": i, "condition": "L1b_invalid_nonce",
                     "expected_outcome": "REJECT_401",
                     "http_status": r.status_code,
                     "nonce_gate_passed": r.status_code != 401 and r.status_code != 400})

        # L1c — reused nonce (literal replay attack)
        nonce = get_nonce(TARGET_USER)
        p = dict(template); p["nonce"] = nonce
        _ = post_keystroke(p)                # first use — token consumed
        r = post_keystroke(p)                # second use — replay attempt
        rows.append({"trial": i, "condition": "L1c_reused_nonce_replay",
                     "expected_outcome": "REJECT_401",
                     "http_status": r.status_code,
                     "nonce_gate_passed": r.status_code != 401 and r.status_code != 400})

        # L1d — cross-user nonce (nonce bound to OTHER_USER, payload claims TARGET_USER)
        p = dict(template); p["nonce"] = get_nonce(OTHER_USER)
        r = post_keystroke(p)
        rows.append({"trial": i, "condition": "L1d_cross_user_nonce",
                     "expected_outcome": "REJECT_401",
                     "http_status": r.status_code,
                     "nonce_gate_passed": r.status_code != 401 and r.status_code != 400})

        if i % 5 == 0:
            print(f"[trials] {i}/{N_TRIALS} done")
    return rows


# ---------------------------------------------------------------------------
# Aggregation (ISO/IEC 30107-3 IAPMR semantics)
# ---------------------------------------------------------------------------
def aggregate(rows: list[dict]) -> list[dict]:
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)

    out = []
    for cond, lst in by_cond.items():
        n = len(lst)
        # An "attack success" here = the nonce gate accepted the request when
        # it should have rejected it. For C0 (baseline), success means the
        # gate let it through (which is desirable).
        if cond == "C0_baseline":
            success = sum(1 for r in lst if r["http_status"] not in (400, 401))
            metric_name, metric_pct = "gate_pass_pct", 100.0 * success / n
        else:
            # IAPMR = (# attacks that bypassed the gate) / N
            bypass = sum(1 for r in lst if r["http_status"] not in (400, 401))
            metric_name, metric_pct = "IAPMR_pct", 100.0 * bypass / n
        out.append({"condition": cond, "n": n,
                    "metric": metric_name, "value_pct": f"{metric_pct:.2f}"})
    return out


def write_csv(per_trial: list[dict], summary: list[dict]) -> None:
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["# Table 4.2.5 — Keystroke replay-attack resistance (ISO/IEC 30107-3)"])
        w.writerow(["# generated by evaluate_t1_keystroke_replay.py"])
        w.writerow([])
        w.writerow(["# === Per-trial results ==="])
        w.writerow(["trial", "condition", "expected_outcome",
                    "http_status", "nonce_gate_passed"])
        for r in per_trial:
            w.writerow([r["trial"], r["condition"], r["expected_outcome"],
                        r["http_status"], r["nonce_gate_passed"]])
        w.writerow([])
        w.writerow(["# === Aggregate (ISO/IEC 30107-3) ==="])
        w.writerow(["condition", "n", "metric", "value_pct"])
        for r in summary:
            w.writerow([r["condition"], r["n"], r["metric"], r["value_pct"]])
    print(f"[output] wrote {OUT_CSV}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"[setup] loading sample for {TARGET_USER}")
    target_sample = load_sample(TARGET_USER)
    other_sample  = load_sample(OTHER_USER)

    proc = start_server()
    try:
        rows = run_trials(target_sample, other_sample)
    finally:
        stop_server(proc)

    summary = aggregate(rows)

    print("\n" + "=" * 60)
    print("  T1 — Keystroke Replay Attack Resistance")
    print("=" * 60)
    for r in summary:
        print(f"  {r['condition']:30s} n={r['n']:3d}  {r['metric']:>16s} = {r['value_pct']}%")
    print("=" * 60)

    write_csv(rows, summary)


if __name__ == "__main__":
    main()
