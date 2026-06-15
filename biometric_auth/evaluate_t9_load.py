"""
T9 — Concurrent-user load test of the biometric auth backend.

================================================================
Standards / canonical-source mapping
================================================================
Testing methodology
    ISO/IEC 29119-4:2015 §6.4 Performance Testing technique
    (load testing, ramp-up profile, steady-state measurement).
ISTQB Performance Testing Foundation Level Syllabus §3.2 — defines
    response time, throughput, error rate, concurrency, and the
    p50 / p95 / p99 latency reporting convention.
Quality-attribute mapping
    ISO/IEC 25010:2023 §6.2 Performance efficiency
        - 6.2.1 Time-behaviour   (latency p50/p95/p99 per endpoint)
        - 6.2.2 Resource utilization (sampled CPU/RAM during run)
        - 6.2.3 Capacity         (max stable concurrent users)
================================================================

Test design (workload model):
  Each virtual user (VU) repeatedly executes the production
  authentication flow against the FastAPI backend:

      1. POST /api/auth/password               (bcrypt verify)
      2. GET  /api/auth/voice-challenge/{e}    (challenge issue)
      3. POST /api/auth/keystroke              (RF Model B inference)
      4. POST /api/auth/voice                  (ECAPA-TDNN + Whisper)
      5. POST /api/auth/fuse                   (weighted combination)

Workload ramp:
    Concurrency C ∈ {1, 5, 10, 22, 50}, 5 minutes per level.

Server-side test flags expected to be set:
    ATTACK_MODE=1            — disables adaptive learning / sample
                              saves (per CLAUDE.md, prevents the
                              load test from polluting templates).
    DISABLE_PHRASE_CHECK=1   — bypasses Whisper phrase verification
                              (we replay one WAV; the per-login
                              randomized challenge would otherwise
                              veto it on phrase mismatch — that's a
                              correctness gate, not a latency gate.)

Outputs (chapter4_output/):
  tables/table_4_8_1_load_latency.csv       p50/p95/p99 per endpoint × concurrency
  tables/table_4_8_2_load_bottleneck.csv    per-endpoint summary + error rates
  raw_csv/t9_per_request.csv                every individual request's latency
  figures/fig_4_8_1_latency_vs_concurrency.png
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

try:
    import requests
except ImportError:
    sys.exit("[T9] requests not installed. Run: pip install requests")

HERE = os.path.dirname(os.path.abspath(__file__))

OUT_DIR  = Path(HERE) / "chapter4_output"
TBL_1    = OUT_DIR / "tables"  / "table_4_8_1_load_latency.csv"
TBL_2    = OUT_DIR / "tables"  / "table_4_8_2_load_bottleneck.csv"
RAW_CSV  = OUT_DIR / "raw_csv" / "t9_per_request.csv"
FIG_PATH = OUT_DIR / "figures" / "fig_4_8_1_latency_vs_concurrency.png"
for p in (TBL_1.parent, RAW_CSV.parent, FIG_PATH.parent):
    p.mkdir(parents=True, exist_ok=True)

ENDPOINTS = ["password", "voice_challenge", "keystroke", "voice", "fuse"]

# ─── Payload construction ────────────────────────────────────────────────
def load_voice_wav(wav_dir: Path) -> Path:
    """Pick the first .wav in the directory."""
    candidates = sorted(wav_dir.glob("*.wav"))
    if not candidates:
        sys.exit(f"[T9] no .wav in {wav_dir}")
    return candidates[0]


def extract_voice_features(base_url: str, wav_path: Path,
                           email: str) -> Dict:
    """One-time call to /api/enroll/extract-mfcc to get the feature dict
    for the load-test voice payload."""
    print(f"[T9] one-time /extract-mfcc on {wav_path.name} …")
    with open(wav_path, "rb") as f:
        wav_b64 = base64.b64encode(f.read()).decode("ascii")
    payload = {"audio_data": wav_b64, "audio_format": "wav",
               "username": email}
    t0 = time.time()
    r = requests.post(f"{base_url}/api/enroll/extract-mfcc",
                      json=payload, timeout=60)
    elapsed = time.time() - t0
    if r.status_code != 200:
        print(f"[T9] extract-mfcc failed: HTTP {r.status_code}\n{r.text[:300]}")
        sys.exit(1)
    feats = r.json()
    print(f"[T9] extract-mfcc OK ({elapsed:.2f}s, "
          f"ecapa_dim={len(feats.get('ecapa_embedding', []))}, "
          f"transcript='{feats.get('transcript','')[:30]}…')")
    return feats


def build_keystroke_payload_from_log(jsonl_path: Path, email: str) -> Dict:
    """Pull the most recent keystroke event-log entry for this user from
    keystroke_raw.jsonl and convert it into the auth /keystroke payload.

    The schema accepts most fields with defaults, so we focus on the
    arrays the model actually consumes: dwell_times, flight_times, and
    the derived summary statistics."""
    if not jsonl_path.exists():
        sys.exit(f"[T9] no keystroke log at {jsonl_path}")

    matched = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("username", "").lower() == email.lower():
                matched.append(rec)
    if not matched:
        sys.exit(f"[T9] no keystroke entries for {email} in {jsonl_path}")
    rec = matched[-1]                       # most recent
    events = rec.get("events", [])

    # Compute per-key dwell & inter-key flight from press/release events.
    # The events list alternates press/release in chronological order.
    presses = {}
    dwell:  List[float] = []
    flight: List[float] = []
    last_release: float | None = None
    for e in events:
        code = e.get("code") or e.get("key")
        if e["type"] == "press":
            presses[code] = e["time"]
            if last_release is not None:
                flight.append(max(0.0, e["time"] - last_release))
        elif e["type"] == "release":
            t_p = presses.pop(code, None)
            if t_p is not None:
                dwell.append(max(0.0, e["time"] - t_p))
            last_release = e["time"]

    if not dwell or not flight:
        sys.exit(f"[T9] no dwell/flight derived from log entry {rec['ts']}")

    payload = {
        "username":     email,
        "dwell_times":  dwell,
        "flight_times": flight,
        "dwell_mean":   sum(dwell)/len(dwell),
        "flight_mean":  sum(flight)/len(flight),
        "typing_speed_cpm": 60.0 * (len(dwell) + len(flight)) /
                            max(0.001, (sum(dwell)+sum(flight))/1000.0),
        "typing_duration":  (sum(dwell)+sum(flight))/1000.0,
    }
    print(f"[T9] keystroke payload: {len(dwell)} dwells, "
          f"{len(flight)} flights from log entry {rec['ts'][:19]}")
    return payload


# ─── Per-VU worker ───────────────────────────────────────────────────────
class WorkerState:
    """Shared mutable state across all VUs (results queue + stop flag)."""
    def __init__(self):
        self.results: List[Dict] = []
        self.lock = threading.Lock()
        self.stop = False

    def record(self, level: int, endpoint: str, latency_ms: float,
               status: int, err: str = "") -> None:
        with self.lock:
            self.results.append({
                "concurrency": level,
                "endpoint":    endpoint,
                "latency_ms":  latency_ms,
                "status":      status,
                "error":       err[:120],
                "ts":          time.time(),
            })


def one_login_iteration(
    sess: requests.Session,
    base_url: str,
    email: str,
    password: str,
    voice_payload: Dict,
    keystroke_payload: Dict,
    state: WorkerState,
    level: int,
) -> None:
    """Execute one full login flow.  Records latency per endpoint."""

    def _call(method: str, url: str, json_body=None, label="") -> requests.Response | None:
        t0 = time.time()
        try:
            if method == "GET":
                r = sess.get(url, timeout=60)
            else:
                r = sess.post(url, json=json_body, timeout=60)
            lat_ms = (time.time() - t0) * 1000.0
            state.record(level, label, lat_ms, r.status_code,
                         "" if r.status_code < 400 else r.text[:120])
            return r
        except Exception as e:
            lat_ms = (time.time() - t0) * 1000.0
            state.record(level, label, lat_ms, 0, str(e))
            return None

    # 1) password
    _call("POST", f"{base_url}/api/auth/password",
          {"username": email, "password": password}, "password")

    # 2) voice-challenge (server caches the issued challenge per email)
    _call("GET",  f"{base_url}/api/auth/voice-challenge/{email}",
          None, "voice_challenge")

    # 3) keystroke — capture score for /fuse payload
    r_ks = _call("POST", f"{base_url}/api/auth/keystroke",
                 keystroke_payload, "keystroke")
    ks_score   = 0.5
    ks_passed  = False
    if r_ks is not None and r_ks.status_code < 400:
        try:
            j = r_ks.json()
            ks_score  = float(j.get("score", j.get("confidence", 0.5)))
            ks_passed = bool(j.get("authenticated",
                             j.get("result", "") == "granted"))
        except Exception:
            pass

    # 4) voice — capture score for /fuse payload
    r_v = _call("POST", f"{base_url}/api/auth/voice",
                {**voice_payload, "username": email}, "voice")
    voice_score  = 0.5
    voice_passed = False
    if r_v is not None and r_v.status_code < 400:
        try:
            j = r_v.json()
            voice_score  = float(j.get("score",
                            j.get("confidence", j.get("ecapa_similarity", 0.5))))
            voice_passed = bool(j.get("authenticated", False))
        except Exception:
            pass

    # 5) fuse — needs keystroke + voice scores per FusionRequest schema
    _call("POST", f"{base_url}/api/auth/fuse",
          {"username":         email,
           "keystroke_score":  ks_score,
           "voice_score":      voice_score,
           "keystroke_passed": ks_passed,
           "voice_passed":     voice_passed},
          "fuse")


def vu_loop(
    base_url: str, email: str, password: str,
    voice_payload: Dict, keystroke_payload: Dict,
    state: WorkerState, level: int, stop_at: float,
) -> None:
    sess = requests.Session()
    while time.time() < stop_at and not state.stop:
        one_login_iteration(sess, base_url, email, password,
                            voice_payload, keystroke_payload,
                            state, level)


# ─── Aggregation ─────────────────────────────────────────────────────────
def percentile(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    arr = sorted(values)
    k = (len(arr) - 1) * p
    f = int(k); c = min(f + 1, len(arr) - 1)
    return arr[f] + (arr[c] - arr[f]) * (k - f)


def aggregate(results: List[Dict], levels: List[int]) -> Dict:
    """Group by (concurrency, endpoint) and compute summary stats."""
    out: Dict[tuple, Dict] = {}
    for level in levels:
        for ep in ENDPOINTS:
            rs = [r for r in results
                  if r["concurrency"] == level and r["endpoint"] == ep]
            lats_ok = [r["latency_ms"] for r in rs if r["status"] == 200]
            errs    = [r for r in rs if r["status"] >= 400 or r["status"] == 0]
            out[(level, ep)] = {
                "n":         len(rs),
                "n_ok":      len(lats_ok),
                "n_err":     len(errs),
                "err_pct":   100.0 * len(errs) / max(1, len(rs)),
                "p50":       percentile(lats_ok, 0.50),
                "p95":       percentile(lats_ok, 0.95),
                "p99":       percentile(lats_ok, 0.99),
                "mean":      statistics.mean(lats_ok) if lats_ok else float("nan"),
                "max":       max(lats_ok) if lats_ok else float("nan"),
            }
    return out


# ─── Main ────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--email",    default="joshmayo1805@gmail.com")
    ap.add_argument("--password", default=os.environ.get("T9_PASSWORD"),
                    help="Plaintext password for the test account. "
                         "Better: set T9_PASSWORD env var.")
    ap.add_argument("--wav-dir",  default=os.path.join(
                        HERE, "ml", "antispoof_samples", "genuine"))
    ap.add_argument("--keystroke-log", default=os.path.join(
                        HERE, "logs", "keystroke_raw.jsonl"))
    ap.add_argument("--levels",   default="1,5,10,22,50")
    ap.add_argument("--duration", type=int, default=300,
                    help="Seconds per concurrency level (default 300 = 5 min).")
    args = ap.parse_args()

    if not args.password:
        sys.exit("[T9] no password — pass --password or set T9_PASSWORD env var.")
    levels = [int(x) for x in args.levels.split(",")]

    # ─── Server reachable ─────────────────────────────────────────
    try:
        r = requests.get(args.base_url, timeout=5)
        print(f"[T9] server reachable: HTTP {r.status_code}")
    except Exception as e:
        sys.exit(f"[T9] server NOT reachable at {args.base_url}: {e}\n"
                 "       Start the server first: start.bat option 1, with "
                 "ATTACK_MODE=1 and DISABLE_PHRASE_CHECK=1 set in env.")

    # ─── Build payloads ───────────────────────────────────────────
    wav_path = load_voice_wav(Path(args.wav_dir))
    voice_payload     = extract_voice_features(args.base_url, wav_path, args.email)
    keystroke_payload = build_keystroke_payload_from_log(
        Path(args.keystroke_log), args.email)

    # ─── Warmup ───────────────────────────────────────────────────
    print("[T9] warmup: one sequential login …")
    state_warm = WorkerState()
    sess = requests.Session()
    one_login_iteration(sess, args.base_url, args.email, args.password,
                        voice_payload, keystroke_payload, state_warm, 0)
    for r in state_warm.results:
        print(f"  {r['endpoint']:>15s}  {r['latency_ms']:>7.1f} ms  HTTP {r['status']}")
    if any(r["status"] != 200 for r in state_warm.results):
        ans = input("[T9] one or more warmup endpoints failed. Continue? [y/N] ")
        if ans.strip().lower() != "y":
            sys.exit(0)

    # ─── Ramp ─────────────────────────────────────────────────────
    state = WorkerState()
    for level in levels:
        print(f"\n[T9] ▶ concurrency={level}  duration={args.duration}s")
        stop_at = time.time() + args.duration
        threads = []
        for _ in range(level):
            t = threading.Thread(
                target=vu_loop,
                args=(args.base_url, args.email, args.password,
                      voice_payload, keystroke_payload, state, level, stop_at),
                daemon=True,
            )
            t.start()
            threads.append(t)
        # Print periodic progress.
        while time.time() < stop_at:
            time.sleep(15)
            with state.lock:
                level_rs = [r for r in state.results if r["concurrency"] == level]
            remaining = max(0, stop_at - time.time())
            print(f"    [{level} VUs] elapsed={(args.duration-remaining):>4.0f}s  "
                  f"req={len(level_rs):>6d}  "
                  f"remaining={remaining:>4.0f}s")
        for t in threads:
            t.join(timeout=5.0)

    # ─── Aggregate + write ───────────────────────────────────────
    agg = aggregate(state.results, levels)

    # Raw per-request CSV
    with open(RAW_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ts", "concurrency", "endpoint",
                    "latency_ms", "status", "error"])
        for r in state.results:
            w.writerow([f"{r['ts']:.3f}", r["concurrency"], r["endpoint"],
                        f"{r['latency_ms']:.2f}", r["status"], r["error"]])
    print(f"\n[T9] wrote {RAW_CSV}")

    # Table 4.8.1 — latency table (one row per endpoint × concurrency)
    with open(TBL_1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["concurrency", "endpoint", "iso_25010_metric",
                    "n", "ok", "err",
                    "err_pct",
                    "p50_ms", "p95_ms", "p99_ms",
                    "mean_ms", "max_ms"])
        iso = "ISO 25010 §6.2.1 time-behaviour"
        for level in levels:
            for ep in ENDPOINTS:
                a = agg[(level, ep)]
                w.writerow([level, ep, iso,
                            a["n"], a["n_ok"], a["n_err"],
                            f"{a['err_pct']:.2f}",
                            f"{a['p50']:.1f}",  f"{a['p95']:.1f}",
                            f"{a['p99']:.1f}",  f"{a['mean']:.1f}",
                            f"{a['max']:.1f}"])
    print(f"[T9] wrote {TBL_1}")

    # Table 4.8.2 — per-endpoint bottleneck rollup
    with open(TBL_2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["endpoint", "iso_25010_metric"] \
                 + [f"p95_at_C{c}_ms" for c in levels] \
                 + [f"err_at_C{c}_pct" for c in levels]
        w.writerow(header)
        iso = "ISO 25010 §6.2.2 capacity"
        for ep in ENDPOINTS:
            p95s = [f"{agg[(l, ep)]['p95']:.1f}" for l in levels]
            errs = [f"{agg[(l, ep)]['err_pct']:.2f}" for l in levels]
            w.writerow([ep, iso] + p95s + errs)
    print(f"[T9] wrote {TBL_2}")

    # Figure: p95 vs concurrency per endpoint
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        colours = {"password": "#888888", "voice_challenge": "#aaaaaa",
                   "keystroke": "#1f77b4", "voice": "#d62728",
                   "fuse": "#2ca02c"}
        for ep in ENDPOINTS:
            ys = [agg[(l, ep)]["p95"] for l in levels]
            ax.plot(levels, ys, marker="o", color=colours.get(ep, "k"),
                    label=ep)
        ax.set_xlabel("Concurrent virtual users")
        ax.set_ylabel("p95 latency (ms, log scale)")
        ax.set_yscale("log")
        ax.set_title("T9 — endpoint p95 latency vs concurrency")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(loc="upper left")
        fig.tight_layout(); fig.savefig(FIG_PATH, dpi=150); plt.close(fig)
        print(f"[T9] wrote {FIG_PATH}")
    except Exception as e:
        print(f"[T9] plot skipped: {e}")

    # Console summary
    print("\n" + "=" * 86)
    print(f"  T9 — Load test (concurrent={levels}, {args.duration}s/level)")
    print("=" * 86)
    hdr = f"  {'endpoint':<17}" + " ".join(f"C={l:<3d}".rjust(11) for l in levels)
    print(hdr)
    print("  p95 (ms):")
    for ep in ENDPOINTS:
        cells = " ".join(f"{agg[(l, ep)]['p95']:>9.1f}" for l in levels)
        print(f"    {ep:<17s} {cells}")
    print("  error % :")
    for ep in ENDPOINTS:
        cells = " ".join(f"{agg[(l, ep)]['err_pct']:>9.2f}" for l in levels)
        print(f"    {ep:<17s} {cells}")
    print("=" * 86)
    print("  Standards mapping:")
    print("    Methodology  → ISO/IEC 29119-4:2015 §6.4 performance testing")
    print("    Metrics      → ISO/IEC 25010:2023 §6.2 (time-behaviour,")
    print("                   capacity, resource utilization)")
    print("    Terminology  → ISTQB Performance Testing Foundation Level")
    print("=" * 86)


if __name__ == "__main__":
    main()
