"""Compute operational voice biometrics metrics from auth_events.log.

Strategy: identify each user's "owner IPs" — IPs that produced multiple
granted fusion/voice events for that user. Voice attempts from owner IPs
are treated as known-genuine; attempts from foreign IPs are likely
impostor probes (or test runs) and excluded from the FRR figure.

Outputs:
- Per-user genuine cosine median and FRR-at-threshold
- Aggregate operational FRR / FAR
- Score-distribution stats for paper Table 2
"""
from __future__ import annotations
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "logs" / "auth_events.log"
HTTP_LOG = ROOT / "logs" / "debug.log"

# 2026-04-24 13:39:40.757 | INFO  | auth.voice | user=...@... | voice -> granted | data={...}
LINE_RE = re.compile(
    r"^(?P<ts>\S+ \S+)\s*\|\s*INFO\s*\|\s*(?P<comp>[a-z.]+)\s*\|\s*user=(?P<user>[^|]+?)\s*\|\s*"
    r"(?P<msg>[a-z]+\s*->\s*\w+)[^|]*\|\s*data=(?P<json>\{.*\})\s*$"
)
# We need IP from the http log lines that follow
HTTP_RE = re.compile(
    r'^(?P<ts>\S+ \S+).*\|\s*http\s*\|\s*user=(?P<user>[^|]+?)\s*\|\s*POST /api/auth/voice'
    r'.*"client":\s*"(?P<ip>[^"]+)"'
)


def parse_log():
    voice_events = []
    fusion_events = []
    http_voice = {}
    with open(LOG, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip()
            if "auth.voice" in line or "auth.fusion" in line:
                m = LINE_RE.match(line)
                if not m:
                    continue
                user = m.group("user").strip()
                if user == "-":
                    continue
                try:
                    data = json.loads(m.group("json"))
                except json.JSONDecodeError:
                    continue
                if m.group("comp") == "auth.voice":
                    voice_events.append((m.group("ts"), user, data))
                else:
                    fusion_events.append((m.group("ts"), user, data,
                                          data.get("result")))
    if HTTP_LOG.exists():
        with open(HTTP_LOG, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "POST /api/auth/voice" not in line:
                    continue
                m = HTTP_RE.match(line.rstrip())
                if m:
                    key = (m.group("user").strip(), m.group("ts")[:16])
                    http_voice[key] = m.group("ip")
    return voice_events, fusion_events, http_voice


def attach_ips(voice_events, http_voice):
    """For each voice event, find the IP from the http log entry within the same minute."""
    out = []
    for ts, user, data in voice_events:
        ip = http_voice.get((user, ts[:16]))
        out.append((ts, user, ip, data))
    return out


def identify_owner_ips(voice_with_ip, fusion_events, http_voice):
    """An IP is an owner IP for a user if it appears in 2+ granted events
    (voice or fusion) for that user."""
    grants_per_ip = defaultdict(lambda: defaultdict(int))
    for ts, user, ip, data in voice_with_ip:
        if ip and data.get("result") == "granted":
            grants_per_ip[user][ip] += 1
    for ts, user, data, result in fusion_events:
        if result != "granted":
            continue
        ip = http_voice.get((user, ts[:16]))
        if ip:
            grants_per_ip[user][ip] += 1
    owner_ips = {user: {ip for ip, n in ips.items() if n >= 2}
                 for user, ips in grants_per_ip.items()}
    return owner_ips


def main():
    voice_events, fusion_events, http_voice = parse_log()
    voice_with_ip = attach_ips(voice_events, http_voice)
    owner_ips = identify_owner_ips(voice_with_ip, fusion_events, http_voice)

    print(f"Loaded {len(voice_events)} voice events; "
          f"{sum(1 for _, _, ip, _ in voice_with_ip if ip)} with IP attached.")
    print(f"Identified owner IPs for {sum(1 for v in owner_ips.values() if v)} users.\n")

    # Bucket
    genuine_scores = []   # cosine scores from owner IPs
    foreign_scores = []   # cosine scores from non-owner IPs
    per_user = defaultdict(lambda: {"genuine": [], "foreign": []})
    threshold = 0.65

    for ts, user, ip, data in voice_with_ip:
        score = data.get("ecapa_similarity")
        if score is None:
            continue
        score = float(score)
        owners = owner_ips.get(user, set())
        if ip and ip in owners:
            genuine_scores.append(score)
            per_user[user]["genuine"].append(score)
        elif ip and owners:  # only count foreign if user has known owner IPs
            foreign_scores.append(score)
            per_user[user]["foreign"].append(score)

    def stat(arr, label):
        if not arr:
            print(f"  {label}: n=0")
            return
        a = np.array(arr)
        below_thr = (a < threshold).sum()
        print(f"  {label}: n={len(a)}, mean={a.mean():.3f}, std={a.std():.3f}, "
              f"median={np.median(a):.3f}, min={a.min():.3f}, max={a.max():.3f}")
        print(f"    {below_thr}/{len(a)} below threshold {threshold} "
              f"= {below_thr/len(a)*100:.1f}%")

    print("=== Aggregate cosine-score distributions ===")
    stat(genuine_scores, "Genuine (owner-IP) attempts")
    stat(foreign_scores, "Foreign-IP attempts")

    # Operational FRR / FAR
    if genuine_scores:
        op_frr = np.mean(np.array(genuine_scores) < threshold)
        n = len(genuine_scores)
        # Wilson 95% CI
        from math import sqrt
        z = 1.96
        p = op_frr
        denom = 1 + z*z/n
        center = (p + z*z/(2*n)) / denom
        margin = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
        print(f"\nOperational FRR @ thr={threshold}: {op_frr*100:.2f}% "
              f"[Wilson 95% CI: {(center-margin)*100:.2f}% – {(center+margin)*100:.2f}%]  "
              f"(n={n})")
    if foreign_scores:
        op_far = np.mean(np.array(foreign_scores) >= threshold)
        n = len(foreign_scores)
        print(f"Foreign-IP acceptance rate @ thr={threshold}: {op_far*100:.2f}%  (n={n})")

    print("\n=== Per-user breakdown (users with ≥3 owner-IP attempts) ===")
    print(f"{'user':40s} {'n_g':>4} {'g_mean':>7} {'g_FRR':>7} {'n_f':>4} {'f_mean':>7}")
    for user, b in sorted(per_user.items()):
        if len(b["genuine"]) < 3:
            continue
        g = np.array(b["genuine"])
        f = np.array(b["foreign"]) if b["foreign"] else None
        g_frr = (g < threshold).mean() * 100
        f_str = f"{len(f):4d} {f.mean():7.3f}" if f is not None and len(f) > 0 else f"{0:4d} {'-':>7}"
        print(f"{user:40s} {len(g):4d} {g.mean():7.3f} {g_frr:6.1f}% {f_str}")


if __name__ == "__main__":
    main()
