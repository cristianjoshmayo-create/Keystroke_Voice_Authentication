"""
Aggregate PAD observe-only telemetry from logs/auth_events.log.

Parses every line containing 'pad_observe' and reports per-user stats
(min/mean/max of hf4 and flat, count of would_flag=true).

Usage:
  python ml/analyze_pad_logs.py
  python ml/analyze_pad_logs.py logs/auth_events.log
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

LOG_DEFAULT = Path(__file__).resolve().parent.parent / "logs" / "auth_events.log"

USER_RE  = re.compile(r"\buser=(\S+)")
DATA_RE  = re.compile(r"extra_data=(\{.*\})")


def parse(line: str):
    if "pad_observe" not in line:
        return None
    u = USER_RE.search(line)
    d = DATA_RE.search(line)
    if not u or not d:
        return None
    try:
        data = json.loads(d.group(1).replace("'", '"'))
    except Exception:
        return None
    return u.group(1), data


def main():
    log = Path(sys.argv[1]) if len(sys.argv) > 1 else LOG_DEFAULT
    if not log.exists():
        print(f"log not found: {log}")
        sys.exit(1)

    by_user = defaultdict(list)
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        r = parse(line)
        if r:
            user, d = r
            by_user[user].append(d)

    if not by_user:
        print("No pad_observe lines found.")
        return

    print(f"{'user':<35}{'n':>4}{'hf4_min':>9}{'hf4_mean':>9}{'hf4_max':>9}"
          f"{'flat_min':>10}{'flat_mean':>10}{'flat_max':>10}{'flagged':>9}")
    print("-" * 105)
    for u, rows in sorted(by_user.items()):
        hf4 = [r["hf4"] for r in rows if "hf4" in r]
        flat = [r["flat"] for r in rows if "flat" in r]
        flagged = sum(1 for r in rows if r.get("would_flag"))
        if not hf4:
            continue
        print(f"{u:<35}{len(rows):>4}"
              f"{min(hf4):>9.4f}{mean(hf4):>9.4f}{max(hf4):>9.4f}"
              f"{min(flat):>10.4f}{mean(flat):>10.4f}{max(flat):>10.4f}"
              f"{flagged:>5}/{len(rows):<3}")


if __name__ == "__main__":
    main()
