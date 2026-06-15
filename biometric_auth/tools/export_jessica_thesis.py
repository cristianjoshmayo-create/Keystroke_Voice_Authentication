"""
Thesis sample export for Jessica — separated single-concept PNGs.

Pulls 3 genuine + 1 impostor login attempts (auth-stage) from
logs/keystroke_raw.jsonl, joins to auth_events.log to get the live-logged
Model B / Mahalanobis scores, and produces 14 individual PNG figures
suitable for slide-by-slide presentation.

Usage:
    python tools/export_jessica_thesis.py
"""
from __future__ import annotations

import os
import sys
import json
import re
from pathlib import Path
from datetime import datetime, timezone, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size":         13,
    "axes.titlesize":    16,
    "axes.titleweight":  "bold",
    "axes.labelsize":    13,
    "axes.labelweight":  "bold",
    "xtick.labelsize":   11,
    "ytick.labelsize":   11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.25,
    "figure.dpi":        150,
})

EMAIL = "jessicamaenayve@gmail.com"
SAFE  = EMAIL.replace("@", "_at_").replace(".", "_")

LOGS_DIR    = PROJECT_ROOT / "logs"
MODELS_DIR  = PROJECT_ROOT / "ml" / "models"
OUT_DIR     = PROJECT_ROOT / "results" / "thesis_sample" / SAFE
OUT_DIR.mkdir(parents=True, exist_ok=True)

GEN_COLOR = "#3b82f6"; GEN_EDGE = "#1e3a8a"
IMP_COLOR = "#ef4444"; IMP_EDGE = "#7f1d1d"
AMBER = "#f59e0b"; AMBER_E = "#92400e"
GREEN = "#10b981"; GREEN_E = "#065f46"


# ─── Data loading ───────────────────────────────────────────────────────────

def load_raw_attempts():
    """Return all auth-stage raw entries for Jessica."""
    path = LOGS_DIR / "keystroke_raw.jsonl"
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("username") == EMAIL and rec.get("stage") == "auth":
                out.append(rec)
    out.sort(key=lambda r: r["ts"])
    return out


# Match: 2026-05-07 18:57:19.266 | INFO  | auth.keystroke | user=jessicamaenayve@gmail.com | keystroke -> denied (...) | data={...}
LOG_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)\s*\|\s*INFO\s*\|\s*auth\.keystroke\s*\|\s*user="
    + re.escape(EMAIL)
    + r"\s*\|\s*keystroke -> (?P<result>granted|denied|uncertain)[^|]*\|\s*data=(?P<json>\{.*\})\s*$"
)


def load_keystroke_log_entries():
    """Parse auth_events.log for Jessica's keystroke verdicts."""
    path = LOGS_DIR / "auth_events.log"
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = LOG_RE.match(line.rstrip())
            if not m:
                continue
            try:
                data = json.loads(m.group("json"))
            except json.JSONDecodeError:
                continue
            ts_str = m.group("ts")
            try:
                ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
            except ValueError:
                continue
            out.append({"ts": ts, "result": m.group("result"), "data": data})
    return out


def join_attempts_to_logs(raw_attempts, log_entries):
    """For each raw attempt, find the closest log entry by timestamp."""
    joined = []
    for rec in raw_attempts:
        # raw rec.ts is ISO with tz; log entries are local naive — parse & strip tz
        rec_ts = datetime.fromisoformat(rec["ts"]).replace(tzinfo=None)
        # Add 8h since logs are PHT (UTC+8) and raw is UTC
        rec_ts_pht = rec_ts + timedelta(hours=8)
        best = None
        best_dt = None
        for le in log_entries:
            dt = abs((le["ts"] - rec_ts_pht).total_seconds())
            if best is None or dt < best_dt:
                best, best_dt = le, dt
        if best is None or best_dt > 60:
            print(f"  [warn] no log within 60s for raw ts={rec['ts']} (best dt={best_dt}s)")
            continue
        joined.append({"raw": rec, "log": best, "delta_s": best_dt})
    return joined


# ─── Helpers ────────────────────────────────────────────────────────────────

def pair_press_release(events):
    pairs = []
    open_presses = {}
    for e in events:
        code = e.get("code", e.get("key"))
        if e["type"] == "press":
            open_presses.setdefault(code, []).append((e["key"], e["time"]))
        else:
            stack = open_presses.get(code)
            if stack:
                key, t_press = stack.pop(0)
                pairs.append((key, t_press, e["time"]))
    pairs.sort(key=lambda p: p[1])
    return pairs


def attempt_metrics(pairs):
    if not pairs:
        return dict(dwell_mean=0, total=0, rhythm_cv=0, n=0)
    dwells = [r - p for _, p, r in pairs]
    presses = [p for _, p, _ in pairs]
    p2p = [presses[i + 1] - presses[i] for i in range(len(presses) - 1)]
    rhythm_cv = float(np.std(p2p) / np.mean(p2p)) if p2p and np.mean(p2p) > 0 else 0.0
    return dict(
        dwell_mean=float(np.mean(dwells)),
        total=float(pairs[-1][2] - pairs[0][1]),
        rhythm_cv=rhythm_cv,
        n=len(pairs),
    )


def per_key_dwells(pairs):
    out = {}
    for k, p, r in pairs:
        if not k or len(k) != 1:
            continue
        out.setdefault(k.lower(), []).append(r - p)
    return out


# ─── Figures 1–4: raw timelines (one per attempt) ───────────────────────────

def plot_raw_timeline(rec, label, idx, model_b_score, out_name):
    pairs = pair_press_release(rec["events"])
    if not pairs:
        return
    t0 = pairs[0][1]
    pairs = [(k, p - t0, r - t0) for k, p, r in pairs]

    is_imp = (label == "impostor")
    bar_color = IMP_COLOR if is_imp else GEN_COLOR
    edge_color = IMP_EDGE if is_imp else GEN_EDGE

    n = len(pairs)
    fig, ax = plt.subplots(figsize=(15, max(5, 0.32 * n + 2)))
    if is_imp:
        ax.set_facecolor("#fee2e2")

    for i, (k, p, r) in enumerate(pairs):
        ax.barh(i, r - p, left=p, height=0.7,
                color=bar_color, edgecolor=edge_color, linewidth=1.0)
        text = "␣" if k == " " else k
        ax.text(p + (r - p) / 2, i, text,
                ha="center", va="center", color="white",
                fontsize=10, fontweight="bold")
        ax.text(r + 6, i, f"{r - p:.0f} ms",
                ha="left", va="center", fontsize=8.5, color=edge_color)

    for i in range(n - 1):
        _, _, r_i = pairs[i]
        _, p_next, _ = pairs[i + 1]
        if p_next > r_i:
            ax.annotate("", xy=(p_next, i + 1), xytext=(r_i, i),
                        arrowprops=dict(arrowstyle="->", color=edge_color,
                                        lw=0.9, alpha=0.55))
            ax.text((r_i + p_next) / 2, i + 0.5, f"{p_next - r_i:.0f}",
                    fontsize=8, color=edge_color, ha="center", va="center",
                    style="italic")

    metrics = attempt_metrics(pairs)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"#{i+1}" for i in range(n)])
    ax.set_ylabel("Keystroke order")
    ax.set_xlabel("Time (ms, from first keypress)")
    ax.invert_yaxis()

    if is_imp:
        title_main = "[X] IMPOSTOR ATTEMPT"
    else:
        title_main = f"[OK] Genuine attempt #{idx}"
    subtitle = (f'phrase: "{rec.get("phrase", "")}"     ·     '
                f'dwell μ = {metrics["dwell_mean"]:.0f} ms     ·     '
                f'duration = {metrics["total"]:.0f} ms     ·     '
                f'rhythm CV = {metrics["rhythm_cv"]:.2f}     ·     '
                f'RF score = {model_b_score:.3f}')
    ax.set_title(f"{title_main}\n{subtitle}",
                 loc="left", color=edge_color, fontsize=14, fontweight="bold")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=bar_color, label="dwell time (key held)"),
        plt.Line2D([0], [0], color=edge_color, lw=1.5, label="flight time (between keys)"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(OUT_DIR / out_name, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  wrote {out_name}")


# ─── Figure 5: summary metrics ──────────────────────────────────────────────

def plot_summary_metrics(joined):
    metrics_per = []
    for j in joined:
        pairs = pair_press_release(j["raw"]["events"])
        m = attempt_metrics(pairs)
        is_imp = j["log"]["result"] == "denied"
        metrics_per.append((is_imp, m))

    labels_metrics = ["Dwell mean (ms)", "Total duration (ms)", "Rhythm CV ×100"]
    n_att = len(metrics_per)
    x = np.arange(len(labels_metrics))
    width = 0.8 / n_att

    fig, ax = plt.subplots(figsize=(12, 6))
    g_idx = 0
    for i, (is_imp, m) in enumerate(metrics_per):
        color = IMP_COLOR if is_imp else GEN_COLOR
        edge = IMP_EDGE if is_imp else GEN_EDGE
        if is_imp:
            label = "Impostor"
        else:
            g_idx += 1
            label = f"Genuine #{g_idx}"
        values = [m["dwell_mean"], m["total"], m["rhythm_cv"] * 100]
        positions = x - 0.4 + (i + 0.5) * width
        bars = ax.bar(positions, values, width, color=color,
                      edgecolor=edge, linewidth=1.0, label=label)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(values) * 0.015,
                    f"{v:.0f}", ha="center", va="bottom",
                    fontsize=9, color=edge, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_metrics)
    ax.set_ylabel("Value")
    ax.set_title(
        "Summary metrics across 4 attempts — genuine cluster, impostor diverges",
        loc="left", fontweight="bold"
    )
    ax.legend(loc="upper right", framealpha=0.9, ncol=n_att)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_summary_metrics.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 05_summary_metrics.png")


# ─── Figures 6–9: extraction pipeline (4 stages, separate PNGs) ─────────────

def _pull_db_features(email):
    try:
        from sqlalchemy.exc import OperationalError
        from database.db import SessionLocal, engine
        from database.models import User, KeystrokeTemplate
    except Exception as e:
        print(f"  [db] unavailable: {e}")
        return None
    keys = [
        "dwell_mean", "dwell_std", "dwell_median", "dwell_min", "dwell_max",
        "flight_mean", "flight_std", "flight_median",
        "p2p_mean", "p2p_std", "r2r_mean", "r2r_std",
        "typing_speed_cpm", "typing_duration",
        "rhythm_mean", "rhythm_std", "rhythm_cv",
        "pause_count", "pause_mean",
        "backspace_ratio", "backspace_count",
        "hand_alternation_ratio", "same_hand_sequence_mean",
        "finger_transition_ratio",
        "seek_time_mean", "seek_time_count",
        "shift_lag_mean", "shift_lag_std", "shift_lag_count",
    ]
    for attempt in range(3):
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.username == email).first()
            if not user:
                return None
            tpl = (db.query(KeystrokeTemplate)
                     .filter(KeystrokeTemplate.user_id == user.id)
                     .order_by(KeystrokeTemplate.id.desc()).first())
            if not tpl:
                return None
            return {k: getattr(tpl, k, None) for k in keys}
        except OperationalError:
            engine.dispose()
        finally:
            db.close()
    return None


def plot_extraction_stages(genuine_record, db_features):
    pairs = pair_press_release(genuine_record["events"])
    if not pairs:
        return
    t0 = pairs[0][1]
    pairs = [(k, p - t0, r - t0) for k, p, r in pairs]
    n = len(pairs)
    x_max = max(r for _, _, r in pairs) * 1.04

    # Stage 1 — RAW events
    fig, ax = plt.subplots(figsize=(15, 4))
    for k, p, r in pairs:
        ax.plot(p, 0, marker="v", color=GREEN, markersize=11,
                markeredgecolor=GREEN_E, markeredgewidth=1)
        ax.plot(r, 0, marker="^", color=IMP_COLOR, markersize=11,
                markeredgecolor=IMP_EDGE, markeredgewidth=1)
        label = "␣" if k == " " else k
        ax.text(p, 0.18, label, ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=GREEN_E)
    ax.set_ylim(-0.5, 0.6)
    ax.set_yticks([])
    ax.set_xlim(0, x_max)
    ax.set_xlabel("Time (ms)")
    ax.set_title(
        f'STAGE 1 — RAW: {len(genuine_record["events"])} keydown/keyup events captured by frontend',
        loc="left", fontweight="bold"
    )
    handles = [
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor=GREEN,
                   markeredgecolor=GREEN_E, markersize=11, label="keydown (press)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=IMP_COLOR,
                   markeredgecolor=IMP_EDGE, markersize=11, label="keyup (release)"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "06_extraction_stage1_raw.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 06_extraction_stage1_raw.png")

    # Stage 2 — PAIR
    fig, ax = plt.subplots(figsize=(15, max(5, 0.3 * n + 2)))
    for i, (k, p, r) in enumerate(pairs):
        ax.barh(i, r - p, left=p, height=0.65,
                color=GEN_COLOR, edgecolor=GEN_EDGE, linewidth=1.0)
        label = "␣" if k == " " else k
        ax.text(p + (r - p) / 2, i, label,
                ha="center", va="center", color="white",
                fontsize=9, fontweight="bold")
        ax.text(r + 6, i, f"{r - p:.0f}",
                ha="left", va="center", fontsize=8, color=GEN_EDGE)
    for i in range(n - 1):
        _, _, r_i = pairs[i]
        _, p_next, _ = pairs[i + 1]
        if p_next > r_i:
            ax.annotate("", xy=(p_next, i + 1), xytext=(r_i, i),
                        arrowprops=dict(arrowstyle="->", color=AMBER_E,
                                        lw=1.0, alpha=0.7))
            ax.text((r_i + p_next) / 2, i + 0.5, f"{p_next - r_i:.0f}",
                    fontsize=7.5, color=AMBER_E, ha="center", va="center",
                    style="italic")
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"#{i+1}" for i in range(n)])
    ax.set_ylabel("Keystroke #")
    ax.set_xlim(0, x_max)
    ax.invert_yaxis()
    ax.set_xlabel("Time (ms)")
    ax.set_title(
        "STAGE 2 — PAIR: each press matched with its release → dwell + flight intervals",
        loc="left", fontweight="bold"
    )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GEN_COLOR, label="dwell time (key held)"),
        plt.Line2D([0], [0], color=AMBER_E, lw=1.5, label="flight time (between keys)"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "07_extraction_stage2_pair.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 07_extraction_stage2_pair.png")

    # Stage 3 — AGGREGATE per-key
    fig, ax = plt.subplots(figsize=(13, 6))
    pk = per_key_dwells(pairs)
    keys_sorted = sorted(pk.keys(), key=lambda k: np.mean(pk[k]))
    means = [np.mean(pk[k]) for k in keys_sorted]
    stds = [np.std(pk[k]) if len(pk[k]) > 1 else 0 for k in keys_sorted]
    bars = ax.bar(range(len(keys_sorted)), means, yerr=stds,
                  color=GEN_COLOR, edgecolor=GEN_EDGE, linewidth=0.9,
                  capsize=4, error_kw=dict(ecolor=GEN_EDGE, lw=1))
    ax.set_xticks(range(len(keys_sorted)))
    ax.set_xticklabels(keys_sorted, fontsize=11)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5, f"{m:.0f}",
                ha="center", va="bottom", fontsize=8, color=GEN_EDGE)
    ax.set_ylabel("Per-key dwell mean (ms)")
    ax.set_title(
        "STAGE 3 — AGGREGATE: dwell times grouped per key   "
        "(plus per-digraph DD/DU/UD/UU timings)",
        loc="left", fontweight="bold"
    )
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "08_extraction_stage3_aggregate.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 08_extraction_stage3_aggregate.png")

    # Stage 4 — SUMMARISE (feature table)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.axis("off")
    f = db_features or {}
    rows = [
        ("dwell_mean / dwell_std",      f'{f.get("dwell_mean") or 0:.1f}  /  {f.get("dwell_std") or 0:.1f} ms'),
        ("flight_mean / flight_std",    f'{f.get("flight_mean") or 0:.1f}  /  {f.get("flight_std") or 0:.1f} ms'),
        ("p2p_mean (rhythm baseline)",  f'{f.get("p2p_mean") or 0:.1f} ms'),
        ("typing_speed_cpm",            f'{f.get("typing_speed_cpm") or 0:.0f} CPM'),
        ("rhythm_cv (consistency)",     f'{f.get("rhythm_cv") or 0:.3f}'),
        ("hand_alternation_ratio",      f'{(f.get("hand_alternation_ratio") or 0):.2%}'),
        ("seek_time_count (>120 ms)",   f'{int(f.get("seek_time_count") or 0)}'),
        ("backspace_ratio",             f'{(f.get("backspace_ratio") or 0):.2%}'),
        ("…  +  per-key & per-digraph",
            "key_dwell_map, digraph_dd/du/ud/uu, trigraph_map (JSON columns)"),
    ]
    cell_text = [[label, value] for label, value in rows]
    table = ax.table(cellText=cell_text,
                     colLabels=["Feature in keystroke_templates row", "Value"],
                     cellLoc="left", colLoc="left", loc="center",
                     colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.7)
    for (rr, cc), cell in table.get_celld().items():
        if rr == 0:
            cell.set_facecolor(GEN_EDGE)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#eff6ff" if rr % 2 else "white")
    ax.set_title(
        "STAGE 4 — SUMMARISE: ~37 numeric features form the row the RF scores",
        loc="left", pad=14, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "09_extraction_stage4_features.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 09_extraction_stage4_features.png")


# ─── Figure: combined keystroke pipeline (mirror of voice_pipeline.png) ─────

def plot_keystroke_pipeline(genuine_record, db_features, model_b_pkl):
    """Single figure with 3 stacked panels: RAW events -> PROCESSED dwell+flight
    -> OUTPUT 37-d feature vector heatmap. Mirrors voice_pipeline.png."""
    pairs = pair_press_release(genuine_record["events"])
    if not pairs:
        return
    t0 = pairs[0][1]
    pairs = [(k, p - t0, r - t0) for k, p, r in pairs]
    n = len(pairs)
    x_max = max(r for _, _, r in pairs) * 1.04

    # Build 37-d feature vector. Use DB template values for features that
    # exist; zero for missing ones.
    feat_names = []
    rf_importances = None
    if model_b_pkl and model_b_pkl.exists():
        import joblib
        md = joblib.load(model_b_pkl)
        feat_names = md.get("feature_names", [])
        rf = (md.get("pipeline") or {}).named_steps.get("rf") if md.get("pipeline") else None
        if rf is not None and hasattr(rf, "feature_importances_"):
            rf_importances = rf.feature_importances_
    if not feat_names or not db_features:
        # Fallback: derive what we can from raw events
        dwells = [r - p for _, p, r in pairs]
        presses = [p for _, p, _ in pairs]
        p2p = [presses[i+1] - presses[i] for i in range(len(presses)-1)]
        feat_names = feat_names or [
            "dwell_mean", "dwell_std", "flight_mean", "p2p_mean",
            "typing_speed_cpm", "rhythm_cv",
        ]
        derived = {
            "dwell_mean": float(np.mean(dwells)) if dwells else 0,
            "dwell_std":  float(np.std(dwells)) if dwells else 0,
            "p2p_mean":   float(np.mean(p2p)) if p2p else 0,
            "rhythm_cv":  float(np.std(p2p)/np.mean(p2p)) if p2p and np.mean(p2p)>0 else 0,
        }
        feature_values = np.array([float(derived.get(f, (db_features or {}).get(f) or 0))
                                    for f in feat_names])
    else:
        feature_values = np.array([float((db_features or {}).get(f) or 0)
                                    for f in feat_names])

    fig = plt.figure(figsize=(15, 13))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.9, 1.5, 1.6], hspace=0.5)

    # Panel 1: RAW — keydown/keyup scatter
    ax1 = fig.add_subplot(gs[0])
    for k, p, r in pairs:
        ax1.plot(p, 0, marker="v", color=GREEN, markersize=11,
                 markeredgecolor=GREEN_E, markeredgewidth=1)
        ax1.plot(r, 0, marker="^", color=IMP_COLOR, markersize=11,
                 markeredgecolor=IMP_EDGE, markeredgewidth=1)
        label = "␣" if k == " " else k
        ax1.text(p, 0.18, label, ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color=GREEN_E)
    ax1.set_ylim(-0.5, 0.6)
    ax1.set_yticks([])
    ax1.set_xlim(0, x_max * 1.18)  # extra room so the legend sits clear of markers
    ax1.set_xlabel("Time (ms)")
    ax1.set_title(
        f'Stage 1 — Raw event capture: {len(genuine_record["events"])} '
        f'keydown / keyup events for the challenge phrase "{genuine_record.get("phrase", "")}"',
        loc="left", fontweight="bold"
    )
    handles_1 = [
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor=GREEN,
                   markeredgecolor=GREEN_E, markersize=11, label="keydown (press)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=IMP_COLOR,
                   markeredgecolor=IMP_EDGE, markersize=11, label="keyup (release)"),
    ]
    ax1.legend(handles=handles_1, loc="center left",
               bbox_to_anchor=(1.005, 0.5), framealpha=0.95,
               borderaxespad=0., fontsize=10)

    # Panel 2: PROCESSED — dwell bars + flight arrows
    ax2 = fig.add_subplot(gs[1])
    for i, (k, p, r) in enumerate(pairs):
        ax2.barh(i, r - p, left=p, height=0.65,
                 color=GEN_COLOR, edgecolor=GEN_EDGE, linewidth=1.0)
        label = "␣" if k == " " else k
        ax2.text(p + (r - p) / 2, i, label,
                 ha="center", va="center", color="white",
                 fontsize=9, fontweight="bold")
    for i in range(n - 1):
        _, _, r_i = pairs[i]
        _, p_next, _ = pairs[i + 1]
        if p_next > r_i:
            ax2.annotate("", xy=(p_next, i + 1), xytext=(r_i, i),
                         arrowprops=dict(arrowstyle="->", color=AMBER_E,
                                         lw=1.0, alpha=0.7))
    ax2.set_yticks(range(n))
    ax2.set_yticklabels([f"#{i+1}" for i in range(n)])
    ax2.set_ylabel("Keystroke index")
    ax2.set_xlim(0, x_max * 1.18)
    ax2.invert_yaxis()
    ax2.set_xlabel("Time (ms)")
    ax2.set_title(
        "Stage 2 — Pre-processing: paired press / release events yield "
        "per-keystroke dwell durations and inter-keystroke flight intervals",
        loc="left", fontweight="bold"
    )
    handles_2 = [
        plt.Rectangle((0, 0), 1, 1, color=GEN_COLOR, label="dwell time"),
        plt.Line2D([0], [0], color=AMBER_E, lw=1.5, label="flight time"),
    ]
    ax2.legend(handles=handles_2, loc="center left",
               bbox_to_anchor=(1.005, 0.5), framealpha=0.95,
               borderaxespad=0., fontsize=10)

    # Panel 3: OUTPUT — only the features the RF and Profile Matcher actually
    # rely on (top-10 RF importances + Profile Matcher's core dwell/flight/
    # rhythm signals). Tagged so reviewers can see which model uses which.
    ax3 = fig.add_subplot(gs[2])
    feature_lookup = {n: float(feature_values[i]) for i, n in enumerate(feat_names)}

    # Derive features the DB doesn't store directly.
    p2p = feature_lookup.get("p2p_mean", 0.0)
    if not feature_lookup.get("typing_speed") and feature_lookup.get("typing_speed_cpm"):
        feature_lookup["typing_speed"] = feature_lookup["typing_speed_cpm"] / 60.0
    if p2p > 0:
        for src, dst in [
            ("dwell_mean",  "dwell_mean_norm"),
            ("dwell_std",   "dwell_std_norm"),
            ("flight_mean", "flight_mean_norm"),
            ("flight_std",  "flight_std_norm"),
            ("p2p_std",     "p2p_std_norm"),
            ("r2r_mean",    "r2r_mean_norm"),
            ("shift_lag_mean", "shift_lag_norm"),
        ]:
            if not feature_lookup.get(dst) and feature_lookup.get(src) is not None:
                feature_lookup[dst] = feature_lookup[src] / p2p

    # Profile Matcher's core aggregate features (per-key dwell is shown
    # separately in figures 10/11). RF top-10 comes from feature_importances_.
    PM_CORE = {
        "dwell_mean", "dwell_std", "dwell_median",
        "flight_mean", "flight_std",
        "p2p_mean", "rhythm_cv", "typing_speed_cpm",
    }
    if rf_importances is not None:
        order = np.argsort(rf_importances)[::-1]
        rf_top = [feat_names[i] for i in order[:10]]
    else:
        rf_top = list(PM_CORE)
    selected = list(dict.fromkeys(rf_top + sorted(PM_CORE)))[:12]

    bars_y, bars_x, bars_color, bars_label = [], [], [], []
    for i, n in enumerate(selected):
        if n not in feature_lookup:
            continue
        in_rf = n in rf_top
        in_pm = n in PM_CORE
        if in_rf and in_pm:
            color = "#a855f7"; tag = "RF + PM"
        elif in_rf:
            color = "#3b82f6"; tag = "RF"
        else:
            color = "#10b981"; tag = "PM"
        bars_y.append(i)
        bars_x.append(feature_lookup[n])
        bars_color.append(color)
        bars_label.append(f"{n}  [{tag}]")

    ax3.barh(bars_y, bars_x, color=bars_color,
             edgecolor="black", linewidth=0.5, height=0.75)
    if bars_x:
        max_v = max(bars_x) if max(bars_x) > 0 else 1.0
        for y, v in zip(bars_y, bars_x):
            ax3.text(v + max_v * 0.008, y, f"{v:.2f}",
                     va="center", ha="left", fontsize=10)

    ax3.set_yticks(bars_y)
    ax3.set_yticklabels(bars_label, fontsize=10)
    ax3.invert_yaxis()
    ax3.set_xlabel("Feature value (milliseconds unless ratio or characters per minute)")
    if bars_x:
        ax3.set_xlim(0, max(bars_x) * 1.20)  # room for value labels + legend
    ax3.set_title(
        "Stage 3 — Feature representation: phrase-independent inputs to the "
        "Random Forest classifier and Profile Matcher",
        loc="left", fontweight="bold"
    )
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color="#a855f7",
                      label="Used by both Random Forest and Profile Matcher"),
        plt.Rectangle((0, 0), 1, 1, color="#3b82f6",
                      label="Random Forest top-10 (Gini importance)"),
        plt.Rectangle((0, 0), 1, 1, color="#10b981",
                      label="Profile Matcher core aggregates"),
    ]
    ax3.legend(handles=legend_handles, loc="upper left",
               bbox_to_anchor=(1.005, 1.0), framealpha=0.95,
               borderaxespad=0., fontsize=10, title="Model usage")
    ax3.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "Figure X. Keystroke biometric pipeline: raw event capture, "
        "pre-processing, and feature representation",
        fontsize=16, fontweight="bold", y=0.995
    )
    plt.savefig(OUT_DIR / "keystroke_pipeline.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote keystroke_pipeline.png")


# ─── Figures 10–11: Profile Matcher per-key dwell + Z-score ─────────────────

def plot_profile_matcher(joined):
    per_attempt = []  # (label, idx, means_dict)
    g_idx = 0
    for j in joined:
        pairs = pair_press_release(j["raw"]["events"])
        if not pairs:
            continue
        t0 = pairs[0][1]
        pairs = [(k, p - t0, r - t0) for k, p, r in pairs]
        means = {k: float(np.mean(v)) for k, v in per_key_dwells(pairs).items()}
        if j["log"]["result"] == "denied":
            per_attempt.append(("impostor", None, means))
        else:
            g_idx += 1
            per_attempt.append(("genuine", g_idx, means))

    genuine_means_per_key = {}
    for label, _, means in per_attempt:
        if label != "genuine":
            continue
        for k, v in means.items():
            genuine_means_per_key.setdefault(k, []).append(v)
    keys_sorted = sorted(genuine_means_per_key.keys(),
                         key=lambda k: np.mean(genuine_means_per_key[k]))
    if not keys_sorted:
        return
    baseline_mean = {k: float(np.mean(v)) for k, v in genuine_means_per_key.items()}
    baseline_std = {k: float(np.std(v)) if len(v) > 1 else 0.0
                    for k, v in genuine_means_per_key.items()}

    # Figure 10 — grouped per-key dwell bars
    fig, ax = plt.subplots(figsize=(15, 6.5))
    n_att = len(per_attempt)
    x = np.arange(len(keys_sorted))
    width = 0.8 / n_att
    for i, (label, idx, means) in enumerate(per_attempt):
        is_imp = (label == "impostor")
        color = IMP_COLOR if is_imp else GEN_COLOR
        edge = IMP_EDGE if is_imp else GEN_EDGE
        values = [means.get(k, 0.0) for k in keys_sorted]
        positions = x - 0.4 + (i + 0.5) * width
        ax.bar(positions, values, width, color=color, edgecolor=edge,
               linewidth=0.8,
               label=("Impostor" if is_imp else f"Genuine #{idx}"))
    ax.set_xticks(x)
    ax.set_xticklabels(keys_sorted, fontsize=11)
    ax.set_ylabel("Per-key dwell time (ms)")
    ax.set_title(
        "Profile Matcher input — per-key dwell across attempts.  "
        "Genuine bars cluster per key; impostor diverges.",
        loc="left", fontweight="bold"
    )
    ax.legend(loc="upper left", framealpha=0.9, ncol=n_att)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "10_profile_matcher_per_key_dwell.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 10_profile_matcher_per_key_dwell.png")

    # Figure 11 — Z-score of impostor vs genuine baseline
    impostor_means = next((m for lbl, _, m in per_attempt if lbl == "impostor"), {})
    z_keys, z_scores = [], []
    for k in keys_sorted:
        if k not in impostor_means:
            continue
        mu = baseline_mean.get(k, 0.0)
        sd = baseline_std.get(k, 0.0)
        if sd < 1e-6:
            sd = max(mu * 0.10, 5.0)
        z_scores.append((impostor_means[k] - mu) / sd)
        z_keys.append(k)

    if z_keys:
        fig, ax = plt.subplots(figsize=(15, 6))
        bar_colors = [IMP_COLOR if abs(z) >= 2.0
                      else AMBER if abs(z) >= 1.0
                      else "#94a3b8" for z in z_scores]
        ax.bar(z_keys, z_scores, color=bar_colors,
               edgecolor="black", linewidth=0.8)
        ax.axhline(0, color="black", lw=0.6)
        ax.axhline(2, color=IMP_COLOR, lw=1.5, linestyle="--", alpha=0.7)
        ax.axhline(-2, color=IMP_COLOR, lw=1.5, linestyle="--", alpha=0.7)
        ax.text(len(z_keys) - 0.5, 2.1, "+2σ — Profile Matcher flags this key",
                ha="right", va="bottom", fontsize=10, color=IMP_EDGE,
                fontweight="bold")
        ax.text(len(z_keys) - 0.5, -2.1, "−2σ — Profile Matcher flags this key",
                ha="right", va="top", fontsize=10, color=IMP_EDGE,
                fontweight="bold")
        ax.set_ylabel("Z-score of impostor key vs genuine baseline")
        ax.set_xlabel("Key")
        flagged = sum(1 for z in z_scores if abs(z) >= 2.0)
        ax.set_title(
            f"Profile Matcher decision — {flagged}/{len(z_scores)} keys exceed ±2σ.  "
            "These are the keys the matcher scores against.",
            loc="left", fontweight="bold"
        )
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "11_profile_matcher_z_score.png",
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  wrote 11_profile_matcher_z_score.png")


# ─── Figure 15: side-by-side genuine vs impostor comparison ─────────────────

def _derive_features_from_pairs(pairs):
    """Compute aggregate keystroke features directly from a single attempt's
    paired press/release events. Mirrors the JS extractor for the subset of
    features that depend only on timing (no keyboard-layout maps)."""
    if not pairs:
        return {}
    dwells = [r - p for _, p, r in pairs]
    presses = [p for _, p, _ in pairs]
    releases = [r for _, _, r in pairs]
    p2p = [presses[i+1] - presses[i] for i in range(len(presses)-1)]
    r2r = [releases[i+1] - releases[i] for i in range(len(releases)-1)]
    flights = [presses[i+1] - releases[i] for i in range(len(presses)-1)
               if presses[i+1] >= releases[i]]
    duration_s = (releases[-1] - presses[0]) / 1000.0
    cpm = (len(pairs) / duration_s) * 60.0 if duration_s > 0 else 0.0
    p2p_mean = float(np.mean(p2p)) if p2p else 0.0
    p2p_std = float(np.std(p2p)) if p2p else 0.0
    return {
        "dwell_mean":       float(np.mean(dwells)),
        "dwell_std":        float(np.std(dwells)),
        "dwell_median":     float(np.median(dwells)),
        "flight_mean":      float(np.mean(flights)) if flights else 0.0,
        "flight_std":       float(np.std(flights))  if flights else 0.0,
        "flight_median":    float(np.median(flights)) if flights else 0.0,
        "p2p_mean":         p2p_mean,
        "p2p_std":          p2p_std,
        "rhythm_cv":        (p2p_std / p2p_mean) if p2p_mean > 0 else 0.0,
        "typing_speed_cpm": cpm,
        "typing_duration":  duration_s,
        "pause_count":      float(sum(1 for x in p2p if x > 500)),
    }


def plot_genuine_vs_impostor(joined):
    """Per-feature side-by-side bars. For each important feature we show the
    mean of the 3 genuine attempts (with std error bars) next to the impostor
    value. A divergence ratio annotation makes the gap explicit."""
    rows = []  # ("genuine"/"impostor", features_dict)
    for j in joined:
        pairs = pair_press_release(j["raw"]["events"])
        if not pairs:
            continue
        t0 = pairs[0][1]
        pairs = [(k, p - t0, r - t0) for k, p, r in pairs]
        feats = _derive_features_from_pairs(pairs)
        rows.append(("impostor" if j["log"]["result"] == "denied" else "genuine", feats))

    genuine_rows = [f for label, f in rows if label == "genuine"]
    impostor_row = next((f for label, f in rows if label == "impostor"), None)
    if not genuine_rows or impostor_row is None:
        print("  [comparison] missing genuine or impostor rows")
        return

    FEATURES = [
        ("dwell_mean",       "Dwell mean (ms)"),
        ("dwell_std",        "Dwell std (ms)"),
        ("dwell_median",     "Dwell median (ms)"),
        ("flight_mean",      "Flight mean (ms)"),
        ("flight_std",       "Flight std (ms)"),
        ("p2p_mean",         "Press-to-press mean (ms)"),
        ("rhythm_cv",        "Rhythm CV (×100)"),
        ("typing_speed_cpm", "Typing speed (CPM)"),
        ("typing_duration",  "Typing duration (s)"),
        ("pause_count",      "Pause count (>500 ms)"),
    ]

    labels, gen_means, gen_stds, imp_vals, ratios = [], [], [], [], []
    for key, display in FEATURES:
        gvals = [r.get(key, 0.0) for r in genuine_rows]
        ival = impostor_row.get(key, 0.0)
        if key == "rhythm_cv":
            gvals = [v * 100 for v in gvals]
            ival = ival * 100
        gmean = float(np.mean(gvals))
        gstd = float(np.std(gvals)) if len(gvals) > 1 else 0.0
        labels.append(display)
        gen_means.append(gmean)
        gen_stds.append(gstd)
        imp_vals.append(ival)
        ratios.append((ival / gmean) if gmean > 0 else 0.0)

    n = len(labels)
    fig, ax = plt.subplots(figsize=(15, 9))
    y = np.arange(n)
    h = 0.38

    bars_g = ax.barh(y - h/2, gen_means, h, xerr=gen_stds,
                     color=GEN_COLOR, edgecolor=GEN_EDGE, linewidth=1.0,
                     ecolor=GEN_EDGE, capsize=4,
                     label="Genuine — mean of 3 attempts (±σ)")
    bars_i = ax.barh(y + h/2, imp_vals, h,
                     color=IMP_COLOR, edgecolor=IMP_EDGE, linewidth=1.0,
                     label="Impostor — single attempt")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("Feature value")

    # Per-row value labels and divergence ratio
    max_val = max(max(gen_means), max(imp_vals)) if gen_means else 1.0
    pad = max_val * 0.012
    for i in range(n):
        ax.text(gen_means[i] + gen_stds[i] + pad, y[i] - h/2,
                f"{gen_means[i]:.1f}", va="center", ha="left",
                fontsize=9, color=GEN_EDGE)
        ax.text(imp_vals[i] + pad, y[i] + h/2,
                f"{imp_vals[i]:.1f}", va="center", ha="left",
                fontsize=9, color=IMP_EDGE)
        # Divergence annotation
        if gen_means[i] > 0:
            diff_pct = (imp_vals[i] - gen_means[i]) / gen_means[i] * 100
            sigma_dist = ((imp_vals[i] - gen_means[i]) / gen_stds[i]) if gen_stds[i] > 0 else float("inf")
            sigma_str = "∞" if sigma_dist == float("inf") else f"{sigma_dist:+.1f}σ"
            note = f"{diff_pct:+.0f}%   ({sigma_str})"
            color = IMP_EDGE if abs(sigma_dist) >= 2 and sigma_dist != float("inf") else "#475569"
            color = IMP_EDGE if sigma_dist == float("inf") else color
            ax.text(max_val * 1.18, y[i], note,
                    va="center", ha="left", fontsize=9.5,
                    color=color, fontweight="bold")

    ax.text(max_val * 1.18, -0.85, "Δ vs genuine baseline",
            ha="left", va="bottom", fontsize=10, fontweight="bold",
            color="#1e293b")
    ax.set_xlim(0, max_val * 1.40)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    ax.set_title(
        "Figure X. Per-feature comparison of three genuine login attempts "
        "and one impostor attempt for the same user.\n"
        "Bars give measured values; annotations report the impostor's "
        "deviation in percent and standard deviations from the genuine mean.",
        loc="left", fontweight="bold", fontsize=13
    )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "15_genuine_vs_impostor_comparison.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 15_genuine_vs_impostor_comparison.png")


# ─── Figure 12: Mahalanobis decision ────────────────────────────────────────

def plot_mahalanobis(joined):
    labels, scores, is_imps = [], [], []
    g_idx = 0
    for j in joined:
        s = j["log"]["data"].get("mah_score", 0.0)
        if j["log"]["result"] == "denied":
            labels.append("Impostor")
            is_imps.append(True)
        else:
            g_idx += 1
            labels.append(f"Genuine #{g_idx}")
            is_imps.append(False)
        scores.append(float(s))

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = [IMP_COLOR if i else GEN_COLOR for i in is_imps]
    edges = [IMP_EDGE if i else GEN_EDGE for i in is_imps]
    bars = ax.bar(labels, scores, color=colors, edgecolor=edges, linewidth=1.3)
    floor = 0.001  # Mahalanobis floor — anything ~0 is a hard reject
    ax.axhline(floor, color=AMBER, lw=2, linestyle="--",
               label=f"Mahalanobis floor (impostor < {floor})")
    ax.set_ylabel("Mahalanobis score (higher = closer to genuine profile)")
    ax.set_yscale("log")
    ax.set_ylim(1e-15, 2.0)
    for bar, v in zip(bars, scores):
        # display label: show actual value, even tiny
        txt = f"{v:.3f}" if v >= 0.001 else f"{v:.2e}"
        ax.text(bar.get_x() + bar.get_width() / 2,
                max(v, 1e-14) * 1.5, txt,
                ha="center", va="bottom", fontsize=11, fontweight="bold",
                color=bar.get_edgecolor())
    ax.set_title(
        "Mahalanobis floor breach — how the impostor was hard-rejected.\n"
        "Genuine attempts sit at ~0.7; impostor collapses to ~10⁻¹³ → instant deny.",
        loc="left", fontweight="bold"
    )
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "12_mahalanobis_decision.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 12_mahalanobis_decision.png")


# ─── Figure 13: RF feature importances ──────────────────────────────────────

def plot_rf_feature_importance():
    pkl = MODELS_DIR / f"{SAFE}_keystroke_rf_pi.pkl"
    if not pkl.exists():
        print(f"  [rf] no Model B at {pkl.name}")
        return
    import joblib
    md = joblib.load(pkl)
    pipe = md.get("pipeline")
    feat_names = md.get("feature_names", [])
    rf = pipe.named_steps.get("rf") if pipe else None
    if rf is None or not hasattr(rf, "feature_importances_"):
        print("  [rf] no feature_importances_")
        return
    importances = rf.feature_importances_
    top_n = 12
    order = np.argsort(importances)[::-1][:top_n]
    top_feats = [feat_names[i] for i in order]
    top_imp = importances[order]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(range(top_n), top_imp[::-1],
            color="#6366f1", edgecolor="#312e81", linewidth=0.9)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_feats[::-1], fontsize=11)
    ax.set_xlabel("Relative importance (Gini)")
    ax.set_title(
        f"Top {top_n} features the RF (phrase-independent) relies on for Jessica",
        loc="left", fontweight="bold"
    )
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "13_rf_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 13_rf_feature_importance.png")


# ─── Figure 14: RF probability decision ─────────────────────────────────────

def plot_rf_probability(joined):
    labels, scores, is_imps = [], [], []
    g_idx = 0
    for j in joined:
        rfp = j["log"]["data"].get("rf_pi_score", 0.0)
        if j["log"]["result"] == "denied":
            labels.append("Impostor")
            is_imps.append(True)
        else:
            g_idx += 1
            labels.append(f"Genuine #{g_idx}")
            is_imps.append(False)
        scores.append(float(rfp))

    fig, ax = plt.subplots(figsize=(11, 6.5))
    colors = [IMP_COLOR if i else GEN_COLOR for i in is_imps]
    edges = [IMP_EDGE if i else GEN_EDGE for i in is_imps]
    bars = ax.bar(labels, scores, color=colors, edgecolor=edges, linewidth=1.3)
    threshold = 0.50
    ax.axhline(threshold, color=AMBER, lw=2, linestyle="--",
               label=f"Decision threshold = {threshold:.2f}")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("RF probability of 'genuine'")
    for bar, v in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                f"{v:.3f}", ha="center", va="bottom",
                fontsize=12, fontweight="bold",
                color=bar.get_edgecolor())
    ax.set_title(
        "RF decision — live-logged probability per attempt.\n"
        "Genuine ≈0.95–0.99; impostor 0.038 → far below threshold, RF would also reject.",
        loc="left", fontweight="bold"
    )
    ax.legend(loc="center right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "14_rf_probability_decision.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote 14_rf_probability_decision.png")


# ─── Summary + JSON dumps ───────────────────────────────────────────────────

def write_artifacts(joined, db_features):
    # raw events for each attempt
    for i, j in enumerate(joined, start=1):
        is_imp = j["log"]["result"] == "denied"
        name = "impostor" if is_imp else f"genuine_{i}"
        (OUT_DIR / f"raw_{name}.json").write_text(
            json.dumps(j["raw"], indent=2), encoding="utf-8"
        )
    # decision table
    decisions = [{
        "raw_ts": j["raw"]["ts"],
        "log_ts": j["log"]["ts"].isoformat(),
        "result": j["log"]["result"],
        "model_b_rf_pi": j["log"]["data"].get("rf_pi_score"),
        "model_a_rf":    j["log"]["data"].get("rf_score"),
        "mahalanobis":   j["log"]["data"].get("mah_score"),
        "score_final":   j["log"]["data"].get("score"),
        "threshold":     j["log"]["data"].get("threshold"),
        "hard_reject":   j["log"]["data"].get("hard_reject"),
        "reject_reason": j["log"]["data"].get("reject_reason"),
    } for j in joined]
    (OUT_DIR / "decision.json").write_text(
        json.dumps(decisions, indent=2), encoding="utf-8"
    )
    if db_features:
        (OUT_DIR / "keystroke_features.json").write_text(
            json.dumps(db_features, indent=2, default=str), encoding="utf-8"
        )

    md = f"""# Jessica thesis sample — separated PNGs

User: `{EMAIL}`
Generated: 2026-05-07
Source data: 4 auth-stage attempts (3 granted + 1 denied) on 2026-05-07.

## Live-logged scores (auth_events.log)

| Attempt | Time (PHT) | Model A (rf) | Model B (rf_pi) | Mahalanobis | Result |
|---|---|---|---|---|---|
"""
    g = 0
    for j in joined:
        d = j["log"]["data"]
        is_imp = j["log"]["result"] == "denied"
        if is_imp:
            tag = "**Impostor**"
        else:
            g += 1
            tag = f"Genuine #{g}"
        md += (f"| {tag} | {j['log']['ts'].strftime('%H:%M:%S')} | "
               f"{d.get('rf_score', 0):.3f} | **{d.get('rf_pi_score', 0):.3f}** | "
               f"{d.get('mah_score', 0):.2e} | {j['log']['result']} |\n")
    md += """

## Figure index (slide order)

| # | File | Concept |
|---|------|---------|
| 1 | `01_raw_timeline_genuine_1.png` | Raw event timeline — genuine attempt #1 |
| 2 | `02_raw_timeline_genuine_2.png` | Raw event timeline — genuine attempt #2 |
| 3 | `03_raw_timeline_genuine_3.png` | Raw event timeline — genuine attempt #3 |
| 4 | `04_raw_timeline_impostor.png`  | Raw event timeline — impostor attempt |
| 5 | `05_summary_metrics.png` | Dwell μ / duration / rhythm CV across all 4 attempts |
| 6 | `06_extraction_stage1_raw.png` | Pipeline stage 1 — raw keydown/keyup events |
| 7 | `07_extraction_stage2_pair.png` | Pipeline stage 2 — pair into dwell + flight |
| 8 | `08_extraction_stage3_aggregate.png` | Pipeline stage 3 — per-key aggregates |
| 9 | `09_extraction_stage4_features.png` | Pipeline stage 4 — feature row stored in DB |
| 10 | `10_profile_matcher_per_key_dwell.png` | Profile Matcher input — per-key dwell across attempts |
| 11 | `11_profile_matcher_z_score.png` | Profile Matcher decision — impostor Z-score vs genuine baseline |
| 12 | `12_mahalanobis_decision.png` | Mahalanobis floor breach — how impostor was hard-rejected |
| 13 | `13_rf_feature_importance.png` | Top features Model B relies on for Jessica |
| 14 | `14_rf_probability_decision.png` | Final Model B probability per attempt vs 0.50 threshold |

## What caught the impostor

The live system rejected the impostor through TWO independent signals:

1. **Mahalanobis floor breach** (hard-reject path, fired first): impostor
   score collapsed to ~2 × 10⁻¹³ versus ~0.73–0.79 for genuine — the live
   keystroke vector was too far from the trained covariance.
2. **Model B probability** (would have rejected even without #1): 0.038 for
   the impostor versus 0.95–0.99 for genuine, both relative to the 0.50
   threshold.

Profile Matcher (per-key Z-score) shows the same divergence at the
individual-key level — many keys exceed ±2σ on the impostor row.
"""
    (OUT_DIR / "summary.md").write_text(md, encoding="utf-8")
    print("  wrote summary.md, decision.json, keystroke_features.json, raw_*.json")


# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    print(f"Exporting Jessica thesis sample → {OUT_DIR}")
    raw = load_raw_attempts()
    print(f"  loaded {len(raw)} raw auth-stage attempts")
    if len(raw) < 4:
        print("  ! expected at least 4 attempts")
    logs = load_keystroke_log_entries()
    print(f"  loaded {len(logs)} keystroke log entries from auth_events.log")
    joined = join_attempts_to_logs(raw[-4:], logs)
    print(f"  joined {len(joined)} attempts to log entries")
    if len(joined) != 4:
        print("  ! expected 4 joined attempts; aborting")
        return

    # Sort: genuines first by time, impostor last (already sorted by ts)
    g_idx = 0
    for j in joined:
        is_imp = j["log"]["result"] == "denied"
        rfp = j["log"]["data"].get("rf_pi_score", 0.0)
        if is_imp:
            plot_raw_timeline(j["raw"], "impostor", None, rfp,
                              "04_raw_timeline_impostor.png")
        else:
            g_idx += 1
            plot_raw_timeline(j["raw"], "genuine", g_idx, rfp,
                              f"0{g_idx}_raw_timeline_genuine_{g_idx}.png")

    plot_summary_metrics(joined)

    # Pick most recent granted attempt as the "genuine showcase" for the pipeline
    granted = [j for j in joined if j["log"]["result"] != "denied"]
    showcase = granted[-1]["raw"] if granted else joined[0]["raw"]
    db_features = _pull_db_features(EMAIL)
    plot_extraction_stages(showcase, db_features)
    plot_keystroke_pipeline(showcase, db_features,
                            MODELS_DIR / f"{SAFE}_keystroke_rf_pi.pkl")

    plot_profile_matcher(joined)
    plot_genuine_vs_impostor(joined)
    plot_mahalanobis(joined)
    plot_rf_feature_importance()
    plot_rf_probability(joined)
    write_artifacts(joined, db_features)
    print("Done.")


if __name__ == "__main__":
    main()
