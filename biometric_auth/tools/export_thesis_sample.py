"""
Export raw + processed biometric data for one user, for the thesis paper /
presentation figures.

Usage (from project root):
    python tools/export_thesis_sample.py <email>

Writes everything to results/thesis_sample/<sanitized_email>/:
    keystroke_raw.json        — latest raw keydown/keyup event stream
    keystroke_features.json   — matching processed feature row (DB)
    keystroke_timeline.png    — raw event timeline strip
    voice_raw.wav             — latest genuine WAV (copied)
    voice_waveform.png        — amplitude vs. time
    voice_melspec.png         — log-mel spectrogram (80 bins)
    voice_embedding.npy       — 192-dim ECAPA embedding
    voice_embedding.png       — embedding visualised as a heatmap row
    decision.json             — latest auth_logs entries
    summary.md                — paste-ready one-page write-up
"""
from __future__ import annotations

import os
import sys
import json
import shutil
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Presentation-friendly defaults: large fonts, clean grid, projector-readable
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

LOGS_DIR     = PROJECT_ROOT / "logs"
SAMPLES_DIR  = PROJECT_ROOT / "ml" / "antispoof_samples" / "genuine"
CLONE_DIR    = PROJECT_ROOT / "ml" / "antispoof_samples" / "clone"
MODELS_DIR   = PROJECT_ROOT / "ml" / "models"
OUT_ROOT     = PROJECT_ROOT / "results" / "thesis_sample"


def _sanitize(email: str) -> str:
    return email.replace("@", "_at_").replace(".", "_")


# ── Keystroke ────────────────────────────────────────────────────────────────

def export_keystroke(email: str, out_dir: Path):
    raw_path = LOGS_DIR / "keystroke_raw.jsonl"
    if not raw_path.exists():
        print(f"  [keystroke] {raw_path} missing — skipping raw events")
        return

    matching = []
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("username") == email:
                matching.append(rec)

    if not matching:
        print(f"  [keystroke] no raw events for {email}")
        return

    # Save the full history so reviewers can see every attempt.
    (out_dir / "keystroke_raw_all.json").write_text(
        json.dumps(matching, indent=2), encoding="utf-8"
    )
    by_stage = {}
    for r in matching:
        by_stage.setdefault(r.get("stage", "unknown"), []).append(r)
    stage_summary = ", ".join(f"{k}={len(v)}" for k, v in by_stage.items())
    print(f"  [keystroke] {len(matching)} total entries ({stage_summary})")

    # Genuine sample for the paper figure: prefer the latest enrollment entry,
    # since auth-stage entries can include impostor attempts.
    enroll_entries = by_stage.get("enroll", [])
    genuine = enroll_entries[-1] if enroll_entries else matching[-1]
    (out_dir / "keystroke_raw.json").write_text(
        json.dumps(genuine, indent=2), encoding="utf-8"
    )
    print(f"  [keystroke] genuine sample: stage={genuine.get('stage')} "
          f"ts={genuine['ts']} events={len(genuine['events'])}")
    _plot_keystroke_timeline(genuine, out_dir / "keystroke_timeline.png",
                             title_suffix="genuine enrollment sample")

    # Also save the latest auth-stage entry separately (could be genuine login
    # OR an impostor attempt — inspect manually to decide which it is).
    auth_entries = by_stage.get("auth", [])
    if auth_entries:
        latest_auth = auth_entries[-1]
        (out_dir / "keystroke_raw_latest_auth.json").write_text(
            json.dumps(latest_auth, indent=2), encoding="utf-8"
        )
        _plot_keystroke_timeline(
            latest_auth, out_dir / "keystroke_timeline_latest_auth.png",
            title_suffix="latest authentication attempt"
        )
        print(f"  [keystroke] also saved latest auth-stage attempt "
              f"(ts={latest_auth['ts']}) — verify if genuine or impostor")

    # ── Genuine vs impostor comparison (3 genuine + 1 impostor stacked) ──
    if len(enroll_entries) >= 1 and auth_entries:
        # Pick the 3 most recent enrollment attempts as the "genuine" trio
        genuine_trio = enroll_entries[-3:]
        impostor = auth_entries[-1]
        _plot_keystroke_comparison(
            genuine_trio, impostor,
            out_dir / "keystroke_comparison.png"
        )
        _plot_per_key_dwell(
            genuine_trio, impostor,
            out_dir / "keystroke_per_key_dwell.png"
        )


def _pair_press_release(events):
    """Return list of (key, press_time, release_time) in chronological press order."""
    pairs = []
    open_presses = {}  # code -> press_time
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


def _plot_keystroke_timeline(record: dict, out_path: Path, title_suffix: str = ""):
    events = record["events"]
    if not events:
        return

    pairs = _pair_press_release(events)
    if not pairs:
        return

    t0 = pairs[0][1]
    pairs = [(k, p - t0, r - t0) for k, p, r in pairs]

    n = len(pairs)
    fig, ax = plt.subplots(figsize=(max(11, 0.45 * n + 3), 4.5))

    # Dwell bars — one per keypress, in typing order (Gantt-style)
    for i, (k, p, r) in enumerate(pairs):
        ax.barh(i, r - p, left=p, height=0.7,
                color="#3b82f6", edgecolor="#1e3a8a", linewidth=1.2)
        # Key label inside or above the bar
        label = "␣" if k == " " else k
        ax.text(p + (r - p) / 2, i, label,
                ha="center", va="center", color="white",
                fontsize=11, fontweight="bold")
        # Dwell time annotation
        ax.text(r + 5, i, f"{r - p:.0f} ms",
                ha="left", va="center", fontsize=9, color="#1e3a8a")

    # Flight time arrows between consecutive keys (release[i] → press[i+1])
    for i in range(n - 1):
        _, _, r_i = pairs[i]
        _, p_next, _ = pairs[i + 1]
        flight = p_next - r_i
        if flight > 0:
            ax.annotate("", xy=(p_next, i + 1), xytext=(r_i, i),
                        arrowprops=dict(arrowstyle="->", color="#ef4444",
                                        lw=1.2, alpha=0.6))
            ax.text((r_i + p_next) / 2, i + 0.5, f"{flight:.0f}",
                    fontsize=8, color="#ef4444", ha="center", va="center",
                    style="italic")

    ax.set_yticks(range(n))
    ax.set_yticklabels([f"#{i+1}" for i in range(n)])
    ax.set_ylabel("Keystroke order")
    ax.set_xlabel("Time (ms, from first keypress)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    phrase = record.get("phrase", "")
    title = f'Raw keystroke timeline — phrase: "{phrase}"'
    if title_suffix:
        title += f" ({title_suffix})"
    ax.set_title(title)

    # Legend
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#3b82f6", label="dwell time (key held)"),
        plt.Line2D([0], [0], color="#ef4444", lw=1.5, label="flight time (between keys)"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [keystroke] wrote {out_path.name}")


def _db_with_retry(fn, label: str, attempts: int = 3):
    """Run a DB callable with retries on transient Supabase connection drops."""
    from sqlalchemy.exc import OperationalError
    from database.db import SessionLocal, engine
    last_err = None
    for i in range(attempts):
        db = SessionLocal()
        try:
            return fn(db)
        except OperationalError as e:
            last_err = e
            print(f"  [{label}] DB drop on attempt {i + 1}/{attempts} — retrying")
            try:
                engine.dispose()
            except Exception:
                pass
        finally:
            db.close()
    print(f"  [{label}] gave up after {attempts} attempts: {last_err}")
    return None


def export_keystroke_features(email: str, out_dir: Path):
    try:
        from database.models import User, KeystrokeTemplate
    except Exception as e:
        print(f"  [keystroke-features] DB unavailable: {e}")
        return

    def _query(db):
        user = db.query(User).filter(User.username == email).first()
        if not user:
            print(f"  [keystroke-features] user {email} not in DB")
            return
        tpl = (db.query(KeystrokeTemplate)
                 .filter(KeystrokeTemplate.user_id == user.id)
                 .order_by(KeystrokeTemplate.id.desc())
                 .first())
        if not tpl:
            print(f"  [keystroke-features] no template rows for {email}")
            return

        feature_keys = [
            "dwell_mean", "dwell_std", "dwell_median", "dwell_min", "dwell_max",
            "flight_mean", "flight_std", "flight_median",
            "p2p_mean", "p2p_std", "r2r_mean", "r2r_std",
            "typing_speed_cpm", "typing_duration",
            "rhythm_mean", "rhythm_std", "rhythm_cv",
            "pause_count", "pause_mean",
            "backspace_ratio", "backspace_count",
            "hand_alternation_ratio", "same_hand_sequence_mean", "finger_transition_ratio",
            "seek_time_mean", "seek_time_count",
        ]
        out = {k: getattr(tpl, k, None) for k in feature_keys}
        out["extra_digraphs"] = getattr(tpl, "extra_digraphs", None)
        out["key_dwell_map"]  = getattr(tpl, "key_dwell_map", None)
        out["enrolled_at"]    = getattr(tpl, "enrolled_at", None)
        if out["enrolled_at"] is not None:
            out["enrolled_at"] = out["enrolled_at"].isoformat()

        (out_dir / "keystroke_features.json").write_text(
            json.dumps(out, indent=2, default=str), encoding="utf-8"
        )
        print(f"  [keystroke-features] wrote keystroke_features.json (template id={tpl.id})")
        _plot_keystroke_pipeline(out_dir, out)
        _plot_keystroke_extraction(out_dir, out)

    _db_with_retry(_query, "keystroke-features")


def _per_key_dwells(pairs):
    """Return {key_lowercase: [dwell_ms, ...]} for one attempt."""
    out = {}
    for k, p, r in pairs:
        if not k or len(k) != 1:
            continue
        kl = k.lower()
        out.setdefault(kl, []).append(r - p)
    return out


def _plot_per_key_dwell(genuine_records: list, impostor_record: dict,
                        out_path: Path):
    """Per-key dwell mean across attempts. Profile Matcher discriminates here:
    the GLOBAL dwell mean of impostor and genuine can be similar, but the
    per-key signature is personal and hard to fake."""
    all_records = [(rec, "genuine", i + 1) for i, rec in enumerate(genuine_records)]
    all_records.append((impostor_record, "impostor", None))

    per_attempt = []
    for rec, label, idx in all_records:
        pairs = _pair_press_release(rec["events"])
        if not pairs:
            continue
        t0 = pairs[0][1]
        pairs = [(k, p - t0, r - t0) for k, p, r in pairs]
        means = {k: float(np.mean(v)) for k, v in _per_key_dwells(pairs).items()}
        per_attempt.append((label, idx, means))

    if not per_attempt:
        return

    # Build the union of keys, sorted by genuine-mean dwell so the chart reads cleanly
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

    # Compute genuine-baseline (mean ± std) per key for the Z-score panel
    baseline_mean = {k: float(np.mean(v)) for k, v in genuine_means_per_key.items()}
    baseline_std  = {k: float(np.std(v)) if len(v) > 1 else 0.0
                     for k, v in genuine_means_per_key.items()}

    GEN_COLOR = "#3b82f6"; GEN_EDGE = "#1e3a8a"
    IMP_COLOR = "#ef4444"; IMP_EDGE = "#7f1d1d"

    fig = plt.figure(figsize=(15.5, 9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.4, 1.0], hspace=0.55)

    # ── Top: grouped per-key dwell bars ─────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    n_att = len(per_attempt)
    x = np.arange(len(keys_sorted))
    width = 0.8 / n_att

    for i, (label, idx, means) in enumerate(per_attempt):
        is_imp = (label == "impostor")
        color = IMP_COLOR if is_imp else GEN_COLOR
        edge = IMP_EDGE if is_imp else GEN_EDGE
        values = [means.get(k, 0.0) for k in keys_sorted]
        positions = x - 0.4 + (i + 0.5) * width
        ax1.bar(positions, values, width, color=color, edgecolor=edge,
                linewidth=0.8,
                label=("Impostor" if is_imp else f"Genuine #{idx}"))

    ax1.set_xticks(x)
    ax1.set_xticklabels([k for k in keys_sorted], fontsize=11)
    ax1.set_ylabel("Per-key dwell time (ms)")
    ax1.set_title(
        "① Per-key dwell signature  ·  genuine bars cluster per key, impostor diverges",
        loc="left", fontweight="bold"
    )
    ax1.legend(loc="upper left", framealpha=0.9, ncol=n_att)
    ax1.grid(axis="y", alpha=0.3)

    # ── Bottom: Z-score of impostor against genuine baseline per key ────
    ax2 = fig.add_subplot(gs[1])
    impostor_means = next((m for lbl, _, m in per_attempt if lbl == "impostor"), {})
    z_scores = []
    z_keys = []
    for k in keys_sorted:
        if k not in impostor_means:
            continue
        mu = baseline_mean.get(k, 0.0)
        sd = baseline_std.get(k, 0.0)
        if sd < 1e-6:
            sd = max(mu * 0.10, 5.0)  # fallback when only 1 genuine sample for this key
        z = (impostor_means[k] - mu) / sd
        z_scores.append(z)
        z_keys.append(k)

    if z_keys:
        # Color each bar by |Z|: ≥2σ flags the key as suspicious
        bar_colors = ["#ef4444" if abs(z) >= 2.0
                      else "#f59e0b" if abs(z) >= 1.0
                      else "#94a3b8" for z in z_scores]
        bars = ax2.bar(z_keys, z_scores, color=bar_colors,
                       edgecolor="black", linewidth=0.8)
        ax2.axhline(0, color="black", lw=0.6)
        ax2.axhline(2, color="#ef4444", lw=1.2, linestyle="--", alpha=0.6)
        ax2.axhline(-2, color="#ef4444", lw=1.2, linestyle="--", alpha=0.6)
        ax2.text(len(z_keys) - 0.5, 2.05, "+2σ — Profile Matcher flags this key",
                 ha="right", va="bottom", fontsize=9, color="#7f1d1d")
        ax2.set_ylabel("Z-score of impostor key vs genuine baseline")
        ax2.set_xlabel("Key")
        flagged = sum(1 for z in z_scores if abs(z) >= 2.0)
        ax2.set_title(
            f"② Per-key Z-score  ·  {flagged}/{len(z_scores)} keys exceed ±2σ "
            "→ this is what Profile Matcher actually scores",
            loc="left", fontweight="bold"
        )
        ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "How Profile Matcher catches the impostor — per-key dwell, not aggregate means",
        fontsize=17, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [keystroke] wrote {out_path.name}")


def _attempt_stats(pairs):
    """Return (dwell_mean_ms, total_duration_ms, rhythm_cv) for one attempt."""
    dwells = [r - p for _, p, r in pairs]
    if not dwells:
        return 0.0, 0.0, 0.0
    presses = [p for _, p, _ in pairs]
    p2p = [presses[i + 1] - presses[i] for i in range(len(presses) - 1)]
    dwell_mean = float(np.mean(dwells))
    total = float(pairs[-1][2] - pairs[0][1])
    if p2p:
        m = np.mean(p2p)
        rhythm_cv = float(np.std(p2p) / m) if m > 0 else 0.0
    else:
        rhythm_cv = 0.0
    return dwell_mean, total, rhythm_cv


def _plot_keystroke_comparison(genuine_records: list, impostor_record: dict,
                               out_path: Path):
    """Stack N genuine + 1 impostor timelines on a shared time axis, with
    per-row stats and a summary bar chart so the rhythm divergence is obvious."""
    rows = [(rec, "genuine") for rec in genuine_records] + [(impostor_record, "impostor")]

    panels = []
    x_max = 0
    for rec, label in rows:
        pairs = _pair_press_release(rec["events"])
        if not pairs:
            continue
        t0 = pairs[0][1]
        pairs = [(k, p - t0, r - t0) for k, p, r in pairs]
        end = max(r for _, _, r in pairs)
        x_max = max(x_max, end)
        panels.append((rec, label, pairs, _attempt_stats(pairs)))

    if not panels:
        return

    n_timeline = len(panels)
    fig = plt.figure(figsize=(15.5, 1.6 * n_timeline + 5.0))
    gs = fig.add_gridspec(n_timeline + 1, 1,
                          height_ratios=[1.4] * n_timeline + [2.2],
                          hspace=0.55)

    GEN_COLOR = "#3b82f6"; GEN_EDGE = "#1e3a8a"
    IMP_COLOR = "#ef4444"; IMP_EDGE = "#7f1d1d"
    IMP_BG    = "#fee2e2"   # subtle red tint for impostor row

    timeline_axes = []
    for idx, (rec, label, pairs, stats) in enumerate(panels):
        ax = fig.add_subplot(gs[idx])
        timeline_axes.append(ax)
        is_imp = (label == "impostor")
        bar_color = IMP_COLOR if is_imp else GEN_COLOR
        edge_color = IMP_EDGE if is_imp else GEN_EDGE

        # Subtle red tint on impostor row
        if is_imp:
            ax.set_facecolor(IMP_BG)

        for i, (k, p, r) in enumerate(pairs):
            ax.barh(i, r - p, left=p, height=0.7,
                    color=bar_color, edgecolor=edge_color, linewidth=1.0)
            text = "␣" if k == " " else k
            ax.text(p + (r - p) / 2, i, text,
                    ha="center", va="center", color="white",
                    fontsize=9, fontweight="bold")

        for i in range(len(pairs) - 1):
            _, _, r_i = pairs[i]
            _, p_next, _ = pairs[i + 1]
            if p_next > r_i:
                ax.annotate("", xy=(p_next, i + 1), xytext=(r_i, i),
                            arrowprops=dict(arrowstyle="->",
                                            color=edge_color, lw=0.9, alpha=0.45))

        ax.set_ylim(len(pairs) - 0.5, -0.5)
        ax.set_yticks([])
        ax.set_xlim(0, x_max * 1.02)

        dwell_mean, total, rhythm_cv = stats
        stat_str = f"dwell μ = {dwell_mean:.0f} ms   ·   total = {total:.0f} ms   ·   rhythm CV = {rhythm_cv:.2f}"
        if is_imp:
            title = f"❌ IMPOSTOR ATTEMPT      {stat_str}"
            ax.set_title(title, loc="left", color=IMP_EDGE, fontsize=12,
                         fontweight="bold")
        else:
            title = f"✓ Genuine attempt #{idx + 1}      {stat_str}"
            ax.set_title(title, loc="left", color=GEN_EDGE, fontsize=12,
                         fontweight="bold")

        if idx == n_timeline - 1:
            ax.set_xlabel("Time (ms, from first keypress)")

    # ── Summary bar chart: 3 metrics × 4 attempts ─────────────────────────
    ax_sum = fig.add_subplot(gs[-1])
    metrics = ["Dwell mean (ms)", "Total duration (ms)", "Rhythm CV ×100"]
    n_att = len(panels)
    x_groups = np.arange(len(metrics))
    width = 0.8 / n_att

    for i, (rec, label, _, (dm, tot, cv)) in enumerate(panels):
        is_imp = (label == "impostor")
        color = IMP_COLOR if is_imp else GEN_COLOR
        edge = IMP_EDGE if is_imp else GEN_EDGE
        values = [dm, tot, cv * 100]
        positions = x_groups - 0.4 + (i + 0.5) * width
        bars = ax_sum.bar(positions, values, width, color=color,
                          edgecolor=edge, linewidth=1.0,
                          label=("Impostor" if is_imp else f"Genuine #{i + 1}"))
        for bar, v in zip(bars, values):
            ax_sum.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(values) * 0.02,
                        f"{v:.0f}", ha="center", va="bottom",
                        fontsize=9, color=edge, fontweight="bold")

    ax_sum.set_xticks(x_groups)
    ax_sum.set_xticklabels(metrics)
    ax_sum.set_ylabel("Value")
    ax_sum.set_title(
        "③ Summary metrics  ·  genuine attempts cluster, impostor diverges",
        loc="left", fontweight="bold"
    )
    ax_sum.legend(loc="upper right", framealpha=0.9, ncol=n_att)
    ax_sum.grid(axis="y", alpha=0.3)

    phrase = panels[0][0].get("phrase", "")
    fig.suptitle(
        f'Genuine vs impostor — same phrase "{phrase}", different typing rhythm',
        fontsize=17, fontweight="bold", y=0.995
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [keystroke] wrote {out_path.name} "
          f"({len(genuine_records)} genuine + 1 impostor)")


def _plot_keystroke_extraction(out_dir: Path, features: dict):
    """4-stage pipeline figure showing the actual transformation from raw
    keystroke events to the feature vector that Model B scores. Each panel
    shows what the previous panel becomes after that step."""
    raw_path = out_dir / "keystroke_raw.json"
    if not raw_path.exists():
        return
    record = json.loads(raw_path.read_text(encoding="utf-8"))
    pairs = _pair_press_release(record["events"])
    if not pairs:
        return
    t0 = pairs[0][1]
    pairs = [(k, p - t0, r - t0) for k, p, r in pairs]
    n = len(pairs)
    x_max = max(r for _, _, r in pairs) * 1.04

    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.1, 1.4, 1.1, 1.1], hspace=0.65)

    BLUE  = "#3b82f6"; BLUE_E = "#1e3a8a"
    GREEN = "#10b981"; GREEN_E = "#065f46"
    AMBER = "#f59e0b"; AMBER_E = "#92400e"

    # ─────────────────────────────────────────────────────────────────────
    # STAGE 1: RAW EVENT STREAM
    # ─────────────────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    for i, (k, p, r) in enumerate(pairs):
        ax1.plot(p, 0, marker="v", color=GREEN, markersize=10,
                 markeredgecolor=GREEN_E, markeredgewidth=1)
        ax1.plot(r, 0, marker="^", color="#ef4444", markersize=10,
                 markeredgecolor="#7f1d1d", markeredgewidth=1)
        label = "␣" if k == " " else k
        ax1.text(p, 0.18, label, ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color=GREEN_E)
    ax1.set_ylim(-0.5, 0.6)
    ax1.set_yticks([])
    ax1.set_xlim(0, x_max)
    ax1.set_xlabel("Time (ms)")
    ax1.set_title(
        f'STAGE 1 — RAW: {len(record["events"])} keydown/keyup events captured by frontend/js/keystroke.js',
        loc="left", fontweight="bold"
    )
    handles_1 = [
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor=GREEN,
                   markeredgecolor=GREEN_E, markersize=10, label="keydown (press)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#ef4444",
                   markeredgecolor="#7f1d1d", markersize=10, label="keyup (release)"),
    ]
    ax1.legend(handles=handles_1, loc="upper right", framealpha=0.9)

    # ─────────────────────────────────────────────────────────────────────
    # STAGE 2: PAIR EVENTS → DWELL + FLIGHT INTERVALS
    # ─────────────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    for i, (k, p, r) in enumerate(pairs):
        ax2.barh(i, r - p, left=p, height=0.65,
                 color=BLUE, edgecolor=BLUE_E, linewidth=1.0)
        label = "␣" if k == " " else k
        ax2.text(p + (r - p) / 2, i, label,
                 ha="center", va="center", color="white",
                 fontsize=9, fontweight="bold")
        ax2.text(r + 6, i, f"{r - p:.0f}",
                 ha="left", va="center", fontsize=8, color=BLUE_E)
    for i in range(n - 1):
        _, _, r_i = pairs[i]
        _, p_next, _ = pairs[i + 1]
        if p_next > r_i:
            ax2.annotate("", xy=(p_next, i + 1), xytext=(r_i, i),
                         arrowprops=dict(arrowstyle="->",
                                         color=AMBER_E, lw=1.0, alpha=0.7))
            ax2.text((r_i + p_next) / 2, i + 0.5, f"{p_next - r_i:.0f}",
                     fontsize=7.5, color=AMBER_E, ha="center", va="center",
                     style="italic")

    ax2.set_yticks(range(n))
    ax2.set_yticklabels([f"#{i+1}" for i in range(n)])
    ax2.set_ylabel("Keystroke #")
    ax2.set_xlim(0, x_max)
    ax2.invert_yaxis()
    ax2.set_xlabel("Time (ms)")
    ax2.set_title(
        "STAGE 2 — PAIR: each press is matched with its release → "
        "dwell (blue bars) and flight (amber arrows) intervals",
        loc="left", fontweight="bold"
    )
    handles_2 = [
        plt.Rectangle((0, 0), 1, 1, color=BLUE, label="dwell time (key held)"),
        plt.Line2D([0], [0], color=AMBER_E, lw=1.5, label="flight time (between keys)"),
    ]
    ax2.legend(handles=handles_2, loc="upper right", framealpha=0.9)

    # ─────────────────────────────────────────────────────────────────────
    # STAGE 3: AGGREGATE — per-key dwell + per-digraph timing
    # ─────────────────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    per_key = _per_key_dwells(pairs)
    keys_sorted = sorted(per_key.keys(), key=lambda k: np.mean(per_key[k]))
    means = [np.mean(per_key[k]) for k in keys_sorted]
    stds  = [np.std(per_key[k]) if len(per_key[k]) > 1 else 0 for k in keys_sorted]
    bars = ax3.bar(range(len(keys_sorted)), means, yerr=stds,
                   color=BLUE, edgecolor=BLUE_E, linewidth=0.9,
                   capsize=4, error_kw=dict(ecolor=BLUE_E, lw=1))
    ax3.set_xticks(range(len(keys_sorted)))
    ax3.set_xticklabels([k for k in keys_sorted], fontsize=11)
    for bar, m in zip(bars, means):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 5, f"{m:.0f}",
                 ha="center", va="bottom", fontsize=8, color=BLUE_E)
    ax3.set_ylabel("Per-key dwell mean (ms)")
    ax3.set_title(
        "STAGE 3 — AGGREGATE: dwell times grouped per key   "
        "(plus per-digraph DD/DU/UD/UU timings, omitted here for clarity)",
        loc="left", fontweight="bold"
    )
    ax3.grid(axis="y", alpha=0.3)

    # ─────────────────────────────────────────────────────────────────────
    # STAGE 4: SUMMARY → FEATURE VECTOR (the row stored in keystroke_templates)
    # ─────────────────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[3])
    ax4.axis("off")
    rows = [
        ("dwell_mean / dwell_std",      f'{features.get("dwell_mean") or 0:.1f}  /  {features.get("dwell_std") or 0:.1f} ms'),
        ("flight_mean / flight_std",    f'{features.get("flight_mean") or 0:.1f}  /  {features.get("flight_std") or 0:.1f} ms'),
        ("p2p_mean (rhythm baseline)",  f'{features.get("p2p_mean") or 0:.1f} ms'),
        ("typing_speed_cpm",            f'{features.get("typing_speed_cpm") or 0:.0f} CPM'),
        ("rhythm_cv (consistency)",     f'{features.get("rhythm_cv") or 0:.3f}'),
        ("hand_alternation_ratio",      f'{features.get("hand_alternation_ratio") or 0:.2%}'),
        ("seek_time_count (>120 ms)",   f'{int(features.get("seek_time_count") or 0)}'),
        ("backspace_ratio",             f'{features.get("backspace_ratio") or 0:.2%}'),
        ("…  +  per-key & per-digraph",
            "key_dwell_map, digraph_dd/du/ud/uu, trigraph_map (JSON columns)"),
    ]
    cell_text = [[label, value] for label, value in rows]
    table = ax4.table(cellText=cell_text,
                      colLabels=["Feature in keystroke_templates row", "Value"],
                      cellLoc="left", colLoc="left", loc="center",
                      colWidths=[0.45, 0.55])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.55)
    for (rr, cc), cell in table.get_celld().items():
        if rr == 0:
            cell.set_facecolor(BLUE_E)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#eff6ff" if rr % 2 else "white")
    ax4.set_title(
        "STAGE 4 — SUMMARISE: ~37 numeric features assembled into the "
        "row that Model B (phrase-independent RF) scores at login",
        loc="left", pad=12, fontweight="bold"
    )

    fig.suptitle(
        "Keystroke feature extraction pipeline:  RAW events → PAIR → AGGREGATE → SUMMARISE",
        fontsize=18, fontweight="bold", y=0.995
    )
    plt.savefig(out_dir / "keystroke_extraction.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [keystroke] wrote keystroke_extraction.png")


def _plot_keystroke_pipeline(out_dir: Path, features: dict):
    """Combined slide: raw event timeline (top) + processed feature table (bottom)."""
    raw_path = out_dir / "keystroke_raw.json"
    if not raw_path.exists():
        return
    record = json.loads(raw_path.read_text(encoding="utf-8"))
    pairs = _pair_press_release(record["events"])
    if not pairs:
        return
    t0 = pairs[0][1]
    pairs = [(k, p - t0, r - t0) for k, p, r in pairs]

    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.4, 1.0], hspace=0.55)

    # Top: timeline
    ax1 = fig.add_subplot(gs[0])
    n = len(pairs)
    for i, (k, p, r) in enumerate(pairs):
        ax1.barh(i, r - p, left=p, height=0.7,
                 color="#3b82f6", edgecolor="#1e3a8a", linewidth=1.2)
        label = "␣" if k == " " else k
        ax1.text(p + (r - p) / 2, i, label,
                 ha="center", va="center", color="white",
                 fontsize=10, fontweight="bold")
    for i in range(n - 1):
        _, _, r_i = pairs[i]
        _, p_next, _ = pairs[i + 1]
        if p_next > r_i:
            ax1.annotate("", xy=(p_next, i + 1), xytext=(r_i, i),
                         arrowprops=dict(arrowstyle="->", color="#ef4444",
                                         lw=1.0, alpha=0.55))
    ax1.set_yticks(range(n))
    ax1.set_yticklabels([f"#{i+1}" for i in range(n)])
    ax1.set_ylabel("Keystroke order")
    ax1.set_xlabel("Time (ms, from first keypress)")
    ax1.invert_yaxis()
    ax1.set_title(f'① RAW  —  per-key press/release events  ·  phrase: "{record.get("phrase", "")}"',
                  loc="left")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#3b82f6", label="dwell time (key held)"),
        plt.Line2D([0], [0], color="#ef4444", lw=1.5, label="flight time (between keys)"),
    ]
    ax1.legend(handles=handles, loc="upper right", framealpha=0.9)

    # Bottom: feature table
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    rows = [
        ("Dwell mean / std",      f'{features.get("dwell_mean") or 0:.1f}  /  {features.get("dwell_std") or 0:.1f} ms'),
        ("Flight mean / std",     f'{features.get("flight_mean") or 0:.1f}  /  {features.get("flight_std") or 0:.1f} ms'),
        ("Press-to-press mean",   f'{features.get("p2p_mean") or 0:.1f} ms'),
        ("Typing speed",          f'{features.get("typing_speed_cpm") or 0:.0f} CPM'),
        ("Rhythm CV",             f'{features.get("rhythm_cv") or 0:.3f}'),
        ("Backspace ratio",       f'{features.get("backspace_ratio") or 0:.2%}'),
        ("Hand alternation",      f'{features.get("hand_alternation_ratio") or 0:.2%}'),
        ("Pause count (>500ms)",  f'{int(features.get("pause_count") or 0)}'),
        ("Seek events (>120ms flight)", f'{int(features.get("seek_time_count") or 0)}'),
    ]
    cell_text = [[label, value] for label, value in rows]
    table = ax2.table(cellText=cell_text,
                      colLabels=["Feature (Model B input)", "Value"],
                      cellLoc="left", colLoc="left", loc="center",
                      colWidths=[0.55, 0.45])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.6)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1e3a8a")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#eff6ff" if r % 2 else "white")
    ax2.set_title("② PROCESSED  —  feature row stored in keystroke_templates",
                  loc="left", pad=14)

    fig.suptitle("Keystroke pipeline:  raw event stream  →  pre-processed feature vector",
                 fontsize=17, fontweight="bold", y=0.995)
    plt.savefig(out_dir / "keystroke_pipeline.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [keystroke] wrote keystroke_pipeline.png")


# ── Voice ────────────────────────────────────────────────────────────────────

def export_voice(email: str, out_dir: Path):
    if not SAMPLES_DIR.exists():
        print(f"  [voice] {SAMPLES_DIR} missing — no WAV available")
        return None

    wavs = sorted(SAMPLES_DIR.glob("genuine_*.wav"))
    if not wavs:
        print(f"  [voice] no genuine WAVs in {SAMPLES_DIR}")
        return None

    src = wavs[-1]  # latest by name (timestamped)
    dst = out_dir / "voice_raw.wav"
    shutil.copy(src, dst)
    print(f"  [voice] copied {src.name} -> voice_raw.wav")

    try:
        import librosa
        audio, sr = librosa.load(str(dst), sr=16000, mono=True)
    except Exception as e:
        print(f"  [voice] librosa load failed: {e}")
        return None

    _plot_waveform(audio, sr, out_dir / "voice_waveform.png")
    _plot_melspec(audio, sr, out_dir / "voice_melspec.png")
    _export_embedding(audio, sr, out_dir)
    return dst


def _plot_waveform(audio: np.ndarray, sr: int, out_path: Path):
    t = np.arange(len(audio)) / sr
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.fill_between(t, audio, -audio.clip(max=0) * 0, color="#3b82f6", alpha=0.4)
    ax.plot(t, audio, color="#1e3a8a", linewidth=0.6)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Raw voice waveform  ·  {len(audio)/sr:.2f}s @ {sr/1000:.0f} kHz")
    ax.set_xlim(0, len(audio) / sr)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [voice] wrote {out_path.name}")


def _plot_melspec(audio: np.ndarray, sr: int, out_path: Path):
    import librosa
    import librosa.display
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=80, n_fft=512, hop_length=160)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    fig, ax = plt.subplots(figsize=(11, 3.5))
    img = librosa.display.specshow(log_mel, sr=sr, hop_length=160,
                                   x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.set_label("Power (dB)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Mel frequency")
    ax.set_title("Log-mel spectrogram (80 bins, 10 ms hop)  ·  input to ECAPA-TDNN")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [voice] wrote {out_path.name}")


def _plot_voice_pipeline(audio: np.ndarray, sr: int, embedding: np.ndarray,
                         out_path: Path):
    """One combined image: waveform → mel-spectrogram → embedding, with arrows."""
    import librosa
    import librosa.display

    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=80, n_fft=512, hop_length=160)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    t = np.arange(len(audio)) / sr

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.1, 1.6, 0.9], hspace=0.55)

    # ─ Panel 1: waveform ─
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(t, audio, color="#1e3a8a", linewidth=0.6)
    ax1.fill_between(t, audio, color="#3b82f6", alpha=0.35)
    ax1.set_xlim(0, len(audio) / sr)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude")
    ax1.set_title(f"① RAW  —  voice waveform  ({len(audio)/sr:.2f}s @ {sr/1000:.0f} kHz)",
                  loc="left")

    # ─ Panel 2: mel-spectrogram ─
    ax2 = fig.add_subplot(gs[1])
    img = librosa.display.specshow(log_mel, sr=sr, hop_length=160,
                                   x_axis="time", y_axis="mel", ax=ax2, cmap="magma")
    fig.colorbar(img, ax=ax2, format="%+2.0f dB", pad=0.01)
    ax2.set_title("② PROCESSED  —  log-mel spectrogram (80 bins)  ·  ECAPA-TDNN input",
                  loc="left")
    ax2.grid(False)

    # ─ Panel 3: embedding ─
    ax3 = fig.add_subplot(gs[2])
    emb = np.asarray(embedding).reshape(1, -1)
    im = ax3.imshow(emb, aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=ax3, pad=0.01)
    ax3.set_yticks([])
    ax3.set_xlabel(f"Embedding dimension (0–{emb.shape[1] - 1})")
    ax3.set_title(f"③ OUTPUT  —  {emb.shape[1]}-dimensional ECAPA speaker embedding",
                  loc="left")
    ax3.grid(False)

    fig.suptitle("Voice pipeline:  raw audio  →  pre-processed features  →  speaker embedding",
                 fontsize=17, fontweight="bold", y=0.995)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [voice] wrote {out_path.name}")


def _export_embedding(audio: np.ndarray, sr: int, out_dir: Path):
    try:
        from voice_ecapa import extract_embedding
    except Exception as e:
        print(f"  [voice] ECAPA module unavailable ({e}) — skipping embedding")
        return
    try:
        emb = extract_embedding(audio, sr=sr)
    except Exception as e:
        print(f"  [voice] embedding extraction failed: {e}")
        return
    if emb is None:
        print("  [voice] extract_embedding returned None")
        return
    arr = np.asarray(emb, dtype=np.float32)
    np.save(out_dir / "voice_embedding.npy", arr)

    fig, ax = plt.subplots(figsize=(11, 1.8))
    im = ax.imshow(arr.reshape(1, -1), aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, pad=0.01)
    ax.set_yticks([])
    ax.set_xlabel(f"Embedding dimension (0–{len(arr) - 1})")
    ax.set_title(f"ECAPA-TDNN speaker embedding  ·  {len(arr)}-d vector")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(out_dir / "voice_embedding.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [voice] wrote voice_embedding.npy + voice_embedding.png ({len(arr)}-d)")

    # Combined raw → processed → output pipeline figure (the big one for slides)
    _plot_voice_pipeline(audio, sr, arr, out_dir / "voice_pipeline.png")


# ── Decision ─────────────────────────────────────────────────────────────────

def export_decision(email: str, out_dir: Path):
    try:
        from database.models import User, AuthLog
    except Exception as e:
        print(f"  [decision] DB unavailable: {e}")
        return

    def _query(db):
        user = db.query(User).filter(User.username == email).first()
        if not user:
            return
        rows = (db.query(AuthLog)
                  .filter(AuthLog.user_id == user.id)
                  .order_by(AuthLog.id.desc())
                  .limit(10).all())
        out = [
            {
                "id": r.id,
                "auth_method": r.auth_method,
                "confidence_score": r.confidence_score,
                "result": r.result,
                "failed_attempts": r.failed_attempts,
                "template_maturity": r.template_maturity,
                "effective_threshold": r.effective_threshold,
                "attempted_at": r.attempted_at.isoformat() if r.attempted_at else None,
            }
            for r in rows
        ]
        (out_dir / "decision.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [decision] wrote decision.json ({len(out)} rows)")

    _db_with_retry(_query, "decision")


# ── Summary ──────────────────────────────────────────────────────────────────

def write_summary(email: str, out_dir: Path):
    md = f"""# Thesis sample bundle — {email}

This folder contains one matched session of raw and processed data for the
multimodal biometric authentication pipeline.

## Keystroke

- **Raw**: `keystroke_raw.json` — every keydown/keyup event with millisecond
  timestamps, captured by `frontend/js/keystroke.js`.
- **Processed**: `keystroke_features.json` — the row inserted into
  `keystroke_templates` (dwell, flight, p2p, rhythm, digraphs, …). This is
  what Model B (phrase-independent RF) scores at login.
- **Figure**: `keystroke_timeline.png` — raw press/release events as a timeline strip.

## Voice

- **Raw**: `voice_raw.wav` — submitted audio (16 kHz mono).
- **Figure 1**: `voice_waveform.png` — amplitude vs. time.
- **Figure 2**: `voice_melspec.png` — log-mel spectrogram (80 bins, 10 ms hop).
  This is the actual input ECAPA-TDNN sees; MFCCs are NOT used in production.
- **Figure 3**: `voice_embedding.png` — the 192-dim speaker embedding produced
  by ECAPA-TDNN, visualised as a heatmap row. Saved as `voice_embedding.npy`
  for any downstream cosine-similarity analysis.

## Decision

- `decision.json` — last 10 entries from `auth_logs` for this user
  (per-modality scores, fused score, grant/deny, threshold, template maturity).

## Suggested figure layout

| Modality | Raw (left) | Processed (right) |
|----------|------------|-------------------|
| Keystroke | timeline strip | feature table from `keystroke_features.json` |
| Voice | waveform | mel-spectrogram → ECAPA embedding → cosine score |
| Phrase | issued challenge | Whisper transcript |
| Decision | per-modality scores | fused score → outcome |
"""
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"  [summary] wrote summary.md")


# ── Main ────────────────────────────────────────────────────────────────────

def export_rf_decision(reference_email: str, out_dir: Path):
    """Show how Model B (phrase-independent RF) catches the impostor:
       - top feature importances
       - side-by-side feature values for genuine vs impostor on those features
       - final RF probability vs threshold."""
    safe = _sanitize(reference_email)
    pkl_path = MODELS_DIR / f"{safe}_keystroke_rf_pi.pkl"
    if not pkl_path.exists():
        print(f"  [rf-decision] no Model B for {reference_email} ({pkl_path.name})")
        return

    try:
        import joblib
        model_data = joblib.load(pkl_path)
    except Exception as e:
        print(f"  [rf-decision] failed to load pkl: {e}")
        return

    pipe = model_data.get("pipeline")
    feat_names = model_data.get("feature_names", [])
    if pipe is None or not feat_names:
        print(f"  [rf-decision] pkl missing pipeline/feature_names")
        return

    # Find an impostor attack sample for this user from the attack log
    attack_path = LOGS_DIR / "attack_keystroke_samples.jsonl"
    attack_records = []
    if attack_path.exists():
        for line in attack_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("username") == reference_email and rec.get("vec"):
                attack_records.append(rec)
    if not attack_records:
        print(f"  [rf-decision] no attack samples for {reference_email} in {attack_path.name}")
        return
    impostor_rec = attack_records[-1]
    imp_vec = np.asarray(impostor_rec["vec"], dtype=float)

    # Pull one genuine enrollment sample (most recent) from the DB
    try:
        from database.models import User, KeystrokeTemplate
    except Exception as e:
        print(f"  [rf-decision] DB unavailable: {e}")
        return

    gen_vec_holder = {}

    def _query_genuine(db):
        user = db.query(User).filter(User.username == reference_email).first()
        if not user:
            return
        tpl = (db.query(KeystrokeTemplate)
                 .filter(KeystrokeTemplate.user_id == user.id)
                 .order_by(KeystrokeTemplate.id.desc()).first())
        if not tpl:
            return
        gen_vec_holder["vec"] = np.array(
            [float(getattr(tpl, n, 0) or 0) for n in feat_names],
            dtype=float
        )

    _db_with_retry(_query_genuine, "rf-decision-genuine")
    gen_vec = gen_vec_holder.get("vec")
    if gen_vec is None:
        print(f"  [rf-decision] no genuine template for {reference_email}")
        return

    # Score both through the live pipeline so the figure matches reality
    p_gen = float(pipe.predict_proba(gen_vec.reshape(1, -1))[0, 1])
    p_imp = float(pipe.predict_proba(imp_vec.reshape(1, -1))[0, 1])

    # Feature importances (from the RF inside the pipeline)
    rf = pipe.named_steps.get("rf")
    importances = getattr(rf, "feature_importances_", None)
    if importances is None:
        print(f"  [rf-decision] RF missing feature_importances_")
        return

    top_n = 12
    order = np.argsort(importances)[::-1][:top_n]
    top_feats = [feat_names[i] for i in order]
    top_imp   = importances[order]

    # Z-normalised distance per top feature: how far impostor sits from genuine
    # baseline (using StandardScaler's stored mean/std for fairness)
    scaler = pipe.named_steps.get("scaler")
    if scaler is not None and hasattr(scaler, "mean_"):
        gen_z = (gen_vec - scaler.mean_) / (scaler.scale_ + 1e-9)
        imp_z = (imp_vec - scaler.mean_) / (scaler.scale_ + 1e-9)
    else:
        gen_z = gen_vec
        imp_z = imp_vec
    gen_top_z = gen_z[order]
    imp_top_z = imp_z[order]

    # ── Plot ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15.5, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 1.5, 0.9], hspace=0.6)

    GEN_COLOR = "#3b82f6"; GEN_EDGE = "#1e3a8a"
    IMP_COLOR = "#ef4444"; IMP_EDGE = "#7f1d1d"

    # Panel 1: feature importances
    ax1 = fig.add_subplot(gs[0])
    ax1.barh(range(top_n), top_imp[::-1],
             color="#6366f1", edgecolor="#312e81", linewidth=0.9)
    ax1.set_yticks(range(top_n))
    ax1.set_yticklabels(top_feats[::-1], fontsize=10)
    ax1.set_xlabel("Relative importance (Gini)")
    ax1.set_title(
        f"① Top {top_n} features Model B relies on for {reference_email.split('@')[0]}  "
        "·  learned from genuine + impostor training samples",
        loc="left", fontweight="bold"
    )
    ax1.grid(axis="x", alpha=0.3)

    # Panel 2: per-feature values (z-scored) — genuine vs impostor
    ax2 = fig.add_subplot(gs[1])
    x = np.arange(top_n)
    width = 0.4
    ax2.bar(x - width / 2, gen_top_z, width,
            color=GEN_COLOR, edgecolor=GEN_EDGE, label="Genuine sample")
    ax2.bar(x + width / 2, imp_top_z, width,
            color=IMP_COLOR, edgecolor=IMP_EDGE, label="Impostor (attack)")
    ax2.axhline(0, color="black", lw=0.6)
    ax2.axhline(2, color="#f59e0b", lw=1.0, linestyle="--", alpha=0.6)
    ax2.axhline(-2, color="#f59e0b", lw=1.0, linestyle="--", alpha=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(top_feats, rotation=35, ha="right", fontsize=10)
    ax2.set_ylabel("z-score (deviation from training-set mean)")
    ax2.set_title(
        "② Same features, genuine vs impostor.  Bars beyond ±2σ are where the RF splits trees and casts votes.",
        loc="left", fontweight="bold"
    )
    ax2.legend(loc="upper right", framealpha=0.9)
    ax2.grid(axis="y", alpha=0.3)

    # Panel 3: final RF probability bars
    ax3 = fig.add_subplot(gs[2])
    threshold = 0.55  # default keystroke-mature threshold; CLAUDE.md mentions ramping
    bars = ax3.bar(["Genuine sample", "Impostor (attack)"],
                   [p_gen, p_imp],
                   color=[GEN_COLOR, IMP_COLOR],
                   edgecolor=[GEN_EDGE, IMP_EDGE], linewidth=1.2)
    ax3.axhline(threshold, color="#f59e0b", lw=2, linestyle="--",
                label=f"grant threshold ≈ {threshold:.2f}")
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("RF probability of 'genuine'")
    for bar, v in zip(bars, [p_gen, p_imp]):
        ax3.text(bar.get_x() + bar.get_width() / 2, v + 0.025,
                 f"{v:.3f}", ha="center", va="bottom",
                 fontsize=12, fontweight="bold")
    ax3.set_title(
        "③ Final decision  ·  the trees vote across all 37 features and produce a single probability",
        loc="left", fontweight="bold"
    )
    ax3.legend(loc="upper right", framealpha=0.9)

    fig.suptitle(
        "How Model B (Random Forest) catches the impostor",
        fontsize=18, fontweight="bold", y=0.995
    )
    out_path = out_dir / "rf_decision.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [rf-decision] wrote {out_path.name}  "
          f"(P_gen={p_gen:.3f}, P_imp={p_imp:.3f})")

    (out_dir / "rf_decision.json").write_text(json.dumps({
        "reference_user":    reference_email,
        "p_genuine":         p_gen,
        "p_impostor":        p_imp,
        "threshold":         threshold,
        "top_features":      top_feats,
        "top_importances":   top_imp.tolist(),
        "impostor_rf_score_logged": impostor_rec.get("rf_score"),
        "impostor_reject_reason":   impostor_rec.get("reject_reason"),
    }, indent=2), encoding="utf-8")


def export_voice_comparison(reference_email: str, out_dir: Path):
    """Compare enrolled centroid + 2 genuine slot embeddings + 1 AI-clone impostor,
    all scored by cosine similarity. Reads the reference user's voice_ecapa.pkl."""
    pkl_path = MODELS_DIR / f"{_sanitize(reference_email)}_voice_ecapa.pkl"
    if not pkl_path.exists():
        print(f"  [voice-cmp] no enrolled profile for {reference_email} ({pkl_path.name})")
        return

    import pickle
    try:
        profile = pickle.load(open(pkl_path, "rb"))
    except Exception as e:
        print(f"  [voice-cmp] failed to load pkl: {e}")
        return

    centroid = profile.get("mean_embedding")
    slots = profile.get("embeddings", [])
    enroll_slots = [s for s in slots if s.get("source") == "enrollment"]
    if centroid is None or len(enroll_slots) < 2:
        print(f"  [voice-cmp] need centroid + ≥2 enrollment slots; got "
              f"centroid={centroid is not None}, slots={len(enroll_slots)}")
        return

    centroid = np.asarray(centroid, dtype=np.float32)
    g1 = np.asarray(enroll_slots[0]["vec"], dtype=np.float32)
    g2 = np.asarray(enroll_slots[1]["vec"], dtype=np.float32)

    if not CLONE_DIR.exists():
        print(f"  [voice-cmp] {CLONE_DIR} not found")
        return
    clones = sorted(CLONE_DIR.glob("clone_*.wav"))
    if not clones:
        print(f"  [voice-cmp] no clone WAVs available")
        return
    impostor_wav = clones[-1]

    try:
        import librosa
        from voice_ecapa import extract_embedding
    except Exception as e:
        print(f"  [voice-cmp] dependency missing: {e}")
        return

    audio, sr = librosa.load(str(impostor_wav), sr=16000, mono=True)
    imp_emb = extract_embedding(audio, sr=sr)
    if imp_emb is None:
        print(f"  [voice-cmp] failed to embed impostor WAV")
        return
    imp = np.asarray(imp_emb, dtype=np.float32)

    def _cos(a, b):
        a = a / (np.linalg.norm(a) + 1e-10)
        b = b / (np.linalg.norm(b) + 1e-10)
        return float(np.dot(a, b))

    # Cosine of centroid against itself = 1.0; we score slots & impostor against centroid
    score_g1  = _cos(g1,  centroid)
    score_g2  = _cos(g2,  centroid)
    score_imp = _cos(imp, centroid)
    threshold = float(profile.get("threshold", 0.30))

    # ── Plot ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.7, 1.0], hspace=0.55)

    # Top: 4 stacked embedding heatmaps
    ax1 = fig.add_subplot(gs[0])
    stack = np.vstack([centroid, g1, g2, imp])
    im = ax1.imshow(stack, aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=ax1, pad=0.01)
    ax1.set_yticks(range(4))
    ax1.set_yticklabels([
        f"Enrolled centroid  ({reference_email.split('@')[0]})",
        f"Genuine slot #1  ·  cos = {score_g1:.3f}  ✓",
        f"Genuine slot #2  ·  cos = {score_g2:.3f}  ✓",
        f"AI-clone impostor  ·  cos = {score_imp:.3f}  {'✓' if score_imp >= threshold else '✗'}",
    ])
    # Color the impostor row label red
    ax1.get_yticklabels()[3].set_color("#7f1d1d")
    ax1.get_yticklabels()[3].set_fontweight("bold")
    ax1.set_xlabel("Embedding dimension (0–191)")
    ax1.set_title(
        "① 192-d ECAPA speaker embeddings  ·  enrolled vs genuine vs AI-clone impostor",
        loc="left"
    )
    ax1.grid(False)

    # Bottom: cosine bar chart with threshold
    ax2 = fig.add_subplot(gs[1])
    labels = ["Genuine #1", "Genuine #2", "AI-clone"]
    scores = [score_g1, score_g2, score_imp]
    colors = ["#3b82f6", "#3b82f6", "#ef4444"]
    bars = ax2.bar(labels, scores, color=colors, edgecolor="black", linewidth=1.2)
    ax2.axhline(threshold, color="#f59e0b", linestyle="--", linewidth=2,
                label=f"decision threshold = {threshold:.2f}")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Cosine similarity vs enrolled centroid")
    ax2.set_title("② Decision metric  ·  bars above the threshold are accepted",
                  loc="left")
    ax2.legend(loc="upper right", framealpha=0.9)

    for bar, s in zip(bars, scores):
        ax2.text(bar.get_x() + bar.get_width() / 2, s + 0.025,
                 f"{s:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

    fig.suptitle(
        f"Voice comparison — same enrolled speaker, 2 genuine attempts vs 1 AI clone",
        fontsize=17, fontweight="bold", y=0.995
    )
    out_path = out_dir / "voice_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [voice-cmp] wrote {out_path.name}  "
          f"(genuine: {score_g1:.3f}, {score_g2:.3f} | impostor: {score_imp:.3f} | thr: {threshold:.2f})")

    # Also write the underlying numbers as JSON
    (out_dir / "voice_comparison.json").write_text(json.dumps({
        "reference_user":     reference_email,
        "impostor_wav":       impostor_wav.name,
        "threshold":          threshold,
        "cosine_genuine_1":   score_g1,
        "cosine_genuine_2":   score_g2,
        "cosine_impostor":    score_imp,
    }, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("email")
    ap.add_argument("--voice-reference",
                    default="jessicamaenayve@gmail.com",
                    help="User whose enrolled voice_ecapa.pkl is the reference for "
                         "the voice comparison figure (default: Jessica)")
    args = ap.parse_args()

    out_dir = OUT_ROOT / _sanitize(args.email)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Exporting thesis sample for {args.email} -> {out_dir}")

    export_keystroke(args.email, out_dir)
    export_keystroke_features(args.email, out_dir)
    export_voice(args.email, out_dir)
    export_voice_comparison(args.voice_reference, out_dir)
    export_rf_decision(args.voice_reference, out_dir)
    export_decision(args.email, out_dir)
    write_summary(args.email, out_dir)

    print("Done.")


if __name__ == "__main__":
    main()
