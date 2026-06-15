# ml/system_roc_chapter4.py
#
# Chapter 4 — Objective 4: Classification Performance (ROC Curve and AUC)
#
# Produces ONE thesis figure showing the security performance of the
# DEPLOYED SYSTEM — keystroke subsystem, voice subsystem, and fused system —
# evaluated on the cross-user impostor protocol (real enrolled classmate
# impostors, no synthetic data, no phrase leakage).
#
# This is NOT an algorithm-comparison plot.  All three curves represent the
# SAME system at different stages of the authentication pipeline:
#
#   Curve 1 — Keystroke subsystem  (Model B — phrase-independent RandomForest,
#              37 rhythm/speed/motor features, cross-user impostor pool)
#   Curve 2 — Voice subsystem      (ECAPA-TDNN cosine similarity,
#              cross-user internal enrolled users)
#   Curve 3 — Fused system         (0.45·keystroke + 0.55·voice,
#              ALL enrolled users — same population as subsystem curves)
#
# Data source: pre-computed .npz score pools in results/roc_data/
#   keystroke_crossuser_ModelB.npz    — Model B cross-user scores
#   voice_internal_ECAPA.npz         — ECAPA cross-user internal scores
#   fused_crossuser_allusers.npz      — fused scores, ALL enrolled users
#
# Outputs (saved to results/figures/):
#   system_roc_chapter4.png           — full ROC (0–1 axes)
#   system_roc_chapter4_zoom.png      — zoomed top-left (FAR ≤ 0.15)
#
# Usage:
#   python ml/system_roc_chapter4.py
#   python ml/system_roc_chapter4.py --dpi 600   # higher res for print
#   python ml/system_roc_chapter4.py --style ieee # compact single-column style

import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, roc_auc_score

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.path.dirname(HERE)
DATA   = os.path.join(ROOT, 'results', 'roc_data')
FIGS   = os.path.join(ROOT, 'results', 'figures')
os.makedirs(FIGS, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_npz(name):
    """Load a score pool saved by benchmark_roc.py."""
    path = os.path.join(DATA, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Score pool not found: {path}\n"
            "Run benchmark_roc.py to generate it first."
        )
    z = np.load(path)
    return z['y_true'].astype(int), z['y_score'].astype(float)


def compute_eer(fpr, tpr):
    """Return (eer, eer_fpr, eer_tpr) from a ROC curve."""
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, float(fpr[idx]), float(tpr[idx])


def roc_stats(y_true, y_score):
    """Compute fpr, tpr, AUC, EER for a score pool."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc          = roc_auc_score(y_true, y_score)
    eer, ef, et  = compute_eer(fpr, tpr)
    n_gen  = int(np.sum(y_true))
    n_imp  = int(len(y_true) - n_gen)
    return fpr, tpr, auc, eer, ef, et, n_gen, n_imp


# ─────────────────────────────────────────────────────────────────────────────
#  Figure style helpers
# ─────────────────────────────────────────────────────────────────────────────

THESIS_STYLE = {
    'font.family':       'DejaVu Sans',
    'font.size':         11,
    'axes.titlesize':    12,
    'axes.labelsize':    11,
    'xtick.labelsize':   10,
    'ytick.labelsize':   10,
    'legend.fontsize':   9.5,
    'legend.framealpha': 0.92,
    'axes.grid':         True,
    'grid.alpha':        0.30,
    'grid.linestyle':    '--',
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'figure.facecolor':  'white',
    'axes.facecolor':    'white',
}

# System colours — one per authentication stage
COLOR_KS     = '#1f77b4'   # blue   — keystroke subsystem
COLOR_VOICE  = '#2ca02c'   # green  — voice subsystem
COLOR_FUSED  = '#d62728'   # red    — fused system (headline)
COLOR_CHANCE = '#888888'   # grey   — random-chance diagonal


# ─────────────────────────────────────────────────────────────────────────────
#  Main plot function
# ─────────────────────────────────────────────────────────────────────────────

def make_system_roc(dpi=300, style='thesis'):
    """Generate full ROC figure and zoomed inset figure."""

    plt.rcParams.update(THESIS_STYLE)

    # ── Load data ────────────────────────────────────────────────────────────
    yt_ks,    ys_ks    = load_npz('keystroke_crossuser_ModelB')
    yt_voice, ys_voice = load_npz('voice_internal_ECAPA')
    yt_fused, ys_fused = load_npz('fused_crossuser_allusers')      # CHANGED: was fused_crossuser_mature

    fpr_ks,    tpr_ks,    auc_ks,    eer_ks,    ef_ks,    et_ks,    ng_ks,    ni_ks    = roc_stats(yt_ks,    ys_ks)
    fpr_voice, tpr_voice, auc_voice, eer_voice, ef_voice, et_voice, ng_voice, ni_voice = roc_stats(yt_voice, ys_voice)
    fpr_fused, tpr_fused, auc_fused, eer_fused, ef_fused, et_fused, ng_fused, ni_fused = roc_stats(yt_fused, ys_fused)

    print("\n── System ROC Statistics (Chapter 4) ─────────────────────────")
    print(f"  Keystroke subsystem  (Model B, cross-user):")
    print(f"    n = {ng_ks + ni_ks:>5}  genuine = {ng_ks}  impostor = {ni_ks}")
    print(f"    AUC = {auc_ks:.4f}    EER = {eer_ks:.4f} ({eer_ks*100:.2f}%)")
    print(f"  Voice subsystem      (ECAPA-TDNN, cross-user):")
    print(f"    n = {ng_voice + ni_voice:>5}  genuine = {ng_voice}  impostor = {ni_voice}")
    print(f"    AUC = {auc_voice:.4f}    EER = {eer_voice:.4f} ({eer_voice*100:.2f}%)")
    print(f"  Fused system         (0.45·ks + 0.55·voice, ALL enrolled users):")   # CHANGED: label
    print(f"    n = {ng_fused + ni_fused:>5}  genuine = {ng_fused}  impostor = {ni_fused}")
    print(f"    AUC = {auc_fused:.4f}    EER = {eer_fused:.4f} ({eer_fused*100:.2f}%)")
    print("──────────────────────────────────────────────────────────────")

    # ── Legend entries ───────────────────────────────────────────────────────
    lbl_ks    = (f"Keystroke subsystem"
                 f"\n(AUC = {auc_ks:.4f},  EER = {eer_ks*100:.2f}%)")
    lbl_voice = (f"Voice subsystem"
                 f"\n(AUC = {auc_voice:.4f},  EER = {eer_voice*100:.2f}%)")
    lbl_fused = (f"Fused system — all enrolled users"                              # CHANGED: was "mature users"
                 f"\n(AUC = {auc_fused:.4f},  EER = {eer_fused*100:.2f}%)")

    # ─────────────────────────────────────────────────────────────────────────
    #  Figure 1 — Full ROC (0–1 axes), thesis-ready
    # ─────────────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.0, 6.0))

    # Curves
    ax.plot(fpr_ks,    tpr_ks,    color=COLOR_KS,    linewidth=2.2, zorder=3, label=lbl_ks)
    ax.plot(fpr_voice, tpr_voice, color=COLOR_VOICE, linewidth=2.2, zorder=3, label=lbl_voice)
    ax.plot(fpr_fused, tpr_fused, color=COLOR_FUSED, linewidth=2.5, zorder=4, label=lbl_fused)

    # Random-chance diagonal
    ax.plot([0, 1], [0, 1], color=COLOR_CHANCE, linewidth=1.0,
            linestyle=':', label='Random chance (AUC = 0.5000)')

    # EER operating-point markers
    ax.plot(ef_ks,    et_ks,    'o', color=COLOR_KS,    markersize=7,
            markeredgecolor='white', markeredgewidth=1.2, zorder=5)
    ax.plot(ef_voice, et_voice, 'o', color=COLOR_VOICE, markersize=7,
            markeredgecolor='white', markeredgewidth=1.2, zorder=5)
    ax.plot(ef_fused, et_fused, 'o', color=COLOR_FUSED, markersize=8,
            markeredgecolor='white', markeredgewidth=1.5, zorder=5)

    # EER marker legend proxy
    eer_proxy = Line2D([0], [0], marker='o', color='gray', linewidth=0,
                       markersize=7, markeredgecolor='white', markeredgewidth=1.2,
                       label='EER operating point')

    # Axes
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.00, 1.01)
    ax.set_xlabel('False Acceptance Rate (FAR)', labelpad=6)
    ax.set_ylabel('True Acceptance Rate (TAR = 1 \u2212 FRR)', labelpad=6)
    ax.set_title(
        'ROC Curve — System Classification Performance\n'
        '(Cross-User Impostor Protocol, All Enrolled Users)',          # CHANGED: "Enrolled Users" → "All Enrolled Users"
        pad=10
    )

    # Legend — bottom-right, with EER proxy appended
    handles, labels = ax.get_legend_handles_labels()
    handles.append(eer_proxy)
    labels.append('EER operating point')
    ax.legend(handles, labels, loc='lower right',
              framealpha=0.92, edgecolor='#cccccc',
              fontsize=9.0, handlelength=2.0)

    # Annotation box: protocol note
    note = (
        "Protocol: cross-user impostor pool\n"
        "Genuine  = enrolled users' own samples\n"
        "Impostor = all other enrolled users"
    )
    ax.text(0.02, 0.40, note, transform=ax.transAxes,
            fontsize=8.0, color='#444444',
            verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#f5f5f5',
                      edgecolor='#cccccc', alpha=0.85))

    fig.tight_layout(pad=1.2)
    out_full = os.path.join(FIGS, 'system_roc_chapter4.png')
    fig.savefig(out_full, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  [saved] {out_full}")

    # ─────────────────────────────────────────────────────────────────────────
    #  Figure 2 — Zoomed top-left (FAR ≤ 0.15, TAR ≥ 0.80)
    #  Shows the discriminative detail where it matters most
    # ─────────────────────────────────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(7.0, 5.8))

    ax2.plot(fpr_ks,    tpr_ks,    color=COLOR_KS,    linewidth=2.2, zorder=3, label=lbl_ks)
    ax2.plot(fpr_voice, tpr_voice, color=COLOR_VOICE, linewidth=2.2, zorder=3, label=lbl_voice)
    ax2.plot(fpr_fused, tpr_fused, color=COLOR_FUSED, linewidth=2.5, zorder=4, label=lbl_fused)

    # EER markers (only show those within the zoom window)
    for ef, et, c, ms in [
        (ef_ks,    et_ks,    COLOR_KS,    7),
        (ef_voice, et_voice, COLOR_VOICE, 7),
        (ef_fused, et_fused, COLOR_FUSED, 8),
    ]:
        if ef <= 0.15 and et >= 0.80:
            ax2.plot(ef, et, 'o', color=c, markersize=ms,
                     markeredgecolor='white', markeredgewidth=1.2, zorder=5)

    # Threshold lines for the deployed operating point
    ax2.axvline(x=0.0, color='#aaaaaa', linewidth=0.8, linestyle='--', zorder=1)
    ax2.axhline(y=1.0, color='#aaaaaa', linewidth=0.8, linestyle='--', zorder=1)

    ax2.set_xlim(-0.002, 0.15)
    ax2.set_ylim(0.80,   1.002)
    ax2.set_xlabel('False Acceptance Rate (FAR)', labelpad=6)
    ax2.set_ylabel('True Acceptance Rate (TAR = 1 \u2212 FRR)', labelpad=6)
    ax2.set_title(
        'ROC Curve — Top-Left Zoom (FAR \u2264 0.15, TAR \u2265 0.80)\n'
        'System Classification Performance',
        pad=10
    )

    handles2, labels2 = ax2.get_legend_handles_labels()
    handles2.append(eer_proxy)
    labels2.append('EER operating point')
    ax2.legend(handles2, labels2, loc='lower right',
               framealpha=0.92, edgecolor='#cccccc',
               fontsize=9.0, handlelength=2.0)

    fig2.tight_layout(pad=1.2)
    out_zoom = os.path.join(FIGS, 'system_roc_chapter4_zoom.png')
    fig2.savefig(out_zoom, dpi=dpi, bbox_inches='tight')
    plt.close(fig2)
    print(f"  [saved] {out_zoom}")

    # ─────────────────────────────────────────────────────────────────────────
    #  Figure 3 — Combined 2-panel figure (full + zoom side by side)
    #  Best for thesis body — single float, two sub-figures
    # ─────────────────────────────────────────────────────────────────────────
    fig3, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 5.8))

    for ax_, xlim, ylim, title_suffix in [
        (axA, (-0.01, 1.01), (0.00, 1.01), ''),
        (axB, (-0.002, 0.15), (0.80, 1.002), '  (zoomed)'),
    ]:
        ax_.plot(fpr_ks,    tpr_ks,    color=COLOR_KS,    linewidth=2.0, zorder=3, label=lbl_ks)
        ax_.plot(fpr_voice, tpr_voice, color=COLOR_VOICE, linewidth=2.0, zorder=3, label=lbl_voice)
        ax_.plot(fpr_fused, tpr_fused, color=COLOR_FUSED, linewidth=2.2, zorder=4, label=lbl_fused)

        if ax_ is axA:
            ax_.plot([0, 1], [0, 1], color=COLOR_CHANCE, linewidth=1.0,
                     linestyle=':', label='Random chance (AUC = 0.5000)')

        for ef, et, c, ms in [
            (ef_ks,    et_ks,    COLOR_KS,    6),
            (ef_voice, et_voice, COLOR_VOICE, 6),
            (ef_fused, et_fused, COLOR_FUSED, 7),
        ]:
            if ax_ is axA or (ef <= 0.15 and et >= 0.80):
                ax_.plot(ef, et, 'o', color=c, markersize=ms,
                         markeredgecolor='white', markeredgewidth=1.1, zorder=5)

        ax_.set_xlim(*xlim)
        ax_.set_ylim(*ylim)
        ax_.set_xlabel('False Acceptance Rate (FAR)', labelpad=5)
        ax_.set_ylabel('True Acceptance Rate (TAR = 1 \u2212 FRR)', labelpad=5)
        ax_.set_title(f'ROC Curve — System{title_suffix}', pad=8)
        ax_.grid(True, alpha=0.30, linestyle='--')
        ax_.spines['top'].set_visible(False)
        ax_.spines['right'].set_visible(False)

    # Single shared legend below both panels
    handles3, labels3 = axA.get_legend_handles_labels()
    handles3.append(eer_proxy)
    labels3.append('EER operating point')
    fig3.legend(handles3, labels3,
                loc='lower center', ncol=3,
                framealpha=0.92, edgecolor='#cccccc',
                fontsize=9.0, handlelength=2.2,
                bbox_to_anchor=(0.5, -0.04))

    fig3.suptitle(
        'Classification Performance: ROC Curve and AUC\n'
        'Keystroke Subsystem · Voice Subsystem · Fused System (All Enrolled Users)',   # CHANGED: added "(All Enrolled Users)"
        fontsize=12, y=1.01
    )

    fig3.tight_layout(pad=1.5)
    out_combined = os.path.join(FIGS, 'system_roc_chapter4_combined.png')
    fig3.savefig(out_combined, dpi=dpi, bbox_inches='tight')
    plt.close(fig3)
    print(f"  [saved] {out_combined}")

    # ─────────────────────────────────────────────────────────────────────────
    #  Print Chapter 4 table (ready to paste)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n── Chapter 4 Table: System Classification Performance ─────────")
    print(f"{'Subsystem':<30} {'n_genuine':>10} {'n_impostor':>11} {'AUC':>8} {'EER':>8}")
    print("-" * 72)
    rows = [
        ("Keystroke (Model B, RF)",       ng_ks,    ni_ks,    auc_ks,    eer_ks),
        ("Voice (ECAPA-TDNN)",             ng_voice, ni_voice, auc_voice, eer_voice),
        ("Fused System (all users)",       ng_fused, ni_fused, auc_fused, eer_fused),  # CHANGED: was "mature"
    ]
    for name, ng, ni, auc, eer in rows:
        print(f"{name:<30} {ng:>10} {ni:>11} {auc:>8.4f} {eer:>7.4f} ({eer*100:.2f}%)")
    print("-" * 72)
    print("Protocol: cross-user impostor pool (real enrolled classmate impostors)")
    print("EER = Equal Error Rate (operating point where FAR = FRR)")
    print("AUC = Area Under the ROC Curve  [perfect = 1.0000, chance = 0.5000]")
    print("──────────────────────────────────────────────────────────────────────")

    return {
        'keystroke': {'auc': auc_ks,    'eer': eer_ks,    'n_gen': ng_ks,    'n_imp': ni_ks},
        'voice':     {'auc': auc_voice, 'eer': eer_voice, 'n_gen': ng_voice, 'n_imp': ni_voice},
        'fused':     {'auc': auc_fused, 'eer': eer_fused, 'n_gen': ng_fused, 'n_imp': ni_fused},
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='Generate system ROC / AUC figures for Chapter 4.'
    )
    ap.add_argument('--dpi', type=int, default=300,
                    help='Output DPI (default 300; use 600 for print).')
    ap.add_argument('--style', choices=['thesis', 'ieee'], default='thesis',
                    help='Figure style preset (default: thesis).')
    args = ap.parse_args()

    make_system_roc(dpi=args.dpi, style=args.style)
    print("\nDone.")