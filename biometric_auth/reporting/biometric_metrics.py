"""
Shared metric helpers for Chapter 4 evaluations.

All functions take 1-D numpy arrays of genuine scores and impostor scores
(higher score = more likely genuine). They return point estimates plus
optional bootstrap 95% confidence intervals.

Implements:
    - ROC curve (FAR, FRR, thresholds)
    - DET curve (uses ROC internally)
    - EER (equal error rate) via linear interpolation
    - AUC (trapezoidal)
    - FAR @ fixed FRR / FRR @ fixed FAR
    - min-DCF (ASVspoof / NIST SRE convention)
    - t-DCF stub (ASVspoof 2019/2021 t-DCF requires ASV scores too)
    - IAPMR / APCER / BPCER (ISO/IEC 30107-3)
    - Bootstrap 95 % CIs for any scalar metric

No plotting here; figures are drawn by per-test scripts that import
plot_roc / plot_det. Matplotlib is imported lazily so headless metric
computation never touches a backend.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Callable, Tuple


# ----------------------------------------------------------------------
# ROC / DET / EER / AUC
# ----------------------------------------------------------------------

@dataclass
class ROCResult:
    thresholds: np.ndarray   # descending
    far:        np.ndarray   # false accept rate at each threshold (impostor)
    frr:        np.ndarray   # false reject rate at each threshold (genuine)
    tpr:        np.ndarray   # 1 - frr  (genuine accept)


def roc_curve(gen: np.ndarray, imp: np.ndarray) -> ROCResult:
    """ROC at every distinct score.  Returns FAR, FRR, TPR vectors."""
    gen = np.asarray(gen, dtype=float).ravel()
    imp = np.asarray(imp, dtype=float).ravel()
    if len(gen) == 0 or len(imp) == 0:
        raise ValueError("Both genuine and impostor scores are required.")

    thr = np.unique(np.concatenate([gen, imp]))
    thr = np.sort(thr)[::-1]
    # Sentinel endpoints so curves reach (0,0) and (1,1).
    thr = np.concatenate([[thr[0] + 1.0], thr, [thr[-1] - 1.0]])

    g_sorted = np.sort(gen)
    i_sorted = np.sort(imp)
    n_g, n_i = len(g_sorted), len(i_sorted)

    far = 1.0 - np.searchsorted(i_sorted, thr, side="left")  / n_i
    frr = np.searchsorted(g_sorted, thr, side="left")        / n_g
    far = np.clip(far, 0.0, 1.0)
    frr = np.clip(frr, 0.0, 1.0)
    return ROCResult(thresholds=thr, far=far, frr=frr, tpr=1.0 - frr)


def eer(gen: np.ndarray, imp: np.ndarray) -> tuple[float, float]:
    """Equal error rate via linear interpolation of the crossing point.
    Returns (eer, threshold)."""
    r = roc_curve(gen, imp)
    diff = r.far - r.frr
    sign_change = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_change) == 0:
        # No crossing — fall back to argmin |far - frr|.
        k = int(np.argmin(np.abs(diff)))
        return float((r.far[k] + r.frr[k]) / 2.0), float(r.thresholds[k])

    k = sign_change[0]
    # Linear interp between samples k and k+1.
    x0, x1 = r.far[k], r.far[k + 1]
    y0, y1 = r.frr[k], r.frr[k + 1]
    t0, t1 = r.thresholds[k], r.thresholds[k + 1]
    denom  = (x1 - x0) - (y1 - y0)
    if abs(denom) < 1e-12:
        return float((x0 + y0) / 2.0), float(t0)
    alpha   = (y0 - x0) / denom
    eer_val = float(x0 + alpha * (x1 - x0))
    thr     = float(t0 + alpha * (t1 - t0))
    return eer_val, thr


def auc(gen: np.ndarray, imp: np.ndarray) -> float:
    """Area under the ROC (TPR vs FAR).  Higher = better."""
    r = roc_curve(gen, imp)
    order = np.argsort(r.far)
    x, y  = r.far[order], r.tpr[order]
    return float(np.trapz(y, x))


def far_at_frr(gen: np.ndarray, imp: np.ndarray, target_frr: float) -> tuple[float, float]:
    r = roc_curve(gen, imp)
    # Find smallest threshold (most permissive in our convention) where FRR <= target.
    mask = r.frr <= target_frr
    if not mask.any():
        return float("nan"), float("nan")
    k = np.argmax(mask)  # first True
    return float(r.far[k]), float(r.thresholds[k])


def frr_at_far(gen: np.ndarray, imp: np.ndarray, target_far: float) -> tuple[float, float]:
    r = roc_curve(gen, imp)
    mask = r.far <= target_far
    if not mask.any():
        return float("nan"), float("nan")
    # Last index where FAR <= target (thresholds descending → FAR ascending).
    idxs = np.where(mask)[0]
    k = idxs[-1]
    return float(r.frr[k]), float(r.thresholds[k])


# ----------------------------------------------------------------------
# Detection costs
# ----------------------------------------------------------------------

def min_dcf(
    gen: np.ndarray,
    imp: np.ndarray,
    p_target: float = 0.01,
    c_miss:   float = 1.0,
    c_fa:     float = 1.0,
) -> tuple[float, float]:
    """min-DCF as used by NIST SRE / VoxCeleb / ASVspoof.

    DCF(t) = c_miss * P_miss(t) * p_target + c_fa * P_fa(t) * (1 - p_target)
    Normalized by min(c_miss*p_target, c_fa*(1-p_target)).
    Returns (min_dcf, threshold).
    """
    r = roc_curve(gen, imp)
    dcf = c_miss * r.frr * p_target + c_fa * r.far * (1.0 - p_target)
    norm = min(c_miss * p_target, c_fa * (1.0 - p_target))
    dcf = dcf / norm
    k = int(np.argmin(dcf))
    return float(dcf[k]), float(r.thresholds[k])


# ----------------------------------------------------------------------
# ISO/IEC 30107-3 PAD metrics
# ----------------------------------------------------------------------

def iapmr(attack_accepted: np.ndarray) -> float:
    """Impostor Attack Presentation Match Rate.
    attack_accepted: bool array, True = system accepted the attack."""
    arr = np.asarray(attack_accepted, dtype=bool)
    if len(arr) == 0:
        return float("nan")
    return float(arr.mean())


def apcer_bpcer(
    pad_score_genuine: np.ndarray,
    pad_score_attack:  np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    """Attack/ Bonafide Presentation Classification Error Rates.

    APCER = fraction of attacks scored >= threshold (mis-classed as bonafide)
    BPCER = fraction of bonafides scored <  threshold (mis-classed as attack)
    Score convention: higher = more bonafide.
    """
    g = np.asarray(pad_score_genuine, dtype=float).ravel()
    a = np.asarray(pad_score_attack,  dtype=float).ravel()
    apcer = float((a >= threshold).mean()) if len(a) else float("nan")
    bpcer = float((g <  threshold).mean()) if len(g) else float("nan")
    return apcer, bpcer


# ----------------------------------------------------------------------
# Bootstrap 95 % CI
# ----------------------------------------------------------------------

def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    gen: np.ndarray,
    imp: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed:  int  = 42,
) -> tuple[float, float, float]:
    """Returns (point_estimate, lo, hi) at the (1-alpha) level."""
    rng = np.random.default_rng(seed)
    point = float(metric_fn(gen, imp))
    if len(gen) < 2 or len(imp) < 2:
        return point, float("nan"), float("nan")
    vals = np.empty(n_boot, dtype=float)
    n_g, n_i = len(gen), len(imp)
    for k in range(n_boot):
        g_b = gen[rng.integers(0, n_g, n_g)]
        i_b = imp[rng.integers(0, n_i, n_i)]
        try:
            vals[k] = metric_fn(g_b, i_b)
        except Exception:
            vals[k] = np.nan
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return point, float("nan"), float("nan")
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return point, lo, hi


# Convenience wrappers that play nice with bootstrap_ci (which expects fn(gen,imp)→float).
def _eer_scalar(gen, imp):  return eer(gen, imp)[0]
def _auc_scalar(gen, imp):  return auc(gen, imp)


# ----------------------------------------------------------------------
# Plotting (lazy matplotlib import)
# ----------------------------------------------------------------------

def plot_roc(gen, imp, out_path: str, title: str = "ROC", label: str | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = roc_curve(gen, imp)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(r.far, r.tpr, label=label or f"AUC = {auc(gen, imp):.4f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.7, alpha=0.5)
    ax.set_xlabel("False Accept Rate (FAR)")
    ax.set_ylabel("True Accept Rate (1 - FRR)")
    ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_det(gen, imp, out_path: str, title: str = "DET", label: str | None = None):
    """DET curve on log-deviate (normal-deviate) axes per NIST convention."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    r = roc_curve(gen, imp)
    # Clip away exact 0/1 so the inverse normal is finite.
    far = np.clip(r.far, 1e-4, 1 - 1e-4)
    frr = np.clip(r.frr, 1e-4, 1 - 1e-4)
    x = norm.ppf(far)
    y = norm.ppf(frr)

    ticks_pct = [0.1, 1, 5, 10, 20, 40]
    ticks     = [norm.ppf(t / 100.0) for t in ticks_pct]
    tick_lbl  = [f"{t}%" for t in ticks_pct]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(x, y, label=label or "DET")
    eer_pt, _ = eer(gen, imp)
    e = norm.ppf(eer_pt)
    ax.plot([e], [e], "ro", label=f"EER = {eer_pt*100:.2f}%")
    ax.set_xlabel("False Accept Rate")
    ax.set_ylabel("False Reject Rate")
    ax.set_xticks(ticks); ax.set_xticklabels(tick_lbl)
    ax.set_yticks(ticks); ax.set_yticklabels(tick_lbl)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_ylim(ticks[0], ticks[-1])
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
