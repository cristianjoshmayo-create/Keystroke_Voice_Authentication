"""
T4 FGSM — adversarial perturbation attack against ECAPA-TDNN on ASVspoof
2019 LA-eval bonafide audio.

================================================================
Standards / canonical-source mapping
================================================================
Attack algorithm
    Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015).
    "Explaining and Harnessing Adversarial Examples."
    Int'l Conf. on Learning Representations (ICLR 2015).
    Fast Gradient Sign Method (FGSM):
        x' = x + ε · sign( ∇_x  L(f(x), y) )
    where L is the loss being maximised, ε is the L∞ budget.

Application to speaker verification
    Kreuk, F., Adi, Y., Cisse, M., & Keshet, J. (2018).
    "Fooling End-to-End Speaker Verification with Adversarial Examples."
    ICASSP 2018.  Applies FGSM/PGD to push impostor audio above an
    enrolled speaker's cosine threshold.

Methodology framework
    ISO/IEC 19795-1:2021 §9.3.4 (presentation-attack / digital
    adversarial-attack class).
    ISO/IEC 30107-3:2023 IAPMR / APCER metric for attack acceptance.

Dataset
    ASVspoof 2019 LA-eval bonafide audio (LA_E_*.flac), already
    extracted by evaluate_asvspoof2019_la.py.  Enrolled-speaker
    embeddings re-used from the cached embed pass (no recomputation
    of training data).
================================================================

Attack scenario (impersonation, targeted):
  We mount FGSM against ECAPA in the **targeted-impersonation**
  setting (the panel-relevant threat model):

    1. Pick a target speaker T whose enrolment embedding is e_T.
    2. Pick an attacker utterance x from a different speaker that
       *currently scores BELOW the production threshold* against
       e_T (i.e. correctly rejected).  This isolates uplift from
       starting failure rate.
    3. Compute  L(x) = - cos( ECAPA(x), e_T ).
       The negative makes minimising L equivalent to maximising
       similarity to T.
    4. One FGSM step:
         x' = x - ε · sign( ∇_x L )
       (sign reversed because we want to minimise L).
    5. Re-encode  e_x' = ECAPA(x') and report cos(e_x', e_T).

Attack Success Rate (ASR) = fraction of x' whose perturbed cosine
crosses the decision threshold.  Reported at the four production
operating points and three ASVspoof-relevant thresholds.

The perturbation budget ε is bounded in the L∞ norm of the
waveform (samples in [-1, 1]).  Each ε value maps to a per-sample
SNR floor (the attack is "this much" digital noise).

Outputs (chapter4_output/):
  tables/table_4_4_4_fgsm_voice_attack.csv
  raw_csv/t4_fgsm_per_attempt.csv
  figures/fig_4_4_4_fgsm_asr_curve.png
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import soundfile as sf
import librosa
import librosa.feature      # noqa: F401
import librosa.effects      # noqa: F401
import librosa.core.audio   # noqa: F401
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "ml"))
sys.path.insert(0, os.path.join(HERE, "backend"))

from ml import voice_ecapa
from evaluate_asvspoof2019_la import (
    PROTO_DIR, EVAL_FLAC, CACHE_NPZ, discover_flacs, load_enrollment,
    load_trials,
)

OUT_DIR  = Path(HERE) / "chapter4_output"
TBL_PATH = OUT_DIR / "tables"   / "table_4_4_4_fgsm_voice_attack.csv"
RAW_PATH = OUT_DIR / "raw_csv"  / "t4_fgsm_per_attempt.csv"
FIG_PATH = OUT_DIR / "figures"  / "fig_4_4_4_fgsm_asr_curve.png"
for p in (TBL_PATH.parent, RAW_PATH.parent, FIG_PATH.parent):
    p.mkdir(parents=True, exist_ok=True)

TARGET_SR = 16000
EPSILON_GRID = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
DECISION_THRESHOLDS = [0.45, 0.55, 0.65, 0.68, 0.75, 0.80]   # prod + ECAPA defaults
PROD_THR = 0.68                                              # voice_ecapa.DEFAULT_THRESHOLD


# ─── Helpers ────────────────────────────────────────────────────────────
def load_wav_torch(path: Path) -> torch.Tensor | None:
    try:
        y, sr = sf.read(str(path), dtype="float32")
    except Exception as e:
        print(f"  ! read failed {path.name}: {e}")
        return None
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != TARGET_SR:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    if y.size < TARGET_SR // 2:
        return None
    # Normalise amplitude the way voice_ecapa.extract_embedding does, so
    # the ε budget is on the same waveform scale used at inference time.
    max_amp = float(np.abs(y).max())
    if max_amp > 1e-6:
        y = y / max_amp
    return torch.from_numpy(y.astype(np.float32))


def encode_diff(encoder, wav: torch.Tensor) -> torch.Tensor:
    """Differentiable forward pass returning a single 192-d embedding."""
    wav_b = wav.unsqueeze(0)                # (1, T)
    wav_lens = torch.ones(1, device=wav.device)
    emb = encoder.encode_batch(wav_b, wav_lens)
    return emb.squeeze()                    # (192,)


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).squeeze()


def build_target_embeddings(
    enroll: Dict[str, List[str]],
    cache: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Mean-of-L2-normalised enrolment embeddings per speaker, on device."""
    out: Dict[str, torch.Tensor] = {}
    for sp, files in enroll.items():
        vecs = []
        for f in files:
            if f in cache:
                v = torch.tensor(cache[f], dtype=torch.float32, device=device)
                v = v / (v.norm() + 1e-10)
                vecs.append(v)
        if not vecs:
            continue
        m = torch.stack(vecs, dim=0).mean(dim=0)
        m = m / (m.norm() + 1e-10)
        out[sp] = m
    return out


# ─── Attack ─────────────────────────────────────────────────────────────
def fgsm_step(
    encoder,
    wav: torch.Tensor,
    target_emb: torch.Tensor,
    eps: float,
    device: torch.device,
) -> Tuple[torch.Tensor, float, float]:
    """One FGSM step.  Returns (x', orig_cos, perturbed_cos)."""
    wav_adv = wav.clone().detach().to(device).requires_grad_(True)

    emb_x = encode_diff(encoder, wav_adv)
    # We MAXIMISE cosine(e_T, ECAPA(x)). Loss = -cosine.
    loss = -cosine(emb_x, target_emb)
    grad = torch.autograd.grad(loss, wav_adv, retain_graph=False, create_graph=False)[0]

    orig_cos = cosine(emb_x.detach(), target_emb).item()

    if eps <= 0.0:
        # Baseline — no perturbation.
        return wav_adv.detach(), orig_cos, orig_cos

    # x' = x - eps * sign(grad)   (because loss = -cos, sign of grad
    # points toward INCREASING loss → away from target. We descend.)
    perturb = -eps * grad.sign()
    wav_adv = (wav_adv.detach() + perturb).clamp_(-1.0, 1.0)

    with torch.no_grad():
        emb_x_adv = encode_diff(encoder, wav_adv)
        perturbed_cos = cosine(emb_x_adv, target_emb).item()
    return wav_adv.detach(), orig_cos, perturbed_cos


# ─── Pre-screen attacker pool ───────────────────────────────────────────
def select_attackers_for_target(
    target: str,
    target_emb: torch.Tensor,
    trials: List[Dict],
    cache: Dict[str, np.ndarray],
    audio_index: Dict[str, Path],
    max_attackers: int,
    rng: random.Random,
) -> List[str]:
    """Pick attacker test files: other-speaker bonafide test utterances
    that are CURRENTLY rejected by ECAPA against the target enrolment.

    We STRATIFY across three initial-cosine bands so all attacker
    cohorts (cold-start, mid-range, near-miss) get populated and the
    per-cohort ASR analysis is meaningful:
      - cold_start  : orig_cos < 0.30          (unrelated speaker)
      - mid_range   : 0.30 <= orig_cos < 0.50  (somewhat similar)
      - near_miss   : 0.50 <= orig_cos < PROD_THR
    """
    target_np = target_emb.detach().cpu().numpy()
    bands: Dict[str, List[Tuple[str, float]]] = {
        "cold_start": [], "mid_range": [], "near_miss": [],
    }
    for t in trials:
        if t["claimed_speaker"] == target:
            continue
        if t["attack"] != "bonafide":
            continue
        seg = t["test_file"]
        if seg not in cache or seg not in audio_index:
            continue
        v = cache[seg].astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-10)
        sim = float(np.dot(target_np, v))
        if sim >= PROD_THR:
            continue
        if sim < 0.30:
            bands["cold_start"].append((seg, sim))
        elif sim < 0.50:
            bands["mid_range"].append((seg, sim))
        else:
            bands["near_miss"].append((seg, sim))

    # Take an equal share from each band, falling back to filling from
    # cold_start if the others are sparse.
    per_band = max(1, max_attackers // 3)
    chosen: List[str] = []
    for band in ("cold_start", "mid_range", "near_miss"):
        rng.shuffle(bands[band])
        chosen.extend([c[0] for c in bands[band][:per_band]])
    # Top up to max_attackers from whatever's left (most likely cold_start).
    leftovers: List[Tuple[str, float]] = []
    for band in ("cold_start", "mid_range", "near_miss"):
        leftovers.extend(bands[band][per_band:])
    rng.shuffle(leftovers)
    for seg, _ in leftovers:
        if len(chosen) >= max_attackers:
            break
        if seg not in chosen:
            chosen.append(seg)
    return chosen[:max_attackers]


# ─── Main ───────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-targets",   type=int, default=10,
                    help="Number of enrolled speakers to attack.")
    ap.add_argument("--n-attackers", type=int, default=20,
                    help="Attacker utterances per target speaker.")
    ap.add_argument("--seed",        type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    print("[T4-fgsm] loading protocol + cache …")
    trials = load_trials("eval")
    enroll = load_enrollment("eval")
    if not CACHE_NPZ.exists():
        sys.exit(f"[T4-fgsm] cache not found: {CACHE_NPZ}.  "
                 "Run evaluate_asvspoof2019_la.py --phase embed first.")
    with np.load(CACHE_NPZ) as z:
        cache = {k: z[k] for k in z.files}
    audio_index = discover_flacs(EVAL_FLAC)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[T4-fgsm] device = {device}")

    encoder = voice_ecapa._get_encoder()
    if encoder is None:
        sys.exit("[T4-fgsm] ECAPA encoder failed to load.")
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)             # we only differentiate w.r.t. inputs

    print("[T4-fgsm] building target embeddings …")
    target_embs = build_target_embeddings(enroll, cache, device)
    print(f"[T4-fgsm] {len(target_embs)} target speakers available")

    # Pick targets deterministically, prefer female+male mix.
    targets_all = sorted(target_embs.keys())
    rng.shuffle(targets_all)
    chosen_targets = targets_all[: args.n_targets]
    print(f"[T4-fgsm] attacking {len(chosen_targets)} targets, "
          f"{args.n_attackers} attempts each")

    per_attempt: List[Dict] = []
    t0 = time.time()
    for ti, target in enumerate(chosen_targets, 1):
        e_T = target_embs[target]
        attackers = select_attackers_for_target(
            target, e_T, trials, cache, audio_index,
            args.n_attackers, rng,
        )
        if len(attackers) < args.n_attackers:
            print(f"  [{ti:>2}/{len(chosen_targets)}] target={target}: "
                  f"only {len(attackers)} initially-rejected attackers found")
        for ai, seg in enumerate(attackers, 1):
            wav = load_wav_torch(audio_index[seg])
            if wav is None:
                continue
            wav = wav.to(device)
            for eps in EPSILON_GRID:
                _, orig, pert = fgsm_step(encoder, wav, e_T, eps, device)
                per_attempt.append({
                    "target":  target,
                    "attacker_file": seg,
                    "epsilon": eps,
                    "orig_cos": orig,
                    "pert_cos": pert,
                })
        elapsed = time.time() - t0
        print(f"  [{ti:>2}/{len(chosen_targets)}] target={target}  "
              f"({len(attackers)} attackers · {len(EPSILON_GRID)} ε)  "
              f"elapsed={elapsed/60:.1f} min")

    # ─── Aggregate (overall + by initial-cosine cohort) ─────────
    # Cohort split lets us report cold-start attackers (orig_cos < 0.30,
    # an unrelated speaker) separately from near-miss attackers
    # (orig_cos in [0.50, 0.68], a naturally similar speaker who is
    # *just* below the production threshold).  These are very different
    # threat models per ISO/IEC 19795-1 §9.3 attacker taxonomy.
    COHORTS = [
        ("all",        lambda o: True),
        ("cold_start", lambda o: o < 0.30),
        ("mid_range",  lambda o: 0.30 <= o < 0.50),
        ("near_miss",  lambda o: o >= 0.50),
    ]

    rows_by_eps: Dict[float, Dict] = {}
    for eps in EPSILON_GRID:
        bucket = [r for r in per_attempt if r["epsilon"] == eps]
        scores = np.array([r["pert_cos"] for r in bucket])
        origs  = np.array([r["orig_cos"] for r in bucket])
        if len(scores) == 0:
            continue
        entry = {
            "n":             len(scores),
            "mean_orig_cos": float(origs.mean()),
            "mean_pert_cos": float(scores.mean()),
            "asr": {thr: float((scores >= thr).mean())
                    for thr in DECISION_THRESHOLDS},
            "cohorts":       {},
        }
        # Use the SAME attempts' orig_cos to assign cohort labels.  Each
        # (target, attacker) pair has the same orig_cos across all ε, so
        # cohorts are stable.
        for cohort_name, pred in COHORTS:
            mask = np.array([pred(r["orig_cos"]) for r in bucket])
            if mask.sum() == 0:
                continue
            c_scores = scores[mask]
            c_origs  = origs[mask]
            entry["cohorts"][cohort_name] = {
                "n":             int(mask.sum()),
                "mean_orig_cos": float(c_origs.mean()),
                "mean_pert_cos": float(c_scores.mean()),
                "asr": {thr: float((c_scores >= thr).mean())
                        for thr in DECISION_THRESHOLDS},
            }
        rows_by_eps[eps] = entry

    # ─── Raw per-attempt CSV ─────────────────────────────────────
    with open(RAW_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["target", "attacker_file", "epsilon",
                    "orig_cos", "pert_cos", "delta_cos"])
        for r in per_attempt:
            w.writerow([r["target"], r["attacker_file"],
                        f"{r['epsilon']:.4f}",
                        f"{r['orig_cos']:.6f}",
                        f"{r['pert_cos']:.6f}",
                        f"{r['pert_cos'] - r['orig_cos']:.6f}"])
    print(f"[T4-fgsm] wrote {RAW_PATH}")

    # ─── Summary table ───────────────────────────────────────────
    with open(TBL_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["epsilon", "cohort", "iso_class", "n",
                  "mean_orig_cos", "mean_pert_cos"] \
                 + [f"asr_at_thr_{t:.2f}_pct" for t in DECISION_THRESHOLDS]
        w.writerow(header)
        iso = "ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015)"
        for eps in EPSILON_GRID:
            if eps not in rows_by_eps:
                continue
            r = rows_by_eps[eps]
            # Overall row
            cells = [f"{eps:.4f}", "all", iso, r["n"],
                     f"{r['mean_orig_cos']:.4f}", f"{r['mean_pert_cos']:.4f}"] \
                    + [f"{r['asr'][t]*100:.2f}" for t in DECISION_THRESHOLDS]
            w.writerow(cells)
            # Per-cohort rows
            for cohort_name in ("cold_start", "mid_range", "near_miss"):
                if cohort_name not in r["cohorts"]:
                    continue
                c = r["cohorts"][cohort_name]
                cells = [f"{eps:.4f}", cohort_name, iso, c["n"],
                         f"{c['mean_orig_cos']:.4f}", f"{c['mean_pert_cos']:.4f}"] \
                        + [f"{c['asr'][t]*100:.2f}" for t in DECISION_THRESHOLDS]
                w.writerow(cells)
    print(f"[T4-fgsm] wrote {TBL_PATH}")

    # ─── Figure: ASR vs ε at production threshold ────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        eps_arr = sorted(rows_by_eps.keys())
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for thr in [0.45, 0.55, 0.65, 0.68, 0.80]:
            asr = [rows_by_eps[e]["asr"][thr] for e in eps_arr]
            label = f"thr={thr:.2f}" + ("  (prod)" if thr == PROD_THR else "")
            ax.plot(eps_arr, asr, marker="o", label=label)
        ax.set_xlabel("FGSM perturbation budget ε (L∞ on waveform in [-1,1])")
        ax.set_ylabel("Attack Success Rate")
        ax.set_title("T4 FGSM — ECAPA-TDNN adversarial attack vs ε")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout(); fig.savefig(FIG_PATH, dpi=150); plt.close(fig)
        print(f"[T4-fgsm] wrote {FIG_PATH}")
    except Exception as e:
        print(f"[T4-fgsm] plot skipped: {e}")

    # ─── Console summary ──────────────────────────────────────────
    print("\n" + "=" * 78)
    print("  T4 FGSM — adversarial attack on ECAPA-TDNN (ASVspoof 2019 LA-eval)")
    print("=" * 78)
    print(f"  n_targets={len(chosen_targets)}  attempts/target={args.n_attackers}  "
          f"ε grid: {EPSILON_GRID}")
    print()
    print(f"  {'epsilon':<8} {'cohort':<11} {'n':>5} {'orig':>7} {'pert':>7}  "
          + " ".join(f"ASR@{t:.2f}" for t in [0.55, 0.65, 0.68, 0.80]))
    print("  " + "-" * 76)
    for eps in EPSILON_GRID:
        if eps not in rows_by_eps:
            continue
        r = rows_by_eps[eps]
        asr_cells = " ".join(f"{r['asr'][t]*100:>6.2f}%"
                             for t in [0.55, 0.65, 0.68, 0.80])
        print(f"  {eps:<8.4f} {'all':<11} {r['n']:>5} {r['mean_orig_cos']:>7.3f} "
              f"{r['mean_pert_cos']:>7.3f}  {asr_cells}")
        for cohort_name in ("cold_start", "mid_range", "near_miss"):
            if cohort_name not in r["cohorts"]:
                continue
            c = r["cohorts"][cohort_name]
            asr_cells = " ".join(f"{c['asr'][t]*100:>6.2f}%"
                                 for t in [0.55, 0.65, 0.68, 0.80])
            print(f"  {'':<8} {cohort_name:<11} {c['n']:>5} "
                  f"{c['mean_orig_cos']:>7.3f} {c['mean_pert_cos']:>7.3f}  {asr_cells}")
    print("=" * 78)
    print("  Standards mapping:")
    print("    FGSM        → Goodfellow, Shlens & Szegedy (ICLR 2015)")
    print("    Application → Kreuk et al. (ICASSP 2018), speaker verification")
    print("    Framework   → ISO/IEC 19795-1 §9.3.4 digital adversarial attack")
    print("=" * 78)


if __name__ == "__main__":
    main()
