"""
T4 fairness analysis — per-gender stratification of the ASVspoof 2019 LA
evaluation results.

Standards reference:
  - ISO/IEC 19795-1:2021 §9 (differential performance across subgroups)
  - ISO/IEC 19795-10 (demographic group variation, emerging)
  - NIST FRVT methodology (per-demographic stratified accuracy)

The gender split comes from the published protocol's
ASVspoof2019.LA.asv.eval.{female,male}.trn.txt files, NOT from any
choice we make.

Inputs (already produced by evaluate_asvspoof2019_la.py):
  chapter4_output/raw_csv/t4_asvspoof2019_la_scores.csv

Outputs:
  chapter4_output/tables/table_4_4_3_fairness_by_gender.csv
  chapter4_output/figures/fig_4_4_3_roc_by_gender.png
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from reporting.biometric_metrics import (
    auc, bootstrap_ci, eer, roc_curve, _eer_scalar, _auc_scalar,
)

PROTO_DIR  = Path(HERE) / "data" / "asvspoof2019_LA" / "LA" / "ASVspoof2019_LA_asv_protocols"
SCORES_CSV = Path(HERE) / "chapter4_output" / "raw_csv" / "t4_asvspoof2019_la_scores.csv"
TABLE_CSV  = Path(HERE) / "chapter4_output" / "tables" / "table_4_4_3_fairness_by_gender.csv"
ROC_FIG    = Path(HERE) / "chapter4_output" / "figures" / "fig_4_4_3_roc_by_gender.png"
TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
ROC_FIG.parent.mkdir(parents=True, exist_ok=True)

PROD_THR = 0.68


def build_gender_map() -> dict[str, str]:
    """Speaker -> 'female' | 'male' from the eval enrolment protocols."""
    out: dict[str, str] = {}
    for g in ("female", "male"):
        f = PROTO_DIR / f"ASVspoof2019.LA.asv.eval.{g}.trn.txt"
        if not f.exists():
            sys.exit(f"[T4-fair] missing protocol: {f}")
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split()
                if parts:
                    out[parts[0]] = g
    print(f"[T4-fair] gender map: {sum(1 for v in out.values() if v=='female')} female, "
          f"{sum(1 for v in out.values() if v=='male')} male")
    return out


def load_scores_with_gender(gender_map: dict[str, str]) -> dict[str, dict[str, list[float]]]:
    """Return {gender: {category: [scores]}}, where category is
    'bona_target' | 'bona_nontarget' | 'spoof' | 'spoof:<attack>'."""
    bucket: dict[str, dict[str, list[float]]] = {
        "female": {"bona_target": [], "bona_nontarget": [], "spoof": []},
        "male":   {"bona_target": [], "bona_nontarget": [], "spoof": []},
    }
    per_attack: dict[str, dict[str, list[float]]] = {
        "female": {}, "male": {},
    }

    if not SCORES_CSV.exists():
        sys.exit(f"[T4-fair] missing scores file: {SCORES_CSV}\n"
                 "         Run evaluate_asvspoof2019_la.py --phase score first.")

    skipped = 0
    with open(SCORES_CSV, encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            sp = row["claimed_speaker"]
            g = gender_map.get(sp)
            if g is None:
                skipped += 1
                continue
            s = float(row["cosine"])
            if row["attack"] == "bonafide":
                if row["key"] == "target":
                    bucket[g]["bona_target"].append(s)
                else:
                    bucket[g]["bona_nontarget"].append(s)
            else:
                bucket[g]["spoof"].append(s)
                per_attack[g].setdefault(row["attack"], []).append(s)
    if skipped:
        print(f"[T4-fair] skipped {skipped} rows with unknown speaker gender")

    print(f"[T4-fair] female: tgt={len(bucket['female']['bona_target']):,}  "
          f"nontgt={len(bucket['female']['bona_nontarget']):,}  "
          f"spoof={len(bucket['female']['spoof']):,}")
    print(f"[T4-fair] male  : tgt={len(bucket['male']['bona_target']):,}  "
          f"nontgt={len(bucket['male']['bona_nontarget']):,}  "
          f"spoof={len(bucket['male']['spoof']):,}")
    return bucket, per_attack


def metrics_for(bt: np.ndarray, bn: np.ndarray, sp: np.ndarray) -> dict:
    asv_eer_v, asv_thr = eer(bt, bn)
    asv_auc_v          = auc(bt, bn)
    spf_eer_v, _       = eer(bt, sp)

    asv_eer_pt, asv_eer_lo, asv_eer_hi = bootstrap_ci(_eer_scalar, bt, bn, n_boot=500)
    asv_auc_pt, asv_auc_lo, asv_auc_hi = bootstrap_ci(_auc_scalar, bt, bn, n_boot=500)
    spf_eer_pt, spf_eer_lo, spf_eer_hi = bootstrap_ci(_eer_scalar, bt, sp, n_boot=500)

    return {
        "n_target":     len(bt),
        "n_nontarget":  len(bn),
        "n_spoof":      len(sp),
        "asv_eer":      asv_eer_v,
        "asv_eer_ci":   (asv_eer_lo, asv_eer_hi),
        "asv_auc":      asv_auc_v,
        "asv_auc_ci":   (asv_auc_lo, asv_auc_hi),
        "asv_eer_thr":  asv_thr,
        "spf_eer":      spf_eer_v,
        "spf_eer_ci":   (spf_eer_lo, spf_eer_hi),
        "spf_far_prod": float((sp >= PROD_THR).mean()),
        "bpcer_prod":   float((bt <  PROD_THR).mean()),
    }


def plot_overlaid_roc(bucket: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    colours = {"female": "#cc3366", "male": "#3366cc"}
    for g in ("female", "male"):
        bt = np.asarray(bucket[g]["bona_target"], dtype=np.float64)
        bn = np.asarray(bucket[g]["bona_nontarget"], dtype=np.float64)
        if len(bt) < 2 or len(bn) < 2:
            continue
        r   = roc_curve(bt, bn)
        eer_v, _ = eer(bt, bn)
        auc_v    = auc(bt, bn)
        ax.plot(r.far, r.tpr,
                color=colours[g],
                label=f"{g}  EER={eer_v*100:.2f}%  AUC={auc_v:.4f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.7, alpha=0.5)
    ax.set_xlabel("False Accept Rate (FAR)")
    ax.set_ylabel("True Accept Rate (1 − FRR)")
    ax.set_title("T4 fairness — ECAPA ASV ROC per gender (2019 LA-eval)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def main() -> None:
    gmap = build_gender_map()
    bucket, per_attack = load_scores_with_gender(gmap)

    results: dict[str, dict] = {}
    for g in ("female", "male"):
        bt = np.asarray(bucket[g]["bona_target"],    dtype=np.float64)
        bn = np.asarray(bucket[g]["bona_nontarget"], dtype=np.float64)
        sp = np.asarray(bucket[g]["spoof"],          dtype=np.float64)
        results[g] = metrics_for(bt, bn, sp)

    # Demographic-parity gaps (absolute differences).
    gap = {
        "asv_eer":      abs(results["female"]["asv_eer"]      - results["male"]["asv_eer"]),
        "spf_eer":      abs(results["female"]["spf_eer"]      - results["male"]["spf_eer"]),
        "spf_far_prod": abs(results["female"]["spf_far_prod"] - results["male"]["spf_far_prod"]),
        "bpcer_prod":   abs(results["female"]["bpcer_prod"]   - results["male"]["bpcer_prod"]),
    }

    # Per-attack SPF-FAR per gender at production threshold.
    per_attack_rows = []
    attacks = sorted(set(per_attack["female"].keys()) | set(per_attack["male"].keys()))
    for atk in attacks:
        f_scores = np.asarray(per_attack["female"].get(atk, []))
        m_scores = np.asarray(per_attack["male"].get(atk, []))
        f_far = float((f_scores >= PROD_THR).mean()) if len(f_scores) else float("nan")
        m_far = float((m_scores >= PROD_THR).mean()) if len(m_scores) else float("nan")
        per_attack_rows.append((atk, len(f_scores), f_far, len(m_scores), m_far,
                                abs(f_far - m_far) if np.isfinite(f_far) and np.isfinite(m_far) else float("nan")))

    # ─── Write table ─────────────────────────────────────────────
    with open(TABLE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "female", "female_ci_lo", "female_ci_hi",
                    "male", "male_ci_lo", "male_ci_hi",
                    "abs_gap", "note"])
        for key, label in [
            ("asv_eer", "ASV_EER_pct"),
            ("asv_auc", "ASV_AUC"),
            ("spf_eer", "SPF_EER_pct"),
        ]:
            f_pt = results["female"][key]
            m_pt = results["male"][key]
            f_lo, f_hi = results["female"].get(f"{key}_ci", (float("nan"), float("nan")))
            m_lo, m_hi = results["male"].get(f"{key}_ci",   (float("nan"), float("nan")))
            scale = 100 if "pct" in label else 1.0
            w.writerow([label,
                        f"{f_pt*scale:.3f}", f"{f_lo*scale:.3f}", f"{f_hi*scale:.3f}",
                        f"{m_pt*scale:.3f}", f"{m_lo*scale:.3f}", f"{m_hi*scale:.3f}",
                        f"{abs(f_pt-m_pt)*scale:.3f}",
                        "500-resample bootstrap 95% CI"])
        w.writerow(["SPF_FAR_at_prod_thr_pct",
                    f"{results['female']['spf_far_prod']*100:.3f}", "", "",
                    f"{results['male']['spf_far_prod']*100:.3f}", "", "",
                    f"{gap['spf_far_prod']*100:.3f}",
                    f"prod thr={PROD_THR}"])
        w.writerow(["BPCER_at_prod_thr_pct",
                    f"{results['female']['bpcer_prod']*100:.3f}", "", "",
                    f"{results['male']['bpcer_prod']*100:.3f}", "", "",
                    f"{gap['bpcer_prod']*100:.3f}",
                    "bona-target rejection at prod thr"])
        w.writerow(["n_target",       results["female"]["n_target"],    "", "",
                                      results["male"]["n_target"],      "", "", "", ""])
        w.writerow(["n_nontarget",    results["female"]["n_nontarget"], "", "",
                                      results["male"]["n_nontarget"],   "", "", "", ""])
        w.writerow(["n_spoof",        results["female"]["n_spoof"],     "", "",
                                      results["male"]["n_spoof"],       "", "", "", ""])
        w.writerow([])
        w.writerow(["per_attack", "n_female", "spf_far_female_pct",
                    "n_male", "spf_far_male_pct", "abs_gap_pct"])
        for atk, nf, ff, nm, mf, dlt in per_attack_rows:
            w.writerow([atk, nf, f"{ff*100:.3f}", nm, f"{mf*100:.3f}",
                        f"{dlt*100:.3f}" if np.isfinite(dlt) else ""])
    print(f"[T4-fair] wrote {TABLE_CSV}")

    plot_overlaid_roc(bucket, ROC_FIG)
    print(f"[T4-fair] wrote {ROC_FIG}")

    # ─── Console summary ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  T4 fairness — per-gender stratification (ASVspoof 2019 LA-eval)")
    print("=" * 70)
    print(f"  {'metric':<24}  {'female':>14}  {'male':>14}  {'|gap|':>10}")
    print(f"  {'-'*24}  {'-'*14}  {'-'*14}  {'-'*10}")
    print(f"  {'ASV EER %':<24}  "
          f"{results['female']['asv_eer']*100:>8.3f} ±{(results['female']['asv_eer_ci'][1]-results['female']['asv_eer_ci'][0])*50:>4.2f}  "
          f"{results['male']['asv_eer']*100:>8.3f} ±{(results['male']['asv_eer_ci'][1]-results['male']['asv_eer_ci'][0])*50:>4.2f}  "
          f"{gap['asv_eer']*100:>9.3f}")
    print(f"  {'SPF EER %':<24}  "
          f"{results['female']['spf_eer']*100:>8.3f} ±{(results['female']['spf_eer_ci'][1]-results['female']['spf_eer_ci'][0])*50:>4.2f}  "
          f"{results['male']['spf_eer']*100:>8.3f} ±{(results['male']['spf_eer_ci'][1]-results['male']['spf_eer_ci'][0])*50:>4.2f}  "
          f"{gap['spf_eer']*100:>9.3f}")
    print(f"  {'SPF-FAR @ prod thr %':<24}  "
          f"{results['female']['spf_far_prod']*100:>14.3f}  "
          f"{results['male']['spf_far_prod']*100:>14.3f}  "
          f"{gap['spf_far_prod']*100:>9.3f}")
    print(f"  {'BPCER @ prod thr %':<24}  "
          f"{results['female']['bpcer_prod']*100:>14.3f}  "
          f"{results['male']['bpcer_prod']*100:>14.3f}  "
          f"{gap['bpcer_prod']*100:>9.3f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
