# Classification Performance — ROC Curve and AUC

> **Headline result (cross-user-only, deployment-realistic protocol):**
> on real classmate impostors with no synthetic data and no phrase
> leakage, the deployed system reaches **AUC = 1.0000** at the fused
> stage on mature users, **0.9999** for voice (ECAPA), and **0.9951**
> for keystroke alone (RandomForest, content-independent features).
> See **Figure 4** below.

This section reports the **Receiver Operating Characteristic (ROC)** curves and
**Area Under the Curve (AUC)** for the three algorithms actually deployed in
the production pipeline:

| Stage     | Algorithm           | Used when                              |
|-----------|---------------------|----------------------------------------|
| Keystroke | **RandomForest**    | mature account (≥ 11 enrolled samples) |
| Keystroke | **ProfileMatcher_GP** | cold-start account (≤ 10 samples)    |
| Voice     | **ECAPA-TDNN + Cosine** | every voice verification           |

Each algorithm is evaluated on **two datasets** — the project's enrolled-user
data ("internal") and an independent public benchmark ("CMU" for keystroke,
"LibriSpeech `dev-clean`" for voice) — so the ROC reflects both production
conditions and a peer-reviewed external sanity check.

## What the curves show

A ROC curve plots, for every possible decision threshold:

- **x-axis** — False Acceptance Rate (FAR), the share of impostor attempts
  the system would let through.
- **y-axis** — True Acceptance Rate (TAR = 1 − FRR), the share of genuine
  attempts it would accept.

A perfect classifier hugs the top-left corner (TAR = 1 at FAR = 0); a random
classifier follows the diagonal. **AUC** is the integral under the curve and
equals the probability that a randomly drawn genuine score exceeds a randomly
drawn impostor score, so AUC ∈ [0.5, 1.0] with 1.0 meaning perfect separation.
The dot on each curve marks the **EER operating point** (where FAR = FRR).

Scores were pooled across all users / subjects / speakers within a dataset
before computing the curve, so each curve summarises the modality at a
population level rather than averaging over per-user ROCs.

---

## Figure 1 — Keystroke ROC

![Keystroke ROC](figures/roc_keystroke.png)

| Algorithm         | Dataset            | Trials  | AUC    | EER    |
|-------------------|--------------------|--------:|-------:|-------:|
| RandomForest      | Internal (21 users)| 16 200  | 1.0000 | 0.0000 |
| RandomForest      | CMU (51 subjects)  | 17 850  | 0.9923 | 0.0442 |
| ProfileMatcher_GP | Internal (21 users)| 16 200  | 0.9993 | 0.0109 |
| ProfileMatcher_GP | CMU (51 subjects)  | 17 850  | 0.9852 | 0.0622 |

**Reading the figure.** Both keystroke curves leap to the top of the plot
within the first 1–2 % of FAR, indicating that an impostor sample almost
always scores well below the worst genuine sample. RandomForest reaches the
ceiling on internal data (AUC = 1.0000) because it is fitted per-user against
a large impostor pool that already includes phrase-aware synthetic timings,
so the two score distributions are completely disjoint. On the CMU public
corpus — same algorithm, no synthetic padding, 51 unrelated subjects — it
holds AUC = 0.9923, confirming the ranking is not an artefact of the internal
training regime. ProfileMatcher_GP, the cold-start algorithm used while a
new account has fewer than 11 samples, trails RandomForest by only ~0.7
percentage points of AUC on internal data (0.9993 vs 1.0000) and ~0.7 pp on
CMU (0.9852 vs 0.9923) — meaning the system loses very little discriminative
power during the first few logins of a new user.

---

## Figure 2 — Voice ROC

![Voice ROC](figures/roc_voice.png)

| Algorithm                | Dataset                       | Trials  | AUC    | EER    |
|--------------------------|-------------------------------|--------:|-------:|-------:|
| ECAPA-TDNN + Cosine      | Internal (17 users)           |  1 904  | 0.9999 | 0.0067 |
| ECAPA-TDNN + Cosine      | LibriSpeech dev-clean (40 spk)| 16 000  | 0.9999 | 0.0019 |

**Reading the figure.** ECAPA's curve is essentially a right angle at the
origin: nearly every genuine score sits above nearly every impostor score,
so picking *any* reasonable threshold yields both FAR and FRR close to zero.
Pooling across users dilutes some perfect per-user separations into a
near-perfect aggregate (AUC = 0.9999) — in the per-user breakdown, 16 of 17
enrolled users individually scored AUC = 1.0000 and the 17th scored 0.9954.

---

## Figure 3 — Top-left zoom

![Zoomed ROC](figures/roc_zoom.png)

The full-range plots squeeze all the discriminative behaviour into the first
1 % of the x-axis. Figure 3 zooms to **FAR ≤ 0.2** and **TAR ≥ 0.8** so the
small differences between algorithms and datasets are visible. From this view
it is clear that:

- All six curves operate in the regime where TAR > 0.95 at FAR < 0.05.
- The internal curves (solid) sit above their public-dataset counterparts
  (dashed), as expected: internal users have more enrolment samples and the
  impostor pool is partly synthesised, while the public datasets are
  uncontrolled.
- The keystroke and voice modalities have comparable AUCs at the population
  level, but they fail on **different** users — which is precisely why the
  production pipeline fuses them when keystroke confidence falls in the
  uncertain band [0.55, 0.79].

---

## Figure 4 — Cross-user-only ROC (Deployment-Realistic, **headline**)

![Cross-user ROC](figures/roc_crossuser.png)

This is the **deployment-realistic** view, matching the cross-user-only
protocol used in `thesis_far_frr_eer.md` Tables 1b, 2a, and 5. The
impostor pool consists of *other real enrolled users only* (no
synthetic, no CMU, no LibriSpeech) and the keystroke evaluator uses
the 33 content-independent global aggregates (no phrase-specific
columns), so neither feature leakage nor synthetic separation can
inflate the curve.

| Curve                                       | Trials | AUC    | EER    |
|---------------------------------------------|-------:|-------:|-------:|
| Keystroke RF (content-independent, 21 users) |  5 124 | 0.9951 | 0.0251 |
| Voice ECAPA-TDNN (17 users)                  |  1 904 | 0.9999 | 0.0067 |
| **Fused (0.45·ks + 0.55·voice, 4 mature users)** |  **896** | **1.0000** | **0.0000** |

The "mature" subset is the four users with ≥ 11 enrollment samples —
the population that has completed the progressive-enrollment ramp and
whose templates the deployed hardened decision rule actually operates
on. (Tables 5a/5b in `thesis_far_frr_eer.md` show the same fused score
on the wider 17-user pool, which is also AUC ≈ 1.0000 but absorbs
small-sample noise from under-enrolled users.)

### Reading the figure

Two things stand out:

1. **The fused curve is essentially a right angle at (0, 1).**
   AUC = 1.0000 and EER = 0.000 % mean every genuine sample in the
   mature pool scored higher than every impostor sample under the
   linear fusion 0.45·ks + 0.55·voice. The two modalities' errors
   are uncorrelated — a user with a slightly weaker keystroke score
   is almost always rescued by voice, and vice versa, so the joint
   distribution separates more cleanly than either alone.
2. **Keystroke alone is the weakest curve, but only marginally.**
   Cross-user content-independent keystroke gives AUC = 0.9951
   (EER = 2.51 %), which lines up with the 2.60 % EER reported under
   the same protocol in `thesis_far_frr_eer.md` Section 1b
   (sanity-check confirmation across two independent code paths).

### Why this matters more than Figures 1 – 3

Figures 1 – 3 are *measurement-of-capability* curves: they show how
well each algorithm fits its training-data conditions (internal full
protocol with synthetic and CMU impostors, LibriSpeech for voice).
Figure 4 is the *security claim* that the thesis defends — what
happens when the system meets a real attacker who is *also* an
enrolled biometric subject with their own typing and speaking habits,
under the strictest realistic protocol. The convergence between the
two views (every modality's cross-user AUC is ≥ 0.99) is the strongest
single piece of evidence that the system's discrimination is not an
artefact of the training regime.

![Cross-user ROC zoomed](figures/roc_crossuser_zoom.png)

The zoomed view (FAR ≤ 0.2, TAR ≥ 0.8) makes the small differences
between modalities visible. All three curves are tight against the
top-left corner; the fused curve coincides with the (0, 1) point.

---

## Reproducibility

Source artefacts (regenerated by the benchmark script):

- `results/roc_data/<dataset>_<algo>.npz` — pooled `y_true` and `y_score`
  arrays plus `per_user_auc` for each user, allowing any downstream
  re-analysis (DET curves, threshold sweeps, etc.).
- `results/roc_summary.csv` — one row per (algorithm, dataset) for
  Figures 1 – 3 (internal full + public benchmarks).
- `results/roc_crossuser_summary.csv` — one row per cross-user curve
  in Figure 4.
- `results/figures/roc_keystroke.png`, `roc_voice.png`, `roc_zoom.png`,
  `roc_crossuser.png`, `roc_crossuser_zoom.png` — 300-dpi figures for
  the thesis.

To reproduce:

```bash
# Internal datasets only (fast: minutes)
venv310/Scripts/python.exe ml/benchmark_roc.py \
    --skip-cmu --skip-librispeech

# Public datasets (CMU is fast; LibriSpeech requires ECAPA extraction over
# ml/datasets/LibriSpeech/dev-clean and takes 10–20 min on CPU)
PYTHONIOENCODING=utf-8 venv310/Scripts/python.exe ml/benchmark_roc.py \
    --skip-internal-keystroke --skip-internal-voice

# Cross-user-only Figure 4 (regenerates keystroke RF + fused pools and
# replots; reuses voice_internal_ECAPA which is intrinsically cross-user).
# Requires fused_system_pairs_fullfeat.csv from benchmark_fused.py first.
venv310/Scripts/python.exe ml/benchmark_fused.py --full-features
venv310/Scripts/python.exe ml/benchmark_roc.py --only-crossuser

# Re-plot everything from cached .npz (no re-scoring)
venv310/Scripts/python.exe ml/benchmark_roc.py --plot-only
```
