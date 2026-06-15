# Jessica thesis sample — separated PNGs

User: `jessicamaenayve@gmail.com`
Generated: 2026-05-07
Source data: 4 auth-stage attempts (3 granted + 1 denied) on 2026-05-07.

## Live-logged scores (auth_events.log)

| Attempt | Time (PHT) | Model A (rf) | Model B (rf_pi) | Mahalanobis | Result |
|---|---|---|---|---|---|
| Genuine #1 | 18:51:00 | 0.995 | **0.948** | 7.61e-01 | granted |
| Genuine #2 | 18:51:55 | 1.000 | **0.989** | 7.90e-01 | granted |
| Genuine #3 | 18:52:24 | 1.000 | **0.988** | 7.33e-01 | granted |
| **Impostor** | 18:57:19 | 0.862 | **0.038** | 2.09e-13 | denied |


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
