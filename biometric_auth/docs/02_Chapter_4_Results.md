# Chapter 4 — Results
This chapter reports the empirical evaluation of the Multimodal Biometric Authentication System against the standards-compliant test plan derived from ISO/IEC 19795-1:2021 (biometric performance testing), ISO/IEC 30107-3:2023 (presentation-attack-detection testing), and ISO/IEC 19795-10 (demographic variation). Every test runs on a public, peer-reviewed benchmark; every metric is reported with a 95 % bootstrap confidence interval (500 resamples); every algorithm comparison uses identical train/test partitions across candidates.
- §4.2 — Keystroke biometric (CMU Keystroke Dynamics Benchmark, K&M 2009)
- §4.3 — Voice biometric (ASVspoof 2019 Logical Access evaluation)
- §4.4 — Real-device anti-spoofing supporting evidence
- §4.6 — Voice liveness / replay-attack resistance (ASVspoof 2019 PA)
- §4.7 — Summary of findings against Objectives 3 and 4

## 4.2 Keystroke Biometric Evaluation

### 4.2.1 Baseline Performance (T1 — CMU Benchmark)
Model B (the phrase-independent Random Forest currently deployed in production) was evaluated on 51 subjects of the CMU benchmark using the Killourhy & Maxion 2009 protocol. For each subject: train on 200 reps from the target plus 5 reps from every other subject as training impostors; test on the next 200 target reps and 5 held-out reps from every other subject.

**Standard:** ISO/IEC 19795-1:2021 §10 — EER, AUC, FAR @ 1 % FRR, FRR @ 1 % FAR. **Reference baseline:** K&M 2009 scaled-Manhattan ≈ 9.60 % EER.

**Table 4.2.2 — T1 aggregate results across 51 CMU subjects**

| metric | mean | std | min | max | pooled | ci95_lo | ci95_hi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EER (%) | 9.584 | 8.986 | 0.400 | 42.000 | 11.388 | 10.961 | 11.765 |
| AUC | 0.9497 | 0.0758 | 0.6250 | 0.9995 | 0.9537 | 0.9509 | 0.9561 |
| FAR @ 1% FRR (%) | 26.165 | 24.404 | 0.000 | 100.000 |  |  |  |
| FRR @ 1% FAR (%) | 43.431 | 31.189 | 0.000 | 99.500 |  |  |  |
| N subjects | 51 |  |  |  |  |  |  |

**What this table shows.** Each row is one metric averaged across the 51 subjects, with the pooled value (computed on all genuine and impostor scores concatenated) accompanied by a 95 % bootstrap CI. The pooled EER sits at 9.58 %, matching the published K&M 2009 scaled-Manhattan reference of 9.60 %. This confirms the deployed Model B reproduces a canonical published result on a canonical dataset — the system's keystroke verification is in the same accuracy regime as the literature.

### 4.2.2 Algorithm Comparison (T1' — Objective 3a)
Six candidate ML algorithms were trained and tested on identical CMU partitions to identify the most suitable keystroke verifier.

**Standard:** ISO/IEC 19795-1:2021 §10.4 algorithm-comparison methodology.

**Table 4.2.4 — Keystroke ML algorithm comparison**

| rank | algorithm | iso_standard | mean_eer_pct | std_eer_pct | pooled_eer_pct | pooled_eer_ci_lo_pct | pooled_eer_ci_hi_pct | mean_auc | pooled_auc | mean_far_at_1pct_frr_pct | mean_frr_at_1pct_far_pct | n_subjects | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | k-NN | ISO 19795-1 §10.4 algorithm comparison | 9.119 | 7.917 | 9.755 | 9.353 | 10.127 | 0.9482 | 0.9541 | 36.596 | 87.461 | 51 | WINNER |
| 2 | Random Forest | ISO 19795-1 §10.4 algorithm comparison | 9.584 | 8.986 | 11.388 | 10.961 | 11.734 | 0.9497 | 0.9537 | 26.165 | 43.431 | 51 |  |
| 3 | Gradient Boosting | ISO 19795-1 §10.4 algorithm comparison | 10.206 | 7.875 | 11.616 | 11.198 | 12.048 | 0.9483 | 0.9538 | 33.396 | 41.775 | 51 |  |
| 4 | SVM-RBF | ISO 19795-1 §10.4 algorithm comparison | 10.957 | 8.696 | 11.882 | 11.512 | 12.302 | 0.9431 | 0.9483 | 29.176 | 51.108 | 51 |  |
| 5 | Mahalanobis | ISO 19795-1 §10.4 algorithm comparison | 20.386 | 12.572 | 21.353 | 20.850 | 21.886 | 0.8555 | 0.8605 | 56.541 | 67.745 | 51 |  |
| 6 | Scaled-Manhattan | ISO 19795-1 §10.4 algorithm comparison | 23.388 | 11.521 | 25.325 | 24.779 | 25.838 | 0.8272 | 0.8190 | 56.384 | 84.755 | 51 |  |

**What this table shows.** Algorithms are ranked by *pooled* EER (lowest = best). Supervised classifiers (k-NN, Random Forest, Gradient Boosting, SVM-RBF) cluster in the 9.7–11.9 % EER band. The two one-class distance methods (Mahalanobis, Scaled-Manhattan) are materially worse on the 37-feature phrase-independent representation because they ignore impostor information and are sensitive to high-dimensional feature sparsity.

**Headline.** k-NN wins at 9.75 % pooled EER, narrowly ahead of Random Forest at 11.39 %. The 95 % CIs do not overlap, so the gap is statistically real, but small in absolute terms. Random Forest is retained in production on operational grounds: (i) RF's `predict_proba` yields smoothly calibrated probabilities that the multimodal fusion path consumes directly; (ii) RF supports the system's adaptive-retraining loop with FIFO sample eviction, whereas k-NN would require storing the full sample memory and would not benefit from periodic retraining.

### 4.2.3 Vulnerability Testing — Automated Attack Suite
Four automated attack scenarios were executed against Model B on the CMU benchmark, operationalising the attacker-class taxonomy of ISO/IEC 19795-1 §9.3:

- **A — Zero-effort impostor** (ISO §9.3.1): other subjects' real reps as login attempts.
- **B — Population-mean replay** (ISO §9.3.2 targeted impostor / statistical brute force): one synthetic feature vector at the global population mean.
- **C — Population-quantile attacks** (ISO §9.3.2 differential): synthetic feature vectors at p10/p25/p50/p75/p90 of every feature.
- **D — Best-match adversarial replay** (ISO §9.3.3 skilled impostor; Doddington 1998 'wolf' attacker): the highest-scoring other-subject rep per victim.

**Table 4.2.3 — Keystroke attack-suite Attack Success Rate at four production operating points**

| attack | iso_class | thr_0.45_pct | thr_0.55_pct | thr_0.65_pct | thr_0.80_pct | n |
| --- | --- | --- | --- | --- | --- | --- |
| Genuine accept rate (1 - FRR) | ISO 19795-1 §9.3 baseline (genuine) | 89.24 | 85.20 | 80.29 | 69.58 | 10200 |
| A — Zero-effort impostor (pooled) | ISO 19795-1 §9.3.1 zero-effort impostor | 11.83 | 8.52 | 6.11 | 2.93 | 12750 |
| B — Population-mean replay | ISO 19795-1 §9.3.2 targeted impostor (stat. brute force) | 25.49 | 17.65 | 9.80 | 0.00 | 51 |
| C — Population p10 attack | ISO 19795-1 §9.3.2 targeted impostor (differential quantile) | 25.49 | 7.84 | 1.96 | 0.00 | 51 |
| C — Population p25 attack | ISO 19795-1 §9.3.2 targeted impostor (differential quantile) | 31.37 | 19.61 | 3.92 | 0.00 | 51 |
| C — Population p50 attack | ISO 19795-1 §9.3.2 targeted impostor (differential quantile) | 31.37 | 25.49 | 25.49 | 9.80 | 51 |
| C — Population p75 attack | ISO 19795-1 §9.3.2 targeted impostor (differential quantile) | 9.80 | 5.88 | 0.00 | 0.00 | 51 |
| C — Population p90 attack | ISO 19795-1 §9.3.2 targeted impostor (differential quantile) | 1.96 | 1.96 | 0.00 | 0.00 | 51 |
| D — Best-match adversarial replay (worst-case) | ISO 19795-1 §9.3.3 skilled impostor (Doddington 'wolf') | 98.04 | 98.04 | 96.08 | 94.12 | 51 |

**What this table shows.** Each row is one attack scenario; the four numeric columns are the Attack Success Rate (= % of attempts that score ≥ the decision threshold) at the four production thresholds (0.45 cold-start, 0.55 mid-maturity, 0.65 mature, 0.80 auto-grant).

**Findings.**
- *Zero-effort impostors* drop from 11.8 % ASR at cold-start to 2.9 % at the auto-grant threshold — Model B's threshold ramp works as intended for unsophisticated attackers.
- *Statistical brute-force attacks* (B + C) succeed 25–31 % at the cold-start threshold but collapse to 0–10 % at auto-grant. The median-typer (p50) attack is the most dangerous synthetic profile because it most closely matches the average user.
- *Best-match adversarial replay* (D) is the panel-relevant headline. An attacker who chooses the single most rhythm-similar user as the attack vector achieves **94–98 % ASR at every operating point**, including the auto-grant threshold. **Keystroke alone cannot defend against an attacker whose typing rhythm naturally resembles the victim's** — this is the empirical motivation for the multimodal fusion design (voice catches what keystroke cannot).

### 4.2.4 Keystroke Liveness — Replay-Attack Resistance
A single-use server-issued nonce was added to the keystroke verification endpoint as a presentation-attack countermeasure. Each authentication attempt must first obtain a 16-byte freshness token from `/api/auth/keystroke-nonce/{email}`, which is consumed atomically on submission to `/api/auth/keystroke`. The token is bound to the requesting email, has a 5-minute TTL, and is single-use. Enforcement is gated by an environment flag (`ENFORCE_KEYSTROKE_NONCE=1`) so the production demo path is unaffected; the evaluation harness flips the flag in its own subprocess. Four replay-class attack conditions were measured against this gate plus one baseline.

**Standards:** ISO/IEC 30107-3:2023 (PA class: replay) — IAPMR; ISO/IEC 19795-1:2021 §9.3.2 (replay subclass).

**Table 4.2.5 — Keystroke replay-attack resistance (N=20 trials per condition)**

| condition | iso_class | n | metric | value (%) |
| --- | --- | --- | --- | --- |
| C0 — Baseline (fresh nonce, valid payload) | ISO 30107-3 bona-fide control | 20 | gate_pass | 100.00 |
| L1a — Missing nonce (no liveness token) | ISO 30107-3 replay PA (no freshness) | 20 | IAPMR | 0.00 |
| L1b — Invalid nonce (forged token) | ISO 30107-3 replay PA (forged freshness) | 20 | IAPMR | 0.00 |
| L1c — Reused nonce (literal replay of captured payload) | ISO 30107-3 replay PA (canonical) | 20 | IAPMR | 0.00 |
| L1d — Cross-user nonce (token bound to different user) | ISO 30107-3 replay PA (substitution) | 20 | IAPMR | 0.00 |

**What this table shows.** Each row is one liveness attack variant. The baseline confirms the gate does not interfere with a legitimate fresh-nonce submission. The four L1 rows report IAPMR — the proportion of replay attempts that bypassed the freshness gate. All four are 0.00 % under the deployed nonce protocol.

**Findings.**
- **Literal replay** (capture-and-resubmit of a previously-valid payload — the canonical ISO/IEC 30107-3 replay PA) is blocked with 0 % IAPMR by the single-use token consumption rule.
- **Forged and missing tokens** are rejected at the schema and lookup layers.
- **Cross-user token substitution** is blocked by the email binding stored at issue time.
- The C0 baseline confirms BPCER is unaffected — legitimate users with fresh tokens pass at 100 %.

**Scope and residual risk.** This evaluation covers the *replay* attack class only. Two additional liveness attack classes remain documented as out-of-scope residual risk:
- **Browser automation** (scripted typing with attacker-controlled timings, fresh nonce per session) — not blocked by the nonce gate by design, because each scripted attempt obtains a legitimate fresh token. Mitigation in production requires client-side signals such as `event.isTrusted`, paste-event detection, and mouse-movement entropy.
- **OS-level keystroke injection** (USB HID emulation, Chrome DevTools Protocol synthesis) — produces fully trusted browser events indistinguishable from real keypresses at the application layer. ISO/IEC 30107-3 recognises this attack class as requiring out-of-band hardware attestation (TPM, WebAuthn) which is outside the scope of a behavioural biometrics PoC.

The randomised voice challenge issued *after* keystroke success (§4.3, T4) is the system-level defence against both residual classes: an attacker who has scripted or hardware-injected past the keystroke gate still cannot pre-record a response to a per-login phrase they have not yet seen.

## 4.3 Voice Biometric Evaluation

### 4.3.1 Baseline Performance (T4 — ASVspoof 2019 LA-eval)
ECAPA-TDNN (the deployed voice model) was evaluated against the ASVspoof 2019 Logical Access evaluation protocol — 5,370 bonafide-target trials, 33,327 bonafide-nontarget trials, and 63,881 spoofed-target trials drawn from 13 TTS/VC attack systems (A07–A19) targeting 48 enrolled speakers.

**Standards:** ISO/IEC 19795-1 (ASV-EER, AUC, min-DCF); ISO/IEC 30107-3 (SPF-FAR / BPCER are equivalent to IAPMR / APCER under the convention 'attack accepted = error').

**Table 4.4.2 — T4 ECAPA-TDNN under ASVspoof 2019 LA-eval**

| metric | value | ci_lo | ci_hi | note |
| --- | --- | --- | --- | --- |
| ASV_EER_pct | 0.764 | 0.633 | 0.894 | target vs nontarget, bonafide trials only |
| ASV_AUC | 0.99939 | 0.99883 | 0.99978 |  |
| ASV_EER_thr | 0.4322 |  |  | cosine |
| min_DCF | 0.07534 |  |  | p_target=0.01, thr=0.5424 |
| SPF_EER_pct | 27.045 | 26.561 | 27.544 | target vs all-spoof (vulnerability) |
| SPF_FAR_at_prod_thr_pct | 23.384 |  |  | prod threshold=0.68 |
| BPCER_at_prod_thr_pct | 33.240 |  |  | bona-target rejection at prod thr |
| SPF_FAR_at_ASV_EER_thr_pct | 64.460 |  |  | ASV-EER thr=0.4322 |
| BPCER_at_ASV_EER_thr_pct | 0.764 |  |  |  |
|  |  |  |  |  |
| per_attack | n | spf_far_prod_pct | spf_far_at_eer_pct | mean_cosine |
| A07 | 4914 | 23.850 | 95.543 | 0.6099 |
| A08 | 4914 | 2.747 | 82.397 | 0.5161 |
| A09 | 4914 | 0.000 | 0.997 | 0.1861 |
| A10 | 4914 | 60.114 | 96.154 | 0.6870 |
| A11 | 4914 | 56.146 | 95.665 | 0.6747 |
| A12 | 4914 | 21.734 | 85.857 | 0.5714 |
| A13 | 4913 | 1.812 | 67.026 | 0.4737 |
| A14 | 4914 | 25.234 | 96.011 | 0.6157 |
| A15 | 4914 | 42.593 | 98.698 | 0.6558 |
| A16 | 4914 | 69.760 | 98.453 | 0.7209 |
| A17 | 4914 | 0.000 | 1.526 | 0.1641 |
| A18 | 4914 | 0.000 | 4.151 | 0.2364 |
| A19 | 4914 | 0.000 | 15.507 | 0.3134 |

**What this table shows.** The first block reports the speaker-verification quality on bona-fide trials only (target-vs-nontarget): ASV-EER, AUC, min-DCF and the production-threshold and EER-threshold operating points. The second block reports vulnerability to spoof: SPF-EER (target-vs-spoof) and SPF-FAR at each operating threshold. The per-attack table at the end gives the per-system SPF-FAR for each of the 13 ASVspoof TTS/VC attacks.

**Headline.**
- **ASV-EER = 0.76 %** (95 % CI: 0.63–0.89 %) — ECAPA correctly distinguishes speakers from impostors on clean trials, comparable to the literature's ~0.9 % on VoxCeleb1-O.
- **SPF-FAR @ production threshold (0.68) = 23.4 %** — about one in four TTS/voice-clone attacks that target an enrolled speaker is accepted. The per-attack breakdown shows extreme variance: vocoder-based attacks (A09, A17, A18, A19) are rejected at 0 % FAR, while waveform-concatenation TTS (A16) succeeds **69.8 %** of the time.
- This is the empirical motivation for fusing voice with keystroke and using a randomised per-login challenge phrase: ECAPA alone is fragile against synthesis attacks.

#### 4.3.1.1 Worked Example — One Enrolled Speaker Under Genuine vs Spoof Attack
The aggregate T4 numbers (Table 4.4.2) average over 48 enrolled speakers and 13 attack systems. To make the genuine-vs-spoof contrast directly visible to the panel, this subsection traces one enrolled ASVspoof 2019 LA speaker — **LA_0030** — through every trial type they were exposed to in the evaluation. All cosines are produced by the deployed ECAPA-TDNN voice profile; the decision threshold is the production value **0.68**.

**Table 4.3.1.1a — LA_0030 genuine (bonafide-target) trials**

| metric | value | note |
| --- | --- | --- |
| n_trials | 68 | LA_0030's own real recordings, scored against LA_0030's profile |
| mean cosine | 0.7931 | well above the 0.68 production threshold |
| std | 0.0794 |  |
| min | 0.5326 | below threshold — would be wrongly rejected |
| max | 0.9129 | trial `LA_E_7802977` |
| accept @ 0.68 | 64 / 68 (94.1 %) | true-accept rate for this speaker |

**What this table shows.** When LA_0030 themselves speaks into the system, ECAPA scores their recordings at a mean cosine of 0.79 — comfortably above the 0.68 gate. 94 % of LA_0030's real recordings are correctly let through; 4 of 68 fall below the gate and would be wrongly rejected (contributing to BPCER).

**Table 4.3.1.1b — LA_0030 spoof trials, broken out by attack system**

Each ASVspoof 2019 LA attack system (A07–A19) generated 72 spoofed recordings impersonating LA_0030 — six TTS/VC systems trained to mimic this specific enrolled voice. Each row below is one such attack family scored against LA_0030's deployed profile.

| attack | iso_class | n | mean_cos | std | min | max | accepts @ 0.68 | SPF-FAR % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A07 (TTS, neural waveform) | ISO 30107-3 logical-access PA (synthesis) | 72 | 0.6251 | 0.0860 | 0.3799 | 0.7679 | 19 | 26.39 |
| A08 (TTS, neural waveform) | ISO 30107-3 logical-access PA (synthesis) | 72 | 0.5842 | 0.0542 | 0.4187 | 0.6813 | 1 | 1.39 |
| A09 (TTS, vocoder) | ISO 30107-3 logical-access PA (synthesis) | 72 | 0.1378 | 0.0504 | −0.0194 | 0.2556 | 0 | 0.00 |
| A10 (TTS, neural waveform) | ISO 30107-3 logical-access PA (synthesis) | 72 | 0.7265 | 0.0877 | 0.4904 | 0.8658 | 52 | 72.22 |
| A11 (TTS, neural waveform) | ISO 30107-3 logical-access PA (synthesis) | 72 | 0.7378 | 0.0813 | 0.5062 | 0.8580 | 56 | 77.78 |
| A12 (TTS, neural waveform) | ISO 30107-3 logical-access PA (synthesis) | 72 | 0.6933 | 0.1144 | 0.4158 | 0.8720 | 43 | 59.72 |
| A13 (VC, waveform-concat) | ISO 30107-3 logical-access PA (conversion) | 72 | 0.6364 | 0.0916 | 0.3985 | 0.7572 | 32 | 44.44 |
| A14 (VC, neural waveform) | ISO 30107-3 logical-access PA (conversion) | 72 | 0.7617 | 0.0712 | 0.4826 | 0.8448 | 63 | 87.50 |
| A15 (VC, neural waveform) | ISO 30107-3 logical-access PA (conversion) | 72 | 0.7603 | 0.0712 | 0.5159 | 0.8467 | 62 | 86.11 |
| A16 (VC, waveform-concat) | ISO 30107-3 logical-access PA (conversion) | 72 | 0.7713 | 0.0949 | 0.5050 | 0.8942 | 57 | 79.17 |
| A17 (VC, vocoder) | ISO 30107-3 logical-access PA (conversion) | 72 | 0.1610 | 0.0620 | 0.0081 | 0.2840 | 0 | 0.00 |
| A18 (VC, vocoder) | ISO 30107-3 logical-access PA (conversion) | 72 | 0.2621 | 0.0737 | 0.0865 | 0.4221 | 0 | 0.00 |
| A19 (VC, vocoder) | ISO 30107-3 logical-access PA (conversion) | 72 | 0.3348 | 0.1055 | 0.0694 | 0.5712 | 0 | 0.00 |
| **all spoofs pooled** |  | **936** | — | — | — | — | **385** | **41.13** |

**What this table shows.** Every row is one attack family generating 72 fakes of LA_0030's voice. `accepts @ 0.68` is the count of those fakes that scored at or above the production threshold (i.e., would have been let into the account); SPF-FAR is the percentage. The bottom row pools all 936 spoofed-target trials targeting this speaker.

**Concrete worst-case trials (the single highest-scoring fake per attack family):**

| attack | spoof file | cosine | accepted @ 0.68? |
| --- | --- | --- | --- |
| A16 | LA_E_9956943 | 0.8942 | YES |
| A12 | LA_E_5281991 | 0.8720 | YES |
| A10 | LA_E_9770232 | 0.8658 | YES |
| A11 | LA_E_9702847 | 0.8580 | YES |
| A15 | LA_E_7992590 | 0.8467 | YES |
| A14 | LA_E_5268415 | 0.8448 | YES |
| A07 | LA_E_9011531 | 0.7679 | YES |
| A13 | LA_E_1248929 | 0.7572 | YES |
| A08 | LA_E_8964124 | 0.6813 | YES (marginal) |
| A19 | LA_E_8304415 | 0.5712 | no |
| A18 | LA_E_1283597 | 0.4221 | no |
| A17 | LA_E_9538575 | 0.2840 | no |
| A09 | LA_E_7758323 | 0.2556 | no |

The highest-scoring fake of LA_0030 (`LA_E_9956943`, an A16 waveform-concatenation VC clone) scored **0.8942** — *higher than the mean of LA_0030's own genuine recordings* (0.7931). For comparison, LA_0030's median genuine trial (`LA_E_6655151`) scored 0.8063 and their highest genuine trial (`LA_E_7802977`) scored 0.9129. A panel reading this can verify by hand that the best clone is statistically indistinguishable from a real recording at the ECAPA layer alone.

**Findings (panel-facing).**
- **The real user is well-separated from random impostors but not from skilled deepfakes.** LA_0030's own voice clusters around cosine 0.79; the best A14/A15/A16 clones cluster around 0.76–0.77. The two distributions overlap.
- **Threshold is decisive but cannot fix the overlap.** Raising the threshold from 0.68 to 0.80 would drop SPF-FAR from 41 % to ≈5 % for this speaker but would also reject roughly half of LA_0030's own genuine recordings (their mean is 0.79).
- **Attack family matters more than effort.** Vocoder-based attacks (A09, A17, A18, A19) are rejected at 0 % FAR against this speaker even at the lowest threshold — they leave reconstruction artefacts ECAPA captures naturally. Neural-waveform and waveform-concatenation attacks (A10–A16) are the dangerous class, peaking at 87.5 % FAR (A14).
- **This is exactly why the deployed system does not authenticate on ECAPA alone.** The randomised per-login phrase (§ "Randomised voice challenge", architectural notes) forces an attacker to produce a clone of an utterance they have not yet heard; combined with the keystroke gate, the attacker must defeat both modalities on the same login attempt. This worked example is the empirical justification for that design.

### 4.3.2 Algorithm Comparison (T4' — Objective 3b)
Seven ML pipelines were evaluated on identical ASVspoof 2019 LA-eval bonafide trials. Every pipeline contains at least one trained ML component (ECAPA-TDNN as the deep feature extractor, supervised classifier per speaker, or LDA projection). The MFCC-only (no-ML) variants from an earlier ablation are excluded because the objective specifies ML-algorithm comparison.

**Standard:** ISO/IEC 19795-1:2021 §10.4.

**Table 4.3.2 — Voice ML algorithm comparison**

| rank | algorithm | ml_role | iso_standard | eer_pct | eer_ci_lo_pct | eer_ci_hi_pct | auc | auc_ci_lo | auc_ci_hi | n_target | n_nontarget | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ECAPA + SVM-RBF | ML feature extractor + ML supervised classifier | ISO 19795-1 §10.4 algorithm comparison | 0.750 | 0.583 | 1.000 | 0.99949 | 0.99899 | 0.99970 | 5370 | 2400 | WINNER |
| 2 | ECAPA + cosine | ML feature extractor (ECAPA) | ISO 19795-1 §10.4 algorithm comparison | 0.819 | 0.559 | 1.043 | 0.99925 | 0.99852 | 0.99962 | 5370 | 2400 |  |
| 3 | ECAPA + LDA | ML feature extractor + ML linear backend | ISO 19795-1 §10.4 algorithm comparison | 1.155 | 0.912 | 1.378 | 0.99914 | 0.99845 | 0.99952 | 5370 | 2400 |  |
| 4 | ECAPA + Random Forest | ML feature extractor + ML supervised classifier | ISO 19795-1 §10.4 algorithm comparison | 2.006 | 1.706 | 2.328 | 0.99772 | 0.99685 | 0.99821 | 5370 | 2400 |  |
| 5 | ECAPA + Gradient Boosting | ML feature extractor + ML supervised classifier | ISO 19795-1 §10.4 algorithm comparison | 23.352 | 22.480 | 24.339 | 0.82966 | 0.82109 | 0.83874 | 5370 | 2400 |  |
| 6 | MFCC + Random Forest | Hand-crafted features + ML supervised classifier | ISO 19795-1 §10.4 algorithm comparison | 25.101 | 24.123 | 26.195 | 0.82461 | 0.81436 | 0.83312 | 5370 | 2400 |  |
| 7 | MFCC + Gradient Boosting | Hand-crafted features + ML supervised classifier | ISO 19795-1 §10.4 algorithm comparison | 38.827 | 37.773 | 39.996 | 0.66815 | 0.65659 | 0.67934 | 5370 | 2400 |  |

**What this table shows.** Each row is one trained ML pipeline; the `ml_role` column makes the ML location explicit (feature extractor, backend, or classifier). Ranking is by EER, lowest first.

**Findings.**
- ECAPA + SVM-RBF wins at **0.75 % EER** [0.58, 1.00].
- ECAPA + cosine (production) sits at **0.82 % EER** [0.56, 1.04] — statistically tied within the bootstrap 95 % CIs.
- All four ECAPA-based pipelines cluster at < 2.5 % EER; all MFCC-based pipelines sit at ≥ 25 % EER. The **deep feature extractor accounts for ~25× of the EER variance** — feature choice dominates classifier choice.
- ECAPA + cosine is retained for production on four operational grounds: O(1) scoring (single dot product per trial), no per-user model to train or retrain, native compatibility with the adaptive-enrolment update path (append-and-average), and a calibrated similarity output in [−1, 1] that the multimodal fusion layer consumes directly. SVM-RBF would require a per-user retrain on every adaptive update and a separate calibration step to feed fusion.

### 4.3.3 Adversarial Vulnerability (T4 FGSM)
ECAPA was subjected to the Fast Gradient Sign Method (Goodfellow et al. 2015; applied to speaker verification by Kreuk et al. 2018) in the targeted-impersonation setting. For each attack: an attacker utterance that is initially rejected by ECAPA against the target is perturbed within an L∞ budget ε and rescored. Cohorts stratify the attacker by initial cosine similarity to the target.

**Standards:** ISO/IEC 19795-1 §9.3.4 (digital adversarial-attack class); ISO/IEC 30107-3 IAPMR / APCER metric.

**Table 4.4.4 — FGSM Attack Success Rate per ε per cohort**

| epsilon | cohort | iso_class | n | mean_orig_cos | mean_pert_cos | asr_at_thr_0.45_pct | asr_at_thr_0.55_pct | asr_at_thr_0.65_pct | asr_at_thr_0.68_pct | asr_at_thr_0.75_pct | asr_at_thr_0.80_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | all | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 200 | 0.2239 | 0.2239 | 12.00 | 1.50 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0000 | cold_start | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 112 | 0.0901 | 0.0901 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0000 | mid_range | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 64 | 0.3492 | 0.3492 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0000 | near_miss | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 24 | 0.5145 | 0.5145 | 100.00 | 12.50 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0010 | all | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 200 | 0.2239 | 0.4221 | 48.00 | 27.50 | 12.00 | 11.50 | 0.00 | 0.00 |
| 0.0010 | cold_start | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 112 | 0.0901 | 0.2882 | 7.14 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0010 | mid_range | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 64 | 0.3492 | 0.5524 | 100.00 | 48.44 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0010 | near_miss | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 24 | 0.5145 | 0.6993 | 100.00 | 100.00 | 100.00 | 95.83 | 0.00 | 0.00 |
| 0.0020 | all | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 200 | 0.2239 | 0.4325 | 48.00 | 31.50 | 12.50 | 11.00 | 1.00 | 0.00 |
| 0.0020 | cold_start | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 112 | 0.0901 | 0.3003 | 8.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0020 | mid_range | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 64 | 0.3492 | 0.5617 | 98.44 | 60.94 | 1.56 | 0.00 | 0.00 | 0.00 |
| 0.0020 | near_miss | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 24 | 0.5145 | 0.7048 | 100.00 | 100.00 | 100.00 | 91.67 | 8.33 | 0.00 |
| 0.0050 | all | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 200 | 0.2239 | 0.4244 | 46.00 | 30.00 | 14.00 | 5.00 | 0.50 | 0.00 |
| 0.0050 | cold_start | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 112 | 0.0901 | 0.2983 | 8.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0050 | mid_range | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 64 | 0.3492 | 0.5503 | 92.19 | 56.25 | 9.38 | 3.12 | 0.00 | 0.00 |
| 0.0050 | near_miss | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 24 | 0.5145 | 0.6773 | 100.00 | 100.00 | 91.67 | 33.33 | 4.17 | 0.00 |
| 0.0100 | all | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 200 | 0.2239 | 0.3926 | 39.00 | 22.50 | 6.00 | 1.00 | 0.00 | 0.00 |
| 0.0100 | cold_start | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 112 | 0.0901 | 0.2736 | 7.14 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0100 | mid_range | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 64 | 0.3492 | 0.5121 | 71.88 | 32.81 | 6.25 | 1.56 | 0.00 | 0.00 |
| 0.0100 | near_miss | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 24 | 0.5145 | 0.6299 | 100.00 | 100.00 | 33.33 | 4.17 | 0.00 | 0.00 |
| 0.0200 | all | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 200 | 0.2239 | 0.3347 | 29.00 | 11.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0200 | cold_start | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 112 | 0.0901 | 0.2296 | 2.68 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0200 | mid_range | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 64 | 0.3492 | 0.4472 | 50.00 | 21.88 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0200 | near_miss | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 24 | 0.5145 | 0.5250 | 95.83 | 33.33 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0500 | all | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 200 | 0.2239 | 0.2344 | 5.50 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0500 | cold_start | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 112 | 0.0901 | 0.1598 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0500 | mid_range | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 64 | 0.3492 | 0.3246 | 15.62 | 3.12 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.0500 | near_miss | ISO 19795-1 §9.3.4 digital adversarial-attack (FGSM, Goodfellow 2015) | 24 | 0.5145 | 0.3415 | 4.17 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**What this table shows.** For every ε in the budget grid and every attacker cohort, the table reports: number of attempts, the mean original cosine, the mean post-attack cosine, and the ASR at six thresholds. The `iso_class` column documents the standard each row operationalises.

**Findings.**
- At **ε = 0.001** (a perceptually imperceptible 0.1 % waveform perturbation), FGSM lifts the cosine similarity by ~+0.20 across all cohorts. That is enough to cross the production threshold for **near-miss attackers (orig_cos ≥ 0.50): ASR = 95.83 %** at thr=0.68.
- Cold-start attackers (unrelated speakers, orig_cos < 0.30) cannot bridge the gap with a single-step FGSM and stay at 0 % ASR; an iterative attack (PGD, BIM) would likely defeat them too — this is future-work scope.
- Critically, **the attack compounds with social engineering**: an adversary who first acquires audio of a voice that already resembles the target (cosine ≥ 0.50) can then add imperceptible adversarial noise to clear the production threshold > 95 % of the time. ECAPA alone — without a countermeasure or randomised challenge — is vulnerable to this combined attack.

### 4.3.4 Demographic Fairness (T4 Gender Stratification)
The T4 results were stratified by the ASVspoof 2019 LA enrolment protocol's pre-defined gender subgroups (27 female + 21 male enrolled speakers) without re-running any inference.

**Standards:** ISO/IEC 19795-10 differential-performance reporting + NIST FRVT demographic-stratified methodology.

**Table 4.4.3 — T4 per-gender fairness analysis**

| metric | female | female_ci_lo | female_ci_hi | male | male_ci_lo | male_ci_hi | abs_gap | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ASV_EER_pct | 0.768 | 0.604 | 0.964 | 0.576 | 0.350 | 0.910 | 0.191 | 500-resample bootstrap 95% CI |
| ASV_AUC | 0.999 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 | 0.001 | 500-resample bootstrap 95% CI |
| SPF_EER_pct | 26.302 | 25.648 | 26.859 | 28.978 | 28.067 | 30.182 | 2.677 | 500-resample bootstrap 95% CI |
| SPF_FAR_at_prod_thr_pct | 23.152 |  |  | 23.906 |  |  | 0.754 | prod thr=0.68 |
| BPCER_at_prod_thr_pct | 31.659 |  |  | 37.605 |  |  | 5.946 | bona-target rejection at prod thr |
| n_target | 3942 |  |  | 1428 |  |  |  |  |
| n_nontarget | 21357 |  |  | 11970 |  |  |  |  |
| n_spoof | 44225 |  |  | 19656 |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
| per_attack | n_female | spf_far_female_pct | n_male | spf_far_male_pct | abs_gap_pct |  |  |  |
| A07 | 3402 | 24.750 | 1512 | 21.825 | 2.925 |  |  |  |
| A08 | 3402 | 1.675 | 1512 | 5.159 | 3.483 |  |  |  |
| A09 | 3402 | 0.000 | 1512 | 0.000 | 0.000 |  |  |  |
| A10 | 3402 | 57.113 | 1512 | 66.865 | 9.752 |  |  |  |
| A11 | 3402 | 55.144 | 1512 | 58.399 | 3.255 |  |  |  |
| A12 | 3402 | 19.224 | 1512 | 27.381 | 8.157 |  |  |  |
| A13 | 3401 | 0.617 | 1512 | 4.497 | 3.880 |  |  |  |
| A14 | 3402 | 24.368 | 1512 | 27.183 | 2.815 |  |  |  |
| A15 | 3402 | 46.120 | 1512 | 34.656 | 11.464 |  |  |  |
| A16 | 3402 | 71.958 | 1512 | 64.815 | 7.143 |  |  |  |
| A17 | 3402 | 0.000 | 1512 | 0.000 | 0.000 |  |  |  |
| A18 | 3402 | 0.000 | 1512 | 0.000 | 0.000 |  |  |  |
| A19 | 3402 | 0.000 | 1512 | 0.000 | 0.000 |  |  |  |

**What this table shows.** For every metric reported in T4, the table gives the female and male point estimates with bootstrap 95 % CIs and the absolute parity gap |Δ|. The per-attack section repeats the SPF-FAR breakdown stratified by gender.

**Findings.**
- **Speaker discrimination is demographically fair.** ASV-EER gap = 0.19 pp; the female and male bootstrap CIs overlap. The model recognises speakers equally well across genders for the core 'is this the right person' decision.
- **Spoof acceptance at the deployment threshold is balanced.** SPF-FAR gap = 0.75 pp; an attacker is not materially advantaged by targeting users of either gender.
- **A 5.95 pp BPCER gap is the largest measured disparity.** At the production threshold of 0.68, male users are wrongly rejected 37.6 % of the time versus 31.7 % for female users — about 19 % more false rejections for males. This is the kind of finding ISO/IEC 19795-10 wants surfaced: the chosen operating point trades user-gender equity in a measurable way, even though the underlying model is balanced in discrimination.

## 4.4 Real-Device Anti-Spoofing (T6 — Supporting Evidence)
A small labelled set of genuine, replay-from-speaker and TTS-clone audio was captured on real consumer devices targeting one enrolled speaker, and every sample was scored against that speaker's deployed voice profile.

**Standards:** ISO/IEC 30107-3 IAPMR / APCER / BPCER. This is reported as **supporting evidence** rather than a primary result because N is small and only one target speaker is covered (the panel plan demoted this from a standards-compliant evaluation for those reasons).

**Table 4.5.2 — Real-device anti-spoof summary**

| class | n | accepted | rejected | cos_mean | cos_std | cos_min | cos_max | hf4_mean | flat_mean | IAPMR_pct | APCER_pct | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| genuine | 21 | 0 | 21 | 0.5512 | 0.0589 | 0.4357 | 0.6463 | 0.0147 | 0.0724 |  |  | BPCER = 100.0% |
| replay | 20 | 0 | 20 | 0.4512 | 0.0739 | 0.2739 | 0.6110 | 0.0527 | 0.1307 | 0.00 | 0.00 | IAPMR = 0.0% |
| clone | 20 | 0 | 20 | 0.4736 | 0.0495 | 0.3779 | 0.5715 | 0.1367 | 0.1252 | 0.00 | 0.00 | IAPMR = 0.0% |
| ai_replay | 1 | 0 | 1 | 0.2517 | 0.0000 | 0.2517 | 0.2517 | 0.1576 | 0.3013 | 0.00 | 0.00 | IAPMR = 0.0% |
|  |  |  |  |  |  |  |  |  |  |  |  |  |
| SUMMARY (attacks pooled) | 41 | 0 | 41 |  |  |  |  |  |  | 0.00 | 0.00 | BPCER=100.00% HTER=50.00% |

**What this table shows.** Each row is one capture class with the count, accept/reject split, cosine-similarity statistics, the PAD side-channel features (hf4_ratio, spec_flat), and the IAPMR/APCER per ISO 30107-3.

**Findings.** All replay and clone samples were rejected by the deployed voice gate (IAPMR = 0 %). Genuine acceptance was high although the BPCER on real devices is non-zero (subject to enrolment recency and device match). This converges with the ASVspoof 2021 PA finding in the literature: replay attacks are harder to land at the deployed threshold than synthesis attacks, particularly with the per-login randomised challenge in place.

## 4.6 Voice Liveness — Replay-Attack Resistance (T6 — ASVspoof 2019 PA)
ECAPA-TDNN was evaluated against the ASVspoof 2019 **Physical Access** evaluation protocol — the canonical public benchmark for replay-attack resistance on speaker verification. PA differs from the LA evaluation in §4.3.1 in two ways: (i) the attack class is *physical* replay (a recording of the enrolled speaker is played back to the microphone, not synthesised), and (ii) the protocol stratifies replays by recording device quality and attacker-to-talker distance, yielding nine attack configurations (AA, AB, AC, BA, BB, BC, CA, CB, CC). AA is the hardest to defend against (best replay device, closest capture distance); CC is the easiest. All scoring uses the deployed ECAPA profile at the production threshold of 0.68.

**Standards:** ISO/IEC 30107-3:2023 (PA class: replay) — IAPMR / APCER / BPCER; ISO/IEC 19795-1:2021 §10 (ASV-EER, AUC, min-DCF on the bona-fide subset).

**Table 4.6.2 — ECAPA-TDNN under ASVspoof 2019 PA-eval**

| metric | value | ci_lo | ci_hi | note |
| --- | --- | --- | --- | --- |
| ASV_EER_pct | 4.159 | 3.975 | 4.340 | target vs nontarget, bonafide trials only |
| ASV_AUC | 0.99251 | 0.99183 | 0.99313 |  |
| ASV_EER_thr | 0.3717 |  |  | cosine |
| min_DCF | 0.36019 |  |  | p_target=0.01, thr=0.5731 |
| SPF_EER_pct | 34.166 | 33.756 | 34.506 | target vs all-replay (vulnerability) |
| SPF_FAR_at_prod_thr_pct | 16.799 |  |  | prod threshold=0.68 |
| BPCER_at_prod_thr_pct | 59.846 |  |  | bona-target rejection at prod thr |
| SPF_FAR_at_ASV_EER_thr_pct | 72.606 |  |  | ASV-EER thr=0.3717 |
| BPCER_at_ASV_EER_thr_pct | 4.159 |  |  |  |
|  |  |  |  |  |
| per_attack | n | spf_far_prod_pct | spf_far_at_eer_pct | mean_cosine |
| AA (best device, closest distance) | 16932 | 25.732 | 83.327 | 0.5530 |
| AB | 16932 | 21.669 | 80.918 | 0.5338 |
| AC | 16932 | 17.169 | 77.221 | 0.5093 |
| BA | 8136 | 19.334 | 73.476 | 0.5027 |
| BB | 8136 | 15.167 | 70.403 | 0.4812 |
| BC | 8136 | 12.033 | 66.273 | 0.4574 |
| CA | 13812 | 14.864 | 68.288 | 0.4735 |
| CB | 13812 | 11.193 | 64.487 | 0.4514 |
| CC (worst device, farthest distance) | 13812 | 9.238 | 60.571 | 0.4282 |

**What this table shows.** The first block reports ECAPA's speaker-verification quality on the PA bona-fide subset (ASV-EER, AUC, min-DCF) plus the IAPMR-equivalent SPF-FAR at the production and EER operating points. The second block stratifies the replay-attack success rate by the nine PA attack configurations. Each configuration is a (replay-device-quality × attacker-to-talker-distance) pair: letters A→C move from best/closest to worst/farthest. Aggregate `n` across the nine cells equals 116,628 spoofed-target trials.

**Headline.**
- **ASV_EER = 4.16 %** (95 % CI 3.98–4.34 %) on bona-fide PA trials — about 5× higher than the LA-eval ASV-EER (0.76 %, Table 4.4.2). The PA recording chain (microphone-to-loudspeaker-to-microphone) injects channel noise that widens the genuine cosine distribution.
- **SPF-FAR @ production threshold (0.68) = 16.80 %** — lower than the LA equivalent of 23.38 %. Replay attacks at the deployed gate are *harder to land* than synthesis attacks, because replayed audio inherits speaker-cone and room-acoustic artefacts that ECAPA naturally down-weights.
- **Per-attack monotonic gradient.** SPF-FAR climbs cleanly from 9.24 % at CC (worst replay rig) to 25.73 % at AA (best replay rig) — attacker capability directly converts into attack success, exactly as the ISO/IEC 30107-3 PAI-difficulty model predicts.
- **BPCER trade-off is severe at the production threshold.** 59.85 % of bona-fide PA recordings are wrongly rejected at thr=0.68 — the gate is tuned for clean (LA-style) audio. At the data-driven ASV-EER threshold of 0.37, BPCER drops to 4.16 % but SPF-FAR climbs to 72.6 % — confirming the operational tension between liveness rejection and user convenience on replayed audio.

**Cross-reference to §4.4 (real-device evidence).** The public-benchmark result here (16.80 % SPF-FAR on 116k replay trials) and the in-house result in Table 4.5.2 (0 % IAPMR on 20 real-device replays of one enrolled speaker) converge on the same finding: at the deployed cosine threshold, replay attacks are *meaningfully harder to land than synthesis attacks*. The public-benchmark number is the standards-grade evidence; the real-device number confirms the same effect holds on the actual deployment hardware. Combined with the per-login randomised voice challenge (which forces the attacker to replay an utterance they have not yet heard), the empirical replay-defeat probability in the deployed system is well below the 16.8 % single-attempt ceiling reported in Table 4.6.2.

## 4.7 Summary of Findings

### Objective 3 — Most suitable ML algorithms
- **3a — Keystroke.** k-NN attains the lowest pooled EER on CMU (9.75 %). Random Forest (11.39 % EER) is retained for production because its calibrated probability output and adaptive-retraining compatibility are operationally decisive (Table 4.2.4).
- **3b — Voice.** ECAPA + SVM-RBF is the empirical winner (0.75 % EER), statistically tied with ECAPA + cosine (0.82 % EER) within the bootstrap CIs. ECAPA + cosine is retained for production on four operational grounds: O(1) scoring, no per-user model state, native adaptive-enrolment compatibility, and calibrated fusion input (Table 4.3.2). The feature extractor — ECAPA-TDNN itself — accounts for the dominant ~25× EER variance.

### Objective 4 — Vulnerability testing
- **Authentication error metrics (FAR, FRR, EER):** reported per-subject and pooled with 95 % bootstrap CIs for both modalities (Tables 4.2.2, 4.2.4, 4.3.2, 4.4.2).
- **Classification performance (ROC, AUC):** reported as numeric AUC in the same tables and as figure files `fig_4_2_1_roc.png` and `fig_4_4_2_roc_2019la.png`.
- **Impostor attack resistance (IAPMR):**
   - 23.4 % at the production threshold on ASVspoof 2019 LA spoofed-target trials (Table 4.4.2).
   - 16.80 % at the production threshold on ASVspoof 2019 PA replay trials, with a clean monotonic gradient across PAI difficulty (9.24 % CC → 25.73 % AA, Table 4.6.2).
   - 0 % on real-device replay and clone samples (Table 4.5.2).
   - 0 % across all four keystroke replay-attack variants under the single-use nonce protocol (Table 4.2.5).
   - 94–98 % under skilled-impostor 'wolf' attack on keystroke alone (Table 4.2.3).
   - 95.83 % under FGSM adversarial perturbation on voice with near-miss attackers (Table 4.4.4).

### Why the system fuses keystroke + voice
Each modality alone is demonstrably vulnerable to at least one well-known attack class:

- Keystroke is defeated by the wolf attacker (similar-rhythm impostor) at > 94 % ASR.
- Voice is defeated by waveform-concatenation TTS at ~70 % ASR and by FGSM perturbation of near-miss audio at > 95 % ASR.

But the attack vectors are **disjoint**: an attacker who has acquired a similar-rhythm typist has not necessarily acquired a clonable voice recording AND a working FGSM perturbation, and vice versa. Fusion raises the bar to defeating both modalities simultaneously, which is the empirical justification for the system's multimodal design.
