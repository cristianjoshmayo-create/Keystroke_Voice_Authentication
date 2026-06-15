# Handoff — Chapter 4 Status (2026-05-17)

Paste this into a new Claude Code conversation to bring it up to speed.

---

## Project
Multimodal Biometric Authentication PoC — keystroke dynamics + speech
biometrics as a 2FA alternative. Desktop web only. See
[CLAUDE.md](../CLAUDE.md) for architecture; my user email
`cristianjoshmayo@gmail.com`; production test user
`joshmayo1805@gmail.com`.

## Hard panel constraint
> **Standard testing only.** The panel rejects in-house biometric data
> evaluations (no T5, no T7). Every result must use a public, peer-
> reviewed benchmark or follow a published methodology (ISO/IEC 19795-1,
> ISO/IEC 30107-3, ISO/IEC 19795-10, ISO/IEC 29119-4, ISO/IEC 25010,
> ISTQB Perf, plus canonical sources K&M 2009, Goodfellow 2015,
> Doddington 1998, Desplanques 2020).

## Chapter 4 — what's DONE

| § | Test | Script | Standard | Output table |
|---|---|---|---|---|
| 4.2.1 | T1 — Keystroke baseline on CMU | [evaluate_cmu_keystroke.py](../evaluate_cmu_keystroke.py) | ISO 19795-1 §10 + K&M 2009 | `table_4_2_2_aggregate.csv` |
| 4.2.2 | T1' — Keystroke algorithm comparison (Obj 3a) | [evaluate_t1_algorithm_comparison.py](../evaluate_t1_algorithm_comparison.py) | ISO 19795-1 §10.4 | `table_4_2_4_algorithm_comparison.csv` |
| 4.2.3 | T1 attack suite (zero-effort, brute force, wolf) | [evaluate_t1_keystroke_attacks.py](../evaluate_t1_keystroke_attacks.py) | ISO 19795-1 §9.3 + Doddington 1998 | `table_4_2_3_keystroke_attacks.csv` |
| 4.3.1 | T4 — Voice ECAPA on ASVspoof 2019 LA | [evaluate_asvspoof2019_la.py](../evaluate_asvspoof2019_la.py) | ISO 19795-1 + ISO 30107-3 | `table_4_4_2_ecapa_2019la.csv` |
| 4.3.2 | T4' — Voice ML algorithm comparison (Obj 3b) | [evaluate_t4_algorithm_comparison.py](../evaluate_t4_algorithm_comparison.py) | ISO 19795-1 §10.4 | `table_4_3_2_voice_algorithm_comparison.csv` |
| 4.3.3 | T4 FGSM adversarial attack | [evaluate_t4_fgsm.py](../evaluate_t4_fgsm.py) | Goodfellow 2015 + ISO 19795-1 §9.3.4 | `table_4_4_4_fgsm_voice_attack.csv` |
| 4.3.4 | T4 gender fairness | [evaluate_t4_fairness.py](../evaluate_t4_fairness.py) | ISO 19795-10 + NIST FRVT | `table_4_4_3_fairness_by_gender.csv` |
| 4.4 | T6 — Real-device anti-spoofing (supporting) | [evaluate_antispoof_samples.py](../evaluate_antispoof_samples.py) | ISO 30107-3 | `table_4_5_2_antispoof.csv` |
| 4.8 | T9 — Concurrent load test | [evaluate_t9_load.py](../evaluate_t9_load.py) | ISO 29119-4 + ISO 25010 + ISTQB | `table_4_8_1_load_latency.csv`, `table_4_8_2_load_bottleneck.csv` |

All output CSVs in [chapter4_output/](../chapter4_output/). All figures
in [chapter4_output/figures/](../chapter4_output/figures/).

## Headline empirical numbers

- **Keystroke pooled EER (CMU, k-NN winner)**: 9.75 % — Random Forest
  retained in production (11.39 %) for adaptive-retraining + calibrated
  probabilities.
- **Voice ASV-EER (ECAPA on ASVspoof 2019 LA bonafide)**: 0.76 %.
- **Voice spoof acceptance @ prod threshold 0.68**: 23.4 % (waveform-
  concat TTS A16 succeeds 69.8 %).
- **ECAPA + SVM-RBF empirical winner**: 0.75 % EER, statistically tied
  with ECAPA + cosine (0.82 %) — production kept on operational grounds.
- **Best-match adversarial replay on keystroke**: 94–98 % ASR at every
  operating point. *Motivates multimodal fusion.*
- **FGSM on voice at ε=0.001, near-miss attackers**: 95.83 % ASR.
- **Gender fairness**: ASV-EER gap 0.19 pp (fair); BPCER gap 5.95 pp
  (largest disparity, surfaceable per ISO 19795-10).
- **Load test**: stable up to ~5 concurrent users, saturates at C≥22,
  zero errors at any concurrency level up to 50.

## Documents produced

- [docs/01_Software_Testing_Standards.docx](01_Software_Testing_Standards.docx)
  — standards reference doc (VeriBlock-style format)
- [docs/02_Chapter_4_Results.docx](02_Chapter_4_Results.docx)
  — chapter 4 ready to paste into thesis template
- [docs/02_Chapter_4_Results.md](02_Chapter_4_Results.md)
  — same content as markdown with per-table explanations

Generators:
- [reporting/build_chapter4.py](../reporting/build_chapter4.py) — both .docx
- [reporting/build_chapter4_md.py](../reporting/build_chapter4_md.py) — the .md

Both are reproducible: re-run after changing any CSV in chapter4_output/tables/.

## DROPPED tests (panel rule)

- ~~T7 — Fused-system scenario evaluation~~ (in-house data; no public
  multimodal fusion benchmark exists)
- ~~T5 — Challenge-replay defense~~ (in-house, server-dependent)

## Optional / not done

- §4.1 methodology prose (~1500 words) — only an outline section exists.
- §4.9 discussion prose (~1500 words) — outline only.
- T8 transaction-time instrumentation (would require wiring
  `reporting/timing_logger.py phase()` into backend routers).
- T2 VoxCeleb1-O — not needed because T4 gave a 0.76 % ASV-EER side
  number on a public dataset already.

## Datasets on disk

- `data/asvspoof2019_LA/LA/` — extracted ASVspoof 2019 LA (eval flac only)
- `ml/data/DSL-StrongPasswordData.csv` — CMU benchmark
- `ml/antispoof_samples/` — labeled real-device captures (T6)

## venvs

- **venv310** — primary, has SpeechBrain 1.1.0 + torch + librosa. Use this.
- venv — secondary, missing SpeechBrain.

## Useful commands

```powershell
# Regenerate all .docx + .md from current tables
venv310\Scripts\python.exe reporting\build_chapter4.py
venv310\Scripts\python.exe reporting\build_chapter4_md.py

# Server in test mode (for T9 / live re-run)
$env:ATTACK_MODE = "1"
$env:DISABLE_PHRASE_CHECK = "1"
cd backend
uvicorn main:app --host 127.0.0.1 --port 8000
```

## Past decisions worth knowing
- **Keep ECAPA + cosine in production** despite SVM-RBF marginal win
  (statistically tied, cosine has 4 operational advantages — see
  §4.3.2 of [02_Chapter_4_Results.md](02_Chapter_4_Results.md)).
- **Random Forest retained for keystroke** despite k-NN's lower EER,
  same reason — calibrated probabilities for fusion + adaptive retrain.
- **ASVspoof 2021 LA was abandoned** for ECAPA-under-attack because
  ASV trial audio was never publicly released. We use 2019 LA which
  ships the complete enrollment + trial structure.
- **MFCC is not ML.** Earlier T4' draft erroneously labelled "MFCC +
  cosine" as a comparable ML algorithm; fixed in the v2 script.

---

If picking up fresh, the most useful read is
[docs/02_Chapter_4_Results.md](02_Chapter_4_Results.md) — it contains
every result table with explanations + standards mappings.
