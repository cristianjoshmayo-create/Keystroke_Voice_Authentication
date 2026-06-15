# Dataset README

This directory holds the external datasets used in Chapter 4 evaluations. It also describes the participant-collected biometric data stored elsewhere in the project (in `ml/antispoof_samples/` and the database).

> **Privacy note.** Any data in this folder that originates from real people (the project's participants) was collected under the consent agreement signed during the data-gathering phase of the thesis. The faculty inherits this bundle for academic-archive purposes only. **Do not redistribute outside the institution.**

---

## Folders in `data/`

### `data/asvspoof2019_LA/`

- **Source:** ASVspoof 2019 Logical Access (LA) — public benchmark.
- **Provider:** ASVspoof consortium (Edinburgh, NII, EURECOM, et al.).
- **Use in this thesis:** Liveness / anti-spoofing evaluation (T6). Scored by `evaluate_t6_liveness_asvspoof_la.py` and `evaluate_asvspoof2019_la.py`.
- **Redistribution:** ASVspoof 2019 is publicly released under its own license. If this folder is **omitted from the turnover bundle** to save space, download the corpus from <https://datashare.ed.ac.uk/handle/10283/3336> and place the extracted contents here. The evaluation scripts expect the standard ASVspoof 2019 LA folder layout (`flac/`, `protocols/`).

> If you also see references to ASVspoof 2019 PA (Physical Access), those samples are scored against the same pipeline. Source: <https://datashare.ed.ac.uk/handle/10283/3336>.

### `data/` — CMU Keystroke dataset (if present)

- **Source:** Killourhy & Maxion, "Comparing Anomaly-Detection Algorithms for Keystroke Dynamics," CMU 2009.
- **URL:** <https://www.cs.cmu.edu/~keystroke/>
- **Use:** Used by `ml/load_cmu_impostors.py` to build `ml/models/cmu_impostor_profiles.pkl`, which patches synthetic impostors during keystroke training (Model A). Also scored standalone by `evaluate_cmu_keystroke.py`.
- **Redistribution:** Publicly available for research from the CMU page above.

---

## Participant-collected data (lives elsewhere)

For completeness, the following datasets were collected from project participants and are stored elsewhere in this bundle:

### `ml/antispoof_samples/` — Anti-spoofing capture corpus

| Subfolder | Contents | Capture method |
|---|---|---|
| `genuine/` | Live voice recordings of consenting participants speaking randomized challenge phrases. | Captured through the system's own anti-spoof harness at `/static/pages/antispoof_test.html`. |
| `replay/` | Speaker-played-back recordings of the same participants — phone or laptop playing a prior recording into the microphone. | Same harness, `label=replay`. |
| `ai_replay/` | Synthetic / TTS / voice-cloned versions of the same participants' challenge phrases. | Generated externally and submitted through the harness with `label=clone` / `ai_replay`. |
| `clone/` | Same category as `ai_replay`. | — |
| `captured/` | Miscellaneous unsorted captures from harness sessions. | — |

These WAVs are the input to `evaluate_t6_liveness.py` and `evaluate_antispoof_samples.py`.

### Database (`db_dump.sql` if included)

The PostgreSQL dump contains:

- `users` — registered participants (email, bcrypt password hash, Fernet-encrypted enrollment phrase, thresholds).
- `keystroke_templates` — per-participant training samples, ~60+ feature columns each plus JSON extras.
- `voice_templates` — voice enrollment records (paths to the audio, derived features).
- `security_questions` — Fernet-encrypted questions, hashed answers.
- `auth_logs` — every authentication attempt (granted/denied, scores, modality).

The `users.phrase` and `security_questions.question` columns are encrypted with the Fernet key in `.env`. **Without the matching `ENCRYPTION_KEY`, those columns cannot be decoded.**

---

## Per-participant model files

Trained classifier files live in [`ml/models/`](../ml/models/) and are named after the participant's email. See [`ml/models/MODELS_README.md`](../ml/models/MODELS_README.md) for the full inventory and what each suffix means.

---

## How to identify participants

Participants are identified throughout the bundle by their **email address**, encoded as a filename. The encoding rule is:

```
'@' → '_at_'
'.' → '_'
```

Example: `josh.mayo@gmail.com` → `josh_mayo_at_gmail_com`

A single participant therefore appears as a row in the `users` table, a set of rows in `keystroke_templates`/`voice_templates`, a set of `*.pkl` files in `ml/models/`, and possibly a folder of WAVs under `ml/antispoof_samples/`.

---

## What to do if you re-share or publish

If any portion of this dataset is reused beyond the faculty archive:

1. Confirm the original participant consent covers the new use.
2. Strip or hash emails before redistribution.
3. Re-encrypt or remove the `users.phrase` and `security_questions.question` columns from any database export, since they contain plaintext-recoverable personal phrases when the Fernet key is shared.
4. Cite the ASVspoof and CMU datasets per their original licenses.
