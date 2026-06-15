# MODELS_README — Trained Model Inventory

This folder contains every trained classifier produced during the thesis development and evaluation. Each file belongs to a specific consenting participant; the participant's identity is encoded in the filename.

---

## File naming convention

```
<sanitized_email>_<model_kind>.pkl
```

`sanitized_email` is the participant's email with the following substitutions:

| Original | Replaced with |
|---|---|
| `@` | `_at_` |
| `.` | `_` |

Example: `cristianjoshmayo@gmail.com` → `cristianjoshmayo_at_gmail_com`

---

## Model kinds (per participant)

For most participants, three files exist:

| Suffix | Model | Role in the system |
|---|---|---|
| `*_keystroke_rf.pkl` | **Model A** — Phrase-aware Random Forest / Gradient Boosting (or Profile Matcher fallback for ≤19 samples). | Used as fallback / diagnostic. Trained by `ml/train_keystroke_rf.py`. |
| `*_keystroke_rf_pi.pkl` | **Model B** — Phrase-independent Random Forest, ~37 rhythm/speed/motor features only. | **Primary keystroke gate** at runtime. Trained by `ml/train_phrase_independent.py`. |
| `*_voice_ecapa.pkl` | ECAPA-TDNN speaker embedding profile (192-d centroid + scoring stats). | Voice gate at runtime. Trained by `ml/train_voice_cnn.py` (despite the name, this script writes the ECAPA profile pickle). |

A participant may be missing one of these if they did not complete all enrollment steps — see "Coverage notes" below.

---

## Special / shared files

| File | Purpose |
|---|---|
| `cmu_impostor_profiles.pkl` | Pre-computed CMU keystroke profiles used as synthetic impostors when training Model A. Built once by `ml/load_cmu_impostors.py` from the CMU dataset. **Not participant-specific.** |

---

## Participant inventory

Each row below is one consenting participant. The "Role" column distinguishes the project author from classmate participants who took part in evaluation sessions (genuine enrollment, impostor attacks, anti-spoof capture).

> **Update this table during turnover.** The list below is auto-generated from the filenames present in this folder at hand-off time. Please verify against the consent forms before archival.

| Sanitized email (filename prefix) | Role | Notes |
|---|---|---|
| `cristianjoshmayo_at_gmail_com` | Project author | Primary developer account |
| `joshmayo0939_at_gmail_com` | Project author (secondary) | Additional dev/test account |
| `joshmayo1805_at_gmail_com` | Project author (secondary) | Additional dev/test account |
| `22-03171_at_g_batstate-u_edu_ph` | Participant (student) | BatStateU institutional email |
| `22-03262_at_g_batstate-u_edu_ph` | Participant (student) | BatStateU institutional email |
| `22-06213_at_g_batstate-u_edu_ph` | Participant (student) | BatStateU institutional email |
| `02francineferrer_at_gmail_com` | Participant | |
| `adrianjaysonhernandez0208_at_gmail_com` | Participant | |
| `astherlilies_at_gmail_com` | Participant | |
| `atienzajohnpaul02_at_gmail_com` | Participant | |
| `calingasanerick01_at_gmail_com` | Participant | |
| `calingasanjohn6_at_gmail_com` | Participant | |
| `carljohnlumalang14_at_gmail_com` | Participant | |
| `ciiineshiro_at_gmail_com` | Participant | |
| `dtheamaealbania_at_gmail_com` | Participant | |
| `fajilagmago43_at_gmail_com` | Participant | |
| `hplaryadal_at_gmail_com` | Participant | |
| `jaquelinenayve19_at_gmail_com` | Participant | |
| `jennyendayac_at_gmail_com` | Participant | |
| `jerimebautista6_at_gmail_com` | Participant | |
| `jessicamaenayve_at_gmail_com` | Participant | |
| *(other `*.pkl` files in this folder)* | Participant | See actual files in directory; complete the row before archiving. |

To regenerate this table from the live folder contents:

```powershell
# From project root
Get-ChildItem ml\models\*.pkl |
  ForEach-Object { ($_.BaseName -replace '_(keystroke_rf(_pi)?|voice_ecapa)$','') } |
  Sort-Object -Unique
```

---

## Coverage notes

- Not every participant has all three model files. A common case: a participant enrolled keystroke (so they have `*_keystroke_rf.pkl` and `*_keystroke_rf_pi.pkl`) but did not complete voice enrollment (no `*_voice_ecapa.pkl`). This is expected and is consistent with the auth-log evidence in `logs/`.
- Some participants appear under multiple emails (e.g., the project author across `cristianjoshmayo@…`, `joshmayo0939@…`, `joshmayo1805@…`). These were used for development and ablations, not as independent participants in Chapter 4 statistics.

---

## How a model was trained (audit trail)

Training scripts and their inputs:

| Model file | Trained by | Inputs |
|---|---|---|
| `*_keystroke_rf.pkl` | `ml/train_keystroke_rf.py <email>` | `keystroke_templates` rows for that email + synthetic 3-tier impostors + `cmu_impostor_profiles.pkl` |
| `*_keystroke_rf_pi.pkl` | `ml/train_phrase_independent.py <email>` | Same templates, but only the ~37 phrase-independent feature columns |
| `*_voice_ecapa.pkl` | `ml/train_voice_cnn.py <email>` | Voice enrollment WAVs registered through `/api/enroll/voice`, processed by `voice_ecapa.py` (SpeechBrain pretrained ECAPA-TDNN) |

Auto-training is also triggered from `routers/enroll.py` after enough samples are collected (5 keystroke / 3 voice), and from `routers/auth.py` on successful logins (adaptive learning, capped at 50 samples FIFO).

---

## Reproduction

To retrain every keystroke model from the current database state:

```powershell
python retrain_all_keystroke.py       # Model A for all users
python migrate_phrase_independent.py  # Model B for all users
```

To retrain a single participant end-to-end:

```powershell
python ml\train_keystroke_rf.py <email>
python ml\train_phrase_independent.py <email>
python ml\train_voice_cnn.py <email>
```

---

## Handling and redistribution

These pickle files are **biometric templates of real individuals**. They are not raw recordings, but they encode learned representations of each participant's typing rhythm and voice. Treat them with the same care as the raw data:

- Do not redistribute outside the institutional archive.
- Do not upload to public model registries.
- If a participant withdraws consent post-archival, delete all files matching their sanitized email and re-run `retrain_all_keystroke.py` on the remaining users to remove cross-references in any aggregated impostor caches.
