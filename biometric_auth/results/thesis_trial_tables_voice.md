# Per-Trial Voice Result Tables

Each user's five most-recent ECAPA-TDNN speaker embeddings (drawn from the multi-slot voice profile pickle) scored under the deployed voice rule from `ml/voice_ecapa.py`:

- cosine < user threshold -> **Denied**
- cosine >= user threshold -> **Granted**

Each user's voice pkl stores its own per-user threshold (typically 0.65); the constant `DEFAULT_THRESHOLD = 0.68` in `ml/voice_ecapa.py` is only the fallback for fresh profiles. The exact threshold applied is shown per row.

Each trial is one of the user's most recent **adaptive (login-time)** embeddings, scored as **max cosine similarity** against every other slot in the user's multi-slot profile (leave-one-out). This mirrors the production scoring rule from `ml/voice_ecapa.py verify_speaker`, which compares a fresh login embedding against the full enrollment + adaptive slot pool with max-cosine.

Per-recording acoustic statistics (pitch, SNR, voiced fraction) are not shown here because the multi-slot pkl stores only the 192-dim ECAPA embedding alongside its source label and timestamp; the raw audio is discarded after enrollment for privacy.

Impostor blocks are placeholders to be filled from a follow-up classmate-impostor capture session.

---

### Table 4.3 — P01 (josh) — Genuine

_ECAPA-TDNN max-cosine over the multi-slot speaker profile_

| Trial | Source | Date | Embedding L2 Norm | ECAPA Cosine | Threshold | Decision |
|---|---|---|---:|---:|---:|:---:|
| Trial 1 | adaptive | 2026-05-02 | 351.851 | 0.718 | 0.65 | Granted |
| Trial 2 | adaptive | 2026-05-03 | 351.324 | 0.485 | 0.65 | Denied |
| Trial 3 | adaptive | 2026-05-03 | 310.769 | 0.721 | 0.65 | Granted |
| Trial 4 | adaptive | 2026-05-03 | 333.001 | 0.663 | 0.65 | Granted |
| Trial 5 | adaptive | 2026-05-03 | 344.366 | 0.663 | 0.65 | Granted |
| **Mean** | — | — | **338.262** | **0.650** | **0.65** | **Denied** |

### Table 4.3 — P01 (josh) — Impostor (to be filled)

_Classmate impostor recordings against the same speaker profile. Pending capture session._

| Trial | Source | Date | Embedding L2 Norm | ECAPA Cosine | Threshold | Decision |
|---|---|---|---:|---:|---:|:---:|
| 1 | — | — | — | — | 0.65 | — |
| 2 | — | — | — | — | 0.65 | — |
| 3 | — | — | — | — | 0.65 | — |
| 4 | — | — | — | — | 0.65 | — |
| 5 | — | — | — | — | 0.65 | — |
| **Mean** | — | — | — | — | 0.65 | — |

---

### Table 4.4 — P02 (jessica) — Genuine

_ECAPA-TDNN max-cosine over the multi-slot speaker profile_

| Trial | Source | Date | Embedding L2 Norm | ECAPA Cosine | Threshold | Decision |
|---|---|---|---:|---:|---:|:---:|
| Trial 1 | adaptive | 2026-05-02 | 347.146 | 0.692 | 0.65 | Granted |
| Trial 2 | adaptive | 2026-05-02 | 349.614 | 0.802 | 0.65 | Granted |
| Trial 3 | adaptive | 2026-05-02 | 313.985 | 0.802 | 0.65 | Granted |
| Trial 4 | adaptive | 2026-05-02 | 349.662 | 0.800 | 0.65 | Granted |
| Trial 5 | adaptive | 2026-05-02 | 349.421 | 0.731 | 0.65 | Granted |
| **Mean** | — | — | **341.965** | **0.766** | **0.65** | **Granted** |

### Table 4.4 — P02 (jessica) — Impostor (to be filled)

_Classmate impostor recordings against the same speaker profile. Pending capture session._

| Trial | Source | Date | Embedding L2 Norm | ECAPA Cosine | Threshold | Decision |
|---|---|---|---:|---:|---:|:---:|
| 1 | — | — | — | — | 0.65 | — |
| 2 | — | — | — | — | 0.65 | — |
| 3 | — | — | — | — | 0.65 | — |
| 4 | — | — | — | — | 0.65 | — |
| 5 | — | — | — | — | 0.65 | — |
| **Mean** | — | — | — | — | 0.65 | — |
