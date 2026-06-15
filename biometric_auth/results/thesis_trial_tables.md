# Per-Trial Keystroke Result Tables

Each user's five most-recent enrollment samples scored under the deployed decision rule from `backend/routers/auth.py`:

- score < 0.55 -> **Denied**
- 0.55 <= score < 0.80 -> **Fusion** (routed to voice gate in production)
- score >= 0.80 -> **Granted** (instant accept, voice skipped)

Two production code paths are demonstrated:

- **Table 4.1** uses the **Profile Matcher** (Gunetti-Picardi A+R), the cold-start scorer used while enrollment is still under 11 samples.
- **Table 4.2** uses the **Random Forest** classifier, the mature scorer that takes over once a user has 11+ enrollment samples.

Impostor blocks are placeholders to be filled from a follow-up classmate-impostor capture session.

---

### Table 4.1 — P01 (josh) — Genuine

_Cold-start production path — Profile Matcher (Gunetti-Picardi A+R)_

| Trial | Avg Dwell (ms) | Avg Flight (ms) | Typing Speed (cpm) | Rhythm CV | Backspace Ratio | PM Score | Decision |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Trial 1 | 157 | 61 | 316 | 0.51 | 0.000 | 0.74 | Fusion |
| Trial 2 | 141 | 49 | 338 | 0.36 | 0.000 | 0.73 | Fusion |
| Trial 3 | 154 | 109 | 265 | 0.82 | 0.000 | 0.77 | Fusion |
| Trial 4 | 151 | 78 | 293 | 0.41 | 0.000 | 0.80 | Fusion |
| Trial 5 | 134 | 50 | 296 | 0.34 | 0.040 | 0.74 | Fusion |
| **Mean** | **148** | **69** | **302** | **0.49** | **0.008** | **0.76** | **Fusion** |

### Table 4.1 — P01 (josh) — Impostor (to be filled)

_Classmate impostor attempts against the same user / scorer. Pending capture session._

| Trial | Avg Dwell (ms) | Avg Flight (ms) | Typing Speed (cpm) | Rhythm CV | Backspace Ratio | PM Score | Decision |
|---|---:|---:|---:|---:|---:|---:|:---:|
| 1 | — | — | — | — | — | — | — |
| 2 | — | — | — | — | — | — | — |
| 3 | — | — | — | — | — | — | — |
| 4 | — | — | — | — | — | — | — |
| 5 | — | — | — | — | — | — | — |
| **Mean** | — | — | — | — | — | — | — |

---

### Table 4.2 — P02 (jessica) — Genuine

_Mature production path — Random Forest classifier_

| Trial | Avg Dwell (ms) | Avg Flight (ms) | Typing Speed (cpm) | Rhythm CV | Backspace Ratio | RF Score | Decision |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Trial 1 | 87 | 162 | 248 | 0.56 | 0.000 | 1.00 | Granted |
| Trial 2 | 99 | 218 | 195 | 0.55 | 0.000 | 1.00 | Granted |
| Trial 3 | 85 | 144 | 269 | 0.80 | 0.000 | 1.00 | Granted |
| Trial 4 | 85 | 144 | 269 | 0.80 | 0.000 | 1.00 | Granted |
| Trial 5 | 87 | 130 | 192 | 0.52 | 0.129 | 1.00 | Granted |
| **Mean** | **89** | **160** | **235** | **0.65** | **0.026** | **1.00** | **Granted** |

### Table 4.2 — P02 (jessica) — Impostor (to be filled)

_Classmate impostor attempts against the same user / scorer. Pending capture session._

| Trial | Avg Dwell (ms) | Avg Flight (ms) | Typing Speed (cpm) | Rhythm CV | Backspace Ratio | RF Score | Decision |
|---|---:|---:|---:|---:|---:|---:|:---:|
| 1 | — | — | — | — | — | — | — |
| 2 | — | — | — | — | — | — | — |
| 3 | — | — | — | — | — | — | — |
| 4 | — | — | — | — | — | — | — |
| 5 | — | — | — | — | — | — | — |
| **Mean** | — | — | — | — | — | — | — |
