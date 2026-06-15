# Multimodal Biometric Authentication System

**Project:** A two-factor authentication proof-of-concept combining keystroke dynamics and voice biometrics as an alternative to one-time passwords.  
**Author:** Cristian Josh Mayo  
**Institution:** Batangas State University  
**Defense status:** Successfully defended (2026)

---

## What this project contains

| Folder / file | What's inside |
|---|---|
| `backend/` | FastAPI server — auth routers, database models, crypto, fusion logic, PAD features |
| `frontend/` | Static HTML/JS pages — enrollment, login, dashboard UI |
| `ml/` | Training scripts, trained per-user models, ECAPA voice wrapper, antispoof samples |
| `ml/models/` | Trained keystroke (Random Forest) and voice (ECAPA-TDNN) models per participant |
| `data/` | External dataset info — see `data/DATASET_README.md` |
| `evaluate_t*.py` | Evaluation scripts for each Chapter 4 test (T1, T4, T6, T9) |
| `chapter4_output/` | All generated figures, tables, and raw CSVs for Chapter 4 |
| `reporting/` | Metric computation utilities |
| `results/` | Benchmark CSVs, ROC data, and thesis sample outputs |
| `docs/` | Chapter 4 results (`.docx` + `.md`), Software Testing Standards, system architecture, handoff notes |
| `demo/` | Visual demonstration assets and ASVspoof panel |
| `SETUP.md` | Full step-by-step environment rebuild instructions |

---

## How to run the system

### Prerequisites

Install the following on your machine before proceeding:

| Tool | Version | Purpose |
|---|---|---|
| Python | **3.10.x** | Required — runs the backend |
| PostgreSQL | 14+ | Database |
| FFmpeg | any recent | Audio decoding (used by Whisper and librosa) |
| A modern browser | Chrome recommended | Frontend uses AudioWorklet and `getUserMedia` |

---

### Step 1 — Create the Python environment

```powershell
py -3.10 -m venv venv310
venv310\Scripts\activate
pip install --upgrade pip
pip install -r requirements_py310.txt
```

> This installs FastAPI, SpeechBrain, Whisper, Torch (CPU), scikit-learn, bcrypt, and all other dependencies. It may take a few minutes.

---

### Step 2 — Set up the database

Create a local PostgreSQL database named `biometric_auth`, then run the initialization script:

```powershell
venv310\Scripts\activate
python backend/database/init_db.py
```

---

### Step 3 — Configure environment variables

```powershell
copy .env.example .env
```

Open `.env` and fill in your database credentials and a generated encryption key:

```
DB_USER=postgres
DB_PASSWORD=your_postgres_password
DB_HOST=localhost
DB_PORT=5432
DB_NAME=biometric_auth

ENCRYPTION_KEY=   ← generate with: python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

SMTP fields (email) are optional — the system works without them, but password reset emails will not send.

---

### Step 4 — Run the server

```powershell
venv310\Scripts\activate
start.bat
```

Choose **mode 1** (Testing) when prompted.

The system will be available at:  
**http://127.0.0.1:8000/static/pages/login.html**

---

### Step 5 — Register and log in

Since the database is fresh, start by enrolling a new account:  
**http://127.0.0.1:8000/static/pages/enroll.html**

Enrollment requires typing your chosen passphrase several times (keystroke training) and recording your voice. After enrollment, you can log in normally.

---

## System architecture (summary)

Authentication is a sequential pipeline:

1. **Password** (bcrypt) — `POST /api/auth/password`
2. **Voice challenge** — server issues 4 random words per login from a 60-word pool
3. **Keystroke** — phrase-independent Random Forest (Model B) is the primary gate
4. **Voice** — ECAPA-TDNN cosine similarity + Whisper phrase verification
5. **Fusion** — weighted score combination, invoked when keystroke confidence is borderline (0.55–0.79)
6. **Security-question fallback** — if biometrics fail

Full architecture details: `docs/SYSTEM_ARCHITECTURE_NEW.docx`

---

## Chapter 4 evaluation scripts

| Test | Script | Output |
|---|---|---|
| T1 — Keystroke algorithm comparison | `evaluate_t1_algorithm_comparison.py` | `chapter4_output/` |
| T1' — Keystroke attacks & replay | `evaluate_t1_keystroke_attacks.py`, `evaluate_t1_keystroke_replay.py` | `chapter4_output/` |
| T1 CMU benchmark | `evaluate_cmu_keystroke.py` | `chapter4_output/` |
| T4 — Voice algorithm comparison | `evaluate_t4_algorithm_comparison.py` | `chapter4_output/` |
| T4' — FGSM adversarial robustness | `evaluate_t4_fgsm.py` | `chapter4_output/` |
| T4 fairness | `evaluate_t4_fairness.py` | `chapter4_output/` |
| T6 — Liveness / anti-spoofing | `evaluate_t6_liveness*.py`, `evaluate_antispoof_samples.py` | `chapter4_output/` |
| T9 — System load | `evaluate_t9_load.py` | `chapter4_output/` |

All Chapter 4 results and narrative: `docs/02_Chapter_4_Results.docx`  
Standards mapping: `docs/01_Software_Testing_Standards.docx`

---

## Contact

**Cristian Josh Mayo** — cristianjoshmayo@gmail.com  
For questions after turnover, contact the author or the thesis adviser.
