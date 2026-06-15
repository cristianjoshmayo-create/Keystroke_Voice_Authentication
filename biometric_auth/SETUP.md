# SETUP.md — Rebuilding the System

This document walks a reviewer through rebuilding the development environment from a clean machine to a running system.

**Target platform:** Windows 10 / 11 (the system was developed and defended on Windows). Linux and macOS should work for the backend, but ECAPA model paths and `start.bat` assume Windows.

---

## 1. Prerequisites

Install the following before continuing:

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.10.x (**primary — runs the backend**) | FastAPI backend, SpeechBrain, Whisper, all training scripts |
| Python | 3.14.x (secondary, optional) | A few evaluation utilities; not required to run the system |
| PostgreSQL client | 14+ | Restore the database dump |
| Git | any recent | Cloning, history |
| FFmpeg | any recent | Audio decoding (used by Whisper / librosa) |
| A modern Chromium browser | — | Frontend uses AudioWorklet and `getUserMedia` |

A Supabase Postgres instance (cloud) was used during development. For local turnover, a local PostgreSQL works — point the `.env` `DB_*` values at it.

---

## 2. Get the project

```powershell
cd C:\Path\To\Wherever
# unzip the turnover archive, or
git clone <repo-url> biometric_auth
cd biometric_auth
```

---

## 3. Create the two virtual environments

The system uses **two Python versions**, and the naming is counter-intuitive — read carefully:

| Folder | Python version | What it is | Required to run the system? |
|---|---|---|---|
| `venv310` | 3.10.11 | **The real backend environment.** Has FastAPI, SpeechBrain, Whisper, bcrypt, cryptography (Fernet), webrtcvad, noisereduce, librosa, torch (CPU). | **Yes — this is what `start.bat` and all training/evaluation scripts must run under.** |
| `venv` | 3.14.3 | A partial environment used during development for a subset of evaluation scripts. Does **not** contain bcrypt, cryptography, SpeechBrain, or Whisper — cannot run the backend. | No. Skip it unless a specific evaluation script complains. |

```powershell
# Primary env — required (Python 3.10)
py -3.10 -m venv venv310
venv310\Scripts\activate
pip install --upgrade pip
pip install -r requirements_py310.txt
deactivate

# Secondary env — optional (Python 3.14)
python -m venv venv
venv310\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
deactivate
```

> **Note on `requirements*.txt`:** these files were generated with `pip freeze` against the exact environments used during defense. If you regenerate them, run the freeze under the matching Python version (`venv310\Scripts\python -m pip freeze > requirements_py310.txt`).

### Activating the primary env going forward

Everywhere in this document, when a command block uses `venv310\Scripts\activate`, replace it with:

```powershell
venv310\Scripts\activate
```

The `start.bat` script does **not** auto-activate. Activate `venv310` in your shell before running it, or run uvicorn directly with the full interpreter path:

```powershell
.\venv310\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

---

## 4. Configure environment variables

Copy the template and fill in real values:

```powershell
copy .env.example .env
notepad .env
```

`.env` keys (all required):

| Key | What it is |
|---|---|
| `DB_USER` | Postgres user |
| `DB_PASSWORD` | Postgres password |
| `DB_HOST` | Postgres host (`localhost` or Supabase pooler URL) |
| `DB_PORT` | Postgres port (usually `5432` or `6543` for Supabase pooler) |
| `DB_NAME` | Database name |
| `ENCRYPTION_KEY` | Fernet key used to encrypt `users.phrase` and `security_questions.question`. **Must match the key that was used to encrypt the data in `db_dump.sql`, or the encrypted columns cannot be read.** |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM_NAME` | Outbound email (password reset, account unlock, anomaly alerts). Use a Gmail App Password or any SMTP account. |
| `APP_BASE_URL` | Public URL the email links should point to. For local: `http://127.0.0.1:8000`. |

If you do **not** have the original `ENCRYPTION_KEY`, you can still run the system — just register new test users. Existing encrypted phrases in the dump will be unreadable, so login as old users will fail at the phrase-decryption step.

---

## 5. Restore the database

If `db_dump.sql` is included:

```powershell
# Local Postgres
createdb -U postgres biometric_auth
psql -U postgres -d biometric_auth -f db_dump.sql
```

If `db_dump.sql` is **not** included, create the schema from the ORM models:

```powershell
venv310\Scripts\activate
python -c "from backend.database.db import engine; from backend.database.models import Base; Base.metadata.create_all(engine)"
```

This gives an empty schema. You will need to register new users from the UI.

---

## 6. First-run model downloads (one-time)

The first time you run the system or train a voice model, SpeechBrain will download the pretrained ECAPA-TDNN weights from HuggingFace (~80 MB) into a cache folder. Internet access is required for that first launch.

`backend/main.py` sets `HF_HUB_DISABLE_SYMLINKS=1` before importing anything that touches HuggingFace — this is a Windows-specific fix for `WinError 1314`.

---

## 7. Launch the system

```powershell
start.bat
```

`start.bat` is interactive:

- `1` → stable mode (no auto-reload) — use this for demos and evaluations
- `2` → development mode (auto-reload) — use this when editing code

Or manually:

```powershell
venv310\Scripts\activate
cd backend
uvicorn main:app --host 127.0.0.1 --port 8000           # stable
uvicorn main:app --host 127.0.0.1 --port 8000 --reload  # dev
```

Open in a browser:

- Login: <http://127.0.0.1:8000/static/pages/login.html>
- Enrollment: <http://127.0.0.1:8000/static/pages/enroll.html>
- Anti-spoof capture harness: <http://127.0.0.1:8000/static/pages/antispoof_test.html>

---

## 8. Training models manually

Models are saved per-user under `ml/models/`. Filenames sanitize the email (`@` → `_at_`, `.` → `_`).

```powershell
venv310\Scripts\activate

# Keystroke — Model A (phrase-aware RF/GBM, fallback/diagnostic)
python ml\train_keystroke_rf.py <email>

# Keystroke — Model B (phrase-independent RF, PRIMARY gate)
python ml\train_phrase_independent.py <email>

# Retrain all keystroke models for every existing user
python retrain_all_keystroke.py
python migrate_phrase_independent.py

# Voice model (uses venv310 if SpeechBrain version requires Python 3.10)
python ml\train_voice_cnn.py <email>
```

---

## 9. Reproducing Chapter 4 evaluations

Each `evaluate_t*.py` at the project root is standalone. From the project root with `venv` activated:

```powershell
python evaluate_t1_algorithm_comparison.py
python evaluate_t1_keystroke_attacks.py
python evaluate_t1_keystroke_replay.py
python evaluate_cmu_keystroke.py
python evaluate_t4_algorithm_comparison.py
python evaluate_t4_fgsm.py
python evaluate_t4_fairness.py
python evaluate_t6_liveness.py
python evaluate_t6_liveness_asvspoof_la.py
python evaluate_t6_liveness_asvspoof_pa.py
python evaluate_antispoof_samples.py
python evaluate_t9_load.py
```

Outputs land in `chapter4_output/`, `reporting/`, or as top-level CSVs (`t6_asvspoof2019_pa_scores.csv`, `table_4_6_2_ecapa_2019pa.csv`).

Some T4 / T6 scripts expect external datasets in `data/` (see [`data/DATASET_README.md`](data/DATASET_README.md)).

---

## 10. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `WinError 1314` while loading SpeechBrain | Symlinks blocked on Windows | Already mitigated in `main.py`. If running a script directly, set `set HF_HUB_DISABLE_SYMLINKS=1` first. |
| `cryptography.fernet.InvalidToken` on login | Wrong `ENCRYPTION_KEY` for existing encrypted data | Use the original key, or wipe and re-register users. |
| Voice login fails with `phrase mismatch` for everybody | Whisper not finding ffmpeg | Install FFmpeg and ensure it is on `PATH`. |
| Microphone records but voice score is always near zero | Browser audio processing was re-enabled | Confirm `js/speech.js` still passes `echoCancellation: false, noiseSuppression: false, autoGainControl: false`. |
| `psycopg2` connection drops on Supabase | Pool exhausted | `database/db.py` already sets `pool_pre_ping` and keepalives; verify the Supabase pooler port (`6543`) is in `.env`. |

---

## 11. Stopping and cleaning up

`Ctrl+C` in the terminal stops `uvicorn`. No background services are installed by `start.bat`.

To wipe and start over:

```powershell
python clear_database.py    # drops and recreates all tables
```

This is destructive — only use it on a local/test DB.
