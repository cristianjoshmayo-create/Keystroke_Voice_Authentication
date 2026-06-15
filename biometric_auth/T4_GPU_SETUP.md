# T4 — ASVspoof 2019 LA evaluation on a GPU laptop

End-to-end recipe to run the **ECAPA-TDNN under TTS/VC spoofing attack**
evaluation on a different machine with a CUDA GPU. CPU pass = 6–7 hours;
GPU pass = ~10–30 minutes (depends on card).

What this produces:
- `chapter4_output/raw_csv/t4_asvspoof2019_la_scores.csv` — per-trial scores
- `chapter4_output/tables/table_4_4_2_ecapa_2019la.csv` — summary table
- `chapter4_output/figures/fig_4_4_2_roc_2019la.png` and `…_det_2019la.png`

---

## 0. What you need on the laptop

- **Windows / Linux / macOS** (commands below are Windows; adapt slashes for *nix)
- **Python 3.10** (`venv310` was built on 3.10 because SpeechBrain + torch are most stable here)
- **NVIDIA driver** new enough for the CUDA toolkit you'll install (`nvidia-smi` should work)
- **~25 GB free disk** (7 GB zip + ~10 GB extracted audio + caches + outputs)
- **~6 GB free RAM** (ECAPA model is small but soundfile buffers add up)

Check Python:

```bat
python --version
```

Check GPU is visible:

```bat
nvidia-smi
```

---

## 1. Copy the project files

You need **these files only** from the source machine — the rest of the
biometric-auth project is not required for T4.

```
biometric_auth/
├── evaluate_asvspoof2019_la.py         # the eval script
├── ml/
│   └── voice_ecapa.py                  # ECAPA wrapper
├── reporting/
│   └── biometric_metrics.py            # EER/AUC/min-DCF helpers
└── (chapter4_output/ will be auto-created)
```

Easiest: zip those three files + the `reporting/` dir and copy via Drive /
USB / SCP. Total < 100 KB.

---

## 2. Create the Python venv and install dependencies

```bat
cd biometric_auth
py -3.10 -m venv venv310
venv310\Scripts\activate
python -m pip install --upgrade pip
```

### 2a. Install PyTorch **with CUDA** (this is the critical step)

Do NOT just `pip install torch` — that gives the CPU build on Windows.

1. Check your CUDA version: `nvidia-smi` → top-right "CUDA Version".
2. Go to <https://pytorch.org/get-started/locally/> and pick the matching
   wheel.
3. For most recent NVIDIA cards (CUDA 12.1), the command is:

   ```bat
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```

### 2b. Install the rest

```bat
pip install speechbrain numpy scipy soundfile librosa matplotlib
```

### 2c. Verify CUDA is wired up

```bat
python -c "import torch; print('cuda?', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a')"
```

You should see something like:
```
cuda? True | device: NVIDIA GeForce RTX 3060
```

If it prints `False`, the wrong torch wheel got installed. Uninstall and
redo step 2a.

---

## 3. Make ECAPA use the GPU

Open `ml/voice_ecapa.py` and find the line (around line 227):

```python
run_opts={"device": "cpu"},
```

Replace with:

```python
run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
```

That's the only code change needed. SpeechBrain handles the rest.

---

## 4. Download the dataset

ASVspoof 2019 LA — 7.1 GB zip, hosted by University of Edinburgh.

```bat
mkdir data\asvspoof2019_LA
cd data\asvspoof2019_LA
curl -L --retry 10 --retry-delay 5 --retry-all-errors --connect-timeout 30 ^
  -o LA.zip ^
  "https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip?sequence=3&isAllowed=y"
```

The DataShare server is reliable but slow; expect ~20–60 minutes.

Verify the file looks right (should be ~7.2 GB):

```bat
dir LA.zip
```

---

## 5. Extract what we need

We need (a) the protocols + scores + README, and (b) only the **eval**
flac files. Skipping train/dev saves ~4 GB.

```bat
:: Still in data\asvspoof2019_LA
:: Protocols + scores + README (small)
tar -xf LA.zip "LA/ASVspoof2019_LA_asv_protocols/*" ^
               "LA/ASVspoof2019_LA_cm_protocols/*" ^
               "LA/ASVspoof2019_LA_asv_scores/*" ^
               "LA/README.LA.txt"

:: Eval flac (~3.7 GB, 71,933 files, takes a few minutes)
tar -xf LA.zip "LA/ASVspoof2019_LA_eval/flac/*"
```

> On Linux/macOS use `unzip -oq LA.zip "LA/.../*"` instead of `tar -xf`.

Verify file count:

```bat
dir /b /s LA\ASVspoof2019_LA_eval\flac\*.flac | find /c /v ""
```

Should print **71933**.

Go back to project root:

```bat
cd ..\..
```

---

## 6. Smoke test (30 sec on GPU)

```bat
venv310\Scripts\python.exe evaluate_asvspoof2019_la.py --phase embed --limit 20
```

You should see:

```
[T4] loaded 102,579 eval trials
[T4] enrolment: 48 speakers, 696 files total
[T4] found 71,933 flac files in 1.2s
[T4] embed phase: need=20  cached=0  todo=20
  Loading ECAPA-TDNN pretrained model ...
  ✅ ECAPA-TDNN model loaded
[T4] embed phase done in 0.0 min  failed=0  missing=0
```

If `failed=0` and `missing=0`, the pipeline is healthy. (First run also
downloads the ECAPA-TDNN weights, ~80 MB.)

Now wipe the smoke cache so the full run starts clean:

```bat
del data\asvspoof2019_LA\ecapa_eval_cache.npz
```

---

## 7. Full embed pass (the long one)

```bat
venv310\Scripts\python.exe evaluate_asvspoof2019_la.py --phase embed
```

Expected runtime by hardware (very rough):

| GPU                       | Estimated time |
|---------------------------|----------------|
| RTX 4090 / A100           | 5–10 min       |
| RTX 3060 / 3070           | 15–25 min      |
| RTX 2060 / GTX 1660 / Mx550 | 30–60 min    |
| CPU (no GPU)              | 6–7 hours      |

The script auto-saves the `.npz` cache every 200 embeddings. **If it
crashes or you Ctrl-C, just rerun the same command — it resumes from
where it left off.**

You can watch progress; it prints lines like:

```
  [ 4000/71933]  35.2 emb/s  ETA 32.2 min  cached=4,020
```

---

## 8. Score + metrics

Fast once embeddings are cached (~30 seconds total):

```bat
venv310\Scripts\python.exe evaluate_asvspoof2019_la.py --phase score
venv310\Scripts\python.exe evaluate_asvspoof2019_la.py --phase metrics
```

Or chain everything (re-runs the metrics phase even if embed/score are
already done):

```bat
venv310\Scripts\python.exe evaluate_asvspoof2019_la.py --phase all
```

You'll get a console summary like:

```
===================================================================
  T4 — ECAPA-TDNN under ASVspoof 2019 LA-eval spoofing attack
===================================================================
  ASV  EER  :  X.XX%  [ , ]   AUC=
  SPF  EER  : XX.XX%  [ , ]   (target vs spoof)
  SPF-FAR @ prod thr 0.68 : XX.XX%   (BPCER=X.XX%)
  per-attack SPF-FAR @ prod thr:
    A07  n= 4914  FAR= XX.XX%  mean=
    A08  n= 4914  FAR= XX.XX%  mean=
    ...
```

---

## 9. Collect the outputs

```bat
dir chapter4_output\raw_csv\t4_asvspoof2019_la_scores.csv
dir chapter4_output\tables\table_4_4_2_ecapa_2019la.csv
dir chapter4_output\figures\fig_4_4_2_roc_2019la.png
dir chapter4_output\figures\fig_4_4_2_det_2019la.png
```

Zip the `chapter4_output\` folder and copy it back to the main machine
for inclusion in the chapter.

---

## Troubleshooting

### `cuda? False` after step 2c
The CPU build of torch got installed. Run
`pip uninstall torch torchvision torchaudio` then redo step 2a using the
correct `--index-url` for your CUDA version.

### `FileNotFoundError ... ecapa_eval_cache.npz`
You hit the original save_cache bug. The fix is already in the script you
copied (`save_cache` writes via a file object). If you somehow still see
this, confirm the function reads:

```python
def save_cache(cache):
    tmp = CACHE_NPZ.with_name(CACHE_NPZ.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **cache)
    tmp.replace(CACHE_NPZ)
```

### `WinError 1314` from SpeechBrain on Windows
The Windows symlink fix is already inside `ml/voice_ecapa.py`. If you
still hit it, enable Windows Developer Mode or run the terminal as
Administrator.

### `Out of memory` on GPU
ECAPA is small (~7M params) so OOM is unusual, but if it happens with a
2GB card, lower batch by editing `extract_embedding` to ensure only one
utterance is fed at a time (the current code already does this — there's
no batching). Closing other GPU apps usually fixes it.

### Audio file not found
If `missing=N` in the smoke test is anything other than 0, the extraction
in step 5 didn't pull every eval flac. Re-run the `tar -xf` for
`LA/ASVspoof2019_LA_eval/flac/*`. The expected count is **71,933**.

### Resume after interruption
Just rerun the same `--phase embed` command. The script reads the npz
cache and only processes uncached files.

---

## Sanity check vs the literature

Published ECAPA-TDNN ASV-EER on ASVspoof 2019 LA-eval (bonafide trials
only, no spoofing) is roughly **1–3%**. SPF-EER (bonafide-target vs
spoofed-target) is typically **20–50%** depending on the operating
point — ECAPA without a CM is genuinely fragile against TTS/VC attacks.

If your ASV-EER comes back >10% or SPF-EER comes back near 0% / 50%,
something's wrong — check the smoke test output for `missing` or
`failed` counts.
