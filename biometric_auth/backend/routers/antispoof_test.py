"""
Anti-spoof capture harness — saves WAV uploads into labeled folders so the
samples can be scored offline by AASIST + the cheap HF/flatness benchmark.

Endpoints:
  POST /api/antispoof/capture  body: {audio_data: <b64 wav>, group: "genuine"|"replay"|"clone"}
  GET  /api/antispoof/counts   -> {genuine: N, replay: N, clone: N}

The audio is saved verbatim — same pre-processing path as production
(speech.js: 16 kHz, mono, 16-bit PCM WAV, post trim + auto-gain). No DB,
no feature extraction, no models touched.
"""
import base64
import os
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()

GROUPS = {"genuine", "replay", "clone"}
SAMPLES_ROOT = (Path(__file__).resolve().parent.parent.parent
                / "ml" / "antispoof_samples")


class CaptureIn(BaseModel):
    audio_data: str = Field(..., description="base64 WAV (no data: prefix)")
    group: str


def _group_dir(group: str) -> Path:
    if group not in GROUPS:
        raise HTTPException(400, f"group must be one of {sorted(GROUPS)}")
    d = SAMPLES_ROOT / group
    d.mkdir(parents=True, exist_ok=True)
    return d


@router.post("/capture")
def capture(payload: CaptureIn):
    out_dir = _group_dir(payload.group)
    try:
        wav_bytes = base64.b64decode(payload.audio_data)
    except Exception as e:
        raise HTTPException(400, f"bad base64: {e}")
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF":
        raise HTTPException(400, "not a WAV file")

    ts = int(time.time() * 1000)
    fname = f"{payload.group}_{ts}.wav"
    fpath = out_dir / fname
    fpath.write_bytes(wav_bytes)

    count = sum(1 for f in out_dir.iterdir() if f.suffix.lower() == ".wav")
    return {"saved": fname, "group": payload.group, "count": count, "size_bytes": len(wav_bytes)}


@router.get("/counts")
def counts():
    out = {}
    for g in GROUPS:
        d = SAMPLES_ROOT / g
        out[g] = sum(1 for f in d.glob("*.wav")) if d.exists() else 0
    return out
