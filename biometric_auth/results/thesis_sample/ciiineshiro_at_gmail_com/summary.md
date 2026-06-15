# Thesis sample bundle — ciiineshiro@gmail.com

This folder contains one matched session of raw and processed data for the
multimodal biometric authentication pipeline.

## Keystroke

- **Raw**: `keystroke_raw.json` — every keydown/keyup event with millisecond
  timestamps, captured by `frontend/js/keystroke.js`.
- **Processed**: `keystroke_features.json` — the row inserted into
  `keystroke_templates` (dwell, flight, p2p, rhythm, digraphs, …). This is
  what Model B (phrase-independent RF) scores at login.
- **Figure**: `keystroke_timeline.png` — raw press/release events as a timeline strip.

## Voice

- **Raw**: `voice_raw.wav` — submitted audio (16 kHz mono).
- **Figure 1**: `voice_waveform.png` — amplitude vs. time.
- **Figure 2**: `voice_melspec.png` — log-mel spectrogram (80 bins, 10 ms hop).
  This is the actual input ECAPA-TDNN sees; MFCCs are NOT used in production.
- **Figure 3**: `voice_embedding.png` — the 192-dim speaker embedding produced
  by ECAPA-TDNN, visualised as a heatmap row. Saved as `voice_embedding.npy`
  for any downstream cosine-similarity analysis.

## Decision

- `decision.json` — last 10 entries from `auth_logs` for this user
  (per-modality scores, fused score, grant/deny, threshold, template maturity).

## Suggested figure layout

| Modality | Raw (left) | Processed (right) |
|----------|------------|-------------------|
| Keystroke | timeline strip | feature table from `keystroke_features.json` |
| Voice | waveform | mel-spectrogram → ECAPA embedding → cosine score |
| Phrase | issued challenge | Whisper transcript |
| Decision | per-modality scores | fused score → outcome |
