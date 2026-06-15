# ml/trial_table_voice.py
#
# Per-trial voice result tables for the thesis. Mirrors the keystroke
# trial-table layout: 5 most-recent enrollment/adaptive embeddings per
# user, scored under the deployed ECAPA-TDNN max-cosine rule.
#
#   Table 4.3 — josh,    ECAPA-TDNN cosine
#   Table 4.4 — jessica, ECAPA-TDNN cosine
#
# Output: results/thesis_trial_tables_voice.md

import os
import sys
import pickle
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, 'results')
os.makedirs(RESULTS, exist_ok=True)

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'backend'))

import numpy as np
from train_keystroke_rf import _safe_filename


# Deployed voice rule. The DEFAULT_THRESHOLD in ml/voice_ecapa.py is 0.68
# but each user's voice pkl stores a per-user threshold (typically 0.65)
# which is what verify_speaker actually uses. We read it from each pkl
# below; this constant is only the fallback for missing pkls.
VOICE_THR_DEFAULT = 0.68

USERS = [
    {
        'label':   'P01 (josh)',
        'email':   'joshmayo1805@gmail.com',
        'caption': 'ECAPA-TDNN max-cosine over the multi-slot speaker profile',
    },
    {
        'label':   'P02 (jessica)',
        'email':   'jessicamaenayve@gmail.com',
        'caption': 'ECAPA-TDNN max-cosine over the multi-slot speaker profile',
    },
]


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def decision_label(score, threshold):
    return 'Granted' if score >= threshold else 'Denied'


def load_voice_pkl(email):
    path = os.path.join(HERE, 'models', f"{_safe_filename(email)}_voice_ecapa.pkl")
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def fmt_ts(ts):
    if ts is None:
        return '—'
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts.replace('Z', '+00:00'))
        except Exception:
            return ts[:10]
    if isinstance(ts, datetime):
        return ts.strftime('%Y-%m-%d')
    return str(ts)[:10]


def render_table(label, caption, rows, threshold, impostor_blank_n=5):
    head = (
        f"### {label} — Genuine\n\n"
        f"_{caption}_\n\n"
        f"| Trial | Source | Date | Embedding L2 Norm | ECAPA Cosine | Threshold | Decision |\n"
        f"|---|---|---|---:|---:|---:|:---:|\n"
    )
    body_lines = []
    for r in rows:
        body_lines.append(
            f"| {r['trial']} | {r['source']} | {r['date']} | "
            f"{r['l2']:.3f} | {r['score']:.3f} | {threshold:.2f} | {r['decision']} |"
        )
    if rows:
        means = {
            'l2':    np.mean([r['l2']    for r in rows]),
            'score': np.mean([r['score'] for r in rows]),
        }
        body_lines.append(
            f"| **Mean** | — | — | **{means['l2']:.3f}** | **{means['score']:.3f}** | "
            f"**{threshold:.2f}** | **{decision_label(means['score'], threshold)}** |"
        )

    impostor_head = (
        f"\n\n### {label} — Impostor (to be filled)\n\n"
        f"_Classmate impostor recordings against the same speaker profile. "
        f"Pending capture session._\n\n"
        f"| Trial | Source | Date | Embedding L2 Norm | ECAPA Cosine | Threshold | Decision |\n"
        f"|---|---|---|---:|---:|---:|:---:|\n"
    )
    impostor_body = "\n".join(
        f"| {i + 1} | — | — | — | — | {threshold:.2f} | — |"
        for i in range(impostor_blank_n)
    )
    impostor_body += f"\n| **Mean** | — | — | — | — | {threshold:.2f} | — |"

    return head + "\n".join(body_lines) + impostor_head + impostor_body


def main():
    sections = []
    for i, cfg in enumerate(USERS, start=3):  # tables 4.3, 4.4
        label = f"Table 4.{i} — {cfg['label']}"
        pkl = load_voice_pkl(cfg['email'])
        if pkl is None:
            print(f"[skip] {cfg['email']}: no voice pkl")
            continue
        threshold = float(pkl.get('threshold', VOICE_THR_DEFAULT))
        embs = pkl.get('embeddings', [])
        enrollment = [e for e in embs if e.get('source') == 'enrollment']
        adaptive   = [e for e in embs if e.get('source') == 'adaptive']
        if len(enrollment) < 1 or len(adaptive) < 1:
            print(f"[skip] {cfg['email']}: enrollment={len(enrollment)} adaptive={len(adaptive)}")
            continue

        # Sort adaptive by timestamp asc, take the 5 most recent as trials.
        def _ts_key(e):
            t = e.get('ts')
            if isinstance(t, datetime):
                return t.timestamp()
            if isinstance(t, str):
                try:
                    return datetime.fromisoformat(t.replace('Z', '+00:00')).timestamp()
                except Exception:
                    return 0.0
            return 0.0

        adaptive.sort(key=_ts_key)
        trials = adaptive[-5:]
        # Production scores a fresh login embedding via max-cosine against the
        # *full* multi-slot profile (enrollment + adaptive). For an honest
        # demo we leave the trial slot out of its own reference but keep
        # every other slot — this is the deployed scoring rule applied LOO.
        trial_ids = {id(e) for e in trials}
        all_slots = enrollment + adaptive
        print(f"[{cfg['email']}] trials={len(trials)} (adaptive) "
              f"reference_pool={len(all_slots) - 1} (enrollment + other adaptive, LOO)")

        rows = []
        for idx, e in enumerate(trials, start=1):
            v = np.asarray(e['vec'], dtype=np.float64)
            l2 = float(np.linalg.norm(v))
            ref_vecs = [
                np.asarray(o['vec'], dtype=np.float64)
                for o in all_slots if id(o) != id(e)
            ]
            score = max(cosine(v, r) for r in ref_vecs) if ref_vecs else 0.0
            src = e.get('source', '—') or '—'
            date = fmt_ts(e.get('ts'))
            dec = decision_label(score, threshold)
            rows.append({
                'trial':    f"Trial {idx}",
                'source':   src,
                'date':     date,
                'l2':       l2,
                'score':    score,
                'decision': dec,
            })
            print(f"  Trial {idx}: src={src:>10s} date={date} l2={l2:.3f} cos={score:.3f} -> {dec}")

        sections.append(render_table(label, cfg['caption'], rows, threshold))

    if not sections:
        print("No tables produced.")
        return

    out_path = os.path.join(RESULTS, 'thesis_trial_tables_voice.md')
    header = (
        "# Per-Trial Voice Result Tables\n\n"
        "Each user's five most-recent ECAPA-TDNN speaker embeddings (drawn "
        "from the multi-slot voice profile pickle) scored under the deployed "
        "voice rule from `ml/voice_ecapa.py`:\n\n"
        f"- cosine < user threshold -> **Denied**\n"
        f"- cosine >= user threshold -> **Granted**\n\n"
        f"Each user's voice pkl stores its own per-user threshold "
        f"(typically 0.65); the constant `DEFAULT_THRESHOLD = 0.68` in "
        f"`ml/voice_ecapa.py` is only the fallback for fresh profiles. "
        f"The exact threshold applied is shown per row.\n\n"
        "Each trial is one of the user's most recent **adaptive (login-time)** "
        "embeddings, scored as **max cosine similarity** against every other "
        "slot in the user's multi-slot profile (leave-one-out). This mirrors "
        "the production scoring rule from `ml/voice_ecapa.py verify_speaker`, "
        "which compares a fresh login embedding against the full enrollment + "
        "adaptive slot pool with max-cosine.\n\n"
        "Per-recording acoustic statistics (pitch, SNR, voiced fraction) are "
        "not shown here because the multi-slot pkl stores only the 192-dim "
        "ECAPA embedding alongside its source label and timestamp; the raw "
        "audio is discarded after enrollment for privacy.\n\n"
        "Impostor blocks are placeholders to be filled from a follow-up "
        "classmate-impostor capture session.\n\n---\n\n"
    )
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(header + "\n\n---\n\n".join(sections) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == '__main__':
    main()
