# ml/trial_table_keystroke.py
#
# Per-trial result tables for the thesis: 5 most-recent enrollment samples
# per user, scored under the deployed decision rule.
#
#   Table 4.1 — josh, Profile Matcher (cold-start production path)
#   Table 4.2 — jessica, Random Forest (mature production path)
#
# Each table has a Genuine block (filled) and an Impostor block (blank
# placeholder for a follow-up classmate-impostor pass).
#
# Output: results/thesis_trial_tables.md

import os
import sys
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, 'results')
os.makedirs(RESULTS, exist_ok=True)

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'backend'))

import numpy as np
from database.db import SessionLocal
from database.models import User, KeystrokeTemplate
from train_keystroke_rf import extract_feature_vector, FEATURE_NAMES, _safe_filename
from keystroke_profile_matcher import compute_set_match_score


# Deployed decision rule (backend/routers/auth.py).
THR_DENY  = 0.55   # < THR_DENY        -> Denied
THR_GRANT = 0.80   # >= THR_GRANT      -> Granted (skip voice)
                   # in [THR_DENY, THR_GRANT) -> route to fusion

USERS = [
    {
        'label':   'P01 (josh)',
        'email':   'joshmayo1805@gmail.com',
        'scorer':  'profile_matcher',
        'caption': 'Cold-start production path — Profile Matcher (Gunetti-Picardi A+R)',
    },
    {
        'label':   'P02 (jessica)',
        'email':   'jessicamaenayve@gmail.com',
        'scorer':  'random_forest',
        'caption': 'Mature production path — Random Forest classifier',
    },
]


def decision_label(score):
    if score >= THR_GRANT:
        return 'Granted'
    if score >= THR_DENY:
        return 'Fusion'   # routed to voice fusion in production
    return 'Denied'


def latest_n_templates(db, user_id, n=5):
    return (
        db.query(KeystrokeTemplate)
        .filter(KeystrokeTemplate.user_id == user_id)
        .order_by(KeystrokeTemplate.enrolled_at.desc(), KeystrokeTemplate.id.desc())
        .limit(n)
        .all()
    )


def all_other_templates(db, user_id):
    return (
        db.query(KeystrokeTemplate)
        .filter(KeystrokeTemplate.user_id == user_id)
        .order_by(KeystrokeTemplate.enrolled_at.asc(), KeystrokeTemplate.id.asc())
        .all()
    )


def display_row(template):
    """Per-trial display columns shown in the table."""
    return {
        'avg_dwell':   float(template.dwell_mean or 0.0),
        'avg_flight':  float(template.flight_mean or 0.0),
        'cpm':         float(template.typing_speed_cpm or 0.0),
        'rhythm_cv':   float(template.rhythm_cv or 0.0),
        'backspace':   float(template.backspace_ratio or 0.0),
    }


def load_user_pkl(email):
    path = os.path.join(HERE, 'models', f"{_safe_filename(email)}_keystroke_rf.pkl")
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def _pm_vector_from_template(template, extra_keys, key_keys, flight_pair_keys, trigraph_keys):
    """
    Build a PM scoring vector directly from template JSON maps.

    The hardcoded FEATURE_NAMES extras stored in the user's pkl can drift
    out of date when the deployed phrase changes (e.g. our randomized-
    phrase rollout left old pkls pointing at digraphs the user no longer
    types). To keep PM scoring honest we instead build the live and
    reference vectors over the *intersection of keys present in the
    templates themselves* — that's what TypingDNA's same-text protocol
    actually compares.
    """
    feat_names = []
    vals = []

    def _push(prefix, source_map, keys):
        m = source_map or {}
        for k in keys:
            feat_names.append(f"{prefix}{k}")
            try:
                vals.append(float(m.get(k, 0.0) or 0.0))
            except (TypeError, ValueError):
                vals.append(0.0)

    _push('extra_',    template.extra_digraphs,     extra_keys)
    _push('key_',      template.key_dwell_map,      key_keys)
    _push('flight_',   template.flight_per_digraph, flight_pair_keys)
    _push('trigraph_', template.trigraph_map,       trigraph_keys)
    return feat_names, np.asarray(vals, dtype=np.float64)


def _shared_keys(templates, attr):
    """Keys present (with non-trivial value) in every template's <attr> map."""
    sets = []
    for t in templates:
        m = getattr(t, attr, None) or {}
        sets.append({k for k, v in m.items() if v is not None and float(v) > 0.0})
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def score_with_profile_matcher(trial_templates, ref_templates):
    """
    Score trials with TypingDNA-style A+R against the user's own
    enrollment set, using the keys actually present in *every* sample so
    the comparison is well-defined (no zero-padded slots dragging A/R
    down to 0).
    """
    all_t = list(trial_templates) + list(ref_templates)
    extra_keys       = _shared_keys(all_t, 'extra_digraphs')
    key_keys         = _shared_keys(all_t, 'key_dwell_map')
    flight_pair_keys = _shared_keys(all_t, 'flight_per_digraph')
    trigraph_keys    = _shared_keys(all_t, 'trigraph_map')

    print(f"  [PM] shared keys: extra={len(extra_keys)} key={len(key_keys)} "
          f"flight={len(flight_pair_keys)} trigraph={len(trigraph_keys)}")

    def vec(t):
        return _pm_vector_from_template(
            t, extra_keys, key_keys, flight_pair_keys, trigraph_keys
        )

    feat_names, _ = vec(trial_templates[0])
    ref_vectors = [vec(t)[1] for t in ref_templates]
    profile_std = np.zeros(len(feat_names))

    scores = []
    for t in trial_templates:
        _, v = vec(t)
        r = compute_set_match_score(v, feat_names, ref_vectors, profile_std)
        scores.append(float(r['score']))
    return scores


def score_with_random_forest(trial_templates, pkl):
    if pkl is None or pkl.get('model_type') == 'profile':
        raise RuntimeError("RF pkl not available for this user (model_type != 'rf')")
    feat_names       = pkl['feature_names']
    extra_keys       = pkl.get('extra_keys', [])
    key_keys         = pkl.get('key_keys', [])
    flight_pair_keys = pkl.get('flight_pair_keys', [])
    trigraph_keys    = pkl.get('trigraph_keys', [])
    pipeline         = pkl['pipeline']

    scores = []
    for t in trial_templates:
        v = extract_feature_vector(
            t,
            extra_keys=extra_keys, key_keys=key_keys,
            flight_pair_keys=flight_pair_keys, trigraph_keys=trigraph_keys,
        ).reshape(1, -1)
        scores.append(float(pipeline.predict_proba(v)[0][1]))
    return scores


def render_table(label, caption, rows, score_col_name, impostor_blank_n=5):
    """rows = list of dicts with keys: trial, avg_dwell, avg_flight, cpm,
    rhythm_cv, backspace, score, decision."""
    head = (
        f"### {label} — Genuine\n\n"
        f"_{caption}_\n\n"
        f"| Trial | Avg Dwell (ms) | Avg Flight (ms) | Typing Speed (cpm) | Rhythm CV | Backspace Ratio | {score_col_name} | Decision |\n"
        f"|---|---:|---:|---:|---:|---:|---:|:---:|\n"
    )
    body_lines = []
    for r in rows:
        body_lines.append(
            f"| {r['trial']} | {r['avg_dwell']:.0f} | {r['avg_flight']:.0f} | "
            f"{r['cpm']:.0f} | {r['rhythm_cv']:.2f} | {r['backspace']:.3f} | "
            f"{r['score']:.2f} | {r['decision']} |"
        )

    if rows:
        means = {
            'avg_dwell':  np.mean([r['avg_dwell']  for r in rows]),
            'avg_flight': np.mean([r['avg_flight'] for r in rows]),
            'cpm':        np.mean([r['cpm']        for r in rows]),
            'rhythm_cv':  np.mean([r['rhythm_cv']  for r in rows]),
            'backspace':  np.mean([r['backspace']  for r in rows]),
            'score':      np.mean([r['score']      for r in rows]),
        }
        mean_decision = decision_label(means['score'])
        body_lines.append(
            f"| **Mean** | **{means['avg_dwell']:.0f}** | **{means['avg_flight']:.0f}** | "
            f"**{means['cpm']:.0f}** | **{means['rhythm_cv']:.2f}** | **{means['backspace']:.3f}** | "
            f"**{means['score']:.2f}** | **{mean_decision}** |"
        )

    impostor_head = (
        f"\n\n### {label} — Impostor (to be filled)\n\n"
        f"_Classmate impostor attempts against the same user / scorer. "
        f"Pending capture session._\n\n"
        f"| Trial | Avg Dwell (ms) | Avg Flight (ms) | Typing Speed (cpm) | Rhythm CV | Backspace Ratio | {score_col_name} | Decision |\n"
        f"|---|---:|---:|---:|---:|---:|---:|:---:|\n"
    )
    impostor_body = "\n".join(
        f"| {i + 1} | — | — | — | — | — | — | — |"
        for i in range(impostor_blank_n)
    )
    impostor_body += f"\n| **Mean** | — | — | — | — | — | — | — |"

    return head + "\n".join(body_lines) + impostor_head + impostor_body


def main():
    db = SessionLocal()
    sections = []
    try:
        for i, cfg in enumerate(USERS, start=1):
            label = f"Table 4.{i} — {cfg['label']}"
            user = db.query(User).filter(User.username == cfg['email']).first()
            if user is None:
                print(f"[skip] {cfg['email']}: not in DB")
                continue

            trials = list(reversed(latest_n_templates(db, user.id, n=5)))  # chrono order
            if len(trials) < 5:
                print(f"[skip] {cfg['email']}: only {len(trials)} samples")
                continue

            trial_ids = {t.id for t in trials}
            ref = [t for t in all_other_templates(db, user.id) if t.id not in trial_ids]
            print(f"[{cfg['email']}] trials={len(trials)} reference_pool={len(ref)} scorer={cfg['scorer']}")

            pkl = load_user_pkl(cfg['email'])
            if cfg['scorer'] == 'profile_matcher':
                if len(ref) < 1:
                    print(f"  [skip] need at least 1 reference sample for PM")
                    continue
                scores = score_with_profile_matcher(trials, ref)
                score_col = 'PM Score'
            else:
                scores = score_with_random_forest(trials, pkl)
                score_col = 'RF Score'

            rows = []
            for idx, (t, s) in enumerate(zip(trials, scores), start=1):
                disp = display_row(t)
                rows.append({
                    'trial': f"Trial {idx}",
                    **disp,
                    'score': s,
                    'decision': decision_label(s),
                })
                print(f"  Trial {idx}: dwell={disp['avg_dwell']:.0f} flight={disp['avg_flight']:.0f} "
                      f"cpm={disp['cpm']:.0f} rhCV={disp['rhythm_cv']:.2f} bks={disp['backspace']:.3f} "
                      f"score={s:.3f} -> {decision_label(s)}")

            sections.append(render_table(label, cfg['caption'], rows, score_col))
    finally:
        db.close()

    if not sections:
        print("No tables produced.")
        return

    out_path = os.path.join(RESULTS, 'thesis_trial_tables.md')
    header = (
        "# Per-Trial Keystroke Result Tables\n\n"
        "Each user's five most-recent enrollment samples scored under the "
        "deployed decision rule from `backend/routers/auth.py`:\n\n"
        f"- score < {THR_DENY:.2f} -> **Denied**\n"
        f"- {THR_DENY:.2f} <= score < {THR_GRANT:.2f} -> **Fusion** (routed to voice gate in production)\n"
        f"- score >= {THR_GRANT:.2f} -> **Granted** (instant accept, voice skipped)\n\n"
        "Two production code paths are demonstrated:\n\n"
        "- **Table 4.1** uses the **Profile Matcher** (Gunetti-Picardi A+R), "
        "the cold-start scorer used while enrollment is still under 11 samples.\n"
        "- **Table 4.2** uses the **Random Forest** classifier, the mature "
        "scorer that takes over once a user has 11+ enrollment samples.\n\n"
        "Impostor blocks are placeholders to be filled from a follow-up "
        "classmate-impostor capture session.\n\n---\n\n"
    )
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(header + "\n\n---\n\n".join(sections) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == '__main__':
    main()
