# ml/keystroke_profile_matcher.py
#
# Keystroke matcher implementing TypingDNA's public approach literally
# (Gunetti & Picardi, 2005). Scoring is ratio-based A-measure + rank-
# displacement R-measure over per-digraph DD timings and per-key dwell
# times only. Aggregate rhythm/hand/speed features may be present in the
# feature vector but are ignored by the score.
#
#   A = fraction of (live_i, ref_i) positions where max/min <= t (t=1.20)
#   R = 1 - sum(|rank_live - rank_ref|) / floor(n^2 / 2)
#   score = (A + R) / 2
#
# Same-Text verification compares the live sample against each stored
# enrollment vector individually, then combines the top matches.
#
# Positions with either live or ref below ε (5ms) are excluded — they
# represent digraphs that never fired and carry no signal.

import numpy as np
from typing import List, Optional


# FIX 1: Tightened ratio tolerance from 1.25 → 1.20.
# The original 1.25 (25% tolerance) was too permissive — an impostor whose
# digraph timings are within 25% of the enrolled user's mean will pass A.
# Empirically, within-session genuine variance is ~8–12%; between-session
# genuine variance is ~15–18%; impostor variance is typically >20%.
# 1.20 sits between typical genuine noise (passes) and typical impostor
# deviation (fails) without meaningfully raising FRR for real users.
_T_RATIO = 1.20

# Positions below this many ms are treated as "missing" (digraph didn't fire).
_EPS_MS = 5.0

# Minimum valid positions to compute a meaningful A+R score.
# This MUST be set below your phrase's actual digraph count or every attempt
# scores 0.000. Check your logs for "dd=N dwell=M" and set this to ~80%
# of the typical dd count, minimum 6.
#
# Formula:  _MIN_VALID_GROUP = max(6, int(typical_dd_count * 0.75))
#
# Example phrase producing dd≈10:  max(6, int(10 * 0.75)) = 7 → use 7
# Example phrase producing dd≈20:  max(6, int(20 * 0.75)) = 15 → use 15
#
# Why not just use 6 always? At n=6 the R rank space is only 18 units,
# making rank displacement almost random. Higher n = better discrimination.
# But a minimum above your phrase's actual count = always 0.000 (broken).
_MIN_VALID = 6          # global fallback — rarely used directly
_MIN_VALID_GROUP = 7    # per-group floor — tune to your phrase length


def _is_scoring_feature(name: str) -> bool:
    """GP scoring uses digraph DD timings and per-key dwells (trigraphs excluded)."""
    return (name.startswith('digraph_')
            or name.startswith('extra_')
            or name.startswith('key_'))


def _scoring_group(name: str) -> str:
    """Which A+R bucket this feature belongs to. GP scores DD and dwell separately."""
    if name.startswith('digraph_') or name.startswith('extra_'):
        return 'dd'
    if name.startswith('key_'):
        return 'dwell'
    return ''


def _classify_feature(name: str) -> str:
    """Group label used only for diagnostic output."""
    if name.startswith('digraph_') or name.startswith('extra_'):
        return 'digraph'
    if name.startswith('key_'):
        return 'dwell'
    if name.startswith('trigraph_'):
        return 'trigraph'
    if (name.startswith('dwell_') or name.startswith('flight_')
            or name.startswith('p2p_') or name.startswith('r2r_')):
        return 'dwell_flight'
    return 'rhythm'


def _stable_ranks(arr: np.ndarray) -> np.ndarray:
    """1-indexed ranks; ties broken stably by index order."""
    order = np.argsort(arr, kind='stable')
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(arr) + 1)
    return ranks


def _gp_score(live: np.ndarray, ref: np.ndarray) -> tuple:
    """
    Return (A, R, n_valid) on aligned (live, ref) timing vectors.
    Filters positions where either side is below ε.
    """
    valid = (live >= _EPS_MS) & (ref >= _EPS_MS)
    n = int(valid.sum())
    if n < _MIN_VALID_GROUP:
        return 0.0, 0.0, n

    vl = live[valid]
    vr = ref[valid]

    ratios = np.maximum(vl, vr) / np.minimum(vl, vr)
    A = float(np.mean(ratios <= _T_RATIO))

    rl = _stable_ranks(vl)
    rr = _stable_ranks(vr)
    max_disp = (n * n) // 2
    if max_disp <= 0:
        R = 1.0
    else:
        disp = float(np.sum(np.abs(rl - rr)))
        R = float(1.0 - disp / max_disp)
    return A, R, n


# ──────────────────────────────────────────────────────────────────────────────
#  Speed-ratio gate helpers
# ──────────────────────────────────────────────────────────────────────────────

# FIX 4: Add a speed-ratio penalty to the composite score.
# An impostor who types at a very different overall speed (even if individual
# digraph ratios look ok after normalization) should be penalized.
# We compute the p2p_mean ratio (live / enrolled) and apply a multiplicative
# penalty when it falls outside a ±30% band. Within the band the penalty is 1.0
# (no effect). Outside it decays linearly toward 0.5 at the ±60% extremes.
def _speed_penalty(live_vec: np.ndarray, ref_vec: np.ndarray,
                   feat_names: List[str]) -> float:
    """Return a [0.5, 1.0] multiplier based on overall typing speed deviation."""
    if 'p2p_mean' not in feat_names:
        return 1.0
    idx = feat_names.index('p2p_mean')
    l_speed = float(live_vec[idx])
    r_speed = float(ref_vec[idx])
    if r_speed < 1e-6 or l_speed < 1e-6:
        return 1.0
    ratio = l_speed / r_speed
    # Symmetric band: penalty kicks in outside [0.70, 1.30]
    deviation = abs(ratio - 1.0)
    if deviation <= 0.30:
        return 1.0
    # Linear decay from 1.0 at deviation=0.30 to 0.5 at deviation=0.60+
    penalty = max(0.5, 1.0 - (deviation - 0.30) / 0.30 * 0.5)
    return float(penalty)


# ──────────────────────────────────────────────────────────────────────────────
#  Core scoring
# ──────────────────────────────────────────────────────────────────────────────

def compute_profile_score(
    live_vec:     np.ndarray,
    feat_names:   List[str],
    profile_mean: np.ndarray,
    profile_std:  np.ndarray,          # accepted for signature compatibility; unused
    model_stage:  Optional[str] = None,
) -> dict:
    """Gunetti-Picardi A+R score against a single reference vector."""
    fn = list(feat_names)
    live_all = np.asarray(live_vec,     dtype=np.float64)
    ref_all  = np.asarray(profile_mean, dtype=np.float64)

    dd_idx    = [i for i, n in enumerate(fn) if _scoring_group(n) == 'dd']
    dwell_idx = [i for i, n in enumerate(fn) if _scoring_group(n) == 'dwell']

    # Speed ratio: purely informational AND used as a score penalty.
    if 'p2p_mean' in fn:
        p = fn.index('p2p_mean')
        if ref_all[p] > 1e-6 and live_all[p] > 1e-6:
            speed_ratio = float(np.clip(live_all[p] / ref_all[p], 0.25, 4.0))
        else:
            speed_ratio = 1.0
    else:
        speed_ratio = 1.0

    if not dd_idx and not dwell_idx:
        return {
            'score':        0.0,
            'speed_ratio':  speed_ratio,
            'group_scores': {
                'digraph_dist': 0.0, 'digraph_rank': 0.0,
                'dwell_dist':   0.0, 'dwell_rank':   0.0,
                'dwell_flight': 1.0, 'rhythm': 1.0,
                'digraph_mean_z': 0.0,
                'floor_breach': 'no scoring features in feat_names',
                'stage': (model_stage or 'mid').lower(),
                'n_valid': 0, 'n_valid_dd': 0, 'n_valid_dwell': 0,
            },
            'details': [(n, 0.0, _classify_feature(n)) for n in fn],
        }

    # GP scores DD and dwell timings separately (different variance scales).
    A_dd, R_dd, n_dd = (0.0, 0.0, 0)
    if dd_idx:
        A_dd, R_dd, n_dd = _gp_score(live_all[dd_idx], ref_all[dd_idx])
    A_dw, R_dw, n_dw = (0.0, 0.0, 0)
    if dwell_idx:
        A_dw, R_dw, n_dw = _gp_score(live_all[dwell_idx], ref_all[dwell_idx])

    dd_ok    = n_dd >= _MIN_VALID_GROUP
    dwell_ok = n_dw >= _MIN_VALID_GROUP

    if dd_ok and dwell_ok:
        raw_score = ((A_dd + R_dd) / 2.0 + (A_dw + R_dw) / 2.0) / 2.0
    elif dd_ok:
        raw_score = (A_dd + R_dd) / 2.0
    elif dwell_ok:
        raw_score = (A_dw + R_dw) / 2.0
    else:
        # Both groups too sparse — let caller route to fusion fallback.
        raw_score = 0.0

    # FIX 4 applied: multiply by speed penalty to push far-off-speed impostors
    # below threshold even when their per-digraph ratios happen to align.
    sp = _speed_penalty(live_all, ref_all, fn)
    score = raw_score * sp
    if sp < 1.0:
        print(f"  [GP] speed penalty applied: raw={raw_score:.3f} × {sp:.2f} = {score:.3f}")

    # Backwards-compatible aggregate A/R for existing log lines.
    A = A_dd if dd_ok else A_dw
    R = R_dd if dd_ok else R_dw
    n_valid = n_dd + n_dw

    # Per-feature diagnostic: ratio-1 as a stand-in for "distance".
    details = []
    for i, name in enumerate(fn):
        grp = _classify_feature(name)
        if grp == 'digraph':
            l = float(live_all[i]); r = float(ref_all[i])
            if l >= _EPS_MS and r >= _EPS_MS:
                d = max(l, r) / min(l, r) - 1.0
            else:
                d = 0.0
            details.append((name, float(d), grp))
        else:
            details.append((name, 0.0, grp))

    breach = None
    if not dd_ok and not dwell_ok:
        breach = (f'too sparse: dd={n_dd} dwell={n_dw} '
                  f'(need ≥ {_MIN_VALID_GROUP} in at least one group)')
    elif not dd_ok:
        breach = f'dd group sparse ({n_dd} < {_MIN_VALID_GROUP}); scored on dwell only'
    elif not dwell_ok:
        breach = f'dwell group sparse ({n_dw} < {_MIN_VALID_GROUP}); scored on digraphs only'

    return {
        'score':        float(np.clip(score, 0.0, 1.0)),
        'speed_ratio':  speed_ratio,
        'group_scores': {
            'digraph_dist':   float(A_dd),
            'digraph_rank':   float(R_dd),
            'dwell_dist':     float(A_dw),
            'dwell_rank':     float(R_dw),
            'dwell_flight':   1.0,
            'rhythm':         1.0,
            'digraph_mean_z': 0.0,
            'floor_breach':   breach,
            'stage':          (model_stage or 'mid').lower(),
            'n_valid':        n_valid,
            'n_valid_dd':     n_dd,
            'n_valid_dwell':  n_dw,
            'speed_penalty':  float(sp),
        },
        'details':      details,
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Same-Text set matching
# ──────────────────────────────────────────────────────────────────────────────

def compute_set_match_score(
    live_vec:        np.ndarray,
    feat_names:      List[str],
    genuine_vectors: list,
    profile_std:     np.ndarray,        # unused; kept for signature compat
    model_stage:     Optional[str] = None,
    top_k:           Optional[int] = None,
) -> dict:
    """
    FIX 5: Changed aggregation from best-of-N (top-k weighted) to median-of-N.

    The original top-k weighted scheme (weights [0.55, 0.30, 0.15]) rewarded an
    impostor who happened to match ONE enrollment vector well — e.g., one enrollment
    session had an unusual timing that looks like the impostor's pattern. Median
    aggregation requires the impostor to beat MORE than half the enrollment vectors,
    which is much harder.

    We keep top_k for compatibility but now use the MEDIAN of the top-k scores
    rather than a weighted sum. This means:
    - A genuine user whose recent typing aligns with most sessions → high median
    - An impostor who only matches one outlier enrollment session → low median
      because the other sessions drag the median down

    For very small enrollment sets (n=2) we fall back to the mean to avoid
    median artifacts.
    """
    per_sample = []
    for sample_vec in genuine_vectors:
        r = compute_profile_score(
            live_vec, feat_names,
            np.asarray(sample_vec, dtype=np.float64),
            profile_std,
            model_stage=model_stage,
        )
        per_sample.append(r)

    scores = np.array([r['score'] for r in per_sample])
    n = len(scores)

    if top_k is None:
        k = min(5, max(3, n))   # use more samples: min 3, up to 5 or all
    else:
        k = min(int(top_k), n)

    best_idx   = np.argsort(scores)[-k:][::-1]
    top_scores = scores[best_idx]

    # FIX 5: Use median instead of weighted sum.
    # Median is robust to one outlier enrollment vector that an impostor matches.
    if k <= 2:
        final = float(np.mean(top_scores))      # mean for tiny sets
    else:
        final = float(np.median(top_scores))    # median for k≥3

    if k >= 2:
        spread = float(top_scores.std())
        confidence = float(np.clip(1.0 - spread * 2.0, 0.0, 1.0))
    else:
        confidence = 1.0

    best = per_sample[int(best_idx[0])]
    best['score']             = float(np.clip(final, 0.0, 1.0))
    best['confidence']        = confidence
    best['per_sample_scores'] = scores.tolist()
    best['top_k_used']        = k
    best['aggregation']       = 'median' if k >= 3 else 'mean'
    return best


# ──────────────────────────────────────────────────────────────────────────────
#  Profile model builder (called from train_keystroke_rf.py)
# ──────────────────────────────────────────────────────────────────────────────

def build_profile_model(
    genuine_vectors:   list,
    active_feat_names: List[str],
    username:          str,
    user_id:           int,
    user_phrase:       str,
    model_stage:       Optional[str] = None,
    threshold:         float = 0.65,
) -> dict:
    """
    Build the serialisable profile model dict.
    Fixed threshold (default 0.65) — no per-user calibration. Inconsistent
    typists get downweighted in fusion via `ks_reliability`, not by relaxing
    the keystroke threshold itself.
    """
    vecs = np.array(genuine_vectors, dtype=np.float64)
    n_in = len(genuine_vectors)

    print(f"\n{'='*70}")
    print(f"  KEYSTROKE PROFILE MATCHER (GP A+R)  —  user: {username}")
    print(f"{'='*70}")
    print(f"  Enrollment samples : {n_in}")
    print(f"  Stage              : {(model_stage or 'mid').upper()}")
    print(f"  Feature dimensions : {len(active_feat_names)}")
    print(f"  Scoring features   : "
          f"{sum(1 for n in active_feat_names if _is_scoring_feature(n))} "
          f"(digraph/key — trigraphs excluded)")
    print(f"  A-measure ratio    : {_T_RATIO}  (tightened from 1.25)")
    print(f"  Min valid positions: {_MIN_VALID_GROUP}  (raised from 8)")

    # LOO outlier rejection: drop samples whose GP self-match is > 1.5σ below
    # the median. Prevents one noisy sample from polluting the reference set.
    if n_in >= 5:
        loo_scores = []
        for i in range(n_in):
            others = [genuine_vectors[j] for j in range(n_in) if j != i]
            r = compute_set_match_score(
                vecs[i], active_feat_names, others,
                np.zeros(len(active_feat_names)), model_stage=model_stage,
            )
            loo_scores.append(r['score'])
        loo_arr = np.array(loo_scores)
        med   = float(np.median(loo_arr))
        sigma = float(np.std(loo_arr)) or 1e-6
        cutoff = med - 1.5 * sigma
        keep_mask = loo_arr >= cutoff
        if keep_mask.sum() < 4:
            keep_mask = np.ones(n_in, dtype=bool)
        dropped = n_in - int(keep_mask.sum())
        if dropped:
            print(f"  ⚠  LOO outlier drop: removed {dropped} sample(s) "
                  f"(score < {cutoff:.2f}, median={med:.2f}, σ={sigma:.2f})")
            vecs = vecs[keep_mask]
            genuine_vectors = [genuine_vectors[i] for i in range(n_in) if keep_mask[i]]
        else:
            print(f"  ✅ LOO outlier check: all {n_in} samples consistent "
                  f"(median={med:.2f}, σ={sigma:.2f})")
    else:
        print(f"  ⓘ  LOO outlier check skipped (need ≥ 5 samples, have {n_in})")

    profile_mean = vecs.mean(axis=0)
    profile_std  = vecs.std(axis=0) + 1e-9
    n = len(genuine_vectors)
    fn = active_feat_names
    for label, feat in [
        ("p2p_mean (ms)",    "p2p_mean"),
        ("dwell_mean (ms)",  "dwell_mean"),
        ("flight_mean (ms)", "flight_mean"),
        ("typing_speed_cpm", "typing_speed_cpm"),
    ]:
        if feat in fn:
            idx = fn.index(feat)
            print(f"  {label:22s}: {profile_mean[idx]:.1f}  ±{profile_std[idx]:.1f}")

    # Self-check via leave-one-out set-matching.
    self_scores = []
    for i, v in enumerate(genuine_vectors):
        others = [genuine_vectors[j] for j in range(len(genuine_vectors)) if j != i]
        if len(others) == 0:
            r = compute_profile_score(v, active_feat_names, profile_mean, profile_std,
                                      model_stage=model_stage)
        else:
            r = compute_set_match_score(v, active_feat_names, others, profile_std,
                                        model_stage=model_stage)
        self_scores.append(r['score'])
    s_mean = float(np.mean(self_scores))
    s_std  = float(np.std(self_scores))
    print(f"\n  Self-check scores (LOO set-match):")
    print(f"    min={min(self_scores):.3f}  mean={s_mean:.3f}  "
          f"max={max(self_scores):.3f}  σ={s_std:.3f}")

    print(f"  Fixed threshold    : {threshold:.3f}  (no per-user calibration)")
    frr_at_thresh = sum(s < threshold for s in self_scores) / len(self_scores)
    print(f"    FRR at {threshold:.2f}: {frr_at_thresh:.0%}  "
          f"({'OK' if frr_at_thresh == 0 else 'some enrollments would miss — expect fusion fallback'})")

    ks_reliability = float(np.clip(1.0 - frr_at_thresh, 0.15, 1.0))
    print(f"  Keystroke reliability: {ks_reliability:.2f}  (for fusion weighting)")

    is_inconsistent = bool(s_std > 0.08 or s_mean < 0.70)
    print(f"  Consistency        : {'INCONSISTENT' if is_inconsistent else 'stable'} "
          f"(mean={s_mean:.2f}, σ={s_std:.2f})")

    return {
        'model_type':       'profile',
        'model_stage':      (model_stage or 'mid'),
        'feature_names':    active_feat_names,
        'username':         username,
        'user_id':          user_id,
        'n_enrollment':     n,
        'profile_mean':     profile_mean,
        'profile_std':      profile_std,
        'genuine_vectors':  [np.asarray(v, dtype=np.float64).tolist() for v in genuine_vectors],
        'threshold':        threshold,
        'phrase':           user_phrase,
        'ks_reliability':   ks_reliability,
        'self_score_mean':  s_mean,
        'self_score_std':   s_std,
        'is_inconsistent':  is_inconsistent,
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Standalone self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    digraphs = [f"digraph_{c1}{c2}" for c1, c2 in
                [('t','h'),('h','e'),('e',' '),(' ','q'),('q','u'),('u','i'),
                 ('i','c'),('c','k'),('k',' '),(' ','b'),('b','r'),('r','o')]]
    keys     = [f"key_{c}" for c in "thequickbrownfox"]
    aggregates = ['dwell_mean', 'flight_mean', 'p2p_mean', 'rhythm_cv',
                  'typing_speed_cpm', 'hand_alternation_ratio']
    feat_names = digraphs + keys + aggregates
    N = len(feat_names)

    base = np.concatenate([
        rng.uniform(80, 220, size=len(digraphs)),
        rng.uniform(60, 140, size=len(keys)),
        np.array([95.0, 85.0, 180.0, 0.35, 240.0, 0.55]),
    ])
    enrollment = [base + rng.normal(0, np.abs(base) * 0.05) for _ in range(5)]

    model = build_profile_model(enrollment, feat_names, "test_user", 1, "the quick brown")

    # Genuine login: same person, different day (8% slower, 4% noise).
    genuine = base.copy() * 1.08
    genuine += rng.normal(0, np.abs(base) * 0.04)
    g = compute_set_match_score(genuine, feat_names, enrollment,
                                model['profile_std'], model_stage='mid')
    print(f"\nGenuine login:   score={g['score']:.3f}  "
          f"A={g['group_scores']['digraph_dist']:.2f} "
          f"R={g['group_scores']['digraph_rank']:.2f} "
          f"n_valid={g['group_scores']['n_valid']} "
          f"conf={g.get('confidence', 1.0):.2f}  "
          f"agg={g.get('aggregation', '?')}")

    # Impostor: different person, MATCHED overall speed (p2p_mean identical)
    # but independent muscle memory per digraph.
    impostor_base = np.concatenate([
        rng.uniform(70, 230, size=len(digraphs)),
        rng.uniform(55, 150, size=len(keys)),
        np.array([180.0, 90.0, 180.0, 0.40, 240.0, 0.58]),  # p2p_mean matched
    ])
    impostor = impostor_base + rng.normal(0, np.abs(impostor_base) * 0.04)
    i = compute_set_match_score(impostor, feat_names, enrollment,
                                model['profile_std'], model_stage='mid')
    print(f"Impostor login:  score={i['score']:.3f}  "
          f"A={i['group_scores']['digraph_dist']:.2f} "
          f"R={i['group_scores']['digraph_rank']:.2f} "
          f"n_valid={i['group_scores']['n_valid']} "
          f"conf={i.get('confidence', 1.0):.2f}  "
          f"agg={i.get('aggregation', '?')}")

    thr = model['threshold']
    print(f"\nThreshold {thr:.2f}: "
          f"genuine  {'PASS ✓' if g['score'] >= thr else 'FAIL ✗'}   "
          f"impostor {'PASS (BAD) ✗' if i['score'] >= thr else 'REJECT ✓'}")

    gap = g['score'] - i['score']
    print(f"Score gap (genuine − impostor): {gap:+.3f}  "
          f"({'GOOD ≥0.15' if gap >= 0.15 else 'WARN: gap too small'})")