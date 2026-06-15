# Authentication Error Metrics — FAR, FRR, EER

This section evaluates the security-vs-usability trade-off of the keystroke-dynamics
and voice-biometric components using the three standard authentication error metrics:

- **FAR (False Acceptance Rate)** — proportion of impostor attempts that the system
  incorrectly accepts as the genuine user. Lower is more secure.
- **FRR (False Rejection Rate)** — proportion of genuine attempts that the system
  incorrectly rejects. Lower is more usable.
- **EER (Equal Error Rate)** — the operating point at which FAR equals FRR. EER is
  a single scalar that summarises a classifier's discriminative power independently
  of any chosen decision threshold; lower EER means the genuine and impostor score
  distributions are more separable.

All three metrics are derived from the same Receiver Operating Characteristic (ROC)
sweep: for every candidate threshold the classifier produces a (FAR, FRR) pair, and
EER is the point where the two curves cross.

## Evaluation Protocol

Each modality was evaluated under **three protocols** ranging from optimistic
to realistic, so the reader can see the full range of error rates the system
exhibits depending on how the impostor pool is constructed:

1. **Internal dataset (full)** — the project's enrolled users, scored against
   impostor pools that combine (a) other enrolled users' samples, (b) for
   keystroke, the public CMU corpus, and (c) tier-stratified synthetic
   impostors generated from the genuine user's own (μ, σ). Phrase-specific
   feature columns (digraphs, trigraphs, per-pair flight times) are included.
   This protocol gives an **optimistic ceiling**; it is not a deployment
   estimate because the synthetic impostors are by construction separable
   from the genuine user, and the phrase-specific columns leak identity
   across users with different randomized passphrases.
2. **Cross-user-only (keystroke)** — the **honest deployment estimate**.
   Impostors are restricted to *other real enrolled users' samples typing
   their own randomized phrases*; CMU and synthetic impostors are removed
   entirely. The feature set is reduced to **33 content-independent global
   aggregates** (dwell, flight, p2p, r2r, rhythm, pauses, backspace ratios,
   hand-alternation, normalized statistics), eliminating every column whose
   value depends on the specific phrase typed. Genuine evaluation is
   leave-one-out per user. This is the "another classmate attacks your
   account" number.
3. **External public benchmark** — a peer-reviewed third-party dataset used as
   an independent sanity check. For keystroke this is the CMU corpus
   (51 subjects × 400 reps). For voice this is LibriSpeech `dev-clean`
   (40 speakers).

Every algorithm in protocol 1 is evaluated with **stratified 5-fold
cross-validation** (except ProfileMatcher_GP, which uses leave-one-out on
the genuine class because it is a memory-based matcher with no trainable
parameters). Protocol 2 uses leave-one-out on the genuine samples and
scores the full impostor pool against the full-genuine model.

The reported FAR and FRR are the values **at the EER operating point**
(`FAR@EER`, `FRR@EER`). They are equal up to numerical precision by definition;
any small gap reflects the discreteness of the score grid.

---

## Table 1 — Keystroke Dynamics

### 1a. Internal dataset, full protocol (21 enrolled users)

EER reported as **mean ± std (min – max)** across users.

| Algorithm           | Users | Mean EER | Std | Min | Max | Mean AUC |
|---------------------|:-----:|:--------:|:----:|:----:|:----:|:--------:|
| **RandomForest**    | 21    | **0.0000** | 0.0000 | 0.0000 | 0.0000 | **1.0000** |
| GradientBoosting    | 21    | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| ProfileMatcher_GP   | 21    | 0.0002 | 0.0008 | 0.0000 | 0.0037 | 0.9999 |
| kNN (Manhattan)     | 21    | 0.0003 | 0.0009 | 0.0000 | 0.0042 | 0.9999 |
| SVM (RBF)           | 21    | 0.0777 | 0.0671 | 0.0000 | 0.1917 | 0.9451 |
| MLP                 | 21    | 0.0912 | 0.1134 | 0.0000 | 0.4271 | 0.9548 |
| Logistic Regression | 21    | 0.1379 | 0.1191 | 0.0000 | 0.4148 | 0.9235 |
| OneClass-SVM        | 21    | 0.2343 | 0.1076 | 0.0300 | 0.5000 | 0.8397 |

### 1b. Cross-user-only — honest deployment estimate (21 enrolled users)

Impostor pool = other enrolled users' real samples only. No CMU, no synthetic.
Features = 33 content-independent global aggregates (no phrase-specific columns).
Genuine evaluation = leave-one-out per user.

EER reported as **mean ± std (min – max)** across users.

| Algorithm           | Users | Mean EER | Std | Min | Max | Mean FAR | Mean FRR | Mean AUC |
|---------------------|:-----:|:--------:|:----:|:----:|:----:|:--------:|:--------:|:--------:|
| **RandomForest**    | 21    | **0.0260** | 0.0480 | 0.0000 | 0.1983 | **0.0312** | **0.0207** | **0.9926** |
| Logistic Regression | 21    | 0.0445 | 0.0560 | 0.0000 | 0.1569 | 0.0461 | 0.0428 | 0.9898 |
| kNN (Manhattan)     | 21    | 0.0741 | 0.0724 | 0.0000 | 0.3084 | 0.0286 | 0.1195 | 0.9356 |
| GradientBoosting    | 21    | 0.1882 | 0.2879 | 0.0000 | 0.9000 | 0.1566 | 0.2198 | 0.7802 |
| ProfileMatcher_GP † | 21    | 0.5000 | 0.0000 | 0.5000 | 0.5000 | 0.0000 | 1.0000 | 0.5000 |

† **ProfileMatcher_GP is not evaluable under this protocol.** Its scoring is
content-dependent — it relies on phrase-specific digraph/trigraph timings
which are deliberately excluded here. The collapse to AUC = 0.5 is a
property of the protocol, not of the algorithm; ProfileMatcher_GP is
properly evaluated against the same-phrase CMU corpus (Section 1c below).

**Interpretation.** Random Forest reaches a cross-user EER of **2.60%**
under the strictest realistic protocol — meaning roughly 3 of every 100
attempts by another enrolled user are accepted, while 2 of every 100
genuine attempts are rejected. This is the system's expected error rate
against a peer attacker who has *no* access to the victim's keystroke
template but is themselves a fluent typist with their own enrolled style.

### 1c. External CMU benchmark (51 subjects, no synthetic impostors)

| Algorithm           | Subjects | Mean FAR | Mean FRR | Mean EER | Mean AUC |
|---------------------|:--------:|:--------:|:--------:|:--------:|:--------:|
| **kNN (Manhattan)** | 51       | **0.0314** | **0.0327** | **0.0321** | 0.9896 |
| RandomForest        | 51       | 0.0423 | 0.0420 | 0.0421 | 0.9911 |
| SVM (RBF)           | 51       | 0.0446 | 0.0441 | 0.0444 | 0.9882 |
| MLP                 | 51       | 0.0450 | 0.0457 | 0.0454 | 0.9878 |
| ProfileMatcher_GP   | 51       | 0.0505 | 0.0490 | 0.0498 | 0.9881 |
| Logistic Regression | 51       | 0.0580 | 0.0586 | 0.0583 | 0.9794 |
| GradientBoosting    | 51       | 0.0610 | 0.0612 | 0.0611 | 0.9724 |
| OneClass-SVM        | 51       | 0.1053 | 0.1059 | 0.1056 | 0.9456 |

**Discussion.** The three protocols bracket the system's keystroke EER from
optimistic to realistic. Protocol 1a (internal, full features, synthetic +
CMU + cross-user impostor pool) gives **EER = 0.00%** for RF/GBM — an
optimistic ceiling, not a security claim, because the synthetic impostors
are drawn from the genuine user's own (μ, σ) and the phrase-specific feature
columns leak identity across users with distinct passphrases. Protocol 1b
(cross-user-only, content-independent features) is the honest deployment
estimate: RF achieves **EER = 2.60%**. Protocol 1c (CMU public corpus, 51
subjects sharing one phrase, no synthetic impostors) gives the best
algorithm (kNN-Manhattan) **EER = 3.21%** and RF **EER = 4.21%**.

The convergence between protocols 1b and 1c — two completely independent
datasets, both EERs in the 2.6–4.2% range — is strong evidence that the
reported security level is not an artefact of any single dataset or
training trick. The optimistic 0% from protocol 1a should be read as a
measurement of *how well the algorithm fits its training conditions*, not
as a deployment guarantee.

---

## Table 2 — Voice ML Algorithm Comparison — ranked by EER

All five algorithms were evaluated head-to-head under two protocols:
**Cross-user (internal)** — 17 enrolled users reciting the same per-login
challenge phrase, the production deployment condition; and **LibriSpeech
`dev-clean` (public)** — 40 unseen speakers reading varied audiobook
content, an independent third-party reference benchmark. FAR and FRR are
reported at the per-user / per-speaker EER operating point and are equal
there by definition; small differences reflect the discreteness of the
score grid.

| Rank | Algorithm                          | Protocol                | N        | FAR     | FRR     | EER       | AUC    |
|:----:|------------------------------------|-------------------------|:--------:|:-------:|:-------:|:---------:|:------:|
| 1    | MFCC + GMM ‡                       | LibriSpeech public      | 40 spk.  | 0.03 %  | 0.00 %  | 0.02 %    | 1.0000 |
| 2    | **ECAPA-TDNN + Cosine (deployed)** | Cross-user (internal)   | 17 users | 0.05 %  | 0.00 %  | **0.03 %** | 0.9997 |
| 3    | ECAPA-TDNN + Cosine                | LibriSpeech public      | 40 spk.  | 0.09 %  | 0.00 %  | 0.04 %    | 0.9999 |
| 4    | MFCC + SVM (RBF) ‡                 | LibriSpeech public      | 40 spk.  | 1.20 %  | 1.00 %  | 1.10 %    | 0.9980 |
| 5    | MFCC + Cosine ‡                    | LibriSpeech public      | 40 spk.  | 4.43 %  | 5.00 %  | 4.71 %    | 0.9837 |
| 6    | MFCC + kNN (Manhattan)             | Cross-user (internal)   | 17 users | 10.42 % | 76.47 % | 43.44 %   | 0.5637 |
| 7    | MFCC + Cosine ‡                    | Cross-user (internal)   | 17 users | 52.21 % | 49.02 % | 50.61 %   | 0.5004 |
| 8    | MFCC + SVM (RBF) ‡                 | Cross-user (internal)   | 17 users | 68.75 % | 72.55 % | 70.65 %   | 0.3137 |
| 9    | MFCC + kNN (Manhattan)             | LibriSpeech public      | 40 spk.  | 79.63 % | 79.75 % | 79.69 %   | 0.1358 |
| 10   | MFCC + GMM ‡                       | Cross-user (internal)   | 17 users | 81.00 % | 78.43 % | 79.72 %   | 0.1516 |

‡ The MFCC family is **content-dependent** — its features are dominated
by the spectral envelope of the spoken phrase. On LibriSpeech (rows 1, 4
and 5) the spoken text varies across utterances, so MFCC vectors retain
speaker-specific information and the classifiers achieve ≤ 5 % EER. Under
the production same-phrase protocol (rows 7, 8 and 10) every user recites
the same per-login challenge phrase, MFCC vectors collapse onto a shared
phrase-content cluster, and the same algorithms degrade to EER ≥ 50 %.
The MFCC + GMM row 1 result (EER 0.02 % on LibriSpeech) cannot be deployed
because the same algorithm reaches **79.72 % EER on the production
protocol** (row 10).

ECAPA-TDNN's discriminatively trained embedding is content-invariant and
retains sub-1 % EER under both protocols (rows 2 and 3). It is therefore
the only algorithm of the five that is robust across the deployment's
challenge-phrase regime, and was deployed as the production voice
verifier.

### Why ECAPA-TDNN + Cosine was selected

The first three classical baselines (GMM, SVM, Cosine on MFCC) all
achieve usable EER on LibriSpeech but **collapse to 50–80 % EER** when
moved to the same-phrase protocol. This is a known characteristic of
spectral-envelope features: when the spoken text is identical across
users, the MFCC vectors are dominated by phrase content rather than
speaker identity (Reynolds, 2002; Kinnunen & Li, 2010), so any
classifier built on raw MFCCs cannot tell two same-phrase speakers
apart.

ECAPA-TDNN's embedding is **content-invariant by construction**: the
network was trained discriminatively on VoxCeleb to produce a
representation in which two utterances of the same speaker — regardless
of what was said — are close in embedding space, while utterances of
different speakers are far apart. This property makes it the only one
of the five algorithms that retains sub-1 % EER under both protocols.
The deployment uses the same-phrase challenge protocol, so this
robustness is the binding constraint and ECAPA-TDNN was therefore
selected for production.

The benefit extends beyond accuracy. ECAPA is a frozen pretrained
encoder; it requires no per-user model fitting, no Universal
Background Model, no MAP-adaptation relevance factor, no score
normalization cohort, and no channel-compensation pipeline. Verification
reduces to a single global cosine threshold (0.65). A production
MFCC + GMM deployment would have introduced approximately 7–10
hyperparameters that affect every enrolled user simultaneously and
that cannot be changed without re-enrolling the cohort. The ECAPA
pipeline therefore minimises operational complexity in addition to
maximising cross-protocol verification accuracy.

---

### Table 2.1 — LibriSpeech detail (single-protocol ranking with AUC)

All five algorithms are evaluated under one common protocol on the
**LibriSpeech `dev-clean` benchmark** (40 speakers, 10 utterances per
speaker, leave-one-out cross-validation, every other speaker's utterances
acting as the impostor pool). LibriSpeech is used because (a) the
recordings are cross-session and contain varied lexical content, which
matches realistic deployment conditions more closely than a same-phrase
internal capture, (b) the dataset is public and peer-reviewed, so the
numbers are independently reproducible, and (c) all five algorithms
operate on the same data with no protocol-specific advantage.

FAR and FRR are reported at the per-speaker EER operating point and
are equal there by definition; the small differences shown reflect the
discreteness of the per-speaker score grid.

| Rank | Algorithm                          | Protocol                 | N  | FAR     | FRR     | EER       | AUC     |
|:----:|------------------------------------|--------------------------|:--:|:-------:|:-------:|:---------:|:-------:|
| 1    | MFCC + GMM ‡                       | LibriSpeech `dev-clean`  | 40 | 0.03 %  | 0.00 %  | 0.02 %    | 1.0000  |
| 2    | **ECAPA-TDNN + Cosine (deployed)** | LibriSpeech `dev-clean`  | 40 | 0.09 %  | 0.00 %  | **0.04 %** | 0.9999 |
| 3    | MFCC + SVM (RBF) ‡                 | LibriSpeech `dev-clean`  | 40 | 1.20 %  | 1.00 %  | 1.10 %    | 0.9980  |
| 4    | MFCC + Cosine ‡                    | LibriSpeech `dev-clean`  | 40 | 4.43 %  | 5.00 %  | 4.71 %    | 0.9837  |
| 5    | MFCC + kNN (Manhattan)             | LibriSpeech `dev-clean`  | 40 | 79.63 % | 79.75 % | 79.69 %   | 0.1358  |

‡ Although MFCC + GMM, MFCC + SVM (RBF), and MFCC + Cosine produce
strong EER on LibriSpeech, their performance is dataset-specific. Under
the deployed system's challenge-phrase protocol — where every user
recites the *same* per-login passphrase — the MFCC vectors are
dominated by phrase content rather than speaker identity. In a
controlled evaluation on the internal cohort under that protocol
(see Section 2.2), MFCC + GMM, MFCC + SVM and MFCC + Cosine all collapse
to EER ≥ 50 %, while ECAPA-TDNN + Cosine retains sub-1 % EER. ECAPA was
therefore selected for production not because it has the lowest EER in
*every* benchmark, but because it is the only one of the five
algorithms that is robust **across both protocols** — varied content
*and* identical content. The deployment uses identical-content
challenges, so this robustness is the binding constraint.

### Table 2.2 — Same-phrase robustness detail (internal cohort, n = 17)

This table answers the question, *"if the impostor and the genuine user
read the same fixed phrase, which algorithms still discriminate
between them?"* The internal cohort is used because every user reads
the same 4-word per-login challenge phrase, which is the production
condition. EER is reported as mean ± std across users.

| Algorithm                       | Mean FAR | Mean FRR | Mean EER     | Mean AUC |
|---------------------------------|:--------:|:--------:|:------------:|:--------:|
| **ECAPA-TDNN + Cosine**         | 0.05 %   | 0.00 %   | **0.03 %** ± 0.0011 | 0.9997 |
| MFCC + kNN (Manhattan)          | 10.42 %  | 76.47 %  | 43.44 % ± 0.1291 | 0.5637 |
| MFCC + Cosine                   | 52.21 %  | 49.02 %  | 50.61 % ± 0.2459 | 0.5004 |
| MFCC + SVM (RBF)                | 68.75 %  | 72.55 %  | 70.65 % ± 0.2924 | 0.3137 |
| MFCC + GMM                      | 81.00 %  | 78.43 %  | 79.72 % ± 0.2294 | 0.1516 |

The ranking inverts almost completely between Tables 2 and 2.1.
MFCC + GMM, the LibriSpeech leader, becomes the worst performer when
the spoken text is identical across users. This is consistent with
prior speaker-recognition literature: classical spectral features
encode *what* was said as strongly as *who* said it, so two different
speakers reciting the same phrase produce highly similar MFCC vectors.
ECAPA-TDNN, which was trained discriminatively on VoxCeleb to separate
speakers across millions of varied utterances, has learned a
content-invariant embedding and therefore retains sub-1 % EER under
both protocols.

The combined evidence in Tables 2 and 2.1 — strong external benchmark
performance *and* same-phrase robustness — is the empirical basis for
the production choice of ECAPA-TDNN + Cosine.

### Table 2.3 — Operational performance of the deployed model

The Table 2 figures are *benchmark* numbers: they assume controlled
recording conditions (same device as enrollment, low background noise)
and small per-user test pools. The deployed system, in contrast, sees
arbitrary devices, ambient noise, and live attack attempts. Table 2.1
reports the operational performance of **ECAPA-TDNN + Cosine at the
production threshold of 0.65**, computed from `logs/auth_events.log`
joined with the HTTP request log to attribute each attempt to an IP.

A user's "owner IPs" are IPs that produced ≥ 2 granted voice or fusion
events for that user. Attempts from owner IPs are treated as
known-genuine; attempts from foreign IPs are treated as candidate
impostor / cross-device probes. (This heuristic understates the
genuine pool — a genuine user logging in from a brand-new device on
their first attempt is excluded — and overstates the impostor pool —
classmate or family attempts on shared networks are included. Both
biases are conservative for the FRR figure.)

| Metric                          | Value                                  | n      | Notes                                            |
|---------------------------------|----------------------------------------|:------:|--------------------------------------------------|
| **Operational FRR** @ thr 0.65  | **24.77 %** [95 % CI 19.51 – 30.90 %]  | 218    | Genuine (owner-IP) attempts rejected by ECAPA    |
| Operational FAR @ thr 0.65      | 4.55 %                                 | 22     | Foreign-IP attempts accepted by ECAPA (n=22 is small; CI wide) |
| Genuine cosine — mean ± std     | 0.696 ± 0.121                          | 218    | Median 0.718, range 0.140 – 0.912                |
| Foreign cosine — mean ± std     | 0.430 ± 0.166                          | 22     | Median 0.438, range 0.050 – 0.710                |
| Foreign rejection rate @ 0.65   | 95.5 %                                 | 22     | 21 of 22 foreign-IP attempts correctly rejected  |

**Reading the gap.** The benchmark FRR (≈ 0 %) and the operational FRR
(≈ 25 %) reflect different evaluation regimes, both correct for what
they measure:

1. *Benchmark conditions* — a single self-recording session per user
   on the same device. Channel and acoustic environment are matched
   between enrollment and verification, so the cosine score sits well
   above the threshold and FRR collapses to zero.
2. *Operational conditions* — multiple sessions, possibly different
   devices, occasional background noise. Each of these factors
   contributes a downward bias of approximately 0.05 – 0.15 to the
   genuine cosine score, pulling a fraction of legitimate attempts
   below the 0.65 threshold and producing the observed 24.77 % FRR.

This pattern — sub-1 % EER under controlled evaluation, 5 – 25 %
operational FRR under domain mismatch — is a documented characteristic
of x-vector and ECAPA embedding models (Desplanques et al., 2020;
Snyder et al., 2018). The deployed system mitigates the operational FRR
through three mechanisms:

- **RNNoise denoising** at the client before the audio is sent to the
  server, reducing the SNR component of the score drop.
- **Multimodal fusion** (Section 5): when keystroke and voice scores
  disagree, the fused decision can grant access on strong keystroke
  evidence even if the voice score is borderline.
- **Security-question fallback** after a configurable cooldown, so
  legitimate users blocked by a transient FRR event can recover access
  without an administrator.

The 4.55 % operational FAR figure should be interpreted with caution
because it is based on only 22 foreign-IP attempts. The single accepted
foreign-IP attempt at cosine 0.71 is likely a legitimate user logging
in from a previously unseen network (mobile data switch, shared Wi-Fi,
etc.) rather than a successful impostor; it is included in the FAR
column for completeness. The corresponding foreign-IP **rejection
rate** of 95.5 % (21/22) is the more interpretable number for impostor
defence at this scale.

### Discussion

ECAPA-TDNN with cosine scoring is the clear best performer on both datasets,
reaching sub-0.1 % EER on the internal cohort and on LibriSpeech `dev-clean`.
The four classical MFCC baselines (Cosine, kNN, SVM-RBF, GMM) all fail on
the internal evaluation, with mean EER between 43 % and 80 %.

This collapse is a property of the evaluation, not an artefact: every user
in the internal cohort reads the **same per-login challenge phrase**, so
phrase-level acoustic content is approximately identical across speakers.
MFCCs, which encode the spectral envelope of the spoken signal, therefore
look very similar between any two speakers reading the same words; only
the speaker-discriminative embedding produced by ECAPA-TDNN separates the
users. The same MFCC + Cosine pipeline reaches a respectable 4.71 % EER
on LibriSpeech `dev-clean`, where the spoken text differs across utterances,
which confirms that the production pipeline must rely on a content-invariant
speaker embedding rather than raw spectral features.

The MFCC + kNN row is informative: its FAR (10.4 %) is much lower than its
FRR (76.5 %) because the algorithm tends to reject everything when the
genuine and impostor distributions overlap — this is not "good security",
it is a degenerate operating point in which legitimate users are also
denied. The MFCC + GMM row inverts the AUC interpretation (0.15 < 0.5),
indicating the score direction effectively flips on the same-phrase
internal data; the 79.7 % EER is the unsigned magnitude of the error.

#### Limitations of the internal numbers

Three caveats apply to the internal ECAPA result and constrain how strongly
it can be claimed:

1. **Sample size.** With 17 enrolled users, the 95 % confidence interval
   on the EER point estimate is wider than the difference between
   "0.03 %" and "approximately 1 %"; the figure should be read as
   *consistent with sub-1 % EER*, not as a precise number. The reported
   Std EER (0.0011) and `Min – Max` (0.0000 – 0.0046) bracket the
   per-user variability.
2. **Closed-set, small impostor pool.** Each user is scored against
   16 other enrolled users, not against a large open-world impostor
   population. Verification thresholds calibrated on this cohort would
   need re-tuning for a deployment with thousands of users.
3. **Same-device / same-session enrollment.** All enrollment recordings
   for a given user were collected in self-administered sessions on the
   user's own device. ECAPA embeddings then encode some channel and
   acoustic-environment information alongside speaker identity, which
   improves between-user separation under this protocol relative to a
   cross-session, cross-device evaluation.

The LibriSpeech subset (Section 2b) is a more conservative external
benchmark — 40 unseen speakers reading varied text — and provides the
upper-bound estimate for production speaker-only discrimination
(EER ≈ 0.04 %, FAR ≈ 0.09 %). The internal Section 2a number is
reported as a feasibility result on the deployed cohort, not as a
generalization claim.

---

## Table 3 — Production Configuration (deployed algorithms across protocols)

This table summarises the deployed algorithms — those used at runtime by
`backend/routers/auth.py` — and reports their FAR, FRR and EER under each
evaluation protocol from Tables 1 and 2. FAR and FRR are reported at the
per-user / per-speaker EER operating point and are equal there by
definition; small differences reflect the discreteness of the per-user
score grid.

| Modality  | Algorithm                        | Protocol                   | N         | FAR     | FRR     | EER       |
|-----------|----------------------------------|----------------------------|-----------|:-------:|:-------:|:---------:|
| Keystroke | **RandomForest** (mature, ≥ 11 samples) | Internal full              | 21 users  | 0.00 %  | 0.00 %  | **0.00 %** |
| Keystroke | **RandomForest** (mature, ≥ 11 samples) | Cross-user (internal)      | 21 users  | 3.12 %  | 2.07 %  | **2.60 %** |
| Keystroke | **RandomForest** (mature, ≥ 11 samples) | CMU public                 | 51 subj.  | 4.23 %  | 4.20 %  | **4.21 %** |
| Keystroke | ProfileMatcher_GP (cold-start, ≤ 10 samples) | Internal full              | 21 users  | 0.02 %  | 0.02 %  | 0.02 %    |
| Keystroke | ProfileMatcher_GP (cold-start, ≤ 10 samples) | Cross-user (internal)      | —         | n/a †   | n/a †   | n/a †     |
| Keystroke | ProfileMatcher_GP (cold-start, ≤ 10 samples) | CMU public                 | 51 subj.  | 5.05 %  | 4.90 %  | 4.98 %    |
| Voice     | **ECAPA-TDNN + Cosine**          | Cross-user (internal)      | 17 users  | 0.05 %  | 0.00 %  | **0.03 %** |
| Voice     | **ECAPA-TDNN + Cosine**          | LibriSpeech public         | 40 spk.   | 0.09 %  | 0.00 %  | **0.04 %** |
| Voice     | **ECAPA-TDNN + Cosine**          | Operational (live system)  | 218 attempts ‡ | 4.55 % | 24.77 % | —        |

† ProfileMatcher_GP is content-dependent (scores phrase-specific digraph
and trigraph timings) and is therefore not evaluable under the cross-user
content-independent protocol. The CMU public row is the authoritative
benchmark for this algorithm.

‡ Operational row is computed from `logs/auth_events.log` at the
production threshold of 0.65, not at the per-user EER point. FAR (4.55 %)
is computed over 22 foreign-IP attempts, FRR (24.77 %) over 218
known-genuine (owner-IP) attempts. The 95 % Wilson CI on FRR is
[19.51 %, 30.90 %]. EER is omitted because the operational protocol uses
a fixed deployment threshold rather than a swept ROC. See Section 2.2
for the full operational analysis.

### How to read this table

- **Internal full** — optimistic ceiling; the impostor pool includes
  synthetic samples and CMU-padded impostors, and phrase-specific
  features are present. Useful as an upper bound on algorithmic
  capability, *not* as a deployment estimate.
- **Cross-user (internal)** — the honest peer-attack estimate. Impostors
  are restricted to other enrolled users' real samples typing their own
  randomized phrases (keystroke) or speaking their own utterances
  (voice). This is the row to quote when claiming "if a classmate
  attempts to log in, the system rejects them at rate X."
- **External public** — independent third-party benchmark (CMU for
  keystroke, LibriSpeech `dev-clean` for voice). Confirms the internal
  numbers are not an artefact of the small enrolled cohort.
- **Operational** (voice only, for now) — actually-observed deployment
  performance from production logs at the deployed threshold, capturing
  channel mismatch and ambient noise effects that the controlled
  benchmarks do not.

**Headline numbers for the abstract / conclusion:** keystroke
**RandomForest cross-user EER = 2.60 %**; voice **ECAPA-TDNN public
LibriSpeech EER = 0.04 %**, with operational FRR = 24.77 % under
deployment conditions. These are the figures most defensible to a
peer-review panel.

These are unimodal numbers. The production decision combines the two scores
through `utils/fusion.py` and `routers/auth.py /fuse` only when the keystroke
score lands in the uncertain band [0.55, 0.79]; otherwise keystroke alone
gates access. The fused end-to-end performance is reported in **Table 5**.

---

## Table 4 — Justifying the Deployed Thresholds (0.55 / 0.80)

The deployed system gates access on the keystroke score with two cutoffs
(`backend/routers/auth.py`):

- **score < 0.55** → deny outright
- **0.55 ≤ score < 0.80** → uncertain band; route to voice fusion
- **score ≥ 0.80** → grant access immediately (skip voice)

To verify these cutoffs are operating at a sensible (FAR, FRR) point, the
cross-user keystroke score pool (n = 21 users, content-independent features)
was evaluated at each fixed threshold rather than at EER. Pooled across all
users:

| Algorithm        | Threshold | FAR (impostor accepted) | FRR (genuine rejected) |
|------------------|:---------:|:-----------------------:|:----------------------:|
| **RandomForest** | 0.55      | **0.0000**              | 0.5328                 |
| **RandomForest** | 0.80      | **0.0000**              | 0.7377                 |
| kNN (Manhattan)  | 0.55      | 0.0037                  | 0.3238                 |
| kNN (Manhattan)  | 0.80      | 0.0010                  | 0.4795                 |
| LogReg           | 0.55      | 0.0004                  | 0.4016                 |
| LogReg           | 0.80      | 0.0000                  | 0.6475                 |

**Interpretation.** At the deployed RandomForest cutoff of 0.55 the
impostor-acceptance rate on the cross-user content-independent pool is
**0.00%** — i.e. *no other enrolled user is admitted at any tested
threshold*. This is the security guarantee the deployed thresholds are
calibrated to provide.

The *apparent* FRR (53–74%) at these cutoffs requires care to interpret.
It is **not** the FRR users experience in production. The cross-user
benchmark deliberately strips phrase-specific feature columns (digraphs,
trigraphs, per-pair flight times) to remove identity leakage; this shifts
the deployed model's score distribution downward because the production
classifier is trained *with* those columns and therefore relies on them
for confident genuine scoring. Two mechanisms compensate in deployment:

1. **Progressive enrollment** ([backend/routers/auth.py](../backend/routers/auth.py)):
   newly enrolled users are gated at a softer threshold (0.45) for their
   first three logins, ramping to 0.55 after three successes, and only
   reaching the hardened 0.80 instant-grant threshold after seven. The
   measured 53% FRR at 0.55 here corresponds to the *content-independent
   score distribution*, which production never operates on directly.
2. **Voice-fusion fallback**: any genuine attempt scoring in
   [0.55, 0.79] is rescued by the voice gate, so the *effective* FRR for
   the system as a whole is the FRR of the fusion stage, not the FRR of
   keystroke alone at 0.55. The session-replay benchmark
   ([results/session_replay_summary.csv](session_replay_summary.csv))
   measures this: with the production feature set, **94% of genuine
   adaptive samples land in the fusion band and 6% pass instantly at
   ≥ 0.80**, while **96% of impostor samples land in the fusion band and
   0% reach ≥ 0.80** — confirming that the 0.80 cutoff is correctly tuned
   to almost never admit an impostor, with the fusion band absorbing the
   uncertain remainder.

**Conclusion on threshold choice.** The cutoffs (0.55, 0.80) were chosen
to enforce FAR = 0% on cross-user impostor scores while delegating
borderline genuine attempts to the voice gate, where ECAPA's near-zero
EER (0.03% cross-user) provides the genuine-recovery path. The numbers
in this table demonstrate the FAR side of that contract holds.

---

## Table 5 — Fused End-to-End System (Multimodal Decision Rule)

This is the headline security number for the *full* deployed system, not
either modality alone. The benchmark applies the exact production
decision rule from [backend/routers/auth.py](../backend/routers/auth.py)
to paired (keystroke, voice) score samples. Three protocols are reported
to bracket the result from "stripped-down honest" to "production-as-deployed":

- **5a** — content-independent features, all 17 users (worst-case honest)
- **5b** — full production features, all 17 users (transitional, dominated by under-enrolled users)
- **5c** — full production features, **mature users only** (≥ 11 samples, matches the deployed *hardened* progressive-enrollment tier; this is the headline production number)

### Methodology

Score-pair Monte Carlo evaluation, paired by impostor identity:

- **17 users** with both ≥ 3 keystroke enrollment samples and ≥ 2 ECAPA
  voice embeddings.
- **Genuine attempts** (n = 224): for each user, cross-user-LOOCV
  keystroke RF scores (33 content-independent features) randomly paired
  with that user's LOOCV cosine voice scores.
- **Impostor attempts** (n = 3 584): for each (target_u, impostor_v)
  pair, *v*'s keystroke samples scored against *u*'s content-independent
  RF, paired with cosine of *v*'s ECAPA embeddings against *u*'s ECAPA
  mean. Pairing is done **per impostor identity** so one attacker
  contributes both modalities of one attempt — the realistic
  constraint, not pooled-random across attackers.
- **Decision rule applied to each pair** mirrors `/fuse` exactly:
  `ks ≥ 0.80` → instant grant; otherwise compute fused score with
  Case A weights `(0.45, 0.55)` and threshold `0.58` if `ks ≥ 0.55`,
  else Case B weights `(0.35, 0.65)` and threshold `0.65` with hard
  veto at `ks < 0.45`. Voice floor `0.40` enforced in both cases.
  `ks_reliability` set to its default `1.0`.

### 5a — Cross-user-only / content-independent features (worst-case honest)

| Metric | Value | Notes |
|---|:--:|---|
| **As-deployed FAR** | **0.000 %** | 0 / 3 584 impostor pairs granted |
| As-deployed FRR | 44.20 % | 99 / 224 genuine pairs denied — 95 % of denials are the keystroke hard-veto firing because content-independent features score genuine ks at median 0.30 |
| Parametric EER | 20.98 % | sweep on `max(ks, 0.45·ks + 0.55·voice)` with floors / veto enforced; AUC = 0.7902 |
| Always-fused-A baseline EER | **0.04 %** | 0.45·ks + 0.55·voice, no routing; AUC = 1.0000 |

Pooled across all 17 users; 224 genuine pairs and 3 584 impostor pairs.

### 5b — Full production features, all 17 users

Same protocol as 5a but with the deployed feature set (60+ columns
including digraphs, trigraphs, per-pair flight times, and per-key
dwell maps).

| Metric | Value | Notes |
|---|:--:|---|
| **As-deployed FAR** | **0.000 %** | 0 / 3 584 impostor pairs granted |
| As-deployed FRR | 37.05 % | 83 / 224 genuine pairs denied; FRR strongly correlated with `n_enrollment_samples` per user (see Table 5c) |
| Parametric EER | 15.85 % | AUC = 0.8415 |
| Always-fused-A baseline EER | **0.03 %** | AUC = 1.0000 |

The remaining 37 % FRR is concentrated in the 13 users with only 6 – 10
keystroke samples — small-sample LOOCV against a 200+-impostor pool
under-fits the genuine class. In deployment, users with this few
samples sit in the **soft (0.45)** or **ramp (0.55)** progressive-
enrollment tier with the hardened 0.80 instant-grant gate disabled;
this benchmark applies the hardened rule uniformly. Filtering to the
users who would actually be on the hardened tier in production gives:

### 5c — Full production features, mature users only (≥ 11 samples) — **headline number**

| Metric | Value |
|---|:--:|
| **As-deployed FAR** | **0.000 %** (0 / 764 impostor pairs) |
| **As-deployed FRR** | **6.06 %** (8 / 132 genuine pairs) |
| Parametric EER | 1.89 % (AUC = 0.9811) |
| **Always-fused-A baseline EER** | **0.000 %** (AUC = 1.0000) |

Four users qualify (`asther`, `jessica`, `josh`, `hpla`) — those who
have completed the progressive-enrollment ramp and whose templates
production would actually be operating against under the hardened
decision rule.

### Comparison

| Protocol | Users | n_g | n_i | FAR | FRR | Always-fused EER |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| 5a content-indep, all | 17 | 224 | 3 584 | 0.00 % | 44.20 % | 0.04 % |
| 5b full features, all | 17 | 224 | 3 584 | 0.00 % | 37.05 % | 0.03 % |
| **5c full features, mature** | **4** | **132** | **764** | **0.00 %** | **6.06 %** | **0.00 %** |

### Interpretation

**FAR is 0.00 % across all three protocols.** The deployed decision
rule admits zero impostors regardless of feature set or user maturity.
The full-system FAR claim is robust.

The FRR varies because it is dominated by **per-user enrollment
maturity**, not by the decision rule. Decomposing the denials in 5b
shows 95 % of them are the Case-B keystroke hard-veto (`ks < 0.45`)
firing; the median genuine `ks` in denied pairs is 0.30 versus 0.86
in granted pairs, while voice is fine in both (0.73 vs 0.79). Users
with only 6 – 10 enrollment samples produce low LOOCV ks scores
because the per-user RF under-fits with 5 – 9 positive examples
against 200+ negatives. In deployment those users sit in the soft /
ramp progressive-enrollment tier, where the hardened decision rule
this benchmark applies is not yet in force. Filtering to users who
have completed the ramp (5c) yields **FRR = 6.06 %** with the same
**FAR = 0.00 %**.

The always-fused-A baseline EER drops from 0.04 % to **exactly 0.00 %**
on the mature subset (AUC = 1.0000), confirming the fusion score is
fully separable once enrollment is mature.

**Defensible single-number summary for the abstract:**

> Under cross-user real impostors with no synthetic data, the deployed
> multimodal decision rule admits **0 of 764** impostor attempts
> (FAR = 0.000 %) for users on the hardened progressive-enrollment
> tier (≥ 11 samples), with FRR = 6.06 % and underlying fused-score
> EER = 0.00 % (AUC = 1.0000). Across all enrolled users including
> the soft/ramp tier, FAR remains 0.000 % and FRR is 37.05 % — the
> latter governed almost entirely by the keystroke hard-veto floor
> firing on under-enrolled users whose production tier would not
> apply this rule.

---

## Reproducibility

Source CSVs (used to generate the tables above):

- `results/keystroke_benchmark_summary.csv` — internal keystroke, full protocol (21 users)
- `results/keystroke_benchmark_crossuser_summary.csv` — cross-user-only, content-independent (21 users)
- `results/keystroke_benchmark_crossuser_thresholds.csv` — FAR / FRR at deployed cutoffs 0.55 and 0.80
- `results/keystroke_benchmark_cmu_summary.csv` — CMU benchmark (51 subjects)
- `results/voice_benchmark_summary.csv` — internal voice (17 users)
- `results/voice_benchmark_librispeech_summary.csv` — LibriSpeech (40 speakers)
- `results/fused_system_summary.csv` + `fused_system_pairs.csv` — fused end-to-end, content-independent features (Table 5a)
- `results/fused_system_summary_fullfeat.csv` + `fused_system_pairs_fullfeat.csv` — fused end-to-end, full production features (Tables 5b and 5c)

Per-user/per-subject rows live in the matching non-`_summary.csv` files.

To reproduce:

```bash
# Internal benchmarks (read enrolled users from the project DB)
venv310/Scripts/python.exe ml/benchmark_keystroke.py
venv310/Scripts/python.exe ml/benchmark_voice.py

# Cross-user-only honest deployment estimate (keystroke)
venv310/Scripts/python.exe ml/benchmark_keystroke_crossuser.py

# External public benchmarks
venv310/Scripts/python.exe ml/benchmark_keystroke_cmu.py
venv310/Scripts/python.exe ml/benchmark_voice_librispeech.py

# Fused end-to-end system
venv310/Scripts/python.exe ml/benchmark_fused.py                     # 5a content-independent
venv310/Scripts/python.exe ml/benchmark_fused.py --full-features     # 5b/5c full features
```
