"""
Generate two .docx deliverables for the biometric-auth thesis:

    docs/01_Software_Testing_Standards.docx
    docs/02_Chapter_4_Results.docx

No design/styling — plain headings, paragraphs and tables.  Every table
includes a caption that names the standard the test operationalises.

Run:
    venv310\\Scripts\\python.exe reporting\\build_chapter4.py
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import List

from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT

HERE     = Path(os.path.dirname(os.path.abspath(__file__))).parent
OUT_DIR  = HERE / "docs"
TBL_DIR  = HERE / "chapter4_output" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ─── Small helpers ───────────────────────────────────────────────────────
def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_paragraph(doc: Document, text: str, bold: bool = False,
                  italic: bool = False) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold; run.italic = italic
    run.font.size = Pt(11)


def add_bullets(doc: Document, items: List[str]) -> None:
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def add_numbered(doc: Document, items: List[str]) -> None:
    for it in items:
        doc.add_paragraph(it, style="List Number")


def add_table(doc: Document, rows: List[List[str]],
              header: bool = True) -> None:
    """rows[0] is the header row when header=True."""
    if not rows:
        return
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, cell_text in enumerate(row):
            cell = t.rows[i].cells[j]
            cell.text = str(cell_text)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
                    if header and i == 0:
                        r.bold = True


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    r = p.add_run(text)
    r.italic = True; r.font.size = Pt(10)


def read_csv(path: Path) -> List[List[str]]:
    out: List[List[str]] = []
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            out.append(row)
    return out


# =====================================================================
#  DOC 1 — Software Testing Standards for the Biometric Auth System
# =====================================================================
def build_standards_doc() -> Path:
    doc = Document()
    add_heading(doc, "Software Testing Standards for the Multimodal Biometric "
                     "Authentication System", level=0)

    add_paragraph(doc,
        "This document lists the recommended design and testing standards "
        "that are used as references for testing the Multimodal Biometric "
        "Authentication System (keystroke dynamics + speech biometrics as a "
        "two-factor alternative). These standards are used as guidance for "
        "biometric performance testing, presentation-attack-detection "
        "evaluation, software quality assessment, security testing, fairness "
        "analysis, and documentation. The project does not claim full "
        "certification or full compliance with these standards unless "
        "formally assessed.")

    # ─── Recommended Core Standards ───────────────────────────────
    add_heading(doc, "Recommended Core Standards", level=1)

    core_rows = [
        ["Standard", "Purpose", "Relevance to the system"],
        ["ISO/IEC 19795-1:2021",
         "Biometric performance testing and reporting — principles and "
         "framework",
         "Main reference for measuring authentication-error rates "
         "(FAR, FRR, EER), AUC, attacker-class definitions, and per-subject "
         "evaluation methodology"],
        ["ISO/IEC 19795-2",
         "Biometric performance testing — testing methodologies "
         "(technology, scenario, operational)",
         "Distinguishes the technology-evaluation tests (T1, T4) we run on "
         "public benchmarks from scenario-style evaluations"],
        ["ISO/IEC 19795-10",
         "Quantifying biometric system performance variation across "
         "demographic groups",
         "Reference for the per-gender fairness/parity analysis of voice "
         "verification"],
        ["ISO/IEC 30107-1:2023",
         "Information technology — Biometric presentation attack detection "
         "— framework",
         "Reference for terminology (bona-fide vs presentation attack, "
         "IAPMR, APCER, BPCER)"],
        ["ISO/IEC 30107-3:2023",
         "Biometric presentation attack detection — testing and reporting",
         "Reference for evaluating the system's resistance to replay, "
         "voice-clone, TTS/VC, and adversarial-perturbation attacks"],
        ["ISO/IEC 29794-1",
         "Biometric sample quality",
         "Reference for documenting audio SNR, MFCC quality, keystroke "
         "session completeness, and signal-quality preconditions"],
        ["ISO/IEC/IEEE 29119",
         "Software testing process, design, documentation and management",
         "Main reference for planning, documenting, executing, and "
         "reporting software tests, including the performance/load test "
         "methodology"],
        ["ISO/IEC 25010:2023",
         "Software product quality model",
         "Reference for evaluating performance efficiency (time-behaviour, "
         "capacity, resource utilisation), security, reliability, "
         "maintainability, and functional suitability"],
        ["ISO/IEC 25023",
         "Software quality measurement",
         "Reference for defining measurable indicators against ISO/IEC "
         "25010 quality characteristics"],
        ["ISO/IEC/IEEE 12207",
         "Software life-cycle processes",
         "Reference for aligning requirements, development, testing, "
         "deployment and maintenance activities"],
        ["IEEE 730",
         "Software quality assurance planning",
         "Reference for the project's quality-assurance plan and "
         "quality-responsibility definitions"],
        ["OWASP Web Security Testing Guide (WSTG)",
         "Web application security testing",
         "Reference for testing the FastAPI auth endpoints' input "
         "validation, session handling, password reset flow, and "
         "rate-limit/lockout behaviour"],
        ["OWASP Application Security Verification Standard (ASVS)",
         "Security acceptance criteria",
         "Reference for defining measurable security requirements for "
         "the authentication API and the multimodal-fusion logic"],
        ["ISO/IEC 27001 / 27002",
         "Information security management and security controls",
         "Reference for protecting user passwords (bcrypt), the "
         "Fernet-encrypted enrolment phrase, biometric templates "
         "(.pkl files), the database, and audit logs"],
        ["ISO/IEC 27034",
         "Application security",
         "Reference for integrating application-security practice into "
         "the development and testing process"],
        ["ISTQB Performance Testing Foundation Level Syllabus",
         "Performance testing terminology and metric conventions "
         "(p50/p95/p99 latency, throughput, error rate)",
         "Reference for the T9 concurrent-user load test, in concert "
         "with ISO/IEC 25010 §6.2"],
    ]
    add_table(doc, core_rows)

    # ─── Reference benchmarks and canonical sources ─────────────
    add_heading(doc, "Reference Benchmarks and Canonical Sources", level=1)
    add_paragraph(doc,
        "Several tests in this project use peer-reviewed public benchmarks "
        "and field-canonical algorithm references that, while not ISO "
        "standards in the formal sense, function as community standards "
        "for biometric and adversarial evaluation:")
    add_bullets(doc, [
        "Killourhy, K. S., & Maxion, R. A. (2009). Comparing anomaly-"
        "detection algorithms for keystroke dynamics. IEEE/IFIP DSN-2009. "
        "DSL-StrongPasswordData.csv — the canonical CMU keystroke "
        "benchmark.",
        "Doddington, G. R. et al. (1998). Sheep, Goats, Lambs and Wolves: "
        "A statistical analysis of speaker performance — the Biometric "
        "Menagerie framework that defines the 'wolf' (skilled) impostor.",
        "Desplanques, B., Thienpondt, J., & Demuynck, K. (2020). "
        "ECAPA-TDNN: Emphasized Channel Attention, Propagation and "
        "Aggregation in TDNN-based speaker verification. Interspeech 2020.",
        "Goodfellow, I., Shlens, J., & Szegedy, C. (2015). Explaining and "
        "harnessing adversarial examples. ICLR 2015. The Fast Gradient "
        "Sign Method (FGSM).",
        "Kreuk, F., Adi, Y., Cisse, M., & Keshet, J. (2018). Fooling "
        "end-to-end speaker verification with adversarial examples. "
        "ICASSP 2018. Applies FGSM/PGD to speaker verification.",
        "ASVspoof 2019 Logical Access (LA) database and 2021 Challenge — "
        "the de-facto community benchmark for voice anti-spoofing.",
        "NIST FRVT methodology — the demographic-stratified accuracy "
        "reporting style adopted here for the per-gender fairness "
        "analysis of voice verification.",
    ])

    # ─── Practical Standard Set ───────────────────────────────────
    add_heading(doc, "Practical Standard Set", level=1)
    add_paragraph(doc,
        "For the current Multimodal Biometric Authentication System, the "
        "most practical standards to use are:")
    add_numbered(doc, [
        "ISO/IEC 19795-1:2021 as the main biometric performance testing "
        "framework (FAR, FRR, EER, attacker-class definitions).",
        "ISO/IEC 30107-1/-3:2023 as the presentation-attack-detection "
        "framework (IAPMR, APCER, BPCER terminology and reporting).",
        "ISO/IEC 19795-10 as the demographic-variation reference for the "
        "fairness/parity analysis of voice verification.",
        "ISO/IEC/IEEE 29119 as the main software-testing framework.",
        "ISO/IEC 25010:2023 as the quality-evaluation checklist "
        "(especially §6.2 performance efficiency for the load test).",
        "OWASP WSTG and OWASP ASVS as the web/API security testing "
        "references for the FastAPI authentication endpoints.",
        "ISO/IEC/IEEE 12207 as the software life-cycle reference.",
        "IEEE 730 as the quality-assurance-planning reference.",
    ])
    add_paragraph(doc,
        "This combination provides a strong testing basis for both the "
        "biometric subsystem (where ISO 19795-1 and 30107-3 are central) "
        "and the surrounding software platform (where ISO/IEC/IEEE 29119, "
        "ISO 25010, and the OWASP guides apply) without requiring the "
        "project to claim formal certification.")

    # ─── Application of the standards to this system ────────────
    add_heading(doc, "Application to System Testing", level=1)

    add_heading(doc, "Biometric Performance Testing", level=2)
    add_paragraph(doc,
        "Use ISO/IEC 19795-1 to guide the design and reporting of:")
    add_bullets(doc, [
        "Per-subject genuine/impostor evaluation for keystroke dynamics "
        "(CMU benchmark, K&M 2009 protocol).",
        "Speaker-verification evaluation against bona-fide trials "
        "(ASVspoof 2019 LA-eval).",
        "Equal Error Rate (EER), Area Under ROC (AUC), and FAR/FRR at "
        "fixed operating points, with bootstrap 95 % confidence intervals.",
        "Attacker-class taxonomy — zero-effort, targeted impostor "
        "(statistical brute force), skilled impostor ('wolf'), and "
        "digital adversarial attack.",
    ])

    add_heading(doc, "Anti-Spoofing / Presentation-Attack Testing", level=2)
    add_paragraph(doc,
        "Use ISO/IEC 30107-1/-3 to guide:")
    add_bullets(doc, [
        "IAPMR / APCER measurement under TTS and voice-conversion attacks "
        "(ASVspoof 2019 LA spoof trials A07–A19).",
        "BPCER reporting at the production decision threshold.",
        "Replay/clone/AI-replay sample collection and labelling "
        "(real-device evaluation).",
        "Digital adversarial-attack (FGSM) testing per §9.3.4 of ISO "
        "19795-1 combined with ISO 30107-3 acceptance metrics.",
    ])

    add_heading(doc, "Demographic Fairness Analysis", level=2)
    add_paragraph(doc,
        "Use ISO/IEC 19795-10 (in conjunction with NIST FRVT methodology) "
        "to guide stratification of all biometric performance results by "
        "protocol-defined demographic subgroups, with a parity-gap statistic "
        "reported alongside each group's EER and Attack Success Rate.")

    add_heading(doc, "Functional and Quality Testing", level=2)
    add_paragraph(doc,
        "Use ISO/IEC/IEEE 29119 to guide the creation of test cases for "
        "the main system workflows:")
    add_bullets(doc, [
        "Account registration and email verification.",
        "Password authentication with bcrypt and account lockout / "
        "unlock-token flow.",
        "Voice-challenge issue and randomised passphrase verification.",
        "Keystroke authentication (Model B phrase-independent RF) with "
        "progressive enrolment threshold.",
        "Voice authentication (ECAPA-TDNN + Whisper phrase check) with "
        "the per-login randomised challenge.",
        "Multimodal fusion of keystroke + voice scores.",
        "Adaptive learning (sample save, periodic retraining, FIFO "
        "eviction).",
        "Security-question fallback after biometric failure.",
        "Password reset re-authentication via keystroke + voice.",
    ])
    add_paragraph(doc,
        "Use ISO/IEC 25010:2023 to evaluate the following quality "
        "characteristics:")
    add_bullets(doc, [
        "Functional suitability — authentication decisions match the "
        "expected biometric ground truth on standard benchmarks.",
        "Reliability — the API handles degraded audio, partial keystroke "
        "events, and concurrent users without crashes.",
        "Performance efficiency (§6.2) — time-behaviour (p50/p95/p99 "
        "latency per endpoint), capacity (max stable concurrent users), "
        "and resource utilisation are measured in the T9 load test.",
        "Security — authentication, authorisation, password handling, "
        "biometric-template protection, and rate-limiting.",
        "Maintainability — the backend/, ml/ and frontend/ codebases "
        "remain modular and documented.",
        "Compatibility — the web application targets desktop browsers "
        "(no mobile/IME/shift support; PoC scope is explicit).",
    ])

    add_heading(doc, "Security Testing", level=2)
    add_paragraph(doc,
        "Use OWASP WSTG and OWASP ASVS to guide security tests for:")
    add_bullets(doc, [
        "Login, registration and reset controls.",
        "Password hashing (bcrypt) and credential handling.",
        "JWT / session behaviour and unlock-token issue/redeem.",
        "Per-user account isolation; user-owned voice/keystroke "
        "template access restrictions.",
        "FastAPI input validation on every auth endpoint.",
        "Rate limiting, lockout, anomaly-alert email triggers.",
        "Error handling that does not expose sensitive information "
        "(e.g. confirming/denying account existence).",
        "Encryption at rest of the Fernet-encrypted enrolment phrase "
        "and security-question content.",
    ])

    add_heading(doc, "Performance and Load Testing", level=2)
    add_paragraph(doc,
        "Use ISO/IEC/IEEE 29119 §6.4 (performance testing technique) "
        "together with ISO/IEC 25010 §6.2 (performance efficiency) and the "
        "ISTQB Performance Testing Foundation Level Syllabus to guide the "
        "T9 concurrent-user load test. Locust-style ramp through "
        "concurrency C ∈ {1, 5, 10, 22, 50}; report p50/p95/p99 latency, "
        "throughput, and error rate per endpoint.")

    add_heading(doc, "Test Documentation", level=2)
    add_paragraph(doc,
        "Use ISO/IEC/IEEE 29119 and IEEE 730 to structure testing "
        "documents such as:")
    add_bullets(doc, [
        "Test plan and quality-assurance plan.",
        "Test cases, test procedures, test data.",
        "Test results CSVs (chapter4_output/ tree).",
        "Defect reports.",
        "Requirements-to-test traceability matrix mapping each thesis "
        "objective to the tests that answer it.",
    ])

    # ─── Compliance Statement ─────────────────────────────────────
    add_heading(doc, "Compliance Statement", level=1)
    add_paragraph(doc,
        "This project may state that it uses these standards as references "
        "for testing and quality evaluation. However, the project should "
        "not claim full compliance, certification, or conformity unless a "
        "formal audit, complete documentation set, and objective assessment "
        "have been performed.")
    add_paragraph(doc, "Recommended wording:", bold=True)
    add_paragraph(doc,
        "“The Multimodal Biometric Authentication System uses selected "
        "principles from ISO/IEC 19795-1, ISO/IEC 19795-10, ISO/IEC "
        "30107-1/-3, ISO/IEC 29794-1, ISO/IEC/IEEE 29119, ISO/IEC 25010, "
        "ISO/IEC/IEEE 12207, IEEE 730, OWASP WSTG, OWASP ASVS, and related "
        "information-security standards as references for biometric "
        "performance testing, presentation-attack-detection evaluation, "
        "software quality evaluation, and security review. The project "
        "does not claim full certification or formal compliance with "
        "these standards.”", italic=True)

    # ─── References ───────────────────────────────────────────────
    add_heading(doc, "References", level=1)
    add_bullets(doc, [
        "ISO/IEC 19795-1:2021 Biometric performance testing and reporting: "
        "https://www.iso.org/standard/73515.html",
        "ISO/IEC 19795-10 Quantifying biometric system performance "
        "variation across demographic groups: https://www.iso.org/"
        "standard/81223.html",
        "ISO/IEC 30107-1:2023 Information technology — Biometric "
        "presentation attack detection — Framework: https://www.iso.org/"
        "standard/79520.html",
        "ISO/IEC 30107-3:2023 Biometric presentation attack detection — "
        "Testing and reporting: https://www.iso.org/standard/79520.html",
        "ISO/IEC 29794-1 Biometric sample quality: "
        "https://www.iso.org/standard/79519.html",
        "ISO/IEC/IEEE 29119 Software Testing: "
        "https://committee.iso.org/sites/jtc1sc7/home/projects/flagship-"
        "standards/isoiecieee-29119-series.html",
        "ISO/IEC 25010:2023 Software Product Quality Model: "
        "https://www.iso.org/standard/78176.html",
        "ISO/IEC/IEEE 12207 Software life-cycle processes: "
        "https://standards.ieee.org/standard/12207-2017",
        "IEEE 730-2014 Software Quality Assurance Plans: "
        "https://standards.ieee.org/ieee/730/5181/",
        "OWASP Web Security Testing Guide: https://owasp.org/www-project-"
        "web-security-testing-guide/",
        "OWASP Application Security Verification Standard: "
        "https://owasp.org/www-project-application-security-verification-"
        "standard/",
        "ISO/IEC 27001 Information Security Management: "
        "https://www.iso.org/standard/27001",
        "Killourhy, K. S., & Maxion, R. A. (2009). Comparing anomaly-"
        "detection algorithms for keystroke dynamics. DSN-2009.",
        "Desplanques, B., Thienpondt, J., & Demuynck, K. (2020). "
        "ECAPA-TDNN. Interspeech 2020.",
        "Goodfellow, I., Shlens, J., & Szegedy, C. (2015). Explaining and "
        "harnessing adversarial examples. ICLR 2015.",
        "Doddington, G. R. et al. (1998). Sheep, Goats, Lambs and "
        "Wolves. NIST 1998 SRE.",
        "ASVspoof 2019 LA: https://datashare.ed.ac.uk/handle/10283/3336",
        "ASVspoof 2021 Challenge: https://www.asvspoof.org/",
    ])

    out = OUT_DIR / "01_Software_Testing_Standards.docx"
    doc.save(out)
    return out


# =====================================================================
#  DOC 2 — Chapter 4 Results
# =====================================================================
def build_chapter4_doc() -> Path:
    doc = Document()
    add_heading(doc, "Chapter 4 — Results", level=0)

    # ─── §4.1 Methodology Overview ──────────────────────────────
    add_heading(doc, "4.1 Methodology Overview", level=1)
    add_paragraph(doc,
        "Chapter 4 reports the empirical evaluation of the Multimodal "
        "Biometric Authentication System against the standards-compliant "
        "test plan derived from ISO/IEC 19795-1:2021 (biometric performance "
        "testing), ISO/IEC 30107-3:2023 (presentation-attack-detection "
        "testing), and ISO/IEC 19795-10 (demographic variation). Every "
        "test is executed on a public, peer-reviewed benchmark dataset; "
        "every metric is reported with a bootstrap 95 % confidence interval "
        "(500 resamples); and every algorithm comparison uses identical "
        "train/test partitions across candidates.")
    add_paragraph(doc,
        "Section 4.2 reports the keystroke biometric (Objective 3a + "
        "vulnerability-testing portion of Objective 4) on the CMU "
        "Keystroke Dynamics Benchmark (Killourhy & Maxion 2009). "
        "Section 4.3 reports the voice biometric (Objective 3b + "
        "vulnerability portion of Objective 4) on the ASVspoof 2019 "
        "Logical Access evaluation set. Section 4.4 reports real-device "
        "anti-spoofing supporting evidence. Section 4.5 summarises the "
        "key findings.")

    # ─── §4.2 Keystroke ─────────────────────────────────────────
    add_heading(doc, "4.2 Keystroke Biometric Evaluation", level=1)

    # 4.2.1 Baseline
    add_heading(doc, "4.2.1 Baseline Performance (T1 — CMU Benchmark)", level=2)
    add_paragraph(doc,
        "Model B (the phrase-independent Random Forest currently deployed "
        "in production) was evaluated on 51 subjects of the CMU benchmark "
        "using the Killourhy & Maxion 2009 protocol: per subject, 200 "
        "training reps from the target plus 5 reps from every other "
        "subject as training impostors; 200 held-out target reps and "
        "5 held-out reps from every other subject as test data.")
    rows = read_csv(TBL_DIR / "table_4_2_2_aggregate.csv")
    if rows:
        add_table(doc, rows)
    add_caption(doc, "Table 4.2.2 — T1 aggregate results across 51 CMU "
                     "subjects. Standard: ISO/IEC 19795-1:2021 §10 "
                     "(EER, AUC, FAR @ 1 % FRR, FRR @ 1 % FAR). "
                     "Reference baseline: K&M 2009 scaled-Manhattan ≈ "
                     "9.60 % EER.")

    # 4.2.2 Algorithm comparison
    add_heading(doc, "4.2.2 Algorithm Comparison (T1' — Objective 3a)", level=2)
    add_paragraph(doc,
        "Six candidate machine-learning algorithms were trained and "
        "tested on identical CMU partitions to identify the most suitable "
        "algorithm for keystroke verification, per ISO/IEC 19795-1:2021 "
        "§10.4 algorithm-comparison methodology.")
    rows = read_csv(TBL_DIR / "table_4_2_4_algorithm_comparison.csv")
    if rows:
        add_table(doc, rows)
    add_caption(doc, "Table 4.2.4 — T1' keystroke ML algorithm comparison. "
                     "Standard: ISO/IEC 19795-1 §10.4. Pooled EER and AUC "
                     "from 500-resample bootstrap. The lowest-EER algorithm "
                     "(k-NN, 9.75 %) is the empirical winner; Random "
                     "Forest is retained in production on the basis of "
                     "probability calibration and adaptive-retraining "
                     "compatibility.")

    # 4.2.3 Attack suite
    add_heading(doc, "4.2.3 Vulnerability Testing — Automated Attack Suite", level=2)
    add_paragraph(doc,
        "Four automated attack scenarios were executed against Model B on "
        "the CMU benchmark, operationalising the attacker-class taxonomy "
        "of ISO/IEC 19795-1 §9.3:")
    add_bullets(doc, [
        "A — Zero-effort impostor (ISO 19795-1 §9.3.1): every other "
        "subject's real reps as login attempts.",
        "B — Population-mean replay (ISO 19795-1 §9.3.2 targeted "
        "impostor): one synthetic feature vector at the global mean.",
        "C — Population-quantile attacks (ISO 19795-1 §9.3.2 "
        "differential): synthetic vectors at p10/p25/p50/p75/p90 of "
        "each feature.",
        "D — Best-match adversarial replay (ISO 19795-1 §9.3.3 skilled "
        "impostor; Doddington 1998 'wolf' attacker): the highest-scoring "
        "other-subject rep per victim.",
    ])
    rows = read_csv(TBL_DIR / "table_4_2_3_keystroke_attacks.csv")
    if rows:
        add_table(doc, rows)
    add_caption(doc, "Table 4.2.3 — T1 attack-suite Attack Success Rate "
                     "(ASR) at four production operating points. Standard: "
                     "ISO/IEC 19795-1:2021 §9. Headline finding: best-match "
                     "adversarial replay (D) achieves >94 % ASR at every "
                     "operating point, motivating multimodal fusion.")

    # ─── §4.3 Voice ─────────────────────────────────────────────
    add_heading(doc, "4.3 Voice Biometric Evaluation", level=1)

    # 4.3.1 Baseline
    add_heading(doc, "4.3.1 Baseline Performance "
                     "(T4 — ASVspoof 2019 LA-eval)", level=2)
    add_paragraph(doc,
        "ECAPA-TDNN (the currently deployed voice model) was evaluated "
        "against the ASVspoof 2019 Logical Access evaluation protocol — "
        "5,370 bona-fide target trials, 33,327 bona-fide non-target trials, "
        "and 63,881 spoofed-target trials drawn from 13 TTS/VC attack "
        "systems (A07–A19) targeting 48 enrolled speakers.")
    rows = read_csv(TBL_DIR / "table_4_4_2_ecapa_2019la.csv")
    if rows:
        add_table(doc, rows)
    add_caption(doc, "Table 4.4.2 — T4 ECAPA-TDNN under ASVspoof 2019 "
                     "LA-eval. Standards: ISO/IEC 19795-1 (ASV-EER, AUC, "
                     "min-DCF) and ISO/IEC 30107-3 (SPF-EER, SPF-FAR, "
                     "BPCER as IAPMR / APCER / BPCER). Headline: ECAPA "
                     "ASV-EER = 0.76 % (clean) vs 23.4 % spoof-acceptance "
                     "rate at the production threshold.")

    # 4.3.2 Algorithm comparison
    add_heading(doc, "4.3.2 Algorithm Comparison (T4' — Objective 3b)", level=2)
    add_paragraph(doc,
        "Seven ML pipelines were evaluated on identical ASVspoof 2019 "
        "LA-eval bonafide trials. Every pipeline contains at least one "
        "trained machine-learning component (ECAPA-TDNN feature "
        "extractor, supervised classifier per speaker, or LDA "
        "projection). The MFCC-based rows pair the classical hand-crafted "
        "features with a trained ML classifier; pure-math comparisons "
        "(MFCC + cosine alone) were excluded because they contain no "
        "machine-learning component.")
    rows = read_csv(TBL_DIR / "table_4_3_2_voice_algorithm_comparison.csv")
    if rows:
        add_table(doc, rows)
    add_caption(doc, "Table 4.3.2 — T4' voice ML algorithm comparison. "
                     "Standard: ISO/IEC 19795-1 §10.4. Empirical winner "
                     "(ECAPA + SVM-RBF, 0.75 %) is statistically tied "
                     "with the production choice (ECAPA + cosine, 0.82 %) "
                     "within 95 % bootstrap CIs; the production pipeline "
                     "is retained on operational grounds (O(1) scoring, "
                     "no per-user retraining, calibrated fusion input).")

    # 4.3.3 FGSM adversarial
    add_heading(doc, "4.3.3 Adversarial Vulnerability "
                     "(T4 FGSM — Goodfellow 2015)", level=2)
    add_paragraph(doc,
        "ECAPA was subjected to the Fast Gradient Sign Method "
        "(Goodfellow et al. 2015; applied to speaker verification by "
        "Kreuk et al. 2018) in the targeted-impersonation setting. "
        "Initially-rejected attacker utterances were perturbed within an "
        "L∞ budget ε and rescored against the target speaker. Cohorts "
        "stratify the attacker by initial cosine similarity to the target.")
    rows = read_csv(TBL_DIR / "table_4_4_4_fgsm_voice_attack.csv")
    if rows:
        add_table(doc, rows)
    add_caption(doc, "Table 4.4.4 — T4 FGSM Attack Success Rate per ε per "
                     "cohort. Standards: ISO/IEC 19795-1 §9.3.4 digital "
                     "adversarial attack + ISO/IEC 30107-3 IAPMR / APCER. "
                     "Headline: at ε = 0.001 (a perceptually imperceptible "
                     "0.1 % waveform perturbation), the attack succeeds "
                     "95.83 % of the time against near-miss attackers "
                     "(orig_cos ≥ 0.50).")

    # 4.3.4 Fairness
    add_heading(doc, "4.3.4 Demographic Fairness "
                     "(T4 Gender Stratification)", level=2)
    add_paragraph(doc,
        "Per ISO/IEC 19795-10 differential-performance reporting and the "
        "NIST FRVT methodology, the T4 results were stratified by the "
        "protocol-defined gender subgroups (27 female + 21 male enrolled "
        "speakers).")
    rows = read_csv(TBL_DIR / "table_4_4_3_fairness_by_gender.csv")
    if rows:
        add_table(doc, rows)
    add_caption(doc, "Table 4.4.3 — T4 per-gender fairness analysis. "
                     "Standards: ISO/IEC 19795-10 + NIST FRVT. "
                     "Demographic parity in ASV-EER (gap 0.19 pp; CIs "
                     "overlap); a 5.95 pp BPCER gap at the production "
                     "threshold is the largest measured disparity.")

    # ─── §4.4 Real-device anti-spoofing ─────────────────────────
    add_heading(doc, "4.4 Real-Device Anti-Spoofing (T6 — Supporting "
                     "Evidence)", level=1)
    add_paragraph(doc,
        "A small labelled set of genuine, replay, and clone audio "
        "captured from real consumer devices was scored against the "
        "deployed voice profile. This is reported as supporting evidence "
        "(small N, single target speaker) for the ASVspoof results.")
    rows = read_csv(TBL_DIR / "table_4_5_2_antispoof.csv")
    if rows:
        add_table(doc, rows)
    add_caption(doc, "Table 4.5.2 — T6 real-device anti-spoofing summary. "
                     "Standards: ISO/IEC 30107-3 IAPMR / APCER / BPCER. "
                     "All replay and clone attacks rejected (IAPMR = 0 %); "
                     "BPCER measured on the captured genuine samples.")

    # ─── §4.5 Summary ──────────────────────────────────────────
    add_heading(doc, "4.5 Summary of Findings", level=1)
    add_paragraph(doc,
        "Mapping the empirical results to the thesis objectives:")
    add_heading(doc, "Objective 3 — Most suitable ML algorithms", level=2)
    add_bullets(doc, [
        "3a Keystroke: k-NN achieved the lowest pooled EER on the CMU "
        "benchmark (9.75 %); Random Forest is retained for production "
        "on the basis of probability calibration and compatibility "
        "with adaptive retraining (Table 4.2.4).",
        "3b Voice: ECAPA + SVM-RBF was the empirical winner (0.75 % EER) "
        "but is statistically tied with ECAPA + cosine (0.82 % EER) "
        "within bootstrap 95 % CIs. ECAPA + cosine is retained for "
        "production on four operational grounds: O(1) scoring, no "
        "per-user model state, native adaptive-enrolment compatibility, "
        "and calibrated similarity output for the multimodal fusion "
        "layer (Table 4.3.2).",
    ])
    add_heading(doc, "Objective 4 — Vulnerability testing", level=2)
    add_bullets(doc, [
        "Authentication error metrics (FAR, FRR, EER): reported per-"
        "subject and pooled with 95 % bootstrap CIs for both modalities "
        "(Tables 4.2.2, 4.2.4, 4.3.2, 4.4.2).",
        "Classification performance (ROC, AUC): reported in the same "
        "tables and as figures fig_4_2_1_roc.png and fig_4_4_2_roc_"
        "2019la.png.",
        "Impostor attack resistance (IAPMR): 23.4 % at the production "
        "threshold on ASVspoof 2019 LA spoofed-target trials (Table "
        "4.4.2); 0 % on real-device replay/clone samples (Table 4.5.2); "
        "94–98 % under skilled-impostor (wolf) attack on keystroke "
        "(Table 4.2.3); 95.83 % under FGSM adversarial perturbation on "
        "voice with near-miss attackers (Table 4.4.4).",
    ])
    add_paragraph(doc,
        "The combined picture motivates the system's multimodal fusion "
        "design: single-modality keystroke or voice alone is "
        "demonstrably vulnerable to at least one well-known attack "
        "class, but the attack vectors are disjoint, so fusion materially "
        "raises the bar for an attacker to succeed across both modalities "
        "simultaneously.")

    out = OUT_DIR / "02_Chapter_4_Results.docx"
    doc.save(out)
    return out


# =====================================================================
def main() -> None:
    p1 = build_standards_doc()
    p2 = build_chapter4_doc()
    print(f"[build_chapter4] wrote: {p1}")
    print(f"[build_chapter4] wrote: {p2}")


if __name__ == "__main__":
    main()
