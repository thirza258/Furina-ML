"""Course 50: Research Methods.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 50,
    "id": "research-methods",
    "title": "Research Methods",
    "level": "Expert",
    "track": "Research",
    "description": (
        "How to produce research that others can trust: framing a question and estimand, reviewing evidence, "
        "pre-registering analyses, measuring constructs validly and reporting openly. The course treats critique, "
        "replication and research ethics as part of the method rather than as administrative overhead."
    ),
    "prerequisites": [
        "Statistical inference and study design.",
        "Experience conducting and writing an empirical analysis.",
        "Familiarity with version control and reproducible notebooks.",
    ],
    "prerequisite_courses": [
        "statistical-inference",
        "experimental-design",
        "causal-inference",
    ],
    "outcomes": [
        "Translate a research idea into a precise question and estimand",
        "Design a study with justified sampling, power and measurement",
        "Write a pre-registration and a reproducible analysis plan",
        "Critique and report research with appropriate uncertainty and limitations",
    ],
    "lesson_topics": [
        (
            "The scientific method",
            "The scientific method is a cycle of theory, prediction, observation, critique and revision in which claims are exposed to tests that could refute them rather than confirmed by selected evidence.",
            "It distinguishes a research programme that accumulates reliable knowledge from one that accumulates supportive anecdotes.",
            "A study designed only to confirm a preferred hypothesis cannot distinguish the hypothesis from the analyst's choices.",
        ),
        (
            "Research questions and estimands",
            "A research question names the population, the intervention or exposure, the comparator, the outcome and the time horizon, and the estimand makes the target quantity precise enough to estimate.",
            "The PICO-style structure turns a vague interest in a treatment into a specific effect that a design can identify.",
            "Changing the estimand after seeing the data, such as switching from a population effect to a subgroup effect, invalidates the original inference.",
        ),
        (
            "Literature review",
            "A literature review systematically searches, appraises and synthesises prior evidence, documenting the search strategy, inclusion criteria and the risk of bias in each source.",
            "It prevents duplicating known work and locates the gap that the new study is designed to fill.",
            "A review that cites only studies supporting the author's position is advocacy, and a search without documented criteria cannot be reproduced or updated.",
        ),
        (
            "Pre-registration",
            "Pre-registration records the research question, design, primary outcome, analysis plan and stopping rule before data collection or unblinding, creating a public distinction between confirmatory and exploratory work.",
            "It limits selective reporting and lets readers see which analyses were planned and which were added.",
            "A pre-registration written after data access, or one so vague that any analysis fits, provides no protection against researcher degrees of freedom.",
        ),
        (
            "Measurement validity",
            "Measurement validity concerns whether an instrument measures the intended construct, encompassing content, construct, criterion and face validity, plus reliability and measurement error.",
            "A survey scale, a diagnostic test or a proxy variable must be validated for the population and purpose before its associations are interpreted.",
            "A reliable measure can be consistently wrong, and using a proxy as if it were the construct silently changes the research question.",
        ),
        (
            "Sampling and power",
            "Sampling determines which population a study can speak to, and power is the probability of detecting an effect of a specified size at a given significance level, computed before data collection from assumed variances and design effects.",
            "Probability sampling supports population inference, while purposive sampling supports mechanism or feasibility claims with explicitly limited scope.",
            "Post hoc power calculated from the observed effect is a transformation of the p-value and adds no information about whether the study was adequately designed.",
        ),
        (
            "Reproducibility",
            "Reproducibility is the ability to obtain the same result from the same data and analysis, while replicability is the ability to obtain consistent findings from new data, and the two require different evidence.",
            "A reproducible analysis records data versions, code, environment and random seeds so that computational errors can be separated from substantive disagreement.",
            "A result can be reproducible and still fail to replicate, so computational reproducibility is necessary but not sufficient for trustworthy knowledge.",
        ),
        (
            "Open science",
            "Open science shares data, code, materials and reports under licences and access conditions that respect consent and privacy, with the goal of making evidence inspectable and reusable.",
            "Registered reports, preprints and data repositories shorten the path from result to scrutiny and reduce publication bias.",
            "Sharing identifiable or inadequately consented data can harm participants, and an open licence does not resolve the ethical obligation to minimise that risk.",
        ),
        (
            "Peer review and critique",
            "Peer review is structured expert critique of methods, evidence and claims, and it is more reliable when reviewers assess preregistered criteria and report specific, actionable weaknesses.",
            "It improves a paper before publication and helps readers calibrate trust in a claim.",
            "Review that focuses on novelty or rhetoric rather than identification and measurement lets serious methodological flaws pass.",
        ),
        (
            "Writing a research report",
            "A research report states the question and estimand, the design and analysis, the results with uncertainty, the limitations and the conditions under which the conclusion would fail.",
            "A structured report lets a reader reconstruct the analysis and judge whether the evidence supports the claim.",
            "Reporting only significant results and omitting the analyses that did not work converts a research report into a selective advertisement.",
        ),
    ],
    "ethical_note": (
        "Research on people requires informed consent, minimisation of harm and honest reporting of null and "
        "adverse results; fabricating, p-hacking or selectively reporting evidence violates the trust that makes "
        "scientific knowledge possible."
    ),
    "references": [
        {"title": "The Turing Way: a handbook for reproducible research (free)", "url": "https://the-turing-way.netlify.app/"},
        {"title": "Research Methods Knowledge Base (free online textbook)", "url": "https://conjointly.com/kb/"},
        {"title": "Reproducibility and Replicability in Science (NASEM, free to read)", "url": "https://nap.nationalacademies.org/catalog/25303/reproducibility-and-replicability-in-science"},
        {"title": "CONSORT 2010 statement", "url": "https://www.consort-statement.org/consort-2010"},
    ],
    "capstone": {
        "title": "A registered research protocol and pilot",
        "brief": "Develop a research question and estimand, conduct a documented literature search, write a pre-registration with a sampling and power plan, and execute a pilot analysis that separates planned from exploratory findings.",
        "deliverables": [
            "A literature search protocol with inclusion criteria",
            "A pre-registration covering design, outcomes and analysis",
            "A pilot analysis with a reproducibility package",
            "A critical reflection on measurement, ethics and limitations",
        ],
        "rubric": [
            "The question and estimand are precise and answerable",
            "The search and appraisal process is reproducible",
            "Planned and exploratory analyses are clearly distinguished",
            "Ethical and measurement limitations are addressed honestly",
        ],
    },
    "notebook_title": "Designing and reporting research",
}
