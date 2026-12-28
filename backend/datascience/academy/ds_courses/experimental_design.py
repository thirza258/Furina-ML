"""Course 22: Experimental Design.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 22,
    "id": "experimental-design",
    "title": "Experimental Design",
    "level": "Intermediate",
    "track": "Statistics",
    "description": (
        "Design experiments that support causal claims rather than descriptions: randomisation, control "
        "groups, blocking, factorial structure, power, allocation, blinding and pre-specified analysis. "
        "The course treats the design document as the primary artefact and the analysis as something "
        "written before the outcomes are seen."
    ),
    "prerequisites": [
        "Statistics Fundamentals or equivalent.",
        "Hypothesis Testing or equivalent.",
        "Comfort with sampling variability, confidence intervals and basic regression.",
    ],
    "prerequisite_courses": ["statistics-fundamentals", "hypothesis-testing"],
    "outcomes": [
        "Randomise units to treatment and control in a way that matches a stated estimand",
        "Choose a blocking or factorial structure that removes nuisance variation or answers several questions at once",
        "Size an experiment from a declared effect, alpha, power and expected attrition",
        "Write a pre-registration and analysis plan that fixes outcomes, exclusions and comparisons before collection",
    ],
    "lesson_topics": [
        (
            "Randomisation",
            "Randomisation assigns experimental units to conditions by chance, so treatment and control groups differ only by the realised random draw and unmeasured confounders are balanced in expectation.",
            "Randomising at the customer level in an A/B test lets the difference in mean conversion estimate the average treatment effect for that population.",
            "Randomising at the wrong level, such as assigning by session when the treatment is applied to customers, breaks independence and understates the standard error.",
        ),
        (
            "Control groups",
            "A control group receives no treatment or an active comparator, providing the counterfactual against which the treated group's outcome is compared.",
            "An active control that matches current practice distinguishes the new intervention's incremental effect from the effect of simply being observed.",
            "A control that changes other conditions, such as different onboarding or measurement, confounds the treatment effect with those differences.",
        ),
        (
            "Blocking",
            "Blocking groups similar experimental units and randomises treatments within each block, so known nuisance variation is removed from treatment comparisons.",
            "Blocking by site or baseline severity in a clinical trial prevents an uneven site mix from masquerading as a treatment effect.",
            "Analysing a blocked design as if it were completely randomised ignores the block structure, inflating the residual variance and losing the precision the design was built to gain.",
        ),
        (
            "Factorial designs",
            "A factorial design crosses two or more factors so every combination of their levels is observed, allowing main effects and interactions to be estimated in one experiment.",
            "A two-by-two test of two recommendation algorithms and two message tones can reveal whether the best message depends on the algorithm.",
            "Interpreting a main effect in the presence of a strong interaction averages over conditions where the factor helps and conditions where it hurts.",
        ),
        (
            "Power and sample size",
            "Power is the probability of rejecting the null hypothesis when a specified true effect exists, and it determines the sample size needed to detect that effect reliably.",
            "An A/B test sized for a two-point lift in conversion with 80 percent power avoids a misleading null result that only reflects a short experiment.",
            "Plugging in an effect size from a small pilot as if it were known with certainty produces an optimistic sample size, because small pilots overstate effects that happened to look large.",
        ),
        (
            "Allocation ratios",
            "The allocation ratio fixes how many units enter each arm, trading per-arm precision against the cost or risk of the intervention.",
            "A two-to-one allocation to a promising treatment can provide more treated experience while retaining a control estimate, at the cost of a wider comparison interval than equal allocation.",
            "Changing an allocation ratio after looking at early results breaks the randomisation and biases the comparison, unlike a ratio declared in advance.",
        ),
        (
            "Blinding",
            "Blinding withholds treatment assignment from participants, assessors or analysts so their expectations cannot influence outcomes or measurements.",
            "Blinding the assessor who scores pain or image quality prevents knowledge of the arm from shifting borderline judgements in favour of the new treatment.",
            "Blinding only the analyst is insufficient when the participant's own expectations change the outcome being measured.",
        ),
        (
            "Pre-registration",
            "Pre-registration deposits the research question, design, primary outcome and analysis plan in a time-stamped record before data collection or inspection.",
            "Registering the primary metric and stopping rule before an A/B test makes clear whether the reported result was planned or chosen after peeking.",
            "A registration that lists several primary outcomes without priorities leaves room for selective reporting while appearing rigorous.",
        ),
        (
            "Validity threats",
            "Validity threats are specific ways a design can fail, including confounding, selection, attrition, measurement drift, spillovers and demand effects.",
            "Checking for differential attrition between arms in a retention experiment reveals whether the surviving samples are still comparable.",
            "Calling an experiment internally valid without checking whether the treatment could affect units assigned to control through interference misses a failure the randomisation cannot repair.",
        ),
        (
            "Analysis plans",
            "An analysis plan specifies the estimand, model, covariates, exclusions, missing-data handling, subgroup analyses and decision rule before outcomes are seen.",
            "Declaring a covariate-adjusted model and the handling of late conversions prevents a post-hoc model choice from manufacturing a significant result.",
            "Fitting many models and reporting the one that crosses significance inflates the false-positive rate despite a pre-registered outcome.",
        ),
    ],
    "references": [
        {"title": "NIST/SEMATECH e-Handbook: Design of Experiments", "url": "https://www.itl.nist.gov/div898/handbook/pri/pri.htm"},
        {"title": "Penn State STAT 503: Design of Experiments (free course notes)", "url": "https://online.stat.psu.edu/stat503/"},
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
    ],
    "capstone": {
        "title": "Design a randomised experiment",
        "brief": "Take a real product or operational decision and write a complete experimental design: unit and randomisation, arms and allocation, primary estimand and outcome, blocking or factorial structure where warranted, a power calculation with stated assumptions, blinding and contamination controls, and a pre-registered analysis plan.",
        "deliverables": [
            "A design document stating the estimand, randomisation procedure and allocation ratio",
            "A power calculation with the effect size, variability, alpha and attrition assumptions made explicit",
            "A pre-registration record and analysis plan fixing primary and secondary outcomes",
            "A simulated pilot that exercises the randomisation, attrition and analysis code",
        ],
        "rubric": [
            "The unit of randomisation matches the unit of treatment and analysis",
            "The power calculation states its effect size, variability, alpha and attrition assumptions",
            "Blocking, blinding and contamination controls are justified rather than boilerplate",
            "The analysis plan fixes exclusions, missing-data handling and the decision rule before collection",
        ],
    },
    "notebook_title": "Designing a randomised experiment",
}
