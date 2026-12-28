"""Course 28: Causal Inference.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 28,
    "id": "causal-inference",
    "title": "Causal Inference",
    "level": "Advanced",
    "track": "Statistics",
    "description": (
        "Causal inference is the discipline of separating association from the effect of an intervention, "
        "using explicit assumptions and designs that can be defended. This course builds from potential "
        "outcomes and DAGs through weighting, matching, instruments and difference-in-differences to the "
        "writing of causal claims."
    ),
    "prerequisites": [
        "Advanced Statistical Modeling or equivalent.",
        "Basic study-design vocabulary such as treatment, control and outcome.",
    ],
    "prerequisite_courses": ["advanced-statistical-modeling", "statistics-fundamentals"],
    "outcomes": [
        "Define causal estimands in potential-outcome terms and encode assumptions in a DAG",
        "Derive adjustment sets and choose among regression, weighting, matching and design-based estimators",
        "Assess sensitivity to unmeasured confounding and design violations",
        "Write causal claims whose strength matches the identification strategy",
    ],
    "lesson_topics": [
        (
            "Potential outcomes",
            "Each unit has a potential outcome under every treatment level, the causal effect is a contrast between those potential outcomes, and at most one is observed for each unit.",
            "Defining the estimand in potential-outcome terms before choosing an estimator keeps the analysis tied to a real comparison.",
            "Defining the effect as a regression coefficient without stating which potential-outcome contrast, population and treatment levels it represents.",
        ),
        (
            "Directed acyclic graphs",
            "A directed acyclic graph encodes assumed causal relationships among variables, and its d-separation rules determine which conditional independencies follow from those assumptions.",
            "Drawing the graph before analysis makes assumptions explicit and identifies candidate adjustment sets.",
            "Drawing arrows in the direction that matches how variables were measured rather than the direction of the hypothesised causal process.",
        ),
        (
            "Confounding",
            "Confounding occurs when a variable causes both treatment and outcome, creating an association that would persist even if treatment had no effect.",
            "Identifying baseline severity, age or motivation as confounders determines which variables must be adjusted for.",
            "Calling every variable correlated with the outcome a confounder and adjusting for variables that are consequences of treatment.",
        ),
        (
            "Adjustment sets",
            "An adjustment set is a set of variables that, when conditioned on, blocks every non-causal path between treatment and outcome in the assumed graph.",
            "The back-door criterion turns the graph into a concrete list of covariates to include in a regression, matching or weighting design.",
            "Adjusting for a collider or for a variable affected by treatment, which opens a spurious path or removes part of the effect.",
        ),
        (
            "Regression adjustment",
            "Regression adjustment models the outcome conditional on treatment and covariates, then averages the predicted contrast over a target population under the model's functional form.",
            "It estimates adjusted effects when the outcome model is plausible and covariate overlap is adequate.",
            "Reporting a treatment coefficient as the average effect when the model is misspecified or effects vary substantially across covariate values.",
        ),
        (
            "Propensity scores",
            "The propensity score is the probability of receiving treatment conditional on observed covariates, and conditioning on it balances covariate distributions between treated and control groups.",
            "It summarises many covariates into one balancing score for matching, stratification or weighting.",
            "Interpreting propensity-score coefficients as causal effects or using the score as a prediction of who benefits.",
        ),
        (
            "Weighting",
            "Inverse probability weighting reweights treated and control units by the inverse of their treatment probability to estimate a population-level effect.",
            "It is used with many covariates and strong imbalance, and it makes the target population explicit.",
            "Keeping extreme weights that let a handful of units dominate the estimate instead of stabilising or trimming them.",
        ),
        (
            "Matching",
            "Matching pairs treated units with control units that have similar covariate values, and the resulting estimand depends on the matching ratio, replacement rule and caliper.",
            "It is used at the design stage before outcome analysis so that balance can be assessed without seeing effects.",
            "Matching on variables measured after treatment started, which can remove part of the causal effect or introduce selection.",
        ),
        (
            "Instrumental variables",
            "An instrument affects treatment, affects the outcome only through treatment, and is unconfounded with the outcome, identifying a local average treatment effect for compliers under monotonicity.",
            "Lotteries, policy thresholds and distance-based instruments are used when treatment cannot be randomised directly.",
            "Defending an instrument because it predicts treatment while failing to argue the exclusion restriction.",
        ),
        (
            "Difference-in-differences",
            "Difference-in-differences compares the change in outcomes over time between treated and control groups, identifying an effect under the parallel-trends assumption.",
            "It evaluates policies introduced at a known time when a credible comparison group exists.",
            "Applying the design when pre-treatment trends already diverge or when treatment timing responds to anticipated outcomes.",
        ),
        (
            "Sensitivity analysis",
            "Sensitivity analysis quantifies how far a causal conclusion would move under plausible violations of its identifying assumptions, such as unmeasured confounding.",
            "An E-value or bias bound tells a reader how strong a hidden confounder would have to be to overturn the result.",
            "Running sensitivity analysis only after criticism and choosing the scenario that makes the result look most robust.",
        ),
        (
            "Writing causal claims",
            "A causal claim should name the estimand, population, treatment contrast and identifying assumptions, and separate what the design identifies from what the model assumes.",
            "This discipline produces abstracts and executive summaries that cannot be read as stronger than the evidence.",
            "Writing that one variable causes another on the basis of an associational model with no identification strategy.",
        ),
    ],
    "references": [
        {"title": "Causal Inference: What If (free book)", "url": "https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/"},
        {"title": "Causal Inference: The Mixtape (free online book)", "url": "https://mixtape.scunning.com/"},
        {"title": "DoWhy documentation", "url": "https://www.pywhy.org/dowhy/"},
        {"title": "The State of Applied Econometrics: Causality and Policy Evaluation (free preprint)", "url": "https://arxiv.org/abs/1607.00699"},
    ],
    "capstone": {
        "title": "A causal effect with an explicit identification strategy",
        "brief": (
            "Estimate the effect of a policy or programme using observational data. Draw the DAG, name the "
            "estimand and target population, estimate with two methods, and report a sensitivity analysis for "
            "unmeasured confounding."
        ),
        "deliverables": [
            "A DAG and a written identification argument",
            "Two estimates with confidence intervals and a balance table",
            "A sensitivity analysis quantifying robustness",
            "A results memo with claims calibrated to the design",
        ],
        "rubric": [
            "The estimand and target population are explicit",
            "The adjustment set follows from the graph",
            "Estimates are compared, not just reported",
            "Causal language matches the identification strategy",
        ],
    },
    "ethical_note": (
        "Causal claims can justify interventions and allocate blame, so they carry responsibility beyond "
        "statistical error. Observational causal estimates rest on untestable assumptions, and reporting them "
        "without those assumptions can lead to policies that punish individuals for conditions the analysis "
        "never identified."
    ),
    "notebook_title": "Identification in observational data",
}
