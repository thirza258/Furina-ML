"""Course 36: Advanced Experimental Analysis.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 36,
    "id": "advanced-experimental-analysis",
    "title": "Advanced Experimental Analysis",
    "level": "Advanced",
    "track": "Statistics",
    "description": (
        "Advanced experimental analysis designs and reads controlled experiments with the rigour that "
        "decisions require. The course covers sequential monitoring, power, clustered assignment, "
        "interference, variance reduction, missing outcomes and explicit decision rules."
    ),
    "prerequisites": [
        "Advanced Statistical Modeling and Causal Inference, or equivalents.",
        "Familiarity with hypothesis tests and confidence intervals.",
    ],
    "prerequisite_courses": ["causal-inference", "advanced-statistical-modeling"],
    "outcomes": [
        "Design experiments with adequate power and a pre-specified analysis plan",
        "Monitor experiments sequentially without inflating error",
        "Handle clustering, interference, multiple comparisons and missing outcomes",
        "Choose and justify a decision rule before seeing the data",
    ],
    "lesson_topics": [
        (
            "A/B testing",
            "An A/B test randomly assigns units to treatment and control and compares outcomes to estimate a causal effect under the randomisation design.",
            "It is the standard design for evaluating product, pricing and messaging changes with a measurable primary metric.",
            "Peeking repeatedly at the results and stopping when the difference becomes significant, which inflates false positives.",
        ),
        (
            "Sequential testing",
            "Sequential testing permits repeated looks at accumulating data while controlling error through group-sequential boundaries or always-valid confidence sequences.",
            "It is necessary when experiments are monitored continuously or stopped early for harm or success.",
            "Applying fixed-sample p-values at every interim look and treating the first crossing as valid evidence.",
        ),
        (
            "Alpha spending",
            "Alpha spending allocates the total type-I error across planned interim analyses using a pre-specified spending function of information fraction.",
            "It gives a principled schedule for interim looks in a trial or a long-running experiment.",
            "Choosing the spending function or the number of looks after seeing interim results.",
        ),
        (
            "Power analysis",
            "Power is the probability of rejecting the null for an effect of a stated size at a given alpha, sample size and outcome variance.",
            "It determines the sample size needed to detect the smallest effect worth acting on, not the effect the team hopes for.",
            "Plugging in an optimistic effect size and then under-powering the experiment without disclosing the assumption.",
        ),
        (
            "Heterogeneous effects",
            "Heterogeneous treatment effects mean the average effect conceals variation across units, which can be estimated with pre-specified subgroup interactions or causal-forest methods.",
            "It supports decisions about whether to launch for everyone or target a segment.",
            "Searching many subgroups after the fact and reporting the most favourable one without multiplicity control.",
        ),
        (
            "Cluster randomisation",
            "Cluster randomisation assigns groups rather than individuals, so analysis must occur at the cluster level or use cluster-robust variance to respect within-cluster dependence.",
            "It is used for classroom, store or region-level interventions and for policies that cannot be randomised per person.",
            "Analysing cluster-randomised data as if individuals were independent, which makes standard errors far too small.",
        ),
        (
            "Interference",
            "Interference occurs when one unit's treatment changes another unit's outcome, violating the no-interference assumption behind standard randomisation.",
            "Marketplace, social and vaccination experiments require designs that account for spillovers.",
            "Randomising individuals within a shared market and interpreting the estimate as if treatment were isolated.",
        ),
        (
            "Multiple comparisons",
            "Multiple comparisons inflate family-wise error, controlled by Bonferroni, Holm or false-discovery-rate procedures depending on the error criterion.",
            "Experiments with many metrics, variants and segments need a pre-specified correction or a clear separation of primary and exploratory outcomes.",
            "Declaring a secondary metric significant without correction and presenting it as a confirmed effect.",
        ),
        (
            "CUPED and variance reduction",
            "CUPED uses a pre-experiment covariate correlated with the outcome to remove predictable variance, reducing standard errors under an assumed linear relationship.",
            "It increases sensitivity for noisy revenue and engagement metrics without increasing sample size.",
            "Adjusting on a post-treatment covariate, which can remove part of the treatment effect and bias the estimate.",
        ),
        (
            "Missing outcomes",
            "Missing outcomes bias experimental estimates when missingness depends on treatment assignment or on the potential outcomes themselves.",
            "Attrition in long experiments requires reporting missingness by arm and sensitivity analysis under plausible mechanisms.",
            "Dropping units with missing outcomes and comparing the remaining groups as if they were still randomised.",
        ),
        (
            "Bayesian experiments",
            "A Bayesian experiment reports posterior distributions over effects under explicit priors and a stated loss or decision rule.",
            "It supports decisions where expected loss and the probability of harm matter more than a p-value.",
            "Quoting the posterior probability of superiority as if it were a p-value or using a flat prior that implies implausible effect sizes.",
        ),
        (
            "Decision rules",
            "A decision rule maps experimental evidence and costs to a launch decision and is specified before the data are observed.",
            "Launching only when the estimated effect exceeds a threshold and the probability of material loss is acceptable makes the trade-off explicit.",
            "Changing the threshold, the metric or the stopping rule after seeing the result.",
        ),
    ],
    "references": [
        {"title": "Evan Miller: A/B testing resources", "url": "https://www.evanmiller.org/ab-testing/"},
        {"title": "Microsoft Experimentation Platform publications", "url": "https://www.microsoft.com/en-us/research/group/experimentation-platform-exp/"},
        {"title": "Time-uniform confidence sequences (free preprint)", "url": "https://arxiv.org/abs/2102.05716"},
        {"title": "Causal Inference: The Mixtape (free online book)", "url": "https://mixtape.scunning.com/"},
    ],
    "capstone": {
        "title": "An experiment analysis plan and decision rule",
        "brief": (
            "Given a proposed product change, write the analysis plan before seeing data: randomisation unit, "
            "primary metric, power calculation, sequential monitoring, variance reduction and multiplicity. "
            "Then apply it to a provided dataset and issue a decision."
        ),
        "deliverables": [
            "A pre-registered analysis plan with estimand and metrics",
            "A power and minimum detectable effect calculation",
            "A sequential monitoring and multiplicity plan",
            "An analysis notebook and a decision memo applying the rule",
        ],
        "rubric": [
            "Power uses the smallest effect worth acting on",
            "Monitoring and multiplicity are specified in advance",
            "Variance reduction uses pre-treatment covariates only",
            "The decision follows the rule even when the result is inconvenient",
        ],
    },
    "notebook_title": "Experiments that support decisions",
}
