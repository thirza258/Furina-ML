"""Course 39: Advanced Causal Inference.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 39,
    "id": "causal-inference-advanced",
    "title": "Advanced Causal Inference",
    "level": "Expert",
    "track": "Research",
    "description": (
        "Identification and estimation of causal effects in designs where randomisation is absent or partial. "
        "The course develops instrumental variables, regression discontinuity, difference-in-differences, "
        "synthetic control and longitudinal g-methods, then examines double robustness, sensitivity analysis "
        "and the use of machine learning for nuisance functions."
    ),
    "prerequisites": [
        "Statistical inference, regression and experimental design.",
        "Comfort with potential outcomes and conditional independence arguments.",
        "Programming sufficient to implement estimators from a paper.",
    ],
    "prerequisite_courses": [
        "statistical-inference",
        "experimental-design",
        "advanced-statistical-modeling",
        "causal-inference",
    ],
    "outcomes": [
        "State identifying assumptions for each quasi-experimental design",
        "Derive and estimate LATE, RD, DiD and synthetic-control effects",
        "Diagnose positivity, overlap and manipulation failures",
        "Report causal estimates with sensitivity analysis and honest uncertainty",
    ],
    "lesson_topics": [
        (
            "Instrumental variables",
            "An instrument Z identifies the effect of treatment D on outcome Y if Z affects D, affects Y only through D (exclusion) and is independent of unmeasured confounders (exchangeability), with the effect identified for compliers.",
            "Randomised encouragement, lottery assignment and distance-to-clinic instruments are used when treatment cannot be randomised directly.",
            "A strong first stage does not validate exclusion, and an instrument acting on the outcome through another channel biases the estimate however large the sample.",
        ),
        (
            "Local average treatment effects",
            "The local average treatment effect is the average effect for compliers, units whose treatment responds to the instrument, identified under monotonicity and estimated by the Wald ratio of intention-to-treat effects.",
            "LATE is the appropriate estimand when an encouragement changes treatment for a subset, such as a training voucher that some eligible people decline.",
            "Reporting LATE as the population average treatment effect overstates external validity, because always-takers, never-takers and defiers are excluded by construction.",
        ),
        (
            "Regression discontinuity",
            "Regression discontinuity identifies a treatment effect at a cutoff c by comparing outcomes just above and below c, assuming potential outcomes are continuous in the running variable at c.",
            "It is used for scholarship thresholds, regulatory cutoffs and age-based eligibility, where treatment changes deterministically at a known score.",
            "Manipulation of the running variable around the cutoff, detectable by a density test, invalidates the comparison and can produce a large spurious jump.",
        ),
        (
            "Difference-in-differences",
            "Difference-in-differences estimates the effect as the change for treated units minus the change for untreated units, identified under parallel trends in the absence of treatment.",
            "It is widely used for policy evaluation, including staggered adoption designs observed before and after an intervention.",
            "With staggered adoption and heterogeneous effects, two-way fixed effects is a weighted average that can assign negative weights to treated units, so event-study and modern estimators are needed.",
        ),
        (
            "Synthetic control",
            "Synthetic control builds a weighted combination of untreated donor units matching the treated unit's pre-treatment outcomes and predictors, then uses the post-treatment gap as the effect estimate.",
            "It suits a single treated unit such as a city, state or country, where a credible comparison must be constructed rather than assumed.",
            "A good pre-treatment fit does not validate the design if donors are affected by spillovers or if the post-treatment window is too short to separate signal from noise.",
        ),
        (
            "Mediation",
            "Mediation decomposes a total effect into an indirect effect through a mediator M and a direct effect, requiring cross-world assumptions such as no exposure-induced mediator-outcome confounding.",
            "It asks whether a programme works through a mechanism, such as whether job-search support raises employment via interview practice.",
            "Controlling for a post-treatment mediator in an ordinary regression does not estimate the natural indirect effect and can introduce collider bias when mediator-outcome confounders exist.",
        ),
        (
            "Time-varying treatments",
            "Time-varying treatment effects require handling confounders that are themselves affected by prior treatment, a structure addressed by marginal structural models with inverse probability weights or by g-methods.",
            "It arises in clinical sequences where a drug alters a biomarker that both predicts the outcome and influences later dosing.",
            "Standard regression adjustment for a time-varying confounder can block part of the treatment effect and induce bias, because the confounder lies on the causal pathway.",
        ),
        (
            "Double robustness",
            "An estimator is doubly robust when it is consistent if either the treatment model or the outcome model is correctly specified, though not necessarily when both are wrong.",
            "Targeted maximum likelihood and augmented inverse probability weighting combine both models when neither the propensity nor the outcome regression is fully trusted.",
            "Double robustness is asymptotic, and with extreme propensity scores the estimator can be unstable even when one model is correct, so overlap diagnostics remain necessary.",
        ),
        (
            "Sensitivity analysis",
            "Sensitivity analysis quantifies how strong an unmeasured confounder must be to change a conclusion, using bias formulas, Rosenbaum bounds or E-values that report the association needed to explain away an effect.",
            "An E-value translates an observed risk ratio into the confounder associations required to nullify it, giving readers a scale for judging robustness.",
            "Reporting only the estimate under no unmeasured confounding, without sensitivity analysis, hides how fragile the causal claim may be.",
        ),
        (
            "Identification failures",
            "Identification fails when distinct data-generating processes imply the same distribution of observables, so no estimator can distinguish causal effects without additional assumptions.",
            "Positivity violations, deterministic treatment rules and latent confounding can all produce non-identification, and the analyst should state which assumption restores it.",
            "A statistically significant association in a large sample can coexist with non-identification, because precision addresses sampling error, not the missing counterfactual.",
        ),
        (
            "Machine learning for causal effects",
            "Machine learning can estimate nuisance functions such as propensity scores and outcome regressions flexibly, while cross-fitting and orthogonal scores preserve valid inference for a low-dimensional causal parameter.",
            "Double machine learning and causal forests estimate heterogeneous effects under nonlinearity, and orthogonalisation stops regularisation bias from contaminating the target estimate.",
            "Plugging a heavily regularised prediction into a naive effect formula without cross-fitting biases the estimate and gives confidence intervals with incorrect coverage.",
        ),
        (
            "Research reporting",
            "Causal research reporting states the estimand, identifying assumptions, estimator, sample restrictions and sensitivity results, and separates confirmatory from exploratory analyses.",
            "A complete report lets readers judge whether the assumptions are plausible for the study population and whether the estimate answers the stated policy question.",
            "Presenting only specifications that produced significant results, without a specification curve, turns a report into a selection of favourable estimates.",
        ),
    ],
    "references": [
        {"title": "Causal Inference: What If (Hernán and Robins, free book)", "url": "https://miguelhernan.org/whatifbook/"},
        {"title": "Causal Inference: The Mixtape (free online book)", "url": "https://mixtape.scunning.com/"},
        {"title": "Double/debiased machine learning (Chernozhukov et al., free arXiv paper)", "url": "https://arxiv.org/abs/1608.00060"},
        {"title": "Causal Inference for the Brave and True (free online book)", "url": "https://matheusfacure.github.io/python-causality-handbook/landing-page.html"},
    ],
    "capstone": {
        "title": "A quasi-experimental policy evaluation",
        "brief": "Evaluate a real policy or programme using two identification strategies, state the assumptions each requires, test the observable implications, and report whether the estimates agree and what an unmeasured confounder would need to do to overturn the conclusion.",
        "deliverables": [
            "A written identification argument with a causal graph",
            "Two estimators with diagnostics for their assumptions",
            "Placebo, pre-trend or density tests as appropriate",
            "A sensitivity analysis and a limitations section",
        ],
        "rubric": [
            "The estimand and identifying assumptions are explicit",
            "Diagnostics test the assumptions rather than decorate the report",
            "Disagreement between designs is investigated, not hidden",
            "Sensitivity analysis is quantitative and interpretable",
        ],
    },
    "notebook_title": "Quasi-experimental designs",
}
