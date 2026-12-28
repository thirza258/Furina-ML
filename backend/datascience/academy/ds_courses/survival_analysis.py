"""Course 30: Survival Analysis.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 30,
    "id": "survival-analysis",
    "title": "Survival Analysis",
    "level": "Advanced",
    "track": "Statistics",
    "description": (
        "Survival analysis models the time until an event when observation is incomplete and censoring is "
        "common. The course covers non-parametric curves, hazard models, competing risks and recurrent events, "
        "and how to report them for decisions."
    ),
    "prerequisites": [
        "Advanced Statistical Modeling or equivalent.",
        "Basic probability and comfort with hazard and density concepts.",
    ],
    "prerequisite_courses": ["advanced-statistical-modeling", "probability-fundamentals"],
    "outcomes": [
        "Build and interpret Kaplan-Meier curves with appropriate risk tables",
        "Fit and check Cox models, including the proportional hazards assumption",
        "Handle competing risks and recurrent events without collapsing them into naive survival",
        "Report survival estimates and hazards for a decision audience",
    ],
    "lesson_topics": [
        (
            "Time-to-event data",
            "Time-to-event data pair a duration with an event indicator, so each observation records either when the event occurred or how long the unit was followed without it.",
            "Churn, equipment failure and patient outcomes all require methods that respect the timing of events.",
            "Running ordinary regression on duration and ignoring the selection and skew that event timing creates.",
        ),
        (
            "Censoring",
            "Right censoring means the event has not occurred by the end of observation, so the likelihood contribution is the probability of surviving beyond the censoring time.",
            "Studies that end before every participant experiences the event rely on censoring-aware estimation.",
            "Dropping censored observations, which removes the healthiest or longest-lasting units and biases survival upward.",
        ),
        (
            "Kaplan-Meier estimator",
            "The Kaplan-Meier estimator multiplies conditional survival probabilities at each event time, yielding a step function whose variance is given by Greenwood's formula.",
            "It produces unadjusted survival curves and medians for groups in a clinical or reliability study.",
            "Reporting survival at a time when very few units remain at risk without showing the number at risk.",
        ),
        (
            "Hazard functions",
            "The hazard is the instantaneous rate of the event among units still at risk, and it integrates to the cumulative hazard that determines survival through S(t) = exp(−H(t)).",
            "Hazards describe how the force of failure changes with time and underpin Cox and parametric survival models.",
            "Interpreting a hazard as a probability or a hazard ratio as the proportion of the group that experiences the event.",
        ),
        (
            "Log-rank test",
            "The log-rank test compares observed with expected event counts across groups under the null hypothesis of equal hazard functions.",
            "It provides an unadjusted comparison of survival curves before any covariate adjustment.",
            "Using the log-rank test when hazards cross, because the test has little power against a difference that reverses direction.",
        ),
        (
            "Cox regression",
            "Cox regression estimates covariate effects on the log hazard under a proportional hazards model while leaving the baseline hazard unspecified.",
            "It gives adjusted hazard ratios and is the default regression model for censored time-to-event outcomes.",
            "Reporting hazard ratios as risk ratios or as effects on the average survival time, which they do not estimate.",
        ),
        (
            "Proportional hazards",
            "Proportional hazards requires the hazard ratio between any two covariate profiles to be constant over time, which can be checked with Schoenfeld residuals and log-log survival plots.",
            "It is a testable assumption of Cox models and determines whether a single hazard ratio is meaningful.",
            "Ignoring a clear violation and reporting one hazard ratio that averages effects pointing in opposite directions.",
        ),
        (
            "Competing risks",
            "Competing risks arise when another event prevents the event of interest, so cause-specific hazards and the cumulative incidence function answer different questions.",
            "Estimating the chance of discharge when death is a competing event requires cumulative incidence, not one minus survival.",
            "Using one minus the Kaplan-Meier curve as the probability of the event of interest in the presence of competing risks.",
        ),
        (
            "Recurrent events",
            "Recurrent-event data contain multiple event times per unit, so models must account for within-unit dependence through frailty terms, clustering or counting-process formulations.",
            "Readmissions, repairs and repeated failures are analysed with recurrent-event methods rather than as independent rows.",
            "Treating repeated events from the same unit as independent observations, which understates uncertainty.",
        ),
        (
            "Reporting survival analyses",
            "A complete survival report states the estimand, follow-up window, censoring rules, curves with at-risk tables and adjusted estimates with confidence intervals.",
            "It lets a clinician or engineer judge both the size of the effect and how much follow-up supports it.",
            "Reporting a median survival time without disclosing that it was never reached within the follow-up period.",
        ),
    ],
    "references": [
        {"title": "lifelines documentation", "url": "https://lifelines.readthedocs.io/en/latest/"},
        {"title": "R survival package documentation", "url": "https://cran.r-project.org/package=survival"},
        {"title": "scikit-survival user guide", "url": "https://scikit-survival.readthedocs.io/en/stable/"},
        {"title": "Survival analysis in R tutorial (free)", "url": "https://www.emilyzabor.com/tutorials/survival_analysis_in_r_tutorial.html"},
    ],
    "capstone": {
        "title": "Survival analysis for a real cohort",
        "brief": (
            "Analyse a public time-to-event dataset with Kaplan-Meier curves, a Cox model and a check of "
            "proportional hazards. Where a competing event exists, report cumulative incidence and explain "
            "how the estimand changes."
        ),
        "deliverables": [
            "A risk-table-backed survival curve",
            "An adjusted Cox model with hazard ratios and intervals",
            "A proportional hazards diagnostic",
            "A results section that states the estimand and follow-up limits",
        ],
        "rubric": [
            "Censoring is handled and described correctly",
            "The hazard ratio is not presented as a risk ratio",
            "Proportional hazards is tested and interpreted",
            "Competing risks or recurrence are handled when present",
        ],
    },
    "notebook_title": "Time-to-event analysis",
}
