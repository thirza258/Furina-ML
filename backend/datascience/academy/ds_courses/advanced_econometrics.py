"""Course 42: Advanced Econometrics.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 42,
    "id": "advanced-econometrics",
    "title": "Advanced Econometrics",
    "level": "Expert",
    "track": "Research",
    "description": (
        "Panel and time-series methods for observational economic data, built around identification rather than "
        "fit: fixed and random effects, dynamic panels, instrumental variables and GMM, cointegration, structural "
        "breaks and cluster-robust inference. The course treats replication and specification robustness as part "
        "of the method."
    ),
    "prerequisites": [
        "Regression and statistical inference.",
        "Causal Inference or equivalent identification training.",
        "Matrix algebra and comfort with asymptotic arguments.",
    ],
    "prerequisite_courses": [
        "statistical-inference",
        "causal-inference",
        "advanced-statistical-modeling",
        "time-series-analysis",
    ],
    "outcomes": [
        "Choose between fixed, random and dynamic panel estimators with justification",
        "Diagnose weak instruments and invalid overidentifying restrictions",
        "Test for cointegration and structural breaks before modelling",
        "Report econometric results with appropriate clustered inference and replication materials",
    ],
    "lesson_topics": [
        (
            "Panel data",
            "Panel data observe N units over T periods, and the modelling choice is whether unobserved heterogeneity α_i is fixed (possibly correlated with regressors) or random (independent), which changes the estimator and its interpretation.",
            "Panels are used for firm productivity, country growth and individual labour outcomes where repeated observations identify within-unit change.",
            "Pooling a panel without unit effects assumes no unobserved heterogeneity, and the coefficients then mix within- and between-unit variation.",
        ),
        (
            "Fixed effects",
            "The fixed-effects estimator demeans each unit over time and identifies β from within-unit variation, eliminating any time-invariant confounder at the cost of discarding between-unit variation and consuming N degrees of freedom.",
            "It is the default for causal claims from panels when selection operates through time-invariant characteristics.",
            "Fixed effects do not control for time-varying confounders, and adding unit effects can amplify attenuation from measurement error in the regressor.",
        ),
        (
            "Random effects",
            "The random-effects estimator is a weighted average of within and between variation, efficient when α_i is uncorrelated with the regressors, and the Hausman test compares it with fixed effects to assess that assumption.",
            "It is used when unit effects are plausibly draws from a distribution independent of covariates, as in some education and health panels.",
            "Choosing random effects for efficiency without testing or arguing for orthogonality produces inconsistent estimates when the assumption fails.",
        ),
        (
            "Endogeneity",
            "Endogeneity means a regressor is correlated with the error term through omitted variables, simultaneity or measurement error, and it biases OLS in a direction determined by the sign of that covariance.",
            "Prices and quantities, programme participation and firm investment are classic endogenous regressors requiring an identification strategy.",
            "Adding controls mechanically does not solve endogeneity when the controls are themselves endogenous or when the unobserved confounder is the mechanism of interest.",
        ),
        (
            "Instrumental variables in econometrics",
            "Two-stage least squares projects the endogenous regressor on instruments and uses fitted values, and it is consistent when instruments are relevant and exogenous, with weak instruments producing biased, non-normal inference.",
            "It is used for returns to schooling, demand estimation and policy evaluation with randomised eligibility or institutional variation.",
            "A first-stage F above ten does not guarantee strong identification with many instruments, and the statistic must be read alongside the instrument count.",
        ),
        (
            "Generalised method of moments",
            "GMM estimates parameters by minimising a quadratic form in sample moment conditions, g_n(θ)'W g_n(θ), and is efficient when W is the inverse moment covariance and the model is overidentified.",
            "It unifies IV, panel and dynamic models, and the Hansen J-test assesses overidentifying restrictions.",
            "The J-test has low power against many alternatives and can reject because of heteroskedasticity or a poor weighting matrix, not only invalid instruments.",
        ),
        (
            "Dynamic panels",
            "A dynamic panel includes a lagged dependent variable correlated with the fixed effect, so within estimation is biased for short T, and Arellano-Bond or system GMM use lags as instruments under no second-order serial correlation and valid instrument conditions.",
            "It is used for adjustment dynamics in firm investment, employment and consumption panels.",
            "Too many instruments relative to N weakens the Hansen test and overfits the endogenous variation, so instrument count must be limited and reported.",
        ),
        (
            "Time-series econometrics",
            "Time-series econometrics models dependence over time through stationarity, autocorrelation and lag structure, and regression requires attention to trends, serial correlation and integration order.",
            "It is used for forecasting, policy response and testing relationships among macroeconomic variables.",
            "Regressing one trending series on another yields a spurious relationship with high R² and significant t-statistics even when the series are independent random walks.",
        ),
        (
            "Cointegration",
            "Two I(1) series are cointegrated when a linear combination of them is stationary, implying a long-run equilibrium and permitting valid level regression; Engle-Granger and Johansen procedures test for it.",
            "It is used for long-run relationships such as consumption and income, or exchange rates and prices.",
            "Cointegration is a property of the system rather than a single pair, and a rejected test does not establish that the estimated vector is unique or stable.",
        ),
        (
            "Structural breaks",
            "A structural break is a change in the data-generating parameters at an unknown date, and Chow, Quandt-Andrews and Bai-Perron procedures locate breaks and distinguish them from smooth drift.",
            "It prevents estimating one model across a policy regime change, financial crisis or measurement change.",
            "Testing for a break after inspecting the data without adjusting for the search inflates the rejection rate, and ignoring a break biases forecasts.",
        ),
        (
            "Clustered standard errors",
            "Clustered standard errors allow error correlation within clusters, computing variance from cluster sums and requiring the number of clusters to be large relative to the number of parameters.",
            "They are used in difference-in-differences, panel and policy designs where treatment varies at a group level.",
            "Clustering at the treatment level with few clusters downward-biases standard errors, so wild-cluster bootstrap or randomisation inference is needed.",
        ),
        (
            "Replication in econometrics",
            "Replication means reproducing a published estimate from the original data and code, then checking whether it survives reasonable specification and inference choices, including the specifications that were not reported.",
            "It audits published effects and separates robust findings from artefacts of a particular sample or specification.",
            "A numerical replication of one table does not establish robustness, because the original specification may itself depend on fragile choices.",
        ),
    ],
    "ethical_note": (
        "Econometric estimates can inform policy affecting incomes, health and liberties; report identification "
        "assumptions, uncertainty and sample limits, and never present a model output as a value-neutral "
        "justification for a decision that harms people."
    ),
    "references": [
        {"title": "Econometrics (Bruce Hansen, free textbook)", "url": "https://www.ssc.wisc.edu/~bhansen/econometrics/"},
        {"title": "Introduction to Econometrics with R (free online book)", "url": "https://www.econometrics-with-r.org/"},
        {"title": "Causal Inference: The Mixtape (free online book)", "url": "https://mixtape.scunning.com/"},
        {"title": "Mostly Harmless Econometrics: supplementary materials", "url": "https://www.mostlyharmlesseconometrics.com/"},
    ],
    "capstone": {
        "title": "A panel replication and stress test",
        "brief": "Replicate a published panel estimate from an accessible replication package, then test its sensitivity to unit effects, clustering level, instrument set and break dates, reporting the full range of estimates rather than a single preferred specification.",
        "deliverables": [
            "A replication log with data and software provenance",
            "The original estimate reproduced to numerical tolerance",
            "A specification curve across defensible modelling choices",
            "An inference audit covering clustering and weak instruments",
        ],
        "rubric": [
            "The replication is faithful before it is extended",
            "Modelling choices are justified ex ante",
            "The specification curve is complete, not selective",
            "Ethical and policy implications are discussed cautiously",
        ],
    },
    "notebook_title": "Panel and time-series econometrics",
}
