"""Course 25: Advanced Statistical Modeling.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 25,
    "id": "advanced-statistical-modeling",
    "title": "Advanced Statistical Modeling",
    "level": "Advanced",
    "track": "Statistics",
    "description": (
        "Generalised linear models extend linear regression to binary, count and other non-Gaussian "
        "outcomes by naming a response distribution and a link function. This course covers the theory "
        "that makes those models work, the diagnostics that reveal when they do not, and the reporting "
        "habits that keep a model honest."
    ),
    "prerequisites": [
        "Comfort with linear regression, matrix notation and hypothesis tests.",
        "Python or R at the level of the programming courses.",
    ],
    "prerequisite_courses": ["statistics-fundamentals", "probability-fundamentals"],
    "outcomes": [
        "Specify a GLM with an appropriate response distribution and link for binary, count and continuous outcomes",
        "Check mean-variance assumptions, overdispersion and influence before trusting standard errors",
        "Interpret coefficients and interactions on the link scale and back-transform them correctly",
        "Compare competing models with a criterion chosen before the analysis and report results transparently",
    ],
    "lesson_topics": [
        (
            "Generalized linear models",
            "A generalized linear model specifies an exponential-family response distribution, a linear predictor, and a link function that maps the conditional mean to that predictor.",
            "It lets counts, proportions and skewed positive outcomes be modelled with the same fitting machinery as linear regression.",
            "Fitting a Gaussian model to bounded or count data and then interpreting predictions that fall outside the possible range.",
        ),
        (
            "Exponential families",
            "An exponential family writes the density as exp((yθ − b(θ))/φ + c(y, φ)), so the mean and variance follow from derivatives of b and the canonical link falls out of θ.",
            "Recognising the family tells you which link is canonical, which variance function is implied, and whether quasi-likelihood is the only available route.",
            "Assuming every response distribution belongs to an exponential family and that a quasi-likelihood model supplies a genuine likelihood for model comparison.",
        ),
        (
            "Link functions",
            "A link function maps the conditional mean to the linear predictor and must be monotone and differentiable on the mean's range, with the canonical link inherited from the exponential family.",
            "Logit, log and identity links make coefficients interpretable as odds ratios, rate ratios and additive differences respectively.",
            "Back-transforming a coefficient from a log link as an additive effect instead of a multiplicative ratio.",
        ),
        (
            "Logistic regression",
            "Logistic regression models the log odds of a binary outcome as a linear function of covariates, so exp(β) is an odds ratio conditional on the other covariates and the sampling design.",
            "It is used for case-control designs, risk scoring and any binary decision where calibrated probabilities matter.",
            "Interpreting an odds ratio as a risk ratio when the outcome is common and the two diverge substantially.",
        ),
        (
            "Count models",
            "Poisson regression assumes the conditional variance equals the conditional mean, while negative binomial regression adds a dispersion parameter for counts that are more variable.",
            "Event counts per unit of exposure are modelled with an offset so that rates rather than raw counts are compared.",
            "Omitting the exposure offset and thereby comparing counts from units observed for very different lengths of time.",
        ),
        (
            "Model assumptions",
            "GLM inference assumes independent observations, a correctly specified mean-variance relationship, and a linear predictor on the link scale, plus the absence of influential outliers.",
            "Checking these assumptions before quoting standard errors prevents a confident but invalid inference.",
            "Checking only the normality of residuals when the real failure is a misspecified variance function or omitted curvature.",
        ),
        (
            "GLM diagnostics",
            "GLM diagnostics combine Pearson and deviance residuals, leverage and influence measures, and simulation-based calibration to detect lack of fit and influential observations.",
            "Binned residual plots are the standard check for binary and count models, where raw residuals are discrete and hard to read.",
            "Reading raw residuals from a binary model as if they followed a continuous Gaussian pattern.",
        ),
        (
            "Overdispersion",
            "Overdispersion is variance greater than the Poisson or binomial assumption implies, which leaves point estimates roughly consistent but makes standard errors too small.",
            "Quasi-Poisson, negative binomial or observation-level random effects restore valid inference when counts vary more than expected.",
            "Using a dispersion correction to paper over dependent observations that actually require a clustered or multilevel model.",
        ),
        (
            "Interaction terms",
            "An interaction means the effect of one predictor on the link scale depends on the level of another predictor, represented by a product term and interpreted relative to the coding of both variables.",
            "Interaction terms test whether a treatment effect differs by subgroup while keeping the main effects in the model.",
            "Reading a main-effect coefficient as an average effect when an interaction is present and the variables are not centred.",
        ),
        (
            "Model comparison",
            "Nested GLMs can be compared with likelihood-ratio tests, while non-nested or predictive comparisons use AIC, BIC, or out-of-sample deviance with a criterion stated in advance.",
            "Comparing covariance structures, link functions or count models requires the same response, the same observations and a declared criterion.",
            "Comparing AIC values across models fitted to different response transformations or different subsets of the data.",
        ),
        (
            "Regularisation",
            "Penalised likelihood adds a penalty to the log-likelihood, shrinking coefficients to trade a little bias for a larger reduction in variance.",
            "Ridge and lasso are used when predictors are many and correlated, with penalty strength chosen by cross-validation inside the training data.",
            "Choosing the penalty and reporting performance on the same held-out data, or penalising the intercept by default.",
        ),
        (
            "Reporting a model honestly",
            "Honest model reporting states the estimand, the model and link, the fitting procedure, the assumptions checked, and the uncertainty, including analyses tried and discarded.",
            "A methods paragraph written this way lets a reader reproduce the analysis and judge which conclusions the design supports.",
            "Presenting only the final model after stepwise selection without disclosing the selection or accounting for it in inference.",
        ),
    ],
    "references": [
        {"title": "statsmodels generalized linear models documentation", "url": "https://www.statsmodels.org/stable/glm.html"},
        {"title": "Penn State STAT 504: Analysis of Discrete Data (free course notes)", "url": "https://online.stat.psu.edu/stat504/"},
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "R glm function reference", "url": "https://stat.ethz.ch/R-manual/R-devel/library/stats/html/glm.html"},
    ],
    "capstone": {
        "title": "A defensible GLM for a real outcome",
        "brief": (
            "Pick a binary, count or skewed positive outcome, state the estimand, and fit two plausible GLMs. "
            "Compare them on a criterion fixed in advance, check dispersion and influence, and write a results "
            "section that separates what the model estimates from what it assumes."
        ),
        "deliverables": [
            "A pre-analysis note naming the outcome, estimand, link and comparison criterion",
            "Fitted models with dispersion, residual and influence diagnostics",
            "A coefficient table with confidence intervals and correct back-transformations",
            "A one-page results section with limitations and a sensitivity check",
        ],
        "rubric": [
            "The response distribution and link are justified, not defaulted",
            "Overdispersion and influence are checked and addressed",
            "Coefficients are interpreted on the correct scale",
            "The conclusion does not exceed what the diagnostics support",
        ],
    },
    "notebook_title": "Generalised linear models in practice",
}
