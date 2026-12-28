"""Course 40: Nonparametric Statistics.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 40,
    "id": "nonparametric-statistics",
    "title": "Nonparametric Statistics",
    "level": "Expert",
    "track": "Research",
    "description": (
        "Inference that avoids committing to a finite-dimensional parametric family: kernel smoothing, "
        "splines and rank-based and resampling methods. The course emphasises rates, bandwidth and penalty "
        "selection, the limits of the bootstrap, and the semiparametric efficiency bound that tells you what "
        "flexibility costs."
    ),
    "prerequisites": [
        "Probability and mathematical statistics at graduate level.",
        "Calculus, linear algebra and regression.",
        "Programming for simulation and resampling.",
    ],
    "prerequisite_courses": [
        "probability-fundamentals",
        "statistics-fundamentals",
        "advanced-statistical-modeling",
    ],
    "outcomes": [
        "Derive bias and variance rates for kernel density and regression estimators",
        "Select bandwidths and smoothing penalties with defensible criteria",
        "Explain when the bootstrap and permutation tests are valid",
        "Construct and interpret semiparametric efficient estimators",
    ],
    "lesson_topics": [
        (
            "Kernel density estimation",
            "A kernel density estimator is f̂_h(x) = (1/(nh)) Σ K((x − X_i)/h), a smooth mixture of kernels centred at the observations whose bias is O(h²) and variance O(1/(nh)) under smoothness and a second-order kernel.",
            "It visualises and compares distributions without a parametric family, revealing bimodality or skew that histograms obscure.",
            "KDE is not consistent for discrete or bounded data without a boundary correction, and choosing h by visual appeal invites over- or undersmoothing.",
        ),
        (
            "Bandwidth selection",
            "The bandwidth controls the bias-variance trade-off, with the asymptotic mean integrated squared error optimal h proportional to n^{-1/5} for a second-order kernel and a density with finite roughness.",
            "Plug-in rules, least-squares cross-validation and smoothed bootstrap choose h in practice, and the selected value belongs in the reported result.",
            "The normal-reference rule oversmooths skewed or multimodal densities precisely where the nonparametric analysis was meant to detect structure.",
        ),
        (
            "Kernel regression",
            "Nadaraya-Watson kernel regression estimates m(x) = E[Y|X=x] as Σ K((x−X_i)/h)Y_i / Σ K((x−X_i)/h), with bias O(h²) and variance O(1/(nh)) under regularity conditions.",
            "It provides a smooth exploratory curve where a global parametric form is not credible, such as dose-response or environmental exposure relationships.",
            "Kernel regression has large bias at the covariate boundary because the one-sided kernel is asymmetric, so local-linear or boundary-corrected estimators are needed there.",
        ),
        (
            "Splines",
            "A spline is a piecewise polynomial of degree d with continuity constraints at knots, represented in a B-spline basis whose coefficients are estimated by least squares.",
            "Natural cubic splines model smooth nonlinear effects in regression and generalised additive models while keeping the fitted curve interpretable.",
            "Knot count and placement change the fit substantially, and knots placed without regard to sparse regions produce unstable extrapolation.",
        ),
        (
            "Penalised splines",
            "Penalised splines minimise least squares plus a roughness penalty λ∫(f'')², shrinking coefficients toward smoothness and giving an effective degrees of freedom equal to the trace of the smoother matrix.",
            "P-splines and thin-plate splines underlie generalised additive models, with λ chosen by restricted maximum likelihood or cross-validation.",
            "Treating λ as fixed without accounting for its selection underestimates uncertainty, and the number of basis functions is not the effective degrees of freedom.",
        ),
        (
            "Bootstrap refinements",
            "The bootstrap approximates a statistic's sampling distribution by resampling the empirical distribution, and refinements such as BCa and the studentised bootstrap improve coverage over the percentile method.",
            "Refined intervals are used for smooth functionals such as correlations and regression coefficients where asymptotic normality arrives slowly.",
            "The bootstrap fails for non-smooth functionals such as the maximum or for dependent data resampled as if independent.",
        ),
        (
            "Permutation inference",
            "A permutation test computes the null distribution of a statistic by randomly reassigning treatment labels, and it is exact when observations are exchangeable under the null.",
            "It gives finite-sample valid p-values for randomised experiments and association tests where distributional assumptions are doubtful.",
            "Permuting labels in an observational study with confounding does not test the causal null, and stratified designs require permutation within blocks.",
        ),
        (
            "Rank methods",
            "Rank methods replace observations by their ranks, producing tests such as Wilcoxon and Mann-Whitney that are valid under weak assumptions and sensitive to location shifts or stochastic dominance.",
            "They are used for small samples, ordinal outcomes and heavy-tailed data where means and t-tests are unstable.",
            "Mann-Whitney is not a test of medians unless the distributions have the same shape, and describing it as one misstates the null hypothesis.",
        ),
        (
            "Robust estimators",
            "A robust estimator has bounded influence and a high breakdown point, so a small fraction of arbitrary contamination cannot move it arbitrarily far, as with the median and Huber's M-estimator.",
            "Robust regression is used when outliers reflect measurement error or heavy tails and deleting them would be unjustified.",
            "Robustness to outliers does not imply robustness to model misspecification or dependence, and robust estimators need sandwich standard errors.",
        ),
        (
            "Semiparametric efficiency",
            "A semiparametric estimator is efficient when it attains the semiparametric efficiency bound, the smallest asymptotic variance among regular estimators under a model that leaves the nuisance function unspecified.",
            "Inverse probability weighting, doubly robust estimators and efficient-influence-function estimators are built to reach this bound under correct nuisance specification.",
            "Efficiency is asymptotic and model-conditional, and an efficient estimator can be badly biased in small samples or under nuisance misspecification.",
        ),
    ],
    "references": [
        {"title": "The Elements of Statistical Learning, chapters 5-6 (free PDF)", "url": "https://hastie.su.domains/ElemStatLearn/"},
        {"title": "SciPy statistical functions documentation", "url": "https://docs.scipy.org/doc/scipy/reference/stats.html"},
        {"title": "statsmodels nonparametric documentation", "url": "https://www.statsmodels.org/stable/nonparametric.html"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
    ],
    "capstone": {
        "title": "A smoothing study",
        "brief": "Estimate a nonlinear relationship with kernel regression and penalised splines, select smoothing parameters by cross-validation, and quantify how bandwidth and penalty choice change pointwise uncertainty and boundary behaviour.",
        "deliverables": [
            "A simulation comparing estimator bias, variance and coverage",
            "A real-data analysis with two smoothing methods",
            "Pointwise confidence bands and a boundary diagnostic",
            "A justification of the selected smoothing parameters",
        ],
        "rubric": [
            "Rates or bias-variance trade-offs are derived, not only cited",
            "Selection criteria are described and applied consistently",
            "Uncertainty accounts for smoothing-parameter selection",
            "Boundary and extrapolation limitations are explicit",
        ],
    },
    "notebook_title": "Smoothing and resampling",
}
