"""Course 41: High-Dimensional Statistics.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 41,
    "id": "high-dimensional-statistics",
    "title": "High-Dimensional Statistics",
    "level": "Expert",
    "track": "Research",
    "description": (
        "Estimation and inference when the number of features is comparable to or larger than the sample size. "
        "The course develops sparsity-based regression, regularised covariance and principal-component theory, "
        "multiplicity control and debiased inference, with emphasis on the design conditions each guarantee "
        "requires."
    ),
    "prerequisites": [
        "Mathematical statistics, linear algebra and regression.",
        "Probability at the level of concentration inequalities.",
        "Programming for simulation of high-dimensional estimators.",
    ],
    "prerequisite_courses": [
        "statistical-learning-theory",
        "advanced-statistical-modeling",
        "probability-fundamentals",
    ],
    "outcomes": [
        "Explain why dimensionality changes minimax rates and estimator behaviour",
        "Derive and implement l1 and group-penalised estimators",
        "Control false discovery rates in large-scale testing",
        "Construct valid post-selection confidence intervals under stated conditions",
    ],
    "lesson_topics": [
        (
            "Curse of dimensionality",
            "For Lipschitz functions on [0,1]^d, the minimax mean squared error of nonparametric regression is of order n^{-2/(2+d)}, so the sample size needed for a fixed error grows exponentially in d.",
            "It explains why local methods such as k-nearest neighbours and kernel regression lose to parametric or structured models as the feature count rises.",
            "The curse is a worst-case statement over a function class, and data concentrated near a low-dimensional manifold can evade it.",
        ),
        (
            "Sparse estimation",
            "A coefficient vector is s-sparse when at most s coordinates are nonzero, and sparse estimation assumes the target is well approximated by such vectors, with error controlled over an l1 or l0 ball rather than by dimension.",
            "It underpins variable selection and compressed sensing when p exceeds n but only a few features carry signal.",
            "Sparsity is a property of the parameter in a chosen basis, and coefficients can be sparse under one scaling or feature representation and dense under another.",
        ),
        (
            "LASSO",
            "The LASSO solves min (1/(2n))||y − Xβ||² + λ||β||₁, a convex problem whose kink at zero produces exact zeros and whose support recovers sparsity under restricted-eigenvalue and irrepresentable conditions.",
            "It estimates and selects simultaneously in high-dimensional regression, with λ usually chosen by cross-validation.",
            "The LASSO selects at most n variables when p > n and is not selection-consistent under strong feature correlation, so it is not a universal variable-selection oracle.",
        ),
        (
            "Elastic net",
            "The elastic net adds an l1 penalty and a squared l2 penalty, α||β||₁ + (1−α)||β||²/2, stabilising selection among correlated features and inducing a grouping effect absent from the pure LASSO.",
            "It is used in genomics and text where predictors arrive in correlated blocks and the LASSO picks one member arbitrarily.",
            "The elastic net does not remove the at-most-n-selected limitation unless the l1 weight is reduced, and α must be tuned jointly with λ.",
        ),
        (
            "Group lasso",
            "The group lasso penalises Σ_g ||β_g||₂, so whole groups of coefficients are set to zero together, and the penalty is convex when the groups form a partition of the coordinates.",
            "It selects entire categorical variables, interaction blocks or biological pathways rather than individual dummy columns.",
            "Overlapping groups break the simplicity of the penalty and require a different algorithm, and standardising within groups changes the effective penalisation.",
        ),
        (
            "Debiasing",
            "The de-biased LASSO adds a correction based on an approximate inverse of the Gram matrix to an l1-penalised estimate, yielding asymptotically normal coordinates and valid confidence intervals under sparsity and design conditions.",
            "It permits inference on individual coefficients after high-dimensional selection, as when a policy variable's effect is reported alongside many controls.",
            "The correction uses an estimated precision matrix, and the intervals are invalid when the design is too correlated for the required conditions to hold.",
        ),
        (
            "Covariance estimation",
            "In high dimensions the sample covariance is singular when p > n and ill-conditioned even when p < n, so estimation requires shrinkage, factor structure or sparsity assumptions on the inverse covariance.",
            "Ledoit-Wolf shrinkage and the graphical lasso are used in portfolio construction and gene-network estimation where the covariance must be inverted.",
            "Inverting a nearly singular sample covariance amplifies estimation error, and a sparse inverse covariance does not imply a sparse covariance.",
        ),
        (
            "Principal component theory",
            "Principal components are eigenvectors of the covariance matrix ordered by eigenvalue and maximise projected variance, but in high dimensions sample eigenvalues at the extremes are biased and top eigenvectors can be inconsistent unless signal strength exceeds the noise bulk.",
            "PCA is used for dimension reduction and denoising, and the number of components should be chosen with the Marchenko-Pastur distribution in mind.",
            "Choosing components by a scree plot in p > n data can retain pure noise directions, because the largest sample eigenvalues of null data are still large.",
        ),
        (
            "Multiple testing",
            "Testing m hypotheses inflates the family-wise error rate to 1 − (1 − α)^m under independence, so control requires adjusted thresholds such as Bonferroni or resampling-based maxima.",
            "Genome-wide association and experiments with many metrics need multiplicity control before any single significant result is believed.",
            "Bonferroni is valid but conservative under positive dependence, while failing to adjust guarantees false discoveries in large screens.",
        ),
        (
            "False discovery rate",
            "The false discovery rate is the expected proportion of false discoveries among rejections, and the Benjamini-Hochberg procedure controls it at level q for independent or positively dependent p-values by rejecting the largest k with p_(k) ≤ kq/m.",
            "It is the standard error criterion in genomics and large-scale screening, where trading a few false positives for power is acceptable.",
            "BH does not control FDR for arbitrary dependence or for data-adaptive testing schemes, so its guarantee cannot be assumed without checking the conditions.",
        ),
        (
            "Knockoffs",
            "The model-X knockoff filter constructs synthetic variables that mimic the features' correlation structure but are conditionally independent of the response, then applies a symmetric statistic and a threshold that controls FDR under a known feature distribution.",
            "It gives finite-sample FDR control for variable selection without p-values or a prespecified model.",
            "Knockoffs require the covariate distribution to be known or accurately estimated, and poor synthetic variables destroy the exchangeability on which the guarantee rests.",
        ),
        (
            "High-dimensional inference",
            "High-dimensional inference targets low-dimensional functionals such as a single coefficient or treatment effect while p grows with or exceeds n, requiring debiasing, sample splitting or orthogonality to remove regularisation bias.",
            "It attaches confidence intervals to selected features in genomics, economics and imaging, where naive post-selection intervals are invalid.",
            "Reporting an interval for the largest estimated coefficient without adjusting for selection is a winner's-curse error, not valid inference.",
        ),
    ],
    "references": [
        {"title": "Statistical Learning with Sparsity (free book)", "url": "https://hastie.su.domains/StatLearnSparsity/"},
        {"title": "High-dimensional statistics course materials (Martin Wainwright)", "url": "https://www.stat.berkeley.edu/~wainwrig/"},
        {"title": "statsmodels multiple-testing documentation (Benjamini-Hochberg and alternatives)", "url": "https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html"},
        {"title": "Panning for gold: model-X knockoffs (free arXiv paper)", "url": "https://arxiv.org/abs/1610.02351"},
    ],
    "capstone": {
        "title": "Selection and inference under p > n",
        "brief": "Simulate a sparse high-dimensional regression, compare LASSO, elastic net and group lasso across correlation structures, and evaluate whether de-biased intervals and knockoff selection retain their nominal guarantees.",
        "deliverables": [
            "A simulation design covering sparse, correlated and grouped signals",
            "Support-recovery and prediction metrics for each estimator",
            "Coverage and FDR diagnostics for the inference procedures",
            "A written account of which conditions failed in each regime",
        ],
        "rubric": [
            "The data-generating process is fully specified",
            "Metrics match the inferential target of each method",
            "Failure regimes are identified rather than averaged away",
            "Conclusions stay within what the simulation supports",
        ],
    },
    "notebook_title": "High-dimensional estimation",
}
