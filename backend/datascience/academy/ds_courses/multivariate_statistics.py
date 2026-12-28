"""Course 27: Multivariate Statistics.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 27,
    "id": "multivariate-statistics",
    "title": "Multivariate Statistics",
    "level": "Advanced",
    "track": "Statistics",
    "description": (
        "Multivariate statistics studies several correlated measurements per unit rather than analysing "
        "each column in isolation. The course covers covariance structure, dimension reduction, group "
        "comparison and classification, and the interpretation limits of each."
    ),
    "prerequisites": [
        "Advanced Statistical Modeling or equivalent.",
        "Linear algebra at the level of matrix multiplication and eigenvalues.",
    ],
    "prerequisite_courses": ["advanced-statistical-modeling"],
    "outcomes": [
        "Describe multivariate data through covariance structure and correlation geometry",
        "Choose and validate dimension-reduction, group-comparison and classification methods",
        "Interpret loadings, canonical variates and cluster solutions without overclaiming",
        "Recognise when multivariate output is descriptive rather than inferential",
    ],
    "lesson_topics": [
        (
            "Multivariate data",
            "Multivariate data record several correlated variables on each unit, so the unit of analysis, the joint distribution and the pattern of missingness govern what can be estimated.",
            "Customer profiles, questionnaire batteries and repeated measurements all require methods that treat variables jointly.",
            "Running a separate univariate analysis for each variable and reporting the collection as if it were a multivariate conclusion.",
        ),
        (
            "Covariance structure",
            "The covariance matrix contains variances on its diagonal and pairwise covariances off it, and its eigenvalues determine how well-conditioned multivariate calculations are.",
            "Inspecting the correlation matrix and condition number before PCA, factor analysis or discriminant analysis prevents unstable results.",
            "Inverting a near-singular covariance matrix without checking its condition number or dropping redundant variables.",
        ),
        (
            "Principal components analysis",
            "Principal components analysis finds orthogonal linear combinations of the observed variables that maximise explained variance, which are not necessarily the directions that separate groups.",
            "It reduces dimension, diagnoses collinearity and produces scores for exploration when variables are measured on comparable scales.",
            "Choosing components by the eigenvalue-greater-than-one rule on unscaled variables or in a sample too small for the correlations to be stable.",
        ),
        (
            "Factor analysis",
            "Factor analysis models each observed variable as a linear function of a smaller number of latent factors plus independent errors, and the factors are identified only up to rotation and sign.",
            "It is used to measure a latent construct from a battery of questionnaire items and to assess convergent structure.",
            "Interpreting one rotation of the factors as the unique true structure without checking alternative rotations or split-sample stability.",
        ),
        (
            "MANOVA",
            "MANOVA tests whether mean vectors differ across groups under multivariate normality and a common covariance matrix, using a statistic based on between- and within-group covariance.",
            "It compares several correlated outcomes across treatment arms while controlling the family-wise error rate.",
            "Following a significant MANOVA with univariate tests and treating their p-values as if no multiplicity remained.",
        ),
        (
            "Canonical correlation",
            "Canonical correlation finds pairs of linear combinations, one from each variable set, that maximise their sample correlation, with later pairs constrained to be orthogonal.",
            "It relates a battery of cognitive measures to a set of imaging measures when both sides are multidimensional.",
            "Interpreting the first canonical variate as a causal pathway rather than as a fitted linear combination that may not replicate.",
        ),
        (
            "Discriminant analysis",
            "Linear discriminant analysis assumes class-conditional multivariate normality with a shared covariance matrix and classifies units by posterior probability.",
            "It works well for classification with few classes, roughly balanced priors and more observations than variables.",
            "Using linear discriminant analysis when classes have very different covariance matrices, where quadratic discriminant analysis or a regularised method is required.",
        ),
        (
            "Clustering",
            "Clustering partitions units by similarity without observed labels, and each algorithm encodes a different notion of cluster shape, scale and noise.",
            "It supports exploratory segmentation and hypothesis generation before any confirmatory test.",
            "Presenting a k-means partition as a discovered natural grouping rather than one solution under one algorithm and one choice of k.",
        ),
        (
            "Distance metrics",
            "A distance metric is non-negative, symmetric and satisfies the triangle inequality, while a dissimilarity only needs to order pairs.",
            "Mahalanobis distance accounts for correlation and scale, making it suitable for multivariate outlier screening.",
            "Computing Euclidean distance on raw variables whose units differ, so the largest-variance column dominates the result.",
        ),
        (
            "Dimension selection",
            "Dimension selection balances explained variance against model complexity using criteria such as parallel analysis, cross-validated reconstruction error or information criteria.",
            "Deciding how many components or factors to retain before interpreting loadings prevents reading noise as structure.",
            "Retaining components until an arbitrary 80% variance threshold without considering sample size or the intended use.",
        ),
        (
            "Interpretation",
            "Interpreting a multivariate solution means attaching domain meaning to loadings, scores or canonical variates while acknowledging rotation, sign and sampling indeterminacy.",
            "Naming a factor from its highest-loading variables and checking that the name survives a split-sample refit keeps interpretation honest.",
            "Naming a factor after a single variable with a modest loading while ignoring larger cross-loadings on other factors.",
        ),
        (
            "Common misuse",
            "Multivariate methods are descriptive unless their sampling assumptions and pre-specified hypotheses support inference, and post-hoc naming of components inflates apparent structure.",
            "Separating exploratory dimension reduction from confirmatory hypothesis tests keeps each claim at its proper strength.",
            "Reporting p-values for components or clusters that were selected after inspecting the same data.",
        ),
    ],
    "references": [
        {"title": "An Introduction to Statistical Learning (free PDF)", "url": "https://www.statlearning.com/"},
        {"title": "scikit-learn decomposition documentation", "url": "https://scikit-learn.org/stable/modules/decomposition.html"},
        {"title": "statsmodels multivariate statistics documentation", "url": "https://www.statsmodels.org/stable/multivariate.html"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
    ],
    "capstone": {
        "title": "Structure in a multivariate dataset",
        "brief": (
            "Analyse a multivariate dataset with PCA or factor analysis, then compare group means or build a "
            "classifier where the design supports it. Validate dimension choice on a holdout or split sample "
            "and interpret only structure that survives."
        ),
        "deliverables": [
            "A correlation and conditioning assessment",
            "A dimension-selection justification with a stability check",
            "Loadings or discriminant results with interpretation",
            "A short report separating exploratory structure from inference",
        ],
        "rubric": [
            "Variables are scaled and missingness is handled before reduction",
            "Dimension selection uses a stated criterion with uncertainty",
            "Interpretation accounts for rotation and sign",
            "No confirmatory claim is made from a post-hoc solution",
        ],
    },
    "notebook_title": "The shape of multivariate data",
}
