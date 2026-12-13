"""Course specs 25-36: the advanced level.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.
"""

from __future__ import annotations

SPECS = [
    {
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
    },
    {
        "number": 26,
        "id": "bayesian-statistics",
        "title": "Bayesian Statistics",
        "level": "Advanced",
        "track": "Statistics",
        "description": (
            "Bayesian statistics treats probability as a coherent degree of belief and updates it with data "
            "through Bayes' theorem. This course develops the workflow from prior to posterior to predictive "
            "check, with attention to hierarchical structure and honest communication of assumptions."
        ),
        "prerequisites": [
            "Advanced Statistical Modeling or equivalent.",
            "Familiarity with Bayes' theorem and common probability distributions.",
        ],
        "prerequisite_courses": ["advanced-statistical-modeling", "probability-fundamentals"],
        "outcomes": [
            "Specify a generative model with a likelihood and priors on the parameter scale",
            "Derive or compute posterior summaries and credible intervals for common models",
            "Run posterior predictive checks and prior sensitivity analysis",
            "Report Bayesian results with the assumptions and decision rule made explicit",
        ],
        "lesson_topics": [
            (
                "Probability as belief",
                "In the Bayesian interpretation, probability is a coherent degree of belief conditional on information, updated by Bayes' rule rather than defined as a long-run frequency.",
                "It gives a direct statement of uncertainty about a one-off quantity such as the effect of a launch that has not yet happened.",
                "Calling a posterior probability the probability that the hypothesis is true without stating the model, prior and loss that make the number meaningful.",
            ),
            (
                "Priors",
                "A prior distribution encodes beliefs about a parameter before seeing the data and must be specified on the same scale as the parameter being estimated.",
                "Weakly informative priors stabilise estimates in small samples or when a logistic model separates, without dominating the likelihood.",
                "Placing a flat prior on a probability or log-odds scale and assuming it is uninformative on every transformed scale.",
            ),
            (
                "Likelihood",
                "The likelihood is the probability or density of the observed data viewed as a function of the parameters, and on its own it is not a probability distribution over those parameters.",
                "It carries the information the data provide under the model and is the shared ingredient of frequentist and Bayesian inference.",
                "Treating the likelihood of a parameter value as the probability that the parameter equals that value.",
            ),
            (
                "Conjugate models",
                "A conjugate prior belongs to a family that is closed under the update, so the posterior stays in the same family with parameters updated by simple rules.",
                "Beta-binomial and normal-normal models give closed-form posteriors that are useful for checking samplers and for teaching the update.",
                "Choosing conjugacy first and accepting a prior that contradicts substantive knowledge because the algebra is convenient.",
            ),
            (
                "Posterior summaries",
                "Posterior summaries such as the mean, median, mode and quantiles each answer a different question, and under skew or multimodality they can disagree sharply.",
                "A median and an 89% interval usually communicate a skewed rate parameter better than a mean and standard deviation.",
                "Reporting only the posterior mean for a bimodal posterior and hiding that the parameter has two plausible regions.",
            ),
            (
                "Credible intervals",
                "An equal-tailed 95% credible interval runs from the 2.5th to the 97.5th posterior quantile, while a highest-density interval is the shortest interval holding 95% posterior probability.",
                "Credible intervals communicate parameter uncertainty directly under the stated prior and model.",
                "Describing a credible interval as if it guaranteed 95% frequentist coverage, which it does not by construction.",
            ),
            (
                "Predictive distributions",
                "The posterior predictive distribution integrates the likelihood for a new observation over the posterior, whereas the prior predictive integrates over the prior before any data are seen.",
                "Forecasts and model checks should use the posterior predictive distribution when the decision concerns future observations rather than the mean parameter.",
                "Quoting uncertainty for the conditional mean when the decision concerns an individual future observation, which has much wider predictive spread.",
            ),
            (
                "Model checking",
                "Bayesian model checking compares observed summaries with their posterior predictive distribution, and a well-calibrated model leaves the observed summary in a typical region of that distribution.",
                "Checking zeros, extreme counts and dispersion catches misspecification that posterior estimates alone cannot reveal.",
                "Concluding a model fits because the sampler converged, when convergence says nothing about whether the model describes the data.",
            ),
            (
                "Prior sensitivity",
                "Prior sensitivity analysis refits the model under a range of substantively plausible priors and reports how the posterior and the decision change.",
                "It is essential when data are sparse, when the prior is informative, or when a conclusion is close to a decision threshold.",
                "Testing only implausibly broad priors and declaring robustness because the posterior barely moves for reasons unrelated to the defensible prior range.",
            ),
            (
                "Hierarchical models",
                "A hierarchical model gives group-level parameters a common population distribution, so estimates are partially pooled toward the population mean by an amount that depends on within-group information.",
                "It improves estimates for hospitals, schools or stores with small samples and supports borrowing strength across groups.",
                "Treating partial pooling as automatic and failing to check that groups are exchangeable enough for a shared distribution to be meaningful.",
            ),
            (
                "Bayes factors and their limits",
                "A Bayes factor is the ratio of marginal likelihoods for two models, and each marginal likelihood averages the likelihood over that model's prior, so the result depends on priors over parameters.",
                "It is a defensible comparison when models are simple and their priors are chosen deliberately.",
                "Using an arbitrarily vague prior on a complex model, which spreads its marginal likelihood and biases the Bayes factor toward the simpler model.",
            ),
            (
                "Communicating Bayesian results",
                "Clear Bayesian reporting states the model, priors, sampler diagnostics, posterior summaries and the probability or expected loss relevant to the decision.",
                "A decision-maker can act on a posterior probability of harm or an expected loss without translating between statistical paradigms.",
                "Presenting a posterior probability as objective while omitting the priors and modelling choices that produced it.",
            ),
        ],
        "references": [
            {"title": "Bayesian Data Analysis, 3rd edition (free PDF)", "url": "https://www.stat.columbia.edu/~gelman/book/"},
            {"title": "Stan Reference Manual", "url": "https://mc-stan.org/docs/reference-manual/"},
            {"title": "PyMC documentation", "url": "https://www.pymc.io/projects/docs/en/stable/"},
            {"title": "A Conceptual Introduction to Hamiltonian Monte Carlo (free preprint)", "url": "https://arxiv.org/abs/1701.02434"},
        ],
        "capstone": {
            "title": "Bayesian analysis with a prior sensitivity report",
            "brief": (
                "Reanalyse a public dataset with a Bayesian model, state priors on the parameter scale, check "
                "sampler convergence and posterior predictive fit, and compare conclusions under at least three "
                "defensible priors."
            ),
            "deliverables": [
                "Model code with priors and likelihood documented",
                "Convergence diagnostics and posterior predictive checks",
                "Posterior summaries and intervals for the decision-relevant quantities",
                "A prior sensitivity table showing how conclusions move",
            ],
            "rubric": [
                "Priors are justified on the estimation scale",
                "Convergence and predictive checks are reported, not assumed",
                "Sensitivity covers a defensible range, not only vague alternatives",
                "The report separates posterior evidence from the decision rule",
            ],
        },
        "notebook_title": "From prior to posterior",
    },
    {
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
    },
    {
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
    },
    {
        "number": 29,
        "id": "advanced-time-series",
        "title": "Advanced Time Series",
        "level": "Advanced",
        "track": "Statistics",
        "description": (
            "Advanced time series covers the models used for autocorrelated, seasonal and multivariate series, "
            "from ARIMA and VAR to GARCH and state-space methods. The emphasis is on forecast uncertainty, "
            "evaluation on out-of-sample data, and the assumptions that make each model appropriate."
        ),
        "prerequisites": [
            "Advanced Statistical Modeling or equivalent.",
            "Comfort with autocorrelation, stationarity and lagged variables.",
        ],
        "prerequisite_courses": ["advanced-statistical-modeling"],
        "outcomes": [
            "Specify and diagnose ARIMA, SARIMA, VAR and state-space models",
            "Test for cointegration, structural breaks and conditional volatility",
            "Evaluate forecasts out of sample with proper scoring rules and calibrated intervals",
            "Reconcile forecasts across hierarchical levels and combine models defensibly",
        ],
        "lesson_topics": [
            (
                "ARIMA models",
                "An ARIMA(p,d,q) model combines p autoregressive terms, q moving-average terms and d differences to represent a series whose differenced form is stationary.",
                "It is a workhorse for short-horizon forecasting of a single series with autocorrelation and trend.",
                "Differencing an already stationary series and inducing an overdifferenced, non-invertible moving-average structure.",
            ),
            (
                "SARIMA models",
                "A SARIMA model adds seasonal autoregressive, differencing and moving-average terms at a specified period to the non-seasonal ARIMA structure.",
                "It handles monthly, quarterly or weekly series with recurring seasonal patterns that persist across years.",
                "Setting the seasonal period from the calendar rather than the sampling frequency, such as using 12 for weekly data.",
            ),
            (
                "Vector autoregressions",
                "A vector autoregression models each series as a linear function of its own lags and the lags of every other series in the system.",
                "It captures dynamic feedback among a small set of interacting series such as prices, demand and inventory.",
                "Interpreting individual VAR coefficients as effects rather than using impulse responses, forecasts or Granger-causality tests.",
            ),
            (
                "Cointegration",
                "Two or more integrated series are cointegrated when a linear combination of them is stationary, implying a stable long-run relationship despite individually wandering levels.",
                "It justifies an error-correction model for paired prices or for consumption and income.",
                "Regressing one integrated series on another without a cointegration test and reporting the resulting spurious relationship.",
            ),
            (
                "GARCH models",
                "GARCH models the conditional variance of a series as a function of past squared shocks and past conditional variances, producing volatility clustering.",
                "It is used in financial risk and any series where the mean is stable but the variance changes over time.",
                "Fitting GARCH to a series with an unmodelled trend or strong mean dynamics, so the volatility model absorbs the mean misspecification.",
            ),
            (
                "State-space models",
                "A state-space model represents an observed series as a measurement of a latent state that evolves according to a transition equation.",
                "It decomposes trend, seasonality and noise and handles missing observations and nowcasting naturally.",
                "Fixing variance parameters at arbitrary constants instead of estimating or profiling them, which distorts the extracted components.",
            ),
            (
                "Kalman filtering",
                "The Kalman filter recursively updates the distribution of a latent state from its prior and the latest observation, and it is exact under linear dynamics and Gaussian errors.",
                "It supports online tracking, signal extraction and forecasting with partial or noisy observations.",
                "Applying a linear-Gaussian filter to a process with regime switches or nonlinear dynamics and treating the output as exact.",
            ),
            (
                "Structural breaks",
                "A structural break is a change in one or more parameters of the data-generating process at an unknown date, which invalidates pooling across the break.",
                "Break tests guide whether to shorten the estimation window, add a regressor or model regimes explicitly.",
                "Fitting one model across a break and interpreting the average relationship as though it were stable throughout.",
            ),
            (
                "Spectral intuition",
                "The spectral density decomposes the variance of a stationary series across frequencies, with peaks identifying periodic components and a slowly decaying spectrum indicating persistence.",
                "It helps detect seasonality and business-cycle components before committing to a parametric model.",
                "Reading a spectral peak from a short, detrended or windowed series as a genuine cycle without checking resolution and leakage.",
            ),
            (
                "Hierarchical forecasting",
                "Hierarchical forecasting produces forecasts at several aggregation levels and reconciles them so that the levels add up consistently.",
                "Retail planning needs store, region and national forecasts that agree rather than contradictory totals.",
                "Forecasting each level independently and publishing totals that do not equal the sum of their components.",
            ),
            (
                "Forecast combination",
                "Combining forecasts from several models reduces expected error when their errors are not perfectly correlated and no single model dominates at every horizon.",
                "Simple averages or estimated weights often beat selecting one model, especially across horizons and series.",
                "Estimating combination weights on the same observations used to report forecast accuracy.",
            ),
            (
                "Uncertainty and evaluation",
                "Forecast uncertainty is summarised by a predictive distribution whose calibration and sharpness are assessed out of sample with proper scoring rules such as CRPS.",
                "Rolling-origin evaluation and interval coverage reveal whether a model is useful beyond its point forecasts.",
                "Evaluating on a single train-test split and reporting only a point-error metric that rewards a biased but precise forecast.",
            ),
        ],
        "references": [
            {"title": "Forecasting: Principles and Practice, 3rd edition (free online)", "url": "https://otexts.com/fpp3/"},
            {"title": "statsmodels time series analysis documentation", "url": "https://www.statsmodels.org/stable/tsa.html"},
            {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
            {"title": "CRAN Time Series Analysis task view", "url": "https://cran.r-project.org/web/views/TimeSeries.html"},
        ],
        "capstone": {
            "title": "Forecast a real series with honest uncertainty",
            "brief": (
                "Forecast a public time series over a rolling origin, comparing a seasonal ARIMA, a state-space or "
                "exponential-smoothing benchmark and a combination. Report interval calibration and check for "
                "structural breaks before pooling history."
            ),
            "deliverables": [
                "Exploratory plots and stationarity or break diagnostics",
                "Model specifications and rolling-origin forecast code",
                "Point and interval accuracy with a proper scoring rule",
                "A forecast memo with assumptions and failure modes",
            ],
            "rubric": [
                "Model order and differencing follow diagnostics",
                "Evaluation is genuinely out of sample across origins",
                "Intervals are assessed for calibration",
                "Breaks and regime changes are discussed",
            ],
        },
        "notebook_title": "Forecasting with uncertainty",
    },
    {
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
    },
    {
        "number": 31,
        "id": "geospatial-data-science",
        "title": "Geospatial Data Science",
        "level": "Advanced",
        "track": "Domain analytics",
        "description": (
            "Geospatial data science analyses observations that have location, where proximity, boundaries and "
            "coordinate systems change what a statistic means. The course covers spatial data structures, "
            "autocorrelation, point patterns, areal models and the ethical handling of location data."
        ),
        "prerequisites": [
            "Advanced Statistical Modeling or equivalent.",
            "Familiarity with tabular joins and basic cartography helps.",
        ],
        "prerequisite_courses": ["advanced-statistical-modeling", "statistics-fundamentals"],
        "outcomes": [
            "Choose coordinate reference systems and spatial data structures appropriate to a question",
            "Perform spatial joins, build weights matrices and test spatial autocorrelation",
            "Fit and interpret areal and point-process models with appropriate diagnostics",
            "Communicate spatial results without ecological or privacy overreach",
        ],
        "lesson_topics": [
            (
                "Coordinate systems",
                "A coordinate reference system combines a geographic or projected coordinate basis with a datum, and metric distances require projection to suitable units.",
                "Choosing a projected CRS appropriate to the study region makes buffers, distances and areas meaningful.",
                "Computing Euclidean distance from longitude and latitude in degrees and interpreting it as a real distance.",
            ),
            (
                "Spatial data structures",
                "Vector data represent points, lines and polygons with attributes, while raster data represent a grid of cells with a geotransform, resolution and extent.",
                "Boundaries and events are stored as vector layers, while elevation and temperature surfaces are stored as rasters.",
                "Combining rasters with different resolutions or extents without aligning and resampling them first.",
            ),
            (
                "Spatial joins",
                "A spatial join matches features from two layers using a topological predicate such as intersects or within, and its result depends on the predicate and the shared CRS.",
                "It attaches census or district attributes to points and computes how many events fall inside each polygon.",
                "Joining two layers before confirming they share a datum and have valid geometries, which silently drops or duplicates features.",
            ),
            (
                "Spatial weights",
                "A spatial weights matrix encodes which units are neighbours and with what relative influence under a chosen definition such as contiguity, distance band or k-nearest neighbours.",
                "Row-standardised contiguity weights are the usual input to spatial autocorrelation tests and areal models.",
                "Using raw inverse-distance weights in a region of highly unequal unit sizes without checking that the result is not driven by geometry.",
            ),
            (
                "Spatial autocorrelation",
                "Spatial autocorrelation is the dependence of a variable on itself across locations, measured by statistics such as Moran's I under a specified weights matrix and null hypothesis.",
                "It tests whether residuals or rates cluster spatially beyond what the chosen weights imply.",
                "Interpreting Moran's I for rates from very different population sizes without accounting for variance instability.",
            ),
            (
                "Point patterns",
                "Point pattern analysis tests whether event locations are clustered, random or regular relative to a null process, often using Ripley's K function or nearest-neighbour distances.",
                "It screens disease clusters, crime incidents and facility locations for spatial structure.",
                "Ignoring the study boundary, which makes edge events appear isolated and biases the estimated clustering.",
            ),
            (
                "Spatial interpolation",
                "Spatial interpolation predicts values at unsampled locations, and kriging in particular requires a fitted variogram and assumptions of stationarity or trend.",
                "It produces continuous environmental surfaces from sparse monitoring stations with quantified prediction variance.",
                "Applying ordinary kriging across a strong trend that violates the assumed stationarity and reporting the surface as measured fact.",
            ),
            (
                "Areal data",
                "Areal data are counts or rates attached to polygons, and their models must account for unequal within-area precision and spatial dependence.",
                "Disease mapping and regional indicators require models that shrink unstable small-area rates.",
                "Treating a rate from a tiny population as equally reliable as a rate from a large population.",
            ),
            (
                "Geospatial visualization",
                "A map encodes location with a projection, scale, classification scheme and symbol system, each of which can amplify or suppress apparent pattern.",
                "Choosing a classification and a perceptually ordered colour scale should follow the question and the data type.",
                "Using a sequential ramp for a diverging quantity or a choropleth for raw counts that mainly map population size.",
            ),
            (
                "Spatial regression",
                "Spatial regression models add spatially lagged outcomes, spatially lagged errors or both when dependence violates the independence assumption of ordinary regression.",
                "House prices, regional voting and environmental exposure often require spatial lag or error models.",
                "Reporting ordinary least squares coefficients when residual spatial autocorrelation is strong and the standard errors are invalid.",
            ),
            (
                "Ecological fallacy",
                "The ecological fallacy is the inference of individual-level relationships from associations observed between group-level aggregates.",
                "It constrains what can be concluded from area-level correlations in policy and epidemiology.",
                "Claiming that a region-level association holds for individuals inside the region without individual-level evidence.",
            ),
            (
                "Reproducibility with spatial data",
                "Reproducible spatial analysis records the CRS, geometry versions, source dates and exact processing steps because each can change the result.",
                "Archiving code, layer versions and projection metadata lets another analyst regenerate the same map and statistics.",
                "Depending on a live web map service whose geometry or attribution can change without a recorded version.",
            ),
        ],
        "references": [
            {"title": "Geocomputation with R (free online book)", "url": "https://r.geocomp.com/"},
            {"title": "Spatial Data Science (free online book)", "url": "https://r-spatial.org/book/"},
            {"title": "GeoPandas documentation", "url": "https://geopandas.org/en/stable/docs.html"},
            {"title": "PostGIS documentation", "url": "https://postgis.net/documentation/"},
        ],
        "capstone": {
            "title": "A reproducible spatial analysis",
            "brief": (
                "Choose a question about a region, assemble at least two spatial layers, document their CRS and "
                "provenance, join them, test spatial autocorrelation, and fit a spatial regression or areal model. "
                "Include a privacy and coverage assessment."
            ),
            "deliverables": [
                "A data inventory with CRS, dates and licence for each layer",
                "Reproducible join and analysis code",
                "Autocorrelation diagnostics and a spatial model with interpretation",
                "A map and a note on coverage, aggregation and re-identification risk",
            ],
            "rubric": [
                "CRS and geometry decisions are explicit",
                "Spatial dependence is tested, not assumed away",
                "Maps use appropriate classification and colour",
                "Privacy and coverage limitations are stated",
            ],
        },
        "ethical_note": (
            "Location data can reveal home, workplace, worship and association, and combining a few points often "
            "re-identifies a person even after names are removed. Maps also encode coverage: people and places "
            "missing from a dataset disappear from the analysis, so publish at a safe aggregation, document who is "
            "absent and avoid releasing precise trajectories without consent."
        ),
        "notebook_title": "Maps, distance and dependence",
    },
    {
        "number": 32,
        "id": "text-analytics",
        "title": "Text Analytics",
        "level": "Advanced",
        "track": "Domain analytics",
        "description": (
            "Text analytics turns unstructured language into evidence through acquisition, tokenisation, "
            "representation and modelling. The course covers classical and embedding-based methods, with a "
            "consistent focus on validation, annotation quality and the biases language data carry."
        ),
        "prerequisites": [
            "Python for Data Science or equivalent.",
            "Basic supervised learning concepts such as training and held-out evaluation.",
        ],
        "prerequisite_courses": ["python-for-data-science", "advanced-statistical-modeling"],
        "outcomes": [
            "Build a documented text corpus and a defensible preprocessing pipeline",
            "Represent text with counts, TF-IDF and embeddings and choose among them",
            "Validate topic models, sentiment models and classifiers on annotated data",
            "Audit and report bias in language data and model errors",
        ],
        "lesson_topics": [
            (
                "Text acquisition",
                "Text acquisition defines the corpus, its source, sampling frame and collection window, and those choices bound what the analysis can claim about a population.",
                "It determines whether a study describes an archive, a sample of posts or a live API feed with its own rate limits.",
                "Treating a convenience scrape of public posts as representative of all users or all opinions.",
            ),
            (
                "Tokenisation",
                "Tokenisation splits text into analysis units, and the tokeniser's handling of punctuation, contractions, hashtags and subwords determines the vocabulary and every downstream count.",
                "Word tokens suit topic models and readability measures, while subword tokens suit transformer models and morphologically rich languages.",
                "Splitting on whitespace for languages without spaces or for text where hashtags and URLs are glued to words.",
            ),
            (
                "Normalisation",
                "Normalisation standardises case, Unicode, punctuation, spelling and stemming, and every step removes distinctions that may carry meaning.",
                "Case folding and lemmatisation reduce vocabulary for bag-of-words models when the task does not depend on surface form.",
                "Lowercasing and removing negation before sentiment analysis, which turns a negative statement into its opposite.",
            ),
            (
                "Bag of words",
                "A bag-of-words representation records term counts per document and discards word order and syntax.",
                "It gives fast, interpretable baselines for classification, retrieval and keyword monitoring.",
                "Comparing raw counts across documents of very different lengths instead of using rates or normalising by length.",
            ),
            (
                "TF-IDF",
                "TF-IDF weights a term by its within-document frequency and its inverse document frequency across the corpus, so terms that are rare corpus-wide carry more weight.",
                "It improves retrieval and keyword ranking when common words would otherwise dominate.",
                "Computing document frequencies on the evaluation or production corpus, which leaks information and changes the weights.",
            ),
            (
                "Embeddings",
                "Word and document embeddings represent text as dense vectors learned from co-occurrence patterns, so geometric similarity reflects the training corpus rather than meaning in general.",
                "They support semantic search, clustering and transfer when labelled data are scarce.",
                "Treating embedding similarity as factual equivalence, including for antonyms and for terms the training corpus used differently.",
            ),
            (
                "Topic modelling",
                "Topic models such as latent Dirichlet allocation represent each document as a mixture of latent topics, with the number of topics and priors chosen by the analyst.",
                "They help explore and organise large corpora before coding categories or designing a classifier.",
                "Treating topics as clean, mutually exclusive categories and labelling them from their top words without reading representative documents.",
            ),
            (
                "Sentiment analysis",
                "Sentiment analysis assigns polarity or emotion to text using lexicons or supervised models whose validity depends on domain, language, sarcasm and context.",
                "It supports review monitoring and customer feedback triage when validated on the target domain.",
                "Reporting an off-the-shelf sentiment score on a new domain or language without a labelled validation sample.",
            ),
            (
                "Evaluation",
                "Text models are evaluated with precision, recall and F1 on held-out annotated data, with class imbalance, annotation quality and decision thresholds made explicit.",
                "It shows whether a classifier is useful for the intended error costs before deployment.",
                "Reporting accuracy on a corpus where one class dominates and a trivial majority-class predictor would score highly.",
            ),
            (
                "Annotation",
                "Annotation produces labels from human judgement, and its reliability is measured with agreement statistics and adjudication rather than assumed.",
                "A pilot annotation round reveals ambiguous guidelines before the full labelling budget is spent.",
                "Treating one annotator's labels as ground truth without measuring agreement or documenting the guidelines.",
            ),
            (
                "Bias in language data",
                "Language data carry the perspectives, dialects and participation patterns of their sources, so models learn and can amplify those patterns.",
                "Auditing error rates across dialects, genders and topics reveals harms that aggregate accuracy hides.",
                "Assuming a large corpus is neutral because it is large, when size does not correct who is over-represented.",
            ),
            (
                "Reporting text analyses",
                "A text analysis report states the corpus, sampling, preprocessing, model, validation and the uncertainty of its claims.",
                "It gives an auditor enough information to reproduce the pipeline and judge whether the conclusions generalise.",
                "Quoting a topic or sentiment shift without reporting corpus drift, collection changes or preprocessing revisions.",
            ),
        ],
        "references": [
            {"title": "Text Mining with R (free online book)", "url": "https://www.tidytextmining.com/"},
            {"title": "Natural Language Processing with Python (free online book)", "url": "https://www.nltk.org/book/"},
            {"title": "scikit-learn text feature extraction documentation", "url": "https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction"},
            {"title": "Speech and Language Processing, 3rd edition draft (free)", "url": "https://web.stanford.edu/~jurafsky/slp3/"},
        ],
        "capstone": {
            "title": "A validated text analysis pipeline",
            "brief": (
                "Build a corpus from a documented source, annotate a sample with a codebook, compare a TF-IDF "
                "baseline with an embedding or topic-based approach, and audit error rates across meaningful "
                "subgroups."
            ),
            "deliverables": [
                "A corpus manifest with source, window and sampling method",
                "A codebook and an agreement report from double annotation",
                "Model comparison on held-out annotated data",
                "A bias and limitations audit with group-level error rates",
            ],
            "rubric": [
                "Acquisition and preprocessing choices are documented",
                "Labels are validated with agreement statistics",
                "Evaluation respects class imbalance and error costs",
                "Bias is measured, not asserted or ignored",
            ],
        },
        "ethical_note": (
            "Language data record what people said, often in contexts they did not expect to be analysed at "
            "scale, and corpora over-represent some dialects and communities. Text models can amplify those "
            "imbalances and can expose individuals through quotations or unique phrasing, so report corpus limits, "
            "audit group-level error rates and avoid re-publishing identifiable text."
        ),
        "notebook_title": "From text to evidence",
    },
    {
        "number": 33,
        "id": "network-analytics",
        "title": "Network Analytics",
        "level": "Advanced",
        "track": "Domain analytics",
        "description": (
            "Network analytics studies relational data as graphs, where units are vertices and their connections "
            "are the object of interest. The course covers representation, centrality, communities, temporal and "
            "bipartite structure, null models and defensible inference."
        ),
        "prerequisites": [
            "Advanced Statistical Modeling or equivalent.",
            "Comfort with graphs, sets and basic probability.",
        ],
        "prerequisite_courses": ["advanced-statistical-modeling"],
        "outcomes": [
            "Represent relational data as directed, weighted, bipartite or temporal graphs",
            "Compute and interpret centrality, path and community measures",
            "Test network structure against degree-preserving null models",
            "Separate exploratory layout from statistical inference on networks",
        ],
        "lesson_topics": [
            (
                "Graph representations",
                "A graph represents units as vertices and relations as edges, and whether edges are directed, weighted or multiplex changes which algorithms and interpretations are valid.",
                "Sparse social graphs are usually stored as adjacency lists, while dense small graphs are convenient as matrices.",
                "Modelling an inherently directed relation such as following as undirected and then interpreting centrality as if direction did not matter.",
            ),
            (
                "Degree and paths",
                "Degree counts the edges incident to a vertex, and shortest paths measure reachability under a chosen edge cost and direction convention.",
                "They describe hubs and how quickly information or infection could traverse a network.",
                "Interpreting a short path in a similarity or correlation graph as a social or causal pathway.",
            ),
            (
                "Centrality",
                "Centrality measures rank vertices by degree, closeness, betweenness or eigenvector influence, each indexing a different notion of importance under different assumptions.",
                "Degree suits popularity, betweenness suits brokerage, and eigenvector centrality suits influence through well-connected neighbours.",
                "Presenting one centrality score as the importance of a vertex without naming the process it is meant to proxy.",
            ),
            (
                "Communities",
                "Community detection partitions a graph into groups with more internal than external edges, and modularity-based methods have a known resolution limit.",
                "It provides exploratory grouping of users, genes or documents for follow-up.",
                "Treating a modularity partition as a statistically validated population structure rather than one resolution-dependent clustering.",
            ),
            (
                "Assortativity",
                "Assortativity measures whether edges connect vertices with similar attributes, often as the correlation between attribute values at edge endpoints.",
                "It tests homophily by age, party or activity level in social and communication networks.",
                "Inferring homophily from the aggregate composition of neighbours without a null model that preserves degree and group sizes.",
            ),
            (
                "Bipartite networks",
                "A bipartite network has two vertex types with edges only between types, and projecting it to one mode induces dependence among the projected edges.",
                "User-item, author-paper and drug-target data are naturally bipartite.",
                "Projecting a bipartite graph and then analysing the projection as if its edges were independent observations.",
            ),
            (
                "Temporal networks",
                "Temporal networks record when each edge occurs, and aggregating over time can create paths and communities whose edges never coexist.",
                "Contact tracing, communication bursts and transaction sequences require time-respecting paths rather than static snapshots.",
                "Aggregating a year of edges and interpreting the static structure as if all relationships were simultaneous.",
            ),
            (
                "Null models",
                "A null model specifies a random graph distribution against which observed structure is tested, such as degree-preserving rewiring or a configuration model.",
                "It separates genuine clustering or assortativity from what the degree sequence alone would produce.",
                "Comparing observed clustering with an Erdős–Rényi null that preserves no degree structure, so the test mainly detects degree heterogeneity.",
            ),
            (
                "Network visualisation",
                "Network visualisation uses layout algorithms that optimise readability, so positions represent an algorithmic compromise rather than measured distances.",
                "It supports exploratory communication of communities and bridges when accompanied by a clear caveat.",
                "Reading spatial proximity in a force-directed layout as network closeness or as evidence of a community.",
            ),
            (
                "Inference on networks",
                "Inference on networks must account for dependence among connected units and for the fact that the network is often sampled, aggregated or measured with error.",
                "Uncertainty in community assignments, edge prediction and vertex-level regression requires resampling or explicit network models.",
                "Fitting ordinary regression to vertex outcomes while ignoring dependence among connected vertices and the sampling of the graph itself.",
            ),
        ],
        "references": [
            {"title": "NetworkX documentation", "url": "https://networkx.org/documentation/stable/"},
            {"title": "Network Science (free online book)", "url": "https://networksciencebook.com/"},
            {"title": "python-igraph documentation", "url": "https://igraph.org/python/"},
            {"title": "Community detection in graphs (free review preprint)", "url": "https://arxiv.org/abs/0906.0612"},
        ],
        "capstone": {
            "title": "A network description tested against a null",
            "brief": (
                "Assemble a relational dataset, describe degree, paths and communities, and test one structural "
                "claim against a degree-preserving null model. Present a visualisation with an explicit warning "
                "about layout."
            ),
            "deliverables": [
                "A provenance and graph-construction note",
                "Centrality and community results with sensitivity to resolution",
                "A null-model test for one structural claim",
                "A visualisation and a short interpretation memo",
            ],
            "rubric": [
                "The graph representation matches the relation's direction and weight",
                "Centrality is tied to a stated process",
                "Null-model comparison is appropriate",
                "Layout is not treated as evidence",
            ],
        },
        "notebook_title": "Graphs under scrutiny",
    },
    {
        "number": 34,
        "id": "advanced-visualization",
        "title": "Advanced Visualization",
        "level": "Advanced",
        "track": "Visualization",
        "description": (
            "Advanced visualization is about building charts and interactive graphics that answer a question "
            "rather than decorate a slide. The course covers grammars of graphics, linked views, scale choices, "
            "accessibility and reproducible specifications."
        ),
        "prerequisites": [
            "Python for Data Science or equivalent.",
            "Experience producing charts for a report or dashboard.",
        ],
        "prerequisite_courses": ["python-for-data-science"],
        "outcomes": [
            "Build charts from a grammar of graphics with explicit mappings and scales",
            "Design linked and interactive views that degrade gracefully without a mouse",
            "Choose transformations, encodings and rendering strategies for large data",
            "Produce accessible, reproducible chart specifications",
        ],
        "lesson_topics": [
            (
                "Grammar of graphics",
                "A grammar of graphics decomposes a chart into data, aesthetic mappings, geometric objects, statistical transformations, scales, facets and a coordinate system.",
                "It makes each chart choice explicit and revisable, and it transfers across ggplot2, Vega-Lite and similar systems.",
                "Hard-coding colours, sizes and annotations per chart instead of mapping them to data, which breaks consistency and updates.",
            ),
            (
                "Interactive charts",
                "Interactive charts add hover, zoom, filter and selection behaviours whose meaning must remain available without a mouse and without precise pointing.",
                "They let readers explore subsets in dashboards while the default view still answers the main question.",
                "Hiding essential values behind hover-only tooltips so touch users and keyboard users never see them.",
            ),
            (
                "Linked views",
                "Linked views coordinate selection or filtering across several charts so that an action in one view updates the others through a shared data key.",
                "A scatterplot, histogram and table can be explored together to connect an outlier with its record.",
                "Linking views by row position after one view is filtered or sorted, so selections silently point to different records.",
            ),
            (
                "Brushing",
                "Brushing selects a region of a chart and propagates a predicate defined on data values to linked views.",
                "It supports cohort exploration and outlier inspection without writing queries.",
                "Brushing in screen space after a log or reversed scale, so the selected data range differs from what the rectangle appears to cover.",
            ),
            (
                "Scales and transformations",
                "Scales map data values to visual values, and transformations such as log or square root change both the mapping and the interpretation of position and distance.",
                "Log scales make ratios readable across orders of magnitude and require ticks labelled in the original units.",
                "Using a log scale that cannot show zeros, or letting the transformation make a small difference look large without saying so.",
            ),
            (
                "Animation",
                "Animation encodes change over time or transitions between states, and its effectiveness depends on a stable frame of reference and controllable pacing.",
                "It shows a time series evolve or a distribution shift without drawing many overlapping lines.",
                "Looping an animation that prevents comparison, or ignoring reduced-motion preferences and accessibility settings.",
            ),
            (
                "Three dimensions and their risks",
                "Three-dimensional charts add a perspective projection that introduces occlusion, depth ambiguity and area distortion absent from two-dimensional displays.",
                "They are defensible only when the third dimension is intrinsic to the data and the reader can rotate the view.",
                "Using 3D bars or pies where perspective changes the apparent size of comparable values.",
            ),
            (
                "Large-data rendering",
                "Large-data rendering uses aggregation, binning, sampling or GPU methods to keep interaction responsive while preserving the density information in the data.",
                "Millions of points require hexbinning, datashading or progressive rendering rather than one marker per row.",
                "Plotting every point at low opacity and mistaking overplotting for evidence that the data are sparse or that a trend is absent.",
            ),
            (
                "Accessibility",
                "Accessible visualization provides sufficient contrast, non-colour encodings, keyboard navigation and text alternatives for readers with different perceptual and motor abilities.",
                "It ensures a chart remains interpretable when printed, viewed in greyscale or read by assistive technology.",
                "Encoding categories only by hue, especially red-green pairs, without shape, labels or direct annotation.",
            ),
            (
                "Reproducible chart specifications",
                "A reproducible chart is generated from code and versioned data with explicit mappings and parameters rather than manual post-processing.",
                "It allows a report figure to be regenerated after a data update and audited against its source.",
                "Editing the exported image in a graphics editor so that the chart no longer matches the underlying data.",
            ),
        ],
        "references": [
            {"title": "Fundamentals of Data Visualization (free online book)", "url": "https://clauswilke.com/dataviz/"},
            {"title": "ggplot2: Elegant Graphics for Data Analysis (free online book)", "url": "https://ggplot2-book.org/"},
            {"title": "Vega-Lite documentation", "url": "https://vega.github.io/vega-lite/docs/"},
            {"title": "D3.js documentation", "url": "https://d3js.org/"},
        ],
        "capstone": {
            "title": "A reproducible, accessible interactive figure",
            "brief": (
                "Build an interactive figure with at least two linked views, a justified scale transformation and "
                "an accessible fallback. Generate it from versioned code and data, and test it with keyboard-only "
                "navigation."
            ),
            "deliverables": [
                "A chart specification in code with explicit mappings",
                "Linked interaction with a keyboard path and reduced-motion support",
                "A static accessible fallback and text summary",
                "A reproducibility note with data version and rendering parameters",
            ],
            "rubric": [
                "The grammar separates data, mapping and geometry",
                "Colour is not the only encoding",
                "Interaction retains essential information without hover",
                "The figure regenerates from the archived specification",
            ],
        },
        "notebook_title": "Charts that survive scrutiny",
    },
    {
        "number": 35,
        "id": "data-mining-patterns",
        "title": "Data Mining Patterns",
        "level": "Advanced",
        "track": "Machine learning",
        "description": (
            "Data mining patterns finds recurring structure in large datasets, from association rules and "
            "sequences to clusters and anomalies. The course pairs each method with evaluation, false-discovery "
            "control and the ethical limits of deploying a discovered pattern."
        ),
        "prerequisites": [
            "Advanced Statistical Modeling or equivalent.",
            "Python for Data Science or equivalent.",
        ],
        "prerequisite_courses": ["advanced-statistical-modeling", "python-for-data-science"],
        "outcomes": [
            "Mine and rank association rules and sequential patterns with appropriate interest measures",
            "Select clustering and anomaly-detection methods that match the data geometry",
            "Control false discovery and redundancy when searching many patterns",
            "Evaluate whether a mined pattern supports a decision or only an association",
        ],
        "lesson_topics": [
            (
                "Association rules",
                "Association rules are implications of the form X implies Y mined from transaction data and evaluated by support, confidence and lift.",
                "They support market-basket analysis and cross-sell hypotheses in retail and web logs.",
                "Mining rules from a dataset that records only purchases and then treating support as a rate over all shopping opportunities.",
            ),
            (
                "Support, confidence and lift",
                "Support is the fraction of transactions containing an itemset, confidence is the conditional probability of the consequent given the antecedent, and lift is confidence divided by the consequent's base rate.",
                "The three measures together separate frequent, reliable and non-trivial rules.",
                "Reporting high confidence for a rule whose consequent is so common that the antecedent adds almost nothing, which lift would reveal.",
            ),
            (
                "Sequential patterns",
                "Sequential pattern mining finds ordered subsequences that occur frequently across sequences, subject to a minimum support and a maximum gap.",
                "It reveals common clickstream paths, treatment sequences and purchase orders.",
                "Treating overlapping windows as independent sequences, which inflates support and manufactures patterns.",
            ),
            (
                "Clustering families",
                "Clustering families include partitional, hierarchical, density-based and model-based methods, which differ in the cluster shapes, noise handling and number of clusters they assume.",
                "Matching the family to the expected geometry prevents k-means from being applied to nested or elongated structure.",
                "Running k-means on non-convex or nested clusters and interpreting the resulting partition as a real grouping.",
            ),
            (
                "Anomaly detection",
                "Anomaly detection flags observations that deviate from a model of normal behaviour, so the definition of normal and the contamination rate determine the output.",
                "It screens transactions, sensor readings and logs for investigation rather than for automatic punishment.",
                "Evaluating anomalies against labels generated by the same rule or threshold, which makes the evaluation circular.",
            ),
            (
                "Density methods",
                "Density-based methods such as DBSCAN and local outlier factor identify dense regions or points whose local density is unusually low relative to their neighbourhood.",
                "They find arbitrary-shaped clusters and isolated points without specifying the number of clusters.",
                "Using one global density threshold across regions with very different baseline density, so dense areas absorb everything and sparse areas become noise.",
            ),
            (
                "Pattern evaluation",
                "Pattern evaluation judges whether a discovered pattern is interesting, non-redundant and statistically supportable rather than merely frequent.",
                "It filters and ranks rule sets before they reach a decision-maker.",
                "Ranking rules only by confidence and filling a report with redundant variants of a single underlying rule.",
            ),
            (
                "False discovery in mining",
                "Mining many candidate patterns inflates the chance of spurious discoveries, so error control must account for the effective number of tests.",
                "Permutation tests, holdout evaluation or false-discovery-rate control calibrate how seriously to take the best patterns.",
                "Computing a p-value for the single best pattern as though it had been pre-specified instead of selected from thousands.",
            ),
            (
                "Scalability",
                "Scalable pattern mining uses pruning, sampling, distributed counting or constrained search to avoid enumerating an exponential candidate space.",
                "Large retail or web logs require support thresholds and constraints chosen for a reason, not for runtime.",
                "Lowering support until the algorithm finishes and then reporting millions of unranked rules as findings.",
            ),
            (
                "Interpretability",
                "A mined pattern is interpretable when its conditions, support and effect size are stated in domain terms and it is not redundant with a stronger pattern.",
                "A concise, deduplicated rule set is more actionable than an exhaustive list ranked by a single metric.",
                "Presenting a rule with many conjuncts that covers only a handful of transactions and cannot plausibly generalise.",
            ),
            (
                "Ethical mining",
                "Ethical pattern mining considers whether a discovered pattern exposes sensitive attributes, enables manipulative targeting or proxies a protected characteristic.",
                "Rules that single out vulnerable customers or infer health status require review before any deployment.",
                "Deploying a rule because it lifts a metric when the rule is effectively a proxy for a protected group.",
            ),
            (
                "From patterns to decisions",
                "Turning a pattern into a decision requires an estimate of the effect of acting on it under an intervention, not merely the observed association in historical data.",
                "A high-lift rule should be tested in a controlled experiment before it changes pricing or recommendations.",
                "Treating a high-lift association as proof that acting on the rule will produce the same lift causally.",
            ),
        ],
        "references": [
            {"title": "Mining of Massive Datasets (free online book)", "url": "http://www.mmds.org/"},
            {"title": "mlxtend frequent pattern mining documentation", "url": "https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/apriori/"},
            {"title": "scikit-learn outlier detection documentation", "url": "https://scikit-learn.org/stable/modules/outlier_detection.html"},
            {"title": "Introduction to Data Mining (free chapters)", "url": "https://www-users.cs.umn.edu/~kumar001/dmbook/index.php"},
        ],
        "capstone": {
            "title": "Mine patterns, then test whether they matter",
            "brief": (
                "Mine association rules or sequential patterns from a transaction dataset, prune them for "
                "redundancy, control false discovery, and design an experiment or holdout test for the most "
                "promising pattern."
            ),
            "deliverables": [
                "A documented mining configuration with support and constraint choices",
                "A deduplicated, ranked pattern table with effect sizes",
                "A false-discovery or permutation assessment",
                "A testable proposal for the top pattern with a causal rationale",
            ],
            "rubric": [
                "Thresholds are justified by meaning, not runtime",
                "Redundancy and base rates are addressed",
                "Search-wide error is controlled",
                "The proposed action follows from a test, not from lift alone",
            ],
        },
        "notebook_title": "Patterns, then decisions",
    },
    {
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
    },
]