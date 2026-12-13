"""Course specs 37-50: the expert level.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson. These courses
assume calculus, linear algebra and programming fluency, and several lessons
state the assumptions on which a claim depends.
"""

from __future__ import annotations

SPECS = [
    {
        "number": 37,
        "id": "statistical-learning-theory",
        "title": "Statistical Learning Theory",
        "level": "Expert",
        "track": "Research",
        "description": (
            "The mathematical foundations of when and why learning from data generalises: empirical risk, "
            "concentration, capacity, uniform convergence and stability. The course connects each bound to the "
            "assumptions it needs and to the design choices it can and cannot justify, with attention to modern "
            "overparameterised models that classical theory describes poorly."
        ),
        "prerequisites": [
            "Calculus, linear algebra and real analysis at undergraduate level.",
            "Probability Fundamentals and Statistics Fundamentals or equivalent.",
            "Comfort reading proofs and manipulating expectations and inequalities.",
        ],
        "prerequisite_courses": [
            "mathematics-for-data-science",
            "probability-fundamentals",
            "statistics-fundamentals",
            "advanced-statistical-modeling",
        ],
        "outcomes": [
            "Derive the bias-variance decomposition and explain its loss-specific limits",
            "State and compare VC, Rademacher and stability-based generalisation bounds",
            "Explain uniform convergence and why pointwise convergence is insufficient for learning",
            "Judge when a theoretical guarantee applies to a practical model and when it is silent",
        ],
        "lesson_topics": [
            (
                "Empirical risk",
                "For a loss ℓ and a sample (x_i, y_i) drawn i.i.d. from P, the empirical risk is the average loss R̂_n(f) = (1/n) Σ ℓ(f(x_i), y_i), an unbiased but random estimate of the population risk R(f) = E_P[ℓ(f(X), Y)].",
                "Training minimises R̂_n over a hypothesis class, but the gap between R̂_n and R depends on the class and the loss's range, so it must be bounded rather than assumed small.",
                "Reporting R̂_n as an estimate of future risk after selecting the model on the same sample ignores the optimiser's bias and makes the estimate optimistically low.",
            ),
            (
                "Loss functions",
                "A loss function maps a prediction and outcome to a real cost, and its conditional risk minimiser is the Bayes predictor: squared loss yields E[Y|X], absolute loss a conditional median and 0-1 loss a conditional mode.",
                "The loss encodes which errors matter, so an asymmetric cost such as underpricing a loan should be built into the objective rather than left implicit in squared error.",
                "Minimising a surrogate such as logistic loss is not the same as minimising 0-1 loss, and the two can select different classifiers when class-conditional distributions overlap.",
            ),
            (
                "Generalisation",
                "Generalisation is the property that a function selected from data performs nearly as well on new draws from P as on the training sample, a statement that requires an assumption linking the sample to the population.",
                "Cross-validation estimates generalisation for a fixed procedure, while a learning-theory bound explains why a procedure generalises at all; the two answer different questions.",
                "A small train-test gap on one split does not establish generalisation to a shifted population, because the i.i.d. assumption, not only sample size, underwrites the claim.",
            ),
            (
                "Training error versus test error",
                "Training error is the average loss on the data used to fit, and test error is the average loss on data not used in fitting, with the expected gap driven by selection over the hypothesis class rather than by the optimiser alone.",
                "Holding out data before any step that learns parameters, including scaling and feature selection, is required for test error to remain an unbiased estimate.",
                "Tuning hyperparameters on the test set turns it into a validation set and biases the reported error downward, often by more than the differences between competing models.",
            ),
            (
                "Bias-variance decomposition",
                "For squared loss at a fixed input x, expected prediction error decomposes into irreducible noise σ², squared bias (E[f̂(x)] − f(x))² and variance E[(f̂(x) − E f̂(x))²], with expectations over training sets.",
                "The decomposition explains why unregularised deep trees trade low bias for high variance and why averaging randomised trees reduces the variance term.",
                "The decomposition is pointwise and loss-specific, so invoking the trade-off does not justify the same conclusion for 0-1 loss or for nonlinear estimators whose bias and variance are not additive.",
            ),
            (
                "Capacity",
                "Capacity describes how large or flexible a hypothesis class is, measured by combinatorial quantities such as VC dimension or scale-sensitive quantities such as covering numbers and Rademacher complexity.",
                "Capacity control through architectural constraints, norm penalties or early stopping determines whether a model can fit noise, though modern overparameterised networks show that raw parameter count is a poor capacity measure.",
                "Equating capacity with parameter count fails for regularised models, where an enormous parameter space can have small effective capacity and still generalise.",
            ),
            (
                "VC dimension",
                "The VC dimension of a binary classifier class is the largest number of points that can be labelled in all 2^m ways by some member of the class, and for linear classifiers in R^d it is d+1.",
                "A finite VC dimension implies uniform convergence of empirical to population risks and yields distribution-free bounds at rate O(sqrt(VC/n)).",
                "VC bounds are worst-case and loose for real networks, so a bound above one does not prove failure and a small observed error does not prove success.",
            ),
            (
                "Rademacher complexity",
                "The empirical Rademacher complexity of a class is E_σ[sup_f (1/n) Σ σ_i f(x_i)] with independent Rademacher signs σ_i, measuring how well the class fits random noise on the given sample.",
                "Rademacher bounds are data-dependent and scale with observed inputs, which makes them tighter than VC bounds for margin-based methods such as kernel machines and neural networks.",
                "A small Rademacher complexity for one sample does not bound population complexity, and the bound requires the class to be fixed independently of the Rademacher draws.",
            ),
            (
                "Uniform convergence",
                "Uniform convergence holds when sup_f |R̂_n(f) − R(f)| converges to zero in probability over the class, so one sample controls every candidate simultaneously rather than each fixed function separately.",
                "It is the step that lets an algorithm choose the empirical minimiser and still inherit a population-risk guarantee, and it fails when the class grows with n faster than the data can support.",
                "Pointwise convergence for each fixed f is much weaker and does not control the function selected after seeing the data, which is exactly what learning does.",
            ),
            (
                "Regularisation",
                "Regularisation adds a penalty Ω(f) to the empirical objective, equivalently imposing a prior or a constraint, and controls capacity by making complex functions costly rather than forbidden.",
                "Tikhonov penalties such as weight decay stabilise ill-posed inverse problems, while sparsity penalties such as the l1 norm perform selection and yield non-differentiable objectives requiring proximal methods.",
                "Regularisation strength is a hyperparameter that must be selected on data not used for reporting, and changing feature scaling without rescaling the penalty changes which functions are favoured.",
            ),
            (
                "Algorithmic stability",
                "Algorithmic stability bounds how much the learned function changes when one training point is replaced, and uniform stability of order 1/n implies generalisation without reference to the capacity of the class.",
                "Stability explains why strongly convex regularised risk minimisers generalise and gives a route to bounds for stochastic algorithms that are not empirical risk minimisers.",
                "Stability bounds are typically vacuous for modern non-convex training unless the algorithm is randomised or averaged, and their constants can hide a dependence on dimension.",
            ),
            (
                "What theory does and does not promise",
                "Learning theory provides upper bounds on excess risk under stated assumptions, not point predictions about a fitted model's test performance nor a guarantee that a chosen architecture is optimal.",
                "Read a bound as a statement about rates and dependencies, such as how error scales with n, dimension and margin, and use it to guide design rather than to certify a deployment.",
                "Treating a bound above one, or an assumption such as bounded loss that fails for heavy-tailed data, as evidence that a method is unsound confuses a limitation of the analysis with a limitation of the method.",
            ),
        ],
        "references": [
            {"title": "Understanding Machine Learning: From Theory to Algorithms (free book)", "url": "https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/"},
            {"title": "Foundations of Machine Learning (free book)", "url": "https://cs.nyu.edu/~mohri/mlbook/"},
            {"title": "The Elements of Statistical Learning, chapter 7 (free PDF)", "url": "https://hastie.su.domains/ElemStatLearn/"},
        ],
        "capstone": {
            "title": "A bound under test",
            "brief": "Choose a hypothesis class with a computable capacity measure, derive a generalisation bound for it, and empirically compare the bound with held-out risk across sample sizes and regularisation strengths, documenting where the bound is informative and where it is vacuous.",
            "deliverables": [
                "A derivation of the bound with every assumption stated explicitly",
                "A simulation study of held-out risk versus n, dimension and regularisation",
                "A written comparison of predicted rates with observed slopes",
                "A discussion of which assumptions fail and how the failure affects the conclusion",
            ],
            "rubric": [
                "The derivation is correct and self-contained",
                "The experiment separates capacity from sample size",
                "Observed scaling is compared quantitatively, not only visually",
                "Limitations of the bound are stated without overclaiming",
            ],
        },
        "notebook_title": "Generalisation bounds in practice",
    },
    {
        "number": 38,
        "id": "advanced-bayesian-computation",
        "title": "Advanced Bayesian Computation",
        "level": "Expert",
        "track": "Research",
        "description": (
            "How to obtain and trust posterior distributions when analytic integration fails. The course covers "
            "Markov chain Monte Carlo from Metropolis-Hastings to Hamiltonian methods, the diagnostics that reveal "
            "failure, variational approximations, nested sampling and model comparison, and the workflow discipline "
            "needed to make a Bayesian analysis reproducible."
        ),
        "prerequisites": [
            "Probability theory, including conditional distributions and Bayes' theorem.",
            "Calculus, linear algebra and comfort with gradients.",
            "Statistical modelling and regression experience in Python or R.",
        ],
        "prerequisite_courses": [
            "probability-fundamentals",
            "statistics-fundamentals",
            "advanced-statistical-modeling",
            "mathematics-for-data-science",
        ],
        "outcomes": [
            "Implement and diagnose Metropolis-Hastings, Gibbs and Hamiltonian samplers",
            "Interpret R-hat, effective sample size and divergent transitions correctly",
            "Choose between MCMC and variational inference for a stated inferential goal",
            "Report a Bayesian analysis with priors, sampler settings and reproducible artefacts",
        ],
        "lesson_topics": [
            (
                "MCMC foundations",
                "Markov chain Monte Carlo constructs an ergodic Markov chain whose stationary distribution is the target posterior π(θ|y), then uses correlated draws to approximate expectations E_π[g(θ)].",
                "It is used when the posterior is known only up to a normalising constant, as in hierarchical models where the marginal likelihood is an intractable integral.",
                "Draws from a chain started far from stationarity are not posterior draws, and discarding a fixed number of initial iterations does not guarantee that burn-in has ended.",
            ),
            (
                "Metropolis-Hastings",
                "Metropolis-Hastings proposes θ' ~ q(·|θ), accepts with probability min{1, π(θ')q(θ|θ') / [π(θ)q(θ'|θ)]}, and otherwise repeats θ, so the ratio corrects for an asymmetric proposal.",
                "It applies whenever the target density can be evaluated pointwise, including constrained or discrete parameters, and random-walk proposals are the fallback when gradients are unavailable.",
                "A high acceptance rate from a tiny random-walk step produces a slowly moving chain, so acceptance alone is not evidence of good mixing.",
            ),
            (
                "Gibbs sampling",
                "Gibbs sampling cycles through full conditional distributions π(θ_j|θ_{-j}, y), accepting every draw, and is a special case of Metropolis-Hastings whose proposal equals the conditional.",
                "It is efficient for conditionally conjugate models such as Gaussian mixtures with conjugate priors, where each conditional has a closed form.",
                "Strong posterior correlation between coordinates makes Gibbs crawl along a narrow ridge, because one-at-a-time updates cannot make large diagonal moves.",
            ),
            (
                "Hamiltonian Monte Carlo",
                "Hamiltonian Monte Carlo augments the parameter with an auxiliary momentum and simulates Hamiltonian dynamics by leapfrog integration, accepting the endpoint through a Metropolis correction that removes discretisation bias.",
                "Gradients of the log posterior let HMC propose distant states with high acceptance, which is why it underpins Stan, PyMC and NumPyro for continuous models.",
                "A poorly chosen step size or trajectory length causes either low acceptance from integration error or wasteful U-turns, and neither is visible in the acceptance rate alone.",
            ),
            (
                "Diagnostics",
                "MCMC diagnostics assess whether draws approximate the target through trace plots for stationarity, R-hat for agreement across chains and divergence counts for regions where the sampler fails.",
                "A workflow checks R-hat below about 1.01, adequate effective sample size for every reported quantity and zero divergent transitions before interpreting a posterior.",
                "R-hat near one can hold for multiple chains trapped in the same wrong mode, so convergence diagnostics cannot detect a missing mode that no chain visited.",
            ),
            (
                "Effective sample size",
                "Effective sample size estimates the number of independent draws carrying the same information as the autocorrelated chain, computed from the integrated autocorrelation time as ESS = N/τ.",
                "ESS determines the Monte Carlo standard error of a posterior mean, and that standard error should drive decisions about how long to run a sampler.",
                "Using the nominal draw count N rather than ESS understates Monte Carlo error, sometimes by an order of magnitude in a strongly autocorrelated chain.",
            ),
            (
                "Convergence",
                "Convergence of an MCMC algorithm means the chain's law approaches the target in a metric such as total variation, at a rate governed by the spectral gap or by drift and minorisation conditions.",
                "Theory justifies the algorithm, while practical convergence is monitored with multiple chains and is never established by a single stable trace.",
                "A chain can converge in distribution while an individual chain remains atypical for a long time, so visual stability is not proof of convergence.",
            ),
            (
                "Reparameterisation",
                "Reparameterisation rewrites a model in new coordinates, such as the non-centred hierarchy θ_i = μ + σ z_i with z_i ~ N(0,1), changing the sampler's geometry without changing the target distribution.",
                "Non-centred parameterisation removes funnel-shaped posterior geometry in hierarchical models and markedly improves HMC and Gibbs mixing when group-level variance is small.",
                "Reparameterisation helps only for the chosen algorithm and posterior shape, and a non-centred form can worsen mixing when the data are highly informative about group effects.",
            ),
            (
                "Variational inference",
                "Variational inference approximates the posterior by maximising the evidence lower bound ELBO(q) = E_q[log p(θ,y)] − E_q[log q(θ)] over a tractable family q, equivalent to minimising KL(q||p(θ|y)) up to a constant.",
                "It turns inference into optimisation and scales to large datasets through stochastic gradients, but it returns an approximation rather than calibrated posterior samples.",
                "A high ELBO does not certify that the family captured posterior uncertainty, because a mean-field q can match the mean while severely underestimating variance and dependence.",
            ),
            (
                "Nested sampling",
                "Nested sampling computes the evidence Z = ∫ p(y|θ)p(θ)dθ by evolving live points through likelihood-constrained shells and accumulating the prior volume associated with increasing likelihood.",
                "It yields both the marginal likelihood and posterior samples, making it useful for model comparison in astronomy and physics where evidence ratios are the primary target.",
                "The evidence estimate depends on the live-point count and termination criterion, and stopping while too much prior volume remains biases Z and understates its uncertainty.",
            ),
            (
                "Model comparison",
                "Bayesian model comparison ranks models by marginal likelihood p(y|M) or by predictive performance such as leave-one-out cross-validation, with Bayes factors being ratios of marginal likelihoods.",
                "Marginal likelihoods penalise unnecessary complexity automatically, but they are sensitive to priors, so they should be reported with posterior predictive checks rather than alone.",
                "A Bayes factor computed under an arbitrarily wide prior favours the simpler model by construction, so the prior must be justified independently of the comparison.",
            ),
            (
                "Reproducible Bayesian workflows",
                "A reproducible Bayesian workflow records the model, priors, sampler settings, seeds, software versions and every transformation so another analyst can regenerate the posterior draws.",
                "Saving draws in a standard format with a manifest and the exact environment lets reviewers recompute summaries without rerunning an undocumented notebook.",
                "Setting a seed without controlling chain count, threads and compiler can still change draws, so reproducibility requires the full environment rather than a seed alone.",
            ),
        ],
        "references": [
            {"title": "Bayesian Data Analysis, third edition (free PDF)", "url": "https://www.stat.columbia.edu/~gelman/book/"},
            {"title": "MCMC using Hamiltonian Monte Carlo (Neal, free arXiv paper)", "url": "https://arxiv.org/abs/1206.1901"},
            {"title": "Stan Reference Manual", "url": "https://mc-stan.org/docs/reference-manual/"},
            {"title": "ArviZ documentation: diagnostics and visualisation", "url": "https://python.arviz.org/"},
        ],
        "capstone": {
            "title": "A sampler audit",
            "brief": "Fit a hierarchical model with both a gradient-based sampler and a mean-field variational approximation, then quantify where the approximation distorts posterior summaries and which diagnostics would have caught the problem.",
            "deliverables": [
                "A fully specified generative model and prior justification",
                "Sampler code with convergence diagnostics for every parameter",
                "A comparison of posterior summaries from MCMC and variational inference",
                "A reproducibility manifest with seeds, versions and runtime",
            ],
            "rubric": [
                "The model and priors are stated before results are shown",
                "Diagnostics are interpreted rather than merely reported",
                "The variational failure modes are demonstrated, not asserted",
                "The workflow can be rerun from the manifest",
            ],
        },
        "notebook_title": "Posterior computation and diagnostics",
    },
    {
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
    },
    {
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
    },
    {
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
    },
    {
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
    },
    {
        "number": 43,
        "id": "probabilistic-graphical-models",
        "title": "Probabilistic Graphical Models",
        "level": "Expert",
        "track": "Research",
        "description": (
            "A unified language for representing independence structure in multivariate distributions: directed, "
            "undirected and factor graphs, exact and approximate inference, and learning graphs from data. The course "
            "connects the representation to what can be computed and to the causal assumptions that a graph may or "
            "may not encode."
        ),
        "prerequisites": [
            "Probability, including conditional independence and joint distributions.",
            "Linear algebra and basic graph theory.",
            "Programming for implementing message passing and inference.",
        ],
        "prerequisite_courses": [
            "probability-fundamentals",
            "statistical-learning-theory",
            "advanced-bayesian-computation",
        ],
        "outcomes": [
            "Read conditional independence from directed and undirected graphs",
            "Implement sum-product and variational inference on small networks",
            "Distinguish Markov equivalence from causal direction",
            "Evaluate graphical models with held-out likelihood and simulation",
        ],
        "lesson_topics": [
            (
                "Graph representations",
                "A graph G = (V, E) represents random variables as nodes and direct interactions as edges, with directed edges encoding conditional dependence on parents and undirected edges encoding symmetric interaction.",
                "Choosing directed versus undirected determines which factorisation and which independence statements the model can represent.",
                "A graph is a statistical assumption rather than a picture of observed correlation, and a learned edge is not automatically a causal effect.",
            ),
            (
                "Bayesian networks",
                "A Bayesian network factorises a joint distribution as p(x) = Π_i p(x_i | pa_i) over a directed acyclic graph, so each node's distribution depends only on its parents.",
                "It compresses a joint distribution into local conditionals, making inference and sampling tractable in diagnosis and risk assessment.",
                "The DAG's direction encodes conditional independence claims, not necessarily time order or causation, and reversing an edge changes the factorisation.",
            ),
            (
                "Markov random fields",
                "A Markov random field defines a joint distribution over an undirected graph through clique potentials, p(x) ∝ Π_C ψ_C(x_C), so the graph encodes conditional independencies through node separation.",
                "It suits spatial and relational data such as image segmentation and lattice models where influence is symmetric.",
                "Potentials are not probabilities and need not sum to one, and the normalising constant Z is generally intractable.",
            ),
            (
                "Conditional independence",
                "Variables X and Y are conditionally independent given Z when p(x,y|z) = p(x|z)p(y|z), and in a DAG this is read by d-separation: every path between X and Y is blocked by a conditioned non-collider or an unconditioned collider.",
                "It justifies dropping variables from a model and explains why conditioning on a collider can create dependence.",
                "Marginal and conditional independence can reverse, so adding a variable can either remove or introduce an association.",
            ),
            (
                "Factor graphs",
                "A factor graph is a bipartite graph of variable nodes and factor nodes representing p(x) ∝ Π_a f_a(x_{N(a)}), which makes the message-passing structure explicit.",
                "It is the standard representation for decoding, constraint satisfaction and probabilistic programs where factors couple subsets of variables.",
                "A factor graph is not unique for a distribution, and the chosen factorisation changes the complexity of inference.",
            ),
            (
                "Message passing",
                "Message passing computes marginals by sending functions along edges, and the sum-product algorithm computes exact marginals on trees in two passes.",
                "It underlies belief propagation, Kalman filtering and the forward-backward algorithm for hidden Markov models.",
                "On graphs with cycles message passing is not guaranteed to converge and may return overconfident marginals.",
            ),
            (
                "Belief propagation",
                "Belief propagation iterates sum-product messages, converging to exact marginals on trees, while loopy belief propagation is an approximation whose fixed point depends on the update schedule.",
                "It is used for error-correcting codes, stereo vision and sequence models where exact inference is too costly.",
                "Loopy BP's convergence is not monotone and its fixed point can be a poor approximation, so damping and scheduling are substantive choices.",
            ),
            (
                "Variational inference on graphs",
                "Variational inference on a graph optimises a tractable q, such as a mean-field or structured factorisation, by maximising the ELBO, which equals log p(x) minus KL(q||p).",
                "It scales to large graphical models, and structured families can capture dependencies that mean-field discards.",
                "Mean-field underestimates posterior variance and can settle in a local optimum, so a higher ELBO does not imply a better calibrated posterior.",
            ),
            (
                "Structure learning",
                "Structure learning estimates the graph from data by scoring DAGs with penalised likelihood or by conditional independence tests, over a search space that is super-exponential in the number of nodes.",
                "It discovers plausible dependence structures in genomics, epidemiology and fault diagnosis.",
                "Many DAGs are Markov equivalent and indistinguishable from observational data, so a single returned graph conceals the equivalence class.",
            ),
            (
                "Causal graphs",
                "A causal DAG encodes assumptions about which variables cause which, and the backdoor criterion identifies covariate sets sufficient to adjust for confounding of X on Y.",
                "It is used to decide what to adjust for and to reveal that some effects are not identifiable from observational data.",
                "A graph learned from data cannot establish causal direction, and adjusting for every available covariate can open collider paths and increase bias.",
            ),
            (
                "Latent variable models",
                "Latent variable models introduce unobserved variables to explain dependence among observed ones, as in factor analysis, mixtures and hidden Markov models, with the marginal likelihood integrating over the latents.",
                "They handle measurement error, clustering and sequential state, and EM or variational methods fit them.",
                "Latent variables are identified only up to transformations, and naming a dimension after its largest loading is not validation.",
            ),
            (
                "Evaluation",
                "Graphical-model evaluation combines held-out predictive log-likelihood, calibration checks and structural recovery against a known ground truth in simulation.",
                "Held-out likelihood and posterior predictive checks reveal overfitting, while simulation benchmarks assess whether structure learning recovers the true graph.",
                "Evaluating only training log-likelihood rewards complexity, and comparing models with different latent dimensions by unpenalised likelihood is invalid.",
            ),
        ],
        "references": [
            {"title": "Probabilistic Machine Learning: An Introduction (free book)", "url": "https://probml.github.io/pml-book/book1.html"},
            {"title": "Graphical Models, Exponential Families, and Variational Inference (free PDF)", "url": "https://people.eecs.berkeley.edu/~wainwrig/Papers/WaiJor08_FTML.pdf"},
            {"title": "pgmpy documentation", "url": "https://pgmpy.org/"},
            {"title": "Stanford CS228 probabilistic graphical models course notes (free)", "url": "https://ermongroup.github.io/cs228-notes/"},
        ],
        "capstone": {
            "title": "An inference engine on a small network",
            "brief": "Specify a small graphical model for a real diagnostic or spatial problem, implement exact inference and a variational approximation, and compare marginals, calibration and runtime on simulated and held-out data.",
            "deliverables": [
                "A documented graph and factorisation with its independence claims",
                "Exact inference on a tree or low-treewidth subgraph",
                "A variational approximation with convergence diagnostics",
                "An evaluation of accuracy, calibration and runtime",
            ],
            "rubric": [
                "The graph's independence statements are stated correctly",
                "Exact and approximate results are compared quantitatively",
                "The cost of the approximation is characterised",
                "Causal claims are not inferred from a statistical graph",
            ],
        },
        "notebook_title": "Graphical models and inference",
    },
    {
        "number": 44,
        "id": "advanced-optimization",
        "title": "Advanced Optimization",
        "level": "Expert",
        "track": "Research",
        "description": (
            "The optimisation theory behind modern statistical estimation: convexity, duality, constrained optimality "
            "and the first- and second-order algorithms used when objectives are large, noisy or nonsmooth. The course "
            "connects convergence guarantees to the assumptions that make them true and to statistical estimators that "
            "depend on them."
        ),
        "prerequisites": [
            "Multivariable calculus, linear algebra and real analysis.",
            "Probability and statistical estimation.",
            "Programming for implementing iterative algorithms.",
        ],
        "prerequisite_courses": [
            "mathematics-for-data-science",
            "statistical-learning-theory",
            "advanced-statistical-modeling",
        ],
        "outcomes": [
            "Verify convexity and derive dual problems",
            "Apply KKT conditions to constrained statistical problems",
            "Select proximal, stochastic or second-order methods from problem structure",
            "State and check the assumptions behind convergence rates",
        ],
        "lesson_topics": [
            (
                "Convex sets and functions",
                "A set is convex when it contains every segment between its points, and a function is convex when f(λx + (1−λ)y) ≤ λf(x) + (1−λ)f(y) on a convex domain, which implies every local minimum is global.",
                "Convexity turns an optimisation problem into one with reliable algorithms and certificates, as in lasso, logistic regression and support vector machines.",
                "A function can look convex on a plot while failing the definition in a region that matters, and non-convexity is not cured by using a convex solver.",
            ),
            (
                "Duality",
                "The Lagrangian dual maximises the infimum of the Lagrangian over primal variables, giving a lower bound on the primal optimum that equals it under strong duality, guaranteed for convex problems satisfying a constraint qualification.",
                "Duality supplies certificates of optimality, sensitivity prices and dual formulations such as the SVM dual.",
                "Weak duality always holds but strong duality does not, and a positive duality gap indicates either non-convexity or a violated qualification condition.",
            ),
            (
                "KKT conditions",
                "The Karush-Kuhn-Tucker conditions require primal feasibility, dual feasibility, complementary slackness and stationarity of the Lagrangian for a local optimum under constraint qualifications.",
                "They characterise solutions of constrained estimation problems and underlie active-set and interior-point algorithms.",
                "KKT conditions are necessary but not sufficient without convexity, and complementary slackness says nothing about which inactive constraints are nearly active.",
            ),
            (
                "Constrained optimisation",
                "Constrained optimisation locates an optimum over a feasible set defined by equalities and inequalities, using projections, penalties or barrier methods when the constraint set is simple or structured.",
                "Constraints encode physical limits, budgets, fairness requirements and calibration conditions that a penalty alone cannot enforce exactly.",
                "Penalty methods only satisfy constraints in the limit, and projecting onto a non-convex feasible set can destroy the convergence guarantees of the underlying method.",
            ),
            (
                "Proximal methods",
                "Proximal methods minimise a smooth term plus a nonsmooth regulariser by iterating x_{k+1} = prox_{ηg}(x_k − η∇f(x_k)), where the proximal operator solves a small strongly convex subproblem.",
                "They handle l1, group and total-variation penalties while retaining convergence guarantees for composite objectives.",
                "The proximal operator must be computed accurately for the stated penalty, and using a generic solver inside each step can erase the method's advantage.",
            ),
            (
                "Coordinate descent",
                "Coordinate descent updates one block of variables at a time while holding the others fixed, and it converges for convex separable problems under conditions such as strong convexity or unique minimisers per block.",
                "It is highly effective for lasso and generalised linear models with sparse design matrices.",
                "Cyclic coordinate descent can stall on nonseparable nonsmooth problems, and random or greedy selection changes the convergence behaviour.",
            ),
            (
                "Stochastic gradients",
                "Stochastic gradient descent uses an unbiased mini-batch estimate of the gradient and converges at rate O(1/k) for strongly convex objectives with decaying step sizes, with variance controlled by batch size and averaging.",
                "It is the workhorse for large-scale and streaming estimation, where each pass over the data is expensive.",
                "A constant step size leaves a noise floor proportional to the gradient variance, and reporting the last iterate as if it were the optimum ignores that floor.",
            ),
            (
                "Acceleration",
                "Nesterov acceleration combines the current gradient step with an extrapolated point and improves the convergence rate for smooth convex objectives from O(1/k) to O(1/k²).",
                "It is used in large-scale convex regression and in proximal variants for sparse recovery.",
                "Acceleration is not monotone, so the objective can rise between iterates, and the momentum parameter depends on the objective's strong-convexity constant being known or estimated.",
            ),
            (
                "Second-order methods",
                "Second-order methods use curvature information through the Hessian or a quasi-Newton approximation, giving local quadratic convergence near an optimum for smooth strongly convex objectives.",
                "They reduce iteration counts for ill-conditioned problems, and limited-memory BFGS makes them feasible when the Hessian is too large to store.",
                "Forming and inverting a Hessian costs O(p³), and for stochastic objectives the Hessian estimate can be too noisy for the convergence theory to apply.",
            ),
            (
                "Nonsmooth optimisation",
                "Nonsmooth objectives require subgradients, proximal operators or smoothing, because the gradient may not exist at the optimum and a subgradient method can converge arbitrarily slowly.",
                "It covers l1 regularisation, quantile regression, hinge loss and constrained problems with active constraints.",
                "A subgradient is not a descent direction in general, so combining subgradient steps with a line search based on the directional derivative can fail.",
            ),
            (
                "Optimisation for statistics",
                "Statistical optimisation must account for the fact that the objective is random: the relevant guarantee is excess risk or parameter error, not only the optimisation gap on the observed sample.",
                "It connects early stopping, regularisation and algorithm stability to generalisation, and explains why a perfectly optimised empirical risk can overfit.",
                "Converging the training objective to machine precision can harm test performance, and an optimisation guarantee does not imply a statistical one without a uniform-convergence or stability argument.",
            ),
            (
                "Convergence rates",
                "A convergence rate describes how fast an algorithm's error decreases with iterations under assumptions such as L-smoothness, μ-strong convexity or bounded gradient noise, and the constants depend on condition number L/μ.",
                "Rates guide the choice between first-order, accelerated and second-order methods and predict the iteration budget needed for a target accuracy.",
                "A rate that assumes strong convexity can be meaningless for a flat or non-convex objective, and comparing rates without matching assumptions is not a fair comparison.",
            ),
        ],
        "references": [
            {"title": "Convex Optimization (Boyd and Vandenberghe, free PDF)", "url": "https://web.stanford.edu/~boyd/cvxbook/"},
            {"title": "EE364b Convex Optimization II lecture notes (free)", "url": "https://web.stanford.edu/class/ee364b/lectures.html"},
            {"title": "SciPy optimisation documentation", "url": "https://docs.scipy.org/doc/scipy/reference/optimize.html"},
            {"title": "Mathematics for Machine Learning (free book)", "url": "https://mml-book.github.io/"},
        ],
        "capstone": {
            "title": "An algorithm comparison under matched assumptions",
            "brief": "Implement gradient descent, accelerated gradient descent and a proximal method for a sparse regression problem, then measure iteration and wall-clock cost to a target accuracy across condition numbers and regularisation strengths, verifying the predicted rates.",
            "deliverables": [
                "A derivation of each method's convergence rate and assumptions",
                "A benchmark across condition numbers and penalty strengths",
                "Empirical rate estimates compared with theory",
                "A recommendation tied to problem structure and budget",
            ],
            "rubric": [
                "Assumptions are checked rather than assumed",
                "Comparisons use matched stopping criteria and budgets",
                "Empirical rates are estimated rigorously",
                "The recommendation follows from the measurements",
            ],
        },
        "notebook_title": "Optimisation algorithms in practice",
    },
    {
        "number": 45,
        "id": "distributed-data-processing",
        "title": "Distributed Data Processing",
        "level": "Expert",
        "track": "Data engineering",
        "description": (
            "How analytical workloads execute across many machines: partitioning, shuffles, joins and fault recovery "
            "in engines such as Spark. The course explains why a query that is fast on a laptop can fail at scale, and "
            "how to reason about cost, skew and correctness before running it."
        ),
        "prerequisites": [
            "SQL and Python data manipulation.",
            "Basic operating systems and file formats.",
            "Ability to read execution plans and logs.",
        ],
        "prerequisite_courses": [
            "sql-for-data-science",
            "python-for-data-science",
            "pandas-fundamentals",
        ],
        "outcomes": [
            "Explain partitioning, shuffles and stage boundaries in a distributed job",
            "Diagnose skew, spill and inefficient joins from execution metrics",
            "Choose file formats and join strategies for a workload",
            "Test distributed pipelines for correctness and reproducibility",
        ],
        "lesson_topics": [
            (
                "Partitioning",
                "Partitioning splits a dataset into independently processed chunks by hash, range or round-robin, and the partitioning key determines which operations remain local and which require data movement.",
                "Choosing a partition key that matches frequent joins or filters avoids repeated shuffles in large tables.",
                "Too many small partitions add scheduling overhead, while too few leave workers idle and concentrate memory pressure.",
            ),
            (
                "Shuffle",
                "A shuffle is an all-to-all redistribution of data by key across the network and disk, and it occurs at wide dependencies such as group-by, join and distinct.",
                "Understanding shuffle boundaries explains why a chain of transformations is split into stages and where spill and network cost arise.",
                "Shuffling a huge table before an early filter moves far more data than necessary, and the shuffle partition count silently determines task size.",
            ),
            (
                "Spark DataFrames",
                "A Spark DataFrame is a distributed, schema-aware table with lazy transformations and an optimizer that builds a physical plan from the logical plan.",
                "The DataFrame API lets analysts express joins and aggregations that Catalyst can optimise, unlike opaque Python user-defined functions.",
                "A Python UDF hides logic from the optimizer and serialises row by row, which can dominate runtime compared with built-in expressions.",
            ),
            (
                "Lazy evaluation",
                "Transformations in Spark are lazy: they build a directed acyclic graph of dependencies that is executed only when an action such as count, write or collect is called.",
                "Laziness allows the optimizer to combine filters, prune columns and choose join strategies before any data are read.",
                "Measuring runtime around transformations rather than actions misattributes cost, and calling collect on a large result defeats the purpose of distribution.",
            ),
            (
                "Broadcast joins",
                "A broadcast join replicates a small table to every executor and joins it against each partition of the large table, eliminating the shuffle of the large side.",
                "It is the right choice for dimension tables that fit comfortably in executor memory, such as product or region lookups.",
                "Broadcasting a table that exceeds the configured threshold can cause out-of-memory failures, and the planner's estimate may be wrong when statistics are stale.",
            ),
            (
                "Skew handling",
                "Skew occurs when a few join or aggregation keys hold a disproportionate share of rows, so one task processes far more data than its peers and becomes the stage bottleneck.",
                "Salting hot keys, splitting the skewed side or enabling adaptive skew-join handling balances the work across tasks.",
                "Increasing the partition count does not fix skew when a single key remains indivisible, and disabling skew handling to simplify the plan can turn a slow job into a failing one.",
            ),
            (
                "Fault tolerance",
                "Distributed engines recover from executor failure by recomputing lost partitions from lineage, or by reading checkpoints when lineage is too long or nondeterministic.",
                "Lineage makes a job resilient without replicating every intermediate result, while checkpointing limits recovery cost for iterative algorithms.",
                "Recomputation is only correct if transformations are deterministic, and a nondeterministic UDF or random split can produce different results after a failure.",
            ),
            (
                "Data locality",
                "Data locality describes whether a task reads data on the same node, the same rack or over the network, and schedulers trade waiting time against locality when placing tasks.",
                "Co-locating storage and compute, and partitioning tables on common filters, reduces network traffic for repeated queries.",
                "Forcing maximum locality with long scheduling delays can leave the cluster idle, and cloud object stores make true node locality rare.",
            ),
            (
                "Columnar formats",
                "Columnar formats such as Parquet and ORC store values by column, compress homogeneous data efficiently and support predicate and projection pushdown.",
                "Analytical queries that touch a few columns read far less data from columnar files than from row-oriented CSV or JSON.",
                "Writing many tiny files creates metadata and task overhead, and schema evolution in columnar files must be handled explicitly to avoid silent nulls.",
            ),
            (
                "Distributed SQL",
                "Distributed SQL engines plan a query into scans, joins, aggregations and exchanges, and the plan's join order and exchange placement determine most of its cost.",
                "Understanding the physical plan lets an analyst rewrite a query or add a statistic that changes a nested-loop join into a hash join.",
                "Trusting a SQL engine to choose the best plan without current statistics can produce a catastrophic join order that is invisible in the query text.",
            ),
            (
                "Cost models",
                "A cost model estimates cardinalities and per-operator costs from table and column statistics, and the optimizer uses those estimates to compare plans.",
                "Accurate statistics after large loads and partitions let the optimizer choose broadcast, sort-merge or shuffled hash joins sensibly.",
                "Stale or missing statistics make cardinality estimates wrong by orders of magnitude, and the resulting plan can be far worse than a hand-written alternative.",
            ),
            (
                "Testing distributed jobs",
                "Testing a distributed job requires small deterministic inputs, assertions on schema and row counts, checks for duplicate and missing keys, and a local or single-partition run before scaling.",
                "These tests catch join fan-out, null handling and nondeterministic ordering before an expensive cluster run.",
                "Comparing only aggregate totals can hide duplicated rows, and a job that passes on a uniform sample may fail on the skewed production distribution.",
            ),
        ],
        "references": [
            {"title": "Apache Spark documentation", "url": "https://spark.apache.org/docs/latest/"},
            {"title": "Spark SQL performance tuning guide", "url": "https://spark.apache.org/docs/latest/sql-performance-tuning.html"},
            {"title": "Resilient Distributed Datasets (free paper)", "url": "https://www.usenix.org/system/files/conference/nsdi12/nsdi12-final138.pdf"},
            {"title": "Apache Parquet documentation", "url": "https://parquet.apache.org/docs/"},
        ],
        "capstone": {
            "title": "A query that scales",
            "brief": "Take a slow multi-table analytical query, inspect its physical plan and stage metrics, then improve it through partitioning, broadcast or skew handling, documenting each change and its measured effect on shuffle volume and runtime.",
            "deliverables": [
                "The original query, plan and baseline metrics",
                "A sequence of optimisations with before-and-after measurements",
                "A correctness test that the optimised result matches the baseline",
                "A short guide to the decisions another analyst can reuse",
            ],
            "rubric": [
                "Diagnosis is based on metrics, not guesswork",
                "Each optimisation is isolated and measured",
                "Correctness is verified after optimisation",
                "The final design is justified against alternatives",
            ],
        },
        "notebook_title": "Distributed processing at scale",
    },
    {
        "number": 46,
        "id": "streaming-data-science",
        "title": "Streaming Data Science",
        "level": "Expert",
        "track": "Data engineering",
        "description": (
            "Analysis of unbounded data under latency and memory constraints: event-time processing, watermarks, "
            "windows, online statistics and approximate algorithms. The course also covers the operational "
            "properties that make a streaming result trustworthy, including exactly-once semantics, backpressure, "
            "state management and monitoring."
        ),
        "prerequisites": [
            "SQL and Python data processing.",
            "Distributed Data Processing or equivalent.",
            "Basic probability and statistics.",
        ],
        "prerequisite_courses": [
            "distributed-data-processing",
            "sql-for-data-science",
            "probability-fundamentals",
        ],
        "outcomes": [
            "Design event-time windows and watermark policies for late data",
            "Compute statistics incrementally without unbounded memory",
            "Choose approximate algorithms with quantified error",
            "Monitor freshness, lag and state growth in a streaming job",
        ],
        "lesson_topics": [
            (
                "The stream model",
                "A stream is an unbounded, possibly out-of-order sequence of events processed incrementally, so an algorithm must bound its memory and cannot revisit earlier events unless it persists state.",
                "Clickstreams, sensor feeds and transaction logs are analysed as streams when waiting for a complete batch would make the result useless.",
                "Treating a stream as a small batch by buffering everything defeats the latency goal and eventually exhausts memory.",
            ),
            (
                "Event time versus processing time",
                "Event time is when an event occurred, processing time is when it is observed, and the difference includes network delay, queueing and clock skew.",
                "Event-time windows answer business questions about when activity happened, while processing-time windows measure the pipeline itself.",
                "Computing a daily revenue window in processing time silently moves late-arriving transactions into the wrong day.",
            ),
            (
                "Watermarks",
                "A watermark is an estimate that no events older than a given timestamp will arrive, used to decide when a window is complete and state can be released.",
                "Heuristic, bounded-out-of-orderness watermarks trade latency against completeness for event-time aggregations.",
                "A watermark is a heuristic rather than a guarantee, and dropping everything below it without recording late arrivals hides data loss.",
            ),
            (
                "Windows",
                "Windows group events into finite scopes: tumbling windows do not overlap, sliding windows overlap by a fixed step and session windows merge on inactivity gaps.",
                "The window type determines whether a metric is a disjoint period total, a moving average or a user-session measure.",
                "Overlapping sliding windows double-count events if an analyst sums window totals, and session windows require a keyed state with a timeout policy.",
            ),
            (
                "Online statistics",
                "Online statistics update a summary with each event, using numerically stable recurrences such as Welford's algorithm for mean and variance, or exponentially weighted moving averages when recency matters.",
                "They support live dashboards and drift detection without storing the full history.",
                "The naive variance update subtracts two large nearly equal quantities and loses precision, and a fixed learning rate tracks drift but never averages away noise.",
            ),
            (
                "Approximate algorithms",
                "Approximate algorithms trade exactness for bounded memory: HyperLogLog estimates cardinality, count-min sketches estimate frequencies and t-digest estimates quantiles, each with a stated error guarantee.",
                "They make high-cardinality monitoring feasible, such as unique users or 99th-percentile latency over a stream.",
                "Approximate estimates must not be used for billing or auditing without accounting for their error, and merging sketches can widen error beyond the single-sketch bound.",
            ),
            (
                "Exactly-once semantics",
                "Exactly-once processing means each input event affects the output once despite retries or failures, achieved through checkpointed source offsets, deterministic state updates and transactional or idempotent sinks.",
                "It is required for financial ledgers, billing and any pipeline where duplicate records change the answer.",
                "Exactly-once is an end-to-end property: a replayable source with a nontransactional sink yields duplicates no matter what the engine claims.",
            ),
            (
                "Backpressure",
                "Backpressure is the mechanism by which a slow downstream operator signals upstream producers to reduce their rate, preventing unbounded queue growth.",
                "It protects a pipeline during traffic spikes or a slow external service, at the cost of increased latency.",
                "Increasing buffer sizes to suppress backpressure only postpones the failure and raises end-to-end latency.",
            ),
            (
                "State stores",
                "A state store persists keyed operator state, such as running aggregates or session buffers, and may be held in memory, on local disk or in a changelog for recovery.",
                "It enables joins, deduplication and sessionisation that require remembering earlier events per key.",
                "State without a time-to-live grows forever as new keys arrive, and a state store that is not checkpointed loses its contents on failure.",
            ),
            (
                "Monitoring streaming analyses",
                "Streaming monitoring tracks consumer lag, watermark delay, late-event counts, throughput, checkpoint duration and state size, because correctness degrades before a job visibly fails.",
                "A dashboard that alerts on growing lag and watermark delay catches freshness problems before downstream reports are wrong.",
                "Monitoring only CPU and memory misses the characteristic failures of streaming jobs, which are lag, stale watermarks and unbounded state.",
            ),
        ],
        "references": [
            {"title": "The Dataflow Model (free Google Research paper)", "url": "https://research.google/pubs/pub43864/"},
            {"title": "Apache Flink documentation", "url": "https://nightlies.apache.org/flink/flink-docs-stable/"},
            {"title": "Apache Kafka documentation", "url": "https://kafka.apache.org/documentation/"},
            {"title": "Apache Beam documentation", "url": "https://beam.apache.org/documentation/"},
        ],
        "capstone": {
            "title": "An event-time pipeline with measured error",
            "brief": "Build a streaming aggregation over a public event feed, inject late and duplicate events, and measure how watermark policy, window type and approximate data structures affect freshness and accuracy against an exact batch recomputation.",
            "deliverables": [
                "A pipeline with documented event-time and watermark semantics",
                "A fault-injection test covering late and duplicated events",
                "A comparison of streaming results with exact batch results",
                "A monitoring panel for lag, watermark delay and state size",
            ],
            "rubric": [
                "Event-time and processing-time choices are justified",
                "Approximation error is measured, not ignored",
                "Failure and replay behaviour is tested",
                "Monitoring covers the failure modes that matter",
            ],
        },
        "notebook_title": "Streaming analysis and its limits",
    },
    {
        "number": 47,
        "id": "data-engineering-for-scientists",
        "title": "Data Engineering for Scientists",
        "level": "Expert",
        "track": "Data engineering",
        "description": (
            "The infrastructure that makes scientific data usable by a team over years: lakes and lakehouse table "
            "formats, orchestration, lineage, schema evolution, quality contracts and access control. The course "
            "treats reproducibility and cost as engineering requirements rather than afterthoughts."
        ),
        "prerequisites": [
            "SQL, Python and file-format experience.",
            "Distributed Data Processing or equivalent.",
            "Familiarity with version control and command-line tools.",
        ],
        "prerequisite_courses": [
            "distributed-data-processing",
            "sql-for-data-science",
            "data-cleaning",
            "python-for-data-science",
        ],
        "outcomes": [
            "Design a lakehouse layout with transactional table formats",
            "Specify orchestration, lineage and quality contracts for a pipeline",
            "Plan schema evolution and access control without breaking consumers",
            "Estimate cost and write an incident response plan",
        ],
        "lesson_topics": [
            (
                "Data lakes",
                "A data lake stores raw and processed files in cheap object storage with schema applied on read, so it accepts diverse data without an upfront warehouse model.",
                "It gives a team one repository for logs, images, exports and experimental data that can be queried by multiple engines.",
                "Without cataloguing, ownership and retention rules, a lake becomes a swamp of duplicated and undocumented files.",
            ),
            (
                "Lakehouse architecture",
                "A lakehouse adds ACID transactions, cataloguing and warehouse-style metadata on top of object storage, combining cheap storage with reliable table semantics.",
                "It lets scientific teams run SQL and DataFrame workloads over the same governed tables without copying data into a separate warehouse.",
                "Calling a collection of Parquet files a lakehouse without a transactional table layer leaves readers exposed to partial writes and inconsistent snapshots.",
            ),
            (
                "Table formats",
                "Table formats such as Delta Lake and Apache Iceberg maintain a transaction log and snapshot metadata over data files, enabling atomic commits, time travel and concurrent readers.",
                "They support reproducible analysis against a snapshot identifier and safe backfills that replace partitions atomically.",
                "The log and the data files must be maintained together, and deleting old files without respecting snapshot retention breaks time travel and concurrent queries.",
            ),
            (
                "Orchestration",
                "An orchestrator schedules tasks as a dependency graph, handles retries and backfills and records run status and parameters.",
                "Airflow, Dagster and Prefect coordinate ingestion, transformation and validation steps that must run in a defined order.",
                "Retrying a task that is not idempotent duplicates data, and a backfill that ignores downstream dependencies produces inconsistent tables.",
            ),
            (
                "Lineage",
                "Lineage records which inputs, code and jobs produced an output, ideally at column granularity, so impact and provenance can be traced.",
                "It answers what breaks if a source column changes and which dataset version a published figure used.",
                "A lineage graph built only from table names misses column-level changes, and stale lineage is worse than none because it invites false confidence.",
            ),
            (
                "Schema evolution",
                "Schema evolution adds, renames, widens or drops columns under compatibility rules, and the table format and consumers must agree on whether old readers can still read new data.",
                "It lets a producer add a measurement without rewriting history or breaking dashboards.",
                "Dropping or retyping a column in place can silently turn values into nulls, and renaming without updating downstream contracts breaks consumers at read time.",
            ),
            (
                "Data quality contracts",
                "A data quality contract is an explicit, tested agreement between producer and consumer covering schema, nullability, ranges, uniqueness, freshness and acceptable failure behaviour.",
                "Contracts turn tacit expectations into automated checks that stop a pipeline before bad data reaches a model or report.",
                "A contract that checks only row counts misses distribution shift, and checks run after publication cannot prevent downstream contamination.",
            ),
            (
                "Governance",
                "Governance assigns ownership, classification, retention and permitted use to datasets, with audit trails for access and change.",
                "It makes sensitive data discoverable with its restrictions attached, rather than relying on informal knowledge.",
                "Governance that exists only as a policy document without enforcement degrades into a catalogue of intentions.",
            ),
            (
                "Access control",
                "Access control grants or denies access by role, attribute or row and column policy, following least privilege and separating production from exploratory permissions.",
                "Row-level and column-level policies let a team share a table while protecting identifiers or restricting regions.",
                "Granting broad table access and relying on analysts to filter sensitive columns is not access control, and stale permissions accumulate silently.",
            ),
            (
                "Reproducibility",
                "Reproducibility in a data platform means a result can be regenerated from a recorded snapshot, code revision, parameters and environment, not merely from the latest table.",
                "Pinning snapshot IDs and container images lets a reviewer rerun an analysis after upstream data have changed.",
                "Querying 'latest' in a published analysis makes the result unreproducible as soon as the next load arrives.",
            ),
            (
                "Cost",
                "Platform cost comes from storage, compute, egress and metadata operations, and it is driven by file sizes, partitioning, scan volume and idle clusters.",
                "Compacting small files, pruning partitions and choosing the right compute size reduce cost without changing results.",
                "Optimising only storage price ignores repeated full scans, which usually dominate the bill for analytical workloads.",
            ),
            (
                "Incident response",
                "Incident response for data pipelines detects a failure, triages its scope, stops or isolates bad outputs, communicates impact and records a blameless postmortem with corrective actions.",
                "A freshness alert and a documented rollback to the last good snapshot limit harm when a source or transformation breaks.",
                "Deleting or overwriting the evidence during recovery prevents a root-cause analysis, and a postmortem that names individuals rather than system causes repeats the failure.",
            ),
        ],
        "references": [
            {"title": "Delta Lake protocol specification", "url": "https://github.com/delta-io/delta/blob/master/PROTOCOL.md"},
            {"title": "Apache Iceberg specification", "url": "https://iceberg.apache.org/spec/"},
            {"title": "OpenLineage specification", "url": "https://openlineage.io/docs/"},
            {"title": "Apache Airflow documentation", "url": "https://airflow.apache.org/docs/"},
        ],
        "capstone": {
            "title": "A governed scientific data platform",
            "brief": "Design and implement a small lakehouse for a research group, with ingestion orchestration, snapshot-based reproducibility, column-level lineage, quality contracts and role-based access, then estimate its monthly cost and write an incident runbook.",
            "deliverables": [
                "A table-format layout with partitioning and retention policy",
                "An orchestrated pipeline with idempotent tasks and backfills",
                "Quality contract tests and a lineage graph",
                "A cost estimate and an incident response runbook",
            ],
            "rubric": [
                "Storage, table format and partitioning choices are justified",
                "Reproducibility is demonstrated from a snapshot",
                "Contracts and access controls are enforced, not described",
                "Cost and failure modes are quantified",
            ],
        },
        "notebook_title": "Building a governed data platform",
    },
    {
        "number": 48,
        "id": "scientific-computing",
        "title": "Scientific Computing",
        "level": "Expert",
        "track": "Research",
        "description": (
            "The numerical foundations of computational science: floating-point arithmetic, conditioning and "
            "stability, sparse linear algebra, spectral methods, parallelism and random number generation. The "
            "course treats validation of scientific code as a first-class skill, demonstrated through convergence "
            "studies and manufactured solutions."
        ),
        "prerequisites": [
            "Calculus, linear algebra and ordinary differential equations.",
            "Programming in Python, including NumPy.",
            "Basic numerical analysis is helpful but not required.",
        ],
        "prerequisite_courses": [
            "mathematics-for-data-science",
            "numpy-fundamentals",
            "python-for-data-science",
        ],
        "outcomes": [
            "Analyse floating-point error and distinguish conditioning from stability",
            "Choose sparse representations and solvers for a structured problem",
            "Design reproducible numerical experiments with convergence checks",
            "Validate scientific code against analytic and manufactured solutions",
        ],
        "lesson_topics": [
            (
                "Floating point",
                "IEEE 754 floating-point numbers have finite precision, with machine epsilon near 2.2e-16 for binary64, a subnormal range, and rounding at every operation that produces a relative error no larger than half an ulp.",
                "Understanding representation explains why 0.1 + 0.2 is not 0.3 and why accumulating millions of small values loses accuracy.",
                "Comparing floating-point results with == is unreliable, and assuming increasing precision always improves an answer ignores the cost of cancellation.",
            ),
            (
                "Numerical stability",
                "An algorithm is numerically stable when the computed result is the exact result of a nearby problem, with relative error bounded by a modest factor times machine epsilon.",
                "Stable recurrences and pivoting keep small input errors from being amplified, as in Gaussian elimination with partial pivoting.",
                "Stability is a property of the algorithm, not the problem, and a stable method can still return a poor answer for an ill-conditioned problem.",
            ),
            (
                "Conditioning",
                "The condition number of a problem measures the relative change in the solution per relative change in the input; for a linear system it is κ(A) = ||A|| ||A⁻¹|| in a chosen norm.",
                "It predicts how many digits of the solution can be trusted and whether a solver needs higher precision.",
                "A large condition number does not mean the algorithm is wrong, and a small residual does not imply a small solution error when the system is ill-conditioned.",
            ),
            (
                "Sparse matrices",
                "A sparse matrix stores only its nonzero entries, using formats such as CSR for row access, CSC for column access and COO for assembly, with memory proportional to the number of nonzeros.",
                "Finite-difference, finite-element and graph problems produce matrices with millions of rows but only a few nonzeros per row.",
                "Converting formats inside an inner loop destroys performance, and factorising a sparse matrix can create far more nonzeros than the original through fill-in.",
            ),
            (
                "Linear solvers",
                "Direct solvers factorise a matrix into triangular systems, while iterative solvers such as conjugate gradient for symmetric positive definite systems and GMRES for general systems approach the solution through repeated matrix-vector products.",
                "Iterative methods exploit sparsity and matrix-free operators, while direct methods are robust for small or dense problems and repeated right-hand sides.",
                "Conjugate gradient requires symmetry and positive definiteness, and an iterative solver stopped on an absolute residual tolerance can return a solution with large relative error.",
            ),
            (
                "Eigenproblems",
                "Eigenvalue problems seek vectors v and scalars λ with Av = λv, and the choice of algorithm depends on symmetry, the part of the spectrum required and whether the matrix is sparse.",
                "Power iteration finds the dominant eigenpair, Lanczos and Arnoldi methods compute extremal eigenpairs of sparse matrices, and dense QR handles small symmetric problems.",
                "The eigenvectors of a non-symmetric matrix need not be orthogonal, and eigenvalue condition numbers can be enormous even when the matrix is well-conditioned for solving.",
            ),
            (
                "FFT intuition",
                "The fast Fourier transform computes the discrete Fourier transform in O(n log n) instead of O(n²) by recursively combining even and odd samples, exploiting periodicity and symmetry.",
                "It accelerates convolution, spectral derivatives and signal filtering, and the convolution theorem turns a costly convolution into pointwise multiplication.",
                "Circular convolution from the DFT differs from linear convolution unless the signal is zero-padded, and sampling below the Nyquist rate aliases frequencies irreversibly.",
            ),
            (
                "Parallel computing",
                "Parallel computing divides work across processing units, and its speedup is bounded by Amdahl's law, which limits gains from the serial fraction, and by communication and synchronisation overhead.",
                "Shared-memory threads, distributed processes and GPU kernels each suit different granularities of scientific workload.",
                "A parallel program with a race condition can pass tests and produce wrong results intermittently, and parallel reductions change the order of floating-point summation and therefore the result.",
            ),
            (
                "Random number quality",
                "A pseudo-random generator produces a deterministic sequence with a finite period and statistical structure, and parallel use requires independent streams rather than one seed per worker.",
                "PCG, Philox and counter-based generators provide reproducible, high-quality streams for simulation and randomised algorithms.",
                "Seeding each parallel worker with a consecutive integer can create correlated streams, and a generator's period can be exhausted by a long simulation.",
            ),
            (
                "Simulation design",
                "A simulation study specifies the estimand, data-generating process, algorithm, performance metric and replication count before running, so its results answer a defined question.",
                "Well-designed simulations compare estimators across realistic conditions and report Monte Carlo standard errors.",
                "Running one replicate per configuration and reading the winning condition confounds Monte Carlo noise with method performance.",
            ),
            (
                "Numerical experiments",
                "A numerical experiment varies a control parameter such as grid spacing or tolerance and estimates the observed order of convergence from error ratios or log-log slopes.",
                "Convergence studies reveal implementation errors that a single successful run would hide.",
                "A refinement study that never reaches the asymptotic regime estimates a misleading slope, and comparing errors without a common norm or reference solution is meaningless.",
            ),
            (
                "Validating scientific code",
                "Validation establishes that code solves the intended equations correctly, using unit tests, analytic solutions, the method of manufactured solutions and cross-code comparison.",
                "Manufactured solutions inject a known function into the equations to verify the discretisation's observed order on a nontrivial problem.",
                "Agreement with one reference case does not validate a code outside that regime, and a plausible plot is not evidence that the implementation is correct.",
            ),
        ],
        "references": [
            {"title": "What Every Computer Scientist Should Know About Floating-Point Arithmetic (Goldberg, free)", "url": "https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html"},
            {"title": "SciPy lectures: scientific computing with Python (free)", "url": "https://scipy-lectures.org/"},
            {"title": "LAPACK user guide", "url": "https://www.netlib.org/lapack/lug/"},
            {"title": "Fundamentals of Numerical Computation (free online book)", "url": "https://tobydriscoll.net/fnc-julia/frontmatter.html"},
        ],
        "capstone": {
            "title": "A verified numerical solver",
            "brief": "Implement a solver for a boundary-value or linear-algebra problem, verify its observed order of convergence with a manufactured solution, and characterise how conditioning and floating-point precision limit the attainable accuracy.",
            "deliverables": [
                "A documented discretisation and solver implementation",
                "A convergence study with estimated orders",
                "A conditioning experiment spanning well- and ill-conditioned cases",
                "A validation report with tests that can be rerun",
            ],
            "rubric": [
                "The manufactured solution tests the full discretisation",
                "Convergence orders are estimated with uncertainty",
                "Conditioning and stability are distinguished correctly",
                "Failure regimes are reported, not suppressed",
            ],
        },
        "notebook_title": "Numerical methods and validation",
    },
    {
        "number": 49,
        "id": "prescriptive-analytics",
        "title": "Prescriptive Analytics",
        "level": "Expert",
        "track": "Machine learning",
        "description": (
            "Moving from prediction to action: decision theory, utility, optimisation under uncertainty and the "
            "evaluation of policies before and after deployment. The course covers linear, integer and stochastic "
            "programming, simulation, robust and multi-objective decisions, value of information and the human "
            "systems in which recommendations are used."
        ),
        "prerequisites": [
            "Probability, statistical inference and optimisation basics.",
            "Machine learning for prediction and evaluation.",
            "Ability to formulate and solve a mathematical program.",
        ],
        "prerequisite_courses": [
            "probability-fundamentals",
            "feature-engineering",
            "advanced-statistical-modeling",
            "business-analytics",
        ],
        "outcomes": [
            "Formulate a decision problem with explicit actions, uncertainty and utility",
            "Solve linear, integer and stochastic programs and interpret their solutions",
            "Quantify the value of information and the cost of robustness",
            "Evaluate a deployed policy without confusing luck with decision quality",
        ],
        "lesson_topics": [
            (
                "Decision theory",
                "Decision theory formalises choice under uncertainty as maximising expected utility over actions a ∈ A, with the expectation taken over a probability model p(y | a, x) of outcomes.",
                "It separates the probability model from the value judgment, making both assumptions available for audit and challenge.",
                "Maximising an outcome under a point prediction ignores uncertainty, and an action that is optimal under the model can be catastrophic under a plausible alternative.",
            ),
            (
                "Utility",
                "A utility function encodes preferences over outcomes, and under the axioms of completeness, transitivity, continuity and independence it is unique only up to a positive affine transformation.",
                "Risk aversion is represented by a concave utility, and the curvature determines how much a decision-maker will pay to avoid variance.",
                "Treating money as linear utility is not a neutral default, because the function embodies whose preferences and which time horizon are being optimised.",
            ),
            (
                "Optimisation under uncertainty",
                "Optimisation under uncertainty chooses an action before outcomes are realised, optimising an expectation, a risk measure or a chance constraint according to an explicit decision criterion.",
                "Inventory, pricing, capacity and portfolio decisions are made before demand or returns are known.",
                "Substituting the mean scenario for the distribution, the flaw of averages, can yield a decision that is infeasible or inferior in every realised scenario.",
            ),
            (
                "Linear programming",
                "A linear program minimises a linear objective subject to linear equality and inequality constraints, solved by simplex or interior-point methods, with an optimum at a vertex when one exists.",
                "Resource allocation, blending, transportation and scheduling relaxations are naturally linear programs.",
                "Rounding a continuous LP solution to integer values can violate constraints and be far from the optimal integer plan.",
            ),
            (
                "Integer programming",
                "An integer program restricts some or all variables to integers, and branch-and-bound proves optimality by combining LP relaxation bounds with branching on fractional variables; many such problems are NP-hard.",
                "Scheduling, facility location, routing and assignment require indivisible decisions that linear programs cannot represent.",
                "A solver's optimal status can mean optimal within a gap tolerance rather than exactly, and a model missing a necessary constraint returns an infeasible or absurd plan.",
            ),
            (
                "Stochastic optimisation",
                "Stochastic programming represents uncertainty through scenarios and optimises expected cost, either as one large program or through sample average approximation and decomposition.",
                "Two-stage models choose here-and-now capacity and then recourse actions after uncertainty resolves, as in power procurement and disaster relief.",
                "Scenario generation that ignores correlation or tail events produces an objective that is precise about the wrong distribution.",
            ),
            (
                "Simulation for decisions",
                "Discrete-event and Monte Carlo simulation evaluate a policy by sampling outcomes, with precision improving as 1/sqrt(N), so variance reduction and common random numbers matter.",
                "It evaluates queueing, inventory and risk policies that have no tractable closed form.",
                "Using simulation output as ground truth without validating the simulator against data, or reporting one run without Monte Carlo error, overstates confidence.",
            ),
            (
                "Robust decisions",
                "Robust optimisation chooses an action that performs acceptably for every realisation in an uncertainty set, trading expected performance for a worst-case guarantee.",
                "It is used when the distribution is unknown or tail losses are unacceptable, such as supply-chain disruption planning.",
                "An oversized uncertainty set makes every action look equally bad, and a robust model chosen without data can be far more conservative than the decision warrants.",
            ),
            (
                "Value of information",
                "The expected value of perfect information is the difference between expected utility when the uncertain quantity is revealed and expected utility without it, and it upper-bounds what should be paid to learn.",
                "It prioritises experiments, surveys and sensors by how much the decision could improve.",
                "EVPI values perfect information and overstates an imperfect study, and a positive EVPI does not establish that the study is affordable or feasible.",
            ),
            (
                "Multi-objective decisions",
                "Multi-objective decisions seek Pareto-efficient actions, where no objective can improve without worsening another, and a scalarisation or explicit preference model selects among them.",
                "It is used for cost versus accuracy, fairness versus profit and speed versus risk.",
                "Weighted sums cannot reach points on a non-convex Pareto frontier, and the weights are value judgments that must be stated rather than buried in code.",
            ),
            (
                "Human-in-the-loop decisions",
                "Human-in-the-loop systems combine algorithmic recommendations with human judgement, and their performance depends on how information, incentives and accountability are designed.",
                "It is used in clinical triage, credit review and content moderation, where stakes or ambiguity require escalation.",
                "Automation bias makes reviewers defer to a confident model, so a human check without disagreement incentives becomes a rubber stamp.",
            ),
            (
                "Evaluating decisions",
                "Decision evaluation uses realised outcomes, counterfactual estimates or policy value on held-out data, and it must account for the policy's effect on the data it later observes.",
                "Off-policy evaluation and controlled experiments assess policies before deployment, with overlap diagnostics to check that the logged data can support the comparison.",
                "Judging a decision only by its realised outcome rewards luck, because a sound decision can have a bad outcome and a reckless one can succeed.",
            ),
        ],
        "ethical_note": (
            "Prescriptive systems allocate scarce resources and can deny or grant opportunities; document the "
            "objective, whose utility it represents, the constraints and the appeal path, and test for disparate "
            "impact before deployment."
        ),
        "references": [
            {"title": "Algorithms for Decision Making (free book)", "url": "https://algorithmsbook.com/"},
            {"title": "Convex Optimization (Boyd and Vandenberghe, free PDF)", "url": "https://web.stanford.edu/~boyd/cvxbook/"},
            {"title": "Reinforcement Learning: An Introduction (free book)", "url": "http://incompleteideas.net/book/the-book-2nd.html"},
            {"title": "SciPy optimisation documentation", "url": "https://docs.scipy.org/doc/scipy/reference/optimize.html"},
        ],
        "capstone": {
            "title": "A decision model with an uncertainty audit",
            "brief": "Formulate a real allocation or scheduling decision as a mathematical program, estimate its uncertainty from data, and compare expected-value, stochastic, robust and simple heuristic policies under simulation, including the value of information and the effect of a wrong objective.",
            "deliverables": [
                "A decision model with actions, constraints, uncertainty and utility stated separately",
                "Solutions under expected-value, stochastic and robust formulations",
                "A simulation comparison with Monte Carlo error",
                "An ethical review of the objective and its distributional effects",
            ],
            "rubric": [
                "The objective is justified rather than inherited from the data",
                "Uncertainty is represented and propagated correctly",
                "Policy comparisons account for simulation noise",
                "Distributional and ethical consequences are examined",
            ],
        },
        "notebook_title": "From prediction to decision",
    },
    {
        "number": 50,
        "id": "research-methods",
        "title": "Research Methods",
        "level": "Expert",
        "track": "Research",
        "description": (
            "How to produce research that others can trust: framing a question and estimand, reviewing evidence, "
            "pre-registering analyses, measuring constructs validly and reporting openly. The course treats critique, "
            "replication and research ethics as part of the method rather than as administrative overhead."
        ),
        "prerequisites": [
            "Statistical inference and study design.",
            "Experience conducting and writing an empirical analysis.",
            "Familiarity with version control and reproducible notebooks.",
        ],
        "prerequisite_courses": [
            "statistical-inference",
            "experimental-design",
            "causal-inference",
        ],
        "outcomes": [
            "Translate a research idea into a precise question and estimand",
            "Design a study with justified sampling, power and measurement",
            "Write a pre-registration and a reproducible analysis plan",
            "Critique and report research with appropriate uncertainty and limitations",
        ],
        "lesson_topics": [
            (
                "The scientific method",
                "The scientific method is a cycle of theory, prediction, observation, critique and revision in which claims are exposed to tests that could refute them rather than confirmed by selected evidence.",
                "It distinguishes a research programme that accumulates reliable knowledge from one that accumulates supportive anecdotes.",
                "A study designed only to confirm a preferred hypothesis cannot distinguish the hypothesis from the analyst's choices.",
            ),
            (
                "Research questions and estimands",
                "A research question names the population, the intervention or exposure, the comparator, the outcome and the time horizon, and the estimand makes the target quantity precise enough to estimate.",
                "The PICO-style structure turns a vague interest in a treatment into a specific effect that a design can identify.",
                "Changing the estimand after seeing the data, such as switching from a population effect to a subgroup effect, invalidates the original inference.",
            ),
            (
                "Literature review",
                "A literature review systematically searches, appraises and synthesises prior evidence, documenting the search strategy, inclusion criteria and the risk of bias in each source.",
                "It prevents duplicating known work and locates the gap that the new study is designed to fill.",
                "A review that cites only studies supporting the author's position is advocacy, and a search without documented criteria cannot be reproduced or updated.",
            ),
            (
                "Pre-registration",
                "Pre-registration records the research question, design, primary outcome, analysis plan and stopping rule before data collection or unblinding, creating a public distinction between confirmatory and exploratory work.",
                "It limits selective reporting and lets readers see which analyses were planned and which were added.",
                "A pre-registration written after data access, or one so vague that any analysis fits, provides no protection against researcher degrees of freedom.",
            ),
            (
                "Measurement validity",
                "Measurement validity concerns whether an instrument measures the intended construct, encompassing content, construct, criterion and face validity, plus reliability and measurement error.",
                "A survey scale, a diagnostic test or a proxy variable must be validated for the population and purpose before its associations are interpreted.",
                "A reliable measure can be consistently wrong, and using a proxy as if it were the construct silently changes the research question.",
            ),
            (
                "Sampling and power",
                "Sampling determines which population a study can speak to, and power is the probability of detecting an effect of a specified size at a given significance level, computed before data collection from assumed variances and design effects.",
                "Probability sampling supports population inference, while purposive sampling supports mechanism or feasibility claims with explicitly limited scope.",
                "Post hoc power calculated from the observed effect is a transformation of the p-value and adds no information about whether the study was adequately designed.",
            ),
            (
                "Reproducibility",
                "Reproducibility is the ability to obtain the same result from the same data and analysis, while replicability is the ability to obtain consistent findings from new data, and the two require different evidence.",
                "A reproducible analysis records data versions, code, environment and random seeds so that computational errors can be separated from substantive disagreement.",
                "A result can be reproducible and still fail to replicate, so computational reproducibility is necessary but not sufficient for trustworthy knowledge.",
            ),
            (
                "Open science",
                "Open science shares data, code, materials and reports under licences and access conditions that respect consent and privacy, with the goal of making evidence inspectable and reusable.",
                "Registered reports, preprints and data repositories shorten the path from result to scrutiny and reduce publication bias.",
                "Sharing identifiable or inadequately consented data can harm participants, and an open licence does not resolve the ethical obligation to minimise that risk.",
            ),
            (
                "Peer review and critique",
                "Peer review is structured expert critique of methods, evidence and claims, and it is more reliable when reviewers assess preregistered criteria and report specific, actionable weaknesses.",
                "It improves a paper before publication and helps readers calibrate trust in a claim.",
                "Review that focuses on novelty or rhetoric rather than identification and measurement lets serious methodological flaws pass.",
            ),
            (
                "Writing a research report",
                "A research report states the question and estimand, the design and analysis, the results with uncertainty, the limitations and the conditions under which the conclusion would fail.",
                "A structured report lets a reader reconstruct the analysis and judge whether the evidence supports the claim.",
                "Reporting only significant results and omitting the analyses that did not work converts a research report into a selective advertisement.",
            ),
        ],
        "ethical_note": (
            "Research on people requires informed consent, minimisation of harm and honest reporting of null and "
            "adverse results; fabricating, p-hacking or selectively reporting evidence violates the trust that makes "
            "scientific knowledge possible."
        ),
        "references": [
            {"title": "The Turing Way: a handbook for reproducible research (free)", "url": "https://the-turing-way.netlify.app/"},
            {"title": "Research Methods Knowledge Base (free online textbook)", "url": "https://conjointly.com/kb/"},
            {"title": "Reproducibility and Replicability in Science (NASEM, free to read)", "url": "https://nap.nationalacademies.org/catalog/25303/reproducibility-and-replicability-in-science"},
            {"title": "CONSORT 2010 statement", "url": "https://www.consort-statement.org/consort-2010"},
        ],
        "capstone": {
            "title": "A registered research protocol and pilot",
            "brief": "Develop a research question and estimand, conduct a documented literature search, write a pre-registration with a sampling and power plan, and execute a pilot analysis that separates planned from exploratory findings.",
            "deliverables": [
                "A literature search protocol with inclusion criteria",
                "A pre-registration covering design, outcomes and analysis",
                "A pilot analysis with a reproducibility package",
                "A critical reflection on measurement, ethics and limitations",
            ],
            "rubric": [
                "The question and estimand are precise and answerable",
                "The search and appraisal process is reproducible",
                "Planned and exploratory analyses are clearly distinguished",
                "Ethical and measurement limitations are addressed honestly",
            ],
        },
        "notebook_title": "Designing and reporting research",
    },
]