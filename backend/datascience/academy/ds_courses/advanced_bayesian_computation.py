"""Course 38: Advanced Bayesian Computation.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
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
}
