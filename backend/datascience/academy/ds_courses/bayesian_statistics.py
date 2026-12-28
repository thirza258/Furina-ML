"""Course 26: Bayesian Statistics.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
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
}
