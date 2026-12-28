"""Course 3: Probability Fundamentals.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 3,
    "id": "probability-fundamentals",
    "title": "Probability Fundamentals",
    "level": "Fundamental",
    "track": "Foundations",
    "description": (
        "A first course in probability for data analysts: events, conditional probability, independence, "
        "Bayes' theorem and the distributions that appear most often in applied work. Every concept is tied "
        "to a calculation you can check."
    ),
    "prerequisites": ["Basic algebra.", "Mathematics for Data Science or equivalent."],
    "prerequisite_courses": ["mathematics-for-data-science"],
    "outcomes": [
        "Compute probabilities for unions, intersections and complements",
        "Use conditional probability and Bayes' theorem correctly",
        "Recognise common discrete and continuous distributions",
        "Explain what independence does and does not imply",
    ],
    "lesson_topics": [
        ("Sample spaces and events", "A sample space lists every possible outcome, and an event is a subset of those outcomes.", "Defining the sample space before calculating prevents double-counting and ambiguous denominators.", "Using the population as the denominator for a subgroup event inflates or deflates the rate.",),
        ("Probability rules", "The addition and multiplication rules combine probabilities of unions, intersections and complements.", "The complement rule often gives the fastest route to “at least one” probabilities.", "Adding probabilities of overlapping events double-counts the intersection.",),
        ("Conditional probability", "Conditional probability is the probability of an event given that another event is known to have occurred.", "Rates within groups, such as churn among new customers, are conditional probabilities and must name the group.", "Conditioning on a collider or a post-treatment variable can create a spurious association.",),
        ("Independence and dependence", "Two events are independent when knowing one does not change the probability of the other.", "Independence justifies multiplying probabilities, which underlies many variance and likelihood calculations.", "Zero correlation does not imply independence; independence is a stronger statement.",),
        ("Bayes theorem", "Bayes' theorem updates a prior probability with the likelihood of the observed evidence to produce a posterior.", "A test with high sensitivity and specificity can still have a low positive predictive value when the condition is rare.", "Confusing the probability of evidence given disease with the probability of disease given evidence is the base-rate fallacy.",),
        ("Random variables", "A random variable assigns a numeric value to each outcome and has a distribution induced by the underlying probabilities.", "Modelling a count as a random variable lets you calculate its expected value and variance under stated assumptions.", "Treating a realised value as if it were the expected value ignores sampling variability.",),
        ("Discrete distributions", "Discrete distributions such as the binomial and Poisson assign probability mass to countable outcomes.", "The binomial describes successes in fixed trials, while the Poisson describes counts in an interval under a rate assumption.", "Using a Poisson model when the variance greatly exceeds the mean ignores overdispersion.",),
        ("Continuous distributions", "Continuous distributions assign probability through densities, so intervals rather than single points carry probability.", "The normal, exponential and gamma distributions model different shapes of continuous variation.", "Reading a density value as a probability is a unit error; density is probability per unit of x.",),
        ("The normal distribution and the central limit theorem", "The central limit theorem says that sums or means of many independent terms tend toward a normal shape under suitable conditions.", "It justifies normal approximations for sample means in large samples, not for the raw population.", "The theorem does not make the underlying data normal, and it does not rescue dependent observations.",),
        ("Simulating probability", "Simulation approximates a probability distribution by repeatedly generating random outcomes.", "A simulation with a fixed seed can check an analytic calculation and expose mistakes in the derivation.", "Reporting a simulation without its seed, sample size or code makes the result unreproducible.",),
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "SciPy probability distributions", "url": "https://docs.scipy.org/doc/scipy/reference/stats.html"},
        {"title": "Seeing Theory (visual probability)", "url": "https://seeing-theory.brown.edu/"},
    ],
    "capstone": None,
    "notebook_title": "Probability by simulation",
}
