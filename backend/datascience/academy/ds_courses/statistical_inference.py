"""Course 16: Statistical Inference.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 16,
    "id": "statistical-inference",
    "title": "Statistical Inference",
    "level": "Intermediate",
    "track": "Statistics",
    "description": (
        "Inference turns an estimate from one sample into a defensible statement about a target quantity, and "
        "most of the difficulty lies in the logic rather than the formula. This course covers estimands, "
        "sampling distributions, standard errors, interval construction, the meaning of p-values and power, "
        "multiplicity, and the distinctions between Bayesian and frequentist reporting."
    ),
    "prerequisites": [
        "Statistics Fundamentals or equivalent.",
        "Probability Fundamentals or equivalent.",
    ],
    "prerequisite_courses": ["probability-fundamentals", "statistics-fundamentals"],
    "outcomes": [
        "Define an estimand and choose an estimator whose sampling behaviour answers the stated question",
        "Construct and interpret confidence and bootstrap intervals for means, proportions and derived quantities",
        "Explain p-values, power and multiple-comparison corrections without overstating their evidence",
        "Communicate an estimate with its uncertainty, assumptions and practical limitations",
    ],
    "lesson_topics": [
        (
            "Estimands",
            "An estimand is the precise quantity an analysis targets, including the population, outcome, treatment or exposure, and the summary measure, stated before any model is fitted.",
            "For a retention study, the estimand might be the difference in 90-day retention between new and returning users in the full eligible population.",
            "Choosing the estimand after inspecting results invites selecting the comparison with the largest apparent effect and invalidates the stated uncertainty.",
        ),
        (
            "Sampling distributions",
            "A sampling distribution is the probability distribution of a statistic across repeated samples of the same design and size from the same population.",
            "Simulating thousands of samples from a known population shows how much a mean or proportion varies and why a single estimate needs a range.",
            "The sampling distribution describes the behaviour of an estimate across samples, not the spread of observations within one sample.",
        ),
        (
            "Standard error",
            "The standard error is the standard deviation of the sampling distribution of an estimator, estimated in practice from the sample as s divided by the square root of n.",
            "Halving a confidence interval's width for a mean typically requires roughly four times the sample size because the standard error shrinks with the square root of n.",
            "Reporting the standard deviation as the standard error overstates precision, since the former describes individual variation and the latter describes estimate variation.",
        ),
        (
            "Confidence intervals",
            "A confidence interval is a procedure that, under repeated sampling and its assumptions, produces intervals containing the fixed target value at a stated long-run rate.",
            "A 95% interval for a difference in conversion rates accompanies the point estimate so readers can see which effect sizes remain plausible.",
            "Saying there is a 95% probability that the parameter lies inside one computed interval misstates the frequentist guarantee, which is about the procedure's coverage.",
        ),
        (
            "Bootstrap intervals",
            "A bootstrap interval approximates the sampling distribution by resampling the observed data with replacement and recomputing the statistic many times, without a closed-form model.",
            "For a median, a ratio of sums or an interquartile range, a percentile or bias-corrected bootstrap gives an interval where the textbook formula is unavailable.",
            "Bootstrapping rows from clustered or time-ordered data as if they were independent breaks the dependence and produces intervals that are far too narrow.",
        ),
        (
            "Hypothesis-test logic",
            "A hypothesis test compares an observed statistic with the distribution expected under a null model, asking how unusual the result would be if the null were true.",
            "A test of whether a new checkout flow changes conversion starts from a null of no difference and computes the probability of a result at least as extreme.",
            "Treating a non-significant result as evidence that the null is true confuses absence of evidence with evidence of absence.",
        ),
        (
            "p-values",
            "A p-value is the probability, under the null model, of observing a test statistic at least as extreme as the one computed, and it is not the probability that the null is true.",
            "A p-value of 0.03 means that results this extreme would occur about 3% of the time if the null held, which the report should state alongside the effect size and interval.",
            "Comparing p-values across studies or treating a smaller p-value as a larger effect ignores sample size and the scale of the measured outcome.",
        ),
        (
            "Power",
            "Statistical power is the probability that a test rejects the null when a specified alternative effect is true, and it grows with sample size, effect size and lower measurement noise.",
            "A power calculation before an experiment determines the sample needed to detect a two-point lift with the chosen alpha and a target power of 0.80.",
            "Computing power after seeing a non-significant result from the observed effect is circular and gives the illusion of a principled explanation.",
        ),
        (
            "Multiple comparisons",
            "Multiple comparisons arise when several hypotheses are tested, because the chance of at least one false positive increases with the number of tests.",
            "Testing twenty independent metrics at alpha 0.05 without adjustment yields about a 64% chance of a false positive somewhere in the set.",
            "Applying a correction to every exploratory comparison controls the family-wise error rate but can be so conservative that real effects are missed, so the analysis plan matters.",
        ),
        (
            "Bayesian vs frequentist interpretation",
            "Frequentist inference treats parameters as fixed and evaluates procedures by long-run behaviour, while Bayesian inference places a prior distribution on parameters and reports a posterior updated by the data.",
            "A Bayesian analysis with a weakly informative prior can report the posterior probability that an effect exceeds a decision threshold, which a confidence interval does not directly provide.",
            "Mixing the two vocabularies by calling a confidence interval a credible interval, or attaching prior beliefs to a p-value, produces statements neither framework supports.",
        ),
        (
            "Assumptions",
            "Inferential assumptions are the conditions under which an estimator's sampling distribution or interval coverage is approximately valid, such as independence, correct model form and adequate sample size.",
            "Checking clustering, randomisation, outliers and the shape of residuals before trusting a t-interval distinguishes a defensible analysis from an arithmetic exercise.",
            "Testing assumptions with formal tests on large samples rejects trivial departures, while small samples cannot detect important ones, so diagnostics need judgment as well as p-values.",
        ),
        (
            "Communicating uncertainty",
            "Communicating uncertainty means reporting estimates with intervals, the estimand and population, and the assumptions and limitations in language a decision-maker can act on.",
            "A report states that the observed four-point lift came with a 95% interval from minus one to nine points, so the data are compatible with no effect and with a meaningful gain.",
            "Presenting a point estimate alone, or burying the interval in an appendix, encourages decisions that treat sampling noise as a certain result.",
        ),
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "ModernDive: Statistical Inference via Data Science (free online book)", "url": "https://moderndive.com/"},
        {"title": "Penn State STAT 500: Applied Statistics (free course notes)", "url": "https://online.stat.psu.edu/stat500/"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
    ],
    "capstone": None,
    "notebook_title": "Estimates and uncertainty",
}
