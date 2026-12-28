"""Course 17: Hypothesis Testing.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 17,
    "id": "hypothesis-testing",
    "title": "Hypothesis Testing",
    "level": "Intermediate",
    "track": "Statistics",
    "description": (
        "A hypothesis test is a package of design assumptions, a null model and a decision rule, and choosing "
        "the package is as important as computing the number. This course covers test selection, t-tests and "
        "their paired and unequal-variance variants, chi-square and ANOVA, rank-based alternatives, equivalence "
        "testing, effect sizes, diagnostics and multiple-testing corrections."
    ),
    "prerequisites": [
        "Statistical Inference or equivalent.",
        "Statistics Fundamentals or equivalent.",
    ],
    "prerequisite_courses": ["statistics-fundamentals", "statistical-inference"],
    "outcomes": [
        "Select a test that matches the design, outcome type and dependence structure of the data",
        "Run and interpret one-sample, independent, Welch and paired t-tests",
        "Use chi-square, ANOVA and rank-based tests appropriately and follow up with effect sizes",
        "Diagnose assumption violations and control error rates across multiple comparisons",
    ],
    "lesson_topics": [
        (
            "Test selection",
            "Test selection matches the design, the outcome type, the number of groups and the dependence structure to a test whose null distribution and assumptions fit the data.",
            "Two independent groups with a continuous outcome suggest an independent t-test, paired measurements suggest a paired test, and two categorical variables suggest a chi-square test.",
            "Choosing a test from a flowchart without checking independence or the outcome's distribution leads to invalid p-values even when the test name sounds appropriate.",
        ),
        (
            "One-sample t",
            "A one-sample t-test compares a sample mean with a hypothesised value using the t distribution with n minus one degrees of freedom, estimating the standard deviation from the sample.",
            "Checking whether the mean processing time of a service differs from its 200 millisecond service-level target uses a one-sample t-test on a random sample of requests.",
            "Applying a one-sample t-test to a sample selected for being unusually slow produces a p-value about that selection, not about the service's typical performance.",
        ),
        (
            "Independent t",
            "An independent two-sample t-test compares means from two unrelated groups and comes in pooled and unpooled versions depending on whether equal variances are assumed.",
            "Comparing average order value between a treatment and a control group of different users uses an independent t-test with the group assignment as the exposure.",
            "The pooled version assumes equal variances, and using it when group sizes and variances differ makes the test anti-conservative in the smaller group.",
        ),
        (
            "Welch",
            "Welch's t-test compares two independent means without assuming equal variances, using a standard error that combines each group's variance and a degrees-of-freedom approximation.",
            "When an experiment has unequal allocation or one arm shows much larger variance, Welch's test is the safer default for the treatment effect on a continuous outcome.",
            "Choosing between pooled and Welch by first testing for equal variances with a preliminary test distorts the error rate, so Welch is preferred as the default.",
        ),
        (
            "Paired t",
            "A paired t-test analyses within-pair differences when each observation in one condition has a natural match in the other, removing between-pair variability.",
            "Measuring the same users before and after a feature change and testing the mean within-user difference uses a paired t-test.",
            "Ignoring the pairing and running an independent test discards the matching and usually widens the standard error, making a real effect look weaker.",
        ),
        (
            "Chi-square",
            "A chi-square test of independence compares observed cell counts in a contingency table with counts expected under no association between the row and column variables.",
            "Testing whether churn category is associated with acquisition channel uses a contingency table and a chi-square test, provided expected counts are adequate.",
            "Applying chi-square to a table with small expected counts or to repeated measures on the same units violates its assumptions and can produce misleading p-values.",
        ),
        (
            "ANOVA",
            "Analysis of variance tests whether several group means differ by comparing between-group variation with within-group variation under a common-variance assumption.",
            "Comparing satisfaction across four service tiers uses one-way ANOVA, and a significant result then requires a planned or corrected post-hoc comparison to locate the differences.",
            "Running several pairwise t-tests instead of ANOVA inflates the false-positive rate, and a significant F test does not by itself say which groups differ.",
        ),
        (
            "Non-parametric tests",
            "Non-parametric tests such as Mann-Whitney, Wilcoxon signed-rank and Kruskal-Wallis base inference on ranks or signs rather than on the raw values' normal distribution.",
            "Ordinal survey ratings or heavily skewed durations are often analysed with rank-based tests, with the result reported as a shift in distribution rather than a difference in means.",
            "Mann-Whitney tests a stochastic shift in distributions, not equality of medians in general, so describing every significant result as a median difference misstates the test.",
        ),
        (
            "Equivalence testing",
            "Equivalence testing reverses the usual null by testing whether the effect lies outside a pre-specified equivalence margin, using two one-sided tests or a confidence interval.",
            "Demonstrating that a cheaper supplier's parts are equivalent to the incumbent's within a stated tolerance requires an equivalence test, not a non-significant difference test.",
            "Concluding equivalence from a non-significant superiority test is invalid, because a small sample can fail to detect a difference that is large enough to matter.",
        ),
        (
            "Effect sizes",
            "An effect size quantifies the magnitude of a difference or association on a defined scale, such as Cohen's d, a risk difference or an odds ratio with its confidence interval.",
            "Reporting a two-point conversion difference with its interval and relative lift lets a product team judge practical importance beyond statistical significance.",
            "Standardised effect sizes computed under different designs or populations are not directly comparable, and a large d can still correspond to a trivial practical change.",
        ),
        (
            "Assumption diagnostics",
            "Assumption diagnostics examine independence, normality, variance homogeneity and outlier influence to judge whether a test's null distribution is a credible reference.",
            "Residual plots, group-level summary statistics and sensitivity analyses with influential points removed reveal whether a t-test or ANOVA result is driven by a few observations.",
            "Using a normality test on thousands of rows makes trivial skew significant, while on ten rows it has almost no power, so visual and design-based checks matter more.",
        ),
        (
            "Multiple-testing corrections",
            "Multiple-testing corrections adjust p-values or the decision threshold to control the family-wise error rate or the false discovery rate across a set of hypotheses.",
            "Benjamini-Hochberg controls the expected proportion of false discoveries in a large screening study, while Holm's method controls the family-wise error rate more strictly.",
            "Applying a correction only to the tests that reached significance, or to a family chosen after seeing the results, undermines the very error rate the correction is meant to control.",
        ),
    ],
    "references": [
        {"title": "Penn State STAT 500: Hypothesis Testing (free course notes)", "url": "https://online.stat.psu.edu/stat500/"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
        {"title": "SciPy statistical functions reference", "url": "https://docs.scipy.org/doc/scipy/reference/stats.html"},
        {"title": "statsmodels statistical tests documentation", "url": "https://www.statsmodels.org/stable/stats.html"},
    ],
    "capstone": None,
    "notebook_title": "Choosing and checking tests",
    "ethical_note": (
        "Repeatedly testing variants and reporting only the significant ones turns a specified hypothesis into "
        "a search for a p-value, and the resulting claim can mislead decision-makers who never see the discarded "
        "tests. A pre-specified analysis plan and a complete results table are the ethical baseline."
    ),
}
