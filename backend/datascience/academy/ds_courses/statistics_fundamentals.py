"""Course 4: Statistics Fundamentals.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 4,
    "id": "statistics-fundamentals",
    "title": "Statistics Fundamentals",
    "level": "Fundamental",
    "track": "Statistics",
    "description": (
        "Descriptive statistics and the logic of sampling. You will compute and interpret centre, spread, "
        "shape and association, and learn why a summary statistic is an estimate rather than the truth."
    ),
    "prerequisites": ["Probability Fundamentals or equivalent."],
    "prerequisite_courses": ["probability-fundamentals"],
    "outcomes": [
        "Choose measures of centre and spread that suit a distribution's shape",
        "Read quartiles, IQR and standard deviation correctly",
        "Explain sampling variability and standard error",
        "Distinguish descriptive summaries from inferential claims",
    ],
    "lesson_topics": [
        ("Populations and samples", "A population is the complete set of units of interest, and a sample is the subset actually observed.", "Every inference is from sample to population, so the sampling mechanism must be described.", "Treating a convenience sample as representative turns a biased estimate into a confident error.",),
        ("Mean, median and mode", "The mean is the arithmetic average, the median is the middle value and the mode is the most frequent value.", "Skewed income data are often better summarised by the median because the mean is pulled by the tail.", "Reporting only the mean hides skew and extreme values that change the decision.",),
        ("Variance and standard deviation", "Variance is the average squared deviation from the mean, and standard deviation is its square root in the original units.", "Standard deviation expresses typical distance from the mean, but assumes the mean and squared deviations are meaningful.", "Comparing standard deviations across very different groups without checking shape can mislead.",),
        ("Range, quartiles and IQR", "Quartiles split ordered data into quarters, and the interquartile range is the distance between the first and third quartiles.", "The IQR is resistant to extremes and pairs naturally with the median.", "Computing quartiles with different rules can give slightly different values; report the method when precision matters.",),
        ("Shape: skewness and kurtosis", "Skewness measures asymmetry and kurtosis measures tail weight relative to a normal distribution.", "A positive skew means a long right tail, which often makes a mean larger than a median.", "Kurtosis is not a simple measure of peakedness, and its interpretation depends on the definition used.",),
        ("Standard error", "The standard error is the standard deviation of a statistic's sampling distribution.", "It quantifies how much an estimate would move across repeated samples, and it shrinks with the square root of sample size.", "Reporting the standard deviation of the data as the standard error overstates precision.",),
        ("Sampling distributions", "A sampling distribution is the distribution of a statistic over repeated samples of the same design.", "Its spread and shape explain why confidence intervals and tests behave as they do.", "A single sample's histogram is not the sampling distribution of its mean.",),
        ("Bias and precision", "Bias is systematic error away from the target, while precision describes variability across repeated estimates.", "A precise but biased estimate is confidently wrong, so both must be assessed.", "A larger sample reduces variability but does not remove selection or measurement bias.",),
        ("Correlation and covariance", "Covariance measures joint variation on the original scales, and correlation standardises it to a unitless measure.", "Correlation is useful for screening linear association but does not identify a mechanism.", "Correlation does not imply causation, and a third variable can drive both.",),
        ("Outliers and robust summaries", "An outlier is an observation far from the bulk of the data; robust summaries are designed to resist its influence.", "A median and IQR often describe skewed or contaminated data more faithfully than a mean and standard deviation.", "Deleting an outlier without investigating it can remove the most informative observation in the dataset.",),
        ("The normal approximation in practice", "The normal approximation replaces a sampling distribution with a normal curve when conditions justify it.", "It underlies many intervals and tests, especially for means and proportions in large samples.", "Applying it to heavily skewed data or tiny samples produces intervals with the wrong coverage.",),
        ("From description to inference", "Descriptive statistics summarise the observed sample; inference adds assumptions to generalise beyond it.", "Stating which claims are descriptive and which are inferential prevents overreach in a report.", "A p-value computed on a non-random sample does not repair the sample's selection bias.",),
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
        {"title": "pandas descriptive statistics", "url": "https://pandas.pydata.org/docs/user_guide/basics.html#descriptive-statistics"},
    ],
    "capstone": None,
    "notebook_title": "Describing a dataset",
}
