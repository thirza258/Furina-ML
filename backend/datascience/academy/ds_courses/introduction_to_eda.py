"""Course 12: Introduction to Exploratory Data Analysis.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 12,
    "id": "introduction-to-eda",
    "title": "Introduction to Exploratory Data Analysis",
    "level": "Fundamental",
    "track": "Statistics",
    "description": (
        "Exploratory data analysis is the disciplined first pass over a dataset: describing "
        "variables, looking for structure and anomalies, and turning observations into "
        "questions that can be tested. This course builds both the habits and the reporting "
        "format."
    ),
    "prerequisites": [
        "Statistics Fundamentals or equivalent.",
        "Data Visualization Fundamentals or equivalent.",
        "pandas Fundamentals or equivalent.",
    ],
    "prerequisite_courses": [
        "statistics-fundamentals",
        "data-visualization-fundamentals",
        "pandas-fundamentals",
    ],
    "outcomes": [
        "Profile variables and relationships systematically before modelling",
        "Interpret distribution shape without over-reading binning artefacts",
        "Investigate missingness and outliers as evidence rather than inconvenience",
        "Convert exploratory findings into a precise, testable question",
    ],
    "lesson_topics": [
        (
            "The EDA mindset",
            "Exploratory data analysis is an open-ended, iterative search for structure, anomalies and surprises that precedes and informs formal modelling.",
            "Exploring before choosing a model exposes coding errors, impossible values and subgroups that change the question.",
            "Running a formal test on every variable without a question inflates false positives and calls noise a finding.",
        ),
        (
            "Univariate summaries",
            "Univariate summaries describe one variable at a time through counts, centre, spread, extremes and missingness.",
            "A five-number summary plus a missing-value count gives a fast, robust profile of each numeric column.",
            "Reporting the mean and standard deviation for a heavily skewed variable describes a centre and spread that few observations occupy.",
        ),
        (
            "Distribution shapes",
            "Distribution shape describes symmetry, modality, tail weight and the presence of gaps or spikes.",
            "A bimodal distribution often signals two mixed populations that should be analysed separately.",
            "Assuming every smooth unimodal histogram is normal ignores that binning and small samples can manufacture smoothness.",
        ),
        (
            "Bivariate relationships",
            "Bivariate analysis examines how two variables co-vary, using cross-tabulations for categories and scatter plots for numeric pairs.",
            "A cross-tabulation with row percentages shows whether an outcome rate differs across groups more clearly than raw counts.",
            "Reading a strong scatter-plot pattern as causal ignores confounders and the possibility of reverse causation.",
        ),
        (
            "Correlation and its limits",
            "Correlation measures the strength and direction of a linear association on a scale from minus one to one.",
            "Checking a scatter plot before quoting a correlation distinguishes a genuine linear trend from a curve or an outlier-driven value.",
            "A correlation near zero can hide a strong non-linear relationship such as a U-shape.",
        ),
        (
            "Grouped comparisons",
            "Grouped comparisons contrast a summary of one variable across levels of another, revealing differences that pooled summaries obscure.",
            "Comparing delivery times by warehouse and shift separates a process effect from an overall average.",
            "Comparing group means without group sizes or spread treats a tiny group's average as equally reliable.",
        ),
        (
            "Missingness patterns",
            "Missingness patterns describe which variables are missing together and whether missingness relates to observed values.",
            "A missingness heat map or co-occurrence table can reveal that several columns are absent for the same source system.",
            "Imputing before examining patterns can erase the evidence that a subgroup's data were never collected.",
        ),
        (
            "Outlier investigation",
            "Outlier investigation asks what an extreme observation is: a recording error, a member of another population or a real rare event.",
            "Tracing an extreme value to its source record and related columns usually resolves the question faster than a statistical rule.",
            "Winsorising or deleting extremes before understanding them can remove the very signal the analysis was meant to find.",
        ),
        (
            "Assembling an EDA report",
            "An EDA report organises findings into data-quality notes, univariate profiles, relationship evidence and open questions.",
            "A short report with reproducible figures gives collaborators a shared picture and a list of decisions to make.",
            "Presenting every chart produced during exploration buries the few findings that actually matter.",
        ),
        (
            "From exploration to a testable question",
            "A testable question states a population, an outcome, a comparison and a direction that a planned analysis can evaluate.",
            "Turning 'sales differ by region' into 'is average order value higher in region A than region B this quarter?' defines both the data and the estimate.",
            "Choosing the hypothesis after seeing the pattern and then testing it on the same data produces an overconfident result.",
        ),
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
        {"title": "pandas descriptive statistics guide", "url": "https://pandas.pydata.org/docs/user_guide/basics.html#descriptive-statistics"},
        {"title": "seaborn relational plots tutorial", "url": "https://seaborn.pydata.org/tutorial/relational.html"},
    ],
    "capstone": {
        "title": "An exploratory report on a real dataset",
        "brief": "Choose a public dataset, document its provenance, profile every variable, investigate missingness and extremes, and assemble a short report whose final section states one testable question and the analysis it would require.",
        "deliverables": [
            "A data dictionary and provenance note for the raw file",
            "Univariate summaries and one relationship view per question",
            "A missingness and outlier investigation with decisions recorded",
            "A report ending in a precise, testable question and its estimand",
        ],
        "rubric": [
            "Profiling covers types, ranges, missingness and duplicates",
            "Charts are chosen to match the comparison being made",
            "Anomalies are investigated rather than silently removed",
            "The final question names population, outcome and comparison",
        ],
    },
    "notebook_title": "An exploratory analysis",
}
