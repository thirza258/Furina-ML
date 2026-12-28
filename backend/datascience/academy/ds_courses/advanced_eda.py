"""Course 18: Advanced EDA.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 18,
    "id": "advanced-eda",
    "title": "Advanced EDA",
    "level": "Intermediate",
    "track": "Statistics",
    "description": (
        "Exploratory analysis at an intermediate level is less about drawing more charts and more about choosing "
        "comparisons that can survive scrutiny. This course covers multivariate structure, segmentation and "
        "clustering, anomaly hunting, dimension reduction, missingness, conditional distributions, Simpson's "
        "paradox and the reporting habits that keep exploration honest."
    ),
    "prerequisites": [
        "Introduction to Exploratory Data Analysis or equivalent.",
        "Statistical Inference or equivalent.",
    ],
    "prerequisite_courses": ["introduction-to-eda", "statistical-inference"],
    "outcomes": [
        "Explore joint and conditional structure without treating marginal summaries as the whole story",
        "Segment observations and assess whether apparent clusters or anomalies are stable",
        "Recognise missingness patterns, confounding and reversals such as Simpson's paradox",
        "Report exploratory findings with provenance, uncertainty and a clear separation from confirmation",
    ],
    "lesson_topics": [
        (
            "Multivariate exploration",
            "Multivariate exploration examines how several variables vary together, using conditioning, faceting and correlation structure to separate marginal patterns from joint ones.",
            "Faceting a price-versus-conversion relationship by device and customer tenure reveals whether an apparent overall trend holds within each segment.",
            "Reading a correlation matrix as a causal map ignores confounding and nonlinearity, and pairwise correlations can hide a strong relationship that reverses within groups.",
        ),
        (
            "Segmentation",
            "Segmentation divides observations into interpretable groups defined by behaviour, attributes or outcomes so that patterns can be compared across groups.",
            "Splitting customers by recency, frequency and monetary value lets an analyst check whether a churn pattern is concentrated in one high-value segment.",
            "Choosing segment boundaries after seeing the outcome creates groups tailored to the result, and very fine segments produce unstable estimates that will not replicate.",
        ),
        (
            "Clustered structure",
            "Clustered structure is the tendency of observations to be more similar within groups such as stores, patients or regions than between them, which changes the effective sample size.",
            "Plotting outcomes by store and comparing within-store with between-store variation shows whether an apparent national trend is driven by a few locations.",
            "Treating thousands of correlated events from one user as independent observations inflates the sample size and makes uncertainty look far smaller than it is.",
        ),
        (
            "Anomaly discovery",
            "Anomaly discovery looks for observations that are unusual relative to a defensible model of typical behaviour, using univariate rules, residual checks or multivariate distances.",
            "A robust z-score or isolation forest flags suspicious transactions, after which the analyst checks whether each flag reflects a data error, a rare real event or fraud.",
            "Flagging points beyond a fixed number of standard deviations without checking the distribution's shape mostly finds skew and heavy tails rather than genuine anomalies.",
        ),
        (
            "Dimensionality reduction for EDA",
            "Dimensionality reduction projects many variables into a low-dimensional space so that dominant structure, clusters and outliers can be seen, while distorting distances in the process.",
            "PCA on standardised sensor readings reveals whether operating regimes separate, and a UMAP embedding helps locate groups that deserve a closer univariate look.",
            "Interpreting the absolute distances or cluster sizes of a nonlinear embedding such as t-SNE or UMAP as meaningful ignores that these methods preserve neighbourhoods, not global geometry.",
        ),
        (
            "Missingness patterns",
            "Missingness patterns describe which values are absent and whether absence is unrelated to the data, explained by observed variables, or caused by the missing value itself.",
            "Grouping rows by their combination of missing fields often reveals that one column is missing only for a particular source system or time period.",
            "Dropping every row with any missing value can remove a systematic subgroup and turn a representative dataset into a biased one.",
        ),
        (
            "Conditional distributions",
            "A conditional distribution describes one variable's distribution within levels of another, revealing changes in centre, spread and shape that a marginal summary averages away.",
            "Comparing income distributions within education levels shows whether a national shift comes from changing composition or changing pay within groups.",
            "Overlaying marginal histograms by group and declaring the groups similar ignores differing sample sizes and can hide a spread difference that matters more than the mean.",
        ),
        (
            "Simpson's paradox",
            "Simpson's paradox occurs when an association that holds overall reverses or disappears within every subgroup, usually because a confounding variable differs across groups.",
            "A treatment can show higher overall conversion yet lower conversion in every channel when the treatment arm received more traffic from a high-converting channel.",
            "Aggregating without checking group-level relationships, or adjusting for a variable on the causal pathway, can manufacture or erase a paradox in the wrong direction.",
        ),
        (
            "Iterating exploration",
            "Iterating exploration is the disciplined cycle of forming a question, examining a plot or table, revising the question and recording what was learned and what was tested.",
            "Keeping an exploration log of hypotheses, queries and findings prevents a later report from presenting a lucky discovery as if it had been specified in advance.",
            "Exploring until a striking pattern appears and then testing only that pattern produces a p-value that ignores the search, so validation on fresh data is needed.",
        ),
        (
            "Reporting EDA honestly",
            "Honest EDA reporting distinguishes planned questions from discoveries, shows enough of the data to support each claim, and states what the exploration cannot establish.",
            "A report labels a chart as exploratory, gives the sample and filtering rules behind it, and flags an interesting subgroup as a hypothesis for confirmatory work.",
            "Presenting only the most visually dramatic chart without the ones that failed to support the story gives readers a false sense of how strong the evidence is.",
        ),
    ],
    "references": [
        {"title": "ggplot2: Elegant Graphics for Data Analysis (free online book)", "url": "https://ggplot2-book.org/"},
        {"title": "ModernDive: Exploratory Data Analysis (free online book)", "url": "https://moderndive.com/"},
        {"title": "Feature Engineering and Selection (free online book)", "url": "https://www.feat.engineering/"},
        {"title": "scikit-learn user guide", "url": "https://scikit-learn.org/stable/user_guide.html"},
    ],
    "capstone": {
        "title": "A defensible exploratory investigation",
        "brief": (
            "Choose a multivariate dataset with a decision-relevant question, explore it through at least three "
            "complementary lenses, and document each step in a log. Finish with a report that separates stable "
            "findings, speculative hypotheses and analyses that failed to hold up."
        ),
        "deliverables": [
            "An exploration log recording questions, queries, plots and discarded leads",
            "A reproducible notebook covering cleaning, multivariate summaries and sensitivity checks",
            "At least two segment or anomaly analyses with stability checks",
            "A report that labels exploratory claims, states limitations and proposes confirmatory tests",
        ],
        "rubric": [
            "Exploration answers a stated question rather than accumulating charts",
            "Conditional and multivariate views are used where marginals could mislead",
            "Segments and anomalies are checked for stability and data-quality explanations",
            "The report distinguishes discovery from confirmation and discloses the search",
        ],
    },
    "notebook_title": "Multivariate exploration",
    "ethical_note": (
        "Segmentation and anomaly detection act on people, and a group singled out for intervention can be "
        "harmed by a label that reflects measurement bias rather than behaviour. Analysts should minimise "
        "identifying detail, check how group definitions affect the people in them, and present findings as "
        "provisional until validated."
    ),
}
