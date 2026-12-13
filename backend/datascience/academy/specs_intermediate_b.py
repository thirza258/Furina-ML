"""Course specs 15-18: analytical SQL, inference and exploratory analysis.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.
"""

from __future__ import annotations

SPECS = [
    {
        "number": 15,
        "id": "advanced-sql",
        "title": "Advanced SQL",
        "level": "Intermediate",
        "track": "Data engineering",
        "description": (
            "Analytical SQL is where data engineering and analysis meet: the same query must be correct at the "
            "declared grain and fast enough to run repeatedly. This course covers window functions, ranking and "
            "running totals, recursive CTEs, execution plans, indexing and join strategy, then applies them to "
            "date spines, cohorts and tested analytical queries."
        ),
        "prerequisites": [
            "SQL for Data Science or equivalent.",
            "Data Cleaning or equivalent.",
        ],
        "prerequisite_courses": ["sql-for-data-science", "data-cleaning"],
        "outcomes": [
            "Write window-function queries that rank, compare and accumulate values without collapsing rows",
            "Read an execution plan and use indexes and join strategy to remove a measured bottleneck",
            "Build date spines and cohort queries that keep zero-activity periods visible",
            "Test analytical SQL for grain, duplicates, nulls and boundary dates before trusting it",
        ],
        "lesson_topics": [
            (
                "Window functions",
                "A window function computes a value over a set of rows related to the current row without collapsing those rows into a single output, using PARTITION BY to define groups and ORDER BY to define sequence.",
                "Ranking orders within each customer or comparing a transaction with the customer's average uses a window rather than a self-join.",
                "Adding a window function in the same SELECT as GROUP BY mixes two levels of aggregation unless the window is applied after grouping in a subquery.",
            ),
            (
                "Ranking",
                "ROW_NUMBER, RANK and DENSE_RANK assign positions within a window, differing in how they treat ties: row numbers are unique, rank leaves gaps, and dense rank does not.",
                "Selecting each customer's most recent order uses ROW_NUMBER partitioned by customer and ordered by order date descending, filtered in an outer query.",
                "Filtering on a window alias in the same WHERE clause fails because window functions are evaluated after WHERE, so the rank must be computed in a subquery or CTE.",
            ),
            (
                "Running totals",
                "A running total is a cumulative aggregate computed with SUM over an ORDER BY window whose default frame includes all rows from the partition start through the current row.",
                "Cumulative revenue by day, along with the share of the month's total reached so far, is computed with SUM over PARTITION BY month ORDER BY day.",
                "An ORDER BY without an explicit ROWS or RANGE frame yields a cumulative result, while omitting ORDER BY yields the partition total, so the intended frame must be stated.",
            ),
            (
                "CTEs and recursion",
                "A common table expression names a subquery for the duration of one statement with WITH, and a recursive CTE references itself through UNION ALL to walk a hierarchy or generate a sequence.",
                "A recursive CTE traverses an employee reporting hierarchy, while a plain CTE breaks a long query into readable stages that each can be inspected.",
                "A recursive CTE with no termination condition or with a cycle in the data runs until the database's recursion or memory limit, so depth or path tracking is required.",
            ),
            (
                "Query plans",
                "A query plan is the database's chosen execution tree of scans, joins, sorts and aggregations, and EXPLAIN shows its estimated cost and row counts.",
                "EXPLAIN ANALYZE on a slow report reveals whether the time goes to a sequential scan, a nested loop with a bad row estimate, or a large sort.",
                "Reading only the top-level cost hides a misestimated inner node whose actual rows differ from the estimate by orders of magnitude, which is usually the real cause.",
            ),
            (
                "Indexes",
                "An index is an auxiliary data structure, usually a B-tree, that lets the database find rows by key without scanning the whole table, at the cost of write amplification and storage.",
                "A composite index on customer_id and created_at supports both equality filtering by customer and an ordered range scan of that customer's recent orders.",
                "Wrapping an indexed column in a function such as lower(email) prevents the plain index from being used unless a matching expression index exists.",
            ),
            (
                "Joins at scale",
                "Join algorithms include nested loops, hash joins and merge joins, and the optimizer picks among them based on table sizes, sort order, indexes and available memory.",
                "Joining a large fact table to a small dimension usually favours a hash join with the dimension broadcast, while joining two large sorted tables can favour a merge join.",
                "Joining on columns with mismatched types or differing collations can force implicit casts and defeat indexes, turning a fast lookup into a full scan.",
            ),
            (
                "Analytical patterns",
                "Analytical SQL patterns are reusable query shapes such as gaps and islands, top-N per group, sessionisation and pivot-by-case that answer recurring business questions.",
                "Sessionising clickstream events accumulates a new-session flag whenever the gap from the previous event exceeds the inactivity threshold.",
                "Sessionising with a fixed time bucket instead of an inactivity gap splits one visit across buckets and merges unrelated visits at the boundary.",
            ),
            (
                "Date spines",
                "A date spine is a complete sequence of dates or periods joined to sparse event data so that periods with no activity appear as zeros rather than disappearing.",
                "A generate_series calendar left-joined to daily orders produces every day in the reporting window, including days with no orders.",
                "Grouping timestamps into months and joining to a date spine without aligning timezones can shift events into the adjacent period.",
            ),
            (
                "Cohort queries",
                "A cohort query groups entities by a shared starting event and tracks a metric across periods since that start, commonly used for retention analysis.",
                "Assigning each customer a first-purchase month and counting repeat purchases by months-since-first-purchase produces a retention triangle.",
                "Defining the cohort from all activity rather than from the first qualifying event lets returning customers re-enter later cohorts and overstates retention.",
            ),
            (
                "Query optimisation",
                "Query optimisation is the iterative process of measuring a query, identifying its dominant cost and changing the query, schema or statistics to reduce that cost.",
                "Replacing a correlated EXISTS with a join, adding a covering index and refreshing stale statistics are typical fixes for a report that times out.",
                "Adding indexes for every filter without measuring can slow writes and mislead the planner, so optimisation should follow an observed bottleneck.",
            ),
            (
                "Testing SQL",
                "Testing SQL means checking that a query returns the intended rows at the intended grain under edge cases such as duplicates, nulls, empty periods and boundary dates.",
                "A test fixture with known duplicates and null keys proves that a join preserves the claimed many-to-one relationship and that totals reconcile to a control query.",
                "Validating a query only on a clean sample misses duplicate-key inflation and null-propagation failures that appear on production data.",
            ),
        ],
        "references": [
            {"title": "PostgreSQL window functions tutorial", "url": "https://www.postgresql.org/docs/current/tutorial-window.html"},
            {"title": "PostgreSQL WITH queries and recursive CTEs", "url": "https://www.postgresql.org/docs/current/queries-with.html"},
            {"title": "PostgreSQL USING EXPLAIN", "url": "https://www.postgresql.org/docs/current/using-explain.html"},
            {"title": "Use The Index, Luke! (free online book)", "url": "https://use-the-index-luke.com/"},
        ],
        "capstone": None,
        "notebook_title": "Analytical SQL at scale",
        "ethical_note": (
            "Queries against production data can expose personal or commercially sensitive records, so access "
            "should follow least privilege, be logged, and return only the columns the question requires. A "
            "convenient SELECT star over a customer table is a disclosure risk even when the output is never shared."
        ),
    },
    {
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
    },
    {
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
    },
    {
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
    },
]