"""Course specs 1-6: the first half of the fundamental level.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.
"""

from __future__ import annotations

SPECS = [
    {
        "number": 1,
        "id": "introduction-to-data-science",
        "title": "Introduction to Data Science",
        "level": "Fundamental",
        "track": "Foundations",
        "description": (
            "Data science is the discipline of turning data into defensible answers: choosing a question, "
            "collecting and cleaning evidence, describing what happened, quantifying uncertainty, and "
            "communicating what the evidence does and does not support. This course maps the whole workflow "
            "before you touch a dataset, so later methods have a purpose."
        ),
        "prerequisites": ["None. Curiosity and basic computer literacy are enough."],
        "prerequisite_courses": [],
        "outcomes": [
            "Describe the stages of a data science investigation and what each stage produces",
            "Distinguish a question that data can answer from one that it cannot",
            "Recognise different data types and the analyses each one permits",
            "Explain why reproducibility, ethics and uncertainty belong in every analysis",
        ],
        "lesson_topics": [
            (
                "What data science is",
                "Data science is the practice of answering a question with data using transparent, reproducible methods and explicit uncertainty.",
                "It combines statistical reasoning, programming, domain knowledge and communication, and the question decides which of these dominates.",
                "Treating data science as only model fitting ignores the question, the measurement process and the audience.",
            ),
            (
                "The data science lifecycle",
                "The lifecycle is a loop of question framing, data acquisition, cleaning, exploration, analysis, communication and review.",
                "Naming the current stage keeps an investigation honest: exploratory charts are not confirmatory tests, and a cleaned file is not the original evidence.",
                "Skipping straight to modelling hides data-quality problems and makes results impossible to reproduce.",
            ),
            (
                "Types of data and measurement scales",
                "Data can be numeric, categorical, ordinal, text, temporal or spatial, and each type supports different summaries.",
                "Averaging an identifier or treating an unordered category as a number produces meaningless results.",
                "Assuming every numeric column is a measurement ignores encoded labels, zip codes and identifiers.",
            ),
            (
                "Asking an answerable question",
                "An answerable question names the population, the outcome, the comparison or estimand, and the decision it informs.",
                "Turning a vague request such as “improve retention” into “is churn lower among customers who used feature X?” makes the data requirements concrete.",
                "A question written after seeing the results is exploratory, not confirmatory, and must be labelled that way.",
            ),
            (
                "Roles and collaboration",
                "Data work is collaborative: domain experts, engineers, analysts, modellers and decision-makers each hold part of the context.",
                "Recording who defined a metric and who approved a transformation prevents later disagreements about what a number means.",
                "Treating the analyst as the only source of truth lets technical choices override domain knowledge.",
            ),
            (
                "Ethics, privacy and consent",
                "Ethical data work minimises harm, respects consent, protects identities and considers who bears the consequences of a conclusion.",
                "Before sharing a table, ask whether small groups could be re-identified and whether the data were collected for this purpose.",
                "Removing a name column is not anonymisation; combinations of quasi-identifiers can still identify people.",
            ),
            (
                "Reproducibility and versioning",
                "Reproducibility means another person can rerun the analysis on the same data and obtain the same result.",
                "Save the dataset version, the transformation recipe, the software versions and the random seeds with every result.",
                "A screenshot of a chart is not evidence of an analysis; without the code and data version it cannot be checked.",
            ),
            (
                "The analyst's toolkit",
                "The core toolkit is a language for data manipulation, a notebook or IDE, a version control system and a way to share results.",
                "Python with pandas and NumPy covers most tabular work, while SQL handles data that lives in a database; choose the tool that fits the data's location.",
                "Collecting tools without understanding the workflow adds complexity without improving the answer.",
            ),
        ],
        "references": [
            {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
            {"title": "R for Data Science (free online book; workflow concepts transfer to Python)", "url": "https://r4ds.hadley.nz/"},
            {"title": "Python documentation", "url": "https://docs.python.org/3/"},
            {"title": "pandas user guide", "url": "https://pandas.pydata.org/docs/user_guide/"},
        ],
        "capstone": {
            "title": "Your first data investigation",
            "brief": "Choose a public dataset, state one answerable question, profile and clean the data reproducibly, describe the relevant variables, and write a short report that separates observations from hypotheses.",
            "deliverables": [
                "A saved dataset version with its source and checksum",
                "A transformation pipeline that reproduces the cleaned data",
                "One exploratory chart with a stated question",
                "A two-page report with limitations and next steps",
            ],
            "rubric": [
                "Question is specific and answerable with the chosen data",
                "Cleaning steps are justified and reproducible",
                "Summary statistics match the measurement scales",
                "The report distinguishes evidence from interpretation",
            ],
        },
        "notebook_title": "Your first investigation",
    },
    {
        "number": 2,
        "id": "mathematics-for-data-science",
        "title": "Mathematics for Data Science",
        "level": "Fundamental",
        "track": "Foundations",
        "description": (
            "The mathematics that makes statistical methods legible: functions, logarithms, vectors, matrices, "
            "summation notation and the geometry of least squares. The course emphasises interpreting formulas "
            "rather than memorising derivations."
        ),
        "prerequisites": ["High-school algebra.", "Comfort with fractions and basic graph reading."],
        "prerequisite_courses": ["introduction-to-data-science"],
        "outcomes": [
            "Read and manipulate summation and function notation",
            "Explain why logarithms turn multiplicative change into additive change",
            "Perform basic vector and matrix operations and interpret their geometry",
            "Recognise least squares as a projection and connect it to residuals",
        ],
        "lesson_topics": [
            ("Functions and notation", "A function maps each input to exactly one output, and statistics uses functions to describe how quantities depend on one another.", "Reading f(x) and summation notation lets you follow a formula in a paper without guessing what each symbol means.", "Confusing the function's output with its input leads to reversed interpretations of slopes and rates.",),
            ("Linear functions and rates", "A linear function changes by a constant amount per unit change in its input, and its slope is that rate.", "Comparing a regression slope with a difference in group means requires checking that both describe the same units and population.", "A large slope does not imply a strong relationship; the scatter around the line matters.",),
            ("Exponential growth and logarithms", "A logarithm is the inverse of exponentiation and converts multiplicative ratios into additive differences.", "Log-transforming a skewed positive variable often makes its distribution easier to describe and its coefficients interpretable as proportional changes.", "Taking logs of zero or negative values is undefined; adding a constant changes the model and must be reported.",),
            ("Vectors and distance", "A vector is an ordered list of numbers, and distance measures how far apart two vectors are.", "Feature vectors let a model compare observations, and the choice of distance changes which observations count as similar.", "Using Euclidean distance on unscaled variables lets the largest-unit column dominate.",),
            ("Matrices and transformations", "A matrix is a rectangular array that represents a linear transformation or a table of coefficients.", "Matrix multiplication expresses linear regression predictions, rotations, and the composition of transformations.", "Multiplying matrices in the wrong order changes the result; dimensions must be compatible.",),
            ("Summation and weighted averages", "Summation notation accumulates terms, and a weighted average replaces equal weights with values that reflect importance or precision.", "Weighting survey responses by population size produces a different estimate than an unweighted average, and the design determines which is appropriate.", "Weights that are not normalised can make an average fall outside the range of the data.",),
            ("Derivatives and optimisation intuition", "A derivative describes the instantaneous rate of change of a function, and setting it to zero locates many optima.", "Gradient descent follows the negative derivative to reduce a loss; the learning rate controls the step size.", "A zero derivative can be a maximum or a saddle point, not necessarily a minimum.",),
            ("Probability notation", "Probability notation assigns numbers between zero and one to events and uses conditional notation to describe information.", "Writing P(outcome | group) forces you to state which population and condition a rate refers to.", "Reversing P(A|B) and P(B|A) is the prosecutor's fallacy and changes conclusions about individuals.",),
            ("Expectation and variance algebra", "Expectation is a probability-weighted average, and variance measures squared deviation from it.", "The variance of a sum is not the sum of variances unless the terms are uncorrelated, which matters for combining estimates.", "Assuming independence without justification understates uncertainty.",),
            ("Least squares and residuals", "Least squares chooses coefficients that minimise the sum of squared residuals, the vertical distances from observations to the fitted line.", "Residual plots reveal curvature and unequal variance that a single slope hides.", "Minimising squared error makes the fit sensitive to extreme points; robust alternatives may be appropriate.",),
            ("Geometry of correlation", "Correlation is the cosine of the angle between centred, scaled variable vectors.", "This geometry explains why correlation is bounded, why it ignores units, and why it measures linear rather than general association.", "A correlation of zero does not mean independence; a non-linear relationship can have zero linear correlation.",),
            ("Reading a formula in a paper", "Reading a formula means identifying the quantities, their indices, the operation and the assumptions behind it.", "Rewriting a formula in words and checking each symbol against the text prevents silent misreading.", "Assuming a symbol means the same thing across papers leads to incorrect comparisons of estimates.",),
        ],
        "references": [
            {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
            {"title": "Mathematics for Machine Learning (free book)", "url": "https://mml-book.github.io/"},
            {"title": "NumPy linear algebra documentation", "url": "https://numpy.org/doc/stable/reference/routines.linalg.html"},
        ],
        "capstone": None,
        "notebook_title": "Mathematics for data science",
    },
    {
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
    },
    {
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
    },
    {
        "number": 5,
        "id": "python-for-data-science",
        "title": "Python Programming for Data Science",
        "level": "Fundamental",
        "track": "Programming",
        "description": (
            "A practical first programming course. You will write functions, control flow, loops, small classes "
            "and error handling, and learn to structure an analysis script so it can be rerun and read by someone else."
        ),
        "prerequisites": ["None; no prior programming required."],
        "prerequisite_courses": [],
        "outcomes": [
            "Write and call functions with clear inputs and outputs",
            "Use lists, dictionaries, loops and comprehensions appropriately",
            "Read and write files and handle common errors",
            "Structure a small analysis as reusable modules rather than one long cell",
        ],
        "lesson_topics": [
            ("Variables and types", "A variable binds a name to an object, and the object's type determines which operations are valid.", "Checking type and value at the boundary of a dataset catches silent string-versus-number errors early.", "Relying on implicit coercion hides bugs such as concatenating text and numbers.",),
            ("Strings and formatting", "Strings are immutable sequences of characters with methods for searching, splitting and formatting.", "Cleaning column names and parsing labels are string operations that often determine whether a join succeeds.", "String comparison is case- and whitespace-sensitive unless explicitly normalised.",),
            ("Lists, tuples and dictionaries", "Lists hold ordered mutable sequences, tuples hold fixed sequences and dictionaries map keys to values.", "A dictionary is the natural structure for column metadata or parameter settings.", "Mutating a list while iterating over it skips elements in hard-to-see ways.",),
            ("Conditionals", "Conditional statements choose a branch based on a boolean expression.", "Guard clauses make data validation explicit before the main analysis runs.", "Comparing floats for exact equality fails because of binary representation.",),
            ("Loops and iteration", "Loops repeat an operation over a sequence, and iteration protocols let any object define what it yields.", "Row-wise loops are sometimes necessary but are often slower and clearer as vectorised operations.", "Appending to a DataFrame inside a loop is quadratic and becomes unusable on real data.",),
            ("Functions and arguments", "A function packages a reusable computation with named inputs, a return value and a local scope.", "Small pure functions are easier to test and reuse across notebooks.", "Functions that mutate their arguments surprise callers and make results order-dependent.",),
            ("Comprehensions and generators", "A comprehension builds a collection from an iterable, and a generator yields values lazily.", "Generators keep memory bounded when processing a large file line by line.", "A generator can be consumed only once, so reusing it silently produces empty results.",),
            ("Errors and exceptions", "Exceptions signal that an operation could not be completed, and handlers decide whether to recover or fail.", "Catching a specific exception with a useful message turns a silent data problem into a visible one.", "A bare except swallows programming errors and makes debugging nearly impossible.",),
            ("Modules and imports", "A module is a file of definitions that other code can import, with a namespace that prevents name collisions.", "Moving repeated notebook code into a module makes it testable and versionable.", "Importing a module for its side effects makes behaviour depend on import order.",),
            ("Classes and objects", "A class bundles data with the operations that act on it, and an instance holds one object's state.", "A small class can represent a dataset version or an analysis configuration with validation.", "Inheritance used for code reuse without a real is-a relationship creates fragile hierarchies.",),
            ("Reading and writing files", "File handling opens a resource, reads or writes content and closes it deterministically.", "A with-block guarantees closure even when an exception occurs.", "Assuming a file is UTF-8 without checking causes silent corruption on legacy exports.",),
            ("Testing and debugging", "A test asserts a property of code on a known input, and debugging narrows a failure to its smallest cause.", "A few high-value tests on data preparation catch regressions before they reach a report.", "Testing only the happy path leaves error handling unverified.",),
        ],
        "references": [
            {"title": "The Python Tutorial", "url": "https://docs.python.org/3/tutorial/"},
            {"title": "Python Data Science Handbook (free online)", "url": "https://jakevdp.github.io/PythonDataScienceHandbook/"},
            {"title": "pytest documentation", "url": "https://docs.pytest.org/en/stable/"},
        ],
        "capstone": {
            "title": "A reusable data-cleaning script",
            "brief": "Write a Python script that loads a CSV, validates its schema, cleans it with documented steps and writes a new file. Include tests for the validation and cleaning functions.",
            "deliverables": [
                "A module with functions and a command-line entry point",
                "Tests covering valid and invalid input",
                "A short README describing the usage and assumptions",
            ],
            "rubric": [
                "Functions have clear responsibilities",
                "Errors are reported, not swallowed",
                "Tests cover the failure paths",
                "The script can be rerun on the same input",
            ],
        },
        "notebook_title": "Python for data analysis",
    },
    {
        "number": 6,
        "id": "numpy-fundamentals",
        "title": "NumPy Fundamentals",
        "level": "Fundamental",
        "track": "Programming",
        "description": (
            "NumPy is the array engine beneath pandas and scikit-learn. This course covers array creation, "
            "indexing, broadcasting, vectorisation and the numerical habits that prevent silent errors."
        ),
        "prerequisites": ["Python Programming for Data Science or equivalent."],
        "prerequisite_courses": ["python-for-data-science"],
        "outcomes": [
            "Create, reshape and slice arrays without copying by accident",
            "Explain broadcasting rules and use them deliberately",
            "Replace slow loops with vectorised operations",
            "Recognise floating-point and missing-value pitfalls",
        ],
        "lesson_topics": [
            ("Arrays and dtypes", "A NumPy array is a fixed-type, contiguous block of values with a shape and strides.", "Choosing a dtype controls memory and precision, and an integer array silently truncates decimals.", "Reading a numeric column as an integer array after division loses the fractional part.",),
            ("Shape and reshape", "Shape describes the length of each dimension, and reshape reinterprets the same data with a new shape.", "Keeping a matrix as (rows, features) is what libraries expect, and a stray (features,) vector breaks many operations.", "Reshaping without checking the total size raises an error or, worse, silently reorders data when using flatten.",),
            ("Indexing and slicing", "Basic slicing returns a view, while advanced indexing returns a copy; modifying one affects the original.", "Assigning into a slice is an efficient way to update selected rows, while mutating a copy does nothing.", "Assuming fancy indexing returns a view leads to assignments that silently have no effect.",),
            ("Broadcasting", "Broadcasting stretches arrays with compatible trailing dimensions so operations can be expressed without explicit loops.", "Subtracting a column mean from every row is a broadcast and is both concise and fast.", "Broadcasting a (n,) vector against a (n, m) matrix may align along the wrong axis and produce a plausible but wrong result.",),
            ("Vectorisation", "Vectorisation expresses an operation over a whole array so the loop runs in compiled code.", "Replacing a Python loop over rows with array arithmetic can be orders of magnitude faster.", "Vectorising an operation that cannot be expressed elementwise can raise memory use dramatically.",),
            ("Aggregations and axes", "An aggregation reduces values along an axis, and the axis argument names the dimension that disappears.", "axis=0 aggregates across rows, producing one value per column, which is usually what a column summary needs.", "Using the wrong axis produces a result with the right type and the wrong meaning.",),
            ("Boolean masks", "A boolean mask selects elements where a condition is true and can be combined with logical operators.", "Filtering rows with df[df.revenue > 0] is a mask operation that preserves the row index.", "Using and/or instead of &/| on arrays evaluates truth values elementwise incorrectly.",),
            ("Random numbers, missing values and floating point", "A random number generator produces reproducible streams from a seed, NaN propagates through most arithmetic, and floating-point equality is rarely exact.", "Passing an explicit generator makes a simulation repeatable, while np.isnan and a tolerance such as np.allclose keep comparisons honest.", "Calling the global random state makes results depend on the order of unrelated code, and comparing a computed value to zero with == can fail because of accumulated rounding error.",),
        ],
        "references": [
            {"title": "NumPy absolute beginner tutorial", "url": "https://numpy.org/doc/stable/user/absolute_beginners.html"},
            {"title": "NumPy broadcasting rules", "url": "https://numpy.org/doc/stable/user/basics.broadcasting.html"},
            {"title": "Python Data Science Handbook: NumPy", "url": "https://jakevdp.github.io/PythonDataScienceHandbook/02.00-introduction-to-numpy.html"},
        ],
        "capstone": None,
        "notebook_title": "Arrays from the ground up",
    },
]