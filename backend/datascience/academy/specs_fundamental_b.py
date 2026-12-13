"""Course specs 7-12: tabular analysis, data acquisition, SQL, cleaning,
visualization and exploratory analysis.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.
"""

from __future__ import annotations

SPECS = [
    {
        "number": 7,
        "id": "pandas-fundamentals",
        "title": "pandas Fundamentals",
        "level": "Fundamental",
        "track": "Programming",
        "description": (
            "pandas is the workhorse library for tabular analysis in Python, and most of this "
            "platform's notebooks pass through it. This course teaches the core objects, the "
            "operations that answer everyday questions, and the habits that keep a table "
            "trustworthy from load to output."
        ),
        "prerequisites": [
            "Python Programming for Data Science or equivalent.",
            "Familiarity with NumPy arrays and basic file handling.",
        ],
        "prerequisite_courses": ["python-for-data-science", "numpy-fundamentals"],
        "outcomes": [
            "Load delimited, spreadsheet and JSON data with explicit types and missing-value rules",
            "Select, filter and sort a DataFrame without silent copy or alignment errors",
            "Summarise tables with groupby and combine them with validated joins",
            "Write a reproducible cleaning workflow from raw input to checked output",
        ],
        "lesson_topics": [
            (
                "Series and DataFrame",
                "A Series is a one-dimensional labelled array and a DataFrame is a two-dimensional table of Series sharing an index, with column labels naming the variables.",
                "Representing an imported table as a DataFrame lets you align values by label rather than by physical position when columns are reordered.",
                "Assuming a DataFrame's integer index is a row identifier breaks after filtering, because the index keeps its original labels and leaves gaps.",
            ),
            (
                "Loading data",
                "pandas reads delimited text, spreadsheets, JSON and database results into a DataFrame, inferring column types from the first rows.",
                "Passing dtype, na_values and parse_dates explicitly at load time prevents costly repairs and ambiguous blanks later in the pipeline.",
                "Letting type inference run unchecked can turn an identifier column of digits into integers and strip its leading zeros.",
            ),
            (
                "Selecting rows and columns",
                "Square brackets, .loc and .iloc select data by label, position or boolean condition, and each follows different rules.",
                "Using .loc for label-based selections keeps code correct when a filter changes row order.",
                "Chained assignment such as df[df.a > 0]['b'] = 0 targets a temporary object, so it warns or does nothing depending on pandas' copy mode.",
            ),
            (
                "Filtering",
                "A filter builds a boolean Series and returns the rows where it is true, combining conditions with &, | and ~ rather than Python's and/or.",
                "Filtering before aggregation restricts a summary to the population the question names rather than the whole table.",
                "Writing df[df.a > 1 & df.b < 2] lets & bind before the comparisons and returns the wrong rows or an error.",
            ),
            (
                "Sorting",
                "Sorting reorders rows by one or more keys using stable algorithms, with na_position controlling where missing keys land.",
                "Sorting by time before a forward fill or a latest-record selection determines which observation counts as previous.",
                "Sorting a string date column orders dates lexicographically and misplaces differently formatted values.",
            ),
            (
                "Missing data",
                "pandas represents missing numeric values as NaN and missing nullable types as NA, and it treats None as missing in object columns.",
                "Counting missingness per column before deciding to drop or impute distinguishes a harmless gap from a systematically absent field.",
                "Calling dropna() with default arguments removes every row with any missing field and can discard most of a sparse table.",
            ),
            (
                "Groupby",
                "GroupBy splits rows by key, applies an aggregation or transformation within each group, and combines the results.",
                "Grouping by customer before computing totals turns transaction rows into one row per customer for a cohort analysis.",
                "Forgetting that groupby drops NaN keys by default hides the group whose key failed to parse.",
            ),
            (
                "Merge and join",
                "merge combines two DataFrames on shared keys using inner, left, right or outer joins, while join uses the index by default.",
                "A left join from the fact table preserves every transaction while attaching customer attributes where they exist.",
                "Joining on non-unique keys multiplies rows and inflates totals without raising an error.",
            ),
            (
                "Datetime basics",
                "A datetime column holds timestamps with optional timezone awareness, and the .dt accessor exposes components such as year, month and weekday.",
                "Converting strings with pd.to_datetime(..., errors='coerce') exposes unparseable dates as NaT so they can be investigated separately.",
                "Comparing timezone-aware and naive timestamps raises an error in pandas, and silently dropping the zone can shift events by hours.",
            ),
            (
                "String methods",
                "The .str accessor applies vectorised string operations such as contains, replace and extract to every element of a column.",
                "Normalising case, whitespace and punctuation before matching categories prevents duplicate groups such as 'North' and 'north '.",
                "Calling a Python string method directly on a Series instead of through .str raises an error or applies the method to the whole object.",
            ),
            (
                "Apply vs vectorisation",
                "apply calls a Python function per row or per value, while vectorised operations run the equivalent logic in compiled pandas or NumPy code.",
                "Vectorised arithmetic and .str or .dt methods are far faster than apply on large tables, so apply belongs where no built-in operation exists.",
                "Using apply with axis=1 for simple arithmetic hides a row loop and can be hundreds of times slower than a column operation.",
            ),
            (
                "A complete cleaning workflow",
                "A cleaning workflow sequences loading, profiling, type fixing, text and date normalisation, missing-value handling and validation into one reproducible script.",
                "Running the workflow from raw file to validated output means next month's extract receives the same decisions instead of ad hoc fixes.",
                "Cleaning interactively in a notebook without saving the sequence leaves no way to apply the same fixes to new data.",
            ),
        ],
        "references": [
            {"title": "pandas user guide", "url": "https://pandas.pydata.org/docs/user_guide/"},
            {"title": "10 minutes to pandas", "url": "https://pandas.pydata.org/docs/user_guide/10min.html"},
            {"title": "Python Data Science Handbook: pandas", "url": "https://jakevdp.github.io/PythonDataScienceHandbook/03.00-introduction-to-pandas.html"},
            {"title": "pandas comparison with SQL", "url": "https://pandas.pydata.org/docs/getting_started/comparison/comparison_with_sql.html"},
        ],
        "capstone": None,
        "notebook_title": "Working with pandas",
    },
    {
        "number": 8,
        "id": "data-collection",
        "title": "Data Collection",
        "level": "Fundamental",
        "track": "Data engineering",
        "description": (
            "Reliable analysis begins with data that someone else collected, exported or exposed "
            "through an interface. This course covers the main acquisition routes, the questions "
            "to ask about each one, and the documentation that makes an extract auditable and "
            "reusable."
        ),
        "prerequisites": [
            "Python Programming for Data Science or equivalent.",
            "Basic familiarity with the command line and common file formats.",
        ],
        "prerequisite_courses": ["introduction-to-data-science", "python-for-data-science"],
        "outcomes": [
            "Assess a source's provenance, licence and fitness for a stated question",
            "Load delimited and JSON data without corrupting types or encodings",
            "Collect paginated API data with credentials kept outside code",
            "Write an acquisition record that another analyst can reproduce",
        ],
        "lesson_topics": [
            (
                "Data sources and provenance",
                "Provenance is the record of where a dataset came from, who produced it, when it was collected and what transformations it has undergone.",
                "A provenance note lets a reviewer reproduce the extract and judge whether the collection method supports the question.",
                "A downloaded CSV with no source URL or retrieval date cannot be audited, and it may no longer match the live source.",
            ),
            (
                "CSV and TSV files",
                "CSV and TSV store tabular data as delimited text, and unlike a database they leave encoding, delimiter, decimal separator and quoting conventions to each file.",
                "Specifying sep, encoding and decimal when reading a file correctly parses continental exports that use semicolons and comma decimals.",
                "Opening a UTF-8 file as latin-1 corrupts accented names and splits one category into several mojibake variants.",
            ),
            (
                "APIs and pagination",
                "An API exposes data through HTTP endpoints that return structured responses, often split across pages with a cursor or page parameter.",
                "Following the next cursor until the response is empty collects a complete extract instead of only the first page.",
                "Stopping after the first page biases a sample toward the most recent or highest-ranked records.",
            ),
            (
                "Authentication and secrets",
                "Authentication proves a client's identity with an API key, token or OAuth flow, and the credential must be kept out of code, notebooks and version control.",
                "Reading a token from an environment variable keeps it out of shared notebooks and commit history.",
                "Hard-coding a key in a notebook and publishing the rendered output leaks access even if the cell is later deleted.",
            ),
            (
                "Web tables and scraping etiquette",
                "Scraping extracts data from HTML, where tables are presentation markup rather than a stable data format, and it remains subject to site terms and robots rules.",
                "Checking robots.txt, the terms of service and a polite request rate before scraping reduces both legal risk and the chance of being blocked.",
                "Scraping at full speed with no delay overloads small servers and often triggers an IP ban that blocks later legitimate access.",
            ),
            (
                "Databases and SQL extracts",
                "A database stores structured records that you retrieve with SQL, either as a full extract or as a query filtered to the analysis window.",
                "Pulling only the needed columns and date range reduces transfer time and avoids loading operational history into memory.",
                "Running an unbounded SELECT * on a production table can slow the system and return far more rows than the analysis needs.",
            ),
            (
                "Survey and sensor data",
                "Survey data pair responses with question wording and sampling design, while sensor data arrive as time-stamped measurements with device and calibration metadata.",
                "Keeping question text and response options beside the coded values prevents a later analyst from misreading a 1-5 scale.",
                "Treating a sensor's raw readings as ground truth ignores drift, calibration error and gaps caused by device outages.",
            ),
            (
                "Documenting an acquisition",
                "An acquisition record documents the source, query or URL, retrieval time, row count, checksum, licence and known limitations of the collected data.",
                "Storing this record beside the raw file makes the extract auditable and tells a later analyst whether a refresh is comparable.",
                "Documenting only the final cleaned table loses the raw evidence needed to trace an unexpected value.",
            ),
        ],
        "references": [
            {"title": "Python csv module", "url": "https://docs.python.org/3/library/csv.html"},
            {"title": "Python json module", "url": "https://docs.python.org/3/library/json.html"},
            {"title": "Requests: quickstart", "url": "https://requests.readthedocs.io/en/latest/user/quickstart/"},
            {"title": "RFC 9309: Robots Exclusion Protocol", "url": "https://www.rfc-editor.org/rfc/rfc9309.html"},
        ],
        "capstone": None,
        "notebook_title": "Acquiring and documenting data",
    },
    {
        "number": 9,
        "id": "sql-for-data-science",
        "title": "SQL for Data Science",
        "level": "Fundamental",
        "track": "Data engineering",
        "description": (
            "SQL is the language of data that lives in a database, and most organisational "
            "analysis starts with a query. This course builds from single-table retrieval to "
            "joins, subqueries and common table expressions, with attention to the logical order "
            "in which a query is evaluated."
        ),
        "prerequisites": [
            "None; no prior SQL or programming experience required.",
            "Comfort reading a table and performing basic arithmetic.",
        ],
        "prerequisite_courses": [],
        "outcomes": [
            "Write SELECT queries that filter, sort and aggregate correctly",
            "Choose the join type that preserves the rows a question requires",
            "Break a complex question into subqueries and named CTEs",
            "Explain how NULLs and evaluation order change a result",
        ],
        "lesson_topics": [
            (
                "The relational model",
                "The relational model represents data as relations of rows and columns, with keys identifying rows and foreign keys linking relations.",
                "Knowing which column is the primary key tells you what one row means before you count or join anything.",
                "Assuming a table has one row per customer when it has one row per order makes every later aggregate wrong.",
            ),
            (
                "SELECT and WHERE",
                "SELECT chooses columns and WHERE keeps the rows for which a condition evaluates to true.",
                "Projecting only the needed columns and filtering early reduces the data the database must process.",
                "Combining AND and OR without parentheses lets AND bind first and returns rows the question did not intend.",
            ),
            (
                "ORDER BY and LIMIT",
                "ORDER BY sorts the result by one or more expressions, and LIMIT returns only the first rows of that sorted result.",
                "ORDER BY date DESC LIMIT 10 retrieves the ten most recent records without transferring the full history.",
                "Applying LIMIT without ORDER BY returns an arbitrary set that can change between runs, so 'top ten' has no defined meaning.",
            ),
            (
                "Aggregates",
                "Aggregate functions such as COUNT, SUM, AVG, MIN and MAX collapse many rows into one summary value.",
                "COUNT(*) counts rows while COUNT(column) skips NULLs, a difference that matters when measuring completeness.",
                "Averaging group averages from groups of different sizes gives each group equal weight and misstates the overall mean.",
            ),
            (
                "GROUP BY and HAVING",
                "GROUP BY partitions rows into groups by key and computes aggregates within each, while HAVING filters the resulting groups.",
                "Grouping sales by region and month makes seasonal and regional differences visible in a single result.",
                "Selecting a non-aggregated column that is absent from GROUP BY returns an arbitrary value in databases that permit it.",
            ),
            (
                "Joins",
                "A join combines rows from two tables on a matching condition, with INNER, LEFT, RIGHT and FULL variants controlling the treatment of unmatched rows.",
                "A LEFT JOIN from customers to orders keeps customers with no orders, which an INNER JOIN would silently drop.",
                "Joining on a non-unique key duplicates rows and inflates SUM results without any error.",
            ),
            (
                "Subqueries",
                "A subquery is a query nested inside another, usable as a scalar value, an IN list or a derived table in FROM.",
                "A subquery can compute a per-customer total first, then filter customers above the overall average.",
                "A scalar subquery that returns more than one row raises an error at run time, so its cardinality must be guaranteed.",
            ),
            (
                "Common table expressions",
                "A common table expression names a subquery with WITH so that later parts of the same statement can reference it, and it can be recursive.",
                "Breaking a long analysis into named CTEs makes each step readable and independently checkable.",
                "Referring to a CTE from a later, separate statement fails because its scope is the single statement that defines it.",
            ),
            (
                "CASE expressions",
                "CASE evaluates conditions in order and returns the value of the first matching branch, with ELSE supplying the default.",
                "CASE turns numeric bands into labelled categories such as 'low', 'medium' and 'high' for grouped reporting.",
                "Ordering CASE branches from broad to narrow makes later, more specific branches unreachable.",
            ),
            (
                "Dates and times",
                "SQL date functions extract parts of a timestamp, truncate it to a period and add intervals, with names and behaviour varying by database.",
                "Truncating event timestamps to the month is the standard way to build a monthly time series.",
                "Storing dates as text makes comparisons sort '2024-10-01' before '2024-9-01' and blocks date arithmetic.",
            ),
            (
                "NULL semantics",
                "NULL represents an unknown value, so comparisons with it produce UNKNOWN and IS NULL or IS NOT NULL are needed to test it.",
                "COALESCE substitutes a default so arithmetic stays defined, but that choice must be reported because it changes the denominator.",
                "Writing column != 'x' silently excludes NULL rows because the comparison is unknown for them.",
            ),
            (
                "A full analytical query",
                "An analytical query combines filtering, joining, grouping, aggregation and ordering in a logical order: FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT.",
                "Reading a long query in that order explains why a column alias works in ORDER BY but not in WHERE.",
                "Writing clauses in the order they appear on the page rather than the order they are evaluated leads to misplaced filters.",
            ),
        ],
        "references": [
            {"title": "SQLite SQL language reference", "url": "https://www.sqlite.org/lang.html"},
            {"title": "PostgreSQL tutorial", "url": "https://www.postgresql.org/docs/current/tutorial.html"},
            {"title": "SQLBolt interactive SQL lessons", "url": "https://sqlbolt.com/"},
            {"title": "Use The Index, Luke! (free book on SQL performance)", "url": "https://use-the-index-luke.com/"},
        ],
        "capstone": {
            "title": "An analytical query from question to result",
            "brief": "Take a relational dataset with at least two related tables, write one analytical query that answers a stated business or research question, and defend every clause in it. Validate the result against a simpler check before reporting it.",
            "deliverables": [
                "The question, population, unit of observation and expected output columns",
                "A SQL script built from named CTEs with a comment on each step",
                "The query result and two sanity checks on row counts and totals",
                "A short interpretation that states what the result does not show",
            ],
            "rubric": [
                "The question maps to a defined population and grain",
                "Join type and keys preserve the intended rows without duplication",
                "NULL handling and filters are explicit",
                "The interpretation separates the query result from a causal claim",
            ],
        },
        "notebook_title": "SQL analysis lab",
    },
    {
        "number": 10,
        "id": "data-cleaning",
        "title": "Data Cleaning",
        "level": "Fundamental",
        "track": "Data engineering",
        "description": (
            "Cleaning consumes more time than any other analytical stage and is where silent "
            "errors enter a result. This course treats cleaning as a documented, testable "
            "sequence: profile, define the entity, repair types and categories, handle missing "
            "values and validate the output."
        ),
        "prerequisites": [
            "pandas Fundamentals or equivalent.",
            "Data Collection or practical experience acquiring a dataset.",
        ],
        "prerequisite_courses": ["pandas-fundamentals", "data-collection"],
        "outcomes": [
            "Profile a dataset and identify type, range and completeness problems",
            "Distinguish missingness mechanisms and choose a defensible response",
            "Resolve duplicates, inconsistent categories and time-zone ambiguities",
            "Document and validate a cleaning recipe that others can rerun",
        ],
        "lesson_topics": [
            (
                "Profiling before cleaning",
                "Profiling summarises a dataset's shape, types, ranges, distinct values and missingness before any transformation.",
                "A profile reveals implausible values such as a negative age or a future date that cleaning should address first.",
                "Cleaning columns one at a time before seeing the whole table misses cross-column contradictions such as a discharge date before admission.",
            ),
            (
                "Missingness mechanisms",
                "Missing data are MCAR, MAR or MNAR depending on whether missingness relates to observed values, unobserved values or neither.",
                "Checking whether missing income differs by age group separates a random gap from a mechanism that can bias estimates.",
                "Dropping every incomplete row under MNAR can bias the remaining sample toward the values that are easier to observe.",
            ),
            (
                "Duplicate records",
                "Duplicate records are rows that refer to the same real entity, which may be exact copies or near-matches differing in spelling or spacing.",
                "Fuzzy matching on normalised names and dates identifies duplicates that an exact row comparison misses.",
                "Calling drop_duplicates() without defining the entity and key keeps whichever copy appears first, even when it is the stale one.",
            ),
            (
                "Type conversion",
                "Type conversion parses stored text into the type the values represent, such as integer, float, date or category.",
                "Converting a currency column by stripping symbols and commas before casting prevents text comparisons that sort '10' before '9'.",
                "Using astype(float) on a column with stray text raises an error, and coercing every bad value to missing hides where the corruption came from.",
            ),
            (
                "Text normalisation",
                "Text normalisation applies consistent case, whitespace, punctuation and encoding rules so that equivalent strings compare equal.",
                "Trimmed and case-folded country names collapse variants such as 'usa', 'USA' and 'United States' into one category.",
                "Stripping all punctuation from identifiers merges distinct codes and destroys information that was meaningful.",
            ),
            (
                "Outliers",
                "An outlier is a value far from the rest of its variable, which may be a data error, a different population or a genuine extreme event.",
                "Comparing an extreme value against its source record and its other columns decides whether to correct, flag or retain it.",
                "Removing every value beyond three standard deviations from a skewed distribution deletes legitimate tail observations.",
            ),
            (
                "Inconsistent categories",
                "Inconsistent categories arise when the same concept is encoded differently through free text, mixed capitalisation or merged labels.",
                "A value-count table with normalisation and a mapping table turns dozens of raw labels into a documented set of categories.",
                "Mapping unknown labels to 'other' without recording them hides new categories that may signal a change in the source system.",
            ),
            (
                "Dates and time zones",
                "Date cleaning parses formats, resolves ambiguous day-month orders and stores timestamps with an explicit time zone.",
                "Converting local timestamps to UTC before comparing events across regions prevents ordering errors around daylight-saving changes.",
                "Assuming every timestamp is in local time misplaces events by hours when a source switches to UTC.",
            ),
            (
                "Documenting a cleaning recipe",
                "A cleaning recipe is an ordered, executable record of each transformation, its reason and the rows it affected.",
                "Recording the recipe lets a reviewer reverse a decision and lets next month's data receive the same treatment.",
                "A narrative description that omits thresholds and order cannot be reproduced even by its author.",
            ),
            (
                "Validating the cleaned data",
                "Validation checks the cleaned data against explicit constraints such as types, ranges, uniqueness and referential consistency.",
                "Automated assertions run after every rebuild catch a broken join or a new bad category before it reaches a report.",
                "Validating only summary statistics misses row-level failures that cancel out in the aggregate.",
            ),
        ],
        "references": [
            {"title": "pandas: working with missing data", "url": "https://pandas.pydata.org/docs/user_guide/missing_data.html"},
            {"title": "OpenRefine documentation", "url": "https://openrefine.org/docs"},
            {"title": "IANA time zone database", "url": "https://www.iana.org/time-zones"},
            {"title": "W3C Data on the Web Best Practices", "url": "https://www.w3.org/TR/dwbp/"},
        ],
        "capstone": None,
        "notebook_title": "A cleaning recipe",
    },
    {
        "number": 11,
        "id": "data-visualization-fundamentals",
        "title": "Data Visualization Fundamentals",
        "level": "Fundamental",
        "track": "Visualization",
        "description": (
            "A chart is an argument made of marks, colours and scales, and its design decides "
            "which comparisons a reader can make. This course covers chart choice, visual "
            "perception, colour, annotation and the boundary between emphasis and distortion."
        ),
        "prerequisites": [
            "pandas Fundamentals or equivalent.",
            "Statistics Fundamentals or equivalent.",
            "Basic familiarity with reading common charts.",
        ],
        "prerequisite_courses": ["pandas-fundamentals", "statistics-fundamentals"],
        "outcomes": [
            "Choose a chart form that matches the comparison a question asks for",
            "Set scales, axes and baselines that preserve proportional reading",
            "Design colour and annotation that stay legible and accessible",
            "Recognise visual choices that distort or overstate evidence",
        ],
        "lesson_topics": [
            (
                "Chart selection",
                "Chart selection matches the visual form to the question: comparison, distribution, relationship, composition or change over time.",
                "A bar chart answers which category is largest, while a scatter plot answers whether two measurements move together.",
                "Using a pie chart for many small categories makes differences unreadable and angles hard to compare.",
            ),
            (
                "Scales and axes",
                "A scale maps data values to visual positions, and its type, limits and baseline determine what differences look like.",
                "Starting a bar chart's value axis at zero keeps bar length proportional to the value it encodes.",
                "Truncating the y-axis of a bar chart exaggerates small differences into apparent large ones.",
            ),
            (
                "Bars and comparisons",
                "Bar charts encode a categorical value by length along a common baseline, ordered by value or by a meaningful category order.",
                "Sorting bars by their value makes the ranking legible, while an arbitrary alphabetical order hides the pattern.",
                "Cramming too many categories into one chart produces unreadable labels, and a table or filtered subset is clearer.",
            ),
            (
                "Histograms",
                "A histogram counts observations in contiguous bins, and bin width controls the apparent shape of the distribution.",
                "Trying several bin widths before describing a distribution avoids reporting a pattern created by one arbitrary choice.",
                "Comparing histograms with different bin widths or sample sizes as if their bar heights were directly comparable is misleading.",
            ),
            (
                "Box plots",
                "A box plot shows the median, quartiles, whiskers and flagged points for a distribution or across groups.",
                "Side-by-side box plots compare the centre and spread of a measurement across categories compactly.",
                "Reading a box plot as a density plot hides multimodality, which can matter more than the median.",
            ),
            (
                "Scatter plots",
                "A scatter plot places each observation at coordinates given by two variables, revealing association, clusters and outliers.",
                "Adding a fitted trend or a group colour to a scatter plot separates a real relationship from a mixture of populations.",
                "Overplotting thousands of identical points hides density, which transparency, jitter or hexbin binning can fix.",
            ),
            (
                "Line charts over time",
                "A line chart connects ordered observations to show change over time and suits a continuous time axis.",
                "Plotting a monthly series with a clear time axis exposes trend, seasonality and level shifts.",
                "Connecting points across missing periods draws a straight line through a gap and invents continuity the data do not have.",
            ),
            (
                "Colour and accessibility",
                "Colour encodes categories or magnitude, and an accessible palette remains distinguishable for colour-blind viewers and in greyscale.",
                "Sequential palettes suit ordered values, diverging palettes suit values around a meaningful midpoint, and qualitative palettes suit unordered categories.",
                "Using a red-green scale for categories excludes viewers with colour-vision deficiency and becomes unreadable in greyscale.",
            ),
            (
                "Labelling and annotation",
                "Labels, titles, units and annotations give a chart the context needed to read values without returning to the source table.",
                "Annotating the date of a policy change on a time series explains a level shift that the line alone cannot.",
                "A title that names the variables but not the finding leaves the reader to guess the point of the chart.",
            ),
            (
                "Misleading charts and honest reporting",
                "A chart is misleading when its design implies a comparison the data do not support, through truncated axes, area scaling or selective periods.",
                "Reviewing axis limits, scales, sample sizes and omitted categories before publishing prevents accidental misrepresentation.",
                "Scaling a bubble's radius with the value while readers judge its area overstates large values by the square of the ratio.",
            ),
        ],
        "references": [
            {"title": "Matplotlib documentation", "url": "https://matplotlib.org/stable/users/index.html"},
            {"title": "seaborn user guide and tutorial", "url": "https://seaborn.pydata.org/tutorial.html"},
            {"title": "Fundamentals of Data Visualization (free book)", "url": "https://clauswilke.com/dataviz/"},
            {"title": "Data Visualization: A Practical Introduction (free book)", "url": "https://socviz.co/"},
        ],
        "capstone": None,
        "notebook_title": "Visualizing data honestly",
    },
    {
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
    },
]