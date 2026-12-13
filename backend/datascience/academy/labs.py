"""Advanced practical laboratories.

Each lab is an independent investigation, not a lesson with a different title.
The fields deliberately mirror the PRD's requirements: problem statement,
dataset, objectives, requirements, suggested methodology, starter notebook,
evaluation criteria, deliverables and extension challenges.
"""

from __future__ import annotations

LABS: list[dict] = [
    {
        "id": "eda-investigation",
        "title": "EDA Investigation Lab",
        "level": "Fundamental",
        "minutes": 180,
        "problem": "You receive an unfamiliar table and a stakeholder question: which parts of the data are trustworthy enough to support a decision?",
        "dataset": "A supplied multi-table business dataset with deliberate gaps, duplicates and mixed date formats.",
        "objectives": [
            "Profile every column and distinguish measurement, identifier and free text",
            "Document missingness and decide whether it is random, structural or informative",
            "Produce a defensible list of findings, hypotheses and open questions",
        ],
        "requirements": [
            "Load the data without editing the original file",
            "Record every transformation as a saved pipeline",
            "Include at least three charts that answer a stated question",
            "Separate observations from hypotheses in the final write-up",
        ],
        "methodology": [
            "Profile and preview the data; do not summarise before checking how each column was read.",
            "Clean only what you can justify, and save the transformed version.",
            "Describe distributions and missingness before correlations.",
            "Test the two or three relationships that matter to the stakeholder question.",
            "Write limitations that a decision-maker would need to know.",
        ],
        "starter_notebook": "labs/eda_investigation.ipynb",
        "evaluation": [
            "Data-quality findings are correct and prioritised",
            "Every chart has a stated question and a readable scale",
            "Interpretations do not imply causation",
            "The pipeline reproduces the cleaned dataset exactly",
        ],
        "deliverables": [
            "Cleaned dataset version and pipeline",
            "EDA report exported as HTML",
            "One-page executive summary",
        ],
        "extensions": [
            "Repeat the analysis on a held-out slice and compare the conclusions",
            "Automate the quality checks as a reusable script",
        ],
    },
    {
        "id": "statistical-testing",
        "title": "Statistical Testing Lab",
        "level": "Intermediate",
        "minutes": 210,
        "problem": "Select and defend an appropriate test for six research questions without seeing the p-values first.",
        "dataset": "A supplied study dataset with numeric, categorical and paired measurements.",
        "objectives": [
            "Map each question to its design and outcome type",
            "Check assumptions and choose a defensible alternative when they fail",
            "Report effect size, uncertainty and practical relevance",
        ],
        "requirements": [
            "State the null and alternative hypotheses before running each test",
            "Report the statistic, degrees of freedom, p-value and effect size",
            "Apply a multiple-testing correction where the questions are exploratory",
        ],
        "methodology": [
            "Write the design and estimand for each question.",
            "Choose the test from the design, then inspect assumptions.",
            "Run the test and a sensitivity analysis with a different but defensible method.",
            "Interpret the interval and effect size, not only the p-value.",
        ],
        "starter_notebook": "labs/statistical_testing.ipynb",
        "evaluation": [
            "Test selection is justified by design, not convenience",
            "Assumption diagnostics are reported and acted on",
            "No conclusion is reduced to significant/not significant",
            "Multiple comparisons are handled explicitly",
        ],
        "deliverables": [
            "Analysis notebook with one section per question",
            "A comparison table of test, assumptions, effect and interval",
            "Reflection on which conclusions are robust",
        ],
        "extensions": [
            "Run a simulation to estimate the false-positive rate under the null",
            "Repeat the analysis with a non-parametric alternative and compare",
        ],
    },
    {
        "id": "experiment-design",
        "title": "Experiment Design Lab",
        "level": "Intermediate",
        "minutes": 180,
        "problem": "Design a controlled experiment that could answer a product question, then critique two flawed designs.",
        "dataset": "A supplied pilot dataset and two written experiment proposals.",
        "objectives": [
            "Define a primary outcome, unit of randomisation and analysis population",
            "Calculate power and sample size from a justified effect size",
            "Identify threats to validity in the proposals",
        ],
        "requirements": [
            "Pre-register the primary analysis and stopping rule",
            "Include a power calculation with its assumptions",
            "Describe how missing data and non-compliance will be handled",
        ],
        "methodology": [
            "Write the decision the experiment is meant to support.",
            "Choose the unit of randomisation and the primary estimand.",
            "Estimate variance and the smallest effect worth detecting.",
            "Design allocation, blinding and analysis before implementation.",
        ],
        "starter_notebook": "labs/experiment_design.ipynb",
        "evaluation": [
            "The design matches the decision and estimand",
            "Power and sample-size assumptions are explicit",
            "Validity threats are identified with concrete mitigations",
        ],
        "deliverables": [
            "Experiment protocol",
            "Power and sample-size calculation",
            "Written critique of the two proposals",
        ],
        "extensions": [
            "Simulate the design and check its false-positive and power behaviour",
            "Design a sequential analysis with a valid stopping rule",
        ],
    },
    {
        "id": "causal-inference",
        "title": "Causal Inference Lab",
        "level": "Advanced",
        "minutes": 240,
        "problem": "Estimate the effect of an observed treatment on an outcome when treatment assignment is not random.",
        "dataset": "An observational dataset with a treatment, outcome and plausible confounders.",
        "objectives": [
            "Draw a causal graph and state the identifying assumptions",
            "Compare a naive estimate with regression adjustment and propensity weighting",
            "Conduct sensitivity analysis for unmeasured confounding",
        ],
        "requirements": [
            "Justify the adjustment set from the graph, not from stepwise selection",
            "Report balance diagnostics before and after weighting",
            "State clearly what the estimate would mean under the assumptions",
        ],
        "methodology": [
            "Draw the DAG and identify backdoor paths.",
            "Choose an estimator compatible with the estimand.",
            "Check overlap and balance.",
            "Compare estimates across approaches and probe sensitivity.",
        ],
        "starter_notebook": "labs/causal_inference.ipynb",
        "evaluation": [
            "The DAG and adjustment set are coherent",
            "Balance diagnostics are reported",
            "The conclusion is conditional on the identifying assumptions",
        ],
        "deliverables": [
            "Causal graph and assumption register",
            "Estimate with confidence interval and diagnostics",
            "Sensitivity analysis and written limitations",
        ],
        "extensions": [
            "Implement a doubly robust estimator",
            "Test how a simulated unmeasured confounder changes the estimate",
        ],
    },
    {
        "id": "time-series",
        "title": "Time-Series Lab",
        "level": "Advanced",
        "minutes": 240,
        "problem": "Analyse a real series, separate trend and seasonality, and produce a forecast with honest uncertainty.",
        "dataset": "A supplied daily or monthly series with missing dates and at least one structural change.",
        "objectives": [
            "Respect the time order when splitting data",
            "Diagnose trend, seasonality and autocorrelation",
            "Compare a baseline forecast with a statistical model",
        ],
        "requirements": [
            "Use a time-based train/test split, never a random one",
            "Report forecast error on the held-out period",
            "Show prediction intervals and discuss their assumptions",
        ],
        "methodology": [
            "Plot the series and inspect the measurement frequency.",
            "Decompose and test stationarity.",
            "Fit a baseline and a model; compare held-out error.",
            "Check residual autocorrelation before trusting intervals.",
        ],
        "starter_notebook": "labs/time_series.ipynb",
        "evaluation": [
            "No future information leaks into the training set",
            "Forecast uncertainty is reported",
            "Residual diagnostics support or qualify the model",
        ],
        "deliverables": [
            "Exploration and decomposition notebook",
            "Forecast comparison table",
            "One-page decision note with uncertainty",
        ],
        "extensions": [
            "Test a seasonal model with and without a structural break",
            "Evaluate a rolling-origin forecast protocol",
        ],
    },
    {
        "id": "geospatial",
        "title": "Geospatial Lab",
        "level": "Advanced",
        "minutes": 210,
        "problem": "Identify geographic patterns in a point dataset and determine how much of the pattern is explained by coverage.",
        "dataset": "A supplied geocoded dataset with latitude, longitude and a measured outcome.",
        "objectives": [
            "Validate coordinates and map coverage before interpreting a pattern",
            "Compute spatial summaries and detect clustering",
            "Distinguish spatial association from a causal process",
        ],
        "requirements": [
            "Check coordinate ranges, duplicates and missing locations",
            "Map both counts and rates where denominators exist",
            "Report at least one spatial uncertainty or coverage limitation",
        ],
        "methodology": [
            "Clean and validate coordinates.",
            "Map raw points and density.",
            "Summarise by region and denominator.",
            "Test whether clustering exceeds what a random pattern would produce.",
        ],
        "starter_notebook": "labs/geospatial.ipynb",
        "evaluation": [
            "Maps include scale, legend and denominator context",
            "Coverage limitations are explicit",
            "The interpretation does not commit the ecological fallacy",
        ],
        "deliverables": [
            "Validated geospatial dataset version",
            "Coverage and density maps",
            "Written interpretation with limitations",
        ],
        "extensions": [
            "Compare two spatial smoothing bandwidths",
            "Join an external boundary file and compute regional rates",
        ],
    },
    {
        "id": "data-engineering",
        "title": "Data Engineering Lab",
        "level": "Advanced",
        "minutes": 240,
        "problem": "Build a reproducible ingestion and transformation pipeline for files that arrive late and dirty.",
        "dataset": "A folder of raw files with inconsistent schemas, encodings and duplicated records.",
        "objectives": [
            "Design an idempotent pipeline with explicit validation",
            "Record lineage and data-quality outcomes",
            "Make failures visible rather than silently dropping rows",
        ],
        "requirements": [
            "Every run produces the same output for the same input",
            "Invalid records are quarantined with a reason",
            "The pipeline records source checksums and library versions",
        ],
        "methodology": [
            "Inventory the inputs and define the target schema.",
            "Validate and quarantine rather than silently coercing.",
            "Transform with a saved recipe and write an immutable output version.",
            "Test the pipeline against a deliberately corrupted input.",
        ],
        "starter_notebook": "labs/data_engineering.ipynb",
        "evaluation": [
            "The pipeline is idempotent and reproducible",
            "Failures are observable",
            "Lineage links outputs to exact inputs",
        ],
        "deliverables": [
            "Pipeline recipe and validation report",
            "Quarantine file with rejection reasons",
            "Runbook for a failed ingestion",
        ],
        "extensions": [
            "Add schema-drift detection across two source versions",
            "Schedule the pipeline and record each run's metadata",
        ],
    },
    {
        "id": "research-reproduction",
        "title": "Research Reproduction Lab",
        "level": "Expert",
        "minutes": 300,
        "problem": "Reproduce a published analytical result from its description, then report every place the reproduction could not be exact.",
        "dataset": "A public dataset and a selected paper with a transparent statistical claim.",
        "objectives": [
            "Translate a methods section into an executable analysis",
            "Distinguish numerical disagreement from conceptual disagreement",
            "Document assumptions the original paper left implicit",
        ],
        "requirements": [
            "Record the paper, dataset version, software versions and seeds",
            "Reproduce the primary estimate and at least one sensitivity analysis",
            "Report discrepancies without accusing the authors of error",
        ],
        "methodology": [
            "Extract the estimand, sample and model from the paper.",
            "Reconstruct the data preparation step by step.",
            "Run the primary analysis and compare with the published value.",
            "Probe the choices that were not specified.",
        ],
        "starter_notebook": "labs/research_reproduction.ipynb",
        "evaluation": [
            "The reproduction is executable from a clean environment",
            "Discrepancies are investigated, not hidden",
            "Uncertainty in the comparison is reported",
        ],
        "deliverables": [
            "Reproduction notebook and environment record",
            "Comparison table of reported and reproduced values",
            "Written reproduction report",
        ],
        "extensions": [
            "Reproduce a second claim from the same paper",
            "Contact the original authors' code and reconcile differences",
        ],
    },
    {
        "id": "large-dataset",
        "title": "Large Dataset Lab",
        "level": "Expert",
        "minutes": 240,
        "problem": "Analyse a dataset that does not comfortably fit in memory, without silently changing the question.",
        "dataset": "A multi-gigabyte Parquet or partitioned CSV dataset.",
        "objectives": [
            "Use column projection, filtering and chunked processing",
            "Choose a sampling strategy that preserves the estimand",
            "Measure memory and runtime, and report what was approximated",
        ],
        "requirements": [
            "Never load the entire dataset into a single DataFrame",
            "Report row counts at every stage",
            "Compare the full-data result with a sampled result where feasible",
        ],
        "methodology": [
            "Inspect the schema and file layout first.",
            "Push filters and column selection down to the reader.",
            "Aggregate in chunks and combine partial results.",
            "Validate the parallel or chunked result against a small slice.",
        ],
        "starter_notebook": "labs/large_dataset.ipynb",
        "evaluation": [
            "The method respects the memory ceiling",
            "The sampling or chunking does not distort the estimand",
            "Resource use and approximations are documented",
        ],
        "deliverables": [
            "Scalable analysis script",
            "Resource measurements",
            "Memo on accuracy versus cost",
        ],
        "extensions": [
            "Compare a DuckDB query with a chunked pandas implementation",
            "Partition the output for downstream users",
        ],
    },
    {
        "id": "business-intelligence",
        "title": "Business Intelligence Lab",
        "level": "Intermediate",
        "minutes": 180,
        "problem": "Build an executive dashboard that supports a decision without hiding uncertainty or data quality.",
        "dataset": "A supplied operational dataset with monthly targets and segment dimensions.",
        "objectives": [
            "Define KPIs with unambiguous numerators and denominators",
            "Design a dashboard that answers a decision, not every question",
            "Communicate data-quality caveats alongside the headline",
        ],
        "requirements": [
            "Every KPI has a written definition and owner",
            "Charts use consistent scales and accessible colours",
            "The dashboard states the data freshness and known gaps",
        ],
        "methodology": [
            "Start from the decision and work backwards to the KPI.",
            "Validate the KPI against the source data.",
            "Choose the smallest set of charts that supports the decision.",
            "Add a data-quality panel and a limitations note.",
        ],
        "starter_notebook": "labs/business_intelligence.ipynb",
        "evaluation": [
            "KPI definitions are unambiguous",
            "The dashboard supports a named decision",
            "Caveats are visible, not buried",
        ],
        "deliverables": [
            "KPI dictionary",
            "Dashboard and saved chart artifacts",
            "Executive memo with recommendations and caveats",
        ],
        "extensions": [
            "Add a scenario view with explicit assumptions",
            "Test the dashboard with a stakeholder and revise",
        ],
    },
]


def lab_catalogue() -> list[dict]:
    return LABS


def find_lab(lab_id: str) -> dict | None:
    return next((lab for lab in LABS if lab["id"] == lab_id), None)