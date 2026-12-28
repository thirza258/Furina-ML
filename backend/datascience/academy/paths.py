"""Learning paths, specializations and completion certifications.

A path is a recommended order with a reason for each step. Specializations
are optional bundles. Certifications record completion of platform
requirements and explicitly are not accredited professional qualifications.

Each certification lists its courses explicitly. Selecting them by level would
silently add every new course at that level to an existing certification and
take eligibility away from people who had already met its requirements.
"""

from __future__ import annotations

LEARNING_PATHS: list[dict] = [
    {
        "id": "beginner",
        "name": "Path A — Data Science Beginner",
        "level": "Fundamental",
        "audience": "No prior data experience; comfortable using a computer.",
        "outcome": "Load, clean, summarise and visualise a dataset, then complete a first small investigation.",
        "course_ids": [
            "introduction-to-data-science",
            "python-for-data-science",
            "mathematics-for-data-science",
            "statistics-fundamentals",
            "probability-fundamentals",
            "numpy-fundamentals",
            "pandas-fundamentals",
            "sql-for-data-science",
            "data-cleaning",
            "data-visualization-fundamentals",
            "introduction-to-eda",
        ],
        "project": {
            "title": "First data science project",
            "brief": "Take a public dataset, document its provenance, clean it reproducibly, answer one question with summary statistics and a chart, and write a two-page report.",
        },
        "notes": [
            "Do the Python course before NumPy and pandas if you have never programmed.",
            "Every course can be opened directly; the path is a suggestion, not a lock.",
        ],
    },
    {
        "id": "professional-analyst",
        "name": "Path B — Professional Data Analyst",
        "level": "Intermediate",
        "audience": "Comfortable with spreadsheets or basic SQL; aims to own analytical reporting.",
        "outcome": "Run independent analyses, choose appropriate tests, build dashboards and communicate recommendations.",
        "course_ids": [
            "advanced-sql",
            "business-analytics",
            "statistical-inference",
            "hypothesis-testing",
            "experimental-design",
            "data-visualization-storytelling",
            "advanced-eda",
            "advanced-experimental-analysis",
        ],
        "project": {
            "title": "Analytical decision memo",
            "brief": "Use a business dataset to answer a decision question with a dashboard, a statistical comparison and a one-page recommendation that states uncertainty.",
        },
        "notes": [
            "Statistics courses assume the fundamental sequence or equivalent prior study.",
            "The business intelligence lab is the recommended capstone vehicle.",
        ],
    },
    {
        "id": "data-scientist",
        "name": "Path C — Data Scientist",
        "level": "Advanced",
        "audience": "Has programming and statistical foundations; aims to build models and reason about causes.",
        "outcome": "Conduct advanced EDA, build statistical and predictive models, estimate causal effects, and analyse time series.",
        "course_ids": [
            "statistical-inference",
            "advanced-eda",
            "feature-engineering",
            "advanced-statistical-modeling",
            "causal-inference",
            "time-series-analysis",
            "advanced-time-series",
            "data-mining-patterns",
            "research-methods",
        ],
        "project": {
            "title": "Research capstone",
            "brief": "Design an investigation with a stated estimand, execute it on real data, compare at least two approaches, and defend the conclusions and limitations.",
        },
        "notes": [
            "Do not skip causal inference if your data are observational.",
            "Predictive performance and causal claims are different targets; the courses treat them separately.",
        ],
    },
    {
        "id": "research",
        "name": "Path D — Research Data Scientist",
        "level": "Expert",
        "audience": "Wants to read, reproduce and extend research-grade methods.",
        "outcome": "Implement advanced statistical methods, reason about high-dimensional inference, and reproduce published findings.",
        "course_ids": [
            "probability-fundamentals",
            "statistical-learning-theory",
            "advanced-bayesian-computation",
            "high-dimensional-statistics",
            "advanced-optimization",
            "nonparametric-statistics",
            "probabilistic-graphical-models",
            "research-methods",
        ],
        "project": {
            "title": "Independent research project",
            "brief": "Reproduce a published result, then extend it with a justified variation. Report every deviation, software version and random seed.",
        },
        "notes": [
            "These courses assume calculus, linear algebra and programming fluency.",
            "The Research Reproduction Lab is the minimum practical requirement for this path.",
        ],
    },
]


SPECIALIZATIONS: list[dict] = [
    {
        "id": "business-product-analytics",
        "name": "Business & Product Analytics",
        "course_ids": [
            "business-analytics",
            "experimental-design",
            "advanced-experimental-analysis",
            "data-visualization-storytelling",
        ],
        "description": "KPIs, cohort and funnel thinking, experimentation and decision communication.",
        "disclaimer": "Business analytics teaching is educational; it is not a substitute for your organisation's financial or legal review.",
    },
    {
        "id": "finance-quantitative",
        "name": "Finance & Quantitative Analytics",
        "course_ids": [
            "time-series-analysis",
            "advanced-time-series",
            "advanced-econometrics",
            "statistical-inference",
        ],
        "description": "Financial statistics, volatility, econometrics and quantitative research discipline.",
        "disclaimer": "This is educational analysis, not investment advice. Past patterns do not guarantee future returns.",
    },
    {
        "id": "healthcare",
        "name": "Healthcare Data Science",
        "course_ids": [
            "survival-analysis",
            "hypothesis-testing",
            "causal-inference",
            "statistical-inference",
        ],
        "description": "Epidemiological statistics, clinical data handling and survival analysis.",
        "disclaimer": "This is educational analysis, not clinical advice. Clinical decisions require validated evidence and professional judgement.",
    },
    {
        "id": "marketing",
        "name": "Marketing Analytics",
        "course_ids": [
            "business-analytics",
            "experimental-design",
            "causal-inference",
            "text-analytics",
        ],
        "description": "Attribution, campaign experiments, segmentation and customer behaviour.",
        "disclaimer": "Attribution from observational campaign data is not the same as incremental causal lift.",
    },
    {
        "id": "social-science",
        "name": "Social Science Analytics",
        "course_ids": [
            "experimental-design",
            "causal-inference",
            "network-analytics",
            "research-methods",
        ],
        "description": "Survey analysis, sampling, social networks and demographic statistics.",
        "disclaimer": "Group-level patterns do not describe every individual in the group; avoid the ecological fallacy.",
    },
    {
        "id": "scientific-research",
        "name": "Scientific & Research Analytics",
        "course_ids": [
            "scientific-computing",
            "nonparametric-statistics",
            "high-dimensional-statistics",
            "research-methods",
        ],
        "description": "Simulation, numerical methods, reproducibility and research-grade inference.",
        "disclaimer": "Reproducing a result is necessary but not sufficient for establishing it; independent replication is stronger evidence.",
    },
    {
        "id": "machine-learning-engineering",
        "name": "Machine Learning & AI Engineering",
        "course_ids": [
            "computer-vision",
            "recommendation-systems",
            "reinforcement-learning",
            "graph-machine-learning",
            "production-ml-engineering",
        ],
        "description": "Visual recognition, recommendation, sequential decision-making, graph learning and the engineering that keeps models reliable in production.",
        "disclaimer": "A benchmark score does not certify a deployed system; evaluate on the population and conditions it will serve, and keep a person accountable for consequential automated decisions.",
    },
    {
        "id": "generative-ai-retrieval",
        "name": "Generative AI & Retrieval",
        "course_ids": [
            "vector-search-retrieval",
            "language-models-from-scratch",
            "diffusion-generative-models",
        ],
        "description": "How search systems find relevant items among millions, and how language and diffusion models generate text and images, each built from scratch and measured honestly.",
        "disclaimer": "Generated text and images can be fluent and wrong, biased or copied from training data; check claims against sources, label synthetic media and keep a person accountable for consequential uses.",
    },
]


CERTIFICATIONS: list[dict] = [
    {
        "id": "fundamentals",
        "name": "Data Science Fundamentals",
        "level": "Fundamental",
        "course_ids": [
            "introduction-to-data-science",
            "mathematics-for-data-science",
            "probability-fundamentals",
            "statistics-fundamentals",
            "python-for-data-science",
            "numpy-fundamentals",
            "pandas-fundamentals",
            "data-collection",
            "sql-for-data-science",
            "data-cleaning",
            "data-visualization-fundamentals",
            "introduction-to-eda",
        ],
        "requirements": [
            "Complete all 12 fundamental courses and their lesson knowledge checks.",
            "Pass each course examination at 70% or above.",
            "Submit the first data science project with a reproducible pipeline and report.",
            "Complete at least one fundamental lab, such as the EDA Investigation Lab.",
        ],
        "assessment": "Automatically checked course progress plus instructor or self-review of the project rubric.",
        "disclaimer": "This is a platform completion record, not an accredited professional qualification.",
    },
    {
        "id": "intermediate",
        "name": "Intermediate Data Scientist",
        "level": "Intermediate",
        "course_ids": [
            "advanced-python-for-data-analysis",
            "advanced-pandas",
            "advanced-sql",
            "statistical-inference",
            "hypothesis-testing",
            "advanced-eda",
            "data-visualization-storytelling",
            "feature-engineering",
            "business-analytics",
            "experimental-design",
            "time-series-analysis",
            "web-scraping",
        ],
        "requirements": [
            "Complete all 12 intermediate courses and their checks.",
            "Pass each examination at 70% or above.",
            "Submit an independent analytical investigation with a defensible test choice and uncertainty reporting.",
            "Complete the Statistical Testing Lab and the Business Intelligence Lab.",
        ],
        "assessment": "Course checks, examination scores and project rubric.",
        "disclaimer": "This is a platform completion record, not an accredited professional qualification.",
    },
    {
        "id": "advanced",
        "name": "Advanced Data Scientist",
        "level": "Advanced",
        "course_ids": [
            "advanced-statistical-modeling",
            "bayesian-statistics",
            "multivariate-statistics",
            "causal-inference",
            "advanced-time-series",
            "survival-analysis",
            "geospatial-data-science",
            "text-analytics",
            "network-analytics",
            "advanced-visualization",
            "data-mining-patterns",
            "advanced-experimental-analysis",
        ],
        "requirements": [
            "Complete the 12 advanced data science courses this certificate lists (courses 25-36) and their checks.",
            "Pass each examination at 75% or above.",
            "Submit an advanced project that compares methods and reports uncertainty.",
            "Complete either the Causal Inference Lab or the Time-Series Lab.",
        ],
        "assessment": "Course checks, examination scores and capstone rubric.",
        "disclaimer": "This is a platform completion record, not an accredited professional qualification.",
    },
    {
        "id": "expert-research",
        "name": "Expert Data Science Research",
        "level": "Expert",
        "course_ids": [
            "statistical-learning-theory",
            "advanced-bayesian-computation",
            "causal-inference-advanced",
            "nonparametric-statistics",
            "high-dimensional-statistics",
            "advanced-econometrics",
            "probabilistic-graphical-models",
            "advanced-optimization",
            "distributed-data-processing",
            "streaming-data-science",
            "data-engineering-for-scientists",
            "scientific-computing",
            "prescriptive-analytics",
            "research-methods",
        ],
        "requirements": [
            "Complete the 14 expert data science courses this certificate lists (courses 37-50) and their checks.",
            "Pass each examination at 80% or above.",
            "Reproduce a published analytical result in the Research Reproduction Lab.",
            "Submit an independent research project with code, environment record and a limitations section.",
        ],
        "assessment": "Course checks, examination scores, reproduction report and research capstone review.",
        "disclaimer": "This is a platform completion record, not an accredited professional qualification or a research degree.",
    },
]


def path_catalogue() -> list[dict]:
    return LEARNING_PATHS


def specialization_catalogue() -> list[dict]:
    return SPECIALIZATIONS


def certification_catalogue() -> list[dict]:
    return CERTIFICATIONS