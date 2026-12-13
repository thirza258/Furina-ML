"""Ready-to-use project templates.

A template is metadata, not seeded data. It gives a project a research
question, a suggested analysis plan and chart types, so a new user can start
from a methodologically sensible workflow without an empty screen. Templates
never claim that a dataset has particular results.
"""

from __future__ import annotations

PROJECT_TEMPLATES: list[dict] = [
    {
        "slug": "customer-behaviour",
        "name": "Customer behaviour analysis",
        "description": "Investigate who customers are, how they behave, and which segments differ.",
        "research_question": "Which customer characteristics are associated with repeat purchase, and how large are the differences?",
        "dataset_hint": "A customer table with one row per customer and a repeat-purchase outcome.",
        "objectives": [
            "Profile identifiers, demographics and transaction features",
            "Describe the customer base without collapsing distinct segments",
            "Compare repeat and one-time customers, with uncertainty",
        ],
        "analyses": ["profile", "eda", "descriptive", "hypothesis_test", "correlation"],
        "charts": ["bar", "histogram", "box", "scatter"],
        "steps": [
            {"operation": "drop_duplicates", "parameters": {}, "enabled": True},
            {"operation": "fill_missing", "parameters": {"columns": [], "strategy": "median"}, "enabled": False},
        ],
        "disclaimer": "Segment differences are associations, not proof that changing a customer's attribute changes their behaviour.",
    },
    {
        "slug": "ecommerce-sales",
        "name": "E-commerce sales analysis",
        "description": "Understand revenue, order composition and seasonality.",
        "research_question": "What drives revenue variation across products and time periods, and where is the evidence weakest?",
        "dataset_hint": "Order lines with date, product, quantity, price and revenue.",
        "objectives": [
            "Check order-line duplication and missing revenue",
            "Describe revenue concentration and product mix",
            "Separate trend from seasonal patterns before forecasting",
        ],
        "analyses": ["profile", "eda", "descriptive", "correlation", "hypothesis_test"],
        "charts": ["line", "bar", "treemap", "seasonal"],
        "steps": [],
        "disclaimer": "Revenue associations can reflect price, promotion and mix simultaneously; they do not identify a causal lever.",
    },
    {
        "slug": "financial-markets",
        "name": "Financial market analysis",
        "description": "Educational analysis of price and return series.",
        "research_question": "How do returns, volatility and correlations behave across assets and time?",
        "dataset_hint": "Dated price data for one or more assets.",
        "objectives": [
            "Inspect the return distribution rather than only the mean",
            "Check stationarity and autocorrelation before modelling",
            "Report uncertainty and avoid overfitting a trading rule",
        ],
        "analyses": ["profile", "eda", "descriptive", "correlation"],
        "charts": ["line", "candlestick", "histogram", "qq", "heatmap"],
        "steps": [
            {"operation": "sort_values", "parameters": {"columns": ["date"], "ascending": True}, "enabled": True},
        ],
        "disclaimer": "This is educational analysis, not investment advice. Past patterns do not guarantee future returns.",
    },
    {
        "slug": "employee-analytics",
        "name": "Employee analytics",
        "description": "Examine workforce composition, attrition and pay patterns.",
        "research_question": "Which observed factors are associated with attrition, and how uncertain are those associations?",
        "dataset_hint": "One row per employee with department, tenure, role and outcome.",
        "objectives": [
            "Protect small groups from misleading percentages",
            "Compare attrition across groups with appropriate tests",
            "Distinguish association from a hiring or retention intervention",
        ],
        "analyses": ["profile", "eda", "descriptive", "hypothesis_test", "correlation"],
        "charts": ["bar", "box", "heatmap"],
        "steps": [],
        "disclaimer": "People analytics involves sensitive data; report aggregates carefully and avoid re-identifying individuals.",
    },
    {
        "slug": "marketing-campaign",
        "name": "Marketing campaign analysis",
        "description": "Evaluate campaign reach, response and segment differences.",
        "research_question": "Did the campaign perform differently across segments, and what response rate is compatible with the data?",
        "dataset_hint": "Campaign exposure and response records.",
        "objectives": [
            "Define response and exposure unambiguously",
            "Compare rates with confidence intervals, not only p-values",
            "Check whether groups were exposed differently",
        ],
        "analyses": ["profile", "eda", "descriptive", "hypothesis_test", "power"],
        "charts": ["bar", "line", "heatmap"],
        "steps": [],
        "disclaimer": "Observational campaign comparisons may be confounded by targeting; a randomised experiment is stronger evidence.",
    },
    {
        "slug": "healthcare-dataset",
        "name": "Healthcare dataset analysis",
        "description": "Educational analysis of clinical or public-health data.",
        "research_question": "What patient or population characteristics are associated with the recorded outcome?",
        "dataset_hint": "De-identified clinical or public-health records.",
        "objectives": [
            "Check missingness, coding and small subgroup sizes",
            "Describe outcomes with proper denominators",
            "Report limitations that clinical decision-making would require",
        ],
        "analyses": ["profile", "eda", "descriptive", "hypothesis_test", "correlation"],
        "charts": ["histogram", "box", "bar"],
        "steps": [],
        "disclaimer": "This is educational analysis, not clinical advice. Clinical decisions require validated evidence and professional judgement.",
    },
    {
        "slug": "public-policy",
        "name": "Public policy analysis",
        "description": "Investigate population indicators and policy-relevant disparities.",
        "research_question": "How do the indicators differ across regions or groups, and what could explain the pattern?",
        "dataset_hint": "Regional or group-level indicators with denominators.",
        "objectives": [
            "Check denominators and aggregation level",
            "Visualise rates rather than counts where appropriate",
            "Avoid the ecological fallacy",
        ],
        "analyses": ["profile", "eda", "descriptive", "correlation"],
        "charts": ["bar", "line", "scatter", "geo_point"],
        "steps": [],
        "disclaimer": "Group-level associations do not describe every individual in the group, and policy effects require a credible counterfactual.",
    },
    {
        "slug": "environmental-data",
        "name": "Environmental data analysis",
        "description": "Explore measurements over time and space.",
        "research_question": "How do environmental measurements vary across sites and seasons, and how uncertain are the estimates?",
        "dataset_hint": "Dated measurements with site and latitude/longitude.",
        "objectives": [
            "Inspect sensor gaps and unusual values",
            "Separate seasonal pattern from long-term trend",
            "Map coverage before interpreting a regional average",
        ],
        "analyses": ["profile", "eda", "descriptive", "correlation"],
        "charts": ["line", "seasonal", "geo_point", "geo_density"],
        "steps": [],
        "disclaimer": "Sensor placement and coverage can bias spatial summaries; a map is not a random sample of the environment.",
    },
    {
        "slug": "transportation",
        "name": "Transportation analysis",
        "description": "Analyse trips, delays, routes or demand.",
        "research_question": "When and where do delays or demand concentrate, and what variation is explained by observed conditions?",
        "dataset_hint": "Trip records with time, route and outcome.",
        "objectives": [
            "Check timestamp parsing and time-zone assumptions",
            "Describe demand and delay distributions by hour and route",
            "Distinguish operational correlation from causal attribution",
        ],
        "analyses": ["profile", "eda", "descriptive", "hypothesis_test"],
        "charts": ["line", "bar", "heatmap", "geo_point"],
        "steps": [],
        "disclaimer": "Operational data record only the trips that happened; unobserved demand can change the conclusion.",
    },
    {
        "slug": "academic-research",
        "name": "Academic research analysis",
        "description": "A reproducible workflow for a study dataset.",
        "research_question": "State the primary question, the estimand, and the analysis that will answer it before looking at the outcome.",
        "dataset_hint": "The study's de-identified analysis dataset.",
        "objectives": [
            "Prespecify the primary analysis and the handling of missing data",
            "Report descriptive statistics and uncertainty before p-values",
            "Keep every transformation and analysis reproducible",
        ],
        "analyses": ["profile", "eda", "descriptive", "hypothesis_test", "power", "assumptions"],
        "charts": ["histogram", "scatter", "box", "bar"],
        "steps": [],
        "disclaimer": "Exploratory findings after seeing the data must be labelled exploratory; they are not confirmatory tests.",
    },
]


def template_by_slug(slug: str) -> dict | None:
    return next((template for template in PROJECT_TEMPLATES if template["slug"] == slug), None)