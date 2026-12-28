"""Course 21: Business Analytics.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 21,
    "id": "business-analytics",
    "title": "Business Analytics",
    "level": "Intermediate",
    "track": "Domain analytics",
    "description": (
        "This course turns business questions into measurable analysis: defining metrics, reading revenue and "
        "margin, segmenting customers, and tracking cohorts and funnels. It connects those measurements to unit "
        "economics, forecasts and decision thresholds, and closes with the communication habits and data-quality "
        "limits that shape what a business analysis can honestly claim. Every technique is practised on the kind "
        "of operational data a company actually produces."
    ),
    "prerequisites": [
        "Statistics Fundamentals or equivalent.",
        "SQL for Data Science or equivalent.",
        "Data Visualization Storytelling or equivalent.",
    ],
    "prerequisite_courses": [
        "statistics-fundamentals",
        "sql-for-data-science",
        "data-visualization-storytelling",
    ],
    "outcomes": [
        "Define versioned KPIs with explicit formulas, populations and owners",
        "Separate revenue growth from margin, mix and retention effects",
        "Read cohort, retention, funnel and unit-economics results without common biases",
        "Set decision thresholds and communicate recommendations with stated uncertainty",
    ],
    "lesson_topics": [
        (
            "KPI definitions that hold",
            "A key performance indicator is a named, versioned measure with an explicit formula, population, time window and owner.",
            "Defining active customer as one with a purchase in the last 30 days, rather than merely an open account, changes the retention series and must be fixed before comparing quarters.",
            "Letting each team compute its own version of the same metric produces conflicting numbers in one meeting, and an unowned KPI drifts silently.",
        ),
        (
            "Revenue and margin",
            "Revenue is the value of goods or services recognised in a period, while margin subtracts the direct costs attributable to producing or delivering them.",
            "A product line can grow revenue while gross margin falls if discounts and delivery costs rise faster than sales, so the review reports both.",
            "Comparing revenue across periods without holding currency, recognition policy and product mix constant mixes real growth with accounting and mix effects.",
        ),
        (
            "Customer segmentation",
            "Customer segmentation partitions a customer base into groups that differ in needs, value or behaviour so that analysis and action can be targeted.",
            "Grouping customers by purchase frequency and average order value reveals a high-value occasional segment that a recency-only campaign would miss.",
            "Building segments from clusters without checking their stability or business meaning produces labels that shift between runs and that no one can act on.",
        ),
        (
            "Cohort analysis",
            "Cohort analysis tracks groups defined by a shared starting event, such as signup month, and compares their behaviour over comparable time since that event.",
            "Plotting monthly retention curves by signup cohort shows whether a recent onboarding change improved the whole curve or only the first week.",
            "Comparing cohorts at different ages, or letting later cohorts have shorter observation windows, makes a fresh cohort look better only because it has had less time to churn.",
        ),
        (
            "Retention measurement",
            "Retention measures the share of a defined cohort still active after a given period, where both activity and the period must be specified.",
            "A weekly retention table for a subscription app distinguishes day-7 return from month-3 subscription renewal, which move for different reasons.",
            "Computing retention from a snapshot of current users suffers from survivorship bias, and changing the activity definition mid-series breaks comparability.",
        ),
        (
            "Funnel analysis",
            "Funnel analysis counts how many users reach each ordered step of a process and where they drop out between steps.",
            "A checkout funnel from cart to payment shows an 18 percent loss at the address step, which directs engineering effort to form validation rather than to advertising.",
            "A funnel that ignores users who take steps in a different order or return later understates conversions, and adding unrelated steps creates a drop that is not actionable.",
        ),
        (
            "Unit economics",
            "Unit economics compares the revenue and variable cost attributable to one customer or transaction, often expressed as customer lifetime value against acquisition cost.",
            "If a subscription's monthly contribution margin is 12 dollars and acquisition costs 90 dollars, payback takes about eight months and the channel is viable only if churn stays low.",
            "Using revenue instead of contribution margin in lifetime value, or ignoring the payback period, makes an unprofitable acquisition channel look attractive.",
        ),
        (
            "Targets versus forecasts",
            "A target is a committed goal, while a forecast is an evidence-based estimate of what is likely to happen, and the two answer different questions.",
            "A quarterly review shows both the sales target and the forecast generated from pipeline data, so the gap between ambition and expectation is explicit.",
            "Asking analysts to forecast the target, or adjusting the forecast until it equals the target, destroys the forecast's value as an early warning.",
        ),
        (
            "Decision thresholds",
            "A decision threshold is the cut-off on a predicted score or metric at which an action is taken, chosen from the costs and benefits of each outcome rather than from a default.",
            "A fraud model's threshold is set where the expected cost of missed fraud equals the cost of manually reviewing a flagged transaction, not at an arbitrary probability of 0.5.",
            "Optimising a threshold for accuracy on an imbalanced problem hides the asymmetry between false positives and false negatives and can make the deployed system useless.",
        ),
        (
            "Dashboard design for operations",
            "A business dashboard presents a small set of owned metrics at a stated refresh cadence, with comparisons and definitions that support a recurring decision.",
            "A weekly revenue dashboard pairs each metric with its target, prior period and data freshness timestamp, and links to the query that computes it.",
            "A dashboard that displays dozens of vanity metrics without targets or owners gets viewed once and never drives a decision.",
        ),
        (
            "Communicating with stakeholders",
            "Stakeholder communication translates an analysis into the decision, the evidence, the uncertainty and the next action in language the audience can act on.",
            "A one-page memo leads with the recommendation, states its expected effect and confidence, and lists the two assumptions that would change the conclusion.",
            "Leading with method and caveats buries the recommendation, while omitting uncertainty invites overconfident commitments the data cannot support.",
        ),
        (
            "Limitations of business data",
            "Business data are collected for operations rather than analysis, so they carry selection, measurement and definition problems that limit what any model can conclude.",
            "Sales records cover only customers who converted, so estimating demand from them ignores everyone who visited and left without a trace.",
            "Treating an operational system's fields as unbiased measurements ignores that cancellation reasons are optional, statuses change over time and missing values often mean a process step did not happen.",
        ),
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "Investor.gov: Financial Statements basics", "url": "https://www.investor.gov/introduction-investing/investing-basics/how-to-invest/financial-statements"},
        {"title": "OECD Glossary of Statistical Terms", "url": "https://stats.oecd.org/glossary/"},
        {"title": "PostgreSQL aggregate functions documentation", "url": "https://www.postgresql.org/docs/current/functions-aggregate.html"},
    ],
    "capstone": {
        "title": "A growth and retention diagnosis for a subscription business",
        "brief": "Using a public subscription or e-commerce dataset, define a consistent KPI set, segment customers, analyse retention by signup cohort, build a purchase funnel and compute unit economics. Recommend one action with an explicit decision threshold, and state the assumptions and data limitations behind it.",
        "deliverables": [
            "A KPI dictionary with formula, population, window and owner for every metric",
            "Cohort retention and funnel charts with comparable windows",
            "A unit-economics table with contribution margin and payback period",
            "A one-page recommendation with a decision threshold and limitations",
        ],
        "rubric": [
            "Metric definitions are consistent across every chart and table",
            "Cohorts are compared at equal age and funnels count ordered steps correctly",
            "Unit economics uses contribution margin rather than revenue alone",
            "Recommendations separate forecast from target and state uncertainty",
        ],
    },
    "notebook_title": "From KPI definitions to a business recommendation",
    "ethical_note": (
        "Business analytics usually draws on customer records, and operational convenience is not consent. "
        "Extract only the columns the question requires, aggregate or pseudonymise identifiers before analysis, "
        "and restrict row-level outputs to the people who need them. Never let a dashboard expose an individual "
        "customer's contact details, payment data or inferred vulnerability, and review retention, segmentation "
        "and unit-economics work against the organisation's privacy obligations and the purpose for which the "
        "data were originally collected."
    ),
}
