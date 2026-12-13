"""Course specs 19-21: visualization storytelling, feature engineering and business analytics.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.
"""

from __future__ import annotations

SPECS = [
    {
        "number": 19,
        "id": "data-visualization-storytelling",
        "title": "Data Visualization Storytelling",
        "level": "Intermediate",
        "track": "Visualization",
        "description": (
            "Charts do not speak for themselves, so this course treats visualization as the craft of arranging "
            "evidence into an argument a specific audience can follow. You will choose encodings under real "
            "constraints, design small multiples and annotations, represent uncertainty and colour honestly, and "
            "revise a visual story after observing how readers interpret it. The measure of success is the decision "
            "a viewer can make, not the polish of the figure."
        ),
        "prerequisites": [
            "Data Visualization Fundamentals or equivalent.",
            "Introduction to Exploratory Data Analysis or equivalent.",
        ],
        "prerequisite_courses": ["data-visualization-fundamentals", "introduction-to-eda"],
        "outcomes": [
            "Structure a chart sequence that moves from context to evidence to a recommended decision",
            "Select an encoding that fits the comparison, the medium and the available space",
            "Design small multiples, annotations and colour scales that remain honest under review",
            "Critique and revise a chart after observing how a real audience interprets it",
        ],
        "lesson_topics": [
            (
                "Narrative structure for analytical charts",
                "A visualization narrative sequences context, evidence and implication so a viewer can follow the argument without the author in the room.",
                "An incident review opens with the baseline error rate, shows the change that followed deployment and ends with the decision the team must make.",
                "Presenting a polished conclusion chart without the baseline or comparison that makes it interpretable leaves the audience unable to judge the claim.",
            ),
            (
                "Chart choice under constraints",
                "Chart choice under constraints selects an encoding from the job the chart must do, whether comparison, distribution, relationship, composition or change, within the space and medium available.",
                "A phone-width slide that needs one comparison is better served by a horizontal bar chart than by a twelve-category line chart.",
                "Choosing a pie chart for many categories, or a dual axis that forces two unrelated units onto one plot, obscures the comparison the chart exists to support.",
            ),
            (
                "Small multiples",
                "Small multiples repeat one chart design across panels that share scales so viewers compare patterns across groups instead of relearning the encoding.",
                "Plotting daily orders for each region in a grid with common axes reveals that the coastal regions follow a different weekly rhythm.",
                "Letting each panel choose its own axis range makes every group look equally volatile and hides the differences the grid is meant to show.",
            ),
            (
                "Annotation",
                "Annotation adds short text and visual marks that name the event, threshold or reading the audience should take from the data.",
                "A revenue timeline marks the pricing change and the release date directly on the line so the reader does not have to infer timing from a separate legend.",
                "Labelling every point turns annotation into clutter, and an annotation that asserts a cause the data cannot support overstates the evidence.",
            ),
            (
                "Colour semantics",
                "Colour semantics assign meaning consistently: sequential palettes for ordered magnitude, diverging palettes for deviations around a meaningful midpoint and categorical palettes for unordered groups.",
                "A churn heatmap uses a sequential ramp for rate magnitude, while a variance report uses a diverging ramp centred on zero so gains and losses read in opposite directions.",
                "Using a rainbow palette for ordered values creates false boundaries between adjacent colours and gives the middle of the range more visual weight than the ends.",
            ),
            (
                "Uncertainty visuals",
                "Uncertainty visuals show the range or distribution of plausible values rather than a single estimate, using error bars, bands or intervals whose meaning is stated.",
                "A forecast chart shades an 80 percent prediction interval and labels it, so a reader can see that the recent uptick remains inside normal variation.",
                "Adding error bars without saying whether they represent standard deviation, standard error or a confidence interval invites readers to assume the narrowest interpretation.",
            ),
            (
                "Dashboards as narrative instruments",
                "A dashboard is a maintained display of a small set of monitored measures designed for repeated viewing and operational decisions.",
                "A support dashboard shows ticket backlog, first-response time and reopen rate against a weekly target, all refreshed from the same governed query.",
                "Adding every available metric creates a wall of numbers no one monitors, and a dashboard without an owner or refresh schedule drifts into stale decoration.",
            ),
            (
                "Audience calibration",
                "Audience calibration adjusts the amount of method detail, the vocabulary and the requested decision to the knowledge and authority of the people viewing the chart.",
                "An executive summary leads with the decision and the confidence in it, while an appendix carries the sample definition and exclusion rules for the analysts who will audit the work.",
                "Explaining the modelling method to a sponsor who needs a decision wastes attention, just as omitting a metric definition can let a reader take away the wrong number.",
            ),
            (
                "Accessible visualization",
                "Accessible visualization keeps meaning available without relying on colour alone, supports screen readers through text alternatives and stays legible at large text sizes and high contrast.",
                "A line chart uses direct labels and distinct dash patterns as well as colour, and its caption states the main trend so the information survives a black-and-white print or a screen reader.",
                "Relying on red and green alone to signal good and bad excludes colour-blind readers and fails in greyscale printing.",
            ),
            (
                "Critiquing misleading axes",
                "A misleading-axis critique checks whether truncation, aspect ratio, inconsistent scales or a cherry-picked window exaggerates a difference beyond what the data support.",
                "Reviewing a vendor's growth chart, you notice the y-axis starts at 90 percent and the window begins after a dip, so you request the full series before accepting the trend.",
                "Truncating a bar chart's baseline turns small differences into dramatic ones, and a truncated line axis can imply a change that is within ordinary fluctuation.",
            ),
            (
                "Presentation versus report",
                "A presentation supports a live argument with a few sequential visuals, while a report supports independent reading with self-contained figures, method notes and detail a reader can revisit.",
                "The same churn analysis becomes five slides for a review meeting and a twelve-page report whose charts carry full captions and source notes.",
                "Projecting a dense report page as a slide forces the audience to read instead of listen, and leaving a presentation chart uncaptioned makes it unusable once it is shared by email.",
            ),
            (
                "Revision by critique",
                "Revision by critique treats feedback as evidence about what a viewer understood and iterates the chart until the intended reading survives without the author's narration.",
                "Showing a draft to three colleagues and asking what they concluded reveals that the colour legend was read backwards, prompting a direct-label fix.",
                "Defending the first version or applying cosmetic tweaks without retesting leaves the same misunderstanding in place, and revising only for beauty can remove the comparison the critique was about.",
            ),
        ],
        "references": [
            {"title": "Fundamentals of Data Visualization (free book)", "url": "https://clauswilke.com/dataviz/"},
            {"title": "Data Visualization: A Practical Introduction (free book)", "url": "https://socviz.co/"},
            {"title": "W3C Web Content Accessibility Guidelines 2.2", "url": "https://www.w3.org/TR/WCAG22/"},
            {"title": "ColorBrewer: colour advice for maps and charts", "url": "https://colorbrewer2.org/"},
        ],
        "capstone": {
            "title": "A visual argument from raw data to a recommendation",
            "brief": "Take a public dataset with a real decision attached and build a short sequence of charts that states the question, shows the comparison, quantifies uncertainty and names an action. Test the sequence on three readers, record what they concluded, and revise until the intended reading survives without you present.",
            "deliverables": [
                "A one-page visual narrative of no more than five charts with source notes",
                "A static, accessible version with alt text and colour-safe encodings",
                "A critique log from three test readers with the resulting revisions",
                "A short decision memo tied directly to the charts",
            ],
            "rubric": [
                "Each chart answers one stated question and earns its place",
                "Encodings and axes are appropriate and honestly scaled",
                "Uncertainty and limitations are visible without narration",
                "Revisions respond to observed reader misunderstandings",
            ],
        },
        "notebook_title": "Charts that make an argument",
    },
    {
        "number": 20,
        "id": "feature-engineering",
        "title": "Feature Engineering",
        "level": "Intermediate",
        "track": "Machine learning",
        "description": (
            "Features decide much of what a model can learn, so this course treats their construction as a design "
            "problem with correctness requirements. You will encode categorical data, scale and transform inputs, "
            "build interaction, temporal and text features, and guard against the leakage that inflates validation "
            "scores. The final lesson turns the work into a documented, versioned feature contract that training and "
            "serving can share."
        ),
        "prerequisites": [
            "pandas Fundamentals or equivalent.",
            "Data Cleaning or equivalent.",
            "Statistics Fundamentals or equivalent.",
        ],
        "prerequisite_courses": ["pandas-fundamentals", "data-cleaning", "statistics-fundamentals"],
        "outcomes": [
            "Choose encodings and scalings that match each feature's type and the model's assumptions",
            "Build interaction, temporal and text features from raw event and document data",
            "Detect and prevent target and temporal leakage in a feature pipeline",
            "Document a versioned feature set that training and serving can share",
        ],
        "lesson_topics": [
            (
                "Feature types and model assumptions",
                "A feature is a measurable input to a model, and its type, whether numeric, categorical, ordinal, temporal, text or derived, determines which transformations and models are valid.",
                "Separating a customer's tenure in months, plan tier and signup weekday highlights that only the first is continuous and the other two need encoding.",
                "Treating an ordinal rating or a postal code as a continuous number imposes an order or distance the values do not have.",
            ),
            (
                "Encoding categorical variables",
                "Categorical encoding converts labels into numeric representations, such as one-hot columns for unordered categories or ordinal codes for a defined order.",
                "One-hot encoding a payment method with four levels lets a linear model estimate a separate effect per method, while target encoding suits a high-cardinality merchant identifier.",
                "One-hot encoding thousands of unique values creates a sparse matrix that overfits, and target encoding computed on the training rows without out-of-fold statistics leaks the target.",
            ),
            (
                "Scaling and normalisation",
                "Scaling puts numeric features on comparable ranges, using standardisation to zero mean and unit variance or min-max scaling to a fixed interval.",
                "Distance-based models such as k-nearest neighbours and regularised linear models need standardisation so a revenue column in thousands does not dominate a ratio bounded by one.",
                "Fitting the scaler on the full dataset before splitting leaks test-set information into training, and tree-based models usually do not need scaling at all.",
            ),
            (
                "Transformations for shape",
                "A transformation reshapes a feature's distribution or its relationship with the target, such as a logarithm for skew, a square for curvature or a binning rule for non-linearity.",
                "Applying log1p to a heavily right-skewed claim amount reduces the influence of a few large claims and makes a linear model's errors closer to symmetric.",
                "Taking a log of a variable that contains zeros or negatives produces invalid values, and adding an arbitrary constant changes the interpretation of the coefficient.",
            ),
            (
                "Interaction features",
                "An interaction feature encodes the combined effect of two or more variables when their joint influence differs from the sum of their separate effects.",
                "Multiplying price by a promotion flag lets a model capture that discounts lift demand far more in the premium segment than in the budget segment.",
                "Adding many pairwise interactions without regularisation inflates dimensionality and fits noise, and a ratio whose denominator can be zero produces undefined values.",
            ),
            (
                "Temporal features",
                "Temporal features convert timestamps into model inputs such as elapsed time, calendar components, lags, rolling aggregates and time since a prior event.",
                "For churn prediction, days since last login, login count in the past 28 days and whether the account was created on a weekend carry more signal than the raw timestamp.",
                "A random train-test split on time-ordered events leaks future information, so the split must respect time and every lag must be built only from data available at the prediction moment.",
            ),
            (
                "Text features",
                "Text features turn documents into numeric representations, from bag-of-words and TF-IDF counts to embeddings and task-specific token statistics.",
                "TF-IDF weighted unigrams and bigrams on support tickets separate billing complaints from technical faults before a classifier is trained.",
                "Fitting a vectorizer before the train-test split leaks vocabulary and document frequencies, and stripping negation during preprocessing can reverse the meaning of a review.",
            ),
            (
                "Preventing leakage",
                "Leakage occurs when a feature or preprocessing step uses information that will not be available at prediction time or that comes from the evaluation period.",
                "Recalculating a customer's average order value only from orders placed before the prediction date prevents future purchases from inflating the feature's apparent power.",
                "High cross-validated accuracy that collapses in production is a classic leakage symptom, often caused by target-derived aggregates or by fitting imputers on the full dataset.",
            ),
            (
                "Feature selection",
                "Feature selection keeps a subset of inputs chosen for predictive value, stability, cost or interpretability, using filter, wrapper or embedded methods.",
                "Recursive feature elimination or L1 regularisation can trim hundreds of engineered columns to a manageable set before a model is deployed to a latency-sensitive service.",
                "Selecting features on the full dataset and then reporting cross-validated performance overstates accuracy, because selection must sit inside the resampling loop.",
            ),
            (
                "Documenting a feature set",
                "A feature set is a versioned contract describing each feature's definition, source, transformation, freshness and ownership.",
                "A feature dictionary records that days_since_last_login is computed nightly from the authentication log, excludes admin accounts and is owned by the growth team.",
                "Leaving feature definitions in notebook cells lets a retrained model silently use a different calculation, so training and serving pipelines must share one definition.",
            ),
        ],
        "references": [
            {"title": "scikit-learn preprocessing documentation", "url": "https://scikit-learn.org/stable/modules/preprocessing.html"},
            {"title": "scikit-learn feature extraction documentation", "url": "https://scikit-learn.org/stable/modules/feature_extraction.html"},
            {"title": "Feature Engineering and Selection (free online book)", "url": "https://www.feat.engineering/"},
            {"title": "pandas window operations user guide", "url": "https://pandas.pydata.org/docs/user_guide/window.html"},
        ],
        "capstone": {
            "title": "A leakage-safe feature pipeline",
            "brief": "Build a feature pipeline for a public tabular dataset with mixed numeric, categorical, temporal and text columns, fit every transformation inside cross-validation, and compare the engineered model against a raw-feature baseline with a written account of what each feature group contributes.",
            "deliverables": [
                "A pipeline that fits all transformations only on training folds",
                "A feature dictionary with source, definition and freshness for every column",
                "A leakage audit listing each risky feature and the test applied to it",
                "A short report comparing the baseline and engineered models",
            ],
            "rubric": [
                "Every transformation is fitted inside the training fold",
                "Encodings and scalings suit the feature type and model family",
                "Temporal and text features use only information available at prediction time",
                "The feature dictionary lets another analyst rebuild the set",
            ],
        },
        "notebook_title": "From raw columns to a feature contract",
    },
    {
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
    },
]