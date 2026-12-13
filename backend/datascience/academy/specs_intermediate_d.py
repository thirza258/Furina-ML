"""Course specs 22-24: the final intermediate courses.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.
"""

from __future__ import annotations

SPECS = [
    {
        "number": 22,
        "id": "experimental-design",
        "title": "Experimental Design",
        "level": "Intermediate",
        "track": "Statistics",
        "description": (
            "Design experiments that support causal claims rather than descriptions: randomisation, control "
            "groups, blocking, factorial structure, power, allocation, blinding and pre-specified analysis. "
            "The course treats the design document as the primary artefact and the analysis as something "
            "written before the outcomes are seen."
        ),
        "prerequisites": [
            "Statistics Fundamentals or equivalent.",
            "Hypothesis Testing or equivalent.",
            "Comfort with sampling variability, confidence intervals and basic regression.",
        ],
        "prerequisite_courses": ["statistics-fundamentals", "hypothesis-testing"],
        "outcomes": [
            "Randomise units to treatment and control in a way that matches a stated estimand",
            "Choose a blocking or factorial structure that removes nuisance variation or answers several questions at once",
            "Size an experiment from a declared effect, alpha, power and expected attrition",
            "Write a pre-registration and analysis plan that fixes outcomes, exclusions and comparisons before collection",
        ],
        "lesson_topics": [
            (
                "Randomisation",
                "Randomisation assigns experimental units to conditions by chance, so treatment and control groups differ only by the realised random draw and unmeasured confounders are balanced in expectation.",
                "Randomising at the customer level in an A/B test lets the difference in mean conversion estimate the average treatment effect for that population.",
                "Randomising at the wrong level, such as assigning by session when the treatment is applied to customers, breaks independence and understates the standard error.",
            ),
            (
                "Control groups",
                "A control group receives no treatment or an active comparator, providing the counterfactual against which the treated group's outcome is compared.",
                "An active control that matches current practice distinguishes the new intervention's incremental effect from the effect of simply being observed.",
                "A control that changes other conditions, such as different onboarding or measurement, confounds the treatment effect with those differences.",
            ),
            (
                "Blocking",
                "Blocking groups similar experimental units and randomises treatments within each block, so known nuisance variation is removed from treatment comparisons.",
                "Blocking by site or baseline severity in a clinical trial prevents an uneven site mix from masquerading as a treatment effect.",
                "Analysing a blocked design as if it were completely randomised ignores the block structure, inflating the residual variance and losing the precision the design was built to gain.",
            ),
            (
                "Factorial designs",
                "A factorial design crosses two or more factors so every combination of their levels is observed, allowing main effects and interactions to be estimated in one experiment.",
                "A two-by-two test of two recommendation algorithms and two message tones can reveal whether the best message depends on the algorithm.",
                "Interpreting a main effect in the presence of a strong interaction averages over conditions where the factor helps and conditions where it hurts.",
            ),
            (
                "Power and sample size",
                "Power is the probability of rejecting the null hypothesis when a specified true effect exists, and it determines the sample size needed to detect that effect reliably.",
                "An A/B test sized for a two-point lift in conversion with 80 percent power avoids a misleading null result that only reflects a short experiment.",
                "Plugging in an effect size from a small pilot as if it were known with certainty produces an optimistic sample size, because small pilots overstate effects that happened to look large.",
            ),
            (
                "Allocation ratios",
                "The allocation ratio fixes how many units enter each arm, trading per-arm precision against the cost or risk of the intervention.",
                "A two-to-one allocation to a promising treatment can provide more treated experience while retaining a control estimate, at the cost of a wider comparison interval than equal allocation.",
                "Changing an allocation ratio after looking at early results breaks the randomisation and biases the comparison, unlike a ratio declared in advance.",
            ),
            (
                "Blinding",
                "Blinding withholds treatment assignment from participants, assessors or analysts so their expectations cannot influence outcomes or measurements.",
                "Blinding the assessor who scores pain or image quality prevents knowledge of the arm from shifting borderline judgements in favour of the new treatment.",
                "Blinding only the analyst is insufficient when the participant's own expectations change the outcome being measured.",
            ),
            (
                "Pre-registration",
                "Pre-registration deposits the research question, design, primary outcome and analysis plan in a time-stamped record before data collection or inspection.",
                "Registering the primary metric and stopping rule before an A/B test makes clear whether the reported result was planned or chosen after peeking.",
                "A registration that lists several primary outcomes without priorities leaves room for selective reporting while appearing rigorous.",
            ),
            (
                "Validity threats",
                "Validity threats are specific ways a design can fail, including confounding, selection, attrition, measurement drift, spillovers and demand effects.",
                "Checking for differential attrition between arms in a retention experiment reveals whether the surviving samples are still comparable.",
                "Calling an experiment internally valid without checking whether the treatment could affect units assigned to control through interference misses a failure the randomisation cannot repair.",
            ),
            (
                "Analysis plans",
                "An analysis plan specifies the estimand, model, covariates, exclusions, missing-data handling, subgroup analyses and decision rule before outcomes are seen.",
                "Declaring a covariate-adjusted model and the handling of late conversions prevents a post-hoc model choice from manufacturing a significant result.",
                "Fitting many models and reporting the one that crosses significance inflates the false-positive rate despite a pre-registered outcome.",
            ),
        ],
        "references": [
            {"title": "NIST/SEMATECH e-Handbook: Design of Experiments", "url": "https://www.itl.nist.gov/div898/handbook/pri/pri.htm"},
            {"title": "Penn State STAT 503: Design of Experiments (free course notes)", "url": "https://online.stat.psu.edu/stat503/"},
            {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        ],
        "capstone": {
            "title": "Design a randomised experiment",
            "brief": "Take a real product or operational decision and write a complete experimental design: unit and randomisation, arms and allocation, primary estimand and outcome, blocking or factorial structure where warranted, a power calculation with stated assumptions, blinding and contamination controls, and a pre-registered analysis plan.",
            "deliverables": [
                "A design document stating the estimand, randomisation procedure and allocation ratio",
                "A power calculation with the effect size, variability, alpha and attrition assumptions made explicit",
                "A pre-registration record and analysis plan fixing primary and secondary outcomes",
                "A simulated pilot that exercises the randomisation, attrition and analysis code",
            ],
            "rubric": [
                "The unit of randomisation matches the unit of treatment and analysis",
                "The power calculation states its effect size, variability, alpha and attrition assumptions",
                "Blocking, blinding and contamination controls are justified rather than boilerplate",
                "The analysis plan fixes exclusions, missing-data handling and the decision rule before collection",
            ],
        },
        "notebook_title": "Designing a randomised experiment",
    },
    {
        "number": 23,
        "id": "time-series-analysis",
        "title": "Time Series Analysis",
        "level": "Intermediate",
        "track": "Statistics",
        "description": (
            "Analyse observations ordered in time, where dependence between neighbouring points changes what "
            "counts as evidence. The course builds the practical sequence from correct time indexing through "
            "decomposition, stationarity, naive baselines and exponential smoothing to ARIMA intuition, and it "
            "ends with backtesting and honest communication of forecast uncertainty."
        ),
        "prerequisites": [
            "Statistics Fundamentals or equivalent.",
            "Advanced Pandas or equivalent.",
            "Familiarity with regression and basic confidence intervals.",
        ],
        "prerequisite_courses": ["statistics-fundamentals", "advanced-pandas"],
        "outcomes": [
            "Build a complete time index and resample a series without gaps, duplicate periods or timezone errors",
            "Separate trend, seasonal and residual components and explain what each contributes to a forecast",
            "Use stationarity, autocorrelation and naive baselines to judge whether a model adds value",
            "Backtest forecasts on a rolling origin and report error and uncertainty at the decision horizon",
        ],
        "lesson_topics": [
            (
                "Time indexing",
                "A time index maps each observation to a timestamp or period with a defined frequency, timezone and ordering, and every later operation depends on that mapping.",
                "Parsing transaction timestamps as UTC and converting to the reporting timezone before daily aggregation prevents orders near midnight from landing on the wrong day.",
                "Storing timestamps as unsorted strings means lags and windows silently follow row order rather than chronological order.",
            ),
            (
                "Trend",
                "A trend is the slow, persistent movement in a series' level, distinct from repeating seasonal patterns and irregular noise.",
                "A local trend estimate for monthly active users keeps the growth story visible when seasonal peaks are large enough to dominate the raw series.",
                "Extrapolating a fitted linear trend indefinitely ignores saturation, regime changes and the fact that a trend is estimated from a limited window.",
            ),
            (
                "Seasonality",
                "Seasonality is a pattern that repeats at a fixed period, such as hour of day, day of week or month of year, with a shape that can change gradually.",
                "Comparing retail sales by month with the same month in previous years removes the holiday pattern that would otherwise look like a post-campaign effect.",
                "Treating a calendar effect that moved, such as a shifting holiday, as a fixed seasonal shape misaligns the comparison and distorts the estimate.",
            ),
            (
                "Decomposition",
                "Decomposition expresses a series as trend, seasonal and residual components combined additively or multiplicatively.",
                "An STL decomposition of hourly server load exposes weekly seasonality and a residual spike during an incident that a moving average would blur.",
                "Decomposing a short or strongly nonstationary series and interpreting the residual as noise hides structural breaks that the model failed to capture.",
            ),
            (
                "Stationarity",
                "A stationary series has statistical properties such as mean, variance and autocorrelation that do not depend on the time origin.",
                "Differencing a series whose level drifts stabilises its mean before an ARIMA model is fitted, while a variance-stabilising transform handles changing spread.",
                "A unit-root test that fails to reject is not proof of stationarity, and differencing an already stationary series introduces unnecessary dependence.",
            ),
            (
                "Autocorrelation",
                "Autocorrelation measures the correlation between a series and its own lagged values, and the ACF and PACF summarise it across lags.",
                "The ACF of raw web traffic decaying slowly points to trend or persistence, while the PACF helps identify how many autoregressive terms are plausible.",
                "Reading ACF bars as independent hypothesis tests at every lag ignores multiple comparisons and the correlation between the estimates.",
            ),
            (
                "Naive baselines",
                "A naive forecast repeats the last observed value or the value from the same season last cycle, providing the minimum performance any useful model must beat.",
                "A seasonal naive forecast for weekly demand is a strong benchmark that a complex model must improve on before deployment.",
                "Reporting an error metric only for a complex model's training fit hides that the model is worse than simply repeating last week.",
            ),
            (
                "Exponential smoothing",
                "Exponential smoothing forecasts by weighting recent observations more heavily than older ones, with level, trend and seasonal components updated recursively.",
                "Holt-Winters additive smoothing captures level, trend and weekly seasonality in call volume and provides an interpretable baseline for operations planning.",
                "Optimising smoothing parameters on the same observations used to report error gives an optimistic estimate and can overfit short series.",
            ),
            (
                "ARIMA intuition",
                "ARIMA models a series as an autoregressive and moving-average process after differencing it enough times to remove unit roots.",
                "A seasonal ARIMA with a weekly differencing term can represent recurring demand while retaining short-term dependence for short-horizon forecasts.",
                "Selecting orders by repeatedly differencing until a test passes, then reporting the final p-values without accounting for that search, overstates certainty.",
            ),
            (
                "Forecast evaluation",
                "Forecast evaluation compares predictions with realised outcomes using scale-appropriate errors such as MAE, RMSE or MAPE, evaluated on data the model never saw.",
                "MAE in units of daily orders communicates expected miss size to an operations team, while RMSE emphasises the large misses that drive stockouts.",
                "MAPE is undefined at zero and explodes for small actuals, so it can rank a forecast as terrible when the absolute error is trivial.",
            ),
            (
                "Backtesting",
                "Backtesting simulates deployment by training on data up to a cutoff and evaluating on the next period, then moving the cutoff forward across many origins.",
                "A rolling-origin backtest over two years of weekly data shows whether a model's accuracy holds across seasons rather than only in one lucky test window.",
                "A single chronological split can be lucky or unlucky, while shuffling observations before splitting leaks future data and flatters the model.",
            ),
            (
                "Forecast communication",
                "Forecast communication pairs a central forecast with an explicit horizon, uncertainty interval and the assumptions that would invalidate it.",
                "A demand forecast reported as a range with a stated service-level assumption lets planners order inventory against the risk they are willing to carry.",
                "Presenting a point forecast without its error distribution encourages decisions that treat the expected value as a guarantee.",
            ),
        ],
        "references": [
            {"title": "Forecasting: Principles and Practice (free online book)", "url": "https://otexts.com/fpp3/"},
            {"title": "statsmodels time series analysis documentation", "url": "https://www.statsmodels.org/stable/tsa.html"},
            {"title": "pandas time series and date functionality", "url": "https://pandas.pydata.org/docs/user_guide/timeseries.html"},
            {"title": "NIST/SEMATECH e-Handbook: Time Series Analysis", "url": "https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm"},
        ],
        "capstone": {
            "title": "Forecast a real operational series",
            "brief": "Choose a public time series with a clear decision use, build a reproducible time index, decompose the series, establish seasonal naive and exponential smoothing baselines, fit an ARIMA candidate, and compare all approaches with a rolling-origin backtest covering at least one full seasonal cycle.",
            "deliverables": [
                "A versioned dataset with timezone, frequency and aggregation documented",
                "A decomposition and stationarity assessment supported by the tests and plots used",
                "Backtest results for naive, smoothing and ARIMA models on identical forecast origins",
                "A one-page forecast briefing with a horizon, interval and stated limitations",
            ],
            "rubric": [
                "The time index is complete, ordered and free of duplicate periods",
                "Seasonal naive and simple baselines are evaluated before complex models",
                "Backtesting respects chronology and covers a full seasonal cycle",
                "Uncertainty and the decision horizon are stated in the briefing",
            ],
        },
        "notebook_title": "Forecasting an operational series",
    },
    {
        "number": 24,
        "id": "web-scraping",
        "title": "Web Scraping",
        "level": "Intermediate",
        "track": "Data engineering",
        "description": (
            "Acquire data from the web without breaking the site or the law. The course covers HTTP and HTML "
            "fundamentals, robust parsing, pagination, polite request behaviour, sessions, API-first "
            "alternatives, failure handling and reproducible storage, with an ethical frame that treats access "
            "as a privilege rather than a right."
        ),
        "prerequisites": [
            "Python Programming for Data Science or equivalent.",
            "Data Collection or equivalent.",
            "Basic familiarity with HTML, HTTP and the command line.",
        ],
        "prerequisite_courses": ["python-for-data-science", "data-collection"],
        "outcomes": [
            "Inspect an HTTP exchange and parse returned HTML with BeautifulSoup or lxml using stable selectors",
            "Handle pagination, sessions and rate limits without duplicating records or overwhelming a server",
            "Prefer a documented API and implement retries, backoff and failure logging when acquisition fails",
            "Store raw and parsed responses with provenance so a scrape can be audited and rerun responsibly",
        ],
        "lesson_topics": [
            (
                "HTTP and HTML basics",
                "An HTTP exchange pairs a request method, URL, headers and optional body with a response status, headers and content, while HTML is the markup that usually carries the data.",
                "Checking the status code, content type and response encoding before parsing distinguishes a successful page from an error page or a JSON payload.",
                "Parsing a response without checking its status code turns a 404 or 429 error page into empty or misleading records.",
            ),
            (
                "Parsing with BeautifulSoup and lxml",
                "BeautifulSoup and lxml build a navigable tree from HTML, tolerating malformed markup while exposing elements, attributes and text.",
                "lxml is fast for large documents, while BeautifulSoup's forgiving parser handles inconsistent legacy markup that would stop a stricter parser.",
                "Leaving the parser choice implicit can produce different trees across environments, so a selector that works locally returns nothing in production.",
            ),
            (
                "Selectors",
                "A selector identifies elements by tag, class, id, attribute or structural relationship, and its specificity determines how much page change it can survive.",
                "Selecting a product's price by a data attribute is more stable than selecting the fourth span inside a layout-specific div.",
                "Selectors tied to presentation classes or absolute DOM paths break at the next redesign and silently return nothing rather than raising an error.",
            ),
            (
                "Pagination",
                "Pagination splits a result set across pages linked by next-page controls, cursors or offset parameters.",
                "Following the site's next link until it disappears handles unknown page counts without guessing a total or hard-coding a limit.",
                "Incrementing a page parameter until an empty page appears can loop forever when the site serves the last page repeatedly, so cap and verify the cursor.",
            ),
            (
                "Rate limits and robots.txt",
                "Rate limits cap request frequency, and robots.txt states which paths a crawler may fetch and sometimes the crawl delay the operator requests.",
                "Reading robots.txt and spacing requests with a delay or token bucket avoids 429 responses and keeps a research crawler within the site's stated policy.",
                "Treating robots.txt as the only rule ignores terms of service, authentication boundaries and server capacity, which can still make a crawl unacceptable.",
            ),
            (
                "Sessions and cookies",
                "A session carries cookies and connection state across requests so the server can recognise a continuing interaction.",
                "A requests session reuses the connection and preserves consented preferences across paginated calls, reducing load and keeping the interaction consistent.",
                "Replaying a personal session cookie in shared code exposes an authenticated identity and can perform actions the scraper was never authorised to take.",
            ),
            (
                "API-first acquisition",
                "API-first acquisition uses a documented programmatic endpoint and its terms instead of parsing rendered pages.",
                "When a public data portal offers a JSON API with pagination and an explicit licence, consuming it is more stable and cheaper than scraping the same table from HTML.",
                "Assuming an API is unrestricted because it is public ignores authentication, quota and licence terms that still bind the client.",
            ),
            (
                "Legal and ethical constraints",
                "Legal and ethical constraints include terms of service, copyright, database rights, privacy law and the foreseeable harm of collecting or republishing personal data.",
                "Before scraping user profiles, check whether the data are personal, whether consent covers this use and whether the output could re-identify individuals even after names are removed.",
                "Removing a username column is not anonymisation when timestamps, locations and post histories still single out a person.",
            ),
            (
                "Retries and failure handling",
                "Retry logic repeats transient failures with bounded attempts and backoff, while distinguishing them from permanent errors that should not be retried.",
                "Retrying 429 and 503 responses with exponential backoff and jitter recovers from temporary throttling without synchronising every worker into a new burst.",
                "Retrying every error including 403 and 404 wastes requests, hides permission problems and can turn a correct refusal into a denial-of-service pattern.",
            ),
            (
                "Storing scraped data reproducibly",
                "Reproducible storage preserves the raw response, retrieval timestamp, request URL, status and parser version so the dataset can be audited and rebuilt.",
                "Writing each response to a content-addressed raw store before parsing lets an analyst re-parse with fixed code when a selector bug is found.",
                "Saving only the cleaned table discards the evidence needed to verify what the site returned and makes the acquisition impossible to reproduce.",
            ),
        ],
        "references": [
            {"title": "RFC 9110: HTTP Semantics", "url": "https://www.rfc-editor.org/rfc/rfc9110.html"},
            {"title": "RFC 9309: Robots Exclusion Protocol", "url": "https://www.rfc-editor.org/rfc/rfc9309.html"},
            {"title": "Beautiful Soup documentation", "url": "https://www.crummy.com/software/BeautifulSoup/bs4/doc/"},
            {"title": "Requests: HTTP for Humans documentation", "url": "https://requests.readthedocs.io/en/latest/"},
        ],
        "capstone": None,
        "notebook_title": "Acquiring a public dataset responsibly",
        "ethical_note": (
            "Treat a website as someone else's system: respect its terms of service and robots.txt, keep "
            "request rates well below what the server can bear, and identify your client so the operator can "
            "contact you. Do not collect personal data unless you have a lawful basis and a genuine need, and "
            "remember that a technically possible request is not automatically an acceptable one."
        ),
    },
]