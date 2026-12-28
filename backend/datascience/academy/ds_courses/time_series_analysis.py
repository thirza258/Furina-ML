"""Course 23: Time Series Analysis.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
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
}
