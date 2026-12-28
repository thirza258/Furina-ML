"""Course 29: Advanced Time Series.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 29,
    "id": "advanced-time-series",
    "title": "Advanced Time Series",
    "level": "Advanced",
    "track": "Statistics",
    "description": (
        "Advanced time series covers the models used for autocorrelated, seasonal and multivariate series, "
        "from ARIMA and VAR to GARCH and state-space methods. The emphasis is on forecast uncertainty, "
        "evaluation on out-of-sample data, and the assumptions that make each model appropriate."
    ),
    "prerequisites": [
        "Advanced Statistical Modeling or equivalent.",
        "Comfort with autocorrelation, stationarity and lagged variables.",
    ],
    "prerequisite_courses": ["advanced-statistical-modeling"],
    "outcomes": [
        "Specify and diagnose ARIMA, SARIMA, VAR and state-space models",
        "Test for cointegration, structural breaks and conditional volatility",
        "Evaluate forecasts out of sample with proper scoring rules and calibrated intervals",
        "Reconcile forecasts across hierarchical levels and combine models defensibly",
    ],
    "lesson_topics": [
        (
            "ARIMA models",
            "An ARIMA(p,d,q) model combines p autoregressive terms, q moving-average terms and d differences to represent a series whose differenced form is stationary.",
            "It is a workhorse for short-horizon forecasting of a single series with autocorrelation and trend.",
            "Differencing an already stationary series and inducing an overdifferenced, non-invertible moving-average structure.",
        ),
        (
            "SARIMA models",
            "A SARIMA model adds seasonal autoregressive, differencing and moving-average terms at a specified period to the non-seasonal ARIMA structure.",
            "It handles monthly, quarterly or weekly series with recurring seasonal patterns that persist across years.",
            "Setting the seasonal period from the calendar rather than the sampling frequency, such as using 12 for weekly data.",
        ),
        (
            "Vector autoregressions",
            "A vector autoregression models each series as a linear function of its own lags and the lags of every other series in the system.",
            "It captures dynamic feedback among a small set of interacting series such as prices, demand and inventory.",
            "Interpreting individual VAR coefficients as effects rather than using impulse responses, forecasts or Granger-causality tests.",
        ),
        (
            "Cointegration",
            "Two or more integrated series are cointegrated when a linear combination of them is stationary, implying a stable long-run relationship despite individually wandering levels.",
            "It justifies an error-correction model for paired prices or for consumption and income.",
            "Regressing one integrated series on another without a cointegration test and reporting the resulting spurious relationship.",
        ),
        (
            "GARCH models",
            "GARCH models the conditional variance of a series as a function of past squared shocks and past conditional variances, producing volatility clustering.",
            "It is used in financial risk and any series where the mean is stable but the variance changes over time.",
            "Fitting GARCH to a series with an unmodelled trend or strong mean dynamics, so the volatility model absorbs the mean misspecification.",
        ),
        (
            "State-space models",
            "A state-space model represents an observed series as a measurement of a latent state that evolves according to a transition equation.",
            "It decomposes trend, seasonality and noise and handles missing observations and nowcasting naturally.",
            "Fixing variance parameters at arbitrary constants instead of estimating or profiling them, which distorts the extracted components.",
        ),
        (
            "Kalman filtering",
            "The Kalman filter recursively updates the distribution of a latent state from its prior and the latest observation, and it is exact under linear dynamics and Gaussian errors.",
            "It supports online tracking, signal extraction and forecasting with partial or noisy observations.",
            "Applying a linear-Gaussian filter to a process with regime switches or nonlinear dynamics and treating the output as exact.",
        ),
        (
            "Structural breaks",
            "A structural break is a change in one or more parameters of the data-generating process at an unknown date, which invalidates pooling across the break.",
            "Break tests guide whether to shorten the estimation window, add a regressor or model regimes explicitly.",
            "Fitting one model across a break and interpreting the average relationship as though it were stable throughout.",
        ),
        (
            "Spectral intuition",
            "The spectral density decomposes the variance of a stationary series across frequencies, with peaks identifying periodic components and a slowly decaying spectrum indicating persistence.",
            "It helps detect seasonality and business-cycle components before committing to a parametric model.",
            "Reading a spectral peak from a short, detrended or windowed series as a genuine cycle without checking resolution and leakage.",
        ),
        (
            "Hierarchical forecasting",
            "Hierarchical forecasting produces forecasts at several aggregation levels and reconciles them so that the levels add up consistently.",
            "Retail planning needs store, region and national forecasts that agree rather than contradictory totals.",
            "Forecasting each level independently and publishing totals that do not equal the sum of their components.",
        ),
        (
            "Forecast combination",
            "Combining forecasts from several models reduces expected error when their errors are not perfectly correlated and no single model dominates at every horizon.",
            "Simple averages or estimated weights often beat selecting one model, especially across horizons and series.",
            "Estimating combination weights on the same observations used to report forecast accuracy.",
        ),
        (
            "Uncertainty and evaluation",
            "Forecast uncertainty is summarised by a predictive distribution whose calibration and sharpness are assessed out of sample with proper scoring rules such as CRPS.",
            "Rolling-origin evaluation and interval coverage reveal whether a model is useful beyond its point forecasts.",
            "Evaluating on a single train-test split and reporting only a point-error metric that rewards a biased but precise forecast.",
        ),
    ],
    "references": [
        {"title": "Forecasting: Principles and Practice, 3rd edition (free online)", "url": "https://otexts.com/fpp3/"},
        {"title": "statsmodels time series analysis documentation", "url": "https://www.statsmodels.org/stable/tsa.html"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
        {"title": "CRAN Time Series Analysis task view", "url": "https://cran.r-project.org/web/views/TimeSeries.html"},
    ],
    "capstone": {
        "title": "Forecast a real series with honest uncertainty",
        "brief": (
            "Forecast a public time series over a rolling origin, comparing a seasonal ARIMA, a state-space or "
            "exponential-smoothing benchmark and a combination. Report interval calibration and check for "
            "structural breaks before pooling history."
        ),
        "deliverables": [
            "Exploratory plots and stationarity or break diagnostics",
            "Model specifications and rolling-origin forecast code",
            "Point and interval accuracy with a proper scoring rule",
            "A forecast memo with assumptions and failure modes",
        ],
        "rubric": [
            "Model order and differencing follow diagnostics",
            "Evaluation is genuinely out of sample across origins",
            "Intervals are assessed for calibration",
            "Breaks and regime changes are discussed",
        ],
    },
    "notebook_title": "Forecasting with uncertainty",
}
