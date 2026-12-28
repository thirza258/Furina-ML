"""Course 23: Time Series Analysis.

See ``datascience.academy.ml_courses`` for the detailed lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_TIME_INDEX = '''import pandas as pd

# Five orders logged in UTC; the business reports in New York time (UTC-5 in early March 2026)
stamps = pd.to_datetime(["2026-03-02 03:30", "2026-03-02 04:10", "2026-03-02 14:00",
                         "2026-03-03 02:45", "2026-03-03 16:20"]).tz_localize("UTC")
orders = pd.Series([120.0, 80.0, 200.0, 50.0, 90.0], index=stamps)
by_utc_day = orders.groupby(orders.index.floor("D")).sum()
local = orders.tz_convert("America/New_York")
by_local_day = local.groupby(local.index.floor("D")).sum()
print("UTC days:  ", {str(k.date()): v for k, v in by_utc_day.items()})
print("local days:", {str(k.date()): v for k, v in by_local_day.items()})

# Clocks go forward on 8 March 2026, so that local day has only 23 hours
midnights = pd.date_range("2026-03-07", periods=3, freq="D", tz="America/New_York")
print("hours in each local day:", [d.total_seconds() / 3600 for d in midnights[1:] - midnights[:-1]])

# String dates in row order: shift(1) pairs each row with the row above it
raw = pd.DataFrame({"day": ["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-05"],
                    "sales": [30.0, 10.0, 20.0, 50.0]})
raw["lag_by_row"] = raw["sales"].shift(1)
print(raw.to_string(index=False))
clean = raw.assign(day=pd.to_datetime(raw["day"])).sort_values("day").set_index("day")["sales"].asfreq("D")
print("after sorting and asfreq('D'):", clean.tolist())
print("lag by time:                  ", clean.shift(1).tolist())
'''

_CODE_TREND = '''import numpy as np

# Monthly active users (thousands) that saturate: a logistic curve plus noise, ten years
rng = np.random.default_rng(0)
t = np.arange(120)
truth = 500 / (1 + np.exp(-(t - 30) / 8))
users = truth + rng.normal(0, 8, t.size)

# Fit a straight line to the first 30 months and extrapolate it
slope, intercept = np.polyfit(t[:30], users[:30], 1)
print(f"slope fitted on months 0-29: {slope:.2f} thousand users per month")
for month in (35, 59, 89, 119):
    print(f"month {month:3d}: line {intercept + slope * month:6.1f}   actual {users[month]:6.1f}")

# A local trend: the slope of a centred 7-month average, which changes as the curve bends
local = np.convolve(users, np.ones(7) / 7, mode="valid")    # element k is centred on month k + 3
for month in (20, 30, 45, 60, 90):
    print(f"local slope around month {month}: {local[month - 2] - local[month - 3]:6.2f}")
'''

_CODE_SEASONALITY = '''import numpy as np
import pandas as pd

# Three years of monthly sales with a December peak and 6% yearly growth
rng = np.random.default_rng(1)
months = pd.date_range("2023-01-01", periods=36, freq="MS")
pattern = np.array([0.80, 0.78, 0.92, 0.97, 1.00, 1.02, 1.00, 0.98, 0.97, 1.03, 1.15, 1.38])
level = 200 * 1.06 ** (np.arange(36) / 12)
sales = pd.Series(level * pattern[months.month - 1] * rng.normal(1, 0.02, 36), index=months).round(1)

jan, dec = sales["2025-01-01"], sales["2024-12-01"]
print(f"Dec 2024 {dec}, Jan 2025 {jan}: month-on-month change {100 * (jan / dec - 1):+.1f}%")
print(f"Jan 2024 {sales['2024-01-01']}: year-on-year change {100 * (jan / sales['2024-01-01'] - 1):+.1f}%")

# Seasonal subseries: the average of each calendar month relative to its year's mean
ratio = sales / sales.groupby(sales.index.year).transform("mean")
by_month = ratio.groupby(ratio.index.month).mean().round(3)
print("seasonal ratio, Jan..Dec:", by_month.tolist())
print("strongest month:", int(by_month.idxmax()), " weakest:", int(by_month.idxmin()))
'''

_CODE_DECOMPOSITION = '''import numpy as np
import pandas as pd

# Eight weeks of daily server load with a weekly pattern and a one-day incident (+80) on day 30
rng = np.random.default_rng(2)
days = np.arange(56)
weekly = np.array([60.0, 62, 61, 63, 58, 35, 30])
weekly -= weekly.mean()
load = 300 + 0.5 * days + weekly[days % 7] + rng.normal(0, 3, 56)
load[30] += 80

trend = pd.Series(load).rolling(7, center=True).mean().to_numpy()   # odd period: a plain centred average
detrended = load - trend
index = np.array([np.nanmean(detrended[j::7]) for j in range(7)])
index -= index.mean()
resid = load - trend - index[days % 7]

print("seasonal index by weekday:", index.round(1))
print("true weekly pattern:      ", weekly.round(1))
print(f"remainder on day 30: {resid[30]:.1f}; other days in the same weekday position: {resid[2::7][resid[2::7] < 50].round(1)}")
print("trend minus true line, days 25-35:", (trend[25:36] - (300 + 0.5 * days[25:36])).round(1))
'''

_CODE_STATIONARITY = '''import numpy as np

rng = np.random.default_rng(3)
# 5000 random walks of 100 steps with unit-variance shocks
walks = np.cumsum(rng.normal(size=(5000, 100)), axis=1)
for t in (10, 50, 100):
    print(f"random walk: variance across paths at t = {t:3d}: {walks[:, t - 1].var():6.1f}")
steps = np.diff(walks, axis=1)
print(f"first differences: variance at t = 10 and 99: {steps[:, 8].var():.2f}, {steps[:, 97].var():.2f}")

# Differencing a series that is already stationary
noise = rng.normal(size=(5000, 100))
over = np.diff(noise, axis=1)
lag1 = np.mean([np.corrcoef(row[:-1], row[1:])[0, 1] for row in over[:1000]])
print(f"white noise variance {noise.var():.2f}; after differencing {over.var():.2f}, lag-1 correlation {lag1:.3f}")

# A log transform stabilises spread that grows with the level
level = 100 * np.exp(np.cumsum(rng.normal(0.01, 0.05, 120)))
for name, x in [("raw", level), ("log", np.log(level))]:
    d = np.diff(x)
    print(f"{name}: sd of changes, first vs last 40 months: {d[:40].std():.4f} vs {d[-40:].std():.4f}")
'''

_CODE_AUTOCORRELATION = '''import numpy as np
from scipy.linalg import solve_toeplitz


def acf(x, nlags):
    d = x - x.mean()
    return np.array([d[: len(d) - k] @ d[k:] / (d @ d) for k in range(nlags + 1)])


rng = np.random.default_rng(4)
n, lags = 200, 40
band = 1.96 / np.sqrt(n)
outside = np.array([np.abs(acf(rng.normal(size=n), lags)[1:]) > band for _ in range(1000)])
print(f"white noise: share of lag bars outside the band {outside.mean():.3f}")
print(f"share of series with at least one bar outside among 40 lags: {outside.any(axis=1).mean():.3f}")

# AR(1) with coefficient 0.7: the ACF decays, the PACF cuts off after lag 1
x = np.zeros(n + 100)
e = rng.normal(size=n + 100)
for t in range(1, n + 100):
    x[t] = 0.7 * x[t - 1] + e[t]
x = x[100:]
r = acf(x, 5)
pacf = [solve_toeplitz(r[:k], r[1:k + 1])[-1] for k in range(1, 6)]
print("AR(1) acf  lags 1-5:", r[1:].round(3), " theory:", (0.7 ** np.arange(1, 6)).round(3))
print("AR(1) pacf lags 1-5:", np.round(pacf, 3), " band:", round(band, 3))
'''

_CODE_BASELINES = '''import numpy as np

# Four years of monthly demand; train on the first three, test on the fourth
rng = np.random.default_rng(5)
t = np.arange(48)
season = 15 * np.sin(2 * np.pi * t / 12)
y = 200 + 0.5 * t + season + rng.normal(0, 4, 48)
train, test = y[:36], y[36:]

# A "complex" model: a degree-6 polynomial in time plus 11 month dummies, fitted by least squares
def design(tt):
    s = tt / 47
    poly = np.column_stack([s ** k for k in range(7)])
    dummies = np.eye(12)[tt % 12][:, 1:]
    return np.column_stack([poly, dummies])

coef, *_ = np.linalg.lstsq(design(t[:36]), train, rcond=None)
fit_train, fit_test = design(t[:36]) @ coef, design(t[36:]) @ coef
snaive = train[-12:]

mae = lambda a, f: np.mean(np.abs(a - f))
print(f"complex model: training MAE {mae(train, fit_train):.2f}, test MAE {mae(test, fit_test):.2f}")
print(f"seasonal naive: test MAE {mae(test, snaive):.2f}")
print(f"seasonal naive's in-sample MAE (lag-12 errors in training): {mae(train[12:], train[:-12]):.2f}")
print(f"complex model's test errors in the last three months: {(test - fit_test)[-3:].round(1)}")
'''

_CODE_SMOOTHING = '''import numpy as np

# Local-level data (random-walk level plus noise), 500 short series of 30 points plus 30 more for testing
rng = np.random.default_rng(6)
reps, n = 500, 60
level = 50 + np.cumsum(rng.normal(0, 0.5, (reps, n)), axis=1)
y = level + rng.normal(0, 1.0, (reps, n))
alphas = np.linspace(0.02, 1.0, 50)

# SES one-step errors for every series and every alpha at once
state = np.repeat(y[:, :1], len(alphas), axis=1)
sq_err = np.zeros((reps, len(alphas), n))
for t in range(1, n):
    sq_err[:, :, t] = (y[:, t:t + 1] - state) ** 2
    state = alphas * y[:, t:t + 1] + (1 - alphas) * state

in_sample = sq_err[:, :, 1:30].mean(axis=2)          # error on the 29 points used to choose alpha
best = in_sample.argmin(axis=1)
out_sample = sq_err[:, :, 30:].mean(axis=2)
rows = np.arange(reps)
print(f"mean in-sample MSE at each series' best alpha: {in_sample[rows, best].mean():.3f}")
print(f"mean MSE of the same alpha on the next 30 points: {out_sample[rows, best].mean():.3f}")
print(f"chosen alphas: median {np.median(alphas[best]):.2f}, 10th-90th percentile {np.percentile(alphas[best], 10):.2f}-{np.percentile(alphas[best], 90):.2f}")
print(f"out-of-sample MSE of one fixed alpha = 0.4 for all: {out_sample[:, np.argmin(np.abs(alphas - 0.4))].mean():.3f}")
print("weights alpha*(1-alpha)^j for alpha = 0.4, j = 0..4:", (0.4 * 0.6 ** np.arange(5)).round(3))
'''

_CODE_ARIMA = '''import numpy as np

# ARIMA(1,1,0) with drift: the monthly change follows an AR(1) around 2 units a month
rng = np.random.default_rng(7)
reps, n, h = 300, 120, 6
change = np.zeros((reps, n))
for t in range(1, n):
    change[:, t] = 2 + 0.6 * (change[:, t - 1] - 2) + rng.normal(0, 1, reps)
y = 100 + np.cumsum(change, axis=1)
train, future = y[:, : n - h], y[:, n - h:]

errors_arima, errors_naive, coefs = [], [], []
for row, fut in zip(train, future):
    d = np.diff(row)                                     # difference once: the I in ARIMA
    X = np.column_stack([np.ones(len(d) - 1), d[:-1]])   # AR(1) on the differences by least squares
    c, phi = np.linalg.lstsq(X, d[1:], rcond=None)[0]
    coefs.append(phi)
    last_d, level, path = d[-1], row[-1], []
    for _ in range(h):
        last_d = c + phi * last_d
        level += last_d                                  # integrate: add the forecast change
        path.append(level)
    errors_arima.append(np.abs(fut - path))
    errors_naive.append(np.abs(fut - row[-1]))
print(f"mean estimated phi: {np.mean(coefs):.3f} (true 0.6)")
print("MAE by horizon, ARIMA(1,1,0):", np.mean(errors_arima, axis=0).round(2))
print("MAE by horizon, naive:       ", np.mean(errors_naive, axis=0).round(2))
'''

_CODE_EVALUATION = '''import numpy as np

actual = np.array([0.5, 1.0, 2.0, 40.0, 50.0, 45.0])      # daily orders of a product that is often slow
model_a = np.array([1.5, 2.0, 1.0, 39.0, 49.0, 46.0])     # misses by 1 unit everywhere
model_b = np.array([0.5, 1.0, 2.0, 30.0, 60.0, 35.0])     # perfect on slow days, misses by 10 on busy days
history = np.array([1.0, 0.0, 3.0, 38.0, 47.0, 44.0, 2.0, 1.0, 0.0, 41.0, 52.0, 43.0])


def scores(f):
    e = actual - f
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAPE %": 100 * np.mean(np.abs(e / actual)),
            "MASE": np.mean(np.abs(e)) / np.mean(np.abs(np.diff(history)))}


for name, f in [("A", model_a), ("B", model_b)]:
    print(name, {k: round(float(v), 3) for k, v in scores(f).items()})
with np.errstate(divide="ignore"):
    print("MAPE when one actual is 0:", 100 * np.mean(np.abs((np.array([0.0, 10.0]) - np.array([1.0, 9.0])) / np.array([0.0, 10.0]))))
'''

_CODE_BACKTESTING = '''import numpy as np
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor

# A random walk "price", modelled with the time index as its only feature
rng = np.random.default_rng(8)
y = 50 + np.cumsum(rng.normal(0, 1, 300))
X = np.arange(300).reshape(-1, 1)
knn = KNeighborsRegressor(n_neighbors=3)


def cv_mae(splitter):
    maes = []
    for tr, te in splitter.split(X):
        knn.fit(X[tr], y[tr])
        maes.append(np.mean(np.abs(y[te] - knn.predict(X[te]))))
    return np.array(maes)


shuffled = cv_mae(KFold(5, shuffle=True, random_state=0))
ordered = cv_mae(TimeSeriesSplit(5, test_size=30))
print(f"shuffled 5-fold MAE {shuffled.mean():.2f}  (each test point sits between training neighbours)")
print(f"time-ordered folds MAE {ordered.mean():.2f}, by fold {ordered.round(2)}")

# Naive forecasts 10 steps ahead from 30 origins: how much one origin can mislead
origins = np.arange(150, 290, 5)
errs = np.array([np.mean(np.abs(y[o + 1:o + 11] - y[o])) for o in origins])
print(f"naive 10-step MAE over {len(origins)} origins: mean {errs.mean():.2f}, smallest {errs.min():.2f}, largest {errs.max():.2f}")
'''

_CODE_COMMUNICATION = '''import numpy as np

# Backtest errors of a weekly demand forecast: horizons 1-4 weeks, spread growing with the horizon
rng = np.random.default_rng(9)
h = np.arange(1, 5)


def simulate_errors(size):
    return rng.normal(0, 1, (size, 4)) * (20 * np.sqrt(h)) + rng.standard_t(5, (size, 4)) * 5


calib = simulate_errors(52)                              # one year of past origins
point = np.array([500.0, 510.0, 505.0, 520.0])           # next four weeks' point forecasts
lo, hi = point + np.quantile(calib, 0.1, axis=0), point + np.quantile(calib, 0.9, axis=0)
for k in range(4):
    print(f"week {k + 1}: forecast {point[k]:.0f}, 80% interval [{lo[k]:.0f}, {hi[k]:.0f}]")

# Stock to the point forecast or to the 90% quantile of one-week-ahead errors (a 90% service target),
# then count stock-outs over the next 52 weeks; repeat with 1000 fresh years
rates = {"point forecast": [], "90% quantile": []}
for _ in range(1000):
    past, future = simulate_errors(52)[:, 0], simulate_errors(52)[:, 0]
    rates["point forecast"].append(np.mean(future > 0))
    rates["90% quantile"].append(np.mean(future > np.quantile(past, 0.9)))
for name, r in rates.items():
    print(f"stock to the {name:14s}: stock-out share mean {np.mean(r):.3f}, 10th-90th percentile {np.percentile(r, 10):.2f}-{np.percentile(r, 90):.2f}")
'''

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
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Time indexing",
            "definition": "A time index maps each observation to a timestamp or period with a defined frequency, timezone and ordering, and every later operation depends on that mapping.",
            "application": "Parsing transaction timestamps as UTC and converting to the reporting timezone before daily aggregation prevents orders near midnight from landing on the wrong day.",
            "pitfall": "Storing timestamps as unsorted strings means lags and windows silently follow row order rather than chronological order.",
            "objectives": [
                "Convert UTC timestamps to the reporting timezone before aggregating to days, and explain why a local day next to a daylight-saving change has 23 or 25 hours.",
                "Turn a raw extract into a regular series: parse, sort, resolve duplicated periods, set a frequency and verify that no period is missing.",
                "Choose the right aggregation (sum, mean or last value) when resampling flows, levels and rates to a coarser frequency.",
            ],
            "sections": [
                {
                    "title": "Instants, periods and frequency",
                    "body": (
                        "A timestamp marks an instant: the moment an order was placed or a sensor was read. A period is an interval: a day, a week, a calendar month. Raw data usually arrive as instants, while analysis and forecasting work on periods, so the first job is to decide which periods you need and how each instant is assigned to one. That assignment needs three things to be explicit: the frequency (daily, weekly, monthly), the anchor (weeks ending on Sunday or on Monday, months labelled by their first day or their last) and the timezone in which a day begins."
                        "\n\n"
                        "A regular series has exactly one value per period, in time order, with no period missing. Only then do positional operations mean what they say: shift(1) is the previous period, a rolling window of 12 is a year, and differencing at lag 12 compares a month with the same month a year earlier."
                        "\n\n"
                        "Periods are not all the same length. February has 28 days in a non-leap year and January 31, so a monthly total for February is 9.7% lower than January's at a constant daily rate. Months also contain between 20 and 23 weekdays in 2026. Such calendar effects are part of the time index, not of demand, and they should be handled deliberately: by modelling daily rates, by adjusting for trading days, or at least by naming them when a month looks weak."
                    ),
                },
                {
                    "title": "Timezones and daylight saving",
                    "body": (
                        "Store instants in UTC, which never jumps, and convert to the reporting timezone only when you assign instants to local days or hours. A transaction at 03:30 UTC on 2 March is still 1 March in New York, five hours behind, so aggregating in UTC moves late-evening orders into the next day and makes the busiest evening of a promotion appear in the wrong day's total."
                        "\n\n"
                        "Named timezones such as Europe/London or America/New_York include the daylight-saving rules, which fixed offsets do not. In 2026 clocks in the United Kingdom go forward on 29 March and back on 25 October, so those two local days have 23 and 25 hours. A count of hourly events summed by local day therefore changes by about 4% on those days with no change in behaviour. Some local times do not exist (01:30 on 29 March in London) and some occur twice (01:30 on 25 October); pandas raises an error when it is asked to localise such times unless you say how to resolve them."
                        "\n\n"
                        "Two rules prevent most errors. Keep the UTC instant as the stored fact and derive local fields from it. And state the timezone of every daily or hourly series in its documentation, because the same data aggregated in two timezones are two different series."
                    ),
                },
                {
                    "title": "Making a series regular",
                    "body": (
                        "Raw extracts are rarely regular. The build notebook's export has string dates, shuffled rows and two months that were loaded twice. The repair follows a fixed order:"
                        "\n\n"
                        "1. Parse dates with an explicit format, so that 03/04 cannot be read as either March or April."
                        "\n"
                        "2. Sort by time. Many pandas operations, including shift and rolling, follow row order and will not complain about unsorted rows."
                        "\n"
                        "3. Resolve duplicated periods with a rule you can state: drop exact copies from a double load, keep the latest revision of a corrected figure, or sum genuinely separate records."
                        "\n"
                        "4. Reindex to the complete range at the chosen frequency (asfreq or reindex), which turns every missing period into an explicit missing value."
                        "\n"
                        "5. Decide what a missing period means. If no record means no sales, fill with zero; if it means the system was down, the value is unknown and should stay missing or be imputed with a flag."
                        "\n\n"
                        "Finally, check rather than assume: the index is sorted and unique, it has the intended frequency, and the number of missing periods is the one you expect. These checks cost a line each, and they catch the errors that otherwise surface weeks later as a strange seasonal pattern."
                    ),
                },
                {
                    "title": "Resampling and aligning series",
                    "body": (
                        "Changing to a coarser frequency requires an aggregation that matches what the variable measures:"
                        "\n\n"
                        "- Flows accumulate over the period, such as units sold, visits or rainfall: sum them."
                        "\n"
                        "- Levels are states at an instant, such as inventory, a price or an account balance: take the last value of the period, or its average if that is the question."
                        "\n"
                        "- Rates and ratios, such as conversion rate or average basket size, must be recomputed from their numerators and denominators; averaging daily rates weights a quiet day as heavily as a busy one."
                        "\n\n"
                        "Two further details matter at the edges. The current period is usually incomplete, so a monthly total for a month in progress looks like a collapse; exclude it or scale it by the elapsed share. And when series are combined, they must share the same frequency, anchor and timezone before they are joined; for irregular events, an as-of join that takes the latest known value at or before each timestamp avoids pairing an event with information from its future."
                        "\n\n"
                        "Only after these steps are lags, moving windows and differences safe, because only then does position in the array mean position in time."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a 4% drop caused by the clock",
                "body": (
                    "A web service in London receives a steady 500 requests per hour, and the dashboard reports requests per local day. Most days have 24 hours, so the daily total is 24 × 500 = 12,000."
                    "\n\n"
                    "On Sunday 29 March 2026 the clocks go forward at 01:00 GMT to 02:00 BST, and the local day from midnight to midnight lasts only 23 hours. Converting hourly UTC timestamps to Europe/London and grouping by local date gives 28 March: 12,000; 29 March: 11,500; 30 March: 12,000. On Sunday 25 October 2026 the clocks go back and the local day lasts 25 hours: 24 October: 12,000; 25 October: 12,500; 26 October: 12,000."
                    "\n\n"
                    "So the dashboard shows a 4.2% fall in March (500 / 12,000) and a 4.2% rise in October with no change in behaviour at all. Two fixes work. Report requests per hour of local time, which divides each day's total by its 23, 24 or 25 hours and gives 500 every day. Or report by UTC day, which is always 24 hours long but misaligns with the local business day by an hour in summer. The wrong fix is to treat the two days as anomalies and delete them: they are real data recorded on unusual days."
                ),
            },
            "code": {
                "title": "Local days, a 23-hour day and lags that follow row order",
                "source": _CODE_TIME_INDEX,
                "explanation": (
                    "In UTC the five orders fall on 2 March (400) and 3 March (140). In New York time, five hours behind, the two early-morning orders move to 1 March and the 02:45 order to 2 March, giving 200, 250 and 90. The local day of 8 March has 23 hours. With rows out of order, shift(1) pairs 10 with 30 and 50 with 20; after sorting and asfreq('D') the missing 4 January appears as NaN and the lag by time becomes NaN, 10, 20, 30, NaN."
                ),
            },
            "practice": [
                "Convert the five UTC orders of the code to Asia/Tokyo (UTC+9) and recompute the daily totals; say which orders change day and why.",
                "In the build notebook's data section, delete the drop_duplicates() step and run the cell: read the error that asfreq raises and explain why failing loudly is better than silently keeping both loads.",
                "Write a function that reports, for a monthly DatetimeIndex, whether it is sorted, which months are duplicated and which are missing, and run it on the raw export of the build notebook before and after cleaning.",
                "Generate hourly UTC timestamps from 24 to 26 October 2026, count them per local day in Europe/London, and divide by the hours in each local day to get a rate that is flat.",
            ],
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "Trend",
            "definition": "A trend is the slow, persistent movement in a series' level, distinct from repeating seasonal patterns and irregular noise.",
            "application": "A local trend estimate for monthly active users keeps the growth story visible when seasonal peaks are large enough to dominate the raw series.",
            "pitfall": "Extrapolating a fitted linear trend indefinitely ignores saturation, regime changes and the fact that a trend is estimated from a limited window.",
            "objectives": [
                "Estimate a trend with a centred moving average and explain why an even period such as 12 months needs a 2×12 average.",
                "Distinguish a deterministic trend from a stochastic local trend and state what each implies for long-horizon forecasts and their uncertainty.",
                "Show with the code why a straight line fitted to a limited window misleads when growth accelerates or saturates.",
            ],
            "sections": [
                {
                    "title": "A trend as a smooth of the series",
                    "body": (
                        "The trend, or trend-cycle, is what remains when short-term noise and the seasonal pattern are averaged away. The simplest estimator is a moving average over exactly one season. Because the seasonal effects of one complete cycle sum to zero, every window of m consecutive values contains each season once and the pattern cancels."
                        "\n\n"
                        "For an odd period the window is centred on t. For an even period, such as 12 months, a window of 12 values has no middle observation, so two adjacent 12-month averages are averaged again. The result is the 2×12 moving average, which uses 13 values with half weight on the two ends:"
                        "\n\n"
                        "    T̂_t = (½ y_{t−6} + y_{t−5} + … + y_{t+5} + ½ y_{t+6}) / 12"
                        "\n\n"
                        "The weights are symmetric and sum to 1, so a straight line passes through unchanged and a stable seasonal pattern is removed exactly; the worked example confirms both to rounding error. The price is the ends: the first and last six months have no trend value, and the last available estimate is centred six months before the end of the data. A centred average describes the past; it cannot be used at a forecast origin without first being given values it does not yet have."
                    ),
                },
                {
                    "title": "Global and local trends",
                    "body": (
                        "A deterministic trend is a fixed function of time, for example y_t = a + b·t + u_t with stationary noise u_t. Every deviation from the line is temporary, so long-horizon forecasts stay close to the line and their uncertainty stays bounded. A stochastic trend moves with accumulated shocks. The random walk with drift, y_t = y_{t−1} + b + ε_t, has the same average slope b, but each shock shifts all later values permanently, and the variance of an h-step forecast error grows in proportion to h."
                        "\n\n"
                        "The local linear trend used to simulate the build notebook's demand goes one step further: the slope itself changes a little each month. Methods such as Holt's linear smoothing estimate a level and a slope that are updated with every observation, which suits that kind of series."
                        "\n\n"
                        "The distinction decides how the trend is removed. A deterministic trend is removed by regression on time; a stochastic trend by differencing. Using the wrong one causes damage: regressing a random walk on time leaves residuals that still wander, while differencing a series that is a line plus white noise creates a moving-average error with coefficient −1, a dependence the data did not have. The unit-root tests of the stationarity lesson try to tell the two cases apart, with limited power."
                    ),
                },
                {
                    "title": "Extrapolation and its limits",
                    "body": (
                        "A trend is estimated from a window of data, and nothing in that window guarantees it will continue. Growth saturates when a market is served, capacity caps output, prices change, competitors arrive. In the code below, a line fitted to the first 30 months of a saturating adoption curve has a slope of 7.44 thousand users a month. It under-forecasts the steep middle of the curve (236.9 against 328.5 at month 35) and then overshoots as the curve flattens: 861.5 against 509.3 at month 119."
                        "\n\n"
                        "Three practices limit the damage:"
                        "\n\n"
                        "- Prefer local trends that re-estimate the slope as data arrive, and compare their forecasts with a flat (naive) forecast in a backtest."
                        "\n"
                        "- Use damped-trend methods, which shrink the extrapolated slope towards zero as the horizon grows, when there is no reason to expect growth to continue at the same rate."
                        "\n"
                        "- Model growth that is proportional to the level on the log scale, where it becomes additive, and transform back at the end."
                        "\n\n"
                        "Above all, judge a trend extrapolation the way it will be used: by its errors at the horizons you care about, measured on periods it did not see. A trend that fits the past well is not evidence that it will fit the future."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a December peak that hides growth",
                "body": (
                    "Monthly active users (in thousands) follow a straight trend, 200 + 2t, plus a seasonal pattern that repeats every year: −20, −25, −10, −5, 0, 5, 10, 5, 0, 5, 15 and 20 from January to December. The pattern sums to zero."
                    "\n\n"
                    "From December of the first year (t = 11) to January of the second (t = 12) the raw series falls from 242 to 204, a drop of 38. A report that compares consecutive months would describe a collapse. The trend over the same month rose by 2."
                    "\n\n"
                    "The 2×12 moving average recovers that. At t = 11 it averages t = 5, …, 17 with half weight on the two ends. The seasonal values in that window cover every month once, with June counted half at each end, so they cancel; the trend values average to the middle one because a line is symmetric about its centre. The result is 222.0 at t = 11 and 224.0 at t = 12, exactly 200 + 2t, and over all 24 months where it exists the 2×12 average differs from the true trend by at most 3 × 10⁻¹⁴."
                    "\n\n"
                    "Real series add noise, a slope that changes and a seasonal pattern that drifts, so the recovery is no longer exact: in the build notebook the estimated trend is within 1.76 units (RMSE) of the simulated level."
                ),
            },
            "code": {
                "title": "Extrapolating a line fitted to the early months",
                "source": _CODE_TREND,
                "explanation": (
                    "The line fitted to months 0-29 has a slope of 7.44 thousand users per month. Because the curve is still accelerating, the line falls short at months 35 and 59 (236.9 and 415.3 against 328.5 and 481.7) and then overshoots as adoption saturates: 638.4 against 513.2 at month 89 and 861.5 against 509.3 at month 119. The slope of a centred 7-month average tells the real story: 12.56 around month 20, 16.66 at the inflection near month 30, 6.92 at month 45, 0.94 at month 60 and −1.16 at month 90."
                ),
            },
            "practice": [
                "Refit the line in the code on months 0-59 instead of 0-29 and compare its month-119 forecast with 861.5 and the actual 509.3.",
                "In Step 1 of the build notebook, plot parts['trend'] minus true_trend over the development period and identify the months where the estimated trend is furthest from the truth.",
                "Implement a damped Holt forecast, ℓ + (φ + φ² + … + φ^h)·b, and compare its 2023 forecast with holt() from Step 5 for φ = 0.8 and 0.95.",
            ],
            "build_step": 1,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Seasonality",
            "definition": "Seasonality is a pattern that repeats at a fixed period, such as hour of day, day of week or month of year, with a shape that can change gradually.",
            "application": "Comparing retail sales by month with the same month in previous years removes the holiday pattern that would otherwise look like a post-campaign effect.",
            "pitfall": "Treating a calendar effect that moved, such as a shifting holiday, as a fixed seasonal shape misaligns the comparison and distorts the estimate.",
            "objectives": [
                "Identify the period of a seasonal pattern from a seasonal subseries table and from peaks of the ACF at multiples of the period.",
                "Decide between additive and multiplicative seasonality by checking whether the seasonal swing grows with the level of the series.",
                "Explain how Holt–Winters' γ lets a seasonal pattern change gradually, and how moving holidays and trading days must be handled separately.",
            ],
            "sections": [
                {
                    "title": "Periods, and series with more than one",
                    "body": (
                        "The period m is the number of observations in one seasonal cycle: 12 for monthly data with a yearly pattern, 4 for quarterly data, 7 for daily data with a weekly pattern, 24 for hourly data with a daily pattern. Many series have several: hourly electricity demand has a daily cycle of 24 hours and a weekly one of 168, and daily retail sales have a weekly pattern and a yearly one of about 365.25 days, which is not even a whole number."
                        "\n\n"
                        "Two diagnostics find the period. A seasonal subseries table puts the values of each season side by side, one row per year and one column per month, and shows whether every January looks like the other Januaries. And the ACF of a seasonal series has peaks at lags m, 2m, …: in the build notebook the ACF of monthly demand is 0.632 at lag 12 but only 0.548 at lag 6."
                        "\n\n"
                        "Seasonal effects should be estimated from several complete cycles. With two years of monthly data every seasonal index rests on two values per month, and any unusual month moves its index by half of its deviation; that is why the build notebook keeps ten years for development."
                    ),
                },
                {
                    "title": "Additive or multiplicative",
                    "body": (
                        "In additive seasonality the seasonal effect is a fixed number of units: December adds 20 units whether the level is 100 or 300. In multiplicative seasonality it is a fixed proportion: December is 43% above the annual average, so the swing in units grows with the level."
                        "\n\n"
                        "    additive: y_t = T_t + S_t + R_t        multiplicative: y_t = T_t × S_t × R_t"
                        "\n\n"
                        "The diagnostic is visual and simple: if the peaks and troughs fan out as the series grows, the pattern is multiplicative. Taking logarithms turns a multiplicative model into an additive one, log y = log T + log S + log R, so additive methods can be applied to the log series and the forecasts transformed back; the back-transformed point forecast is then a median rather than a mean."
                        "\n\n"
                        "The choice affects forecasts most at long horizons on growing series. An additive model fitted to a multiplicative series under-states future peaks and over-states future troughs. Holt–Winters exists in both versions, and the code computes seasonal ratios (each month divided by its year's mean), the natural summary for multiplicative seasonality: December's average ratio is 1.432 and February's 0.753."
                    ),
                },
                {
                    "title": "Seasonal patterns that change",
                    "body": (
                        "Real seasonal patterns drift: shopping moves online, a school calendar changes, a product's peak month shifts. Methods differ in how fast they let the pattern change."
                        "\n\n"
                        "- Classical decomposition assumes one fixed pattern for the whole sample."
                        "\n"
                        "- The seasonal naive forecast uses only the last cycle, which adapts at once but also copies last year's noise."
                        "\n"
                        "- Holt–Winters sits between the two. Each time a month is observed, its seasonal value moves a fraction γ towards the latest seasonal deviation:"
                        "\n\n"
                        "    s_t = γ (y_t − ℓ_{t−1} − b_{t−1}) + (1 − γ) s_{t−m}"
                        "\n\n"
                        "Unrolled, this gives deviations from earlier years weights that shrink by a factor 1 − γ per cycle. In the build notebook, γ fitted on 2014-2022 is 0.227, so each year the old seasonal value keeps 77.3% of its weight and the latest year contributes 22.7%: the pattern can drift, but one unusual year does not rewrite it."
                        "\n\n"
                        "STL decomposition offers the same trade-off through the width of its seasonal smoothing window: a narrow window lets the pattern change quickly, an infinitely wide one forces it to be constant. Whatever the method, check the choice in a backtest: a pattern that is allowed to change too quickly chases noise, and one that is too rigid misses real shifts."
                    ),
                },
                {
                    "title": "Calendar effects that move",
                    "body": (
                        "Some effects repeat every year but not on the same date, so a fixed monthly pattern cannot represent them:"
                        "\n\n"
                        "- Easter falls between 22 March and 25 April, so Easter trade moves between March and April from one year to the next."
                        "\n"
                        "- Lunar New Year and Ramadan follow lunar calendars; Ramadan begins about 11 days earlier each Gregorian year."
                        "\n"
                        "- The number of weekdays in a month varies: in 2026 between 20 and 23, so a business that trades on weekdays sees up to 15% more trading days in one month than in another."
                        "\n"
                        "- February has 29 days in leap years."
                        "\n\n"
                        "Treating such effects as part of a fixed seasonal shape misaligns the comparison: the seasonal index for March becomes an average of years with and without Easter, too high for one and too low for the other. Three remedies are common. Add regressors that count the holiday days or trading days in each period. Compare periods that always contain the event, such as March and April combined. Or model at a daily frequency, where the holiday can be placed on its actual dates. Statistical agencies remove such effects in their seasonal adjustment programs before publishing adjusted series."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: Easter moves a month",
                "body": (
                    "A confectioner sells 1,000 boxes a day, and 3,000 a day in the 14 days before Easter. Easter Sunday was 31 March in 2024 and 20 April in 2025."
                    "\n\n"
                    "In 2024 the 14 busy days, 17 to 30 March, all fall in March, so March sells 31 × 1,000 + 14 × 2,000 = 59,000 boxes and April 30 × 1,000 = 30,000. In 2025 the busy days are 6 to 19 April, so March sells 31,000 and April 30,000 + 28,000 = 58,000."
                    "\n\n"
                    "A year-on-year comparison by month reports March down 47.5% (31,000 against 59,000) and April up 93.3% (58,000 against 30,000). Neither number describes demand, which did not change at all: March and April together sold 89,000 boxes in both years, a change of 0%."
                    "\n\n"
                    "A fixed seasonal index estimated from these two years would put March at the average of a peak and a normal month, wrong for both years. A regressor that counts the pre-Easter days falling in each month (14 in March 2024, 0 in March 2025) explains the whole difference with one coefficient of 2,000 extra boxes per day, and it keeps working when Easter moves again."
                ),
            },
            "code": {
                "title": "Month-on-month against year-on-year, and seasonal ratios",
                "source": _CODE_SEASONALITY,
                "explanation": (
                    "From December 2024 (314.8) to January 2025 (170.0) sales fall 46.0%, which is the seasonal pattern, not a collapse. Against January 2024 (167.1), January 2025 is 1.7% higher; the true growth is 6% a year, and the gap is the 2% noise in two single months. The seasonal ratios, each month divided by its year's mean and averaged over three years, peak in December at 1.432 and bottom out in February at 0.753, matching the pattern used to simulate the data."
                ),
            },
            "practice": [
                "Raise the noise in the code from 2% to 6% and rerun it with ten different seeds: how far does the year-on-year January change wander from the true 6% growth?",
                "In Step 6 of the build notebook, fit holt_winters with γ fixed at 0 and at 0.9 (α and β still fitted) and compare their 2023 MAE with the fit that chose γ = 0.227.",
                "Pivot the build notebook's development series into a seasonal subseries table (years as rows, months as columns) and count in how many years February is the lowest month.",
                "Count the weekdays in each month of 2026 with pd.bdate_range and estimate how much of a month-to-month change in a weekday-only business is explained by the calendar alone.",
            ],
            "build_step": 6,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Decomposition",
            "definition": "Decomposition expresses a series as trend, seasonal and residual components combined additively or multiplicatively.",
            "application": "An STL decomposition of hourly server load exposes weekly seasonality and a residual spike during an incident that a moving average would blur.",
            "pitfall": "Decomposing a short or strongly nonstationary series and interpreting the residual as noise hides structural breaks that the model failed to capture.",
            "objectives": [
                "Carry out a classical additive decomposition by hand on a short quarterly series: the 2×4 moving average, detrended values, centred seasonal indices and the remainder.",
                "Explain what STL changes compared with classical decomposition (loess smoothing, an evolving seasonal pattern, robustness to outliers) and when that matters.",
                "Diagnose a decomposition through its remainder, as Step 1 of the build does, and recognise outliers and structural breaks the components failed to capture.",
            ],
            "sections": [
                {
                    "title": "Classical decomposition step by step",
                    "body": (
                        "Classical additive decomposition needs only moving averages and group means:"
                        "\n\n"
                        "1. Estimate the trend T̂_t with a centred moving average over one season: an m-term average for odd m, a 2×m average for even m."
                        "\n"
                        "2. Detrend: d_t = y_t − T̂_t, defined where the trend exists."
                        "\n"
                        "3. Average the detrended values of each season (all first quarters, all second quarters, …) and subtract the mean of these averages, so the m seasonal indices sum to zero."
                        "\n"
                        "4. Repeat the indices along the series to get Ŝ_t, and compute the remainder R̂_t = y_t − T̂_t − Ŝ_t."
                        "\n\n"
                        "The multiplicative version divides instead of subtracting and normalises the indices to average 1. The method is transparent and quick, and on a well-behaved series it works: in Step 1 of the build notebook the twelve estimated indices are within 1.04 units of the true average seasonal values, on a series whose seasonal swing spans more than 20 units."
                        "\n\n"
                        "The components also define simple measures of how strong trend and seasonality are, by comparing the variance of the remainder with the variance of the remainder plus that component: a component whose removal barely reduces the variance was not worth describing."
                    ),
                },
                {
                    "title": "Where the classical method breaks",
                    "body": (
                        "Three weaknesses follow directly from the construction."
                        "\n\n"
                        "- The ends are missing. A centred 2×12 average leaves the first and last six months without a trend, and hence without a remainder, exactly where an analyst most wants to know what is happening now."
                        "\n"
                        "- The seasonal pattern is forced to be constant. Every year receives the same twelve indices, so a pattern that drifts leaves systematic structure in the remainder: positive residuals for a month in later years and negative ones in earlier years."
                        "\n"
                        "- Nothing is robust. A single outlier enters the moving average of every window that contains it, raising the trend by about 1/m of its size across the m or so periods around it, and it enters the mean of its season, shifting that season's index in every year."
                        "\n\n"
                        "The code shows the last effect. An incident adds 80 to one day of a daily series with a weekly pattern. The 7-day trend rises by about 11 (80/7) on all seven days around it, the seasonal index of that weekday position jumps from a true 8.3 to 18.0, and the incident itself keeps only 62.3 of its 80 in the remainder while the six other days in that position get remainders of −7 to −14. One bad day distorts the whole decomposition."
                    ),
                },
                {
                    "title": "STL and other methods",
                    "body": (
                        "STL (Seasonal and Trend decomposition using Loess, published by Cleveland and co-authors in 1990) replaces the moving averages with loess, locally weighted regression, applied in an inner loop that alternates between smoothing each seasonal subseries and smoothing the deseasonalised series for the trend. Three properties make it the usual default:"
                        "\n\n"
                        "- The seasonal window controls how quickly the seasonal pattern may change, from fixed to fast-moving."
                        "\n"
                        "- An outer loop computes robustness weights that down-weight large remainders, so an incident stays in the remainder instead of leaking into trend and season, which is the behaviour the lesson's application relies on."
                        "\n"
                        "- It estimates the components at the ends of the series, though the end estimates are revised when more data arrive."
                        "\n\n"
                        "STL is additive; for multiplicative seasonality apply it to the logarithm. It handles one seasonal period at a time; series with several periods need repeated or multi-seasonal variants. National statistical offices use the X-13ARIMA-SEATS family, which also adjusts for trading days and moving holidays. The choice of method matters less than checking its output: decomposition is a description, and its remainder is where you look for what the description missed."
                    ),
                },
                {
                    "title": "Reading the remainder",
                    "body": (
                        "A good decomposition leaves a remainder that looks like noise: centred on zero, without runs of one sign, without a seasonal pattern and with only weak autocorrelation. Each departure points to something specific:"
                        "\n\n"
                        "- isolated large values: incidents, data errors or one-off events, which should be investigated and, for modelling, often treated separately;"
                        "\n"
                        "- a run of positive values followed by negative ones: a level shift or structural break that the smooth trend could not follow;"
                        "\n"
                        "- a remainder that is positive for the same month in late years and negative in early ones: a seasonal pattern that changed, which a fixed-pattern method cannot represent."
                        "\n\n"
                        "The remainder is not the noise of the data-generating process. In the build notebook the simulated noise has a standard deviation of 3.27 and a lag-1 autocorrelation of 0.4, while the remainder has 2.58 and 0.19, because the moving average absorbs part of the slowly moving noise into the trend. A quiet remainder therefore says the components fit, not that they are right. On short series, with two or three cycles, every seasonal index rests on two or three values, and the remainder is too short to reveal much at all."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: decomposing three years of quarterly sales by hand",
                "body": (
                    "Quarterly sales for three years are 20, 31, 24, 45 | 25, 32, 30, 49 | 27, 38, 35, 52, with m = 4."
                    "\n\n"
                    "Trend. The 2×4 average for the third quarter of year 1 uses five values with weights ½, 1, 1, 1, ½: (0.5 × 20 + 31 + 24 + 45 + 0.5 × 25) / 4 = 122.5 / 4 = 30.625. Sliding along gives 31.375, 32.25, 33.5, 34.25, 35.25, 36.625 and 37.625; the first two and last two quarters have no trend value."
                    "\n\n"
                    "Detrended values. Third quarters: 24 − 30.625 = −6.625 and 30 − 34.25 = −4.25; fourth quarters 13.625 and 13.75; first quarters −7.25 and −9.625; second quarters −1.5 and 0.375."
                    "\n\n"
                    "Indices. The quarter means are −8.4375, −0.5625, −5.4375 and 13.6875. They average −0.1875, so adding 0.1875 to each gives the centred indices −8.25, −0.375, −5.25 and 13.875, which sum to zero."
                    "\n\n"
                    "Remainder. For the third quarter of year 1: 24 − 30.625 − (−5.25) = −1.375. All eight remainders lie between −1.375 and 1.0, small next to a fourth-quarter effect of almost 14: the decomposition describes these data well. With two values per index, though, a single unusual quarter would move its index by half of its deviation."
                ),
            },
            "code": {
                "title": "An incident inside a classical decomposition",
                "source": _CODE_DECOMPOSITION,
                "explanation": (
                    "The seasonal indices are close to the true weekly pattern except at position 2, the weekday of the incident: 18.0 against a true 8.3. The incident keeps only 62.3 of its 80 in the remainder, and the other six days at position 2 receive remainders between −7.1 and −14.1 because their index is too high. The 7-day trend is raised by 10.5 to 12.8 on days 27-33, roughly 80/7, while the days just outside the window are within 1.3 of the true line."
                ),
            },
            "practice": [
                "Remove the incident from the code (comment out the line that adds 80) and compare the position-2 index with 18.0 and the true 8.3.",
                "Replace the 7-day centred mean in the code with a 7-day centred rolling median and check whether the trend still rises around day 30.",
                "In Step 1 of the build notebook, run decompose on the first 48 months of the development series only and compare its seasonal indices with the full-period estimates and the true values.",
                "Finish the worked example: compute the 2×4 trend for the first quarter of year 2 and check that its remainder is 25 − 32.25 − (−8.25) = 1.0.",
            ],
            "build_step": 1,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Stationarity",
            "definition": "A stationary series has statistical properties such as mean, variance and autocorrelation that do not depend on the time origin.",
            "application": "Differencing a series whose level drifts stabilises its mean before an ARIMA model is fitted, while a variance-stabilising transform handles changing spread.",
            "pitfall": "A unit-root test that fails to reject is not proof of a unit root, and differencing an already stationary series introduces unnecessary dependence.",
            "objectives": [
                "State weak stationarity precisely and recognise its common violations: a trend in the mean, a unit root, changing variance and seasonality.",
                "Choose between first differencing, seasonal differencing, detrending and a log transform, and undo the transformation to obtain forecasts of the original series.",
                "Run and read an augmented Dickey–Fuller test with simulated critical values, stating its null hypothesis correctly and why a non-rejection is inconclusive.",
            ],
            "sections": [
                {
                    "title": "What stationarity requires",
                    "body": (
                        "A series is weakly stationary when three things do not depend on the time t:"
                        "\n\n"
                        "    E[y_t] = μ,    Var(y_t) = σ²,    Cov(y_t, y_{t+k}) = γ_k for every lag k"
                        "\n\n"
                        "The mean is constant, the spread is constant, and the dependence between two observations depends only on how far apart they are, not on when they occur. Strict stationarity asks the same of the whole joint distribution; for forecasting, weak stationarity is what matters."
                        "\n\n"
                        "The usual violations are a trend in the mean, a seasonal pattern (the mean depends on the month), a variance that grows with the level, and a unit root. A random walk, y_t = y_{t−1} + ε_t, has a constant mean but a variance of t·σ² that grows without bound: in the code, the variance across 5,000 simulated paths is 10.1 after 10 steps, 51.6 after 50 and 97.9 after 100."
                        "\n\n"
                        "Stationarity matters because the sample statistics of a series only estimate something stable if there is something stable to estimate. The sample mean of a random walk depends on where the sample starts; its ACF decays slowly whatever the truth; and regressing one random walk on another independent one regularly produces large t-statistics for a relationship that does not exist, the classic spurious regression."
                    ),
                },
                {
                    "title": "Transformations that restore it",
                    "body": (
                        "Each violation has a matching transformation, and each must be undone to turn a model's forecasts back into forecasts of the original series."
                        "\n\n"
                        "- A unit root: take first differences, ∇y_t = y_t − y_{t−1}. The differences of a random walk are its shocks; in the code their variance is 1.03 at step 10 and 1.00 at step 99. To undo, add the forecast differences to the last observed level."
                        "\n"
                        "- A stable seasonal pattern, or a seasonal unit root: take seasonal differences, ∇_m y_t = y_t − y_{t−m}. To undo, add each forecast difference to the value one season earlier, which beyond the first season is itself a forecast."
                        "\n"
                        "- A deterministic trend: subtract a fitted function of time, and add it back to the forecasts."
                        "\n"
                        "- Spread that grows with the level: take logarithms or another Box–Cox power transform. In the code the monthly changes of an exponentially growing series have a standard deviation of 6.06 in the first 40 months and 24.01 in the last 40; on the log scale the two are 0.058 and 0.051."
                        "\n\n"
                        "Differencing should stop as soon as it is no longer needed. Differencing white noise gives a series with twice the variance (2.00 in the code) and a lag-1 autocorrelation of −0.5 (−0.494), a dependence that a model must then spend parameters undoing. A strongly negative lag-1 autocorrelation in a differenced series is the usual sign of over-differencing."
                    ),
                },
                {
                    "title": "Unit-root tests and how to read them",
                    "body": (
                        "The augmented Dickey–Fuller (ADF) test regresses the difference on the previous level, a constant, and p lagged differences that absorb short-term dependence:"
                        "\n\n"
                        "    ∇y_t = c + γ y_{t−1} + δ_1 ∇y_{t−1} + … + δ_p ∇y_{t−p} + e_t"
                        "\n\n"
                        "Under the null hypothesis the series has a unit root, γ = 0. The statistic τ = γ̂ / se(γ̂) is computed like a t-ratio but does not follow a t distribution: in the build notebook its simulated 5% critical value for n = 120 is −2.89, against −1.64 for a one-sided normal test. A τ below the critical value rejects the unit root."
                        "\n\n"
                        "Read the outcomes asymmetrically. Rejection is evidence against a unit root, for the version of the series and the deterministic terms you tested. Non-rejection is weak evidence of anything: against a stationary AR(1) with coefficient 0.95 and n = 120, the test rejects in only 15.2% of simulated samples. The KPSS test reverses the hypotheses, taking stationarity as the null, so using both shows whether the data can discriminate at all."
                        "\n\n"
                        "The regression also matters. In the build notebook, raw monthly demand rejects a unit root (τ = −3.26) because its large seasonal swings look like mean reversion to a regression with only a constant, while the seasonally adjusted series does not (−2.14). Use the test alongside plots, the ACF and, in the end, backtested forecast accuracy."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how fast uncertainty grows under a unit root",
                "body": (
                    "A commodity price behaves like a random walk with monthly shocks of standard deviation 2. Today it is 50."
                    "\n\n"
                    "The h-month-ahead value is today's price plus the sum of h independent shocks, so its standard deviation is 2√h. After 12 months that is 2√12 = 6.93, and an approximate 95% band is 50 ± 1.96 × 6.93 = 50 ± 13.6. After 48 months the standard deviation doubles to 2√48 = 13.86 and the band is 50 ± 27.2. A stationary series would instead have a band that stops widening at a fixed limit."
                    "\n\n"
                    "The monthly changes, by contrast, are stationary: their standard deviation is 2 in every month. That is why models are fitted to the differences and the forecasts are added back up."
                    "\n\n"
                    "Over-differencing has a cost that can be computed exactly. If a series is already white noise with variance 1 and is differenced anyway, the difference e_t − e_{t−1} has variance 1 + 1 = 2, and neighbouring differences share one shock with opposite signs, so their covariance is −1 and their correlation −1/2 = −0.5. The forecaster now faces twice the variance and an artificial dependence. In the build notebook a simulated white-noise series of 120 values shows a sample lag-1 autocorrelation of −0.446 after differencing, close to −0.5."
                ),
            },
            "code": {
                "title": "Random walks, differences and the log transform",
                "source": _CODE_STATIONARITY,
                "explanation": (
                    "Across 5,000 random walks the variance grows with time, 10.1, 51.6 and 97.9 after 10, 50 and 100 steps, close to t; their first differences have variance 1.03 and 1.00 at any step. Differencing white noise doubles the variance, from 1.00 to 2.00, and creates a lag-1 correlation of −0.494. For a series that grows exponentially, the standard deviation of the raw monthly changes rises from 6.06 to 24.01, while that of the log changes stays stable at 0.058 and 0.051."
                ),
            },
            "practice": [
                "In Step 3 of the build notebook, rerun the power simulation with coefficients 0.8 and 0.99 instead of 0.95 and tabulate how often the test rejects.",
                "Apply dickey_fuller from Step 3 to the price series with lags = 0, 2 and 6 and check whether the conclusion depends on the number of lagged differences.",
                "Regress a simulated random walk on time, then compute the ACF of the residuals with acf from Step 2: does detrending make it stationary?",
            ],
            "build_step": 3,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Autocorrelation",
            "definition": "Autocorrelation measures the correlation between a series and its own lagged values, and the ACF and PACF summarise it across lags.",
            "application": "The ACF of raw web traffic decaying slowly points to trend or persistence, while the PACF helps identify how many autoregressive terms are plausible.",
            "pitfall": "Reading ACF bars as independent hypothesis tests at every lag ignores multiple comparisons and the correlation between the estimates.",
            "objectives": [
                "Compute the sample ACF with the standard estimator and explain why pandas' autocorr gives different values on a trending series.",
                "Compute the PACF with the Durbin–Levinson recursion and use the shapes of the ACF and PACF to suggest autoregressive or moving-average orders.",
                "Interpret the ±1.96/√n bands correctly, allowing for the number of lags inspected and the correlation between neighbouring estimates.",
            ],
            "sections": [
                {
                    "title": "The sample ACF",
                    "body": (
                        "The autocovariance at lag k compares the series with a copy of itself shifted by k steps. The standard estimator uses the mean ȳ of all n observations and divides by n:"
                        "\n\n"
                        "    c_k = (1/n) Σ_{t=1}^{n−k} (y_t − ȳ)(y_{t+k} − ȳ),    r_k = c_k / c_0"
                        "\n\n"
                        "Dividing by n rather than by the n − k pairs shrinks long-lag values towards zero, but it guarantees that the estimated autocorrelations form a valid autocorrelation function, which the PACF recursion and the Yule–Walker equations need. pandas' Series.autocorr(k) is a different statistic: the Pearson correlation of y[k:] with y[:-k], each with its own mean and standard deviation. On the trending demand series of the build notebook the two agree roughly at lag 1 (0.764 and 0.799) but not at lag 24 (0.424 and 0.858), because each overlapping piece's own mean follows the trend."
                        "\n\n"
                        "The shape of the ACF is a diagnostic:"
                        "\n\n"
                        "- slow, almost linear decay: a trend or a unit root;"
                        "\n"
                        "- peaks at multiples of m: seasonality;"
                        "\n"
                        "- geometric decay: autoregressive dependence;"
                        "\n"
                        "- a cut-off after lag q: moving-average dependence of order q."
                    ),
                },
                {
                    "title": "Partial autocorrelation",
                    "body": (
                        "The partial autocorrelation at lag k, φ_kk, is the correlation between y_t and y_{t−k} after removing the part of both explained by the k − 1 observations in between. Equivalently, it is the last coefficient of the best linear predictor of y_t from y_{t−1}, …, y_{t−k}, whose coefficients solve the Yule–Walker equations built from r_1, …, r_k."
                        "\n\n"
                        "The Durbin–Levinson recursion computes all of them without solving a new system for each k:"
                        "\n\n"
                        "    φ_kk = (r_k − Σ_{j<k} φ_{k−1,j} r_{k−j}) / (1 − Σ_{j<k} φ_{k−1,j} r_j)"
                        "\n"
                        "    φ_kj = φ_{k−1,j} − φ_kk φ_{k−1,k−j}  for j < k"
                        "\n\n"
                        "In the build notebook the recursion matches SciPy's Toeplitz solver to 2.5 × 10⁻¹⁶."
                        "\n\n"
                        "The patterns of the two functions suggest orders:"
                        "\n\n"
                        "- AR(p): the ACF decays and the PACF cuts off after lag p. For the AR(2) with coefficients 0.6 and 0.25 in the build notebook the PACF is 0.815 and 0.270 and then inside the bands."
                        "\n"
                        "- MA(q): the ACF cuts off after lag q and the PACF decays."
                        "\n"
                        "- ARMA: both decay, and the patterns only narrow the choice, which information criteria and backtests then settle."
                    ),
                },
                {
                    "title": "Reading the bands",
                    "body": (
                        "If the series is white noise, each r_k is approximately normal with mean 0 and variance 1/n, so about 95% of the bars should lie within ±1.96/√n. The bands answer a question about one lag at a time, and three cautions follow."
                        "\n\n"
                        "- Many lags mean many chances. With 40 lags, about 2 bars are expected outside the band by chance alone. In the code, 3.9% of the bars of white-noise series fall outside, and 77.2% of the series have at least one bar outside among 40 lags."
                        "\n"
                        "- The estimates are correlated. For a persistent series neighbouring r_k move together, so a run of bars above the band can be one fluctuation rather than several findings. The code's AR(1) series has sample autocorrelations 0.281, 0.118 and −0.004 at lags 3 to 5 against theoretical values of 0.343, 0.240 and 0.168."
                        "\n"
                        "- The band assumes white noise. Beyond the true order of an MA(q) process, the sampling variance of r_k is larger than 1/n (Bartlett's formula), so the white-noise band is too narrow there."
                        "\n\n"
                        "A portmanteau test such as Ljung–Box combines the first h autocorrelations into one statistic, Q = n(n + 2) Σ r_k² / (n − k). It is compared with a chi-square distribution with h degrees of freedom for a raw series, or h − p for the residuals of a fitted AR(p). It gives one answer to the question \"is there any autocorrelation up to lag h?\" instead of h separate ones, which is the right tool for checking that model residuals are white."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: an ACF by hand",
                "body": (
                    "Take eight values with a period of 4: 2, 4, 6, 4, 2, 4, 6, 4. The mean is 4, so the deviations are −2, 0, 2, 0, −2, 0, 2, 0 and c_0 ∝ 4 + 0 + 4 + 0 + 4 + 0 + 4 + 0 = 16."
                    "\n\n"
                    "- Lag 1 pairs each deviation with the next one; every product contains a zero, so r_1 = 0 / 16 = 0."
                    "\n"
                    "- Lag 2 pairs −2 with 2 and 2 with −2: three products of −4 and three of 0, so r_2 = −12 / 16 = −0.75."
                    "\n"
                    "- Lag 4 pairs each value with the one a full period later: four pairs, two with product 4, so r_4 = 8 / 16 = 0.5."
                    "\n\n"
                    "The series repeats perfectly, yet r_4 is only 0.5: at lag 4 there are only four pairs, and dividing by all eight observations halves the value. Long-lag autocorrelations of short series are shrunk towards zero."
                    "\n\n"
                    "The PACF follows from Durbin–Levinson: φ_11 = r_1 = 0 and φ_22 = (r_2 − r_1²) / (1 − r_1²) = −0.75. With n = 8 the white-noise band is ±1.96/√8 = ±0.693, so only the lag-2 value of −0.75 lies outside it, and even a perfectly periodic series fails to show its period at lag 4. With eight observations the ACF can confirm little; the bands are as wide as most autocorrelations can be."
                ),
            },
            "code": {
                "title": "Bars outside the band, and an AR(1) signature",
                "source": _CODE_AUTOCORRELATION,
                "explanation": (
                    "For 1,000 white-noise series of length 200, 3.9% of the 40 bars per series fall outside ±1.96/√200, close to the nominal 5%, yet 77.2% of the series show at least one bar outside: inspecting 40 lags almost guarantees a false alarm. For an AR(1) with coefficient 0.7 the sample ACF decays (0.657, 0.433, 0.281, 0.118, −0.004) a little faster than the theory 0.7^k, while the PACF is 0.657 at lag 1 and inside the ±0.139 band afterwards (largest −0.111)."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, compute the ACF of the 12-month differences up to lag 36 and describe what happens at lags 24 and 36 after the negative value at lag 12.",
                "Write the Ljung–Box statistic for the first 10 lags, apply it to the notebook's AR(2) series and to the residuals of fit_ar(ar2, 2) from Step 7, and get p-values with scipy.stats.chi2.sf using 10 and 10 − 2 = 8 degrees of freedom.",
                "Change the code to inspect only the first 10 lags and compute how often at least one bar falls outside the band; compare with 1 − 0.95^10.",
            ],
            "build_step": 2,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "Naive baselines",
            "definition": "A naive forecast repeats the last observed value or the value from the same season last cycle, providing the minimum performance any useful model must beat.",
            "application": "A seasonal naive forecast for weekly demand is a strong benchmark that a complex model must improve on before deployment.",
            "pitfall": "Reporting an error metric only for a complex model's training fit hides that the model is worse than simply repeating last week.",
            "objectives": [
                "Implement the mean, naive, seasonal naive and drift forecasts and state the process for which each is the natural forecast.",
                "Evaluate a seasonal naive baseline on exactly the same origins, horizons and error measure as any candidate model, and express the comparison as a skill score.",
                "Recognise, as the code shows, when a low training error hides a model that forecasts worse than repeating last season.",
            ],
            "sections": [
                {
                    "title": "Four benchmark methods",
                    "body": (
                        "Four forecasts need no estimation beyond an average, and each is the natural forecast for a simple process:"
                        "\n\n"
                        "- The mean forecast, ŷ_{n+h} = (y_1 + … + y_n)/n, is optimal for independent noise around a constant."
                        "\n"
                        "- The naive forecast, ŷ_{n+h} = y_n, is optimal for a random walk, whose best guess for any future value is the last one."
                        "\n"
                        "- The seasonal naive forecast repeats the last observed season and is optimal for a seasonal random walk, y_t = y_{t−m} + ε_t. For h > m it uses last year's values again:"
                        "\n\n"
                        "    ŷ_{n+h} = y_{n+h−m(k+1)},  k = ⌊(h − 1)/m⌋"
                        "\n\n"
                        "- The drift forecast, ŷ_{n+h} = y_n + h(y_n − y_1)/(n − 1), extends the average change between the first and the last observation, the natural forecast for a random walk with drift."
                        "\n\n"
                        "They have no parameters to tune, so they cannot overfit, and they are immune to the leakage that tuning on the wrong data causes. Their weaknesses are just as clear: the naive forecast ignores seasonality, the seasonal naive forecast ignores growth within the year, and the drift depends entirely on two observations."
                    ),
                },
                {
                    "title": "Why baselines are hard to beat",
                    "body": (
                        "Many series that matter in practice are close to one of these processes. Asset prices behave much like random walks. Retail demand is often dominated by a stable seasonal pattern plus noise. When that is true, a more complex model can at best match the baseline, and usually does worse, because every estimated parameter adds estimation error."
                        "\n\n"
                        "The build notebook shows both sides. On the simulated price series, a random walk, the naive forecast and SES (which chose α = 1, so it is the naive forecast) have the lowest test MASE, 3.203; drift, Holt, seasonal naive, the seasonal AR and Holt–Winters are all worse, and over ten fresh random walks the lowest test MASE always goes to a method without fitted parameters (drift in 4, seasonal naive in 3, naive in 3; SES, which often fits α = 1, can tie the naive forecast). On the seasonal demand series, every method without a seasonal component is worse than seasonal naive: in validation SES has a MASE of 1.364 and Holt 1.629 against seasonal naive's 0.842."
                        "\n\n"
                        "Large forecasting competitions, the M competitions organised by Makridakis and colleagues, have repeatedly found simple methods hard to beat and combinations of methods often better than any single sophisticated one. The lesson is not that complex models are useless, but that their advantage must be shown, not assumed."
                    ),
                },
                {
                    "title": "Using baselines properly",
                    "body": (
                        "A baseline only protects you if it is evaluated exactly like the candidate: on the same forecast origins, at the same horizons, with the same error measure, and on data neither has seen. Report its error next to the model's, every time."
                        "\n\n"
                        "Two summaries make the comparison explicit. A skill score expresses the improvement as a fraction of the baseline's error:"
                        "\n\n"
                        "    skill = 1 − error_model / error_baseline"
                        "\n\n"
                        "Positive skill means the model beats the baseline, zero means no gain and negative means it is worse. MASE goes one step further and divides by the in-sample error of the seasonal naive one-step forecast, which makes errors comparable across series of different scales; but since that scale is computed on training data, a MASE below 1 does not by itself mean the model beat seasonal naive on the test period. Compute seasonal naive's own MASE on the same origins."
                        "\n\n"
                        "Use many origins. On the single 2023 holdout of the build notebook, seasonal naive (MAE 3.20) beats Holt–Winters (3.74); over 49 validation origins the order reverses. Finally, keep the baseline in production as a fallback and a monitor: when a deployed model's recent errors exceed the baseline's, something has changed."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one origin against forty-nine",
                "body": (
                    "The build notebook forecasts 2023 from data up to December 2022. On that single origin, the twelve-month MAE is 8.48 for the naive forecast, 3.20 for seasonal naive, 3.68 for the seasonal autoregression and 3.74 for Holt–Winters. Judged on this one year, the simplest seasonal method wins, and a team that stopped here would discard both models."
                    "\n\n"
                    "The rolling-origin backtest repeats the exercise from 49 origins, December 2018 to December 2022, each with twelve horizons: 588 forecasts per method, each made with parameters refitted on data up to its origin. Now Holt–Winters has a MAE of 3.57 and seasonal naive 4.75, a skill score of 1 − 3.57 / 4.75 ≈ 0.25: Holt–Winters' errors are about 25% smaller. In MASE the values are 0.633 and 0.842."
                    "\n\n"
                    "On the two held-out test years, judged once after the choice was made, Holt–Winters has a MAE of 2.52 and seasonal naive 3.60, a skill of 0.30."
                    "\n\n"
                    "Both findings are real. The single origin was not wrong about 2023; it was too small a sample to rank two methods whose errors differ by about one unit. The baseline earned its place twice: it set the bar, and it showed that one year of evidence could not clear it."
                ),
            },
            "code": {
                "title": "A flexible model that fits the past and fails the future",
                "source": _CODE_BASELINES,
                "explanation": (
                    "A degree-6 polynomial in time plus month dummies fits the three training years with a MAE of 2.10, far below the seasonal naive forecast's in-sample MAE of 5.63. On the test year its MAE is 39.70, against 6.08 for seasonal naive: the polynomial's tail bends away, with errors of −74.1, −90.4 and −120.5 in the last three months. Training error rewarded flexibility; forecasting punished it."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, compute the MASE of the naive and seasonal naive forecasts separately for each of the 49 validation origins and count at how many origins seasonal naive is better.",
                "Add the mean forecast to FORECASTERS in Step 8 of the build notebook and place it in the validation table.",
                "In the code, reduce the polynomial to degree 1 (a line plus month dummies) and compare its test MAE with the seasonal naive forecast's 6.08.",
            ],
            "build_step": 4,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Exponential smoothing",
            "definition": "Exponential smoothing forecasts by weighting recent observations more heavily than older ones, with level, trend and seasonal components updated recursively.",
            "application": "Holt-Winters additive smoothing captures level, trend and weekly seasonality in call volume and provides an interpretable baseline for operations planning.",
            "pitfall": "Optimising smoothing parameters on the same observations used to report error gives an optimistic estimate and can overfit short series.",
            "objectives": [
                "Derive the exponentially decaying weights of simple exponential smoothing and relate α to how quickly the level adapts.",
                "Write the recursions of Holt's linear method and additive Holt–Winters, and carry out one update step by hand.",
                "Estimate smoothing parameters by minimising one-step errors on training data only, and explain why the in-sample error is optimistic for short series.",
            ],
            "sections": [
                {
                    "title": "Simple exponential smoothing",
                    "body": (
                        "Simple exponential smoothing (SES) keeps one state, the level ℓ_t, and moves it part of the way towards each new observation:"
                        "\n\n"
                        "    ŷ_{t+1|t} = ℓ_t,    ℓ_t = α y_t + (1 − α) ℓ_{t−1},    0 ≤ α ≤ 1"
                        "\n\n"
                        "Substituting the recursion into itself gives ℓ_t = α y_t + α(1 − α) y_{t−1} + α(1 − α)² y_{t−2} + …, a weighted average whose weights decay geometrically: for α = 0.4 they are 0.4, 0.24, 0.144, 0.086 and 0.052 for the latest five observations. The average age of the information in the level is (1 − α)/α periods, 1.5 months for α = 0.4 and 9 months for α = 0.1."
                        "\n\n"
                        "Two limits anchor the intuition. With α = 1 the level is the last observation, and SES is the naive forecast. With α close to 0 the level barely moves and SES approaches a long-run average. All future forecasts equal the last level, a flat line, so SES suits series without trend or seasonality whose level wanders."
                        "\n\n"
                        "SES is the optimal forecast for the local-level model, a random walk observed with noise, and α then depends on how large the level's changes are relative to the noise. In pandas, the levels with ℓ_0 = y_0 are exactly Series.ewm(alpha=α, adjust=False).mean(), which the build notebook confirms to 3 × 10⁻¹⁴."
                    ),
                },
                {
                    "title": "Adding a trend and a season",
                    "body": (
                        "Holt's linear method adds a slope b_t with its own smoothing parameter β:"
                        "\n\n"
                        "    ℓ_t = α y_t + (1 − α)(ℓ_{t−1} + b_{t−1})"
                        "\n"
                        "    b_t = β (ℓ_t − ℓ_{t−1}) + (1 − β) b_{t−1}"
                        "\n\n"
                        "Its forecasts lie on a straight line, ŷ_{t+h|t} = ℓ_t + h·b_t."
                        "\n\n"
                        "Additive Holt–Winters adds a seasonal state for each of the m positions in the season. The level is updated with the deseasonalised observation, and the seasonal value with what the level and slope do not explain (the slope equation is unchanged):"
                        "\n\n"
                        "    ℓ_t = α (y_t − s_{t−m}) + (1 − α)(ℓ_{t−1} + b_{t−1})"
                        "\n"
                        "    s_t = γ (y_t − ℓ_{t−1} − b_{t−1}) + (1 − γ) s_{t−m}"
                        "\n\n"
                        "The forecast adds the latest seasonal value for the target's position: ŷ_{t+h|t} = ℓ_t + h·b_t + s_{t+h−m(k+1)} with k = ⌊(h − 1)/m⌋, so beyond one season the same seasonal values are reused."
                        "\n\n"
                        "The multiplicative version divides by the seasonal factor instead of subtracting it, for patterns whose swing grows with the level. A damped trend multiplies the slope by φ < 1 at each step ahead, so long-horizon forecasts level off instead of rising forever."
                        "\n\n"
                        "The parameters have readable meanings. Fitted on 2014-2022 in the build notebook, α = 0.390, β = 0.036 and γ = 0.227: the level adapts quickly, the slope slowly, and the seasonal pattern drifts at a moderate pace."
                    ),
                },
                {
                    "title": "Estimation, initial states and optimism",
                    "body": (
                        "Parameters are usually chosen by minimising the sum of squared one-step errors over the training data. The build notebook does this with SciPy's bounded L-BFGS-B optimiser, keeping every parameter in [0, 1]. The recursions also need starting values: ℓ and b from the first two seasons, and the seasonal states from the first season's deviations from that line. Software built on the ETS state-space framework estimates the initial states together with the parameters by maximum likelihood, which also yields prediction intervals."
                        "\n\n"
                        "Whatever the method, the minimised in-sample error is an optimistic estimate of the forecast error. The optimiser picked the parameters that suit this sample's noise, and on new data that advantage disappears. The effect is largest on short series. In the code, SES fitted separately to each of 500 series of 30 points has an average in-sample MSE of 1.608 at its best α, but 1.934 on the next 30 points; a single fixed α = 0.4 for every series does better out of sample, 1.648. That fixed value is not arbitrary: for this simulator, where the level's changes have a quarter of the noise variance, the theoretically best α is about 0.39. Tuning is not the problem; tuning on 29 points is. The chosen α ranges from 0.12 to 0.60 between the 10th and 90th percentiles although every series came from the same process."
                        "\n\n"
                        "Report the error of a smoothing model from a backtest that refits the parameters inside each training window, never the error of the fit that chose them."
                    ),
                },
                {
                    "title": "Where smoothing goes wrong",
                    "body": (
                        "Exponential smoothing fails in recognisable ways:"
                        "\n\n"
                        "- A component is missing. Without a seasonal state, SES and Holt fitted to the build notebook's seasonal demand choose α = 0.978 and α = 1.000, which make them nearly copies of the naive forecast; their 2023 MAEs are 8.49 and 11.31 against 3.20 for seasonal naive."
                        "\n"
                        "- The trend overreacts. Holt's method extrapolates whatever slope it last estimated; after a seasonal rise that slope is too steep, a plausible reason why Holt is the worst method in the build notebook's validation backtest (MASE 1.629)."
                        "\n"
                        "- Outliers enter the states. A single spike moves the level by α times its size and the seasonal state of its month by γ times its size, and both effects decay only gradually."
                        "\n"
                        "- Breaks are absorbed slowly. After a permanent level shift, the level closes a fraction α of the remaining gap each period, so with α = 0.2 about 11 periods pass before 90% of the shift is absorbed (0.8¹¹ ≈ 0.086)."
                        "\n\n"
                        "Each failure is visible in one-step residuals: runs of one sign after a break, a seasonal pattern in the residuals when the season is missing, and large isolated values at outliers. Checking residuals and backtests catches all four."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one Holt–Winters update by hand",
                "body": (
                    "A quarterly series (m = 4) is smoothed with α = 0.3, β = 0.1 and γ = 0.2. Before the next observation the state is: level ℓ = 100, slope b = 2, and the seasonal value for this quarter, set four quarters ago, s = −5."
                    "\n\n"
                    "Forecast. ŷ = ℓ + b + s = 100 + 2 − 5 = 97."
                    "\n\n"
                    "The quarter comes in at y = 99, an error of 2. The updates use the old level and slope where the equations say so:"
                    "\n\n"
                    "- level: 0.3 × (99 − (−5)) + 0.7 × (100 + 2) = 31.2 + 71.4 = 102.6;"
                    "\n"
                    "- slope: 0.1 × (102.6 − 100) + 0.9 × 2 = 0.26 + 1.8 = 2.06;"
                    "\n"
                    "- seasonal: 0.2 × (99 − 100 − 2) + 0.8 × (−5) = −0.6 − 4.0 = −4.6."
                    "\n\n"
                    "The quarter was 2 units better than expected, and the method split that surprise: the level rose 0.6 more than the slope alone would have carried it (102.6 against 102), the slope steepened slightly, and this quarter's seasonal dip became 0.4 shallower."
                    "\n\n"
                    "The forecast for the same quarter next year, four steps ahead, is 102.6 + 4 × 2.06 − 4.6 = 106.24. For comparison, SES with α = 0.5 on 10, 12, 11, 15 has levels 10, 11, 11 and 13 and forecasts 13 for every future period: one state, a flat forecast."
                ),
            },
            "code": {
                "title": "Tuning α on a short series is optimistic",
                "source": _CODE_SMOOTHING,
                "explanation": (
                    "Each of 500 local-level series of 60 points has its α chosen on the first 30. At its best α the in-sample one-step MSE averages 1.608, but the same α gives 1.934 on the next 30 points, while one fixed α = 0.4 for all series, close to the theoretical best of about 0.39 for this process, gives 1.648. The chosen α varies widely, median 0.38 and 10th-90th percentile 0.12-0.60, for series that all came from the same process. The last line prints SES weights for α = 0.4: 0.4, 0.24, 0.144, 0.086, 0.052."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, compute the in-sample one-step RMSE of SES on train_ at its fitted α and compare it with the RMSE of its 2023 forecast.",
                "Implement a damped Holt method with a parameter φ, fit (α, β, φ) with fit_smoothing from Step 5, and compare its validation MASE with Holt's 1.629 in Step 8.",
                "Lengthen the training part of each series in the code from 30 to 120 points and measure how the gap between in-sample and out-of-sample MSE changes.",
                "Refit holt_winters in Step 6 with γ restricted to at most 1 − α (write γ = (1 − α)·g with g in [0, 1]) and compare the fitted parameters with 0.390, 0.036 and 0.227.",
            ],
            "build_step": 5,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "ARIMA intuition",
            "definition": "ARIMA models a series as an autoregressive and moving-average process after differencing it enough times to remove unit roots.",
            "application": "A seasonal ARIMA with a weekly differencing term can represent recurring demand while retaining short-term dependence for short-horizon forecasts.",
            "pitfall": "Selecting orders by repeatedly differencing until a test passes, then reporting the final p-values without accounting for that search, overstates certainty.",
            "objectives": [
                "Read an ARIMA(p, d, q) and a seasonal ARIMA(p, d, q)(P, D, Q)_m specification and say what each part does to the series.",
                "Fit an autoregression to a differenced series by least squares, forecast it recursively and integrate the forecasts back to levels, as Step 7 of the build does.",
                "Explain why choosing the differencing and the orders by repeated testing and then reporting the final p-values overstates certainty, and what to report instead.",
            ],
            "sections": [
                {
                    "title": "AR, MA and I",
                    "body": (
                        "ARIMA combines three ideas. An autoregression of order p predicts a stationary series x_t from its own past values, and a moving average of order q expresses it through past forecast errors:"
                        "\n\n"
                        "    AR(p):  x_t = c + φ_1 x_{t−1} + … + φ_p x_{t−p} + ε_t"
                        "\n"
                        "    MA(q):  x_t = μ + ε_t + θ_1 ε_{t−1} + … + θ_q ε_{t−q}"
                        "\n\n"
                        "Integration of order d means that x_t is the d-th difference of the observed series y_t: x_t = ∇y_t for d = 1, the difference of the differences for d = 2."
                        "\n\n"
                        "With the backshift operator B, defined by B y_t = y_{t−1}, the whole model is written compactly:"
                        "\n\n"
                        "    (1 − φ_1 B − … − φ_p B^p)(1 − B)^d y_t = c + (1 + θ_1 B + … + θ_q B^q) ε_t"
                        "\n\n"
                        "An AR(1) is stationary when |φ_1| < 1, and its mean is then c/(1 − φ_1); an AR(p) is stationary when all roots of its AR polynomial lie outside the unit circle. A random walk is ARIMA(0, 1, 0); the naive forecast is its optimal forecast. Simple exponential smoothing is the optimal forecast of an ARIMA(0, 1, 1) with θ_1 = α − 1, so the families overlap: ARIMA and exponential smoothing are two parameterisations of related ideas rather than rival theories."
                    ),
                },
                {
                    "title": "Seasonal ARIMA",
                    "body": (
                        "Seasonal ARIMA adds the same three ideas at the seasonal lag m, written ARIMA(p, d, q)(P, D, Q)_m. D seasonal differences apply (1 − B^m)^D, and P and Q add autoregressive and moving-average terms at lags m, 2m, and so on. A seasonal difference with D = 1 compares each month with the same month a year earlier, which removes a stable seasonal pattern and, when the season itself drifts like a random walk, its seasonal unit root."
                        "\n\n"
                        "The seasonal autoregression of the build notebook is an ARIMA(1, 0, 0)(0, 1, 0)_12 with a constant. On 2014-2022 it is x_t = 1.896 + 0.520 x_{t−1}, where x_t = y_t − y_{t−12} is the change from the same month a year earlier. The constant has a direct meaning: in the long run the yearly change settles at 1.896 / (1 − 0.520) ≈ 3.95 units, the average growth the model extrapolates."
                        "\n\n"
                        "A widely used seasonal model is the airline model ARIMA(0, 1, 1)(0, 1, 1)_m of Box and Jenkins, with one regular and one seasonal difference and one MA term at each. Both of its differences remove information that the MA terms partly restore, which is why the seasonal MA coefficient of such models is often close to −1 when the seasonal pattern is nearly fixed."
                    ),
                },
                {
                    "title": "Estimation and forecasting",
                    "body": (
                        "A pure autoregression is a linear regression on lagged values, so least squares estimates it directly, as fit_ar does in Step 7 of the build notebook. Moving-average terms depend on past errors, which are not observed; estimating them requires computing the errors recursively and maximising a likelihood numerically, which is why statistical software uses maximum likelihood for ARIMA in general."
                        "\n\n"
                        "Forecasts are computed recursively: each forecast is fed back as a lag for the next step, and future errors are set to their expected value of zero. The long-run behaviour follows from the differencing:"
                        "\n\n"
                        "- with d = 0 the forecasts converge to the mean c/(1 − Σφ_i);"
                        "\n"
                        "- with d = 1 and no constant they converge to a constant level;"
                        "\n"
                        "- with d = 1 and a constant they converge to a straight line, the drift."
                        "\n\n"
                        "The uncertainty grows accordingly: for a stationary model the forecast variance approaches the series' variance, while with d = 1 it grows without bound. In the code, an ARIMA(1, 1, 0) fitted by least squares to 300 simulated series has a MAE that grows from 0.81 one step ahead to 4.04 six steps ahead, but stays well below the naive forecast's 2.03 to 11.45, because the changes are predictable and the drift is real."
                    ),
                },
                {
                    "title": "Choosing orders without fooling yourself",
                    "body": (
                        "The classical Box–Jenkins procedure identifies d from plots and unit-root tests, then p and q from the ACF and PACF of the differenced series, estimates the model and checks that its residuals are white noise. These are useful steps, but every decision is made by looking at the same data, and the analyst may try many combinations before settling on one."
                        "\n\n"
                        "That search invalidates the usual inferential summaries. A coefficient's p-value assumes the model was fixed before the data were seen; after the order was chosen because that coefficient looked significant, the reported p-value is too small and the confidence interval too narrow. Differencing until a test passes is the same problem in another form."
                        "\n\n"
                        "Three habits keep the process honest:"
                        "\n\n"
                        "- Compare candidate orders with an information criterion such as AIC = n log(SSE/n) + 2k, fitted on the same rows for every candidate. In the build notebook the AIC values for p = 0 to 4 are 305.2, 281.9, 282.3, 284.0 and 285.1, so p = 1 is chosen."
                        "\n"
                        "- Make the selection part of the forecasting procedure and repeat it inside every backtest window, so that the backtest measures the procedure, search included."
                        "\n"
                        "- Report forecast accuracy on held-out periods rather than in-sample p-values as the evidence that the model works."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: forecasting an ARIMA(1, 1, 0) by hand",
                "body": (
                    "A monthly series ended with y_{n−1} = 100 and y_n = 104, so the last change was 4. The fitted model for the changes is ∇y_t = 1 + 0.5 ∇y_{t−1} + ε_t: an AR(1) on the first differences, which makes the series ARIMA(1, 1, 0) with a constant."
                    "\n\n"
                    "Forecast the changes recursively, setting future errors to zero:"
                    "\n\n"
                    "- h = 1: 1 + 0.5 × 4 = 3;"
                    "\n"
                    "- h = 2: 1 + 0.5 × 3 = 2.5;"
                    "\n"
                    "- h = 3: 1 + 0.5 × 2.5 = 2.25;"
                    "\n"
                    "- h = 4: 1 + 0.5 × 2.25 = 2.125."
                    "\n\n"
                    "Integrate by adding them to the last level: 104 + 3 = 107, then 109.5, 111.75 and 113.875."
                    "\n\n"
                    "The changes decay towards their long-run mean c/(1 − φ) = 1/(1 − 0.5) = 2, so the forecast path bends from a slope of 3 into a straight line rising 2 units per month. Two features of ARIMA forecasting are visible: short-term dependence (a large recent change predicts another one) fades geometrically, and the constant in a differenced model becomes a permanent trend in the levels. That second property is why a constant should be included only when a drift is plausible; omitting it would make the forecasts level off instead. The same arithmetic, with the change measured from the same month a year earlier, produces the seasonal AR forecasts of the build notebook."
                ),
            },
            "code": {
                "title": "ARIMA(1, 1, 0) by least squares against the naive forecast",
                "source": _CODE_ARIMA,
                "explanation": (
                    "Across 300 simulated series whose monthly change follows an AR(1) with coefficient 0.6 around a drift of 2, the least-squares estimate of φ averages 0.568, slightly below the true 0.6, the usual small-sample bias of autoregressive estimates. Integrated forecasts have a MAE of 0.81 one step ahead, rising to 4.04 at six steps, while the naive forecast's MAE rises from 2.03 to 11.45 because it ignores both the drift and the persistence of the changes."
                ),
            },
            "practice": [
                "In Step 7 of the build notebook, force p = 0 in seasonal_ar_forecaster (seasonal naive plus the average yearly change) and compare its validation MASE in Step 8 with the seasonal AR's 0.693.",
                "In the code, fit an AR(2) to the levels instead of an AR(1) to the differences and compare the MAE by horizon.",
                "Starting from the last observed 12-month change in the development data, compute by hand the forecasts of x_t = 1.896 + 0.520 x_{t−1} for h = 1, 2, 3 and check them against ar_forecast from Step 7.",
            ],
            "build_step": 7,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Forecast evaluation",
            "definition": "Forecast evaluation compares predictions with realised outcomes using scale-appropriate errors such as MAE, RMSE or MAPE, evaluated on data the model never saw.",
            "application": "MAE in units of daily orders communicates expected miss size to an operations team, while RMSE emphasises the large misses that drive stockouts.",
            "pitfall": "MAPE is undefined at zero and explodes for small actuals, so it can rank a forecast as terrible when the absolute error is trivial.",
            "objectives": [
                "Compute MAE, RMSE, MAPE and MASE, and state which point forecast each one rewards.",
                "Explain when MAPE fails and why a scaled error such as MASE is preferred for comparing forecasts across series.",
                "Evaluate forecasts only on data the model never saw, by horizon, and next to a baseline evaluated on the same origins.",
            ],
            "sections": [
                {
                    "title": "Scale-dependent errors",
                    "body": (
                        "With forecast errors e = y − ŷ over the evaluation periods, the two standard summaries are"
                        "\n\n"
                        "    MAE = mean(|e|),    RMSE = √mean(e²)"
                        "\n\n"
                        "Both are in the units of the data, which makes them easy to communicate: a MAE of 25 daily orders means a typical miss of 25 orders. They reward different forecasts. The forecast that minimises the expected absolute error is the median of the predictive distribution, and the one that minimises the expected squared error is its mean. For skewed demand the two differ, so choose the measure that matches the decision: if the cost of a miss grows with its square, as when large shortfalls cause stock-outs, use RMSE."
                        "\n\n"
                        "RMSE is never smaller than MAE, and the ratio RMSE/MAE shows how concentrated the errors are: equal errors give a ratio of 1, while a few large misses push it up. In the code, a forecast that misses by 1 unit everywhere has MAE and RMSE of 1.0, while one that is perfect on slow days but misses by 10 on busy days has MAE 5.0 and RMSE 7.071."
                        "\n\n"
                        "Because both measures carry units, they cannot be compared across series of different scales: a MAE of 25 is excellent for a product selling 10,000 a day and dreadful for one selling 30."
                    ),
                },
                {
                    "title": "Percentage and scaled errors",
                    "body": (
                        "The mean absolute percentage error, MAPE = 100 × mean(|e / y|), is scale-free and popular, but it has serious defects:"
                        "\n\n"
                        "- It is undefined when an actual value is zero and explodes when actuals are small, so intermittent demand cannot be evaluated with it."
                        "\n"
                        "- It is asymmetric: for a positive actual and a non-negative forecast, an under-forecast can cost at most 100%, while an over-forecast's percentage error has no upper limit, so minimising MAPE favours forecasts that are too low."
                        "\n"
                        "- It assumes a meaningful zero, so it is meaningless for temperatures in Celsius."
                        "\n\n"
                        "In the code, a forecast that misses by one unit everywhere has a MAPE of 59.5% because three of the actuals are 0.5, 1 and 2, while a forecast with five times the MAE has a MAPE of 11.2%."
                        "\n\n"
                        "The mean absolute scaled error of Hyndman and Koehler divides the MAE by the in-sample MAE of a naive forecast on the training data, the seasonal naive at lag m for seasonal data:"
                        "\n\n"
                        "    MASE = mean(|e|) / [ (1/(n − m)) Σ_{t=m+1}^{n} |y_t − y_{t−m}| ]"
                        "\n\n"
                        "It is scale-free, defined unless the training series is constant at lag m, and symmetric. A value below 1 means the errors are smaller than the naive method's in-sample one-step errors; to know whether a model beat the naive method out of sample, compute the naive method's MASE on the same periods."
                    ),
                },
                {
                    "title": "Out of sample, by horizon, against a baseline",
                    "body": (
                        "An error measure is only as honest as the data it is computed on. In-sample errors, the residuals of the fitted model, measure how well the model describes data it was tuned to; they are optimistic, and the more flexible the model the more optimistic. Forecast accuracy must be measured on periods that played no part in fitting, choosing or tuning the model."
                        "\n\n"
                        "Three further rules make the numbers useful:"
                        "\n\n"
                        "- Report errors by horizon. Errors grow as forecasts reach further ahead: in the build notebook's validation backtest Holt–Winters' MAE rises from 2.91 one month ahead to 4.05 nine months ahead. A planner who orders three months in advance needs the three-month error, not an average over all horizons."
                        "\n"
                        "- Aggregate over many origins, because one test window can be lucky or unlucky."
                        "\n"
                        "- Put a baseline next to every number. A MAE of 3.57 means little alone; next to seasonal naive's 4.75 on the same 49 origins it means a 25% improvement."
                        "\n\n"
                        "Differences between two models' errors on the same origins can also be tested formally, for example with the Diebold–Mariano test, but errors from overlapping forecasts are autocorrelated, so any such test must account for that dependence."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a zero day breaks MAPE",
                "body": (
                    "A slow-moving product sells 0, 1, 3, 12 and 8 units on five days. Two forecasts are compared."
                    "\n\n"
                    "Forecast 1 predicts 1, 1, 2, 10 and 9. Its errors are −1, 0, 1, 2 and −1, so its MAE is (1 + 0 + 1 + 2 + 1)/5 = 1.0 and its RMSE is √((1 + 0 + 1 + 4 + 1)/5) = √1.4 = 1.18. Its MAPE cannot be computed: the first day has an actual of 0, and the percentage error 1/0 is infinite."
                    "\n\n"
                    "Forecast 2 predicts 0, 1, 3, 4 and 8: perfect on four days but 8 units short on the busiest day. Its MAE is 8/5 = 1.6 and its RMSE √(64/5) = 3.58. Its MAPE is also undefined, this time 0/0 on the first day."
                    "\n\n"
                    "A common patch drops the zero day. Then forecast 1 scores 15.6% and forecast 2 16.7%, nearly a tie, although forecast 2 left the busiest day 8 units short, two thirds of its demand. MAE prefers forecast 1 (1.0 against 1.6), and RMSE prefers it by a factor of three (1.18 against 3.58), because RMSE weights the single large miss heavily."
                    "\n\n"
                    "If stock-outs on busy days are what costs money, RMSE, or better a measure built from the cost of shortfalls, is the honest choice. MAPE, with or without the patch, answers a question nobody asked."
                ),
            },
            "code": {
                "title": "Four error measures that disagree",
                "source": _CODE_EVALUATION,
                "explanation": (
                    "Forecast A misses every day by one unit: MAE 1.0, RMSE 1.0, but MAPE 59.454% because three actuals are small. Forecast B is perfect on slow days and misses busy days by 10: MAE 5.0 and RMSE 7.071, yet MAPE only 11.204%, so MAPE ranks B first. MASE, scaled by the naive forecast's in-sample errors on the history, ranks A first (0.071 against 0.353), as MAE and RMSE do. With an actual of zero, MAPE is infinite."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, compute the MAPE of every model on the validation backtest and check whether it ranks the models in the same order as MASE.",
                "From the validation errors in Step 8, compute the MAE by horizon for seasonal naive and Holt–Winters and find the horizon at which Holt–Winters' advantage is largest.",
                "For the values 1, 2, 3 and 10, compare the MAE and RMSE of the constant forecasts 2.5 (the median) and 4 (the mean) and explain the result.",
            ],
            "build_step": 4,
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "Backtesting",
            "definition": "Backtesting simulates deployment by training on data up to a cutoff and evaluating on the next period, then moving the cutoff forward across many origins.",
            "application": "A rolling-origin backtest over two years of weekly data shows whether a model's accuracy holds across seasons rather than only in one lucky test window.",
            "pitfall": "A single chronological split can be lucky or unlucky, while shuffling observations before splitting leaks future data and flatters the model.",
            "objectives": [
                "Set up a rolling-origin backtest, choosing the origins, the horizons, an expanding or sliding window and how often to refit.",
                "Keep every estimation step (parameters, orders, transformations, decompositions) inside each training window, and test for leakage by overwriting the future and rebuilding everything from the overwritten series.",
                "Explain why shuffled cross-validation leaks future information into time-series evaluation and why errors at overlapping origins are correlated.",
            ],
            "sections": [
                {
                    "title": "The rolling-origin procedure",
                    "body": (
                        "A backtest replays history as if the forecaster had been running all along. For a set of forecast origins o_1 < o_2 < … and a maximum horizon H:"
                        "\n\n"
                        "1. Take the training data y_1, …, y_o available at origin o."
                        "\n"
                        "2. Fit the whole forecasting procedure on it: transformations, parameter estimation and model selection."
                        "\n"
                        "3. Forecast y_{o+1}, …, y_{o+H} and record the error at each horizon."
                        "\n"
                        "4. Move to the next origin and repeat."
                        "\n\n"
                        "Design choices follow the decision the forecast serves. The horizons should cover the planning lead time. The origins should span several seasonal cycles, so that every month is forecast from several origins. An expanding window uses all history up to each origin; a sliding window keeps only the last W observations, which adapts faster to change but estimates with less data. Refitting at every origin is the most faithful; refitting monthly while updating states at every origin is a common compromise when fitting is slow."
                        "\n\n"
                        "In the build notebook the validation backtest has 49 origins, December 2018 to December 2022, and horizons 1 to 12: 588 forecasts per model, each from a model refitted on data up to its origin, smoothing parameters and AR order included."
                    ),
                },
                {
                    "title": "Leakage and how to rule it out",
                    "body": (
                        "Leakage is any route by which information from after the origin reaches the forecast. It is easy to introduce and it always flatters the model. Common routes:"
                        "\n\n"
                        "- statistics computed on the full series before splitting, such as a scaling mean, seasonal indices or a centred moving average;"
                        "\n"
                        "- parameters or model orders chosen on the full sample and then reused in every window;"
                        "\n"
                        "- features that peek ahead, such as centred rolling windows or values revised after the fact;"
                        "\n"
                        "- shuffled cross-validation, which puts observations from both sides of a test point into training."
                        "\n\n"
                        "The last one is drastic in the code: a nearest-neighbour model that uses only the time index predicts a random walk with a MAE of 0.74 under shuffled five-fold cross-validation, because every test point sits between training neighbours, but 2.63 when each fold is forecast from the past only. Interpolation is not forecasting."
                        "\n\n"
                        "A direct test catches many leaks: overwrite every value after an origin with something absurd, such as 10⁶, rebuild everything the forecaster precomputes from the overwritten series, and check that the forecasts made at that origin do not change. The rebuilding is essential. In the build notebook, a forecaster whose seasonal indices were estimated on the whole development period is caught when the indices are recomputed from the overwritten series, but passes when they are computed once and reused. A procedure that fails the test is reading the future; one that passes may still contain choices, such as a model order, that you made by looking at later data yourself."
                    ),
                },
                {
                    "title": "Validation, test and the number of origins",
                    "body": (
                        "Every choice made by looking at backtest results, which model, which window, which features, is itself fitted to those results. With many candidates the best validation score is optimistic, for the same reason as a tuned in-sample error. Keep a final test period that is used once, after all choices are fixed: the build notebook chooses Holt–Winters on validation (MASE 0.633) and only then evaluates it on 2024-2025, where its MASE is 0.489 against seasonal naive's 0.701."
                        "\n\n"
                        "The number of origins is smaller than it looks. Consecutive origins with a 12-month horizon forecast 11 of the same 12 months, so their errors are strongly correlated, and the 49 origins together cover only five years of target months rather than 588 independent errors. That is why one series' backtest can mislead: in the code, the naive forecast's ten-step MAE ranges from 0.49 to 4.09 across 28 origins of the same random walk, and in the build notebook the interval coverage on one series' test years differed sharply from the average over ten fresh series."
                        "\n\n"
                        "Cover at least one full seasonal cycle, preferably several, and, when the conclusion matters, check it on more series or more periods: a ranking that holds across many independent tests deserves more trust than a decimal place on one."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the bookkeeping of the build notebook's backtest",
                "body": (
                    "The demand series has 144 months, January 2014 to December 2025. The first 120 months are the development period and the last 24 the test period."
                    "\n\n"
                    "Validation. Origins run from index 59 (December 2018) to index 107 (December 2022): 49 origins. Each forecasts 12 months ahead, so the last origin forecasts January to December 2023, the end of the development period, and no validation forecast touches the test years. That makes 49 × 12 = 588 forecasts per model and, with seven models each refitted or recomputed at every origin, 343 model runs."
                    "\n\n"
                    "Test. Origins run from index 119 (December 2023) to index 131 (December 2024): 13 origins whose 12-month forecasts all land in 2024-2025, 156 forecasts per model. At each origin the model is refitted on everything observed up to it, including test months before that origin, exactly as it would be in production."
                    "\n\n"
                    "Overlap. Origins one month apart share 11 of their 12 target months. The 588 validation errors therefore describe only the five years of targets from January 2019 to December 2023, and neighbouring errors are strongly correlated; the 156 test errors describe only two years."
                    "\n\n"
                    "Result. Validation ranks Holt–Winters first (MASE 0.633), the seasonal AR second (0.693) and seasonal naive third (0.842). The test years keep the same order of all seven models, with Holt–Winters at 0.489."
                ),
            },
            "code": {
                "title": "Shuffled folds against forecasting from the past",
                "source": _CODE_BACKTESTING,
                "explanation": (
                    "With the time index as its only feature, a 3-nearest-neighbour model scores a MAE of 0.74 under shuffled five-fold cross-validation, because each test point has training neighbours on both sides. Forecasting each fold from the past only gives 2.63, with folds ranging from 1.52 to 3.89. Naive ten-step forecasts from 28 origins of the same random walk have MAEs from 0.49 to 4.09 around a mean of 1.63: a single origin could have told almost any story."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, use every third origin, range(59, 108, 3), and compare the validation MASE values and the ranking with those from all 49 origins.",
                "Add a sliding-window option to rolling_origin from Step 8 that trains on the last 60 months only, and compare Holt–Winters' validation MASE with the expanding window's 0.633.",
                "Write a leaky version of seasonal_ar_forecaster from Step 7 that chooses its AR order once on the whole development period, and design a check, in the spirit of make_leaky in Step 8, that exposes it.",
            ],
            "build_step": 8,
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "Forecast communication",
            "definition": "Forecast communication pairs a central forecast with an explicit horizon, uncertainty interval and the assumptions that would invalidate it.",
            "application": "A demand forecast reported as a range with a stated service-level assumption lets planners order inventory against the risk they are willing to carry.",
            "pitfall": "Presenting a point forecast without its error distribution encourages decisions that treat the expected value as a guarantee.",
            "objectives": [
                "Build empirical prediction intervals from backtest errors at each horizon and check their coverage on later origins, as Step 9 of the build does.",
                "Translate a forecast distribution into a decision quantity, such as the stock level that meets a service target.",
                "Write a forecast briefing that states the horizon, the interval, its measured coverage and the assumptions that would invalidate it.",
            ],
            "sections": [
                {
                    "title": "From a point forecast to a distribution",
                    "body": (
                        "A point forecast is one summary of a distribution of possible outcomes, usually its mean or median. Decisions depend on the rest of the distribution: how far demand could exceed the forecast, how likely a shortfall is. A forecast should therefore come with prediction intervals or quantiles."
                        "\n\n"
                        "A prediction interval is not a confidence interval. A 95% confidence interval for a mean describes uncertainty about a parameter and shrinks as data accumulate; a 95% prediction interval describes where a single future observation is likely to fall and can never be narrower than the noise in that observation."
                        "\n\n"
                        "Four sources of uncertainty feed a prediction interval:"
                        "\n\n"
                        "- the irreducible noise of the future value;"
                        "\n"
                        "- estimation error in the model's parameters;"
                        "\n"
                        "- the choice of model, which might be wrong;"
                        "\n"
                        "- changes in the process that never occurred in the data."
                        "\n\n"
                        "Model-based formulas usually cover the first, sometimes the second, and never the last two, which is why intervals from a model's own residuals tend to be too narrow. Interval width should also grow with the horizon, because errors accumulate: a constant-width interval built from one-step residuals is a warning sign."
                    ),
                },
                {
                    "title": "Empirical intervals and coverage",
                    "body": (
                        "A backtest already contains a sample of the errors the forecasting procedure makes at each horizon, including the effect of re-estimating its parameters. Adding the error quantiles to a new point forecast gives an empirical interval:"
                        "\n\n"
                        "    [ŷ_{n+h} + q_{a/2}(e_h),  ŷ_{n+h} + q_{1−a/2}(e_h)]"
                        "\n\n"
                        "The assumption is that future errors resemble past ones, and it must be checked by coverage: the share of later outcomes that fall inside intervals calibrated on earlier ones. In the build notebook, 80% intervals calibrated on 25 early origins covered only 0.542 of the outcomes at the 24 later origins, whose errors were larger. Calibrated on all 49 validation origins, they covered 0.942 of the test outcomes. Over ten fresh simulated series the average coverage was 0.736 for nominal 80% and 0.883 for nominal 95%, better than the in-sample one-step intervals (0.667 and 0.841) but still short of nominal."
                        "\n\n"
                        "Coverage alone rewards wide intervals, so compare methods with the interval score of Winkler, which adds to the width a penalty of 2/a times the distance by which an outcome falls outside. Conformal prediction formalises the same idea of calibrating intervals on held-out errors and gives coverage guarantees when the errors are exchangeable, which time-series errors often are not."
                    ),
                },
                {
                    "title": "Decisions and briefings",
                    "body": (
                        "Many decisions need a quantile rather than an interval. If running short costs more than holding surplus, the optimal stock is a high quantile of demand: in the newsvendor model, the quantile at the critical ratio c_u / (c_u + c_o) of the shortage cost c_u and the surplus cost c_o. Stocking to the point forecast runs out about half the time; in the code it does so in 49.7% of weeks, while stocking to the 90% quantile of past errors reduces that to 11.7% on average, but between 4% and 21% in eight simulated years out of ten, because a quantile estimated from 52 errors is itself uncertain."
                        "\n\n"
                        "A forecast briefing should let a reader act without misreading it:"
                        "\n\n"
                        "- the quantity, the unit, the horizon and the date the forecast was made;"
                        "\n"
                        "- the point forecast together with an interval, and how often intervals of that kind actually covered the outcome in backtests;"
                        "\n"
                        "- the assumptions: unchanged prices, no new competitor, the same reporting rules;"
                        "\n"
                        "- what would invalidate the forecast, and when it will be updated."
                        "\n\n"
                        "Plain wording helps: \"in past backtests, 8 of 10 outcomes fell within this distance of their forecast\" is clearer than a bare \"80% PI\". A fan chart with nested intervals shows that uncertainty grows with the horizon. And a range reported with its measured coverage protects a decision maker from treating the central line as a promise."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a briefing for 2026",
                "body": (
                    "The build notebook ends with a Holt–Winters forecast for 2026 fitted to all 144 months, with intervals from the errors of 62 backtest origins (49 validation and 13 test)."
                    "\n\n"
                    "For January 2026 the point forecast is 134.1 units, with an 80% interval of [130.2, 138.9] and a 95% interval of [127.9, 140.3]. For December 2026, twelve months ahead, it is 153.4 units, with an 80% interval of [147.3, 158.8] and a 95% interval of [146.2, 163.4]. The intervals are wider in December, and they are not symmetric around the point forecast, because they are built from the procedure's actual errors at each horizon."
                    "\n\n"
                    "A briefing could read: \"We expect about 153 units in December 2026; adding the middle 80% of our past twelve-month-ahead errors to this forecast gives a range of 147 to 159. Over ten simulated test series, ranges built this way covered 74% of outcomes, not 80%, so treat the upper end as a minimum for safety stock. The forecast assumes the seasonal pattern and growth of 2019-2025 continue; a price change or a lost customer would invalidate it. It will be updated monthly.\""
                    "\n\n"
                    "A planner who must avoid running short in December would stock towards 158.8, the 90% quantile, rather than 153.4; one who pays more for surplus than for shortage would stay closer to the point forecast."
                ),
            },
            "code": {
                "title": "Empirical intervals and a service-level stock",
                "source": _CODE_COMMUNICATION,
                "explanation": (
                    "Intervals built from 52 past origins widen with the horizon, from [477, 519] around a forecast of 500 in week 1 to [479, 589] around 520 in week 4. Stocking to the point forecast runs out in 49.7% of later weeks on average (40% to 58% between the 10th and 90th percentiles of 1,000 simulated years). Stocking to the 90% quantile of past one-week errors cuts that to 11.7%, slightly above the 10% target, and to between 4% and 21% in eight simulated years out of ten."
                ),
            },
            "practice": [
                "In Step 9 of the build notebook, calibrate 90% intervals on all 49 validation origins and measure their coverage on the test errors of the integration section.",
                "Use winkler_score from the build notebook's exercises to compare the backtest-error and in-sample intervals on each of the ten fresh demand series.",
                "Write a five-sentence briefing for the build notebook's June 2026 forecast, including the interval and the coverage measured over the fresh series.",
            ],
            "build_step": 9,
        },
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
    "from_scratch": {
        "title": "Build a forecasting toolkit",
        "summary": (
            "You build a forecasting toolkit with NumPy, one function at a time: a moving-average decomposition, the ACF and PACF, differencing with a Dickey–Fuller statistic whose critical values you simulate, the naive and seasonal naive baselines with MASE, simple, Holt and Holt–Winters exponential smoothing, autoregression by least squares, a rolling-origin backtest and prediction intervals from backtest errors. Then you use the toolkit to choose a model on a validation period, judge it once on two held-out years of simulated monthly demand, repeat the test on fresh series and a random walk, and forecast 2026 with intervals."
            "\n\n"
            "Writing each method yourself shows what library defaults hide: which mean the ACF uses, where the starting values of smoothing come from, how an autoregression's order is chosen, and how easily a backtest lets the future leak into a forecast. You need Python with NumPy and pandas, least squares, and the lessons on decomposition, autocorrelation, baselines and backtesting."
        ),
        "notebook": {
            "path": "time-series-analysis/build_from_scratch.ipynb",
            "title": "Build it from scratch: a forecasting toolkit",
            "description": "A guided notebook in nine steps with 22 functions to write, each checked against a hidden reference and, where a library offers the same computation, against pandas, SciPy or scikit-learn. It ends with seven forecasters chosen on a validation backtest and judged once on held-out years of simulated demand and a random walk, interval coverage measured on later data, and a 2026 forecast with 80% and 95% intervals.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Moving-average decomposition",
                "goal": "Estimate the trend with a centred 2×12 moving average, average the detrended values by month into seasonal indices that sum to zero, and split the series into trend, season and remainder.",
                "you_write": ["centred_moving_average(y, m)", "seasonal_indices(detrended, m)", "decompose(y, m)"],
                "check": "Your 2×12 average matches pandas' two-stage rolling mean to 6 × 10⁻¹⁴; the twelve seasonal indices are within 1.04 units of the true average seasonal values, and the trend is within 1.76 units (RMSE) of the simulated level.",
            },
            {
                "title": "Autocorrelation: ACF and PACF",
                "goal": "Compute the sample ACF with the full-series mean and a common denominator, and the PACF with the Durbin–Levinson recursion, then read both for raw demand, its 12-month differences and a simulated AR(2).",
                "you_write": ["acf(y, nlags)", "pacf(y, nlags)"],
                "check": "acf matches np.correlate to 10⁻¹⁶ and pacf matches SciPy's Toeplitz solver to 2.5 × 10⁻¹⁶; at lag 12 pandas' autocorr says 0.892 where the ACF says 0.632, and the 12-month differences show one PACF spike, 0.526 at lag 1.",
            },
            {
                "title": "Differencing and stationarity checks",
                "goal": "Difference a series at any lag, rebuild levels from forecast differences, and compute the augmented Dickey–Fuller statistic, reading it against critical values you simulate.",
                "you_write": ["difference(y, lag=1)", "undifference(diffs, history, lag=1)", "dickey_fuller(y, lags=0)"],
                "check": "The simulated 5% critical value for n = 120 is −2.89; the random walk has τ = −0.94 and its differences −5.75; against a stationary AR(1) with coefficient 0.95 the test rejects only 15.2% of the time.",
            },
            {
                "title": "Naive baselines and MASE",
                "goal": "Write the naive and seasonal naive forecasts behind a common forecaster interface, and the MASE scaled by the training data's seasonal naive errors.",
                "you_write": [
                    "naive_forecast(train, h)",
                    "seasonal_naive_forecast(train, h, m=12)",
                    "mase(actual, forecast, train, m=12)",
                ],
                "check": "On the single 2023 holdout the seasonal naive forecast has a MAE of 3.20 and a MASE of 0.575, against a MAE of 8.48 and a MASE of 1.522 for the naive forecast.",
            },
            {
                "title": "Simple and Holt exponential smoothing",
                "goal": "Implement the level recursion of simple exponential smoothing and Holt's level-and-slope recursion, and fit their parameters by minimising one-step errors on the training data.",
                "you_write": ["ses(y, alpha, h)", "holt(y, alpha, beta, h)"],
                "check": "SES equals pandas' ewm(adjust=False) to 3 × 10⁻¹⁴ and Holt forecasts a noiseless line exactly; fitted on 2014-2022 they choose α = 0.978 and α = 1.000 and lose to seasonal naive on 2023 (MAE 8.49 and 11.31 against 3.20).",
            },
            {
                "title": "Holt–Winters seasonal smoothing",
                "goal": "Add a seasonal state for each month to Holt's method, with starting values from the first two seasons, and forecast beyond one season.",
                "you_write": ["holt_winters(y, alpha, beta, gamma, h, m=12)"],
                "check": "A line plus a fixed pattern is forecast to 10⁻¹⁴ over nine steps; fitted on 2014-2022 the parameters are α = 0.390, β = 0.036 and γ = 0.227, and on the single year 2023 Holt–Winters (MAE 3.74) still loses to seasonal naive (3.20).",
            },
            {
                "title": "Autoregression by least squares",
                "goal": "Build the lag matrix, fit an AR(p) with a constant by least squares, forecast it recursively, and use it on the 12-month differences with the order chosen by AIC inside each training window.",
                "you_write": ["lag_matrix(y, p)", "fit_ar(y, p)", "ar_forecast(coef, history, h)"],
                "check": "The AR(2) fit matches scikit-learn's LinearRegression (−0.0451, 0.5891, 0.2789 against a true 0, 0.6, 0.25); AIC chooses p = 1 on the 12-month differences, x_t = 1.896 + 0.520 x_{t−1}.",
            },
            {
                "title": "Rolling-origin backtest",
                "goal": "Refit every forecaster at each of 49 origins on data up to that origin only, test for leakage by overwriting the future, and compare seven methods by MAE, RMSE and MASE.",
                "you_write": ["rolling_origin(y, forecaster, origins, h)"],
                "check": "All seven forecasters pass the leakage check, which catches a deliberately leaky forecaster only when it is rebuilt from the overwritten series; over 49 origins Holt–Winters has the lowest validation MASE (0.633), then the seasonal AR (0.693) and seasonal naive (0.842), while Holt is worst (1.629).",
            },
            {
                "title": "Prediction intervals",
                "goal": "Turn backtest errors into empirical intervals at each horizon and measure their coverage on later origins.",
                "you_write": ["interval_from_errors(point, errors, level=0.8)", "coverage(actual, lower, upper)"],
                "check": "80% intervals calibrated on 25 early origins cover only 0.542 of later outcomes; calibrated on all 49 they cover 0.942 of the test outcomes on this series and 0.736 on average over ten fresh series.",
            },
        ],
        "outcome": "Chosen on validation, Holt–Winters forecast the two held-out years with a test MASE of 0.489 against 0.701 for seasonal naive and had the lowest MASE on 7 of 10 fresh demand series; on each of ten random walks the lowest test MASE went to naive, drift or seasonal naive, and 80% intervals built from backtest errors covered 0.736 of outcomes on average.",
    },
}
