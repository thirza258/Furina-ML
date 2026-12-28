"""Course 21: Business Analytics.

See ``datascience.academy.ml_courses`` for the detailed lesson format and the
``from_scratch`` build. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
Every dataset in them is simulated.
"""

from __future__ import annotations

_CODE_KPI = '''import numpy as np

rng = np.random.default_rng(7)                       # simulated: 5,000 accounts, one year of purchases
n = 5000
opened = rng.integers(0, 365, n)                     # day each account was opened; none is ever closed
rate = rng.gamma(0.6, 1 / 20, n)                     # purchases per day when new ...
purchases = []
for o, r in zip(opened, rate):                       # ... fading as the account ages
    days = np.arange(o, 365)
    purchases.append(days[rng.random(days.size) < r * np.exp(-(days - o) / 90)])

def active_set(day, rule):
    if rule == "open account":
        return set(np.flatnonzero(opened <= day))
    width = 29 if rule == "bought in [t-29, t]" else 30     # [t-30, t] is the off-by-one: 31 days
    return {i for i, p in enumerate(purchases) if np.any((p >= day - width) & (p <= day))}

for rule in ("open account", "bought in [t-29, t]", "bought in [t-30, t]"):
    q3, q4 = active_set(269, rule), active_set(364, rule)
    print(f"{rule:20s}: day 269 {len(q3):5d}, day 364 {len(q4):5d} ({len(q4) / len(q3) - 1:+.1%}), "
          f"share of day-269 actives still active on day 364 {len(q3 & q4) / len(q3):.3f}")
'''

_CODE_MARGIN = '''import numpy as np

# simulated product line: units and average net prices of three products in two quarters
units_q1 = np.array([4000, 2500, 1500]); price_q1 = np.array([20.0, 45.0, 80.0])
units_q2 = np.array([5600, 2600, 1300]); price_q2 = np.array([18.5, 45.0, 82.0])   # discount on product 1
cost_unit = np.array([9.0, 24.0, 41.0])               # direct cost per unit, unchanged
delivery_q1 = np.array([3.0, 4.0, 6.0])               # delivery cost per unit in Q1 ...
delivery_q2 = delivery_q1 * 1.25                      # ... up 25% in Q2

r1, r2 = units_q1 @ price_q1, units_q2 @ price_q2
m1 = r1 - units_q1 @ (cost_unit + delivery_q1)
m2 = r2 - units_q2 @ (cost_unit + delivery_q2)
print(f"revenue {r1:,.0f} -> {r2:,.0f} ({r2 / r1 - 1:+.1%})")
print(f"margin  {m1:,.0f} -> {m2:,.0f} ({m2 / m1 - 1:+.1%}); margin rate {m1 / r1:.3f} -> {m2 / r2:.3f}")

Q1, Q2 = units_q1.sum(), units_q2.sum()
volume = (Q2 - Q1) * r1 / Q1
mix = Q2 * ((units_q2 / Q2 - units_q1 / Q1) @ price_q1)
price = (price_q2 - price_q1) @ units_q2
print(f"revenue bridge: volume {volume:+,.0f}, mix {mix:+,.0f}, price {price:+,.0f}, sum {volume + mix + price:+,.0f}")
print("contribution per unit Q1:", price_q1 - cost_unit - delivery_q1, "Q2:", price_q2 - cost_unit - delivery_q2)
print("share of units Q1:", np.round(units_q1 / Q1, 3), "Q2:", np.round(units_q2 / Q2, 3))
'''

_CODE_SEGMENTS = '''import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(3)                         # simulated customers: orders and average order value
n = 1200
group = rng.choice(3, n, p=[0.5, 0.3, 0.2])            # three real behaviours
orders = rng.poisson(np.array([1.5, 6.0, 1.8])[group]) + 1
aov = rng.lognormal(np.log(np.array([20.0, 25.0, 70.0])[group]), 0.35)
X = StandardScaler().fit_transform(np.column_stack([np.log(orders), np.log(aov)]))

for k in (2, 3, 4, 6):
    # stability: fit k-means on 5 bootstrap samples, label every customer with each model, compare the labelings
    models = [KMeans(k, n_init=4, random_state=s).fit(X[rng.integers(0, n, n)]) for s in range(5)]
    pairs = [adjusted_rand_score(models[i].predict(X), models[j].predict(X)) for i in range(5) for j in range(i + 1, 5)]
    truth = adjusted_rand_score(group, models[0].predict(X))
    print(f"k = {k}: stability ARI mean {np.mean(pairs):.3f} (min {np.min(pairs):.3f}), agreement with the true groups {truth:.3f}")

raw = KMeans(3, n_init=4, random_state=0).fit_predict(np.column_stack([orders, aov]))
print(f"k = 3 on unscaled orders and order value: agreement with the true groups {adjusted_rand_score(group, raw):.3f}")
'''

_CODE_COHORTS = '''import numpy as np

rng = np.random.default_rng(4)                       # simulated subscription cohorts, signup months 0-11
sizes = rng.integers(800, 1200, 12)
alive = np.full((12, 12), np.nan)                    # alive[c, k]: members of cohort c paying at age k
for c in range(12):
    count = sizes[c]
    for k in range(12 - c):                          # cohort c is observed up to age 11 - c
        if k > 0:
            hazard = (0.25 if k == 1 else 0.08) + (0.10 if c + k == 8 else 0.0)   # price rise in calendar month 8
            count = rng.binomial(count, 1 - hazard)
        alive[c, k] = count
retention = alive / sizes[:, None]
print("retention, cohorts 3-7 by age 0-6:")
print(retention[3:8, :7].round(3))

hazard = 1 - retention[:, 1:] / retention[:, :-1]    # churn between age k and k + 1, in calendar month c + k + 1
calendar = np.arange(12)[:, None] + np.arange(1, 12)[None, :]
for month in (6, 7, 8, 9, 10):
    cells = (calendar == month) & (np.arange(1, 12)[None, :] >= 2) & ~np.isnan(hazard)
    print(f"calendar month {month:2d}: mean churn after the first renewal {np.nanmean(hazard[cells]):.3f} over {cells.sum()} cells")

for c in (0, 6, 10):
    last = 11 - c
    print(f"cohort {c:2d}: share lost so far {1 - retention[c, last]:.3f} (observed to age {last}); "
          f"retention at age 1 {retention[c, 1]:.3f}")
'''

_CODE_RETENTION = '''import numpy as np

rng = np.random.default_rng(5)                       # simulated app: 20,000 users over their first 90 days
n, days = 20_000, 90
loyal = rng.random(n) < 0.4                          # 40% loyal users, 60% casual
life = np.where(loyal, rng.geometric(1 / 200, n), rng.geometric(1 / 8, n))   # days until they stop for good
p_open = np.where(loyal, 0.5, 0.3)                   # chance of opening the app on a day while still around
opens = (rng.random((n, days)) < p_open[:, None]) & (np.arange(days)[None, :] < life[:, None])
for day in (1, 7, 30, 60):
    classic = opens[:, day].mean()                   # active on exactly that day
    unbounded = opens[:, day:].any(axis=1).mean()    # active on that day or any later day seen so far
    print(f"day {day:2d}: classic {classic:.3f}, unbounded {unbounded:.3f}")

months = 120                                         # a subscription base built over 10 years, 1,000 signups a month
churn = np.where(rng.random(months * 1000) < 0.5, 0.04, 0.25)
start = np.repeat(np.arange(months), 1000)
tenure = rng.geometric(churn)                        # paid months of each subscriber
current = start + tenure > months                    # still subscribed today: the snapshot
print(f"new subscribers: mean churn {churn.mean():.3f}, mean lifetime {tenure.mean():.1f} months")
print(f"today's {current.sum():,} subscribers: mean churn {churn[current].mean():.3f}, "
      f"mean tenure so far {(months - start[current]).mean():.1f} months")
'''

_CODE_FUNNEL = '''import numpy as np

carts = 10_000                                        # simulated checkout funnel
rates = np.array([0.82, 0.70, 0.90])                  # cart -> address -> payment -> confirmed
counts = np.round(carts * np.concatenate([[1], np.cumprod(rates)])).astype(int)
print("users per step:", counts.tolist(), f"| overall {np.prod(rates):.4f}")
print("users lost per step:", (-np.diff(counts)).tolist())
for j, name in enumerate(["address", "payment", "confirm"]):
    better = rates.copy()
    better[j] += 0.05
    print(f"+5 points at {name:7s}: overall {np.prod(better):.4f} ({np.prod(better) / np.prod(rates) - 1:+.1%}), "
          f"{carts * (np.prod(better) - np.prod(rates)):.0f} more orders")

rng = np.random.default_rng(6)                        # when do the eventual buyers buy?
buyers = rng.random(carts) < np.prod(rates) / 0.8     # 80% of eventual buyers buy within the session
delay = np.where(rng.random(carts) < 0.8, 0.0, rng.lognormal(np.log(2.0), 1.0, carts))   # days after the cart
for window in (0, 1, 3, 7, 30):
    print(f"window {window:2d} days: conversion {np.mean(buyers & (delay <= window)):.4f}")
print(f"never inside any window: {np.mean(buyers & (delay > 30)):.4f}")
'''

_CODE_UNIT = '''import numpy as np

m, cac, months = 12.0, 90.0, np.arange(240)            # contribution per month, acquisition cost, 20 years
print(f"CAC / margin = {cac / m:.1f} months, the payback if nobody ever churned")

def ltv_and_payback(survival, discount=0.0):
    value = m * survival / (1 + discount) ** months
    reached = np.flatnonzero(np.cumsum(value) >= cac)
    return value.sum(), (int(reached[0]) if reached.size else None)

for c in (0.05, 0.10, m / cac, 0.20):                  # constant monthly churn, payment at the start of each month
    ltv, payback = ltv_and_payback((1 - c) ** months)
    print(f"churn {c:.3f}: LTV {ltv:6.1f} (m / c = {m / c:6.1f}), payback month {payback}")

mixed = 0.5 * 0.97 ** months + 0.5 * 0.75 ** months    # half the customers churn 3% a month, half 25%
hazard = 1 - mixed[1:] / mixed[:-1]
ltv, payback = ltv_and_payback(mixed)
print(f"mixture: churn in month 1 {hazard[0]:.3f}, month 6 {hazard[5]:.3f}, month 24 {hazard[23]:.3f}")
print(f"mixture: true LTV {ltv:.1f}, payback month {payback}; m / (first-month churn) = {m / hazard[0]:.1f}")
ltv_d, payback_d = ltv_and_payback(mixed, discount=0.01)
print(f"mixture discounted at 1% a month: LTV {ltv_d:.1f}, payback month {payback_d}")
'''

_CODE_FORECAST = '''import numpy as np

rng = np.random.default_rng(8)                         # simulated subscription business, 24 months
signups = np.round(500 * 1.03 ** np.arange(24)).astype(int)
alive = np.zeros((24, 24))                             # alive[c, k]: cohort c paying at age k
for c in range(24):
    alive[c, 0] = signups[c]
    for k in range(1, 24 - c):
        alive[c, k] = rng.binomial(int(alive[c, k - 1]), 0.75 if k == 1 else 0.92)
subs = np.array([sum(alive[c, t - c] for c in range(t + 1)) for t in range(24)])

def cohort_forecast(t, plan):                          # uses only data up to month t
    seen = np.arange(24)[None, :] <= t - np.arange(24)[:, None]
    S = np.where(seen, alive, 0).sum(0) / np.where(seen, signups[:, None], 0).sum(0).clip(1)
    S = np.concatenate([S[:t + 1], S[t] * (S[t] / S[2]) ** (np.arange(1, 7) / (t - 2))])
    now = np.array([alive[t - a, a] for a in range(t + 1)])
    return [sum(now[a] * S[a + h] / S[a] for a in range(t + 1)) + sum(plan[j] * S[h - 1 - j] for j in range(h))
            for h in (1, 2, 3)]

for t in (9, 14, 19):
    plan = signups[t] * 1.03 ** np.arange(1, 4)        # plan: signups keep growing 3% a month
    cohort = np.array(cohort_forecast(t, plan))
    trend = subs[t] * (subs[t] / subs[t - 3]) ** (np.arange(1, 4) / 3)
    actual = subs[t + 1:t + 4]
    print(f"origin {t:2d}: actual {actual.astype(int).tolist()}, cohort error {np.round(100 * (cohort / actual - 1), 1).tolist()}%, "
          f"trend error {np.round(100 * (trend / actual - 1), 1).tolist()}%")
'''

_CODE_THRESHOLD = '''import numpy as np

rng = np.random.default_rng(9)                         # simulated card transactions with calibrated fraud scores
n = 200_000
score = rng.beta(0.3, 30, n)                           # the model's probability that a transaction is fraud
fraud = rng.random(n) < score                          # fraud happens with exactly that probability
review_cost, fraud_loss = 4.0, 200.0                   # dollars per review; average loss per missed fraud
p_star = review_cost / fraud_loss
print(f"{n:,} transactions, fraud rate {fraud.mean():.4f}; cost-based threshold p* = {p_star:.3f}")

def cost(t):
    flagged = score >= t
    return review_cost * flagged.sum() + fraud_loss * np.sum(fraud & ~flagged), flagged.sum()

grid = np.unique(np.quantile(score, np.linspace(0, 1, 401)))
costs = [cost(t)[0] for t in grid]
accuracy = [np.mean((score >= t) == fraud) for t in grid]
for label, t in [("review nothing", np.inf), ("default 0.5", 0.5), ("highest accuracy", grid[int(np.argmax(accuracy))]),
                 ("p* = c / L", p_star), ("lowest cost on the grid", grid[int(np.argmin(costs))])]:
    total, flagged = cost(t)
    print(f"{label:24s}: threshold {t:7.4f}, {flagged:6d} reviews, cost {total:9,.0f} dollars, "
          f"accuracy {np.mean((score >= t) == fraud):.4f}")
'''

_CODE_DASHBOARD = '''import numpy as np

rng = np.random.default_rng(10)                        # simulated daily orders: 84 days, no real change at all
orders = rng.poisson(1000, 84).astype(float)
orders[70] = 880                                       # ... except day 70, when a tracking bug lost orders
baseline = orders[:28]
centre, sd = baseline.mean(), baseline.std(ddof=1)
low, high = centre - 3 * sd, centre + 3 * sd
print(f"baseline days 0-27: mean {centre:.1f}, sd {sd:.1f}, control limits [{low:.1f}, {high:.1f}]")

later = orders[28:]
day_change = np.abs(later / orders[27:-1] - 1)
print(f"days 28-83: 'moved more than 5% since yesterday' alerts on {np.sum(day_change > 0.05)} days: "
      f"{np.flatnonzero(day_change > 0.05) + 28}")
print(f"days 28-83: outside the control limits on {np.sum((later < low) | (later > high))} day(s): "
      f"{np.flatnonzero((later < low) | (later > high)) + 28}")

weeks = orders.reshape(12, 7).sum(axis=1)
target = 7100
for w in (10, 11):                                     # two rows of a weekly dashboard
    change = weeks[w] / weeks[w - 1] - 1
    print(f"week {w}: orders {weeks[w]:.0f}, prior week {weeks[w - 1]:.0f} ({change:+.1%}), target {target}, "
          f"{'below' if weeks[w] < target else 'at or above'} target")
'''

_CODE_COMMUNICATE = '''import numpy as np

rng = np.random.default_rng(11)                        # simulated randomised pilot of a retention offer
control = rng.random(2000) < 0.189                     # 1 = cancelled within 30 days
offered = rng.random(2000) < 0.152
effect = control.mean() - offered.mean()
reps = [rng.choice(control, 2000).mean() - rng.choice(offered, 2000).mean() for _ in range(4000)]
lo, hi = np.quantile(reps, [0.025, 0.975])
print(f"cancellation: control {control.mean():.4f}, offered {offered.mean():.4f}; "
      f"reduction {effect:.4f}, 95% interval [{lo:.4f}, {hi:.4f}]")

offer_cost, value_saved = 5.0, 200.0                   # dollars per offer; value of a member kept
profit = 1000 * (np.array([effect, lo, hi]) * value_saved - offer_cost)
print(f"profit per 1,000 offers: {profit[0]:,.0f} dollars, interval [{profit[1]:,.0f}, {profit[2]:,.0f}]")
print(f"break-even reduction: {offer_cost / value_saved:.4f} (the offer pays if it cuts cancellations by more)")
print(f"share of bootstrap replicates above break-even: {np.mean(np.array(reps) > offer_cost / value_saved):.3f}")
print(f"memo: 'The offer cut 30-day cancellations by about {100 * effect:.0f} points "
      f"(plausibly {100 * lo:.0f} to {100 * hi:.0f}); at 5 dollars an offer it most likely pays, "
      f"by about {profit[0] / 1000:.1f} dollars an offer.'")
'''

_CODE_LIMITS = '''import numpy as np
from scipy import optimize, stats

rng = np.random.default_rng(12)                        # simulated shop: one product, 365 days
demand = rng.poisson(40, 365)                          # what customers wanted (never recorded)
stock = np.where(rng.random(365) < 0.3, 30, 45)        # units on the shelf; supply problems on 30% of days
sales = np.minimum(demand, stock)                      # what the sales table records
sold_out = sales == stock
print(f"true mean demand {demand.mean():.2f}; days sold out {sold_out.sum()}")
print(f"mean of recorded sales {sales.mean():.2f}; mean over days not sold out {sales[~sold_out].mean():.2f}")

def negative_log_likelihood(lam):                      # a sold-out day only says demand >= stock
    return -(stats.poisson.logpmf(sales[~sold_out], lam).sum() + stats.poisson.logsf(stock[sold_out] - 1, lam).sum())

fit = optimize.minimize_scalar(negative_log_likelihood, bounds=(1, 100), method="bounded")
print(f"censored-demand estimate {fit.x:.2f}")
lost = np.sum(demand - sales)
print(f"units wanted but not sold: {lost} ({lost / demand.sum():.1%} of demand), invisible in the sales table")
'''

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
        # ── 1 ─────────────────────────────────────────────────────────────────────
        {
            "title": "KPI definitions that hold",
            "definition": "A key performance indicator is a named, versioned measure with an explicit formula, population, time window and owner.",
            "application": "Defining active customer as one with a purchase in the last 30 days, rather than merely an open account, changes the retention series and must be fixed before comparing quarters.",
            "pitfall": "Letting each team compute its own version of the same metric produces conflicting numbers in one meeting, and an unowned KPI drifts silently.",
            "objectives": [
                "Write a KPI definition with its numerator, denominator, population, half-open time window, owner and version, as in the KPI dictionary of Step 2 of the build.",
                "Compute a ratio KPI as a ratio of sums, and show with numbers when it differs from the average of per-customer ratios.",
                "Version a changed definition, recompute its history and explain how splicing two versions fakes a trend.",
            ],
            "sections": [
                {
                    "title": "The parts of a definition",
                    "body": (
                        "A KPI definition is a small specification, and every part of it changes the number:"
                        "\n\n"
                        "- The formula names the numerator and the denominator as counts or sums over a stated unit: users, accounts, orders or sessions.\n"
                        "- The population says which units are eligible: test accounts, employees and bots excluded, refunded orders in or out, trials counted or not.\n"
                        "- The window gives the start and end with the boundary rule, the time zone and whether the event time or the recording time decides. A half-open window [start, end) includes the start and excludes the end, so consecutive periods never share a day.\n"
                        "- The owner is the one person or team allowed to change the definition.\n"
                        "- The version and its change log say which definition produced each historical value."
                        "\n\n"
                        "Write the definition before computing the number, and put it where everybody computing the KPI reads it: a KPI dictionary, a metrics layer or a shared query. Two teams with two queries will eventually have two numbers, because each makes a different reasonable choice on one of the five parts."
                    ),
                },
                {
                    "title": "Ratio of sums or average of ratios",
                    "body": (
                        "Most KPIs are ratios: conversion, average order value, revenue per user. For units i with a numerator a_i (orders) and a denominator b_i (visits), two different numbers are both called the conversion rate:"
                        "\n\n"
                        "    ratio of sums:       R = Σ a_i / Σ b_i\n"
                        "    average of ratios:   A = (1/n) Σ (a_i / b_i)"
                        "\n\n"
                        "R weights each unit by its denominator; A weights every unit equally. Take two users: one buys once in 1 visit, the other once in 9 visits. Then R = 2 / 10 = 0.2 and A = (1 + 0.111) / 2 = 0.556. A site-wide KPI about traffic usually wants R; a question about the typical customer may want A. Neither is wrong, but a dashboard that switches between them invents a change."
                        "\n\n"
                        "Two further rules keep ratios honest. The denominator's population must contain the numerator's: buyers counted in a conversion rate must be among the active users, or the rate can exceed 1. And an empty denominator gives an undefined value, not 0, which is why the build's conversion_rate returns NaN when nobody was active."
                    ),
                },
                {
                    "title": "Windows and boundaries",
                    "body": (
                        "Small boundary choices move a KPI by a few per cent, which is the size of the changes a review argues about."
                        "\n\n"
                        "A rolling 30-day window ending on day t is [t − 29, t]: thirty days with both ends included. Writing it as [t − 30, t] counts 31 days, and in the code below that off-by-one adds 9 buyers on day 269 and 21 on day 364. Calendar months have 28 to 31 days, so a monthly count can move by up to 31/28 − 1 ≈ 10.7% from the calendar alone; fixed 28-day or 30-day periods, or per-day rates, avoid it. The build uses 30-day periods for this reason."
                        "\n\n"
                        "Time zones decide which day an event belongs to: an order placed at 23:30 local time may fall on the next day in UTC. Late-arriving data matter too. If events are counted by when they happened but some arrive days later, the most recent windows are incomplete and will rise when recomputed, so either wait until a window is complete or mark it as provisional."
                    ),
                },
                {
                    "title": "Versions, owners and gamed metrics",
                    "body": (
                        "Definitions change for good reasons: a new product, a fraud problem, a better idea of what active means. A change creates a new version. Recompute the history under the new version (backfill it) so the series is comparable, show both versions side by side for an overlapping period, and record the change in the KPI's log. Never splice: a chart whose first half uses one definition and second half another shows a step that is entirely definitional."
                        "\n\n"
                        "A KPI also decays when people are rewarded for moving it. Goodhart's law states the risk: when a measure becomes a target, it tends to stop measuring what it was chosen for. If active means logged in, an email campaign that nudges people to log in raises the KPI without raising anything the business cares about. Owners guard against this by pairing each target with guardrail metrics that should not move, and by checking that the KPI still predicts the outcome it was chosen for."
                        "\n\n"
                        "Finally, test definitions like code: totals that reconcile with the finance ledger, counts that do not exceed the population, and a known answer on a small fixture such as the build's toy log."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: two definitions of an active customer",
                "body": (
                    "A simulated online shop has 12,000 open accounts at the end of the first quarter and 13,500 at the end of the second; accounts are never closed. Customers with a purchase in the 30 days ending on the last day of each quarter number 3,000 and 2,850, and 1,200 of the first quarter's 3,000 also bought in the last 30 days of the second."
                    "\n\n"
                    "Under the definition active = open account, the base grows 13,500 / 12,000 − 1 = +12.5% and quarter-on-quarter retention is 100%, because nobody can leave. Under active = a purchase in the last 30 days, the base shrinks 2,850 / 3,000 − 1 = −5.0% and retention is 1,200 / 3,000 = 0.40. The two definitions disagree on the level, the direction and the retention."
                    "\n\n"
                    "Now suppose the team adopts the purchase definition at the start of the second quarter without recomputing the first. The chart then runs from 12,000 to 2,850, a fall of 76.25% that no customer caused. The fix is the one the lesson describes: version 2 of the KPI, recomputed for the first quarter, shown next to version 1 for both quarters."
                ),
            },
            "code": {
                "title": "Three definitions of active on one simulated year of purchases",
                "source": _CODE_KPI,
                "explanation": "Under open account the base grows 37.0% from day 269 to day 364, and every day-269 active is still active on day 364 (1.000), because accounts are never closed. Counting buyers in the 30 days ending on day t, the base grows 9.2% and only 0.244 of the day-269 actives are active again on day 364. The off-by-one window [t-30, t] covers 31 days and counts 701 instead of 692 on day 269 and 777 instead of 756 on day 364.",
            },
            "practice": [
                "In Step 2 of the build notebook, add a row for orders per visit to KPI_DICTIONARY with its formula, population, window, owner and version, then compute it for months 0 to 11 from the events.",
                "Change the window in the code above to 28 days ending on day t, and report how the day-269 and day-364 counts change.",
                "For two users with (1 order, 1 visit) and (1 order, 9 visits), compute the ratio of sums and the average of ratios, and say which one you would report as site-wide conversion and why.",
                "Write the change-log entry for redefining active users from any event to a visit, naming the backfill period and the overlap shown under both versions.",
            ],
            "build_step": 2,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Revenue and margin",
            "definition": "Revenue is the value of goods or services recognised in a period, while margin subtracts the direct costs attributable to producing or delivering them.",
            "application": "A product line can grow revenue while gross margin falls if discounts and delivery costs rise faster than sales, so the review reports both.",
            "pitfall": "Comparing revenue across periods without holding currency, recognition policy and product mix constant mixes real growth with accounting and mix effects.",
            "objectives": [
                "Distinguish revenue, gross margin, contribution margin and operating margin, and compute each with its rate from a small profit and loss table.",
                "Split a revenue change into volume, mix and price effects that add up exactly, as price_volume_mix does in Step 3 of the build.",
                "Explain how discounts, returns, recognition rules, currency and calendar effects distort period-on-period revenue comparisons.",
            ],
            "sections": [
                {
                    "title": "From revenue to margin",
                    "body": (
                        "Margins are layers, each subtracting one more kind of cost from revenue:"
                        "\n\n"
                        "    gross margin = revenue − cost of goods sold\n"
                        "    contribution margin = revenue − all variable costs\n"
                        "    operating margin = contribution margin − fixed operating costs"
                        "\n\n"
                        "Each margin rate is the margin divided by revenue. Revenue here is net revenue: after discounts and returns. The cost of goods sold is what the goods themselves cost."
                        "\n\n"
                        "Variable costs also include anything that grows with each sale, such as delivery, packaging and payment fees. Fixed operating costs, such as salaries and rent, do not change with one more order. Companies draw these lines differently, especially for delivery and marketing, so a margin figure is only comparable when the costs it subtracts are written down, like any other KPI definition."
                        "\n\n"
                        "Margin is what pays for growth. A product line can add revenue and lose margin at the same time, as in the code below, where revenue grows 4.7% and margin falls 5.4%. A review that reports revenue alone would celebrate that quarter."
                    ),
                },
                {
                    "title": "Price, volume and mix",
                    "body": (
                        "When revenue changes between a base period 0 and a current period 1, the next question is why. With units q_i and average prices p_i for each product i, total units Q = Σ q_i, base average price p̄_0 = R_0 / Q_0 and unit shares s_i = q_i / Q, the change splits exactly:"
                        "\n\n"
                        "    volume = (Q_1 − Q_0) × p̄_0\n"
                        "    mix = Q_1 × Σ_i (s_1i − s_0i) × p_0i\n"
                        "    price = Σ_i (p_1i − p_0i) × q_1i"
                        "\n\n"
                        "Expanding the three terms shows that everything cancels except R_1 − R_0, so the effects add up to the revenue change exactly."
                        "\n\n"
                        "Volume is what the change in units would have earned at the base average price. Mix is the effect of selling a different blend of products at base prices: a shift towards cheap products is negative even if every price is unchanged. Price is the effect of the new prices on the units actually sold."
                        "\n\n"
                        "The split is exact, but not unique. Valuing the price effect at base units instead, or taking the effects in another order, moves money between the three terms while keeping the total. The answer also depends on the level of detail: mix between categories differs from mix between individual products. State the formula and the level whenever you show a bridge."
                    ),
                },
                {
                    "title": "Recognition, discounts and returns",
                    "body": (
                        "Revenue is recognised when it is earned, which is not always when cash arrives. Accounting standards such as IFRS 15 and ASC 606 recognise revenue as the promised goods or services are delivered. A 240-dollar annual subscription paid in January is therefore recognised at 20 dollars a month, and the unearned part sits on the balance sheet as deferred revenue. An analysis built on payments instead of recognised revenue shows a January spike that the business did not earn in January."
                        "\n\n"
                        "Discounts and returns reduce revenue. Gross sales or gross merchandise value, counted before them, can rise while net revenue falls, so name the measure. A promotion raises units and lowers the net price per unit at the same time, and its margin effect is larger than its revenue effect, because the cost of each unit does not fall with the price. In the build's simulated shop the 15% add-on discount cuts the add-on margin rate from about 0.34 to about 0.21."
                        "\n\n"
                        "Refunds raise one more timing question: a return in March for a January sale can be booked against March or restated into January. Either is defensible, but it must be the same in every period compared."
                    ),
                },
                {
                    "title": "Comparing periods fairly",
                    "body": (
                        "Period-on-period growth mixes real change with four effects that are not about customers:"
                        "\n\n"
                        "- Currency: revenue earned in euros and reported in dollars moves with the exchange rate. Constant-currency growth translates both periods at the same rate.\n"
                        "- Footprint: a chain that opened stores grows even if every store shrank. Like-for-like growth compares only units present in both periods.\n"
                        "- Calendar: months differ in days, weekends and holidays, and an Easter that moves from March to April moves revenue with it. Compare equal-length periods, or the same period of the previous year.\n"
                        "- Mix: a shift between products, regions or channels with different prices changes average revenue per unit without any price change, which is what the mix term of the bridge isolates."
                        "\n\n"
                        "Report the raw growth and the adjusted growth side by side, and say which adjustments were made. Adjusting quietly is as misleading as not adjusting, because the reader cannot reconcile the figure with the ledger."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: revenue up 5%, margin down",
                "body": (
                    "A simulated retailer sells two products. In the first quarter it sold 1,000 units of product A at 50 dollars and 1,000 of product B at 20, revenue 70,000; in the second, 900 of A at 50 and 1,500 of B at 19, revenue 73,500, up 5.0%."
                    "\n\n"
                    "The bridge uses the base average price 70,000 / 2,000 = 35. Volume: 400 more units × 35 = +14,000. Mix: B's share of units rose from 0.5 to 0.625, so mix = 2,400 × ((0.375 − 0.5) × 50 + (0.625 − 0.5) × 20) = 2,400 × (−3.75) = −9,000. Price: B's price fell by 1 dollar on 1,500 units, −1,500. The three add up to +3,500, the revenue change."
                    "\n\n"
                    "Units cost 30 dollars for A and 14 for B, so A earns 20 dollars a unit and B earned 6 before its price cut and 5 after it. Margin moves from 26,000 to 25,500, down 1.9%, and the margin rate from 0.371 to 0.347. The growth came from the product that earns least, at a lower price: a revenue figure of +5% hides a weaker business."
                ),
            },
            "code": {
                "title": "Revenue grows while margin falls: a bridge for a simulated product line",
                "source": _CODE_MARGIN,
                "explanation": "Revenue rises 4.7%, from 312,500 to 327,200, while margin falls 5.4% and the margin rate drops from 0.397 to 0.359. The bridge explains the revenue: volume adds 58,594, mix subtracts 38,094 because units shifted towards the cheapest product, and the discount subtracts 5,800. That product's contribution per unit fell from 8 to 5.75 dollars, after the discount and the 25% rise in delivery costs, while its share of units rose from 0.5 to 0.589.",
            },
            "practice": [
                "In Step 3 of the build notebook, run price_volume_mix on months 6 and 7, both before the discount, and compare the three effects with the bridge from month 7 to month 9.",
                "In the code above, raise delivery costs by 50% instead of 25% and report the contribution per unit of each product and the margin rate in the second quarter.",
                "An annual plan of 240 dollars is paid on 1 January. Write down the revenue recognised in each of the first three months and the deferred revenue at the end of March.",
                "Compute the bridge of the worked example with the price effect valued at first-quarter units instead, attribute the rest to volume and mix, and show that the three effects change while the total stays 3,500.",
            ],
            "build_step": 3,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Customer segmentation",
            "definition": "Customer segmentation partitions a customer base into groups that differ in needs, value or behaviour so that analysis and action can be targeted.",
            "application": "Grouping customers by purchase frequency and average order value reveals a high-value occasional segment that a recency-only campaign would miss.",
            "pitfall": "Building segments from clusters without checking their stability or business meaning produces labels that shift between runs and that no one can act on.",
            "objectives": [
                "Compute recency, frequency and monetary scores with a tie rule that gives identical customers identical scores, as rank_scores does in Step 7 of the build.",
                "Cluster customers with k-means on scaled, log-transformed features, and measure how stable the clusters are across bootstrap samples.",
                "Judge a segmentation by the stability, size and action of each segment rather than by how distinct the clusters look.",
            ],
            "sections": [
                {
                    "title": "Rule-based segments: RFM",
                    "body": (
                        "RFM describes each buyer by three numbers computed from their orders before a cut-off date: recency (days since the last order), frequency (number of orders) and monetary value (total or average spend). Each becomes a score from 1 to k by its rank among buyers, and simple rules on the scores name the segments."
                        "\n\n"
                        "Ranks need a tie rule, because purchase frequency is mostly ties: in the build, 819 of 1,769 buyers have exactly one order. A rule that breaks ties arbitrarily, for example by row order, puts identical customers into different segments. The build uses"
                        "\n\n"
                        "    score_i = 1 + ⌊ k × #{j : x_j strictly worse than x_i} / n ⌋"
                        "\n\n"
                        "which gives every tied group one score. The price is uneven score sizes and gaps: in the worked example no customer receives a frequency score of 2."
                        "\n\n"
                        "RFM is transparent, cheap and easy to explain, which is why it is still widely used. Its limits are that the cut-offs are relative (a score of 4 means top quarter this year, not a fixed behaviour) and that three numbers ignore what customers buy, so the segments describe value and engagement but not needs."
                    ),
                },
                {
                    "title": "Clustering with k-means",
                    "body": (
                        "Clustering lets the data propose the groups. k-means looks for k centres μ_1, …, μ_k that minimise the within-cluster sum of squares"
                        "\n\n"
                        "    W = Σ_i ‖x_i − μ_c(i)‖²,  where c(i) is the centre nearest to customer i."
                        "\n\n"
                        "The algorithm alternates two steps until the assignments stop changing:"
                        "\n\n"
                        "1. Assign each customer to the nearest centre.\n"
                        "2. Move each centre to the mean of its customers."
                        "\n\n"
                        "Each step can only lower W, so the algorithm converges, but to a local minimum that depends on the starting centres; libraries therefore run several starts and keep the best."
                        "\n\n"
                        "Distances make preprocessing decisive. Order value in dollars has a far larger spread than order counts, so unscaled k-means splits customers by spend alone: in the code below its agreement with the true groups drops from 0.563 to 0.344. Take logarithms of skewed quantities such as spend and frequency, then standardise each feature to mean 0 and standard deviation 1. The number of clusters k is a choice. Stability, size and usefulness are better guides than the shape of a W-against-k curve."
                    ),
                },
                {
                    "title": "Are the segments stable?",
                    "body": (
                        "A segment that changes when the data are resampled, or from one quarter to the next, cannot carry a campaign. Two checks make stability visible."
                        "\n\n"
                        "Resampling stability: fit the method on several bootstrap samples of the customers, label every customer with each fitted model and compare the labellings in pairs. The adjusted Rand index (ARI) measures how often two labellings put pairs of customers together or apart in the same way, corrected for chance: 1 for identical partitions, about 0 for random ones. In the code below, k = 3 reaches a mean ARI of 0.980 while k = 2 and k = 6 fall to 0.644 and 0.688."
                        "\n\n"
                        "Time stability: segment the same customers on two periods and count how many keep their label. In the build only 0.442 of customers who bought in both halves of the year keep their RFM segment, against 0.256 for shuffled labels. Labels carry information but move a lot, partly because a single extra order can change a frequency score."
                        "\n\n"
                        "Report stability next to segment sizes. A segment that is both small and unstable is noise with a name."
                    ),
                },
                {
                    "title": "From segments to actions",
                    "body": (
                        "A segmentation is only finished when each segment has an action and a way to tell whether the action worked:"
                        "\n\n"
                        "- Size: is the segment large enough to justify its own treatment?\n"
                        "- Difference: do its members differ in the outcome the action targets (retention, order value), not only in the features used to build it?\n"
                        "- Action: what changes for these customers, such as an offer, a message, a service level or a price?\n"
                        "- Measurement: which KPI should move, and by how much for the action to pay?"
                        "\n\n"
                        "The last point needs an experiment. Customers in a high-value occasional segment may respond to a reminder, or they may have bought just as often without it. Only a randomised holdout within the segment separates the action's effect from the behaviour that put customers into the segment. Segments describe customers; they do not prove that treating them differently works."
                        "\n\n"
                        "Finally, segments built on personal data carry obligations. Use the columns the purpose needs, and check that a segment is not a proxy for a protected characteristic before acting on it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: RFM scores with ties",
                "body": (
                    "Eight simulated customers have 1, 1, 1, 1, 2, 2, 3 and 6 orders and average order values of 80, 15, 22, 95, 30, 18, 60 and 25 dollars. Score both with k = 4, score = 1 + ⌊4 × (number of strictly smaller values) / 8⌋."
                    "\n\n"
                    "Frequency: the four one-order customers have no smaller value and score 1. The two-order customers have 4 smaller values, so 1 + ⌊16 / 8⌋ = 3; three orders gives 1 + ⌊24 / 8⌋ = 4 and six orders 1 + ⌊28 / 8⌋ = 4. The scores are 1, 1, 1, 1, 3, 3, 4, 4: the ties leave no customer with a score of 2."
                    "\n\n"
                    "Order value has no ties, so the scores are 4, 1, 2, 4, 3, 1, 3, 2 in the original order: for example, 22 dollars has 2 smaller values and scores 1 + ⌊8 / 8⌋ = 2."
                    "\n\n"
                    "With high meaning a score above 2, the customers spending 80 and 95 dollars an order become high-value occasional; the 2-order customer at 30 and the 3-order customer at 60 are champions; the other 2-order customer (18 dollars) and the 6-order customer (25 dollars) are frequent low-value; and the 15-dollar and 22-dollar one-order customers are occasional low-value: two customers in each segment."
                ),
            },
            "code": {
                "title": "How stable are k-means segments? Bootstrap refits on simulated customers",
                "source": _CODE_SEGMENTS,
                "explanation": "The simulated customers come from three real behaviours. k = 3 is both the most stable choice, with a mean ARI of 0.980 between bootstrap fits and a minimum of 0.974, and the closest to the true groups (0.563; the groups overlap, so no clustering recovers them exactly). k = 2 is unstable (mean 0.644, minimum 0.386) and k = 6 splits real groups arbitrarily (0.688). Without logs and scaling, k = 3 agrees with the truth only 0.344, because order value in dollars dominates the distances.",
            },
            "practice": [
                "In Step 7 of the build notebook, compute the segments with k = 5 in rank_scores and assign_segments, and report the size of the high-value occasional segment and the first-half versus second-half stability.",
                "Extend assign_segments in the build with a lapsed segment for customers whose recency score is 1, and check whether the new segment is stable across the two halves of the year.",
                "In the code above, cluster the standardised raw orders and order values without logarithms, and report the stability and the agreement with the true groups for k = 3.",
                "For each segment of the build, name one action, the KPI that should move, and the holdout experiment that would show whether the action caused the change.",
            ],
            "build_step": 7,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Cohort analysis",
            "definition": "Cohort analysis tracks groups defined by a shared starting event, such as signup month, and compares their behaviour over comparable time since that event.",
            "application": "Plotting monthly retention curves by signup cohort shows whether a recent onboarding change improved the whole curve or only the first week.",
            "pitfall": "Comparing cohorts at different ages, or letting later cohorts have shorter observation windows, makes a fresh cohort look better only because it has had less time to churn.",
            "objectives": [
                "Lay out a cohort table by signup cohort and age, and identify which cells each cohort has not yet been observed in.",
                "Read rows, columns and diagonals of a cohort table to separate cohort quality, ageing and calendar events.",
                "Compare cohorts at equal age, and show as Step 5 of the build does why share lost to date makes young cohorts look better.",
            ],
            "sections": [
                {
                    "title": "Three clocks: cohort, age and calendar",
                    "body": (
                        "Every cell of a cohort analysis sits on three time axes. The cohort c is when the members started, such as their signup month. The age k is the time since that start. The calendar period t is when the activity happened. They are tied together by"
                        "\n\n"
                        "    t = c + k"
                        "\n\n"
                        "A cohort table puts cohorts in rows and ages in columns, so each calendar period runs along a diagonal from bottom left to top right. Comparing two cohorts at the same age removes the effect of ageing; comparing them in the same calendar month does not, because the older cohort is older."
                        "\n\n"
                        "The identity has a cost known as the age-period-cohort identification problem: because t = c + k exactly, a steady linear trend in any one clock can be rewritten as trends in the other two, and the data alone cannot say which is real. A table can still show sharp effects clearly, such as a single bad month, a step in cohort quality or a kink at one age. Smooth trends need an assumption from outside the data, for example that nothing changed in the product during a period."
                    ),
                },
                {
                    "title": "Reading the table",
                    "body": (
                        "Each direction of the table answers a different question:"
                        "\n\n"
                        "- Down a column, at a fixed age, cohorts are compared fairly. A change there means later cohorts behave differently: a new channel mix, a different offer, an onboarding change.\n"
                        "- Along a row, one cohort ages. The shape shows when members leave: a steep first step and a flatter tail is the usual pattern for subscriptions.\n"
                        "- Along a diagonal, one calendar period hits every cohort at once. A price rise, an outage or a holiday shows up as a diagonal stripe, whatever the cohorts' ages."
                        "\n\n"
                        "The code below simulates a price rise in calendar month 8. Churn after the first renewal averages 0.079 in months 6 and 7 and 0.175 in month 8: every cohort active in month 8 loses more members, whether it is 2 or 8 months old. Plotting churn by calendar period shows such events directly, and plotting the cohorts' curves by age shows whether they differ."
                        "\n\n"
                        "When a cohort table is used to judge a change, such as the build's onboarding flow, compare the cohorts before and after it at the same ages, and check the diagonals for calendar events that could explain the difference instead."
                    ),
                },
                {
                    "title": "Censoring and comparable windows",
                    "body": (
                        "A cohort that started three months ago cannot have a retention value at age 6. Its cell is unknown, not zero, and the table has a staircase of empty cells in its lower right. Two mistakes follow from ignoring this."
                        "\n\n"
                        "Filling the empty cells with zeros and averaging down a column makes retention collapse at higher ages, because the zeros come from cohorts that are merely young. In the build this halves the age-6 retention, from 0.418 to 0.209."
                        "\n\n"
                        "Summarising each cohort by what has happened so far, such as the share lost to date, flatters the young cohorts. In the code below cohort 10 has lost only 0.232 of its members and cohort 0 has lost 0.727, yet at age 1 they are alike (0.768 and 0.749). The young cohort has simply had less time to lose anyone."
                        "\n\n"
                        "A cell is only fully observed when every member of the cohort has reached that age. If a cohort spans a month of signups, its last members reach each age up to a month after its first, so the build only uses age k of cohort c when c + k is at most 11 for payments and 10 for full 30-day activity windows."
                    ),
                },
                {
                    "title": "How much noise is in a cell?",
                    "body": (
                        "A retention cell is a proportion, so it carries binomial noise. For a cohort of n members with true retention r, the standard error of the observed share is"
                        "\n\n"
                        "    SE = √( r (1 − r) / n )"
                        "\n\n"
                        "For a cohort of 300 members and retention 0.5, SE = √(0.25 / 300) ≈ 0.029, so a 95% interval is about ±0.057. Two such cohorts must differ by about 8 points before the difference stands out from noise, because the difference of two independent shares has a standard error √2 times larger. Small cohorts, late ages with few members left and segments cut thin all have wide intervals."
                        "\n\n"
                        "Pooling helps when the question allows it. Combining cohorts before and after a change, as the build does for its onboarding comparison, gives each curve hundreds more members. Pool with sums, not by averaging percentages: total active divided by total size at each age, over the cohorts observed there. Averaging percentages gives a cohort of 50 members the same weight as a cohort of 5,000."
                        "\n\n"
                        "Before calling a cohort better, compute the interval of the difference. Many apparent cohort trends are a few cells of noise."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: did the onboarding change help after the first month?",
                "body": (
                    "In a simulated subscription service, the January cohort's retention at ages 1, 2 and 3 is 0.60, 0.48 and 0.42. A new onboarding flow ships in March, and the April cohort reaches 0.72, 0.576 and 0.504."
                    "\n\n"
                    "At equal age the April cohort is ahead at every age: by 12 points at age 1 and 8.4 points at age 3. To see whether the change did more than lift the first renewal, divide by each cohort's age-1 value. For January, 0.48 / 0.60 = 0.80 and 0.42 / 0.60 = 0.70; for April, 0.576 / 0.72 = 0.80 and 0.504 / 0.72 = 0.70. The curves after the first renewal are identical, and the whole advantage, a factor 0.72 / 0.60 = 1.2, was won in the first month."
                    "\n\n"
                    "Now compare the cohorts as a dashboard might in July. January, observed for six months, has fallen to 0.30 and has lost 70% of its members. April, observed for three months, has lost 49.6%. Reported as lost so far, April looks 20 points better, more than the 8.4 points it is ahead at equal age, because April has had three fewer months in which to lose members."
                ),
            },
            "code": {
                "title": "A price rise on the diagonal, and young cohorts that only look better",
                "source": _CODE_COHORTS,
                "explanation": "Each row of the printed table is a cohort and each column an age. Churn after the first renewal averages 0.079 in calendar months 6 and 7, 0.175 in month 8 and 0.085 and 0.081 afterwards: the simulated price rise hits every cohort on the same diagonal, whatever its age. Cohort 10 has lost only 0.232 of its members against 0.727 for cohort 0, yet their retention at age 1 is similar, 0.768 and 0.749: the young cohort only has less history.",
            },
            "practice": [
                "In Step 5 of the build notebook, compute pooled_retention separately for social, search and referral members and compare their retention at ages 1 and 5.",
                "In the code above, move the price rise to calendar month 5 and confirm that the high churn moves to the diagonal of month 5.",
                "Compute the binomial standard error of the age-1 subscription retention of cohorts 2 and 8 in the build, and say whether their difference is larger than the noise.",
                "Rewrite the claim 'our newest cohort has the lowest churn' as a statement that compares cohorts at equal age, and name the age you would use.",
            ],
            "build_step": 5,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Retention measurement",
            "definition": "Retention measures the share of a defined cohort still active after a given period, where both activity and the period must be specified.",
            "application": "A weekly retention table for a subscription app distinguishes day-7 return from month-3 subscription renewal, which move for different reasons.",
            "pitfall": "Computing retention from a snapshot of current users suffers from survivorship bias, and changing the activity definition mid-series breaks comparability.",
            "objectives": [
                "Define classic, range and unbounded retention, and compute classic and unbounded retention from the same activity data.",
                "Distinguish subscription, activity and revenue retention, compute gross and net revenue retention, and say which question each answers.",
                "Show with numbers why churn measured on today's customers understates the churn of new customers, and replace it with a cohort measure as in Step 5 of the build.",
            ],
            "sections": [
                {
                    "title": "Classic, range and unbounded retention",
                    "body": (
                        "Retention needs an activity and a period, and the same activity log supports several definitions:"
                        "\n\n"
                        "- Classic (N-day) retention: the share of a cohort active on day N exactly, such as day 7.\n"
                        "- Range retention: the share active at least once in a window, such as days 7 to 13 or the second month.\n"
                        "- Unbounded (rolling) retention: the share active on day N or on any later day observed so far."
                        "\n\n"
                        "Classic retention is the strictest and the noisiest, because a loyal user who skips one day counts as lost on that day. Range retention smooths that out, which is why the build measures activity per 30-day period. Unbounded retention is always at least as high as classic retention and answers a different question, whether the user ever came back, but it has an awkward property: it rises after the fact. Day-60 unbounded retention computed today will be higher next month, when users who return on day 70 are added, so it must be reported with the date it was computed."
                        "\n\n"
                        "In the code below, the same simulated users show 0.174 classic and 0.353 unbounded retention on day 30. Neither number is the retention; each answers its own question, and the definition must be written down."
                    ),
                },
                {
                    "title": "Subscription, activity and revenue retention",
                    "body": (
                        "Subscription (logo) retention counts customers still paying; activity retention counts customers still using the product; they move for different reasons. A user can pay and not visit, which in the build is why activity retention, 0.643 at age 1, sits below subscription retention, 0.799. Falling activity among paying members is often an early warning of cancellations."
                        "\n\n"
                        "Revenue retention follows money rather than heads. Over a period, starting from the recurring revenue of an existing set of customers:"
                        "\n\n"
                        "    GRR = (start − contraction − churned revenue) / start\n"
                        "    NRR = (start + expansion − contraction − churned revenue) / start"
                        "\n\n"
                        "Gross revenue retention (GRR) can never exceed 100%. Net revenue retention (NRR) adds upgrades and can exceed 100% when existing customers expand faster than others leave. New customers are excluded from both, otherwise growth in acquisition would hide losses in the base."
                        "\n\n"
                        "Choose the measure from the decision. Product teams care about activity, finance about revenue retention, and unit economics about subscription survival. The day-7 return and the month-3 renewal of the lesson's application move for different reasons, so a single number would hide one of them."
                    ),
                },
                {
                    "title": "Retention as survival",
                    "body": (
                        "Subscription retention by age is a survival curve: S_k is the share of a cohort still paying at age k, with S_0 = 1, and it can only fall. The monthly churn hazard is the share of those still paying at age k who stop before age k + 1:"
                        "\n\n"
                        "    h_k = 1 − S_(k+1) / S_k,    S_k = (1 − h_0)(1 − h_1) … (1 − h_(k−1))"
                        "\n\n"
                        "The hazard is the better description of when customers leave. In the build the pooled hazard is 0.201 at the first renewal and mostly between 0.107 and 0.138 after it."
                        "\n\n"
                        "An aggregate hazard that falls with age does not prove that customers become more loyal as they age. If half the customers churn 3% a month and half 25%, the 25% group leaves first, and the mixture's hazard falls from 0.140 in month 1 to 0.031 in month 24 although no individual's hazard changed. Compute retention and hazards by segment, such as channel, before reading a story into the shape of the curve."
                        "\n\n"
                        "Activity retention is not a survival curve: users come back, so it can rise from one age to the next, and a hazard computed from it can be negative. Keep the survival tools for definitions where leaving is final, such as cancellation."
                    ),
                },
                {
                    "title": "Snapshots and survivorship",
                    "body": (
                        "The quickest retention number, and one of the most misleading, comes from today's customers: their average tenure, or the share of them who cancel this month. The current base is not a random sample of customers. Long-lived customers are more likely to be in it, simply because they have been around for longer. This is length-biased sampling, a form of survivorship bias."
                        "\n\n"
                        "Its effect can be large. In the code below, new subscribers churn 0.145 a month on average, but the 13,540 subscribers present today churn 0.064, because the casual half of each cohort left long ago and the base is mostly the loyal half. A lifetime value computed from 0.064 would be more than twice too high for a new customer, and a channel judged by it would look profitable when it is not."
                        "\n\n"
                        "The cure is to measure from the start: follow cohorts from signup, as the build's retention matrix does, so that every customer who ever joined is counted, including those who left quickly. When only a snapshot exists, say so and treat its churn as a lower bound for new customers."
                        "\n\n"
                        "The same bias appears in customer surveys, satisfaction scores and interviews run on current customers: the unhappy ones have already gone."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: churn of the base versus churn of a new cohort",
                "body": (
                    "A simulated subscription service signs up 1,000 customers a month, every month, for many years. Half are loyal and cancel with probability 0.04 a month; half are casual and cancel with probability 0.25. A loyal customer stays 1 / 0.04 = 25 months on average and a casual one 1 / 0.25 = 4."
                    "\n\n"
                    "Once the business is in a steady state, the base holds about 500 × 25 = 12,500 loyal and 500 × 4 = 2,000 casual subscribers: 14,500 in all, 86.2% of them loyal. Each month about 1,000 subscribers cancel, as many as join, so the churn rate of the base is 1,000 / 14,500 = 6.9% a month."
                    "\n\n"
                    "A new cohort of 1,000 loses 500 × 0.04 + 500 × 0.25 = 145 customers in its first month, a churn of 14.5%, more than twice the base's rate. In a steady state the base's churn is always the inflow divided by the stock, here 1 / 14.5, the inverse of the average lifetime of (25 + 4) / 2 = 14.5 months. It describes the average customer's whole life and says nothing about the first month, when a new customer is most likely to leave. Planning acquisition from the base's 6.9% would overstate how many new customers survive the first renewal by 1,000 × (0.145 − 0.069) = 76 per cohort."
                ),
            },
            "code": {
                "title": "Classic against unbounded retention, and the churn of a snapshot",
                "source": _CODE_RETENTION,
                "explanation": "On day 1, 0.355 of the simulated users open the app, but 0.805 open it on day 1 or later; on day 30 the two measures are 0.174 and 0.353. The unbounded value for day 60, 0.293, would still rise if more days were observed. New subscribers churn 0.145 a month and stay 14.5 months on average, but today's 13,540 subscribers churn only 0.064: the casual half of each cohort has mostly left, so the snapshot sees the loyal half.",
            },
            "practice": [
                "In Step 5 of the build notebook, compute unbounded activity retention (a visit at age k or at any later observed age) for each cohort, and compare it with the activity retention printed there.",
                "A customer base starts the month with 100,000 dollars of recurring revenue, loses 6,000 to cancellations and 2,000 to downgrades, and gains 9,000 from upgrades. Compute its GRR and NRR.",
                "In the code above, change the share of loyal users from 40% to 10%, and report how the classic and unbounded retention on day 30 change.",
                "Explain in two sentences why the 0.064 churn of today's subscribers in the code above cannot be used to compute the lifetime value of a new subscriber.",
            ],
            "build_step": 5,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Funnel analysis",
            "definition": "Funnel analysis counts how many users reach each ordered step of a process and where they drop out between steps.",
            "application": "A checkout funnel from cart to payment shows an 18 percent loss at the address step, which directs engineering effort to form validation rather than to advertising.",
            "pitfall": "A funnel that ignores users who take steps in a different order or return later understates conversions, and adding unrelated steps creates a drop that is not actionable.",
            "objectives": [
                "Count an ordered funnel with an explicit entry window, conversion window and tie rule, as ordered_funnel does in Step 4 of the build.",
                "Compute step and overall conversion, and rank steps by the orders an improvement would add rather than by their rates alone.",
                "Explain how the conversion window, sessions against users, tracking gaps and segment mix change what a funnel reports.",
            ],
            "sections": [
                {
                    "title": "Counting a funnel",
                    "body": (
                        "A funnel answers one question, how many of the users who started a process reached each later step, and the counting rules decide the answer:"
                        "\n\n"
                        "- Entry: who starts, and when? Users with a first-step event in an entry window, such as a month.\n"
                        "- Order: a step counts only after the previous counted step. Logs often record coarse timestamps, so the tie rule matters; the build orders events by day and then by step.\n"
                        "- Conversion window: how long after entry later steps may happen. Too short loses buyers who come back; too long credits unrelated later visits.\n"
                        "- Unit: distinct users, not events. A user who adds three items to a cart is one user at that step.\n"
                        "- Repeated attempts: a user may enter several times. Keep the deepest step reached from any entry, or the funnel misses a later visit that converts."
                        "\n\n"
                        "A closed funnel counts only users who entered at the first step; an open funnel also counts users who join at a later step, for example through a link straight to checkout. Closed funnels give clean step rates. Open funnels show traffic that bypasses the early steps, which matters when many users take another route."
                        "\n\n"
                        "Finally, entrants need their whole window. Users who entered three days before the data end have not had a 14-day window, and including them understates conversion."
                    ),
                },
                {
                    "title": "Step rates and where to act",
                    "body": (
                        "With step-to-step rates r_1, …, r_m, overall conversion is their product, and the effect of a small improvement follows from it:"
                        "\n\n"
                        "    overall = r_1 × r_2 × … × r_m\n"
                        "    Δ overall / overall ≈ Δr_j / r_j"
                        "\n\n"
                        "Adding Δ points to step j raises overall conversion by about Δ / r_j in relative terms, so the same absolute gain is worth most at the step with the lowest rate. In the code below, +5 points at a 0.70 step add 369 orders, against 315 at a 0.82 step and 287 at a 0.90 step."
                        "\n\n"
                        "Two other numbers belong next to the rates. The users lost at each step show where the volume goes: 2,460 of 10,000 carts are lost at payment. The cost of improving each step varies too: a confusing address form may be cheaper to fix than a payment provider. Rank candidate changes by the extra orders they would bring per unit of effort, estimated from the funnel and then confirmed by an experiment."
                        "\n\n"
                        "Step rates also hide composition. If the users reaching a step change, for example because an earlier improvement lets less motivated users through, the next step's rate can fall even though nothing about it changed."
                    ),
                },
                {
                    "title": "Windows, sessions and time to convert",
                    "body": (
                        "Many buyers do not finish in one sitting. They compare prices, wait for payday or return to a saved cart. A same-session funnel counts them as lost. In the build, 254 of 1,135 entrants buy on the day they enter, 281 within 3 days and 361 within 14: a same-day funnel misses about 30% of the eventual buyers."
                        "\n\n"
                        "Choose the window from the distribution of time to convert. Compute, for converting users, the time from entry to purchase, and pick a window that captures most of them, such as the 90th or 95th percentile. In the code below, 80% of buyers buy at once and the rest after a lognormal delay with a median of 2 days: conversion is 0.5223 within the session, 0.6039 within 3 days and 0.6361 within 7, and only 0.0004 of carts convert after 30 days."
                        "\n\n"
                        "Session funnels and user funnels answer different questions. A session funnel asks how well one visit works and suits page design. A user funnel with a window asks how many people the process eventually converts, and suits forecasting and acquisition decisions. Never compare a session funnel with a user funnel, or funnels with different windows."
                    ),
                },
                {
                    "title": "What a funnel cannot tell you",
                    "body": (
                        "A funnel shows where users stop, not why. A large drop at the address step may be a confusing form, an unexpected delivery charge shown on that page, or users who were only checking the delivery cost. Session recordings, surveys and, above all, experiments are needed to find the cause."
                        "\n\n"
                        "Tracking gaps look exactly like drop-offs. If the payment page fails to send its event on one browser, the funnel shows a collapse at payment that no customer experienced. Before acting on a sudden change, check event volumes by browser, device and app version."
                        "\n\n"
                        "Segment mix can reverse a trend, an instance of Simpson's paradox. Suppose mobile users convert worse than desktop users at a step. If the share of mobile traffic grows, the combined step rate can fall even while both the mobile and the desktop rates rise. Break funnels down by the main segments (device, channel, new against returning) before concluding that a step got worse."
                        "\n\n"
                        "Finally, a funnel is only as good as its definition. Write the entry, window, order rule and unit into the KPI dictionary, and keep them fixed whenever two periods are compared."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: an 18% loss at the address step",
                "body": (
                    "A simulated shop's checkout funnel starts with 20,000 users who have a cart. 16,400 complete the address form, an 18% loss; 85% of those, 13,940, complete payment; and 95% of those, 13,243, confirm the order. Overall conversion is 0.82 × 0.85 × 0.95 = 0.66215."
                    "\n\n"
                    "The users lost per step are 3,600 at the address, 2,460 at payment and 697 at confirmation. Here the address form loses most users in absolute terms, and its rate is also the lowest, so both views point to the same step."
                    "\n\n"
                    "Session recordings show that most failures are a postcode check rejecting valid codes. Fixing it is estimated to halve the address loss, raising the step from 0.82 to 0.91. If the later steps keep their rates, orders become 20,000 × 0.91 × 0.85 × 0.95 = 14,696.5, about 1,450 more orders from the same traffic, an increase of 11.0%. Matching that through advertising would mean buying 11% more traffic. The estimate assumes that the extra users who pass the address step pay and confirm at the same rates as today's, which an experiment should check."
                ),
            },
            "code": {
                "title": "Which step to improve, and how the window changes conversion",
                "source": _CODE_FUNNEL,
                "explanation": "Of 10,000 simulated carts, 5,166 orders are confirmed, an overall conversion of 0.5166; payment loses the most users, 2,460. Adding 5 points to payment, the step with the lowest rate (0.70), gives the largest gain, 7.1% or 369 orders, against 315 at the address step and 287 at confirmation. When 20% of eventual buyers return later, a same-session count reports 0.5223, a 7-day window 0.6361 and a 30-day window 0.6488.",
            },
            "practice": [
                "In Step 4 of the build notebook, compute the overall conversion of month 6's entrants for windows of 0, 1, 2, 5, 7, 14 and 21 days, and choose the window you would write into the KPI dictionary.",
                "Split the build's funnel by acquisition channel by filtering the events to each channel's users, and check whether view item to add to cart is the weakest step for every channel.",
                "In the code above, find the improvement at the confirm step that would add as many orders as 5 points at payment.",
                "Construct two device segments with step rates that both improve from one month to the next while the combined rate falls, and state the traffic shares you used.",
            ],
            "build_step": 4,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Unit economics",
            "definition": "Unit economics compares the revenue and variable cost attributable to one customer or transaction, often expressed as customer lifetime value against acquisition cost.",
            "application": "If a subscription's monthly contribution margin is 12 dollars and acquisition costs 90 dollars, payback takes about eight months and the channel is viable only if churn stays low.",
            "pitfall": "Using revenue instead of contribution margin in lifetime value, or ignoring the payback period, makes an unprofitable acquisition channel look attractive.",
            "objectives": [
                "Compute lifetime value from a survival curve and a contribution margin, with and without discounting, and state the assumptions behind the shortcut m / c.",
                "Compute the payback month with churn and the break-even churn at which lifetime value equals acquisition cost, as payback_month does in Step 6 of the build.",
                "Show how a mixture of churn rates makes the hazard fall with age and misleads a constant-churn lifetime value.",
            ],
            "sections": [
                {
                    "title": "Contribution per customer and acquisition cost",
                    "body": (
                        "Unit economics asks whether one more customer, or one more order, makes money. Two quantities answer it."
                        "\n\n"
                        "The contribution margin per customer and month, m, is revenue minus every cost that the customer causes: goods, fulfilment, delivery, payment fees, variable support. Fixed costs are left out, because one more customer does not change them. In the build's simulated shop, m was 12.68 dollars per subscriber-month before the add-on discount and 10.86 after it, and every lifetime value must use the margin that new customers will actually produce."
                        "\n\n"
                        "The customer acquisition cost (CAC) is acquisition spend divided by the new customers it brought in a period. A blended CAC divides all marketing spend by all new customers, including those who would have come anyway, and looks cheaper than the paid CAC of any one channel. Decisions about a channel need that channel's own CAC, and ideally the extra customers the spend caused, which only an experiment or a careful comparison can measure."
                        "\n\n"
                        "Both quantities need the same unit and period. Comparing a lifetime value per customer with a CAC per signup only works if every signup becomes a paying customer."
                    ),
                },
                {
                    "title": "Lifetime value from survival",
                    "body": (
                        "If a new customer pays margin m_t at the start of month t while still active, with survival S_t and a monthly discount rate d, the expected lifetime value is"
                        "\n\n"
                        "    LTV = Σ_t m_t S_t / (1 + d)^t"
                        "\n\n"
                        "With constant margin and constant churn c, S_t = (1 − c)^t and the geometric series sums to"
                        "\n\n"
                        "    LTV = m (1 + d) / (c + d),    which is m / c when d = 0"
                        "\n\n"
                        "The shortcut m / c is exact only under its assumptions: churn is the same in every month of a customer's life, margin is constant, the first payment comes at signup, and nothing is discounted. Real curves usually break the first assumption, and a heavy first-month loss followed by a flatter tail needs the full sum over an estimated survival curve."
                        "\n\n"
                        "Observed data end long before loyal customers leave, so the curve must be extended. The build fits a constant hazard to the observed tail and continues the curve for 60 months; the extension, not the data, then provides much of the value. For referral members the observed 12 months give 81.6 dollars, the extended curve 156.4 and the truth 156.0. For search the extension gives 98.3 against a true 106.8. Always report how the curve was extended, and how much of the LTV lies beyond the data."
                    ),
                },
                {
                    "title": "Payback and break-even churn",
                    "body": (
                        "Payback is the first month T in which the expected cumulative margin per acquired customer reaches the CAC:"
                        "\n\n"
                        "    Σ_(t ≤ T) m S_t ≥ CAC"
                        "\n\n"
                        "Dividing CAC by m ignores churn and gives the payback of a customer who never leaves. With constant churn the cumulative margin after T + 1 payments is m (1 − (1 − c)^(T+1)) / c, which approaches m / c and never exceeds it. Payback is therefore impossible when m / c ≤ CAC, that is, when churn reaches the break-even value"
                        "\n\n"
                        "    c* = m / CAC"
                        "\n\n"
                        "For the lesson's subscription with m = 12 dollars and CAC = 90 dollars, CAC / m = 7.5, so payback comes with the eighth payment if nobody churns. With churn of 5% a month payback moves to month 9 (the tenth payment); with 10% to month 13; and at c* = 12 / 90 = 0.133 it never arrives. That is the precise meaning of viable only if churn stays low."
                        "\n\n"
                        "Payback matters beyond profitability: cash spent on acquisition comes back only after T months, so a fast-growing business with long payback needs funding to grow."
                    ),
                },
                {
                    "title": "Heterogeneity and the constant-churn trap",
                    "body": (
                        "Customers differ, and a mixture of churn rates does not behave like a single rate. If half the customers churn 3% a month and half 25%, the mixture's survival is"
                        "\n\n"
                        "    S_t = 0.5 × 0.97^t + 0.5 × 0.75^t"
                        "\n\n"
                        "and its hazard falls from 0.140 in the first month to 0.031 by month 24, as the fast churners leave. A team that measures 14% churn in a new cohort's first month and applies m / c with m = 12 estimates an LTV of 85.7 dollars, below a CAC of 90, and would close the channel. The true LTV of the mixture is 223.9 dollars, with payback in month 13."
                        "\n\n"
                        "The error can go the other way too. Churn measured on today's customer base is the churn of the survivors, too low for new customers, and an LTV built on it is too high."
                        "\n\n"
                        "The remedies are the habits of the build: estimate survival from cohorts rather than from a single churn number, split by the segments that differ most (in the build, social members churn several times faster than referral members), extrapolate cautiously and say how, and compare the estimate with the truth whenever a simulation makes the truth available."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: revenue LTV against margin LTV",
                "body": (
                    "A simulated subscription charges 30 dollars a month, and after goods, delivery and payment fees each subscriber contributes m = 12 dollars a month. Acquisition costs 90 dollars and churn is a constant 5% a month, with payments at the start of each month and no discounting."
                    "\n\n"
                    "A lifetime value built on revenue is 30 / 0.05 = 600 dollars, an LTV/CAC of 6.67. Built on contribution margin it is 12 / 0.05 = 240 dollars, an LTV/CAC of 2.67. Both look healthy here, but the revenue version would also approve a channel with a CAC of 500 dollars, which loses money on every customer."
                    "\n\n"
                    "Payback differs even more. On revenue, 90 / 30 = 3 months without churn, and the cumulative revenue passes 90 with the fourth payment (month 3), at 111.30 dollars. On margin, 90 / 12 = 7.5 months without churn, but with 5% churn the cumulative margin first reaches 90 in month 9, at 96.30 dollars after the tenth payment. Break-even churn is 30 / 90 = 0.333 on revenue and 12 / 90 = 0.133 on margin: the revenue view tolerates churn two and a half times higher than the business can survive."
                ),
            },
            "code": {
                "title": "LTV and payback under constant and mixed churn",
                "source": _CODE_UNIT,
                "explanation": "Without churn, a CAC of 90 dollars is paid back by a 12-dollar margin in 7.5 months. With 5% monthly churn the LTV is m / c = 240 and payback comes in month 9; at 10% churn, in month 13. At churn 0.133, which is 12 / 90, the LTV equals the CAC and payback never arrives. The 50:50 mixture shows 0.140 churn in month 1 but 0.031 by month 24; dividing m by the first-month churn gives 85.7, below the CAC, while the true LTV is 223.9, or 174.8 discounted at 1% a month.",
            },
            "practice": [
                "In Step 6 of the build notebook, recompute the channel table with the margin of months 4 to 6 (12.68 dollars) instead of months 9 to 11, and say which channel decisions change.",
                "With lifetime_value and payback_month from the build, find the highest CAC at which search members would still pay back within 12 months.",
                "Show algebraically that with constant churn c and monthly discount rate d, the LTV with payments at the start of each month is m (1 + d) / (c + d).",
                "In the code above, find the share of loyal customers at which the mixture's undiscounted LTV equals the CAC of 90 dollars.",
            ],
            "build_step": 6,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Targets versus forecasts",
            "definition": "A target is a committed goal, while a forecast is an evidence-based estimate of what is likely to happen, and the two answer different questions.",
            "application": "A quarterly review shows both the sales target and the forecast generated from pipeline data, so the gap between ambition and expectation is explicit.",
            "pitfall": "Asking analysts to forecast the target, or adjusting the forecast until it equals the target, destroys the forecast's value as an early warning.",
            "objectives": [
                "State the difference between a target, a plan and a forecast, and report the gap between target and forecast instead of closing it on paper.",
                "Forecast subscribers from cohorts, with S(a + h) / S(a) for today's members plus the planned signups, as cohort_forecast does in Step 9 of the build.",
                "Backtest a forecast from several origins and compare its errors with those of a naive trend forecast.",
            ],
            "sections": [
                {
                    "title": "Three different numbers",
                    "body": (
                        "Planning meetings use three numbers that are easily confused:"
                        "\n\n"
                        "- A target is a commitment: the level the business decides to reach, often set above what is likely, to stretch.\n"
                        "- A plan is the set of actions and budgets meant to reach the target: so many signups from each channel, a price change, a launch date.\n"
                        "- A forecast is the best estimate of what will actually happen given the evidence and the plan, ideally with a range."
                        "\n\n"
                        "The gap between target and forecast is the most useful number of the three. It says, early, how much more the plan must deliver. In the build, standing at month 8, the forecast for month 11 is 2,144 subscribers against a target of 2,400: a gap of 256 that the plan must close with more signups or better retention."
                        "\n\n"
                        "A forecast that is adjusted until it equals the target destroys that information. So does a forecast built from targets, for example planned signups that were set to make the numbers work. Keep the forecast's inputs separate, and record which inputs are measured and which are planned."
                    ),
                },
                {
                    "title": "Forecasting from cohorts",
                    "body": (
                        "A subscription base is a sum of cohorts, and each cohort decays along the survival curve. Standing at month 0 with n_a members aged a, survival S estimated from past cohorts and N_j planned signups in future month j, the forecast h months ahead is"
                        "\n\n"
                        "    F_h = Σ_a n_a × S(a + h) / S(a) + Σ_(j=1..h) N_j × S(h − j)"
                        "\n\n"
                        "The first sum is the existing base: each member aged a survives h more months with the conditional probability S(a + h) / S(a). The second sum adds the new cohorts, which are young and therefore churn fastest."
                        "\n\n"
                        "This structure explains why extrapolating total growth fails. Early in a business's life, most members are new and few cancellations have happened yet, so total growth is fast. As the base ages, cancellations catch up with signups and growth slows, even if signups keep growing at the same rate. A trend line fitted to the early months overshoots; a cohort forecast slows down by itself."
                        "\n\n"
                        "The cohort forecast is only as good as its two inputs. Survival must be estimated from cohorts and extended beyond the observed ages, and the signup plan must be realistic. When the forecast misses, check which input was wrong."
                    ),
                },
                {
                    "title": "Testing a forecast",
                    "body": (
                        "A forecasting method earns trust by forecasting the past. In a rolling-origin backtest you stand at an earlier month t, use only the data available then, forecast months t + 1 to t + H, and compare with what happened. Repeat for several origins, because one origin can be lucky."
                        "\n\n"
                        "Summarise the errors e = forecast − actual with at least two numbers:"
                        "\n\n"
                        "    MAPE = mean of |e| / actual   (how large the errors are)\n"
                        "    bias = mean of e / actual     (whether they lean one way)"
                        "\n\n"
                        "A method with small but consistently positive errors is overconfident in growth, and its bias can be corrected; a method with large errors in both directions needs better inputs."
                        "\n\n"
                        "Always compare against a naive benchmark, such as the last value or the recent growth rate continued. In the code below, from origin 9 the cohort forecast misses the next three months by −0.2%, 0.5% and 1.9% while trend extrapolation misses by 1.8%, 5.3% and 10.4%. A sophisticated method that does not beat the naive one adds complexity without accuracy."
                        "\n\n"
                        "Errors grow with the horizon, so report them separately for one, two and three months ahead, and attach a range to future forecasts that reflects the errors seen at each horizon."
                    ),
                },
                {
                    "title": "Keeping forecasts honest",
                    "body": (
                        "Forecasts drift towards what people want to hear unless the process prevents it. Four habits help:"
                        "\n\n"
                        "- Record every forecast with its date, its inputs and the version of the method, so that later errors can be traced to an input rather than argued about.\n"
                        "- Keep the target out of the inputs. Planned signups should come from the channel plan and its track record, not from the number needed to hit the target.\n"
                        "- Track bias over time. A forecast that is too high quarter after quarter is not unlucky; its inputs are optimistic.\n"
                        "- Separate the forecast owner from the target owner where possible, so that nobody is judged on the forecast meeting the target."
                        "\n\n"
                        "When forecast and target differ, present both, with the gap and the inputs that drive it: so many signups short, or retention so many points below the plan. That turns the gap into decisions, such as more acquisition spend, a retention programme or a revised target, rather than into a revised forecast."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the gap between forecast and target",
                "body": (
                    "A simulated subscription business has 10,000 subscribers today. Existing subscribers stay from one month to the next with probability 0.94; new subscribers are less loyal, and 0.75 of them renew after their first month. Marketing plans 800 signups in each of the next three months. The target for month 3 is 11,000 subscribers."
                    "\n\n"
                    "Month 1: 10,000 × 0.94 + 800 = 10,200. Month 2: 10,000 × 0.94² + 800 × 0.75 + 800 = 8,836 + 600 + 800 = 10,236. Month 3: 10,000 × 0.94³ + 800 × 0.75 × 0.94 + 800 × 0.75 + 800 = 8,305.84 + 564 + 600 + 800 = 10,269.84. The forecast for month 3 is about 10,270, so the gap to the target is about 730 subscribers."
                    "\n\n"
                    "The gap can be priced. An extra signup in month 3 counts fully, so 730 extra signups that month would close it. An extra signup in month 1 has to survive two renewals, 0.75 × 0.94 = 0.705, so about 1,036 extra signups would be needed in month 1. The honest report is: forecast 10,270, target 11,000, gap 730, closable with about 730 to 1,036 extra signups depending on timing."
                ),
            },
            "code": {
                "title": "Backtesting a cohort forecast against trend extrapolation",
                "source": _CODE_FORECAST,
                "explanation": "Standing at month 9 of the simulated business, the cohort forecast misses the next three months by −0.2%, 0.5% and 1.9%, while continuing the last three months' growth misses by 1.8%, 5.3% and 10.4%. From origins 14 and 19 both methods improve as subscriber growth settles, but the cohort forecast stays within 0.9% while the trend forecast still errs by up to 2.7%.",
            },
            "practice": [
                "In Step 9 of the build notebook, repeat the forecast from origins 6 and 7 and report the cohort and trend errors for the following three months.",
                "With cohort_forecast from the build, find the constant monthly signups from month 9 on that would make the month-11 forecast reach the target of 2,400, and compare them with marketing's plan.",
                "In the code above, lower retention after the first renewal from 0.92 to 0.88 from month 15 on, and report how much the cohort forecast from origin 14 now errs.",
                "Write the forecast note for a quarterly review in four sentences: the forecast with its range, the target, the gap, and the two inputs that drive the gap.",
            ],
            "build_step": 9,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Decision thresholds",
            "definition": "A decision threshold is the cut-off on a predicted score or metric at which an action is taken, chosen from the costs and benefits of each outcome rather than from a default.",
            "application": "A fraud model's threshold is set where the expected cost of missed fraud equals the cost of manually reviewing a flagged transaction, not at an arbitrary probability of 0.5.",
            "pitfall": "Optimising a threshold for accuracy on an imbalanced problem hides the asymmetry between false positives and false negatives and can make the deployed system useless.",
            "objectives": [
                "Derive the cost-based threshold p* = c / V for acting on a calibrated probability, and the general threshold from a cost matrix.",
                "Choose a threshold on held-out data that maximises profit, as best_threshold does in Step 9 of the build, and compare it with 0.5 and with the most accurate threshold.",
                "Check calibration before using a cost-based threshold, and adapt the rule when the capacity to act is limited.",
            ],
            "sections": [
                {
                    "title": "The expected value of acting",
                    "body": (
                        "A model gives each case a probability p that something costly happens: a transaction is fraud, a member will cancel. Acting costs c on every case acted on, and acting on a case where the event would have happened is worth V. Acting is worthwhile when its expected value is positive:"
                        "\n\n"
                        "    p V − c > 0   ⟺   p > p* = c / V"
                        "\n\n"
                        "For fraud review, c is the cost of one manual review and V the loss a review prevents. Reviewing pays when the expected loss of letting the transaction through, p × L, exceeds the review cost, which is exactly the threshold where the two costs are equal. With reviews at 4 dollars and an average loss of 200, p* = 0.02, far below 0.5."
                        "\n\n"
                        "The general form uses a cost for each of the four outcomes: true positive C_TP, false positive C_FP, false negative C_FN and true negative C_TN. Acting is cheaper in expectation when"
                        "\n\n"
                        "    p > p* = (C_FP − C_TN) / ((C_FP − C_TN) + (C_FN − C_TP))"
                        "\n\n"
                        "For fraud review, C_TP = C_FP = c, C_FN = L and C_TN = 0, which gives c / L again. The formula makes the asymmetry explicit: when a missed case costs fifty times a needless action, the threshold sits near 0.02."
                    ),
                },
                {
                    "title": "Calibration first",
                    "body": (
                        "The rule p > c / V treats the score as a probability. Many models produce scores that rank cases well but are not calibrated: among cases scored 0.2, the event may happen 5% or 40% of the time. A threshold derived from costs is then simply wrong."
                        "\n\n"
                        "Check calibration on held-out data with a reliability table:"
                        "\n\n"
                        "1. Sort the cases by score and cut them into groups, for example ten groups of equal size.\n"
                        "2. In each group, compare the mean score with the observed rate of the event.\n"
                        "3. A calibrated model has the two close in every group; a systematic gap means the scores need correcting."
                        "\n\n"
                        "If the scores are miscalibrated, recalibrate them on held-out data, for example with Platt scaling (a logistic regression on the score) or isotonic regression, or choose the threshold directly by profit on held-out data, which needs no calibration at all."
                        "\n\n"
                        "Ranking metrics such as the area under the ROC curve say how well the model orders cases, and nothing about calibration: multiplying every score by 0.5 leaves the ranking, and so the AUC, unchanged, but halves every probability. In the build, the scores are roughly calibrated: their mean, 0.174, matches the evaluation members' cancellation rate of 0.174."
                    ),
                },
                {
                    "title": "Choosing on held-out data, and capacity",
                    "body": (
                        "When calibration is uncertain, compute the profit or cost of every candidate threshold on held-out data and take the best, as best_threshold does. Two cautions apply. The best threshold on one sample is optimistic for that sample, so confirm it on another; and a profit curve is often flat near its maximum, so a range of thresholds performs almost equally well. In the build the cost-based 0.208 earns 839 dollars and the best evaluated threshold, 0.218, earns 870: close, as they should be for calibrated scores."
                        "\n\n"
                        "Real decisions often face capacity limits: a fraud team can review K transactions a day, a retention team can call K members a week. Then the rule becomes act on the K highest scores, and the effective threshold is the K-th highest score. If that score is above p*, capacity is binding: more cases are worth acting on than can be handled, and the expected value of the last case reviewed, p_K V − c, tells what one more reviewer would earn. If it is below p*, the team should act on fewer cases than it can."
                        "\n\n"
                        "Thresholds also drift. When the base rate, the costs or the model change, recompute p* and re-check calibration; a threshold fixed at launch silently becomes wrong."
                    ),
                },
                {
                    "title": "Why accuracy is the wrong target",
                    "body": (
                        "Accuracy counts every error equally. On an imbalanced problem that makes the trivial rule unbeatable: if 1% of transactions are fraud, approving everything is 99% accurate, and a useful threshold often scores lower, because each review of a legitimate transaction counts as one more error."
                        "\n\n"
                        "The code below shows it on simulated, calibrated scores with a fraud rate of 0.0098. Reviewing nothing and thresholding at 0.5 both cost 392,800 dollars and are 0.9902 accurate. The threshold with the highest accuracy reviews a single transaction. The cost-based threshold reviews 31,532 transactions, its accuracy falls to 0.8458, and its total cost falls to 252,928 dollars."
                        "\n\n"
                        "The same holds in the build. Flagging nobody is right for 0.826 of members, the best accuracy available, and sends no retention offers at all; the cost-based threshold is less accurate and earns 839 dollars."
                        "\n\n"
                        "Report a decision rule by the quantities the business pays for: the cost or profit, the number of actions taken, and the share of events caught (recall) and of actions that were needed (precision). Accuracy, if shown at all, belongs at the bottom."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a fraud review threshold",
                "body": (
                    "A simulated card business reviews flagged transactions manually at 4 dollars a review; an undetected fraud loses 200 dollars on average, and a review is assumed to catch every fraud it sees. The cost-based threshold is p* = 4 / 200 = 0.02. A transaction scored 0.01 has an expected loss of 2 dollars, less than a review; one scored 0.05 has an expected loss of 10 dollars, more than a review."
                    "\n\n"
                    "Take 10,000 transactions containing 100 frauds. Reviewing nothing costs 100 × 200 = 20,000 dollars and is 99% accurate. At the default threshold of 0.5 the model flags 25 transactions, 15 of them fraud: 25 × 4 + 85 × 200 = 17,100 dollars, with accuracy 0.9905. At p* it flags 1,500 transactions containing 80 frauds: 1,500 × 4 + 20 × 200 = 6,000 + 4,000 = 10,000 dollars, half the cost of reviewing nothing, at an accuracy of only 0.856."
                    "\n\n"
                    "The most accurate rule and the cheapest rule are different rules. The business pays in dollars, so it should choose by dollars."
                ),
            },
            "code": {
                "title": "Fraud review thresholds: cost against accuracy on simulated scores",
                "source": _CODE_THRESHOLD,
                "explanation": "With calibrated simulated scores the fraud rate is 0.0098 and p* = 4 / 200 = 0.020. Reviewing nothing, or thresholding at 0.5, costs 392,800 dollars in missed fraud, and the most accurate threshold reviews a single transaction. Reviewing the 31,532 transactions above p* costs 252,928 dollars in all, close to the lowest cost on the grid, 251,400 at 0.0204, although accuracy falls from 0.9902 to 0.8458.",
            },
            "practice": [
                "In Step 9 of the build notebook, double the offer cost to 10 dollars and report p*, the best threshold on the evaluation members and the profit at each.",
                "Split the build's evaluation members into two halves at random with a fixed seed, choose the threshold with best_threshold on one half, and report the profit it earns on the other.",
                "In the code above, multiply every score by 0.5 before thresholding, as a miscalibrated model would, and report the cost at p* and the lowest cost on the grid.",
                "Suppose the team in the code above can review only 10,000 transactions. Which threshold does that imply, what is the total cost, and what would one more review earn?",
            ],
            "build_step": 9,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────
        {
            "title": "Dashboard design for operations",
            "definition": "A business dashboard presents a small set of owned metrics at a stated refresh cadence, with comparisons and definitions that support a recurring decision.",
            "application": "A weekly revenue dashboard pairs each metric with its target, prior period and data freshness timestamp, and links to the query that computes it.",
            "pitfall": "A dashboard that displays dozens of vanity metrics without targets or owners gets viewed once and never drives a decision.",
            "objectives": [
                "Choose the few metrics a recurring decision needs, and give each a target, a prior period, an owner, a definition link and a freshness timestamp.",
                "Separate signal from noise with control limits or intervals instead of day-over-day percentage changes.",
                "Build scorecard rows whose status takes the interval around the KPI into account, as scorecard_row does in Step 10 of the build.",
            ],
            "sections": [
                {
                    "title": "Start from the decision",
                    "body": (
                        "A dashboard is a tool for a recurring decision, and its design starts there: who looks at it, how often, and what they decide. A weekly operations review deciding where to add staff needs different numbers from a monthly finance review deciding on budgets."
                        "\n\n"
                        "A common structure has three layers:"
                        "\n\n"
                        "- One primary metric that summarises success for this audience, such as weekly orders or active subscribers.\n"
                        "- A few driver metrics that explain the primary one: traffic, conversion, average order value, retention.\n"
                        "- Guardrail metrics that must not get worse while the others improve: margin rate, refund rate, delivery time, complaints."
                        "\n\n"
                        "Every metric on the page needs an owner, a written definition and a reason to be there. A dashboard with forty tiles answers no question, because nobody knows which of them matters this week. If a metric has not changed a decision in months, remove it or move it to a reference page."
                        "\n\n"
                        "Fix the refresh cadence to the decision as well. Daily refreshes for a monthly decision invite reactions to noise; a monthly refresh for a daily operation arrives too late."
                    ),
                },
                {
                    "title": "Context on every number",
                    "body": (
                        "A number alone invites the wrong question, such as whether 182,400 is good. Each metric needs its comparisons beside it:"
                        "\n\n"
                        "- the target or plan for the period;\n"
                        "- the prior period, and for seasonal businesses the same period a year earlier;\n"
                        "- the uncertainty or normal range, so a reader can tell a change from noise."
                        "\n\n"
                        "Status labels compress this into one word, and the rule behind the word matters. The build's scorecard_row says ahead only when the whole interval lies above the target, behind when it lies below, and within noise otherwise. For month 11 of the simulated shop, conversion is ahead (0.3035 with an interval entirely above 0.28), ARPU is within noise (29.0184 dollars with an interval containing 30), and subscribers and the margin rate are behind."
                        "\n\n"
                        "Percentages need a stated base. A change of 0.0014 in a rate can be a relative change or a change in percentage points, and a reader will assume whichever one makes the change look larger. Label the column."
                    ),
                },
                {
                    "title": "Signal and noise: control limits",
                    "body": (
                        "Most day-to-day movement in a business metric is noise. A control chart, from statistical process control, separates it from real change. Take a baseline period in which the process is believed stable, compute its mean and standard deviation σ, and draw"
                        "\n\n"
                        "    centre = baseline mean,  limits = mean ± 3σ"
                        "\n\n"
                        "If the values are roughly normal and the process is stable, a point falls outside the limits with probability of about 0.27%, so a point outside is worth investigating. Extensions add run rules, such as several consecutive points on one side of the centre, to catch smaller sustained shifts."
                        "\n\n"
                        "Compare that with the common rule of alerting when a metric moves more than 5% from yesterday. For simulated orders averaging 1,000 a day with Poisson noise, the day-to-day difference alone has a standard deviation of about 45 orders, so moves of 5% happen by chance on many days. In the code below that rule fires on 10 of 56 days, while the control limits flag only day 70, the day a tracking bug lost orders."
                        "\n\n"
                        "Limits need a stable baseline that is recomputed after real changes, and seasonal metrics need limits per weekday or season. The principle stays: show the normal range, and react to what falls outside it."
                    ),
                },
                {
                    "title": "Freshness, definitions and layout",
                    "body": (
                        "Trust in a dashboard is lost faster than it is earned, most often through stale or misunderstood numbers. Three habits protect it:"
                        "\n\n"
                        "- Show freshness: when the data were last loaded and which period they cover. A partial day presented as a full one looks like a collapse.\n"
                        "- Link each metric to its definition and to the query that computes it, with the version, so that a question about a number can be answered in a minute.\n"
                        "- Mark provisional values, such as the latest week when late data are still arriving."
                        "\n\n"
                        "Layout follows reading order. Put the primary metric top left, its drivers next to it and guardrails below. Use line charts for values over time, sorted bars for comparisons between categories, and consistent axes across small multiples, so that panels can be compared at a glance. Avoid dual axes, which let the designer choose how two series appear to relate, and avoid 3D effects."
                        "\n\n"
                        "Use colour sparingly and consistently: one colour for the metric, one highlight for status, and never red and green as the only signal, because a substantial share of readers cannot easily tell them apart. Text labels such as behind or within noise carry the meaning without colour."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one row of a weekly revenue dashboard",
                "body": (
                    "A simulated shop's weekly revenue dashboard shows this week's revenue of 182,400 dollars. The target is 190,000, so revenue is 4.0% below target; the prior week was 176,900, so it rose 3.1%. Read alone, the two comparisons point in opposite directions."
                    "\n\n"
                    "The normal range settles it. Over the previous 12 stable weeks revenue averaged 178,000 dollars with a standard deviation of 5,200, so the control limits are 178,000 ± 3 × 5,200 = [162,400, 193,600]. This week's 182,400 lies inside them: the 3.1% rise is within normal weekly variation and is not evidence of improvement."
                    "\n\n"
                    "The target, however, sits near the upper limit. Reaching 190,000 in a typical week would need a shift in the process itself: more traffic, better conversion or higher order values. So the row's status is behind target, inside the normal range, and the useful comment is that the plan, not this week, is the problem. The row also shows that the data are complete to the end of Sunday and links to the definition of revenue (net of discounts and returns, version 3) and its query."
                ),
            },
            "code": {
                "title": "Control limits against a day-over-day alert on simulated orders",
                "source": _CODE_DASHBOARD,
                "explanation": "The simulated daily orders never change, except on day 70, when a tracking bug drops them to 880. The baseline mean is 999.4 with a standard deviation of 28.9, so the control limits are [912.8, 1086.0]. Alerting on any day-over-day move above 5% fires on 10 of the 56 later days, and only days 70 and 71 relate to the bug; the control limits flag day 70 alone. Both weekly rows are below the target of 7,100 orders.",
            },
            "practice": [
                "In Step 10 of the build notebook, add orders per visit to the scorecard with a target of 0.13 and its member-bootstrap interval, and report its status.",
                "In the code above, compute control limits for weekly totals from weeks 0 to 3, and check whether week 10, which contains the bug, falls outside them.",
                "Sketch a dashboard for the build's subscription shop with one primary metric, three drivers and two guardrails, and give each an owner and a refresh cadence.",
                "Rewrite the status rule of scorecard_row for a KPI where lower is better, such as the cancellation rate, and test it on two examples.",
            ],
            "build_step": 10,
        },
        # ── 11 ────────────────────────────────────────────────────────────────────
        {
            "title": "Communicating with stakeholders",
            "definition": "Stakeholder communication translates an analysis into the decision, the evidence, the uncertainty and the next action in language the audience can act on.",
            "application": "A one-page memo leads with the recommendation, states its expected effect and confidence, and lists the two assumptions that would change the conclusion.",
            "pitfall": "Leading with method and caveats buries the recommendation, while omitting uncertainty invites overconfident commitments the data cannot support.",
            "objectives": [
                "Structure a one-page memo that leads with the recommendation, followed by the evidence, the uncertainty and the next action.",
                "Translate an interval into plain words and round numbers to the precision the data support, as the review at the end of the build does.",
                "Name the assumptions and break-even values that would change a recommendation, and compute them.",
            ],
            "sections": [
                {
                    "title": "Lead with the decision",
                    "body": (
                        "Analysts tend to write in the order they worked: question, data, method, results, and at the end a recommendation. Readers need the reverse. The principle is often called answer first, and Barbara Minto's pyramid principle is a well-known statement of it: start with the main point, then give the arguments that support it, then the evidence behind each argument."
                        "\n\n"
                        "A one-page memo for a decision has a simple shape:"
                        "\n\n"
                        "1. The recommendation, in one sentence a reader could act on.\n"
                        "2. The expected effect, with its range.\n"
                        "3. The two or three pieces of evidence that support it.\n"
                        "4. The assumptions that would change the conclusion, and the risk if they are wrong.\n"
                        "5. The next step, its owner and when the result will be checked."
                        "\n\n"
                        "Methods, data definitions and alternative analyses go in an appendix that the curious can read. That is not hiding the work: a reader who disagrees with the recommendation knows exactly where to look, and a reader who agrees can act without wading through it."
                        "\n\n"
                        "If the analysis does not support any recommendation, say that first too: what was found, why it is inconclusive, and what would settle it."
                    ),
                },
                {
                    "title": "Uncertainty in numbers and words",
                    "body": (
                        "Every estimate in a memo carries uncertainty, and leaving it out invites decisions the data cannot support. State it as a range first, then in words: the offer cut cancellations by about 4 points, plausibly between 2 and 7. Ranges are easier to act on than standard errors or p-values, and they show at once whether the conclusion depends on where in the range the truth lies."
                        "\n\n"
                        "Words for likelihood are read very differently by different people, so attach numbers to them when the decision is close: likely means little, while a 95% chance that the offer pays is clear."
                        "\n\n"
                        "Round to the precision the uncertainty supports. An ARPU of 29.0184 dollars with an interval of [27.98, 30.20] supports about 29 dollars, perhaps 29.0; the extra digits suggest a precision that does not exist and make the number harder to remember. A rule of thumb is to keep one or two significant digits of the interval's half-width: a half-width of 1.1 dollars supports whole dollars or one decimal."
                        "\n\n"
                        "Avoid technical words used loosely. Significant means statistically significant to analysts and important to everyone else; say which, or say the range instead."
                    ),
                },
                {
                    "title": "Assumptions and break-even points",
                    "body": (
                        "A recommendation rests on assumptions, and the reader needs to know which ones could reverse it. The sharpest way to say this is a break-even value: the level an uncertain quantity would have to reach for the decision to change."
                        "\n\n"
                        "Break-even values turn arguments about assumptions into checks. In the code below a retention offer pays if it cuts cancellations by more than 5 / 200 = 0.025, and 0.948 of the bootstrap replicates exceed that: the memo can say the offer most likely pays, and would not pay if its effect were below 2.5 points. In the build's monthly review, the recommendation against social acquisition would change if its CAC fell below about 44 dollars, the lower end of its LTV interval."
                        "\n\n"
                        "For each recommendation, list the two assumptions that matter most and test each one: how far can it move before the decision flips? An assumption with a break-even value far from its plausible range can be stated briefly. One with a break-even value inside its plausible range is the real risk, and is usually the case for a pilot or an experiment before the full commitment."
                        "\n\n"
                        "Writing the break-even values down also makes the decision reviewable later, because everyone can see which assumption failed."
                    ),
                },
                {
                    "title": "Audience and format",
                    "body": (
                        "The same analysis needs different versions for different readers:"
                        "\n\n"
                        "- Executives need the decision, its effect on the business and the risk, in a few sentences and one chart.\n"
                        "- Operating teams need what to do, when, for whom, and how success will be measured.\n"
                        "- Analysts and finance need the definitions, the data, the method and the sensitivity checks, so they can reproduce and challenge the numbers."
                        "\n\n"
                        "Use the KPI dictionary's definitions and names in every version, so that the memo's numbers match the dashboard's. A memo whose ARPU differs from the dashboard's because it uses a different population loses the room in the first minute."
                        "\n\n"
                        "Choose the single chart that carries the recommendation, such as the gap between LTV and CAC by channel with intervals, and put everything else in the appendix. Title the chart with its message rather than its contents: social members cost more than they return, not LTV and CAC by channel."
                        "\n\n"
                        "Finally, share important conclusions with the people affected before the meeting. A recommendation that surprises its owners in front of their manager meets resistance that has nothing to do with the evidence."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a memo on a price rise",
                "body": (
                    "A simulated subscription earns a contribution of 9 dollars a month per member and loses 8% of members a month, so LTV = 9 / 0.08 = 112.5 dollars. The team proposes raising the fee by 2 dollars, all of which adds to the contribution, making it 11 dollars. A pilot suggests churn would rise to 9% a month, with an interval of 8.4% to 9.9%."
                    "\n\n"
                    "At 9% churn the LTV becomes 11 / 0.09 = 122.2 dollars, 8.6% more. At the ends of the interval it is 11 / 0.084 = 131.0 and 11 / 0.099 = 111.1. The break-even churn is 11 / 112.5 = 9.78%: above it, the higher price loses value."
                    "\n\n"
                    "The memo leads with the decision. Raise the fee by 2 dollars: expected lifetime value per member rises from 112.5 to about 122 dollars, plausibly 111 to 131. Only the top of the pilot's churn range, above 9.8% a month, would make the change lose money. Assumptions: the pilot's members respond like the whole base, and add-on spending does not fall. Next step: roll out to new members first and check monthly churn against 9.8% after two months."
                ),
            },
            "code": {
                "title": "From a bootstrap interval to a memo sentence",
                "source": _CODE_COMMUNICATE,
                "explanation": "The simulated pilot cut 30-day cancellations from 0.1950 to 0.1510, a reduction of 0.0440 with a 95% interval of [0.0215, 0.0680]. At 5 dollars an offer and 200 dollars per member kept, the profit is 3,800 dollars per 1,000 offers, with an interval from a loss of 700 to a gain of 8,600. The break-even reduction is 0.0250 and 0.948 of the replicates exceed it, which the memo sentence turns into rounded words.",
            },
            "practice": [
                "Using the monthly review at the end of the build notebook, write a three-sentence memo on the referral channel: the recommendation, the evidence with its interval, and what would change the conclusion.",
                "Rewrite the memo sentence printed by the code above for finance analysts, keeping the interval, the break-even reduction and the assumptions about cost and value.",
                "In the code above, reduce the pilot to 500 members per group and report how the interval and the memo sentence must change.",
                "In Step 8 of the build notebook, decide how many digits each of the three month-11 KPIs deserves from the width of its interval, and rewrite the printed lines accordingly.",
            ],
            "build_step": 8,
        },
        # ── 12 ────────────────────────────────────────────────────────────────────
        {
            "title": "Limitations of business data",
            "definition": "Business data are collected for operations rather than analysis, so they carry selection, measurement and definition problems that limit what any model can conclude.",
            "application": "Sales records cover only customers who converted, so estimating demand from them ignores everyone who visited and left without a trace.",
            "pitfall": "Treating an operational system's fields as unbiased measurements ignores that cancellation reasons are optional, statuses change over time and missing values often mean a process step did not happen.",
            "objectives": [
                "List what an operational event log does not record, as the simulator of Step 1 of the build makes explicit, and say which conclusions each gap limits.",
                "Recognise selection, censoring, measurement and definition problems in business data, with an example of each.",
                "Estimate demand from sales when stockouts censor it, and compare the estimate with the naive averages.",
            ],
            "sections": [
                {
                    "title": "Data made to run a business",
                    "body": (
                        "Operational systems record what the business needs to operate, not what an analyst needs to understand it. An order system stores orders, a billing system payments, a support tool tickets. Four consequences follow."
                        "\n\n"
                        "- Things that did not happen leave no trace. A visitor who left without signing up, a customer who did not open an email or a product that was out of stock produces no row.\n"
                        "- Current state overwrites history. An order's status field says delivered today; that it was delayed twice may survive only in a log table, if at all.\n"
                        "- Optional fields are filled selectively. A cancellation reason entered by 30% of cancellers describes those who chose to answer.\n"
                        "- Fields change meaning. A status code reused for a new process, or a field that switched from gross to net amounts, makes two periods incomparable."
                        "\n\n"
                        "In the build's simulator these gaps are visible because the truth is kept in separate columns: the true churn probabilities, lifetimes and propensities are in the users table, and the event log, like a real one, holds only the events. Real data have no such columns, which is why every conclusion must be stated in terms of what was recorded."
                    ),
                },
                {
                    "title": "Selection and censoring",
                    "body": (
                        "Selection decides who is in the data. Sales records contain customers who bought; a membership log contains members; a survey contains those who answered. Conclusions about everyone else, such as total demand, the market or non-customers' preferences, cannot come from these data without assumptions."
                        "\n\n"
                        "Censoring hides part of a value that is known to be at least something. Two forms are common in business data:"
                        "\n\n"
                        "- Stockouts censor demand: on a day the shelf runs out, sales equal the stock, and demand was at least that.\n"
                        "- The end of the data censors durations: a customer still subscribed when the data were extracted has a lifetime of at least their tenure so far."
                        "\n\n"
                        "Both bias simple averages downwards, and the obvious fix of dropping the censored cases makes it worse. In the code below the days that did not sell out are mostly the days of low demand, so averaging them gives 36.83 against a true mean demand of 40.01. Methods that use the censored cases as lower bounds, such as censored likelihoods or the cohort masks of the build's retention matrix, recover most of the truth."
                    ),
                },
                {
                    "title": "Measurement and definition drift",
                    "body": (
                        "Even the events that are recorded are measured imperfectly, and the imperfections change over time:"
                        "\n\n"
                        "- Tracking changes: a new app version stops sending an event, a consent banner blocks analytics for some users, or a website redesign renames a page. A drop that starts on a release date is usually a measurement change.\n"
                        "- Non-human and test traffic: bots, monitoring scripts and internal test accounts inflate visits and deflate conversion.\n"
                        "- Duplicates: retries after a timeout write the same payment twice unless the system deduplicates by an identifier.\n"
                        "- Time: time zones, daylight saving changes and late-arriving events move activity between days.\n"
                        "- Missing values with a meaning: an empty delivery date often means not delivered yet, and an empty discount field means no discount; filling them with an average invents data."
                        "\n\n"
                        "These problems show up as sudden steps, impossible values or totals that disagree with another system. Monitor the volume of each event type over time, keep a log of tracking and product releases next to the dashboards, and treat a step change as a measurement question before treating it as a business one."
                    ),
                },
                {
                    "title": "Working with imperfect data",
                    "body": (
                        "Imperfect data still support decisions if their limits are known and stated. Five habits make that possible:"
                        "\n\n"
                        "- Reconcile with an independent source. Revenue from the event log should match the finance ledger within a known tolerance, and a gap is a finding in itself.\n"
                        "- Document known gaps next to the KPI definitions: which periods, platforms or events are incomplete.\n"
                        "- Keep history. Snapshot tables or change logs of statuses let questions about the past be answered later.\n"
                        "- Test methods on simulated data with the same flaws, as the build does: if a method cannot recover a known truth from a simulated log with censoring and noise, it will not recover the unknown truth from a real one.\n"
                        "- Run sensitivity analyses. When a conclusion depends on an assumption about missing data, compute it under the plausible alternatives and report the range."
                        "\n\n"
                        "Finally, collect the data you lack when the decision is worth it: log page views without signup, ask for cancellation reasons in a structured form, record stock levels next to sales. The cheapest improvement to an analysis is often a new event, recorded from tomorrow."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a week of censored demand",
                "body": (
                    "A simulated shop stocks 50 units of a product each day. Over one week customers want 50, 38, 61, 45, 70, 42 and 55 units, a mean demand of 51.57 a day, but the shop can sell at most 50, so the sales table records 50, 38, 50, 45, 50, 42 and 50."
                    "\n\n"
                    "The mean of recorded sales is 46.43, 10% below true demand. The 36 units wanted but not sold, 9.97% of demand, appear nowhere. The product sold out on 4 of 7 days, and those days carry the highest demand. Averaging only the 3 days that did not sell out gives 41.67, even further from the truth than the plain average, because it keeps only the quiet days."
                    "\n\n"
                    "A demand planner who orders stock from the recorded sales will order about 46 units a day and sell out even more often, which lowers recorded sales further: the error feeds itself. The fix is to record the sold-out days as censored, meaning demand was at least 50 on those days, and to estimate demand with a method that uses that information, as the code below does with a censored Poisson likelihood."
                ),
            },
            "code": {
                "title": "Estimating demand when stockouts censor sales",
                "source": _CODE_LIMITS,
                "explanation": "True mean demand in the simulated shop is 40.01 units a day, but the product sells out on 173 of 365 days. The mean of recorded sales, 36.51, understates demand, and averaging only the days that did not sell out is no better (36.83), because those are mostly low-demand days. Treating each sold-out day as demand of at least the stock in a Poisson likelihood recovers 40.20. The 1,275 units wanted but not sold, 8.7% of demand, never appear in the sales table.",
            },
            "practice": [
                "In Step 1 of the build notebook, list the columns of users that an analyst would never see and, for each, the estimate in a later step that it lets you check.",
                "Modify simulate_shop in Step 1 of the build so that, from day 200, 30% of visits are not logged, and report which KPIs of Step 2 change and by how much.",
                "In the code above, raise the stock on supply-problem days from 30 to 38 units, and report the naive and censored estimates of demand.",
                "Name three fields in a system you know whose missing values mean that something did not happen rather than that it is unknown.",
            ],
            "build_step": 1,
        },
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
    "from_scratch": {
        "title": "Build a KPI and cohort engine",
        "summary": (
            "You build, one NumPy and pandas function at a time, the engine behind a monthly business review of a simulated subscription shop: an event-log simulator with known truth, KPI definitions computed from raw events, a price-volume-mix bridge, ordered funnels with a conversion window, a cohort retention matrix, churn hazards with lifetime value and payback, RFM segments, member-level bootstrap intervals, a cohort forecast, a cost-based decision threshold and a KPI scorecard, all run together on a fresh simulated year at the end."
            "\n\n"
            "Writing each piece yourself shows where business numbers go wrong: an off-by-one window, a zero where a cohort has not been observed, a funnel that stops at the first visit, a lifetime value built on twelve months, an interval that resamples visits instead of customers. Because the data are simulated, every estimate is checked against the truth. You need pandas group-by and filtering, NumPy arrays, and the lessons on KPIs, cohorts, funnels and unit economics."
        ),
        "notebook": {
            "path": "business-analytics/build_from_scratch.ipynb",
            "title": "Build it from scratch: a KPI and cohort engine",
            "description": "A guided NumPy and pandas notebook in ten steps with 25 functions to write, each checked against a hidden reference on a simulated subscription shop with known truth: simulator pieces, KPIs, margin and a price-volume-mix bridge, ordered funnels, cohort retention, LTV and payback, RFM segments, member bootstrap intervals with a coverage check, a cohort forecast, a cost-based threshold and a scorecard, ending with a monthly review of a fresh simulated year.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Simulate an event log with known truth",
                "goal": "Write the two random pieces of the simulator, a geometric lifetime by inverse CDF and the depth a session reaches in the funnel, and generate a year of events for 4,000 simulated members whose true parameters are kept aside.",
                "you_write": [
                    "geometric_lifetime(churn, u)",
                    "funnel_depth(pass_probs, u)",
                ],
                "check": "100,000 lifetimes with churn 0.2 have mean 4.992 (theory 5); sessions reach the purchase step with share 0.0870 (theory 0.0866); seed 1 yields 104,883 events, including 38,444 visits and 4,709 purchases.",
            },
            {
                "title": "KPI definitions: active users, conversion and ARPU",
                "goal": "Compute KPIs from raw events with an explicit population and a half-open window, and see how far three definitions of an active user disagree.",
                "you_write": [
                    "active_users(events, start, end, kinds=(\"visit\",))",
                    "conversion_rate(events, start, end)",
                    "arpu(events, start, end, kinds=(\"visit\",))",
                ],
                "check": "In month 11 the shop has 2,191 subscribers, 1,819 visitors and 2,358 users with any event; conversion is 0.303 and ARPU is 29.018 dollars per subscriber against 29.936 per visitor.",
            },
            {
                "title": "Revenue, margin and mix",
                "goal": "Summarise revenue, direct cost and margin per period, and split a change in add-on revenue into volume, mix and price effects that add up exactly.",
                "you_write": [
                    "margin_summary(events, start, end)",
                    "price_volume_mix(q0, p0, q1, p1)",
                ],
                "check": "Revenue keeps growing (48,487.29 to 50,258.56 dollars in month 8) while the margin rate falls from 0.411 to 0.373; from month 7 to month 9 add-on revenue falls by 996.12 dollars: volume +4,902.31, mix −2,872.49, price −3,025.93.",
            },
            {
                "title": "Ordered funnels with a conversion window",
                "goal": "Count users through visit, view item, add to cart, checkout and purchase in order, from every entry and within a conversion window, and find the weakest step.",
                "you_write": [
                    "ordered_funnel(events, steps, entry_start, entry_end, window)",
                    "funnel_rates(counts)",
                ],
                "check": "Of 1,135 users entering in days 180-209, 254 buy the same day (0.224), 281 within 3 days and 361 within 14 (0.318); view item to add to cart is the weakest step at 0.462 to 0.507.",
            },
            {
                "title": "The cohort retention matrix",
                "goal": "Count distinct active members by signup cohort and age, mask every cell a cohort has not been observed in, pool cohorts by size, and test the onboarding change at equal age.",
                "you_write": [
                    "cohort_matrix(users, cohorts, ages, n_periods)",
                    "retention_matrix(counts, sizes, last_age)",
                    "pooled_retention(counts, sizes, last_age)",
                ],
                "check": "Pooled subscription retention is 0.799 at age 1 and 0.418 at age 6, where zeros instead of NaN would give 0.209; cohorts after the onboarding change renew 0.824 of the time at the first renewal against 0.775, with similar month-to-month retention afterwards.",
            },
            {
                "title": "Churn, lifetime value and payback",
                "goal": "Turn survival curves into hazards, extend them with a constant tail hazard, and compute each channel's lifetime value, LTV/CAC and payback month against the simulator's true values.",
                "you_write": [
                    "hazards(survival)",
                    "lifetime_value(margin, survival, discount=0.0)",
                    "payback_month(margin, survival, cac)",
                ],
                "check": "At 10.86 dollars of margin per subscriber-month, search has LTV 98.3 (true 106.8) and payback in month 17 (true 16), social 45.2 against a CAC of 60 (never pays back), referral 156.4 (true 156.0) with payback in month 2.",
            },
            {
                "title": "Customer segmentation with RFM scores",
                "goal": "Compute recency, frequency and monetary value per buyer, turn them into tie-aware rank scores, name four segments, and measure their stability across the two halves of the year.",
                "you_write": [
                    "rfm_table(events, as_of)",
                    "rank_scores(values, k=4, higher_is_better=True)",
                    "assign_segments(f_score, m_score, k=4)",
                ],
                "check": "1,769 buyers, 819 of them with one order; 562 high-value occasional customers order 1.31 times at 49.01 dollars with a true basket size of 1.28; 0.442 of the 312 customers who bought in both halves keep their segment, against 0.256 by chance.",
            },
            {
                "title": "Bootstrap uncertainty on KPIs",
                "goal": "Put percentile intervals on ratio KPIs by resampling members, and show by simulation why treating visits as independent understates the uncertainty.",
                "you_write": [
                    "user_bootstrap(numerator, denominator, n_boot=1000, seed=0)",
                    "percentile_interval(replicates, confidence=0.95)",
                ],
                "check": "Month-11 ARPU is 29.0184 dollars with interval [27.9776, 30.2004]; over twelve months the member bootstrap's standard error is 1.51 times the binomial one, and across 100 simulated shops member intervals cover the truth 0.97 of the time against 0.88.",
            },
            {
                "title": "Forecasts, targets and decision thresholds",
                "goal": "Forecast subscribers from cohorts and planned signups and backtest it against trend extrapolation, then choose a retention-offer threshold from costs on churn scores from a logistic regression.",
                "you_write": [
                    "cohort_forecast(alive_by_age, survival, new_signups)",
                    "best_threshold(scores, churned, offer_cost, saved_value)",
                ],
                "check": "From month 8 the cohort forecast misses months 9-11 by −0.1%, −0.8% and −2.2%, the trend by 3.1%, 6.4% and 9.8%; the threshold p* = 0.208 earns 839 dollars and the best, 0.218, earns 870, while 0.5 sends no offers.",
            },
            {
                "title": "A KPI scorecard",
                "goal": "Build dashboard rows with value, relative change, target and a status that says ahead, behind or within noise from the KPI's interval.",
                "you_write": [
                    "scorecard_row(name, value, previous, target, interval)",
                ],
                "check": "For month 11, subscribers (2,191 against 2,400) and the margin rate (0.3733 against 0.40) are behind, conversion is ahead (0.3035 against 0.28) and ARPU is within noise (29.0184 against 30).",
            },
        ],
        "outcome": "A KPI and cohort engine that, run on a fresh simulated year, finds the same weakest funnel step and the same first-renewal lift from the onboarding change, and estimates the search, social and referral LTVs at 110.6, 51.2 and 120.6 dollars against true values of 105.7, 45.8 and 156.7. On seed 1 its cohort forecast came within 2.2% three months ahead, and its member-bootstrap intervals covered the truth in 97 of 100 simulated shops.",
    },
}
