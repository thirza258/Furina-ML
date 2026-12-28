"""Course 12: Introduction to Exploratory Data Analysis.

See ``datascience.academy.ml_courses`` for the detailed lesson format and the
``from_scratch`` build. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_MINDSET = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(1)
n_rows, n_columns = 200, 40
outcome = rng.normal(size=n_rows)
columns = rng.normal(size=(n_rows, n_columns))      # 40 columns with no link to the outcome
p = np.array([stats.pearsonr(columns[:, j], outcome).pvalue for j in range(n_columns)])
print(f"one dataset: {np.sum(p < 0.05)} of {n_columns} pure-noise columns have p < 0.05; smallest p = {p.min():.4f}")
print(f"Bonferroni threshold 0.05/{n_columns} = {0.05 / n_columns:.5f}: {np.sum(p < 0.05 / n_columns)} pass it")

# Repeat the whole fishing trip on 500 fresh datasets
false_findings, at_least_one = [], 0
for _ in range(500):
    y = rng.normal(size=n_rows)
    X = rng.normal(size=(n_rows, n_columns))
    r = np.corrcoef(X.T, y)[-1, :-1]                     # correlation of each column with y
    t = r * np.sqrt((n_rows - 2) / (1 - r ** 2))
    p = 2 * stats.t.sf(np.abs(t), n_rows - 2)           # the same p-value pearsonr reports
    false_findings.append(np.sum(p < 0.05))
    at_least_one += np.any(p < 0.05)
print(f"500 datasets: {np.mean(false_findings):.2f} false findings on average, at least one in {at_least_one / 500:.1%}")
print(f"theory: {n_columns * 0.05:.1f} on average, at least one with probability {1 - 0.95 ** n_columns:.1%}")
'''

_CODE_SUMMARIES = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
income = pd.Series(np.round(np.exp(rng.normal(10.3, 0.8, 1000)), -2))   # right-skewed, like incomes
income[rng.choice(1000, 60, replace=False)] = np.nan                    # 60 people did not answer
x = income.dropna()
five = x.quantile([0, 0.25, 0.5, 0.75, 1.0]).round()
print("five-number summary:", ", ".join(f"{v:,.0f}" for v in five), f"| missing {income.isna().sum()} of {len(income)}")
mean, sd, median = x.mean(), x.std(), x.median()
print(f"mean {mean:,.0f}, median {median:,.0f}, std {sd:,.0f}, IQR {five[0.75] - five[0.25]:,.0f}")
print(f"below the mean: {(x < mean).mean():.1%}; mean - 1 std = {mean - sd:,.0f}, mean + 1 std = {mean + sd:,.0f}")
for centre, name in ((mean, "mean"), (median, "median")):
    near = ((x > 0.8 * centre) & (x < 1.2 * centre)).mean()
    print(f"within 20% of the {name}: {near:.1%} of incomes")
'''

_CODE_SHAPES = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(6)
times = np.concatenate([rng.normal(28, 5, 180), rng.normal(55, 9, 420)])   # express and standard
for bins in (5, 10, 20):
    counts, edges = np.histogram(times, bins)
    print(f"{bins:>2} bins of {edges[1] - edges[0]:4.1f} min: {counts.tolist()}")

# Small samples: 20 draws from a clearly skewed distribution (lognormal, skewness about 1.75)
not_rejected = 0
for _ in range(2000):
    sample = rng.lognormal(0, 0.5, 20)
    not_rejected += stats.shapiro(sample).pvalue >= 0.05
print(f"n=20 lognormal samples that Shapiro-Wilk does not reject as normal: {not_rejected / 2000:.1%}")
sk20 = [stats.skew(rng.normal(size=20), bias=False) for _ in range(2000)]
print(f"skewness of n=20 samples from a symmetric normal, middle 90%: {np.percentile(sk20, 5):.2f} to {np.percentile(sk20, 95):.2f}")
'''

_CODE_BIVARIATE = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(8)
channel = rng.choice(["app", "web", "phone"], 900, p=[0.6, 0.3, 0.1])
p_express = pd.Series(channel).map({"app": 0.35, "web": 0.25, "phone": 0.08}).to_numpy()
df = pd.DataFrame({"channel": channel, "express": np.where(rng.random(900) < p_express, "yes", "no")})
print(pd.crosstab(df["channel"], df["express"], margins=True))
print((pd.crosstab(df["channel"], df["express"], normalize="index") * 100).round(1))

# A strong pattern that is not causal: hot days raise both ice-cream sales and swimming incidents
temp = rng.uniform(5, 32, 365)
ice_cream = 20 * temp + rng.normal(0, 60, 365)
incidents = 0.3 * temp + rng.normal(0, 1.5, 365)
print(f"ice cream ~ incidents, all days: r = {np.corrcoef(ice_cream, incidents)[0, 1]:.2f}")
# Remove the part of each that temperature predicts, then correlate what is left
resid_ice = ice_cream - np.polyval(np.polyfit(temp, ice_cream, 1), temp)
resid_inc = incidents - np.polyval(np.polyfit(temp, incidents, 1), temp)
print(f"after removing temperature from both: r = {np.corrcoef(resid_ice, resid_inc)[0, 1]:.2f}")
'''

_CODE_CORRELATION = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(11)
x = np.linspace(-3, 3, 201)
y = x ** 2 + rng.normal(0, 1, 201)                       # a strong U-shape
print(f"U-shape:     pearson {stats.pearsonr(x, y)[0]:6.3f}  spearman {stats.spearmanr(x, y)[0]:6.3f}")
bins = np.digitize(x, [-1.8, -0.6, 0.6, 1.8])
print("  mean y in five x-bins:", [round(float(y[bins == b].mean()), 2) for b in range(5)])

a, b = rng.normal(size=30), rng.normal(size=30)          # two unrelated variables
print(f"unrelated:   pearson {stats.pearsonr(a, b)[0]:6.3f}  spearman {stats.spearmanr(a, b)[0]:6.3f}")
a2, b2 = np.append(a, 10), np.append(b, 10)              # one extreme point added
print(f"+ 1 outlier: pearson {stats.pearsonr(a2, b2)[0]:6.3f}  spearman {stats.spearmanr(a2, b2)[0]:6.3f}")

u = rng.uniform(0, 5, 200)
v = np.exp(u) + rng.normal(0, 1, 200)                    # monotone but curved
print(f"exp curve:   pearson {stats.pearsonr(u, v)[0]:6.3f}  spearman {stats.spearmanr(u, v)[0]:6.3f}")
'''

_CODE_GROUPED = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(21)
rows = []
for warehouse, shift, n in [("North", "day", 200), ("North", "night", 80), ("East", "day", 100), ("East", "night", 4)]:
    true_mean = 50 + 5 * (shift == "night")              # night is slower everywhere; warehouses are equal
    rows += [(warehouse, shift, t) for t in rng.normal(true_mean, 12, n)]
df = pd.DataFrame(rows, columns=["warehouse", "shift", "minutes"])
table = df.groupby(["warehouse", "shift"])["minutes"].agg(["count", "mean", "median", "std"])
table["se"] = table["std"] / np.sqrt(table["count"])
print(table.round(2))

# How far does a group mean move between samples, when the true mean is 55 and sd 12?
for n in (4, 80):
    means = rng.normal(55, 12, (10_000, n)).mean(axis=1)
    print(f"n = {n:>2}: middle 90% of group means {np.percentile(means, 5):.1f} to {np.percentile(means, 95):.1f}")
'''

_CODE_MISSINGNESS = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(4)
n = 1000
minutes = rng.normal(45, 12, n)
rating = np.clip(np.round(5 - (minutes - 45) / 12 + rng.normal(0, 0.5, n)), 1, 5)
df = pd.DataFrame({"source": rng.choice(["A", "B"], n, p=[0.7, 0.3]), "minutes": minutes,
                   "vehicle": rng.choice(["van", "car"], n), "tenure": rng.integers(1, 96, n).astype(float),
                   "rating": rating})
df.loc[df["source"] == "B", ["vehicle", "tenure"]] = np.nan                 # system B never recorded them
df.loc[rng.random(n) < np.where(minutes > 60, 0.5, 0.1), "rating"] = np.nan  # slow deliveries rated less often

patterns = df.isna().apply(lambda row: "+".join(row.index[row]) or "(none)", axis=1).value_counts()
print(patterns.to_string())
print("share missing by source:", df.groupby("source")["vehicle"].apply(lambda s: s.isna().mean()).round(3).to_dict())
rated = df["rating"].notna()
print(f"mean minutes: rated {df.loc[rated, 'minutes'].mean():.1f}, not rated {df.loc[~rated, 'minutes'].mean():.1f}")
print(f"mean rating: all 1000 (known only in a simulation) {rating.mean():.3f}, observed {df['rating'].mean():.3f}")
filled = df["rating"].fillna(df["rating"].mean())
print(f"std of rating: observed {df['rating'].std():.3f}, after mean imputation {filled.std():.3f}")
'''

_CODE_OUTLIERS = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(9)
km = np.round(np.exp(rng.normal(1.6, 0.45, 300)), 1)
minutes = np.round(36 + 2.2 * km + rng.normal(0, 5, 300))
km[[10, 20]], minutes[[10, 20]] = [38.5, 44.2], [124, 136]   # two genuine long trips
minutes[[30, 40, 50]] = 999                                  # a fault code
df = pd.DataFrame({"km": km, "minutes": minutes})
q1, q3 = df["minutes"].quantile([0.25, 0.75])
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
median = df["minutes"].median()
df["mod_z"] = 0.6745 * (df["minutes"] - median) / (df["minutes"] - median).abs().median()
flagged = df[(df["minutes"] < low) | (df["minutes"] > high) | (df["mod_z"].abs() > 3.5)].copy()

# Trace each flag: does distance explain the time? Fit on the unflagged rows only.
ok = df.drop(flagged.index)
slope, intercept = np.polyfit(ok["km"], ok["minutes"], 1)
flagged["expected"] = (intercept + slope * flagged["km"]).round(1)
print(f"fences [{low:.1f}, {high:.1f}]; fit: minutes = {intercept:.1f} + {slope:.2f} * km")
print(flagged.round(2).to_string())

for pct in (0.99, 0.95):                                     # winsorising: cap at a percentile
    cap = df["minutes"].quantile(pct)
    print(f"cap at the {pct * 100:.0f}th percentile ({cap:.2f}): 136 -> {min(136, cap):.2f}, 999 -> {min(999, cap):.2f}")
'''

_CODE_REPORT = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(2)
df = pd.DataFrame({"order_id": np.arange(1, 401), "country": "UK",
                   "warehouse": rng.choice(["North", "South", "East"], 400, p=[0.5, 0.3, 0.2]),
                   "minutes": np.round(rng.normal(48, 12, 400)),
                   "value": np.round(np.exp(rng.normal(3.6, 0.6, 400)), 2)})
df.loc[rng.choice(400, 30, replace=False), "value"] = np.nan
df = pd.concat([df, df.iloc[[5, 6]]], ignore_index=True)          # two records loaded twice

report = ["1. DATA QUALITY"]
report.append(f"   {len(df)} rows; {df.duplicated().sum()} exact duplicate rows (order_id repeated)")
report += [f"   {c}: constant ({df[c].iloc[0]})" for c in df if df[c].nunique() == 1]
report += [f"   {c}: {df[c].isna().mean():.1%} missing" for c in df if df[c].isna().any()]
df = df.drop_duplicates()
report.append(f"   decision: dropped duplicates, {len(df)} rows remain")
report.append("2. PROFILES (median [IQR])")
for c in ["minutes", "value"]:
    q = df[c].quantile([0.25, 0.5, 0.75])
    report.append(f"   {c}: {q[0.5]:.1f} [{q[0.25]:.1f} to {q[0.75]:.1f}], skewness {df[c].skew():.2f}")
report.append("3. RELATIONSHIPS")
g = df.groupby("warehouse")["minutes"].agg(["count", "mean", "std"])
report += [f"   {w}: mean {r['mean']:.1f} min (n {r['count']:.0f}, se {r['std'] / np.sqrt(r['count']):.1f})" for w, r in g.iterrows()]
report.append("4. OPEN QUESTION")
report.append(f"   value is right-skewed and {df['value'].isna().sum()} values are missing: are they missing at random? Ask the source.")
print("\\n".join(report))
'''

_CODE_QUESTION = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(10)
trials, same_data, holdout = 1000, 0, 0
for _ in range(trials):
    sales = rng.normal(100, 20, (6, 60))            # 6 regions, 60 orders each, no real difference
    explore, confirm = sales[:, :30], sales[:, 30:]  # split before looking
    means = explore.mean(axis=1)
    hi, lo = np.argmax(means), np.argmin(means)      # the pair that catches the eye
    same_data += stats.ttest_ind(explore[hi], explore[lo]).pvalue < 0.05
    holdout += stats.ttest_ind(confirm[hi], confirm[lo]).pvalue < 0.05
print(f"'highest vs lowest region' tested on the data that chose it: p < 0.05 in {same_data / trials:.1%} of {trials} trials")
print(f"the same question tested on the held-out half:              p < 0.05 in {holdout / trials:.1%}")

# With a real difference of 10 (region 0 is better), the held-out test still finds it
found = 0
for _ in range(trials):
    sales = rng.normal(100, 20, (6, 60))
    sales[0] += 10
    explore, confirm = sales[:, :30], sales[:, 30:]
    hi, lo = np.argmax(explore.mean(axis=1)), np.argmin(explore.mean(axis=1))
    found += hi == 0 and stats.ttest_ind(confirm[hi], confirm[lo], alternative="greater").pvalue < 0.05
print(f"real effect of 10: exploration picks region 0 and the held-out test confirms it in {found / trials:.1%}")
'''

SPEC = {
    "number": 12,
    "id": 'introduction-to-eda',
    "title": 'Introduction to Exploratory Data Analysis',
    "level": 'Fundamental',
    "track": 'Statistics',
    "description": 'Exploratory data analysis is the disciplined first pass over a dataset: describing variables, looking for structure and anomalies, and turning observations into questions that can be tested. This course builds both the habits and the reporting format.',
    "prerequisites": [
        'Statistics Fundamentals or equivalent.',
        'Data Visualization Fundamentals or equivalent.',
        'pandas Fundamentals or equivalent.',
    ],
    "prerequisite_courses": [
        'statistics-fundamentals',
        'data-visualization-fundamentals',
        'pandas-fundamentals',
    ],
    "outcomes": [
        'Profile variables and relationships systematically before modelling',
        'Interpret distribution shape without over-reading binning artefacts',
        'Investigate missingness and outliers as evidence rather than inconvenience',
        'Convert exploratory findings into a precise, testable question',
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'The EDA mindset',
            "definition": 'Exploratory data analysis is an open-ended, iterative search for structure, anomalies and surprises that precedes and informs formal modelling.',
            "application": 'Exploring before choosing a model exposes coding errors, impossible values and subgroups that change the question.',
            "pitfall": 'Running a formal test on every variable without a question inflates false positives and calls noise a finding.',
            "objectives": [
                'Describe exploratory analysis as a loop of looking, questioning, checking and recording, and say how it differs from confirmatory analysis.',
                'Run a first pass over a raw table that checks types, identifiers, ranges, missing values and impossible values before any modelling, as Step 1 of the build does.',
                'Compute how many false findings untargeted significance tests produce, and explain why exploration ends in questions rather than conclusions.',
            ],
            "sections": [
                {
                    "title": 'Exploring and confirming are different jobs',
                    "body": (
                        'John Tukey, whose 1977 book Exploratory Data Analysis gave the approach its name, separated two activities that are easy to blur. Exploratory analysis looks at data with an open mind to find structure, problems and ideas. Confirmatory analysis tests a question that was fixed before the data were examined, with a method chosen in advance. Both are necessary, and they need different rules.'
                        '\n\n'
                        'Exploration is allowed to be flexible: try another chart, split by another variable, zoom in, change the bins. That flexibility is its strength, and it is also why its results are not evidence in the formal sense. After enough looks, some pattern always appears, so a pattern found by searching has to be checked on data that played no part in the search.'
                        '\n\n'
                        'In practice exploration is a loop rather than a list:'
                        '\n\n'
                        '1. Look at the data, starting with raw records and simple summaries.'
                        '\n'
                        '2. Notice something and write it down as a question.'
                        '\n'
                        '3. Check it with a different view or a related variable.'
                        '\n'
                        '4. Record what you found, what you decided and what remains open, then look again.'
                    ),
                },
                {
                    "title": 'A first pass that catches problems early',
                    "body": (
                        'The first pass over a new table is cheap and catches the problems that would otherwise surface weeks later in a model. Run it before forming any opinion about the subject matter, and in roughly this order, because each check makes the next one meaningful:'
                        '\n\n'
                        '- Shape: how many rows and columns, and does that match what the source says it should be?'
                        '\n'
                        '- Raw records: read the first rows and a random sample of rows as text.'
                        '\n'
                        '- Types: which columns are numbers, categories, dates, identifiers or free text? A column of order numbers is not a quantity.'
                        '\n'
                        '- Ranges: minimum and maximum of every numeric column, compared with what is physically possible.'
                        '\n'
                        '- Missing values: how many per column, and in which rows.'
                        '\n'
                        '- Duplicates and constants: repeated records, and columns with a single value.'
                        '\n\n'
                        'Step 1 of the build automates the type check, and its type table already exposes an identifier that pandas would average and a country column that never varies. Step 2 adds the ranges, where a maximum delivery time of 999 minutes stands out at once. None of these is a finding about the business. They are findings about the file, and every later conclusion depends on them.'
                    ),
                },
                {
                    "title": 'Why testing everything finds something',
                    "body": (
                        'Running a significance test on every column, or every pair of columns, without a question feels thorough. It is the opposite. A test at level α declares a pure-noise pattern significant with probability α, so with m independent tests on noise:'
                        '\n\n'
                        '    expected number of false findings = m·α'
                        '\n'
                        '    P(at least one false finding) = 1 − (1 − α)^m'
                        '\n\n'
                        'With α = 0.05 and m = 40 columns, that is 2 false findings on average and at least one with probability 1 − 0.95^40 ≈ 87.1%. The code below confirms both numbers by simulation.'
                        '\n\n'
                        'The Bonferroni correction tests each column at α/m instead, here 0.05/40 = 0.00125, which keeps the chance of any false finding at or below α. It is a fair way to report many tests, but it does not turn a search into a confirmation: the question was still chosen after looking. The honest status of a pattern found by exploring is a hypothesis, to be tested on new data with a plan written in advance. Lesson 10 shows how.'
                    ),
                },
                {
                    "title": 'Keeping exploration honest',
                    "body": (
                        'Exploration has no fixed plan, so its discipline comes from records and habits rather than rules.'
                        '\n\n'
                        '- Keep a log of what you tried, including the charts that showed nothing. A finding that survived one of twenty attempts means something different from one that appeared at the first look.'
                        '\n'
                        "- Separate observation from interpretation. 'Ratings are missing for 40.4% of late deliveries and 14.1% of on-time ones' is an observation; 'unhappy customers do not answer' is one possible interpretation."
                        '\n'
                        '- Make every change to the data in code, with a reason, and never edit the raw file. Step 5 of the build keeps such a decision log.'
                        '\n'
                        '- Write questions down as soon as they occur, with the evidence that prompted them.'
                        '\n'
                        '- When the data are plentiful, set part of them aside before exploring, so that a confirmation sample exists that has never been looked at.'
                        '\n\n'
                        'These habits cost minutes. They are what allows a collaborator, or you in three months, to tell which results were searched for and which were planned.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: the first ten minutes with a delivery log',
                "body": (
                    "The build notebook's delivery log has 600 rows and 15 columns. The first pass, before any question about deliveries is asked, finds the following."
                    '\n\n'
                    '- Types: order_id has 600 distinct whole numbers in 600 rows, so it is an identifier; pandas reads its first value 001001 as the number 1001. The country column is UK in every row.'
                    '\n'
                    '- Ranges: delivery_minutes has a median of 50.5, a mean of 56.97 and a standard deviation of 95.97, with a maximum of 999. Six deliveries, all from the South warehouse on 2026-04-14, show exactly 999.'
                    '\n'
                    '- Missing values: rating is missing in 112 rows, vehicle and driver_tenure_months in 29 each.'
                    '\n\n'
                    'Now suppose that instead you had started by testing every pair of the 7 numeric columns for a correlation at α = 0.05. There are 7 × 6 / 2 = 21 pairs, so even if no relationship were real you would expect 21 × 0.05 = 1.05 false findings, and at least one with probability 1 − 0.95^21 ≈ 65.9% if the tests were independent. Worse, the 999s would have distorted every test involving delivery time. The first pass found a recording fault; the tests would have produced a list of p-values about it.'
                ),
            },
            "code": {
                "title": 'Forty columns of noise, tested one by one',
                "source": _CODE_MINDSET,
                "explanation": "In one dataset of 200 rows, 2 of the 40 pure-noise columns reach p < 0.05, the smallest with p = 0.0072, and none passes the Bonferroni threshold of 0.00125. Repeating the search on 500 fresh datasets gives 2.00 false findings on average and at least one in 85.2% of them, close to the theoretical 2.0 and 87.1%. Nothing in these data is real: every 'finding' is the price of testing without a question.",
            },
            "practice": [
                'Run Step 1 of the build notebook and, before reading its expected behaviour, write down three things about the delivery log you would ask its owner. Compare your list with the data-quality section of the report in Step 8.',
                'Change n_columns in the code above to 100 and predict the average number of false findings and the probability of at least one before running it. Then check your prediction.',
                'Write a first-pass checklist of six items for a dataset you know, in the order you would run them, and name the problem each item is meant to catch.',
                'In the final section of the build notebook, the exploration file gives a p-value of 6.5e-04 for the East–North difference. Explain in two sentences why the notebook calls it descriptive only.',
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Univariate summaries',
            "definition": 'Univariate summaries describe one variable at a time through counts, centre, spread, extremes and missingness.',
            "application": 'A five-number summary plus a missing-value count gives a fast, robust profile of each numeric column.',
            "pitfall": 'Reporting the mean and standard deviation for a heavily skewed variable describes a centre and spread that few observations occupy.',
            "objectives": [
                'Compute the five-number summary of a column by hand with the linear-interpolation rule h = (n − 1)·q and check it against pandas describe(), as numeric_summary does in Step 2 of the build.',
                'Show with numbers how one extreme value moves the mean and standard deviation while the median and interquartile range barely change.',
                'Choose the summary to report for a column from its type and shape, always together with its count of present and missing values.',
            ],
            "sections": [
                {
                    "title": 'What a summary must contain',
                    "body": (
                        'A univariate summary answers five questions about one column. How many values are there, and how many are missing? Where is the centre? How spread out are the values? What are the extremes? And, for a categorical column, which levels occur and how often?'
                        '\n\n'
                        'The count comes first because every other number depends on it. A mean of 4.0 from 488 ratings, with 112 missing, is a different statement from a mean of 4.0 over all 600 deliveries, and the reader needs the denominator to tell them apart.'
                        '\n\n'
                        "Which statistics make sense depends on the column's type, so type detection comes before summarising. For a numeric column the usual set is the one pandas describe() prints: count, mean, standard deviation, minimum, the three quartiles and the maximum. For a categorical column it is a frequency table: each level's count and percentage. An identifier gets neither: the useful facts are whether its values are unique and how many are missing. A date column gets its first and last values and the number of distinct dates. Step 8 of the build profiles each column this way, according to its detected type."
                    ),
                },
                {
                    "title": 'Quantiles by linear interpolation',
                    "body": (
                        'The q-quantile is the value below which a fraction q of the data lies. With n sorted values x_0 ≤ x_1 ≤ … ≤ x_(n−1), counted from 0, a value at exactly that fraction rarely exists, so a rule is needed. NumPy and pandas use linear interpolation by default:'
                        '\n\n'
                        '    h = (n − 1)·q,   ℓ = ⌊h⌋'
                        '\n'
                        '    Q(q) = x_ℓ + (h − ℓ)·(x_(ℓ+1) − x_ℓ)'
                        '\n\n'
                        'For the eleven values in the worked example, the first quartile has h = 10 × 0.25 = 2.5, half-way between the third and fourth sorted values, 27 and 28, so Q1 = 27.5. The median has h = 5, exactly the sixth value.'
                        '\n\n'
                        "Statistical software offers several other definitions; R's quantile function has nine. They agree closely in large samples and can differ visibly in small ones, so when two tools give different quartiles, check the rule before suspecting the data. The five-number summary is the minimum, Q1, the median, Q3 and the maximum, and the interquartile range IQR = Q3 − Q1 measures the spread of the middle half of the data."
                    ),
                },
                {
                    "title": 'Mean, standard deviation and their sensitivity',
                    "body": (
                        'The mean and the sample standard deviation are'
                        '\n\n'
                        '    x̄ = (1/n)·Σ x_i,   s = √( Σ (x_i − x̄)² / (n − 1) )'
                        '\n\n'
                        "pandas divides by n − 1, while NumPy's np.std divides by n unless you pass ddof=1, so the two disagree slightly on the same column."
                        '\n\n'
                        'Both statistics use every value with its full size, which makes them efficient for well-behaved data and fragile otherwise. One value can move the mean arbitrarily far, and because deviations are squared, it moves the standard deviation even more. The median needs half of the values to be corrupted before it can be pushed anywhere, and the interquartile range a quarter of them. Statisticians call this fraction the breakdown point: close to 0 for the mean and 50% for the median.'
                        '\n\n'
                        'In Step 2 of the build, six values of 999 among 600 delivery times lift the mean from 47.46 (the mean of the other 594) to 56.97 and push the standard deviation to 95.97, while the median is 50.5 and the interquartile range 22.0. The interval mean ± one standard deviation then runs from −39.0 to 152.9 minutes, starting at an impossible negative time.'
                    ),
                },
                {
                    "title": 'Choosing what to report',
                    "body": (
                        'No single summary is right for every column. A few rules cover most cases.'
                        '\n\n'
                        '- Roughly symmetric, no extreme values: the mean and standard deviation are informative, and the median will be close to the mean.'
                        '\n'
                        '- Skewed, such as income, order value or waiting time: report the median and the quartiles. Add the mean if totals matter, because the mean times the count gives the total, but say that most values lie below it.'
                        '\n'
                        '- Few distinct values, such as a 1-to-5 rating or a number of items: a frequency table often says more than any average.'
                        '\n'
                        '- Values that might be errors: summarise them, investigate them, and do not let them silently set the scale.'
                        '\n\n'
                        'When in doubt, report both kinds and let the gap between them speak: a mean far above the median is itself a description of skew. Always report the count and the number missing beside the centre and spread, and keep the units. Round for the reader, not for the computer: three significant figures are usually enough in a report, while the code keeps full precision.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: eleven delivery times with one long trip',
                "body": (
                    'Eleven deliveries took, in sorted order, 22, 25, 27, 28, 30, 31, 33, 35, 38, 41 and 118 minutes. With n = 11, the position for quantile q is h = 10·q.'
                    '\n\n'
                    '- Q1: h = 2.5, half-way between 27 and 28, so 27.5.'
                    '\n'
                    '- Median: h = 5, the sixth value, 31.'
                    '\n'
                    '- Q3: h = 7.5, half-way between 35 and 38, so 36.5.'
                    '\n'
                    '- Minimum 22, maximum 118, so the five-number summary is 22, 27.5, 31, 36.5, 118 and the IQR is 9.0.'
                    '\n\n'
                    'The values add up to 428, so the mean is 428 / 11 = 38.91, above 9 of the 11 values. The standard deviation is 26.82. The interval mean ± one standard deviation, 12.1 to 65.7, contains 10 of the 11 values but describes a spread no group of deliveries actually shows: 10 of them lie between 22 and 41.'
                    '\n\n'
                    'Remove the 118-minute trip and recompute: the mean falls to 31.0 and the standard deviation to 5.89, about 4.6 times smaller, while the median moves from 31 to 30.5 and the IQR from 9.0 to 7.25. One value out of eleven changed the mean by almost 8 minutes and the median by half a minute.'
                ),
            },
            "code": {
                "title": 'Mean against median on a skewed income distribution',
                "source": _CODE_SUMMARIES,
                "explanation": 'The five-number summary is 2,100, 18,000, 30,750, 53,950 and 424,400, with 60 of 1,000 incomes missing. The mean, 42,213, is well above the median, 30,750, and 64.6% of incomes lie below it. The interval mean ± one standard deviation runs from 2,565 to 81,861, nearly down to zero. Only 17.9% of incomes lie within 20% of the mean, against 22.0% within 20% of the median: the median describes a more typical income.',
            },
            "practice": [
                'In Step 2 of the build notebook, compute numeric_summary of delivery_minutes before and after the decision log of Step 5 (values and clean). Report how the mean, standard deviation, median and IQR change.',
                'By hand, compute the quartiles of 3, 7, 8, 12 and 20 with h = (n − 1)·q, then check them with your quantile function from Step 2.',
                'In the code above, set ten incomes to 2,000,000 and report which of the printed statistics change by more than 10%.',
                'For three columns of a dataset you know, decide whether you would report the mean and standard deviation, the median and quartiles, or a frequency table, and justify each choice in one sentence.',
            ],
            "build_step": 2,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Distribution shapes',
            "definition": 'Distribution shape describes symmetry, modality, tail weight and the presence of gaps or spikes.',
            "application": 'A bimodal distribution often signals two mixed populations that should be analysed separately.',
            "pitfall": 'Assuming every smooth unimodal histogram is normal ignores that binning and small samples can manufacture smoothness.',
            "objectives": [
                'Build a histogram with explicit bin edges, as histogram does in Step 3 of the build, and show how the bin width changes the shape you see.',
                'Describe a distribution by its symmetry, modality, tails and any gaps or spikes, and measure its asymmetry with the adjusted skewness G1.',
                'Explain why a smooth single-peaked histogram from a small sample is weak evidence that the data are normally distributed.',
            ],
            "sections": [
                {
                    "title": 'Four things to look for',
                    "body": (
                        "Describing a distribution's shape means answering four questions, each of which can change an analysis."
                        '\n\n'
                        '- Symmetry: is one tail longer than the other? Money, durations and counts are usually right-skewed, with a long tail of large values.'
                        '\n'
                        '- Modality: how many peaks are there? Two peaks often mean two populations mixed together, such as express and standard deliveries.'
                        '\n'
                        '- Tails: are extreme values rarer or more common than a normal distribution would suggest? Heavy tails make means and standard deviations unstable.'
                        '\n'
                        "- Gaps and spikes: are there values nobody has, or values far more common than their neighbours? Spikes at round numbers suggest values typed in by people; a spike at 999 or −1 suggests a code for 'unknown'; a gap just below a threshold suggests a rule, such as a minimum order for free delivery."
                        '\n\n'
                        'In Step 3 of the build, the raw histogram of delivery times answers the last question first: 592 deliveries fall in the first of ten bins and 6 in the last, all at exactly 999. Only after zooming in on the other values do the other three questions become answerable.'
                    ),
                },
                {
                    "title": 'How binning shapes the picture',
                    "body": (
                        'A histogram with k equal-width bins from the minimum to the maximum uses the width w = (max − min)/k, and each value x goes into bin ⌊(x − min)/w⌋, with the maximum placed in the last bin. Every choice here affects what you see.'
                        '\n\n'
                        'Too few bins average away features: two peaks can merge into one hump. Too many bins make every histogram look jagged, because each bin holds only a few values and their counts vary by chance. Moving the starting point of the bins, with the width unchanged, can also move a peak or create a dip.'
                        '\n\n'
                        "Rules of thumb give a starting width. Sturges' rule uses ⌈log₂ n⌉ + 1 bins, 11 for 594 values, and assumes a roughly normal shape. The Freedman-Diaconis rule sets"
                        '\n\n'
                        '    w = 2·IQR / n^(1/3)'
                        '\n\n'
                        'which adapts to the spread of the middle half of the data and ignores extreme values; for the cleaned delivery times it gives 5.23 minutes and 24 bins (Exercise 1 of the build). No rule replaces looking at several widths. In the build, 10 bins of 12.2 minutes show one peak and 20 bins of 6.1 minutes show two.'
                    ),
                },
                {
                    "title": 'Skewness and what it summarises',
                    "body": (
                        'Skewness turns asymmetry into a number. With the central moments m_k = (1/n)·Σ (x_i − x̄)^k, the moment coefficient and its bias-adjusted version, the one pandas .skew() reports, are'
                        '\n\n'
                        '    g1 = m3 / m2^(3/2),   G1 = √(n(n − 1)) / (n − 2) · g1'
                        '\n\n'
                        'Cubing the deviations keeps their sign, so a long right tail gives a positive value and a long left tail a negative one; a symmetric distribution gives a value near 0.'
                        '\n\n'
                        "Because deviations are cubed, a few extreme values dominate. In the build, order_value has a skewness of 18.32 in the raw data, driven largely by one order of 1998.00 among 600, and delivery_minutes 9.50, driven by the six 999s. A large skewness therefore says 'a few values are enormous compared with the rest', not 'this is a smooth long tail'."
                        '\n\n'
                        'Small samples make skewness itself unreliable. The code below draws samples of 20 from a perfectly symmetric normal distribution; the middle 90% of their skewness values runs from −0.86 to 0.89. A skewness of 0.6 from 20 values is no evidence of asymmetry.'
                    ),
                },
                {
                    "title": 'Mixtures: one histogram, two populations',
                    "body": (
                        "When a histogram has two peaks, the first question is not 'which distribution fits this?' but 'which variable separates the peaks?'. Two peaks usually mean that the column mixes two kinds of unit with different typical values: express and standard deliveries, weekdays and weekends, adults and children, two machines on one production line."
                        '\n\n'
                        'The check is to split the data by a candidate variable and draw each group separately. In Step 3 of the build, splitting delivery times by the express flag turns one two-peaked histogram into two single-peaked ones; the Step 8 report gives a mean of 28.6 minutes for 175 express deliveries and 55.4 minutes for 419 standard ones.'
                        '\n\n'
                        'Two consequences follow. A single mean for a mixed column describes a value where few units lie: here, about 47 minutes, between the two peaks. And comparisons between groups that contain different shares of each population can reflect the mix rather than the groups, a point Lesson 6 returns to.'
                        '\n\n'
                        'The converse needs care too: a single peak does not prove a single population. When two groups have similar centres or very different sizes, their mixture can look like one smooth hump at any bin width.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: three bin widths on twelve deliveries',
                "body": (
                    'Twelve delivery times, in minutes: 24, 26, 27, 29, 31, 44, 50, 52, 53, 55, 57, 60. The range is 60 − 24 = 36 minutes.'
                    '\n\n'
                    '- 2 bins of 18 minutes, edges 24, 42, 60: counts 5 and 7. Nothing suggests two groups.'
                    '\n'
                    '- 3 bins of 12 minutes, edges 24, 36, 48, 60: counts 5, 1 and 6. A dip appears in the middle.'
                    '\n'
                    '- 4 bins of 9 minutes, edges 24, 33, 42, 51, 60: counts 5, 0, 2 and 5. The bin from 33 to 42 is empty.'
                    '\n\n'
                    'The data did not change; only the bins did. With 12 values, though, one value more or less in a bin changes its height by a third, so the dip at 3 bins would be weak evidence on its own. What makes it convincing in the build is that the same dip appears in 594 deliveries, and that a recorded variable, the express flag, explains it.'
                    '\n\n'
                    'The mean of the twelve values is 42.33 minutes, a time that none of these deliveries took: it falls in the gap between 31 and 44. The median, 47, is not much better. For a two-peaked column, report the groups, not one centre.'
                ),
            },
            "code": {
                "title": 'Bins that hide two populations, and a test that often misses skew',
                "source": _CODE_SHAPES,
                "explanation": 'Five bins of 13.6 minutes give one hump, 97, 114, 201, 169, 19. Ten bins of 6.8 minutes reveal the dip: 21, 76, 80, 34, 90, 111. Twenty bins show it too, with more noise. For samples of 20 from a lognormal distribution, whose skewness is about 1.75, the Shapiro-Wilk test fails to reject normality in 46.2% of 2,000 samples, and samples of 20 from a symmetric normal have skewness from −0.86 to 0.89 in their middle 90%.',
            },
            "practice": [
                'In Step 3 of the build notebook, call your histogram on the delivery times below 999 with 8, 15 and 30 bins. At which bin counts is the dip between the two peaks visible?',
                'Compute skewness of order_value before and after the decision log of Step 5, and explain the change with the value it removed.',
                "Compute the number of bins Sturges' rule gives for the 594 cleaned delivery times and compare it with the Freedman-Diaconis result of Exercise 1 in the build notebook. Which shows the two peaks?",
                'In the code above, change the mixture to 300 deliveries around 45 minutes and 300 around 55, both with a standard deviation of 9. Is the histogram still two-peaked at any bin count?',
            ],
            "build_step": 3,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Bivariate relationships',
            "definition": 'Bivariate analysis examines how two variables co-vary, using cross-tabulations for categories and scatter plots for numeric pairs.',
            "application": 'A cross-tabulation with row percentages shows whether an outcome rate differs across groups more clearly than raw counts.',
            "pitfall": 'Reading a strong scatter-plot pattern as causal ignores confounders and the possibility of reverse causation.',
            "objectives": [
                'Choose the right view for a pair of variables: a cross-tabulation for two categorical ones, a grouped summary for a categorical and a numeric one, and a scatter plot for two numeric ones.',
                'Compute row and column percentages from a table of counts, as crosstab_row_percent does in Step 7 of the build, and state the question each one answers.',
                'List the alternative explanations for an association (confounding, reverse causation, selection and chance) and check one of them by adjusting for a third variable.',
            ],
            "sections": [
                {
                    "title": 'Matching the view to the variable types',
                    "body": (
                        'Bivariate analysis looks at two variables together, and the right view depends on their types.'
                        '\n\n'
                        '- Two categorical variables: a cross-tabulation of counts, with percentages, or a grouped bar chart of those percentages.'
                        '\n'
                        '- One categorical and one numeric: a grouped summary (count, median, quartiles, mean) for each level, drawn as box plots or as dots with intervals. Lesson 6 covers this case.'
                        '\n'
                        '- Two numeric variables: a scatter plot, with the correlation as a summary only after the plot has been checked.'
                        '\n\n'
                        "Each view has practical traps. With hundreds of points, a scatter plot hides how many lie on top of each other; transparency or a small amount of random jitter on discrete values restores the density. With many categories, a cross-tabulation has cells too small to compare; merge rare levels into 'other' and say so. With dates, the natural second variable is time itself: plotting a column against its date reveals changes in recording, as the vehicle column of the build does when it disappears for the East warehouse before March."
                    ),
                },
                {
                    "title": 'Cross-tabulations: counts and percentages',
                    "body": (
                        'A cross-tabulation counts the rows for every combination of two categorical variables. Write n_rc for the count in row r and column c, n_r for the row total and n_c for the column total. Two kinds of percentage can be computed from the same counts, and they answer different questions:'
                        '\n\n'
                        '    row percentage = 100 · n_rc / n_r'
                        '\n'
                        '    column percentage = 100 · n_rc / n_c'
                        '\n\n'
                        'Row percentages compare the rows: of the orders placed through each channel, what share were express? Column percentages compare the columns: of the express orders, what share came from each channel? Put the variable you think of as the explanation in the rows and use row percentages to compare outcome rates.'
                        '\n\n'
                        'Raw counts rarely answer either question, because a bigger group has more of everything. In the build, the app has 113 express orders and the phone line 6, which mostly reflects that the app takes 305 orders and the phone 83. Always print the row totals next to the percentages: a rate of 50% from 4 orders and a rate of 50% from 400 are not equally informative.'
                    ),
                },
                {
                    "title": 'Reading a scatter plot',
                    "body": (
                        'Before computing any number from a scatter plot, describe what it shows. A short checklist keeps the description complete.'
                        '\n\n'
                        '1. Form: does the cloud follow a straight line, a curve, or a U? Is the relationship different in different parts of the range?'
                        '\n'
                        '2. Direction: does y tend to rise or fall as x rises?'
                        '\n'
                        '3. Strength: how tightly do the points follow the form?'
                        '\n'
                        '4. Unusual points: which points lie far from the rest, and do they lie on their own line or cluster?'
                        '\n'
                        '5. Spread: does the vertical scatter grow with x, forming a fan? Then an average relationship hides very different precision across the range.'
                        '\n'
                        '6. Groups: do clusters suggest a third variable that should be coloured in?'
                        '\n\n'
                        "The build's scatter plots of delivery time against distance, in Step 6, show several of these at once. On the raw data, six points form a horizontal line at 999 minutes, unrelated to distance, and squash everything else against the bottom of the axis. After the decision log, with express deliveries coloured, the plot shows a rising trend, two separate bands for express and standard deliveries, and three long trips far to the right. Each feature calls for a different response, and a correlation coefficient would have folded them all into one number."
                    ),
                },
                {
                    "title": 'Association is not causation',
                    "body": (
                        'A strong pattern between x and y has several possible explanations, and exploratory analysis can rarely choose between them on its own.'
                        '\n\n'
                        '- Confounding: a third variable drives both. Hot days raise both ice-cream sales and swimming incidents; the code below shows a correlation of 0.75 between them that falls to −0.02 once temperature is removed from both.'
                        '\n'
                        '- Reverse causation: y drives x. Areas with more police may record more crime because police were sent where crime was high.'
                        '\n'
                        '- Selection: the rows were chosen in a way that creates the pattern, for example by keeping only customers who answered a survey.'
                        '\n'
                        '- Chance: with small samples or many comparisons, patterns appear in noise, as Lesson 1 showed.'
                        '\n\n'
                        'What exploration can do is narrow the list. Split or adjust by a suspected confounder, as open question 5 of the build asks you to do by comparing warehouses within standard deliveries only. Check the time order: a cause comes before its effect. Look for a dose-response pattern. Then write the result as a hypothesis with its alternative explanations, and leave the causal claim to a design that can support it, such as an experiment.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: express orders by channel, two ways',
                "body": (
                    "In the build's delivery log, 178 of the 600 orders, 29.7%, are express. By channel the counts are:"
                    '\n\n'
                    '- app: 113 express of 305 orders'
                    '\n'
                    '- web: 59 express of 212 orders'
                    '\n'
                    '- phone: 6 express of 83 orders'
                    '\n\n'
                    "Row percentages divide by each channel's total: 113/305 = 37.0% of app orders are express, 59/212 = 27.8% of web orders and 6/83 = 7.2% of phone orders. This answers 'does the express rate depend on the channel?', and it does: app customers choose express about five times as often as phone customers."
                    '\n\n'
                    "Column percentages divide by the express total instead: of the 178 express orders, 113/178 = 63.5% came through the app, 59/178 = 33.1% through the web and 6/178 = 3.4% by phone. This answers 'where do express orders come from?', which matters for planning express capacity, not for comparing channels."
                    '\n\n'
                    "The same table supports both statements. The mistake is to quote one as if it were the other: '63.5% of express orders come from the app' does not mean that app customers are especially keen on express; much of that share is simply the app's size."
                ),
            },
            "code": {
                "title": 'Row percentages, and a correlation created by a third variable',
                "source": _CODE_BIVARIATE,
                "explanation": "The counts are dominated by the app's 560 orders, of which 180 are express. Row percentages put the channels on one scale: 32.1% of app orders are express, 20.4% of web orders and 10.8% of phone orders. In the second part, ice-cream sales and swimming incidents correlate at r = 0.75 over 365 days, although neither affects the other; after removing the part of each that temperature predicts, the correlation is −0.02.",
            },
            "practice": [
                "In Step 7 of the build notebook, compute crosstab_row_percent(clean['warehouse'], clean['shift']) and explain, with the counts, why the East night group in the grouped summary is so small.",
                'Compute the column percentages of channel by express with your crosstab_row_percent by swapping its arguments, and write one sentence that each table supports and the other does not.',
                'Change the code above so that incidents depend on ice-cream sales directly and not on temperature. Predict what happens to both correlations, then run it.',
                'Name a pair of variables from your own field with a strong association, and give one confounder and one possible reverse-causation story for it.',
            ],
            "build_step": 7,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Correlation and its limits',
            "definition": 'Correlation measures the strength and direction of a linear association on a scale from minus one to one.',
            "application": 'Checking a scatter plot before quoting a correlation distinguishes a genuine linear trend from a curve or an outlier-driven value.',
            "pitfall": 'A correlation near zero can hide a strong non-linear relationship such as a U-shape.',
            "objectives": [
                'Compute the Pearson correlation from its formula and the Spearman correlation as the Pearson correlation of average ranks, over complete pairs, as Step 6 of the build does.',
                'Recognise from a gap between r and ρ, and from binned means, when a correlation misdescribes a relationship because of outliers, curves or a U-shape.',
                'State what a correlation does not measure (slope, causation and non-linear dependence) and how large a correlation chance alone produces at a given sample size.',
            ],
            "sections": [
                {
                    "title": 'What r measures',
                    "body": (
                        'The Pearson correlation of n pairs (x_i, y_i) is the covariance divided by the product of the standard deviations:'
                        '\n\n'
                        '    r = Σ (x_i − x̄)(y_i − ȳ) / √( Σ (x_i − x̄)² · Σ (y_i − ȳ)² )'
                        '\n\n'
                        'Each product in the numerator is positive when a point lies above both means or below both, and negative otherwise, so r is positive when large x goes with large y. Dividing by the spreads makes r unit-free and confines it to the range from −1 to 1. It does not change if either variable is rescaled, say from kilometres to miles, or shifted.'
                        '\n\n'
                        "Three properties are easy to forget. First, r measures how closely the points follow a straight line, not how steep the line is: a slope of 0.01 and a slope of 100 can both give r = 0.99. Second, r² is the share of the variance of y explained by the best straight line, so r = 0.47 explains about 22%. Third, with missing values pandas, and the build's pearson, use only the rows where both values are present, so different pairs in one correlation matrix can rest on different rows."
                    ),
                },
                {
                    "title": "Ranks and Spearman's ρ",
                    "body": (
                        'The Spearman correlation ρ replaces every value by its rank, 1 for the smallest, and computes the Pearson correlation of the ranks. Tied values share the average of the ranks they occupy: in 5, 1, 5, 3, 5 the three fives fill ranks 3, 4 and 5, so each gets 4.'
                        '\n\n'
                        'Two properties follow from using ranks. ρ measures whether y rises (or falls) consistently with x, along any curve, not just a straight line: y = eˣ gives ρ = 1 while r is below 1. And a single extreme value can only take the largest rank, however extreme it is, so it moves ρ much less than r.'
                        '\n\n'
                        'Comparing the two is therefore a cheap diagnostic. When r and ρ agree, the relationship is roughly linear and not driven by a few points. When they differ, something deserves a look: outliers, a curve, or clusters. In Step 6 of the build, distance and delivery time give r = 0.087 and ρ = 0.343 in the raw data; after the six 999s are set to missing, r rises to 0.469 while ρ barely moves, to 0.347. The correlation_caveats function flags any pair whose two coefficients differ by 0.1 or more.'
                    ),
                },
                {
                    "title": 'Four ways a correlation misleads',
                    "body": (
                        'A correlation coefficient is a one-number summary of a scatter plot, and four common shapes defeat it.'
                        '\n\n'
                        '- An outlier creates a correlation. Two unrelated variables with 30 points give r = 0.018 in the code below; one added point far out on both axes lifts r to 0.797, while ρ is 0.149.'
                        '\n'
                        '- Outliers hide a correlation. In the build, one slipped decimal point among 600 order values cuts the correlation of items and order value from 0.554 to 0.231.'
                        '\n'
                        '- A curve. A strong U-shape can have r near 0: in the code, y = x² plus noise gives r = −0.001 and ρ = 0.007, while the mean of y in five bins of x goes 5.87, 1.65, 0.24, 1.66, 5.86. No caveat based on r and ρ can catch this; binned means or a plot can.'
                        '\n'
                        '- Groups. Two clusters, each with no internal relationship, can produce a strong overall correlation, and a relationship within groups can reverse when the groups are pooled.'
                        '\n\n'
                        'Restricting the range has a related effect: studying only long deliveries weakens the correlation between distance and time, because the spread of distance shrinks while the noise does not.'
                    ),
                },
                {
                    "title": 'Chance correlations and sample size',
                    "body": (
                        'Two unrelated variables rarely give exactly r = 0 in a sample; the question is how large a correlation chance alone produces. For independent normal data, the test of r = 0 uses'
                        '\n\n'
                        '    t = r·√(n − 2) / √(1 − r²)'
                        '\n\n'
                        'and solving for r at the 5% critical value of t gives the smallest correlation that would be called significant:'
                        '\n\n'
                        '    r_crit = t_crit / √(n − 2 + t_crit²)'
                        '\n\n'
                        'For n = 30, t_crit = 2.048 and r_crit ≈ 0.361. For n = 600, as in the build, r_crit ≈ 0.080. So r = 0.3 means little with 30 rows and a great deal with 600, statistically, though not necessarily practically: with 600 rows a correlation of 0.1 is detectable and explains 1% of the variance.'
                        '\n\n'
                        "Two practical rules follow. Always report n next to r, and remember that pairwise-complete analysis can make n differ between pairs; the build's correlation_caveats adds a small_n flag below 30 pairs. And when you scan a whole correlation matrix, the multiple-testing arithmetic of Lesson 1 applies: 21 pairs of unrelated columns are expected to produce about one 'significant' correlation."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: perfect dependence, zero correlation',
                "body": (
                    'Take five points with x = −2, −1, 0, 1, 2 and y = x², so y = 4, 1, 0, 1, 4. Knowing x tells you y exactly.'
                    '\n\n'
                    "The means are x̄ = 0 and ȳ = 10/5 = 2. The products (x_i − x̄)(y_i − ȳ) are −2 × 2 = −4, −1 × (−1) = 1, 0 × (−2) = 0, 1 × (−1) = −1 and 2 × 2 = 4, and they add up to 0. The numerator of r is 0, so r = 0. The ranks give the same answer: ρ = 0. Both coefficients say 'no association' about a relationship with no noise at all, because neither measures anything but a consistent rise or fall, and this curve falls and then rises."
                    '\n\n'
                    "Now add one point, (8, 30), far beyond the others. The six points give r = 0.908: a 'strong positive correlation' built almost entirely from the new point. The Spearman correlation is 0.441, much lower, because the new point only receives the largest rank on each axis."
                    '\n\n'
                    'Neither number describes the data. A plot of the six points, or a table of y by ranges of x, shows a U plus one distant point, and leads to the right questions: is the U real, and what is that point?'
                ),
            },
            "code": {
                "title": 'A U-shape, an outlier and a curve against r and ρ',
                "source": _CODE_CORRELATION,
                "explanation": 'The U-shape gives r = −0.001 and ρ = 0.007, while the binned means of y, 5.87, 1.65, 0.24, 1.66 and 5.86, show a strong relationship. Two unrelated variables give r = 0.018; one extreme point added to both lifts r to 0.797 but ρ only to 0.149. The curve y = eˣ plus noise gives r = 0.865 and ρ = 0.991: a perfectly consistent rise that is not a straight line.',
            },
            "practice": [
                'In Step 6 of the build notebook, explain why the pearson_spearman_disagree caveat still fires for distance and delivery time after the decision log. Which rows would you look at, and would you remove them?',
                'Use your binned_means from Step 6 on items and order_value (clean) with 4 bins, and describe the form of the relationship in one sentence.',
                'Compute the 5% critical correlation r_crit for n = 50 with t_crit = 2.011, and state whether r = 0.25 from 50 pairs would be called significant.',
                'Sketch, or simulate, two groups of 100 points with no correlation inside either group but r above 0.5 when they are pooled, and say what variable a real analysis would have to find.',
            ],
            "build_step": 6,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Grouped comparisons',
            "definition": 'Grouped comparisons contrast a summary of one variable across levels of another, revealing differences that pooled summaries obscure.',
            "application": 'Comparing delivery times by warehouse and shift separates a process effect from an overall average.',
            "pitfall": "Comparing group means without group sizes or spread treats a tiny group's average as equally reliable.",
            "objectives": [
                'Produce a grouped summary with count, mean, median, standard deviation and standard error for each group, as group_summary does in Step 7 of the build, and read the counts first.',
                "Compute a t-based 95% confidence interval for a group mean and explain why a small group's interval is wide.",
                'Recognise when a difference between groups may come from a different mix of units rather than from the grouping itself, and check it by comparing within strata.',
            ],
            "sections": [
                {
                    "title": 'Split, apply, combine',
                    "body": (
                        "A grouped comparison splits the rows by the levels of one or more categorical variables, applies the same summary to each part, and combines the results into one table. In pandas this is groupby followed by agg; in the build it is group_summary, which collects each group's values and calls numeric_summary on them."
                        '\n\n'
                        'Three details decide whether the table is trustworthy.'
                        '\n\n'
                        '- Rows with a missing group label are dropped by default, in pandas and in the build. If many labels are missing, the table silently describes a subset; count them and say so.'
                        '\n'
                        "- Grouping by two variables, such as warehouse and shift, creates one group for every combination that occurs, and some combinations may hold only a few rows. The build's East night shift has 5 deliveries."
                        '\n'
                        "- The summary should match the column's shape. For skewed values the median per group is often more informative than the mean, and for a binary outcome the useful summary is the proportion with its count."
                        '\n\n'
                        'Grouping reveals differences that a pooled summary hides, but it also manufactures apparent differences out of noise when groups are small. The next two sections are about telling these apart.'
                    ),
                },
                {
                    "title": 'How reliable is a group mean?',
                    "body": (
                        'A group mean computed from n values with standard deviation s would change from sample to sample. Its standard error estimates by how much:'
                        '\n\n'
                        '    SE = s / √n'
                        '\n\n'
                        'Quadrupling the group size halves the standard error. A group of 5 has a standard error about √(198/5) ≈ 6.3 times larger than a group of 198 with the same spread.'
                        '\n\n'
                        "A 95% confidence interval for the group's mean uses the t distribution with n − 1 degrees of freedom:"
                        '\n\n'
                        '    x̄ ± t_(0.975, n−1) · SE'
                        '\n\n'
                        'For large groups t is close to 2, but for small groups it is larger: 2.776 with 4 degrees of freedom. The interval assumes the values are independent and that the mean is roughly normally distributed across samples, which holds for large groups by the central limit theorem and is doubtful for 5 skewed values.'
                        '\n\n'
                        'The code below shows what this means in practice: when the true mean is 55 minutes and the standard deviation 12, the middle 90% of group means runs from 45.1 to 64.7 minutes for groups of 4, and from 52.8 to 57.2 for groups of 80.'
                    ),
                },
                {
                    "title": 'Composition: comparing like with like',
                    "body": (
                        'Two groups can differ in their average because their members differ, not because the grouping itself matters. In the build, express deliveries average 28.6 minutes and standard deliveries 55.4. A warehouse that handles a larger share of express orders will therefore look faster even if it delivers each kind of order at exactly the same speed as the others.'
                        '\n\n'
                        'The remedy is to compare within strata: compute the grouped summary separately for express and standard deliveries, or by warehouse within each shift, and see whether the difference survives. If it does, it is not explained by that variable. If it shrinks or reverses, the pooled difference was at least partly a difference in mix.'
                        '\n\n'
                        "A pooled comparison can even reverse a comparison that holds within every stratum, the effect known as Simpson's paradox; the Advanced EDA course detects it systematically."
                        '\n\n'
                        'Stratifying multiplies the number of groups and shrinks each one, so it trades bias for noise. Stratify by the one or two variables that plausibly change the outcome and the group mix together, chosen from what you know about the process, not by every column in the table.'
                    ),
                },
                {
                    "title": 'Presenting a grouped comparison',
                    "body": (
                        'A grouped table is read in a particular way, and its layout should support that reading.'
                        '\n\n'
                        '- Put the count in the first column after the group name, so that it is read before the mean.'
                        '\n'
                        '- Give a spread or an interval next to every centre: the standard deviation describes the units, the standard error the precision of the mean.'
                        '\n'
                        '- Order the groups by something meaningful, such as size or a natural order, rather than by the mean. A table sorted by mean puts the smallest, noisiest groups at the top and the bottom, exactly where the eye goes.'
                        '\n'
                        '- Set a minimum group size, say 20, below which the report prints the count and the values but no ranking.'
                        '\n'
                        "- As a chart, use dots with interval bars rather than bars: a bar's area suggests a quantity starting at zero, which a mean delivery time is not."
                        '\n\n'
                        "The build's table in Step 7 deliberately sorts by mean, to show the problem: the East night shift tops it with 63.2 minutes from 5 deliveries, and its standard error of 4.4 minutes is more than four times that of the 198 North day deliveries."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: the slowest shift has five deliveries',
                "body": (
                    'After the decision log, the build groups delivery times by warehouse and shift. Two rows of that table:'
                    '\n\n'
                    '- East night: n = 5, mean 63.2, standard deviation 9.83'
                    '\n'
                    '- North day: n = 198, mean 45.48, standard deviation 14.40'
                    '\n\n'
                    'The standard errors are 9.83/√5 = 4.40 and 14.40/√198 = 1.02. With 4 degrees of freedom t = 2.776, so the 95% interval for East night is 63.2 ± 2.776 × 4.40, from 51.0 to 75.4 minutes, 24.4 minutes wide. For North day, t = 1.972 and the interval runs from 43.5 to 47.5 minutes, 4 minutes wide.'
                    '\n\n'
                    'The five East night times are 46, 66, 66, 67 and 71 minutes. Drop the single 46-minute delivery and the mean jumps from 63.2 to 67.5; one delivery moves it by more than 4 minutes.'
                    '\n\n'
                    'The comparison is also mixed. The table includes express and standard deliveries, and their share differs by warehouse and shift. So the honest statement is: East night may be slow, the evidence is 5 deliveries with an interval of 51.0 to 75.4 minutes, and the comparison should be repeated within standard deliveries and on more data. That is an open question, not a finding.'
                ),
            },
            "code": {
                "title": 'Group means, their standard errors and their spread across samples',
                "source": _CODE_GROUPED,
                "explanation": 'The data were generated with equal warehouses and a night shift 5 minutes slower. Yet East night, with 4 deliveries, shows a mean of 62.24 against 51.99 for East day, a gap of about 10 minutes. Its standard error, 4.26, is almost four times that of East day, 1.13. The last two lines explain the gap: for groups of 4 the middle 90% of means spans 45.1 to 64.7 minutes, for groups of 80 only 52.8 to 57.2.',
            },
            "practice": [
                "In Step 7 of the build notebook, run group_summary on standard deliveries only (express == 'no') grouped by warehouse and shift, add the standard error, and say whether East night is still the slowest.",
                "From the Step 7 table, compute by hand the 95% interval for South night (n = 67, mean 47.7, standard deviation 16.4), using t = 2.0, and compare its width with East night's.",
                "Using the two spread lines of the code above, propose a minimum group size for the build's report and justify it with numbers.",
                'In the code above, give East the same true mean as North but triple the share of night deliveries at East. What happens to the pooled warehouse means, and why?',
            ],
            "build_step": 7,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Missingness patterns',
            "definition": 'Missingness patterns describe which variables are missing together and whether missingness relates to observed values.',
            "application": 'A missingness heat map or co-occurrence table can reveal that several columns are absent for the same source system.',
            "pitfall": "Imputing before examining patterns can erase the evidence that a subgroup's data were never collected.",
            "objectives": [
                'Tabulate missing values by column, by row pattern and by group, as missing_counts, missing_patterns and missing_rate_by_group do in Step 4 of the build.',
                'Distinguish values missing completely at random, at random and not at random, and state which of these the observed data can and cannot rule out.',
                'Show with numbers how dropping incomplete rows and filling in the mean distort a column whose missingness depends on another variable.',
            ],
            "sections": [
                {
                    "title": 'Three views of missing data',
                    "body": (
                        'Missingness should be looked at three ways, because each view answers a different question.'
                        '\n\n'
                        '- By column: how many values are missing in each? This sets expectations: a column 80% empty cannot carry an analysis.'
                        '\n'
                        '- By row pattern: which combinations of columns are missing together? Columns that are always missing together usually share a cause, such as one form, one sensor or one source system. In the build, vehicle and driver_tenure_months are missing in exactly the same 29 rows.'
                        '\n'
                        "- By group or time: does the missing rate differ by source, location, date or another variable? A rate that jumps at a date points to a change in recording; a rate that differs by group points to that group's process. In the build, the vehicle column is missing for 15 of 15 East orders in January, 14 of 14 in February and none afterwards."
                        '\n\n'
                        'A missingness heat map draws the same information as a picture: rows down the page, columns across, a dark cell for each missing value. Sorting the rows by date or by source makes blocks visible at a glance. The pattern table of the build is its text equivalent, and it scales to tables too large to draw.'
                    ),
                },
                {
                    "title": 'Why values are missing',
                    "body": (
                        "Donald Rubin's classification, now standard, sorts missing data by what the probability of being missing depends on."
                        '\n\n'
                        '- Missing completely at random (MCAR): it depends on nothing, observed or unobserved. A random subset of forms was lost. The remaining values are a random sample of all values, and their summaries are unbiased, only less precise.'
                        '\n'
                        '- Missing at random (MAR): it depends only on variables you observe. Ratings are skipped more often after late deliveries, and delivery time is recorded. Summaries of the remaining values are biased, but the bias can be corrected using the observed variables.'
                        '\n'
                        '- Missing not at random (MNAR): it depends on the missing value itself, even after accounting for everything observed. Customers who would give 1 star are the ones who do not answer. No method that uses only the observed data can fully correct this.'
                        '\n\n'
                        "The names are confusing, because 'missing at random' does not mean random in the everyday sense. Read MAR as 'missing for reasons you can see in the data', and MNAR as 'missing for reasons hidden in the values you do not have'. A missing value can also mean 'not applicable', such as no tenure for a self-employed driver, which is not missing information at all."
                    ),
                },
                {
                    "title": 'What the data can and cannot tell you',
                    "body": (
                        'Some of these possibilities can be checked with the data and some cannot.'
                        '\n\n'
                        'Evidence against MCAR is easy to find: compare the observed variables between rows where a value is missing and rows where it is present. In the build, deliveries without a rating took 54.2 minutes on average, those with one 45.9 minutes, and a rating is missing after 40.4% of late deliveries against 14.1% of on-time ones. If missingness were completely random, these numbers would agree apart from chance.'
                        '\n\n'
                        "Distinguishing MAR from MNAR is not possible from the observed data alone, because the evidence would be in the values that are missing. Three things help. Outside information: a follow-up survey of a sample of non-responders, or the source system's documentation. Knowledge of the process: who decides to fill in the field, and when. And sensitivity analysis: recompute the result under different assumptions about the missing values, for example that every missing rating is 2, or 5, and report the range. If the conclusion survives the whole range, the missingness does not matter for it; if not, say so."
                    ),
                },
                {
                    "title": 'What deletion and imputation do',
                    "body": (
                        'Most analyses quietly handle missing values in one of two ways, and both have costs that depend on the mechanism.'
                        '\n\n'
                        'Complete-case analysis drops every row with a missing value. Under MCAR it only wastes data. Under MAR or MNAR it biases the result: in the code below, the observed mean rating is 4.677 while the mean of all 1,000 ratings, known only because the data are simulated, is 4.585, because the dropped ratings belong to slower deliveries. Dropping rows with any missing value also compounds: a table with ten columns, each 5% missing independently of the others, keeps only about 60% of its rows.'
                        '\n\n'
                        "Mean imputation fills every gap with the column's mean. It keeps the rows, but it leaves the mean exactly where the observed values put it, bias included, and it shrinks the spread, because the filled values do not vary: in the code the standard deviation of the ratings falls from 0.584 to 0.534. It also weakens correlations with other columns."
                        '\n\n'
                        'So imputation, if it is used at all, comes after the patterns are understood, uses the variables that explain the missingness, and keeps a 0/1 indicator of which values were filled, so that the analysis can check whether the filled rows behave differently.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: two kinds of missing value in the delivery log',
                "body": (
                    'Step 4 of the build finds four row patterns among the 600 deliveries:'
                    '\n\n'
                    '- 464 rows: nothing missing'
                    '\n'
                    '- 107 rows: rating'
                    '\n'
                    '- 24 rows: vehicle and driver_tenure_months'
                    '\n'
                    '- 5 rows: rating, vehicle and driver_tenure_months'
                    '\n\n'
                    "Vehicle and tenure never appear apart, so they share one cause. Grouping by warehouse finds it: they are missing for 29 of 109 East orders (26.6%) and for none of the 491 North and South orders. Within East, by month, they are missing for 15 of 15 orders in January, 14 of 14 in February and 0 of 80 from March to June. That is the signature of a recording system replaced at the start of March, and the fix is to ask for the old system's records, not to impute."
                    '\n\n'
                    'Rating behaves differently. It is missing after 69 of 490 on-time deliveries (14.1%) and 42 of 104 late ones (40.4%), with the six 999 values left out as unknown. Rated deliveries took 45.9 minutes on average, unrated ones 54.2. The ratings that exist over-represent fast deliveries, so their mean of 4.01 probably flatters the service; how much depends on what the missing customers would have said, which the data cannot show.'
                ),
            },
            "code": {
                "title": 'Patterns, a source that never records, and what filling in does',
                "source": _CODE_MISSINGNESS,
                "explanation": 'The pattern table shows 582 complete rows, 255 missing vehicle and tenure together, 120 missing only the rating and 43 missing all three. Grouping by source finds the cause of the block: 0.0% missing for source A and 100% for B. Rated deliveries took 43.4 minutes, unrated ones 52.3, so the observed mean rating, 4.677, is above the true 4.585. Mean imputation shrinks the standard deviation from 0.584 to 0.534.',
            },
            "practice": [
                'In Step 4 of the build notebook, run missing_rate_by_group for rating grouped by warehouse and then by channel. Does either explain the missing ratings as well as lateness does?',
                'Answer open question 4 of the build notebook: compute the mean rating with missing ratings left out, then with every missing rating set to 2, and then to 5. Report the range and what it implies.',
                'Change the code above so that a rating is missing with probability 0.5 when the rating itself would be 1 or 2, and 0.1 otherwise. Which of the printed checks reveal the change, and which cannot?',
                'For a dataset you know, name one column you suspect is MAR and one you suspect is MNAR, and say what outside information would settle each.',
            ],
            "build_step": 4,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Outlier investigation',
            "definition": 'Outlier investigation asks what an extreme observation is: a recording error, a member of another population or a real rare event.',
            "application": 'Tracing an extreme value to its source record and related columns usually resolves the question faster than a statistical rule.',
            "pitfall": 'Winsorising or deleting extremes before understanding them can remove the very signal the analysis was meant to find.',
            "objectives": [
                'Compute IQR fences and modified z-scores, as iqr_fences and modified_z_scores do in Step 5 of the build, and explain why ordinary z-scores fail when the outliers inflate the mean and standard deviation.',
                'Trace each flagged value to its record and classify it as a recording error, a member of another population or a genuine rare event, using related columns.',
                'Record outlier decisions in a decision log and compare their effect with deleting or capping, including on genuine extreme values.',
            ],
            "sections": [
                {
                    "title": 'Three kinds of extreme value',
                    "body": (
                        'An extreme value is a question with three common answers, and each answer calls for a different action.'
                        '\n\n'
                        "- A recording error: a code for 'unknown' such as 999 or −1, a decimal point in the wrong place, the wrong unit, a typing slip, a test record left in production. The value is wrong, and the right response is to correct it from the source or to set it to missing, with a note."
                        '\n'
                        '- A member of another population: a business customer in a table of household orders, a lorry in a table of vans. The value is right, but the unit belongs to a different group, which should be analysed separately or modelled explicitly.'
                        '\n'
                        '- A genuine rare event: a 44-kilometre delivery, a record heatwave, a once-a-year bulk order. The value is right and belongs to the population. It is often the most informative observation in the table, because it shows how the process behaves at its limits.'
                        '\n\n'
                        'Statistics alone cannot tell these apart: a 999-minute delivery and a 136-minute one are both far from the median. Context can, which is why the investigation in Step 5 of the build prints each flagged record with its date, warehouse, shift and distance.'
                    ),
                },
                {
                    "title": 'Rules that flag candidates',
                    "body": (
                        "Two rules produce candidate lists without being distorted by the values they are looking for. Tukey's fences use the quartiles:"
                        '\n\n'
                        '    flag x if x < Q1 − 1.5·IQR or x > Q3 + 1.5·IQR'
                        '\n\n'
                        'The modified z-score uses the median and the median absolute deviation, MAD = median(|x_i − median|):'
                        '\n\n'
                        '    M_i = 0.6745·(x_i − median) / MAD,   flag if |M_i| > 3.5'
                        '\n\n'
                        'The constant 0.6745 is the 0.75 quantile of the standard normal distribution, which makes MAD/0.6745 an estimate of the standard deviation for normal data. The threshold 3.5 is the convention recommended by Iglewicz and Hoaglin.'
                        '\n\n'
                        'The ordinary z-score, (x − x̄)/s, is a poor detector because extreme values inflate both x̄ and s, an effect called masking. In the worked example, the mean is pulled up to 134.5 and the ordinary z-score of a 124-minute delivery becomes −0.04.'
                        '\n\n'
                        'Both robust rules assume a roughly symmetric bulk. On a right-skewed column they flag many perfectly normal values: in the build, the fences flag 33 of 600 order values, and 32 of them are simply large orders.'
                    ),
                },
                {
                    "title": 'Tracing a value to its source',
                    "body": (
                        'Once a value is flagged, the investigation looks at its whole record and its neighbours. A short list of checks resolves most cases:'
                        '\n\n'
                        '1. Identical extremes. Ties are normal in the bulk of a column recorded in whole units, but six deliveries of exactly 999 minutes, far beyond the next largest value of 136, are not six slow deliveries.'
                        '\n'
                        '2. Shared circumstances. Do the flagged rows share a date, a source, an operator or a device? In the build, all six 999s are South day-shift deliveries on 2026-04-14, half of the 12 deliveries logged that day.'
                        '\n'
                        '3. Consistency with related columns. Does another variable explain the value? The long trips of 124 and 136 minutes cover 38.5 and 44.2 km, so their time fits their distance.'
                        '\n'
                        '4. Ratios. Dividing by a natural size often separates errors from large but real values: an order of 1998.00 for 3 items is 666.00 per item, ten times the next highest, 67.83.'
                        '\n'
                        '5. Physical and logical limits. Negative durations, ages over 130 and dates in the future are impossible, whatever the distribution.'
                        '\n'
                        "6. The data's owner. The person who knows how the column is produced can often settle in a minute what statistics cannot settle at all."
                    ),
                },
                {
                    "title": 'Decide, log and test the sensitivity',
                    "body": (
                        'Each investigated value gets a decision, and each decision goes into a log with its reason, applied by code to a copy of the raw data. The common decisions are:'
                        '\n\n'
                        '- correct the value from the source, when the true value is known;'
                        '\n'
                        '- set it to missing, when it is known to be wrong but the true value is not;'
                        '\n'
                        '- keep it, when it is genuine, and use methods that are not dominated by it, such as medians and rank correlations;'
                        '\n'
                        '- analyse a different population separately.'
                        '\n\n'
                        'Capping, or winsorising, replaces values beyond a percentile with that percentile. It is a modelling choice with two risks visible in the code below: capping at the 99th percentile turns a 999 fault code into a plausible-looking 144.63 minutes, hiding the error, and capping at the 95th percentile shrinks a genuine 136-minute trip to 63.00 minutes, removing the signal it carried.'
                        '\n\n'
                        'When a decision is uncertain, run the key analysis both ways and report both. In the build, setting the six 999s to missing changes the correlation of distance and time from 0.087 to 0.469, a difference large enough that the decision itself belongs in the report.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: twelve delivery times and two kinds of extreme',
                "body": (
                    'Twelve delivery times, sorted: 41, 44, 45, 47, 48, 50, 51, 52, 55, 58, 124 and 999 minutes.'
                    '\n\n'
                    'Quartiles with h = 11·q: Q1 has h = 2.75, so 45 + 0.75 × 2 = 46.5; Q3 has h = 8.25, so 55 + 0.25 × 3 = 55.75. The IQR is 9.25 and the fences are 46.5 − 13.875 = 32.625 and 55.75 + 13.875 = 69.625. Both 124 and 999 are outside.'
                    '\n\n'
                    'The median is 50.5. The absolute deviations from it, sorted, are 0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 9.5, 73.5 and 948.5, so the MAD is 5.0. The modified z-scores are 0.6745 × 73.5 / 5 = 9.92 for 124 and 127.95 for 999, while 58 scores 1.01.'
                    '\n\n'
                    'Compare the ordinary z-score. The mean is 134.5, larger than 11 of the 12 values, and the standard deviation is 273.14. The 999 gets z = 3.17, barely past a threshold of 3, and the 124-minute delivery gets z = −0.04: below average, by this measure. The 999 has masked the other extreme.'
                    '\n\n'
                    'The rules flag both values. Only the records can say which is the fault code and which is a long trip.'
                ),
            },
            "code": {
                "title": 'Flag, trace with distance, and what capping does',
                "source": _CODE_OUTLIERS,
                "explanation": 'The fences are 28.0 to 68.0 minutes and eight rows are flagged. A line fitted to the unflagged rows, minutes = 36.8 + 2.04 × km, explains the long trips: 124 minutes against 115.4 expected for 38.5 km, 136 against 127.0 for 44.2 km. The three 999s expect 45.6 to 49.7 minutes. Capping at the 99th percentile disguises a 999 as 144.63 minutes; capping at the 95th cuts the genuine 136-minute trip to 63.00.',
            },
            "practice": [
                'In Step 5 of the build notebook, print the 33 order values outside the IQR fences with their number of items and value per item. Which, if any, look like a different population rather than large orders?',
                "Change the order_value decision in the build's DECISIONS to divide the slipped value by 100 instead of setting it to missing, rerun Step 6, and report the correlation of items and order value.",
                'Compute the modified z-score of every value in the worked example with the 999 removed. Does 124 still exceed 3.5?',
                'In the code above, replace the fitted line with minutes per kilometre for each flagged row. Does the ratio separate the 999s from the long trips as clearly?',
            ],
            "build_step": 5,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Assembling an EDA report',
            "definition": 'An EDA report organises findings into data-quality notes, univariate profiles, relationship evidence and open questions.',
            "application": 'A short report with reproducible figures gives collaborators a shared picture and a list of decisions to make.',
            "pitfall": 'Presenting every chart produced during exploration buries the few findings that actually matter.',
            "objectives": [
                'Organise an EDA report into data quality with decisions, column profiles, relationships with caveats, and open questions, as render_report does in Step 8 of the build.',
                "Select the findings that change a reader's decisions, each stated as a claim with its evidence, its count and its caveat.",
                'Make a report reproducible: generated by code from the raw data, with a decision log, seeds and versions, and rerunnable on new data.',
            ],
            "sections": [
                {
                    "title": "Structure follows the reader's decisions",
                    "body": (
                        'An EDA report exists so that someone can decide what to do with a dataset: use it, fix it, collect more, or ask a specific question of it. Its structure should follow those decisions, not the order in which the analysis happened. Four sections cover most reports.'
                        '\n\n'
                        '1. Data quality: what is wrong with the file, and what was done about each problem. This comes first because it limits everything after it. A reader who learns on page five that 6 delivery times were fault codes has to reread pages one to four.'
                        '\n'
                        "2. Column profiles: each variable's type, missingness and a short summary that suits its shape."
                        '\n'
                        '3. Relationships: the few associations and group differences that matter, each with its count and caveats.'
                        '\n'
                        '4. Open questions: what the exploration suggests but cannot establish, phrased so that someone can answer it.'
                        '\n\n'
                        "Exploration produces far more charts and tables than this. They stay in the notebook, where anyone can find them, and the report points to them. The build's report in Step 8 follows this structure and fits on one screen for a 15-column table."
                    ),
                },
                {
                    "title": 'Choosing what goes in',
                    "body": (
                        'Most of what exploration produces should not be in the report. A finding earns its place if it passes most of these tests:'
                        '\n\n'
                        '- It changes a decision: what to model, what to fix, what to measure next.'
                        '\n'
                        '- It is surprising, or it confirms something the reader doubted.'
                        '\n'
                        "- It is quantified, with a count: '40.4% of 104 late deliveries' rather than 'many late deliveries'."
                        '\n'
                        '- It is robust: it survives another bin width, removing one extreme point, or a fresh sample. The build checks its planted findings on three new samples.'
                        '\n\n'
                        "Each finding can then be written in four parts: the claim, the evidence (a number and its n), the caveat, and the next step. For example: 'Ratings are missing more often after late deliveries (40.4% of 104 against 14.1% of 490). The observed mean rating, 4.01, is therefore likely to overstate satisfaction. Whether non-responders would rate lower cannot be checked in this file. Next step: a follow-up survey of 50 non-responders.'"
                        '\n\n'
                        'Thresholds help to produce the list but should not decide it. In the build, the 5% missingness threshold does not print vehicle, at 4.8%, though its pattern matters more than any percentage.'
                    ),
                },
                {
                    "title": 'Reproducibility built in',
                    "body": (
                        'A report that cannot be regenerated cannot be checked or updated. Four habits make regeneration routine.'
                        '\n\n'
                        "- Generate every number and chart from code that starts from the raw file. The build's report is printed by functions that compute each figure; the only typed text is what an analyst must write, the reasons in the decision log and the open questions."
                        '\n'
                        '- Keep a decision log: every change to the data, with the reason, applied by code. The raw file is never edited.'
                        '\n'
                        "- Record what the result depends on: the data's version, ideally a hash of the file, the random seeds and the library versions. A rerun next year can then tell a changed result from a changed environment."
                        '\n'
                        "- Rerun the report on new data. When the next month's file arrives, the same code shows what changed. The build does this on three fresh samples and finds the same 15 column types, the same six 999s and the same missingness block."
                        '\n\n'
                        "One caution: a decision log is specific to the records it names. The build's rule for order 001001 makes no sense on next quarter's file. Rules that describe a problem, such as 'a delivery time of 999 means unknown', carry over; rules that name records must be reviewed."
                    ),
                },
                {
                    "title": 'Writing findings that cannot be misread',
                    "body": (
                        'Readers skim, quote out of context and remember the headline. A few conventions protect a finding from being misread.'
                        '\n\n'
                        '- Separate the observation from the interpretation, in different sentences.'
                        '\n'
                        "- Give units and counts every time: 'East night: 63.2 minutes, 5 deliveries'."
                        '\n'
                        '- Show uncertainty where it is large: an interval, or simply the size of the group.'
                        '\n'
                        "- Avoid causal verbs for associations. 'Late deliveries are followed by fewer ratings' is accurate; 'lateness stops customers from rating' is a hypothesis."
                        '\n'
                        '- Use one chart per question, with a title that states the finding rather than the variables.'
                        '\n'
                        '- Say what was not checked.'
                        '\n\n'
                        "Finally, put the limitations next to the findings they limit, not in a separate section at the end. 'Delivery time and rating correlate at −0.62, over the 483 deliveries with both values' carries its caveat with it, and survives being quoted on a slide."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the build's report, line by line",
                "body": (
                    "The build's report on the delivery log starts with one line of context: 600 rows and 15 columns, of which 1 boolean, 4 categorical, 1 constant, 1 datetime, 1 identifier and 7 numeric."
                    '\n\n'
                    'Data quality comes next, with 10 notes: order_id is an identifier and country a constant; distance_km, delivery_minutes and order_value each have values outside the IQR fences and a skewness above 1; items has 1 value outside the fences; and rating is 18.7% missing. Then come the 2 decisions in the log: six 999s set to missing, and the order value of 1998.00 set to missing until checked.'
                    '\n\n'
                    'The relationships section reports three clear correlations after cleaning (0.47, 0.55 and −0.62), each with its n and caveats, the U-shape between temperature and delivery time that a correlation of −0.05 misses, with binned means from 52.2 down to 44.3 and back up to 49.8 minutes, and the split between express (28.6 minutes, 175 deliveries) and standard deliveries (55.4 minutes, 419 deliveries).'
                    '\n\n'
                    'It ends with three open questions. One gap is instructive: vehicle and driver_tenure_months, missing for East before March, are not among the notes, because 4.8% is below the 5% threshold. A human reading of Step 4 has to add them.'
                ),
            },
            "code": {
                "title": 'A four-part report generated from a table',
                "source": _CODE_REPORT,
                "explanation": 'The report finds 402 rows with 2 exact duplicates, a constant country column and 7.5% of order values missing, then records the decision to drop the duplicates, leaving 400 rows. The profiles give medians and quartiles, 46.0 minutes [40.0 to 55.0] and a value of 36.8 [23.9 to 53.4] with skewness 2.58. The warehouse means, 47.0, 47.2 and 47.9 minutes, come with their counts and standard errors.',
            },
            "practice": [
                "Add a fifth section to the build's report in Step 8 that prints, for each entry in DECISIONS, the mean and standard deviation of the affected column before and after the decision.",
                "Rewrite the finding 'East night deliveries are slowest' from Step 7 of the build as a claim, the evidence with its count, a caveat and a next step.",
                "Run the build's report functions on make_deliveries(seed=102) with the same DECISIONS. Which decision still applies, which no longer does, and how would you rewrite the second as a rule?",
                'Take an EDA notebook you have written and list the findings that would pass the four tests for inclusion. How many of its charts would remain?',
            ],
            "build_step": 8,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────
        {
            "title": 'From exploration to a testable question',
            "definition": 'A testable question states a population, an outcome, a comparison and a direction that a planned analysis can evaluate.',
            "application": "Turning 'sales differ by region' into 'is average order value higher in region A than region B this quarter?' defines both the data and the estimate.",
            "pitfall": 'Choosing the hypothesis after seeing the pattern and then testing it on the same data produces an overconfident result.',
            "objectives": [
                'Rewrite a vague exploratory observation as a question that names the population, the outcome, the comparison, the direction and the estimate.',
                'Explain, with the simulated rate of false positives, why testing a hypothesis on the data that suggested it is overconfident.',
                'Plan a confirmatory analysis on held-out or new data, with the test, the threshold and the decision it informs written down before the data are seen.',
            ],
            "sections": [
                {
                    "title": 'The anatomy of a testable question',
                    "body": (
                        "Exploration produces observations such as 'East seems slow'. A testable question pins down five things, so that a planned analysis can answer it and two analysts would compute the same number:"
                        '\n\n'
                        '- Population: which units? Standard (non-express) deliveries with a recorded time, from the North and East warehouses.'
                        '\n'
                        '- Outcome: which measurement? Delivery time in minutes, from dispatch to arrival.'
                        '\n'
                        '- Comparison: against what? East against North.'
                        '\n'
                        '- Direction: which way is the claim? East slower than North.'
                        '\n'
                        "- Estimate and period: which number, over which data? The difference in mean delivery times, East minus North, over the next quarter's deliveries."
                        '\n\n'
                        "Written out: 'For standard deliveries with a recorded time in the next quarter, is the mean delivery time higher at East than at North, and by how much?'"
                        '\n\n'
                        'Each element removes a choice that could otherwise be made after seeing the result: which deliveries to include, mean or median, which period. That is the point. An analysis with those choices open can find a difference almost anywhere; one with them fixed in advance can be wrong, and therefore tells you something when it is right.'
                    ),
                },
                {
                    "title": 'Why the data that suggested a question cannot confirm it',
                    "body": (
                        'Suppose sales in six regions are compared and the highest and lowest look different. There are 6 × 5 / 2 = 15 pairs, and the pair that caught the eye was chosen because its difference was the largest of the 15. A test that treats it as the only comparison ever considered is answering the wrong question.'
                        '\n\n'
                        'The code below measures the effect. With no real difference between any regions, testing the highest against the lowest region on the same data gives p < 0.05 in 35.3% of 1,000 trials, seven times the nominal 5%. Testing the same pair on a held-out half of the data gives 5.0%, exactly as advertised.'
                        '\n\n'
                        'Two mechanisms work together. Selection picks the largest of many noisy differences, so the chosen difference overstates whatever true difference exists. And regression to the mean follows: on new data, an extreme group tends to look less extreme, because part of what made it extreme was chance.'
                        '\n\n'
                        'Choices made after looking, such as which subgroups, which outliers to drop or which transformation to use, have the same effect even when no formal search took place. Andrew Gelman and Eric Loken called this the garden of forking paths.'
                    ),
                },
                {
                    "title": 'Ways to get an honest test',
                    "body": (
                        'An honest test needs data, or a decision, that the exploration has not touched. Four approaches are common, from the simplest to the most demanding.'
                        '\n\n'
                        '- Split before looking. Divide the data at random into an exploration part and a confirmation part, explore only the first, and test the resulting questions once on the second. The cost is precision: each part is smaller.'
                        '\n'
                        "- Use new data. Test the question on the next period's data, or on a different site. The build does this with a second simulated sample standing in for next quarter's deliveries."
                        '\n'
                        '- Pre-register. Write the question, the data, the test and the threshold down, with a date, before the confirmatory data exist or are opened.'
                        '\n'
                        '- Correct for the search. When the confirmation must use the same data, adjust for the number of comparisons that were possible, not only those reported.'
                        '\n\n'
                        'Whichever is used, the exploratory result remains useful. It supplied the question and a rough size for the effect, which is what a confirmatory analysis needs in order to plan its sample size.'
                    ),
                },
                {
                    "title": 'Planning the confirmatory analysis',
                    "body": (
                        'A short written plan turns a question into an analysis that cannot drift. It needs six entries.'
                        '\n\n'
                        '1. The question, in the five-part form of the first section.'
                        '\n'
                        '2. The data: source, period, inclusion rules, and how outliers and missing values will be handled, using the rules from the decision log rather than record-by-record choices.'
                        '\n'
                        '3. The estimate: here the difference in means, East minus North.'
                        '\n'
                        "4. The test and threshold: for example Welch's t-test, which does not assume equal variances, one-sided or two-sided as the question states, at α = 0.05."
                        '\n'
                        "5. The sample size: enough deliveries for the expected difference to be detectable. The exploration's estimate gives a first guess of the difference and its spread."
                        '\n'
                        '6. The decision: what will be done if the difference is confirmed, and what if it is not.'
                        '\n\n'
                        "The last entry is the one most often missing, and it is what makes the analysis worth running: if no result would change anything, the question does not need a test. A plan of this kind is short, and the build's final section follows it: one question, one rule for the 999s, one test, on data that played no part in choosing the question."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: from 'East seems slow' to a confirmed difference",
                "body": (
                    "Exploring the build's delivery log suggested that East is slow. Three things made the observation vague: East has very few night deliveries, the express share differs between warehouses, and the six 999s distorted the raw means."
                    '\n\n'
                    "The testable version restricts the population to standard deliveries with a known time, compares East with North, and states a direction: is the mean delivery time higher at East? On the exploration file, East's 82 standard deliveries took 5.3 minutes longer on average than North's 195. That difference suggested the question, so its p-value, 6.5 × 10⁻⁴, is not evidence; the notebook prints it only to show how convincing a number computed on the same data can look."
                    '\n\n'
                    "A second simulated sample, generated with a different seed to stand in for next quarter's deliveries, played no part in choosing the question. There, East's 75 standard deliveries took 6.4 minutes longer than North's 197, and a two-sided Welch's t-test gives p = 1.2 × 10⁻⁴. The finding replicates, as it should, because the generator builds a slower East into standard deliveries; with real data that is exactly what the test has to find out. The second estimate, not the first, is the one to report."
                    '\n\n'
                    'Had six regions been compared and the most extreme pair picked, there would have been 15 possible pairs. If each had a 5% false-positive rate and they were independent, at least one would come up with probability 1 − 0.95^15 ≈ 53.7%.'
                ),
            },
            "code": {
                "title": 'Testing the most striking difference on the same data and on a held-out half',
                "source": _CODE_QUESTION,
                "explanation": 'With six regions and no real differences, comparing the highest and lowest region on the data that chose them gives p < 0.05 in 35.3% of 1,000 trials. The same comparison on the held-out half gives 5.0%, the advertised rate. When region 0 really is better by 10, exploration picks it and the held-out test confirms it in 55.1% of trials: splitting costs power, which is why the confirmation half needs planning.',
            },
            "practice": [
                'In the final section of the build notebook, adapt east_minus_north to compare South with North and run it on make_deliveries(seed=102). Write the question in the five-part form first.',
                "Turn the observation 'late deliveries get worse ratings' into a testable question naming population, outcome, comparison, direction and estimate, and say what the missing ratings do to it.",
                'In the code above, change the number of regions from 6 to 12. Predict whether the same-data false-positive rate will rise or fall, then run it.',
                'Write a six-entry confirmatory plan for one question from your own work, including the decision each result would lead to.',
            ],
            "build_step": 8,
        },
    ],
    "references": [
        {
            "title": 'OpenIntro Statistics (free textbook)',
            "url": 'https://www.openintro.org/book/os/',
        },
        {
            "title": 'NIST/SEMATECH e-Handbook of Statistical Methods',
            "url": 'https://www.itl.nist.gov/div898/handbook/',
        },
        {
            "title": 'pandas descriptive statistics guide',
            "url": 'https://pandas.pydata.org/docs/user_guide/basics.html#descriptive-statistics',
        },
        {
            "title": 'seaborn relational plots tutorial',
            "url": 'https://seaborn.pydata.org/tutorial/relational.html',
        },
    ],
    "capstone": {
        "title": 'An exploratory report on a real dataset',
        "brief": 'Choose a public dataset, document its provenance, profile every variable, investigate missingness and extremes, and assemble a short report whose final section states one testable question and the analysis it would require.',
        "deliverables": [
            'A data dictionary and provenance note for the raw file',
            'Univariate summaries and one relationship view per question',
            'A missingness and outlier investigation with decisions recorded',
            'A report ending in a precise, testable question and its estimand',
        ],
        "rubric": [
            'Profiling covers types, ranges, missingness and duplicates',
            'Charts are chosen to match the comparison being made',
            'Anomalies are investigated rather than silently removed',
            'The final question names population, outcome and comparison',
        ],
    },
    "notebook_title": 'An exploratory analysis',
    "from_scratch": {
        "title": 'Build an automated EDA profiler',
        "summary": (
            "You build, in plain Python, a profiler that reads a raw CSV table as text, detects each column's type, summarises every column, draws histograms and frequency tables, maps missing values and their patterns, flags extreme values for investigation, measures correlations with caveats, compares groups and writes a four-part text report. Its summaries, frequency tables, histograms, skewness, correlations and group tables are checked against pandas and NumPy, and the profiler is rerun on fresh samples to show that its findings are not luck."
            '\n\n'
            'Writing each calculation yourself is how you learn what a library summary hides: a type guess that turns an order number into a quantity, a standard deviation set by six fault codes, two populations merged by wide bins, missing values that are not random, a correlation of nearly zero over a U-shape. You need Python lists, dicts and loops, basic pandas, and the lessons on summaries, missingness, outliers and correlation.'
        ),
        "notebook": {
            "path": 'introduction-to-eda/build_from_scratch.ipynb',
            "title": 'Build it from scratch: an automated EDA profiler',
            "description": 'A guided notebook in eight steps with 22 functions to write, each checked against a hidden reference: type detection, summaries, histograms, missingness patterns, outlier rules, correlations with caveats, grouped comparisons and a text report, run on a 600-row delivery log, compared with pandas, rerun on three fresh samples and ending with one question tested on a fresh sample.',
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": 'Read the raw table and detect column types',
                "goal": "Read the delivery log as strings, define what counts as missing, parse numbers safely, and decide each column's type with an explicit decision list instead of a library's guess.",
                "you_write": [
                    'is_missing(text)',
                    'parse_number(text)',
                    'detect_column_type(values, max_categories=20)',
                ],
                "check": 'The 15 columns come out as 1 identifier, 1 datetime, 1 constant, 4 categorical, 1 boolean and 7 numeric; pandas reads order_id as a number and turns 001001 into 1001.',
            },
            {
                "title": 'Univariate summaries',
                "goal": 'Compute quantiles by linear interpolation and the count, missing count, mean, standard deviation, quartiles and extremes of every numeric column.',
                "you_write": [
                    'quantile(sorted_values, q)',
                    'numeric_summary(values)',
                ],
                "check": 'Every summary matches pandas describe() to within 3.6e-15; delivery_minutes has a median of 50.5 and an IQR of 22.0 but a standard deviation of 95.97, so mean ± 1 std runs from -39.0 to 152.9 minutes.',
            },
            {
                "title": 'Distribution shape: histograms, frequency tables and skewness',
                "goal": 'Bin numeric columns exactly as np.histogram does, count categorical levels, measure skewness as pandas does, and see how the bin width hides or reveals two populations.',
                "you_write": [
                    'histogram(values, bins=10)',
                    'frequency_table(values)',
                    'skewness(values)',
                ],
                "check": 'With 10 bins over the raw delivery times, 592 fall in the first bin and 6 in the last (all 999); below 999, 10 bins show one peak and 20 bins two; skewness is 18.32 for order_value and 9.50 for delivery_minutes, equal to pandas.',
            },
            {
                "title": 'Missingness patterns',
                "goal": 'Count missing values per column, per row pattern and per group, and find what the missingness depends on.',
                "you_write": [
                    'missing_counts(columns)',
                    'missing_patterns(columns)',
                    'missing_rate_by_group(values, groups)',
                ],
                "check": 'vehicle and driver_tenure_months are missing together in 29 rows, all East orders from January and February; a rating is missing after 14.1% of on-time deliveries and 40.4% of late ones.',
            },
            {
                "title": 'Outliers as questions',
                "goal": "Flag extreme values with Tukey's fences and the modified z-score, trace each one to its record, and log a decision for each.",
                "you_write": [
                    'iqr_fences(values, k=1.5)',
                    'modified_z_scores(values)',
                ],
                "check": 'Both rules flag the same 9 delivery times: six 999s from South on 2026-04-14 and three long trips of 100, 124 and 136 minutes; order 001001 is worth 666.00 per item against 67.83 for the next highest.',
            },
            {
                "title": 'Correlation with caveats',
                "goal": 'Compute pairwise-complete Pearson and Spearman correlations, attach caveats when they disagree or rest on few rows, and find a curved relationship with binned means.',
                "you_write": [
                    'pearson(x, y)',
                    'average_ranks(values)',
                    'spearman(x, y)',
                    'correlation_caveats(r, rho, n, n_rows, gap=0.1, min_share=0.9)',
                    'binned_means(x, y, n_bins=5)',
                ],
                "check": 'Distance and delivery time give r = 0.087 and rho = 0.343 raw and r = 0.469 after the decision log; temperature gives r = -0.049 while its binned means run 52.2, 45.4, 44.3, 45.7 and 49.8 minutes.',
            },
            {
                "title": 'Grouped bivariate summaries',
                "goal": 'Summarise a numeric column within groups with counts and spread, and compare categorical columns with row percentages.',
                "you_write": [
                    'group_summary(values, groups)',
                    'crosstab_row_percent(rows, cols)',
                ],
                "check": 'East night is slowest at 63.2 minutes from only 5 deliveries (standard error 4.4); 37.0% of app orders, 27.8% of web orders and 7.2% of phone orders are express; both tables match pandas to 7.1e-15.',
            },
            {
                "title": 'Assemble the report',
                "goal": 'Profile each raw column according to its type, turn the profiles into coded data-quality notes, and print a four-part report.',
                "you_write": [
                    'profile_column(name, raw_values)',
                    'quality_notes(profiles, n_rows, missing_threshold=5.0, skew_threshold=1.0)',
                ],
                "check": 'The report lists 10 data-quality notes and 2 logged decisions, three correlations after cleaning (0.47, 0.55 and -0.62), the U-shape, and express against standard deliveries at 28.6 and 55.4 minutes.',
            },
        ],
        "outcome": "The profiler's 21 summary, frequency and correlation comparisons agree with pandas to within 1.1e-14, it finds the same column types, the six 999s and the vehicle missingness block on three fresh samples, and the question it suggests, whether East's standard deliveries are slower than North's, replicates on a second simulated sample standing in for next quarter's data, with a difference of 6.4 minutes (two-sided Welch p = 1.2e-4).",
    },
}
