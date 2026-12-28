"""Course 20: Feature Engineering.

See ``datascience.academy.ml_courses`` for the detailed lesson format and the
``from_scratch`` build. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_TYPES = '''import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import OneHotEncoder

rng = np.random.default_rng(0)
n = 2000
region = rng.integers(0, 40, n)                     # 40 postal districts coded 0..39
effect = rng.normal(0, 10, 40)                      # each district has its own level, in no order
price = 200 + effect[region] + rng.normal(0, 5, n)
X_code = region.reshape(-1, 1).astype(float)        # the code used as a number
X_onehot = OneHotEncoder(sparse_output=False).fit_transform(region.reshape(-1, 1))
for name, X in (("district code as a number", X_code), ("one-hot districts", X_onehot)):
    r2 = cross_val_score(LinearRegression(), X, price, cv=5, scoring="r2").mean()
    print(f"{name:26s} 5-fold R2 = {r2:6.3f}  ({X.shape[1]} column{'s' if X.shape[1] > 1 else ''})")

rating = rng.integers(1, 6, n)                      # a 1-5 star rating: ordered, unevenly spaced in effect
spend = np.select([rating <= 2, rating == 3], [20.0, 25.0], 60.0) + rng.normal(0, 4, n)
X_num = rating.reshape(-1, 1).astype(float)
X_levels = OneHotEncoder(sparse_output=False).fit_transform(rating.reshape(-1, 1))
for name, X in (("rating as a number", X_num), ("rating as 5 levels", X_levels)):
    r2 = cross_val_score(LinearRegression(), X, spend, cv=5, scoring="r2").mean()
    print(f"{name:26s} 5-fold R2 = {r2:6.3f}")
print("mean spend by rating:", [round(float(spend[rating == r].mean()), 1) for r in range(1, 6)])
'''

_CODE_ENCODING = '''import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(1)
n, m = 4000, 10.0                                    # rows, smoothing strength
df = pd.DataFrame({"merchant": rng.integers(0, 2000, n).astype(str)})   # about 2 rows per merchant
df["y"] = (rng.random(n) < 0.3).astype(int)         # the label is independent of the merchant
train, test = df.iloc[:3000], df.iloc[3000:]
print(f"one-hot would add {train['merchant'].nunique()} columns for {len(train)} rows")


def encode(fit_rows, apply_rows):
    prior = fit_rows["y"].mean()
    stats = fit_rows.groupby("merchant")["y"].agg(["sum", "count"])
    codes = (stats["sum"] + m * prior) / (stats["count"] + m)
    return apply_rows["merchant"].map(codes).fillna(prior).to_numpy()


in_sample = encode(train, train)                     # each row's own label is inside its code
fold = np.arange(len(train)) % 5
oof = np.empty(len(train))
for f in range(5):                                   # out-of-fold: a row is encoded by the other folds
    oof[fold == f] = encode(train[fold != f], train[fold == f])
print(f"training AUC, in-sample code: {roc_auc_score(train['y'], in_sample):.3f}")
print(f"training AUC, out-of-fold:    {roc_auc_score(train['y'], oof):.3f}")
print(f"test AUC, code fitted on all training rows: {roc_auc_score(test['y'], encode(train, test)):.3f}")
'''

_CODE_SCALING = '''import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(3)
n = 1000
revenue = rng.normal(50_000, 15_000, n)               # in currency units: noise for this label
ratio = rng.uniform(0, 1, n)                          # bounded by one: carries the signal
y = (ratio + rng.normal(0, 0.15, n) > 0.5).astype(int)
X = np.column_stack([revenue, ratio])
knn = KNeighborsClassifier(n_neighbors=15)
raw = cross_val_score(knn, X, y, cv=5).mean()
scaled = cross_val_score(make_pipeline(StandardScaler(), knn), X, y, cv=5).mean()
print(f"k-NN accuracy, raw columns {raw:.3f}; standardised inside the pipeline {scaled:.3f}")
print(f"column standard deviations: revenue {revenue.std():,.0f}, ratio {ratio.std():.3f}")

leaky = cross_val_score(knn, StandardScaler().fit_transform(X), y, cv=5).mean()
print(f"scaler fitted on all rows before CV {leaky:.3f} (difference {leaky - scaled:+.3f})")
s = StandardScaler().fit(X[:800])                     # the first 800 rows as a training set
print(f"revenue mean: training rows {s.mean_[0]:,.0f}, all rows {X[:, 0].mean():,.0f}")
'''

_CODE_SHAPE = '''import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(4)
n = 5000
age = rng.uniform(0, 15, n)                                   # vehicle age in years
claim = np.exp(7.0 + 0.08 * age + rng.normal(0, 0.9, n))      # multiplicative noise: heavy right skew
X = age.reshape(-1, 1)
for name, target in (("raw claim", claim), ("log1p(claim)", np.log1p(claim))):
    resid = target - LinearRegression().fit(X, target).predict(X)
    top = np.sort(resid ** 2)[::-1]
    print(f"{name:13s} target skew {stats.skew(target):5.2f}, residual skew {stats.skew(resid):5.2f}, "
          f"largest 1% of squared residuals = {top[: n // 100].sum() / top.sum():.0%} of the total")
slope = LinearRegression().fit(X, np.log(claim)).coef_[0]
print(f"slope on the log scale {slope:.4f}: each year multiplies the claim by {np.exp(slope):.4f}")

counts = np.array([0, 0, 1, 3, 12, 250])
with np.errstate(divide="ignore"):
    print("log:", np.log(counts).round(2), "| log1p:", np.log1p(counts).round(2))
change = np.array([-40.0, -3.0, 0.0, 2.0, 15.0, 400.0])       # a signed quantity
yj, lam = stats.yeojohnson(change)
print(f"Yeo-Johnson handles signs and zero: lambda {lam:.3f}, values {yj.round(2)}")
'''

_CODE_INTERACTIONS = '''import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(5)
n = 3000
premium = rng.random(n) < 0.4
price = np.where(premium, rng.normal(100, 15, n), rng.normal(40, 10, n))
promo = (rng.random(n) < 0.3).astype(float)
lift = np.where(premium, 30.0, 5.0)                            # discounts lift premium demand far more
demand = 200 - 0.5 * price + 20 * premium + lift * promo + rng.normal(0, 10, n)
base = np.column_stack([price, promo, premium])
models = {
    "main effects only": base,
    "+ price x promo": np.column_stack([base, price * promo]),
    "+ promo x premium": np.column_stack([base, promo * premium]),
}
for name, X in models.items():
    r2 = cross_val_score(LinearRegression(), X, demand, cv=5, scoring="r2").mean()
    print(f"{name:18s} 5-fold R2 {r2:.4f}")
fit = LinearRegression().fit(models["+ promo x premium"], demand)
print(f"promo effect: budget {fit.coef_[1]:.1f}, premium {fit.coef_[1] + fit.coef_[3]:.1f}")
fit = LinearRegression().fit(models["+ price x promo"], demand)
for p in (40, 100):
    print(f"price x promo model, promo effect at price {p}: {fit.coef_[1] + fit.coef_[3] * p:.1f}")
print(f"prices overlap: budget up to {price[~premium].max():.0f}, premium from {price[premium].min():.0f}")
'''

_CODE_TEMPORAL = '''import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

rng = np.random.default_rng(6)
days = np.arange(730)
level = 100 + np.cumsum(rng.normal(0, 2, 730))                  # a drifting level (random walk)
weekly = 8 * np.sin(2 * np.pi * days / 7)
sales = level + weekly + rng.normal(0, 3, 730)

day_index = days.reshape(-1, 1).astype(float)                    # "when" as a feature
for name, cv in (("random 5-fold", KFold(5, shuffle=True, random_state=0)), ("time-ordered 5-fold", TimeSeriesSplit(5))):
    r2 = cross_val_score(KNeighborsRegressor(5), day_index, sales, cv=cv, scoring="r2").mean()
    print(f"k-NN on the day number, {name:20s} R2 {r2:7.3f}")

# Predict tomorrow's sales from features known today
t = np.arange(7, 728)
trailing = np.array([sales[i - 6:i + 1].mean() for i in t])     # days t-6..t: available at t
centred = np.array([sales[i - 3:i + 4].mean() for i in t])      # days t-3..t+3: includes tomorrow
dow = np.column_stack([np.sin(2 * np.pi * (t + 1) / 7), np.cos(2 * np.pi * (t + 1) / 7)])
target = sales[t + 1]
for name, f in (("trailing 7-day mean", trailing), ("centred 7-day mean", centred)):
    X = np.column_stack([sales[t], f, dow])
    r2 = cross_val_score(LinearRegression(), X, target, cv=TimeSeriesSplit(5), scoring="r2").mean()
    print(f"tomorrow from today's sales + {name:20s} time-ordered R2 {r2:.3f}")
'''

_CODE_TEXT = '''from sklearn.feature_extraction.text import CountVectorizer

train = ["not happy with the app", "happy with the app", "the app is slow", "cancel my plan",
         "not slow at all", "great app thanks", "app crashed again", "happy with support"]
test = ["refund please the app crashed", "not happy at all"]

plain = CountVectorizer().fit(train)
stops = CountVectorizer(stop_words="english").fit(train)
pairs = CountVectorizer(stop_words="english", ngram_range=(1, 2)).fit(train)
bigram = CountVectorizer(ngram_range=(1, 2)).fit(train)
for name, v in (("plain", plain), ("stop words", stops), ("stop words + bigrams", pairs), ("bigrams", bigram)):
    a, b = v.transform(["not happy with the app", "happy with the app"]).toarray()
    print(f"{name:21s} {len(v.vocabulary_):2d} terms; 'not happy...' and 'happy...' identical: {bool((a == b).all())}")
print("stop-word vocabulary:", sorted(stops.vocabulary_))

everything = CountVectorizer().fit(train + test)                  # fitted on train and test together
leaked = sorted(set(everything.vocabulary_) - set(plain.vocabulary_))
print(f"terms that exist only because test text was used in fit: {leaked}")
row = plain.transform(test[:1]).toarray()[0]
print(f"'{test[0]}' with the training vocabulary keeps {row.sum()} of 5 tokens")
'''

_CODE_LEAKAGE = '''import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

def make(n, seed):              # one weak real signal with missing values, and a store id with no signal
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(1.5 - 0.8 * x))).astype(int)
    x[rng.random(n) < 0.2] = np.nan
    return pd.DataFrame({"x": x, "store": rng.integers(0, 1500, n), "y": y})

def features(rate_rows, median_rows, rows):     # a smoothed store churn rate and median imputation
    stats = rate_rows.groupby("store")["y"].agg(["sum", "count"])
    prior = rate_rows["y"].mean()
    code = (stats["sum"] + 10 * prior) / (stats["count"] + 10)
    return np.column_stack([rows["x"].fillna(median_rows["x"].median()), rows["store"].map(code).fillna(prior)])

data, fresh = make(3000, 0), make(20000, 1)
protocols = {"leak-free": (False, False), "imputer on all rows": (False, True), "store rate on all rows": (True, False)}
for name, (rate_all, median_all) in protocols.items():
    scores = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(data, data["y"]):
        train, valid = data.iloc[tr], data.iloc[va]
        r, m = (data if rate_all else train), (data if median_all else train)
        model = LogisticRegression().fit(features(r, m, train), train["y"])
        scores.append(roc_auc_score(valid["y"], model.predict_proba(features(r, m, valid))[:, 1]))
    print(f"CV AUC, {name:23s} {np.mean(scores):.3f}")
model = LogisticRegression().fit(features(data, data, data), data["y"])
print(f"the same model on 20,000 fresh rows: AUC {roc_auc_score(fresh['y'], model.predict_proba(features(data, data, fresh))[:, 1]):.3f}")
'''

_CODE_SELECTION = '''import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(9)
X = rng.normal(size=(150, 3000))              # 3000 candidate features of pure noise
y = rng.integers(0, 2, 150)                   # a label unrelated to all of them
cv = StratifiedKFold(5, shuffle=True, random_state=0)

chosen = SelectKBest(f_classif, k=15).fit(X, y).get_support()           # selection on all 150 rows
outside = cross_val_score(LogisticRegression(), X[:, chosen], y, cv=cv, scoring="roc_auc").mean()
inside = cross_val_score(make_pipeline(SelectKBest(f_classif, k=15), LogisticRegression()),
                         X, y, cv=cv, scoring="roc_auc").mean()
print(f"select 15 of 3000 on all rows, then CV:  AUC {outside:.3f}")
print(f"selection inside each training fold:     AUC {inside:.3f}")

picked = []
for tr, _ in cv.split(X, y):                  # how stable is the selection across folds?
    picked.append(set(np.flatnonzero(SelectKBest(f_classif, k=15).fit(X[tr], y[tr]).get_support())))
common = set.intersection(*picked)
print(f"features chosen in all 5 folds: {len(common)}; in at least one fold: {len(set.union(*picked))}")

y2 = (X[:, :5].sum(axis=1) + rng.normal(0, 1.5, 150) > 0).astype(int)     # now columns 0-4 really matter
real = [int(SelectKBest(f_classif, k=15).fit(X[tr], y2[tr]).get_support()[:5].sum()) for tr, _ in cv.split(X, y2)]
print(f"with 5 real features: real ones among the 15 chosen, per fold: {real}")
'''

_CODE_CONTRACT = '''import hashlib
import json

import numpy as np

contract = {
    "feature": "days_since_last_login", "entity": "customer_id", "source": "auth.login_events",
    "definition": "days from the last login strictly before t to t; null if none",
    "as_of": "t = prediction time; events at or after t are excluded",
    "freshness": "recomputed nightly at 02:00 from events up to 00:00",
    "excludes": "admin accounts", "owner": "growth team", "version": "2.1.0",
}

def fingerprint(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]

print("fingerprint:", fingerprint(contract))
edited = dict(contract, definition="days from the last login up to and including t to t; null if none")
print("one word changed:", fingerprint(edited))

rng = np.random.default_rng(10)
train = rng.gamma(2, 3, 5000)                           # training values of the raw feature
mean, sd = train.mean(), train.std()                    # fitted once, stored with the model
batch = rng.gamma(2, 3, 8)                              # a serving request
shared = (batch - mean) / sd                            # serving with the stored parameters
rewritten = (batch - batch.mean()) / batch.std(ddof=1)  # serving re-implemented from the docs
print(f"stored mean {mean:.3f} and sd {sd:.3f}; request batch mean {batch.mean():.3f} and sd {batch.std(ddof=1):.3f}")
print(f"parity check, largest |shared - re-implemented| = {np.abs(shared - rewritten).max():.3f} standard deviations")
'''

SPEC = {
    "number": 20,
    "id": 'feature-engineering',
    "title": 'Feature Engineering',
    "level": 'Intermediate',
    "track": 'Machine learning',
    "description": 'Features decide much of what a model can learn, so this course treats their construction as a design problem with correctness requirements. You will encode categorical data, scale and transform inputs, build interaction, temporal and text features, and guard against the leakage that inflates validation scores. The final lesson turns the work into a documented, versioned feature contract that training and serving can share.',
    "prerequisites": [
        'pandas Fundamentals or equivalent.',
        'Data Cleaning or equivalent.',
        'Statistics Fundamentals or equivalent.',
    ],
    "prerequisite_courses": [
        'pandas-fundamentals',
        'data-cleaning',
        'statistics-fundamentals',
    ],
    "outcomes": [
        "Choose encodings and scalings that match each feature's type and the model's assumptions",
        'Build interaction, temporal and text features from raw event and document data',
        'Detect and prevent target and temporal leakage in a feature pipeline',
        'Document a versioned feature set that training and serving can share',
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Feature types and model assumptions',
            "definition": 'A feature is a measurable input to a model, and its type, whether numeric, categorical, ordinal, temporal, text or derived, determines which transformations and models are valid.',
            "application": "Separating a customer's tenure in months, plan tier and signup weekday highlights that only the first is continuous and the other two need encoding.",
            "pitfall": 'Treating an ordinal rating or a postal code as a continuous number imposes an order or distance the values do not have.',
            "objectives": [
                'Classify each column of a table as numeric, count, binary, nominal, ordinal, temporal, text or identifier, and state which arithmetic each type supports.',
                "Explain what linear models, distance-based models and tree ensembles assume about their inputs, and choose an encoding that respects both the feature's type and the model.",
                'Measure with cross-validated R² what it costs to give a linear model a nominal code, or an unevenly spaced ordinal scale, as if it were a continuous number.',
            ],
            "sections": [
                {
                    "title": 'What each type allows',
                    "body": (
                        "A feature's type is a claim about which operations on its values mean something. The classical measurement scales described by the psychologist S. S. Stevens make this precise:"
                        '\n\n'
                        '- Nominal: only equality means something. Payment method, postcode, product code. Two customers share a postcode or they do not; postcode 2040 is not twice postcode 1020, nor between anything.'
                        '\n'
                        '- Ordinal: order means something, distances do not. Plan tier (basic < standard < premium), a 1-5 star rating, an education level. The step from 1 to 2 stars need not equal the step from 4 to 5.'
                        '\n'
                        '- Interval: differences mean something, ratios do not, because the zero is arbitrary. Temperature in °C, a calendar date.'
                        '\n'
                        '- Ratio: differences and ratios both mean something, and zero means none. Tenure in days, a fee, spend, a number of calls.'
                        '\n\n'
                        'Data science adds types the scales do not name. Binary flags are the simplest category. Counts are ratio-scale but discrete and often skewed. Timestamps are interval-scale and also carry cycles: hours, weekdays, seasons. Free text needs its own representation. Identifiers look numeric but label an entity and carry no quantity at all. A derived feature inherits the type of the operation that made it: the ratio of two ratio-scale columns is ratio-scale, a bin index is ordinal.'
                    ),
                },
                {
                    "title": 'What models assume about their inputs',
                    "body": (
                        '- Linear and logistic regression form a weighted sum β₀ + Σ βⱼxⱼ. Each numeric input gets one slope, so the model assumes that moving from 1 to 2 has the same effect as moving from 4 to 5, and that separate effects add up. A nominal variable coded 0, 1, 2 gets one slope across an arbitrary order; one-hot columns give each level its own coefficient.'
                        '\n'
                        "- Distance-based methods (k-nearest neighbours, k-means, kernel methods on Euclidean distance) compare rows through √Σⱼ (xᵢⱼ − xₖⱼ)². Every column's units enter the distance, so scale matters, and a code difference of 7 between two postcodes counts as a real distance."
                        '\n'
                        '- Decision trees and their ensembles split one feature at a threshold, x ≤ c. They use only the order of numeric values, so a strictly increasing transformation leaves the possible partitions of the training rows unchanged. A tree can isolate the levels of an integer-coded nominal feature with several splits, which is why such codes often work tolerably for trees, at the cost of more splits.'
                        '\n'
                        '- Naive Bayes and other probabilistic models need a likelihood per feature: a categorical distribution for a nominal feature, a density for a continuous one.'
                        '\n\n'
                        'The type says what the values mean; the model says what it will do with them. An encoding is right only if it respects both.'
                    ),
                },
                {
                    "title": 'Recording types in a schema',
                    "body": (
                        'Types are not something a library can reliably infer. pandas reads a postcode written 01234 as the integer 1234, dropping the leading zero and turning a label into a quantity, and a 1-5 rating arrives as an integer column indistinguishable from a count. Write the types down instead, as a schema that names every column, its type, its allowed values or range, and the encoding it gets.'
                        '\n\n'
                        'The schema then drives the pipeline. In Step 8 of the build notebook each block lists its columns and its steps: tenure, fee, support calls and the 28-day login count go to a scaler; spend and recency to a logarithm, an imputer and a scaler; plan and payment to one-hot encoding; postcode, a nominal column with about 300 levels, to target encoding; the ticket text to a bag-of-words; the weekend flag passes through unchanged. Routing by declared type, rather than by whatever dtype was guessed on import, is what keeps an identifier out of the scaler and a postcode out of a linear slope.'
                        '\n\n'
                        'A schema also catches change. A new plan tier or a rating of 6 violates it before a model silently mis-encodes the new value.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: typing the churn table',
                "body": (
                    "The build notebook's customer table has 3000 rows at the prediction moment, 1 June 2026. Typing each column before modelling:"
                    '\n\n'
                    '- tenure_days: ratio-scale, 1085 distinct values from 20 to 1199 days; scale it.'
                    '\n'
                    '- monthly_fee, spend_90d: ratio-scale; spend is skewed and sometimes missing (Lesson 4).'
                    '\n'
                    '- support_calls: a count.'
                    '\n'
                    '- plan: ordinal. Churn rates are 0.273 for basic (1543 customers), 0.168 for standard (1025) and 0.176 for premium (432): not even monotone, so a single slope for an ordinal code is an assumption to test.'
                    '\n'
                    '- payment: nominal, four levels; invoice customers churn at 0.314 against 0.207 to 0.217 for the others.'
                    '\n'
                    '- postcode: nominal, codes PC000 to PC299. Read as the numbers 0 to 299, the digits correlate with churn at r = −0.0096 and score an AUC of 0.478 on the validation rows, no better than guessing. Treated as a category and target-encoded (Step 3), the same column scores 0.636.'
                    '\n'
                    '- signup_date: temporal; it yields tenure and a weekend flag.'
                    '\n'
                    '- ticket_text: text, empty for 40.3% of customers.'
                    '\n'
                    '- customer_id: an identifier, never a feature.'
                ),
            },
            "code": {
                "title": 'A nominal code and an ordinal scale used as numbers',
                "source": _CODE_TYPES,
                "explanation": 'Forty postal districts with unrelated price levels: used as one numeric column, the district code gives a 5-fold R² of −0.004, worse than predicting the mean; as 40 one-hot columns it reaches 0.763. The star rating is ordered, but its effect jumps between 3 and 4 stars (mean spend 19.9, 20.3, 25.1, 60.1, 60.1): one slope gives R² 0.771, five levels 0.957. Order alone does not justify equal spacing.',
            },
            "practice": [
                "In Step 8 of the build notebook, list the block that each column of frame goes to and justify each routing by the column's type. Which column would break the model if it were routed to the scaler as a number?",
                'Replace the district effects in the code above with effect = np.linspace(-15, 15, 40), an effect that really is ordered and evenly spaced. Predict the R² of the numeric code before running it, then check.',
                'Write a schema for a dataset you know: every column with its measurement scale, its allowed values or range, and the encoding you would give it for a linear model and for a tree ensemble.',
                "Run Exercise 1 of the build notebook and explain why one ordinal plan code scores 0.8749 against 0.8748 for one-hot, although the plan's raw churn rates (0.273, 0.168, 0.176) are not monotone.",
            ],
            "build_step": 2,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Encoding categorical variables',
            "definition": 'Categorical encoding converts labels into numeric representations, such as one-hot columns for unordered categories or ordinal codes for a defined order.',
            "application": 'One-hot encoding a payment method with four levels lets a linear model estimate a separate effect per method, while target encoding suits a high-cardinality merchant identifier.',
            "pitfall": 'One-hot encoding thousands of unique values creates a sparse matrix that overfits, and target encoding computed on the training rows without out-of-fold statistics leaks the target.',
            "objectives": [
                'Implement one-hot, ordinal and smoothed target encoding, and state what each lets a linear model estimate.',
                'Write the smoothed target encoding as a weighted average of the category mean and the prior, and compute it by hand for small categories.',
                'Show by measurement why target encoding must be cross-fitted, using an identifier with no signal, and implement out-of-fold encoding as in Step 3 of the build.',
            ],
            "sections": [
                {
                    "title": 'One-hot and ordinal codes',
                    "body": (
                        'One-hot (dummy) encoding creates one 0/1 column per category. In a linear model with an intercept the K columns sum to 1 in every row, so they are perfectly collinear with the intercept and an unregularised fit has no unique solution. The usual remedy drops one category, the reference level, so that each remaining coefficient is a difference from that level. A regularised model can keep all K columns, and the penalty picks one solution.'
                        '\n\n'
                        'Ordinal encoding maps the levels to integers in a stated order and uses one column. It is right when the effect moves in one direction across the levels and is roughly evenly spaced, and it saves K − 1 columns. It is wrong for a nominal variable, where it invents an order. The order must be given explicitly: sorting plan names alphabetically gives basic < premium < standard.'
                        '\n\n'
                        'At prediction time a category never seen in training needs a rule: an error, a row of zeros (scikit-learn\'s handle_unknown="ignore"), or an explicit \'other\' level. Rare levels can be merged into one \'infrequent\' level before encoding, which OneHotEncoder\'s min_frequency option does, so that no column is estimated from a handful of rows.'
                        '\n\n'
                        'Tree models treat the two encodings differently. An integer code lets a tree group consecutive codes with one split; one-hot columns let it isolate one level per split.'
                    ),
                },
                {
                    "title": 'Target encoding and its smoothing',
                    "body": (
                        'For a category c with n_c training rows and target sum S_c, the plain target encoding is the category mean S_c / n_c. For small categories that mean is mostly noise: a merchant seen once has a mean of exactly 0 or 1. Smoothing shrinks it towards the training mean ȳ with a strength m ≥ 0:'
                        '\n\n'
                        '    enc(c) = (S_c + m·ȳ) / (n_c + m) = λ_c · S_c / n_c + (1 − λ_c) · ȳ'
                        '\n'
                        '    λ_c = n_c / (n_c + m)'
                        '\n\n'
                        'The constant m acts like m extra rows at the prior: a category needs m rows of its own before its mean gets half the weight. With m = 0 the encoding is the raw mean; as m grows every category approaches ȳ. For a binary target this is the posterior mean of the category\'s rate under a Beta prior with mean ȳ and strength m. scikit-learn\'s TargetEncoder uses exactly this formula when smooth is a number, and with smooth="auto" estimates the amount of shrinkage from the data instead.'
                        '\n\n'
                        'One column replaces K, whatever the number of levels, which is why target encoding suits merchants, postcodes and other identifiers with thousands of values. The price is that the encoding is computed from the labels. It is a fitted parameter of the most dangerous kind.'
                    ),
                },
                {
                    "title": 'Why cross-fitting is necessary',
                    "body": (
                        "If the training rows are encoded with statistics that include their own labels, each code carries its row's label. Take m = 10 and ȳ = 0.3. A merchant with a single row gets (1 + 3)/11 = 0.3636 if that row churned and 3/11 = 0.2727 if it did not, so every singleton churner scores above every singleton non-churner. On those rows the code is a perfect predictor, and a fake one: a model trained on it gives the column a weight that will not hold on new rows, whose codes come from other customers."
                        '\n\n'
                        "Cross-fitting removes each row's own label. Split the training rows into k folds and encode the rows of fold f with statistics from the other k − 1 folds. Validation rows, test rows and production traffic are encoded with statistics from all training rows. This is what TargetEncoder.fit_transform does internally, and why it gives different values from fit followed by transform on the same rows."
                        '\n\n'
                        "Keep two mistakes apart. Encoding before the cross-validation split leaks validation labels into the features and inflates the cross-validated score. Encoding inside each training fold but without cross-fitting does not inflate that score directly; it lets the model over-trust the code. In the build notebook's audit, with weak smoothing (m = 1), it lowered the fresh-sample AUC from 0.8844 to 0.8778."
                    ),
                },
                {
                    "title": 'Choosing an encoding',
                    "body": (
                        '- A nominal column with a few dozen levels at most: one-hot, with rare levels merged.'
                        '\n'
                        '- An ordered column whose effect moves in one direction: an ordinal code, checked against one-hot by cross-validation.'
                        '\n'
                        '- Many levels or an identifier: cross-fitted target encoding; or frequency encoding, which replaces each level by its count and uses no labels; or hashing, which maps levels to a fixed number of columns through a hash function, so that unrelated levels share a column when they collide.'
                        '\n'
                        "- Tree ensembles: integer codes often work, and some implementations handle categories natively, such as scikit-learn's HistGradientBoostingClassifier with categorical_features."
                        '\n\n'
                        'Whatever the choice, compare encodings on held-out rows, never on the rows that fitted them. In Step 3 of the build notebook, postcode alone scores an AUC of 0.750 on the training rows when encoded in-sample, 0.585 out of fold and 0.636 on the validation rows. Only the last two numbers describe what postcode is worth.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: smoothing, and the singleton leak',
                "body": (
                    'With a training churn rate ȳ = 0.3 and m = 10, the smoothed code of a category depends on its target sum S and size n:'
                    '\n\n'
                    '- S = 2, n = 3: (2 + 3)/13 = 0.3846, against a plain mean of 0.667;'
                    '\n'
                    '- S = 2, n = 2: 5/12 = 0.4167; S = 1, n = 2: 4/12 = 0.3333; S = 0, n = 2: 3/12 = 0.2500;'
                    '\n'
                    '- S = 1, n = 1: 4/11 = 0.3636; S = 0, n = 1: 3/11 = 0.2727.'
                    '\n\n'
                    "Smoothing pulls every small category most of the way back to 0.3, but it cannot remove the ordering: in-sample, a churner's own label always raises its category's code. In the code below, the 3000 training rows contain 1547 merchants, 622 of them seen only once and 544 seen twice. The label was generated independently of the merchant, so the true AUC of any merchant code is 0.5. Encoded in-sample, the code reaches a training AUC of 0.904. Out of fold, where each row's code comes from the other four folds, it scores 0.481, and on the 1000 test rows 0.504. A model that trusted the 0.904 would learn a large weight for a column that knows nothing."
                ),
            },
            "code": {
                "title": 'A merchant identifier with no signal, encoded three ways',
                "source": _CODE_ENCODING,
                "explanation": 'The 3000 training rows contain 1547 merchants, so one-hot encoding would add 1547 columns. The label is independent of the merchant, yet the in-sample smoothed code scores a training AUC of 0.904. Out of fold, the same code scores 0.481, and fitted on all training rows and applied to the 1000 test rows it scores 0.504: no signal, as built. The 0.904 is the label leaking through the code.',
            },
            "practice": [
                'Implement fit_target_encoder and oof_target_encode in Step 3 of the build notebook and confirm that your out-of-fold codes equal TargetEncoder.fit_transform to rounding error.',
                'Set m = 0 in the code above. What does the in-sample training AUC become, and why do the singleton merchants now separate the classes perfectly?',
                'Compute by hand the code of a category with 5 rows and 4 churners when ȳ = 0.2 and m = 10, and the weight λ that its own mean receives.',
                'For a table with 50,000 product codes, compare one-hot, frequency, hashing and target encoding on memory, on the handling of new codes and on leakage risk.',
            ],
            "build_step": 3,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Scaling and normalisation',
            "definition": 'Scaling puts numeric features on comparable ranges, using standardisation to zero mean and unit variance or min-max scaling to a fixed interval.',
            "application": 'Distance-based models such as k-nearest neighbours and regularised linear models need standardisation so a revenue column in thousands does not dominate a ratio bounded by one.',
            "pitfall": 'Fitting the scaler on the full dataset before splitting leaks test-set information into training, and tree-based models usually do not need scaling at all.',
            "objectives": [
                'Compute standardised and min-max scaled values by hand with the population standard deviation, and explain why new rows can fall outside [0, 1].',
                'Explain why k-nearest neighbours, regularised linear models and gradient-based training depend on feature scale while tree ensembles do not.',
                'Fit a scaler on training rows only, inside a pipeline, and measure how much a scaler fitted on all rows changes a cross-validated score, as Step 1 of the build does.',
            ],
            "sections": [
                {
                    "title": 'Standardisation, min-max and robust scaling',
                    "body": (
                        'Three common scalings, each fitted on the training rows of one column:'
                        '\n\n'
                        '    standardisation:  z = (x − μ) / σ,   μ = (1/n) Σ xᵢ,   σ = √((1/n) Σ (xᵢ − μ)²)'
                        '\n'
                        '    min-max:          x′ = (x − min) / (max − min)'
                        '\n'
                        '    robust:           r = (x − median) / IQR'
                        '\n\n'
                        "Standardisation gives zero mean and unit variance on the training rows. It does not change the shape of the distribution: a skewed column stays skewed. Note that σ divides by n, as scikit-learn's StandardScaler does; pandas' .std() divides by n − 1, a small difference that becomes a bug when two systems disagree about it."
                        '\n\n'
                        'Min-max scaling maps the training range onto [0, 1]. One extreme value compresses all the others into a narrow band, and new rows beyond the training range map outside [0, 1], which is correct: it tells the model it is extrapolating. Robust scaling with the median and the interquartile range is barely moved by outliers.'
                        '\n\n'
                        'All three are affine maps, a shift and a rescale per column, so they keep the order of values and the relative spacing within each column. Normalisation sometimes means something else: scaling each row to unit length, as done for text vectors in Lesson 7.'
                    ),
                },
                {
                    "title": 'Which models need scaling, and why',
                    "body": (
                        '- Distance-based models (k-nearest neighbours, k-means, kernel methods) sum squared differences across columns. A column measured in thousands dominates one bounded by 1: in the code below, unscaled k-NN accuracy is 0.497 and standardised 0.892.'
                        '\n'
                        "- Regularised linear models penalise λ Σ βⱼ² (ridge) or λ Σ |βⱼ| (lasso). A coefficient's size depends on its column's units: income in pounds needs a coefficient 1000 times smaller than income in thousands for the same effect, and so pays a different penalty. Standardising lets the penalty compare effects per standard deviation."
                        '\n'
                        '- Gradient-based training, as in logistic regression solvers and neural networks, converges slowly when columns have very different scales, because the loss surface becomes long and narrow.'
                        '\n'
                        '- Unregularised least squares gives the same predictions with or without scaling; only the coefficients change, absorbing the units.'
                        '\n'
                        '- Trees and tree ensembles split on x ≤ c, which depends only on the order of values. A strictly increasing transformation leaves the possible partitions of the training rows unchanged. Thresholds are usually placed midway between neighbouring training values, so after a non-linear monotone transformation, new values falling between two training values can land on the other side of a split; after an affine scaling they cannot.'
                    ),
                },
                {
                    "title": 'Fitting the scaler without leaking',
                    "body": (
                        "A scaler's parameters (mean, standard deviation, minimum, maximum, median, interquartile range) are learned, so they belong to the training rows. Fit on the training rows, store the parameters, and apply them unchanged to validation rows, test rows and production requests. Inside cross-validation the scaler is refitted in every fold; a pipeline does that automatically."
                        '\n\n'
                        'How much does fitting on all rows matter? Usually little. A mean over thousands of rows hardly moves when a few hundred are added: in Step 1 of the build notebook, using all 3000 rows instead of 2400 moved the mean tenure from 623.12 to 622.49 days, and in the audit at the end of the notebook, fitting every scaler, imputer, bin edge and vocabulary on all rows changed the cross-validated AUC from 0.8812 to 0.8810. The code below shows the same, 0.892 either way.'
                        '\n\n'
                        'Small is not zero. With few rows, with min-max scaling driven by a single extreme, or with a time-ordered split in which the scaler would learn the future level of a drifting variable, the effect grows. Following the rule costs nothing once the scaler sits in a pipeline. One more rule follows from the same logic: a serving system must never refit a scaler on a batch of requests (Lesson 10).'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: five monthly fees',
                "body": (
                    'Five training customers pay 9.99, 14.99, 24.99, 12.48 and 21.83 a month.'
                    '\n\n'
                    '- Mean μ = 16.856; population standard deviation σ = 5.6688 (dividing by n = 5).'
                    '\n'
                    '- Standardised: −1.211, −0.329, 1.435, −0.772 and 0.877. For example, (9.99 − 16.856)/5.6688 = −1.211.'
                    '\n'
                    '- Min-max with min 9.99 and max 24.99: 0, 0.333, 1, 0.166 and 0.789.'
                    '\n\n'
                    'A new customer pays 30.00. With the stored training parameters, the standardised value is (30.00 − 16.856)/5.6688 = 2.319 and the min-max value (30.00 − 9.99)/15.00 = 1.334. The value above 1 is correct: it says the customer is outside the training range, and clipping it to 1 would hide that.'
                    '\n\n'
                    "Had the standard deviation been computed with n − 1, as pandas' .std() does, it would be 6.3379, and every z-score would be smaller by the factor 5.6688/6.3379 = √(4/5) = 0.894. Neither choice is wrong, but training and serving must make the same one."
                ),
            },
            "code": {
                "title": 'k-nearest neighbours with and without scaling',
                "source": _CODE_SCALING,
                "explanation": 'Revenue has a standard deviation of 15,101 and carries no signal; the ratio has 0.300 and carries all of it. Unscaled, k-NN distances are almost pure revenue and accuracy is 0.497, a coin toss. Standardised inside the pipeline, accuracy is 0.892. Fitting the scaler on all rows before cross-validation also gives 0.892 (difference +0.000): the training-row mean of revenue, 50,532, is too close to the all-row mean, 50,577, to matter here.',
            },
            "practice": [
                'Implement fit_standard, transform_standard, fit_minmax and transform_minmax in Step 1 of the build notebook. Find the validation customer whose min-max fee exceeds 1 and explain why that value is correct.',
                "Replace StandardScaler in the code above with MinMaxScaler and with RobustScaler, then set one revenue value to 10,000,000. Which scaler's k-NN accuracy changes most, and why?",
                'Fit a DecisionTreeClassifier on the raw and on the standardised columns of the code above and compare the cross-validated accuracies. Explain the result.',
                'Explain in three sentences why a scaler must never be refitted on a batch of serving requests, using a batch of a single request as the example.',
            ],
            "build_step": 1,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Transformations for shape',
            "definition": "A transformation reshapes a feature's distribution or its relationship with the target, such as a logarithm for skew, a square for curvature or a binning rule for non-linearity.",
            "application": "Applying log1p to a heavily right-skewed claim amount reduces the influence of a few large claims and makes a linear model's errors closer to symmetric.",
            "pitfall": 'Taking a log of a variable that contains zeros or negatives produces invalid values, and adding an arbitrary constant changes the interpretation of the coefficient.',
            "objectives": [
                'Apply log1p, Box-Cox and Yeo-Johnson transformations, state the values each accepts, and interpret a coefficient on the log scale as a multiplicative effect.',
                'Use quantile bins and missing-value indicators to let a linear model follow a non-linear or missingness-driven relationship, as Step 4 of the build does.',
                'Check whether a transformation helped by measuring skewness, residuals and cross-validated performance rather than assuming it.',
            ],
            "sections": [
                {
                    "title": 'Logarithms and multiplicative effects',
                    "body": (
                        'Many positive quantities (claim amounts, incomes, spend, waiting times) are right-skewed because they arise multiplicatively: many proportional influences multiply. The logarithm turns multiplication into addition:'
                        '\n\n'
                        '    y = a · e^(βx) · ε   ⇒   ln y = ln a + βx + ln ε'
                        '\n\n'
                        'so a linear model on ln y estimates β, and each unit of x multiplies y by e^β. In the code below the fitted slope on the log scale is 0.0799 (0.07987 before rounding), so each year of vehicle age multiplies the expected claim by e^0.07987 = 1.0831, about 8.3%.'
                        '\n\n'
                        'Where the logarithm goes decides how a coefficient reads:'
                        '\n\n'
                        '- log target, raw feature: one unit of x changes y by about 100·β percent, for small β;'
                        '\n'
                        '- raw target, log feature: a 1% increase in x changes y by about β/100 units;'
                        '\n'
                        '- log target and log feature: β is an elasticity, the percentage change in y per 1% change in x.'
                        '\n\n'
                        "Logging a skewed target makes a linear model's errors closer to symmetric when the noise is multiplicative. Logging a skewed feature does something different: it reduces the leverage of the feature's largest values. Predictions made on the log scale need care on the way back, because when the log-scale errors are symmetric, exp of the predicted ln y estimates the median of y, not its mean."
                    ),
                },
                {
                    "title": 'Zeros, negatives and power transformations',
                    "body": (
                        'ln x is undefined at 0 and below: NumPy returns −inf for 0 and nan for negative values, and both break a scaler or a model. The usual options:'
                        '\n\n'
                        '- log1p(x) = ln(1 + x) is defined for x > −1, maps 0 to 0 and behaves like ln x for large x. It suits counts and amounts with zeros. Adding another constant c before the log is the same idea, but c matters for small values: ln(x + 0.01) and ln(x + 1) put the zeros at very different distances from the rest.'
                        '\n'
                        '- Box-Cox, (x^λ − 1)/λ for λ ≠ 0 and ln x for λ = 0, needs x > 0 and chooses λ by maximum likelihood to bring the data as close to normal as possible.'
                        '\n'
                        '- Yeo-Johnson extends the family to zero and negative values by applying a power of 2 − λ to 1 − x on the negative side.'
                        '\n'
                        '- A signed log, sign(x)·log1p(|x|), is a simple choice for heavy tails on both sides.'
                        '\n\n'
                        "The power λ is fitted, so it belongs to the training rows like a scaler's mean; scikit-learn's PowerTransformer learns it in fit. Every shape transformation is also a modelling claim. After log1p, a change from 0 to 1 counts as much as a change from 1,000 to 2,001, since both add ln 2 = 0.693."
                    ),
                },
                {
                    "title": 'Bins, indicators and other ways to follow a curve',
                    "body": (
                        "A transformation of one column cannot fix every non-linearity. Binning replaces a numeric column with membership of intervals, giving each interval its own coefficient: a step function. Quantile bins put about the same number of training rows in each bin, with edges at the training quantiles, as in Step 4 of the build notebook. Equal-width bins are easier to read but can leave bins nearly empty. Bins lose resolution inside each bin and jump at the edges; splines, such as scikit-learn's SplineTransformer, give smooth curves with a similar number of columns. Bin edges are fitted parameters, so they come from the training rows."
                        '\n\n'
                        'Missing values are a question of shape too. Median imputation alone puts every customer with a missing value at the centre of the distribution. An indicator column keeps the fact that the value was missing, and that fact can predict: in the build notebook the churn rate is 0.380 where spend is missing and 0.212 where it is recorded, a difference the imputed value alone would erase.'
                        '\n\n'
                        'For tree ensembles, monotone transformations change little and bins are mostly redundant, since trees already cut numeric columns into intervals. Shape transformations matter chiefly for linear, distance-based and neural models.'
                    ),
                },
                {
                    "title": 'Checking that a transformation helped',
                    "body": (
                        'Measure; do not assume.'
                        '\n\n'
                        '- Skewness before and after: spend_90d in the build notebook goes from 4.14 to 0.15 after log1p.'
                        '\n'
                        "- The model's residuals: more symmetric, with a more even spread across fitted values? In the code below the residual skewness falls from 4.17 to 0.00 when the claim is logged, and the largest 1% of squared residuals fall from 42% to 9% of the total."
                        '\n'
                        '- Leak-free cross-validated performance on the scale that matters for the decision. A log-target model can score better on the log scale and worse on the original one, because it minimises a different error.'
                        '\n'
                        '- Ablation: remove the transformed feature and measure what is lost.'
                        '\n\n'
                        "In the build notebook's audit the five tenure bins add nothing, −0.0003 ± 0.0003 AUC, because the linear tenure term and the new-customer interaction already follow the curve. They are a candidate for removal, however reasonable they looked when they were built."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: six claim amounts',
                "body": (
                    'Six claims: 0, 120, 450, 980, 2300 and 25,000. Their mean is 4808.3 and their median 715.0; the single largest claim pulls the mean above five of the six values. Their skewness is 1.761.'
                    '\n\n'
                    'After log1p the values are 0, 4.796, 6.111, 6.889, 7.741 and 10.127. The largest claim is 10.87 times the next one but only 2.386 above it on the log scale, so it no longer dominates a squared-error fit. The skewness becomes −0.725: the zero claim now sits far below the rest, and the transformation has over-corrected. With six values skewness is itself a noisy number, and the point is the direction. A plain np.log would have turned the zero into −inf.'
                    '\n\n'
                    'On the log scale coefficients become multipliers. With the slope 0.07987 from the code below, one year of vehicle age multiplies the expected claim by e^0.07987 = 1.0831, and ten years by e^0.7987 = 2.223, not by 1 + 10 × 0.07987 = 1.799.'
                ),
            },
            "code": {
                "title": 'Logging a skewed target, and logs of zeros',
                "source": _CODE_SHAPE,
                "explanation": "With multiplicative noise the raw claims have skewness 4.19 and so do the linear model's residuals (4.17); the largest 1% of squared residuals make up 42% of the total, so a few claims dominate the fit. On the log1p scale the residual skewness is 0.00 and that share is 9%. The log-scale slope 0.0799 means each year multiplies the claim by 1.0831. np.log turns zero counts into −inf, log1p maps them to 0, and Yeo-Johnson (λ = 0.702) also accepts −40 and 0.",
            },
            "practice": [
                'In Step 4 of the build notebook, implement fit_imputer and transform_imputer and confirm the churn rates with and without a recorded spend (0.380 and 0.212). What would the model lose without the indicator column?',
                'Fit scipy.stats.boxcox to the claims in the code above and compare its λ with 0, the logarithm. Then include a claim of 0 and explain the error you get.',
                "In the build notebook's audit, replace the tenure bins with log1p of tenure inside the num block and compare the ablation numbers. Which representation would you keep?",
                'A model predicts ln(claim) with normal residuals of standard deviation 0.9. Use the lognormal mean, e^(μ + σ²/2), to work out by what factor exp of the prediction underestimates the mean claim.',
            ],
            "build_step": 4,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Interaction features',
            "definition": 'An interaction feature encodes the combined effect of two or more variables when their joint influence differs from the sum of their separate effects.',
            "application": 'Multiplying price by a promotion flag lets a model capture that discounts lift demand far more in the premium segment than in the budget segment.',
            "pitfall": 'Adding many pairwise interactions without regularisation inflates dimensionality and fits noise, and a ratio whose denominator can be zero produces undefined values.',
            "objectives": [
                'Write a linear model with a product term and derive how the slope of one variable changes with the other.',
                'Choose interactions from domain knowledge, keep their main effects, and count the columns that all pairwise products would add.',
                'Compare candidate interactions by cross-validation, as the code and Step 6 of the build do, and give ratio features an explicit rule for zero denominators.',
            ],
            "sections": [
                {
                    "title": 'What a product term does',
                    "body": (
                        '    ŷ = β₀ + β₁x₁ + β₂x₂ + β₃·x₁x₂'
                        '\n'
                        '    ∂ŷ/∂x₁ = β₁ + β₃x₂'
                        '\n\n'
                        'The slope of x₁ is no longer a constant: it changes by β₃ for each unit of x₂, and symmetrically. For a binary x₂ such as a promotion flag, the model has one slope for x₁ without the promotion and another with it. For two binary flags the product is 1 only when both are on, and β₃ is the extra effect of the combination beyond the sum of the separate effects. In a logistic model all of this happens on the log-odds scale, not on probabilities.'
                        '\n\n'
                        "In the code below, a promotion lifts demand by 5 units in the budget segment and by 30 in the premium segment. A model with main effects only must give the promotion one average effect. Adding promo × premium recovers 4.8 and 30.0. Adding price × promo instead lets the promotion's effect grow with price, from 6.4 at a price of 40 to 28.0 at 100. It captures the segment difference only because premium products cost more, and it misjudges the lift where prices overlap (budget prices reach 74, premium prices start at 52). Multiply the variables that the effect actually depends on."
                    ),
                },
                {
                    "title": 'Choosing interactions',
                    "body": (
                        'With d features there are d(d − 1)/2 pairwise products: 45 for 10 features, 4,950 for 100. Adding them all multiplies the number of parameters and fits noise unless the model is strongly regularised. Better sources:'
                        '\n\n'
                        '- Domain knowledge: a discount matters more for expensive products; a high fee matters more for new customers who have not yet seen the value of the service.'
                        '\n'
                        '- Exploration: a slope or a rate that differs between groups. In the build notebook, churn rises from 0.391 to 0.595 across fee bands for customers with less than 180 days of tenure and falls from 0.238 to 0.149 for the rest.'
                        '\n'
                        '- Models: fit a tree ensemble, see which features it splits on together, and add those products to a linear model.'
                        '\n\n'
                        "Keep the main effects whenever a product is included (the hierarchy principle). Without them the product's coefficient also absorbs the separate effects and loses its meaning."
                        '\n\n'
                        "Centre or standardise before multiplying. The product of two uncentred positive variables is strongly correlated with each of them, which inflates standard errors, and the main-effect coefficients then describe the effect where the other variable is 0, a value that may not occur in the data. The build notebook's inter block standardises its two columns before multiplying them."
                    ),
                },
                {
                    "title": 'Ratios and their denominators',
                    "body": (
                        'A ratio expresses intensity: spend per month of tenure, calls per login, price per square metre. A linear model cannot form a ratio from its two parts, because a ratio is not a weighted sum, and a tree needs many splits to approximate one, so an explicit ratio can add real information.'
                        '\n\n'
                        'Ratios fail at their denominators. x/0 is infinite, 0/0 is undefined, and a denominator close to zero produces enormous values that dominate a scaler. In the build notebook, dividing support calls by 28-day logins produces 87 infinite and 56 undefined values, one for each customer without a login in the window. Decide what a zero denominator means and write it down:'
                        '\n\n'
                        '- a fill value, as safe_ratio does in Step 6;'
                        '\n'
                        '- a capped value;'
                        '\n'
                        '- a smoothed ratio such as (calls + 1)/(logins + 1);'
                        '\n'
                        "- a separate indicator for 'no logins', often the most honest choice."
                        '\n\n'
                        'Log ratios, ln((a + 1)/(b + 1)), make doubling and halving symmetric. Like products, ratios have no fitted parameters unless they are built from scaled columns or smoothed with a fitted constant.'
                    ),
                },
                {
                    "title": 'Interactions and model families',
                    "body": (
                        'Trees model interactions without being told: a split on x₂ followed by a split on x₁ in one branch gives x₁ a different effect in each branch. Gradient boosting with trees of depth 2 can represent pairwise interactions, while depth-1 stumps add up one-feature effects and give an additive model. Neural networks learn interactions in their hidden layers.'
                        '\n\n'
                        "Explicit products are therefore most valuable in linear and generalised linear models, which are often chosen because each coefficient can be read. A product with a clear meaning keeps that readability: 'the promotion adds 25 units more in the premium segment' is a sentence a manager can check."
                        '\n\n'
                        "Measure the gain under leak-free cross-validation, with more than one sample when the effect is small. In the build notebook, the new-customer × fee product raises a two-feature model's validation AUC from 0.668 to 0.673 and contributes 0.0029 ± 0.0005 AUC to the full model in the audit: small, but positive in every one of five samples."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: a discount that depends on the segment',
                "body": (
                    'A demand model with a product term:'
                    '\n\n'
                    '    demand = 200 − 0.5·price + 20·premium + 5·promo + 25·(promo × premium)'
                    '\n\n'
                    'For a budget product at price 40: 200 − 20 = 180 units without the promotion and 185 with it, a lift of 5. For a premium product at price 100: 200 − 50 + 20 = 170 without and 170 + 5 + 25 = 200 with it, a lift of 30. The product column is 1 only for promoted premium rows, so its coefficient, 25, is exactly the extra lift of the premium segment.'
                    '\n\n'
                    'Now suppose an analyst models the lift with price × promo instead, and the fit gives a promotion effect of −10 + 0.4·price. At price 40 that is 6 and at price 100 it is 30, close to the truth at the two typical prices. But a premium product priced at 60 gets a predicted lift of 14 instead of 30, and a budget product priced at 70 gets 18 instead of 5. The price product describes the segments only where price and segment agree.'
                ),
            },
            "code": {
                "title": 'Which product captures a segment-dependent discount?',
                "source": _CODE_INTERACTIONS,
                "explanation": 'Without any product term the model reaches a 5-fold R² of 0.4021. Adding price × promo raises it to 0.5246, because price separates the segments fairly well; its promotion effect grows from 6.4 at price 40 to 28.0 at price 100. Adding promo × premium, the variables the effect really depends on, gives 0.5466 and recovers the built-in effects: 4.8 for budget and 30.0 for premium. Where prices overlap (budget up to 74, premium from 52), the price product misjudges the lift.',
            },
            "practice": [
                'In Step 6 of the build notebook, implement pairwise_products and check it against PolynomialFeatures; then describe the interaction in the churn table by tenure group and fee band in one sentence.',
                'In the code above, add both product terms at once and compare the R² and the coefficients with the two single-product models.',
                'Count the columns PolynomialFeatures(degree=2, interaction_only=True, include_bias=False) produces for 30 features, and say what regularisation you would use with them.',
                'Propose a ratio feature for a dataset you know, state what a zero denominator means for it, and choose a fill rule or an indicator.',
            ],
            "build_step": 6,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Temporal features',
            "definition": 'Temporal features convert timestamps into model inputs such as elapsed time, calendar components, lags, rolling aggregates and time since a prior event.',
            "application": 'For churn prediction, days since last login, login count in the past 28 days and whether the account was created on a weekend carry more signal than the raw timestamp.',
            "pitfall": 'A random train-test split on time-ordered events leaks future information, so the split must respect time and every lag must be built only from data available at the prediction moment.',
            "objectives": [
                'Compute calendar, cyclical, recency and event-window features as of a prediction moment, with windows closed at the start and open at the prediction time, as as_of_activity does in Step 5 of the build.',
                'Explain and measure how a random split, a centred window or a window that reaches past the prediction moment inflates a score on time-ordered data.',
                'Design a validation split that respects time, with training data strictly before validation data and a gap as long as the label horizon.',
            ],
            "sections": [
                {
                    "title": 'The prediction moment',
                    "body": (
                        'A temporal feature is defined relative to a prediction moment t, the time at which, in production, the prediction will be made. The point-in-time rule: a feature for t may use only information that existed at t. Training sets are built later, from warehouses in which everything up to today is visible, so the rule has to be enforced in code:'
                        '\n\n'
                        '- event windows end strictly before t: count the events with t − w ≤ s < t;'
                        '\n'
                        '- the last event is the last one before t;'
                        '\n'
                        "- slowly changing attributes, such as a customer's plan or address, are taken as they were at t, not as they are now (an as-of join);"
                        '\n'
                        '- the label is defined after t, for example churn in the 28 days after t.'
                        '\n\n'
                        'A feature that uses information from after t can be very predictive and impossible to compute in production. In the build notebook, moving the 28-day login window 14 days past t raised the AUC of the login count alone from 0.706 to 0.786. The reason is in the data: 17.6% of churners have no logins in the moved window against 9.3% as of t, because customers who have cancelled stop logging in. The extra power observes the outcome instead of predicting it.'
                    ),
                },
                {
                    "title": 'Calendar and cyclical features',
                    "body": (
                        'Raw timestamps grow without bound, so a model trained on past values must extrapolate to future ones. Useful features are relative, such as tenure, days since the last login or days until a renewal, or periodic, such as hour of day, day of week, month and holiday flags.'
                        '\n\n'
                        'Periodic features wrap around. Coded as the integers 0 to 6, Monday and Sunday sit at opposite ends of the scale although they are neighbours. Mapping the weekday w to a point on a circle,'
                        '\n\n'
                        '    (sin(2πw/7), cos(2πw/7))'
                        '\n\n'
                        'puts neighbouring days close together: Sunday and Monday are 0.868 apart, Monday and Thursday 1.950, and no two points on the circle are more than 2 apart. Linear models need this pair, or one-hot weekdays, which give each day a free effect at the cost of six or seven columns instead of two. Trees can split the integer into ranges directly.'
                        '\n\n'
                        'Weekday arithmetic is easy to get wrong, so derive it from a fixed reference. 1 January 1970 was a Thursday, and 1 June 2026 is day 20,605 after it, so its weekday, counting Monday as 0, is (20,605 + 3) mod 7 = 0: a Monday.'
                    ),
                },
                {
                    "title": 'Lags, windows and their boundaries',
                    "body": (
                        'Lags (the value k periods ago) and rolling aggregates (a mean, count or maximum over the last w periods) summarise recent history. Their boundaries decide whether they leak:'
                        '\n\n'
                        '- a trailing window ending at the prediction time is safe;'
                        '\n'
                        "- a centred window, common in smoothing, reaches into the future: in the code below, a 7-day centred mean used to predict tomorrow raises the time-ordered R² from 0.782 to 0.870, because it contains tomorrow's value;"
                        '\n'
                        '- pandas\' rolling with a time-offset window includes the current row by default; closed="left" excludes it, which is what a prediction made at the start of the current row\'s period needs;'
                        '\n'
                        '- ties need a rule: an event stamped exactly at t did not exist at t.'
                        '\n\n'
                        'Windows of several lengths, such as 7, 28 and 90 days, capture recent change and long-term level, and their ratio, last 7 days against last 28, captures a trend.'
                        '\n\n'
                        'Short histories need care. A customer who joined 10 days ago has a 28-day count built from 10 days, which looks like low activity. Tenure as a separate feature lets the model tell an inactive customer from a new one.'
                    ),
                },
                {
                    "title": 'Validation that respects time',
                    "body": (
                        'When rows are time-ordered events, a random split puts later rows in training and earlier rows in validation, and models interpolate between neighbouring times instead of forecasting. In the code below, k-nearest neighbours on the day number scores an R² of 0.762 under random 5-fold cross-validation, because every validation day has training days on both sides, and −0.782 under time-ordered folds, where it must predict a future it has not seen. Only the second number describes forecasting.'
                        '\n\n'
                        'A validation scheme that respects time:'
                        '\n\n'
                        "1. Train on everything before a cutoff and validate on the period after it; scikit-learn's TimeSeriesSplit makes such expanding windows."
                        '\n'
                        '2. Leave a gap between training and validation as long as the label horizon, so that labels defined over the next 28 days do not reach into the validation period.'
                        '\n'
                        "3. Rebuild every feature as of each validation row's own prediction moment."
                        '\n'
                        '4. Repeat for several cutoffs (a rolling-origin backtest) to see how stable the score is.'
                        '\n\n'
                        "Rows observed at one common prediction moment, as in the build notebook's churn table, are exchangeable, and shuffled folds are legitimate there. The time rule then governs how the features are built, not how the rows are split."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one customer's logins as of 1 June",
                "body": (
                    "The prediction moment is t = 2026-06-01 00:00, and the 28-day window is [2026-05-04 00:00, t). One customer's login events:"
                    '\n\n'
                    '- 2026-05-03 23:00: one hour before the window starts, not counted;'
                    '\n'
                    '- 2026-05-04 00:00: exactly at the window start, counted, because the window is closed at the start;'
                    '\n'
                    '- 2026-05-20 09:30 and 2026-05-31 18:00: inside the window, counted;'
                    '\n'
                    '- 2026-06-01 08:00: after t. The warehouse holds it, but at the prediction moment it had not happened, so it is not counted.'
                    '\n\n'
                    'The 28-day count is 3. The last login before t was at 18:00 on 31 May, six hours before midnight, so the recency is 0.25 days. Counting the 08:00 login on 1 June would make the recency negative, an impossible value that a careful check catches; a window that silently reaches past t produces plausible values and is much harder to catch.'
                    '\n\n'
                    'The same moment gives calendar features: 1 June 2026 is day 20,605 since 1 January 1970, weekday (20,605 + 3) mod 7 = 0, a Monday, with cyclical coordinates (0, 1). A Sunday, weekday 6, sits at (−0.782, 0.623), 0.868 away.'
                ),
            },
            "code": {
                "title": 'Random folds on a time series, and a window that sees tomorrow',
                "source": _CODE_TEMPORAL,
                "explanation": "k-NN on the day number scores an R² of 0.762 under random folds, because each validation day sits between training days, and −0.782 under time-ordered folds, where it must extrapolate. Predicting tomorrow under time-ordered folds, today's sales plus a trailing 7-day mean reach R² 0.782; replacing the trailing mean with a centred one, which contains tomorrow, reaches 0.870. The 0.088 difference is leakage that cannot exist in production.",
            },
            "practice": [
                'Implement as_of_activity in Step 5 of the build notebook and check that an event exactly at the cutoff is excluded and one exactly at the window start is included.',
                'In the code above, use TimeSeriesSplit(5, gap=7) for the trailing-mean model and compare its R² with the version without a gap. When does a gap matter most?',
                'Compute the trailing 7-day mean in the code with pandas Series.rolling(7).mean() and confirm that it equals the list comprehension at every t.',
                'For a churn model scored every Monday, write as-of definitions of three features built from an event log, including the window boundaries and the value a customer with no history gets.',
            ],
            "build_step": 5,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Text features',
            "definition": 'Text features turn documents into numeric representations, from bag-of-words and TF-IDF counts to embeddings and task-specific token statistics.',
            "application": 'TF-IDF weighted unigrams and bigrams on support tickets separate billing complaints from technical faults before a classifier is trained.',
            "pitfall": 'Fitting a vectorizer before the train-test split leaks vocabulary and document frequencies, and stripping negation during preprocessing can reverse the meaning of a review.',
            "objectives": [
                'Tokenise text, build a vocabulary with a minimum document frequency and count terms exactly as CountVectorizer does, as in Step 7 of the build.',
                'Compute TF-IDF weights by hand with smoothed inverse document frequency and unit-length rows.',
                'Recognise how stop-word lists, the order of preprocessing steps and fitting the vocabulary on all rows change the features, and measure each choice.',
            ],
            "sections": [
                {
                    "title": 'From text to counts',
                    "body": (
                        'A bag-of-words represents a document by its term counts over a fixed vocabulary, ignoring word order. The steps:'
                        '\n\n'
                        '1. Normalise: lower-case, and optionally strip accents.'
                        '\n'
                        "2. Tokenise: scikit-learn's default token pattern takes runs of two or more word characters, so 'I can't log in' gives can, log and in, and one-character tokens disappear."
                        '\n'
                        '3. Build the vocabulary from the training documents, keeping terms whose document frequency lies between min_df and max_df. A term found in one or two documents gets a coefficient estimated from one or two labels; a term found in nearly every document carries little information.'
                        '\n'
                        '4. Count: entry (i, j) is the number of times term j occurs in document i. Terms outside the vocabulary are ignored.'
                        '\n\n'
                        'The result is sparse: most entries are zero, and libraries store only the others. Vocabularies of tens of thousands of terms are common, which is why regularised linear models and naive Bayes are the usual partners of bag-of-words features.'
                        '\n\n'
                        "N-grams add short runs of adjacent tokens, so that with bigrams 'not happy' becomes a term of its own. The cost is a larger vocabulary: the eight training sentences in the code below give 17 unigrams, and 33 terms once bigrams are added."
                    ),
                },
                {
                    "title": 'TF-IDF weighting',
                    "body": (
                        "Raw counts give common, uninformative terms large values. TF-IDF multiplies each count by the term's inverse document frequency, so that rarer terms weigh more. scikit-learn's default, for n training documents of which df(t) contain the term t:"
                        '\n\n'
                        '    idf(t) = ln((1 + n) / (1 + df(t))) + 1'
                        '\n'
                        '    tfidf(d, t) = count(d, t) · idf(t), then each row is divided by its Euclidean length'
                        '\n\n'
                        "The 1 added inside the fraction acts as if one extra document contained every term, which prevents division by zero. The 1 added outside keeps a term that appears in every document from being weighted to zero. Dividing each row by its length makes long and short documents comparable, so that a vector describes a document's composition rather than its length."
                        '\n\n'
                        "The idf weights are fitted on the training documents, like a scaler's parameters. TF-IDF is a reweighting to test, not a guaranteed improvement. In Exercise 2 of the build notebook it gave a cross-validated AUC of 0.8721 against 0.8748 for raw counts: in those short tickets a churn word means the same whatever the ticket's length, and dividing by the length makes it weigh less in a longer ticket."
                        '\n\n'
                        'Bag-of-words and TF-IDF ignore meaning beyond the exact token. Dense embeddings learned from large corpora give related words similar vectors; they are a further step beyond this lesson.'
                    ),
                },
                {
                    "title": 'Preprocessing choices that change meaning',
                    "body": (
                        'Each preprocessing step removes information, and sometimes it removes the information that matters:'
                        '\n\n'
                        "- Stop-word lists remove frequent words, and scikit-learn's English list includes not, no, nor, never and cannot. In the code below, with stop words removed, 'not happy with the app' and 'happy with the app' become identical vectors. Adding bigrams does not help, because the stop words are removed before the bigrams are formed."
                        '\n'
                        '- Stemming and lemmatisation merge word forms such as cancel, cancelled and cancelling. That reduces sparsity, but can merge words with different meanings.'
                        '\n'
                        '- Lower-casing merges a product name with an ordinary word.'
                        '\n'
                        '- Removing digits and punctuation can delete error codes, versions and prices.'
                        '\n\n'
                        "Domain text has its own signal. In the build notebook 275 tickets contain 'not', and their churn rate is 0.484 against 0.223 overall; a standard stop-word list would discard that column. Check each preprocessing choice the way any feature is checked, with and without it, under leak-free cross-validation."
                    ),
                },
                {
                    "title": 'Fitting text features without leakage',
                    "body": (
                        "The vocabulary, the document frequencies and the idf weights are all learned from documents, so they are fitted parameters. Fitting them on all rows before splitting leaks in two ways: terms that occur only in validation or test documents become columns, and the idf weights count the validation documents. In the code below, fitting on training and test text together adds refund and please, two terms the training data never contained. With the training vocabulary, the test ticket 'refund please the app crashed' keeps 3 of its 5 tokens."
                        '\n\n'
                        'On a score the effect is usually small, as with a scaler: in the build notebook no term passed min_df = 5 on all rows without already passing it on the training rows. It becomes large when the vocabulary is chosen with the labels, for example by keeping the terms most correlated with the target. That is feature selection (Lesson 9), and it must happen inside the folds.'
                        '\n\n'
                        'In production the vocabulary is frozen with the model. New words are ignored until the model is retrained on data that contains them, which is one reason text models need regular retraining.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: TF-IDF of one ticket by hand',
                "body": (
                    "Four training tickets: 'cancel app app', 'app slow', 'great app' and 'refund please', so n = 4. The term app appears in 3 of them and cancel in 1:"
                    '\n\n'
                    '    idf(app) = ln(5/4) + 1 = 1.2231'
                    '\n'
                    '    idf(cancel) = ln(5/2) + 1 = 1.9163'
                    '\n\n'
                    "The first ticket has counts cancel 1 and app 2. Multiplying by the idf weights gives 1.9163 for cancel and 2 × 1.2231 = 2.4463 for app. The row's length is √(1.9163² + 2.4463²) = 3.1075, so the normalised weights are cancel 1.9163/3.1075 = 0.6167 and app 2.4463/3.1075 = 0.7872. scikit-learn's TfidfVectorizer gives the same two numbers."
                    '\n\n'
                    'App occurs twice and cancel once, yet their final weights are close, because app appears in three of the four tickets and each of its occurrences is worth less. Every other term of the vocabulary (great, please, refund, slow) gets 0 in this row. Had the vocabulary been fitted with a fifth, test ticket included, n would be 5 and every idf weight would change.'
                ),
            },
            "code": {
                "title": 'Stop words, bigrams and a vocabulary fitted on test text',
                "source": _CODE_TEXT,
                "explanation": "Plain counts keep 17 terms and distinguish 'not happy with the app' from 'happy with the app'. With scikit-learn's English stop words only 9 terms remain and the two sentences become identical; adding bigrams does not separate them, because 'not' is removed before the bigrams are formed. Fitting on training and test text together adds refund and please, terms the training data never contained; the training vocabulary keeps 3 of the test ticket's 5 tokens.",
            },
            "practice": [
                'Implement tokenize, fit_vocabulary and transform_counts in Step 7 of the build notebook and confirm that your vocabulary equals the 32 terms of CountVectorizer(min_df=5).',
                "Compute by hand the TF-IDF vector of 'app slow' from the worked example, then check it with TfidfVectorizer.",
                'Write a stop-word list for support tickets that keeps negations, and measure in the build notebook whether removing those words changes the cross-validated AUC.',
                'Explain why keeping the 20 terms most correlated with churn on all rows, before cross-validation, is a larger leak than fitting the vocabulary on all rows.',
            ],
            "build_step": 7,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Preventing leakage',
            "definition": 'Leakage occurs when a feature or preprocessing step uses information that will not be available at prediction time or that comes from the evaluation period.',
            "application": "Recalculating a customer's average order value only from orders placed before the prediction date prevents future purchases from inflating the feature's apparent power.",
            "pitfall": 'High cross-validated accuracy that collapses in production is a classic leakage symptom, often caused by target-derived aggregates or by fitting imputers on the full dataset.',
            "objectives": [
                'Classify leaks as target leakage, preprocessing contamination, temporal leakage or group leakage, and give an example of each.',
                "Measure a leak as the gap between a leaky and a leak-free cross-validated score on the same data and folds, and use fresh data to decide which is right, as the build's audit does.",
                'Build an evaluation in which every fitted step is refitted inside each training fold, and audit a feature list for information that is unavailable at prediction time.',
            ],
            "sections": [
                {
                    "title": 'Four kinds of leak',
                    "body": (
                        'Leakage is any route by which information that will not be available when the model is used reaches the model during training or evaluation. Four routes cover most cases:'
                        '\n\n'
                        '- Target leakage: a feature that is a consequence or a proxy of the label, such as a cancellation reason recorded when a customer cancels, a refund issued after fraud is confirmed, or a test ordered because of the diagnosis being predicted. Such features are often the most predictive in the table and useless in production.'
                        '\n'
                        '- Preprocessing contamination: a fitted step (scaler, imputer, encoder, vocabulary, feature selector) learns from rows later used for evaluation. Its size ranges from negligible to enormous, depending on how much the step learns from the labels.'
                        '\n'
                        '- Temporal leakage: features or splits that use information from after the prediction moment (Lesson 6).'
                        '\n'
                        "- Group leakage: rows that belong together, such as several visits of one patient or several transactions of one customer, are split across training and validation, so the model is evaluated on entities it has already seen. Group-aware splits, such as scikit-learn's GroupKFold, keep each entity in one fold."
                        '\n\n'
                        'The common thread is that the evaluation no longer imitates the moment of use. The test for every feature and every step is one question: when this prediction is made, will this information exist, and will it have been computed from these rows?'
                    ),
                },
                {
                    "title": 'Measuring a leak instead of arguing about it',
                    "body": (
                        "A suspected leak can be measured. Hold the data, the folds and the model fixed, and compute two scores: one with the suspect step fitted inside each training fold, one with it fitted on all rows. The difference is the leak's effect on the estimate, and a large fresh sample or a later time period shows which score was right."
                        '\n\n'
                        'The audit at the end of the build notebook does this on five samples of 3000 customers, with a fresh sample of 20,000:'
                        '\n\n'
                        '- every transformer inside the folds: cross-validated AUC 0.8812, fresh-sample AUC 0.8847;'
                        '\n'
                        "- every transformer fitted on all rows, with an in-sample target code: 0.9046, a gap of +0.0234 ± 0.0010, higher in all five samples, while that model's fresh-sample AUC is 0.8852;"
                        '\n'
                        '- every transformer fitted on all rows but the target code cross-fitted: 0.8810, no measurable gap.'
                        '\n\n'
                        'Nearly the whole leak came from one step, the target encoder; the scalers, imputer, bins and vocabulary fitted on all rows made no measurable difference. The code below shows the same pattern. Fitting the imputer on all rows changes nothing (0.622 either way), while a store churn rate computed on all rows lifts the cross-validated AUC from 0.622 to 0.905, and the model then scores 0.623 on fresh rows. Measurement tells you which violations matter for these data; the protocol prevents all of them.'
                    ),
                },
                {
                    "title": 'Symptoms',
                    "body": (
                        'Leaks rarely announce themselves, but they leave traces:'
                        '\n\n'
                        '- a score better than the problem allows, such as an AUC of 0.99 for churn;'
                        '\n'
                        '- one feature that dominates the model and has a suspicious origin: an identifier, a timestamp, a status field or a field filled in late;'
                        '\n'
                        '- cross-validated scores far above a time-based holdout or the first weeks in production;'
                        '\n'
                        '- a feature whose distribution differs between rows extracted for training and rows seen at prediction time, for example because records are completed after the outcome is known;'
                        '\n'
                        '- a score that drops sharply when one preprocessing step is moved inside the folds.'
                        '\n\n'
                        'For each suspect, find out when the value is written and by which process, and compare its distribution in the training extract with its distribution at prediction time. A feature that is mostly missing at prediction time but complete in the training extract was filled in later, and its completeness is itself a leak.'
                    ),
                },
                {
                    "title": 'A protocol that prevents leakage',
                    "body": (
                        '1. Fix the prediction moment and the label window first, and build every feature as of that moment.'
                        '\n'
                        '2. Split before fitting anything, in the way the model will be used: by time for forecasting, by group when entities repeat, stratified when one class is rare.'
                        '\n'
                        "3. Put every fitted step in a pipeline and cross-validate the pipeline, never a matrix transformed in advance. scikit-learn's Pipeline and ColumnTransformer do this; the build notebook's pipeline_fit_transform and cross_val_auc do it from scratch and reproduce scikit-learn's per-fold scores exactly."
                        '\n'
                        '4. Cross-fit everything computed from the target: target codes, stacked model predictions, target-derived aggregates.'
                        '\n'
                        '5. Tune hyperparameters inside an inner loop (nested cross-validation) or on a separate validation set, so that the score you report was not used to choose.'
                        '\n'
                        '6. Keep a final holdout, ideally a later period, untouched until the end, and report its score.'
                        '\n'
                        "7. Measure each suspected leak as a gap, and keep the measurements with the project's documentation."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: reading the leakage audit',
                "body": (
                    "The build notebook's audit reports, as means over five samples:"
                    '\n\n'
                    '- baseline features: leak-free CV AUC 0.7672, fresh-sample AUC 0.7588;'
                    '\n'
                    '- engineered features: leak-free CV AUC 0.8812, fresh-sample AUC 0.8847;'
                    '\n'
                    '- engineered, transformers fitted on all rows with an in-sample target code: CV AUC 0.9046, fresh-sample AUC 0.8852;'
                    '\n'
                    '- engineered, login window moved 14 days past the prediction moment: CV AUC 0.9130, fresh-sample AUC 0.8765 when production computes the window as of t.'
                    '\n\n'
                    "Read each pair as a promise and a delivery. The leak-free estimates promise within 0.01 of what fresh data delivers, for both feature sets, so the engineered features really are worth 0.11 to 0.13 of AUC. The leaky protocol promises 0.9046 and delivers 0.8852, about 0.019 less: the model is fine, the estimate is wrong. The temporal leak is worse on both counts. It promises 0.9130 and delivers 0.8765, less than the honest pipeline's 0.8847, because the model learned to rely on 'no logins after t', a signal that does not exist when the prediction is made. An inflated estimate can come with a worse model."
                ),
            },
            "code": {
                "title": 'An imputer and a target-derived aggregate fitted on all rows',
                "source": _CODE_LEAKAGE,
                "explanation": 'The real signal is weak: leak-free cross-validation gives an AUC of 0.622, and the model trained on all rows scores 0.623 on 20,000 fresh rows, so the leak-free estimate is right. Fitting the median imputer on all rows changes nothing (0.622). Computing the store churn rate on all rows, validation folds included, lifts the cross-validated AUC to 0.905 for a store id that carries no signal: the classic high score that collapses in production.',
            },
            "practice": [
                'Implement pipeline_fit_transform and pipeline_transform in Step 8 of the build notebook and cross_val_auc in Step 9; reproduce the per-fold AUCs of cross_val_score and the leaky-against-leak-free comparison on seed 0 (0.9010 against 0.8748).',
                'In the code above, compute the store rate out of fold inside each training fold (as in Lesson 2) and compare the cross-validated AUC and the fresh-sample AUC with the in-sample version.',
                'For a hospital readmission model, list three candidate features that could be target leakage and one source of group leakage, and say how you would test each.',
                'Turn the seven-step protocol above into a checklist for one of your projects, with the evidence you would keep for each step.',
            ],
            "build_step": 8,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Feature selection',
            "definition": 'Feature selection keeps a subset of inputs chosen for predictive value, stability, cost or interpretability, using filter, wrapper or embedded methods.',
            "application": 'Recursive feature elimination or L1 regularisation can trim hundreds of engineered columns to a manageable set before a model is deployed to a latency-sensitive service.',
            "pitfall": 'Selecting features on the full dataset and then reporting cross-validated performance overstates accuracy, because selection must sit inside the resampling loop.',
            "objectives": [
                'Describe filter, wrapper and embedded selection methods, and compute the ANOVA F statistic that SelectKBest(f_classif) uses.',
                'Show by measurement that selecting features on all rows before cross-validation overstates performance, and put selection inside the resampling loop.',
                'Assess how stable a selection is across folds, and decide what to keep from a leak-free ablation of feature groups.',
            ],
            "sections": [
                {
                    "title": 'Filter, wrapper and embedded methods',
                    "body": (
                        'Filter methods score each feature on its own, without the final model: correlation with the target, mutual information, a chi-square test for counts, or, for a numeric feature and a class label, the one-way ANOVA F statistic, the ratio of between-class to within-class variance:'
                        '\n\n'
                        '    F = [Σ_g n_g (x̄_g − x̄)² / (G − 1)] / [Σ_g Σ_(i in g) (x_i − x̄_g)² / (n − G)]'
                        '\n\n'
                        'Here G is the number of classes, n_g the rows and x̄_g the mean of class g, x̄ the overall mean and n the number of rows. Filters are fast and model-agnostic, but judge one feature at a time: they miss features that help only in combination and keep redundant copies of a strong one.'
                        '\n\n'
                        "Wrapper methods search over subsets using the model's own performance. Forward selection adds the feature that helps most, backward elimination removes the one that hurts least, and recursive feature elimination (RFE) refits and drops the features with the smallest coefficients or importances. Wrappers account for combinations, but they cost many fits and overfit the selection itself when the candidates are many."
                        '\n\n'
                        'Embedded methods select while fitting. An L1 (lasso) penalty λ Σ |βⱼ| sets some coefficients exactly to zero, and tree ensembles rank features by how much their splits reduce impurity. One fit per penalty value is enough.'
                    ),
                },
                {
                    "title": 'Selection belongs inside the loop',
                    "body": (
                        'Selection looks at the labels, so it is a fitted step and the leakage rules apply. If you select on all rows and then cross-validate a model on the chosen features, the validation rows helped to choose them, and the score measures how well the selection fitted those rows.'
                        '\n\n'
                        'The effect is largest exactly where selection is most tempting: many candidates and few rows. In the code below, with 3000 columns of pure noise and 150 rows, selecting the 15 best on all rows and then cross-validating gives an AUC of 0.899 for a label that nothing can predict. Selecting inside each training fold gives 0.539, close to the true 0.5. Exercise 3 of the build notebook repeats the experiment with 2000 columns and 200 rows: 0.914 against 0.533.'
                        '\n\n'
                        'The remedy is to make selection a step of the pipeline: make_pipeline(SelectKBest(f_classif, k=15), LogisticRegression()) inside cross_val_score refits the selection in every fold. If k itself is tuned, the tuning needs an inner loop of its own (nested cross-validation), because choosing k with the same score that is reported reintroduces the optimism on a smaller scale. Ambroise and McLachlan (2002) showed how large this selection bias can be in microarray studies, where thousands of genes are screened on a few dozen samples.'
                    ),
                },
                {
                    "title": 'Stability and redundancy',
                    "body": (
                        'A selection is an estimate, and it varies from sample to sample. Run it in each fold, or on bootstrap samples, and count how often each feature is chosen. In the code below, on pure noise, no feature is chosen in all five folds and 52 different features are chosen at least once.'
                        '\n\n'
                        'Real features do not escape this. When five columns genuinely matter, the five folds find 3, 2, 3, 2 and 3 of them among their 15 choices. With 150 rows, moderate real effects compete with the largest of 3000 noise scores: in three simulated draws of 3000 noise columns, the largest F was 12.1, 16.9 and 17.3, far above the 5% critical value of 3.9, which about 150 noise columns pass by chance alone.'
                        '\n\n'
                        'Correlated features make selection unstable in another way. Of two near-copies, either can be chosen, and the lasso tends to keep one and drop the other arbitrarily. That does not hurt prediction, but it misleads interpretation. Report selection frequencies rather than a single list, and when interpretation matters, merge or average near-duplicates before selecting.'
                    ),
                },
                {
                    "title": 'Deciding what to keep',
                    "body": (
                        'Selection serves goals beyond accuracy: fewer features mean less data to collect and validate, lower serving latency, fewer failure points and easier explanations. A practical procedure:'
                        '\n\n'
                        '1. Remove features that cannot be available at prediction time, and near-constant ones.'
                        '\n'
                        "2. Group the features by source or block, and measure each group's contribution by ablation under leak-free cross-validation, with standard errors over several samples or repeated folds."
                        '\n'
                        '3. Remove groups whose contribution is indistinguishable from zero, unless they are cheap and wanted for another reason.'
                        '\n'
                        '4. Within the remaining groups, if the dimension is still too large, use an embedded method or a filter inside the loop.'
                        '\n\n'
                        "In the build notebook's audit the text block contributes 0.0370 of AUC, the numeric block 0.0255 and the postcode code 0.0066, while the tenure bins contribute −0.0003 ± 0.0003. The bins are the candidate for removal: dropping them shortens the feature contract at no cost in accuracy."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: an F statistic by hand',
                "body": (
                    'One feature with values 1, 2, 3 and 7 for four rows in classes 0, 0, 1 and 1. The class means are 1.5 and 5.0, and the overall mean is 3.25.'
                    '\n\n'
                    '    between = 2·(1.5 − 3.25)² + 2·(5.0 − 3.25)² = 12.25,  with G − 1 = 1 degree of freedom'
                    '\n'
                    '    within  = (1 − 1.5)² + (2 − 1.5)² + (3 − 5)² + (7 − 5)² = 8.5,  with n − G = 2'
                    '\n'
                    '    F = (12.25 / 1) / (8.5 / 2) = 2.882'
                    '\n\n'
                    'f_classif returns 2.8824. Under the null hypothesis of equal class means, F follows an F(1, 2) distribution, whose 5% critical value is 18.51, so this feature is far from significant on four rows.'
                    '\n\n'
                    'Scale this up to the code below: 3000 candidate columns and 150 rows. The 5% critical value of F(1, 148) is 3.905, and about 3000 × 0.05 = 150 pure-noise columns exceed it by chance. Keeping the 15 largest F values selects the most extreme of those accidents, which is why their cross-validated AUC after selection on all rows, 0.899, says nothing about the population.'
                ),
            },
            "code": {
                "title": 'Selecting 15 of 3000 noise features, outside and inside the folds',
                "source": _CODE_SELECTION,
                "explanation": 'No column carries any signal, yet selecting the 15 with the largest F on all 150 rows and then cross-validating gives an AUC of 0.899. Repeating the selection inside each training fold gives 0.539, near the true 0.5. The folds agree on nothing: no feature is chosen in all five, and 52 are chosen at least once. With 5 genuinely useful columns, each fold finds only 2 or 3 of them among its 15 choices.',
            },
            "practice": [
                'Implement f_scores in Exercise 3 of the build notebook, check it against f_classif, and reproduce the gap between 0.914 and 0.533.',
                'Change k in the code above to 1, 15 and 100 and record the AUC obtained when selecting outside the loop. Explain the pattern.',
                'Tune k with GridSearchCV over a pipeline of SelectKBest and LogisticRegression, and wrap the search in cross_val_score (nested cross-validation). Compare the nested score with the best inner score.',
                'Using the ablation table of the build notebook, write a one-paragraph recommendation of which feature blocks to keep, citing each contribution with its standard error.',
            ],
            "build_step": 9,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────
        {
            "title": 'Documenting a feature set',
            "definition": "A feature set is a versioned contract describing each feature's definition, source, transformation, freshness and ownership.",
            "application": 'A feature dictionary records that days_since_last_login is computed nightly from the authentication log, excludes admin accounts and is owned by the growth team.',
            "pitfall": 'Leaving feature definitions in notebook cells lets a retrained model silently use a different calculation, so training and serving pipelines must share one definition.',
            "objectives": [
                'Write a feature definition that states the entity, source, as-of rule, transformation, freshness, exclusions, owner and version.',
                'Version a feature set with a fingerprint of its definitions and fitted parameters, and say when the version must change, as in Step 10 of the build.',
                'Detect training-serving skew with a parity check that compares features computed by two paths on the same rows.',
            ],
            "sections": [
                {
                    "title": 'What a feature definition must say',
                    "body": (
                        'A feature definition must let another analyst recompute the same value for the same entity at the same moment. A formula is not enough. The definition needs:'
                        '\n\n'
                        '- name and entity: days_since_last_login, per customer_id;'
                        '\n'
                        '- source: the table or event stream, and any filters (excludes admin accounts);'
                        '\n'
                        '- as-of rule: which events count relative to the prediction moment t (strictly before t);'
                        '\n'
                        '- transformation: the formula with its units, and the treatment of missing values and edge cases (null if there was no login);'
                        '\n'
                        '- fitted parameters: training mean and scale, vocabulary, encoding table, and the data they were fitted on;'
                        '\n'
                        '- freshness: how often the value is recomputed, and how old its inputs can be;'
                        '\n'
                        '- owner and version.'
                        '\n\n'
                        "In the build notebook, FRAME_DEFINITIONS records the per-row definitions, and feature_contract adds every block's columns, steps and fitted parameters and the 57 output names. Words and code must agree, so the contract is only useful if the feature code is generated from it or tested against it."
                    ),
                },
                {
                    "title": 'Versions and fingerprints',
                    "body": (
                        "A model is trained on one exact feature set. If a definition or a fitted parameter changes, the model's inputs change meaning, so the feature set needs a version that changes with it. Two tools complement each other:"
                        '\n\n'
                        '- A version number chosen by people: a new major version when a definition changes meaning (a 28-day window becomes 30 days), a minor version for an added feature, a patch for a documentation fix.'
                        '\n'
                        '- A fingerprint computed by code: a hash, such as SHA-256, of the contract serialised in a canonical form (JSON with sorted keys), so that key order does not matter and any change to any value changes the hash.'
                        '\n\n'
                        "In the build notebook, refitting the same definitions on other rows and editing the login window to 30 days each change the 16-digit fingerprint. In the code below, changing one phrase of a definition, 'strictly before t' to 'up to and including t', changes the fingerprint from 26e233dbd7eb to b1f11932038e."
                        '\n\n'
                        'Store the fingerprint with the trained model. Before serving, the system computes the fingerprint of the feature set it is about to use and refuses to serve a model trained on another one. A version number can be forgotten when someone edits a definition; a fingerprint mismatch cannot.'
                    ),
                },
                {
                    "title": 'Training-serving skew and parity tests',
                    "body": (
                        'Training-serving skew is any difference between the features a model was trained on and the features it receives in production. Common causes:'
                        '\n\n'
                        '- two implementations: a batch pipeline for training and a separately written service for serving;'
                        '\n'
                        "- fitted parameters recomputed instead of loaded, such as a scaler fitted on the request batch or a vocabulary rebuilt from today's text;"
                        '\n'
                        '- time semantics: an inclusive instead of an exclusive window boundary, another time zone, inputs fresher or staler than in the training extract;'
                        '\n'
                        '- defaults: a missing value served as 0 where training imputed the median.'
                        '\n\n'
                        'A parity test catches these before release: compute features for the same rows through the training path and the serving path, and compare every column against a tolerance. In Step 10 of the build notebook, a serving path that re-standardised each request batch with pandas-style ddof = 1 and rounded recency down to whole days differed on 5 of the 57 features, by up to 0.7211 in standardised units; the shared pipeline_transform differed on none. In the code below, standardising an 8-row request with its own mean and standard deviation instead of the stored training parameters shifts the feature by up to 0.122 standard deviations. Run the parity test on every release, and monitor feature distributions in production.'
                    ),
                },
                {
                    "title": 'Freshness and feature stores',
                    "body": (
                        'Freshness belongs in the definition because it changes the value. A feature recomputed nightly is up to a day old when it is used, and a model trained on exact as-of values learns from fresher information than it will receive. Either train on the values as they would have been served, staleness included, or make serving compute the feature fresh.'
                        '\n\n'
                        'Feature stores organise this. An offline store keeps the history of feature values with timestamps, so that a training set can be built with point-in-time joins, giving each label row the feature values as they were at its own prediction moment. An online store serves the latest values with low latency. Both are fed from one definition.'
                        '\n\n'
                        "With or without a feature store, the principles are the same: one definition, point-in-time correctness for training, the same code and fitted parameters for serving, and a fingerprint that identifies them. The rubric of this course's capstone asks for exactly this: a feature dictionary that lets another analyst rebuild the set."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: how stale is a nightly feature?',
                "body": (
                    'days_since_last_login is recomputed every night at 02:00 from the login events up to 00:00. How old is the information behind a prediction?'
                    '\n\n'
                    '- A prediction at 02:00 uses the new snapshot, built from events up to midnight: its information is 2.0 hours old.'
                    '\n'
                    "- A prediction at 01:59 still uses the previous night's snapshot, built from events up to midnight of the day before: 25.98 hours old, nearly 26."
                    '\n'
                    '- Averaged over requests spread evenly across the day, the information is 13.99 hours old, 0.583 days.'
                    '\n\n'
                    'For a customer who has not logged in since the snapshot, the served value is therefore short by 0.583 days on average, and by up to about 1.08 days, while a model trained on exact as-of values never saw that error. For a customer who has logged in since midnight, the served value misses the login entirely.'
                    '\n\n'
                    "Two remedies: build the training set from the snapshots as they would have been served, so the model learns with the same staleness, or have the serving path add the hours elapsed since the snapshot. Either way the contract records 'recomputed nightly at 02:00 from events up to 00:00', because that sentence changes the feature's value."
                ),
            },
            "code": {
                "title": 'A fingerprinted definition and a parity check',
                "source": _CODE_CONTRACT,
                "explanation": "The contract's fingerprint, the first 12 hexadecimal digits of a SHA-256 of its sorted JSON, is 26e233dbd7eb; changing 'strictly before t' to 'up to and including t' gives b1f11932038e, so a model trained on one definition cannot silently be served the other. The stored training mean and standard deviation are 5.952 and 4.162, but the 8-row request batch has mean 6.222 and standard deviation 3.995: a service that re-standardises each batch shifts the feature by up to 0.122 standard deviations.",
            },
            "practice": [
                'Implement fingerprint and parity_report in Step 10 of the build notebook and reproduce the five features on which the hand-written serving path differs.',
                'Write a complete definition for logins_28d from the build notebook in the format of the code above, including its as-of rule and the value a customer with no logins gets.',
                'Change the version in the code above from 2.1.0 to 2.2.0 without changing the definition. Should the fingerprint change? Argue whether the version belongs inside the fingerprinted content.',
                'Design a parity test for a feature computed by a nightly batch job and served from an online store: which rows, which tolerance, and what happens when it fails?',
            ],
            "build_step": 10,
        },
    ],
    "references": [
        {
            "title": 'scikit-learn preprocessing documentation',
            "url": 'https://scikit-learn.org/stable/modules/preprocessing.html',
        },
        {
            "title": 'scikit-learn feature extraction documentation',
            "url": 'https://scikit-learn.org/stable/modules/feature_extraction.html',
        },
        {
            "title": 'Feature Engineering and Selection (free online book)',
            "url": 'https://www.feat.engineering/',
        },
        {
            "title": 'pandas window operations user guide',
            "url": 'https://pandas.pydata.org/docs/user_guide/window.html',
        },
    ],
    "capstone": {
        "title": 'A leakage-safe feature pipeline',
        "brief": 'Build a feature pipeline for a public tabular dataset with mixed numeric, categorical, temporal and text columns, fit every transformation inside cross-validation, and compare the engineered model against a raw-feature baseline with a written account of what each feature group contributes.',
        "deliverables": [
            'A pipeline that fits all transformations only on training folds',
            'A feature dictionary with source, definition and freshness for every column',
            'A leakage audit listing each risky feature and the test applied to it',
            'A short report comparing the baseline and engineered models',
        ],
        "rubric": [
            'Every transformation is fitted inside the training fold',
            'Encodings and scalings suit the feature type and model family',
            'Temporal and text features use only information available at prediction time',
            'The feature dictionary lets another analyst rebuild the set',
        ],
    },
    "notebook_title": 'From raw columns to a feature contract',
    "from_scratch": {
        "title": 'Build a leakage-safe feature pipeline',
        "summary": (
            'You build, with NumPy and a little pandas, the feature pipeline of a churn model: scalers, one-hot and out-of-fold target encoding, median imputation with missing-value indicators, quantile bins, calendar and as-of login-window features, interactions, safe ratios and bag-of-words counts, each with a fit/transform contract and each checked against scikit-learn. A pipeline object assembles them and reproduces ColumnTransformer, a cross-validation loop refits everything inside each training fold and reproduces cross_val_score fold by fold, and a fingerprinted feature contract with a parity check guards serving.'
            '\n\n'
            'Building it yourself is how you see where leakage enters: you measure the gap between a leaky and a leak-free score on the same data and folds, and a large fresh sample shows which one was right. You need pandas, the lessons on encoding, scaling, temporal features and leakage, and a working idea of cross-validation and ROC AUC.'
        ),
        "notebook": {
            "path": 'feature-engineering/build_from_scratch.ipynb',
            "title": 'Build it from scratch: a leakage-safe feature pipeline',
            "description": 'A guided notebook in ten steps with 29 functions to write, each checked against a hidden reference: scalers, one-hot and cross-fitted target encoding, imputation and quantile bins, as-of calendar and login-window features, interactions, bag-of-words, a pipeline object, leak-free cross-validation and a feature contract, all compared with scikit-learn, ending with a leakage audit on five samples against a 20,000-customer fresh sample.',
        },
        "estimated_minutes": 210,
        "steps": [
            {
                "title": 'Scalers that learn only from training rows',
                "goal": 'Separate every transformer into a fit that learns parameters from training rows and a transform that only applies them, starting with standardisation and min-max scaling.',
                "you_write": [
                    'fit_standard(X)',
                    'transform_standard(params, X)',
                    'fit_minmax(X)',
                    'transform_minmax(params, X)',
                ],
                "check": 'Both scalers match StandardScaler and MinMaxScaler to 2.2e-16; one validation fee scales to 1.007, outside [0, 1]; fitting on all 3000 rows instead of 2400 moves the mean tenure only from 623.12 to 622.49 days.',
            },
            {
                "title": 'One-hot encoding and unseen categories',
                "goal": 'Give each nominal category its own column, in the sorted order scikit-learn uses, and turn a category never seen in training into a row of zeros.',
                "you_write": [
                    'fit_onehot(values)',
                    'transform_onehot(categories, values)',
                ],
                "check": "The payment encoding equals OneHotEncoder(handle_unknown='ignore') exactly; postcode has 297 levels in the training rows, 130 of them with fewer than 5 rows, too many for one-hot columns.",
            },
            {
                "title": 'Out-of-fold target encoding',
                "goal": 'Encode a high-cardinality category by its smoothed churn rate, with stratified folds identical to StratifiedKFold, so that no training row is encoded with its own label.',
                "you_write": [
                    'stratified_kfold(y, k=5, seed=0)',
                    'fit_target_encoder(values, y, smooth=10.0)',
                    'transform_target_encoder(state, values)',
                    'oof_target_encode(values, y, folds, smooth=10.0)',
                ],
                "check": 'Out-of-fold codes equal TargetEncoder.fit_transform to 1.1e-16; a random identifier with no signal scores a training AUC of 0.932 when encoded in-sample, 0.529 out of fold and 0.497 on the validation rows.',
            },
            {
                "title": 'Missing values, logarithms and quantile bins',
                "goal": 'Impute medians with missing-value indicators, compress a skewed amount with log1p, and bin tenure at training quantiles as KBinsDiscretizer does.',
                "you_write": [
                    'fit_imputer(X)',
                    'transform_imputer(state, X)',
                    'quantile_bin_edges(x, n_bins=5)',
                    'apply_bins(edges, x)',
                ],
                "check": 'Imputer and bins match SimpleImputer and KBinsDiscretizer exactly; spend skewness falls from 4.14 to 0.15 after log1p; churn is 0.380 where spend is missing against 0.212 where it is recorded.',
            },
            {
                "title": 'Point-in-time features from timestamps',
                "goal": 'Compute weekday, month and cyclical features, and login counts and recency from an event log, using only events before the prediction moment.',
                "you_write": [
                    'calendar_features(dates)',
                    'as_of_activity(event_ids, event_times, ids, cutoff, window_days=28)',
                ],
                "check": 'Both match pandas exactly; the 28-day login count alone scores an AUC of 0.706 as of the cutoff and 0.786 when the window is moved 14 days past it.',
            },
            {
                "title": 'Interaction and ratio features',
                "goal": 'Build pairwise products as PolynomialFeatures does, and ratios with an explicit rule for zero denominators.',
                "you_write": [
                    'pairwise_products(X)',
                    'safe_ratio(numerator, denominator, fill=0.0)',
                ],
                "check": 'Products match PolynomialFeatures exactly; churn rises from 0.391 to 0.595 across fee bands for new customers and falls from 0.238 to 0.149 for the rest; plain division gives 87 inf and 56 nan values, safe_ratio none.',
            },
            {
                "title": 'Bag-of-words text features',
                "goal": 'Tokenise ticket text, fit a vocabulary with a minimum document frequency on training rows only, and count terms as CountVectorizer does.',
                "you_write": [
                    'tokenize(text)',
                    'fit_vocabulary(docs, min_df=1)',
                    'transform_counts(vocabulary, docs)',
                ],
                "check": "The 32-term vocabulary and the count matrix equal CountVectorizer(min_df=5)'s; tickets containing 'cancel' churn at 0.718 and those containing 'thanks' at 0.091, against 0.223 overall.",
            },
            {
                "title": 'A pipeline object',
                "goal": 'Route blocks of columns through chains of fitted steps, using the cross-fitted fit_transform for training rows and transform alone for new rows.',
                "you_write": [
                    'pipeline_fit_transform(blocks, data, y, cross_fit=True)',
                    'pipeline_transform(blocks, states, data)',
                ],
                "check": "The 2400 × 57 training matrix matches scikit-learn's ColumnTransformer to 1.1e-16, out-of-fold target codes included, and the 600 × 57 validation matrix matches exactly.",
            },
            {
                "title": 'Leakage-free cross-validation',
                "goal": 'Refit the whole pipeline and the model inside every training fold, and measure the gap to the shortcut that fits the transformers on all rows first.',
                "you_write": [
                    'cross_val_auc(blocks, data, y, folds, C=1.0, cross_fit=True)',
                ],
                "check": "The per-fold AUCs equal cross_val_score's exactly; the leak-free CV AUC is 0.8748 against 0.9010 for the leaky shortcut, which is higher in all 5 folds.",
            },
            {
                "title": 'A feature contract and a train/serve parity check',
                "goal": 'Fingerprint the feature definitions and fitted parameters, and compare the features computed by a serving path with the batch features column by column.',
                "you_write": [
                    'fingerprint(contract)',
                    'parity_report(expected, served, names, atol=1e-9)',
                ],
                "check": 'Refitting on other rows or editing the 28-day window changes the fingerprint; the shared transform passes the parity check, while a hand-written serving path differs on 5 of the 57 features, by up to 0.7211.',
            },
        ],
        "outcome": "Over five samples, the engineered pipeline's leak-free CV AUC (0.8812) is within 0.004 of its AUC on a 20,000-customer fresh sample (0.8847) and 0.11 above the raw baseline (0.7672), while fitting the transformers before cross-validation with an in-sample target code reports 0.9046, a measured gap of +0.0234 ± 0.0010 that the fresh sample (0.8852) does not confirm.",
    },
}
