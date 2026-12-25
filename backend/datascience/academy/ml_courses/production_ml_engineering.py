"""Course 55: Production ML Engineering and MLOps.

See ``datascience.academy.ml_courses`` for the lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_LIFECYCLE = '''import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 20_000
x1 = rng.normal(size=n)
x2 = 0.8 * x1 + 0.6 * rng.normal(size=n)            # correlated with x1 (correlation 0.8)
y = (rng.random(n) < 1 / (1 + np.exp(-(x1 + x2 - 0.5)))).astype(int)
X = np.column_stack([x1, x2])

both = LogisticRegression().fit(X, y)
only_x1 = LogisticRegression().fit(X[:, :1], y)     # an upstream table stops supplying x2
print("weights with x1 and x2:", np.round(both.coef_[0], 2))
print("weight of x1 once x2 is gone:", np.round(only_x1.coef_[0], 2))

# Another team flags applicants whose score exceeds 0.7, a threshold tuned on the old model
old = both.predict_proba(X)[:, 1] > 0.7
new = only_x1.predict_proba(X[:, :1])[:, 1] > 0.7
print(f"flagged by the old model {old.mean():.3f}, by the new one {new.mean():.3f}")
print(f"flags that changed: {np.mean(old != new):.3f}")
'''

_CODE_REPRODUCIBLE = '''import hashlib
import math
import pickle
import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=500, n_features=8, random_state=0)


def artifact_digest(seed):
    """SHA-256 of a tree that tries 3 random features at each split, so the seed matters."""
    model = DecisionTreeClassifier(max_features=3, random_state=seed).fit(X, y)
    return hashlib.sha256(pickle.dumps(model)).hexdigest()


print("seed 0 twice, identical bytes:", artifact_digest(0) == artifact_digest(0))
print("seed 0 and seed 1, identical bytes:", artifact_digest(0) == artifact_digest(1))

# The same numbers summed in a different order: what parallel reductions do
x = np.random.default_rng(1).normal(size=100_000).astype(np.float32)
pairwise = float(np.sum(x))                    # NumPy adds in pairs
one_by_one = float(np.cumsum(x)[-1])           # left to right
reversed_order = float(np.cumsum(x[::-1])[-1])
exact = math.fsum(x.astype(np.float64))        # correctly rounded
print(f"pairwise {pairwise:.6f}, left to right {one_by_one:.6f}, reversed {reversed_order:.6f}, exact {exact:.6f}")
'''

_CODE_TRACKING = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
runs, n_valid, n_test, n_new = 40, 1000, 1000, 100_000
true_accuracy = 0.80                    # every one of the 40 runs is equally good
log = pd.DataFrame({
    "run": [f"run-{i:02d}" for i in range(runs)],
    "valid_acc": rng.binomial(n_valid, true_accuracy, runs) / n_valid,
    "test_acc": rng.binomial(n_test, true_accuracy, runs) / n_test,
})
new_data = rng.binomial(n_new, true_accuracy, runs) / n_new    # what each run scores on new data

by_test, by_valid = log["test_acc"].idxmax(), log["valid_acc"].idxmax()
print(f"picked by test score:  {log.run[by_test]}, reported test {log.test_acc[by_test]:.3f}, new data {new_data[by_test]:.3f}")
print(f"picked by validation:  {log.run[by_valid]}, reported test {log.test_acc[by_valid]:.3f}, new data {new_data[by_valid]:.3f}")
print(f"test scores of 40 identical runs range from {log.test_acc.min():.3f} to {log.test_acc.max():.3f}")
'''

_CODE_SERIALISATION = '''import hashlib
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
X = np.column_stack([rng.normal(50, 12, 2000), rng.normal(0.35, 0.12, 2000)])   # income, debt ratio
risk = 1 / (1 + np.exp(0.04 * (X[:, 0] - 50) - 4 * (X[:, 1] - 0.35)))
y = (rng.random(2000) < risk).astype(int)
pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)


def fingerprint(model, rows):
    return hashlib.sha256(np.round(model.predict_proba(rows)[:, 1], 6).tobytes()).hexdigest()


reloaded = pickle.loads(pickle.dumps(pipeline))       # bytes we just made ourselves: safe to load
print("whole pipeline reloaded, same fingerprint:", fingerprint(reloaded, X[:200]) == fingerprint(pipeline, X[:200]))
bare = pickle.loads(pickle.dumps(pipeline[-1]))        # the classifier saved without its scaler
print(f"bare classifier on raw inputs: {np.mean(bare.predict(X) != pipeline.predict(X)):.1%} of decisions change")


class Payload:                                         # what a malicious file can contain
    def __reduce__(self):
        return (print, ("this line was printed by pickle.loads",))


pickle.loads(pickle.dumps(Payload()))
'''

_CODE_REGISTRY = '''import numpy as np

rng = np.random.default_rng(0)
n = 10_000
region = rng.choice(["north", "south", "west"], n, p=[0.5, 0.3, 0.2])
u = rng.random(n)                                       # shared difficulty: both models see the same rows
champion = u < np.where(region == "west", 0.76, 0.82)   # 1 = the champion classified the row correctly
challenger = u < np.where(region == "west", 0.72, 0.84) + rng.normal(0, 0.05, n)

print(f"{'slice':>6} {'rows':>6} {'champion':>9} {'challenger':>11}   difference and 95% interval")
for name in ["all", "north", "south", "west"]:
    rows = np.ones(n, bool) if name == "all" else region == name
    d = challenger[rows].astype(float) - champion[rows]         # paired differences: -1, 0 or +1
    mean, se = d.mean(), d.std(ddof=1) / np.sqrt(rows.sum())
    print(f"{name:>6} {rows.sum():>6} {champion[rows].mean():>9.3f} {challenger[rows].mean():>11.3f}"
          f"   {mean:+.3f} [{mean - 1.96 * se:+.3f}, {mean + 1.96 * se:+.3f}]")
'''

_CODE_CONTAINERS = '''import math

setup_ms, per_item_ms = 5.0, 0.5            # assumed cost of one model call: measure your own
peak_rps, target_utilisation = 2000, 0.7

print("containers needed for a peak of 2,000 requests per second at 70% utilisation:")
for batch in (1, 4, 16, 32):
    capacity = 1000 * batch / (setup_ms + per_item_ms * batch)        # requests per second, full batches
    containers = math.ceil(peak_rps / (target_utilisation * capacity))
    print(f"   max batch {batch:>2}: {capacity:7.1f} requests/s per container -> {containers:>2} containers")

print("mean queueing delay in an M/M/1 queue, in units of the service time, rho / (1 - rho):")
for rho in (0.5, 0.7, 0.9, 0.95):
    print(f"   utilisation {rho:.2f}: {rho / (1 - rho):5.2f}")

# A rolling update takes one container out of service at a time
capacity = 1000 * 16 / (setup_ms + per_item_ms * 16)
for running in (3, 2):
    print(f"with {running} of 3 containers serving: utilisation {peak_rps / (running * capacity):.2f}")
'''

_CODE_LATENCY = '''import numpy as np

rng = np.random.default_rng(0)
n = 100_000
latency = rng.lognormal(np.log(20), 0.3, n)              # most requests take about 20 ms
slow = rng.random(n) < 0.02                              # 2% take a slow path (a cold cache, a pause)
latency[slow] += rng.exponential(200, slow.sum())

p50, p95, p99 = np.percentile(latency, [50, 95, 99])
print(f"mean {latency.mean():.1f} ms, p50 {p50:.1f} ms, p95 {p95:.1f} ms, p99 {p99:.1f} ms")
print(f"share of requests slower than the mean: {np.mean(latency > latency.mean()):.3f}")

# A page that waits for k independent calls is as slow as the slowest of them
for k in (1, 10, 50):
    slowest = latency[rng.integers(0, n, size=(20_000, k))].max(axis=1)
    print(f"page with {k:>2} calls: median {np.median(slowest):6.1f} ms, "
          f"P(some call slower than p99) = {np.mean(slowest > p99):.3f} (formula {1 - 0.99 ** k:.3f})")
'''

_CODE_TESTING = '''import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 4000
X = np.column_stack([rng.normal(50, 12, n), np.clip(rng.normal(0.35, 0.12, n), 0, 1), rng.poisson(0.6, n)])
logit = -0.04 * (X[:, 0] - 50) + 4 * (X[:, 1] - 0.35) + 0.6 * X[:, 2] - 0.6   # risk rises with late payments
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X_train, y_train, X_test, y_test = X[:3000], y[:3000], X[3000:], y[3000:]


def directional_violations(model, rows):
    """Share of rows for which one more late payment lowers the predicted risk."""
    more = rows.copy()
    more[:, 2] += 1
    return np.mean(model.predict_proba(more)[:, 1] < model.predict_proba(rows)[:, 1] - 1e-9)


for model in (LogisticRegression(max_iter=1000), DecisionTreeClassifier(max_depth=8, random_state=0)):
    model.fit(X_train, y_train)
    print(f"{type(model).__name__:22s} accuracy {model.score(X_test, y_test):.3f}, "
          f"directional violations {directional_violations(model, X_test):.1%}")

batch = X_test.copy()
batch[:50, 1] *= 100                     # an upstream change: 50 debt ratios arrive as percentages
print("mean debt ratio of the batch:", round(batch[:, 1].mean(), 3), "| rows outside [0, 1]:",
      int(np.sum((batch[:, 1] < 0) | (batch[:, 1] > 1))))
'''

_CODE_CICD = '''import numpy as np
from sklearn.linear_model import LogisticRegression


def data(n, seed):
    r = np.random.default_rng(seed)
    X, region = r.normal(size=(n, 4)), r.integers(0, 3, n)
    logit = X @ np.array([1.0, -0.8, 0.6, 0.3]) + 0.8 * (region == 2) - 0.3
    return np.column_stack([X, region == 2]), region, (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)


X, region, y = data(6000, 1)
X_new, _, y_new = data(6000, 3)                        # next month's data, for the retrain
X_hold, region_hold, y_hold = data(4000, 2)            # the gate's fixed holdout
production = LogisticRegression().fit(X, y)


def gate(candidate, max_drop=0.02):
    """Block when the candidate is worse than production by more than max_drop overall or in a region."""
    slices = {"all": np.ones(len(y_hold), bool), **{r: region_hold == r for r in (0, 1, 2)}}
    failing = [name for name, rows in slices.items()
               if production.score(X_hold[rows], y_hold[rows]) - candidate.score(X_hold[rows], y_hold[rows]) > max_drop]
    return "promote" if not failing else f"block {failing}"


zeroed = X_new.copy()
zeroed[:, 0] = 0.0                                     # a failed join filled the strongest feature with 0
for name, (Xc, yc) in {"healthy retrain": (X_new, y_new), "labels shifted one row": (X_new, np.roll(y_new, 1)),
                       "strongest feature all zeros": (zeroed, y_new)}.items():
    candidate = LogisticRegression().fit(Xc, yc)
    print(f"{name:28s} holdout accuracy {candidate.score(X_hold, y_hold):.3f} -> {gate(candidate)}")
print(f"production holdout accuracy {production.score(X_hold, y_hold):.3f}")
'''

_CODE_DRIFT = '''import numpy as np
from sklearn.linear_model import LogisticRegression


def world(n, seed, shift=0.0, effect=-1.0):
    r = np.random.default_rng(seed)
    x = r.normal(0, 1, (n, 2)) + [shift, 0.0]
    p = 1 / (1 + np.exp(-(1.5 * x[:, 0] + effect * x[:, 1])))
    return x, (r.random(n) < p).astype(int)


def psi(reference, current, bins=10, eps=1e-4):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1]
    r = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=bins) / len(reference)
    c = np.bincount(np.searchsorted(edges, current, side="right"), minlength=bins) / len(current)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


X, y = world(20_000, 0)
model = LogisticRegression().fit(X, y)
scenarios = {"no change": world(5000, 1), "inputs shift (x1 + 0.7)": world(5000, 2, shift=0.7),
             "relationship changes (x2 reverses)": world(5000, 3, effect=+1.0)}
for name, (Xc, yc) in scenarios.items():
    p = model.predict_proba(Xc)[:, 1]
    print(f"{name:36s} PSI x1 {psi(X[:, 0], Xc[:, 0]):.3f}  PSI x2 {psi(X[:, 1], Xc[:, 1]):.3f}  "
          f"mean prediction {p.mean():.3f}  accuracy {model.score(Xc, yc):.3f}")
'''

_CODE_CANARY = '''import math
from scipy.stats import norm


def canary_size(p0, p1, alpha, power):
    """Canary applicants needed to detect error rate p1 against p0 (large control group, one-sided test)."""
    z_alpha, z_beta = norm.ppf(1 - alpha), norm.ppf(power)
    return math.ceil(((z_alpha * math.sqrt(p0 * (1 - p0)) + z_beta * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2)


alpha = 1 - norm.cdf(3.0)                       # one-sided, z = 3: about 0.00135
applicants_per_hour, west_share = 1200, 0.2
for p1 in (0.40, 0.45, 0.50):
    n = canary_size(0.35, p1, alpha, power=0.8)
    hours = [n / (applicants_per_hour * west_share * fraction) for fraction in (0.05, 0.2)]
    print(f"west error 0.35 -> {p1:.2f}: {n:>4} west canary applicants; {hours[0]:5.1f} h at a 5% canary, {hours[1]:4.1f} h at 20%")

# Looking at 4 slices after each of 5 blocks: a bound on the false-alarm rate of an identical model
for z in (1.96, 3.0):
    print(f"z = {z}: at most {min(1.0, 20 * (1 - norm.cdf(z))):.3f} chance of a false rollback (union bound over 20 looks)")
'''

_CODE_RETRAINING = '''import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)


def applicants(n):
    X = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-(X @ np.array([1.0, 0.7, -0.5]) - 0.4)))
    return X, (rng.random(n) < p).astype(int)


X_old, y_old = applicants(10_000)                    # loans old enough for every default to have happened
X_new, y_new = applicants(10_000)                    # recent loans: most defaults have not happened yet
y_new_seen = y_new * (rng.random(10_000) < 0.4)      # only 40% of eventual defaults recorded so far
X_test, y_test = applicants(20_000)

training_sets = {"mature outcomes only": (X_old, y_old),
                 "plus immature recent outcomes": (np.vstack([X_old, X_new]), np.concatenate([y_old, y_new_seen]))}
print(f"true default rate of new applicants: {y_test.mean():.3f}")
for name, (X, y) in training_sets.items():
    p = LogisticRegression().fit(X, y).predict_proba(X_test)[:, 1]
    approved = p < 0.3
    print(f"{name:30s} predicted rate {p.mean():.3f}; approves {approved.mean():.1%}, "
          f"of whom {y_test[approved].mean():.3f} default")
'''

SPEC = {
    "number": 55,
    "id": "production-ml-engineering",
    "title": "Production ML Engineering and MLOps",
    "level": "Advanced",
    "track": "Machine learning",
    "description": (
        "Operating machine learning reliably after the notebook: reproducible training, experiment tracking, "
        "data and model versioning, registries, containerised serving and inference APIs, testing, CI/CD for "
        "models, drift monitoring, canary releases with rollback, and governed retraining. Each practice is "
        "tied to the failure it prevents. Furina's own Experiments, Model Registry, Deployments and "
        "Monitoring pages are used as a worked platform."
    ),
    "prerequisites": [
        "Leakage-safe feature pipelines and model evaluation from Feature Engineering.",
        "Writing, testing and packaging Python code from Advanced Python for Data Analysis.",
        "Randomised comparisons and guardrail metrics from Experimental Design.",
        "Helpful: Designing Machine Learning Systems in the Course Library, which covers system architecture and contracts.",
    ],
    "prerequisite_courses": [
        "feature-engineering",
        "advanced-python-for-data-analysis",
        "experimental-design",
    ],
    "outcomes": [
        "Make a training run reproducible and traceable from prediction back to data, code, configuration and environment",
        "Package and serve a model behind a validated, measured API, with registry-based promotion and rollback",
        "Build CI/CD for ML with data validation, behavioural tests and an evaluation gate",
        "Monitor drift and performance, run canary releases, and govern automated retraining",
    ],
    "lesson_topics": [
        # ── 1 The ML lifecycle and technical debt ───────────────────────────────────
        {
            "title": "The ML lifecycle and technical debt",
            "definition": "The loop of data collection, training, validation, deployment, monitoring and retraining, in which glue code, hidden feedback and undeclared consumers accumulate maintenance cost.",
            "application": "Map every stage to an owner, an artifact and an automated check; in a production system the model code is usually a small part of what must be maintained.",
            "pitfall": "Treating the notebook that produced a good model as the deliverable: without versioned data, code and environment nobody can retrain, debug or audit it.",
            "objectives": [
                "Map each stage of the ML lifecycle to an owner, a versioned artifact and an automated check, using the nine steps of the build notebook as the worked case.",
                "Recognise the forms of ML technical debt named by Sculley et al., such as entanglement, glue code, hidden feedback loops and undeclared consumers, in a running system.",
                "Explain with a worked calculation why changing one input, or the scale of a score, changes decisions far downstream of the model.",
            ],
            "sections": [
                {
                    "title": "The loop, stage by stage",
                    "body": (
                        "A production model goes round the same loop again and again. Data is collected and validated; a model is trained and evaluated; a version is registered and approved; it is deployed; its inputs, predictions and outcomes are monitored; and monitoring eventually triggers retraining, which starts the loop again. Each stage hands an artifact to the next, and each artifact can be identified and checked:"
                        "\n\n"
                        "- Data: a dataset version with a content hash and a schema, checked by data validation."
                        "\n"
                        "- Training: a run record with the code commit, configuration, environment and metrics, checked by comparing or reproducing runs."
                        "\n"
                        "- Model: a registered version pointing at an immutable artifact, checked by an evaluation gate on identical data, slice by slice."
                        "\n"
                        "- Deployment: a routing decision about which version serves whom, checked by health probes and a canary."
                        "\n"
                        "- Monitoring: drift statistics, latency percentiles and outcome metrics, checked against calibrated thresholds."
                        "\n\n"
                        "Furina's lifecycle platform records the same chain, from a dataset version through experiment runs and model versions to deployments and monitoring, and the build notebook rebuilds a small working version of it in nine steps."
                    ),
                },
                {
                    "title": "Where the debt accumulates",
                    "body": (
                        "Sculley and colleagues argued that machine learning systems accumulate technical debt faster than ordinary software, because their behaviour depends on data as much as on code, and data has no compiler. Their categories are worth knowing by name:"
                        "\n\n"
                        "- Entanglement: features interact, so changing anything changes everything. Removing one input re-weights all the others, as the code below shows."
                        "\n"
                        "- Glue code and pipeline jungles: most of the system is code that moves and reshapes data around a small model, and it grows by accretion."
                        "\n"
                        "- Hidden feedback loops: the model's decisions shape the data it is later trained on, for example when only approved applicants ever have repayment outcomes."
                        "\n"
                        "- Undeclared consumers: other teams read the model's scores or logs without saying so, and a harmless change to the model silently changes their system."
                        "\n"
                        "- Configuration and data dependencies: thresholds, feature lists and upstream tables change without review."
                        "\n\n"
                        "None of these shows up in a unit test of the model code. They show up as a dashboard that drifts, a threshold that no longer means what it did, or a retrained model that nobody can explain."
                    ),
                },
                {
                    "title": "Making every hand-off checkable",
                    "body": (
                        "The remedy is not less machine learning but more explicit interfaces. For every stage, name an owner who answers for it, a versioned artifact that it produces, and an automated check that must pass before the next stage may consume the artifact."
                        "\n\n"
                        "The build notebook makes each of these concrete. The artifact store gives every model an identity, the SHA-256 digest of its bytes. The registry records who moved which version to which stage, and why. The request schema is the contract between callers and the model. The release controller turns a canary's outcomes into a recorded decision. Each piece is small, but together they answer questions that a notebook on someone's laptop cannot: which data produced this model, which version answered this request, who approved it, and what happens if it turns out to be wrong."
                        "\n\n"
                        "A useful audit of an existing system is to draw its loop, then mark every stage whose output has no version or hash, and every hand-off with no automated check. Those marks are where the debt sits, and they are a better priority list than the model's accuracy."
                    ),
                },
                {
                    "title": "One turn of the loop in the build",
                    "body": (
                        "The end-to-end simulation in Step 9 of the build runs one turn of the loop and shows why each stage exists. Version 2 of the credit-risk model was trained and validated on an offline table in which, unnoticed, the west region's card balances had never been converted from the local currency. The offline comparison scored it above version 1 on every slice, overall 0.6903 against 0.6613, so it was registered and moved to staging with that evidence."
                        "\n\n"
                        "Training and validation shared the defect, so no offline check could see it. The next stages could. In shadow mode, version 2's decisions differed from version 1's for 47.6% of western requests, against 8.8% to 10.0% elsewhere. In the canary, after 15,000 requests, its west error rate was 0.492 against 0.362, and the release controller rolled it back: a routing change and a registry event naming the controller and the failing slice, with version 1 serving throughout. The defect itself lives upstream, in the feature pipeline, and fixing it is the next turn of the loop."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: an undeclared consumer",
                "body": (
                    "A collections team reads the credit model's scores from a shared table and calls every applicant whose predicted probability of default is at least 0.6. Nobody told the credit team. Suppose the model's logits are roughly normal with mean −0.5 and standard deviation 1.5. A probability of 0.6 is a logit of ln(0.6/0.4) = 0.4055, so the share of applicants called is"
                    "\n\n"
                    "    P(logit ≥ 0.4055) = 1 − Φ((0.4055 + 0.5) / 1.5) = 1 − Φ(0.604) = 0.273"
                    "\n\n"
                    "or 2,730 calls on a day with 10,000 applicants. The credit team now recalibrates its model, dividing every logit by 1.5 so that the probabilities match observed default rates better. The ranking of applicants does not change at all, so every ranking metric the credit team checks is identical. But the logits now have mean −0.333 and standard deviation 1.0, and the share above 0.4055 falls to 1 − Φ(0.739) = 0.230: 2,300 calls a day, 430 fewer, a drop of 15.8%."
                    "\n\n"
                    "Nothing in the collections code changed and no test failed; the change would surface weeks later as unexplained collection losses. Declaring the consumer, versioning the meaning of the score together with the model, or monitoring the share of scores above each consumer's threshold would each have caught it on the first day."
                ),
            },
            "code": {
                "title": "Entanglement: removing one input re-weights the others",
                "source": _CODE_LIFECYCLE,
                "explanation": (
                    "With both inputs the model gives them weights of 1.0 and 0.99. When the upstream table stops supplying x2 and the model is retrained, the weight of x1 jumps to 1.68, because x1 now stands in for its correlated partner: no weight means anything on its own. A team that flags scores above 0.7 sees its flag rate move from 0.242 to 0.222, and 7.9% of individual flags change, although nobody touched that team's code."
                ),
            },
            "practice": [
                "In Step 9 of the build notebook, take each line of the audit trail that the release prints and name the artifact and the automated check behind it. Then name one stage of the loop that the simulation leaves out.",
                "Rerun the entanglement code with the correlation between x1 and x2 set to 0 and to 0.95, by changing the 0.8 and 0.6 that build x2. How does the weight of x1 change when x2 is dropped, and why?",
                "Pick a model you trained in an earlier course and list everything that would read its predictions, logs or thresholds once deployed. For each consumer, write the check that would warn you that a model change affected it.",
            ],
            "build_step": 9,
        },
        # ── 2 Reproducible training runs ────────────────────────────────────────────
        {
            "title": "Reproducible training runs",
            "definition": "Pinning everything that determines a model, namely code commit, data version, environment, configuration and random seeds, so the same inputs regenerate the same artifact.",
            "application": "Lock dependencies, record the commit and the dataset hash with every run, and containerise the training environment; document any nondeterministic GPU operations.",
            "pitfall": "Assuming a fixed seed guarantees identical results across hardware and library versions: parallel reductions and some GPU kernels still differ.",
            "objectives": [
                "List the five inputs that determine a trained model (code, data, environment, configuration and randomness) and record an identifier for each.",
                "Explain why a fixed seed does not guarantee bit-identical results, using the order of floating-point summation as the example.",
                "Use content hashes of data, configuration and artifacts, as Step 1 of the build does, to prove that two runs are identical or to locate where they differ.",
            ],
            "sections": [
                {
                    "title": "A model as a function of its inputs",
                    "body": (
                        "A trained model is the output of a computation, and like any computation it is determined by its inputs:"
                        "\n\n"
                        "    model = train(code, data, environment, configuration, randomness)"
                        "\n\n"
                        "Reproducibility means being able to name every one of these inputs exactly, so that the computation can be run again. Each has a natural identifier:"
                        "\n\n"
                        "- Code: the commit hash of the repository, with no uncommitted changes."
                        "\n"
                        "- Data: a content hash of the training data, or the identifier of an immutable dataset version."
                        "\n"
                        "- Environment: a lock file that pins every package version, and ideally the digest of a container image."
                        "\n"
                        "- Configuration: hyperparameters, feature list and split, serialised canonically and hashed."
                        "\n"
                        "- Randomness: every seed, including those for shuffling, initialisation and sampling."
                        "\n\n"
                        "Furina's experiment runs record all five: the dataset version and its content hash, the split and its seed, the preprocessing recipe, the raw and effective hyperparameters, the environment with library versions and the git commit, and a SHA-256 hash of the whole configuration, so that two runs are provably identical or provably not. When a run is reproduced in a different environment, Furina attaches a warning naming the difference rather than promising identical bytes."
                    ),
                },
                {
                    "title": "Why a fixed seed is not enough",
                    "body": (
                        "Floating-point addition is not associative: (a + b) + c can differ from a + (b + c) in the last bits, because each addition rounds. Any computation whose order of operations depends on the hardware, the number of threads or the library version can therefore give slightly different numbers from identical inputs. Parallel reductions split a sum across threads and combine partial sums in whatever order the threads finish; linear algebra libraries choose different kernels on different processors; some GPU operations accumulate with atomic additions whose order is not fixed."
                        "\n\n"
                        "The code below sums the same 100,000 numbers in three orders and gets three different float32 answers. A difference in the last digit early in training can grow: it changes a gradient, which changes the next step, and after many iterations two runs can reach different, equally good models. Library upgrades add larger changes, such as a new default solver or a different random-number stream."
                        "\n\n"
                        "So decide in advance what reproduced means for your model: bit-identical within one pinned environment, numerically equal within a tolerance across machines, or statistically equivalent, with metrics inside the spread seen across seeds."
                    ),
                },
                {
                    "title": "Checking a reproduction with hashes",
                    "body": (
                        "Content hashes turn reproducibility from a belief into a check. When the data, configuration and environment are pinned and every seed is fixed, retraining on the same machine should produce byte-identical artifacts. Step 1 of the build shows it: retraining version 1 with the same data and settings produces bytes with the same SHA-256 digest, so the content-addressed store files them at the address it already holds, while dropping a single training row produces a different digest."
                        "\n\n"
                        "When two digests differ, compare in stages, from cheapest to most expensive:"
                        "\n\n"
                        "1. The hashes of the inputs: data, configuration and environment. A mismatch locates an input that was not pinned."
                        "\n"
                        "2. The predictions on fixed reference rows, compared with a tolerance rather than exactly."
                        "\n"
                        "3. The evaluation metrics across several seeds. A difference smaller than the seed-to-seed spread is not evidence of anything; a larger one means some input changed."
                        "\n\n"
                        "Recording the hashes at the start of every run costs nothing, and it turns the question of why a retrained model differs into a comparison of two short records."
                    ),
                },
                {
                    "title": "Pinning the environment",
                    "body": (
                        "The environment is the input most often left loose. A requirements file that asks for any scikit-learn from 1.3 onwards can install a different version tomorrow, and a new minor version can change a default, a solver or a numerical detail. A lock file records the exact version, and usually a hash, of every package, including indirect dependencies, and a container image built from it also freezes the operating-system libraries. Pinning the image by its digest rather than by a tag makes the training environment a single identifier that can be stored with the run."
                        "\n\n"
                        "Two cautions apply. Pinning makes results repeatable, not correct: a pinned environment with a bug reproduces the bug faithfully. And pins age, because security fixes require upgrades. Upgrade deliberately: re-pin, retrain, and compare the new model with the old one on identical data, as a registry's promotion gate would, before accepting the change, rather than letting a new library version arrive silently with the next build and change predictions that nobody re-examined."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: hashing a configuration",
                "body": (
                    "A run's configuration has four entries: model logistic_regression, C equal to 1.0, seed 0 and data version 5e47068a. To hash it reproducibly, serialise it canonically, as JSON with sorted keys and no spaces, which gives the text"
                    "\n\n"
                    "    {\"C\":1.0,\"data\":\"5e47068a\",\"model\":\"logistic_regression\",\"seed\":0}"
                    "\n\n"
                    "Its SHA-256 digest begins a54b35d7d591. Writing the same dictionary with its keys in another order changes nothing, because sorting the keys produces identical text: the digest again begins a54b35d7d591. Writing C as the integer 1 instead of the float 1.0 changes the text to \"C\":1 and the digest to one beginning 3f5fe096a177, although scikit-learn would train exactly the same model. Canonical serialisation must therefore fix types as well as order, for example by validating the configuration against a schema that converts every value to its declared type before hashing."
                    "\n\n"
                    "The opposite failure is worse. A training script that also reads an environment variable missing from the configuration lets two different runs share one hash, and the hash then proves nothing. The rule is that everything the training code reads belongs inside the hashed configuration."
                ),
            },
            "code": {
                "title": "Same seed, same bytes; same numbers, different sums",
                "source": _CODE_REPRODUCIBLE,
                "explanation": (
                    "Training the same tree twice with seed 0 gives byte-identical pickles, so their SHA-256 digests agree, while seed 1 gives different bytes. The second part sums the same 100,000 float32 numbers three ways: NumPy's pairwise summation gives −459.057220, left to right gives −459.055328 and the reversed order −459.056885, while the correctly rounded sum is −459.057223. The inputs and the seed were identical; only the order of the additions changed."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, retrain version 1 with LogisticRegression(max_iter=1000, random_state=1) inside make_model and store it with put_artifact. The digest changes, yet the predicted probabilities are identical: check both, then explain why the bytes differ when the lbfgs solver ignores the seed, and what that means for using digests to compare runs.",
                "Write a function that returns the SHA-256 of a configuration after sorting its keys and converting every value to a declared type, and show that C given as 1 and as 1.0 then hash identically.",
                "Sum a float32 array of one million values in chunks of 10, 1,000 and 100,000 values, and compare each result with math.fsum. Which chunking is closest to the exact sum, and why?",
            ],
            "build_step": 1,
        },
        # ── 3 Experiment tracking ───────────────────────────────────────────────────
        {
            "title": "Experiment tracking",
            "definition": "Logging each run's parameters, metrics, artifacts and lineage to a queryable store, so runs can be compared, reproduced and promoted, as MLflow Tracking or Furina's Experiments page do.",
            "application": "Start logging at the beginning of a run, use one naming scheme, attach the evaluation report and data version, and compare runs only on the same validation split.",
            "pitfall": "Picking the best of many tracked runs by test score: easy comparison turns the test set into a validation set and biases the reported result.",
            "objectives": [
                "Design a run record that captures parameters, metrics, artifacts, lineage and environment, so that any run can be compared, reproduced and promoted.",
                "Quantify how optimistic the best of k runs looks when runs are chosen by test score, using the expected maximum of k noisy scores.",
                "Carry a tracked run's evidence into a registered version's lineage, as register_version does in Step 2 of the build.",
            ],
            "sections": [
                {
                    "title": "What a run record contains",
                    "body": (
                        "A tracking store holds one record per training run, grouped into experiments. MLflow Tracking, for example, organises runs into experiments and logs each run's parameters, metrics, tags and artifacts; Furina's Experiments page records the same kinds of information. A complete record has five parts:"
                        "\n\n"
                        "- Parameters: every hyperparameter, the feature list and the split, ideally with a hash of the whole configuration."
                        "\n"
                        "- Metrics: final scores on the validation split, and values over training steps where they exist."
                        "\n"
                        "- Artifacts: the serialised model, its evaluation report, plots and the prediction fingerprint on reference rows."
                        "\n"
                        "- Lineage: the data version or content hash, the code commit and any parent run."
                        "\n"
                        "- Environment and status: library versions, hardware, start and end times, and whether the run finished, failed or was abandoned."
                        "\n\n"
                        "Failed and abandoned runs are evidence too. They show which settings were tried and why they were dropped, and without them a later reader sees only the survivors of a search and overestimates how good the chosen configuration is."
                    ),
                },
                {
                    "title": "Comparing runs fairly",
                    "body": (
                        "A comparison between two runs means something only if everything except the change being studied was held fixed. That requires the same data version, the same split, the same metric code and, where the training is random, results over several seeds. Grouping runs by data version and configuration hash makes accidental comparisons across different data hard to make."
                        "\n\n"
                        "Report the spread as well as the mean. If five seeds of one configuration spread over a full point of validation accuracy, a second configuration that beats their mean by half a point in a single run has not been shown to be different. A paired comparison on identical rows, as in the lesson on registries, is more sensitive than comparing two independent averages, because the rows that are hard for one model tend to be hard for the other."
                        "\n\n"
                        "Finally, count the comparisons. A search over 200 configurations produces a best score that is partly luck, and the more configurations were tried, the larger the luck. A tracking store makes it cheap to try many things, which is exactly why it must also make it easy to see how many things were tried."
                    ),
                },
                {
                    "title": "The cost of looking at the test set",
                    "body": (
                        "Suppose k runs are all equally good, with true accuracy p, and each is scored on the same test set of n rows. Each score is p plus noise with standard deviation"
                        "\n\n"
                        "    σ = √(p(1 − p) / n)"
                        "\n\n"
                        "and the largest of k such scores is biased upwards. For independent normal noise, its expected value is at most"
                        "\n\n"
                        "    E[max] ≤ p + σ·√(2 ln k)"
                        "\n\n"
                        "With p = 0.80 and n = 1,000, σ is 0.01265, and for k = 40 the bound is 0.834. Choosing the run by test score and reporting that score therefore overstates accuracy, by 2.7 points on average in the worked example below and by 4.2 points in the code, although no run is better than another."
                        "\n\n"
                        "The protocol that avoids this is simple and strict. Choose among runs with validation scores only, evaluate the chosen run once on the test set, and report that number. If the test set has been looked at during selection, it has become a second validation set, and an honest estimate needs fresh data. Logging every evaluation on the test set, with its run and time, makes this discipline auditable instead of a matter of trust."
                    ),
                },
                {
                    "title": "From a tracked run to a registered version",
                    "body": (
                        "Tracking and registration answer different questions. The tracking store answers which of many attempts was best and why; the registry answers which few versions may serve traffic, and on what evidence. The bridge between them is lineage: when a run is promoted into the registry, its identifier, data version, code commit, configuration and metrics travel with the new version, so the registry entry points back to the full record."
                        "\n\n"
                        "Step 2 of the build enforces this at the boundary. register_version refuses a lineage that lacks the code version, the data fingerprint, the parameters or the metrics, and it copies the lineage into the version, so later changes to the run record cannot alter what the registry says about a deployed model. Furina's registration works the same way: a registered model version is immutable and carries its inference signature and an automatically generated model card."
                        "\n\n"
                        "One test is worth applying to any tracking setup: pick a model that is serving today and try to find, within five minutes, the exact rows it was trained on. If that is impossible, the tracking is a diary, not a record."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how lucky is the best of 40?",
                "body": (
                    "A team tries 40 configurations that are, unknown to them, equally good: each has a true accuracy of 0.80. Each run is scored on the same test set of 1,000 rows, so each score has a standard deviation of"
                    "\n\n"
                    "    σ = √(0.80 × 0.20 / 1000) = 0.01265"
                    "\n\n"
                    "around 0.80. A single run, chosen in advance, scores 0.82 or more with probability of only about 0.062. But the team picks the best of 40. Simulating that choice 100,000 times, the best test score averages 0.8269, and in 91.7% of repetitions it is at least 0.82. The bound 0.80 + σ·√(2 ln 40) = 0.80 + 0.01265 × 2.716 = 0.8344 sits just above the simulated average, as a bound should."
                    "\n\n"
                    "So a report that says the best configuration reached 82.7% describes the selection, not the model: on new data the chosen run scores about 0.80, like all the others. Two remedies follow. Choose by validation score and evaluate the chosen run once on an untouched test set, or report the number of configurations tried alongside the score, so that a reader can discount it."
                ),
            },
            "code": {
                "title": "Choosing by test score reports luck",
                "source": _CODE_TRACKING,
                "explanation": (
                    "All 40 runs are equally good, with true accuracy 0.80, yet their test scores range from 0.772 to 0.842. Choosing by test score picks run-06 and reports 0.842, but on new data it scores 0.800: the 4.2 extra points were luck. Choosing by validation score picks run-14, whose test score of 0.795 is an honest estimate of its 0.798 on new data, because the test set played no part in choosing it."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, call register_version with a lineage that lacks metrics and read the error. Then add the run's validation metrics and a run identifier to the lineage and register it.",
                "Repeat the 40-run simulation 1,000 times and record the reported test score of the run chosen by test score. How does its average change with 10, 40 and 200 runs, and how does it compare with the bound p + σ·√(2 ln k)?",
                "Design the columns of a run table for a model you have trained, including the data version and a configuration hash, and write the pandas query that finds the best run by validation score among runs on one data version.",
            ],
            "build_step": 2,
        },
        # ── 4 Model serialisation and versioning ────────────────────────────────────
        {
            "title": "Model serialisation and versioning",
            "definition": "Saving a fitted pipeline with its preprocessing, input schema and library versions under an immutable version number, so loading it later reproduces the same predictions.",
            "application": "Serialise the whole pipeline rather than the bare estimator, and store prediction fingerprints on reference rows to verify each loaded artifact before it serves traffic.",
            "pitfall": "Unpickling a file from an untrusted source executes arbitrary code, and a pickle may not load under other library versions; restrict sources and pin versions.",
            "objectives": [
                "Serialise a whole preprocessing-and-model pipeline with its schema and library versions, and verify a reloaded artifact with a prediction fingerprint.",
                "Explain why unpickling untrusted bytes executes code, and choose between a safer format and a trusted, hash-verified store.",
                "Explain why immutable versions make version-keyed caches and rollbacks safe, as cache_key does in Step 5 of the build.",
            ],
            "sections": [
                {
                    "title": "What an artifact must carry",
                    "body": (
                        "A model artifact is useful later only if it carries everything needed to reproduce its predictions and to check that it does. That means more than the fitted estimator:"
                        "\n\n"
                        "- The whole pipeline: imputation, scaling, encoding and the estimator, fitted together. A classifier saved without its scaler loads without error and is wrong, as the code below shows, where 48.6% of decisions change."
                        "\n"
                        "- The input schema: names, types, ranges and allowed categories of the features, which become the serving contract."
                        "\n"
                        "- The library versions under which it was fitted."
                        "\n"
                        "- Fingerprints: of the training data, and of the model's predictions on a fixed set of reference rows."
                        "\n"
                        "- An immutable version identifier, and the lineage of the run that produced it."
                        "\n\n"
                        "Furina's registered model versions follow this pattern: each carries a signature that is its inference contract and a model card generated from the run's own record, including known limitations. Whatever the platform, the principle is that the artifact should not depend on code that is not saved with it, such as a preprocessing function living only in a notebook."
                    ),
                },
                {
                    "title": "Formats and their risks",
                    "body": (
                        "Python's pickle, and joblib, which builds on it, can save almost any Python object, which is why they are the default for scikit-learn models. The same power is the risk: a pickle is a small program that the loader executes, and it can call any function it names. The last lines of the code below make pickle.loads call print; a malicious file could call anything else. scikit-learn's documentation therefore warns never to load a pickle from an untrusted source. Pickles are also fragile across versions, because they store an object's internal attributes, which a library upgrade may rename."
                        "\n\n"
                        "There are two defences. The first is a safer format. ONNX describes a model as a graph of standard operations that any compatible runtime can execute, with converters for many scikit-learn estimators, though not all. The skops library saves scikit-learn objects in a format that is inspected before loading, and it refuses types that have not been explicitly trusted. The second defence is a trusted store: load pickles only from a registry you control, verify each artifact's hash before loading it, and restrict who can write to the store. The build notebook relies on the second: get_artifact rehashes every artifact before the engine unpickles it."
                    ),
                },
                {
                    "title": "Versions, digests and immutability",
                    "body": (
                        "A version number is a label for people; a digest is an identity for machines. The registry maps a model name and version, such as credit-risk version 2, to the SHA-256 digest of the artifact's bytes, and the mapping must never change. Overwriting an artifact under an existing version, even to fix a small bug, destroys the meaning of every log, metric and decision that refers to that version. A fix is a new version."
                        "\n\n"
                        "Immutability buys three things. Rollback is always possible, because the previous version's bytes still exist, unchanged, at their address. Audit is possible, because a decision logged with a version can be replayed with exactly the model that made it. And caching becomes simple. A prediction is a pure function of the model and the input, so once a version is immutable, the answer cached for a given version and input stays correct for ever and needs no invalidation. That is why the cache key of Step 5 starts with the model version, and why the build's stale-answer test serves 174 wrong answers once the version is left out of the key. The same reasoning requires a canonical key: the inputs taken in the schema's field order, so that two equal requests always produce one key."
                    ),
                },
                {
                    "title": "Verifying an artifact before it serves",
                    "body": (
                        "Loading an artifact proves only that its bytes can be parsed. Before it serves, check that it behaves as it did when it was registered. The standard check is a prediction fingerprint: at registration, compute the model's probabilities on a fixed set of reference rows, round them and hash them; at load time, recompute the hash and refuse the model if it differs. The serving engine in Step 9 of the build does exactly this inside its load method, so a model that does not reproduce its recorded predictions never receives traffic."
                        "\n\n"
                        "Two details make the check reliable. The reference rows must be stored, or regenerated deterministically, with the version, because a fingerprint on different rows proves nothing. And because the hash compares rounded values exactly, a mismatch is a signal to investigate rather than proof of a broken model. The next step is to compare the raw probabilities with a tolerance, as the worked example explains. A real behavioural change, such as a lost scaler or a changed default, moves predictions by far more than the rounding level, and that is the change the check exists to stop."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: when a fingerprint flips",
                "body": (
                    "A registry fingerprints each model by rounding its probabilities on 200 reference rows to 6 decimal places and hashing them. After a routine upgrade of the linear-algebra library, every probability changes by about 10⁻⁹, a billion times smaller than any decision threshold. Does the fingerprint still match?"
                    "\n\n"
                    "A value changes its rounded form only if it lies within 10⁻⁹ of a rounding boundary, and boundaries are 10⁻⁶ apart, so for a value at a random position the chance is"
                    "\n\n"
                    "    10⁻⁹ / 10⁻⁶ = 0.001 per value,    1 − (1 − 0.001)²⁰⁰ = 0.181 for 200 values"
                    "\n\n"
                    "A simulation of 200,000 values gives a per-value rate of 0.00105, in line with the formula. So about one upgrade in five flips the fingerprint of a model whose behaviour has not meaningfully changed; with changes of 10⁻⁸ the per-value chance is 0.010 and the fingerprint flips with probability 0.866."
                    "\n\n"
                    "The lesson is not to abandon fingerprints, which catch real failures instantly, but to treat a mismatch as the start of a check: compare the raw probabilities, and accept the artifact if the largest difference is below a tolerance such as 10⁻⁶, recording the new fingerprint with the version."
                ),
            },
            "code": {
                "title": "Save the pipeline, verify it, and never unpickle strangers",
                "source": _CODE_SERIALISATION,
                "explanation": (
                    "The reloaded pipeline reproduces the fingerprint of its predictions on 200 reference rows. Saving only the classifier loses the scaler: fed raw incomes and debt ratios, it changes 48.6% of decisions, a model that loads without error and is wrong for half the applicants. The last line of output was printed by pickle.loads itself, because the payload told the unpickler to call print; it could as easily have called any other function."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, rerun stale_answers with and without the version in the key and confirm the 174 wrong answers. Then explain in two sentences why immutable versions let the cache keep entries with no invalidation at all.",
                "In the lab notebook's section on serialising, reloading and verifying, change the rounding of prediction_fingerprint from 6 to 12 decimals and reload the model. Does the fingerprint still match, and when might it not?",
                "List what you would store with a scikit-learn pipeline so that someone could load and verify it in two years, and say which failure each item guards against.",
            ],
            "build_step": 5,
        },
        # ── 5 Model registries and promotion ────────────────────────────────────────
        {
            "title": "Model registries and promotion",
            "definition": "A catalogue of model versions with lineage, evaluation evidence and lifecycle stages, in which promotion to production is an explicit, reviewable decision rather than a file copy.",
            "application": "Gate promotion on a champion-challenger comparison on identical data, slice-level checks and a recorded approval; Furina's Model Registry and Deployments pages implement this flow.",
            "pitfall": "Promoting on the aggregate metric alone can ship a model that regresses on an important segment; compare slices as well as the mean.",
            "objectives": [
                "Model a registry as a state machine with an audit trail and the invariant of exactly one production version, as transition_stage does in Step 2 of the build.",
                "Compare a champion and a challenger on identical data with paired differences and confidence intervals, overall and per slice.",
                "Explain, using version 2 of the build as the case, why an offline gate can pass a defective model and what must follow a promotion.",
            ],
            "sections": [
                {
                    "title": "What a registry holds",
                    "body": (
                        "A model registry is a catalogue of model names, each with a numbered list of versions. A version points at an immutable artifact and carries its lineage and evidence: the data and code it came from, its evaluation results, its schema, who approved it and when. On top of that, the registry records which version plays which role: the one serving production traffic, a candidate being tested, versions retired but kept for rollback."
                        "\n\n"
                        "Registries express those roles in two ways. Stages are a fixed set of states that a version moves through. Furina's registry uses candidate, validated, staging, production and archived; versions move forward, archiving is allowed from anywhere, and promotion to production requires an explicit confirmation. Aliases are named pointers, such as champion, that can be moved from one version to another. MLflow's Model Registry used stages such as Staging and Production, but since version 2.9.0 it has deprecated them in favour of aliases and tags, advising teams to choose an alias, such as champion, for each former stage."
                        "\n\n"
                        "Either way, the essential property is the same: what serves traffic is decided by an explicit, recorded change in the registry, never by copying a file into a folder."
                    ),
                },
                {
                    "title": "Promotion as a state transition",
                    "body": (
                        "Treating stages as a state machine makes the rules checkable. Step 2 of the build allows a registered version to move only to staging, a staged version to production or the archive, a production version to the archive, and an archived version back to production, which is the rollback path. Any other move is refused with a message, so a version cannot skip staging."
                        "\n\n"
                        "Two further rules carry most of the value:"
                        "\n\n"
                        "- Exactly one production version. Promoting a version archives the incumbent in the same operation. Doing it as two separate updates leaves a moment with two production versions or none, and a crash between the updates makes that moment permanent."
                        "\n"
                        "- Every move is an event with an actor and a reason. A promotion without a name and a justification is refused, so the audit trail exists because the registry cannot be used without writing it."
                        "\n\n"
                        "Because the build's functions return a new registry rather than modifying the old one, every earlier state still exists. The integration section of the build uses this to replay a release from a saved state, which is also how an auditor reconstructs what the registry looked like on the day of a decision."
                    ),
                },
                {
                    "title": "Champion against challenger, paired",
                    "body": (
                        "A promotion decision compares the challenger with the champion, and the comparison should use identical rows. Then each row gives a paired outcome: both models right, both wrong, or exactly one right. Only the discordant rows, where the models disagree, carry information about which is better. If b rows are right for the champion only and c rows for the challenger only, out of n rows, the difference in accuracy and its standard error are"
                        "\n\n"
                        "    d = (c − b) / n,    se = √(b + c − (c − b)²/n) / n"
                        "\n\n"
                        "and d ± 1.96·se is an approximate 95% interval. Because hard rows tend to be hard for both models, the paired standard error is usually much smaller than the one for two independent accuracies, so real differences can be detected with fewer rows."
                        "\n\n"
                        "Compute the same interval for every slice that matters: regions, products, customer groups, and any segment with legal or reputational weight. Require a minimum slice size before judging a slice, report the slices too small to judge, and choose the tolerance for a drop in advance. A gate that compares only the overall difference can pass a challenger that is clearly worse for one group, as the code below shows."
                    ),
                },
                {
                    "title": "What an offline gate cannot see",
                    "body": (
                        "A gate can only judge the data it is given. In the build, version 2 was trained and validated on a new offline table in which the west region's card balances had been left in the local currency, five times too large. The offline comparison, run on identical rows, scored version 2 above version 1 on every slice: overall 0.6903 against 0.6613, and in the west 0.6495 against 0.6218. The gate passed it correctly, given its evidence."
                        "\n\n"
                        "The evidence was wrong in a way no offline comparison could detect, because training and validation data shared the defect and version 1, which does not use the balance, was unaffected by it. Live requests carried correctly converted balances, and version 2 underestimated western risk: its mean predicted probability for western applicants was 0.294 against version 1's 0.560."
                        "\n\n"
                        "Defects shared between training and validation, new segments absent from the offline data, and differences between offline and online feature code are all invisible to a registry gate. That is why promotion to production happens in steps: the registry records the offline evidence with the version, and a shadow run and a canary then test the version on live traffic before everyone depends on it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a paired comparison on one slice",
                "body": (
                    "Champion and challenger are scored on the same 2,000 validation rows from the west region. The champion is right on 1,520 rows, an accuracy of 0.760. On 150 rows the champion is right and the challenger wrong; on 74 the challenger is right and the champion wrong. The challenger is therefore right on 1,520 − 150 + 74 = 1,444 rows, an accuracy of 0.722."
                    "\n\n"
                    "The paired difference and its standard error are"
                    "\n\n"
                    "    d = (74 − 150) / 2000 = −0.0380"
                    "\n"
                    "    se = √(150 + 74 − (−76)²/2000) / 2000 = 0.00743"
                    "\n\n"
                    "so the 95% interval is −0.0380 ± 1.96 × 0.00743, from −0.0526 to −0.0234. It excludes zero by a wide margin: the challenger is worse on western applicants by between 2.3 and 5.3 points."
                    "\n\n"
                    "Had the two accuracies been treated as independent samples, the standard error would have been 0.01384, almost twice as large, and an interval of −0.0380 ± 0.0271 would still exclude zero but only just. With a smaller regression or fewer rows, the unpaired comparison would have missed what the paired one detects. Pairing costs nothing when both models are scored on the same rows, which a registry gate should insist on anyway."
                ),
            },
            "code": {
                "title": "A challenger that is better overall and worse in one region",
                "source": _CODE_REGISTRY,
                "explanation": (
                    "On the same 10,000 validation rows the challenger is better overall, by +0.009 with a 95% interval of [+0.004, +0.013], and better in the north and south by about two points. In the west, 2,021 rows, it is worse by 0.039, with an interval of [−0.049, −0.029] that excludes zero. Promoting on the aggregate alone would ship a model that makes about four more mistakes per hundred western applicants."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, promote a second version while version 1 is in production and print the events. Check that the archive of version 1 and the promotion are both recorded, with actor and reason, and that production_version returns the new version.",
                "In the lab notebook's promotion gate, replace the fixed max_drop with a rule that fails a slice only when the paired 95% interval of the difference lies entirely below −0.01. Which slices fail now, and is that the decision you want?",
                "Write the registry entry, including evidence and approval, that you would want to read before rolling back to a version a year after it was archived.",
            ],
            "build_step": 2,
        },
        # ── 6 Containerised model serving ───────────────────────────────────────────
        {
            "title": "Containerised model serving",
            "definition": "Packaging a model with its runtime and dependencies into an image, so the serving environment is the one in which the model was validated, from a laptop to a cluster.",
            "application": "Use slim pinned base images, a non-root user, health and readiness endpoints, load the model once at start-up, and tag each image with the model version it serves.",
            "pitfall": "Building images from unpinned dependencies makes two builds of the same commit differ, so a routine redeploy can silently change predictions.",
            "objectives": [
                "Specify a serving image: pinned dependencies, a model artifact identified by digest, a non-root user, and health and readiness checks.",
                "Size a deployment by computing per-container capacity from the batching trade-off of Step 6 and the number of containers for a peak load at a target utilisation.",
                "Explain why readiness must wait until the model has loaded and been verified, and how a rolling update reduces capacity.",
            ],
            "sections": [
                {
                    "title": "What goes into a serving image",
                    "body": (
                        "A serving image is a frozen copy of everything the model needs at run time: an operating system layer, a Python runtime, the exact package versions from a lock file, the serving code, and either the model artifact itself or the instructions to fetch it."
                        "\n\n"
                        "Two designs are common. Baking the artifact into the image makes the image fully self-contained: a given image digest always serves the same model, and rolling back the image rolls back the model. Fetching the artifact at start-up, by its digest, from a registry or artifact store keeps one image for many model versions and makes images smaller, at the cost of a start-up dependency on the store. Either way, the model is named by an immutable identifier, never by a mutable name such as latest."
                        "\n\n"
                        "Images are identified the same way: a registry stores each image under the SHA-256 digest of its manifest, and a tag such as v2 is only a movable pointer to one. Deploy by digest, run as a non-root user, keep the base image slim to shorten pulls and reduce the attack surface, and label each image with the model version and code commit it serves, so that the running container can be traced back to both."
                    ),
                },
                {
                    "title": "Start-up, health and readiness",
                    "body": (
                        "A serving container goes through a short sequence before it may receive traffic:"
                        "\n\n"
                        "1. Read its configuration: model name, version and artifact digest."
                        "\n"
                        "2. Fetch the artifact if needed and check its hash."
                        "\n"
                        "3. Load the model once, into memory, not per request."
                        "\n"
                        "4. Verify it, for example by recomputing the prediction fingerprint on stored reference rows."
                        "\n"
                        "5. Warm it up with a few requests, so the first real ones do not pay one-off costs."
                        "\n"
                        "6. Only then report ready."
                        "\n\n"
                        "Orchestrators such as Kubernetes separate these questions into different probes. A liveness probe asks whether the process is healthy; failing it gets the container restarted. A readiness probe asks whether it should receive traffic now; failing it removes the container from the load balancer without restarting it. Kubernetes also offers a startup probe, which holds the other checks back while a slow start, such as loading a large model, is still under way. A container that reports ready before step 4 can serve with a model that failed to load or does not reproduce its predictions. The ServingEngine of Step 9 in the build follows the same order: its load method fetches, verifies and only then registers a version as servable."
                        "\n\n"
                        "Shutdown matters too: on a termination signal, stop accepting new requests, finish the ones in flight, then exit, so that a rolling update loses no requests."
                    ),
                },
                {
                    "title": "How many containers",
                    "body": (
                        "Capacity planning starts from one container's throughput. With the batching model of Step 6, a container whose model call costs a setup time a plus c per row completes at most b/(a + c·b) requests per unit time with full batches of b. The build's assumed costs, 5 ms and 0.5 ms per row, give 181.8 requests per second without batching and 1,230.8 with batches of 16."
                        "\n\n"
                        "Running a container near that limit is a mistake, because waiting time explodes as utilisation ρ approaches 1. In the simplest queueing model, a single server with random arrivals and service times, the mean time spent waiting in the queue is"
                        "\n\n"
                        "    W_q = ρ / (1 − ρ) × mean service time"
                        "\n\n"
                        "which is 2.33 service times at 70% utilisation and 9 at 90%. Real servers are not exactly this model, but the shape holds, and it is why deployments target utilisation well below 1."
                        "\n\n"
                        "The number of containers is then the peak request rate divided by the target utilisation times one container's capacity, rounded up, plus headroom for losing a container or updating one. The code below computes it for a 2,000-request peak, and the worked example checks what happens during a rolling update."
                    ),
                },
                {
                    "title": "Rolling out a new image",
                    "body": (
                        "Replacing the image behind a service can be done in several ways. A rolling update replaces containers a few at a time, so old and new versions serve side by side for a while and capacity dips by the containers being replaced. A blue-green deployment starts a complete second set of containers, switches traffic at once, and keeps the old set running so that switching back is instant. A canary sends a small, controlled share of traffic to the new version first and judges it before widening."
                        "\n\n"
                        "Whatever the method, three habits make rollouts safe. Keep the previous image and its model warm until the new one has proven itself, so rollback is a routing change rather than a rebuild. Treat the deployment configuration, meaning image digest, resources and replica count, as versioned code reviewed like any other change. And set resource requests and limits from measured memory and CPU use under load, because a container killed for exceeding its memory limit during a traffic peak is a capacity failure that looks like a model failure."
                        "\n\n"
                        "Containers make the serving environment reproducible; they do not make a model correct. Validation, monitoring and the release controller still decide whether a new version should serve."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: capacity during a rolling update",
                "body": (
                    "A credit-scoring service must handle a peak of 2,000 requests per second. Each container batches up to 8 requests per model call, which with 5 ms of setup and 0.5 ms per row takes 9 ms per full batch, so one container completes at most"
                    "\n\n"
                    "    8 / 0.009 s = 888.9 requests per second"
                    "\n\n"
                    "At a target utilisation of 70%, the number of containers is 2000 / (0.7 × 888.9) = 3.21, rounded up to 4. With all 4 serving, utilisation at the peak is 2000 / (4 × 888.9) = 0.562."
                    "\n\n"
                    "Now a rolling update replaces one container at a time. While one is out, 3 containers carry the peak at utilisation 0.750: busier, with longer queues, but stable. If the update is configured to replace two containers at once, the remaining 2 face a utilisation of 1.125, above 1, and the queue grows for as long as the peak lasts: latency climbs until requests time out, exactly while the new version is being introduced, which makes the update look like a bad model."
                    "\n\n"
                    "The capacity plan must therefore cover the worst moment of the rollout, not the steady state: either replace one container at a time, add a container before the update begins, or schedule updates away from the daily peak."
                ),
            },
            "code": {
                "title": "Containers needed for a peak, and why not to run them hot",
                "source": _CODE_CONTAINERS,
                "explanation": (
                    "Under the assumed costs of 5 ms per call and 0.5 ms per row, one container completes 181.8 requests per second without batching and 1,230.8 with batches of 16, so a 2,000-request peak at 70% utilisation needs 16 containers or 3. The queueing lines show why 70% is a common target: the mean wait is 2.33 service times at 70% utilisation but 9 at 90%. Taking one of three containers out for an update raises utilisation from 0.54 to 0.81."
                ),
            },
            "practice": [
                "In Step 6 of the build notebook, rerun the batch-size sweep at 800 requests per second and find the smallest maximum batch size that keeps p99 under 50 ms. Convert the result into a number of containers for a 2,000-request peak at 70% utilisation.",
                "Write the start-up sequence of a serving container as a numbered list, from reading the model digest to reporting ready, and mark which failure each step guards against.",
                "Explain why a container that reports ready before its model has loaded can lose requests during a rolling update, and how the load method of ServingEngine in Step 9 of the build avoids serving an unverified model.",
            ],
            "build_step": 6,
        },
        # ── 7 Inference APIs and latency ────────────────────────────────────────────
        {
            "title": "Inference APIs and latency",
            "definition": "A service that validates each request against a schema, runs the model and responds within a latency budget, with performance described by percentiles rather than averages.",
            "application": "FastAPI-style services with typed request models reject bad inputs early; batch requests on accelerators, cache repeated inputs and load-test p50, p95 and p99 latency at realistic traffic.",
            "pitfall": "Reporting mean latency: the slow tail decides timeouts and user experience, and an average hides it.",
            "objectives": [
                "Break a request's latency into network, validation, queueing, batching, model and serialisation time, and keep the sum within a budget.",
                "Implement a micro-batching rule on a simulated clock and explain how the maximum batch size and maximum wait trade latency for throughput, as in Step 4 of the build.",
                "Compute how fan-out amplifies tail latency, and report latency as percentiles from a load test with realistic arrivals.",
            ],
            "sections": [
                {
                    "title": "Anatomy of an inference request",
                    "body": (
                        "An inference request passes through a fixed sequence of steps, and each one can fail or take time:"
                        "\n\n"
                        "1. Receive and parse the request body."
                        "\n"
                        "2. Validate it against the input schema, rejecting it with every error listed."
                        "\n"
                        "3. Look up or compute features that the caller did not send, such as account history."
                        "\n"
                        "4. Check the prediction cache."
                        "\n"
                        "5. Queue the request for the model, wait for a batch, run the model."
                        "\n"
                        "6. Post-process: apply a threshold, attach the model version, log the prediction."
                        "\n"
                        "7. Serialise and send the response."
                        "\n\n"
                        "Typed request models make step 2 declarative. In FastAPI, for example, a request body is declared as a Pydantic model, and a body that does not match is rejected with a 422 status and a list of errors before any of your code runs. The build's validate_request in Step 3 implements the same idea by hand and adds the checks that matter for models: no booleans posing as counts, no NaN, ranges and allowed categories."
                        "\n\n"
                        "Every response should name the model version that produced it. Without the version, a complaint about a prediction cannot be traced, and a canary's effect cannot be separated from the control's."
                    ),
                },
                {
                    "title": "Where the time goes: queues and batches",
                    "body": (
                        "Most of a request's latency under load is waiting, not computing. If a model call on b rows costs a + c·b, batching amortises the setup cost a over many requests, raising a worker's capacity to b/(a + c·b), but each request may wait for others to arrive. A micro-batcher bounds that wait with two settings: a maximum batch size and a maximum wait."
                        "\n\n"
                        "Step 6 of the build measures the trade-off exactly on a simulated clock, with a = 5 ms and c = 0.5 ms per row. At a light load of 50 requests per second, batches rarely fill, so most requests wait out the 5 ms maximum and the median rises from 5.5 ms without batching to 10.5 ms with it, although the 99th percentile falls from 14.9 ms to between 11.1 and 11.5 ms, because short bursts no longer queue one by one. At 400 requests per second the picture reverses: without batching a worker completes only 182 requests per second, the queue grows without limit and the median reaches 6.2 seconds, while batches of up to 8 keep the 99th percentile at 14.7 ms."
                        "\n\n"
                        "Accelerators make batching more valuable still, because their setup cost per call is large and their cost per extra row small."
                    ),
                },
                {
                    "title": "Caching and coalescing",
                    "body": (
                        "Requests repeat: the same customer is scored on submission, on a page reload and by a downstream check. A prediction cache answers repeats without the model, and on the build's simulated traffic a cache of 1,000 entries answers 60.0% of valid requests, almost the ceiling of 60.1% set by the share of repeated inputs."
                        "\n\n"
                        "Three rules keep a cache correct. The key must include the model version, or a canary and a rollback will both serve the other version's answers. The key must be canonical, with fields in a fixed order and consistent types, so equal requests share one entry. And when features are looked up rather than sent, the key must use the feature values actually used, not just a customer identifier, or the cache keeps serving answers computed from stale features."
                        "\n\n"
                        "A related trick is request coalescing. When a repeat arrives while the first request with the same key is still being computed, it should wait for that result rather than start a second computation. The engine of Step 9 models this: a cache hit whose source is still in a batch finishes when that batch finishes, not instantly."
                    ),
                },
                {
                    "title": "Measuring latency honestly",
                    "body": (
                        "Latency is a distribution, and the tail is what users and timeouts experience, so report percentiles, at least p50, p95 and p99, with the request rate and the run length. A good load test sends requests on a schedule that does not depend on the server, for example Poisson arrivals at a fixed rate. A test with a fixed number of clients, each waiting for its response before sending the next request, quietly slows down when the server slows down: the requests that would have queued behind a slow one are never sent, and the reported tail looks better than real users would see."
                        "\n\n"
                        "Three further habits help. Measure at several rates, including above the expected peak, to find where the tail turns upwards. Report cache hits separately from model calls, because a high hit rate can make the median look excellent while every miss is slow; in the build's release, the median was the cache's 0.20 ms and the p99 about 12 ms. And when the offered load exceeds capacity, say so: in Step 6 the p99 at 400 requests per second without batching was 3,007, 6,098 and 12,064 ms for runs of 1,000, 2,000 and 4,000 requests, a number that measures the test, not the system."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a latency budget and fan-out",
                "body": (
                    "A product page must render within 150 ms at the 99th percentile, and it calls a risk model. The team writes the budget for one model call, component by component:"
                    "\n\n"
                    "- network, both directions: 30 ms"
                    "\n"
                    "- parsing and validation: 2 ms"
                    "\n"
                    "- feature lookup: 25 ms"
                    "\n"
                    "- maximum batching wait: 5 ms"
                    "\n"
                    "- model call on a full batch: 13 ms"
                    "\n"
                    "- serialisation: 3 ms"
                    "\n\n"
                    "The sum is 78 ms, leaving 72 ms of headroom. But the page does not call the model once: it scores 20 items in parallel and must wait for all of them. If each call independently exceeds its own p99 with probability 0.01, the chance that at least one of 20 does is"
                    "\n\n"
                    "    1 − 0.99²⁰ = 0.182"
                    "\n\n"
                    "so almost one page in five waits for a call in its slowest percent. For one call it is 0.010, and for five calls 0.049. To make all 20 calls fast for 99% of pages, each call must be fast at its 99.95th percentile, since 0.9995²⁰ ≈ 0.99. That is why services called with fan-out set objectives far out in the tail, and why reducing the number of calls in series or in parallel can matter more than speeding up the model."
                ),
            },
            "code": {
                "title": "The tail decides: mean, percentiles and fan-out",
                "source": _CODE_LATENCY,
                "explanation": (
                    "Two per cent of slow requests leave the median at 20.1 ms but pull the mean up to 24.9 ms and the 99th percentile to 154.4 ms; neither the mean nor the median describes what a slow user sees. When a page waits for 10 calls, its median rises to 32.8 ms, and for 50 calls to 100.3 ms. Of the simulated 50-call pages, 40.4% wait on at least one call slower than the single-call p99, close to the formula's 0.395."
                ),
            },
            "practice": [
                "In Step 4 of the build notebook, schedule 2,000 arrivals at 300 requests per second with maximum batch sizes of 4 and 16 and maximum waits of 1 and 10 ms, and report p50 and p99 for each of the four settings with latency_report.",
                "Write the latency budget of an inference API you know, component by component, and decide which component you would measure first and how.",
                "Explain why a load test with 50 clients that each wait for a response before sending the next request can report a lower p99 than a test with Poisson arrivals at the same average rate.",
            ],
            "build_step": 4,
        },
        # ── 8 Testing ML systems ────────────────────────────────────────────────────
        {
            "title": "Testing ML systems",
            "definition": "Automated checks on data (schema, ranges, freshness), features (training-serving skew), models (minimum quality, invariance and directional tests) and infrastructure (load, rollback).",
            "application": "Validate data before training, run behavioural tests before promotion, and compare features computed online with those computed offline for the same entities.",
            "pitfall": "Relying on unit tests of code paths alone: most ML failures come from data that passes type checks while being wrong.",
            "objectives": [
                "Write data tests for schema, types, finiteness, ranges and categories, and explain why validate_request in Step 3 of the build reports every error.",
                "Detect training-serving skew by comparing features computed offline and online for the same entities.",
                "Write behavioural tests, namely minimum functionality, invariance and directional expectations, that catch model failures which accuracy misses.",
            ],
            "sections": [
                {
                    "title": "Tests for data",
                    "body": (
                        "Data tests check properties that must hold whatever the model, and they run in two places: on each training dataset before any model is fitted, and on each request before it reaches the model. The useful checks are concrete:"
                        "\n\n"
                        "- Schema: every expected field is present, no unexpected field appears, and each has the declared type. In Python a boolean is an integer, so a count check must exclude booleans explicitly."
                        "\n"
                        "- Finiteness: NaN and infinity are floats, and NaN fails every comparison, so a range check alone lets it through."
                        "\n"
                        "- Ranges and categories: a ratio lies between 0 and 1, a region is one of the known regions."
                        "\n"
                        "- Volume and freshness: the batch has roughly the expected number of rows, and its newest records are recent."
                        "\n"
                        "- Distributions: shares and quantiles are close to a reference, which is the monitoring of the drift lesson applied before training."
                        "\n\n"
                        "Step 3 of the build applies the first three to every request. On 4,885 simulated requests it rejects exactly the 45 that the generator had damaged, and each rejection names the field and the problem. Reporting every error at once matters for testing as well as for users: a misspelt field appears as one field missing and one unknown, a pair that points straight at the cause."
                    ),
                },
                {
                    "title": "Training-serving skew",
                    "body": (
                        "Training-serving skew is any difference between the features a model saw in training and the features it receives in production for the same entity. It arises when features are computed by two code paths, a batch job for the training table and a service for live requests, or when a training table is backfilled after the fact, with information that was not available at decision time, different units, or a different handling of missing values."
                        "\n\n"
                        "The test for skew is direct: for a sample of entities, take the feature values logged at serving time and the values in the training table for the same entities and moments, join them, and compare feature by feature. Report the share of rows that differ beyond a tolerance, and the ratio or difference by segment."
                        "\n\n"
                        "Version 2 in Step 7 of the build is a case study. Its offline table held western balances in the local currency, five times the converted value, while live requests carried converted balances. A skew test joining the two for the same applicants would have shown a ratio of 5 in the west and 1 elsewhere, before any model was trained. Without it, the defect was found only by the canary, after real western applicants had received worse decisions."
                    ),
                },
                {
                    "title": "Tests for model behaviour",
                    "body": (
                        "Aggregate accuracy says how often a model is right, not whether it behaves sensibly. Behavioural tests state expectations about how predictions should respond to inputs, and check them on many rows:"
                        "\n\n"
                        "- Minimum functionality: obvious cases get obvious answers, for example an applicant with no debt, high income and no late payments is scored low risk."
                        "\n"
                        "- Invariance: changes that should not matter do not change the prediction, such as reordering fields, or altering an attribute that must not influence the decision."
                        "\n"
                        "- Directional expectations: changes that should move the prediction one way never move it the other. One more late payment should never lower the predicted risk."
                        "\n"
                        "- Slice floors: accuracy or error rate in each important segment stays within a set distance of the overall value."
                        "\n\n"
                        "In the code below, a decision tree and a logistic regression differ by less than three points of accuracy, yet the tree violates the late-payment expectation for 13.8% of applicants, because its piecewise predictions can step down as well as up. If a direction is a requirement, test it, or use a model that can enforce it; some gradient-boosting libraries, including scikit-learn's histogram-based one, accept monotonic constraints on chosen features."
                    ),
                },
                {
                    "title": "Tests for the system around the model",
                    "body": (
                        "The last group of tests treats the model as one component of a running system. Breck and colleagues' ML Test Score organises production-readiness tests into four areas: features and data, model development, infrastructure, and monitoring. Several infrastructure and monitoring tests are cheap to automate:"
                        "\n\n"
                        "- A serialisation round trip: save the pipeline, load it in a fresh process, and compare predictions on reference rows."
                        "\n"
                        "- Schema compatibility: the new version accepts every request the current version accepts, or the change is announced to callers."
                        "\n"
                        "- A load test against the latency budget, at the expected peak and above it."
                        "\n"
                        "- A rollback drill: deploy, roll back, and confirm that traffic returns to the previous version within the expected time."
                        "\n"
                        "- Replays of the decision rules themselves. The build replays its canary rule 100 times on fresh traffic: it rolled back the defective version every time and never rolled back an identical copy of the current one."
                        "\n\n"
                        "Tests of this kind fail rarely, which is easy to mistake for uselessness. Their value is in the release they block, and they are cheapest to write before the first incident rather than after it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a unit change in a training batch",
                "body": (
                    "A training batch of 50,000 applicants arrives from a new upstream system. Unannounced, it sends the debt ratio as a percentage for 1.2% of rows: 35.0 instead of 0.35. Every value is still a valid float, so a type check passes."
                    "\n\n"
                    "In a simulated batch whose clean ratios have mean 0.351 and median 0.351, converting 600 rows to percentages moves the mean to 0.776, more than double, while the median moves only to 0.352. A monitoring rule on the median would therefore pass the batch, and a rule on the mean would flag it without saying why. A range check, 0 ≤ debt_ratio ≤ 1, rejects 598 of the 600 converted rows and names them; the other 2 had ratios of 0.01 or less, which still look valid as percentages, a reminder that a range check catches most unit errors, not all of them."
                    "\n\n"
                    "If the batch were trained on unchecked, the model would see a small group of applicants with debt ratios around 35 and would bend its fitted relationship to accommodate them, most visibly in the scaler, whose mean and standard deviation for the feature would be dominated by those rows. Every other applicant's scaled debt ratio would then be squeezed into a narrow range, and the model's use of the feature would weaken for everyone. The three checks cost one line each; the cheapest one, the range check, is also the most informative."
                ),
            },
            "code": {
                "title": "A directional test and a range test",
                "source": _CODE_TESTING,
                "explanation": (
                    "The two models are within three points of each other on accuracy, 0.666 and 0.638, but the directional test separates them: for 13.8% of applicants the decision tree predicts lower risk after one more late payment, while the logistic regression never does. The data test catches what a type check cannot: the 50 debt ratios sent as percentages are valid floats, yet they pull the batch mean to 2.169, and the range check flags exactly those 50 rows."
                ),
            },
            "practice": [
                "Add a rule to the schema of Step 3 in the build notebook that rejects a debt ratio above 0.95 as implausible, and count how many simulated requests it rejects. Decide whether such a rule belongs in validation or in monitoring.",
                "Write an offline-online skew test for the balance feature of version 2 in Step 7 of the build: join the offline table with live values for the same applicants and report the ratio of the two by region.",
                "Add an invariance test to the testing code: add a random feature the model never uses, shuffle it, and confirm that no decision changes; then do the same for a feature the model does use and report the share of decisions that change.",
            ],
            "build_step": 3,
        },
        # ── 9 CI/CD for machine learning ────────────────────────────────────────────
        {
            "title": "CI/CD for machine learning",
            "definition": "Pipelines that, on every change to code, data or configuration, rebuild, test, retrain where needed, evaluate against a gate and deploy, with each step versioned and logged.",
            "application": "Separate continuous integration (tests and a small training smoke test) from continuous training and gated delivery, and keep every artifact traceable to the run that built it.",
            "pitfall": "Automating deployment without an automated evaluation gate ships whatever the pipeline produced, including a model trained on broken data.",
            "objectives": [
                "Separate continuous integration, continuous training and continuous delivery, and assign each check to the loop that should run it.",
                "Build an evaluation gate that compares a candidate with production on identical data, overall and per slice, with a tolerance larger than the noise.",
                "Trace a served prediction back through the registry and the pipeline to the commit, data version and run that produced it, as the audit trail of Step 9 of the build does.",
            ],
            "sections": [
                {
                    "title": "Three loops instead of one",
                    "body": (
                        "Ordinary software has one pipeline: a code change is built, tested and deployed. A machine learning system changes for three reasons, and each needs its own loop:"
                        "\n\n"
                        "- Continuous integration runs on every change to code or configuration: fast tests that the training and serving code still work."
                        "\n"
                        "- Continuous training runs when new data arrives, on a schedule or when monitoring triggers it: the pipeline retrains, evaluates and registers a candidate."
                        "\n"
                        "- Continuous delivery moves a registered candidate through gates to production: evaluation against the current version, then shadow and canary on live traffic."
                        "\n\n"
                        "Google Cloud's description of MLOps maturity uses the same split. At level 0, every step is manual and models are handed over as files. At level 1, the training pipeline itself is automated, so models are retrained continuously by the same code that produced the last one. At level 2, the pipeline's own code is built, tested and deployed through CI/CD, so changes to feature logic or training code reach production as safely as changes to an application."
                        "\n\n"
                        "The practical consequence is that the pipeline, not the model, is the product the team maintains. A model is one output of the pipeline; the next run will produce another, and every check must hold for that one too."
                    ),
                },
                {
                    "title": "What runs on every change",
                    "body": (
                        "Continuous integration must be fast, minutes rather than hours, or people stop waiting for it. For an ML system that means testing the machinery on small inputs rather than retraining the real model:"
                        "\n\n"
                        "- Unit tests of feature code, with hand-computed expected values for edge cases: missing values, zero counts, unseen categories."
                        "\n"
                        "- Data validation of a small sample of the current training data against the schema, so a schema change in code is caught before it meets real data."
                        "\n"
                        "- A smoke training run on a sample of a few thousand rows, checking that it finishes and beats a trivial baseline by a set margin. It catches broken pipelines, not small regressions."
                        "\n"
                        "- A serialisation round trip: save the smoke model, load it in a fresh process, and compare predictions on reference rows."
                        "\n"
                        "- Schema compatibility: requests accepted by the serving schema of the current production version are still accepted."
                        "\n"
                        "- A short latency check of the serving code on a fixed sample."
                        "\n\n"
                        "Everything slower, such as full training, evaluation on the full holdout, slice analysis and load tests, belongs to continuous training and delivery, where it runs when there is a candidate to judge."
                    ),
                },
                {
                    "title": "The evaluation gate",
                    "body": (
                        "The gate between training and delivery answers one question: is the candidate at least as good as the current production version, on the same data, everywhere it matters? Its design follows from the lessons on registries and testing:"
                        "\n\n"
                        "- Score both versions on one fixed holdout, which neither was trained on, and compare them row by row, so the comparison is paired."
                        "\n"
                        "- Compare overall and in every important slice, with a tolerance chosen in advance."
                        "\n"
                        "- Make the tolerance larger than the noise. With 20,000 holdout rows, a paired comparison of two models that disagree on 6% of rows has a standard error of about 0.0017; a tolerance of 0.001 would block equally good models by chance."
                        "\n"
                        "- Check what accuracy misses: calibration, latency, model size, behavioural tests."
                        "\n"
                        "- Record the gate's inputs, thresholds and result with the candidate's registry entry."
                        "\n\n"
                        "A gate catches broken candidates reliably. In the code below, a model trained on labels shifted by one row scores 0.420 and one trained with a feature filled with zeros scores 0.675, against production's 0.735, and both are blocked. What a gate cannot catch is a defect shared by its own holdout, which is why delivery continues with shadow and canary stages after the gate."
                    ),
                },
                {
                    "title": "Traceability from prediction to commit",
                    "body": (
                        "Every step of the pipeline should leave an identifier that the next step records, so that any prediction can be traced back without guesswork. A served response carries the model version; the registry maps the version to an artifact digest and a lineage; the lineage names the training run, the data version and the commit; the commit identifies the pipeline code; the data version identifies the exact rows. Sato, Wider and Windheuser describe this as the core of continuous delivery for machine learning: code, data and models are versioned together, and an automated pipeline connects them, so that a release is reproducible and auditable."
                        "\n\n"
                        "The build's release in Step 9 ends with such a trail. Its four events record that version 1 was staged by the ML engineer after the offline gate, promoted by the model owner after review, that version 2 was staged with the reason that it beat version 1 offline on every slice, and that the release controller archived version 2 because the canary's error rate was worse in the west. Every line names an actor and a reason, so the question of who decided and why has an answer that does not depend on anyone's memory."
                        "\n\n"
                        "Traceability also makes incidents cheaper: when a bad prediction is reported, the trail says which version, data and code to examine first."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a tolerance that exceeds the noise",
                "body": (
                    "A team gates candidates on a holdout of 20,000 rows, where both the candidate and production are about 80% accurate. How large must a drop be before the gate can reliably see it?"
                    "\n\n"
                    "If the two accuracies are treated as independent, the standard error of their difference is"
                    "\n\n"
                    "    se = √(2 × 0.80 × 0.20 / 20000) = 0.00400"
                    "\n\n"
                    "and the smallest difference detectable with a two-sided test at 5% and 80% power is (1.960 + 0.842) × se = 2.802 × 0.00400 = 0.0112. A gate that blocks any drop larger than 0.005 would block many equally good candidates by noise alone."
                    "\n\n"
                    "Pairing changes the picture. Both models score the same rows, and only rows where they disagree carry information. If they disagree on 6% of rows, the paired differences have a standard error of about √(0.06 / 20000) = 0.00173, and the minimum detectable difference falls to 2.802 × 0.00173 = 0.0048."
                    "\n\n"
                    "So the same holdout supports a tolerance of about half a point when compared pairwise, but only about one point otherwise. Choosing the tolerance is therefore a statistical decision tied to the holdout's size and to how differently the two versions behave, and the gate's configuration should record both."
                ),
            },
            "code": {
                "title": "A gate that blocks broken candidates",
                "source": _CODE_CICD,
                "explanation": (
                    "A healthy retrain on next month's data scores 0.731 on the gate's holdout against production's 0.735, within the 0.02 tolerance overall and in every region, so it is promoted. Labels shifted by one row, a classic join bug, produce a model that trains without any error and scores 0.420, worse than guessing; a feature silently filled with zeros scores 0.675. Both are blocked, overall and in every region, before anything reaches users."
                ),
            },
            "practice": [
                "In the gate of the code above, replace the fixed drop with a paired 95% interval for each slice, failing a slice when the whole interval lies below −0.02. Check that the healthy retrain still passes and both broken candidates still fail.",
                "For the release in Step 9 of the build notebook, list every identifier needed to trace one answered request back to its training data, and say where in the notebook each one is stored.",
                "Sketch the pipeline of a model you know with its continuous integration, training and delivery stages, the checks in each, and the person who must approve a production promotion.",
            ],
            "build_step": 9,
        },
        # ── 10 Monitoring data and model drift ───────────────────────────────────────
        {
            "title": "Monitoring data and model drift",
            "definition": "Tracking shifts in input distributions, in the label distribution and in the input-output relationship, using measures such as the population stability index, two-sample tests and delayed accuracy.",
            "application": "Monitor per-feature drift with thresholds calibrated on historical variation, watch the prediction distribution immediately, and confirm with ground-truth metrics when labels arrive.",
            "pitfall": "Alerting on every statistically significant shift: at high traffic tiny harmless changes are significant, so use effect sizes and business impact to set thresholds.",
            "objectives": [
                "Distinguish covariate shift, prior shift and concept drift, and say which of them can be detected without labels.",
                "Compute the population stability index against frozen reference bins, and calibrate its alert level on windows without drift, as Step 8 of the build does.",
                "Turn drift and outcome evidence into an action, namely ok, investigate, retrain or rollback, with a rule such as monitor_decision.",
            ],
            "sections": [
                {
                    "title": "Three kinds of shift",
                    "body": (
                        "The joint distribution of inputs x and outcome y factorises in two ways, and each factor can change on its own:"
                        "\n\n"
                        "    P(x, y) = P(y | x) · P(x) = P(x | y) · P(y)"
                        "\n\n"
                        "- Covariate shift: P(x) changes while P(y | x) stays fixed. Applicants become poorer, but a given applicant's risk is unchanged."
                        "\n"
                        "- Prior or label shift: P(y) changes while P(x | y) stays fixed, for example when defaults rise in a recession."
                        "\n"
                        "- Concept drift: P(y | x) changes. The same applicant is now riskier, or a feature's meaning changes upstream."
                        "\n\n"
                        "Covariate shift and label shift both change the inputs, since P(x) = Σ_y P(x | y)·P(y) moves when P(y) does, and both usually move the predictions, so both can be noticed without labels, though the inputs rarely say which of the two it is. Pure concept drift, a change in P(y | x) while P(x) stays the same, moves neither the inputs nor the predictions, because the predictions depend only on x. Only outcomes reveal it, and outcomes arrive late: weeks for a fraud chargeback, months for a loan default."
                        "\n\n"
                        "The kinds also differ in their effect. A correctly specified model survives covariate shift: in the code below, inputs shift strongly and accuracy actually rises. Concept drift can escape every input monitor and still destroy accuracy: reversing one feature's effect leaves the inputs and the mean prediction unchanged while accuracy falls. Monitoring therefore needs both kinds of signal, and an alert on inputs is a reason to look, not proof of harm."
                    ),
                },
                {
                    "title": "The population stability index",
                    "body": (
                        "For a feature split into K bins, with reference proportions r_b and current proportions c_b,"
                        "\n\n"
                        "    PSI = Σ_b (c_b − r_b) · ln(c_b / r_b) = KL(c ‖ r) + KL(r ‖ c)"
                        "\n\n"
                        "the Kullback-Leibler divergence taken in both directions. It is zero only when the proportions agree, and swapping the reference and current samples gives the same value. A common reading, also used by Furina's drift check, is below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 significant."
                        "\n\n"
                        "Three implementation choices decide whether the number means anything:"
                        "\n\n"
                        "- Bins: deciles of the reference sample suit numeric features; tied values, as in counts, merge some deciles, and categorical features need one bin per category plus one for categories never seen."
                        "\n"
                        "- Freezing: the bins and reference proportions belong to the model version, computed once from its training data and stored with it. Recomputing them from a moving sample changes the PSI of identical traffic."
                        "\n"
                        "- Floors: empty bins give ln 0, so proportions are floored at a small ε, and the floor bounds the penalty for a bin that empties."
                        "\n\n"
                        "Step 8 of the build implements exactly these choices with reference_profile and psi_against, using version 1's training data, whose fingerprint the registry lineage confirms."
                    ),
                },
                {
                    "title": "Thresholds that mean something",
                    "body": (
                        "A drift statistic always fluctuates, even when nothing has changed, and the size of the fluctuation depends on the window. For small differences PSI behaves like a chi-square statistic, and with n current and N reference rows its average under no drift is about"
                        "\n\n"
                        "    E[PSI] ≈ (K − 1)(1/n + 1/N)"
                        "\n\n"
                        "In Step 8 of the build, income PSI on windows of 200 applicants without any drift averaged 0.0476, close to the formula's 0.0461, and its 99th percentile, 0.1039, was above the usual alert level. Windows of 5,000 applicants gave 0.0023 on average and 0.0054 at the 99th percentile. The same threshold is therefore far too sensitive for small windows and comfortable for large ones."
                        "\n\n"
                        "Calibrate thresholds on history: compute the statistic on many windows of the size you will monitor from a period known to be stable, and set the alert above, say, its 99th percentile, adjusted for how many features are monitored. This is the opposite of alerting on p-values. Two-sample tests, the family studied by Rabanser, Günnemann and Lipton, answer whether two samples could come from one distribution, and with enough data the answer is almost always no; an effect size with a calibrated threshold answers whether the change is large enough to matter."
                    ),
                },
                {
                    "title": "From signal to action",
                    "body": (
                        "A monitor earns its keep by turning signals into decisions that people trust. The rule of Step 8 in the build separates the evidence by what is known when:"
                        "\n\n"
                        "- rollback, when outcomes show the current version worse than the version it replaced, on the same recent data, by more than a tolerance;"
                        "\n"
                        "- retrain, when outcomes show accuracy below the version's own validation baseline by more than the tolerance;"
                        "\n"
                        "- investigate, when inputs have drifted but outcomes show no harm or have not arrived;"
                        "\n"
                        "- ok, otherwise."
                        "\n\n"
                        "In the build's six simulated weeks, the income PSI reached 0.224 in week 3, and the monitor said investigate, while accuracy held at 0.6666. From week 4, when the risk of default rose for everyone, the decision on arrival was still investigate, and once outcomes were in it became retrain, with accuracy at 0.6340 against a baseline of 0.6695. A candidate retrained on the last two weeks then scored 0.6967 against version 1's 0.6162 on the newest conditions."
                        "\n\n"
                        "Comparing with the previous version needs that version to be warm, scored in shadow on the same traffic; it is the same capability that makes rollback a routing change."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a PSI by hand",
                "body": (
                    "A feature's reference distribution is split into four bins of equal share, 0.25 each. This week's traffic puts 0.15, 0.20, 0.30 and 0.35 of requests in them. The four terms (c − r)·ln(c/r) are"
                    "\n\n"
                    "    (0.15 − 0.25)·ln(0.15/0.25) = 0.0511,    (0.20 − 0.25)·ln(0.20/0.25) = 0.0112"
                    "\n"
                    "    (0.30 − 0.25)·ln(0.30/0.25) = 0.0091,    (0.35 − 0.25)·ln(0.35/0.25) = 0.0336"
                    "\n\n"
                    "and they sum to a PSI of 0.1050. The two Kullback-Leibler divergences are 0.0512 from current to reference and 0.0538 the other way, and their sum is the same 0.1050. Every term is positive, because c − r and ln(c/r) always have the same sign, so shifts in different directions never cancel."
                    "\n\n"
                    "The value is just above 0.1, a moderate shift by the usual reading. Is it noise? With four bins and a large reference sample, sampling noise alone gives a PSI of about (K − 1)/n on average: 0.015 for a window of 200 requests and 0.0006 for one of 5,000. A value of 0.105 is therefore seven times the average noise even in a window of 200, and 175 times in a window of 5,000: in either case the shift is real, and whether it matters is a separate question. The first bin, which lost two fifths of its share, contributes almost half the total, so the report should say which part of the distribution moved, not only that it moved."
                ),
            },
            "code": {
                "title": "Input drift without harm, harm without input drift",
                "source": _CODE_DRIFT,
                "explanation": (
                    "Shifting x1 by 0.7 standard deviations gives a PSI of 0.456, a significant drift by the usual reading, yet accuracy rises from 0.764 to 0.792 because the model is still right about the relationship; the mean prediction moves from 0.502 to 0.664. Reversing the effect of x2 leaves both PSIs at 0.002 and the mean prediction at 0.506, so no input monitor notices, while accuracy falls to 0.586."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, rerun the calibration with windows of 500 applicants and choose an alert level that a window without drift exceeds in fewer than 1 in 100 cases.",
                "Add the mean predicted probability of version 1 to the weekly table of Step 8 and find the first week in which it moves by more than 0.02 from week 1. Is it an earlier or a later warning than the PSI?",
                "Compute the PSI of the lab notebook's shifted income month with 5 and with 20 bins, and explain why the value depends on the binning and what that means for comparing thresholds across features.",
            ],
            "build_step": 8,
        },
        # ── 11 Canary releases and rollback ──────────────────────────────────────────
        {
            "title": "Canary releases and rollback",
            "definition": "Routing a small share of live traffic to a new model, comparing it with the current one on guardrail metrics, then widening the rollout gradually or reverting at once to the last good version.",
            "application": "Shadow deployment compares predictions without affecting users; a canary adds real outcomes; keeping the previous version warm makes rollback a routing change.",
            "pitfall": "Judging a canary on too little traffic or time: small samples cannot detect regressions in rare but costly errors, so size it like an experiment.",
            "objectives": [
                "Route traffic by hashing a stable unit id, and show that the assignment is sticky, uniform and monotone, as assign_arm does in Step 7 of the build.",
                "Size a canary per slice with a power calculation, and adjust its decision rule for repeated looks at several slices.",
                "Execute a rollback as a routing and registry change, and list what a rollback cannot undo.",
            ],
            "sections": [
                {
                    "title": "Shadow, canary, blue-green and progressive delivery",
                    "body": (
                        "Four release patterns trade risk against evidence:"
                        "\n\n"
                        "- Shadow: the new version receives a copy of live requests and its predictions are logged, never returned. There is no risk to users and the comparison is immediate, but without outcomes it shows only where the versions disagree, not which is right."
                        "\n"
                        "- Canary: a small share of real traffic is served by the new version and compared with the rest on outcomes and guardrail metrics. Some users bear the risk, in exchange for evidence about correctness."
                        "\n"
                        "- Blue-green: a full second environment runs the new version, traffic switches at once, and switching back is instant. It limits downtime, not exposure: after the switch, everyone has the new version."
                        "\n"
                        "- Progressive delivery: the canary is widened in steps, for example 1%, 5%, 20%, 50% and 100%, with a verdict at each step."
                        "\n\n"
                        "The build uses shadow then canary. Shadow found that version 2 disagreed with version 1 on 47.6% of western requests and on 8.8% to 10.0% elsewhere, which told the release where to look; the canary then supplied outcomes. Shadow traffic also tests the new version's latency and errors under real load, at the cost of computing every prediction twice."
                    ),
                },
                {
                    "title": "Routing that an experiment can trust",
                    "body": (
                        "A canary is an experiment, and its routing must make the comparison fair. Randomise by the unit whose outcomes are measured, here the applicant, not by request: otherwise one applicant's requests are split between versions, outcomes cannot be attributed, and a repeat visitor sees answers flip. Hashing the unit id gives this without storing any assignment:"
                        "\n\n"
                        "    u = int(first 8 hex digits of SHA-256(salt : unit id)) / 16⁸,    canary if u < f"
                        "\n\n"
                        "Because u is fixed per unit, assignment is sticky; because SHA-256 output behaves like random bits, a share f of units lands in the canary, 0.1997 of 100,000 units at f = 0.2 in Step 7 of the build; because the comparison is with a threshold, raising f only adds units, so every unit of the 20% canary stays in the 50% one. A new salt per release gives an independent assignment: two releases' 20% canaries overlapped in 0.0406 of units, close to the 0.04 independence predicts."
                        "\n\n"
                        "Shared state can still leak between arms. A cache keyed without the model version serves one arm's answers to the other, and models whose decisions affect a shared resource, such as a credit limit pool, can interfere; such effects need routing by a larger unit, such as a region."
                    ),
                },
                {
                    "title": "Sizing and judging a canary",
                    "body": (
                        "Decide in advance the smallest regression the canary must catch, in each slice that matters, and compute how many units that needs. For an error rate rising from p0 to p1, with a one-sided test at level α and power 1 − β, and a control group much larger than the canary, the canary needs about"
                        "\n\n"
                        "    n = ((z_α·√(p0(1 − p0)) + z_β·√(p1(1 − p1))) / (p1 − p0))²"
                        "\n\n"
                        "units in that slice. A slice that is a fifth of traffic, in a canary that is a fifth of units, fills five times more slowly than the canary as a whole and twenty-five times more slowly than the traffic, which is why rare slices dominate the time a release takes."
                        "\n\n"
                        "Then account for looking. A controller that checks four slices after every block of traffic runs many tests, and each one is a chance for noise to cross the line. Step 9 of the build judges each slice with an interval for the difference in error rates, d ± z·se with z = 3: roll back when an interval lies above 0, promote when every interval lies below a margin of 0.08, otherwise continue. Replayed on 100 fresh traffic seeds, this rule rolled back the defective version in all 100 runs, each time for the west slice alone, promoted the fixed one in all 100, and never rolled back an identical copy of the current version, which was left undecided in 26 runs instead."
                    ),
                },
                {
                    "title": "Rolling back, and what it cannot undo",
                    "body": (
                        "If the previous version is still loaded and serving the control arm, a rollback is a routing change: set the canary's share to zero, so every request goes back to the version that never stopped serving. Record it in the registry, with the actor and the reason, and archive the failed version rather than deleting it, because the investigation will need it. In the build, the rollback after 15,000 requests took one routing change and one registry event, and all 4,938 answered requests of the next block went to version 1."
                        "\n\n"
                        "A rollback restores future behaviour; it does not undo the past. During the canary, real applicants received decisions from the bad version, and those decisions stand: loans approved, applications declined, letters sent. Data written by the new version, such as new database columns or records in a new format, may not be readable by the old one; schema changes therefore need to be backwards compatible, deployed before the model that uses them and removed only after it. And downstream consumers may already have acted on the canary's outputs."
                        "\n\n"
                        "So list the irreversible effects of a release before starting it, keep the canary small while they matter, and rehearse rollbacks as drills, measuring how long they take, before an incident makes the measurement for you."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how many looks a canary can afford",
                "body": (
                    "A release controller compares canary and control error rates in 4 slices, overall and in three regions, and checks after each of 6 blocks of traffic: 24 tests in all, even when the new version is identical to the old one. The chance of a false rollback is at most the sum of the 24 individual chances, the union bound."
                    "\n\n"
                    "With the familiar z = 1.96, each one-sided test has a false-alarm chance of 0.025, and the bound is 24 × 0.025 = 0.600: a release process that might reject more than half of perfectly good releases. With z = 2.5 each chance is 0.00621 and the bound is 0.149. With z = 3.0 each chance is 0.00135 and the bound is 0.032."
                    "\n\n"
                    "The bound is pessimistic, because tests on overlapping data are correlated, so the true rate is lower, but it shows the scale of the problem. The build's controller uses z = 3: in 100 replays of an identical version on fresh traffic it raised no false alarm, which alone would bound its false-alarm rate at about 3%; on the seeds used while its settings were chosen it did raise a few, so the rate is small, not zero. The price of the higher z is a larger canary: the same replays needed a median of 15,000 requests both to roll back the defective version and to promote the fixed one. Fewer looks, or a sequential test designed for repeated looks, are the alternatives to a higher z."
                ),
            },
            "code": {
                "title": "Sizing a canary for a slice, and the cost of looking",
                "source": _CODE_CANARY,
                "explanation": (
                    "Detecting a rise in the west error rate from 0.35 to 0.45 with 80% power at z = 3 needs 343 western canary applicants: 7.1 hours at a 20% canary and 28.6 hours at 5%, with 1,200 applicants an hour and a fifth of them western. A smaller regression, to 0.40, needs 1,359 and more than a day even at 20%. With 20 looks the union bound on a false rollback is 0.500 at z = 1.96 but 0.027 at z = 3."
                ),
            },
            "practice": [
                "In Step 7 of the build notebook, assign 100,000 units at fractions 0.05, 0.2 and 0.5 with assign_arm and verify that each larger canary contains every unit of the smaller ones. Then change the salt and measure the overlap with the original 20% canary.",
                "Change the default z of canary_verdict from 3.0 to 2.0 and rerun replay_decision in the integration section of the build. How many of the 100 runs of the identical version are now rolled back, and how much sooner is the defective version caught?",
                "List three effects of a bad canary in a lending system that a rollback cannot undo, and a mitigation for each.",
            ],
            "build_step": 7,
        },
        # ── 12 Automated retraining and governance ───────────────────────────────────
        {
            "title": "Automated retraining and governance",
            "definition": "Refitting on a schedule or a monitored trigger through the same gated pipeline, with model cards, datasheets, access control and an audit trail of who approved each version and why.",
            "application": "Trigger retraining when monitored performance or drift crosses a threshold, rerun the full evaluation gate, and require named sign-off for consequential models.",
            "pitfall": "Retraining automatically on data the model itself influenced can amplify feedback loops or ingest poisoned records; check data provenance first.",
            "objectives": [
                "Choose between scheduled and triggered retraining, and route every retrained model through the same gate, registry and canary as any other version.",
                "Check data provenance and label maturity before automatic retraining, and explain how feedback loops arise.",
                "Write a model card entry and an audit trail entry that name the accountable person, the evidence and the decision.",
            ],
            "sections": [
                {
                    "title": "Schedules, triggers and cooldowns",
                    "body": (
                        "Retraining can be scheduled, for example monthly, or triggered by a monitor. Schedules are simple and predictable, and they suit domains that change steadily; they retrain too often when nothing changes and too late when something changes suddenly. Triggers react to evidence, such as accuracy below the baseline or a calibrated drift alert, but they need care: a noisy trigger retrains constantly, and a trigger on inputs alone retrains for shifts that do not hurt."
                        "\n\n"
                        "Most mature systems combine the two: a schedule as a backstop, triggers for faster reaction, and a cooldown that prevents a second automatic retraining until the first has been evaluated. Whatever starts it, retraining means running the pipeline: train a candidate, validate its data, gate it against the current version on identical data, register it with its lineage and release it through shadow and canary. It never means deploying whatever the training produced."
                        "\n\n"
                        "Step 8 of the build shows the trigger working. In week 4 of the simulation, accuracy fell to 0.6340, 0.0355 below the baseline of 0.6695 and beyond the tolerance of 0.02, so the monitor said retrain. The candidate trained on the last two weeks scored 0.6967 against version 1's 0.6162 on the newest conditions, and would now enter the gate as a new version."
                    ),
                },
                {
                    "title": "Feedback loops and unchecked data",
                    "body": (
                        "Automatic retraining feeds a model data that the world, and often the model itself, produced. Three problems recur:"
                        "\n\n"
                        "- Selection by the model. A credit model observes repayment only for applicants it approved, so its training data increasingly reflects its own past decisions. Errors that rejected good applicants are never corrected, because their outcomes are never seen. Where policy allows, a small, randomised or rule-based exploration set provides outcomes that the model did not choose."
                        "\n"
                        "- Immature labels. Recent loans have not had time to default, so their recorded outcomes are mostly no default. Training on them teaches the model that risk is lower than it is, as the code below shows: the predicted default rate falls from 0.424 to 0.297 while the true rate stays 0.424."
                        "\n"
                        "- Untrusted records. Data from a new partner, a scraped source or user feedback can be wrong by accident or poisoned on purpose, and a pipeline that retrains automatically ingests it automatically."
                        "\n\n"
                        "The defence is to check provenance before training, not after deployment: which source each record came from, whether its label has matured, whether the source is authorised, and whether its distribution matches what that source usually sends. Records that fail are quarantined, not silently dropped, and the training run records which sources it used."
                    ),
                },
                {
                    "title": "Model cards, datasheets and the audit trail",
                    "body": (
                        "Governance needs documents that say what a model and its data are, and records that say who decided what."
                        "\n\n"
                        "Model cards, proposed by Mitchell and colleagues, are short documents that accompany a trained model: its details and version, intended use and out-of-scope uses, the factors such as groups and conditions across which it was evaluated, its metrics with their uncertainty, the evaluation and training data, quantitative analyses broken down by those factors, ethical considerations, and caveats and recommendations. Datasheets for datasets, proposed by Gebru and colleagues, ask the corresponding questions of a dataset: why it was created, what it contains, how it was collected and labelled, how it was cleaned, what it should and should not be used for, how it is distributed and how it is maintained."
                        "\n\n"
                        "Furina generates a model card for each registered version from the run's own record, including known limitations taken from the run's warnings and a note when data-quality checks fired. Generated cards are a floor, not a ceiling: intended use and out-of-scope uses must be written by a person who knows the decision being made."
                        "\n\n"
                        "The audit trail completes the picture. Every stage change in the build's registry records an actor and a reason, so for any version one can read who registered, staged, promoted or archived it, and why."
                    ),
                },
                {
                    "title": "Access, separation and accountability",
                    "body": (
                        "Automation concentrates power: a pipeline with permission to retrain and promote can change every decision the model makes without a human looking. Governance puts the power where accountability is."
                        "\n\n"
                        "- Least privilege. The training pipeline can register candidates but not promote them; the serving system can read artifacts but not write them; only named roles can change a production stage."
                        "\n"
                        "- Separation of duties. For consequential models, the person who builds a candidate is not the one who approves it, and the approval records the evidence reviewed: the gate results, the slices, the model card."
                        "\n"
                        "- A named owner. Each model in production has one accountable person, who decides on retraining policy, thresholds and retirement, and who is the first contact when something goes wrong."
                        "\n"
                        "- Minimal logging. Inputs and predictions are logged for monitoring and audit, but personal data is minimised, kept for a stated period, and accessible only to those who need it."
                        "\n\n"
                        "The registry of the build enforces a small part of this, refusing a stage change without an actor and a reason. A real platform adds authentication, so that the actor is a verified identity rather than a string, and permissions per stage."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: from a retrain decision to a governed release",
                "body": (
                    "Follow the build's drift scenario through governance. Version 1's registered validation accuracy is 0.6695. In week 4 the income PSI is 0.243 and, once outcomes arrive, accuracy is 0.6340, a drop of 0.0355, beyond the tolerance of 0.02: the monitor says retrain, and the pipeline starts."
                    "\n\n"
                    "First, provenance. The candidate will be trained on weeks 5 and 6. Are their outcomes mature? In the simulation they are complete by construction; in lending, a two-week-old loan has not had time to default, and training on it would repeat the immature-label failure of the code below. A real pipeline would train on the most recent cohorts whose outcome window has closed."
                    "\n\n"
                    "Second, evidence. On a holdout drawn from the newest conditions, the candidate scores 0.6967 against version 1's 0.6162, a gain of 0.0805, and it is better in every region. That table, the data fingerprints and the code version go into the candidate's lineage."
                    "\n\n"
                    "Third, documentation and approval. The model card states the intended use, the training weeks, the accuracy by region and the known limitation that the candidate has seen only two weeks of the new conditions. The model owner, not the engineer who trained it, approves the move to staging, with that reason recorded. Only then does the canary begin."
                ),
            },
            "code": {
                "title": "Retraining on immature labels",
                "source": _CODE_RETRAINING,
                "explanation": (
                    "Trained on loans whose outcomes are complete, the model predicts a default rate of 0.424, exactly the true rate, and approving applicants below 0.3 accepts 37.4% of them, of whom 0.169 default. Adding recent loans whose defaults have not happened yet teaches it that risk is lower: it predicts 0.297, approves 57.2%, and 0.242 of those approved default. The pipeline ran without an error; only a check of label maturity would have stopped it."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, register the retrained candidate with register_version, with a lineage that records the weeks it was trained on, and move it to staging with transition_stage, giving an actor and a reason.",
                "Change the share of recorded defaults in the retraining code from 0.4 to 0.8 and 0.95, and find the smallest share at which the predicted default rate is within 0.01 of the true rate.",
                "Write a one-page model card for version 1 of the build's credit-risk model using only facts the notebook prints, and mark each field you could not fill.",
            ],
            "build_step": 8,
        },
    ],
    "references": [
        {"title": "Sculley et al. (2015), Hidden Technical Debt in Machine Learning Systems", "url": "https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html"},
        {"title": "Breck et al. (2017), The ML Test Score: A Rubric for ML Production Readiness", "url": "https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/"},
        {"title": "Google, Rules of Machine Learning", "url": "https://developers.google.com/machine-learning/guides/rules-of-ml"},
        {"title": "Google Cloud, MLOps: Continuous Delivery and Automation Pipelines in Machine Learning", "url": "https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning"},
        {"title": "Sato, Wider and Windheuser, Continuous Delivery for Machine Learning", "url": "https://martinfowler.com/articles/cd4ml.html"},
        {"title": "Rabanser, Günnemann and Lipton (2018), Failing Loudly: Detecting Dataset Shift", "url": "https://arxiv.org/abs/1810.11953"},
        {"title": "Mitchell et al. (2018), Model Cards for Model Reporting", "url": "https://arxiv.org/abs/1810.03993"},
        {"title": "Gebru et al. (2018), Datasheets for Datasets", "url": "https://arxiv.org/abs/1803.09010"},
        {"title": "MLflow documentation", "url": "https://mlflow.org/docs/latest/index.html"},
        {"title": "FastAPI documentation", "url": "https://fastapi.tiangolo.com/"},
    ],
    "capstone": {
        "title": "A production-style ML platform",
        "brief": "Take a model you trained in an earlier course and operate it: versioned data and model, tracked experiments, a containerised inference API, automated tests with an evaluation gate in CI, drift monitoring with alerts, a canary release with rollback and a retraining trigger, using Furina's lifecycle features or open-source equivalents.",
        "deliverables": [
            "A repository with a pinned environment, a training pipeline, experiment tracking and a registry entry with full lineage",
            "A container image that serves the model behind a validated API with health checks, and a load-test report with p50, p95 and p99 latency",
            "A CI pipeline that runs data validation, unit and behavioural tests and blocks promotion when the evaluation gate fails",
            "A runbook covering drift metrics and thresholds, a simulated canary, a rollback drill and the retraining trigger",
        ],
        "rubric": [
            "A clean checkout reproduces the deployed artifact, or matches it within a documented tolerance",
            "The gate compares the candidate with the current production model on the same data, including slices",
            "Monitoring separates data drift from performance degradation and avoids alert fatigue",
            "Rollback restores the previous version without retraining or code changes",
        ],
    },
    "ethical_note": (
        "Production systems log inputs and predictions that often contain personal data. Minimise what is "
        "logged, retain it under a documented policy, restrict access, and make every automated promotion or "
        "retraining auditable, with a named person accountable for each model in production."
    ),
    "notebook_title": "Versioning, drift detection and a release gate",
    "notebook_description": (
        "Simulates loan applicants and builds the checks that keep a deployed model honest: canonical data and prediction fingerprints with a verified reload, the population stability index set against a Kolmogorov-Smirnov test, a slice-aware promotion gate, latency percentiles, and a two-proportion z-test showing how canary size decides whether a regression is caught. The exercise sizes a canary with a power calculation."
    ),
    "notebook_authored": True,
    "from_scratch": {
        "title": "Build an ML serving engine",
        "summary": (
            "You build, in plain Python inside one notebook, the machinery that serves a model and keeps it safe: a content-addressed artifact store, a model registry with lineage, stages and an audit trail, request validation, a micro-batching scheduler on a simulated clock, an LRU prediction cache, latency and throughput measurement, a hash-based canary router with a shadow comparison, a drift monitor with an automated decision, and a release controller. Assembled into one engine, the pieces deploy a credit-risk model, release a version that is better offline on every slice but worse live for one region, detect the regression and roll it back."
            "\n\n"
            "Building each piece yourself shows what serving platforms hide: why an artifact's name should be the hash of its bytes, why a cache key needs the model version, why batching trades waiting for capacity, and why a canary must be judged slice by slice with an allowance for repeated looks. You need Python with NumPy, pandas and a little scikit-learn, and the lessons on registries, inference latency, drift and canary releases; no web framework, container or cluster is required."
        ),
        "notebook": {
            "path": "production-ml-engineering/build_from_scratch.ipynb",
            "title": "Build it from scratch: a model serving engine",
            "description": (
                "A guided notebook in nine steps with 20 functions and classes to write, each checked against a hidden reference: the artifact store, registry, validator, micro-batcher, LRU cache, latency report, canary router, drift monitor and release controller. It ends with the assembled engine replaying three releases on fresh traffic and the release rule on 100 more seeds."
            ),
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "A content-addressed artifact store",
                "goal": "Store every artifact under the SHA-256 digest of its bytes, written atomically and at most once, and refuse to return bytes that no longer hash to their address.",
                "you_write": [
                    "put_artifact(root, data)",
                    "get_artifact(root, digest)",
                ],
                "check": "b\"hello\" is stored as 2c/f24dba5fb0… and the empty artifact as e3/b0c44298fc…; a duplicate put adds no file, a missing digest raises KeyError, a file with one byte appended raises ValueError, and retraining version 1 on the same data lands at the same address.",
            },
            {
                "title": "A model registry with lineage and stages",
                "goal": "Register versions with their lineage and move them through stages with pure functions that keep exactly one production version and record every move with an actor and a reason.",
                "you_write": [
                    "register_version(registry, name, artifact, lineage)",
                    "transition_stage(registry, name, version, stage, actor, reason)",
                ],
                "check": "Version 1 is registered with its data fingerprint and validation accuracy of 0.6695 and reaches production through two recorded events; promoting another version archives version 1 in the same move, while skipping staging, an anonymous move and an unknown version are refused.",
            },
            {
                "title": "Request validation that reports every error",
                "goal": "Check each request against a schema of types, finiteness, ranges and allowed categories, and return every problem as a (field, problem) pair.",
                "you_write": ["validate_request(features, schema)"],
                "check": "A request with many mistakes produces seven errors in one response, a misspelt field shows up as late_payments missing and late_payment unknown, and on simulated traffic the validator rejects 45 of 4,885 requests: exactly the 45 that were damaged.",
            },
            {
                "title": "Micro-batching on a simulated clock",
                "goal": "Generate Poisson arrivals and schedule them into batches on one worker with a maximum batch size and a maximum wait, computing every request's finish time without any real waiting.",
                "you_write": [
                    "poisson_arrivals(rate_per_s, n, seed)",
                    "schedule_batches(arrivals_ms, max_batch_size, max_wait_ms, setup_ms, per_item_ms)",
                ],
                "check": "Arrivals at 0, 1, 2, 10, 11 and 30 ms with batches of up to 3, a 5 ms wait and costs of 4 ms plus 1 ms per request finish at 9, 9, 9, 21, 21 and 40 ms, and one model call on 64 rows returns exactly the probabilities of 64 calls on one row.",
            },
            {
                "title": "An LRU prediction cache",
                "goal": "Key predictions by model version and canonical inputs, and keep them in a least-recently-used cache that counts its hits and misses.",
                "you_write": [
                    "cache_key(version, features, schema)",
                    "LRUCache(capacity)",
                ],
                "check": "Reading a key makes it the most recent, so a third entry in a cache of two evicts the other key; on simulated traffic 1,000 entries reach a hit rate of 0.600 against a ceiling of 0.601, and a key without the version serves 174 answers from the wrong model.",
            },
            {
                "title": "Latency, throughput and the batch-size trade-off",
                "goal": "Compute percentiles by interpolation and a latency report with throughput, then measure how the maximum batch size changes latency at a light and a heavy load.",
                "you_write": [
                    "percentile(values, q)",
                    "latency_report(arrivals_ms, finish_ms)",
                ],
                "check": "The 40th percentile of [15, 20, 35, 40, 50] is 29.0, as in NumPy; at 400 requests per second a worker without batching completes only 181.8 per second and its p99 doubles with the run length, while batches of up to 8 hold p99 at 14.7 ms.",
            },
            {
                "title": "A hash-based canary router and a shadow comparison",
                "goal": "Assign units to canary or control by hashing a salted unit id, and compare a shadow model's decisions with the live model's, slice by slice.",
                "you_write": [
                    "assign_arm(unit_id, canary_fraction, salt)",
                    "shadow_report(slices, live_probs, shadow_probs, threshold=0.5)",
                ],
                "check": "A 20% canary holds 0.1997 of 100,000 units, every one of which stays in the 50% canary; in shadow, version 2's decisions differ from version 1's for 50.9% of western applicants against 8.4% in the north and 7.0% in the south.",
            },
            {
                "title": "A drift monitor and an automated decision",
                "goal": "Freeze reference bins from the training data, compute the population stability index of live windows against them, calibrate the alert level, and turn drift and outcomes into ok, investigate, retrain or rollback.",
                "you_write": [
                    "reference_profile(values, bins=10)",
                    "psi_against(profile, current, eps=1e-4)",
                    "monitor_decision(psi_by_feature, accuracy, baseline, previous=None, psi_alert=0.1, tolerance=0.02)",
                ],
                "check": "Without drift, windows of 200 applicants reach an income PSI of 0.1039 at their 99th percentile and windows of 5,000 only 0.0054; over six simulated weeks the monitor says investigate at an income PSI of 0.224 and retrain once accuracy falls to 0.6340 against a baseline of 0.6695.",
            },
            {
                "title": "End to end: deploy, canary, detect and roll back",
                "goal": "Write the rule that judges a canary slice by slice, then run the assembled engine: deploy version 1, shadow and canary version 2, detect its regression and roll it back.",
                "you_write": ["canary_verdict(control, canary, margin=0.08, z=3.0, min_count=50)"],
                "check": "After 15,000 requests the canary's west error rate is 0.492 against the control's 0.362 and version 2 is rolled back; the registry records the archive with actor and reason, and all 4,938 answered requests of the next block go to version 1.",
            },
        ],
        "outcome": (
            "A working serving engine assembled from the pieces of the nine steps. On fresh traffic it rolled the defective version back for the west slice in all 3 engine runs and in all 100 decision replays, after a median of 15,000 requests, promoted the fixed version in all 100, and never rolled back an identical copy of the current version, while answering with a p99 latency of about 11.5 ms."
        ),
    },
}
