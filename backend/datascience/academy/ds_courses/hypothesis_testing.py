"""Course 17: Hypothesis Testing.

See ``datascience.academy.ml_courses`` for the detailed lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_SELECTION = '''import numpy as np
from scipy import stats

# 10 users per arm, 10 sessions each; NO treatment effect. Users differ (sd 1),
# sessions of the same user vary around the user's level (sd 1).
rng = np.random.default_rng(1)
reps, users, sessions = 20000, 10, 10
level = rng.normal(0, 1, (reps, 2, users, 1))
y = level + rng.normal(0, 1, (reps, 2, users, sessions))

# Wrong unit: 100 sessions per arm treated as independent observations
a, b = y[:, 0].reshape(reps, -1), y[:, 1].reshape(reps, -1)
p_sessions = stats.ttest_ind(a, b, axis=1).pvalue
# Right unit: one mean per user, 10 per arm
p_users = stats.ttest_ind(y[:, 0].mean(axis=2), y[:, 1].mean(axis=2), axis=1).pvalue

icc = 1 / (1 + 1)
deff = 1 + (sessions - 1) * icc
print(f"intraclass correlation {icc:.2f}, design effect {deff:.1f}, effective n per arm {users * sessions / deff:.1f}")
for name, p in (("sessions as units", p_sessions), ("users as units", p_users)):
    rate = np.mean(p <= 0.05)
    print(f"{name:17s}: false-positive rate {rate:.4f} (MC SE {np.sqrt(rate * (1 - rate) / reps):.4f})")
'''

_CODE_ONE_SAMPLE = '''import numpy as np
from scipy import stats

times = np.array([212, 198, 225, 207, 219, 190, 231, 204, 216, 222, 201, 213], dtype=float)
n, mean, sd = len(times), times.mean(), times.std(ddof=1)
se = sd / np.sqrt(n)
t = (mean - 200) / se
p = 2 * stats.t.sf(abs(t), n - 1)
crit = stats.t.ppf(0.975, n - 1)
print(f"mean {mean:.2f} ms, sd {sd:.3f}, SE {se:.3f}, t = {t:.4f} on {n - 1} df, p = {p:.5f}")
print(f"scipy: {stats.ttest_1samp(times, 200).pvalue:.5f}")
print(f"95% CI [{mean - crit * se:.2f}, {mean + crit * se:.2f}] with t critical value {crit:.3f}")

# A distribution-free alternative: the sign test counts values above 200
above = int(np.sum(times > 200))
print(f"sign test: {above} of {n} above 200 ms, p = {stats.binomtest(above, n, 0.5).pvalue:.5f}")

# How good is the t approximation for skewed data? Exponential samples, H0 true
rng = np.random.default_rng(0)
for size in (10, 30, 100):
    x = rng.exponential(1.0, (20000, size))
    tt = (x.mean(axis=1) - 1.0) / (x.std(axis=1, ddof=1) / np.sqrt(size))
    lower = np.mean(tt <= stats.t.ppf(0.025, size - 1))
    upper = np.mean(tt >= stats.t.ppf(0.975, size - 1))
    print(f"n = {size:3d}: lower tail {lower:.4f}, upper tail {upper:.4f} (each should be 0.025)")
'''

_CODE_INDEPENDENT = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(3)
reps = 20000
designs = [("small group has the larger sd", 10, 3.0, 40, 1.0),
           ("large group has the larger sd", 10, 1.0, 40, 3.0),
           ("equal sizes, unequal sds", 25, 3.0, 25, 1.0),
           ("equal sds, unequal sizes", 10, 1.0, 40, 1.0)]
print("false-positive rate at alpha = 0.05, H0 true (equal means)")
for name, n1, s1, n2, s2 in designs:
    x = rng.normal(0, s1, (reps, n1))
    y = rng.normal(0, s2, (reps, n2))
    pooled = stats.ttest_ind(x, y, axis=1).pvalue
    welch = stats.ttest_ind(x, y, axis=1, equal_var=False).pvalue
    print(f"{name:30s} pooled {np.mean(pooled <= 0.05):.4f}   Welch {np.mean(welch <= 0.05):.4f}")
print(f"Monte Carlo SE near 0.05: {np.sqrt(0.05 * 0.95 / reps):.4f}")
'''

_CODE_WELCH = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(4)
reps, n1, n2 = 20000, 10, 40


def levene_p(x, y):
    """Brown-Forsythe/Levene test (median-centred) for two groups, vectorised over rows."""
    zx = np.abs(x - np.median(x, axis=1, keepdims=True))
    zy = np.abs(y - np.median(y, axis=1, keepdims=True))
    return stats.ttest_ind(zx, zy, axis=1).pvalue    # F = t^2 for two groups


for sd_small in (1.0, 1.5, 2.0):
    x = rng.normal(0, sd_small, (reps, n1))           # H0 true: both means are 0
    y = rng.normal(0, 1.0, (reps, n2))
    pooled = stats.ttest_ind(x, y, axis=1).pvalue
    welch = stats.ttest_ind(x, y, axis=1, equal_var=False).pvalue
    unequal = levene_p(x, y) <= 0.05
    two_stage = np.where(unequal, welch, pooled)
    print(f"sd {sd_small} vs 1: Levene detects in {unequal.mean():.3f}; false positives: pooled {np.mean(pooled <= 0.05):.4f}, "
          f"two-stage {np.mean(two_stage <= 0.05):.4f}, Welch {np.mean(welch <= 0.05):.4f}")

# The price of Welch when variances are equal: power with a true difference of 0.8 sd
x, y = rng.normal(0.8, 1, (reps, n1)), rng.normal(0, 1, (reps, n2))
print(f"power, equal sds: pooled {np.mean(stats.ttest_ind(x, y, axis=1).pvalue <= 0.05):.4f}, "
      f"Welch {np.mean(stats.ttest_ind(x, y, axis=1, equal_var=False).pvalue <= 0.05):.4f}")
'''

_CODE_PAIRED = '''import numpy as np
from scipy import stats

before = np.array([42, 55, 38, 61, 47, 50, 33, 58, 45, 52], dtype=float)
after = np.array([46, 57, 41, 60, 53, 54, 35, 63, 47, 58], dtype=float)
d = after - before
print(f"mean difference {d.mean():.2f}, sd of differences {d.std(ddof=1):.3f}, correlation {np.corrcoef(before, after)[0, 1]:.3f}")
print(f"paired p = {stats.ttest_rel(after, before).pvalue:.5f}; analysed as independent p = {stats.ttest_ind(after, before).pvalue:.4f}")

# Power with 20 pairs, a true mean difference of 0.3 and unit variances, by correlation
rng = np.random.default_rng(5)
reps, n = 10000, 20
for rho in (0.0, 0.5, 0.9):
    cov = [[1, rho], [rho, 1]]
    z = rng.multivariate_normal([0.3, 0.0], cov, size=(reps, n))
    a, b = z[..., 0], z[..., 1]
    paired = np.mean(stats.ttest_rel(a, b, axis=1).pvalue <= 0.05)
    independent = np.mean(stats.ttest_ind(a, b, axis=1).pvalue <= 0.05)
    print(f"rho = {rho}: SE ratio paired/independent {np.sqrt(1 - rho):.3f}; power paired {paired:.3f}, independent {independent:.3f}")
'''

_CODE_CHI_SQUARE = '''import numpy as np
from scipy import stats

churn = np.array([[30, 170], [45, 105], [12, 88], [23, 77]])   # search, social, referral, email
res = stats.chi2_contingency(churn, correction=False)
print(f"X^2 = {res.statistic:.4f}, df = {res.dof}, p = {res.pvalue:.6f}, smallest expected count {res.expected_freq.min():.1f}")

# Calibration with small samples: two groups of 12, true rate 0.3 in both (H0 true)
rng = np.random.default_rng(6)
reps, n = 2000, 12
a = rng.binomial(n, 0.3, reps)
b = rng.binomial(n, 0.3, reps)
pearson, yates, fisher, small = [], [], [], 0
for x, y in zip(a, b):
    table = np.array([[x, n - x], [y, n - y]])
    if table.sum(axis=0).min() == 0:          # a column of zeros: no test possible, p = 1
        pearson.append(1.0); yates.append(1.0); fisher.append(1.0)
        continue
    small += stats.contingency.expected_freq(table).min() < 5
    pearson.append(stats.chi2_contingency(table, correction=False).pvalue)
    yates.append(stats.chi2_contingency(table).pvalue)
    fisher.append(stats.fisher_exact(table).pvalue)
print(f"tables with an expected count below 5: {small / reps:.3f}")
for name, p in (("Pearson", pearson), ("Yates", yates), ("Fisher exact", fisher)):
    print(f"{name:12s}: false-positive rate {np.mean(np.array(p) <= 0.05):.4f}")
'''

_CODE_ANOVA = '''import itertools
import numpy as np
from scipy import stats

rng = np.random.default_rng(7)
reps, k, n = 4000, 4, 25
y = rng.normal(0, 1, (reps, k, n))                    # four tiers, H0 true: equal means

means = y.mean(axis=2)
grand = means.mean(axis=1, keepdims=True)
ss_between = n * ((means - grand) ** 2).sum(axis=1)
ss_within = ((y - means[..., None]) ** 2).sum(axis=(1, 2))
f = (ss_between / (k - 1)) / (ss_within / (k * n - k))
p_anova = stats.f.sf(f, k - 1, k * n - k)

pairs = list(itertools.combinations(range(k), 2))
p_pairs = np.column_stack([stats.ttest_ind(y[:, i], y[:, j], axis=1).pvalue for i, j in pairs])
print(f"{len(pairs)} pairwise t-tests per study; per-test false-positive rate {np.mean(p_pairs <= 0.05):.4f}")
print(f"studies with at least one 'significant' pair: {np.mean((p_pairs <= 0.05).any(axis=1)):.4f}")
print(f"studies where ANOVA rejects: {np.mean(p_anova <= 0.05):.4f}")
print(f"studies with a pair significant after Bonferroni (0.05/6): {np.mean((p_pairs <= 0.05 / 6).any(axis=1)):.4f}")

one = [y[0, g] for g in range(k)]
print(f"first study: F = {f[0]:.4f}, p = {p_anova[0]:.4f}; scipy f_oneway p = {stats.f_oneway(*one).pvalue:.4f}")
print(f"Tukey HSD smallest adjusted p = {stats.tukey_hsd(*one).pvalue[np.triu_indices(k, 1)].min():.4f}")
'''

_CODE_RANK = '''import numpy as np
from scipy import stats

x = np.array([12.0, 31.0, 15.0])
y = np.array([9.0, 14.0, 22.0, 18.0])
ranks = stats.rankdata(np.concatenate([x, y]))
u1 = ranks[:3].sum() - 3 * 4 / 2
print(f"ranks {ranks}, U1 = {u1}, P(X > Y) estimate {u1 / 12:.3f}, exact p = {stats.mannwhitneyu(x, y, method='exact').pvalue:.4f}")

rng = np.random.default_rng(8)
reps, n = 2000, 200
# Same median (0), different shapes: normal vs exponential shifted to median 0
a = rng.normal(0, 1, (reps, n))
b = rng.exponential(1, (reps, n)) - np.log(2)
p = stats.mannwhitneyu(a, b, axis=1).pvalue
big_a, big_b = rng.normal(0, 1, 10**6), rng.exponential(1, 10**6) - np.log(2)
print(f"equal medians, n = {n}: P(A > B) = {np.mean(big_a > big_b):.3f}; Mann-Whitney rejects in {np.mean(p <= 0.05):.3f} of studies")

# Same centre and symmetric, different spreads and sizes: P(A > B) = 0.5 exactly
a = rng.normal(0, 3, (reps * 2, 10))
b = rng.normal(0, 1, (reps * 2, 40))
p = stats.mannwhitneyu(a, b, axis=1).pvalue
print(f"P(A > B) = 0.5 but sd 3 (n=10) vs sd 1 (n=40): rejects in {np.mean(p <= 0.05):.4f}")
'''

_CODE_EQUIVALENCE = '''import numpy as np
from scipy import stats

margin = 0.02                                  # mm: differences smaller than this do not matter
rng = np.random.default_rng(9)
new, old = rng.normal(10.004, 0.03, 50), rng.normal(10.0, 0.03, 50)

# Two one-sided Welch tests: shift one sample by the margin
p_low = stats.ttest_ind(new + margin, old, equal_var=False, alternative="greater").pvalue
p_up = stats.ttest_ind(new - margin, old, equal_var=False, alternative="less").pvalue
diff = new.mean() - old.mean()
ci = stats.ttest_ind(new, old, equal_var=False).confidence_interval(0.90)
print(f"difference {diff:+.4f} mm, 90% CI [{ci.low:+.4f}, {ci.high:+.4f}], TOST p = {max(p_low, p_up):.4f}")
print(f"ordinary difference test p = {stats.ttest_ind(new, old, equal_var=False).pvalue:.3f}")

# Power of TOST when the true difference is 0 or 0.01 mm, sd 0.03
reps = 4000
for true in (0.0, 0.01):
    for n in (10, 30, 60, 100):
        a, b = rng.normal(true, 0.03, (reps, n)), rng.normal(0, 0.03, (reps, n))
        lo = stats.ttest_ind(a + margin, b, axis=1, equal_var=False, alternative="greater").pvalue
        up = stats.ttest_ind(a - margin, b, axis=1, equal_var=False, alternative="less").pvalue
        print(f"true diff {true:.2f}, n = {n:3d}: P(declare equivalence) = {np.mean(np.maximum(lo, up) <= 0.05):.3f}")
'''

_CODE_EFFECT_SIZES = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(10)
reps, delta = 20000, 0.3
for n in (20, 100, 400):
    x = rng.normal(delta, 1, (reps, n))
    y = rng.normal(0, 1, (reps, n))
    sp = np.sqrt((x.var(axis=1, ddof=1) + y.var(axis=1, ddof=1)) / 2)
    d = (x.mean(axis=1) - y.mean(axis=1)) / sp
    significant = stats.ttest_ind(x, y, axis=1).pvalue <= 0.05
    print(f"n = {n:3d} per group: power {significant.mean():.3f}, mean d over all studies {d.mean():.3f}, "
          f"mean d over significant studies {d[significant].mean():.3f} (true 0.3)")

# A significant but negligible effect: d = 0.03 with 20,000 per group
x, y = rng.normal(0.03, 1, 20000), rng.normal(0, 1, 20000)
res = stats.ttest_ind(x, y)
ci = res.confidence_interval(0.95)
print(f"n = 20000: p = {res.pvalue:.4f}, difference {x.mean() - y.mean():.4f} sd, 95% CI [{ci.low:.4f}, {ci.high:.4f}]")
'''

_CODE_DIAGNOSTICS = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(11)
populations = {"normal": lambda r, s: r.normal(0, 1, s),
               "mild skew (gamma 50)": lambda r, s: r.gamma(50, 1, s),
               "exponential": lambda r, s: r.exponential(1, s)}
print("share of samples where Shapiro-Wilk rejects normality at 0.05")
for name, draw in populations.items():
    small = stats.shapiro(draw(rng, (2000, 10)), axis=1).pvalue
    large = stats.shapiro(draw(rng, (1000, 5000)), axis=1).pvalue
    print(f"{name:22s} n = 10: {np.mean(small <= 0.05):.3f}   n = 5000: {np.mean(large <= 0.05):.3f}")

# Influence: one value changes the conclusion
x = np.array([5.3, 5.6, 5.1, 5.9, 5.4, 5.0, 5.7, 5.2, 5.5, 5.8, 12.0])
y = np.array([4.9, 5.2, 4.7, 5.3, 4.8, 5.0, 4.6, 5.1, 5.4, 4.9, 5.0])
print(f"all data: Welch p = {stats.ttest_ind(x, y, equal_var=False).pvalue:.4f}, Mann-Whitney p = {stats.mannwhitneyu(x, y).pvalue:.4f}")
drop = [stats.ttest_ind(np.delete(x, i), y, equal_var=False).pvalue for i in range(len(x))]
print(f"leave-one-out Welch p over x: min {min(drop):.4f}, max {max(drop):.4f}; without 12.0: {drop[-1]:.4f}")
'''

_CODE_MULTIPLE_TESTING = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(12)
reps, m, m1, q = 4000, 50, 10, 0.05
z = rng.normal(np.r_[np.full(m1, 3.0), np.zeros(m - m1)], 1.0, (reps, m))
p = 2 * stats.norm.sf(np.abs(z))                         # first 10 hypotheses are false

order = np.argsort(p, axis=1)
p_sorted = np.take_along_axis(p, order, axis=1)
holm_sorted = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p_sorted, axis=1))
holm = np.empty_like(p)
np.put_along_axis(holm, order, holm_sorted, axis=1)

rules = {"none": p <= q, "Bonferroni": p * m <= q, "Holm": holm <= q,
         "BH": stats.false_discovery_control(p, axis=1) <= q,
         "BY": stats.false_discovery_control(p, axis=1, method="by") <= q}
for name, reject in rules.items():
    false = reject[:, m1:].sum(axis=1)
    fdr = np.mean(false / np.maximum(reject.sum(axis=1), 1))
    print(f"{name:10s}: FWER {np.mean(false > 0):.4f}, FDR {fdr:.4f}, true discoveries {reject[:, :m1].sum(axis=1).mean():.2f} of {m1}")
print(f"BH bound q * m0 / m = {q * (m - m1) / m:.3f}; P(any false rejection) uncorrected for 40 nulls = {1 - 0.95 ** 40:.3f}")
'''

SPEC = {
    "number": 17,
    "id": "hypothesis-testing",
    "title": "Hypothesis Testing",
    "level": "Intermediate",
    "track": "Statistics",
    "description": (
        "A hypothesis test is a package of design assumptions, a null model and a decision rule, and choosing "
        "the package is as important as computing the number. This course covers test selection, t-tests and "
        "their paired and unequal-variance variants, chi-square and ANOVA, rank-based alternatives, equivalence "
        "testing, effect sizes, diagnostics and multiple-testing corrections."
    ),
    "prerequisites": [
        "Statistical Inference or equivalent.",
        "Statistics Fundamentals or equivalent.",
    ],
    "prerequisite_courses": ["statistics-fundamentals", "statistical-inference"],
    "outcomes": [
        "Select a test that matches the design, outcome type and dependence structure of the data",
        "Run and interpret one-sample, independent, Welch and paired t-tests",
        "Use chi-square, ANOVA and rank-based tests appropriately and follow up with effect sizes",
        "Diagnose assumption violations and control error rates across multiple comparisons",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Test selection",
            "definition": "Test selection matches the design, the outcome type, the number of groups and the dependence structure to a test whose null distribution and assumptions fit the data.",
            "application": "Two independent groups with a continuous outcome suggest an independent t-test, paired measurements suggest a paired test, and two categorical variables suggest a chi-square test.",
            "pitfall": "Choosing a test from a flowchart without checking independence or the outcome's distribution leads to invalid p-values even when the test name sounds appropriate.",
            "objectives": [
                "Name the unit of analysis, the outcome type, the number of groups and the dependence structure of a study, and pick a test whose null distribution matches all four.",
                "Compute the design effect 1 + (m − 1)ρ for clustered observations and explain why treating sessions as independent units inflates the false-positive rate.",
                "Check a test choice by simulating data in which the null hypothesis is true, as Steps 3 and 7 of the build do with permutation tests and simulate_p_values.",
            ],
            "sections": [
                {
                    "title": "What a test assumes about how the data arose",
                    "body": (
                        "A test is a claim about a probability model. Its null hypothesis H₀ describes how the data would be generated if there were no effect, its statistic T summarises the data, and its null distribution is the distribution T would have over repetitions of the study under H₀. The p-value is read from that distribution, so it is only as trustworthy as the match between the model and the way the data were really produced."
                        "\n\n"
                        "Three features of the design decide most of that match. The first is the unit: the thing that was randomised or sampled independently, such as a user, a patient, a shop or a school class. The second is the outcome type: a continuous measurement, a yes-or-no outcome, a count, an ordered category or a time to an event. The third is the structure that links the observations: independent groups, pairs, repeated measurements of one unit, or clusters of units that share a teacher, a server or a region. A test name such as \"the t-test\" is shorthand for one particular answer to all three questions, and changing any of the answers changes which null distribution is correct."
                    ),
                },
                {
                    "title": "The unit of analysis and the design effect",
                    "body": (
                        "Observations that share a unit are usually positively correlated: two sessions of the same user resemble each other more than sessions of two different users. Suppose each of k units contributes m observations and the intraclass correlation ρ is the share of the outcome's variance that lies between units. The variance of a mean over all k·m observations is then larger than the independent-data formula by the design effect"
                        "\n\n"
                        "    deff = 1 + (m − 1) ρ"
                        "\n\n"
                        "and the effective sample size is k·m / deff. With m = 10 sessions per user and ρ = 0.5, deff = 5.5, so 100 sessions per arm carry about as much information as 18 independent observations. A test that treats the sessions as independent divides by a standard error that is too small by the factor √deff, about 2.35 here, and its false-positive rate climbs far above α: the code below measures 0.4081 instead of 0.05. Analysing one summary per unit, such as each user's mean, or fitting a model that represents the clustering, restores a valid reference distribution."
                    ),
                },
                {
                    "title": "A map from design to test",
                    "body": (
                        "Once the unit and the structure are fixed, the outcome type and the question narrow the choice. The tests in this course cover the common cases:"
                        "\n\n"
                        "- One sample against a fixed value: the one-sample t-test for a mean; the sign test or the Wilcoxon signed-rank test when the mean is a poor summary."
                        "\n"
                        "- Two measurements on each unit: the paired t-test on the differences, or a sign-flip permutation test."
                        "\n"
                        "- Two independent groups with a continuous outcome: Welch's t-test as the default, a permutation test, or the Mann–Whitney test when the question is whether one group's values tend to be larger."
                        "\n"
                        "- More than two independent groups: one-way ANOVA or its Welch version, or Kruskal–Wallis, followed by corrected comparisons."
                        "\n"
                        "- Two categorical variables: the chi-square test of independence, or Fisher's exact test for small tables."
                        "\n"
                        "- Many hypotheses at once: any of these plus a multiplicity correction."
                        "\n\n"
                        "The map is a starting point, not a decision. The same two columns of numbers can call for a paired, an independent or a cluster-level test depending on how they were collected, and that information lives in the study protocol, not in the data file."
                    ),
                },
                {
                    "title": "Checking a choice by simulation",
                    "body": (
                        "When it is unclear whether a test's assumptions hold closely enough, simulate. Write a data-generating model in which H₀ is true but the features that worry you are present (skewness, unequal variances, clustering, ties), run the test on a few thousand simulated datasets and count how often it rejects at level α. A valid test rejects about α of the time, and the Monte Carlo standard error √(α(1 − α)/R) for R datasets says how close is close enough. Step 7 of the build does this systematically and finds, for example, that the pooled t-test rejects 0.2542 of the time when the smaller group has three times the standard deviation of the larger one, while Welch's test rejects 0.0457."
                        "\n\n"
                        "The permutation tests of Step 3 make the link between design and test explicit. To shuffle labels between independent groups, or to flip the signs of paired differences, you must state which rearrangements of the data were equally likely under H₀. If you cannot say what to permute, you have not yet decided what the null hypothesis is."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: sessions or users?",
                "body": (
                    "A product team randomises 40 users, 20 to each arm, and records 10 sessions per user, so each arm has 200 sessions. A t-test on the 200 sessions per arm gives t = 2.5, which against the normal distribution has a two-sided p-value of 0.0124."
                    "\n\n"
                    "Earlier data put the intraclass correlation of session length at ρ = 0.3. The design effect is 1 + (10 − 1) × 0.3 = 3.7, so the 200 sessions per arm carry the information of about 200 / 3.7 = 54.1 independent observations, and the session-level standard error is too small by the factor √3.7 = 1.924. Correcting for it gives t ≈ 2.5 / 1.924 = 1.300, with a two-sided p-value of 0.1937 against the normal distribution, or 0.2015 against a t distribution with 38 degrees of freedom, the right reference when the 40 user means are the units."
                    "\n\n"
                    "The data did not change; only the unit did. Twenty users per arm is the real sample size of this experiment, and the extra sessions mainly make each user's mean more precise. A result that is significant only when sessions are counted as independent is not evidence of an effect."
                ),
            },
            "code": {
                "title": "Sessions versus users as the unit of analysis",
                "source": _CODE_SELECTION,
                "explanation": (
                    "Under H₀ with a user effect (intraclass correlation 0.50, design effect 5.5), a t-test on 100 sessions per arm rejects 0.4081 of the time, eight times the nominal 0.05, because it treats 18.2 effective observations per arm as 100. The same test on the 10 user means per arm rejects 0.0458 (Monte Carlo SE 0.0015), within three standard errors of 0.05; for these normal user means the test is exact, so the gap is simulation noise. Only the unit changed."
                ),
            },
            "practice": [
                "For three studies you know (an A/B test, a survey, a lab experiment), write down the unit that was randomised or sampled, the outcome type and the dependence structure, then name the test from the map that fits.",
                "Change the code so that sessions vary less around each user's level (sd 0.5 instead of 1). Compute the new intraclass correlation and design effect, and predict the false-positive rate of the session-level test before you run it.",
                "In Step 7 of the build notebook, add a scenario to the calibration table in which pairs correlated at ρ = 0.3 are analysed with welch_t, and decide from rejection_rate whether the mistake makes the test conservative or anti-conservative.",
                "In Step 3, explain why permutation_test would be the wrong tool for the before-and-after minutes and which of the two permutation functions matches that design.",
            ],
            "build_step": 3,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "One-sample t",
            "definition": "A one-sample t-test compares a sample mean with a hypothesised value using the t distribution with n minus one degrees of freedom, estimating the standard deviation from the sample.",
            "application": "Checking whether the mean processing time of a service differs from its 200 millisecond service-level target uses a one-sample t-test on a random sample of requests.",
            "pitfall": "Applying a one-sample t-test to a sample selected for being unusually slow produces a p-value about that selection, not about the service's typical performance.",
            "objectives": [
                "Compute a one-sample t statistic, its degrees of freedom and its one- and two-sided p-values by hand, and reproduce them with one_sample_t from Step 1 of the build.",
                "Explain the duality between a two-sided t-test at level α and the 1 − α confidence interval for the mean.",
                "Predict from the skewness of the data in which tail a t-test goes wrong, and confirm the direction by simulation.",
            ],
            "sections": [
                {
                    "title": "Why the statistic follows a t distribution",
                    "body": (
                        "The one-sample statistic standardises the distance between the sample mean and the hypothesised value μ₀ by the estimated standard error:"
                        "\n\n"
                        "    t = (x̄ − μ₀) / (s / √n),   s² = Σ (x_i − x̄)² / (n − 1)"
                        "\n\n"
                        "If σ were known, Z = (x̄ − μ₀) / (σ/√n) would be standard normal under H₀ for normal data. Replacing σ by s adds a second source of randomness. For normal observations (n − 1)s²/σ² follows a chi-square distribution with n − 1 degrees of freedom and is independent of x̄, and the ratio of a standard normal to the square root of an independent chi-square divided by its degrees of freedom is, by definition, Student's t distribution with n − 1 degrees of freedom."
                        "\n\n"
                        "The t distribution has heavier tails than the normal, which pays for the uncertainty in s. Its two-sided 5% critical value is 2.776 with 4 degrees of freedom, 2.228 with 10, 2.042 with 30 and 1.962 with 1,000, approaching the normal's 1.960. With small samples, using 1.96 instead of the t critical value produces intervals that are too narrow and tests that reject too often."
                    ),
                },
                {
                    "title": "Alternatives, p-values and the confidence interval",
                    "body": (
                        "The alternative hypothesis decides which tail counts as extreme. For H₁: μ ≠ μ₀ the p-value is 2 P(T ≥ |t|); for H₁: μ > μ₀ it is P(T ≥ t); for H₁: μ < μ₀ it is P(T ≤ t), where T has n − 1 degrees of freedom. A one-sided test has more power in its direction and none in the other, so it is justified only when an effect in the other direction would lead to the same decision as no effect, and the direction must be fixed before the data are seen."
                        "\n\n"
                        "The two-sided test is the mirror image of the confidence interval"
                        "\n\n"
                        "    x̄ ± t_(1−α/2, n−1) · s / √n"
                        "\n\n"
                        "The test rejects H₀: μ = μ₀ at level α exactly when μ₀ lies outside the 1 − α interval. The interval carries more information: it shows every value of μ that the data do not reject, so it separates a precise estimate close to μ₀ from an imprecise one that happens to cover it. Report the interval with the p-value, and the estimate in the outcome's own units."
                    ),
                },
                {
                    "title": "How skewness bends the t-test",
                    "body": (
                        "The t distribution is exact only for normal data. For other distributions the central limit theorem makes x̄ approximately normal as n grows, but at small n skewness matters, and it matters asymmetrically. In a right-skewed sample, such as waiting times or incomes, a low sample mean usually comes with a low sample standard deviation, because the large values that would raise both are missing. Dividing a negative deviation by a small s produces a very negative t, so the lower tail of the statistic is heavier than the t distribution says and the upper tail is lighter."
                        "\n\n"
                        "The code below measures this for exponential data under H₀. At n = 10 the statistic falls below the lower 2.5% critical value in 0.0967 of samples and above the upper one in only 0.0041. A one-sided test of H₁: μ < μ₀ is therefore anti-conservative and a test of H₁: μ > μ₀ conservative; the two-sided test, which adds the tails, rejects about 0.10 instead of 0.05. Even at n = 100 the tails are 0.0460 and 0.0121. Step 7 of the build reproduces the pattern with your own one_sample_t."
                    ),
                },
                {
                    "title": "When to use something else",
                    "body": (
                        "Three situations call for an alternative to the one-sample t-test. If the outcome is strongly skewed and the mean is still the quantity of interest (a total cost, an expected waiting time), check the t approximation by simulation, as the code below does, and prefer a larger sample. Not every bootstrap helps: for exponential samples of 10, nominal 95% intervals covered the true mean in 0.908 of simulated samples with t, only 0.879 with the simple percentile bootstrap, and 0.946 with the studentised bootstrap-t. If a typical value is the question rather than the mean, the median and the sign test answer it directly: the sign test counts how many observations exceed μ₀ and compares the count with a binomial distribution with p = 0.5, assuming nothing about the shape. The Wilcoxon signed-rank test sits between the two; it uses the ranks of the distances from μ₀ and assumes the distribution is symmetric."
                        "\n\n"
                        "Whatever the test, the hypothesised value must come from outside the data. A target taken from the contract, a regulation or an earlier period is legitimate; a value chosen after looking at the sample makes the p-value meaningless."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a 200 ms service-level target",
                "body": (
                    "Twelve requests sampled at random times took 212, 198, 225, 207, 219, 190, 231, 204, 216, 222, 201 and 213 ms. Their sum is 2,538, so x̄ = 211.50 ms, and the sample standard deviation is s = 11.996 ms."
                    "\n\n"
                    "The standard error is 11.996 / √12 = 3.463 ms, and the statistic for H₀: μ = 200 is t = (211.50 − 200) / 3.463 = 3.3208 with 11 degrees of freedom. The two-sided p-value is 2 P(T₁₁ ≥ 3.3208) = 0.00682. The critical value t(0.975, 11) is 2.201, so the 95% confidence interval is 211.50 ± 2.201 × 3.463 = [203.88, 219.12] ms. It excludes 200, as the p-value below 0.05 requires, and it says more: the mean response time is plausibly between about 4 and 19 ms over the target."
                    "\n\n"
                    "A sign test asks a different question, whether the median exceeds 200 ms: 10 of the 12 times are above 200, and the two-sided binomial p-value is 0.03857. It is larger than the t-test's because it uses only the direction of each value, not its distance from 200."
                ),
            },
            "code": {
                "title": "A one-sample t-test, its interval, a sign test and the tails under skewness",
                "source": _CODE_ONE_SAMPLE,
                "explanation": (
                    "The hand computation reproduces SciPy: t = 3.3208 on 11 degrees of freedom, p = 0.00682, and a 95% interval of [203.88, 219.12] ms. The sign test gives p = 0.03857 from 10 of 12 values above 200. The simulation draws 20,000 exponential samples per size with H₀ true: at n = 10 the lower tail holds 0.0967 of the statistics and the upper tail 0.0041, against 0.025 each; at n = 100 they are 0.0460 and 0.0121, still lopsided."
                ),
            },
            "practice": [
                "Compute by hand the t statistic and two-sided p-value for the values 4.1, 5.3, 4.8, 5.9 and 4.4 against μ₀ = 4.5, then check your numbers with one_sample_t from Step 1 of the build notebook.",
                "Use the duality with the confidence interval to find, without a new test, every target value μ₀ that the twelve response times would not reject at the 5% level.",
                "Change the simulation in the code to lognormal data (rng.lognormal(0, 1, ...), true mean e^0.5) and report the two tail rates at n = 10 and n = 100. Is the distortion larger or smaller than for the exponential?",
                "In Step 7 of the build notebook, compare the rows for 'less' and 'greater' on exponential data and explain in two sentences why the two one-sided tests err in opposite directions.",
            ],
            "build_step": 1,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Independent t",
            "definition": "An independent two-sample t-test compares means from two unrelated groups and comes in pooled and unpooled versions depending on whether equal variances are assumed.",
            "application": "Comparing average order value between a treatment and a control group of different users uses an independent t-test with the group assignment as the exposure.",
            "pitfall": "The pooled version assumes equal variances; when group sizes also differ, it is anti-conservative if the smaller group has the larger variance and conservative if the larger group does.",
            "objectives": [
                "Derive the pooled standard error and degrees of freedom of the two-sample t-test and compute them from summary statistics, as pooled_t in Step 2 of the build does.",
                "State in which direction the pooled test errs when the group sizes and variances differ: anti-conservative when the smaller group has the larger variance, conservative when the larger group has it.",
                "Check the independence of two groups from the design and report the difference in means with its interval.",
            ],
            "sections": [
                {
                    "title": "The pooled standard error",
                    "body": (
                        "For two independent groups with means μ₁ and μ₂, the difference of the sample means has variance"
                        "\n\n"
                        "    Var(x̄₁ − x̄₂) = σ₁²/n₁ + σ₂²/n₂"
                        "\n\n"
                        "because the variances of independent quantities add. If the two variances are equal, σ₁² = σ₂² = σ², this is σ²(1/n₁ + 1/n₂), and both samples estimate the same σ². The pooled estimate weights each sample variance by its degrees of freedom:"
                        "\n\n"
                        "    s_p² = ((n₁ − 1) s₁² + (n₂ − 1) s₂²) / (n₁ + n₂ − 2)"
                        "\n"
                        "    t = (x̄₁ − x̄₂) / (s_p √(1/n₁ + 1/n₂)),   df = n₁ + n₂ − 2"
                        "\n\n"
                        "Under H₀: μ₁ = μ₂, with normal data and equal variances, t follows Student's t distribution with n₁ + n₂ − 2 degrees of freedom exactly. Pooling buys degrees of freedom: with 10 and 40 observations the test uses 48 of them, where a test using only the smaller group's variance would use 9. When the equal-variance assumption holds, that makes the pooled test a little more powerful than Welch's version, which estimates the two variances separately."
                    ),
                },
                {
                    "title": "Which variance dominates, and in which direction the test errs",
                    "body": (
                        "The weights in s_p² are the degrees of freedom, so the pooled variance mostly reflects the larger group. When the variances differ, the error this causes depends on which group is larger."
                        "\n\n"
                        "- If the smaller group has the larger variance, s_p² is close to the small variance of the large group. The term σ₁²/n₁ that dominates the true variance of x̄₁ − x̄₂ is underestimated, the standard error is too small and the test is anti-conservative. In the code below it rejects 0.2566 of the time at α = 0.05 with 10 observations of standard deviation 3 against 40 of standard deviation 1."
                        "\n"
                        "- If the larger group has the larger variance, s_p² is inflated by it, the standard error is too large and the test is conservative: it rejects 0.0016 of the time and loses power against real differences."
                        "\n"
                        "- With equal group sizes the two statistics coincide and the pooled test is nearly unaffected (0.0543 with a threefold difference in standard deviation, 25 per group); with equal variances unequal sizes do no harm (0.0520)."
                        "\n\n"
                        "The danger is the combination of unequal sizes and unequal variances, and its direction is set by which group is more variable."
                    ),
                },
                {
                    "title": "Independence comes from the design",
                    "body": (
                        "The test needs the two groups to be independent samples: no unit appears in both, and the values within each group do not influence one another. Randomised assignment of separate units to the two conditions delivers this directly; the group labels then also define the exposure, so a difference in means estimates the effect of the treatment."
                        "\n\n"
                        "Observational comparisons need more care. Two groups formed by a choice the units made themselves, such as customers who opted into a programme and those who did not, are independent samples but may differ in many ways other than the exposure, so the test answers whether the means differ, not why. Repeated measurements of the same units, members of the same households or users served by the same server break independence within groups; the sample size then overstates the information, as the design-effect calculation in the test-selection lesson shows. When one unit contributes to both groups, the data are paired and belong to a paired analysis."
                    ),
                },
                {
                    "title": "Reporting the comparison",
                    "body": (
                        "A p-value from a two-sample test says how surprising the observed difference would be if the means were equal. A reader also needs to know how large the difference is and how precisely it was estimated, so report three things together: the two group means with their sizes and standard deviations, the difference x̄₁ − x̄₂ in the outcome's units, and its confidence interval"
                        "\n\n"
                        "    (x̄₁ − x̄₂) ± t_(1−α/2, df) · SE"
                        "\n\n"
                        "computed with the same standard error and degrees of freedom as the test, so the two never disagree. Say which version of the test was used, pooled or Welch, and why. When the version changes the conclusion, as it does for the order values in Step 2 of the build (pooled p = 0.00354, Welch p = 0.04861), that disagreement is itself a finding: it means the conclusion depends on the equal-variance assumption, and the group standard deviations (17.62 against 6.58) show that the assumption is doubtful."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: pooled t from summary statistics",
                "body": (
                    "In Step 2 of the build, 12 treated users have mean order value 62.47 and standard deviation 17.62, and 30 control users have mean 51.03 and standard deviation 6.58. The variances are 310.46 and 43.30."
                    "\n\n"
                    "The pooled variance is (11 × 310.46 + 29 × 43.30) / 40 = 116.77, so s_p = 10.806. The standard error of the difference is 10.806 × √(1/12 + 1/30) = 10.806 × 0.3416 = 3.691, and t = (62.47 − 51.03) / 3.691 = 3.10 with 40 degrees of freedom, a two-sided p-value of 0.0035. The 95% interval for the difference is 11.44 ± 2.021 × 3.691 = [3.98, 18.90]."
                    "\n\n"
                    "Now look at the treated group on its own. Its mean has standard error 17.62 / √12 = 5.086, larger than the pooled standard error of the whole difference. The pooled calculation borrowed the small variance of the 30 control users for the 12 treated users, which is exactly the anti-conservative case: the smaller group has the larger variance. Welch's test, in the next lesson, gives a standard error of 5.226 and a p-value of about 0.049 for the same data."
                ),
            },
            "code": {
                "title": "False-positive rates of the pooled and Welch tests in four designs",
                "source": _CODE_INDEPENDENT,
                "explanation": (
                    "Each design simulates 20,000 pairs of samples with equal means. When the smaller group (n = 10) has three times the standard deviation, the pooled test rejects 0.2566 of the time, five times the nominal 0.05; when the larger group has it, only 0.0016. With equal sizes the pooled rate is 0.0543 and with equal variances 0.0520. Welch's test stays between 0.0492 and 0.0532 in all four designs; the Monte Carlo standard error is 0.0015."
                ),
            },
            "practice": [
                "Compute by hand the pooled t statistic for x = 3, 5, 4, 6 and y = 2, 3, 2, 4, 1, then check it with pooled_t from Step 2 of the build notebook and with stats.ttest_ind.",
                "Show algebraically that when n₁ = n₂ the pooled and Welch t statistics are identical, and confirm it with the equal-n line printed in Step 2 of the build notebook.",
                "Run the code with standard deviations 1.5 and 1 instead of 3 and 1. Does the pooled test still err in the same directions, and by how much?",
                "Describe a study in your own field in which the larger group would naturally be the more variable one, and say what the pooled test would do there.",
            ],
            "build_step": 2,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Welch",
            "definition": "Welch's t-test compares two independent means without assuming equal variances, using a standard error that combines each group's variance and a degrees-of-freedom approximation.",
            "application": "When an experiment has unequal allocation or one arm shows much larger variance, Welch's test is the safer default for the treatment effect on a continuous outcome.",
            "pitfall": "Choosing between pooled and Welch by first testing for equal variances with a preliminary test distorts the error rate, so Welch is preferred as the default.",
            "objectives": [
                "Compute Welch's standard error and the Welch–Satterthwaite degrees of freedom, as welch_t in Step 2 of the build does, and explain why the degrees of freedom are not an integer.",
                "Measure by simulation how a preliminary variance test followed by a choice of t-test changes the false-positive rate.",
                "Weigh the small power cost of Welch's test under equal variances against its protection when variances differ.",
            ],
            "sections": [
                {
                    "title": "Separate variances and approximate degrees of freedom",
                    "body": (
                        "Welch's test estimates the variance of x̄₁ − x̄₂ without assuming the two variances are equal:"
                        "\n\n"
                        "    v₁ = s₁²/n₁,   v₂ = s₂²/n₂,   t = (x̄₁ − x̄₂) / √(v₁ + v₂)"
                        "\n\n"
                        "The difficulty is the reference distribution. The estimate v₁ + v₂ is a weighted sum of two independent scaled chi-square variables, which is not itself a scaled chi-square, so t does not have an exact t distribution. Satterthwaite's approximation matches the first two moments of v₁ + v₂ with those of a scaled chi-square and reads off its degrees of freedom:"
                        "\n\n"
                        "    df = (v₁ + v₂)² / (v₁²/(n₁ − 1) + v₂²/(n₂ − 1))"
                        "\n\n"
                        "The result is a real number between min(n₁, n₂) − 1 and n₁ + n₂ − 2. When one group's v term dominates, df approaches that group's n − 1, because the uncertainty of the standard error is essentially the uncertainty of that one variance. When the v terms are equal and n₁ = n₂, df equals n₁ + n₂ − 2 and the test coincides with the pooled one. SciPy's t distribution functions accept the fractional degrees of freedom directly."
                    ),
                },
                {
                    "title": "Why not test the variances first?",
                    "body": (
                        "A tempting procedure runs a variance test such as Levene's first, uses the pooled t-test when it is not significant and Welch's test when it is. The code below shows why that does not fix the problem. With 10 observations of standard deviation 1.5 against 40 of standard deviation 1, Levene's test detects the difference in only 0.276 of samples, so most of the time the procedure falls back on the pooled test, which is anti-conservative here. The two-stage procedure rejects a true H₀ in 0.0961 of samples, better than the pooled test's 0.1206 but nearly twice the 0.0516 of Welch's test used throughout."
                        "\n\n"
                        "The deeper problem is that a variance test has least power exactly where the pooled test is most fragile: small groups of unequal size. The decision also depends on the same data as the main test, so the combined procedure's error rate is not the α of either component. Using Welch's test by default removes the decision and its side effects."
                    ),
                },
                {
                    "title": "The price of Welch when variances are equal",
                    "body": (
                        "If the variances really are equal, Welch's test uses fewer effective degrees of freedom than the pooled test and estimates two variances instead of one, so it can only be less powerful. The size of that loss depends on the design. With equal group sizes the two t statistics are identical and the degrees of freedom are nearly so, and the loss is negligible. With very unequal sizes it can be noticeable: in the code below, with 10 against 40 observations, equal standard deviations and a true difference of 0.8 standard deviations, the pooled test has power 0.5995 and Welch's test 0.5545."
                        "\n\n"
                        "Against that loss stands the protection measured in the previous lesson: false-positive rates of 0.2566 and 0.0016 for the pooled test, against about 0.05 for Welch, when sizes and variances both differ. Equal variances are an assumption one can rarely verify with small groups, and a known small cost in power is usually preferable to an unknown error rate. When equal variances are guaranteed by the measurement process and the groups are very unbalanced, the pooled test can be pre-specified instead."
                    ),
                },
                {
                    "title": "Reporting a Welch analysis",
                    "body": (
                        "Report the difference in means with a confidence interval built from the same ingredients as the test:"
                        "\n\n"
                        "    (x̄₁ − x̄₂) ± t_(1−α/2, df) · √(v₁ + v₂)"
                        "\n\n"
                        "with the Welch–Satterthwaite df, which SciPy's ttest_ind(..., equal_var=False).confidence_interval() also computes. Give the group sizes and standard deviations, so a reader can see how unequal they are, and round the degrees of freedom only when printing them."
                        "\n\n"
                        "Welch's correction addresses unequal variances, not every assumption. It still assumes independent observations, and its t approximation still suffers from skewness in small samples: Step 7 of the build shows that skewed data bend the t statistic's tails whatever the standard error. For very skewed outcomes compare its result with a permutation test that uses Welch's statistic, or with a test on a transformed scale, and report both when they differ. The idea extends beyond two groups: Welch's one-way ANOVA, available as stats.f_oneway(..., equal_var=False), compares several means without a common variance."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: Welch's test on the order values",
                "body": (
                    "Take the same summary statistics as in the pooled example: 12 treated users with mean 62.47 and standard deviation 17.62, 30 control users with mean 51.03 and standard deviation 6.58."
                    "\n\n"
                    "The two variance terms are v₁ = 17.62² / 12 = 25.872 and v₂ = 6.58² / 30 = 1.443. Their sum is 27.315, so the standard error is √27.315 = 5.226 and t = 11.44 / 5.226 = 2.189. For the degrees of freedom, the numerator is 27.315² = 746.12 and the denominator is 25.872² / 11 + 1.443² / 29 = 60.851 + 0.0718, so df = 746.12 / 60.92 = 12.25, close to the 11 degrees of freedom of the treated group alone, whose variance dominates."
                    "\n\n"
                    "With t = 2.189 on 12.25 degrees of freedom the two-sided p-value is 0.0487 (0.04861 from the unrounded data of Step 2). The 95% interval for the difference uses the critical value 2.174: 11.44 ± 2.174 × 5.226 = [0.08, 22.80]. Compare the pooled analysis of the same numbers: p = 0.0035 and an interval of [3.98, 18.90]. Both reject at the 5% level, but Welch's interval is honest about how little 12 variable observations say: the effect could be close to zero."
                ),
            },
            "code": {
                "title": "Pooled, Welch and the two-stage procedure under the null",
                "source": _CODE_WELCH,
                "explanation": (
                    "With equal standard deviations all three procedures reject about 0.05 (0.0471, 0.0494, 0.0479). With 1.5 against 1 in the small group, Levene's test detects the difference in 0.276 of samples and the two-stage procedure rejects 0.0961, between the pooled 0.1206 and Welch's 0.0516. At 2.0 against 1 it still rejects 0.0941. The last line shows the price of Welch with equal variances and 10 against 40 observations: power 0.5545 against the pooled test's 0.5995."
                ),
            },
            "practice": [
                "Compute Welch's degrees of freedom by hand for n₁ = 8, s₁ = 4 and n₂ = 20, s₂ = 1, check the result with welch_t from Step 2 of the build notebook, and explain why it is close to 7.",
                "Answer Question 2 of the build notebook's exercises: calibrate the two-stage procedure with simulate_p_values and rejection_rate in the scenario n = 10, sd = 3 against n = 40, sd = 1.",
                "Change the power comparison in the code to 25 observations per group. How large is Welch's power loss with equal group sizes?",
                "Write the sentence you would put in an analysis plan to justify Welch's test as the default for a two-arm experiment with unequal allocation.",
            ],
            "build_step": 2,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Paired t",
            "definition": "A paired t-test analyses within-pair differences when each observation in one condition has a natural match in the other, removing between-pair variability.",
            "application": "Measuring the same users before and after a feature change and testing the mean within-user difference uses a paired t-test.",
            "pitfall": "Ignoring the pairing and running an independent test discards the matching and usually widens the standard error, making a real effect look weaker.",
            "objectives": [
                "Compute the paired t statistic from the within-pair differences and reproduce it with paired_t from Step 1 of the build.",
                "Derive how the correlation within pairs changes the standard error, and say in which direction an independent analysis errs when that correlation is positive and when it is negative.",
                "Keep the pairing when the differences are far from normal by using a sign-flip permutation test or a signed-rank test.",
            ],
            "sections": [
                {
                    "title": "Differences and the correlation within pairs",
                    "body": (
                        "Write each pair as (a_i, b_i) and its difference as d_i = a_i − b_i. The paired t-test is the one-sample t-test of H₀: μ_d = 0 on the n differences, t = d̄ / (s_d / √n) with n − 1 degrees of freedom. Its advantage comes from the variance of a difference:"
                        "\n\n"
                        "    Var(a − b) = σ_a² + σ_b² − 2 ρ σ_a σ_b"
                        "\n\n"
                        "where ρ is the correlation between the two measurements of a pair. With equal variances σ² this is 2σ²(1 − ρ). Two independent groups of n would give the difference of their means the variance 2σ²/n, without the factor (1 − ρ), so the ratio of the paired to the independent standard error is √(1 − ρ): 0.707 for ρ = 0.5 and 0.316 for ρ = 0.9. Stable differences between units, which are pure noise for the comparison, cancel inside each pair."
                        "\n\n"
                        "Pairing costs degrees of freedom, n − 1 instead of 2n − 2, which matters only when ρ is close to zero. In the code below, with ρ = 0 and 20 pairs, the paired test has power 0.149 and the independent test 0.152; at ρ = 0.5 the paired test's power is 0.247 against 0.081."
                    ),
                },
                {
                    "title": "What makes a good pair",
                    "body": (
                        "Pairs come from the design: the same unit measured twice, matched patients, twins, the two eyes of one person, two halves of one sample. The pairing must be fixed before the outcomes are seen; matching units afterwards by their outcome values manufactures the correlation the test relies on."
                        "\n\n"
                        "Within a pair the two conditions should differ only in the factor under study. In a crossover design, randomising which condition comes first protects against period effects. A before-and-after comparison has no such protection: the paired test measures change over time, and a seasonal pattern, a product update elsewhere or regression towards the mean can produce that change without any effect of the intervention. Measuring a control group at the same two times and comparing the two groups' changes is the usual remedy."
                        "\n\n"
                        "When one member of a pair is missing, the pair contributes nothing to the paired test. Dropping incomplete pairs is harmless only if the missingness is unrelated to the outcome, so report how many pairs were lost and why."
                    ),
                },
                {
                    "title": "Ignoring the pairing errs in both directions",
                    "body": (
                        "Analysing paired data with an independent two-sample test uses the wrong variance, and the direction of the error depends on the sign of ρ."
                        "\n\n"
                        "- With positively correlated pairs, the usual case, the independent test's standard error contains the between-unit variation that pairing would cancel, so it is too large. Under H₀ the test is conservative: Step 7 of the build measures a false-positive rate of 0.0010 for Welch's test on pairs with ρ = 0.7. Under an alternative it loses most of its power: 0.009 against the paired test's 0.814 at ρ = 0.9 in the code below."
                        "\n"
                        "- With negatively correlated pairs, as when two conditions compete for a fixed budget of time or attention, the true variance of a difference is larger than the independent formula assumes. The independent test's standard error is too small and the test is anti-conservative: 0.1145 at ρ = −0.5 in Step 7."
                        "\n\n"
                        "The paired test is calibrated in both situations (0.0517 at ρ = 0.7 in Step 7), because it estimates the variance of the differences directly instead of assuming a value for ρ."
                    ),
                },
                {
                    "title": "When the differences are not normal",
                    "body": (
                        "The paired t-test assumes that the differences, not the raw measurements, are roughly normal. The raw values may be as skewed as they like, provided their differences are well behaved. When the differences themselves are skewed or contain extreme values, two alternatives keep the pairing."
                        "\n\n"
                        "The sign-flip permutation test of Step 3 uses the symmetry that H₀ implies: if the treatment does nothing, each difference was as likely to have one sign as the other, so the 2ⁿ sign patterns generate the exact null distribution of the mean difference. With ten pairs the smallest attainable two-sided p-value is 2/1024 ≈ 0.002, a reminder that small samples cannot produce tiny p-values without a parametric model."
                        "\n\n"
                        "The Wilcoxon signed-rank test ranks the absolute differences and sums the ranks of the positive ones. It assumes the differences are symmetric about their centre and resists outliers. The sign test, which only counts positive differences, assumes the least and has the least power."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: minutes of use before and after a redesign",
                "body": (
                    "Ten users' weekly minutes before and after a redesign give the differences 4, 2, 3, −1, 6, 4, 2, 5, 2 and 6. Their sum is 33, so d̄ = 3.3 minutes, and their standard deviation is 2.163. The standard error is 2.163 / √10 = 0.684, so t = 3.3 / 0.684 = 4.825 with 9 degrees of freedom, and the two-sided p-value is 0.00094. The 95% interval for the mean change is 3.3 ± 2.262 × 0.684 = [1.75, 4.85] minutes."
                    "\n\n"
                    "Treat the same numbers as two independent groups instead. Before, the mean is 48.1 with standard deviation 8.875; after, 51.4 with 8.934. The standard error of the difference is √(8.875²/10 + 8.934²/10) = 3.982, so t = 0.829 and p = 0.4181. The difference of 3.3 minutes is the same in both analyses; the standard error is almost six times larger in the second, because users differ from one another far more than they change. Before and after correlate at ρ = 0.9705, and √(1 − 0.9705) = 0.172 matches the ratio of the two standard errors, 0.684 / 3.982 = 0.172."
                    "\n\n"
                    "What the paired test cannot show is the cause: without a control group, the redesign is only one explanation of the change."
                ),
            },
            "code": {
                "title": "The paired test, the independent mistake and power by correlation",
                "source": _CODE_PAIRED,
                "explanation": (
                    "The first lines reproduce the worked example: mean difference 3.30, standard deviation of the differences 2.163, correlation 0.971, and p = 0.00094 for the paired test against 0.4181 for the independent analysis. The simulation runs 10,000 studies of 20 pairs with a true difference of 0.3. At ρ = 0 the paired test is marginally weaker (power 0.149 against 0.152); at ρ = 0.5 it reaches 0.247 against 0.081, and at ρ = 0.9 0.814 against 0.009, in line with the standard-error ratios 0.707 and 0.316."
                ),
            },
            "practice": [
                "Run paired_t from Step 1 of the build notebook on the before and after minutes with alternative='greater' and explain why the p-value is exactly half of the two-sided one.",
                "In Step 3 of the build notebook, compare sign_flip_test on the same differences with the paired t-test, and explain why the sign-flip p-value can never fall below 2/1024 with ten pairs.",
                "Change rho in the code to −0.5 and report the power of both tests. Explain the result with the variance formula of the first section.",
                "Design a before-and-after study of the redesign that includes a control group, and write down the test you would run on the two groups' changes.",
            ],
            "build_step": 1,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Chi-square",
            "definition": "A chi-square test of independence compares observed cell counts in a contingency table with counts expected under no association between the row and column variables.",
            "application": "Testing whether churn category is associated with acquisition channel uses a contingency table and a chi-square test, provided expected counts are adequate.",
            "pitfall": "Applying chi-square to a table with small expected counts or to repeated measures on the same units violates its assumptions and can produce misleading p-values.",
            "objectives": [
                "Compute expected counts, Pearson's X² and its degrees of freedom by hand and with expected_counts and chi_square_independence from Step 4 of the build.",
                "Judge when the chi-square approximation is adequate, and choose between Pearson's test, Yates' correction and Fisher's exact test for a small table.",
                "Describe an association through conditional rates, Pearson residuals and Cramér's V rather than through the p-value alone.",
            ],
            "sections": [
                {
                    "title": "Expected counts and the statistic",
                    "body": (
                        "Independence of a row variable and a column variable means P(row i and column j) = P(row i) × P(column j). Estimating each probability by its observed share, R_i/N and C_j/N, gives the expected count"
                        "\n\n"
                        "    E_ij = N × (R_i/N) × (C_j/N) = R_i × C_j / N"
                        "\n\n"
                        "Pearson's statistic measures the distance between the observed table and that expectation:"
                        "\n\n"
                        "    X² = Σ_ij (O_ij − E_ij)² / E_ij"
                        "\n\n"
                        "For large expected counts each standardised gap (O − E)/√E is approximately normal, and X² approximately follows a chi-square distribution. Its degrees of freedom count the cells that are free once the margins are fixed: in an r × c table the last cell of every row and of every column is determined by the totals, which leaves (r − 1)(c − 1) free cells, so a 4 × 2 table has 3. The p-value is the upper tail of the distribution, because any departure from independence increases X²."
                    ),
                },
                {
                    "title": "One statistic, three designs",
                    "body": (
                        "The same formula appears in three designs, and the design decides what a rejection means. In a test of independence one sample of N units is classified by two variables, and both sets of margins are random. In a test of homogeneity several groups are sampled separately, such as customers from four acquisition channels, and the question is whether the outcome has the same distribution in every group; the row totals are fixed by design. The arithmetic and the p-value are identical, but the conclusion is about equal churn rates across channels rather than about an association. In a goodness-of-fit test one categorical variable is compared with specified proportions p_i, with E_i = N p_i and k − 1 degrees of freedom when the p_i are fixed in advance, one fewer for each parameter estimated from the data."
                        "\n\n"
                        "Every version needs each unit counted exactly once and the units independent of one another. Paired categorical data, such as the same customers' choices before and after a change, need McNemar's test, which uses only the pairs that switched category."
                    ),
                },
                {
                    "title": "Small expected counts",
                    "body": (
                        "The chi-square distribution approximates the discrete distribution of X², and the approximation weakens when expected counts are small. The usual rule asks for every expected count to be at least 5. For small 2 × 2 tables there are three common choices:"
                        "\n\n"
                        "- Pearson's uncorrected test, compared with the chi-square distribution."
                        "\n"
                        "- Yates' continuity correction, which subtracts 0.5 from each |O − E| before squaring; SciPy's chi2_contingency applies it to 2 × 2 tables by default."
                        "\n"
                        "- Fisher's exact test, which conditions on both margins and computes the probability of every possible table from the hypergeometric distribution."
                        "\n\n"
                        "The code below simulates 2,000 pairs of groups of 12 with the same true rate, 0.3. In 0.842 of the tables some expected count is below 5, yet Pearson's test rejects 0.0420 of the time. Yates' correction and Fisher's test both reject only 0.0140. The exact test never exceeds its level, but conditioning on both margins leaves few possible tables, so it is conservative and loses power. For larger sparse tables, a permutation p-value that shuffles one variable is a general alternative."
                    ),
                },
                {
                    "title": "Describing the association",
                    "body": (
                        "A significant X² says only that the table is unlikely under independence. Three summaries say what the association is. The conditional rates, such as the churn rate in each channel, answer the practical question directly. The Pearson residuals (O_ij − E_ij)/√E_ij show which cells drive the statistic, since X² is the sum of their squares; residuals beyond about ±2 mark cells that depart clearly from independence. Cramér's V,"
                        "\n\n"
                        "    V = √(X² / (N (k − 1))),   k = min(r, c)"
                        "\n\n"
                        "rescales X² to the range from 0 to 1, so it does not grow with the sample size as the statistic does."
                        "\n\n"
                        "Large samples make small departures significant: multiplying every count by 10 multiplies X² by 10 and leaves V unchanged. For a 2 × 2 table the most useful effect sizes are the risk difference and the risk or odds ratio with confidence intervals, which Step 6 of the build computes."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: churn by acquisition channel",
                "body": (
                    "Of 550 customers, 110 churned within 90 days: 30 of 200 acquired through search, 45 of 150 through social media, 12 of 100 through referrals and 23 of 100 through email. Under independence every channel shows the overall churn rate, 110 / 550 = 20%, so the expected churn counts are 40, 30, 20 and 20 and the expected retained counts 160, 120, 80 and 80."
                    "\n\n"
                    "Social media contributes (45 − 30)² / 30 = 7.5 from its churned cell and (105 − 120)² / 120 = 1.875 from its retained cell. Referral contributes (12 − 20)² / 20 = 3.2 and 0.8, search 2.5 and 0.625, and email 0.45 and 0.1125. The total is X² = 17.0625 with (4 − 1)(2 − 1) = 3 degrees of freedom, and the p-value is 0.000686."
                    "\n\n"
                    "Cramér's V is √(17.0625 / (550 × 1)) = 0.176, far from its maximum of 1. The association is clear but modest, and the useful finding is in the rates: 30% of the social-media customers churned against 12% of the referred ones. Social media's churned cell alone supplies 7.5 of the 17.06."
                ),
            },
            "code": {
                "title": "Pearson, Yates and Fisher on small tables",
                "source": _CODE_CHI_SQUARE,
                "explanation": (
                    "The first line reproduces the churn test: X² = 17.0625 on 3 degrees of freedom, p = 0.000686, smallest expected count 20.0. The simulation draws 2,000 pairs of groups of 12 with a true rate of 0.3 in both. In 0.842 of the tables an expected count falls below 5, yet Pearson's test rejects 0.0420 of the time, close to 0.05. Yates' correction and Fisher's exact test both reject 0.0140: safely below 0.05, and correspondingly short of power."
                ),
            },
            "practice": [
                "Compute the expected counts and X² for the table [[20, 30], [25, 25]] by hand, then check them with expected_counts and chi_square_independence from Step 4 of the build notebook.",
                "Multiply every count of the churn table by 3 and recompute X², its p-value and Cramér's V with cramers_v from Step 6 of the build notebook. Which numbers change, and by how much?",
                "Run stats.chi2_contingency on the small table [[3, 9], [8, 2]] with and without correction and compare with stats.fisher_exact, as Step 4 does. Which result would you report, and why?",
                "Describe a dataset in which a chi-square test would be invalid because the same units appear in several cells, and name the test you would use instead.",
            ],
            "build_step": 4,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "ANOVA",
            "definition": "Analysis of variance tests whether several group means differ by comparing between-group variation with within-group variation under a common-variance assumption.",
            "application": "Comparing satisfaction across four service tiers uses one-way ANOVA, and a significant result then requires a planned or corrected post-hoc comparison to locate the differences.",
            "pitfall": "Running several pairwise t-tests instead of ANOVA inflates the false-positive rate, and a significant F test does not by itself say which groups differ.",
            "objectives": [
                "Split the total variation into between- and within-group sums of squares and compute the F statistic, as one_way_anova in the exercises of the build does.",
                "Explain why six unadjusted pairwise tests among four groups give a family-wise error rate near 0.21, and follow a significant F with a planned or corrected comparison.",
                "Choose between classical ANOVA, Welch's ANOVA and Kruskal–Wallis from the group sizes, the variances and the outcome type.",
            ],
            "sections": [
                {
                    "title": "Between and within",
                    "body": (
                        "With k groups, n_g observations in group g, group means x̄_g and grand mean x̄, the total sum of squares splits exactly into two parts:"
                        "\n\n"
                        "    Σ_g Σ_i (x_gi − x̄)² = Σ_g n_g (x̄_g − x̄)² + Σ_g Σ_i (x_gi − x̄_g)²"
                        "\n"
                        "    SS_T = SS_B + SS_W"
                        "\n\n"
                        "The between-group part has k − 1 degrees of freedom and the within-group part N − k. Each divided by its degrees of freedom is a mean square, and"
                        "\n\n"
                        "    F = (SS_B / (k − 1)) / (SS_W / (N − k))"
                        "\n\n"
                        "Under H₀ (equal means, a common variance, independent normal errors) both mean squares estimate the error variance σ², so F is near 1; differences between the means inflate only the numerator. F then follows an F distribution with k − 1 and N − k degrees of freedom, and the p-value is its upper tail. With two groups F is the square of the pooled t statistic, so ANOVA inherits the pooled test's strengths and its sensitivity to unequal variances. The share of the variation that lies between groups, η² = SS_B / SS_T, is a simple effect size."
                    ),
                },
                {
                    "title": "Why one test comes first",
                    "body": (
                        "Four groups have six pairs. If each pair is tested at α = 0.05 when all four means are equal, the chance that at least one test rejects is far above 0.05. It is below the 1 − 0.95⁶ = 0.265 that six independent tests would give, because the comparisons share groups, but the code below still measures 0.2115. ANOVA tests the single hypothesis that all means are equal at level α and rejected 0.0483 of the same simulated studies."
                        "\n\n"
                        "A significant F says only that some contrast among the means is not zero. It can even be significant while no pairwise comparison is, because the strongest contrast may set one group against the average of the others. Conversely, a non-significant F next to a significant unadjusted pair is not a licence to report the pair. In the exercises of the build, F has p = 0.05285 while the best of six pairwise tests has p = 0.0138, which becomes 0.0825 after Holm's correction: that comparison was selected from six."
                    ),
                },
                {
                    "title": "Following up a significant F",
                    "body": (
                        "Three follow-ups keep the error rate under control."
                        "\n\n"
                        "1. Planned contrasts, fixed before the data are seen, such as the premium tier against the average of the others, are tested directly. A few genuinely planned contrasts need no further correction."
                        "\n"
                        "2. Tukey's honestly significant difference procedure compares every pair while controlling the family-wise error rate, using the distribution of the largest standardised difference among the k means. SciPy provides it as stats.tukey_hsd."
                        "\n"
                        "3. Pairwise t-tests with a Holm or Bonferroni correction are simple and valid for any set of comparisons. For all pairs of equal-sized groups, Bonferroni is more conservative than Tukey."
                        "\n\n"
                        "Report the group means with their intervals, the F test with both degrees of freedom, an effect size and the corrected comparisons together. In the worked example below, Tukey's adjusted p-values are 0.0158 for A against B, 0.0008 for B against C and 0.1402 for A against C, so two of the three differences hold up after accounting for three comparisons."
                    ),
                },
                {
                    "title": "When the assumptions fail",
                    "body": (
                        "Classical ANOVA shares the pooled t-test's weakness: with unequal group sizes and unequal variances, its F test is anti-conservative when the smaller groups are the more variable ones and conservative in the opposite case. Welch's ANOVA, available as stats.f_oneway(..., equal_var=False), weights each group by n_g / s_g² and uses approximate degrees of freedom, as Welch's t-test does, and is the safer default when group sizes differ."
                        "\n\n"
                        "For ordinal outcomes or heavy tails, the Kruskal–Wallis test applies the same idea to ranks and, for two groups, is equivalent to a two-sided Mann–Whitney test; like Mann–Whitney it asks whether the distributions differ, not specifically the means."
                        "\n\n"
                        "Independence remains essential. When the same units are measured under every condition, for example each customer rating every tier, the groups are not independent and the analysis needs a repeated-measures ANOVA or a mixed model. The normality assumption concerns the deviations within groups, x_gi − x̄_g, which can be pooled and inspected together."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: ANOVA by hand",
                "body": (
                    "Three groups of four: A = 6, 8, 7, 9; B = 5, 6, 4, 5; C = 8, 9, 10, 9. The group means are 7.5, 5.0 and 9.0, and the grand mean of the twelve values is 7.1667."
                    "\n\n"
                    "The between-group sum of squares is 4 × [(7.5 − 7.1667)² + (5.0 − 7.1667)² + (9.0 − 7.1667)²] = 32.667. Within the groups, A contributes 1.5² + 0.5² + 0.5² + 1.5² = 5, B contributes 0 + 1 + 1 + 0 = 2 and C contributes 1 + 0 + 1 + 0 = 2, so SS_W = 9. The total sum of squares, 41.667, is their sum."
                    "\n\n"
                    "The mean squares are 32.667 / 2 = 16.333 and 9 / 9 = 1.000, so F = 16.333 with 2 and 9 degrees of freedom and a p-value of 0.0010. The groups account for η² = 32.667 / 41.667 = 0.784 of the variation. Tukey's procedure then locates the differences: B differs from A (adjusted p 0.0158) and from C (0.0008), while A and C, 1.5 apart, are not significantly different (0.1402)."
                ),
            },
            "code": {
                "title": "Pairwise tests against one F test when all means are equal",
                "source": _CODE_ANOVA,
                "explanation": (
                    "With four groups of 25 and equal means, each pairwise t-test rejects 0.0525 of the time, but 0.2115 of the 4,000 studies contain at least one significant pair. ANOVA rejects 0.0483 of them, and requiring a pair to pass the Bonferroni threshold 0.05/6 gives 0.0393. In the first simulated study F = 0.7516 with p = 0.5241, identical to SciPy's f_oneway, and Tukey's smallest adjusted p-value is 0.5268."
                ),
            },
            "practice": [
                "Write one_way_anova in the exercises of the build notebook and confirm that with two groups F equals the square of the statistic from pooled_t.",
                "In the build notebook's ANOVA exercise, apply benjamini_hochberg instead of holm to the six pairwise p-values. Does any comparison survive at q = 0.05?",
                "Change the code to five groups. How many pairs are there, and what family-wise error rate do unadjusted pairwise tests reach?",
                "Compute η² for the four service tiers in the exercises of the build notebook and decide whether the differences between tiers would matter to the business.",
            ],
            "build_step": 9,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Non-parametric tests",
            "definition": "Non-parametric tests such as Mann-Whitney, Wilcoxon signed-rank and Kruskal-Wallis base inference on ranks or signs rather than on the raw values' normal distribution.",
            "application": "Ordinal survey ratings or heavily skewed durations are often analysed with rank-based tests, with the result reported as a shift in distribution rather than a difference in means.",
            "pitfall": "Mann-Whitney tests a stochastic shift in distributions, not equality of medians in general, so describing every significant result as a median difference misstates the test.",
            "objectives": [
                "Rank a sample with ties and compute the Mann–Whitney U statistic and its probability-of-superiority reading, as average_ranks and mann_whitney_u in Step 5 of the build do.",
                "State the null hypothesis of the Mann–Whitney test precisely and show by simulation that it rejects when two distributions with equal medians have different shapes.",
                "Choose among the signed-rank, Mann–Whitney and Kruskal–Wallis tests by design, and weigh their power against the t-test's.",
            ],
            "sections": [
                {
                    "title": "Ranks and what they keep",
                    "body": (
                        "Replacing values by their ranks keeps only their order, with three consequences. The test is unchanged by any increasing transformation of the outcome: minutes and log-minutes give the same ranks and the same p-value. A single extreme value cannot dominate: in the worked example below, changing the largest value from 31 to 310 leaves the ranks and the p-value unchanged, while Welch's p-value moves from 0.622 to 0.432. And ordinal outcomes such as ratings from 1 to 5, whose spacing means nothing, can be analysed without pretending it does."
                        "\n\n"
                        "For two groups the Mann–Whitney statistic counts the pairs (x_i, y_j) with x_i > y_j, ties counting one half:"
                        "\n\n"
                        "    U₁ = R₁ − n₁(n₁ + 1)/2,   0 ≤ U₁ ≤ n₁ n₂"
                        "\n\n"
                        "where R₁ is the sum of the x ranks in the pooled sample. U₁ / (n₁ n₂) estimates P(X > Y) + ½ P(X = Y), the probability that a random member of the first group exceeds a random member of the second, which is a readable effect size. Under H₀ the x ranks are a random subset of 1, …, n, which gives U₁ an exact null distribution and, for larger samples, the normal approximation of Step 5."
                    ),
                },
                {
                    "title": "The family of rank tests",
                    "body": (
                        "Rank tests mirror the parametric tests by design:"
                        "\n\n"
                        "- The Wilcoxon signed-rank test replaces the one-sample or paired t-test. It ranks the absolute differences, sums the ranks of the positive ones and compares the sum with its distribution under H₀, which says the differences are symmetric about zero."
                        "\n"
                        "- The Mann–Whitney test, also called the Wilcoxon rank-sum test, replaces the two-sample t-test for independent groups."
                        "\n"
                        "- The Kruskal–Wallis test replaces one-way ANOVA: it builds a between-group statistic from the mean ranks of k groups and refers it to a chi-square distribution with k − 1 degrees of freedom."
                        "\n"
                        "- The sign test only counts positive and negative differences; it assumes the least and uses the least information."
                        "\n\n"
                        "Ties need care. Average ranks handle them but reduce the null variance of the statistic, which is why Step 5 includes the tie correction Σ(t³ − t). With many ties, as with five-point ratings, leaving it out makes the p-value too large. Exact small-sample p-values assume no ties, and SciPy chooses between its exact and asymptotic methods automatically unless the method argument is given."
                    ),
                },
                {
                    "title": "What the Mann–Whitney test tests",
                    "body": (
                        "The null hypothesis of the Mann–Whitney test is that both samples come from the same distribution. The statistic responds to departures in which P(X > Y) differs from one half, so a rejection supports the statement that values in one group tend to be larger. It becomes a test of medians only under an extra assumption: that the two distributions have the same shape and differ by a shift."
                        "\n\n"
                        "The code below shows both sides of this. A normal distribution and an exponential distribution shifted to have median 0 have equal medians, but P(A > B) = 0.442, and with 200 observations per group the test rejects in 0.502 of the studies. It correctly detects the difference in shape; describing the result as a median difference would be wrong. Conversely, two symmetric distributions with the same centre and standard deviations 3 and 1 have P(A > B) = 0.5 exactly, yet with 10 against 40 observations the test rejects 0.1323 of the time. Its null distribution assumes identical spreads, and like the pooled t-test it becomes anti-conservative when the smaller group is the more variable one."
                    ),
                },
                {
                    "title": "What ranks cost and what they gain",
                    "body": (
                        "Ranks discard the distances between values, which costs little when the data are normal: the large-sample efficiency of the Mann–Whitney test relative to the t-test is 3/π ≈ 0.955 for normal data, so it needs roughly 5% more observations for the same power. For heavy-tailed or skewed data ranks can be far more efficient, because the extreme values that inflate the t-test's standard deviation get no special weight. Step 8 of the build measures this for lognormal outcomes multiplied by 1.5: with 80 per group, Welch's t-test has power 0.532, Mann–Whitney 0.707 and Welch's test on the logarithms 0.715."
                        "\n\n"
                        "Two cautions follow. Rank tests answer a different question from the t-test, so choose by the question (is the mean different, or do the values tend to be larger?) before choosing by power. And a rank test does not repair a broken design: clustered or paired observations need rank methods built for that structure, such as the signed-rank test for pairs."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: ranking seven resolution times",
                "body": (
                    "Three tickets under a new process took 12, 31 and 15 minutes; four under the old one took 9, 14, 22 and 18. Pooled and sorted, the values 9, 12, 14, 15, 18, 22 and 31 get ranks 1 to 7, so the new tickets have ranks 2, 7 and 4 and the rank sum R₁ = 13. Then U₁ = 13 − 3 × 4 / 2 = 7."
                    "\n\n"
                    "Counting pairs directly gives the same answer: 12 exceeds 9 (1 pair), 31 exceeds all four old values (4) and 15 exceeds 9 and 14 (2), so 7 of the 3 × 4 = 12 pairs. The estimated probability that a new ticket takes longer than an old one is 7 / 12 = 0.583. Under H₀ every choice of 3 ranks out of 7 is equally likely, 35 choices in all, and the exact two-sided p-value is 0.857: seven tickets say almost nothing."
                    "\n\n"
                    "Now suppose the 31 had been typed as 310. The ranks, U₁ and the exact p-value do not change. Welch's t-test does: the new group's mean jumps from 19.33 to 112.33 minutes and its p-value moves from 0.622 to 0.432, driven entirely by one value."
                ),
            },
            "code": {
                "title": "Ranks by hand, and what the Mann–Whitney test detects",
                "source": _CODE_RANK,
                "explanation": (
                    "The first line reproduces the worked example: ranks 2, 7 and 4 for the new tickets, U₁ = 7.0, an estimated P(X > Y) of 0.583 and an exact p-value of 0.8571. With equal medians but different shapes, P(A > B) = 0.442 and the test rejects in 0.502 of 2,000 studies with 200 per group. With equal centres, so P(A > B) = 0.5, but standard deviations 3 (n = 10) and 1 (n = 40), it rejects 0.1323 of the time instead of 0.05."
                ),
            },
            "practice": [
                "Rank the values 3, 1, 4, 1, 5, 9, 2, 6 by hand with average ranks for the tie, then check your answer with average_ranks from Step 5 of the build notebook.",
                "Use mann_whitney_u from Step 5 on the satisfaction ratings and turn U₁ into one sentence a product manager can read, without the word median.",
                "Answer Question 5 of the build notebook's exercises with the code of this lesson: which hypothesis did the test reject when the medians were equal?",
                "Change the last simulation in the code to two groups of 25. Does the rank test's false-positive rate come back to 0.05 when the spreads differ but the sizes are equal?",
            ],
            "build_step": 5,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "Equivalence testing",
            "definition": "Equivalence testing reverses the usual null by testing whether the effect lies outside a pre-specified equivalence margin, using two one-sided tests or a confidence interval.",
            "application": "Demonstrating that a cheaper supplier's parts are equivalent to the incumbent's within a stated tolerance requires an equivalence test, not a non-significant difference test.",
            "pitfall": "Concluding equivalence from a non-significant superiority test is invalid, because a small sample can fail to detect a difference that is large enough to matter.",
            "objectives": [
                "State the null and alternative hypotheses of an equivalence test and carry out the two one-sided tests, as tost in the exercises of the build does.",
                "Show that TOST at level α declares equivalence exactly when the 1 − 2α confidence interval lies inside the margin.",
                "Estimate by simulation how many observations an equivalence study needs, with the simulation tools of Steps 7 and 8 of the build.",
            ],
            "sections": [
                {
                    "title": "Hypotheses with the burden reversed",
                    "body": (
                        "An ordinary test takes \"no difference\" as H₀ and can only fail to reject it. An equivalence test puts the burden on the claim of similarity. With a margin Δ > 0 fixed in advance and δ = μ₁ − μ₂,"
                        "\n\n"
                        "    H₀: δ ≤ −Δ or δ ≥ Δ    against    H₁: −Δ < δ < Δ"
                        "\n\n"
                        "The null hypothesis is a union of two one-sided hypotheses, and it is rejected only when both are. The two one-sided tests (TOST) use Welch's standard error SE and degrees of freedom, with d = x̄₁ − x̄₂:"
                        "\n\n"
                        "    t_L = (d + Δ) / SE,   p_L = P(T ≥ t_L)"
                        "\n"
                        "    t_U = (d − Δ) / SE,   p_U = P(T ≤ t_U)"
                        "\n\n"
                        "and p_TOST = max(p_L, p_U). No multiplicity correction is needed: because both tests must reject, the error rate is at most α at every point of H₀. TOST at level α declares equivalence exactly when the 1 − 2α confidence interval for δ lies inside (−Δ, Δ). For α = 0.05 that is the 90% interval, not the 95% one, which is a frequent source of confusion in reports."
                    ),
                },
                {
                    "title": "Choosing the margin",
                    "body": (
                        "The margin is a statement about practical importance, not about statistics, and it must be fixed before the data are seen. It answers one question: what is the largest difference that would not change any decision? For machined parts it may come from the tolerance in a specification, for a cheaper medicine from clinical judgement, for a website change from the smallest revenue difference worth acting on. Pharmaceutical bioequivalence is the best-known codified case: regulators commonly require the 90% interval for the ratio of geometric mean exposures to lie within 0.80 to 1.25, a margin of ±0.223 on the log scale."
                        "\n\n"
                        "A margin chosen after seeing the data, or widened until the interval fits, makes the conclusion meaningless. So does a margin so wide that every plausible difference counts as equivalent. Record the margin and its justification in the analysis plan, and report the interval itself, so that a reader who would choose a different margin can still draw a conclusion."
                    ),
                },
                {
                    "title": "Equivalence needs precision",
                    "body": (
                        "To conclude equivalence the whole 1 − 2α interval must fit inside a band of width 2Δ. Its half-width is roughly 1.65 × SE for α = 0.05 and large samples, and larger for small ones, so when SE exceeds about Δ / 1.65 equivalence cannot be shown whatever the data say. In the build's supplier exercise, with a standard deviation of 0.04 mm and a margin of 0.02 mm, TOST declares two truly identical suppliers equivalent in 0.000 of 1,000 studies with 8 parts each, 0.199 with 30, 0.723 with 60 and 0.976 with 120. The code below shows the same pattern for a standard deviation of 0.03 mm and adds a true difference of 0.01 mm, half the margin, for which even 100 parts per supplier give a probability of only 0.767."
                        "\n\n"
                        "Compare that with a difference study. With a standard deviation of 0.04 mm, detecting a difference of 0.02 mm with 80% power needs 64 parts per group (d = 0.5). TOST with the same margin needed about 70 per group for 80% power in a simulation when the true difference was zero, and about 90 when it was 0.005 mm. Plan an equivalence study with a power calculation for TOST itself, using the tools of Steps 7 and 8, at the true difference you expect rather than at exactly zero."
                    ),
                },
                {
                    "title": "Non-inferiority and the other one-sided questions",
                    "body": (
                        "Often only one direction matters: a cheaper supplier is acceptable if its parts are not worse by more than Δ, and better parts are welcome. A non-inferiority test keeps one of the two one-sided tests,"
                        "\n\n"
                        "    H₀: δ ≤ −Δ   against   H₁: δ > −Δ"
                        "\n\n"
                        "with the sign of δ chosen so that negative means worse, and it is equivalent to checking that the lower limit of a one-sided 1 − α interval lies above −Δ. A superiority test is the ordinary one-sided test with a margin of zero."
                        "\n\n"
                        "The three framings answer different questions from the same data, so the framing belongs in the plan. Switching after seeing the data, for example from superiority to non-inferiority when the superiority test fails, overstates the result; it is legitimate only when the plan fixed the order of the tests in advance. And the burden of each framing differs: non-inferiority is easier to show than equivalence, which needs both limits inside the margin."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: equivalence from summary statistics",
                "body": (
                    "A cheaper supplier's parts are compared with the incumbent's: 50 parts each, a difference in mean diameter of d = 0.004 mm, a standard deviation of 0.03 mm in both groups and a margin of Δ = 0.02 mm. The standard error is 0.03 × √(2/50) = 0.0060 mm, and with equal variances and sizes Welch's degrees of freedom are 98."
                    "\n\n"
                    "The lower test gives t_L = (0.004 + 0.02) / 0.006 = 4.000 and p_L = 0.000061; the upper test gives t_U = (0.004 − 0.02) / 0.006 = −2.667 and p_U = 0.00448. So p_TOST = 0.00448, and equivalence is declared at α = 0.05. Equivalently, the 90% interval 0.004 ± 1.6606 × 0.006 = [−0.0060, 0.0140] mm lies inside (−0.02, 0.02)."
                    "\n\n"
                    "The ordinary difference test on the same numbers gives p = 0.5066. That value alone says nothing about equivalence: the evidence lies in the narrow interval and its position inside the margin. Had the standard error been 0.0125 mm instead, the 90% interval would have had a half-width of about 0.021 mm, wider than the margin, and no observed difference could have shown equivalence."
                ),
            },
            "code": {
                "title": "TOST with SciPy, and its power by sample size",
                "source": _CODE_EQUIVALENCE,
                "explanation": (
                    "Two simulated suppliers with 50 parts each differ by +0.0004 mm, with a 90% interval of [−0.0097, +0.0105] inside ±0.02 mm, so TOST gives p = 0.0009 while the ordinary test gives p = 0.949. With a true difference of zero, TOST declares equivalence with probability 0.025 at n = 10, 0.635 at 30, 0.952 at 60 and 0.999 at 100. With a true difference of 0.01 mm the same sizes give 0.020, 0.345, 0.574 and 0.767."
                ),
            },
            "practice": [
                "Write tost in the exercises of the build notebook and check that p_tost ≤ 0.05 exactly when the printed 90% interval lies inside ±0.02 mm, for both the 60-part and the 8-part samples.",
                "Use power_curve from Step 8 of the build notebook with lambda x, y: tost(x, y, 0.02) and a sampler with standard deviation 0.04 and a true difference of 0.005 mm, and find the smallest n per supplier that gives 80% power.",
                "Rewrite the supplier comparison as a non-inferiority test in which only larger diameters are a problem, and compute its p-value for the 60-part samples of the build notebook.",
                "A colleague writes: \"no significant difference (p = 0.67), so the processes are equivalent\". Write a two-sentence reply that explains what is needed instead.",
            ],
            "build_step": 8,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Effect sizes",
            "definition": "An effect size quantifies the magnitude of a difference or association on a defined scale, such as Cohen's d, a risk difference or an odds ratio with its confidence interval.",
            "application": "Reporting a two-point conversion difference with its interval and relative lift lets a product team judge practical importance beyond statistical significance.",
            "pitfall": "Standardised effect sizes computed under different designs or populations are not directly comparable, and a large d can still correspond to a trivial practical change.",
            "objectives": [
                "Compute raw and standardised effect sizes (difference in means, risk difference, risk ratio, odds ratio, Cohen's d and Hedges' g) with confidence intervals, using the functions of Step 6 of the build.",
                "Explain by simulation why d overstates the effect in small samples and why estimates that passed a significance filter overstate it much more.",
                "Judge practical importance from an effect size and its interval rather than from a p-value.",
            ],
            "sections": [
                {
                    "title": "Raw effects first",
                    "body": (
                        "An effect size answers \"how much?\" in units someone can act on. For a continuous outcome the plainest is the difference in means in the outcome's own units: 11.44 currency units of order value, 3.3 minutes of weekly use."
                        "\n\n"
                        "For a binary outcome with risks p₁ and p₂ there are three common choices:"
                        "\n\n"
                        "    risk difference   p₁ − p₂"
                        "\n"
                        "    risk ratio        p₁ / p₂"
                        "\n"
                        "    odds ratio        (p₁ / (1 − p₁)) / (p₂ / (1 − p₂))"
                        "\n\n"
                        "The risk difference says how many more units per hundred respond, and its reciprocal is the number of units that must be treated for one extra response. The risk ratio is the relative lift. The odds ratio is the natural output of logistic regression and of case-control designs; it is close to the risk ratio only when the outcome is rare, and for common outcomes it lies further from 1."
                        "\n\n"
                        "Every effect size needs an interval: a Wald interval p₁ − p₂ ± 1.96 SE for a risk difference, Woolf's interval on the log scale for an odds ratio, the Welch interval for a difference in means."
                    ),
                },
                {
                    "title": "Standardised effects and their bias",
                    "body": (
                        "Cohen's d divides the difference in means by the pooled standard deviation, d = (x̄₁ − x̄₂) / s_p, which makes it unit-free. That helps when planning, since power depends on the standardised effect (Step 8 of the build), and when combining studies measured on different scales. Its weakness is the denominator: the same raw difference gives a larger d in a homogeneous sample than in a diverse one, so a d from a tightly selected population cannot be compared with one from a broad population."
                        "\n\n"
                        "The sample d is also biased away from zero, because 1/s_p overestimates 1/σ on average. Hedges' correction multiplies it by"
                        "\n\n"
                        "    J = 1 − 3 / (4(n₁ + n₂) − 9)"
                        "\n\n"
                        "which is 0.903 for two groups of 5 and 0.996 for two groups of 100. In Step 6, 4,000 simulated studies with δ = 0.5 and five units per group average d = 0.5421 but g = 0.4897. Cohen proposed 0.2, 0.5 and 0.8 as conventions for small, medium and large effects when nothing better is known; they say nothing about whether an effect matters in a particular setting."
                    ),
                },
                {
                    "title": "The significance filter",
                    "body": (
                        "Estimates that are reported because they were significant are biased upwards, and the bias is worst when power is low. The code below simulates studies of a true δ = 0.3. With 20 per group the power is only 0.151; the average d over all studies is 0.306, close to the truth, but over the significant studies it is 0.791, more than two and a half times the true effect, because only studies whose noise happened to point upwards crossed the threshold. With 100 per group the significant studies average 0.401, and with 400 per group, where power is 0.989, they average 0.302."
                        "\n\n"
                        "This is one reason why the first published estimate of an effect is often larger than later replications, and why an impressive effect from a small significant study deserves scepticism. The remedies are to plan adequate power, to report every pre-specified estimate whether significant or not, and to read the confidence interval: an interval from 0.05 to 1.5 is honest about how little a small study knows."
                    ),
                },
                {
                    "title": "Significance is not importance",
                    "body": (
                        "A p-value combines the size of an effect with the size of the sample, so with enough data any non-zero effect becomes significant. The last lines of the code compare 20,000 observations per group with a true difference of 0.03 standard deviations: p = 0.0025, with a 95% interval of [0.0106, 0.0499] standard deviations. The effect is real and almost certainly negligible. Small samples produce the opposite error: an important effect with p > 0.05 because its interval is wide."
                        "\n\n"
                        "Judge importance against a threshold that comes from the problem, such as the smallest lift that pays for a change, and see where the interval lies relative to it:"
                        "\n\n"
                        "- entirely above the threshold: an important effect;"
                        "\n"
                        "- between zero and the threshold: a real but unimportant effect;"
                        "\n"
                        "- covering both zero and the threshold: inconclusive, and more data are needed;"
                        "\n"
                        "- inside a pre-specified margin around zero: evidence of equivalence, the subject of the equivalence lesson."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a conversion lift on three scales",
                "body": (
                    "Treatment converted 52 of 500 visitors (p₁ = 0.104) and control 38 of 500 (p₂ = 0.076). The risk difference is 0.028, or 2.8 percentage points, with standard error √(0.104 × 0.896 / 500 + 0.076 × 0.924 / 500) = 0.01808, so its 95% interval is 0.028 ± 1.96 × 0.01808 = [−0.0074, 0.0634]. The risk ratio is 0.104 / 0.076 = 1.368, a relative lift of 36.8%. The odds are 0.1161 and 0.0823, so the odds ratio is 1.411; on the log scale its standard error is √(1/52 + 1/448 + 1/38 + 1/462) = 0.2235, and Woolf's interval is [0.911, 2.187]. The chi-square p-value is 0.1219."
                    "\n\n"
                    "Three scales, one conclusion: the data are compatible both with no effect and with a lift of more than 6 points. A headline of \"a 37% lift\" reports the relative effect without its uncertainty or its base rate, so a reader cannot tell that the absolute gain is 2.8 points with an interval that crosses zero. If the lift were real, about 1 / 0.028 = 36 visitors would need the treatment for one extra conversion."
                ),
            },
            "code": {
                "title": "Effect sizes after a significance filter, and a significant but negligible effect",
                "source": _CODE_EFFECT_SIZES,
                "explanation": (
                    "Over 20,000 simulated studies with true δ = 0.3, the average d is close to the truth at every size (0.306, 0.301 and 0.300). The average over significant studies is 0.791 with 20 per group, where power is 0.151, and 0.401 with 100 per group; with 400 per group, at power 0.989, it is 0.302. The last line shows 20,000 per group detecting a difference of 0.0303 standard deviations with p = 0.0025 and a 95% interval of [0.0106, 0.0499]."
                ),
            },
            "practice": [
                "Compute d and g by hand for x = 5, 7, 6, 8 and y = 4, 5, 5, 6, then check them with cohens_d and hedges_g from Step 6 of the build notebook.",
                "Run odds_ratio_ci from Step 6 of the build notebook on the conversion table with confidence 0.9 and explain why the interval is narrower than the 95% one.",
                "Change δ in the code to 0.5 and report the average d over significant studies at n = 20. Is the exaggeration smaller, and why?",
                "Find a published A/B test or study that reports only a relative lift, and list the extra numbers you would need to judge its practical importance.",
            ],
            "build_step": 6,
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "Assumption diagnostics",
            "definition": "Assumption diagnostics examine independence, normality, variance homogeneity and outlier influence to judge whether a test's null distribution is a credible reference.",
            "application": "Residual plots, group-level summary statistics and sensitivity analyses with influential points removed reveal whether a t-test or ANOVA result is driven by a few observations.",
            "pitfall": "Using a normality test on thousands of rows makes trivial skew significant, while on ten rows it misses mild skew and catches strong skew only about half the time, so visual and design-based checks matter more.",
            "objectives": [
                "Rank the assumptions of a test by how much their violation can change its error rate, and check independence from the design before anything else.",
                "Measure the power of a normality test at small and large sample sizes, and judge normality from plots and summaries instead of a pre-test.",
                "Run a sensitivity analysis (leave-one-out, a robust or rank-based alternative, a calibration simulation as in Step 7 of the build) and report it with the main result.",
            ],
            "sections": [
                {
                    "title": "Not all assumptions are equal",
                    "body": (
                        "Tests rest on several assumptions, and violating them does different amounts of damage. Roughly in order of how far they can move an error rate:"
                        "\n\n"
                        "1. Independence. Clustered or serially correlated observations can multiply the false-positive rate several times over: 0.4081 instead of 0.05 in the design-effect example of the test-selection lesson. No test of the data reliably reveals it, so check it from the design: how units were sampled or assigned, and whether some of them share something."
                        "\n"
                        "2. Equal variances combined with unequal group sizes. The pooled t-test and classical ANOVA can reject five times too often or almost never, 0.2542 and 0.0022 in Step 7 of the build. Welch's versions largely remove the problem."
                        "\n"
                        "3. Normality. For means, the central limit theorem protects moderate and large samples; skewness matters mainly in small samples and for one-sided tests, which on exponential samples of 10 reject 0.1308 and 0.0127 in Step 7."
                        "\n\n"
                        "Outliers cut across the list. A single extreme value can move a mean and inflate a standard deviation, and therefore change a t statistic dramatically, as the worked example below shows."
                    ),
                },
                {
                    "title": "Why normality tests answer the wrong question",
                    "body": (
                        "A normality test asks whether the data could have come from an exactly normal population. The analysis needs to know something else: whether the test it is about to run is approximately calibrated at this sample size. The two questions come apart at both ends. With thousands of observations no real dataset is exactly normal, so the test rejects departures that cannot matter, while the sample mean is very close to normal by the central limit theorem. With ten observations, when non-normality matters most, the test rarely notices it."
                        "\n\n"
                        "The code below measures this for the Shapiro–Wilk test. A gamma distribution with skewness 0.28 is rejected in 0.054 of samples of 10, no more often than normal samples (0.060), and in 1.000 of samples of 5,000. Even exponential data, with skewness 2, are rejected in only 0.452 of samples of 10. Using a normality pre-test to switch between a t-test and a rank test also creates a two-stage procedure whose error rate is that of neither test, as the variance pre-test in the Welch lesson showed."
                    ),
                },
                {
                    "title": "Looking instead of testing",
                    "body": (
                        "Plots and summaries show the size and kind of a departure, which is what decides whether it matters:"
                        "\n\n"
                        "- A normal quantile-quantile plot of the residuals (each value minus its group mean) is close to a straight line for normal data; a curve bending upwards at the right signals right skew, and an S-shape heavy or light tails."
                        "\n"
                        "- A table of group sizes, means, medians and standard deviations shows unequal spreads and skewness at a glance: a mean far above the median, or a standard deviation close to the mean of a positive outcome, both point to right skew."
                        "\n"
                        "- A dot plot or histogram per group shows outliers, heaping at round numbers, and floors or ceilings such as many zeros or many top ratings."
                        "\n"
                        "- For data collected over time, residuals plotted in collection order and their lag-1 autocorrelation reveal drift and serial dependence that a histogram cannot."
                        "\n\n"
                        "None of these produces a p-value, and that is the point. The question is not whether an assumption is exactly true but whether the departure is large enough, at this sample size, to distort the test. When that is unclear, the calibration simulation of Step 7 answers it directly."
                    ),
                },
                {
                    "title": "Sensitivity analysis and reporting",
                    "body": (
                        "A sensitivity analysis reruns the analysis under reasonable alternative choices and reports whether the conclusion survives. Useful variations are:"
                        "\n\n"
                        "- removing each observation in turn and recording the range of p-values and estimates (leave-one-out), which exposes results that hinge on one point;"
                        "\n"
                        "- a robust or distribution-free alternative: Welch instead of pooled, a rank or permutation test instead of a t-test, a trimmed mean instead of the mean;"
                        "\n"
                        "- a transformation the outcome suggests, such as logarithms for multiplicative effects, with the result translated back to the original scale."
                        "\n\n"
                        "The influence example shows why. With one extreme value included, Welch's test gives p = 0.1117, although the other ten treated values sit mostly above the controls; without it, p = 0.0014, and the Mann–Whitney test gives 0.0020 with the value included. The extreme value inflates the treated group's standard deviation from 0.303 to 1.996 and hides a clear shift. Which analysis is right depends on whether 12.0 is a real measurement or an error, a question for the source of the data, not for the test. Report the main analysis, the alternatives and how the conclusion changed, fixing the alternatives in advance where possible."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one value hides a shift",
                "body": (
                    "Eleven treated measurements are 5.3, 5.6, 5.1, 5.9, 5.4, 5.0, 5.7, 5.2, 5.5, 5.8 and 12.0; eleven controls have mean 4.991 and standard deviation 0.247. With every value included, the treated mean is 6.045 and the standard deviation 1.996, so Welch's statistic is t = 1.739 on 10.31 degrees of freedom and p = 0.1117: no significant difference."
                    "\n\n"
                    "The summary table already shows the problem. The treated median, 5.5, is well below the mean, and the treated standard deviation is eight times the controls'. Without the 12.0, the treated mean is 5.450 and the standard deviation 0.303; Welch's test gives t = 3.786 on 17.43 degrees of freedom and p = 0.0014. The Mann–Whitney test, which uses only the order of the values, gives p = 0.0020 with the 12.0 and 0.0034 without it."
                    "\n\n"
                    "The conclusion depends on one value through the t-test and hardly at all through the rank test. If 12.0 is a recording error, correct it at the source. If it is a real measurement it belongs in the data, and the report should give the rank test, the t-test with and without that unit, and the fact that one unit responded very differently from the rest."
                ),
            },
            "code": {
                "title": "Normality-test power by sample size, and a leave-one-out check",
                "source": _CODE_DIAGNOSTICS,
                "explanation": (
                    "Shapiro–Wilk rejects normal samples at about its nominal rate (0.060 at n = 10, 0.059 at n = 5,000). A gamma distribution with skewness 0.28 is rejected in 0.054 of samples of 10 but in 1.000 of samples of 5,000, exponential data in 0.452 and 1.000. In the influence example Welch's p is 0.1117 with all data and Mann–Whitney's 0.0020; leaving out one treated value at a time gives Welch p-values from 0.0014 (without 12.0) to 0.1438."
                ),
            },
            "practice": [
                "In Step 7 of the build notebook, add a row that calibrates welch_t on samples of 10 and 40 from a t distribution with 3 degrees of freedom, and decide whether heavy tails matter as much as unequal variances.",
                "For the influence example, compute the difference in 10% trimmed means and decide which analysis you would pre-specify for this kind of outcome.",
                "Simulate 2,000 series of length 50 from x_t = 0.6 x_(t−1) + ε_t, run a one-sample t-test of H₀: μ = 0 on each, and report the false-positive rate. Which assumption is violated?",
                "Write the sensitivity-analysis paragraph you would add to a report of the order-value comparison in Step 2 of the build notebook.",
            ],
            "build_step": 7,
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "Multiple-testing corrections",
            "definition": "Multiple-testing corrections adjust p-values or the decision threshold to control the family-wise error rate or the false discovery rate across a set of hypotheses.",
            "application": "Benjamini-Hochberg controls the expected proportion of false discoveries in a large screening study, while Holm's method controls the family-wise error rate more strictly.",
            "pitfall": "Applying a correction only to the tests that reached significance, or to a family chosen after seeing the results, undermines the very error rate the correction is meant to control.",
            "objectives": [
                "Distinguish the family-wise error rate from the false discovery rate, and compute the probability of at least one false positive among m independent tests.",
                "Compute Bonferroni, Holm and Benjamini–Hochberg adjusted p-values by hand and with bonferroni, holm and benjamini_hochberg from Step 9 of the build.",
                "Define a family of hypotheses before the data are seen, and choose the error rate that matches the consequences of a false claim.",
            ],
            "sections": [
                {
                    "title": "Two error rates",
                    "body": (
                        "With m tests of true null hypotheses at level α, each has probability α of a false rejection. If the tests are independent, the probability of at least one is"
                        "\n\n"
                        "    P(at least one false rejection) = 1 − (1 − α)^m"
                        "\n\n"
                        "which is 0.401 for m = 10 and 0.642 for m = 20 at α = 0.05. Multiple-testing procedures control one of two quantities. The family-wise error rate (FWER) is the probability of at least one false rejection in the whole family. The false discovery rate (FDR) is the expected share of false rejections among all rejections,"
                        "\n\n"
                        "    FDR = E[ V / max(R, 1) ]"
                        "\n\n"
                        "where V counts the false rejections and R all rejections. Controlling the FWER at 0.05 means the family of claims is entirely correct with probability at least 0.95. Controlling the FDR at 0.05 allows some false claims but keeps them to about 5% of the discoveries on average. When every null hypothesis is true the two rates coincide, because any rejection is then a false discovery."
                    ),
                },
                {
                    "title": "Bonferroni and Holm",
                    "body": (
                        "Bonferroni's method tests each hypothesis at α/m, or equivalently multiplies each p-value by m. It rests on the union bound, P(V ≥ 1) ≤ Σ P(reject H_i) ≤ m × α/m = α, which holds under any dependence between the tests. Holm's method sorts the p-values, p_(1) ≤ … ≤ p_(m), and compares them in order with increasingly lenient thresholds"
                        "\n\n"
                        "    α/m,  α/(m − 1),  α/(m − 2),  …,  α/1"
                        "\n\n"
                        "stopping at the first p-value that fails; every hypothesis before it is rejected. Holm rejects everything Bonferroni rejects and sometimes more, under the same conditions, so there is no reason to prefer Bonferroni for decisions. It is a closed testing procedure: a hypothesis is rejected only if every intersection of hypotheses that contains it is rejected by a Bonferroni test, which Step 9 of the build verifies by brute force over all 1,023 subsets of ten hypotheses. Both methods become conservative when the tests are positively correlated, because the union bound then overstates the chance of a false rejection."
                    ),
                },
                {
                    "title": "Benjamini–Hochberg",
                    "body": (
                        "The Benjamini–Hochberg (BH) procedure controls the FDR at a level q. Sort the p-values, find the largest rank k with"
                        "\n\n"
                        "    p_(k) ≤ k q / m"
                        "\n\n"
                        "and reject the hypotheses with the k smallest p-values. Unlike Holm's, this is a step-up procedure: a p-value above its own threshold is still rejected if a larger one further up meets its threshold. For independent tests BH controls the FDR at exactly q m₀ / m, where m₀ is the number of true null hypotheses, so it is conservative by the factor m₀/m. The guarantee extends to a common kind of positive dependence between the tests; for arbitrary dependence the Benjamini–Yekutieli variant divides q by the harmonic sum 1 + 1/2 + … + 1/m, about 4.5 for m = 50, at a large cost in power."
                        "\n\n"
                        "The code below compares the procedures on 50 tests of which 10 are false. BH finds 6.17 of the 10 real effects on average with an FDR of 0.0393, close to q m₀/m = 0.040, while Holm finds 3.98 with an FWER of 0.0457, and Benjamini–Yekutieli 3.86 with an FDR of 0.0094."
                    ),
                },
                {
                    "title": "Defining the family",
                    "body": (
                        "Every correction depends on m, so the family must be defined in the analysis plan before the data are seen. A natural family is the set of hypotheses that supports one claim: the secondary metrics of an experiment, the pairwise comparisons after an ANOVA, the genes of a screen. Several structures reduce the burden:"
                        "\n\n"
                        "- one primary metric tested at the full α, with the secondary metrics corrected among themselves and reported as supportive;"
                        "\n"
                        "- a fixed sequence: hypotheses tested in a pre-specified order, each at the full α, stopping at the first that fails, which controls the FWER;"
                        "\n"
                        "- an omnibus test, such as ANOVA, that asks one question before the detailed ones."
                        "\n\n"
                        "Report the family, the procedure, the raw and adjusted p-values and every test that was run, significant or not. The integration of the build shows the payoff: across 1,000 A/A experiments with eight metrics, at least one raw p-value fell below 0.05 in 0.305 of them, and in 0.054 after Holm's correction."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: ten metrics, three procedures",
                "body": (
                    "An experiment reports ten pre-specified metrics with p-values 0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212 and 0.5. Five are below 0.05 unadjusted, and with ten independent true nulls the chance of at least one false positive would be 1 − 0.95¹⁰ = 0.401."
                    "\n\n"
                    "Bonferroni compares each p-value with 0.05 / 10 = 0.005, and only 0.001 passes. Holm compares the smallest with 0.005 (rejected), then the second, 0.008, with 0.05 / 9 = 0.00556 (not rejected), and stops: one rejection, as with Bonferroni, although Holm's adjusted p-value for the second metric, 0.072, is smaller than Bonferroni's 0.08."
                    "\n\n"
                    "Benjamini–Hochberg at q = 0.05 compares the k-th smallest p-value with k × 0.005: 0.001 ≤ 0.005 and 0.008 ≤ 0.010, but 0.039 > 0.015, 0.041 > 0.020, 0.042 > 0.025 and 0.06 > 0.030, and no larger k passes either. The largest passing k is 2, so BH rejects two hypotheses. Its adjusted p-values for the third to fifth metrics are all 0.084, because the running minimum carries 0.042 × 10 / 5 down to them. The same ten numbers give one, one and two discoveries."
                ),
            },
            "code": {
                "title": "FWER, FDR and power of five procedures on 50 tests",
                "source": _CODE_MULTIPLE_TESTING,
                "explanation": (
                    "With 50 tests, 10 of them false (z-means of 3), over 4,000 repetitions: without correction the FWER is 0.8718, close to 1 − 0.95⁴⁰ = 0.871 for the 40 true nulls, and the FDR is 0.1790. Bonferroni and Holm hold the FWER at 0.0437 and 0.0457 and find 3.89 and 3.98 of the 10 real effects. BH finds 6.17 with an FDR of 0.0393 (bound 0.040) and an FWER of 0.2517; Benjamini–Yekutieli finds 3.86 with an FDR of 0.0094."
                ),
            },
            "practice": [
                "Compute Holm's and BH's adjusted p-values for 0.002, 0.009, 0.014, 0.04 and 0.3 by hand, then check them with holm and benjamini_hochberg from Step 9 of the build notebook.",
                "In the integration of the build notebook, replace holm with bonferroni inside plan_error_rates and compare the power on the three real effects.",
                "Change the code so that the 50 z-statistics share a common component, z = 0.7 w + √0.51 ε with one w per repetition, and rerun it. What happens to Bonferroni's FWER, and why?",
                "Write the multiple-testing section of an analysis plan for an experiment with one primary metric and six secondary metrics.",
            ],
            "build_step": 9,
        },
    ],
    "references": [
        {"title": "Penn State STAT 500: Hypothesis Testing (free course notes)", "url": "https://online.stat.psu.edu/stat500/"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
        {"title": "SciPy statistical functions reference", "url": "https://docs.scipy.org/doc/scipy/reference/stats.html"},
        {"title": "statsmodels statistical tests documentation", "url": "https://www.statsmodels.org/stable/stats.html"},
    ],
    "capstone": None,
    "notebook_title": "Choosing and checking tests",
    "ethical_note": (
        "Repeatedly testing variants and reporting only the significant ones turns a specified hypothesis into "
        "a search for a p-value, and the resulting claim can mislead decision-makers who never see the discarded "
        "tests. A pre-specified analysis plan and a complete results table are the ethical baseline."
    ),
    "from_scratch": {
        "title": "Build a hypothesis-testing library",
        "summary": (
            "You build a hypothesis-testing library with NumPy and SciPy's distribution functions, one function at a time: one-sample, paired, pooled and Welch t-tests, permutation tests for independent and paired designs, the chi-square test of independence, the Mann–Whitney U test, effect sizes with intervals, power by formula and by simulation, and the Bonferroni, Holm and Benjamini–Hochberg corrections. Each is checked against SciPy, and at the end they become a pre-specified analysis of an A/B test with eight metrics."
            "\n\n"
            "Writing the tests yourself shows what each p-value assumes, and the calibration step shows what happens when those assumptions fail: you simulate data in which the null hypothesis is true and measure which tests keep their 5% promise. You need the t distribution, standard errors and confidence intervals from Statistics Fundamentals, and Python with NumPy arrays."
        ),
        "notebook": {
            "path": "hypothesis-testing/build_from_scratch.ipynb",
            "title": "Build it from scratch: a hypothesis-testing library",
            "description": "A guided NumPy and SciPy notebook in nine steps with 25 functions to write, each checked against a hidden reference and compared with scipy.stats: t-tests, permutation, chi-square and Mann–Whitney tests, effect sizes, calibration and power simulations and multiple-testing corrections, ending with a pre-specified A/B-test analysis checked on 1,000 simulated experiments.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "One-sample and paired t-tests",
                "goal": "Turn a t statistic into one- and two-sided p-values, then test a mean against a target and the mean of paired differences against zero.",
                "you_write": [
                    "t_p_value(t, df, alternative=\"two-sided\")",
                    "one_sample_t(x, mu0=0.0, alternative=\"two-sided\")",
                    "paired_t(a, b, alternative=\"two-sided\")",
                ],
                "check": "Twelve response times with mean 211.50 ms give t = 3.3208 on 11 degrees of freedom and p = 0.006821 against a 200 ms target, as in SciPy; ten before-and-after pairs give p = 0.000940, against 0.4181 when the pairing is ignored.",
            },
            {
                "title": "Pooled and Welch two-sample t-tests",
                "goal": "Compare two independent means with a pooled variance, and with separate variances and the Welch–Satterthwaite degrees of freedom.",
                "you_write": ["pooled_t(x, y, alternative=\"two-sided\")", "welch_t(x, y, alternative=\"two-sided\")"],
                "check": "For 12 variable treated order values (sd 17.62) against 30 control values (sd 6.58) the pooled test gives p = 0.00354 on 40 degrees of freedom and Welch's test p = 0.04861 on 12.25, both identical to scipy.stats.ttest_ind.",
            },
            {
                "title": "Permutation tests",
                "goal": "Build the null distribution from the design: shuffle the group labels of independent groups, and flip the signs of paired differences.",
                "you_write": [
                    "permutation_test(x, y, statistic, n_resamples=9999, seed=0)",
                    "sign_flip_test(differences, n_resamples=9999, seed=0)",
                ],
                "check": "With 9,999 random re-splits of 11 values the two-sided p-value is 0.0409, against 0.0433 over all 462 splits; the sign-flip test gives 0.0031 against an exact 0.0039, and shuffling the paired data as if independent gives 0.4301.",
            },
            {
                "title": "Chi-square test of independence",
                "goal": "Compute expected counts under independence and Pearson's statistic, and compare with SciPy with and without Yates' correction.",
                "you_write": ["expected_counts(table)", "chi_square_independence(table)"],
                "check": "Churn by four acquisition channels gives X² = 17.0625 on 3 degrees of freedom and p = 0.000686, as chi2_contingency with correction=False; a small 2 × 2 table gives p = 0.0102 uncorrected, 0.0323 with Yates' correction and 0.0300 with Fisher's exact test.",
            },
            {
                "title": "The Mann–Whitney U test",
                "goal": "Rank with ties and compute the U statistic with its normal approximation, tie correction and continuity correction.",
                "you_write": ["average_ranks(values)", "mann_whitney_u(x, y, alternative=\"two-sided\")"],
                "check": "Resolution times give U₁ = 188.0 of 900 pairs (0.209) and p = 0.00011, and tied 1–5 ratings U₁ = 161.0 of 210 pairs and p = 0.01174, identical to mannwhitneyu with method='asymptotic'.",
            },
            {
                "title": "Effect sizes with intervals",
                "goal": "Measure how large an effect is: Cohen's d, Hedges' g, Cramér's V and an odds ratio with Woolf's confidence interval.",
                "you_write": ["cohens_d(x, y)", "hedges_g(x, y)", "cramers_v(table)", "odds_ratio_ci(table, confidence=0.95)"],
                "check": "In 4,000 simulated studies with δ = 0.5 and five units per group, d averages 0.5421 and g 0.4897; churn by channel has V = 0.1761, and the conversion table an odds ratio of 1.4112 with interval [0.9107, 2.1868], as in SciPy.",
            },
            {
                "title": "p-value calibration under the null",
                "goal": "Simulate thousands of datasets in which the null hypothesis is true and measure how often each test rejects, with its Monte Carlo standard error.",
                "you_write": ["simulate_p_values(test, sampler, reps=2000, seed=0)", "rejection_rate(p_values, alpha=0.05)"],
                "check": "At α = 0.05 the pooled test rejects 0.2542 when the smaller group has three times the standard deviation and 0.0022 in the reverse case, against 0.0457 and 0.0542 for Welch's test; the one-sample t-test on exponential samples of 10 rejects 0.1308 with 'less' and 0.0127 with 'greater'.",
            },
            {
                "title": "Power and sample size",
                "goal": "Compute the power of the t-test from the noncentral t distribution, the sample size for a target power, and power curves by simulation for any test.",
                "you_write": [
                    "t_test_power(d, n, alpha=0.05)",
                    "required_n(d, target=0.8, alpha=0.05)",
                    "power_curve(test, make_sampler, n_values, alpha=0.05, reps=1000, seed=0)",
                ],
                "check": "80% power needs 394, 64 and 26 units per group for d = 0.2, 0.5 and 0.8; at d = 0.5 and n = 64 the simulated power is 0.8070 against 0.8015 by formula; for lognormal outcomes with 80 per group Welch's test reaches 0.532 and Mann–Whitney 0.707.",
            },
            {
                "title": "Bonferroni, Holm and Benjamini–Hochberg",
                "goal": "Adjust a family of p-values to control the family-wise error rate or the false discovery rate, and check both rates by simulation.",
                "you_write": ["bonferroni(p_values)", "holm(p_values)", "benjamini_hochberg(p_values)"],
                "check": "Ten metric p-values give 5 raw rejections, 1 after Bonferroni or Holm and 2 after BH; Holm matches closed testing over 1,023 subsets exactly, and with 20 tests of which 5 are false BH holds the FDR at 0.0380 against its bound 0.0375 while Holm's FWER is 0.0430.",
            },
        ],
        "outcome": "A hypothesis-testing library that reproduces SciPy's t, chi-square, Mann–Whitney and ANOVA results to rounding error. Run as a pre-specified plan on 1,000 fresh A/A experiments with eight metrics, it kept the family-wise error rate at 0.054 with Holm's correction (0.305 uncorrected); on A/B experiments with 1,000 users per arm it detected the order-value and satisfaction effects in 0.987 and 0.992 of them, but the conversion lift in only 0.583.",
    },
}
