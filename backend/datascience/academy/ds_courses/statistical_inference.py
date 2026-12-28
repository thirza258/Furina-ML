"""Course 16: Statistical Inference.

See ``datascience.academy.ml_courses`` for the detailed lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_ESTIMANDS = '''import math

import numpy as np

rng = np.random.default_rng(0)
n = 20_000
new = rng.random(n) < 0.4                                      # 40% of eligible users are new
retained = rng.random(n) < np.where(new, 0.30, 0.45)           # retained at 90 days
sessions = 1 + rng.poisson(np.where(retained, 12, 2))          # retained users log far more sessions

ret, nw = retained[~new].mean(), retained[new].mean()
print(f"per user: returning {ret:.3f}, new {nw:.3f}")
print(f"  difference {ret - nw:.3f} | ratio {ret / nw:.3f} | odds ratio {ret / (1 - ret) / (nw / (1 - nw)):.3f}")
per_session = (np.average(retained[~new], weights=sessions[~new])
               - np.average(retained[new], weights=sessions[new]))
print(f"per session instead of per user: difference {per_session:.3f}")
active = sessions >= 4                                         # conditioning on a later behaviour
print(f"only users with 4+ sessions: difference {retained[~new & active].mean() - retained[new & active].mean():.3f}")

picked = rng.normal(0, 0.02, size=(10_000, 5)).max(axis=1)    # 5 segments, no true effect, SE 0.02
print(f"largest of 5 null segment effects: average {picked.mean():.4f}, "
      f"'significant' in {np.mean(picked > 1.96 * 0.02):.3f} of studies "
      f"(one segment fixed in advance: {0.5 * math.erfc(1.96 / math.sqrt(2)):.3f})")
'''

_CODE_SAMPLING = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(1)
population = rng.lognormal(3.0, 0.9, 200_000)            # order values, right-skewed
mu, sigma = population.mean(), population.std()
print(f"population: mean {mu:.2f}, sd {sigma:.2f}, skewness {stats.skew(population):.2f}")

for n in (10, 40, 160):
    samples = rng.choice(population, size=(5000, n))      # 5000 samples of size n
    means = samples.mean(axis=1)
    medians = np.median(samples, axis=1)
    within = np.median(samples.std(axis=1, ddof=1))       # typical sd of the values in one sample
    print(f"n = {n:3d}: typical sd within a sample {within:5.2f} | sd of the 5000 means {means.std():5.2f} "
          f"(sigma/sqrt(n) {sigma / np.sqrt(n):5.2f}) | skewness of the means {stats.skew(means):.2f} | "
          f"sd of the medians {medians.std():5.2f}")
'''

_CODE_STANDARD_ERROR = '''import numpy as np

rng = np.random.default_rng(2)
for n in (100, 400, 1600):
    x = rng.normal(50, 15, n)                              # one sample, population sd 15
    sd = x.std(ddof=1)
    se = sd / np.sqrt(n)
    print(f"n = {n:4d}: sd {sd:.2f}  SE {se:.3f}  95% half-width {1.96 * se:.3f}")

means = rng.normal(50, 15, (10_000, 100)).mean(axis=1)    # 10,000 samples of 100
print(f"sd of 10,000 sample means (n = 100): {means.std():.3f}; formula 15 / sqrt(100) = 1.500")
print(f"mean ± 1.96 SE covers 50 in {np.mean(np.abs(means - 50) <= 1.96 * 1.5):.3f} of samples; "
      f"mean ± 1.96 sd in {np.mean(np.abs(means - 50) <= 1.96 * 15):.3f}")

k, n = 62, 100
p = k / n
print(f"proportion {p}: SE sqrt(p(1 - p)/n) = {np.sqrt(p * (1 - p) / n):.4f}")
se_a, se_b = 1.5, 2.0                                      # two independent estimates
print(f"SE of a difference: sqrt({se_a}^2 + {se_b}^2) = {np.hypot(se_a, se_b):.2f}, not {se_a + se_b}")
'''

_CODE_CONFIDENCE = '''import numpy as np

rng = np.random.default_rng(3)
p_a, p_b, n = 0.05, 0.06, 2000                             # true conversion rates, users per arm
true_diff = p_b - p_a
reps = 10_000
a = rng.binomial(n, p_a, reps) / n
b = rng.binomial(n, p_b, reps) / n
diff = b - a
se = np.sqrt(a * (1 - a) / n + b * (1 - b) / n)
lo, hi = diff - 1.96 * se, diff + 1.96 * se
covered = (lo <= true_diff) & (true_diff <= hi)
print(f"coverage of the 95% Wald interval over {reps} experiments: {covered.mean():.4f}")
print(f"average width {np.mean(hi - lo):.4f}; intervals excluding 0: {np.mean(lo > 0):.3f}")
for i in range(4):
    print(f"experiment {i + 1}: [{lo[i]:+.4f}, {hi[i]:+.4f}] contains 0.01: {bool(covered[i])}")

first = (lo[0], hi[0])
for effect in (0.0, 0.005, 0.01, 0.02, 0.03):
    inside = first[0] <= effect <= first[1]
    print(f"is a true difference of {effect:.3f} compatible with experiment 1? {inside}")
'''

_CODE_BOOTSTRAP = '''import numpy as np

rng = np.random.default_rng(4)
times = rng.lognormal(np.log(30), 0.6, 25)                 # 25 delivery times in minutes
idx = rng.integers(0, 25, size=(10_000, 25))
for name, stat in [("median", lambda a: np.median(a, axis=-1)),
                   ("IQR", lambda a: np.subtract(*np.quantile(a, [0.75, 0.25], axis=-1)))]:
    est, reps = stat(times), stat(times[idx])
    lo, hi = np.quantile(reps, [0.025, 0.975])
    print(f"{name:6s} {est:6.2f}: percentile [{lo:6.2f}, {hi:6.2f}]  basic [{2 * est - hi:6.2f}, {2 * est - lo:6.2f}]")

def ar1(rng, n, phi=0.7):                                  # time-ordered, positively correlated
    e = rng.normal(0, 1, n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x

truth = np.std([ar1(rng, 200).mean() for _ in range(3000)])
series = ar1(rng, 200)
iid = series[rng.integers(0, 200, size=(2000, 200))].mean(axis=1).std()
starts = rng.integers(0, 200 - 20 + 1, size=(2000, 10))    # moving blocks of 20 days
blocks = series[starts[:, :, None] + np.arange(20)].reshape(2000, -1).mean(axis=1).std()
print(f"sd of the mean of 200 AR(1) values: true {truth:.3f}, "
      f"row bootstrap {iid:.3f}, block bootstrap {blocks:.3f}")
'''

_CODE_TEST_LOGIC = '''import numpy as np

rng = np.random.default_rng(5)
n = 2000                                                   # users per checkout flow
k_a, k_b = 200, 236                                        # conversions: 10.0% and 11.8%
observed = k_b / n - k_a / n
pooled = (k_a + k_b) / (2 * n)                             # the null model: one shared rate

null_a = rng.binomial(n, pooled, 100_000) / n              # 100,000 experiments where H0 is true
null_b = rng.binomial(n, pooled, 100_000) / n
null_diff = null_b - null_a
p_sim = np.mean(np.abs(null_diff) >= abs(observed) - 1e-12)
z = observed / np.sqrt(pooled * (1 - pooled) * 2 / n)
print(f"observed difference {observed:.4f}; pooled rate {pooled:.4f}; z = {z:.3f}")
print(f"share of null experiments at least as extreme: {p_sim:.4f}")
print(f"sd of the null differences {null_diff.std():.5f}; formula {np.sqrt(pooled * (1 - pooled) * 2 / n):.5f}")

true_a, true_b = 0.10, 0.12                                # suppose the new flow really adds 2 points
a = rng.binomial(n, true_a, 10_000) / n
b = rng.binomial(n, true_b, 10_000) / n
pool = (a + b) / 2
z_all = (b - a) / np.sqrt(pool * (1 - pool) * 2 / n)
print(f"with a real 2-point lift, {np.mean(np.abs(z_all) < 1.96):.3f} of experiments are not significant")
'''

_CODE_P_VALUES = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(6)
x = rng.normal(0, 1, size=(100_000, 30))                   # 100,000 studies where H0: mu = 0 is true
p = stats.ttest_1samp(x, 0.0, axis=1).pvalue
for cut in (0.01, 0.03, 0.05, 0.5):
    print(f"P(p <= {cut}) under the null: {np.mean(p <= cut):.4f}")

def two_prop_p(k_a, k_b, n):
    pa, pb, pool = k_a / n, k_b / n, (k_a + k_b) / (2 * n)
    z = (pb - pa) / np.sqrt(pool * (1 - pool) * 2 / n)
    return pb - pa, 2 * stats.norm.sf(abs(z))

for label, (k_a, k_b, n) in {"large study": (20_000, 20_600, 200_000),
                             "small study": (50, 70, 500)}.items():
    diff, pv = two_prop_p(k_a, k_b, n)
    print(f"{label}: n = {n} per arm, lift {100 * diff:.1f} points, p = {pv:.4f}")
'''

_CODE_POWER = '''import numpy as np
from scipy import stats

alpha, power, p1, p2 = 0.05, 0.80, 0.10, 0.12              # baseline 10%, two-point lift
za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
pbar = (p1 + p2) / 2
n = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2
n = int(np.ceil(n))
print(f"users per arm for 80% power: {n}")

rng = np.random.default_rng(7)
for size in (n // 2, n, 2 * n):
    a = rng.binomial(size, p1, 20_000) / size
    b = rng.binomial(size, p2, 20_000) / size
    pool = (a + b) / 2
    z = (b - a) / np.sqrt(pool * (1 - pool) * 2 / size)
    print(f"n = {size:5d} per arm: simulated power {np.mean(np.abs(z) >= za):.3f}")

for pv in (0.05, 0.20, 0.50):                              # "observed power" from the p-value alone
    z_obs = stats.norm.isf(pv / 2)
    obs_power = stats.norm.sf(za - z_obs) + stats.norm.cdf(-za - z_obs)
    print(f"p = {pv:.2f} -> 'observed power' {obs_power:.3f}")
'''

_CODE_MULTIPLE = '''import numpy as np
from scipy import stats

m, alpha = 20, 0.05
print(f"P(at least one false positive in {m} independent null tests): 1 - 0.95^20 = {1 - (1 - alpha) ** m:.4f}")
rng = np.random.default_rng(8)
z = rng.normal(0, 1, size=(50_000, m))                      # 50,000 studies, 20 null metrics each
p = 2 * stats.norm.sf(np.abs(z))
print(f"simulated: unadjusted {np.mean((p <= alpha).any(axis=1)):.4f}, "
      f"Bonferroni {np.mean((p <= alpha / m).any(axis=1)):.4f}; "
      f"average false positives per study {np.mean((p <= alpha).sum(axis=1)):.3f}")

shift = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)       # a real effect with 80% power at alpha 0.05
z_bonf = stats.norm.ppf(1 - alpha / (2 * m))
print(f"cut-off |z| >= {stats.norm.ppf(0.975):.3f} unadjusted, {z_bonf:.3f} with Bonferroni")
power_bonf = stats.norm.sf(z_bonf - shift) + stats.norm.cdf(-z_bonf - shift)
print(f"power for that real effect: 0.800 unadjusted, {power_bonf:.3f} after Bonferroni")

z[:, 0] += shift                                           # metric 0 now has the real effect
p = 2 * stats.norm.sf(np.abs(z))
print(f"simulated power for metric 0: unadjusted {np.mean(p[:, 0] <= alpha):.3f}, "
      f"Bonferroni {np.mean(p[:, 0] <= alpha / m):.3f}")
'''

_CODE_BAYES = '''import numpy as np
from scipy import stats

k, n = 45, 400                                             # 45 conversions from 400 visitors
z = stats.norm.ppf(0.975)
denom = 1 + z ** 2 / n
centre = (k / n + z ** 2 / (2 * n)) / denom
half = z / denom * np.sqrt(k / n * (1 - k / n) / n + z ** 2 / (4 * n ** 2))
print(f"estimate {k / n:.4f}; 95% Wilson confidence interval [{centre - half:.4f}, {centre + half:.4f}]")

for name, a, b in [("uniform Beta(1, 1)", 1, 1), ("informative Beta(20, 180)", 20, 180)]:
    post = stats.beta(a + k, b + n - k)
    lo, hi = post.ppf([0.025, 0.975])
    print(f"{name:26s}: posterior mean {post.mean():.4f}, 95% credible [{lo:.4f}, {hi:.4f}], "
          f"P(p > 0.10 | data) = {post.sf(0.10):.3f}")

rng = np.random.default_rng(9)                             # a second arm: 62 of 400
draws_a = stats.beta(1 + 45, 1 + 355).rvs(200_000, random_state=rng)
draws_b = stats.beta(1 + 62, 1 + 338).rvs(200_000, random_state=rng)
print(f"P(p_B > p_A | data) = {np.mean(draws_b > draws_a):.3f}; "
      f"P(p_B - p_A > 0.02 | data) = {np.mean(draws_b - draws_a > 0.02):.3f}")
'''

_CODE_ASSUMPTIONS = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(10)

def t_coverage(draw, true_mean, n, reps=4000):
    x = draw((reps, n))
    half = stats.t.ppf(0.975, n - 1) * x.std(axis=1, ddof=1) / np.sqrt(n)
    return np.mean(np.abs(x.mean(axis=1) - true_mean) <= half)

def shapiro_rate(draw, n, reps=400):
    return np.mean([stats.shapiro(draw(n)).pvalue <= 0.05 for _ in range(reps)])

mild = lambda size: rng.standard_t(10, size)               # nearly normal, slightly heavy tails
skewed = lambda size: rng.exponential(1.0, size)           # strongly skewed
print(f"t(10) data, n = 4000: Shapiro-Wilk rejects normality in {shapiro_rate(mild, 4000):.2f} of samples; "
      f"t-interval coverage {t_coverage(mild, 0.0, 4000, reps=1000):.3f}")
print(f"exponential data, n = 10: Shapiro-Wilk rejects in {shapiro_rate(skewed, 10):.2f} of samples; "
      f"t-interval coverage {t_coverage(skewed, 1.0, 10):.3f}")

G, m, rho = 20, 15, 0.2                                    # 20 classes of 15 pupils, intra-class correlation 0.2
u = rng.normal(0, np.sqrt(rho), (4000, G, 1))
y = (u + rng.normal(0, np.sqrt(1 - rho), (4000, G, m))).reshape(4000, -1)
half = stats.t.ppf(0.975, G * m - 1) * y.std(axis=1, ddof=1) / np.sqrt(G * m)
print(f"clustered data treated as independent: t-interval coverage {np.mean(np.abs(y.mean(axis=1)) <= half):.3f}; "
      f"rho {rho}, design effect {1 + (m - 1) * rho:.1f}")
'''

_CODE_COMMUNICATE = '''import numpy as np
from scipy import stats

est, lo, hi = 4.0, -1.0, 9.0                               # lift in points with its 95% interval
z95 = stats.norm.ppf(0.975)
se = (hi - lo) / (2 * z95)
print(f"implied SE {se:.3f}; p-value for no effect {2 * stats.norm.sf(est / se):.3f}")
for level in (0.50, 0.80, 0.90, 0.95, 0.99):
    z = stats.norm.ppf(0.5 + level / 2)
    print(f"{int(level * 100):2d}% interval: [{est - z * se:+.2f}, {est + z * se:+.2f}] points")
print("p-value for each hypothesised true lift (compatibility with the data):")
for delta in (-2, 0, 2, 4, 6, 8, 10):
    print(f"  lift {delta:+3d} points: p = {2 * stats.norm.sf(abs(est - delta) / se):.3f}")
'''

SPEC = {
    "number": 16,
    "id": "statistical-inference",
    "title": "Statistical Inference",
    "level": "Intermediate",
    "track": "Statistics",
    "description": (
        "Inference turns an estimate from one sample into a defensible statement about a target quantity, and "
        "most of the difficulty lies in the logic rather than the formula. This course covers estimands, "
        "sampling distributions, standard errors, interval construction, the meaning of p-values and power, "
        "multiplicity, and the distinctions between Bayesian and frequentist reporting."
    ),
    "prerequisites": [
        "Statistics Fundamentals or equivalent.",
        "Probability Fundamentals or equivalent.",
    ],
    "prerequisite_courses": ["probability-fundamentals", "statistics-fundamentals"],
    "outcomes": [
        "Define an estimand and choose an estimator whose sampling behaviour answers the stated question",
        "Construct and interpret confidence and bootstrap intervals for means, proportions and derived quantities",
        "Explain p-values, power and multiple-comparison corrections without overstating their evidence",
        "Communicate an estimate with its uncertainty, assumptions and practical limitations",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Estimands",
            "definition": "An estimand is the precise quantity an analysis targets, including the population, outcome, treatment or exposure, and the summary measure, stated before any model is fitted.",
            "application": "For a retention study, the estimand might be the difference in 90-day retention between new and returning users in the full eligible population.",
            "pitfall": "Choosing the estimand after inspecting results invites selecting the comparison with the largest apparent effect and invalidates the stated uncertainty.",
            "objectives": [
                "Write an estimand with its five parts (population, unit, outcome and time window, comparison, summary measure) and keep it separate from the estimator and the estimate.",
                "Show on one dataset that a difference, a ratio and an odds ratio, or a per-user and a per-session summary, are different estimands with different values.",
                "Explain, with the simulated choice of the largest of five null segment effects, why an estimand chosen after looking at the data has a biased estimate and an invalid stated uncertainty.",
            ],
            "sections": [
                {
                    "title": "Estimand, estimator, estimate",
                    "body": (
                        "Three words are easy to blur. The estimand is the quantity you want to know, defined on the population: for example, the 90-day retention probability of returning users minus that of new users, among all users eligible in the first quarter. The estimator is the rule that turns data into a guess at it: the difference between the two sample proportions. The estimate is the number that rule produces on the data you have, say 0.17."
                        "\n\n"
                        "Each can fail on its own. A biased estimator misses a well-defined estimand on average; a precise estimator of the wrong estimand answers a question nobody asked; and an estimate quoted without its estimand cannot be checked, because the reader does not know what it is an estimate of. Standard errors and intervals belong to the estimator: they describe how the estimate would vary over repeated samples, and they say nothing about whether the target was the right one."
                        "\n\n"
                        "Writing the estimand first also fixes what counts as the analysis. Once the target is written down, choices such as which users to include, which time window to use and how to treat users who leave early are no longer free parameters to be tuned after seeing the results."
                    ),
                },
                {
                    "title": "The five parts",
                    "body": (
                        "A complete estimand answers five questions:"
                        "\n\n"
                        "- Population: which units the statement is about, such as all users who signed up between January and March, not only those who opened the app last week."
                        "\n"
                        "- Unit: what one observation is. Per user and per session are different estimands, because heavy users contribute many sessions and weigh more in a per-session average."
                        "\n"
                        "- Outcome and time window: retained means active at least once between day 84 and day 90, or any other precise rule, measured over a fixed window."
                        "\n"
                        "- Comparison: returning against new users, treatment against control, this year against last year."
                        "\n"
                        "- Summary measure: a difference, a ratio, an odds ratio, a difference in medians."
                        "\n\n"
                        "Clinical trials add a sixth consideration, the handling of intercurrent events such as switching treatment or dropping out, which the ICH E9(R1) addendum made part of the estimand. Product analytics has the same issue: a user who deletes the account on day 10 needs a rule written before the data arrive, not after."
                    ),
                },
                {
                    "title": "Same data, different estimands",
                    "body": (
                        "The code below simulates 20,000 eligible users and computes several summaries of the same data. Per user, 45.3% of returning users and 29.7% of new users are retained. As a difference that is 0.157, as a ratio 1.528 and as an odds ratio 1.965. None of these is wrong; they are answers to different questions, and the odds ratio in particular is much further from 1 than the ratio when outcomes are common."
                        "\n\n"
                        "Changing the unit changes the answer too. Weighting each user by their sessions gives a difference of 0.136, because retained users log many more sessions and dominate the per-session average in both groups. Restricting to users with at least four sessions gives 0.152, but that population is defined by behaviour that partly results from being retained, so it is no longer the population of eligible users at sign-up."
                        "\n\n"
                        "Conditioning on something that happens after the comparison starts is a common way to change the estimand without noticing. A difference among active users is not a difference among all users, and it can even reverse sign when activity depends on both group and outcome."
                    ),
                },
                {
                    "title": "Why the estimand must come first",
                    "body": (
                        "The common mistake of this lesson can be measured. Suppose five user segments are compared, none with any real difference, and each estimate has a standard error of 0.02. If the analyst reports whichever segment shows the largest difference, the reported effect is the maximum of five noisy zeros. In the simulation it averages 0.0233, about 1.16 standard errors, and it exceeds 1.96 standard errors in 0.122 of studies, against 0.025 for one segment chosen in advance."
                        "\n\n"
                        "The selected estimate is biased upwards, and its nominal interval and p-value are wrong, because they describe a single pre-specified comparison and not the best of five. The same mechanism operates with outcome definitions, time windows, covariates and exclusion rules: every unrecorded choice made after looking widens the gap between the stated and the real error rates."
                        "\n\n"
                        "The remedy is procedural. Write the primary estimand, the estimator and the analysis plan before the data are seen; label other comparisons as secondary or exploratory; and report how many were examined. The A/B report in the build notebook follows this order: the difference in conversion is primary, and the relative lift, whose standard error Step 6 derives with the delta method, is a stated secondary summary."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: three summaries of the same retention data",
                "body": (
                    "A study follows 1,200 new users, of whom 336 are retained at 90 days (28.0%), and 800 returning users, of whom 360 are retained (45.0%)."
                    "\n\n"
                    "As a difference in retention, returning minus new, the estimate is 0.450 − 0.280 = 0.170, or 17.0 percentage points. Its standard error adds the two independent variances:"
                    "\n\n"
                    "    SE = √(0.28 × 0.72 / 1200 + 0.45 × 0.55 / 800) = √(0.000168 + 0.000309) = 0.0219"
                    "\n\n"
                    "so the 95% interval is 0.170 ± 1.96 × 0.0219 = 0.170 ± 0.043, from 12.7 to 21.3 points."
                    "\n\n"
                    "As a ratio the estimate is 0.450 / 0.280 = 1.607: returning users are retained about 1.6 times as often. Its interval, built on the log scale, runs from 1.427 to 1.810. As an odds ratio the estimate is (0.45 / 0.55) / (0.28 / 0.72) = 2.104, which a careless reader might misread as returning users being retained twice as often."
                    "\n\n"
                    "All three numbers describe the same 2,000 users. The difference answers how many extra retained users per hundred, the ratio answers how many times as likely, and the odds ratio is mainly useful because logistic regression reports it. A report that states only 2.1 leaves the reader guessing which one was meant, which is why the summary measure is part of the estimand."
                ),
            },
            "code": {
                "title": "One dataset, several estimands, and the cost of choosing afterwards",
                "source": _CODE_ESTIMANDS,
                "explanation": (
                    "Per user, 0.453 of returning and 0.297 of new users are retained: a difference of 0.157, a ratio of 1.528 and an odds ratio of 1.965, three estimands with three values. Weighting by sessions gives a difference of 0.136 and restricting to users with four or more sessions gives 0.152, because both change who is being summarised. Reporting the largest of five null segment effects gives an average 'effect' of 0.0233 and a 'significant' result in 0.122 of studies, against 0.025 for one segment fixed in advance."
                ),
            },
            "practice": [
                "Write the estimand for a question from your own work with all five parts, then name one estimator for it and one alternative estimand that would answer a different question.",
                "In the build notebook's A/B report, the difference in conversion is the primary estimand and the relative lift is secondary. Use delta_method_se from Step 6 to add the odds ratio as a third summary, and compare its interval with the other two.",
                "Rerun the code with 20 segments instead of 5. How large is the average 'largest effect' now, and in what share of studies does it pass 1.96 standard errors?",
                "A dashboard reports the average order value per session. Rewrite it as a per-customer estimand and say which customers each version gives more weight to.",
            ],
            "build_step": 6,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "Sampling distributions",
            "definition": "A sampling distribution is the probability distribution of a statistic across repeated samples of the same design and size from the same population.",
            "application": "Simulating thousands of samples from a known population shows how much a mean or proportion varies and why a single estimate needs a range.",
            "pitfall": "The sampling distribution describes the behaviour of an estimate across samples, not the spread of observations within one sample.",
            "objectives": [
                "Simulate the sampling distribution of any statistic with sampling_distribution from Step 1 of the build and summarise it by bias, standard deviation and RMSE with estimator_summary.",
                "Tell the spread of values within one sample from the spread of an estimate across samples, and predict how each changes as n grows.",
                "Explain why the sample mean of skewed data has a skewed sampling distribution at small n, and compare two estimators of the same quantity by their sampling distributions.",
            ],
            "sections": [
                {
                    "title": "A distribution of estimates, not of data",
                    "body": (
                        "Imagine running the same study again and again: the same population, the same sampling scheme, the same sample size. Each run produces a different sample and therefore a different estimate. The histogram of those estimates, in the limit of infinitely many runs, is the sampling distribution of the estimator. It depends on three things: the population, the design (how units are drawn and how many), and the estimator."
                        "\n\n"
                        "In real work it is never observed, because the study is run once. It has to be derived from theory, such as the central limit theorem or an exact result for the binomial or the t distribution, or approximated from the one sample, which is what the bootstrap does. In a simulation, however, you choose the population, so you can draw thousands of samples and see the sampling distribution directly. That is the purpose of Step 1 of the build notebook: draw a matrix with one sample per row, apply the statistic to each row, and study the resulting column of estimates."
                        "\n\n"
                        "Keep the two distributions apart. The values in one sample spread out like the population does. The estimates across samples spread out much less, by a factor that depends on n."
                    ),
                },
                {
                    "title": "What theory says about the sample mean",
                    "body": (
                        "For n independent draws from a population with mean μ, standard deviation σ and skewness γ, the sample mean x̄ has"
                        "\n\n"
                        "    E[x̄] = μ,     sd(x̄) = σ / √n,     skewness(x̄) = γ / √n"
                        "\n\n"
                        "and by the central limit theorem (x̄ − μ) / (σ / √n) approaches a standard normal distribution as n grows. The first two facts hold for any n; the third shows how slowly the normal approximation can arrive when the population is very skewed."
                        "\n\n"
                        "The code below checks all three on a lognormal population of order values with mean 30.03, sd 33.67 and skewness 4.66. The sd of 5,000 sample means is 11.05, 5.23 and 2.65 at n = 10, 40 and 160, against σ/√n = 10.65, 5.32 and 2.66. The skewness of the means is 1.60, 0.72 and 0.34; the formula 4.66/√n predicts 1.47, 0.74 and 0.37. At n = 10 the sampling distribution of the mean is clearly skewed to the right, so a symmetric interval around x̄ will miss more often on one side than on the other."
                        "\n\n"
                        "Meanwhile the typical sd of the values within a sample stays of the same order as σ at every n, as it must: more data describe individuals more accurately, they do not make individuals less variable."
                    ),
                },
                {
                    "title": "Comparing estimators",
                    "body": (
                        "When two estimators target the same quantity, their sampling distributions are the fair way to compare them. Bias is the gap between the centre of the distribution and the target; the standard deviation is the standard error; and the root mean squared error combines them, RMSE² = bias² + sd². An unbiased estimator is not automatically better: in Step 1 of the build, dividing the sum of squares by n + 1 instead of n − 1 introduces a bias of −0.729 but lowers the RMSE from 1.875 to 1.698 for normal data with σ² = 4 and n = 10."
                        "\n\n"
                        "Efficiency compares variances of unbiased estimators. For Poisson counts the sample mean and the sample variance both estimate λ without bias, yet in Step 1 the variance's sd is 1.998 against the mean's 0.631. For normal data the sample median has a variance about π/2 ≈ 1.57 times the mean's in large samples, so the mean is preferred when the data really are normal."
                        "\n\n"
                        "Comparing estimators of different quantities is a trap. In the code, the median of lognormal order values has a smaller sd than the mean (7.34 against 11.05 at n = 10), but it estimates the population median, which is a different estimand. Precision is only an advantage once the target has been agreed."
                    ),
                },
                {
                    "title": "Simulating it yourself",
                    "body": (
                        "The algorithm behind every simulation in this course is short:"
                        "\n\n"
                        "1. Choose a population you can sample from, with a known value of the estimand."
                        "\n"
                        "2. Draw reps samples of size n at once, as a matrix of shape (reps, n), from a seeded random generator."
                        "\n"
                        "3. Apply the statistic to each row, producing reps estimates."
                        "\n"
                        "4. Summarise the estimates: their mean, bias, sd, RMSE, quantiles and, for intervals, the share that contain the truth."
                        "\n\n"
                        "The cost is proportional to reps × n, and drawing the whole matrix in one call keeps it fast in NumPy. The simulation has its own error. The mean of R estimates has a Monte Carlo standard error of sd/√R, and a simulated probability near p has one of √(p(1 − p)/R): about 0.0015 for a coverage of 0.95 with 20,000 replications, or 0.005 with 2,000. Differences smaller than about two of these are noise, so do not read meaning into the third decimal of a small simulation."
                        "\n\n"
                        "Seeding matters for teaching and for debugging: the same seed reproduces the same samples, and giving two estimators the same seed, as Step 1 does for the Poisson mean and variance, makes their comparison paired, so the difference between them is not blurred by different random samples."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the mean of 25 waiting times",
                "body": (
                    "Waiting times at a help desk are exponential with mean 20 minutes, so their standard deviation is also 20 minutes and a single wait exceeds 26 minutes with probability e^(−26/20) = 0.2725."
                    "\n\n"
                    "A day's sample of 25 waits has a mean whose sampling distribution has centre 20 and standard deviation 20 / √25 = 4.00 minutes. How often does the daily average exceed 26 minutes? The normal approximation gives z = (26 − 20) / 4 = 1.5 and a probability of 0.0668. The exact answer is available here because a sum of exponentials has a gamma distribution, and it is 0.0754."
                    "\n\n"
                    "The lower tail behaves the other way. The normal approximation puts 0.0668 below 14 minutes, while the exact probability is 0.0532. The sampling distribution of the mean is still skewed to the right, with skewness 2 / √25 = 0.40, so the normal approximation underestimates the upper tail and overestimates the lower one."
                    "\n\n"
                    "Two lessons follow. First, the sampling distribution of the mean (sd 4) is five times narrower than the distribution of single waits (sd 20), which is why an alert on one long wait and an alert on a long daily average need different thresholds. Second, with skewed data and n = 25 the normal approximation is useful but visibly imperfect in the tails, which is where decisions about rare events are made."
                ),
            },
            "code": {
                "title": "Sampling distributions of the mean and the median from a skewed population",
                "source": _CODE_SAMPLING,
                "explanation": (
                    "The population has mean 30.03, sd 33.67 and skewness 4.66. The typical sd within one sample stays of the order of σ (23.37, 28.42, 31.19; small skewed samples run low), while the sd of the sample means falls like σ/√n: 11.05, 5.23 and 2.65 against 10.65, 5.32 and 2.66. The skewness of the means drops from 1.60 to 0.72 to 0.34. The medians vary less (7.34 at n = 10) but estimate the population median, a different quantity."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, use sampling_distribution and estimator_summary to compare the sample mean and the sample median as estimators of the centre of a normal population with n = 25. Is the ratio of their variances close to the large-sample value π/2?",
                "Repeat the Poisson comparison of Step 1 with λ = 0.5 and n = 10. Compute the theoretical sds first, then check them by simulation.",
                "Change the code to n = 640. Predict the sd and the skewness of the sample means before running it, using σ/√n and 4.66/√n.",
                "Explain in two sentences why the histogram of one sample cannot show the sampling distribution of its mean.",
            ],
            "build_step": 1,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Standard error",
            "definition": "The standard error is the standard deviation of the sampling distribution of an estimator, estimated in practice from the sample as s divided by the square root of n.",
            "application": "Halving a confidence interval's width for a mean typically requires roughly four times the sample size because the standard error shrinks with the square root of n.",
            "pitfall": "Reporting the standard deviation as the standard error understates precision, since the former describes individual variation and the latter describes estimate variation.",
            "objectives": [
                "Compute plug-in standard errors for a mean, a proportion and a difference of independent estimates, as se_proportion and se_difference do in Step 2 of the build.",
                "Use the square-root law to predict how a standard error and an interval's width change with the sample size.",
                "Tell a standard deviation from a standard error in a report, and state what each mix-up does to the reader's impression of precision and of variability.",
            ],
            "sections": [
                {
                    "title": "From a spread of estimates to a formula",
                    "body": (
                        "The standard error of an estimator is the standard deviation of its sampling distribution. In a simulation it is measured directly; with one real sample it has to be estimated, usually by a formula in which unknown parameters are replaced by their estimates, a plug-in estimate:"
                        "\n\n"
                        "    mean:        SE(x̄) = σ / √n,  estimated by s / √n"
                        "\n"
                        "    proportion:  SE(p̂) = √(p(1 − p) / n),  estimated by √(p̂(1 − p̂) / n)"
                        "\n"
                        "    difference of independent estimates:  SE(a − b) = √(SE_a² + SE_b²)"
                        "\n\n"
                        "The last line follows because the variances of independent quantities add, and it holds for sums as well as differences. Standard errors do not add: two independent estimates with standard errors 1.5 and 2.0 give a difference with standard error 2.50, not 3.5. For two group means the rule gives the unpooled (Welch) standard error √(s_x²/n_x + s_y²/n_y), which Step 2 of the build implements as se_difference."
                        "\n\n"
                        "s/√n is the standard error of a mean only. A median, a ratio, a regression slope or a clustered mean each has its own formula, or none, which is why later steps use the likelihood, the delta method and the bootstrap. The formulas above also assume independent observations; Step 8 shows what happens when they are not."
                    ),
                },
                {
                    "title": "The square-root law",
                    "body": (
                        "Every formula above shrinks like 1/√n. Quadrupling the sample halves the standard error, and a tenfold gain in precision costs a hundredfold increase in data. The code shows it with samples from a population with sd 15: the sample sd stays near 15 (14.34, 15.42, 14.99) while the standard error falls from 1.434 at n = 100 to 0.771 at n = 400 and 0.375 at n = 1,600."
                        "\n\n"
                        "Two consequences matter for planning. First, the returns diminish: going from 100 to 400 observations removes about half of the uncertainty, going from 1,600 to 1,900 removes about 8%. Second, the law needs independence. With clustered data the standard error is governed mainly by the number of clusters, so adding members to existing clusters helps much less than √n suggests, as Step 8 of the build demonstrates with classrooms."
                        "\n\n"
                        "When a sample is a large share of a finite population, sampling without replacement makes the standard error smaller by the finite-population factor √((N − n)/(N − 1)). For a sample of 400 from 100,000 that factor is 0.998 and can be ignored; for 400 from 1,000 it is 0.775, a real gain."
                    ),
                },
                {
                    "title": "Standard deviation or standard error",
                    "body": (
                        "The standard deviation describes how much individual values vary. The standard error describes how much an estimate would vary between repeated samples. For a mean they differ by the factor √n, so with n = 100 the standard deviation is ten times the standard error. Each answers a different question, and each mix-up misleads in its own direction."
                        "\n\n"
                        "Reporting the standard deviation where a standard error is meant makes the estimate look less precise than it is. In Step 2 of the build an interval of mean ± 1.96 sd covers the true mean in 1.000 of 10,000 samples instead of about 0.95: it is ten times too wide, so it understates the precision of the estimate."
                        "\n\n"
                        "Reporting the standard error as if it described individuals does the opposite. It makes individuals look far more alike than they are: in the same step only 0.19 of individual scores lie within mean ± 1.96 SE. Error bars drawn with standard errors are often read this way, which overstates how consistent the individuals are."
                        "\n\n"
                        "The defence is labelling. Every ± and every error bar should say whether it is a standard deviation, a standard error or a confidence interval, and with which n."
                    ),
                },
                {
                    "title": "When plug-in standard errors fail",
                    "body": (
                        "A plug-in standard error inherits the weaknesses of the estimates plugged into it. Three failures are common."
                        "\n\n"
                        "- Degenerate estimates. A sample with no successes has p̂ = 0 and a plug-in standard error of exactly 0, as if the proportion were known perfectly. In Step 2 of the build, with p = 0.02 and n = 50, this happens in 0.364 of samples, matching 0.98⁵⁰. Intervals built on it collapse; Step 4 replaces it with the Wilson interval."
                        "\n"
                        "- Small samples from skewed populations. The sample sd underestimates σ on average even though s² is unbiased, and the more so for skewed data. For two exponential samples of 40 and 60 the plug-in standard error of the difference averages 1.0954, while the simulated sd of the difference is 1.1083 (theory 1.1068)."
                        "\n"
                        "- Dependence. Clustered, repeated or time-ordered observations carry less information than their count suggests, and s/√n is too small. The cure is a standard error built from the independent units, such as cluster means."
                        "\n\n"
                        "None of these failures is visible in the number itself. A standard error is a model-based claim, and checking it by simulation under plausible conditions, as the build does throughout, is the way to find out whether it holds."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how precise is a satisfaction survey?",
                "body": (
                    "A survey asks 400 customers to rate their satisfaction from 1 to 7. The ratings have mean 5.3 and standard deviation 1.2."
                    "\n\n"
                    "The standard error of the mean is 1.2 / √400 = 1.2 / 20 = 0.060, so a 95% interval for the mean rating is 5.3 ± 1.96 × 0.060 = 5.3 ± 0.118. If the report instead wrote 5.3 ± 1.96 × 1.2 = 5.3 ± 2.35 and called it a margin of error, the interval would be 20 times too wide and would suggest that the survey cannot tell a rating of 3 from a rating of 7."
                    "\n\n"
                    "To halve the margin to ±0.059 the survey needs four times as many respondents, 1,600, with standard error 1.2 / 40 = 0.030."
                    "\n\n"
                    "The same survey finds that 62% rate 5 or higher. The standard error of that proportion is √(0.62 × 0.38 / 400) = 0.0243, and the 95% margin is ±0.0476, almost 5 percentage points."
                    "\n\n"
                    "Next quarter a fresh, independent sample of 400 is surveyed, and its mean also has a standard error of about 0.060. The standard error of the change between the two quarters is √(0.060² + 0.060²) = 0.085, not 0.060 and not 0.120. A change in the mean rating smaller than about 1.96 × 0.085 = 0.17 points is within what sampling alone would produce."
                ),
            },
            "code": {
                "title": "Standard deviations, standard errors and the square-root law",
                "source": _CODE_STANDARD_ERROR,
                "explanation": (
                    "The sample sd stays near 15 (14.34, 15.42, 14.99) while the standard error falls from 1.434 to 0.771 to 0.375 as n goes from 100 to 400 to 1,600, roughly halving at each step. Across 10,000 samples of 100 the sample means have sd 1.482, close to 15/√100 = 1.500. Mean ± 1.96 SE covers the true mean in 0.953 of samples; mean ± 1.96 sd covers it in 1.000, ten times wider than needed. A proportion of 0.62 from 100 has standard error 0.0485, and standard errors of 1.5 and 2.0 combine to 2.50, not 3.5."
                ),
            },
            "practice": [
                "Run the plug-in check of Step 2 in the build notebook with p = 0.01 and n = 100. What share of samples report a standard error of zero, and what does 0.99¹⁰⁰ predict?",
                "A paper reports 'mean 52.0 ± 2.1, n = 49' without saying what 2.1 is. Compute the other quantity under each reading, and say which reading changes the conclusions about individual patients.",
                "Use se_difference from Step 2 on pairs of exponential samples of size 10 with means 5 and 6, repeated 20,000 times. Is the plug-in standard error still too small on average, and by how much?",
                "How many respondents are needed for the 95% margin of a proportion near 0.5 to be 2 percentage points?",
            ],
            "build_step": 2,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Confidence intervals",
            "definition": "A confidence interval is a procedure that, under repeated sampling and its assumptions, produces intervals containing the fixed target value at a stated long-run rate.",
            "application": "A 95% interval for a difference in conversion rates accompanies the point estimate so readers can see which effect sizes remain plausible.",
            "pitfall": "Saying there is a 95% probability that the parameter lies inside one computed interval misstates the frequentist guarantee, which is about the procedure's coverage.",
            "objectives": [
                "Construct Wald and Wilson intervals for a proportion and a Wald interval for a difference in proportions, and say which values each rules out.",
                "Compute the exact coverage of a binomial interval method with exact_binomial_coverage from Step 4 and explain the saw-tooth shape of the coverage curve.",
                "State the frequentist guarantee as a property of the procedure across repeated samples, and correct the common misstatements of it.",
            ],
            "sections": [
                {
                    "title": "Inverting the sampling distribution",
                    "body": (
                        "If an estimator is approximately normal around its target with standard error SE, then before the data are collected"
                        "\n\n"
                        "    P(θ̂ − z × SE ≤ θ ≤ θ̂ + z × SE) ≈ 1 − α,     z = 1.960 for α = 0.05"
                        "\n\n"
                        "The random quantities in this statement are the two endpoints, which move from sample to sample; θ is fixed. This is the Wald interval, and it is the template behind most intervals in reports."
                        "\n\n"
                        "A second route leads to the same place and generalises better. A confidence interval can be defined as the set of parameter values that a level-α test would not reject. The Wald interval inverts the Wald test, which uses the standard error estimated at θ̂. The Wilson interval for a proportion inverts the score test, which uses the standard error under each candidate value p, √(p(1 − p)/n), and so never collapses to zero width. The likelihood-ratio interval in the build notebook's Exercise 1 inverts the likelihood-ratio test. All three are 95% intervals by construction, yet they differ in small samples, because the approximations behind them differ. This duality is also why an interval excluding zero and a test rejecting zero at the same level usually agree."
                    ),
                },
                {
                    "title": "What 95% does and does not promise",
                    "body": (
                        "The guarantee is about the procedure. If the study were repeated many times and an interval computed each time, about 95% of those intervals would contain the true value. In the code, 10,000 simulated experiments with true conversion rates of 5% and 6% produce Wald intervals that contain the true difference 0.9506 of the time."
                        "\n\n"
                        "Any single interval either contains the truth or does not. Experiment 1 gives [+0.0002, +0.0288], which happens to contain the true 0.01; nothing in the data says whether it is one of the 95% or one of the 5%. Saying that there is a 95% probability that the parameter lies in this particular interval treats the parameter as random, which needs a prior distribution and a Bayesian analysis (lesson 10)."
                        "\n\n"
                        "What can be said about one interval is that it collects the values compatible with the data at the 5% level. Experiment 1 is compatible with true differences of 0.005, 0.01 and 0.02 and incompatible with 0 and with 0.03. The interval also does not promise that 95% of future estimates will fall inside it; a prediction interval for a future estimate is wider, because both estimates are uncertain."
                    ),
                },
                {
                    "title": "Wald, Wilson and exact coverage",
                    "body": (
                        "For a proportion, coverage can be computed exactly instead of simulated. The number of successes K is binomial, with only n + 1 possible values, so"
                        "\n\n"
                        "    coverage(p) = Σ over k = 0, …, n of P(K = k) × [p lies in CI(k)]"
                        "\n\n"
                        "which exact_binomial_coverage implements in Step 4 of the build. With n = 30 the results for nominal 95% intervals are striking. The Wald interval covers only 0.260 at p = 0.01 and 0.782 at p = 0.05, and averages 0.887 over p from 0.01 to 0.99: it is too narrow for rare events, where p̂ is often 0 or close to it. The Wilson interval averages 0.953 with a minimum of 0.924. The Clopper–Pearson interval, built from exact binomial tail probabilities, never drops below 0.95 (minimum 0.954) and averages 0.974: it is guaranteed but wider than necessary."
                        "\n\n"
                        "The coverage curves are saw-toothed. Because K is discrete, the set of k whose interval contains p changes only when p crosses an interval endpoint, and at each crossing the coverage jumps. Nominal 95% for a discrete outcome is therefore always an approximation, and a method should be judged by its average and its worst case over the plausible values of p."
                    ),
                },
                {
                    "title": "Choosing and reading an interval",
                    "body": (
                        "For a single proportion, the Wilson interval is a sound default: its coverage stays close to the nominal level across p, it is never empty and it stays inside [0, 1]. Brown, Cai and DasGupta's widely cited 2001 review of binomial intervals found the Wald interval's coverage erratic even for fairly large n and recommended alternatives such as the Wilson interval. Clopper–Pearson suits settings that demand guaranteed coverage, at the price of width. The Wald interval is acceptable only when n p (1 − p) is comfortably large, and it should never be used when k is 0 or n."
                        "\n\n"
                        "For differences of two proportions with thousands of observations per arm, as in most online experiments, the Wald interval for the difference behaves well; in the code its coverage is 0.9506 with 2,000 users per arm. The build notebook's A/B report confirms 0.949 on 2,000 fresh experiments with 3,000 users per arm."
                        "\n\n"
                        "Reading an interval means reading both ends in the units that matter. An interval for a lift from 0.2 to 2.8 points says that the effect is positive and could be small or moderate; whether it excludes zero is only one of the things it says. Its width shows how much the study has pinned down, which a p-value alone does not."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: an interval for a difference in conversion",
                "body": (
                    "Two versions of a sign-up page each receive 2,400 visitors. Version A converts 120 (5.0%) and version B converts 156 (6.5%). The estimated difference is 1.5 percentage points."
                    "\n\n"
                    "The two arms are independent, so their variances add:"
                    "\n\n"
                    "    var A = 0.050 × 0.950 / 2400 = 1.979 × 10⁻⁵"
                    "\n"
                    "    var B = 0.065 × 0.935 / 2400 = 2.532 × 10⁻⁵"
                    "\n"
                    "    SE = √(1.979 × 10⁻⁵ + 2.532 × 10⁻⁵) = 0.00672"
                    "\n\n"
                    "The 95% Wald interval is 0.0150 ± 1.96 × 0.00672 = 0.0150 ± 0.0132, from 0.18 to 2.82 percentage points."
                    "\n\n"
                    "How to read it: differences from about 0.2 to 2.8 points are compatible with these data at the 5% level. Zero is outside, so a test of no difference would reject at 0.05; but a lift as small as 0.2 points, which may not pay for the redesign, is inside, and so is a lift of almost 3 points. The margin, 1.32 points, is almost as large as the estimate itself, which is a fair summary of how much 4,800 visitors can tell."
                    "\n\n"
                    "How not to read it: 'there is a 95% probability that the true lift is between 0.18 and 2.82 points'. The 95% describes how often this procedure captures the true difference over repeated experiments, not the chance that this particular interval does."
                ),
            },
            "code": {
                "title": "Coverage of the Wald interval for a difference in conversion rates",
                "source": _CODE_CONFIDENCE,
                "explanation": (
                    "Over 10,000 simulated experiments with true rates of 5% and 6% and 2,000 users per arm, the Wald interval contains the true difference 0.01 in 0.9506 of them, with an average width of 0.0282. Only 0.277 of the intervals exclude zero, although the effect is real. Each single interval either contains 0.01 or not: experiment 1, [+0.0002, +0.0288], is compatible with differences of 0.005, 0.01 and 0.02 but not with 0 or 0.03."
                ),
            },
            "practice": [
                "In Step 4 of the build notebook, recompute the coverage curves for n = 100 and n = 1,000. Does the Wald interval's worst-case coverage approach 0.95 as n grows?",
                "Compute the Wilson and Wald intervals for 2 successes in 40 trials with wilson_interval and wald_interval from Step 4, and say which plausible values the Wald interval misses.",
                "Rewrite this sentence correctly: 'There is a 95% chance that the true lift is between 0.2 and 2.8 points.'",
                "Use exact_binomial_coverage to find a sample size at which the Wald interval covers at least 0.93 at p = 0.1, and compare the Wilson interval at the same n.",
            ],
            "build_step": 4,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Bootstrap intervals",
            "definition": "A bootstrap interval approximates the sampling distribution by resampling the observed data with replacement and recomputing the statistic many times, without a closed-form model.",
            "application": "For a median, a ratio of sums or an interquartile range, a percentile or bias-corrected bootstrap gives an interval where the textbook formula is unavailable.",
            "pitfall": "Bootstrapping rows from clustered or time-ordered data as if they were independent breaks the dependence and produces intervals that are far too narrow.",
            "objectives": [
                "Resample each group of a design separately with bootstrap_groups and turn the replicates into percentile and basic intervals with bootstrap_intervals, as in Step 7 of the build.",
                "Explain when the percentile and basic intervals agree, why they are mirror images when the replicates are skewed, and why the basic interval can contain impossible values.",
                "Recognise data whose dependence a row-by-row bootstrap destroys, and resample clusters or blocks instead.",
            ],
            "sections": [
                {
                    "title": "The plug-in principle",
                    "body": (
                        "The bootstrap replaces the unknown population by the next best thing, the sample itself. Drawing n values with replacement from the sample imitates drawing a new sample from the population, and recomputing the statistic on many such resamples produces replicates whose spread approximates the spread of the sampling distribution. Nothing in the recipe depends on the statistic: a median, an interquartile range, a ratio of sums or a correlation are handled exactly like a mean."
                        "\n\n"
                        "Formulas exist for some of these, and the build uses them where they apply: the delta method of Step 6 gives a standard error for a ratio of sums, and order statistics give a distribution-free interval for a median. The bootstrap's appeal is that one procedure covers all of them. Its price is that it trusts the sample to represent the population's shape, which fails for very small n, for heavy tails, for statistics that depend on extremes such as the maximum, and for dependent data."
                        "\n\n"
                        "The number of resamples B controls only the Monte Carlo error, not the statistical one. A few hundred replicates estimate a standard error well; interval endpoints sit in the tails and need a few thousand. The cost is B times the cost of the statistic, which vectorised code keeps small."
                    ),
                },
                {
                    "title": "Percentile and basic intervals",
                    "body": (
                        "Let θ̂ be the estimate and q_lo, q_hi the 2.5% and 97.5% quantiles of the replicates θ̂*. Two simple intervals follow:"
                        "\n\n"
                        "    percentile:  [q_lo, q_hi]"
                        "\n"
                        "    basic:       [2θ̂ − q_hi, 2θ̂ − q_lo]"
                        "\n\n"
                        "The basic interval assumes that the deviations θ̂* − θ̂ behave like the unknown deviations θ̂ − θ. Rearranging q_lo − θ̂ ≤ θ̂ − θ ≤ q_hi − θ̂ for θ gives its formula. The percentile interval takes the replicates at face value. When the replicates are symmetric around θ̂ the two coincide; when they are skewed they are mirror images of each other around θ̂."
                        "\n\n"
                        "Each has a structural property worth knowing. The percentile interval respects monotone transformations: the percentile interval for log θ is the log of the one for θ. The basic interval does not, and it can leave the parameter space: in the code, the basic interval for an interquartile range of 20.52 runs from −11.94 to 28.82, although an IQR cannot be negative, while the percentile interval is [12.22, 52.98]. Refinements such as the bias-corrected and accelerated (BCa) and the studentised bootstrap adjust for bias and skewness, and scipy.stats.bootstrap offers the percentile, basic and BCa methods."
                    ),
                },
                {
                    "title": "How well do they cover?",
                    "body": (
                        "Only a simulation can say, and Step 7 of the build runs one: 2,000 datasets of size 30 from skewed populations, each bootstrapped 1,000 times. For the mean of lognormal data the percentile interval covers 0.862, the basic interval 0.839 and the ordinary t interval 0.867. For the standard deviation of exponential data the order flips: the basic interval covers 0.805 and the percentile interval 0.771. Every nominal 95% interval falls short; with 2,000 datasets these coverages have Monte Carlo standard errors of about 0.008 to 0.009."
                        "\n\n"
                        "Three conclusions follow. The bootstrap is not a cure for small samples: with 30 observations from a skewed population the sample rarely contains the rare large values that drive the population mean and sd, and resampling cannot invent them. Neither simple interval dominates the other; the better one depends on the statistic and the population. And for a mean, the bootstrap brought no gain over the t interval here."
                        "\n\n"
                        "This is why the build measures coverage instead of trusting the method. When the stakes are high, simulate data that resemble yours, run the full procedure on each simulated dataset, and report the coverage you find alongside the interval."
                    ),
                },
                {
                    "title": "Respect the design: groups, clusters and time",
                    "body": (
                        "The bootstrap must imitate how the data were produced. Three cases cover most practice."
                        "\n\n"
                        "- Groups of fixed size, such as the arms of an experiment, are resampled separately, so each bootstrap dataset keeps the design's n_A and n_B. bootstrap_groups in Step 7 does this; for the relative lift of the build's A/B data it gives a standard error of 0.1103, close to the delta method's 0.1084."
                        "\n"
                        "- Clusters, such as pupils in classes or sessions of one user, are resampled whole. Step 8 of the build shows that resampling pupils reproduces the naive standard error, 0.671, while resampling classes gives 1.659."
                        "\n"
                        "- Time series are resampled in blocks of consecutive observations, which keep the short-range dependence inside each block."
                        "\n\n"
                        "The code shows the time-series case. For 200 values with autocorrelation 0.7, the true standard deviation of the mean is 0.232. Resampling single values gives 0.087, far too small, because it treats 200 correlated values as 200 independent ones. A moving-block bootstrap with blocks of 20 gives 0.211. The direction depends on the sign of the dependence: positive correlation within clusters or over time, by far the usual case, makes the row bootstrap too narrow."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a bootstrap interval for a median",
                "body": (
                    "Eleven delivery times, in minutes, sorted: 12, 14, 15, 17, 18, 21, 24, 29, 35, 48, 66. The median is the sixth value, 21."
                    "\n\n"
                    "Resampling 11 values with replacement 10,000 times and taking the median of each resample produces replicates that can only be data values, so there are just 11 distinct replicate medians; 21 itself is the median of 0.242 of the resamples. The 2.5% and 97.5% quantiles of the replicates are 15 and 35."
                    "\n\n"
                    "    percentile interval: [15, 35]"
                    "\n"
                    "    basic interval: [2 × 21 − 35, 2 × 21 − 15] = [7, 27]"
                    "\n\n"
                    "The long right tail of the data makes the replicates skewed to the right, and the two intervals are mirror images around 21. The basic interval reaches down to 7 minutes, below the fastest delivery ever observed, while the percentile interval stays within the data and follows their long right tail."
                    "\n\n"
                    "A distribution-free check exists for the median. The interval from the 3rd to the 9th smallest value, [15, 35], contains the population median with probability 1 − 2 × P(Bin(11, 0.5) ≤ 2) = 0.935, whatever the population's shape. Here it coincides with the percentile interval, and its exact confidence level, 0.935 rather than 0.95, is a reminder that with 11 values the data cannot support a precise 95% statement."
                ),
            },
            "code": {
                "title": "Percentile and basic intervals, and a bootstrap that ignores time order",
                "source": _CODE_BOOTSTRAP,
                "explanation": (
                    "For 25 delivery times the median, 29.91, has percentile interval [20.29, 37.69] and basic interval [22.13, 39.52]. For the IQR, 20.52, the basic interval [-11.94, 28.82] reaches impossible negative values while the percentile interval [12.22, 52.98] does not. For 200 positively autocorrelated values the true sd of the mean is 0.232; resampling single values gives 0.087, far too small, while a moving-block bootstrap with blocks of 20 gives 0.211."
                ),
            },
            "practice": [
                "In Step 7 of the build notebook, rerun bootstrap_coverage for the median of lognormal data with n = 30 (the true median is 1). Which of the percentile and basic intervals covers better?",
                "Use bootstrap_groups from Step 7 to compute a percentile interval for the ratio of two group medians, resampling each group separately.",
                "Change the block length in the code from 20 to 5 and to 50. How does the block bootstrap's standard error change, and why?",
                "Find a small dataset for which the basic bootstrap interval for the standard deviation contains negative values, and explain why the percentile interval cannot.",
            ],
            "build_step": 7,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Hypothesis-test logic",
            "definition": "A hypothesis test compares an observed statistic with the distribution expected under a null model, asking how unusual the result would be if the null were true.",
            "application": "A test of whether a new checkout flow changes conversion starts from a null of no difference and computes the probability of a result at least as extreme.",
            "pitfall": "Treating a non-significant result as evidence that the null is true confuses absence of evidence with evidence of absence.",
            "objectives": [
                "Set up a null model, a test statistic and its null distribution, and compute a p-value both by simulation and from a reference distribution.",
                "Run a likelihood-ratio test with lr_test from Step 5 of the build and compare it with the Wald, score and exact tests on the same data.",
                "Explain, with a power calculation and a confidence interval, why a non-significant result is not evidence that the null hypothesis is true.",
            ],
            "sections": [
                {
                    "title": "Four ingredients",
                    "body": (
                        "Every test has the same structure."
                        "\n\n"
                        "1. A null model: a fully specified description of how the data would be generated if nothing interesting were happening. For two checkout flows it is 'both convert at the same rate', with that shared rate estimated from the pooled data."
                        "\n"
                        "2. A test statistic that measures departure from the null in the direction of interest, such as the difference in conversion or a z or likelihood-ratio statistic."
                        "\n"
                        "3. The distribution of that statistic when the null model is true."
                        "\n"
                        "4. A rule: compute the probability, under the null, of a statistic at least as extreme as the observed one, and reject if it is at most a level α chosen in advance."
                        "\n\n"
                        "The code applies the recipe literally. Flow A converts 200 of 2,000 users and flow B 236 of 2,000, a difference of 0.0180. Under the null both share the pooled rate 0.1090. Simulating 100,000 experiments from that null model, 0.0707 show a difference at least as large in either direction. That share is the p-value, and it matches the normal approximation, z = 1.827, closely. Two-sided tests count extreme results in both directions; a one-sided test needs a direction stated before the data are seen."
                    ),
                },
                {
                    "title": "Reference distributions: simulated, exact and asymptotic",
                    "body": (
                        "The null distribution can be obtained in three ways. Simulation, as in the code, works for any statistic whose null model can be sampled; permutation tests, covered in the Hypothesis Testing course, are a simulation that needs no parametric model. Exact distributions are available in a few cases, such as the binomial for a count of successes or the t distribution for a normal mean. Asymptotic distributions hold approximately for large n: z statistics are compared with the standard normal, and likelihood-ratio statistics with χ²."
                        "\n\n"
                        "The likelihood-ratio statistic compares the best fit anywhere with the best fit under the null:"
                        "\n\n"
                        "    Λ = 2 [ℓ(θ̂) − ℓ(θ₀)],     approximately χ² with 1 degree of freedom under H₀"
                        "\n\n"
                        "Step 5 of the build tests p = 0.5 for 7 successes in 20 trials. The LR, Wald and score tests give p-values of 0.176, 0.160 and 0.180, and the exact binomial test 0.263. They agree on the decision but not on the number, because n = 20 is small. The same step shows a more serious gap: for a normal mean with n = 5, the LR test with its χ² reference rejects a true null 0.0897 of the time instead of 0.05. The asymptotic distribution is a claim that needs checking at your sample size."
                    ),
                },
                {
                    "title": "Absence of evidence is not evidence of absence",
                    "body": (
                        "A test that does not reject says only that the data are compatible with the null model. They are usually compatible with many other values too. In the checkout example, the 95% interval for the difference runs from −0.13 to 3.73 percentage points: no effect is plausible, and so is a lift of more than 3 points."
                        "\n\n"
                        "Power makes the point quantitative. If the new flow truly adds two points to a 10% baseline, an experiment with 2,000 users per arm is still not significant in 0.475 of runs, according to the simulation at the end of the code. A non-significant result is then only about twice as likely when there is no effect (probability 0.95) as when the two-point lift is real (0.475), which is weak evidence either way and cannot settle the question."
                        "\n\n"
                        "Two tools address the question that is usually meant. The confidence interval shows which effects the data rule out; if every value inside it is too small to matter, the effect can be called negligible. Equivalence testing makes this formal: it specifies a margin of practical irrelevance in advance and tests whether the effect lies within it, reversing the roles of the hypotheses. Either way, the claim 'no effect' needs a stated margin and a design with enough power to detect effects beyond it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: did the new checkout flow change conversion?",
                "body": (
                    "Flow A converts 200 of 2,000 users (10.0%) and flow B 236 of 2,000 (11.8%), a difference of 1.8 percentage points."
                    "\n\n"
                    "Null model: both flows convert at one shared rate, estimated by pooling: 436 / 4,000 = 0.109. Under that model the difference in sample proportions has standard error"
                    "\n\n"
                    "    SE₀ = √(0.109 × 0.891 × (1/2000 + 1/2000)) = 0.00986"
                    "\n\n"
                    "so the test statistic is z = 0.018 / 0.00986 = 1.83, and the two-sided p-value is 2 × P(Z ≥ 1.83) = 0.068. At α = 0.05 the null is not rejected."
                    "\n\n"
                    "That is where many reports stop, wrongly concluding that the flows convert equally. The 95% interval for the difference uses the unpooled standard error, 0.00985, and runs from −0.13 to 3.73 percentage points. The data are compatible with flow B being very slightly worse, and with it being better by more than three points, which could be worth a great deal."
                    "\n\n"
                    "The honest conclusion is that this experiment is inconclusive: it neither shows an effect at the 5% level nor rules out an important one. The next step is a power calculation (lesson 8) for the smallest lift that would justify the change, followed by a larger experiment if that lift matters."
                ),
            },
            "code": {
                "title": "A test by simulation from the null model, and how often a real effect goes unnoticed",
                "source": _CODE_TEST_LOGIC,
                "explanation": (
                    "The observed difference is 0.0180 and the pooled rate 0.1090, so z = 1.827. Of 100,000 experiments simulated from the null model, 0.0707 differ by at least as much in either direction, which is the simulated p-value. The null differences have sd 0.00984, matching the formula's 0.00985. When the new flow truly adds two points, 0.475 of experiments of this size are still not significant."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, run lr_test for 14 successes in 40 trials against p = 0.5 and compare the statistic and p-value with those for 7 in 20. Why do they change although p̂ does not?",
                "Rerun the simulated null distribution in the code with 4,000 users per arm and the same observed rates (10.0% and 11.8%). What happens to z and to the p-value?",
                "Write the null model, the test statistic and the reference distribution for a test of whether the mean basket value changed between two independent weeks of orders.",
            ],
            "build_step": 5,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "p-values",
            "definition": "A p-value is the probability, under the null model, of observing a test statistic at least as extreme as the one computed, and it is not the probability that the null is true.",
            "application": "A p-value of 0.03 means that results this extreme would occur about 3% of the time if the null held, which the report should state alongside the effect size and interval.",
            "pitfall": "Comparing p-values across studies or treating a smaller p-value as a larger effect ignores sample size and the scale of the measured outcome.",
            "objectives": [
                "Define a p-value precisely and show by simulation that p-values are uniformly distributed when the null model is true and the test is calibrated.",
                "Explain, with two studies of different sizes, why a smaller p-value does not mean a larger effect.",
                "Detect a miscalibrated test from its rejection rate under the null with rejection_rate from Step 5 of the build, and report a p-value together with the estimate and its interval.",
            ],
            "sections": [
                {
                    "title": "What a p-value is, and what it is not",
                    "body": (
                        "For a test statistic T with observed value t, the p-value is"
                        "\n\n"
                        "    p = P(T at least as extreme as t | the null model is true)"
                        "\n\n"
                        "where 'extreme' is fixed in advance: large values for a one-sided test, large absolute values for a two-sided one. The conditioning is the whole point. The p-value is computed in a world where the null model holds, and it measures how surprising the data would be in that world."
                        "\n\n"
                        "It is therefore not the probability that the null hypothesis is true, which would require a prior probability for the null and a Bayesian calculation. It is not the probability that the result is due to chance, a phrase that quietly makes the same mistake. It is not the probability of a false positive for this study, and 1 − p is not the probability that the alternative is true or that the result will replicate."
                        "\n\n"
                        "It also depends on everything in the null model, not only on the hypothesis of interest: independence, the distributional form, the absence of selection. A small p-value says that the data and the null model fit badly, and the misfit can come from any of those assumptions as well as from a real effect. The American Statistical Association's 2016 statement on p-values made the same points for a general audience."
                    ),
                },
                {
                    "title": "Calibration: uniform under the null",
                    "body": (
                        "If the null model is true and the test statistic has a continuous distribution that the test uses correctly, the p-value is uniformly distributed on [0, 1]:"
                        "\n\n"
                        "    P(p ≤ u | H₀) = u     for every u between 0 and 1"
                        "\n\n"
                        "This is what makes the rule 'reject when p ≤ 0.05' have a 5% type I error rate. The code checks it with 100,000 one-sample t-tests on normal data with a true mean of 0: the shares of p-values at most 0.01, 0.03, 0.05 and 0.5 are 0.0097, 0.0301, 0.0500 and 0.4989. So a p-value of 0.03 really means that 3% of null studies would produce a result at least this extreme."
                        "\n\n"
                        "Uniformity is a property to verify, not to assume. Step 5 of the build measures rejection rates under the null with rejection_rate, and finds that the likelihood-ratio test for a normal mean with the χ² reference rejects 0.0897 of the time at n = 5: its p-values are too small. Discrete tests, such as the exact binomial test, have the opposite tendency, P(p ≤ u) ≤ u, because only certain p-values are attainable. Under an alternative, p-values pile up near zero, and the faster they do, the more powerful the test."
                    ),
                },
                {
                    "title": "p-values mix effect size with sample size",
                    "body": (
                        "A z statistic is an estimate divided by its standard error, and the standard error shrinks like 1/√n. The same effect therefore produces ever smaller p-values as the sample grows, and a tiny effect becomes 'highly significant' in a big enough sample. The code compares two studies. The large one, with 200,000 users per arm, finds a lift of 0.3 percentage points with p = 0.0017. The small one, with 500 users per arm, finds a lift of 4.0 points with p = 0.0516. The smaller p-value belongs to an effect more than ten times smaller."
                        "\n\n"
                        "Ranking results by p-value, or comparing p-values across studies, therefore ranks a mixture of effect size, noise and sample size. Effects are compared by their estimates and intervals, on a scale that matters for the decision. Nor does the difference between a significant and a non-significant result say that the two effects differ; that claim needs its own estimate and test of the difference."
                        "\n\n"
                        "Good reports give the exact p-value (p = 0.03, not p < 0.05), the estimate with its units, its interval, and the number of tests that were run. With those four, a reader can judge both the size and the reliability of the effect; with the p-value alone, they can judge neither."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what p = 0.03 does and does not say",
                "body": (
                    "A two-sided test reports p = 0.03 for a lift in conversion. A two-sided p-value of 0.03 corresponds to a z statistic of |z| = 2.170: the estimated lift is 2.17 standard errors away from zero."
                    "\n\n"
                    "What it says: if the true lift were zero and every assumption of the test held, results at least this far from zero, in either direction, would occur in about 3% of such experiments. The simulation in the code confirms that calibrated p-values behave this way: under the null, 0.0301 of p-values are at most 0.03."
                    "\n\n"
                    "What it does not say depends on things the p-value hides. Suppose the same estimated lift had come from a quarter of the sample. The standard error doubles, z falls to 1.085 and p rises to 0.278, with an identical estimate of the effect. With four times the sample instead, z = 4.340 and p = 0.000014. The p-value moved from 0.278 to 0.03 to 0.000014 while the estimated effect stayed exactly the same."
                    "\n\n"
                    "Nor does p = 0.03 mean a 3% chance that the null is true, or a 97% chance that the lift is real. Those probabilities depend on how plausible a real lift was before the experiment, which the p-value does not use. Report the lift, its interval and p = 0.03 together, and the reader can see what was estimated and how firmly."
                ),
            },
            "code": {
                "title": "Calibrated p-values and the sample-size trap",
                "source": _CODE_P_VALUES,
                "explanation": (
                    "Under a true null, 100,000 one-sample t-tests with n = 30 give P(p ≤ 0.01) = 0.0097, P(p ≤ 0.03) = 0.0301, P(p ≤ 0.05) = 0.0500 and P(p ≤ 0.5) = 0.4989: the p-values are uniform, as a calibrated test requires. The large study's lift of 0.3 points has p = 0.0017 and the small study's lift of 4.0 points has p = 0.0516, so the smaller p-value belongs to the much smaller effect."
                ),
            },
            "practice": [
                "Use rejection_rate from Step 5 of the build notebook to estimate P(p ≤ 0.01) and P(p ≤ 0.05) for the Bernoulli likelihood-ratio test of p = 0.3 with n = 20 when the null is true. How close are they to 0.01 and 0.05, and why might a discrete test differ?",
                "Compute the p-value for a lift of 0.3 points from a 10% baseline with 2,000,000 users per arm, and for a lift of 4 points with 100 users per arm. Which is 'more significant', and which would matter more to a business?",
                "Rewrite 'p = 0.03, so there is only a 3% chance that the result is due to chance' as a correct sentence.",
            ],
            "build_step": 5,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Power",
            "definition": "Statistical power is the probability that a test rejects the null when a specified alternative effect is true, and it grows with sample size, effect size and lower measurement noise.",
            "application": "A power calculation before an experiment determines the sample needed to detect a two-point lift with the chosen alpha and a target power of 0.80.",
            "pitfall": "Computing power after seeing a non-significant result from the observed effect is circular and gives the illusion of a principled explanation.",
            "objectives": [
                "Compute the sample size for comparing two proportions from the baseline rate, the effect, alpha and the target power, and check it by simulation.",
                "Estimate the power of any test with rejection_rate from Step 5 of the build, and describe how power depends on sample size, effect size and noise.",
                "Explain why 'observed power' computed after a non-significant result is a function of the p-value and adds no information.",
            ],
            "sections": [
                {
                    "title": "Power is a rejection rate",
                    "body": (
                        "Power is the probability that a test rejects the null hypothesis when a specified alternative is true. Like the type I error rate, it is a rejection rate, and the same simulation measures both: draw many datasets under the alternative, run the test on each, and count the rejections. Step 5 of the build does this with rejection_rate. For the likelihood-ratio test of p = 0.3, the power against a true p of 0.5 is 0.418 with 20 observations, 0.841 with 50 and 0.990 with 100."
                        "\n\n"
                        "For a z test with standard error SE and a true effect δ, power has a simple approximation:"
                        "\n\n"
                        "    power ≈ Φ(δ / SE − z_(1−α/2))"
                        "\n\n"
                        "where Φ is the standard normal distribution function. Everything that increases δ/SE increases power: a larger effect, a larger sample (SE falls like 1/√n), less noise in the outcome, a better design such as pairing or adjusting for a pre-experiment covariate. A smaller α moves the threshold out and lowers power. Power is not a property of a test alone but of a test, a design and an assumed true effect together, which is why a power statement must name all three."
                    ),
                },
                {
                    "title": "Sample size for two proportions",
                    "body": (
                        "Solving the power condition for n gives the usual formula for two arms of equal size, with p₁ the baseline rate, p₂ the rate under the alternative and p̄ their average:"
                        "\n\n"
                        "    n per arm = [ z_(1−α/2) √(2 p̄ (1 − p̄)) + z_(1−β) √(p₁(1 − p₁) + p₂(1 − p₂)) ]² / (p₂ − p₁)²"
                        "\n\n"
                        "With α = 0.05 and power 0.80 the two z values are 1.960 and 0.8416. For a baseline of 10% and a two-point lift to 12%, the formula asks for 3,841 users per arm, and the simulation in the code confirms a power of 0.804 at that size, 0.509 at half of it and 0.978 at double."
                        "\n\n"
                        "The baseline matters as much as the lift. The same two-point lift from 30% to 32% needs 8,394 users per arm, because the variance p(1 − p) is larger near 0.5. A one-point lift from 10% to 11% needs 14,751 per arm, about 3.8 times as many as the two-point lift: halving the effect roughly quadruples the sample. A requirement such as 'detect a two-point lift' is therefore incomplete until it states the baseline rate, α, the power and whether the test is one- or two-sided."
                    ),
                },
                {
                    "title": "Choosing the effect to detect",
                    "body": (
                        "The effect in a power calculation should be the smallest effect that would change a decision, not the effect one hopes to find. A redesign that costs money is worth shipping only above some lift; that lift is the one to power for. Using an optimistic effect, or the estimate from a small pilot study, produces underpowered experiments, because pilot estimates that looked promising tend to be overestimates."
                        "\n\n"
                        "Underpowered studies do more harm than wasting time. When their results are significant, the estimate must have landed far from zero to cross the threshold, so significant estimates from low-power designs systematically exaggerate the true effect. If a test has 25% power and the effect is real, the significant estimates are on average considerably larger than the truth, and an occasional significant estimate can even have the wrong sign."
                        "\n\n"
                        "Power also guides when not to run a study. If the traffic available in a month gives 30% power for the smallest effect worth detecting, the experiment will most likely end inconclusive, and the useful options are a longer test, a more sensitive metric, variance reduction, or a decision made on other grounds."
                    ),
                },
                {
                    "title": "Why observed power is circular",
                    "body": (
                        "After a non-significant result, it is tempting to compute the power of the test using the observed effect as if it were the true one, and to explain the failure by low power. This 'observed' or 'post-hoc' power is a fixed function of the p-value. For a two-sided z test, an observed |z| corresponds to observed power"
                        "\n\n"
                        "    Φ(|z| − 1.96) + Φ(−|z| − 1.96)"
                        "\n\n"
                        "and |z| is determined by p. The code evaluates it: p = 0.05 gives an observed power of 0.500, p = 0.20 gives 0.249 and p = 0.50 gives 0.104. Every non-significant result therefore has an observed power below about one half, whatever the design or the truth. Reporting it adds nothing to the p-value, and using it to argue that the effect probably exists but was missed is circular."
                        "\n\n"
                        "Two better answers exist. Before the study, compute power for the smallest effect of interest. After the study, report the confidence interval: it shows directly which effects the data rule out and which remain possible, which is the question observed power pretends to answer."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: planning a checkout experiment",
                "body": (
                    "A shop converts 10% of visitors at checkout. A new flow is worth building only if it adds at least two percentage points. The test will be two-sided at α = 0.05, with 80% power."
                    "\n\n"
                    "With p₁ = 0.10, p₂ = 0.12 and p̄ = 0.11:"
                    "\n\n"
                    "    n = [1.960 × √(2 × 0.11 × 0.89) + 0.8416 × √(0.10 × 0.90 + 0.12 × 0.88)]² / 0.02² = 3,840.8"
                    "\n\n"
                    "so the experiment needs 3,841 visitors per arm, 7,682 in total."
                    "\n\n"
                    "If the shop can send only 1,500 visitors to each arm, the same calculation run backwards gives a power of about 0.417 against a true two-point lift: more often than not the experiment would end non-significant even though the flow works."
                    "\n\n"
                    "Two variations show what drives the number. A shop with a 30% baseline needs 8,394 visitors per arm for the same two-point lift, because outcomes near 50% are noisier. A shop that wants to detect a one-point lift from 10% needs 14,751 per arm, about 3.8 times as many as for two points."
                    "\n\n"
                    "The plan should be written down before the experiment starts: baseline 10%, minimum effect two points, α = 0.05 two-sided, power 0.80, 3,841 per arm. If the result is not significant, the confidence interval, not a recomputed power, shows whether a two-point lift has been ruled out."
                ),
            },
            "code": {
                "title": "Sample size by formula, power by simulation, and observed power",
                "source": _CODE_POWER,
                "explanation": (
                    "The formula asks for 3841 users per arm to detect 10% against 12% with 80% power at α = 0.05. The simulation agrees: power 0.509 with 1920 users per arm, 0.804 with 3841 and 0.978 with 7682. 'Observed power' computed from the p-value alone is 0.500 at p = 0.05, 0.249 at p = 0.20 and 0.104 at p = 0.50: it restates the p-value and cannot explain a non-significant result."
                ),
            },
            "practice": [
                "Use rejection_rate from Step 5 of the build notebook with the two-arm likelihood-ratio test of the A/B report section to estimate the power for 10% against 12% with 2,000 users per arm. Compare it with the normal approximation.",
                "How many users per arm are needed to detect 30% against 33% with 90% power at α = 0.05, two-sided? Check the answer by simulation.",
                "A colleague reports 'observed power 0.25' for a non-significant two-sided z test. Roughly what p-value did they find, and what should they report instead?",
            ],
            "build_step": 5,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "Multiple comparisons",
            "definition": "Multiple comparisons arise when several hypotheses are tested, because the chance of at least one false positive increases with the number of tests.",
            "application": "Testing twenty independent metrics at alpha 0.05 without adjustment yields about a 64% chance of a false positive somewhere in the set.",
            "pitfall": "Applying a correction to every exploratory comparison controls the family-wise error rate but can be so conservative that real effects are missed, so the analysis plan matters.",
            "objectives": [
                "Compute the family-wise error rate for m independent null tests and confirm it by simulation, as Step 5 of the build does for 20 metrics.",
                "Apply the Bonferroni correction and quantify its cost in power and in sample size for a real effect.",
                "Separate confirmatory from exploratory comparisons in an analysis plan, and report exploratory results with the number of comparisons made.",
            ],
            "sections": [
                {
                    "title": "Why the error rate grows",
                    "body": (
                        "Each test at level α has probability α of a false positive when its null is true. With m independent tests whose nulls are all true, the probability that at least one rejects is"
                        "\n\n"
                        "    FWER = 1 − (1 − α)^m"
                        "\n\n"
                        "the family-wise error rate. At α = 0.05 it is 0.226 for 5 tests, 0.642 for 20 and 0.994 for 100. The expected number of false positives is m × α, one in twenty tests. Step 5 of the build simulates 20 null metrics and finds a family-wise rate of 0.6420 against the theoretical 0.6415."
                        "\n\n"
                        "The formula carries two assumptions. All nulls are true: if some metrics really changed, the chance of at least one false positive among the others is smaller, because fewer nulls remain. And the tests are independent: real metrics such as sessions, page views and revenue are positively correlated, and positively correlated tests tend to raise their false alarms together. The expected number of false positives stays m × α, but they cluster in fewer studies, so the probability of at least one is lower than the independent-test value. The headline 64% describes independent tests; it is neither a law nor an upper bound, since other forms of dependence can give more."
                        "\n\n"
                        "Multiplicity also arises without anybody counting tests: several outcome definitions, several time windows, subgroups examined after the fact, and repeated looks at accumulating data each add comparisons."
                    ),
                },
                {
                    "title": "Bonferroni and family-wise control",
                    "body": (
                        "The Bonferroni correction tests each of m hypotheses at level α/m. By the union bound, the probability that any true null is rejected is at most m × α/m = α, whatever the dependence between the tests. For 20 tests the per-test level is 0.0025, and with independent tests the family-wise rate becomes 1 − (1 − 0.0025)²⁰ = 0.0488. The build's simulation gives 0.0517 and the lesson's code 0.0496, both within Monte Carlo error."
                        "\n\n"
                        "Bonferroni is simple and valid under any dependence, but it is conservative: when the tests are correlated, its family-wise rate falls well below α. Holm's step-down procedure controls the same error rate and rejects at least as often, so there is little reason to prefer plain Bonferroni when the p-values are available. A different target, the false discovery rate, controls the expected share of false discoveries among the rejections rather than the chance of any false discovery; the Benjamini–Hochberg procedure does this and is the usual choice for screening many hypotheses. Both are built in the Hypothesis Testing course."
                        "\n\n"
                        "Only corrections designed for the family-wise rate control it. Lowering α in an ad hoc way, or correcting only the comparisons that looked interesting, controls nothing."
                    ),
                },
                {
                    "title": "The price in power",
                    "body": (
                        "A stricter threshold makes real effects harder to detect. Bonferroni for 20 tests moves the two-sided cut-off from |z| ≥ 1.960 to |z| ≥ 3.023. An effect of 2.80 standard errors, which has 80% power at α = 0.05, has only 0.412 power at the corrected level; the code's simulation gives 0.415."
                        "\n\n"
                        "Restoring 80% power requires the effect to be 3.865 standard errors, that is, a standard error smaller by the factor 2.80/3.865, which takes about 1.90 times the sample size. Correcting for 20 metrics nearly doubles the cost of the experiment if every metric is to be tested with the original power."
                        "\n\n"
                        "This is the trade-off behind the common mistake below. Correcting every exploratory comparison in a wide analysis protects against false positives but makes it likely that real effects are missed, while not correcting makes it likely that some reported 'effects' are noise. Neither default is right in general; the analysis plan decides which errors matter more for each question."
                    ),
                },
                {
                    "title": "Planning which tests count",
                    "body": (
                        "A practical analysis plan sorts comparisons into tiers before the data arrive:"
                        "\n\n"
                        "- One primary comparison, on the primary estimand, tested at the full α. The decision rests on it."
                        "\n"
                        "- A short list of secondary comparisons, with a correction across them, such as Holm."
                        "\n"
                        "- Everything else exploratory: estimated and shown with intervals, clearly labelled, with the number of comparisons examined, and not used for confirmatory claims."
                        "\n\n"
                        "Exploratory findings are leads for the next experiment, where they become the pre-specified primary comparison. That replication step is the most reliable protection against multiplicity, because a false positive from the first study has only probability α of recurring."
                        "\n\n"
                        "Hidden multiplicity deserves the same treatment. Report all outcomes and subgroups that were examined, not only those that worked; fix the analysis window in advance; and if interim looks are needed, use a sequential design whose thresholds account for them, as covered in the Advanced Experimental Analysis course."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: twenty metrics on an experiment dashboard",
                "body": (
                    "An experiment dashboard shows 20 metrics, each tested at α = 0.05. Suppose none of them truly changed."
                    "\n\n"
                    "If the tests were independent, the probability that at least one metric shows p ≤ 0.05 is 1 − 0.95²⁰ = 0.642, and the expected number of 'significant' metrics is 20 × 0.05 = 1.0. A dashboard of 20 green-or-red cells will usually show something red even when nothing happened. With only 5 metrics the probability is 0.226; with 100 it is 0.994."
                    "\n\n"
                    "Now suppose the five smallest p-values on the dashboard are 0.004, 0.011, 0.020, 0.031 and 0.047. Without correction all five are 'significant'. With Bonferroni each needs p ≤ 0.05 / 20 = 0.0025, and none of them qualifies; the family-wise error rate of the corrected procedure is at most 0.05, and 0.0488 for independent tests."
                    "\n\n"
                    "Which reading is right depends on the plan. If conversion was named in advance as the primary metric and it is the one with p = 0.004, it stands on its own at α = 0.05 and the other 19 are secondary or exploratory. If no metric was named in advance, the honest summary is that nothing survives correction, and the smallest p-values are candidates for a confirmatory follow-up experiment."
                ),
            },
            "code": {
                "title": "Family-wise error with 20 tests, Bonferroni, and its cost in power",
                "source": _CODE_MULTIPLE,
                "explanation": (
                    "With 20 independent null tests the probability of at least one false positive is 0.6415; 50,000 simulated studies give 0.6414 unadjusted, 0.996 false positives per study on average, and 0.0496 with Bonferroni. The correction raises the cut-off from |z| ≥ 1.960 to 3.023, so a real effect with 80% power unadjusted keeps only 0.412 power (simulated: 0.802 unadjusted, 0.415 with Bonferroni)."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, simulate 20 null metrics whose z statistics are positively correlated, z_j = √0.5 × u + √0.5 × e_j with one shared standard normal u per study, and estimate the family-wise error rate with and without Bonferroni. Does the correlation raise or lower it?",
                "Compute how many times more users per arm an experiment needs to keep 80% power when its metric is tested at 0.05/10 instead of 0.05.",
                "A team tests 12 customer segments after an experiment and reports only the one with p = 0.02. Write the sentence the report should contain instead.",
            ],
            "build_step": 5,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Bayesian vs frequentist interpretation",
            "definition": "Frequentist inference treats parameters as fixed and evaluates procedures by long-run behaviour, while Bayesian inference places a prior distribution on parameters and reports a posterior updated by the data.",
            "application": "A Bayesian analysis with a weakly informative prior can report the posterior probability that an effect exceeds a decision threshold, which a confidence interval does not directly provide.",
            "pitfall": "Mixing the two vocabularies by calling a confidence interval a credible interval, or attaching prior beliefs to a p-value, produces statements neither framework supports.",
            "objectives": [
                "Compute a Beta–Binomial posterior, its mean and a credible interval, as beta_posterior does in Exercise 2 of the build, and compare it with a Wilson confidence interval.",
                "State what a confidence interval, a credible interval and a p-value each say, and name a question that each cannot answer.",
                "Show how the strength of the prior changes the posterior, and explain the role the likelihood of Step 3 plays in both frameworks.",
            ],
            "sections": [
                {
                    "title": "Two meanings of probability",
                    "body": (
                        "Frequentist inference uses probability only for repeatable random events. The parameter is a fixed unknown number; the data are random; and a method is judged by how it behaves over repeated samples: how often an interval covers, how often a test rejects a true null. Statements about the parameter itself, such as 'the lift is probably positive', are outside the framework."
                        "\n\n"
                        "Bayesian inference also uses probability for uncertainty about fixed unknowns. The parameter gets a prior distribution describing what was believed before the data, and Bayes' theorem updates it to a posterior:"
                        "\n\n"
                        "    p(θ | data) ∝ p(data | θ) × p(θ)"
                        "\n\n"
                        "The first factor on the right is the likelihood of Step 3 of the build, the same function whose maximum gives the MLE and whose curvature gives a standard error. Both frameworks therefore start from the same model of the data; they differ in whether a prior is added and in which questions they answer. With a flat prior the posterior has exactly the shape of the likelihood, so its mode is the MLE."
                        "\n\n"
                        "Each framework is internally consistent. The trouble starts when the vocabulary of one is used for the results of the other."
                    ),
                },
                {
                    "title": "The Beta–Binomial model",
                    "body": (
                        "For a proportion p with k successes in n trials, a Beta(a, b) prior gives a Beta posterior:"
                        "\n\n"
                        "    prior Beta(a, b)  →  posterior Beta(a + k, b + n − k),     posterior mean (a + k) / (a + b + n)"
                        "\n\n"
                        "The prior acts like a + b earlier observations, a of them successes. Beta(1, 1) is the uniform prior; Beta(20, 180) says 'about 10%, with the weight of 200 observations'. A 95% credible interval is the central 95% of the posterior, computed in the build's beta_posterior with the Beta quantile function."
                        "\n\n"
                        "The code analyses 45 conversions in 400 visits. The Wilson confidence interval is [0.0851, 0.1472]. With the uniform prior the posterior mean is 0.1144 and the 95% credible interval [0.0852, 0.1473], numerically almost the same. The informative prior pulls the posterior mean to 0.1083 and narrows the interval to [0.0848, 0.1344], because it adds the equivalent of 200 observations centred on 10%. The posterior probability that p exceeds 0.10 is 0.817 with the uniform prior and 0.738 with the informative one: a statement about p that depends visibly on the prior, which is why the prior must always be reported."
                    ),
                },
                {
                    "title": "What each framework can say",
                    "body": (
                        "Three kinds of statement are routinely confused."
                        "\n\n"
                        "- A 95% confidence interval: a procedure that contains the true value in 95% of repeated samples. It does not give the probability that this interval contains the value."
                        "\n"
                        "- A 95% credible interval: given the model, the prior and the data, the parameter lies inside with probability 0.95. It does not promise 95% coverage over repeated samples, although with weak priors and moderate n it often comes close."
                        "\n"
                        "- A p-value: the probability, under the null model, of data at least as extreme. It is not the probability that the null is true."
                        "\n\n"
                        "A Bayesian analysis can answer decision questions directly. In the code, with uniform priors and 45 of 400 against 62 of 400, the posterior probability that the second arm converts better is 0.961, and that it is better by more than two points 0.823. No confidence interval provides those numbers. A frequentist analysis, in turn, offers guarantees that hold whatever the true value is and needs no prior, which matters when the prior would be contested."
                        "\n\n"
                        "Mixing the vocabularies produces claims neither framework supports: calling a confidence interval a credible interval, reading 1 − p as the probability that the effect is real, or attaching prior beliefs informally to a p-value."
                    ),
                },
                {
                    "title": "When the numbers agree and when they do not",
                    "body": (
                        "With a lot of data and a weak prior, the likelihood dominates the posterior, and Bayesian credible intervals and frequentist confidence intervals become numerically close; this large-sample agreement is known as the Bernstein–von Mises theorem. The 45-of-400 example shows it already at n = 400. Agreement in numbers does not make the interpretations interchangeable, but it does mean that a decision based on either is usually the same."
                        "\n\n"
                        "The numbers part ways in three situations. Small samples: for 7 of 20 the uniform-prior posterior mean is 0.3636, pulled from the MLE 0.35 towards one half. Boundaries: for 0 of 20 the credible interval is [0.0012, 0.1611], the Wilson interval [0, 0.1611] and the likelihood-ratio interval [0, 0.0916]. Strong priors: an informative prior can move the estimate substantially, which is its purpose when the prior information is good and its danger when it is not."
                        "\n\n"
                        "The practical rule is transparency. State the framework, the prior and its justification, and show how the conclusion changes under a reasonable alternative prior. Prior sensitivity analysis is to a Bayesian report what a coverage check is to a frequentist one. The Bayesian Statistics course develops the machinery beyond conjugate models."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: 7 conversions in 20 visits, two ways",
                "body": (
                    "A landing page converts 7 of its first 20 visitors."
                    "\n\n"
                    "Frequentist: the MLE is 7 / 20 = 0.35 and the 95% Wilson interval is [0.1812, 0.5671]. A one-sided exact binomial test of H₀: p ≥ 0.5 gives p = 0.1316, so the data do not show at the 5% level that the rate is below one half."
                    "\n\n"
                    "Bayesian with a uniform prior: the posterior is Beta(1 + 7, 1 + 13) = Beta(8, 14). Its mode is 7 / 20 = 0.35, the MLE, because a flat prior leaves the likelihood's shape unchanged; its mean is 8 / 22 = 0.3636. The 95% credible interval is [0.1811, 0.5697], almost the same numbers as the Wilson interval. The posterior probability that p is below one half is 0.905."
                    "\n\n"
                    "Note that 0.905 is not 1 − 0.1316. The p-value is a probability of data under a hypothesis; the posterior probability is a probability of a hypothesis given the data and a prior. They answer different questions and need not add up to anything."
                    "\n\n"
                    "Bayesian with a sceptical prior: a Beta(10, 10) prior, centred on one half with the weight of 20 observations, gives the posterior Beta(17, 23). Its mean is 0.425, the credible interval [0.2781, 0.5790], and the probability that p is below one half falls to 0.832. With only 20 observations the prior matters, and a report must say which one was used."
                ),
            },
            "code": {
                "title": "A confidence interval, two posteriors and a decision probability",
                "source": _CODE_BAYES,
                "explanation": (
                    "For 45 conversions in 400 visits the Wilson interval is [0.0851, 0.1472] and the uniform-prior credible interval [0.0852, 0.1473]: numerically almost identical, but only the second supports P(p > 0.10 | data) = 0.817. An informative Beta(20, 180) prior pulls the posterior mean to 0.1083 and that probability to 0.738. For a second arm with 62 of 400, P(p_B > p_A | data) = 0.961 and P(p_B − p_A > 0.02 | data) = 0.823."
                ),
            },
            "practice": [
                "Use beta_posterior from Exercise 2 of the build notebook for 0 successes in 20 trials with the priors Beta(1, 1) and Beta(0.5, 0.5). How much does the upper end of the 95% credible interval move?",
                "In Step 3 of the build notebook, plot the Bernoulli log-likelihood for 7 of 20 next to the log of the Beta(8, 14) density. Why do the two curves differ only by a constant?",
                "For the A/B data of the build notebook's report, write one sentence that a Bayesian analysis can state and a confidence interval cannot, and name the prior it depends on.",
            ],
            "build_step": 3,
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "Assumptions",
            "definition": "Inferential assumptions are the conditions under which an estimator's sampling distribution or interval coverage is approximately valid, such as independence, correct model form and adequate sample size.",
            "application": "Checking clustering, randomisation, outliers and the shape of residuals before trusting a t-interval distinguishes a defensible analysis from an arithmetic exercise.",
            "pitfall": "Testing assumptions with formal tests on large samples rejects trivial departures, while small samples cannot detect important ones, so diagnostics need judgment as well as p-values.",
            "objectives": [
                "List the assumptions behind a t interval, a Wald interval and a bootstrap interval, and rank them by how much their failure damages coverage.",
                "Compute a cluster standard error and a cluster bootstrap with cluster_se and cluster_bootstrap from Step 8 of the build, and the design effect that explains the difference from the naive answer.",
                "Judge an assumption by its consequences, simulated under plausible violations, rather than by a formal test of the assumption alone.",
            ],
            "sections": [
                {
                    "title": "Which assumptions matter most",
                    "body": (
                        "Every interval and test in this course rests on assumptions, and they are not equally important. Roughly in order of how badly their failure damages inference:"
                        "\n\n"
                        "1. The data answer the question: the sample or the randomisation is what the analysis claims, so the estimate is aimed at the stated estimand. Selection bias does not shrink with n."
                        "\n"
                        "2. Independence, or a correctly modelled dependence: clusters, repeated measures and time order make standard errors too small, often by a large factor."
                        "\n"
                        "3. The model form: a wrong mean function in a regression, or the wrong distribution for a likelihood, biases estimates and standard errors."
                        "\n"
                        "4. Distributional shape: normality of the data matters for small samples and heavy skewness; for large samples the central limit theorem usually takes care of it."
                        "\n\n"
                        "The code puts numbers on independence and on shape. A t interval for 4,000 slightly heavy-tailed values covers 0.959, close to 0.95. For 10 strongly skewed values it covers 0.894. For 300 values in 20 clusters with intra-class correlation 0.2, treated as independent, it covers only 0.692. The assumption that textbooks stress most, normality, is the one whose failure matters least at large n."
                    ),
                },
                {
                    "title": "Clustering and the design effect",
                    "body": (
                        "When observations come in clusters that share influences, such as pupils in a class or sessions of one user, members of the same cluster are more alike than members of different clusters. Write τ² for the variance between clusters, σ² for the variance within them, and ρ = τ² / (τ² + σ²) for the intra-class correlation. With G clusters of m members, the variance of the overall mean is larger than the independent-data formula by the design effect:"
                        "\n\n"
                        "    Var(ȳ) = ((τ² + σ²) / (G m)) × [1 + (m − 1) ρ]"
                        "\n\n"
                        "Even a small ρ matters when clusters are large. With m = 15 and ρ = 0.2 the design effect is 3.8, so the naive standard error is too small by √3.8 ≈ 1.95, and the effective sample size is 300 / 3.8 ≈ 79 rather than 300."
                        "\n\n"
                        "Step 8 of the build makes this concrete. On one simulated dataset of 20 classes the naive standard error is 0.668 and the cluster standard error, computed from the 20 class means by cluster_se, is 1.654. Over 4,000 datasets the naive 95% interval covers 0.692 of the time and the cluster interval 0.949. Bootstrapping pupils reproduces the naive answer; bootstrapping classes with cluster_bootstrap reproduces the cluster one."
                        "\n\n"
                        "The fix is to make the independent units the units of inference: cluster means, cluster-robust standard errors, a cluster bootstrap, or a mixed model that estimates both levels of variation."
                    ),
                },
                {
                    "title": "Testing assumptions or checking consequences",
                    "body": (
                        "Formal tests of assumptions answer a different question from the one that matters. A normality test asks whether the data could be exactly normal; the analysis needs to know whether the departure is large enough to distort the interval at this sample size."
                        "\n\n"
                        "The code shows the mismatch in both directions. For 4,000 values from a t distribution with 10 degrees of freedom, close to normal with slightly heavy tails, the Shapiro–Wilk test rejects normality in 1.00 of samples, yet the t interval covers 0.959. For 10 values from an exponential distribution, strongly skewed, the test rejects in only 0.47 of samples, while the t interval covers 0.894. Large samples detect harmless departures; small samples miss harmful ones."
                        "\n\n"
                        "Better practice combines three things. Look at the data: plots of the distribution, of residuals, and of outcomes by cluster and over time. Use what you know about how the data arose: whether units were sampled in groups, whether the same users appear repeatedly, whether the outcome is bounded or skewed. And simulate: generate data that share the features you are worried about, run the whole procedure, and measure its coverage, as Steps 7 and 8 of the build do. If coverage holds up, the assumption is not the problem; if it does not, switch to a method that does not need the assumption."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: pupils are not independent",
                "body": (
                    "A district measures reading scores for 300 pupils in 20 classes of 15. The scores have a standard deviation of 12 points and an intra-class correlation of 0.2: classes differ systematically, through teachers, timetables and intake."
                    "\n\n"
                    "Treating the 300 pupils as independent gives a standard error of the mean of 12 / √300 = 0.693 points and a 95% margin of ±1.36 points."
                    "\n\n"
                    "The design effect is 1 + (15 − 1) × 0.2 = 3.8. The correct standard error is 0.693 × √3.8 = 1.351 points, and the correct margin ±2.65 points, almost twice as wide. The study's 300 pupils carry as much information about the district mean as 300 / 3.8 = 78.9 independent pupils would."
                    "\n\n"
                    "How wrong is the naive interval? It uses a half-width of 1.96 naive standard errors, which is only 1.96 / √3.8 = 1.005 correct standard errors, so it covers the true mean with probability 2Φ(1.005) − 1 = 0.685 instead of 0.95. The simulation in the code, with the same design, gives 0.692."
                    "\n\n"
                    "Adding more pupils to the same 20 classes would barely help: with m = 30 the design effect rises to 6.8. Adding classes is what reduces the standard error, because the class effects average out only over many classes."
                ),
            },
            "code": {
                "title": "Which assumptions matter: shape, sample size and clustering",
                "source": _CODE_ASSUMPTIONS,
                "explanation": (
                    "Shapiro–Wilk rejects normality for t(10) data with n = 4,000 in 1.00 of samples, yet the t interval covers 0.959: a detectable but harmless departure. For exponential data with n = 10 the test rejects in only 0.47 of samples while the t interval covers 0.894. Clustered data with intra-class correlation 0.2, a design effect of 3.8, drive the coverage of an interval that assumes independence down to 0.692, the failure that matters most here."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, set tau to 2 and then to 10 with sigma = 10. Compute the design effect for each setting and compare it with the coverage of the naive and cluster intervals.",
                "Use cluster_bootstrap from Step 8 to bootstrap the median of the classroom scores, and compare its standard error with a bootstrap that resamples pupils.",
                "A dataset holds 1,000 page views from 120 users. Name the independence assumption most likely to fail, the unit you would resample, and the number of independent units the analysis really has.",
            ],
            "build_step": 8,
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "Communicating uncertainty",
            "definition": "Communicating uncertainty means reporting estimates with intervals, the estimand and population, and the assumptions and limitations in language a decision-maker can act on.",
            "application": "A report states that the observed four-point lift came with a 95% interval from minus one to nine points, so the data are compatible with no effect and with a meaningful gain.",
            "pitfall": "Presenting a point estimate alone, or burying the interval in an appendix, encourages decisions that treat sampling noise as a certain result.",
            "objectives": [
                "Write a result sentence that states the estimand, the estimate with units, the interval, the population and the main limitation.",
                "Convert between an interval, its standard error and the p-value for any hypothesised effect, and present intervals at several confidence levels.",
                "Report a derived quantity such as a relative lift with a delta-method or bootstrap interval from Steps 6 and 7 of the build, on the scale a decision-maker needs.",
            ],
            "sections": [
                {
                    "title": "The anatomy of a result sentence",
                    "body": (
                        "A sentence that reports an estimate should let a reader reconstruct what was measured, how precisely, and for whom. Five elements do that:"
                        "\n\n"
                        "- The estimand, in plain words: the difference in conversion rate between the new and the old checkout flow."
                        "\n"
                        "- The estimate, with units: 2.3 percentage points, not 0.023 or 'a 22% lift' without saying it is relative."
                        "\n"
                        "- The interval and its level: 95% CI 0.7 to 3.9 points."
                        "\n"
                        "- The population and period: users who reached checkout in the two test weeks."
                        "\n"
                        "- The main assumption or limitation: users were randomised individually; the effect on returning customers was not measured separately."
                        "\n\n"
                        "The build notebook's describe_report assembles such a sentence from the toolkit: per-arm rates with Wilson intervals, the difference with its interval, the likelihood-ratio p-value, and the relative lift with delta-method and bootstrap intervals. What it cannot add automatically is the last element, the judgement about what the design does not cover, which the analyst has to write."
                        "\n\n"
                        "Rounding is part of communication. Report as many digits as the interval justifies: if the interval spans six points, a second decimal on the estimate is noise."
                    ),
                },
                {
                    "title": "Intervals as ranges of compatible values",
                    "body": (
                        "An interval is easier to use when it is read as a range of effect sizes compatible with the data, rather than as a pass-or-fail test of zero. For a four-point lift with a 95% interval from −1 to 9 points, the implied standard error is 10 / (2 × 1.960) = 2.551 and the p-value for no effect is 0.117."
                        "\n\n"
                        "Compatibility fades gradually rather than stopping at the interval's ends. The p-value for each hypothesised true lift is 1.000 at 4 points, 0.433 at 2 or 6 points, 0.117 at 0 or 8 points and 0.019 at −2 or 10 points. Values near the estimate fit the data best; the ends of a 95% interval are simply where the fit reaches the 5% level."
                        "\n\n"
                        "Showing intervals at several levels conveys the same idea. The 50% interval for the lift is [+2.28, +5.72], the 80% interval [+0.73, +7.27], the 90% interval [−0.20, +8.20] and the 99% interval [−2.57, +10.57]. A decision-maker who sees that the 80% interval is entirely positive while the 95% interval is not learns more than one who reads 'not significant'."
                        "\n\n"
                        "Charts should show the interval as prominently as the point: a dot with a bar, never a bar alone, and with the confidence level in the caption."
                    ),
                },
                {
                    "title": "Choosing the scale",
                    "body": (
                        "The same result can be told in absolute or relative terms, and the choice changes how large it sounds. A lift from 10.5% to 12.8% is 2.3 percentage points or a 22% relative increase. Absolute differences answer 'how many extra conversions per 100 visitors'; relative changes compare across products with different baselines. A good report gives both, and says which is which."
                        "\n\n"
                        "Derived scales need their own uncertainty. A relative lift is a ratio of two noisy rates; Step 6 of the build computes its standard error with the delta method, and Step 7 with the bootstrap. For 200 against 240 conversions out of 2,000 per arm, the symmetric interval for the lift is [−0.013, 0.413], while the interval built on the log scale and transformed back is [0.005, 0.433]. They disagree about zero, and the log-scale interval matches the simulated quantiles, because a ratio is skewed. When the conclusion depends on such a fine margin, call the result borderline."
                        "\n\n"
                        "Natural frequencies help non-specialists: 'about 2 more purchases per 100 visitors, plausibly anywhere from under 1 to almost 4' is easier to act on than '0.023 with SE 0.008'. Whatever the scale, keep the units in the sentence and the interval next to the estimate."
                    ),
                },
                {
                    "title": "From uncertainty to decisions",
                    "body": (
                        "Uncertainty matters because decisions have thresholds. Suppose a new feature is worth launching if it adds at least 2 points. An interval of [3, 6] supports launching; [−1, 1] supports not launching, since every plausible value is below the threshold; [−1, 9], the interval of the four-point lift above, contains values on both sides and supports neither with confidence."
                        "\n\n"
                        "For the third case a report should say so plainly, and then give the options: collect more data, with the sample size that would make the interval narrow enough; decide on cost grounds if launching is cheap and reversible; or treat the result as one input among others. What it should not do is round the result to 'no effect' because the interval contains zero, or to 'a four-point gain' because the estimate is four."
                        "\n\n"
                        "Point estimates without intervals invite exactly those errors. A table of lifts without intervals, or an interval moved to an appendix, presents sampling noise as if it were a measured fact. Readers then rank, compare and act on differences that the study could not distinguish. Putting the interval in the headline, next to the estimate and in the same units, costs a few words and prevents most of these misreadings."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: reporting the four-point lift",
                "body": (
                    "An experiment estimates that a redesigned page lifts conversion by 4 percentage points, with a 95% confidence interval from −1 to 9 points."
                    "\n\n"
                    "The interval's half-width is 5 points, so its standard error is 5 / 1.960 = 2.551 points. The z statistic for no effect is 4 / 2.551 = 1.568 and the two-sided p-value 0.117. The 90% interval is 4 ± 1.645 × 2.551, from −0.20 to 8.20 points."
                    "\n\n"
                    "Three ways to report it:"
                    "\n\n"
                    "- Misleading: 'The redesign had no significant effect (p = 0.12).' Readers will hear 'no effect', although effects up to 9 points remain plausible."
                    "\n"
                    "- Also misleading: 'The redesign increased conversion by 4 points.' Readers will hear a certain gain, although no gain, or a small loss, remains plausible."
                    "\n"
                    "- Informative: 'Among visitors in the test period, the redesign changed conversion by an estimated +4 points (95% CI −1 to +9). The data are compatible with no effect and with a gain of up to 9 points; with the current traffic, about four times as many visitors would be needed to halve the interval's width.'"
                    "\n\n"
                    "The last version states the estimand, the estimate, the interval and the population, and turns the uncertainty into a concrete option: a longer test. The factor of four comes from the square-root law."
                ),
            },
            "code": {
                "title": "One interval read at several levels, and as a compatibility curve",
                "source": _CODE_COMMUNICATE,
                "explanation": (
                    "An interval from −1 to 9 points around 4 implies a standard error of 2.551 and a p-value of 0.117 for no effect. The 50%, 80% and 90% intervals are [+2.28, +5.72], [+0.73, +7.27] and [-0.20, +8.20], and the 99% interval is [-2.57, +10.57]. The p-value for each hypothesised lift is 1.000 at 4 points, 0.433 at 2 or 6, 0.117 at 0 or 8 and 0.019 at −2 or 10: compatibility fades gradually and does not stop at the interval's ends."
                ),
            },
            "practice": [
                "Run ab_report and describe_report from the build notebook's A/B report section on a new seed, and rewrite the output as two sentences for a product manager that state the estimand and the population.",
                "For the A/B data of Step 6 in the build notebook, compute the relative lift's interval on the log scale with delta_method_se and explain why it is asymmetric around the estimate.",
                "A report gives a 95% interval of 0.8 to 3.4 for a ratio. Compute the standard error on the log scale, the point estimate and the p-value for a ratio of 1.",
            ],
            "build_step": 6,
        },
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "ModernDive: Statistical Inference via Data Science (free online book)", "url": "https://moderndive.com/"},
        {"title": "Penn State STAT 500: Applied Statistics (free course notes)", "url": "https://online.stat.psu.edu/stat500/"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
    ],
    "capstone": None,
    "notebook_title": "Estimates and uncertainty",
    "from_scratch": {
        "title": "Build an inference toolkit",
        "summary": (
            "You build an inference toolkit with NumPy and SciPy, one function at a time: a simulator for sampling distributions, plug-in standard errors, log-likelihoods and maximum-likelihood estimates for Bernoulli, Poisson and normal data with standard errors from their curvature, Wald and Wilson intervals with exactly computed coverage, likelihood-ratio tests with simulated size and power, the delta method, percentile and basic bootstrap intervals and a cluster-aware standard error, and you assemble them into an A/B-test report."
            "\n\n"
            "Writing each piece yourself shows which approximation every interval and p-value relies on, and the coverage and rejection-rate simulations show where those approximations fail: rare events, small samples, skewed data, transformations and clusters. You need the Statistics Fundamentals build (standard errors, t intervals and a percentile bootstrap) and NumPy arrays."
        ),
        "notebook": {
            "path": "statistical-inference/build_from_scratch.ipynb",
            "title": "Build it from scratch: an inference toolkit",
            "description": "A guided notebook in eight steps with 20 functions to write, each checked against a hidden reference and compared with SciPy or with theory: sampling distributions, standard errors, likelihoods and MLEs, Wald and Wilson intervals with exact coverage, likelihood-ratio tests with their size and power, the delta method, percentile and basic bootstrap intervals and cluster standard errors, ending with an A/B-test report checked on 2,000 fresh simulated experiments.",
        },
        "estimated_minutes": 160,
        "steps": [
            {
                "title": "Sampling distributions by simulation",
                "goal": "Simulate the sampling distribution of any statistic by drawing all samples as one matrix, and summarise an estimator by its bias, standard deviation and RMSE.",
                "you_write": [
                    "sampling_distribution(draw, statistic, n, reps, seed)",
                    "estimator_summary(estimates, true_value)",
                ],
                "check": "For Poisson counts with λ = 4 and n = 10 the sample mean and the sample variance are both unbiased, but over 20,000 samples their sds are 0.631 and 1.998 (theory 0.632 and 1.989); for normal variances the divisor n + 1 has a bias of −0.729 yet the lowest RMSE, 1.698 against 1.875 for n − 1.",
            },
            {
                "title": "Standard errors from one sample",
                "goal": "Estimate the standard errors of a proportion and of a difference of two means from one sample, and test the plug-in formulas against simulated sampling distributions.",
                "you_write": ["se_proportion(k, n)", "se_difference(x, y)"],
                "check": "At p = 0.3 and n = 200 the average plug-in SE is 0.0323 against a true sd of 0.0325, but at p = 0.02 and n = 50 it is exactly 0 in 0.364 of samples; an interval of mean ± 1.96 sd covers the mean in 1.000 of samples instead of 0.952 for mean ± 1.96 SE.",
            },
            {
                "title": "Likelihood and maximum likelihood",
                "goal": "Write the log-likelihood of Bernoulli, Poisson and normal data, their closed-form MLEs, and a numerical observed information whose inverse square root is a standard error.",
                "you_write": [
                    "log_likelihood(model, theta, x)",
                    "mle(model, x)",
                    "observed_information(loglik, theta_hat, h=1e-4)",
                ],
                "check": "The log-likelihoods match scipy.stats to six decimals and the MLEs match a grid search and norm.fit; for 7 successes in 20 the observed information is 87.912 = n / (p̂(1 − p̂)), an SE of 0.1067, and ten times the data gives 879.121 and an SE of 0.0337.",
            },
            {
                "title": "Wald and Wilson intervals with exact coverage",
                "goal": "Build Wald and Wilson intervals for a proportion, and compute the exact coverage of any binomial interval method by summing binomial probabilities.",
                "you_write": [
                    "wald_interval(estimate, se, confidence=0.95)",
                    "wilson_interval(k, n, confidence=0.95)",
                    "exact_binomial_coverage(interval, n, p)",
                ],
                "check": "With n = 30 the Wald interval covers only 0.260 at p = 0.01 and 0.782 at p = 0.05 (0.887 on average over p), Wilson averages 0.953 with a minimum of 0.924, and Clopper–Pearson never drops below 0.954; the Wilson intervals equal SciPy's.",
            },
            {
                "title": "Likelihood-ratio tests, size and power",
                "goal": "Compute likelihood-ratio tests from any log-likelihood, including a profile likelihood, and measure the size, power and family-wise error of tests by simulation.",
                "you_write": ["lr_test(loglik, theta_hat, theta_0)", "rejection_rate(draw, test, n, reps, seed, alpha=0.05)"],
                "check": "For 7 of 20 against p = 0.5 the LR p-value is 0.176 (exact binomial 0.263); the normal-mean LR test with the χ² cut-off rejects a true null 0.0897 of the time at n = 5 and 0.0483 at n = 100; 20 null tests give a family-wise error rate of 0.6420, and 0.0517 with Bonferroni.",
            },
            {
                "title": "The delta method",
                "goal": "Carry a standard error through any smooth transformation with a numerical gradient, and find where the linear approximation breaks down.",
                "you_write": ["numerical_gradient(g, theta, h=1e-6)", "delta_method_se(g, theta_hat, covariance)"],
                "check": "For a relative lift of 0.200 (240 against 200 conversions of 2,000 each) the delta-method SE is 0.1084, equal to the hand formula and close to the simulated 0.1096; at p = 0.5 the method gives an SE of 0 for p(1 − p), whose simulated sd is 0.0035.",
            },
            {
                "title": "Percentile and basic bootstrap intervals",
                "goal": "Bootstrap statistics of one or several groups, resampling each group separately, and turn the replicates into percentile and basic intervals whose coverage you measure.",
                "you_write": [
                    "bootstrap_groups(groups, statistic, n_resamples, seed)",
                    "bootstrap_intervals(estimate, replicates, confidence=0.95)",
                ],
                "check": "The bootstrap SE of the relative lift is 0.1103 against 0.1084 by the delta method; over 2,000 datasets of 30 the lognormal mean is covered 0.862 (percentile), 0.839 (basic) and 0.867 (t), and the exponential sd 0.771 (percentile) and 0.805 (basic).",
            },
            {
                "title": "When independence fails: clustered data",
                "goal": "Compute standard errors that treat clusters, not their members, as the independent units, by formula and by resampling whole clusters.",
                "you_write": ["cluster_se(table)", "cluster_bootstrap(table, statistic, n_resamples, seed)"],
                "check": "For 20 classes of 15 pupils with intra-class correlation 0.2 the naive SE is 0.668 and the cluster SE 1.654; over 4,000 datasets the naive 95% interval covers 0.692 and the cluster interval 0.949, as the design effect of 3.8 predicts.",
            },
        ],
        "outcome": "An inference toolkit written from scratch whose A/B-test report estimated a difference of +2.3 points (95% CI +0.7 to +3.9, likelihood-ratio p = 0.0055); on 2,000 fresh simulated experiments its difference and relative-lift intervals covered 0.949 and 0.952, while the design's power to detect the true two-point lift was only 0.709.",
    },
}
