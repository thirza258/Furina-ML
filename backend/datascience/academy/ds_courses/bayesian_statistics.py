"""Course 26: Bayesian Statistics.

See ``datascience.academy.ml_courses`` for the detailed lesson format and
``from_scratch`` builds. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_BELIEF = '''import numpy as np
from scipy import stats

# Three hypotheses about a conversion rate, and a prior belief in each
rates = np.array([0.02, 0.03, 0.04])
prior = np.array([0.25, 0.50, 0.25])
conversions, visitors = 9, 300

likelihood = stats.binom.pmf(conversions, visitors, rates)
posterior = prior * likelihood / np.sum(prior * likelihood)
for r, p0, lik, p1 in zip(rates, prior, likelihood, posterior):
    print(f"rate {r:.2f}: prior {p0:.3f}  likelihood {lik:.4f}  posterior {p1:.3f}")

# The same data arriving in three batches gives the same posterior
belief = prior.copy()
for k in (2, 4, 3):
    belief = belief * stats.binom.pmf(k, 100, rates)
    belief = belief / belief.sum()
print("three batches of 100 visitors:", np.round(belief, 3))
# A sceptic who puts 0.8 on the lowest rate reaches a different posterior
sceptic = np.array([0.8, 0.15, 0.05]) * likelihood
print("sceptical prior (0.80, 0.15, 0.05) ->", np.round(sceptic / sceptic.sum(), 3))
'''

_CODE_PRIORS = '''import numpy as np
from scipy import optimize, special

# Completely separated data: every x < 0 has y = 0, every x > 0 has y = 1
x = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
y = np.array([0, 0, 0, 1, 1, 1])

def log_lik(beta):                      # logistic model through the origin
    eta = beta * x
    return float(np.sum(y * eta - np.logaddexp(0, eta)))

for beta in (1, 5, 20, 100):
    print(f"beta = {beta:3d}: log-likelihood {log_lik(beta):.3e}")

# A weakly informative N(0, 2.5^2) prior on the slope gives a finite answer
neg_log_post = lambda b: -(log_lik(b) - 0.5 * (b / 2.5) ** 2)
mode = optimize.minimize_scalar(neg_log_post, bounds=(0, 50), method="bounded", options={"xatol": 1e-8}).x
print(f"posterior mode of beta with a N(0, 2.5^2) prior: {mode:.3f}")

# A flat prior is flat on one scale only: Beta(1, 1) on theta, seen on the log-odds
z = np.array([0.0, 2.0, 4.0, 6.0])
print("density of logit(theta) under a flat prior on theta, z = 0, 2, 4, 6:", np.round(special.expit(z) * special.expit(-z), 4))
'''

_CODE_LIKELIHOOD = '''import numpy as np
from scipy import special, stats

k, n = 7, 20
def log_lik(theta):
    log_choose = special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1)
    return log_choose + special.xlogy(k, theta) + special.xlog1py(n - k, -theta)

print(f"L(0.35) = {np.exp(log_lik(0.35)):.4f}, L(0.25) = {np.exp(log_lik(0.25)):.4f}, "
      f"ratio {np.exp(log_lik(0.35) - log_lik(0.25)):.2f}")
grid = (np.arange(100_000) + 0.5) / 100_000
print(f"area under L(theta): {np.mean(np.exp(log_lik(grid))):.5f}  (1/(n+1) = {1 / (n + 1):.5f})")

# With many observations the product of probabilities underflows; the sum of logs does not
rng = np.random.default_rng(0)
flips = rng.uniform(size=2000) < 0.35
probs = np.where(flips, 0.35, 0.65)
print(f"product of 2000 probabilities: {np.prod(probs)}, sum of their logs: {np.sum(np.log(probs)):.1f}")

# The likelihood has no Jacobian: its maximum is at k/n on any scale
z = np.linspace(-3, 3, 60001)
print(f"MLE of theta {grid[np.argmax(log_lik(grid))]:.4f}; MLE of logit(theta) maps back to "
      f"{special.expit(z[np.argmax(log_lik(special.expit(z)))]):.4f}")
print("scipy check:", np.isclose(log_lik(0.35), stats.binom.logpmf(k, n, 0.35)))
'''

_CODE_CONJUGATE = '''import math
import numpy as np

# Conjugate answer: Beta(1, 1) prior and 7 improvements in 20 patients -> Beta(8, 14)
a, b = 1 + 7, 1 + 20 - 7
print(f"exact posterior: mean {a / (a + b):.4f}, sd {math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1))):.4f}")

def sample(log_post, n_iter=20_000, seed=1):
    """Random-walk Metropolis on z = logit(theta); returns theta draws after warm-up."""
    rng = np.random.default_rng(seed)
    z, current, draws = 0.0, log_post(0.0), []
    for t in range(n_iter):
        proposal = z + rng.normal()
        candidate = log_post(proposal)
        if math.log(rng.uniform()) < candidate - current:
            z, current = proposal, candidate
        draws.append(z)                     # repeat the state when rejected
    return 1 / (1 + np.exp(-np.array(draws[2000:])))

with_jacobian = lambda z: -a * np.logaddexp(0, -z) - b * np.logaddexp(0, z)
no_jacobian = lambda z: -(a - 1) * np.logaddexp(0, -z) - (b - 1) * np.logaddexp(0, z)
for name, target in (("with the Jacobian", with_jacobian), ("without it", no_jacobian)):
    theta = sample(target)
    print(f"Metropolis {name:17s}: mean {theta.mean():.4f}, sd {theta.std():.4f}")
'''

_CODE_SUMMARIES = '''import numpy as np
from scipy import special, stats

a, b = 2, 30                               # 1 failure in 30 units, flat prior
post = stats.beta(a, b)
mode = (a - 1) / (a + b - 2)
print(f"mean {post.mean():.4f}  median {post.median():.4f}  mode {mode:.4f}")

# Each summary minimises a different expected loss over a grid of candidate answers
draws = post.rvs(size=200_001, random_state=np.random.default_rng(0))
candidates = np.linspace(0.0, 0.15, 1501)
sq = [np.mean((draws - c) ** 2) for c in candidates]
ab = [np.mean(np.abs(draws - c)) for c in candidates]
print(f"argmin squared loss {candidates[np.argmin(sq)]:.4f} (draws' mean {draws.mean():.4f}), "
      f"argmin absolute loss {candidates[np.argmin(ab)]:.4f} (draws' median {np.median(draws):.4f})")

# Medians follow a monotone transformation; means do not
log_odds = special.logit(draws)
print(f"median of log-odds {np.median(log_odds):.4f} vs logit(median) {special.logit(np.median(draws)):.4f}")
print(f"mean of log-odds   {np.mean(log_odds):.4f} vs logit(mean)   {special.logit(draws.mean()):.4f}")
'''

_CODE_INTERVALS = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(3)
n, reps = 30, 20_000

def covers(theta):                        # does the 95% equal-tailed interval (flat prior) cover theta?
    k = rng.binomial(n, theta)
    lo = stats.beta.ppf(0.025, 1 + k, 1 + n - k)
    hi = stats.beta.ppf(0.975, 1 + k, 1 + n - k)
    return (lo <= theta) & (theta <= hi)

for theta in (0.01, 0.05, 0.3, 0.5):
    print(f"theta fixed at {theta:.2f}: coverage {covers(np.full(reps, theta)).mean():.3f}")
print(f"theta drawn from the flat prior: coverage {covers(rng.uniform(size=reps)).mean():.3f}")

# Equal-tailed endpoints transform with the parameter; HDI endpoints do not
a, b = 2, 30
eti = stats.beta.ppf([0.025, 0.975], a, b)
draws = np.sort(stats.beta.rvs(a, b, size=100_000, random_state=rng))
m = int(0.95 * draws.size)
i = np.argmin(draws[m:] - draws[:-m])
log_odds = np.log(draws / (1 - draws))        # sorted too, since the map is increasing
j = np.argmin(log_odds[m:] - log_odds[:-m])
print(f"95% ETI of theta ({eti[0]:.4f}, {eti[1]:.4f}); HDI of theta ({draws[i]:.4f}, {draws[i + m]:.4f})")
print(f"HDI of the log-odds, mapped back to theta: ({draws[j]:.4f}, {draws[j + m]:.4f})")
'''

_CODE_PREDICTIVE = '''import numpy as np
from scipy import stats

a, b, m = 8, 14, 20                        # posterior Beta(8, 14); 20 new patients
rng = np.random.default_rng(4)

# Simulate the predictive by composition: theta from the posterior, then new data given theta
theta = rng.beta(a, b, size=200_000)
new = rng.binomial(m, theta)
exact = stats.betabinom(m, a, b)
print(f"simulated predictive: mean {new.mean():.3f}, sd {new.std():.3f}, P(>=10) {np.mean(new >= 10):.3f}")
print(f"exact beta-binomial:  mean {exact.mean():.3f}, sd {exact.std():.3f}, P(>=10) {exact.sf(9):.3f}")

# Law of total variance: noise given theta plus uncertainty about theta
within = np.mean(m * theta * (1 - theta))
between = np.var(m * theta)
print(f"E[Var(y|theta)] = {within:.3f}, Var(E[y|theta]) = {between:.3f}, sum = {within + between:.3f}, "
      f"exact variance {exact.var():.3f}")
plug_in = stats.binom(m, a / (a + b))
print(f"plug-in binomial ignores the second term: variance {plug_in.var():.3f}")
'''

_CODE_CHECKING = '''import numpy as np

rng = np.random.default_rng(8)
y = rng.standard_t(df=3, size=50) * 2 + 10      # heavy-tailed data; we fit a normal model
n, ybar, s2 = len(y), y.mean(), y.var(ddof=1)

# Posterior of (mu, sigma^2) under the standard noninformative prior p(mu, sigma^2) ~ 1/sigma^2
S = 4000
sigma2 = (n - 1) * s2 / rng.chisquare(n - 1, size=S)
mu = rng.normal(ybar, np.sqrt(sigma2 / n))
y_rep = rng.normal(mu[:, None], np.sqrt(sigma2)[:, None], size=(S, n))

def stat_max(z):                               # largest standardised deviation
    centre = z.mean(axis=-1, keepdims=True)
    return (np.abs(z - centre) / z.std(axis=-1, ddof=1, keepdims=True)).max(axis=-1)

for name, T in (("mean", lambda z: z.mean(axis=-1)), ("largest |z|", stat_max)):
    t_obs, t_rep = float(T(y)), T(y_rep)
    print(f"{name:11s}: observed {t_obs:6.3f}, replicated 95% range "
          f"{np.quantile(t_rep, 0.025):6.3f} to {np.quantile(t_rep, 0.975):6.3f}, p_B {np.mean(t_rep >= t_obs):.3f}")
'''

_CODE_SENSITIVITY = '''from scipy import stats

def p_above(a, b, k, n, threshold=0.25):
    return stats.beta.sf(threshold, a + k, b + n - k)

# How strong must a sceptical prior centred on 0.25 be to flip "adopt if P(theta > 0.25) > 0.8"?
for k, n in ((7, 20), (70, 200)):
    print(f"data {k}/{n}: flat prior P = {p_above(1, 1, k, n):.3f}")
    for strength in (2, 5, 10, 20, 40, 80):
        p = p_above(0.25 * strength, 0.75 * strength, k, n)
        print(f"   sceptical Beta({0.25 * strength:g}, {0.75 * strength:g}), worth {strength:2d} patients: "
              f"P = {p:.3f} -> {'adopt' if p > 0.8 else 'do not adopt'}")
'''

_CODE_HIERARCHICAL = '''import numpy as np

# Shrinkage weight on the population mean: (1/tau^2) / (1/se^2 + 1/tau^2)
sigma = 10.0                                   # sd of one customer's change, in euros
for n in (3, 30, 300):
    se = sigma / np.sqrt(n)
    weights = [(1 / tau**2) / (1 / se**2 + 1 / tau**2) for tau in (1.0, 3.0, 10.0)]
    print(f"n = {n:3d} (se {se:5.2f}): weight on mu for tau = 1, 3, 10: {np.round(weights, 3)}")

# Partial pooling of five groups at tau = 3, mu = the precision-weighted mean
y = np.array([38.0, 55.0, 47.0, 51.0, 50.0])
n_j = np.array([3, 5, 20, 80, 300])
se = sigma / np.sqrt(n_j)
tau = 3.0
v = se**2 + tau**2
mu = np.sum(y / v) / np.sum(1 / v)
pooled = (y / se**2 + mu / tau**2) / (1 / se**2 + 1 / tau**2)
print(f"mu = {mu:.2f}")
for yj, nj, pj in zip(y, n_j, pooled):
    print(f"group with n = {nj:3d}: raw {yj:5.1f} -> partially pooled {pj:6.2f}")
'''

_CODE_BAYES_FACTORS = '''import math
from scipy import special, stats

k, n, theta0 = 7, 20, 0.25
def log_marginal(a, b):                        # binomial likelihood averaged over a Beta(a, b) prior
    log_choose = special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1)
    return log_choose + special.betaln(a + k, b + n - k) - special.betaln(a, b)

log_m0 = stats.binom.logpmf(k, n, theta0)
for name, (a, b) in {"flat": (1, 1), "vague": (0.1, 0.1), "sceptical": (5, 15)}.items():
    bf10 = math.exp(log_marginal(a, b) - log_m0)
    print(f"{name:9s} prior under M1: BF10 = {bf10:.3f}; with prior odds 1, P(M1 | y) = {bf10 / (1 + bf10):.3f}")
print(f"flat-prior posterior P(theta > 0.25) within M1: {stats.beta.sf(theta0, 1 + k, 1 + n - k):.3f}")

# Lindley's effect: the same z = 2.5 under ever wider priors for a normal mean
ybar, se = 0.5, 0.2
for s in (0.5, 10, 1000):
    bf01 = math.exp(stats.norm.logpdf(ybar, 0, se) - stats.norm.logpdf(ybar, 0, math.hypot(se, s)))
    print(f"prior sd {s:6g}: BF01 = {bf01:8.3f}")
'''

_CODE_COMMUNICATING = '''import numpy as np

# A/B test: A converted 120 of 1000 visitors, B 140 of 1000; flat Beta(1, 1) priors
rng = np.random.default_rng(15)
a_draws = rng.beta(1 + 120, 1 + 880, size=200_000)
b_draws = rng.beta(1 + 140, 1 + 860, size=200_000)
lift = b_draws - a_draws

lo, hi = np.quantile(lift, [0.05, 0.95])
print(f"P(B better than A)           = {np.mean(lift > 0):.3f}")
print(f"lift B - A: median {np.median(lift):.4f}, 90% interval {lo:.4f} to {hi:.4f}")
print(f"P(lift > 0.01)               = {np.mean(lift > 0.01):.3f}")
print(f"expected loss if we ship A   = {np.mean(np.maximum(lift, 0)):.5f}")
print(f"expected loss if we ship B   = {np.mean(np.maximum(-lift, 0)):.5f}")
# The same numbers under a sceptical prior that expects no difference: Beta(12, 88) for both arms
a_s = rng.beta(12 + 120, 88 + 880, size=200_000)
b_s = rng.beta(12 + 140, 88 + 860, size=200_000)
print(f"sceptical Beta(12, 88) priors: P(B better) = {np.mean(b_s > a_s):.3f}, "
      f"expected loss if we ship B = {np.mean(np.maximum(a_s - b_s, 0)):.5f}")
'''

SPEC = {
    "number": 26,
    "id": "bayesian-statistics",
    "title": "Bayesian Statistics",
    "level": "Advanced",
    "track": "Statistics",
    "description": (
        "Bayesian statistics treats probability as a coherent degree of belief and updates it with data "
        "through Bayes' theorem. This course develops the workflow from prior to posterior to predictive "
        "check, with attention to hierarchical structure and honest communication of assumptions."
    ),
    "prerequisites": [
        "Advanced Statistical Modeling or equivalent.",
        "Familiarity with Bayes' theorem and common probability distributions.",
    ],
    "prerequisite_courses": ["advanced-statistical-modeling", "probability-fundamentals"],
    "outcomes": [
        "Specify a generative model with a likelihood and priors on the parameter scale",
        "Derive or compute posterior summaries and credible intervals for common models",
        "Run posterior predictive checks and prior sensitivity analysis",
        "Report Bayesian results with the assumptions and decision rule made explicit",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Probability as belief",
            "definition": "In the Bayesian interpretation, probability is a coherent degree of belief conditional on information, updated by Bayes' rule rather than defined as a long-run frequency.",
            "application": "It gives a direct statement of uncertainty about a one-off quantity such as the effect of a launch that has not yet happened.",
            "pitfall": "Calling a posterior probability the probability that the hypothesis is true without stating the model, prior and loss that make the number meaningful.",
            "objectives": [
                "Derive Bayes' rule from the product rule and name each of its terms: prior, likelihood, marginal likelihood and posterior.",
                "Update a discrete prior over a few hypotheses with binomial data, by hand and with grid_posterior from Step 1 of the build.",
                "State the model, prior and data that a posterior probability is conditional on, and keep the decision rule separate from it.",
            ],
            "sections": [
                {
                    "title": "Belief, coherence and the rules of probability",
                    "body": (
                        "A Bayesian probability describes a state of information, not a physical property of a process. The statement that the new layout raises sales with probability 0.7 is about an analyst's uncertainty given what they know, and a colleague with different information can hold a different number without either of them making an error."
                        "\n\n"
                        "What the interpretation does demand is coherence: degrees of belief must obey the same rules as any probability, namely non-negativity, a total of 1 over all possibilities, and the addition rule for mutually exclusive events. Two classic arguments support this. De Finetti's Dutch-book argument shows that betting odds which break the rules can be exploited by a set of bets that loses money whatever happens, and Cox's theorem derives the rules from a few qualitative requirements on consistent reasoning about plausibility."
                        "\n\n"
                        "Coherence is a constraint on consistency, not a guarantee of accuracy. Two coherent analysts can disagree, and both can be wrong about the world. Bayesian statistics supplies a rule for how a belief must change when evidence arrives; the starting belief and the model that links parameters to data remain choices that have to be defended. In exchange, the interpretation lets a probability be attached to things a frequentist probability cannot describe: a parameter, a hypothesis, or a one-off event."
                    ),
                },
                {
                    "title": "Bayes' rule from the product rule",
                    "body": (
                        "Write θ for the unknown quantity and y for the data. The product rule factorises their joint distribution in two ways:"
                        "\n\n"
                        "    p(θ, y) = p(θ) p(y | θ) = p(y) p(θ | y)"
                        "\n\n"
                        "Dividing by p(y) gives Bayes' rule:"
                        "\n\n"
                        "    p(θ | y) = p(y | θ) p(θ) / p(y),   where p(y) = Σ_θ p(y | θ) p(θ)"
                        "\n\n"
                        "with an integral in place of the sum when θ is continuous. Each term has a name. p(θ) is the prior, the belief before the data; p(y | θ) is the likelihood, read as a function of θ with y held fixed; p(y) is the marginal likelihood, also called the evidence, a constant that makes the posterior sum to 1; and p(θ | y) is the posterior. Because p(y) does not depend on θ, the rule is often written as posterior ∝ likelihood × prior."
                        "\n\n"
                        "For two hypotheses H₁ and H₀ the rule is clearest in odds form:"
                        "\n\n"
                        "    P(H₁ | y) / P(H₀ | y) = [P(H₁) / P(H₀)] × [p(y | H₁) / p(y | H₀)]"
                        "\n\n"
                        "Posterior odds equal prior odds times the likelihood ratio: the ratio is what the data contribute, the prior odds what the analyst brings. When observations are conditionally independent given θ, data can be processed in batches, each posterior serving as the prior for the next batch, and the final posterior does not depend on the order."
                    ),
                },
                {
                    "title": "Bayesian and frequentist answers to the same question",
                    "body": (
                        "Frequentist methods treat θ as fixed and the data as random, and they describe procedures: a 95% confidence interval comes from a method that covers the true θ in 95% of repeated samples, and a p-value is the probability, computed assuming H₀, of a statistic at least as extreme as the one observed. Neither is a probability that θ lies in an interval or that H₀ is true. Those are statements about θ given the data, and only a posterior provides them."
                        "\n\n"
                        "In practice the two approaches often give similar numbers. In regular models with plenty of data and a prior that is not concentrated far from the truth, the posterior is approximately normal around the maximum likelihood estimate (the Bernstein–von Mises theorem), so a 95% credible interval and a 95% confidence interval nearly coincide. They part company in small samples, near boundaries such as rates close to 0, when the prior is informative, and when the question concerns a one-off quantity, such as the effect of a launch that has not happened, for which no long run of repetitions exists."
                        "\n\n"
                        "Both approaches share the likelihood. What Bayesian inference adds is the prior, and with it the ability to answer the question most decision-makers actually ask: given what we have seen, how probable is each possibility?"
                    ),
                },
                {
                    "title": "What a posterior probability depends on",
                    "body": (
                        "A posterior probability is conditional on three things, and a report has to name all of them:"
                        "\n\n"
                        "- the model: the likelihood family, the independence assumptions and the set of hypotheses considered, since a hypothesis left out of the model receives probability 0 whatever the data say;"
                        "\n"
                        "- the prior: in the code example below, changing the prior from (0.25, 0.50, 0.25) to a sceptic's (0.80, 0.15, 0.05) moves the posterior probability of the 3% rate from 0.631 to 0.252;"
                        "\n"
                        "- the data actually used, including how they were selected and which observations were excluded."
                        "\n\n"
                        "A posterior probability is still not a decision. Whether to act on P(harm) = 0.1 depends on what a wrong action costs, and that is described by a loss function L(action, θ). The Bayes decision chooses the action with the smallest posterior expected loss:"
                        "\n\n"
                        "    choose a to minimise E[L(a, θ) | y] = Σ_θ L(a, θ) p(θ | y)"
                        "\n\n"
                        "Keeping the two apart makes a report useful to readers with different losses: the posterior is the evidence, the loss and the threshold are the decision rule, and a reader who disagrees with the rule can still use the evidence. The lesson on communicating Bayesian results returns to this separation."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: which machine produced the batch?",
                "body": (
                    "A factory has two machines. Machine A produces 2% defective parts and machine B 6%. From the production schedule, a batch of 50 parts came from machine B with probability 0.3. Inspection finds 3 defective parts. Which machine made the batch?"
                    "\n\n"
                    "The likelihoods are binomial probabilities of 3 defects in 50: p(y | A) = C(50, 3) × 0.02³ × 0.98⁴⁷ = 0.0607 and p(y | B) = C(50, 3) × 0.06³ × 0.94⁴⁷ = 0.2311. Their ratio, 3.81, is the evidence: 3 defects are 3.81 times as probable from machine B as from machine A."
                    "\n\n"
                    "In odds form, the prior odds for B are 0.3/0.7 = 0.429, and the posterior odds are 0.429 × 3.81 = 1.632, so P(B | y) = 1.632/2.632 = 0.620. The inspection has moved the probability of machine B from 0.3 to 0.620."
                    "\n\n"
                    "The same evidence lands differently from other starting points: a prior of 0.1 for B gives a posterior of 0.297, and a prior of 0.5 gives 0.792. The likelihood ratio, 3.81, is the same in every case. A report should therefore give both numbers: the likelihood ratio, which any reader can combine with their own prior, and the posterior under the stated prior."
                ),
            },
            "code": {
                "title": "Updating beliefs about three conversion rates",
                "source": _CODE_BELIEF,
                "explanation": "With prior probabilities 0.25, 0.50 and 0.25 on conversion rates of 2%, 3% and 4%, and 9 conversions from 300 visitors, the likelihoods are 0.0688, 0.1338 and 0.0873 and the posterior is 0.162, 0.631 and 0.206. Processing the visitors in three batches of 100 gives exactly the same posterior. A sceptic who starts with 0.80 on the lowest rate ends at 0.693, 0.252 and 0.055: the same data, a different conclusion, because the prior differs.",
            },
            "practice": [
                "Repeat the machine example with 6 defects in 50 instead of 3: compute the likelihood ratio and the posterior probability of machine B for priors of 0.1, 0.3 and 0.5.",
                "In Step 1 of the build notebook, call grid_posterior on a grid of just three points, θ = 0.02, 0.03 and 0.04, with log prior np.log([0.25, 0.5, 0.25]) and width 1, and check that you reproduce the posterior 0.162, 0.631, 0.206 of the code example.",
                "Write one sentence reporting the posterior probability 0.631 for the 3% rate that names the model, the prior and the data it depends on.",
                "Choose a loss for the factory (for example, the cost of recalibrating the wrong machine) and find the decision that minimises posterior expected loss when P(B | y) = 0.620.",
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "Priors",
            "definition": "A prior distribution encodes beliefs about a parameter before seeing the data and must be specified on the same scale as the parameter being estimated.",
            "application": "Weakly informative priors stabilise estimates in small samples or when a logistic model separates, without dominating the likelihood.",
            "pitfall": "Placing a flat prior on a probability or log-odds scale and assuming it is uninformative on every transformed scale.",
            "objectives": [
                "Translate a stated belief such as 'about 25%, as confident as if we had seen 20 patients' into Beta parameters and check it with the prior predictive distribution.",
                "Use the change-of-variables rule to find what a flat prior on one scale implies on another, as Step 2 of the build does for θ and its log-odds.",
                "Explain how a weakly informative prior keeps a logistic regression finite under complete separation, and what then determines the estimate.",
            ],
            "sections": [
                {
                    "title": "Kinds of prior",
                    "body": (
                        "Priors are usually described by how much they say:"
                        "\n\n"
                        "- An informative prior encodes substantive knowledge, such as an earlier study. A Beta(a, b) prior for a proportion acts like a earlier successes and b earlier failures, so a + b is its prior sample size and a/(a + b) its mean."
                        "\n"
                        "- A weakly informative prior rules out values that are implausible without committing to a particular value. A normal prior with sd 2.5 on a log odds ratio puts about 95% of its mass between −4.9 and 4.9, so it treats odds ratios beyond about 134 as unlikely but is nearly flat over the range where real effects lie."
                        "\n"
                        "- A reference or default prior aims to let the data speak: the flat Beta(1, 1) and the Jeffreys prior Beta(0.5, 0.5) for a proportion are the usual choices."
                        "\n"
                        "- Sceptical and enthusiastic priors are deliberately chosen to represent a doubter and an advocate; they are the backbone of a prior sensitivity analysis."
                        "\n\n"
                        "None of these labels is a property of the prior alone. A Beta(1, 1) prior is weak next to 1,000 observations and strong next to 3. What matters is how much the prior says relative to the likelihood, and on which scale it says it."
                    ),
                },
                {
                    "title": "The scale of a prior and the change of variables",
                    "body": (
                        "A prior is a density, and densities change under reparametrisation. If z = g(θ) with g monotone and θ = h(z) its inverse, the density of z is"
                        "\n\n"
                        "    p_z(z) = p_θ(h(z)) × |dh(z)/dz|"
                        "\n\n"
                        "The second factor is the Jacobian. For the log-odds z = log(θ/(1 − θ)), the inverse is θ = 1/(1 + e^(−z)) and dθ/dz = θ(1 − θ). A flat prior on θ, p_θ = 1, therefore gives the log-odds the density θ(1 − θ): 0.25 at z = 0, 0.105 at z = 2, 0.0177 at z = 4 and only 0.0025 at z = 6. It is a bump, not a flat line, and it says that extreme log-odds are unlikely."
                        "\n\n"
                        "The reverse is just as informative. A prior that is flat on z over [−10, 10] puts 70.6% of its mass on θ < 0.05 or θ > 0.95, against 10% for a flat prior on θ (Step 2 of the build computes both). Flat on an unbounded scale cannot be normalised at all, which is why such improper priors are only acceptable when the posterior turns out to be proper."
                        "\n\n"
                        "The practical rule: decide the scale on which you can state a belief, put the prior there, and transform it with the Jacobian to see what it implies on every scale a reader will look at."
                    ),
                },
                {
                    "title": "Eliciting a prior and checking it",
                    "body": (
                        "Experts rarely think in Beta parameters, so elicitation translates statements they can make into a distribution. Two common routes for a proportion:"
                        "\n\n"
                        "1. A central value m and an equivalent sample size s: 'about 25%, as confident as if we had seen 20 patients' gives a = m × s = 5 and b = (1 − m) × s = 15."
                        "\n"
                        "2. Two quantiles: 'a 5% chance it is below 10% and a 5% chance it is above 40%', solved numerically for a and b."
                        "\n\n"
                        "Then check the result in two ways. First, show the expert the prior's own summaries, such as its 90% interval, and ask whether they recognise their belief. Second, and more powerful, simulate the prior predictive distribution: data that the prior and the model together consider plausible. Experts often judge observable quantities, such as 'how many of the next 20 patients will improve', far better than parameters."
                        "\n\n"
                        "A prior that implies absurd data is wrong even if every parameter value it allows looks reasonable on its own. This matters most in models with several parameters, where individually vague priors can combine into an implausible prior predictive distribution, for example predicted probabilities piled up at 0 and 1 in a logistic regression with many predictors."
                    ),
                },
                {
                    "title": "Weakly informative priors and separation",
                    "body": (
                        "In logistic regression, complete separation means that some linear combination of the predictors splits the zeros from the ones perfectly. The likelihood then keeps increasing as the coefficient grows, and the maximum likelihood estimate does not exist: software reports an enormous coefficient with an enormous standard error, or a convergence warning."
                        "\n\n"
                        "The code example below shows this on six points. The log-likelihood of the slope is −1.829 at β = 1, −0.171 at β = 5, −9.1 × 10⁻⁵ at β = 20 and −1.9 × 10⁻²² at β = 100, approaching 0 without ever reaching a maximum. A weakly informative prior β ~ N(0, 2.5²) adds −β²/(2 × 2.5²) to the log posterior. That penalty grows without bound while the log-likelihood can gain at most a small, bounded amount, so the log posterior has a finite maximum, here at β = 2.503."
                        "\n\n"
                        "Be clear about what this estimate means. Under separation the data say only that the slope is large and positive; how large is decided by the prior, and the posterior mode moves with the prior scale. The prior has stabilised the estimate, not discovered it. A report should say that the data are separated, give the prior, and show how the estimate changes with the prior scale, which the practice tasks ask you to do."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: eliciting a prior for the pilot",
                "body": (
                    "A clinician expects the new protocol to help about 25% of patients and is 'about as confident as if I had already seen 20 patients'. That gives a Beta(0.25 × 20, 0.75 × 20) = Beta(5, 15) prior, with mean 0.25, sd 0.094 and a central 90% interval from 0.110 to 0.419. It gives a 7.0% chance that the rate exceeds 0.4."
                    "\n\n"
                    "The prior predictive distribution for the next 20 patients is beta-binomial with mean 5 and sd 2.67. It gives probability 0.060 to 10 or more improvements and 0.080 to at most 1. Asked directly, the clinician can judge these statements about patients far more reliably than statements about θ. If they find a 6.0% chance of 10 or more improvements too low, the prior is too pessimistic or too confident and should be widened."
                    "\n\n"
                    "For contrast, the flat Beta(1, 1) prior gives probability 11/21 = 0.524 to 10 or more improvements, because it makes every count from 0 to 20 equally likely in advance. After 7 improvements in 20 patients the elicited prior becomes Beta(12, 28) with mean 0.300, between the prior mean 0.25 and the observed 0.35, with weights 20/40 and 20/40 because the prior and the data are worth 20 patients each."
                ),
            },
            "code": {
                "title": "Separation, a weakly informative prior and the scale of a flat prior",
                "source": _CODE_PRIORS,
                "explanation": "On the separated data the log-likelihood climbs towards 0 as the slope grows: −1.829e+00 at β = 1, −1.713e-01 at 5, −9.080e-05 at 20 and −1.929e-22 at 100, so no finite maximum exists. Adding a N(0, 2.5²) prior gives a posterior mode of 2.503, a finite estimate whose size the prior sets. The last line shows a flat prior on θ seen on the log-odds scale: density 0.25 at z = 0, 0.105 at 2, 0.0177 at 4 and 0.0025 at 6.",
            },
            "practice": [
                "Convert 'about 10%, as confident as if we had seen 50 earlier customers' into a Beta prior, then compute its 90% interval and the prior predictive probability of 10 or more successes in 40 trials.",
                "In Step 2 of the build notebook, extend the cell on flat priors: compute the fraction of prior mass that a flat prior on the log-odds over [−5, 5] puts on θ < 0.05 or θ > 0.95.",
                "Refit the separated logistic example of the code with prior sds of 1, 2.5 and 10, tabulate the posterior mode, and explain why it grows with the prior sd.",
                "Write the prior paragraph of a report for the pilot: the prior, its justification on the θ scale, and what it implies for the next 20 patients.",
            ],
            "build_step": 2,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Likelihood",
            "definition": "The likelihood is the probability or density of the observed data viewed as a function of the parameters, and on its own it is not a probability distribution over those parameters.",
            "application": "It carries the information the data provide under the model and is the shared ingredient of frequentist and Bayesian inference.",
            "pitfall": "Treating the likelihood of a parameter value as the probability that the parameter equals that value.",
            "objectives": [
                "Write the binomial log-likelihood so that θ = 0 and θ = 1 give 0 or −∞ rather than nan, as binomial_log_likelihood does in Step 1 of the build.",
                "Show numerically that a likelihood does not integrate to 1 over the parameter, and explain why it needs no Jacobian when the parameter is transformed.",
                "Compare parameter values with likelihood ratios and explain why proportional likelihoods lead to the same posterior.",
            ],
            "sections": [
                {
                    "title": "From a model to a likelihood",
                    "body": (
                        "A statistical model is a family of distributions for the data, p(y | θ), one for each value of the parameter. Before the data arrive, p(y | θ) with θ fixed is a distribution over possible datasets. After they arrive, y is fixed and the same expression, read as a function of θ, is the likelihood L(θ) = p(y | θ)."
                        "\n\n"
                        "For n observations that are independent given θ, the likelihood is a product, and its logarithm a sum:"
                        "\n\n"
                        "    L(θ) = Π_i p(y_i | θ),   ℓ(θ) = log L(θ) = Σ_i log p(y_i | θ)"
                        "\n\n"
                        "For k successes in n trials with success probability θ,"
                        "\n\n"
                        "    ℓ(θ) = log C(n, k) + k log θ + (n − k) log(1 − θ)"
                        "\n\n"
                        "Terms that do not involve θ, such as log C(n, k), do not change the shape of the likelihood, so they can be dropped when comparing values of θ or computing a posterior. They must be kept when the absolute value matters, as it does for the marginal likelihoods behind Bayes factors."
                        "\n\n"
                        "The likelihood is also where most modelling assumptions live: independence, the distribution family, how the data were selected. A prior can be debated in a sentence; a wrong likelihood can be invisible until a posterior predictive check exposes it."
                    ),
                },
                {
                    "title": "Why the likelihood is not a distribution over θ",
                    "body": (
                        "A density over θ must integrate to 1 over θ. The likelihood need not, and usually does not. For a binomial count, the integral over θ is the same for every k:"
                        "\n\n"
                        "    ∫₀¹ C(n, k) θᵏ (1 − θ)ⁿ⁻ᵏ dθ = 1/(n + 1)"
                        "\n\n"
                        "so with n = 20 the area under the likelihood is 1/21 = 0.04762, as the code below confirms numerically. The value L(0.35) = 0.1844 is the probability of the observed data if θ were 0.35. It is not the probability that θ equals 0.35, which for a continuous parameter is 0 under any distribution."
                        "\n\n"
                        "The difference shows up under reparametrisation. A density over θ picks up a Jacobian when the parameter is transformed, because probability mass must be conserved. A likelihood does not: it is a probability of the data evaluated at a parameter value, and relabelling the parameter does not change that probability. Hence the maximum likelihood estimate is invariant, so the MLE of logit(θ) is the logit of the MLE of θ (the code finds 0.3500 both ways). A posterior mode is not invariant, because the posterior is a density and its Jacobian moves the peak."
                    ),
                },
                {
                    "title": "Comparing values with likelihood ratios",
                    "body": (
                        "Because the scale of a likelihood is arbitrary, only ratios carry meaning. With 7 successes in 20, L(0.35)/L(0.25) = 0.1844/0.1124 = 1.64: the observed data are 1.64 times as probable if θ = 0.35 as if θ = 0.25. That is weak evidence. With 70 successes in 200 the same ratio is far larger, which is what more data means."
                        "\n\n"
                        "The likelihood principle says that two experiments whose likelihood functions are proportional carry the same evidence about θ. Suppose one trial fixed n = 20 in advance and another kept recruiting until the 13th patient who did not improve, which happened to be the 20th patient, with 7 improvements. The likelihoods are"
                        "\n\n"
                        "    C(20, 7) θ⁷ (1 − θ)¹³   and   C(19, 7) θ⁷ (1 − θ)¹³"
                        "\n\n"
                        "which differ only by a constant, so their ratios, and the posteriors under any prior, are identical. Frequentist p-values depend on the stopping rule as well, because they sum over datasets that were not observed: for H₀: θ = 0.25 against θ > 0.25 the two designs give 0.214 and 0.175. Bayesian inference obeys the likelihood principle, which is why the stopping rule does not affect the posterior, although it still affects which data you end up with."
                    ),
                },
                {
                    "title": "Working on the log scale",
                    "body": (
                        "Probabilities of whole datasets are tiny. The product of 2,000 probabilities between 0.35 and 0.65 is about e^(−1297), far below the smallest positive double-precision number, so the code example prints 0.0 for the product while the sum of the logs, −1297.4, is computed without difficulty. Work with ℓ(θ) throughout and exponentiate only after subtracting the maximum, as grid_posterior does in Step 1 of the build."
                        "\n\n"
                        "Two numerical details recur:"
                        "\n\n"
                        "- At θ = 0 with k = 0, the term k log θ is 0 × (−∞), which floating point evaluates to nan. The correct value is 0, since θ⁰ = 1. SciPy's special.xlogy(k, θ) and special.xlog1py(n − k, −θ) implement exactly that convention, and special.gammaln gives log C(n, k) without overflow."
                        "\n"
                        "- log(1 − θ) loses precision when θ is tiny; log1p(−θ) does not."
                        "\n\n"
                        "On the log scale the contributions of independent observations simply add, which also makes gradients easy: the derivative of ℓ(θ) is a sum of per-observation terms. Samplers and optimisers therefore always work with log densities, and every function in the build notebook returns logs rather than probabilities."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the same evidence from two designs",
                "body": (
                    "Seven of 20 patients improved. Design 1 fixed n = 20 in advance. Design 2 recruited until the 13th patient who did not improve, who happened to be patient 20."
                    "\n\n"
                    "Under design 1, L(θ) = C(20, 7) θ⁷ (1 − θ)¹³ with C(20, 7) = 77,520, so L(0.35) = 0.1844 and L(0.25) = 0.1124. Under design 2 the last patient is fixed as a non-improvement and the 7 improvements can fall anywhere among the first 19, so L(θ) = C(19, 7) θ⁷ (1 − θ)¹³ with C(19, 7) = 50,388, giving L(0.35) = 0.1199 and L(0.25) = 0.0731."
                    "\n\n"
                    "The values differ, but the ratio L(0.35)/L(0.25) is 1.64 under both designs, because the constants cancel. With a flat prior both designs give the same Beta(8, 14) posterior, with mean 0.364 and P(θ > 0.25) = 0.870."
                    "\n\n"
                    "A one-sided p-value for H₀: θ = 0.25 is 0.214 under design 1, the probability of 7 or more improvements in 20, and 0.175 under design 2, the probability of 7 or more improvements before the 13th non-improvement. The data are identical; only the set of datasets that might have occurred has changed. Whether that should matter is a long-running debate, but you should know which approach respects the likelihood principle and which does not."
                ),
            },
            "code": {
                "title": "Likelihood values, ratios and the log scale",
                "source": _CODE_LIKELIHOOD,
                "explanation": "For 7 successes in 20, L(0.35) = 0.1844 and L(0.25) = 0.1124, a likelihood ratio of 1.64. The area under L(θ) is 0.04762, exactly 1/(n + 1), so the likelihood is not a density over θ. The product of 2,000 probabilities underflows to 0.0 while the sum of their logs, −1297.4, is fine. Maximising over θ or over logit(θ) gives the same estimate, 0.3500, because a likelihood needs no Jacobian. The last line confirms the formula against SciPy.",
            },
            "practice": [
                "Compute the likelihood ratio L(0.35)/L(0.25) for 70 successes in 200 trials and compare it with 1.64 for 7 in 20. What does the change say about the information in the larger sample?",
                "In Step 1 of the build notebook, call binomial_log_likelihood for k = 0, n = 10 at θ = 0, 0.1 and 1, confirm that you get 0, a finite negative number and −∞, and say where this likelihood has its maximum.",
                "Write the log-likelihood of n independent Poisson counts and identify the terms that can be dropped when comparing values of λ but not when computing a marginal likelihood.",
                "Explain in two sentences why the posterior modes of θ and of logit(θ) are not related by the logit function, while the maximum likelihood estimates are.",
            ],
            "build_step": 1,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Conjugate models",
            "definition": "A conjugate prior belongs to a family that is closed under the update, so the posterior stays in the same family with parameters updated by simple rules.",
            "application": "Beta-binomial and normal-normal models give closed-form posteriors that are useful for checking samplers and for teaching the update.",
            "pitfall": "Choosing conjugacy first and accepting a prior that contradicts substantive knowledge because the algebra is convenient.",
            "objectives": [
                "Derive the Beta-Binomial and Normal-Normal posteriors by recognising the kernel, and implement them as beta_binomial_update and normal_normal_update.",
                "Update a Gamma-Poisson model in the shape-rate parametrisation and avoid the rate-versus-scale confusion in NumPy and SciPy.",
                "Use an exact conjugate posterior as the test case for a sampler, as Step 5 of the build does for its Metropolis sampler.",
            ],
            "sections": [
                {
                    "title": "Recognising the kernel",
                    "body": (
                        "Conjugate updates are derived by writing posterior ∝ likelihood × prior, dropping every factor that does not involve the parameter, and recognising what is left. For k successes in n trials and a Beta(a, b) prior,"
                        "\n\n"
                        "    p(θ | k) ∝ θᵏ (1 − θ)ⁿ⁻ᵏ × θᵃ⁻¹ (1 − θ)ᵇ⁻¹ = θᵃ⁺ᵏ⁻¹ (1 − θ)ᵇ⁺ⁿ⁻ᵏ⁻¹"
                        "\n\n"
                        "which is the kernel of a Beta(a + k, b + n − k) density. The normalising constant then follows from the known Beta density, so no integral has to be computed."
                        "\n\n"
                        "The update has a transparent reading. The prior acts like a earlier successes and b earlier failures, and the posterior mean is a weighted average:"
                        "\n\n"
                        "    (a + k)/(a + b + n) = w × a/(a + b) + (1 − w) × k/n,   w = (a + b)/(a + b + n)"
                        "\n\n"
                        "The weight on the prior mean is its share of the combined sample size. A Beta(2, 8) prior worth 10 patients, combined with 7 improvements in 20 patients, gives Beta(9, 21) with mean 0.300 = (10/30) × 0.2 + (20/30) × 0.35. Updating one patient at a time, in any order, ends at the same Beta(9, 21), which Step 2 of the build checks."
                    ),
                },
                {
                    "title": "The Normal-Normal model in precision form",
                    "body": (
                        "Take observations y_1, …, y_n ~ N(μ, σ²) with σ known, and a prior μ ~ N(μ₀, s₀²), where s₀ and σ are standard deviations. As a function of μ the log posterior is"
                        "\n\n"
                        "    −(μ − μ₀)²/(2s₀²) − Σ_i (y_i − μ)²/(2σ²) + const"
                        "\n\n"
                        "a quadratic in μ, so the posterior is normal. Collecting the μ² and μ terms gives its parameters, most cleanly in terms of precisions, the reciprocals of variances:"
                        "\n\n"
                        "    1/s_n² = 1/s₀² + n/σ²"
                        "\n"
                        "    μ_n = s_n² × (μ₀/s₀² + Σ_i y_i/σ²)"
                        "\n\n"
                        "Precisions add, and the posterior mean is a precision-weighted average of the prior mean and the sample mean ȳ. In Step 2 of the build, a N(50, 10²) prior has precision 0.01 while eight readings with σ = 4 have precision 8/16 = 0.5, so the prior moves the estimate only from ȳ = 55.98 to 55.86, and the posterior sd is 1.40."
                        "\n\n"
                        "The known-σ assumption is what keeps the model conjugate with a single normal prior. With σ unknown, the conjugate family is the normal-inverse-gamma, and the marginal posterior of μ becomes a Student t distribution, wider than the normal because σ must be estimated too."
                    ),
                },
                {
                    "title": "A short catalogue, and the parametrisation trap",
                    "body": (
                        "The conjugate pairs worth knowing:"
                        "\n\n"
                        "- Beta prior, binomial or Bernoulli likelihood: Beta(a + k, b + n − k)."
                        "\n"
                        "- Gamma prior with shape α and rate β, Poisson counts y_1, …, y_n: Gamma(α + Σ y_i, β + n). The prior acts like β earlier observation periods containing α events in total."
                        "\n"
                        "- Gamma prior on the rate of exponential waiting times t_1, …, t_n: Gamma(α + n, β + Σ t_i)."
                        "\n"
                        "- Dirichlet prior, multinomial counts: add the counts to the Dirichlet parameters."
                        "\n"
                        "- Normal prior, normal data with known variance: precisions add, as in the previous section."
                        "\n\n"
                        "Every one of these has more than one parametrisation, and mixing them up is the most common bug in conjugate code. The gamma distribution is written with a rate β (mean α/β) in most textbooks, but NumPy's rng.gamma(shape, scale) and SciPy's stats.gamma(a, scale=…) take the scale 1/β. Passing the rate where the scale is expected does not raise an error; it silently returns a different distribution. The normal distribution invites the same confusion between the standard deviation, the variance and the precision."
                        "\n\n"
                        "The defence is to write the parametrisation next to every distribution in code and prose, and to test each update against a brute-force grid, as Step 2 of the build does."
                    ),
                },
                {
                    "title": "Conjugacy as a test, not a modelling choice",
                    "body": (
                        "Conjugate models are rarely the model you would choose on substantive grounds, but they are invaluable as test cases. A sampler, a variational approximation or a grid integrator applied to a conjugate model must reproduce a posterior whose mean, sd and quantiles are known exactly. Step 5 of the build checks its Metropolis sampler this way against Beta(8, 14)."
                        "\n\n"
                        "The code example shows why this matters. A Metropolis sampler on z = logit(θ) needs the Jacobian θ(1 − θ). With it, the sampled mean is 0.3632 against the exact 0.3636; without it, the sampler targets Beta(7, 13) instead and returns 0.3488. A shift of 0.015 in a posterior mean would pass unnoticed in a real analysis. Against an exact answer it is unmistakable."
                        "\n\n"
                        "When the prior family does not match what you believe, convenience should give way. A prior with two modes, heavy tails or a hard bound cannot be expressed in the conjugate family. A mixture of conjugate priors is still conjugate, with mixture weights updated by the marginal likelihood of each component, and it can approximate many shapes. Beyond that, a grid or a sampler handles any prior you can write down as a log density, which is the point of Steps 1 and 5 of the build."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a Gamma-Poisson update for support tickets",
                "body": (
                    "A help desk models the monthly number of tickets per customer as Poisson with rate λ. Before the data it expects about 4 tickets per customer but is unsure, and it uses a Gamma prior with shape 2 and rate 0.5: mean 2/0.5 = 4, with a central 95% interval from 0.48 to 11.14."
                    "\n\n"
                    "In the simulated data of Step 7 of the build, 60 customers file 173 tickets, a mean of 2.883. The update adds the total count to the shape and the number of customers to the rate:"
                    "\n\n"
                    "    Gamma(2 + 173, 0.5 + 60) = Gamma(175, 60.5)"
                    "\n\n"
                    "The posterior mean is 175/60.5 = 2.893, with sd √175/60.5 = 0.219 and a 95% interval from 2.480 to 3.337. The prior's weight in the posterior mean is 0.5/60.5 = 0.008, against 60/60.5 = 0.992 for the data, so 60 customers overwhelm a prior worth half a customer-month."
                    "\n\n"
                    "Passing the rate 60.5 to SciPy as a scale gives a distribution with mean 175 × 60.5 = 10,587.5, an error that is easy to spot here but silent when the rate is close to 1. And conjugacy says nothing about fit: Step 7 shows that these counts have far more zeros and far more spread than any Poisson model allows, so the tidy posterior above describes a model that is wrong for the data."
                ),
            },
            "code": {
                "title": "Checking a Metropolis sampler against a conjugate posterior",
                "source": _CODE_CONJUGATE,
                "explanation": "The exact Beta(8, 14) posterior has mean 0.3636 and sd 0.1003. A random-walk Metropolis sampler on the logit scale, with the Jacobian included, gives 0.3632 and 0.1002 from 18,000 kept draws. Without the Jacobian it samples a different distribution, Beta(7, 13), and returns mean 0.3488 and sd 0.1041. A difference of 0.015 in the mean is small enough to miss in a real analysis; against an exact answer it is plain.",
            },
            "practice": [
                "Derive the posterior for exponential waiting times with a Gamma(α, β) prior on the rate, and check it numerically with grid_posterior from Step 1 of the build.",
                "In Step 5 of the build notebook, drop the Jacobian from logit_beta_log_density and measure how far the Metropolis estimate of the mean moves from 8/22.",
                "Show that updating the Normal-Normal model of Step 2 with its eight readings one at a time gives the same posterior as normal_normal_update with all eight at once.",
                "Use a 50:50 mixture of Gamma(2, rate 0.5) and Gamma(20, rate 10) as the prior for the ticket rate and compute the posterior mixture weights from each component's marginal likelihood.",
            ],
            "build_step": 5,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Posterior summaries",
            "definition": "Posterior summaries such as the mean, median, mode and quantiles each answer a different question, and under skew or multimodality they can disagree sharply.",
            "application": "A median and an 89% interval usually communicate a skewed rate parameter better than a mean and standard deviation.",
            "pitfall": "Reporting only the posterior mean for a bimodal posterior and hiding that the parameter has two plausible regions.",
            "objectives": [
                "Match the posterior mean, median and mode to the squared, absolute and zero-one losses that they minimise.",
                "Compute the summaries of a skewed posterior from draws and say which of them survive a transformation such as the logit.",
                "Recognise a multimodal posterior and report its modes and their probabilities instead of a single mean, using the bimodal example of Step 3 of the build.",
            ],
            "sections": [
                {
                    "title": "Point summaries answer a loss",
                    "body": (
                        "Choosing one number to represent a posterior is a decision, and decision theory says which number to choose: the value a that minimises the posterior expected loss E[L(θ, a) | y]. Different losses give different answers."
                        "\n\n"
                        "- Squared loss, L = (θ − a)². Since E[(θ − a)² | y] = Var(θ | y) + (E[θ | y] − a)², the minimum is at the posterior mean."
                        "\n"
                        "- Absolute loss, L = |θ − a|. The derivative of the expected loss with respect to a is P(θ < a | y) − P(θ > a | y), which is zero at the posterior median."
                        "\n"
                        "- Zero-one loss, which charges 1 unless a is within a tiny distance of θ. In the limit the best choice is the posterior mode, the maximum a posteriori (MAP) estimate."
                        "\n\n"
                        "Asymmetric losses lead to other quantiles. If underestimating by one unit costs c_u and overestimating costs c_o, the optimal a is the c_u/(c_u + c_o) quantile of the posterior. A spare-parts planner who loses three times as much from a shortage as from surplus stock should plan for the 0.75 quantile of demand, not for its mean."
                        "\n\n"
                        "So 'the' estimate does not exist until the question, and its loss, are known. A report that gives the mean should do so because squared error is a reasonable description of the cost of being wrong, not by default."
                    ),
                },
                {
                    "title": "Skewed posteriors and transformations",
                    "body": (
                        "Posteriors for rates, variances and small probabilities are usually right-skewed, and then mode < median < mean. One failure in 30 units with a flat prior gives Beta(2, 30), whose mean is 0.0625, median 0.0536 and mode 0.0333: three defensible answers to 'what is the failure rate?', the largest almost twice the smallest."
                        "\n\n"
                        "The summaries also behave differently under transformation, and analyses often move between scales, such as probability and log-odds, or rate and log-rate."
                        "\n\n"
                        "- The median commutes with any increasing transformation g: median(g(θ)) = g(median(θ)), because the transformation preserves order. The code example finds −2.8679 for both the median of the log-odds and the logit of the median."
                        "\n"
                        "- The mean does not: E[g(θ)] ≠ g(E[θ]) unless g is linear. The mean of the log-odds is −2.9591 while the logit of the mean is −2.7056."
                        "\n"
                        "- The mode does not either, because the density picks up a Jacobian under the transformation, which moves the peak."
                        "\n\n"
                        "For skewed posteriors a median with an interval is therefore usually the most robust choice, and quantiles, including interval endpoints, can be reported on any scale by transforming them. If you report a mean, state the scale, and compute it on that scale from the draws rather than transforming a mean from another scale."
                    ),
                },
                {
                    "title": "Multimodal posteriors",
                    "body": (
                        "A posterior can have several separated modes: in mixture models, where component labels can be swapped; in models whose parameters are only identified up to sign; when prior and likelihood conflict, the prior favouring one region and the data another; or when the data are compatible with two distinct explanations."
                        "\n\n"
                        "Every single-number summary fails here. The mean averages across the modes and can fall in a valley of almost zero density; the median can fall in the valley too; the mode reports one peak and hides the other. Intervals suffer the same way. The highest-density region at 95% may consist of two separate intervals, while a single interval, equal-tailed or shortest, must bridge the gap and include values the posterior considers almost impossible. Step 3 of the build shows a single 95% interval running from −6.29 to 6.90 across a gap that holds 0.16% of the draws."
                        "\n\n"
                        "Report a multimodal posterior by its structure: where the modes are, how much probability each carries, how wide each is, and a plot. If the decision depends only on, say, the sign of θ, report P(θ > 0) directly. And check that the modes are real rather than an artefact of a sampler that has not mixed, which the lesson on model checking and Step 6 of the build address."
                    ),
                },
                {
                    "title": "Summaries from draws, and their Monte Carlo error",
                    "body": (
                        "Outside conjugate models, summaries are computed from posterior draws θ⁽¹⁾, …, θ⁽ˢ⁾: the sample mean, the sample median, sample quantiles. These are estimates, with Monte Carlo error on top of the posterior uncertainty they describe."
                        "\n\n"
                        "For the mean, the Monte Carlo standard error is"
                        "\n\n"
                        "    MCSE = sd(θ | y) / √ESS"
                        "\n\n"
                        "where ESS, the effective sample size, equals S for independent draws and is smaller for the correlated draws of a Markov chain (Step 6 of the build). Quantiles in the tails have larger Monte Carlo error than the centre, because few draws fall there; the 2.5% quantile from 1,000 draws rests on about 25 of them."
                        "\n\n"
                        "The mode is the hardest summary to estimate from draws, because it needs a density estimate, such as a histogram or a kernel smoother, whose answer depends on the bin width or bandwidth. When a mode is needed, find it by optimising the log posterior directly."
                        "\n\n"
                        "Report summaries to the precision the Monte Carlo error supports. If the MCSE of a mean is 0.002, the third decimal is noise; printing 0.36563 suggests a precision the computation does not have."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: summarising a two-mode posterior",
                "body": (
                    "Suppose a posterior is the mixture 0.3 × N(−5, 1) + 0.7 × N(5, 1): two narrow peaks, 30% of the probability near −5 and 70% near +5. This is the target used in Steps 3 and 6 of the build."
                    "\n\n"
                    "Its mean is 0.3 × (−5) + 0.7 × 5 = 2.0 and its sd is 4.69. A reader given 'mean 2.0, sd 4.69' pictures one broad hump centred on 2. In fact the density at 2.0 is 0.0031, against 0.279 at the main mode, a ratio of 0.011, and the interval from 1 to 3 holds only 0.016 of the probability. The mean is a value the posterior considers nearly impossible."
                    "\n\n"
                    "The median is 4.43, inside the main peak but pulled 0.57 below its centre by the other mode. The modes are at −5 and 5, and P(θ < 0) = 0.30."
                    "\n\n"
                    "An accurate summary reads: 'the posterior has two modes, near −5 (probability 0.30) and near +5 (probability 0.70), each with sd about 1'. If the decision depends on the sign, the number to report is P(θ < 0) = 0.30, which no point summary conveys."
                ),
            },
            "code": {
                "title": "Mean, median and mode as answers to different losses",
                "source": _CODE_SUMMARIES,
                "explanation": "For Beta(2, 30) the mean is 0.0625, the median 0.0536 and the mode 0.0333. Minimising expected loss over 1,501 candidate values reproduces the first two from the draws: squared loss is smallest at 0.0626, the draws' mean, and absolute loss at 0.0538, the draws' median. On the log-odds scale the median of the transformed draws equals the logit of the median, −2.8679, while the mean of the log-odds, −2.9591, differs from the logit of the mean, −2.7056.",
            },
            "practice": [
                "For a Gamma(175, rate 60.5) posterior, compute the mean, median and mode of λ and of log λ, and say which of the three commute with the logarithm.",
                "In Step 3 of the build notebook, compute the mean, the median and both modes of the bimodal draws, and write a two-sentence summary that a reader cannot misread.",
                "Show that the summary minimising a loss of 3 per unit of underestimation and 1 per unit of overestimation is the 0.75 quantile, and compute it for Beta(2, 30).",
            ],
            "build_step": 3,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Credible intervals",
            "definition": "An equal-tailed 95% credible interval runs from the 2.5th to the 97.5th posterior quantile, while a highest-density interval is the shortest interval holding 95% posterior probability.",
            "application": "Credible intervals communicate parameter uncertainty directly under the stated prior and model.",
            "pitfall": "Describing a credible interval as if it guaranteed 95% frequentist coverage, which it does not by construction.",
            "objectives": [
                "Compute equal-tailed and highest-density intervals from posterior draws, as equal_tailed_interval and hdi do in Step 3 of the build, and check them against exact quantiles.",
                "Measure by simulation the frequentist coverage of a credible interval, both for fixed parameter values and for parameters drawn from the prior.",
                "Explain why equal-tailed intervals transform with the parameter while highest-density intervals do not.",
            ],
            "sections": [
                {
                    "title": "Two ways to hold 95%",
                    "body": (
                        "A 95% credible interval is any interval with posterior probability 0.95. Two constructions are standard."
                        "\n\n"
                        "The equal-tailed interval (ETI) leaves 2.5% of the posterior probability in each tail: its endpoints are the 0.025 and 0.975 quantiles. From S draws it is just a pair of sample quantiles."
                        "\n\n"
                        "The highest-density interval (HDI) contains the values with the highest posterior density:"
                        "\n\n"
                        "    HDR = {θ : p(θ | y) ≥ c},   with c chosen so that P(θ ∈ HDR | y) = 0.95"
                        "\n\n"
                        "For a unimodal posterior this region is an interval, it is the shortest interval with 95% probability, and the density is equal at its two ends. For Beta(2, 30) the exact HDI runs from 0.0016 to 0.1449, with density 1.439 at both ends. For a multimodal posterior the region can be a union of separate intervals."
                        "\n\n"
                        "From draws, the HDI is found by sorting them and sliding a window that contains a fixed number of draws, keeping the narrowest window, which is what hdi does in Step 3 of the build. The method assumes a unimodal posterior: on two separated modes it returns one wide interval across the gap."
                        "\n\n"
                        "For a symmetric unimodal posterior the two intervals coincide. They differ for skewed posteriors, where the HDI shifts towards the mode and is shorter."
                    ),
                },
                {
                    "title": "What 95% does and does not promise",
                    "body": (
                        "A credible interval makes a conditional statement: given the model, the prior and the data, θ lies in the interval with probability 0.95. It makes no promise about repeated sampling with θ held fixed, which is what a confidence interval promises."
                        "\n\n"
                        "There is one exact frequentist property. If θ is drawn from the very prior used in the analysis, and data are then drawn given θ, a 95% credible interval covers θ with probability exactly 0.95, averaged over both θ and the data. The code example confirms this with a flat prior and n = 30: coverage 0.952 over 20,000 simulations."
                        "\n\n"
                        "For a fixed θ, coverage can be higher or lower. In the same simulation it is 0.965 at θ = 0.01, 0.939 at 0.05, 0.929 at 0.30 and 0.957 at 0.50: close to 95% but not exact, partly because binomial data are discrete. With an informative prior far from the true θ, coverage at that θ can be much lower, and that is not a malfunction: the prior said such values were unlikely."
                        "\n\n"
                        "In regular models with large samples, credible and confidence intervals nearly coincide, so the distinction matters most in small samples, near boundaries and with informative priors. That is exactly where people are most tempted to describe a credible interval as if it had guaranteed coverage."
                    ),
                },
                {
                    "title": "Choosing between the two",
                    "body": (
                        "Each interval has properties the other lacks."
                        "\n\n"
                        "- Invariance. Equal-tailed endpoints are quantiles, and quantiles transform with any increasing function, so the ETI of logit(θ) is the logit of the ETI of θ. The HDI is not invariant, because densities change under transformation. In the code example, the HDI of θ for Beta(2, 30) runs from 0.0011 to 0.1446, but the HDI of the log-odds, mapped back to θ, runs from 0.0096 to 0.1854: the same posterior, a different 'shortest' interval."
                        "\n"
                        "- Length. The HDI is the shortest on the scale where it was computed, which can matter for skewed posteriors near a boundary. For Beta(2, 30) the exact widths are 0.1433 for the HDI and 0.1591 for the ETI."
                        "\n"
                        "- Stability. Both need draws in the tails, but the HDI also depends on the local density of draws at its ends, and with few effective draws its endpoints are noisier than quantiles."
                        "\n\n"
                        "Which level to use is a reporting choice. A level of 95% is conventional; 89% or 90% intervals have the practical advantage that their endpoints are estimated from more draws, so they are more stable. Choose one level for a report, state it, and do not change it to make a result look cleaner."
                    ),
                },
                {
                    "title": "Reporting intervals honestly",
                    "body": (
                        "An interval in a report should carry four labels: its type (equal-tailed or HDI), its level, the scale it is computed on, and the prior and model it is conditional on. 'A 95% equal-tailed credible interval for the failure rate, under a flat prior, from 0.008 to 0.167' can be checked and reproduced; '95% CI 0.008 to 0.167' cannot."
                        "\n\n"
                        "Report the Monte Carlo precision of the endpoints when they come from a sampler, and round them accordingly. Running the sampler again with a different seed is the simplest check: endpoints that move in the third decimal should not be printed to the fourth."
                        "\n\n"
                        "Finally, do not use an interval as a test. Asking whether a 95% interval 'excludes' a value turns a continuous summary into a binary verdict and throws away information. If the decision depends on whether θ exceeds a threshold, report P(θ > threshold | y) directly. For Beta(2, 30) that gives statements such as P(θ < 0.10) = 0.830 and P(θ < 0.20) = 0.991, which answer a reliability question far better than whether 0.10 lies inside an interval."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: intervals for a rare failure rate",
                "body": (
                    "One unit in 30 failed, and with a flat prior the posterior for the failure rate is Beta(2, 30)."
                    "\n\n"
                    "The 95% equal-tailed interval runs from the 0.025 quantile to the 0.975 quantile: 0.0079 to 0.1670, a width of 0.1591. The 95% HDI runs from 0.0016 to 0.1449, a width of 0.1433, about 10% shorter. It moves towards 0 because that is where the density is highest; the mode is 1/30 = 0.0333. At both HDI endpoints the density is 1.439, the defining property of the shortest interval. An 89% equal-tailed interval runs from 0.0122 to 0.1408."
                    "\n\n"
                    "All of these intervals carry the stated probability under the flat prior and the binomial model. None of them alone tells a reliability engineer what they need, which is the probability that the rate is acceptable. Computed directly, P(θ < 0.10 | y) = 0.830 and P(θ < 0.05 | y) = 0.463. If the specification requires a failure rate below 5%, the honest summary is that the data make it slightly less likely than not that the specification is met, not that 0.05 lies inside the interval."
                ),
            },
            "code": {
                "title": "Coverage of credible intervals, and the HDI under a change of scale",
                "source": _CODE_INTERVALS,
                "explanation": "With a flat prior and n = 30, the 95% equal-tailed interval covers a fixed θ in 0.965, 0.939, 0.929 and 0.957 of 20,000 repetitions for θ = 0.01, 0.05, 0.30 and 0.50: close to 95%, but not exact. When θ is drawn from the flat prior itself, the coverage is 0.952, as theory requires. For Beta(2, 30), the ETI is (0.0079, 0.1670) and the HDI of θ is (0.0011, 0.1446), but the HDI of the log-odds mapped back is (0.0096, 0.1854).",
            },
            "practice": [
                "Repeat the coverage simulation with n = 300, and again with a Beta(5, 15) prior. For which fixed values of θ does coverage fall furthest below 95%, and why?",
                "In Step 3 of the build notebook, compute 50%, 89% and 95% HDIs of the Beta(2, 30) draws with your hdi function and check that each lies inside the next.",
                "Measure how much the endpoints of a 95% equal-tailed interval vary across 100 independent runs of 1,000 draws, and compare with runs of 10,000 draws.",
                "Rewrite 'there is a 95% chance the true rate lies between 0.008 and 0.167' so that it names the interval type, the prior and the model.",
            ],
            "build_step": 3,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "Predictive distributions",
            "definition": "The posterior predictive distribution integrates the likelihood for a new observation over the posterior, whereas the prior predictive integrates over the prior before any data are seen.",
            "application": "Forecasts and model checks should use the posterior predictive distribution when the decision concerns future observations rather than the mean parameter.",
            "pitfall": "Quoting uncertainty for the conditional mean when the decision concerns an individual future observation, which has much wider predictive spread.",
            "objectives": [
                "Derive the posterior predictive distribution of new binomial counts as a beta-binomial and compute it as beta_binomial_pmf does in Step 4 of the build.",
                "Split a predictive variance into the noise given the parameter and the uncertainty about the parameter, using the law of total variance.",
                "Choose between an interval for a mean and an interval for a new observation according to the decision at hand.",
            ],
            "sections": [
                {
                    "title": "Integrating over what you do not know",
                    "body": (
                        "A prediction for new data ỹ must account for two kinds of uncertainty: the randomness of ỹ even if θ were known, and the remaining uncertainty about θ. The posterior predictive distribution averages the first over the second:"
                        "\n\n"
                        "    p(ỹ | y) = ∫ p(ỹ | θ) p(θ | y) dθ"
                        "\n\n"
                        "This assumes that new and old data are conditionally independent given θ, so that p(ỹ | θ, y) = p(ỹ | θ); for time series or clustered data that assumption needs care. The prior predictive distribution is the same integral with the prior p(θ) in place of the posterior, and it describes the data a model expects before seeing any."
                        "\n\n"
                        "The integral rarely needs to be computed analytically. Simulation by composition is exact in the limit and works for any model:"
                        "\n\n"
                        "1. draw θ⁽ˢ⁾ from the posterior, for example from a sampler's output;"
                        "\n"
                        "2. draw ỹ⁽ˢ⁾ from p(ỹ | θ⁽ˢ⁾);"
                        "\n"
                        "3. repeat for s = 1, …, S and treat the ỹ⁽ˢ⁾ as draws from the predictive distribution."
                        "\n\n"
                        "Each predictive draw uses its own θ, and that is the whole point. Drawing every ỹ from a single estimate θ̂, the plug-in predictive, treats the parameter as known and understates the spread of future data."
                    ),
                },
                {
                    "title": "Closed forms: beta-binomial, normal and negative binomial",
                    "body": (
                        "Conjugate models have predictive distributions in closed form."
                        "\n\n"
                        "For m new trials and θ ~ Beta(a, b), the number of successes j is beta-binomial:"
                        "\n\n"
                        "    P(j) = C(m, j) B(j + a, m − j + b) / B(a, b),   j = 0, …, m"
                        "\n\n"
                        "where B is the beta function. Its mean is m a/(a + b), the same as the plug-in binomial, but its variance is larger by the factor (a + b + m)/(a + b + 1). With a flat prior, a = b = 1, the prior predictive is uniform: every count from 0 to m has probability 1/(m + 1)."
                        "\n\n"
                        "For a normal mean with posterior N(μ_n, s_n²) and known noise sd σ, a new observation is ỹ = μ + ε with independent terms, so"
                        "\n\n"
                        "    ỹ | y ~ N(μ_n, s_n² + σ²)"
                        "\n\n"
                        "As data accumulate, s_n shrinks like σ/√n but the predictive sd never falls below σ: more data make the mean certain, not the next observation."
                        "\n\n"
                        "For Poisson counts with a Gamma(α, β) posterior on the rate (shape α, rate β), the predictive count is negative binomial, a Poisson whose rate is itself uncertain. Step 4 of the build computes the beta-binomial in log space with special.betaln and checks it against stats.betabinom."
                    ),
                },
                {
                    "title": "Two sources of uncertainty",
                    "body": (
                        "The law of total variance makes the two sources explicit:"
                        "\n\n"
                        "    Var(ỹ | y) = E[Var(ỹ | θ) | y] + Var(E[ỹ | θ] | y)"
                        "\n\n"
                        "The first term is the noise that remains even if θ were known; the second is the uncertainty about θ, carried into the prediction. In the code example, for 20 new patients and a Beta(8, 14) posterior, the first term is 4.431 and the second 4.000, so the uncertainty about θ contributes nearly half of the predictive variance of 8.45."
                        "\n\n"
                        "The balance shifts with sample size. The second term shrinks roughly in proportion to 1/n as the posterior concentrates; the first does not shrink at all. With little data, parameter uncertainty can dominate; with a great deal, predictions are limited only by the noise, and the plug-in and the full predictive agree."
                        "\n\n"
                        "This decomposition also tells you where effort pays. If most of the predictive variance is parameter uncertainty, collecting more data improves predictions. If most of it is noise, more data will sharpen the estimate of θ without making individual predictions any better, and the decision has to live with that irreducible spread."
                    ),
                },
                {
                    "title": "Prior predictive checks",
                    "body": (
                        "The prior predictive distribution is a check on the prior and the model together, made before the data are used. Simulate θ from the prior, then data from the model, and look at the simulated data: are they the kind of data the problem could produce?"
                        "\n\n"
                        "- A flat Beta(1, 1) prior for 20 patients makes every count from 0 to 20 equally likely, including 20 improvements out of 20. If that is implausible, the prior is too vague."
                        "\n"
                        "- The elicited Beta(5, 15) prior gives probability 0.060 to 10 or more improvements. A clinician can say whether that matches their experience."
                        "\n"
                        "- In regression models, independent vague priors on several coefficients can imply predictions that are absurd, such as negative counts in a linear model or probabilities piled up at 0 and 1 in a logistic one."
                        "\n\n"
                        "Prior predictive checks are cheap and are best done before fitting, as part of the model specification. They do not use the data, so they cannot be accused of tuning the prior to the result. They complement the posterior predictive checks of the model-checking lesson, which ask the different question of whether the fitted model reproduces the data actually observed."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the next 20 patients and the next reading",
                "body": (
                    "After 7 improvements in 20 patients with a flat prior, θ has a Beta(8, 14) posterior. How many of the next 20 patients will improve?"
                    "\n\n"
                    "The posterior predictive distribution is beta-binomial(20, 8, 14). Its mean is 20 × 8/22 = 7.273, its sd is 2.907, and the probability that 10 or more improve is 0.222. The plug-in binomial with θ̂ = 8/22 has the same mean, but its sd is 2.151 and it puts only 0.150 on 10 or more. A clinic planning follow-up capacity from the plug-in would underestimate the chance of a busy month by about a third."
                    "\n\n"
                    "The normal model of Step 2 shows the same effect. After eight readings with known sd σ = 4, the posterior for the mean is N(55.86, 1.40²), so the 95% interval for μ runs from 53.12 to 58.60, a width of 5.49. A single new reading has predictive sd √(1.40² + 4²) = 4.24, and its 95% interval runs from 47.55 to 64.17, a width of 16.61. Quoting the interval for the mean when the decision concerns one future reading understates the uncertainty by a factor of about 3."
                ),
            },
            "code": {
                "title": "The predictive distribution by simulation and the law of total variance",
                "source": _CODE_PREDICTIVE,
                "explanation": "Drawing θ from Beta(8, 14) and then 20 new patients for each draw gives mean 7.283, sd 2.902 and P(≥ 10) = 0.223, matching the exact beta-binomial values 7.273, 2.907 and 0.222. The predictive variance splits into E[Var(y | θ)] = 4.431 and Var(E[y | θ]) = 4.000, which sum to 8.431 against the exact 8.451. The plug-in binomial has variance 4.628: it keeps a version of the noise term and drops the uncertainty about θ entirely.",
            },
            "practice": [
                "Derive the posterior predictive distribution of next month's tickets for one customer under the Gamma(175, rate 60.5) posterior, and check it against stats.nbinom with n = 175 and p = 60.5/61.5.",
                "In Step 4 of the build notebook, use beta_binomial_pmf to find the smallest number of follow-up slots that covers the next 20 patients with probability 0.9, and compare it with the plug-in binomial's answer.",
                "Simulate the prior predictive distribution of the Beta(0.1, 0.1) prior for 20 patients and describe in one sentence what it says about that prior.",
                "Explain to a planner, in two sentences, why the interval for one future reading is about three times as wide as the interval for the mean in the Normal-Normal example.",
            ],
            "build_step": 4,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Model checking",
            "definition": "Bayesian model checking compares observed summaries with their posterior predictive distribution, and a well-calibrated model leaves the observed summary in a typical region of that distribution.",
            "application": "Checking zeros, extreme counts and dispersion catches misspecification that posterior estimates alone cannot reveal.",
            "pitfall": "Concluding a model fits because the sampler converged, when convergence says nothing about whether the model describes the data.",
            "objectives": [
                "Run a posterior predictive check: draw parameters, simulate replicated datasets with poisson_replicates and compute p_B with ppc_pvalue, as in Step 7 of the build.",
                "Choose test statistics that the model does not fit by construction, such as the share of zeros, the dispersion and the extremes.",
                "Explain why posterior predictive p-values are not uniform under a correct model and how that changes their interpretation.",
            ],
            "sections": [
                {
                    "title": "The procedure",
                    "body": (
                        "A posterior predictive check asks whether data simulated from the fitted model look like the data that were observed. With posterior draws θ⁽¹⁾, …, θ⁽ˢ⁾:"
                        "\n\n"
                        "1. for each s, simulate a replicated dataset y_rep⁽ˢ⁾ of the same size and structure as y from p(y | θ⁽ˢ⁾);"
                        "\n"
                        "2. compute a test statistic T on the observed data and on each replicate;"
                        "\n"
                        "3. compare T(y) with the distribution of T(y_rep), graphically and through the posterior predictive p-value"
                        "\n\n"
                        "    p_B = P(T(y_rep) ≥ T(y) | y) ≈ (1/S) Σ_s 1[T(y_rep⁽ˢ⁾) ≥ T(y)]"
                        "\n\n"
                        "Values of p_B near 0 or 1 mean that the observed data are extreme in the respect T measures, compared with what the model generates. Values in the middle mean only that this particular check found nothing."
                        "\n\n"
                        "Each replicate uses its own posterior draw, so the check includes the uncertainty about θ; checking against a single plug-in estimate would make the replicated distribution too narrow and flag misfit too readily. The replicates must also respect the design: the same number of observations, the same group sizes and the same covariate values as the observed data."
                    ),
                },
                {
                    "title": "Choosing what to check",
                    "body": (
                        "A check is only as good as its statistic, and the worst statistics are those the model fits directly. A Poisson model with a conjugate prior reproduces the mean of the counts almost exactly, so a check of the mean cannot fail: in Step 7 of the build it passes with p_B = 0.513 on data the model describes badly."
                        "\n\n"
                        "Good statistics target the ways the model could plausibly be wrong and the features the decision depends on:"
                        "\n\n"
                        "- count data: the share of zeros, the variance-to-mean ratio, the maximum;"
                        "\n"
                        "- continuous data: tail quantiles, the largest standardised deviation, skewness;"
                        "\n"
                        "- time series: autocorrelation of residuals, the longest run above the mean;"
                        "\n"
                        "- grouped data: the spread of group means, the most extreme group;"
                        "\n"
                        "- regression: summaries within ranges of a covariate, such as the number of responders among the lowest and highest doses in the build's dose-response analysis."
                        "\n\n"
                        "Statistics may also depend on parameters, T(y, θ), for example a sum of squared standardised residuals; the comparison is then made draw by draw. Choose the statistics before looking at the results, and report every check you ran, not only the ones that passed."
                    ),
                },
                {
                    "title": "How to read p_B",
                    "body": (
                        "A classical p-value is uniform on (0, 1) when its null hypothesis is true. A posterior predictive p-value is not. The data are used twice, first to fit the posterior and then to check it, so the replicates are drawn towards the observed data and p_B is pulled towards 0.5."
                        "\n\n"
                        "Step 7 of the build measures the effect on 200 datasets generated from a Poisson model that is exactly right. For the mean, p_B has sd 0.016, against 0.289 for a uniform p-value, stays between 0.468 and 0.555, and never falls below 0.05. For the share of zeros, which the model does not fit directly, p_B is closer to uniform, with sd 0.278, but it falls below 0.05 in only 1.5% of the datasets rather than 5%."
                        "\n\n"
                        "Two consequences follow. First, p_B is conservative: a small value is strong evidence of misfit, but a moderate value is weak evidence of fit. Second, p_B should not be used as a test with a nominal error rate. Read it as a measure of surprise, look at the plot of T(y_rep) with T(y) marked, and ask whether the size of the discrepancy matters for the decision. A model can fail a check by a margin too small to matter, and pass every check while being wrong in a respect no check examined."
                    ),
                },
                {
                    "title": "Convergence is not fit",
                    "body": (
                        "Two different things can go wrong in a Bayesian analysis, and they need different checks."
                        "\n\n"
                        "- The computation can fail: the sampler has not converged, or has too few effective draws to estimate what is reported. Split R-hat, the effective sample size and trace plots diagnose this (Step 6 of the build)."
                        "\n"
                        "- The model can fail: the likelihood or the prior does not describe the process that generated the data. Posterior predictive checks, prior predictive checks and predictions on held-out data diagnose this."
                        "\n\n"
                        "Passing the first kind of check says nothing about the second. A sampler can converge perfectly to the posterior of a model that is wrong, and the Poisson ticket model converges to a tidy Gamma(175, 60.5) posterior while missing the zeros and the spread of the data entirely."
                        "\n\n"
                        "When a check fails, the response is to improve the model, not to drop the check. For overdispersed counts, the usual extensions are a negative binomial likelihood, which adds a dispersion parameter, a zero-inflated model if excess zeros have a separate cause, or a hierarchical model with a rate per customer. Each extension is then checked in the same way, with the same statistics, so that the improvement can be seen."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a Poisson model for overdispersed tickets",
                "body": (
                    "Sixty customers filed 173 support tickets in a month. With a Gamma(2, rate 0.5) prior, the Poisson rate has posterior Gamma(175, rate 60.5), mean 2.893. Step 7 of the build draws 4,000 values of λ from it, simulates one dataset of 60 counts for each, and compares four statistics with the observed data."
                    "\n\n"
                    "- Mean: observed 2.883, replicated 95% range 2.300 to 3.533, p_B = 0.513. Passed, trivially, since the posterior is fitted to the mean."
                    "\n"
                    "- Share of zeros: observed 0.283, replicated range 0.000 to 0.133, p_B = 0.000."
                    "\n"
                    "- Variance-to-mean ratio: observed 6.879, replicated range 0.675 to 1.411, p_B = 0.000."
                    "\n"
                    "- Maximum: observed 31, replicated range 6 to 10, p_B = 0.000."
                    "\n\n"
                    "Not one of the 4,000 replicated datasets has as many zeros, as much spread or as large a maximum as the real data. The counts were in fact simulated from a negative binomial distribution: many customers file nothing and a few file a great deal. A Poisson model with any single rate predicts neither. A capacity plan based on its predictive distribution would be wrong exactly where it matters, in the busy tail."
                ),
            },
            "code": {
                "title": "A posterior predictive check of a normal model on heavy-tailed data",
                "source": _CODE_CHECKING,
                "explanation": "Fifty observations come from a t distribution with 3 degrees of freedom, and a normal model is fitted with the standard noninformative prior. The check of the mean passes trivially: observed 9.267, replicated 95% range 7.902 to 10.611, p_B 0.504. The largest standardised deviation, 3.176, sits near the top of its replicated range, 1.965 to 3.241, with p_B 0.036. With 50 observations the heavy tails are visible but not glaring; one check at 0.036 is a reason to look closer, not a verdict.",
            },
            "practice": [
                "In Step 7 of the build notebook, add the 90th percentile of the counts as a fifth test statistic and report its replicated range and p_B.",
                "Fit the normal model of the code example to 50 observations drawn from a normal distribution instead, over 50 seeds, and record how often p_B for the largest standardised deviation falls below 0.05.",
                "Design two test statistics that a model with independent errors would fail if the daily sales it describes had autocorrelated errors, and say how you would simulate the replicates.",
            ],
            "build_step": 7,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "Prior sensitivity",
            "definition": "Prior sensitivity analysis refits the model under a range of substantively plausible priors and reports how the posterior and the decision change.",
            "application": "It is essential when data are sparse, when the prior is informative, or when a conclusion is close to a decision threshold.",
            "pitfall": "Testing only implausibly broad priors and declaring robustness because the posterior barely moves for reasons unrelated to the defensible prior range.",
            "objectives": [
                "Assemble a set of defensible priors (reference, sceptical and enthusiastic) for a decision and compute the posterior under each with sensitivity_table in Step 8 of the build.",
                "Find the tipping-point strength at which a sceptical prior changes a decision based on P(θ > threshold).",
                "Explain why several vague priors agree for reasons that have nothing to do with robustness.",
            ],
            "sections": [
                {
                    "title": "What a sensitivity analysis is for",
                    "body": (
                        "Every Bayesian analysis rests on choices that a reasonable colleague could make differently, and the prior is the most visible of them. A prior sensitivity analysis answers the question a decision-maker should ask: would the conclusion survive if the prior were one that a sceptical reviewer, or an enthusiastic advocate, could defend?"
                        "\n\n"
                        "The set of priors should span the defensible range, not the conceivable one:"
                        "\n\n"
                        "- reference priors, such as the flat Beta(1, 1) or the Jeffreys Beta(0.5, 0.5), as a baseline that adds little information;"
                        "\n"
                        "- a sceptical prior centred on no improvement, or on the standard treatment's rate, with a weight a doubter would accept;"
                        "\n"
                        "- an enthusiastic prior centred on the hoped-for effect;"
                        "\n"
                        "- where available, a prior built from earlier studies, often discounted because conditions differ."
                        "\n\n"
                        "The same logic extends beyond the prior. The likelihood is also a choice, and a full analysis varies it too, for example a Student t likelihood in place of a normal one to see whether a few outliers drive the result. Sensitivity to the prior is the minimum, because it is the choice critics raise first."
                    ),
                },
                {
                    "title": "Measuring the change, and the tipping point",
                    "body": (
                        "For each prior, record what the decision uses: the posterior mean or median, an interval, the decision probability, such as P(θ > 0.25 | y), and the resulting decision. A table with one row per prior is the standard display."
                        "\n\n"
                        "A more informative summary is the tipping point: how strong a sceptical prior must be before the decision changes. Parametrise the sceptical prior by its strength s,"
                        "\n\n"
                        "    θ ~ Beta(0.25 s, 0.75 s)"
                        "\n\n"
                        "centred on 0.25 and worth s patients, and increase s until the decision flips. In the code example, with 7 improvements in 20 patients and the rule 'adopt if P(θ > 0.25 | y) > 0.8', the decision holds at s = 2 (P = 0.814) and flips by s = 5 (P = 0.799). Solving for the exact crossing gives s = 4.78: the decision holds only for a reader whose prior scepticism is worth fewer than about 4.8 patients."
                        "\n\n"
                        "A tipping point turns a debate about priors into a question a decision-maker can answer: is it reasonable to doubt the new protocol as strongly as 4.8 patients' worth of evidence for the old rate would? If yes, the data are not yet enough. Bisection on s finds the tipping point to any precision, which a practice task asks you to do."
                    ),
                },
                {
                    "title": "Why vague priors agree, and when data dominate",
                    "body": (
                        "For the Beta-Binomial model the posterior mean is (a + k)/(a + b + n), and the prior's influence is measured by its weight a + b relative to n. The flat, Jeffreys and Beta(0.1, 0.1) priors have weights 2, 1 and 0.2. Next to 20 patients all three are negligible, so all three give nearly the same posterior: P(θ > 0.25) from 0.830 to 0.870 in Step 8 of the build."
                        "\n\n"
                        "That agreement is not robustness. Three priors that all say almost nothing will agree with each other whatever the data are, and their agreement says nothing about what happens under a prior that says something. Testing only vague priors and declaring the result robust is the pitfall of this lesson. The informative priors in Step 8 move the decision probability from 0.747 to 0.914, and the sceptical one flips the decision."
                        "\n\n"
                        "Robustness does arrive with enough data. With 70 improvements in 200 patients, the same rate as before, P(θ > 0.25) stays between 0.996 and 0.999 for every sceptical prior in the code example, up to a weight of 80 patients. The likelihood now carries ten times as much information, and a defensible prior can no longer move the conclusion. A sensitivity analysis therefore also tells you how much more data would settle a disagreement."
                    ),
                },
                {
                    "title": "Reporting a sensitivity analysis",
                    "body": (
                        "A sensitivity report should let a reader find their own prior in it. Include:"
                        "\n\n"
                        "1. the primary prior and why it was chosen, on the parameter scale;"
                        "\n"
                        "2. the alternative priors and the reason each is defensible, named for the position it represents (sceptical, enthusiastic, historical);"
                        "\n"
                        "3. a table of the decision-relevant quantities under each prior;"
                        "\n"
                        "4. the tipping point, if the decision changes within the defensible range;"
                        "\n"
                        "5. a plain statement of the result, such as 'the decision to adopt holds unless one's prior scepticism is worth about 4.8 patients or more'."
                        "\n\n"
                        "Avoid two common distortions. Presenting only the priors under which the conclusion holds misleads by omission. Presenting only implausibly broad alternatives creates an illusion of robustness, as the previous section showed. Decide the set of priors before seeing the result, ideally in a pre-registered analysis plan, so that the sensitivity analysis cannot be tuned."
                        "\n\n"
                        "If the decision does depend on the prior, say so. That is not a failure of the analysis. It is the correct finding that the data are not yet strong enough to overrule reasonable disagreement, and it often justifies collecting more data."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: five priors for the pilot",
                "body": (
                    "The pilot observed 7 improvements in 20 patients. The standard protocol helps 25% of patients, and the decision rule is to adopt the new protocol if P(θ > 0.25 | y) > 0.8. Step 8 of the build gives, for each prior, the posterior mean and the decision probability:"
                    "\n\n"
                    "- flat Beta(1, 1): 0.364 and 0.870, adopt;"
                    "\n"
                    "- Jeffreys Beta(0.5, 0.5): 0.357 and 0.849, adopt;"
                    "\n"
                    "- vague Beta(0.1, 0.1): 0.351 and 0.830, adopt;"
                    "\n"
                    "- sceptical Beta(5, 15), centred on 25% and worth 20 patients: 0.300 and 0.747, do not adopt;"
                    "\n"
                    "- optimistic Beta(4, 6), centred on 40% and worth 10 patients: 0.367 and 0.914, adopt."
                    "\n\n"
                    "Three of the rows agree because they are three versions of 'no information'. The row that matters most is the sceptical one, because it is the prior a regulator would most readily defend, and it reverses the decision. An honest summary is: the pilot favours the new protocol under weak priors, but 20 patients are not enough to persuade a reviewer whose prior is worth 20 patients at the old rate. A larger trial would settle the question; with 70 of 200 the decision probability exceeds 0.99 under every prior considered."
                ),
            },
            "code": {
                "title": "Finding the tipping point of a sceptical prior",
                "source": _CODE_SENSITIVITY,
                "explanation": "With 7 of 20 the flat prior gives P(θ > 0.25) = 0.870. A sceptical Beta(0.25 s, 0.75 s) prior flips the decision between strengths 2 and 5: P = 0.814 at s = 2 and 0.799 at s = 5, falling to 0.664 at s = 80. With 70 of 200, the same sceptical priors leave P between 0.996 and 0.999, and the decision never changes: the data now outweigh every prior in the table.",
            },
            "practice": [
                "In Step 8 of the build notebook, add a prior built from a hypothetical earlier study of 9 improvements in 40 patients, discounted to half its weight, and report whether the decision changes.",
                "Find the tipping-point strength s of the sceptical Beta(0.25 s, 0.75 s) prior by bisection, to two decimals, for 7 of 20 and for 10 of 20.",
                "Write the two-sentence sensitivity statement for the pilot that both a regulator and the investigator would accept as accurate.",
            ],
            "build_step": 8,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Hierarchical models",
            "definition": "A hierarchical model gives group-level parameters a common population distribution, so estimates are partially pooled toward the population mean by an amount that depends on within-group information.",
            "application": "It improves estimates for hospitals, schools or stores with small samples and supports borrowing strength across groups.",
            "pitfall": "Treating partial pooling as automatic and failing to check that groups are exchangeable enough for a shared distribution to be meaningful.",
            "objectives": [
                "Write the hierarchical normal model and derive the conditional posterior of each group effect, as partial_pool does in Step 9 of the build.",
                "Compute the marginal posterior of the between-group sd τ on a grid with tau_log_posterior and average the group estimates over it.",
                "Compare no pooling, complete pooling and partial pooling by their error against simulated truth, and state the exchangeability assumption behind the gain.",
            ],
            "sections": [
                {
                    "title": "Three ways to pool, and exchangeability",
                    "body": (
                        "Data often come in groups: hospitals, schools, stores, sensors. Estimating a quantity per group can be done in three ways."
                        "\n\n"
                        "- No pooling estimates each group from its own data. It is unbiased, but a group with 3 observations gets an estimate as noisy as 3 observations make it."
                        "\n"
                        "- Complete pooling ignores the groups and estimates one common value. It is precise, but it is wrong for every group that really differs."
                        "\n"
                        "- Partial pooling treats the group parameters as draws from a common population distribution whose spread is estimated from the data. Each estimate becomes a compromise between the group's own data and the population mean."
                        "\n\n"
                        "The assumption that justifies the population distribution is exchangeability: before seeing the data, there is no reason to expect any particular group to be higher or lower than another, so the group labels carry no information. If there is such a reason, for instance some stores are known to be much larger, exchangeability fails, and the remedy is to include that information as a group-level predictor, after which the remaining variation may be exchangeable."
                        "\n\n"
                        "Exchangeability is not the same as similarity. Groups can differ a great deal and still be exchangeable; the model then estimates a large between-group sd and pools very little. What it rules out is known structure that the model ignores."
                    ),
                },
                {
                    "title": "The shrinkage formula",
                    "body": (
                        "The hierarchical normal model has two levels. For group j, with estimate y_j and known standard error σ_j,"
                        "\n\n"
                        "    y_j | θ_j ~ N(θ_j, σ_j²),   θ_j | μ, τ ~ N(μ, τ²)"
                        "\n\n"
                        "where μ is the population mean and τ the between-group standard deviation. Given μ and τ, each θ_j has a Normal-Normal posterior with the population distribution as its prior:"
                        "\n\n"
                        "    E[θ_j | μ, τ, y] = (1 − B_j) y_j + B_j μ,   B_j = (1/τ²) / (1/σ_j² + 1/τ²)"
                        "\n\n"
                        "The shrinkage factor B_j is the weight on the population mean. It depends on two things at once:"
                        "\n\n"
                        "- within-group information: a large σ_j, from a small group, makes B_j large;"
                        "\n"
                        "- between-group variation: a small τ, meaning the groups are similar, also makes B_j large."
                        "\n\n"
                        "The code example tabulates B_j for per-customer sd 10. For a 3-customer group (σ_j = 5.77) it is 0.971, 0.787 and 0.25 at τ = 1, 3 and 10; for a 300-customer group (σ_j = 0.58) it is 0.25, 0.036 and 0.003. Shrinkage is strongest exactly where the group's own estimate is least reliable, and it vanishes as τ grows, when the model reduces to no pooling. As τ → 0 it reduces to complete pooling."
                    ),
                },
                {
                    "title": "Learning τ from the data",
                    "body": (
                        "The amount of pooling is not set by the analyst; τ is estimated. Integrating out the θ_j and μ (with flat priors on μ and τ) gives the marginal posterior of τ. With v_j = σ_j² + τ², precision V⁻¹ = Σ_j 1/v_j and μ̂ = V Σ_j y_j/v_j:"
                        "\n\n"
                        "    log p(τ | y) = −½ log V⁻¹ − ½ Σ_j log v_j − ½ Σ_j (y_j − μ̂)²/v_j + const"
                        "\n\n"
                        "Step 9 of the build evaluates this on a grid of τ values, checks it against brute-force integration over μ, and averages the group estimates over the posterior of τ."
                        "\n\n"
                        "Three practical points follow."
                        "\n\n"
                        "- With few groups, τ is poorly determined. Twelve groups say little about a population sd: in the dataset of Step 9 the posterior mean of τ is 0.99 against a true value of 3."
                        "\n"
                        "- The prior on τ therefore matters. A uniform prior on τ, or a half-normal with a sensible scale, is a common choice; an inverse-gamma prior with tiny parameters on τ² can be surprisingly informative when the data are compatible with τ near 0."
                        "\n"
                        "- The groups' standard errors σ_j are treated as known. With small groups they are themselves estimates, and a fuller model estimates the within-group variance too."
                    ),
                },
                {
                    "title": "Hierarchical models with samplers",
                    "body": (
                        "Most hierarchical models are not conjugate: binomial or Poisson outcomes per group, several levels, group-level predictors. They are fitted by Markov chain Monte Carlo over all parameters jointly, (μ, τ, θ_1, …, θ_J), and their posterior has a characteristic difficult shape."
                        "\n\n"
                        "When τ is small, every θ_j is pinned close to μ; when τ is large, the θ_j can spread widely. In the joint posterior of log τ and the θ_j this produces a funnel: wide at the top, extremely narrow at the bottom. A sampler with one step size cannot explore both ends, so it misses the narrow region and reports estimates of τ that are biased, often with warnings or poor diagnostics that are easy to overlook."
                        "\n\n"
                        "The standard remedy is the non-centred parametrisation:"
                        "\n\n"
                        "    θ_j = μ + τ η_j,   η_j ~ N(0, 1)"
                        "\n\n"
                        "The sampler now explores (μ, τ, η_j), whose prior is a product of independent pieces, and the funnel disappears from the prior geometry. When groups have a great deal of data, the centred form can work better, so neither is always right."
                        "\n\n"
                        "This is the same idea as centring the dose in the build's dose-response analysis: a change of coordinates that leaves the model unchanged and makes the posterior easier to sample. Diagnostics, not hope, decide whether it worked."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: twelve shops",
                "body": (
                    "Twelve hypothetical shops report the mean change in basket value, in euros, over 3 to 300 customers, with standard errors 10/√n_j. The true shop effects were drawn from N(50, 3²), so the right amount of pooling is known."
                    "\n\n"
                    "In one dataset (Step 9 of the build), the four smallest shops, with 3, 5, 8 and 12 customers, report 46.78, 51.74, 49.29 and 47.82. The posterior mean of τ is 0.99, smaller than the true 3, so the model pools strongly. It pulls those four estimates to between 50.53 and 50.95, close to the complete-pooling mean of 51.15. The largest shop moves only from 52.22 to 51.75. Shrinkage helps the first and third shops, whose true effects are 51.04 and 50.99. It hurts the fourth, whose true effect, 46.09, really is low."
                    "\n\n"
                    "One dataset proves little, so the build repeats the experiment on 200 fresh datasets. Averaged over them, the root-mean-square error is 2.665 for no pooling, 3.046 for complete pooling and 1.789 for partial pooling. Partial pooling wins in 90.5% of datasets against no pooling and in 99.5% against complete pooling."
                    "\n\n"
                    "The gain is real but conditional. The data were generated from exactly the model being fitted. A shop that genuinely differs from the rest would be pulled towards them, which is why a hierarchical model needs exchangeable groups and a check of the fit."
                ),
            },
            "code": {
                "title": "Shrinkage weights and partial pooling of five groups",
                "source": _CODE_HIERARCHICAL,
                "explanation": "The weight on the population mean falls as a group's data grow and as groups become more different: 0.971, 0.787 and 0.25 for 3 customers at τ = 1, 3 and 10, but 0.25, 0.036 and 0.003 for 300 customers. With τ = 3 the five groups are pulled towards μ = 49.32. The 3-customer group moves from 38.0 to 46.91 and the 5-customer group from 55.0 to 51.08. The 300-customer group barely moves, from 50.0 to 49.98.",
            },
            "practice": [
                "In Step 9 of the build notebook, add a thirteenth shop with 4 customers whose true effect is 65, a genuinely different shop, and measure how far partial pooling pulls its estimate from the truth.",
                "Plot the posterior of τ from tau_log_posterior for the seed-1 shops and report its median and 90% equal-tailed interval from the grid.",
                "Write the shop model in non-centred form and explain which feature of the joint posterior of τ and the shop effects it is designed to remove.",
            ],
            "build_step": 9,
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "Bayes factors and their limits",
            "definition": "A Bayes factor is the ratio of marginal likelihoods for two models, and each marginal likelihood averages the likelihood over that model's prior, so the result depends on priors over parameters.",
            "application": "It is a defensible comparison when models are simple and their priors are chosen deliberately.",
            "pitfall": "Using an arbitrarily vague prior on a complex model, which spreads its marginal likelihood and biases the Bayes factor toward the simpler model.",
            "objectives": [
                "Compute marginal likelihoods in closed form with log_marginal_beta_binomial from Step 8 of the build, and turn two of them into a Bayes factor and a posterior model probability.",
                "Demonstrate Lindley's effect: for fixed data, widening the prior under the larger model moves the Bayes factor towards the smaller model.",
                "Distinguish the question a Bayes factor answers from the question a posterior probability within one model answers.",
            ],
            "sections": [
                {
                    "title": "Marginal likelihoods and the Bayes factor",
                    "body": (
                        "For a model M with parameters θ, the marginal likelihood is the probability the model assigned to the observed data before seeing them, averaged over its prior:"
                        "\n\n"
                        "    p(y | M) = ∫ p(y | θ, M) p(θ | M) dθ"
                        "\n\n"
                        "It is the prior predictive density evaluated at the data actually observed. The Bayes factor compares two models by the ratio of their marginal likelihoods, and Bayes' rule at the level of models turns it into posterior odds:"
                        "\n\n"
                        "    BF₁₀ = p(y | M₁) / p(y | M₀)"
                        "\n"
                        "    P(M₁ | y) / P(M₀ | y) = BF₁₀ × P(M₁) / P(M₀)"
                        "\n\n"
                        "With prior odds of 1, P(M₁ | y) = BF₁₀/(1 + BF₁₀). For the binomial model with a Beta(a, b) prior the marginal likelihood is the beta-binomial probability of the observed count:"
                        "\n\n"
                        "    log p(k | M₁) = log C(n, k) + log B(a + k, b + n − k) − log B(a, b)"
                        "\n\n"
                        "With a point null model M₀: θ = θ₀, there is nothing to average, and p(k | M₀) is the binomial probability at θ₀. The constant log C(n, k) cancels in the ratio, but it must be included in each marginal likelihood when they are reported separately."
                    ),
                },
                {
                    "title": "Why Bayes factors depend on the prior",
                    "body": (
                        "A marginal likelihood averages the likelihood over the prior, so a prior that spreads its mass over values the data rule out is penalised. This automatic penalty for flexibility is sometimes called an Occam factor, and it is the source of the strongest criticism of Bayes factors: they depend on the prior in a way that posteriors do not."
                        "\n\n"
                        "Take a normal mean estimated as ȳ with standard error se, and compare M₀: μ = 0 with M₁: μ ~ N(0, s²). Both marginal likelihoods are normal densities of ȳ, with variances se² and s² + se². For s much larger than se,"
                        "\n\n"
                        "    BF₀₁ ≈ (s/se) × exp(−z²/2),   z = ȳ/se"
                        "\n\n"
                        "which grows in proportion to s. For fixed data, any z, however large, a wide enough prior under M₁ makes the Bayes factor favour M₀. This is known as Lindley's paradox, or the Jeffreys–Lindley paradox."
                        "\n\n"
                        "With ȳ = 0.5 and se = 0.2, so z = 2.5 and a two-sided p-value of 0.012, BF₀₁ is 0.182 at s = 0.5, which favours M₁ about 5.5 to 1, but 2.200 at s = 10 and 219.685 at s = 1000, which favour M₀. The posterior for μ under M₁ barely changes across these priors; the Bayes factor changes by a factor of 100 per two decades of s. A Bayes factor is only as meaningful as the prior under each model."
                    ),
                },
                {
                    "title": "Computing marginal likelihoods",
                    "body": (
                        "Closed forms exist for conjugate models, as in log_marginal_beta_binomial. In one or two dimensions, a grid works: the marginal likelihood is the sum of likelihood × prior × cell volume, computed in log space with the maximum subtracted, which is the normalising constant that grid_posterior in Step 1 of the build discards."
                        "\n\n"
                        "In higher dimensions the integral is hard, and the obvious estimators fail:"
                        "\n\n"
                        "- averaging the likelihood over prior draws has enormous variance when the posterior is much narrower than the prior, because almost no prior draws land where the likelihood is large;"
                        "\n"
                        "- the harmonic mean of the likelihood over posterior draws is notoriously unstable, and its variance can be infinite."
                        "\n\n"
                        "Specialised methods, such as bridge sampling and thermodynamic integration, exist for this problem, and they need care and their own diagnostics."
                        "\n\n"
                        "Improper priors are a further obstacle. A flat prior on an unbounded parameter has no normalising constant, so the marginal likelihood is defined only up to an arbitrary multiplier and the Bayes factor is meaningless. Posteriors can survive improper priors; Bayes factors cannot. Any model compared by a Bayes factor needs a proper prior on every parameter that is not shared with the other model."
                    ),
                },
                {
                    "title": "When to use them, and what else to use",
                    "body": (
                        "Bayes factors are defensible when the models are simple, their priors are chosen deliberately on substantive grounds, and the question really is which model generated the data. A typical case is a point hypothesis with a scientific basis, such as no effect of a placebo, compared with a specific alternative whose prior reflects plausible effect sizes. Even then, report how the Bayes factor changes over a defensible range of priors, because it will."
                        "\n\n"
                        "A Bayes factor and a posterior probability within one model answer different questions. In Step 8 of the build, with 7 improvements in 20 and a flat prior, P(θ > 0.25 | y, M₁) = 0.870, yet BF₁₀ against θ = 0.25 is 0.424, mildly favouring the point model. The first compares values of θ inside M₁. The second asks whether M₁, averaging over all its prior values of θ, predicted 7 of 20 better than the single value 0.25 did. Both are correct; they are not interchangeable."
                        "\n\n"
                        "For many practical questions other tools fit better: estimate the effect and report its posterior, including P(effect > a meaningful size); compare models by their predictions on held-out data, for example with cross-validation; and check each model's fit with posterior predictive checks."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a Bayes factor by hand",
                "body": (
                    "A study estimates a mean difference ȳ = 0.5 with standard error 0.2. Compare M₀: μ = 0 with M₁: μ ~ N(0, 1²), a prior saying effects up to about ±2 are plausible."
                    "\n\n"
                    "Under M₀, ȳ ~ N(0, 0.2²), so p(ȳ | M₀) = exp(−0.5²/(2 × 0.04)) / √(2π × 0.04) = 0.04394/0.5013 = 0.0876. Under M₁, averaging over μ adds the variances, so ȳ ~ N(0, 1 + 0.04) and p(ȳ | M₁) = exp(−0.25/2.08) / √(2π × 1.04) = 0.8868/2.5562 = 0.3469."
                    "\n\n"
                    "The Bayes factor is BF₁₀ = 0.3469/0.0876 = 3.96, or BF₀₁ = 0.253. With even prior odds, P(M₀ | y) = 0.253/1.253 = 0.202. The data moderately favour a non-zero effect."
                    "\n\n"
                    "Now change only the prior sd under M₁. At s = 100 the approximation BF₀₁ ≈ (s/se) × exp(−z²/2) = 500 × 0.04394 = 21.97 agrees with the exact 21.97, and the same data favour M₀ by 22 to 1. At s = 1000 they favour M₀ by about 220 to 1. Nothing about the data changed. Before quoting a Bayes factor, decide which prior under M₁ you could defend, and report what a different defensible choice would give."
                ),
            },
            "code": {
                "title": "Bayes factors under different priors",
                "source": _CODE_BAYES_FACTORS,
                "explanation": "Against the point model θ = 0.25, the flat prior gives BF10 = 0.424 and, with even prior odds, P(M1 | y) = 0.298. The vague prior gives 0.085 and 0.078, and the sceptical prior 0.854 and 0.461. Yet within M1 under the flat prior, P(θ > 0.25 | y) = 0.870. For a normal mean with z = 2.5, BF01 is 0.182 at prior sd 0.5, 2.200 at 10 and 219.685 at 1000: the same data, opposite verdicts.",
            },
            "practice": [
                "In Step 8 of the build notebook, compute BF10 against θ = 0.25 for Beta(c, c) priors with c from 0.01 to 100, plot it against c on a log axis, and find where it is largest.",
                "Check the approximation BF01 ≈ (s/se) × exp(−z²/2) against bf01_normal from the build notebook for s = 1, 10, 100 and 1,000, and explain why it fails at s = 1.",
                "Write two sentences explaining to a colleague why BF10 = 0.424 and P(θ > 0.25 | y) = 0.870 do not contradict each other.",
            ],
            "build_step": 8,
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "Communicating Bayesian results",
            "definition": "Clear Bayesian reporting states the model, priors, sampler diagnostics, posterior summaries and the probability or expected loss relevant to the decision.",
            "application": "A decision-maker can act on a posterior probability of harm or an expected loss without translating between statistical paradigms.",
            "pitfall": "Presenting a posterior probability as objective while omitting the priors and modelling choices that produced it.",
            "objectives": [
                "List the elements of a Bayesian report (model, priors, computation, diagnostics, checks, summaries and decision quantities) and fill them in for the dose-response analysis of the build notebook.",
                "Report sampler diagnostics with their thresholds and the Monte Carlo error of each reported number, using split_rhat and effective_sample_size from Step 6 of the build.",
                "Express a decision as a posterior probability and an expected loss, with the decision rule stated separately from the evidence.",
            ],
            "sections": [
                {
                    "title": "What a reader needs",
                    "body": (
                        "A Bayesian report should let a sceptical reader reproduce the analysis and judge each choice. The elements, roughly in the order a reader needs them:"
                        "\n\n"
                        "1. The question and the quantity that answers it, such as the response probability at a dose of 55."
                        "\n"
                        "2. The data: source, size, exclusions, and how they were collected."
                        "\n"
                        "3. The model: the likelihood, written out, with its independence assumptions."
                        "\n"
                        "4. The priors, on the scale of the parameters, with standard deviations or other parameters stated unambiguously, a justification, and what they imply for observable data."
                        "\n"
                        "5. The computation: the algorithm, number of chains, iterations, warm-up, software versions and random seeds."
                        "\n"
                        "6. The diagnostics of the run actually used: split R-hat, effective sample size, any sampler warnings, and failed attempts that were discarded."
                        "\n"
                        "7. Model checks: which posterior predictive checks were run and what they showed."
                        "\n"
                        "8. The results: posterior summaries and intervals of the decision-relevant quantities, labelled with type, level and scale."
                        "\n"
                        "9. Sensitivity: how the results change under other defensible priors or likelihoods."
                        "\n"
                        "10. The decision rule, stated separately, and its result."
                        "\n\n"
                        "Most of these take a sentence each. Omitting one leaves the reader unable to tell whether the conclusion comes from the data or from the choices around them."
                    ),
                },
                {
                    "title": "Decision quantities",
                    "body": (
                        "Decision-makers act on probabilities of outcomes and on costs, not on parameters. The quantities that serve them best are:"
                        "\n\n"
                        "- the probability of the outcome that matters, such as P(B converts better than A | y) or P(harm | y);"
                        "\n"
                        "- the probability that the effect exceeds a size worth acting on, such as P(lift > 0.01 | y), since a tiny improvement may not justify a change;"
                        "\n"
                        "- the expected loss of each action, the amount you expect to give up if the action turns out to be wrong."
                        "\n\n"
                        "For a choice between A and B with conversion rates θ_A and θ_B, the expected losses are"
                        "\n\n"
                        "    loss(choose A) = E[max(θ_B − θ_A, 0) | y],   loss(choose B) = E[max(θ_A − θ_B, 0) | y]"
                        "\n\n"
                        "A probability of being better ignores by how much; an expected loss combines the probability and the size of a mistake. In the code example, B is better with probability 0.908, but its expected loss is only 0.00065, against 0.02055 for A, so choosing B risks very little even in the 9% of cases where it is worse."
                        "\n\n"
                        "The decision rule, for example 'ship B if its expected loss is below 0.001', belongs to the decision-maker and should be fixed before the data are seen. The report supplies the evidence and applies the rule. Keeping the two apart lets someone with a different tolerance reuse the evidence."
                    ),
                },
                {
                    "title": "Language that survives scrutiny",
                    "body": (
                        "Bayesian results invite plain language, which is their strength, but plain language can drop conditions."
                        "\n\n"
                        "- Name the conditions. 'Under the model and priors described above, the posterior probability that B converts better than A is 0.91' is accurate. 'There is a 91% chance that B is better' is the same claim with its assumptions removed. It is the version that gets quoted, so make sure the full version appears nearby."
                        "\n"
                        "- Do not call a posterior objective. It is conditional on choices, and the report has listed them."
                        "\n"
                        "- Avoid importing the vocabulary of significance tests. 'Significant' and 'the interval excludes zero' turn a continuous result into a verdict; report the probability of the relevant outcome instead."
                        "\n"
                        "- Round to what the Monte Carlo error supports, and report probabilities estimated from draws with their resolution. If all 10,000 draws are positive, write 'above 0.9999 (all 10,000 draws)', not 1.0000 or 'certain'."
                        "\n"
                        "- Label every interval with its type, level and scale."
                        "\n\n"
                        "Visual displays carry the same obligations. A posterior density with the decision threshold marked communicates P(θ > threshold) at a glance. Error bars without a label invite readers to guess whether they show a standard error, a credible interval or a predictive interval, three quantities that can differ several-fold."
                    ),
                },
                {
                    "title": "Showing that the computation can be trusted",
                    "body": (
                        "Readers cannot rerun a sampler in their heads, so the report has to show that the numbers are estimates of the posterior and not artefacts of the computation."
                        "\n\n"
                        "- Split R-hat for every reported parameter, with the threshold used. Current practice, with rank-normalised R-hat, is to require values below 1.01."
                        "\n"
                        "- The effective sample size of every reported quantity, and the Monte Carlo standard error of every reported mean, MCSE = sd/√ESS, so the reader can see how many digits are meaningful."
                        "\n"
                        "- Any warnings from the sampler, and how many chains, with dispersed starting points."
                        "\n"
                        "- Runs that failed, and why they were replaced."
                        "\n\n"
                        "In the build's dose-response analysis, the first sampler gave split R-hat 1.078 and an ESS of 42 from 10,000 kept draws. A report should mention that run and say it was discarded because of those diagnostics. The reparametrised run, with split R-hat 1.0001 and 1.0003 and an ESS of 1,384, is the one whose numbers are reported."
                        "\n\n"
                        "Finally, remember what diagnostics cannot show. Step 6 of the build ran chains on a two-mode target that never left one mode, and they had split R-hat 1.006 and an answer that was badly wrong. Diagnostics can prove a run bad, never good, so a report states which checks were passed rather than declaring convergence."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: reporting the dose-response analysis",
                "body": (
                    "The build notebook ends with a complete analysis. A report of it could read as follows."
                    "\n\n"
                    "Eighty participants received doses between 40 and 60 units, and 35 responded. We modelled the probability of response as logistic in dose, with independent normal priors on the intercept (sd 20) and slope (sd 1). We sampled the posterior with random-walk Metropolis, using four chains of 5,000 iterations with dispersed starting points and discarding the first half. A first run in the original coordinates failed its diagnostics (split R-hat 1.078, effective sample size 42), so we centred the dose. The centred run had split R-hat 1.0001 and 1.0003 and an effective sample size of 1,384 for both parameters, and its means agree with a brute-force grid. Posterior predictive checks of the number of responders among the 20 lowest and the 20 highest doses gave p-values of 0.340 and 0.409."
                    "\n\n"
                    "All 10,000 posterior draws of the slope are positive (P(β > 0) above 0.9999). At a dose of 55, the response probability has posterior median 0.712, with a 90% equal-tailed credible interval from 0.567 to 0.824, and P(response probability > 0.5) = 0.992."
                    "\n\n"
                    "Every number in that paragraph comes from the notebook's output, and every choice behind it is stated."
                ),
            },
            "code": {
                "title": "The numbers behind an A/B decision",
                "source": _CODE_COMMUNICATING,
                "explanation": "From 200,000 draws per arm, P(B better than A) = 0.908. The lift has median 0.0199, with a 90% interval from −0.0049 to 0.0447, and P(lift > 0.01) = 0.745. Shipping A risks an expected loss of 0.02055 in conversion rate, while shipping B risks only 0.00065. Under sceptical Beta(12, 88) priors for both arms, P(B better) is 0.899 and B's expected loss 0.00069, so the conclusion does not hinge on the flat prior.",
            },
            "practice": [
                "Write the report paragraph for the dose-response analysis in the build notebook's 'Putting it together' section, including the failed uncentred run and the reason it was discarded.",
                "In Step 6 of the build notebook, compute the Monte Carlo standard error of the posterior mean of β from the centred chains, and decide how many decimals of E[β] the report may give.",
                "Rewrite the A/B result for a product manager in three sentences: the probability that B is better, the size of the lift with its interval, and the expected loss, with the decision rule stated separately.",
            ],
            "build_step": 6,
        },
    ],
    "references": [
        {"title": "Bayesian Data Analysis, 3rd edition (free PDF)", "url": "https://www.stat.columbia.edu/~gelman/book/"},
        {"title": "Stan Reference Manual", "url": "https://mc-stan.org/docs/reference-manual/"},
        {"title": "PyMC documentation", "url": "https://www.pymc.io/projects/docs/en/stable/"},
        {"title": "A Conceptual Introduction to Hamiltonian Monte Carlo (free preprint)", "url": "https://arxiv.org/abs/1701.02434"},
    ],
    "capstone": {
        "title": "Bayesian analysis with a prior sensitivity report",
        "brief": (
            "Reanalyse a public dataset with a Bayesian model, state priors on the parameter scale, check "
            "sampler convergence and posterior predictive fit, and compare conclusions under at least three "
            "defensible priors."
        ),
        "deliverables": [
            "Model code with priors and likelihood documented",
            "Convergence diagnostics and posterior predictive checks",
            "Posterior summaries and intervals for the decision-relevant quantities",
            "A prior sensitivity table showing how conclusions move",
        ],
        "rubric": [
            "Priors are justified on the estimation scale",
            "Convergence and predictive checks are reported, not assumed",
            "Sensitivity covers a defensible range, not only vague alternatives",
            "The report separates posterior evidence from the decision rule",
        ],
    },
    "notebook_title": "From prior to posterior",
    "from_scratch": {
        "title": "A Bayesian inference engine",
        "summary": (
            "You build a small Bayesian inference engine in NumPy: Bayes' rule on a grid, the Beta-Binomial and Normal-Normal conjugate updates, credible intervals, predictive distributions, a random-walk Metropolis sampler with split R-hat and effective-sample-size diagnostics, posterior predictive checks, prior sensitivity and Bayes factors, and a hierarchical model with partial pooling. Every piece is checked against a SciPy distribution, an exact conjugate answer or a brute-force grid."
            "\n\n"
            "Writing the engine yourself shows what a probabilistic programming library does for you and, above all, how it can fail: a sampler that mixes badly, diagnostics fooled by a mode no chain visited, a model that converges and still does not fit. You need Probability Fundamentals and Statistical Inference, comfort with NumPy arrays, and the lessons of this course."
        ),
        "notebook": {
            "path": "bayesian-statistics/build_from_scratch.ipynb",
            "title": "Build a Bayesian inference engine",
            "description": "Nine guided steps with 18 functions to write, each checked against a reference and an exact answer, an end-to-end dose-response analysis in which the first sampler fails its diagnostics, and two exercises on A/B decisions.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "The likelihood and Bayes' rule on a grid",
                "goal": "Write the binomial log-likelihood with correct endpoints and turn a log prior and log likelihood into a normalised posterior density on a grid, in log space.",
                "you_write": [
                    "binomial_log_likelihood(theta, k, n)",
                    "grid_posterior(log_prior, log_lik, width)",
                ],
                "check": "Your log-likelihood matches stats.binom.logpmf, the area under the likelihood of 7 improvements in 20 is 0.04762 = 1/21, and the flat-prior grid posterior matches the Beta(8, 14) density to 1.5e-14.",
            },
            {
                "title": "Conjugate updates: Beta-Binomial and Normal-Normal",
                "goal": "Derive and implement the two classic conjugate updates, and see what a flat prior on one scale implies on another.",
                "you_write": [
                    "beta_binomial_update(a, b, k, n)",
                    "normal_normal_update(mu0, sd0, y, sigma)",
                ],
                "check": "A Beta(2, 8) prior and 7 of 20 give Beta(9, 21) with mean 0.300, also when updating one patient at a time; eight readings give a posterior mean of 55.8599 and sd 1.4003, equal to a brute-force grid.",
            },
            {
                "title": "Posterior summaries and credible intervals",
                "goal": "Compute equal-tailed and highest-density intervals from posterior draws and see where each kind of summary misleads.",
                "you_write": [
                    "equal_tailed_interval(draws, level)",
                    "hdi(draws, level)",
                ],
                "check": "For Beta(2, 30), the 95% equal-tailed interval from 100,000 draws is (0.0080, 0.1683) against the exact (0.0079, 0.1670), and the HDI is (0.0014, 0.1449) against the exact (0.0016, 0.1449).",
            },
            {
                "title": "Predictive distributions",
                "goal": "Compute posterior and prior predictive distributions for new data and compare them with a plug-in prediction that ignores parameter uncertainty.",
                "you_write": [
                    "beta_binomial_pmf(m, a, b)",
                    "normal_predictive(mu_n, sd_n, sigma)",
                ],
                "check": "Your pmf matches stats.betabinom to 6.0e-16; the predictive sd for 20 new patients is 2.907 against 2.151 for the plug-in binomial, and the 95% interval for one new reading is 16.61 wide against 5.49 for the mean.",
            },
            {
                "title": "A Metropolis sampler",
                "goal": "Write a random-walk Metropolis sampler that works with any unnormalised log posterior, and sample a probability on the logit scale with the correct Jacobian.",
                "you_write": [
                    "logit_beta_log_density(z, a, b)",
                    "metropolis(log_post, x0, step, noise, log_u)",
                ],
                "check": "Four chains of 4,000 iterations accept about 47% of proposals and estimate the Beta(8, 14) posterior mean as 0.3656 against the exact 0.3636.",
            },
            {
                "title": "Convergence diagnostics: split R-hat, effective sample size and Monte Carlo error",
                "goal": "Implement split R-hat and the effective sample size, use them to tune a sampler, and see a run that passes the diagnostics with a wrong answer.",
                "you_write": [
                    "split_rhat(chains)",
                    "effective_sample_size(chains)",
                ],
                "check": "On AR(1) chains your ESS is 20,123, 6,612 and 1,032 against the theoretical 20,000, 6,667 and 1,053; on a two-mode target, chains started in one mode give split R-hat 1.006 and a mean of 5.03 against the true 2.00.",
            },
            {
                "title": "Posterior predictive checks",
                "goal": "Simulate replicated datasets from a fitted Poisson model and compare test statistics with the observed data.",
                "you_write": [
                    "poisson_replicates(lam_draws, n_obs, seed)",
                    "ppc_pvalue(observed, replicated)",
                ],
                "check": "On overdispersed ticket counts the Poisson model passes the check of the mean (p_B 0.513) and fails the share of zeros, the variance-to-mean ratio and the maximum (p_B 0.000 for each).",
            },
            {
                "title": "Prior sensitivity and the marginal likelihood",
                "goal": "Refit the pilot under five priors to see whether the decision changes, and compute marginal likelihoods and Bayes factors.",
                "you_write": [
                    "sensitivity_table(priors, k, n, threshold)",
                    "log_marginal_beta_binomial(k, n, a, b)",
                ],
                "check": "Flat, Jeffreys and vague priors give P(theta > 0.25) from 0.830 to 0.870 and say adopt; the sceptical Beta(5, 15) gives 0.747 and does not. With the flat prior, log p(k) = -3.0445 = log(1/21) and BF10 against theta = 0.25 is 0.424.",
            },
            {
                "title": "A hierarchical model and partial pooling",
                "goal": "Compute the marginal posterior of the between-group sd and the partially pooled group estimates, and measure their error against simulated truth.",
                "you_write": [
                    "tau_log_posterior(tau, y, se)",
                    "partial_pool(y, se, mu, tau)",
                ],
                "check": "Your log posterior of tau differs from brute-force integration by the same constant (2.756816) at every tau; over 200 fresh datasets partial pooling has RMSE 1.789 against 2.665 for no pooling and 3.046 for complete pooling.",
            },
        ],
        "outcome": "On the dose-response model the uncentred sampler fails its diagnostics (split R-hat 1.078, ESS 42 from 10,000 kept draws) while the centred one passes (split R-hat 1.0001 and 1.0003, ESS 1,384) and matches a brute-force grid to within 0.26 Monte Carlo standard errors, giving P(response probability > 0.5 at dose 55) = 0.992.",
    },
}
