"""Course 3: Probability Fundamentals.

See ``datascience.academy.ml_courses`` for the detailed lesson format and
``from_scratch`` builds. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_SAMPLE_SPACES = '''from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product

import numpy as np

ordered = list(product(range(1, 7), repeat=2))                 # 36 equally likely outcomes
unordered = list(combinations_with_replacement(range(1, 7), 2))  # 21 outcomes, NOT equally likely
exact = Counter(a + b for a, b in ordered)
naive = Counter(a + b for a, b in unordered)

rng = np.random.default_rng(0)
rolls = rng.integers(1, 7, size=(60_000, 2)).sum(axis=1)
print(f"{len(ordered)} ordered outcomes, {len(unordered)} unordered pairs")
print("sum  ordered count  P(ordered)  P(unordered pairs)  simulated")
for s in (2, 4, 7, 12):
    print(f"{s:3d}  {exact[s]:13d}  {str(Fraction(exact[s], 36)):>10}  {str(Fraction(naive[s], 21)):>18}  {np.mean(rolls == s):9.4f}")

A = {o for o in ordered if sum(o) >= 10}                       # events are subsets of the sample space
B = {o for o in ordered if o[0] == o[1]}
for name, event in (("A = sum >= 10", A), ("B = doubles", B), ("A and B", A & B), ("A or B", A | B), ("not A", set(ordered) - A)):
    print(f"{name:14s} {len(event):2d} outcomes  P = {Fraction(len(event), 36)}")
'''

_CODE_RULES = '''import numpy as np

# Inclusion-exclusion on two dice: A = red die shows 6, B = blue die shows 6
p_a = p_b = 6 / 36
p_ab = 1 / 36
print(f"P(A) + P(B) = {p_a + p_b:.4f}; inclusion-exclusion P(A or B) = {p_a + p_b - p_ab:.4f} (= 11/36)")

# At least one defective item among n, each defective with probability 0.02
p = 0.02
for n in (10, 50, 100):
    exact = 1 - (1 - p) ** n
    print(f"n = {n:3d}: exact P(at least one) = {exact:.4f}, union bound n*p = {n * p:.2f}")

# De Mere's two games, exactly and by simulation
rng = np.random.default_rng(1)
games = 200_000
four = (rng.integers(1, 7, (games, 4)) == 6).any(axis=1).mean()
pairs = ((rng.integers(1, 7, (games, 24)) == 6) & (rng.integers(1, 7, (games, 24)) == 6)).any(axis=1).mean()
print(f"at least one six in 4 rolls:         exact {1 - (5 / 6) ** 4:.4f}, simulated {four:.4f}")
print(f"at least one double six in 24 rolls: exact {1 - (35 / 36) ** 24:.4f}, simulated {pairs:.4f}")
print(f"de Mere's additive guess for both: {4 / 6:.4f} and {24 / 36:.4f}")
'''

_CODE_CONDITIONAL = '''import pandas as pd

# Churn among customers of two plans, split by tenure (invented numbers for illustration)
rows = [
    ("Basic", "new", 400, 80), ("Basic", "established", 1600, 64),
    ("Plus", "new", 1600, 280), ("Plus", "established", 400, 12),
]
df = pd.DataFrame(rows, columns=["plan", "tenure", "customers", "churned"])

overall = df.groupby("plan")[["customers", "churned"]].sum()
overall["P(churn | plan)"] = overall["churned"] / overall["customers"]
print(overall.round(4))

within = df.assign(rate=df["churned"] / df["customers"]).pivot(index="tenure", columns="plan", values="rate")
print("P(churn | plan, tenure):")
print(within.round(4))

# Law of total probability: overall rate = sum over groups of P(churn | group) P(group | plan)
for plan, part in df.groupby("plan"):
    weights = part["customers"] / part["customers"].sum()
    rates = part["churned"] / part["customers"]
    print(f"{plan}: sum of rate x weight = {(rates * weights).sum():.4f}")
'''

_CODE_INDEPENDENCE = '''from fractions import Fraction
from itertools import product

import numpy as np

# Two fair coin flips: A = first is heads, B = second is heads, C = the two flips match
omega = list(product("HT", repeat=2))
P = lambda event: Fraction(sum(1 for o in omega if event(o)), len(omega))
A = lambda o: o[0] == "H"
B = lambda o: o[1] == "H"
C = lambda o: o[0] == o[1]
for name, (e, f) in {"A,B": (A, B), "A,C": (A, C), "B,C": (B, C)}.items():
    print(f"{name}: P(both) = {P(lambda o: e(o) and f(o))}, product = {P(e) * P(f)}")
print(f"all three: P(A and B and C) = {P(lambda o: A(o) and B(o) and C(o))}, product = {P(A) * P(B) * P(C)}")

# Zero correlation without independence: Y is a function of X
rng = np.random.default_rng(2)
x = rng.uniform(-1, 1, 100_000)
y = x ** 2
print(f"correlation of X and Y = X^2: {np.corrcoef(x, y)[0, 1]:+.4f}")
print(f"P(Y > 0.64) = {np.mean(y > 0.64):.4f}, P(Y > 0.64 | |X| > 0.8) = {np.mean(y[np.abs(x) > 0.8] > 0.64):.4f}")

# Disjoint events with positive probability are dependent: red die shows 1, red die shows 2
print(f"P(red 1 and red 2) = 0, but P(red 1) x P(red 2) = {Fraction(1, 6) * Fraction(1, 6)}")
'''

_CODE_BAYES = '''import numpy as np

def posterior(prior, sensitivity, specificity):
    """P(condition | positive test) by Bayes' theorem."""
    true_pos = sensitivity * prior
    return true_pos / (true_pos + (1 - specificity) * (1 - prior))

sens, spec = 0.90, 0.95
lr = sens / (1 - spec)                                   # likelihood ratio of a positive result
print(f"likelihood ratio of a positive test: {lr:.0f}")
for prior in (0.001, 0.01, 0.2):
    odds = prior / (1 - prior) * lr                      # posterior odds = prior odds x likelihood ratio
    print(f"prior {prior:5.3f}: posterior {posterior(prior, sens, spec):.4f} (odds form {odds / (1 + odds):.4f})")

once = posterior(0.01, sens, spec)
print(f"after a second, conditionally independent positive test: {posterior(once, sens, spec):.4f}")

# The same answer by counting a simulated population
rng = np.random.default_rng(3)
n = 1_000_000
sick = rng.random(n) < 0.01
positive = np.where(sick, rng.random(n) < sens, rng.random(n) < 1 - spec)
print(f"counted: {np.sum(sick & positive):,} true positives, {np.sum(~sick & positive):,} false positives,"
      f" P(sick | positive) = {np.sum(sick & positive) / np.sum(positive):.4f}")
'''

_CODE_RANDOM_VARIABLES = '''from fractions import Fraction
from itertools import product

import numpy as np

# The random variable "net winnings": a game costs 3 and pays 10 if two dice sum to 7 or 11
outcomes = list(product(range(1, 7), repeat=2))
winnings = [(10 if a + b in (7, 11) else 0) - 3 for a, b in outcomes]
values = sorted(set(winnings))
pmf = {v: Fraction(winnings.count(v), 36) for v in values}
mean = sum(v * p for v, p in pmf.items())
var = sum((v - mean) ** 2 * p for v, p in pmf.items())
print("pmf of net winnings:", {v: str(p) for v, p in pmf.items()})
print(f"E[W] = {mean} = {float(mean):.4f}, Var(W) = {var} = {float(var):.4f}, sd = {float(var) ** 0.5:.4f}")

# Realised values scatter around the expected value; averages scatter less
rng = np.random.default_rng(4)
sums = rng.integers(1, 7, size=(10_000, 20, 2)).sum(axis=2)
w = np.where(np.isin(sums, (7, 11)), 7, -3)             # 10_000 evenings of 20 games each
evening = w.mean(axis=1)
print("first five evenings, average per game:", np.round(evening[:5], 2))
print(f"evenings that ended in profit: {np.mean(evening > 0):.3f}")
print(f"sd of an evening's average: {evening.std():.4f}; sd(W) / sqrt(20) = {float(var) ** 0.5 / 20 ** 0.5:.4f}")

# Linearity: the expected total of 20 games is 20 E[W], whatever the dependence
print(f"expected total of 20 games: {20 * float(mean):.2f}; simulated mean total {w.sum(axis=1).mean():.2f}")
'''

_CODE_DISCRETE = '''import math

import numpy as np
from scipy import stats

def binomial_pmf(k, n, p):
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)

def poisson_pmf(k, lam):
    return math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))   # log space: no overflow

n, p = 1000, 0.003                                       # 1,000 visitors, each signs up with probability 0.3%
for k in (0, 3, 6):
    print(f"P(X = {k}): binomial {binomial_pmf(k, n, p):.5f}, Poisson(3) {poisson_pmf(k, 3.0):.5f},"
          f" scipy {stats.binom.pmf(k, n, p):.5f}")
print(f"P(X >= 8): binomial {1 - sum(binomial_pmf(k, n, p) for k in range(8)):.5f}")
print(f"Poisson(120) at k = 150 in log space: {poisson_pmf(150, 120.0):.6f}")

# Overdispersion: counts whose rate varies from day to day
rng = np.random.default_rng(5)
steady = rng.poisson(3.0, size=2_000)
varying = rng.poisson(rng.gamma(shape=1.5, scale=2.0, size=2_000))      # mean rate 3
for name, counts in (("steady rate", steady), ("varying rate", varying)):
    m, v = counts.mean(), counts.var(ddof=1)
    print(f"{name:12s}: mean {m:.3f}, variance {v:.3f}, variance/mean {v / m:.2f},"
          f" P(>= 9) observed {np.mean(counts >= 9):.4f} vs Poisson {stats.poisson.sf(8, m):.4f}")
'''

_CODE_CONTINUOUS = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(6)
rate = 12.0                                             # support tickets per hour
u = rng.random(200_000)
gaps_hours = -np.log1p(-u) / rate                       # inverse CDF of the exponential
gaps_min = 60 * gaps_hours
print(f"mean gap {gaps_min.mean():.3f} min (exact 5), median {np.median(gaps_min):.3f} (exact 5 ln 2 = {5 * np.log(2):.3f})")
print(f"P(gap > 10 min): simulated {np.mean(gaps_min > 10):.4f}, exact {np.exp(-2):.4f}")
print(f"P(4 <= gap <= 6 min): simulated {np.mean((gaps_min >= 4) & (gaps_min <= 6)):.4f}, exact {np.exp(-0.8) - np.exp(-1.2):.4f}")

# The density depends on the unit; probabilities do not
print(f"density at 0: {rate:.0f} per hour = {rate / 60:.2f} per minute")

# A gamma variable is a sum of independent exponentials: the wait for the 3rd ticket
third = gaps_min[: 3 * 50_000].reshape(-1, 3).sum(axis=1)
g = stats.gamma(a=3, scale=5)
print(f"wait for 3 tickets: mean {third.mean():.3f} (gamma {g.mean():.0f}), variance {third.var():.2f} (gamma {g.var():.0f})")
print(f"P(wait for 3 > 20 min): simulated {np.mean(third > 20):.4f}, gamma {g.sf(20):.4f}")

# Normal heights: probability lives in intervals, not points
h = stats.norm(170, 8)
print(f"P(165 <= height <= 175) = {h.cdf(175) - h.cdf(165):.4f}; density at 170 = {h.pdf(170):.4f} per cm")
'''

_CODE_CLT = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(7)
mean_order, n, reps = 40.0, 100, 20_000                 # exponential order values: mean 40, sd 40
orders = rng.exponential(mean_order, size=(reps, n))
avg = orders.mean(axis=1)
se = mean_order / np.sqrt(n)

def skew(x):
    return np.mean(((x - x.mean()) / x.std()) ** 3)

print(f"single orders: skewness {skew(orders[:, 0]):.3f}, share above 80: {np.mean(orders[:, 0] > 80):.4f}")
print(f"averages of {n}: mean {avg.mean():.3f}, sd {avg.std():.3f} (sigma/sqrt(n) = {se:.1f}), skewness {skew(avg):.3f}")
for cut in (44.0, 48.0):
    z = (cut - mean_order) / se
    print(f"P(average > {cut:.0f}): simulated {np.mean(avg > cut):.4f}, normal approximation {stats.norm.sf(z):.4f} (z = {z:.1f})")
print(f"exact (the average of {n} exponentials is gamma): P(average > 48) = {stats.gamma(a=n, scale=mean_order / n).sf(48.0):.4f}")

# Within 1, 2 and 3 standard deviations of a normal mean
for k in (1, 2, 3):
    print(f"P(|Z| <= {k}) = {stats.norm.cdf(k) - stats.norm.cdf(-k):.4f}")
'''

_CODE_SIMULATION = '''import math

import numpy as np

def birthday_exact(n, days=365):
    all_different = 1.0
    for i in range(n):
        all_different *= (days - i) / days
    return 1 - all_different

def birthday_simulated(n, runs, seed):
    rng = np.random.default_rng(seed)
    birthdays = np.sort(rng.integers(0, 365, size=(runs, n)), axis=1)
    hits = (np.diff(birthdays, axis=1) == 0).any(axis=1)           # a repeat shows up as a zero gap
    return hits.mean(), hits.std(ddof=1) / math.sqrt(runs)

exact = birthday_exact(23)
print(f"exact P(shared birthday among 23) = {exact:.4f}")
for runs in (1_000, 10_000, 100_000):
    estimate, se = birthday_simulated(23, runs, seed=0)
    print(f"runs {runs:>7,}: {estimate:.4f} +/- {1.96 * se:.4f}  ({(estimate - exact) / se:+.2f} SE from exact)")

# A bug the simulation exposes: forgetting the complement, 23 * 22 / 2 pairs * (1/365)
print(f"buggy 'pairs times probability' formula: {23 * 22 / 2 / 365:.4f}")

# Same seed, same answer; different seed, a different answer within the error
print("seed 0 twice:", birthday_simulated(23, 10_000, 0)[0], birthday_simulated(23, 10_000, 0)[0],
      "| seed 1:", birthday_simulated(23, 10_000, 1)[0])
'''

SPEC = {
    "number": 3,
    "id": "probability-fundamentals",
    "title": "Probability Fundamentals",
    "level": "Fundamental",
    "track": "Foundations",
    "description": (
        "A first course in probability for data analysts: events, conditional probability, independence, "
        "Bayes' theorem and the distributions that appear most often in applied work. Every concept is tied "
        "to a calculation you can check."
    ),
    "prerequisites": ["Basic algebra.", "Mathematics for Data Science or equivalent."],
    "prerequisite_courses": ["mathematics-for-data-science"],
    "outcomes": [
        "Compute probabilities for unions, intersections and complements",
        "Use conditional probability and Bayes' theorem correctly",
        "Recognise common discrete and continuous distributions",
        "Explain what independence does and does not imply",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Sample spaces and events",
            "definition": "A sample space lists every possible outcome, and an event is a subset of those outcomes.",
            "application": "Defining the sample space before calculating prevents double-counting and ambiguous denominators.",
            "pitfall": "Using the population as the denominator for a subgroup event inflates or deflates the rate.",
            "objectives": [
                "List the sample space of a simple experiment, such as two dice, as ordered outcomes and say whether they are equally likely.",
                "Write events as subsets and compute unions, intersections and complements by counting, as event_probability does in Step 1 of the build.",
                "Choose the denominator of a rate by naming the sample space or subgroup it refers to, and explain how a wrong denominator distorts the rate.",
            ],
            "sections": [
                {
                    "title": "Experiments, outcomes and events",
                    "body": (
                        "Probability starts with an experiment whose result is uncertain: rolling two dice, choosing a customer at random, recording tomorrow's number of orders. The sample space, written Ω, is the set of all possible results, and each element of it is an outcome. Exactly one outcome happens each time the experiment runs."
                        "\n\n"
                        "An event is any collection of outcomes, that is, a subset of Ω, and the event happens when the outcome that occurs belongs to it. For two dice, one red and one blue, Ω is the set of 36 ordered pairs (r, b), and the event 'the sum is at least 10' is the subset {(4, 6), (5, 5), (5, 6), (6, 4), (6, 5), (6, 6)}."
                        "\n\n"
                        "Events combine like sets, and each combination has a plain-language reading:"
                        "\n\n"
                        "- A ∪ B, the union: A or B or both happen."
                        "\n"
                        "- A ∩ B, the intersection: A and B both happen."
                        "\n"
                        "- Aᶜ, the complement: A does not happen."
                        "\n"
                        "- A and B are mutually exclusive, or disjoint, when A ∩ B is empty, so they cannot happen together."
                        "\n\n"
                        "The empty set is the impossible event and Ω itself is the certain event. Drawing the outcomes as a grid, with the red die across and the blue die down, turns every event about two dice into a set of cells that you can count."
                    ),
                },
                {
                    "title": "Equally likely outcomes and counting",
                    "body": (
                        "When every outcome in a finite sample space is equally likely, the probability of an event is a ratio of counts:"
                        "\n\n"
                        "    P(A) = |A| / |Ω|"
                        "\n\n"
                        "where |A| is the number of outcomes in A. The red and blue dice give P(sum ≥ 10) = 6/36 = 1/6, and P(doubles) = 6/36 as well."
                        "\n\n"
                        "The formula is only as good as the claim that the outcomes are equally likely, and that claim depends on how you write the outcomes down. If you ignore colour and list unordered pairs, such as {3, 4}, there are 21 of them, but they are not equally likely: {3, 4} happens in two ways, (3, 4) and (4, 3), while {3, 3} happens in only one. Treating the 21 pairs as equally likely gives P(sum = 7) = 3/21 = 1/7 instead of the correct 6/36 = 1/6. Labelling the dice, even in imagination, restores outcomes that are equally likely."
                        "\n\n"
                        "Large sample spaces are counted with the multiplication principle: if a first choice has m possibilities and a second has n for each of them, there are m × n combined outcomes. Two dice give 6 × 6 = 36 outcomes and three coin tosses 2 × 2 × 2 = 8."
                    ),
                },
                {
                    "title": "Choosing the sample space in data",
                    "body": (
                        "In data analysis the experiment is usually 'pick one unit at random', and the sample space is the set of units: customers, orders, sessions, patients. The choice is not a formality, because the same records answer different questions depending on the unit. A late-delivery rate per order and a late-delivery rate per customer are both legitimate, they are usually different numbers, and a report must say which one it gives."
                        "\n\n"
                        "Three questions settle the denominator before any arithmetic:"
                        "\n\n"
                        "1. What is one unit of observation? Each row of the table you count should be one outcome."
                        "\n"
                        "2. Which units could have had the event? A cancellation rate should count only units that could cancel, such as active subscriptions."
                        "\n"
                        "3. Is the rate about a subgroup? Then the subgroup, not the whole population, is the sample space."
                        "\n\n"
                        "Writing the sample space down also exposes double-counting. If a customer with two late orders appears twice in a list of customers with late orders, a per-customer rate computed from that list is too high. Reduce the records to one row per unit first, then count."
                    ),
                },
                {
                    "title": "Probability as a long-run frequency",
                    "body": (
                        "Counting equally likely outcomes is one way to assign probabilities; observing frequencies is another. If an experiment can be repeated under the same conditions, the proportion of repetitions in which A happens settles down, as the number of repetitions grows, to P(A). This is the law of large numbers, and Step 1 of the build watches it happen with running_proportion: after 10 rolls of a simulated die the proportion of sixes is 0.1000, and after 100,000 rolls it is 0.1668, close to 1/6 ≈ 0.1667."
                        "\n\n"
                        "The two views support each other. Counting gives exact answers when outcomes are equally likely by symmetry, as with fair dice and well-shuffled cards. Frequencies, observed or simulated, give answers when no symmetry is available, and they let you test a count against reality. The code below does exactly that: 60,000 simulated rolls of two dice produce a sum of 7 with frequency 0.1687, which matches the 6/36 from ordered outcomes and rules out the 3/21 from unordered pairs."
                        "\n\n"
                        "Frequencies only approximate probabilities, and the approximation improves slowly; how slowly is the subject of the lesson on simulating probability."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: late deliveries per order and per customer",
                "body": (
                    "An online shop had 1,000 customers last quarter, who placed 4,000 orders between them. 200 orders arrived late, and those late orders belonged to 150 different customers."
                    "\n\n"
                    "Two sample spaces answer two questions. Picking an order at random, the probability that it was late is 200/4,000 = 0.05. Picking a customer at random, the probability that the customer had at least one late order is 150/1,000 = 0.15. Neither number is wrong: a dashboard that reports 5% late deliveries and a survey that finds 15% of customers had a late order are describing the same quarter with two different units of observation."
                    "\n\n"
                    "Now a subgroup. Of the 300 premium customers, 30 had a late order, so the rate within the subgroup is 30/300 = 0.10. Dividing the same 30 by all 1,000 customers gives 0.03, which is the probability that a randomly chosen customer is a premium customer with a late order: a different event. Reported as 'the premium late rate', it would understate the true rate by a factor of 0.10/0.03 ≈ 3.3."
                ),
            },
            "code": {
                "title": "Ordered outcomes, unordered pairs and what dice actually do",
                "source": _CODE_SAMPLE_SPACES,
                "explanation": "The 36 ordered outcomes give P(sum = 7) = 1/6, while treating the 21 unordered pairs as equally likely gives 1/7. In 60,000 simulated rolls a sum of 7 appears with frequency 0.1687, which matches 1/6 ≈ 0.1667 and not 1/7 ≈ 0.1429. Events are Python sets: A (sum at least 10) and B (doubles) have 6 outcomes each, their intersection 2 (P = 1/18), their union 10 (P = 5/18) and the complement of A 30 (P = 5/6).",
            },
            "practice": [
                "In Step 1 of the build notebook, use event_probability on two_dice to compute P(sum ≥ 10), P(doubles) and P(sum ≥ 10 or doubles), and check that the third equals the first two minus P(sum ≥ 10 and doubles).",
                "List the sample space of three tosses of a fair coin and compute, by counting, the probability of exactly two heads and of at least one head.",
                "Take a table of orders with a customer column, such as one you have uploaded to the Data Science Studio, and compute a late or returned rate per order and per customer. Explain in one sentence why they differ.",
                "A report divides the 45 complaints from new customers by all 2,000 customers. Name the event that this ratio actually estimates, and compute the complaint rate within the 500 new customers.",
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "Probability rules",
            "definition": "The addition and multiplication rules combine probabilities of unions, intersections and complements.",
            "application": "The complement rule often gives the fastest route to “at least one” probabilities.",
            "pitfall": "Adding probabilities of overlapping events double-counts the intersection.",
            "objectives": [
                "State the three axioms of probability and derive from them the complement rule and the fact that no probability exceeds 1.",
                "Compute P(A ∪ B) with the addition rule and P(at least one) with the complement rule, as at_least_one does in Step 1 of the build.",
                "Bound a probability with the union bound, and say when the bound is close to the exact answer and when it is useless.",
            ],
            "sections": [
                {
                    "title": "Three axioms and what follows",
                    "body": (
                        "Every probability calculation rests on three rules, the axioms of probability:"
                        "\n\n"
                        "1. P(A) ≥ 0 for every event A."
                        "\n"
                        "2. P(Ω) = 1: something in the sample space happens."
                        "\n"
                        "3. If A and B are disjoint, P(A ∪ B) = P(A) + P(B); the same holds for any sequence of pairwise disjoint events."
                        "\n\n"
                        "Everything else is derived. A and Aᶜ are disjoint and together make up Ω, so P(A) + P(Aᶜ) = 1, which is the complement rule:"
                        "\n\n"
                        "    P(Aᶜ) = 1 − P(A)"
                        "\n\n"
                        "Because P(Aᶜ) ≥ 0, every probability is at most 1, and the impossible event has probability 0. If A is contained in B, then B is A together with the disjoint piece B ∩ Aᶜ, so P(A) ≤ P(B): an event can never be less likely than a more specific one. That rule is easy to break in informal reasoning, where a detailed story can feel more plausible than a vague one that contains it."
                        "\n\n"
                        "The axioms do not tell you which numbers to assign; counting, symmetry, data or a model do that. They tell you how the numbers must fit together, and a calculation that breaks them, with a probability of 1.2 or a union smaller than one of its parts, contains a mistake."
                    ),
                },
                {
                    "title": "The addition rule and inclusion–exclusion",
                    "body": (
                        "For events that can happen together, split the union into three disjoint pieces: A only, B only, and both. Adding P(A) and P(B) counts the 'both' piece twice, so it must be subtracted once:"
                        "\n\n"
                        "    P(A ∪ B) = P(A) + P(B) − P(A ∩ B)"
                        "\n\n"
                        "For two dice with A = 'the red die shows 6' and B = 'the blue die shows 6', the sum P(A) + P(B) = 12/36 counts the outcome (6, 6) twice, and the correct answer is 12/36 − 1/36 = 11/36 ≈ 0.3056, which is what counting the outcomes directly gives."
                        "\n\n"
                        "With three events the pattern continues: add the single events, subtract the pairs and add back the triple."
                        "\n\n"
                        "    P(A ∪ B ∪ C) = P(A) + P(B) + P(C) − P(A ∩ B) − P(A ∩ C) − P(B ∩ C) + P(A ∩ B ∩ C)"
                        "\n\n"
                        "This is the inclusion–exclusion principle. For many events it quickly becomes unwieldy, which is one reason the complement rule is so useful: the probability that none of the events happens is often a single product, as the next section shows."
                    ),
                },
                {
                    "title": "The multiplication rule and 'at least one'",
                    "body": (
                        "The probability that two events both happen is the probability of the first times the probability of the second given the first:"
                        "\n\n"
                        "    P(A ∩ B) = P(A) × P(B | A)"
                        "\n\n"
                        "When A and B are independent, P(B | A) = P(B) and the rule becomes P(A ∩ B) = P(A) × P(B). Separate rolls of a die, separate tosses of a coin and, approximately, separate customers who do not influence each other are treated this way."
                        "\n\n"
                        "Combined with the complement rule, this gives the most useful shortcut in elementary probability. The probability of at least one success in n independent tries, each a success with probability p, is"
                        "\n\n"
                        "    P(at least one) = 1 − P(none) = 1 − (1 − p)^n"
                        "\n\n"
                        "A classic gambling puzzle shows why the shortcut matters. At least one six in four rolls of a die has probability 1 − (5/6)^4 ≈ 0.5177. At least one double six in 24 rolls of two dice has probability 1 − (35/36)^24 ≈ 0.4914. Adding probabilities instead, 4 × 1/6 and 24 × 1/36, gives 2/3 for both bets and hides the fact that the first bet is favourable and the second is not."
                    ),
                },
                {
                    "title": "The union bound",
                    "body": (
                        "Dropping the subtracted terms of inclusion–exclusion can only make the right-hand side larger, which gives the union bound, also called Boole's inequality:"
                        "\n\n"
                        "    P(A_1 ∪ A_2 ∪ … ∪ A_n) ≤ P(A_1) + P(A_2) + … + P(A_n)"
                        "\n\n"
                        "It needs no assumption about independence, which makes it the standard tool when events are tangled together. The Bonferroni correction for running many statistical tests is the union bound in disguise: if each of 20 tests has a 0.0025 chance of a false alarm, the chance of at least one false alarm is at most 20 × 0.0025 = 0.05, however the tests depend on each other."
                        "\n\n"
                        "The bound is tight when the events rarely overlap and useless when they often do. For 10 independent items, each defective with probability 0.02, the exact probability of at least one defective is 0.1829 and the bound gives 0.20; for 100 items the exact answer is 0.8674 and the bound gives 2.00, which says nothing at all. Use the bound for quick worst cases with small probabilities, and the complement rule when the events are independent."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: server outages and busy days",
                "body": (
                    "A service runs on three servers. On any given day each fails with probability 0.01, independently of the others."
                    "\n\n"
                    "The probability that at least one fails is easiest through the complement: all three survive with probability 0.99³ = 0.970299, so at least one fails with probability 1 − 0.970299 = 0.029701. The union bound gives 3 × 0.01 = 0.03, very close, because two failures on the same day are rare. All three fail together with probability 0.01³ = 0.000001."
                    "\n\n"
                    "Now two events that are not independent. On 10% of days there is a traffic spike (A), on 20% of days a software release (B), and on 5% of days both, because releases tend to bring traffic. The addition rule gives P(A ∪ B) = 0.10 + 0.20 − 0.05 = 0.25, so on 75% of days neither happens. Had the events been independent, P(A ∩ B) would have been 0.10 × 0.20 = 0.02 and P(A ∪ B) would have been 0.28. Applying the multiplication rule for independent events to these dependent ones would overstate the chance of a disrupted day by 0.03."
                ),
            },
            "code": {
                "title": "Inclusion–exclusion, the union bound and two dice games",
                "source": _CODE_RULES,
                "explanation": "Adding P(red six) and P(blue six) gives 0.3333, and subtracting the overlap gives 0.3056 = 11/36. For items that are each defective with probability 0.02, the union bound of 0.20 is close to the exact 0.1829 for 10 items, but for 50 and 100 items it reaches 1.00 and 2.00 against exact values of 0.6358 and 0.8674. In 200,000 simulated games the two dice bets win 0.5165 and 0.4916 of the time, against exact values of 0.5177 and 0.4914, while the additive guess gives 0.6667 for both.",
            },
            "practice": [
                "In Step 1 of the build notebook, use at_least_one to find the smallest number of rolls of one die for which the probability of at least one six exceeds 0.9, and confirm it with a simulation like the one in that step.",
                "Write out P(A ∪ B ∪ C) for three dice with A, B and C = 'die i shows a 6', and check it by counting the 216 outcomes.",
                "A team runs 50 independent A/B tests, each with a 5% chance of a false alarm when nothing works. Compute the probability of at least one false alarm exactly and with the union bound.",
                "Use the axioms to explain why P(a customer is under 30 and cancels) can never exceed P(a customer cancels).",
            ],
            "build_step": 1,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Conditional probability",
            "definition": "Conditional probability is the probability of an event given that another event is known to have occurred.",
            "application": "Rates within groups, such as churn among new customers, are conditional probabilities and must name the group.",
            "pitfall": "Conditioning on a collider or a post-treatment variable can create a spurious association.",
            "objectives": [
                "Compute a conditional probability from counts as #(A and B)/#B, naming the group in the denominator, as conditional_probability does in Step 2 of the build.",
                "Combine group rates with the law of total probability, and recognise Simpson's paradox when overall and within-group comparisons disagree.",
                "Explain with a computed table how conditioning on a collider, such as admission or survival, creates an association between independent variables.",
            ],
            "sections": [
                {
                    "title": "Restricting the sample space",
                    "body": (
                        "Knowing that B has happened rules out every outcome outside B. Probabilities must then be recomputed within B, which becomes the new sample space:"
                        "\n\n"
                        "    P(A | B) = P(A ∩ B) / P(B),   defined when P(B) > 0"
                        "\n\n"
                        "Read the vertical bar as 'given'. With counts from data, P(A | B) = #(A and B) / #B: among the units in B, the fraction that are also in A. For two dice, if you know the sum is 8, the outcomes left are (2, 6), (3, 5), (4, 4), (5, 3) and (6, 2), so the probability of doubles given a sum of 8 is 1/5, although the unconditional probability of doubles is 1/6."
                        "\n\n"
                        "The order matters. P(A | B) and P(B | A) share a numerator but have different denominators, and they can be wildly different: the probability that a professional basketball player is tall is high, while the probability that a tall person is a professional basketball player is tiny. Most misreadings of conditional probabilities come from swapping the two, a mistake the lesson on Bayes' theorem returns to."
                        "\n\n"
                        "When no unit is in B, the conditional probability is undefined, not zero; Step 2 of the build returns None in that case rather than a misleading number."
                    ),
                },
                {
                    "title": "The multiplication rule and total probability",
                    "body": (
                        "Rearranging the definition gives the general multiplication rule, P(A ∩ B) = P(B) × P(A | B), which holds whether or not the events are independent. It is how probability trees are read: multiply along a branch."
                        "\n\n"
                        "If B_1, …, B_k split the sample space into disjoint groups, such as customer segments, every outcome in A lies in exactly one group, and adding the branches gives the law of total probability:"
                        "\n\n"
                        "    P(A) = P(A | B_1) P(B_1) + P(A | B_2) P(B_2) + … + P(A | B_k) P(B_k)"
                        "\n\n"
                        "An overall rate is therefore a weighted average of the group rates, with the group shares as weights. If new customers churn at 15% and established ones at 5%, and 20% of customers are new, the overall churn rate is 0.2 × 0.15 + 0.8 × 0.05 = 0.07."
                        "\n\n"
                        "The formula explains why overall rates can move when nothing within the groups has changed. If the share of new customers doubles to 40%, the overall churn rate rises to 0.4 × 0.15 + 0.6 × 0.05 = 0.09, although neither group's churn rate changed: the mix did. Before explaining a change in an overall rate, check whether the group rates or the group shares moved."
                    ),
                },
                {
                    "title": "Simpson's paradox",
                    "body": (
                        "Because overall rates are weighted averages, a comparison of two overall rates can point the opposite way from every comparison within groups. This reversal is called Simpson's paradox, and the code below shows it with invented churn figures for two plans. Overall, Plus customers churn at 0.146 and Basic customers at 0.072, so Plus looks twice as bad. Within each tenure group, Plus churns less: 0.175 against 0.20 among new customers and 0.03 against 0.04 among established ones."
                        "\n\n"
                        "Nothing is wrong with the arithmetic. Plus has 1,600 new customers out of 2,000 and Basic only 400, and new customers churn far more on either plan. The overall comparison mixes the effect of the plan with the effect of tenure."
                        "\n\n"
                        "Which comparison is right depends on the question, not on the numbers. If tenure influences both the plan a customer chooses and the chance of churning, the within-group comparison is the fairer comparison of the plans. In every report, state the group behind each rate, give the group sizes, and ask whether a variable that differs between the compared groups also affects the outcome."
                    ),
                },
                {
                    "title": "Colliders: when conditioning creates association",
                    "body": (
                        "Conditioning on a variable that is caused by two others can create an association between them where none exists. Such a variable is called a collider. Step 2 of the build simulates applicants to a programme who have a strong portfolio with probability 0.3 and, independently, a strong interview with probability 0.3; everyone with at least one of the two is admitted."
                        "\n\n"
                        "Among all applicants, the interview says nothing about the portfolio: P(portfolio | interview) = P(portfolio) = 0.3. Among the admitted, who make up 1 − 0.7² = 0.51 of applicants, the exact values are"
                        "\n\n"
                        "    P(portfolio | admitted) = 0.3 / 0.51 ≈ 0.588,   P(portfolio | interview, admitted) = 0.3,   P(portfolio | no interview, admitted) = 1"
                        "\n\n"
                        "because an admitted applicant without a strong interview must have a strong portfolio. Inside the admitted group the two qualities look negatively related, purely because of how the group was selected."
                        "\n\n"
                        "The same trap appears whenever an analysis keeps only units that passed some filter: approved loans, hospitalised patients, companies that survived, products that reached the shelf. A post-treatment variable, measured after an intervention and affected by it, is a common special case. Before conditioning on a variable, ask what causes it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: churn rates and their denominators",
                "body": (
                    "A subscription service has 10,000 customers: 2,000 joined in the last three months (new) and 8,000 earlier (established). Last month 300 new and 400 established customers cancelled."
                    "\n\n"
                    "The churn rate among new customers is P(churn | new) = 300/2,000 = 0.15, and among established customers P(churn | established) = 400/8,000 = 0.05. The overall rate is 700/10,000 = 0.07, and the law of total probability gives the same number from the group rates: 0.2 × 0.15 + 0.8 × 0.05 = 0.03 + 0.04 = 0.07."
                    "\n\n"
                    "Now reverse the condition. Of the 700 customers who cancelled, 300 were new, so P(new | churn) = 300/700 ≈ 0.4286. The statements 'new customers churn at 15%' and '43% of churners are new' have the same 300 customers in the numerator and answer different questions. The first is a rate within the group of new customers; the second describes the make-up of the group of churners. A retention team deciding whether to focus on new customers needs the first; a team describing who leaves needs the second. Writing the denominator next to every rate, 'of 2,000 new customers' or 'of 700 churners', prevents confusing them."
                ),
            },
            "code": {
                "title": "Simpson's paradox in churn by plan and tenure",
                "source": _CODE_CONDITIONAL,
                "explanation": "With these invented figures, Plus customers churn at 0.146 overall and Basic customers at 0.072. Within each tenure group the order reverses: among new customers Plus churns at 0.175 against 0.20 for Basic, and among established customers at 0.03 against 0.04. The last two lines rebuild each overall rate as a weighted average of the group rates, 0.0720 and 0.1460, which shows where the reversal comes from: 80% of Plus customers are new, against 20% of Basic customers.",
            },
            "practice": [
                "In Step 2 of the build notebook, use conditional_probability to compute P(positive | condition) and P(condition | positive) for the simulated screening population, and explain in one sentence why they differ.",
                "In the collider cell of Step 2, change the admission rule to require both a strong portfolio and a strong interview. Compute P(portfolio | interview, admitted) and explain the result.",
                "Using the figures of the worked example, compute the overall churn rate if new customers became 50% of the base while both group rates stayed the same.",
                "Find a rate in a report you use and rewrite it as P(A | B), naming both the event A and the group B in words.",
            ],
            "build_step": 2,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Independence and dependence",
            "definition": "Two events are independent when knowing one does not change the probability of the other.",
            "application": "Independence justifies multiplying probabilities, which underlies many variance and likelihood calculations.",
            "pitfall": "Zero correlation does not imply independence; independence is a stronger statement.",
            "objectives": [
                "Test whether two events are independent from a table of counts by comparing P(A ∩ B) with P(A) × P(B), or P(A | B) with P(A).",
                "Give examples showing that disjoint events are dependent, that pairwise independence does not imply mutual independence, and that zero correlation does not imply independence.",
                "Explain why dependence over time, as in the Markov chain of Step 8 of the build, makes the independent-data standard error too small.",
            ],
            "sections": [
                {
                    "title": "What independence means",
                    "body": (
                        "Events A and B are independent when knowing that one happened does not change the probability of the other. Three statements say the same thing, the last two whenever the conditioning event has positive probability:"
                        "\n\n"
                        "    P(A ∩ B) = P(A) × P(B),   P(A | B) = P(A),   P(B | A) = P(B)"
                        "\n\n"
                        "For random variables, X and Y are independent when every event about X is independent of every event about Y; for discrete variables that means P(X = x and Y = y) = P(X = x) × P(Y = y) for every pair of values."
                        "\n\n"
                        "Independence is usually an assumption about how the data arose, justified by the design: separate tosses of a coin, customers sampled at random from a large population, a treatment assigned at random. It is rarely something you can prove from data, because a table of counts can only show that the product rule holds approximately. Where the design gives no reason for independence, as with repeated measurements on the same person or sales on consecutive days, assume dependence until you have checked."
                    ),
                },
                {
                    "title": "Three things independence is not",
                    "body": (
                        "- Disjoint is not independent. If A and B cannot happen together and both have positive probability, then P(A ∩ B) = 0 but P(A) × P(B) > 0. Knowing that the red die shows 1 tells you for certain that it does not show 2, which is the strongest dependence there is."
                        "\n"
                        "- Pairwise independence is not mutual independence. Toss two fair coins and let A = 'the first is heads', B = 'the second is heads' and C = 'the two tosses match'. Each pair satisfies the product rule, with P(both) = 1/4 = 1/2 × 1/2. Yet A and B together force C, so P(A ∩ B ∩ C) = 1/4, not 1/2 × 1/2 × 1/2 = 1/8. Mutual independence requires the product rule for every sub-collection of the events."
                        "\n"
                        "- Zero correlation is not independence. Correlation measures only linear association. If X is uniform between −1 and 1 and Y = X², the correlation is 0 by symmetry, yet Y is completely determined by X: the code below finds P(Y > 0.64) = 0.2014 overall and 1 among the cases with |X| > 0.8."
                        "\n\n"
                        "Independent variables with finite variances always have zero correlation; the converse fails. Jointly normal variables are the important exception, where zero correlation does imply independence."
                    ),
                },
                {
                    "title": "Why the assumption matters",
                    "body": (
                        "Independence is what lets you multiply. The probability that 10 independent components all work is the product of their 10 reliabilities, the likelihood of an independent sample is the product of the probabilities of its observations, and the variance of a sum of independent variables is the sum of their variances."
                        "\n\n"
                        "That last fact is where a false assumption does the most damage. For any two variables,"
                        "\n\n"
                        "    Var(X + Y) = Var(X) + Var(Y) + 2 Cov(X, Y)"
                        "\n\n"
                        "and the covariance term vanishes only when the variables are uncorrelated. Positively related observations, such as the sales of one shop on consecutive days, add a positive covariance for every pair, so the variance of their total, and of their average, is larger than the independent formula says. Standard errors computed as if the observations were independent are then too small, and intervals too narrow."
                        "\n\n"
                        "Products of probabilities fail in the same way. If failures share a cause, such as a power cut that takes down every server at once, the chance that all fail together can be far larger than the product of their separate chances."
                    ),
                },
                {
                    "title": "Dependence over time",
                    "body": (
                        "Data collected over time are rarely independent. A Markov chain is the simplest model of such dependence: tomorrow's state depends on today's. Step 8 of the build simulates a weather chain in which a sunny day is followed by another sunny day with probability 0.7. Sunny days come in spells, and the long-run share of sunny days is 21/46 ≈ 0.4565."
                        "\n\n"
                        "The law of large numbers still holds: over 2,000 simulated runs of 1,000 days each, the share of sunny days averages 0.4580. But the share varies from run to run with a standard deviation of 0.0254, 1.61 times the 0.0158 that the independent-data formula √(p(1 − p)/n) predicts. A run of 1,000 dependent days carries about as much information about the sunny share as 1,000/1.61² ≈ 386 independent days."
                        "\n\n"
                        "The practical rule follows. When observations are linked in time or by group, compute uncertainty from independent replications, independent groups or methods designed for dependent data, not from a formula that assumes independence. The integration section of the build does this for a month of shop revenue, where treating the 30 days as independent understates the spread of the monthly total."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: are two alarms independent?",
                "body": (
                    "A plant logs two alarms over 1,000 hours of operation. Alarm A, a temperature alarm, fired in 100 of the hours and alarm B, a vibration alarm, in 200, so P(A) = 0.10 and P(B) = 0.20."
                    "\n\n"
                    "Suppose both fired in 20 of the same hours. Then P(A ∩ B) = 20/1,000 = 0.02, exactly P(A) × P(B) = 0.10 × 0.20 = 0.02, and equivalently P(A | B) = 20/200 = 0.10 = P(A): knowing that the vibration alarm fired tells you nothing new about the temperature alarm."
                    "\n\n"
                    "Suppose instead that both fired in 60 of the same hours. Then P(A ∩ B) = 0.06, three times the 0.02 that independence predicts. Conditionally, P(A | B) = 60/200 = 0.30 and P(B | A) = 60/100 = 0.60: when one alarm fires, the other is three times as likely as usual. The ratio P(A ∩ B) / (P(A) P(B)) = 3 is often called the lift, and a lift far from 1 suggests a shared cause, such as a failing bearing that both heats up and vibrates. With counts this large, 60 against an expected 20 is far beyond chance, but with a handful of hours a lift of 3 could arise by luck, which is a question for a statistical test."
                ),
            },
            "code": {
                "title": "Pairwise but not mutual independence, and dependence without correlation",
                "source": _CODE_INDEPENDENCE,
                "explanation": "Every pair among A, B and C satisfies the product rule, 1/4 = 1/4, yet P(A and B and C) = 1/4 while the product of the three probabilities is 1/8, so the events are not mutually independent. For X uniform on [−1, 1] and Y = X², the sample correlation is −0.0005, essentially 0, but P(Y > 0.64) jumps from 0.2014 to 1.0000 once you know that |X| > 0.8. The last line shows that disjoint events are dependent: P(red 1 and red 2) = 0, not 1/36.",
            },
            "practice": [
                "In Step 8 of the build notebook, simulate the weather chain with simulate_chain and compute the proportion of sunny days among the days that follow a sunny day. Compare it with the overall proportion of sunny days and say what the difference means.",
                "Construct a 2 × 2 table of counts for 500 customers in which 'used a coupon' and 'bought again' are independent, and a second table with a lift of 2.",
                "For three tosses of a fair coin, check by counting that the events 'first toss heads', 'second toss heads' and 'third toss heads' are mutually independent.",
                "Name a dataset in your work whose rows are not independent, and say what you would use instead of the independent-data standard error.",
            ],
            "build_step": 8,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Bayes theorem",
            "definition": "Bayes' theorem updates a prior probability with the likelihood of the observed evidence to produce a posterior.",
            "application": "A test with high sensitivity and specificity can still have a low positive predictive value when the condition is rare.",
            "pitfall": "Confusing the probability of evidence given disease with the probability of disease given evidence is the base-rate fallacy.",
            "objectives": [
                "Derive Bayes' theorem from the multiplication rule and compute a posterior from a prior, a sensitivity and a specificity, as bayes_posterior does in Step 2 of the build.",
                "Check a posterior with natural frequencies by counting the true and false positives in a population of a given size.",
                "Update in odds form with a likelihood ratio, including a second conditionally independent test, and explain how the base rate drives the answer.",
            ],
            "sections": [
                {
                    "title": "Deriving the theorem",
                    "body": (
                        "The multiplication rule can be written in two orders, P(D ∩ E) = P(D) P(E | D) = P(E) P(D | E). Dividing by P(E) gives Bayes' theorem:"
                        "\n\n"
                        "    P(D | E) = P(E | D) × P(D) / P(E)"
                        "\n\n"
                        "Each term has a name. P(D) is the prior, the probability of the hypothesis D before seeing the evidence E. P(E | D) is the likelihood, how probable the evidence is if D is true. P(D | E) is the posterior. The denominator P(E) is the overall probability of the evidence, and the law of total probability computes it from the two ways the evidence can arise:"
                        "\n\n"
                        "    P(E) = P(E | D) P(D) + P(E | not D) P(not D)"
                        "\n\n"
                        "For a diagnostic test, E is a positive result, P(E | D) is the sensitivity and P(E | not D) is one minus the specificity, the false-positive rate. The posterior P(D | positive) is called the positive predictive value. With a prevalence of 1%, a sensitivity of 0.90 and a specificity of 0.95:"
                        "\n\n"
                        "    P(D | positive) = 0.90 × 0.01 / (0.90 × 0.01 + 0.05 × 0.99) = 0.009 / 0.0585 ≈ 0.1538"
                        "\n\n"
                        "Fewer than one positive result in six comes from a person who has the condition."
                    ),
                },
                {
                    "title": "Natural frequencies",
                    "body": (
                        "The same calculation is easier to follow with counts of people. In a population of 200,000 with a prevalence of 1%:"
                        "\n\n"
                        "- 2,000 people have the condition, and 90% of them, 1,800, test positive;"
                        "\n"
                        "- 198,000 do not, and 5% of them, 9,900, test positive anyway;"
                        "\n"
                        "- so 1,800 + 9,900 = 11,700 people test positive, of whom 1,800/11,700 ≈ 0.1538 have the condition."
                        "\n\n"
                        "Counts like these are often easier to reason with than conditional probabilities, and they show where the answer comes from. False positives come from the large healthy group, so a small error rate applied to many people outweighs a high detection rate applied to few. Step 2 of the build simulates exactly this population and finds 0.1516 by counting, within sampling error of the formula."
                        "\n\n"
                        "The counting view also shows what would help. Raising the sensitivity from 0.90 to 0.99 adds only 180 true positives to the 11,700 positives; raising the specificity from 0.95 to 0.99 removes 7,920 false positives. When a condition is rare, specificity matters most for the predictive value of a positive result."
                    ),
                },
                {
                    "title": "Odds and likelihood ratios",
                    "body": (
                        "Bayes' theorem is simplest in odds form. The odds of an event are P/(1 − P), so a probability of 0.01 is odds of 1 to 99. Dividing Bayes' theorem for D by the same formula for not D cancels P(E):"
                        "\n\n"
                        "    posterior odds = prior odds × likelihood ratio,   likelihood ratio = P(E | D) / P(E | not D)"
                        "\n\n"
                        "A positive result from the test above has a likelihood ratio of 0.90/0.05 = 18. Prior odds of 1 to 99 become posterior odds of 18 to 99, a probability of 18/117 ≈ 0.1538, the same answer as before."
                        "\n\n"
                        "Odds form makes sequential evidence easy. If a second test is positive, and its errors are independent of the first test's errors given the true condition, its likelihood ratio multiplies again: odds of 18 × 18 = 324 to 99, a probability of about 0.766. That assumption is strong. Two tests that react to the same interfering substance, or a repeat of the same test on the same sample, make correlated errors, and multiplying their likelihood ratios would overstate the evidence."
                        "\n\n"
                        "A likelihood ratio above 1 raises the odds, one below 1 lowers them, and a ratio of exactly 1 means the evidence says nothing about D."
                    ),
                },
                {
                    "title": "The base rate",
                    "body": (
                        "The posterior depends on the prior as much as on the test. For the same test, a positive result gives a posterior of 0.0177 when the prior is 0.001, 0.1538 when it is 0.01 and 0.8182 when it is 0.2. Sensitivity and specificity are properties of the test; the predictive value is a property of the test applied to a population."
                        "\n\n"
                        "The right prior is therefore the prevalence in the group actually being tested. Screening everyone, testing people with symptoms and testing the contacts of known cases are three populations with three different priors, and a positive predictive value measured in one does not transfer to another."
                        "\n\n"
                        "Ignoring the prior and reading the sensitivity as if it were the posterior is the base-rate fallacy. It appears far outside medicine: a fraud model that flags 95% of frauds, a face-recognition match, a one-in-a-million chance that a forensic sample matches an innocent person. In each case ask the counting question: among all the cases that would produce this evidence, what fraction are true? When the true cases are rare, the answer is often much smaller than the quoted accuracy."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a word that signals spam",
                "body": (
                    "In a company's inbox, 40% of email is spam. The word 'invoice' appears in 5% of spam emails and in 2% of genuine ones. How likely is an email containing 'invoice' to be spam?"
                    "\n\n"
                    "Per 10,000 emails, 4,000 are spam and 5% of them, 200, contain the word; 6,000 are genuine and 2% of them, 120, contain it. Of the 320 emails with the word, 200 are spam, so P(spam | word) = 200/320 = 0.625. Bayes' theorem gives the same: 0.05 × 0.4 / (0.05 × 0.4 + 0.02 × 0.6) = 0.020/0.032 = 0.625."
                    "\n\n"
                    "In odds form, the prior odds are 40 to 60, the likelihood ratio is 0.05/0.02 = 2.5, and the posterior odds are 100 to 60, a probability of 100/160 = 0.625."
                    "\n\n"
                    "Move the same filter to an inbox where only 10% of email is spam. Now 50 spam and 180 genuine emails per 10,000 contain the word, and P(spam | word) = 50/230 ≈ 0.2174. The word is equally informative in both inboxes, with a likelihood ratio of 2.5, but in the second inbox most emails that contain it are genuine. A filter tuned on one inbox and judged on another can look much better or much worse for this reason alone."
                ),
            },
            "code": {
                "title": "Bayes' theorem by formula, by odds and by counting",
                "source": _CODE_BAYES,
                "explanation": "A positive result has a likelihood ratio of 18. The posterior is 0.0177, 0.1538 and 0.8182 for priors of 0.001, 0.01 and 0.2, and the odds form gives identical numbers. A second positive test, assumed conditionally independent of the first, raises 0.1538 to 0.7660. Counting a simulated population of one million finds 8,812 true and 49,205 false positives, so P(sick | positive) = 0.1519, within sampling error of 0.1538.",
            },
            "practice": [
                "In Step 2 of the build notebook, use bayes_posterior to find, by trying values, the prior at which a positive result from the screening test gives a posterior of 0.5. Confirm it with the odds form.",
                "Redo the spam example with natural frequencies for an inbox in which 70% of email is spam, and give the answer in odds form too.",
                "A test has a sensitivity of 0.99 and a specificity of 0.99. Compute its positive predictive value for prevalences of 0.1%, 1% and 10%.",
                "Explain why two positive results from repeating the same test on the same sample should not be combined by multiplying their likelihood ratios.",
            ],
            "build_step": 2,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Random variables",
            "definition": "A random variable assigns a numeric value to each outcome and has a distribution induced by the underlying probabilities.",
            "application": "Modelling a count as a random variable lets you calculate its expected value and variance under stated assumptions.",
            "pitfall": "Treating a realised value as if it were the expected value ignores sampling variability.",
            "objectives": [
                "Define a random variable on a sample space and derive its probability mass function and CDF, as Step 5 of the build does for the sum of two dice.",
                "Compute an expected value and a variance with expectation and variance, and use linearity of expectation and the variance of a sum of independent variables.",
                "Distinguish a realised value from an expected value, and quantify how far an average of n realisations typically falls from the mean.",
            ],
            "sections": [
                {
                    "title": "From outcomes to numbers",
                    "body": (
                        "A random variable is a rule that attaches a number to every outcome. On the 36 outcomes of two dice, the sum S(r, b) = r + b is a random variable; so is the indicator of doubles, which is 1 on the six doubles and 0 elsewhere, and so are the net winnings of a bet. Random variables are written with capital letters and their realised values with lower-case ones: S is the rule, and s = 9 is what happened this time."
                        "\n\n"
                        "The distribution of a random variable is induced by the probabilities on the sample space. For a discrete variable it is the probability mass function"
                        "\n\n"
                        "    p(x) = P(X = x) = P({ω ∈ Ω : X(ω) = x})"
                        "\n\n"
                        "which for the sum of two dice gives 1/36 for 2, 2/36 for 3, and so on up to 6/36 for 7 and back down to 1/36 for 12. Every distribution also has a cumulative distribution function F(x) = P(X ≤ x), which rises from 0 to 1 and works the same way for discrete and continuous variables."
                        "\n\n"
                        "Once you have the distribution you rarely need the sample space again: every question about X is answered by p or F."
                    ),
                },
                {
                    "title": "Expected value and linearity",
                    "body": (
                        "The expected value, or mean, of a discrete random variable weights each value by its probability:"
                        "\n\n"
                        "    E[X] = Σ x p(x)"
                        "\n\n"
                        "It is the balance point of the distribution and the long-run average of many independent realisations. It need not be a possible value: a fair die has E[X] = 3.5."
                        "\n\n"
                        "Expectation is linear, which makes it the easiest summary to work with: E[aX + bY + c] = a E[X] + b E[Y] + c for any constants and any random variables, whether or not they are independent."
                        "\n\n"
                        "Linearity turns hard problems into easy ones through indicator variables. The number of events that happen among A_1, …, A_n is a sum of indicators, and the expected value of an indicator is the probability of its event, so the expected number is P(A_1) + … + P(A_n). The expected number of successes in n trials with success probability p is therefore np, with no need for the pmf; and if n letters are put into n envelopes at random, the expected number in the right envelope is n × 1/n = 1, whatever n is."
                        "\n\n"
                        "What linearity does not give you is E[g(X)] = g(E[X]) for a non-linear g: in general E[X²] is not E[X]²."
                    ),
                },
                {
                    "title": "Variance and how it adds",
                    "body": (
                        "The variance measures spread around the mean, and the standard deviation √Var(X) is in the units of X:"
                        "\n\n"
                        "    Var(X) = E[(X − μ)²] = Σ (x − μ)² p(x),   with μ = E[X]"
                        "\n\n"
                        "Two rules cover most calculations. Shifting and scaling: Var(aX + b) = a² Var(X), so adding a constant does not change the spread and doubling a variable quadruples its variance. Sums: for independent variables Var(X + Y) = Var(X) + Var(Y); in general a covariance term 2 Cov(X, Y) is added."
                        "\n\n"
                        "For one die Var(X) = 35/12 ≈ 2.9167, and the sum of two independent dice has variance 35/6 ≈ 5.8333, which Step 5 of the build confirms from the pmf. A binomial count is a sum of n independent indicators, each with variance p(1 − p), so its variance is np(1 − p)."
                        "\n\n"
                        "The shortcut Var(X) = E[X²] − μ² is algebraically equal to the definition, but in floating-point arithmetic it subtracts two large, nearly equal numbers when the mean is large compared with the spread. For two equally likely values 10⁹ and 10⁹ + 1 the shortcut returns 0 instead of 0.25. The build's variance function uses the definition, and its test case with those two values catches the shortcut."
                    ),
                },
                {
                    "title": "Realised values and expected values",
                    "body": (
                        "A realised value is one draw from the distribution; the expected value is a property of the distribution. Treating one as the other ignores sampling variability. Step 5 of the build draws ten sums of two dice: their average is 8.6, not 7, and nothing is wrong with the dice."
                        "\n\n"
                        "How far an average of realisations typically falls from the mean is measured by its standard deviation. For n independent realisations with standard deviation σ,"
                        "\n\n"
                        "    sd(average) = σ / √n"
                        "\n\n"
                        "so averaging four times as many realisations halves the typical error, and the code below confirms the formula for evenings of 20 bets. This is why a count or an average should be reported with a measure of its variability, and why a realised value should be compared with the spread of the distribution, not just its mean: a day with 12 orders when 10 are expected is unremarkable if the standard deviation is 3, and alarming if it is 0.5."
                        "\n\n"
                        "When the realisations are dependent, such as sales on consecutive days, σ/√n is too optimistic, as the lessons on independence and on simulation show."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: failed deliveries per day",
                "body": (
                    "A courier records the number of failed deliveries per day, X, over a long period and finds P(X = 0) = 0.50, P(X = 1) = 0.30, P(X = 2) = 0.15 and P(X = 3) = 0.05."
                    "\n\n"
                    "The expected value is E[X] = 0 × 0.50 + 1 × 0.30 + 2 × 0.15 + 3 × 0.05 = 0.30 + 0.30 + 0.15 = 0.75 failures per day. The variance, from the definition, is"
                    "\n\n"
                    "    Var(X) = 0.50 × 0.75² + 0.30 × 0.25² + 0.15 × 1.25² + 0.05 × 2.25² = 0.28125 + 0.01875 + 0.234375 + 0.253125 = 0.7875"
                    "\n\n"
                    "so the standard deviation is √0.7875 ≈ 0.8874. As a check, E[X²] = 0.30 + 0.60 + 0.45 = 1.35, and 1.35 − 0.75² = 0.7875."
                    "\n\n"
                    "Over a 20-day month, linearity gives an expected total of 20 × 0.75 = 15 failures, whatever the dependence between days. If the days are independent, the variance of the total is 20 × 0.7875 = 15.75 and its standard deviation √15.75 ≈ 3.97, so a month with 19 failures is about one standard deviation above expectation: an ordinary month, not a crisis. If bad weather makes failures cluster on consecutive days, the expected total is still 15, but the standard deviation of the total is larger, and a month with 19 failures is even less remarkable."
                ),
            },
            "code": {
                "title": "A bet as a random variable: expected value, variance and realised evenings",
                "source": _CODE_RANDOM_VARIABLES,
                "explanation": "Net winnings are −3 with probability 7/9 and 7 with probability 2/9, so E[W] = −7/9 ≈ −0.7778 per game and sd(W) ≈ 4.1574. Evenings of 20 games vary a lot: the first five average 0.0, −2.0, −0.5, 1.0 and −0.5 per game, and 13.6% of 10,000 evenings end in profit. The standard deviation of an evening's average, 0.9363, matches σ/√20 = 0.9296, and the simulated mean total of −15.50 matches 20 E[W] = −15.56.",
            },
            "practice": [
                "In Step 5 of the build notebook, build the pmf of the larger of two dice with event_probability, compute its mean and variance with expectation and variance, and check both by simulation.",
                "Use indicator variables and linearity to find the expected number of sixes in 30 rolls of a die and the expected number of different faces seen in 6 rolls.",
                "Show with the failed-deliveries distribution that Var(2X) = 4 Var(X), while the total of two independent days has variance 2 Var(X).",
                "Pick a daily count from your own work, report its mean and standard deviation, and say how surprised you would be by a day 2 standard deviations above the mean.",
            ],
            "build_step": 5,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "Discrete distributions",
            "definition": "Discrete distributions such as the binomial and Poisson assign probability mass to countable outcomes.",
            "application": "The binomial describes successes in fixed trials, while the Poisson describes counts in an interval under a rate assumption.",
            "pitfall": "Using a Poisson model when the variance greatly exceeds the mean ignores overdispersion.",
            "objectives": [
                "Derive the binomial pmf from independent trials and the Poisson pmf as its limit, and implement both, the Poisson in log space, as binomial_pmf and poisson_pmf do in Step 3 of the build.",
                "Choose between a binomial and a Poisson model from the way the data arise, and compute probabilities, means and variances for each.",
                "Detect overdispersion with the ratio of variance to mean, and explain why a Poisson model then understates extreme counts.",
            ],
            "sections": [
                {
                    "title": "Bernoulli trials and the binomial",
                    "body": (
                        "A Bernoulli trial has two outcomes, success with probability p and failure with probability 1 − p, and its indicator has mean p and variance p(1 − p). The binomial distribution counts the successes X in n trials under three assumptions: the number of trials n is fixed in advance, the trials are independent, and every trial has the same p."
                        "\n\n"
                        "Any particular sequence with k successes has probability p^k (1 − p)^(n − k) by the multiplication rule, and there are C(n, k) = n! / (k! (n − k)!) such sequences, so"
                        "\n\n"
                        "    P(X = k) = C(n, k) p^k (1 − p)^(n − k),   k = 0, 1, …, n"
                        "\n\n"
                        "Because X is a sum of n independent indicators, E[X] = np and Var(X) = np(1 − p). For 20 customers who each accept an offer with probability 0.15, the expected number of acceptances is 3 and the variance 2.55."
                        "\n\n"
                        "The assumptions fail in recognisable ways. When customers influence each other, through a shared social feed for example, the trials are not independent. When p itself varies from one group of trials to the next, such as a conversion rate that changes from day to day, counts on different days are more spread out than one binomial allows. When n is not fixed, such as the number of visitors on a day, a Poisson model is often the better starting point."
                    ),
                },
                {
                    "title": "The Poisson distribution",
                    "body": (
                        "The Poisson distribution counts events in a fixed interval of time or space when they occur independently of each other at a constant average rate: visitors per hour, typing errors per page, calls per minute. Its single parameter λ is the expected count, and"
                        "\n\n"
                        "    P(X = k) = e^(−λ) λ^k / k!,   k = 0, 1, 2, …"
                        "\n\n"
                        "It arises as a limit of the binomial. Split the interval into n tiny pieces, each containing an event with probability p = λ/n. As n grows with λ fixed, the binomial pmf C(n, k)(λ/n)^k (1 − λ/n)^(n − k) tends to the Poisson pmf, because (1 − λ/n)^n tends to e^(−λ). In practice a binomial with large n and small p is well approximated by a Poisson with λ = np: Step 3 of the build finds P(X = 3) = 0.22438 for 1,000 trials with p = 0.003 and 0.22404 for Poisson(3)."
                        "\n\n"
                        "The mean and the variance of a Poisson variable are both λ. Sums of independent Poisson counts are Poisson with the rates added, so the visitors in two independent hours with rates 3 and 5 follow Poisson(8)."
                    ),
                },
                {
                    "title": "Overdispersion",
                    "body": (
                        "Equal mean and variance is a strong prediction, and real counts often break it. The usual cause is that the rate itself varies: busy and quiet days, active and casual users, large and small stores. Each day may be Poisson given its own rate, but a mixture of Poisson distributions with different rates has a variance larger than its mean. Clustering has the same effect: if events arrive in bursts, such as several orders from one office, counts per hour vary more than independent arrivals allow."
                        "\n\n"
                        "The dispersion index, the sample variance divided by the sample mean, is a quick check: it is close to 1 for Poisson counts and well above 1 for overdispersed ones. In the code below, counts with a steady rate of 3 have an index of 1.00. Counts whose daily rate varies around the same average have an index of 3.03, and days with 9 or more events make up 0.0645 of them, against the 0.0037 that a Poisson model with the same mean predicts, about 17 times as many."
                        "\n\n"
                        "A Poisson model of such counts understates the chance of extreme days and makes the standard errors of rates too small. The negative binomial distribution, which arises from a Poisson whose rate follows a gamma distribution, is the standard alternative."
                    ),
                },
                {
                    "title": "Computing probabilities safely",
                    "body": (
                        "Direct formulas break for large counts. A float such as 120.0 to the power 150 exceeds the largest representable number, about 1.8 × 10^308, and raises an OverflowError, while e^(−λ) for λ = 1,000 underflows to 0. The binomial has the same weakness: Python's integers make C(n, k) exact, but near k = n/2 that integer no longer fits in a float once n reaches about 1,030, and multiplying it by p^k raises an OverflowError. Working with logarithms avoids all three:"
                        "\n\n"
                        "    log P(X = k) = k log λ − λ − log k!"
                        "\n\n"
                        "where math.lgamma(k + 1) returns log k! without computing k!, and log C(n, k) = lgamma(n + 1) − lgamma(k + 1) − lgamma(n − k + 1) does the same for the binomial. Exponentiating at the end gives P(X = 150) = 0.001011 for λ = 120."
                        "\n\n"
                        "Tail probabilities need care too. P(X ≥ 8) is best computed as 1 − P(X ≤ 7), a sum over a few small values, or with a library function such as scipy.stats.poisson.sf, which computes the upper tail directly. Subtraction cannot measure a tiny tail. The integration section of the build sums a table of Poisson(250) probabilities up to 600 visitors, and 1 minus that sum is 9.7 × 10⁻¹⁴, which is pure rounding error; scipy.stats.poisson.sf(600, 250) gives the true probability, about 8.7 × 10⁻⁷⁹."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: calls per ten minutes and accepted offers",
                "body": (
                    "A help desk receives on average 4 calls every 10 minutes, at random and independently of each other. Modelling the count X in a 10-minute window as Poisson(4):"
                    "\n\n"
                    "- P(X = 0) = e^(−4) ≈ 0.0183, so about one window in 55 is silent;"
                    "\n"
                    "- P(X ≤ 2) = e^(−4)(1 + 4 + 8) ≈ 0.2381;"
                    "\n"
                    "- P(X ≥ 8) = 1 − P(X ≤ 7) ≈ 0.0511, so if two agents can handle 7 calls per window, about one window in 20 overflows."
                    "\n\n"
                    "Now 20 customers who each accept an offer with probability 0.15, independently. The number of acceptances Y is Binomial(20, 0.15), with mean 3 and variance 20 × 0.15 × 0.85 = 2.55. The probability of exactly 3 acceptances is C(20, 3) × 0.15³ × 0.85¹⁷ = 1,140 × 0.003375 × 0.0631 ≈ 0.2428, the probability of none is 0.85²⁰ ≈ 0.0388, and the probability of 5 or more is 0.1702."
                    "\n\n"
                    "Both models share a warning. If calls arrive in bursts after an outage, or customers in the same household decide together, the variance exceeds the model's and the tail probabilities above are too small."
                ),
            },
            "code": {
                "title": "Binomial and Poisson pmfs, checked, and a test for overdispersion",
                "source": _CODE_DISCRETE,
                "explanation": "The hand-written binomial pmf matches scipy.stats to five decimals (0.04956, 0.22438 and 0.05033), and Poisson(3) is close: 0.04979, 0.22404 and 0.05041. The log-space Poisson returns 0.001011 for k = 150 and λ = 120 without overflowing. Counts with a steady rate have variance/mean 1.00 and match the Poisson tail, 0.0040 against 0.0037; counts whose rate varies have variance/mean 3.03 and about 17 times the predicted share of days with 9 or more events, 0.0645.",
            },
            "practice": [
                "In Step 3 of the build notebook, use binomial_pmf and poisson_pmf to find the largest difference between Binomial(100, 0.03) and Poisson(3) over k = 0 to 15, then repeat for Binomial(10, 0.3). When is the approximation good?",
                "Compute P(X ≥ 8) for Poisson(4) in two ways, by summing the pmf from 8 to 60 and as 1 minus the sum up to 7, and explain which is safer for P(X ≥ 30).",
                "Run dispersion_index from Exercise 3 of the build notebook on a count column of your own, such as orders per day, and decide whether a Poisson model is reasonable.",
                "Argue whether the number of defective items in a batch of 50, and the number of flaws in 50 m² of fabric, is better modelled as binomial or Poisson.",
            ],
            "build_step": 3,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Continuous distributions",
            "definition": "Continuous distributions assign probability through densities, so intervals rather than single points carry probability.",
            "application": "The normal, exponential and gamma distributions model different shapes of continuous variation.",
            "pitfall": "Reading a density value as a probability is a unit error; density is probability per unit of x.",
            "objectives": [
                "Compute interval probabilities from a density or a CDF, and explain why a density can exceed 1 and changes with the unit of measurement.",
                "Use the normal, exponential and gamma distributions for the shapes they describe, with their means and variances and the memoryless property of the exponential.",
                "Sample from a continuous distribution with the inverse CDF, as exponential_inverse_cdf does in Step 4 of the build, and check the sample against the exact CDF.",
            ],
            "sections": [
                {
                    "title": "Densities and probabilities",
                    "body": (
                        "A continuous random variable, such as a waiting time or a height, can take any value in an interval, and every single value has probability 0. Probability is spread along the line by a density f(x) ≥ 0, and the probability of an interval is the area under the density:"
                        "\n\n"
                        "    P(a ≤ X ≤ b) = ∫ from a to b of f(x) dx = F(b) − F(a),   with a total area of 1"
                        "\n\n"
                        "The cumulative distribution function F(x) = P(X ≤ x) is the area to the left of x, and the density is its slope, f(x) = F′(x)."
                        "\n\n"
                        "A density is probability per unit of x, not a probability. Over a short interval of width h, P(x ≤ X ≤ x + h) ≈ f(x) × h, and only the product is a probability. Densities can therefore exceed 1: waits with a rate of 2 per minute have a density of 2 per minute at 0, and Step 4 of the build checks that the probability of a wait below 0.01 minutes is 1 − e^(−0.02) ≈ 0.0198, close to 2 × 0.01. Change the unit and the density changes with it: a rate of 12 tickets per hour gives a density at 0 of 12 per hour, or 0.2 per minute, while every probability stays the same."
                    ),
                },
                {
                    "title": "Three standard shapes",
                    "body": (
                        "- Normal, N(μ, σ²): symmetric and bell-shaped, with density (1 / (σ√(2π))) exp(−(x − μ)² / (2σ²)). About 68% of the probability lies within one standard deviation of the mean, 95% within two and 99.7% within three. It describes measurement error and, through the central limit theorem, sums and averages of many small independent effects."
                        "\n"
                        "- Exponential, with rate λ: density λe^(−λx) for x ≥ 0, with mean 1/λ and standard deviation 1/λ. It describes waiting times between the events of a Poisson process. It is the only continuous distribution without memory: P(X > s + t | X > s) = P(X > t), so a component with an exponential lifetime that has survived 1,000 hours is as good as new."
                        "\n"
                        "- Gamma, with shape k and scale θ: mean kθ and variance kθ². For a whole number k it is the waiting time until the k-th event of a Poisson process, a sum of k independent exponentials. The code below checks that the wait for the third ticket, at one ticket per 5 minutes on average, has mean 15 minutes and variance 75."
                        "\n\n"
                        "Other shapes build on these: the log-normal for positive quantities whose logarithm is roughly normal, such as many prices, and the uniform for a value equally likely anywhere in an interval."
                    ),
                },
                {
                    "title": "Sampling with the inverse CDF",
                    "body": (
                        "Simulations start from uniform random numbers U between 0 and 1, and the inverse CDF turns them into any distribution. If F is continuous and increasing, then X = F⁻¹(U) has CDF F, because"
                        "\n\n"
                        "    P(F⁻¹(U) ≤ x) = P(U ≤ F(x)) = F(x)"
                        "\n\n"
                        "For the exponential, solving u = 1 − e^(−λx) for x gives F⁻¹(u) = −log(1 − u)/λ, which is what exponential_inverse_cdf computes in Step 4 of the build. Using log1p(−u) instead of log(1 − u) keeps accuracy when u is small. The same idea works for discrete variables, by cutting [0, 1) into pieces of lengths p_1, p_2, …, and for any distribution whose quantile function you can evaluate, such as scipy.stats.norm.ppf for the normal."
                        "\n\n"
                        "The method is exact, not an approximation, which makes it easy to test: the empirical CDF of the sample should approach F. The largest vertical gap between the two is the Kolmogorov–Smirnov distance, 0.0017 for the 100,000 exponential waits drawn in the build. Libraries use faster special-purpose methods for some distributions, but the inverse CDF is the method to reach for when you need a sampler for a distribution you have just written down."
                    ),
                },
                {
                    "title": "Quantiles and the shape of the tail",
                    "body": (
                        "The quantile function F⁻¹ answers questions such as 'which wait is exceeded only 5% of the time?'. For an exponential wait with mean 5 minutes, the median is 5 log 2 ≈ 3.47 minutes, below the mean, and the 95th percentile is 5 log 20 ≈ 14.98 minutes. A mean above the median is the mark of a long right tail: a few very long waits pull the mean up."
                        "\n\n"
                        "The tail often decides which distribution to use. A normal tail falls off so fast that values more than 4 standard deviations from the mean are vanishingly rare; an exponential tail falls off more slowly; and heavy-tailed distributions, such as the Pareto distribution used for some incomes and file sizes, put so much probability far out that the variance, or even the mean, may not exist."
                        "\n\n"
                        "Fitting a normal distribution to waiting times or incomes because it matches their mean and standard deviation can badly misjudge the tail. Compare quantiles, not only means: plot the sample's quantiles against the model's, or compare a few tail probabilities directly, as the code below does for gaps longer than 10 minutes."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how long does a component last?",
                "body": (
                    "A component's lifetime is exponential with a mean of 1,000 hours, so its rate is λ = 0.001 per hour and P(lifetime > t) = e^(−t/1000)."
                    "\n\n"
                    "- The probability that it fails within the first 100 hours is 1 − e^(−0.1) ≈ 0.0952."
                    "\n"
                    "- The probability that it survives 2,000 hours is e^(−2) ≈ 0.1353."
                    "\n"
                    "- The median lifetime solves e^(−t/1000) = 0.5, so t = 1,000 × log 2 ≈ 693.1 hours: half the components fail well before the mean of 1,000 hours."
                    "\n"
                    "- A component that has survived 1,000 hours survives another 1,000 with probability e^(−2)/e^(−1) = e^(−1) ≈ 0.3679, exactly the chance that a new one survives 1,000 hours."
                    "\n\n"
                    "The density at 0 is 0.001 per hour, which is the same as 8.76 per year: the number depends on the unit, while the probability of failing in the first hour, 1 − e^(−0.001) ≈ 0.001000, does not."
                    "\n\n"
                    "The memoryless property is a strong claim. Parts that wear out become more likely to fail as they age, and a gamma or Weibull lifetime describes them better; the exponential suits failures caused by outside shocks rather than by ageing."
                ),
            },
            "code": {
                "title": "Exponential gaps by the inverse CDF, a gamma wait and interval probabilities",
                "source": _CODE_CONTINUOUS,
                "explanation": "200,000 gaps drawn with the inverse CDF have mean 5.009 minutes and median 3.470, against exact values of 5 and 3.466. The simulated P(gap > 10 min) is 0.1360 against e^(−2) = 0.1353, and P(4 ≤ gap ≤ 6) is 0.1481, matching the exact value. Sums of three gaps, gamma waits, have mean 14.998 and variance 75.60 against 15 and 75. For heights distributed N(170, 8²), the density at 170 is only 0.0499 per cm, yet the interval from 165 to 175 holds probability 0.4680.",
            },
            "practice": [
                "In Step 4 of the build notebook, use exponential_inverse_cdf to draw 100,000 waits with rate 0.2 per minute and estimate P(3 ≤ wait ≤ 7). Compare the estimate with F(7) − F(3).",
                "Write the inverse CDF of the uniform distribution on [a, b] and of the distribution with F(x) = x² on [0, 1], and check each sampler's mean against the exact mean.",
                "For waits with a mean of 5 minutes, find the wait exceeded only 1% of the time. Then show that the density at 0 changes by a factor of 60 when you measure in seconds, while that probability does not.",
                "Explain to a colleague why a density of 1.8 at some value of x is not an error, using an interval of width 0.01.",
            ],
            "build_step": 4,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "The normal distribution and the central limit theorem",
            "definition": "The central limit theorem says that sums or means of many independent terms tend toward a normal shape under suitable conditions.",
            "application": "It justifies normal approximations for sample means in large samples, not for the raw population.",
            "pitfall": "The theorem does not make the underlying data normal, and it does not rescue dependent observations.",
            "objectives": [
                "Standardise a normal variable, compute normal probabilities with its CDF, and use the 68–95–99.7 rule.",
                "State the central limit theorem with its conditions and use σ/√n to approximate probabilities for sample means, as standardise does in Step 7 of the build.",
                "Predict when the normal approximation is poor, from skewness, heavy tails or dependence, and check it by simulation.",
            ],
            "sections": [
                {
                    "title": "The normal distribution",
                    "body": (
                        "The normal distribution N(μ, σ²) has the density"
                        "\n\n"
                        "    f(x) = (1 / (σ√(2π))) × exp(−(x − μ)² / (2σ²))"
                        "\n\n"
                        "a symmetric bell centred at μ whose width is set by σ. Every normal variable is a shifted and rescaled standard normal: Z = (X − μ)/σ has mean 0 and standard deviation 1, so all normal probabilities come from one CDF, written Φ. P(|Z| ≤ 1) ≈ 0.6827, P(|Z| ≤ 2) ≈ 0.9545 and P(|Z| ≤ 3) ≈ 0.9973, the 68–95–99.7 rule; and P(|Z| ≤ 1.96) ≈ 0.95, the source of the 1.96 in 95% intervals."
                        "\n\n"
                        "Φ has no formula in elementary functions, but it can be written with the error function, Φ(z) = (1 + erf(z/√2))/2, which Exercise 2 of the build implements with math.erf."
                        "\n\n"
                        "Sums of independent normal variables are normal, with their means and variances added. Many measured quantities are roughly normal, but many important ones are not: incomes, waiting times and counts of rare events are skewed. The normal distribution is everywhere in statistics not because data are normal, but because of the theorem in the next section."
                    ),
                },
                {
                    "title": "The central limit theorem",
                    "body": (
                        "Let X_1, …, X_n be independent draws from a distribution with mean μ and finite standard deviation σ, and let X̄ be their average. Then X̄ has mean μ and standard deviation σ/√n exactly, by the rules for expectations and variances of sums. The central limit theorem adds the shape: as n grows,"
                        "\n\n"
                        "    Z = (X̄ − μ) / (σ/√n)   has a distribution that approaches N(0, 1)"
                        "\n\n"
                        "whatever the shape of the distribution of the individual draws. The same holds for the sum, with mean nμ and standard deviation σ√n."
                        "\n\n"
                        "This is why a sample mean comes with a normal-based interval, X̄ ± 1.96 σ/√n, even when the data are skewed, and why binomial and Poisson distributions look normal when their means are large."
                        "\n\n"
                        "Note what the theorem is about: the distribution of the average over repeated samples, not the data. A sample of 10,000 skewed incomes is still skewed; it is the mean of such samples that is nearly normal. And the theorem is a statement about a limit, which says nothing about any particular n. Whether n = 30 or n = 3,000 is enough depends on the data, as the next section shows."
                    ),
                },
                {
                    "title": "How large must n be?",
                    "body": (
                        "Skewness, the average cubed standardised deviation, measures lopsidedness, and it controls how fast the normal approximation improves. For independent draws, the skewness of the average is the skewness of one draw divided by √n. A symmetric distribution, such as the uniform, gives nearly normal averages by n = 5; the exponential, with skewness 2, still has skewness 2/√30 ≈ 0.37 at n = 30."
                        "\n\n"
                        "The tails show it most clearly. Step 7 of the build averages exponential draws and counts how often Z falls beyond ±1.645, where a normal distribution puts 5% on each side. With n = 5 the split is 6.44% above and 1.19% below; with n = 30, 5.87% and 3.76%; with n = 200, 5.59% and 4.79%. Once n is moderate, a two-sided probability is more accurate than either tail alone, because the excess on one side partly offsets the shortfall on the other: at n = 30 the two tails together hold 9.63% against the nominal 10%, an error of 0.37 percentage points, while the single tails are off by 0.87 and 1.24. For a one-sided question, such as whether an average exceeds a target, skewness matters most."
                        "\n\n"
                        "So 'n ≥ 30' is a rule of thumb, not a theorem. For roughly symmetric data it is generous; for strongly skewed data, such as revenue per customer with a few very large buyers, it can be far too small, and a simulation is a better guide than the rule."
                    ),
                },
                {
                    "title": "When the theorem does not help",
                    "body": (
                        "Three situations break the normal approximation often enough to watch for."
                        "\n\n"
                        "- Infinite variance. The Cauchy distribution has tails so heavy that its mean and variance do not exist, and the average of n Cauchy draws has the same distribution as a single draw. Step 7 of the build finds an interquartile range of 2.008 for single draws and 2.075 for averages of 10,000. Data with very heavy tails, such as some insurance losses, can behave in a similar way over the sample sizes you can afford."
                        "\n"
                        "- Dependence. For dependent observations the average may still become normal, but its standard deviation is not σ/√n. In the shop model of the build, a normal approximation that uses the standard deviation computed as if the 30 days of a month were independent gives P(month below £4,000) = 0.0369, while the simulation gives 0.0845."
                        "\n"
                        "- Small samples from skewed data, as in the previous section."
                        "\n\n"
                        "The theorem also never changes the data themselves. It justifies a normal approximation for an average, not for individual values: a normal model of single order values, incomes or waiting times can be badly wrong even when the averages of those quantities are well behaved."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the average of 50 dice",
                "body": (
                    "Roll a fair die 50 times. One roll has mean 3.5 and standard deviation √(35/12) ≈ 1.7078, so the average of 50 rolls has mean 3.5 and standard deviation 1.7078/√50 ≈ 0.2415. What is the probability that the average is at least 4?"
                    "\n\n"
                    "The normal approximation gives z = (4 − 3.5)/0.2415 ≈ 2.070 and P(Z ≥ 2.070) ≈ 0.0192."
                    "\n\n"
                    "The exact answer is available too. The distribution of the sum of 50 dice can be computed by convolving the pmf of one die with itself 50 times, and the probability that the sum is at least 200, an average of at least 4, is 0.0211."
                    "\n\n"
                    "A continuity correction improves the approximation. The sum takes only whole-number values, so 'at least 200' is the same event as 'above 199.5'. The sum has mean 175 and standard deviation √(50 × 35/12) ≈ 12.0761, so z = (199.5 − 175)/12.0761 ≈ 2.029 and P(Z ≥ 2.029) ≈ 0.0212, within 0.0001 of the exact value."
                    "\n\n"
                    "A single die is far from normal: its distribution is flat on six values. Yet with n = 50 the approximation is good to about two decimal places, because a die is symmetric. The same n would be much less reassuring for exponential or income-like data."
                ),
            },
            "code": {
                "title": "Averages of skewed order values: how normal is normal enough?",
                "source": _CODE_CLT,
                "explanation": "Single exponential order values have skewness 1.908, and 13.61% exceed 80, twice the mean. Averages of 100 orders have standard deviation 3.966, matching σ/√n = 4.0, and skewness 0.206. The normal approximation is good near the centre, 0.1587 against a simulated 0.1547 for an average above 44, but it understates the tail: for an average above 48 it gives 0.0228, against 0.0265 simulated and 0.0279 exactly. The last lines print the 68–95–99.7 rule: 0.6827, 0.9545 and 0.9973.",
            },
            "practice": [
                "In Step 7 of the build notebook, apply skewness and standardise to averages of uniform draws instead of exponential ones, for n = 2, 5 and 30, and compare how fast the tail probabilities approach 5%.",
                "Use normal_cdf from Exercise 2 of the build notebook to approximate P(average of 50 dice ≥ 3.8), with and without a continuity correction.",
                "Order values average £40 with a standard deviation of £40. How many orders must be averaged before the half-width of the normal-based 95% interval, 1.96 σ/√n, is below £2?",
                "Name one quantity in your work for which a normal model of individual values would be wrong but a normal approximation for its monthly average is reasonable, and one for which even the average is doubtful.",
            ],
            "build_step": 7,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Simulating probability",
            "definition": "Simulation approximates a probability distribution by repeatedly generating random outcomes.",
            "application": "A simulation with a fixed seed can check an analytic calculation and expose mistakes in the derivation.",
            "pitfall": "Reporting a simulation without its seed, sample size or code makes the result unreproducible.",
            "objectives": [
                "Design a Monte Carlo simulation that answers a probability question and report its estimate with a standard error, as monte_carlo_estimate does in Step 6 of the build.",
                "Plan the number of runs from a target standard error with the 1/√n law, and recognise when an estimate of 0 with a standard error of 0 hides a rare event.",
                "Make a simulation reproducible and use it to check an analytic calculation, judging any disagreement in standard errors.",
            ],
            "sections": [
                {
                    "title": "The Monte Carlo recipe",
                    "body": (
                        "A Monte Carlo simulation answers a probability question by imitating the random process many times. Four steps cover most uses:"
                        "\n\n"
                        "1. Write the model: what is random, with which distributions, and how the quantity of interest is computed from the random inputs."
                        "\n"
                        "2. Generate the random inputs from a seeded generator, such as numpy.random.default_rng(seed), and transform uniform numbers into the distributions you need."
                        "\n"
                        "3. Repeat n independent times, recording the quantity each time: an indicator for a probability, a value for an expectation."
                        "\n"
                        "4. Summarise with the average and its standard error, and look at the whole distribution of results, not only the average."
                        "\n\n"
                        "Simulation is valuable where exact calculation is hard, such as the probability that a month's revenue falls below a target when demand, conversion and order values are all random and days are linked, as in the integration section of the build. It is just as valuable where exact calculation is easy, as an independent check. Two methods that agree are both probably right; when they disagree, one of them contains a mistake, and the simulation usually makes it easier to find."
                    ),
                },
                {
                    "title": "Standard errors and the number of runs",
                    "body": (
                        "The average of n independent simulated values Y_1, …, Y_n estimates their mean with the standard error"
                        "\n\n"
                        "    SE = s / √n,   where s is the sample standard deviation of the Y_i"
                        "\n\n"
                        "and an approximate 95% interval is the average ± 1.96 SE. For a probability, Y_i is an indicator and s ≈ √(p̂(1 − p̂)), so with p̂ = 0.5 and n = 10,000 the standard error is 0.005."
                        "\n\n"
                        "The √n is the central fact of Monte Carlo work: four times as many runs halve the error, and each extra correct decimal digit costs a hundred times more runs. Solving SE = s/√n for n gives the number of runs needed for a target precision, n = (s/target)², which samples_needed computes in Step 6 of the build: 1,389 runs for a standard error of 0.01 on a probability near 1/6, 138,889 for 0.001 and 13,888,889 for 0.0001."
                        "\n\n"
                        "Rare events need special care. If an event with probability 0.000125 never happens in 1,000 runs, the estimate is 0 and the formula gives a standard error of 0, which is not certainty. A rough 95% upper bound when an event has not been seen in n runs is 3/n. To estimate a rare probability p with a relative error of 10%, you need to see the event about 100 times, so about 100/p runs."
                    ),
                },
                {
                    "title": "Checking an analysis",
                    "body": (
                        "A simulation turns a derivation into a test. Compute the answer analytically, simulate the same model, and express the difference in standard errors. A difference within about 2 standard errors is what chance produces about 95% of the time; a difference of 5 or more almost certainly means a mistake in the derivation, in the simulation or in the model they share."
                        "\n\n"
                        "Do not over-read a single run. In the code below, the birthday probability is simulated with 1,000, 10,000 and 100,000 rooms. The 10,000-room estimate lands 2.30 standard errors below the exact 0.5073, a deviation that happens in about one run in fifty, while the other two are within 0.6 standard errors. Repeating with a fresh seed or a larger n separates bad luck from a bug."
                        "\n\n"
                        "A plausible wrong formula, by contrast, lands far away. Multiplying the 253 pairs among 23 people by 1/365 gives 0.6932, which no simulation reproduces: it adds the probabilities of overlapping events, the mistake the lesson on probability rules warns about."
                        "\n\n"
                        "Check the simulation itself too, by repeating it and counting how often its interval contains a known answer. Step 6 of the build does this and finds a coverage of 0.956 for nominal 95% intervals."
                    ),
                },
                {
                    "title": "Reproducible simulations",
                    "body": (
                        "A simulation result without its seed, its number of runs and its code cannot be checked or repeated. Three habits make simulations reproducible."
                        "\n\n"
                        "- Seed explicitly. Create a generator with numpy.random.default_rng(seed) and pass it, or a seed, to every function that draws random numbers, instead of relying on hidden global random state. The same seed then reproduces the same numbers exactly, and a different seed gives an independent check: the code below gets 0.4958 twice with seed 0 and 0.5116 with seed 1."
                        "\n"
                        "- Report the uncertainty. Give n and the standard error or interval with every estimate, so that a reader can tell 0.50 ± 0.03 from 0.50 ± 0.003."
                        "\n"
                        "- Keep the code and the versions. Random generators and library defaults can change between versions, so record the library versions next to the seed."
                        "\n\n"
                        "Two mistakes are worth naming. Trying seeds until one gives a pleasing answer turns a simulation into an anecdote; if a conclusion depends on the seed, report the spread over several seeds. And reusing the same seed for two parts of an analysis that should be independent, such as simulated training data and simulated test data, makes them share random numbers and can make results look better than they are."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: collecting six toys",
                "body": (
                    "Each cereal box contains one of 6 toys, all equally likely. How many boxes do you expect to buy to collect all 6?"
                    "\n\n"
                    "Exactly: once you have j different toys, each new box brings a new one with probability (6 − j)/6, so the wait for the next new toy has mean 6/(6 − j). Adding the six waits by linearity of expectation,"
                    "\n\n"
                    "    E[boxes] = 6/6 + 6/5 + 6/4 + 6/3 + 6/2 + 6/1 = 6 × (1 + 1/2 + … + 1/6) = 14.7"
                    "\n\n"
                    "By simulation with seed 10 and 10,000 runs, the average is 14.7709 boxes, the standard deviation of the number of boxes is 6.351, and the standard error of the average is 6.351/√10,000 ≈ 0.0635. The 95% interval [14.646, 14.895] contains 14.7, and the estimate is 1.12 standard errors above it: the two methods agree."
                    "\n\n"
                    "The simulation also answers questions that the formula does not: 15.40% of the runs needed more than 20 boxes. And it shows what precision costs: a standard error of 0.01 boxes would need about (6.351/0.01)² ≈ 403,000 runs, some 40 times as many as were used."
                ),
            },
            "code": {
                "title": "Checking the birthday problem by simulation, with standard errors and seeds",
                "source": _CODE_SIMULATION,
                "explanation": "The exact probability for 23 people is 0.5073. With 1,000, 10,000 and 100,000 simulated rooms the estimates are 0.4980 ± 0.0310, 0.4958 ± 0.0098 and 0.5070 ± 0.0031: the intervals shrink by about √10 each time, and the middle estimate lands 2.30 standard errors low, an unlucky but unremarkable draw. The buggy pairs formula gives 0.6932, far outside every interval. Seed 0 reproduces 0.4958 exactly, and seed 1 gives 0.5116.",
            },
            "practice": [
                "In Step 6 of the build notebook, use monte_carlo_estimate to estimate the probability that four uniform numbers add up to at most 1 (exactly 1/24), using samples_needed to choose n for a standard error of 0.001.",
                "Repeat the coverage check of Step 6 with 50 runs per estimate instead of 1,000, and explain why the coverage of the 95% interval falls below 0.95.",
                "Simulate the coupon collector for 10 toys with two different seeds, report each estimate with its standard error, and compare both with 10 × (1 + 1/2 + … + 1/10).",
                "Write the reproducibility note you would attach to a simulation result: seed, number of runs, standard error and library versions.",
            ],
            "build_step": 6,
        },
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "SciPy probability distributions", "url": "https://docs.scipy.org/doc/scipy/reference/stats.html"},
        {"title": "Seeing Theory (visual probability)", "url": "https://seeing-theory.brown.edu/"},
    ],
    "capstone": None,
    "notebook_title": "Probability by simulation",
    "from_scratch": {
        "title": "Build a probability simulator",
        "summary": (
            "You build a probability simulator with nothing but Python and NumPy: probabilities by counting outcomes, the complement rule and the law of large numbers, conditional probabilities and Bayes' theorem from a simulated population, the binomial and Poisson distributions, inverse-CDF samplers for continuous and discrete variables, expectations and variances, Monte Carlo estimates with standard errors, the central limit theorem, and a Markov chain with its stationary distribution. At the end the pieces model a month at an online shop, and the simulation is checked against an exact calculation."
            "\n\n"
            "Writing each piece and testing it against an exact answer is how probability becomes reliable intuition: you see a proportion settle while a count difference does not, a good test give mostly false alarms, a standard error of zero hide a rare event, and positive dependence make intervals too narrow. You need basic Python with NumPy arrays and the lessons on probability rules, conditional probability and random variables."
        ),
        "notebook": {
            "path": "probability-fundamentals/build_from_scratch.ipynb",
            "title": "Build it from scratch: a probability simulator",
            "description": "A guided NumPy notebook in eight steps with 20 functions to write, each checked against a hidden reference: counting and the law of large numbers, Bayes' theorem from a simulated population, binomial and Poisson pmfs, inverse-CDF samplers, expectation and variance, Monte Carlo standard errors, the central limit theorem and a Markov chain, ending with an online-shop model checked against its exact expected revenue.",
        },
        "estimated_minutes": 150,
        "steps": [
            {
                "title": "Sample spaces, probability rules and the law of large numbers",
                "goal": "Compute probabilities by counting equally likely outcomes, apply the addition and complement rules, and watch a running proportion settle down while the count difference does not.",
                "you_write": [
                    "event_probability(sample_space, event)",
                    "at_least_one(p, n)",
                    "running_proportion(hits)",
                ],
                "check": "P(red six or blue six) = 11/36 = 0.3056 by counting; the two dice bets win with probability 0.5177 and 0.4914 (0.5153 and 0.4895 in 100,000 simulated games); the proportion of sixes is 0.1000 after 10 rolls and 0.1668 after 100,000.",
            },
            {
                "title": "Conditional probability and Bayes' theorem from counts",
                "goal": "Estimate conditional probabilities by counting within a group of a simulated population, compute a screening test's posterior with Bayes' theorem, and watch conditioning on a collider create an association.",
                "you_write": [
                    "conditional_probability(a, b)",
                    "bayes_posterior(prior, sensitivity, specificity)",
                ],
                "check": "Among 200,000 simulated people, P(condition | positive) is 0.1516 by counting and 0.1538 by Bayes' theorem; among admitted applicants, P(portfolio | interview) is 0.299 against 1.000 without a strong interview.",
            },
            {
                "title": "Binomial and Poisson probability mass functions",
                "goal": "Implement both pmfs, the Poisson in log space so that large counts do not overflow, check them against SciPy, and measure overdispersion in counts whose rate varies.",
                "you_write": [
                    "binomial_pmf(k, n, p)",
                    "poisson_pmf(k, lam)",
                ],
                "check": "Both pmfs agree with scipy.stats to 8.3e-16 and 2.2e-16; Binomial(1000, 0.003) and Poisson(3) give 0.22438 and 0.22404 at k = 3; counts with a varying rate have variance/mean 2.45, and 0.0766 of their days have 8 or more events where a Poisson model predicts 0.0121.",
            },
            {
                "title": "Inverse-CDF sampling",
                "goal": "Turn uniform random numbers into exponential waiting times and samples from any tabulated discrete distribution, and check both against exact probabilities.",
                "you_write": [
                    "exponential_inverse_cdf(u, rate)",
                    "discrete_inverse_cdf(u, values, probs)",
                ],
                "check": "100,000 waits with rate 0.5 have mean 2.0041 and P(wait > 4) = 0.1357 against e^(−2) = 0.1353, a Kolmogorov–Smirnov distance of 0.0017; a discrete sample lands on 1, 2 and 3 in proportions 0.0991, 0.6012 and 0.2997.",
            },
            {
                "title": "Expectation and variance",
                "goal": "Compute the mean and variance of a discrete distribution from its pmf, and compare them with a simulation and with the binomial formulas.",
                "you_write": [
                    "expectation(values, probs)",
                    "variance(values, probs)",
                ],
                "check": "The sum of two dice has mean 7 and variance 5.8333 (simulated 6.9887 and 5.8797); the pmf of Binomial(20, 0.3) gives 6 and 4.2; the first ten simulated sums average 8.6.",
            },
            {
                "title": "Monte Carlo estimates with standard errors",
                "goal": "Estimate a probability by simulation with a standard error, check that the 95% interval covers the truth about 95% of the time, and plan the number of runs for a target precision.",
                "you_write": [
                    "monte_carlo_estimate(samples)",
                    "samples_needed(sd, target_se)",
                ],
                "check": "For P(U1 + U2 + U3 ≤ 1) = 1/6 the standard error halves with every fourfold increase in runs, from 0.0118 at 1,000 to 0.0015 at 64,000; 1,911 of 2,000 intervals (0.956) contain 1/6; a standard error of 0.001 needs 138,889 runs.",
            },
            {
                "title": "The central limit theorem",
                "goal": "Measure how fast averages of exponential draws become normal through their skewness and tail probabilities, and see averages of Cauchy draws fail to settle at all.",
                "you_write": [
                    "skewness(x)",
                    "standardise(means, mu, sigma, n)",
                ],
                "check": "The skewness of the averages falls from 2.087 at n = 1 to 0.893, 0.340 and 0.133 at n = 5, 30 and 200; at n = 30, 5.87% of z-scores exceed 1.645 and 3.76% fall below −1.645; the interquartile range of Cauchy averages stays between 2.008 and 2.075 up to n = 10,000.",
            },
            {
                "title": "A Markov chain and its stationary distribution",
                "goal": "Simulate a weather Markov chain with the discrete inverse CDF, solve for its stationary distribution, and measure how dependence inflates the standard error of a long-run proportion.",
                "you_write": [
                    "simulate_chain(P, start, uniforms)",
                    "stationary_distribution(P)",
                ],
                "check": "π = (0.4565, 0.2826, 0.2609) = (21, 13, 12)/46, and 100,001 simulated days give 0.4525, 0.2842 and 0.2633; the share of sunny days over 1,000-day runs varies with a standard deviation of 0.0254, 1.61 times the 0.0158 of the independent-data formula.",
            },
        ],
        "outcome": "A probability simulator written from scratch whose pieces, assembled into a model of a month at an online shop, estimate the expected monthly revenue at £5,717.16 ± £55.21 against an exact £5,717.34, and the probability of a month below £4,000 at 0.0845 ± 0.0122; on three fresh seeds the estimated mean stayed within 0.86 standard errors of the exact value.",
    },
}
