"""Course 22: Experimental Design.

Every lesson is a detailed dict (see ``datascience.academy.ml_courses`` for the
format) and the course has a ``from_scratch`` build. The code snippets below are
shown in the lessons and executed by the tests, so they must stay short, offline
and deterministic. Every dataset in them is simulated.
"""

from __future__ import annotations

_CODE_RANDOMISATION = '''import numpy as np

# Simulated shop: engaged customers both opt in more often and spend more.
rng = np.random.default_rng(7)
n, effect = 20_000, 1.0
engagement = rng.normal(0, 1, n)                     # never recorded
y0 = 50 + 8 * engagement + rng.normal(0, 10, n)      # spend without the feature
y1 = y0 + effect                                     # spend with it

def compare(treated):
    y = np.where(treated, y1, y0)
    return y[treated].mean() - y[~treated].mean()

opt_in = rng.random(n) < 1 / (1 + np.exp(-1.5 * engagement))
print(f"self-selected (opt-in) comparison: {compare(opt_in):.3f}")
print(f"engagement gap, opt-in vs not:     {engagement[opt_in].mean() - engagement[~opt_in].mean():.3f}")

u = rng.random(n)                                    # record these draws
randomised = np.zeros(n, dtype=bool)
randomised[np.argsort(u)[: n // 2]] = True
print(f"randomised comparison:             {compare(randomised):.3f}")
print(f"engagement gap, treated vs control: {engagement[randomised].mean() - engagement[~randomised].mean():.3f}")

estimates = []
for _ in range(500):
    t = np.zeros(n, dtype=bool)
    t[rng.permutation(n)[: n // 2]] = True
    estimates.append(compare(t))
print(f"500 re-randomisations: mean {np.mean(estimates):.3f}, sd {np.std(estimates):.3f}; true effect {effect}")
'''

_CODE_CONTROL_GROUPS = '''import numpy as np

# Simulated monthly spend. The launch month brings a seasonal rise of 4.0,
# and the business has grown by 3.0 since the same month last year.
rng = np.random.default_rng(3)
n, effect, season, growth = 6000, 2.0, 4.0, 3.0
usual = rng.normal(60, 12, n)
before = usual + rng.normal(0, 6, n)                        # last month
last_year = rng.normal(60 - growth, 12, n) + season + rng.normal(0, 6, n)
treat = np.zeros(n, dtype=bool)
treat[rng.permutation(n)[: n // 2]] = True
after = usual + season + effect * treat + rng.normal(0, 6, n)

def compare(a, b):
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return f"{d:6.3f}  (95% CI {d - 1.96 * se:6.3f} to {d + 1.96 * se:6.3f})"

print(f"true effect {effect}")
print("before-after on the treated:    ", compare(after[treat], before[treat]))
print("last year's cohort as control:  ", compare(after[treat], last_year))
print("concurrent randomised control:  ", compare(after[treat], after[~treat]))
'''

_CODE_BLOCKING = '''import numpy as np

# Simulated trial: 8 sites with very different baseline scores.
rng = np.random.default_rng(5)
sites, per_site, effect = 8, 40, 2.0
site = np.repeat(np.arange(sites), per_site)
site_level = rng.normal(0, 8, sites)

def blocked_estimate(y, t):
    d = [y[(site == s) & t].mean() - y[(site == s) & ~t].mean() for s in range(sites)]
    v = [y[(site == s) & t].var(ddof=1) / (per_site / 2) + y[(site == s) & ~t].var(ddof=1) / (per_site / 2) for s in range(sites)]
    return np.mean(d), np.sqrt(np.sum(v)) / sites

rows = {"complete": [], "blocked, by site": [], "blocked, ignoring site": []}
for _ in range(2000):
    y0 = 50 + site_level[site] + rng.normal(0, 6, site.size)
    t_c = np.zeros(site.size, dtype=bool); t_c[rng.permutation(site.size)[: site.size // 2]] = True
    t_b = np.concatenate([rng.permutation(per_site) < per_site // 2 for _ in range(sites)])
    for name, t in (("complete", t_c), ("blocked, ignoring site", t_b)):
        y = y0 + effect * t
        se = np.sqrt(y[t].var(ddof=1) / t.sum() + y[~t].var(ddof=1) / (~t).sum())
        rows[name].append((y[t].mean() - y[~t].mean(), se))
    rows["blocked, by site"].append(blocked_estimate(y0 + effect * t_b, t_b))
for name, r in rows.items():
    est, se = np.array(r).T
    print(f"{name:<24} sd of estimate {est.std():.3f}, mean SE {se.mean():.3f}, power {np.mean(np.abs(est / se) > 1.96):.3f}")
'''

_CODE_FACTORIAL = '''import numpy as np

# Simulated 2x2 test: algorithm (A) x message tone (B), conversion in percent.
truth = np.array([[5.0, 5.6],     # old algorithm: plain, friendly tone
                  [5.8, 5.4]])    # new algorithm: plain, friendly tone
rng = np.random.default_rng(4)
n = 100_000                       # visitors per cell
conv = rng.binomial(n, truth / 100) / n * 100
print("observed conversion (%):", conv.round(3).tolist())

main_a = ((conv[1, 0] - conv[0, 0]) + (conv[1, 1] - conv[0, 1])) / 2
main_b = ((conv[0, 1] - conv[0, 0]) + (conv[1, 1] - conv[1, 0])) / 2
inter = (conv[1, 1] - conv[1, 0]) - (conv[0, 1] - conv[0, 0])
var_cells = (conv * (100 - conv) / n).sum()       # sum of the four cell variances
print(f"main effect A {main_a:+.3f}, main effect B {main_b:+.3f}, interaction {inter:+.3f}")
print(f"SE main {np.sqrt(var_cells) / 2:.3f}, SE interaction {np.sqrt(var_cells):.3f}")
print(f"tone effect: old algorithm {conv[0, 1] - conv[0, 0]:+.3f}, new algorithm {conv[1, 1] - conv[1, 0]:+.3f}")

tone = int(truth[0, 1] > truth[0, 0])             # one factor at a time, no noise
algo = int(truth[1, tone] > truth[0, tone])
print(f"one factor at a time ends at {truth[algo, tone]}; best cell {truth.max()}")
'''

_CODE_POWER = '''import numpy as np
from scipy import stats

z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
def n_per_arm(delta, sd):                           # equal arms, alpha 0.05, power 0.8
    return int(np.ceil(z ** 2 * 2 * sd ** 2 / delta ** 2))

def power(delta, sd, n):
    return stats.norm.cdf(abs(delta) / (sd * np.sqrt(2 / n)) - stats.norm.ppf(0.975))

# Conversion 10% -> 12%: sd taken as the root of the average binomial variance
sd_conv = np.sqrt((0.10 * 0.90 + 0.12 * 0.88) / 2)
print(f"conversion 10% -> 12%: {n_per_arm(0.02, sd_conv)} per arm")

# Pilots of 30 per arm; the true standardised effect is 0.3
rng = np.random.default_rng(2)
true_d, pilots = 0.3, 20_000
est = rng.normal(true_d, np.sqrt(2 / 30), pilots)   # sampling distribution of the pilot estimate
promising = est[est > 0.4]                          # only "promising" pilots go ahead
d_plan = promising.mean()
n_plan = n_per_arm(d_plan, 1.0)
print(f"share of pilots that look promising: {promising.size / pilots:.3f}")
print(f"mean pilot estimate among them: {d_plan:.3f} (true {true_d})")
print(f"planned n per arm: {n_plan}; actual power at the true effect: {power(true_d, 1.0, n_plan):.3f}")
print(f"n per arm actually needed for 80%: {n_per_arm(true_d, 1.0)}")
'''

_CODE_ALLOCATION = '''import numpy as np
from scipy import stats

delta, sd, total = 2.0, 20.0, 3140
z = stats.norm.ppf(0.975)
print(f"{'n_t:n_c':<8}{'n_t':>6}{'n_c':>6}{'SE':>8}{'SE vs 1:1':>11}{'power':>8}")
for k in (1, 1.5, 2, 3):
    n_t, n_c = total * k / (1 + k), total / (1 + k)
    se = sd * np.sqrt(1 / n_t + 1 / n_c)
    power = stats.norm.cdf(delta / se - z) + stats.norm.cdf(-delta / se - z)
    print(f"{k:<8}{n_t:>6.0f}{n_c:>6.0f}{se:>8.4f}{se / (sd * np.sqrt(4 / total)):>11.4f}{power:>8.4f}")

# Units for 80% power at ratio k, each arm rounded up
zz = (z + stats.norm.ppf(0.8)) ** 2
for k in (1, 2, 3):
    n_c = zz * sd ** 2 * (1 + 1 / k) / delta ** 2
    print(f"ratio {k}: n_t {np.ceil(k * n_c):.0f} + n_c {np.ceil(n_c):.0f} = {np.ceil(k * n_c) + np.ceil(n_c):.0f}")

# Cost-optimal ratio: treated units cost 9 times as much as controls
c_t, c_c, budget = 9.0, 1.0, 30_000.0
for k in (1.0, np.sqrt(c_c / c_t)):
    n_c = budget / (c_t * k + c_c)
    print(f"ratio {k:.3f}: n_t {k * n_c:.0f}, n_c {n_c:.0f}, SE {sd * np.sqrt(1 / (k * n_c) + 1 / n_c):.4f}")
'''

_CODE_BLINDING = '''import numpy as np

# Simulated pain trial, scores 0-10 (lower is better). True drug effect: -0.5.
# Knowing they are treated lowers a participant's reported pain by 0.4;
# an assessor who knows the arm scores treated patients 0.3 lower.
rng = np.random.default_rng(11)
n, drug, expectation, assessor = 10_000, -0.5, -0.4, -0.3
treat = np.zeros(n, dtype=bool)
treat[rng.permutation(n)[: n // 2]] = True

designs = {"open label": (True, True),
           "assessor blinded": (True, False),
           "double blind (placebo)": (False, False)}
for name, (patient_knows, assessor_knows) in designs.items():
    pain = 6 + rng.normal(0, 2, n) + drug * treat
    if patient_knows:
        pain = pain + expectation * treat    # a placebo would give every patient the same expectation
    if assessor_knows:
        pain = pain + assessor * treat
    score = np.clip(np.round(pain), 0, 10)   # recorded on a 0-10 scale
    d = score[treat].mean() - score[~treat].mean()
    se = np.sqrt(score[treat].var(ddof=1) / treat.sum() + score[~treat].var(ddof=1) / (~treat).sum())
    print(f"{name:<24} estimated effect {d:+.3f} (95% CI {d - 1.96 * se:+.3f} to {d + 1.96 * se:+.3f})")
print(f"true drug effect {drug:+.1f}")
'''

_CODE_PREREGISTRATION = '''import numpy as np
from scipy import stats

# A/A experiments (no effect on anything) with five candidate outcome metrics.
rng = np.random.default_rng(8)
reps, n, metrics = 3000, 500, 5
for corr in (0.0, 0.5):
    best_p, primary_p = [], []
    for _ in range(reps):
        shared = rng.normal(size=(2 * n, 1))       # makes the metrics correlate
        y = np.sqrt(corr) * shared + np.sqrt(1 - corr) * rng.normal(size=(2 * n, metrics))
        diff = y[:n].mean(axis=0) - y[n:].mean(axis=0)
        se = np.sqrt(y[:n].var(axis=0, ddof=1) / n + y[n:].var(axis=0, ddof=1) / n)
        p = 2 * stats.norm.sf(np.abs(diff / se))
        primary_p.append(p[0])                     # the metric registered as primary
        best_p.append(p.min())                     # whichever metric "worked"
    print(f"correlation {corr}: false-positive rate with the registered primary "
          f"{np.mean(np.array(primary_p) < 0.05):.3f}, with the best of {metrics} {np.mean(np.array(best_p) < 0.05):.3f}")
print(f"independent metrics, theory: 1 - 0.95^{metrics} = {1 - 0.95 ** metrics:.3f}")
'''

_CODE_VALIDITY = '''import numpy as np
from scipy import stats

# Simulated retention experiment. The new onboarding has NO effect on spend,
# but it makes low-engagement customers more likely to stay to the end.
rng = np.random.default_rng(9)
n = 20_000
engagement = rng.normal(0, 1, n)
spend = 40 + 10 * engagement + rng.normal(0, 10, n)        # identical in both arms
treat = np.zeros(n, dtype=bool)
treat[rng.permutation(n)[: n // 2]] = True
p_stay = 1 / (1 + np.exp(-(1.0 + 1.2 * engagement)))       # control: engaged customers stay
p_stay[treat] = 1 / (1 + np.exp(-(1.5 + 0.4 * engagement[treat])))
stay = rng.random(n) < p_stay

for arm, mask in (("treated", treat), ("control", ~treat)):
    print(f"{arm}: {mask.sum()} assigned, {(mask & stay).sum()} measured, retention {stay[mask].mean():.3f}")
chi2 = stats.chi2_contingency([[(treat & stay).sum(), (treat & ~stay).sum()],
                               [(~treat & stay).sum(), (~treat & ~stay).sum()]])[1]
print(f"attrition differs between arms: chi-square p-value {chi2:.1e}")
yt, yc = spend[treat & stay], spend[~treat & stay]
d = yt.mean() - yc.mean()
se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
print(f"completers-only 'effect' on spend: {d:.3f} (95% CI {d - 1.96 * se:.3f} to {d + 1.96 * se:.3f}); true effect 0")
print(f"mean engagement of completers: treated {engagement[treat & stay].mean():.3f}, control {engagement[~treat & stay].mean():.3f}")
'''

_CODE_ANALYSIS_PLAN = '''import numpy as np
from scipy import stats

# A/A tests on simulated spend: pre-specified CUPED versus picking the best of four analyses.
rng = np.random.default_rng(10)
reps, n = 2000, 1000

def z_test(y, t):
    d = y[t].mean() - y[~t].mean()
    se = np.sqrt(y[t].var(ddof=1) / t.sum() + y[~t].var(ddof=1) / (~t).sum())
    return d, se, 2 * stats.norm.sf(abs(d / se))

planned, shopped, ses = [], [], []
for _ in range(reps):
    usual = rng.gamma(2.0, 15.0, n)
    x = usual + rng.normal(0, 10, n)                       # pre-period spend
    y = usual + rng.normal(0, 10, n)                       # spend during the test, no effect
    t = rng.permutation(n) < n // 2
    theta = np.cov(x, y)[0, 1] / x.var(ddof=1)
    y_cuped = y - theta * (x - x.mean())
    d, se, p = z_test(y_cuped, t)
    planned.append(p); ses.append((se, z_test(y, t)[1]))
    options = [y, y_cuped, np.log1p(y.clip(0)), np.minimum(y, np.quantile(y, 0.95))]
    shopped.append(min(z_test(v, t)[2] for v in options))
se_cuped, se_plain = np.mean(ses, axis=0)
print(f"pre-specified CUPED: false-positive rate {np.mean(np.array(planned) < 0.05):.3f}, mean SE {se_cuped:.3f} (plain {se_plain:.3f})")
print(f"best of 4 analyses:  false-positive rate {np.mean(np.array(shopped) < 0.05):.3f}")
'''

SPEC = {
    "number": 22,
    "id": "experimental-design",
    "title": "Experimental Design",
    "level": "Intermediate",
    "track": "Statistics",
    "description": (
        "Design experiments that support causal claims rather than descriptions: randomisation, control "
        "groups, blocking, factorial structure, power, allocation, blinding and pre-specified analysis. "
        "The course treats the design document as the primary artefact and the analysis as something "
        "written before the outcomes are seen."
    ),
    "prerequisites": [
        "Statistics Fundamentals or equivalent.",
        "Hypothesis Testing or equivalent.",
        "Comfort with sampling variability, confidence intervals and basic regression.",
    ],
    "prerequisite_courses": ["statistics-fundamentals", "hypothesis-testing"],
    "outcomes": [
        "Randomise units to treatment and control in a way that matches a stated estimand",
        "Choose a blocking or factorial structure that removes nuisance variation or answers several questions at once",
        "Size an experiment from a declared effect, alpha, power and expected attrition",
        "Write a pre-registration and analysis plan that fixes outcomes, exclusions and comparisons before collection",
    ],
    "lesson_topics": [
        # ── 1 Randomisation ───────────────────────────────────────────────
        {
            "title": "Randomisation",
            "definition": (
                "Randomisation assigns experimental units to conditions by chance, so treatment and control groups differ only by the realised random draw and unmeasured confounders are balanced in expectation."
            ),
            "application": (
                "Randomising at the customer level in an A/B test lets the difference in mean conversion estimate the average treatment effect for that population."
            ),
            "pitfall": (
                "Assigning by session when the treatment acts on customers lets its effect leak into control sessions and biases the estimate, while analysing sessions when customers were randomised understates the standard error."
            ),
            "objectives": [
                (
                    "Explain with potential outcomes why the difference between randomised group means is an unbiased estimate of the average treatment effect, and why a self-selected comparison is not."
                ),
                (
                    "Generate a complete randomisation from recorded uniform draws, as complete_assignment does in Step 1 of the build, and measure the balance it achieved with standardised mean differences."
                ),
                (
                    "Choose the unit of randomisation to match the unit the treatment acts on, and compute the design effect when an analysis uses a finer unit than the assignment."
                ),
            ],
            "sections": [
                {
                    "title": "Potential outcomes and why chance assignment works",
                    "body": (
                        "Give every unit i two potential outcomes: Y_i(1), the outcome if it is treated, and Y_i(0), the outcome if it is not. The average treatment effect over the N units is"
                        "\n\n"
                        "    τ = (1/N) Σ_i [Y_i(1) − Y_i(0)]"
                        "\n\n"
                        "and it can never be computed directly, because each unit reveals only one of its two outcomes."
                        "\n\n"
                        "Under complete randomisation every unit has the same probability n_t/N of being treated, whatever its potential outcomes. The treated group is therefore a simple random sample of the units' Y(1) values and the control group a simple random sample of their Y(0) values, so"
                        "\n\n"
                        "    E[ȳ_t] = (1/N) Σ_i Y_i(1),  E[ȳ_c] = (1/N) Σ_i Y_i(0),  E[ȳ_t − ȳ_c] = τ"
                        "\n\n"
                        "where ȳ_t and ȳ_c are the observed group means and the expectation is over all possible assignments."
                        "\n\n"
                        "When units choose their own treatment, the same difference becomes τ plus a selection term: the gap in Y(0) between those who chose the treatment and those who did not. Engaged customers opt into new features and also spend more without them, so the opt-in comparison credits the feature with their engagement. Randomisation removes the selection term by making assignment independent of everything about the unit, measured or not."
                    ),
                },
                {
                    "title": "Coins, shuffles and hashes",
                    "body": (
                        "Three mechanisms cover almost every experiment."
                        "\n\n"
                        "- Simple (Bernoulli) randomisation flips an independent coin for each unit. It needs no list of units in advance, but the arm sizes vary: with N units and probability p the treated count has standard deviation √(N p (1 − p)), about 7 for 200 units at p = 0.5."
                        "\n"
                        "- Complete randomisation shuffles a known list and treats the first n_t units, so the sizes are fixed. Sorting units by recorded uniform draws, as complete_assignment does in the build, is the same thing."
                        "\n"
                        "- Hash-based assignment, used by online platforms, hashes each user id with an experiment-specific salt and maps the hash to a number in [0, 1). The same user always gets the same arm, and a new salt gives an effectively independent split."
                        "\n\n"
                        "Whatever the mechanism, record the seed or salt and the resulting assignment before any outcome exists, so that anyone can reproduce and audit it. Avoid assignment that only looks random: alternating arms in order of arrival can be predicted and subverted by the people enrolling units, and rules such as odd versus even customer number can correlate with sign-up date or with how the numbers were issued. Chance assignment is valuable precisely because nobody, including the experimenter, can steer it."
                    ),
                },
                {
                    "title": "Choosing the unit of randomisation",
                    "body": (
                        "The unit of randomisation should be the unit on which the treatment acts. A price shown to a customer acts on the customer; a new store layout acts on everyone who shops in the store; a ranking change may act on a single search. Two different mismatches can occur, and they fail in different ways."
                        "\n\n"
                        "1. Assignment finer than the treatment's reach. If a customer-level change is re-randomised at every session, a customer treated once carries the effect into sessions labelled control. The comparison is contaminated and biased towards zero; in Step 5 of the build a true effect of 0.3 is estimated at 0.116, and more data do not help."
                        "\n"
                        "2. Analysis finer than the assignment. If customers are randomised but sessions are analysed as independent observations, the estimate is fine but its standard error is too small, because a customer's sessions resemble each other."
                        "\n\n"
                        "For clusters of m units with intra-cluster correlation ρ, the variance of a mean is inflated by the design effect"
                        "\n\n"
                        "    DEFF = 1 + (m − 1) ρ"
                        "\n\n"
                        "relative to m independent units. Analyse at the unit that was randomised, for example by averaging each customer's sessions, and the design effect is handled automatically."
                    ),
                },
                {
                    "title": "Checking a randomisation",
                    "body": (
                        "Randomisation balances covariates in expectation, not in every draw. The usual check is a balance table of standardised mean differences for covariates measured before assignment,"
                        "\n\n"
                        "    SMD = (x̄_t − x̄_c) / √((s_t² + s_c²)/2)"
                        "\n\n"
                        "where x̄ and s² are each group's mean and sample variance. Under randomisation the SMD fluctuates around zero with standard deviation close to √(1/n_t + 1/n_c). With 100 units per arm that is 0.14, and in Step 1 of the build 47.5% of randomisations of 200 customers exceed the common 0.1 threshold on pre-period spend; with 1,000 per arm only 2.9% do."
                        "\n\n"
                        "Two habits follow. First, significance tests of baseline differences answer a question whose answer is already known: if the assignment really was random, every baseline difference is due to chance. The CONSORT reporting guidelines for trials advise against such tests; report the differences and their size instead. Second, a large imbalance on a covariate that strongly predicts the outcome is a reason to adjust for it in a pre-specified analysis, or to block on it in the next design, not to re-draw the assignment until the table looks tidy. Re-drawing is legitimate only under a balance rule fixed in advance, and the analysis must then account for that rule."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: sessions analysed when customers were randomised",
                "body": (
                    "A team randomises 4,000 customers to a new homepage and records their sessions: 5 per customer, 20,000 in all. The analyst compares session-level conversion between the arms as if the 20,000 sessions were independent and finds z = 2.10, a two-sided p-value of 0.0357."
                    "\n\n"
                    "Sessions of the same customer are correlated; suppose the intra-customer correlation of the outcome is ρ = 0.3. The design effect is"
                    "\n\n"
                    "    DEFF = 1 + (m − 1) ρ = 1 + 4 × 0.3 = 2.2"
                    "\n\n"
                    "so the true variance of the difference is 2.2 times the naive one, and the true standard error is √2.2 = 1.4832 times larger. The 20,000 correlated sessions carry the information of about 20,000 / 2.2 = 9,091 independent ones."
                    "\n\n"
                    "The corrected statistic is 2.10 / 1.4832 = 1.416, with p = 0.1568: the evidence that looked convincing is unremarkable. Analysing customer-level averages, as cluster_difference does in Step 5 of the build, gives the right standard error without estimating ρ at all. The A/A simulation in that step shows the size of the problem: sessions treated as units rejected a true null 32.0% of the time."
                ),
            },
            "code": {
                "title": "Self-selection versus randomisation on simulated customers",
                "source": _CODE_RANDOMISATION,
                "explanation": (
                    "Engagement is never recorded, but it drives both opting in and spending. The opt-in comparison reports 9.369 for a true effect of 1.0, because customers who opted in were 1.049 standard deviations more engaged. Sorting customers by recorded uniform draws gives a randomised comparison of 0.929 with an engagement gap of −0.002. Over 500 re-randomisations the estimates average 0.989 with standard deviation 0.180: unbiased, with a chance error of about 0.18 in any one experiment."
                ),
            },
            "practice": [
                (
                    "In Step 1 of the build notebook, run standardised_difference over 2,000 complete randomisations of 50 customers. What share exceeds |SMD| > 0.1, and how does the spread compare with √(1/25 + 1/25)?"
                ),
                (
                    "Change the snippet so that opting in depends twice as strongly on engagement (coefficient 3.0 instead of 1.5). Predict the direction of the change in the self-selected comparison, then measure it."
                ),
                (
                    "A chain randomises 40 stores to a new layout and analyses 2,000 transactions per store as independent. With an intra-store correlation of 0.01, compute the design effect and the factor by which the naive standard error is too small."
                ),
            ],
            "build_step": 1,
        },
        # ── 2 Control groups ──────────────────────────────────────────────
        {
            "title": "Control groups",
            "definition": (
                "A control group receives no treatment or an active comparator, providing the counterfactual against which the treated group's outcome is compared."
            ),
            "application": (
                "An active control that matches current practice distinguishes the new intervention's incremental effect from the effect of simply being observed."
            ),
            "pitfall": (
                "A control that changes other conditions, such as different onboarding or measurement, confounds the treatment effect with those differences."
            ),
            "objectives": [
                (
                    "State which counterfactual each kind of control (no treatment, placebo, active comparator, holdout) estimates, and pick the one that answers a given decision."
                ),
                (
                    "Compute a difference in means with Neyman's standard error and a normal interval, as difference_in_means does in Step 2 of the build, and check its coverage by simulation."
                ),
                (
                    "Explain with numbers how a before-after or historical comparison absorbs trends and growth that a concurrent randomised control removes."
                ),
            ],
            "sections": [
                {
                    "title": "The control group as the counterfactual",
                    "body": (
                        "The treated group shows what happened with the treatment; the control group stands in for what would have happened to the same units without it. In potential-outcome terms the treated mean estimates the average of Y(1) and the control mean the average of Y(0) over the same population, and their difference estimates τ. With n_t treated and n_c control units, Neyman's estimator and standard error are"
                        "\n\n"
                        "    τ̂ = ȳ_t − ȳ_c,  SE = √(s_t²/n_t + s_c²/n_c)"
                        "\n\n"
                        "where s_t² and s_c² are the sample variances in each arm. The formula does not assume equal variances. For the average effect in the experimental population it is conservative, because it cannot see how much the individual effects vary: it overstates the variance by the variance of the individual effects divided by N, which is small unless the effects vary a great deal. In Step 2 of the build the reported standard errors average 2.5829 against a simulated spread of 2.5520, equal within simulation error, and 95.5% of the 95% intervals cover the true effect."
                        "\n\n"
                        "The comparison is only as good as the claim that the control differs from the treated group in nothing but the treatment. Randomisation makes that true at the moment of assignment; everything that happens afterwards, such as how the groups are handled, measured and retained, must keep it true."
                    ),
                },
                {
                    "title": "Kinds of control and the question each answers",
                    "body": (
                        "The choice of control defines the effect you estimate, so it should follow from the decision the experiment informs."
                        "\n\n"
                        "- No treatment. The effect of the intervention against doing nothing at all. Useful when doing nothing is a real option, for example whether to send any reminder email."
                        "\n"
                        "- Placebo or sham. The control receives something that looks like the treatment but lacks the active ingredient, so expectations are equal in both arms and the comparison isolates the specific effect."
                        "\n"
                        "- Active comparator. The control receives current practice, the drug or the page in use today. The effect is the incremental gain of switching, which is usually what a decision needs."
                        "\n"
                        "- Holdout. A small group kept on the old experience for weeks or months after a launch, to measure long-run effects and to check that the sum of many small wins really appears."
                        "\n\n"
                        "A new feature can look impressive against no treatment and modest against an active comparator: the first comparison includes the benefit the current practice already delivers. Several controls can be combined in one experiment, a three-arm test with no treatment, current practice and the new version, at the price of splitting the sample further."
                    ),
                },
                {
                    "title": "Concurrent versus historical controls",
                    "body": (
                        "A concurrent control is observed at the same time, in the same conditions, through the same measurement system as the treated group. Historical controls (last month, last year, a previous cohort) are cheaper but inherit everything that changed in between."
                        "\n\n"
                        "- Trends and seasonality. Spending rises before holidays, traffic shifts with school terms, and a launch timed with a seasonal rise collects it as if it were an effect. In Step 2 of the build a before-after comparison reports 5.261 for a true effect of 2.0, because spend also rose by 3.0 for everyone."
                        "\n"
                        "- Growth and mix. A business that has grown since last year now serves different customers; comparing this year's treated cohort with last year's cohort mixes the treatment with that change."
                        "\n"
                        "- Regression to the mean. Units chosen because their last measurement was extreme, such as the stores with the worst month, tend to move back towards average on the next measurement whether or not anything is done."
                        "\n"
                        "- Measurement changes. A new logging library, a redefined metric or a different assessor alters the numbers in only one period."
                        "\n\n"
                        "A randomised concurrent control is exposed to all of these in the same way as the treated group, so they cancel in the difference instead of being added to it."
                    ),
                },
                {
                    "title": "Keeping the control clean",
                    "body": (
                        "Randomisation creates comparable groups at the moment of assignment; a control can still be spoiled afterwards."
                        "\n\n"
                        "- Contamination. Control units receive some of the treatment: a customer support team applies the new process to everyone, a control user sees the treated page on a shared device, or a clinician gives the new advice to all patients. The estimate shrinks towards zero."
                        "\n"
                        "- Compensatory behaviour. Staff who know a unit is in the control group may give it extra attention to make up for the missing treatment, or members of the control group may seek the treatment elsewhere."
                        "\n"
                        "- Differential handling or measurement. Treated units are followed up more closely, measured with a different form or contacted more often, so outcomes are recorded differently in the two arms."
                        "\n"
                        "- Reused controls. A long-running holdout that is excluded from every launch gradually stops resembling the rest of the population."
                        "\n\n"
                        "Monitor exposure in both arms (what fraction of controls saw the treatment), measure outcomes the same way in both, and analyse units in the arm they were assigned to, the intention-to-treat principle. If many controls were contaminated, the intention-to-treat estimate is still an honest estimate of the effect of the policy as implemented, but it understates the effect of the treatment itself."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: two controls for one new email",
                "body": (
                    "A shop tests a new onboarding email in three arms of 15,000 new customers each: no email, the current email (an active comparator) and the new email. Suppose 30-day conversion comes out at 8.0%, 9.5% and 10.3%. Each comparison uses the difference in proportions with SE = √(p₁(1 − p₁)/n + p₂(1 − p₂)/n)."
                    "\n\n"
                    "- New email against no email: 2.3 points, SE 0.333, 95% interval 1.65 to 2.95, z = 6.91."
                    "\n"
                    "- Current email against no email: 1.5 points, SE 0.326, interval 0.86 to 2.14."
                    "\n"
                    "- New email against the current email: 0.8 points, SE 0.345, interval 0.12 to 1.48, z = 2.32."
                    "\n\n"
                    "Against doing nothing, the new email looks like a large win. But nobody is deciding whether to send email at all: the shop already sends the current one, and the decision is whether to replace it. That incremental effect is 0.8 points, about a third of the headline 2.3, and its interval reaches down to 0.12. A report that quoted only the no-email comparison would overstate the value of the change by a factor of almost three, even though every number in it is correct."
                ),
            },
            "code": {
                "title": "Before-after, historical and randomised controls on simulated spend",
                "source": _CODE_CONTROL_GROUPS,
                "explanation": (
                    "The true effect is 2.0. Comparing the treated customers with themselves a month earlier gives 5.918, because the seasonal rise of 4.0 arrived with the launch. Using last year's cohort in the same month removes the season but not the growth of 3.0 since then, giving 4.951. Only the concurrent randomised control recovers the effect: 2.147, with a 95% interval from 1.465 to 2.830 that contains 2.0. The two biased intervals are just as narrow, and they exclude the truth."
                ),
            },
            "practice": [
                (
                    "In Step 2 of the build notebook, rerun the randomisation-distribution cell with individual effects that vary far more (standard deviation 30 instead of 3). How far does interval_coverage rise above 0.95, and by how much does the mean reported SE now exceed the spread of the estimates?"
                ),
                (
                    "Set the seasonal rise and the growth in the snippet to 0. Which comparisons now recover 2.0, and why is the randomised control still the one to trust next time?"
                ),
                (
                    "For the worked example, compute the number of customers per arm needed to detect the 0.8-point difference between the new and the current email with 80% power, using the formula from the lesson on power and sample size."
                ),
            ],
            "build_step": 2,
        },
        # ── 3 Blocking ────────────────────────────────────────────────────
        {
            "title": "Blocking",
            "definition": (
                "Blocking groups similar experimental units and randomises treatments within each block, so known nuisance variation is removed from treatment comparisons."
            ),
            "application": (
                "Blocking by site or baseline severity in a clinical trial prevents an uneven site mix from masquerading as a treatment effect."
            ),
            "pitfall": (
                "Analysing a blocked design as if it were completely randomised ignores the block structure, inflating the residual variance and losing the precision the design was built to gain."
            ),
            "objectives": [
                (
                    "Split outcome variance into between-block and within-block parts and predict the standard error a blocked design achieves relative to complete randomisation."
                ),
                (
                    "Assign units by permuted blocks and by stratified randomisation, as permuted_blocks and stratified_assignment do in Step 3 of the build."
                ),
                (
                    "Analyse a blocked design with block-weighted differences, as stratified_difference does, and explain why ignoring the blocks makes the test conservative rather than biased."
                ),
            ],
            "sections": [
                {
                    "title": "Why blocking reduces variance",
                    "body": (
                        "Write each outcome as a block effect plus a within-block deviation. The total variance splits accordingly,"
                        "\n\n"
                        "    σ² = σ_B² + σ_W²"
                        "\n\n"
                        "where σ_B² is the variance of the block means and σ_W² the variance within blocks. Under complete randomisation the treated group may by chance contain more units from high-outcome blocks, and that chance imbalance enters the estimate: the difference in means has variance close to σ²(1/n_t + 1/n_c)."
                        "\n\n"
                        "Blocking splits every block between the arms, so each block's effect cancels within the block. The block-weighted estimate then has variance close to σ_W²(1/n_t + 1/n_c): only within-block noise remains. The relative efficiency of blocking is"
                        "\n\n"
                        "    RE = σ² / σ_W² = 1 / (1 − σ_B²/σ²)"
                        "\n\n"
                        "so blocking on a variable that explains 64% of the outcome variance multiplies the effective sample size by 1/0.36 = 2.78. Blocking on a variable unrelated to the outcome gains nothing and costs little: a few degrees of freedom in small experiments. That asymmetry is why the long-standing advice is to block on what you know and randomise the rest."
                    ),
                },
                {
                    "title": "Choosing blocks and strata",
                    "body": (
                        "Good blocking variables are measured before assignment and predict the outcome strongly: site or clinic, baseline severity, customer segment, pre-period spend bands, the day a unit enrols. A useful test is to look at historical data and ask how much of the outcome's variance the candidate variable explains."
                        "\n\n"
                        "Block size is a trade-off."
                        "\n\n"
                        "- Large blocks, such as three customer segments, are easy to fill and analyse, but leave the variation inside each segment untouched."
                        "\n"
                        "- Small blocks, down to matched pairs of very similar units, remove more variation, but each block needs at least two treated and two control units for a within-block variance, or a pairs analysis."
                        "\n"
                        "- Many crossed variables (segment × country × device) quickly produce strata with one or two units. Combine sparse cells, or block on a single score that summarises the predictors, such as predicted spend from last year's model."
                        "\n\n"
                        "Blocking also protects against bad luck you cannot see coming. A trial with eight sites and complete randomisation can, by chance, put most patients from the best site in one arm; blocking by site rules that out, and the result no longer depends on how the site mix happened to fall."
                    ),
                },
                {
                    "title": "Analysing a blocked design",
                    "body": (
                        "The analysis must follow the design. With blocks s of size N_s, the block-weighted estimate and its standard error are"
                        "\n\n"
                        "    τ̂ = Σ_s (N_s/N) (ȳ_t,s − ȳ_c,s),  SE² = Σ_s (N_s/N)² (s_t,s²/n_t,s + s_c,s²/n_c,s)"
                        "\n\n"
                        "where ȳ_t,s and s_t,s² are the treated mean and variance inside block s, and likewise for control. A regression of the outcome on the treatment indicator and block indicators gives a very similar answer. The two coincide when every block treats the same share of its units; when the shares differ, the regression weights each block by n_s p_s (1 − p_s), where p_s is its treated share, rather than by its size."
                        "\n\n"
                        "Ignoring the blocks gives a different kind of error from the one people expect. When every block is split in half, the pooled difference in means equals the block-weighted estimate exactly, so it is not biased. Its standard error, however, still contains the between-block variance that the design removed. In Step 3 of the build the two analyses of the same stratified assignments give identical estimates (standard deviation 1.196), but the complete-randomisation formula reports a standard error of 2.507 instead of 1.224, and the power falls from 0.700 to 0.056. When blocks treat different shares, ignoring them can also bias the estimate."
                    ),
                },
                {
                    "title": "Permuted blocks for units that arrive over time",
                    "body": (
                        "Clinical trials and many operational experiments enrol units one at a time, so a fixed list cannot be shuffled in advance. Permuted-block randomisation cuts the arrival sequence into blocks of, say, 4 or 6 and randomly orders a balanced set of assignments within each block (two treated and two control for a block of 4)."
                        "\n\n"
                        "- The arms stay balanced throughout enrolment. In Step 3 of the build, the largest running gap between arm sizes over 200 arrivals is at most 2 with blocks of 4, against a median of 16 and a worst case of 48 under simple randomisation."
                        "\n"
                        "- Balance over time protects against drift: if the type of patient enrolled changes over the months, both arms see the same mix."
                        "\n"
                        "- An interim analysis or an early stop finds arms of nearly equal size."
                        "\n\n"
                        "The cost is predictability. Anyone who knows the block size and has seen the first three assignments of a block of 4 can deduce the fourth, and an enrolling clinician could then steer which patient receives it. Trials therefore keep the block size secret, vary it at random between blocks, and conceal upcoming assignments. Stratified permuted blocks, one sequence per site or severity group, combine both ideas: balance over time within each stratum."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how much blocking by site is worth",
                "body": (
                    "A trial enrols 320 patients at eight sites, 160 per arm. From earlier studies the outcome has a between-site standard deviation of 8 and a within-site standard deviation of 6, so the total variance is 8² + 6² = 100 and the sites account for 64 / 100 = 64% of it."
                    "\n\n"
                    "With complete randomisation the standard error of the difference in means is about"
                    "\n\n"
                    "    √(100 × 2/160) = 1.118"
                    "\n\n"
                    "while blocking by site and analysing within sites leaves only the within-site variance:"
                    "\n\n"
                    "    √(36 × 2/160) = 0.671"
                    "\n\n"
                    "a standard error 0.6 times as large. The relative efficiency is 100 / 36 = 2.778: a completely randomised trial would need about 444 patients per arm, instead of 160, to reach the same precision."
                    "\n\n"
                    "These are expected values for the population of sites. The code below simulates one set of eight site levels, whose spread happens to differ from 8, and measures the standard errors directly: 0.952 for complete randomisation against 0.659 for the blocked design analysed by site."
                ),
            },
            "code": {
                "title": "Blocked versus completely randomised trials, analysed two ways",
                "source": _CODE_BLOCKING,
                "explanation": (
                    "Over 2,000 simulated trials, complete randomisation gives estimates with standard deviation 0.952 and power 0.578 for an effect of 2.0. Blocking by site and analysing within sites cuts the spread to 0.659, with a matching mean standard error of 0.670 and power 0.849. Analysing the same blocked trials as if they were completely randomised leaves the estimates unchanged (spread 0.659) but reports a standard error of 0.941, and the power drops back to 0.600: the precision bought by the design is thrown away by the analysis."
                ),
            },
            "practice": [
                (
                    "In Step 3 of the build notebook, move the segment means closer together (20, 25 and 30 instead of 20, 45 and 90). How much of the stratified design's advantage remains, and which part of the variance decomposition explains it?"
                ),
                (
                    "In the snippet, analyse the blocked design with a regression of the outcome on the treatment indicator and eight site indicators (numpy.linalg.lstsq). Compare its estimate with blocked_estimate."
                ),
                (
                    "Use permuted_blocks from the build with block size 4 on ten arrivals. Which assignments could an observer who knows the block size predict with certainty?"
                ),
            ],
            "build_step": 3,
        },
        # ── 4 Factorial designs ───────────────────────────────────────────
        {
            "title": "Factorial designs",
            "definition": (
                "A factorial design crosses two or more factors so every combination of their levels is observed, allowing main effects and interactions to be estimated in one experiment."
            ),
            "application": (
                "A two-by-two test of two recommendation algorithms and two message tones can reveal whether the best message depends on the algorithm."
            ),
            "pitfall": (
                "Interpreting a main effect in the presence of a strong interaction averages over conditions where the factor helps and conditions where it hurts."
            ),
            "objectives": [
                (
                    "Compute the main effects, simple effects and interaction of a two-by-two design from its four cell means, as factorial_effects does in Step 8 of the build."
                ),
                (
                    "Show that a factorial design estimates two main effects with the sample a two-arm experiment needs for one, and that an interaction of the same size needs about four times the sample."
                ),
                (
                    "Recognise when an interaction makes a main effect misleading, and why one-factor-at-a-time testing can miss the best combination."
                ),
            ],
            "sections": [
                {
                    "title": "Effects as contrasts of cell means",
                    "body": (
                        "Code factor A (say, the recommendation algorithm) and factor B (the message tone) as 0 or 1, and write ȳ_ab for the mean outcome in the cell with A = a and B = b. Three kinds of effect can be read off the four cells."
                        "\n\n"
                        "    simple effect of A at B = b:  ȳ_1b − ȳ_0b"
                        "\n"
                        "    main effect of A:  ½[(ȳ_10 − ȳ_00) + (ȳ_11 − ȳ_01)]"
                        "\n"
                        "    interaction:  (ȳ_11 − ȳ_01) − (ȳ_10 − ȳ_00)"
                        "\n\n"
                        "The main effect averages the two simple effects of A; the interaction is their difference, and it equals the difference of the two simple effects of B as well. Conventions vary, and it pays to state yours: some texts halve the interaction, and with effect coding (−1 and +1) the regression coefficient of each factor is half its main effect, while the coefficient of the product is a quarter of the difference of differences."
                        "\n\n"
                        "A regression with 0/1 coding, y = β₀ + β₁a + β₂b + β₃ab, holds a trap. β₃ is the interaction above, but β₁ is the simple effect of A at b = 0, not its main effect; the main effect is β₁ + β₃/2. Reading β₁ as 'the effect of the algorithm' silently restricts the conclusion to the plain tone."
                    ),
                },
                {
                    "title": "Efficiency: every unit is used twice",
                    "body": (
                        "In a two-by-two design with n units per cell and outcome variance σ² in each cell, the main effect of A is a contrast of all four cell means:"
                        "\n\n"
                        "    Var(main effect) = ¼ (σ²/n + σ²/n + σ²/n + σ²/n) = σ²/n"
                        "\n\n"
                        "A separate two-arm experiment for A alone, with 2n units per arm, gives a difference with variance σ²(1/2n + 1/2n) = σ²/n, the same precision. The factorial design uses 4n units and delivers both main effects at that precision, where two separate experiments would need 8n. Every unit contributes to the estimate of A and to the estimate of B. Fisher made this argument for factorial designs in agricultural research in the 1920s and 1930s, and it is why they remain the default for testing several changes at once."
                        "\n\n"
                        "The idea extends to k factors at two levels, 2^k cells, each main effect still using all units. When 2^k is too many cells, a fractional factorial runs a carefully chosen subset, for example 4 of the 8 cells of a three-factor design. The price is aliasing: in that half fraction each main effect is confounded with a two-factor interaction, which is acceptable only if those interactions can be assumed negligible."
                    ),
                },
                {
                    "title": "Interactions: precision and scale",
                    "body": (
                        "The interaction contrasts the same four cell means with coefficients +1 and −1 instead of ±½:"
                        "\n\n"
                        "    Var(interaction) = σ²/n + σ²/n + σ²/n + σ²/n = 4σ²/n"
                        "\n\n"
                        "Its standard error is twice that of a main effect, so detecting an interaction as large as a main effect needs four times the sample; in Step 8 of the build the standard errors are 0.101 and 0.203. Experiments sized for main effects are usually underpowered for interactions, and a non-significant interaction test is weak evidence that the factors do not interact."
                        "\n\n"
                        "Whether an interaction exists also depends on the scale. Suppose a message lifts conversion from 5% to 6% under one algorithm and from 10% to 12% under another. On the additive scale the lifts are 1 and 2 points, an interaction of 1 point; on the ratio scale both are a 20% lift and there is no interaction at all. Neither scale is wrong, but they answer different questions: added conversions for a business case, relative lift for a mechanism. Choose the scale in the analysis plan, before the results suggest which one makes the story simpler."
                    ),
                },
                {
                    "title": "Overlapping experiments are factorial designs",
                    "body": (
                        "Large platforms run many experiments on the same users at the same time. If two experiments assign users independently, every user is in one cell of an accidental two-by-two design, and the analysis of each experiment on its own estimates its main effect averaged over the other experiment's arms. That is usually fine and is what makes overlapping experiments so efficient: neither needs a separate population."
                        "\n\n"
                        "It stops being fine when the two changes interact strongly, for example two redesigns of the same button, or a price change and a discount banner. Then the main effect of each averages a cell where it helps with a cell where it hurts, and the launch decision for one depends on whether the other ships. Two safeguards are common."
                        "\n\n"
                        "- Check for interactions between experiments that touch the same surface or metric, using the two-by-two contrasts above on the overlapping users."
                        "\n"
                        "- Put experiments that cannot coexist in mutually exclusive groups, so no user receives both."
                        "\n\n"
                        "One-factor-at-a-time testing has the opposite problem. Testing the tone first and then the algorithm with the winning tone can end in a cell that is not the best, as Step 8 of the build shows with exact means: 10.6 instead of the available 10.8."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: sizing a two-by-two conversion test",
                "body": (
                    "A team wants to test a new algorithm and a new tone, each of which might move conversion by 0.3 points from a baseline of about 5.5%. With p = 0.055, the per-unit variance is p(1 − p) = 0.051975, and (z₀.₉₇₅ + z₀.₈₀)² = (1.96 + 0.8416)² = 7.8489."
                    "\n\n"
                    "A main effect in a two-by-two design with n per cell has variance p(1 − p)/n, so 80% power for 0.3 points needs"
                    "\n\n"
                    "    n = 7.8489 × 0.051975 / 0.003² = 45,328 per cell"
                    "\n\n"
                    "or 181,312 visitors in total, and that buys both main effects."
                    "\n\n"
                    "A separate A/B test of the algorithm alone needs 7.8489 × 2 × 0.051975 / 0.003² = 90,655 per arm, 181,310 in total, for one effect; testing the tone the same way doubles the bill. The factorial design does both jobs for the price of one."
                    "\n\n"
                    "The interaction is another matter. Its variance is four times a main effect's, so detecting an interaction of 0.3 points needs 181,310 per cell, 725,240 visitors in total. If the team really needs to know whether the tone's effect depends on the algorithm, that is the number to budget for."
                ),
            },
            "code": {
                "title": "A two-by-two conversion test and one factor at a time",
                "source": _CODE_FACTORIAL,
                "explanation": (
                    "With 100,000 simulated visitors per cell, the main effect of the algorithm is +0.304 (true 0.3) and of the tone −0.002 (true 0.1, within 1.5 standard errors of 0.072). The interaction is −0.925 (true −1.0) with standard error 0.144, twice the main effects' 0.072. The tone helps by 0.461 with the old algorithm and hurts by 0.464 with the new one, so its near-zero main effect hides two real effects. One factor at a time ends at 5.6% while the best cell gives 5.8%."
                ),
            },
            "practice": [
                (
                    "In Step 8 of the build notebook, change the true means to 10.0, 10.6, 10.8 and 11.4, so that the effects add up. Check that factorial_effects returns an interaction near zero and that one factor at a time now finds the best cell."
                ),
                (
                    "Refit the snippet's data as a regression of conversion on a, b and a·b with 0/1 coding, using numpy.linalg.lstsq on the four cell means. Confirm that the coefficient on a is the simple effect at b = 0 and that the main effect is that coefficient plus half the interaction."
                ),
                (
                    "Using the worked example's numbers, compute the total sample a 2 × 2 × 2 design needs to estimate three main effects of 0.3 points with 80% power, and compare it with three separate A/B tests."
                ),
            ],
            "build_step": 8,
        },
        # ── 5 Power and sample size ───────────────────────────────────────
        {
            "title": "Power and sample size",
            "definition": (
                "Power is the probability of rejecting the null hypothesis when a specified true effect exists, and it determines the sample size needed to detect that effect reliably."
            ),
            "application": (
                "An A/B test sized for a two-point lift in conversion with 80 percent power avoids a misleading null result that only reflects a short experiment."
            ),
            "pitfall": (
                "Plugging in an effect size from a small pilot as if it were known with certainty produces an optimistic sample size, because small pilots overstate effects that happened to look large."
            ),
            "objectives": [
                (
                    "Derive the per-arm sample size from δ, σ, α and power, and compute it with sample_size_two_means as in Step 4 of the build."
                ),
                (
                    "Choose δ as the smallest effect worth acting on and σ from historical data, and inflate the result for attrition by dividing by 1 − a."
                ),
                (
                    "Check a power calculation by simulation, and explain why a small pilot that looked promising leads to an underpowered main study."
                ),
            ],
            "sections": [
                {
                    "title": "The calculation, derived",
                    "body": (
                        "Let the true difference be δ and the outcome standard deviation σ in both arms, with n units per arm. The estimate τ̂ is approximately normal with mean δ and standard error SE = σ√(2/n). A two-sided test at level α rejects when |τ̂|/SE > z_{1−α/2}, so, ignoring the negligible chance of rejecting in the wrong direction,"
                        "\n\n"
                        "    power ≈ Φ(δ/SE − z_{1−α/2})"
                        "\n\n"
                        "where Φ is the standard normal CDF. Setting the power to 1 − β requires δ/SE = z_{1−α/2} + z_{1−β}, and substituting SE gives"
                        "\n\n"
                        "    n = 2 σ² (z_{1−α/2} + z_{1−β})² / δ²  per arm"
                        "\n\n"
                        "For α = 0.05 and 80% power, (1.96 + 0.8416)² = 7.849, so n ≈ 15.7 σ²/δ², the origin of the familiar rule of thumb n ≈ 16 σ²/δ². Three consequences are worth memorising: halving δ quadruples n; n depends only on the ratio δ/σ, the standardised effect; and going from 80% to 90% power multiplies n by (1.96 + 1.2816)² / 7.849 = 1.34."
                        "\n\n"
                        "With unequal arms n_t = k n_c, replace 2 by (1 + 1/k) in the formula for n_c, as sample_size_two_means does in the build."
                    ),
                },
                {
                    "title": "Where the inputs come from",
                    "body": (
                        "The formula is exact arithmetic on uncertain inputs, so the inputs deserve most of the effort."
                        "\n\n"
                        "- δ is the smallest effect worth acting on, not the effect you hope for. Ask what lift would pay for the change, or which clinical difference patients would notice. Sizing for a hoped-for large effect produces an experiment that cannot reliably detect the modest effect that would still matter."
                        "\n"
                        "- σ comes from historical data on the same metric, unit and duration: the standard deviation of 14-day spend per customer, not of daily spend per session. For a conversion rate p, σ² = p(1 − p), evaluated at the baseline and the target rate."
                        "\n"
                        "- α and power are conventions, typically 0.05 and 0.8 or 0.9. Lowering α or raising the power raises n; state both."
                        "\n"
                        "- Attrition. If a share a of units will leave before the outcome is measured, recruit n/(1 − a). Multiplying by 1 + a falls short: in Step 4 of the build, 10% attrition needs 1,745 per arm, while 1,570 × 1.1 gives 1,728, of whom about 1,555 remain."
                        "\n"
                        "- Non-compliance. If only a fraction c of the treated arm actually receives the treatment, the intention-to-treat effect shrinks to about cδ and n grows by 1/c²: 70% compliance roughly doubles the sample."
                    ),
                },
                {
                    "title": "Checking the calculation by simulation",
                    "body": (
                        "The formula rests on approximations: normal estimates, a known σ and identical variances in the arms. They are good for large samples of well-behaved outcomes and poor for small samples, rare events and heavy-tailed metrics such as revenue, where a handful of very large purchases dominate the variance."
                        "\n\n"
                        "A simulation checks the whole chain at once:"
                        "\n\n"
                        "1. Generate many synthetic experiments of the planned size, with the planned effect added to outcomes drawn from a realistic model, or resampled from historical data."
                        "\n"
                        "2. Analyse each one exactly as the analysis plan says, including any covariate adjustment, exclusions and the actual test."
                        "\n"
                        "3. Report the share that reject, with its Monte Carlo standard error √(p̂(1 − p̂)/R) for R simulated experiments."
                        "\n\n"
                        "In Step 4 of the build, 2,000 simulated experiments of 1,570 per arm rejected 80.3% of the time (Monte Carlo SE 0.009) against the formula's 0.8001, which confirms the calculation. The same simulation run with δ = 0 should reject about 5% of the time; if it does not, the analysis or the simulation has a bug. Hypothesis Testing builds power by simulation in general; here its job is to make sure the design delivers what the plan claims."
                    ),
                },
                {
                    "title": "Why underpowered studies exaggerate",
                    "body": (
                        "Low power does more than miss real effects. When an experiment has little power, the estimates that happen to cross the significance threshold are mostly those that overshot the true effect, because only a large estimate can be significant with a large standard error. Conditional on significance, the reported effect is exaggerated, sometimes several-fold, and occasionally it even has the wrong sign. This is sometimes called a type M (magnitude) error."
                        "\n\n"
                        "Pilot studies feed the same mechanism into planning. A small pilot gives a noisy estimate; pilots that look promising go ahead, and their estimates are on average too large; the main study is then sized for an effect that was never there and ends up underpowered. The code below quantifies this: promising pilots overstate a true standardised effect of 0.3 as 0.573 on average, and the resulting study has power 0.312 instead of 0.8."
                        "\n\n"
                        "Three defences help."
                        "\n\n"
                        "- Size for the smallest worthwhile effect, not the pilot's estimate."
                        "\n"
                        "- Use pilots to estimate σ, attrition and logistics, which they do reasonably well, rather than the effect."
                        "\n"
                        "- When the sample is fixed by traffic or budget, report the minimum detectable effect before the experiment and the confidence interval after it, so that readers can see which effects a null result does and does not exclude."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: sizing a conversion test from 10% to 12%",
                "body": (
                    "A checkout currently converts 10% of visitors and the team would act on an increase to 12%, δ = 0.02. The binomial variances are 0.10 × 0.90 = 0.09 and 0.12 × 0.88 = 0.1056, so take σ² = (0.09 + 0.1056)/2 = 0.0978, that is σ = 0.3127. For α = 0.05 and 80% power,"
                    "\n\n"
                    "    n = 2 × 0.0978 × 7.8489 / 0.02² = 3,838.1, rounded up to 3,839 per arm"
                    "\n\n"
                    "Raising the power to 90% gives 5,139 per arm. If 15% of visitors are expected to drop out of tracking before the outcome is recorded, recruit 3,838.1 / 0.85, rounded up to 4,516 per arm."
                    "\n\n"
                    "Now suppose only 2,000 visitors per arm are available. The power for the 2-point lift is then 0.525, little better than a coin toss, and the minimum detectable effect at 80% power is"
                    "\n\n"
                    "    MDE = 2.8016 × 0.3127 × √(2/2000) = 2.77 points"
                    "\n\n"
                    "Running the smaller test anyway is legitimate only if everyone accepts beforehand what it can do: it is built to catch effects of about 2.8 points, would still miss an effect that large one time in five, and a null result would say little about the 2-point lift that motivated it. Which effects the data actually exclude is read from the confidence interval afterwards, not from the p-value."
                ),
            },
            "code": {
                "title": "A sample-size formula and the pilot that looked promising",
                "source": _CODE_POWER,
                "explanation": (
                    "The formula gives 3,839 per arm for conversion from 10% to 12%. The second part simulates 20,000 pilots of 30 per arm with a true standardised effect of 0.3; the 35.3% that look promising (estimate above 0.4) average 0.573. Sizing the main study for 0.573 asks for only 48 per arm, whose power at the true effect is 0.312. The study actually needed 175 per arm."
                ),
            },
            "practice": [
                (
                    "Use sample_size_two_means and power_two_means from Step 4 of the build notebook to tabulate n per arm for δ = 1, 2 and 4 and σ = 10, 20 and 40. Which single ratio determines every entry?"
                ),
                (
                    "In the snippet, raise the pilot size to 100 per arm. Predict how the mean estimate of the promising pilots and the realised power will change, then run it."
                ),
                (
                    "A revenue metric has σ = 80 and traffic allows 5,000 customers per arm. Compute the minimum detectable effect with minimum_detectable_effect from Exercise 1 of the build, and explain why a null result would not, on its own, rule out an effect of that size."
                ),
            ],
            "build_step": 4,
        },
        # ── 6 Allocation ratios ───────────────────────────────────────────
        {
            "title": "Allocation ratios",
            "definition": (
                "The allocation ratio fixes how many units enter each arm, trading per-arm precision against the cost or risk of the intervention."
            ),
            "application": (
                "A two-to-one allocation to a promising treatment can provide more treated experience while retaining a control estimate, at the cost of a wider comparison interval than equal allocation."
            ),
            "pitfall": (
                "Changing the allocation ratio part-way through and pooling the periods biases the comparison whenever the outcome drifts over time, so such an experiment must be analysed period by period."
            ),
            "objectives": [
                (
                    "Show that, for a fixed total and equal variances, equal allocation minimises the standard error, and compute the cost of a k:1 ratio in standard error, power and total sample."
                ),
                (
                    "Compute the cost-optimal ratio (σ_t/σ_c)·√(c_c/c_t) and the square-root rule for several arms that share one control."
                ),
                (
                    "Analyse an experiment whose allocation ratio changed part-way through by treating each period as a stratum, as stratified_difference does in Step 4 of the build."
                ),
            ],
            "sections": [
                {
                    "title": "Precision as a function of the ratio",
                    "body": (
                        "With N units split as n_t = kN/(1 + k) treated and n_c = N/(1 + k) control, and the same outcome variance σ² in both arms, the variance of the difference in means is"
                        "\n\n"
                        "    Var(τ̂) = σ² (1/n_t + 1/n_c) = σ² (1 + k)² / (k N)"
                        "\n\n"
                        "The factor (1 + k)²/k is smallest at k = 1, where it equals 4, so equal allocation gives the narrowest interval for a fixed total. Relative to 1:1, the variance is multiplied by (1 + k)²/(4k):"
                        "\n\n"
                        "- 1.5:1 gives 1.042, a standard error 1.0206 times as large;"
                        "\n"
                        "- 2:1 gives 1.125, a standard error 1.0607 times as large, so 12.5% more units are needed for the same power;"
                        "\n"
                        "- 3:1 gives 1.333 (standard error × 1.1547), and 4:1 gives 1.5625 (× 1.25)."
                        "\n\n"
                        "The curve is flat near 1:1 and steep further out. A modest imbalance chosen for a good reason costs little, while a 4:1 split needs more than half as many units again (56% more) for the same precision. These figures assume equal variances; when the treated arm is noisier, the best ratio moves towards more treated units, as the next section shows."
                    ),
                },
                {
                    "title": "Reasons to allocate unequally",
                    "body": (
                        "Equal allocation is optimal only when the arms cost the same and are equally noisy. Minimising σ_t²/n_t + σ_c²/n_c for a fixed budget c_t n_t + c_c n_c gives"
                        "\n\n"
                        "    n_t / n_c = (σ_t / σ_c) √(c_c / c_t)"
                        "\n\n"
                        "where c_t and c_c are the costs per treated and per control unit. A treatment nine times as expensive calls for a third as many treated units; a treated arm with twice the standard deviation calls for twice as many."
                        "\n\n"
                        "Other reasons are not about precision."
                        "\n\n"
                        "- Risk. A change that might harm users or patients is often given to a small share first, so fewer units bear the risk while the evidence accumulates."
                        "\n"
                        "- Experience. A larger treated arm yields more data about how the treatment behaves, its side effects or its operational problems."
                        "\n"
                        "- Several arms sharing one control. With k treatments each compared with the same control, the control enters every comparison, so it should be larger: the square-root rule makes it √k times as large as each treatment arm. With three treatments the control gets √3 ≈ 1.73 times the units of each treatment arm."
                        "\n\n"
                        "Whatever the reason, write the ratio and its justification into the plan, and keep it fixed unless the plan says how it may change."
                    ),
                },
                {
                    "title": "Ramp-ups and changing ratios",
                    "body": (
                        "Online launches often ramp up, from 1% of traffic to 10% to 50%, and trials sometimes revise their allocation after an interim look. Each period is still randomised, but the treated share differs between periods. If the outcome also drifts over time, through seasonality, a marketing campaign or novelty wearing off, the pooled difference in means is biased, because the treated group over-represents the periods with the higher treated share."
                        "\n\n"
                        "The fix is the stratified analysis from the lesson on blocking, with the period as the stratum:"
                        "\n\n"
                        "    τ̂ = Σ_p w_p (ȳ_t,p − ȳ_c,p)"
                        "\n\n"
                        "where p runs over the periods and w_p is each period's share of the units. Each period compares like with like, so the drift cancels. In Step 4 of the build, a switch from 50:50 to 80:20 with a baseline drift of 5 and no treatment effect gives a pooled estimate of +1.617 and a false-positive rate of 0.685; the period-stratified estimate is −0.032 with a false-positive rate of 0.056."
                        "\n\n"
                        "Two simpler alternatives also work: analyse only the final period with its fixed ratio, or ramp up by moving units from a not-in-experiment pool into both arms at once, which keeps the treated share constant. Response-adaptive designs, which change the ratio deliberately in favour of the arm doing better, are legitimate when declared in advance, but they need analysis methods built for them."
                    ),
                },
                {
                    "title": "Implementing and checking a ratio",
                    "body": (
                        "A ratio must be implemented exactly and checked continuously."
                        "\n\n"
                        "- With complete randomisation, fix n_t and n_c and treat the n_t units with the smallest uniform draws."
                        "\n"
                        "- With hash-based assignment, map each hashed id to a number in [0, 1) and treat it when the number is below the treated share; a 2:1 split uses a threshold of 2/3. Bucketing schemes do the same with, say, 1,000 buckets of which 667 are treated, which gives 0.667 rather than exactly 2/3. Record the realised share, and use it in the check below."
                        "\n"
                        "- With permuted blocks, use blocks whose composition matches the ratio, for example blocks of 3 with two treated and one control."
                        "\n\n"
                        "The sample-ratio check compares the observed counts with the designed share q:"
                        "\n\n"
                        "    χ² = (n_t − nq)²/(nq) + (n_c − n(1 − q))²/(n(1 − q))"
                        "\n\n"
                        "on one degree of freedom. srm_p_value in Step 5 of the build takes the share as an argument for exactly this reason: a 2:1 design that comes out 2,000 to 1,000 passes, while the same counts tested against 50:50 would fail spectacularly. The designed share belongs in the analysis plan, so the check uses the ratio that was intended, not one inferred from the data."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: three variants sharing one control",
                "body": (
                    "A team has 10,000 users for three new variants of a page, each to be compared with the current page. Equal allocation gives 2,500 users to each of the four arms, and each comparison with the control has a standard error proportional to"
                    "\n\n"
                    "    √(1/2,500 + 1/2,500) = 0.02828"
                    "\n\n"
                    "The square-root rule gives the control √3 times as many users as each variant. Solving 3n + √3 n = 10,000 gives n = 10,000 / 4.732 = 2,113.2 per variant and 3,660.3 for the control, and each comparison then has"
                    "\n\n"
                    "    √(1/2,113.2 + 1/3,660.3) = 0.02732"
                    "\n\n"
                    "a standard error 3.41% smaller than with equal allocation, for the same 10,000 users. A brute-force search over whole numbers of users per variant agrees: the best split is 2,113 per variant and 3,661 for the control."
                    "\n\n"
                    "The gain is modest, as the flat curve near the optimum suggests, and it applies only to the comparisons with the control. If the team also wants to compare the variants with each other, those comparisons now use the smaller arms, and equal allocation is a reasonable compromise."
                ),
            },
            "code": {
                "title": "The price of unequal allocation, and the cost-optimal ratio",
                "source": _CODE_ALLOCATION,
                "explanation": (
                    "For 3,140 units and an effect of 2.0 with σ = 20, the standard error grows by a factor of 1.0206 at 1.5:1, 1.0607 at 2:1 and 1.1547 at 3:1, and the power falls from 0.8001 to 0.7838, 0.7523 and 0.6796. Keeping 80% power needs 3,140, 3,533 and 4,187 units. When treated units cost nine times as much, a budget of 30,000 buys 3,000 per arm at 1:1 (SE 0.5164) or 2,500 treated and 7,500 controls at the optimal ratio of 0.333 (SE 0.4619)."
                ),
            },
            "practice": [
                (
                    "In Step 4 of the build notebook, change week 2's split in the ratio-change cell from 80:20 to 50:50. Predict the pooled estimate's bias and false-positive rate, then run the cell."
                ),
                (
                    "Use cost_optimal_ratio from Exercise 2 of the build with equal costs and σ_t = 2σ_c, then confirm the answer by a grid search over n_t for a fixed total of 3,000 units."
                ),
                (
                    "For four variants sharing a control and 20,000 users, compute the square-root allocation and the standard error of each comparison relative to equal allocation."
                ),
            ],
            "build_step": 4,
        },
        # ── 7 Blinding ────────────────────────────────────────────────────
        {
            "title": "Blinding",
            "definition": (
                "Blinding withholds treatment assignment from participants, assessors or analysts so their expectations cannot influence outcomes or measurements."
            ),
            "application": (
                "Blinding the assessor who scores pain or image quality prevents knowledge of the arm from shifting borderline judgements in favour of the new treatment."
            ),
            "pitfall": (
                "Blinding only the analyst is insufficient when the participant's own expectations change the outcome being measured."
            ),
            "objectives": [
                (
                    "Name the groups that can be blinded (participants, those delivering the treatment, outcome assessors, analysts) and the bias each kind of blinding prevents."
                ),
                (
                    "Decompose an observed effect into the treatment effect, expectation effects and assessment bias, and compute how likely an unblinded design is to report an effect that does not exist."
                ),
                (
                    "Choose practical blinding when full blinding is impossible: objective outcomes, blinded assessment, arm labels hidden from analysts, and analysis code fixed before unblinding."
                ),
            ],
            "sections": [
                {
                    "title": "Who is blinded, and what each protects",
                    "body": (
                        "Blinding is not one thing. Each group that knows the assignment can bias the result in its own way."
                        "\n\n"
                        "- Participants. Knowing they are treated changes what people report and how they behave: expectation (placebo) effects on symptoms, extra effort, or dropping out when assigned to control."
                        "\n"
                        "- Those delivering the treatment. Clinicians, teachers or support staff who know the arm may add other help, give more attention or adjust the dose, so the arms differ in more than the treatment."
                        "\n"
                        "- Outcome assessors. Whoever scores a scan, grades an essay or judges a support transcript may resolve borderline cases in favour of the expected winner."
                        "\n"
                        "- Analysts. Knowing which arm is which makes it easier, consciously or not, to choose exclusions, transformations or subgroups that favour the hoped-for result."
                        "\n\n"
                        "Terms such as 'single-blind' and 'double-blind' are used inconsistently, so a good report states exactly who was blinded and how. A placebo is the usual way to blind participants and those treating them; separate assessors who never meet the participants blind the measurement; and coding the arms as X and Y until the analysis is locked blinds the analysts. Each layer removes one source of bias and leaves the others in place."
                    ),
                },
                {
                    "title": "How unblinding biases the estimate",
                    "body": (
                        "Write the observed difference between arms as the sum of what the treatment does and what knowledge of the assignment adds:"
                        "\n\n"
                        "    observed effect = τ + E + B"
                        "\n\n"
                        "where τ is the treatment's own effect, E the change produced by participants' expectations and behaviour when they know their arm, and B the systematic difference in how assessors score the two arms. Blinding participants removes E; blinding assessors removes B; blinding the analyst removes neither, which is why, as the common mistake below explains, analyst blinding alone is not enough when expectations act on the outcome."
                        "\n\n"
                        "Bias is different from noise in one crucial way: it does not average out. Doubling the sample halves the variance of the estimate but leaves E + B untouched, so a large unblinded study measures the wrong quantity very precisely, and its narrow interval excludes the true effect. Outcomes differ in how exposed they are. Self-reported pain, mood or satisfaction and assessor-scored images or essays are highly exposed; mortality, a purchase recorded by a payment system or a laboratory value measured by a machine are much less so, which is one reason trials and product experiments favour objective primary outcomes."
                    ),
                },
                {
                    "title": "When blinding is impossible",
                    "body": (
                        "Many treatments cannot be hidden. Surgery cannot be disguised as physiotherapy, a redesigned page is visible to the user who sees it, and a teacher knows which curriculum they teach. Partial measures still remove much of the bias."
                        "\n\n"
                        "- Blind the outcome assessment. Assessors who score outcomes from anonymised records, without contact with the participants, remove B even when participants and providers know the arm."
                        "\n"
                        "- Prefer outcomes recorded without human judgement: purchases, logged task completion, hospital readmission from administrative data."
                        "\n"
                        "- Use an active control with similar expectations. Comparing two new-looking interventions equalises much of the expectation effect that a comparison with doing nothing would create."
                        "\n"
                        "- Blind the analysts: label the arms X and Y, write and test the analysis code on the blinded data, and reveal the labels only after the code is fixed."
                        "\n\n"
                        "Online experiments are a special case: users usually do not know an experiment is running, so classic expectation effects are weak, but a visible change can still attract attention because it is new. That novelty effect fades with time and is a validity threat in its own right, covered in the lesson on validity threats. The people running the experiment are not blind either, which is why analyst blinding and a fixed analysis plan matter there too."
                    ),
                },
                {
                    "title": "Checking whether blinding held",
                    "body": (
                        "Blinding can fail without anyone intending it. A drug with noticeable side effects reveals itself to the patient; a placebo that tastes different gives the game away; an assessor recognises the new treatment from the appearance of the wound."
                        "\n\n"
                        "Two checks are common."
                        "\n\n"
                        "1. Ask participants and assessors at the end which arm they think each person was in. If blinding held, their guesses should be right about as often as chance allows; a much higher hit rate suggests unblinding. Interpret this carefully: if the treatment works, people who improve may guess 'treatment' because they improved, which is a consequence of efficacy rather than a failure of blinding."
                        "\n"
                        "2. For analysts, keep evidence that the analysis was fixed before the labels were revealed: a time-stamped copy of the code, or a hash of the analysis script recorded in the registration."
                        "\n\n"
                        "Report what was attempted and what the checks found, and treat outcomes most exposed to bias with more caution when blinding was weak. A sensitivity analysis that uses only objective outcomes, or only the blinded assessors' scores, shows whether the conclusion depends on the measurements most likely to be biased."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: an open-label trial of a drug that does nothing",
                "body": (
                    "A pain trial randomises 300 patients per arm and measures pain on a 0 to 10 scale with standard deviation 2. The standard error of the difference in means is"
                    "\n\n"
                    "    SE = 2 × √(2/300) = 0.1633"
                    "\n\n"
                    "Suppose the drug has no effect at all, τ = 0, but the trial is open label. Patients who know they are treated report 0.4 points less pain (E = −0.4), and assessors who know the arm score treated patients 0.3 points lower (B = −0.3). The expected observed effect is −0.7, which is"
                    "\n\n"
                    "    0.7 / 0.1633 = 4.287 standard errors"
                    "\n\n"
                    "from zero. The probability that this trial reports a significant 'benefit' at α = 0.05 is 0.99: a useless drug passes almost every time, and a larger trial would make the false finding even more certain."
                    "\n\n"
                    "Blinding the assessors alone removes B and leaves E = −0.4; blinding the patients with a placebo removes E and leaves B = −0.3. Even the assessors' bias alone is 1.837 standard errors, and a trial with only that bias still reports a significant effect with probability 0.4512, nine times the 5% it promises."
                ),
            },
            "code": {
                "title": "Open-label, assessor-blinded and double-blind trials of the same drug",
                "source": _CODE_BLINDING,
                "explanation": (
                    "The true drug effect is −0.5 on a simulated 0 to 10 pain score. The open-label design estimates −1.221 (95% interval −1.299 to −1.143), close to −0.5 − 0.4 − 0.3 = −1.2. Blinding only the assessor removes their bias but not the patients' expectations: −0.907. The double-blind, placebo-controlled design estimates −0.513, with an interval from −0.591 to −0.435 that contains −0.5. With 10,000 patients each interval is narrow, and the two biased ones confidently exclude the truth."
                ),
            },
            "practice": [
                (
                    "In the snippet, set the drug effect to 0 and simulate 200 trials of 300 patients per design. In what share of trials does each design produce a 95% interval that excludes zero?"
                ),
                (
                    "Rewrite the integration section of the build notebook (Putting it together) so that the analysis sees arms labelled X and Y and only the final decision reveals which is the treatment. Which lines of run_experiment change?"
                ),
                (
                    "For a redesign of a checkout page, list who could and could not be blinded, and name two outcomes that are recorded without human judgement."
                ),
            ],
        },
        # ── 8 Pre-registration ────────────────────────────────────────────
        {
            "title": "Pre-registration",
            "definition": (
                "Pre-registration deposits the research question, design, primary outcome and analysis plan in a time-stamped record before data collection or inspection."
            ),
            "application": (
                "Registering the primary metric and stopping rule before an A/B test makes clear whether the reported result was planned or chosen after peeking."
            ),
            "pitfall": (
                "A registration that lists several primary outcomes without priorities leaves room for selective reporting while appearing rigorous."
            ),
            "objectives": [
                (
                    "List what a registration must fix before data collection: hypotheses, primary and secondary outcomes, unit, sample size, stopping rule, analysis, exclusions and decision rule."
                ),
                (
                    "Quantify how choosing among several outcomes or looks after seeing data inflates the false-positive rate, with 1 − (1 − α)^k and the peeking simulation in Step 7 of the build."
                ),
                (
                    "Report deviations from a registration openly and keep confirmatory and exploratory results clearly apart."
                ),
            ],
            "sections": [
                {
                    "title": "What goes into a registration",
                    "body": (
                        "A registration is useful only if it removes the choices that could otherwise be made after the data are seen. A complete one fixes:"
                        "\n\n"
                        "1. the research question and the hypothesis, including its direction if the test is one-sided;"
                        "\n"
                        "2. the population, the unit of randomisation and the arms, with the allocation ratio;"
                        "\n"
                        "3. one primary outcome, defined precisely (metric, unit, time window), and a short ranked list of secondary outcomes;"
                        "\n"
                        "4. the sample size, the calculation behind it and the stopping rule, including any interim looks;"
                        "\n"
                        "5. the analysis: estimator, covariates, handling of missing data and exclusions, subgroups, and the correction for multiple comparisons;"
                        "\n"
                        "6. the decision rule that the result will feed."
                        "\n\n"
                        "The record must be time-stamped and unchangeable, or changeable only with a visible history. Clinical trials register in public registries such as ClinicalTrials.gov; research studies use services such as the Open Science Framework; companies often keep an immutable experiment record in their experimentation platform. The PLAN dictionary at the start of the integration in the build notebook is a small registration of this kind: written before any experimental data exist, and used unchanged by the analysis."
                    ),
                },
                {
                    "title": "Why registration controls error rates",
                    "body": (
                        "A test at α = 0.05 has a 5% false-positive rate when it is the only test. If an analyst can report whichever of k independent outcomes looks best, the chance that at least one of them is significant when nothing works is"
                        "\n\n"
                        "    P(at least one false positive) = 1 − (1 − α)^k"
                        "\n\n"
                        "which is 0.143 for 3 outcomes, 0.226 for 5 and 0.401 for 10. Correlated outcomes inflate the rate less, but still substantially; in the code below, five metrics with correlation 0.5 give 0.192."
                        "\n\n"
                        "Nobody needs to run all the tests deliberately for this to happen. A choice that depends on the data, such as which metric to emphasise, which outliers to drop, whether to log-transform, or which segment looks interesting, is a test in disguise, because a different data set would have led to a different choice. The analyst explores one path through many possible analyses, but the error rate belongs to the whole set of paths."
                        "\n\n"
                        "Registration removes the options. With one pre-specified primary outcome and analysis, the false-positive rate is the nominal 5% (0.055 and 0.050 in the simulation below). If several primary outcomes are genuinely needed, register them together with the multiple-testing correction that will be applied, as built in Hypothesis Testing."
                    ),
                },
                {
                    "title": "Stopping rules",
                    "body": (
                        "When to stop is part of the analysis. An experiment checked repeatedly and stopped at the first significant result tests at every look, and the looks accumulate false positives. In Step 7 of the build, stopping at the first |z| > 1.96 gives a false-positive rate of 9.3% with 2 looks, 15.5% with 5 and 20.9% with 10, against 5.7% for a single analysis at the planned size."
                        "\n\n"
                        "A registration fixes the rule before the start, in one of three forms."
                        "\n\n"
                        "- A fixed horizon: one analysis at a planned sample size or date, with dashboards for monitoring safety but not for decisions."
                        "\n"
                        "- A group-sequential design: a small number of planned interim analyses with boundaries stricter than 1.96, chosen so that the probability of crossing at any look is α. A constant boundary of 2.589 does this for ten equally spaced looks in the build."
                        "\n"
                        "- Futility rules: stopping early because the effect is clearly too small to matter. Stopping for futility cannot create a false positive, so it does not inflate the type I error, though it costs some power."
                        "\n\n"
                        "With the rule registered, 'stopped early at the second interim analysis' is an interpretable statement. Without it, an early stop looks the same as a lucky peek."
                    ),
                },
                {
                    "title": "Deviations and exploratory analysis",
                    "body": (
                        "Plans meet reality: a metric's logging breaks, recruitment is slower than expected, a safety issue forces a change. Registration does not forbid changes; it makes them visible. A good report lists every deviation with what changed, when, why, and whether the change was made before or after anyone saw outcome data by arm. A change made blind to the results is far less worrying than one made after a look."
                        "\n\n"
                        "Exploration remains valuable. Unplanned subgroup analyses, new metrics and surprising patterns generate the hypotheses for the next experiment. The rule is to label them: report the registered confirmatory analysis first, then the exploratory results as exploratory, without p-values presented as if they had the registered error rate."
                        "\n\n"
                        "Some journals go further with registered reports: the introduction, methods and analysis plan are peer-reviewed before the data are collected, and the journal commits to publishing the results whatever they show. That removes the incentive to find a significant result as well as the opportunity."
                        "\n\n"
                        "Registration is not a guarantee of quality. A registration with several primary outcomes and no priority among them, or a vague analysis plan, leaves most of the options open while looking rigorous; the details are what make it work."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: five metrics and ten looks",
                "body": (
                    "A team runs an A/A test (identical arms) for ten days with 1,000 users, checks five independent metrics every 100 users, and would declare a win if any metric crosses |z| > 1.96 at any look. How often does a test with no effect produce a 'win'?"
                    "\n\n"
                    "For a single look at five independent metrics the answer is 1 − 0.95⁵ = 0.2262. Adding ten looks per metric, a simulation of 4,000 such A/A tests gives 0.673 (Monte Carlo standard error 0.007): two out of three experiments with nothing to find produce a reportable result."
                    "\n\n"
                    "The single-look figures for k independent outcomes are:"
                    "\n\n"
                    "- k = 1: 0.05;"
                    "\n"
                    "- k = 3: 0.1426;"
                    "\n"
                    "- k = 5: 0.2262;"
                    "\n"
                    "- k = 10: 0.4013;"
                    "\n"
                    "- k = 20: 0.6415."
                    "\n\n"
                    "Registering one primary metric and one analysis date brings the rate back to 0.05. If the five metrics must all count, a Bonferroni correction tests each at 0.05 / 5 = 0.01, and a sequential boundary handles the looks. The registration turns 0.673 into 0.05 at no cost in data, only in freedom."
                ),
            },
            "code": {
                "title": "A registered primary metric versus the best of five",
                "source": _CODE_PREREGISTRATION,
                "explanation": (
                    "Over 3,000 simulated A/A experiments, the registered primary metric is significant 5.5% of the time with independent metrics and 5.0% with correlated ones, as a 5% test should be. Reporting whichever of the five metrics looks best gives 24.0% with independent metrics, close to the theoretical 1 − 0.95⁵ = 0.226, and still 19.2% when the metrics correlate at 0.5."
                ),
            },
            "practice": [
                (
                    "In Step 7 of the build notebook, add a pattern that looks every 50 users (20 looks) by computing sequential_z at those sizes, and measure any_crossing_rate at 1.96. Does the rise from 10 to 20 looks match the rise from 5 to 10?"
                ),
                (
                    "Read the PLAN dictionary in the integration section of the build notebook (Putting it together). Which items of a full registration does it fix, and which (for example secondary metrics and exclusions) are missing?"
                ),
                (
                    "In the snippet, raise the correlation between the metrics to 0.9. Predict whether the best-of-five false-positive rate moves towards 0.05 or towards 0.226, then run it."
                ),
            ],
            "build_step": 7,
        },
        # ── 9 Validity threats ────────────────────────────────────────────
        {
            "title": "Validity threats",
            "definition": (
                "Validity threats are specific ways a design can fail, including confounding, selection, attrition, measurement drift, spillovers and demand effects."
            ),
            "application": (
                "Checking for differential attrition between arms in a retention experiment reveals whether the surviving samples are still comparable."
            ),
            "pitfall": (
                "Calling an experiment internally valid without checking whether the treatment could affect units assigned to control through interference misses a failure the randomisation cannot repair."
            ),
            "objectives": [
                (
                    "Name the main threats to the internal validity of a randomised experiment (differential attrition, post-assignment exclusions, interference, measurement changes, demand and novelty effects) and the check each needs."
                ),
                (
                    "Run a sample-ratio check and an A/A test, as srm_p_value and cluster_difference do in Step 5 of the build, and interpret a failure of either."
                ),
                "Distinguish internal from external validity, and say which design changes address each.",
            ],
            "sections": [
                {
                    "title": "Threats that randomisation does not remove",
                    "body": (
                        "Randomisation guarantees comparable groups at the moment of assignment. Everything that happens afterwards can break that comparability."
                        "\n\n"
                        "- Differential attrition. If the treatment changes who stays until the outcome is measured, the measured groups are no longer comparable, even when the treatment has no effect on the outcome itself."
                        "\n"
                        "- Post-assignment exclusions. Analysing only users who 'saw the feature' or patients who 'completed treatment' selects on something the treatment may influence. Any trigger or filter must be applied identically in both arms, ideally to counterfactual exposure in the control arm as well."
                        "\n"
                        "- Non-compliance. Units that do not take the assigned treatment dilute the effect; analysing them as assigned keeps the comparison randomised."
                        "\n"
                        "- Interference. One unit's treatment affects another unit's outcome."
                        "\n"
                        "- Measurement changes. A logging bug, a changed definition or a different assessor in one arm alters the recorded outcome rather than the real one."
                        "\n"
                        "- Demand and novelty effects. Participants respond to being studied, or to something new, rather than to the treatment itself."
                        "\n\n"
                        "None of these shows up in the estimate or its standard error. Each needs its own check, chosen before the data are in, and a failed check is a reason to fix or discard the experiment, not a footnote."
                    ),
                },
                {
                    "title": "Checks that catch broken experiments",
                    "body": (
                        "A handful of checks catch most broken experiments, and most of them need no outcome data."
                        "\n\n"
                        "1. Sample-ratio mismatch. Compare the counts in each arm with the designed share using a chi-square test with one degree of freedom, and use a strict threshold such as p < 0.001 because the check runs on every experiment. In Step 5 of the build, a bug that loses half the old-browser users from the treated arm gives p = 5.89 × 10⁻⁷ and an A/A 'effect' of 0.590 whose interval excludes zero."
                        "\n"
                        "2. A/A tests. Run the whole pipeline with identical arms, many times. About 5% should reject at α = 0.05. In the build, analysing sessions when customers were randomised rejects 32.0% of the time; analysing customers, 5.7%."
                        "\n"
                        "3. Balance on pre-period covariates. Large standardised differences on variables measured before assignment point to a broken assignment or a broken join."
                        "\n"
                        "4. Attrition by arm. Report the share of units with a measured outcome in each arm, and test the difference."
                        "\n"
                        "5. Invariant metrics. Some metrics cannot plausibly be changed by the treatment, such as page-load counts before the changed page is reached. A difference in them signals a pipeline problem."
                        "\n\n"
                        "Run these checks first, in a fixed order, before anyone looks at the primary outcome."
                    ),
                },
                {
                    "title": "Interference and spillovers",
                    "body": (
                        "The difference in means estimates the treatment effect only if each unit's outcome depends on its own assignment and not on anyone else's. This is the stable unit treatment value assumption (SUTVA), and many real settings violate it."
                        "\n\n"
                        "- Marketplaces. A promotion that makes treated buyers purchase more uses up stock or drivers that control buyers would have used, so the control arm gets worse and the difference overstates the effect of launching to everyone."
                        "\n"
                        "- Social networks. A feature that helps treated users share content also reaches their friends in the control arm, contaminating it."
                        "\n"
                        "- Shared resources. Treated and control patients on the same ward share nurses; treated and control stores share a warehouse."
                        "\n\n"
                        "Randomisation cannot repair interference, because the comparison itself is distorted. The usual remedy is to randomise larger units that contain most of the interaction: whole markets or cities, clusters of connected users, or time slots in a switchback design, which alternates a whole market between treatment and control over time. Clustering reduces the number of independent units, so the analysis must use the cluster as its unit, as cluster_difference does in the build, and the experiment needs more clusters than a naive count of individuals would suggest."
                    ),
                },
                {
                    "title": "External validity",
                    "body": (
                        "Internal validity asks whether the experiment estimated the effect correctly for the units and the period it studied. External validity asks whether that effect holds elsewhere: other users, other markets, later months, the full launch."
                        "\n\n"
                        "- Population. An experiment on early adopters, volunteers or one country estimates the effect for them. If the effect varies with characteristics that differ in the target population, the launch effect will differ too."
                        "\n"
                        "- Time. Novelty effects make a change look good while it is new and fade as users get used to it; primacy effects, where users first resist a change to familiar behaviour, work in the opposite direction. Running long enough, plotting the effect by days since first exposure, and keeping a long-term holdout reveal both."
                        "\n"
                        "- Scale. Effects measured on 5% of traffic may change at 100% when interference appears, such as competition for the same inventory."
                        "\n"
                        "- Setting. A trial run in specialist hospitals with dedicated staff may overstate what routine care achieves."
                        "\n\n"
                        "No single experiment settles external validity. Reporting who was studied, when and where, examining heterogeneity across pre-specified segments and replicating in a new population are the tools, and the claim made from an experiment should not be broader than the population it sampled."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: reading a sample-ratio check",
                "body": (
                    "An experiment designed for a 50:50 split reports 50,600 users in treatment and 49,400 in control, 100,000 in all. Each arm should have 50,000, so"
                    "\n\n"
                    "    χ² = 600²/50,000 + 600²/50,000 = 7.2 + 7.2 = 14.4"
                    "\n\n"
                    "and P(χ²₁ > 14.4) = 0.000148. That is below the 0.001 threshold, so the result is not to be read until the cause is found. The imbalance of 1,200 users is 2.4% of an arm: a small fraction, but if those users differ from the rest, as users lost by a redirect or a crash usually do, they can create an effect of the size experiments are designed to detect."
                    "\n\n"
                    "Compare a split of 50,150 to 49,850. Then χ² = 150²/50,000 × 2 = 0.9 and p = 0.343, entirely ordinary for random assignment."
                    "\n\n"
                    "Typical causes of a mismatch are a redirect or extra page load in one arm that loses some users, bot filtering that treats the arms differently, a crash or slow load on some devices in one arm, and assignment logged at different moments in the two arms. The check does not say which; it says that the arms no longer contain comparable users, and that the investigation must come before the analysis."
                ),
            },
            "code": {
                "title": "Differential attrition manufactures an effect",
                "source": _CODE_VALIDITY,
                "explanation": (
                    "The new onboarding has no effect on spend, but it keeps low-engagement customers: retention is 0.811 in the treated arm against 0.686 in control, a difference with chi-square p-value 1.4e-91. Comparing only those who stayed gives an 'effect' of −2.537, with an interval from −2.979 to −2.095 that excludes the true 0. The completers are no longer comparable: their mean engagement is 0.077 in the treated arm and 0.311 in control."
                ),
            },
            "practice": [
                (
                    "In Step 5 of the build notebook, lower the share of old-browser treated users who are lost from 50% to 10%. Does srm_p_value still fall below 0.001, and how large is the A/A 'effect' now?"
                ),
                (
                    "In the snippet, compare the arms' pre-period engagement among completers only, then among everyone assigned. Which comparison is valid, and which check would have flagged the problem without any outcome data?"
                ),
                (
                    "Name an invariant metric for an experiment on a checkout page, and describe how you would use it as an automatic check before reading the results."
                ),
            ],
            "build_step": 5,
        },
        # ── 10 Analysis plans ──────────────────────────────────────────────
        {
            "title": "Analysis plans",
            "definition": (
                "An analysis plan specifies the estimand, model, covariates, exclusions, missing-data handling, subgroup analyses and decision rule before outcomes are seen."
            ),
            "application": (
                "Declaring a covariate-adjusted model and the handling of late conversions prevents a post-hoc model choice from manufacturing a significant result."
            ),
            "pitfall": (
                "Fitting many models and reporting the one that crosses significance inflates the false-positive rate despite a pre-registered outcome."
            ),
            "objectives": [
                (
                    "Write an analysis plan that fixes the estimand, analysis population, primary metric, estimator and covariates, missing-data handling, subgroups and decision rule."
                ),
                (
                    "Pre-specify a covariate adjustment and compute it, as cuped_theta and cuped_adjust do in Step 6 of the build, using only covariates measured before assignment."
                ),
                (
                    "Show by simulation that choosing the best of several analyses after seeing the data inflates the false-positive rate, while a single pre-specified analysis keeps it at α."
                ),
            ],
            "sections": [
                {
                    "title": "The parts of an analysis plan",
                    "body": (
                        "An analysis plan turns the registration's question into exact computations, so that two analysts given the plan and the data would produce the same numbers."
                        "\n\n"
                        "- The estimand: the population, the outcome and its time window, the comparison (treatment against which control) and the summary (difference in means, ratio, difference in proportions)."
                        "\n"
                        "- The analysis population: usually everyone randomised, analysed in the arm they were assigned to (intention to treat), with per-protocol or as-treated analyses as clearly labelled secondary analyses."
                        "\n"
                        "- The estimator and its standard error, matching the design: stratified for blocked designs, cluster-level for cluster-randomised ones."
                        "\n"
                        "- Covariates for adjustment, named in advance."
                        "\n"
                        "- Rules for missing outcomes, late data, outliers and exclusions."
                        "\n"
                        "- Subgroups, few and pre-specified, with the multiple-comparison correction."
                        "\n"
                        "- The decision rule, including guardrail metrics that must not get worse."
                        "\n\n"
                        "The best plans are written as code and run on simulated or A/A data before the experiment starts. That catches ambiguity (which timestamp defines the 7-day window?), proves that the analysis runs, and gives a reference result to compare with when the real data arrive. The integration in the build notebook does exactly that: run_experiment is the plan in executable form."
                    ),
                },
                {
                    "title": "Covariate adjustment, specified in advance",
                    "body": (
                        "Adjusting for a covariate that predicts the outcome removes noise without changing what is estimated, provided the covariate was measured before assignment. CUPED uses the outcome's own pre-period value x:"
                        "\n\n"
                        "    θ = cov(x, y) / var(x),  y_adj = y − θ (x − x̄)"
                        "\n\n"
                        "with θ and x̄ computed from all units of both arms. The variance of y_adj is var(y)(1 − ρ²), where ρ is the correlation of x and y, so the sample needed for a given precision falls by the same factor 1 − ρ². In Step 6 of the build, ρ = 0.818 predicts a variance ratio of 0.331 and the simulation gives 0.333; the power for the same customers rises from 0.301 to 0.696. CUPED is closely related to regression adjustment (ANCOVA) with a common slope for both arms."
                        "\n\n"
                        "Two rules keep adjustment honest. The covariate must not be affected by the treatment: adjusting for sessions measured during the test turned a true gain of 1.5 into an estimate of −6.234 in the build. And the covariate must be chosen before the results are seen, because trying several adjustment sets and keeping the most favourable one is a search over analyses like any other."
                    ),
                },
                {
                    "title": "Missing data, exclusions and outliers",
                    "body": (
                        "Most analysis disputes are about which data count, so the plan should settle them in advance."
                        "\n\n"
                        "- Exclusions. Exclude only on information available before assignment (test accounts, employees, users outside the target market). Excluding on post-assignment behaviour, such as users who bounced from the treated page, selects differently in the two arms and breaks the randomisation."
                        "\n"
                        "- Missing outcomes. Report the share missing in each arm. If the shares differ, the complete-case comparison may be biased, as the code in the lesson on validity threats shows. State in advance a primary method and a sensitivity analysis, for example bounds that assume the missing outcomes were all low or all high."
                        "\n"
                        "- Outliers. Heavy-tailed metrics such as revenue are often winsorised, capping values at a high percentile. Fix the percentile in advance and compute it on the pooled data from both arms, so that the cap cannot depend on which arm a large value is in."
                        "\n"
                        "- Late data. Outcomes that arrive after the analysis date, such as conversions attributed days later, need a fixed cut-off and the same window for every unit."
                        "\n\n"
                        "Each of these choices can move a borderline result across the significance line. Making them before the outcome data are seen means the choice cannot be influenced by the direction it would push the result."
                    ),
                },
                {
                    "title": "Decision rules and reporting",
                    "body": (
                        "An analysis plan ends with the rule that turns the estimate into an action. A typical rule for a product change is: ship if the sample-ratio check passes, the 95% interval for the primary metric lies above zero, and no guardrail metric (errors, latency, cancellations) is significantly worse. Such a rule is one-sided in effect, so its false-ship rate is about α/2 when there is no effect: 2.4% in the integration of the build, where the same design shipped in 80.9% of experiments with the effect it was sized for."
                        "\n\n"
                        "Some teams add a practical threshold, shipping only if the interval excludes effects too small to be worth the maintenance cost, which raises the bar above 'not zero'. Others use a cost-benefit calculation on the estimate. Any of these is defensible; what matters is that the rule is chosen before the data."
                        "\n\n"
                        "The report then follows the plan: the checks first, then the primary outcome with its estimate, interval and the decision, then secondary outcomes, then the deviations, then exploratory findings labelled as such. Reporting intervals rather than bare p-values lets readers see both the evidence against zero and the range of effects the data allow, which is what the next decision needs."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what CUPED does to the sample size",
                "body": (
                    "A team plans to detect a difference of δ = 1.5 in 28-day spend, whose standard deviation from historical data is σ = 30. Without adjustment, with α = 0.05 and 80% power,"
                    "\n\n"
                    "    n = 2 × 30² × 7.8489 / 1.5² = 6,279.1, rounded up to 6,280 per arm"
                    "\n\n"
                    "Pre-specifying CUPED with last month's spend as the covariate multiplies the variance, and so the sample size, by 1 − ρ²:"
                    "\n\n"
                    "- ρ = 0.5: factor 0.75, 4,710 per arm;"
                    "\n"
                    "- ρ = 0.7: factor 0.51, 3,203 per arm;"
                    "\n"
                    "- ρ = 0.9: factor 0.19, 1,194 per arm."
                    "\n\n"
                    "With a typical correlation of 0.7 between consecutive months, the experiment needs about half the customers, or half the duration, for the same power. The integration in the build notebook makes the same calculation with historical simulated data: a correlation of 0.851 cuts the requirement from 4,919 to 1,357 per arm."
                    "\n\n"
                    "The saving depends on the covariate being written into the plan before the experiment. An analyst who decides after the fact whether to apply CUPED, a log transform or winsorising is choosing among analyses, and the code below shows what that does to the error rate."
                ),
            },
            "code": {
                "title": "A pre-specified analysis versus the best of four",
                "source": _CODE_ANALYSIS_PLAN,
                "explanation": (
                    "Over 2,000 simulated A/A experiments, the pre-specified CUPED analysis rejects 5.4% of the time with a mean standard error of 0.852, against 1.482 for the unadjusted comparison: the same error rate with a much more precise estimate. Picking whichever of four reasonable analyses (unadjusted, CUPED, log-transformed, winsorised) gives the smallest p-value rejects 12.3% of the time, more than twice the nominal rate, even though every individual analysis is valid."
                ),
            },
            "practice": [
                (
                    "In the integration of the build notebook (Putting it together), replace stratified_difference with difference_in_means on the CUPED-adjusted outcome. How much do the ship rate and the coverage change on the fresh seeds, and why so little?"
                ),
                (
                    "In the snippet, add a fifth analysis, the difference in medians tested with a permutation test or a bootstrap standard error. Predict whether the best-of-analyses false-positive rate rises, then run it."
                ),
                (
                    "Draft the analysis-plan entries for a subscription experiment in which about 15% of customers will cancel before the 60-day outcome: the analysis population, the treatment of cancelled customers and one sensitivity analysis."
                ),
            ],
            "build_step": 6,
        },
    ],
    "references": [
        {"title": "NIST/SEMATECH e-Handbook: Design of Experiments", "url": "https://www.itl.nist.gov/div898/handbook/pri/pri.htm"},
        {"title": "Penn State STAT 503: Design of Experiments (free course notes)", "url": "https://online.stat.psu.edu/stat503/"},
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
    ],
    "capstone": {
        "title": "Design a randomised experiment",
        "brief": "Take a real product or operational decision and write a complete experimental design: unit and randomisation, arms and allocation, primary estimand and outcome, blocking or factorial structure where warranted, a power calculation with stated assumptions, blinding and contamination controls, and a pre-registered analysis plan.",
        "deliverables": [
            "A design document stating the estimand, randomisation procedure and allocation ratio",
            "A power calculation with the effect size, variability, alpha and attrition assumptions made explicit",
            "A pre-registration record and analysis plan fixing primary and secondary outcomes",
            "A simulated pilot that exercises the randomisation, attrition and analysis code",
        ],
        "rubric": [
            "The unit of randomisation matches the unit of treatment and analysis",
            "The power calculation states its effect size, variability, alpha and attrition assumptions",
            "Blocking, blinding and contamination controls are justified rather than boilerplate",
            "The analysis plan fixes exclusions, missing-data handling and the decision rule before collection",
        ],
    },
    "notebook_title": "Designing a randomised experiment",
    "from_scratch": {
        "title": "Build an experiment-design toolkit",
        "summary": (
            "You build the toolkit an analyst needs to design a randomised experiment and analyse it as designed: simple, complete, permuted-block and stratified assignment from recorded random numbers, a balance check, the difference in means with Neyman's standard error, the stratified estimator, power and sample size with allocation ratios and attrition, the sample-ratio check, cluster-level analysis, CUPED, a peeking simulation and the effects of a two-by-two factorial design. At the end you write a plan, run one simulated experiment from assignment to decision, and rerun it on 2,000 fresh seeds to check the power and false-positive rate the plan promised."
            "\n\n"
            "Every dataset is simulated, so the true effect is always known and each method can be judged by whether it recovers it: you watch a before-after comparison absorb a seasonal rise, an analysis that ignores the strata throw away the precision the design bought, sessions analysed as independent reject a true null a third of the time, and peeking turn a 5% test into a 21% one. You need the lessons on randomisation, blocking and power, and comfort with NumPy arrays and the normal distribution from Statistics Fundamentals."
        ),
        "notebook": {
            "path": "experimental-design/build_from_scratch.ipynb",
            "title": "Build it from scratch: an experiment-design toolkit",
            "description": (
                "A guided NumPy and SciPy notebook in eight steps with 21 functions to write, each checked against a hidden reference: randomisation and balance, the difference in means and interval coverage, blocked and stratified designs, power and sample size, A/A and sample-ratio checks, CUPED, peeking and factorial effects, ending with a simulated experiment run from plan to decision and checked on fresh seeds."
            ),
        },
        "estimated_minutes": 160,
        "steps": [
            {
                "title": "Simple and complete randomisation",
                "goal": (
                    "Assign units by simple and by complete randomisation from recorded uniform draws, and measure the chance imbalance any single randomisation leaves with the standardised mean difference."
                ),
                "you_write": [
                    "bernoulli_assignment(u, p)",
                    "complete_assignment(u, n_treated)",
                    "standardised_difference(x, treat)",
                ],
                "check": (
                    "Over 2,000 simple randomisations of 200 units the treated group ranges from 76 to 122 (standard deviation 7.08), while complete randomisation always gives 100; with 200 customers 47.5% of randomisations have |SMD| > 0.1 on pre-period spend, with 2,000 customers 2.9%."
                ),
            },
            {
                "title": "Difference in means and the control group",
                "goal": (
                    "Estimate the average treatment effect with Neyman's standard error and a normal interval, check the interval's coverage over the randomisation distribution, and compare a before-after comparison with a concurrent control."
                ),
                "you_write": [
                    "difference_in_means(y, treat, alpha)",
                    "interval_coverage(estimates, ses, truth)",
                ],
                "check": (
                    "For 500 simulated customers with true average effect 1.7935, 2,000 randomisations give a mean estimate of 1.7180 (Monte Carlo SE 0.0571) and 95.5% interval coverage; a before-after comparison reports 5.261 where the randomised comparison gives 1.744 for a true effect of 2.0."
                ),
            },
            {
                "title": "Blocked and stratified randomisation",
                "goal": (
                    "Keep arms balanced during sequential enrolment with permuted blocks, randomise within customer segments, and analyse the stratified design with the stratum-weighted estimator."
                ),
                "you_write": [
                    "permuted_blocks(u, block_size)",
                    "stratified_assignment(u, strata)",
                    "stratified_difference(y, treat, strata)",
                ],
                "check": (
                    "Blocks of 4 never let the running arm imbalance exceed 2 (simple randomisation: median 16, worst 48); the stratified design with the stratified analysis has estimate spread 1.196 and power 0.700 against 2.477 and 0.227 for complete randomisation, and the same design analysed as complete reports SE 2.507 and power 0.056."
                ),
            },
            {
                "title": "Power, sample size and allocation",
                "goal": (
                    "Compute power and the sample size for a declared effect, allocation ratio and attrition, confirm the power by simulation, price unequal allocation, and repair a mid-experiment ratio change with a stratified analysis."
                ),
                "you_write": [
                    "power_two_means(delta, sigma, n_t, n_c, alpha)",
                    "sample_size_two_means(delta, sigma, alpha, power, ratio, attrition)",
                ],
                "check": (
                    "Detecting 2.0 with σ = 20 needs 1,570 per arm (power 0.8001), and 2,000 simulated experiments reject 80.3% of the time; 10% attrition needs 1,745 per arm; a 2:1 ratio widens the SE by 6.07% and needs 3,533 units; a ratio change with drift gives a pooled false-positive rate of 0.685, and stratifying by week gives 0.056."
                ),
            },
            {
                "title": "A/A tests, the sample-ratio check and the unit of analysis",
                "goal": (
                    "Detect a broken experiment with the sample-ratio chi-square test, and analyse a customer-randomised experiment at the customer level so that an A/A test rejects at the nominal rate."
                ),
                "you_write": [
                    "srm_p_value(n_t, n_c, share)",
                    "cluster_difference(y, treat, cluster)",
                ],
                "check": (
                    "A logging bug that loses 694 treated users gives an SRM p-value of 5.89e-07 and an A/A 'effect' of 0.590; over 4,000 A/A tests, sessions analysed as units reject 32.0% of the time and customer means 5.7%; assigning sessions when the treatment carries over estimates 0.116 for a true 0.3."
                ),
            },
            {
                "title": "CUPED: variance reduction with a pre-period covariate",
                "goal": (
                    "Compute the CUPED coefficient and adjusted outcome from pre-period spend, measure the variance reduction against the 1 − ρ² prediction, and see what a post-treatment covariate does."
                ),
                "you_write": [
                    "cuped_theta(y, x)",
                    "cuped_adjust(y, x, theta)",
                ],
                "check": (
                    "Over 1,000 simulated experiments CUPED cuts the estimate's standard deviation from 1.042 to 0.601 and raises power from 0.301 to 0.696; with ρ = 0.818 the variance ratio is 0.333 against the predicted 0.331; adjusting for sessions during the test turns a true 1.5 into −6.234."
                ),
            },
            {
                "title": "Peeking and the stopping rule",
                "goal": (
                    "Compute an experiment's z-statistic at each interim look, measure how often A/A experiments cross 1.96 at any look, and calibrate a constant boundary that restores the 5% rate."
                ),
                "you_write": [
                    "sequential_z(y, treat, looks)",
                    "any_crossing_rate(z_paths, threshold)",
                ],
                "check": (
                    "Over 4,000 A/A experiments the false-positive rate is 5.7% with one look, 9.3% with 2, 15.5% with 5 and 20.9% with 10; a constant boundary of 2.589 keeps ten looks at 5%, with power 0.781 against 0.897 for one look and 631 users used on average instead of 1,000."
                ),
            },
            {
                "title": "Factorial effects",
                "goal": (
                    "Compute cell means, main effects, the interaction and their standard errors in a two-by-two design, and show that one-factor-at-a-time testing misses the best combination."
                ),
                "you_write": [
                    "cell_means(y, a, b)",
                    "factorial_effects(y, a, b)",
                ],
                "check": (
                    "With 400 simulated visitors per cell the algorithm's main effect is +0.412 (true +0.400) and the interaction −0.889 (true −0.800), with standard errors 0.101 and 0.203; one factor at a time ends at a mean of 10.6 while the best cell gives 10.8."
                ),
            },
        ],
        "outcome": (
            "A plan sized with CUPED needs 1,357 customers per arm instead of 4,919; on 1,000 fresh seeds with the planned effect of 1.5 it ships in 80.9% of experiments with 94.2% interval coverage, and on 1,000 seeds with no effect it ships in 2.4% (two-sided rejection 4.6%)."
        ),
    },
}
