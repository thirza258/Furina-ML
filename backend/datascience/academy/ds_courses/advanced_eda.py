"""Course 18: Advanced EDA.

See ``datascience.academy.ml_courses`` for the detailed lesson format and the
``from_scratch`` build. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_MULTIVARIATE = '''import numpy as np

rng = np.random.default_rng(1)
n = 4000
desktop = rng.random(n) < 0.5
price = np.where(desktop, rng.normal(80, 15, n), rng.normal(40, 10, n))   # desktop users browse dearer items
base = np.where(desktop, 0.30, 0.10)                                       # and convert more often
converted = (rng.random(n) < base - 0.003 * (price - np.where(desktop, 80, 40))).astype(float)

def corr(a, b):
    return np.corrcoef(a, b)[0, 1]

print(f"all sessions:  r(price, converted) = {corr(price, converted):+.3f}")
for name, rows in (("desktop", desktop), ("mobile", ~desktop)):
    print(f"{name:<8}       r(price, converted) = {corr(price[rows], converted[rows]):+.3f}")

R = np.corrcoef(np.column_stack([price, converted, desktop.astype(float)]), rowvar=False)
P = np.linalg.inv(R)
partial = -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])
print(f"partial r(price, converted | device) = {partial:+.3f}")
print("correlation matrix of price, converted, desktop:")
print(R.round(3))
'''

_CODE_SEGMENTATION = '''import numpy as np
from scipy import stats

def kmeans(X, k, rng, iters=50):
    centres = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        labels = ((X[:, None] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)
        centres = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centres[j] for j in range(k)])
    return labels, centres

def ari(a, b):
    t = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(t, (a, b), 1)
    c = lambda x: (x * (x - 1) / 2).sum()
    e = c(t.sum(1)) * c(t.sum(0)) / (len(a) * (len(a) - 1) / 2)
    return (c(t) - e) / ((c(t.sum(1)) + c(t.sum(0))) / 2 - e)

rng = np.random.default_rng(2)
noise = rng.normal(size=(600, 3))                                      # no segments at all
groups = np.vstack([rng.normal(m, 1, (200, 3)) for m in (0, 3, 6)])   # three real segments
for name, X in (("pure noise", noise), ("3 real groups", groups)):
    labels, _ = kmeans(X, 3, rng)
    p = [stats.f_oneway(*(X[labels == j, v] for j in range(3))).pvalue for v in range(3)]
    stab = []
    for _ in range(20):
        sample = X[rng.integers(0, len(X), len(X))]
        _, c = kmeans(sample, 3, rng)
        stab.append(ari(labels, ((X[:, None] - c[None]) ** 2).sum(axis=2).argmin(axis=1)))
    print(f"{name:<14} ANOVA p-values on the clustering variables: {', '.join(f'{x:.1e}' for x in p)}")
    print(f"{'':<14} bootstrap stability ARI: mean {np.mean(stab):.3f}, lowest {np.min(stab):.3f}")
'''

_CODE_CLUSTERED = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(3)
stores, per_store, icc, sims = 30, 40, 0.10, 2000
true_mean = 50.0
covered_naive = covered_cluster = 0
naive_se, cluster_se = [], []
for _ in range(sims):
    effects = rng.normal(0, np.sqrt(icc), stores)                     # between-store variance 0.1
    y = true_mean + np.repeat(effects, per_store) + rng.normal(0, np.sqrt(1 - icc), stores * per_store)
    se1 = y.std(ddof=1) / np.sqrt(len(y))                              # treats 1,200 customers as independent
    means = y.reshape(stores, per_store).mean(axis=1)
    se2 = means.std(ddof=1) / np.sqrt(stores)                          # treats 30 stores as the units
    t = stats.t.ppf(0.975, stores - 1)
    covered_naive += abs(y.mean() - true_mean) < 1.96 * se1
    covered_cluster += abs(y.mean() - true_mean) < t * se2
    naive_se.append(se1)
    cluster_se.append(se2)
deff = 1 + (per_store - 1) * icc
print(f"design effect 1 + (m - 1) ICC = {deff:.1f}; se should grow by sqrt({deff:.1f}) = {np.sqrt(deff):.2f}")
print(f"average se: naive {np.mean(naive_se):.4f}, store-level {np.mean(cluster_se):.4f}, ratio {np.mean(cluster_se) / np.mean(naive_se):.2f}")
print(f"95% intervals that cover the true mean: naive {covered_naive / sims:.1%}, store-level {covered_cluster / sims:.1%}")
'''

_CODE_ANOMALIES = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(4)
clean = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 300)
odd = rng.multivariate_normal([1.6, -1.6], [[0.02, 0], [0, 0.02]], 15)   # 15 similar records against the trend
X = np.vstack([clean, odd])
is_odd = np.arange(len(X)) >= 300
cutoff = stats.chi2.ppf(0.999, 2)

def d2(X, centre, cov):
    diff = X - centre
    return np.einsum("ij,ij->i", diff @ np.linalg.inv(cov), diff)

z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
print(f"|z| > 3 in either column: {np.sum((np.abs(z) > 3).any(axis=1) & is_odd)} of 15 odd records flagged")
classic = d2(X, X.mean(axis=0), np.cov(X, rowvar=False))
print(f"classical Mahalanobis: {np.sum((classic > cutoff) & is_odd)} of 15 flagged, {np.sum((classic > cutoff) & ~is_odd)} clean")

keep = np.argsort(classic)[: int(0.75 * len(X))]                     # C-steps: refit on the closest 75%
for _ in range(10):
    centre, cov = X[keep].mean(axis=0), np.cov(X[keep], rowvar=False)
    keep = np.argsort(d2(X, centre, cov))[: int(0.75 * len(X))]
robust = d2(X, centre, cov)
robust *= stats.chi2.ppf(0.5, 2) / np.median(robust)                  # rescale so the median matches chi-square
print(f"trimmed (robust) Mahalanobis: {np.sum((robust > cutoff) & is_odd)} of 15 flagged, {np.sum((robust > cutoff) & ~is_odd)} clean")
print(f"classical correlation {np.corrcoef(X, rowvar=False)[0, 1]:.2f}, trimmed {cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]):.2f}")

skewed = rng.lognormal(0, 1, 10_000)
zs = (skewed - skewed.mean()) / skewed.std()
print(f"lognormal column, no anomalies: |z| > 3 flags {np.mean(np.abs(zs) > 3):.2%} (0.27% for a normal one)")
'''

_CODE_REDUCTION = '''import numpy as np

def pca_shares(X):
    s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    return s ** 2 / np.sum(s ** 2)

def standardise(X):
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)

rng = np.random.default_rng(5)
n, p = 100, 10
noise_pc1 = [pca_shares(rng.normal(size=(n, p)))[0] for _ in range(500)]
print(f"pure noise, n={n}, p={p}: PC1 share {np.mean(noise_pc1):.3f} on average "
      f"(5th-95th percentile {np.percentile(noise_pc1, 5):.3f}-{np.percentile(noise_pc1, 95):.3f}); 1/p = {1 / p:.3f}")

F = rng.normal(size=(n, 2))                                  # two latent factors behind 10 columns
Z = standardise(F @ rng.normal(size=(2, p)) + rng.normal(size=(n, p)))
print("two-factor data, standardised, PC1-PC4 shares:", pca_shares(Z)[:4].round(3).tolist())

Z_units = Z.copy()
Z_units[:, 0] *= 100                                         # the same column recorded in units 100 times smaller
print(f"column 0 times 100, unstandardised: PC1 share {pca_shares(Z_units)[0]:.3f}; "
      f"standardised again: {pca_shares(standardise(Z_units))[0]:.3f}")

_, _, Vt = np.linalg.svd(Z, full_matrices=False)             # projection never lengthens a distance
i, j = rng.integers(0, n, 1000), rng.integers(0, n, 1000)
keep = i != j
full = np.linalg.norm(Z[i] - Z[j], axis=1)[keep]
plane = np.linalg.norm((Z[i] - Z[j]) @ Vt[:2].T, axis=1)[keep]
print(f"distance on PC1-PC2 / full distance over {keep.sum()} pairs: mean {np.mean(plane / full):.3f}, "
      f"max {np.max(plane / full):.3f}")
'''

_CODE_MISSINGNESS = '''import numpy as np

rng = np.random.default_rng(6)
n = 20_000
x = rng.normal(50, 10, n)                          # an observed driver, e.g. age
y = 20 + 0.8 * x + rng.normal(0, 8, n)             # the variable that goes missing, e.g. income
print(f"true mean of y: {y.mean():.2f}")
mechanisms = {
    "MCAR": rng.random(n) < 0.4,                                   # unrelated to anything
    "MAR": rng.random(n) < 1 / (1 + np.exp(-(x - 50) / 5)),        # depends on observed x
    "MNAR": rng.random(n) < 1 / (1 + np.exp(-(y - 60) / 5)),       # depends on y itself
}
print(f"{'':<6}{'missing':>8}{'SMD of x':>10}{'complete case':>15}{'regression on x':>17}")
for name, missing in mechanisms.items():
    obs = ~missing
    smd = (x[missing].mean() - x[obs].mean()) / np.sqrt((x[missing].var() + x[obs].var()) / 2)
    slope, intercept = np.polyfit(x[obs], y[obs], 1)
    filled = np.where(obs, y, intercept + slope * x)               # predict the missing y from x
    print(f"{name:<6}{missing.mean():8.1%}{smd:10.2f}{y[obs].mean():15.2f}{filled.mean():17.2f}")
'''

_CODE_CONDITIONAL = '''import numpy as np

# Pay (thousands of pounds) by education in two years
share = {2015: {"degree": 0.30, "no degree": 0.70}, 2025: {"degree": 0.45, "no degree": 0.55}}
mean = {2015: {"degree": 50.0, "no degree": 30.0}, 2025: {"degree": 48.0, "no degree": 29.0}}
overall = {yr: sum(share[yr][g] * mean[yr][g] for g in share[yr]) for yr in share}
print(f"overall mean: 2015 {overall[2015]:.2f}, 2025 {overall[2025]:.2f}, change {overall[2025] - overall[2015]:+.2f}")
comp = sum((share[2025][g] - share[2015][g]) * (mean[2025][g] + mean[2015][g]) / 2 for g in share[2015])
within = sum((mean[2025][g] - mean[2015][g]) * (share[2025][g] + share[2015][g]) / 2 for g in share[2015])
print(f"composition {comp:+.3f}, within groups {within:+.3f}, sum {comp + within:+.3f}")

# Same means, different spreads: the tails tell a different story
rng = np.random.default_rng(7)
a = rng.normal(40, 5, 5000)
b = rng.normal(40, 15, 5000)
for name, v in (("group A", a), ("group B", b)):
    print(f"{name}: mean {v.mean():.1f}, sd {v.std(ddof=1):.1f}, share above 60: {np.mean(v > 60):.2%}, "
          f"10th-90th percentile {np.percentile(v, 10):.1f}-{np.percentile(v, 90):.1f}")
'''

_CODE_SIMPSON = '''import numpy as np

# channel: (treatment conversions, treatment sessions, control conversions, control sessions)
table = {"email": (72, 800, 20, 200), "social": (4, 200, 24, 800)}
t_conv = sum(v[0] for v in table.values()); t_n = sum(v[1] for v in table.values())
c_conv = sum(v[2] for v in table.values()); c_n = sum(v[3] for v in table.values())
print(f"overall: treatment {t_conv / t_n:.1%}, control {c_conv / c_n:.1%}, difference {t_conv / t_n - c_conv / c_n:+.3f}")
total = t_n + c_n
adjusted = 0.0
for ch, (a, n1, c, n0) in table.items():
    d = a / n1 - c / n0
    adjusted += (n1 + n0) / total * d
    print(f"{ch:<7}: treatment {a / n1:.1%}, control {c / n0:.1%}, difference {d:+.3f}")
print(f"size-weighted within-channel difference: {adjusted:+.3f}")

# Randomised, no confounding: risk differences collapse, odds ratios do not
odds = lambda p: p / (1 - p)
p = {"low": (0.10, 0.30), "high": (0.70, 0.90)}            # (control, treated) conversion in two equal strata
for s, (p0, p1) in p.items():
    print(f"stratum {s:<4}: RD {p1 - p0:+.2f}, odds ratio {odds(p1) / odds(p0):.2f}")
m0, m1 = np.mean([v[0] for v in p.values()]), np.mean([v[1] for v in p.values()])
print(f"pooled      : RD {m1 - m0:+.2f}, odds ratio {odds(m1) / odds(m0):.2f}")
'''

_CODE_ITERATING = '''import numpy as np
from scipy import stats

def p_values(a, b):
    """Six defensible ways to compare two groups (one row per dataset): the forking paths."""
    ranks = stats.rankdata(np.hstack([a, b]), axis=1)
    return np.array([
        stats.ttest_ind(a, b, axis=1).pvalue,                                   # t-test
        stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue,                  # Welch
        stats.ttest_ind(np.log(a), np.log(b), axis=1).pvalue,                   # log scale
        stats.ttest_ind(np.sqrt(a), np.sqrt(b), axis=1).pvalue,                 # square-root scale
        stats.ttest_ind(ranks[:, :a.shape[1]], ranks[:, a.shape[1]:], axis=1).pvalue,   # t-test on ranks
        stats.mannwhitneyu(a, b, axis=1).pvalue,                                # ranks
    ])

rng = np.random.default_rng(9)
trials = 4000
a, b = rng.lognormal(3, 0.8, (trials, 120)), rng.lognormal(3, 0.8, (trials, 120))   # no real difference
explore = p_values(a[:, :60], b[:, :60])                  # 6 x trials p-values on the explore half
confirm = p_values(a[:, 60:], b[:, 60:])
chosen = explore.argmin(axis=0)                           # the analysis that looked best
rows = np.arange(trials)
print("each analysis alone, explore half:", (explore < 0.05).mean(axis=1).round(3).tolist())
print(f"smallest of the 6 p-values below 0.05:           {np.mean(explore[chosen, rows] < 0.05):.1%}")
print(f"the chosen analysis rerun on the held-out half:  {np.mean(confirm[chosen, rows] < 0.05):.1%}")
'''

_CODE_REPORTING = '''import numpy as np

rng = np.random.default_rng(10)
segments, true_lift, se, reports = 12, 0.02, 0.015, 5000
estimates = true_lift + rng.normal(0, se, (reports, segments))   # every segment truly gains 2 points
best = estimates.argmax(axis=1)                                  # the chart that gets presented
reported = estimates[np.arange(reports), best]
again = true_lift + rng.normal(0, se, reports)                   # the same segment measured again
print(f"true lift in every segment:                {true_lift:.3f}")
print(f"mean of all 12 estimates:                  {estimates.mean():.3f}")
print(f"most dramatic segment, as reported:        {reported.mean():.3f} ({reported.mean() / true_lift:.1f} times the truth)")
print(f"the same segment measured on fresh data:   {again.mean():.3f}")
print(f"reports whose chosen segment had z > 1.96: {np.mean(reported > 1.96 * se):.1%}")
print(f"segments with z > 1.96, all 12 shown:      {np.mean(estimates > 1.96 * se):.1%}")
'''

SPEC = {
    "number": 18,
    "id": 'advanced-eda',
    "title": 'Advanced EDA',
    "level": 'Intermediate',
    "track": 'Statistics',
    "description": "Exploratory analysis at an intermediate level is less about drawing more charts and more about choosing comparisons that can survive scrutiny. This course covers multivariate structure, segmentation and clustering, anomaly hunting, dimension reduction, missingness, conditional distributions, Simpson's paradox and the reporting habits that keep exploration honest.",
    "prerequisites": [
        'Introduction to Exploratory Data Analysis or equivalent.',
        'Statistical Inference or equivalent.',
    ],
    "prerequisite_courses": [
        'introduction-to-eda',
        'statistical-inference',
    ],
    "outcomes": [
        'Explore joint and conditional structure without treating marginal summaries as the whole story',
        'Segment observations and assess whether apparent clusters or anomalies are stable',
        "Recognise missingness patterns, confounding and reversals such as Simpson's paradox",
        'Report exploratory findings with provenance, uncertainty and a clear separation from confirmation',
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Multivariate exploration',
            "definition": 'Multivariate exploration examines how several variables vary together, using conditioning, faceting and correlation structure to separate marginal patterns from joint ones.',
            "application": 'Faceting a price-versus-conversion relationship by device and customer tenure reveals whether an apparent overall trend holds within each segment.',
            "pitfall": 'Reading a correlation matrix as a causal map ignores confounding and nonlinearity, and pairwise correlations can hide a strong relationship that reverses within groups.',
            "objectives": [
                'Compute a correlation matrix and a partial correlation matrix from the precision matrix, and say what each one conditions on.',
                'Use conditioning and faceting to tell a joint pattern from a marginal one, as Step 1 of the build does for support contacts and recency.',
                'Recognise when a pairwise correlation reflects a third variable or group membership, and name the extra view that would settle it.',
            ],
            "sections": [
                {
                    "title": 'From pairs to the joint distribution',
                    "body": (
                        'A marginal summary describes one variable on its own: its centre, spread and shape. A joint summary describes how several variables vary together. Most of what matters in a dataset lives in the joint distribution: which customers are both frequent and high-spending, whether a price effect differs between devices, whether two measurements that look related are both driven by a third.'
                        '\n\n'
                        'Multivariate exploration uses three moves.'
                        '\n\n'
                        '- Look at all pairs at once, with a correlation matrix or a scatterplot matrix, to find the strongest links and the variables that move together.'
                        '\n'
                        '- Condition: hold one variable fixed, or nearly fixed, and look again. With a categorical variable this means faceting, one panel per level with shared axes; with a numeric one it means bins, or a statistical adjustment such as partial correlation.'
                        '\n'
                        "- Compare the conditional view with the marginal one. A pattern that survives conditioning is a candidate for a direct link; one that disappears was carried by the conditioning variable; one that reverses is Simpson's paradox, the subject of Lesson 8."
                        '\n\n'
                        'The number of pairs grows quickly: p(p − 1)/2, so 28 pairs for 8 columns and 1,225 for 50. That is why a matrix, sorted by strength or by the change under conditioning, is a better starting point than a gallery of scatter plots.'
                    ),
                },
                {
                    "title": 'Partial correlation and the precision matrix',
                    "body": (
                        'The partial correlation of x and y given z is the correlation between the residuals of x and of y after each has been regressed on z. It measures the linear association that z does not explain. With a single conditioning variable it has a closed form in terms of the three pairwise correlations:'
                        '\n\n'
                        '    r_xy·z = (r_xy − r_xz · r_yz) / √((1 − r_xz²)(1 − r_yz²))'
                        '\n\n'
                        'The numerator removes the part of r_xy that the paths through z would produce; the denominator rescales to the variation left in x and y once z is known.'
                        '\n\n'
                        'With many conditioning variables, regressing every pair on all the others would be slow. The precision matrix P = R⁻¹, the inverse of the correlation matrix, gives every partial correlation at once:'
                        '\n\n'
                        '    ρ_ij·rest = −P_ij / √(P_ii · P_jj)'
                        '\n\n'
                        'Here rest means all the other columns. The minus sign is part of the formula, and forgetting it is the commonest error. A zero partial correlation means that, among linear relationships, i and j are connected only through the other columns. For multivariate normal data it means conditional independence; for other data it is a weaker statement, because a curved dependence can survive with a partial correlation of zero.'
                    ),
                },
                {
                    "title": 'What conditioning can and cannot tell you',
                    "body": (
                        'Conditioning is powerful because it removes the variation carried by the conditioning variable. It is not a causal analysis, and three traps are common.'
                        '\n\n'
                        '- Conditioning on a common cause removes a spurious link, which is usually what you want. Conditioning on a common effect, a collider, creates one: among customers who contacted support, those with few orders must have had some other reason, such as many returns, so orders and returns look negatively related even if they are unrelated in the population.'
                        '\n'
                        '- Conditioning on a variable that is itself a consequence of x, a mediator, removes part of the very relationship you care about.'
                        '\n'
                        '- Partial correlation is linear. Two variables linked by a U-shape, or linked only within one subgroup, can show a partial correlation near zero.'
                        '\n\n'
                        'Faceting has its own costs. Each panel holds fewer points, so the patterns in small panels are noisy, and with many panels some will look striking by chance. Shared axes are essential: a panel on its own scale can make a small difference look large.'
                        '\n\n'
                        'In practice, use the matrix to rank pairs, the partial correlations to suggest which links are direct, and faceted plots of the few pairs that matter to check shape, subgroups and outliers before believing either number.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: are support contacts driven by discounts?',
                "body": (
                    "A retailer's customer table shows that support contacts correlate with the share of orders that used a discount, r = 0.24. Should the support team worry about discount users? Two more correlations are available: support contacts with the return rate, 0.43, and discount share with the return rate, 0.46. Condition on returns:"
                    '\n\n'
                    '    numerator = 0.24 − 0.43 × 0.46 = 0.0422'
                    '\n'
                    '    denominator = √((1 − 0.43²)(1 − 0.46²)) = √(0.8151 × 0.7884) = 0.8016'
                    '\n'
                    '    r(support, discount · returns) = 0.0422 / 0.8016 = 0.053'
                    '\n\n'
                    'Given the return rate, the link between discounts and support nearly vanishes. Inverting the 3 × 3 correlation matrix and applying −P_ij / √(P_ii P_jj) gives the same 0.0526.'
                    '\n\n'
                    'The reading is that discount users contact support more mainly because they return more items, and returns generate contacts. The partial correlation does not prove that; returns could in principle be a collider here. But it points the next look at returns, not at discounts. Step 1 of the build finds the same pattern with all eight columns: support contacts and discount share correlate at 0.23, and given the other six columns at −0.004.'
                ),
            },
            "code": {
                "title": 'Faceting a price-conversion relationship by device',
                "source": _CODE_MULTIVARIATE,
                "explanation": 'Across all sessions, price and conversion correlate at +0.146, as if higher prices helped. Faceting by device reverses the sign: −0.126 on desktop and −0.097 on mobile. Desktop users browse dearer items (price and desktop correlate at 0.844) and convert more often, so the overall correlation mixes two groups. The partial correlation given device, −0.117, recovers the within-device direction from the precision matrix of three columns without drawing a single panel.',
            },
            "practice": [
                'In Step 1 of the build notebook, find the three pairs whose partial correlation is furthest from zero, and explain each in words using the column descriptions.',
                'Use the one-control formula to compute the partial correlation of x and y given z when r_xy = 0.5, r_xz = 0.7 and r_yz = 0.7; then simulate such data and check the value with partial_correlations from Step 1.',
                'Change the snippet so that price has no effect on conversion within each device. Predict the overall and the partial correlations before running it.',
                'Simulate a collider: draw orders and returns independently, keep only customers whose orders plus 20 times their return rate exceed a threshold, and report the correlation among the kept customers.',
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Segmentation',
            "definition": 'Segmentation divides observations into interpretable groups defined by behaviour, attributes or outcomes so that patterns can be compared across groups.',
            "application": 'Splitting customers by recency, frequency and monetary value lets an analyst check whether a churn pattern is concentrated in one high-value segment.',
            "pitfall": 'Choosing segment boundaries after seeing the outcome creates groups tailored to the result, and very fine segments produce unstable estimates that will not replicate.',
            "objectives": [
                'Distinguish rule-based segments, such as recency-frequency-monetary cut-offs, from data-driven segments found by k-means, and state the objective k-means minimises.',
                "Run Lloyd's algorithm from k-means++ starts and choose k with silhouettes, as Step 4 of the build does.",
                'Test whether segments are real with a shuffled-data null and bootstrap stability rather than with significance tests on the clustering variables.',
            ],
            "sections": [
                {
                    "title": 'Rules or data?',
                    "body": (
                        'A segmentation is useful when the groups are interpretable, large enough to act on and stable enough to recognise next month. There are two broad ways to build one.'
                        '\n\n'
                        'Rule-based segments are defined by thresholds chosen in advance. The classic retail example is RFM: score each customer on recency (days since the last purchase), frequency (number of purchases) and monetary value (spend), often in quintiles, and combine the scores. Rules are transparent and easy to apply to new customers, but the boundaries are arbitrary, and with quintiles on three dimensions there are 125 cells, most too small to compare.'
                        '\n\n'
                        "Data-driven segments let an algorithm find groups of similar customers. k-means is the standard first choice: fast, simple and easy to explain as 'each customer belongs to the nearest prototype'. Its answers depend on choices the analyst makes first: which columns, in which units, and how many groups."
                        '\n\n'
                        'Either way, define the segments from information available before the outcome you want to study. Segments drawn around the customers who churned will always show a strong churn difference, because that is how they were drawn.'
                    ),
                },
                {
                    "title": 'k-means: objective and algorithm',
                    "body": (
                        'k-means chooses centres μ_1, …, μ_k to minimise the inertia, the total squared distance from each point to its nearest centre:'
                        '\n\n'
                        '    J = Σ_i min_j ‖x_i − μ_j‖²'
                        '\n\n'
                        "Lloyd's algorithm alternates two steps, each of which can only lower J:"
                        '\n\n'
                        '1. Assign each point to its nearest centre.'
                        '\n'
                        '2. Move each centre to the mean of its assigned points, because the mean minimises the sum of squared distances within a group.'
                        '\n\n'
                        'It stops when no assignment changes. It always stops, but at a local minimum that depends on the start. k-means++ (Arthur and Vassilvitskii, 2007) improves the start: pick the first centre at random, then pick each next centre with probability proportional to D(x)², the squared distance to the nearest centre already chosen, so that the starting centres spread out. Running several starts and keeping the lowest inertia is standard practice.'
                        '\n\n'
                        'Each pass costs about n · k · p operations, so k-means scales to millions of rows. Because it uses squared Euclidean distance, it favours compact, roughly spherical groups of similar spread in the units supplied, which is why the columns are standardised first and why a long, thin or curved group is often split or merged wrongly.'
                    ),
                },
                {
                    "title": 'Choosing k and checking that segments are real',
                    "body": (
                        'Inertia always falls as k grows, so it cannot choose k on its own. The silhouette of a point compares a, its mean distance to its own cluster, with b, its mean distance to the nearest other cluster:'
                        '\n\n'
                        '    s = (b − a) / max(a, b)'
                        '\n\n'
                        'A mean silhouette near 1 means tight, well-separated groups. In Step 4 of the build the mean silhouette peaks at k = 3, at 0.366.'
                        '\n\n'
                        'Two further checks decide whether the groups are real rather than a convenient cut through a continuum.'
                        '\n\n'
                        "- A null comparison. Shuffle each column independently, which keeps every column's distribution but destroys the joint structure, and cluster again. k-means still returns k groups and the silhouette is still positive: about 0.10 in the build. The real data must beat that clearly."
                        '\n'
                        '- Stability. Refit on bootstrap resamples and compare the partitions with the adjusted Rand index. In the build, k = 3 gives a mean ARI of 0.993; k = 2 gives 0.909, with one resample as low as 0.158.'
                        '\n\n'
                        'What does not work is a significance test of whether the segments differ on the variables used to build them. k-means placed the boundaries to separate those variables, so the test succeeds even on noise, as the code below shows.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: k-means by hand on six customers',
                "body": (
                    'Six customers spent 120, 150, 180, 600, 650 and 900 pounds last year. Run k-means with k = 2 from the poorly chosen starting centres 120 and 150.'
                    '\n\n'
                    'Pass 1 assigns 120 to the first centre and the other five to the second, since 150 is nearer to 150 than to 120. The centres move to 120 and (150 + 180 + 600 + 650 + 900) / 5 = 496.'
                    '\n\n'
                    'Pass 2 assigns 120, 150 and 180 to the first centre and 600, 650 and 900 to the second. The centres move to 150 and 716.67.'
                    '\n\n'
                    'Pass 3 changes nothing, so the algorithm stops. The inertia is'
                    '\n\n'
                    '    (30² + 0² + 30²) + (116.67² + 66.67² + 183.33²) = 1,800 + 51,666.7 = 53,466.7'
                    '\n\n'
                    'The silhouette of the customer who spent 600 uses a = (50 + 300) / 2 = 175, the mean distance to the other two in its cluster, and b = (480 + 450 + 420) / 3 = 450, the mean distance to the other cluster, so s = (450 − 175) / 450 = 0.611. For 900, a = 275, b = 750 and s = 0.633.'
                    '\n\n'
                    'Had k-means++ chosen the starts, with 120 as the first centre, the second would be drawn with probabilities proportional to the squared distances 0, 900, 3,600, 230,400, 280,900 and 608,400: 900 with probability 0.541 and 150 with only 0.0008.'
                ),
            },
            "code": {
                "title": 'k-means on noise and on real groups',
                "source": _CODE_SEGMENTATION,
                "explanation": 'On 600 points of pure noise, k-means still returns three clusters, and one-way ANOVA says they differ on all three clustering variables with p-values of 4.6e-94, 4.4e-107 and 4.6e-06. Those tests are circular. Stability is not: refitting on 20 bootstrap resamples gives a mean ARI of 0.337 (lowest 0.175) for the noise, against 0.996 (lowest 0.990) for three real groups.',
            },
            "practice": [
                'In Step 4 of the build notebook, refit best_kmeans with k = 4, describe the extra segment from its profile, and use bootstrap_stability to decide whether it deserves a name.',
                'Compute by hand the k-means++ probabilities for the six customers of the worked example when the first centre is 900, and say which customer is most likely to become the second centre.',
                "Segment the build's customers with tertiles of recency_days, orders and basket (27 cells), and compare the result with the k-means segments using adjusted_rand_index.",
                'In the snippet, raise the noise to 10 dimensions and k to 5. Do the ANOVA p-values stay small? Does the stability ARI change?',
            ],
            "build_step": 4,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Clustered structure',
            "definition": 'Clustered structure is the tendency of observations to be more similar within groups such as stores, patients or regions than between them, which changes the effective sample size.',
            "application": 'Plotting outcomes by store and comparing within-store with between-store variation shows whether an apparent national trend is driven by a few locations.',
            "pitfall": 'Treating thousands of correlated events from one user as independent observations inflates the sample size and makes uncertainty look far smaller than it is.',
            "objectives": [
                'Estimate an intraclass correlation from a one-way ANOVA and interpret it as the share of variance that lies between clusters.',
                'Compute the design effect and the effective sample size, and use them to correct a naive standard error, as Step 7 of the build does for baskets by store.',
                'Choose the unit of analysis for a comparison, and say when ignoring clustering makes standard errors too small and when it can make them too large.',
            ],
            "sections": [
                {
                    "title": 'Why clusters change the sample size',
                    "body": (
                        "Customers of the same store share a neighbourhood, staff, stock and prices. Patients of the same hospital share doctors and protocols. Events from the same user share that user's habits. In each case the observations come in clusters, and two observations from one cluster resemble each other more than two from different clusters."
                        '\n\n'
                        'That resemblance means each extra observation from a cluster already well represented adds less new information than an observation from a new cluster. A thousand page views from one user say a lot about that user and little about users in general. The effective sample size, the number of independent observations that would carry the same information, can be far smaller than the row count.'
                        '\n\n'
                        'The total variance of an outcome splits into a between-cluster part, how much cluster means differ, and a within-cluster part, how much members of one cluster differ from their own mean. With ddof = 0 variances and cluster weights n_c / n, the split is exact:'
                        '\n\n'
                        '    total variance = Σ (n_c/n)(ȳ_c − ȳ)² + Σ (n_c/n) · var within c'
                        '\n\n'
                        'Clustered structure is about the first term. When it is a sizeable share of the total, questions about clusters, or about groups of clusters such as regions, have far fewer independent units than the data suggest.'
                    ),
                },
                {
                    "title": 'The ICC and the design effect',
                    "body": (
                        'The intraclass correlation is the share of variance between clusters, equivalently the correlation between two members of the same cluster:'
                        '\n\n'
                        '    ICC = σ²_between / (σ²_between + σ²_within)'
                        '\n\n'
                        'The one-way ANOVA estimate, ICC(1), uses the between and within mean squares MSB and MSW and an average cluster size m₀ that allows for unequal sizes:'
                        '\n\n'
                        '    ICC = (MSB − MSW) / (MSB + (m₀ − 1) · MSW)'
                        '\n\n'
                        'Sampling noise can make the estimate negative when the true ICC is close to zero.'
                        '\n\n'
                        'For the mean of n observations in clusters of size m, the variance is the independent-data variance multiplied by the design effect:'
                        '\n\n'
                        '    deff = 1 + (m − 1) · ICC,   n_eff = n / deff'
                        '\n\n'
                        'Each observation is correlated with its m − 1 cluster-mates, and each of those correlations adds ICC times the variance. Large clusters therefore turn a small ICC into a large design effect. In Step 7 of the build the ICC of basket value by store is only 0.067, but stores have about 83 explore customers each, so the design effect is 6.48 and 2,000 customers carry the information of about 309 independent ones for store-level questions. The standard error of a store-level comparison of baskets is about √6.48 ≈ 2.5 times what the naive formula gives. For the segment-standardised West-North comparison in the same step the factor is larger, about 3.6 (0.80 against about 2.9), partly because removing segment differences makes store differences a larger share of the variance that remains.'
                    ),
                },
                {
                    "title": 'Seeing clustered structure while exploring',
                    "body": (
                        'Clustered structure is easy to see once you look for it.'
                        '\n\n'
                        "- Plot the outcome by cluster, sorted by cluster mean, with each mean's interval. If the intervals barely overlap, the clusters differ; if the spread of cluster means is no wider than chance would give, the ICC is near zero."
                        '\n'
                        '- Compute the ICC for every outcome you care about. They differ: in the build, basket value has an ICC of 0.067 by store while churn has 0.001, so store matters for one and hardly at all for the other.'
                        '\n'
                        '- Check the hierarchy. Customers sit in stores, and stores in regions. A regional comparison rests on the number of stores per region, six in the build, not on the number of customers.'
                        '\n\n'
                        'Clustering is not always a nuisance: the between-cluster variation is often the interesting finding. A national trend driven by a few locations is a statement about clusters, and the right exploration compares within-cluster with between-cluster variation before attributing the trend to customers in general.'
                        '\n\n'
                        'When clustering matters, the next steps are cluster-level summaries, which are simple and honest, cluster-robust standard errors, or a mixed model with a random effect per cluster. With fewer than about 20 to 30 clusters, even cluster-robust standard errors are unreliable, and comparisons between a handful of clusters are best treated as descriptive.'
                    ),
                },
                {
                    "title": 'Which way the error goes',
                    "body": (
                        'Ignoring clustering does not always make standard errors too small; the direction depends on how the comparison varies relative to the clusters.'
                        '\n\n'
                        "- When the comparison is between clusters, such as region against region, store format against store format, or a treatment assigned to whole stores, positive ICC makes the naive standard error too small. Step 7 of the build gives a vivid case: West's standardised basket premium over North has z = 4.32 with customers as the unit, but Welch t = 1.17 and p = 0.273 with the six stores of each region as the unit."
                        '\n'
                        '- When the comparison is within clusters, such as two treatments randomised to customers inside every store in the same proportions, the store effect affects both arms equally and cancels from the difference. A naive analysis that leaves the store effect in the error term then overstates the noise, so its standard error is too large and the test loses power.'
                        '\n\n'
                        'The general rule is to analyse at the level at which the comparison varies. If the treatment, the region or the policy varies between clusters, the clusters are the units. If it varies within them, stratify or pair by cluster so that the cluster effect is removed rather than left as noise.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: how much information do 2,000 customers hold?',
                "body": (
                    'An analyst has 2,000 customers from 40 stores, 50 per store, and wants to know how precisely the data estimate the average basket across stores. The ICC of basket value by store is 0.04, which looks negligible.'
                    '\n\n'
                    '    deff = 1 + (50 − 1) × 0.04 = 2.96'
                    '\n'
                    '    n_eff = 2,000 / 2.96 = 676'
                    '\n'
                    '    standard error inflation = √2.96 = 1.72'
                    '\n\n'
                    'So the 2,000 customers carry the information of about 676 independent ones, and an interval computed as if they were independent is 1.72 times too narrow. If the same 2,000 customers came from 200 stores of 10, the design effect would be 1 + 9 × 0.04 = 1.36, an effective size of 1,471 and an inflation of only 1.17: with the same ICC, smaller clusters cost much less.'
                    '\n\n'
                    'Two lessons follow. First, a small ICC is not a reason to ignore clustering; what matters is (m − 1) · ICC. Second, when planning data collection for a question about stores, more stores with fewer customers each beat fewer stores with many customers.'
                ),
            },
            "code": {
                "title": 'Coverage of naive and store-level intervals',
                "source": _CODE_CLUSTERED,
                "explanation": 'With 30 stores of 40 customers and an ICC of 0.10, the design effect is 4.9, so standard errors should grow by a factor of 2.21. Across 2,000 simulated datasets the naive standard error averages 0.0288 and the store-level one 0.0634, a ratio of 2.20. The naive 95% interval covers the true mean only 64.0% of the time; the interval built from the 30 store means covers it 94.8% of the time.',
            },
            "practice": [
                'In Step 7 of the build notebook, compute icc_oneway by store for sessions and for satisfaction (respondents only), and the effective sample size of each with effective_sample_size.',
                'A dataset has 12,000 app events from 300 users, 40 per user. If the ICC of session length within users is 0.3, how many independent events is it worth, and what does that imply for a comparison of two user groups?',
                'Change the snippet to 120 stores of 10 customers with the same ICC. Predict the naive coverage before running it.',
                'Step 7 of the build finds an ICC of 0.001 for churn by store. Explain what that implies for the standard error of the trial comparison in Step 8, and how the answer would change if the trial had been offered store by store.',
            ],
            "build_step": 7,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Anomaly discovery',
            "definition": 'Anomaly discovery looks for observations that are unusual relative to a defensible model of typical behaviour, using univariate rules, residual checks or multivariate distances.',
            "application": 'A robust z-score or isolation forest flags suspicious transactions, after which the analyst checks whether each flag reflects a data error, a rare real event or fraud.',
            "pitfall": "Flagging points beyond a fixed number of standard deviations without checking the distribution's shape mostly finds skew and heavy tails rather than genuine anomalies.",
            "objectives": [
                'Compute squared Mahalanobis distances and a chi-square cutoff, and explain why a record can be unusual as a combination while ordinary in every column.',
                'Choose a defensible model of typical behaviour, such as one centre per segment, and count flags against the number expected by chance, as Step 5 of the build does.',
                'Recognise masking and swamping, and use a trimmed, robust covariance when anomalies may be numerous.',
            ],
            "sections": [
                {
                    "title": 'Unusual relative to what?',
                    "body": (
                        'An anomaly is an observation that a model of typical behaviour finds unlikely. Every anomaly rule has such a model, stated or not, and the model is the main decision.'
                        '\n\n'
                        '- A z-score beyond 3 assumes one roughly normal distribution per column.'
                        '\n'
                        "- The modified z-score and Tukey's IQR fences, from Course 12, assume a single bulk per column with tails that are not too heavy."
                        '\n'
                        '- A residual check assumes a regression model and asks which points it fits badly.'
                        '\n'
                        '- A multivariate distance assumes a centre and a covariance structure for all columns together.'
                        '\n\n'
                        'Univariate rules cannot see a record that is ordinary in each column and unusual as a combination: a customer with many orders but almost no website sessions, or full-price baskets bought with heavy discounting. They also cannot tell a long, legitimate tail from an anomaly. In Step 5 of the build the modified z-score flags 405 of 2,000 customers, 369 of them in the right tail of days since the last order, and finds none of the 12 planted bulk-buying accounts.'
                        '\n\n'
                        'Data that come in segments need a model per segment. A customer who is typical of the lapsing segment may look extreme against the overall average, and a customer who is strange for the deal segment may sit near the overall centre.'
                    ),
                },
                {
                    "title": 'The Mahalanobis distance',
                    "body": (
                        'The squared Mahalanobis distance of a point x from a centre μ with covariance Σ is'
                        '\n\n'
                        '    d² = (x − μ)ᵀ Σ⁻¹ (x − μ)'
                        '\n\n'
                        'With two standardised variables of correlation ρ it becomes'
                        '\n\n'
                        '    d² = (z₁² − 2ρ z₁ z₂ + z₂²) / (1 − ρ²)'
                        '\n\n'
                        'Points of equal d² lie on ellipses aligned with the correlation. A move along the correlation is cheap and a move across it is expensive: with ρ = 0.9, the point (1, −1) has d² = 20.0 while (2, 2) has d² = 4.21.'
                        '\n\n'
                        'Three properties make it practical.'
                        '\n\n'
                        '- It is affine invariant: rescaling or rotating the columns, including standardising them, leaves d² unchanged.'
                        '\n'
                        '- For multivariate normal data with known μ and Σ, d² follows a χ² distribution with p degrees of freedom, so a cutoff at the 99.9th percentile, 26.12 for p = 8, flags about 0.1% of clean rows by design: about 2 in 2,000. With μ and Σ estimated from the same rows the χ² is an approximation.'
                        '\n'
                        "- With skewed columns, counts or mixtures, many more clean rows exceed the cutoff. In the build's fresh samples the within-segment rule flags about 14 ordinary customers per 2,000, so the cutoff is a screening threshold to set by review capacity, not a significance level."
                    ),
                },
                {
                    "title": 'Masking, swamping and robust estimates',
                    "body": (
                        'The mean and covariance used in d² are estimated from the data, anomalies included. When anomalies are few and scattered this hardly matters. When they are numerous or form a group, two failures appear.'
                        '\n\n'
                        '- Masking: the anomalies inflate the covariance in their own direction and pull the centre towards themselves, so their own distances shrink below the cutoff.'
                        '\n'
                        '- Swamping: the distorted centre and covariance push ordinary points beyond the cutoff.'
                        '\n\n'
                        'A robust estimate fits the centre and covariance to the bulk of the data only. The minimum covariance determinant (MCD) estimator looks for the subset of h points, often 75%, whose covariance has the smallest determinant. Its fast algorithm repeats a concentration step: compute distances with the current estimate, keep the h closest points, refit, and repeat until the subset stops changing.'
                        '\n\n'
                        'The covariance of the closest h points underestimates the spread of the whole bulk, because it was fitted to the most central points, so on its own it would flag too many. Rescale it, for instance so that the median d² equals the median of χ²_p, before applying a cutoff.'
                        '\n\n'
                        "In the code below, 15 similar records placed against a correlation of 0.8 drag the classical correlation down to 0.64 and hide 13 of themselves; the trimmed estimate recovers a correlation of 0.83 and flags all 15. scikit-learn's MinCovDet implements the full estimator."
                    ),
                },
                {
                    "title": 'From flag to finding',
                    "body": (
                        'A flag starts an investigation; it does not end one. Each flagged record has three broad explanations, and the evidence for each is different.'
                        '\n\n'
                        '1. A data error: a unit mix-up, a test account, a duplicated import. Look for impossible values, round numbers and flags that cluster on one date or one source.'
                        '\n'
                        "2. A rare but real case: a large family, a business buying for an office. Look at the record's history and at similar records just below the cutoff."
                        '\n'
                        '3. Misuse or fraud: look for coordinated patterns, such as several accounts with the same unusual profile created at the same time.'
                        '\n\n'
                        'Isolation forests offer a different model of typical behaviour: they build random trees that split on random columns at random thresholds and score each point by how few splits it takes to isolate it. They need no covariance and handle mixed shapes, but their scores are harder to explain to the person reviewing a flag than a distance from a segment centre.'
                        '\n\n'
                        "Whatever the rule, record each flagged record's decision in a log, never delete records silently, and report how many flags were reviewed and what they turned out to be. The number of flags a rule produces should match the capacity to review them."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: the customer who is ordinary twice',
                "body": (
                    'Orders and website sessions correlate at ρ = 0.9 in a customer segment, with standard deviations of 5 orders and 4 sessions a month. Customer A has 5 more orders than the segment average and 4 fewer sessions: standardised, z = (1, −1). Customer B is 2 standard deviations above average on both: z = (2, 2).'
                    '\n\n'
                    'Univariate rules see A as unremarkable, one standard deviation off in each column, and B as the more extreme customer. The Mahalanobis distance says the opposite:'
                    '\n\n'
                    '    d²(A) = (1 − 2 × 0.9 × 1 × (−1) + 1) / (1 − 0.81) = 3.8 / 0.19 = 20.0'
                    '\n'
                    '    d²(B) = (4 − 2 × 0.9 × 4 + 4) / 0.19 = 0.8 / 0.19 = 4.21'
                    '\n\n'
                    'With two variables the 99.9% cutoff of χ²₂ is 13.82, so A is flagged and B is not. Even C at z = (3, 3), far out in both columns, has d² = 9.47 and stays below the cutoff, because heavy users of one kind are heavy users of the other. A broke the pattern: many orders without the sessions that usually come with them, which is exactly the profile of the bulk-buying accounts planted in Step 5 of the build.'
                ),
            },
            "code": {
                "title": 'Masking: classical versus trimmed covariance',
                "source": _CODE_ANOMALIES,
                "explanation": 'Fifteen similar records sit against a correlation of 0.8 among 300 clean points. A z-score beyond 3 in either column flags none of them. The classical Mahalanobis distance flags only 2 of 15, because they pull the correlation down to 0.64. Ten concentration steps on the closest 75% restore a correlation of 0.83, and the rescaled robust distance flags all 15 and no clean point. On a skewed lognormal column without anomalies, |z| > 3 flags 1.88% of values instead of 0.27%.',
            },
            "practice": [
                "In Step 5 of the build notebook, write a version of segment_mahalanobis that uses the trimmed covariance from this lesson's snippet, and compare the planted accounts found and the other customers flagged with the classical version.",
                'For the worked example, find every point on the line z₂ = −z₁ that the 99.9% cutoff flags.',
                'In the snippet, move the 15 odd records to (2.5, 2.5), along the correlation. Which methods flag them now, and why?',
                'List the flagged customers of Step 5 that are not planted, and for the two with 8 support contacts write down what you would check in their records before deciding anything.',
            ],
            "build_step": 5,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Dimensionality reduction for EDA',
            "definition": 'Dimensionality reduction projects many variables into a low-dimensional space so that dominant structure, clusters and outliers can be seen, while distorting distances in the process.',
            "application": 'PCA on standardised sensor readings reveals whether operating regimes separate, and a UMAP embedding helps locate groups that deserve a closer univariate look.',
            "pitfall": 'Interpreting the absolute distances or cluster sizes of a nonlinear embedding such as t-SNE or UMAP as meaningful ignores that these methods preserve neighbourhoods, not global geometry.',
            "objectives": [
                'Compute principal components through the singular value decomposition, and read loadings, explained variance and scores.',
                'Decide how many components to keep with parallel analysis, and explain why noise alone gives a first component share above 1/p, as in Step 3 of the build.',
                'Explain what linear projections and nonlinear embeddings such as t-SNE and UMAP preserve and what they distort.',
            ],
            "sections": [
                {
                    "title": 'What PCA keeps',
                    "body": (
                        'Principal component analysis rotates the data so that the first axis points in the direction of greatest variance, the second in the direction of greatest remaining variance at right angles to the first, and so on. For exploration it does two jobs: it summarises how the columns co-vary in a few directions, and it gives a two-dimensional map of the rows.'
                        '\n\n'
                        'With the centred data written as X_c = U Σ Vᵀ, its singular value decomposition:'
                        '\n\n'
                        '- the rows of Vᵀ are the principal directions, and their entries, the loadings, say how much each column contributes;'
                        '\n'
                        '- λ_k = σ_k² / (n − 1) is the variance along direction k, and λ_k / Σλ is its share of the total;'
                        '\n'
                        "- the scores X_c V = U Σ are each row's coordinates on the new axes."
                        '\n\n'
                        'PCA maximises variance, so it depends on units. A column measured in days with a variance of 1,195 swamps one measured as a share with a variance of 0.045: in Step 3 of the build the raw-unit PC1 has a loading of 0.975 on recency, close to the recency axis itself, and claims 59.7% of the variance. Standardising every column first makes PCA analyse correlations, and then the eigenvalues sum to p. Standardise unless the columns share a meaningful unit.'
                        '\n\n'
                        'Signs are arbitrary: v and −v describe the same axis. Fix a convention, such as making the largest loading positive, before comparing results.'
                    ),
                },
                {
                    "title": 'How many components?',
                    "body": (
                        'The share explained by a component has to be judged against what noise would give. If p standardised columns were independent, every eigenvalue would be 1 in an infinite sample. In a finite sample the eigenvalues spread out: the largest exceeds 1 and the smallest falls below, purely by chance. In the code below, 100 rows of 10 independent columns give a first component explaining 16.0% of the variance on average, not 10%.'
                        '\n\n'
                        'Three rules are common.'
                        '\n\n'
                        '- Keep eigenvalues above 1 (the Kaiser rule). Simple, but it ignores the chance spread, so it tends to keep noise components when n is small relative to p.'
                        '\n'
                        '- Look for an elbow in the scree plot of eigenvalues. Useful, but subjective.'
                        '\n'
                        "- Parallel analysis (Horn, 1965). Simulate the null by shuffling each column independently, which keeps the columns' distributions and destroys their relationships, compute the eigenvalues of many shuffles, and keep the leading components whose eigenvalues beat a high quantile of the shuffled ones at the same rank."
                        '\n\n'
                        'In Step 3 of the build the shuffled data reach eigenvalues of 1.119 and 1.079 at ranks 1 and 2 by chance alone. The customers give 3.127 and 2.218, then 0.842 at rank 3, so parallel analysis keeps two components, which together explain 66.8% of the variance.'
                    ),
                },
                {
                    "title": 'Reading a projection honestly',
                    "body": (
                        'A PCA plot of the first two components is a shadow of the data on a plane, and shadows mislead in predictable ways.'
                        '\n\n'
                        '- Distances shrink. Projection can only shorten the distance between two points, never lengthen it. Points that look close may differ strongly on the components left out; in the code below the distance on the plane averages 62% of the full distance.'
                        '\n'
                        '- Groups can overlap in the plane yet be separate in the full space, when the direction that separates them carries little variance. The reverse cannot happen: groups that are separated in a projection are separated in the full space too.'
                        '\n'
                        '- The axes are combinations of columns. Read the loadings before naming an axis, and remember that a loading of 0.3 on one of eight standardised columns is moderate, not small.'
                        '\n\n'
                        "Nonlinear embeddings such as t-SNE (van der Maaten and Hinton, 2008) and UMAP (McInnes and colleagues, 2018) bend the space to keep each point's nearest neighbours close. They reveal local groups that a linear projection can hide, but they do not preserve global geometry: the sizes of clusters on the map, the gaps between them and their relative positions depend on tuning settings such as perplexity or the number of neighbours, and on the random seed."
                        '\n\n'
                        'Use an embedding as a map for finding groups and odd points, then go back to the original variables to describe what you found.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: two correlated columns',
                "body": (
                    'Two standardised columns, orders and sessions, have correlation 0.8. Their correlation matrix has eigenvalues'
                    '\n\n'
                    '    λ₁ = 1 + 0.8 = 1.8,   λ₂ = 1 − 0.8 = 0.2'
                    '\n\n'
                    'with directions (1, 1)/√2 and (1, −1)/√2. PC1, the sum of the two standardised columns, explains 1.8 / 2 = 90% of the variance: it measures overall activity. PC2, the difference, explains 10%: it measures whether a customer orders more or less than their visits would suggest.'
                    '\n\n'
                    "Now take two customers whose standardised profiles differ by (1, −1): one orders a standard deviation more and visits a standard deviation less than the other. Their full distance is √2 = 1.414. On PC1 they project to the same point, distance 0, because (1, −1) is at right angles to (1, 1). All of their difference sits on PC2, the component that a 'keep 90% of the variance' rule would throw away."
                    '\n\n'
                    'This is the shadow problem in miniature, and it connects to Lesson 4: unusual combinations live in the low-variance directions. The planted bulk buyers of the build, with many orders and few sessions, sit in the middle of the PC1-PC2 plot, between the segments and nowhere near its edges, yet stand out on the Mahalanobis distance, which weights every direction by the inverse of its variance.'
                ),
            },
            "code": {
                "title": 'Noise, units and distances in PCA',
                "source": _CODE_REDUCTION,
                "explanation": 'On 100 rows of 10 independent columns, PC1 explains 16.0% of the variance on average (5th to 95th percentile 14.6% to 17.7%), well above 1/p = 10%. With two real factors the standardised shares are 0.338, 0.18, 0.116 and 0.087. Multiplying one column by 100 makes the unstandardised PC1 claim 99.9%; standardising restores 0.338. On the PC1-PC2 plane, distances average 62.1% of the full distance and never exceed it (maximum 98.2%).',
            },
            "practice": [
                'In Step 3 of the build notebook, run n_components_parallel with quantile 0.5 and with 0.99. Does the number of components kept change, and why?',
                "Colour the build's PC1-PC2 scatter plot by the segments of Step 4. Which segment lies furthest along PC1, and which loadings explain that?",
                'Compute the eigenvalues of a 3 × 3 correlation matrix with every off-diagonal entry equal to 0.5, and the share of variance explained by PC1.',
                'In the snippet, increase n from 100 to 1,000 with p = 10. Predict how the noise PC1 share changes before running it.',
            ],
            "build_step": 3,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Missingness patterns',
            "definition": 'Missingness patterns describe which values are absent and whether absence is unrelated to the data, explained by observed variables, or caused by the missing value itself.',
            "application": 'Grouping rows by their combination of missing fields often reveals that one column is missing only for a particular source system or time period.',
            "pitfall": 'Dropping every row with any missing value can remove a systematic subgroup and turn a representative dataset into a biased one.',
            "objectives": [
                'Define data missing completely at random, at random and not at random, and say which of these the observed data can and cannot distinguish.',
                'Compare the rows with and without a missing value using standardised mean differences, as Step 2 of the build does for the satisfaction survey.',
                'Correct a complete-case estimate by post-stratification or regression under a stated missing-at-random assumption, and explain what remains if the data are missing not at random.',
            ],
            "sections": [
                {
                    "title": 'Three mechanisms',
                    "body": (
                        "Rubin's classification describes why values are missing, and each mechanism has different consequences."
                        '\n\n'
                        '- Missing completely at random (MCAR): the chance that a value is missing has nothing to do with the data, observed or not. A sensor that drops one reading in fifty at random is an example. The complete cases are then a random subsample: estimates lose precision but not accuracy.'
                        '\n'
                        '- Missing at random (MAR): the chance depends only on observed variables. Survey response that falls with days since the last order, which is recorded for everyone, is an example. Complete-case means are then biased whenever the observed driver is related to the variable of interest, but the bias can be removed with the observed driver.'
                        '\n'
                        '- Missing not at random (MNAR): the chance depends on the missing value itself, even after allowing for everything observed. Dissatisfied customers declining to rate their satisfaction is the classic case. No method using only the observed data removes this bias without an assumption about how the missing values differ.'
                        '\n\n'
                        "The names are easy to misread: 'missing at random' does not mean random in the everyday sense; it means random once the observed variables are taken into account. In practice one dataset often mixes mechanisms, and the useful question is which variables explain the missingness and whether those variables also explain the outcome."
                    ),
                },
                {
                    "title": 'What the observed data can show',
                    "body": (
                        'The observed data can rule out MCAR but cannot distinguish MAR from MNAR.'
                        '\n\n'
                        'To check MCAR, compare the rows with the value missing to the rows with it observed, on every other column. The standardised mean difference puts all columns on one scale:'
                        '\n\n'
                        '    d = (mean_missing − mean_observed) / √((s²_missing + s²_observed) / 2)'
                        '\n\n'
                        "A common rule of thumb treats |d| above 0.1 as a noticeable difference. In Step 2 of the build, customers without a satisfaction score ordered longer ago (d = +0.69 on days since the last order) and less often (−0.48), so the survey answers are not MCAR. Other tools ask the same question: a logistic regression of the missingness indicator on the observed columns, the missingness patterns of Course 12, or Little's test of MCAR for numeric data."
                        '\n\n'
                        'Why can MAR and MNAR not be told apart? Because the evidence that would separate them, the missing values, is missing. If response depends on recency (MAR) and satisfaction is lower among inactive customers, the respondents look happier than everyone; if response depends on satisfaction itself (MNAR), they look happier too. Both produce the same kind of observed imbalance, as the code below shows: the standardised difference on the observed driver is large under both mechanisms.'
                    ),
                },
                {
                    "title": 'Corrections and their assumptions',
                    "body": (
                        'Under MAR, the observed drivers of missingness carry the information needed to correct estimates. Three corrections are common.'
                        '\n\n'
                        '- Post-stratification or weighting. Split the rows into strata by the drivers, average the observed values within each stratum, and weight each stratum by its share of all rows:'
                        '\n\n'
                        '    mean_post = Σ_h (N_h / N) · mean of observed values in stratum h'
                        '\n\n'
                        'Equivalently, weight each respondent by one over the response rate of their stratum. In Step 2 of the build this moves the satisfaction mean from 7.18 to 6.87, against a true 6.92.'
                        '\n'
                        '- Regression imputation. Model the variable on the drivers using the complete cases and predict the missing values. It corrects the mean under MAR but understates the spread, since every imputed value sits on the regression line.'
                        '\n'
                        '- Multiple imputation. Draw several plausible values for each missing one, analyse each completed dataset, and combine the results so that the uncertainty from imputation is included.'
                        '\n\n'
                        'Each correction is only as good as its assumption. Under MNAR, report a sensitivity analysis instead of a single number: shift the imputed values by plausible amounts, say half a point lower, and show how the conclusion changes.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: a satisfaction survey that inactive customers ignore',
                "body": (
                    'A retailer surveys 1,000 customers. 600 are active and 400 inactive. Active customers answer 65% of the time and score 7.6 on average; inactive customers answer 20% of the time and score 5.5. Within each group, answering is unrelated to the score, so the data are MAR given activity.'
                    '\n\n'
                    '390 active and 80 inactive customers answer, so respondents are 390 / 470 = 83.0% active, although only 60% of customers are. The complete-case mean is'
                    '\n\n'
                    '    (390 × 7.6 + 80 × 5.5) / 470 = 3,404 / 470 = 7.24'
                    '\n\n'
                    'Post-stratification restores the true mix:'
                    '\n\n'
                    '    0.6 × 7.6 + 0.4 × 5.5 = 4.56 + 2.20 = 6.76'
                    '\n\n'
                    "The complete-case mean overstates satisfaction by 0.48 points. Nothing about the respondents' answers was wrong; the error came entirely from who answered."
                    '\n\n'
                    'Now suppose instead that within each group the least satisfied customers answer less often. The post-stratified 6.76 would then still be too high, and nothing in the 470 answers could reveal by how much. The honest report gives 6.76 under the stated assumption and adds a sensitivity range.'
                ),
            },
            "code": {
                "title": 'Complete cases under MCAR, MAR and MNAR',
                "source": _CODE_MISSINGNESS,
                "explanation": 'The true mean of y is 60.00. Under MCAR (39.3% missing) the observed x hardly differs between missing and observed rows (SMD 0.01), and complete cases give 59.99. Under MAR (49.7% missing, SMD 1.53) complete cases give 55.15, and predicting the missing y from x restores 59.98. Under MNAR (49.9% missing) the SMD of x is 1.00, a similar warning, but regression on x only reaches 55.54: the observed data cannot fix it.',
            },
            "practice": [
                'In Step 2 of the build notebook, run missingness_shift for satisfaction within the 0-14 days recency band only. Are the standardised differences smaller than for all customers, and what does that suggest about MAR within bands?',
                'Recompute the worked example when inactive customers answer 40% of the time instead of 20%. How large is the complete-case error now?',
                'In the snippet, make the MNAR mechanism depend on y − 0.8x, the part of y that x does not explain. What happens to the SMD of x and to the regression correction?',
                'Write the sentence you would put in a report next to the post-stratified satisfaction mean of Step 2, including its assumption.',
            ],
            "build_step": 2,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Conditional distributions',
            "definition": "A conditional distribution describes one variable's distribution within levels of another, revealing changes in centre, spread and shape that a marginal summary averages away.",
            "application": 'Comparing income distributions within education levels shows whether a national shift comes from changing composition or changing pay within groups.',
            "pitfall": 'Overlaying raw-count histograms by group and declaring the groups similar ignores differing sample sizes and can hide a spread difference that matters more than the mean.',
            "objectives": [
                'Summarise a variable within strata with counts, centres, spreads and quantiles instead of a single marginal summary.',
                'Separate a difference in means into composition and within-group parts, and compare groups at a common mix by direct standardisation, as Step 6 of the build does.',
                'Spot differences in spread and tails that a comparison of means hides, and compare distributions of unequal-sized groups on a fair scale.',
            ],
            "sections": [
                {
                    "title": 'The marginal is a mixture of conditionals',
                    "body": (
                        "The conditional distribution of y given a stratum h is the distribution of y among the rows in h. The marginal distribution of y, over all rows, is a mixture of the conditional ones, each weighted by its stratum's share. For means:"
                        '\n\n'
                        '    ȳ = Σ_h w_h · ȳ_h'
                        '\n\n'
                        'The same holds for the whole distribution: the overall histogram is the sum of the stratum histograms.'
                        '\n\n'
                        "This has a practical consequence. A change in the overall mean, or a difference between two groups' overall means, can come from two sources: different stratum shares w_h, a change of composition, or different stratum means ȳ_h, a change within groups. The overall numbers cannot say which. National average pay can rise because more people hold well-paid jobs even while pay falls in every job; a region's average basket can look high because it has many loyal customers, not because any customer spends more there."
                        '\n\n'
                        'Conditional summaries also reveal what the overall summary averages away. In Step 6 of the build, the middle 80% of basket values runs from £67.1 to £108.3 for loyal customers, £30.2 to £53.5 for deal customers and £42.1 to £74.2 for lapsing ones. The overall distribution is a blend of three quite different ones, and its mean describes none of them.'
                    ),
                },
                {
                    "title": 'Composition and within-group change',
                    "body": (
                        'Two tools turn the mixture formula into a comparison.'
                        '\n\n'
                        "Direct standardisation applies one standard set of weights w*_h to every group's stratum means:"
                        '\n\n'
                        '    ȳ_g(std) = Σ_h w*_h · ȳ_gh'
                        '\n\n'
                        "Differences between standardised means are free of composition. The choice of standard matters: the levels always change with it, and when the groups' within-stratum differences vary across strata, the gaps change too. Common standards are the pooled population or one reference group; state which you used. Standardisation needs a mean for every group in every stratum, so strata must not be too thin."
                        '\n\n'
                        'The Kitagawa decomposition (Kitagawa, 1955) splits a difference between groups a and b exactly into two parts:'
                        '\n\n'
                        '    ȳ_a − ȳ_b = Σ_h (w_ah − w_bh)(ȳ_ah + ȳ_bh)/2 + Σ_h (ȳ_ah − ȳ_bh)(w_ah + w_bh)/2'
                        '\n\n'
                        'The first sum is the composition part: differences in mix, valued at average stratum means. The second is the within-group part: differences in stratum means, weighted by the average mix. Expanding the products shows that the two parts add up to the raw difference.'
                        '\n\n'
                        "In the build, West's raw mean basket is £5.18 below North's; the decomposition attributes −8.57 to composition, because North has many more loyal customers, and +3.39 to higher baskets within segments."
                    ),
                },
                {
                    "title": 'Comparing whole distributions',
                    "body": (
                        'Means are only one feature of a conditional distribution. Two groups with the same mean can differ in spread, skewness or the share of extreme values, and those differences often matter more for decisions: a delivery service with the same average time but a longer tail of late deliveries will lose more customers.'
                        '\n\n'
                        'Useful views of conditional distributions:'
                        '\n\n'
                        '- Quantiles by group (the 10th, 25th, 50th, 75th and 90th percentiles), printed with the group counts.'
                        '\n'
                        '- Box plots side by side, or empirical cumulative distribution functions overlaid, which compare whole shapes without binning.'
                        '\n'
                        "- Histograms on a density scale, so that the areas of each group's bars sum to one. Overlaid histograms of raw counts compare group sizes as much as shapes: a group of 5,000 will dwarf a group of 500 even if their shapes are identical."
                        '\n'
                        '- Tail shares: the fraction of each group beyond a threshold that matters, such as baskets above £100.'
                        '\n\n'
                        'Conditional quantiles have sampling error too, and more of it in the tails: a 90th percentile from 40 rows rests on the top four values. Print the count beside every conditional summary, and treat a striking difference in a small stratum as a lead rather than a finding.'
                    ),
                },
            ],
            "example": {
                "title": "Worked example: pay rose while every group's pay fell",
                "body": (
                    "In 2015, 30% of a workforce held degrees and earned £50,000 on average; the other 70% earned £30,000. By 2025, 45% held degrees and earned £48,000; the other 55% earned £29,000. Both groups' pay fell, yet the overall mean rose:"
                    '\n\n'
                    '    2015: 0.30 × 50 + 0.70 × 30 = 36.00 thousand'
                    '\n'
                    '    2025: 0.45 × 48 + 0.55 × 29 = 37.55 thousand'
                    '\n\n'
                    'The Kitagawa decomposition of the +1.55 change:'
                    '\n\n'
                    '    composition = (0.45 − 0.30)(48 + 50)/2 + (0.55 − 0.70)(29 + 30)/2 = 7.350 − 4.425 = +2.925'
                    '\n'
                    '    within groups = (48 − 50)(0.45 + 0.30)/2 + (29 − 30)(0.55 + 0.70)/2 = −0.750 − 0.625 = −1.375'
                    '\n\n'
                    'The two parts add up to +1.55. More people moved into the better-paid group, adding £2,925 to the average, while pay within groups fell, removing £1,375. Standardised to the 2015 mix, 2025 pay would have been 0.30 × 48 + 0.70 × 29 = 34.70 thousand, £1,300 below 2015.'
                    '\n\n'
                    "A headline that says 'pay is up' and one that says 'pay is down in every group' are both true. Which one answers the question depends on whether the question is about the average worker or about what a given job pays."
                ),
            },
            "code": {
                "title": 'Composition, within-group change and spread',
                "source": _CODE_CONDITIONAL,
                "explanation": "The overall mean rises from 36.00 to 37.55 thousand (+1.55) although both groups' means fall; the decomposition gives +2.925 for composition and −1.375 within groups, adding up to +1.550. The second part simulates two groups with the same mean, 39.9, but standard deviations of 5.0 and 14.9: 0.02% of group A exceed 60 against 8.76% of group B, and their 10th to 90th percentile ranges are 33.6-46.2 and 20.5-59.0.",
            },
            "practice": [
                "In Step 6 of the build notebook, run direct_standardise with North's segment mix as the standard instead of the whole explore half. Does West still come out above North?",
                'In the worked example, standardise both years to the 2025 mix and compare the result with the 2015-mix comparison.',
                "Plot the build's basket distribution for each region on a density scale, first for all customers and then for the loyal segment only, and describe what changes.",
                "Use kitagawa_decomposition from Exercise 1 of the build to split South's basket gap to North into composition and within-segment parts.",
            ],
            "build_step": 6,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Simpson's paradox",
            "definition": "Simpson's paradox occurs when an association that holds overall reverses or disappears within every subgroup, usually because a confounding variable differs across groups.",
            "application": 'A treatment can show higher overall conversion yet lower conversion in every channel when the treatment arm received more traffic from a high-converting channel.',
            "pitfall": 'Aggregating without checking group-level relationships, or adjusting for a variable on the causal pathway, can manufacture or erase a paradox in the wrong direction.',
            "objectives": [
                'Compute crude, stratum-specific and size-weighted risk differences from counts, and recognise a reversal.',
                'Scan candidate stratifiers with a detector that skips thin strata and reports uncertainty, as Step 8 of the build does.',
                'Explain why the data alone cannot say whether the crude or the adjusted association is the right one, and why odds ratios are a poor basis for detection.',
            ],
            "sections": [
                {
                    "title": 'How a reversal happens',
                    "body": (
                        'An overall rate is a weighted average of stratum rates, with the stratum mix of that group as weights. For a treated group and a control group:'
                        '\n\n'
                        '    p_treated = Σ_h w_1h · p_1h,   p_control = Σ_h w_0h · p_0h'
                        '\n\n'
                        'If the treated and control groups have the same stratum mix, w_1h = w_0h, the crude difference is a weighted average of the stratum differences and cannot have a different sign from all of them. A reversal therefore needs two ingredients: the groups must have different mixes, and the strata must have different baseline rates. Then the crude comparison mostly compares strata, not treatments.'
                        '\n\n'
                        'In the conversion example of this lesson, 80% of treatment sessions come from email, which converts at about 10%, while 80% of control sessions come from social media, which converts at about 3%. The treatment lowers conversion by one point within each channel, yet its overall rate is 7.6% against 4.4%, because it was mostly shown to the channel that converts well anyway.'
                        '\n\n'
                        "The same logic covers the weaker forms. An association can vanish within strata, when the whole crude difference came from the mix, or appear only within strata, when a real effect is masked by an opposing mix. Simpson's paradox is the extreme case of a general fact: a crude comparison answers a question about groups with whatever composition they happen to have."
                    ),
                },
                {
                    "title": 'A detector, and how to read it',
                    "body": (
                        'A reversal detector compares the crude risk difference with a stratified one for each candidate stratifier.'
                        '\n\n'
                        '1. Compute the crude difference and its standard error.'
                        '\n'
                        '2. Within each stratum with enough treated and untreated rows, compute the risk difference and its standard error; list the strata skipped as too thin.'
                        '\n'
                        '3. Combine the stratum differences with weights proportional to the stratum sizes, the direct standardisation of Lesson 7, and propagate the standard errors.'
                        '\n'
                        '4. Return a verdict: reversal when both estimates are clearly non-zero with opposite signs, vanishes or masked when one is clear and the other is less than half its size, consistent otherwise.'
                        '\n\n'
                        "In Step 8 of the build the trial's crude difference is +0.070 (standard error 0.022): trial customers churned more. Stratified by segment the difference is −0.076 (0.022), and the detector reports a reversal; stratified by recency band, which the offer rule used, it is −0.085. Region and store give +0.071, consistent with the crude value."
                        '\n\n'
                        "Scanning many stratifiers is itself a search, so a reversal found by scanning is a lead for Step 9's held-out test, not a conclusion. Requiring a minimum number of rows per arm keeps single noisy strata from driving a verdict, and on 20 fresh samples with a randomised trial the build's detector never reported a reversal."
                    ),
                },
                {
                    "title": 'Confounder or mediator: which answer is right?',
                    "body": (
                        'The detector finds that two answers differ. It cannot say which is right, because that depends on how the stratifier relates to the treatment, and that is a fact about the world, not about the table.'
                        '\n\n'
                        "- If the stratifier is a confounder, something that existed before the treatment and influenced both who was treated and the outcome, the stratified answer is the better estimate of the treatment's effect. The build's segments describe behaviour in the six months before the trial, and the offer rule depended on that behaviour, so they are candidate confounders."
                        '\n'
                        "- If the stratifier is a mediator, something the treatment changed on the way to the outcome, stratifying removes part of the effect. Stratifying a free-delivery trial by 'orders during the trial' would compare customers who ordered equally often, hiding the trial's effect through extra orders."
                        '\n'
                        '- If the stratifier is a collider, influenced by both the treatment and the outcome, stratifying creates a spurious association.'
                        '\n\n'
                        'This is why the common mistake described in this lesson warns that adjusting for a variable on the causal pathway can manufacture or erase a paradox. The detector is a tool for noticing; deciding needs knowledge of timing and mechanism, and a causal diagram is the clearest way to write that knowledge down. When treatment was randomised, the crude comparison is unbiased and a reversal by a pre-treatment variable would point to chance or an error.'
                    ),
                },
                {
                    "title": 'Why risk differences rather than odds ratios',
                    "body": (
                        'The choice of effect measure matters for detection. A measure is collapsible when, in the absence of confounding, the crude value equals a weighted average of the stratum values. The risk difference is collapsible: if the stratifier is independent of treatment, the crude risk difference equals the size-weighted average of the stratum differences, apart from sampling noise. Any clear gap between the two then signals that the stratifier is related to both treatment and outcome.'
                        '\n\n'
                        'The odds ratio is not collapsible. In the second part of the code below, treatment is independent of the stratum and raises conversion by exactly 20 points in each of two equal strata, from 10% to 30% and from 70% to 90%. The odds ratio is 3.86 in both strata, yet the crude odds ratio is only 2.25. There is no confounding at all, and a detector based on odds ratios would still see a large difference between crude and stratified values.'
                        '\n\n'
                        'Logistic regression coefficients are log odds ratios, so the same caution applies when comparing a model with and without a covariate: a change in the coefficient is not by itself evidence of confounding. Risk differences, risk ratios and differences in means are collapsible and make better raw material for a detector.'
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: a test that wins overall and loses in every channel',
                "body": (
                    'A website tests a new product page. The treatment page receives 800 sessions from email and 200 from social media; the control page receives 200 from email and 800 from social. Conversions:'
                    '\n\n'
                    '    email: treatment 72 of 800 = 9.0%, control 20 of 200 = 10.0%, difference −0.010'
                    '\n'
                    '    social: treatment 4 of 200 = 2.0%, control 24 of 800 = 3.0%, difference −0.010'
                    '\n\n'
                    'Overall the treatment converts 76 of 1,000 = 7.6% and the control 44 of 1,000 = 4.4%, a crude difference of +0.032 with a standard error of 0.0106, about three standard errors above zero. Within each channel the treatment is one point worse.'
                    '\n\n'
                    'The size-weighted within-channel difference, with each channel holding 1,000 of the 2,000 sessions, is 0.5 × (−0.010) + 0.5 × (−0.010) = −0.010. Its standard error combines 0.0235 for email and 0.0116 for social: √(0.5² × 0.0235² + 0.5² × 0.0116²) = 0.0131, so the within-channel difference is not clear of zero with these counts, while the crude difference clearly is.'
                    '\n\n'
                    'The detector would report that the crude association vanishes after stratifying. What it cannot report is why the treatment page got most of the email traffic. If an email campaign linked to the new page, channel is a confounder and the honest conclusion is that this test cannot show the page helps.'
                ),
            },
            "code": {
                "title": 'A reversal in conversion counts, and non-collapsible odds ratios',
                "source": _CODE_SIMPSON,
                "explanation": 'The treatment converts 7.6% of sessions against 4.4%, a crude difference of +0.032, but within both email (9.0% against 10.0%) and social (2.0% against 3.0%) it is −0.010, and the size-weighted difference is −0.010. In the second part treatment is independent of the stratum: both strata have a risk difference of +0.20 and an odds ratio of 3.86, the pooled risk difference is +0.20, but the pooled odds ratio is 2.25.',
            },
            "practice": [
                'In Step 8 of the build notebook, add a stratifier that combines segment and region (12 strata) to the scan. How many strata does stratified_risk_difference skip with min_per_arm=20, and what verdict does simpson_verdict give?',
                "Change the snippet's counts so that both pages receive 500 sessions from each channel. Predict the crude difference before running it.",
                "Draw the causal diagram for the build's trial with the nodes segment, recency, trial offer and churn, and mark which variables are safe to stratify on.",
                "Using the worked example's standard errors, how many sessions per channel would make the within-channel difference of −0.010 clear of zero at z = 2?",
            ],
            "build_step": 8,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────────
        {
            "title": 'Iterating exploration',
            "definition": 'Iterating exploration is the disciplined cycle of forming a question, examining a plot or table, revising the question and recording what was learned and what was tested.',
            "application": 'Keeping an exploration log of hypotheses, queries and findings prevents a later report from presenting a lucky discovery as if it had been specified in advance.',
            "pitfall": 'Exploring until a striking pattern appears and then testing only that pattern produces a p-value that ignores the search, so validation on fresh data is needed.',
            "objectives": [
                'Keep an exploration log in which every claim is an executable measurement with its rules fixed, rather than a sentence in a notebook.',
                'Split the data before exploring and re-test each logged finding on the held-out half, as Step 9 of the build does.',
                'Quantify how flexible analysis choices inflate false positives, and plan the size of a confirmation sample.',
            ],
            "sections": [
                {
                    "title": 'The loop and its log',
                    "body": (
                        'Exploration is a loop: ask a question, look at a table or plot, revise the question, look again. The loop is productive, and it is also how an analyst ends up believing a pattern that the data produced by chance. The defence is a record kept while exploring, not reconstructed afterwards.'
                        '\n\n'
                        'A useful exploration log records, for every look:'
                        '\n\n'
                        '- the question and why it was asked;'
                        '\n'
                        '- the exact data, filters and code used, so the look can be repeated;'
                        '\n'
                        "- what was seen, including 'nothing';"
                        '\n'
                        '- the decision taken: drop the lead, refine it, or log it as a claim to confirm.'
                        '\n\n'
                        "The strongest form makes each claim executable: a function that takes a dataset and returns the claim's statistic and its standard error, with every rule it needs, such as segment centres, recency bands or the standard population, fixed when the claim was logged. Step 9 of the build keeps five such claims. Re-testing them on new data is then mechanical, and nothing can be quietly re-chosen once the new data are visible."
                        '\n\n'
                        "The log also measures the size of the search. A report that says 'we examined 4 stratifiers and logged 5 claims, of which 3 replicated' lets a reader judge the evidence; a report that shows only the 3 does not."
                    ),
                },
                {
                    "title": 'Forking paths',
                    "body": (
                        'Gelman and Loken called it the garden of forking paths: even an analyst who runs one test per dataset makes many choices along the way, such as which outliers to remove, which transformation to use, which subgroup to examine, which test to run, and each choice can be steered, without any intent to cheat, by what the data seem to show. The p-value of the final test assumes the analysis was fixed in advance, so it understates the chance of a false finding.'
                        '\n\n'
                        "How large is the inflation? It depends on how different the paths are. In the code below six reasonable ways of comparing two groups (a t-test, Welch's test, t-tests on the log, square-root and rank scales, and the Mann-Whitney test) each have a false-positive rate of about 5% on their own. Picking whichever gives the smallest p-value raises it to 8.2%. Because the six analyses are strongly correlated, that is far less than the 26.5% that six independent tests would give, but the error rate is still wrong, and choices of subgroup or outcome diverge far more than choices of test."
                        '\n\n'
                        'The cure is not to stop exploring but to separate the roles: explore freely on one part of the data, then run only the chosen analysis on data that did not influence the choice. In the code, the chosen analysis rerun on the held-out half rejects 4.9% of the time, as a valid test should.'
                    ),
                },
                {
                    "title": 'Planning the confirmation',
                    "body": (
                        'A held-out half is only useful if it can confirm a real effect. Plan the split with the same arithmetic as any power calculation.'
                        '\n\n'
                        'If a finding has estimate b and the held-out standard error is s, the chance that a z = 2 rule confirms it is approximately'
                        '\n\n'
                        '    power ≈ P(Z > 2 − |b_true| / s)'
                        '\n\n'
                        'where b_true is the true effect, not the explored estimate. Three consequences follow.'
                        '\n\n'
                        '- A smaller held-out share means a larger s: the standard error grows with one over the square root of the sample size. Splitting 70/30 instead of 50/50 multiplies the held-out standard error by √(50/30) = 1.29.'
                        '\n'
                        "- Explored estimates are selected and so tend to be too large, the winner's curse of Lesson 10. Plan for a true effect smaller than the explored one."
                        '\n'
                        "- A lead that was weak on the explore half (z near 2) has roughly even chances of replication even if it is real, so 'inconclusive' is a common and informative outcome, not a failure of the method."
                        '\n\n'
                        "When data are scarce, alternatives to a single split exist: confirm on next month's data, or use a pre-registered analysis plan on new data. What does not work is confirming on the same rows that suggested the question, or re-clustering or re-standardising the held-out half, which re-opens the choices the split was meant to fix."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: will the held-out half confirm the trial difference?',
                "body": (
                    'On the explore half of the build, 2,000 customers, the within-segment churn difference between trial customers and the others is −0.076 with a standard error of 0.022 (z = 3.5). The held-out half also has 2,000 customers, so its standard error should be similar.'
                    '\n\n'
                    'If the true difference were −0.08, the chance of confirming it at z = 2 would be'
                    '\n\n'
                    '    P(Z > 2 − 0.08 / 0.022) = P(Z > −1.64) = 0.949'
                    '\n\n'
                    'If the explored estimate was inflated and the true difference is only −0.04, the power falls to P(Z > 2 − 1.82) = 0.428: worse than a coin toss.'
                    '\n\n'
                    'Now suppose the 4,000 customers had been split 70/30. The explore standard error would shrink to 0.022 × √(2,000/2,800) = 0.0186, but the held-out one would grow to 0.022 × √(2,000/1,200) = 0.0284, and the power to confirm a true −0.08 would fall from 0.949 to 0.793.'
                    '\n\n'
                    'In the build, the held-out half gave −0.079 with a standard error of 0.021: replicated. The deal-versus-loyal lead, +0.033 on the explore half with a standard error of 0.047, never had much chance; on the held-out half it came out at −0.047, the opposite sign.'
                ),
            },
            "code": {
                "title": 'Forking paths and a held-out check',
                "source": _CODE_ITERATING,
                "explanation": 'With no real difference between the groups, each of the six analyses alone rejects at 5.0% to 5.4% on the explore half, as it should. Taking the smallest of the six p-values rejects 8.2% of the time: modest inflation because the analyses are highly correlated, but inflation. Rerunning only the chosen analysis on the held-out half rejects 4.9% of the time, the nominal rate, across 4,000 simulated datasets.',
            },
            "practice": [
                'Add a sixth claim to LOG in Step 9 of the build notebook, for example that loyal customers have the highest satisfaction among respondents, with a measure function returning a value and a standard error, and rerun replicate_log.',
                'In the snippet, add three analyses that each compare a different random half of each group, drawn with a fixed seed. How much does the explore-half rate of the smallest p-value rise?',
                "Using the worked example's arithmetic, find the smallest held-out share of the 4,000 customers that keeps 80% power for a true effect of −0.08.",
                'Write an exploration-log entry, with all four fields, for the deal-versus-loyal lead of Step 8 of the build.',
            ],
            "build_step": 9,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────
        {
            "title": 'Reporting EDA honestly',
            "definition": 'Honest EDA reporting distinguishes planned questions from discoveries, shows enough of the data to support each claim, and states what the exploration cannot establish.',
            "application": 'A report labels a chart as exploratory, gives the sample and filtering rules behind it, and flags an interesting subgroup as a hypothesis for confirmatory work.',
            "pitfall": 'Presenting only the most visually dramatic chart without the ones that failed to support the story gives readers a false sense of how strong the evidence is.',
            "objectives": [
                'Structure an exploratory report that separates the planned questions, replicated findings, inconclusive leads and failures.',
                'State the sample, filters and size of the search behind each claim, as the report at the end of Step 9 of the build does.',
                'Quantify how presenting only the most dramatic result overstates an effect, and show the full set of results instead.',
            ],
            "sections": [
                {
                    "title": 'What an honest report contains',
                    "body": (
                        'An exploratory report has a different job from a confirmatory one. It describes what was looked at, what was found, how sure each finding is and what should be tested next. A structure that does this:'
                        '\n\n'
                        '1. The question and the data: source, period, unit of observation, provenance such as seeds or extract dates, and every filter applied, with the number of rows it removed.'
                        '\n'
                        '2. The methods, briefly, and the size of the search: how many stratifiers, segments, outcomes or charts were examined.'
                        '\n'
                        '3. Findings that replicated on held-out or new data, with estimates and uncertainty from both.'
                        '\n'
                        '4. Leads that were inconclusive or did not replicate. Listing them tells the reader how many promising patterns fail, which calibrates their trust in the ones that held.'
                        '\n'
                        '5. Records flagged for review, described as flags, not findings.'
                        '\n'
                        '6. What the exploration cannot establish: causal claims from observational data, assumptions about missing values, generalisation beyond the clusters observed.'
                        '\n'
                        '7. Proposed confirmatory work, with the question stated precisely enough to be tested.'
                        '\n\n'
                        'The report printed at the end of Step 9 of the build follows this order: three replicated findings, one inconclusive lead, one that failed, 31 records to review, three limitations and three proposals for confirmatory work.'
                    ),
                },
                {
                    "title": "Selection and the winner's curse",
                    "body": (
                        'Presenting the most striking of many results is the commonest way an exploratory report misleads, and it does so even when every number is computed correctly.'
                        '\n\n'
                        "Suppose twelve segments all have the same true uplift of 2 points, each measured with a standard error of 1.5 points. The twelve estimates scatter around 2, and the largest of them is, on average, far above 2, because it was chosen for being large. In the code below the most dramatic segment reports an uplift of 4.4 points on average, 2.2 times the truth, and 97.4% of these 'best segments' clear z > 1.96. Measured again on fresh data, the same segment averages 2.0 points: it regresses to the mean."
                        '\n\n'
                        "This is the winner's curse, and it has three remedies."
                        '\n\n'
                        '- Show all the estimates, not only the winner, for example as a sorted dot plot with intervals; the reader can then see the spread that chance alone produces.'
                        '\n'
                        '- Re-estimate the winner on data that did not select it, as Step 9 of the build does.'
                        '\n'
                        '- Shrink: when many similar groups are compared, estimates pulled towards the overall mean, for instance from a hierarchical model, are on average closer to the truth than the raw ones.'
                        '\n\n'
                        'The same effect inflates the explored estimates of genuine findings, so a replicated finding is often smaller on the held-out data than when it was discovered. Often, not always: in Step 9 of the build two of the three replicated findings came out slightly larger, because selection inflates estimates on average, not every time.'
                    ),
                },
                {
                    "title": 'Words, numbers and people',
                    "body": (
                        'The language of a report carries as much weight as its numbers.'
                        '\n\n'
                        "- Say 'associated with' or 'differs between' for exploratory patterns, and reserve 'causes', 'drives' and 'improves' for designs that support them."
                        '\n'
                        "- Give every estimate with its uncertainty and its count: 'churn was 7.0 points higher among the 541 customers offered the trial (standard error 2.2 points)' says more than 'the trial group churned more'."
                        '\n'
                        '- Label exploratory charts as exploratory, and give each one its sample and filters in the caption.'
                        '\n'
                        "- Separate the finding from the interpretation: 'the difference reverses within every segment' is a finding; 'the trial reduces churn' is an interpretation that needs the causal argument of Lesson 8."
                        '\n\n'
                        "Segments and anomaly flags describe people. A label such as 'suspected fraud' or 'low-value customer' can follow a person into decisions about them, and it may reflect how they were measured rather than how they behaved. Report flags as records to review, describe segments by behaviour rather than by worth, keep identifying details out of the report, and say what a group definition could get wrong about the people in it. A finding that is provisional should be presented as provisional, especially when someone might act on it."
                    ),
                },
            ],
            "example": {
                "title": 'Worked example: writing up the trial',
                "body": (
                    'Step 9 of the build ends with a replication table. Turning it into report sentences shows how the structure works.'
                    '\n\n'
                    "Replicated: 'Customers offered the trial churned more overall: 7.0 points more on the explore half (standard error 2.2) and 8.9 points more on the held-out half (2.2). Within each behaviour segment the difference reverses: the trial group churned 7.6 points less on the explore half and 7.9 points less on the held-out half (standard error 2.1), because the offer went mainly to lapsing customers, 66.7% of whom received it against 10.4% of loyal customers.'"
                    '\n\n'
                    "Inconclusive: 'West's stores have larger baskets than North's once segment mix is held fixed, by £3.40 on the explore half and £2.72 on the held-out half, but with six stores per region the standard error is £2.62.'"
                    '\n\n'
                    "Did not replicate: 'The trial appeared to reduce churn less for deal customers than for loyal ones (+3.3 points), but the held-out half showed −4.7 points.'"
                    '\n\n'
                    "Limitation: 'The trial was not randomised. The segment-adjusted difference controls for behaviour before the trial but not for anything else that guided the offer, so it is a lead for a randomised test, not an estimate of the trial's effect.'"
                ),
            },
            "code": {
                "title": "The winner's curse in a segment report",
                "source": _CODE_REPORTING,
                "explanation": 'Every one of 12 segments truly gains 0.020, and the mean of all estimates is 0.020. The segment with the largest estimate reports 0.044 on average, 2.2 times the truth, and 97.4% of reports have a best segment with z > 1.96, although only 26.5% of all segment estimates clear that bar. Measured again on fresh data, the chosen segment averages 0.020.',
            },
            "practice": [
                'Rewrite the report printed in Step 9 of the build notebook for a manager deciding whether to roll out the trial: what goes first, and which limitation must stay in?',
                'In the snippet, change the true uplifts so that one segment truly gains 0.05 and the others 0.02. How often is that segment the one reported, and how much is its uplift overstated when it is?',
                'Take a chart from your own work and write the caption it would need: sample, filters, size of the search and uncertainty.',
                'List the flagged customers from Step 5 of the build as they should appear in a report shared outside the analytics team.',
            ],
            "build_step": 9,
        },
    ],
    "references": [
        {
            "title": 'ggplot2: Elegant Graphics for Data Analysis (free online book)',
            "url": 'https://ggplot2-book.org/',
        },
        {
            "title": 'ModernDive: Exploratory Data Analysis (free online book)',
            "url": 'https://moderndive.com/',
        },
        {
            "title": 'Feature Engineering and Selection (free online book)',
            "url": 'https://www.feat.engineering/',
        },
        {
            "title": 'scikit-learn user guide',
            "url": 'https://scikit-learn.org/stable/user_guide.html',
        },
    ],
    "capstone": {
        "title": 'A defensible exploratory investigation',
        "brief": 'Choose a multivariate dataset with a decision-relevant question, explore it through at least three complementary lenses, and document each step in a log. Finish with a report that separates stable findings, speculative hypotheses and analyses that failed to hold up.',
        "deliverables": [
            'An exploration log recording questions, queries, plots and discarded leads',
            'A reproducible notebook covering cleaning, multivariate summaries and sensitivity checks',
            'At least two segment or anomaly analyses with stability checks',
            'A report that labels exploratory claims, states limitations and proposes confirmatory tests',
        ],
        "rubric": [
            'Exploration answers a stated question rather than accumulating charts',
            'Conditional and multivariate views are used where marginals could mislead',
            'Segments and anomalies are checked for stability and data-quality explanations',
            'The report distinguishes discovery from confirmation and discloses the search',
        ],
    },
    "notebook_title": 'Multivariate exploration',
    "ethical_note": 'Segmentation and anomaly detection act on people, and a group singled out for intervention can be harmed by a label that reflects measurement bias rather than behaviour. Analysts should minimise identifying detail, check how group definitions affect the people in them, and present findings as provisional until validated.',
    "from_scratch": {
        "title": 'Build a multivariate EDA engine',
        "summary": (
            "You build, on NumPy, an engine for multivariate exploration: correlation and partial correlation matrices, a missingness audit with a post-stratified correction, PCA by SVD with parallel analysis, k-means with k-means++ starts, silhouettes and a stability check, Mahalanobis outliers within segments, stratified summaries with direct standardisation, an intraclass correlation and effective sample size, a Simpson's-paradox detector, and an executable exploration log that re-tests every finding on a held-out half before printing a report. It runs on 4,000 simulated customers with planted segments, anomalies, store effects, a confounded trial and non-random survey answers, is checked against NumPy, SciPy and scikit-learn, and is evaluated on 20 fresh samples."
            '\n\n'
            'Writing each piece yourself shows what library calls hide: a PCA that only measures units, clusters that pass every significance test on pure noise, anomalies that no single column reveals, a regional premium that is certain with customers as the unit and inconclusive with stores, and a trial group that churns more than the others overall but less within every segment. You need Course 12 (Introduction to EDA), NumPy arrays and basic linear algebra (matrix products, inverses, eigenvalues).'
        ),
        "notebook": {
            "path": 'advanced-eda/build_from_scratch.ipynb',
            "title": 'Build it from scratch: a multivariate EDA engine',
            "description": "A guided notebook in nine steps with 22 functions to write, plus two exercises, each checked against a hidden reference: correlation and partial correlation, a missingness audit, PCA with parallel analysis, k-means with silhouettes and stability, Mahalanobis outliers, direct standardisation, the ICC, a Simpson's-paradox detector and a replication log, run on 2,000 explored customers, confirmed on 2,000 held out, and evaluated on 40 fresh simulated samples.",
        },
        "estimated_minutes": 210,
        "steps": [
            {
                "title": 'Joint structure: correlation and partial correlation',
                "goal": 'Compute the correlation matrix from centred cross-products and every partial correlation from the precision matrix, and find which links survive conditioning on the other columns.',
                "you_write": [
                    'correlation_matrix(X)',
                    'partial_correlations(X)',
                ],
                "check": 'In a simulated chain x → y → z, r(x, z) = 0.554 falls to −0.044 given y; on the customers, sessions and recency_days fall from −0.592 to −0.092, and support_contacts and discount_share from 0.23 to −0.004, matching regression residuals to six decimals.',
            },
            {
                "title": 'Missing values before multivariate methods',
                "goal": 'Measure how the customers who skipped the satisfaction survey differ from those who answered, and correct the mean by post-stratifying on recency bands.',
                "you_write": [
                    'missingness_shift(X, missing)',
                    'poststratified_mean(values, strata)',
                ],
                "check": '1,041 of 2,000 answers are missing; non-respondents differ by +0.69 standard deviations in recency_days; the complete-case mean of 7.18 drops to 6.87 after post-stratification, against a true mean of 6.92.',
            },
            {
                "title": 'PCA by SVD, and how many components to keep',
                "goal": 'Standardise the eight behaviour columns, run PCA through the singular value decomposition with a sign convention, and keep the components that beat shuffled data in a parallel analysis.',
                "you_write": [
                    'standardise(X)',
                    'pca_svd(X, n_components)',
                    'n_components_parallel(eigenvalues, null_eigenvalues, quantile=0.95)',
                ],
                "check": "On raw units PC1 is the recency axis (loading 0.975) with 59.7% of the variance; standardised, PC1 and PC2 explain 39.1% and 27.7%, PC3's eigenvalue 0.842 is below the null 1.052, so 2 components are kept; shares match scikit-learn to within 1e-15.",
            },
            {
                "title": 'k-means segments and their stability',
                "goal": "Write k-means++ sampling probabilities and Lloyd's algorithm, choose k with silhouettes against a shuffled null, and check the segments' stability with the adjusted Rand index on bootstrap resamples.",
                "you_write": [
                    'kmeans_pp_probabilities(X, centres)',
                    'kmeans(X, init_centres, max_iter=100)',
                    'silhouette_samples(X, labels)',
                    'adjusted_rand_index(a, b)',
                ],
                "check": "k = 3 has the best mean silhouette, 0.366, against 0.102 to 0.108 on shuffled data; its bootstrap ARI averages 0.993; the loyal, deal and lapsing segments (634, 783 and 583 customers) match the planted groups at ARI 0.952 and scikit-learn's inertia of 7528.8107.",
            },
            {
                "title": 'Mahalanobis outliers within segments',
                "goal": "Compute squared Mahalanobis distances from each segment's own mean and covariance, flag them at the 99.9% chi-square cutoff, and compare with Course 12's univariate rules.",
                "you_write": [
                    'mahalanobis_sq(X, centre, cov)',
                    'segment_mahalanobis(X, labels)',
                ],
                "check": 'The modified z-score flags 405 customers and the IQR fences 295, finding none of the 12 planted bulk-buying accounts; one global centre flags 23 and finds 11; within segments the cutoff of 26.12 flags 31 and finds all 12.',
            },
            {
                "title": 'Stratified summaries and direct standardisation',
                "goal": 'Summarise basket value by region and by segment with counts and standard errors, and compare regions at a common segment mix.',
                "you_write": [
                    'stratified_summary(values, strata)',
                    'direct_standardise(values, groups, strata, standard_weights)',
                ],
                "check": "North has the highest raw mean basket, 65.78, with 47.4% loyal customers, and West 60.60; within every segment West is higher, and standardised to the sample's mix West leads North by +3.46 instead of trailing by 5.18.",
            },
            {
                "title": 'Clustered structure: ICC and effective sample size',
                "goal": 'Estimate the intraclass correlation of baskets by store, turn it into a design effect and an effective sample size, and re-test the West premium with stores as the unit.',
                "you_write": [
                    'icc_oneway(values, clusters)',
                    'effective_sample_size(n, icc, mean_cluster_size)',
                ],
                "check": 'On simulated data with ICC 0.2 the estimates average 0.203; baskets have an ICC of 0.067 by store, a design effect of 6.48 and an effective size of 309; the West premium has z = 4.32 with customers as the unit but p = 0.273 with stores.',
            },
            {
                "title": "A Simpson's-paradox detector",
                "goal": 'Compute crude and stratified risk differences with standard errors, skip thin strata, and classify each candidate stratifier as a reversal, vanishing, masked or consistent association.',
                "you_write": [
                    'risk_difference(outcome, treated)',
                    'stratified_risk_difference(outcome, treated, strata, min_per_arm=20)',
                    'simpson_verdict(crude, crude_se, adjusted, adjusted_se, z=2.0)',
                ],
                "check": 'Trial customers churn 27.0% against 19.9% (+0.070, se 0.022), but less in every segment; the segment-adjusted difference is −0.076 and the recency-band one −0.085, both reversals, while region and store stay consistent at +0.071.',
            },
            {
                "title": 'Replication on held-out data and the report',
                "goal": 'Turn each finding into an executable measurement with rules fixed on the explore half, re-run them all on the held-out half, assign a status by rule, and print the report.',
                "you_write": [
                    'replication_status(explore_value, confirm_value, confirm_se, z=2.0)',
                    'replicate_log(log, explore, confirm, z=2.0)',
                ],
                "check": 'The crude trial effect (+0.089 held out), the within-segment reversal (−0.079, se 0.021) and the satisfaction gap (+0.301) replicate; the West premium is inconclusive (+2.72, se 2.62); the deal-versus-loyal lead flips from +0.033 to −0.047.',
            },
        ],
        "outcome": 'On 20 fresh samples the engine keeps 2 components and picks k = 3 every time (ARI 0.957 to 0.982 with the planted segments), finds 237 of 240 planted accounts within segments (229 with one global centre) while flagging 14.1 other customers per sample, and reports the trial reversal in 18 of 20; on 20 samples with a randomised trial it reports no reversal, and post-stratification cuts the satisfaction bias from +0.337 to +0.008 (mean absolute error 0.048).',
    },
}
