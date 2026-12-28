"""Course 4: Statistics Fundamentals.

See ``datascience.academy.ml_courses`` for the detailed lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_POPULATION = '''import numpy as np

rng = np.random.default_rng(0)
population = rng.lognormal(np.log(35), 0.6, size=100_000)       # household incomes, in thousands
mu = population.mean()
reach = np.where(population > np.median(population), 3.0, 1.0)   # the richer half answers 3 times as often
cdf = np.cumsum(reach) / reach.sum()
print(f"population: N = {population.size}, mean {mu:.2f}, median {np.median(population):.2f}")

for n in (100, 1_000, 10_000):
    random_means, convenience_means, reweighted_means = [], [], []
    for _ in range(300):
        srs = population[rng.integers(0, population.size, size=n)]
        pick = np.searchsorted(cdf, rng.random(n), side="right")
        conv, w = population[pick], 1 / reach[pick]                  # weight = 1 / chance of being reached
        random_means.append(srs.mean())
        convenience_means.append(conv.mean())
        reweighted_means.append(np.sum(w * conv) / np.sum(w))
    for name, means in (("random", random_means), ("convenience", convenience_means), ("reweighted", reweighted_means)):
        print(f"n = {n:6d} {name:11s}: average estimate {np.mean(means):6.2f}, bias {np.mean(means) - mu:6.2f}, sd {np.std(means):5.2f}")
'''

_CODE_CENTRE = '''import numpy as np

incomes = np.array([22, 25, 27, 28, 30, 31, 33, 35, 240.0])       # nine household incomes, in thousands
grid = np.arange(0, 100.001, 0.01)                                 # candidate "typical values" c
squared = ((incomes[:, None] - grid) ** 2).sum(axis=0)
absolute = np.abs(incomes[:, None] - grid).sum(axis=0)
print(f"mean {incomes.mean():.2f} | c minimising squared error {grid[squared.argmin()]:.2f}")
print(f"median {np.median(incomes):.2f} | c minimising absolute error {grid[absolute.argmin()]:.2f}")

fixed = np.where(incomes == 240, 40, incomes)
print(f"240 replaced by 40: mean {fixed.mean():.2f}, median {np.median(fixed):.2f}")
print(f"total income: n x mean = {len(incomes) * incomes.mean():.0f}, n x median = {len(incomes) * np.median(incomes):.0f}")

sizes = np.array([1, 2, 2, 2, 3, 3, 4, 5, 2, 1, 3, 2])             # people per household
values, counts = np.unique(sizes, return_counts=True)
print("household sizes:", dict(zip(values.tolist(), counts.tolist())), "-> mode", values[counts.argmax()],
      f"| mean {sizes.mean():.2f}, median {np.median(sizes):.1f}")

rng = np.random.default_rng(1)
waits = rng.lognormal(np.log(8), 0.5, size=300).round(2)           # waiting times in minutes, continuous
v, c = np.unique(waits, return_counts=True)
print(f"{len(v)} distinct values among {len(waits)}; the most frequent occurs {c.max()} times")
for width, start in ((1, 0), (2, 0), (2, 1), (4, 0)):
    counts_b, edges = np.histogram(waits, bins=np.arange(start, 41, width))
    print(f"bins of {width} min from {start}: modal bin [{edges[counts_b.argmax()]:.0f}, {edges[counts_b.argmax()] + width:.0f})")
print(f"mean {waits.mean():.2f}, median {np.median(waits):.2f}")
'''

_CODE_VARIANCE = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
stamps = 1.7e9 + rng.normal(0, 1.0, size=1000)          # e.g. Unix times in seconds, true sd 1

total = total_sq = 0.0                                   # the textbook shortcut
for x in stamps:
    total += x
    total_sq += x * x
n = len(stamps)
shortcut = (total_sq - total * total / n) / (n - 1)

count, mean, m2 = 0, 0.0, 0.0                            # Welford
for x in stamps:
    count += 1
    delta = x - mean
    mean += delta / count
    m2 += delta * (x - mean)
welford = m2 / (count - 1)

print(f"shortcut formula : {shortcut:12.6f}")
print(f"Welford          : {welford:12.6f}")
print(f"two-pass NumPy   : {np.var(stamps, ddof=1):12.6f}")
small = np.array([4.0, 7.0, 13.0, 16.0])
print(f"np.var {np.var(small):.2f} (ddof=0) | np.var(ddof=1) {np.var(small, ddof=1):.2f} | pandas .var() {pd.Series(small).var():.2f}")
print(f"standard deviations: {np.std(small):.4f} vs {pd.Series(small).std():.4f}")
'''

_CODE_QUARTILES = '''import numpy as np
import pandas as pd

data = np.array([2, 4, 4, 5, 7, 8, 9, 11, 12, 30])
n = len(data)
h = (n - 1) * 0.25                                     # NumPy's default position for Q1 (0-based)
lo = int(h)
print(f"h = {h}: Q1 = {data[lo]} + {h - lo} * ({data[lo + 1]} - {data[lo]}) = {data[lo] + (h - lo) * (data[lo + 1] - data[lo])}")
for method in ("linear", "weibull", "hazen", "median_unbiased", "nearest"):
    q1, q3 = np.quantile(data, [0.25, 0.75], method=method)
    print(f"{method:16s} Q1 {q1:6.3f}  Q3 {q3:6.3f}  IQR {q3 - q1:6.3f}")
print("pandas .quantile uses the same default:", pd.Series(data).quantile([0.25, 0.75]).tolist())

q1, q3 = np.quantile(data, [0.25, 0.75])
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
print(f"Tukey fences [{low}, {high}] flag {data[(data < low) | (data > high)].tolist()}")

rng = np.random.default_rng(0)
for size in (20, 200, 2000, 20000):
    ranges, iqrs = [], []
    for _ in range(200):
        x = rng.normal(0, 1, size)
        ranges.append(np.ptp(x))
        iqrs.append(np.subtract(*np.quantile(x, [0.75, 0.25])))
    print(f"n = {size:5d}: average range {np.mean(ranges):.2f}, average IQR {np.mean(iqrs):.3f}")
'''

_CODE_SHAPE = '''import numpy as np
import pandas as pd
from scipy import stats

x = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
print(f"SciPy defaults  : skew {stats.skew(x):.4f}, kurtosis {stats.kurtosis(x):.4f}")
print(f"SciPy bias=False: skew {stats.skew(x, bias=False):.4f}, kurtosis {stats.kurtosis(x, bias=False):.4f}")
print(f"pandas          : skew {pd.Series(x).skew():.4f}, kurt {pd.Series(x).kurt():.4f}")

rng = np.random.default_rng(0)
for n in (20, 100, 1000):
    samples = rng.normal(size=(2000, n))                         # 2000 normal samples of size n
    g1, g2 = stats.skew(samples, axis=1), stats.kurtosis(samples, axis=1)
    print(f"normal data, n = {n:4d}: sd of skewness {g1.std():.3f} (sqrt(6/n) = {np.sqrt(6 / n):.3f}),"
          f" sd of kurtosis {g2.std():.3f} (sqrt(24/n) = {np.sqrt(24 / n):.3f})")

pointed = rng.triangular(-1, 0, 1, size=200_000)                  # a sharp, pointed peak
scale = np.where(rng.random(200_000) < 0.1, 10.0, 1.0)            # 90% N(0, 1), 10% N(0, 10^2)
mixture = rng.normal(0, 1, 200_000) * scale                       # a rounded peak, heavy tails
print(f"triangular (pointed peak)     : excess kurtosis {stats.kurtosis(pointed):6.2f}  (theory -0.6)")
print(f"normal mixture (rounded peak) : excess kurtosis {stats.kurtosis(mixture):6.2f}  (theory 3 x 1000.9 / 10.9^2 - 3 = {3 * 1000.9 / 10.9 ** 2 - 3:.2f})")
'''

_CODE_STANDARD_ERROR = '''import numpy as np

rng = np.random.default_rng(0)
sigma = 1.0                                              # exponential waiting times: mean 1, sd 1
for n in (4, 16, 64, 256):
    samples = rng.exponential(1.0, size=(20_000, n))     # 20,000 repeated samples of size n
    means = samples.mean(axis=1)
    est_se = samples.std(axis=1, ddof=1) / np.sqrt(n)     # what one analyst would report from one sample
    print(f"n = {n:3d}: sd of the 20,000 means {means.std():.4f} | sigma/sqrt(n) {sigma / np.sqrt(n):.4f}"
          f" | typical s/sqrt(n) {np.median(est_se):.4f}")

normal = rng.normal(0, 1, size=(20_000, 100))
ratio = np.median(normal, axis=1).std() / normal.mean(axis=1).std()
print(f"normal data, n = 100: SE(median) / SE(mean) = {ratio:.3f} (theory sqrt(pi/2) = {np.sqrt(np.pi / 2):.3f})")

p_hat, n = 0.3, 400                                      # a proportion: SE = sqrt(p(1 - p) / n)
print(f"proportion 0.3 from n = 400: SE {np.sqrt(p_hat * (1 - p_hat) / n):.4f}")

s, n = 10.0, 25                                          # SD versus SE for the same data
print(f"s = {s}, n = {n}: SE = {s / np.sqrt(n):.1f}; mean +/- 1.96 SE spans {2 * 1.96 * s / np.sqrt(n):.2f},"
      f" mean +/- 1.96 SD spans {2 * 1.96 * s:.1f}")
'''

_CODE_SAMPLING = '''import itertools
import numpy as np

population = np.array([1.0, 2.0, 6.0])
mu, var = population.mean(), population.var()                  # population mean and variance (divide by N)
samples = list(itertools.product(population, repeat=2))        # all 9 equally likely samples of n = 2
means = np.array([np.mean(s) for s in samples])
print("sample means:", sorted(means.tolist()))
print(f"mean of the means {means.mean():.4f} (mu = {mu:.4f}); variance of the means {means.var():.4f} (sigma^2/n = {var / 2:.4f})")

rng = np.random.default_rng(0)
for n in (1, 4, 16, 64):
    m = rng.exponential(1.0, size=(50_000, n)).mean(axis=1)
    skew = np.mean((m - m.mean()) ** 3) / m.std() ** 3
    print(f"exponential, n = {n:2d}: sd of the mean {m.std():.3f}, skewness {skew:.3f} (theory 2/sqrt(n) = {2 / np.sqrt(n):.3f})")

one_sample = rng.exponential(1.0, size=40)                     # the only sample an analyst has
boot = one_sample[rng.integers(0, 40, size=(5000, 40))].mean(axis=1)
print(f"one sample of 40: mean {one_sample.mean():.3f}; bootstrap SE {boot.std(ddof=1):.3f};"
      f" s/sqrt(n) {one_sample.std(ddof=1) / np.sqrt(40):.3f}; true SE {1 / np.sqrt(40):.3f}")
sample = rng.uniform(0, 1, size=30)
boot_max = sample[rng.integers(0, 30, size=(5000, 30))].max(axis=1)
print(f"bootstrap of the maximum (uniform, n = 30): {np.mean(boot_max == sample.max()):.3f} of replicates equal the sample maximum"
      f" (theory 1 - (29/30)^30 = {1 - (29 / 30) ** 30:.3f})")
'''

_CODE_BIAS = '''import numpy as np

rng = np.random.default_rng(0)
sigma2, n = 4.0, 5
samples = rng.normal(0, np.sqrt(sigma2), size=(200_000, n))      # 200,000 samples of size 5
ss = ((samples - samples.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)

print("divisor   bias    sd    RMSE   | theory: bias, MSE")
for divisor in (n - 1, n, n + 1):
    est = ss / divisor
    bias, sd = est.mean() - sigma2, est.std()
    theory_bias = sigma2 * (n - 1) / divisor - sigma2
    theory_mse = theory_bias ** 2 + 2 * sigma2 ** 2 * (n - 1) / divisor ** 2
    print(f"n{divisor - n:+d}      {bias:6.3f} {sd:6.3f} {np.sqrt(bias ** 2 + sd ** 2):6.3f}   | {theory_bias:6.3f}, {theory_mse:.3f}")

s = np.sqrt(ss / (n - 1))
print(f"s itself is biased for sigma = 2: average s = {s.mean():.4f}")

maxima = rng.uniform(0, 10, size=(200_000, n)).max(axis=1)        # estimating the upper limit 10 of a uniform
print(f"sample maximum: average {maxima.mean():.3f}; corrected (n+1)/n * max: average {((n + 1) / n * maxima).mean():.3f}")
'''

_CODE_CORRELATION = '''import numpy as np

x, y = np.array([1, 2, 3, 4, 5.0]), np.array([2, 4, 5, 4, 5.0])
dx, dy = x - x.mean(), y - y.mean()
cov = (dx * dy).sum() / (len(x) - 1)
r = cov / (x.std(ddof=1) * y.std(ddof=1))
print(f"products {(dx * dy + 0.0).tolist()}, covariance {cov:.2f}, r {r:.4f}, np.corrcoef {np.corrcoef(x, y)[0, 1]:.4f}")
print(f"covariance in other units (x times 100): {np.cov(100 * x, y)[0, 1]:.1f}; r unchanged: {np.corrcoef(100 * x, y)[0, 1]:.4f}")

rng = np.random.default_rng(0)
temperature = rng.normal(20, 6, size=365)                          # a confounder drives both
ice_cream = 50 + 4 * temperature + rng.normal(0, 10, 365)
drownings = 2 + 0.3 * temperature + rng.normal(0, 2, 365)
print(f"r(ice cream, drownings) = {np.corrcoef(ice_cream, drownings)[0, 1]:.3f}")
res_i = ice_cream - np.polyval(np.polyfit(temperature, ice_cream, 1), temperature)
res_d = drownings - np.polyval(np.polyfit(temperature, drownings, 1), temperature)
print(f"after removing the linear effect of temperature: r = {np.corrcoef(res_i, res_d)[0, 1]:.3f}")

a = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=2000)
top = a[:, 0] > np.quantile(a[:, 0], 0.8)                          # restriction of range
print(f"full range r = {np.corrcoef(a.T)[0, 1]:.3f}; top 20% of x only: r = {np.corrcoef(a[top].T)[0, 1]:.3f}")
b = rng.normal(size=(20, 2))                                       # unrelated variables plus one extreme point
print(f"20 unrelated points: r = {np.corrcoef(b.T)[0, 1]:.3f}; add one point at (10, 10): r = {np.corrcoef(np.vstack([b, [10, 10]]).T)[0, 1]:.3f}")
'''

_CODE_OUTLIERS = '''import numpy as np
from scipy import stats

for n in (5, 10, 16, 50):
    print(f"n = {n:2d}: the largest possible |z| is (n-1)/sqrt(n) = {(n - 1) / np.sqrt(n):.3f}")

rng = np.random.default_rng(0)
data = np.append(rng.normal(100, 5, size=14), [160.0, 165.0])     # 14 good readings and 2 gross errors
z = (data - data.mean()) / data.std(ddof=1)
mad = stats.median_abs_deviation(data, scale="normal")
robust_z = (data - np.median(data)) / mad
q1, q3 = np.quantile(data, [0.25, 0.75])
fence_lo, fence_hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
print(f"mean {data.mean():.2f}, sd {data.std(ddof=1):.2f} | median {np.median(data):.2f}, robust sd {mad:.2f}")
print(f"|z| > 3 flags          : {data[np.abs(z) > 3].tolist()} (z of 160 and 165: {z[-2]:.2f}, {z[-1]:.2f})")
print(f"|robust z| > 3.5 flags : {np.round(data[np.abs(robust_z) > 3.5], 1).tolist()}")
print(f"Tukey fences [{fence_lo:.1f}, {fence_hi:.1f}] flag {np.round(data[(data < fence_lo) | (data > fence_hi)], 1).tolist()}")

clean = data[:14]
for name, f in (("mean", np.mean), ("median", np.median), ("20% trimmed mean", lambda v: stats.trim_mean(v, 0.2))):
    print(f"{name:17s}: {f(data):7.2f} with the errors, {f(clean):7.2f} without")
'''

_CODE_NORMAL_APPROXIMATION = '''import numpy as np
from scipy import stats

z = stats.norm.ppf(0.975)
for n in (5, 10, 30, 100):
    print(f"n = {n:3d}: t critical value {stats.t.ppf(0.975, n - 1):.3f} vs z {z:.3f}")

def exact_coverage(p, n, method):
    """Exact coverage of a 95% interval for a proportion: sum P(k) over the k whose interval contains p."""
    k = np.arange(n + 1)
    ph = k / n
    if method == "Wald":
        centre, half = ph, z * np.sqrt(ph * (1 - ph) / n)
    else:                                                     # Wilson score interval
        centre = (ph + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
        half = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    covered = (centre - half <= p) & (p <= centre + half)
    return stats.binom.pmf(k, n, p)[covered].sum()

for p in (0.5, 0.1, 0.02):
    for n in (20, 100, 1000):
        print(f"p = {p:4.2f}, n = {n:4d} (n*p = {n * p:5.1f}): Wald {exact_coverage(p, n, 'Wald'):.3f}, Wilson {exact_coverage(p, n, 'Wilson'):.3f}")
'''

_CODE_DESCRIBE = '''import numpy as np
import pandas as pd
from scipy import stats

sales = pd.Series([120, 135, np.nan, 128, 150, 142, 610, 131, 139, np.nan, 126, 144], name="daily sales")
x = sales.dropna().to_numpy()
mine = {
    "count": len(x), "mean": x.mean(), "std": x.std(ddof=1), "min": x.min(),
    "25%": np.quantile(x, 0.25), "50%": np.median(x), "75%": np.quantile(x, 0.75), "max": x.max(),
}
table = pd.DataFrame({"by hand": mine, "pandas": sales.describe()})
print(table.round(2))
print(f"missing values: {sales.isna().sum()} of {len(sales)} days")

# Description: exact statements about these 10 days.
print(f"described: median {np.median(x):.1f}, IQR {np.subtract(*np.quantile(x, [0.75, 0.25])):.2f}, one day at {x.max():.0f}")
# Inference: only if the 10 days behave like a random sample of comparable days.
low, high = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
clean = x[x < 600]
low_c, high_c = stats.t.interval(0.95, len(clean) - 1, loc=clean.mean(), scale=stats.sem(clean))
print(f"95% t interval for the mean of comparable days: [{low:.1f}, {high:.1f}]; without the 610 day: [{low_c:.1f}, {high_c:.1f}]")
'''

SPEC = {
    "number": 4,
    "id": "statistics-fundamentals",
    "title": "Statistics Fundamentals",
    "level": "Fundamental",
    "track": "Statistics",
    "description": (
        "Descriptive statistics and the logic of sampling. You will compute and interpret centre, spread, "
        "shape and association, and learn why a summary statistic is an estimate rather than the truth."
    ),
    "prerequisites": ["Probability Fundamentals or equivalent."],
    "prerequisite_courses": ["probability-fundamentals"],
    "outcomes": [
        "Choose measures of centre and spread that suit a distribution's shape",
        "Read quartiles, IQR and standard deviation correctly",
        "Explain sampling variability and standard error",
        "Distinguish descriptive summaries from inferential claims",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Populations and samples",
            "definition": "A population is the complete set of units of interest, and a sample is the subset actually observed.",
            "application": "Every inference is from sample to population, so the sampling mechanism must be described.",
            "pitfall": "Treating a convenience sample as representative turns a biased estimate into a confident error.",
            "objectives": [
                "Name the target population, unit of observation, sampling frame and sampling mechanism of a study, and say which of them limits its conclusions.",
                "Use the notation of parameters and statistics (N, μ, σ against n, x̄, s) and explain why a probability sample supports a margin of error while a convenience sample does not.",
                "Show by simulation, as Step 8 of the build does, that the bias of a self-selected sample does not shrink as n grows, and remove a known selection mechanism with inverse-probability weights.",
            ],
            "sections": [
                {
                    "title": "Population, frame, unit and mechanism",
                    "body": (
                        "Four things must be written down before a sample can say anything about a population. The target population is the set of units the question is about: all households in a city, all transactions in 2026, every patient who will receive a treatment. The unit of observation is what one row describes, such as a household, a transaction or a patient visit; mixing units, for example averaging over visits when the question is about patients, silently changes the population. The sampling frame is the list or mechanism from which units can actually be drawn: an address register, a database table, a clinic's appointment system. Units missing from the frame can never be sampled, which is called undercoverage. The sampling mechanism is the rule that decides which units of the frame end up in the data, and it is the one most often left unstated."
                        "\n\n"
                        "Population quantities are parameters, written with Greek letters, and sample quantities are statistics, written with Latin ones: n observations with mean x̄ and standard deviation s estimate a population of N units with mean μ and standard deviation σ. A parameter is fixed but unknown. A statistic is known, but it would have come out differently if another sample had been drawn."
                    ),
                },
                {
                    "title": "Why random sampling licenses inference",
                    "body": (
                        "In a simple random sample every subset of n units of the frame has the same chance of being chosen. Two consequences follow. First, every unit has the same inclusion probability, n/N, so the sample mean is an unbiased estimator of μ: averaged over all possible samples it equals the truth. Second, the differences between possible samples are governed by probability rather than by anybody's choices, which is why a standard error and a confidence interval can be computed from a single sample. When sampling is with replacement, or the population is much larger than the sample, the draws are independent and the standard error of the mean is σ/√n; without replacement from a small population it is smaller by the finite-population factor √((N − n)/(N − 1)), which is close to 1 when n is a small share of N."
                        "\n\n"
                        "Random does not have to mean equal chances. Stratified samples, cluster samples and designs that deliberately over-sample small groups are all probability samples, provided every unit's inclusion probability π_i is known and positive. Each sampled unit then gets the weight 1/π_i, the number of population units it stands for, which is the idea behind the Horvitz–Thompson estimator."
                    ),
                },
                {
                    "title": "How samples go wrong",
                    "body": (
                        "Most failures are not bad luck but a mechanism that favours some units over others:"
                        "\n\n"
                        "- Convenience samples take whoever is easy to reach: website visitors, the students in one class, the customers who answered an email."
                        "\n"
                        "- Self-selection lets units decide whether to take part, and people with strong views or more free time decide differently."
                        "\n"
                        "- Nonresponse removes sampled units that refuse or cannot be contacted, and they rarely resemble those who answered."
                        "\n"
                        "- Undercoverage leaves part of the population out of the frame altogether."
                        "\n"
                        "- Survivorship keeps only units that lasted long enough to be observed, such as firms still trading or patients who stayed in a study."
                        "\n\n"
                        "Each produces selection bias: a gap between the average estimate and the parameter that no amount of extra data closes. In Step 8 of the build, a convenience sample that reaches the richer half of 50,000 households three times as often overestimates mean income by about 9.4 thousand at every sample size. Its t intervals narrow around the wrong value, so their coverage falls from 0.685 at n = 25 to 0.053 at n = 100 and 0.000 at n = 400."
                    ),
                },
                {
                    "title": "Repairing a known mechanism, and when you cannot",
                    "body": (
                        "If the selection mechanism is known, it can be undone. Weighting each respondent by 1 divided by their chance of being reached restores the population's composition, and the code below shows the bias disappearing. In practice the chances are rarely known. Survey statisticians estimate them from auxiliary variables that are known for the whole population, such as age and region from a census, and adjust the weights until the sample's totals match the population's (post-stratification or raking). Such adjustment only corrects for the variables it uses: if, within each age and region group, the people who answer still differ from those who do not, the bias remains."
                        "\n\n"
                        "Two habits follow. Describe the sampling mechanism in every report, in a sentence a reader can check. And compare the sample with any population figures you know, such as the share of each region or age group. A sample that misses the known totals will probably miss unknown ones too, but a sample that matches them is not thereby proven representative: it was matched only on what was measured."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: an online survey of a town",
                "body": (
                    "A town has 10,000 households: 6,000 with an income of 30 thousand a year and 4,000 with 80 thousand. The population mean is (6,000 × 30 + 4,000 × 80) / 10,000 = 50 thousand. An online survey is sent to every household. Lower-income households respond with probability 0.1 and higher-income households with probability 0.3, so about 600 and 1,200 respond."
                    "\n\n"
                    "The respondents' mean is (600 × 30 + 1,200 × 80) / 1,800 = 63.33 thousand, a bias of 13.33 thousand. Richer households are 40% of the town but two thirds of the respondents. Sending the survey to a town twice the size doubles every count and leaves 63.33 unchanged: the bias comes from the mechanism, not from the sample size."
                    "\n\n"
                    "Because the response probabilities are known here, weighting repairs the estimate. Each lower-income respondent stands for 1 / 0.1 = 10 households and each higher-income respondent for 1 / 0.3 = 3.33. The weights add up to 600 × 10 + 1,200 × 3.33 = 10,000, the whole town, and the weighted mean is (6,000 × 30 + 4,000 × 80) / 10,000 = 50 thousand, the true value. Without knowing the 0.1 and the 0.3 no such correction is possible, and nothing in the respondents' answers reveals them."
                ),
            },
            "code": {
                "title": "Random, convenience and reweighted samples from 100,000 incomes",
                "source": _CODE_POPULATION,
                "explanation": (
                    "The population's mean income is 41.88 thousand. Random samples are unbiased at every size (bias 0.09, 0.10 and 0.02) and their spread falls from 2.49 to 0.82 to 0.28 as n grows tenfold each time. The convenience sample's bias stays between 9.30 and 9.58 thousand at n = 100, 1,000 and 10,000, while its spread shrinks just as fast. Weighting each response by 1 over its relative chance of being reached removes the bias (0.22, −0.13 and 0.02), at the cost of a slightly larger spread than a random sample of the same size."
                ),
            },
            "practice": [
                "Pick a dataset you know and write down its target population, unit of observation, sampling frame and sampling mechanism. Which of the four would a sceptical reader question first?",
                "In Step 8 of the build notebook, change the convenience sampler so that richer households are reached 1.5 times as often instead of 3 times, rerun the table with coverage and bias_and_rmse, and report the bias and the coverage at n = 400.",
                "Answer Question 3 of the build notebook's exercises: weight each convenience-sample household by 1 divided by its relative chance of being reached, and check with bias_and_rmse that the bias disappears.",
                "A company surveys the customers who contacted support last month about their overall satisfaction. Name two selection mechanisms at work and the direction in which each probably biases the result.",
            ],
            "build_step": 8,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "Mean, median and mode",
            "definition": "The mean is the arithmetic average, the median is the middle value and the mode is the most frequent value.",
            "application": "Skewed income data are often better summarised by the median because the mean is pulled by the tail.",
            "pitfall": "Reporting only the mean hides skew and extreme values that change the decision.",
            "objectives": [
                "Compute the mean, the median (for odd and even n) and every mode of a dataset, by hand and with the median function of Step 3 of the build.",
                "Explain the mean as the value that minimises squared error and the median as the value that minimises absolute error, and use this to predict how each reacts to an extreme value.",
                "Choose the centre that answers a given question, such as a total budget or a typical household, and report it with n and a matching measure of spread.",
            ],
            "sections": [
                {
                    "title": "Three answers to three questions",
                    "body": (
                        "Each measure of centre is the best single number under a different definition of best. Suppose you summarise values x_1, …, x_n by one number c and pay a penalty for every miss:"
                        "\n\n"
                        "    squared error  Σ (x_i − c)²  is smallest at c = x̄, the mean"
                        "\n"
                        "    absolute error  Σ |x_i − c|  is smallest at c = the median"
                        "\n"
                        "    0–1 error  (number of x_i ≠ c)  is smallest at c = the mode"
                        "\n\n"
                        "For the mean, the derivative of Σ (x_i − c)² is −2 Σ (x_i − c), which is zero when c = Σ x_i / n. For the median, moving c a little to the right lowers the penalty of every value above c and raises it for every value below c, so the total keeps falling until half the values lie on each side. The mode simply maximises the number of exact hits."
                        "\n\n"
                        "This view explains their behaviour. A value 100 units away adds 10,000 to the squared penalty but only 100 to the absolute one, so the mean is pulled hard by extreme values and the median hardly at all. It also explains the mean's arithmetic power: n × x̄ is the total, which is why budgets, totals and expected values need the mean even when the data are skewed."
                    ),
                },
                {
                    "title": "Computing them correctly",
                    "body": (
                        "The median sorts the values. For odd n it is the middle one; for even n every value between the two middle ones minimises the absolute error, and the convention is to report their average. The median of 3, 1, 2 is 2, and the median of 2, 4, 4, 5, 7, 8, 9, 11, 12, 30 is (7 + 8) / 2 = 7.5. Sorting costs O(n log n); NumPy's median uses a partial sort (np.partition) instead, because only the middle positions matter."
                        "\n\n"
                        "A mode is any value that occurs most often, so a dataset can have several: 1, 2, 2, 3, 3 has modes 2 and 3, and both should be reported. For continuous measurements recorded to many decimals almost every value is unique, and the mode is reported instead as the tallest bin of a histogram, which depends on the bins: in the code below the modal bin of the same 300 waiting times moves from [8, 9) to [4, 8) as the bin width and starting point change."
                        "\n\n"
                        "Missing values must be removed before any of the three is computed. pandas does this by default; plain NumPy does not, and np.mean of an array that contains nan returns nan."
                    ),
                },
                {
                    "title": "Skew pulls the mean away from the middle",
                    "body": (
                        "In a symmetric distribution the mean and the median coincide. In a right-skewed one, such as incomes, waiting times or house prices, the long right tail pulls the mean above the median. In the build notebook's simulated population of 50,000 incomes the mean is 41.797 thousand and the median 34.935, and in the diabetes data the disease-progression score has mean 152.13 and median 140.50. The order mean > median > mode is a common pattern for right skew, but it is a rule of thumb, not a theorem: discrete and multimodal distributions can break it."
                        "\n\n"
                        "A gap between the mean and the median is therefore a cheap diagnostic, and a gap that is large relative to the spread deserves a closer look. It does not say what caused it. A single data-entry error and a genuinely long tail both produce it, and only looking at the values, as Steps 3 and 4 of the build do with robust statistics, histograms and shape measures, tells them apart. The mean and the median are both correct calculations either way; what differs is which question each one answers."
                    ),
                },
                {
                    "title": "Reporting a centre",
                    "body": (
                        "Decide first what the number is for:"
                        "\n\n"
                        "- To total or to forecast a sum, such as revenue, hours worked or a budget, report the mean: the median household income multiplied by the number of households is not the town's income."
                        "\n"
                        "- To describe a typical unit when the values are skewed or contaminated, report the median and say that it is the median."
                        "\n"
                        "- For categories, such as the most common product or the usual household size, report the mode together with its share."
                        "\n\n"
                        "Then add context: n, a measure of spread that matches the centre (the standard deviation with the mean, the IQR with the median), and the number of missing values removed. When the mean and the median differ substantially, reporting both is often the most honest choice, because each answers a question a reader may have. A trimmed or winsorized mean, from Step 3 and the exercises of the build, is a compromise: for clean data it behaves almost like the mean, and it resists a few wild values almost like the median."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: nine household incomes",
                "body": (
                    "Nine households report incomes, in thousands: 22, 25, 27, 28, 30, 31, 33, 35 and 240. The sum is 471, so the mean is 471 / 9 = 52.33. Sorted, the fifth value is the median: 30. No value repeats, so every value is a mode and the mode says nothing useful."
                    "\n\n"
                    "Only one household, the one with 240, earns more than the mean. Calling 52.33 the typical income would therefore describe nobody: the other eight earn between 22 and 35."
                    "\n\n"
                    "The two centres minimise different penalties. At c = 52.33 the sum of squared errors is 39,748 and the sum of absolute errors 375.33; at c = 30 they are 44,237 and 237. Each centre wins on its own criterion."
                    "\n\n"
                    "Suppose the 240 was a typing error for 40. The mean falls to 271 / 9 = 30.11 while the median stays at 30: one value moved the mean by 22.22 thousand and the median not at all. But if the 240 is real and the question is the total income of the nine households, only the mean answers it: 9 × 52.33 = 471, whereas 9 × 30 = 270 misses more than 40% of the total."
                ),
            },
            "code": {
                "title": "The mean and the median as minimisers, and the mode of continuous data",
                "source": _CODE_CENTRE,
                "explanation": (
                    "A grid search over c from 0 to 100 finds the smallest squared error at 52.33, the mean, and the smallest absolute error at 30.00, the median. Correcting 240 to 40 moves the mean to 30.11 while the median stays at 30.00. For household sizes the mode, 2, is meaningful. The 300 continuous waiting times have 264 distinct values, the most frequent occurring only 3 times, and the modal bin moves from [8, 9) with 1-minute bins to [6, 8), [5, 7) and [4, 8) as the bins change, while the median stays 7.77."
                ),
            },
            "practice": [
                "Compute by hand the mean, the median and every mode of 3, 7, 7, 2, 9, 3, 10, 4, then check with median from Step 3 of the build notebook and multimode from its exercises.",
                "Show that adding a constant k to every value adds k to the mean, the median and the mode, and that multiplying every value by k > 0 multiplies all three by k. Which of the three changes when only the largest value is doubled?",
                "In the build notebook's integration section, compare the mean and the median of each diabetes column in the tables from describe_frame and robust_and_shape. For which columns is the mean above the median, and does the sign of their skewness (G1) agree?",
                "Find a published figure described as an average salary, house price or waiting time. Decide whether it is a mean or a median and whether that choice suits the question the publication is answering.",
            ],
            "build_step": 3,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Variance and standard deviation",
            "definition": "Variance is the average squared deviation from the mean, and standard deviation is its square root in the original units.",
            "application": "Standard deviation expresses typical distance from the mean, but assumes the mean and squared deviations are meaningful.",
            "pitfall": "Comparing standard deviations across very different groups without checking shape can mislead.",
            "objectives": [
                "Compute a sample variance and standard deviation by hand from deviations, and state when to divide by n − 1 and when by n.",
                "Explain why the one-pass shortcut formula fails for large values, and implement Welford's update and the merge of two partial results, as in Step 1 of the build.",
                "Interpret a standard deviation with Chebyshev's bound and the normal 68–95–99.7 rule, and recognise when neither describes the data.",
            ],
            "sections": [
                {
                    "title": "Deviations, squares and degrees of freedom",
                    "body": (
                        "The deviations x_i − x̄ always sum to zero, so their average says nothing about spread. Squaring makes every deviation count positively and weights large ones heavily. The two standard versions differ only in the divisor:"
                        "\n\n"
                        "    σ² = (1/N) Σ (x_i − μ)²     the variance of a whole population of N values"
                        "\n"
                        "    s² = (1/(n − 1)) Σ (x_i − x̄)²     the sample variance, an estimate of σ²"
                        "\n\n"
                        "Why n − 1? The sample deviations are measured from x̄, which is the point closest to the data in squared distance, closer than the unknown μ. So Σ (x_i − x̄)² is on average too small, and the shortfall is exactly one σ²: its expected value is (n − 1)σ², not nσ². Dividing by n − 1, Bessel's correction, makes s² unbiased. Equivalently, once x̄ is fixed only n − 1 deviations are free to vary, because the last one is determined by the zero sum: the sum of squares has n − 1 degrees of freedom."
                        "\n\n"
                        "The standard deviation s = √s² returns to the original units. s is not unbiased for σ, even though s² is unbiased for σ², because the square root bends the average down. Libraries differ in their default divisor: np.var and np.std divide by n (ddof=0), pandas by n − 1 (ddof=1)."
                    ),
                },
                {
                    "title": "Computing a variance safely in one pass",
                    "body": (
                        "The algebraically equivalent shortcut s² = (Σ x_i² − (Σ x_i)²/n) / (n − 1) needs only two running sums, which makes it tempting for streams. In floating point it subtracts two huge, nearly equal numbers. A double carries about 16 significant digits; for values near 10⁹ the squares are near 10¹⁸, and a spread of a few units lives in the digits that the subtraction cancels. In Step 1 of the build, the four values 10⁹ + 4, 10⁹ + 7, 10⁹ + 13 and 10⁹ + 16, whose variance is 30, give −170.67 with the shortcut."
                        "\n\n"
                        "Welford's algorithm keeps three numbers, the count, the running mean and M₂, the running sum of squared deviations from the current mean, and updates them for each new value x:"
                        "\n\n"
                        "    n ← n + 1,   δ = x − x̄,   x̄ ← x̄ + δ/n,   M₂ ← M₂ + δ·(x − x̄)"
                        "\n\n"
                        "where the last update uses the new mean. The variance at any moment is M₂ / (n − ddof). Each update adds a product of two deviations, both small numbers, so nothing cancels catastrophically, and the memory needed is three numbers however long the stream."
                    ),
                },
                {
                    "title": "Merging partial results",
                    "body": (
                        "Large datasets are processed in pieces: partitions in a database, workers in a cluster, one file per day. Two Welford states (n_a, x̄_a, M₂_a) and (n_b, x̄_b, M₂_b) combine exactly:"
                        "\n\n"
                        "    n = n_a + n_b,   δ = x̄_b − x̄_a,   x̄ = x̄_a + δ·n_b/n,   M₂ = M₂_a + M₂_b + δ²·n_a·n_b/n"
                        "\n\n"
                        "The first two terms of M₂ are the spread within each part; the last is the spread between the parts, which is zero only when their means agree. This pairwise formula, due to Chan, Golub and LeVeque, makes the variance mergeable, like a count or a sum, and it is how distributed engines compute it. In Step 1 of the build, merging the states of four chunks of 100,000 simulated readings reproduces NumPy's mean and variance to within 2.5 × 10⁻¹⁴, and the integration section streams the diabetes target in five chunks and recovers pandas' standard deviation, 77.0930."
                        "\n\n"
                        "Merging also exposes a reporting trap: the variance of a combined group is not the average of the group variances. Two groups that are each tightly clustered but have different means can have a large combined variance, and the δ² term is exactly that difference."
                    ),
                },
                {
                    "title": "Reading a standard deviation",
                    "body": (
                        "A standard deviation is a typical distance from the mean, in the data's own units, but how far the values actually stray depends on the shape of the distribution. Two reference points help:"
                        "\n\n"
                        "- Chebyshev's inequality holds for every distribution: at least 1 − 1/k² of the values lie within k standard deviations of the mean, so at least 75% lie within 2 and at least 88.9% within 3."
                        "\n"
                        "- For normal data the shares are about 68%, 95% and 99.7% within 1, 2 and 3 standard deviations."
                        "\n\n"
                        "Real data usually sit between these extremes. A right-skewed variable such as income has most of its values packed below the mean and a long tail above it, so mean ± 2 SD can include impossible negative values. A single gross error inflates the standard deviation enormously: in Step 3 of the build one 5.2 typed for 0.52 multiplies the standard deviation of ten reaction times by 31. The coefficient of variation, s / x̄, compares spread across variables with different units, but only for positive quantities measured from a true zero, such as weights or prices, and not for temperatures in degrees Celsius."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: four values, by hand and by Welford",
                "body": (
                    "Take 4, 7, 13 and 16. The mean is 40 / 4 = 10, the deviations are −6, −3, 3 and 6 (they sum to zero), and their squares 36, 9, 9 and 36 sum to 90. The sample variance is 90 / 3 = 30 and the standard deviation √30 = 5.477. Dividing by n instead gives 22.5 and 4.743, NumPy's defaults."
                    "\n\n"
                    "Now run Welford's update from the empty state, with n, x̄ and M₂ all 0:"
                    "\n\n"
                    "    x = 4:  n = 1, x̄ = 4, M₂ = 0"
                    "\n"
                    "    x = 7:  n = 2, x̄ = 5.5, M₂ = 0 + 3 × (7 − 5.5) = 4.5"
                    "\n"
                    "    x = 13: n = 3, x̄ = 8, M₂ = 4.5 + 7.5 × (13 − 8) = 42"
                    "\n"
                    "    x = 16: n = 4, x̄ = 10, M₂ = 42 + 8 × (16 − 10) = 90"
                    "\n\n"
                    "M₂ / (n − 1) = 30, without storing the values. Merging the state of 4 and 7, which is (2, 5.5, 4.5), with the state of 13 and 16, (2, 14.5, 4.5), gives δ = 9 and M₂ = 4.5 + 4.5 + 81 × 2 × 2 / 4 = 90 again."
                    "\n\n"
                    "Finally add 10⁹ to every value. The variance is still 30, and Welford returns exactly 30.0. The shortcut formula returns −170.67: the two sums it subtracts are both about 4 × 10¹⁸, where neighbouring floating-point numbers are 512 apart, and the true difference, 90, is smaller than that gap."
                ),
            },
            "code": {
                "title": "The shortcut formula against Welford on timestamps",
                "source": _CODE_VARIANCE,
                "explanation": (
                    "For 1000 values near 1.7 × 10⁹ with a true standard deviation of 1, the shortcut formula returns a variance of −1574.438438, which is impossible, while Welford's one-pass update and NumPy's two-pass computation agree on 0.955001. The last two lines show the ddof convention: for 4, 7, 13, 16, np.var gives 22.50 while np.var(ddof=1) and pandas' .var() give 30.00, and the standard deviations are 4.7434 and 5.4772."
                ),
            },
            "practice": [
                "Compute s² and the divisor-n variance by hand for 2, 4, 4, 4, 5, 5, 7, 9, then trace welford_update from Step 1 of the build notebook over the same values and check that M₂ ends at the sum of squared deviations.",
                "Show algebraically that Σ (x_i − x̄)² = Σ x_i² − n·x̄², and explain in one sentence why the left side is safe in floating point and the right side is not.",
                "In Step 1 of the build notebook, merge the four chunk states in reverse order with merge_moments and compare the result with the forward order to the last digit. Are they identical, and why might they not be?",
                "Two classes of 30 pupils have test-score means of 60 and 80 and standard deviations of 5 and 6. Use merge_moments to find the standard deviation of all 60 pupils, and explain why it is larger than both.",
            ],
            "build_step": 1,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Range, quartiles and IQR",
            "definition": "Quartiles split ordered data into quarters, and the interquartile range is the distance between the first and third quartiles.",
            "application": "The IQR is resistant to extremes and pairs naturally with the median.",
            "pitfall": "Computing quartiles with different rules can give slightly different values; report the method when precision matters.",
            "objectives": [
                "Compute quartiles and the IQR by hand with NumPy's default position h = (n − 1)q and with at least one other rule from the Hyndman–Fan family.",
                "Explain why the range grows with the sample size while the IQR settles, and choose between them for a given purpose.",
                "Build a five-number summary and Tukey's fences, and use the fences to select values for investigation rather than deletion.",
            ],
            "sections": [
                {
                    "title": "Order statistics and sample quantiles",
                    "body": (
                        "Sorting n values gives the order statistics, the same values listed from smallest to largest. The first and the last are the minimum and the maximum, the middle one is the median, and the quartiles cut off the lowest and the highest quarter. Together, the minimum, the first quartile Q₁, the median, the third quartile Q₃ and the maximum form the five-number summary, which is what a box plot draws."
                        "\n\n"
                        "A quantile function Q(q) maps a probability q to the value with a fraction q of the data below it. For a continuous population it is the inverse of the cumulative distribution function. For a sample it is ambiguous, because the empirical distribution function jumps by 1/n at each observation. A quarter of ten values is 2.5 values, so no observation splits the data exactly a quarter of the way, and statistical packages disagree about which value between two neighbouring order statistics to report."
                        "\n\n"
                        "Hyndman and Fan (1996) compared nine rules used by statistical software. Three of them pick or average order statistics without interpolating. The other six compute a fractional position h in the sorted data and interpolate linearly between the two order statistics on either side of it. NumPy implements all nine through the method argument of np.quantile, and Step 2 of the build implements five of the interpolating ones."
                    ),
                },
                {
                    "title": "The rule NumPy and pandas use",
                    "body": (
                        "NumPy's default, method='linear', is also the default of pandas and of R (where it is called type 7). With positions counted from 0, the q-quantile sits at"
                        "\n\n"
                        "    h = (n − 1)·q,   Q(q) = x_(⌊h⌋) + (h − ⌊h⌋)·(x_(⌊h⌋+1) − x_(⌊h⌋))"
                        "\n\n"
                        "so the minimum is at q = 0, the maximum at q = 1, and the median in the middle, for every n. The other continuous rules differ only in the position: the Weibull rule (type 6) uses h = (n + 1)q − 1, Hazen's rule (type 5) uses h = nq − 1/2, and the median-unbiased rule (type 8), which Hyndman and Fan recommended, lies between them. Positions outside the data are clipped to the minimum or the maximum."
                        "\n\n"
                        "For the ten values 2, 4, 4, 5, 7, 8, 9, 11, 12, 30 the rules agree on the median, 7.5, but Q₃ is 10.5 with NumPy's default, 11 with Hazen's rule and 11.25 with Weibull's. As n grows the rules converge: in Step 2 of the build their values of Q₁ for standard normal samples differ by 0.035 at n = 10 and by 0.00016 at n = 10,000. State the rule whenever n is small or results are compared across software."
                    ),
                },
                {
                    "title": "Range against IQR",
                    "body": (
                        "The range, maximum minus minimum, uses only the two most extreme values. It is useful for checking validity (an age range of 0 to 212 years reveals an error) and for physical limits, but as a measure of spread it has two flaws. A single wild value sets it. And it grows with the sample size even when the population stays the same, because a larger sample reaches further into the tails. For standard normal data the average range is 3.70 at n = 20, 5.55 at n = 200, 6.88 at n = 2,000 and 8.02 at n = 20,000, while the average IQR is 1.244 at n = 20 and then stays at about 1.35, close to its population value 2 × 0.6745 = 1.349."
                        "\n\n"
                        "The IQR measures the spread of the middle half of the data. A quarter of the values at each end can move arbitrarily far outwards without changing it, so its breakdown point is 25%, and for normal data IQR / 1.349 estimates σ. The price is efficiency: for clean normal data the IQR is a noisier estimate of spread than s, because it ignores the information in the tails. Report the IQR with the median and the standard deviation with the mean, so that the centre and the spread answer the same question."
                    ),
                },
                {
                    "title": "Box plots and Tukey's fences",
                    "body": (
                        "Tukey's box plot draws a box from Q₁ to Q₃ with a line at the median, and whiskers out to the most extreme values that lie inside the fences"
                        "\n\n"
                        "    lower fence = Q₁ − 1.5·IQR,   upper fence = Q₃ + 1.5·IQR"
                        "\n\n"
                        "Points beyond the fences are drawn one by one. With 3 in place of 1.5 the fences mark far-out values. For normal data the 1.5 fences sit at about ±2.70σ, so about 0.7% of perfectly good values fall outside them: in a sample of 1,000 that is about 7 flagged points with nothing wrong. For skewed data many more legitimate values fall beyond the upper fence, because the fences assume rough symmetry."
                        "\n\n"
                        "Fences are a screening rule, not a deletion rule. A flagged value is a question to answer: is it a recording error, a different kind of unit, or a real extreme that matters? Because they are built from quartiles, the fences themselves are barely moved by the values they flag, which is what makes them more reliable than a rule based on the mean and the standard deviation. Step 3 of the build writes tukey_fences on top of your quantile function and uses it to catch a typing error that the classical z-score rule misses."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: quartiles of ten values under two rules",
                "body": (
                    "Sort the data: 2, 4, 4, 5, 7, 8, 9, 11, 12, 30. So n = 10 and, counting positions from 0, x_(0) = 2 and x_(9) = 30."
                    "\n\n"
                    "With NumPy's default, Q₁ sits at h = 9 × 0.25 = 2.25, a quarter of the way from x_(2) = 4 to x_(3) = 5, so Q₁ = 4 + 0.25 × 1 = 4.25. Q₃ sits at h = 9 × 0.75 = 6.75, three quarters of the way from x_(6) = 9 to x_(7) = 11, so Q₃ = 9 + 0.75 × 2 = 10.5. The median sits at h = 4.5, halfway between 7 and 8: 7.5. The IQR is 10.5 − 4.25 = 6.25."
                    "\n\n"
                    "With the Weibull rule, h = 11q − 1. For Q₁, h = 1.75, between x_(1) = 4 and x_(2) = 4, so Q₁ = 4. For Q₃, h = 7.25, so Q₃ = 11 + 0.25 × 1 = 11.25. The IQR becomes 7.25, 16% larger, from the same ten numbers."
                    "\n\n"
                    "Tukey's fences with NumPy's quartiles are 4.25 − 1.5 × 6.25 = −5.125 and 10.5 + 9.375 = 19.875, so 30 is flagged. Removing it changes the range from 28 to 10 and the standard deviation from 7.98 to 3.41, but the IQR only from 6.25 to 5.0: the IQR was barely influenced by the value that dominated the other two."
                ),
            },
            "code": {
                "title": "Quartile rules, Tukey's fences, and range against IQR",
                "source": _CODE_QUARTILES,
                "explanation": (
                    "The first line reproduces NumPy's position h = 2.25 and Q₁ = 4.25 by hand. The table shows the IQR of the same ten values ranging from 6.25 with the linear rule, which pandas also uses, to 7.25 with the Weibull rule. Tukey's fences [−5.125, 19.875] flag only 30. Over 200 normal samples of each size the average range climbs from 3.70 at n = 20 to 8.02 at n = 20,000, while the average IQR goes from 1.244 to about 1.35 and stays there."
                ),
            },
            "practice": [
                "Compute Q₁, the median and Q₃ by hand for 3, 6, 7, 8, 8, 10, 13, 15, 16, 20, 41 with NumPy's default rule, then check with quantile from Step 2 of the build notebook and with np.quantile.",
                "Use quantile with method='hazen' and method='weibull' on the same eleven values and report how much the IQR changes from the linear rule.",
                "In the build notebook's integration section, the robust_and_shape table counts Tukey outliers in each diabetes column. Take the column with the most, list its flagged values, and decide whether they look like errors or plausible extremes.",
                "Explain to a colleague why the range of daily website visits over a year cannot be compared with the range over a single month, and propose a measure of spread that can be compared.",
            ],
            "build_step": 2,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Shape: skewness and kurtosis",
            "definition": "Skewness measures asymmetry and kurtosis measures tail weight relative to a normal distribution.",
            "application": "A positive skew means a long right tail, which often makes a mean larger than a median.",
            "pitfall": "Kurtosis is not a simple measure of peakedness, and its interpretation depends on the definition used.",
            "objectives": [
                "Compute the moment skewness g₁ and excess kurtosis g₂ from central moments by hand, and convert them to the adjusted G₁ and G₂ that pandas reports.",
                "Interpret skewness as asymmetry and kurtosis as tail weight, using the reference values of the normal, uniform and exponential distributions.",
                "Judge how precisely a sample estimates skewness and kurtosis, and look at shape directly with the Sturges, Scott and Freedman–Diaconis histogram rules of Step 4 of the build.",
            ],
            "sections": [
                {
                    "title": "Moments and standardised moments",
                    "body": (
                        "The k-th central moment of a sample is the average k-th power of the deviations, m_k = (1/n) Σ (x_i − x̄)^k. The second is the variance with divisor n. Odd powers keep the sign of a deviation and even powers do not, which is what makes the third moment a measure of asymmetry and the fourth a measure of extremes. Dividing by the matching power of m₂ removes the units:"
                        "\n\n"
                        "    g₁ = m₃ / m₂^(3/2)     skewness"
                        "\n"
                        "    g₂ = m₄ / m₂² − 3     excess kurtosis"
                        "\n\n"
                        "The 3 is subtracted so that the normal distribution has excess kurtosis 0. Reference values are worth remembering: the normal has skewness 0 and excess kurtosis 0, the uniform 0 and −1.2, the exponential 2 and 6. Skewness is positive when the long tail is on the right, as for incomes, waiting times and file sizes, and negative when it is on the left, as for scores on an easy test, where most people are close to the maximum."
                        "\n\n"
                        "Skewness and the gap between the mean and the median usually point the same way, since a long right tail pulls the mean up, but they are different measurements and can disagree for multimodal or discrete data."
                    ),
                },
                {
                    "title": "Bias corrections and conventions",
                    "body": (
                        "g₁ and g₂ are biased in small samples, and many packages report adjusted estimators instead:"
                        "\n\n"
                        "    G₁ = g₁ · √(n(n − 1)) / (n − 2)"
                        "\n"
                        "    G₂ = (n − 1)·((n + 1)·g₂ + 6) / ((n − 2)(n − 3))"
                        "\n\n"
                        "pandas' .skew() and .kurt() return G₁ and G₂, while scipy.stats.skew and scipy.stats.kurtosis return g₁ and g₂ unless they are called with bias=False. For large n the difference vanishes, but for small n it is large: for 1, 2, 3, 4, 10 the excess kurtosis is −0.212 by one convention and 3.152 by the other, opposite signs from the same five numbers."
                        "\n\n"
                        "A second convention concerns the 3. Some software reports kurtosis without subtracting it, Pearson's kurtosis, for which the normal distribution scores 3; scipy.stats.kurtosis does this when called with fisher=False. Together that makes four possible numbers for the kurtosis of one dataset. Before comparing shape statistics from two tools, or from two papers, check which combination each uses, and state your own choice in any report. Step 4 of the build implements both versions in one function, skewness_kurtosis, so that you can reproduce either library."
                    ),
                },
                {
                    "title": "Kurtosis is about tails, not peaks",
                    "body": (
                        "Because m₄ raises deviations to the fourth power, kurtosis is dominated by the rarest, most extreme values. A value 5 standard deviations from the mean contributes 625 to the sum behind m₄ / m₂², a value 1 standard deviation away contributes 1. Kurtosis therefore measures how much of the variability comes from occasional large departures, that is, tail weight."
                        "\n\n"
                        "It is often described as peakedness, but the shape of the peak has little influence. A triangular distribution, with a sharp point at its centre, has excess kurtosis −0.6. A mixture of 90% N(0, 1) and 10% N(0, 10²), whose central bump looks like an ordinary rounded normal curve, has excess kurtosis 3 × 1000.9 / 10.9² − 3 = 22.27, because one value in ten comes from a distribution ten times wider. The code below estimates −0.60 and 22.69 from 200,000 draws of each."
                        "\n\n"
                        "High kurtosis is a practical warning. It means that the mean and the standard deviation are driven by a few observations, that a sample may or may not contain the rare values that matter, and that intervals for a variance that assume normality will be badly wrong. Heavy-tailed data, such as insurance claims or financial returns, call for robust summaries and plenty of plots."
                    ),
                },
                {
                    "title": "How precise are shape estimates?",
                    "body": (
                        "Shape statistics are noisy. For normal data the standard deviation of g₁ across samples is about √(6/n) and that of g₂ about √(24/n): at n = 100 these are 0.245 and 0.490, so a sample skewness of 0.3 is no evidence of asymmetry. The approximations are poor for small n, and for skewed or heavy-tailed populations the estimates are noisier still, because the rare values that dominate m₃ and m₄ may or may not appear in a given sample. In Step 4 of the build, 2000 exponential values give a skewness of 2.257 and an excess kurtosis of 8.440, against the true 2 and 6."
                        "\n\n"
                        "A histogram shows shape directly, but the picture depends on the bin width. Sturges' rule uses log₂ n + 1 bins, Scott's rule a width of 3.49·σ̂·n^(−1/3), and the Freedman–Diaconis rule a width of 2·IQR·n^(−1/3). For the same 2000 exponential values they give 12, 37 and 62 bins. Sturges' rule was designed for small, roughly normal samples and gives too few bins for large n; the Freedman–Diaconis rule, built on the IQR, copes better with skew and outliers. Try at least two widths before describing a shape."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the shape of five numbers",
                "body": (
                    "Take 1, 2, 3, 4 and 10. The mean is 4 and the median 3, a first hint of right skew. The deviations are −3, −2, −1, 0 and 6, and the central moments, averaging with divisor n = 5, are"
                    "\n\n"
                    "    m₂ = (9 + 4 + 1 + 0 + 36) / 5 = 10"
                    "\n"
                    "    m₃ = (−27 − 8 − 1 + 0 + 216) / 5 = 36"
                    "\n"
                    "    m₄ = (81 + 16 + 1 + 0 + 1296) / 5 = 278.8"
                    "\n\n"
                    "The single deviation of 6 contributes 216 to the sum of cubes, which is 180 in total, and 1,296 of the 1,394 in the sum of fourth powers. The skewness is g₁ = 36 / 10^1.5 = 1.138 and the excess kurtosis g₂ = 278.8 / 100 − 3 = −0.212."
                    "\n\n"
                    "pandas reports the adjusted versions. G₁ = 1.138 × √(5 × 4) / 3 = 1.697, half as large again. G₂ = 4 × (6 × (−0.212) + 6) / (3 × 2) = 3.152: the sign has flipped. With five values both numbers are mostly noise (the rough standard error of a skewness, √(6/5), is 1.10), and the honest summary is one value far above the others, which a dot plot shows at a glance."
                ),
            },
            "code": {
                "title": "Two conventions, the precision of shape estimates, and tails against peaks",
                "source": _CODE_SHAPE,
                "explanation": (
                    "SciPy's defaults give skewness 1.1384 and kurtosis −0.2120 for 1, 2, 3, 4, 10; with bias=False they match pandas, 1.6971 and 3.1520. Across 2000 normal samples, the standard deviation of the skewness is 0.474 at n = 20, 0.236 at n = 100 and 0.077 at n = 1000, close to √(6/n) from n = 100 on, and the kurtosis is about twice as variable. The pointed triangular distribution has excess kurtosis −0.60 and the rounded normal mixture 22.69 (theory 22.27)."
                ),
            },
            "practice": [
                "Compute g₁ and g₂ by hand for 2, 2, 3, 3, 3, 4, 9, then check with skewness_kurtosis from Step 4 of the build notebook, with bias=True and bias=False, and with pandas.",
                "Simulate 2000 samples of size 50 from an exponential distribution and find the 2.5% and 97.5% quantiles of their skewness. Would a sample skewness of 1 surprise you?",
                "In Step 4 of the build notebook, compare the three histograms of the exponential sample drawn with bin_edges and histogram_counts, and describe what each suggests about the shape near 0.",
                "Which diabetes column in the build notebook's integration table has the largest G₂? Look at its histogram and decide whether its tails or its peak explain the value.",
            ],
            "build_step": 4,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Standard error",
            "definition": "The standard error is the standard deviation of a statistic's sampling distribution.",
            "application": "It quantifies how much an estimate would move across repeated samples, and it shrinks with the square root of sample size.",
            "pitfall": "Reporting the standard error as if it were the standard deviation of the data overstates precision.",
            "objectives": [
                "Derive SE(x̄) = σ/√n from the variance of a sum of independent values, and estimate it with s/√n, including for a proportion.",
                "Decide whether a standard deviation or a standard error answers a question, and quantify by how much confusing them misleads in each direction.",
                "Use the square-root law to plan a sample size, and recognise when dependence or a different statistic changes the standard error.",
            ],
            "sections": [
                {
                    "title": "Where σ/√n comes from",
                    "body": (
                        "Let X₁, …, X_n be independent draws from a population with mean μ and variance σ². Variances of independent quantities add, and a constant factor comes out squared:"
                        "\n\n"
                        "    Var(X₁ + … + X_n) = nσ²,   Var(X̄) = Var((X₁ + … + X_n)/n) = nσ²/n² = σ²/n"
                        "\n\n"
                        "so the standard deviation of the sample mean, its standard error, is σ/√n. Nothing here assumes normality; it needs only independence and a finite variance. The code below checks it for exponential data: the standard deviation of 20,000 simulated means is 0.5010 at n = 4 against σ/√n = 0.5000, and 0.0623 at n = 256 against 0.0625."
                        "\n\n"
                        "σ is unknown, so in practice the standard error is estimated by s/√n, which is what scipy.stats.sem returns and Step 6 of the build writes as standard_error. The estimate is itself uncertain, and for small samples from skewed data it is often too small: for exponential samples of size 4 its median is 0.3617 when the truth is 0.5000. That extra uncertainty is what the t distribution pays for."
                        "\n\n"
                        "For a proportion p̂ of n yes-or-no outcomes, each outcome has variance p(1 − p), so SE(p̂) = √(p(1 − p)/n); with p̂ = 0.3 and n = 400 it is 0.0229."
                    ),
                },
                {
                    "title": "The square-root law and planning",
                    "body": (
                        "Because the standard error falls with √n, precision is expensive: halving it needs four times the data, and gaining one more decimal digit needs a hundred times as much. A survey with a standard error of 2 points at n = 400 needs n = 1,600 to reach 1 point."
                        "\n\n"
                        "Turned around, the law plans a study. To estimate a mean to within a margin m with about 95% confidence, solve 1.96·σ/√n = m for n:"
                        "\n\n"
                        "    n = (1.96·σ / m)²"
                        "\n\n"
                        "using a guess of σ from earlier data or a pilot study. For a proportion the worst case is p = 0.5, where n = (1.96 × 0.5 / m)², about 1,067 for a margin of 3 percentage points."
                        "\n\n"
                        "The law also says what does not matter. When the population is much larger than the sample, the standard error does not depend on the population size N at all: a random sample of 1,000 measures a country as precisely as a city. Only when n is a sizeable share of N does the finite-population factor √((N − n)/(N − 1)) shrink it noticeably. What matters is the number of independent observations and how variable they are."
                    ),
                },
                {
                    "title": "Standard deviation or standard error?",
                    "body": (
                        "The two answer different questions. The standard deviation describes the data: how far a typical individual value lies from the mean. It does not shrink as n grows. The standard error describes an estimate: how far the sample mean would typically move if the study were repeated. It shrinks like 1/√n. They are linked by SD = √n × SE."
                        "\n\n"
                        "Confusing them misleads by the factor √n, and the direction matters:"
                        "\n\n"
                        "- An SE presented as if it were an SD, for example standard-error bars on a chart that readers take to show spread, makes individual values look √n times less variable than they are. With n = 25 and s = 10, bars of ±2 suggest that individuals differ by a couple of units when they typically differ by ten. This version overstates precision, and it is common in published figures."
                        "\n"
                        "- An SD used where the SE belongs, for example mean ± 1.96 SD presented as a confidence interval for the mean, makes the estimate look √n times less precise than it is: ±19.6 instead of ±3.92."
                        "\n\n"
                        "Label every error bar, and choose the quantity that answers the reader's question: the spread of individuals, or the uncertainty of the estimate."
                    ),
                },
                {
                    "title": "When σ/√n is the wrong formula",
                    "body": (
                        "The formula is for the mean of independent observations. Three common situations break it:"
                        "\n\n"
                        "- Clustered or repeated data: pupils within schools, several visits per patient, many transactions per customer. Observations in a cluster resemble each other, so n overstates the amount of independent information and s/√n is too small. Compute the standard error at the level of the independent unit, or use methods built for clusters."
                        "\n"
                        "- Time series: today's value resembles yesterday's. Positive autocorrelation also makes the naive standard error too small."
                        "\n"
                        "- Other statistics: the median, a trimmed mean, a correlation or a ratio each have their own standard error. For normal data the median's is about √(π/2) ≈ 1.253 times the mean's (the code below measures 1.237 at n = 100), and for many statistics no simple formula exists; the bootstrap of Step 7 of the build estimates it by resampling."
                        "\n\n"
                        "In each case the standard error answers the same question, how much the estimate would vary over repetitions of the study, and the right formula is the one that matches how the study would actually be repeated."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: 25 measurements",
                "body": (
                    "A laboratory measures a quantity on 25 independent samples and finds a mean of 52.5 with a standard deviation of s = 10. The standard error is 10 / √25 = 2.0."
                    "\n\n"
                    "A 95% interval for the population mean with the normal value 1.96 is 52.5 ± 3.92, from 48.58 to 56.42. With the t critical value for 24 degrees of freedom, 2.064, it is 52.5 ± 4.13, slightly wider because s itself was estimated."
                    "\n\n"
                    "To halve the standard error to 1.0, the laboratory needs 4 × 25 = 100 samples, not 50. To reach a margin of ±1 at 95% it needs (1.96 × 10 / 1)² ≈ 384."
                    "\n\n"
                    "Now the two confusions. Reported as mean 52.5 with SD 2.0, the standard error would tell a reader that individual measurements typically lie within about ±4 of the mean, when in fact they spread over about ±20: five times (√25) less variability than there really is. Reported as 52.5 ± 19.6 (95% CI), the standard deviation would make the estimate look five times less precise than it is. The SD of 10 describes the measurements; the SE of 2 describes the mean."
                ),
            },
            "code": {
                "title": "Standard errors by simulation: means, medians and proportions",
                "source": _CODE_STANDARD_ERROR,
                "explanation": (
                    "For exponential data (σ = 1) the standard deviation of 20,000 simulated means matches σ/√n at every size: 0.5010 against 0.5000 at n = 4 and 0.0623 against 0.0625 at n = 256. A single sample's estimate s/√n is typically too small at n = 4 (median 0.3617) but close by n = 256 (0.0619). For normal data the median's standard error is 1.237 times the mean's, near √(π/2) = 1.253. The last line contrasts SD and SE: ±1.96 SE spans 7.84, ±1.96 SD spans 39.2."
                ),
            },
            "practice": [
                "Write standard_error, z_interval and t_interval in Step 6 of the build notebook, then explain why the t interval for the 25 simulated measurements is wider than both z intervals.",
                "A poll finds 540 of 1,200 respondents in favour. Compute p̂, its standard error, a 95% interval, and the sample size needed for a margin of 2 percentage points.",
                "Simulate 2000 studies, each with 20 pupils from each of 10 schools, where pupils in a school share a school effect with standard deviation 5 and have individual noise with standard deviation 10. Compare the standard deviation of the 2000 overall means with the naive s/√200 of one study.",
                "Find a chart in a report or paper with error bars. Decide from the caption or the methods whether they are SDs, SEs or confidence intervals, and say how your reading of the chart changes in each case.",
            ],
            "build_step": 6,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "Sampling distributions",
            "definition": "A sampling distribution is the distribution of a statistic over repeated samples of the same design.",
            "application": "Its spread and shape explain why confidence intervals and tests behave as they do.",
            "pitfall": "A single sample's histogram is not the sampling distribution of its mean.",
            "objectives": [
                "Enumerate or simulate the sampling distribution of a statistic and read off its centre, spread and shape.",
                "Explain how the central limit theorem shapes the sampling distribution of a mean, and how quickly skewness fades, as 2/√n for exponential data.",
                "Approximate a sampling distribution from one sample with the bootstrap, as Step 7 of the build does, and name the cases in which the approximation fails.",
            ],
            "sections": [
                {
                    "title": "A statistic is a random variable",
                    "body": (
                        "Before the data are collected, the sample mean is not a number but a random quantity: its value depends on which units happen to be drawn. The sampling distribution is the probability distribution of a statistic over all the samples the design could have produced, each weighted by its chance of being drawn. It depends on three things: the population, the sampling design including n, and the statistic. Change any one of them and the sampling distribution changes."
                        "\n\n"
                        "For a tiny population the sampling distribution can be listed exactly, as the worked example does. For realistic problems it is studied in three ways: by mathematics (the mean of n independent values has expectation μ and variance σ²/n), by simulation from a population you choose, as Step 8 of the build does, and by the bootstrap, which simulates from the sample itself. All three answer the same question: if the study were repeated, how would the answer vary?"
                        "\n\n"
                        "Keep three distributions apart. The population distribution describes individual units. The distribution of one sample, its histogram, is an estimate of the population distribution. The sampling distribution describes a statistic across repeated samples, and only it tells you how precise an estimate is."
                    ),
                },
                {
                    "title": "Shape: the central limit theorem and its speed",
                    "body": (
                        "The central limit theorem says that for independent values with a finite variance the standardised mean (X̄ − μ) / (σ/√n) approaches the standard normal distribution as n grows, whatever the shape of the population. It is a statement about a limit, and how fast the limit is approached depends on the population."
                        "\n\n"
                        "For the mean of n independent values, the skewness of the sampling distribution is the population's skewness divided by √n. Exponential data have skewness 2, so the mean of 4 values still has skewness 1, the mean of 16 has 0.5 and the mean of 64 has 0.25; the code below measures 0.996, 0.503 and 0.265. More skewed or heavier-tailed populations converge more slowly still, which is why the same n can be ample for one variable and too small for another."
                        "\n\n"
                        "Other statistics have other sampling distributions. The sample variance of normal data follows a scaled chi-square distribution with n − 1 degrees of freedom and is right-skewed for small n. The sample maximum does not become normal at all. The median is approximately normal for large n, with a spread that depends on how dense the population is around its median."
                    ),
                },
                {
                    "title": "The bootstrap: resampling the sample",
                    "body": (
                        "In practice there is one sample and no access to the population. The bootstrap, introduced by Bradley Efron in 1979, replaces the unknown population by the sample itself and simulates the study from it:"
                        "\n\n"
                        "1. Draw n values from the sample with replacement."
                        "\n"
                        "2. Compute the statistic on this resample."
                        "\n"
                        "3. Repeat B times, typically 1,000 to 10,000, and treat the B replicates as draws from the sampling distribution."
                        "\n\n"
                        "The standard deviation of the replicates estimates the standard error, and their 2.5% and 97.5% quantiles form the percentile interval. In Step 7 of the build, 2000 resamples of 40 simulated incomes give the median a bootstrap standard error of 2.914, a quantity for which no simple formula exists, while for the mean the bootstrap standard error, 2.328, is close to the formula s/√n = 2.371."
                        "\n\n"
                        "Two details matter. The replicates centre on the sample's own statistic, not on the population's, so the bootstrap estimates spread, not bias that is already in the sample. And because it resamples with replacement, the bootstrap variance of a mean is σ̂²/n, where σ̂² is the sample variance with divisor n, slightly smaller than s²/n."
                    ),
                },
                {
                    "title": "When resampling fails",
                    "body": (
                        "The bootstrap inherits every weakness of the sample it starts from:"
                        "\n\n"
                        "- Small samples. A resample can only contain values already seen, so tails that the sample missed never appear. In Step 8 of the build, percentile intervals for the mean of 10 exponential values cover the true mean in only 0.862 of 4000 simulations instead of 0.95."
                        "\n"
                        "- Extremes. A bootstrap replicate of the maximum equals the sample maximum whenever the largest value is drawn at least once, which happens with probability 1 − (1 − 1/n)^n, about 0.638 for n = 30 (0.625 in the code below). The bootstrap distribution is then a spike at the observed maximum, unlike the true sampling distribution, and the method fails for this statistic."
                        "\n"
                        "- Dependence. Resampling single observations destroys clusters and time order; resample whole clusters or blocks instead."
                        "\n"
                        "- Selection. A biased sample resampled 10,000 times is still biased: the bootstrap measures sampling variability only."
                        "\n\n"
                        "Refinements such as the bias-corrected and accelerated (BCa) interval, which scipy.stats.bootstrap offers, improve coverage in moderate samples, but none of them fixes the last three problems."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: every sample of two from three numbers",
                "body": (
                    "A population has three values, 1, 2 and 6, with mean μ = 3 and variance σ² = ((1 − 3)² + (2 − 3)² + (6 − 3)²) / 3 = 14/3 = 4.667. Draw n = 2 values with replacement. There are 3 × 3 = 9 equally likely ordered samples, and their means are"
                    "\n\n"
                    "    1, 1.5, 1.5, 2, 3.5, 3.5, 4, 4, 6"
                    "\n\n"
                    "This list is the whole sampling distribution of the mean. Its average is 27 / 9 = 3 = μ, so the mean is unbiased, and its variance is 2.333 = σ²/2, exactly as the formula σ²/n says. It is also skewed to the right, like the population: the largest mean, 6, is 3 above μ, while the smallest is only 2 below. Only 5 of the 9 samples, 0.556, give a mean within 1 of the truth."
                    "\n\n"
                    "Now pretend that the only sample observed was (1, 6), and bootstrap it. The four equally likely resamples (1, 1), (1, 6), (6, 1) and (6, 6) have means 1, 3.5, 3.5 and 6, with variance 3.125. That is the plug-in value σ̂²/2, where σ̂² = 6.25 is the variance of 1 and 6 with divisor n. The bootstrap gets the formula right but must use the sample's spread, 6.25, in place of the population's 4.667, so here it overstates the variance by a third."
                ),
            },
            "code": {
                "title": "An exact sampling distribution, the speed of the central limit theorem, and two bootstraps",
                "source": _CODE_SAMPLING,
                "explanation": (
                    "Enumerating all nine samples gives a mean of the means of 3.0000 and a variance of 2.3333, exactly μ and σ²/n. For exponential data the standard deviation of the mean halves each time n quadruples (1.005, 0.503, 0.250, 0.125) and its skewness follows 2/√n (2.018, 0.996, 0.503, 0.265). One sample of 40 gives a bootstrap SE of 0.110 next to s/√n = 0.112, both below the true 0.158 because this sample happens to be less spread out than the population. For the maximum, 0.625 of the bootstrap replicates equal the sample maximum."
                ),
            },
            "practice": [
                "List all 27 samples of size 3 from 1, 2, 6 drawn with replacement, and compute the sampling distribution of the median. Is the sample median unbiased for the population median, 2?",
                "In Step 7 of the build notebook, call bootstrap_replicates on the 40 incomes with np.mean and n_resamples of 200, 2000 and 20,000, and report how the bootstrap standard error and percentile_interval change.",
                "Simulate the sampling distribution of the sample variance for normal samples of size 5 and compare its skewness with that of the sampling distribution of the mean.",
                "Explain to a colleague why bootstrapping 10,000 times from a sample of 12 does not create the information of 10,000 observations.",
            ],
            "build_step": 7,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Bias and precision",
            "definition": "Bias is systematic error away from the target, while precision describes variability across repeated estimates.",
            "application": "A precise but biased estimate is confidently wrong, so both must be assessed.",
            "pitfall": "A larger sample reduces variability but does not remove selection or measurement bias.",
            "objectives": [
                "Define the bias, variance and mean squared error of an estimator, and prove that MSE = bias² + variance.",
                "Compute the bias and precision of the variance estimators with divisors n − 1, n and n + 1, and explain why the unbiased one does not have the smallest error.",
                "Measure bias, precision and RMSE by simulation with bias_and_rmse from Step 8 of the build, and distinguish statistical bias from selection and measurement bias.",
            ],
            "sections": [
                {
                    "title": "Accuracy has two parts",
                    "body": (
                        "An estimator θ̂ is a rule that turns data into a guess at a parameter θ. Across repeated samples it has a distribution, and two features of that distribution matter:"
                        "\n\n"
                        "    bias(θ̂) = E[θ̂] − θ     how far the average guess is from the truth"
                        "\n"
                        "    SD(θ̂) = √Var(θ̂)     how much the guesses scatter: the standard error"
                        "\n\n"
                        "Precision is the opposite of scatter. The mean squared error combines both. Writing θ̂ − θ as (θ̂ − E[θ̂]) + (E[θ̂] − θ) and expanding the square, the cross term has expectation zero, which leaves"
                        "\n\n"
                        "    MSE(θ̂) = E[(θ̂ − θ)²] = bias(θ̂)² + Var(θ̂)"
                        "\n\n"
                        "Target practice is the usual picture: a tight cluster away from the bullseye is precise but biased, and a wide cluster centred on it is unbiased but imprecise. A standard error, a confidence interval and a p-value all measure only the scatter. None of them can detect bias, because bias moves the whole cluster, and one study's data show only the cluster."
                    ),
                },
                {
                    "title": "Biased estimators can be better",
                    "body": (
                        "Unbiasedness is a desirable property but not a requirement. For normal data the sum of squared deviations SS = Σ (x_i − x̄)² has expectation (n − 1)σ² and variance 2(n − 1)σ⁴. Dividing it by d gives an estimator of σ² with"
                        "\n\n"
                        "    bias = σ²·((n − 1)/d − 1),   Var = 2(n − 1)σ⁴ / d²"
                        "\n\n"
                        "The divisor d = n − 1 removes the bias, and every larger divisor shrinks the variance. The mean squared error is smallest at d = n + 1, not at n − 1: with n = 5 and σ² = 4 the MSEs are 8.000, 5.760 and 5.333 for d = 4, 5 and 6, and the simulation below agrees. Shrinking an estimate towards zero, or towards a sensible prior value, trades a little bias for a large cut in variance; ridge regression and many regularisers in machine learning do exactly this."
                        "\n\n"
                        "The reverse trap also exists: unbiasedness does not survive transformation. s² is unbiased for σ², yet s is biased low for σ because the square root is concave; with n = 5 and σ = 2 the average s is about 1.88. Whether bias matters depends on how the estimate will be used."
                    ),
                },
                {
                    "title": "Bias that more data cannot fix",
                    "body": (
                        "Statistical bias of the kind above usually shrinks as n grows: the divisor-n variance has bias −σ²/n. The biases that damage real studies do not shrink:"
                        "\n\n"
                        "- Selection bias, when the sampling mechanism favours some units. In Step 8 of the build, a convenience sample overestimates mean income by about 9.4 thousand at n = 25, 100 and 400 alike."
                        "\n"
                        "- Measurement bias, when the instrument or the question is off: a scale that reads 0.5 kg heavy, a survey question that invites the socially acceptable answer."
                        "\n"
                        "- Nonresponse bias, when the people who do not answer differ from those who do."
                        "\n\n"
                        "Because precision keeps improving with n while these biases stay put, a large biased study is worse than a small one in a specific way: its standard errors are small, so its intervals confidently exclude the truth. In the same simulation, at n = 400 the bias of 9.39 makes up almost all of the RMSE of 9.50, the standard deviation is only 1.46, and the coverage of the t intervals falls to 0.000. Reporting a large n as if it settled the question is a common way to present a biased estimate as a precise one."
                    ),
                },
                {
                    "title": "Measuring bias and precision by simulation",
                    "body": (
                        "When no formula is available, simulate. Choose a population in which the truth is known, draw many samples with the real design, apply the estimator to each, and summarise:"
                        "\n\n"
                        "1. bias = average estimate − truth;"
                        "\n"
                        "2. SD = standard deviation of the estimates, with the number of repetitions as divisor, so that RMSE² = bias² + SD² holds exactly;"
                        "\n"
                        "3. RMSE = √(bias² + SD²), in the units of the estimate."
                        "\n\n"
                        "Report the Monte Carlo error too: with R repetitions the estimated bias is itself uncertain by about SD/√R. In the code below, 200,000 repetitions estimate the bias of the divisor-n variance as −0.793 against the exact −0.800, a difference of less than two Monte Carlo standard errors (2.275 / √200,000 ≈ 0.005)."
                        "\n\n"
                        "A simulation answers only the question it was set: its population, its design and its sample size. Vary them, especially the shape of the population and n, before trusting an estimator in general, and remember that real selection and measurement biases appear in a simulation only if you build them in, as Step 8 of the build does with its convenience sampler."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: dividing by n − 1, n or n + 1",
                "body": (
                    "Draw samples of n = 5 from a normal population with σ² = 4, and estimate σ² by SS/d, where SS is the sum of squared deviations from the sample mean. For normal data SS has expectation (n − 1)σ² = 16 and variance 2(n − 1)σ⁴ = 128."
                    "\n\n"
                    "- d = 4, the sample variance s²: expectation 16/4 = 4, bias 0, variance 128/16 = 8, MSE 8, RMSE 2.83."
                    "\n"
                    "- d = 5: expectation 3.2, bias −0.8, variance 128/25 = 5.12, MSE 0.64 + 5.12 = 5.76, RMSE 2.40."
                    "\n"
                    "- d = 6: expectation 2.667, bias −1.333, variance 128/36 = 3.556, MSE 1.778 + 3.556 = 5.333, RMSE 2.31."
                    "\n\n"
                    "The unbiased estimator has the largest error. Dividing by 6 makes every estimate 2/3 of the unbiased one: the average falls a third below the truth, but the scatter falls by a third too, and because the MSE counts the variance in squared units, the trade pays off."
                    "\n\n"
                    "Which to report? For description, and for further inference such as t intervals, use s² with n − 1, because the t distribution is built on it. If the variance estimate is itself the final answer and squared error is the right measure of loss, the biased version is better. The choice depends on how the number will be used, which is why bias and precision should be reported separately rather than blended into a single verdict."
                ),
            },
            "code": {
                "title": "Bias, spread and RMSE of three variance estimators",
                "source": _CODE_BIAS,
                "explanation": (
                    "Over 200,000 normal samples of size 5, the divisor n − 1 has bias 0.009 (theory 0) and RMSE 2.843 (√8 = 2.828); the divisor n has bias −0.793 (theory −0.800) and RMSE 2.409; the divisor n + 1 has bias −1.328 and the smallest RMSE, 2.314 (√5.333 = 2.309). The average s is 1.8817, below σ = 2. The sample maximum underestimates the upper limit 10 of a uniform distribution (average 8.332), and multiplying it by (n + 1)/n removes the bias (9.999)."
                ),
            },
            "practice": [
                "Prove MSE = bias² + variance by expanding E[(θ̂ − E[θ̂] + E[θ̂] − θ)²], and say which of the two terms a confidence interval accounts for.",
                "With bias_and_rmse from Step 8 of the build notebook, compare the mean and the median as estimators of the centre of a normal population with n = 20, and of the same population with 5% gross errors. Which wins in each case?",
                "In Step 8 of the build notebook, double every sample size in the convenience-sample loop, and predict the bias, the standard deviation and the coverage before running it.",
                "Name one measurement bias and one selection bias that could affect a dataset you work with, and say how you would estimate the size of each.",
            ],
            "build_step": 8,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "Correlation and covariance",
            "definition": "Covariance measures joint variation on the original scales, and correlation standardises it to a unitless measure.",
            "application": "Correlation is useful for screening linear association but does not identify a mechanism.",
            "pitfall": "Correlation does not imply causation, and a third variable can drive both.",
            "objectives": [
                "Compute a covariance and Pearson's r by hand from products of deviations, and explain how each reacts to a change of units.",
                "Recognise the patterns r cannot see (curvature, outliers, restriction of range, subgroups) and use Spearman's rank correlation where an association is monotone but not linear.",
                "Explain with an example how a third variable creates correlation without causation, and quantify the uncertainty of r with Fisher's transformation.",
            ],
            "sections": [
                {
                    "title": "Covariance: products of deviations",
                    "body": (
                        "Plot each pair (x_i, y_i) and draw a vertical line at x̄ and a horizontal line at ȳ. Points in the upper-right and lower-left quadrants have deviations with the same sign and a positive product; points in the other two quadrants have a negative one. The sample covariance averages these products:"
                        "\n\n"
                        "    s_xy = (1/(n − 1)) Σ (x_i − x̄)(y_i − ȳ)"
                        "\n\n"
                        "It is positive when large x tends to go with large y, negative for the opposite, and near zero when the quadrants balance. The covariance of a variable with itself is its variance, and the covariances of several variables, arranged in a table, form the covariance matrix, the starting point of principal component analysis and of regression."
                        "\n\n"
                        "Its weakness is its unit. The covariance of height in centimetres and weight in kilograms is measured in cm·kg, and recording height in metres divides it by 100. The size of a covariance therefore says nothing about the strength of an association; only its sign is directly interpretable. In the code below, multiplying x by 100 changes the covariance from 1.5 to 150 while the correlation stays at 0.7746."
                    ),
                },
                {
                    "title": "Pearson's r: a standardised covariance",
                    "body": (
                        "Dividing by both standard deviations removes the units:"
                        "\n\n"
                        "    r = s_xy / (s_x · s_y) = (1/(n − 1)) Σ z_x,i · z_y,i"
                        "\n\n"
                        "so r is the average product of z-scores. By the Cauchy–Schwarz inequality it lies between −1 and 1, and it reaches ±1 only when the points lie exactly on a straight line. Two further readings help. The least-squares line of y on x has slope b = r·s_y/s_x, so r is that slope measured in standard deviations. And r² is the share of the variance of y explained by the line: r = 0.7746 means the line explains 60% of the variance."
                        "\n\n"
                        "r is a statistic with its own sampling variability. For bivariate normal data, Fisher's transformation z = atanh(r) is approximately normal with standard error 1/√(n − 3). For the diabetes data of Step 5 of the build, r = 0.5865 between body-mass index and disease progression with n = 442 gives atanh(r) = 0.672 ± 1.96 × 0.0477, which transforms back to a 95% interval of [0.522, 0.644]. With small samples the interval is wide: the same calculation for n = 5 and r = 0.77 spans almost the whole range from −0.3 to 1."
                    ),
                },
                {
                    "title": "What r cannot see",
                    "body": (
                        "One number cannot describe a scatter plot. Anscombe (1973) built four datasets of 11 points with nearly identical means, variances and correlations, r = 0.816 or 0.817, that look completely different: a noisy line, a smooth curve, a perfect line with one outlier, and a vertical stack with one distant point. Step 5 of the build reproduces them, and their Spearman coefficients, 0.818, 0.691, 0.991 and 0.500, already tell them apart. The typical failures:"
                        "\n\n"
                        "- Curvature: y = x² on a symmetric range has r = 0, although y is a function of x."
                        "\n"
                        "- Outliers: in the code below, 20 unrelated points have r = 0.067, and adding one point at (10, 10) raises it to 0.811."
                        "\n"
                        "- Restriction of range: a correlation of 0.596 in the full data falls to 0.299 within the top 20% of x, as when a test is validated only on the students it admitted."
                        "\n"
                        "- Subgroups: two groups with different means can produce a correlation that exists in neither, or reverse one that exists in both (Simpson's paradox)."
                        "\n\n"
                        "Spearman's ρ, Pearson's r computed on ranks, measures monotone association and resists outliers, so it is the better default when a relationship may be curved but one-directional. Plot first, correlate second."
                    ),
                },
                {
                    "title": "Correlation, confounding and causation",
                    "body": (
                        "A correlation between X and Y can arise because X affects Y, because Y affects X, because a third variable affects both, because of how the units were selected, or by chance. Data on X and Y alone cannot tell these apart. In the code below a temperature series drives both ice-cream sales and drownings. The two correlate at r = 0.629, yet once the linear effect of temperature is removed from each, the correlation of what remains is −0.065. Temperature is a confounder."
                        "\n\n"
                        "Adjusting for a measured confounder in this way, by correlating residuals (a partial correlation) or by including the confounder in a regression, helps only for confounders that were measured and modelled correctly. Unmeasured ones remain, which is why randomised experiments, in which the investigator assigns X, are the standard design for causal claims."
                        "\n\n"
                        "Correlations are excellent for screening variables, for prediction and for generating hypotheses. A sentence of the form 'X increases Y' needs a design that rules out the alternatives, not a larger r. The same caution applies to Step 5 of the build: body-mass index correlates with disease progression at 0.5865 in the diabetes data, but the data cannot say what changing a patient's body-mass index would do."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a covariance and a correlation by hand",
                "body": (
                    "Five pairs: x = 1, 2, 3, 4, 5 and y = 2, 4, 5, 4, 5. The means are x̄ = 3 and ȳ = 4. The deviations are −2, −1, 0, 1, 2 for x and −2, 0, 1, 0, 1 for y, and their products, 4, 0, 0, 0 and 2, sum to 6."
                    "\n\n"
                    "    s_xy = 6/4 = 1.5,   s_x² = 10/4 = 2.5,   s_y² = 6/4 = 1.5"
                    "\n"
                    "    r = 1.5 / √(2.5 × 1.5) = 1.5 / 1.936 = 0.7746"
                    "\n\n"
                    "So r² = 0.60: the least-squares line, with slope b = s_xy / s_x² = 1.5 / 2.5 = 0.6 and intercept ȳ − b·x̄ = 4 − 1.8 = 2.2, explains 60% of the variance of y. Only two of the five points, the first and the last, contribute to the covariance at all; the middle three have a zero deviation in x or in y."
                    "\n\n"
                    "Measure x in hundredths, multiplying it by 100, and the covariance becomes 150 while r stays 0.7746. Swap x and y and r does not change either, whereas the slope of the line of x on y, 1.5 / 1.5 = 1.0, is not the reciprocal of 0.6. With n = 5, r = 0.77 is also very uncertain: Fisher's 95% interval runs from −0.34 to 0.98."
                ),
            },
            "code": {
                "title": "Units, confounding, restriction of range and an outlier",
                "source": _CODE_CORRELATION,
                "explanation": (
                    "The products of deviations 4, 0, 0, 0 and 2 give a covariance of 1.50 and r = 0.7746, as computed by hand, and rescaling x by 100 multiplies the covariance by 100 while leaving r unchanged. Ice-cream sales and drownings correlate at 0.629 only because temperature drives both: after removing its linear effect the correlation is −0.065. Restricting x to its top 20% lowers r from 0.596 to 0.299, and one extreme point turns r = 0.067 into 0.811."
                ),
            },
            "practice": [
                "Compute the covariance and the correlation by hand for x = 2, 4, 6, 8 and y = 3, 7, 5, 9, then check with covariance and correlation from Step 5 of the build notebook.",
                "Use average_ranks and spearman from Step 5 of the build notebook on Anscombe's dataset II and explain why Spearman's coefficient (0.691) is lower than Pearson's (0.816) even though the points lie on a smooth curve.",
                "In the build notebook's integration table, s3 correlates negatively with the target (r = −0.395). Give two different causal stories that would each produce this correlation, and a measurement that would tell them apart.",
                "Compute Fisher's 95% interval for r = 0.3 with n = 30 and with n = 300, and say what each interval allows you to conclude.",
            ],
            "build_step": 5,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Outliers and robust summaries",
            "definition": "An outlier is an observation far from the bulk of the data; robust summaries are designed to resist its influence.",
            "application": "A median and IQR often describe skewed or contaminated data more faithfully than a mean and standard deviation.",
            "pitfall": "Deleting an outlier without investigating it can remove the most informative observation in the dataset.",
            "objectives": [
                "Define the breakdown point and use it to rank the mean, trimmed mean, median, standard deviation, IQR and MAD by robustness.",
                "Detect outliers with Tukey's fences and robust z-scores, and explain why the rule |z| > 3 fails through masking, using the bound (n − 1)/√n.",
                "Follow an outlier procedure that investigates, documents, and reports results with and without the suspect values instead of deleting them silently.",
            ],
            "sections": [
                {
                    "title": "Influence and the breakdown point",
                    "body": (
                        "How far can one observation move a summary? Replace one of n values by a value Δ larger and the mean moves by Δ/n, without limit as Δ grows. The median moves at most to a neighbouring order statistic, however large Δ is. The breakdown point makes this precise: it is the smallest fraction of the data that, replaced by arbitrary values, can carry the summary arbitrarily far."
                        "\n\n"
                        "- Mean and standard deviation: 0, because a single value suffices."
                        "\n"
                        "- Trimmed mean with proportion p cut from each end: p. In Step 3 of the build the 10% trimmed mean resists 10% contamination by the value 50, at 0.509, but jumps to 6.697 at 20%."
                        "\n"
                        "- IQR: 25%."
                        "\n"
                        "- Median and MAD: 50%, the highest possible, because beyond half the data the outliers are the majority."
                        "\n\n"
                        "High breakdown has a price, efficiency. For clean normal data the median's standard error is about 1.25 times the mean's, and the MAD is a noisier estimate of σ than s. Trimmed means sit in between: a 10% or 20% trimmed mean loses little efficiency on normal data and gains a lot of protection."
                    ),
                },
                {
                    "title": "The MAD and robust z-scores",
                    "body": (
                        "The median absolute deviation is the median of the distances from the median:"
                        "\n\n"
                        "    MAD = median_i |x_i − median(x)|"
                        "\n\n"
                        "For normal data the MAD estimates 0.6745σ, so 1.4826 × MAD estimates σ. scipy.stats.median_abs_deviation returns the raw MAD unless it is called with scale='normal', which is a frequent source of disagreement between tools. A robust z-score replaces the mean and the standard deviation by these robust versions:"
                        "\n\n"
                        "    z_robust = (x − median) / (1.4826 × MAD)"
                        "\n\n"
                        "Iglewicz and Hoaglin proposed flagging values whose modified z-score, 0.6745·(x − median)/MAD, exceeds 3.5 in absolute value, which is the same quantity. Because neither the median nor the MAD is moved by the outliers, a gross error stands out clearly: the 5.2 typed among ten reaction times of about half a second has a robust z-score of 79.2."
                        "\n\n"
                        "The rule needs a positive MAD. When more than half of the values are identical, the MAD is 0 and every other value has an infinite robust z-score, so fall back on the IQR, on Tukey's fences or on known limits of the measurement."
                    ),
                },
                {
                    "title": "Why |z| > 3 fails: masking",
                    "body": (
                        "The classical rule flags values more than three standard deviations from the mean. Its hidden flaw is that the suspect values help compute the mean and the standard deviation that judge them. A large outlier inflates s, which shrinks its own z-score. In a sample of n values no z-score can exceed"
                        "\n\n"
                        "    |z_i| ≤ (n − 1)/√n"
                        "\n\n"
                        "which is 1.789 for n = 5, 2.846 for n = 10 and 3.750 for n = 16. With 10 or fewer values the rule |z| > 3 can never flag anything, however absurd the value. Several outliers mask each other even more. In the code below, 14 good readings near 100 and two errors at 160 and 165 give the errors z-scores of only 2.40 and 2.62, while the robust z-score rule and Tukey's fences flag both."
                        "\n\n"
                        "Swamping is the opposite failure: a cluster of outliers drags the mean and inflates the standard deviation so much that good values are flagged instead of the bad ones. Robust rules avoid both, because their centre and scale ignore the extremes. The classical rule is reasonable only for large samples from roughly normal data with at most one or two suspects."
                    ),
                },
                {
                    "title": "What to do with an outlier",
                    "body": (
                        "An outlier is a question, not a verdict. Work through it in order:"
                        "\n\n"
                        "1. Check the record. A typing slip (5.2 for 0.52), a unit mix-up (grams for kilograms), a sensor fault or a duplicated row can often be confirmed and corrected from the source."
                        "\n"
                        "2. Check the unit. A company among households or a test account among customers belongs to a different population; exclude it by a stated rule that would apply to every such unit."
                        "\n"
                        "3. If the value is real, keep it. Extreme but genuine values often carry the most information: the largest claims, the fastest failures, the patients who reacted badly."
                        "\n"
                        "4. Report the analysis with and without the suspect values, or use robust summaries whose answer does not depend on the decision."
                        "\n\n"
                        "Record every change in a cleaning log. Silent deletion is harmful twice over: it may remove the signal the study was looking for, and it makes standard errors and intervals too narrow, because the data look more regular than the process that produced them. Deciding which points to drop after seeing which choice gives the preferred answer is a form of p-hacking, and it invalidates the intervals and tests that follow."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a typing error among reaction times",
                "body": (
                    "Ten reaction times, in seconds, were typed in by hand: 0.42, 0.45, 0.47, 0.48, 0.50, 0.51, 0.53, 0.55, 0.58 and 5.2, where the last should have been 0.52."
                    "\n\n"
                    "Classical summaries: the mean is 0.969 and the standard deviation 1.487, both dominated by one value. The z-score of 5.2 is (5.2 − 0.969) / 1.487 = 2.845, below 3, so the classical rule passes it. It could not have done otherwise: with n = 10 the largest possible |z| is 9/√10 = 2.846."
                    "\n\n"
                    "Robust summaries: the median is (0.50 + 0.51) / 2 = 0.505. The absolute deviations from it, sorted, are 0.005, 0.005, 0.025, 0.025, 0.035, 0.045, 0.055, 0.075, 0.085 and 4.695, so the MAD is (0.035 + 0.045) / 2 = 0.040 and the robust standard deviation 1.4826 × 0.040 = 0.0593. The robust z-score of 5.2 is (5.2 − 0.505) / 0.0593 = 79.2. The 10% trimmed mean drops 0.42 and 5.2 and averages the other eight: 0.5088."
                    "\n\n"
                    "After the typo is corrected the mean becomes 0.501, within 0.004 of the original median and 0.008 of the trimmed mean. The robust summaries gave nearly the right answer before anyone found the error; the classical mean was wrong by almost a factor of two."
                ),
            },
            "code": {
                "title": "Masking: why |z| > 3 misses two gross errors",
                "source": _CODE_OUTLIERS,
                "explanation": (
                    "The bound (n − 1)/√n is 1.789, 2.846, 3.750 and 6.930 for n = 5, 10, 16 and 50. With 14 good readings and two errors, the errors inflate the standard deviation to 22.07, so their z-scores are only 2.40 and 2.62 and the rule |z| > 3 flags nothing. The robust standard deviation is 4.84, and both the robust z-score rule and Tukey's fences [87.7, 113.1] flag 160 and 165. The errors move the mean by 7.91 but the median by only 0.60 and the 20% trimmed mean by 0.83."
                ),
            },
            "practice": [
                "Compute the median, the MAD, 1.4826 × MAD and every robust z-score by hand for 12, 14, 13, 15, 14, 40, 13, then check with median and mad from Step 3 of the build notebook.",
                "In Step 3 of the build notebook, extend the contamination table with a 20% trimmed mean and with winsorized_mean from the exercises. At what share of bad values does each one break down?",
                "Show that with n = 10 no z-score can exceed 2.846 by working through the extreme case, nine equal values and one different value, and computing the z-score of the odd one out.",
                "Write the cleaning-log entry you would make for the 5.2 reaction time: what was found, the evidence, the action taken, and the effect on the reported mean.",
            ],
            "build_step": 3,
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "The normal approximation in practice",
            "definition": "The normal approximation replaces a sampling distribution with a normal curve when conditions justify it.",
            "application": "It underlies many intervals and tests, especially for means and proportions in large samples.",
            "pitfall": "Applying it to heavily skewed data or tiny samples produces intervals with the wrong coverage.",
            "objectives": [
                "State the conditions of the central limit theorem and build z and t intervals for a mean, choosing the critical value that suits the sample size.",
                "Use coverage simulations, as in Step 8 of the build, to judge whether the normal approximation is good enough for skewed data and small samples.",
                "Compare the Wald and Wilson intervals for a proportion and explain why the Wald interval fails when n·p is small.",
            ],
            "sections": [
                {
                    "title": "What the approximation claims",
                    "body": (
                        "For independent observations with mean μ and a finite standard deviation σ, the central limit theorem says that"
                        "\n\n"
                        "    (X̄ − μ) / (σ/√n)  ≈  N(0, 1)   for large n"
                        "\n\n"
                        "so that the interval X̄ ± 1.96·σ/√n covers μ in about 95% of samples. Three conditions hide in that sentence. Independence: clustered or time-ordered data need other standard errors. A finite variance: for some very heavy-tailed distributions, such as the Cauchy, the sample mean never settles down at all. And a large enough n, where large enough depends on the shape of the population rather than on a universal number."
                        "\n\n"
                        "Proportions are means of 0/1 outcomes, so the same theorem gives the familiar interval p̂ ± 1.96·√(p̂(1 − p̂)/n), called the Wald interval, and differences of means and of proportions follow in the same way. Much of introductory inference is this one approximation applied to different statistics, which is why it is worth knowing how to check it."
                    ),
                },
                {
                    "title": "z or t: paying for an estimated σ",
                    "body": (
                        "σ is almost never known. Replacing it by s adds uncertainty, because s varies from sample to sample, and for normal data the exact distribution of (X̄ − μ) / (s/√n) is Student's t with n − 1 degrees of freedom. Its critical values are larger than 1.96 in small samples: 2.776 for n = 5, 2.262 for n = 10, 2.045 for n = 30 and 1.984 for n = 100."
                        "\n\n"
                        "Using 1.96 with an estimated s therefore makes intervals too short. For normal data the exact coverage of x̄ ± 1.96·s/√n is 0.878 at n = 5, 0.918 at n = 10 and 0.940 at n = 30, and the simulation in Step 8 of the build measures 0.882 at n = 5 and 0.932 at n = 30. The t interval is exact for normal data at every n, and the same simulation measures 0.949 at n = 5."
                        "\n\n"
                        "There is no reason to use z with an estimated σ: the t interval costs nothing extra and is never worse, and for large n the two agree to the second decimal anyway. The z interval proper is for the rare cases in which σ really is known, for example from the long record of a measuring instrument."
                    ),
                },
                {
                    "title": "Skewness slows the approximation down",
                    "body": (
                        "For non-normal data the t interval is itself an approximation, and skewness is its main enemy. When the population is right-skewed, samples with a low mean also tend to have a low s, so the interval is too short exactly when it lies too far to the left, and the misses pile up on one side. In Step 8 of the build, 4000 simulated samples per setting give these coverages for the nominal 95% t interval:"
                        "\n\n"
                        "- exponential data, skewness 2: 0.906 at n = 10, 0.924 at n = 40 and 0.946 at n = 160;"
                        "\n"
                        "- lognormal data with σ = 1.5, skewness about 33: 0.810 at n = 40."
                        "\n\n"
                        "The rule of thumb that n ≥ 30 is large is therefore a statement about mildly non-normal data. For strongly skewed variables such as incomes, insurance claims or session lengths, check by simulation from a population shaped like yours, or analyse a transformed scale such as the logarithm, where the approximation works better, and translate the conclusion back with care. The percentile bootstrap does not rescue small skewed samples either: it covered 0.862 at n = 10 in the same experiment."
                    ),
                },
                {
                    "title": "Proportions: the Wald interval and a better one",
                    "body": (
                        "For a proportion the normal approximation is poor when the expected number of successes or failures is small. The Wald interval has two flaws: when p̂ is 0 or 1 its width is zero, and because both its centre and its width are estimated from p̂, its coverage swings erratically with n and p. As the binomial distribution is known, coverage can be computed exactly rather than simulated, by adding up the binomial probabilities of every count whose interval contains p; the code below does this. At p = 0.5 the Wald interval covers 0.943 to 0.959, but at p = 0.02 and n = 20, where n·p = 0.4, it covers only 0.332."
                        "\n\n"
                        "The Wilson score interval inverts the score test instead of plugging p̂ into the standard error:"
                        "\n\n"
                        "    centre = (p̂ + z²/(2n)) / (1 + z²/n),   half-width = z·√(p̂(1 − p̂)/n + z²/(4n²)) / (1 + z²/n)"
                        "\n\n"
                        "It never has zero width, always stays inside [0, 1], and covers between 0.936 and 0.959 in every setting of the code below. The usual advice to require n·p ≥ 10 and n·(1 − p) ≥ 10 is a sensible floor for the Wald interval; the Wilson interval is the better default at any n."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one sample, two intervals, and a proportion",
                "body": (
                    "Ten measurements have mean 52.3 and standard deviation 8.1, so the standard error is 8.1 / √10 = 2.561."
                    "\n\n"
                    "With z = 1.96 the 95% interval is 52.3 ± 5.02, from 47.28 to 57.32. With the t value for 9 degrees of freedom, 2.262, it is 52.3 ± 5.79, from 46.51 to 58.09, 15% wider. For normal data the first procedure covers the true mean in 91.8% of samples and the second in exactly 95%."
                    "\n\n"
                    "Now a proportion: 3 of 20 customers clicked an advert, p̂ = 0.15. The Wald standard error is √(0.15 × 0.85 / 20) = 0.0798, and the Wald interval 0.15 ± 0.156 runs from −0.006 to 0.306, which includes impossible negative click rates. Here n·p̂ = 3, far below the usual threshold of 10. The Wilson interval for the same data is [0.052, 0.360]: it stays positive, it is not symmetric about 0.15, and, as the code below shows, it keeps its coverage near 95% in settings where the Wald interval's falls far below."
                    "\n\n"
                    "In both cases the arithmetic is the easy part. The decision is which approximation the data can bear, and the evidence for that comes from the sample size, the shape of the data and, when in doubt, a coverage simulation."
                ),
            },
            "code": {
                "title": "Critical values, and the exact coverage of two intervals for a proportion",
                "source": _CODE_NORMAL_APPROXIMATION,
                "explanation": (
                    "The t critical values fall from 2.776 at n = 5 to 1.984 at n = 100, approaching 1.960. Adding up exact binomial probabilities, the Wald interval covers 0.943 to 0.959 when p = 0.5, but only 0.876 for p = 0.1 at n = 20 and 0.332 for p = 0.02 at n = 20, recovering to 0.950 only when n·p reaches 20. The Wilson interval stays between 0.936 and 0.959 in all nine settings."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, add rows for a t interval on lognormal data with σ = 1.5 at n = 400 and n = 1,600. How large must n be before the coverage reaches 0.94?",
                "Write a function wilson_interval(successes, n) and use coverage from Step 8 of the build notebook, with a sampler that returns rng.binomial(1, p, n), to confirm the exact coverages that the code above prints for p = 0.1 and n = 20.",
                "Compute 95% z and t intervals for 4, 7, 13, 16 by hand and with z_interval and t_interval from Step 6 of the build notebook. Which is appropriate here, and why?",
                "A colleague reports 0 complaints among 50 orders as a complaint rate of 0% ± 0%. Explain what is wrong with that interval and compute a better one.",
            ],
            "build_step": 8,
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "From description to inference",
            "definition": "Descriptive statistics summarise the observed sample; inference adds assumptions to generalise beyond it.",
            "application": "Stating which claims are descriptive and which are inferential prevents overreach in a report.",
            "pitfall": "A p-value computed on a non-random sample does not repair the sample's selection bias.",
            "objectives": [
                "Write a descriptive summary of a dataset with describe() from Step 9 of the build, giving n, missing values, centre, spread and units, and check it against pandas.",
                "Separate descriptive statements, which are exact for the data in hand, from inferential ones, and name the population, sampling mechanism and model each inference relies on.",
                "Interpret a confidence interval as a property of a procedure, and explain why no interval or p-value corrects a non-random sample.",
            ],
            "sections": [
                {
                    "title": "What a description promises",
                    "body": (
                        "A descriptive statistic summarises the data actually recorded. 'Of the 442 patients in this dataset, the median disease-progression score was 140.5' is exactly true, given correct records, and needs no assumption about anyone else. A good description is complete enough to be checked:"
                        "\n\n"
                        "- the unit of observation and n, how many values were missing and how they were handled;"
                        "\n"
                        "- a centre and a matching spread (the median with the IQR, the mean with the standard deviation), with units;"
                        "\n"
                        "- the shape, or at least whether the mean and the median differ, and the extremes;"
                        "\n"
                        "- how the numbers were computed wherever conventions differ: the ddof, the quantile rule, the skewness convention."
                        "\n\n"
                        "pandas' describe() covers much of this in one table, and Step 9 of the build reproduces it from your own functions, to within 2 × 10⁻¹³ on the diabetes data. The table does not list missing values separately, because count already excludes them: compare count with the number of rows to see how many were dropped."
                    ),
                },
                {
                    "title": "What an inference adds",
                    "body": (
                        "An inferential statement makes a claim beyond the recorded data: about a population, a process, or what would happen under other conditions. It always rests on three extra ingredients:"
                        "\n\n"
                        "1. a population or process that the data are supposed to represent;"
                        "\n"
                        "2. a sampling mechanism linking the data to it, ideally random, so that sampling variability can be quantified;"
                        "\n"
                        "3. a model for that variability, such as independence with the normal approximation, or the bootstrap."
                        "\n\n"
                        "'The mean score in the population of similar patients lies between 144.93 and 159.34 (95% t interval)' uses all three. If the 442 patients were simply the first to arrive at one clinic, the interval describes uncertainty about patients like them, not about everyone with the disease, and nothing in the 442 records says how different the two groups are."
                        "\n\n"
                        "A useful test: a descriptive sentence stays true when you add the words 'in these data'. An inferential sentence needs the words 'assuming the sample represents …', and a report should say so, at least in its methods section."
                    ),
                },
                {
                    "title": "What 95% confidence means",
                    "body": (
                        "A 95% confidence interval comes from a procedure that, applied to many samples from the same design, covers the true parameter in 95% of them. Any one computed interval either contains the parameter or does not. Saying that μ lies in [144.93, 159.34] with probability 95% is a Bayesian statement that needs a prior distribution; it is not a property of the confidence interval. The procedure's promise is conditional on the design and the model: in Step 8 of the build the same t interval covers 0.950 of the time under random sampling at n = 400 and 0.000 of the time under a biased mechanism."
                        "\n\n"
                        "Two practical consequences follow. First, an interval's width reflects sampling variability only; the uncertainty that comes from selection, measurement error, missing data and the choice of analysis is often larger, and it must be argued in words. Second, a p-value inherits the same conditions. Computed on a convenience sample it answers a question about a random sample that was never drawn, so it cannot repair selection bias, and a small p-value from a large biased sample is especially misleading, because the bias shows up as if it were an effect."
                    ),
                },
                {
                    "title": "Writing the report",
                    "body": (
                        "A report that keeps the two kinds of statement apart is easier to trust and to check. A structure that works:"
                        "\n\n"
                        "1. Data: the source, the unit, n, the period, how the sample was obtained, missing values and cleaning decisions."
                        "\n"
                        "2. Description: a summary table (describe() plus robust statistics where skew or outliers matter), one or two plots, and plain-language findings, all phrased about the data."
                        "\n"
                        "3. Inference: the target population, the assumptions, the estimates with intervals, and a coverage or sensitivity check if the assumptions are doubtful."
                        "\n"
                        "4. Limitations: what the design cannot rule out, such as confounding, selection or measurement problems."
                        "\n\n"
                        "Watch for decisions made after looking at the results. Choosing which groups to compare, which outliers to drop or which variables to adjust for once the answers are visible makes nominal 95% intervals and 5% tests unreliable, even with a perfect random sample. Fixing the analysis plan in advance, or reporting every analysis that was run, keeps the inferential numbers honest. The integration section of the build follows this order on the diabetes data."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: describing and inferring from the diabetes data",
                "body": (
                    "The scikit-learn diabetes dataset records 442 patients. Description, every statement true of these data: the disease-progression score ranges from 25 to 346, with median 140.5 and quartiles 87 and 211.5, so the middle half of the patients lies within a span of 124.5 points. The mean, 152.13, is above the median and the adjusted skewness is 0.441: a moderate right skew. The standard deviation is 77.09. 121 patients, 27.4%, scored above 200. No values are missing."
                    "\n\n"
                    "Inference, every statement conditional on the 442 patients behaving like a random sample from a population of similar patients: the standard error of the mean is 77.09 / √442 = 3.667, and the 95% t interval for the population mean is [144.93, 159.34]. The bootstrap percentile interval for the population median, from 5,000 resamples with the functions of Step 7, is [129.0, 150.5]."
                    "\n\n"
                    "Notice what changed between the two paragraphs. The numbers 152.13 and 77.09 appear in both, but in the first they describe the data, and in the second they are ingredients of a claim about people who are not in the data. A reader can check the first paragraph by recomputing it. The second also needs to know how the patients were recruited, which the dataset does not record, and an honest report says so."
                ),
            },
            "code": {
                "title": "describe() by hand, then an inference with its condition",
                "source": _CODE_DESCRIBE,
                "explanation": (
                    "The hand-built table matches pandas on all eight rows: 10 non-missing values out of 12, mean 182.50, standard deviation 150.48 and quartiles 128.75, 137.00 and 143.50. The description is exact: median 137.0, IQR 14.75 and one day at 610. The t interval for the mean of comparable days, [74.9, 290.1], is an inference, and it depends on the 610 day: without it the interval is [127.6, 142.4]. Whether that day belongs among comparable days is a question about where the data came from, not a statistical one."
                ),
            },
            "practice": [
                "Write describe in Step 9 of the build notebook and run it on a column with missing values. Confirm that count and std match pandas, and add a missing-value count to your output.",
                "Classify each sentence as descriptive or inferential: 'Customers in our survey spent 42 on average', 'Our customers spend between 39 and 45 on average', 'Spending rose after the redesign'. State the assumptions each inferential sentence needs.",
                "Using the build notebook's integration section, write a short report on the bmi column with the same structure as the worked example, keeping the description and the inference in separate paragraphs.",
                "Find a news article that reports a survey result with a margin of error. Identify the population, the sampling mechanism, and one source of error that the margin does not include.",
            ],
            "build_step": 9,
        },
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "NIST/SEMATECH e-Handbook of Statistical Methods", "url": "https://www.itl.nist.gov/div898/handbook/"},
        {"title": "pandas descriptive statistics", "url": "https://pandas.pydata.org/docs/user_guide/basics.html#descriptive-statistics"},
    ],
    "capstone": None,
    "notebook_title": "Describing a dataset",
    "from_scratch": {
        "title": "Build a descriptive-statistics and estimation library",
        "summary": (
            "You build a small statistics library with NumPy, one function at a time: a streaming mean and variance that survives large offsets and merges across chunks, quantiles that match NumPy's rules, a robust centre and spread with outlier fences, skewness, kurtosis and histogram bins, covariance and correlation, standard errors with z and t intervals, the bootstrap, a coverage simulation, and finally a describe() checked against pandas on a real medical dataset."
            "\n\n"
            "Writing each statistic yourself shows where the conventions hide (the ddof, the quantile rule, the skewness correction, the bin rule) and the coverage simulation shows what a confidence interval does and does not promise. You need Python with NumPy arrays and the lessons on variance, quantiles and standard errors."
        ),
        "notebook": {
            "path": "statistics-fundamentals/build_from_scratch.ipynb",
            "title": "Build it from scratch: a descriptive-statistics and estimation library",
            "description": "A guided NumPy notebook in nine steps with 25 functions to write, each checked against a hidden reference and compared with NumPy, SciPy or pandas: Welford's algorithm, quantile rules, robust statistics, shape and histogram bins, correlation, z, t and bootstrap intervals and coverage simulations, ending with a describe() and a short report on scikit-learn's diabetes data.",
        },
        "estimated_minutes": 150,
        "steps": [
            {
                "title": "Streaming mean and variance",
                "goal": "Compute a mean and variance in one pass with Welford's update, turn the running state into a result with either divisor, and merge the states of separate chunks exactly.",
                "you_write": ["welford_update(state, x)", "welford_finalize(state, ddof=1)", "merge_moments(a, b)"],
                "check": "For 10⁹ + 4, 7, 13 and 16 the textbook shortcut returns −170.6667 while Welford returns exactly 30.0, and merging four chunks of 100,000 readings reproduces NumPy's mean 19.986228 and variance 8.937795 to 2.5e-14.",
            },
            {
                "title": "Quantiles that match NumPy",
                "goal": "Implement the continuous Hyndman–Fan quantile rules through one position formula, with NumPy's default as the special case, and the interquartile range on top of it.",
                "you_write": ["quantile(values, q, method=\"linear\")", "iqr(values, method=\"linear\")"],
                "check": "For 2, 4, 4, 5, 7, 8, 9, 11, 12, 30 all five rules match np.quantile to within 1.8e-15; NumPy's default gives Q1 = 4.25, Q3 = 10.5 and an IQR of 6.25, which becomes 7.25 under the Weibull rule.",
            },
            {
                "title": "Robust centre and spread",
                "goal": "Write the median, the MAD, the trimmed mean and Tukey's fences, and see how each reacts to a typing error and to growing contamination.",
                "you_write": [
                    "median(values)",
                    "mad(values, scale=1.0)",
                    "trimmed_mean(values, proportion)",
                    "tukey_fences(values, k=1.5)",
                ],
                "check": "A 5.2 typed for 0.52 among ten reaction times moves the mean from 0.501 to 0.969 but leaves the median at 0.505; its z-score is only 2.845, just under the maximum possible 2.846, while its robust z-score is 79.2 and Tukey's fences flag it.",
            },
            {
                "title": "Shape: skewness, kurtosis and histogram bins",
                "goal": "Compute moment and bias-adjusted skewness and kurtosis, and the Sturges, Scott and Freedman–Diaconis histogram bins with NumPy's counting rule.",
                "you_write": [
                    "skewness_kurtosis(values, bias=True)",
                    "bin_edges(values, rule)",
                    "histogram_counts(values, edges)",
                ],
                "check": "For 1, 2, 3, 4, 10 the excess kurtosis is −0.2120 with SciPy's default and 3.1520 with pandas'; for 2000 exponential values the three rules give 12, 37 and 62 bins, identical to NumPy's edges and counts.",
            },
            {
                "title": "Covariance and correlation",
                "goal": "Write the covariance, Pearson's correlation and tie-aware ranks for Spearman's coefficient, and test them on Anscombe's quartet and the diabetes data.",
                "you_write": ["covariance(x, y, ddof=1)", "correlation(x, y)", "average_ranks(values)"],
                "check": "All four Anscombe datasets have r = 0.816 or 0.817 but Spearman coefficients of 0.818, 0.691, 0.991 and 0.500; body-mass index and disease progression correlate at 0.5865 (Spearman 0.5614), as in pandas.",
            },
            {
                "title": "Standard errors and z and t intervals",
                "goal": "Estimate the standard error of a mean and build normal-theory and Student t confidence intervals for it.",
                "you_write": [
                    "standard_error(values)",
                    "z_interval(values, confidence=0.95, sigma=None)",
                    "t_interval(values, confidence=0.95)",
                ],
                "check": "For 25 simulated measurements with mean 52.526 and SE 2.239 the t interval [47.906, 57.147] is identical to SciPy's and wider than both z intervals, [48.606, 56.446] with σ known and [48.139, 56.914] with s.",
            },
            {
                "title": "Bootstrap intervals",
                "goal": "Resample with replacement to approximate the sampling distribution of any statistic, and turn the replicates into a percentile interval.",
                "you_write": [
                    "bootstrap_replicates(values, statistic, n_resamples=2000, seed=0)",
                    "percentile_interval(replicates, confidence=0.95)",
                ],
                "check": "For 40 simulated incomes the median, 28.168, has a bootstrap SE of 2.914 and a 95% percentile interval of [24.390, 34.357]; for the mean the bootstrap SE of 2.328 is close to s/√n = 2.371.",
            },
            {
                "title": "Coverage, bias and precision by simulation",
                "goal": "Test whether intervals really cover the truth 95% of the time by repeated sampling from known populations, and measure bias, spread and RMSE under random and biased sampling.",
                "you_write": [
                    "coverage(sampler, interval, true_value, reps=2000, seed=0)",
                    "bias_and_rmse(estimates, true_value)",
                ],
                "check": "Over 4000 samples the t interval covers 0.949 for normal data at n = 5 but 0.906 for exponential data at n = 10 and 0.810 for lognormal data at n = 40; a convenience sample's bias of about 9.4 thousand drives coverage from 0.685 at n = 25 to 0.000 at n = 400.",
            },
            {
                "title": "describe() compared with pandas",
                "goal": "Assemble the pieces into a describe() with pandas' conventions, then use the whole library for a short statistical report on the diabetes data.",
                "you_write": ["describe(values)"],
                "check": "describe() drops NaN, uses ddof 1 and linear quartiles, and on seven diabetes columns all 56 numbers agree with DataFrame.describe() to within 2e-13; the target's mean, 152.13, has a 95% t interval of [144.93, 159.34].",
            },
        ],
        "outcome": "A statistics library written from scratch that reproduces pandas' describe() on the diabetes data to within 2 × 10⁻¹³, NumPy's quantiles to rounding error and its histogram bins exactly; its coverage simulations measured the nominal 95% t interval at 0.810 to 0.950 depending on the population and n, and at 0.000 under a biased sampling mechanism with n = 400.",
    },
}
