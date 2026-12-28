"""Course 2: Mathematics for Data Science.

See ``datascience.academy.ml_courses`` for the detailed lesson format and the
``from_scratch`` build. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_FUNCTIONS = '''import numpy as np

def to_fahrenheit(c):                  # f(c) = 1.8c + 32
    return 1.8 * c + 32

def to_celsius(f):                     # the inverse function, f^(-1)
    return (f - 32) / 1.8

print("f(20) =", to_fahrenheit(20), "| f^(-1)(68) =", to_celsius(68))
print("f: +1 degree C adds", round(to_fahrenheit(21) - to_fahrenheit(20), 4), "degrees F")
print("f^(-1): +1 degree F adds", round(to_celsius(69) - to_celsius(68), 4), "degrees C")

def square(x):
    return x ** 2

print("square(f(3)) =", round(square(to_fahrenheit(3)), 2), "| f(square(3)) =", round(to_fahrenheit(square(3)), 2))

# The sum over i = 1..n of (x_i - x_bar)^2, three ways
x = np.array([4.0, 7.0, 1.0, 8.0, 5.0])
x_bar = x.sum() / len(x)
total = 0.0
for i in range(len(x)):                # Python counts i = 0..n-1 for i = 1..n on paper
    total += (x[i] - x_bar) ** 2
print("loop:", total, "| generator:", sum((xi - x_bar) ** 2 for xi in x), "| NumPy:", np.sum((x - x_bar) ** 2))
print("divided by n:", total / len(x), "| divided by n - 1:", total / (len(x) - 1))
'''

_CODE_LINES = '''import numpy as np

def fit(x, y):
    slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    intercept = y.mean() - slope * x.mean()
    r2 = 1 - np.sum((y - intercept - slope * x) ** 2) / np.sum((y - y.mean()) ** 2)
    return slope, intercept, r2

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 200)
for name, noise in (("tight", 1.0), ("loose", 25.0)):
    y = 2.0 * x + rng.normal(0, noise, 200)        # the same true slope, 2
    s, b, r2 = fit(x, y)
    print(f"{name}: slope {s:.3f}, intercept {b:.3f}, R^2 {r2:.3f}")

# A 0/1 indicator: the slope is the difference in group means
group = (rng.random(200) < 0.4).astype(float)
outcome = 50 + 6 * group + rng.normal(0, 10, 200)
s, b, _ = fit(group, outcome)
gap = outcome[group == 1].mean() - outcome[group == 0].mean()
print(f"slope on the indicator {s:.3f}; difference in group means {gap:.3f}")
print(f"intercept {b:.3f}; mean of group 0 {outcome[group == 0].mean():.3f}")

# Units: x in metres, then the same x in centimetres
y = 2.0 * x + rng.normal(0, 1.0, 200)
print(f"slope per metre {fit(x, y)[0]:.3f}; per centimetre {fit(100 * x, y)[0]:.5f}")
'''

_CODE_LOGS = '''import numpy as np

rate = 0.05                                          # 5% growth per year
print(f"doubling time at 5%: {np.log(2) / np.log(1 + rate):.2f} years (rule of 70: {70 / 5:.0f})")
print(f"growth factor after 10 years: {1.05 ** 10:.4f}; its log, 10 x log(1.05) = {10 * np.log(1.05):.4f}")

for new in (101, 110, 150, 200):                     # log differences against percentage changes
    print(f"100 -> {new}: change {new / 100 - 1:6.1%}, log difference {np.log(new / 100):.4f}")

def skewness(v):
    z = (v - v.mean()) / v.std()
    return np.mean(z ** 3)

rng = np.random.default_rng(1)
income = np.exp(rng.normal(10.5, 0.8, 5000))         # log-normal incomes
print(f"skewness of income {skewness(income):.2f}; of log(income) {skewness(np.log(income)):.2f}")
print(f"mean {income.mean():,.0f}; median {np.median(income):,.0f}; "
      f"exp(mean of logs) {np.exp(np.log(income).mean()):,.0f}")

counts = np.array([0, 0, 1, 3, 10, 50])              # log(0) is undefined: a constant must be added
for c in (1.0, 0.1):
    print(f"mean of log(count + {c}): {np.mean(np.log(counts + c)):.3f}")
'''

_CODE_DISTANCES = '''import numpy as np

# Five customers: age (years), income (thousands of euros), visits per month
customers = np.array([[23, 31.0, 12], [58, 33.0, 11], [25, 72.0, 2], [44, 55.0, 6], [61, 90.0, 1]])
query = np.array([24, 35.0, 3])

def euclidean(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def manhattan(a, b):
    return np.sum(np.abs(a - b))

def cosine_distance(a, b):
    return 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

for name, metric in (("Euclidean", euclidean), ("Manhattan", manhattan), ("cosine", cosine_distance)):
    d = np.array([metric(row, query) for row in customers])
    print(f"{name:9s} raw distances {np.round(d, 3)} -> nearest customer {int(np.argmin(d))}")

mean, sd = customers.mean(axis=0), customers.std(axis=0)
z, z_query = (customers - mean) / sd, (query - mean) / sd
d = np.array([euclidean(row, z_query) for row in z])
print(f"Euclidean on standardised columns {np.round(d, 3)} -> nearest customer {int(np.argmin(d))}")
print("standard deviations of the columns:", np.round(sd, 2))
'''

_CODE_TRANSFORMS = '''import numpy as np

R = np.array([[0.0, -1.0], [1.0, 0.0]])        # rotate 90 degrees anticlockwise
S = np.array([[3.0, 0.0], [0.0, 0.5]])         # stretch x by 3, squash y by half
H = np.array([[1.0, 1.0], [0.0, 1.0]])         # shear: x moves by y
p = np.array([1.0, 2.0])
print("rotate, then stretch: S @ R @ p =", S @ R @ p)
print("stretch, then rotate: R @ S @ p =", R @ S @ p)
for name, M in (("R", R), ("S", S), ("H", H), ("S @ R", S @ R), ("R @ S", R @ S)):
    print(f"det({name}) = {np.linalg.det(M):.3f}")

# Shapes: (n x d) data times (d x k) weights gives (n x k)
X = np.arange(12.0).reshape(4, 3)
W = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
print("X is", X.shape, "and W is", W.shape, "so X @ W is", (X @ W).shape)
print("W @ X needs", W.shape[1], "=", X.shape[0], "?", W.shape[1] == X.shape[0])
print("the inverse undoes S: inv(S) @ S @ p =", np.linalg.inv(S) @ S @ p)
'''

_CODE_WEIGHTS = '''import numpy as np

# Mean satisfaction (0-10) by age group, in a survey that over-sampled young people
sample_n = np.array([600, 250, 150])               # age groups 18-34, 35-54, 55 and over
sample_mean = np.array([6.1, 7.0, 7.8])
population_share = np.array([0.28, 0.34, 0.38])     # from a census

unweighted = sample_n @ sample_mean / sample_n.sum()
weighted = population_share @ sample_mean / population_share.sum()
print(f"average over respondents {unweighted:.3f}; population-weighted {weighted:.3f}")

w = population_share / (sample_n / sample_n.sum())   # weight of one respondent in each group
print("weight per respondent:", np.round(w, 4))
sum_w, sum_w2 = sample_n @ w, sample_n @ w ** 2
print(f"Kish effective sample size (sum w)^2 / sum w^2 = {sum_w ** 2 / sum_w2:.1f} of {sample_n.sum()}")

values, raw_w = np.array([10.0, 20.0, 30.0]), np.array([2.0, 3.0, 5.0])
print(f"normalised: {raw_w @ values / raw_w.sum():.2f}; divided by n instead: {raw_w @ values / len(values):.2f}")
'''

_CODE_DERIVATIVES = '''import numpy as np

def f(x):
    return x ** 3 - 3 * x

def df(x):
    return 3 * x ** 2 - 3          # zero at x = -1 and x = +1

def d2f(x):
    return 6 * x

for x0 in (-1.0, 1.0):
    kind = "minimum" if d2f(x0) > 0 else "maximum"
    print(f"x = {x0:+.0f}: f'(x) = {df(x0):.0f}, f''(x) = {d2f(x0):+.0f} -> local {kind}, f(x) = {f(x0):+.0f}")
print(f"but f(-3) = {f(-3.0):.0f}: the local minimum is not the lowest point")

# Gradient descent on g(x) = (x - 3)^2 + 1, with g'(x) = 2(x - 3), from x = 0
for lr in (0.1, 0.5, 0.9, 1.1):
    x = 0.0
    for _ in range(20):
        x = x - lr * 2 * (x - 3)
    print(f"learning rate {lr}: x after 20 steps = {x:.4f}")

# h(x, y) = x^2 - y^2 has zero gradient at (0, 0); its second derivatives decide
hessian = np.array([[2.0, 0.0], [0.0, -2.0]])
print("eigenvalues of the Hessian at (0, 0):", np.linalg.eigvalsh(hessian), "-> a saddle point")
'''

_CODE_CONDITIONAL = '''import numpy as np

rng = np.random.default_rng(2)
n = 1_000_000
disease = rng.random(n) < 0.01                       # P(disease) = 0.01
positive = np.where(disease,
                    rng.random(n) < 0.95,            # P(positive | disease) = 0.95
                    rng.random(n) < 0.05)            # P(positive | no disease) = 0.05

print(f"P(positive | disease) = {positive[disease].mean():.4f}")
print(f"P(disease | positive) = {disease[positive].mean():.4f}")
exact = 0.95 * 0.01 / (0.95 * 0.01 + 0.05 * 0.99)
print(f"Bayes' rule: 0.95 x 0.01 / (0.95 x 0.01 + 0.05 x 0.99) = {exact:.4f}")
print(f"P(positive) = {positive.mean():.4f}; P(disease and positive) = {(disease & positive).mean():.4f}")
print(f"people: {disease.sum()} with the disease, {positive.sum()} positive, {(disease & positive).sum()} both")
'''

_CODE_VARIANCE = '''import numpy as np

rng = np.random.default_rng(3)
cov = np.array([[1.0, 0.6], [0.6, 1.0]])            # Var X = Var Y = 1, Cov(X, Y) = 0.6
xy = rng.multivariate_normal([2.0, 5.0], cov, size=200_000)
x, y = xy[:, 0], xy[:, 1]
print(f"E[X + Y] = {np.mean(x + y):.3f}  (E[X] + E[Y] = 7)")
print(f"Var(X + Y) = {np.var(x + y):.3f}  (1 + 1 + 2 x 0.6 = 3.2; assuming independence gives 2)")
print(f"Var(X - Y) = {np.var(x - y):.3f}  (1 + 1 - 2 x 0.6 = 0.8)")
print(f"Var(3X + 4) = {np.var(3 * x + 4):.3f}  (9 Var X = 9)")
w = np.array([0.5, 0.5])
print(f"Var((X + Y) / 2): w^T Sigma w = {w @ cov @ w:.2f}; simulated {np.var(xy @ w):.3f}")

for rho in (0.0, 0.3):                              # the mean of 10 unit-variance estimates
    n = 10
    print(f"correlation {rho}: Var(mean of {n}) = 1/n + (n - 1) rho / n = {1 / n + (n - 1) * rho / n:.2f}")
'''

_CODE_RESIDUALS = '''import numpy as np

def ols(x, y):
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.solve(X.T @ X, X.T @ y)        # the normal equations
    return beta, y - X @ beta

rng = np.random.default_rng(4)
x = np.arange(1.0, 21.0)
y = 1.0 + 2.0 * x + rng.normal(0, 2, 20)
beta, r = ols(x, y)
print(f"intercept {beta[0]:.3f}, slope {beta[1]:.3f}; sum of residuals {r.sum():.1e}; sum of x * residual {x @ r:.1e}")

y_bad = y.copy()
y_bad[-1] = 0.0                                      # one bad record at x = 20
beta_bad, _ = ols(x, y_bad)
slopes = [(y_bad[j] - y_bad[i]) / (x[j] - x[i]) for i in range(20) for j in range(i + 1, 20)]
print(f"with one outlier: least-squares slope {beta_bad[1]:.3f}; median of pairwise slopes {np.median(slopes):.3f}")

y_curve = 0.1 * x ** 2 + rng.normal(0, 1, 20)        # a curve, fitted with a straight line
_, r_curve = ols(x, y_curve)
thirds = [r_curve[:7].mean(), r_curve[7:14].mean(), r_curve[14:].mean()]
print("mean residual in the low, middle and high third of x:", np.round(thirds, 2))
'''

_CODE_CORRELATION = '''import numpy as np

def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()                  # centre both vectors
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))   # the cosine of their angle

rng = np.random.default_rng(5)
height_m = rng.normal(1.70, 0.08, 100)
weight_kg = 20 * height_m ** 2 + rng.normal(0, 6, 100)
r = correlation(height_m, weight_kg)
print(f"cosine of the centred vectors {r:.4f}; np.corrcoef {np.corrcoef(height_m, weight_kg)[0, 1]:.4f}")
print(f"angle between the centred vectors: {np.degrees(np.arccos(r)):.1f} degrees")
print(f"in centimetres and pounds: {correlation(100 * height_m, 2.20462 * weight_kg):.4f}")

x = np.linspace(-3, 3, 61)
print(f"y = x^2 on symmetric x: r = {abs(correlation(x, x ** 2)):.4f}, though y is a function of x")
print(f"y = exp(x): r = {correlation(x, np.exp(x)):.4f}, though y always rises with x")
'''

_CODE_FORMULA = '''import numpy as np
import pandas as pd

# beta_hat = (X^T X)^(-1) X^T y, with X of shape n x p and y of length n
rng = np.random.default_rng(6)
n, p = 50, 3
X = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
y = X @ np.array([1.0, 2.0, -0.5]) + rng.normal(0, 0.3, n)
print("shapes: X", X.shape, "| X^T X", (X.T @ X).shape, "| X^T y", (X.T @ y).shape)
as_written = np.linalg.inv(X.T @ X) @ X.T @ y
as_computed = np.linalg.solve(X.T @ X, X.T @ y)
library = np.linalg.lstsq(X, y, rcond=None)[0]
print("inverse:", np.round(as_written, 4), "| solve:", np.round(as_computed, 4), "| lstsq:", np.round(library, 4))

residuals = y - X @ library                          # sigma-hat^2: two common conventions
print(f"RSS / n = {residuals @ residuals / n:.4f}; RSS / (n - p) = {residuals @ residuals / (n - p):.4f}")
v = np.array([2.0, 4.0, 4.0, 5.0])
print(f"variance of {v.tolist()}: np.var {np.var(v):.4f}; pandas .var() {pd.Series(v).var():.4f}")
print(f"log(100): np.log {np.log(100):.4f}; np.log10 {np.log10(100):.1f}")
'''

SPEC = {
    "number": 2,
    "id": "mathematics-for-data-science",
    "title": "Mathematics for Data Science",
    "level": "Fundamental",
    "track": "Foundations",
    "description": (
        "The mathematics that makes statistical methods legible: functions, logarithms, vectors, matrices, "
        "summation notation and the geometry of least squares. The course emphasises interpreting formulas "
        "rather than memorising derivations."
    ),
    "prerequisites": ["High-school algebra.", "Comfort with fractions and basic graph reading."],
    "prerequisite_courses": ["introduction-to-data-science"],
    "outcomes": [
        "Read and manipulate summation and function notation",
        "Explain why logarithms turn multiplicative change into additive change",
        "Perform basic vector and matrix operations and interpret their geometry",
        "Recognise least squares as a projection and connect it to residuals",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Functions and notation",
            "definition": "A function maps each input to exactly one output, and statistics uses functions to describe how quantities depend on one another.",
            "application": "Reading f(x) and summation notation lets you follow a formula in a paper without guessing what each symbol means.",
            "pitfall": "Confusing the function's output with its input leads to reversed interpretations of slopes and rates.",
            "objectives": [
                "Evaluate a function, its inverse and a composition, and state the units of the input, the output and the slope of each.",
                "Translate a formula written with Σ, an index and bounds into a loop, and check the loop against NumPy.",
                "Pass a function as the input of another function, as derivative(f, x) does in Step 6 of the build, and use it to confirm that the slope of an inverse is the reciprocal of the original slope.",
            ],
            "sections": [
                {
                    "title": "Inputs, outputs and units",
                    "body": (
                        "Writing y = f(x) names three things: the input x, the output y and the rule f that turns one into the other. The set of inputs the rule accepts is its domain: the logarithm accepts only positive numbers, and a model fitted to adults says nothing about children. Exactly one output per input is the defining property. A dataset in which the same input appears with several different outputs does not describe a function of that input alone: something else, measured or not, is also at work."
                        "\n\n"
                        "Units travel with the symbols. The conversion f(c) = 1.8c + 32 takes degrees Celsius and returns degrees Fahrenheit, so its slope, 1.8, is measured in degrees Fahrenheit per degree Celsius. The inverse function f⁻¹(F) = (F − 32)/1.8 runs the other way, and its slope is the reciprocal, 1/1.8 ≈ 0.5556 degrees Celsius per degree Fahrenheit. A slope always reads 'output units per input unit', so naming the input and the output before reading a rate is what prevents the reversed interpretation in the common mistake below."
                        "\n\n"
                        "A function can take several inputs, written f(x₁, x₂) or f(x) with x a vector, and the same rules apply: one output for each combination of inputs. A loss function in machine learning is of this kind: its inputs are the model's coefficients, and the data are held fixed inside it."
                    ),
                },
                {
                    "title": "Composition, inverses and functions as values",
                    "body": (
                        "Composition chains functions: (g ∘ f)(x) = g(f(x)) applies f first and then g. The order matters. In the code below, squaring the Fahrenheit value of 3 °C gives 37.4² = 1398.76, while converting 3² = 9 °C gives 48.2 °F. A data pipeline is a composition too: standardising and then squaring a column is not the same as squaring and then standardising it."
                        "\n\n"
                        "An inverse function undoes another: f⁻¹(f(x)) = x for every x in the domain. Only a function that never gives the same output for two different inputs has one. The logarithm is the inverse of the exponential (lesson 3); squaring has no inverse on all numbers, because 3 and −3 both give 9. Three questions are worth asking of any transformation of your data: does it lose information (squaring loses the sign), does it keep the order of the values (the logarithm does), and can it fail on some inputs (the logarithm fails at zero)?"
                        "\n\n"
                        "In Python a function is a value like any other, so it can be the input of another function. Step 6 of the build writes derivative(f, x), which receives a function f and evaluates it at x + h and x − h; Step 7 writes gradient_descent(grad, x0, …), which receives the gradient as a function. Passing functions around is how numerical code separates the method from the problem it is applied to."
                    ),
                },
                {
                    "title": "Summation notation, symbol by symbol",
                    "body": (
                        "Most formulas in statistics are sums. The expression"
                        "\n\n"
                        "    Σ_(i=1..n) (x_i − x̄)²"
                        "\n\n"
                        "has four parts. Σ says 'add up'. The index i is a counter: renaming it j changes nothing. The bounds say that i runs from 1 to n, the number of observations. The summand (x_i − x̄)² is what is added for each value of the index; x_i is the i-th observation and x̄ = (1/n)·Σ x_i is their mean, which does not depend on i."
                        "\n\n"
                        "Read as code, a sum is a loop with a running total. The code below computes this one three ways for the data (4, 7, 1, 8, 5), and all three give 30.0. Python counts from 0, so the paper's i = 1, …, n becomes range(n). Three rules cover most manipulations:"
                        "\n\n"
                        "- constants come out: Σ c·x_i = c·Σ x_i;"
                        "\n"
                        "- sums split: Σ (x_i + y_i) = Σ x_i + Σ y_i;"
                        "\n"
                        "- a term without the index is added n times: Σ c = n·c."
                        "\n\n"
                        "Products do not split: Σ x_i·y_i is not (Σ x_i)·(Σ y_i). The dot product of Step 1, u · v = Σ u_i·v_i, is the first sum you turn into code in the build."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a cost function, its inverse and its sum",
                "body": (
                    "A print shop charges a set-up fee of 200 plus 15 per poster, so an order of q posters costs C(q) = 200 + 15q. The input is a number of posters, the output an amount of money, and the slope, 15, is money per poster."
                    "\n\n"
                    "- An order of 10 posters costs C(10) = 200 + 150 = 350."
                    "\n"
                    "- The inverse answers the reverse question, how many posters a budget m buys: q = C⁻¹(m) = (m − 200)/15. A budget of 500 buys (500 − 200)/15 = 20 posters. Its slope is 1/15 ≈ 0.0667 posters per unit of money: the same relationship read in the other direction has the reciprocal rate."
                    "\n\n"
                    "Now three customers order q = (3, 5, 12) posters. The shop's revenue is"
                    "\n\n"
                    "    Σ_(i=1..3) C(q_i) = 245 + 275 + 380 = 900."
                    "\n\n"
                    "Had the three orders been combined into one, the cost would have been C(Σ q_i) = C(20) = 500. The two differ by 400, two extra set-up fees, because Σ C(q_i) = 3·200 + 15·Σ q_i: the constant 200 is added once for every term of the sum. A sum of function values equals the function of the sum only when the function is linear with no constant term."
                ),
            },
            "code": {
                "title": "Functions, inverses, composition and a sum, in code",
                "source": _CODE_FUNCTIONS,
                "explanation": "Converting 20 °C gives 68.0 °F and the inverse takes 68 back to 20.0. One extra degree Celsius adds 1.8 degrees Fahrenheit, while one extra degree Fahrenheit adds only 0.5556 degrees Celsius: the slope of the inverse is the reciprocal. Composition depends on the order, 1398.76 against 48.2. The sum of squared deviations of (4, 7, 1, 8, 5) is 30.0 by a loop, a generator expression and NumPy alike; divided by n it is 6.0 and by n − 1 it is 7.5, two conventions that lesson 12 returns to.",
            },
            "practice": [
                "In Step 6 of the build notebook, pass to_fahrenheit and to_celsius from the code above to derivative and check that the slopes are 1.8 and 0.5556 at any input you choose.",
                "Write the function that converts a price in euros to dollars at 1.08 dollars per euro, and its inverse. State the units of both slopes and check that composing the two returns the input.",
                "Rewrite Σ_(i=1..n) (a + b·x_i) in terms of n, Σ x_i, a and b, then check your answer numerically for a = 2, b = 3 and x = (1, 4, 6), using dot from Step 1 of the build for the sum.",
                "Find a sentence in a report that states a rate, such as 'cost per patient', and rewrite it as a function with the input and the output named. Say in which direction the slope reads.",
            ],
            "build_step": 6,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "Linear functions and rates",
            "definition": "A linear function changes by a constant amount per unit change in its input, and its slope is that rate.",
            "application": "Comparing a regression slope with a difference in group means requires checking that both describe the same units and population.",
            "pitfall": "A large slope does not imply a strong relationship; the scatter around the line matters.",
            "objectives": [
                "Find the slope and intercept of the line through two points, both from the rate formula and by solving a 2 × 2 linear system as in Step 3 of the build.",
                "Show that the least-squares slope on a 0/1 indicator equals the difference in group means, and convert a slope from one unit to another.",
                "Distinguish the size of a slope from the strength of a relationship, using R² or the spread of the residuals.",
            ],
            "sections": [
                {
                    "title": "Slope, intercept and units",
                    "body": (
                        "A linear function has the form y = a + b·x. The slope b is the change in y for a change of one unit in x, and because the rate is constant, a change of Δx in the input always changes the output by b·Δx, wherever you start. The intercept a is the value of y at x = 0. It may be meaningless or far outside the data: a line relating adult height to weight predicts a weight for height zero, which nobody measured."
                        "\n\n"
                        "The slope carries units: units of y per unit of x. Measure x in centimetres instead of metres and every x-value is multiplied by 100, so the slope is divided by 100; in the code below a slope of 1.999 per metre becomes 0.01999 per centimetre, and the fitted line is the same line. Before comparing two slopes, check that they share both units."
                        "\n\n"
                        "Linearity is what makes the slope a single number. For y = x² the change produced by one more unit of x depends on where you are: from 1 to 2 it is 3, from 10 to 11 it is 21. Lesson 7 handles such curves with the derivative, a slope that is allowed to change from point to point."
                    ),
                },
                {
                    "title": "Two points fix a line, and a linear system finds it",
                    "body": (
                        "Through two points (x₁, y₁) and (x₂, y₂) with x₁ ≠ x₂ there is exactly one line. Its slope is the rise over the run, b = (y₂ − y₁)/(x₂ − x₁), and then a = y₁ − b·x₁. The same answer comes from writing both conditions as equations in the unknowns a and b:"
                        "\n\n"
                        "    a + b·x₁ = y₁"
                        "\n"
                        "    a + b·x₂ = y₂"
                        "\n\n"
                        "In matrix form this is M·(a, b) = (y₁, y₂) with M = [[1, x₁], [1, x₂]], a 2 × 2 linear system. Step 3 of the build solves such systems by Gaussian elimination, and its first test asks where the lines y = 2x + 1 and y = −x + 7 cross: setting the two equal gives −2x + y = 1 and x + y = 7, whose solution is (2, 5)."
                        "\n\n"
                        "With three or more points the conditions usually contradict each other, because no single line passes through all of them. Elimination then reports no exact solution, and least squares (lesson 10) chooses the line that misses the points by the least in total. The 2 × 2 case is worth doing by hand once: it is the smallest example of every method in the build."
                    ),
                },
                {
                    "title": "Slopes, group differences and strength",
                    "body": (
                        "A binary variable fits the same algebra. Code membership of a group as g = 1 and non-membership as g = 0, and fit y = a + b·g. At g = 0 the best prediction is the mean of group 0, and at g = 1 it is the mean of group 1, so a is the mean of group 0 and b is the difference between the two means; in the code below both are 5.326. A regression slope on an indicator and a difference in means are therefore the same number, but only when the indicator and the population are the same. A slope per year of experience and a difference between 'junior' and 'senior' groups are not comparable until you know how many years apart the groups are on average."
                        "\n\n"
                        "The size of a slope says how much y changes per unit of x on average. It says nothing about how closely the points follow the line. That is measured by the scatter of the residuals, or by"
                        "\n\n"
                        "    R² = 1 − Σ (y_i − ŷ_i)² / Σ (y_i − ȳ)²,"
                        "\n\n"
                        "the share of the variation in y that the line accounts for, where ŷ_i is the prediction for point i and ȳ the mean of y. In the code two datasets share the true slope 2, but their R² values are 0.971 and 0.056: the same rate, very different predictive strength."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a salary line from two points",
                "body": (
                    "A company's pay scale gives 31,000 at 2 years of experience and 41,500 at 7 years, and grows linearly in between. The slope is"
                    "\n\n"
                    "    b = (41,500 − 31,000) / (7 − 2) = 10,500 / 5 = 2,100 per year,"
                    "\n\n"
                    "and the intercept is a = 31,000 − 2 × 2,100 = 26,800, the starting salary at 0 years. Solving the system [[1, 2], [1, 7]]·(a, b) = (31,000, 41,500) gives the same pair, (26,800, 2,100). The line predicts 26,800 + 10 × 2,100 = 47,800 at 10 years, an extrapolation beyond the two points that holds only if the scale really stays linear."
                    "\n\n"
                    "Units change the number but not the line: measured in months, the slope is 2,100/12 = 175 per month. Now suppose a survey reports that 'senior' staff earn 10,500 more than 'junior' staff. That figure is a difference between groups, not a rate. It matches the pay scale only if the two groups differ by exactly 5 years of experience on average; if they differ by 8 years, the scale predicts a gap of 16,800, and the survey's smaller gap would be a finding in its own right."
                ),
            },
            "code": {
                "title": "Same slope, different strength, and slopes as group differences",
                "source": _CODE_LINES,
                "explanation": "Both simulated datasets have the true slope 2, and the fits recover 1.975 and 2.006, but R² is 0.971 for the tight data and only 0.056 for the loose data: equal rates, very different strength. On a 0/1 indicator the slope, 5.326, equals the difference in group means exactly, and the intercept, 48.778, is the mean of group 0. Measuring x in centimetres instead of metres divides the slope by 100, from 1.999 to 0.01999, without changing the fit.",
            },
            "practice": [
                "Use solve from Step 3 of the build notebook to find the line through (1, 3) and (4, 12), then find where that line crosses y = 10 − x.",
                "In the code above, multiply the outcome by 1,000 and recode the indicator as 1 − group. Predict the new slope and intercept before you run it.",
                "Simulate two datasets with slopes 0.5 and 5 in which the smaller slope has the larger R², and explain the result to someone who equates 'steep' with 'strong'.",
            ],
            "build_step": 3,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Exponential growth and logarithms",
            "definition": "A logarithm is the inverse of exponentiation and converts multiplicative ratios into additive differences.",
            "application": "Log-transforming a skewed positive variable often makes its distribution easier to describe and its coefficients interpretable as proportional changes.",
            "pitfall": "Taking logs of zero or negative values is undefined; adding a constant changes the model and must be reported.",
            "objectives": [
                "Compute growth factors, average growth rates and doubling times with exponentials and logarithms.",
                "Interpret a log difference as an approximate proportional change, and say when the approximation breaks down.",
                "Recognise convergence by a constant factor as a straight line on a log scale, and predict iteration counts from the factor, as Step 8 of the build does for power iteration.",
            ],
            "sections": [
                {
                    "title": "Growth by a constant factor",
                    "body": (
                        "Growth by a constant percentage multiplies. A quantity x₀ that grows at rate g per period is worth"
                        "\n\n"
                        "    x_t = x₀·(1 + g)^t"
                        "\n\n"
                        "after t periods. Each period adds the same proportion, not the same amount, which is the difference from the linear growth of lesson 2. At 5% a year the growth factor after 10 years is 1.05^10 = 1.6289, not the 1.5 that ten additions of 5% would give: each year's 5% is taken of a larger amount."
                        "\n\n"
                        "The time to double solves (1 + g)^t = 2, which needs a logarithm: t = log 2 / log(1 + g). At 5% this is 14.21 years; the 'rule of 70', 70 divided by the percentage rate, gives 14, because log 2 ≈ 0.693 and log(1 + g) ≈ g for small g. Growth can also be continuous, x_t = x₀·e^(rt) with e ≈ 2.71828, and a factor below 1 describes decay: the error of an iterative algorithm that shrinks by a factor 0.9 per step behaves like 0.9^k after k steps."
                    ),
                },
                {
                    "title": "Logarithms turn products into sums",
                    "body": (
                        "The logarithm to base b answers 'which power of b gives y?': log_b(y) = x exactly when b^x = y. NumPy's np.log is the natural logarithm, base e, which is also the default in most statistics. Three rules follow from the rules for powers:"
                        "\n\n"
                        "    log(a·c) = log a + log c,   log(a / c) = log a − log c,   log(a^k) = k·log a"
                        "\n\n"
                        "Applied to growth, log x_t = log x₀ + t·log(1 + g): a straight line in t with slope log(1 + g). That is why constant-rate growth looks straight on a logarithmic axis, and why a log scale makes changes in the growth rate visible as bends."
                        "\n\n"
                        "For small changes a log difference is close to the proportional change, because log(1 + g) ≈ g: going from 100 to 101 gives a log difference of 0.0100 and from 100 to 110 gives 0.0953. For large changes the two part company: doubling gives 0.6931, not 1. Log differences are symmetric where percentages are not. Up from 100 to 200 is +0.6931 and back down is −0.6931, whereas the percentages are +100% and −50%."
                    ),
                },
                {
                    "title": "Log scales for skewed data and for convergence",
                    "body": (
                        "Positive quantities that grow by multiplication, such as incomes, prices and city sizes, are typically right-skewed: a long tail of large values pulls the mean above the median. On the log scale they are often close to symmetric. In the code below logs reduce the skewness of simulated incomes from 4.43 to 0.06, and the exponential of the mean log, the geometric mean, lands near the median. In a regression with log y as the outcome, a coefficient b means that one more unit of x multiplies y by e^b, roughly 1 + b when b is small: an effect read as a percentage."
                        "\n\n"
                        "The same picture describes iterative algorithms. If an error shrinks by a constant factor r per step, error_k ≈ C·r^k, then"
                        "\n\n"
                        "    log error_k ≈ log C + k·log r,"
                        "\n\n"
                        "a straight line in k with slope log r. Reaching a tolerance ε therefore takes about log(ε/C)/log r steps. In Step 8 of the build, power iteration's error shrinks by the ratio of the two largest eigenvalues, and for a ratio of 0.9 the prediction log(10⁻⁸)/log(0.9) ≈ 175 steps is close to the measured 176. A ratio of 0.99 needs about ten times as many steps per digit of accuracy as a ratio of 0.9, which is why some problems converge slowly."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the average growth of a user base",
                "body": (
                    "A service grew from 12,000 to 30,000 users in 4 years, a factor of 30,000/12,000 = 2.5. Spreading the 150% increase evenly gives 37.5% a year, but that ignores compounding: 1.375^4 = 3.57, far more than 2.5. The rate g that compounds to 2.5 solves (1 + g)^4 = 2.5:"
                    "\n\n"
                    "    1 + g = 2.5^(1/4) = 1.2574,   so g = 25.74% a year."
                    "\n\n"
                    "Logarithms reach the same answer by turning the product into a sum. The total log growth is ln 2.5 = 0.9163; divided evenly over 4 years it is 0.2291 a year, and e^0.2291 = 1.2574. The log scale is where averaging growth rates is legitimate: average the logs, then convert back."
                    "\n\n"
                    "At 25.74% a year the user base doubles every ln 2 / 0.2291 = 3.03 years. A check by multiplication: 1.2574^4 = 2.4997, which is 2.5 up to the rounding of 1.2574 to four decimals. The same reasoning predicts how many steps an algorithm needs. An error that shrinks by a factor 0.9 per step falls below 10⁻⁸ after about ln(10⁻⁸)/ln(0.9) = 174.8 steps, so 175."
                ),
            },
            "code": {
                "title": "Doubling times, log differences, skewness and the constant added to zeros",
                "source": _CODE_LOGS,
                "explanation": "At 5% a year a quantity doubles in 14.21 years, close to the rule of 70's 14, and grows by a factor of 1.6289 in ten years, whose log is 10 × log(1.05) = 0.4879. Log differences match percentage changes for small changes (0.0100 for 1%) but not for large ones (0.6931 for 100%). Logs cut the skewness of the simulated incomes from 4.43 to 0.06, and the geometric mean, 35,898, sits near the median, 35,547, well below the mean, 49,785. Adding 1 or 0.1 to counts with zeros gives mean logs of 1.402 and 0.475: the constant changes the answer.",
            },
            "practice": [
                "In Step 8 of the build notebook, add a ratio of 0.8 to the convergence experiment and predict the number of steps to reach 1e-8 from log(1e-8)/log(0.8) before you run it.",
                "A price index rises 3% a year. Compute its doubling time exactly and with the rule of 70, then check it by multiplying 1.03 by itself in a loop until the product passes 2.",
                "In the code above, append 50 zeros to the incomes. Compare the mean of log(income + 1) with the mean log after dropping the zeros, and write the sentence you would put in a report about the choice.",
            ],
            "build_step": 8,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Vectors and distance",
            "definition": "A vector is an ordered list of numbers, and distance measures how far apart two vectors are.",
            "application": "Feature vectors let a model compare observations, and the choice of distance changes which observations count as similar.",
            "pitfall": "Using Euclidean distance on unscaled variables lets the largest-unit column dominate.",
            "objectives": [
                "Compute the Euclidean, Manhattan and maximum distances and the cosine similarity between two observations, by hand and with the functions of Step 1 of the build.",
                "Explain what each distance measures geometrically, and when cosine similarity is preferable to a distance.",
                "Standardise columns before computing distances, and show how the nearest neighbour can change as a result.",
            ],
            "sections": [
                {
                    "title": "Vectors as points and as arrows",
                    "body": (
                        "A vector x = (x₁, x₂, …, x_n) is n numbers in a fixed order, an element of ℝⁿ. The order carries meaning: (age, income) is a different vector from (income, age). Two pictures help. A vector is a point in n-dimensional space, the way one observation with n features is a point in a scatter plot; or it is an arrow from the origin to that point."
                        "\n\n"
                        "Vectors add entry by entry, and multiplying by a number c stretches the arrow by c. The difference u − v is the arrow that leads from v to u, so how far apart two observations are is the length of their difference. Length comes from Pythagoras: in two dimensions the vector (3, 4) has length √(3² + 4²) = 5, and in n dimensions"
                        "\n\n"
                        "    ‖v‖ = √(v₁² + v₂² + … + v_n²)."
                        "\n\n"
                        "The dot product u · v = Σ u_i·v_i links lengths and angles: u · v = ‖u‖·‖v‖·cos θ, where θ is the angle between the arrows. A dot product of zero means the vectors are perpendicular. A data table with n rows and d columns holds n vectors in ℝ^d (the observations) and d vectors in ℝⁿ (the variables). This lesson uses the rows; lesson 11 uses the columns."
                    ),
                },
                {
                    "title": "Three distances and one similarity",
                    "body": (
                        "Three distances are in everyday use, each the length of u − v measured in a different way:"
                        "\n\n"
                        "- Euclidean, d₂(u, v) = √(Σ (u_i − v_i)²): the straight-line distance. Squaring lets one large difference dominate."
                        "\n"
                        "- Manhattan, d₁(u, v) = Σ |u_i − v_i|: the distance travelled along the axes, like walking a city grid. Differences add without being squared."
                        "\n"
                        "- Maximum, d_∞(u, v) = max_i |u_i − v_i|: the single largest difference in any coordinate."
                        "\n\n"
                        "They are the p-norms of u − v for p = 2, 1 and ∞, which Step 1 of the build writes as distance(u, v, p), and for any pair of vectors d₁ ≥ d₂ ≥ d_∞."
                        "\n\n"
                        "Cosine similarity, cos θ = u · v / (‖u‖·‖v‖), ignores length and compares direction only. Two shoppers who buy groceries and books in the same proportions have cosine similarity 1, even if one spends ten times as much. That suits word counts in documents of different lengths, and it does not suit cases where the amount matters. In the code below Euclidean and Manhattan distance both pick customer 0 as the nearest to the query, but cosine distance, 1 − cos θ, picks customer 4, whose numbers are much larger but whose direction is close."
                    ),
                },
                {
                    "title": "Scaling decides who is similar",
                    "body": (
                        "Because the squared differences of all columns are added, a column measured in large numbers swamps the others. Income in euros against age in years makes Euclidean distance a measure of income alone. The usual remedy is to standardise each column j,"
                        "\n\n"
                        "    z_ij = (x_ij − x̄_j) / s_j,"
                        "\n\n"
                        "where x̄_j and s_j are the column's mean and standard deviation, so that one unit in any column means one standard deviation. In the code below this moves the nearest customer from 0 to 2. In raw units, customer 2's income gap of 37 thousand euros outweighs customer 0's gap of 9 visits a month; measured in standard deviations, the income gap is only 37/22.66 = 1.63, while the visits gap is 9/4.5 = 2."
                        "\n\n"
                        "Standardising is a decision, not a neutral step. It gives every column the same importance, which is wrong when one feature matters more than another; then explicit weights, or units chosen for the question, are better. A few extreme values inflate a standard deviation and shrink everything else in that column, and scaling by the median and the median absolute deviation resists that. Whatever you choose, compute the scaling from the data you fit on and reuse it unchanged for new observations, or the same person can have different neighbours on different days."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how far apart are two irises?",
                "body": (
                    "The first setosa and the first virginica flower in the iris data have sepal length, sepal width, petal length and petal width, in centimetres, of u = (5.1, 3.5, 1.4, 0.2) and v = (6.3, 3.3, 6.0, 2.5). Their difference is u − v = (−1.2, 0.2, −4.6, −2.3)."
                    "\n\n"
                    "- Euclidean: the squares are 1.44, 0.04, 21.16 and 5.29, adding to 27.93, so d₂ = √27.93 = 5.2849 cm."
                    "\n"
                    "- Manhattan: 1.2 + 0.2 + 4.6 + 2.3 = 8.3 cm."
                    "\n"
                    "- Maximum: 4.6 cm, the difference in petal length."
                    "\n\n"
                    "Petal length alone contributes 21.16 of the 27.93, or 75.8% of the squared distance: squaring hands the largest difference most of the say. The ordering d₁ ≥ d₂ ≥ d_∞ holds, 8.3 ≥ 5.2849 ≥ 4.6."
                    "\n\n"
                    "For the cosine, the dot product is u · v = 52.58, and the lengths are ‖u‖ = 6.3451 and ‖v‖ = 9.6348, so cos θ = 52.58 / (6.3451 × 9.6348) = 0.8601, an angle of 30.7°. Two very different flowers still point in fairly similar directions, because all four measurements are positive and both flowers are large in the same coordinates. Cosine similarity of raw positive measurements says little; on centred data it becomes the correlation of lesson 11."
                ),
            },
            "code": {
                "title": "Which customer is nearest? It depends on the distance and the scaling",
                "source": _CODE_DISTANCES,
                "explanation": "Euclidean distance (9.899) and Manhattan distance (14) both put customer 0 nearest to the query, because its age and income are close even though it visits 12 times a month against 3. Cosine distance picks customer 4 at 0.002: its vector points almost the same way, although its age and income are far larger. After standardising, where visits (standard deviation 4.5) count as much as age (15.94) and income (22.66), customer 2 is nearest at 1.649, matching the query on age and visits.",
            },
            "practice": [
                "Use norm and distance from Step 1 of the build notebook to check the iris distances of the worked example for p = 1, 2 and np.inf, and cosine_similarity for the cosine.",
                "Add a fourth column to the customers in the code above, annual spend in euros (not thousands). Predict which customer becomes nearest to the query in raw units, then check.",
                "Find two vectors whose cosine similarity is 1 but whose Euclidean distance is 100. Describe one dataset in which treating them as identical is right and one in which it is wrong.",
            ],
            "build_step": 1,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Matrices and transformations",
            "definition": "A matrix is a rectangular array that represents a linear transformation or a table of coefficients.",
            "application": "Matrix multiplication expresses linear regression predictions, rotations, and the composition of transformations.",
            "pitfall": "Multiplying matrices in the wrong order changes the result; dimensions must be compatible.",
            "objectives": [
                "Multiply matrices with the row-by-column rule after checking that the shapes are compatible, and compute the predictions Xβ for a small design matrix.",
                "Describe a 2 × 2 matrix as a transformation by where it sends the unit vectors, and read its area scale factor from the determinant, as Step 4 of the build does.",
                "Show with an example that AB ≠ BA, that det(AB) = det(A)·det(B), and that the inverse undoes a transformation.",
            ],
            "sections": [
                {
                    "title": "Two readings of a matrix",
                    "body": (
                        "An m × n matrix A has m rows and n columns, and A_ij is the entry in row i and column j. It can be read in two ways."
                        "\n\n"
                        "As a table of coefficients. A data matrix X with n rows (observations) and p columns (variables) is one, and so are the coefficients of a model. Predictions from a linear model are a matrix–vector product: with coefficients β = (β₁, …, β_p),"
                        "\n\n"
                        "    ŷ_i = Σ_(j=1..p) X_ij·β_j,   or in one line,   ŷ = Xβ,"
                        "\n\n"
                        "so each observation's prediction is its row of X dotted with β."
                        "\n\n"
                        "As a transformation. The function x ↦ Ax takes a vector in ℝⁿ to one in ℝᵐ, and it is linear: A(x + y) = Ax + Ay and A(cx) = c·Ax. The key fact for picturing it is that column j of A is where the unit vector e_j lands, because A·e_j picks out column j. To see what a 2 × 2 matrix does, look at where it sends (1, 0) and (0, 1). The rotation by 90° anticlockwise, [[0, −1], [1, 0]], sends (1, 0) to (0, 1); the stretch [[3, 0], [0, 0.5]] triples the first coordinate and halves the second; the shear [[1, 1], [0, 1]] slides each point sideways by its height."
                    ),
                },
                {
                    "title": "Multiplication is composition, so order matters",
                    "body": (
                        "The product C = AB has entries"
                        "\n\n"
                        "    C_ij = Σ_k A_ik·B_kj,"
                        "\n\n"
                        "row i of A dotted with column j of B. The sum over k only makes sense if A has as many columns as B has rows, so an (m × n) matrix times an (n × p) matrix gives an (m × p) matrix, and any other pair of shapes is undefined. Check the inner sizes before multiplying."
                        "\n\n"
                        "The reason for this odd-looking rule is composition: (AB)x = A(Bx), so AB is the transformation 'first B, then A'. Order matters because transformations in a different order end in different places. In the code below, rotating the point (1, 2) and then stretching it gives (−6, 0.5), while stretching first gives (−1, 3)."
                        "\n\n"
                        "Some rules of ordinary arithmetic survive and some do not. Products are associative, (AB)C = A(BC), and distribute over sums. The identity matrix I leaves everything unchanged. Transposing a product reverses the order, (AB)ᵀ = BᵀAᵀ. But AB ≠ BA in general, and AB = 0 is possible with neither A nor B equal to zero. The triple loop of matmul in Step 2 of the build performs m·n·p multiplications, which is why large products are left to optimised libraries."
                    ),
                },
                {
                    "title": "Determinants and inverses",
                    "body": (
                        "For a 2 × 2 matrix [[a, b], [c, d]] the determinant is ad − bc. Geometrically, the unit square spanned by e₁ and e₂ is carried to the parallelogram spanned by the two columns, and that parallelogram's area is |det A|. A negative determinant means the transformation also flips orientation, as a mirror does. A determinant of zero means the plane is squashed onto a line or a point: different inputs land on the same output, information is lost, and no inverse can undo it."
                        "\n\n"
                        "Determinants multiply, det(AB) = det(A)·det(B), so composing transformations multiplies their area factors. Rotations and shears preserve area and have determinant 1. In the code below the stretch has determinant 1.5, and so do both orders of composition with the rotation, although they are different transformations."
                        "\n\n"
                        "The inverse A⁻¹ undoes A: A⁻¹A = AA⁻¹ = I. For a 2 × 2 matrix,"
                        "\n\n"
                        "    A⁻¹ = (1 / (ad − bc))·[[d, −b], [−c, a]],"
                        "\n\n"
                        "which exists exactly when the determinant is not zero. For larger matrices both quantities come from Gaussian elimination: Step 4 of the build reads det A = (−1)^s·Π U_ii off the eliminated matrix U after s row swaps, and builds A⁻¹ one column at a time."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one matrix, three views",
                "body": (
                    "Take A = [[2, 1], [1, 3]]. Its columns say where the unit vectors go: A·(1, 0) = (2, 1) and A·(0, 1) = (1, 3). The unit square becomes the parallelogram with corners (0, 0), (2, 1), (3, 4) and (1, 3), whose area is det A = 2·3 − 1·1 = 5."
                    "\n\n"
                    "Applied to the point p = (1, 2), A gives (2·1 + 1·2, 1·1 + 3·2) = (4, 7). The inverse is (1/5)·[[3, −1], [−1, 2]] = [[0.6, −0.2], [−0.2, 0.4]], and it takes (4, 7) back to (0.6·4 − 0.2·7, −0.2·4 + 0.4·7) = (2.4 − 1.4, −0.8 + 2.8) = (1, 2)."
                    "\n\n"
                    "Now compose A with the 90° rotation B = [[0, −1], [1, 0]]. Rotating first and then applying A gives"
                    "\n\n"
                    "    AB = [[1, −2], [3, −1]],   while   BA = [[−1, −3], [2, 1]]."
                    "\n\n"
                    "The two products are different matrices, so the order of the steps matters. Their determinants agree, though: 1·(−1) − (−2)·3 = 5 and (−1)·1 − (−3)·2 = 5, which is det A·det B = 5·1. The rotation does not change areas, so both compositions scale area by A's factor, 5."
                ),
            },
            "code": {
                "title": "Composition order, determinants and shapes",
                "source": _CODE_TRANSFORMS,
                "explanation": "Rotating (1, 2) by 90° and then stretching gives (−6, 0.5); stretching first gives (−1, 3). The rotation and the shear have determinant 1.000, so they preserve area; the stretch has 1.500, and both orders of composition have 1.500, the product 1.500 × 1.000, although they are different maps. X is 4 × 3 and W is 3 × 2, so X @ W is 4 × 2, while W @ X is undefined because 2 ≠ 4. Multiplying by inv(S) returns (1, 2).",
            },
            "practice": [
                "Use matmul from Step 2 and determinant from Step 4 of the build notebook to check det(AB) = det(A)·det(B) for two random 3 × 3 matrices drawn with np.random.default_rng(0).",
                "Write the 2 × 2 matrix that reflects the plane in the x-axis. Predict its determinant, then compute it, and say what its sign means.",
                "A data matrix X is 100 × 4 and a weight matrix W is 4 × 2. Write the shapes of X @ W, Wᵀ @ Xᵀ and Xᵀ @ X, and say why W @ X and X @ Wᵀ are undefined.",
            ],
            "build_step": 4,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Summation and weighted averages",
            "definition": "Summation notation accumulates terms, and a weighted average replaces equal weights with values that reflect importance or precision.",
            "application": "Weighting survey responses by population size produces a different estimate than an unweighted average, and the design determines which is appropriate.",
            "pitfall": "Weights that are not normalised can make an average fall outside the range of the data.",
            "objectives": [
                "Write a weighted average as Σ w_i·x_i / Σ w_i and as a dot product, and compute one by hand.",
                "Choose between equal, design and inverse-variance weights for a stated question, and compute the effective sample size of a weighted sample.",
                "Explain why a matrix–vector product is a set of weighted sums, as matvec computes it in Step 2 of the build.",
            ],
            "sections": [
                {
                    "title": "From the mean to the weighted mean",
                    "body": (
                        "The mean x̄ = (1/n)·Σ x_i gives every observation the same weight, 1/n. A weighted mean replaces those equal weights with non-negative weights w_i:"
                        "\n\n"
                        "    x̄_w = Σ w_i·x_i / Σ w_i."
                        "\n\n"
                        "Dividing by the total weight normalises: with p_i = w_i / Σ w_j the weights p_i add up to 1 and x̄_w = Σ p_i·x_i. Such a combination always lies between the smallest and the largest x_i, and multiplying every weight by the same constant changes nothing. In vector notation x̄_w = (w · x)/(w · 1), where 1 is a vector of ones, so a weighted mean is a dot product divided by a dot product."
                        "\n\n"
                        "Forgetting the normalisation is the common mistake below. In the code, values 10, 20 and 30 with weights 2, 3 and 5 have the weighted mean 230/10 = 23.00; dividing the same weighted sum by n = 3 gives 76.67, larger than every value. A useful identity follows from the definition: Σ w_i·(x_i − x̄_w) = 0, so the weighted mean is the balance point of the weighted deviations, just as the ordinary mean balances the plain ones."
                    ),
                },
                {
                    "title": "Where weights come from",
                    "body": (
                        "The question decides the weights, and three sources cover most cases."
                        "\n\n"
                        "- Design weights. In a survey, a respondent from a group that was sampled at a higher rate stands for fewer people in the population, so the weight is the inverse of the selection rate, or equivalently the group's population share divided by its sample share. In the code below 18–34-year-olds are 60% of respondents but 28% of the population, so each gets weight 0.4667, and the estimate of mean satisfaction moves from 6.580 to 7.052."
                        "\n"
                        "- Precision weights. To combine independent estimates of the same quantity, weight each by the inverse of its variance, w_i = 1/σ_i². Among unbiased weighted averages this one has the smallest variance, 1/Σ w_i."
                        "\n"
                        "- Frequency weights. A row that stands for k identical observations gets weight k."
                        "\n\n"
                        "Equal weights answer 'what is the average among the people we asked?', and design weights answer 'what is the average in the population?'. Both are correct answers to different questions, so a report should say which one it gives and why. Weights also need care when they are estimated: a design weight is only as good as the population shares it was computed from."
                    ),
                },
                {
                    "title": "The price of weighting, and weighted sums everywhere",
                    "body": (
                        "Unequal weights cost precision, because a few heavily weighted observations dominate the estimate. Kish's effective sample size measures the loss:"
                        "\n\n"
                        "    n_eff = (Σ w_i)² / Σ w_i²."
                        "\n\n"
                        "With equal weights it equals n; the more unequal the weights, the smaller it gets. For the 1,000 survey responses in the code it is 642.8, so the weighted estimate is about as precise as an unweighted sample of 643. Very large weights are sometimes trimmed, trading a little bias for a lot of variance."
                        "\n\n"
                        "Weighted sums appear far beyond surveys. A prediction ŷ = Σ β_j·x_j is a weighted sum of features. The product Ax is a weighted sum of the columns of A, with the entries of x as the weights: Ax = x₁·a₁ + x₂·a₂ + … + x_n·a_n, which is exactly how matvec computes it in Step 2 of the build. An expected value, E[X] = Σ x·P(X = x), is a weighted mean with probabilities as weights (lesson 9). Reading a formula as 'a weighted sum of what, with which weights?' is often the quickest way to understand it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: combining two estimates by their precision",
                "body": (
                    "Two studies estimate the same effect. Study A reports 10.0 with standard error 1.0; study B reports 14.0 with standard error 3.0. Inverse-variance weights are w_A = 1/1.0² = 1 and w_B = 1/3.0² = 0.1111, so Σ w = 1.1111 and"
                    "\n\n"
                    "    x̄_w = (1 × 10.0 + 0.1111 × 14.0) / 1.1111 = (10 + 1.5556) / 1.1111 = 10.4."
                    "\n\n"
                    "Study A carries 1/1.1111 = 90% of the weight, because its variance is nine times smaller. The combined standard error is 1/√1.1111 = 0.9487, smaller than either study's alone: pooling helped."
                    "\n\n"
                    "The plain mean, 12.0, gives the noisy study as much say as the precise one. If the studies are independent, its standard error is √(1.0² + 3.0²)/2 = 1.5811, worse than study A on its own. Averaging is not automatically an improvement; the weights must match the precision."
                    "\n\n"
                    "Finally, the unnormalised sum Σ w_i·x_i = 11.5556 happens to lie between the two estimates, but it is not an average: doubling both weights would double it, while the weighted mean would stay at 10.4."
                ),
            },
            "code": {
                "title": "Survey weights, the effective sample size and unnormalised weights",
                "source": _CODE_WEIGHTS,
                "explanation": "Respondents average 6.580, but the population-weighted estimate is 7.052, because the over-sampled 18–34 group is the least satisfied. Each young respondent gets weight 0.4667 and each respondent aged 55 or over 2.5333. Weighting costs precision: the 1,000 weighted responses carry about as much information as 642.8 unweighted ones. Values 10, 20 and 30 with weights 2, 3 and 5 average 23.00 when the weights are normalised, but 76.67, beyond the largest value, when the weighted sum is divided by n.",
            },
            "practice": [
                "Use matvec from Step 2 of the build notebook to compute three weighted means at once: put three weight vectors in the rows of a matrix W, compute matvec(W, x), and divide each entry by the sum of its row of W.",
                "In the lab notebook, compute the mean of value weighted by count, and say in one sentence what population that weighted mean describes.",
                "Two independent estimates have the same standard error, 2. Show that inverse-variance weighting gives their plain mean, and compute the standard error of the combination.",
            ],
            "build_step": 2,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "Derivatives and optimisation intuition",
            "definition": "A derivative describes the instantaneous rate of change of a function, and setting it to zero locates many optima.",
            "application": "Gradient descent follows the negative derivative to reduce a loss; the learning rate controls the step size.",
            "pitfall": "A zero derivative can be a maximum or a saddle point, not necessarily a minimum.",
            "objectives": [
                "Differentiate polynomials with the power, sum and constant-multiple rules, and check any derivative numerically with the central difference of Step 6 of the build.",
                "Find and classify stationary points with the second derivative, and recognise a saddle point from the signs of the Hessian's eigenvalues.",
                "Run gradient descent by hand on a quadratic loss and predict from its curvature which learning rates converge, as Step 7 of the build does.",
            ],
            "sections": [
                {
                    "title": "From average rate to instantaneous rate",
                    "body": (
                        "Over an interval from x to x + h, a function changes at the average rate (f(x + h) − f(x))/h, the slope of the chord between the two points of its graph. The derivative is what this slope approaches as h shrinks towards zero:"
                        "\n\n"
                        "    f′(x) = lim_(h→0) (f(x + h) − f(x)) / h,"
                        "\n\n"
                        "the slope of the tangent line at x, also written df/dx. A handful of rules give most derivatives without limits: the power rule (x^k)′ = k·x^(k−1); a constant has derivative 0; sums are differentiated term by term; constant multiples come out; (e^x)′ = e^x and (ln x)′ = 1/x; and the chain rule, (f(g(x)))′ = f′(g(x))·g′(x), for a function inside another. For example, f(x) = x³ − 3x has f′(x) = 3x² − 3."
                        "\n\n"
                        "For a function of several variables, the partial derivative ∂f/∂x_j is the rate of change when only x_j moves, and the gradient ∇f collects them into a vector that points uphill most steeply. Any derivative can be checked numerically with the central difference (f(x + h) − f(x − h))/(2h). Step 6 of the build writes it and uses it to test a gradient derived by hand."
                    ),
                },
                {
                    "title": "Stationary points and how to classify them",
                    "body": (
                        "Where f′(x) = 0 the tangent is flat. Every smooth minimum or maximum inside the domain is such a stationary point, but not every stationary point is one. The second derivative f″, the rate of change of the slope, decides:"
                        "\n\n"
                        "- f″(x) > 0: the graph curves upwards, a local minimum;"
                        "\n"
                        "- f″(x) < 0: it curves downwards, a local maximum;"
                        "\n"
                        "- f″(x) = 0: the test is silent. At x = 0, x³ has f′ = f″ = 0 and is neither."
                        "\n\n"
                        "For f(x) = x³ − 3x, f′(x) = 3x² − 3 is zero at x = −1 and x = 1. There f″(x) = 6x is −6 and +6: a local maximum with f = 2 and a local minimum with f = −2. The minimum is only local, since f(−3) = −18."
                        "\n\n"
                        "With several variables, the matrix of second derivatives, the Hessian H, plays the role of f″. If all its eigenvalues are positive the point is a minimum, if all are negative a maximum, and if the signs are mixed a saddle point: a minimum along some directions and a maximum along others. For h(x, y) = x² − y², H has eigenvalues 2 and −2 at the origin. A convex function, such as the least-squares loss, curves upwards everywhere, so any stationary point is a global minimum, which is why least squares is so dependable."
                    ),
                },
                {
                    "title": "Gradient descent and the learning rate",
                    "body": (
                        "When setting the derivative to zero cannot be solved by hand, follow it downhill. Gradient descent repeats"
                        "\n\n"
                        "    x_(t+1) = x_t − η·f′(x_t),"
                        "\n\n"
                        "with learning rate η > 0. Near a minimum m, a smooth loss looks like a parabola, f(x) ≈ c + (a/2)(x − m)² with curvature a = f″(m), so f′(x) ≈ a·(x − m), and one step gives"
                        "\n\n"
                        "    x_(t+1) − m = (1 − η·a)·(x_t − m)."
                        "\n\n"
                        "The distance to the minimum is multiplied by 1 − η·a at every step, so the iterates converge exactly when |1 − η·a| < 1, that is when 0 < η < 2/a. In the code below g(x) = (x − 3)² + 1 has a = 2. At η = 0.1 the factor is 0.8 and x creeps to 2.9654 in 20 steps. At η = 0.5 the factor is 0, so one step lands on 3. At η = 0.9 the factor is −0.8, and x overshoots back and forth and also reaches 2.9654. At η = 1.1 the factor is −1.2, and x diverges to −112.0128."
                        "\n\n"
                        "With many parameters each direction has its own curvature, the eigenvalues of the Hessian. The largest one sets the limit 2/λ_max and the smallest sets the speed, which Step 7 of the build measures on a regression."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the best constant prediction",
                "body": (
                    "Predict every value of y = (2, 4, 9) with a single number c, scored by the mean squared error L(c) = (1/3)·Σ (y_i − c)². By the chain rule each term (y_i − c)² has derivative 2(y_i − c)·(−1), so"
                    "\n\n"
                    "    L′(c) = −(2/3)·Σ (y_i − c) = −(2/3)·(15 − 3c) = 2c − 10."
                    "\n\n"
                    "This is zero at c = 5, the mean, and L″(c) = 2 > 0, so it is a minimum, with L(5) = (9 + 1 + 16)/3 = 8.667. The median, 4, does worse on this loss: L(4) = 9.667. The mean minimises squared error, and the median minimises absolute error."
                    "\n\n"
                    "Gradient descent from c = 0 with η = 0.25: L′(0) = −10, so c₁ = 0 − 0.25 × (−10) = 2.5, then c₂ = 3.75, c₃ = 4.375 and c₄ = 4.6875. Each step halves the distance to 5, because 1 − η·L″ = 1 − 0.25 × 2 = 0.5. The curvature L″ = 2 puts the limit at η = 2/2 = 1. At exactly η = 1 the factor is −1, and the iterates jump between 0 and 10 for ever without settling; above 1 they would fly apart."
                ),
            },
            "code": {
                "title": "Stationary points, learning rates and a saddle",
                "source": _CODE_DERIVATIVES,
                "explanation": "The stationary points of x³ − 3x are at −1, where f″ = −6 marks a local maximum with f = +2, and at +1, where f″ = +6 marks a local minimum with f = −2; yet f(−3) = −18, so that minimum is not the lowest point. Gradient descent on (x − 3)² + 1 reaches 2.9654 after 20 steps at learning rates 0.1 and 0.9, whose factors 0.8 and −0.8 have the same size, lands on 3.0000 at once at 0.5, and diverges to −112.0128 at 1.1, past the limit 2/2 = 1. The Hessian of x² − y² has eigenvalues −2 and 2: a saddle.",
            },
            "practice": [
                "Use derivative from Step 6 of the build notebook to check f′(x) = 3x² − 3 for f(x) = x³ − 3x at x = 0.5 and x = 2, and estimate f″(1) by applying derivative to f′.",
                "In Step 7 of the build notebook, run gradient_descent on the exam-score loss from (60, 0) with a learning rate of 1.5 divided by the largest eigenvalue of H_hours, and explain the path with the factor 1 − η·λ for each eigenvalue.",
                "Find the stationary point of f(x, y) = x² + xy + y² and classify it with the eigenvalues of its Hessian.",
            ],
            "build_step": 7,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Probability notation",
            "definition": "Probability notation assigns numbers between zero and one to events and uses conditional notation to describe information.",
            "application": "Writing P(outcome | group) forces you to state which population and condition a rate refers to.",
            "pitfall": "Reversing P(A|B) and P(B|A) is the prosecutor's fallacy and changes conclusions about individuals.",
            "objectives": [
                "Read P(A), P(A and B), P(A | B) and P(A or B) from a table of counts, and name the population each one refers to.",
                "Derive Bayes' rule from the definition of conditional probability, and use it to reverse a conditional probability.",
                "Check a probability calculation by simulation with a seeded random generator.",
            ],
            "sections": [
                {
                    "title": "Events, rules and notation",
                    "body": (
                        "A probability model starts from the sample space Ω, the set of all possible outcomes. An event A is a set of outcomes, and P(A) is a number between 0 and 1 with P(Ω) = 1. A few rules follow:"
                        "\n\n"
                        "- complement: P(not A) = 1 − P(A);"
                        "\n"
                        "- union: P(A or B) = P(A) + P(B) − P(A and B), because outcomes in both would otherwise be counted twice;"
                        "\n"
                        "- independence: A and B are independent when P(A and B) = P(A)·P(B)."
                        "\n\n"
                        "With equally likely outcomes, P(A) is the number of outcomes in A divided by the number in Ω; with data, the proportion of records in which A happened estimates P(A)."
                        "\n\n"
                        "A random variable X is a function (lesson 1) from outcomes to numbers, such as the number of heads in ten tosses, and P(X = 3) and P(X ≤ 3) are probabilities of the events it defines. Notation varies between sources: P, Pr and ℙ all mean probability, a comma often means 'and', so P(A, B) = P(A and B), and A ∩ B and A ∪ B are 'and' and 'or' in set notation."
                    ),
                },
                {
                    "title": "Conditioning changes the population",
                    "body": (
                        "The conditional probability of A given B is"
                        "\n\n"
                        "    P(A | B) = P(A and B) / P(B),   defined when P(B) > 0."
                        "\n\n"
                        "Read it as 'among the outcomes in which B happened, the share in which A happened'. The vertical bar changes the denominator, and with it the population that a rate describes. From a table of counts, P(A | B) = n(A and B)/n(B) and P(B | A) = n(A and B)/n(A): the same numerator over different denominators."
                        "\n\n"
                        "Rearranging the definition gives the multiplication rule, P(A and B) = P(A | B)·P(B) = P(B | A)·P(A). Setting its two forms equal and dividing by P(B) gives Bayes' rule:"
                        "\n\n"
                        "    P(A | B) = P(B | A)·P(A) / P(B)."
                        "\n\n"
                        "The denominator usually comes from the law of total probability, which splits B by whether A happened: P(B) = P(B | A)·P(A) + P(B | not A)·P(not A). Bayes' rule is the tool for reversing a conditional probability, and it shows exactly what else is needed to do so: the base rate P(A), and how often B happens without A."
                    ),
                },
                {
                    "title": "Why the direction of the bar matters",
                    "body": (
                        "P(A | B) and P(B | A) can be wildly different. In the code below a test detects a disease with P(positive | disease) = 0.95, and only 1% of people have the disease. Among those who test positive, Bayes' rule gives P(disease | positive) = 0.1610, and the simulation of a million people gives 0.1593. Most positives are false: 5% of the 99% without the disease is 4.95% of everyone, while the true positives are 95% of 1%, only 0.95% of everyone. Ignoring the base rate in this way is called base-rate neglect."
                        "\n\n"
                        "In court, the same reversal is the prosecutor's fallacy: 'the chance of this evidence if the defendant were innocent is one in a million' is read as 'the chance the defendant is innocent is one in a million'. The second statement needs the prior probability of guilt and the probability of the evidence under guilt as well, and it can be far larger."
                        "\n\n"
                        "In data analysis, P(churned | never opened the app) and P(never opened the app | churned) answer different questions. The first tells a retention team how risky non-users are; the second describes what churned customers have in common. Writing the bar explicitly, with the population after it, prevents the swap."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a fraud flag, from a table of counts",
                "body": (
                    "Of 10,000 card transactions, 2% are fraudulent: 200 fraudulent and 9,800 legitimate. A rule flags 90% of fraudulent transactions and 3% of legitimate ones, so it flags 0.90 × 200 = 180 fraudulent and 0.03 × 9,800 = 294 legitimate transactions, 474 in all."
                    "\n\n"
                    "- P(flag | fraud) = 180/200 = 0.90: the population is the 200 fraudulent transactions."
                    "\n"
                    "- P(fraud | flag) = 180/474 = 0.3797: the population is the 474 flagged transactions."
                    "\n"
                    "- P(flag) = 474/10,000 = 0.0474."
                    "\n\n"
                    "Bayes' rule gives the same answer without the table:"
                    "\n\n"
                    "    P(fraud | flag) = 0.90 × 0.02 / (0.90 × 0.02 + 0.03 × 0.98) = 0.018 / 0.0474 = 0.3797."
                    "\n\n"
                    "So 62% of flagged transactions are legitimate, even though the rule catches 90% of fraud and wrongly flags only 3% of legitimate payments. The reason is the base rate: legitimate transactions outnumber fraudulent ones 49 to 1, so even a small false-flag rate produces more false alarms than true ones. If fraud made up 20% of transactions, the same rule would give P(fraud | flag) = 0.18/(0.18 + 0.024) = 0.8824. A rule's error rates alone do not say what a flag means."
                ),
            },
            "code": {
                "title": "P(positive | disease) against P(disease | positive), by simulation",
                "source": _CODE_CONDITIONAL,
                "explanation": "In a million simulated people, 9874 have the disease and 58811 test positive, 9369 of them both. The simulated P(positive | disease) is 0.9489, close to the 0.95 built in, but P(disease | positive) is only 0.1593, matching Bayes' rule's 0.1610 up to simulation error. P(positive) is 0.0588, so most positives come from the 99% without the disease. The joint probability P(disease and positive) = 0.0094 is the shared numerator of both conditional probabilities.",
            },
            "practice": [
                "In the lab notebook, compute P(count = 0 | group = 'a') and P(group = 'a' | count = 0) from df, and explain why the two numbers differ.",
                "Repeat the simulation in the code above with prevalences 0.1 and 0.001, and tabulate P(disease | positive) against the prevalence next to the value from Bayes' rule.",
                "Rewrite the sentence 'Ninety per cent of churned customers never opened the app' in conditional notation, then write the conditional probability that a retention team would actually need.",
            ],
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "Expectation and variance algebra",
            "definition": "Expectation is a probability-weighted average, and variance measures squared deviation from it.",
            "application": "The variance of a sum is not the sum of variances unless the terms are uncorrelated, which matters for combining estimates.",
            "pitfall": "Assuming independence without justification understates uncertainty.",
            "objectives": [
                "Compute an expectation and a variance from a probability table, and apply the rules E[aX + b] = a·E[X] + b and Var(aX + b) = a²·Var(X).",
                "Derive Var(X + Y) = Var(X) + Var(Y) + 2·Cov(X, Y) and its matrix form wᵀΣw, the quantity that Step 9 of the build maximises to find principal components.",
                "Quantify how much an unjustified independence assumption understates the variance of a sum or an average.",
            ],
            "sections": [
                {
                    "title": "Expectation as a probability-weighted average",
                    "body": (
                        "A discrete random variable X takes the values x₁, …, x_k with probabilities p₁, …, p_k. Its expectation, or mean, is"
                        "\n\n"
                        "    E[X] = Σ_j x_j·p_j,"
                        "\n\n"
                        "a weighted average (lesson 6) with the probabilities as weights. For a fair die, E[X] = (1 + 2 + … + 6)/6 = 3.5, a value the die never shows: an expectation is a long-run average, not a typical outcome. Its sample counterpart is the ordinary mean."
                        "\n\n"
                        "Expectation is linear, and this is the rule used most often:"
                        "\n\n"
                        "    E[aX + b] = a·E[X] + b,   E[X + Y] = E[X] + E[Y]."
                        "\n\n"
                        "The second holds whether or not X and Y are related, because it only rearranges a sum. In the code below the simulated E[X + Y] is 6.994 against the exact 2 + 5 = 7. Other functions do not pass through so easily: E[X·Y] = E[X]·E[Y] only when X and Y are uncorrelated, and in general E[g(X)] ≠ g(E[X]). For instance E[X²] − (E[X])² is the variance, which is zero only when X never varies."
                    ),
                },
                {
                    "title": "Variance and covariance algebra",
                    "body": (
                        "The variance measures squared deviation from the mean, Var(X) = E[(X − μ)²] with μ = E[X], and an equivalent form is E[X²] − μ². Its square root, the standard deviation, is in the units of X. Shifting X does not change its spread and scaling multiplies it: Var(aX + b) = a²·Var(X). In the code, Var(3X + 4) is 9.014 against the exact 9."
                        "\n\n"
                        "The covariance Cov(X, Y) = E[(X − μ_X)(Y − μ_Y)] measures whether X and Y move together. To find the variance of a sum, expand the square:"
                        "\n\n"
                        "    (X + Y − μ_X − μ_Y)² = (X − μ_X)² + (Y − μ_Y)² + 2·(X − μ_X)(Y − μ_Y)"
                        "\n\n"
                        "and take expectations term by term, which linearity allows:"
                        "\n\n"
                        "    Var(X + Y) = Var(X) + Var(Y) + 2·Cov(X, Y),   Var(X − Y) = Var(X) + Var(Y) − 2·Cov(X, Y)."
                        "\n\n"
                        "With unit variances and covariance 0.6 these are 3.2 and 0.8; the simulation gives 3.203 and 0.801. Independence implies zero covariance, and then the variances simply add, but zero covariance does not imply independence (lesson 11). Positive covariance makes sums more variable and differences less; that is why a paired comparison of before-and-after measurements on the same people can be far more precise than comparing two separate groups."
                    ),
                },
                {
                    "title": "The matrix form: wᵀΣw",
                    "body": (
                        "For several variables X = (X₁, …, X_d), the covariance matrix Σ holds every pairwise covariance, Σ_jk = Cov(X_j, X_k), with the variances on its diagonal. A weighted combination wᵀX = Σ_j w_j·X_j has variance"
                        "\n\n"
                        "    Var(wᵀX) = Σ_j Σ_k w_j·w_k·Σ_jk = wᵀΣw."
                        "\n\n"
                        "With d = 2 and w = (1, 1) this is the formula for Var(X + Y) above. Since a variance cannot be negative, wᵀΣw ≥ 0 for every w, a property called positive semi-definiteness."
                        "\n\n"
                        "Averages are the case w_j = 1/n. For n estimates with variance σ² each and correlation ρ between every pair,"
                        "\n\n"
                        "    Var(mean) = σ²/n + (n − 1)·ρ·σ²/n."
                        "\n\n"
                        "With ρ = 0 this is the familiar σ²/n, which goes to zero as n grows; with ρ > 0 it can never fall below ρ·σ². In the code, ten unit-variance estimates average to variance 0.10 if uncorrelated but 0.37 if every pair has correlation 0.3. Repeated measurements on the same people, neighbouring regions and models trained on the same data are all correlated, and treating them as independent understates the uncertainty. Step 9 of the build turns the formula around: principal component analysis looks for the unit vector w that makes wᵀΣw as large as possible."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the risk of a two-asset portfolio",
                "body": (
                    "Put 60% of a portfolio in asset A, with expected return 5% and standard deviation 10%, and 40% in asset B, with expected return 3% and standard deviation 4%, and suppose their returns have correlation 0.5. The expected return is linear:"
                    "\n\n"
                    "    E = 0.6 × 5 + 0.4 × 3 = 4.2%."
                    "\n\n"
                    "For the risk, the covariance is ρ·σ_A·σ_B = 0.5 × 10 × 4 = 20, and"
                    "\n\n"
                    "    Var = 0.6² × 100 + 0.4² × 16 + 2 × 0.6 × 0.4 × 20 = 36 + 2.56 + 9.6 = 48.16,"
                    "\n\n"
                    "a standard deviation of √48.16 = 6.94%. In matrix form, with w = (0.6, 0.4) and Σ = [[100, 20], [20, 16]], wᵀΣw gives the same 48.16."
                    "\n\n"
                    "An analyst who assumes the two returns are independent drops the covariance term and reports a variance of 38.56, a standard deviation of 6.21%. That understates the risk by 0.73 percentage points, and the gap would grow if the correlation rose, as correlations between assets often do in a crisis. Note what did not depend on the correlation: the expected return, 4.2%, is the same under any dependence, because expectation is linear. Only the variance needs the covariance."
                ),
            },
            "code": {
                "title": "Variance of sums with correlated terms, checked by simulation",
                "source": _CODE_VARIANCE,
                "explanation": "With 200,000 simulated pairs, E[X + Y] is 6.994 against the exact 7. Var(X + Y) is 3.203, matching 1 + 1 + 2 × 0.6 = 3.2 rather than the 2 that independence would give, and Var(X − Y) is 0.801 against 0.8. Var(3X + 4) is 9.014, nine times Var(X). The average of X and Y has variance wᵀΣw = 0.80 (simulated 0.801). Ten unit-variance estimates average to a variance of 0.10 if uncorrelated, but 0.37 if every pair has correlation 0.3.",
            },
            "practice": [
                "Use covariance_matrix from Step 9 of the build notebook on the iris measurements, then compute the variance of the sum of the four columns both directly and as wᵀΣw with w = (1, 1, 1, 1).",
                "Compute E[X] and Var(X) for a fair six-sided die from its probability table, then check both by simulating 100,000 rolls with np.random.default_rng(0).",
                "In the portfolio example, find the correlation at which the portfolio's standard deviation is exactly 6%, and say what a negative correlation does to the risk.",
            ],
            "build_step": 9,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Least squares and residuals",
            "definition": "Least squares chooses coefficients that minimise the sum of squared residuals, the vertical distances from observations to the fitted line.",
            "application": "Residual plots reveal curvature and unequal variance that a single slope hides.",
            "pitfall": "Minimising squared error makes the fit sensitive to extreme points; robust alternatives may be appropriate.",
            "objectives": [
                "Derive the normal equations XᵀXβ = Xᵀy by setting the derivatives of the residual sum of squares to zero, and solve them by hand for a small dataset.",
                "Explain least squares as an orthogonal projection, and verify that the residuals sum to zero and are perpendicular to every column of X, as Step 5 of the build does.",
                "Diagnose curvature, unequal variance and influential points from the residuals, and compare least squares with a robust slope.",
            ],
            "sections": [
                {
                    "title": "The criterion and its solution",
                    "body": (
                        "For a line y ≈ β₀ + β₁·x, the residual of point i is r_i = y_i − β₀ − β₁·x_i, and least squares minimises RSS(β) = Σ r_i². The minimum is where both partial derivatives are zero (lesson 7):"
                        "\n\n"
                        "    ∂RSS/∂β₀ = −2·Σ r_i = 0,   ∂RSS/∂β₁ = −2·Σ x_i·r_i = 0."
                        "\n\n"
                        "Solving these two equations gives"
                        "\n\n"
                        "    β̂₁ = Σ (x_i − x̄)(y_i − ȳ) / Σ (x_i − x̄)²,   β̂₀ = ȳ − β̂₁·x̄,"
                        "\n\n"
                        "so the fitted line always passes through the point of means (x̄, ȳ)."
                        "\n\n"
                        "With p predictors in a design matrix X, whose first column is all ones for the intercept, the same conditions read XᵀXβ̂ = Xᵀy, the normal equations. RSS is a convex quadratic in β, so if the columns of X are linearly independent this stationary point is the unique global minimum. Why squares? Squaring makes the criterion smooth and gives a closed-form solution, and least squares is the maximum-likelihood fit when the errors are independent and normally distributed with constant variance. The price is that a residual twice as large counts four times as much, which is the sensitivity to extreme points in the common mistake below."
                    ),
                },
                {
                    "title": "The geometry: a projection",
                    "body": (
                        "Think of y as one vector in ℝⁿ, with one coordinate per observation. As β varies, Xβ sweeps out the column space of X, the set of all weighted sums of its columns (lesson 6). Least squares picks the point ŷ = Xβ̂ of that space closest to y in Euclidean distance (lesson 4), and the closest point is the orthogonal projection: the residual vector r = y − ŷ is perpendicular to every column of X,"
                        "\n\n"
                        "    Xᵀr = Xᵀ(y − Xβ̂) = 0,"
                        "\n\n"
                        "which is the normal equations read geometrically."
                        "\n\n"
                        "Three facts follow. With an intercept column of ones, perpendicularity to that column means Σ r_i = 0: the residuals sum to zero. Perpendicularity to the x column means Σ x_i·r_i = 0. And Pythagoras splits the variation exactly: Σ (y_i − ȳ)² = Σ (ŷ_i − ȳ)² + Σ r_i², total = explained + residual, so R² = 1 − RSS/TSS lies between 0 and 1. In the code below the two sums are of the order of 10⁻¹³: zero up to rounding."
                        "\n\n"
                        "How to compute β̂ is a separate question from what it is. Step 5 of the build solves the normal equations and also uses a QR factorisation, which avoids forming XᵀX, and it shows when the difference matters."
                    ),
                },
                {
                    "title": "Reading residuals",
                    "body": (
                        "The residuals hold whatever the line missed, and patterns in them are evidence against the model."
                        "\n\n"
                        "- Curvature: residuals positive at both ends and negative in the middle, or the reverse. In the code below a straight line fitted to a curve leaves mean residuals of 1.39, −3.11 and 2.01 in the low, middle and high thirds of x. Add a squared term, transform a variable, or change the model."
                        "\n"
                        "- Unequal variance: the spread of the residuals grows or shrinks with the fitted value. The fitted line may still be reasonable, but the usual standard errors assume constant variance and are wrong; a transformation or robust standard errors help."
                        "\n"
                        "- Influential points: a point far from the others in x has leverage, and squaring lets its residual pull the line towards it. One bad record at x = 20 pulls the slope in the code from 1.998 to 1.438."
                        "\n"
                        "- Dependence: residuals that drift together in time or space break the independence the standard errors rely on."
                        "\n\n"
                        "Robust alternatives limit the pull of extreme points. The median of all pairwise slopes, (y_j − y_i)/(x_j − x_i), is the Theil–Sen estimator, and in the code it gives 2.013 with the bad record included, close to the true slope 2; least absolute deviations and the Huber loss are others. Plot the residuals against the fitted values and against each predictor; with no plot to hand, average them in bins as the code does."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: four points by hand",
                "body": (
                    "Fit a line to (0, 1), (1, 2), (2, 2) and (3, 4). The means are x̄ = 1.5 and ȳ = 2.25. The deviations of x are (−1.5, −0.5, 0.5, 1.5) and of y (−1.25, −0.25, −0.25, 1.75), so Σ (x_i − x̄)(y_i − ȳ) = 1.875 + 0.125 − 0.125 + 2.625 = 4.5 and Σ (x_i − x̄)² = 5. Hence β̂₁ = 4.5/5 = 0.9 and β̂₀ = 2.25 − 0.9 × 1.5 = 0.9."
                    "\n\n"
                    "In matrix form, with X = [[1, 0], [1, 1], [1, 2], [1, 3]],"
                    "\n\n"
                    "    XᵀX = [[4, 6], [6, 14]],   Xᵀy = (9, 18),"
                    "\n\n"
                    "and solving the normal equations gives the same (0.9, 0.9)."
                    "\n\n"
                    "The fitted values are 0.9, 1.8, 2.7 and 3.6, and the residuals 0.1, 0.2, −0.7 and 0.4. They sum to 0, and Σ x_i·r_i = 0 + 0.2 − 1.4 + 1.2 = 0: the residual vector is perpendicular to both columns of X. The residual sum of squares is 0.01 + 0.04 + 0.49 + 0.16 = 0.70. The total sum of squares is 4.75, so R² = 1 − 0.70/4.75 = 0.8526. Any other line does worse: y = 1 + x, for instance, has RSS 1.0."
                ),
            },
            "code": {
                "title": "Residuals: perpendicularity, an outlier and curvature",
                "source": _CODE_RESIDUALS,
                "explanation": "On 20 points from y = 1 + 2x plus noise, least squares estimates an intercept of 0.956 and a slope of 1.998, and the sums Σ r_i and Σ x_i·r_i print at the order of 10⁻¹³: zero up to rounding, as the projection requires. Replacing the last y by 0 drags the least-squares slope down to 1.438, while the median of the 190 pairwise slopes moves only to 2.013. A straight line through a curve leaves mean residuals of 1.39, −3.11 and 2.01 in the low, middle and high thirds of x: the signature of curvature.",
            },
            "practice": [
                "Use lstsq_normal and lstsq_qr from Step 5 of the build notebook on the four points of the worked example, and check that both return (0.9, 0.9) and that Xᵀr is zero.",
                "In the code above, put the bad record at x = 10, in the middle of the range, instead of at x = 20. Compare the change in the least-squares slope and explain the difference with leverage.",
                "Simulate data whose noise standard deviation grows with x, fit a line, and show the unequal variance by comparing the spread of the residuals in the lower and upper halves of x.",
            ],
            "build_step": 5,
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "Geometry of correlation",
            "definition": "Correlation is the cosine of the angle between centred, scaled variable vectors.",
            "application": "This geometry explains why correlation is bounded, why it ignores units, and why it measures linear rather than general association.",
            "pitfall": "A correlation of zero does not mean independence; a non-linear relationship can have zero linear correlation.",
            "objectives": [
                "Compute a Pearson correlation as the cosine of the angle between two centred vectors, using cosine_similarity from Step 1 of the build.",
                "Derive the bounds −1 ≤ r ≤ 1 and the invariance of r to rescaling from the cosine formula.",
                "Construct examples where r is 0 despite a perfect relationship and where r is well below 1 despite a perfectly monotone one, and say what a scatter plot would show.",
            ],
            "sections": [
                {
                    "title": "Variables as vectors",
                    "body": (
                        "Lesson 4 treated each observation as a vector. Here each variable is one: the n values of x form a vector in ℝⁿ, with one coordinate per observation. Centring subtracts the mean from every entry, x_c = x − x̄·1, where 1 is the vector of ones. Geometrically this removes the component of x along 1, so what remains describes only how the values vary."
                        "\n\n"
                        "Centred vectors connect directly to the usual statistics. The length is ‖x_c‖ = √(Σ (x_i − x̄)²) = √(n − 1)·s_x, so length measures spread. The dot product is x_c · y_c = Σ (x_i − x̄)(y_i − ȳ) = (n − 1)·cov(x, y). The Pearson correlation is therefore the cosine of the angle θ between the centred vectors:"
                        "\n\n"
                        "    r = x_c · y_c / (‖x_c‖·‖y_c‖) = cov(x, y) / (s_x·s_y) = cos θ."
                        "\n\n"
                        "The factors n − 1 cancel, so it does not matter which convention for the variance you use, provided you use the same one in the numerator and the denominator. Exercise 1 of the build writes correlation in exactly this way, as cosine_similarity applied to the centred vectors."
                    ),
                },
                {
                    "title": "What the cosine explains",
                    "body": (
                        "Three properties of correlation are properties of the cosine."
                        "\n\n"
                        "- Bounded: a cosine lies between −1 and 1, a fact known for vectors as the Cauchy–Schwarz inequality, |u · v| ≤ ‖u‖·‖v‖. The extremes ±1 occur only when y_c is an exact multiple of x_c, that is when the points lie on a straight line."
                        "\n"
                        "- Unit-free: multiplying x by a positive constant, say to convert metres to centimetres, stretches x_c without turning it, so the angle and r are unchanged; in the code below r stays 0.5843 in centimetres and pounds. A negative constant reverses the direction and flips the sign of r, and adding a constant is undone by centring."
                        "\n"
                        "- Linear: the cosine compares the centred vectors by direction only. It is large when the deviations of y line up with those of x, which is what a straight-line relationship produces."
                        "\n\n"
                        "The angle gives an intuitive scale: r = 0.5843 is an angle of 54.2° and r = 0.7746 one of 39.2°, while r = 0 is a right angle. Two more identities connect correlation to regression (lesson 10): r is the least-squares slope when both variables are standardised, and r² equals the R² of the simple regression of y on x."
                    ),
                },
                {
                    "title": "What correlation cannot see",
                    "body": (
                        "Because it only measures how well the centred vectors align, correlation misses relationships that are not straight lines. For x placed symmetrically around zero, y = x² is completely determined by x, yet the centred vectors are perpendicular and r = 0: the rise on the right cancels the fall on the left. And y = e^x, which always rises with x, has r = 0.8161 on the grid in the code below, not 1, because the relationship is curved. A rank correlation such as Spearman's, the Pearson correlation of the ranks, is 1 for any relationship that always rises."
                        "\n\n"
                        "Independence implies zero correlation (when the variances exist), but zero correlation does not imply independence, as y = x² shows. Other blind spots:"
                        "\n\n"
                        "- one extreme point can create or destroy a correlation, because it dominates the dot product;"
                        "\n"
                        "- restricting the range of x, such as studying only top students, usually lowers r;"
                        "\n"
                        "- r is not a slope: a steep line with a lot of scatter can have a lower r than a gentle line with little scatter (lesson 2);"
                        "\n"
                        "- r says nothing about cause."
                        "\n\n"
                        "The remedy is the same in every case: look at the scatter plot before quoting the number."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a correlation as an angle",
                "body": (
                    "Take x = (1, 2, 3, 4, 5) and y = (2, 4, 5, 4, 5). The means are 3 and 4, so the centred vectors are x_c = (−2, −1, 0, 1, 2) and y_c = (−2, 0, 1, 0, 1). Then"
                    "\n\n"
                    "    x_c · y_c = 4 + 0 + 0 + 0 + 2 = 6,   ‖x_c‖ = √10 = 3.1623,   ‖y_c‖ = √6 = 2.4495,"
                    "\n\n"
                    "and r = 6/√60 = 0.7746, which is cos 39.2°: the two vectors are 39.2° apart. Multiplying y by 10, as a change of units would, multiplies y_c by 10, the dot product by 10 and ‖y_c‖ by 10, so r stays 0.7746."
                    "\n\n"
                    "Now let z be the square of the centred x, z = (4, 1, 0, 1, 4), whose mean is 2. Centred, z_c = (2, −1, −2, −1, 2), and"
                    "\n\n"
                    "    x_c · z_c = −4 + 1 + 0 − 1 + 4 = 0."
                    "\n\n"
                    "The vectors are at right angles and r = 0, although z is an exact function of x. The positive products at the two ends cancel against the negative ones, which is what a U-shaped relationship always does to a correlation."
                ),
            },
            "code": {
                "title": "Correlation as the cosine of centred vectors",
                "source": _CODE_CORRELATION,
                "explanation": "For 100 simulated heights and weights the cosine of the centred vectors is 0.5843, the same as np.corrcoef, and it corresponds to an angle of 54.2° between the vectors. Converting to centimetres and pounds rescales both vectors without turning them, so r stays 0.5843. On a symmetric grid y = x² is perpendicular to x after centring, r = 0.0000, although y is a function of x; and y = exp(x), which always rises with x, has r = 0.8161 only.",
            },
            "practice": [
                "Write correlation in Exercise 1 of the build notebook with cosine_similarity from Step 1, and check that it reproduces the worked example's 0.7746.",
                "Add the point (10, 50) to the five points of the worked example and recompute r. Explain the change with the dot product of the centred vectors.",
                "Compute r for iris petal length and petal width, then after converting both to millimetres, then after replacing petal width by its logarithm. Say which of the changes can alter r, and why.",
            ],
            "build_step": 1,
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "Reading a formula in a paper",
            "definition": "Reading a formula means identifying the quantities, their indices, the operation and the assumptions behind it.",
            "application": "Rewriting a formula in words and checking each symbol against the text prevents silent misreading.",
            "pitfall": "Assuming a symbol means the same thing across papers leads to incorrect comparisons of estimates.",
            "objectives": [
                "Parse a formula into its quantities, indices, operations and assumptions, and rewrite it in words, using β̂ = (XᵀX)⁻¹Xᵀy as the worked case.",
                "Check a formula by its shapes and units, and implement an inverse that appears in a formula as a call to solve, as Step 5 of the build does.",
                "Identify conventions that differ between sources, such as n against n − 1 and ln against log₁₀, and test which one a library uses.",
            ],
            "sections": [
                {
                    "title": "A four-part reading",
                    "body": (
                        "A formula compresses a procedure. Unpack it in four passes."
                        "\n\n"
                        "1. Quantities. Which symbols are data, known once you have collected them? Which are unknown parameters, often Greek letters such as β or σ? Which are estimates, usually marked with a hat, β̂? Which are fixed constants?"
                        "\n"
                        "2. Indices. What does each subscript run over, and between which bounds? Usually i counts observations from 1 to n and j variables from 1 to p, so x_ij is row i, column j."
                        "\n"
                        "3. Operations. Sums, products, transposes ᵀ, inverses ⁻¹, expectations E[·], conditioning bars |. Each one is a step in the procedure."
                        "\n"
                        "4. Assumptions. They are usually in the surrounding text rather than the formula: independent observations, constant variance, a random sample, a model that is correct."
                        "\n\n"
                        "Then rewrite the formula as a sentence and compute it on a tiny example whose answer you know. For β̂ = (XᵀX)⁻¹Xᵀy the sentence is: 'the coefficients that make the residuals perpendicular to every column of X'. That reading comes from lesson 10, and it explains the formula better than the symbols do. If you cannot write the sentence, find the definition of the symbol that stops you before going further."
                    ),
                },
                {
                    "title": "Shapes and units as checks",
                    "body": (
                        "Every matrix formula has to be consistent in its shapes, and checking them catches most misreadings. If X is n × p and y has length n, then Xᵀ is p × n, XᵀX is p × p, Xᵀy has length p, and (XᵀX)⁻¹Xᵀy has length p: one coefficient per column of X, as it should be. In the code below the shapes print as (50, 3), (3, 3) and (3,). A reading that asks you to multiply an n × p matrix by an n × p matrix is a wrong reading."
                        "\n\n"
                        "Units give a second check. In a regression of price in euros on floor area in square metres, β̂ for area is in euros per square metre, σ̂ is in euros, and R² has no units. A formula whose two sides end up in different units has been misread."
                        "\n\n"
                        "Finally, a formula states what to compute, not how. An inverse in a formula, A⁻¹b, is almost always computed by solving the system Ax = b for x, which is cheaper and more accurate (Step 4 of the build compares the two). Step 5 of the build computes β̂ by solving XᵀXβ = Xᵀy, never forming the inverse, and by QR, which avoids XᵀX altogether. In the code the literal inverse, solve and lstsq agree to four decimals, (0.9797, 1.9398, −0.5193), because this problem is well conditioned."
                    ),
                },
                {
                    "title": "Same symbol, different meaning",
                    "body": (
                        "Notation is not standardised across fields, or even across papers in the same field. Common traps:"
                        "\n\n"
                        "- σ̂² for the residual variance is RSS/n in some sources (the maximum-likelihood estimate) and RSS/(n − p) in others (the unbiased one). In the code they are 0.1022 and 0.1087."
                        "\n"
                        "- s² for a sample variance usually divides by n − 1, but software defaults differ: NumPy's np.var divides by n unless you pass ddof=1, while pandas' .var() divides by n − 1. For (2, 4, 4, 5) they give 1.1875 and 1.5833."
                        "\n"
                        "- log is the natural logarithm in NumPy and most statistics, base 10 in some applied fields and base 2 in information theory; np.log(100) is 4.6052, not 2."
                        "\n"
                        "- x may be a row vector or a column vector, and X may be n × p or p × n."
                        "\n"
                        "- 'standard deviation' and 'standard error' are different quantities, and distributions are parametrised differently: an exponential distribution may be given by its rate or by its mean."
                        "\n\n"
                        "Before comparing an estimate with one from another paper, check every definition it depends on, and when you report your own, state your conventions explicitly."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: reading a standard-error formula",
                "body": (
                    "A textbook gives the standard error of a regression slope as"
                    "\n\n"
                    "    SE(β̂₁) = σ̂ / √(Σ_(i=1..n) (x_i − x̄)²),   with σ̂² = Σ r_i² / (n − 2)."
                    "\n\n"
                    "Quantities: β̂₁ is the estimated slope, σ̂ the estimated standard deviation of the errors, x_i the predictor values with mean x̄, r_i the residuals, n the number of observations, and 2 the number of estimated coefficients. Operations: two sums, a square root, a division. Assumptions, from the text around it: independent errors with constant variance. In words: the slope is uncertain in proportion to the noise, and less so the more spread out the x values are."
                    "\n\n"
                    "For the four points of lesson 10, the residual sum of squares is 0.70 and n − 2 = 2, so σ̂² = 0.35 and σ̂ = 0.5916. With Σ (x_i − x̄)² = 5, SE(β̂₁) = 0.5916/√5 = 0.2646, and the slope 0.9 is 3.40 standard errors from zero."
                    "\n\n"
                    "A reader who assumes σ̂² divides by n instead gets σ̂² = 0.70/4 = 0.175 and SE = 0.1871, 29% smaller. Both numbers come from the same symbols; only the convention differs, and with four observations it matters."
                ),
            },
            "code": {
                "title": "A formula's shapes, its literal and practical computation, and conventions",
                "source": _CODE_FORMULA,
                "explanation": "X is 50 × 3, so XᵀX is 3 × 3 and Xᵀy has length 3: one coefficient per column. The literal inverse, solve and lstsq give the same coefficients to four decimals, (0.9797, 1.9398, −0.5193), on this well-conditioned problem. The residual variance is 0.1022 with RSS/n and 0.1087 with RSS/(n − p). For (2, 4, 4, 5), NumPy's np.var gives 1.1875 and pandas' .var() gives 1.5833: different defaults for n against n − 1. np.log(100) is 4.6052, the natural logarithm.",
            },
            "practice": [
                "In Step 5 of the build notebook, write the formula β̂ = (XᵀX)⁻¹Xᵀy next to your lstsq_normal and label the part of the code that computes each symbol; then do the same for lstsq_qr and the formula Rβ̂ = Qᵀy.",
                "Do the four-part reading for Kish's effective sample size from lesson 6, n_eff = (Σ w_i)² / Σ w_i², and check it on equal weights, where it must give n.",
                "Find two textbooks or library documentation pages that define the sample standard deviation, record which denominator each uses, and show how to get each one in NumPy and in pandas.",
            ],
            "build_step": 5,
        },
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "Mathematics for Machine Learning (free book)", "url": "https://mml-book.github.io/"},
        {"title": "NumPy linear algebra documentation", "url": "https://numpy.org/doc/stable/reference/routines.linalg.html"},
    ],
    "capstone": None,
    "notebook_title": "Mathematics for data science",
    "from_scratch": {
        "title": "Build a linear-algebra and calculus toolkit",
        "summary": (
            "You build, in Python with NumPy arrays, the operations that statistics and machine learning rest on: dot products, norms and distances, matrix products, Gaussian elimination with partial pivoting, the determinant and inverse, least squares by the normal equations and by Gram–Schmidt QR, numerical derivatives and gradients, gradient descent, power iteration and principal component analysis. Every function is checked against NumPy, and at the end the toolkit fits a regression three ways and finds the principal components of the iris measurements."
            "\n\n"
            "Writing each piece yourself shows what the library calls do and where they can fail: a zero pivot, a learning rate past its limit, a QR factorisation that loses orthogonality, an eigenvalue ratio close to 1. You need basic Python (lists, loops and functions); a short NumPy primer at the start of the notebook covers the rest, and the lessons on vectors, matrices, derivatives and least squares explain the mathematics."
        ),
        "notebook": {
            "path": "mathematics-for-data-science/build_from_scratch.ipynb",
            "title": "Build it from scratch: a linear-algebra and calculus toolkit",
            "description": "A guided NumPy notebook in nine steps with 23 functions to write, each checked against a hidden reference and against NumPy: vectors and norms, matrix products, Gaussian elimination, determinant and inverse, least squares by normal equations and QR, numerical derivatives, gradient descent, power iteration and PCA, ending with the whole toolkit applied to the iris measurements.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Vectors, norms and distances",
                "goal": "Write the dot product, the p-norms, distances and the cosine similarity as loops over their formulas, and see how the units of the columns decide which observation is nearest.",
                "you_write": ["dot(u, v)", "norm(v, p=2)", "distance(u, v, p=2)", "cosine_similarity(u, v)"],
                "check": "dot([1, 2, 3], [4, 5, 6]) is 32, the norms of (3, −4) for p = 1, 2, 3 and ∞ are 7, 5, 4.4979 and 4, and every function agrees with NumPy to rounding error on vectors of length 1,000; standardising the columns moves person A's nearest neighbour from B (1000.684 in raw units) to C (0.706).",
            },
            {
                "title": "Matrix products, written as sums",
                "goal": "Compute a matrix–vector product as a weighted sum of columns and a matrix–matrix product with the triple loop, and see that the order of a product matters.",
                "you_write": ["matvec(A, x)", "matmul(A, B)"],
                "check": "matmul raises a ValueError for a 2×3 by 2×3 product and agrees with NumPy's @ to about 1e-15 on a 30×20 by 20×40 product; stretching then rotating sends (1, 1) to (−1, 2), while rotating then stretching sends it to (−2, 1).",
            },
            {
                "title": "Gaussian elimination with partial pivoting",
                "goal": "Reduce a linear system to upper-triangular form, swapping the largest available pivot into place, solve it by back substitution, and reject singular matrices with a relative pivot test.",
                "you_write": ["forward_eliminate(A, b)", "back_substitute(U, c)", "solve(A, b)"],
                "check": "The lines y = 2x + 1 and y = −x + 7 cross at (2, 5); on the system with the pivot 1e-20, elimination without pivoting returns (0, 1) while solve returns (1, 1); both singular test matrices raise a ValueError.",
            },
            {
                "title": "Determinant and inverse",
                "goal": "Read the determinant off forward elimination as (−1)^s times the product of the pivots, build the inverse one column at a time, and compare solving with inverting.",
                "you_write": ["determinant(A)", "inverse(A)"],
                "check": "The swap matrix has determinant −1 and [[2, 1], [1, 3]] has determinant 5, the area of the unit square after the transformation; on the 10×10 Hilbert matrix solve leaves a residual around 1e-16 and multiplying by the inverse one around 1e-4.",
            },
            {
                "title": "Least squares: normal equations and QR",
                "goal": "Fit a line to 40 exam scores by solving the normal equations and by classical Gram–Schmidt QR, check that the residuals are perpendicular to the columns, and test both methods on an ill-conditioned polynomial design.",
                "you_write": ["lstsq_normal(X, y)", "gram_schmidt(A)", "lstsq_qr(X, y)"],
                "check": "Both methods give score ≈ 53.96 + 3.15 × hours with R² = 0.8214, matching np.linalg.lstsq; on the degree-7 polynomial design the largest coefficient errors are about 1e-7 for the normal equations, 1e-5 for classical Gram–Schmidt and 1e-11 for NumPy.",
            },
            {
                "title": "Numerical derivatives and gradients",
                "goal": "Estimate derivatives and gradients by central differences, find the step size at which truncation and rounding errors balance, and gradient-check a gradient derived by hand.",
                "you_write": ["derivative(f, x, h=1e-5)", "gradient(f, x, h=1e-5)"],
                "check": "For eˣ at x = 1 the central-difference error falls from 4.5e-3 at h = 0.1 to about 1e-10 near h = 1e-5 and grows again to about 1e-4 at h = 1e-12; the hand-derived gradient of the mean squared error agrees with the numerical one to a relative error of about 1e-10.",
            },
            {
                "title": "Gradient descent",
                "goal": "Minimise the least-squares loss step by step, find the learning-rate limit 2/λ_max from the Hessian, and see how standardising the input changes the number of steps needed.",
                "you_write": ["gradient_descent(grad, x0, learning_rate, n_steps)"],
                "check": "The limit is 0.02673: at 0.99 times the limit the fit is within 1e-6 of least squares after 1524 steps, at 1.01 times it diverges to about 1e44, at half the limit it needs 3027 steps, and with standardised hours a single step.",
            },
            {
                "title": "Power iteration",
                "goal": "Find the eigenvalue of largest absolute value of a symmetric matrix and its eigenvector by repeated multiplication, and measure how the ratio of the two largest eigenvalues sets the speed.",
                "you_write": ["power_iteration(A, n_iter=1000, tol=1e-12, seed=0)"],
                "check": "On a random symmetric 5×5 matrix it returns −3.8849, the eigenvalue of largest absolute value; on the Step 7 Hessian it finds 74.8283; reaching an error of 1e-8 takes 27, 176 and 1838 steps for ratios 0.5, 0.9 and 0.99.",
            },
            {
                "title": "Covariance and principal component analysis",
                "goal": "Compute the sample covariance matrix, and find principal components by power iteration with deflation, checked against np.cov and np.linalg.eigh.",
                "you_write": ["covariance_matrix(X)", "pca(X, k, seed=0)"],
                "check": "On 500 draws from a known covariance, PCA finds the variances 5.1042, 0.8905 and 0.3828 (true values 5.1554, 0.9446 and 0.4), the same as eigh, and the first component explains 80.0% of the variance.",
            },
        ],
        "outcome": "A working toolkit with every function checked against NumPy. On the iris data the normal equations, Gram–Schmidt QR and gradient descent on standardised features, with the learning rate from your own power iteration, all agree with np.linalg.lstsq's coefficients to within about 1e-13 (R² = 0.9379), and PCA finds that the first component explains 92.46% of the variance; on an ill-conditioned design, classical Gram–Schmidt was the least accurate method until modified Gram–Schmidt brought its error down to about 1e-12.",
    },
}
