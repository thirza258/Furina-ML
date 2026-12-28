"""Course 11: Data Visualization Fundamentals.

See ``datascience.academy.ml_courses`` for the detailed lesson format. The
code snippets below are shown in the lessons and executed by the tests, so
they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_SELECTION = '''import numpy as np

# Market share (%) of 12 product lines: one comparison, drawn as a pie or as bars
names = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
share = np.array([18, 15, 12, 10, 9, 8, 7, 6, 5, 4, 3.5, 2.5])
angle = 360 * share / share.sum()                # pie: each share becomes an angle
length = 400 * share / share.max()               # bars: the largest share is 400 px long
print(f"shares add up to {share.sum():.0f}%; pie angles from {angle.min():.1f} to {angle.max():.1f} degrees")
for i, j in [(3, 4), (9, 10)]:
    print(f"{names[i]} vs {names[j]}: {share[i] - share[j]:.1f} points apart = "
          f"{angle[i] - angle[j]:.1f} degrees of pie, {length[i] - length[j]:.1f} px of bar")
print(f"slices under 15 degrees: {int((angle < 15).sum())} of {len(share)}")

# Which question does each chart answer?
chart_for = {"comparison": "bar chart", "distribution": "histogram or box plot",
             "relationship": "scatter plot", "change over time": "line chart",
             "composition": "stacked bar (or a pie with few parts)"}
for question in ("comparison", "relationship", "change over time"):
    print(f"{question:17s} -> {chart_for[question]}")
'''

_CODE_SCALES = '''import numpy as np

def linear_scale(v, domain, pixels):
    (d0, d1), (r0, r1) = domain, pixels
    return r0 + (np.asarray(v, float) - d0) / (d1 - d0) * (r1 - r0)

# A 300-pixel tall plot area: y = 330 at the bottom, y = 30 at the top
values = np.array([50.0, 55.0])
for low in (0, 48):
    tops = linear_scale(values, (low, 60), (330, 30))
    lengths = 330 - tops
    print(f"axis from {low:2d}: bar lengths {np.round(lengths, 1)} px, ratio {lengths[1] / lengths[0]:.2f}"
          f" (data ratio {values[1] / values[0]:.2f})")

# Linear and logarithmic position of values spanning four orders of magnitude
data = np.array([1, 10, 100, 1000, 10000])
lin = linear_scale(data, (0, 10000), (0, 400))
log = linear_scale(np.log10(data), (0, 4), (0, 400))
print("linear positions:", np.round(lin, 1))
print("log positions:   ", np.round(log, 1))
print(f"gap between 1 and 10: {lin[1] - lin[0]:.1f} px on a linear axis, {log[1] - log[0]:.1f} px on a log axis")
'''

_CODE_BARS = '''import numpy as np

# Made-up sales (thousand units) of 12 product categories, as they come out of a database
names = ["Bags", "Bikes", "Books", "Cameras", "Games", "Garden furniture", "Kitchenware",
         "Lamps", "Phones", "Shoes", "Sports equipment", "Toys"]
sales = np.array([42, 17, 63, 25, 58, 31, 47, 12, 71, 39, 22, 54])

order = np.argsort(-sales)                     # largest first
print("alphabetical:", sales.tolist())
print("sorted:      ", sales[order].tolist())
steps_down = int(np.sum(np.diff(sales) < 0))
print(f"in alphabetical order the bars go down {steps_down} times and up {len(sales) - 1 - steps_down} times")
print("top three:", [names[i] for i in order[:3]])

# Vertical bars across a 544-pixel plot area: is there room for the labels?
slot = 544 / len(names)                        # horizontal space per category
label_px = np.array([0.6 * 12 * len(n) for n in names])   # rule-of-thumb width of 12 px text
print(f"slot per bar {slot:.1f} px; labels need {label_px.min():.1f} to {label_px.max():.1f} px")
print(f"labels wider than their slot: {int((label_px > slot).sum())} of {len(names)}")
'''

_CODE_HISTOGRAMS = '''import numpy as np

rng = np.random.default_rng(4)
# Made-up waiting times (minutes): 200 short waits and 100 long ones
data = np.concatenate([rng.normal(10, 2, 200), rng.normal(18, 2, 100)])

def peaks(counts):
    """Bins that are higher than both neighbours (the edges count as zero)."""
    c = np.concatenate([[0], counts, [0]])
    return int(np.sum((c[1:-1] > c[:-2]) & (c[1:-1] > c[2:])))

for bins in (3, 6, 12, 24, 48):
    counts, edges = np.histogram(data, bins=bins)
    print(f"{bins:2d} bins of {edges[1] - edges[0]:5.2f} min: {peaks(counts):2d} peak(s), tallest bar {counts.max()}")
for rule in ("sturges", "fd"):
    print(f"{rule:7s} rule: {len(np.histogram_bin_edges(data, bins=rule)) - 1} bins")

# Two samples of different sizes: raw counts mislead, densities compare
small, large = rng.normal(10, 2, 100), rng.normal(10, 2, 1000)
edges = np.arange(0, 21, 1.0)
for name, sample in (("100 values", small), ("1000 values", large)):
    counts, _ = np.histogram(sample, edges)
    density, _ = np.histogram(sample, edges, density=True)
    print(f"{name:11s}: tallest count {counts.max():3d}, tallest density {density.max():.3f}")
'''

_CODE_BOX_PLOTS = '''import numpy as np

rng = np.random.default_rng(5)
one_peak = rng.normal(0, 1, 400)                                        # one group
two_peaks = np.concatenate([rng.normal(-0.68, 0.3, 200), rng.normal(0.68, 0.3, 200)])   # two groups

def box(values):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    inside = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
    return q1, med, q3, inside.min(), inside.max(), len(values) - len(inside)

for name, values in (("one peak", one_peak), ("two peaks", two_peaks)):
    q1, med, q3, lo, hi, n_out = box(values)
    near_median = np.mean(np.abs(values - med) < 0.25)
    print(f"{name:9s}: box [{q1:5.2f}, {q3:5.2f}], median {med:5.2f}, whiskers [{lo:5.2f}, {hi:5.2f}], "
          f"outliers {n_out}, share within 0.25 of the median {near_median:.0%}")
edges = np.linspace(-3, 3, 13)
for name, values in (("one peak", one_peak), ("two peaks", two_peaks)):
    print(f"{name:9s} histogram:", np.histogram(values, edges)[0])
'''

_CODE_SCATTER = '''import numpy as np

rng = np.random.default_rng(6)
# Made-up data: hours of practice and test score in two classes. Within each class
# more practice goes with a slightly LOWER score, but class B practises more and scores higher.
hours_a = rng.uniform(1, 5, 60);  score_a = 60 - 1.5 * hours_a + rng.normal(0, 3, 60)
hours_b = rng.uniform(5, 9, 60);  score_b = 80 - 1.5 * hours_b + rng.normal(0, 3, 60)
hours, score = np.concatenate([hours_a, hours_b]), np.concatenate([score_a, score_b])
r = lambda x, y: np.corrcoef(x, y)[0, 1]
print(f"all 120 students: r = {r(hours, score):+.2f}")
print(f"class A: r = {r(hours_a, score_a):+.2f}; class B: r = {r(hours_b, score_b):+.2f}")
slope_all = np.polyfit(hours, score, 1)[0]
slope_a, slope_b = np.polyfit(hours_a, score_a, 1)[0], np.polyfit(hours_b, score_b, 1)[0]
print(f"fitted slope, points per hour: all {slope_all:+.2f}, A {slope_a:+.2f}, B {slope_b:+.2f}")

# Overplotting: 5000 survey answers on two 1-to-5 scales
x, y = rng.integers(1, 6, 5000), rng.integers(1, 6, 5000)
cells, counts = np.unique(np.column_stack([x, y]), axis=0, return_counts=True)
print(f"5000 points land on {len(cells)} distinct positions; {counts.min()} to {counts.max()} points per position")
alpha = 0.1
print(f"with alpha {alpha}: a stack of {counts.min()} is {1 - (1 - alpha) ** counts.min():.4f} opaque, "
      f"a stack of {counts.max()} is {1 - (1 - alpha) ** counts.max():.4f}")
'''

_CODE_LINES = '''import numpy as np
import pandas as pd

# Made-up monthly sales (thousands); the shop was closed in April, May and June 2024,
# so those months have no rows at all in the table
months = pd.date_range("2024-01-01", periods=9, freq="MS")
table = pd.Series([31.0, 33.5, 32.0, 21.0, 24.5, 26.0], index=months.delete([3, 4, 5]))
print(f"rows in the table: {len(table)}; months in the period: {len(months)}")

complete = table.reindex(months)                 # the missing months come back as NaN
print("missing months:", [m.strftime("%b %Y") for m in complete.index[complete.isna()]])

# What a line drawn straight from March to July claims about the missing months
filled = complete.interpolate()
for month in complete.index[complete.isna()]:
    print(f"  the line would show {filled[month]:.1f} for {month:%b %Y}, a month with no data")

# Runs of consecutive observed months, i.e. the separate pieces of an honest line
observed = complete.notna().to_numpy()
starts = np.flatnonzero(observed & ~np.concatenate([[False], observed[:-1]]))
print(f"honest line: {len(starts)} pieces, starting at",
      [complete.index[i].strftime("%b") for i in starts])
'''

_CODE_COLOUR = '''def luminance(colour):
    """WCAG 2.1 relative luminance of a hex colour such as '#0072b2'."""
    def linear(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (linear(int(colour[i:i + 2], 16) / 255) for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def contrast(a, b):
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)

white = "#ffffff"
pairs = {"tab10 red / green": ("#d62728", "#2ca02c"),
         "Okabe-Ito vermillion / blue": ("#d55e00", "#0072b2"),
         "Okabe-Ito orange / blue": ("#e69f00", "#0072b2")}
for name, (a, b) in pairs.items():
    print(f"{name:28s}: L = {luminance(a):.3f} and {luminance(b):.3f}, contrast with each other {contrast(a, b):.2f}")

for colour in ("#0072b2", "#d55e00", "#e69f00", "#f0e442", "#767676", "#999999"):
    ratio = contrast(colour, white)
    verdict = "text OK" if ratio >= 4.5 else "marks OK" if ratio >= 3 else "too faint"
    print(f"{colour} on white: {ratio:5.2f} : 1  {verdict}")
'''

_CODE_LABELS = '''import numpy as np

def dodge(ys, min_gap=14.0, rounds=100):
    """Spread label positions (pixels) until neighbours are at least min_gap apart."""
    ys = np.asarray(ys, dtype=float).copy()
    order = np.argsort(ys)
    for _ in range(rounds):
        moved = False
        for a, b in zip(order[:-1], order[1:]):         # each pair of neighbours, top to bottom
            overlap = min_gap - (ys[b] - ys[a])
            if overlap > 1e-9:                          # too close: push both apart by half
                ys[a] -= overlap / 2
                ys[b] += overlap / 2
                moved = True
        if not moved:
            break
    return ys

# End points of four lines in a line chart, in pixels; three of them nearly coincide
names = ["North", "South", "East", "West"]
ends = np.array([120.0, 126.0, 131.0, 210.0])
labels = dodge(ends)
for name, before, after in zip(names, ends, labels):
    print(f"{name:5s}: line ends at y = {before:5.1f}, label at y = {after:5.1f}")
print(f"smallest gap: {np.diff(np.sort(ends)).min():.1f} px before, {np.diff(np.sort(labels)).min():.1f} px after")

title = "Sales in the North overtook the South after the 2023 price cut"
print(f"title: {len(title)} characters, about {0.6 * 15 * len(title):.0f} px at 15 px; a 640 px chart has 608 px inside 16 px margins")
'''

_CODE_HONEST = '''import numpy as np

def lie_factor(values, drawn):
    """Tufte's lie factor: the change shown in the graphic over the change in the data."""
    (v1, v2), (d1, d2) = values, drawn
    return ((d2 - d1) / d1) / ((v2 - v1) / v1)

# 1. A truncated bar chart: 82% and 86% satisfaction, axis starting at 80%
v = (82.0, 86.0)
print(f"bars from 0:  lie factor {lie_factor(v, v):.2f}")
print(f"bars from 80: lie factor {lie_factor(v, (v[0] - 80, v[1] - 80)):.2f}")

# 2. Bubbles for populations of 2 and 8 million
pop = np.array([2.0, 8.0])
for name, radius in (("radius ~ value", 10 * pop / pop.min()), ("area ~ value", 10 * np.sqrt(pop / pop.min()))):
    area = np.pi * radius ** 2
    print(f"{name:14s}: radii {np.round(radius, 1)}, lie factor {lie_factor(tuple(pop), tuple(area)):.2f}")

# 3. A selective period: a made-up monthly price index over five years (60 months).
#    Seed 8 was itself selected, from 40 seeds, to give a flat series with a strong late rise.
rng = np.random.default_rng(8)
index = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, 60)))
growth = index[6:] / index[:-6] - 1                   # the change over every 6-month window
best = int(np.argmax(growth))
print(f"whole five years: {index[-1] / index[0] - 1:+.1%}")
print(f"best 6-month window, months {best} to {best + 6}: {growth[best]:+.1%}")
print(f"6-month windows that rose: {np.mean(growth > 0):.0%}")
'''

SPEC = {
    "number": 11,
    "id": "data-visualization-fundamentals",
    "title": "Data Visualization Fundamentals",
    "level": "Fundamental",
    "track": "Visualization",
    "description": "A chart is an argument made of marks, colours and scales, and its design decides which comparisons a reader can make. This course covers chart choice, visual perception, colour, annotation and the boundary between emphasis and distortion.",
    "prerequisites": [
        "pandas Fundamentals or equivalent.",
        "Statistics Fundamentals or equivalent.",
        "Basic familiarity with reading common charts.",
    ],
    "prerequisite_courses": [
        "pandas-fundamentals",
        "statistics-fundamentals",
    ],
    "outcomes": [
        "Choose a chart form that matches the comparison a question asks for",
        "Set scales, axes and baselines that preserve proportional reading",
        "Design colour and annotation that stay legible and accessible",
        "Recognise visual choices that distort or overstate evidence",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Chart selection",
            "definition": "Chart selection matches the visual form to the question: comparison, distribution, relationship, composition or change over time.",
            "application": "A bar chart answers which category is largest, while a scatter plot answers whether two measurements move together.",
            "pitfall": "Using a pie chart for many small categories makes differences unreadable and angles hard to compare.",
            "objectives": [
                "Name the kind of question a chart must answer (comparison, distribution, relationship, composition or change over time) and pick a matching chart form.",
                "Explain, with the ranking of visual encodings, why bars on a common baseline are read more accurately than pie angles or circle areas.",
                "Decide when a table, a pie with few parts or a set of small multiples serves the reader better than a single bar or line chart.",
            ],
            "sections": [
                {
                    "title": "Start from the question",
                    "body": (
                        "A chart is chosen for a question, not for a dataset. The same table of sales can answer which region sold most, how sales are spread across shops, whether price and quantity move together, what share each product has, or how sales changed month by month, and each of those questions has a different best chart."
                        "\n\n"
                        "Most questions in everyday analysis fall into five families:"
                        "\n\n"
                        "- Comparison: which category is larger? A bar chart, sorted by value, on a zero baseline."
                        "\n"
                        "- Distribution: how are the values of one measurement spread out? A histogram, or box plots to compare several groups."
                        "\n"
                        "- Relationship: do two measurements move together? A scatter plot, one dot per observation."
                        "\n"
                        "- Composition: what share does each part have of a whole? A stacked bar, or a pie when there are only two or three parts."
                        "\n"
                        "- Change over time: how did a quantity evolve? A line chart with time on the horizontal axis."
                        "\n\n"
                        "Before drawing anything, write the question in one sentence and name the unit of observation, such as one shop, one month or one flower. If you cannot write the question, the chart will not answer it either. If you have two questions, you usually need two charts. Exercise 1 of the build notebook turns this table into a small function, choose_chart, that picks a form from the kinds of the variables."
                    ),
                },
                {
                    "title": "What the eye reads well",
                    "body": (
                        "Every chart encodes numbers in visual properties: position, length, angle, area or colour. These are not read equally well. In experiments published in 1984, William Cleveland and Robert McGill asked people to judge the ratio of two values shown in different ways. Judgements of position along a common scale were the most accurate, followed by length, then angle and slope, then area, with shading and colour intensity among the least accurate."
                        "\n\n"
                        "This ranking explains most chart advice. A bar chart shows each value as a position along the same axis, and as a length from the same baseline, the two best-read encodings. A pie chart shows each value as an angle and an area, so close values are hard to rank. A bubble chart relies on area, and a choropleth map on colour, so both are better at showing rough patterns than exact differences."
                        "\n\n"
                        "The ranking is a guide, not a law. A pie is a reasonable choice when the message is simply that one part is about half or a quarter of the whole, because readers know those angles well. A map is the right choice when location itself is the point. But when the reader must compare values precisely, use position on a common scale."
                    ),
                },
                {
                    "title": "When a different form is better",
                    "body": (
                        "Sometimes the best chart is no chart. A table beats a chart when the reader needs exact values, when there are only a few numbers, or when the numbers have different units. A sentence beats a chart when there is one number to report."
                        "\n\n"
                        "When there are many groups, one crowded chart is worse than several small ones. Small multiples repeat the same simple chart for each group, with the same axes, so the eye can compare their shapes: twelve regions as twelve small line charts are easier to read than twelve tangled lines in one."
                        "\n\n"
                        "Some decorations always cost accuracy. A three-dimensional bar or pie adds perspective, which makes nearer parts look bigger and hides the baseline. Shadows, gradients and pictures inside bars add nothing the reader can measure. Two lines with two different vertical axes can be made to cross wherever the designer chooses, because each axis can be stretched independently."
                        "\n\n"
                        "A practical test for any chart: cover the title, show it to a colleague and ask what it says. If their answer is not the question you wrote down, change the form before you polish the details."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: five shares as a pie and as bars",
                "body": (
                    "Five shops have 23 %, 21 %, 20 %, 19 % and 17 % of a chain's revenue, and the manager asks which shop is largest and how they rank. This is a comparison question."
                    "\n\n"
                    "As a pie, each share becomes an angle of 3.6° per percentage point: 82.8°, 75.6°, 72.0°, 68.4° and 61.2°. Neighbours in the ranking differ by 3.6° or 7.2°, and the slices start at different angles around the circle, so a reader must compare small angles in different orientations."
                    "\n\n"
                    "As bars on a common baseline, with the largest share drawn 400 pixels long, the bars are 400.0, 365.2, 347.8, 330.4 and 295.7 pixels long. Neighbours differ by 17.4 or 34.8 pixels, and every bar starts from the same line, so the ranking can be read by looking along the bar ends."
                    "\n\n"
                    "Both charts contain the same five numbers. The bar chart turns them into positions along one scale, the best-read encoding, while the pie turns them into angles. A pie would still be acceptable for a different question, such as whether the largest shop has about a quarter of the revenue, because readers know what a quarter of a circle looks like."
                ),
            },
            "code": {
                "title": "How big a difference looks in a pie and in a bar chart",
                "source": _CODE_SELECTION,
                "explanation": "With twelve shares, the pie's angles run from 9.0° to 64.8°. Shares D and E differ by 1 percentage point, which is 3.6° of pie but 22.2 pixels of bar when the largest bar is 400 pixels long; J and K differ by half a point, 1.8° against 11.1 pixels. Three of the twelve slices are narrower than 15°, too thin to label inside. The small dictionary at the end maps question types to chart forms, the same idea as choose_chart in the build notebook.",
            },
            "practice": [
                "In Exercise 1 of the build notebook, write choose_chart and use it on three questions from your own work. For each, write the question in one sentence and name the unit of observation.",
                "Redraw the five shop shares of the worked example as a sorted bar chart with bar_chart from Step 5 of the build notebook, and write a title that states which shop is largest.",
                "Find a pie chart with more than five slices in a report or news article. Rank the slices from the picture alone, then check your ranking against the numbers, if given.",
                "Take a chart with twelve lines from your own work or a report and sketch how it would look as small multiples with shared axes. Which comparison becomes easier, and which harder?",
            ],
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "Scales and axes",
            "definition": "A scale maps data values to visual positions, and its type, limits and baseline determine what differences look like.",
            "application": "Starting a bar chart's value axis at zero keeps bar length proportional to the value it encodes.",
            "pitfall": "Truncating the y-axis of a bar chart exaggerates small differences into apparent large ones.",
            "objectives": [
                "Map a data value to a pixel position with the linear scale formula, including the upside-down vertical range of a screen.",
                "Choose round tick values with the 1, 2, 2.5, 5, 10 rule and explain how it decides the axis limits.",
                "Decide when an axis must include zero, when it may start elsewhere, and when a logarithmic scale is the honest choice.",
            ],
            "sections": [
                {
                    "title": "The linear scale, step by step",
                    "body": (
                        "A scale has an input interval, the domain [d₀, d₁] in data units, and an output interval, the range [r₀, r₁] in pixels. A linear scale keeps proportions: it finds how far along the domain a value v lies, as a fraction from 0 to 1, and moves the same fraction along the range:"
                        "\n\n"
                        "    p = r₀ + (v − d₀) / (d₁ − d₀) × (r₁ − r₀)"
                        "\n\n"
                        "On a screen the vertical axis needs one twist. Pixel coordinates in SVG, and in most graphics systems, start at the top-left corner and grow downwards, so the bottom of a plot area has a larger y than its top. Writing the range from bottom to top, for example r₀ = 352 and r₁ = 48, makes larger values appear higher without any special case: r₁ − r₀ is simply negative."
                        "\n\n"
                        "Values outside the domain land outside the range; a scale does not clip. That is useful for drawing an annotation slightly beyond the data, and dangerous when a value is plotted off the visible chart without anyone noticing. Step 2 of the build notebook implements linear_scale and data_domain, which finds the domain from the data while ignoring missing values."
                    ),
                },
                {
                    "title": "Choosing limits and ticks",
                    "body": (
                        "Ticks at the data's exact minimum and maximum, such as 12, 18.6 and 25.2, are hard to read. Readers expect round values, so most plotting libraries choose a round step first and let the axis run from the last tick at or below the data to the first tick at or above it."
                        "\n\n"
                        "The usual rule allows at most n intervals, so the step must be at least the raw step (v_max − v_min) / n. Write the raw step as a number from 1 to 10 times a power of ten, and take the smallest of 1, 2, 2.5, 5 or 10 times that power that is at least as large:"
                        "\n\n"
                        "    step = min{ s × 10^k : s ∈ (1, 2, 2.5, 5, 10), s × 10^k ≥ raw step },   k = ⌊log₁₀(raw step)⌋"
                        "\n\n"
                        "Matplotlib's default tick locator uses exactly these multiples. In Step 3 of the build notebook, nice_ticks gives the same ticks as Matplotlib's MaxNLocator in all 2,000 random ranges whenever at least four intervals are allowed; with fewer, Matplotlib adds a rule that keeps at least two ticks inside the data."
                        "\n\n"
                        "Tick labels should show as many decimals as the step needs: steps of 0.25 need two (0.25, 0.50), steps of 2.5 need one, and steps of 500 none, preferably with a thousands separator. Too many ticks clutter the axis; five or six are usually enough."
                    ),
                },
                {
                    "title": "Zero, and logarithmic scales",
                    "body": (
                        "Whether the axis must include zero depends on how the values are drawn. A bar encodes its value by its length from the baseline, so a bar chart's axis must start at zero, or the lengths stop being proportional to the values. A line or a dot encodes its value by position, and the reader judges differences and slopes, so a line chart or a scatter plot may start its axis near the data, as long as the tick labels make the range clear."
                        "\n\n"
                        "A logarithmic scale places log₁₀(v) instead of v on a linear scale. Each factor of ten then takes the same distance, so equal ratios look like equal steps: going from 10 to 100 looks as large as going from 100 to 1,000. This is the honest choice for quantities that change by multiplication, such as incomes, populations or an epidemic's case counts, and it lets values that span several orders of magnitude share one axis."
                        "\n\n"
                        "Logarithmic scales have costs. Zero and negative values cannot be placed at all, many readers misread them as linear, and a straight line on a log axis means a constant growth rate, not constant growth. Label the ticks with the actual values (1, 10, 100, 1,000), not with exponents, and say in the axis title that the scale is logarithmic."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a scale, its ticks and a truncated axis",
                "body": (
                    "A plot area runs from y = 352 at the bottom to y = 48 at the top, and the data domain is 0 to 80. The value 30 lies 30/80 = 0.375 of the way along the domain, so"
                    "\n\n"
                    "    p = 352 + 0.375 × (48 − 352) = 352 − 114 = 238"
                    "\n\n"
                    "For data from 0 to 73 with at most five intervals, the raw step is 73 / 5 = 14.6. That is 1.46 × 10¹, so the step is 2 × 10¹ = 20 and the ticks are 0, 20, 40, 60 and 80; the axis ends at 80, the first tick at or above 73."
                    "\n\n"
                    "Now draw two bars for 62 and 70. On the axis from 0 to 80 they are 235.6 and 266.0 pixels long, a ratio of 1.129, which is 70/62. If the axis starts at 60 instead, the same bars are 30.4 and 152.0 pixels long, and the second looks five times as long as the first. The data changed by 12.9 %, the picture by 400 %: a lie factor of 31.0, a measure you will meet in the last lesson. Every pixel was computed correctly; the domain was the mistake."
                ),
            },
            "code": {
                "title": "Truncated axes and logarithmic positions",
                "source": _CODE_SCALES,
                "explanation": "In a 300-pixel plot, bars for 50 and 55 drawn from zero are 250 and 275 pixels long, a ratio of 1.10, the same as the data. With the axis starting at 48 they are 50 and 175 pixels, a ratio of 3.50. The second part places 1, 10, 100, 1,000 and 10,000 on a 400-pixel axis: on a linear scale 1 and 10 are only 0.4 pixels apart, while on a log scale every factor of ten takes 100 pixels.",
            },
            "practice": [
                "Compute by hand where the value 6.1 lands on a vertical axis with domain 0 to 8 and range 344 to 56, then check your answer with linear_scale in Step 2 of the build notebook.",
                "Work out by hand the nice ticks for data from −37 to −3 with at most five intervals, then run nice_ticks and tick_label from Step 3 to check the values and their labels.",
                "In the comparison cell of Step 3, replace the multiples 1, 2, 2.5, 5, 10 by 1, 2, 5, 10 in both nice_step and MaxNLocator. For how many of the 2,000 ranges does the step change, and do you find the new ticks easier or harder to read?",
                "Find a chart of a quantity that grows by multiplication, such as prices over decades, and decide whether it should use a logarithmic axis. Write the axis title you would use.",
            ],
            "build_step": 2,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Bars and comparisons",
            "definition": "Bar charts encode a categorical value by length along a common baseline, ordered by value or by a meaningful category order.",
            "application": "Sorting bars by their value makes the ranking legible, while an arbitrary alphabetical order hides the pattern.",
            "pitfall": "Cramming too many categories into one chart produces unreadable labels, and a table or filtered subset is clearer.",
            "objectives": [
                "Compute the position and size of every bar from a band scale and a value scale, including negative values that hang below a zero line.",
                "Order and orient a bar chart so that the ranking and the labels can be read without effort.",
                "Recognise when there are too many bars, or when bars hide information, and choose a table, a filtered subset or another chart instead.",
            ],
            "sections": [
                {
                    "title": "Anatomy of a bar chart",
                    "body": (
                        "A bar chart needs two scales. Along the category axis, a band scale divides the available width into equal slots, one per category, and each bar fills the middle of its slot, leaving a gap. With a pixel range [r₀, r₁], n categories and a padding fraction, the slot is s = (r₁ − r₀) / n wide, the bar w = s × (1 − padding), and bar i (from 0) starts at"
                        "\n\n"
                        "    x_i = r₀ + i × s + (s − w) / 2"
                        "\n\n"
                        "Along the value axis, an ordinary linear scale gives two pixel positions for each bar: one for the baseline, normally zero, and one for the value. An SVG rectangle is described by its top-left corner and a positive height, so the top of a bar is the smaller of the two y positions and its height is their distance. A positive bar rises from the zero line; a negative one hangs below it, and the zero line itself should be drawn darker than the gridlines so that the reader sees where bars start."
                        "\n\n"
                        "Step 5 of the build notebook implements band_scale and bar_rects with exactly these formulas. Because every bar shares the baseline, the reader compares lengths directly, and because the axis starts at zero, those lengths are proportional to the values."
                    ),
                },
                {
                    "title": "Order, orientation and labels",
                    "body": (
                        "The order of the bars is a design decision. When the categories have no natural order, such as products, countries or species, sort the bars by value, usually from largest to smallest, so the ranking can be read from left to right or top to bottom. When the categories do have an order, such as age groups, months, education levels or survey answers from 'disagree' to 'agree', keep that order: sorting would destroy information the reader expects."
                        "\n\n"
                        "Long category names do not fit under vertical bars. Rotating them makes them hard to read; turning the chart so that bars run horizontally gives every label a full line of space, and a long list reads naturally from top to bottom."
                        "\n\n"
                        "Writing each value at the end of its bar, a direct label, lets the reader read exact numbers without tracing a gridline, and often makes gridlines unnecessary. If one bar is the point of the chart, give it a stronger colour and the others a neutral grey, instead of colouring every bar differently: different colours suggest that the colours mean something."
                    ),
                },
                {
                    "title": "When bars are the wrong tool",
                    "body": (
                        "A bar chart with dozens of categories is hard to read: the bars become thin, the labels collide and the eye cannot hold the ranking. Common remedies are to show the top ten and combine the rest into 'other', to split the categories into meaningful groups, or to give the full list as a sorted table."
                        "\n\n"
                        "Bars also hide information when each one summarises many observations. A bar showing the mean of a group says nothing about how many observations it rests on or how spread out they are. Two groups with the same mean can have very different spreads, and a bar of the mean of three people looks as solid as a bar of the mean of three thousand. Add the count to the label, add an interval for the uncertainty, or show the distribution with box plots or the points themselves."
                        "\n\n"
                        "Stacked bars carry their own trap: only the bottom segment starts from the common baseline, so the other segments are hard to compare across bars. If the comparison between segments matters, put the segments side by side or draw one chart per segment."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: four bars, one of them negative",
                "body": (
                    "Four categories have the values 12, −5, 30 and 18, and the plot area runs from x = 72 to x = 616 and from y = 344 at the bottom to y = 56 at the top."
                    "\n\n"
                    "Band scale: the width 544 divided into 4 slots gives 136 pixels per slot; with padding 0.2 each bar is 108.8 pixels wide and starts 13.6 pixels into its slot, at x = 85.6, 221.6, 357.6 and 493.6."
                    "\n\n"
                    "Value scale: the data run from −5 to 30, so the nice ticks are −10, 0, 10, 20, 30 and the domain is −10 to 30. Zero lands at y = 344 − (10/40) × 288 = 272. The bar for 12 has its top at y = 185.6 and a height of 86.4; the bar for 30 reaches y = 56 with a height of 216; the bar for 18 has its top at 142.4 and a height of 129.6. The bar for −5 starts at the zero line, so its top is 272, and it hangs down to y = 308, a height of 36."
                    "\n\n"
                    "Check the proportions: 86.4 / 12 = 36 / 5 = 216 / 30 = 129.6 / 18 = 7.2 pixels per unit for every bar. That constant is what makes the lengths honest."
                ),
            },
            "code": {
                "title": "Sorting bars and checking whether labels fit",
                "source": _CODE_BARS,
                "explanation": "In alphabetical order the twelve made-up sales figures go down 6 times and up 5 times from one bar to the next, so the reader has to hunt for the ranking; sorted, they fall steadily from 71 to 12, and the top three, Phones, Books and Games, are the first three bars. With twelve vertical bars in a 544-pixel plot area each slot is 45.3 pixels wide, but the labels need 28.8 to 115.2 pixels, and 4 of the 12 do not fit: a case for horizontal bars.",
            },
            "practice": [
                "In Step 5 of the build notebook, call band_scale(4, (72, 616)) and bar_rects([12, -5, 30, 18], ...) with the domain (−10, 30) and check every number in the worked example.",
                "Change the padding in band_scale from 0.2 to 0.5 and redraw the iris bar chart of Step 5. Which padding makes the comparison easier, and why does the padding not change any bar's height?",
                "Modify bar_chart in Step 5 so that it draws horizontal bars: swap the roles of the band scale and the value scale. Draw the twelve made-up sales figures of the code example, sorted, with their full names.",
                "Take a bar chart of group means from your own work and add the number of observations and the standard deviation to each label. Does any comparison change once those numbers are visible?",
            ],
            "build_step": 5,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Histograms",
            "definition": "A histogram counts observations in contiguous bins, and bin width controls the apparent shape of the distribution.",
            "application": "Trying several bin widths before describing a distribution avoids reporting a pattern created by one arbitrary choice.",
            "pitfall": "Comparing histograms with different bin widths or sample sizes as if their bar heights were directly comparable is misleading.",
            "objectives": [
                "Count values into bins with the half-open convention that NumPy uses, and draw the bins as touching bars.",
                "Choose a bin width by trying several, and compare it with Sturges' rule and the Freedman–Diaconis rule.",
                "Compare distributions of different sample sizes fairly by using the same bins and densities instead of raw counts.",
            ],
            "sections": [
                {
                    "title": "From values to bins",
                    "body": (
                        "A histogram summarises one numeric variable. Cut the number line into adjacent bins with edges e₀ < e₁ < … < e_m, count the values in each bin, and draw each count as a bar whose width is the bin. The bars touch, because the number line has no gaps between bins."
                        "\n\n"
                        "Every value must land in exactly one bin, so the edges need a rule. The common convention, used by NumPy, makes each bin half-open, holding values with e_i ≤ v < e_(i+1), except the last bin, which also includes its right edge so that the maximum is counted. Values outside the outer edges are not counted at all, which is why a histogram should normally span the whole range of the data."
                        "\n\n"
                        "With equal bin widths, the height of a bar is proportional to the number of values in it. With unequal widths that is no longer true: a bin twice as wide collects about twice as many values for the same density. The fix is to plot the density instead of the count:"
                        "\n\n"
                        "    density_i = count_i / (n × width_i)"
                        "\n\n"
                        "Then the area of each bar is the proportion of the data in that bin, and the areas add up to 1. Step 6 of the build notebook implements histogram_counts and checks it against np.histogram."
                    ),
                },
                {
                    "title": "Choosing the bin width",
                    "body": (
                        "The bin width changes the picture more than any other choice. Very wide bins average away real structure, such as a second group of values; very narrow bins show random noise as a ragged row of spikes. There is no single correct width, so the honest practice is to try several and report a feature only if it survives a range of reasonable choices."
                        "\n\n"
                        "Two rules of thumb give a starting point, and NumPy implements both in np.histogram_bin_edges:"
                        "\n\n"
                        "- Sturges' rule uses about log₂ n + 1 bins, so 150 values get 9 bins and 1,000 values about 11. It depends only on the number of values, and it tends to use too few bins for large or irregular data."
                        "\n"
                        "- The Freedman–Diaconis rule sets the width to 2 × IQR / n^(1/3), where IQR is the interquartile range. It adapts to the spread of the middle half of the data and is little affected by outliers."
                        "\n\n"
                        "The position of the edges also matters. Shifting every edge by half a bin width, with the width unchanged, can move values between neighbouring bins and change the apparent shape, especially when the data are rounded, such as ages in whole years. Choose edges at round numbers that the reader can interpret, and make sure that rounded values do not all sit exactly on edges."
                    ),
                },
                {
                    "title": "Comparing histograms fairly",
                    "body": (
                        "Two histograms can only be compared bar by bar if they use the same bin edges. Different widths change both the shape and the bar heights, so a taller bar may mean nothing more than a wider bin."
                        "\n\n"
                        "Sample size changes the heights too. A group of 1,000 values has bars about ten times as tall as a group of 100 values with the same distribution. To compare shapes, divide by the number of values: plot proportions, or densities, so that both histograms have the same total area. Then say so on the axis, for example 'share of customers per 1-minute bin' instead of 'count'."
                        "\n\n"
                        "Small samples need extra caution. With 30 values, a bin with 4 values and a bin with 7 can easily swap places in another sample of the same size, so bumps in a small histogram are weak evidence. Showing the individual values as a strip of dots under the histogram, or reporting the number of values in the subtitle, helps the reader judge how much to trust each bump."
                        "\n\n"
                        "For several groups, place the histograms in a column with a shared horizontal axis, so that shifts in centre and spread line up vertically, rather than overlapping filled bars that hide each other."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: twelve waiting times, two bin widths",
                "body": (
                    "Twelve customers waited 3, 4, 7, 8, 9, 12, 13, 13, 14, 21, 22 and 24 minutes."
                    "\n\n"
                    "With bins 10 minutes wide, [0, 10), [10, 20) and [20, 30], the counts are 5, 4 and 3: a histogram that falls gently from left to right and suggests that long waits are simply rarer."
                    "\n\n"
                    "With bins 5 minutes wide, [0, 5), [5, 10), [10, 15), [15, 20) and [20, 25], the counts are 2, 3, 4, 0 and 3. Now the bin from 15 to 20 minutes is empty, and the three long waits stand apart as their own group: perhaps the customers who were sent to a second desk. The wide bins hid a gap that the narrow ones show."
                    "\n\n"
                    "The rules of thumb disagree here. Sturges' rule asks for log₂ 12 + 1 = 4.58, rounded up to 5 bins. The Freedman–Diaconis rule uses the interquartile range, which is 8 minutes, so the width is 2 × 8 / 12^(1/3) = 6.99 minutes, giving 4 bins over the range from 3 to 24. With only twelve values, neither result should be trusted alone; the honest report shows both widths and says that the gap rests on three observations."
                ),
            },
            "code": {
                "title": "One data set, five bin widths",
                "source": _CODE_HISTOGRAMS,
                "explanation": "The made-up waiting times come from two groups, 200 short and 100 long waits. With 3 bins the histogram has a single peak and hides the second group; with 6 or 12 bins both peaks appear; with 24 and 48 bins the number of peaks rises to 6 and 12, mostly noise. Sturges' rule suggests 10 bins and Freedman–Diaconis 9. For two samples of 100 and 1,000 values from the same distribution, the tallest counts are 25 and 199, but the densities are comparable: 0.250 and 0.199.",
            },
            "practice": [
                "In Step 6 of the build notebook, call histogram_counts on the twelve waiting times of the worked example with edges [0, 10, 20, 30] and [0, 5, 10, 15, 20, 25], and check the counts.",
                "Draw the iris petal lengths with histogram_chart from Step 6 using 6, 9 and 15 bins. At which widths can you see the gap between 1.9 and 3.0 cm?",
                "Shift the edges of the 25-bin petal-length histogram of Step 6 by half a bin width and redraw it. Which bars change, and does the gap survive?",
                "Write a function that turns the counts from histogram_counts into densities, count / (n × width), and check that the areas of the bars add up to 1.",
            ],
            "build_step": 6,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Box plots",
            "definition": "A box plot shows the median, quartiles, whiskers and flagged points for a distribution or across groups.",
            "application": "Side-by-side box plots compare the centre and spread of a measurement across categories compactly.",
            "pitfall": "Reading a box plot as a density plot hides multimodality, which can matter more than the median.",
            "objectives": [
                "Compute the quartiles, the whisker ends and the outliers of a box plot by hand and with box_summary, using Tukey's 1.5 × IQR rule.",
                "Compare the centre and spread of a measurement across groups with side-by-side box plots on a common axis.",
                "Recognise that a box plot cannot show two peaks, gaps or sample size, and pair it with a histogram or the points themselves.",
            ],
            "sections": [
                {
                    "title": "Five numbers and the outliers",
                    "body": (
                        "A box plot summarises a distribution with a few numbers. Sort the values and find the quartiles: Q₁, below which a quarter of the values lie, the median, and Q₃, below which three quarters lie. NumPy's default, which Matplotlib also uses, interpolates linearly between neighbouring sorted values; other definitions exist and give slightly different quartiles for small samples."
                        "\n\n"
                        "The box runs from Q₁ to Q₃, so it holds the middle half of the data, and a line inside marks the median. Its height is the interquartile range, IQR = Q₃ − Q₁. The whiskers use fences at 1.5 times the IQR beyond the box:"
                        "\n\n"
                        "    low fence = Q₁ − 1.5 × IQR,   high fence = Q₃ + 1.5 × IQR"
                        "\n\n"
                        "Each whisker ends at the most extreme data value still inside its fence, never at the fence itself, and any value beyond the fences is drawn as an individual point. The factor 1.5 is a convention popularised by John Tukey. For data from a normal distribution, the fences sit about 2.7 standard deviations from the mean, so roughly 7 values in 1,000 are flagged even when nothing is wrong: a flagged point is a value to look at, not automatically an error."
                    ),
                },
                {
                    "title": "Comparing groups side by side",
                    "body": (
                        "The strength of the box plot is comparison. Several boxes on one shared value axis show at a glance which group has the higher median, which is more spread out, and which has unusual values. A dozen groups fit in one chart, where a dozen histograms would need a whole page."
                        "\n\n"
                        "A few choices make the comparison easier. Put the groups in a meaningful order: by median when the categories are unordered, or in their natural order when they have one. Use the same axis for every box, and let it cover all the whiskers and outliers. Write the number of observations under each group's name, because a box drawn from 8 values looks exactly as solid as one drawn from 8,000."
                        "\n\n"
                        "Read the shape from the positions of the parts. A median close to Q₁ with a long upper whisker indicates a right-skewed distribution, such as incomes or waiting times. Boxes that do not overlap suggest a clear difference in typical values, while heavily overlapping boxes show that many members of one group exceed many members of the other, even if the medians differ. A box plot does not test a difference; it shows it."
                    ),
                },
                {
                    "title": "What a box plot cannot show",
                    "body": (
                        "Five numbers cannot describe every distribution. A box plot hides three things that often matter."
                        "\n\n"
                        "- Several peaks. Two groups mixed together produce a wide box with the median between them, where few values actually lie."
                        "\n"
                        "- Gaps. In the iris data, no flower has a petal length between 1.9 and 3.0 cm, yet the box plot of all 150 flowers runs smoothly from 1.6 to 5.1 cm, with whiskers from 1.0 to 6.9 cm and no outliers, as Step 6 of the build notebook shows next to a histogram that makes the gap obvious."
                        "\n"
                        "- Sample size and clustering. Rounded data, such as ratings from 1 to 5, give boxes that jump between a few values, and nothing in the box shows how many points it summarises."
                        "\n\n"
                        "The remedies are to show more. Draw the individual points over the box when there are fewer than a few hundred, spreading them sideways a little (jitter) so that they do not overlap. Use a histogram or a violin plot, which mirrors a smoothed density on both sides, when the shape matters. Always look at the distribution once before choosing to summarise it with five numbers."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a box plot by hand",
                "body": (
                    "Eleven delivery times, in days, sorted: 2, 4, 4, 5, 6, 7, 8, 9, 10, 12 and 25."
                    "\n\n"
                    "With linear interpolation, the p-th quantile sits at position p × (n − 1) in the sorted list, counting from 0. For n = 11 the median is at position 5, the value 7. Q₁ is at position 2.5, halfway between 4 and 5, so Q₁ = 4.5; Q₃ is at position 7.5, halfway between 9 and 10, so Q₃ = 9.5. The IQR is 9.5 − 4.5 = 5."
                    "\n\n"
                    "The fences are 4.5 − 1.5 × 5 = −3 and 9.5 + 1.5 × 5 = 17. Every value is above −3, so the lower whisker ends at the smallest value, 2. The largest value at or below 17 is 12, so the upper whisker ends at 12, not at 17. The value 25 is beyond the fence and is drawn as an outlier."
                    "\n\n"
                    "Notice what the single long delivery does. The mean of the eleven values is 8.36 days, pulled up by the 25, while the median stays at 7. The box plot shows both the typical delivery and the exception, which is why it is a good first summary of skewed data."
                ),
            },
            "code": {
                "title": "Two different distributions, almost the same box",
                "source": _CODE_BOX_PLOTS,
                "explanation": "The one-peak data have a box from −0.70 to 0.62 with median −0.07; the two-peak data, a made-up mixture of two groups, have a box from −0.65 to 0.71 with median −0.08. The boxes look alike; only the whiskers differ, −2.61 to 2.43 against −1.67 to 1.61. Yet 20 % of the one-peak values lie within 0.25 of the median against only 8 % of the two-peak values, and the histograms show it: one central peak of 86, against two peaks of 111 with a dip to 61 and 55 between them.",
            },
            "practice": [
                "In Step 6 of the build notebook, call box_summary on the eleven delivery times of the worked example and check the quartiles, whiskers and outlier.",
                "Use box_summary on the sepal length of each iris species and on all 150 flowers together. Does the pooled box hide anything, as it did for petal length? Check with histogram_counts.",
                "Change whis from 1.5 to 3.0 in box_summary for the made-up values in the comparison cell of Step 6. How many outliers remain, and which would you investigate?",
                "Add the number of flowers under each species name in box_plot_chart from Step 6. Then write one sentence that a reader could get from the box plots and one they could not.",
            ],
            "build_step": 6,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Scatter plots",
            "definition": "A scatter plot places each observation at coordinates given by two variables, revealing association, clusters and outliers.",
            "application": "Adding a fitted trend or a group colour to a scatter plot separates a real relationship from a mixture of populations.",
            "pitfall": "Overplotting thousands of identical points hides density, which transparency, jitter or hexbin binning can fix.",
            "objectives": [
                "Describe the direction, form, strength, clusters and outliers visible in a scatter plot, and say what a correlation coefficient does not capture.",
                "Use colour by group and a trend per group to tell a real relationship from a mixture of populations, as in Simpson's paradox.",
                "Measure overplotting with the number of distinct positions and the stacked-opacity formula, and choose between transparency, jitter and binning.",
            ],
            "sections": [
                {
                    "title": "Reading a scatter plot",
                    "body": (
                        "A scatter plot gives each observation one dot, placed by two measurements: one on the horizontal axis, usually the one you think of as the explanation, and one on the vertical axis. Because every observation is visible, the plot shows things no summary number can."
                        "\n\n"
                        "Read it in a fixed order:"
                        "\n\n"
                        "1. Direction: do larger x values go with larger y values (positive), smaller ones (negative), or neither?"
                        "\n"
                        "2. Form: do the dots follow a straight line, a curve, or a threshold?"
                        "\n"
                        "3. Strength: how tightly do they cluster around that form?"
                        "\n"
                        "4. Groups and outliers: are there separate clouds, or single dots far from the rest?"
                        "\n\n"
                        "The correlation coefficient r summarises only direction and strength, and only for a straight-line pattern. A perfect curve can have r near 0, and a single extreme point can create or destroy a large r. That is why the plot comes first and r second."
                        "\n\n"
                        "Unlike a bar chart, a scatter plot encodes values by position, not by length, so its axes do not need to start at zero. Choose limits that show the cloud of dots clearly, with nice ticks, and keep the aspect ratio moderate: stretching one axis makes the same relationship look steeper or flatter."
                    ),
                },
                {
                    "title": "Groups, trends and mixtures",
                    "body": (
                        "A cloud of dots may mix several populations, and the overall pattern can then differ from the pattern inside every group. This reversal is known as Simpson's paradox. The iris data contain a real case: across all 150 flowers, sepal length and sepal width have a correlation of −0.118, a slight negative association, yet within each species the correlation is positive, 0.743 for setosa, 0.526 for versicolor and 0.457 for virginica. The overall pattern mostly reflects differences between the species, not the relationship inside any of them."
                        "\n\n"
                        "Colouring the dots by group makes such a mixture visible. A trend line drawn separately for each group, for example a least-squares line, shows the within-group relationship, and a single line through all the dots shows the overall one. Which line answers the question depends on the question: a comparison of species needs the first, a prediction for an unlabelled flower may need the second."
                        "\n\n"
                        "Two cautions apply to trend lines. A line is a summary of the data shown, so it should not be extended far beyond them; nothing guarantees the relationship continues. And a trend in observational data does not show that one variable causes the other; a third variable, such as species here, may drive both."
                    ),
                },
                {
                    "title": "Overplotting and its remedies",
                    "body": (
                        "When observations share the same or nearly the same position, their dots cover each other: overplotting. It hides how many observations there are and where they concentrate, and it is common whenever values are rounded or the data are large. The 150 iris flowers sit at only 102 distinct petal positions, because the measurements were recorded to the nearest millimetre."
                        "\n\n"
                        "Four remedies, in rising order of effort:"
                        "\n\n"
                        "- Smaller dots with an outline, so that neighbours separate."
                        "\n"
                        "- Transparency, so that places where dots stack look darker."
                        "\n"
                        "- Jitter, a small random shift of each dot, which separates identical positions. Say in the caption that you added it, and keep it smaller than the rounding of the data."
                        "\n"
                        "- Binning: count the dots in a grid of squares or hexagons and colour each cell by its count. This scales to millions of points and shows density directly, at the price of hiding individual observations."
                        "\n\n"
                        "Transparency has a limit worth computing. A dot of opacity α lets through 1 − α of what is behind it, so k stacked dots have opacity"
                        "\n\n"
                        "    opacity(k) = 1 − (1 − α)^k"
                        "\n\n"
                        "which approaches 1 quickly: with α = 0.2, stacks of 20 and of 50 dots are 0.988 and 1.000 opaque and look the same. Step 8 of the build notebook implements stacked_opacity and density_grid and applies both to the iris petals."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: iris sepals and a mixture of species",
                "body": (
                    "Plot sepal width against sepal length for all 150 iris flowers in one colour. The cloud slopes slightly downwards, and the correlation is r = −0.118: longer sepals seem to go with slightly narrower ones."
                    "\n\n"
                    "Now colour the dots by species. Setosa flowers form a separate cloud of short, wide sepals; versicolor and virginica overlap each other, at longer and narrower sepals. Inside each species the dots slope upwards, and the correlations within the species are 0.743 for setosa, 0.526 for versicolor and 0.457 for virginica. Within every species, longer sepals go with wider sepals. The weak negative overall correlation came from the differences between the species, not from the relationship inside any of them."
                    "\n\n"
                    "Petal measurements show the opposite caution. Across all flowers, petal length and width have r = 0.963, a very strong association. Within the species the correlations are only 0.332 for setosa, 0.787 for versicolor and 0.322 for virginica. Much of the overall strength comes from the species being far apart. Both numbers are correct; the coloured scatter plot shows which one answers your question."
                ),
            },
            "code": {
                "title": "A trend that reverses inside groups, and points that stack",
                "source": _CODE_SCATTER,
                "explanation": "In the made-up data, practice hours and test scores correlate at r = +0.67 across all 120 students, but at −0.44 and −0.57 inside the two classes; the fitted slopes are +2.32 points per hour overall and −1.22 and −1.75 inside the classes. The second part puts 5,000 answers on two 1-to-5 scales: they land on only 25 positions, with 183 to 221 answers each, and with α = 0.1 every stack is opaque to four decimal places, so transparency cannot show the differences.",
            },
            "practice": [
                "In Step 8 of the build notebook, use stacked_opacity to find how many dots of opacity 0.5 make a spot 99 % opaque, then check the answer with the formula.",
                "Draw the iris sepal length against sepal width with scatter_chart from Step 8, coloured by species. Write a title that states the within-species relationship.",
                "Use density_grid from Step 8 on the iris sepal measurements with cells of 0.5 by 0.2 cm. Which cell is fullest, and how many distinct positions hide behind its dots?",
                "Add jitter of at most 0.03 cm to the iris petal measurements with a seeded generator, redraw the scatter plot, and say in one sentence what the jitter changed and what it must not be used for.",
            ],
            "build_step": 8,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "Line charts over time",
            "definition": "A line chart connects ordered observations to show change over time and suits a continuous time axis.",
            "application": "Plotting a monthly series with a clear time axis exposes trend, seasonality and level shifts.",
            "pitfall": "Connecting points across missing periods draws a straight line through a gap and invents continuity the data do not have.",
            "objectives": [
                "Place observations on a time axis by their dates, with ticks at meaningful calendar points, and write a line as SVG path data.",
                "Keep missing periods visible by restoring absent rows as missing values and splitting the line into segments.",
                "Read trend, seasonality and level shifts from a line chart, and avoid aspect ratios and axis choices that exaggerate them.",
            ],
            "sections": [
                {
                    "title": "Time on the horizontal axis",
                    "body": (
                        "A line chart joins observations in time order, so the eye follows the path from left to right. That only works if the horizontal axis is a real time scale: equal intervals of time must take equal distances. If observations are irregular, such as measurements on 1, 2, 9 and 30 March, they must be placed by their dates, not one row per step, or a week will look as long as a day."
                        "\n\n"
                        "Ticks on a time axis should sit at points the reader recognises, such as the start of each month, quarter or year, and be labelled with dates rather than row numbers. When there are few observations, mark each one with a small dot as well as the line, so the reader can see where data exist and where the line is only connecting them."
                        "\n\n"
                        "In SVG, a line through many points is one path element. Its d attribute lists drawing commands: M x,y moves the pen to a point without drawing, and L x,y draws a straight segment from the current point. A series of three points becomes"
                        "\n\n"
                        "    M72,200 L180.8,192.8 L289.6,182"
                        "\n\n"
                        "Step 7 of the build notebook writes this string with path_data, after the series has been cut into segments where values are missing."
                    ),
                },
                {
                    "title": "Gaps and missing periods",
                    "body": (
                        "A line between two observations claims that the values in between lay roughly on that line. When periods are missing, because a shop was closed, a sensor failed or a survey was not run, a line straight across the gap invents data. The honest choice is to lift the pen: end the line before the gap and start a new one after it with another M command."
                        "\n\n"
                        "Missing data arrive in two forms, and only one of them is visible to the plotting code:"
                        "\n\n"
                        "- A row with a missing value, stored as NaN. Most plotting libraries, Matplotlib included, break the line at a NaN, and the build's line_segments does the same."
                        "\n"
                        "- A row that is not there at all. The code sees two neighbouring rows and joins them, with no warning. This is the common case after filtering a table."
                        "\n\n"
                        "The defence is to rebuild the complete calendar before drawing: list every period that should exist, and insert a missing value for each one without a row. In pandas this is a reindex against a complete date range; in the build notebook it is Exercise 3, complete_series. A segment that ends up with a single observation draws nothing as a line, which is one more reason to draw dots."
                    ),
                },
                {
                    "title": "Trend, seasonality and level shifts",
                    "body": (
                        "Readers look for three patterns in a time series. A trend is a gradual rise or fall over the whole period. Seasonality is a pattern that repeats with the calendar, such as a summer peak every July or a weekly dip on Sundays. A level shift is a sudden jump that stays, such as after a price change or a new way of counting."
                        "\n\n"
                        "Several design choices change how strong these patterns look. A line is read by its slope, so the shape of the chart matters: the same data drawn in a wide, flat chart look calmer, and in a tall, narrow chart more dramatic. A common rule of thumb is to choose an aspect ratio at which the important segments are tilted at roughly 45°. The vertical axis may start away from zero, because the reader judges changes rather than lengths, but the tick labels must make the range clear."
                        "\n\n"
                        "Seasonality can hide or fake a trend. Comparing a December with the previous July mixes the two; comparing each month with the same month a year earlier removes the season. Labelling a level shift with its cause, as an annotation at the date of the change, turns a puzzling jump into information."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a line with a two-month gap",
                "body": (
                    "Monthly sales, in thousands, are 40 in January, 42 in February and 45 in March, nothing is recorded for April and May, and June has 60. Place the six months across a plot area from x = 72 to x = 616, which puts consecutive months 108.8 pixels apart, and the values on a vertical axis from 0 to 80 with y = 344 at the bottom and y = 56 at the top."
                    "\n\n"
                    "The first three months land at (72, 200), (180.8, 192.8) and (289.6, 182), and June at (616, 128). Split at the missing months, the series has two segments, and the path data are"
                    "\n\n"
                    "    M72,200 L180.8,192.8 L289.6,182 M616,128"
                    "\n\n"
                    "The second M lifts the pen. June forms a segment with a single point, so the path draws nothing there: without a dot, the June observation would be invisible."
                    "\n\n"
                    "If the April and May rows had simply been deleted, the path would be M72,200 L180.8,192.8 L289.6,182 L616,128, one unbroken line. Read off that line, April would have sold 50 thousand and May 55 thousand, numbers that nobody measured. If the shop was closed in those months, the true figures were zero, and the invented line is wrong in a way that matters."
                ),
            },
            "code": {
                "title": "Finding missing months before drawing a line",
                "source": _CODE_LINES,
                "explanation": "The made-up table has 6 rows for a period of 9 months. Reindexing against the complete monthly calendar brings back April, May and June 2024 as missing values. A line drawn straight across them would show 29.2, 26.5 and 23.8 thousand for months in which the shop was closed. Counting runs of observed months shows that an honest line has 2 pieces, starting in January and in July.",
            },
            "practice": [
                "In Step 7 of the build notebook, call line_segments and path_data on the six months of the worked example, converted to pixels with linear_scale, and check the path string.",
                "Use complete_series from Exercise 3 of the build notebook on a list of months of your own with two separate gaps, convert the result with np.array(..., dtype=float), number the months 0, 1, 2, … for the x values, and count the segments that line_segments returns.",
                "Redraw the made-up museum series of Step 7 in a chart 640 pixels wide and 200 pixels tall, then 400 wide and 400 tall, by changing width and height in line_chart. Which version makes the reopening jump look larger?",
                "Take a monthly series from your own work and compare each month with the same month a year earlier. Does the trend you see change once the season is removed?",
            ],
            "build_step": 7,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Colour and accessibility",
            "definition": "Colour encodes categories or magnitude, and an accessible palette remains distinguishable for colour-blind viewers and in greyscale.",
            "application": "Sequential palettes suit ordered values, diverging palettes suit values around a meaningful midpoint, and qualitative palettes suit unordered categories.",
            "pitfall": "Using a red-green scale for categories excludes viewers with colour-vision deficiency and becomes unreadable in greyscale.",
            "objectives": [
                "Choose a sequential, diverging or qualitative palette to match ordered, centred or unordered data.",
                "Compute the WCAG relative luminance of a colour and the contrast ratio of two colours, and apply the 4.5 : 1 and 3 : 1 thresholds.",
                "Check a palette for colour-vision deficiency and greyscale printing, and add labels or shapes so that colour is never the only cue.",
            ],
            "sections": [
                {
                    "title": "Three kinds of palette",
                    "body": (
                        "Colour can encode two different things: which group an observation belongs to, or how large a value is. Each needs its own kind of palette."
                        "\n\n"
                        "- A qualitative palette gives unordered categories, such as species or regions, colours that differ clearly in hue and do not suggest an order. Beyond about eight categories the colours become hard to tell apart and hard to match to a legend; group the rest, or label the marks directly."
                        "\n"
                        "- A sequential palette encodes ordered values from low to high with a steady change in lightness, usually from light to dark. Lightness, not hue, is what readers rank reliably, so a palette that runs through the rainbow is a poor choice for ordered data: its bright yellow band in the middle looks like a peak that is not in the data."
                        "\n"
                        "- A diverging palette has a meaningful midpoint, such as zero change, 50 % or a target. Two sequential palettes in different hues meet at a light neutral colour at the midpoint, and both sides should darken at the same rate so that neither looks more important."
                        "\n\n"
                        "Choose the palette from the data, not from taste. A diverging palette on data without a meaningful midpoint invents a boundary; a qualitative palette on ordered data hides the order."
                    ),
                },
                {
                    "title": "Luminance and contrast, measured",
                    "body": (
                        "The Web Content Accessibility Guidelines, WCAG 2.1, describe a colour by its relative luminance L: the light it gives off, weighted by the eye's sensitivity to red, green and blue, from 0 for black to 1 for white. Each channel of a hex colour is divided by 255 to give c between 0 and 1, the screen's gamma curve is undone, and the channels are weighted by the eye's sensitivity:"
                        "\n\n"
                        "    c_lin = c / 12.92 if c ≤ 0.04045, otherwise ((c + 0.055) / 1.055)^2.4"
                        "\n"
                        "    L = 0.2126 × R_lin + 0.7152 × G_lin + 0.0722 × B_lin"
                        "\n\n"
                        "Green counts most and blue least. The contrast ratio of two colours, with L₁ the lighter, is"
                        "\n\n"
                        "    contrast = (L₁ + 0.05) / (L₂ + 0.05)"
                        "\n\n"
                        "which runs from 1 for identical colours to 21 for black on white. WCAG asks for at least 4.5 : 1 for normal text, 3 : 1 for large text, and 3 : 1 for graphical objects that are needed to understand the content, which in a chart means lines, dots, bars and their outlines."
                        "\n\n"
                        "These thresholds make a chart's text and marks readable for people with low vision and on poor screens. They say nothing about whether two series colours can be told apart from each other, which is the next question. Step 9 of the build notebook implements relative_luminance and contrast_ratio and checks two well-known palettes against white."
                    ),
                },
                {
                    "title": "Colour-vision deficiency and greyscale",
                    "body": (
                        "About one man in twelve and one woman in two hundred, among people of Northern European descent, has some form of colour-vision deficiency, most often a reduced ability to distinguish red from green. Discrimination between blue and yellow is usually preserved. The traffic-light palette of red, amber and green is therefore the worst common choice for categories."
                        "\n\n"
                        "Palettes such as the one proposed by Masataka Okabe and Kei Ito choose hues that stay distinguishable for the common deficiencies, mostly along the blue–orange direction. But hue is lost entirely in greyscale printing, and then only lightness remains. The two checks are different: Okabe–Ito's vermillion and blue have a contrast of only 1.34 with each other, so they print as similar greys, although most colour-blind viewers can tell them apart."
                        "\n\n"
                        "Three habits make a chart robust to both:"
                        "\n\n"
                        "- Vary lightness as well as hue, so that neighbouring categories differ in at least one channel the reader still sees."
                        "\n"
                        "- Never let colour be the only cue. WCAG states this as a success criterion: colour is not the only visual means of conveying information. Label lines directly, use different marker shapes, or order the legend like the data."
                        "\n"
                        "- Look at the chart in greyscale before publishing it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: is this blue readable on white?",
                "body": (
                    "Take the blue #0072b2. Its channels are 0x00 = 0, 0x72 = 114 and 0xb2 = 178, which divided by 255 give 0, 0.4471 and 0.6980. All three are above 0.04045 or exactly zero, so the gamma curve gives linear values 0, 0.1683 and 0.4452. The luminance is"
                    "\n\n"
                    "    L = 0.2126 × 0 + 0.7152 × 0.1683 + 0.0722 × 0.4452 = 0.1525"
                    "\n\n"
                    "White has L = 1, so the contrast of the blue on white is (1 + 0.05) / (0.1525 + 0.05) = 5.19. That passes 4.5 : 1, so the blue works even for small text, and easily passes 3 : 1 for lines and dots."
                    "\n\n"
                    "Now the orange #e69f00 from the same palette: its luminance is 0.4162, giving a contrast on white of only 2.25. A thin orange line or small orange dots on white are too faint, although an orange bar with a dark outline is fine. Between the orange and the blue the contrast is 2.30, so these two also stay distinct in greyscale, unlike the vermillion and the blue."
                    "\n\n"
                    "Notice how far luminance is from the channel numbers: the blue's green channel is 114 out of 255, almost half, yet its luminance is only 0.15."
                ),
            },
            "code": {
                "title": "Contrast between series colours and against white",
                "source": _CODE_COLOUR,
                "explanation": "Matplotlib's red and green, #d62728 and #2ca02c, have luminances 0.159 and 0.259 and a contrast of 1.48 with each other: very different hues, similar greys. Okabe–Ito's vermillion and blue reach only 1.34, while its orange and blue reach 2.30. Against white, the blue passes the 4.5 text threshold at 5.19, the vermillion passes 3 : 1 for marks at 3.87, while the orange (2.25) and the yellow (1.32) are too faint. The grey #767676 just passes 4.5 at 4.54; #999999 fails at 2.85.",
            },
            "practice": [
                "In Step 9 of the build notebook, compute by hand the luminance of the grey #777777 and its contrast on white, then check both with relative_luminance and contrast_ratio.",
                "Use sequential_palette from Exercise 2 of the build notebook to make five colours from #f7fbff to #08306b, and check with relative_luminance that the luminance falls at every step.",
                "Pick the three species colours for the scatter plot of Step 8 from Matplotlib's tab10 instead of Okabe–Ito, keeping only colours with at least 3 : 1 contrast on white. Which three would you choose, and how different are they from each other in lightness?",
                "Take a chart from your own work, convert it to greyscale in any image viewer, and list every piece of information that is lost. Fix each with a label, a marker shape or a lightness change.",
            ],
            "build_step": 9,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "Labelling and annotation",
            "definition": "Labels, titles, units and annotations give a chart the context needed to read values without returning to the source table.",
            "application": "Annotating the date of a policy change on a time series explains a level shift that the line alone cannot.",
            "pitfall": "A title that names the variables but not the finding leaves the reader to guess the point of the chart.",
            "objectives": [
                "Give a chart the text it needs: a title, a subtitle with the source and unit, axis titles with units, and readable tick labels.",
                "Place direct labels and annotations so that they stay inside the plot area and do not overlap, using a measured text width.",
                "Write a title that states the finding, and keep its claim within what the data support.",
            ],
            "sections": [
                {
                    "title": "The text a chart needs",
                    "body": (
                        "A chart should be readable on its own, without the paragraph around it, because charts are copied, forwarded and shown on slides. That requires a small set of text elements:"
                        "\n\n"
                        "- A title that says what the reader should see."
                        "\n"
                        "- A subtitle or caption that says what was measured, on whom or what, when, and where the data come from, including the number of observations."
                        "\n"
                        "- Axis titles that name the quantity and its unit, such as 'Visitors (thousands)' or 'Petal length (cm)'. A number without a unit cannot be interpreted."
                        "\n"
                        "- Tick labels with as many decimals as the step needs and thousands separators for large values: 25,000 rather than 25000, 0.25 rather than 0.250000."
                        "\n"
                        "- A note on anything unusual: a missing period, a change in how the data were collected, an axis that does not start at zero, a logarithmic scale."
                        "\n\n"
                        "Text that does not help the reader is clutter. Repeating the axis title in every tick label, a legend for a single series, and grid labels on both sides of the chart all compete for attention with the data. Text in a chart must also meet the same contrast as any text: a pale grey that looks elegant may fail the 4.5 : 1 that WCAG asks for normal text."
                    ),
                },
                {
                    "title": "Placing labels and annotations",
                    "body": (
                        "Labels placed next to the marks they describe, direct labels, are read faster than a legend, because the eye does not have to travel back and forth to match colours. Write a series' name at the end of its line, a value at the end of its bar, a city's name beside its dot."
                        "\n\n"
                        "An annotation points out one feature, such as the date of a policy change, with a few words near the point and, if needed, a thin leader line. Its position must keep it inside the chart. The rule in the build notebook's place_annotation is simple: start the text just to the right of the point, and if it would run past the right edge of the plot area, end it just to the left instead. To decide, you need the text's width. The exact width depends on the font, but a rule of thumb for sans-serif fonts is 0.6 times the font size per character, so a 21-character note at 12 pixels is about 151 pixels wide."
                        "\n\n"
                        "Labels must also not overlap each other. When several lines end close together, their labels can be spread apart vertically until neighbours are at least one line height apart, keeping each label as close as possible to its line, which is what the code example does."
                    ),
                },
                {
                    "title": "Titles that state the finding",
                    "body": (
                        "Compare two titles for the same chart: 'Monthly visitors, 2022–2024' and 'Visitors rose after the museum reopened'. The first describes the axes, which the reader can already see. The second tells the reader what to look for, and the chart then confirms it. For a chart meant to communicate a result, the second kind is the better choice."
                        "\n\n"
                        "A finding in the title is also a claim, and it must be supported by the chart and the data behind it:"
                        "\n\n"
                        "- Describe what the data show, not more. 'Sales rose after the price cut' reports a sequence in time; 'The price cut raised sales' claims a cause, which needs a design that rules out other explanations."
                        "\n"
                        "- Keep uncertainty visible. If the difference is within the noise, a title that announces it misleads, however accurate the bars."
                        "\n"
                        "- Keep the descriptive information in the subtitle, so that the reader can check the claim: what, who, when, unit, source."
                        "\n\n"
                        "For exploration, when you do not yet know the finding, a descriptive title is the honest one. Switch to a finding only once the analysis supports it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a note that would leave the chart",
                "body": (
                    "A chart is 640 pixels wide with a plot area from x = 72 to x = 616. A dashed line marks the month the museum closed at x = 560, and the note 'Closed for renovation' should sit beside it in a 12-pixel font."
                    "\n\n"
                    "The note has 21 characters, so its estimated width is 21 × 0.6 × 12 = 151.2 pixels. Started 6 pixels to the right of the line, at x = 566, it would end at 566 + 151.2 = 717.2, beyond the plot area's right edge at 616 and even beyond the picture at 640. So the note flips: it is anchored at its end, at x = 560 − 6 = 554, and runs leftwards to about 403. In SVG this is the attribute text-anchor=\"end\"."
                    "\n\n"
                    "The vertical position follows the same idea. A note 6 pixels above a point near the top of the plot area would collide with the subtitle, so the build's place_annotation never places a baseline above the top of the plot area plus 12 pixels."
                    "\n\n"
                    "The title gets the same check. 'Visitors rose after the museum reopened' has 39 characters; in a 15-pixel font it needs about 39 × 0.6 × 15 = 351 pixels, well within the 608 pixels between 16-pixel margins."
                ),
            },
            "code": {
                "title": "Spreading labels that would overlap",
                "source": _CODE_LABELS,
                "explanation": "Three of the four lines end within 11 pixels of each other, at y = 120, 126 and 131, so their labels would overlap; the closest pair is only 5.0 pixels apart. The dodge function pushes neighbours apart symmetrically until every gap is at least 14 pixels: the labels move to 111.7, 125.7 and 139.7, centred on the original group, while West at 210 does not move. The title check estimates 558 pixels for 62 characters at 15 pixels, which fits in 608.",
            },
            "practice": [
                "In Step 4 of the build notebook, call place_annotation for a point at x = 560 with the text 'Record' and with the text 'Record visitors in July 2024', and explain the two results.",
                "Use tick_label from Step 3 to label the ticks of an axis from 0 to 25,000 in steps of 5,000, and from 0 to 1 in steps of 0.25. Check that every label shows exactly as many decimals as its step needs.",
                "Rewrite the titles of the three bar charts in Step 5 of the build notebook so that each states its finding, and move the descriptive information into the subtitles.",
                "Add direct labels at the right-hand end of each line in a chart from your own work, and use the dodge idea of the code example if two labels collide.",
            ],
            "build_step": 4,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Misleading charts and honest reporting",
            "definition": "A chart is misleading when its design implies a comparison the data do not support, through truncated axes, area scaling or selective periods.",
            "application": "Reviewing axis limits, scales, sample sizes and omitted categories before publishing prevents accidental misrepresentation.",
            "pitfall": "Scaling a bubble's radius with the value while readers judge its area overstates large values by the square of the ratio.",
            "objectives": [
                "Compute Tufte's lie factor for a truncated bar chart and for circles scaled by radius, and size circles so that their area is proportional to the value.",
                "Recognise distortions of selection, such as cherry-picked periods, omitted categories and missing sample sizes, that no lie factor measures.",
                "Apply a short checklist of axis, scale, period, sample size, source and accessibility before publishing a chart.",
            ],
            "sections": [
                {
                    "title": "Distortions you can measure",
                    "body": (
                        "Edward Tufte proposed a measure of how much a graphic exaggerates, the lie factor. For two values v₁ and v₂ drawn with sizes d₁ and d₂, such as bar lengths or circle areas:"
                        "\n\n"
                        "    lie factor = ((d₂ − d₁) / d₁) / ((v₂ − v₁) / v₁)"
                        "\n\n"
                        "The numerator is the change the reader sees, the denominator the change in the data. An honest graphic has a lie factor of 1; Tufte suggested that values outside about 0.95 to 1.05 indicate a substantial distortion."
                        "\n\n"
                        "Three designs produce large lie factors again and again:"
                        "\n\n"
                        "- A bar axis that does not start at zero. The iris bar charts of Step 5 of the build notebook have a lie factor of 834.33 on an axis fitted to the data and 9.89 on an axis from 4.5 cm, as lie_factor in Step 10 computes."
                        "\n"
                        "- Circles, squares or pictures scaled by their width when readers compare their area. A true ratio r becomes an area ratio of r², so the larger value is overstated by a factor of r. The fix is a square-root scale for the radius, r = r_max × √(v / v_max), which is bubble_radius in Step 10."
                        "\n"
                        "- Three-dimensional effects, which add perspective so that nearer bars and slices look larger than they are."
                    ),
                },
                {
                    "title": "Distortions of selection",
                    "body": (
                        "Some of the most misleading charts have perfectly drawn marks. They mislead through what they include and leave out."
                        "\n\n"
                        "- A selective period. Almost any series contains a window that rises and one that falls. A chart that starts at a low point, or shows only the last six months, can turn a flat five years into a boom."
                        "\n"
                        "- Omitted categories. Showing the three best regions out of twelve, without saying so, turns an average company into a successful one."
                        "\n"
                        "- Totals where rates are needed. A map of total cases or total sales mostly shows where many people live. Divide by the population or the number of customers when the question is about risk or performance."
                        "\n"
                        "- Missing uncertainty. A difference between two survey percentages based on 40 people each may be well within sampling noise. Report the sample sizes, and an interval where possible."
                        "\n"
                        "- Inconsistent intervals. A time axis on which some ticks are a year apart and others a month apart, or histogram bins of different widths drawn as counts, distort the shape without any visible error."
                        "\n\n"
                        "No formula detects these. The defence is to ask what a sceptical reader would want to see next: the full period, the other categories, the denominators and the sample sizes."
                    ),
                },
                {
                    "title": "A checklist before publishing",
                    "body": (
                        "A short review catches most accidental distortions. Before a chart leaves your hands, check each point and fix what fails:"
                        "\n\n"
                        "1. Baseline: bars and areas start at zero; any other axis that does not start at zero says so clearly."
                        "\n"
                        "2. Scale: the scale type, linear or logarithmic, is stated, and the tick labels are round and readable."
                        "\n"
                        "3. Sizes: circle and symbol areas, not their widths, are proportional to the values."
                        "\n"
                        "4. Period and categories: the full available period is shown, or the choice of window is explained; omitted categories are named."
                        "\n"
                        "5. Denominators and uncertainty: rates are used where the question is about rates, and the sample sizes and intervals are given."
                        "\n"
                        "6. Gaps: missing periods are visible, not bridged by a line."
                        "\n"
                        "7. Text: the title states a finding the data support; the subtitle names what was measured, the unit and the source."
                        "\n"
                        "8. Accessibility: marks reach 3 : 1 contrast against the background, text 4.5 : 1, and colour is never the only cue."
                        "\n\n"
                        "Finally, compare the chart with the table it came from: pick two values, read them off the chart, and check that the picture tells the same story as the numbers. The integration section of the build notebook runs several of these checks in code."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: bubbles for two cities",
                "body": (
                    "Two cities have 2 and 8 million inhabitants, a ratio of 4, and a map shows each as a circle."
                    "\n\n"
                    "Scaled by radius, with 10 pixels for the smaller city, the larger one gets a radius of 40 pixels. The areas are π × 10² = 314.2 and π × 40² = 5,026.5 square pixels, a ratio of 16. Readers compare circles by area, so they see a city sixteen times as large, not four times: the true ratio r = 4 has become r² = 16, an overstatement by a factor of 4. As a lie factor, the picture shows an increase of 1,500 % for an increase of 300 % in the data, a lie factor of 5.00."
                    "\n\n"
                    "Scaled by area, the radius grows with the square root of the value. The larger city gets a radius of 10 × √4 = 20 pixels and an area of 1,256.6 square pixels, exactly 4 times the smaller circle's. The lie factor is 1.00."
                    "\n\n"
                    "The same mistake appears with icons and pictures: a coin drawn twice as wide is four times as large on the page, and a three-dimensional object drawn twice as wide looks up to eight times as large. Whatever the shape, make the area, not the width, proportional to the value."
                ),
            },
            "code": {
                "title": "Lie factors and a selective period",
                "source": _CODE_HONEST,
                "explanation": "Satisfaction of 82 % and 86 % drawn as bars from 80 % gives bars of 2 and 6 units, a lie factor of 41.00; from zero, 1.00. Circles for 2 and 8 million scaled by radius have a lie factor of 5.00, scaled by area 1.00. The made-up price index ends 2.1 % below where it started after five years, but its last six months, months 53 to 59, rose 13.4 %, and only 43 % of all six-month windows rose: the window chosen decides the story. The seed itself was picked from 40 to make this point, a selection of exactly the kind the lesson warns about.",
            },
            "practice": [
                "In Step 10 of the build notebook, use lie_factor on the bar lengths of the three iris bar charts from Step 5 for versicolor against virginica, and compare the results with the setosa comparison in the notebook.",
                "Use bubble_radius from Step 10 to size circles for the values 1, 2, 4 and 8 with a largest radius of 40 pixels, and check that the areas double from one circle to the next.",
                "In the code example, find the six-month window with the largest fall, and write two titles for the same index: one honest, one that a misleading report might use.",
                "Apply the eight-point checklist to a chart you published or presented recently. Which points did it fail, and what would you change?",
            ],
            "build_step": 10,
        },
    ],
    "references": [
        {"title": "Matplotlib documentation", "url": "https://matplotlib.org/stable/users/index.html"},
        {"title": "seaborn user guide and tutorial", "url": "https://seaborn.pydata.org/tutorial.html"},
        {"title": "Fundamentals of Data Visualization (free book)", "url": "https://clauswilke.com/dataviz/"},
        {"title": "Data Visualization: A Practical Introduction (free book)", "url": "https://socviz.co/"},
    ],
    "capstone": None,
    "notebook_title": "Visualizing data honestly",
    "from_scratch": {
        "title": "Build an SVG chart renderer",
        "summary": (
            "You build a small chart renderer in plain Python and NumPy that writes SVG, the text-based picture format every browser displays: linear scales, round tick values chosen with the same rule as Matplotlib's default locator, axes and annotations, bar charts on a zero baseline, the numbers behind histograms and box plots, line charts that keep their gaps, scatter plots with a measure of overplotting, the WCAG contrast check for colours, and the lie factor for distortion."
            "\n\n"
            "Writing each piece yourself shows why the rules of honest charts exist: you measure how far a truncated axis exaggerates, watch a line invent data across a gap, count the points hidden by overplotting and check whether a palette is readable, all with numbers. You need basic Python, a first look at NumPy arrays, and the lessons on scales, bars and colour."
        ),
        "notebook": {
            "path": "data-visualization-fundamentals/build_from_scratch.ipynb",
            "title": "Build it from scratch: an SVG chart renderer",
            "description": "A guided notebook in ten steps with 20 functions to write, each checked against a hidden reference: SVG elements, scales, nice ticks compared with Matplotlib's locator, axes and annotations, bars, histogram and box-plot numbers checked against NumPy and Matplotlib, lines with gaps, overplotting, WCAG contrast and the lie factor, ending with four finished charts of the iris data and a made-up time series, and three exercises.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "SVG as text",
                "goal": "Write one element of an SVG picture as a string, with numbers formatted and every label escaped, and prove that the result is well-formed XML.",
                "you_write": ["svg_element(tag, attributes, text=None)"],
                "check": "The label 'Sales & costs <2024>' is written as Sales &amp; costs &lt;2024&gt;; the escaped document parses with 2 elements inside the root, while the unescaped one fails with 'not well-formed (invalid token)'.",
            },
            {
                "title": "Linear scales: from data values to pixels",
                "goal": "Find the domain of the data, ignoring missing values and optionally including zero, and map values onto pixels with the linear scale formula, including the upside-down vertical range.",
                "you_write": ["data_domain(values, include_zero=False)", "linear_scale(values, domain, pixel_range)"],
                "check": "For the values 12, 30 and 45 on a 304-pixel axis, bars on the domain (0, 45) are 81.1, 202.7 and 304 pixels long, while on the data domain (12, 45) the shortest bar has length 0.",
            },
            {
                "title": "Nice tick values",
                "goal": "Choose a step of 1, 2, 2.5, 5 or 10 times a power of ten, list the ticks that cover the data, label them with the right number of decimals, and compare the ticks with Matplotlib's MaxNLocator.",
                "you_write": ["nice_step(vmin, vmax, max_intervals=5)", "nice_ticks(vmin, vmax, max_intervals=5)", "tick_label(value, step)"],
                "check": "Data from 0 to 7.3 get the ticks 0, 2, 4, 6, 8, and your ticks equal MaxNLocator's in all 2,000 random ranges for 4 to 9 intervals; with 3 intervals they agree in 1,843, because Matplotlib keeps at least two ticks inside the data.",
            },
            {
                "title": "Axes, titles and annotations",
                "goal": "Place the ticks that lie inside an axis's domain with their labels, and place a note beside a point so that it never leaves the plot area.",
                "you_write": ["tick_positions(ticks, domain, pixel_range)", "place_annotation(x, y, text, area, gap=6)"],
                "check": "On the domain 0 to 8 the ticks sit at y = 344, 272, 200, 128 and 56; the 151.2-pixel note 'Closed for renovation' for a point at x = 560 flips to end at x = 554.",
            },
            {
                "title": "Bar charts on a zero baseline",
                "goal": "Spread the categories with a band scale, compute each bar's rectangle from a baseline, including negative values, and see what the choice of axis start does to real data.",
                "you_write": ["band_scale(n, pixel_range, padding=0.2)", "bar_rects(values, bands, y_domain, y_pixels, baseline=0.0)"],
                "check": "The iris mean sepal lengths of 6.588, 5.936 and 5.006 cm give bars of 237.2, 213.7 and 180.2 pixels from zero, a longest-to-shortest ratio of 1.32 like the data, but a ratio of 264.67 on an axis fitted to the data and 4.13 on an axis from 4.5 cm.",
            },
            {
                "title": "Distributions: histograms and box plots",
                "goal": "Count values into bins with NumPy's edge convention and compute a box plot's quartiles, whiskers and outliers with the 1.5 × IQR rule, then check both against NumPy and Matplotlib.",
                "you_write": ["histogram_counts(values, edges)", "box_summary(values, whis=1.5)"],
                "check": "Your counts equal np.histogram on the 150 petal lengths (4 bins: 50, 11, 61, 28) and your summaries equal Matplotlib's boxplot_stats for all five groups; the pooled box runs from 1.60 to 5.10 cm although no flower has a petal between 1.9 and 3.0 cm.",
            },
            {
                "title": "Line charts that respect gaps",
                "goal": "Split a series into segments at missing values and write the SVG path data, lifting the pen between segments so that no line crosses a gap.",
                "you_write": ["line_segments(xs, ys)", "path_data(segments)"],
                "check": "The made-up museum series with three closed months is drawn as 2 segments; with the empty rows deleted it becomes 1 segment, and the line invents 15.18, 15.51 and 15.84 thousand visitors for the closed months.",
            },
            {
                "title": "Scatter plots and overplotting",
                "goal": "Compute how opaque stacked transparent dots become, count points in a grid of cells, and measure how many iris flowers hide behind each other.",
                "you_write": ["stacked_opacity(alpha, k)", "density_grid(x, y, x_edges, y_edges)"],
                "check": "With α = 0.2, stacks of 20 and 50 dots are 0.988 and 1.0 opaque; the 150 iris flowers sit at only 102 distinct petal positions, with up to 8 at one position, and your grid equals np.histogram2d.",
            },
            {
                "title": "Colour: luminance, contrast and palettes",
                "goal": "Implement the WCAG 2.1 relative luminance and contrast ratio, and check two well-known palettes and the chart's text colours against a white background.",
                "you_write": ["relative_luminance(colour)", "contrast_ratio(colour_a, colour_b)"],
                "check": "Black on white gives 21 and #777777 on white 4.48; 5 of the 8 Okabe–Ito colours and 6 of the 10 tab10 colours reach 3 : 1 on white, and tab10's red and green have a contrast of only 1.48 with each other.",
            },
            {
                "title": "Honest charts: measuring distortion",
                "goal": "Compute Tufte's lie factor for the bar charts of Step 5 and for circles, and size circles so that their area is proportional to the value.",
                "you_write": ["lie_factor(values, drawn)", "bubble_radius(values, max_value, max_radius)"],
                "check": "For setosa against virginica the three bar charts of Step 5 have lie factors of 1.00, 834.33 and 9.89; circles for 1 and 4 scaled by radius have a lie factor of 5.00, scaled by area 1.00.",
            },
        ],
        "outcome": "Four finished charts of the iris data and a made-up time series, each a valid SVG document of 27 to 183 elements built without a plotting library; your ticks match Matplotlib's MaxNLocator in all 2,000 test ranges at five intervals, your histogram and box-plot numbers match NumPy and Matplotlib on every data set tested, and the zero-baseline bar chart has a lie factor of 1.00 where an axis fitted to the data gives 834.33.",
    },
}
