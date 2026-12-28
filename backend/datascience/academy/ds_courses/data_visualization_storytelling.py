"""Course 19: Data Visualization Storytelling.

See ``datascience.academy.ml_courses`` for the detailed lesson format. The
code snippets below are shown in the lessons and executed by the tests, so
they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_NARRATIVE = '''import numpy as np

rng = np.random.default_rng(42)
days, deploy = 56, 28
orders = rng.poisson(4000, size=(2, days))   # row 0: deployed, row 1: untouched
p_fail = np.full((2, days), 0.008)
p_fail[0, deploy:] = 0.019                     # the deployed group gets worse
failed = rng.binomial(orders, p_fail)


def rate(group, period):
    return 100 * failed[group, period].sum() / orders[group, period].sum()


before, after = slice(0, deploy), slice(deploy, days)
context = rate(0, before)
evidence = rate(0, after) - rate(0, before)
control = rate(1, after) - rate(1, before)
extra = (rate(0, after) - rate(0, before)) / 100 * orders[0, after].mean()

print(f"1 Context:     baseline error rate {context:.2f} %")
print(f"2 Evidence:    deployed group changed by {evidence:+.3f} points,"
      f" untouched group by {control:+.3f}")
print(f"               difference in differences: {evidence - control:+.3f} points")
print(f"3 Implication: about {extra:.0f} extra failed checkouts a day")
'''

_CODE_DUAL_AXIS = '''import numpy as np

months = np.arange(1, 13)
revenue = np.array([40, 42, 43, 47, 50, 52, 55, 57, 60, 61, 64, 66.0])  # thousands
temperature = np.array([3, 4, 7, 10, 14, 17, 19, 19, 16, 12, 7, 4.0])  # degrees


def crossings(right_low, right_high, left=(35, 70)):
    # Positions as fractions of the plot height on each axis.
    a = (revenue - left[0]) / (left[1] - left[0])
    b = (temperature - right_low) / (right_high - right_low)
    above = b > a
    return [int(m) for m, x, y in zip(months[1:], above[:-1], above[1:]) if x != y]


for low, high in [(0, 20), (-10, 30), (2, 60), (-60, 25)]:
    print(f"right axis {low:4d} to {high:3d} degrees: lines cross before months"
          f" {crossings(low, high)}")
r = np.corrcoef(revenue, temperature)[0, 1]
print(f"correlation of the two series: {r:.2f} (unchanged by any axis choice)")
'''

_CODE_SMALL_MULTIPLES = '''import numpy as np

rng = np.random.default_rng(3)
days = np.arange(56)
weekend = days % 7 >= 5
groups = {
    "Inland A": 5000 * np.where(weekend, 0.75, 1.1),
    "Inland B": 3500 * np.where(weekend, 0.75, 1.1),
    "Coast A": 2600 * np.where(weekend, 1.45, 0.82),
    "Coast B": 900 * np.ones(days.size),
}
series = {k: rng.poisson(v) / 1000 for k, v in groups.items()}

low = min(s.min() for s in series.values())
high = max(s.max() for s in series.values())
pad = 0.05 * (high - low)
shared = (low - pad, high + pad)

print("group      free fill  shared fill  weekend/weekday")
for name, s in series.items():
    own_pad = 0.05 * np.ptp(s)
    free = np.ptp(s) / (np.ptp(s) + 2 * own_pad)
    fill = np.ptp(s) / (shared[1] - shared[0])
    ratio = s[weekend].mean() / s[~weekend].mean()
    print(f"{name:9s}  {free:9.3f}  {fill:11.3f}  {ratio:15.2f}")
'''

_CODE_ANNOTATION = '''def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def box(x, y, w, h, where, gap=4):
    dx = {"NE": gap, "NW": -gap - w, "SE": gap, "SW": -gap - w}[where]
    dy = {"NE": gap, "NW": gap, "SE": -gap - h, "SW": -gap - h}[where]
    return (x + dx, y + dy, x + dx + w, y + dy + h)


area = (0, 0, 400, 200)                                   # plot area, pixels
anchors = [(100, 120), (150, 125), (200, 110), (380, 60)]
sizes = [(120, 14), (90, 14), (110, 14), (70, 14)]

naive = [box(x, y, w, h, "NE") for (x, y), (w, h) in zip(anchors, sizes)]
clash = sum(overlap(a, b) for i, a in enumerate(naive) for b in naive[i + 1:])
print(f"all north-east: {clash} px^2 of overlapping text, "
      f"{sum(b[2] > area[2] for b in naive)} label off the right edge")

placed = []
for (x, y), (w, h) in zip(anchors, sizes):
    for where in ("NE", "NW", "SE", "SW"):
        b = box(x, y, w, h, where)
        inside = area[0] <= b[0] and b[2] <= area[2] and area[1] <= b[1] and b[3] <= area[3]
        if inside and all(overlap(b, other) == 0 for _, other in placed):
            placed.append((where, b))
            break
    else:
        placed.append((None, None))
print("greedy choices:", [where for where, _ in placed])
'''

_CODE_COLOUR = '''import colorsys
import numpy as np


def lightness(rgb):
    # CIELAB L* depends only on the relative luminance Y.
    rgb = np.asarray(rgb, float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = lin @ [0.2126, 0.7152, 0.0722]
    f = np.cbrt(y) if y > (6 / 29) ** 3 else y / (3 * (6 / 29) ** 2) + 4 / 29
    return 116 * f - 16


hues = np.linspace(0, 0.75, 9)                     # red through green to blue
rainbow = [lightness(colorsys.hsv_to_rgb(h, 1, 1)) for h in hues]
grey_ramp = [lightness([v, v, v]) for v in np.linspace(0.9, 0.2, 9)]

for name, values in (("rainbow", rainbow), ("grey ramp", grey_ramp)):
    steps = np.diff(values)
    turns = int(np.sum(np.diff(np.sign(steps)) != 0))
    print(f"{name:9s} L*: {np.round(values).astype(int)}")
    print(f"{'':9s} direction changes {turns}, largest step {np.abs(steps).max():.1f}")
'''

_CODE_UNCERTAINTY = '''import numpy as np
from scipy import stats

rng = np.random.default_rng(6)
sample = rng.normal(50, 8, 25)
n, mean, s = sample.size, sample.mean(), sample.std(ddof=1)
t = stats.t.ppf(0.975, n - 1)
bars = {"SD": s, "SE": s / np.sqrt(n), "95% CI": t * s / np.sqrt(n),
        "95% PI": t * s * np.sqrt(1 + 1 / n)}
for name, half in bars.items():
    print(f"{name:7s} {mean:.1f} ± {half:5.2f}   ({half / bars['SE']:.1f} x the SE bar)")

# How often does mean ± 1 SE contain the true mean of 50?
draws = rng.normal(50, 8, size=(5000, n))
m, se = draws.mean(axis=1), draws.std(axis=1, ddof=1) / np.sqrt(n)
print(f"mean ± 1 SE covers the true mean in {np.mean(np.abs(m - 50) <= se):.3f} of 5,000 samples")
print(f"mean ± 95% CI covers it in {np.mean(np.abs(m - 50) <= t * se):.3f}")
'''

_CODE_DASHBOARD = '''import numpy as np

rng = np.random.default_rng(7)
weeks, years = 52, 200
p_alarm = 2 * (1 - 0.97725)          # P(|z| > 2) for a normal metric, about 0.0455

for metrics in (3, 6, 20):
    # Metrics that never change: every alarm is a false alarm.
    z = rng.standard_normal((years, weeks, metrics))
    alarms = np.abs(z) > 2
    per_year = alarms.sum(axis=(1, 2)).mean()
    quiet = 1 - alarms.any(axis=2).mean()
    print(f"{metrics:2d} stable metrics: {per_year:5.1f} false alarms a year "
          f"(theory {metrics * weeks * p_alarm:4.1f}); quiet weeks {quiet:.0%} "
          f"(theory {(1 - p_alarm) ** metrics:.0%})")
'''

_CODE_ACCESSIBLE = '''import numpy as np


def luminance(colour):
    rgb = np.array([int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(lin @ [0.2126, 0.7152, 0.0722])


def contrast(a, b):
    hi, lo = sorted([luminance(a), luminance(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def lightness(colour):
    y = luminance(colour)
    return 116 * np.cbrt(y) - 16 if y > (6 / 29) ** 3 else 903.3 * y


pairs = {"red/green": ("#d62728", "#2ca02c"), "pure red/green": ("#ff0000", "#00ff00"),
         "orange/sky blue": ("#e69f00", "#56b4e9")}
for name, (a, b) in pairs.items():
    print(f"{name:16s} L* {lightness(a):5.1f} vs {lightness(b):5.1f}; contrast with "
          f"each other {contrast(a, b):.2f}; on white {contrast(a, '#ffffff'):.2f} "
          f"and {contrast(b, '#ffffff'):.2f}")
'''

_CODE_AXES = '''import numpy as np

rng = np.random.default_rng(10)
months = np.arange(24)
share = 94 + rng.normal(0, 0.6, 24)      # percent satisfied, no real trend
share[11:14] -= 2.5                      # a dip in months 11-13

full = np.polyfit(months, share, 1)[0]
window = months >= 13                    # the vendor's chart starts in the dip's last month
picked = np.polyfit(months[window], share[window], 1)[0]
print(f"trend over 24 months: {full:+.3f} points per month")
print(f"trend from month 13:  {picked:+.3f} points per month")

rise = share[23] - share[13]
for low in (0, 90):
    print(f"axis from {low:2d} %: the rise of {rise:.1f} points fills "
          f"{rise / (100 - low):.0%} of the axis height")
'''

_CODE_CRITIQUE = '''import math
from scipy import stats


def lower_bound(correct, readers, level=0.95):
    # Clopper-Pearson lower limit for the share of readers who read it right.
    if correct == 0:
        return 0.0
    return stats.beta.ppf((1 - level) / 2, correct, readers - correct + 1)


for correct, readers in [(1, 3), (3, 3), (9, 10), (20, 20)]:
    print(f"{correct:2d} of {readers:2d} readers right: the true share could be"
          f" as low as {lower_bound(correct, readers):.2f}")

# How many readers must all succeed before the lower limit passes 0.7?
n = math.ceil(math.log(0.025) / math.log(0.7))
print(f"all of {n} readers right gives a lower limit of {lower_bound(n, n):.3f}")
'''

SPEC = {
    "number": 19,
    "id": "data-visualization-storytelling",
    "title": "Data Visualization Storytelling",
    "level": "Intermediate",
    "track": "Visualization",
    "description": "Charts do not speak for themselves, so this course treats visualization as the craft of arranging evidence into an argument a specific audience can follow. You will choose encodings under real constraints, design small multiples and annotations, represent uncertainty and colour honestly, and revise a visual story after observing how readers interpret it. The measure of success is the decision a viewer can make, not the polish of the figure.",
    "prerequisites": [
        "Data Visualization Fundamentals or equivalent.",
        "Introduction to Exploratory Data Analysis or equivalent.",
    ],
    "prerequisite_courses": [
        "data-visualization-fundamentals",
        "introduction-to-eda",
    ],
    "outcomes": [
        "Structure a chart sequence that moves from context to evidence to a recommended decision",
        "Select an encoding that fits the comparison, the medium and the available space",
        "Design small multiples, annotations and colour scales that remain honest under review",
        "Critique and revise a chart after observing how a real audience interprets it",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Narrative structure for analytical charts",
            "definition": "A visualization narrative sequences context, evidence and implication so a viewer can follow the argument without the author in the room.",
            "application": "An incident review opens with the baseline error rate, shows the change that followed deployment and ends with the decision the team must make.",
            "pitfall": "Presenting a polished conclusion chart without the baseline or comparison that makes it interpretable leaves the audience unable to judge the claim.",
            "objectives": [
                "Arrange a short chart sequence as context, evidence and implication, with one stated point per chart.",
                "Identify the baseline and the comparison group a claimed change needs, and compute a difference in differences from them.",
                "Write headlines computed from the numbers that say 'after' rather than 'because of' unless the design supports a causal claim.",
            ],
            "sections": [
                {
                    "title": "Context, evidence, implication",
                    "body": (
                        "An analytical story answers three questions in order. Context: what does normal look like, and why should the reader care? Evidence: what changed, where, and how sure are we? Implication: what does the change cost or allow, and what decision is now needed? Each question usually needs one chart, and each chart makes one point."
                        "\n\n"
                        "The order matters because a reader judges a number against whatever came before it. A conclusion chart shown first, such as a bar that says 2.1 %, has nothing to be compared with: the reader cannot tell whether 2.1 % is high, normal or an improvement. Shown after a context chart in which every region sat at 0.8 % for six weeks, the same bar becomes a clear finding."
                        "\n\n"
                        "A good test of a sequence is to read only the headlines. If the headlines alone tell the story, the charts are doing their job as evidence for those sentences. If the headlines are topic labels such as 'Error rate by region', the reader has to work out the point unaided, and different readers will work out different points. In the build notebook, Step 9 assembles exactly this three-slide sequence, and the integration section rebuilds it on fresh data to check that the headlines still match the charts."
                    ),
                },
                {
                    "title": "Baselines and comparisons",
                    "body": (
                        "A change is only interpretable against two references: the same group before the event (the baseline) and a similar group that did not experience the event (the comparison). The baseline shows that something moved; the comparison shows that it moved because of something specific to the treated group rather than something that affected everyone, such as a holiday or an outage at a payment provider."
                        "\n\n"
                        "With both references, the size of the effect can be summarised by the difference in differences:"
                        "\n\n"
                        "    DiD = (after_T − before_T) − (after_C − before_C)"
                        "\n\n"
                        "where T is the treated group (here, the regions that received a release) and C the comparison group. If the comparison group did not change, DiD equals the treated group's change; if both groups moved together, DiD is close to zero and the event probably did not cause the movement."
                        "\n\n"
                        "Even a clean difference in differences is evidence, not proof. It assumes that the two groups would have moved in parallel without the event, and that nothing else happened to the treated group at the same time. A narrative should show the comparison and state that assumption, rather than leave the reader to supply it."
                    ),
                },
                {
                    "title": "Headlines computed from the data",
                    "body": (
                        "A headline that states a finding, such as 'Checkout error rate rose from 0.8% to 2.1% after release 4.2', does two jobs: it tells the reader what to look for, and it commits the author to a claim that the chart must support. That commitment is why the numbers in a headline should be computed, not typed. When the data are refreshed, a typed headline silently goes out of date; a computed one changes with the data."
                        "\n\n"
                        "Three rules keep computed headlines honest. First, round to the precision the data support: if two rates are both 0.8 % at one decimal, the headline should say the rate held, not that it rose by 0.02. Second, choose the verb from the rounded numbers, so the words never contradict the figures printed beside them. Third, use temporal rather than causal language ('after', 'since', 'coincided with') unless the design supports a causal claim, such as a randomised experiment or a comparison group whose parallel trend you have shown."
                        "\n\n"
                        "The function headline in Step 9 of the build notebook implements the first two rules, and the slide text implements the third by saying 'after the release reached North and East'."
                    ),
                },
                {
                    "title": "How narratives mislead",
                    "body": (
                        "Most misleading stories are built from true charts arranged selectively. Common patterns:"
                        "\n\n"
                        "- The missing denominator: '5,820 failed checkouts' sounds alarming until the reader learns it was out of 277,834 orders. Show rates, or show counts next to the totals they come from."
                        "\n"
                        "- The missing comparison: a rise in the treated group is shown without the untouched group, which may have risen just as much."
                        "\n"
                        "- The chosen window: the time axis starts just after a dip, so ordinary recovery looks like growth."
                        "\n"
                        "- The causal leap: a correlation in the evidence chart becomes a cause in the implication slide."
                        "\n\n"
                        "Each pattern can be caught with a question the reader can ask of any sequence: compared with what, out of how many, over which period, and how do we know it was this cause? A sequence that answers those questions on its own slides survives being forwarded to someone who never heard the talk, which is what following the argument without the author in the room requires."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: an incident review in three slides",
                "body": (
                    "The build notebook's made-up checkout data cover six regions for 70 days; release 4.2 reached North and East on day 42."
                    "\n\n"
                    "Context. Before day 42 the released regions had 3,376 failed checkouts in 414,982 orders, 0.814 %, and the four untouched regions 4,128 in 511,275, 0.807 %. The first slide shows all six regions on one scale under the headline 'Before release 4.2, about 0.8 in every 100 checkouts failed'."
                    "\n\n"
                    "Evidence. After day 42 the released regions had 5,820 failures in 277,834 orders, 2.095 %, while the untouched regions had 0.805 %. The changes are +1.281 and −0.003 percentage points, so the difference in differences is 1.281 − (−0.003) = 1.284 points, with a 95 % confidence interval from 1.213 to 1.355. The headline is computed: 'Checkout error rate rose from 0.8% to 2.1% after release 4.2 reached North and East'."
                    "\n\n"
                    "Implication. The released regions average 9,923 orders a day, so a rise of 1.281 points means about 0.01281 × 9,923 ≈ 127 extra failed checkouts a day. The last slide states that number and the decision it calls for: pause the release in those regions while the fault is investigated, noting that the comparison is observational."
                ),
            },
            "code": {
                "title": "The three numbers behind a context-evidence-implication sequence",
                "source": _CODE_NARRATIVE,
                "explanation": "The simulated deployed group starts at a baseline of 0.79 %, the context number. After the deployment it changes by +1.141 percentage points while the untouched group changes by −0.002, so the difference in differences is +1.144 points: the evidence slide can show both groups and the gap between them. With 4,000 orders a day, that change means about 46 extra failed checkouts a day, the implication. Each printed line is one slide's headline number.",
            },
            "practice": [
                "In Step 9 of the build notebook, read only the three headlines that make_slides produces and write the story they tell in two sentences. Then run the integration cell and check whether the headlines still match the charts on seeds 20 to 24.",
                "Take a conclusion chart from your own work and add what it is missing: the value before the event, and the same measure in a group that did not experience the event. Compute the difference in differences.",
                "Rewrite three topic titles ('Error rate by region', 'Weekly orders', 'Survey results') as headlines that state a finding with a number, using temporal rather than causal verbs.",
                "Call headline from Step 9 with before = 0.84 and after = 0.86 at one and at two decimals. Which wording would you defend in front of an analyst who knows the sample size?",
            ],
            "build_step": 9,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "Chart choice under constraints",
            "definition": "Chart choice under constraints selects an encoding from the job the chart must do, whether comparison, distribution, relationship, composition or change, within the space and medium available.",
            "application": "A phone-width slide that needs one comparison is better served by a horizontal bar chart than by a twelve-category line chart.",
            "pitfall": "Choosing a pie chart for many categories, or a dual axis that forces two unrelated units onto one plot, obscures the comparison the chart exists to support.",
            "objectives": [
                "Assign data fields to visual channels by data type, importance and channel capacity, and reject assignments that imply a false order.",
                "Decide between vertical and horizontal bars, or between one chart and a grid, from the width of the medium and the length of the labels.",
                "Explain why a dual-axis chart can show a crossing anywhere, and replace it with indexed lines or aligned panels.",
            ],
            "sections": [
                {
                    "title": "From the job to the encoding",
                    "body": (
                        "The job of a chart (comparison, distribution, relationship, composition or change) fixes what the reader must judge, and the judgement fixes which visual channel should carry the most important field. Experiments by Cleveland and McGill found that people judge magnitudes most accurately from positions along a common scale, then from lengths, then from angles and slopes, then from areas, with colour shading among the least accurate. The rule that follows is simple: put the comparison the reader must make on position, and give the less important fields the remaining channels."
                        "\n\n"
                        "Categories are different. A region, a product or a team has no magnitude, so a channel that implies order, such as length or lightness, misleads; it needs a channel that separates without ranking: a position along an axis, a hue, a shape or its own panel. Each of these channels also has a capacity. People can tell apart only a handful of hues and shapes at a glance, so a field with twelve levels does not belong on hue; it belongs on an axis or in a grid of panels."
                        "\n\n"
                        "Step 1 of the build notebook turns these rules into two functions: channel_ok checks the type and capacity rules, and assign_channels walks the fields in order of importance and gives each the best remaining valid channel, an idea that goes back to Mackinlay's automatic chart design."
                    ),
                },
                {
                    "title": "Constraints of the medium",
                    "body": (
                        "The same comparison needs a different chart on a phone, a projector and a printed page. Three constraints do most of the work."
                        "\n\n"
                        "Width. Vertical bars put each label under its bar, so the label must fit in the bar's band. A plot W points wide with n bars and a padding fraction p between them leaves"
                        "\n\n"
                        "    usable label width = (W / n) × (1 − p)"
                        "\n\n"
                        "for each label. When the longest label is wider than that, rotate nothing: switch to horizontal bars, which put labels in a margin that can be as wide as needed and also read naturally from top to bottom when sorted."
                        "\n\n"
                        "Count. Twelve categories as twelve coloured lines exceed what hue can separate; on a small screen they also exceed the space. One highlighted line against grey context, or a grid of small panels, keeps the comparison readable."
                        "\n\n"
                        "Viewing conditions. A projected slide is read from across a room in seconds, so it needs few marks, large text and one point; a printed report is read slowly and can carry more detail. Choose the chart after asking where and for how long it will be read, not before."
                    ),
                },
                {
                    "title": "Dual axes and other traps",
                    "body": (
                        "A dual-axis chart draws two series with different units against a left and a right axis. Because each axis can be stretched and shifted independently, the author decides where the lines cross, how steep each looks and whether they appear to move together. The data do not constrain any of this. For a series v on an axis from lo to hi, its height on the plot is"
                        "\n\n"
                        "    position = (v − lo) / (hi − lo)"
                        "\n\n"
                        "so changing lo and hi on one side moves that line anywhere between the top and the bottom without changing a single data value."
                        "\n\n"
                        "Better alternatives exist for every use of a dual axis. To compare growth, index both series to 100 at a common start and plot them on one axis. To compare shapes over time, draw two panels stacked with a shared time axis. To show a relationship, draw a scatter plot of one series against the other, which shows the association directly."
                        "\n\n"
                        "Pie charts with many slices fail for a related reason: angles and areas are among the least accurate channels, and with many slices the differences become smaller than the eye can rank. Use a sorted bar chart instead whenever the reader must rank or compare the parts."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one comparison on a phone-width slide",
                "body": (
                    "A slide must compare ten weeks of orders across six regions. Measured with Matplotlib's default font at 10 points, the region names are 26.1 (North), 20.4 (East), 27.6 (South), 24.0 (West), 58.3 (North Coast) and 59.7 (South Coast) points wide."
                    "\n\n"
                    "On a phone the plot is about 230 points wide. Six vertical bars get bands of 230 / 6 = 38.3 points, and with 20 % padding each label has 38.3 × 0.8 = 30.7 points. 'South Coast' needs 59.7, almost twice as much, so the labels collide: the build notebook's check finds 3 of the 5 neighbouring pairs overlapping on a narrow plot. Horizontal bars, sorted by value, give the names a margin of their own."
                    "\n\n"
                    "On a laptop slide the plot is about 650 points wide: 650 / 6 × 0.8 = 86.7 points per label, enough for every name, so vertical bars work."
                    "\n\n"
                    "Now suppose the analysis is split into twelve regions and the job becomes change over time. The encoding planner gives the error rate the y position and the day the x position; the region would take hue, but twelve levels exceed the limit of eight hues, so it moves to a facet grid of twelve small panels instead."
                ),
            },
            "code": {
                "title": "A dual axis can put the crossing wherever you like",
                "source": _CODE_DUAL_AXIS,
                "explanation": "The same twelve months of revenue and temperature are drawn with the left axis fixed and four choices of right axis. From 0 to 20 degrees the lines cross three times, between months 1 and 2, 2 and 3, and 9 and 10; from −10 to 30 they cross once, before month 9; from 2 to 60 they never cross; from −60 to 25 they cross before month 11. The correlation of the two series, 0.29, is the same in every version: the crossings are artefacts of the axes.",
            },
            "practice": [
                "In Step 1 of the build notebook, run assign_channels on a table from your own work with fields listed in order of importance. Which field ended up as 'table', and is that the right call?",
                "Use bar_orientation from Step 1 with label widths measured by text_width_pt to find the narrowest plot on which vertical bars still work for your own category names.",
                "Find a dual-axis chart in a report or news article. Redraw it as two series indexed to 100 at the first date on a single axis, and write one sentence on what changed in your reading.",
            ],
            "build_step": 1,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Small multiples",
            "definition": "Small multiples repeat one chart design across panels that share scales so viewers compare patterns across groups instead of relearning the encoding.",
            "application": "Plotting daily orders for each region in a grid with common axes reveals that the coastal regions follow a different weekly rhythm.",
            "pitfall": "Letting each panel choose its own axis range makes every group look equally volatile and hides the differences the grid is meant to show.",
            "objectives": [
                "Lay out a balanced grid of panels and order the panels by a statistic that matters for the comparison.",
                "Compute shared axis limits and the fraction of each panel a series fills, and explain what free scales hide.",
                "Recognise when free scales or a log scale are justified and how to label them so that readers are not misled.",
            ],
            "sections": [
                {
                    "title": "Why repetition helps",
                    "body": (
                        "Small multiples, a term popularised by Edward Tufte, are a grid of small charts that share one design: the same chart type, the same axes, the same colours, one panel per group. The reader learns the encoding once, in the first panel, and then spends all remaining attention on the differences between panels. Comparing two panels is a matter of moving the eyes, which is fast and accurate; comparing two lines of different colours in one tangled chart requires holding a legend in memory."
                        "\n\n"
                        "The design works best when the panels answer the same question for different groups: daily orders per region, monthly churn per plan, error rate per release. It also works for one group under different conditions, such as the same metric before and after a change, as long as the scales stay identical."
                        "\n\n"
                        "Small multiples are not the answer when the reader needs the exact difference between two series at the same moment. Two lines in one panel, on one axis, show that gap directly, while two panels force the reader to compare heights across a gap of white space. A useful compromise is to draw every group in light grey in every panel and highlight the panel's own group in colour, so each panel shows one group against the whole."
                    ),
                },
                {
                    "title": "Shared scales and what free scales hide",
                    "body": (
                        "A shared scale uses one set of limits for every panel: from the smallest to the largest value over all groups, widened by a padding fraction p of the range on each side. Free scales fit each panel's limits to its own data, and that hides two things."
                        "\n\n"
                        "First, levels. A group with ten times the volume of another looks the same height, because each panel's axis starts near its own minimum."
                        "\n\n"
                        "Second, variability. Define the fill of a panel as the series' range divided by the height of the panel's limits:"
                        "\n\n"
                        "    fill = (max v − min v) / (hi − lo)"
                        "\n\n"
                        "With free scales, hi − lo = (1 + 2p) × range for every panel, so every fill equals 1 / (1 + 2p), which is 0.909 for p = 0.05, whatever the data. Every group looks equally volatile. With a shared scale the fill is proportional to each group's true range, which is the comparison the grid exists for."
                        "\n\n"
                        "Free scales are defensible when only shapes matter, such as the timing of a weekly peak, and the reader is told so in the caption. When groups differ by multiplicative factors, a shared logarithmic scale is often better than free scales: it keeps the panels comparable and turns equal percentage changes into equal distances."
                    ),
                },
                {
                    "title": "Layout, order and labels",
                    "body": (
                        "Three layout decisions make a grid easy to read."
                        "\n\n"
                        "Grid shape. For n panels and at most c_max columns, use"
                        "\n\n"
                        "    rows = ⌈n / c_max⌉,   cols = ⌈n / rows⌉"
                        "\n\n"
                        "The second division balances the rows, so six panels with at most four columns become 2 × 3 rather than a row of four above a row of two. Consider the shape of each panel as well: a time series panel that is too narrow makes every change look steep, the banking problem in miniature."
                        "\n\n"
                        "Order. Alphabetical order is rarely meaningful. Order the panels by a statistic that matters for the question, such as total volume or the size of the change, so that a reader scanning the grid sees a gradient rather than noise. Keep the same order in every figure of a report."
                        "\n\n"
                        "Labels. Put each group's name inside or directly above its panel, show tick labels only on the outer row and column, and state once, in the title or caption, that all panels share the same scale. That sentence is cheap and prevents the most common misreading of a grid."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: six regions, free and shared",
                "body": (
                    "The build notebook draws daily orders for six made-up regions over ten weeks, in thousands, as a 2 × 3 grid (grid_shape(6, 3))."
                    "\n\n"
                    "With free scales and 5 % padding, every panel's fill is exactly 1 / 1.1 = 0.909. North, which averages 5.19 thousand orders a day, and South Coast, which averages 2.21 thousand, look equally busy and equally variable."
                    "\n\n"
                    "With the shared scale from −0.29 to 6.19 thousand (the range of all values, including zero, padded by 5 %), the fills become 0.321 for North, 0.300 for East, 0.290 for North Coast, 0.256 for South Coast, 0.249 for South and 0.224 for West, and the levels separate: North's line sits more than twice as high as South Coast's (5.19 / 2.21 ≈ 2.35)."
                    "\n\n"
                    "The shared grid also shows the different weekly rhythm of the coastal regions: averaged by weekday, the two coastal regions are busiest on Saturday and Sunday, and the four inland regions on a weekday. Side by side on one scale, the coastal panels' weekend peaks stand out against the inland panels' weekend dips. The panels are ordered by total volume, so the eye also reads a gradient from the busiest to the quietest region."
                ),
            },
            "code": {
                "title": "Panel fill with free and shared scales",
                "source": _CODE_SMALL_MULTIPLES,
                "explanation": "Four made-up groups over eight weeks: two inland groups that are quieter at weekends, a coastal group that is busier, and a flat group. With free scales every group fills 0.909 of its panel, including Coast B, whose day-to-day changes are only noise. On the shared scale the fills are 0.381, 0.268, 0.351 and 0.027, so the flat group is visibly flat. The weekend-to-weekday ratios, 0.68 for both inland groups, 1.75 for Coast A and 0.99 for Coast B, are the rhythm the grid should make visible.",
            },
            "practice": [
                "In Step 7 of the build notebook, write grid_shape, shared_limits and panel_fill, then redraw the orders grid with free scales and list which regional differences disappear.",
                "Reorder the panels of the Step 7 grid by the weekend-to-weekday ratio instead of total volume. Which order makes the coastal rhythm easier to see?",
                "Find a small-multiple chart with free scales in a published report. Compute or estimate each panel's range and say which comparison the free scales distort.",
                "Draw your own metric for several groups as small multiples on a shared logarithmic scale, and write the caption sentence that tells readers the scales are shared.",
            ],
            "build_step": 7,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Annotation",
            "definition": "Annotation adds short text and visual marks that name the event, threshold or reading the audience should take from the data.",
            "application": "A revenue timeline marks the pricing change and the release date directly on the line so the reader does not have to infer timing from a separate legend.",
            "pitfall": "Labelling every point turns annotation into clutter, and an annotation that asserts a cause the data cannot support overstates the evidence.",
            "objectives": [
                "Choose which events, thresholds and readings deserve an annotation, and word each one without claiming more than the data show.",
                "Compute box overlaps and segment-box intersections, and place annotations greedily so that they avoid each other and the data.",
                "Verify a finished figure by measuring the text that was actually drawn, after its final size and limits are set.",
            ],
            "sections": [
                {
                    "title": "What deserves an annotation",
                    "body": (
                        "An annotation is a short piece of text, often with a marker or a line, placed on the chart where the reader is already looking. Three kinds earn their place:"
                        "\n\n"
                        "- Events that explain timing: a release, a price change, a policy start. A marked date on the line saves the reader from matching a date in the text to a position on the axis."
                        "\n"
                        "- Thresholds and references: a target, a service-level limit, a pre-event average. A reference line turns 'is 2.1 % bad?' into a visible comparison."
                        "\n"
                        "- Readings: the one number or pattern the reader should take away, such as the highest day or the gap between two groups."
                        "\n\n"
                        "Everything else competes with these. Labelling every point, every peak and every dip makes the reader search for the important note among unimportant ones, so annotation is an editorial act: decide the one or two things the chart is for, annotate those, and let the rest stay as data."
                        "\n\n"
                        "Order the annotations by importance before placing them, because a placement algorithm that runs out of room should drop the least important label, not the most important one. The build notebook's place_annotations takes its labels in that order for exactly this reason."
                    ),
                },
                {
                    "title": "The geometry of placement",
                    "body": (
                        "Treat each label as a box (x0, y0, x1, y1) in pixels. Two boxes overlap by"
                        "\n\n"
                        "    area = max(0, min(x1, x1′) − max(x0, x0′)) × max(0, min(y1, y1′) − max(y0, y0′))"
                        "\n\n"
                        "and a placement is valid when every label has zero overlap with the others and with fixed obstacles such as a legend, lies inside the plot, and is not crossed by the data lines."
                        "\n\n"
                        "Choosing the best position for many labels at once is NP-hard in general, so practical tools search greedily:"
                        "\n\n"
                        "1. Sort the labels by importance."
                        "\n"
                        "2. For each label, try a fixed list of candidate positions around its anchor (north-east, north-west, south-east, south-west, east, west, north, south)."
                        "\n"
                        "3. Take the first candidate that is valid; if none is, try again further from the anchor, and finally give up and report the label as unplaced."
                        "\n\n"
                        "Testing whether a line segment crosses a box is a clipping problem: write the segment as p + t(q − p) for t between 0 and 1, let each box edge cut the allowed range of t, and check whether any range is left. That is the Liang–Barsky method used in Step 6 of the build notebook."
                    ),
                },
                {
                    "title": "Wording that the data can support",
                    "body": (
                        "An annotation names what the reader should take away, but it can also assert more than the data support. The difference is usually one verb."
                        "\n\n"
                        "'Release 4.2 reaches North and East' states an event and its timing. 'Release 4.2 breaks checkout' states a cause. The first is a fact from the deployment log; the second is a conclusion that needs evidence such as an untouched comparison group, a mechanism (an error message in the logs) or an experiment. If the evidence exists, it belongs in its own chart or note, and the annotation can point to it; if it does not, the annotation should stay temporal."
                        "\n\n"
                        "Quantify readings instead of describing them: 'Highest day: 2.4 %' is checkable, 'record spike' is not. Prefer the units of the axis, so the reader can confirm the number by eye. Keep the text short enough to read in one glance, typically a few words; a sentence that needs a second line is usually a caption, not an annotation."
                        "\n\n"
                        "Finally, annotations inherit the colour rules of the chart: write them in a neutral dark colour unless the colour itself identifies a series, and never rely on colour alone to connect a note to its line."
                    ),
                },
                {
                    "title": "Checking the drawn result",
                    "body": (
                        "Label positions computed in data coordinates are only correct for one figure size and one set of axis limits. If the figure is resized, the limits change or a title is added after the labels were placed, the pixels move and labels that were apart can collide. Place labels last: fix the figure size, set the limits, draw the figure once, then measure and place."
                        "\n\n"
                        "Text size has to be measured, not guessed. A rule such as 'six pixels per character' is wrong for narrow letters like i and wide ones like W, and for different fonts. Matplotlib can report the bounding box of any text after drawing, through get_window_extent, and the build notebook's text_boxes helper collects every visible text in a figure that way."
                        "\n\n"
                        "The final check measures what was drawn: collect the boxes of all texts, compute pairwise overlaps, and test that each box lies inside the figure. Running that check on the saved file's figure, at the size it will be shown, catches problems that a large monitor hides. In the build notebook the greedy placement is verified on the drawn text, not on the planned boxes, and the slides of Step 9 are rejected until the check returns an empty list."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: why 'always north-east' fails",
                "body": (
                    "Two labels, each 120 pixels wide and 14 pixels high, belong to anchors 50 pixels apart at the same height. Placed north-east of their anchors with the same gap, the second label starts 50 pixels to the right of the first and at the same height, so they share a strip 120 − 50 = 70 pixels wide and 14 high: 70 × 14 = 980 square pixels, 58 % of each label's 1,680 square pixels. The text is unreadable."
                    "\n\n"
                    "The build notebook's timeline has four notes: the release on day 42, the highest day (2.4 %), the untouched regions' level (0.8 %) and the pre-release average (0.8 %). Placing all four north-east of their anchors leaves 3 of them crossed by a data line and 1 partly outside the plot. The greedy search, trying eight candidate positions in up to six rings of 5-pixel steps, places all 4 inside the plot with no overlap and no line through any text, and a final measurement of the drawn text finds 0 overlapping pairs."
                    "\n\n"
                    "The notes themselves are temporal and quantified: the release 'reaches' the regions, the highest day is a number, and no note says the release caused the rise."
                ),
            },
            "code": {
                "title": "Greedy label placement with box overlaps",
                "source": _CODE_ANNOTATION,
                "explanation": "Four labels are placed in a 400 × 200 pixel plot. Put north-east of their anchors, they overlap by 710 square pixels in total and 1 label runs off the right edge. The greedy loop tries north-east, north-west, south-east and south-west in turn and keeps the first box that is inside the plot and overlaps nothing already placed: the choices are NE, SE, SE and NW, so every label finds a place. The notebook version adds data-line crossings and more candidate positions.",
            },
            "practice": [
                "In Step 6 of the build notebook, write overlap_area, segment_hits_box and place_annotations, then add the plot's legend as an obstacle box and check that no note lands on it.",
                "Reverse the order of the four notes passed to place_annotations in Step 6. Do all four still find a place, and which one moves?",
                "Take a chart from your own work with more than five labels. Keep at most two annotations, rewrite them as temporal or quantified statements, and move everything else to the caption.",
                "Resize a figure after placing its labels and run text_boxes again. How many overlaps appear, and why does placing labels last prevent them?",
            ],
            "build_step": 6,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Colour semantics",
            "definition": "Colour semantics assign meaning consistently: sequential palettes for ordered magnitude, diverging palettes for deviations around a meaningful midpoint and categorical palettes for unordered groups.",
            "application": "A churn heatmap uses a sequential ramp for rate magnitude, while a variance report uses a diverging ramp centred on zero so gains and losses read in opposite directions.",
            "pitfall": "Using a rainbow palette for ordered values creates false boundaries between adjacent colours and gives the middle of the range more visual weight than the ends.",
            "objectives": [
                "Match the palette type (sequential, diverging or categorical) to the data and explain the role of lightness in each.",
                "Build sequential and diverging palettes by interpolating in CIELAB, and centre a diverging scale on its meaningful midpoint.",
                "Measure a colour map's lightness profile and explain, with numbers, why rainbow maps mislead for ordered values.",
            ],
            "sections": [
                {
                    "title": "Three palettes for three kinds of data",
                    "body": (
                        "Colour carries meaning through two properties the eye reads differently: lightness, which looks ordered, and hue, which looks categorical. Each palette type uses them on purpose."
                        "\n\n"
                        "- Sequential palettes show ordered magnitudes. Lightness changes in one direction, from light for low values to dark for high values on a white background, often with a slowly changing hue to add contrast. Darker always means more."
                        "\n"
                        "- Diverging palettes show deviations from a meaningful midpoint, such as zero change or a target. Two sequential arms in contrasting hues meet at a light neutral colour placed exactly at the midpoint, so the eye reads direction from the hue and size from the darkness."
                        "\n"
                        "- Categorical palettes show unordered groups. Hues differ strongly and lightness stays similar, so no group looks more important than another."
                        "\n\n"
                        "Using the wrong type creates false information: a categorical palette on ordered data hides the order, a sequential palette on deviations hides the sign, and a diverging palette on data without a meaningful midpoint suggests a threshold that does not exist."
                        "\n\n"
                        "The similar lightness of a good categorical palette has a cost: in greyscale its colours collapse together. That is why categories should also be identified by direct labels, shapes or dash patterns, which the accessibility lesson develops further."
                    ),
                },
                {
                    "title": "Perceptual lightness and CIELAB",
                    "body": (
                        "Physical luminance Y does not look even: perceived lightness grows roughly like the cube root of luminance. The CIELAB space corrects for this. Its lightness is"
                        "\n\n"
                        "    L* = 116 f(Y / Yn) − 16,   f(t) = t^(1/3) for t > (6/29)³"
                        "\n\n"
                        "where Yn is the luminance of white (below the threshold, f is a straight line). L* runs from 0 for black to 100 for white in steps that look roughly equal; a* runs from green to red and b* from blue to yellow. A mid grey such as #777777 has a luminance of only 0.18 but L* = 50.0, half-way between black and white to the eye."
                        "\n\n"
                        "A sequential palette built by interpolating linearly between two endpoints in Lab has equally spaced L* values, so every step looks the same size. Interpolating the red, green and blue values instead can produce very uneven steps: between white and pure blue, the last step of a 7-colour sRGB ramp changes L* by only 4.6, so the two darkest classes have nearly the same lightness and are hard to separate in greyscale. Lab interpolation has its own limit: some intermediate colours fall outside the sRGB gamut and must be clipped, as 5 of the 7 colours of a white-to-pure-blue Lab ramp do. Good endpoints, such as ColorBrewer's, avoid both problems."
                    ),
                },
                {
                    "title": "Centring a diverging scale",
                    "body": (
                        "A diverging palette is only honest when its neutral colour sits at the value that means 'no deviation'. Plotting tools usually map the smallest data value to one end of the palette and the largest to the other, which puts the neutral colour at the average of the minimum and maximum. When the data are lopsided, that average is not zero."
                        "\n\n"
                        "The fix is to make the colour limits symmetric around the meaningful centre c. With"
                        "\n\n"
                        "    h = max over i of |v_i − c|,   limits = (c − h, c + h)"
                        "\n\n"
                        "the centre always receives the neutral colour, and equal deviations above and below receive similarly dark colours. The cost is that one arm of the palette may be partly unused when the deviations are mostly in one direction; that is a feature, because the empty arm tells the reader that large deviations in that direction did not occur."
                        "\n\n"
                        "Write the centre and its meaning in the legend or caption ('white = no change from weeks 1 to 6'). A reader who knows where the neutral point is can read every other colour; a reader who does not will assume the lightest cell means zero."
                    ),
                },
                {
                    "title": "Consistency across a story",
                    "body": (
                        "Within a sequence of charts, a colour is a word: once vermillion means 'the regions that received the release', it must mean that on every slide, and nothing else may be vermillion. Readers learn colour meanings quickly and apply them without checking the legend again, so a reused colour with a new meaning produces a confident misreading."
                        "\n\n"
                        "A practical scheme for analytical stories uses grey for context, one saturated highlight colour for the group the story is about, and at most a second contrasting colour for the comparison. Everything the reader should not focus on stays grey, which makes the highlight work without a legend."
                        "\n\n"
                        "Cultural meanings add a further layer. Red for bad and green for good is common in Western business reports but not universal, and in some financial markets the convention is reversed. More importantly, red and green are the pair most often confused by readers with the common red-green colour-vision deficiencies. If the meaning of a colour matters, say it in words as well, for example with a direct label or a plus or minus sign."
                        "\n\n"
                        "Check the palette in the finished chart, not in isolation: small marks need stronger colours than large areas to be seen at all."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: centring a heatmap of weekly changes",
                "body": (
                    "The build notebook's heatmap shows, for six regions and ten weeks, the weekly error rate minus each region's average over weeks 1 to 6, in percentage points. The changes run from −0.095 to +1.353: the released regions rise by 1.13 to 1.35 points in weeks 7 to 10, and no untouched region moves by more than 0.095 in any week."
                    "\n\n"
                    "With limits taken from the data, the palette's neutral colour lands at (−0.095 + 1.353) / 2 = +0.629 points. Every untouched cell, near zero, would then sit on the blue side of the palette and look like a decrease, and a rise of 0.6 points would look like no change at all."
                    "\n\n"
                    "Centred limits fix this. The largest absolute deviation is h = 1.353, so the limits are −1.353 to +1.353, zero gets the neutral #f7f7f7, the untouched cells look pale, and the released regions' weeks 7 to 10 are dark red. The blue arm is mostly unused, which correctly tells the reader that no region improved by much."
                    "\n\n"
                    "The palette itself is interpolated in Lab: a 7-colour sequential ramp from #f7fbff to #08306b has L* steps between 12.8 and 13.0."
                ),
            },
            "code": {
                "title": "Lightness along a rainbow and along a grey ramp",
                "source": _CODE_COLOUR,
                "explanation": "Nine hues from red through green to blue, at full saturation and brightness, have L* values of 53, 70, 95, 89, 88, 90, 63, 33 and 41: the lightness changes direction 4 times and jumps by up to 30.4 between neighbours. A reader who sees lightness as magnitude finds false boundaries at the jumps and a bright band in the middle. The grey ramp's L* falls steadily from 91 to 21, never changes direction, and its largest step is 9.9.",
            },
            "practice": [
                "In Step 4 of the build notebook, write sequential_palette, diverging_palette, centred_limits and text_colour, then rebuild the heatmap with uncentred limits and describe what the untouched regions appear to do.",
                "Use srgb_to_lab from Step 3 to measure the L* of each colour in your organisation's chart palette. Is it sequential, diverging or categorical by its lightness, and is it used that way?",
                "Find a chart that uses a rainbow colour map for ordered values. Redraw it with a sequential palette and list the boundaries that disappear.",
            ],
            "build_step": 4,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Uncertainty visuals",
            "definition": "Uncertainty visuals show the range or distribution of plausible values rather than a single estimate, using error bars, bands or intervals whose meaning is stated.",
            "application": "A forecast chart shades an 80 percent prediction interval and labels it, so a reader can see that the recent uptick remains inside normal variation.",
            "pitfall": "Adding error bars without saying whether they represent standard deviation, standard error or a confidence interval leaves readers unable to judge the uncertainty, because the three can differ several-fold for the same data.",
            "objectives": [
                "Compute and distinguish the standard deviation, standard error, confidence interval and prediction interval of a sample.",
                "Check the coverage of an interval by simulation and explain why a ±1 SE bar has no fixed coverage.",
                "Choose an interval that answers the reader's question, draw it as a bar or band, and state its type and level in the caption.",
            ],
            "sections": [
                {
                    "title": "Four error bars, four questions",
                    "body": (
                        "For a sample v_1, …, v_n with mean v̄ and standard deviation s, error bars commonly show one of four half-widths:"
                        "\n\n"
                        "    SD = s"
                        "\n"
                        "    SE = s / √n"
                        "\n"
                        "    CI = t_q × s / √n"
                        "\n"
                        "    PI = t_q × s × √(1 + 1/n)"
                        "\n\n"
                        "where t_q is the quantile of Student's t distribution with n − 1 degrees of freedom at q = (1 + level) / 2."
                        "\n\n"
                        "Each answers a different question. The standard deviation describes how spread out individual values are. The standard error describes how precisely the mean is estimated. The confidence interval gives the values of the true mean that are compatible with the data at the stated level. The prediction interval gives the range in which the next single observation is expected to fall; it adds the spread of a new value, s², to the uncertainty of the mean, s²/n, which is why it contains the factor √(1 + 1/n) and is always the widest."
                        "\n\n"
                        "The four can differ several-fold on the same data. For n = 25 the 95 % prediction interval is more than ten times as wide as the standard-error bar. A reader who does not know which one is drawn cannot tell whether two overlapping bars mean 'no difference' or 'a difference far too small to matter'."
                    ),
                },
                {
                    "title": "Coverage, and how to check it",
                    "body": (
                        "The level of an interval is a claim about repeated sampling: a 95 % confidence interval procedure contains the true mean in 95 % of samples, and a 95 % prediction interval contains the next value in 95 % of samples. For normally distributed data with the t quantile these claims are exact."
                        "\n\n"
                        "A ±1 SE bar makes no such claim. For large samples it covers the true mean about 68 % of the time, the share of a normal distribution within one standard deviation of its centre, and for small samples less, because s itself is uncertain. A ±1 SD bar around the sample mean covers a new observation roughly two times in three as well."
                        "\n\n"
                        "Coverage can be checked by simulation, which also tests your code:"
                        "\n\n"
                        "1. Draw many samples from a distribution with a known mean."
                        "\n"
                        "2. For each sample, compute the interval and its target: the true mean for a confidence interval, a fresh draw for a prediction interval."
                        "\n"
                        "3. Count the share of samples whose interval contains the target."
                        "\n\n"
                        "With 4,000 samples, the simulation noise on a 95 % coverage is about √(0.95 × 0.05 / 4000) ≈ 0.003 as a standard error, so a result between about 0.943 and 0.957 is consistent with the nominal level. Step 8 of the build notebook runs this check for all four bar types."
                    ),
                },
                {
                    "title": "Drawing uncertainty",
                    "body": (
                        "Choose the interval from the reader's question, then the mark from the medium."
                        "\n\n"
                        "- 'Is the average different between groups?' calls for confidence intervals on the means or, better, on the difference itself."
                        "\n"
                        "- 'Is today's value unusual?' calls for a prediction interval: a band showing where single values fell before, against which the new value is judged."
                        "\n"
                        "- 'How variable are individual cases?' calls for the distribution itself: a histogram, a box plot or the raw points."
                        "\n\n"
                        "Bars suit a few estimates; shaded bands suit a time series or forecast, where the band is drawn behind the line in a light tint of the line's colour. Several nested bands, such as 50 % and 80 %, show that uncertainty has no sharp edge, which a single band can suggest."
                        "\n\n"
                        "Always state three things in the caption or legend: what the interval is (for example 'prediction interval for a single day'), its level ('80 %'), and the data it was computed from ('days 0 to 41'). An interval whose meaning is stated lets a reader judge a deviation without asking the author."
                    ),
                },
                {
                    "title": "How uncertainty displays fail",
                    "body": (
                        "Even a labelled interval can mislead in four common ways."
                        "\n\n"
                        "Overlap is not a test. Two 95 % confidence intervals can overlap while the difference between the two means is statistically significant, because the interval of a difference is narrower than the sum of the two half-widths. If the comparison matters, show the interval of the difference."
                        "\n\n"
                        "Independence is assumed. The formulas above assume independent observations. Daily values with weekly cycles or autocorrelation have less information than their count suggests, so their intervals are too narrow."
                        "\n\n"
                        "The wrong interval is drawn. A confidence interval of a mean drawn around a forecast looks reassuringly narrow, but individual future values will fall far outside it; a forecast needs a prediction interval."
                        "\n\n"
                        "The band is itself an estimate. An interval is computed from a sample under a model, and both can mislead: a short or unusually calm baseline gives a band that is too narrow. In the build notebook, the untouched regions fall outside their 80 % band on 10 of 28 days after the release rather than about 6, split 5 above and 5 below, so nothing rose. Their 42 baseline days happened to vary with a standard deviation of 0.061 points, while binomial noise alone predicts 0.081, so the band is too narrow and should miss about 9 of 28 ordinary days."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a band for 'is this day unusual?'",
                "body": (
                    "The build notebook asks whether the error rate in North and East after day 42 is unusual. Before the release there are n = 42 daily rates, with mean 0.814 % and standard deviation s = 0.089 points."
                    "\n\n"
                    "For an 80 % level, q = 0.9 and t_0.9 with 41 degrees of freedom is 1.3025. The four half-widths are SD 0.089, SE 0.089 / √42 = 0.014, CI 1.3025 × 0.014 = 0.018, and PI 1.3025 × 0.089 × √(1 + 1/42) = 0.117 points. The prediction interval is about eight times as wide as the standard-error bar."
                    "\n\n"
                    "The question is about single days, so the right band is the prediction interval: 0.814 ± 0.117, from 0.697 % to 0.931 %. Before the release, 8 of the 42 days fall outside it, close to the one in five that an 80 % interval should miss. After the release, all 28 days are above it."
                    "\n\n"
                    "Had the chart drawn the confidence interval instead, from 0.796 % to 0.832 %, 35 of the 42 pre-release days would also have fallen outside it, and a reader would have seen 'unusual' days everywhere. The caption therefore states 'Shaded: 80 % prediction interval for one day, from days 0 to 41'."
                ),
            },
            "code": {
                "title": "SD, SE, CI and PI on one sample, and the coverage of ±1 SE",
                "source": _CODE_UNCERTAINTY,
                "explanation": "A seeded sample of 25 values has mean 52.0. The four 95 % half-widths are 8.95 (SD), 1.79 (SE), 3.70 (CI) and 18.85 (PI): the prediction interval is 10.5 times as wide as the SE bar. Over 5,000 simulated samples, mean ± 1 SE contains the true mean 50 in 0.673 of them, matching the 67.3 % that the t distribution with 24 degrees of freedom predicts (the 68 % of the normal is the large-sample limit), while the 95 % CI does so in 0.954.",
            },
            "practice": [
                "In Step 8 of the build notebook, write interval_half_widths and coverage, then extend the coverage table to n = 2 and explain why the SE bar's coverage drops further.",
                "Change the band in the Step 8 chart from a prediction interval to a confidence interval. How many pre-release days fall outside it, and what would a reader wrongly conclude?",
                "Find three charts with error bars in published reports. For each, write down whether the caption says which interval is shown and at what level.",
            ],
            "build_step": 8,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "Dashboards as narrative instruments",
            "definition": "A dashboard is a maintained display of a small set of monitored measures designed for repeated viewing and operational decisions.",
            "application": "A support dashboard shows ticket backlog, first-response time and reopen rate against a weekly target, all refreshed from the same governed query.",
            "pitfall": "Adding every available metric creates a wall of numbers no one monitors, and a dashboard without an owner or refresh schedule drifts into stale decoration.",
            "objectives": [
                "Specify a dashboard by its decisions: a few monitored measures, each with a target or a band of normal variation, an owner and a refresh schedule.",
                "Compute the false-alarm rate of alarm limits for one measure and for many, and explain why adding measures adds noise.",
                "Design a layout for repeated reading, with stable positions, shared scales over time and visible data freshness.",
            ],
            "sections": [
                {
                    "title": "A dashboard is a question asked every week",
                    "body": (
                        "A report is read once; a dashboard is read again and again by the same people, usually to answer one recurring question: is anything wrong, and does it need action? Its narrative is therefore not a sequence of slides but a fixed structure that a regular reader can scan in seconds: the same measures, in the same places, against the same references."
                        "\n\n"
                        "Start the design from the decisions, not from the available data. For each measure, write down who looks at it, what they do when it moves, and what 'moved' means. A measure for which nobody can answer those questions is decoration, however easy it is to compute."
                        "\n\n"
                        "Every measure needs a reference that turns a number into a judgement: a target ('first response within 4 hours'), last period's value, or a band of normal variation computed from history. Without a reference, a reader sees 132 tickets in the backlog and cannot tell whether to act."
                        "\n\n"
                        "Finally, a dashboard needs an owner and a refresh schedule shown on the page, such as 'updated Mondays 07:00 from the support ticket table, owner: support operations'. Readers cannot judge a number whose age they do not know, and an unowned dashboard keeps displaying an outdated definition long after the business has changed."
                    ),
                },
                {
                    "title": "Normal variation and false alarms",
                    "body": (
                        "A measure that varies naturally from week to week will sometimes cross any fixed limit by chance. If the weekly values are roughly normal with mean μ and standard deviation σ, limits at μ ± kσ are crossed with probability"
                        "\n\n"
                        "    p = 2 × (1 − Φ(k))"
                        "\n\n"
                        "where Φ is the standard normal distribution function: about 0.0455 for k = 2 and 0.0027 for k = 3. Over 52 weeks, a single stable measure with two-sigma limits raises about 52 × 0.0455 ≈ 2.4 false alarms a year; with three-sigma limits, the traditional choice of Shewhart control charts, about 0.14."
                        "\n\n"
                        "Alarms multiply with measures. With m independent stable measures, the chance that a week passes with no alarm at all is"
                        "\n\n"
                        "    P(quiet week) = (1 − p)^m"
                        "\n\n"
                        "which for two-sigma limits falls from 0.87 with three measures to 0.39 with twenty. A dashboard with twenty measures and two-sigma limits flags something in most weeks even when nothing has changed, and its readers soon learn to ignore it. That is why adding every available metric backfires."
                        "\n\n"
                        "Bands of normal variation should be computed from a stable period, shown on the chart, and recomputed when the process genuinely changes."
                    ),
                },
                {
                    "title": "Design for repeated reading",
                    "body": (
                        "Because the same people read a dashboard every week, consistency matters more than novelty."
                        "\n\n"
                        "- Fixed positions: each measure lives in the same place every time, so a reader's eye goes straight to it."
                        "\n"
                        "- Stable scales: a time series that rescales its axis each week makes this week's ordinary wiggle look like last week's crisis. Fix the limits, or widen them only when the data leave them, and say so."
                        "\n"
                        "- Context with every number: show the current value, its reference (target or band) and a short history, such as the last 13 weeks as a small line. A single number without history invites overreaction."
                        "\n"
                        "- Few measures, ordered by decision: the measure that most often triggers action goes top left in left-to-right reading cultures, supporting measures below it."
                        "\n"
                        "- One definition per measure, from one governed query, written on the page or one click away."
                        "\n\n"
                        "Small multiples are a natural dashboard layout: one panel per measure or per team, on shared scales where the units match. A grid of five panels that a reader can scan in ten seconds does more monitoring than forty tiles that nobody reads."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: alarm limits for a support dashboard",
                "body": (
                    "A support dashboard shows ticket backlog, first-response time and reopen rate each Monday. In a stable quarter the backlog averaged 120 tickets with a weekly standard deviation of 15."
                    "\n\n"
                    "Two-sigma limits are 120 ± 30, from 90 to 150 tickets. A week with 148 tickets is z = (148 − 120) / 15 = 1.87 standard deviations above the mean: inside the band, so the dashboard should show it as normal variation, not as a red alert. Three-sigma limits would be 75 to 165."
                    "\n\n"
                    "How often do the limits cry wolf? A stable measure crosses two-sigma limits with probability 0.0455 a week, about 2.37 times a year; three-sigma limits, 0.0027 a week, about 0.14 times a year."
                    "\n\n"
                    "Now suppose the team adds nine more measures because the data are available, for twelve in total. With two-sigma limits the dashboard raises about 12 × 2.37 ≈ 28.4 false alarms a year, more than one every other week; with three-sigma limits about 1.7. The three original measures with three-sigma limits would raise about 0.4. The cheapest way to make alarms trustworthy is to keep few measures and wide limits, and investigate every alarm that remains."
                ),
            },
            "code": {
                "title": "False alarms grow with the number of monitored measures",
                "source": _CODE_DASHBOARD,
                "explanation": "Measures that never change are simulated for 200 years of weekly readings, so every alarm beyond two standard deviations is false. Three measures raise 7.0 false alarms a year (theory 7.1) and leave 87 % of weeks quiet; six raise 14.5 (theory 14.2) with 75 % quiet weeks (theory 76 %); twenty raise 47.0 (theory 47.3) and only 39 % of weeks are quiet. Adding measures turns a dashboard into a source of weekly noise.",
            },
            "practice": [
                "In Step 8 of the build notebook, use interval_half_widths to compute an 80 % band for the untouched regions from days 0 to 41, then count how many days of the full ten weeks a dashboard with that band would flag.",
                "List every measure on a dashboard you use. For each, name the owner, the reference it is compared with, and the action taken when it moves; mark the ones with no answer.",
                "For a measure you monitor, compute two-sigma and three-sigma limits from a stable period and count how many alarms each would have raised in the last year.",
            ],
            "build_step": 8,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Audience calibration",
            "definition": "Audience calibration adjusts the amount of method detail, the vocabulary and the requested decision to the knowledge and authority of the people viewing the chart.",
            "application": "An executive summary leads with the decision and the confidence in it, while an appendix carries the sample definition and exclusion rules for the analysts who will audit the work.",
            "pitfall": "Explaining the modelling method to a sponsor who needs a decision wastes attention, just as omitting a metric definition can let a reader take away the wrong number.",
            "objectives": [
                "Identify the decision, the knowledge and the authority of each audience before choosing what a chart and its text should contain.",
                "Present the same estimate at two levels of detail: a decision-first summary and an auditable appendix with definitions and intervals.",
                "Round and word numbers to the precision the data support and the audience needs, without changing their meaning.",
            ],
            "sections": [
                {
                    "title": "Know the decision and the decider",
                    "body": (
                        "Before choosing a chart, ask three questions about the people who will see it. What decision will they make with it? What do they already know about the data and the method? What can they change, given their authority? The answers differ sharply between audiences."
                        "\n\n"
                        "A sponsor or executive decides whether to act and needs the conclusion, the size of the effect in business terms, the confidence in it and the recommended action. A peer analyst decides whether to trust the conclusion and needs the definitions, the sample, the exclusions and the method, so that the work can be checked or reproduced. An operator, such as the engineer on call, decides what to do next and needs the specific region, release or customer group affected."
                        "\n\n"
                        "A chart can rarely serve all three at once. The executive's chart shows one comparison with a headline; the analyst's version carries the sample sizes and intervals; the operator's version breaks the effect down by the units they can act on. Calibrating means choosing deliberately which of these a given figure is for and moving the other material to where its audience will look for it."
                    ),
                },
                {
                    "title": "Answer first, method on request",
                    "body": (
                        "Decision-makers read the first sentence and the first chart closely and skim the rest. Put the answer there: what happened, how large it is, how sure we are, and what we recommend. Method belongs later, in an appendix or a linked report, where readers who need it will find it."
                        "\n\n"
                        "This order is the opposite of how analysis is done, and of how many analysts naturally present it: data, then method, then results, then a conclusion on the last slide. That order makes the sponsor wait through material they cannot evaluate before learning what they are being asked to decide."
                        "\n\n"
                        "Moving method to the appendix does not mean hiding it. The summary should say enough for a reader to know what kind of evidence stands behind the claim, for example 'compared with four regions that did not receive the release', and the appendix should be complete enough that an analyst can audit every number in the summary. A good test is whether each number in the summary can be traced to a line in the appendix."
                        "\n\n"
                        "The same principle applies within a chart: the headline carries the answer, the subtitle the context needed to read it, and a footnote the definition and source."
                    ),
                },
                {
                    "title": "Precision and vocabulary",
                    "body": (
                        "Numbers should be as precise as the data support and the audience needs, and no more."
                        "\n\n"
                        "The data set the limit. If a 95 % confidence interval for a change runs from 1.22 to 1.34 percentage points, the second decimal is uncertain, and 'about 1.3 points' says everything the data support. Writing 1.2814 suggests a precision that does not exist."
                        "\n\n"
                        "The audience sets the need. An executive deciding whether to pause a release needs 'from 0.8 % to 2.1 %' and 'about 127 extra failures a day'; an analyst checking the work needs the counts and the interval to three decimals so that they can reproduce them."
                        "\n\n"
                        "Vocabulary follows the same rule. Translate technical terms into what they mean for the decision: instead of 'the difference in differences is significant at the 5 % level', say 'the rise happened only where the release went out; regions without it did not change'. Keep the technical term in the appendix, where the analyst needs it."
                        "\n\n"
                        "Translation must not change the claim. 'The data are compatible with a rise of about 1.2 to 1.4 points' is a fair plain-language reading of a 95 % confidence interval; 'definitely 1.3 points' is not. Calibration simplifies the expression, never the uncertainty."
                    ),
                },
                {
                    "title": "Testing whether the calibration worked",
                    "body": (
                        "Calibration is a prediction about what a reader will understand, and predictions can be tested. Show the summary to someone from the target audience and ask two questions: what would you do now, and how sure are we? If the answer to the first is not the intended decision, the summary is unclear; if the answer to the second is much more or much less confident than the evidence, the uncertainty is mis-stated."
                        "\n\n"
                        "Watch for two opposite failures. Over-explaining shows up as questions about the method from people who only needed the decision, or as attention lost before the recommendation. Under-explaining shows up as a reader taking away the wrong number, for example reading a percentage-point change as a percentage change, or confusing the share of failed checkouts with the share of customers affected."
                        "\n\n"
                        "The fix for the first is to move material to the appendix; the fix for the second is usually a definition on the chart itself, such as 'failed checkouts per 100 orders', placed where the number is read. Both fixes should be retested with a new reader, because the original reader now knows the intended answer."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one estimate, two audiences",
                "body": (
                    "The build notebook's checkout data give the same estimate to two audiences."
                    "\n\n"
                    "For the release owner, the summary reads: 'Since release 4.2, checkout errors in North and East rose from 0.8 % to 2.1 %, about 127 extra failed checkouts a day. The four regions without the release did not change. We recommend pausing 4.2 in North and East while the fault is found.' Every number is rounded to the precision the decision needs."
                    "\n\n"
                    "For the analysts, the appendix reads: before day 42, 3,376 failed checkouts in 414,982 orders (0.814 %) in the released regions and 4,128 in 511,275 (0.807 %) in the untouched ones; after day 42, 5,820 in 277,834 (2.095 %) and 2,758 in 342,670 (0.805 %). The released regions' change is 1.281 percentage points with a 95 % confidence interval of 1.221 to 1.341, and the difference in differences is 1.284 points (1.213 to 1.355). A failed checkout is one that does not complete; the intervals assume independent orders."
                    "\n\n"
                    "Both versions say the same thing. The summary's 127 a day is 0.01281 × 9,923 orders a day, traceable to the appendix, and its 'did not change' is the appendix's 0.807 % and 0.805 %."
                ),
            },
            "practice": [
                "Write the release-owner summary and the analyst appendix for the Step 9 slides of the build notebook using the numbers make_slides returns, and check that every number in the summary can be traced to the appendix.",
                "Use headline from Step 9 with one and with two decimals on the untouched regions' rates before and after day 42. Which version belongs in the summary and which in the appendix?",
                "Take a recent analysis of your own and list its audiences. For each, write the decision they make and the one chart they need; move the rest to an appendix.",
                "Show a one-sentence summary of your analysis to a colleague outside the team and ask what they would do and how sure they think you are. Record both answers.",
            ],
            "build_step": 9,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "Accessible visualization",
            "definition": "Accessible visualization keeps meaning available without relying on colour alone, supports screen readers through text alternatives and stays legible at large text sizes and high contrast.",
            "application": "A line chart uses direct labels and distinct dash patterns as well as colour, and its caption states the main trend so the information survives a black-and-white print or a screen reader.",
            "pitfall": "Relying on red and green alone to signal good and bad excludes colour-blind readers and fails in greyscale printing.",
            "objectives": [
                "Apply the WCAG 2.2 criteria that concern charts: use of colour, text contrast, non-text contrast and text alternatives.",
                "Compute contrast ratios and CIELAB lightness differences to check whether a palette survives low vision, colour-vision deficiency and greyscale printing.",
                "Add redundant encodings (direct labels, dash patterns, shapes) and write a text alternative that states the chart's main finding.",
            ],
            "sections": [
                {
                    "title": "Never by colour alone",
                    "body": (
                        "WCAG 2.2 success criterion 1.4.1 (Use of Color, level A) says that colour must not be the only visual means of conveying information. For charts, that rules out a legend that can only be matched to lines by hue, and a good-or-bad signal that is only red or green."
                        "\n\n"
                        "The reason is practical. Colour-vision deficiencies are common, most often affecting the distinction between red and green; colours also vanish in greyscale printing, on some projectors and in bright light. A chart that relies on hue alone fails all of these readers at once."
                        "\n\n"
                        "The fix is redundant encoding: give each series a second channel that survives without colour."
                        "\n\n"
                        "- Direct labels: write the series name at the end of its line, so no legend matching is needed."
                        "\n"
                        "- Dash patterns or marker shapes: solid, dashed and dotted lines stay distinct in greyscale."
                        "\n"
                        "- Position: separate panels (small multiples) need no colour key at all."
                        "\n"
                        "- Signs and words: '+1.3 points' and '−0.1 points' carry direction without red and green."
                        "\n\n"
                        "Colour then becomes a helpful extra rather than a requirement. In the build notebook every line has its own dash pattern and a direct label placed by spread_labels, so the charts can be read in greyscale."
                    ),
                },
                {
                    "title": "Contrast for text and marks",
                    "body": (
                        "WCAG measures contrast with the relative luminance Y of each colour (0 for black, 1 for white):"
                        "\n\n"
                        "    contrast ratio = (Y_lighter + 0.05) / (Y_darker + 0.05)"
                        "\n\n"
                        "which runs from 1 (no contrast) to 21 (black on white). Two criteria apply to charts. Criterion 1.4.3 (Contrast, Minimum, level AA) asks for at least 4.5 : 1 for text, or 3 : 1 for large text, defined as at least 18 point, or 14 point bold. Criterion 1.4.11 (Non-text Contrast, level AA) asks for at least 3 : 1 against adjacent colours for graphical objects required to understand the content, which includes lines, bars and points."
                        "\n\n"
                        "Light colours are the usual failures: a pale yellow line or a light grey gridline on white falls well below 3 : 1. The light end of a sequential palette and the neutral middle of a diverging palette cannot reach 3 : 1 on white by design, so cells in those colours need an outline, and values in them need labels."
                        "\n\n"
                        "For text on a coloured cell, choose black or white, whichever contrasts more with the fill. The better choice always reaches at least √21 ≈ 4.58 : 1, because the two ratios multiply to 21, so that rule always meets the text criterion."
                    ),
                },
                {
                    "title": "Lightness, greyscale and colour-vision deficiency",
                    "body": (
                        "Lightness is the property that survives almost everything: greyscale printing keeps it, and readers with the common colour-vision deficiencies can usually still see lightness differences where two hues look alike to them. CIELAB's L*, which runs from 0 to 100 in roughly even perceptual steps, is a convenient measure. Because L* depends only on the luminance Y, two colours with nearly equal L* print as nearly the same grey."
                        "\n\n"
                        "A quick test for any palette is the smallest L* difference between two of its colours. Pairs within a few units of L* are hard to tell apart in greyscale. Some palettes designed for colour-vision deficiencies, such as Okabe and Ito's eight colours, keep their colours distinct along the blue-yellow direction that most deficient observers still see, but they are not designed for greyscale: two of the six Okabe–Ito colours used in the build notebook differ by only 0.8 in L*."
                        "\n\n"
                        "So the strategy has two parts. Choose colours that differ in lightness where the order or the distinction matters, such as a highlighted series against grey context. Then add a non-colour channel for every distinction a reader needs, so that the remaining cases are covered. Simulating colour-vision deficiency with a dedicated tool is a useful extra check, but it does not replace the redundant encoding."
                    ),
                },
                {
                    "title": "Text alternatives and captions",
                    "body": (
                        "WCAG 2.2 criterion 1.1.1 (Non-text Content, level A) requires a text alternative that serves the same purpose as any non-text content. For a chart, the purpose is usually its finding, so the text alternative should state that finding, not just the chart type."
                        "\n\n"
                        "A useful alternative text has three parts: what the chart shows (type, measure, groups and period), the main finding with its key numbers, and where the full data are. For the evidence slide of the build notebook: 'Line chart of the daily checkout error rate in released and untouched regions over 70 days. After release 4.2 on day 42 the released regions rose from about 0.8 % to 2.1 %, outside the range of normal days, while the untouched regions stayed near 0.8 %. Data table in the appendix.'"
                        "\n\n"
                        "Putting the finding in a visible caption or headline as well helps everyone, not only screen-reader users: a reader skimming a report, a colleague reading on a phone and an audience member at the back of the room all get the point."
                        "\n\n"
                        "Finally, offer the data. A small table, or a link to one, lets any reader check exact values that a chart can only suggest, and it is the most complete text alternative there is."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: checking the story's two colours",
                "body": (
                    "The build notebook's story uses vermillion #d55e00 for the released regions and blue #0072b2 for the untouched ones, both from the Okabe–Ito palette."
                    "\n\n"
                    "Against a white page their contrast ratios are 3.87 and 5.19, both above the 3 : 1 that criterion 1.4.11 asks for lines, so each line is visible on its own."
                    "\n\n"
                    "Against each other the ratio is only 1.34, and their lightness values are L* = 54.2 and 46.0, a difference of 8.2. In greyscale they become two similar mid greys, so colour cannot be the only thing that tells the lines apart. The chart therefore draws the released regions as a solid line and the untouched regions as a dashed one, and labels both lines directly at their right ends."
                    "\n\n"
                    "For text, a white label on the blue reaches 5.19 : 1 and a black label on the vermillion 5.43 : 1, both above the 4.5 : 1 that criterion 1.4.3 asks for normal text. A white label on the vermillion would reach only 3.87 : 1, enough for large text only, which is why text_colour in Step 4 chooses black there."
                ),
            },
            "code": {
                "title": "Lightness and contrast of three common colour pairs",
                "source": _CODE_ACCESSIBLE,
                "explanation": "Matplotlib's default red and green (#d62728, #2ca02c) have L* of 46.8 and 57.9 but a contrast with each other of only 1.48. Pure red and pure green differ more in lightness (53.2 and 87.7), yet pure green reaches only 1.37 : 1 on white, far below 3 : 1. Okabe–Ito orange and sky blue are told apart by hue for the common deficiencies, but their L* differ by under 1 and both stay below 3 : 1 on white (2.25 and 2.31).",
            },
            "practice": [
                "In Step 3 of the build notebook, write srgb_to_lab and lab_to_srgb, then use Exercise 1's lightness_gap to rank the palettes you use at work by their smallest L* difference.",
                "Write a three-part text alternative (what it shows, the finding with numbers, where the data are) for the small-multiple slide of Step 9.",
                "Print one of your charts in greyscale, or convert it with L*, and list every distinction that disappears. Add a direct label, dash pattern or shape for each.",
            ],
            "build_step": 3,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Critiquing misleading axes",
            "definition": "A misleading-axis critique checks whether truncation, aspect ratio, inconsistent scales or a cherry-picked window exaggerates a difference beyond what the data support.",
            "application": "Reviewing a vendor's growth chart, you notice the y-axis starts at 90 percent and the window begins after a dip, so you request the full series before accepting the trend.",
            "pitfall": "Truncating a bar chart's baseline turns small differences into dramatic ones, and a truncated line axis can imply a change that is within ordinary fluctuation.",
            "objectives": [
                "Review any chart's axes with four questions: baseline, aspect ratio, consistency of scales and choice of window.",
                "Compute the aspect ratio that banks a line chart to 45° and explain how the shape of a chart changes the apparent steepness of change.",
                "Quantify how a truncated axis or a cherry-picked window exaggerates a change, and request the view that removes the distortion.",
            ],
            "sections": [
                {
                    "title": "Four questions for any axis",
                    "body": (
                        "A misleading chart rarely contains a false number. It misleads through the frame around the numbers, and four questions catch most cases."
                        "\n\n"
                        "1. Where does the value axis start? Bars encode values as lengths from the baseline, so a bar chart must start at zero. A line chart may start elsewhere if the axis is clearly labelled, because it encodes values as positions."
                        "\n"
                        "2. What shape is the plot? Stretching a line chart vertically makes every change look steep; squashing it makes every change look flat."
                        "\n"
                        "3. Are the scales consistent? Panels that should be compared must share a scale, two series on a dual axis can be aligned to show anything, and a logarithmic axis must be labelled as one."
                        "\n"
                        "4. Which period or subset is shown, and why? A window that starts just after a dip or ends just before a recovery can reverse a trend."
                        "\n\n"
                        "Each question has a constructive follow-up: ask for the zero-based version, the banked shape, the shared scale or the full series, and compare. If the conclusion survives every view, the chart is honest even if it is not the one you would have drawn; if it holds in only one view, the conclusion belongs to the frame rather than to the data."
                    ),
                },
                {
                    "title": "Aspect ratio and banking to 45°",
                    "body": (
                        "The aspect ratio α of a plot is its height divided by its width. If the axes span R_x and R_y data units, a segment with data slope s is drawn with screen slope"
                        "\n\n"
                        "    s_screen = s × α × R_x / R_y"
                        "\n\n"
                        "so the author controls how steep every change looks by choosing α. William Cleveland proposed choosing it so that the typical segment is drawn at about 45°, where differences in slope are easiest to judge. Requiring the median absolute screen slope to equal 1 gives"
                        "\n\n"
                        "    α = R_y / (R_x × median |s_i|)"
                        "\n\n"
                        "A second version solves for the α at which the mean absolute angle is 45°, by bisection, because the mean angle grows with α."
                        "\n\n"
                        "Banking is a heuristic for revealing patterns, not a rule that forbids other shapes. Its value in a critique is as a reference: if a chart's shape is far from the banked one, ask whether the steepness the reader sees is in the data or in the frame. Bank the pattern you want the reader to judge. A noisy daily series has many steep segments and asks for a very flat chart; its weekly average may ask for a much taller one."
                    ),
                },
                {
                    "title": "Truncation and windows",
                    "body": (
                        "Truncating a value axis changes how much of the plot a change fills. A rise of d units on an axis from lo to hi fills"
                        "\n\n"
                        "    share of height = d / (hi − lo)"
                        "\n\n"
                        "so the same rise of 2.9 points fills 3 % of an axis from 0 to 100 but 29 % of an axis from 90 to 100: ten times as dramatic. For lines this can be legitimate when the axis is labelled and small changes matter, such as a satisfaction score that is always between 90 and 100; the critique is then about whether the change is large compared with ordinary variation, which an interval band can show. For bars it is never legitimate, because a bar's length is its value."
                        "\n\n"
                        "Windows mislead more quietly. A trend fitted to a chosen stretch of a series can have the opposite sign to the trend over the whole series, especially when the window starts at a low point. Every series contains short windows that rise steeply and others that fall steeply by chance; picking one of them and presenting it as 'the trend' is cherry-picking. The defence is to ask for the full available history, or a stated rule for the window, such as 'the last twelve complete months', chosen before the data were seen."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the same cycles at two shapes",
                "body": (
                    "The build notebook's made-up series is shaped like the sunspot record: twelve cycles of 11 time steps, each rising for 4 steps and falling for 7, 132 points in all."
                    "\n\n"
                    "Drawn in a default plot 4 units wide and 3 tall (α = 0.75), the rising segments are drawn at a mean of 85.8° and the falling ones at 82.2°. Both look almost vertical, and a reviewer cannot tell that the cycles are asymmetric."
                    "\n\n"
                    "Banked by the median absolute slope, the aspect ratio becomes α = 0.071: the plot is 14.1 times as wide as it is tall. Now the rising segments are drawn at 54.2° and the falling ones at 38.6°, and the asymmetry is plain: the cycles rise faster than they fall. Banked by the mean angle instead, α = 0.073, with 55.0° and 39.4°, nearly the same."
                    "\n\n"
                    "The data are identical in both drawings; only the frame changed. Measured on the drawn banked chart, the median absolute screen slope is 1.000, confirming the formula. In a review, the default version is not dishonest, but it hides a pattern; a chart that claims 'the cycles are symmetric' from that shape would be making a claim that the frame created."
                ),
            },
            "code": {
                "title": "A chosen window and a truncated axis",
                "source": _CODE_AXES,
                "explanation": "A made-up satisfaction score fluctuates around 94 % for 24 months with a dip in months 11 to 13. Over all 24 months the fitted trend is −0.011 points per month, essentially flat; a chart starting at month 13, the last month of the dip, shows +0.136 points per month. The rise of 2.9 points between months 13 and 23 fills 3 % of an axis from 0 % but 29 % of an axis from 90 %. Both choices together turn noise into a growth story.",
            },
            "practice": [
                "In Step 2 of the build notebook, write bank_median_slope, mean_abs_angle and bank_average_angle, then compute the banked aspect ratio of the released regions' daily error rate and of its 7-day average.",
                "Use Exercise 2's window_slope on the untouched regions' series to find the steepest falling 7-day window. Write the misleading headline it would support and the honest one.",
                "Collect three charts from the news or from vendors. For each, answer the four axis questions and request, in one sentence each, the view that would test the claim.",
            ],
            "build_step": 2,
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "Presentation versus report",
            "definition": "A presentation supports a live argument with a few sequential visuals, while a report supports independent reading with self-contained figures, method notes and detail a reader can revisit.",
            "application": "The same churn analysis becomes five slides for a review meeting and a twelve-page report whose charts carry full captions and source notes.",
            "pitfall": "Projecting a dense report page as a slide forces the audience to read instead of listen, and leaving a presentation chart uncaptioned makes it unusable once it is shared by email.",
            "objectives": [
                "Design slides that each make one point with a computed headline, few marks and text that stays legible at the projected size.",
                "Design report figures that stand alone, with captions that state the measure, unit, period, sample, interval type and source.",
                "Convert an analysis between the two formats without losing the claim or the evidence behind it.",
            ],
            "sections": [
                {
                    "title": "Two ways of reading",
                    "body": (
                        "A presentation is read at the speaker's pace. The audience sees each slide for a minute or two, listens at the same time, and cannot go back. A report is read at the reader's pace, alone, often weeks later, by people who never heard the talk and may read only the parts relevant to them."
                        "\n\n"
                        "These conditions set opposite requirements. A slide should carry as little as possible, because every extra mark competes with the speaker for attention; the speaker supplies the explanation. A report figure must carry everything it needs, because nobody is there to explain it: what is measured, in which unit, for which period and sample, what the intervals mean and where the data came from."
                        "\n\n"
                        "Most failures come from using one format in the other's place. A dense report page projected as a slide makes the audience read while the speaker talks, so they do neither well. A slide pasted into a report or forwarded by email arrives without the speaker, so its unlabelled axes and missing definitions leave the reader guessing. The cure is to build both versions deliberately from the same analysis, rather than to reuse one as the other."
                    ),
                },
                {
                    "title": "Designing slides",
                    "body": (
                        "A slide is a headline with evidence. Its parts:"
                        "\n\n"
                        "- A headline that states the point, computed from the data so that it cannot drift from the chart."
                        "\n"
                        "- One chart that shows the evidence for that point, with the comparison highlighted and everything else in grey."
                        "\n"
                        "- A subtitle with the context needed to read the chart: the measure, the unit, what the shading means."
                        "\n"
                        "- A small source note, so that the slide survives being shared."
                        "\n\n"
                        "Legibility is set by the room, not the laptop. Text that looks large on a monitor at arm's length is small on a screen at the back of a meeting room, so slides use larger fonts than reports and fewer, thicker marks. Annotations replace legends, because the audience cannot spend time matching colours."
                        "\n\n"
                        "A slide has a fixed frame, such as 1280 × 720 pixels for 16 : 9, and everything must fit inside it. Long headlines are the most common casualty: at a large font size they run off the right edge. The build notebook's text_problems catches that by measuring every text box against the frame, and fit_text shrinks a headline that does not fit, which is a hint that it should be shorter."
                    ),
                },
                {
                    "title": "Designing report figures",
                    "body": (
                        "A report figure must stand alone. A useful checklist for its caption:"
                        "\n\n"
                        "1. What is shown: the measure and its unit ('failed checkouts per 100 orders')."
                        "\n"
                        "2. For whom and when: the groups and the period ('six regions, days 0 to 69')."
                        "\n"
                        "3. How much data: the sample sizes, at least in total."
                        "\n"
                        "4. What the uncertainty marks mean: the interval type and level."
                        "\n"
                        "5. Where the data came from: the source and any exclusions."
                        "\n"
                        "6. The finding, in one sentence."
                        "\n\n"
                        "Report figures can be denser than slides, because readers can study them: small multiples with many panels, tables beside charts, exact values printed on bars. They should still make one main point each, and the text should refer to them by number."
                        "\n\n"
                        "Numbers that a reader may want to reuse belong in a table as well as a chart. A chart shows the pattern; a table gives the exact values that someone else can check or put into their own analysis. The appendix of a report is where method details, definitions and full tables live, so that the main text can stay readable without hiding anything."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the release story in both formats",
                "body": (
                    "The build notebook turns the checkout analysis into three slides of 1280 × 720 pixels. Their headlines have 10, 15 and 14 words: 'Before release 4.2, about 0.8 in every 100 checkouts failed', 'Checkout error rate rose from 0.8% to 2.1% after release 4.2 reached North and East', and 'Since release 4.2, about 127 more checkouts a day fail in North and East'. Each slide has one chart, and the notebook's check finds no overlapping or clipped text on any of them."
                    "\n\n"
                    "The report version of the third slide keeps the same chart but adds what the speaker would have said. Its caption gives the measure (change in failed checkouts per 100 orders after day 42), the groups (six regions), the interval (95 % confidence, binomial, assuming independent orders) and the sample (692,816 orders in the released regions and 853,945 in the untouched ones over 70 days). A table beside it lists each region's change: North +1.26 points (±0.08), East +1.31 (±0.09), and the four untouched regions between −0.01 and +0.02 (±0.07 to ±0.09)."
                    "\n\n"
                    "The claim is unchanged; only the amount of explanation that travels with it differs."
                ),
            },
            "practice": [
                "In Step 9 of the build notebook, write a full report caption for each of the three slides using the checklist above and the numbers that make_slides returns.",
                "Shorten the evidence headline of Step 9 so that fit_text never has to shrink it, without losing the numbers or the comparison.",
                "Take a dense table or chart from one of your reports and design the single slide that would replace it in a talk. What moves to the speaker notes?",
            ],
            "build_step": 9,
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "Revision by critique",
            "definition": "Revision by critique treats feedback as evidence about what a viewer understood and iterates the chart until the intended reading survives without the author's narration.",
            "application": "Showing a draft to three colleagues and asking what they concluded reveals that the colour legend was read backwards, prompting a direct-label fix.",
            "pitfall": "Defending the first version or applying cosmetic tweaks without retesting leaves the same misunderstanding in place, and revising only for beauty can remove the comparison the critique was about.",
            "objectives": [
                "Run a short reading test that asks viewers what they concluded, and record misreadings as evidence about the chart.",
                "Interpret the results of a small reading test with an interval for the share of readers who read the chart as intended.",
                "Match common misreadings to specific fixes, such as direct labels for a misread legend, and retest after each revision.",
            ],
            "sections": [
                {
                    "title": "Feedback as evidence",
                    "body": (
                        "The useful question to ask about a draft chart is not 'do you like it?' but 'what does it tell you?'. Preferences are about taste; a reader's stated conclusion is evidence about what the chart communicates. If the conclusion differs from the one intended, the chart has a defect, however polished it looks."
                        "\n\n"
                        "Collect that evidence without leading the reader. Show the chart without explaining it, ask an open question ('What would you conclude from this?') and a task question with a checkable answer ('Which region changed most after the release?'), and write down the answers word for word. Note where the reader looked first and what they asked about, because a question such as 'what does the blue mean?' points at the encoding that failed."
                        "\n\n"
                        "Then classify each misreading. Was the wrong comparison made, the wrong group identified, the wrong number read, or a cause inferred that the chart does not show? Each class has typical fixes, and a fix should target the misreading actually observed. Changing fonts, colours or chart types at random, a purely cosmetic revision, may make the chart prettier while the same misunderstanding survives."
                    ),
                },
                {
                    "title": "Small tests, honest conclusions",
                    "body": (
                        "Reading tests with colleagues are small, typically three to five people, so their results are noisy. Treat them as a way to find defects, not to prove that a chart works."
                        "\n\n"
                        "A single misreading is informative: it shows a way the chart can fail, and it should be fixed. A clean result is weak evidence of success. If all of n readers read the chart as intended, the exact (Clopper–Pearson) 95 % lower limit for the share of all readers who would do so is"
                        "\n\n"
                        "    lower limit = 0.025^(1/n)"
                        "\n\n"
                        "which is 0.29 for three readers and 0.83 for twenty. Three out of three is therefore compatible with a chart that only about a third of readers understand. To push the lower limit above 0.7 with no misreadings, eleven readers are needed."
                        "\n\n"
                        "This argues for a pragmatic routine: fix every observed misreading, retest with new readers (people who saw the earlier version know the intended answer), and keep testing important charts with more readers when the stakes justify it. Record each round: the question asked, the answers, the change made and the result. That log is what the capstone of this course asks for."
                    ),
                },
                {
                    "title": "Typical misreadings and their fixes",
                    "body": (
                        "Many misreadings fall into a few classes with known fixes."
                        "\n\n"
                        "- The legend is read backwards or not at all: replace the legend with direct labels at the line ends, and give each series its own dash pattern."
                        "\n"
                        "- The wrong comparison is made: put the intended comparison side by side on a common scale, highlight it, and grey out the rest."
                        "\n"
                        "- The size of a change is misjudged: check the axis baseline and the aspect ratio, and add a reference line or band of normal variation."
                        "\n"
                        "- A cause is inferred: reword annotations and headlines to temporal language, and add the comparison group if the causal reading is intended and justified."
                        "\n"
                        "- A number is misread: label the value directly, state the unit in the label, and distinguish percentage points from per cent."
                        "\n\n"
                        "Each fix should be checked by measurement as well as by readers where possible. Direct labels can collide, so their positions should be computed to avoid overlap, as spread_labels does in Step 5 of the build notebook, and the finished figure should pass a text-collision check. A fix that introduces a new defect, such as labels on top of each other, has not finished the revision."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a legend read backwards",
                "body": (
                    "Suppose a first draft of the build notebook's line chart uses six coloured lines and a legend. Five colleagues are asked which two regions changed after the release, and only 2 of the 5 name North and East; two of the three who got it wrong matched the legend's colours to the wrong lines, a clear class of misreading."
                    "\n\n"
                    "The revision removes the legend, gives every line a dash pattern, and writes each region's name at its line end, with positions from spread_labels so that the four untouched regions, which all end near 0.8 %, do not overlap. In the notebook this takes the labels from 7 overlapping pairs to none. Five new colleagues see the revised chart, and suppose all 5 name North and East."
                    "\n\n"
                    "How strong is that evidence? The exact 95 % interval for the share of readers who get it right is 0.053 to 0.853 for the draft (2 of 5) and 0.478 to 1.000 for the revision (5 of 5). The intervals overlap, and Fisher's exact test comparing the two rounds gives p = 0.167. The test does not prove the revision is better in general; it found a specific defect, removed it, and saw no misreading afterwards, which is what a small test is for."
                ),
            },
            "code": {
                "title": "What a small reading test can and cannot show",
                "source": _CODE_CRITIQUE,
                "explanation": "The Clopper–Pearson lower limit shows how little a few readers prove. One of 3 readers right is compatible with a true share as low as 0.01; 3 of 3 with 0.29; 9 of 10 with 0.55; 20 of 20 with 0.83. Requiring the lower limit to exceed 0.7 with no misreadings needs 11 readers, whose lower limit is 0.715. Small tests find defects; they do not certify charts.",
            },
            "practice": [
                "In Step 5 of the build notebook, write spread_labels and use it to replace the legend of a multi-line chart of your own with direct labels; confirm with text_boxes that no labels overlap.",
                "Show a draft chart to three colleagues, ask an open question and a task question, and record their answers word for word. Classify each misreading using the list in this lesson.",
                "Compute the Clopper–Pearson interval for your reading test's result and write one sentence on what it does and does not show.",
                "Revise the chart to fix only the observed misreadings, then test it on three new readers and log the questions, answers and changes.",
            ],
            "build_step": 5,
        },
    ],
    "references": [
        {"title": "Fundamentals of Data Visualization (free book)", "url": "https://clauswilke.com/dataviz/"},
        {"title": "Data Visualization: A Practical Introduction (free book)", "url": "https://socviz.co/"},
        {"title": "W3C Web Content Accessibility Guidelines 2.2", "url": "https://www.w3.org/TR/WCAG22/"},
        {"title": "ColorBrewer: colour advice for maps and charts", "url": "https://colorbrewer2.org/"},
    ],
    "capstone": {'title': 'A visual argument from raw data to a recommendation', 'brief': 'Take a public dataset with a real decision attached and build a short sequence of charts that states the question, shows the comparison, quantifies uncertainty and names an action. Test the sequence on three readers, record what they concluded, and revise until the intended reading survives without you present.', 'deliverables': ['A one-page visual narrative of no more than five charts with source notes', 'A static, accessible version with alt text and colour-safe encodings', 'A critique log from three test readers with the resulting revisions', 'A short decision memo tied directly to the charts'], 'rubric': ['Each chart answers one stated question and earns its place', 'Encodings and axes are appropriate and honestly scaled', 'Uncertainty and limitations are visible without narration', 'Revisions respond to observed reader misunderstandings']},
    "notebook_title": "Charts that make an argument",
    "from_scratch": {
        "title": "Build a narrative chart builder",
        "summary": (
            "You build the decision logic behind a chart that tells a story, in Python and NumPy, and let Matplotlib do only the drawing: an encoding planner that assigns data fields to visual channels, aspect ratios chosen by banking to 45°, sRGB and CIELAB conversions with sequential and diverging palettes checked for contrast, direct labels and annotations placed without overlap, small multiples on a shared scale, error bars whose coverage you test by simulation, and a three-slide sequence with computed headlines and a collision check."
            "\n\n"
            "Writing each decision yourself turns design advice into checks you can run: you measure what a rainbow palette does to lightness, what free scales hide, how far a label moved, and whether any text on a slide overlaps or runs off the edge. You need Data Visualization Fundamentals (scales, contrast and honest axes), basic NumPy and Matplotlib, and the lessons on small multiples, annotation, colour and uncertainty."
        ),
        "notebook": {
            "path": "data-visualization-storytelling/build_from_scratch.ipynb",
            "title": "Build it from scratch: a narrative chart builder",
            "description": "A guided notebook in nine steps with 23 functions to write, and two exercises with two more, each checked against a hidden reference: channel assignment, banking to 45°, sRGB and CIELAB, Lab palettes with contrast checks, direct labels by isotonic regression (checked against scikit-learn), greedy annotation placement, shared-scale small multiples, error-bar coverage by simulation and a checked three-slide sequence on made-up checkout data, rebuilt on five fresh seeds.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "From data fields to visual channels",
                "goal": "Check whether a data type may use a channel, assign fields to the best free channel in order of importance, and choose bar orientation from the label widths and the width of the medium.",
                "you_write": ["channel_ok(kind, channel, n_levels=None)", "assign_channels(fields)", "bar_orientation(label_widths, plot_width, padding=0.2)"],
                "check": "Error rate, day and six regions become y position, x position and hue; with 12 regions the region moves to a facet grid. 'South Coast' is 59.7 pt wide, so a 230 pt phone plot (30.7 pt per bar) gets horizontal bars and a 650 pt laptop plot vertical ones.",
            },
            {
                "title": "Banking to 45°",
                "goal": "Compute the aspect ratio that draws the median segment at 45°, the mean segment angle for any aspect ratio, and the aspect ratio whose mean angle is 45° by bisection on a logarithmic scale.",
                "you_write": ["bank_median_slope(x, y)", "mean_abs_angle(x, y, aspect)", "bank_average_angle(x, y, low=1e-3, high=1e3, steps=60)"],
                "check": "On the made-up sunspot-like series the banked aspect is 0.071 (0.073 by mean angle): rising segments are drawn at 54.2° and falling ones at 38.6°, against 85.8° and 82.2° at the default shape; the slope measured on the drawn chart is 1.000.",
            },
            {
                "title": "Colour in a perceptual space",
                "goal": "Convert sRGB colours to CIELAB and back, flagging colours outside the sRGB gamut, and measure the lightness profile of Matplotlib colour maps.",
                "you_write": ["srgb_to_lab(colour)", "lab_to_srgb(lab)"],
                "check": "White is (100, 0, 0), #777777 has L* = 50.0 and #0072b2 has L* = 46.0; (50, 100, 0) is out of gamut and clips to #ff007b. Viridis's lightness rises from 15 to 91 at 11 steps, while jet's rises to 94 and falls back to 26.",
            },
            {
                "title": "Sequential and diverging palettes with contrast checks",
                "goal": "Build palettes by interpolating in Lab, centre a diverging scale on zero, choose black or white text for each cell, and check every colour against a white page.",
                "you_write": ["sequential_palette(light, dark, n)", "diverging_palette(low, high, n, mid=\"#f7f7f7\")", "centred_limits(values, centre=0.0)", "text_colour(fill)"],
                "check": "The Lab ramp from #f7fbff to #08306b falls in lightness steps of 12.8 to 13.0; between white and pure blue the sRGB ramp's last step is only 4.6. Four of the seven diverging colours reach 3 : 1 on white, and every label on the 60 heatmap cells reaches at least 5.10 : 1.",
            },
            {
                "title": "Direct labels that do not collide",
                "goal": "Move line-end labels the least total squared distance so that they keep their order, never overlap and stay inside the axis, by isotonic regression with pool adjacent violators.",
                "you_write": ["spread_labels(targets, gap, lo, hi)"],
                "check": "Your positions equal scikit-learn's isotonic regression in 20 random cases and no general optimiser does better; on the six regions the labels go from 7 overlapping pairs to none, with a largest move of 0.21 percentage points.",
            },
            {
                "title": "Annotations that avoid each other and the data",
                "goal": "Compute box overlaps, test whether a line segment crosses a box, and place annotations greedily at the first free candidate position around each anchor.",
                "you_write": ["overlap_area(a, b)", "segment_hits_box(p, q, box)", "place_annotations(anchors, sizes, area, obstacles=(), segments=(), gap=4.0, rings=3)"],
                "check": "Putting all four notes north-east leaves 3 crossed by a data line and 1 outside the plot; the greedy placement puts all 4 inside with no overlap and no crossing, confirmed on the text Matplotlib drew.",
            },
            {
                "title": "Small multiples on a shared scale",
                "goal": "Choose a balanced grid, compute shared axis limits, and measure how much of each panel a series fills with free and with shared scales.",
                "you_write": ["grid_shape(n, max_cols=4)", "shared_limits(series_list, include_zero=False, pad=0.05)", "panel_fill(series, limits)"],
                "check": "Six regions make a 2 × 3 grid. With free scales every panel is filled 0.909; with the shared scale the fills range from 0.224 (West) to 0.321 (North), and the two coastal regions peak on Saturday and Sunday while the inland ones peak on weekdays.",
            },
            {
                "title": "Error bars whose meaning you can state",
                "goal": "Compute the SD, SE, confidence-interval and prediction-interval half-widths of a sample, and simulate how often each interval contains its target.",
                "you_write": ["interval_half_widths(sample, level=0.95)", "coverage(kind, n, reps, level, seed)"],
                "check": "In 4,000 samples of 30 the 95 % CI covers the mean 0.956 of the time and the PI the next value 0.954, but a ±1 SE bar only 0.671; on the checkout data the 80 % PI is 8.5 times as wide as the SE, and the released regions are above it on 28 of 28 days after the release.",
            },
            {
                "title": "A slide sequence: headlines and collision checks",
                "goal": "Write headlines from the numbers, report overlapping and clipped text on a finished figure, and assemble the context, evidence and implication slides.",
                "you_write": ["headline(metric, before, after, unit, event, decimals=1)", "text_problems(boxes, frame)"],
                "check": "The draft slide reports a clipped headline and an overlap of North Coast and South Coast; the three finished 1280 × 720 slides report no problems, and the evidence headline reads 'Checkout error rate rose from 0.8% to 2.1% after release 4.2 reached North and East'.",
            },
        ],
        "outcome": "Three 1280 × 720 slides built from ten weeks of made-up checkout logs, each passing the overlap and clipping check, telling the story that release 4.2 coincided with a rise from 0.81 % to 2.09 % in the two released regions (about 127 extra failed checkouts a day) while the four untouched regions stayed at 0.81 % and 0.80 %; rebuilt unchanged on five fresh seeds, every slide again had no text problems and both annotations found a place.",
    },
}
