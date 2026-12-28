"""Course 1: Introduction to Data Science.

See ``datascience.academy.ml_courses`` for the detailed lesson format and
``from_scratch`` builds. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_UNCERTAINTY = '''import numpy as np

rng = np.random.default_rng(1)
# A simulated city: the one-way commute, in minutes, of every bike and bus commuter
bike = rng.lognormal(np.log(22), 0.3, 20_000)
bus = rng.lognormal(np.log(28), 0.3, 20_000)
print(f"true difference of medians, bus minus bike: {np.median(bus) - np.median(bike):.1f} minutes")

# 1,000 independent surveys of each size; each gives its own answer
for n in (10, 40, 160):
    answers = np.array([np.median(rng.choice(bus, n)) - np.median(rng.choice(bike, n)) for _ in range(1000)])
    low, high = np.percentile(answers, [2.5, 97.5])
    print(f"{n:>3} people per mode: middle 95% of the answers {low:5.1f} to {high:4.1f} min; "
          f"{np.mean(answers <= 0):5.1%} of surveys say the bus is no slower")
'''

_CODE_LIFECYCLE = '''import io
import pandas as pd

export = """respondent_id,submitted,mode,minutes
00012,2024-03-02,bike,20
00012,2024-03-05,bike,25
00031,2024-03-02,Bus,999
00047,2024-03-03,bus,35
00047,2024-03-03,bus,35
00058,2024-03-04,BUS ,30
00063,2024-03-04,bike,NA
00071,2024-03-06,cycling,15
"""
raw = pd.read_csv(io.StringIO(export), dtype=str, keep_default_na=False)     # acquire: text, untouched
naive = pd.to_numeric(raw["minutes"], errors="coerce")
print(f"acquired: {len(raw)} rows, mean minutes if we skip cleaning = {naive.mean():.1f}")

df = raw.sort_values("submitted", kind="stable").drop_duplicates("respondent_id", keep="last")
print(f"one row per respondent: {len(df)} rows")
df = df.assign(minutes=pd.to_numeric(df["minutes"], errors="coerce").mask(lambda m: m == 999),
               mode=df["mode"].str.strip().str.lower().replace({"cycling": "bike"}))
clean = df.dropna(subset=["minutes"])
print(f"cleaned: {len(clean)} rows with a usable time, mean = {clean['minutes'].mean():.1f}")
print("by mode:", clean.groupby("mode")["minutes"].median().to_dict())
print("raw export unchanged:", raw.shape == (8, 4) and raw.loc[2, "minutes"] == "999")
'''

_CODE_TYPES = '''import io
import pandas as pd

text = """respondent_id,postal_code,mode,minutes,satisfaction
00035,04201,bike,20,5
00258,04203,bus,30,4
00328,04205,bus,35,4
01129,04101,car,25,1
02745,04106,bike,15,5
"""
guessed = pd.read_csv(io.StringIO(text))                                   # types guessed
kept = pd.read_csv(io.StringIO(text), dtype={"respondent_id": str, "postal_code": str})
print("postal codes, guessed:", guessed["postal_code"].tolist())
print("postal codes, as text:", kept["postal_code"].tolist())
print("'mean respondent id':", guessed["respondent_id"].mean())

s = kept["satisfaction"]                                                   # ordinal: 1 = very unhappy ... 5 = very happy
print(f"satisfaction: median {s.median():.0f}, mean of the codes {s.mean():.1f}")
relabelled = s.replace({5: 10})                                            # same order, different gaps
print(f"coded 1, 2, 3, 4, 10 instead: median {relabelled.median():.0f}, mean {relabelled.mean():.1f}")

m = kept["minutes"]                                                        # ratio: a true zero
print(f"minutes: mean {m.mean():.0f}; the longest is {m.max() / m.min():.2f} times the shortest")
print("mode (nominal), counts:", kept["mode"].value_counts().sort_index().to_dict())
'''

_CODE_QUESTION = '''import numpy as np

rng = np.random.default_rng(4)
n = 4000
mode = rng.choice(["bike", "bus"], n, p=[0.45, 0.55])
distance = np.where(mode == "bike", 4.5, 7.0) * np.exp(rng.normal(0, 0.5, n))   # cyclists live closer
speed = np.where(mode == "bike", 16.0, 20.0)                                      # km/h while moving
fixed = np.where(mode == "bike", 4.0, 11.0)                                       # locking up; walking and waiting
minutes = (60 * distance / speed + fixed) * np.exp(rng.normal(0, 0.18, n))

def bus_minus_bike(low, high):
    """Median bus minutes minus median bike minutes for one-way distances in [low, high] km."""
    inside = (distance >= low) & (distance <= high)
    bus, bike = minutes[inside & (mode == "bus")], minutes[inside & (mode == "bike")]
    return np.median(bus) - np.median(bike), len(bike), len(bus)

for low, high in [(0, 100), (3, 10), (3, 5), (5, 7), (8, 10)]:
    gap, n_bike, n_bus = bus_minus_bike(low, high)
    print(f"{low:>2} to {high:>3} km: bus minus bike {gap:5.1f} min   (bike n = {n_bike:4}, bus n = {n_bus:4})")
'''

_CODE_ROLES = '''import statistics

# Ten survey rows: (respondent, one-way minutes). 999 is the survey team's code for "don't know".
rows = [("a", 20), ("b", 45), ("c", 999), ("d", 35), ("d", 35), ("e", 30),
        ("f", 15), ("g", 40), ("h", 999), ("b", 25)]

def every_row(rows):
    return [m for _, m in rows]

def without_codes(rows):
    return [m for _, m in rows if m != 999]

def latest_per_respondent(rows):
    latest = {}
    for respondent, m in rows:                 # a later row replaces an earlier one
        latest[respondent] = m
    return [m for m in latest.values() if m != 999]

registry = [  # (metric version, owner, definition)
    ("v0", "analyst, alone", every_row),
    ("v1", "survey team: 999 = don't know", without_codes),
    ("v2", "survey team + analyst: one answer per person", latest_per_respondent),
]
for version, owner, definition in registry:
    values = definition(rows)
    print(f"{version} ({owner:44}) n = {len(values):2}, median {statistics.median(values):5.1f}, mean {statistics.mean(values):6.1f}")
'''

_CODE_ETHICS = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(6)
n = 2000
people = pd.DataFrame({
    "district": rng.choice([f"04{area}0{d}" for area in (1, 2) for d in range(1, 7)], n),
    "age": rng.integers(18, 76, n),
    "mode": rng.choice(["walk", "bike", "bus", "car"], n, p=[0.12, 0.22, 0.30, 0.36]),
})
people["age_band"] = people["age"] // 10 * 10
people["area"] = people["district"].str[:3]

def exposure(columns, k=10):
    """Share of people who are unique, and share in a group smaller than k, on these columns."""
    size = people.groupby(columns)["age"].transform("size")
    return (size == 1).mean(), (size < k).mean()

for columns in (["district"], ["district", "mode"], ["district", "age"],
                ["district", "age", "mode"], ["area", "age_band", "mode"]):
    unique, small = exposure(columns)
    print(f"{' + '.join(columns):24} unique {unique:6.1%}   in a group under 10 {small:6.1%}")
'''

_CODE_REPRODUCIBILITY = '''import hashlib
import numpy as np
import pandas as pd

def fingerprint(df):
    """SHA-256 of a canonical CSV: sorted columns, sorted rows, fixed number format."""
    df = df[sorted(df.columns)].sort_values(sorted(df.columns))
    text = df.to_csv(index=False, float_format="%.10g", lineterminator="\\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

df = pd.DataFrame({"respondent_id": ["00035", "00258", "00328", "02745"],
                   "mode": ["bike", "bus", "bus", "bike"], "minutes": [20.0, 30.0, 35.0, 15.0]})
print("original           ", fingerprint(df))
print("rows reordered     ", fingerprint(df.iloc[::-1]))
print("columns reordered  ", fingerprint(df[["minutes", "mode", "respondent_id"]]))
print("one value changed  ", fingerprint(df.assign(minutes=[20.0, 30.0, 36.0, 15.0])))

def resampled_median(seed):
    rng = np.random.default_rng(seed)
    return float(np.median(rng.choice(df["minutes"].to_numpy(), size=(1000, 4)), axis=1).mean())

print("seed 7:", resampled_median(7), "| seed 7 again:", resampled_median(7), "| seed 8:", resampled_median(8))
'''

_CODE_TOOLKIT = '''import csv
import io
import sqlite3
import statistics
import pandas as pd

text = "mode,minutes\\nbike,20\\nbus,30\\nbike,25\\nbus,35\\nbus,25\\nbike,15\\ncar,25\\n"

groups = {}                                                   # 1. the standard library
for row in csv.DictReader(io.StringIO(text)):
    groups.setdefault(row["mode"], []).append(float(row["minutes"]))
print("python:", [(mode, len(v), statistics.mean(v)) for mode, v in sorted(groups.items())])

df = pd.read_csv(io.StringIO(text))                            # 2. pandas
table = df.groupby("mode")["minutes"].agg(["count", "mean"])
print("pandas:", [(mode, int(row["count"]), float(row["mean"])) for mode, row in table.iterrows()])

con = sqlite3.connect(":memory:")                              # 3. SQL, where data often live
df.to_sql("trips", con, index=False)
summary = con.execute("SELECT mode, COUNT(*), AVG(minutes) FROM trips GROUP BY mode ORDER BY mode").fetchall()
print("sqlite:", summary)
print(f"the database sent back {len(summary)} summary rows, not the {len(df)} trips")
print("medians, in Python:", {mode: statistics.median(v) for mode, v in sorted(groups.items())})
'''

SPEC = {
    "number": 1,
    "id": "introduction-to-data-science",
    "title": "Introduction to Data Science",
    "level": "Fundamental",
    "track": "Foundations",
    "description": (
        "Data science is the discipline of turning data into defensible answers: choosing a question, "
        "collecting and cleaning evidence, describing what happened, quantifying uncertainty, and "
        "communicating what the evidence does and does not support. This course maps the whole workflow "
        "before you touch a dataset, so later methods have a purpose."
    ),
    "prerequisites": ["None. Curiosity and basic computer literacy are enough."],
    "prerequisite_courses": [],
    "outcomes": [
        "Describe the stages of a data science investigation and what each stage produces",
        "Distinguish a question that data can answer from one that it cannot",
        "Recognise different data types and the analyses each one permits",
        "Explain why reproducibility, ethics and uncertainty belong in every analysis",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────
        {
            "title": "What data science is",
            "definition": "Data science is the practice of answering a question with data using transparent, reproducible methods and explicit uncertainty.",
            "application": "It combines statistical reasoning, programming, domain knowledge and communication, and the question decides which of these dominates.",
            "pitfall": "Treating data science as only model fitting ignores the question, the measurement process and the audience.",
            "objectives": [
                "Name the parts of a defensible answer (question, data and its changes, method, uncertainty, limits) and spot which one a given claim leaves out.",
                "Classify a question as descriptive, predictive or causal and state the evidence each kind needs.",
                "Write a one-sentence answer that gives the estimate, its interval and what the data cannot show, as answer_sentence does in Step 8 of the build.",
            ],
            "sections": [
                {
                    "title": "From a question to a defensible answer",
                    "body": (
                        "An answer is defensible when someone who doubts it can check it. That takes more than a correct calculation: the reader must be able to see which question was asked, which data were used and how they were changed, which method turned the data into a number, how much that number could vary, and what it does not cover. Leave out any one of these and the answer becomes a matter of trust."
                        "\n\n"
                        "Each part has a home in the build notebook of this course. Step 3 writes the question down with its population, unit, outcome, comparison and decision. Steps 1, 4 and 5 read, validate and clean the data, logging every change. Step 6 describes the groups with their counts and spread. Step 8 adds an interval and writes the report, and Step 7 attaches a provenance record so that the whole chain can be rerun."
                        "\n\n"
                        "None of these parts needs advanced mathematics, and in a real investigation most of the effort goes into them rather than into a model. A sophisticated model fitted to the wrong population, or to a table in which some people appear twice, gives a precise answer to a question nobody asked."
                    ),
                },
                {
                    "title": "Three kinds of question",
                    "body": (
                        "Most questions put to data are of three kinds, and each needs different evidence."
                        "\n\n"
                        "- Descriptive questions ask what is, or what happened: the median commute by bus in March 2024, or the share of respondents who cycle. They need a clearly defined population and careful measurement, and their main uncertainty comes from sampling.\n"
                        "- Predictive questions ask what will be observed for a new case: how long will a new resident's commute take? They are judged on data the method has not seen, and a good prediction need not explain anything.\n"
                        "- Causal questions ask what would happen if something changed: if this commuter switched from the bus to a bike, how much time would they save? They compare what happened with something that did not, so they need a design, such as a randomised experiment, or strong assumptions stated openly."
                        "\n\n"
                        "The same table can feed all three, which is why the question has to be named first. The build's survey answers a descriptive comparison: among respondents who commute 3 to 10 km, the bus group's median is 9.0 minutes above the bike group's. Read as a causal claim, that a commuter would save 9 minutes by switching, it overreaches: people chose their mode, and the bus passengers travel further, a median of 6.0 km against 4.6 km."
                    ),
                },
                {
                    "title": "Every answer has an uncertainty",
                    "body": (
                        "A survey is one of many samples that could have been drawn, and each sample gives a slightly different answer. The code below makes this visible. It builds a simulated city in which the true difference between the median bus and bike commutes is 5.9 minutes, then runs 1,000 surveys of each size. With 10 people per mode, the middle 95% of the survey answers runs from −1.4 to 13.8 minutes, and 5.6% of the surveys would report that the bus is no slower at all. With 160 people per mode the range narrows to 4.0 to 7.9 minutes."
                        "\n\n"
                        "In practice you have one survey, not a thousand, so the spread has to be estimated from the sample itself. Step 8 of the build uses the bootstrap: resample each group with replacement many times, recompute the difference each time, and take the middle 95% of the results as an interval. For the survey it gives 3.0 to 10.0 minutes around the estimate of 9.0."
                        "\n\n"
                        "An interval is not decoration. It tells the reader how far the number can be trusted, and it can change a decision: a leaflet may say that the bus is slower when the whole interval lies above zero, but not when the interval includes zero."
                    ),
                },
                {
                    "title": "Transparent by construction",
                    "body": (
                        "Transparency is easiest when it is a by-product of how the work is done rather than a task added at the end. Three habits achieve it."
                        "\n\n"
                        "1. Every change to the data is made by code, never by hand in a spreadsheet, so the code is a complete record of what was done.\n"
                        "2. Every decision a reader might question, such as a population boundary, a missing-value code or an excluded row, is written where it is applied, with its reason and, if it is not yours, its owner.\n"
                        "3. Every result is saved with what produced it: the data version, the code, the software and the random seed."
                        "\n\n"
                        "The build's run_investigation function shows the payoff. It takes only the raw text and a seed and rebuilds every number in the report. Run twice, it returns an identical report and an identical record; edit a single value in the raw text and the record's hashes change, so the edit cannot pass unnoticed."
                        "\n\n"
                        "Transparency does not make an analysis right. It makes its mistakes findable, by you or by anyone else, and that is the next best thing."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: eight commuters per group",
                "body": (
                    "A colleague has asked eight cyclists and eight bus passengers, all commuting 3 to 10 km, for their usual one-way time. The cyclists report 15, 20, 20, 21, 25, 25, 30 and 40 minutes; the bus passengers 20, 25, 30, 30, 30, 35, 40 and 45."
                    "\n\n"
                    "Describe first. With eight values the median is the average of the fourth and fifth: (21 + 25) / 2 = 23 minutes for the bike and (30 + 30) / 2 = 30 for the bus, a difference of 7 minutes. The quartiles give the spread: 20 to 26.25 minutes for the bike, 28.75 to 36.25 for the bus. The means, 24.5 and 31.9 minutes, tell the same story."
                    "\n\n"
                    "Then quantify. bootstrap_median_difference from Step 8 of the build, with 2,000 resamples and seed 0, gives a 95% interval of 0.0 to 17.0 minutes. Its lower end touches zero, so answer_sentence would add that these data do not show which mode is faster."
                    "\n\n"
                    "Finally, communicate: in this small sample the median bus commute was 7 minutes longer, but with eight people per group the true difference could plausibly be anything from none to 17 minutes. With the 145 cyclists and bus passengers of the build's survey, the same calculation gives 9.0 minutes with an interval of 3.0 to 10.0: more data, a narrower interval, a firmer answer."
                ),
            },
            "code": {
                "title": "How much one survey's answer can vary",
                "source": _CODE_UNCERTAINTY,
                "explanation": (
                    "In the simulated city the true gap between the median bus and bike commutes is 5.9 minutes. Surveys of 10 people per mode give answers whose middle 95% runs from −1.4 to 13.8 minutes, and 5.6% of them would report that the bus is no slower. With 40 people per mode the range is 2.3 to 10.0 minutes, and with 160 it narrows to 4.0 to 7.9; no survey of those sizes got the direction wrong. Each quadrupling of the sample roughly halves the width of the range, as the square-root rule for sampling error predicts."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, call bootstrap_median_difference on minutes_by_mode['car'] and minutes_by_mode['walk']. Why is the interval so wide, and may you publish it under the rule of Step 6?",
                "Classify each question as descriptive, predictive or causal, and name the data each needs: (a) what share of respondents cycle; (b) how long will a new resident's commute take; (c) would a bus lane shorten bus commutes?",
                "Change the sizes in the code above to 5 and 640 people per mode. Before running it, predict the width of the middle 95% of answers from the square-root rule, then check.",
                "Rewrite the claim 'cycling saves 9 minutes' so that it matches what the build's survey shows, using the sentence from answer_sentence and one limitation from the report of run_investigation.",
            ],
            "build_step": 8,
        },
        # ── 2 ────────────────────────────────────────────────────────────────
        {
            "title": "The data science lifecycle",
            "definition": "The lifecycle is a loop of question framing, data acquisition, cleaning, exploration, analysis, communication and review.",
            "application": "Naming the current stage keeps an investigation honest: exploratory charts are not confirmatory tests, and a cleaned file is not the original evidence.",
            "pitfall": "Skipping straight to modelling hides data-quality problems and makes results impossible to reproduce.",
            "objectives": [
                "List the stages of the lifecycle and the artefact each one hands to the next, using the commuting survey of the build as the example.",
                "Keep the raw data unchanged and make every cleaning change traceable through a log, as clean_survey does in Step 5 of the build.",
                "Recognise when a finding sends the work back to an earlier stage, such as the round-trip times that Exercise 1 of the build uncovers.",
            ],
            "sections": [
                {
                    "title": "The stages and what each one produces",
                    "body": (
                        "Each stage of the lifecycle is easier to manage when you know what it must hand to the next one. For the build's survey the hand-overs are:"
                        "\n\n"
                        "1. Question framing produces a written question with its population, unit, outcome, comparison and decision.\n"
                        "2. Acquisition produces the raw data exactly as received, here a CSV export of 417 lines, plus a note of where it came from.\n"
                        "3. Cleaning produces a clean table, one row per unit, and a log of every change and exclusion.\n"
                        "4. Exploration produces profiles, tables and charts that show what the data look like, including surprises.\n"
                        "5. Analysis produces the estimate that answers the question, with its uncertainty.\n"
                        "6. Communication produces a report that states the answer, its limits and how to reproduce it.\n"
                        "7. Review produces a list of what to check, fix or ask next."
                        "\n\n"
                        "Naming the artefacts makes a project easier to check and to share. A reviewer can ask for the raw export, the cleaning log or the record of how the estimate was computed, and each one should exist as a separate thing rather than being blended into one notebook that has been edited many times."
                    ),
                },
                {
                    "title": "Why it is a loop",
                    "body": (
                        "The stages are drawn as a circle because later stages keep sending work back to earlier ones. Exploration reveals a problem that cleaning missed; analysis shows that the question was too broad; review finds a fault in the acquisition. Treating the lifecycle as a straight line, finishing each stage once, is how such findings end up ignored."
                        "\n\n"
                        "The build notebook contains a small example. The single-column validation rules of Step 4 and the cleaning of Step 5 handle every planted fault except one: 8 respondents reported a round trip instead of a one-way time, and each of those values on its own is plausible. The problem only shows up when two columns are read together, as an implausibly slow implied speed, which Exercise 1 checks. That finding belongs to the review stage, but the fix belongs to cleaning, and the report has to change until it is made."
                        "\n\n"
                        "A loop is not an excuse for endless iteration. Each pass should have a reason, such as a new finding or a new question, and should be recorded, so that the final report can say what was changed after the first results were seen."
                    ),
                },
                {
                    "title": "Keeping the stages separate in code",
                    "body": (
                        "The clearest way to keep the stages honest is to give each one its own code and its own output, and never to let a later stage change an earlier stage's output."
                        "\n\n"
                        "- Keep the raw data read-only. In the build, read_csv_text returns new dictionaries, and clean_survey copies each row before changing it; the check rows == read_csv_text(RAW_TEXT) confirms that the raw rows are untouched after cleaning.\n"
                        "- Write each stage as a function with clear inputs and outputs: clean_survey takes raw rows and rules and returns clean rows and a log. A function can be rerun, tested and replaced; a sequence of edits in a spreadsheet cannot.\n"
                        "- Log what each stage did. The cleaning log of Step 5 has one entry per change, with its line, column, old value, new value and reason, so that every one of the 34 rows removed from the 416 can be accounted for.\n"
                        "- Chain the stages in one place. The build's run_investigation calls them in order and nothing else, which makes the whole investigation one call that anyone can repeat."
                    ),
                },
                {
                    "title": "Where the time goes and where errors hide",
                    "body": (
                        "Practitioners often say that most of the time in a data project goes into acquisition and cleaning rather than modelling. Whatever the exact share in your own work, those early stages are also where the most consequential errors hide, because their mistakes do not produce error messages: they produce plausible numbers."
                        "\n\n"
                        "The code below shows how large the effect can be on a tiny export of 8 rows. Averaged as received, the minutes come to 165.6, because the code 999, the survey's 'don't know', is read as a commute of more than 16 hours. After keeping one answer per respondent and treating 999 and NA as missing, 4 usable rows remain, with a mean of 26.2 minutes. Nothing crashed in the first calculation; it was simply wrong."
                        "\n\n"
                        "Three checks catch most such errors before they reach a report: count the rows and the units at every stage, profile every column before summarising it, and compare each summary with an independent calculation, as Step 6 of the build does by recomputing every statistic with pandas."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the survey's rows, stage by stage",
                "body": (
                    "Follow the build's survey through the lifecycle and count at every hand-over."
                    "\n\n"
                    "Acquisition delivers a CSV export of 417 lines: a header and 416 rows. Exploration, in the form of the profile of Step 2 and the rules of Step 4, finds 251 rule violations, 223 of them spelling variants of the travel mode, and a unit check finds 416 rows for only 400 respondents."
                    "\n\n"
                    "Cleaning keeps each respondent's latest answer, which replaces 16 rows, standardises 215 spellings, removes 10 typed units, turns 4 times coded 999 into missing values and excludes 18 rows that still break a rule. That leaves 382 rows, exactly one per respondent; the log accounts for all 34 rows removed, since 416 − 16 − 18 = 382."
                    "\n\n"
                    "Analysis selects the question's population, the 213 respondents who commute 3 to 10 km, and finds the median bus commute 9.0 minutes longer than the median bike commute, with a 95% interval of 3.0 to 10.0. Communication writes the report."
                    "\n\n"
                    "Review then finds the 8 round-trip times that no single-column rule caught. A speed rule chosen on this survey flags 6 of them and 1 genuine slow bus trip, and on a second survey wave it raises 6 false alarms: the loop goes back to cleaning, and the flagged rows become questions for the survey team rather than deletions."
                ),
            },
            "code": {
                "title": "What skipping the cleaning stage does to an average",
                "source": _CODE_LIFECYCLE,
                "explanation": (
                    "The export has 8 rows. Averaging its minutes immediately gives 165.6, because 999 is read as a time. Keeping each respondent's latest answer leaves 6 rows. Turning 999 and NA into missing values, and standardising Bus, BUS and cycling, leaves 4 rows with a usable time and a mean of 26.2 minutes; the medians are 20.0 minutes for the bike and 32.5 for the bus. The last line confirms that the raw table still holds its 999: each stage built a new table instead of editing the old one."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, find the cleaning log entries for the 4 times coded 999, look up their line numbers in RAW_TEXT, and confirm that the raw text still contains 999 on those lines.",
                "In the code above, drop the rows with a missing time before removing duplicates instead of after. Does the result change for these 8 rows? Describe a respondent for whom the order of the two stages would matter.",
                "Exercise 1 of the build finds round-trip times after the analysis is done. Say which stage the fix belongs to, and what the report must say if the fix is not made.",
                "Draw the lifecycle of an investigation from your own work or studies as a list of stages, and name the file or object that each stage hands to the next.",
            ],
            "build_step": 5,
        },
        # ── 3 ────────────────────────────────────────────────────────────────
        {
            "title": "Types of data and measurement scales",
            "definition": "Data can be numeric, categorical, ordinal, text, temporal or spatial, and each type supports different summaries.",
            "application": "Averaging an identifier or treating an unordered category as a number produces meaningless results.",
            "pitfall": "Assuming every numeric column is a measurement ignores encoded labels, zip codes and identifiers.",
            "objectives": [
                "Tell a column's storage type (text, number, date) apart from its measurement scale (nominal, ordinal, interval, ratio), using the profile of Step 2 of the build.",
                "Choose the summaries that a scale permits, and show with a relabelling why the mean of an ordinal code is not meaningful.",
                "Detect codes that look like numbers, such as identifiers, postal codes and missing-value codes, and keep them as text.",
            ],
            "sections": [
                {
                    "title": "Storage type is not meaning",
                    "body": (
                        "Every column has two kinds of type. Its storage type is how the computer holds the values: as text, as integers, as decimal numbers, as dates. Its measurement scale is what the values mean, and it decides which calculations make sense."
                        "\n\n"
                        "The two often disagree. A postal code such as 04203 consists of digits and can be stored as a number, but it names a place: adding or averaging postal codes means nothing, and storing them as numbers destroys the leading zero. A satisfaction score from 1 to 5 is stored as an integer, but the numbers only stand for ordered answers from 'very unhappy' to 'very happy'. A respondent identifier is a label that happens to be written in digits."
                        "\n\n"
                        "A profile, like the one Step 2 of the build computes, reveals the storage type: it counts how many values convert to numbers, look like dates or start with a zero. It cannot reveal the scale. In the build's survey, column_kind correctly marks the identifier and the postal code as codes, but it calls satisfaction a plain number. Only the data dictionary, written by the people who designed the survey, says that satisfaction is ordinal. That is why a profile is a starting point for questions to the data's owners, not a replacement for them."
                    ),
                },
                {
                    "title": "Four scales and the summaries they allow",
                    "body": (
                        "A common classification, introduced by the psychologist S. S. Stevens in the 1940s, distinguishes four scales of measurement:"
                        "\n\n"
                        "- Nominal values are names without order: the travel mode, a postal code. Counts, shares and the most common value make sense.\n"
                        "- Ordinal values are ordered, but the gaps between them are unknown: a satisfaction score, an education level. The median and other quantiles make sense as well.\n"
                        "- Interval values have equal gaps but no true zero: calendar dates, temperatures in degrees Celsius. Differences and means make sense, ratios do not.\n"
                        "- Ratio values have equal gaps and a true zero: minutes, kilometres, age. Everything above makes sense, including ratios such as twice as long."
                        "\n\n"
                        "A useful test of whether a summary suits a scale is to relabel the values in a way the scale allows and see whether the conclusion survives. For an ordinal score any relabelling that keeps the order is allowed. In the code below, recoding the top answer from 5 to 10 leaves the median at 4 but moves the mean from 3.8 to 5.8: the mean depended on an arbitrary choice of codes, the median did not. For a ratio scale only a change of unit is allowed, such as minutes to hours, and the ratio of two commutes stays the same."
                    ),
                },
                {
                    "title": "Time, text and place",
                    "body": (
                        "Three further kinds of data need care beyond the four scales."
                        "\n\n"
                        "Temporal data mixes scales. A date is a point on an interval scale: the 18th of March minus the 15th is 3 days, but no date is twice another. A duration, such as a commute of 30 minutes, is on a ratio scale. Dates also carry formats and time zones; storing them as YYYY-MM-DD text has the advantage that alphabetical order is also time order, which is why the build's rule for the submission date can compare text."
                        "\n\n"
                        "Text, such as a free answer to 'what would make you cycle more?', is not a scale at all until it is processed: counted, categorised by a person or a model, or searched for words. Short categorical text, like the 16 spellings of the travel mode in the build's survey, has to be standardised to a fixed set of categories before it can be counted."
                        "\n\n"
                        "Spatial data can be coordinates, which are numbers with a geometry (distances on a sphere, not on a flat plane), or codes for areas, such as postal districts, which are nominal. Areas also raise a privacy question, because a small area combined with a few other facts can identify a person, as the lesson on ethics shows."
                    ),
                },
                {
                    "title": "Codes that look like numbers",
                    "body": (
                        "The most common type errors come from codes that look like numbers. Four families are worth checking for in every new dataset:"
                        "\n\n"
                        "- Identifiers: respondent numbers, account numbers, product codes. Their only legitimate operations are equality and counting. The code below shows pandas reporting a mean respondent identifier of 899.0, a number that means nothing.\n"
                        "- Codes with leading zeros: postal codes, telephone numbers, some identifiers. Converting them to numbers silently drops the zero, so 04201 and 4201 become the same. profile_column counts such values, and column_kind marks any column containing them as a code.\n"
                        "- Missing-value codes: 999, −1 or 0 standing for 'don't know' or 'not asked'. They pass every type check, so only the data dictionary reveals them. In the build's survey, 4 answers of 999 minutes would raise the mean commute by almost 10 minutes if left in.\n"
                        "- Encoded categories: 1 for walk, 2 for bike and so on. Averaging them produces a number between categories that corresponds to nothing."
                        "\n\n"
                        "The safe default is to read every column as text, as read_csv_text does in Step 1 of the build, and convert only the columns whose scale you have confirmed."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: five survey answers, four scales",
                "body": (
                    "Five respondents answer the survey: modes bus, bike, bus, car and bus; satisfaction 2, 4, 4, 5 and 3; one-way times of 30, 18, 35, 25 and 40 minutes; two of them submitted on the 15th and the 18th of March."
                    "\n\n"
                    "The mode is nominal. The sensible summary is a count: bus 3, bike 1, car 1, so the most common mode is the bus, with a share of 3 / 5 = 60%. Asking for a 'mean mode' is meaningless."
                    "\n\n"
                    "Satisfaction is ordinal. Sorted, the scores are 2, 3, 4, 4, 5, so the median is 4: at least half the respondents are happy or very happy. The mean of the codes is 3.6, but it assumes that the step from 'neutral' to 'happy' is the same size as every other step, which nobody measured."
                    "\n\n"
                    "The time is a ratio: the mean is 29.6 minutes, the median 30, and it is meaningful to say that the 36-minute commute of a sixth respondent would be twice the 18-minute one."
                    "\n\n"
                    "The dates are on an interval scale: the second submission came 3 days after the first, but no date is twice another. Before computing anything, each column's scale was decided from what it measures, not from how it is stored."
                ),
            },
            "code": {
                "title": "Postal codes, identifiers and an ordinal score",
                "source": _CODE_TYPES,
                "explanation": (
                    "Left to guess, pandas reads the postal codes as the numbers 4201, 4203, 4205, 4101 and 4106, losing every leading zero, and reports a mean respondent identifier of 899.0. Satisfaction has a median of 4 and a mean of 3.8. Recoding the top answer from 5 to 10 keeps the order, and the median stays 4, but the mean jumps to 5.8: it depended on an arbitrary choice of codes. Minutes have a true zero, so the ratio of 2.33 between the longest and the shortest commute is meaningful, and the nominal mode is summarised by counts."
                ),
            },
            "practice": [
                "Run Step 2 of the build notebook and list, for each of the eight columns, its kind from column_kind and its scale from DATA_DICTIONARY. For which columns do they disagree, and why can no profile settle it?",
                "Add a column commute_band with the values short, medium and long to the code above. Which scale is it, and which of value_counts, median and mean may you report for it?",
                "Name two codes hidden inside numeric columns in data you have used or can imagine, and say how the counts returned by profile_column would help you find each one.",
                "Explain why a temperature in degrees Celsius is on an interval scale but not a ratio scale, and what that means for the sentence 'today is twice as warm as yesterday'.",
            ],
            "build_step": 2,
        },
        # ── 4 ────────────────────────────────────────────────────────────────
        {
            "title": "Asking an answerable question",
            "definition": "An answerable question names the population, the outcome, the comparison or estimand, and the decision it informs.",
            "application": "Turning a vague request such as “improve retention” into “is churn lower among customers who used feature X?” makes the data requirements concrete.",
            "pitfall": "A question written after seeing the results is exploratory, not confirmatory, and must be labelled that way.",
            "objectives": [
                "Rewrite a vague request as a question with a population, a unit of observation, an outcome, a comparison and a decision, and check it with check_question from Step 3 of the build.",
                "Show, with the code below, how the answer to 'is the bus slower?' depends on the population chosen.",
                "Label a question confirmatory or exploratory according to when it was written, and explain why the label matters.",
            ],
            "sections": [
                {
                    "title": "From a request to a question",
                    "body": (
                        "Requests arrive vague: 'is cycling faster?', 'are people happy with the buses?'. Each is a reasonable thing to wonder, but data cannot answer it until five things are decided."
                        "\n\n"
                        "1. Population: who or what the answer is about. Commuters in Riverton who answered the March 2024 survey and travel 3 to 10 km, not everyone, everywhere.\n"
                        "2. Unit of observation: what one row stands for. Here, one respondent describing their usual commute.\n"
                        "3. Outcome: what is measured, and how. Self-reported, door-to-door minutes, one way.\n"
                        "4. Comparison, or estimand: the single number that answers the question. The median for the bus minus the median for the bike.\n"
                        "5. Decision: what the answer will be used for. Whether the council's travel advice may present cycling as the faster option for such trips."
                        "\n\n"
                        "Writing these down changes what you do next. The population tells you which rows to keep, the unit tells you how to handle duplicates, the outcome tells you which column to clean, the comparison tells you which statistic to compute, and the decision tells you how precise the answer needs to be. check_question in Step 3 of the build returns the parts that are still missing; the vague 'is cycling faster?', given only an outcome, misses four."
                    ),
                },
                {
                    "title": "The unit of observation",
                    "body": (
                        "The unit of observation is the thing one row should describe: a person, a trip, a household, a day. A table rarely arrives at the unit the question needs, and mismatches in either direction distort the answer."
                        "\n\n"
                        "When there are more rows than units, some units count more than once. The build's survey has 416 rows but 400 respondents, because 16 people answered twice, usually to correct a time. Analysed row by row, those 16 people would weigh double in every summary. unit_check in Step 3 finds them by counting rows per identifier, and keep_latest in Step 5 keeps one answer each."
                        "\n\n"
                        "When the unit is finer than the rows, the data cannot answer the question at all. A table of average commute times per district cannot tell you whether individual cyclists are faster than individual bus passengers, because the people have been averaged away. Concluding something about individuals from group averages is known as the ecological fallacy."
                        "\n\n"
                        "The unit also decides what 'n' means. In the build, n = 67 for the bike group is 67 people, each with one usual commute. If the data were trip diaries with ten trips per person, 670 trips would not carry the information of 670 independent people, and an interval computed as if they did would be too narrow."
                    ),
                },
                {
                    "title": "Choosing the population and the comparison",
                    "body": (
                        "The population is a choice, and it can change the answer more than any calculation. In the code below, a simulated city where cyclists live closer to work than bus passengers gives a median bus commute 11.1 minutes longer than the bike commute over all distances, but only 6.5 minutes longer for trips of 3 to 10 km. Within narrower bands the gap shrinks again, from 4.5 minutes at 3 to 5 km to 0.8 at 8 to 10 km, for a different reason: the bus loses 7 minutes to walking and waiting, then travels faster than a bike, so its handicap really does fall with distance. Compared at similar distances, the mode is worth a few minutes; most of the overall 11.1 came from comparing longer bus trips with shorter bike trips."
                        "\n\n"
                        "A variable that influences both the group someone is in and their outcome, as distance does here, is called a confounder. Restricting the population to a band of distances is the simplest way to reduce its influence; comparing within several narrow bands, called stratifying, goes further. Neither removes it entirely: within 3 to 10 km, the build's bus passengers still travel a median of 6.0 km against 4.6 km for the cyclists, and the report says so."
                        "\n\n"
                        "The comparison needs the same care. A difference of medians, as in the build, describes typical commutes and resists a few very long ones; a difference of means is pulled by them; a share of commutes over 30 minutes answers yet another question. Choose the statistic that matches the decision, and name it before computing it."
                    ),
                },
                {
                    "title": "Confirmatory or exploratory",
                    "body": (
                        "A question written before anyone has looked at the results is confirmatory: the data are a test of it. A question chosen after looking is exploratory: the data suggested it, so the same data cannot fairly test it."
                        "\n\n"
                        "The distinction matters because looking is itself a search. An analyst who tries ten subgroups and reports the one with the most striking difference has, without intending to, run ten comparisons and kept the luckiest. Even when nothing real is going on, one of ten comparisons will often look convincing by chance. The more choices that are made after seeing the data, such as which population, which outcome or which outliers to drop, the more room chance has."
                        "\n\n"
                        "Exploratory questions are valuable: they are where new ideas come from. They just need to be labelled, and confirmed on new data before anyone relies on them. The build records this in the question itself. QUESTION carries a label and a flag saying whether it was written before the results, and check_question reports a problem when a question claims to be confirmatory without that flag. Formal pre-registration, in which the question and the analysis plan are filed publicly before the data are collected, takes the same idea further."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the same survey, two populations",
                "body": (
                    "Take the 382 clean respondents of the build's survey and compare the bus with the bike in two populations."
                    "\n\n"
                    "Over all distances there are 116 bus passengers and 87 cyclists. Their median commutes are 30.5 and 20.0 minutes, a difference of 10.5 minutes, and bootstrap_median_difference with seed 0 gives a 95% interval of 5.0 to 15.0. But their median distances differ just as clearly: 6.95 km for the bus and 4.4 km for the bike. Part of the 10.5 minutes is simply the bus passengers' longer journeys."
                    "\n\n"
                    "Within the question's population, the 213 respondents who travel 3 to 10 km, there are 78 bus passengers and 67 cyclists. The difference of medians is 9.0 minutes, with an interval of 3.0 to 10.0, and the distance gap has narrowed to 6.0 km against 4.6 km."
                    "\n\n"
                    "Both numbers are correct calculations; they answer different questions. Only the second matches the council's decision, which concerns trips of 3 to 10 km, and only the second was written down before the results were seen. Reporting whichever of the two looked more striking would turn a confirmatory question into an exploratory one."
                ),
            },
            "code": {
                "title": "The population decides the answer",
                "source": _CODE_QUESTION,
                "explanation": (
                    "In the simulated city cyclists live closer to work. Over all distances the median bus commute is 11.1 minutes longer than the bike's; restricted to 3 to 10 km, the gap falls to 6.5 minutes. Within bands it keeps falling, 4.5 minutes at 3 to 5 km, 2.9 at 5 to 7 km and 0.8 at 8 to 10 km, because the bus spends 7 more minutes walking and waiting but then moves faster, so its handicap shrinks with distance. At comparable distances the mode is worth a few minutes; the rest of the 11.1 came from comparing different distances. Narrow bands also shrink the groups: only 135 cyclists ride 8 to 10 km."
                ),
            },
            "practice": [
                "Pass {'outcome': 'commute time'} to check_question in Step 3 of the build notebook. Then write a complete question dictionary about commuting in your own town and check that it returns an empty list.",
                "Change the bands in the code above to (3, 6) and (6, 10). Before running it, predict which band shows the larger gap and why.",
                "In Step 3, unit_check finds 416 rows for 400 respondents. Explain what would happen to the bike group's n and median in Step 6 if keep_latest were skipped, then check by running the pipeline without it.",
                "After seeing the chart in Step 6, someone asks whether cars are faster than bikes for 3 to 10 km. Write that question with its label, and say what a confirmatory answer would require.",
            ],
            "build_step": 3,
        },
        # ── 5 ────────────────────────────────────────────────────────────────
        {
            "title": "Roles and collaboration",
            "definition": "Data work is collaborative: domain experts, engineers, analysts, modellers and decision-makers each hold part of the context.",
            "application": "Recording who defined a metric and who approved a transformation prevents later disagreements about what a number means.",
            "pitfall": "Treating the analyst as the only source of truth lets technical choices override domain knowledge.",
            "objectives": [
                "Name the roles in a data investigation and the context each one holds, using the commuting survey of the build as the example.",
                "Record a validation rule or metric definition with an owner, a version and a reason, as RULES does in Step 4 of the build.",
                "Show, with the code below, how undocumented definitions give different answers from the same rows.",
            ],
            "sections": [
                {
                    "title": "Who holds which part of the context",
                    "body": (
                        "No single person knows everything an investigation needs. In the build's commuting survey the context is spread across several roles:"
                        "\n\n"
                        "- The survey team designed the questionnaire. They know that 999 means 'don't know', that only adults were invited, and that the survey closed on 31 March.\n"
                        "- The transport planner is the domain expert. They know which four modes the council plans for, and that a one-way commute of more than three hours is implausible in Riverton.\n"
                        "- A data engineer maintains the export. They know why some rows appear twice and what happens when someone submits the form again.\n"
                        "- The analyst turns the question into code and numbers, and is usually the first to notice when the data contradict what everyone believed.\n"
                        "- The decision-maker, here the council's communications team, knows what the answer will be used for and how precise it must be.\n"
                        "- The respondents are not in the room, but their interests are, which is the subject of the next lesson."
                        "\n\n"
                        "In small projects one person may play several roles. The roles still exist, and naming them tells you whom to ask when a number looks wrong."
                    ),
                },
                {
                    "title": "Definitions are shared, versioned artefacts",
                    "body": (
                        "Most disagreements about numbers are disagreements about definitions. 'Average commute time' sounds unambiguous until someone asks whether answers of 999 count, whether a respondent who answered twice counts twice, and whether the time is one way or a round trip."
                        "\n\n"
                        "The code below computes the same metric from the same ten rows under three definitions. The analyst's first version averages everything and reports 224.3 minutes. The survey team's rule about 999 brings the mean to 30.6. Counting each respondent once brings it to 27.5. Each version is a correct calculation of a different definition."
                        "\n\n"
                        "The remedy is to treat definitions as artefacts that are written down, owned and versioned, like code. A definition records what is included and excluded, who agreed to it, when, and why. The validation rules of Step 4 of the build are definitions of this kind: each rule in RULES names its owner, the survey team or the transport planner, and its reason. When a number in a report is questioned, the definition and its owner are the first things to look up, and a change to a definition becomes a new version, not a silent edit."
                    ),
                },
                {
                    "title": "Decision records and review",
                    "body": (
                        "Many choices in an analysis are judgement calls: excluding a row, merging two categories, choosing a population. A short decision record makes each one reviewable. It needs only five lines: what was decided, who decided it, when, why, and which alternative was rejected."
                        "\n\n"
                        "The build keeps two kinds of record automatically. The cleaning log of Step 5 records every change to every row with its reason, such as '999 is the survey's code for don't know' or 'excluded: age below 18'. The rules record their owners. What the code cannot record is the discussion behind a rule, so a sentence in the project's notes or in the code next to the rule is worth writing whenever a rule was disputed."
                        "\n\n"
                        "Review is the other half of collaboration. A second person reading the code and the log catches errors that the author cannot see, because the author reads what they meant rather than what they wrote. Reviews work best when they are routine rather than a sign of distrust, and when the reviewer can rerun everything, which is one more reason to keep the analysis in code that runs from the raw data in one call."
                    ),
                },
                {
                    "title": "Talking across roles",
                    "body": (
                        "Each role speaks a slightly different language, and much of an analyst's value lies in translation."
                        "\n\n"
                        "With domain experts, ask concrete questions about concrete rows rather than general ones. 'Is a 999-minute commute possible?' gets a better answer than 'are there data problems?', and showing the 4 lines of the raw export where it occurs is better still. Experts often know about codes, changes of procedure and special cases that no profile can reveal."
                        "\n\n"
                        "With decision-makers, lead with the answer and its uncertainty in their terms, then the limits. 'For trips of 3 to 10 km, the median bus commute in the survey was about 9 minutes longer than the median bike commute, and plausibly between 3 and 10 minutes longer' is more useful to them than a table of quartiles, provided the table is available for anyone who asks."
                        "\n\n"
                        "With engineers, agree on interfaces: the columns and types of an export, what a missing value looks like, how duplicates arise. Many of the faults in the build's survey, such as typed units and double submissions, are cheaper to prevent in the form or the export than to clean afterwards."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what 999 does to the average",
                "body": (
                    "In the build's survey, the analyst has kept each respondent's latest answer, which leaves 400 rows, and parsed the minutes column. 394 rows have a number; 6 are missing (empty, NA or n/a)."
                    "\n\n"
                    "Without talking to the survey team, an analyst would average all 394 numbers and report a mean commute of 40.8 minutes. The survey team's data dictionary says that 999 means 'don't know', and 4 respondents gave it. Removing those 4 values leaves 390, with a mean of 31.0 minutes. Four answers out of 394, about 1%, moved the mean by almost 10 minutes, because each of them adds roughly 970 minutes too many. The median is 29 minutes either way, which is one reason to report it alongside the mean."
                    "\n\n"
                    "The transport planner's rule, that a one-way commute above 180 minutes is implausible, would also have flagged those 4 values, as Step 4 shows, but it would not have said what they meant. Only the survey team could say that they were 'don't know' answers rather than typing errors, which tells the analyst to treat them as missing rather than to guess a corrected value. That is the reason RULES records an owner for each rule: when a value breaks a rule, the owner is the person who can explain it."
                ),
            },
            "code": {
                "title": "One metric, three definitions",
                "source": _CODE_ROLES,
                "explanation": (
                    "The same ten rows give three answers. The analyst working alone, version v0, averages every value and reports a median of 35.0 and a mean of 224.3 minutes. Adding the survey team's rule that 999 means don't know, version v1, leaves 8 values with a median of 32.5 and a mean of 30.6. Agreeing also that each respondent counts once, keeping their latest answer, version v2 leaves 6 values with a median and mean of 27.5. None of the arithmetic is wrong; the definitions differ, which is why each version records its owner."
                ),
            },
            "practice": [
                "In Step 4 of the build notebook, list the owner and reason of every rule that the raw export breaks. Which owner would you ask about the 4 answers submitted in April, and what exactly would you ask?",
                "Add a version v3 to the registry in the code above that also excludes times over 180 minutes, with its owner. Does it change the result for these rows, and why?",
                "Write a five-line decision record for excluding rows with an impossible age in clean_survey: what was decided, by whom, when, why, and which alternative was rejected.",
                "List three questions you would ask the survey team before trusting the minutes column, and say which build function's output prompted each one.",
            ],
            "build_step": 4,
        },
        # ── 6 ────────────────────────────────────────────────────────────────
        {
            "title": "Ethics, privacy and consent",
            "definition": "Ethical data work minimises harm, respects consent, protects identities and considers who bears the consequences of a conclusion.",
            "application": "Before sharing a table, ask whether small groups could be re-identified and whether the data were collected for this purpose.",
            "pitfall": "Removing a name column is not anonymisation; combinations of quasi-identifiers can still identify people.",
            "objectives": [
                "Explain consent and purpose limitation, and decide whether a dataset may be reused for a new question.",
                "Measure re-identification risk by counting how many people share each combination of quasi-identifiers, as rare_combinations does in Step 6 of the build.",
                "Protect published results with suppression and generalisation, and recognise a differencing attack on two published tables.",
            ],
            "sections": [
                {
                    "title": "Consent and purpose",
                    "body": (
                        "People who answer a survey agree to a particular use of their answers, usually described on the first page: 'to plan transport in Riverton', for example. Using the same answers for something else, such as a study of residents' health or a marketing campaign, may break that agreement even if every technical safeguard is in place. Many data-protection laws, the European Union's General Data Protection Regulation among them, restrict the reuse of personal data for purposes incompatible with those for which it was collected."
                        "\n\n"
                        "Two practical habits follow. Before using a dataset, find out what the people in it were told and agreed to, and whether the new question falls within it; if you cannot find out, treat that as a reason to ask, not as permission. And collect or keep only what the question needs. The build's survey records age and postal district; if the question never uses them, the safest copy of the data is one without them."
                        "\n\n"
                        "Consent is not the only consideration. Data about people who never consented, such as records collected by an employer, or data that can affect people who are not in it, such as a model applied to a whole neighbourhood, raise the same question in a harder form: who could be harmed by this analysis, and have they had any say?"
                    ),
                },
                {
                    "title": "Quasi-identifiers",
                    "body": (
                        "Removing names does not make data anonymous. A quasi-identifier is an attribute that is harmless on its own but, combined with others, can single out a person: a postal district, an age, a travel mode, a job title. Someone who knows a neighbour's district, age and that they cycle to work can often find the one row that matches, and with it everything else that row contains."
                        "\n\n"
                        "The risk can be measured. For each combination of quasi-identifiers, count how many people share it. People in a group of one are unique; people in small groups are exposed. In the code below, 2,000 simulated residents are never unique by district and mode alone, but adding their exact age puts every one of them in a group of fewer than 10, and district, age and mode together make 45.1% unique."
                        "\n\n"
                        "The build's survey is smaller, which makes things worse. rare_combinations in Step 6 finds that by postal district alone no respondent is in a group of fewer than 10, but by district and age all 382 are, and 222 of them, 58%, are unique: the only respondent of their age in their district. The file has no names and still singles out more than half of its respondents to anyone who knows two facts about them. That is why the build's report publishes only summaries of groups, and why even the groups are checked."
                    ),
                },
                {
                    "title": "Publishing groups, not people",
                    "body": (
                        "Three techniques protect people in published results, and they are usually combined."
                        "\n\n"
                        "- Suppression withholds any figure that describes fewer than k people. Riverton's council uses k = 10, so suppress_small_groups in Step 6 of the build replaces the walkers' statistics by None: only 5 people walk 3 to 10 km, and their median time would describe identifiable individuals. The chart leaves that group out as well, because a dot per person reveals even more than a median.\n"
                        "- Generalisation coarsens quasi-identifiers before publishing: ten-year age bands instead of ages, an area instead of a postal district. In Exercise 2 of the build, generalising age and district shrinks the number of respondents in groups of fewer than 10 from 382 to 13.\n"
                        "- Consistency between tables matters as much as each table. Two tables that are each safe can reveal a person when subtracted from one another, as the worked example shows. Publishing from a fixed set of tables, suppressing complementary cells and rounding counts all reduce this risk."
                        "\n\n"
                        "A group that is too small to publish is still too small after someone asks nicely, and requests for 'just one more breakdown' are how most accidental disclosures happen."
                    ),
                },
                {
                    "title": "Who bears the consequences",
                    "body": (
                        "Privacy is one part of ethics; the consequences of conclusions are another. A finding that 'buses are slow' might lead the council to cut a bus route, and the people affected would be those who depend on it, often people without a car or a bike. A conclusion can harm people who never appeared in the data."
                        "\n\n"
                        "Some questions make the consequences easier to see before publishing:"
                        "\n\n"
                        "- Who answered, and who did not? An online survey in March misses people without internet access and people too busy to answer, and the people missed may be exactly those most affected by the decision.\n"
                        "- Is a group small or absent because it is rare, or because the collection excluded it? The 5 walkers in the build's population might be few because few people walk 3 to 10 km, or because walkers were less likely to take part.\n"
                        "- Could a correct result be misread in a way that harms a group? 'The bus is 9 minutes slower' could be read as 'bus users are wasting time', which is not what the data show.\n"
                        "- Who will be able to question the result? A report that states its limits, as the build's report does, gives them something to work with."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: two harmless tables reveal one person",
                "body": (
                    "Suppose the council publishes, for postal district 04203, the number of respondents and their mean one-way commute: 12 respondents, mean 31.0 minutes. Twelve is above the threshold of 10, so the table passes the suppression rule."
                    "\n\n"
                    "A month later, a different team publishes a breakdown 'excluding cyclists' for the same district: 11 respondents, mean 32.0 minutes. This table also passes the rule."
                    "\n\n"
                    "Anyone with both tables can recover the excluded person's answer. The total minutes of all 12 respondents are 12 × 31.0 = 372; the total of the 11 non-cyclists is 11 × 32.0 = 352. The difference, 372 − 352 = 20 minutes, is the commute of the single cyclist in district 04203, and in a district where people know their neighbours, that cyclist may be easy to name. Neither table broke the rule; together they published one person's answer."
                    "\n\n"
                    "The defences follow from the arithmetic. Check every new table against those already published, since a difference of two published groups is itself a group, here of size 1. Publish only from a fixed set of breakdowns agreed in advance. Or perturb the published figures slightly, by rounding counts and means, so that a difference of two tables no longer gives an exact answer."
                ),
            },
            "code": {
                "title": "How quickly ordinary facts single people out",
                "source": _CODE_ETHICS,
                "explanation": (
                    "Among 2,000 simulated residents, nobody is unique by district alone or by district and mode, and every such group has at least 10 people. Adding the exact age makes 5.7% unique and puts everyone in a group smaller than 10; district, age and mode together make 45.1% unique. Coarsening to the area, a ten-year age band and the mode brings the unique share down to 0.1%, with 1.4% of people in groups under 10."
                ),
            },
            "practice": [
                "In Step 6 of the build notebook, compute rare_combinations on the clean rows for postal_code and satisfaction. Could the satisfaction score act as a quasi-identifier here, and when would it?",
                "Change generalise in Exercise 2 of the build to use twenty-year age bands and report how many respondents remain in groups of fewer than 10 by postal code, age and mode.",
                "The council wants to give the clean survey to a university for a study of residents' health. Write the questions you would ask about consent and purpose before agreeing.",
                "In the worked example, propose a publication rule that would have stopped the attack, and say what useful information the rule would cost.",
            ],
            "build_step": 6,
        },
        # ── 7 ────────────────────────────────────────────────────────────────
        {
            "title": "Reproducibility and versioning",
            "definition": "Reproducibility means another person can rerun the analysis on the same data and obtain the same result.",
            "application": "Save the dataset version, the transformation recipe, the software versions and the random seeds with every result.",
            "pitfall": "A screenshot of a chart is not evidence of an analysis; without the code and data version it cannot be checked.",
            "objectives": [
                "List the four things a result depends on (data, code, environment, randomness) and record each in a provenance record, as provenance_record does in Step 7 of the build.",
                "Compute a SHA-256 fingerprint of a dataset in a canonical form, and explain why the row order and the number format must be fixed first.",
                "Distinguish reproducing a result from replicating it, and say what each one shows.",
            ],
            "sections": [
                {
                    "title": "What a result depends on",
                    "body": (
                        "Every number in a report is the output of a calculation with four kinds of input. To rerun it and get the same number, all four must be pinned down."
                        "\n\n"
                        "1. The data: the exact version of the raw input, not 'the survey file', which may have been re-exported since.\n"
                        "2. The code: every step from the raw input to the number, including the cleaning, in a version that can be retrieved.\n"
                        "3. The environment: the language and library versions, because a new version can change a default, a rounding or an algorithm.\n"
                        "4. The randomness: the seed of every random step, such as a bootstrap or a random split, because otherwise every run draws different random numbers."
                        "\n\n"
                        "A provenance record stores all four next to the result. The one built in Step 7 of the build holds the hash of the raw text, the hash of the clean table, the number of rows in and out, the list of pipeline steps, the seed and the versions of Python, NumPy and pandas. The record does not store the code itself; version control does that, and the record can include the identifier of the code version that was used."
                    ),
                },
                {
                    "title": "Fingerprints: hashes and canonical forms",
                    "body": (
                        "A cryptographic hash function such as SHA-256 turns any text or file into a fixed-length fingerprint of 64 hexadecimal characters. The same input always gives the same fingerprint, any change to the input, even one character, gives a completely different one, and finding two different inputs with the same fingerprint is, for practical purposes, impossible. Comparing two fingerprints is therefore a reliable way of checking whether two datasets are identical, without comparing them value by value."
                        "\n\n"
                        "A hash compares bytes, not meaning, so two tables with the same content written differently get different hashes. Before hashing a table, write it in a canonical form: rows in a fixed order, columns in a fixed order, numbers in a fixed format, missing values written one way. canonical_csv in Step 7 of the build sorts the rows by respondent and writes every number with the format .10g, so 25.0 and 25 become the same text. The code below shows the effect: reversing the rows or reordering the columns leaves the fingerprint unchanged, while changing one time from 35 to 36 minutes changes it completely."
                        "\n\n"
                        "Software versions belong in the record but outside the hash. They differ between a laptop, a server and a browser, and that difference should not make identical data look different."
                    ),
                },
                {
                    "title": "Seeds and other hidden inputs",
                    "body": (
                        "Random numbers in programs are generated by an algorithm from a starting value called the seed. The same seed gives the same sequence of 'random' numbers, so a random step with a recorded seed can be repeated exactly. In the code below, resampling with seed 7 returns 24.8825 every time, and seed 8 returns 25.3675."
                        "\n\n"
                        "Seeding is not a trick for getting a favourable result. Trying seeds until the interval looks good is a form of the search problem described in the lesson on questions. The point is the opposite: to fix the randomness once, before looking, so that anyone can repeat the run, and then to check that the conclusion does not depend on the seed. In Step 8 of the build, seeds 0, 1, 2 and 3 all give the interval 3.0 to 10.0 minutes."
                        "\n\n"
                        "Other inputs hide in similar ways and deserve the same treatment:"
                        "\n\n"
                        "- the current date or time, for example in 'the last 30 days';\n"
                        "- the order of rows returned by a database without an ORDER BY clause;\n"
                        "- files read from a folder in whatever order the operating system lists them;\n"
                        "- settings changed by hand in a notebook and never written into the code."
                    ),
                },
                {
                    "title": "Reproduced is not the same as right",
                    "body": (
                        "Reproducibility, in the sense used here, means that the same data and the same code give the same result. It is a minimum standard, and it says nothing about whether the result is correct: a pipeline that averages 999 as a commute time will reproduce the same wrong average every time."
                        "\n\n"
                        "Two stronger checks build on it. Replication asks whether a new, independent dataset, collected the same way, gives a similar answer. The build does a small version of this when it runs the same code on a second simulated survey wave: the first wave gives a bus–bike difference of 9.0 minutes (interval 3.0 to 10.0), the second 5.0 minutes (interval 2.0 to 10.0). The answers differ, but each interval contains the other wave's estimate, which is what sampling variation alone would produce. Robustness asks whether reasonable alternative choices, such as a different population boundary or a different treatment of outliers, lead to the same conclusion."
                        "\n\n"
                        "A result that is reproducible, replicates and is robust deserves more confidence than one that is merely reproducible. But without reproducibility the other two cannot even be attempted, because nobody can tell exactly what the original result was."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the survey's provenance record",
                "body": (
                    "Step 7 of the build produces this record for the commuting survey:"
                    "\n\n"
                    "- raw data SHA-256 beginning f9f3a20ac02c4307, from 416 rows;\n"
                    "- clean data SHA-256 beginning a0f98ee5dca93b73, for 382 rows;\n"
                    "- seed 0, with 2,000 bootstrap resamples;\n"
                    "- the six pipeline steps, from read_csv_text to bootstrap_median_difference;\n"
                    "- the versions of Python, NumPy and pandas that ran it."
                    "\n\n"
                    "Three checks show what the record can do. Cleaning the raw text a second time produces a clean table with the same hash, so the cleaning is deterministic. Shuffling the clean rows produces the same canonical hash, so the fingerprint depends on the content, not the order. Changing one cyclist's time in the raw text from 15 to 45 minutes changes both hashes, and the answer moves from 9.0 to 8.0 minutes. Someone holding the record and a copy of the data can therefore tell in a second whether their copy is the one the report used."
                    "\n\n"
                    "The record does not prove that the data are true: a wrong value entered by a respondent has a perfectly stable hash. It proves only which data and which steps produced the reported numbers, and that is exactly what a later reader needs in order to check them."
                ),
            },
            "code": {
                "title": "Fingerprinting a table and seeding a random step",
                "source": _CODE_REPRODUCIBILITY,
                "explanation": (
                    "The four-row table has the fingerprint 9b6aaaf82fe7668e. Reversing its rows or reordering its columns leaves the fingerprint unchanged, because the function sorts both before hashing. Changing one time from 35 to 36 minutes gives f63f16daee9aa7c3, a completely different fingerprint. The resampling function returns 24.8825 for seed 7 both times it is called, and 25.3675 for seed 8: with the seed recorded, the random step is as repeatable as the rest."
                ),
            },
            "practice": [
                "In Step 7 of the build notebook, change the number format in canonical_csv from .10g to .3g. Does the clean hash change? Which kind of change to the data could the coarser format no longer detect?",
                "Add the number of bootstrap resamples to the record returned by provenance_record and rerun run_investigation. Which hashes change, and why?",
                "Run the code above in two fresh Python sessions and confirm that every printed value repeats. Then remove the seed from resampled_median and describe what changes.",
                "Write down everything a colleague would need to rerun your most recent analysis exactly. Which of the four inputs did you not save?",
            ],
            "build_step": 7,
        },
        # ── 8 ────────────────────────────────────────────────────────────────
        {
            "title": "The analyst's toolkit",
            "definition": "The core toolkit is a language for data manipulation, a notebook or IDE, a version control system and a way to share results.",
            "application": "Python with pandas and NumPy covers most tabular work, while SQL handles data that lives in a database; choose the tool that fits the data's location.",
            "pitfall": "Collecting tools without understanding the workflow adds complexity without improving the answer.",
            "objectives": [
                "Describe what a programming language, a notebook or IDE, version control and a sharing channel each contribute to an investigation.",
                "Choose between an in-memory tool such as pandas and in-database SQL from a back-of-the-envelope estimate of the data's size and where it lives.",
                "Read CSV text without silent type conversions, as read_csv_text does in Step 1 of the build, and get the same grouped summary from the standard library, pandas and SQLite.",
            ],
            "sections": [
                {
                    "title": "Four pieces and what each is for",
                    "body": (
                        "A working toolkit has four pieces, each answering a different need."
                        "\n\n"
                        "- A language for data manipulation, such as Python or R, turns every step into code that can be rerun. Python's standard library already reads CSV files, computes medians and hashes text; libraries such as NumPy and pandas add fast arrays and tables.\n"
                        "- A notebook or an IDE is where the code is written and run. Notebooks mix code, output and explanation, which suits exploration and teaching; an IDE, a program editor with tools for testing and searching code, suits code that others will reuse.\n"
                        "- Version control, most often Git, records every change to the code with who made it and why, and lets you return to the exact version behind any past result.\n"
                        "- A way to share results: a report, a dashboard or a notebook, together with what is needed to rerun it."
                        "\n\n"
                        "The build notebook of this course writes most of its functions in plain Python, uses NumPy for medians, quartiles and random numbers, pandas only to check results, and Matplotlib for the one chart. That is deliberate: the habits of a reproducible investigation do not depend on any particular library, and a small toolkit used well beats a large one used without a workflow."
                    ),
                },
                {
                    "title": "Where the data live decides the tool",
                    "body": (
                        "The first question to ask about a dataset is not which library to use but where the data are and how big they are."
                        "\n\n"
                        "Data that fit comfortably in a computer's memory, up to a few gigabytes on a typical laptop, can be loaded whole into pandas or plain Python and explored interactively. A rough estimate is enough to decide: number of rows times number of columns times about 8 bytes per number. Text columns take more, and pandas often needs several times the size of the data while it works."
                        "\n\n"
                        "Data that live in a database, especially large ones, are usually better summarised where they are. A SQL query that groups and aggregates inside the database returns only the summary, so instead of moving millions of rows to the laptop, the database sends back a handful. In the code below, the SQLite query returns 3 summary rows rather than the 7 trips; with 7 billion trips the difference decides whether the analysis is possible at all."
                        "\n\n"
                        "The tools combine well. A common pattern is to filter and aggregate in SQL, then load the much smaller result into pandas for the statistics and charts that SQL handles awkwardly, such as medians, bootstrap intervals or plots."
                    ),
                },
                {
                    "title": "Notebooks, scripts and hidden state",
                    "body": (
                        "Notebooks are excellent for exploring and explaining, and they have one well-known trap: hidden state. Cells can be run in any order, run twice, or edited after they have run, and the variables in memory then no longer match the code on the page. A notebook that works for its author may fail, or give a different answer, when someone else runs it from the top."
                        "\n\n"
                        "Three habits keep notebooks honest:"
                        "\n\n"
                        "1. Before sharing a notebook or quoting a number from it, restart the kernel and run every cell from top to bottom. The build notebook is checked this way automatically before it is published.\n"
                        "2. Put reusable logic into functions, as the build does, so that the order of calls is explicit and each function can be tested on its own.\n"
                        "3. Once the analysis stabilises, move the functions into a module or script that the notebook imports. The notebook remains the narrative, and the module becomes the part that other analyses reuse."
                        "\n\n"
                        "The build's run_investigation is a small example of the last habit: one function that runs the whole investigation from the raw text. A script that calls it on each new survey wave would need no notebook at all."
                    ),
                },
                {
                    "title": "Version control for analyses",
                    "body": (
                        "Version control was designed for software, and analyses benefit from it just as much. Each commit is a saved, labelled state of the project, with its author, its date and a message saying why it changed. With it, you can answer the question every analyst eventually faces: which version of the code produced the number in last month's report?"
                        "\n\n"
                        "A few practices make it work for data projects:"
                        "\n\n"
                        "- Commit code, rules, data dictionaries and reports. Do not commit secrets such as passwords or access keys, and avoid committing large data files; store those elsewhere and record their hashes, as the provenance record does.\n"
                        "- Write commit messages that say why, such as 'treat 999 as don't know, as agreed with the survey team', not just 'fix'.\n"
                        "- Tag or record the commit that produced each published result, and include it in the provenance record.\n"
                        "- Review changes before they are merged, so that a second person sees every change to a rule or a definition."
                        "\n\n"
                        "Version control does not replace a provenance record or a cleaning log; it complements them. The log says what happened to the data, the record says which inputs produced a result, and the history says how the code that did it came to be."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: will it fit in memory?",
                "body": (
                    "A transport authority offers two datasets. The first is a year of journeys from a city's bike-share scheme: about 2 million rows, each with 8 numeric columns such as start time, end time, station codes and duration. At roughly 8 bytes per number, that is 2,000,000 × 8 × 8 = 128,000,000 bytes, about 128 MB. It fits easily in a laptop's memory, even allowing for pandas needing several times that while it works. Load it into pandas and explore."
                    "\n\n"
                    "The second is a decade of ticket-gate records across the whole network: about 2 billion rows with the same 8 columns. The same arithmetic gives 2,000,000,000 × 8 × 8 = 128,000,000,000 bytes, about 128 GB: far beyond a typical laptop. Here the right first step is a SQL query in the database that holds it, aggregating to, say, journeys per station per day, which returns a table small enough to analyse in pandas."
                    "\n\n"
                    "For comparison, the whole raw export of the build's commuting survey is 17,162 characters, a few hundred rows. It fits anywhere, so the build reads it with plain Python, where every decision is visible. Matching the tool to the data's size and location is part of the analysis, not a detail to settle later."
                ),
            },
            "code": {
                "title": "The same summary with Python, pandas and SQLite",
                "source": _CODE_TOOLKIT,
                "explanation": (
                    "All three tools give the same counts and means: 3 bike trips averaging 20.0 minutes, 3 bus trips averaging 30.0 and 1 car trip of 25.0. The database sends back only its 3 summary rows rather than the 7 trips, which is what makes SQL the right tool when trips number in the billions. The medians, 20.0, 30.0 and 25.0 minutes, are computed in Python with the statistics module: for each step, use the tool that does it most simply and visibly."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, compare read_csv_text with pd.read_csv on RAW_TEXT. List every column whose values differ when pandas is left to guess the types, and say why each differs.",
                "Add a query to the code above that counts, for each mode, the trips longer than 20 minutes, computed inside SQLite.",
                "Estimate the memory needed for a table of 50 million trips with 12 numeric columns, and decide whether to analyse it in pandas on a laptop with 16 GB of memory.",
                "Restart the kernel of the build notebook, run every cell from top to bottom, and confirm that the report printed by run_investigation is unchanged.",
            ],
            "build_step": 1,
        },
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "R for Data Science (free online book; workflow concepts transfer to Python)", "url": "https://r4ds.hadley.nz/"},
        {"title": "Python documentation", "url": "https://docs.python.org/3/"},
        {"title": "pandas user guide", "url": "https://pandas.pydata.org/docs/user_guide/"},
    ],
    "capstone": {
        "title": "Your first data investigation",
        "brief": "Choose a public dataset, state one answerable question, profile and clean the data reproducibly, describe the relevant variables, and write a short report that separates observations from hypotheses.",
        "deliverables": [
            "A saved dataset version with its source and checksum",
            "A transformation pipeline that reproduces the cleaned data",
            "One exploratory chart with a stated question",
            "A two-page report with limitations and next steps",
        ],
        "rubric": [
            "Question is specific and answerable with the chosen data",
            "Cleaning steps are justified and reproducible",
            "Summary statistics match the measurement scales",
            "The report distinguishes evidence from interpretation",
        ],
    },
    "notebook_title": "Your first investigation",
    "from_scratch": {
        "title": "Build a reproducible mini-investigation",
        "summary": (
            "You build, in plain Python, a complete investigation of a simulated commuting survey: a reader that keeps the raw CSV text intact, a column profiler, a checked question with its unit of observation, validation rules with owners, cleaning functions behind a log, grouped summaries with counts and spread, a privacy check and one chart, a provenance record with hashes, versions and the seed, a bootstrap interval and a generated report."
            "\n\n"
            "Writing each piece yourself shows where investigations go wrong long before any model is fitted: a postal code that loses its zero, a 'don't know' code averaged as a time, a person counted twice, a published group of five, a result nobody can rerun. You need basic Python (lists, dictionaries, loops and functions) and the lessons of this course."
        ),
        "notebook": {
            "path": "introduction-to-data-science/build_from_scratch.ipynb",
            "title": "Build it from scratch: a reproducible mini-investigation",
            "description": "A guided notebook in eight steps with 19 short functions to write, each checked against a hidden reference, plus two exercises: reading and profiling a CSV export, a checked question and unit of observation, validation rules with owners, cleaning with a log, grouped summaries with a privacy check and a chart, a provenance record and a bootstrap interval, ending with the whole investigation rerun on a second survey wave.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Read the raw text without changing it",
                "goal": "Decide once what counts as missing, and read the CSV export as text with each row's line number, so that no value is converted or lost before you choose to change it.",
                "you_write": ["is_missing(value)", "read_csv_text(text)"],
                "check": "The survey reads as 416 rows of strings that agree with pandas reading text only, while pandas left to guess turns the postal code 04203 into 4203 and would report an average postal code of 4151.6.",
            },
            {
                "title": "Profile every column and name its kind",
                "goal": "Count the missing, distinct, numeric, date-like and zero-led values of each column, guess its storage type, and set the guess beside the measurement scale in the data dictionary.",
                "you_write": ["profile_column(values)", "column_kind(profile)"],
                "check": "The identifier and the postal code are codes with a leading zero in all 416 values, distance_km and minutes are mostly numbers (410 and 406 of 416 convert), mode has 16 spellings, and satisfaction, guessed a number, is ordinal: median 3, mean of the codes 3.36.",
            },
            {
                "title": "An answerable question and its unit of observation",
                "goal": "Write the question with its population, unit, outcome, comparison and decision, check that no part is missing, and test whether the table has one row per unit.",
                "you_write": ["check_question(question)", "unit_check(rows, key)"],
                "check": "A question with only an outcome misses four parts and the survey's question none, and unit_check finds 416 rows for 400 respondents, 16 of whom answered twice.",
            },
            {
                "title": "Validation rules, each with an owner",
                "goal": "Express validation rules as data, each with an owner and a reason, and apply them to every value to list what breaks them.",
                "you_write": ["check_value(value, rule)", "validate(rows, rules)"],
                "check": "The raw export breaks the rules 251 times: 223 spellings of mode, 10 values with a unit typed in, 6 missing and 4 coded times, 4 April answers, 2 negative distances and 2 impossible ages.",
            },
            {
                "title": "Cleaning functions and a cleaning log",
                "goal": "Parse numbers, standardise categories and keep each respondent's latest answer without modifying the raw rows, then run the given cleaning stage, which logs every change.",
                "you_write": ["parse_number(text)", "standardise_mode(text, synonyms=MODE_SYNONYMS)", "keep_latest(rows, key, order)"],
                "check": "The 416 raw rows become 382 clean rows, one per respondent, with 16 replaced, 18 excluded and 263 log entries; every planted fault is handled except the 8 round-trip times, which no single-column rule can catch.",
            },
            {
                "title": "Grouped summaries, one chart and a privacy check",
                "goal": "Summarise minutes by mode with counts, medians, quartiles, means and standard deviations, count the respondents in small groups of quasi-identifiers, and suppress groups of fewer than 10 before drawing the chart.",
                "you_write": ["group_summary(values_by_group)", "rare_combinations(rows, columns, k)", "suppress_small_groups(summary, k)"],
                "check": "For commutes of 3 to 10 km the medians are 21.0 minutes by bike (n = 67) and 30.0 by bus (n = 78), matching pandas to 8.9e-16; postal code and age put all 382 respondents in groups of fewer than 10 and make 222 unique, and the statistics of the 5 walkers are suppressed.",
            },
            {
                "title": "A provenance record",
                "goal": "Fingerprint the raw text and a canonical form of the clean table with SHA-256, and record the fingerprints with the row counts, the steps, the seed and the software versions.",
                "you_write": ["sha256_text(text)", "canonical_csv(rows, columns, key)", "provenance_record(raw_text, clean_rows, columns, key, seed, steps)"],
                "check": "Cleaning the raw text again, or shuffling the clean rows, leaves the clean hash a0f98ee5dca93b73… unchanged, while changing one digit of one postal code changes the raw hash.",
            },
            {
                "title": "The answer with its uncertainty, and the report",
                "goal": "Estimate the difference of medians with a seeded bootstrap interval, state it in one honest sentence, and generate the report from the raw text in one call.",
                "you_write": ["bootstrap_median_difference(a, b, n_resamples=2000, seed=0)", "answer_sentence(estimate, low, high, first, second)"],
                "check": "The median bus commute is 9.0 minutes longer than the median bike commute, 95% interval 3.0 to 10.0; a rerun gives an identical report and record, and editing one raw time from 15 to 45 minutes changes both hashes and moves the answer to 8.0.",
            },
        ],
        "outcome": "A reproducible investigation from raw text to report: for commutes of 3 to 10 km the median bus commute was 9.0 minutes longer than the median bike commute (95% bootstrap interval 3.0 to 10.0), and a second simulated survey wave, run through the same code, gave 5.0 minutes (2.0 to 10.0). A cross-column speed rule chosen on the first wave caught 6 of its 8 round-trip times with 1 false alarm, but raised 6 false alarms on the second wave.",
    },
}
