"""Course 10: Data Cleaning.

See ``datascience.academy.ml_courses`` for the detailed lesson format and the
``from_scratch`` build. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_PROFILING = r'''import io
import pandas as pd

text = """patient,age,admitted,discharged,ward
P01,34,2024-01-03,2024-01-06,A
P02,-1,2024-01-04,2024-01-05,B
P03,58,2024-01-05,2024-01-02,A
P04,41,2024-13-01,2024-01-09,a
P05,,2024-01-07,2024-01-08,B
P06,230,2024-01-08,2024-01-12,C
P07,62,2025-07-01,2025-07-03,A
P08,47,2024-01-10,2024-01-15,B
"""
df = pd.read_csv(io.StringIO(text))
extracted = pd.Timestamp("2024-02-01")            # the day the file was exported
for col in df.columns:
    s = df[col]
    print(f"{col:10} missing {s.isna().sum()}  distinct {s.nunique():2d}  min {s.min()!s:10}  max {s.max()}")

admitted = pd.to_datetime(df["admitted"], format="%Y-%m-%d", errors="coerce")
discharged = pd.to_datetime(df["discharged"], format="%Y-%m-%d", errors="coerce")
checks = {
    "age outside 0-120": ~df["age"].between(0, 120) & df["age"].notna(),
    "admitted unreadable": admitted.isna(),
    "admitted after export": admitted > extracted,
    "discharged before admitted": discharged < admitted,
    "ward not upper case": df["ward"] != df["ward"].str.upper(),
}
for name, flags in checks.items():
    print(f"{name:27} {list(df.loc[flags, 'patient'])}")
bad = pd.concat(checks, axis=1).any(axis=1)
print(f"rows with at least one problem: {bad.sum()} of {len(df)}")
'''

_CODE_MISSINGNESS = r'''import numpy as np

rng = np.random.default_rng(0)
n = 20_000
age = rng.integers(20, 70, n)
income = 20 + 0.8 * (age - 20) + rng.normal(0, 8, n)        # thousands of pounds
young = age < 40
high = income > np.percentile(income, 70)
mechanisms = {
    "MCAR: 30% at random": rng.random(n) < 0.3,
    "MAR: under-40s skip more": rng.random(n) < np.where(young, 0.5, 0.1),
    "MNAR: high earners skip": rng.random(n) < np.where(high, 0.6, 0.1),
}
print(f"true mean income: {income.mean():.2f}")
for name, missing in mechanisms.items():
    seen = ~missing
    complete_case = income[seen].mean()
    # Reweight by age group: correct if missingness depends only on the group (MAR)
    by_group = sum(income[seen & g].mean() * g.mean() for g in (young, ~young))
    print(f"{name:25} missing {missing.mean():.0%}  missing <40 {missing[young].mean():.0%}, 40+ {missing[~young].mean():.0%}"
          f"  complete-case bias {complete_case - income.mean():+.2f}  age-weighted bias {by_group - income.mean():+.2f}")
'''

_CODE_DUPLICATES = r'''import pandas as pd

def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]

df = pd.DataFrame([
    ("C1", "Ana Lima", "2023-05-01", "York"),
    ("C1", "Ana Lima", "2023-05-01", "York"),        # an exact copy
    ("C2", "Ben Okafor", "2023-06-12", "Hull"),
    ("C2", "Ben Okafor", "2024-02-20", "Leeds"),     # the same customer after moving
    ("C3", "Chloe Dubois", "2024-01-08", "Bath"),
    ("C7", "Chloe  Dubios", "2024-01-08", "Bath"),   # keyed again with a new id and a typo
], columns=["id", "name", "updated", "city"])
print("rows:", len(df), "| drop_duplicates():", len(df.drop_duplicates()))
first = df.drop_duplicates(subset="id")              # keep="first" is the default
latest = df.sort_values("updated").drop_duplicates(subset="id", keep="last")
print("C2 city with keep='first':", first.loc[first.id == "C2", "city"].item(),
      "| latest record:", latest.loc[latest.id == "C2", "city"].item())
key = df["name"].str.casefold().str.split().str.join(" ")
for i in range(len(df)):
    for j in range(i + 1, len(df)):
        if df.id[i] != df.id[j] and df.city[i] == df.city[j]:         # block on city
            d = edit_distance(key[i], key[j])
            print(f"{df.id[i]} {key[i]!r} ~ {df.id[j]} {key[j]!r}: distance {d}, similarity {1 - d / max(len(key[i]), len(key[j])):.3f}")
'''

_CODE_TYPES = r'''import re
import pandas as pd

print("sorted as text:", sorted(["10", "9", "100", "25"]), "| max as text:", max(["10", "9", "100", "25"]))
raw = pd.Series(["£1,200.00", "£950.50", "£10.00", "9", "N/A", "12,50", "twelve"])
try:
    raw.astype(float)
except ValueError as error:
    print("astype(float):", error)
forced = pd.to_numeric(raw, errors="coerce")
print("to_numeric(errors='coerce') keeps", int(forced.notna().sum()), "of", len(raw), "values")
print("deleting every comma turns '12,50' into", float("12,50".replace(",", "")))

def parse_amount(text):
    value = text.strip().removeprefix("£")
    if "," in value:
        if not re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", value):
            raise ValueError("comma is not a thousands separator")
        value = value.replace(",", "")
    if not re.fullmatch(r"-?\d+(\.\d+)?", value):
        raise ValueError("not a number")
    return float(value)

values, errors = [], []
for i, text in raw.items():
    try:
        values.append(None if text.strip().casefold() in {"", "n/a", "-"} else parse_amount(text))
    except ValueError as error:
        values.append(None)
        errors.append((i, text, str(error)))
print("parsed:", values)
print("error report:", errors)
'''

_CODE_TEXT = r'''import unicodedata

raw = ["USA", "usa", " USA", "U.S.A.", "United States", "united  states ", "ＵＳＡ",
       "UK", "uk", "U.K.", "United\u00a0Kingdom", "Great Britain"]

def normalise(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

print("distinct as typed:", len(set(raw)))
print("distinct after strip + lower:", len({text.strip().lower() for text in raw}))
print("distinct after normalise:", len({normalise(text) for text in raw}), sorted({normalise(text) for text in raw}))
aliases = {"usa": "United States", "u.s.a.": "United States", "united states": "United States",
           "uk": "United Kingdom", "u.k.": "United Kingdom", "united kingdom": "United Kingdom"}
mapped = [aliases.get(normalise(text)) for text in raw]
print("after the alias table:", sorted({m for m in mapped if m}), "| unmapped:", [t for t, m in zip(raw, mapped) if m is None])

codes = ["AB-12", "AB12", "A-B12", "C++", "C", "C#"]
stripped = ["".join(ch for ch in code if ch.isalnum()) for code in codes]
print("codes:", codes, "-> without punctuation:", stripped, f"({len(set(codes))} distinct -> {len(set(stripped))})")
print("'Straße'.lower():", "Straße".lower(), "| .casefold():", "Straße".casefold())
'''

_CODE_OUTLIERS = r'''import numpy as np
from scipy.stats import median_abs_deviation

rng = np.random.default_rng(3)
orders = np.round(np.exp(rng.normal(3.5, 0.9, 1000)), 2)     # right-skewed order values in pounds
slips = orders[:5] * 100                                        # five lost decimal points
data = np.concatenate([orders, slips])
is_slip = np.r_[np.zeros(1000, bool), np.ones(5, bool)]

def report(name, flags):
    print(f"{name:30} flags {flags.sum():3d}: {flags[is_slip].sum()} of 5 slips, {flags[~is_slip].sum()} genuine orders")

z = (data - data.mean()) / data.std(ddof=1)
report("|z| > 3 on pounds", np.abs(z) > 3)
z_clean = (orders - orders.mean()) / orders.std(ddof=1)
print(f"  without the slips, |z| > 3 still flags {(np.abs(z_clean) > 3).sum()} genuine orders, all in the right tail")
q1, q3 = np.percentile(data, [25, 75])
report("Tukey k = 1.5 on pounds", (data < q1 - 1.5 * (q3 - q1)) | (data > q3 + 1.5 * (q3 - q1)))
logs = np.log(data)
mad = np.median(np.abs(logs - np.median(logs)))
m = 0.6745 * (logs - np.median(logs)) / mad
report("|M| > 3.5 on log(pounds)", np.abs(m) > 3.5)
print(f"MAD of the logs {mad:.4f}; scipy agrees: {np.isclose(mad, median_abs_deviation(logs))}")
print(f"slip amounts: {np.sort(slips)}; their M: {np.round(np.sort(m[is_slip]), 2)}")
'''

_CODE_CATEGORIES = r'''import pandas as pd

raw = pd.Series(["Card", "card", "CARD ", "Credit card", "Debit card", "cash", "Cash", "e-wallet",
                 "E-Wallet", "ewallet", "card", "Instalments", "voucher", "Card", "cash", "Voucher"] * 25)
labels = raw.str.casefold().str.split().str.join(" ")
print("raw labels:", raw.nunique(), "| after normalising:", labels.nunique())
print(labels.value_counts().to_string())
mapping = {"card": "card", "credit card": "card", "debit card": "card",
           "cash": "cash", "e-wallet": "e-wallet", "ewallet": "e-wallet"}
mapped = labels.map(mapping)
unmapped = labels[mapped.isna()].value_counts()
print("mapped:", mapped.value_counts().to_dict())
print("unmapped, kept and reported:", unmapped.to_dict(), f"= {mapped.isna().mean():.1%} of rows")
silently = labels.map(mapping).fillna("other")
print("with fillna('other'):", silently.value_counts().to_dict(), "| the report of new labels is gone")
'''

_CODE_DATES = r'''from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

london, new_york = ZoneInfo("Europe/London"), ZoneInfo("America/New_York")
events = [("New York", "2024-03-20 09:00"), ("London", "2024-03-20 13:30"),
          ("New York", "2024-01-17 09:00"), ("London", "2024-01-17 13:30")]
for place, text in events:
    local = datetime.strptime(text, "%Y-%m-%d %H:%M")
    zone = london if place == "London" else new_york
    utc = local.replace(tzinfo=zone).astimezone(timezone.utc)
    fixed = local + timedelta(hours=5) if place == "New York" else local   # "New York is always 5 hours behind"
    offset = local.replace(tzinfo=zone).utcoffset().total_seconds() / 3600
    print(f"{place:8} {text}  UTC{offset:+.0f}  -> {utc:%H:%M} UTC  (a fixed 5-hour offset gives {fixed:%H:%M})")

for start, end in [("2024-03-30 22:00", "2024-03-31 06:00"), ("2024-10-26 22:00", "2024-10-27 06:00")]:
    a = datetime.strptime(start, "%Y-%m-%d %H:%M").replace(tzinfo=london)
    b = datetime.strptime(end, "%Y-%m-%d %H:%M").replace(tzinfo=london)
    naive = b.replace(tzinfo=None) - a.replace(tzinfo=None)
    real = b.astimezone(timezone.utc) - a.astimezone(timezone.utc)
    print(f"night shift {start} to {end}: wall clock says {naive}, it lasted {real}")

for text in ["2024-03-31 01:30", "2024-10-27 01:30"]:
    local = datetime.strptime(text, "%Y-%m-%d %H:%M")
    first, second = local.replace(tzinfo=london, fold=0), local.replace(tzinfo=london, fold=1)
    exists = first.astimezone(timezone.utc).astimezone(london).replace(tzinfo=None) == local
    hours = [int(t.utcoffset().total_seconds() // 3600) for t in (first, second)]
    print(f"London {text}: exists {exists}, offset {hours[0]} h with fold=0 and {hours[1]} h with fold=1")
'''

_CODE_RECIPE = r'''import hashlib
import json

RECIPE = [   # the recipe is data: ordered steps, each with its parameters and its reason
    {"step": "drop_blank_ids", "reason": "a row without an id cannot be joined"},
    {"step": "strip_currency", "column": "amount", "reason": "values arrive as '£1,200.00'"},
    {"step": "drop_wholesale", "column": "qty", "max": 20, "reason": "over 20 items is wholesale, cleaned elsewhere"},
]
STEPS = {
    "drop_blank_ids": lambda rows, s: [r for r in rows if r["id"].strip()],
    "strip_currency": lambda rows, s: [{**r, s["column"]: float(r[s["column"]].lstrip("£").replace(",", ""))} for r in rows],
    "drop_wholesale": lambda rows, s: [r for r in rows if int(r[s["column"]]) <= s["max"]],
}

def run(rows, recipe):
    log = []
    for spec in recipe:
        before = rows
        rows = STEPS[spec["step"]](rows, spec)
        changed = sum(a != b for a, b in zip(before, rows)) if len(rows) == len(before) else 0
        log.append((spec["step"], len(before), len(rows), changed))
    return rows, log

fingerprint = hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest()[:12]
january = [{"id": "1", "amount": "£1,200.00", "qty": "2"}, {"id": " ", "amount": "£5.00", "qty": "1"},
           {"id": "3", "amount": "£19.99", "qty": "40"}, {"id": "4", "amount": "£7.50", "qty": "3"}]
february = [{"id": "5", "amount": "£2.00", "qty": "1"}, {"id": "6", "amount": "£3,450.00", "qty": "25"}]
for month, rows in [("January", january), ("February", february)]:
    cleaned, log = run(rows, RECIPE)
    print(f"{month}: recipe {fingerprint}, {len(rows)} -> {len(cleaned)} rows; log (step, rows in, rows out, rows changed):", log)
'''

_CODE_VALIDATION = r'''import pandas as pd

orders = pd.DataFrame({"order": ["A1", "A2", "A3", "A4"], "customer": ["C1", "C2", "C3", "C9"],
                       "price": [10.0, 35.0, 25.0, 15.0], "qty": [2, 1, 2, 1],
                       "amount": [20.0, -35.0, 50.0, 85.0]})          # two rows were damaged in transit
customers = pd.DataFrame({"customer": ["C1", "C2", "C2", "C3"], "region": ["N", "S", "South", "E"]})
expected = orders.price * orders.qty
print(f"summary check: mean {orders.amount.mean():.2f}, total {orders.amount.sum():.2f};"
      f" from price x qty: mean {expected.mean():.2f}, total {expected.sum():.2f}")

joined = orders.merge(customers, on="customer", how="left")
rules = {
    "amount is positive": orders.amount > 0,
    "amount equals price x qty": (orders.price * orders.qty - orders.amount).abs() < 0.005,
    "customer exists": orders.customer.isin(customers.customer),
}
for name, passed in rules.items():
    print(f"{name:26} fails for {list(orders.order[~passed])}")
print(f"customer ids unique in the lookup table: {customers.customer.is_unique}")
print(f"join keeps one row per order: {len(joined) == len(orders)} ({len(orders)} orders -> {len(joined)} rows)")
print(f"total after the join: {joined.amount.sum():.2f}")
'''

SPEC = {
    "number": 10,
    "id": "data-cleaning",
    "title": "Data Cleaning",
    "level": "Fundamental",
    "track": "Data engineering",
    "description": (
        "Cleaning consumes more time than any other analytical stage and is where silent "
        "errors enter a result. This course treats cleaning as a documented, testable "
        "sequence: profile, define the entity, repair types and categories, handle missing "
        "values and validate the output."
    ),
    "prerequisites": [
        "pandas Fundamentals or equivalent.",
        "Data Collection or practical experience acquiring a dataset.",
    ],
    "prerequisite_courses": ["pandas-fundamentals", "data-collection"],
    "outcomes": [
        "Profile a dataset and identify type, range and completeness problems",
        "Distinguish missingness mechanisms and choose a defensible response",
        "Resolve duplicates, inconsistent categories and time-zone ambiguities",
        "Document and validate a cleaning recipe that others can rerun",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Profiling before cleaning",
            "definition": "Profiling summarises a dataset's shape, types, ranges, distinct values and missingness before any transformation.",
            "application": "A profile reveals implausible values such as a negative age or a future date that cleaning should address first.",
            "pitfall": "Cleaning columns one at a time before seeing the whole table misses cross-column contradictions such as a discharge date before admission.",
            "objectives": [
                "Produce a column profile (rows, blanks, distinct values, most common value and value shapes) and read format problems from it, as profile_column does in Step 1 of the build.",
                "Write range checks and cross-column checks, such as discharge on or after admission, and list the rows that fail each one.",
                "Explain why a profile is taken on the raw text before any type conversion, and name two things a conversion would hide.",
            ],
            "sections": [
                {
                    "title": "What a profile contains",
                    "body": (
                        "A profile is a set of cheap counts, each of which answers one question about a column. Read together, they tell you what kind of column you really have, which may not be the kind its name promises."
                        "\n\n"
                        "- Rows and blanks: how complete is the column, before disguised missing values are even considered?\n"
                        "- Distinct values: an identifier should have as many distinct values as there are rows; a category should have a handful; a free-text column has hundreds. In the build's order export, order_id has 308 distinct values in 314 rows, so six ids repeat.\n"
                        "- The most common values with their counts: the top value of a column is often a placeholder. The build's most common email is 'n/a' and its most common amount is '-'.\n"
                        "- Minimum and maximum, for columns that can be ordered: they expose impossible values such as an age of −1 or 230.\n"
                        "- Value shapes: replace digits by 9 and letters by a, and a mixture of formats becomes visible, such as 9999-99-99 next to 99/99/9999."
                        "\n\n"
                        "At table level, add the number of rows, the number of exact duplicate rows and whether the intended key is unique."
                    ),
                },
                {
                    "title": "Profile the raw text, not the converted columns",
                    "body": (
                        "It is tempting to load a file with automatic type inference and profile what comes out. Inference has already made decisions for you, and some of them destroy the evidence a profile is meant to find."
                        "\n\n"
                        "- An identifier such as 007, read as an integer, becomes 7: the leading zeros are gone before anyone has looked at them.\n"
                        "- One stray word in a numeric column keeps the whole column as text, or, with a forced conversion, turns the word into a missing value indistinguishable from a real gap.\n"
                        "- A missing value turns a pandas integer column into floating point, which is why the code below prints the minimum age as −1.0."
                        "\n\n"
                        "Profiling the raw strings first keeps every value as it arrived. In the build, every value of RAW is text, and the shapes of order_date (9999-99-99, 99/99/9999, 99 aaa 9999 and 9 aaa 9999) show three date formats before any parser has been chosen. The profile then decides how each column should be parsed, instead of the parser deciding what the profile can see."
                    ),
                },
                {
                    "title": "Checks across columns and against the world",
                    "body": (
                        "A column profile cannot see contradictions between columns, and many of the most damaging errors are exactly that: a discharge before its admission, a shipment before its order, an age that disagrees with a date of birth, an invoice total that differs from the sum of its lines. Each is invisible column by column, because every value is plausible on its own."
                        "\n\n"
                        "Other checks compare the data with facts from outside the file. A date after the day the file was extracted lies in the future; a postcode that does not exist, or a product code missing from the catalogue, cannot be right."
                        "\n\n"
                        "The practical habit is to write every such check as a boolean column named after its rule, so that the rows failing it can be listed. In the code below, five named checks find problems in 5 of the 8 admissions: two impossible ages, an unreadable date with month 13, an admission after the export date and a patient discharged three days before being admitted. Written this way, the checks of a profile turn directly into the validation rules of Step 8."
                    ),
                },
                {
                    "title": "Reading a profile and acting on it",
                    "body": (
                        "Read a profile in a fixed order: keys first (are they unique?), then shapes and types, then missingness, then ranges, then cross-column checks. Problems early in that list distort everything after it; a repeated key, for example, double-counts rows in every later count."
                        "\n\n"
                        "Write each finding down as an issue with a count and an example, such as \"email: 16 values are 'n/a'\". Each issue becomes either a recipe step that fixes it or a rule that reports it. After cleaning, profile again and compare, as the before-and-after report of Step 9 does; the difference between the two profiles is a summary of what the cleaning did."
                        "\n\n"
                        "Profiling costs one pass over the data, so on large tables it is tempting to profile a sample. Counts of rare problems suffer most. A problem that affects 0.1% of rows appears at least once in a random sample of 1,000 rows with probability"
                        "\n\n"
                        "    1 − 0.999^1000 ≈ 0.632"
                        "\n\n"
                        "so more than a third of such samples would not contain it at all. Sample to look at shapes, but compute counts on the full table."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the shapes of a date column",
                "body": (
                    "Ten order dates arrive in one column: 2024-01-03, 2024-01-04, 04/01/2024, 2024-01-05, 5 Jan 2024, 2024-01-06, 2024-01-06, 07/01/2024, 2024-01-08 and 2024-13-01."
                    "\n\n"
                    "Their shapes give three groups: 9999-99-99 seven times, 99/99/9999 twice and 9 aaa 9999 once. So the column has three formats, and a parser for any one of them would fail on the others."
                    "\n\n"
                    "The two slash dates also tell you something about the source. Read day first, 04/01/2024 and 07/01/2024 are 4 and 7 January, in the middle of the run of ISO dates from 3 to 8 January. Read month first, they would be 1 April and 1 July, far outside the period of the export. The evidence favours day first; record it as the convention for this source."
                    "\n\n"
                    "One problem hides inside the majority shape. 2024-13-01 has the shape 9999-99-99 like every good ISO date, but there is no month 13. Shapes reveal formats, not validity: only parsing, or a range check on the month, finds it."
                    "\n\n"
                    "Finally, the minimum and maximum of the column as text, 04/01/2024 and 5 Jan 2024, are meaningless, because text order is character order. They become useful only after the dates have been parsed."
                ),
            },
            "code": {
                "title": "Profiling an admissions table, column by column and across columns",
                "source": _CODE_PROFILING,
                "explanation": (
                    "The column profile prints the age range as −1.0 to 230.0: one missing age made the column floating point, and two ages, P02's and P06's, are impossible. As text, the admission dates hide P04's month 13 until they are parsed. The cross-column check finds P03, discharged on 2 January after admission on 5 January, and P07 was admitted after the export date. The ward column has four labels where three were meant. In all, 5 of the 8 rows have at least one problem."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, run profile_table on RAW and list every column whose most common value or most common shapes signal a problem. For each, name the later step of the build that deals with it.",
                "Add two checks to the code above: stays longer than 60 days, and ages that are not whole numbers. Which rows fail each one?",
                "Work out by hand what profile_column from Step 1 of the build returns for ['12', '12', ' 7', 'n/a', '', '£3'], then check your answer with the function.",
                "For a table you work with, write three cross-column contradictions it could contain, and express each as a boolean check with a name.",
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Missingness mechanisms",
            "definition": "Missing data are MCAR, MAR or MNAR depending on whether missingness relates to neither observed nor missing values, to observed values only, or to the missing values themselves.",
            "application": "Checking whether missing income differs by age group separates a random gap from a mechanism that can bias estimates.",
            "pitfall": "Dropping every incomplete row under MNAR can bias the remaining sample toward the values that are easier to observe.",
            "objectives": [
                "Match each mechanism to its condition: MCAR when missingness is unrelated to any value, MAR when it depends only on observed values, and MNAR when it depends on the missing values themselves.",
                "Test whether missingness depends on an observed column by comparing missing rates across its groups, as missing_by_group does in Step 2 of the build.",
                "Compute the bias of a complete-case mean under MAR and remove it by reweighting within groups.",
            ],
            "sections": [
                {
                    "title": "Three mechanisms, precisely",
                    "body": (
                        "Write M for the indicator that a value is missing, Y_obs for the values you observed and Y_mis for the values you did not. The three mechanisms are statements about the probability of M:"
                        "\n\n"
                        "    MCAR:  P(M | Y_obs, Y_mis) = P(M)\n"
                        "    MAR:   P(M | Y_obs, Y_mis) = P(M | Y_obs)\n"
                        "    MNAR:  P(M | Y_obs, Y_mis) depends on Y_mis"
                        "\n\n"
                        "The definition lists the three conditions in a different order from the three names. Matched up, they read: MCAR when missingness relates to neither observed nor unobserved values, MAR when it relates only to observed values, and MNAR when it relates to the unobserved values themselves."
                        "\n\n"
                        "- MCAR: a lab loses a random tenth of its samples in the post.\n"
                        "- MAR: younger respondents skip the income question more often, and within each age group the skipping is random. Age is observed, so the mechanism can be modelled.\n"
                        "- MNAR: people with high incomes skip the income question because their income is high. The cause of the gap is the very value that is missing."
                        "\n\n"
                        "The names are historical and easy to misread: \"missing at random\" does not mean that the gaps are random overall, only that they are random once the observed variables are taken into account."
                    ),
                },
                {
                    "title": "What each mechanism does to an estimate",
                    "body": (
                        "The simplest response to missing values is complete-case analysis: drop every row with a gap and analyse the rest. Its consequences depend on the mechanism."
                        "\n\n"
                        "- Under MCAR the complete cases are a random subsample. Estimates stay unbiased; only precision is lost. In the code below, deleting 30% of incomes at random moves the mean by +0.02 thousand pounds.\n"
                        "- Under MAR the complete cases over-represent the groups that answer more often. If those groups differ in the variable of interest, the estimate is biased: under-40s, who earn less in the simulation, skip more, so the complete-case mean is 2.59 too high. Conditioning on the observed cause repairs it: weighting each age group's observed mean by the group's share of the full sample brings the error to −0.05.\n"
                        "- Under MNAR the observed values within every group are unrepresentative. In the code, high earners skip; the complete-case mean is 3.26 too low, and weighting by age still leaves an error of −1.98."
                        "\n\n"
                        "The general lesson: a correction can only use information that is in the data. If the cause of the gaps is recorded, it can be adjusted for; if the cause is the missing value itself, no reweighting of the observed rows can find it."
                    ),
                },
                {
                    "title": "Testing what can be tested",
                    "body": (
                        "One part of the question can be answered from the data: does missingness depend on an observed variable? Compare the missing rate across the groups of each observed column, or compare the distribution of another variable between rows with and without the gap. In the build's order export, email is missing for 51.1% of store orders, 11.5% of phone orders and 2.4% of web orders, so its missingness is certainly not MCAR. Formal tests of MCAR, such as Little's test, combine many such comparisons into one statistic."
                        "\n\n"
                        "The other part cannot be answered from the data alone. Whatever pattern you see in the observed values, there is an MNAR mechanism that would produce it, because the values that would distinguish the explanations are exactly the ones that are missing. Telling MAR from MNAR needs knowledge from outside the table: how the data were collected, who was asked what and when, or a follow-up of a sample of non-respondents."
                        "\n\n"
                        "When that knowledge is unavailable, a sensitivity analysis is the honest substitute: assume the missing values differ from comparable observed ones by an amount δ, redo the estimate for a range of δ, and report how large δ must be to change the conclusion."
                    ),
                },
                {
                    "title": "Responses and their costs",
                    "body": (
                        "Each response to missing data rests on an assumption, and the assumption belongs in the cleaning recipe next to the response."
                        "\n\n"
                        "- Complete-case analysis assumes MCAR, or that the analysis conditions on everything that drives missingness.\n"
                        "- Filling a value with the median of its group assumes MAR given the group. Keep an indicator of which values were filled, as Exercise 2 of the build does, so that later analyses can separate them.\n"
                        "- Filling with one overall mean shrinks the spread artificially. If 30% of values are replaced by the observed mean, the sample variance falls to about 70% of the observed variance, so the standard deviation shrinks by a factor of about √0.7 ≈ 0.84, and every standard error computed from it is too small.\n"
                        "- Multiple imputation fills each gap several times from a model and combines the analyses, so that the uncertainty about the missing values reaches the final standard errors."
                        "\n\n"
                        "Some gaps are not unknown values at all. In the build, all 12 missing ship dates belong to March orders that had not shipped when the file was exported. That blank means \"not yet\", and the right response is to leave it blank and say why, not to impute a date."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a survey with more gaps among the young",
                "body": (
                    "A survey asks 1,000 people their income: 400 are under 40 and 600 are 40 or older. Income is missing for 30% of the under-40s and 10% of the others, so 280 young and 540 older respondents answer. Their mean incomes are £28k and £46k."
                    "\n\n"
                    "The complete-case mean weights each group by the number who answered:"
                    "\n\n"
                    "    (280 × 28 + 540 × 46) / 820 = 32,680 / 820 ≈ 39.85"
                    "\n\n"
                    "Under-40s are 40% of the sample but only 280 / 820 ≈ 34.1% of the answers, so the lower-earning group is under-represented and the mean is pulled up."
                    "\n\n"
                    "If the gaps are MAR given age, the observed mean of each group is a fair estimate for the whole group, and weighting by the groups' shares of the full sample gives"
                    "\n\n"
                    "    0.4 × 28 + 0.6 × 46 = 11.2 + 27.6 = 38.80"
                    "\n\n"
                    "The complete-case estimate is £1.05k, about 2.7%, too high, and the reweighted estimate removes that bias."
                    "\n\n"
                    "If instead the young people who skipped the question earn more than the young people who answered, the mechanism is MNAR within the group, and £38.80k is still wrong. The data cannot tell the two situations apart; only knowledge of why people skipped can."
                ),
            },
            "code": {
                "title": "Complete-case bias under MCAR, MAR and MNAR",
                "source": _CODE_MISSINGNESS,
                "explanation": (
                    "With 20,000 simulated people the true mean income is 39.59 thousand. Deleting 30% of incomes completely at random moves the complete-case mean by only +0.02. Under MAR, half the under-40s and a tenth of the rest are missing; the complete-case mean is 2.59 too high, and weighting the two age groups by their population shares cuts the error to −0.05. Under MNAR, where high earners skip, the error is −3.26, and weighting by age only reduces it to −1.98, because age is not what causes the gaps."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, run missing_by_group for amount by channel and for email by country. Could either be MCAR, and what would you need to know to decide?",
                "Change the MNAR line of the code above so that low earners skip instead of high earners. Predict the sign of the complete-case bias before you run it.",
                "Use impute_group_median from Exercise 2 of the build notebook to fill the missing amounts by channel. Compare the mean of the filled column with the complete-case mean and explain the difference.",
                "For a survey question about alcohol consumption, argue which mechanism is most plausible for non-response, and propose one piece of extra data collection that would help.",
            ],
            "build_step": 2,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Duplicate records",
            "definition": "Duplicate records are rows that refer to the same real entity, which may be exact copies or near-matches differing in spelling or spacing.",
            "application": "Fuzzy matching on normalised names and dates identifies duplicates that an exact row comparison misses.",
            "pitfall": "Calling drop_duplicates(subset=...) on a key with the default keep='first' keeps whichever copy appears first, even when it is the stale one.",
            "objectives": [
                "Define the entity and key of a table, and distinguish exact copies, conflicting versions of one key and near-duplicates with different keys.",
                "Compute the Levenshtein distance and a normalised similarity by dynamic programming, as edit_distance and name_similarity do in Step 6 of the build.",
                "Use blocking to cut the number of compared pairs, and measure a matching rule's correct and false matches against known pairs.",
            ],
            "sections": [
                {
                    "title": "Three kinds of duplicate",
                    "body": (
                        "Deduplication starts with a definition: what is one row? An order, a customer, a customer at an address on a date? Only then can you say when two rows describe the same entity. Duplicates then come in three kinds that need different treatment."
                        "\n\n"
                        "- Exact copies: identical in every column, usually from an export or load that ran twice. Dropping all but one loses nothing. The build's export has 4.\n"
                        "- Conflicting versions: the same key with different contents, often an amendment or an update. One of them is current, and choosing it needs a survivorship rule: the latest timestamp, the most complete record, or the more trusted source. The build's export has 2, among them order A1204 with amounts £128.88 and £133.88.\n"
                        "- Near-duplicates with different keys: the same entity keyed in twice, with a new identifier and small differences in spelling, spacing or format. Finding them needs fuzzy matching. The build's export has 8 such re-entered orders."
                        "\n\n"
                        "Record for each kind how it was detected, which copy survived and why, and how many rows were removed. A deduplication step that cannot answer \"why was this row dropped?\" cannot be reviewed."
                    ),
                },
                {
                    "title": "What drop_duplicates actually does",
                    "body": (
                        "In pandas, df.drop_duplicates() with no arguments compares every column and removes only exact copies. That is safe, and it is all it does: in the code below it removes one row of six."
                        "\n\n"
                        "With subset=['id'] the meaning changes. Rows that share an id now count as duplicates whatever their other columns say, and the default keep='first' keeps the row that happens to come first in the table. For customer C2 that is the 2023 record with the address in Hull, although a 2024 record says Leeds. Sorting by the update date and keeping the last row keeps the current address instead; that is a survivorship rule, written down."
                        "\n\n"
                        "Neither call can see customer C7, who is C3 keyed in again with a new id and a typo in the surname. No exact comparison on any column will match them."
                        "\n\n"
                        "So the decisions behind a deduplication step are always the same three: which columns define identity, how similar two records must be to count as the same, and which copy survives. Each one is a parameter of the recipe, not an accident of row order."
                    ),
                },
                {
                    "title": "Edit distance and similarity",
                    "body": (
                        "The Levenshtein distance between two strings is the smallest number of single-character insertions, deletions and substitutions that turn one into the other. With D[i][j] the distance between the first i characters of a and the first j characters of b:"
                        "\n\n"
                        "    D[i][0] = i,   D[0][j] = j\n"
                        "    D[i][j] = min( D[i−1][j] + 1,  D[i][j−1] + 1,  D[i−1][j−1] + [a_i ≠ b_j] )"
                        "\n\n"
                        "The three terms are a deletion, an insertion and a substitution (free when the characters match). Filling the table row by row takes time proportional to |a|·|b|, and only the previous row needs to be kept."
                        "\n\n"
                        "To compare names of different lengths, turn the distance into a similarity s = 1 − d / max(|a|, |b|), on normalised text. In the build, 'John Silva' and 'Jhn Silva' score 0.9, but 'Jon Smith' and 'John Smyth', two different customers, score 0.8: similarity alone cannot tell a slip from a similar name."
                        "\n\n"
                        "Swapping two neighbouring letters costs 2 in this distance, so 'Isla Khan' and 'Ilsa Khan' score only 0.78. The optimal string alignment distance of Exercise 1 counts a swap as one edit."
                    ),
                },
                {
                    "title": "Blocking, rules and evaluation",
                    "body": (
                        "Comparing every pair of n records takes n(n − 1)/2 comparisons, which grows with the square of n. Blocking compares only records that share a cheap key, such as a date, a postcode district or the first letters of a surname. It can make deduplication thousands of times cheaper, at a price: a duplicate whose key differs, say an order keyed in on the next day, is never compared. Several blocking passes with different keys, whose candidate pairs are combined, reduce that risk."
                        "\n\n"
                        "Matching rules usually combine fields. In the build, a rule on names alone at a threshold of 0.8 matched 6 pairs that were neither re-entries nor copies, five of them customers who really did order twice on the same day; requiring the same amount as well removed all six and still found 7 of the 8 re-entries."
                        "\n\n"
                        "Evaluate a rule against pairs whose status you know, from a hand-labelled sample or from planted duplicates as in the build. Count the true duplicates found (recall) and the share of matches that are true (precision), and look at the errors one by one. Tune the threshold on one sample and report on another, as the build does with its fresh seeds."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how blocking and similarity scale",
                "body": (
                    "A customer file has 50,000 records. Comparing every pair means"
                    "\n\n"
                    "    50,000 × 49,999 / 2 = 1,249,975,000 comparisons"
                    "\n\n"
                    "Blocking on the postcode district, with about 2,000 districts of about 25 records each, leaves 2,000 × (25 × 24 / 2) = 600,000 comparisons: 0.048% of all pairs. At 2 microseconds per comparison, that is about 42 minutes against about 1.2 seconds."
                    "\n\n"
                    "Within a block, compare normalised names. 'ana lima' and 'anna lima' are 1 edit apart (one inserted n), a similarity of 1 − 1/9 ≈ 0.889. 'ana lima' and 'ana lim' are also 1 edit apart, a similarity of 1 − 1/8 = 0.875. 'ana lima' and 'ana silva' are 3 edits apart, a similarity of 1 − 3/9 ≈ 0.667."
                    "\n\n"
                    "With a threshold of 0.85 the first two pairs match and the third does not. Whether the first two are really the same person still needs a second field, such as a date of birth or an email address, because two different customers in one district can have names a letter apart. If they are, a survivorship rule decides which record is kept: here, the one updated most recently."
                ),
            },
            "code": {
                "title": "Exact copies, stale versions and a re-keyed customer",
                "source": _CODE_DUPLICATES,
                "explanation": (
                    "drop_duplicates() removes only the exact copy of C1, leaving 5 of the 6 rows. With subset='id' and the default keep='first', customer C2 keeps the Hull address from 2023, although the record from February 2024 says Leeds; sorting by the update date and keeping the last row gives Leeds. Neither call notices C7, keyed again with a new id. After normalising case and spaces and blocking on the city, the names 'chloe dubois' and 'chloe dubios' are 2 edits apart, a similarity of 0.833."
                ),
            },
            "practice": [
                "In Step 6 of the build notebook, block on the customer's normalised surname instead of the order date. How many candidate pairs are there, and how many re-entries does the rule with names and amounts find?",
                "Use osa_distance from Exercise 1 of the build inside name_similarity and re-run the matching table of Step 6. Which re-entry is found now at 0.8, and do any false matches appear?",
                "For the conflicting order ids A1204 and A1251 in Step 8 of the build, write the survivorship rule you would propose to the shop and the information it requires.",
                "Fill in the edit-distance table by hand for 'smith' and 'smyth', and for 'smith' and 'smiths', then check both with edit_distance.",
            ],
            "build_step": 6,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Type conversion",
            "definition": "Type conversion parses stored text into the type the values represent, such as integer, float, date or category.",
            "application": "Converting a currency column by stripping symbols and commas before casting prevents text comparisons that sort '10' before '9'.",
            "pitfall": "Using astype(float) on a column with stray text raises an error, and coercing every bad value to missing hides where the corruption came from.",
            "objectives": [
                "Show with sorted() and max() how numbers and dates stored as text are misordered, and explain why.",
                "Write a parser that accepts a documented set of formats and raises an error with a reason for anything else, as parse_amount does in Step 3 of the build.",
                "Coerce a column so that missing and unreadable values stay separate, and produce an error report with the row, the value and the reason.",
            ],
            "sections": [
                {
                    "title": "Why text is the wrong type",
                    "body": (
                        "A CSV file has no types: every value arrives as a string of characters. Strings compare character by character from the left, so '10' sorts before '9' because the character 1 comes before 9, and '100' sorts before '25'. The maximum of '10', '9', '100' and '25' as text is '9'. Dates fare no better unless they are in ISO 8601 form: as text, '04/01/2024' sorts before '2024-01-03' because the character 0 comes before 2."
                        "\n\n"
                        "Text also cannot be added or averaged, and a comparison such as amount > 100 between a string and a number raises an error in Python 3 rather than giving a wrong answer, which is one of the few kind things a type error does."
                        "\n\n"
                        "Readers with automatic type inference, such as pandas' read_csv, guess a type for each column from its values. The guess is right for clean columns and fails in instructive ways on messy ones: one stray word keeps a whole numeric column as text, and an identifier such as 007, read as a number, loses its leading zeros. For columns that matter, declare the type yourself, or read everything as text and parse it with rules you have written down."
                    ),
                },
                {
                    "title": "Parsing rules: accept, normalise, refuse",
                    "body": (
                        "A parser is a small specification with three parts."
                        "\n\n"
                        "1. Accepted forms: the shapes the source is known to produce. For the build's amounts these are a plain number (45.20), a pound sign (£45.20), a currency code (GBP 45.20) and thousands separators (1,234.50).\n"
                        "2. Normalisation: what is removed or rewritten before conversion, here the prefix and the thousands commas.\n"
                        "3. Refusal: everything else raises an error with a reason, instead of being converted to something."
                        "\n\n"
                        "Refusing to guess matters most for ambiguous values. In a British file, '1,234' is one thousand two hundred and thirty-four; in a file from much of continental Europe, '12,50' is twelve and a half, because a comma marks the decimals and a full stop the thousands ('1.234,50'). A parser that simply deletes every comma turns '12,50' into 1250, an error of a factor of 100 that no later step will notice. A parser that accepts a comma only when it is followed by groups of exactly three digits rejects '12,50' and reports it."
                        "\n\n"
                        "Which convention a file uses is a property of its source, like its encoding. Find it out once, write it into the recipe, and let the parser enforce it."
                    ),
                },
                {
                    "title": "Three outcomes and an error report",
                    "body": (
                        "Every value that goes through a conversion ends in one of three states: read, missing, or present but unreadable. A careful converter keeps the last two apart, because they need different responses. A missing value needs a decision about missingness; an unreadable value needs someone to look at the source."
                        "\n\n"
                        "Two common shortcuts merge them. astype(float) raises on the first value it cannot read and stops, so you learn about one problem and not how many there are. pd.to_numeric with errors='coerce' converts what it can and turns everything else into NaN without a word. In the build's export it returns NaN for 146 of 314 amounts, because it does not know the pound sign; coerce_column reads 298 of them, finds 10 missing and reports 6 unreadable."
                        "\n\n"
                        "An error report lists each unreadable value with its row, its identifier, the raw text and the reason. Grouped by reason, the build's report reads: three decimal commas, the word 'twelve', a malformed number '17.21.0' and the note 'see note'. That is a work list. Each entry can be checked at the source and resolved, and the resolution becomes a step in the recipe, with its own reason, rather than an edit nobody can find later."
                    ),
                },
                {
                    "title": "Types beyond numbers",
                    "body": (
                        "The same discipline applies to every type."
                        "\n\n"
                        "- Integers: in pandas a missing value turns an integer column into floating point unless you use the nullable Int64 type, and a float such as 3.0 in an id column is a warning sign.\n"
                        "- Booleans: map an explicit list of spellings ('Y', 'yes', '1', 'true' and their opposites) and refuse the rest. bool('False') is True in Python, because any non-empty string is true.\n"
                        "- Categories: convert to a categorical type only after the labels have been standardised (lessons 5 and 7), or every spelling becomes its own category.\n"
                        "- Money: binary floating point cannot represent most decimal fractions exactly; 0.1 + 0.2 gives 0.30000000000000004. For totals that must reconcile to the penny, store integer pence or use decimal.Decimal.\n"
                        "- Dates and times: parse against explicit formats and time zones, the subject of lesson 8."
                        "\n\n"
                        "For each column, write down the target type, the accepted input forms and what happens to values that fit none of them. That short table is the type section of the cleaning recipe."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a currency column read as text",
                "body": (
                    "A column of order values arrives as text: '£1,200.00', '£950.50', '£10.00', '£9.99', '12,50' and 'N/A'."
                    "\n\n"
                    "Sorted as text, the order is '12,50', 'N/A', '£1,200.00', '£10.00', '£9.99', '£950.50', and the maximum is '£950.50', not '£1,200.00': after the pound sign, the character 9 beats 1. Any report of the largest order computed on this column is wrong."
                    "\n\n"
                    "Parsed with the rule of Step 3 of the build, four values are read: 1200.00, 950.50, 10.00 and 9.99, which sum to 2,170.49 with a mean of 542.62. 'N/A' is recorded as missing. '12,50' is refused and reported, because its comma is not followed by three digits."
                    "\n\n"
                    "Now suppose the parser had simply deleted every comma. '12,50' would become 1250.00, the largest order in the column, and the total would be 3,420.49 instead of 2,170.49, 57.6% too high, with no error anywhere. If the value really was twelve pounds fifty, the correct total is 2,182.99. Which one is right is a question for the source, and the error report is what makes sure somebody asks it."
                ),
            },
            "code": {
                "title": "Text sorting, silent coercion and a parser with an error report",
                "source": _CODE_TYPES,
                "explanation": (
                    "As text, '9' is the largest of 10, 9, 100 and 25. astype(float) stops at the first value it cannot read, '£1,200.00', and says nothing about the others. pd.to_numeric with errors='coerce' keeps only 1 of the 7 values, the bare '9', and drops six without a word. Deleting every comma would turn '12,50' into 1250.0. The parser reads four values, leaves 'N/A' as missing, and its error report names '12,50' and 'twelve' with their positions and reasons."
                ),
            },
            "practice": [
                "In Step 3 of the build notebook, extend parse_amount to accept a trailing currency code, as in '24.10 GBP', and run coerce_column on the amounts again. Which counts change?",
                "Write parse_flag(text) that maps 'Y', 'yes', '1' and 'true' to True and 'N', 'no', '0' and 'false' to False, ignoring case and surrounding spaces, and raises ValueError otherwise. Why is bool(text) not a solution?",
                "Read the build's export with pd.read_csv(io.StringIO(TEXT), dtype=str) and compare pd.to_numeric(errors='coerce') with coerce_column on the amount column, value by value. List the first five values on which they disagree.",
            ],
            "build_step": 3,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Text normalisation",
            "definition": "Text normalisation applies consistent case, whitespace, punctuation and encoding rules so that equivalent strings compare equal.",
            "application": "Trimmed and case-folded country names collapse variants such as 'usa', ' USA' and 'Usa' into one category, and an alias table then maps 'United States' to the same code.",
            "pitfall": "Stripping all punctuation from identifiers merges distinct codes and destroys information that was meaningful.",
            "objectives": [
                "Apply Unicode NFKC normalisation, case-folding and whitespace collapsing, and predict their effect on non-breaking spaces, full-width letters and the German ß.",
                "Separate what normalisation can merge (case and spacing variants) from what needs an alias table (abbreviations and synonyms such as USA and United States).",
                "Choose normalisation rules column by column so that meaningful punctuation in identifiers survives, as normalise_text does in Step 5 of the build.",
            ],
            "sections": [
                {
                    "title": "The layers of a normalisation",
                    "body": (
                        "Strings that look equal on screen can differ in several layers, and each layer needs its own rule."
                        "\n\n"
                        "- Encoding: bytes must be decoded with the encoding they were written in. UTF-8 text decoded as Windows-1252 turns é into Ã©, an error that no later rule can repair reliably.\n"
                        "- Unicode form: é can be stored as one code point or as e followed by a combining accent. The two look identical and compare unequal until both are normalised to the same form (NFC). The stronger NFKC form also folds compatibility characters: a non-breaking space becomes a space, full-width ＵＳＡ becomes USA, and the ligature ﬁ becomes fi.\n"
                        "- Case: casefold() is the comparison-oriented version of lower(); it turns Straße into strasse, where lower() keeps straße.\n"
                        "- Whitespace: strip both ends and collapse every internal run, including tabs and line breaks, to one space.\n"
                        "- Punctuation: remove it only where it carries no meaning for the column."
                        "\n\n"
                        "Decoding happens earlier, when the bytes are read. The Unicode, case and whitespace layers then fit in one line of Python, which is the whole of normalise_text in Step 5 of the build:"
                        "\n\n"
                        "    \" \".join(unicodedata.normalize(\"NFKC\", text).casefold().split())"
                    ),
                },
                {
                    "title": "What normalisation cannot do",
                    "body": (
                        "Normalisation merges strings that differ mechanically: in case, spacing or Unicode representation. It cannot merge strings that differ in their letters. Trimming and case-folding collapse 'usa' and 'USA' into one value, but 'United States' is a different string and stays separate, however carefully it is normalised. Abbreviations, synonyms, translations and old names (Deutschland and Germany, Éire and Ireland) need an explicit alias table, the subject of lesson 7."
                        "\n\n"
                        "In the code below, twelve labels for two countries become 9 distinct values after strip() and lower() and 7 after full normalisation; only the alias table brings them down to the 2 countries, and it reports 'Great Britain', which it does not list."
                        "\n\n"
                        "Fuzzy matching is not a substitute for the table either. 'usa' and 'united states' are 10 edits apart, while 'uk' and 'us', two different countries, are 1 edit apart. Edit distance is useful for typing slips in long strings such as names; for short codes and abbreviations it merges the wrong things."
                        "\n\n"
                        "The honest division of labour is therefore: normalisation for mechanical variation, an alias table for known synonyms, a report of everything left over, and a person who decides what to do with the leftovers."
                    ),
                },
                {
                    "title": "Keep a key, keep the original",
                    "body": (
                        "A normalised string is a comparison key, not a better version of the value. Use it to group, match and look up, and keep the original for display and for the record."
                        "\n\n"
                        "Normalisation that is right for comparing is often wrong for showing. Title-casing names to tidy them turns McDonald into Mcdonald. Removing accents, by decomposing characters and dropping the combining marks, makes Éire match Eire, but it also merges words that differ only by their accents, such as the French pêche (peach) and péché (sin)."
                        "\n\n"
                        "The build follows this rule. It tidies the spaces of customer names but keeps their case, compares names through normalise_text inside name_similarity, and stores standard country names produced by the alias table rather than the normalised keys. If a normalisation rule later turns out to be too aggressive, the original values are still there and the recipe can be rerun with a gentler rule."
                        "\n\n"
                        "Write the normalisation used for each column into the recipe. Two analysts who normalise differently will count categories differently, and neither will know why their numbers disagree."
                    ),
                },
                {
                    "title": "Punctuation and identifiers",
                    "body": (
                        "Whether punctuation is noise depends on the column. In free-text labels such as country names it usually is: 'U.K.' and 'UK' mean the same thing. In identifiers it is often part of the meaning: product codes AB-12 and AB12 may be different products, and the language names C, C++ and C# are three different things. In the code below, stripping punctuation turns six distinct codes into two."
                        "\n\n"
                        "Before adopting a rule, test it on the data."
                        "\n\n"
                        "1. Apply the rule and count how many distinct values it merges.\n"
                        "2. List every group of raw values that now share one key.\n"
                        "3. Check each group against other columns: if the values in a group have different prices, owners or descriptions, the rule merges things that differ."
                        "\n\n"
                        "A rule that passes on today's data can still fail on tomorrow's, so the check belongs in the recipe, not only in the exploration. Leading zeros deserve the same caution: the codes 007 and 7 are different strings, and converting them to numbers makes them equal."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: ten ways to write two countries",
                "body": (
                    "A delivery-country column holds ten entries: 'USA', 'usa', ' USA', 'U.S.A.', 'United States', 'united states ', 'UK', 'uk', 'U.K.' and 'United Kingdom'. As typed they are 10 distinct strings."
                    "\n\n"
                    "Normalising (NFKC, case-folding, collapsing spaces) leaves 6: usa, u.s.a., united states, uk, u.k. and united kingdom. Case and spacing variants have merged; abbreviations and full names have not."
                    "\n\n"
                    "Removing punctuation as well would leave 4, merging u.s.a. into usa and u.k. into uk, which is harmless for country names. The alias table then maps the remaining keys to 2 standard values, United States and United Kingdom, and would report any key it does not know."
                    "\n\n"
                    "Apply the same punctuation rule to a product-code column and the result changes character. AB-12, AB12 and A-B12 all become AB12, so three codes that may name three products are counted as one, and their sales are added together."
                    "\n\n"
                    "And watch the short strings: after normalisation uk and us are a single substitution apart. A fuzzy matcher with a threshold of 1 edit would merge the two largest markets of a British shop selling to America, which no alias table would ever do."
                ),
            },
            "code": {
                "title": "Normalisation layers, an alias table and what punctuation stripping merges",
                "source": _CODE_TEXT,
                "explanation": (
                    "The twelve labels are 12 distinct strings. strip() and lower() leave 9, because they miss the double space and the full-width ＵＳＡ; NFKC, case-folding and collapsing whitespace leave 7. They also turn the non-breaking space into a plain one, which changes no count here. Only the alias table reduces them to the two countries, and it reports 'Great Britain', which it does not list, instead of guessing. Stripping punctuation from six product codes leaves 2 distinct codes, and casefold() turns 'Straße' into 'strasse' where lower() keeps 'straße'."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, make normalise_text also delete full stops and run standardise_categories again. Which alias-table entries become unnecessary, and which other columns of the export would the same rule damage?",
                "Find two strings that look identical on screen but compare unequal in Python (a composed and a decomposed é), and show that unicodedata.normalize('NFC', ...) makes them equal.",
                "Compute edit_distance from Step 6 of the build for the normalised labels 'uk' and 'us', and for 'usa' and 'united states'. What do the two results say about fuzzy matching of short codes?",
            ],
            "build_step": 5,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Outliers",
            "definition": "An outlier is a value far from the rest of its variable, which may be a data error, a different population or a genuine extreme event.",
            "application": "Comparing an extreme value against its source record and its other columns decides whether to correct, flag or retain it.",
            "pitfall": "Removing every value beyond three standard deviations from a skewed distribution deletes legitimate tail observations.",
            "objectives": [
                "Compute Tukey's fences and modified z-scores from the median and the MAD, by hand and with iqr_bounds and robust_z from Step 7 of the build.",
                "Explain masking, and show that with n values no z-score computed with the sample standard deviation can exceed (n − 1)/√n.",
                "Choose a scale and a rule for a right-skewed variable, and decide for each flagged value whether to correct, flag or retain it.",
            ],
            "sections": [
                {
                    "title": "Why the mean and standard deviation fail",
                    "body": (
                        "The ordinary z-score z = (x − x̄)/s measures distance from the mean in standard deviations. Both x̄ and s are computed from all the data, outliers included, and both are pulled towards the outliers: one value can move the mean, and even more the standard deviation, as far as it likes. An extreme value therefore inflates the very yardstick it is measured with, and several extreme values can hide one another. This is called masking."
                        "\n\n"
                        "There is even a hard limit. Put one value at x and n − 1 values at 0: the mean is x/n, the sample standard deviation is x/√n, and the z-score of the extreme value is"
                        "\n\n"
                        "    z = (x − x/n) / (x/√n) = (n − 1)/√n"
                        "\n\n"
                        "whatever the size of x. With n = 9 that is 8/3 ≈ 2.67, so a rule of three standard deviations cannot flag anything in nine values, however wrong one of them is. Only from n = 11 can a single value reach 3."
                        "\n\n"
                        "Medians and quartiles behave differently. Almost half the values can be moved anywhere without moving the median far, so rules built on them still see the outliers. In the build, five lost decimal points inflate the standard deviation of the amounts to £528.35 and the 3-SD limit to £1,694.63, against £150.17 without them."
                    ),
                },
                {
                    "title": "Robust rules: quartiles and the MAD",
                    "body": (
                        "Tukey's fences flag values outside"
                        "\n\n"
                        "    [Q1 − k·IQR,  Q3 + k·IQR],   IQR = Q3 − Q1"
                        "\n\n"
                        "where Q1 and Q3 are the 25th and 75th percentiles, k = 1.5 flags outliers and k = 3 is used for values far out. The quartiles ignore the top and bottom quarters of the data, so up to a quarter of extreme values cannot move them far."
                        "\n\n"
                        "The modified z-score of Iglewicz and Hoaglin replaces the mean by the median x̃ and the standard deviation by the median absolute deviation:"
                        "\n\n"
                        "    MAD = median |x_i − x̃|,   M_i = 0.6745 · (x_i − x̃) / MAD"
                        "\n\n"
                        "For normally distributed data the MAD is about 0.6745σ, so M_i is on the same scale as an ordinary z-score, and values with |M_i| > 3.5 are flagged. The median and the MAD tolerate almost half the data being extreme."
                        "\n\n"
                        "When more than half the values are identical the MAD is 0 and M_i is undefined. robust_z in the build then divides by 1.2533 times the mean absolute deviation from the median, because for normal data that deviation is σ·√(2/π) ≈ 0.7979σ."
                    ),
                },
                {
                    "title": "Skewed variables and the log scale",
                    "body": (
                        "Both robust rules still assume a roughly symmetric distribution. Many business and natural variables are right-skewed instead: order values, incomes, durations, file sizes. Most values are small and a long tail of large ones is entirely genuine. A symmetric rule applied to such data mistakes the tail for errors: in the code below, Tukey's fences on pounds flag 64 genuine orders out of 1,000, and even without any errors a 3-SD rule flags 17, all of them in the right tail. Deleting them, the common mistake, would remove the largest customers from every analysis."
                        "\n\n"
                        "Taking logarithms often makes such variables roughly symmetric, and it turns multiplicative errors into constant shifts: a lost decimal point multiplies a value by 100, which adds ln 100 ≈ 4.6 to its logarithm, whatever the order size. On the log scale the modified z-score flagged exactly the 5 planted slips in the build's export and none of the 293 other orders."
                        "\n\n"
                        "No rule on one column catches everything. In the code, one slip turned a £3.32 order into £332, an ordinary-looking value with M = 2.46. Only another column, such as the quantity or a price list, can expose that kind of error."
                    ),
                },
                {
                    "title": "Deciding what to do with a flag",
                    "body": (
                        "A detection rule produces candidates, not verdicts. For each flagged value, the source record and the other columns decide what it is, and the decision decides the action."
                        "\n\n"
                        "- An error with a known correction, such as a lost decimal point confirmed by price × quantity: correct it, and log the old value, the new value and the evidence.\n"
                        "- An error without a known correction: set the value to missing, log it, and treat it like any other missing value.\n"
                        "- A value from a different population, such as a wholesale order among retail ones: keep it, but mark it so that analyses can separate the populations.\n"
                        "- A genuine extreme: keep it. If it dominates a summary, use a robust statistic such as the median, or report the result with and without it."
                        "\n\n"
                        "Until someone has decided, flag and keep, as the build's recipe does with its amount_flag column. Never delete silently."
                        "\n\n"
                        "To compare rules, count the planted or confirmed errors each one catches and the genuine values it flags, as the score table at the end of the build does. A rule that flags everything catches every error and is useless."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: nine orders and one lost decimal point",
                "body": (
                    "Nine orders, in pounds: 12, 15, 18, 22, 25, 30, 41, 58 and 2,900. The last should probably have been 29.00."
                    "\n\n"
                    "The mean is 346.78 and the sample standard deviation 957.57, so the z-score of 2,900 is (2,900 − 346.78)/957.57 ≈ 2.67. A rule of three standard deviations does not flag it, and cannot: with nine values no z-score can exceed (9 − 1)/√9 = 8/3."
                    "\n\n"
                    "The median is 25. The absolute deviations from it, sorted, are 0, 3, 5, 7, 10, 13, 16, 33 and 2,875, so the MAD is their median, 10. The modified z-score of 2,900 is"
                    "\n\n"
                    "    M = 0.6745 × 2,875 / 10 ≈ 193.9"
                    "\n\n"
                    "far beyond 3.5, while the next largest value, 58, scores 0.6745 × 33 / 10 ≈ 2.23 and is not flagged."
                    "\n\n"
                    "The quartiles are Q1 = 18 and Q3 = 41, so the IQR is 23 and the fences are 18 − 34.5 = −16.5 and 41 + 34.5 = 75.5. Only 2,900 lies outside them; the negative lower fence is a reminder that the rule knows nothing about amounts being positive."
                    "\n\n"
                    "Both robust rules flag the one wrong value and nothing else. What to do with it is still a decision: if the order lines say one item at £29.00, correct it and log the change."
                ),
            },
            "code": {
                "title": "Three outlier rules on skewed order values with five lost decimal points",
                "source": _CODE_OUTLIERS,
                "explanation": (
                    "Among 1,000 log-normal orders plus 5 slips, the 3-SD rule on pounds flags only 3 of the slips, because they inflate the standard deviation; without the slips it would still flag 17 genuine orders, all in the right tail. Tukey's fences on pounds flag 69 orders, 64 of them genuine. The modified z-score of the logarithms flags 4 of the 5 slips and nothing else; the fifth, £332 from a £3.32 order, scores 2.46. SciPy's median_abs_deviation agrees with the MAD of 0.6227."
                ),
            },
            "practice": [
                "In Step 7 of the build notebook, compute iqr_bounds with k = 3 on the log amounts. How many orders does it flag, and does it still catch all five slips?",
                "Using the bound (n − 1)/√n, check that 11 is the smallest number of values in which a single value can reach a z-score of 3.",
                "For the slip that scores 2.46 in the code above, name a second column whose value would expose it, and write the rule as a boolean check.",
                "Pick a right-skewed variable you know, such as incomes, durations or file sizes, and argue whether its largest values are errors, another population or genuine extremes.",
            ],
            "build_step": 7,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Inconsistent categories",
            "definition": "Inconsistent categories arise when the same concept is encoded differently through free text, mixed capitalisation or merged labels.",
            "application": "A value-count table with normalisation and a mapping table turns dozens of raw labels into a documented set of categories.",
            "pitfall": "Mapping unknown labels to 'other' without recording them hides new categories that may signal a change in the source system.",
            "objectives": [
                "Build a value-count table after normalisation and turn it into a mapping table that is reviewed and versioned like code.",
                "Report unmapped labels with their counts instead of sending them to 'other', as standardise_categories does in Step 5 of the build.",
                "Decide the level of detail of a category set, such as card against credit card and debit card, and record the decision with its reason.",
            ],
            "sections": [
                {
                    "title": "Where inconsistency comes from",
                    "body": (
                        "The same concept ends up with several labels for a handful of reasons, and knowing the reason helps you predict new variants."
                        "\n\n"
                        "- Free-text entry: people type what they like, in any case and spelling.\n"
                        "- Several source systems with their own code lists, such as 'DE' in one and 'Germany' in another.\n"
                        "- Change over time: a renamed region, a new product line, a form that gains an option.\n"
                        "- Merged labels: one label covering two concepts, such as 'credit/debit card', or two labels for one concept."
                        "\n\n"
                        "The consequences reach every result that groups by the column. Counts are split between variants, so the largest category may look smaller than a minor one; shares do not add up to the totals people expect; joins to lookup tables fail for every variant the lookup does not list."
                        "\n\n"
                        "In the build's export the country column has 28 distinct labels for five markets. Grouping the rows by the raw column would report 'United Kingdom' 87 times, when 149 rows belong to the United Kingdom."
                    ),
                },
                {
                    "title": "From value counts to a mapping table",
                    "body": (
                        "Standardisation is a short, repeatable procedure."
                        "\n\n"
                        "1. Normalise the labels (lesson 5), so that case and spacing variants merge.\n"
                        "2. Count the normalised labels and sort them by frequency.\n"
                        "3. Map each label to a standard category, starting with the most frequent; a few labels usually cover most rows.\n"
                        "4. Review the rare labels one by one: typos, synonyms and genuinely new categories all live in the long tail."
                        "\n\n"
                        "The result is a mapping table with one row per normalised label: the label, its standard category and a note on any judgement call. Keep it under version control next to the cleaning code, or as a reference table, so that a change in the mapping is as visible as a change in the code. The build's COUNTRY_ALIASES is such a table, with a comment on the one debatable entry: Great Britain, strictly a part of the United Kingdom, mapped to it because this shop's customers use it that way."
                        "\n\n"
                        "In the code below, 13 raw payment labels become 8 after normalisation and 3 categories after mapping, with 2 labels left unmapped and reported."
                    ),
                },
                {
                    "title": "Choosing the level of detail",
                    "body": (
                        "Every mapping table makes a decision about granularity. Is 'credit card' a category of its own, or part of 'card'? Is Northern Ireland reported separately or within the United Kingdom? The right level is the one the analysis needs, and it should be written down with its reason."
                        "\n\n"
                        "Merging is easy to do and impossible to undo. If the cleaned column contains only 'card', no later analysis can separate credit from debit. Two habits keep the options open:"
                        "\n\n"
                        "- Keep the raw label in its own column next to the standard category, so a finer mapping can be applied later without going back to the source.\n"
                        "- Map to a hierarchy rather than a single level: credit card belongs to card, which belongs to electronic payment. Each analysis then chooses its level, and all levels add up consistently."
                        "\n\n"
                        "Where categories come from an external standard, such as ISO 3166 country codes or an industry classification, map to the standard rather than inventing labels, and record which version of it you used, because standards change too."
                    ),
                },
                {
                    "title": "Watching for new categories",
                    "body": (
                        "A mapping table describes the categories that existed when it was written. When the source changes, new labels appear, and they are the earliest visible sign of the change: a new payment option, a new market, a form that was redesigned, a feed that started sending codes instead of names."
                        "\n\n"
                        "Mapping every unknown label to 'other' destroys that signal. The rows are kept, but nobody can see that 'other' has quietly grown, or which new labels it contains. In the code below, fillna('other') turns 'voucher' and 'instalments', 18.8% of the rows, into one anonymous category."
                        "\n\n"
                        "The better design reports instead of hiding:"
                        "\n\n"
                        "- leave unmapped values visible, as the build's standardise_categories does by returning them and their counts;\n"
                        "- make a validation rule fail when a value is not in the allowed set, as Step 8 of the build does for countries;\n"
                        "- track the share of unmapped rows from one extract to the next, and alert when it rises or when a label appears that has never been seen."
                        "\n\n"
                        "In the build, the unmapped report names 'spain' and 'españa'. Whether the shop has started selling to Spain is a business question, and the cleaning code should make sure somebody asks it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: payment methods in 1,250 orders",
                "body": (
                    "A payment-method column has 11 raw labels in 1,250 orders: card 412, Card 236, CARD 51, credit card 88, debit card 97, cash 190, Cash 45, e-wallet 61, ewallet 12, voucher 27 and instalments 31."
                    "\n\n"
                    "Normalising case leaves 8 labels: card 699, cash 235, debit card 97, credit card 88, e-wallet 61, instalments 31, voucher 27 and ewallet 12. Note that 'card' alone was split three ways and looked like 412 orders; it is 699."
                    "\n\n"
                    "A mapping table that sends credit card and debit card to card, and e-wallet and ewallet to e-wallet, gives card 884, cash 235 and e-wallet 73. Two labels remain unmapped: instalments (31) and voucher (27), 58 orders or 4.6% of the total."
                    "\n\n"
                    "Suppose instalments did not exist last month. Reported as unmapped, the label tells the team that a pay-later option has gone live and needs its own category. Sent to 'other', it disappears into a group of 58 orders that looks no different from last month's vouchers."
                    "\n\n"
                    "If the analysis later needs credit and debit separately, the mapping must not have destroyed them: keep the raw label column, or map to a hierarchy in which credit card and debit card both sit under card."
                ),
            },
            "code": {
                "title": "From 13 raw payment labels to a reviewed mapping with an unmapped report",
                "source": _CODE_CATEGORIES,
                "explanation": (
                    "The 13 raw labels shrink to 8 once case and spacing are normalised, and the value counts show which matter most: card with 125 rows, then cash with 75. The mapping turns them into card 175, cash 75 and e-wallet 75. 'voucher' (50 rows) and 'instalments' (25) are not in the table; they are kept and reported, 18.8% of the rows. With fillna('other') the same 75 rows become one anonymous category and the report of new labels is gone."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, decide what to do with the three unmapped country labels. Add entries to COUNTRY_ALIASES where you are sure, run standardise_categories again, and write the reason for each decision.",
                "Extend the mapping in the code above into a two-level hierarchy, method and family, so that the methods can be reported separately and also as electronic payment against cash.",
                "Write a check that fails when more than 2% of an extract's labels are unmapped, and decide what it should print so that the person who reads it can act.",
            ],
            "build_step": 5,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Dates and time zones",
            "definition": "Date cleaning parses formats, resolves ambiguous day-month orders and stores timestamps with an explicit time zone.",
            "application": "Converting local timestamps to UTC before comparing events across regions prevents ordering errors around daylight-saving changes.",
            "pitfall": "Assuming every timestamp is in local time misplaces events by hours when a source switches to UTC.",
            "objectives": [
                "Parse dates against an explicit list of formats with a documented day-first or month-first convention, rejecting impossible dates, as parse_date does in Step 4 of the build.",
                "Convert local timestamps to UTC and recognise the local times that do not exist, or occur twice, at a clock change, as london_to_utc does in Step 4 of the build.",
                "Compute durations and the order of events correctly across daylight-saving changes and between time zones.",
            ],
            "sections": [
                {
                    "title": "Formats and the day-month ambiguity",
                    "body": (
                        "ISO 8601 dates, written year-month-day as in 2024-03-05, are unambiguous, and as text they even sort in date order. Most other formats are not. A slash date such as 05/03/2024 is 5 March when the day comes first, as in the United Kingdom, and 3 May when the month comes first, as in the United States. Every date whose day is 12 or less and differs from its month can be read both ways: in 2024 that is 132 of the 366 days, 36%."
                        "\n\n"
                        "The convention is a property of the source, not of each value, so resolve it once per source and write it down. The data can supply evidence. A single value whose first number exceeds 12, such as 13/03/2024, can only be day first. A sequence helps too: in an export of January orders, 04/01/2024 read month first would be 1 April, outside the period."
                        "\n\n"
                        "Other traps of the same kind: two-digit years (is 24 the year 1924 or 2024?), month names in other languages, and spreadsheet serial numbers that count days from an epoch. Parse against an explicit list of formats, reject anything else with a reason, and reject impossible dates such as 30 February rather than rolling them into March."
                        "\n\n"
                        "Store parsed dates in ISO form or as a real date type, never again as local-convention text."
                    ),
                },
                {
                    "title": "Instants, offsets and time zones",
                    "body": (
                        "Three different things are often all called a time zone."
                        "\n\n"
                        "- A naive local time is what a wall clock shows, such as 2024-10-27 01:20, with no indication of where. On its own it does not identify an instant.\n"
                        "- An offset is a fixed difference from Coordinated Universal Time (UTC), such as +01:00. A local time with its offset, 2024-10-27T01:20+01:00 in ISO 8601, identifies exactly one instant.\n"
                        "- A time zone, such as Europe/London in the IANA time-zone database, is a set of rules that gives the offset in force at every instant, past and future, including clock changes and political decisions to change them."
                        "\n\n"
                        "The robust practice follows from these definitions. Convert every timestamp to UTC as soon as it enters the data, using the time zone of the source; keep it in UTC for storage, comparison and arithmetic; and convert to local time only for display. If local time matters for the analysis, as with opening hours or the hour of a purchase, keep the zone name in its own column so that the local time can be recomputed."
                        "\n\n"
                        "Python's datetime with zoneinfo, and pandas' tz_localize and tz_convert, implement these rules from the IANA database."
                    ),
                },
                {
                    "title": "Clock changes: gaps and repeated hours",
                    "body": (
                        "London's clocks follow a simple rule: British Summer Time, UTC+1, starts at 01:00 UTC on the last Sunday of March and ends at 01:00 UTC on the last Sunday of October. On the spring day the local clock jumps from 01:00 to 02:00, so local times from 01:00 to 01:59 do not exist. On the autumn day it goes back from 02:00 to 01:00, so those local times occur twice. Python marks the two occurrences with the fold attribute; fold=0 is the earlier one."
                        "\n\n"
                        "To convert a local time, try each possible offset and keep the candidates that are consistent with the rule at the resulting instant: no candidate means the time never existed, two mean it is ambiguous. That is exactly the algorithm of london_to_utc in the build, which agrees with zoneinfo on every half-hour of 2023 to 2025."
                        "\n\n"
                        "Durations computed from local times go wrong on these days: a night shift from 22:00 to 06:00 lasted 7 hours in London on 30-31 March 2024 and 9 hours on 26-27 October."
                        "\n\n"
                        "Different zones change on different dates. In 2024 New York moved its clocks on 10 March and London on 31 March, so for three weeks the two cities were 4 hours apart rather than 5. The code below shows a fixed 5-hour offset putting a New York event after a London one that it in fact preceded."
                    ),
                },
                {
                    "title": "When a source switches to UTC",
                    "body": (
                        "A series of timestamps can change its convention part-way through: a system upgrade starts writing UTC where it used to write local time, or a new data feed uses a different zone from the old one. Nothing in a single value reveals the switch, and assuming the old convention misplaces every later event by the offset, an hour in a British summer and more elsewhere."
                        "\n\n"
                        "Switches show up in patterns rather than values:"
                        "\n\n"
                        "- the daily profile of events shifts, such as a lunchtime peak moving from 12:00 to 11:00 in summer;\n"
                        "- events tied to a known local time, such as a shop opening at 09:00, appear an hour early or late;\n"
                        "- on clock-change days an hour of events is missing or doubled."
                        "\n\n"
                        "Compare the hourly distribution before and after suspected dates, and check the source's documentation and release notes. When a switch is confirmed, record its date in the recipe and convert each part of the series with its own rule."
                        "\n\n"
                        "Prevention is cheaper: ask every source to send UTC or a local time with its offset, and add a validation rule that compares the hourly profile of each new extract with previous ones."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a night shift across the clock change",
                "body": (
                    "A London warehouse pays night workers by the hour. One shift runs from 22:00 on Saturday 26 October 2024 to 06:00 on Sunday 27 October. The wall clock says 8 hours."
                    "\n\n"
                    "Converted to UTC, the shift starts at 21:00 UTC, because London is still on summer time (UTC+1) at 22:00, and ends at 06:00 UTC, because at 02:00 local time the clocks went back to GMT. The shift lasted 9 hours. A payroll that subtracts local times pays every night worker one hour too little that night."
                    "\n\n"
                    "In spring it is the other way round. A shift from 22:00 on Saturday 30 March to 06:00 on Sunday 31 March starts at 22:00 UTC and ends at 05:00 UTC: 7 hours, although the wall clock again says 8."
                    "\n\n"
                    "The same payroll file shows a date as 03/04/2024. Read day first, as the British system writes it, that is 3 April; read month first, 4 March, 30 days earlier. Both are valid dates, so no check on the value alone can find the error. The convention has to come from the source, and the recipe has to state it."
                ),
            },
            "code": {
                "title": "Ordering events across time zones and measuring shifts across clock changes",
                "source": _CODE_DATES,
                "explanation": (
                    "On 20 March 2024 New York was already on summer time, UTC−4, while London was still at UTC+0. The 09:00 New York event therefore happened at 13:00 UTC, before London's 13:30; a fixed 5-hour offset puts it at 14:00 and reverses the order. In January the fixed offset happens to be right. Both night shifts read 8 hours on the wall clock but lasted 7 and 9 hours. London 01:30 on 31 March does not exist; on 27 October it exists twice, with offsets of 1 and 0 hours."
                ),
            },
            "practice": [
                "In Step 4 of the build notebook, run london_to_utc on every half-hour of 27 October 2024 and count how many local times are ambiguous. Do the same for 31 March and count the nonexistent ones.",
                "Exercise 3 of the build counts the slash dates in the export that can be read both ways. Explain why 13 of the 38 slash dates depend on the day-first convention, and what the other 25 tell you about it.",
                "Add an event in Sydney at 09:00 on 20 March 2024 (zone Australia/Sydney) to the code above and print all the events in UTC order.",
                "A log switched from London local time to UTC on 1 June. Describe how the hourly count of events would look before and after the switch, and write a check that would detect it.",
            ],
            "build_step": 4,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Documenting a cleaning recipe",
            "definition": "A cleaning recipe is an ordered, executable record of each transformation, its reason and the rows it affected.",
            "application": "Recording the recipe lets a reviewer reverse a decision and lets next month's data receive the same treatment.",
            "pitfall": "A narrative description that omits thresholds and order cannot be reproduced even by its author.",
            "objectives": [
                "Express a cleaning procedure as an ordered list of steps with parameters and reasons, run by one function, as apply_step does in Step 9 of the build.",
                "Produce a log of rows in, rows out and cells changed for every step, and a before-and-after report for every column.",
                "Identify a recipe version with a content hash and rerun it unchanged on a new extract, explaining every difference in the log.",
            ],
            "sections": [
                {
                    "title": "What a recipe records",
                    "body": (
                        "A cleaning recipe is code or configuration that a program executes, not a description of what someone did. For every step it records:"
                        "\n\n"
                        "- the operation and its parameters: thresholds, formats, the version of each mapping table;\n"
                        "- the reason, in a sentence a reviewer can disagree with;\n"
                        "- its effect: rows in, rows out, cells changed, and the identifiers of the rows it dropped or flagged."
                        "\n\n"
                        "Around the steps it records the inputs (file name, a hash of the contents, the extract date), the versions of the software that ran it, and the outputs."
                        "\n\n"
                        "The build's clean_orders is such a recipe. Each of its nine steps passes through apply_step with a name and a reason, and the log it returns states, for example, that dropping re-entered orders took the table from 310 to 303 rows with a name similarity of at least 0.8, on the same day and amount. Parameters such as the threshold 0.8 and the cutoff 3.5 are arguments of the function, so a different choice is a different, visible call, not an edit buried in the code."
                        "\n\n"
                        "A narrative such as \"we removed duplicates and fixed the bad amounts\" records none of this. It cannot be checked, and it cannot be rerun."
                    ),
                },
                {
                    "title": "Order matters",
                    "body": (
                        "Steps interact, so the same steps in a different order give a different table. Three examples from the build's recipe:"
                        "\n\n"
                        "- Amounts must be parsed before re-entered orders are matched on them. As raw text, 7 of the 8 planted re-entries carry an amount written differently from the original, such as '£12.31' against '12.31', so a match on the raw strings would find at most one of them.\n"
                        "- Countries must be standardised before they are validated, or every 'uk' fails the rule that the country is a market.\n"
                        "- Exact copies should go before the outlier scores are computed, or duplicated rows count twice in the median and the MAD."
                        "\n\n"
                        "Other orderings are judgement calls. Imputing missing values before detecting outliers can hide outliers behind imputed typical values; detecting outliers first can flag values that imputation would have explained. Neither order is always right, which is exactly why the order must be written into the recipe rather than left to whoever runs it."
                        "\n\n"
                        "A useful test of a recipe is to ask, for each pair of neighbouring steps, whether swapping them would change the output. Where it would, the reason for the chosen order belongs in the log."
                    ),
                },
                {
                    "title": "Logs, before-and-after reports and reversal",
                    "body": (
                        "Three habits make every cleaning decision reviewable and reversible."
                        "\n\n"
                        "1. Never change the raw data. Every step reads its input and returns a new table, so the raw extract is always there to start again from.\n"
                        "2. Log what each step did, with identifiers. The build's log counts rows and cells, and its review list names the order ids behind every rule failure and every flag. A reviewer who asks why order A1301 disappeared finds the step, its reason and its threshold.\n"
                        "3. Compare the table before and after. The build's before-and-after report shows country labels falling from 28 to 8, and also missing amounts rising from 10 to 16, because unreadable values became honest gaps. A report that shows only improvements is hiding something."
                        "\n\n"
                        "Reversing a decision then means changing one line of the recipe and running it again, not trying to undo edits by hand. If the shop confirms that the three decimal-comma amounts were pounds and pence, the recipe gains one step with its reason, and every output made from now on includes it."
                    ),
                },
                {
                    "title": "Rerunning on new data",
                    "body": (
                        "A recipe earns its keep the second time it runs. Next month's extract goes through exactly the same steps, with exactly the same thresholds, and the differences between the two logs describe what changed in the data rather than in the treatment."
                        "\n\n"
                        "Identify each version of the recipe by a fingerprint, such as a hash of its steps and parameters, and store the fingerprint with every output. The code below hashes its recipe with SHA-256; changing a threshold, a reason or the order of the steps changes the fingerprint, so any output can be traced to the exact recipe that produced it."
                        "\n\n"
                        "A recipe should also fail loudly when its assumptions stop holding: when an expected column is missing, when the share of unmapped labels exceeds a limit, when more rows are dropped than ever before. A silent recipe applied to data it was not written for is worse than no recipe, because its output looks trustworthy."
                        "\n\n"
                        "Finally, test the recipe itself. The build does this by planting known problems in generated exports and counting what the recipe finds; on real data, a small hand-checked sample plays the same role."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the same recipe on two months",
                "body": (
                    "Treat the build's export with seed 0 as January and the export with seed 1 as February, and run clean_orders unchanged on both."
                    "\n\n"
                    "January: 314 rows, 310 after dropping exact copies. Parsing changes 310 amount cells, 310 quantity cells and 620 date cells. Tidying emails changes 56 cells, standardising countries 125 and tidying names 16. Dropping re-entered orders takes the table to 303 rows, and 5 amounts are flagged."
                    "\n\n"
                    "February: again 314 rows and 310 after exact copies, but tidying emails now changes 46 cells, countries 134 and names 20, and 8 re-entered orders are dropped, leaving 302 rows. Five amounts are flagged again, and the rule that amounts stay below £5,000 now fails 3 rows instead of 2."
                    "\n\n"
                    "Every difference has a cause in the data, not in the treatment: February has fewer missing emails, more non-standard country spellings and one more re-entered order that the threshold catches. A reviewer comparing the logs side by side can ask about each change, and the answer is always in the rows the log points to. Had someone cleaned February by hand, nobody could say whether a difference came from the data or from the cleaner."
                ),
            },
            "code": {
                "title": "A recipe as data, with a fingerprint and a log for each run",
                "source": _CODE_RECIPE,
                "explanation": (
                    "The recipe is data: three steps with parameters and reasons, and its SHA-256 fingerprint, 79a28a43c2ac, identifies this exact version. January's four rows lose the blank id and the 40-item order, ending with 2; February's two rows lose the 25-item order, ending with 1. The log records rows in and out for every step, and the 3 and 2 rows whose amounts were converted. Changing any parameter or reason changes the fingerprint, so every output can be traced to the recipe that made it."
                ),
            },
            "practice": [
                "In the final section of the build notebook, call clean_orders with threshold=0.7 instead of 0.8 and compare the two logs line by line. Which step changes, and by how many rows?",
                "Add a source entry to the recipe in the code above, with the number of input rows and a SHA-256 hash of the input, and print it with each month's log.",
                "Rewrite this narrative as a recipe with parameters: 'We removed duplicates, fixed the bad amounts and dropped the outliers.' List every decision the narrative leaves open.",
            ],
            "build_step": 9,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────
        {
            "title": "Validating the cleaned data",
            "definition": "Validation checks the cleaned data against explicit constraints such as types, ranges, uniqueness and referential consistency.",
            "application": "Automated assertions run after every rebuild catch a broken join or a new bad category before it reaches a report.",
            "pitfall": "Validating only summary statistics misses row-level failures that cancel out in the aggregate.",
            "objectives": [
                "Write row-level rules for presence, range, domain, cross-column consistency and uniqueness, and run them with a rules engine such as check_rules in Step 8 of the build.",
                "Check the uniqueness of a lookup key and the row count of a join, and detect a join that multiplies rows.",
                "Show with an example how errors that cancel in an aggregate pass a summary check but fail row-level rules.",
            ],
            "sections": [
                {
                    "title": "Kinds of constraint",
                    "body": (
                        "A validation rule is a statement about the data that must hold, written as code. Most rules fall into a few kinds."
                        "\n\n"
                        "- Schema: the expected columns exist and have the expected types.\n"
                        "- Presence: required values are not missing.\n"
                        "- Range and domain: a quantity between 1 and 20; a country in the list of markets.\n"
                        "- Cross-column: an order ships on or after the day it was placed; an amount equals price × quantity.\n"
                        "- Uniqueness: a key identifies one row.\n"
                        "- Referential: every customer id in the orders exists in the customer table.\n"
                        "- Distributional: the row count, or the share of unmapped labels, is within an expected range."
                        "\n\n"
                        "Give every rule a name that states what should be true, and a severity: an error stops the pipeline, a warning is reported and the run continues. A rule that concerns an optional value should pass when the value is missing, so that completeness is checked once, by its own presence rule; otherwise one gap fails several rules and the report becomes noise."
                        "\n\n"
                        "The build's Step 8 states eight such rules plus a uniqueness check on order_id, each as a name and a predicate that returns True when a row passes."
                    ),
                },
                {
                    "title": "Joins: cardinality and coverage",
                    "body": (
                        "Joins are where cleaned tables most often break, because a join silently trusts its key. A left join of orders to customers assumes that each customer id appears once in the customer table. If an id appears twice, every order of that customer is duplicated, and every total computed afterwards is wrong. If an id is missing from the customer table, a left join fills its columns with missing values, and an inner join drops the order without a word."
                        "\n\n"
                        "Each failure has a cheap check:"
                        "\n\n"
                        "- before the join, assert that the lookup key is unique;\n"
                        "- after a many-to-one left join, assert that the row count has not changed;\n"
                        "- count the rows whose key found no match, and fail above an agreed share."
                        "\n\n"
                        "pandas' merge can enforce the first of these itself: with validate='many_to_one' it raises an error when the right-hand key is not unique."
                        "\n\n"
                        "In the code below, the customer table lists C2 twice. The join turns 4 orders into 5 rows, and the total amount moves from 120.00 to 85.00, because C2's order happens to be the damaged, negative one. A uniqueness check on the lookup key would have stopped the run before the join."
                    ),
                },
                {
                    "title": "Why summaries are not enough",
                    "body": (
                        "Summary checks are attractive because they are cheap: compare the row count, the total or the mean with last month's, and alarm if it moves too far. They do catch big failures, such as a file that arrived half empty. But a sum adds errors in both directions, and errors of opposite sign cancel. In the code below, one amount has had its sign flipped (35 became −35) and another has a mistyped digit (15 became 85); the mean, 30.00, and the total, 120.00, are exactly what price × quantity implies, so the summary check passes while two of four rows are wrong."
                        "\n\n"
                        "The opposite failure is just as common. One wrong row among a million barely moves a mean, yet that row may be a customer who was charged a hundred times too much."
                        "\n\n"
                        "Row-level rules see both. They also say which rows fail, which a summary never can, so a failure is something to fix rather than something to worry about."
                        "\n\n"
                        "Use both kinds. Summary checks guard against wholesale breakage between extracts; row rules guard against individual errors and point to them. The build's review list is the row-level half: every entry is an order id with the rule it broke."
                    ),
                },
                {
                    "title": "Running validation as part of every build",
                    "body": (
                        "Validation only protects results if it runs every time, automatically, on every rebuild of the cleaned data."
                        "\n\n"
                        "- Keep the rules with the cleaning recipe, under version control, so that a change in a rule is reviewed like a change in the code.\n"
                        "- Run them as the last step of the pipeline, and make an error-level failure stop it before any report is produced.\n"
                        "- Report failures by rule, with the identifiers of the failing rows, as the build's review list does.\n"
                        "- Move failing rows to a quarantine table instead of deleting them, so that they can be fixed and readmitted.\n"
                        "- Track the number of failures per rule from one extract to the next: a sudden rise means the source has changed."
                        "\n\n"
                        "Test the rules themselves. A rule that never fails may be checking nothing: give it known-bad rows and confirm that it fails on them. The build does this twice, with small practice cases for check_rules and with the score table, where every planted bad quantity, unknown country and early ship date was reported on four different exports."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a plausible mean hiding five wrong rows",
                "body": (
                    "In the build's order export, 298 amounts can be read. Their mean is £109.57 and their total £32,650.51. A summary check that only asks whether the mean order lies between £20 and £200 passes."
                    "\n\n"
                    "Row-level checks tell a different story. Five orders lost their decimal point, and those five rows alone add up to £19,313.00, 59.2% of the total. Without them, the other 293 orders have a mean of £45.52, less than half the reported figure. A revenue report built on the summary check would more than double the shop's apparent takings."
                    "\n\n"
                    "The rules of Step 8 point to the rows. The business limit, an amount of at most £5,000, catches 2 of the 5 slips, the two whose true values were above £50. The robust outlier flag of Step 7 catches all 5. The presence rule names 16 orders whose amounts are missing or unreadable, so that the total can be reported with the right caveat. Every entry in the review list carries an order id, so each can be checked against the till receipts."
                    "\n\n"
                    "No single rule found everything. The business limit, the statistical flag and the presence rule each saw part of the problem, which is the usual case and the reason for running all of them."
                ),
            },
            "code": {
                "title": "A summary check that passes and row rules that fail, before and after a join",
                "source": _CODE_VALIDATION,
                "explanation": (
                    "The damaged table has the same mean, 30.00, and total, 120.00, as the amounts implied by price × qty, so the summary check passes. The row rules do not: A2 is negative, A2 and A4 disagree with price × qty, and A4's customer C9 is not in the lookup table. The lookup lists C2 twice, so the left join turns 4 orders into 5 rows and the total becomes 85.00. Checking that the lookup key is unique catches the cause before the join."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, add a rule that the amount per item (amount divided by quantity) is at most £2,000, letting it pass when the amount is missing or the quantity is not positive. Run check_rules again and compare the failing rows with the amounts flagged in Step 7.",
                "Call pandas' merge with validate='many_to_one' on the two tables in the code above, read the error it raises, and fix the lookup table so that it passes.",
                "Write a summary check for the build's export (row count and total amount within 20% of the previous extract), then construct a damaged export that passes it but fails at least three row rules of Step 8.",
            ],
            "build_step": 8,
        },
    ],
    "references": [
        {"title": "pandas: working with missing data", "url": "https://pandas.pydata.org/docs/user_guide/missing_data.html"},
        {"title": "OpenRefine documentation", "url": "https://openrefine.org/docs"},
        {"title": "IANA time zone database", "url": "https://www.iana.org/time-zones"},
        {"title": "W3C Data on the Web Best Practices", "url": "https://www.w3.org/TR/dwbp/"},
    ],
    "capstone": None,
    "notebook_title": "A cleaning recipe",
    "from_scratch": {
        "title": "Build a data-cleaning toolkit",
        "summary": (
            "You build a data-cleaning toolkit in plain Python, one small tested function at a time: a profiler that shows the shapes of raw values, a missing-value audit, parsers for amounts and dates that report every value they cannot read, a conversion of London local times to UTC across the clock changes, text normalisation with an alias table, fuzzy duplicate detection with edit distance and blocking, robust outlier flags, a validation-rules engine, and a cleaning log with a before-and-after report. You then run them as one recipe on a messy order export and score the result against the problems that were planted in it."
            "\n\n"
            "Building each piece yourself shows where cleaning goes wrong: a converter that turns unreadable values into silent gaps, a date read the wrong way round, a duplicate rule that deletes genuine repeat orders, an outlier rule that mistakes a skewed tail for errors, a fix that nobody can trace. You need basic Python (lists, dicts, loops and functions) and the lessons on profiling, missingness, types, duplicates and outliers."
        ),
        "notebook": {
            "path": "data-cleaning/build_from_scratch.ipynb",
            "title": "Build it from scratch: a data-cleaning toolkit",
            "description": (
                "A guided notebook in nine steps with 24 functions to write, each checked against a hidden reference: "
                "profiling, a missing-value audit, parsers with error reports, dates and time zones, category "
                "standardisation, fuzzy duplicates, robust outlier flags, validation rules and a cleaning log, ending "
                "with the whole recipe scored on four generated exports."
            ),
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Profile the raw table",
                "goal": "Read the export as text and profile every column before changing anything: blanks, distinct values, the most common value and the shapes of the values.",
                "you_write": ["value_shape(text)", "profile_column(values)"],
                "check": "The country column has 28 distinct labels and 14 shapes, with 'United Kingdom' the most common at 87 of 314 rows; order_id has 308 distinct values in 314 rows, and the most common amount is the placeholder '-'.",
            },
            {
                "title": "A missing-value audit",
                "goal": "Recognise blank and disguised missing values, count them per column, and test whether missingness depends on an observed column.",
                "you_write": [
                    "is_missing(value)",
                    "missing_audit(rows, columns)",
                    "missing_by_group(rows, column, group_column)",
                ],
                "check": "Email is missing in 58 rows (18.5%), although only 32 are blank, and for 51.1% of store orders against 2.4% of web orders; pandas' default reading finds 48 missing emails because it keeps '-' as text.",
            },
            {
                "title": "Type coercion with an error report",
                "goal": "Parse amounts written with and without a pound sign, currency code or thousands separators, refuse ambiguous values, and keep missing values apart from unreadable ones.",
                "you_write": ["parse_amount(text)", "coerce_column(values, parser)"],
                "check": "298 of the 314 amounts are read, 10 are missing and 6 are reported as unreadable (three decimal commas, 'twelve', '17.21.0' and 'see note'), where pd.to_numeric(errors='coerce') silently returns NaN for 146.",
            },
            {
                "title": "Dates and time zones",
                "goal": "Parse dates in three formats under a documented day-first convention, and convert London local times to UTC across the clock changes, reporting times that never happened or happened twice.",
                "you_write": [
                    "parse_date(text, day_first=True)",
                    "last_sunday(year, month)",
                    "london_to_utc(local)",
                ],
                "check": "Two impossible order dates are reported and all 12 missing ship dates belong to March orders; London 01:30 on 31 March 2024 is nonexistent and 01:30 on 27 October ambiguous, and the conversion agrees with zoneinfo on all 52,608 half-hours of 2023 to 2025.",
            },
            {
                "title": "Text normalisation and category standardisation",
                "goal": "Normalise Unicode, case and whitespace without touching punctuation, then map labels to standard categories through an alias table that reports what it does not know.",
                "you_write": ["normalise_text(text)", "standardise_categories(values, aliases)"],
                "check": "The 28 country labels become 19 after normalisation and 8 after the alias table: the five markets plus 'untied kingdom' (2 rows), 'spain' (2) and 'españa' (1), which are reported as unmapped.",
            },
            {
                "title": "Fuzzy duplicate detection",
                "goal": "Compute the Levenshtein distance by dynamic programming, turn it into a name similarity, and compare only rows that share a block key.",
                "you_write": ["edit_distance(a, b)", "name_similarity(a, b)", "candidate_pairs(keys)"],
                "check": "Blocking on the order date leaves 560 of 49,141 pairs; names alone at a similarity of 0.8 match 6 pairs that are neither re-entries nor copies, while names plus equal amounts find 7 of the 8 re-entered orders with no false match.",
            },
            {
                "title": "Outlier flags with IQR and MAD",
                "goal": "Compute Tukey's fences and modified z-scores from the median and the MAD, and compare them with a 3-SD rule on raw and log-transformed amounts.",
                "you_write": ["iqr_bounds(values, k=1.5)", "robust_z(values)"],
                "check": "Tukey's fences on pounds flag 17 orders, 12 of them genuine; the modified z-score of log(amount) flags exactly the 5 lost decimal points, whose scores are at least 5.07 while no other order exceeds 2.29.",
            },
            {
                "title": "A validation-rules engine",
                "goal": "Run named row-level rules for presence, range, domain and cross-column consistency over the typed table, and find keys that occur more than once.",
                "you_write": ["check_rules(rows, rules)", "duplicate_keys(rows, column)"],
                "check": "The rules report 2 impossible dates, 3 shipments before their order, 16 missing or unreadable amounts, 2 amounts above £5,000, 4 bad quantities and 5 unknown countries; six order ids repeat, four as identical copies and two with different amounts.",
            },
            {
                "title": "A cleaning log and a before-and-after report",
                "goal": "Run every step of the recipe through one function that records rows in, rows out and cells changed, then compare each column before and after cleaning.",
                "you_write": [
                    "apply_step(rows, log, step, reason, transform)",
                    "before_after_report(before, after, columns)",
                ],
                "check": "The nine-step log takes the export from 314 rows to 303; the report shows country labels falling from 28 to 8 and missing amounts rising from 10 to 16, as unreadable values become explicit gaps.",
            },
        ],
        "outcome": (
            "A logged nine-step cleaning recipe built from 21 tested functions. On the export it was developed on and on three "
            "fresh ones it found every planted exact copy, unreadable amount, impossible date, decimal-point slip, early ship date, "
            "bad quantity, unknown country and conflicting order id, and reported nothing that was not planted; it found 7 of the "
            "8 re-entered orders on the first export, missing a name with two swapped letters, and 8 of 8 on each fresh one."
        ),
    },
}
