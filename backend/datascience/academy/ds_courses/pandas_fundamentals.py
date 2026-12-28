"""Course 7: pandas Fundamentals.

See ``datascience.academy.ml_courses`` for the detailed lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_SERIES = '''import pandas as pd

df = pd.DataFrame({"product": ["tea", "coffee", "mug", "tea"],
                   "quantity": [2, 1, None, 4],
                   "price": [4.5, 7.25, 12.0, 4.5]})
print({name: str(kind) for name, kind in df.dtypes.items()})   # the gap made quantity float64

no_coffee = df[df["product"] != "coffee"]
print("labels after filtering:", no_coffee.index.tolist())
print("iloc[1]:", no_coffee.iloc[1]["product"], "| loc[2]:", no_coffee.loc[2]["product"],
      "| label 1 still there:", 1 in no_coffee.index)

stock = pd.Series([5, 2, 7], index=["tea", "mug", "coffee"])
incoming = pd.Series([10, 4, 1], index=["coffee", "tea", "jam"])
print("aligned by label:", (stock + incoming).to_dict())
print("with fill_value=0:", stock.add(incoming, fill_value=0).to_dict())
print("by position:", (stock.to_numpy() + incoming.to_numpy()).tolist())
'''

_CODE_LOADING = '''import io
import pandas as pd

text = "customer_id,postcode,amount,note\\n00042,02134,10,ok\\n00017,10001,,unknown\\n00108,,3.5,late\\n"
raw = pd.read_csv(io.StringIO(text))
print("inferred:", {c: str(t) for c, t in raw.dtypes.items()})
print("customer_id:", raw["customer_id"].tolist(), "| postcode:", raw["postcode"].tolist())

typed = pd.read_csv(io.StringIO(text), dtype={"customer_id": str, "postcode": str},
                    na_values=["unknown"])
print("explicit:", typed["customer_id"].tolist(), typed["postcode"].tolist(), typed["note"].tolist())
print("missing per column:", typed.isna().sum().to_dict())

column = "\\n".join(["code"] + [str(i) for i in range(1, 50_001)] + ["X12"])
late = pd.read_csv(io.StringIO(column))
print("50,000 numbers and one 'X12' at the end ->", late["code"].dtype, "| first value:", repr(late["code"].iloc[0]))
'''

_CODE_SELECTING = '''import warnings
import pandas as pd

df = pd.DataFrame({"product": ["tea", "coffee", "mug", "tea"], "price": [4.5, 7.25, 12.0, 4.5]},
                  index=[30, 10, 20, 40])
print("loc[10:40] labels:", df.loc[10:40].index.tolist())    # label slice: both ends included
print("iloc[1:3] labels: ", df.iloc[1:3].index.tolist())     # position slice: end excluded
print("loc[[20, 30], 'price']:", df.loc[[20, 30], "price"].tolist())
try:
    df.loc[0]
except KeyError as error:
    print("df.loc[0] -> KeyError", error, "| df.iloc[0] ->", df.iloc[0]["product"])

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    df[df["product"] == "coffee"]["price"] = 8.0              # chained assignment
print("after chained assignment:", df["price"].tolist(), "| warning:", type(caught[0].message).__name__)

df.loc[df["product"] == "coffee", "price"] = 8.0             # one .loc call: works
print("after df.loc[mask, 'price'] = 8.0:", df["price"].tolist())
'''

_CODE_FILTERING = '''import numpy as np
import pandas as pd

df = pd.DataFrame({"product": ["tea", "coffee", "mug", "coffee", "tea", "mug"],
                   "price": [4.5, 7.25, 12.0, 7.25, 4.5, np.nan],
                   "quantity": [2, 1, 2, 5, 3, 1]})
try:
    df[df.price > 7 & df.quantity >= 2]
except ValueError as error:
    print("without parentheses:", str(error)[:46], "...")

both = df[(df["price"] > 7) & (df["quantity"] >= 2)]
print("with parentheses:", both.index.tolist())
print("price > 7:", int((df["price"] > 7).sum()),
      "| ~(price > 7):", int((~(df["price"] > 7)).sum()),
      "| price <= 7:", int((df["price"] <= 7).sum()), "of", len(df))
print("price != 7.25 keeps the missing price:", df[df["price"] != 7.25].index.tolist())
print("isin:", df[df["product"].isin(["tea", "mug"])].index.tolist())
print("share of orders over 7:", round((df["price"] > 7).mean(), 3))
'''

_CODE_SORTING = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
df = pd.DataFrame({"store": rng.integers(0, 3, 40), "arrival": np.arange(40)})
default = df.sort_values("store")
stable = df.sort_values("store", kind="stable")
def ties_in_order(result):
    return all(result.groupby("store")["arrival"].apply(lambda s: s.is_monotonic_increasing))
print("ties keep their order: default", ties_in_order(default), "| kind='stable'", ties_in_order(stable))

prices = pd.DataFrame({"item": ["a", "b", "c", "d"], "price": [7.25, np.nan, 4.5, 7.25]})
print("descending, gaps last:", prices.sort_values("price", ascending=False, kind="stable")["item"].tolist())
print("gaps first:", prices.sort_values("price", na_position="first")["item"].tolist())

dates = pd.Series(["2024-03-09", "2024-1-15", "2024-02-11", "2023-12-30"])
print("sorted as text:", dates.sort_values().tolist())
parsed = pd.to_datetime(dates, format="%Y-%m-%d")
print("sorted as dates:", parsed.sort_values().dt.strftime("%Y-%m-%d").tolist())
'''

_CODE_MISSING = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
values = rng.normal(50, 10, size=(1000, 10))
values[rng.random((1000, 10)) < 0.10] = np.nan          # 10% of cells missing at random
df = pd.DataFrame(values, columns=[f"x{i}" for i in range(10)])

print("missing per column:", df.isna().sum().tolist())
print("rows left by dropna():", len(df.dropna()), "of", len(df))
print("rows left by dropna(subset=['x0']):", len(df.dropna(subset=["x0"])))
print("expected share of complete rows, 0.9 ** 10 =", round(0.9 ** 10, 3))

s = pd.Series([2.0, np.nan, 4.0])
print("sum:", s.sum(), "| mean:", s.mean(), "| count:", s.count(), "| len:", len(s))
print("all missing -> sum:", pd.Series([np.nan, np.nan]).sum(),
      "| sum(min_count=1):", pd.Series([np.nan, np.nan]).sum(min_count=1))
print("integers with a gap:", pd.Series([1, None, 3]).dtype, "| as Int64:", pd.Series([1, None, 3], dtype="Int64").tolist())
'''

_CODE_GROUPBY = '''import numpy as np
import pandas as pd

df = pd.DataFrame({"customer": ["ana", "ben", "ana", None, "ben", "ana"],
                   "amount": [10.0, 25.0, np.nan, 40.0, 15.0, 30.0]})
summary = df.groupby("customer").agg(rows=("amount", "size"), paid=("amount", "count"),
                                     total=("amount", "sum"), mean=("amount", "mean"))
print(summary)
print("sum of the group totals:", summary["total"].sum(), "| table total:", df["amount"].sum())
print("with dropna=False:", df.groupby("customer", dropna=False)["amount"].sum().to_dict())

df["share"] = df["amount"] / df.groupby("customer")["amount"].transform("sum")
print("share of own total:", df["share"].round(3).tolist())
'''

_CODE_MERGE = '''import pandas as pd

orders = pd.DataFrame({"order": [1, 2, 3, 4, 5], "customer": ["c1", "c2", "c1", "c9", "c3"],
                       "amount": [10.0, 20.0, 30.0, 40.0, 50.0]})
customers = pd.DataFrame({"customer": ["c1", "c2", "c3"], "segment": ["retail", "trade", "retail"]})

inner = orders.merge(customers, on="customer", how="inner")
left = orders.merge(customers, on="customer", how="left", indicator=True)
print("rows: orders", len(orders), "| inner", len(inner), "| left", len(left))
print(left[["order", "customer", "segment", "_merge"]].to_string(index=False))

doubled = pd.concat([customers, pd.DataFrame({"customer": ["c1"], "segment": ["trade"]})])
bad = orders.merge(doubled, on="customer", how="left")
print("with c1 listed twice:", len(bad), "rows, total amount", bad["amount"].sum(), "instead of", orders["amount"].sum())
try:
    orders.merge(doubled, on="customer", how="left", validate="many_to_one")
except pd.errors.MergeError as error:
    print("validate='many_to_one':", str(error).splitlines()[0])
'''

_CODE_DATETIME = '''import pandas as pd

text = pd.Series(["2024-01-05", "2024-01-31", "05/02/2024", "2024-02-30", None])
strict = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
print("parsed:", strict.dt.strftime("%Y-%m-%d").tolist())
print("NaT:", int(strict.isna().sum()), "of", len(text), "| missing before parsing:", int(text.isna().sum()))

d = strict.dropna()
print("year:", d.dt.year.tolist(), "| weekday:", d.dt.weekday.tolist(), "| day:", d.dt.day_name().tolist())
print("days between:", (d.iloc[1] - d.iloc[0]).days, "| month:", d.dt.to_period("M").astype(str).tolist())

utc = pd.Timestamp("2024-03-01 12:00", tz="UTC")
naive = pd.Timestamp("2024-03-01 12:00")
try:
    utc < naive
except TypeError as error:
    print("aware < naive ->", error)
print("aware == naive ->", utc == naive)
print("in New York:", utc.tz_convert("America/New_York"))
'''

_CODE_STRINGS = '''import pandas as pd

region = pd.Series(["North", "south ", "North", " North", "South", "East",
                    "north", None, "South", "south", "East", "North"])
print("distinct before:", region.nunique(), sorted(region.dropna().unique()))
clean = region.str.strip().str.replace(r"\\s+", " ", regex=True).str.title()
print("after cleaning:", clean.value_counts(dropna=False).to_dict())

codes = pd.Series(["order A-17", "order B-4", None, "refund A-3"])
print("contains 'A-':", codes.str.contains("A-", regex=False, na=False).tolist())
print("number:", codes.str.extract(r"-(\\d+)")[0].tolist())
print("zero-padded ids:", pd.Series([42, 17, 108]).astype(str).str.zfill(5).tolist())
try:
    region.upper()
except AttributeError as error:
    print("region.upper() ->", error)
'''

_CODE_APPLY = '''import time
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
df = pd.DataFrame({"qty": rng.integers(1, 6, 20_000), "price": rng.choice([4.5, 7.25, 12.0], 20_000)})
calls = 0
def revenue(row):
    global calls
    calls += 1
    return row["qty"] * row["price"] * (0.9 if row["qty"] >= 4 else 1.0)

start = time.perf_counter()
slow = df.apply(revenue, axis=1)
t_apply = time.perf_counter() - start
start = time.perf_counter()
fast = df["qty"] * df["price"] * np.where(df["qty"] >= 4, 0.9, 1.0)
t_vector = time.perf_counter() - start

print(f"Python calls: apply {calls:,} | vectorised 0")
print("identical results:", np.allclose(slow, fast), "| total revenue:", round(fast.sum(), 2))
print(f"this run: apply {t_apply * 1000:.0f} ms, vectorised {t_vector * 1000:.2f} ms,",
      "more than 20x faster:", t_apply > 20 * t_vector)
'''

_CODE_WORKFLOW = '''import io
import pandas as pd

RAW = """id,customer,day,region,qty,price
1,00042,2024-01-05,North,2,4.50
2,00017,2024-01-05,south ,1,7.25
3,00042,2024-02-30,north,3,7.25
4,00108,2024-02-02,NA,,4.50
5,00017,2024-03-09,South,5,7.25
"""
def load(text):
    return pd.read_csv(io.StringIO(text), dtype={"customer": str}, na_values=["NA"])
def tidy(df, log):
    df = df.assign(region=df["region"].str.strip().str.title().fillna("Unknown"),
                   day=pd.to_datetime(df["day"], format="%Y-%m-%d", errors="coerce"))
    log.append(f"invalid dates dropped: {df.loc[df['day'].isna(), 'id'].tolist()}")
    df = df[df["day"].notna()]
    return df.assign(revenue=df["qty"] * df["price"])
def validate(df):
    assert df["id"].is_unique, "duplicate order ids"
    assert df["region"].isin(["North", "South", "East", "Unknown"]).all(), "unknown region"
    assert (df["price"] > 0).all(), "non-positive price"
    return df

log = []
clean = validate(tidy(load(RAW), log))
log.append(f"rows: 5 loaded, {len(clean)} kept; revenue unknown for {int(clean['revenue'].isna().sum())}")
print("\\n".join(log))
print(clean.groupby("region").agg(orders=("id", "size"), revenue=("revenue", "sum")).to_dict("index"))
'''

SPEC = {
    "number": 7,
    "id": "pandas-fundamentals",
    "title": "pandas Fundamentals",
    "level": "Fundamental",
    "track": "Programming",
    "description": (
        "pandas is the workhorse library for tabular analysis in Python, and most of this "
        "platform's notebooks pass through it. This course teaches the core objects, the "
        "operations that answer everyday questions, and the habits that keep a table "
        "trustworthy from load to output."
    ),
    "prerequisites": [
        "Python Programming for Data Science or equivalent.",
        "Familiarity with NumPy arrays and basic file handling.",
    ],
    "prerequisite_courses": ["python-for-data-science", "numpy-fundamentals"],
    "outcomes": [
        "Load delimited, spreadsheet and JSON data with explicit types and missing-value rules",
        "Select, filter and sort a DataFrame without silent copy or alignment errors",
        "Summarise tables with groupby and combine them with validated joins",
        "Write a reproducible cleaning workflow from raw input to checked output",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Series and DataFrame",
            "definition": "A Series is a one-dimensional labelled array and a DataFrame is a two-dimensional table of Series sharing an index, with column labels naming the variables.",
            "application": "Representing an imported table as a DataFrame lets you align values by label rather than by physical position when columns are reordered.",
            "pitfall": "Assuming a DataFrame's integer index is a row identifier breaks after filtering, because the index keeps its original labels and leaves gaps.",
            "objectives": [
                "Describe a DataFrame as a set of typed columns sharing one index, and predict the dtype pandas gives a column of whole numbers with one gap.",
                "Distinguish a row's position from its label, and choose iloc or loc accordingly after a filter has left gaps in the index.",
                "Predict the result of adding two Series with different indexes, including the order of the labels and where NaN appears.",
            ],
            "sections": [
                {
                    "title": "A table stored column by column",
                    "body": (
                        "A DataFrame keeps each column as a separate one-dimensional array with a single data type, its dtype. Whole numbers are int64, decimals float64, true and false values bool, dates datetime64 and text, in pandas 3, the dedicated str type; a column that mixes kinds falls back to object, an array of arbitrary Python objects. df.dtypes lists the types and df.shape gives the number of rows and columns."
                        "\n\n"
                        "Storing by column is what makes pandas fast. Every value of a column has the same type, so NumPy can hold the column in one contiguous block of memory and apply an operation to all of it in compiled code. A row, by contrast, mixes types: one order has a number, a product name and a date."
                        "\n\n"
                        "The type is decided for the whole column, so one odd value changes it for every row. A column of whole numbers with a single gap becomes float64, because NaN, the marker pandas uses for a missing number, exists only among floating-point values; the quantity column in the code below shows exactly that. Selecting one column, df[\"quantity\"], returns a Series that carries the same index as the DataFrame."
                    ),
                },
                {
                    "title": "Positions and labels",
                    "body": (
                        "Every row has two addresses. Its position is where it sits now, counted from 0. Its label is its value in the index, the row's name. A freshly loaded table gets a RangeIndex, 0, 1, 2 and so on, so position and label coincide and it is easy to believe they are the same thing."
                        "\n\n"
                        "They part company as soon as rows are removed or reordered. Filtering keeps the labels of the surviving rows, so a table whose rows 0, 1, 2 and 3 lose row 1 is labelled 0, 2 and 3, and position 1 now holds label 2. In the code below, iloc[1] and loc[2] both return the mug, and label 1 no longer exists."
                        "\n\n"
                        "Choose the accessor by intent. iloc answers \"the second row as the table stands now\"; loc answers \"the row named 2, wherever it is\". When you want fresh consecutive labels, for example before exporting, call reset_index(drop=True); without drop=True the old labels are kept as a new column. A meaningful index, such as an order number moved into the index with set_index, makes every loc call self-explanatory."
                    ),
                },
                {
                    "title": "Alignment: matching by label",
                    "body": (
                        "When two Series meet in an arithmetic expression, pandas first lines them up by label. For each label in the union of both indexes it combines the two values, and a label present on only one side produces NaN:"
                        "\n\n"
                        "    (a + b)[ℓ] = a[ℓ] + b[ℓ]  for every label ℓ in L_a ∪ L_b,  with NaN for a missing side"
                        "\n\n"
                        "If the two indexes are identical, their order is kept; otherwise pandas sorts the union. In the code below, stock plus incoming gives coffee 17, jam NaN, mug NaN and tea 9, in alphabetical order. Adding the raw arrays by position would instead give 15, 6 and 8, pairing tea's stock with coffee's delivery."
                        "\n\n"
                        "Alignment is why two columns computed in different row orders still meet correctly, and why assigning a Series to a column, df[\"new\"] = s, places each value at the row with the same label rather than the same position. When a missing side should count as zero, use the method form with fill_value: stock.add(incoming, fill_value=0) gives jam 1 and mug 2. If a result is unexpectedly full of NaN, compare the two indexes before anything else."
                    ),
                },
                {
                    "title": "Inspecting the structure",
                    "body": (
                        "Before analysing a table, spend a minute on its structure. Five checks catch most surprises:"
                        "\n\n"
                        "- df.shape: are these the numbers of rows and columns you expected?"
                        "\n"
                        "- df.dtypes: is each column the type you expected? An identifier stored as int64 or a price stored as text is a loading problem, not an analysis problem."
                        "\n"
                        "- df.info(): the non-null count per column shows the gaps at a glance."
                        "\n"
                        "- df.index.is_unique: duplicate labels make loc return several rows where you expected one."
                        "\n"
                        "- df.head() and df.sample(5, random_state=0): look at actual values, including some from the middle of the table."
                        "\n\n"
                        "Duplicate labels are legal in pandas, which is why the fourth check matters. Concatenate two monthly extracts with pd.concat and without ignore_index=True, and the labels 0, 1, 2 and onwards appear once for each extract: df.loc[0] then returns two rows instead of one, and code that expects a single row breaks."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: comparing two years by city",
                "body": (
                    "Sales by city for two years arrive as two Series with different cities in a different order. 2023 has Leeds 120, York 80 and Bath 45; 2024 has York 95, Leeds 130 and Hull 60. The change is s24 − s23."
                    "\n\n"
                    "Aligned by label, pandas matches the cities: Leeds 130 − 120 = 10 and York 95 − 80 = 15. Bath appears only in 2023 and Hull only in 2024, so both get NaN, and because the two indexes differ the result is sorted: Bath, Hull, Leeds, York."
                    "\n\n"
                    "Subtracting the underlying arrays by position would pair York 2024 with Leeds 2023 and report −25, then Leeds 2024 with York 2023 for 50, then Hull with Bath for 15: three plausible numbers, all wrong, and no error."
                    "\n\n"
                    "If a city missing in one year should count as 0, s24.sub(s23, fill_value=0) gives Bath −45 and Hull 60. Whether that is right is a question about the data, not about pandas: did Bath sell nothing in 2024, or did it simply not report? NaN keeps that question open; a 0 answers it, perhaps wrongly."
                ),
            },
            "code": {
                "title": "Column types, labels after a filter, and alignment",
                "source": _CODE_SERIES,
                "explanation": (
                    "The dtypes show quantity as float64 although it holds whole numbers: one None was enough. After removing the coffee row the labels are [0, 2, 3]; iloc[1] and loc[2] both return mug, and label 1 is gone. Adding the two Series by label gives coffee 17.0, tea 9.0 and nan for jam and mug, with the labels sorted. fill_value=0 turns those gaps into 1.0 and 2.0, while adding the raw arrays gives [15, 6, 8], which pairs the wrong products."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, run TinyFrame({\"a\": [1, 2, None]}) and explain why its column is float64; then build the same table with pandas and compare the dtypes.",
                "Filter any table so that its first row is removed, then print df.iloc[0] and df.loc[0]. Explain each result, and make the second work with reset_index(drop=True).",
                "Write two Series of monthly revenue whose indexes overlap in only two months, add them with + and with .add(fill_value=0), and explain every NaN and every zero in the results.",
                "Concatenate a table with itself using pd.concat and check df.index.is_unique and len(df.loc[0]); repeat with ignore_index=True.",
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Loading data",
            "definition": "pandas reads delimited text, spreadsheets, JSON and database results into a DataFrame, inferring each column's type from the values it contains.",
            "application": "Passing dtype, na_values and parse_dates explicitly at load time prevents costly repairs and ambiguous blanks later in the pipeline.",
            "pitfall": "Letting type inference run unchecked can turn an identifier column of digits into integers and strip its leading zeros.",
            "objectives": [
                "Predict the dtype read_csv infers for a column from its values, including the effect of a gap and of a single non-numeric entry.",
                "Load a file with explicit dtype, na_values and date parsing so that identifiers keep their leading zeros and missing markers are recognised.",
                "Check a freshly loaded table with shape, dtypes and isna().sum() before using it.",
            ],
            "sections": [
                {
                    "title": "What read_csv decides for you",
                    "body": (
                        "A single call such as pd.read_csv(\"orders.csv\") makes many decisions through its defaults: the delimiter is a comma, the first line is the header, every column gets a type, a list of markers counts as missing, and dates stay as text."
                        "\n\n"
                        "- Missing markers: by default the empty field and strings such as NA, N/A, NULL, NaN, nan and None become missing values. A file that writes missing as -, unknown or 999 needs na_values."
                        "\n"
                        "- Types: columns of numbers become int64 or float64, columns of True and False become bool, and everything else becomes text, the str type in pandas 3."
                        "\n"
                        "- Dates: nothing is parsed unless you ask with parse_dates or convert afterwards with pd.to_datetime."
                        "\n"
                        "- Whitespace: spaces inside a field are kept, so \" North\" and \"North\" stay different values."
                        "\n\n"
                        "Each default is reasonable on its own. Together they mean that the table you get depends on details of the file you may never have looked at, which is why a good load states its assumptions in code rather than trusting the defaults."
                    ),
                },
                {
                    "title": "Type inference, column by column",
                    "body": (
                        "To choose a column's type, the parser tries the strictest reading that fits every non-missing value: whole numbers, then decimal numbers, then text, with True and False recognised as bool along the way. The algorithm you write in Step 1 of the build follows the same order for numbers and text:"
                        "\n\n"
                        "1. Mark the missing markers as gaps."
                        "\n"
                        "2. If every other value is a whole number and there is no gap, use int64."
                        "\n"
                        "3. If every other value is a number, use float64, with NaN for the gaps."
                        "\n"
                        "4. Otherwise keep the column as text."
                        "\n\n"
                        "Two consequences follow. A single gap turns a column of whole numbers into float64, so 2 becomes 2.0. And a single non-numeric value anywhere makes the whole column text, even the numbers in it: in the code below, 50,000 numbers followed by one X12 produce a str column whose first value is the string '1'. Neither case raises an error, and the code below prints no warning either, so the only way to notice is to look at df.dtypes."
                        "\n\n"
                        "Identifiers made of digits are the classic victims. 00042 fits the whole-number rule, becomes 42, and the zeros cannot be recovered from the number unless you know the intended width."
                    ),
                },
                {
                    "title": "Making the load explicit",
                    "body": (
                        "The cure is to state what you know about the file in the call itself:"
                        "\n\n"
                        "- dtype={\"customer_id\": str, \"postcode\": str} keeps identifiers as text. Use it for anything that is a label rather than a quantity: IDs, postcodes, phone numbers, product codes."
                        "\n"
                        "- na_values=[\"unknown\", \"-\"] adds the file's own missing markers to the default list; keep_default_na=False removes the defaults, for the rare file in which NA is a real value, such as Namibia's two-letter country code."
                        "\n"
                        "- parse_dates=[\"order_date\"], or more strictly pd.to_datetime with an explicit format after loading, turns date text into real dates."
                        "\n"
                        "- usecols=[...] reads only the columns you need, which saves memory on wide files."
                        "\n\n"
                        "Written this way, the call documents the file's format, and next month's extract is read with exactly the same rules. Typing every column is rarely necessary; typing the identifiers and declaring the missing markers almost always is."
                    ),
                },
                {
                    "title": "Checking what you loaded",
                    "body": (
                        "Loading is finished only when you have checked the result. Three lines catch most problems:"
                        "\n\n"
                        "- df.shape: compare the row count with the source; for a CSV file, the number of lines minus the header."
                        "\n"
                        "- df.dtypes: every identifier should be text, every measure numeric and every date datetime64. A measure stored as text usually means a stray non-numeric value, such as a thousands separator or a note typed into a number column."
                        "\n"
                        "- df.isna().sum(): the gaps per column, to compare with what the data's owner expects."
                        "\n\n"
                        "Other readers follow the same pattern: pd.read_excel for spreadsheets (it needs an engine such as openpyxl for .xlsx files), pd.read_json for JSON and pd.read_sql for database queries. Spreadsheets add traps of their own, such as several header rows or notes typed below the data, so the same three checks apply to every source."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: postcodes that lose their zeros",
                "body": (
                    "A file of five US ZIP codes, 02134, 10001, 07302, 94105 and 00501, is read with pd.read_csv and no other arguments. Every value consists of digits, so the column becomes int64 and holds 2134, 10001, 7302, 94105 and 501. Three of the five codes, the ones that started with 0, now have fewer than five digits."
                    "\n\n"
                    "Nothing warns you. The damage appears later: a join with a lookup table whose ZIP codes are text fails, because pandas refuses to merge an int64 key with a str key, and a report prints 501 where the reader expects 00501."
                    "\n\n"
                    "Two repairs are possible. If every code has exactly five digits, s.astype(str).str.zfill(5) pads the zeros back and returns 02134, 10001, 07302, 94105 and 00501. The better fix happens at load time: pd.read_csv(path, dtype={\"zip\": str}) never removes them in the first place, and it also works for codes of different lengths, where zero-padding cannot know the right width."
                ),
            },
            "code": {
                "title": "What inference does, and an explicit load",
                "source": _CODE_LOADING,
                "explanation": (
                    "Read with defaults, customer_id becomes int64, [42, 17, 108], and postcode float64, [2134.0, 10001.0, nan]: the gap made it float and the zeros are gone. With dtype=str for both and na_values=[\"unknown\"], the identifiers stay '00042', '00017', '00108' and '02134', '10001', and the note \"unknown\" becomes a gap, so isna().sum() reports one gap each in postcode, amount and note. The last line shows one value, X12, after 50,000 numbers turning the whole column into str."
                ),
            },
            "practice": [
                "Run read_csv_text from Step 1 of the build notebook on ORDERS_CSV with and without text_columns=(\"customer_id\",), and list every column whose dtype kind is not what you expected.",
                "Write a three-line CSV in which missing values are written as -, load it with and without na_values=[\"-\"], and compare df.dtypes and df.isna().sum().",
                "Load a CSV file with a date column once with parse_dates and once without, and show one operation that works only on the parsed version.",
                "Find a column in a dataset you use whose values are digits but which is an identifier, and rewrite its load with dtype so that no leading zeros can be lost.",
            ],
            "build_step": 1,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Selecting rows and columns",
            "definition": "Square brackets, .loc and .iloc select data by label, position or boolean condition, and each follows different rules.",
            "application": "Using .loc for label-based selections keeps code correct when a filter changes row order.",
            "pitfall": "Chained assignment such as df[df.a > 0]['b'] = 0 targets a temporary object, so it warns or does nothing depending on pandas' copy mode.",
            "objectives": [
                "Select columns, rows and single cells with [], .loc and .iloc, and state what type each selection returns.",
                "Predict the rows returned by a label slice, which includes both ends, and by a position slice, which excludes its end.",
                "Change values safely with a single df.loc[rows, column] = value statement instead of chained assignment.",
            ],
            "sections": [
                {
                    "title": "Three selectors and what they return",
                    "body": (
                        "Square brackets do different things depending on what you put inside them:"
                        "\n\n"
                        "- df[\"price\"], one column name: a Series."
                        "\n"
                        "- df[[\"product\", \"price\"]], a list of names: a DataFrame with those columns, in that order."
                        "\n"
                        "- df[mask], a boolean Series: the rows where it is true."
                        "\n"
                        "- df[0:3], a slice: rows by position. This shortcut is easy to misread, so prefer iloc for it."
                        "\n\n"
                        "loc and iloc take a row part and an optional column part separated by a comma: df.loc[rows, columns] with labels and df.iloc[rows, columns] with positions. Each part can be one value, a list, a slice or, for loc, a boolean mask. One value in both parts returns a single cell; one value in one part returns a Series; lists and slices return a DataFrame."
                        "\n\n"
                        "For a single cell, df.at[label, column] and df.iat[row_position, column_position] are faster shortcuts with the same meaning as loc and iloc, useful inside the rare loop that cannot be avoided."
                    ),
                },
                {
                    "title": "loc: by label",
                    "body": (
                        "loc looks rows and columns up by their labels. A list returns the rows in the order you listed them, an unknown label raises KeyError, and a boolean mask selects rows as square brackets do: df.loc[df[\"price\"] > 7, \"product\"] gives the products of the expensive rows in one step."
                        "\n\n"
                        "Label slices include both ends. On a table labelled 30, 10, 20 and 40, df.loc[10:40] returns the rows labelled 10, 20 and 40. The slice follows the order of the index, not the numeric order of the labels, so label 30, which sits before 10, is not included even though 10 ≤ 30 ≤ 40. Including the end makes sense for labels such as dates: a slice from the first to the thirty-first of January should contain the thirty-first."
                        "\n\n"
                        "Behind the scenes, pandas' index keeps a lookup structure so that finding a label does not mean scanning every row. Step 2 of the build implements the same idea with a Python dict from each label to its positions, which also handles a label that occurs more than once."
                    ),
                },
                {
                    "title": "iloc: by position",
                    "body": (
                        "iloc ignores the labels and counts rows and columns from 0, exactly like a Python list. Slices exclude their end, so df.iloc[1:3] returns the second and third rows, and negative positions count from the end, so df.iloc[-1] is the last row."
                        "\n\n"
                        "Positions describe the table as it stands at this moment. They are right for questions about order: the first five rows after sorting, the last row of each sorted group, a sample of positions. They are wrong for identifying a particular record, because the same record moves to a different position after every filter or sort, while its label stays the same."
                        "\n\n"
                        "Asking for a position that does not exist raises IndexError, both for a single position and for a list of positions. A slice that runs past the end is silently cut short instead, as with Python lists: on a table of three rows, df.iloc[2:100] returns one row. That leniency is convenient for \"the first ten rows\" and dangerous when you expected the slice to be complete."
                    ),
                },
                {
                    "title": "Changing values without chained assignment",
                    "body": (
                        "To change values, select and assign in one loc call:"
                        "\n\n"
                        "    df.loc[df[\"product\"] == \"coffee\", \"price\"] = 8.0"
                        "\n\n"
                        "The tempting alternative, df[df[\"product\"] == \"coffee\"][\"price\"] = 8.0, is two operations. The first square brackets build a new, filtered DataFrame; the second assignment changes that temporary object, which is then thrown away. The original table never changes."
                        "\n\n"
                        "Older versions of pandas sometimes changed the original and sometimes did not, depending on whether the intermediate object happened to share memory with it, and warned with SettingWithCopyWarning. pandas 3 removes the ambiguity with Copy-on-Write: every object derived from another behaves as an independent copy, so chained assignment never changes the original, and pandas emits a ChainedAssignmentError warning, as the code below shows."
                        "\n\n"
                        "The same rule protects you elsewhere: a subset you take, filter or modify never changes the table it came from. If you want a change in the original, make it on the original, with loc."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: two slices of the same table",
                "body": (
                    "A small price list has four rows labelled 30, 10, 20 and 40: tea 4.50, coffee 7.25, mug 12.00 and tea 4.50."
                    "\n\n"
                    "df.loc[10:40, \"price\"] selects by label from 10 to 40 inclusive: coffee, mug and the second tea, a total of 7.25 + 12.00 + 4.50 = 23.75. df.iloc[1:3][\"price\"] selects positions 1 and 2 with the end excluded: coffee and mug, a total of 19.25. The two slices look alike and differ by one row, which is easy to miss inside a sum."
                    "\n\n"
                    "df.loc[0] raises KeyError, because no row is labelled 0, while df.iloc[0] is the first tea."
                    "\n\n"
                    "Now raise the coffee price by 10%. df.loc[df[\"product\"] == \"coffee\", \"price\"] *= 1.10 changes the original table, and the price becomes 7.975, printed by Python as 7.9750000000000005 because 1.10 has no exact binary representation; round(price, 2) gives 7.98 for display. Written as a chained assignment instead, the statement would change a temporary copy and leave 7.25 in place, as the code below shows for an assignment of 8.0."
                ),
            },
            "code": {
                "title": "Label slices, position slices and a safe assignment",
                "source": _CODE_SELECTING,
                "explanation": (
                    "The label slice loc[10:40] returns the labels [10, 20, 40] and the position slice iloc[1:3] returns [10, 20]. loc[[20, 30], 'price'] gives [12.0, 4.5] in the order asked for. df.loc[0] raises KeyError 0, although df.iloc[0] is tea. The chained assignment leaves the prices at [4.5, 7.25, 12.0, 4.5] and triggers a ChainedAssignmentError warning; the single loc assignment changes coffee to 8.0."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, call take_rows(small, [k]) and loc_rows(small, [k]) for k = 0 and for k = 10, and explain each row returned and each error raised.",
                "Write the selection \"product and price of the rows labelled 20 and 40\" with loc, write the same selection with iloc, and check that both give the same DataFrame.",
                "Rewrite df[df[\"qty\"] > 3][\"discount\"] = 0.1 as a single loc assignment, and show with a before-and-after print that the original table changed.",
                "Complete Exercise 1 of the build notebook, loc_slice, and use it to show that a label slice includes its end while iloc[1:3] does not.",
            ],
            "build_step": 2,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Filtering",
            "definition": "A filter builds a boolean Series and returns the rows where it is true, combining conditions with &, | and ~ rather than Python's and/or.",
            "application": "Filtering before aggregation restricts a summary to the population the question names rather than the whole table.",
            "pitfall": "Writing df[df.a > 1 & df.b < 2] lets & bind before the comparisons and returns the wrong rows or an error.",
            "objectives": [
                "Build boolean masks from comparisons, isin and between, and combine them with &, | and ~ using parentheses.",
                "Predict how missing values behave in a comparison and in its negation.",
                "Report how many rows a filter keeps and what share of the table that is, before summarising the filtered rows.",
            ],
            "sections": [
                {
                    "title": "A mask is a column of True and False",
                    "body": (
                        "A comparison between a column and a value, such as df[\"price\"] > 7, is evaluated for every row at once and returns a boolean Series with the same index as the table. Indexing the table with it, df[mask], keeps the rows where the mask is True, in their original order and with their original labels."
                        "\n\n"
                        "Because True counts as 1 and False as 0, a mask is also a quick summary: mask.sum() is the number of rows that pass and mask.mean() is their share. Printing both before you use a filter is the cheapest check there is. If a filter that should keep a few percent of the rows keeps 90%, the condition is wrong."
                        "\n\n"
                        "Masks come from many places: comparisons (==, !=, <, <=, >, >=), df[\"product\"].isin([\"tea\", \"mug\"]) for membership, df[\"price\"].between(4, 8) for a range that includes both ends, df[\"region\"].str.contains(\"orth\", na=False) for text, and df[\"price\"].isna() or notna() for gaps. Each returns one True or False per row, so they all combine in the same way."
                    ),
                },
                {
                    "title": "Combining conditions",
                    "body": (
                        "Conditions combine element by element with three operators: & for and, | for or and ~ for not. Python's own and, or and not cannot be used, because they ask a whole Series for a single True or False, and pandas refuses with \"The truth value of a Series is ambiguous\"."
                        "\n\n"
                        "The operators & and | come from bitwise arithmetic and bind more tightly than comparisons. Without parentheses,"
                        "\n\n"
                        "    df[df.a > 1 & df.b < 2]"
                        "\n\n"
                        "is read as the chained comparison df.a > (1 & df.b) < 2, which Python expands into two comparisons joined by and, so pandas raises the ValueError above. In other expressions the same precedence fails silently: df.a == 1 | df.b means df.a == (1 | df.b), a valid mask that tests something else. Put every comparison in its own parentheses:"
                        "\n\n"
                        "    df[(df.a > 1) & (df.b < 2)]"
                        "\n\n"
                        "For long conditions, give each part a name, expensive = df[\"price\"] > 7, and combine the names, df[expensive & bulk]. Named masks are easier to read, to count and to test."
                    ),
                },
                {
                    "title": "Missing values in conditions",
                    "body": (
                        "Every comparison with a missing value is False except one: NaN > 7, NaN <= 7 and even NaN == NaN are False, while NaN != 7 is True. A row with a missing price therefore fails both price > 7 and price <= 7, so the two filters together do not cover the table, and df[df[\"region\"] != \"North\"] keeps the rows whose region is missing."
                        "\n\n"
                        "Negation does not bring it back. ~(price > 7) is True for every row where price > 7 is False, the missing ones included, so ~(price > 7) and price <= 7 are different filters. In the build's order table, 6 of the 12 rows have price > 7 and 6 have ~(price > 7), but only 5 have price <= 7: order 1011, whose price is missing, belongs to the second group only."
                        "\n\n"
                        "Decide explicitly what a gap should do. If missing prices must be excluded from both sides, filter with df[\"price\"].notna() first; if they form a category of their own, count them separately with df[\"price\"].isna().sum(). Text methods have their own switch: str.contains(..., na=False) treats a missing value as not matching."
                    ),
                },
                {
                    "title": "Filter first, then summarise",
                    "body": (
                        "A summary answers a question about a population, and the filter defines that population. \"The average order value of returning customers in March\" needs three conditions before the mean is taken; computing the mean of the whole table and filtering afterwards answers a different question."
                        "\n\n"
                        "Three habits keep filters honest:"
                        "\n\n"
                        "- Write the population in words first, then translate each clause into one named mask."
                        "\n"
                        "- Print the count and the share of rows kept, and compare them with what you expect."
                        "\n"
                        "- Keep the filtered table's labels: they point back to the original rows, which makes it easy to inspect the rows you left out with df[~mask]."
                        "\n\n"
                        "Filtering is cheap, but it compounds: three filters that each keep half of the rows leave 12.5% of the table. When a final count looks small, check each mask on its own."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the expensive bulk orders",
                "body": (
                    "The build notebook's 12 orders have a unit price and a quantity; one price is missing (order 1011) and one quantity (order 1004). Which orders cost more than 7 per unit and have a quantity of at least 2, and what share of the known revenue do they bring in?"
                    "\n\n"
                    "The price mask is True for 6 orders and the quantity mask for 7. Combined with &, the mask (price > 7) & (quantity >= 2) is True for 4 orders: 1003, 1007, 1008 and 1010, whose labels are 2, 6, 7 and 9. Their revenue is 21.75 + 14.50 + 24.00 + 36.25 = 96.50, out of a known total of 160.75, so they bring in 60.0% of it."
                    "\n\n"
                    "The gaps matter in both directions. Order 1004 has no quantity, so quantity >= 2 is False for it; order 1011 has no price, so price > 7 is False for it. Neither can enter the filtered set, and neither contributes to the 160.75, which covers only the 10 orders whose revenue is known. A share is only meaningful with its denominator stated."
                ),
            },
            "code": {
                "title": "Precedence, parentheses and gaps in a filter",
                "source": _CODE_FILTERING,
                "explanation": (
                    "Without parentheses the filter raises ValueError, \"The truth value of a Series is ambiguous\". With parentheses it keeps the labels [2, 3]. The counts show the gap at work: 3 rows have price > 7 and 3 have ~(price > 7), but only 2 have price <= 7, because the mug with the missing price fails both comparisons; price != 7.25, on the other hand, keeps it, returning [0, 2, 4, 5]. isin keeps the tea and mug rows [0, 2, 4, 5], and the mean of the price mask gives the share 0.5."
                ),
            },
            "practice": [
                "In Step 3 of the build notebook, run filter_rows with ~(price > 7) and with price <= 7, and print the order_id values that are in one result but not in the other.",
                "Write a filter for \"tea or mug orders with a known quantity of at least 2\" using named masks, and print the count and the share of rows it keeps.",
                "Take a filter you have written with and or or, rewrite it with & and |, then remove the parentheses on purpose and record the error message.",
                "Compute the mean revenue of coffee orders by filtering first, then compute the mean revenue of all orders, and explain which of the two answers the question \"how much is a coffee order worth?\".",
            ],
            "build_step": 3,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Sorting",
            "definition": "Sorting reorders rows by one or more keys, with kind='stable' keeping tied rows in their original order and na_position controlling where missing keys land.",
            "application": "Sorting by time before a forward fill or a latest-record selection determines which observation counts as previous.",
            "pitfall": "Sorting a string date column orders dates lexicographically and misplaces differently formatted values.",
            "objectives": [
                "Sort a DataFrame by several keys with different directions, and explain how a stable sort orders ties.",
                "Control where missing keys go with na_position, and pass kind=\"stable\" when the order of ties matters in a single-column sort.",
                "Recognise text that sorts lexicographically, such as dates and numbers stored as strings, and convert it before sorting.",
            ],
            "sections": [
                {
                    "title": "Keys, directions and stability",
                    "body": (
                        "df.sort_values(\"price\") orders the rows by one key; df.sort_values([\"product\", \"price\"], ascending=[True, False]) by two, the first deciding and the second breaking its ties, each with its own direction. Labels travel with their rows, so after sorting the index is out of order; sort_index() restores label order."
                        "\n\n"
                        "Rows with equal keys are ties, and the algorithm decides their order. A stable sort keeps ties in the order they had before. pandas' sort_values on a single column uses quicksort by default, which is not stable: in the code below, 40 rows sorted by a store number lose their arrival order within the stores. Passing kind=\"stable\" keeps it. The kind argument applies only to single-column sorts; sorts on several columns kept their ties in order in the build's tests on 400-row random tables, without it."
                        "\n\n"
                        "Stability matters whenever the original order carries meaning, such as the order in which events were recorded. If two events share a timestamp, a stable sort by timestamp keeps the one recorded first before the one recorded later, so \"the latest event\" stays well defined."
                    ),
                },
                {
                    "title": "How a multi-key sort works",
                    "body": (
                        "A sort by several keys can be built from a stable single-key sort, applied once per key, from the last key to the first:"
                        "\n\n"
                        "    order = all row positions"
                        "\n"
                        "    for key in reversed(keys):"
                        "\n"
                        "        order = stable_sort(order, by=key)"
                        "\n\n"
                        "Each pass reorders the rows by its key and, because it is stable, keeps the order left by the earlier passes among its ties. After the final pass the first key decides, the second breaks its ties, and so on. The build's sort_rows does exactly this with Python's sorted, which stays stable with reverse=True, so descending keys keep their ties in order too."
                        "\n\n"
                        "An equivalent approach compares whole rows by a tuple of keys, (product, price), which Python orders element by element. Either way, sorting n rows takes on the order of n·log n comparisons: about 10 comparisons per row for a thousand rows and about 20 per row for a million, since log₂ 1,000 ≈ 10 and log₂ 1,000,000 ≈ 20. Sorting is rarely the bottleneck, but it is not free on large tables."
                    ),
                },
                {
                    "title": "Missing keys and text keys",
                    "body": (
                        "Missing keys cannot be compared with anything, so pandas places them as a block: last by default, first with na_position=\"first\", in ascending and descending sorts alike."
                        "\n\n"
                        "Text sorts lexicographically, character by character, using each character's code. That produces three classic surprises:"
                        "\n\n"
                        "- Numbers stored as text: \"10\" sorts before \"9\", because the character 1 comes before 9."
                        "\n"
                        "- Case: every uppercase letter comes before every lowercase one, so \"Zebra\" sorts before \"apple\"."
                        "\n"
                        "- Dates stored as text: ISO dates written YYYY-MM-DD with zero padding sort correctly, but nothing else does. \"2024-1-15\" sorts after \"2024-03-09\", because the character 1 comes after 0, and \"05/02/2024\" sorts before every date written in ISO form."
                        "\n\n"
                        "The fix is to convert first: pd.to_numeric for numbers and pd.to_datetime with an explicit format for dates. For case, sort_values accepts a key function that is applied to the column before comparing, such as key=lambda s: s.str.lower()."
                    ),
                },
                {
                    "title": "Sorting before previous and latest",
                    "body": (
                        "Many operations depend on the current row order. ffill() copies the previous non-missing value down; diff() and shift() compare a row with the one above it; drop_duplicates(keep=\"last\") keeps the last row per key; groupby(...).tail(1) takes each group's last row. None of them sorts first: each trusts the order it is given."
                        "\n\n"
                        "So sort by time immediately before using any of them, with the entity first and time second. df.sort_values([\"customer\", \"timestamp\"]) followed by groupby(\"customer\").tail(1) gives each customer's latest record. If the time column is text, convert it first, or \"latest\" will mean \"alphabetically last\"."
                        "\n\n"
                        "For the k largest or smallest rows you do not need a full sort: nlargest and nsmallest return them directly and are documented as faster than sorting and taking the head, and idxmax gives the label of the largest value of a column."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: month-on-month change on text months",
                "body": (
                    "Monthly revenue for 2024 is stored with the month as text, \"2024-1\" to \"2024-12\", and revenues of 10, 12, 15, 11, 14, 16, 18, 17, 20, 22, 21 and 25. The analyst sorts by month and computes the change from the previous month with diff()."
                    "\n\n"
                    "As text, the months sort as 2024-1, 2024-10, 2024-11, 2024-12, 2024-2, 2024-3 and on to 2024-9: October comes second and February fifth. diff() compares each row with the row above it, whatever month that is. The change reported for October is 22 − 10 = 12, measured against January, and the change reported for February is 12 − 25 = −13, measured against December. The true change from January to February is +2."
                    "\n\n"
                    "No error is raised, and every number is a real difference between two real months, which is what makes the mistake hard to see. Converting the month with pd.to_datetime(month, format=\"%Y-%m\") before sorting, or writing it zero-padded as 2024-01, restores calendar order, and diff() then reports +2 for February."
                ),
            },
            "code": {
                "title": "Stable ties, gaps and dates sorted as text",
                "source": _CODE_SORTING,
                "explanation": (
                    "With the default quicksort, the 40 rows lose their arrival order within the stores (False); kind=\"stable\" keeps it (True). Sorting the prices in descending order gives a, d, c, b: the two 7.25 rows in their original order, then 4.5, then the missing price last, while na_position=\"first\" moves b to the front. Sorted as text, 2024-1-15 comes last; parsed with an explicit format, the dates run from 2023-12-30 to 2024-03-09 in calendar order."
                ),
            },
            "practice": [
                "In Step 3 of the build notebook, sort the orders by quantity in descending order with sort_rows and check that order 1004, whose quantity is missing, comes last.",
                "Sort a table of at least 20 rows with many ties in one column, with and without kind=\"stable\", and count the ties whose order changed.",
                "Store five dates in three different formats as text, sort them, then parse them with pd.to_datetime and an explicit format, and record which values fail to parse.",
                "For an event table, find each customer's latest event with sort_values followed by groupby(...).tail(1), and check the result against groupby(...)[\"timestamp\"].idxmax().",
            ],
            "build_step": 3,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Missing data",
            "definition": "pandas represents missing numeric values as NaN and missing nullable types as NA, and it treats None as missing in object columns.",
            "application": "Counting missingness per column before deciding to drop or impute distinguishes a harmless gap from a systematically absent field.",
            "pitfall": "Calling dropna() with default arguments removes every row with any missing field and can discard most of a sparse table.",
            "objectives": [
                "Recognise the missing markers pandas uses, NaN, None, NaT and NA, and the column types each appears in.",
                "Count gaps per column and choose between dropping, filling and keeping them, using subset and how in dropna.",
                "Predict how gaps affect sum, mean, count, size and comparisons, including the sum of a group with no known values.",
            ],
            "sections": [
                {
                    "title": "Four ways to say missing",
                    "body": (
                        "pandas marks a gap differently depending on the column's type:"
                        "\n\n"
                        "- NaN, \"not a number\", a special floating-point value, in float64 columns. A column of whole numbers with a gap becomes float64 so that it can hold NaN."
                        "\n"
                        "- NaT, \"not a time\", in datetime columns."
                        "\n"
                        "- NA, written pd.NA, in the nullable types Int64, Float64, boolean and string, which keep their type when a value is missing: an Int64 column with a gap is still a column of integers."
                        "\n"
                        "- None or NaN in object columns. In pandas 3 the default text type, str, marks its gaps as NaN."
                        "\n\n"
                        "All of them are recognised by isna() and notna(), which is why you should test for gaps with those and never with == np.nan. NaN is not equal to anything, not even itself, so df[\"x\"] == np.nan is False on every row, gaps included."
                        "\n\n"
                        "Gaps also arrive in disguise: empty strings, \"N/A\", \"unknown\", or 0 and 999 in a column where 0 or 999 is impossible. read_csv recognises some text markers by default; numeric codes need na_values at load time or replace(999, np.nan) afterwards."
                    ),
                },
                {
                    "title": "Count before you decide",
                    "body": (
                        "The first step is always a count: df.isna().sum() gives the number of gaps per column and df.isna().mean() their share. Read the counts with the data's meaning in mind. A column that is 2% empty because of occasional entry errors is a different problem from a column that is empty for every order placed before a system change, or for every customer who declined to answer."
                        "\n\n"
                        "Two further views help:"
                        "\n\n"
                        "- Gaps per row, df.isna().sum(axis=1), show whether a few records are almost empty."
                        "\n"
                        "- Gaps per group, such as df[\"price\"].isna().groupby(df[\"source\"]).mean(), show whether one source, period or region is responsible."
                        "\n\n"
                        "A gap concentrated in one group is systematic, and dropping those rows removes much of that group from the analysis. Statisticians distinguish values missing completely at random, where the gap is unrelated to anything, from gaps that depend on other variables or on the missing value itself. Only in the first case does dropping incomplete rows leave a sample that still represents the population."
                    ),
                },
                {
                    "title": "Drop, fill or keep",
                    "body": (
                        "dropna removes rows, or columns with axis=1. Its defaults are as aggressive as possible: a row goes if any value in any column is missing. Narrow it down:"
                        "\n\n"
                        "- subset=[\"price\", \"quantity\"]: only gaps in the columns your question uses count."
                        "\n"
                        "- how=\"all\": drop a row only if every column in the subset is missing."
                        "\n"
                        "- thresh=k: keep the rows with at least k present values."
                        "\n\n"
                        "fillna replaces gaps. A dictionary fills each column with its own value, df.fillna({\"region\": \"Unknown\", \"discount\": 0}), which is right when a gap has a known meaning: no discount recorded means no discount. ffill() carries the previous value forward, which suits slowly changing states such as a price list, provided the rows are sorted by time first."
                        "\n\n"
                        "Filling a measurement with its mean is tempting and has costs. It keeps the mean but shrinks the spread, because every filled value sits exactly at the centre, and it hides how many values were invented. Whenever you fill, keep a flag column such as df[\"price_was_missing\"] = df[\"price\"].isna(). And remember the third option: most aggregations skip gaps, so leaving them in place is often the honest choice."
                    ),
                },
                {
                    "title": "How gaps flow through calculations",
                    "body": (
                        "Aggregations skip gaps by default (skipna=True): sum and mean use only the present values and count counts them, while len and size count rows. For the Series 2, NaN, 4 the sum is 6.0, the mean 3.0, the count 2 and the length 3."
                        "\n\n"
                        "Two results deserve care. The sum of no present values is 0, not NaN, so a group whose values are all missing reports a total of 0, which reads as \"nothing\" when it means \"unknown\"; sum(min_count=1) returns NaN instead. And the mean of the present values quietly changes the population: an average over 2 of 3 rows is not an average over 3."
                        "\n\n"
                        "Element-wise arithmetic propagates gaps, so revenue = quantity × price is NaN wherever either input is missing, and every comparison with a gap is False except !=, which is True, as the Filtering lesson showed. In the build notebook's pivot of revenue by region and month, two cells show 0 for exactly this reason: each holds a single order whose revenue is unknown. Step 4 of the build implements the counting, filling and dropping functions behind all of this."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what dropna and fillna do to twelve orders",
                "body": (
                    "The build's order table has 12 rows, 7 columns and three gaps, each in a different column: one region, one quantity and one unit price. df.isna().sum() reports 1, 1 and 1 for those columns."
                    "\n\n"
                    "df.dropna() with its defaults keeps 9 rows: a quarter of the orders vanish, although only 3 of the table's 84 cells are empty. For a revenue question only quantity and unit_price matter, and df.dropna(subset=[\"quantity\", \"unit_price\"]) keeps 10 rows; the missing region does not affect revenue."
                    "\n\n"
                    "Now fill the missing quantity with the mean of the other 11 quantities, 25 / 11 ≈ 2.273. The mean stays at 2.273, but the sample standard deviation falls from 1.348 to 1.286, because the invented value adds a row without adding any spread. With one gap in twelve the effect is small; the more values are filled, the more the spread shrinks."
                    "\n\n"
                    "In a wider table the default dropna is worse still. With ten columns, each missing 10% of its values independently, a row is complete with probability 0.9¹⁰ ≈ 0.349, so dropna() keeps only about a third of the rows."
                ),
            },
            "code": {
                "title": "How much dropna discards, and how gaps aggregate",
                "source": _CODE_MISSING,
                "explanation": (
                    "Each column of the simulated 1,000 × 10 table misses between 89 and 115 values, about 10%. The default dropna keeps 358 rows, close to the share 0.349 predicted by 0.9 ** 10, while dropna(subset=['x0']) keeps 911. For the Series 2, NaN, 4 the sum is 6.0, the mean 3.0, the count 2 and the length 3. An all-missing Series sums to 0.0, or nan with min_count=1, and whole numbers with a gap become float64 unless stored as Int64."
                ),
            },
            "practice": [
                "In Step 4 of the build notebook, compare drop_missing(orders) with drop_missing(orders, [\"quantity\", \"unit_price\"]) and list the order_id values that only the default drops.",
                "Fill a numeric column of a real dataset with its mean, and report the standard deviation before and after together with the number of filled values.",
                "Group a table by a category and compute the share of gaps in one column per group with df[\"col\"].isna().groupby(df[\"group\"]).mean(); decide whether the gaps look systematic.",
                "Find a grouped sum in your own work that could include an all-missing group, and rerun it with sum(min_count=1) to see whether any 0 turns into NaN.",
            ],
            "build_step": 4,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Groupby",
            "definition": "GroupBy splits rows by key, applies an aggregation or transformation within each group, and combines the results.",
            "application": "Grouping by customer before computing totals turns transaction rows into one row per customer for a cohort analysis.",
            "pitfall": "Forgetting that groupby drops NaN keys by default hides the group whose key failed to parse.",
            "objectives": [
                "Compute several named aggregations per group with groupby(...).agg(name=(column, function)) and explain the difference between size and count.",
                "Choose between an aggregation, which returns one row per group, and a transform, which returns one value per original row.",
                "Check a grouped result against the ungrouped table, including the rows dropped because their key is missing.",
            ],
            "sections": [
                {
                    "title": "Split, apply, combine",
                    "body": (
                        "A group-by is three steps. Split: the rows are partitioned by the values of one or more key columns. Apply: a function runs on each group separately. Combine: the results are assembled into a new object indexed by the keys."
                        "\n\n"
                        "df.groupby(\"customer\") performs only the split; it returns a GroupBy object that remembers which rows belong to which key. The work happens when you ask for a result:"
                        "\n\n"
                        "    df.groupby(\"customer\").agg(orders=(\"amount\", \"size\"), total=(\"amount\", \"sum\"))"
                        "\n\n"
                        "This named-aggregation form takes output name = (input column, function) pairs, so the result's columns carry names you chose. Common functions are size, count, sum, mean, median, min, max, std and nunique."
                        "\n\n"
                        "The split itself can be done in one pass over the table with a hash table from key to row positions; Step 6 of the build writes it as group_positions. Its cost grows mainly with the number of rows rather than the number of groups, which is why grouping millions of rows into thousands of groups is quick."
                    ),
                },
                {
                    "title": "size, count and the other aggregations",
                    "body": (
                        "size counts the rows of each group; count counts the present values of one column. When they differ, the group has gaps in that column, so showing both is a quick data-quality check."
                        "\n\n"
                        "The other aggregations skip gaps as well. A group whose values are all missing has a mean of NaN but a sum of 0: put count next to sum, or use sum(min_count=1), wherever a 0 could be mistaken for a real total."
                        "\n\n"
                        "With several key columns, groupby([\"region\", \"product\"]), each key is a tuple and the result has a MultiIndex with one level per key. as_index=False, or reset_index() afterwards, turns the keys back into ordinary columns, which is usually what you want before a join or an export."
                        "\n\n"
                        "The keys come out sorted, pandas' default sort=True. With sort=False they appear in order of first appearance instead, which saves the sorting work when there are very many groups and keeps a meaningful original order."
                    ),
                },
                {
                    "title": "Aggregate, transform, filter",
                    "body": (
                        "An aggregation returns one row per group. Two relatives return something else:"
                        "\n\n"
                        "- transform returns one value per original row, computed from that row's group and carrying the original index. df[\"amount\"] / df.groupby(\"customer\")[\"amount\"].transform(\"sum\") gives each transaction's share of its customer's total, ready to store as a new column."
                        "\n"
                        "- filter keeps or drops whole groups: df.groupby(\"customer\").filter(lambda g: len(g) >= 3) keeps the rows of customers with at least three transactions."
                        "\n\n"
                        "apply runs any function on each group's sub-table. It is the most flexible and the slowest, because it calls Python once per group; reach for it only when agg, transform and filter cannot express the calculation."
                        "\n\n"
                        "Choosing between them is a question about the shape of the answer you need: one row per customer for a customer report (agg), one value per transaction for a per-row feature (transform), or a subset of the original rows (filter)."
                    ),
                },
                {
                    "title": "Missing keys and reconciliation",
                    "body": (
                        "By default, dropna=True, rows whose key is missing belong to no group. They vanish from every grouped result without a warning, so a customer identifier that failed to parse, a blank region or a date that became NaT can remove real transactions from a report that looks complete."
                        "\n\n"
                        "Pass dropna=False to keep them as a group of their own, labelled NaN, or fill the key first with fillna(\"Unknown\") so that the group has a readable name."
                        "\n\n"
                        "Then reconcile. The group totals should add up to the table's total:"
                        "\n\n"
                        "    df.groupby(key)[\"amount\"].sum().sum() == df[\"amount\"].sum()"
                        "\n\n"
                        "In the code below they do not: the groups add up to 80.0 while the table holds 120.0, and the missing 40.0 belongs to the row whose customer is None. The same check on row counts, the sum of the size column against len(df), finds the problem in one line."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one row per product",
                "body": (
                    "The build's 12 orders become one row per product with df.groupby(\"product\").agg(orders=(\"order_id\", \"size\"), with_quantity=(\"quantity\", \"count\"), revenue=(\"revenue\", \"sum\"))."
                    "\n\n"
                    "Coffee has 4 orders, all with a quantity, and revenue 79.75. Mug has 3 orders and revenue 36.00; one mug order has no price, so its revenue is unknown and the sum skips it. Tea has 5 orders but only 4 with a quantity, and revenue 45.00. The three revenues add up to 79.75 + 36.00 + 45.00 = 160.75, the table's total, as they must when no key is missing."
                    "\n\n"
                    "Grouping the same table by the raw region column instead gives seven groups for three regions, because \" North\", \"North\" and \"north\" are different strings, and the seven groups hold only 11 of the 12 orders: order 1008 has no region and is silently dropped. Cleaning the text first (Step 8 of the build) gives East 2, North 5 and South 4, and dropna=False or fillna(\"Unknown\") accounts for the twelfth order."
                ),
            },
            "code": {
                "title": "Named aggregations, a missing key and a transform",
                "source": _CODE_GROUPBY,
                "explanation": (
                    "Ana has 3 rows but only 2 paid amounts (size 3, count 2), a total of 40.0 and a mean of 20.0; Ben has 2 rows and a total of 40.0. The group totals add up to 80.0 while the table holds 120.0, because the 40.0 of the row without a customer is dropped; with dropna=False it reappears as a nan group. transform(\"sum\") gives each row its share of its customer's total: Ana's 10 and 30 become 0.25 and 0.75, Ben's 25 and 15 become 0.625 and 0.375."
                ),
            },
            "practice": [
                "In Step 6 of the build notebook, run group_aggregate on orders by \"region\" with the size of order_id, and explain why the result has seven rows that add up to 11 orders.",
                "Rewrite a groupby you use with named aggregation so that every output column has a name you chose, and add a size column next to every count.",
                "Compute each order's share of its product's revenue with transform, as in Exercise 3 of the build notebook, and check that the shares of the orders with a known revenue add up to 1 within each product.",
                "Write the reconciliation check for one of your grouped reports: compare the sum of the group totals and the number of grouped rows with the ungrouped table.",
            ],
            "build_step": 6,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Merge and join",
            "definition": "merge combines two DataFrames on shared keys using inner, left, right or outer joins, while join uses the index by default.",
            "application": "A left join from the fact table preserves every transaction while attaching customer attributes where they exist.",
            "pitfall": "Joining on non-unique keys multiplies rows and inflates totals without raising an error.",
            "objectives": [
                "Choose between inner, left, right and outer joins and predict the number of rows each returns.",
                "Detect key problems before and after a join with validate=, indicator=True and row counts.",
                "Explain how a hash join matches rows and why key columns must have the same type.",
            ],
            "sections": [
                {
                    "title": "Four kinds of join",
                    "body": (
                        "df.merge(other, on=\"customer_id\", how=...) pairs every row of the left table with every row of the right table that has the same key. The how argument decides what happens to rows without a partner:"
                        "\n\n"
                        "- inner keeps only keys found in both tables;"
                        "\n"
                        "- left keeps every left row, with gaps in the right table's columns where there is no match;"
                        "\n"
                        "- right is the mirror image of left;"
                        "\n"
                        "- outer keeps every row of both tables."
                        "\n\n"
                        "For inner and left joins pandas keeps the order of the left table's rows and numbers the result 0, 1, 2 and so on afresh. When the key columns have different names, use left_on and right_on; when other columns share a name, pandas adds the suffixes _x and _y, which suffixes= can change."
                        "\n\n"
                        "join is the same operation keyed on the index: with customers_by_id = customers.set_index(\"customer_id\"), orders.join(customers_by_id, on=\"customer_id\") attaches each customer's columns to the orders. Use merge when both keys are columns, join when one side is already indexed by its key."
                    ),
                },
                {
                    "title": "How a hash join works",
                    "body": (
                        "Comparing every left row with every right row takes time proportional to the product of the table sizes: a million orders against ten thousand customers means ten billion comparisons. A hash join needs one pass over each table instead:"
                        "\n\n"
                        "    build:  for each right row j:  index[key_j].append(j)"
                        "\n"
                        "    probe:  for each left row i:   for each j in index.get(key_i, []):  emit (i, j)"
                        "\n\n"
                        "The build phase stores one table's keys, usually the smaller table's, in a hash table; the probe phase looks each key of the other table up in roughly constant time. The total cost is proportional to the rows of both tables plus the rows of the result. Step 7 of the build implements both phases, and the left-join rule that emits a \"no match\" pair when a lookup finds nothing."
                        "\n\n"
                        "A hash lookup finds a key only if it is exactly equal, which has two consequences. Keys must have the same type: the integer 42 and the text \"00042\" never match, and pandas refuses to merge an int64 key column with a str one. And text keys must be clean: \"C001\" and \"c001 \" are different keys."
                    ),
                },
                {
                    "title": "Cardinality: one, many and many again",
                    "body": (
                        "The number of rows a join returns depends on how often each key occurs on each side:"
                        "\n\n"
                        "- one-to-one: every key occurs at most once on each side, so an inner join returns at most as many rows as the smaller table and a left join exactly as many as the left table."
                        "\n"
                        "- many-to-one: the left (fact) table repeats keys, such as many orders per customer, and the right (dimension) table has each key once. A left join then returns exactly as many rows as the left table. This is the usual case."
                        "\n"
                        "- many-to-many: keys repeat on both sides, and each pair of matching rows produces a row, so a key that appears 3 times on the left and 2 times on the right produces 6."
                        "\n\n"
                        "The dangerous case is a dimension table that should be unique but is not, such as a customer listed twice after a system migration. Every order of that customer is duplicated, and every sum over orders is inflated. No error is raised."
                        "\n\n"
                        "validate=\"many_to_one\", \"one_to_one\" or \"one_to_many\" makes pandas check the uniqueness you expect and raise MergeError when it does not hold."
                    ),
                },
                {
                    "title": "Checking a join",
                    "body": (
                        "Three checks catch nearly every join problem:"
                        "\n\n"
                        "1. Before: check that the key which should be unique is unique, right[\"customer_id\"].is_unique, or pass validate=."
                        "\n"
                        "2. After: compare row counts. A left many-to-one join must return len(left) rows; more means duplicated keys on the right."
                        "\n"
                        "3. After: count the unmatched rows with indicator=True, which adds a _merge column saying both, left_only or right_only."
                        "\n\n"
                        "Look at unmatched keys before filling their gaps. A few orders from customers created after the customer extract was taken are expected; half the orders unmatched usually means a key format problem, such as stripped zeros or a difference in case."
                        "\n\n"
                        "One pandas rule differs from SQL: pandas matches missing keys with each other, so rows with a NaN key on both sides are joined together. Drop or fill missing keys before joining if that is not what you want."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a duplicated customer inflates revenue",
                "body": (
                    "The build's 12 orders are joined to 4 customers on customer_id. Customer 00399 placed order 1009 but has no record. An inner join returns 11 rows and drops order 1009; a left join returns all 12, with gaps in name and segment for that order."
                    "\n\n"
                    "Now suppose the customer extract lists customer 00042 twice, once as wholesale and once as retail. The left join returns 15 rows, because each of 00042's three orders, 1001, 1003 and 1008, appears twice. Total revenue over the joined table rises from 160.75 to 215.50, an inflation of exactly 00042's revenue, 9.00 + 21.75 + 24.00 = 54.75. Grouped by segment, retail jumps from 83.50 to 138.25 while wholesale stays at 72.75: the duplicate credits the same 54.75 to both segments."
                    "\n\n"
                    "validate=\"many_to_one\" turns this silent inflation into an immediate MergeError, and duplicate_keys from Exercise 2 of the build reports the offending key, 00042, before the join is attempted."
                ),
            },
            "code": {
                "title": "Join types, the indicator column and a duplicated key",
                "source": _CODE_MERGE,
                "explanation": (
                    "Of the 5 orders, the inner join keeps 4 and the left join all 5; indicator=True marks order 4, from customer c9, as left_only with a NaN segment. Listing c1 twice turns the left join into 7 rows and the total amount from 150.0 into 190.0, because c1's two orders, worth 10 and 30, are counted twice. validate=\"many_to_one\" stops the same merge with \"Merge keys are not unique in right dataset; not a many-to-one merge\"."
                ),
            },
            "practice": [
                "In Step 7 of the build notebook, join customers to orders with merge_frames (customers on the left) and explain why the inner join has 11 rows, one per order of a known customer, rather than 4.",
                "Add indicator=True to a left join you use and count the left_only rows; inspect five of them and name the reason they did not match.",
                "Run the doubled-customer join from Exercise 2 of the build notebook with pandas' validate=\"many_to_one\" and with duplicate_keys, and compare what each tells you.",
                "Join two tables whose key is an integer in one and zero-padded text in the other, read pandas' error, and fix the problem at load time.",
            ],
            "build_step": 7,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Datetime basics",
            "definition": "A datetime column holds timestamps with optional timezone awareness, and the .dt accessor exposes components such as year, month and weekday.",
            "application": "Converting strings with pd.to_datetime(..., errors='coerce') exposes unparseable dates as NaT so they can be investigated separately.",
            "pitfall": "Ordering timezone-aware against naive timestamps raises an error in pandas while == quietly returns False, and silently dropping the zone can shift events by hours.",
            "objectives": [
                "Parse date text with pd.to_datetime using an explicit format and errors=\"coerce\", and count the values that became NaT.",
                "Extract date parts with the .dt accessor and compute durations between timestamps.",
                "Convert between time zones with tz_localize and tz_convert, and explain why aware and naive timestamps cannot be ordered against each other.",
            ],
            "sections": [
                {
                    "title": "From text to timestamps",
                    "body": (
                        "Dates usually arrive as text. pd.to_datetime turns them into datetime64 values, which sort chronologically, subtract into durations and expose their parts. Two arguments make the conversion trustworthy:"
                        "\n\n"
                        "- format= states the layout, such as \"%Y-%m-%d\" for 2024-01-05 or \"%d/%m/%Y\" for 05/01/2024. Without it, pandas infers the format from the first value and applies it to all the others."
                        "\n"
                        "- errors=\"coerce\" turns every value that does not fit into NaT instead of raising an error."
                        "\n\n"
                        "Coercion is a tool for finding problems, not for hiding them. Count the NaT values before and after: in the code below, 3 of 5 values are NaT although only 1 was missing to begin with. One of the two new gaps is a date that does not exist, 2024-02-30; the other is a valid date written in another format, 05/02/2024. Each needs its own decision: the impossible date goes back to the data's owner, and the other format needs a second pass with its own format string."
                        "\n\n"
                        "Day-first and month-first layouts are a classic ambiguity: 05/02/2024 is 5 February in the United Kingdom and May 2 in the United States. Only an explicit format removes the doubt."
                    ),
                },
                {
                    "title": "Date parts and date arithmetic",
                    "body": (
                        "Once parsed, a column exposes its parts through the .dt accessor: .dt.year, .dt.month, .dt.day, .dt.weekday (Monday is 0), .dt.day_name() and .dt.hour, each a Series aligned with the original rows. .dt.to_period(\"M\") turns each timestamp into its month, a convenient group key for monthly totals, and .dt.floor(\"h\") rounds down to the hour."
                        "\n\n"
                        "Subtracting two timestamps gives a Timedelta, a duration; .dt.days or .dt.total_seconds() turn a column of them back into numbers. Adding pd.Timedelta(days=30) moves a date by exactly 30 days, while pd.DateOffset(months=1) moves it by one calendar month, which is not a fixed number of days."
                        "\n\n"
                        "Like the .str methods, the .dt properties pass gaps through: the weekday of NaT is a gap, so a weekday column with a gap comes back as float64 rather than as integers, because NaN needs a float column. Step 8 of the build parses dates with Python's own calendar check and extracts the month with NumPy, astype(\"datetime64[M]\")."
                    ),
                },
                {
                    "title": "Time zones",
                    "body": (
                        "A timestamp is naive when it carries no time zone and aware when it does. A naive 12:00 could be noon in London or in Tokyo; an aware one is a single instant. Two methods move between them:"
                        "\n\n"
                        "- tz_localize(\"Europe/London\") declares the zone that naive timestamps were recorded in, without changing the clock time;"
                        "\n"
                        "- tz_convert(\"America/New_York\") shows the same instant in another zone, changing the clock time."
                        "\n\n"
                        "pandas will not order an aware and a naive timestamp against each other: aware < naive raises TypeError, because the comparison has no defined answer. Equality is more dangerous, because aware == naive simply returns False, so a filter for matching timestamps can come back empty without any error."
                        "\n\n"
                        "Daylight saving makes naive arithmetic wrong twice a year: a naive subtraction across the change counts an hour that the clocks skipped, or misses one they repeated. The usual practice is to store and compute in UTC, which has no daylight saving, and to convert to local time only for display."
                    ),
                },
                {
                    "title": "Checking parsed dates",
                    "body": (
                        "After parsing, check the result as you checked the load:"
                        "\n\n"
                        "- the number of NaT values, compared with the number of gaps in the text;"
                        "\n"
                        "- the range, df[\"date\"].min() and max(): a year of 1900 or a date in the future usually marks a placeholder or a typing error;"
                        "\n"
                        "- the distribution of the parts: orders on a day the shop is closed, or every event at exactly midnight, hint at dates without times or at a time-zone shift;"
                        "\n"
                        "- the dtype, which should be datetime64, with or without a zone, never object or str."
                        "\n\n"
                        "The build notebook's parse_dates applies the strictest possible rule, one format plus Python's calendar check, and it agrees with pd.to_datetime(..., format=\"%Y-%m-%d\", errors=\"coerce\") on every order date: the impossible 2024-02-30 becomes NaT in both, and 29 February parses in 2024 but not in 2023."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a delivery that crosses the clock change",
                "body": (
                    "A parcel is ordered at 22:00 UTC on 30 March 2024 and delivered at 09:30 London time on 1 April 2024. British Summer Time began at 01:00 UTC on 31 March 2024, so London's clocks read one hour ahead of UTC at delivery."
                    "\n\n"
                    "With aware timestamps, pandas converts the delivery to 08:30 UTC and the duration is 34.5 hours. If both times are stored naive, as 2024-03-30 22:00 and 2024-04-01 09:30, the subtraction gives 35.5 hours: an hour too long, because the naive calculation treats readings from two different clocks as if they came from one."
                    "\n\n"
                    "Comparing the two kinds directly is refused: an aware delivery time < a naive order time raises TypeError. That error is helpful. The silent version of the same mistake is to strip the zone with tz_localize(None) and carry on, which produces the 35.5 hours without complaint. Store both times in UTC, compute the 34.5 hours there, and convert to local time only for display."
                ),
            },
            "code": {
                "title": "Strict parsing, date parts and time zones",
                "source": _CODE_DATETIME,
                "explanation": (
                    "With format=\"%Y-%m-%d\" and errors=\"coerce\", only 2024-01-05 and 2024-01-31 parse: 3 of 5 values are NaT although only 1 was missing before parsing, because 05/02/2024 has another layout and 2024-02-30 does not exist. The two dates fall on weekdays 4 and 2, a Friday and a Wednesday, 26 days apart, both in the month 2024-01. Ordering an aware and a naive timestamp raises \"Cannot compare tz-naive and tz-aware timestamps\", while == returns False; noon UTC is 07:00 in New York."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, run parse_dates on [\"2024-02-29\", \"2023-02-29\", \"05/02/2024\", None] and compare the result with pd.to_datetime(..., format=\"%Y-%m-%d\", errors=\"coerce\").",
                "Parse a column of dates written in two layouts with two passes of pd.to_datetime, combine the passes with fillna, and report how many values each pass recovered.",
                "Count the orders per weekday in a dataset with .dt.day_name(), and check that the busiest and quietest days make sense for the business.",
                "Take two timestamps on either side of a daylight-saving change in your own time zone and compute their difference both naive and aware.",
            ],
            "build_step": 8,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────
        {
            "title": "String methods",
            "definition": "The .str accessor applies vectorised string operations such as contains, replace and extract to every element of a column.",
            "application": "Normalising case, whitespace and punctuation before matching categories prevents duplicate groups such as 'North' and 'north '.",
            "pitfall": "Calling a Python string method directly on a Series instead of through .str raises an error or applies the method to the whole object.",
            "objectives": [
                "Clean a text column with a chain of .str methods, strip, replace and lower or title, and verify the result with value_counts.",
                "Search and extract with str.contains, str.replace and str.extract, using regex=False for literal text and na=False for gaps.",
                "Restore or protect identifiers with str.zfill and dtype=str, and explain why .str is needed instead of Python's own string methods.",
            ],
            "sections": [
                {
                    "title": "The .str accessor",
                    "body": (
                        "A column of text is a Series, not a string, so Python's string methods are not available on it directly: region.upper() fails with AttributeError. The .str accessor applies a string method to every element instead: region.str.upper(), region.str.strip(), region.str.len()."
                        "\n\n"
                        "Most of Python's string methods have a .str version with the same name, and a few extra ones work with patterns: contains, extract, findall, count and replace with a regular expression. Each returns a Series aligned with the original rows, so the result can be filtered on, grouped by or stored as a new column."
                        "\n\n"
                        "Gaps pass through: the cleaned version of a missing value is still missing, and str.len() of a gap is a gap. Methods that return True or False accept na= to decide what a gap should give, as in str.contains(\"A-\", na=False)."
                        "\n\n"
                        "In an object column that mixes text with numbers, the numbers give gaps in .str results; convert with astype(str) first if they should be treated as text."
                    ),
                },
                {
                    "title": "Normalising categories",
                    "body": (
                        "Categories typed by people drift: \"North\", \"north\", \" North\" and \"north \" are four groups to pandas. Normalisation makes equal things equal, in a fixed order:"
                        "\n\n"
                        "1. Strip outer whitespace: str.strip()."
                        "\n"
                        "2. Collapse inner runs of whitespace: str.replace(r\"\\s+\", \" \", regex=True)."
                        "\n"
                        "3. Unify case: str.lower() for matching, str.title() for display."
                        "\n"
                        "4. Remove or unify punctuation that carries no meaning, such as \"St.\" against \"St\"."
                        "\n"
                        "5. Map known synonyms with a dictionary, replace({\"N\": \"North\", \"Nth\": \"North\"})."
                        "\n\n"
                        "Check the effect with value_counts(dropna=False) before and after. The number of distinct values should fall to the number of real categories, and the counts of the merged spellings should add up. Values that remain odd after these steps deserve to be read one by one; they are often a different kind of error, such as a value typed into the wrong column."
                        "\n\n"
                        "Keep the raw column next to the cleaned one until the work is checked, so that every merge of two spellings can be traced back to the rows it affected."
                    ),
                },
                {
                    "title": "Patterns: contains, replace and extract",
                    "body": (
                        "str.contains(pattern) tests each value and returns a boolean mask, ready for filtering. The pattern is a regular expression by default, in which characters such as ., +, ( and ? have special meanings; to search for literal text that contains them, pass regex=False. The pattern 1+1 as a regular expression means \"one or more 1s followed by 1\", so it matches \"11\" and not \"1+1\"."
                        "\n\n"
                        "str.replace(pattern, replacement) replaces literal text by default in current pandas; pass regex=True for a pattern. str.extract(pattern) copies out the parts of each value matched by the pattern's groups, written in parentheses, into new columns. In the code below, extract(r\"-(\\d+)\") pulls out the digits after a hyphen: 17, 4, a gap for the missing value, and 3."
                        "\n\n"
                        "Extracted values are text. Convert them with pd.to_numeric before calculating, and count the gaps: a value that did not match the pattern gives a gap, which is often the first sign that the pattern is too narrow."
                        "\n\n"
                        "Regular expressions are a language of their own. Test a pattern on a handful of awkward values, including empty strings and gaps, before you run it on a whole column."
                    ),
                },
                {
                    "title": "Text and identifiers",
                    "body": (
                        "Identifiers are text even when they look like numbers. Once a code such as 00042 has been read as the integer 42, str.zfill(5) can restore its zeros, provided every code has the same width: astype(str).str.zfill(5) turns 42, 17 and 108 into 00042, 00017 and 00108. Codes of different widths cannot be repaired this way, which is why dtype=str at load time is the real fix."
                        "\n\n"
                        "In pandas 3, text columns get the dedicated str type by default instead of the general object type, and the .str methods work on them in the same way. Comparisons between text values are exact, so normalise before you join on text keys as well: a customer code with a trailing space will not match its clean twin, and the join reports it as unmatched."
                        "\n\n"
                        "Step 8 of the build writes clean_text, which strips, collapses whitespace and title-cases a column in one pass, and checks it value by value against pandas' .str chain."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: three regions, seven spellings",
                "body": (
                    "The build's region column holds twelve values: North three times, \" North\", \"north\", South twice, \"south\", \"south \", East twice and one gap. To pandas these are seven distinct values, so nunique() reports 7 and a group-by on region produces seven groups."
                    "\n\n"
                    "str.strip() removes the outer spaces and str.title() unifies the case. Afterwards value_counts(dropna=False) reports North 5, South 4, East 2 and 1 gap: twelve values in total, as before, but now in three real categories. The counts check the merge: North's 5 is the three clean values plus \" North\" and \"north\", and South's 4 is the two clean values plus \"south\" and \"south \"."
                    "\n\n"
                    "The gap is untouched, because cleaning text does not invent a region. Filling it with \"Unknown\" is a separate, documented decision, taken in the build notebook's cleaning workflow, after which the twelfth order appears in every grouped summary."
                ),
            },
            "code": {
                "title": "Normalising labels and working with patterns",
                "source": _CODE_STRINGS,
                "explanation": (
                    "nunique reports 7 spellings: \" North\", \"East\", \"North\", \"South\", \"north\", \"south\" and \"south \". After strip, whitespace collapsing and title case, value_counts gives North 5, South 4, East 2 and one gap, shown as nan. contains(\"A-\", regex=False, na=False) marks the first and last code, extract pulls out '17', '4', a gap and '3' as text, zfill(5) restores 00042, 00017 and 00108, and region.upper() fails with \"'Series' object has no attribute 'upper'\"."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, apply clean_text to the region column and compare the result value by value with pandas' strip, replace and title chain.",
                "Pick a text column in a dataset you use, print value_counts(dropna=False) before and after normalising it, and list every pair of spellings that were merged.",
                "Write a str.extract pattern that pulls the year out of strings such as \"Report 2023 (final)\", and count how many values fail to match.",
                "Search a column for the literal text 1+1 with str.contains, once with regex=True and once with regex=False, and explain the difference in the results.",
            ],
            "build_step": 8,
        },
        # ── 11 ────────────────────────────────────────────────────────────────────
        {
            "title": "Apply vs vectorisation",
            "definition": "apply calls a Python function per row or per value, while vectorised operations run the equivalent logic in compiled pandas or NumPy code.",
            "application": "Vectorised arithmetic and .str or .dt methods are far faster than apply on large tables, so apply belongs where no built-in operation exists.",
            "pitfall": "Using apply with axis=1 for simple arithmetic hides a row loop and can be hundreds of times slower than a column operation.",
            "objectives": [
                "Explain why df.apply(f, axis=1) runs a Python function once per row and what that costs.",
                "Replace a row-wise apply with column arithmetic, np.where, np.select, map or the .str and .dt methods, and check that the results are identical.",
                "Time two implementations fairly and report the result as one measured run, not as a constant.",
            ],
            "sections": [
                {
                    "title": "What apply does",
                    "body": (
                        "df.apply(f, axis=1) loops over the rows in Python. For each row it builds a Series holding that row's values, calls f with it and collects the results. Series.apply(f) and Series.map(f) do the same for single values. The loop is hidden, but it is there: a table of 20,000 rows means 20,000 Python calls, as the code below counts."
                        "\n\n"
                        "Each call costs far more than the arithmetic inside it. Python must build the row object, call the function, pass the arguments, look up each value and wrap every number in a Python object. A vectorised expression such as df[\"qty\"] * df[\"price\"] makes one call into NumPy, which then runs a tight loop in compiled code over arrays of a single type, with no Python work per element."
                        "\n\n"
                        "Vectorised code is not magic: it still visits every element. It is fast because the cost per element is a few machine instructions instead of a function call, and it is usually shorter and easier to read than the loop it replaces. Step 5 of the build measures the difference on 200,000 rows."
                    ),
                },
                {
                    "title": "Vectorised replacements",
                    "body": (
                        "Most row-wise functions are made of a few standard patterns, and each has a vectorised form:"
                        "\n\n"
                        "- arithmetic across columns: df[\"qty\"] * df[\"price\"];"
                        "\n"
                        "- one condition: np.where(df[\"qty\"] >= 4, 0.9, 1.0);"
                        "\n"
                        "- several conditions, checked in order: np.select([qty >= 6, qty >= 4], [0.85, 0.90], default=1.0);"
                        "\n"
                        "- a lookup table: df[\"region\"].map({\"N\": \"North\", \"S\": \"South\"});"
                        "\n"
                        "- numbers into ranges: pd.cut(df[\"age\"], bins=[0, 18, 65, 120]);"
                        "\n"
                        "- text and dates: the .str and .dt methods;"
                        "\n"
                        "- values per group: groupby(...).transform(...)."
                        "\n\n"
                        "np.select uses, for each row, the first condition that is true, so list the most specific condition first: for a quantity of 6, the condition qty >= 6 must come before qty >= 4."
                        "\n\n"
                        "map with a dictionary gives a gap for every value that is not a key, which is a useful check in itself: count the gaps after mapping to find the codes the dictionary does not know."
                    ),
                },
                {
                    "title": "Measuring speed honestly",
                    "body": (
                        "Timings vary with the machine, the data and whatever else the computer is doing, so treat a single timing as one measurement, not a constant. Three rules make a comparison fair:"
                        "\n\n"
                        "1. Check that both versions give the same result before timing them; a fast wrong answer is worthless. np.allclose compares floating-point results with a small tolerance."
                        "\n"
                        "2. Time with time.perf_counter() around the operation, or with the timeit module, which repeats it and reports the best runs."
                        "\n"
                        "3. Time on data of realistic size. On 100 rows every version looks instant; the difference appears at 100,000."
                        "\n\n"
                        "Report what is stable and what is not. The number of Python calls, 20,000 for apply and none per row for the vectorised line, is exact and the same on every machine. The ratio of the two timings belongs to one run, so the code below prints the timings and tests only that the vectorised version is more than 20 times faster, which it was by a wide margin on the machine used to write this lesson."
                    ),
                },
                {
                    "title": "When apply is the right tool",
                    "body": (
                        "Vectorise for speed, but not at any price. apply is a reasonable choice when:"
                        "\n\n"
                        "- the table is small and the code runs once;"
                        "\n"
                        "- the logic is genuinely complex, with branches that would turn into an unreadable chain of np.where;"
                        "\n"
                        "- the function comes from another library and works on one value at a time, such as a parser for an unusual format;"
                        "\n"
                        "- a calculation per group has no agg, transform or filter equivalent, where groupby(...).apply runs once per group, not once per row."
                        "\n\n"
                        "Write the clear version first and make it correct, with a test. If it is too slow on real data, measure where the time goes, vectorise that part, and keep the test to prove that the fast version gives the same answers as the slow one."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a tiered discount without a loop",
                "body": (
                    "A shop gives 10% off order lines of 4 or more units and 15% off lines of 6 or more. Three lines have quantities 1, 4 and 6 at prices 4.50, 7.25 and 12.00."
                    "\n\n"
                    "Without the discount, revenue is quantity × price: 4.50, 29.00 and 72.00. The vectorised discount is np.select([qty >= 6, qty >= 4], [0.85, 0.90], default=1.0), which gives the factors 1.00, 0.90 and 0.85, and multiplying gives 4.50, 26.10 and 61.20."
                    "\n\n"
                    "The order of the conditions matters. Written as [qty >= 4, qty >= 6], the line with 6 units would match qty >= 4 first and receive only 10% off: 64.80 instead of 61.20, with no error to warn you."
                    "\n\n"
                    "A row-wise apply would compute the same three numbers with three Python calls. On a table of 200,000 lines it makes 200,000 calls, while np.select evaluates two vectorised comparisons and one selection, however many rows there are."
                ),
            },
            "code": {
                "title": "Counting the calls apply makes",
                "source": _CODE_APPLY,
                "explanation": (
                    "apply called the Python function 20,000 times, once per row, while the vectorised line made no Python call per row. np.allclose confirms that both give the same revenues, which total 445711.72. In the run recorded while writing this lesson, apply took tens of milliseconds and the vectorised expression a fraction of a millisecond; your timings will differ, so the code prints them and tests only that the vectorised version is more than 20 times faster."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, rerun the timing study cell three times and report the spread of the two timings and of their ratio, next to the call count, which does not change.",
                "Rewrite a row-wise apply from your own code with np.where or np.select, check the results with np.allclose, and time both versions on at least 100,000 rows.",
                "Replace a Series.apply that turns codes into names with Series.map and a dictionary, and count the gaps the map produces for codes missing from the dictionary.",
                "Compute each customer's share of revenue twice, with groupby(...).apply and with transform, and confirm that both give the same values.",
            ],
            "build_step": 5,
        },
        # ── 12 ────────────────────────────────────────────────────────────────────
        {
            "title": "A complete cleaning workflow",
            "definition": "A cleaning workflow sequences loading, profiling, type fixing, text and date normalisation, missing-value handling and validation into one reproducible script.",
            "application": "Running the workflow from raw file to validated output means next month's extract receives the same decisions instead of ad hoc fixes.",
            "pitfall": "Cleaning interactively in a notebook without saving the sequence leaves no way to apply the same fixes to new data.",
            "objectives": [
                "Order the stages of a cleaning workflow, from explicit loading to validation, and justify the order.",
                "Write each stage as a function that takes a DataFrame and returns a new one, with a log of every decision.",
                "Express validation rules as assertions that fail loudly, and reconcile row counts and totals between the raw and the clean data.",
            ],
            "sections": [
                {
                    "title": "Stages in a deliberate order",
                    "body": (
                        "A cleaning workflow is a fixed sequence, and the order matters because each stage relies on the ones before it:"
                        "\n\n"
                        "1. Load with explicit types and missing markers, so that identifiers keep their zeros."
                        "\n"
                        "2. Profile: shape, dtypes, gaps per column and value counts of the categories."
                        "\n"
                        "3. Fix types: parse dates and convert numbers stored as text."
                        "\n"
                        "4. Normalise text: whitespace, case and synonyms, before anything groups or joins on it."
                        "\n"
                        "5. Handle missing values column by column, with a reason for each decision."
                        "\n"
                        "6. Derive columns such as revenue and month."
                        "\n"
                        "7. Join reference tables, checking the key's uniqueness and the row count."
                        "\n"
                        "8. Validate the result against explicit rules, then save it."
                        "\n\n"
                        "Normalising before joining and grouping is the most important constraint: a key cleaned after a join has already failed to match. Likewise, dates must be parsed before any rule about dates can be checked, and the profile run at the start is run again at the end, so that the difference between the two shows exactly what the workflow changed."
                    ),
                },
                {
                    "title": "Functions, not cells",
                    "body": (
                        "An interactive session leaves its decisions scattered across cells that were run in an order nobody wrote down. A workflow puts each stage in a function that takes a DataFrame and returns a new one, such as load(text), tidy(df, log) and validate(df). The functions never change their input, which is how pandas behaves anyway under Copy-on-Write, so any stage can be rerun or tested on its own."
                        "\n\n"
                        "Method chaining makes the sequence read from top to bottom:"
                        "\n\n"
                        "    clean = load(raw_text).pipe(tidy, log).pipe(validate)"
                        "\n\n"
                        "pipe passes the DataFrame to your own function, and assign adds derived columns inside a chain. A log, a plain list of sentences, records each decision with its numbers: how many dates were invalid, which rows were dropped, how many gaps were filled. Next month the log is the first thing to compare. If 1 invalid date becomes 300, the source has changed, and the workflow should stop rather than quietly drop 300 rows."
                        "\n\n"
                        "Keep parameters such as the date format, the list of valid regions and the missing-value markers at the top of the script, where a reviewer can find them."
                    ),
                },
                {
                    "title": "Validation rules that fail loudly",
                    "body": (
                        "A validation rule is a statement that must be true of clean data, written as code that stops the workflow when it is false:"
                        "\n\n"
                        "- uniqueness: assert df[\"order_id\"].is_unique;"
                        "\n"
                        "- allowed values: assert df[\"region\"].isin(VALID_REGIONS).all();"
                        "\n"
                        "- ranges: assert (df[\"price\"] > 0).all(), and dates within the expected period;"
                        "\n"
                        "- completeness: no gaps in the columns a report depends on;"
                        "\n"
                        "- reconciliation: rows kept plus rows dropped equals rows loaded, and totals before and after a join agree."
                        "\n\n"
                        "Give each assertion a message that says what failed. A failed rule is good news: it caught a problem before a reader of the report did. Write the rules about the data's meaning, so that they stay true for every month's extract, and check them on the output, after every stage has run."
                        "\n\n"
                        "Validation checks only the rules you wrote. A problem nobody anticipated, such as prices recorded in the wrong currency, still needs profiling and a human eye."
                    ),
                },
                {
                    "title": "Reproducible from raw file to result",
                    "body": (
                        "A workflow is reproducible when the same raw file and the same code always give the same output. Three habits make that true:"
                        "\n\n"
                        "- Never edit the raw file. Keep it unchanged and record its hash, for example a SHA-256 of its bytes computed with hashlib, so that you can prove which version you cleaned."
                        "\n"
                        "- Fix every random choice with a seed, and record the versions of Python and pandas with the output."
                        "\n"
                        "- Test the workflow on a small fixture with known problems, such as the build notebook's twelve orders, and check the expected log and totals."
                        "\n\n"
                        "Then the workflow can be rerun on next month's extract unchanged, and any difference in the result comes from the data, not from what an analyst happened to remember. The build notebook's integration section does exactly this, and compares every result of the workflow with the same workflow written in pandas."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: twelve raw orders to a checked summary",
                "body": (
                    "The build notebook's clean_orders runs every stage on 12 raw orders and 4 customers. The profile on arrival shows three gaps: one region, one quantity and one price. Text normalisation reduces seven region spellings to three and fills the gap with \"Unknown\". Date parsing finds one impossible date, order 1007 on 2024-02-30, and the log records that it was dropped, leaving 11 orders. Revenue is derived for every order and is unknown for 2 of them. The left join keeps all 11 rows and finds one order without a customer record."
                    "\n\n"
                    "Reconciliation: 11 kept plus 1 dropped equals 12 loaded. The segment summary shows retail with 5 orders and revenue 69.00, wholesale with 5 orders and 72.75, and the unknown customer with 1 order and 4.50; the three add up to 146.25, the total revenue of the clean table. Retail and wholesale each report only 4 priced orders out of 5, so both totals leave out one order whose revenue is unknown."
                    "\n\n"
                    "The same workflow written in pandas returns the same table and the same summaries, which is how the build notebook checks the from-scratch version."
                ),
            },
            "code": {
                "title": "A small workflow with a log and validation rules",
                "source": _CODE_WORKFLOW,
                "explanation": (
                    "The workflow loads five raw orders, normalises the regions, parses the dates and logs that order 3, dated 2024-02-30, was dropped: 4 rows are kept, and 1 of them has an unknown revenue. All three validation rules pass. The summary shows North with 1 order and revenue 9.0, South with 2 orders and 43.5, and Unknown with 1 order and a revenue sum of 0.0, although that revenue is unknown rather than zero: the trap described in the Missing data lesson."
                ),
            },
            "practice": [
                "In the build notebook's integration section, add a validation function to clean_orders that asserts unique order_id values, positive prices and allowed regions, and run it.",
                "Change one value in ORDERS_CSV, for example add a second impossible date, rerun clean_orders and compare the two logs line by line.",
                "Take a cleaning notebook of your own and rewrite it as three functions, load, tidy and validate, with a log; run it twice and confirm that the outputs are identical.",
                "Record the SHA-256 hash of a raw file with hashlib and store it next to your cleaned output.",
            ],
            "build_step": 8,
        },
    ],
    "references": [
        {"title": "pandas user guide", "url": "https://pandas.pydata.org/docs/user_guide/"},
        {"title": "10 minutes to pandas", "url": "https://pandas.pydata.org/docs/user_guide/10min.html"},
        {"title": "Python Data Science Handbook: pandas", "url": "https://jakevdp.github.io/PythonDataScienceHandbook/03.00-introduction-to-pandas.html"},
        {"title": "pandas comparison with SQL", "url": "https://pandas.pydata.org/docs/getting_started/comparison/comparison_with_sql.html"},
    ],
    "capstone": None,
    "notebook_title": "Working with pandas",
    "from_scratch": {
        "title": "Build a tiny DataFrame and check it against pandas",
        "summary": (
            "You build a small version of pandas on top of NumPy: a TinyFrame that stores typed columns with an index, a CSV reader that infers types, selection by position and by label, boolean filters and a stable multi-key sort, missing-data tools, alignment by label, group-by aggregation, pivot tables and inner and left hash joins, and finally a cleaning workflow that turns two raw CSV files into checked summaries."
            "\n\n"
            "Every result is compared with what pandas returns for the same question, so each surprise in pandas, a filtered index with gaps, a whole-number column turned float, a group total of 0 that means unknown, a join that adds rows, becomes something you have implemented and can explain. You need Python functions, lists and dicts, and basic NumPy arrays."
        ),
        "notebook": {
            "path": "pandas-fundamentals/build_from_scratch.ipynb",
            "title": "Build it from scratch: a tiny DataFrame",
            "description": "A guided NumPy notebook in eight steps with 22 functions to write, each checked against a hidden reference and against pandas: typed CSV loading, iloc and loc, filters and stable sorting, missing data, alignment by label, group-by and pivot tables, hash joins and text and date cleaning, ending with a complete cleaning workflow and 27 randomised comparisons with pandas.",
        },
        "estimated_minutes": 150,
        "steps": [
            {
                "title": "Typed columns from CSV text",
                "goal": "Represent a table as typed NumPy columns with an index, and write the reader that decides each column's type the way read_csv does.",
                "you_write": [
                    "infer_column(texts, na_values)",
                    "read_csv_text(text, text_columns, na_values)",
                ],
                "check": "infer_column turns [\"2\", \"\", \"4\"] into [2., nan, 4.] and \"00042\" into 42; read_csv_text reads the 12 orders with customer_id as int64, or with text_columns as '00042', and both versions match pd.read_csv.",
            },
            {
                "title": "Selecting rows by position and by label",
                "goal": "Implement iloc as NumPy fancy indexing and loc as a dictionary lookup from label to positions, and see where the two disagree.",
                "you_write": [
                    "take_rows(frame, positions)",
                    "loc_rows(frame, labels)",
                ],
                "check": "On a table labelled 30, 10, 20 and 40, take_rows(small, [0, 2]) returns the rows labelled 30 and 20, loc_rows(small, [10, 30]) returns coffee then tea, and loc_rows(small, [0]) raises KeyError.",
            },
            {
                "title": "Boolean filters and stable sorting",
                "goal": "Keep the rows of a boolean mask together with their labels, and sort stably by several keys with missing values last.",
                "you_write": [
                    "filter_rows(frame, mask)",
                    "sort_rows(frame, by, ascending)",
                ],
                "check": "(price > 7) & (quantity >= 2) keeps 4 orders labelled [2, 6, 7, 9]; 6 orders have price > 7 and 6 have ~(price > 7), but only 5 have price <= 7; the sort by price descending and order_id matches pandas, with the missing price last.",
            },
            {
                "title": "Counting, filling and dropping missing values",
                "goal": "Count gaps per column, fill them column by column without changing the input, and drop rows with subset and how.",
                "you_write": [
                    "count_missing(frame)",
                    "fill_missing(frame, values)",
                    "drop_missing(frame, subset, how)",
                ],
                "check": "The orders have one gap each in region, quantity and unit_price; the default drop keeps 9 of 12 rows and subset=[\"unit_price\"] keeps 11, both matching pandas, and a read-only input stays unchanged.",
            },
            {
                "title": "Derived columns and alignment by label",
                "goal": "Add two Series by label as pandas does, derive columns from scalars, arrays and Series, and measure what vectorisation saves.",
                "you_write": [
                    "align_add(left, right)",
                    "assign_column(frame, name, values)",
                ],
                "check": "stock + incoming gives coffee 17, tea 9 and NaN for jam and mug, where adding by position gives [15, 6, 8]; revenue totals 160.75 over the 10 orders with a known revenue; the timing study makes 200,000 Python calls in the loop and none in the vectorised line.",
            },
            {
                "title": "Group-by aggregation and pivot tables",
                "goal": "Split rows into sorted groups with missing keys dropped, compute size, count, sum, mean, min and max per group, and spread a two-key aggregation into a pivot table.",
                "you_write": [
                    "group_positions(keys)",
                    "group_aggregate(frame, by, aggregations)",
                    "pivot_table(frame, index, columns, values, aggfunc)",
                ],
                "check": "The raw region column splits into 7 groups for 3 regions; tea has 5 orders but 4 quantities and revenue 45; an all-missing group sums to 0 with mean NaN; the product by customer pivot has 5 empty cells out of 15, all matching pandas.",
            },
            {
                "title": "Hash joins: inner and left",
                "goal": "Build a hash index on the right table, probe it with every left row, and turn the \"no match\" marker -1 into missing values.",
                "you_write": [
                    "build_hash_index(keys)",
                    "take_or_missing(values, positions)",
                    "merge_frames(left, right, on, how)",
                ],
                "check": "Joining the 12 orders to 4 customers gives 11 rows inner and 12 left, matching df.merge; plain indexing with -1 gives [30 30 10] where take_or_missing gives [30. nan 10.]; integer keys against text keys match 0 of 12 rows.",
            },
            {
                "title": "Cleaning text and dates",
                "goal": "Normalise whitespace and case in text labels, and parse dates strictly so that impossible dates become NaT.",
                "you_write": [
                    "clean_text(values)",
                    "parse_dates(texts)",
                ],
                "check": "Seven region spellings become East, North and South; 2024-02-30 is the only order date that becomes NaT, as with pd.to_datetime(..., errors=\"coerce\"); 2024-02-29 parses and 2023-02-29 does not.",
            },
        ],
        "outcome": "A working TinyFrame and cleaning workflow written from scratch. On the shop data the cleaned table, the revenue by segment (retail 69.00, wholesale 72.75, unknown customer 4.50) and the region by month pivot match pandas exactly, and on three random tables of 400 rows all 27 comparisons of sorting, filtering, missing-data handling, grouping, joining and pivoting agree with pandas.",
    },
}
