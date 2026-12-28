"""Course 14: Advanced Pandas.

See ``datascience.academy.ml_courses`` for the detailed lesson format and
``from_scratch`` builds. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_MULTIINDEX = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
index = pd.MultiIndex.from_product(
    [["North", "South", "West"], ["2024-01", "2024-02", "2024-03"]], names=["region", "month"])
sales = pd.Series(rng.integers(80, 160, len(index)) * 10, index=index, name="revenue")

# A MultiIndex stores each level's distinct labels once, plus one integer code per row and level
print("levels:", [list(level) for level in index.levels])
print("codes: ", [code.tolist() for code in index.codes])

print("South by month:", sales.xs("South", level="region").to_dict())
print("all regions by month:", sales.groupby(level="month").sum().to_dict())

shuffled = sales.sample(frac=1, random_state=0)      # same rows, unsorted index
print("lexsorted after shuffling?", shuffled.index.is_monotonic_increasing)
try:
    shuffled.loc["North":"South"]
except pd.errors.UnsortedIndexError as error:
    print("slice on the unsorted index:", type(error).__name__)
print("rows from North to South after sort_index():", len(shuffled.sort_index().loc["North":"South"]))
'''

_CODE_INDEXING = '''import warnings
import pandas as pd

df = pd.DataFrame({"store": ["S1", "S2", "S3", "S4"], "units": [5, 0, 7, 2],
                   "price": [2.4, 2.4, 1.1, 4.5]}, index=[10, 20, 30, 40])

print("loc[20, 'units'] (label 20):    ", df.loc[20, "units"])
print("iloc[1, 1]       (position 1):  ", df.iloc[1, 1])
print("loc[10:30] includes its end:    ", df.loc[10:30, "store"].tolist())
print("iloc[0:2] excludes its end:     ", df.iloc[0:2]["store"].tolist())
try:
    df.loc[1]
except KeyError:
    print("loc[1] raises KeyError: there is no label 1")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    df[df["units"] > 0]["price"] = 0.0                 # chained: sets a temporary copy
print("after chained assignment, prices:", df["price"].tolist())
df.loc[df["units"] > 0, "price"] = 0.0                 # one loc call: updates df
print("after one loc call, prices:      ", df["price"].tolist())
print("scalar fast paths: at[30, 'units'] =", df.at[30, "units"], "| iat[2, 1] =", df.iat[2, 1])
'''

_CODE_APPLY = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(5)
days = np.tile(np.arange(10), 3)
store = np.repeat(["A", "B", "C"], 10)
trend = {"A": 1.5, "B": -0.8, "C": 0.0}
units = np.array([trend[s] for s in store]) * days + 40 + rng.normal(0, 2, 30)
df = pd.DataFrame({"store": store, "day": days, "units": units})


def slope(group):
    return np.polyfit(group["day"], group["units"], 1)[0]


per_store = df.groupby("store")[["day", "units"]].apply(slope)
print("scalar per group  ->", per_store.shape, per_store.round(3).to_dict())
stats = df.groupby("store")["units"].apply(lambda s: pd.Series({"low": s.min(), "high": s.max()}))
print("Series with a new index ->", stats.shape, "index levels:", stats.index.nlevels)
centred = df.groupby("store")["units"].apply(lambda s: s - s.mean())
print("Series with the rows' index ->", centred.shape, "index levels:", centred.index.nlevels)

# The same slope without apply: cov(day, units) / var(day) from grouped sums
g = df.assign(dy=df["day"] * df["units"], dd=df["day"] ** 2).groupby("store")
n, sx, sy = g.size(), g["day"].sum(), g["units"].sum()
vectorised = (g["dy"].sum() - sx * sy / n) / (g["dd"].sum() - sx ** 2 / n)
print("vectorised slopes equal apply:", np.allclose(vectorised, per_store))
'''

_CODE_TRANSFORM = '''import numpy as np
import pandas as pd

orders = pd.DataFrame({
    "customer": ["C1", "C1", "C2", "C1", "C2", None],
    "spend": [30.0, 50.0, 40.0, 20.0, 60.0, 15.0]})

total = orders.groupby("customer")["spend"].transform("sum")
orders["share"] = orders["spend"] / total
orders["vs_mean"] = orders["spend"] - orders.groupby("customer")["spend"].transform("mean")
orders["order_no"] = orders.groupby("customer").cumcount()
print(orders.to_string())

# The same share through an aggregation and a merge: more steps, same numbers
sums = orders.groupby("customer", as_index=False)["spend"].sum().rename(columns={"spend": "total"})
merged = orders.merge(sums, on="customer", how="left")
print("merge route equals transform:", np.allclose(merged["spend"] / merged["total"], orders["share"], equal_nan=True))

# apply with a row-aligned result adds the group key as an extra index level
via_apply = orders.groupby("customer")["spend"].apply(lambda s: s / s.sum())
print("apply result index levels:", via_apply.index.nlevels, "| length", len(via_apply), "vs", len(orders))
'''

_CODE_AGGREGATION = '''import numpy as np
import pandas as pd

orders = pd.DataFrame({
    "store": ["S1", "S1", "S1", "S2", "S2", "S3"],
    "order_id": [101, 102, 102, 201, 202, 301],
    "revenue": [12.0, 30.0, 8.0, 20.0, 5.0, 14.0],
    "rating": [4.0, np.nan, np.nan, 5.0, 3.0, np.nan],
    "note": ["late", "ok", "ok", "ok", "late", "ok"]})

report = orders.groupby("store").agg(
    revenue=("revenue", "sum"), orders=("order_id", "nunique"), lines=("order_id", "size"),
    ratings=("rating", "count"), mean_rating=("rating", "mean"), rating_sum=("rating", "sum"))
print(report.to_string())

spec = {"revenue": ("revenue", "sum"), "revenue": ("revenue", "max")}   # duplicate key
print("columns actually produced:", list(orders.groupby("store").agg(**spec).columns),
      orders.groupby("store").agg(**spec)["revenue"].tolist())
print("sum of a text column:", orders.groupby("store")["note"].sum().tolist())
'''

_CODE_PIVOT = '''import pandas as pd

sales = pd.DataFrame({
    "month": ["Jan", "Jan", "Jan", "Feb", "Feb", "Feb"],
    "segment": ["Retail", "Retail", "Online", "Retail", "Online", "Online"],
    "revenue": [100.0, 140.0, 80.0, 120.0, 90.0, 30.0]})

try:
    sales.pivot(index="month", columns="segment", values="revenue")
except ValueError as error:
    print("pivot:", error)

default = sales.pivot_table(index="month", columns="segment", values="revenue")
print("pivot_table, default aggfunc:")
print(default.to_string())
total = sales.pivot_table(index="month", columns="segment", values="revenue",
                          aggfunc="sum", margins=True, margins_name="Total")
print("pivot_table, aggfunc='sum', margins=True:")
print(total.to_string())
print("grand total check:", total.loc["Total", "Total"] == sales["revenue"].sum())
'''

_CODE_RESHAPE = '''import numpy as np
import pandas as pd

wide = pd.DataFrame({"store": ["S1", "S2", "S3"], "Jan": [10.0, 7.0, 4.0],
                     "Feb": [12.0, np.nan, 5.0], "Mar": [11.0, 9.0, 6.0]})
long = wide.melt(id_vars="store", var_name="month", value_name="units")
print("melt:", wide.shape, "->", long.shape)
print(long.head(4).to_string(index=False))

back = long.pivot(index="store", columns="month", values="units")[["Jan", "Feb", "Mar"]]
print("pivot back equals the wide table:", back.equals(wide.set_index("store")))

stacked = wide.set_index("store").stack()
print(f"pandas {pd.__version__}: stack() gives {len(stacked)} rows "
      f"({int(stacked.isna().sum())} missing); dropna() leaves {len(stacked.dropna())}")
print("unstack(stack()) restores the shape:", stacked.unstack().shape)
'''

_CODE_WINDOWS = '''import numpy as np
import pandas as pd

demand = pd.Series([12.0, 15.0, np.nan, 18.0, 30.0, 16.0, 14.0, 13.0],
                   index=pd.date_range("2024-03-04", periods=8, freq="D"))

table = pd.DataFrame({
    "demand": demand,
    "roll3": demand.rolling(3).mean(),
    "roll3_min1": demand.rolling(3, min_periods=1).mean(),
    "centred3": demand.rolling(3, center=True, min_periods=1).mean(),
    "expanding_max": demand.expanding().max(),
    "ewm_0.5": demand.ewm(alpha=0.5).mean(),
})
print(table.round(2).to_string())
print("rows with a 3-day mean by default:", int(table["roll3"].notna().sum()), "of", len(demand))
'''

_CODE_CATEGORICAL = '''import numpy as np
import pandas as pd

rng = np.random.default_rng(9)
plans = pd.Series(rng.choice(["basic", "standard", "premium"], 100_000, p=[0.6, 0.3, 0.1]), dtype=object)
as_category = plans.astype(pd.CategoricalDtype(["basic", "standard", "premium"], ordered=True))
print(f"object: {plans.memory_usage(deep=True):,} bytes | category: {as_category.memory_usage(deep=True):,} bytes")
print("codes:", as_category.cat.codes.head(5).tolist(), "dtype", as_category.cat.codes.dtype)

print("== 'Premium' (wrong case):", int((as_category == "Premium").sum()), "rows")
print("== 'premium':             ", int((as_category == "premium").sum()), "rows")
print(">= 'standard' (ordered):   ", int((as_category >= "standard").sum()), "rows")

tiny = pd.DataFrame({"plan": pd.Categorical(["basic", "basic", "premium"],
                                            categories=["basic", "standard", "premium"]),
                     "revenue": [10, 12, 40]})
print("observed=True: ", tiny.groupby("plan", observed=True)["revenue"].sum().to_dict())
print("observed=False:", tiny.groupby("plan", observed=False)["revenue"].sum().to_dict())
'''

_CODE_TIME = '''import pandas as pd

print("03/04/2024 read month-first:", pd.to_datetime("03/04/2024", format="%m/%d/%Y").date(),
      "| day-first:", pd.to_datetime("03/04/2024", dayfirst=True).date())

sales = pd.Series([20.0, 35.0, 15.0, 30.0],
                  index=pd.to_datetime(["2024-03-04 09:10", "2024-03-04 17:40",
                                        "2024-03-06 12:00", "2024-03-07 10:30"]))
by_resample = sales.resample("D").sum()
by_floor = sales.groupby(sales.index.floor("D")).sum()
print("resample('D'):", len(by_resample), "days, mean daily revenue", round(by_resample.mean(), 2))
print("group by day: ", len(by_floor), "days, mean daily revenue", round(by_floor.mean(), 2))

local = pd.DatetimeIndex(["2024-03-31 01:30", "2024-03-31 02:30", "2024-03-31 03:30"])
try:
    local.tz_localize("Europe/Berlin")
except Exception as error:
    print("02:30 on 31 March in Berlin:", type(error).__name__)
shifted = local.tz_localize("Europe/Berlin", nonexistent="shift_forward")
print([str(t) for t in shifted])
print("hours between the first and last:", (shifted[2] - shifted[0]) / pd.Timedelta(hours=1))
'''

_CODE_MERGING = '''import numpy as np
import pandas as pd

sales = pd.DataFrame({"customer": ["C1", "C2", "C2", "C3", "C4"],
                      "amount": [50.0, 20.0, 30.0, 40.0, 10.0]})
customers = pd.DataFrame({"customer": ["C1", "C2", "C2", "C3"],
                          "segment": ["retail", "retail", "business", "business"]})

joined = sales.merge(customers, on="customer", how="left", indicator=True)
print(f"rows {len(sales)} -> {len(joined)}; total {sales.amount.sum():.0f} -> {joined.amount.sum():.0f}")
print(joined["_merge"].value_counts().to_dict())
try:
    sales.merge(customers, on="customer", how="left", validate="many_to_one")
except pd.errors.MergeError as error:
    print("validate:", str(error).splitlines()[0])

left = pd.DataFrame({"key": ["a", None], "x": [1, 2]})
right = pd.DataFrame({"key": ["a", None], "y": [10, 20]})
print("missing keys match each other:", left.merge(right, on="key").to_dict("list"))

quotes = pd.DataFrame({"time": pd.to_datetime(["09:00", "09:05", "09:12"], format="%H:%M"), "bid": [99.0, 99.5, 98.8]})
trades = pd.DataFrame({"time": pd.to_datetime(["09:04", "09:05", "09:30"], format="%H:%M")})
asof = pd.merge_asof(trades, quotes, on="time")
print("as-of bids:", asof["bid"].tolist(), "| with tolerance 10 min:",
      pd.merge_asof(trades, quotes, on="time", tolerance=pd.Timedelta("10min"))["bid"].tolist())
'''

_CODE_PERFORMANCE = '''import time
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
n = 200_000
df = pd.DataFrame({"country": pd.Series(rng.choice(["DE", "FR", "NL", "BE"], n), dtype=object),
                   "amount": rng.gamma(2.0, 30.0, n), "quantity": rng.integers(1, 20, n)})
before = df.memory_usage(deep=True).sum()
slim = df.assign(country=df["country"].astype("category"), amount=df["amount"].astype("float32"),
                 quantity=pd.to_numeric(df["quantity"], downcast="integer"))
after = slim.memory_usage(deep=True).sum()
print(f"memory: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB ({before / after:.1f}x smaller)")
print("dtypes now:", slim.dtypes.astype(str).to_dict())
print("largest float32 rounding error:", float(np.max(np.abs(slim["amount"] - df["amount"]))))

small = df.head(20_000)
start = time.perf_counter()
looped = sum(row.amount * row.quantity for _, row in small.iterrows())
iterrows_s = time.perf_counter() - start
start = time.perf_counter()
vectorised = float((small["amount"] * small["quantity"]).sum())
vector_s = time.perf_counter() - start
print("same total:", np.isclose(looped, vectorised))
print("vectorised at least 50 times faster than iterrows:", iterrows_s > 50 * vector_s)
'''

SPEC = {
    "number": 14,
    "id": "advanced-pandas",
    "title": "Advanced Pandas",
    "level": "Intermediate",
    "track": "Programming",
    "description": (
        "Pandas is easy to use and easy to misuse; this course covers the operations that separate a quick "
        "summary from a reliable analysis. MultiIndex selection, groupby semantics, reshaping, windows, "
        "categoricals, time handling and merge validation are practised on realistic tables, with memory "
        "and performance treated as part of correctness."
    ),
    "prerequisites": [
        "NumPy Fundamentals or equivalent.",
        "Pandas Fundamentals or equivalent.",
    ],
    "prerequisite_courses": ["numpy-fundamentals", "pandas-fundamentals"],
    "outcomes": [
        "Slice and aggregate a MultiIndex table without losing track of the observation level",
        "Choose between apply, transform and aggregation and predict the resulting shape",
        "Reshape, pivot and window data while preserving index, dtype and missing-value behaviour",
        "Diagnose a suspicious merge and reduce a large table's memory use",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────
        {
            "title": "MultiIndex construction and access",
            "definition": "A MultiIndex is a hierarchical row or column index with named levels that supports grouping and selection across several keys.",
            "application": "A sales table indexed by region and month allows .xs to extract one region and groupby(level=...) to aggregate across months.",
            "pitfall": "Slicing a MultiIndex with .loc requires sorted levels or an explicit sort_index call, otherwise partial lookups raise or return unexpected rows.",
            "objectives": [
                "Describe a MultiIndex as levels plus integer codes, and compute the code tuple and sorted position of a key in a small index.",
                "Select one outer label with loc, one inner label with xs(level=...) and a range of outer labels with a slice, and predict how many rows each returns.",
                "Explain why slicing needs a lexsorted index, check it with is_monotonic_increasing, and implement the partial-key search as key_range in Step 2 of the build notebook.",
            ],
            "sections": [
                {
                    "title": "Levels and codes: how the index is stored",
                    "body": (
                        "A MultiIndex does not store a tuple per row. It stores, for each level, the distinct labels once (the levels) and, for each row, an integer per level (the codes) that points into those labels. A sales index over three regions and three months therefore keeps six labels and two arrays of row codes, and the key of row i is rebuilt on demand as (levels[0][codes[0][i]], levels[1][codes[1][i]])."
                        "\n\n"
                        "This is the same representation as a categorical column, applied level by level, and it is why grouping by index levels is cheap: the codes already are group numbers. Combining the codes of several levels like the digits of a number in a mixed radix gives one integer per key tuple,"
                        "\n\n"
                        "    id = c₁·K₂ + c₂   (two levels, K₂ labels in level 2)"
                        "\n\n"
                        "and when every level's labels are sorted, sorting those integers sorts the tuples."
                        "\n\n"
                        "You rarely build the codes yourself. pd.MultiIndex.from_product crosses label lists, from_tuples and from_arrays take existing keys, and the most common route is set_index([\"region\", \"month\"]) on a long table, or the index that groupby with several keys returns. Each level can carry a name, and naming them is what lets you write xs(..., level=\"month\") or groupby(level=\"region\") instead of counting level positions."
                    ),
                },
                {
                    "title": "Selecting by key, by level and by range",
                    "body": (
                        "Four selections cover most work with a MultiIndex, and each returns a different shape:"
                        "\n\n"
                        "- a full key, loc[(\"South\", \"2024-02\")], returns a single value or row;\n"
                        "- a partial key, loc[\"South\"], returns every row whose first level is South and drops that level from the result;\n"
                        "- a label on an inner level, xs(\"2024-02\", level=\"month\"), returns that month for every region; pass drop_level=False to keep the level;\n"
                        "- a range, loc[\"North\":\"South\"], returns every row from the first North key to the last South key. Ranges on inner levels need pd.IndexSlice, as in loc[pd.IndexSlice[:, \"2024-02\":\"2024-03\"], :]."
                        "\n\n"
                        "Aggregating across a level uses the codes directly: groupby(level=\"month\").sum() adds the regions within each month, and groupby(level=[0, 1]) keeps both. When the same question has to be answered for many outer labels, a groupby on the level is clearer and faster than a loop over loc."
                        "\n\n"
                        "Arithmetic between two Series with a MultiIndex aligns on the full key, so a forecast and an actual indexed by (region, month) can be subtracted directly; a key present in only one of them gives NaN, which is worth counting before trusting the difference."
                    ),
                },
                {
                    "title": "Why sorted keys matter",
                    "body": (
                        "A partial-key lookup asks for all tuples that start with a prefix. In a sorted list of tuples those rows are adjacent, so two binary searches find the first and the last of them in O(log n) steps, and the answer is a slice: a view of a block of positions. pandas records how many leading levels are sorted (the lexsort depth) and uses this fast path only when the levels you slice on are sorted."
                        "\n\n"
                        "On an unsorted index there is no block to find. An exact label still works, by scanning every row and building a boolean mask, but a slice cannot be defined, so pandas raises UnsortedIndexError with a message such as \"Key length (1) was greater than MultiIndex lexsort depth (0)\". The cure is sort_index(), which costs O(n log n) once; is_monotonic_increasing tells you whether you need it."
                        "\n\n"
                        "Indexes lose their order in ordinary ways: concatenating two sorted tables, appending new months, swapping levels with swaplevel or sampling rows. A pipeline that slices a MultiIndex should therefore sort it explicitly after any such step instead of relying on how it was built. Step 2 of the build notebook implements the lookup with bisect on a sorted list of tuples, which makes the requirement concrete: without the sort, bisect returns a meaningless position."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: codes, positions and a partial key",
                "body": (
                    "Take six revenue figures indexed by region and month: North 120 and 150, South 90 and 110, West 200 and 170 for 2024-01 and 2024-02. The levels are [North, South, West] and [2024-01, 2024-02]; the codes are [0, 0, 1, 1, 2, 2] and [0, 1, 0, 1, 0, 1]."
                    "\n\n"
                    "The key (South, 2024-02) has codes (1, 1). With K₂ = 2 months its combined id is 1·2 + 1 = 3, and it is indeed row 3 (counting from 0) of the sorted index. The partial key South covers ids 2 and 3, so get_loc(\"South\") returns slice(2, 4) and xs(\"South\") gives {2024-01: 90, 2024-02: 110}."
                    "\n\n"
                    "Aggregating over a level adds across the other one: groupby(level=\"month\").sum() gives 410 for January (120 + 90 + 200) and 430 for February, and groupby(level=\"region\").sum() gives North 270, South 200 and West 370. The slice loc[\"North\":\"South\"] returns the first 4 rows."
                    "\n\n"
                    "Now swap the levels with swaplevel(). The tuples become (2024-01, North), (2024-02, North) and so on, in the old order, which is no longer sorted: is_monotonic_increasing is False, and a slice on months would raise UnsortedIndexError. After sort_index() the first three keys are (2024-01, North), (2024-01, South) and (2024-01, West), and month slices work again."
                ),
            },
            "code": {
                "title": "Levels, codes, xs and the sorting requirement",
                "source": _CODE_MULTIINDEX,
                "explanation": (
                    "The index keeps three region and three month labels once; the codes [0, 0, 0, 1, 1, 1, 2, 2, 2] and [0, 1, 2, 0, 1, 2, 0, 1, 2] say which label each row has. xs(\"South\", level=\"region\") returns South's months, 980, 940 and 1,440, and groupby(level=\"month\") adds the regions: 3,910 in January. After shuffling, is_monotonic_increasing is False and the slice \"North\":\"South\" raises UnsortedIndexError; after sort_index() the same slice returns 6 rows."
                ),
            },
            "practice": [
                "In key_range (Step 2 of the build notebook), add a check that raises ValueError if sorted_keys is not sorted, and confirm that the practice cases still pass.",
                "Index the shop orders by store and product with set_index, sort the index, and count store S3's rows with loc[\"S3\"] and with xs(\"S3\", level=0); explain the shape of each result.",
                "Compute by hand the codes and the sorted position of (\"West\", \"2024-02\") in a 3-region by 2-month index, then confirm them with index.codes and get_loc.",
                "Swap the levels of a sorted MultiIndex, check is_monotonic_increasing, and show the smallest change that makes a slice on the new outer level work.",
            ],
            "build_step": 2,
        },
        # ── 2 ────────────────────────────────────────────────────────────────
        {
            "title": "Label and positional indexing",
            "definition": "loc selects by index and column labels, iloc selects by integer position, and at and iat provide scalar fast paths.",
            "application": "loc with a boolean mask is the safe way to update rows, and iloc is appropriate when position is the only reliable identifier.",
            "pitfall": "Chained assignment such as df[df.a > 0]['b'] = 0 can modify a copy and leave the original unchanged, so use a single loc call.",
            "objectives": [
                "Predict which rows loc and iloc return for the same slice on an index that is not 0 to n-1, including the inclusive end of a label slice.",
                "Rewrite a chained assignment as a single loc call and explain why, under Copy-on-Write in pandas 3.0, the chained form never changes the original.",
                "Turn group row positions from group_ids into selections, and know when a position is a safer identifier than a label.",
            ],
            "sections": [
                {
                    "title": "Two coordinate systems",
                    "body": (
                        "Every row of a DataFrame has two addresses: its label in the index and its position, counted from 0. loc speaks labels and iloc speaks positions, and the two agree only while the index happens to be 0, 1, 2 and so on. After a filter, a sort or a set_index they part company: the row labelled 30 may sit at position 0."
                        "\n\n"
                        "The slicing rules differ for a good reason. Positions are integers, so iloc[0:2] follows Python and stops before 2. Labels need not be numbers or have a successor (what comes after \"S3\"?), so loc[\"S1\":\"S3\"] includes both ends. With an integer index both forms look alike and mean different things: loc[10:30] is the rows labelled 10 to 30 inclusive, iloc[1:3] the second and third rows."
                        "\n\n"
                        "Integer labels are the main source of confusion. On an index [10, 20, 30, 40], loc[1] raises KeyError because no row is labelled 1, while iloc[1] returns the row labelled 20. Selecting columns follows the same split: loc takes column names, iloc column positions. Boolean masks are a third kind of selector; loc aligns a boolean Series on the index before using it, which is why a mask built from the same DataFrame is the safe way to pick rows."
                    ),
                },
                {
                    "title": "How a label becomes a position",
                    "body": (
                        "Internally, loc is a translation followed by a positional take. The index answers get_loc(label) with a position, a slice or a boolean mask, and the data are then read by position. How the translation works depends on the index:"
                        "\n\n"
                        "- a unique index builds a hash table once, so each lookup is O(1) on average;\n"
                        "- a sorted (monotonic) index can use binary search, which also makes label slices cheap;\n"
                        "- an index with duplicate labels returns several positions, so loc[label] gives a DataFrame where you may have expected a row."
                        "\n\n"
                        "A label slice on an index that is neither sorted nor ordered by your intention is computed from the positions of its two end labels. After sorting rows by sales, loc[10:30] runs from wherever label 10 now sits to wherever label 30 sits, which can be an empty or a surprising selection. Slice by label only on a sorted index, or select labels with a list or a mask."
                        "\n\n"
                        "at and iat skip the general machinery for a single cell: one label pair or one position pair, no slices, no masks. Inside a loop they are much faster than loc, though a loop over cells is itself usually the thing to remove."
                    ),
                },
                {
                    "title": "Writing safely: one call, one object",
                    "body": (
                        "An assignment must name the object it changes. df.loc[mask, \"price\"] = 0.0 is one call on df, so df changes. df[mask][\"price\"] = 0.0 is two calls: the first, df[mask], builds a new object, and the second assigns into that intermediate object, which is then thrown away."
                        "\n\n"
                        "Before pandas 3.0 the outcome depended on whether the intermediate happened to be a view or a copy, and pandas warned with SettingWithCopyWarning when it could not tell. Since pandas 3.0, Copy-on-Write makes the rule simple: every indexing result behaves as a copy, a chained assignment never updates the original, and pandas emits a ChainedAssignmentError warning to say so. Copy-on-Write also means a selection shares memory with its parent until one of them is written to, so taking a subset is cheap."
                        "\n\n"
                        "Three habits follow:"
                        "\n\n"
                        "1. update with a single loc (or iloc) call that names rows and columns together;\n"
                        "2. build derived columns with assign or a plain column assignment on the frame you keep;\n"
                        "3. when you want an independent subset, say so with copy(), so that readers of the code know that later writes are meant to stay local."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a sorted frame and its labels",
                "body": (
                    "Start with four stores indexed by the labels 10, 20, 30 and 40: S1 sold 5 units, S2 0, S3 7 and S4 2. Sort the rows by units, largest first. The order is now S3, S1, S4, S2, with labels 30, 10, 40, 20."
                    "\n\n"
                    "iloc[0] returns the top seller, S3, because position 0 is whatever row comes first. loc[10] still returns S1: the label travelled with its row. Both are correct; they answer different questions, \"the first row now\" and \"the row I called 10\"."
                    "\n\n"
                    "Label slices on the sorted frame are where it goes wrong. loc[10:30] starts at the position of label 10 (1) and ends at the position of label 30 (0), so it returns no rows at all, although three labels lie between 10 and 30 numerically. loc[30:20] runs from position 0 to position 3 and returns all four stores. Neither is the numeric range a reader would expect."
                    "\n\n"
                    "To update the price of every store that sold something, df.loc[df[\"units\"] > 0, \"price\"] = 0.0 changes 3 rows of df. The chained form df[df[\"units\"] > 0][\"price\"] = 0.0 changes none, and under pandas 3.0 it never will."
                ),
            },
            "code": {
                "title": "loc, iloc, chained assignment and the scalar fast paths",
                "source": _CODE_INDEXING,
                "explanation": (
                    "On the index [10, 20, 30, 40], loc[20, \"units\"] and iloc[1, 1] both find 0 units, through a label and a position. The label slice loc[10:30] returns S1, S2 and S3, three rows including its end, while iloc[0:2] returns two. loc[1] raises KeyError. The chained assignment leaves the prices [2.4, 2.4, 1.1, 4.5] unchanged; one loc call sets three of them to 0.0. at[30, \"units\"] and iat[2, 1] both read 7."
                ),
            },
            "practice": [
                "Sort the shop orders by units, then compare loc[100:200] with iloc[100:200]; report the row count of each and explain the difference.",
                "Find a chained assignment in one of your own notebooks, rewrite it as one loc call, and prove with a before-and-after count that the original now changes.",
                "In Step 2 of the build notebook, take the ids from group_ids(ORDERS, [\"store\"]) and select store S3's rows with iloc on the positions where ids equals S3's group number; check that a boolean mask with loc gives the same order ids.",
            ],
            "build_step": 2,
        },
        # ── 3 ────────────────────────────────────────────────────────────────
        {
            "title": "GroupBy apply",
            "definition": "groupby(...).apply passes each group as a DataFrame or Series to a function and combines the returned objects into a result.",
            "application": "A custom regression slope or data-quality check per store is naturally expressed as a groupby-apply when no built-in aggregation exists.",
            "pitfall": "A function that returns a Series with the original index can cause pandas to align and reshape results unexpectedly, creating duplicate or missing rows.",
            "objectives": [
                "Predict the shape and index of a groupby-apply when the function returns a scalar, a Series with a new index, or a Series with the group's own index.",
                "Compute a per-group statistic such as a regression slope with apply_groups from Step 4 of the build notebook, and check it against pandas.",
                "Replace an apply by grouped sums or a transformation when the computation can be vectorised, and verify that the numbers agree.",
            ],
            "sections": [
                {
                    "title": "What apply does, step by step",
                    "body": (
                        "groupby(keys).apply(f) runs in three stages:"
                        "\n\n"
                        "1. split: find each group's rows, exactly as for an aggregation;\n"
                        "2. apply: build a DataFrame (or Series) holding only those rows and call f on it, once per group, in Python;\n"
                        "3. combine: inspect what came back and glue the results together."
                        "\n\n"
                        "The combine step is the one that surprises people, because pandas decides the shape from the type of the results:"
                        "\n\n"
                        "- scalars give a Series with one value per group, indexed by the keys;\n"
                        "- a Series with the same new index for every group (say low and high) gives one row per group, either as a DataFrame or, for a SeriesGroupBy, as a Series with an extra index level;\n"
                        "- a Series or DataFrame that keeps the group's own row labels is concatenated, and with group_keys=True (the default) the group key is added as an outer index level, so the result has one row per original row but a different index."
                        "\n\n"
                        "In pandas 3.0 the frame passed to f no longer contains the grouping columns; select the columns f needs before calling apply, as in df.groupby(\"store\")[[\"day\", \"units\"]].apply(slope), so that the code reads the same in every version."
                    ),
                },
                {
                    "title": "The cost of a Python call per group",
                    "body": (
                        "Built-in aggregations such as sum or mean run in compiled loops that add each row into its group's slot. apply cannot: it builds a new DataFrame for every group and runs your Python function on it. With ten groups the overhead is invisible; with a hundred thousand customers it dominates the run time."
                        "\n\n"
                        "Many apply calls can be rewritten with grouped sums. The least-squares slope of y on x in each group is"
                        "\n\n"
                        "    b = (Σxy − Σx·Σy / n) / (Σx² − (Σx)² / n)"
                        "\n\n"
                        "so adding the columns xy and x² and taking five grouped sums gives every group's slope at once, in compiled code. Shares, deviations and ranks within groups are transformations, not applies, and conditional counts are grouped sums of a boolean column."
                        "\n\n"
                        "Keep apply for what has no such rewrite: a fit that needs an optimiser, a test that returns several statistics, a data-quality rule with branches. Even then, compute the inputs it needs with vectorised code first, so the function does as little as possible per group, and check the result on one group by hand."
                    ),
                },
                {
                    "title": "Making apply predictable",
                    "body": (
                        "Because pandas infers the output shape, the same apply can return differently shaped results on different data: a function that returns a scalar for most groups but a Series for an edge case gives a result nobody planned. A few rules keep apply honest:"
                        "\n\n"
                        "- return the same type for every group, preferably a float or a Series with fixed labels;\n"
                        "- select the columns the function uses before calling apply;\n"
                        "- state group_keys explicitly when the function returns row-aligned output, or better, use transform for that case;\n"
                        "- make the function free of side effects, so that calling it again gives the same result;\n"
                        "- decide what an empty or one-row group should produce: a slope needs two distinct x values, and np.polyfit on one point returns a meaningless or failing fit."
                        "\n\n"
                        "The from-scratch apply_groups in Step 4 of the build notebook makes the contract explicit by returning the key tuples and a plain list of results, leaving the shape to you. That is a useful mental model for pandas too: decide the output shape first, then write the function that produces it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a trend per store",
                "body": (
                    "Two stores record daily units over four days, numbered 0 to 3. Store A sells 10, 12, 15 and 17; store B sells 20, 19, 17 and 16. The question is each store's trend, the least-squares slope of units on the day number, which no built-in aggregation provides."
                    "\n\n"
                    "For store A the mean day is 1.5 and the mean of units is 13.5. The products of deviations are (−1.5)(−3.5) + (−0.5)(−1.5) + (0.5)(1.5) + (1.5)(3.5) = 12, and the squared day deviations add up to 2.25 + 0.25 + 0.25 + 2.25 = 5. The slope is 12 / 5 = 2.4 units per day. For store B the mean is 18, the products add up to −7 and the slope is −7 / 5 = −1.4."
                    "\n\n"
                    "With apply, the function receives one store's rows and returns np.polyfit(day, units, 1)[0]: 2.4 for A and −1.4 for B, as a Series with one value per store. The same numbers come from the grouped-sums formula: for A, Σxy = 0·10 + 1·12 + 2·15 + 3·17 = 93, Σx = 6, Σy = 54 and Σx² = 14, so b = (93 − 6·54/4) / (14 − 36/4) = 12 / 5 = 2.4, without calling Python once per store."
                ),
            },
            "code": {
                "title": "Three result shapes and a vectorised slope",
                "source": _CODE_APPLY,
                "explanation": (
                    "Three stores have true trends of 1.5, −0.8 and 0 units per day plus noise; apply estimates 1.861, −0.929 and −0.116 from ten days each, a Series of shape (3,). Returning a Series with labels low and high gives 6 values with 2 index levels; returning a row-aligned Series gives 30 values, again with 2 levels, because the store key is prepended. The slopes from five grouped sums equal the apply result."
                ),
            },
            "practice": [
                "Use apply_groups in Step 4 of the build notebook to compute each store's share of orders placed after 18:00, then compute the same numbers with a grouped mean of a boolean column and compare.",
                "Write a function that returns a Series with the group's own index, run it through groupby-apply with group_keys=True and group_keys=False, and describe both indexes.",
                "Time apply with np.polyfit against the grouped-sums slope on 2,000 groups of 50 rows, and check that the slopes agree to 1e-9.",
            ],
            "build_step": 4,
        },
        # ── 4 ────────────────────────────────────────────────────────────────
        {
            "title": "Transformations within groups",
            "definition": "groupby(...).transform returns a result aligned to the original row index, which makes it suitable for broadcasting a group-level value back to every row.",
            "application": "Dividing each customer's spend by that customer's total uses transform to compute a within-customer share without a separate merge.",
            "pitfall": "Using apply for a task that needs row-aligned output forces an extra join and risks dropping the index, while transform handles it directly.",
            "objectives": [
                "Compute within-group shares, deviations from the group mean, group sizes and ranks with transform, and state the shape of each result.",
                "Explain how a per-group result is broadcast back to rows with group ids, and why a row with a missing key must get NaN rather than per_group[-1].",
                "Use a transformation as a filter that keeps groups with at least k rows, and compare it with groupby().filter.",
            ],
            "sections": [
                {
                    "title": "Broadcasting a group value back to the rows",
                    "body": (
                        "A transformation answers a per-row question with group information: what share of its store's revenue does this order represent, how far is this rating from the store's mean. Mechanically it is an aggregation followed by a broadcast. With one group number per row (ids) and one result per group (per_group), the broadcast is a single indexing step,"
                        "\n\n"
                        "    result_i = per_group[ids_i]"
                        "\n\n"
                        "which keeps the original row order and index, so the result can be assigned as a new column or used in arithmetic with any other column of the frame."
                        "\n\n"
                        "The equivalent with an aggregation and a merge on the key needs a second table, a join and care that the join is many-to-one; the transform is shorter and cannot multiply rows."
                        "\n\n"
                        "Rows whose key is missing belong to no group, and pandas returns NaN for them. Your own implementation must do the same deliberately: in NumPy, per_group[-1] is not an error but the last group's value, so a row with id −1 would silently receive another group's total. Step 4 of the build notebook shows that exact failure on the web orders before fixing it."
                    ),
                },
                {
                    "title": "Typical within-group features",
                    "body": (
                        "Most within-group features combine a transformation with ordinary column arithmetic:"
                        "\n\n"
                        "- share of the group: x / Σ_g x, with transform(\"sum\");\n"
                        "- deviation from the group mean: x − x̄_g, with transform(\"mean\");\n"
                        "- standardised value: (x − x̄_g) / s_g, with the mean and transform(\"std\");\n"
                        "- group size on every row: transform(\"size\"), useful for filters and weights."
                        "\n\n"
                        "Some row-aligned operations are not broadcasts of one group value but depend on the order of rows within the group: cumsum, cumcount, rank, shift and diff. They also return one value per row, computed group by group, and they are the building blocks of features such as \"the customer's previous order\" or \"the running total so far\". Sort by time first when the order matters."
                        "\n\n"
                        "Two hazards deserve a check. A group whose sum is zero gives an infinite or NaN share, so test for it before dividing. And a group statistic that includes the row itself, used as a model feature for that row, leaks the target: a customer's mean spend computed over all orders tells the model about the order being predicted. Out-of-fold group statistics avoid that."
                    ),
                },
                {
                    "title": "Transform as a filter, and its rules",
                    "body": (
                        "Because a transformation is row-aligned, it makes a fast filter on group properties. Keeping only customers with at least three orders is"
                        "\n\n"
                        "    df[df.groupby(\"customer\")[\"spend\"].transform(\"size\") >= 3]"
                        "\n\n"
                        "which runs in compiled code and keeps the original rows and order. groupby().filter(lambda g: len(g) >= 3) gives the same rows but calls a Python function once per group, which is slower on many groups."
                        "\n\n"
                        "transform accepts a string name, which pandas maps to a compiled routine, or a function. A function must return either one value, which is broadcast, or a result as long as the group, which is aligned row by row; anything else raises an error. That restriction is a feature: transform cannot silently return a differently shaped table the way apply can."
                        "\n\n"
                        "When the same group statistic feeds several new columns, compute the grouped object once (g = df.groupby(\"customer\")[\"spend\"]) and call g.transform(\"sum\"), g.transform(\"mean\") and g.transform(\"size\") on it, so that the split happens only once."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: shares, sizes and ranks for two customers",
                "body": (
                    "Five orders come from two customers: C1 spent 25 and 75, C2 spent 10, 30 and 60. Both customers' totals happen to be 100."
                    "\n\n"
                    "transform(\"sum\") puts 100 on all five rows, so the shares are 25/100 = 0.25 and 0.75 for C1 and 0.10, 0.30 and 0.60 for C2; within each customer they add up to 1. transform(\"size\") gives 2, 3, 2, 3, 3 in row order, the number of orders of each row's customer. rank(ascending=False) within customers marks C1's order of 75 and C2's order of 60 as rank 1, and C2's order of 10 as rank 3."
                    "\n\n"
                    "The filter \"customers with at least three orders\" is the comparison transform(\"size\") >= 3, which is True on C2's three rows and False on C1's two, so it keeps 3 of the 5 rows without any merge."
                    "\n\n"
                    "Doing the same with an aggregation first gives a two-row table of totals (C1 100, C2 100) that has to be merged back on the customer key; the shares come out identical, but only after an extra table and a join that must be checked to be many-to-one."
                ),
            },
            "code": {
                "title": "Shares, deviations and order numbers without a merge",
                "source": _CODE_TRANSFORM,
                "explanation": (
                    "C1's orders of 30, 50 and 20 get shares 0.3, 0.5 and 0.2, and C2's orders of 40 and 60 get 0.4 and 0.6. The deviation from the customer mean is −3.33 for C1's first order (its mean is 33.33). The order with no customer gets NaN in every derived column. The aggregate-and-merge route gives the same shares, while apply returns 5 rows with 2 index levels instead of the 6 original rows."
                ),
            },
            "practice": [
                "In Step 4 of the build notebook, use transform to compute each order's units minus its store's mean units, and check that the values sum to zero within every store.",
                "Show what transform would return for the 18 web orders if per_group were indexed with ids directly, and explain the number they receive.",
                "Keep only the stores with at least 400 orders using a transform of size, then with groupby().filter, and confirm that both keep the same rows.",
            ],
            "build_step": 4,
        },
        # ── 5 ────────────────────────────────────────────────────────────────
        {
            "title": "Aggregation pipelines",
            "definition": "An aggregation pipeline applies several functions to selected columns and names the outputs in one groupby call.",
            "application": "Named aggregation with agg(revenue_sum=('revenue', 'sum'), orders=('order_id', 'nunique')) produces a clean report table in one pass.",
            "pitfall": "Reusing the same output name for two aggregations in a dictionary spec overwrites one silently, and aggregating a string column with sum concatenates text instead of counting.",
            "objectives": [
                "Write a named aggregation that reports sums, distinct counts, row counts and non-missing counts, and predict each value for a small table.",
                "State pandas' result for an empty or all-missing group under sum, mean, count, std and sum with min_count=1, as reduce_values in Step 3 of the build notebook implements it.",
                "Detect a silently overwritten output name and a concatenated text column in an aggregation report.",
            ],
            "sections": [
                {
                    "title": "Named aggregation, column by column",
                    "body": (
                        "Named aggregation pairs each output column with an input column and a reduction: agg(revenue=(\"revenue\", \"sum\"), orders=(\"order_id\", \"nunique\")). The result has one row per group, its columns in the order you named them, and its rows sorted by the group keys (sort=True is the default). as_index=False turns the keys into ordinary columns, which is convenient when the report is written to a file or merged later."
                        "\n\n"
                        "The reductions you name by string (\"sum\", \"mean\", \"nunique\") run in compiled code over all groups at once. A lambda or a custom function also works, but it is called once per group in Python, with the cost discussed in the lesson on apply."
                        "\n\n"
                        "Rows whose key is missing are left out by default (dropna=True), so the report's totals can be smaller than the table's. Pass dropna=False to keep them as a group of their own, or count them separately and say so in the report."
                        "\n\n"
                        "The aggregate function in Step 3 of the build notebook performs the split with one stable sort of the group numbers and then runs one reduction per group and output column; pandas' compiled reductions reach the same numbers by adding each row into its group's slot."
                    ),
                },
                {
                    "title": "What each reduction does with missing values",
                    "body": (
                        "The reductions skip missing values, but they report an empty selection differently, and the differences matter in every report:"
                        "\n\n"
                        "- size counts rows, missing values included;\n"
                        "- count counts non-missing values, so it is 0 for an all-missing group;\n"
                        "- sum adds the non-missing values and gives 0 for an all-missing group; sum(min_count=1) gives NaN instead;\n"
                        "- mean, min and max give NaN for an all-missing group;\n"
                        "- std is the sample standard deviation, NaN for fewer than two values;\n"
                        "- nunique counts distinct non-missing values; first returns the first non-missing value."
                        "\n\n"
                        "The sample standard deviation divides by n − 1:"
                        "\n\n"
                        "    s = √( Σ (x_i − x̄)² / (n − 1) )"
                        "\n\n"
                        "NumPy's np.std divides by n unless you pass ddof=1, so the two libraries disagree on the same numbers by a factor √(n / (n − 1)), which is 1.155 for n = 4."
                        "\n\n"
                        "A sum of 0 for a group with no data is the most dangerous of these defaults: a store that reported nothing looks like a store that sold nothing. Report count next to sum, or use min_count=1 when absence must stay visible."
                    ),
                },
                {
                    "title": "Choosing the right count",
                    "body": (
                        "A sales table usually has one row per order line, not per order. Three different counts answer three different questions:"
                        "\n\n"
                        "- size: how many lines;\n"
                        "- nunique of the order id: how many orders;\n"
                        "- count of a column: how many lines have that value filled in, such as a rating."
                        "\n\n"
                        "Averages inherit the choice of denominator. The mean of the revenue column is revenue per line; revenue per order is the sum of revenue divided by the number of distinct orders. Both are legitimate and they can differ widely, so a report should name which one it shows, and a KPI definition should state its denominator explicitly."
                        "\n\n"
                        "The same care applies to ratings. The mean rating is computed over the orders that have one; if only one order in five is rated, it says nothing about the other four. Reporting the count of ratings beside their mean makes that visible, and the store report in the build notebook does exactly this."
                    ),
                },
                {
                    "title": "Checks that catch silent errors",
                    "body": (
                        "Aggregation reports fail quietly, so a few checks belong in the code that builds them:"
                        "\n\n"
                        "- Output names: Python rejects agg(x=..., x=...) with a SyntaxError, but a dictionary spec that is built first and then unpacked into agg keeps only the last \"x\" without a word. Assert that the result has as many columns as you meant to create.\n"
                        "- Text columns: summing strings concatenates them (\"late\" + \"ok\" gives \"lateok\"), which pandas does without an error; aggregate text with count, nunique or first.\n"
                        "- Row counts: the number of groups should equal the number of distinct non-missing key combinations.\n"
                        "- Totals: the report's revenue should equal the table's revenue minus the rows with a missing key."
                        "\n\n"
                        "These checks are cheap compared with the cost of a wrong number in a monthly report, and they double as documentation of what the report is supposed to contain."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: lines, orders and ratings by region",
                "body": (
                    "A table has eight order lines in two regions. North has lines of 8, 4, 15 and 9 euros from orders 1, 1, 2 and 3, with ratings 5, 5, missing and 3. South has lines of 20, 6, 6 and 11 euros from orders 4, 5, 5 and 6, none of them rated."
                    "\n\n"
                    "The named aggregation gives North revenue 36, orders (nunique) 3, lines (size) 4, ratings (count) 3 and a mean rating of 13 / 3 = 4.33. South has revenue 43, also 3 orders and 4 lines, but 0 ratings: its mean rating is NaN while its rating sum is 0.0, and sum(min_count=1) turns that 0.0 into NaN."
                    "\n\n"
                    "The choice of denominator changes the story. The mean line is 9.00 euros in North and 10.75 in South, but revenue per order is 36 / 3 = 12.00 in North and 43 / 3 = 14.33 in South. Both regions have the same number of lines and orders here, so the ranking does not change, but a region with many single-line orders would look very different under the two definitions."
                    "\n\n"
                    "Notice also the two lines of order 1 in North, both rated 5: if ratings belong to orders, the line-level mean counts that rating twice."
                ),
            },
            "code": {
                "title": "A named-aggregation report and two silent failures",
                "source": _CODE_AGGREGATION,
                "explanation": (
                    "S1 has revenue 50.0 from 3 lines but only 2 distinct orders, and 1 rating with mean 4.0. S3 has no rating: count 0, mean NaN, sum 0.0. The dictionary with two \"revenue\" keys produces a single column holding the maximum, [30.0, 20.0, 14.0], not the sum. Summing the note column concatenates text: \"lateokok\" for S1."
                ),
            },
            "practice": [
                "Extend reduce_values in Step 3 of the build notebook with a \"median\" reduction and check aggregate with it against groupby().agg on the shop orders.",
                "Produce a per-store report with orders, lines, revenue per order and the share of orders with a rating, and reconcile its revenue total with the full table.",
                "Write a test that fails when an aggregation spec sums a text column or reuses an output name.",
            ],
            "build_step": 3,
        },
        # ── 6 ────────────────────────────────────────────────────────────────
        {
            "title": "Pivoting tables",
            "definition": "pivot reshapes long data into a matrix of index and column labels, while pivot_table also aggregates duplicate combinations.",
            "application": "A month-by-segment revenue matrix for a report is built with pivot_table and an explicit sum aggregation.",
            "pitfall": "pivot raises when an index-column pair repeats, and pivot_table silently averages duplicates unless the aggregation is stated explicitly.",
            "objectives": [
                "Predict whether pivot succeeds on a table, and find the repeated index-column pairs when it does not.",
                "Build a pivot_table with an explicit aggfunc, fill_value and margins, and check that its grand total matches the source data.",
                "Express pivot_table as aggregate followed by unstack, as Step 5 of the build notebook does, and explain where its missing cells come from.",
            ],
            "sections": [
                {
                    "title": "pivot is unstack; pivot_table is aggregate, then unstack",
                    "body": (
                        "pivot(index=\"month\", columns=\"segment\", values=\"revenue\") moves each value to the cell named by its (month, segment) pair: the distinct months become rows, the distinct segments columns, both sorted. It is unstack applied to the table indexed by the pair, so it needs every pair to be unique; two values for the same pair cannot share a cell, and pivot raises \"Index contains duplicate entries, cannot reshape\"."
                        "\n\n"
                        "pivot_table removes the restriction by aggregating first: it groups by the row and column keys, reduces each group with aggfunc, and unstacks the result. That is exactly aggregate followed by unstack in Step 5 of the build notebook."
                        "\n\n"
                        "Pairs that never occur become missing cells, not zeros. fill_value replaces them after the aggregation, so it never changes a real value. Several value columns or several aggfuncs produce a column MultiIndex, with the value or function name on the outer level."
                        "\n\n"
                        "When pivot fails, look at the duplicates before switching to pivot_table: df[df.duplicated([\"month\", \"segment\"], keep=False)] lists them. They may be legitimate (two invoices in the same month) or a data error (the same invoice loaded twice), and only the first case should be summed."
                    ),
                },
                {
                    "title": "Choosing the aggregation",
                    "body": (
                        "pivot_table's default aggfunc is the mean. For an additive measure such as revenue or units that is almost never the intended answer: two invoices of 100 and 140 in the same cell show 120 instead of 240, and the table still looks plausible. State aggfunc=\"sum\" for totals, \"count\" or \"size\" for frequencies (pd.crosstab is a shortcut for counts) and \"mean\" only when an average is what the cell should mean."
                        "\n\n"
                        "Ratios need extra thought. The average of per-order margins and the margin of total revenue are different numbers; a pivot of a precomputed ratio column with aggfunc=\"mean\" gives the first, while pivoting numerator and denominator with \"sum\" and dividing gives the second, which is usually what a business report means."
                        "\n\n"
                        "margins=True adds a total row and column, but they are computed from the source rows with the same aggfunc, not by adding the cells. With aggfunc=\"sum\" the two coincide; with \"mean\", the margin is the mean of all underlying rows, which is generally not the mean of the cells beside it."
                    ),
                },
                {
                    "title": "Long for computing, wide for reading",
                    "body": (
                        "A pivoted table is a presentation format. It is easy to read and to paste into a report, but most further computation is easier in long form: filtering by segment, joining a budget table, or plotting with facets all expect one row per (month, segment). A good habit is to keep the long table as the source of truth and pivot only at the end."
                        "\n\n"
                        "Wide tables also hide information. A cell does not say how many rows it summarises, so a value of 210 built from one invoice looks like a value built from fifty. Pivoting a count table next to the sum table, or adding margins with the count, restores that context."
                        "\n\n"
                        "Two details change the shape of the output. With categorical keys, pivot_table in pandas 3.0 shows only the observed categories (observed=True is the default); pass observed=False to keep a row for every category, for example every month of the year. And dropna=True, also the default, drops columns whose entries are all missing; pass dropna=False when an empty column is information rather than noise."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a quarter by segment",
                "body": (
                    "Six invoices cover April to June: Retail 200 in April, Online 50 in April, Retail 180 and Retail 60 in May, Online 70 in May, and Retail 210 in June. There is no Online invoice in June."
                    "\n\n"
                    "pivot fails at once, because (May, Retail) occurs twice. pivot_table with its default mean puts 120 in the May Retail cell, the average of 180 and 60, and NaN in June Online. Read as revenue, both numbers are wrong: May Retail took in 240, and June Online took in nothing."
                    "\n\n"
                    "With aggfunc=\"sum\" and fill_value=0 the table reads April 50 and 200, May 70 and 240, June 0 and 210. margins=True adds the totals: Online 120, Retail 650, and a grand total of 770, which equals the sum of the six invoices, as a correctness check should confirm."
                    "\n\n"
                    "The zero in June Online is a choice. If the online shop had not opened yet, NaN is the honest value; filling it with 0 would pull down any average computed from the table later. With the mean, for instance, Online's average invoice is 60 over the two real invoices, but 40 over three cells if the filled zero is counted."
                ),
            },
            "code": {
                "title": "pivot, pivot_table and margins",
                "source": _CODE_PIVOT,
                "explanation": (
                    "pivot raises \"Index contains duplicate entries, cannot reshape\" because (Jan, Retail) and (Feb, Online) each occur twice. The default pivot_table shows means: Jan Retail 120 from invoices of 100 and 140, Feb Online 60 from 90 and 30. With aggfunc=\"sum\" these cells become 240 and 120, and margins add totals of 200 for Online, 360 for Retail and 560 overall, equal to the sum of the six rows."
                ),
            },
            "practice": [
                "Use aggregate and unstack from Step 5 of the build notebook to build a store-by-product revenue table, then reproduce it with pd.pivot_table(..., aggfunc=\"sum\") and compare every cell.",
                "Find the repeated (month, segment) pairs in a table where pivot fails with duplicated(keep=False), and decide for each whether it should be summed or is a loading error.",
                "Add margins to a mean-aggregated pivot_table and show with numbers that the margin differs from the mean of the cells beside it.",
            ],
            "build_step": 5,
        },
        # ── 7 ────────────────────────────────────────────────────────────────
        {
            "title": "Reshaping between wide and long",
            "definition": "melt converts columns into key-value rows, and stack and unstack move data between index levels and columns.",
            "application": "Plotting libraries and groupby usually expect long data, so melt is used before faceting a wide monthly table.",
            "pitfall": "stack dropped missing values by default before pandas 3, so the same reshape can give different row counts across versions and make a complete table look sparse.",
            "objectives": [
                "Convert a wide table to long with melt and back with pivot, and predict the row count after each step.",
                "Explain how stack treats missing values in pandas 3.0 and in earlier versions, and state the resulting row counts.",
                "Write stack and unstack in Step 5 of the build notebook and verify the round trip on a table with a missing cell.",
            ],
            "sections": [
                {
                    "title": "One observation per row",
                    "body": (
                        "In a long table each row records one observation, here one store in one month with its units, and each variable has its own column. In a wide table the same numbers are spread over columns, one per month. Neither is wrong, but they suit different work:"
                        "\n\n"
                        "- long tables suit groupby, merges, filters and plots with facets, because every operation can refer to the month as a column;\n"
                        "- wide tables suit reading, printing and matrix arithmetic, such as subtracting a budget table from an actuals table cell by cell."
                        "\n\n"
                        "The row counts are predictable. A wide table with n rows and k value columns becomes a long table of n·k rows, each id value repeated k times, and the long table returns to the wide one when every (id, column) pair occurs once."
                        "\n\n"
                        "Data often arrive wide (a spreadsheet with a column per month) and leave wide (a report), while the analysis in between is long. Converting at the edges, and keeping the long form inside, avoids the column-name tricks that wide tables invite, such as selecting months with a pattern on column names."
                    ),
                },
                {
                    "title": "melt, stack and unstack",
                    "body": (
                        "The three functions do the same job on different parts of a DataFrame:"
                        "\n\n"
                        "- melt works on columns: id_vars stay as columns, value_vars become rows, and two new columns hold the former column name (var_name) and the value (value_name). The rows come out column by column: every store's January first, then every store's February.\n"
                        "- stack moves the column labels into the innermost level of the row index, reading the table row by row: S1's months first, then S2's.\n"
                        "- unstack does the reverse, moving the innermost index level (or the level you name) into the columns, with sorted labels and missing cells where a pair does not occur; fill_value fills them."
                        "\n\n"
                        "So wide.set_index(\"store\").stack() and wide.melt(id_vars=\"store\") hold the same observations in a different order and shape, and pivot(index=\"store\", columns=\"month\", values=\"units\") undoes the melt. unstack sorts its labels, so month names come back alphabetically; reorder the columns explicitly, or make the month an ordered categorical, when the order matters."
                        "\n\n"
                        "The functions stack and unstack in Step 5 of the build notebook implement the matrix side of this: unstack places values by (row, column) pair, stack reads them back row by row."
                    ),
                },
                {
                    "title": "Missing values and row counts across versions",
                    "body": (
                        "Whether reshaping keeps missing cells decides whether the row count is predictable, and here pandas changed. Before pandas 3.0, stack dropped missing values by default (dropna=True), so a wide table with one empty cell stacked to one row fewer than expected. pandas 3.0 uses a new implementation that keeps them: the stacked result has a row for every cell, and passing dropna at all raises an error saying that the argument must be left unspecified."
                        "\n\n"
                        "melt has always kept missing values, and unstack creates them for pairs that do not occur. A robust pipeline therefore does not rely on any default:"
                        "\n\n"
                        "1. reshape;\n"
                        "2. drop missing values explicitly with dropna() if they should go;\n"
                        "3. assert the expected row count, n·k or n·k minus the number of missing cells."
                        "\n\n"
                        "The difference matters downstream. A mean skips missing values, so keeping or dropping a missing cell leaves it unchanged, but filling the cell with 0 lowers it; and the number of rows per month, size, changes whenever a missing cell is dropped."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a missing month in the long form",
                "body": (
                    "Two stores report monthly units in a wide table: S1 sold 40, 44 and 39 in January, February and March; S2 sold 25 and 31 in January and March, and its February figure is missing."
                    "\n\n"
                    "melt(id_vars=\"store\", var_name=\"month\", value_name=\"units\") gives 2 · 3 = 6 rows, January for both stores first, with S2's February as NaN. dropna() leaves 5 rows. The mean over the present values is 179 / 5 = 35.8 units; if someone filled the gap with 0, the mean would fall to 179 / 6 = 29.83."
                    "\n\n"
                    "Now group the long table by month. January averages 32.5 over two stores, March 35.0 over two stores, and February 44.0 over a single store. February looks like the best month only because the weaker store's figure is missing: a count of stores per month next to the mean shows the problem at once."
                    "\n\n"
                    "Stacking the wide table in pandas 3.0 gives the same 6 observations with S2's February kept as NaN; an older pandas would have returned 5 rows by default, and a report built on that count would quietly describe a different table."
                ),
            },
            "code": {
                "title": "melt, pivot back, stack and unstack",
                "source": _CODE_RESHAPE,
                "explanation": (
                    "The wide table of shape (3, 4) melts to (9, 3): three stores times three months, January rows first. Pivoting back and reordering the months reproduces the wide table exactly. With pandas 3.0.5, stack() returns all 9 values including the 1 missing one, and dropna() leaves 8; an older pandas returns 8 from stack() directly. unstack(stack()) restores the (3, 3) shape."
                ),
            },
            "practice": [
                "Run stack in Step 5 of the build notebook with dropna=False and dropna=True on the store-by-weekday matrix and explain the difference of one row.",
                "Melt a wide store-by-month table with one missing cell, compute the monthly means with and without a count of stores, and write one sentence on which month looks best and why.",
                "Write melt, an exercise in the build notebook, and check against pd.melt that the rows come out column by column.",
            ],
            "build_step": 5,
        },
        # ── 8 ────────────────────────────────────────────────────────────────
        {
            "title": "Window operations",
            "definition": "rolling, expanding and exponentially weighted windows compute statistics over a moving or cumulative subset of ordered rows.",
            "application": "A seven-day rolling average smooths daily demand, and an expanding maximum tracks a customer's cumulative record high.",
            "pitfall": "An integer rolling window defaults min_periods to the window size, so the first rows are missing unless min_periods is set deliberately.",
            "objectives": [
                "Compute by hand a rolling mean with and without min_periods, an expanding maximum and an exponentially weighted mean for a short series, and match pandas.",
                "Implement a rolling mean in O(n) with a running total and a count that skip missing values, as rolling_mean does in Step 6 of the build notebook.",
                "Restart windows at group boundaries, and tell a window of rows from a window of time.",
            ],
            "sections": [
                {
                    "title": "Running totals: an O(n) window",
                    "body": (
                        "A rolling mean over w rows can be computed by summing each window afresh, which costs O(n·w). Keeping a running total costs O(n): when the window moves one row forward, add the value that enters and subtract the one that leaves,"
                        "\n\n"
                        "    S_i = S_{i−1} + x_i − x_{i−w}      mean_i = S_i / c_i"
                        "\n\n"
                        "where c_i counts the values present in the window. Missing values are skipped: they add nothing to S and nothing to c. The mean is reported only when c_i reaches min_periods; otherwise the result is NaN."
                        "\n\n"
                        "Expanding windows are the special case w = n: keep a running total, count, maximum or minimum since the first row. Rolling maxima and minima need a different structure, because a maximum cannot be \"subtracted\" when it leaves the window; a double-ended queue of candidate positions keeps the cost linear."
                        "\n\n"
                        "Running sums accumulate floating-point rounding over very long series, and subtracting a large value that leaves the window can cancel digits. For financial totals over millions of rows, recomputing the sum periodically or using compensated summation keeps the error small; for the series in this course the difference from a fresh sum is far below a cent."
                    ),
                },
                {
                    "title": "Alignment, centring and min_periods",
                    "body": (
                        "By default a window is trailing: the value at row i summarises rows i − w + 1 to i, so it uses only the past and the present. center=True places the window around the row instead, which smooths a chart more evenly but uses future rows. A centred average is fine for describing history and wrong as a feature for forecasting, where the future is not yet known."
                        "\n\n"
                        "min_periods decides when the first results appear. For a window given as a number of rows, its default equals the window, so a 7-row rolling mean starts with 6 missing values, and any missing value inside a window hides the result until it has left the window again. Setting min_periods=1 reports a mean as soon as one value is present, at the cost of early values based on fewer observations; a sensible middle ground is a threshold such as 5 of 7."
                        "\n\n"
                        "For windows given as a time span, such as rolling(\"7D\"), the default min_periods is 1, so the same code produces values from the first row. Either way, decide the threshold deliberately and say in the report how many observations the first values rest on."
                    ),
                },
                {
                    "title": "Exponential weighting",
                    "body": (
                        "An exponentially weighted mean uses every earlier value, with weights that shrink by a factor 1 − α per step back. With adjust=True pandas normalises the weights over the values seen so far,"
                        "\n\n"
                        "    x̄_t = Σ_{i=0..t} (1−α)^i · x_{t−i}  /  Σ_{i=0..t} (1−α)^i"
                        "\n\n"
                        "while adjust=False uses the recursion x̄_t = (1 − α)·x̄_{t−1} + α·x_t, starting from x̄_0 = x_0. The two agree after many rows but differ at the start, where the recursion gives the first value a weight that decays slowly."
                        "\n\n"
                        "α can be given directly or through span, half-life or centre of mass:"
                        "\n\n"
                        "    α = 2 / (span + 1)      α = 1 − exp(−ln 2 / halflife)      α = 1 / (1 + com)"
                        "\n\n"
                        "A larger α reacts faster and smooths less; roughly, the last 1/α values carry most of the weight. pandas lets the old weights decay at a missing value as well (ignore_na=False), so after a gap the next observation counts for relatively more."
                    ),
                },
                {
                    "title": "Windows within groups and over time",
                    "body": (
                        "A window over a table that mixes several series must restart at every series boundary. df.groupby(\"store\")[\"units\"].rolling(7).mean() does that: each store's window sees only its own rows. The result is indexed by the store and the original row label, so to add it as a column, drop the store level and sort by the original index, or compute it with group_rolling_mean as in Step 6 of the build notebook, which keeps the row order."
                        "\n\n"
                        "A window of rows is a window of time only if every period has exactly one row. When a store is closed for three days, a 7-row window on its daily rows spans ten calendar days. Two remedies exist:"
                        "\n\n"
                        "- resample to a complete grid first, so that a closed day is a row with zero sales, then use a row window;\n"
                        "- use a time-based window, rolling(\"7D\"), which covers the interval (t − 7 days, t] on a sorted DatetimeIndex, however many rows that is."
                        "\n\n"
                        "Both are shown in Step 7 of the build notebook, where the 7-row and the 7-day window on the same store give 143 and 81 units for the same date."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one week of demand",
                "body": (
                    "Daily demand over a week is 20, 26, 23, 29, 35, 18 and 24 units. With rolling(3).mean() the first two days have no full window, so they are NaN; day 3 gives (20 + 26 + 23) / 3 = 23, then 26, 29, 27.33 and 25.67. With min_periods=1 the first two days become 20 and (20 + 26) / 2 = 23, and the rest is unchanged."
                    "\n\n"
                    "The expanding maximum is 20, 26, 26, 29, 35, 35, 35: it can only rise, and it records the peak of 35 on day 5 for the rest of the week."
                    "\n\n"
                    "With α = 0.5 and adjust=True, the weights for day 3 are 1, 0.5 and 0.25 for days 3, 2 and 1, adding up to 1.75, so the mean is (23 + 0.5·26 + 0.25·20) / 1.75 = 41 / 1.75 = 23.43. The full sequence is 20, 24, 23.43, 26.4, 30.84, 24.32 and 24.16. With adjust=False the recursion gives 20, 23, 23, 26, 30.5, 24.25 and 24.125: the same shape, but a slower start, because day 1 keeps weight 0.5 after one step instead of 1/3."
                ),
            },
            "code": {
                "title": "Rolling, centred, expanding and exponentially weighted",
                "source": _CODE_WINDOWS,
                "explanation": (
                    "A single missing day, 6 March, blocks every 3-day window that contains it, so with the default min_periods only 3 of 8 rows get a mean; the first is 21.33 on 9 March. With min_periods=1 every row has a value, 12.0 on the first day. The centred window already uses the next day's 30.0 on 7 March. The expanding maximum reaches 30.0 on 8 March and stays there, and the exponentially weighted mean carries 14.0 across the missing day."
                ),
            },
            "practice": [
                "Feed rolling_mean from Step 6 of the build notebook a series of 20 values with one NaN in the middle and min_periods equal to the window of 5, and count how many results the single NaN removes.",
                "Compute a 7-day trailing and a 7-day centred rolling mean of one store's daily revenue, and explain which may be used as a feature for next-day forecasting.",
                "Convert span=10 into α and check that ewm(span=10).mean() and ewm(alpha=...).mean() give identical results on a random series.",
            ],
            "build_step": 6,
        },
        # ── 9 ────────────────────────────────────────────────────────────────
        {
            "title": "Categorical data type",
            "definition": "The categorical dtype stores repeated string values as integer codes plus a level table, optionally with an explicit order.",
            "application": "Low-cardinality columns such as country or plan tier save memory and preserve a defined display order in groupby and charts.",
            "pitfall": "Comparing a categorical column with a plain string that is not one of its categories produces all-False results rather than an error.",
            "objectives": [
                "Encode a column as codes and categories by hand, as encode does in Step 1 of the build notebook, and predict the code of a missing or unknown value.",
                "Estimate the memory of a text column and of its categorical version from the row count, the number of distinct values and the string sizes.",
                "Use ordered categories for comparisons and sorting, and choose observed=True or observed=False in a groupby on purpose.",
            ],
            "sections": [
                {
                    "title": "Codes and categories",
                    "body": (
                        "A categorical column is two arrays: the categories, each distinct value stored once, and the codes, one small integer per row giving the position of the row's value among the categories. A missing value has code −1. pandas stores the codes in the smallest signed integer type that can hold them, int8 for up to 126 categories in pandas 3.0."
                        "\n\n"
                        "When you convert with astype(\"category\"), the categories are the sorted distinct values. When you give them, with pd.CategoricalDtype([...]) or pd.Categorical(values, categories=[...]), their order is the order of the codes, and a value that is not among them becomes missing. In pandas 3.0 that last case triggers a warning that it will raise an error in a future version; until then, a typo such as \"Large\" against [\"small\", \"medium\", \"large\"] silently turns into NaN, so count the missing values before and after the conversion."
                        "\n\n"
                        "The categories can be changed without touching the rows: rename_categories relabels, add_categories and remove_categories edit the list, and set_categories replaces it. Concatenating two categorical columns with different categories does not merge the lists; the result falls back to a plain text dtype unless you first give both the same categories."
                    ),
                },
                {
                    "title": "Memory arithmetic",
                    "body": (
                        "A column of Python strings costs, per row, an 8-byte pointer plus the string object it points to. In CPython 3.12 a short ASCII string such as \"DE\" occupies 43 bytes, so each row costs about 51 bytes, and memory_usage(deep=True) counts every row's string. A categorical version of the same column costs one byte per row for int8 codes plus the categories, which are stored once."
                        "\n\n"
                        "For n rows, k categories and strings of s bytes the two estimates are roughly"
                        "\n\n"
                        "    text:        n · (8 + s)\n"
                        "    categorical: n · b + k · (8 + s)     (b = bytes per code, 1 for int8)"
                        "\n\n"
                        "so the saving is close to (8 + s) / b when k is small. For a column that is almost all distinct values, such as an order id or an email address, k approaches n and the categorical version is larger, not smaller."
                        "\n\n"
                        "In pandas 3.0, text columns use the new str dtype. The course environment does not have PyArrow installed, so str columns are stored as Python objects and cost the same as object columns; the categorical saving is the same for both."
                    ),
                },
                {
                    "title": "Order, comparisons and grouping",
                    "body": (
                        "An ordered categorical supports <, >, min, max and sorting in the order of its categories, not the alphabet: plans basic, standard, premium sort in that order, and plan >= \"standard\" selects the two upper tiers. An unordered categorical supports only == and !=; comparing it with < raises TypeError. Comparing an ordered categorical with < against a value that is not a category also raises TypeError, while == against such a value simply returns False everywhere."
                        "\n\n"
                        "In a groupby, observed decides which categories appear. observed=True, the default since pandas 3.0, shows only the categories present in the data; observed=False shows every category, with a count of 0 and a sum of 0 for the empty ones. A monthly report that must list all twelve months, or all plan tiers including one nobody bought, needs observed=False; a report over many categorical keys usually needs observed=True, because the full cross product of all categories can be enormous."
                        "\n\n"
                        "Sorting by an ordered categorical uses the codes, so it is also fast: an integer sort instead of a string comparison."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a million country codes",
                "body": (
                    "A table holds 1,000,000 orders with a country column drawn from five values: DE, FR, NL, BE and LU. Stored as Python strings it takes 51,000,132 bytes by memory_usage(deep=True): 8 bytes of pointer plus 43 bytes of string object per row, and 132 bytes of index."
                    "\n\n"
                    "As a categorical, the categories are the sorted values [BE, DE, FR, LU, NL] and the codes are int8: 1,000,000 bytes. With the categories and the index the column takes 1,000,387 bytes, 51 times less. The first three rows, LU, BE and NL, have codes 3, 0 and 4."
                    "\n\n"
                    "An ordered categorical of clothing sizes with categories [S, M, L] shows the other side. The values S, M, L, XL, M get codes 0, 1, 2, −1, 1: XL is not a category and becomes missing. The comparison size >= \"M\" gives False, True, True, False, True; the XL row is False not because XL is small, but because it is missing, which is exactly the kind of quiet error worth checking with a count of missing codes."
                ),
            },
            "code": {
                "title": "Memory, codes, comparisons and observed",
                "source": _CODE_CATEGORICAL,
                "explanation": (
                    "100,000 plan names take 5,509,842 bytes as Python strings and 100,407 bytes as an ordered categorical with int8 codes. Comparing with \"Premium\", a value that is not a category, matches 0 rows without an error, while \"premium\" matches 9,879. The ordered comparison >= \"standard\" selects 39,863 rows. Grouping a three-category column with observed=True reports basic 22 and premium 40; observed=False adds standard with 0."
                ),
            },
            "practice": [
                "Use encode from Step 1 of the build notebook with categories [\"small\", \"medium\", \"large\"] on a column containing \"Large\" and \"XL\", and count the rows that get code −1.",
                "Measure memory_usage(deep=True) of the shop's product column as text and as a categorical, then do the same for order_id converted to a categorical, and explain why the second conversion does not help.",
                "Group a categorical plan column with observed=True and observed=False, and write down which of two reports, a sales league table or a catalogue coverage check, needs which.",
            ],
            "build_step": 1,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Time-based operations",
            "definition": "Datetime conversions, timezone handling, resampling and date offsets let pandas aggregate and align observations on a defined time grid.",
            "application": "resample('MS').sum() converts transaction timestamps into monthly revenue, and tz_localize prevents daylight-saving collisions.",
            "pitfall": "Mixing timezone-aware and timezone-naive timestamps raises errors or shifts results, and dayfirst misparses ambiguous dates such as 03/04/2024.",
            "objectives": [
                "Parse dates with an explicit format, and state which calendar date 03/04/2024 becomes with month-first and with day-first parsing.",
                "Resample timestamps onto a regular grid with empty bins, compute bin starts from an origin as bin_start does in Step 7 of the build notebook, and explain why a mean over all days differs from a mean over days with sales.",
                "Localise naive timestamps to a time zone, handle nonexistent and ambiguous local times, and count the hours of a daylight-saving day.",
            ],
            "sections": [
                {
                    "title": "Parsing: make the format explicit",
                    "body": (
                        "pd.to_datetime guesses the format from the first value unless you give it one. A guess is fragile: 03/04/2024 is 4 March to an American reader and 3 April to a European one, and the first value of a column may not be ambiguous while later ones are. Pass format=\"%d/%m/%Y\" (or whatever the source uses) and every row is parsed the same way, faster, and an unexpected value fails loudly. dayfirst=True is only a hint for the guesser, not a guarantee."
                        "\n\n"
                        "errors=\"coerce\" turns unparseable values into NaT, the missing timestamp; count them afterwards, because a silently coerced column is a silently shortened analysis. Epoch numbers need unit=\"s\" or unit=\"ms\"."
                        "\n\n"
                        "Timestamps are integers underneath, counted from 1 January 1970 in a fixed unit. In pandas 3.0, parsing strings gives microsecond resolution (datetime64[us]) by default, while NumPy code often uses nanoseconds. Arithmetic between the two works, but converting to integers does not mean the same thing in both, so convert explicitly to one unit before any integer arithmetic, as the helper to_ns in the build notebook does."
                    ),
                },
                {
                    "title": "Resampling is binning on a grid",
                    "body": (
                        "resample assigns each timestamp to a bin of a regular grid and aggregates within bins. For a fixed width Δ and an origin o the bin start is"
                        "\n\n"
                        "    bin(t) = o + ⌊(t − o) / Δ⌋ · Δ"
                        "\n\n"
                        "For fixed widths pandas uses origin=\"start_day\", midnight of the first day in the data, so 7-day bins start on the weekday of the first observation, not on a Monday. Calendar frequencies follow the calendar instead: \"MS\" bins months by their first day, \"ME\" labels them by their last day, and \"W\" bins weeks ending on Sunday. Those end-anchored frequencies label each bin by its last day, which is why a Wednesday in January appears under the label of the following Sunday."
                        "\n\n"
                        "Unlike a groupby on floored timestamps, resample returns every bin from the first to the last, including empty ones: sum and count give 0 there, mean gives NaN. That is what makes \"mean daily revenue\" mean revenue per calendar day rather than per day with sales, and what makes a rolling window of 7 rows equal 7 days."
                    ),
                },
                {
                    "title": "Time zones and daylight saving",
                    "body": (
                        "A naive timestamp has no time zone: it is a wall-clock reading. tz_localize attaches a zone to such readings; tz_convert re-expresses an absolute instant in another zone. Comparing a naive with an aware timestamp raises TypeError, and mixing them in one column is one of the commonest sources of shifted results."
                        "\n\n"
                        "Daylight saving creates two kinds of awkward wall-clock times. In Europe/Berlin, clocks jumped from 02:00 to 03:00 on 31 March 2024, so 02:30 that day never existed; tz_localize raises an error unless you pass nonexistent=\"shift_forward\" (or another policy). On 27 October 2024 clocks went back from 03:00 to 02:00, so 02:30 happened twice; ambiguous=\"infer\" resolves a sorted sequence, and an explicit array of booleans resolves anything."
                        "\n\n"
                        "Two consequences reach every report. A local calendar day can have 23 or 25 hours, so hourly counts per day are not always 24. And adding pd.Timedelta(days=1) adds exactly 24 hours, while pd.DateOffset(days=1) keeps the wall-clock time: across the March change they land an hour apart. The safe convention is to store instants in UTC and convert to local time only to bin by local day or to display."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: empty days and a short day",
                "body": (
                    "Five sales are recorded in early May: 120 and 80 euros on 1 May, 95 on 2 May, nothing on 3 May, 60 on 4 May and 150 on 5 May. resample(\"D\").sum() returns five days, 200, 95, 0, 60 and 150, with a mean of 505 / 5 = 101.0 euros per day. A groupby on the floored date returns only the four days with sales and a mean of 505 / 4 = 126.25. The second number answers \"revenue per trading day\", the first \"revenue per calendar day\"; a report must say which."
                    "\n\n"
                    "Now take hourly readings from 30 March to 1 April 2024, created with a Europe/Berlin time zone. Resampled to local days, the counts are 24, 23 and 24: 31 March lost its 02:00 hour. Converted to UTC first, the same readings fall into four UTC days with 1, 24, 24 and 22 readings, because the local days start at 23:00 or 22:00 UTC. Neither count is wrong; they describe different days, and the choice of time zone for binning must match the question."
                ),
            },
            "code": {
                "title": "Explicit formats, empty bins and a nonexistent time",
                "source": _CODE_TIME,
                "explanation": (
                    "Read month-first, 03/04/2024 is 4 March 2024; read day-first, it is 3 April. Four sales over four calendar days resample to 4 daily bins with a mean of 25.0, because 5 March is an empty day with 0; grouping by the floored day finds 3 days and a mean of 33.33. 02:30 on 31 March 2024 does not exist in Berlin, so tz_localize raises ValueError; shift_forward moves it to 03:00+02:00, and 01:30 to 03:30 is 1.0 hour of real time."
                ),
            },
            "practice": [
                "Use bin_start from Step 7 of the build notebook with 7-day bins on the shop orders, compute the same bins counted from 1 January 1970, and name the weekday on which each grid starts.",
                "Resample one store's revenue to days with resample and with a groupby on the floored day, and report how the mean daily revenue changes and why.",
                "Localise hourly timestamps covering 27 October 2024 to Europe/Berlin with ambiguous=\"infer\", and count the readings of each local day.",
            ],
            "build_step": 7,
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "Merging strategies",
            "definition": "A merge combines rows from two tables on shared keys using inner, left, right, outer or cross semantics, with validation options for key relationships.",
            "application": "Enriching transactions with a customer dimension uses a left join plus validate='many_to_one' to prove each transaction matches at most one customer.",
            "pitfall": "Duplicate keys on the right table multiply rows without warning, inflating totals unless validate or a deduplication step catches it.",
            "objectives": [
                "Compute the row count of an inner and a left join from the key counts on both sides, Σ L(k)·R(k), before running it.",
                "Validate key relationships with validate= and indicator=True, and diagnose a join that inflated a total.",
                "Attach the most recent earlier record with merge_asof, including by, tolerance and exact-match options, as asof_lookup does in Step 8 of the build notebook.",
            ],
            "sections": [
                {
                    "title": "Row counts follow from key counts",
                    "body": (
                        "For every key value k, a join pairs each of the L(k) left rows with each of the R(k) right rows. The inner join therefore has"
                        "\n\n"
                        "    rows = Σ_k L(k) · R(k)"
                        "\n\n"
                        "rows; a left join adds one row for each left row whose key has no match, a right join the reverse, an outer join both, and a cross join has L · R rows for tables of L and R rows."
                        "\n\n"
                        "The formula explains the common failure. Enriching transactions with a customer table should be many-to-one: R(k) ≤ 1 for every customer, so the left join keeps exactly the transactions' row count. A single duplicated customer row makes R(k) = 2 for that customer, every one of their transactions appears twice, and every total computed after the join grows by their amount. No error is raised, because a many-to-many join is perfectly legal."
                        "\n\n"
                        "Keys also have to compare equal. pandas refuses to merge an integer key with a text key (\"You are trying to merge on int64 and str columns\"), but text keys with trailing spaces or different case simply fail to match. Unlike SQL, pandas also matches a missing key on the left with a missing key on the right, which can join unrelated rows."
                    ),
                },
                {
                    "title": "Validating and auditing a join",
                    "body": (
                        "Three tools turn a silent join into a checked one:"
                        "\n\n"
                        "- validate=\"one_to_one\", \"one_to_many\", \"many_to_one\" or \"many_to_many\" checks the key uniqueness the relationship requires before joining, and raises MergeError (\"Merge keys are not unique in right dataset; not a many-to-one merge\") if it does not hold;\n"
                        "- indicator=True adds a _merge column with both, left_only or right_only for every row, so unmatched keys can be counted and inspected;\n"
                        "- row-count and total assertions after the join: a many-to-one left join must return as many rows as the left table, and the sum of an amount column must not change."
                        "\n\n"
                        "Run the checks on the key columns themselves when the tables are large: counting key occurrences on each side gives the relationship and the result size before any row is copied, which is what merge_relationship does in Step 8 of the build notebook."
                        "\n\n"
                        "When validation fails, decide what the duplicates mean before removing them. Two rows for one customer may be a history (an old and a new segment), in which case the join needs a date condition rather than drop_duplicates."
                    ),
                },
                {
                    "title": "Joining on time: as-of logic",
                    "body": (
                        "Many joins are not on equality but on \"the latest record at or before this moment\": the price in force when an order was placed, the last quote before a trade, the calibration valid when a sensor reading was taken. An exact merge on timestamps almost never matches, because the two tables are not stamped at the same instants."
                        "\n\n"
                        "pd.merge_asof(left, right, on=\"time\", by=\"product\") does this. Both tables must be sorted by the on column. For each left row it finds, among the right rows with the same by key, the last one whose time is at or before the left time. Because both sides are sorted, the match can come from a binary search per left row, O(log m) for m right rows, as in asof_lookup of the build notebook, or from one forward pass over both tables. Options refine the match:"
                        "\n\n"
                        "- direction=\"forward\" takes the first later record and \"nearest\" the closest one;\n"
                        "- tolerance rejects matches older than a given gap, leaving NaN;\n"
                        "- allow_exact_matches=False requires a strictly earlier record."
                        "\n\n"
                        "Choose the direction with the information flow in mind: a forward match uses a record that did not yet exist at the left row's time, which leaks the future into any model or report built on it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a duplicated customer",
                "body": (
                    "Six transactions total 360 euros: customer A has three (100, 50 and 30), B two (80 and 40) and C one (60). The customer table lists A once, B twice (once as retail, once as business, after a reclassification) and D, who has no transactions."
                    "\n\n"
                    "Before joining, count the keys. The inner join has L(A)·R(A) + L(B)·R(B) = 3·1 + 2·2 = 7 rows, not 5, and the left join adds C's unmatched row for 8. The indicator column confirms it: 7 rows both, 1 left_only."
                    "\n\n"
                    "The total of the amount column after the left join is 480 euros instead of 360, because B's 120 euros appear twice. A segment report built on it shows retail 300 and business 120, a total of 420 for the 300 euros that A and B actually spent; C's 60 euros, with no segment, are left out of the report altogether."
                    "\n\n"
                    "validate=\"many_to_one\" would have raised MergeError before any of this happened, and the right fix is not to drop one of B's rows at random but to keep the classification valid at each transaction's date."
                ),
            },
            "code": {
                "title": "Inflated totals, validation, missing keys and an as-of join",
                "source": _CODE_MERGING,
                "explanation": (
                    "Customer C2 appears twice in each table, so the left join grows from 5 to 7 rows and the total from 150 to 200; the indicator reports 6 rows both and 1 left_only (C4). validate=\"many_to_one\" raises MergeError instead. Two missing keys match each other, joining x = 2 to y = 20. The as-of join gives the trades at 09:04, 09:05 and 09:30 the bids 99.0, 99.5 and 98.8; with a 10-minute tolerance the 09:30 trade gets NaN."
                ),
            },
            "practice": [
                "Use merge_relationship from Step 8 of the build notebook on the shop orders and a store table with one store listed twice, and predict the inner row count before running pandas.",
                "Join the shop orders to the price list with an exact merge on product and time, then with merge_asof, and count the orders that receive a price in each case.",
                "Run merge_asof with direction=\"forward\" on the price list and explain, with one order as an example, why the resulting revenue would be wrong for a report.",
            ],
            "build_step": 8,
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "Performance and memory",
            "definition": "Pandas performance depends on dtypes, copies, row-wise Python calls and memory layout more than on the number of lines of code.",
            "application": "Converting object strings to category, downcasting floats and reading only needed columns can cut a large table's memory use severalfold.",
            "pitfall": "Iterating with iterrows creates a Series per row and is dramatically slower than column arithmetic or itertuples.",
            "objectives": [
                "Estimate a table's memory from its dtypes and row count, and confirm the estimate with memory_usage(deep=True).",
                "Reduce memory with categoricals, downcast integers and float32 where precision allows, and quantify the rounding error introduced.",
                "Rank iterrows, itertuples, apply and vectorised column arithmetic by speed, and explain why the Python loops of the build notebook lose to pandas at scale.",
            ],
            "sections": [
                {
                    "title": "Where the bytes go",
                    "body": (
                        "A column's memory is its row count times the bytes per value of its dtype:"
                        "\n\n"
                        "- int64, float64 and datetime64: 8 bytes;\n"
                        "- float32 and int32: 4 bytes; int16: 2; int8, uint8 and bool: 1;\n"
                        "- object and Python-backed text: an 8-byte pointer plus a Python object per row, often 40 to 60 bytes for short strings;\n"
                        "- category: the code size (usually 1 byte) plus the categories, stored once."
                        "\n\n"
                        "memory_usage() counts only the pointers of object columns; memory_usage(deep=True) also counts the objects, which is the number to trust. For a million rows, one float64 column is 8 MB and one short-string column about 50 MB, so text columns usually dominate."
                        "\n\n"
                        "The cheapest saving happens before the data are in memory: read only the columns you need (usecols), give dtypes at read time so that pandas never builds the large version, and parse low-cardinality text straight into categories. A table that does not fit in memory at all needs chunked reading or a different tool, not a smaller dtype."
                    ),
                },
                {
                    "title": "Downcasting without losing the answer",
                    "body": (
                        "Smaller numeric types cost precision or range, and both losses are silent."
                        "\n\n"
                        "float32 keeps a 24-bit significand, so rounding a float64 value to float32 changes it by at most"
                        "\n\n"
                        "    |x − fl32(x)| / |x| ≤ 2^−24 ≈ 5.96 × 10^−8"
                        "\n\n"
                        "which is far below the precision of most measurements. Sums are different: adding millions of float32 values accumulates rounding, so store in float32 if you must, but aggregate in float64, and never store money that must reconcile to the cent in float32."
                        "\n\n"
                        "Integer downcasting with pd.to_numeric(..., downcast=\"integer\") picks the smallest type that holds the current values. It does not protect later arithmetic: an int8 column holding 100 and 120 plus 100 gives −56 and −36, because NumPy integer arithmetic wraps around without an error. Downcast at the end of a pipeline, for storage, or check the range after every operation."
                        "\n\n"
                        "Categoricals are the largest saving for repeated text and lose nothing, provided every value is among the categories."
                    ),
                },
                {
                    "title": "Loops, apply and vectorisation",
                    "body": (
                        "Speed in pandas comes from doing the work in compiled loops over whole columns. The usual ways of touching rows, from slowest to fastest:"
                        "\n\n"
                        "1. iterrows builds a new Series for every row; it is the slowest, and it also changes types, because a row of an integer and a float column becomes a Series of floats;\n"
                        "2. apply(axis=1) calls a Python function per row on a similar Series;\n"
                        "3. itertuples yields light named tuples and is much faster than iterrows, but still runs Python per row;\n"
                        "4. vectorised column arithmetic, grouped string reductions and NumPy functions run in compiled code, typically orders of magnitude faster than any per-row Python."
                        "\n\n"
                        "The build notebook of this course is deliberately written in the slow style: reduce_values, apply_groups and asof_lookup loop in Python so that every step is visible, and on 2,349 orders they finish in milliseconds. With a hundred thousand orders the same report already takes several times as long as pandas, and the gap is the per-row Python work, which is the point: build the algorithm to understand it, then use the compiled version."
                        "\n\n"
                        "Measure before optimising, with time.perf_counter or %timeit, on realistic data sizes: the slow part is rarely where one expects."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: shrinking a million-row table",
                "body": (
                    "A table of 1,000,000 orders has three columns: amount (float64), quantity (int64, values 1 to 19) and country (Python strings, four values). memory_usage(deep=True) reports 8,000,000 bytes for amount, 8,000,000 for quantity and 51,000,000 for country, 67,000,132 bytes with the index."
                    "\n\n"
                    "Converting amount to float32 halves it to 4,000,000 bytes. The largest relative rounding error is 5.96 × 10^−8, at the theoretical limit of 2^−24, and the total of all amounts, about 60.0 million euros, changes by 0.0008 euros. Downcasting quantity gives int8, 1,000,000 bytes, since all values are below 128. The country column becomes a categorical of 1,000,204 bytes."
                    "\n\n"
                    "The table now needs 6,000,336 bytes, 11.2 times less than before, and every analysis that groups by country, sums amounts in float64 or counts quantities gives the same answer. The one risk is arithmetic on quantity: adding a value that pushes it past 127 would wrap around, so convert it back to a wider type before computing with it."
                ),
            },
            "code": {
                "title": "Memory before and after, and iterrows against a vectorised sum",
                "source": _CODE_PERFORMANCE,
                "explanation": (
                    "Converting country to a categorical, amount to float32 and quantity to the smallest integer type shrinks 200,000 rows from 13.4 MB to 1.2 MB, 11.2 times smaller, with quantity now int8. The largest float32 rounding error on these amounts is about 1.5e-05 euros. The iterrows loop and the vectorised product give the same total, and the vectorised version is at least 50 times faster; the exact ratio depends on the computer, so the snippet prints only the comparison."
                ),
            },
            "practice": [
                "Measure memory_usage(deep=True) of the build notebook's ORDERS as a DataFrame, convert store and product to categoricals, and report the saving in bytes and as a ratio.",
                "Add 100 to an int8 column holding 100 and 120 and explain the result; then show how to detect the overflow before it happens.",
                "Time iterrows, itertuples and a vectorised expression for the revenue of the shop orders, and report the ratios rather than the raw times.",
            ],
            "build_step": 1,
        },
    ],
    "references": [
        {"title": "pandas GroupBy user guide", "url": "https://pandas.pydata.org/docs/user_guide/groupby.html"},
        {"title": "pandas reshaping and pivot user guide", "url": "https://pandas.pydata.org/docs/user_guide/reshaping.html"},
        {"title": "pandas window operations user guide", "url": "https://pandas.pydata.org/docs/user_guide/window.html"},
        {"title": "pandas merge, join and concatenate user guide", "url": "https://pandas.pydata.org/docs/user_guide/merging.html"},
    ],
    "capstone": None,
    "notebook_title": "Advanced pandas transformations",
    "from_scratch": {
        "title": "Build a split-apply-combine and window engine",
        "summary": (
            "You build, with NumPy and plain Python, the algorithms behind the pandas operations of this course: integer codes and categories, group numbers for tuple keys and partial-key lookup in a sorted MultiIndex, named aggregation with pandas' missing-value rules, transformations and apply, unstack and stack, rolling, expanding and exponentially weighted windows also within groups, time bins with empty bins kept, time-based windows, key-relationship checks for joins and an as-of join. Every function is checked against pandas, and at the end your engine produces a complete store report that is compared number by number with the pandas version."
            "\n\n"
            "Writing these pieces yourself shows why pandas behaves as it does: why a MultiIndex must be sorted before you slice it, why an empty sum is 0 but an empty mean is NaN, why a row with a missing key can receive another group's total, why a 7-row window is not a 7-day window, and why a duplicated key inflates totals. You need NumPy, the Fundamental pandas course and the lessons of this course."
        ),
        "notebook": {
            "path": "advanced-pandas/build_from_scratch.ipynb",
            "title": "Build it from scratch: a split-apply-combine and window engine",
            "description": "A guided notebook in eight steps with 19 functions to write, each checked against a hidden reference and then against pandas, plus three exercises: codes and categories, tuple group keys and MultiIndex lookup, named aggregation, transform and apply, unstack and stack, row and grouped windows, time bins and time windows, validated joins and as-of lookups, ending with a full store report compared with pandas on four simulated shops.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Codes and categories",
                "goal": "Represent a column as integer codes plus a list of categories, with -1 for missing or unknown values, and turn codes into one-hot indicators: the representation behind factorize, the categorical dtype and get_dummies.",
                "you_write": [
                    "encode(values, categories=None)",
                    "one_hot(codes, n_categories)",
                ],
                "check": "The store column's codes agree with pandas' Categorical, with -1 for the 18 web orders, and the product column shrinks from 128,858 bytes as Python strings to 2,811 bytes as a categorical, 46 times smaller.",
            },
            {
                "title": "Tuple keys and a sorted MultiIndex",
                "goal": "Combine the codes of several key columns in a mixed radix into one group number per row, recover the sorted key tuples, and find all keys that start with a prefix by binary search.",
                "you_write": [
                    "group_ids(table, keys)",
                    "key_range(sorted_keys, prefix)",
                ],
                "check": "Store and product give 36 groups whose numbers agree with ngroup(), 18 rows without a store are left out, and store S3 occupies positions 12 to 17 of the sorted keys, the slice(12, 18) that pandas' get_loc returns.",
            },
            {
                "title": "Named aggregation",
                "goal": "Reduce each group's values with pandas' rules for missing values (size, count, sum, mean, min, max, std, nunique, first) and assemble one row per group from a named specification.",
                "you_write": [
                    "reduce_values(values, how)",
                    "aggregate(table, keys, spec)",
                ],
                "check": "An all-missing group sums to 0.0 but has a NaN mean, and store S1's 576 orders carry only 109 ratings with a mean of 2.835, every column agreeing with groupby().agg(**spec).",
            },
            {
                "title": "Transform and apply",
                "goal": "Broadcast a group's aggregate back to its rows without touching rows that have no group, and call an arbitrary function on each group's sub-table.",
                "you_write": [
                    "transform(table, keys, column, how)",
                    "apply_groups(table, keys, func)",
                ],
                "check": "Each order's share of its store's units agrees with pandas and adds up to 1 per store, careless indexing with -1 would give a web order S6's total of 1,165 units, and the per-store trend in daily units runs from -0.307 (S2) to 0.548 (S1) units per day per day, as with groupby().apply.",
            },
            {
                "title": "Unstack and stack",
                "goal": "Move values keyed by (row, column) pairs into a matrix and back, refuse duplicate pairs as pivot does, and control whether missing cells are kept.",
                "you_write": [
                    "unstack(key_pairs, values, fill_value=np.nan)",
                    "stack(row_labels, col_labels, matrix, dropna=False)",
                ],
                "check": "aggregate followed by unstack reproduces pd.pivot_table's 6-by-6 store-by-product table; the store-by-weekday matrix has 42 cells with 1 missing, and stack keeps 42 cells, as pandas 3.0.5's stack does, or 41 with dropna=True.",
            },
            {
                "title": "Rolling, expanding and exponentially weighted windows",
                "goal": "Compute rolling means in O(n) with a running total and count that skip missing values, expanding maxima, exponentially weighted means with and without adjustment, and rolling means that restart in every group.",
                "you_write": [
                    "rolling_mean(values, window, min_periods=None)",
                    "expanding_max(values)",
                    "ewm_mean(values, alpha, adjust=True)",
                    "group_rolling_mean(ids, values, window, min_periods=None)",
                ],
                "check": "[1, 2, 3, 4, 5] with a window of 3 gives [NaN, NaN, 2, 3, 4], the weighted mean of [1, 2, 3] with alpha 0.5 is [1, 1.6667, 2.4286], and on store S1's 576 orders all window functions agree with pandas; the per-store 10-order mean has values on 2,277 rows.",
            },
            {
                "title": "Time bins and time windows",
                "goal": "Floor timestamps onto a grid that starts at midnight of the first day, resample with empty bins kept, and sum over a time window (t - w, t] with two pointers.",
                "you_write": [
                    "bin_start(times, freq)",
                    "resample(times, values, freq, how=\"sum\")",
                    "rolling_time_sum(times, values, window)",
                ],
                "check": "A week counted from the first day of the data starts on Wednesday 6 March, one counted from 1970 on Thursday 29 February; store S4 gets 28 daily bins with 3 zero days instead of 25 grouped days, and on 18 March a 7-row window holds 143 units against 81 in the true last seven days.",
            },
            {
                "title": "Validated merges and as-of joins",
                "goal": "Classify a join's key relationship and predict its row count from the key counts before running it, and attach to each order the last price at or before its time with an as-of lookup.",
                "you_write": [
                    "merge_relationship(left_keys, right_keys)",
                    "asof_lookup(left_on, right_on, right_values, left_by=None, right_by=None, tolerance=None, allow_exact_matches=True)",
                ],
                "check": "Orders to stores is many-to-one with 2,331 inner rows and 18 unmatched orders; listing S3 twice makes it many-to-many with 2,741 rows, which pandas' validate rejects; asof_lookup prices all 2,349 orders exactly as merge_asof does, while an exact-time merge prices none.",
            },
        ],
        "outcome": "Your engine reproduces a complete store report computed with pandas, the summary by region and store, daily revenue with empty days, 7-day rolling means and a weekly pivot: the largest difference over every number of the report is 9.1e-13 on the main shop and at most 9.1e-13 on three fresh simulated shops.",
    },
}
