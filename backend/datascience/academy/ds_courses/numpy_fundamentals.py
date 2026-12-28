"""Course 6: NumPy Fundamentals.

Every lesson uses the detailed format described in ``datascience.academy.ml_courses``.
The code snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic. The "Build it from scratch" project is
``notebooks/numpy-fundamentals/build_from_scratch.ipynb``.
"""

from __future__ import annotations

_CODE_DTYPES = '''import numpy as np

x = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
print("shape", x.shape, "strides", x.strides, "nbytes", x.nbytes)
index = (1, 2, 3)
position = sum(i * s for i, s in zip(index, x.strides))
print(f"element {index} starts {position} bytes in, element number {position // x.itemsize}: value {x[index]}")

for dtype in (np.int8, np.int32, np.float32, np.float64):
    print(f"{np.dtype(dtype).name:8s} 1,000,000 values take {np.zeros(1_000_000, dtype=dtype).nbytes:>9,d} bytes")

prices = np.array([3, 5, 8], dtype=np.int64)
prices[:] = prices / 2                     # written back into an integer array
print("halved in place:", prices.tolist())
counts = np.array([100, 127], dtype=np.int8)
print("int8 + 1:", (counts + np.int8(1)).tolist())
big = np.array([16_777_217], dtype=np.int64)
print("16,777,217 as float32:", int(big.astype(np.float32)[0]), "| as float64:", int(big.astype(np.float64)[0]))
print("np.array([1, 2.5]).dtype:", np.array([1, 2.5]).dtype, "| np.array([1, 2]).dtype:", np.array([1, 2], dtype=np.int64).dtype)
'''

_CODE_RESHAPE = '''import numpy as np

monthly = np.arange(1.0, 13.0) * 10          # sales for months 1-12
quarters = monthly.reshape(4, -1)            # rows: quarters, columns: month within the quarter
print("quarters shape", quarters.shape, "totals", quarters.sum(axis=1).tolist())
print("shares memory with monthly:", np.shares_memory(monthly, quarters))

wrong = monthly.reshape(3, 4)                # 3 rows of 4 months: not quarters
print("reshape(3, 4) rows:", wrong.sum(axis=1).tolist())
by_month = quarters.T                        # (3, 4): month within quarter x quarter
print("transpose: first row", by_month[0].tolist(), "contiguous:", by_month.flags.c_contiguous)
print("ravel of the transpose:", by_month.ravel()[:6].tolist(), "... shares memory:", np.shares_memory(by_month.ravel(), monthly))

feature = np.array([1.5, 2.0, 3.5])
for name, column in [("reshape(-1, 1)", feature.reshape(-1, 1)), ("[:, None]", feature[:, None])]:
    print(f"{name:15s} shape {column.shape} view: {np.shares_memory(column, feature)}")
try:
    monthly.reshape(5, -1)
except ValueError as error:
    print("reshape(5, -1):", error)
'''

_CODE_INDEXING = '''import numpy as np

x = np.arange(24.0).reshape(4, 6)
view = x[1::2, ::3]                       # rows 1 and 3, columns 0 and 3
print("view", view.tolist(), "strides", view.strides, "shares memory:", np.shares_memory(view, x))
view[0, 0] = -1.0
print("x[1, 0] after writing through the view:", x[1, 0])

picked = x[[0, 0, 2]]                     # fancy indexing: rows 0, 0 and 2
print("fancy result shape", picked.shape, "shares memory:", np.shares_memory(picked, x))

y = np.zeros((3, 4))
y[[0, 2]][:, 1] = 5.0                     # chained: writes into a temporary copy
print("chained assignment, column 1:", y[:, 1].tolist())
y[[0, 2], 1] = 5.0                        # one indexing operation: writes into y
print("single assignment,  column 1:", y[:, 1].tolist())

counts = np.zeros(3)
counts[[0, 0, 2]] += 1                    # the repeated index 0 is incremented once
print("counts[[0, 0, 2]] += 1  ->", counts.tolist())
counts = np.zeros(3)
np.add.at(counts, [0, 0, 2], 1)           # unbuffered: every occurrence counts
print("np.add.at(counts, ...)   ->", counts.tolist())
'''

_CODE_BROADCAST = '''import numpy as np

scores = np.array([[62.0, 75.0, 81.0, 70.0],     # rows: 3 students
                   [55.0, 68.0, 90.0, 77.0],     # columns: 4 tests
                   [71.0, 80.0, 85.0, 64.0]])
test_means = scores.mean(axis=0)                 # shape (4,)
student_means = scores.mean(axis=1)              # shape (3,)
print("test means", np.round(test_means, 2).tolist(), "student means", np.round(student_means, 2).tolist())
print("scores - test_means, row 0:", np.round((scores - test_means)[0], 2).tolist())
try:
    scores - student_means                       # (3, 4) with (3,): trailing 4 vs 3
except ValueError as error:
    print("scores - student_means:", error)
centred = scores - student_means[:, None]        # (3, 4) with (3, 1)
print("scores - student_means[:, None], row 0:", np.round(centred[0], 2).tolist())

square = scores[:, :3]                           # a 3 x 3 table hides the mistake
rows = square.mean(axis=1)
print("square - rows, row 0 (wrong):", np.round((square - rows)[0], 2).tolist())
print("square - rows[:, None], row 0:", np.round((square - rows[:, None])[0], 2).tolist())
for a, b in [((8, 1, 6, 1), (7, 1, 5)), ((3,), (3, 1)), ((2, 3), ())]:
    print(a, "with", b, "->", np.broadcast_shapes(a, b))
print("strides of a (3,) vector broadcast to (1000, 3):", np.broadcast_to(test_means[:3], (1000, 3)).strides)
'''

_CODE_VECTORISE = '''import time
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(loc=50.0, scale=10.0, size=200_000)

def zscores_loop(values):
    mean = 0.0
    for v in values:
        mean += v
    mean /= len(values)
    var = 0.0
    for v in values:
        var += (v - mean) ** 2
    sd = (var / len(values)) ** 0.5
    return [(v - mean) / sd for v in values]

def best_of(function, arg, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(arg)
        times.append(time.perf_counter() - start)
    return max(min(times), 1e-9)

as_list = x.tolist()
z_loop, z_vec = np.array(zscores_loop(as_list)), (x - x.mean()) / x.std()
print("same z-scores:", np.allclose(z_loop, z_vec), "| max difference:", f"{np.max(np.abs(z_loop - z_vec)):.1e}")
speedup = best_of(zscores_loop, as_list) / best_of(lambda v: (v - v.mean()) / v.std(), x)
print("vectorised at least 10x faster:", speedup > 10)
for n, d in [(1_000, 64), (10_000, 64)]:
    print(f"pairwise differences for n={n:,}, d={d}: block {n * n * d * 8:,} bytes, distance matrix {n * n * 8:,} bytes")
'''

_CODE_AXES = '''import numpy as np
import pandas as pd

scores = np.array([[62.0, 75.0, 81.0],     # rows: 4 students
                   [55.0, 68.0, 90.0],     # columns: 3 tests
                   [71.0, 88.0, 85.0],
                   [66.0, 79.0, 58.0]])
print("axis=0 (one per test):   ", scores.mean(axis=0).tolist())
print("axis=1 (one per student):", np.round(scores.mean(axis=1), 2).tolist())
print("keepdims shape:", scores.mean(axis=1, keepdims=True).shape)
shares = scores / scores.sum(axis=1, keepdims=True)
print("row shares sum to 1:", np.allclose(shares.sum(axis=1), 1.0))

cube = np.zeros((2, 3, 4))
for axis in (0, 1, 2, -1, (0, 2)):
    print(f"axis={axis!s:7s} -> shape {cube.sum(axis=axis).shape}")
print("best test per student (argmax, axis=1):", scores.argmax(axis=1).tolist())

column = scores[:, 0]
print(f"std ddof=0 (NumPy default): {column.std():.4f}")
print(f"std ddof=1 (pandas default): {column.std(ddof=1):.4f} = {pd.Series(column).std():.4f}")
print("sum over zero rows:", np.zeros((0, 3)).sum(axis=0).tolist(), "(a sum of nothing is 0)")
'''

_CODE_MASKS = '''import numpy as np
import pandas as pd

revenue = np.array([120.0, -35.0, 80.0, np.nan, 0.0, 250.0, -10.0, 45.0])
positive = revenue > 0
print("mask:", positive.tolist())
print(f"{positive.sum()} positive of {revenue.size}, fraction {positive.mean():.3f}, total {revenue[positive].sum()}")
print("revenue[mask] shares memory:", np.shares_memory(revenue[positive], revenue))

print("NaN > 0:", bool(np.nan > 0), "| NaN <= 0:", bool(np.nan <= 0))
not_positive = ~positive
print("~(revenue > 0) counts", int(not_positive.sum()), "values, including the NaN")
refunds = (revenue < 0) & (revenue > -50)
print("refunds between -50 and 0:", revenue[refunds].tolist())
try:
    (revenue > 0) and (revenue < 100)
except ValueError as error:
    print("and on arrays:", error)

capped = np.where(revenue > 200, 200.0, revenue)
print("capped at 200:", capped.tolist())
cleaned = revenue.copy()
cleaned[np.isnan(cleaned)] = 0.0          # assignment through a mask writes in place
print("NaN replaced:", cleaned.tolist())

df = pd.DataFrame({"revenue": revenue}, index=list("abcdefgh"))
print("pandas keeps the row labels:", list(df[df.revenue > 0].index))
'''

_CODE_RANDOM = '''import numpy as np

a = np.random.default_rng(2024).integers(1, 7, size=5)
b = np.random.default_rng(2024).integers(1, 7, size=5)
print("same seed, same dice:", a.tolist(), b.tolist())

def simulate(rng):
    return rng.normal(size=3).round(3).tolist()

shared = np.random.default_rng(1)
_ = shared.random()                      # an unrelated draw elsewhere in the program
print("shared generator:", simulate(shared))
print("own generator   :", simulate(np.random.default_rng(1)))

x = np.array([2.0, np.nan, 4.0])
print("mean:", np.mean(x), "| nanmean:", np.nanmean(x), "| nan == nan:", np.nan == np.nan)
print("isnan:", np.isnan(x).tolist())

total = 0.0
for _ in range(10):
    total += 0.1
print("ten 0.1s:", repr(total), "| == 1.0:", total == 1.0, "| isclose:", bool(np.isclose(total, 1.0)))
print("machine epsilon:", np.finfo(np.float64).eps)
print("(1e16 + 1) - 1e16 =", (1e16 + 1.0) - 1e16)
print("isclose(1e-9, 0):", bool(np.isclose(1e-9, 0.0)), "| with atol=1e-12:", bool(np.isclose(1e-9, 0.0, atol=1e-12)))
'''

SPEC = {
    "number": 6,
    "id": "numpy-fundamentals",
    "title": "NumPy Fundamentals",
    "level": "Fundamental",
    "track": "Programming",
    "description": (
        "NumPy is the array engine beneath pandas and scikit-learn. This course covers array creation, "
        "indexing, broadcasting, vectorisation and the numerical habits that prevent silent errors."
    ),
    "prerequisites": ["Python Programming for Data Science or equivalent."],
    "prerequisite_courses": ["python-for-data-science"],
    "outcomes": [
        "Create, reshape and slice arrays without copying by accident",
        "Explain broadcasting rules and use them deliberately",
        "Replace slow loops with vectorised operations",
        "Recognise floating-point and missing-value pitfalls",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Arrays and dtypes",
            "definition": "A NumPy array is a fixed-type, contiguous block of values with a shape and strides.",
            "application": "Choosing a dtype controls memory and precision, and an integer array silently truncates decimals.",
            "pitfall": "Reading a numeric column as an integer array after division loses the fractional part.",
            "objectives": [
                "Compute the C-order strides of an array from its shape and itemsize, and the byte position of any element, as c_strides and element_offset do in Step 1 of the build.",
                "Choose a dtype for a column from the range and precision it needs, and predict its memory use as size × itemsize.",
                "Predict when NumPy silently truncates, wraps around or rounds a value on its way into an array, and avoid it.",
            ],
            "sections": [
                {
                    "title": "One block of memory and a map",
                    "body": (
                        "A Python list of numbers is a list of pointers, each to a separate number object somewhere in memory. A NumPy array is different: its values sit side by side in one block of memory, the buffer, all of the same type, and a little bookkeeping says how to read that block as a grid. The dtype fixes the type, and so the size of every element in bytes, the itemsize. The shape gives the length of each axis. The strides give the number of bytes to jump to move one step along each axis."
                        "\n\n"
                        "In the default row-major layout, also called C order, the last index changes fastest. For shape (n_0, …, n_(d−1)) and itemsize b the strides and the position of element (i_0, …, i_(d−1)) are"
                        "\n\n"
                        "    s_(d−1) = b,   s_k = s_(k+1) × n_(k+1)"
                        "\n"
                        "    position = offset + Σ_k i_k × s_k   (in bytes)"
                        "\n\n"
                        "For a 2 × 3 × 4 array of float64 the strides are (96, 32, 8): a step along the last axis jumps 8 bytes, one element, and a step along the first jumps a whole 3 × 4 block of 96 bytes. A freshly created array is contiguous in this order. The views made by slicing and transposing, which the next lessons build, reuse the same buffer with other strides and are often not contiguous, so \"contiguous\" in the definition describes a new array, not every array."
                    ),
                },
                {
                    "title": "Choosing a dtype",
                    "body": (
                        "Every dtype is a trade between range, precision and memory. The ones you will meet most often:"
                        "\n\n"
                        "- int8, int16, int32 and int64 store whole numbers in 1, 2, 4 and 8 bytes; int8 holds −128 to 127 and int32 about ±2.1 billion."
                        "\n"
                        "- uint8 and the other unsigned types hold only non-negative values, uint8 from 0 to 255, which is why images use it."
                        "\n"
                        "- float32 keeps about 7 significant decimal digits in 4 bytes; float64, NumPy's default for decimals, keeps about 15 to 16 in 8 bytes."
                        "\n"
                        "- bool takes 1 byte per value."
                        "\n"
                        "- object stores pointers to arbitrary Python objects and gives up both the memory saving and the speed."
                        "\n\n"
                        "Memory is size × itemsize, which NumPy reports as nbytes: a million float64 values take 8,000,000 bytes and a million int8 values 1,000,000. Halving memory with float32 is tempting for large data, but float32 cannot represent every integer above 16,777,216, so identifiers and large counts must never be stored in it. A sensible default for measurements is float64; use smaller types deliberately, for columns whose range you know, such as ratings from 1 to 5 in int8."
                    ),
                },
                {
                    "title": "How values are converted, silently",
                    "body": (
                        "NumPy keeps the promise of one type per array by converting values, usually without a word, in three places."
                        "\n\n"
                        "1. Creating an array infers one dtype that fits every value: np.array([1, 2.5]) becomes float64, and a mixture of numbers with strings or None produces a string or object array, often by accident when the data are messy."
                        "\n"
                        "2. Assigning into an existing array converts the new values to the array's dtype. A float written into an integer array is truncated towards zero, so prices[:] = prices / 2 turns 3 into 1. NaN cannot be written into an integer array at all: NumPy raises \"cannot convert float NaN to integer\", which is why an integer column with missing values usually ends up as float64."
                        "\n"
                        "3. Integer arithmetic on arrays that leaves the dtype's range wraps around without an error or a warning: in int8, 127 + 1 is −128. Only arithmetic on a single NumPy integer, such as counts[0] + 1, prints a RuntimeWarning, and it still wraps."
                        "\n\n"
                        "Arithmetic between different dtypes promotes the result to a type that can hold both, so an int64 array times 0.5 gives float64. The habit that prevents surprises is to look at x.dtype after loading data and to convert with astype on purpose, rather than relying on whatever an assignment happens to do."
                    ),
                },
                {
                    "title": "Why one dtype makes arrays fast",
                    "body": (
                        "Because every element has the same type and size, a loop over an array can be compiled once for that type and then run over the buffer without asking, element by element, what kind of object it is looking at. A Python list cannot do this: each element is a full Python object. On 64-bit CPython a float object takes 24 bytes, plus the 8-byte pointer to it in the list, so a list of a million floats occupies about 32 MB against 8 MB for a float64 array."
                        "\n\n"
                        "Contiguous memory also suits the processor, which reads memory in blocks and can apply one instruction to several neighbouring values at once. The lesson on vectorisation measures what all this buys: on the authoring computer, NumPy beat plain Python loops by about 100 times for a sum of squares and by over 2,000 times for a 64 × 64 matrix product."
                        "\n\n"
                        "The price is flexibility. An array has a fixed size and type, so appending to it means allocating a new buffer and copying everything; np.append in a loop is therefore slow. When the number of values is not known in advance, collect them in a Python list and convert once at the end, or allocate the full array with np.empty or np.zeros and fill it in place."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: locating an element and pricing a table",
                "body": (
                    "Take a float32 array of shape (3, 4, 5). Its itemsize is 4 bytes, so the strides are (5 × 4 × 4, 5 × 4, 4) = (80, 20, 4). Element (2, 1, 3) therefore starts 2 × 80 + 1 × 20 + 3 × 4 = 192 bytes into the buffer, which is element number 48, exactly what np.ravel_multi_index((2, 1, 3), (3, 4, 5)) returns."
                    "\n\n"
                    "Now price a table of 2,000,000 rows and 12 columns. As float64 it takes 2,000,000 × 12 × 8 = 192,000,000 bytes, about 192 MB; as float32, 96,000,000 bytes. A satisfaction rating from 1 to 5 needs only int8: 2,000,000 bytes for the whole column, against 16,000,000 as int64."
                    "\n\n"
                    "The saving has limits. Store a customer number such as 123,456,789 as float32 and it comes back as 123,456,792, because float32 represents every integer exactly only up to 16,777,216. As int64 or float64 it is exact. Use the smaller types for measurements whose last digits you can afford to lose, never for identifiers or for counts that may grow large."
                ),
            },
            "code": {
                "title": "Strides, memory and three silent conversions",
                "source": _CODE_DTYPES,
                "explanation": "The 2 × 3 × 4 float64 array has strides (96, 32, 8), so element (1, 2, 3) starts 184 bytes in: element number 23, holding 23.0. A million values take 1,000,000 bytes as int8 and 8,000,000 as float64. Halving [3, 5, 8] in place gives [1, 2, 4]; adding 1 in int8 turns 100 into 101 but 127 into −128; and 16,777,217 comes back from float32 as 16,777,216. A list holding an integer and a decimal becomes float64.",
            },
            "practice": [
                "In Step 1 of the build notebook, predict c_strides((5, 4, 3), 2) by hand, then check your answer against np.zeros((5, 4, 3), dtype=np.int16).strides.",
                "Use element_offset from Step 1 to find where element (2, 0, 1) of a (3, 4, 5) float32 array starts, in elements and in bytes, and confirm it with np.ravel_multi_index.",
                "A table has a million rows with an age (0 to 120), an annual income in whole currency units (up to 50 million) and a temperature with one decimal. Choose the smallest safe dtype for each column, compute the total nbytes, and compare it with storing everything as float64.",
                "Debug this: counts = np.zeros(5, dtype=np.int8) counts events per day, and a busy day records 300 events with counts[0] += 1. Predict the stored value, run it, notice the RuntimeWarning that single-element arithmetic prints, and fix the code; then show that counts + 300 on the whole array wraps without any warning.",
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Shape and reshape",
            "definition": "Shape describes the length of each dimension, and reshape reinterprets the same data with a new shape.",
            "application": "Keeping a matrix as (rows, features) is what libraries expect, and a stray (features,) vector breaks many operations.",
            "pitfall": "Reshaping without checking the total size raises an error or, worse, silently reorders data when using flatten.",
            "objectives": [
                "Reshape an array with -1 and predict the result from the C reading order, after checking that the sizes agree.",
                "Explain why x.reshape(3, 2) is not x.T, and why flattening a transposed array reads its elements in a different order.",
                "Predict whether a reshape returns a view or a copy, using contiguity as the safe test from Step 2 of the build and np.shares_memory to confirm.",
            ],
            "sections": [
                {
                    "title": "Reshape keeps the reading order",
                    "body": (
                        "Reshaping never rearranges values. It reads the elements in C order, row by row with the last index fastest, and pours them into the new shape in the same order. The array [0, 1, 2, 3, 4, 5] reshaped to (2, 3) is [[0, 1, 2], [3, 4, 5]], and reshaped to (3, 2) it is [[0, 1], [2, 3], [4, 5]]. The only requirement is that the total size stays the same. One length may be written as -1 and NumPy works it out, so x.reshape(4, -1) on 24 elements gives (4, 6), while x.reshape(5, -1) fails because 24 is not a multiple of 5."
                        "\n\n"
                        "For a contiguous array the result is a view: the same buffer with the new shape and fresh C strides, created in constant time however large the array is. A few relatives are worth knowing:"
                        "\n\n"
                        "- ravel returns a one-dimensional version, as a view whenever it can;"
                        "\n"
                        "- flatten always returns a one-dimensional copy;"
                        "\n"
                        "- None (np.newaxis) inside an index adds an axis of length 1, and squeeze removes axes of length 1;"
                        "\n"
                        "- order='F' reads in column-major order instead, for data that arrive that way; it is rarely what you want by accident."
                    ),
                },
                {
                    "title": "Rows are observations",
                    "body": (
                        "Most data-science libraries expect a two-dimensional table of shape (n_samples, n_features): one row per observation, one column per variable. scikit-learn's estimators require it, and passing a one-dimensional array as the feature matrix raises \"Expected 2D array, got 1D array instead\", with the advice to use array.reshape(-1, 1) for a single feature or array.reshape(1, -1) for a single sample."
                        "\n\n"
                        "The three shapes (n,), (n, 1) and (1, n) hold the same numbers and behave differently:"
                        "\n\n"
                        "- (n,) is a plain vector with no orientation; broadcasting treats it as a row;"
                        "\n"
                        "- (n, 1) is a column, n observations of one feature;"
                        "\n"
                        "- (1, n) is a row, one observation with n features."
                        "\n\n"
                        "Keep a table two-dimensional through a pipeline. Selecting one column with X[:, 2] drops to shape (n,), while X[:, 2:3] or X[:, [2]] keeps (n, 1). Many shape bugs come from a vector that silently lost its second axis three steps earlier, and printing .shape after each transformation is the cheapest debugging habit in NumPy."
                    ),
                },
                {
                    "title": "Reshape is not transpose",
                    "body": (
                        "A transpose swaps axes: element (i, j) moves to (j, i). A reshape regroups the reading order. For the 2 × 3 matrix [[0, 1, 2], [3, 4, 5]] both give a 3 × 2 result, and they disagree: the transpose is [[0, 3], [1, 4], [2, 5]] and the reshape [[0, 1], [2, 3], [4, 5]]. No error is raised, because the sizes match."
                        "\n\n"
                        "The mistake appears whenever data arrive in the other orientation, for example one row per variable when the analysis needs one row per observation. Only a transpose turns the variables into columns. A reshape mixes values of different variables into the same row, as the worked example shows."
                        "\n\n"
                        "The same subtlety lies behind the warning about flatten. Flattening reads an array as it currently is, so flattening a transposed view reads down the columns of the original: [[0, 1, 2], [3, 4, 5]].T.flatten() is [0, 3, 1, 4, 2, 5]. Neither result is wrong, but only one is the order you assumed. When order matters, check a small example by eye, and write the transpose explicitly rather than hoping a reshape does it."
                    ),
                },
                {
                    "title": "When reshape has to copy",
                    "body": (
                        "A reshape can be a view only if one set of strides reads the elements in the new order. For a contiguous array that is always possible. For other arrays it is often impossible: a transposed matrix walks down the columns of its buffer, and reading it as one flat run of equally spaced elements in its own C order cannot be done. NumPy then quietly allocates a new buffer and copies, which costs time and memory proportional to the array, and the result no longer shares memory with the original."
                        "\n\n"
                        "Step 2 of the build makes this explicit with a deliberately conservative rule: its reshape_view refuses every array that is_contiguous rejects, and you must call copy yourself. NumPy is cleverer and still finds a view for some non-contiguous arrays, which the build's Exercise 4 asks you to explore. In NumPy, np.shares_memory(a, b) tells you which you got, and x.flags.c_contiguous reports contiguity."
                        "\n\n"
                        "The consequences are modest but real. A reshape of a large transposed array is not free. And writing into the result of a reshape changes the original only when no copy was made, so never rely on writing through a reshaped array unless you have checked that it is a view."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: two variables stored one after the other",
                "body": (
                    "A file stores the heights in centimetres of four people followed by their weights in kilograms, as one flat array: [150, 160, 170, 180, 50, 60, 70, 80]. The analysis needs one row per person with the columns (height, weight)."
                    "\n\n"
                    "The tempting reshape(4, 2) pours the values into rows of two in reading order: [[150, 160], [170, 180], [50, 60], [70, 80]]. Its \"height\" column has mean 110 and its \"weight\" column mean 120, and the first person apparently weighs 160 kg. Nothing fails, because the sizes match."
                    "\n\n"
                    "The correct route follows the layout. The data are two variables of four values each, so reshape(2, 4) gives one row per variable, and the transpose turns that into one row per person: [[150, 50], [160, 60], [170, 70], [180, 80]], with column means 165 and 65."
                    "\n\n"
                    "The reshape(2, 4) has strides (32, 8) and its transpose (8, 32): no value moved, and the result is a view, but it is not contiguous. Flattening it gives the new array [150, 50, 160, 60, 170, 70, 180, 80], in which each person's two values are neighbours."
                ),
            },
            "code": {
                "title": "Reshape, transpose and the order of elements",
                "source": _CODE_RESHAPE,
                "explanation": "Twelve monthly values reshaped to (4, -1) become four quarters with totals [60, 150, 240, 330], as a view that shares memory. reshape(3, 4) groups months 1-4, 5-8 and 9-12 instead, with totals [100, 260, 420]. The transpose's first row [10, 40, 70, 100] holds the first month of each quarter; it is not contiguous, so its ravel is a copy that starts [10, 40, 70, 100, 20, 50]. Both ways of making a column give a (3, 1) view, and reshape(5, -1) fails because 12 is not a multiple of 5.",
            },
            "practice": [
                "In Step 2 of the build notebook, predict resolve_shape(24, (2, -1, 4)) and resolve_shape(24, (-1, 5)), run them, and explain the None.",
                "Make x = np.arange(12).reshape(3, 4). Predict x.T.ravel() and x.ravel(order='F') before running them, then use is_contiguous from Step 2 on x.T's element strides to explain why the first is a copy.",
                "Turn a (100,) array of house sizes into the (100, 1) feature matrix scikit-learn expects in two different ways, and check with np.shares_memory that both are views.",
                "Answer open question 2 of the build notebook's Exercise 4: find a non-contiguous array that NumPy can still reshape without copying, and explain why strides suffice in that case.",
            ],
            "build_step": 2,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Indexing and slicing",
            "definition": "Basic slicing returns a view, while advanced indexing returns a copy; modifying one affects the original.",
            "application": "Assigning into a slice is an efficient way to update selected rows, while mutating a copy does nothing.",
            "pitfall": "Assuming fancy indexing returns a view leads to assignments that silently have no effect.",
            "objectives": [
                "Compute the shape, strides and offset of a basic slice, as slice_parts does in Step 3 of the build, and predict that it shares memory with the original.",
                "Explain why fancy indexing returns a copy, and check whether a result is a view or a copy with np.shares_memory.",
                "Write in-place updates that work, such as x[rows, col] = v in one indexing operation, and recognise chained assignments and repeated indices that silently do less than intended.",
            ],
            "sections": [
                {
                    "title": "Basic indexing, axis by axis",
                    "body": (
                        "An index has one entry per axis. An integer picks one position and removes that axis: for a (4, 6) array, x[2] has shape (6,) and x[2, 3] is a single number. A slice start:stop:step keeps the axis: x[1:3] has shape (2, 6). Missing entries mean \"everything\", so x[1:3] is the same as x[1:3, :]. Negative positions count from the end, so x[-1] is the last row, and x[::-1] reverses an axis. A slice never fails for running past the end: x[2:100] simply stops after the last row."
                        "\n\n"
                        "Prefer x[i, j] to x[i][j]. The second form first builds the row x[i] and then indexes it. For reading, the two agree; for fancy indexing and assignment the extra step matters, as the third section shows."
                        "\n\n"
                        "To keep an axis of length 1 instead of dropping it, slice rather than index: x[2:3] has shape (1, 6), a one-row table, while x[2] is a plain vector. The difference decides how the result broadcasts later, so choose it on purpose."
                    ),
                },
                {
                    "title": "Why a slice is a view",
                    "body": (
                        "A basic slice takes positions at equal steps along each axis, so the bookkeeping from the first lesson can describe it exactly. Slicing axis k with start:stop:step changes three numbers and copies nothing:"
                        "\n\n"
                        "    offset′ = offset + start × s_k"
                        "\n"
                        "    s′_k = s_k × step"
                        "\n"
                        "    n′_k = len(range(start, stop, step))"
                        "\n\n"
                        "For a (4, 6) float64 array, whose strides are (48, 8), x[1::2, ::3] starts 48 bytes in, at row 1, and has strides (96, 24) and shape (2, 2). A negative step gives a negative stride, which reads backwards. The result is a view: a new array object over the same buffer, created in constant time. Writing into it writes into the original, which is how x[:, 0] = 0 updates a column in place."
                        "\n\n"
                        "Views have a memory consequence too. A view keeps its whole base array alive, so a small slice of a huge array that you keep for later holds on to all of it. Call .copy() when you want a small, independent result, and check with np.shares_memory when in doubt."
                    ),
                },
                {
                    "title": "Fancy indexing copies, and assignments that do nothing",
                    "body": (
                        "Indexing with a list or array of positions, or with a boolean mask, is called advanced or fancy indexing. The positions [3, 0, 3] are not at equal steps, and one of them appears twice, so no offset and strides can describe them: NumPy gathers the elements into a new buffer. The result's shape follows the index, so x[[3, 0, 3]] has shape (3, 6)."
                        "\n\n"
                        "A copy is harmless when you read it and treacherous when you write to it. In x[[0, 2]][:, 1] = 5 the first indexing makes a temporary copy, the assignment changes only that copy, and x is untouched, with no error. Written as one indexing operation, x[[0, 2], 1] = 5, NumPy performs a true assignment into x. pandas has the same problem under the name chained assignment, with the same fix: one indexing operation per assignment, such as df.loc[rows, column] = value."
                        "\n\n"
                        "One more surprise: with repeated positions, x[[0, 0, 2]] += 1 adds 1 to position 0 once, not twice, because the new values are computed from the old ones and then written back, the second write overwriting the first. np.add.at(x, [0, 0, 2], 1) applies every occurrence."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the bookkeeping of a slice of a large table",
                "body": (
                    "A float64 table x has 10,000 rows and 1,000 columns, so its strides are (8,000, 8) and it occupies 80,000,000 bytes. Take every second row from 100 to 199 and every tenth column: v = x[100:200:2, ::10]."
                    "\n\n"
                    "The row positions 100, 102, …, 198 give 50 rows; the column positions 0, 10, …, 990 give 100 columns. The offset moves to row 100: 100 × 8,000 = 800,000 bytes. The row stride doubles to 16,000 bytes and the column stride grows tenfold to 80 bytes. NumPy reports exactly this: shape (50, 100), strides (16,000, 80), and v.base is x."
                    "\n\n"
                    "On their own, the view's 5,000 elements would occupy 40,000 bytes. But because v is a view, keeping it keeps all 80,000,000 bytes of x alive. v.copy() owns just its 40,000 bytes, and once nothing else refers to x, its large buffer can be freed."
                    "\n\n"
                    "Fancy indexing behaves differently. x[[5, 3, 5]] is a new (3, 1000) array of 24,000 bytes that shares no memory with x, so writing into it never changes x."
                ),
            },
            "code": {
                "title": "Views, copies and assignments that do nothing",
                "source": _CODE_INDEXING,
                "explanation": "The slice x[1::2, ::3] is [[6, 9], [18, 21]] with strides (96, 24) and shares memory with x, so writing −1 through it changes x[1, 0] to −1.0. The fancy-indexed rows form a (3, 6) copy that shares nothing. The chained assignment leaves column 1 at [0, 0, 0], while the single assignment gives [5, 0, 5]. With a repeated index, counts[[0, 0, 2]] += 1 gives [1, 0, 1], and np.add.at counts both occurrences: [2, 0, 1].",
            },
            "practice": [
                "Use slice_parts from Step 3 of the build to compute the view parts of x[::-1, 1::3] for a (4, 6) array with element strides (6, 1), then check the values against NumPy.",
                "With take_rows from Step 3, gather rows [3, 3, 0] of a (4, 6) mini array, write into the result and confirm the original is unchanged; repeat the experiment in NumPy and check with np.shares_memory.",
                "Write a function that sets every negative value in column 2 of a NumPy table to 0 with one indexing operation, and show that the chained version x[x[:, 2] < 0][:, 2] = 0 changes nothing.",
                "Count how often each of the labels [2, 0, 2, 1, 2] occurs by applying np.add.at to an array of zeros, and compare the result with np.bincount.",
            ],
            "build_step": 3,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Broadcasting",
            "definition": "Broadcasting stretches arrays with compatible trailing dimensions so operations can be expressed without explicit loops.",
            "application": "Subtracting a column mean from every row is a broadcast and is both concise and fast.",
            "pitfall": "Broadcasting a (n,) vector against a (n, m) matrix may align along the wrong axis and produce a plausible but wrong result.",
            "objectives": [
                "Apply the three broadcasting rules to any pair of shapes and state the result shape or the incompatibility, as broadcast_shape does in Step 4 of the build.",
                "Use [:, None] or keepdims=True to make a vector act along the intended axis, and recognise the square-table case in which the wrong axis passes silently.",
                "Explain how a stride of 0 lets broadcasting stretch an array without copying it, and estimate the size of a broadcast result before computing it.",
            ],
            "sections": [
                {
                    "title": "The three rules",
                    "body": (
                        "Broadcasting decides how arrays of different shapes combine in an element-wise operation. Three rules cover every case:"
                        "\n\n"
                        "1. Align the shapes on the right, and pad the shorter one on the left with 1s."
                        "\n"
                        "2. On each axis the two lengths must be equal, or one of them must be 1; otherwise the shapes are incompatible."
                        "\n"
                        "3. The result has the larger length on every axis; an axis of length 1 is reused along the whole of the other array's axis."
                        "\n\n"
                        "So (3, 4) and (4,) combine: (4,) is padded to (1, 4), and the vector is added to each of the three rows. (3, 1) and (4,) combine to (3, 4), every pairing of a value from the column with a value from the vector. (3,) and (3, 4) fail, because after padding the trailing lengths are 3 and 4. The example in NumPy's documentation, (8, 1, 6, 1) with (7, 1, 5), gives (8, 7, 6, 5): every axis is stretched in one array or the other. A single number has shape () and broadcasts against anything."
                    ),
                },
                {
                    "title": "Stretching without copying",
                    "body": (
                        "A broadcast never copies the smaller array. NumPy reads it through strides in which every stretched axis has stride 0: a step along that axis moves zero bytes, so every position reads the same value. A vector of three float64 values broadcast to (1000, 3) has strides (0, 8) and still occupies 24 bytes; np.broadcast_to returns exactly this read-only view."
                        "\n\n"
                        "In Step 4 of the build, broadcast_strides computes these strides and elementwise uses them: for each output index it reads one element from each input through its broadcast strides, applies the operation and stores the result. That loop is the whole of broadcasting, and NumPy runs the same logic in compiled code."
                        "\n\n"
                        "The inputs cost nothing extra, but the output does: it has the full broadcast shape. Subtracting a (10,000,) vector from a (10,000, 1) column produces a (10,000, 10,000) result of 800,000,000 bytes. Before broadcasting two large arrays, multiply out the result shape; if it is far larger than either input, check that you meant it."
                    ),
                },
                {
                    "title": "When broadcasting is silently wrong",
                    "body": (
                        "Broadcasting checks only whether shapes fit, not what you meant. With a (3, 4) table and a (3,) vector of row means, the subtraction fails loudly, because 4 and 3 do not match. That failure is a gift. The dangerous cases are the ones that succeed:"
                        "\n\n"
                        "- A square table. With a (3, 3) table, the (3,) vector of row means is applied along each row, one mean per column, and the result has the right shape and the wrong values."
                        "\n"
                        "- A column meets a vector. Shapes (n, 1) and (n,) broadcast to (n, n), so a column of predictions minus a vector of targets gives an n × n table, and its mean is a meaningless number instead of an error."
                        "\n"
                        "- Lengths that coincide. A dataset with as many rows as columns passes in testing; the next dataset fails, or the reverse."
                        "\n\n"
                        "The defence is to state the axis. x - x.mean(axis=1, keepdims=True) or v[:, None] makes the intended alignment explicit, and an assert on the result's shape catches the (n, n) surprise before it reaches a report."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a price list for every discount",
                "body": (
                    "Three products cost 10, 25 and 40, and a shop wants their prices under four discounts: 0%, 10%, 20% and 30%. Write the prices as a column of shape (3, 1) and the multipliers 1 − discount as a vector of shape (4,). Aligned on the right they are (3, 1) and (1, 4), so the result has shape (3, 4): one row per product, one column per discount."
                    "\n\n"
                    "    [[10, 9, 8, 7], [25, 22.5, 20, 17.5], [40, 36, 32, 28]]"
                    "\n\n"
                    "Each entry is a price times a multiplier, for instance 25 × 0.9 = 22.5 in the second row and second column. No loop was written and neither input was copied: inside the computation the column has stride 0 along the discounts and the vector has stride 0 along the products."
                    "\n\n"
                    "Now forget the column and multiply the (3,) prices by the (4,) multipliers. NumPy refuses: operands could not be broadcast together with shapes (3,) (4,). That error helps. With only three discounts, 0%, 10% and 20%, the same mistake runs and returns [10, 22.5, 32]: each product paired with one discount instead of a full table, three plausible numbers with the wrong meaning."
                ),
            },
            "code": {
                "title": "Centring a table along the right axis",
                "source": _CODE_BROADCAST,
                "explanation": "The test means are [62.67, 74.33, 85.33, 70.33], and subtracting them centres each column, so row 0 becomes [−0.67, 0.67, −4.33, −0.33]. Subtracting the (3,) student means from the (3, 4) table fails, and [:, None] fixes it: row 0 becomes [−10, 3, 9, −2]. On the 3 × 3 slice the same mistake runs silently, giving [−10.67, 4.0, 2.33] instead of [−10.67, 2.33, 8.33]. The shapes (8, 1, 6, 1) and (7, 1, 5) give (8, 7, 6, 5), and the broadcast vector has strides (0, 8).",
            },
            "practice": [
                "Run broadcast_shape from Step 4 of the build on (8, 1, 6, 1) and (7, 1, 5), on (5, 4) and (1,), and on (5, 4) and (4, 1), and check each answer with np.broadcast_shapes.",
                "With elementwise and expand_dims from Step 4, compute the 5 × 5 table of differences x_j − x_i for x = [1, 4, 9, 16, 25], then compute the same table in NumPy with x[None, :] - x[:, None].",
                "Write a function that standardises the rows of a table (each row minus its mean, divided by its standard deviation) and test it on a 3 × 3 table, where the wrong axis would pass silently.",
                "Predictions y_hat of shape (100, 1) and targets y of shape (100,) are scored with np.mean((y_hat - y) ** 2). Predict the shape of the difference, compute the wrong and the right error on seeded random data, and add an assert that would have caught the bug.",
            ],
            "build_step": 4,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Vectorisation",
            "definition": "Vectorisation expresses an operation over a whole array so the loop runs in compiled code.",
            "application": "Replacing a Python loop over rows with array arithmetic can be orders of magnitude faster.",
            "pitfall": "Vectorising an operation that cannot be expressed elementwise can raise memory use dramatically.",
            "objectives": [
                "Rewrite an element-by-element Python loop as an array expression and confirm that both give the same result to within rounding.",
                "Time code fairly, taking the best of several runs at several input sizes, and explain the speed-up by the interpreter's per-element overhead.",
                "Estimate the memory of a vectorised intermediate before running it, and switch to a specialised function or to chunks when it is too large.",
            ],
            "sections": [
                {
                    "title": "Where a Python loop spends its time",
                    "body": (
                        "A loop such as total += v * v looks like one multiplication and one addition per element. The interpreter does much more: it fetches the next object from the list, checks its type, looks up how to multiply two floats, allocates a new float object for the product, does the same again for the addition, and releases the objects it no longer needs. The arithmetic itself is a small part of that work."
                        "\n\n"
                        "A vectorised expression such as np.dot(v, v) makes those decisions once for the whole array: the dtype is known, the elements are packed contiguously, and a compiled loop runs over the buffer without creating any Python objects. Many such loops also use the processor's SIMD instructions, which apply one operation to several neighbouring values at once, and matrix products call optimised linear-algebra libraries (BLAS)."
                        "\n\n"
                        "The result is a large constant factor. In Step 7 of the build, three nested Python loops multiplying two 64 × 64 matrices were over 2,000 times slower than NumPy's @ on the authoring computer, and a sum of a million squares was about 100 times slower. The factor shrinks for tiny arrays, where NumPy's fixed cost per call, around a microsecond, dominates."
                    ),
                },
                {
                    "title": "Thinking in whole arrays",
                    "body": (
                        "Vectorising is mostly a change of habit: describe what happens to every element at once instead of to one element at a time. A few translations cover most loops:"
                        "\n\n"
                        "- an element-wise formula becomes array arithmetic: z = (x - x.mean()) / x.std();"
                        "\n"
                        "- an if inside the loop becomes a mask: np.where(x > 0, x, 0) or x[x > 0];"
                        "\n"
                        "- a running total becomes np.cumsum, and a moving window becomes a difference of cumulative sums;"
                        "\n"
                        "- a loop over pairs becomes broadcasting: x[:, None] - x[None, :];"
                        "\n"
                        "- a loop that accumulates sums of products becomes a matrix product: X.T @ y;"
                        "\n"
                        "- a count of matches becomes the sum of a mask."
                        "\n\n"
                        "Some loops do not vectorise this way. A recurrence in which each value depends on the previous result, such as y_t = 0.9 × y_(t−1) + x_t, cannot be written as one element-wise operation: it needs a dedicated function (scipy.signal.lfilter computes this one), a compiled loop, or simply a Python loop, which is fine when the series is short. Vectorise the parts that are element-wise, and keep a clear loop where the logic is genuinely sequential."
                    ),
                },
                {
                    "title": "Timing honestly",
                    "body": (
                        "Speed claims need measurements, and measurements need care."
                        "\n\n"
                        "- Use time.perf_counter, the clock meant for measuring intervals, or the timeit module, and repeat each measurement several times. Report the fastest run: slower runs are slower because something else was using the computer, not because the code changed."
                        "\n"
                        "- Check correctness before speed. A faster version that gives different answers is a different computation. Compare with np.allclose, because two methods may add numbers in different orders and round differently."
                        "\n"
                        "- Time several sizes, not one. If the time grows like c × n^e, the slope of log time against log n estimates e. growth_exponent in Step 7 of the build fits it: about 2.9 for the triple loop, close to the 3 of its n³ multiplications, and below 1 for NumPy at small sizes, where its fixed cost still dominates."
                        "\n"
                        "- Time what the real code must do. If the data start as a Python list, converting them to an array is part of the vectorised version's cost."
                        "\n\n"
                        "Expect the absolute numbers to differ between computers, Python versions and the browser. Compare ratios between methods measured in the same session."
                    ),
                },
                {
                    "title": "The memory price",
                    "body": (
                        "Vectorising trades interpreter time for memory, because every intermediate array exists in full before the next operation starts. In (x - m) / s, the difference x - m is a complete temporary array the size of x. That is usually fine. It stops being fine when broadcasting creates an intermediate one dimension larger than the answer, which is the memory trap named under the common mistake below."
                        "\n\n"
                        "Pairwise distances are the standard case. For n points in d dimensions, X[:, None, :] - X[None, :, :] builds an (n, n, d) block, while the answer, the n × n distance matrix, is d times smaller. Matrix multiplication by broadcasting, (n, k, 1) times (1, k, m), likewise builds the (n, k, m) block that @ never needs."
                        "\n\n"
                        "Three remedies, in order of preference:"
                        "\n\n"
                        "1. A function designed for the job: @, np.einsum or scipy.spatial.distance.cdist."
                        "\n"
                        "2. An algebraic rewrite: ‖x − y‖² = ‖x‖² + ‖y‖² − 2 x·y turns all pairwise distances into one matrix product, at the price of rounding errors that can make a zero distance come out slightly positive or negative."
                        "\n"
                        "3. Chunks: process 100 rows at a time, so the intermediate is 100 × n × d instead of n × n × d."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the memory bill for pairwise distances",
                "body": (
                    "A clustering task needs the Euclidean distance between every pair of n = 10,000 points with d = 64 features, stored as float64."
                    "\n\n"
                    "The fully broadcast version, diff = X[:, None, :] - X[None, :, :], creates an array of shape (10,000, 10,000, 64): 10,000 × 10,000 × 64 × 8 = 51,200,000,000 bytes, 51.2 GB, before a single square root is taken. It performs 6,400,000,000 subtractions, the same arithmetic as a triple loop, but it holds all of them at once."
                    "\n\n"
                    "The answer itself, a 10,000 × 10,000 matrix, takes 800,000,000 bytes, 800 MB: large, but often acceptable."
                    "\n\n"
                    "Processing 100 rows at a time builds blocks of 100 × 10,000 × 64 × 8 = 512,000,000 bytes, 512 MB, one after another, a hundred times: the same arithmetic in a hundredth of the memory."
                    "\n\n"
                    "The algebraic route needs only the 80,000 bytes of squared norms and one matrix product X @ X.T, whose result is the 800 MB answer itself, computed by the fast matrix-multiplication routines. Its cost is rounding: a point's distance to itself can come out as a tiny nonzero number, so clip negative squared distances at 0 before taking square roots."
                ),
            },
            "code": {
                "title": "A loop and its vectorised twin, and the memory of a broadcast",
                "source": _CODE_VECTORISE,
                "explanation": "The loop and the vectorised expression give the same z-scores for 200,000 values, differing by at most 8.9e-14, a rounding difference that comes from adding in another order. The vectorised version is more than 10 times faster; the snippet checks only this loose bound, because timings vary between computers. The last two lines show the price of broadcasting pairwise differences in 64 dimensions: 512,000,000 bytes for 1,000 points and 51,200,000,000 for 10,000, against 8,000,000 and 800,000,000 bytes for the distance matrices themselves.",
            },
            "practice": [
                "In Step 7 of the build notebook, extend the timing study to n = 128 for the loops and NumPy, and apply growth_exponent to the five sizes. Does the loops' exponent stay near 3?",
                "Write a loop and a vectorised version that count how many values of a million-element array lie within one standard deviation of the mean; check that they agree and time both with the best of three runs.",
                "Solve Exercise 1 of the build notebook (moving_average with np.cumsum), then time it against a Python loop for a window of 50 on 100,000 values.",
                "Compute pairwise distances for 2,000 seeded random points in 16 dimensions by broadcasting, by the algebraic rewrite and with scipy.spatial.distance.cdist; compare the results with np.allclose and report the largest difference and the memory of each intermediate.",
            ],
            "build_step": 7,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Aggregations and axes",
            "definition": "An aggregation reduces values along an axis, and the axis argument names the dimension that disappears.",
            "application": "axis=0 aggregates across rows, producing one value per column, which is usually what a column summary needs.",
            "pitfall": "Using the wrong axis produces a result with the right type and the wrong meaning.",
            "objectives": [
                "Predict the shape of any reduction from the input shape, the axis (including negative axes and tuples) and keepdims.",
                "Choose axis=0 or axis=1 for a (rows, columns) table from the question being asked, and check the length of the answer against it.",
                "Combine a reduction with broadcasting through keepdims to centre, scale or normalise rows and columns, and state which ddof a standard deviation uses.",
            ],
            "sections": [
                {
                    "title": "The axis disappears",
                    "body": (
                        "A reduction combines values along one axis and removes that axis from the shape. For x of shape (2, 3, 4), x.sum(axis=0) has shape (3, 4), axis=1 gives (2, 4), and axis=2, which can also be written axis=-1, gives (2, 3). For axis=1 the formula is"
                        "\n\n"
                        "    out[i, k] = Σ_j x[i, j, k]   for j = 0, …, n_1 − 1"
                        "\n\n"
                        "Every other index is held fixed while the reduced one runs. A tuple reduces several axes at once, so axis=(0, 2) leaves shape (3,), and axis=None, the default for most reductions, reduces everything to a single number. sum_axis in Step 5 of the build is exactly this loop: for each output index, it slots each position of the reduced axis back into the index and accumulates."
                        "\n\n"
                        "The same pattern covers mean, min, max, std, var, prod, any and all, and the position-returning argmin and argmax. Whichever reduction you use, remember the rule from the definition: the axis argument names the dimension that disappears, not the one that remains."
                    ),
                },
                {
                    "title": "Which axis answers the question?",
                    "body": (
                        "For a table with one row per observation and one column per variable, axis=0 runs down the rows and gives one value per column: the mean of each variable, the maximum of each feature. axis=1 runs across the columns and gives one value per row: each customer's total, each student's average. Ask what the answer should be indexed by, then reduce the other axis."
                        "\n\n"
                        "With three axes the question is the same. For sales of shape (stores, weeks, products), total sales per product over all stores and weeks is sales.sum(axis=(0, 1)), of shape (products,); weekly totals per store are sales.sum(axis=2), of shape (stores, weeks)."
                        "\n\n"
                        "The wrong-axis mistake is silent because both answers are arrays of plausible numbers. Two checks catch most of it. First, the length: if you expected one value per student and got one per test, the axis is wrong. Second, one value you can verify by hand, such as the total of the first row. On a square table the length check cannot help, which is exactly when the hand check matters."
                    ),
                },
                {
                    "title": "keepdims: reducing and broadcasting back",
                    "body": (
                        "Many calculations reduce and then combine the result with the original: centring subtracts a mean, scaling divides by a standard deviation, normalising divides by a total. Without keepdims, a reduction over axis 1 of an (n, m) table returns shape (n,), which broadcasts against (n, m) only when m = n, and then along the wrong axis. With keepdims=True the reduced axis stays as length 1, shape (n, 1), and the broadcasting rules line it up with the rows:"
                        "\n\n"
                        "    shares = x / x.sum(axis=1, keepdims=True)"
                        "\n"
                        "    centred = x - x.mean(axis=0, keepdims=True)"
                        "\n\n"
                        "For axis=0, the plain (m,) result already broadcasts correctly against (n, m), because broadcasting aligns shapes on the right; keepdims there makes the code symmetric and the intent explicit. The build notebook's weekly sales table uses both directions: it centres each shop's column on its mean, then turns each week's row into shares of that week's total. Step 5's mean_axis supports keepdims for exactly this reason."
                    ),
                },
                {
                    "title": "Details that change the numbers",
                    "body": (
                        "A few details of reductions change results without raising errors:"
                        "\n\n"
                        "- Standard deviation and variance divide by n − ddof. NumPy's default is ddof=0, the population formula; pandas' default is ddof=1, the sample formula. On five values the two standard deviations differ by a factor of √(5/4) ≈ 1.118, which is easy to mistake for a bug."
                        "\n"
                        "- One NaN makes a whole sum or mean NaN. np.nansum and np.nanmean skip missing values; whether skipping is acceptable is a question about the data, not about the code."
                        "\n"
                        "- A sum over an empty axis is 0 and a product is 1, but the mean of nothing is undefined: NumPy returns nan and warns."
                        "\n"
                        "- argmax returns the position of the first maximum along the axis, which answers \"which column is largest in each row\" and resolves ties towards the lower position."
                        "\n"
                        "- Sums of many float32 values lose precision. NumPy reduces the rounding error with pairwise summation, but important totals are safer accumulated in float64, for example with dtype=np.float64."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: hours of study, two directions",
                "body": (
                    "Three students log their hours of study on five weekdays, one row per student:"
                    "\n\n"
                    "    hours = [[2, 1, 3, 0, 2], [1, 1, 1, 1, 1], [4, 0, 2, 3, 1]]   shape (3, 5)"
                    "\n\n"
                    "The total per student removes the weekdays: hours.sum(axis=1) = [8, 5, 10], shape (3,). The average per weekday removes the students: hours.mean(axis=0) = [2.33, 0.67, 2, 1.33, 1.33], shape (5,). If you wanted each student's average and got five numbers, the length tells you the axis is wrong."
                    "\n\n"
                    "Each student's share of their own week needs a reduction that broadcasts back, so keep the axis: hours.sum(axis=1, keepdims=True) has shape (3, 1), and dividing by it gives the third student's row as [0.4, 0, 0.2, 0.3, 0.1]: 40% of their study fell on Monday."
                    "\n\n"
                    "Finally, the spread of the first student's hours, [2, 1, 3, 0, 2]. The mean is 1.6, the deviations are [0.4, −0.6, 1.4, −1.6, 0.4], and their squares add up to 5.2. Divided by n = 5 (ddof=0, NumPy's default) the variance is 1.04 and the standard deviation 1.0198; divided by n − 1 = 4 (ddof=1, pandas' default) they are 1.3 and 1.1402."
                ),
            },
            "code": {
                "title": "Reductions, axes, keepdims and ddof",
                "source": _CODE_AXES,
                "explanation": "Axis 0 gives one mean per test, [63.5, 77.5, 78.5], and axis 1 one per student, [72.67, 71.0, 81.33, 67.67]. With keepdims the student means keep shape (4, 1), so dividing by the row totals gives shares that sum to 1. For a (2, 3, 4) array the printed shapes show the reduced axis vanishing, and axis=(0, 2) leaves (3,). argmax gives each student's best test, [2, 2, 1, 1]. The first test's standard deviation is 5.8523 with ddof=0 and 6.7577 with ddof=1, pandas' value, and a sum over zero rows is 0.",
            },
            "practice": [
                "In Step 5 of the build notebook, call sum_axis on the (2, 3, 4) cube with axis=-2 and keepdims=True; predict the shape first, then check the values against NumPy.",
                "For the build notebook's sales table, express each week's sales as a share of that shop's four-week total, using one reduction with keepdims=True, and check that every column of shares adds up to 1.",
                "Solve Exercise 3 of the build notebook (reduce_axis), use it to find the largest weekly sale of each shop, and compare the result with np.max.",
                "For a seeded random (4, 4) table, subtract each row's mean once with the wrong axis and once with keepdims=True, and find an entry where the two results disagree.",
            ],
            "build_step": 5,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Boolean masks",
            "definition": "A boolean mask selects elements where a condition is true and can be combined with logical operators.",
            "application": "Filtering rows with df[df.revenue > 0] is a mask operation that preserves the row index.",
            "pitfall": "Using and/or instead of &/| on arrays raises an error, because Python asks for one truth value for the whole array.",
            "objectives": [
                "Build a mask from comparisons and combine conditions with &, | and ~, putting each comparison in parentheses.",
                "Use a mask to select, count, average and replace values, and explain why x[mask] is a copy while x[mask] = v changes x.",
                "Predict how NaN behaves in comparisons and masks, and exclude missing and sentinel values deliberately rather than by accident.",
            ],
            "sections": [
                {
                    "title": "Masks are arrays of booleans",
                    "body": (
                        "A comparison between an array and a value, or between two arrays, is an element-wise operation like any other: revenue > 0 produces an array of the broadcast shape holding True where the condition holds and False elsewhere. Such an array is called a boolean mask, and its dtype, bool, takes one byte per element."
                        "\n\n"
                        "Because True counts as 1 and False as 0 in arithmetic, a mask answers counting questions directly: mask.sum() is the number of matches and mask.mean() the fraction that match. With an axis, the same works per row or per column; (scores >= 50).mean(axis=0) gives the pass rate of each test. mask.any() and mask.all() ask whether at least one, or every, element matches."
                        "\n\n"
                        "To find where the matches are, np.flatnonzero(mask) returns their positions in the flattened array, and np.nonzero(mask) returns one array of positions per axis. In Step 6 of the build, comparisons on the mini array come for free: the operator > simply calls elementwise with operator.gt, and summing the resulting mask down an axis counts the matches in each column."
                    ),
                },
                {
                    "title": "Combining conditions",
                    "body": (
                        "Conditions combine element by element with three operators: & for and, | for or and ~ for not. Two rules prevent almost every error."
                        "\n\n"
                        "First, never use Python's and, or and not on arrays. They ask for a single True or False, and an array of several booleans has none, so NumPy raises ValueError: the truth value of an array with more than one element is ambiguous. So the common mistake below does not usually give a wrong answer: for arrays of more than one element it stops with this error. The same error appears when an array is used in an if statement; write mask.any() or mask.all() to say which question you mean."
                        "\n\n"
                        "Second, put every comparison in parentheses: (x > 10) & (x < 30). The operator & binds more tightly than >, so x > 10 & x < 30 is read as x > (10 & x) < 30. On a float array that raises a TypeError, because & is a bitwise operation that floats do not support; on an integer array it runs the bitwise operation and then fails with the same ambiguous-truth error."
                        "\n\n"
                        "Masks of the same shape combine directly; masks of different shapes broadcast, so a row condition of shape (n, 1) and a column condition of shape (m,) combine into an (n, m) mask."
                    ),
                },
                {
                    "title": "Selecting, replacing and counting",
                    "body": (
                        "A mask is used in three ways, with different copy rules."
                        "\n\n"
                        "- Selection, x[mask], returns a new one-dimensional array of the matching elements in C order. The positions are irregular, so this is always a copy, and modifying it does not change x. For a two-dimensional table, a mask over the rows keeps whole rows: X[X[:, 0] > 0] keeps the rows whose first value is positive."
                        "\n"
                        "- Assignment, x[mask] = value, writes into x itself. It is the idiomatic way to replace values in place, for example to cap large values or fill missing ones."
                        "\n"
                        "- Choice, np.where(mask, a, b), builds a new array that takes each element from a where the mask is true and from b elsewhere, broadcasting all three. The inputs are left untouched."
                        "\n\n"
                        "pandas applies the same idea to rows: df[df.revenue > 0] filters with a boolean Series and keeps the original row labels, so the surviving rows still say which records they were. pandas aligns a mask with the data by label rather than by position, which is the main difference from NumPy and the reason a mask built from another table can select the wrong rows there."
                    ),
                },
                {
                    "title": "NaN and sentinel values in masks",
                    "body": (
                        "Every comparison with NaN is False: NaN > 0, NaN <= 0 and even NaN == NaN. A mask therefore silently excludes missing values, which is often convenient, but its negation silently includes them. ~(x > 0) is not the same as x <= 0: the first contains the NaNs and the second does not. Write conditions in the positive form, stating what you want to keep, or combine them with ~np.isnan(x) explicitly."
                        "\n\n"
                        "Sentinel values are the other trap. Data that mark a failed reading with −999 or 9999 pass every \"is it a number\" check, and a mean that includes them is wildly wrong. A validity mask that states the plausible range, such as (temps > -50) & (temps < 60), removes sentinels and NaN in one step, as the worked example shows."
                        "\n\n"
                        "Whatever the mask, count what it removed and report it. A filter that quietly drops a third of the data is a finding about the data, not a detail of the code, and the count is the cheapest way to notice that a condition was written the wrong way round."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: cleaning eight sensor readings",
                "body": (
                    "A thermometer logs eight readings in °C: [21.5, 22.0, −999, 23.5, NaN, 24.0, 85.0, 22.5]. The −999 is a sentinel for a failed reading, the NaN a missing one, and 85.0 a sensor fault. The plain mean is NaN; np.nanmean skips the NaN but keeps the sentinel and the fault, and reports −114.36, a nonsense temperature."
                    "\n\n"
                    "A validity mask states the plausible range: valid = (temps > -50) & (temps < 60) gives [True, True, False, True, False, True, False, True]. The NaN fails both comparisons, so it is excluded automatically, along with the sentinel and the fault. valid.sum() shows that 5 readings survive, and temps[valid].mean() is 22.7 °C."
                    "\n\n"
                    "Now write the rule the other way round: bad = (temps < -50) | (temps > 60) marks the sentinel and the fault, 2 readings. Its negation ~bad keeps 6 readings, because the NaN is not \"bad\" either: every comparison with NaN is False. The mean of temps[~bad] is NaN again."
                    "\n\n"
                    "To keep the array's shape for later steps, np.where(valid, temps, np.nan) replaces the three rejected readings with NaN, and np.nanmean of the result is 22.7, the same answer."
                ),
            },
            "code": {
                "title": "Masks for selection, counting and replacement",
                "source": _CODE_MASKS,
                "explanation": "Four of the eight revenues are positive, a fraction of 0.500 with a total of 495.0, and the selection is a copy. NaN > 0 and NaN <= 0 are both False, so ~(revenue > 0) counts 4 values, the NaN among them. The parenthesised & finds the refunds [−35.0, −10.0], while and raises the ambiguous-truth-value error. np.where caps 250 at 200 in a new array, assignment through np.isnan replaces the NaN with 0.0 in place, and pandas keeps the row labels ['a', 'c', 'f', 'h'].",
            },
            "practice": [
                "In Step 6 of the build notebook, use mask_select and the mini array's operators to list the weekly sales that are at least 10 and at most 30, then check your list with NumPy.",
                "Use where from Step 6 to replace every sale below its shop's mean with that mean (compare against sales.mean(0, keepdims=True)); predict shop C's column before running it.",
                "For x = np.array([3.0, np.nan, -1.0, 7.0]), predict (x > 0).sum(), (~(x > 0)).sum() and (x <= 0).sum() before running them, and explain why the last two differ.",
                "Write the condition 'temperature between 15 and 25 °C, or humidity above 80%' for two seeded random arrays with correct parentheses, count the matches, and check the count with a Python loop.",
            ],
            "build_step": 6,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Random numbers, missing values and floating point",
            "definition": "A random number generator produces reproducible streams from a seed, NaN propagates through most arithmetic, and floating-point equality is rarely exact.",
            "application": "Passing an explicit generator makes a simulation repeatable, while np.isnan and a tolerance such as np.allclose keep comparisons honest.",
            "pitfall": "Calling the global random state makes results depend on the order of unrelated code, and comparing a computed value to zero with == can fail because of accumulated rounding error.",
            "objectives": [
                "Make a simulation reproducible by creating a generator with np.random.default_rng(seed) and passing it, or its seed, to every function that draws random numbers.",
                "Detect missing values with np.isnan and choose deliberately between propagating them, skipping them with the nan-functions and filling them.",
                "Compare floating-point results with np.isclose or np.allclose, choosing rtol and atol, including for values near zero.",
            ],
            "sections": [
                {
                    "title": "Generators, seeds and streams",
                    "body": (
                        "A pseudo-random number generator is a deterministic algorithm that turns a seed into a long stream of numbers that behave, statistically, like random ones. NumPy's recommended interface is a Generator object, created by np.random.default_rng(seed) and backed by the PCG64 algorithm. The same seed gives the same stream on any computer with the same NumPy version, so a result can be rerun exactly."
                        "\n\n"
                        "The older interface, np.random.seed followed by functions such as np.random.normal, draws from one hidden global generator shared by all the code in a program. An extra draw anywhere, in a helper function or a library, shifts every number after it, so results depend on the order of unrelated code."
                        "\n\n"
                        "Three habits follow. Create one generator at the top of an analysis, from a seed you record. Pass the generator, or a seed, into each function that needs randomness, as bootstrap_means in Step 8 of the build does by taking a seed argument. For independent streams, such as simulations that run in parallel, derive child generators with rng.spawn(n) or np.random.SeedSequence(seed).spawn(n), which NumPy designs for exactly this purpose, rather than sharing one generator between them."
                    ),
                },
                {
                    "title": "How NaN behaves",
                    "body": (
                        "NaN, \"not a number\", is a special floating-point value defined by the IEEE 754 standard. It is the result of undefined operations such as 0/0, and by convention it also marks missing data. Three properties matter:"
                        "\n\n"
                        "- It propagates: almost any arithmetic involving NaN gives NaN, so one missing value turns a sum, a mean or a matrix product into NaN."
                        "\n"
                        "- It is unordered: every comparison with NaN is False, including NaN == NaN, while NaN != NaN is True. Never test for it with ==; use np.isnan(x), or pd.isna for pandas objects."
                        "\n"
                        "- It is a float: an integer array cannot hold it, and None placed in a NumPy array turns the array into the slow object dtype."
                        "\n\n"
                        "Handling NaN is a decision, not a reflex. Propagating it is honest when the answer is genuinely unknown. Skipping it with np.nanmean, np.nansum or np.nanstd is reasonable when values are missing for reasons unrelated to their size. Filling it with a constant or a mean makes the data look complete and shrinks their spread, so record that you did it. In every case, count the missing values first: the count is part of the result."
                    ),
                },
                {
                    "title": "Why 0.1 + 0.2 is not 0.3",
                    "body": (
                        "A float64 stores a number as a binary fraction with 53 significant bits, multiplied by a power of two. Fractions whose denominator is a power of two, such as 0.5 or 0.375, are stored exactly; most decimal fractions, such as 0.1, are not, and are stored as the nearest representable value. The gap between 1 and the next larger float64 is machine epsilon, 2.220446049250313e-16, and each arithmetic operation can introduce a relative error of up to half of it."
                        "\n\n"
                        "These errors are tiny, and they accumulate. Adding 0.1 ten times gives 0.9999999999999999, not 1.0, and (0.1 + 0.2 + 0.3) / 3 gives 0.20000000000000004. Order matters too: floating-point addition is not associative, so two correct programs that sum the same numbers in different orders can disagree in the last digits."
                        "\n\n"
                        "Subtracting nearly equal large numbers loses the most. (1e16 + 1) - 1e16 is 0, because 1e16 + 1 cannot be represented and rounds back to 1e16. Formulas that subtract large, similar quantities, such as the one-pass variance E[x²] − E[x]², can lose all their accuracy this way, which is why careful code centres the data first or uses Welford's algorithm."
                    ),
                },
                {
                    "title": "Comparing with a tolerance",
                    "body": (
                        "Because exact equality is fragile, compare floats with a tolerance. NumPy's rule, used by np.isclose and np.allclose, is"
                        "\n\n"
                        "    |a − b| ≤ atol + rtol × |b|"
                        "\n\n"
                        "with defaults rtol = 1e-05 and atol = 1e-08. The relative part scales with the size of the numbers, so 1,000,000 and 1,000,005 count as close. The absolute part handles values near zero, where any relative tolerance shrinks to nothing. The rule is asymmetric, measured against b, so put the expected value second."
                        "\n\n"
                        "Choose the tolerances for the quantity. The default atol = 1e-08 makes 1e-9 \"close\" to 0, which is wrong if the values are probabilities of rare events or measurements in small units: set atol to a scale that matters, or to 0 for a purely relative test. In tests, np.testing.assert_allclose, whose defaults are rtol = 1e-07 and atol = 0, raises an informative error instead of returning False."
                        "\n\n"
                        "The isclose you write in Step 8 of the build implements this rule and agrees with NumPy's on the awkward cases: NaN is never close to anything, and two equal infinities are close because they are exactly equal."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a repeatable simulation and an honest comparison",
                "body": (
                    "Simulate 10,000 rolls of a fair die with rng = np.random.default_rng(7) and rng.integers(1, 7, size=10_000). The share of sixes is 0.169. Run it again with seed 7 and the share is 0.169 again, roll for roll; with seed 8 it is 0.1621. Neither is wrong. The theoretical share is 1/6 ≈ 0.1667, and the standard error of a share from 10,000 rolls is √(1/6 × 5/6 / 10,000) ≈ 0.0037, so the two seeds land 0.6 and 1.2 standard errors from it. A seed makes a run repeatable; it does not make it representative, which is why careful studies report results over several seeds."
                    "\n\n"
                    "Next, six heights in metres with one missing: [1.62, 1.75, NaN, 1.80, 1.68, 1.71]. np.mean returns NaN; np.nanmean returns 1.712, the mean of the 5 recorded values. Report it as \"mean 1.712 m, from 5 of 6 people\"."
                    "\n\n"
                    "Finally, the computed mean of [0.1, 0.2, 0.3] is 0.20000000000000004. The test mean == 0.2 is False, although the error is only 2.8e-17, while np.isclose(mean, 0.2) is True, which is the comparison you meant."
                ),
            },
            "code": {
                "title": "Seeds, NaN and tolerances",
                "source": _CODE_RANDOM,
                "explanation": "Two generators seeded with 2024 roll the same five dice, [2, 5, 1, 2, 2]. After one unrelated draw, the shared generator returns [0.822, 0.33, −1.303], while a fresh generator with the same seed returns [0.346, 0.822, 0.33]: the extra draw shifted the stream. The mean of [2, NaN, 4] is nan, nanmean gives 3.0, and nan == nan is False. Ten additions of 0.1 give 0.9999999999999999, which isclose accepts; machine epsilon is 2.220446049250313e-16; (1e16 + 1) - 1e16 is 0.0; and 1e-9 counts as close to 0 until atol drops to 1e-12.",
            },
            "practice": [
                "In Step 8 of the build notebook, run bootstrap_means on the waiting times with seeds 0, 1 and 2 and 2,000 resamples each; report the three 95% intervals and explain why they differ slightly.",
                "Apply nan_mean_columns from Step 8 to a table in which one column is entirely NaN; predict what happens, run it, and decide what your function should return instead.",
                "With isclose from Step 8, find two numbers a and b for which isclose(a, b) and isclose(b, a) disagree, and explain the asymmetry from the formula.",
                "Rewrite a function that calls np.random.normal after np.random.seed(0) so that it takes a seed argument and creates its own generator, and show that an extra random draw elsewhere no longer changes its output.",
            ],
            "build_step": 8,
        },
    ],
    "references": [
        {"title": "NumPy absolute beginner tutorial", "url": "https://numpy.org/doc/stable/user/absolute_beginners.html"},
        {"title": "NumPy broadcasting rules", "url": "https://numpy.org/doc/stable/user/basics.broadcasting.html"},
        {"title": "Python Data Science Handbook: NumPy", "url": "https://jakevdp.github.io/PythonDataScienceHandbook/02.00-introduction-to-numpy.html"},
    ],
    "capstone": None,
    "notebook_title": "Arrays from the ground up",
    "from_scratch": {
        "title": "Build a mini ndarray",
        "summary": (
            "You build a working n-dimensional array, MiniArray, from a flat Python list and three pieces of bookkeeping (a shape, strides and an offset), and teach it to reshape, transpose and slice as views, to broadcast and compute element-wise, to reduce along an axis, to filter with boolean masks and to multiply matrices; then you time it against Python loops and NumPy, and finish with seeded sampling, missing values and floating-point tolerance. NumPy is the judge throughout: every result is compared with NumPy's."
            "\n\n"
            "Writing the machinery yourself turns NumPy's rules into consequences you can predict: why some operations share memory and others copy, why (3,) and (3, 1) broadcast so differently, what axis=0 removes, and where the speed of vectorised code comes from. You need Python functions, lists, tuples and loops, and enough NumPy to create an array; each step is prepared by one lesson of this course."
        ),
        "notebook": {
            "path": "numpy-fundamentals/build_from_scratch.ipynb",
            "title": "Build it from scratch: a mini ndarray",
            "description": "A guided notebook in eight steps with 22 functions to write, each checked against a hidden reference and against NumPy: strides and flat indexing, views, broadcasting, reductions, masks, matrix multiplication with a timing study, and seeded sampling, missing values and tolerances, ending with an analysis run on the mini array, 80 randomised checks against NumPy and three further exercises.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Buffers, shapes and strides",
                "goal": "See an array as a flat buffer plus a shape, strides and an offset, compute C-order strides and element positions, and wrap them in a MiniArray class that every later step extends.",
                "you_write": [
                    "c_strides(shape, itemsize)",
                    "element_offset(index, strides, offset=0)",
                    "unravel(flat, shape)",
                ],
                "check": "c_strides((2, 3, 4), 8) gives NumPy's (96, 32, 8); element (1, 2, 3) sits at element 23 (byte 184); and unravel agrees with np.unravel_index at all 24 positions of a (2, 3, 4) array.",
            },
            {
                "title": "Reshape and transpose without copying",
                "goal": "Reshape and transpose by changing only the bookkeeping, and find out when a reshape cannot be a view.",
                "you_write": [
                    "resolve_shape(size, new_shape)",
                    "permute_parts(shape, strides, axes)",
                    "is_contiguous(shape, strides)",
                ],
                "check": "resolve_shape(24, (2, -1, 3)) gives (2, 4, 3) and (5, -1) gives None; moving the last axis of a (2, 3, 4) array to the front gives shape (4, 2, 3) and element strides (1, 12, 4), as in NumPy; a transposed matrix is not contiguous, so the mini array refuses to reshape it while NumPy silently copies.",
            },
            {
                "title": "Slices are views, fancy indexing copies",
                "goal": "Describe a basic slice by a new offset, stride and length, and gather fancy-indexed rows into a new buffer.",
                "you_write": [
                    "slice_parts(shape, strides, offset, axis, start, stop, step)",
                    "take_rows(a, rows)",
                ],
                "check": "x[1::2, :] of a 4 × 6 array is the view ((2, 6), (12, 1), 6) and x[:, ::-2] is ((4, 3), (6, -2), 5), matching NumPy's strides and offsets; writing 999 into take_rows' result leaves the original element at 12.0.",
            },
            {
                "title": "Broadcasting and element-wise operations",
                "goal": "Implement NumPy's broadcasting rules with zero strides, and build the element-wise engine behind +, -, *, / and the comparisons.",
                "you_write": [
                    "broadcast_shape(shape_a, shape_b)",
                    "broadcast_strides(shape, strides, target_shape)",
                    "elementwise(op, a, b)",
                ],
                "check": "(2, 1, 4) with (3, 1) broadcasts to (2, 3, 4) and (3,) with (3, 4) gives None; a 3-vector read as 4 rows has strides (0, 1); the column [[1], [2], [3]] times [1, 10, 100, 1000] gives a 3 × 4 table whose last row is [3, 30, 300, 3000].",
            },
            {
                "title": "Reductions along an axis",
                "goal": "Reduce along any axis, including negative ones, with and without keepdims, and use reductions that broadcast back.",
                "you_write": [
                    "normalise_axis(axis, ndim)",
                    "sum_axis(a, axis, keepdims=False)",
                    "mean_axis(a, axis, keepdims=False)",
                ],
                "check": "Summing a (2, 3, 4) array over axes 0, 1 and 2 gives shapes (3, 4), (2, 4) and (2, 3), equal to NumPy's; the weekly totals of three shops are [49, 52, 52, 55], and the shop means [13, 31, 8] centre every column to 0.",
            },
            {
                "title": "Boolean masks",
                "goal": "Select and choose elements with boolean masks, and combine conditions with & and | correctly.",
                "you_write": [
                    "mask_select(a, mask)",
                    "where(mask, x, y)",
                ],
                "check": "The sales above 12 are [30, 15, 28, 35, 14, 31], as with NumPy's x[x > 12]; (x > 10) & (x < 30) matches 5 of 12 values, [4, 1, 0] per shop; and the unparenthesised version raises an error.",
            },
            {
                "title": "Matrix multiplication and a timing study",
                "goal": "Multiply matrices with three Python loops and with broadcasting plus a reduction, then time both against NumPy's @ and estimate how each grows with size.",
                "you_write": [
                    "matmul_loops(A, B)",
                    "matmul_broadcast(A, B)",
                    "growth_exponent(sizes, times)",
                ],
                "check": "The loops give [[19, 22], [43, 50]] for the 2 × 2 example and X.T @ X by broadcasting is [[9, 12, 15], [12, 17, 22], [15, 22, 29]]; on the authoring computer the loops grew with an exponent of about 2.9 and were over 2,000 times slower than @ at n = 64, and broadcasting two 1000 × 1000 matrices would need an 8 GB block.",
            },
            {
                "title": "Seeded sampling, missing values and tolerances",
                "goal": "Draw reproducible bootstrap resamples from a seed, average columns while ignoring NaN, and compare floats with NumPy's tolerance rule.",
                "you_write": [
                    "bootstrap_means(x, n_resamples, seed)",
                    "nan_mean_columns(X)",
                    "isclose(a, b, rtol=1e-05, atol=1e-08)",
                ],
                "check": "Seed 0 reproduces all 2000 bootstrap means of 40 waiting times, with a 95% interval of [3.33, 6.09] around a mean of 4.63; the column means ignoring NaN are [22.33, 4.33], as with np.nanmean; and isclose agrees with np.isclose on all seven test pairs, including NaN and infinity.",
            },
        ],
        "outcome": "A mini ndarray written from scratch that agreed with NumPy on all 80 randomised checks over 40 fresh seeds and reproduced np.cov for a 7 × 4 table of temperatures; on the authoring computer it was about 60 times slower than NumPy on that small analysis, and three nested Python loops were over 2,000 times slower than @ for 64 × 64 matrices.",
    },
}
