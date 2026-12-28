"""Course 5: Python Programming for Data Science.

See ``datascience.academy.ml_courses`` for the lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic. The lessons' worked examples and
the from-scratch build use the order and customer files of
``notebooks/python-for-data-science/build_from_scratch.ipynb``.
"""

from __future__ import annotations

_CODE_TYPES = r'''raw = ["12", "7", "", "100"]                 # a column as it arrives from a CSV file
print("types:", [type(v).__name__ for v in raw])
print("max of the strings:", repr(max(raw)), "| sorted:", sorted(raw))
print("'+' joins strings:", raw[0] + raw[1], "| '*' repeats them:", raw[1] * 3)

numbers = [int(v) for v in raw if v != ""]
print("as ints:", numbers, "| max", max(numbers), "| sum", sum(numbers))

try:
    total = "12" + 7
except TypeError as error:
    print("TypeError:", error)

for text in ["False", "0", ""]:
    print(f"bool({text!r}) = {bool(text)}")   # only the empty string is falsy

x = 0.1 + 0.2
print("0.1 + 0.2 =", x, "| int(2.9) =", int(2.9), "| round(2.5) =", round(2.5), "| True + True =", True + True)

a = [1, 2]
b = a                                     # a second name for the same list object
b.append(3)
print("a after b.append(3):", a, "| a is b:", a is b)
'''

_CODE_STRINGS = r'''import unicodedata

def clean_name(name):
    """'  Unit Price (GBP) ' -> 'unit_price_gbp'"""
    kept = "".join(ch if ch.isalnum() else " " for ch in name.strip().lower())
    return "_".join(kept.split())

header = ["  Customer ID", "Unit Price (GBP) ", "paid?"]
print([clean_name(h) for h in header])

regions = {"north": 3, "south": 5, "east": 2}
labels = ["North", "south ", "EAST", " north", "West"]
print("raw matches:", sum(label in regions for label in labels))
print("normalised matches:", sum(label.strip().lower() in regions for label in labels))

composed, decomposed = "Zo\u00eb", "Zoe\u0308"           # the same name typed two ways
print(composed, decomposed, "| equal:", composed == decomposed, "| lengths:", len(composed), len(decomposed))
print("after NFC normalisation:", unicodedata.normalize("NFC", decomposed) == composed)

line = '1001,"Pens, blue",3'
print("split(','):", line.split(","), "->", len(line.split(",")), "fields, not 3")
upper = line.upper()
print("methods return new strings:", upper[5:16], "| the original:", line[5:16])

price, name, share = 2.5, "Pens", 0.1234
print(f"[{name:<8}] [{price:>7.2f}] [{share:.1%}] [{1234567.891:,.2f}] [{name!r}]")
'''

_CODE_CONTAINERS = r'''rows = [["C01", "North", 7.5], ["C02", "South", 4.2], ["C01", "North", 12.0]]
header = ["customer", "region", "revenue"]
columns = {name: [row[i] for row in rows] for i, name in enumerate(header)}
print(columns)
print("total revenue from one column:", sum(columns["revenue"]))

totals = {}
for customer, region, revenue in rows:
    key = (customer, region)                      # a tuple: fixed, so it can be a key
    totals[key] = totals.get(key, 0) + revenue
print(totals)
try:
    {["C01", "North"]: 1}
except TypeError as error:
    print("a list as a key:", error)

values = [None, None, 3, None, 5]
for v in values:                                  # removing while iterating skips elements
    if v is None:
        values.remove(v)
print("after the buggy loop:", values)
values = [None, None, 3, None, 5]
print("with a comprehension:", [v for v in values if v is not None])

a = {"region": "North", "ids": [1, 2]}
b = dict(a)                                       # a shallow copy: a new dict, the same inner list
b["region"] = "South"
b["ids"].append(3)
print("a after changing b:", a)
'''

_CODE_CONDITIONALS = r'''import math

print("0.1 + 0.2 == 0.3:", 0.1 + 0.2 == 0.3, "| math.isclose:", math.isclose(0.1 + 0.2, 0.3))
quantities = [3, 0, None, 2]
print("missing by `not q`:", sum(1 for q in quantities if not q), "| by `q is None`:", sum(1 for q in quantities if q is None))

def check_order(order):
    """Guard clauses: return the first problem found, or None if the order is valid."""
    if order.get("quantity") is None:
        return "missing quantity"
    if not 1 <= order["quantity"] <= 100:
        return f"quantity {order['quantity']} outside 1..100"
    if order.get("unit_price") is None or order["unit_price"] <= 0:
        return "price must be positive"
    return None

orders = [{"id": 1, "quantity": 3, "unit_price": 2.5}, {"id": 2, "quantity": None, "unit_price": 4.2},
          {"id": 3, "quantity": 500, "unit_price": 1.0}, {"id": 4, "quantity": 1, "unit_price": 0}]
for order in orders:
    print(order["id"], check_order(order) or "ok")

def size_band(quantity):
    if quantity is None:
        return "unknown"
    elif quantity >= 5:
        return "large"
    elif quantity >= 2:
        return "medium"
    return "small"

print([size_band(q) for q in [None, 1, 2, 5, 7]])
print("nan == nan:", float("nan") == float("nan"), "| None == 0:", None == 0)
'''

_CODE_LOOPS = r'''orders = [("C01", 7.5), ("C02", 4.2), ("C01", 12.0), ("C03", 11.5), ("C01", 16.8)]
totals = {}
for customer, revenue in orders:                  # one pass, one accumulator per group
    totals[customer] = totals.get(customer, 0) + revenue
print(totals)

n, m = 1000, 200                                  # join 1,000 orders to 200 customers
left = [f"C{i % m:03d}" for i in range(n)]
right = [f"C{j:03d}" for j in range(m)]
comparisons = sum(1 for key in left for other in right)          # what nested loops do
index = {key: j for j, key in enumerate(right)}
found = sum(1 for key in left if key in index)
print(f"nested loops: {comparisons:,} comparisons | dict index: {m} inserts + {n:,} lookups, {found:,} found")

copied, result = 0, []
for i in range(1000):
    copied += len(result)                         # result + [i] copies every existing element
    result = result + [i]
print(f"elements copied by `result = result + [i]` for 1,000 rows: {copied:,}")

class Countdown:
    """Any object can be iterated if it defines __iter__ and __next__."""
    def __init__(self, start):
        self.n = start
    def __iter__(self):
        return self
    def __next__(self):
        if self.n == 0:
            raise StopIteration
        self.n -= 1
        return self.n + 1
print(list(Countdown(3)), "| zip:", list(zip(["a", "b", "c"], Countdown(3))), "| enumerate:", list(enumerate("xy", start=1)))
'''

_CODE_FUNCTIONS = r'''def with_tax(prices, rate=0.2):
    """Pure: returns a new list and leaves `prices` alone."""
    return [round(p * (1 + rate), 2) for p in prices]

def add_tax_in_place(prices, rate=0.2):
    """Mutates its argument: a surprise for the caller."""
    for i in range(len(prices)):
        prices[i] = round(prices[i] * (1 + rate), 2)

prices = [2.50, 4.20, 12.00]
print(with_tax(prices), with_tax(prices, rate=0.05), "| prices:", prices)
add_tax_in_place(prices)
add_tax_in_place(prices)                          # the cell was run twice
print("after two in-place calls:", prices, "| returned:", add_tax_in_place([1.0]))

def remember(item, seen=[]):                      # the default list is created once, at def time
    seen.append(item)
    return seen

def remember_fixed(item, seen=None):
    seen = [] if seen is None else seen
    seen.append(item)
    return seen

print(remember("a"), remember("b"), "|", remember_fixed("a"), remember_fixed("b"))

orders = [("C02", 4.2), ("C01", 16.8), ("C03", 11.5), ("C01", 7.5)]
print(sorted(orders, key=lambda order: order[0]))              # stable: C01's orders keep their order
print(sorted(orders, key=lambda order: order[1], reverse=True)[:2], "| max:", max(orders, key=lambda order: order[1]))
'''

_CODE_COMPREHENSIONS = r'''lines = ["3", "1", "NA", "5", "", "2"]
quantities = [int(x) for x in lines if x not in ("", "NA")]      # map and filter in one expression
squares = {q: q * q for q in quantities}                         # a dict comprehension
print(quantities, squares, "| distinct lengths:", sorted({len(x) for x in lines}))

def read_quantities(text_lines):
    """A generator: yields one quantity at a time, so memory use stays constant."""
    for text in text_lines:
        if text in ("", "NA"):
            continue
        yield int(text)

stream = read_quantities(lines)
print("first:", next(stream), "| rest:", list(stream), "| again:", list(stream))

numbers = (int(x) for x in lines if x.isdigit())                 # a generator expression
print("sum:", sum(numbers), "| sum again:", sum(numbers))

def running_mean(values):
    count, total = 0, 0.0
    for value in values:
        count, total = count + 1, total + value
        yield total / count

print("running means:", list(running_mean(read_quantities(lines))))
squares_of_ten_million = (i * i for i in range(10_000_000))      # nothing is computed yet
print("first three:", [next(squares_of_ten_million) for _ in range(3)])
'''

_CODE_ERRORS = r'''def to_number(text, row):
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"row {row}: {text!r} is not a number") from None
problems, numbers = [], []
for row, text in enumerate(["2.50", "4.20", "12,00", "5.75", "n/a"], start=1):
    try:
        numbers.append(to_number(text, row))
    except ValueError as error:
        problems.append(str(error))
print(numbers)
print(problems)

def careless_mean(xs):
    try:
        return sum(xs) / len(xz)                  # a typo: NameError
    except:                                       # a bare except hides it
        return 0.0
def careful_mean(xs):
    try:
        return sum(xs) / len(xs)
    except ZeroDivisionError:                     # only the failure we expect
        return None
print("careless:", careless_mean([1.0, 2.0]), "| careful:", careful_mean([1.0, 2.0]), careful_mean([]))
try:
    careful_mean(["1", "2"])
except TypeError as error:
    print("not caught inside careful_mean, and rightly so:", error)
finally:
    print("finally runs either way")
'''

_CODE_MODULES = r"""import math
import math as m
import sys
import types

print("same module object:", m is math, "| cached in sys.modules:", "math" in sys.modules)
source = '''
print("running the module body")
MISSING = {"", "na", "n/a"}
def is_missing(text):
    return text is None or text.strip().lower() in MISSING
def test_is_missing():
    assert is_missing(" NA ") and not is_missing("0")
'''
module = types.ModuleType("cleaning_demo")        # a module made from source text, as import would
exec(source, module.__dict__)
sys.modules["cleaning_demo"] = module
import cleaning_demo                              # found in sys.modules: the body does not run again
import cleaning_demo as again
print("one object:", cleaning_demo is again is module)
print("its names:", sorted(name for name in vars(cleaning_demo) if not name.startswith("__")))
print("tests found:", [name for name in vars(cleaning_demo) if name.startswith("test_")])
cleaning_demo.test_is_missing()
print("is_missing('NA'):", cleaning_demo.is_missing("NA"))
del sys.modules["cleaning_demo"]

from statistics import mean

def mean(values):                                 # a later definition silently replaces the import
    return "shadowed"

print("mean([1, 2]):", mean([1, 2]))
"""

_CODE_CLASSES = r'''from dataclasses import dataclass

class Table:
    """Equal-length columns, checked once when the object is created."""
    def __init__(self, columns):
        lengths = {name: len(values) for name, values in columns.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"columns differ in length: {lengths}")
        self.columns = {name: list(values) for name, values in columns.items()}
    def __len__(self):
        return len(next(iter(self.columns.values()), []))
    def __repr__(self):
        return f"Table({len(self)} rows x {len(self.columns)} columns: {list(self.columns)})"
    def total(self, name):
        return sum(value for value in self.columns[name] if value is not None)
orders = Table({"order_id": [1001, 1002, 1003], "revenue": [7.5, None, 12.0]})
print(orders, "| len:", len(orders), "| revenue total:", orders.total("revenue"))
try:
    Table({"a": [1, 2], "b": [3]})
except ValueError as error:
    print("ValueError:", error)

@dataclass(frozen=True)
class AnalysisConfig:
    dataset: str
    version: int
    missing_markers: tuple = ("", "na", "n/a")
    def __post_init__(self):
        if self.version < 1:
            raise ValueError("version numbers start at 1")
config = AnalysisConfig("orders.csv", 3)
print(config, "| equal by value:", config == AnalysisConfig("orders.csv", 3))
'''

_CODE_FILES = r'''import csv
import io

text = "name,city\nZoë,Köln\n"
utf8, legacy = text.encode("utf-8"), text.encode("cp1252")
print(len(text), "characters:", len(utf8), "bytes in UTF-8,", len(legacy), "in cp1252")
print("UTF-8 bytes decoded as cp1252:", utf8.decode("cp1252").splitlines()[1])
try:
    legacy.decode("utf-8")
except UnicodeDecodeError as error:
    print("cp1252 bytes decoded as UTF-8:", error.reason, "at byte", error.start)

with io.TextIOWrapper(io.BytesIO(utf8), encoding="utf-8", newline="") as handle:   # a file in memory
    rows = list(csv.reader(handle))
print(rows, "| closed after the with block:", handle.closed)

buffer = io.StringIO(newline="")
writer = csv.writer(buffer)                       # csv's default line ending is \r\n
writer.writerow(["id", "note"])
writer.writerow([1, 'Leave at\nreception, "please"'])
print(repr(buffer.getvalue()))

bom_text = "\ufeffid,name\n".encode("utf-8")        # some spreadsheet exports start with a BOM
print("utf-8:", repr(bom_text.decode("utf-8").split(",")[0]), "| utf-8-sig:", repr(bom_text.decode("utf-8-sig").split(",")[0]))
print("errors='replace':", legacy.decode("utf-8", errors="replace").splitlines()[1])
'''

_CODE_TESTING = r'''def mean(values):
    present = [v for v in values if v is not None]
    return sum(present) / len(present)

def test_mean_happy_path():
    assert mean([2, 4, 6]) == 4

def test_mean_skips_missing():
    assert mean([2, None, 4]) == 3, "None should be skipped"

def test_mean_of_nothing_is_none():
    assert mean([None]) is None, "the mean of no values should be None"

def run(namespace):
    results = {}
    for name in sorted(namespace):
        if name.startswith("test_") and callable(namespace[name]):
            try:
                namespace[name]()
                results[name] = "pass"
            except AssertionError as error:
                results[name] = f"fail: {error}"
            except Exception as error:
                results[name] = f"error: {type(error).__name__}: {error}"
    return results

for name, outcome in run(globals()).items():
    print(f"{name:<30} {outcome}")
def mean(values):                                 # the fix, found by the failing edge case
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None
print("after the fix:", run(globals()))
'''

SPEC = {
    "number": 5,
    "id": "python-for-data-science",
    "title": "Python Programming for Data Science",
    "level": "Fundamental",
    "track": "Programming",
    "description": (
        "A practical first programming course. You will write functions, control flow, loops, small classes and error handling, and learn to structure an analysis script so it can be rerun and read by someone else."
    ),
    "prerequisites": [
        "None; no prior programming required.",
    ],
    "prerequisite_courses": [],
    "outcomes": [
        "Write and call functions with clear inputs and outputs",
        "Use lists, dictionaries, loops and comprehensions appropriately",
        "Read and write files and handle common errors",
        "Structure a small analysis as reusable modules rather than one long cell",
    ],
    "lesson_topics": [
        # ── 1 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Variables and types",
            "definition": "A variable binds a name to an object, and the object's type determines which operations are valid.",
            "application": (
                "Checking type and value at the boundary of a dataset catches silent string-versus-number errors early."
            ),
            "pitfall": "Relying on implicit coercion hides bugs such as concatenating text and numbers.",
            "objectives": [
                (
                    "Predict what +, *, max and sorted do with values of type str, int, float and bool, and say which of them raise a TypeError."
                ),
                (
                    "Explain how two names can refer to one object, and show it with the is operator and a list method that changes the object."
                ),
                (
                    "Convert a column of CSV strings to int, float, bool or str with one rule per column, as infer_type and convert_value do in Step 5 of the build."
                ),
            ],
            "sections": [
                {
                    "title": "Names, objects and types",
                    "body": (
                        "In Python every value is an object, and every object has a type that never changes: 12 is an int, 12.0 a float, \"12\" a str and True a bool. A variable is a name bound to an object by assignment. After quantity = 12 the name quantity refers to the int object 12; the name itself has no type. Assign quantity = \"twelve\" and the same name now refers to a string. This is what it means for Python to be dynamically typed: types belong to objects, not to names."
                        "\n\n"
                        "Because names refer to objects, two names can refer to the same object. After b = a, where a is a list, the call b.append(3) changes the one list that both names see, so a shows the new element too, and a is b is True. The operator is asks \"the same object?\", while == asks \"equal values?\". For numbers and strings the difference rarely matters, because they cannot be changed in place. For lists and dictionaries, which can, it matters a great deal, and the lesson on lists, tuples and dictionaries returns to it."
                        "\n\n"
                        "The built-in type(x) returns the type of an object, and isinstance(x, int) tests it. In data work the most useful question about types is a simple one, asked at the moment a column is read: what type are its values, and is that the type the analysis needs?"
                    ),
                },
                {
                    "title": "The five kinds of value in a data file",
                    "body": (
                        "Almost every value in a tabular file ends up as one of four types, plus a marker for \"no value\":"
                        "\n\n"
                        "- int: whole numbers of any size. Python integers never overflow; 2 to the power 100 is computed exactly."
                        "\n"
                        "- float: binary floating-point numbers with about 15 to 17 significant decimal digits. Most decimal fractions are stored approximately, so 0.1 + 0.2 is 0.30000000000000004. int(2.9) truncates to 2, and round(2.5) is 2, because Python rounds halves to the even neighbour."
                        "\n"
                        "- str: text. + joins strings and * repeats them, and strings compare character by character."
                        "\n"
                        "- bool: True and False. They behave as the integers 1 and 0 in arithmetic, so True + True is 2 and the sum of a bool column counts its true values."
                        "\n"
                        "- None: the absence of a value, of type NoneType. The build's toolkit uses it as its single missing value."
                        "\n\n"
                        "The type decides which operations are valid. \"12\" + 7 raises TypeError: can only concatenate str (not \"int\") to str, and comparing a string with a number using < raises a TypeError as well. These errors are helpful: the program stops at the line that mixed the types. The dangerous cases are the operations that are valid for the wrong type, and they are the subject of the next section."
                    ),
                },
                {
                    "title": "Operations that succeed on the wrong type",
                    "body": (
                        "A column read from a CSV file is a column of strings, and many operations on strings succeed and return a plausible answer. None of these raises an error:"
                        "\n\n"
                        "- max([\"12\", \"7\", \"100\"]) is \"7\", because \"7\" sorts after \"1\"; sorted puts \"100\" before \"12\" and both before \"7\"."
                        "\n"
                        "- \"3\" * 2 is \"33\", and \"12\" + \"7\" is \"127\"."
                        "\n"
                        "- bool(\"False\") is True: every non-empty string is true, whatever it says."
                        "\n"
                        "- int(\"01234\") is 1234: the leading zero of a postcode or product code is lost, and two different codes can become equal."
                        "\n"
                        "- float(\"nan\") and float(\"inf\") succeed, so a person called Nan or a code \"INF\" can turn into a special number."
                        "\n\n"
                        "Each produces a wrong value without a message, and the wrong value travels on into totals, charts and decisions. The cure is not to be careful at every use; it is to convert once, deliberately, as soon as the data is read, and to check the result. After conversion the helpful errors come back: adding None to a number raises a TypeError, and sorting a numeric column sorts by value."
                    ),
                },
                {
                    "title": "Deciding a column's type at the boundary",
                    "body": (
                        "The boundary of an analysis is the place where outside data enters it, usually the line that reads a file. Converting there, and only there, keeps every later function simple: it can assume that quantity holds ints or None, never strings."
                        "\n\n"
                        "Decide the type per column, not per value. If each value were converted on its own, a column holding \"1\" and \"2.5\" would contain an int and a float, and a column holding \"01234\" and \"10115\" would contain a string and an int. Step 5 of the build therefore looks at all the present values of a column and tries the types in a fixed order, from the most specific to the most general:"
                        "\n\n"
                        "1. int, if every present value is a whole number and none is a zero-padded code such as 01234;"
                        "\n"
                        "2. float, if every present value is a finite number;"
                        "\n"
                        "3. bool, if every present value is true, false, yes or no, in any capitals;"
                        "\n"
                        "4. str otherwise."
                        "\n\n"
                        "Missing values are skipped when deciding and become None afterwards, so a column of whole numbers with one NA is still an int column. pandas makes a different choice for the same column: its NumPy integer type has no missing value, so read_csv stores such a column as float64 and writes NaN for the gap. Both choices are reasonable; what matters is knowing which one your tools made."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one column, four kinds of mistake",
                "body": (
                    "The quantity column of the build's order file arrives as eight strings: 3, 1, 1, NA, 5, 1, 2 and 4. Before conversion, every summary of it is wrong in its own way."
                    "\n\n"
                    "max returns \"NA\". Strings compare by character code, and the code of N is 78 while the digits 0 to 9 have codes 48 to 57, so any string starting with a letter beats any number. sorted puts \"NA\" last for the same reason. Adding the seven numeric strings with + gives \"3115124\", a seven-character string, not a quantity. And \"3\" * 2 is \"33\"."
                    "\n\n"
                    "After conversion with the rule of Step 5, the column is [3, 1, 1, None, 5, 1, 2, 4]. The missing value is visible as None and is skipped explicitly. The 7 known quantities add up to 17, and their mean is 17 / 7 ≈ 2.43 units per order."
                    "\n\n"
                    "The price column shows the same problem with decimals. As strings, max([\"2.50\", \"4.20\", \"12.00\", \"5.75\"]) is \"5.75\" and sorted puts \"12.00\" first, because \"1\" comes before \"2\". As floats the largest price is 12.0. And the customers' postcode column shows the opposite danger: converting \"01234\" with int gives 1234, so Step 5 keeps the whole column as text."
                ),
            },
            "code": {
                "title": "The same values as strings and as numbers",
                "source": _CODE_TYPES,
                "explanation": (
                    "As strings, the largest of \"12\", \"7\", \"\" and \"100\" is '7', sorted gives ['', '100', '12', '7'], + gives 127 and * gives 777. Converted, the numbers are [12, 7, 100], with maximum 100 and sum 119. Mixing types raises TypeError: can only concatenate str (not \"int\") to str. bool('False') and bool('0') are both True. The last lines show 0.30000000000000004, int(2.9) = 2, round(2.5) = 2, True + True = 2, and that after b = a, appending through b changes a: a is b is True."
                ),
            },
            "practice": [
                (
                    "Predict, then check in Python: max([\"9\", \"10\", \"100\"]), sorted([\"9\", \"10\", \"100\"]), \"9\" * 2 and int(\"0042\"). Explain each result in one sentence."
                ),
                (
                    "In Step 5 of the build notebook, call infer_type on [\"1\", \"0\", \"1\"] and on [\"true\", \"1\"], explain both answers, and decide whether a column of 0s and 1s in your own data should be read as int or as bool."
                ),
                (
                    "Write column_types(table) that returns, for each column of a table from load_table, the sorted list of type names it contains, and confirm that every column of the orders holds one type plus, at most, NoneType."
                ),
                (
                    "Find three strings for which float(text) succeeds but which your data should not accept as numbers, and check how is_float_text in Step 5 treats each."
                ),
            ],
            "build_step": 5,
        },
        # ── 2 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Strings and formatting",
            "definition": "Strings are immutable sequences of characters with methods for searching, splitting and formatting.",
            "application": (
                "Cleaning column names and parsing labels are string operations that often determine whether a join succeeds."
            ),
            "pitfall": "String comparison is case- and whitespace-sensitive unless explicitly normalised.",
            "objectives": [
                (
                    "Clean labels and column names with strip, lower, split and join, so that values that mean the same thing compare as equal."
                ),
                (
                    "Explain why line.split(\",\") breaks quoted CSV fields, and trace the two-state reader of Step 1 of the build character by character."
                ),
                (
                    "Format numbers for a report with f-strings, choosing the width, alignment, decimal places, thousands separator and percentage sign."
                ),
            ],
            "sections": [
                {
                    "title": "Text is a sequence of characters",
                    "body": (
                        "A string is a sequence of Unicode characters, and most of what you can do with a list you can do with a string. text[0] is the first character, text[-1] the last, text[2:5] the characters at positions 2, 3 and 4, and len(text) the number of characters. A for loop visits the characters one at a time, which is exactly what the CSV reader of Step 1 does."
                        "\n\n"
                        "Strings are immutable: no operation changes a string in place. line.upper() returns a new, upper-case string and leaves line as it was, so the result must be assigned to a name to be kept. Forgetting this is a common slip, as in calling name.strip() on a line of its own, which does nothing useful."
                        "\n\n"
                        "A character is not always what you see. The name Zoë can be stored as three code points, Z, o and the single character ë, or as four, with a plain e followed by a combining diaeresis. Both print identically, yet they compare as unequal and have different lengths, 3 and 4. Text copied from different systems mixes the two forms, so labels that look the same can fail to match in a join. unicodedata.normalize(\"NFC\", text) converts text to the composed form, and applying it to both sides makes them equal again."
                    ),
                },
                {
                    "title": "Cleaning labels and names",
                    "body": (
                        "Most string cleaning in data work combines a few methods:"
                        "\n\n"
                        "- strip() removes whitespace at both ends, but not inside the string; lstrip() and rstrip() remove it at one end."
                        "\n"
                        "- lower() converts to lower case. casefold() goes further for some languages; the German ß becomes ss, so \"Straße\".casefold() equals \"strasse\"."
                        "\n"
                        "- split() with no argument splits on runs of whitespace and drops empty pieces, so \"  New   York \".split() is [\"New\", \"York\"]. split(\" \") splits at every single space and keeps the empty strings between neighbouring spaces."
                        "\n"
                        "- \"_\".join(parts) glues a list of strings together with a separator."
                        "\n"
                        "- replace(old, new), startswith(prefix) and find(sub) search and substitute."
                        "\n\n"
                        "A clean column name is a small pipeline of these: strip, lower-case, turn every character that is not a letter or digit into a space, split, and join with underscores. \"  Unit Price (GBP) \" becomes unit_price_gbp."
                        "\n\n"
                        "The rule for comparisons is to normalise both sides in the same way. A lookup table keyed by \"North\" will not find \"north \", and a join on region then silently loses rows. Normalising the labels in one place, before any comparison, is cheaper than discovering the lost rows in a report."
                    ),
                },
                {
                    "title": "Why split(\",\") is not a CSV reader",
                    "body": (
                        "A CSV field that contains a comma, a double quote or a line break is wrapped in double quotes, and a double quote inside such a field is written twice. So the product name Pens, blue (pack of 10) is stored as \"Pens, blue (pack of 10)\", and Stapler \"Heavy Duty\" as \"Stapler \"\"Heavy Duty\"\"\". A comma is a separator only outside quotes, and line.split(\",\") cannot know the difference: it cuts the first name in two and keeps the quote characters of the second."
                        "\n\n"
                        "A reader that respects quotes walks along the line one character at a time and remembers a single fact, whether it is inside quotes:"
                        "\n\n"
                        "    outside: a quote at the start of a field opens quotes; a delimiter ends the field; anything else is text"
                        "\n"
                        "    inside: two quotes in a row are one literal quote; a single quote closes quotes; anything else, even a comma, is text"
                        "\n\n"
                        "A program that keeps a small piece of state like this and updates it at every step is called a state machine. Step 1 of the build implements this one in about twenty lines as split_csv_line, and then compares it with Python's csv module on 2,000 random lines made of the characters a, b, space, comma and quote, many of them malformed; the two readers agree on all 2,000."
                    ),
                },
                {
                    "title": "Formatting numbers for people",
                    "body": (
                        "An f-string, a string literal with an f in front, evaluates the expressions in its braces and formats them. After a colon comes a format specification:"
                        "\n\n"
                        "- {price:.2f} shows two decimal places: 2.50."
                        "\n"
                        "- {price:>8.2f} right-aligns in 8 characters, which lines numbers up in a column; {name:<10} left-aligns text."
                        "\n"
                        "- {total:,.2f} adds a thousands separator: 1,234,567.89."
                        "\n"
                        "- {share:.1%} multiplies by 100 and adds a percent sign: 0.1234 becomes 12.3%."
                        "\n"
                        "- {name!r} shows the repr, with quotes, which makes stray spaces visible: 'north '."
                        "\n\n"
                        "Formatting changes how a number is displayed, not the number itself. Keep full precision in the data and round only when printing, otherwise rounding errors accumulate in totals. The show_table helper of Step 3 uses the nested form {text:<{width}} to pad every value of a column to the width of the longest one."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one awkward line and six labels",
                "body": (
                    "Order 1003 of the build's order file is stored as the line 1003,C01,\"Stapler \"\"Heavy Duty\"\"\",1,12.00,no. It is 44 characters long and contains 5 commas and 6 double quotes. Here line.split(\",\") happens to return the right number of fields, 6, because the product name contains no comma, but the third field is the raw text with all its quotes, \"Stapler \"\"Heavy Duty\"\"\". The state machine of Step 1 returns Stapler \"Heavy Duty\": the outer quotes are removed and each doubled quote becomes one. On the line of order 1001 the naive split is worse: the comma inside \"Pens, blue (pack of 10)\" produces 7 fields where the header has 6."
                    "\n\n"
                    "Labels need the same care. Six region labels, North, north, \" North\", \"NORTH \", South and south, are looked up in a table whose keys are North and South. Compared as they are, only 2 of the 6 match. After strip() and lower() on the labels, and lower() on the keys, all 6 match."
                    "\n\n"
                    "Finally, a report line. With the format {product:<24}|{quantity:>4}|{price:>8.2f}|{revenue:>9.2f} the first order prints as"
                    "\n\n"
                    "    Pens, blue (pack of 10) |   3|    2.50|     7.50"
                    "\n\n"
                    "with every column a fixed width, so a table of such lines reads straight down."
                ),
            },
            "code": {
                "title": "Cleaning names and labels, and formatting numbers",
                "source": _CODE_STRINGS,
                "explanation": (
                    "The header cleans to ['customer_id', 'unit_price_gbp', 'paid']. None of the five region labels matches the lower-case keys as typed; after strip and lower, 4 match, and West correctly matches nothing. The two spellings of Zoë print alike but are unequal, with lengths 3 and 4, until NFC normalisation makes them equal. split(',') returns 4 fields for a line with 3, and upper() returns a new string while line is unchanged. The f-string pads Pens to 8 characters, right-aligns 2.50 in 7, and prints 12.3%, 1,234,567.89 and 'Pens' with its quotes."
                ),
            },
            "practice": [
                (
                    "In Step 1 of the build notebook, trace split_csv_line by hand on the line x,\"a,b\",\"say \"\"hi\"\"\",y and write down its fields, then run it and compare with csv.reader."
                ),
                (
                    "Write normalise_label(text) that strips, collapses inner runs of spaces to one, and case-folds. Count the distinct labels in [\"  New   York\", \"new york\", \"NEW YORK \", \"Newark\"] before and after."
                ),
                (
                    "Print the per-customer table of Step 7 of the build as a report with f-strings: the customer left-aligned in 10 characters and the revenue right-aligned with two decimals and a thousands separator."
                ),
                (
                    "Find two strings that print identically but are not equal in Python, and show that unicodedata.normalize makes them equal."
                ),
            ],
            "build_step": 1,
        },
        # ── 3 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Lists, tuples and dictionaries",
            "definition": (
                "Lists hold ordered mutable sequences, tuples hold fixed sequences and dictionaries map keys to values."
            ),
            "application": "A dictionary is the natural structure for column metadata or parameter settings.",
            "pitfall": "Mutating a list while iterating over it skips elements in hard-to-see ways.",
            "objectives": [
                (
                    "Choose between a list, a tuple and a dictionary for a given job, and explain why a tuple can be a dictionary key while a list cannot."
                ),
                (
                    "Convert a table between a list of rows and a dictionary of columns, checking its shape first, as rows_to_columns does in Step 3 of the build."
                ),
                (
                    "Recognise aliasing and in-place changes, including removing items from a list while looping over it, and avoid them with copies and comprehensions."
                ),
            ],
            "sections": [
                {
                    "title": "Three containers, three jobs",
                    "body": (
                        "A list holds an ordered sequence that can change: you can append, insert, remove and sort its items in place. It suits collections that grow, such as the rows read from a file or the values of one column."
                        "\n\n"
                        "A tuple holds a fixed sequence: once created, it cannot change. It suits records whose positions have a meaning, such as (\"C01\", \"North\") or the pair (table, types) that load_table returns. Unpacking reads one naturally: customer, region = key."
                        "\n\n"
                        "A dictionary maps keys to values. Looking up a key is fast however many entries there are, so a dictionary suits anything you find by name or identifier: the columns of a table by column name, a customer by id, a running total by group. d[key] raises a KeyError for a missing key, while d.get(key, default) returns the default instead."
                        "\n\n"
                        "A set, a fourth container, holds distinct items without order and answers membership questions quickly; len(set(header)) != len(header) is a one-line test for duplicate column names."
                        "\n\n"
                        "Choosing well makes code shorter. Counting with a dictionary is one line per item, counts[v] = counts.get(v, 0) + 1, while the same count with two parallel lists needs a search through one list for every item."
                    ),
                },
                {
                    "title": "Rows or columns",
                    "body": (
                        "A table can be held as a list of rows or as a dictionary of columns. A list of rows mirrors the file: each record is a list of fields, and appending a new record is cheap. But every computation on one variable must pick the same position out of every row, and nothing stops two rows from having different lengths."
                        "\n\n"
                        "A dictionary of columns, the layout of the build's toolkit and of pandas, maps each column name to the list of its values. A computation on one variable is a computation on one list: sum(table[\"quantity\"]) is the total quantity. Every column can have one type, decided once. The price is that all the lists must stay the same length, with position i of each list belonging to row i, so any operation that drops or reorders rows must do the same to every column."
                        "\n\n"
                        "The conversion is one nested comprehension:"
                        "\n\n"
                        "    {name: [row[i] for row in rows] for i, name in enumerate(header)}"
                        "\n\n"
                        "It needs two checks first, because a dictionary hides both problems. A repeated column name would make the second column silently replace the first. A row with too few fields would raise an IndexError with no row number, and a row with too many would lose its extra fields without a word. rows_to_columns in Step 3 raises a ValueError for each, with a message that names the problem."
                    ),
                },
                {
                    "title": "How a dictionary finds a key",
                    "body": (
                        "A dictionary does not search its keys one by one. It computes a number from the key, the hash, and uses it to jump almost directly to the slot where that key is stored. Looking up one key among a million takes about as long as among ten, which is why the joins and group-bys of the build use dictionaries."
                        "\n\n"
                        "This only works if a key's hash never changes while it is in the dictionary, so keys must be immutable values: strings, numbers, booleans, None and tuples of these. Lists and dictionaries cannot be keys, and {[\"C01\", \"North\"]: 1} raises TypeError: unhashable type: 'list'. A tuple is the natural key when a group is defined by several columns, as in group_indices of Step 7, where the key of a row is the tuple of its values in the key columns."
                        "\n\n"
                        "Since Python 3.7 a dictionary also remembers the order in which keys were first inserted. Iterating over it, printing it or building a table from it follows that order, so the groups of Step 7 come out in the order of their first appearance in the data, and the output of a program is the same every time it runs."
                    ),
                },
                {
                    "title": "References, copies and changes in place",
                    "body": (
                        "Assignment never copies a container. After b = a, both names refer to one list, and a change made through b is visible through a. Passing a list to a function works the same way: the function receives the caller's object, not a copy."
                        "\n\n"
                        "To get an independent container, copy it. list(a), a.copy() and a[:] copy a list; dict(d) and d.copy() copy a dictionary. These are shallow copies: the new container holds the same inner objects. After b = dict(a), replacing b[\"region\"] leaves a alone, but b[\"ids\"].append(3) changes the one list that both dictionaries share. copy.deepcopy copies the inner objects too."
                        "\n\n"
                        "Changing a list while a for loop walks over it is a classic bug. The loop keeps a position; removing an item shifts the rest one place left, so the item after each removal is skipped. Removing every None from [None, None, 3, None, 5] that way leaves [3, None, 5]. The reliable pattern is to build a new list, [v for v in values if v is not None], which is also what the toolkit's functions do: they return new tables and never change the table they were given."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the order file as rows and as columns",
                "body": (
                    "parse_csv turns the build's order file into 9 records: the header and 8 orders, each with 6 fields, 48 values in all. As rows, once the header is set aside, it is a list of 8 lists of 6 strings, and the quantity of order 1004 is rows[3][3], which only makes sense if you remember that quantity is the fourth column. As columns it is a dictionary of 6 lists of 8 values, and the same value is table[\"quantity\"][3]. After conversion the 7 known quantities add up to 17 with one call to sum on one list."
                    "\n\n"
                    "Grouping by two columns uses tuples as keys. Counting the orders per (customer_id, paid) pair with counts[key] = counts.get(key, 0) + 1 gives 6 groups, in the order in which each first appears: (C01, True) 2, (C02, True) 2, (C01, False) 1, (C03, True) 1, (C04, True) 1 and (C03, False) 1. The counts add up to the 8 orders. A list cannot play the role of the key, because lists can change and therefore have no hash."
                    "\n\n"
                    "Finally, a lookup. Checking whether C04 is a known customer with \"C04\" in a list of the 4 customer ids compares it with all 4 ids before answering no. With a dictionary keyed by customer id, it is one hash lookup however long the customer list becomes."
                ),
            },
            "code": {
                "title": "Rows to columns, tuple keys, and a loop that skips items",
                "source": _CODE_CONTAINERS,
                "explanation": (
                    "The nested comprehension turns three rows into three columns, and the revenue column sums to 23.7. Accumulating with tuple keys gives {('C01', 'North'): 19.5, ('C02', 'South'): 4.2}, while a list as a key raises unhashable type: 'list'. Removing None values inside the loop leaves [3, None, 5], because each removal shifts the next None past the loop's position; the comprehension gives [3, 5]. The shallow copy b = dict(a) shares the inner list, so a's ids become [1, 2, 3] although its region stays North."
                ),
            },
            "practice": [
                (
                    "Trace by hand why the buggy loop in the code leaves [3, None, 5]: write down the list and the loop's position after every step."
                ),
                (
                    "In Step 3 of the build notebook, call rows_to_columns with a header that repeats a name and with a row that is one field short, and read both messages. What would a plain dictionary comprehension have done in each case?"
                ),
                (
                    "Write columns_to_rows(table) that returns a list of row dictionaries, and check that rebuilding columns from its output gives back the original table."
                ),
                (
                    "Group the build's orders by the tuple (customer_id, paid) with a dictionary of counts, and check your six groups against the worked example."
                ),
            ],
            "build_step": 3,
        },
        # ── 4 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Conditionals",
            "definition": "Conditional statements choose a branch based on a boolean expression.",
            "application": "Guard clauses make data validation explicit before the main analysis runs.",
            "pitfall": "Comparing floats for exact equality fails because of binary representation.",
            "objectives": [
                (
                    "Write if, elif and else chains whose branch order is correct, and replace nested conditions with guard clauses that return early."
                ),
                (
                    "Test for a missing value with is None rather than with truthiness, and list the values that Python treats as false."
                ),
                (
                    "Compare floating-point numbers with math.isclose or with integer units such as cents, never with ==."
                ),
            ],
            "sections": [
                {
                    "title": "Comparisons, truthiness and None",
                    "body": (
                        "A condition is any expression that Python can treat as true or false. Comparisons, ==, !=, <, <=, > and >=, return True or False, and they chain: 1 <= quantity <= 100 means 1 <= quantity and quantity <= 100. The logical operators stop as soon as the answer is known: in quantity is not None and quantity >= 3, the comparison never runs when the quantity is missing."
                        "\n\n"
                        "Every object also has a truth value of its own. The false ones are False, None, 0, 0.0, the empty string and every empty container; everything else is true, including the string \"False\" and the string \"0\". So if not value: is true for a missing value, but also for a quantity of 0, an empty name and an empty list."
                        "\n\n"
                        "That is why a test for missing data is always value is None. is compares identity, and there is exactly one None object, so it is both precise and fast. Two related traps: comparing None with a number using < raises a TypeError in Python 3, and the floating-point value nan is not equal to anything, itself included, so float(\"nan\") == float(\"nan\") is False. Step 4 of the build gives every missing marker the single representation None for exactly these reasons."
                    ),
                },
                {
                    "title": "Branch order and guard clauses",
                    "body": (
                        "An if, elif and else chain runs the first branch whose condition is true and skips the rest, so the order of the conditions is part of the logic. To band quantities into large (at least 5), medium (at least 2) and small, the test for 5 must come before the test for 2; written the other way round, a quantity of 7 would be called medium, because 7 >= 2 is checked first."
                        "\n\n"
                        "Validation code reads best with guard clauses: check each problem at the top of the function and return as soon as one is found."
                        "\n\n"
                        "    if quantity is None: return \"missing quantity\""
                        "\n"
                        "    if not 1 <= quantity <= 100: return \"quantity outside 1..100\""
                        "\n"
                        "    if price is None or price <= 0: return \"price must be positive\""
                        "\n\n"
                        "and only then, if no guard returned, the function reports that the row is valid. Each later line can rely on the earlier ones: by the third test the quantity is known to exist and be in range. The alternative, conditions nested inside conditions, pushes the main logic further right with every check and makes it hard to see which else belongs to which if."
                        "\n\n"
                        "Returning the reason rather than just False also turns a rejected row into something a person can fix. Step 5's convert_value opens with the same pattern: if the text is missing, return None, and the rest of the function never sees a missing value."
                    ),
                },
                {
                    "title": "Comparing floating-point numbers",
                    "body": (
                        "Floats are stored in binary, and most decimal fractions have no exact binary form, just as 1/3 has no exact decimal form. 0.1 is stored as a number very slightly above one tenth, and every arithmetic step rounds its result to the nearest representable value. The errors are tiny, about one part in 10 to the power 16, but they make == unreliable: 0.1 + 0.2 == 0.3 is False."
                        "\n\n"
                        "Three remedies cover most data work:"
                        "\n\n"
                        "- Compare with a tolerance. math.isclose(a, b) is true when a and b differ by at most a relative tolerance, by default 1e-09 of the larger value; for values near zero, pass an absolute tolerance too, as in math.isclose(x, 0.0, abs_tol=1e-12)."
                        "\n"
                        "- Use integer units for money. Prices in pence or cents are exact integers, and their sums are exact."
                        "\n"
                        "- Round only for display. round(2.675, 2) is 2.67, not 2.68, because the stored value is slightly below 2.675; rounding inside a calculation can move a total by a penny."
                        "\n\n"
                        "Rules such as \"the line totals must equal the invoice total\" should therefore be written with math.isclose or in integer units. Written with ==, they reject correct invoices at random, and a check that fails at random soon gets switched off."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a till that does not add up",
                "body": (
                    "A till adds ten items at 0.10 each with a running total, total = total + 0.10, starting from 0.0. The result is 0.9999999999999999, not 1.0. A validation rule written as total == 1.0 therefore reports an error on a correct receipt. The difference is about 1.1e-16, far less than a millionth of a penny, and math.isclose(total, 1.0) correctly returns True. Working in integer cents avoids the question entirely: ten items at 10 cents add up to exactly 100."
                    "\n\n"
                    "The order of tests matters in the build's data as well. A filter for large orders written as row[\"quantity\"] >= 3 raises a TypeError at order 1004, whose quantity is None. Written as row[\"quantity\"] is not None and row[\"quantity\"] >= 3, it skips that order and keeps 3 of the 8: orders 1001, 1005 and 1008, with quantities 3, 5 and 4."
                    "\n\n"
                    "And truthiness: in the quantities [3, 0, None, 2], counting missing values with if not q finds 2, because the genuine zero counts as missing too, while if q is None finds the 1 that is really missing. On a real file, that difference quietly removes every zero from an average."
                ),
            },
            "code": {
                "title": "Guard clauses, branch order and float comparison",
                "source": _CODE_CONDITIONALS,
                "explanation": (
                    "0.1 + 0.2 == 0.3 prints False while math.isclose prints True. Counting missing quantities with not q gives 2 and with q is None gives 1. The guard clauses accept order 1 and reject the others with a reason each: missing quantity, quantity 500 outside 1..100, and price must be positive. size_band maps [None, 1, 2, 5, 7] to unknown, small, medium, large and large. The last line shows nan == nan is False and None == 0 is False."
                ),
            },
            "practice": [
                (
                    "In Step 4 of the build notebook, add \"?\" to MISSING_MARKERS and rerun missing_report on the orders. Then explain why \"0\" must never be added."
                ),
                (
                    "Rewrite check_order from the code with nested if statements instead of guard clauses, compare the two for readability, and add a rule that flags unit prices above 1,000."
                ),
                (
                    "Reorder the branches of size_band so that the test for 2 comes before the test for 5, and give a quantity that is now banded wrongly."
                ),
                (
                    "Compute 1.1 * 3 and compare it with 3.3 using ==, using math.isclose and using integer tenths, and explain the three answers."
                ),
            ],
            "build_step": 4,
        },
        # ── 5 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Loops and iteration",
            "definition": (
                "Loops repeat an operation over a sequence, and iteration protocols let any object define what it yields."
            ),
            "application": "Row-wise loops are sometimes necessary but are often slower and clearer as vectorised operations.",
            "pitfall": "Appending to a DataFrame inside a loop is quadratic and becomes unusable on real data.",
            "objectives": [
                (
                    "Write for and while loops with enumerate, zip and dictionary iteration, and explain the iter, next and StopIteration protocol behind every for loop."
                ),
                (
                    "Implement accumulator patterns, from one running total to one total per group, as group_indices and aggregate do in Step 7 of the build."
                ),
                (
                    "Count the work a loop does, and recognise the nested loops and repeated copies whose cost grows with the square of the data size."
                ),
            ],
            "sections": [
                {
                    "title": "What a for loop really does",
                    "body": (
                        "for item in collection: works for lists, strings, dictionaries, files, ranges and many other objects, because they all follow one protocol. The loop first calls iter(collection) to get an iterator, then calls next() on that iterator again and again, running the body with each value it returns. When there are no more values, next() raises StopIteration and the loop ends quietly. Any class that defines __iter__ and __next__ can therefore be looped over, which is what the iteration protocol means."
                        "\n\n"
                        "A few built-ins make loops clearer:"
                        "\n\n"
                        "- range(n) yields 0, 1, …, n − 1 without building a list."
                        "\n"
                        "- enumerate(items, start=1) yields pairs (position, item), so you never need a separate counter; rows_to_columns in Step 3 uses it to number the data rows in its error messages."
                        "\n"
                        "- zip(a, b) walks two sequences in step and stops at the shorter one."
                        "\n"
                        "- d.items() yields the (key, value) pairs of a dictionary."
                        "\n\n"
                        "A while loop repeats as long as a condition holds, and suits loops whose number of steps is not known in advance. The CSV reader of Step 1 uses while i < len(line), because on meeting a doubled quote it must skip an extra character, which a for loop over the characters would not let it do."
                    ),
                },
                {
                    "title": "Accumulators: one total, or one per group",
                    "body": (
                        "Most summaries are accumulator loops: create a variable before the loop, update it once per item, read it after the loop."
                        "\n\n"
                        "    total = 0;  for value in values: total = total + value"
                        "\n\n"
                        "Counting, finding the largest value seen so far and collecting the items that pass a test all follow the same pattern; only the start value and the update change. The built-ins sum, len, max and min are accumulator loops written in C."
                        "\n\n"
                        "A group-by is an accumulator per group, kept in a dictionary. The key says which accumulator a row updates:"
                        "\n\n"
                        "    totals[key] = totals.get(key, 0) + value"
                        "\n\n"
                        "One pass over the data then answers \"revenue per customer\" for every customer at once. Step 7 of the build splits the work in two: group_indices loops once over the rows and collects the positions of each group in a list, and aggregate then applies a summary such as a count, sum or mean to each group's values. Keeping the positions rather than running totals costs a little memory, but lets any number of summaries reuse one grouping, including summaries such as the median that cannot be updated one value at a time."
                        "\n\n"
                        "Two details matter. The accumulator must start fresh for each new computation; a total left over from a previous cell silently adds old data. And missing values need a decision inside the loop: the toolkit skips None, so a group's count and mean describe only its known values."
                    ),
                },
                {
                    "title": "Counting the work a loop does",
                    "body": (
                        "The time a loop takes grows with the number of times its body runs, and that number can be counted before anything is timed."
                        "\n\n"
                        "- One loop over n rows runs its body n times."
                        "\n"
                        "- Two nested loops over n and m items run it n × m times. Joining 1,000 orders to 200 customers by comparing every pair means 200,000 comparisons; a dictionary index needs 200 insertions and 1,000 lookups."
                        "\n"
                        "- A loop that rebuilds a growing collection does more work at each step. result = result + [i] creates a new list and copies every existing element, so 1,000 steps copy 0 + 1 + … + 999 = 499,500 elements, about n²/2, while result.append(i) adds one element in place and copies the list only now and then, when it outgrows the memory reserved for it."
                        "\n\n"
                        "Work that grows as n² is harmless for 100 rows and crippling for a million: a millionfold more data means a million-millionfold more work. The same trap appears in pandas as building a DataFrame by concatenating one row at a time inside a loop: every step copies the whole frame. Collect the rows in a list and build the frame once at the end."
                        "\n\n"
                        "Row-by-row loops in Python are also slower per step than the loops inside NumPy and pandas, which run in compiled code. For the build's tables of a few hundred rows that never matters; for millions of rows, a vectorised operation that does the same work can be many times faster."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how much work a join and a growing table do",
                "body": (
                    "The final section of the build joins 305 paid orders to 30 customers. Two nested loops, comparing each order's customer id with every customer, perform 305 × 30 = 9,150 comparisons. The dictionary join of Step 9 builds an index of the 30 customers once and then makes 305 lookups, 335 operations in all. For tables this small both finish instantly, but the ratio grows with the data: with 100,000 customers, the nested loops would need 100,000 comparisons for every single order."
                    "\n\n"
                    "The 400 orders of the same section, appended one at a time to a list, take 400 cheap appends. Built instead with result = result + [row], the steps copy 0, 1, 2, … and finally 399 existing rows, 399 × 400 / 2 = 79,800 row copies in all. At a million rows the same pattern would copy 999,999 × 1,000,000 / 2, about 5 × 10^11 rows, which is why code that works on a sample can stall on the full file."
                    "\n\n"
                    "The group-by of Step 7 is the efficient pattern: one pass over the rows, one dictionary lookup per row. For the 8 orders of the small file it produces 4 customer groups, C01 with the positions [0, 2, 7], C02 with [1, 4], C03 with [3, 6] and C04 with [5]."
                ),
            },
            "code": {
                "title": "Accumulators, counted work and the iteration protocol",
                "source": _CODE_LOOPS,
                "explanation": (
                    "One pass with a dictionary of accumulators gives {'C01': 36.3, 'C02': 4.2, 'C03': 11.5}. For 1,000 orders and 200 customers, nested loops make 200,000 comparisons, while the dictionary needs 200 inserts and 1,000 lookups and finds all 1,000 keys. Growing a list with result = result + [i] copies 499,500 elements over 1,000 steps, where append would add each element in place. Countdown defines __iter__ and __next__, so list() gives [3, 2, 1] and zip pairs it with letters; enumerate starts counting at 1."
                ),
            },
            "practice": [
                (
                    "In Step 7 of the build notebook, rewrite group_indices with groups.setdefault(key, []).append(i) instead of the if test, and check that it still matches the reference."
                ),
                (
                    "Write a while loop over the lines of the build's ORDERS_TEXT that stops at the first line whose quantity is missing and prints that line's number."
                ),
                (
                    "Count, as the code does, the comparisons a nested-loop join of the 400 orders and 30 customers of the build's final section would make, and the lookups the dictionary join makes."
                ),
                "Write a class Countup(n) whose instances yield 1, 2, …, n, and use one with zip and with enumerate.",
            ],
            "build_step": 7,
        },
        # ── 6 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Functions and arguments",
            "definition": "A function packages a reusable computation with named inputs, a return value and a local scope.",
            "application": "Small pure functions are easier to test and reuse across notebooks.",
            "pitfall": "Functions that mutate their arguments surprise callers and make results order-dependent.",
            "objectives": [
                (
                    "Define functions with positional, keyword and default arguments, and avoid the mutable-default trap by using None as a sentinel."
                ),
                (
                    "Pass functions as arguments, as key functions to sorted and max and as predicates to filter_rows, written with def or lambda."
                ),
                (
                    "Write pure functions that return new values instead of changing their arguments, and explain why they are easier to test and to rerun."
                ),
            ],
            "sections": [
                {
                    "title": "Inputs, outputs and local scope",
                    "body": (
                        "def name(parameters): creates a function object and binds it to a name. Calling it binds the arguments to the parameters, runs the body and hands back the value of the first return statement it reaches. A function without return, or whose return has no value, returns None; a classic bug is a cleaning function that changes its input and forgets to return anything, so that clean = tidy(data) sets clean to None."
                        "\n\n"
                        "Names assigned inside a function are local: they exist only while the call runs and cannot clash with names elsewhere. A name that is only read inside the function, never assigned there, is looked up in the enclosing function, then in the module, then among the built-ins. So a function can read a module-level constant such as MISSING_MARKERS, but a function that depends on a variable defined in some earlier notebook cell gives different answers depending on which cells have run. Pass such values in as arguments instead."
                        "\n\n"
                        "A docstring, the string on the first line of the body, says what the function takes and returns; help(function) shows it. Every stub of the build carries one, such as \"Split one CSV line into its fields, respecting double quotes.\" A good name and docstring let a reader use a function without reading its body."
                    ),
                },
                {
                    "title": "Positional, keyword and default arguments",
                    "body": (
                        "Arguments can be passed by position, sort_table(sales, [\"revenue\"], True), or by keyword, sort_table(sales, [\"revenue\"], descending=True). Keywords make a call readable without looking up the definition, and they cannot be passed in the wrong order. A parameter with a default, such as delimiter=\",\" in split_csv_line, can be left out of the call."
                        "\n\n"
                        "Default values are evaluated once, when the def statement runs, not on every call. For numbers, strings and None that is harmless. For a list or dictionary it is a trap: def remember(item, seen=[]) creates one list at definition time, and every call that omits seen appends to that same list, so state leaks from one call to the next. The fix is a sentinel:"
                        "\n\n"
                        "    def remember(item, seen=None): seen = [] if seen is None else seen"
                        "\n\n"
                        "A function can also accept any number of extra arguments: a parameter written with one star, *args, collects extra positional arguments into a tuple, and one written with two stars, by convention named kwargs, collects extra keyword arguments into a dictionary. They are useful for wrappers that pass arguments on to another function, but a function whose parameters are all named is easier to call correctly, and its mistakes are caught earlier: an unknown keyword raises a TypeError at the call."
                    ),
                },
                {
                    "title": "Functions are values",
                    "body": (
                        "A function is an object like any other, so it can be stored, passed and returned. This is how one sorting function can sort by any rule: sorted(items, key=function) calls the key function once per item and orders the items by what it returns. max and min accept the same key argument."
                        "\n\n"
                        "lambda writes a small function as an expression: lambda order: order[1] is a function that returns the second element of its argument. It is convenient for one-line keys and predicates; anything longer deserves a def and a name."
                        "\n\n"
                        "Three properties of Python's sort shape sort_table in Step 8 of the build. It is stable, so items with equal keys keep their original order; to sort by region and then by revenue within a region, sort by revenue first and by region second. reverse=True sorts in descending order and keeps the stability. And a key that returns a tuple sorts by the first element, then by the second among ties."
                        "\n\n"
                        "The same idea powers filter_rows and add_column in Step 6, which take a predicate or a row function as an argument. The toolkit's functions decide how to walk through a table; the function you pass decides what to do with each row."
                    ),
                },
                {
                    "title": "Pure functions and notebooks",
                    "body": (
                        "A pure function computes its result from its arguments alone and changes nothing outside itself: no global variables, no changes to its arguments, no files. Given the same input it returns the same output, every time and in any order."
                        "\n\n"
                        "That makes pure functions easy to test, because a test is just an input and an expected output, and easy to reuse, because nothing in the calling code changes behind the caller's back. It also makes notebooks safe. A notebook cell can be run twice, or cells can be run out of order. A cell that calls a pure function gives the same answer each time; a cell that calls a function which changes its argument in place gives a different answer every time it runs, and nothing on the screen shows how many times that was."
                        "\n\n"
                        "Every function of the build's toolkit returns a new table. add_column copies the dictionary with dict(table) before adding a column, and the check after Step 6 confirms that the orders still have their 6 columns. When a function must change something in place, for speed or because that is its job, say so in its name or docstring, as list.sort does, and return None so that nobody mistakes it for a function that returns a new value."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a cell run twice",
                "body": (
                    "Three prices, 2.50, 4.20 and 12.00, need 20% tax added. A pure function, with_tax(prices), returns [3.0, 5.04, 14.4], a total of 22.44, and leaves the original list alone, so running its cell again gives the same answer."
                    "\n\n"
                    "An in-place version, add_tax_in_place(prices), multiplies each element of the list it is given. Run once, the list becomes [3.0, 5.04, 14.4], the same as before. But notebooks invite rerunning a cell, perhaps after editing something else in it. Run a second time, the list becomes [3.6, 6.05, 17.28], tax on top of tax, a total of 26.93. The report now overstates the cost by 4.49, and the cell shows only the final numbers, not the number of times it ran."
                    "\n\n"
                    "The mutable default does similar damage across calls. With def remember(item, seen=[]), the calls remember(\"a\") and remember(\"b\") both return the same list, which ends up as ['a', 'b']. The version with seen=None returns ['a'] and ['b']: each call starts with a fresh list."
                ),
            },
            "code": {
                "title": "Pure and in-place functions, defaults and key functions",
                "source": _CODE_FUNCTIONS,
                "explanation": (
                    "with_tax returns [3.0, 5.04, 14.4] at the default rate and [2.62, 4.41, 12.6] at 5%, and prices is still [2.5, 4.2, 12.0]. Two in-place calls leave [3.6, 6.05, 17.28], and the function returns None. remember shares one default list, so both calls print ['a', 'b']; remember_fixed prints ['a'] and ['b']. Sorting by customer keeps C01's two orders in their original order, 16.8 before 7.5, and sorting by revenue in reverse puts 16.8 and 11.5 first."
                ),
            },
            "practice": [
                (
                    "In Step 8 of the build notebook, sort the sales table by customer_id ascending and revenue descending by calling sort_table twice, relying on stability, and check the order of C01's three orders."
                ),
                (
                    "Write make_threshold(minimum) that returns a predicate for filter_rows keeping orders whose revenue is at least minimum, and use it with minimums of 10 and 12 on the build's sales table."
                ),
                (
                    "Call remember_fixed twice without a list and twice with one list that you pass in yourself, and write asserts that show when the calls share state and when they do not."
                ),
                (
                    "Find a function in your own notebooks that changes its argument, rewrite it to return a new value, and add an assert that the input is unchanged."
                ),
            ],
            "build_step": 8,
        },
        # ── 7 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Comprehensions and generators",
            "definition": "A comprehension builds a collection from an iterable, and a generator yields values lazily.",
            "application": "Generators keep memory bounded when processing a large file line by line.",
            "pitfall": "A generator can be consumed only once, so reusing it silently produces empty results.",
            "objectives": [
                (
                    "Rewrite a loop that maps and filters as a list, dictionary or set comprehension, and recognise when a plain loop is clearer."
                ),
                (
                    "Write a generator function with yield and a generator expression, and use them to process data one item at a time."
                ),
                "Explain why a generator can be consumed only once, and spot the empty or wrong results this causes.",
            ],
            "sections": [
                {
                    "title": "Comprehensions: map and filter in one expression",
                    "body": (
                        "A list comprehension builds a new list from an iterable in one expression:"
                        "\n\n"
                        "    [expression for item in iterable if condition]"
                        "\n\n"
                        "It means: for each item, if the condition holds, evaluate the expression and collect the result. It is equivalent to an empty list, a for loop, an if and an append, but shorter, and the result is visibly a new list rather than a changed old one. [int(x) for x in lines if x not in (\"\", \"NA\")] maps each line to a number and filters out the missing ones."
                        "\n\n"
                        "Dictionary and set comprehensions use braces: {name: len(values) for name, values in table.items()} maps column names to lengths, and {len(x) for x in lines} collects the distinct lengths. Comprehensions can be nested, and the for clauses read in the same order as nested loops: [cell for row in rows for cell in row] flattens a list of rows."
                        "\n\n"
                        "filter_rows and add_column in Step 6 of the build are comprehensions over row positions: one collects the positions that pass a predicate, the other evaluates a function at every position. A comprehension should stay readable on one or two lines. When the expression needs several steps, try and except, or a print for debugging, write the loop instead; clarity matters more than brevity."
                    ),
                },
                {
                    "title": "Generators: values on demand",
                    "body": (
                        "A function that contains yield is a generator function. Calling it runs nothing yet; it returns a generator, an iterator that runs the body only when asked for a value. Each next() resumes the body until the following yield, hands that value out, and pauses again, keeping all the local variables. When the body ends, the generator raises StopIteration, and the for loop that is consuming it stops."
                        "\n\n"
                        "A generator expression is the lazy twin of a list comprehension, written with parentheses: (int(x) for x in lines if x.isdigit()). It computes nothing until its values are requested, so (i * i for i in range(10_000_000)) takes almost no time or memory to create."
                        "\n\n"
                        "Laziness keeps memory bounded. A generator that reads a large file line by line and yields one parsed record at a time holds one line in memory, not the whole file, and generators can be chained into a pipeline: read lines, parse records, convert types, filter, summarise. Each stage pulls one item from the stage before it, so a file larger than the computer's memory can be summarised in one pass. Functions such as sum, max, any and all consume generators directly, so sum(q for q in quantities if q is not None) totals a column without building a list."
                    ),
                },
                {
                    "title": "Single use and other trade-offs",
                    "body": (
                        "A generator is a one-way stream. Once it has yielded its last value it is exhausted, and asking again yields nothing, without an error. That makes a reused generator dangerous in data code:"
                        "\n\n"
                        "    values = (r for r in revenues if r is not None);  mean = sum(values) / len(list(values))"
                        "\n\n"
                        "The sum consumes every value, so list(values) is empty and the division fails, and in other arrangements the second pass silently returns 0 or an empty result instead of an error."
                        "\n\n"
                        "Generators also give up some conveniences of lists: they have no len, cannot be indexed, cannot be sorted in place and do not show their contents when printed. The practical rule is to stay lazy for one pass over large data, and to materialise with list() whenever the values are needed twice or the data is small. The build's toolkit returns lists throughout, because its tables are small and every function's output is reused: printed, checked, summarised and joined."
                        "\n\n"
                        "Two finer points. Since Python 3, a comprehension has its own scope, so its loop variable does not overwrite a variable of the same name outside it. And a comprehension should not be used only for its side effects, such as [print(x) for x in items]; a for loop says what it means."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a revenue pipeline, eager and lazy",
                "body": (
                    "Step 6 of the build computes revenue for the 8 orders with a comprehension over row positions. The result is [7.5, 4.2, 12.0, None, 12.5, None, 11.5, 16.8]: orders 1004 and 1006 have no revenue because a quantity or a price is missing."
                    "\n\n"
                    "A second comprehension keeps the paid orders whose revenue is known, [r for r, paid in zip(revenue, paid_column) if paid and r is not None], and gives [7.5, 4.2, 12.5, 16.8]: 4 orders worth 41.0, a mean of 10.25."
                    "\n\n"
                    "Now the same idea written lazily and used twice. With known = (r for r in revenue if r is not None), the call sum(known) returns 64.5, the revenue of all 6 orders with a known value. A count taken next, sum(1 for _ in known), returns 0, because the first pass exhausted the generator, and the mean 64.5 / 0 raises a ZeroDivisionError. In code that uses the count only for a report, the same bug prints 0 orders next to a revenue of 64.5 without any error at all. Materialising once, known = [r for r in revenue if r is not None], gives a count of 6 and a mean of 10.75."
                ),
            },
            "code": {
                "title": "Comprehensions, generators and an exhausted stream",
                "source": _CODE_COMPREHENSIONS,
                "explanation": (
                    "The list comprehension keeps [3, 1, 5, 2], the dictionary comprehension maps each to its square, and the set comprehension finds the distinct lengths [0, 1, 2]. The generator yields 3 first and then [1, 5, 2]; asked again, it yields []. The generator expression sums to 11 the first time and 0 the second. running_mean yields [3.0, 2.0, 3.0, 2.75], one value per quantity, and the generator of ten million squares hands out its first three, [0, 1, 4], without computing the rest."
                ),
            },
            "practice": [
                (
                    "In Step 6 of the build notebook, write filter_rows as a single dictionary comprehension that contains a list comprehension, and check it against the reference."
                ),
                (
                    "Write a generator read_records(lines) that yields one record at a time using split_csv_line from Step 1, and use it to count the paid orders in ORDERS_TEXT without building a list of records."
                ),
                (
                    "Fix the bug mean = sum(g) / len(list(g)) for a generator g in two ways: once by materialising, once by counting and summing in a single loop."
                ),
                (
                    "Rewrite a three-line loop from your own code as a comprehension, and a long comprehension as a loop, and decide which version reads better in each case."
                ),
            ],
            "build_step": 6,
        },
        # ── 8 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Errors and exceptions",
            "definition": (
                "Exceptions signal that an operation could not be completed, and handlers decide whether to recover or fail."
            ),
            "application": "Catching a specific exception with a useful message turns a silent data problem into a visible one.",
            "pitfall": "A bare except swallows programming errors and makes debugging nearly impossible.",
            "objectives": [
                (
                    "Read a traceback from its last line upwards, and name the exception types common in data work: ValueError, TypeError, KeyError, IndexError, ZeroDivisionError and UnicodeDecodeError."
                ),
                (
                    "Handle only the exceptions you expect with try, except, else and finally, and re-raise with a message that names the row, column or value."
                ),
                (
                    "Raise errors for silent data problems, such as the duplicate lookup key that join refuses in Step 9 of the build."
                ),
            ],
            "sections": [
                {
                    "title": "When an operation cannot be completed",
                    "body": (
                        "When Python cannot complete an operation, it raises an exception: it stops the current function and passes an exception object up to the function that called it, then to that function's caller, and so on, until some code handles it. If nothing does, the program stops and prints a traceback."
                        "\n\n"
                        "Read a traceback from the bottom. The last line names the exception type and its message, such as ValueError: could not convert string to float: '12,00'. The lines above it list the calls that were active, innermost last, with file names and line numbers. The first line that belongs to your own code is usually the place to start looking."
                        "\n\n"
                        "A handful of exception types cover most data work:"
                        "\n\n"
                        "- ValueError: the right type with an unusable value, as in float(\"12,00\")."
                        "\n"
                        "- TypeError: an operation on the wrong type, as in \"12\" + 7 or None < 3."
                        "\n"
                        "- KeyError and IndexError: a missing dictionary key, or a position past the end of a list."
                        "\n"
                        "- ZeroDivisionError: a mean of no values computed as sum / 0."
                        "\n"
                        "- FileNotFoundError and UnicodeDecodeError: a wrong path, or bytes that are not valid in the encoding used to read them."
                        "\n\n"
                        "Exceptions are classes arranged in a hierarchy. UnicodeDecodeError is a kind of ValueError, and almost all of them are kinds of Exception, which matters when choosing what to catch."
                    ),
                },
                {
                    "title": "try, except, else and finally",
                    "body": (
                        "A try statement runs a block and lets you react to the exceptions it raises:"
                        "\n\n"
                        "    try: risky step;  except SomeError as error: handle it;  else: runs if nothing was raised;  finally: always runs"
                        "\n\n"
                        "Catch the narrowest exception you expect, in the smallest block that can raise it. read_text in Step 2 of the build catches only UnicodeDecodeError around the reading of one file, so a wrong encoding moves on to the next encoding, while a missing file still raises FileNotFoundError, because that problem needs a person, not a fallback. The else block keeps the code that should run only after success outside the try, where its own errors are not mistaken for the expected one. finally runs whether or not an exception occurred, and a with block is a finally in disguise: it closes the file however the block ends."
                        "\n\n"
                        "Python style often prefers trying an operation and handling its failure to checking every condition first. is_float_text in Step 5 tries float(text) and treats a ValueError as \"not a number\", which is simpler and more complete than describing every valid way of writing a float."
                        "\n\n"
                        "To add context, catch and raise a new exception with a better message: raise ValueError(f\"row {row}: {text!r} is not a number\") from None. The from None hides the original exception's traceback when the new message says everything; leave it out when the original error helps."
                    ),
                },
                {
                    "title": "Raising errors that help",
                    "body": (
                        "Many data problems raise no exception at all: a ragged row, a duplicate key, a quote that is never closed, a file read in the wrong encoding. Code that continues produces a plausible, wrong result. Turning such a problem into an exception, raised at the earliest point where it can be detected, is the main way to make it visible."
                        "\n\n"
                        "A useful error message answers three questions: what was wrong, where, and with which value. \"data row 2 has 3 fields but the header has 2\" names the row and both counts. \"key 'C01' appears more than once in the right table\" names the key. \"the text ends inside a quoted field: a closing quote is missing\" says what to look for. Compare these with the IndexError: list index out of range that the same problems would cause somewhere deeper in the code."
                        "\n\n"
                        "Raise the built-in type that fits: ValueError for a bad value, TypeError for a wrong type, KeyError for a missing key. A project can define its own, class DataError(ValueError), so that callers can catch data problems separately from programming errors."
                        "\n\n"
                        "There is a choice between stopping at the first problem and collecting all of them. The build's functions stop, which suits a pipeline. A validation step that reports to a person should collect every problem in a list and report them together, so that a file with ten bad rows takes one round of fixes rather than ten."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the duplicate customer that inflates revenue",
                "body": (
                    "Suppose the customer list arrives with customer C01 listed twice, once more at the end, perhaps because two exports were concatenated. A join that accepts every match pairs each of C01's 3 orders with both copies, so the inner join of the 8 orders has 10 rows instead of 7."
                    "\n\n"
                    "Nothing raises an error, but every total is wrong. North's revenue, correctly 47.8, becomes 84.1, because C01's 36.3 is counted twice. The known revenue in the joined table becomes 100.8 instead of 64.5. A report built on it would overstate sales by more than half, and every intermediate step would look normal."
                    "\n\n"
                    "The join of Step 9 of the build treats the right-hand table as a lookup, in which each key may appear once. While building its index it checks each key; the second C01 raises ValueError: key 'C01' appears more than once in the right table, and the analysis stops at the line that can be fixed. pandas offers the same check as merge(..., validate=\"many_to_one\"). The general lesson: when a silent problem would change every result, make it loud."
                ),
            },
            "code": {
                "title": "Specific exceptions, useful messages and a swallowed typo",
                "source": _CODE_ERRORS,
                "explanation": (
                    "to_number converts three of five strings, [2.5, 4.2, 5.75], and the loop collects two messages that name the row and the value: row 3: '12,00' is not a number and row 5: 'n/a' is not a number. careless_mean returns 0.0 because its bare except hides a NameError from a typo; careful_mean returns 1.5 and None for an empty list. Given strings, careful_mean lets the TypeError through, unsupported operand type(s) for +: 'int' and 'str', and finally runs either way."
                ),
            },
            "practice": [
                (
                    "In Step 9 of the build notebook, call join with a customer table in which C02 appears twice and read the message. Then write a join that accepts duplicates and measure how much South's revenue grows."
                ),
                (
                    "Change to_number in the code so that it accepts a decimal comma, as in \"12,00\", but still rejects \"n/a\", and write an assert for each case."
                ),
                (
                    "Write safe_ratio(a, b) that returns None when b is 0 but lets a TypeError through, and test both behaviours."
                ),
                (
                    "Change rows_to_columns in Step 3 of the build so that it collects every ragged row in a list and raises one ValueError that lists them all, and test it on a text with two bad rows."
                ),
            ],
            "build_step": 9,
        },
        # ── 9 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Modules and imports",
            "definition": (
                "A module is a file of definitions that other code can import, with a namespace that prevents name collisions."
            ),
            "application": "Moving repeated notebook code into a module makes it testable and versionable.",
            "pitfall": "Importing a module for its side effects makes behaviour depend on import order.",
            "objectives": [
                (
                    "Describe what import does: finding the module, running its body once, caching it in sys.modules and binding a name to it."
                ),
                (
                    "Move notebook functions into a module with a test module beside it, and import them with explicit names."
                ),
                (
                    "Avoid name collisions and import-time side effects, and explain how a test runner finds the tests in a module's namespace, as run_tests does in Step 10 of the build."
                ),
            ],
            "sections": [
                {
                    "title": "What import does",
                    "body": (
                        "import datatools does four things. Python looks for a module called datatools, in the folders listed in sys.path, which start with the folder of the script or notebook. It creates a module object and runs the file's code from top to bottom inside that object's namespace, the dictionary that will hold every name the file defines. It stores the module in sys.modules, a cache of all modules imported so far. And it binds the name datatools in the importing code to the module object."
                        "\n\n"
                        "The cache means a module's body runs only once per session. A second import datatools, anywhere in the program, finds the module in sys.modules and binds the name again without rerunning anything. That is why import is cheap to repeat, and also why editing a module's file does not change an already running notebook until the kernel restarts or importlib.reload(datatools) runs the body again."
                        "\n\n"
                        "The forms of import differ only in which names they bind. import math binds math and you write math.sqrt; import numpy as np binds a shorter alias; from statistics import mean binds mean itself. The module is imported and cached in the same way in every case."
                    ),
                },
                {
                    "title": "From notebook cells to a module",
                    "body": (
                        "Code that has proved itself in a notebook, such as the toolkit of the build, should move into a module: a file datatools.py beside the notebook, holding the functions and nothing that runs on its own. The notebook then imports what it needs, from datatools import load_table, join, and stays short, while the functions live in one place."
                        "\n\n"
                        "The gains are concrete. One copy of each function means a fix reaches every notebook that imports it, instead of the one notebook where you happened to make it. A module is a plain text file, so version control shows exactly which line changed between two versions of an analysis. And a module can be tested: a second file, test_datatools.py, imports the functions and holds test functions such as those of make_tests in Step 10, and a test runner executes them after every change."
                        "\n\n"
                        "Three habits keep modules easy to use. Give each module a docstring that says what it is for. Keep top-level code to definitions and constants; code that should run only when the file is executed as a script goes under if __name__ == \"__main__\":, because __name__ is \"__main__\" only in that case and the module's own name when it is imported. And when a folder of modules grows, make it a package with an __init__.py file, so that from datatools.io import read_text works."
                    ),
                },
                {
                    "title": "Namespaces, collisions and what a test runner sees",
                    "body": (
                        "Every module has its own namespace, so datatools.mean and statistics.mean can coexist. The protection disappears when names are imported into one namespace. from statistics import mean followed by a def mean later in the file replaces the imported function without any warning, and from some_module import * can bring in dozens of names that silently replace yours, or that yours replace. Assigning to a built-in name, such as list = [...] or sum = 0, hides the built-in for the rest of the module, and the error appears far away, when someone later calls list() or sum()."
                        "\n\n"
                        "Prefer explicit imports, one module or a few named functions at a time, and group them at the top of the file: standard library first, then third-party libraries such as pandas, then your own modules."
                        "\n\n"
                        "A namespace is a dictionary, and tools read it. vars(module) returns the module's namespace, and pytest collects the functions whose names start with test from each test module in much the same way. run_tests in Step 10 of the build does the same on a dictionary of names: it runs every callable whose name starts with test_, in sorted order, and ignores helpers and constants. A test runner can only find tests by their names, so a misspelt prefix, tset_round_trip, is a test that silently never runs."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a seed set at import time",
                "body": (
                    "A shared module, setup_analysis, calls random.seed(42) in its body so that every analysis that imports it is reproducible. One notebook imports it and then draws a sample of 3 order ids from 1001 to 1008 with random.sample(range(1001, 1009), 3), getting [1002, 1001, 1006]."
                    "\n\n"
                    "A colleague's notebook imports the same module, but another of its imports calls random.random() once, drawing one number from the shared generator before the sample is taken. Same seed, same sample call, different result: [1001, 1006, 1003]. Nothing in the colleague's own code changed; the result depends on the order of the imports and on what each module does when it is imported. And because the module body runs only once, importing setup_analysis again later does not reset anything."
                    "\n\n"
                    "The fix is to stop relying on a side effect. A function that needs randomness takes a generator as an argument, and the caller creates it explicitly: rng = random.Random(42), then rng.sample(range(1001, 1009), 3). This gives [1002, 1001, 1006] wherever it runs, whatever was imported before it, because no other code can draw from rng. The build's final section does the same with random.Random(seed) inside make_shop."
                ),
            },
            "code": {
                "title": "Import runs a module once and caches it",
                "source": _CODE_MODULES,
                "explanation": (
                    "math and its alias m are one module object, cached in sys.modules. The demonstration module is built from source text the way import builds one from a file: its body prints running the module body once, and the two later imports find it in sys.modules without running it again, so all three names refer to one object. Its namespace holds ['MISSING', 'is_missing', 'test_is_missing'], the test is found by its prefix, and is_missing('NA') is True. Finally a later def silently replaces the imported mean, which now returns shadowed."
                ),
            },
            "practice": [
                (
                    "Copy the toolkit functions of the build notebook into datatools.py and the make_tests suite of Step 10 into test_datatools.py, then run the suite with run_tests, or with pytest if you have it installed."
                ),
                (
                    "Put a print in the body of a small module, import it twice and then call importlib.reload on it, and count how many times the print runs."
                ),
                (
                    "Name three built-in functions that are easy to shadow by accident, such as list, sum and input, and for each write the error message that a later call produces."
                ),
                (
                    "Rewrite a function that calls random.seed or uses the global random functions so that it takes a random.Random object as an argument, and show that its result no longer depends on other code."
                ),
            ],
            "build_step": 10,
        },
        # ── 10 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Classes and objects",
            "definition": "A class bundles data with the operations that act on it, and an instance holds one object's state.",
            "application": "A small class can represent a dataset version or an analysis configuration with validation.",
            "pitfall": "Inheritance used for code reuse without a real is-a relationship creates fragile hierarchies.",
            "objectives": [
                (
                    "Write a class whose __init__ validates its data, with methods and a __repr__ that make its objects easy to use and to inspect."
                ),
                "Use a frozen dataclass for configuration and versioned records, and say which methods it generates.",
                (
                    "Choose composition over inheritance when the relationship between two classes is has-a rather than is-a."
                ),
            ],
            "sections": [
                {
                    "title": "Bundling data with the operations on it",
                    "body": (
                        "A class defines a new type. class Table: followed by method definitions creates the class, Table(columns) creates an instance, and each instance holds its own data in attributes such as self.columns. Methods are functions defined in the class body; Python passes the instance as their first argument, called self by convention, so orders.total(\"revenue\") runs Table.total(orders, \"revenue\")."
                        "\n\n"
                        "The main reason to write a class in data work is an invariant: a fact that must hold for the whole life of an object. For a table, all columns must have the same length. A class can check its invariant once, in __init__, and raise a ValueError if the data does not satisfy it, so that every method can rely on it without checking again. The build's toolkit uses plain dictionaries instead, so each of its functions must trust its input or check it; a Table class would move that check to one place."
                        "\n\n"
                        "A class also gives the operations on its data a home. orders.total(\"revenue\") reads naturally, and a reader of the class sees in one place everything a table can do. The cost is a little more code than a dictionary and a function, which pays off once several functions share the same checked data."
                    ),
                },
                {
                    "title": "Special methods and dataclasses",
                    "body": (
                        "Methods with double underscores on both sides plug a class into Python's own syntax. __len__ makes len(orders) work, __repr__ controls how an object is shown when printed, __eq__ defines ==, and __iter__ and __next__ make objects loopable, as the lesson on loops showed. A good __repr__ is worth writing early: Table(3 rows x 2 columns: ['order_id', 'revenue']) tells you more while debugging than the default, which shows only the class name and a memory address."
                        "\n\n"
                        "Many classes are mostly data: a configuration, a record, a dataset version. The dataclasses module writes the routine methods for them. Decorating a class with @dataclass and listing its fields with type annotations generates __init__, __repr__ and __eq__, so two objects with equal fields compare equal. frozen=True also makes the instances immutable: assigning to a field afterwards raises dataclasses.FrozenInstanceError. A __post_init__ method runs after the generated __init__ and is the place for validation."
                        "\n\n"
                        "Immutability suits configuration and versions well. A frozen AnalysisConfig cannot be changed by one cell behind another cell's back, it can be used as a dictionary key, and when an analysis needs a variant you create a new object, which leaves a record of both."
                    ),
                },
                {
                    "title": "Composition before inheritance",
                    "body": (
                        "Inheritance, class B(A):, makes B a special kind of A: B gets all of A's methods and can override some of them. It fits a genuine is-a relationship. The exception hierarchy is the standard example: UnicodeDecodeError is a ValueError, so code that catches ValueError catches it too, and a project's class DataError(ValueError) can join that family."
                        "\n\n"
                        "Composition, an object holding another object in an attribute, fits a has-a relationship. A table has columns, so Table stores a dictionary of lists in self.columns rather than inheriting from dict. Had it inherited, every dictionary method would become a table method too: t[\"price\"] = [1] would add a column of the wrong length, bypassing the check in __init__, and t.update(...) or t.pop(...) could break the invariant in other ways. The class would expose operations it never meant to support."
                        "\n\n"
                        "Inheritance also couples the two classes tightly. A change to the parent's behaviour changes every child, and a child that overrides one method must know how the parent's other methods use it. Composition keeps the parts independent and the interface small: the class offers exactly the methods its author wrote. A useful test before writing class B(A): is to say the sentence \"every B is an A\" aloud and ask whether every operation on an A makes sense for a B."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a dataset version as a value",
                "body": (
                    "An analysis should record exactly which data it used. A frozen dataclass DatasetVersion with the fields name, version, rows and checksum does this in one line per version. For the build's order file the values are name \"orders\", version 1, rows 8, and as checksum the first 12 hexadecimal digits of the SHA-256 hash of its 358 bytes of UTF-8 text: a98a574b51c4."
                    "\n\n"
                    "Now someone fixes the missing quantity of order 1004, replacing NA with 2. The file has the same 8 rows and is 1 byte shorter, 357 bytes, but its checksum is entirely different: 87ddcfa2b704. A good hash changes completely when any byte changes, so comparing two checksums detects even a one-character edit. The two DatasetVersion objects compare unequal, and a report that stores its version object says unambiguously which file it was computed from."
                    "\n\n"
                    "Because the class is frozen, the record cannot drift: an attempt such as version.rows = 9 raises FrozenInstanceError, and a corrected file gets a new object with version 2. A validation in __post_init__, such as version >= 1 and rows >= 0, runs every time an object is created, so an invalid record cannot exist at all."
                ),
            },
            "code": {
                "title": "A validated Table class and a frozen dataclass",
                "source": _CODE_CLASSES,
                "explanation": (
                    "The Table object prints through its __repr__ as Table(3 rows x 2 columns: ['order_id', 'revenue']), len() works through __len__, and total skips the missing revenue to give 19.5. Columns of lengths 2 and 1 are rejected in __init__ with ValueError: columns differ in length: {'a': 2, 'b': 1}. The dataclass writes its own __init__ and __repr__, printing AnalysisConfig(dataset='orders.csv', version=3, missing_markers=('', 'na', 'n/a')), and its generated __eq__ makes two configurations with the same fields equal: True."
                ),
            },
            "practice": [
                (
                    "Wrap the toolkit of the build notebook in a Table class whose methods filter, add_column, sort and join call the functions of Steps 6, 8 and 9 and return new Table objects, and rerun the final report with it."
                ),
                (
                    "Add a __post_init__ check to AnalysisConfig that every missing marker is lower-case, and show that AnalysisConfig(\"orders.csv\", 1, (\"NA\",)) raises a ValueError."
                ),
                (
                    "Write DatasetVersion as a frozen dataclass with a classmethod from_text(name, version, text) that counts the data rows with parse_csv from Step 2 and computes the checksum with hashlib.sha256, and check the worked example's values."
                ),
                (
                    "Explain in three sentences why class OrderTable(list) is a fragile design for a table of orders, and sketch the composition alternative."
                ),
            ],
        },
        # ── 11 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Reading and writing files",
            "definition": "File handling opens a resource, reads or writes content and closes it deterministically.",
            "application": "A with-block guarantees closure even when an exception occurs.",
            "pitfall": "Assuming a file is UTF-8 without checking causes silent corruption on legacy exports.",
            "objectives": [
                (
                    "Open, read and write text files with with-blocks, an explicit encoding, and newline=\"\" for CSV files."
                ),
                (
                    "Explain the difference between bytes and text, recognise UTF-8 and cp1252 data, and diagnose the garbled text that mixing them produces."
                ),
                (
                    "Write output files so that a crash never leaves a half-written file in place of a good one, and never overwrite the raw data."
                ),
            ],
            "sections": [
                {
                    "title": "Opening, reading and closing",
                    "body": (
                        "open(path, mode, encoding=...) returns a file object. The mode says what you intend: \"r\" to read (the default), \"w\" to write, which empties an existing file first, \"a\" to append, and \"x\" to create a new file and fail if one exists. Adding \"b\", as in \"rb\", gives binary mode, in which you read and write bytes instead of text."
                        "\n\n"
                        "A text file object can be read all at once with read(), or line by line by looping over it, which keeps only one line in memory and suits large files. Text mode translates line endings: by default, \\r\\n and \\r become \\n as you read. For CSV files the csv module asks for newline=\"\", which turns the translation off and hands the reader the line endings exactly as they are in the file, so that a line break inside a quoted field is preserved; read_text in Step 2 of the build opens files this way."
                        "\n\n"
                        "An open file holds a resource of the operating system until it is closed, and written data may wait in a buffer until then. with open(path) as handle: closes the file when the block ends, whether it ends normally or through an exception. Paths are easiest to build with os.path.join or pathlib.Path, which insert the right separator for the operating system: Path(\"data\") / \"orders.csv\"."
                    ),
                },
                {
                    "title": "Bytes, text and encodings",
                    "body": (
                        "A file stores bytes, numbers from 0 to 255. Text is a sequence of characters, and an encoding is the rule that turns one into the other. Reading a text file decodes its bytes; writing encodes the characters."
                        "\n\n"
                        "UTF-8 is the standard encoding today. It stores the 128 ASCII characters, the unaccented Latin letters, digits and punctuation, as one byte each, and every other character as two, three or four bytes: é takes 2, € takes 3, and most emoji take 4. cp1252, the Windows encoding for Western European languages, stores every character it knows in exactly one byte, but knows only about 250 characters."
                        "\n\n"
                        "The same text therefore has different bytes in the two encodings, and decoding with the wrong one fails in one of two ways. UTF-8 is strict: cp1252 bytes such as the single byte for ë are invalid UTF-8, so decoding raises a UnicodeDecodeError, loudly. cp1252 is permissive: only 5 of the 256 byte values are undefined in it, so UTF-8 bytes decoded as cp1252 almost always succeed and produce garbled text, called mojibake, such as Ã« in place of ë. That is why read_text in Step 2 tries strict UTF-8 first and the permissive encoding second."
                        "\n\n"
                        "Two more traps. Some programs write a byte order mark, the invisible character U+FEFF, at the start of a UTF-8 file; decoded as utf-8 it sticks to the first column name, and utf-8-sig removes it. And errors=\"replace\" or errors=\"ignore\" make decoding always succeed by destroying the characters it cannot read, hiding the problem."
                    ),
                },
                {
                    "title": "Writing files safely",
                    "body": (
                        "Reading a file cannot damage it; writing can. Three rules protect the data."
                        "\n\n"
                        "First, never overwrite the raw input. Write cleaned data to a new file, such as orders_clean.csv, so the original stays available to rerun the cleaning, check a value or fix a mistake in the cleaning code."
                        "\n\n"
                        "Second, write in a way that never leaves a half-finished file behind. If a program crashes halfway through writing over report.csv, the old report is gone and the new one is incomplete. The safe pattern writes to a temporary name in the same folder, report.csv.tmp, and then calls os.replace(temporary, final). Python's documentation states that on POSIX systems a successful replacement is atomic: other programs see either the complete old file or the complete new one, never a mixture."
                        "\n\n"
                        "Third, state the encoding when writing, encoding=\"utf-8\", rather than relying on the computer's default, which differs between operating systems; and for CSV pass newline=\"\" so that the csv module, or a function like to_csv in Step 10 of the build, controls the line endings itself."
                        "\n\n"
                        "Finally, check what you wrote by reading it back. Step 10 writes the orders to a file in a temporary folder, reads them back with read_text and load_table, and confirms that the table and its types survive the round trip unchanged."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one name, three encodings",
                "body": (
                    "The 16 characters Zoë Müller, Köln contain three accented letters. In UTF-8 they take 19 bytes, because each of ë, ü and ö needs 2; in cp1252 they take 16, one per character."
                    "\n\n"
                    "A file written in UTF-8 and opened by a program that assumes cp1252 decodes each 2-byte letter as two separate characters: the text becomes ZoÃ« MÃ¼ller, KÃ¶ln, 19 characters, with no error raised. If that garbled text is saved again as UTF-8 and once more decoded as cp1252, it grows to 25 characters, ZoÃƒÂ« MÃƒÂ¼ller, KÃƒÂ¶ln. Each wrong round trip adds another layer, and after a few the original letters are hard to recognise."
                    "\n\n"
                    "The reverse mistake is easier to catch. The cp1252 bytes, decoded as UTF-8, raise UnicodeDecodeError at the first accented letter, because a single byte for ë is not valid UTF-8 on its own. Decoding as cp1252 can fail only on the 5 byte values 0x81, 0x8D, 0x8F, 0x90 and 0x9D, which is why almost any file opens without complaint in that encoding. Step 2 of the build turns these facts into a rule: try UTF-8 first, fall back to cp1252, and record which encoding was used."
                ),
            },
            "code": {
                "title": "Bytes, encodings and CSV in memory",
                "source": _CODE_FILES,
                "explanation": (
                    "The 19 characters take 21 bytes in UTF-8 and 19 in cp1252. UTF-8 bytes decoded as cp1252 give ZoÃ«,KÃ¶ln without an error, while cp1252 bytes decoded as UTF-8 fail with invalid continuation byte at byte 12. A file-like object in memory reads back as [['name', 'city'], ['Zoë', 'Köln']] and is closed after the with block. csv.writer quotes the note and ends lines with \\r\\n. The byte order mark sticks to the first name with utf-8 but not with utf-8-sig, and errors='replace' prints Zo�,K�ln, destroying the two letters."
                ),
            },
            "practice": [
                (
                    "In Step 2 of the build notebook, write a cp1252 file containing the euro sign € inside the temporary folder, read it with read_text, and then call read_text with the encodings (\"utf-8\",) only and read the message."
                ),
                (
                    "Write write_text_safely(path, text) that writes to path + \".tmp\" and then calls os.replace, test it inside a tempfile.TemporaryDirectory(), and check that no .tmp file is left behind."
                ),
                (
                    "Encode \"naïve café\" as UTF-8, then decode the bytes as UTF-8, as cp1252 and as latin-1, and explain each of the three results."
                ),
                (
                    "Write a CSV text with a quoted field that contains \\r\\n, read it with csv.reader from a file opened with and without newline=\"\", and compare the field you get back."
                ),
            ],
            "build_step": 2,
        },
        # ── 12 ──────────────────────────────────────────────────────────────────────
        {
            "title": "Testing and debugging",
            "definition": (
                "A test asserts a property of code on a known input, and debugging narrows a failure to its smallest cause."
            ),
            "application": "A few high-value tests on data preparation catch regressions before they reach a report.",
            "pitfall": "Testing only the happy path leaves error handling unverified.",
            "objectives": [
                (
                    "Write assert-based tests that each check one behaviour, including the edge cases and failure paths of data-preparation code."
                ),
                (
                    "Run tests with a small runner or with pytest, and tell a failing test (an AssertionError) from an erroring one (any other exception)."
                ),
                (
                    "Debug by reproducing a failure, shrinking the input by bisection and keeping the fix with a regression test."
                ),
            ],
            "sections": [
                {
                    "title": "What a test checks",
                    "body": (
                        "A test runs a piece of code on an input whose correct output is known in advance, and fails if the output differs. Its value comes from that known answer: it must be worked out independently, by hand or with a trusted tool, not copied from what the code currently returns."
                        "\n\n"
                        "Good tests are small and specific. Each checks one behaviour and says which in its name, so that test_sort_puts_missing_last_both_ways failing tells you where to look before you read any code. For data code, the behaviours worth testing are mostly at the edges:"
                        "\n\n"
                        "- empty input: no rows, an empty column, an empty string;"
                        "\n"
                        "- missing values in every position, including keys;"
                        "\n"
                        "- one row, and duplicate rows or keys;"
                        "\n"
                        "- awkward text: quotes, delimiters, line breaks and accented letters inside fields;"
                        "\n"
                        "- boundaries of rules: the smallest and largest allowed values, and one step beyond each;"
                        "\n"
                        "- the failure paths: the input that must raise, and the message it raises."
                        "\n\n"
                        "When a trusted implementation exists, it can supply the known answers in bulk. Steps 1 and 2 of the build compare their CSV reader with Python's csv module on 2,000 random lines and 1,000 random files, inputs that nobody would have thought to write by hand."
                    ),
                },
                {
                    "title": "assert, test runners and pytest",
                    "body": (
                        "assert condition, message does nothing when the condition is true and raises AssertionError(message) when it is false. Writing a test is writing a function that calls the code and asserts something about the result:"
                        "\n\n"
                        "    def test_mean_skips_missing(): assert mean([2, None, 4]) == 3, \"None should be skipped\""
                        "\n\n"
                        "A test runner finds such functions, runs each one, and records one of three outcomes without stopping at the first problem. A pass means the function returned normally. A failure means an assert was false: the code ran and gave a wrong answer. An error means some other exception escaped, such as a ZeroDivisionError: the code, or the test itself, crashed before an answer could be checked. run_tests in Step 10 of the build is such a runner in about a dozen lines."
                        "\n\n"
                        "pytest, the most widely used Python test runner, finds test functions by their names in files whose names start with test_ or end with _test, and when a plain assert fails it prints the values on both sides of the comparison. Keep assert for tests and for checks of your own reasoning, not for validating data in production code: running Python with the -O option removes every assert statement, so a data check written as an assert can vanish. Raise a ValueError for bad data instead."
                    ),
                },
                {
                    "title": "Debugging: from symptom to smallest cause",
                    "body": (
                        "Debugging is a search, and it goes fastest when it is systematic."
                        "\n\n"
                        "1. Reproduce the failure, with a fixed input and fixed seeds, so that each attempt is comparable with the last."
                        "\n"
                        "2. Read the error: the last line of the traceback, then the first frame in your own code."
                        "\n"
                        "3. Shrink the input. Remove half of it and check whether the failure remains; keep the half that fails and repeat. This bisection finds one bad row among n in about log₂ n rounds."
                        "\n"
                        "4. Inspect intermediate values with print or with breakpoint(), which opens Python's debugger at that line, and compare each value with what you expected."
                        "\n"
                        "5. State a hypothesis and test it with a change that would confirm or refute it, one change at a time."
                        "\n\n"
                        "When the cause is found, write the failing case as a test before fixing the code. The test fails, the fix makes it pass, and from then on it guards against the bug returning: a regression test. The smallest failing input is the best test case, because it shows the cause and nothing else."
                        "\n\n"
                        "Many bugs in data code are not crashes but wrong numbers, such as a total that is too large. The same steps apply, with an assert on a value you can compute by hand taking the place of the traceback."
                    ),
                },
                {
                    "title": "Testing the tests",
                    "body": (
                        "A test suite that passes says nothing about whether it would notice a bug. A test that cannot fail, such as one that asserts something always true or never calls the code it is named after, gives false confidence."
                        "\n\n"
                        "The direct way to measure a suite is to plant bugs and count how many it catches. This is called mutation testing, and tools exist that change operators, constants and conditions in your code automatically and rerun the tests after each change. Done by hand, it is still revealing. In Step 10 of the build, four plausible bugs are planted one at a time: a CSV splitter that uses str.split, a missing-value check that is case-sensitive, a sort that puts missing values first when descending, and a join that lets the last duplicate key win. The suite of 9 tests catches all 4; the naive splitter fails 2 tests and each of the others fails 1."
                        "\n\n"
                        "A planted bug that survives points at a missing test. The suite of Step 10, for instance, has no test for summarise or filter_rows, so a bug in either would pass unnoticed, which is one of the exercises. Tests of the failure paths deserve particular attention: code that raises on bad input is only correct if a test confirms that it raises, with the right exception, on exactly that input."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: shrinking a failure by bisection",
                "body": (
                    "load_table stops on a 400-row export with ValueError: data row 237 has 7 fields but the header has 6. Here the message already names the row, but suppose it did not, or the symptom were a wrong total rather than an error. Bisection still finds the row: keep the header and the first 200 rows; if the error remains, the culprit is among them, otherwise among the other 200. Each round halves the candidates, 400, 200, 100, 50, 25, 13, 7, 4, 2 and finally 1, so 9 rounds always suffice, because 2 to the power 9 is 512, the first power of 2 at or above 400. For a million rows, 20 rounds would suffice."
                    "\n\n"
                    "The bad row turns out to be 2237,C12,Pens, blue (pack of 10),3,2.50,yes: the product name was exported without quotes, so its comma splits it into two fields, 7 in all. The cause is in the exporting system, not in load_table, which was right to refuse the row."
                    "\n\n"
                    "The regression test keeps the lesson: a test that builds a two-line text with that header and that row, calls load_table inside try, and asserts that a ValueError whose message contains 7 fields was raised. Tested this way, the error message itself becomes part of the behaviour the suite protects."
                ),
            },
            "code": {
                "title": "A tiny test suite finds an edge-case bug",
                "source": _CODE_TESTING,
                "explanation": (
                    "The runner finds the three test_ functions in the namespace and runs them in sorted order. The happy path and the missing-value case pass, but test_mean_of_nothing_is_none reports error: ZeroDivisionError: division by zero, an error rather than a failure, because the code crashed before the assert could compare anything. After the fix returns None when no values are present, the same suite reports pass for all three tests."
                ),
            },
            "practice": [
                (
                    "In Step 10 of the build notebook, add a test for summarise to make_tests, then plant a bug in summarise that only your new test catches, and confirm it with run_tests."
                ),
                (
                    "Write a regression test for the worked example: a header and the unquoted row 2237,C12,Pens, blue (pack of 10),3,2.50,yes, asserting that load_table raises a ValueError that mentions 7 fields."
                ),
                (
                    "Write a function bisect_failure(rows, fails) that returns the first row for which fails(header_and_rows) is true, using halving, and count its calls on a 400-row example."
                ),
                (
                    "List the edge cases you would test for a function that computes the median of a column with missing values, and write them as asserts."
                ),
            ],
            "build_step": 10,
        },
    ],
    "references": [
        {
            "title": "The Python Tutorial",
            "url": "https://docs.python.org/3/tutorial/",
        },
        {
            "title": "Python Data Science Handbook (free online)",
            "url": "https://jakevdp.github.io/PythonDataScienceHandbook/",
        },
        {
            "title": "pytest documentation",
            "url": "https://docs.pytest.org/en/stable/",
        },
    ],
    "capstone": {
        "title": "A reusable data-cleaning script",
        "brief": (
            "Write a Python script that loads a CSV, validates its schema, cleans it with documented steps and writes a new file. Include tests for the validation and cleaning functions."
        ),
        "deliverables": [
            "A module with functions and a command-line entry point",
            "Tests covering valid and invalid input",
            "A short README describing the usage and assumptions",
        ],
        "rubric": [
            "Functions have clear responsibilities",
            "Errors are reported, not swallowed",
            "Tests cover the failure paths",
            "The script can be rerun on the same input",
        ],
    },
    "notebook_title": "Python for data analysis",
    "from_scratch": {
        "title": "Build a pure-Python data toolkit",
        "summary": (
            "You build a small data toolkit with nothing but lists, dictionaries, loops and functions: a CSV reader that respects quotes and is checked against Python's csv module, a reader for files in different encodings, a missing-value rule and a type detector that keeps a postcode like 01234 as text, a table stored as a dictionary of columns, filter and map, group-by with counts, sums and means, sorting with key functions, an inner and a left join through a dictionary index, a CSV writer and a small test runner."
            "\n\n"
            "Writing each piece yourself shows what pandas does for you and where data goes wrong on the way in: a comma inside a quoted name, a file in the wrong encoding, NA spelt five ways, a code that loses its leading zero, a duplicate key that doubles a total. You need only the lessons of this course; the toolkit uses the standard library, and pandas appears only to confirm the final results."
        ),
        "notebook": {
            "path": "python-for-data-science/build_from_scratch.ipynb",
            "title": "Build it from scratch: a pure-Python data toolkit",
            "description": (
                "A guided notebook in ten steps with 21 functions to write, each checked against a hidden reference: a quote-aware CSV reader tested against the csv module, file encodings, missing values and type inference, filter, map, group-by, sorting and joins on a table of columns, a CSV writer, and a test runner that catches planted bugs, ending with a sales report from 400 raw orders that matches pandas."
            ),
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Splitting one line, quotes and all",
                "goal": (
                    "Split one CSV line into fields with a two-state reader that keeps commas inside quoted fields and turns doubled quotes into one."
                ),
                "you_write": [
                    "split_csv_line(line, delimiter=\",\")",
                ],
                "check": (
                    "The line of order 1001 splits into the header's 6 fields where line.split(\",\") gives 7, and split_csv_line agrees with csv.reader on 2000 of 2000 random lines, malformed ones included."
                ),
            },
            {
                "title": "Whole files: records that span lines, and encodings",
                "goal": (
                    "Assemble records that contain line breaks, handle Windows line endings and blank lines, refuse an unclosed quote, and read a file by trying UTF-8 before cp1252."
                ),
                "you_write": [
                    "parse_csv(text, delimiter=\",\")",
                    "read_text(path, encodings=(\"utf-8\", \"cp1252\"))",
                ],
                "check": (
                    "The order file parses into 9 records; parse_csv agrees with csv.reader on 1000 of 1000 random files; the cp1252 file is read as cp1252 after UTF-8 fails, while UTF-8 bytes read as cp1252 give ZoÃ«,KÃ¶ln without an error."
                ),
            },
            {
                "title": "From rows to columns",
                "goal": (
                    "Store a table as a dictionary of equal-length columns, after checking for duplicate column names and ragged rows."
                ),
                "you_write": [
                    "rows_to_columns(header, rows)",
                ],
                "check": (
                    "The orders become 6 columns of 8 strings, a ragged row raises 'data row 2 has 3 fields but the header has 2', and a repeated name raises a duplicate-name error."
                ),
            },
            {
                "title": "Missing values",
                "goal": (
                    "Give every spelling of a missing value one test, and count the missing values of each column before computing anything."
                ),
                "you_write": [
                    "is_missing(text)",
                    "missing_report(columns)",
                ],
                "check": (
                    "quantity and unit_price have 1 missing value each and the other columns none; ' n/a ' is missing while '0' and 'Nancy' are not; counting with not q finds 2 missing values in [3, 0, None, 2] where there is 1."
                ),
            },
            {
                "title": "Inferring and converting types",
                "goal": (
                    "Decide each column's type from its present values, int, float, bool or str, convert every value with missing ones as None, and assemble the loader."
                ),
                "you_write": [
                    "infer_type(values)",
                    "convert_value(text, kind)",
                    "load_table(text, delimiter=\",\")",
                ],
                "check": (
                    "The orders are typed int, str, str, int, float and bool; postcode stays str, so 01234 keeps its zero; the 7 known quantities add up to 17."
                ),
            },
            {
                "title": "Filter and map",
                "goal": (
                    "Keep the rows that satisfy a predicate and add a column computed from each row, always returning a new table."
                ),
                "you_write": [
                    "filter_rows(table, predicate)",
                    "add_column(table, name, function)",
                ],
                "check": (
                    "Orders 1001, 1005 and 1008 have a quantity of at least 3; revenue is [7.5, 4.2, 12.0, None, 12.5, None, 11.5, 16.8], and the orders table still has its 6 columns."
                ),
            },
            {
                "title": "Group-by with aggregations",
                "goal": (
                    "Split the rows into groups with a dictionary keyed by tuples, summarise each group's values while skipping missing ones, and combine the results into a table."
                ),
                "you_write": [
                    "summarise(values, how)",
                    "group_indices(table, by)",
                    "aggregate(table, by, aggregations)",
                ],
                "check": (
                    "C01 has 3 orders, 8 units and 36.3 of revenue, a mean of 12.1; C04's only order has no known revenue, so its sum is 0 and its mean None; the four sums add up to 64.5, and pandas gives the same table."
                ),
            },
            {
                "title": "Sorting with keys",
                "goal": (
                    "Sort a table by one or more columns with key functions, relying on stability, with missing values last in both directions."
                ),
                "you_write": [
                    "sort_table(table, by, descending=False)",
                ],
                "check": (
                    "By revenue, descending, the orders run 1008 (16.8), 1005 (12.5), 1003 (12.0), 1007 (11.5), 1001 (7.5) and 1002 (4.2), followed by 1004 and 1006, whose revenue is missing."
                ),
            },
            {
                "title": "Joining two tables",
                "goal": (
                    "Join orders to customers through a dictionary index, as an inner or a left join, refusing duplicate lookup keys and unknown key columns."
                ),
                "you_write": [
                    "join(left, right, on, how=\"inner\")",
                ],
                "check": (
                    "The inner join has 7 rows and the left join 8; by region, North has 5 orders and 47.8 of revenue, South 2 and 16.7, and one order has no region; a duplicate C01 raises a ValueError."
                ),
            },
            {
                "title": "Writing CSV and testing the toolkit",
                "goal": (
                    "Write tables back to CSV with minimal quoting, check the round trip, and run an assert-based test suite with a small runner that is itself measured against planted bugs."
                ),
                "you_write": [
                    "format_field(value, delimiter=\",\")",
                    "to_csv(table, delimiter=\",\")",
                    "run_tests(namespace)",
                ],
                "check": (
                    "to_csv writes exactly what csv.writer writes and the file round trip returns an identical table; all 9 tests pass, and the suite catches 4 of 4 planted bugs."
                ),
            },
        ],
        "outcome": (
            "A working data toolkit in a little over 200 lines of plain Python. On a seeded shop of 400 orders it found 21 missing quantities and 14 missing prices, kept the 19 paid orders without a customer record visible, and produced a revenue report by region whose counts and units match pandas exactly and whose revenues differ by at most 1.2e-13; the one printed difference, a mean of 24.18 against 24.17, comes from a value exactly on a rounding boundary."
        ),
    },
}
