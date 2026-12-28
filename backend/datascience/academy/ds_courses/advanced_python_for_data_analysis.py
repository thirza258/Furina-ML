"""Course 13: Advanced Python for Data Analysis.

See ``datascience.academy.ml_courses`` for the detailed lesson format and
``from_scratch`` builds. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_GENERATORS = '''import tracemalloc

# 100,000 lines of a simulated export: order id, store, quantity, unit price
lines = [f"O{i:06d},{('north', 'south', 'online')[i % 3]},{i % 4 + 1},{(i % 9 + 1) * 1.25:.2f}"
         for i in range(100_000)]

def peak_kib(compute):
    tracemalloc.start()
    result = compute()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return result, peak / 1024

as_list = lambda: sum([int(line.split(",")[2]) * float(line.split(",")[3]) for line in lines])
as_generator = lambda: sum(int(line.split(",")[2]) * float(line.split(",")[3]) for line in lines)
for label, compute in (("list comprehension", as_list), ("generator expression", as_generator)):
    total, kib = peak_kib(compute)
    print(f"{label:<21} revenue {total:,.2f}   peak {kib:,.0f} KiB")

revenue = (int(line.split(",")[2]) * float(line.split(",")[3]) for line in lines)
print("first pass:", f"{sum(revenue):,.2f}", "| second pass over the same generator:", sum(revenue))
stores = {line.split(",")[1] for line in lines}                  # a set comprehension
rows_per_store = {store: sum(1 for line in lines if line.split(",")[1] == store) for store in sorted(stores)}
print("rows per store (a dict comprehension):", rows_per_store)
'''

_CODE_ITERATORS = '''class NumberedLines:
    """An iterator over lines that remembers the number of the last line it returned."""
    def __init__(self, lines):
        self._lines = iter(lines)
        self.line_number = 0
    def __iter__(self):
        return self
    def __next__(self):
        line = next(self._lines)            # raises StopIteration at the end
        self.line_number += 1
        return line.rstrip("\\n")

source = NumberedLines(["order_id,quantity\\n", "O1,3\\n", "O2,-1\\n", "O3,2\\n"])
print("iter(source) is source:", iter(source) is source)
header = next(source)
for line in source:                         # the for loop calls next() until StopIteration
    if int(line.split(",")[1]) < 1:
        print(f"line {source.line_number}: bad quantity in {line!r}")
print("lines read:", source.line_number, "| a second loop finds:", list(source))

quantities = [5, -1, -2, 7, -3, 8]
for q in quantities:                        # removing items while iterating skips the next one
    if q < 0:
        quantities.remove(q)
print("removed while iterating:", quantities)
quantities = [5, -1, -2, 7, -3, 8]
print("built as a new list:   ", [q for q in quantities if q >= 0])
'''

_CODE_DECORATORS = '''import functools
import itertools

def timed(log, clock):
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = clock()
            try:
                return func(*args, **kwargs)
            finally:
                log.append((func.__name__, clock() - start))
        return wrapper
    return decorate

log, fake_clock = [], functools.partial(next, itertools.count(0.0, 0.25))   # 0.0, 0.25, 0.5, ...
@timed(log, fake_clock)
def load(n):
    """Pretend to load n rows."""
    return n

print(load(10), load(20), "| name kept:", load.__name__, "| doc kept:", load.__doc__, "| log:", log)
print("a wrapper without functools.wraps is called:", (lambda func: lambda *args: func(*args))(load).__name__)
calls = 0
def paths(n):
    global calls
    calls += 1
    return 1 if n < 2 else paths(n - 1) + paths(n - 2)
print("uncached paths(25) =", paths(25), "after", f"{calls:,}", "calls")
paths, calls = functools.lru_cache(maxsize=None)(paths), 0
print("cached paths(25) =", paths(25), "after", calls, "calls;", paths.cache_info())
'''

_CODE_CONTEXT = '''import contextlib
class Quiet:
    def __init__(self, swallow):
        self.swallow = swallow
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, traceback):
        print(f"  __exit__ received {exc_type.__name__ if exc_type else None}, returns {self.swallow}")
        return self.swallow               # True suppresses the exception; False lets it propagate
with Quiet(swallow=True):
    int("12x")
print("after Quiet(swallow=True): the error vanished")
try:
    with Quiet(swallow=False):
        int("12x")
except ValueError as error:
    print("after Quiet(swallow=False): caught", repr(error))
@contextlib.contextmanager
def stage(name, log):
    record = {"stage": name, "ok": False}
    try:
        yield record                      # an exception in the block is re-raised here
        record["ok"] = True
    finally:
        log.append(record)                # runs either way
log = []
with stage("load", log) as record:
    record["rows"] = 20_000
with contextlib.suppress(ZeroDivisionError), stage("ratio", log):
    1 / 0
print(log)
'''

_CODE_TYPE_HINTS = '''import types
import typing

def double(quantity: int) -> int:
    return quantity * 2

print("double(3) =", double(3), "| double('3') =", repr(double("3")), "<- the hint did not stop it")
print("stored, not enforced:", double.__annotations__)

def conforms(value, hint):
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is None:
        return isinstance(value, hint) and not (isinstance(value, bool) and hint is not bool)
    if origin in (typing.Union, types.UnionType):
        return any(conforms(value, option) for option in args)
    return isinstance(value, origin) and all(conforms(item, args[0]) for item in value)

for value, hint in [(3, int), ("3", int), (True, int), ([2, 3], list[int]), ([2, "3"], list[int]),
                    (None, int | None), (2.5, int | None)]:
    name = hint.__name__ if isinstance(hint, type) else str(hint)
    print(f"{value!r:>10} conforms to {name:<12}: {conforms(value, hint)}")

quantities = ["2", "3", "1"]              # read from a CSV file: text, whatever the hint says
try:
    print(sum(quantities))
except TypeError as error:
    print("sum of text quantities:", error)
print("parsed at the boundary:", sum(int(q) for q in quantities))
'''

_CODE_DATACLASSES = '''import datetime
import math
from dataclasses import dataclass, field
@dataclass(frozen=True)
class Order:
    order_id: str
    day: datetime.date
    quantity: int
    unit_price: float
    tags: list = field(default_factory=list)   # a new list for every order
    def __post_init__(self):
        if self.quantity < 1:
            raise ValueError(f"quantity must be at least 1, got {self.quantity}")
        if not (math.isfinite(self.unit_price) and self.unit_price >= 0):
            raise ValueError(f"unit_price must be finite and at least 0, got {self.unit_price}")
order = Order("O000001", datetime.date(2024, 2, 29), 3, 4.99)
print(order, "| equal to a copy:", order == Order("O000001", datetime.date(2024, 2, 29), 3, 4.99))
for quantity, price in [(0, 4.99), (2, float("nan"))]:
    try:
        Order("O000002", datetime.date(2024, 3, 1), quantity, price)
    except ValueError as error:
        print("rejected:", error)
try:
    order.quantity = 30
except AttributeError as error:                # FrozenInstanceError is an AttributeError
    print(type(error).__name__ + ":", error)
try:
    @dataclass
    class Batch:
        rows: list = []
except ValueError as error:
    print("mutable default refused:", error)
'''

_CODE_FUNCTIONAL = '''from functools import partial, reduce
from itertools import groupby
from operator import itemgetter

sales = [("north", 3), ("online", 5), ("north", 2), ("east", 1), ("online", 4), ("north", 6)]

print("groupby on unsorted input sees", [key for key, _ in groupby(sales, key=itemgetter(0))])
wrong = {key: sum(q for _, q in group) for key, group in groupby(sales, key=itemgetter(0))}
right = {key: sum(q for _, q in group) for key, group in groupby(sorted(sales, key=itemgetter(0)), key=itemgetter(0))}
print("unsorted:", wrong)
print("sorted:  ", right)

def with_tax(price, rate):
    return round(price * (1 + rate), 2)

uk_price = partial(with_tax, rate=0.20)          # fix one argument, get a one-argument function
prices = [4.99, 12.50, 0.0, 7.25]
print("with 20% tax:", list(map(uk_price, prices)))
print("free items removed:", list(filter(None, prices)))

def compose(*stages):
    return lambda data: reduce(lambda value, stage: stage(value), stages, data)

big_orders = compose(partial(filter, lambda sale: sale[1] >= 4), partial(map, itemgetter(0)), sorted)
print("stores with an order of at least 4 units:", big_orders(sales))
'''

_CODE_VECTORISED = '''import time
import numpy as np
import pandas as pd

rng = np.random.default_rng(13)
orders = pd.DataFrame({"quantity": rng.integers(1, 6, 20_000), "unit_price": rng.uniform(1, 40, 20_000).round(2),
                       "store": rng.choice(["north", "south", "online"], 20_000)})
calls = 0

def row_revenue(row):
    global calls
    calls += 1
    return row["quantity"] * row["unit_price"]

def best_of(function, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return result, min(times)

by_row, t_row = best_of(lambda: orders.apply(row_revenue, axis=1))
by_column, t_column = best_of(lambda: orders["quantity"] * orders["unit_price"])
print(f"apply(axis=1) called the Python function {calls:,} times (3 runs of 20,000 rows)")
print("largest difference between the two results:", float((by_row - by_column).abs().max()))
print("column arithmetic at least 100 times faster:", t_row > 100 * t_column)
labels, codes = np.unique(orders["store"].to_numpy(), return_inverse=True)
totals = np.bincount(codes, weights=by_column.to_numpy())
print({str(k): round(float(v), 2) for k, v in zip(labels, totals)})
print("pandas groupby agrees:", np.allclose(totals, by_column.groupby(orders["store"]).sum().to_numpy()))
'''

_CODE_PROFILING = '''import cProfile
import functools
import pstats

RATES_TABLE = "currency,rate\\nGBP,1.00\\nEUR,0.86\\nUSD,0.79"

def rate_of(currency):
    """Parse the whole rates table to find one rate (deliberately wasteful)."""
    rows = dict(line.split(",") for line in RATES_TABLE.splitlines()[1:])
    return float(rows[currency])

orders = [(("GBP", "EUR", "USD")[i % 3], 10 + i % 7) for i in range(30_000)]

def total_in_gbp(orders):
    return round(sum(amount * rate_of(currency) for currency, amount in orders), 2)

def calls_to(function_name, func, *args):
    profiler = cProfile.Profile()
    result = profiler.runcall(func, *args)
    stats = pstats.Stats(profiler).stats
    return result, sum(row[1] for key, row in stats.items() if key[2] == function_name)

result, n = calls_to("rate_of", total_in_gbp, orders)
print(f"total {result:,.2f}; rate_of ran {n:,} times")
rate_of = functools.lru_cache(maxsize=None)(rate_of)    # total_in_gbp looks the name up at every call
result, n = calls_to("rate_of", total_in_gbp, orders)
print(f"total {result:,.2f}; rate_of ran {n:,} times after caching;", rate_of.cache_info())
'''

_CODE_PACKAGING = '''import sys
import tomllib
import types
import unittest

pyproject = tomllib.loads("""
[project]
name = "orderkit"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["numpy>=1.24"]
""")["project"]
print("declared:", pyproject["name"], pyproject["version"], pyproject["dependencies"])

module = types.ModuleType("orderkit_demo")      # what an import creates, built here from a string
exec("def parse_quantity(text):\\n    value = int(text)\\n    if value < 1:\\n        raise ValueError(text)\\n"
     "    return value\\n", module.__dict__)
sys.modules["orderkit_demo"] = module
from orderkit_demo import parse_quantity

class TestParseQuantity(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_quantity(" 3 "), 3)
    def test_rejects(self):
        for text in ["0", "-2", "2.5", ""]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_quantity(text)

result = unittest.TestResult()
unittest.defaultTestLoader.loadTestsFromTestCase(TestParseQuantity).run(result)
print(f"{result.testsRun} tests run, {len(result.failures)} failures, {len(result.errors)} errors")
del sys.modules["orderkit_demo"]
'''

SPEC = {
    "number": 13,
    "id": "advanced-python-for-data-analysis",
    "title": "Advanced Python for Data Analysis",
    "level": "Intermediate",
    "track": "Programming",
    "description": (
        "Move beyond notebook cells that work once: write Python that is readable, testable and efficient "
        "on real analysis workloads. The course covers the language features analysts rely on when code must "
        "be shared, reviewed and rerun, and it ends by packaging a small analysis library."
    ),
    "prerequisites": [
        "Python Programming for Data Science or equivalent.",
        "NumPy Fundamentals or equivalent.",
    ],
    "prerequisite_courses": ["python-for-data-science", "numpy-fundamentals"],
    "outcomes": [
        "Write comprehensions and generators that process large inputs without loading everything into memory",
        "Use decorators, context managers and dataclasses to structure reusable analysis code",
        "Apply type hints and functional helpers to make data code easier to check and review",
        "Profile a slow analysis and package the result as an installable, tested module",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────
        {
            "title": "Comprehensions and generator expressions",
            "definition": "A comprehension builds a list, set or dictionary from an iterable in a single expression, while a generator expression produces values lazily through the same syntax with parentheses.",
            "application": "Use a list comprehension to derive a clean column from raw records, and a generator expression when reading a large file line by line so memory stays bounded.",
            "pitfall": "Reusing an exhausted generator expression after it has been consumed returns nothing, which often appears as mysteriously empty output in a pipeline.",
            "objectives": [
                "Rewrite a loop that builds a list, set or dictionary as a comprehension, and say when a plain loop is clearer.",
                "Explain, with tracemalloc measurements, why summing a generator expression needs constant memory while summing a list comprehension needs memory in proportion to the input.",
                "Write a generator function such as stream_rows in Step 1 of the build and predict how many lines it has read after yielding a given number of rows.",
            ],
            "sections": [
                {
                    "title": "Four comprehensions, one pattern",
                    "body": (
                        "Every comprehension has the same three parts: an expression, one or more for clauses and optional if filters. Only the brackets decide what is built."
                        "\n\n"
                        "    [float(r[\"unit_price\"]) for r in rows if r[\"unit_price\"]]     a list\n"
                        "    {r[\"store\"] for r in rows}                                       a set\n"
                        "    {r[\"order_id\"]: r[\"store\"] for r in rows}                       a dictionary\n"
                        "    (float(r[\"unit_price\"]) for r in rows)                            a generator"
                        "\n\n"
                        "Several for clauses nest in the order they are written, so [(s, m) for s in stores for m in months] loops over months inside stores, exactly like two nested loops. An if clause filters items; a conditional expression such as x if x > 0 else 0 transforms them, and it goes before the for."
                        "\n\n"
                        "In Python 3 the loop variable of a comprehension is local to it: after the comprehension, a variable of the same name outside is unchanged. A comprehension is an expression, so it can be passed straight to a function, and a generator expression that is the only argument needs no extra parentheses: sum(q for q in quantities)."
                        "\n\n"
                        "Comprehensions are for building collections. When the body needs several statements, error handling or side effects such as printing and writing, a plain loop is clearer, and a comprehension used only for its side effects builds a list that nobody reads."
                    ),
                },
                {
                    "title": "Generator functions and lazy evaluation",
                    "body": (
                        "A function that contains yield is a generator function. Calling it runs none of its body: it returns a generator object. Each next() on that object runs the body until the next yield, hands over the yielded value and freezes the function, local variables and position included. When the body ends, next() raises StopIteration, which is how a for loop knows to stop."
                        "\n\n"
                        "Generators chain. In Step 1 of the build, stream_rows filters lines with a generator expression, feeds them to csv.reader and yields one dictionary per row; Step 6 feeds those rows to a parser that yields orders; Step 7 totals them. When the final total asks for a value, the request travels back up the chain, and exactly one line is read from the file. Nothing is computed that is not needed, so taking the first two rows with itertools.islice reads only the lines up to the second row."
                        "\n\n"
                        "Laziness moves work, and errors, to the moment of consumption. Creating stream_rows(open(path)) succeeds even if the file has a malformed line; the error appears when the loop reaches that line, perhaps many functions away from where the generator was created."
                    ),
                },
                {
                    "title": "What memory is used, and when",
                    "body": (
                        "A list comprehension stores every element before the next statement runs: one reference per item in the list's array plus the item objects themselves. A float object alone takes 24 bytes in CPython, so the memory grows in proportion to the input. A generator stores its frame and the current item, so its memory is constant."
                        "\n\n"
                        "The code below makes this measurable with tracemalloc. Summing the revenue of 100,000 order lines through a list comprehension peaks at 3,126 KiB, through a generator expression at 1 KiB, with the same total. In the build the effect is larger, because each row is a dictionary and each order a record: loading 20,000 rows into lists peaks at about 15,000 KiB, while the streaming load stays near 54 KiB at 5,000 and at 20,000 rows."
                        "\n\n"
                        "Streaming is not faster per item; the two loads in Step 8 take about the same time. It is what makes a job possible at all when the input is larger than memory. Lists remain the right tool when the data must be read twice, sorted, indexed, counted with len() or shared between functions. sorted() and len(list(...)) silently build the full list, so one of them in a pipeline cancels the streaming."
                    ),
                },
                {
                    "title": "How generator pipelines fail",
                    "body": (
                        "Beyond the exhausted generator, three failure modes recur in data code."
                        "\n\n"
                        "- A generator that reads a file outlives the with block that opened it. A function that returns stream_rows(handle) from inside with open(path) as handle returns a generator over a closed file, and the first next() raises ValueError: I/O operation on closed file. Either consume the rows inside the block or make the generator open the file itself.\n"
                        "- Debugging consumes data. Printing list(rows) to inspect a generator uses up the rows the rest of the pipeline was meant to read, so the bug seems to disappear when the print is added and the totals become zero.\n"
                        "- Materialising by accident. A len(), a sorted() or a list() added for convenience in one stage turns a constant-memory pipeline into one that holds the whole file, and nothing fails until the file is large."
                        "\n\n"
                        "The defence is to measure: the counting probe of the build notebook proves that stream_rows reads exactly 5 lines to produce its first two rows in the test case, and tracemalloc proves that the peak stays flat as the input grows."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how much memory a streaming load saves",
                "body": (
                    "Step 8 of the build loads two exports two ways and measures each with tracemalloc. Reading every row into a list and parsing every row into a list of orders peaks at 3,733 KiB for 5,000 rows and 15,015 KiB for 20,000 rows. The streaming load, which totals each order as soon as it is parsed, peaks at about 54 KiB for both files."
                    "\n\n"
                    "The list load grows by (15,015 − 3,733) / 15,000 = 0.752 KiB, about 770 bytes, per extra row: a dictionary of six strings, an order record and its fields. If that rate held, a quarter of 5 million order lines would need about 0.752 × 5,000,000 KiB ≈ 3.6 GiB before a single total was computed, while the streaming load would still need tens of KiB. The projection assumes the growth stays linear, which is reasonable for lists of similar rows but worth checking on a real file."
                    "\n\n"
                    "The time does not change much: both loads took about 0.2 seconds for 20,000 rows on the computer used to write the notebook. The choice between them is therefore about memory and about how many passes the analysis needs. One pass to total revenue: stream. Several passes, sorting or random access: load a list, or a DataFrame, and accept the memory."
                ),
            },
            "code": {
                "title": "List comprehension versus generator expression, measured",
                "source": _CODE_GENERATORS,
                "explanation": (
                    "Both forms compute the same revenue, 1,562,475.00, from 100,000 simulated order lines, but the list comprehension peaks at 3,126 KiB of traced memory while the generator expression peaks at 1 KiB, because it holds one value at a time. Summing the same generator a second time gives 0: it is exhausted and says nothing. The set comprehension finds the 3 stores and the dictionary comprehension counts 33,334 rows for north and 33,333 each for online and south."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, wrap io.StringIO(TEXT) in the counting probe, call next() once on stream_rows and print how many lines were read. Explain the number from the first lines of the export.",
                "Rewrite rows_per_store in the code above so that it reads the lines once instead of three times, with a dictionary and a single loop, and compare the peak memory of both versions with tracemalloc.",
                "Write one generator expression that yields the revenue of each online order line, then pass it to both max() and sum(). Explain the result of the second call and fix it in two different ways.",
                "Add sorted() around the rows in a copy of load_streaming from Step 8 of the build and measure its peak memory with profile_call. What did the sort cost, and why?",
            ],
            "build_step": 1,
        },
        # ── 2 ────────────────────────────────────────────────────────────────
        {
            "title": "Iterators and the iteration protocol",
            "definition": "An iterator is an object that returns its next item from __next__ and raises StopIteration when exhausted, and every for loop relies on this protocol.",
            "application": "Streaming database rows or log lines as iterators lets an analysis process inputs larger than memory without materialising a full list.",
            "pitfall": "Mutating a list while iterating over it shifts later elements and silently skips records, so collect changes and apply them after the loop.",
            "objectives": [
                "Desugar a for loop into iter(), next() and StopIteration, and tell an iterable from an iterator by checking whether iter(x) is x.",
                "Write an iterator class with __iter__ and __next__ that carries state other code reads, as NumberedLines does in Step 2 of the build.",
                "Consume part of a stream with next(), itertools.islice and itertools.chain without losing the items that remain.",
            ],
            "sections": [
                {
                    "title": "The protocol behind every for loop",
                    "body": (
                        "A for loop asks its object for an iterator once, then asks the iterator for one item at a time until it signals the end:"
                        "\n\n"
                        "    iterator = iter(rows)            calls rows.__iter__()\n"
                        "    while True:\n"
                        "        try: row = next(iterator)    calls iterator.__next__()\n"
                        "        except StopIteration: break\n"
                        "        body(row)"
                        "\n\n"
                        "The loop ends when next() raises StopIteration, which the for statement catches; any other exception raised by next() propagates as usual."
                        "\n\n"
                        "Everything that works in a for loop works through these two calls: lists, tuples, strings, dictionaries (which yield their keys), sets, ranges, files (which yield lines), csv.reader objects, generators, and the lazy results of zip, map, filter and enumerate."
                        "\n\n"
                        "Functions that consume iterables, such as sum, max, sorted, list, dict and str.join, use the same protocol, which is why they accept a generator as readily as a list."
                        "\n\n"
                        "next(iterator, default) returns the default instead of raising StopIteration when the iterator is empty. It is the safe way to read a header that might not exist, and stream_rows uses next(reader, []) for exactly that."
                    ),
                },
                {
                    "title": "Iterables and iterators are different things",
                    "body": (
                        "An iterable is anything iter() accepts. An iterator is the object iter() returns: it has __next__ and an __iter__ that returns itself. The difference decides whether an object can be looped over twice."
                        "\n\n"
                        "- A list is an iterable but not an iterator. Each iter(list) returns a new iterator that starts at the beginning, so a list can be looped over any number of times, even in nested loops over the same list.\n"
                        "- A generator, a file object, a csv.reader and a map object are their own iterators: iter(x) is x. A second loop continues where the first stopped, usually at the end.\n"
                        "- A range is an iterable that computes its numbers on demand: it is lazy and re-iterable at the same time."
                        "\n\n"
                        "For library code this has a practical consequence. A function that receives rows and needs two passes must either require a re-iterable container and say so, or take one list(rows) deliberately. A function that needs one pass should call iter(rows) once and work with that iterator, as chunked in Step 1 of the build does, so that it behaves the same for a list and for a stream."
                    ),
                },
                {
                    "title": "When to write an iterator class",
                    "body": (
                        "A generator function is the shortest way to write an iterator, and usually the best. A class is worth its extra lines when other code needs to read or control the iterator's state while it runs."
                        "\n\n"
                        "NumberedLines in Step 2 of the build is the typical case. It wraps a file, counts the lines it hands out and exposes line_number. csv.reader asks it for one line per row, so after each row that stream_rows yields, the pipeline can report the exact line of the file the row came from. A generator could count lines too, but nothing outside it could read the count."
                        "\n\n"
                        "The class follows four rules: __init__ calls iter() on its input once; __iter__ returns self; __next__ takes the next underlying item before changing any state, so that the StopIteration raised at the end leaves line_number at the number of the last real line; and once exhausted it stays exhausted. Inside a generator function, by contrast, never raise StopIteration yourself: since Python 3.7 it is converted into a RuntimeError, and a plain return ends the generator."
                    ),
                },
                {
                    "title": "Taking part of a stream without losing the rest",
                    "body": (
                        "Streams cannot be indexed or rewound, so the standard library offers tools that consume exactly what they need."
                        "\n\n"
                        "- next(iterator) takes one item, for example a header row before the data.\n"
                        "- itertools.islice(iterator, start, stop) yields a slice of a stream lazily: islice(rows, 100, 105) skips 100 rows and yields 5, reading 105 rows in total and nothing beyond.\n"
                        "- itertools.chain([first], iterator) puts an item back in front of the remaining ones. peek in Step 2 of the build uses it to inspect the header of an export and still hand the full stream to the next stage."
                        "\n\n"
                        "peek has one subtle point. To tell an empty input from one whose first item is None, it must not use None as its signal for nothing there: next(iterator, None) cannot distinguish the two. A private sentinel object, created once with object(), can never be an item of the input, so first is sentinel is an unambiguous test. The build's check includes the input [None, 5] for exactly this reason."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: tracing a numbered stream and a list that shrinks",
                "body": (
                    "Feed NumberedLines five lines: a comment, the header order_id,quantity, the row O1,3, a blank line and the row O2,-1. stream_rows asks for lines one at a time. Its filter reads line 1, a comment, and discards it; csv.reader then receives line 2 as the header. Asking for the first row reads line 3, so the row O1 comes out while line_number is 3. Asking for the second row reads line 4, blank and discarded, then line 5: the row O2 comes out with line_number 5, the right line to quote in an error report even though it is only the second row."
                    "\n\n"
                    "Now the trap of changing a list during a loop. Start from [5, −1, −2, 7, −3, 8] and remove each negative number inside a for loop over the same list. The loop's index moves 0, 1, 2, 3, 4. At index 1 it removes −1, so −2 moves into index 1; the loop moves on to index 2, which now holds 7, and −2 is never examined. At index 3 it removes −3, the list has 4 items, and the loop ends. The result is [5, −2, 7, 8]: one negative value survived and nothing warned. Building a new list with a comprehension gives [5, 7, 8]."
                ),
            },
            "code": {
                "title": "An iterator class with a line counter, and a list that changes under its loop",
                "source": _CODE_ITERATORS,
                "explanation": (
                    "iter(source) is source prints True: NumberedLines is its own iterator. After the header is taken with next(), the for loop flags line 3, the row O2 with quantity −1, and finishes with 4 lines read; a second loop finds an empty list because the iterator stays exhausted. Removing negative values while iterating leaves [5, −2, 7, 8], skipping −2, while the comprehension builds the correct [5, 7, 8]."
                ),
            },
            "practice": [
                "In Step 2 of the build, call peek on a NumberedLines over the export and print line_number before and after. Then explain why the first row without a price is order O001052 but line 1055.",
                "Write a class Countdown(n) whose __iter__ is a generator method, so it can be looped over many times, and a class CountdownIterator(n) that can be used once. Show the difference with two consecutive for loops.",
                "Print rows 100 to 104 of the export with itertools.islice over stream_rows, wrap the lines in the build's counting probe, and state how many lines were read.",
                "Change NumberedLines.__next__ so that it increments line_number before calling next() on the underlying lines. Which check of the build fails, and why?",
            ],
            "build_step": 2,
        },
        # ── 3 ────────────────────────────────────────────────────────────────
        {
            "title": "Decorators",
            "definition": "A decorator is a callable that takes a function and returns a wrapper, usually to add logging, timing, caching or retry behaviour without editing the function body.",
            "application": "A retry decorator around an API client centralises backoff policy, and a timing decorator records how long each data-loading step takes.",
            "pitfall": "A decorator without functools.wraps loses the original name, docstring and signature, which breaks introspection, documentation and some frameworks.",
            "objectives": [
                "Write a decorator and a decorator factory with functools.wraps, and explain what the @ line does when the function is defined.",
                "Make a timing decorator testable by passing in its clock, and check its log exactly with a fake clock, as timed does in Step 3 of the build.",
                "Decide when memoising is safe and read its hit and miss counts to judge whether a cache pays for itself.",
            ],
            "sections": [
                {
                    "title": "Functions are values, and closures remember",
                    "body": (
                        "In Python a function is an ordinary object. It can be stored in a variable, put in a dictionary, passed to another function and returned from one. A function defined inside another function can use the outer function's variables, and it keeps them alive after the outer function has returned: it is a closure."
                        "\n\n"
                        "A decorator combines both facts. It receives a function, defines a wrapper that calls it, and returns the wrapper; the wrapper remembers the original through the closure. The @ syntax is applied once, when the def statement runs:"
                        "\n\n"
                        "    @timed(log)                   is the same as      def load(path): ...\n"
                        "    def load(path): ...                                load = timed(log)(load)"
                        "\n\n"
                        "Stacked decorators apply from the bottom up: the one nearest the def wraps the function first, and the top one wraps the result, so the top wrapper runs first on every call. With timed above memoise, the timing includes the cache look-up; with memoise above timed, a cache hit skips the timing entirely and nothing is logged. Neither is wrong, but the order changes what the log means."
                    ),
                },
                {
                    "title": "Anatomy of a robust decorator",
                    "body": (
                        "A decorator that works on one function can still break others. Four habits make it safe to apply anywhere:"
                        "\n\n"
                        "1. The wrapper accepts any positional and keyword arguments and passes them on unchanged, so the decorated function keeps its signature.\n"
                        "2. It returns the original's result, which is easy to forget when the wrapper does something after the call.\n"
                        "3. Work that must happen whatever the outcome, such as logging a duration or releasing a resource, goes in a finally block, and the exception, if any, continues to the caller.\n"
                        "4. functools.wraps copies the name, qualified name, docstring and module onto the wrapper and sets __wrapped__, through which tests and tools can still reach the undecorated function."
                        "\n\n"
                        "A decorator that needs settings, such as a log to write to or a number of retries, is a factory: a function of the settings that returns the decorator. That makes three nested functions, which reads awkwardly at first but follows one rule: settings in the outer level, the function in the middle, the call's arguments in the inner level. timed(log, clock) in the build is built this way, and so is retry in its first exercise."
                    ),
                },
                {
                    "title": "Memoising: when it is correct and when it pays",
                    "body": (
                        "A memoised function looks its arguments up in a dictionary before computing. That is correct only for pure functions, whose result depends on nothing but their arguments and whose call has no side effect that matters. Memoising a function that reads the clock, a file or a database returns stale answers without any error."
                        "\n\n"
                        "Three practical limits follow from the dictionary:"
                        "\n\n"
                        "- The arguments must be hashable. A list argument raises TypeError: unhashable type, so pass a tuple or memoise a function of the parts you need.\n"
                        "- The cache returns the same object every time. If a caller modifies a cached list or dictionary, every later caller sees the modified one.\n"
                        "- An unbounded cache keeps every result for the life of the program. functools.lru_cache(maxsize=n) bounds it by evicting the least recently used entry, and cache_info() reports hits, misses and the current size."
                        "\n\n"
                        "Whether a cache pays depends on two numbers: the hit rate, and the cost of a miss compared with the cost of a look-up. Caching a cheap function with a high hit rate saves little; caching an expensive function that is called with the same arguments thousands of times can halve a job, as profiling shows in Step 8 of the build."
                    ),
                },
                {
                    "title": "Testing code that depends on time",
                    "body": (
                        "A timing decorator that calls time.perf_counter directly cannot be tested exactly: every run measures something different, so the only possible assertion is that a duration is positive, which a broken decorator might also satisfy. The fix is a design choice, not a testing trick: take the clock as an argument, with time.perf_counter as the default."
                        "\n\n"
                        "In production the default applies and nothing changes. In a test, a fake clock returns a scripted sequence. The build's fake_clock returns 0.0, 0.25, 0.5 and so on, one value per call, so a decorated call that reads the clock twice takes exactly 0.25 seconds, and the test can assert the whole log, including the entry for a call that raised an exception."
                        "\n\n"
                        "The same idea, passing in whatever the code would otherwise reach out for, applies to every source of variation: retry takes its sleep function, so a test can record the waits instead of waiting; a sampler takes a random generator with a seed; a report takes today's date. Code written this way needs no patching to be tested, and its tests run in milliseconds."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: counting what a cache saves",
                "body": (
                    "In Step 3 of the build, weekday_of turns a date string such as 2024-02-29 into the name of its weekday. The export has 20,000 order lines but only 95 distinct date strings: the 91 days from 1 January to 31 March 2024, and 4 impossible dates. Memoised, the function misses 95 times, once per distinct string, and hits 19,905 times, a hit rate of 19,905 / 20,000 = 99.5%. functools.lru_cache(maxsize=None) reports exactly the same counts."
                    "\n\n"
                    "A high hit rate does not by itself mean a large saving. If a miss costs about as much as the bookkeeping of a hit, the cache saves nothing; the saving is roughly the number of hits times the difference between the two costs, which only a measurement can supply."
                    "\n\n"
                    "Recursion shows the other extreme. paths(25), defined by paths(n) = paths(n − 1) + paths(n − 2) with paths(0) = paths(1) = 1, equals 121,393. Computed naively it makes 242,785 calls, because the same values are recomputed again and again. With lru_cache it makes 26 calls, one for each n from 0 to 25, and 23 look-ups hit the cache. The number of calls falls from exponential in n to linear."
                ),
            },
            "code": {
                "title": "A testable timing decorator and a cache that changes the call count",
                "source": _CODE_DECORATORS,
                "explanation": (
                    "With the fake clock each call to load takes exactly 0.25 seconds, so the log is [('load', 0.25), ('load', 0.25)], and functools.wraps keeps the name load and the docstring. A wrapper built without wraps reports the name of the lambda that made it. The naive paths(25) returns 121,393 after 242,785 calls; wrapped in lru_cache it returns the same value after 26 calls, with 23 hits and 26 misses in cache_info()."
                ),
            },
            "practice": [
                "In Step 3 of the build, decorate count_rows with both timed and memoise, in both orders. Call it twice with TEXT and explain what the timing log records each time.",
                "Write a decorator count_calls that stores the number of calls on wrapper.calls, apply it to weekday_of and check the count after processing the build's 20,000 date strings.",
                "Apply memoise from Step 3 to a function whose argument is a list. Read the error, then change the function to take a tuple and check the hits and misses.",
                "Using the build's fake_clock, decorate a function that raises KeyError with timed and confirm that the call is logged with 0.25 seconds and that the KeyError still reaches you.",
            ],
            "build_step": 3,
        },
        # ── 4 ────────────────────────────────────────────────────────────────
        {
            "title": "Context managers",
            "definition": "A context manager defines __enter__ and __exit__ and guarantees that cleanup runs when a with block ends, whether normally or through an exception.",
            "application": "Use a context manager for database connections, temporary files and timing blocks so resources are released even when a query fails.",
            "pitfall": "Assuming a context manager suppresses exceptions by default is wrong, because suppression requires __exit__ to return True explicitly.",
            "objectives": [
                "Explain a with statement in terms of __enter__, try and finally, and __exit__, including what __exit__ receives and what its return value decides.",
                "Write a context manager both as a class and as a generator decorated with contextlib.contextmanager, as AtomicWriter and stage do in Step 4 of the build.",
                "Use a write-then-rename pattern so that a failed run never leaves a truncated output, and prove it with a block that fails on purpose.",
            ],
            "sections": [
                {
                    "title": "What a with statement does",
                    "body": (
                        "A with statement is a try and finally block with the set-up and the clean-up packaged in one object:"
                        "\n\n"
                        "    with manager as value:          value = manager.__enter__()\n"
                        "        body                        try: body\n"
                        "                                    finally: manager.__exit__(type, exception, traceback)"
                        "\n\n"
                        "The value after as is whatever __enter__ returns: for open() the file itself, for AtomicWriter the handle of its temporary file, for stage the dictionary that the block may fill. If the body raises, __exit__ receives the exception's class, the exception and its traceback; if the body finishes, it receives three None values. The precise rule for the return value is that a true value suppresses the exception and anything else lets it propagate, and a missing return statement returns None."
                        "\n\n"
                        "Several managers can share one statement, as in with open(a) as src, open(b, \"w\") as dst. They are entered from left to right and exited in reverse order, so the last one opened is the first one closed. When the number of managers is only known at run time, contextlib.ExitStack enters them one by one and exits all of them in reverse order, however the block ends."
                    ),
                },
                {
                    "title": "A class or a generator",
                    "body": (
                        "There are two ways to write a context manager, and they suit different jobs."
                        "\n\n"
                        "A class with __enter__ and __exit__ suits a manager that holds state and resources. AtomicWriter in Step 4 of the build keeps the final path, the temporary path and the open handle; its __exit__ inspects exc_type to choose between renaming and deleting, and returns False so that nothing is swallowed."
                        "\n\n"
                        "A generator decorated with contextlib.contextmanager suits a manager that is mostly a before and an after. The code before yield is the set-up, the yielded value is what as receives, and the code after yield is the clean-up. If the block raises, the exception is re-raised inside the generator at the yield, so clean-up that must always happen belongs in a finally around the yield; code placed after the yield without a finally runs only when the block succeeds. The generator must yield exactly once."
                        "\n\n"
                        "stage in the build is written this way: it creates its record, yields it, marks it ok when the block finishes and, in the finally, stores the duration and appends the record to the log. Because it catches nothing, the error that ended the block reaches the caller after it has been logged."
                    ),
                },
                {
                    "title": "Writing a file all or nothing",
                    "body": (
                        "A report written directly to its final path is visible to readers while it is being written, and if the program fails half way it stays half written. Nothing marks it as incomplete: the next reader, a dashboard or a colleague, sees a well-formed CSV with some rows missing."
                        "\n\n"
                        "The standard remedy has three steps:"
                        "\n\n"
                        "1. Write the new content to a temporary file in the same folder as the destination.\n"
                        "2. Close it, so that everything is flushed from Python's buffers.\n"
                        "3. On success, rename it over the destination with os.replace; on failure, delete it and leave the destination as it was."
                        "\n\n"
                        "os.replace overwrites an existing destination on every operating system, which os.rename does not do on Windows, and on POSIX systems the rename is atomic when both paths are on the same file system: a reader sees either the old file or the new one, never a mixture. That is why the temporary file goes in the same folder rather than in the system's temporary directory. One limit remains: a power cut just after the rename can still lose data that the operating system had not yet written to disk; os.fsync on the file before renaming closes that gap at some cost in speed."
                    ),
                },
                {
                    "title": "Context managers in the standard library",
                    "body": (
                        "Many objects a data analyst uses daily are already context managers, and knowing what each one's exit does avoids surprises."
                        "\n\n"
                        "- open() closes the file, flushing what was written.\n"
                        "- tempfile.TemporaryDirectory() deletes the folder and everything in it; the build notebook writes every file inside one.\n"
                        "- contextlib.suppress(SomeError) swallows one named exception class on purpose, which states the intention far more clearly than an empty except block.\n"
                        "- contextlib.redirect_stdout(buffer) captures printed output, which the course's own tests use to check that each lesson's code prints something.\n"
                        "- A sqlite3 connection used in a with statement commits the transaction if the block succeeds and rolls it back if it fails, but it does not close the connection, which surprises many people.\n"
                        "- decimal.localcontext() changes the precision of decimal arithmetic only inside the block."
                        "\n\n"
                        "The last two show that exit means whatever the manager defines, not always closing. Read the documentation of a manager before relying on what its exit does."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what a failed report leaves behind",
                "body": (
                    "Take the build's revenue report: a header and one line per store, 6 lines and 89 bytes in all, with totals of 67,695.77 for east, 87,063.44 for north, 198,848.21 for online, 77,656.65 for south and 56,088.81 for west, 487,352.88 together."
                    "\n\n"
                    "Suppose the program fails while preparing the fourth store's line. Written directly with open(path, \"w\"), the report already holds the header and three stores, 4 lines and 60 bytes. It is a valid CSV, and anyone who sums it reports 67,695.77 + 87,063.44 + 198,848.21 = 353,607.42, which is 133,745.46 short of the true total, with no sign that two stores are missing."
                    "\n\n"
                    "Written through AtomicWriter, the failing run writes the same three lines into report.csv.tmp. When the exception leaves the block, __exit__ closes the handle, sees an exception, deletes the temporary file and returns False. The folder holds only the previous report, complete with 6 lines, and the exception reaches the caller, so the failure is reported instead of hidden. Run again once the problem is fixed, the writer replaces the old report in a single rename."
                ),
            },
            "code": {
                "title": "Suppressing or propagating, and a logged stage",
                "source": _CODE_CONTEXT,
                "explanation": (
                    "Both managers receive the ValueError from int('12x'). Quiet(swallow=True) returns True, so the error vanishes and the program continues; Quiet(swallow=False) returns False, so the error propagates and is caught outside. The generator-based stage logs {'stage': 'load', 'ok': True, 'rows': 20000} for the block that succeeded and {'stage': 'ratio', 'ok': False} for the division by zero, which contextlib.suppress then swallows on purpose, outside the stage."
                ),
            },
            "practice": [
                "In Step 4 of the build, replace AtomicWriter by a plain open() in the cell that writes the report twice. What does the folder contain after the failed second write, and what would a reader conclude from it?",
                "Write a context manager working_directory(path) with contextlib.contextmanager that changes into path with os.chdir and always changes back, and test it with a block that raises.",
                "Put stage and AtomicWriter in one with statement and make the block fail. In which order do their exits run, and what do the stage log and the folder show?",
            ],
            "build_step": 4,
        },
        # ── 5 ────────────────────────────────────────────────────────────────
        {
            "title": "Type hints for analysis code",
            "definition": "Type hints annotate expected argument and return types for readers and static checkers but are not enforced by the Python interpreter at runtime.",
            "application": "Annotating the boundary functions of an analysis package catches wrong argument order and Optional handling errors before a notebook run.",
            "pitfall": "An annotation such as list[int] does not convert values, so data read as strings still behave as strings until explicitly parsed.",
            "objectives": [
                "Annotate a data function with list[float], dict[str, float] and X | None, and state what Python does with the hints (stores them) and what it does not do (check or convert values).",
                "Inspect hints while the code runs with typing.get_type_hints, get_origin and get_args, as conforms does in Step 5 of the build.",
                "Choose where runtime checks are worth their cost, and apply the rules that bool is a subclass of int and that an int is accepted where a float is expected.",
            ],
            "sections": [
                {
                    "title": "What a hint says, and what Python does with it",
                    "body": (
                        "A hint documents a contract: def top_stores(totals: dict[str, float], k: int = 3) -> list[str] says that totals maps store names to amounts, k is a whole number and the result is a list of names. Since Python 3.9 the built-in collections can be parameterised directly, as in list[int] and dict[str, float], and since Python 3.10 a union is written int | None, the same as typing.Optional[int]."
                        "\n\n"
                        "The interpreter stores the hints in the function's __annotations__ and otherwise ignores them. It does not check an argument, it does not convert one, and a wrong value passes straight into the body. Whether the mistake then raises an error depends on what the body does with it: \"3\" * 2 is \"33\", a perfectly valid string, while \"3\" * 4.99 raises TypeError."
                        "\n\n"
                        "So hints help in three ways that do not depend on run time: they tell a reader what a function expects, they let an editor complete names and flag mistakes as you type, and they let a static checker examine the whole program before it runs. Turning them into checks while the program runs is a separate, deliberate step."
                    ),
                },
                {
                    "title": "What a static checker catches",
                    "body": (
                        "A static type checker such as mypy or pyright reads the source code, not the data, and follows the hints through every call. In analysis code it reliably catches a few kinds of mistake that otherwise surface only on unusual data."
                        "\n\n"
                        "- Arguments in the wrong order or of the wrong kind in your own code, such as passing a store name where a quantity is expected.\n"
                        "- Optional values used as if they were always present. dict.get returns a value or None, so its hint includes None, and the checker insists that you handle the None before doing arithmetic with the result.\n"
                        "- Return values used inconsistently, for example a function that returns a list in one branch and None in another."
                        "\n\n"
                        "What it cannot see is the content of a file or an API response, because those exist only at run time: to the checker, every value from csv.reader is a str, which is true, and nothing more. That is why the boundary where data enters a library, here parse_order in Step 6 of the build, converts and checks values explicitly, and the code behind the boundary can trust its hints."
                    ),
                },
                {
                    "title": "Checking hints at run time",
                    "body": (
                        "The typing module exposes hints as objects that a program can inspect. typing.get_type_hints(func) returns them evaluated, even when they were written as strings. typing.get_origin(list[int]) is list and typing.get_args(list[int]) is (int,); for a plain class such as int the origin is None; for int | None the origin is a union type and the arguments are (int, NoneType)."
                        "\n\n"
                        "conforms in Step 5 of the build turns these pieces into a recursive check:"
                        "\n\n"
                        "    conforms(v, Any) = True\n"
                        "    conforms(v, A | B) = conforms(v, A) or conforms(v, B)\n"
                        "    conforms(v, list[T]) = isinstance(v, list) and every item conforms to T\n"
                        "    conforms(v, C) = isinstance(v, C), for a plain class C"
                        "\n\n"
                        "Two rules refine the plain-class case. bool is a subclass of int, so isinstance(True, int) is True and a quantity of True would pass; conforms rejects a bool wherever another class is expected. And by the convention of the typing specification an int is acceptable where a float is expected."
                        "\n\n"
                        "enforce_types then binds each call's arguments to parameter names with inspect.signature and checks each one, and the result."
                    ),
                },
                {
                    "title": "The cost of checking, and where to spend it",
                    "body": (
                        "A runtime check costs time on every call, and its cost grows with the size of the value: conforms on a list[float] of a million numbers inspects a million numbers. In Step 8 of the build the profiler shows the bill for validating records: conforms runs 119,760 times while building 19,960 order records, six fields each: the 19,900 valid orders and 60 that break a business rule."
                        "\n\n"
                        "That suggests a policy rather than a rule:"
                        "\n\n"
                        "- Check where data enters: rows from files, responses from services, arguments to a library's public functions. A clear TypeError there saves hours of tracing a wrong value through ten functions.\n"
                        "- Trust the inside: functions that only receive values produced by already-checked code need no runtime checks, and a static checker covers them.\n"
                        "- Check whole columns, not each value, when data is large: one pass that confirms a pandas column's dtype replaces a million isinstance calls."
                        "\n\n"
                        "NumPy arrays and DataFrames need more than a class check in any case. A hint of np.ndarray says nothing about the element type or shape, and DataFrame says nothing about the columns, so a boundary that receives them should check the dtype, the shape and the required columns explicitly."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a quantity read as text",
                "body": (
                    "A function line_total(quantity: int, price: float) -> float returns quantity * price. The hints are clear, and a CSV reader delivers the quantity as the string \"2\"."
                    "\n\n"
                    "With a price of 4.99 the mistake is loud: Python raises TypeError: can't multiply sequence by non-int of type 'float'. With a whole-number price of 5 it is silent: \"2\" * 5 repeats the string and returns \"22222\", a five-character string where a total of 10 was promised, and the error surfaces later, if at all, far from its cause."
                    "\n\n"
                    "Decorated with enforce_types from Step 5 of the build, the same call fails at once with line_total(): quantity should be int, got str, naming the function, the argument and both types."
                    "\n\n"
                    "Booleans need the second rule. sum([True, True, 3]) is 5, because isinstance(True, int) is True and True counts as 1. A quantity column that a reader parsed as booleans would therefore add up without complaint; conforms rejects True where an int is expected, and the build's Order record raises TypeError for it."
                ),
            },
            "code": {
                "title": "Hints are stored, not enforced, until you check them",
                "source": _CODE_TYPE_HINTS,
                "explanation": (
                    "double(3) is 6, but double('3') returns '33' because the hint int is stored in __annotations__ and never enforced. The small conforms accepts 3 for int, [2, 3] for list[int] and None for int | None, and rejects '3', True, [2, '3'] and 2.5. Summing quantities read as text fails with unsupported operand type(s) for +: 'int' and 'str'; parsing them at the boundary gives 6."
                ),
            },
            "practice": [
                "In Step 5 of the build, decorate a function revenue_of(orders: list[Order]) -> float with enforce_types and call it with the 19,900 orders. Measure the cost of the check with profile_call from Step 8.",
                "Extend conforms to support typing.Literal by checking that the value is one of get_args(hint), and add test cases with Literal['north', 'south'].",
                "Run a static checker such as mypy on a file containing line_total and a call line_total('2', 5). Which mistakes does it report, and which would it miss if the '2' came from csv.reader?",
            ],
            "build_step": 5,
        },
        # ── 6 ────────────────────────────────────────────────────────────────
        {
            "title": "Dataclasses for structured records",
            "definition": "The dataclass decorator generates __init__, __repr__ and equality methods from annotated fields, reducing boilerplate for small structured records.",
            "application": "A frozen dataclass is a clear container for analysis parameters or a validated row record passed between pipeline stages.",
            "pitfall": "A mutable default such as a list must use field(default_factory=list), because a shared default object would be reused across instances.",
            "objectives": [
                "Define a frozen dataclass with typed fields and a __post_init__ that validates them, as Order does in Step 6 of the build.",
                "List the methods @dataclass generates and the options that change them: frozen, order, slots and field with default_factory.",
                "Convert rows of text into records at the boundary with a parser that lets every invalid row raise, and count the rejected rows by reason.",
            ],
            "sections": [
                {
                    "title": "What the decorator writes",
                    "body": (
                        "@dataclass reads the class's annotated fields, in order, and generates methods from them:"
                        "\n\n"
                        "- __init__, taking the fields as arguments, with defaults where the class gives them;\n"
                        "- __repr__, which shows every field, so a printed record is readable;\n"
                        "- __eq__, which compares two records field by field, as a tuple of values.\n"
                        "- With order=True it also writes the comparison operators, so records sort by their fields in order.\n"
                        "- With frozen=True assigning to a field raises FrozenInstanceError, and a __hash__ is generated too, so frozen records can be dictionary keys and set members, provided every field is hashable. Freezing is shallow: a list stored in a field can still be changed in place.\n"
                        "- With slots=True (Python 3.10 and later) each instance stores its fields in fixed slots instead of a per-instance dictionary, which saves memory when there are many records."
                        "\n\n"
                        "The module also provides tools that work on any dataclass: fields() lists the fields with their types, asdict() and astuple() convert a record into plain containers, and replace(record, quantity=2) builds a new record with one field changed. replace calls __init__, so the new record is validated like any other."
                    ),
                },
                {
                    "title": "Validation in __post_init__",
                    "body": (
                        "The generated __init__ ends by calling __post_init__ if the class defines one. That is the place for validation, and the rule is simple: raise if the record would be invalid, so that an invalid record never exists."
                        "\n\n"
                        "Order in Step 6 of the build checks in two stages. First the types: for each field from dataclasses.fields, the value must conform to its hint, or TypeError is raised. Then the business rules, which may assume the types are right: quantity is at least 1, unit_price is a finite number of at least 0, and store is one of the five stores. Checking the types first matters, because a rule such as quantity < 1 applied to the string \"2\" raises its own confusing TypeError."
                        "\n\n"
                        "Freezing completes the guarantee. A frozen record that passed __post_init__ cannot be changed afterwards, so every function that receives an Order can rely on its rules without checking them again. A correction is made by building a new record with dataclasses.replace, which runs the validation again."
                        "\n\n"
                        "NaN deserves its own rule. float(\"nan\") converts without error, and every comparison with NaN is false, so a test written as unit_price < 0 lets it through. Only math.isfinite, or an explicit math.isnan, catches it."
                    ),
                },
                {
                    "title": "Parsing at the boundary",
                    "body": (
                        "Records are only as good as the conversion that builds them, so conversion belongs in one function at the edge of the library. parse_order in Step 6 of the build takes a row of strings from stream_rows and returns an Order: it parses the date with datetime.date.fromisoformat, the quantity with int and the price with float, and normalises the store by stripping spaces and lowering its case."
                        "\n\n"
                        "Two design decisions are visible in it. The normalisation is a decision about the data, that \" North \" means north, and keeping it in one function lets a reviewer see it and change it in one place. And the parser does not catch anything: every failed conversion and every broken rule raises, and the caller decides what to do. In the build the caller keeps a list of rejected rows with their line number and reason, which a reviewer can act on."
                        "\n\n"
                        "Applied to the build's export, the parser turns 20,000 rows into 19,900 orders and 100 rejections: 50 quantities below 1, 25 empty prices, 15 impossible dates and 10 rows from a store that does not exist. Those are exactly the faults the simulation planted, and each rejection says what was wrong."
                    ),
                },
                {
                    "title": "Records at scale, and the alternatives",
                    "body": (
                        "Validating each record costs time per row. In Step 8 of the build the profiler finds that building 19,960 order records spent about half of its time re-evaluating the same type hints in __post_init__, which one memoised helper removed. For thousands of rows per second that is fine; for tens of millions, validating whole columns in pandas or NumPy is the faster design, at the price of per-row error messages."
                        "\n\n"
                        "Other ways to describe a record each make a different trade-off:"
                        "\n\n"
                        "- typing.NamedTuple gives an immutable record that is also a tuple, can be unpacked and indexed, and is very light, but has no natural place for validation.\n"
                        "- typing.TypedDict describes the keys and value types of a plain dictionary for a static checker only; at run time it is an ordinary dict and checks nothing.\n"
                        "- Third-party libraries such as pydantic convert and validate fields automatically from their hints, which suits data from APIs.\n"
                        "- A plain class with a hand-written __init__ gives full control and the most boilerplate."
                        "\n\n"
                        "A frozen dataclass with __post_init__ sits in the middle: standard library only, explicit validation, readable records."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: from a row of text to a validated order",
                "body": (
                    "Take the row order_id O000001, date 2024-02-29, store \" North \", sku P007, quantity \"3\" and unit_price \"4.99\". parse_order converts the date to datetime.date(2024, 2, 29), a valid day because 2024 is a leap year, strips and lowers the store to north, and converts the quantity to 3 and the price to 4.99. __post_init__ finds every field of the right type and every rule satisfied, and the record's revenue is 3 × 4.99 = 14.97."
                    "\n\n"
                    "Change one value at a time. A quantity of \"2.5\" fails in int() with ValueError; \"-2\" converts but breaks the quantity rule; an empty price fails in float(); 2024-02-30 fails in fromisoformat; warehouse fails the store rule. A price of \"nan\" converts to NaN, for which both nan < 0 and nan >= 0 are False, so only the math.isfinite rule rejects it."
                    "\n\n"
                    "The mutable-default trap, by contrast, comes from plain classes. With def __init__(self, rows=[]) every instance created without an argument shares one list: append an order id to the first instance's rows and the second instance's rows show it too. @dataclass refuses a list default outright with ValueError, and field(default_factory=list) gives each record its own list."
                ),
            },
            "code": {
                "title": "A frozen, validated record and the defaults it refuses",
                "source": _CODE_DATACLASSES,
                "explanation": (
                    "The printed Order shows every field, including tags=[] from its default_factory, and compares equal to a copy built from the same values. A quantity of 0 and a price of NaN are rejected by __post_init__ with messages that name the field. Assigning to a field of the frozen record raises FrozenInstanceError: cannot assign to field 'quantity'. Declaring a dataclass field with the default [] is refused when the class is defined: use default_factory."
                ),
            },
            "practice": [
                "In Step 6 of the build, use dataclasses.replace to copy an order with quantity 0. What happens, and why is that the behaviour you want from a validated record?",
                "Add slots=True to Order and compare the peak memory of building the 19,900 orders with profile_call from Step 8, before and after.",
                "Write parse_order_lenient(row) that returns None instead of raising. Use mutation_report from Step 9 of the build to find which of the tests in TestParseOrder catches it.",
                "Add a field discount: float = 0.0 to Order, with a rule that it lies between 0 and 0.5, and update revenue. Which checks of the build must change?",
            ],
            "build_step": 6,
        },
        # ── 7 ────────────────────────────────────────────────────────────────
        {
            "title": "Functional helpers",
            "definition": "Functions such as map, filter, functools.partial and itertools.groupby compose transformations without writing explicit loops.",
            "application": "itertools.groupby efficiently aggregates sorted event logs, and partial fixes configuration arguments so a processing function can be reused.",
            "pitfall": "itertools.groupby only groups adjacent equal keys, so input must be sorted by the key or one group will appear several times.",
            "objectives": [
                "Build pipeline stages with map, filter, functools.partial and operator.attrgetter instead of explicit loops, and say when a comprehension is clearer.",
                "Group and total records with itertools.groupby after sorting by the same key, and explain why unsorted input gives wrong totals without an error.",
                "Compose stages into a pipeline with compose from Step 7 of the build and check the pipeline's totals against pandas.",
            ],
            "sections": [
                {
                    "title": "Functions that take functions",
                    "body": (
                        "Several built-ins take a function as an argument and apply it for you. map(f, items) yields f(item) for each item; filter(pred, items) yields the items for which pred(item) is true; sorted(items, key=f), min(items, key=f) and max(items, key=f) order or select items by f(item). In Python 3 map and filter are lazy, like generator expressions, so they fit streaming pipelines."
                        "\n\n"
                        "The function passed in is often tiny. A lambda such as lambda order: order.store works, but the operator module has ready-made versions that say the same more clearly: attrgetter(\"store\") returns a function that gets the store attribute, itemgetter(0) one that gets item 0, and itemgetter(\"store\", \"sku\") one that returns a tuple of both, which makes a convenient key for sorting by two columns."
                        "\n\n"
                        "functools.partial fixes some arguments of a function and returns a function of the rest. partial(group_sum, key=attrgetter(\"store\"), value=attrgetter(\"revenue\")) is a function of the records alone, and partial(round, ndigits=2) rounds to cents. It is how a general function becomes a stage with exactly one input, without writing a new def for every configuration."
                    ),
                },
                {
                    "title": "Grouping with itertools.groupby",
                    "body": (
                        "itertools.groupby(items, key) walks through items once and yields a pair (key value, group) each time the key changes. It never looks back, so it groups runs of consecutive items, not all items with the same key. That makes it fast and lazy, and it makes sorting by the same key a precondition for totals per key."
                        "\n\n"
                        "The recipe group_sum in Step 7 of the build follows from it:"
                        "\n\n"
                        "    ordered = sorted(records, key=key)\n"
                        "    totals = {k: sum(value(r) for r in group) for k, group in groupby(ordered, key=key)}"
                        "\n\n"
                        "Sorting costs O(n log n) time and needs every record in memory. When the input is a long stream and the number of keys is small, accumulating in a dictionary, totals[key(r)] += value(r), needs one pass and memory only for the totals; when the input is already sorted, for example a log ordered by time and grouped by day, groupby needs no sort at all."
                        "\n\n"
                        "Each group is a view of the shared underlying iterator and is valid only until groupby moves on. list(groupby(...)) advances through every group at once, and the groups it stored then yield nothing: consume or copy each group inside the loop that receives it."
                    ),
                },
                {
                    "title": "Composing a pipeline",
                    "body": (
                        "If each stage of a pipeline is a function of one input, the pipeline is their composition:"
                        "\n\n"
                        "    compose(f1, f2, ..., fk)(x) = fk( ... f2(f1(x)) ... )"
                        "\n\n"
                        "compose in Step 7 of the build applies its stages from left to right, the order in which data flows, unlike the mathematical f ∘ g, which applies g first. With no stages it returns its input unchanged, the identity, which makes it safe to build pipelines from a list of stages that may be empty."
                        "\n\n"
                        "revenue_by_store in the build composes four stages: NumberedLines, stream_rows, parse_valid configured with partial to collect rejected rows, and group_sum configured with partial to total revenue by store. Only the last stage consumes the stream, so the export is read one line at a time, but group_sum sorts, so it holds every Order in memory before totalling; a last stage that accumulates in a dictionary, as load_streaming in Step 8 does, keeps the memory flat. New questions become new compositions of the same stages: revenue by month replaces the key, and best-selling products in one store add partial(filter, predicate) before the totals."
                        "\n\n"
                        "Pipelines composed this way are easy to test, because each stage is a small function with a single input and output that can be checked alone, and the composition can be checked on a tiny export with a known answer, as the package's tests do."
                    ),
                },
                {
                    "title": "When a loop is clearer",
                    "body": (
                        "Functional style is a tool, not a goal. Three signs suggest a plain loop or a comprehension would serve better."
                        "\n\n"
                        "- The function passed to map or filter is a lambda. [p * 1.2 for p in prices if p > 0] reads more directly than list(map(lambda p: p * 1.2, filter(lambda p: p > 0, prices))), and does the same.\n"
                        "- functools.reduce with a non-trivial function. A reduce that builds a dictionary is a loop in disguise, harder to read and to debug than the loop.\n"
                        "- Debugging gets hard. A traceback through several partial objects and anonymous functions says little about which stage failed; named functions with docstrings, as in the build, keep tracebacks readable."
                        "\n\n"
                        "One trap is specific to functions created in a loop. A lambda refers to variables, not to their values at the moment it was created, so [lambda x: x * rate for rate in (1.1, 1.2)] produces two functions that both use 1.2, the last value of rate. functools.partial fixes the value when the function is built, which avoids the problem: [partial(operator.mul, rate) for rate in (1.1, 1.2)]."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what groupby does to unsorted orders",
                "body": (
                    "The build's 19,900 valid orders appear in the export in order-id order, with the five stores interleaved. Feed them to itertools.groupby by store without sorting and it sees 14,816 groups, one for every run of consecutive orders from the same store, beginning online, east, west, online, east. A dictionary comprehension over those groups keeps, for each store, only its last run. The totals come out as 6.65 for east, 29.80 for north, 101.07 for online, 29.40 for south and 11.32 for west, 178.24 together, against a true total of 487,352.88. Nothing raises an error."
                    "\n\n"
                    "Sorted by store first, the same comprehension gives the correct totals, with online at 198,848.21, 40.8% of the quarter. Composition is just as sensitive to order: compose(add_one, double)(3) is double(4) = 8, while compose(double, add_one)(3) is add_one(6) = 7."
                    "\n\n"
                    "Changing only the key reuses the whole pipeline. With key=lambda order: order.day.month the same stages total revenue by month: 165,000.58 in January, 154,988.50 in February and 167,363.80 in March, which add up to the same 487,352.88."
                ),
            },
            "code": {
                "title": "groupby, partial, map, filter and a composed pipeline",
                "source": _CODE_FUNCTIONAL,
                "explanation": (
                    "groupby on the unsorted sales sees north, online, north, east, online, north: six groups for three stores, and the dictionary keeps only each store's last group, {'north': 6, 'online': 4, 'east': 1}. Sorted first it gives the true totals {'east': 1, 'north': 11, 'online': 9}. partial fixes the tax rate, so map adds 20% to each price; filter(None, ...) drops the free item; the composed pipeline lists the stores with orders of at least 4 units: north, online, online."
                ),
            },
            "practice": [
                "In Step 7 of the build, compose a pipeline that returns the number of units sold per sku for the north store only, using partial(filter, ...) and group_sum. Check the top three against pandas.",
                "Rewrite group_sum to accumulate in a dictionary in one pass, without sorting, and confirm that the build's check for group_sum still passes.",
                "Create [lambda x: x * rate for rate in (1.1, 1.2)] and apply both functions to 100. Explain the result, then fix it with functools.partial.",
            ],
            "build_step": 7,
        },
        # ── 8 ────────────────────────────────────────────────────────────────
        {
            "title": "Vectorised thinking",
            "definition": "Vectorised thinking replaces row-by-row logic with whole-column operations that pandas or NumPy execute in compiled code.",
            "application": "Expressing a revenue calculation as column arithmetic rather than DataFrame.apply(axis=1) can turn a minutes-long job into seconds.",
            "pitfall": "DataFrame.apply with axis=1 still runs a Python function per row, so calling it vectorised hides a slow loop rather than removing it.",
            "objectives": [
                "Rewrite a row-by-row calculation as whole-column arithmetic in pandas or NumPy and check that both give the same result.",
                "Compute totals per group without a Python loop with np.unique and np.bincount, as vectorised_totals does in Step 8 of the build.",
                "Judge when vectorising pays by counting the Python-level work per row and measuring the whole job, not one step of it.",
            ],
            "sections": [
                {
                    "title": "Where the time goes in a Python loop",
                    "body": (
                        "A Python loop over rows pays a fixed price for every row, whatever the arithmetic. Each iteration executes several bytecode instructions; each number is a full Python object that carries its type and a reference count; and each operation such as quantity * unit_price first checks the types of both operands at run time to find out what multiplication means. For simple arithmetic this bookkeeping costs far more than the arithmetic itself."
                        "\n\n"
                        "A NumPy array stores raw machine numbers of a single type in one contiguous block of memory. An operation on two arrays checks the types once and then runs one tight loop in compiled C over all the numbers, often using the processor's vector instructions. pandas columns are built on the same arrays."
                        "\n\n"
                        "Vectorised thinking therefore means expressing a calculation as a few operations on whole columns, so that the per-row work happens inside compiled code. The code below makes the difference concrete: DataFrame.apply with axis=1 calls a Python function 20,000 times for 20,000 rows, once per row, while the column expression calls no Python function per row at all, and was more than 100 times faster when the lesson was checked."
                    ),
                },
                {
                    "title": "Translating row logic into column logic",
                    "body": (
                        "Most row-by-row code follows a few patterns, and each has a column equivalent."
                        "\n\n"
                        "- Arithmetic between fields of a row becomes arithmetic between columns: frame[\"quantity\"] * frame[\"unit_price\"].\n"
                        "- An if inside the loop becomes a boolean mask or np.where: np.where(price > 50, price * 0.9, price) applies a discount without a branch per row.\n"
                        "- Validation rules become masks combined with & and |, as in the build's load_vectorised: (quantity >= 1) & (price >= 0) & day.notna() & store.isin(STORES).\n"
                        "- Conversions become column conversions: pd.to_numeric(..., errors=\"coerce\") and pd.to_datetime(..., errors=\"coerce\") turn unparseable values into missing values instead of raising.\n"
                        "- Text cleaning uses the .str methods: frame[\"store\"].str.strip().str.lower().\n"
                        "- Accumulating per key becomes a group-by or np.bincount."
                        "\n\n"
                        "The translation changes how failures appear. A loop can raise for the one bad row and say which; a column operation coerces the bad values to missing and carries on, so the code must count the missing values afterwards, or the failures disappear into the totals."
                    ),
                },
                {
                    "title": "The group-sum recipe in NumPy",
                    "body": (
                        "Totals per group take two vectorised steps. First, np.unique(keys, return_inverse=True) returns the sorted distinct labels and, for every row, an integer code c_i ∈ {0, …, G − 1} giving the position of its label. Then np.bincount(codes, weights=values) computes, for every group g,"
                        "\n\n"
                        "    T_g = Σ v_i over all rows i with c_i = g"
                        "\n\n"
                        "in one pass over the rows. vectorised_totals in Step 8 of the build is exactly these two calls and a dictionary built from the results; minlength=len(labels) makes an empty input return an empty result instead of failing."
                        "\n\n"
                        "The costs are different from the loop's. np.unique sorts, O(n log n), and np.bincount is O(n + G), all in compiled code. Floating-point sums of the same numbers can differ in their last digits depending on how they are added: np.bincount adds the values one after another, while Python's built-in sum() has used compensated summation for floats since Python 3.12, which is why the build compares the two with a tolerance and finds differences of about 2e-10 on totals of tens of thousands. pandas' groupby(...).sum() gives the same totals through the same idea, and is the usual choice when the data is already in a DataFrame."
                    ),
                },
                {
                    "title": "When vectorising does not pay",
                    "body": (
                        "Vectorising is a large win for long columns of numbers and a small one, or a loss, elsewhere."
                        "\n\n"
                        "- Converting first can cost more than it saves. Totalling 19,900 orders that are already Python objects takes a few milliseconds by loop in Step 8 of the build; NumPy is faster on ready-made arrays, but building those arrays from the objects is itself a Python loop over every order, which eats much of the gain.\n"
                        "- Whole columns live in memory. A vectorised load reads the entire file before computing, while the streaming load of the build stays at about 54 KiB however large the file. chunked from Step 1 combines the two: stream batches of a few thousand rows and vectorise inside each batch.\n"
                        "- Per-row diagnostics are lost. The streaming parser reports each rejected row with its line number and reason; the vectorised load drops rows silently, and needs extra code to count them and more to say which and why.\n"
                        "- Complex per-row logic with many branches, look-ups and early exits is often clearer, and not much slower, as a loop."
                        "\n\n"
                        "The decision should rest on a measurement of the whole job: in the build, the vectorised pandas load gave the same totals as the streaming Python load, several times faster, and the honest comparison lists what each one gives up."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: four rows, two NumPy calls",
                "body": (
                    "Take four rows with keys b, a, b, c and values 1.0, 2.0, 3.0 and 0.5. np.unique sorts the distinct keys into labels a, b, c and returns the codes 1, 0, 1, 2: row 1 has label b, at position 1; row 2 has label a, at position 0; and so on. np.bincount with these codes and the values as weights adds each value into the slot of its code: slot 0 receives 2.0, slot 1 receives 1.0 + 3.0 = 4.0 and slot 2 receives 0.5. The totals are a: 2.0, b: 4.0, c: 0.5, which is what vectorised_totals returns, in sorted order, and what a loop would compute."
                    "\n\n"
                    "At the scale of the build the shape of the work matters more than the arithmetic. The streaming Python load of 20,000 rows calls parse_order 20,000 times and conforms 119,760 times, one Python function call after another. The pandas load replaces all of them by a few operations on whole columns: two numeric conversions, one date conversion, two string operations, a combined mask, a multiplication and a group-by. It gave the same totals, to within about 2e-10, and ran five to six times faster in the runs used to write the build notebook; the factor depends on the machine, but the direction does not."
                ),
            },
            "code": {
                "title": "apply(axis=1) against column arithmetic, and a group sum with bincount",
                "source": _CODE_VECTORISED,
                "explanation": (
                    "Over three timed runs, apply with axis=1 called the Python function 60,000 times, once per row of 20,000 rows per run, while the column expression called none. Both give identical revenues: the largest difference is 0.0. The column version was more than 100 times faster, printed as True. np.unique and np.bincount then total the revenue per store, 408,843.04 for north, 417,139.12 for online and 405,720.82 for south, and pandas' groupby agrees."
                ),
            },
            "practice": [
                "In Step 8 of the build, rewrite load_vectorised so that it also returns the number of rows each rule dropped, and check that the counts match the 100 rejections of Step 6.",
                "Combine chunked from Step 1 with vectorised_totals: total the export in chunks of 5,000 rows and compare time and peak memory with both loads of Step 8 using profile_call.",
                "Replace np.where by an if inside DataFrame.apply to apply a 10% discount to prices above 50, time both with the best of several repeats, and check that the results are identical.",
            ],
            "build_step": 8,
        },
        # ── 9 ────────────────────────────────────────────────────────────────
        {
            "title": "Profiling analysis code",
            "definition": "Profiling measures where a program spends time or memory so optimisation targets the actual bottleneck rather than a guessed one.",
            "application": "cProfile identifies the function consuming most runtime, and line_profiler narrows a slow pandas helper to the exact line.",
            "pitfall": "Timing a single run without warm-up or repeats captures noise and can rank a fast function above a slower one.",
            "objectives": [
                "Time code with time.perf_counter over several repeats and report the minimum, and explain why the minimum is the most stable estimate.",
                "Measure peak memory with tracemalloc and find where run time goes with cProfile's exact call counts and cumulative times.",
                "Follow the measure, change and measure again loop of Step 8 of the build, where memoising field_hints made the load about twice as fast.",
            ],
            "sections": [
                {
                    "title": "Measuring time honestly",
                    "body": (
                        "time.perf_counter() reads a monotonic clock with the highest available resolution, made for measuring intervals; time.time() follows the wall clock, which can jump when the system adjusts it. Measure a call as the difference of two perf_counter readings."
                        "\n\n"
                        "One measurement is noisy. The first call may pay for imports, cache misses and memory allocation; later calls compete with other programs and with the garbage collector. Delays caused by noise only ever add time, so the minimum over several repeats is the best estimate of the code's own cost, and it is far more stable than the mean, which every delay inflates. The timeit module applies the same idea, repeating a statement many times, and by default switches off garbage collection while it times."
                        "\n\n"
                        "Comparisons are meaningful only between measurements taken the same way: same computer, same session, same input, same number of repeats. A browser running Python in WebAssembly, a laptop on battery and a server can differ by several times, which is why the build notebook quotes call counts exactly but times only approximately."
                    ),
                },
                {
                    "title": "Measuring memory",
                    "body": (
                        "tracemalloc, in the standard library, records every memory block that Python allocates while tracing is on. tracemalloc.start() begins tracing, get_traced_memory() returns the current and the peak traced size in bytes, and stop() ends tracing and discards the records. Snapshots can also attribute memory to the lines of code that allocated it."
                        "\n\n"
                        "Two caveats keep the numbers honest. Tracing adds work to every allocation and slows the program noticeably, so time and memory should be measured in separate runs, as profile_call in Step 8 of the build does: it times its repeats first, then makes one extra call under tracemalloc. And tracemalloc sees allocations made through Python's memory allocator; memory that a C library obtains by other means may not appear, and the process as a whole uses more than the traced total because of the interpreter itself and freed memory not yet returned to the operating system."
                        "\n\n"
                        "For the questions an analyst asks, whether memory grows with the input and which structure holds most of it, the peak is the right figure. The build measures about 3,700 KiB for a list-based load of 5,000 rows, 15,000 KiB for 20,000 rows, and about 54 KiB for the streaming load at both sizes."
                    ),
                },
                {
                    "title": "Finding the bottleneck with cProfile",
                    "body": (
                        "cProfile is a deterministic profiler: it records every call and return of a Python function while it runs. pstats summarises the records per function:"
                        "\n\n"
                        "- ncalls, the number of calls, which is exact and the same on every run;\n"
                        "- tottime, the time spent in the function's own code;\n"
                        "- cumtime, the time spent in the function and everything it called, the column to sort by when looking for a bottleneck."
                        "\n\n"
                        "The counts are often more revealing than the times. In Step 8 of the build the profile of the streaming load shows parse_order called 20,000 times, once per row, as expected, but field_hints and typing.get_type_hints each called 19,960 times to evaluate the same six hints of the same class, accounting for about half the time spent building orders. A count that is much larger than the number of rows, or the same work repeated for identical inputs, points straight at the waste."
                        "\n\n"
                        "Two cautions apply. The profiler's own overhead inflates functions that are tiny and called very often, so its times are proportions, not durations. And a generator is counted once per resumption, so stream_rows shows 20,001 calls for 20,000 rows. Line-level profilers such as line_profiler narrow a slow function down to individual lines."
                    ),
                },
                {
                    "title": "From measurement to fix",
                    "body": (
                        "Optimisation is a loop: measure, form a hypothesis from the measurement, change one thing, check that the results are unchanged, and measure again. Without the last two steps, a change can make the code wrong or no faster without anyone noticing."
                        "\n\n"
                        "How much a fix can gain is bounded by the share of time it touches. If a fraction p of the run time is made s times faster, the whole job becomes"
                        "\n\n"
                        "    speed-up = 1 / ((1 − p) + p / s)"
                        "\n\n"
                        "times faster (Amdahl's law). Removing completely a part that takes half of the time, p = 0.5 with s very large, can at most double the speed; making that half ten times faster gives 1 / (0.5 + 0.05) ≈ 1.82. Optimising a function that takes 5% of the time can never gain more than about 5%, however clever the change."
                        "\n\n"
                        "The build follows the loop. The profile showed that re-evaluating type hints took about half the time of building orders; memoising field_hints, one line, removed that work entirely, and the load ran 1.8 to 1.9 times faster in the runs used to write the notebook, close to the bound of 2, with identical totals."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: why the minimum of five runs",
                "body": (
                    "Suppose a function truly takes 100 ms, and each run is delayed by noise that follows an exponential distribution with a mean of 10 ms, a simple model of interruptions. A single measurement then overestimates the cost by 10 ms on average, and in 1% of cases by more than 10 × ln 100 ≈ 46 ms. The minimum of five independent runs is also exponential, with a mean of 10 / 5 = 2 ms, because the smallest of n such delays has a mean n times smaller."
                    "\n\n"
                    "A seeded simulation of 100,000 such experiments agrees: the average error of a single run is 9.96 ms and that of the best of five is 2.00 ms, and the worst 1% of errors begin at 45.8 ms for single runs but at 9.2 ms for the best of five. Five repeats cost five times the measuring time and make the estimate about five times more precise; the mean of five runs would still carry the full 10 ms average delay."
                    "\n\n"
                    "Profiling the build's load gives exact counts to go with such times: 20,000 calls of parse_order, 19,960 of __post_init__ and of field_hints, and 119,760 of conforms. After memoising field_hints, the cache records 1 miss and 99,799 hits over the next five loads, 5 × 19,960 − 1."
                ),
            },
            "code": {
                "title": "cProfile counts a wasteful call, and a cache removes it",
                "source": _CODE_PROFILING,
                "explanation": (
                    "total_in_gbp converts 30,000 orders and returns 344,495.56. cProfile shows that rate_of ran 30,000 times, parsing the whole rates table for every order. Wrapped in lru_cache, it runs 3 times, once per currency, and cache_info() reports 29,997 hits and 3 misses, while the total is unchanged. The call count, which is exact on every run, identifies the waste without depending on how fast the computer is."
                ),
            },
            "practice": [
                "In Step 8 of the build, run watched_calls on load_as_lists instead of load_streaming. Which counts change, and which stay the same?",
                "Use profile_call from Step 8 with repeat=1 and repeat=7 on load_streaming several times each, and compare how much the reported best time varies between runs.",
                "Take a tracemalloc snapshot (tracemalloc.take_snapshot) during load_as_lists and print the three lines of code that allocated the most memory.",
            ],
            "build_step": 8,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Packaging reusable analysis code",
            "definition": "Packaging turns analysis code into an installable module with declared dependencies, tests and a stable import path.",
            "application": "A small package with a pyproject.toml lets several notebooks and a scheduled job share the same cleaning logic instead of copying cells.",
            "pitfall": "Relying on the notebook working directory for imports breaks as soon as the code runs from a scheduler or another machine.",
            "objectives": [
                "Lay out a project with pyproject.toml, a src/ package with __init__.py and a tests/ folder, and say what each part is for.",
                "Write unit tests with unittest's assertEqual, assertRaises and subTest, and run them by discovery, as the integration of the build does.",
                "Judge a test suite by mutation testing: it must pass on correct code and fail on each planted bug, as TestParseOrder does in Step 9 of the build.",
            ],
            "sections": [
                {
                    "title": "How Python finds a module",
                    "body": (
                        "import orderkit searches the folders listed in sys.path, in order, for a module or package named orderkit. sys.path starts with the folder of the script being run, or the current folder in an interactive session, followed by the standard library and the site-packages folder where installed packages live. The first match wins, and the loaded module is cached in sys.modules, so a second import returns the same object without reading the file again."
                        "\n\n"
                        "A package is a folder with an __init__.py. Importing the package runs __init__.py, which typically imports the public names from its modules and sets __version__, so that users write from orderkit import parse_order without knowing which module defines it. __all__ lists the public names explicitly. Inside the package, modules import each other with relative imports such as from .records import Order, which work wherever the package is installed."
                        "\n\n"
                        "This search order explains the classic failure: code that imports a module from the notebook's current folder works only when it is run from that folder. Run by a scheduler from another folder, or on another machine, the same import fails, or silently finds a different copy of the module."
                    ),
                },
                {
                    "title": "pyproject.toml and the src layout",
                    "body": (
                        "pyproject.toml describes the project in one standard file. Its [project] table gives the name, the version, the supported Python versions (requires-python) and the dependencies, here numpy; its [build-system] table names the tool that turns the folder into an installable package, setuptools in the build. pip install . builds and installs the package with its dependencies; pip install -e . installs it in editable mode, so changes to the source take effect without reinstalling."
                        "\n\n"
                        "The src layout puts the package in src/orderkit instead of directly in the project folder. The project folder itself is then not importable, so the tests can only import the package once it is installed, and they test what users will get, including any file that was forgotten in the package configuration."
                        "\n\n"
                        "Dependencies deserve a policy. A library declares ranges, such as numpy>=1.24, so that it can be installed next to other libraries; an application or a scheduled job pins exact versions in a separate lock or requirements file, so that every run uses the same software. The build notebook cannot run pip, so it puts src on sys.path instead and checks pyproject.toml by parsing it with tomllib."
                    ),
                },
                {
                    "title": "Unit tests that earn their place",
                    "body": (
                        "A unit test calls one function with chosen inputs and checks the result. With the standard library's unittest, tests are methods whose names start with test on a subclass of unittest.TestCase, and assertions state what must hold: assertEqual(a, b), assertAlmostEqual for floating-point results, and with self.assertRaises(ValueError): for inputs that must be refused. self.subTest(value=v) inside a loop reports each failing case separately instead of stopping at the first."
                        "\n\n"
                        "Good tests share a few traits:"
                        "\n\n"
                        "- each test checks one behaviour, and its name says which, such as test_invalid_rows_raise;\n"
                        "- the cases include the edges: empty input, a single item, the boundary of each rule, a value of the wrong type;\n"
                        "- they are fast and deterministic, with fake clocks and fixed seeds instead of real time and randomness;\n"
                        "- they check results exactly where the result is exact, and with a stated tolerance where it is not."
                        "\n\n"
                        "unittest discovers tests by file name: test modules named test_*.py in a tests folder, which python -m unittest discover runs. The popular third-party runner pytest also runs unittest test classes, so tests written this way move between the two."
                    ),
                },
                {
                    "title": "Testing the tests with mutants",
                    "body": (
                        "A passing test suite proves only that the tests do not fail. A test that asserts nothing passes, and so does one that checks the wrong thing. Mutation testing measures what a suite can detect: introduce small, plausible bugs, the mutants, run the suite against each, and count the mutants it catches. The share caught is the mutation score."
                        "\n\n"
                        "Step 9 of the build applies the idea by hand to parse_order, with four mutants that each mimic a real mistake: the store text is not normalised, the sign of the quantity is dropped with abs, the price is truncated to whole units, and errors are swallowed so that None is returned. mutation_report runs the test class against the correct function, where it must pass, and against each mutant, where it must fail."
                        "\n\n"
                        "Each kind of test catches different mutants. A test of one valid row catches the store and the price mutants, which change a valid row's result, but misses the other two. A test of invalid rows catches the dropped sign and the swallowed errors, which only appear when a row should be refused. Only together do they reach a score of 4 out of 4. Dedicated tools generate mutants automatically by changing operators and constants in the source, at the cost of many test runs."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: two weak suites and one strong one",
                "body": (
                    "In Step 9 of the build the library becomes a package of 12 files and 461 lines: pyproject.toml, an __init__.py, seven modules under src/orderkit and three test modules with 11 tests between them. Discovery runs all 11, and they pass."
                    "\n\n"
                    "Now measure the tests of parse_order with the four mutants. A class with only test_valid_row passes on the correct function and catches 2 of the 4 mutants: the unnormalised store, because \" North \" is not a valid store, and the truncated price, because the revenue becomes 12 instead of 14.97. It misses the dropped sign and the swallowed errors, a mutation score of 50%. A class with only test_invalid_rows_raise also catches 2 of 4, the other two: the dropped sign turns a quantity of −2 into an acceptable 2, and the swallowing mutant returns None instead of raising. Its score is 50% too."
                    "\n\n"
                    "With both tests, TestParseOrder catches all 4 mutants, a score of 100%, and the build's check passes. Neither weak suite would have failed a single test on the correct code, which is exactly why passing tests alone say so little."
                ),
            },
            "code": {
                "title": "What an import does, a pyproject read back, and tests run in memory",
                "source": _CODE_PACKAGING,
                "explanation": (
                    "tomllib reads the project table back: orderkit, version 0.1.0, depending on numpy>=1.24. A module object built with types.ModuleType and registered in sys.modules is exactly what import looks up, so from orderkit_demo import parse_quantity works without any file. The two tests, one with four subtests for invalid text, run and pass: 2 tests run, 0 failures, 0 errors. The demo module is then removed from sys.modules."
                ),
            },
            "practice": [
                "In Step 9 of the build, delete test_invalid_rows_raise from TestParseOrder and run mutation_report. Which mutants survive, and which single extra assertion would catch each?",
                "Add a fifth mutant to MUTANTS that parses the date with day and month swapped, and check whether the reference TestParseOrder catches it.",
                "Write a pyproject.toml for a package of your own with one dependency, parse it with tomllib, and install it with pip install -e . outside the notebook; then import it from a different folder.",
            ],
            "build_step": 9,
        },
    ],
    "references": [
        {"title": "Python functional programming HOWTO", "url": "https://docs.python.org/3/howto/functional.html"},
        {"title": "Python typing documentation", "url": "https://docs.python.org/3/library/typing.html"},
        {"title": "Python dataclasses documentation", "url": "https://docs.python.org/3/library/dataclasses.html"},
        {"title": "Python Packaging User Guide", "url": "https://packaging.python.org/en/latest/tutorials/packaging-projects/"},
    ],
    "capstone": None,
    "notebook_title": "Reusable analysis code",
    "from_scratch": {
        "title": "Build a tested analysis library",
        "summary": (
            "You build orderkit, a small tested library that reads a quarter's export of order lines, rejects bad rows with a reason and totals revenue per store: streaming generators, an iterator that knows its line number, decorators that time and cache, context managers that log each stage and write files all or nothing, frozen dataclass records with runtime type checks, a pipeline composed from small functions, time and memory measurements with tracemalloc and cProfile, and finally a package with a pyproject.toml and unit tests judged by the bugs they catch."
            "\n\n"
            "Writing each piece yourself shows why these language features exist: a generator that is silently exhausted, a decorator that hides its function's name, a report left half written by a crash, a quantity of True that passes isinstance, a groupby on unsorted data, a profile that points at the real bottleneck. You need the Python, NumPy and pandas of the fundamental courses and the lessons of this course."
        ),
        "notebook": {
            "path": "advanced-python-for-data-analysis/build_from_scratch.ipynb",
            "title": "Build it from scratch: a tested analysis library",
            "description": "A guided notebook in nine steps with 18 functions and classes to write, each checked against a hidden reference, plus two exercises: streaming CSV readers, an iterator class, timing and caching decorators, context managers, runtime type checks, validated dataclass records, a composed pipeline, profiling with tracemalloc and cProfile, and a package whose unit tests must catch planted bugs, ending with the package analysing a quarter it has never seen.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Stream the export with generators",
                "goal": "Read a CSV export lazily, one row at a time, with a generator expression, csv.reader and a generator function, and cut a stream into batches without reading ahead.",
                "you_write": ["stream_rows(lines)", "chunked(items, size)"],
                "check": "stream_rows reads exactly 5 lines to yield the first two rows of the test case and streams all 20,000 rows of the export, as many as pandas reads; a second pass over the same generator finds 0 rows, and chunks of 6,000 rows come out as 6000, 6000, 6000 and 2000.",
            },
            {
                "title": "An iterator class that knows its line number",
                "goal": "Implement the iteration protocol in a class that counts the lines it hands out, so every rejected row can be traced to its line in the file, and look at the first item of a stream without losing it.",
                "you_write": ["NumberedLines(lines)", "peek(iterable)"],
                "check": "The first row without a price is order O001052 on line 1055 of the file; peek confirms that the header matches the six expected columns and the stream behind it still yields all 20,000 rows.",
            },
            {
                "title": "Decorators that time and cache",
                "goal": "Write a timing decorator factory that takes its clock as an argument and a memoising decorator that counts hits and misses, both keeping the wrapped function's name and docstring.",
                "you_write": ["timed(log, clock=time.perf_counter)", "memoise(func)"],
                "check": "Under a fake clock every call is logged with exactly 0.25 seconds, including a call that raises; over the export's 20,000 date strings memoise records 95 misses and 19,905 hits, the same counts as functools.lru_cache.",
            },
            {
                "title": "Context managers for stages and safe writes",
                "goal": "Write a generator-based context manager that times and logs a pipeline stage without hiding its errors, and a class-based one that writes a file completely or not at all.",
                "you_write": ["stage(name, log, clock=time.perf_counter)", "AtomicWriter(path)"],
                "check": "A failing stage is logged with ok set to False and its ValueError still reaches the caller; after a second report fails half way, the folder holds only the first, complete report of six stores and no temporary file.",
            },
            {
                "title": "Type hints, checked while the code runs",
                "goal": "Check values against type hints with typing.get_origin and get_args, recursively, and turn that into a decorator that checks every call's arguments and result.",
                "you_write": ["conforms(value, hint)", "enforce_types(func)"],
                "check": "conforms passes all 17 cases, rejecting True where an int is expected and accepting 7 where a float is; enforce_types refuses a price written as text with the message totals should be dict[str, float], got dict.",
            },
            {
                "title": "Validated, frozen dataclass records",
                "goal": "Validate a frozen dataclass's field types and business rules in __post_init__, and convert each row of text into a record at the boundary, letting every invalid row raise.",
                "you_write": ["Order (its __post_init__ validation)", "parse_order(row)"],
                "check": "Of the 20,000 rows, 19,900 become orders and 100 are rejected with their line numbers and reasons: 50 for the quantity, 25 for the price, 15 for the date and 10 for the store, exactly the faults the export planted.",
            },
            {
                "title": "A pipeline composed from small functions",
                "goal": "Compose stages from left to right and total records per key with sorted and itertools.groupby, then assemble the whole pipeline with functools.partial.",
                "you_write": ["compose(*stages)", "group_sum(records, key, value)"],
                "check": "The composed pipeline totals 487,352.88 for the quarter, 198,848.21 of it online, identical to pandas, while groupby on unsorted input reports {'b': 3, 'a': 2} instead of {'a': 2, 'b': 4}.",
            },
            {
                "title": "Measure time and memory, then vectorise",
                "goal": "Measure best-of-several times and peak memory, find the bottleneck with cProfile's call counts, fix it, and compare the loop with a vectorised NumPy and pandas version.",
                "you_write": ["profile_call(func, *args, repeat=5)", "vectorised_totals(keys, values)"],
                "check": "The streaming load peaks at about 54 KiB for both 5,000 and 20,000 rows while the list load grows from about 3,700 to 15,000 KiB; cProfile counts 19,960 calls of get_type_hints for one class, and memoising field_hints made the load 1.8 to 1.9 times faster in the authoring runs.",
            },
            {
                "title": "A package layout and unit tests",
                "goal": "Write the library as a package with a pyproject.toml, a src layout and tests, and write unit tests that pass on the correct parser and fail on four planted bugs.",
                "you_write": ["write_package(root, files)", "TestParseOrder (test_valid_row and test_invalid_rows_raise)"],
                "check": "The tests pass on the correct parse_order and catch all 4 mutants; the package's own 11 tests pass under discovery, and it analyses the next quarter's export with 100 rejections and totals identical to pandas.",
            },
        ],
        "outcome": "A 461-line package with 11 passing tests that analysed a quarter it had never seen: 100 rows rejected with reasons and revenue for five stores, online first at 195,239.85, identical to pandas. On the first quarter the streaming load stayed at about 54 KiB from 5,000 to 20,000 rows and one memoised function made it about 1.9 times faster, while a vectorised pandas load was five to six times faster still but holds the whole file in memory and reports no per-row reasons.",
    },
}
