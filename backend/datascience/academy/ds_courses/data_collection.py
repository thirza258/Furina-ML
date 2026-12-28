"""Course 8: Data Collection.

Detailed lessons and a ``from_scratch`` build; see ``datascience.academy.ml_courses``
for the format. The code snippets below are shown in the lessons and executed by
the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_PROVENANCE = '''import numpy as np

rng = np.random.default_rng(1)
N = 20_000                                        # adults in a town
young = rng.random(N) < 0.35                      # 35% are under 35
supports = rng.random(N) < np.where(young, 0.40, 0.65)   # the young support a plan less
truth = supports.mean()

random_sample = rng.choice(N, size=800, replace=False)     # a probability sample
joined = rng.random(N) < np.where(young, 0.12, 0.03)       # an online opt-in panel
panel = np.flatnonzero(joined)

print(f"truth:                    {truth:.3f}")
print(f"random sample of 800:     {supports[random_sample].mean():.3f}")
print(f"opt-in panel of {panel.size}:    {supports[panel].mean():.3f}"
      f"  ({young[panel].mean():.0%} young, population {young.mean():.0%})")

# Reweight the panel so that its age mix matches the population's
share_young = young.mean()
w = np.where(young[panel], share_young / young[panel].mean(),
             (1 - share_young) / (1 - young[panel].mean()))
print(f"panel reweighted by age:  {np.average(supports[panel], weights=w):.3f}")
'''

_CODE_CSV = '''import csv
import io
import pandas as pd

raw = ("District;Adults;Area\\r\\n"
       "Étang Park;5.920;4,6\\r\\n"
       '"Riverside; Docks";6.310;3,1\\r\\n'
       "Süd;7.490;2,4\\r\\n").encode("utf-8")

naive = [line.split(";") for line in raw.decode("utf-8").splitlines()]
print("split on ';':", [len(cells) for cells in naive], "cells per line")

rows = list(csv.reader(io.StringIO(raw.decode("utf-8")), delimiter=";"))
print("csv.reader: ", [len(cells) for cells in rows], "cells per line;", rows[2][0])

print("float('5.920') =", float("5.920"), "| adults, naive sum:",
      round(sum(float(r[1]) for r in rows[1:]), 2))

df = pd.read_csv(io.BytesIO(raw), sep=";", thousands=".", decimal=",", encoding="utf-8")
print("pandas, conventions declared: adults", df["Adults"].sum(), "| area", df["Area"].sum())

wrong = pd.read_csv(io.BytesIO(raw), sep=";", thousands=".", decimal=",", encoding="latin-1")
print("decoded as latin-1:", list(wrong["District"]))
'''

_CODE_PAGINATION = '''def crawl(scheme, change, n=100, size=10):
    """Crawl a newest-first feed of ids n..1 while the feed changes after every page."""
    feed = list(range(n, 0, -1))
    start, seen, offset, cursor, new_id = list(feed), [], 0, None, n + 1
    while True:
        if scheme == "offset":
            page = feed[offset:offset + size]
        else:                                      # cursor: items older than the last one seen
            page = [i for i in feed if cursor is None or i < cursor][:size]
        if not page:
            break
        seen += page
        offset, cursor = offset + size, page[-1]
        if change == "insert":                     # a new item arrives at the top
            feed.insert(0, new_id)
            new_id += 1
        else:                                      # an item already read is deleted
            feed.remove(page[0])
    repeats = len(seen) - len(set(seen))
    missed = sum(1 for i in start if i in feed and i not in seen)
    return repeats, missed


for change in ("insert", "delete"):
    for scheme in ("offset", "cursor"):
        repeats, missed = crawl(scheme, change)
        print(f"{change:6s} during the crawl, {scheme:6s} pagination: {repeats:2d} repeated, {missed:2d} missed")
'''

_CODE_SECRETS = '''import os

os.environ["DEMO_API_TOKEN"] = "demo-token-not-real-123"   # in real work: set in the shell, never in code


def auth_headers(name="DEMO_API_TOKEN"):
    token = os.environ.get(name)
    if not token:
        raise KeyError(f"{name} is not set: export it in your shell or a git-ignored .env file")
    return {"Authorization": "Bearer " + token}


def redact(text, secrets):
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


token = os.environ["DEMO_API_TOKEN"]
key_in_url = [f"GET /v1/responses?page={p}&api_key={token}" for p in range(1, 28)]
key_in_header = [f"GET /v1/responses?page={p}" for p in range(1, 28)]
print("log lines holding the token, key in the URL:   ", sum(token in line for line in key_in_url))
print("log lines holding the token, key in the header:", sum(token in line for line in key_in_header))
print("redacted:", redact(key_in_url[0], [token]))
print("headers as they may be logged:", {k: redact(v, [token]) for k, v in auth_headers().items()})

del os.environ["DEMO_API_TOKEN"]
try:
    auth_headers()
except KeyError as error:
    print("missing:", error)
'''

_CODE_HTML = '''from html.parser import HTMLParser

PAGE = """<table><caption>Visitors by park, 2024</caption>
<tr><th>Park</th><th>Visitors</th></tr>
<tr><td>Riverside &amp; Docks</td><td>12,480</td></tr>
<tr><td><a href="/etang">Étang</a> Park</td><td>9,015<sup>1</sup></td></tr>
<tr><td>Total</td><td>21,495</td></tr></table>"""

class Cells(HTMLParser):
    def __init__(self, skip=()):
        super().__init__()
        self.rows, self.cell, self.skip, self.skipping = [], None, skip, 0
    def handle_starttag(self, tag, attrs):
        self.skipping += tag in self.skip
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.cell = []
    def handle_data(self, data):
        if self.cell is not None and not self.skipping:
            self.cell.append(data)
    def handle_endtag(self, tag):
        self.skipping -= tag in self.skip
        if tag in ("td", "th"):
            self.rows[-1].append(" ".join("".join(self.cell).split()))
            self.cell = None

for skip in ((), ("sup",)):
    parser = Cells(skip)
    parser.feed(PAGE)
    *parks, total = [(name, int(n.replace(",", ""))) for name, n in parser.rows[1:]]
    print(f"skip {skip}: {parks} | sum {sum(n for _, n in parks)} vs {total}")
'''

_CODE_SQL = '''import sqlite3

rows = [("R-1", "Old Town", 2, "2024-02-20T10:00:00Z"),      # February pilot
        ("R-2", "Hillcrest", 4, "2024-03-02T09:00:00Z"),
        ("R-3", "Westmoor", 5, "2024-03-05T12:00:00Z"),
        ("R-2", "Hillcrest", 5, "2024-03-06T08:00:00Z"),     # R-2 edits the answer
        ("R-4", "Old Town", 1, "2024-04-01T00:00:00Z")]      # just after March
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE answers (id TEXT PRIMARY KEY, district TEXT, q INTEGER, updated_at TEXT)")
conn.executemany(
    "INSERT INTO answers VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET district = excluded.district, "
    "q = excluded.q, updated_at = excluded.updated_at WHERE excluded.updated_at >= answers.updated_at", rows)
print("rows loaded:", len(rows), "| rows stored:", conn.execute("SELECT COUNT(*) FROM answers").fetchone()[0])

query = "SELECT id, q FROM answers WHERE updated_at >= ? AND updated_at < ? ORDER BY id"
print("March, as parameters:   ", conn.execute(query, ("2024-03-01", "2024-04-01")).fetchall())

end = "2024-04-01' OR '1'='1"                                # a value that is also SQL
pasted = f"SELECT id, q FROM answers WHERE updated_at >= '2024-03-01' AND updated_at < '{end}' ORDER BY id"
print("that value pasted in:   ", conn.execute(pasted).fetchall())
print("that value as parameter:", conn.execute(query, ("2024-03-01", end)).fetchall())
'''

_CODE_SENSOR = '''import numpy as np

rng = np.random.default_rng(7)
days = np.arange(0, 60, 1 / 24)                                    # hourly, for 60 days
truth = 12 + 6 * np.sin(2 * np.pi * days) + rng.normal(0, 1.5, days.size)    # µg/m³
sensor = 1.25 * truth + 2.0 + 0.08 * days + rng.normal(0, 1.0, days.size)    # gain, offset, drift
sensor[(days >= 20) & (days < 22)] = np.nan                         # a two-day outage

first, last = days < 7, days >= 53                                  # two weeks beside a reference
g1, o1 = np.polyfit(truth[first], sensor[first], 1)
g2, o2 = np.polyfit(truth[last], sensor[last], 1)
print(f"first week: gain {g1:.3f}, offset {o1:.2f} | last week: gain {g2:.3f}, offset {o2:.2f}")


def rmse(x, mask=slice(None)):
    return np.sqrt(np.nanmean((x[mask] - truth[mask]) ** 2))


once = (sensor - o1) / g1                                           # calibrated once, at the start
t1, t2 = days[first].mean(), days[last].mean()
drifting = o1 + (o2 - o1) * (days - t1) / (t2 - t1)                 # offset moving linearly in between
twice = (sensor - drifting) / ((g1 + g2) / 2)
print(f"RMSE raw {rmse(sensor):.2f} | calibrated once: first week {rmse(once, first):.2f}, last week {rmse(once, last):.2f}")
print(f"RMSE with the drift corrected: last week {rmse(twice, last):.2f}, all days {rmse(twice):.2f}")
ok = ~np.isnan(sensor)
print(f"missing hours: {(~ok).sum()} | mean over valid hours {twice[ok].mean():.2f} (truth {truth[ok].mean():.2f}),"
      f" gaps counted as 0: {np.nan_to_num(twice).mean():.2f}")
'''

_CODE_MANIFEST = '''import hashlib
import json

files = {
    "raw/page_001.json": '{"data": [{"id": "R-0001", "q_park": 4}], "meta": {"next_cursor": null}}',
    "raw/census.csv": "District;Adults\\r\\nOld Town;7.490\\r\\nHillcrest;6.060\\r\\n",
}


def sha256_hex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify(manifest, files):
    return [("missing: " if e["name"] not in files else "changed: ") + e["name"] for e in manifest["files"]
            if e["name"] not in files or sha256_hex(files[e["name"]]) != e["sha256"]]


manifest = {"source": "https://api.example.org/v1/responses", "retrieved_at": "2024-04-02T09:00:15Z",
            "files": [{"name": n, "bytes": len(t.encode("utf-8")), "sha256": sha256_hex(t)} for n, t in sorted(files.items())],
            "counts": {"raw_rows": 1, "rejected": 0, "kept": 1}}
for entry in manifest["files"]:
    print(entry["name"], entry["bytes"], "bytes", entry["sha256"][:16], "...")

print("unchanged:          ", verify(manifest, files))
edited = dict(files, **{"raw/page_001.json": files["raw/page_001.json"].replace('"q_park": 4', '"q_park": 5')})
print("one answer edited:  ", verify(manifest, edited))
resaved = dict(files, **{"raw/census.csv": files["raw/census.csv"].replace("\\r\\n", "\\n")})
print("line endings changed:", verify(manifest, resaved))
print("manifest fingerprint:", sha256_hex(json.dumps(manifest, sort_keys=True))[:16], "...")
'''

SPEC = {
    "number": 8,
    "id": "data-collection",
    "title": "Data Collection",
    "level": "Fundamental",
    "track": "Data engineering",
    "description": (
        "Reliable analysis begins with data that someone else collected, exported or exposed through an interface. This course covers the main acquisition routes, the questions to ask about each one, and the documentation that makes an extract auditable and reusable."
    ),
    "prerequisites": [
        "Python Programming for Data Science or equivalent.",
        "Basic familiarity with the command line and common file formats.",
    ],
    "prerequisite_courses": ["introduction-to-data-science", "python-for-data-science"],
    "outcomes": [
        "Assess a source's provenance, licence and fitness for a stated question",
        "Load delimited and JSON data without corrupting types or encodings",
        "Collect paginated API data with credentials kept outside code",
        "Write an acquisition record that another analyst can reproduce",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────
        {
            "title": "Data sources and provenance",
            "definition": "Provenance is the record of where a dataset came from, who produced it, when it was collected and what transformations it has undergone.",
            "application": "A provenance note lets a reviewer reproduce the extract and judge whether the collection method supports the question.",
            "pitfall": "A downloaded CSV with no source URL or retrieval date cannot be audited, and it may no longer match the live source.",
            "objectives": [
                "Write a provenance note that records who produced a source, why and how it was collected, when it was collected and retrieved, what was done to it since and under which licence.",
                "Classify a source as administrative records, a probability sample, an opt-in sample or sensor output, and name the coverage problem each one invites.",
                "Judge a source's fitness for a question by comparing its composition with an independent benchmark, such as a census, using representation ratios.",
            ],
            "sections": [
                {
                    "title": "The questions a provenance record answers",
                    "body": (
                        "Every dataset was made by someone, for some purpose, with some instrument, at some time, and it has usually been changed since. A provenance record writes those facts down so that nobody has to guess them later. For a collected extract it answers at least six questions:"
                        "\n\n"
                        "- Who produced the data, and who published it? A statistics office, a company's operational database and a volunteer project make very different promises about quality."
                        "\n"
                        "- Why was it collected? Data gathered to run a service, such as bookings, invoices or alarms, record what the service needed, not what your question needs."
                        "\n"
                        "- How was it collected? The instrument (a questionnaire, a form, a sensor, a web page), who could be included and how they were selected."
                        "\n"
                        "- When? Both the period the data describe and the moment you retrieved them: an API or a web page can change the next day."
                        "\n"
                        "- What happened to it since? Filters, joins, corrections and the code that made them."
                        "\n"
                        "- Under what terms? The licence and any conditions on reuse or attribution."
                        "\n\n"
                        "The W3C's PROV model formalises the same idea as entities (the data), activities (collecting, cleaning) and agents (people, organisations, software), linked by relations such as 'was generated by' and 'was derived from'. You do not need the formal model to benefit from the idea: a short note that answers the six questions already holds most of the value."
                    ),
                },
                {
                    "title": "Primary, secondary and found data",
                    "body": (
                        "Data that you design and collect yourself, for your own question, are primary data: you choose the population, the questions and the timing. Most analysis uses secondary data, collected by someone else for another purpose, and much of that is found data, the by-product of a system that was never meant to measure anything, such as app logs, service requests or web pages."
                        "\n\n"
                        "Each kind has a typical weakness. Administrative records, such as tax or school registers, cover nearly everyone within their scope but use definitions made for administration: a 'household' or an 'active customer' may not mean what you mean. Probability samples, in which every member of a defined population had a known chance of selection, support estimates with a known margin of error, but suffer from people who do not respond. Opt-in samples, such as online panels and voluntary surveys, are cheap and can be large, but nobody controls who joins. Sensor data are precise about what the instrument measured and silent about everything it did not, including the hours when it was broken."
                        "\n\n"
                        "A source is never good or bad in general. It is fit or unfit for a particular question, and the provenance record is how you decide which."
                    ),
                },
                {
                    "title": "How the collection method shapes the answer",
                    "body": (
                        "The way units enter a dataset can matter more than its size. The code below simulates a town in which younger adults support a plan less than older ones. A random sample of 800 lands 2.3 points from the truth; an opt-in panel of 1,270, which younger people were four times as likely to join, misses by 7.1 points. More data from the wrong process did not help."
                        "\n\n"
                        "The first defence is to ask, for every source, who could not have been included (coverage) and who chose not to be (self-selection and nonresponse). The second is a check against an independent benchmark: compare the source's composition with a census or a register on variables that both record. A representation ratio, the group's share of the sample divided by its share of the population, makes the comparison easy to read:"
                        "\n\n"
                        "    ratio_g = (n_g / n) / (N_g / N)"
                        "\n\n"
                        "Here n_g of the n sampled units and N_g of the N units in the population belong to group g. A ratio of 1 means the group appears in proportion, 2 means twice its share and 0.5 half. Reweighting by such groups can repair the composition, as the code shows, but only for the variables you weight on, and only if within each group those who joined resemble those who did not."
                    ),
                },
                {
                    "title": "Licences, terms and personal data",
                    "body": (
                        "Being able to download data does not mean you may use it for anything. Open data are usually published under a licence that states the conditions: Creative Commons Attribution (CC BY) lets you reuse and adapt the data if you credit the source, and the Open Database Licence (ODbL) adds that adapted databases you share must carry the same licence. The absence of a licence gives you no permission at all; whatever rights exist in the data stay with their owner. Websites and APIs add terms of service, which may forbid automated collection, limit how much you may store or require you to delete data when your access ends."
                        "\n\n"
                        "Data about people raise a second set of questions. Data protection laws such as the EU's General Data Protection Regulation require a lawful basis for processing personal data and restrict its use to purposes compatible with those it was collected for, even when the data were publicly visible. Practical rules follow: collect only the fields the question needs, keep identifiers apart from content, and record in the provenance note what personal data you hold and why."
                        "\n\n"
                        "Record the licence and the terms you relied on, with the date you read them, because both can change."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a provenance note and a fitness check for the Millbrook panel",
                "body": (
                    "In the build notebook the parks team asks what share of Millbrook's adults are satisfied with their nearest park. The provenance note for the panel extract reads, in short: produced by the council's resident panel, an online questionnaire that residents join voluntarily; fieldwork 1 to 31 March 2024 after a February pilot; retrieved on 2 April 2024 through the panel's API with a bearer token; 573 rows served, of which 7 were rejected as invalid and 21 were superseded by later edits."
                    "\n\n"
                    "The words 'join voluntarily' call for a fitness check. The census counts 38,480 adults, 7,490 of them in Old Town and 6,060 in Hillcrest. Of the 530 March respondents, 190 live in Old Town and 29 in Hillcrest. Old Town's representation ratio is therefore (190 / 530) / (7,490 / 38,480) = 0.3585 / 0.1946 = 1.84, and Hillcrest's is (29 / 530) / (6,060 / 38,480) = 0.0547 / 0.1575 = 0.35. The panel holds nearly twice Old Town's fair share and about a third of Hillcrest's."
                    "\n\n"
                    "That matters because the districts differ in how they rate their parks. The unweighted panel says 48.4% are satisfied, reweighting by district gives 54.1%, and the simulation's true value is 59.4%. It was the provenance note, not the data, that told us to look."
                ),
            },
            "code": {
                "title": "An opt-in panel against a random sample",
                "source": _CODE_PROVENANCE,
                "explanation": (
                    "In a simulated town of 20,000 adults, 56.4% support the plan. A random sample of 800 estimates 54.1%. The opt-in panel is larger, 1,270 people, but 69% of them are young against 35% of the population, and it estimates 49.3%, 7.1 points too low. Reweighting the panel so that its age mix matches the population gives 56.2%, because in this simulation joining depended on age alone. Had joining also depended on opinion, no weighting by age could have detected or repaired it."
                ),
            },
            "practice": [
                "Write a provenance note for a dataset you have used recently that answers the six questions of the first section, and mark every answer you had to guess.",
                "In Step 8 of the build notebook, compute representation ratios by age group instead of district, using the census counts in CENSUS and the March rows in march_rows. Which age group is most over-represented?",
                "Change the code's joining probabilities so that the young are only 1.5 times as likely to join as the old. How do the panel's age mix and its error change?",
                "Find the licence of an open dataset you would like to use and state in two sentences what it allows and what it requires of you.",
            ],
            "build_step": 8,
        },
        # ── 2 ────────────────────────────────────────────────────────────────
        {
            "title": "CSV and TSV files",
            "definition": "CSV and TSV store tabular data as delimited text, and unlike a database they leave encoding, delimiter, decimal separator and quoting conventions to each file.",
            "application": "Specifying sep, encoding and decimal when reading a file correctly parses continental exports that use semicolons and comma decimals.",
            "pitfall": "Opening a UTF-8 file as latin-1 corrupts accented names and splits one category into several mojibake variants.",
            "objectives": [
                "Inspect a file's raw bytes to identify its delimiter, quoting, line endings, encoding and decimal and thousands separators before parsing it.",
                "Read a semicolon-delimited file with comma decimals correctly with the csv module and with pandas, and check the resulting values against a known total.",
                "Explain how decoding UTF-8 bytes as latin-1 corrupts accented text, why no error is raised, and when the damage becomes visible.",
            ],
            "sections": [
                {
                    "title": "A format with conventions, not rules",
                    "body": (
                        "CSV, comma-separated values, has a short specification, RFC 4180, but most files in the wild follow it only loosely. The specification describes records separated by line breaks, fields separated by commas and an optional header line; it says nothing about how numbers, dates or missing values are written, and it leaves the character encoding to an optional charset parameter of the text/csv media type, which a file on disk does not carry. Every exporter fills those gaps with its own conventions. Spreadsheet software in much of continental Europe writes semicolons as delimiters, because the comma is the decimal separator there; TSV files use tabs; many systems write a dot or a space as the thousands separator; and missing values may appear as an empty field, NA, a dash or -99."
                        "\n\n"
                        "None of this is stored in the file. A reader therefore has to be told, or has to guess, and a wrong guess often produces something that still looks like data. The reliable start is to look at the raw bytes: print the first few hundred, as Step 4 of the build notebook does, and read off the delimiter, the quoting, the line endings (\\r\\n or \\n), the number formats and any byte sequences that betray the encoding. Python's csv.Sniffer can guess a dialect from a sample, but a guess is a hypothesis to check, not a fact."
                    ),
                },
                {
                    "title": "Quoting: why splitting on the delimiter fails",
                    "body": (
                        "A field may itself contain the delimiter, a quote or a line break, such as the name Riverside; Docks in a file delimited by semicolons. RFC 4180's answer is quoting: such a field is enclosed in double quotes, and a double quote inside it is written twice. The line"
                        "\n\n"
                        "    \"Riverside; Docks\";6.310;3,1"
                        "\n\n"
                        "therefore has three fields, not four. Splitting each line on the delimiter, the first thing many people try, breaks such rows silently: in the code below one line out of four comes back with four cells, and every value after the quoted field moves into the wrong column. A quoted field that contains a line break is worse, because splitting the file into lines first cuts one record in two."
                        "\n\n"
                        "Python's csv module implements the quoting rules. Give csv.reader the decoded text and the delimiter, and it returns one list of strings per record, whatever the quoting. When you open a file yourself for the csv module, pass newline='' to open, so that line breaks inside quoted fields reach the reader unchanged. The reader never converts types: every field is a string, and turning '6.310' into a number is a separate, deliberate step."
                    ),
                },
                {
                    "title": "Encodings and mojibake",
                    "body": (
                        "A file is bytes; text is what you get after decoding them with an encoding. UTF-8, today's default on most systems, stores the 128 ASCII characters as one byte each and every other character as two to four bytes: É is the two bytes C3 89, and ² is C2 B2. Latin-1 (ISO 8859-1) uses exactly one byte per character and assigns a character to every one of the 256 byte values, so it can decode any byte sequence at all, and that is the trap. Decoding UTF-8 bytes as latin-1 never fails: it turns each multi-byte character into several wrong ones. Étang Park becomes Ã, an invisible control character and 'tang Park'; Windows-1252, another one-byte encoding, reads the same bytes as Ã‰tang Park. Such garbled text is called mojibake."
                        "\n\n"
                        "Within one misread file, mojibake renames a category consistently, so counts inside that file stay right. The damage appears when misread text meets correctly read text: in the build notebook a census read as latin-1 no longer matches the panel's district names, and a join silently drops Étang Park and its 5,920 adults. Combine a correctly read extract with a misread one and every accented category splits in two."
                        "\n\n"
                        "Decode as UTF-8 first and strictly, so that a wrong guess raises an error. A file that is not valid UTF-8 needs its real encoding found out, not guessed."
                    ),
                },
                {
                    "title": "Numbers, dates and identifiers on the way in",
                    "body": (
                        "Type conversion is where silent errors gather. In a file that writes 7.490 for seven thousand four hundred and ninety, float('7.490') returns 7.49 without complaint, and a column of such counts is divided by a thousand; the comma decimal 2,4 at least raises a ValueError. Declare both separators: in pandas, read_csv with sep=';', thousands='.' and decimal=','; with the csv module, a small conversion function such as the build notebook's parse_number. Then check the result against something you know: a total row, a count published elsewhere, or a second format of the same table."
                        "\n\n"
                        "Identifiers need the opposite treatment. Postcodes, account numbers and ids such as 00412 are labels, not quantities. Converting them to numbers drops leading zeros and can turn long ones into rounded floating-point values, so read them as text, for example with dtype=str. Dates arrive in many orders, and 03/04/2024 is 3 April in the United Kingdom but 4 March in the United States, so parse them with an explicit format and store them as ISO 8601, 2024-04-03, which also sorts correctly as text. Finally, decide which values mean missing, such as an empty field, NA or -99, and declare them, so that a code for 'missing' never enters a sum."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the census CSV read with the wrong conventions",
                "body": (
                    "The Millbrook census download in Step 4 of the build notebook begins with these bytes:"
                    "\n\n"
                    "    District;18-34;35-54;55+;All adults;Area (km\\xc2\\xb2)"
                    "\n\n"
                    "The two bytes \\xc2\\xb2 are the UTF-8 encoding of ², the semicolons are delimiters, and the first data line is Old Town;3.120;2.480;1.890;7.490;2,4."
                    "\n\n"
                    "Read the All adults column with a plain float and the six districts give 7.490 + 6.310 + 5.920 + 6.060 + 6.980 + 5.720 = 38.48 adults, where the census counts 38,480. No error was raised: the town simply shrank by a factor of a thousand. The area column fails more honestly, because float('2,4') raises ValueError: could not convert string to float: '2,4'."
                    "\n\n"
                    "Declared correctly, with '.' for thousands and ',' for decimals, the column sums to 38,480 and the areas read as 2.4 to 7.5 km². The wrong encoding adds a third failure: decoded as latin-1, Étang Park becomes 'Ã\\x89tang Park', and a join with the panel loses its 5,920 adults. Each mistake is caught by one cheap check: compare a column's sum with the published Total row, compare the HTML and CSV versions of the table, and count the district names that fail to match."
                ),
            },
            "code": {
                "title": "Delimiters, quoting, separators and encodings",
                "source": _CODE_CSV,
                "explanation": (
                    "Splitting on ';' gives the quoted line four cells instead of three, while csv.reader keeps 'Riverside; Docks' as one field. float('5.920') returns 5.92, so a naive sum of the three districts' adults is 19.72 instead of 19,720. pandas, told sep=';', thousands='.' and decimal=',', reads 19,720 adults and 10.1 km² of area. Decoded as latin-1, Étang Park becomes 'Ã\\x89tang Park' and Süd becomes 'SÃ¼d', and no error is raised."
                ),
            },
            "practice": [
                "Write read_census_csv in Step 4 of the build notebook, then call it with encoding='cp1252'. What does Étang Park become, and does it match any name in DISTRICTS?",
                "Create a CSV text in which a quoted field contains a line break, and show that splitting the text into lines breaks the record while csv.reader keeps it whole.",
                "Write a check that compares the sum of each count column of the census with its Total row, and run it on the HTML table parsed in Step 4.",
                "Read a column of identifiers such as 00412 and 01203 with pandas, once with the default types and once with dtype=str, and print the values each time.",
            ],
            "build_step": 4,
        },
        # ── 3 ────────────────────────────────────────────────────────────────
        {
            "title": "APIs and pagination",
            "definition": "An API exposes data through HTTP endpoints that return structured responses, often split across pages with a cursor or page parameter.",
            "application": "Following the next cursor until the response is empty collects a complete extract instead of only the first page.",
            "pitfall": "Stopping after the first page biases a sample toward the most recent or highest-ranked records.",
            "objectives": [
                "Describe an API request and response: method, URL with path and query parameters, headers, status code and JSON body.",
                "Implement cursor pagination that stops on an empty cursor, guards against a repeated cursor and checks the rows collected against the declared total.",
                "Explain why offset pagination repeats or skips records when the data change during a crawl, and why a keyset cursor does not.",
            ],
            "sections": [
                {
                    "title": "Requests, responses and status codes",
                    "body": (
                        "A web API is a set of URLs that answer with data instead of web pages, and collecting from one means sending HTTP requests and reading the responses. A request has a method (GET, to read), a URL made of a base address, a path naming the resource and a query string of parameters, and headers, such as the token that identifies you:"
                        "\n\n"
                        "    GET https://api.millbrook.example/v1/responses?limit=25"
                        "\n\n"
                        "The response has a status code, headers and a body, which for data APIs is usually JSON. The first digit of the status code gives its class:"
                        "\n\n"
                        "- 2xx, success: 200 OK means the body holds what you asked for;"
                        "\n"
                        "- 4xx, your request was refused: 400 malformed, 401 not authenticated, 403 not allowed, 404 not found, 429 too many requests;"
                        "\n"
                        "- 5xx, the server failed: 500 internal error, 502 and 504 trouble behind a gateway, 503 temporarily unavailable."
                        "\n\n"
                        "Check the status before you parse the body. An error response often still has a JSON body, such as an object with an error message, and a collector that parses it as data either crashes far from the cause or, worse, stores the error as if it were a record. That is why the build notebook's parse_page checks the shape of every page before returning its records."
                    ),
                },
                {
                    "title": "Offset, page-number and cursor pagination",
                    "body": (
                        "APIs split large results into pages. Offset pagination asks for a slice by position, such as ?offset=50&limit=25, and page-number pagination is the same idea written ?page=3. Both are easy to implement and let you jump to any page, but positions are not stable when the data change during the crawl. If a new record is inserted ahead of your position, every later record moves back one place, and the next page begins with a record you have already read. If a record you have already passed is deleted, every later record moves forward one place, and one record is never read at all. The code below measures both effects."
                        "\n\n"
                        "Cursor pagination replaces the position with a token returned by the server. In its usual form, keyset pagination, the token encodes the sort key of the last record returned and the next request asks for the records after it, so records inserted or deleted elsewhere do not move it. The token is opaque, though, and some APIs hide a plain offset inside it, which brings the offset's problems back; the documentation, or a test like the one below, tells you which you have. Two consequences follow for a keyset crawl. It reads each record once, but records added behind it, after it has passed their place in the order, are not collected. And you cannot jump to page 37: you must walk from the start."
                    ),
                },
                {
                    "title": "The crawl loop and its stopping rules",
                    "body": (
                        "A collector's main loop is short, and every line of it matters:"
                        "\n\n"
                        "1. Fetch the page for the current cursor, which is None for the first page."
                        "\n"
                        "2. Parse it, keep its records and keep its raw body."
                        "\n"
                        "3. If the next cursor is empty, stop."
                        "\n"
                        "4. If the next cursor has been seen before, or the page limit is reached, raise an error."
                        "\n"
                        "5. Otherwise follow the cursor and go back to 1."
                        "\n\n"
                        "The normal end is an empty cursor; some APIs signal it with an empty page instead, so read the documentation. A cursor that repeats means the server is looping, and without a guard the collector runs until something else breaks, perhaps a full disk. A page limit catches the rare server that invents new cursors for ever. After the loop, compare the number of rows collected with any total the API declares: in Step 2 of the build notebook, 23 pages delivered 573 rows against a declared 573. A mismatch means the crawl ended early or the data changed under it, and either should stop the pipeline rather than reach the analysis."
                        "\n\n"
                        "Keep the raw bodies as well as the parsed records. They are the evidence that Step 7's manifest fingerprints, and when a value looks odd they show exactly what the server sent."
                    ),
                },
                {
                    "title": "Ordering, completeness and incremental extracts",
                    "body": (
                        "The order in which an API returns records decides what a partial extract contains. Feeds are commonly sorted by creation or update time, search endpoints by relevance or popularity. Stopping early, because of a bug, a timeout or a decision to look only at the first page, therefore never yields a random subset: it yields the newest, the oldest or the highest-ranked records. In the build notebook the first page of the Millbrook panel holds the February pilot and the first March answers, all from Old Town, and suggests that 32.0% are satisfied, against 47.5% across all 23 pages."
                        "\n\n"
                        "For data that keep growing, collecting everything every time is wasteful. An incremental extract asks only for records changed since the last run, for example with a parameter such as updated_since set to the latest updated_at already stored, a value often called a watermark. It saves requests but adds duties: store the watermark with the data, let successive windows overlap slightly so that records stamped at the boundary are not lost, and deduplicate by key afterwards, because the overlap and any edited records arrive twice. Lesson 6 and Step 6 of the build show that deduplication."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: ten records, two ways to page",
                "body": (
                    "A feed holds records 1 to 10, newest first, and an API serves them 4 at a time. While you crawl, one new record arrives after each page you read."
                    "\n\n"
                    "With offset pagination the first request, offset 0, returns 10, 9, 8, 7. Record 11 arrives at the top, everything moves back one place, and offset 4 now returns 7, 6, 5, 4: record 7 again. Record 12 arrives, and offset 8 returns 4, 3, 2, 1, repeating record 4. Record 13 arrives, and offset 12 returns record 1 a second time, after which the offset passes the end. The crawl read 13 records to collect 10, with 3 repeats, and a collector that does not deduplicate would count records 7, 4 and 1 twice."
                    "\n\n"
                    "With keyset cursor pagination the first page is the same, and its last record, 7, becomes the cursor. The next request asks for records older than 7 and receives 6, 5, 4, 3; the next asks for records older than 3 and receives 2, 1; the one after receives nothing, and the crawl stops. Each record was read exactly once. The records that arrived during the crawl, 11 onwards, were not collected at all: they are newer than the cursor ever was, so the extract describes the feed as it stood when the crawl began, and the acquisition record should say when that was."
                ),
            },
            "code": {
                "title": "Offset and cursor pagination while the feed changes",
                "source": _CODE_PAGINATION,
                "explanation": (
                    "On a feed of 100 records read 10 at a time, one insertion after every page makes offset pagination read 11 records twice, and one deletion of an already-read record after every page makes it miss 9 records that were there all along. Keyset cursor pagination repeats and misses nothing in both cases. The records inserted during the crawl are not collected by the cursor crawl: they are newer than its starting point, which is why the count of missed records considers only the records present at the start."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, call collect_pages(page_fetcher(server, ENV), max_pages=5) on a fresh perfectly behaved server and read the error. Explain why a page limit should raise an error instead of returning what was collected so far.",
                "Extend the code's crawl function to count how many of the inserted records each scheme collects, and explain the difference.",
                "Write the request a collector would send to fetch only the records updated since 2024-03-15T00:00:00Z from an API with an updated_since parameter, and list what it must store to run the next increment.",
                "Using the Millbrook rows of Step 2, compute satisfied_share for each of the 23 pages separately and describe how it changes with the page number.",
            ],
            "build_step": 2,
        },
        # ── 4 ────────────────────────────────────────────────────────────────
        {
            "title": "Authentication and secrets",
            "definition": "Authentication proves a client's identity with an API key, token or OAuth flow, and the credential must be kept out of code, notebooks and version control.",
            "application": "Reading a token from an environment variable keeps it out of shared notebooks and commit history.",
            "pitfall": "Hard-coding a key in a notebook and publishing the rendered output leaks access even if the cell is later deleted.",
            "objectives": [
                "Distinguish an API key, a bearer token and an OAuth 2.0 access token, and explain how each is sent with a request.",
                "Read a credential from the environment, fail with a clear message when it is missing, and keep it out of code, outputs, logs and saved files.",
                "Respond to a leaked credential by revoking and replacing it, and explain why deleting it from the latest commit or notebook is not enough.",
            ],
            "sections": [
                {
                    "title": "Keys, tokens and OAuth",
                    "body": (
                        "An API needs to know who is calling, to enforce quotas, restrict data and bill for use. Three mechanisms are common. An API key is a long random string issued to you once, often through a developer portal, and sent with every request, in a header or, less safely, in the query string. A bearer token is sent in the Authorization header as the word Bearer followed by the token; whoever bears it is treated as you, which is exactly why it must be guarded like a password. OAuth 2.0 is a framework for obtaining such tokens: a client exchanges its own credentials, or a user's consent, for a short-lived access token limited to certain scopes, such as read-only access to one dataset, and obtains a new one when it expires."
                        "\n\n"
                        "The differences matter in practice. A key that never expires and allows everything is valuable to anyone who finds it, while a token that expires after an hour and can only read limits the damage of a leak. When you can choose, ask for the narrowest scope that answers your question, which for data collection is read-only access to the data you need, and prefer credentials that expire."
                    ),
                },
                {
                    "title": "Where a secret may live",
                    "body": (
                        "A credential belongs in one place: the environment of the process that uses it. On your own computer that means an environment variable set in your shell, or a .env file that a library loads at start-up and that is listed in .gitignore, so that git never commits it. On servers and in scheduled jobs it means the platform's secret store, which supplies the value when the job runs. The program reads it with os.environ.get and, if it is missing, stops with a message that names the variable, as auth_headers does in Step 1 of the build notebook."
                        "\n\n"
                        "It does not belong in any of the places it tends to end up:"
                        "\n\n"
                        "- in source code or a notebook cell, which are shared, copied and committed;"
                        "\n"
                        "- in a notebook's saved outputs, where print(headers) leaves it for anyone who opens the file;"
                        "\n"
                        "- in a URL, because URLs are written to server logs, proxy logs and browser histories;"
                        "\n"
                        "- in log files, error messages and manifests, which outlive the run."
                        "\n\n"
                        "The last item is why a collector should pass everything it logs or saves through a redaction step that replaces known secrets with a placeholder, and why the token should travel in a header rather than in the query string."
                    ),
                },
                {
                    "title": "How secrets leak, and what to do when one does",
                    "body": (
                        "Most leaks are accidents. A notebook printed a request's headers and was pushed with its outputs; a key was pasted into a cell just for testing; an exception message included a full URL with its api_key parameter; a screenshot showed a terminal. Deleting the line afterwards undoes none of these, because version control keeps every earlier commit, clones and forks keep their own copies, and public repositories are scanned by automated tools looking for credentials."
                        "\n\n"
                        "So treat a leaked credential as compromised, whatever you have deleted since:"
                        "\n\n"
                        "1. Revoke it at the provider, so that it stops working."
                        "\n"
                        "2. Issue a new one and put it in the environment, not in the code."
                        "\n"
                        "3. Check the provider's usage records for calls you did not make."
                        "\n"
                        "4. Only then clean the history, if the repository is to stay public."
                        "\n\n"
                        "Prevention is cheaper. Read secrets from the environment from the first line you write, clear notebook outputs before committing, list .env in .gitignore, and run a secret scanner before each commit or in continuous integration, so that a commit containing something that looks like a key is stopped before it leaves your computer."
                    ),
                },
                {
                    "title": "Authentication errors and least privilege",
                    "body": (
                        "Two status codes concern credentials, and a collector should treat them differently from every other failure. 401 Unauthorized means the server could not authenticate the request: the credential is missing, malformed, expired or revoked. 403 Forbidden means the server knows who you are and you are not allowed this resource. Neither is fixed by asking again, so a collector must not retry them; in Step 3 of the build notebook a wrong token ends the crawl after one attempt, with an error that names the status. Retrying a refused credential in a loop can also trigger the provider's abuse detection and lock the account."
                        "\n\n"
                        "Short-lived tokens add one legitimate case: a token that expired during a long crawl. OAuth clients handle it by obtaining a new access token and repeating the request once; if the new token is refused too, the failure is real."
                        "\n\n"
                        "Least privilege completes the picture. A collector needs to read, so give it a credential that can only read, and only the datasets it needs. If the credential leaks, or a bug sends the wrong request, the damage is bounded by what the credential allows rather than by what the whole account could do."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: where the Millbrook token could have leaked",
                "body": (
                    "The polite crawl in Step 3 of the build notebook sends 27 requests and logs every one of them. Suppose the API had expected its key in the query string, as some APIs do, written ?api_key= followed by the key. Then all 27 log entries, the URL recorded in the manifest and every error message that quotes a URL would contain the key, and each of those might be shared later. The code below counts the log lines for both designs: 27 with the key in the URL, 0 with the key in a header."
                    "\n\n"
                    "With the token in the Authorization header the URLs carry nothing secret, and the remaining risk lies wherever headers are handled. The collector closes it in two ways. It never prints or logs header values: the notebook prints only the header names, ['Authorization']. And it passes whatever it saves through redact, so the manifest's own check, 'token anywhere in the manifest?', prints False."
                    "\n\n"
                    "Guessing is not the threat. A token of 32 random hexadecimal characters has 16³² ≈ 3.4 × 10³⁸ possible values, far more than anyone could ever try. Tokens are lost by being copied into the wrong place, which is why the rules in this lesson are about where a token may be written, not about how strong it is."
                ),
            },
            "code": {
                "title": "A token from the environment, and logs without it",
                "source": _CODE_SECRETS,
                "explanation": (
                    "The token is read from the environment, never typed into the logic. Logging 27 requests with the key in the query string puts it into all 27 lines; with the key in a header, none of them contains it. Redaction turns the first URL into GET /v1/responses?page=1&api_key=[REDACTED] and the logged header into Bearer [REDACTED]. Once the variable is removed, auth_headers stops with a message naming DEMO_API_TOKEN instead of sending a request without credentials."
                ),
            },
            "practice": [
                "Call auth_headers({}, TOKEN_VARIABLE) in Step 1 of the build notebook and read the error. Then make auth_headers also reject a token that contains a space, and test it with raises(KeyError)(auth_headers)({TOKEN_VARIABLE: 'two words'}, TOKEN_VARIABLE), which should return 'KeyError'.",
                "Find a notebook of your own that prints request headers or full URLs, and change it so that its outputs show only header names and redacted URLs.",
                "List, in order, what you would do if the Millbrook token had been committed to a public repository, and explain why cleaning the history comes last.",
                "For an API you use, find out whether its tokens expire, whether their scope can be limited to reading, and where the documentation says to send them.",
            ],
            "build_step": 1,
        },
        # ── 5 ────────────────────────────────────────────────────────────────
        {
            "title": "Web tables and scraping etiquette",
            "definition": "Scraping extracts data from HTML, where tables are presentation markup rather than a stable data format, and it remains subject to site terms and robots rules.",
            "application": "Checking robots.txt, the terms of service and a polite request rate before scraping reduces both legal risk and the chance of being blocked.",
            "pitfall": "Scraping at full speed with no delay overloads small servers and often triggers an IP ban that blocks later legitimate access.",
            "objectives": [
                "Extract a table from HTML with an event-driven parser that handles header cells, entities, nested tags and total rows, and check it against the page's own totals.",
                "Check robots.txt and the site's terms before collecting, and identify your client honestly with a User-Agent.",
                "Pace requests with a minimum interval, honour Retry-After and back off exponentially after server errors, retrying only what can succeed.",
            ],
            "sections": [
                {
                    "title": "HTML tables are presentation, not data",
                    "body": (
                        "An HTML table describes how a grid should look. It is a table element holding rows (tr), each holding cells (th for headers, td for data), optionally grouped into thead, tbody and tfoot sections, often with a caption. None of this guarantees a data format. Cells can span several columns or rows with colspan and rowspan, so a row may have fewer cells than the header. Numbers are formatted for people, with thousands separators, units, footnote markers and dashes for 'not available'. A total row may sit in the footer or in the body. And the page's owner can change the layout at any time without telling anyone, because for them it is only a page."
                        "\n\n"
                        "A scraped table therefore needs the checks of any other source plus a few of its own. Does the header have the columns you expect? Does every row have as many cells as the header? Do the body rows add up to the total row? Does the result agree with any other version of the data, such as a CSV download? Prefer the download or an API when one exists, because it is published as data and changes less often. Scrape the page only when it is the only source, and keep the raw HTML so that you can see later exactly what you parsed."
                    ),
                },
                {
                    "title": "Parsing with an event-driven parser",
                    "body": (
                        "Python's standard library parses HTML with html.parser.HTMLParser, which reads the page from beginning to end and calls a method for everything it meets: handle_starttag for an opening tag such as td, handle_data for the text between tags, and handle_endtag for a closing tag. You subclass it and keep a little state, namely the table being read, the current row and the current cell. Text is kept only while a cell is open, which is how a caption, a heading or a menu is left out."
                        "\n\n"
                        "Three details catch beginners. First, one cell's text can arrive in several handle_data calls, for instance around a link or a bold tag inside the cell, so collect the pieces and join them when the cell closes. Second, entities such as &amp; and &nbsp; arrive already decoded, as & and a non-breaking space, so normalise the whitespace with ' '.join(text.split()). Third, everything inside the cell becomes part of its text, footnote markers included: in the code below a visitor count of 9,015 with a superscript footnote 1 reads as 90,151 unless the parser skips the sup element, and only the total row reveals the mistake. Libraries such as pandas.read_html or Beautiful Soup are more convenient, but they depend on the same structure and need the same checks."
                    ),
                },
                {
                    "title": "robots.txt, terms and identity",
                    "body": (
                        "Before collecting from a site, find out what its owner allows. The Robots Exclusion Protocol, standardised as RFC 9309, lets a site publish a file at /robots.txt containing groups of rules: each group names one or more user agents and lists paths they may (Allow) or may not (Disallow) fetch. Python's urllib.robotparser reads the file and answers can_fetch(agent, url). robots.txt is a request, not an access control: nothing technical stops a client from ignoring it, which is why respecting it is a matter of conduct. Some sites add a Crawl-delay line; RFC 9309 does not define it, but urllib.robotparser reports it, and it is a clear hint about pace."
                        "\n\n"
                        "robots.txt is only one source of rules. The terms of service may forbid automated access or restrict what you may store and publish; data about people fall under data protection law even when they are publicly visible; and pages and databases may be protected by copyright or database rights. Read them, and record what you read, and when, in the provenance note."
                        "\n\n"
                        "Identify yourself. Send a User-Agent header that names your project and gives a contact address, so that an administrator who notices unusual traffic can write to you instead of blocking you."
                    ),
                },
                {
                    "title": "Pacing, Retry-After and backoff",
                    "body": (
                        "A polite collector limits its own rate, so that the server rarely has to. The simplest rule is a minimum interval Δ between the moments requests are sent. A request that is ready at time t, when the previous one was sent at t_last, first waits"
                        "\n\n"
                        "    w = max(0, t_last + Δ − t)"
                        "\n\n"
                        "A token bucket is the usual refinement: it allows short bursts while keeping the long-run rate. When the server pushes back anyway, the status says what to do. 429 Too Many Requests means slow down, and a Retry-After header says for how long, in seconds or as a date: obey it. A 503 may carry Retry-After too; the build notebook's server sends it only with 429, so its retry_delay reads it only there. 500, 502, 503 and 504 are usually temporary, so retry after a pause that grows with each consecutive failure, exponential backoff:"
                        "\n\n"
                        "    delay_k = min(cap, base × 2^k),   k = 0, 1, 2, ..."
                        "\n\n"
                        "With base 0.5 s and cap 8 s the waits are 0.5, 1, 2, 4 and 8 seconds, so four failures in a row cost 7.5 seconds of waiting. Many clients add random jitter to each delay, so that clients that failed together do not retry together. Everything else, such as 400, 401, 403 and 404, is not retried, because asking again cannot fix it. Finally, cap the number of attempts and report the final failure rather than retrying for ever."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: is politeness slower?",
                "body": (
                    "The Millbrook API in the build notebook allows 2 requests per second, with bursts of 2, and each answer takes 0.25 s. A collector that sends its next request as soon as the previous answer arrives therefore asks four times a second. In Step 3 that impolite crawl needed 33 requests for its 23 pages: 6 were refused with 429 and Retry-After: 1, each costing a 1-second wait, and 4 failed with 503 and were retried with backoff. It finished after 16.75 simulated seconds."
                    "\n\n"
                    "The polite crawl waits until at least 0.5 s have passed since its previous request. That matches the server's limit, so it triggered no 429 at all. It still met the same 4 server failures and retried them, for 27 requests in total, and it finished after 14.75 simulated seconds, two seconds sooner than the impolite crawl."
                    "\n\n"
                    "The lesson generalises. A rate limit makes impatience expensive, because every refused request costs a round trip plus the penalty wait. Pacing yourself at or just below the published limit is usually the fastest way to collect as well as the considerate one. When you do not know the limit, start slowly, watch for 429 and Retry-After, and never retry sooner than the server asks."
                ),
            },
            "code": {
                "title": "An HTML table, a footnote and the total row",
                "source": _CODE_HTML,
                "explanation": (
                    "The parser keeps text only inside td and th cells, so the caption is ignored, &amp; is decoded to &, and the link inside Étang Park's cell is joined into one text. Without special care the superscript footnote 1 is glued to 9,015 and the park appears to have 90,151 visitors, so the two parks sum to 102,631 instead of the table's total of 21,495. Skipping sup elements gives 9,015 and a sum that matches the total."
                ),
            },
            "practice": [
                "Complete Exercise 1 of the build notebook, robots_allows, then add a rule to ROBOTS_TXT that disallows /v1/responses for every agent and check what your collector would be allowed to fetch.",
                "Feed the build notebook's TableParser a table whose header has a cell with colspan set to 2. What goes wrong in census_from_rows, and how would you detect it automatically?",
                "In Step 3 of the build notebook, set PanelServer.RATE to 1.0 and find the smallest min_interval for which crawl triggers no 429. How long does the crawl take now?",
                "Write the User-Agent string you would send for a course project, and explain each part of it.",
            ],
            "build_step": 3,
        },
        # ── 6 ────────────────────────────────────────────────────────────────
        {
            "title": "Databases and SQL extracts",
            "definition": "A database stores structured records that you retrieve with SQL, either as a full extract or as a query filtered to the analysis window.",
            "application": "Pulling only the needed columns and date range reduces transfer time and avoids loading operational history into memory.",
            "pitfall": "Running an unbounded SELECT * on a production table can slow the system and return far more rows than the analysis needs.",
            "objectives": [
                "Write a parameterised SQL extract that selects only the columns and the half-open date window an analysis needs.",
                "Keep one current row per key with a primary key and an upsert, and reconcile row counts across raw, rejected, superseded and kept records.",
                "Explain why an unbounded query on a production database is risky and how column lists, windows, indexes, increments and replicas reduce the load.",
            ],
            "sections": [
                {
                    "title": "Tables, keys and the extract you need",
                    "body": (
                        "A relational database stores records in tables, each row a record and each column a typed field. A primary key is a column, or a set of columns, whose value identifies exactly one row. Collecting from a database means writing a query, and a good extract query is narrow in three directions. It names the columns it needs instead of SELECT *, so that new or sensitive columns are not pulled in by accident and less data crosses the network. It filters the rows to the analysis window with WHERE. And it orders the result with ORDER BY on a key, so that two runs of the same query return the same rows in the same order and can be compared exactly."
                        "\n\n"
                        "Write time windows as half-open intervals, start ≤ t < end. For March 2024:"
                        "\n\n"
                        "    submitted_at >= '2024-03-01T00:00:00Z' AND submitted_at < '2024-04-01T00:00:00Z'"
                        "\n\n"
                        "This includes every moment of March, however precise the timestamps, and nothing of 1 April, and consecutive windows neither overlap nor leave gaps. Comparing timestamps as text works only when every value has exactly the same format and time zone, as ISO 8601 in UTC has after validation; otherwise convert them to the database's date type first."
                    ),
                },
                {
                    "title": "Parameters, not string formatting",
                    "body": (
                        "A query that depends on values, such as the start and end of a window, should receive them as parameters. Python's database drivers follow the DB-API specification, PEP 249: the SQL contains placeholders, ? in sqlite3, and the values are passed separately, as in conn.execute(sql, (start, end)). The driver hands the values over as data, so they can never change the structure of the query."
                        "\n\n"
                        "Building the SQL text with an f-string or by concatenation does the opposite. A value that contains a quote ends the string literal early, and whatever follows is executed as SQL. In the code below the end date 2024-04-01' OR '1'='1, pasted into the query, turns the window into a condition that is true for every row, and the extract returns all four records, including the February and April ones; passed as a parameter, the same text is only an odd date. This is SQL injection, and innocent data trigger it too: a place called St John's breaks a pasted query."
                        "\n\n"
                        "Parameters have smaller benefits as well. The driver converts Python values to the database's types, and a statement with placeholders can be run with many sets of values, as executemany does when loading rows."
                    ),
                },
                {
                    "title": "Keeping one row per key",
                    "body": (
                        "Collected records often arrive more than once: an edited survey answer is published as a new version, an incremental extract overlaps the previous one, or a load is rerun after a failure. A table with a primary key refuses a second row with the same key, and an upsert, an insert that updates the existing row on a conflict, decides which version survives. SQLite (from version 3.24) and PostgreSQL write it as"
                        "\n\n"
                        "    INSERT ... ON CONFLICT (response_id) DO UPDATE SET ... WHERE excluded.updated_at >= responses.updated_at"
                        "\n\n"
                        "where excluded is the row that could not be inserted. The WHERE clause makes the rule explicit: a newer version replaces an older one, and an older version that arrives late changes nothing. In Python the same rule is a dictionary from key to the best record so far, which is the build notebook's deduplicate."
                        "\n\n"
                        "Decide ties in advance, so that the result never depends on the arrival order by accident, and validate before deduplicating, so that keys and versions are well formed. Then reconcile the counts. In the Millbrook build, 573 raw rows = 545 kept + 7 rejected + 21 superseded versions. A pipeline whose counts do not add up has lost or invented records somewhere, and reconciliation is how you find out before the analysis does."
                    ),
                },
                {
                    "title": "A good citizen on a production database",
                    "body": (
                        "The database you collect from is usually busy with its real job: taking orders, storing measurements, serving an application. An unbounded SELECT * over years of history can run for minutes, hold resources the application needs and send millions of rows across the network to a notebook that keeps a few thousand. A few habits keep extracts cheap:"
                        "\n\n"
                        "- Ask for a read-only account and, where one exists, query a read replica or a reporting copy rather than the primary database."
                        "\n"
                        "- Filter on indexed columns, typically the primary key or a timestamp, so that the database can go straight to the rows instead of scanning the table; EXPLAIN shows the plan it chose."
                        "\n"
                        "- Extract incrementally: store the largest updated_at you have loaded, the watermark, and next time ask only for newer rows, with a small overlap that deduplication absorbs."
                        "\n"
                        "- Page large results by key, WHERE id > last_id ORDER BY id LIMIT 10000, rather than with growing OFFSET values, which make the database skip ever more rows."
                        "\n"
                        "- Run heavy extracts when the system is quiet, and tell its owners what you run."
                        "\n\n"
                        "Finally, record the exact query text and its parameters in the acquisition record. Together with the retrieval time, they are what makes the extract reproducible."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: accounting for every Millbrook row",
                "body": (
                    "In the build notebook the panel API served 573 rows. Step 5 rejected 7 of them as invalid, leaving 566 valid rows. Those 566 rows contain only 545 distinct response ids, because 21 respondents edited their answer and appear twice. Step 6's deduplicate keeps the later version of each, and SQLite's upsert, loading the same 566 rows into a table keyed by response_id, ends with the same 545 rows, identical row for row. The counts reconcile:"
                    "\n\n"
                    "    573 = 545 kept + 7 rejected + 21 superseded"
                    "\n\n"
                    "The question concerns the March fieldwork, so the extract is a half-open window on the submission time, from 2024-03-01T00:00:00Z inclusive to 2024-04-01T00:00:00Z exclusive, passed as two parameters. It returns 530 respondents; the other 15 belong to the February pilot and stay out of the analysis. The extract selects 4 of the table's 6 columns, the id, the district, the age group and the answer, because the timestamps have done their job."
                    "\n\n"
                    "Written down, this chain of numbers is the extract's audit trail. Anyone who reruns the collection should get 573, 7, 21, 545 and 530 again, and if they do not, the first number that differs tells them where to look."
                ),
            },
            "code": {
                "title": "An upsert, a parameterised window and an injection",
                "source": _CODE_SQL,
                "explanation": (
                    "Five rows are loaded but only 4 are stored, because R-2's edit replaced its first answer, 4, with 5. The parameterised March window returns R-2 and R-3. Pasting the end date 2024-04-01' OR '1'='1 into the SQL text produces a condition that every row satisfies, so all four rows come back, including the February and April ones. Passed as a parameter, the same text is treated as a value, and only the March rows are returned."
                ),
            },
            "practice": [
                "Complete extract_window in Step 6 of the build notebook, then write a variant, extract_window_with_time, that also returns submitted_at, and confirm that every March row's timestamp begins with 2024-03.",
                "Load the valid Millbrook rows into SQLite in reverse order with load_into_sqlite(list(reversed(valid))) and check that the same 545 rows survive. Which part of the upsert guarantees it?",
                "Rewrite the code's pasted query to filter on a district name, and show that a name containing an apostrophe breaks it while the parameterised version does not.",
                "Write the query an incremental extract would run the day after the Millbrook collection, given the largest updated_at you stored, and explain why it should overlap the previous run slightly.",
            ],
            "build_step": 6,
        },
        # ── 7 ────────────────────────────────────────────────────────────────
        {
            "title": "Survey and sensor data",
            "definition": "Survey data pair responses with question wording and sampling design, while sensor data arrive as time-stamped measurements with device and calibration metadata.",
            "application": "Keeping question text and response options beside the coded values prevents a later analyst from misreading a 1-5 scale.",
            "pitfall": "Treating a sensor's raw readings as ground truth ignores drift, calibration error and gaps caused by device outages.",
            "objectives": [
                "Validate coded survey answers against a codebook, and treat special codes such as 9 for 'don't know' as missing rather than as numbers.",
                "State the sampling design, weights and coverage limits that must accompany survey responses.",
                "Detect sensor drift with a reference instrument, correct it, and keep outages as missing values rather than zeros.",
            ],
            "sections": [
                {
                    "title": "Codebooks: the meaning of every code",
                    "body": (
                        "Survey answers are usually stored as codes: 1 for 'very dissatisfied' up to 5 for 'very satisfied', and special codes such as 9 for 'don't know', 8 for 'refused' or -99 for 'not asked'. A column of codes looks numeric, but the numbers are labels until the codebook says otherwise. The codebook records, for every variable, the exact wording of the question, the answer options with their codes, which codes mean missing and why, where the question sat in the questionnaire, and who was asked it, for example only those who had visited a park in the last month."
                        "\n\n"
                        "Wording matters as much as codes. 'How satisfied are you with the park nearest your home?' and 'How satisfied are you with parks in Millbrook?' measure different things, and a five-point scale cannot be compared with a seven-point one without a decision about how. When a questionnaire changes between waves, the codebook is where the change must be visible; otherwise a shift in the results may be nothing but a shift in the question."
                        "\n\n"
                        "The build notebook turns the codebook into a schema: Step 5's validate_record rejects any q_park code that the codebook does not define, such as 7, while accepting 9 as a valid answer that is not a number on the scale."
                    ),
                },
                {
                    "title": "Sampling design and weights",
                    "body": (
                        "Responses alone do not say whom they represent. That depends on the sampling design, which must travel with the data: the target population, the list or method used to reach it (the sampling frame), how people were selected, and who responded. In a probability sample every member of the frame has a known, non-zero chance of selection, and design weights, the inverses of those chances, let each respondent stand for the right number of people. Stratified designs fix how many people are drawn from each group, and clustered designs sample whole areas or households; both change the weights and the standard errors."
                        "\n\n"
                        "Two gaps remain even in a good design. Coverage error arises when the frame misses part of the population, such as people without internet access in an online survey. Nonresponse error arises when those who answer differ from those who do not. Survey producers adjust for both with weights that make the sample match known population totals, of which the post-stratification in Step 8 of the build is the simplest case. An opt-in panel has no design weights at all, only such adjustments, and they work only as far as the adjustment variables explain who joined."
                        "\n\n"
                        "Keep the weights, the variables they use and how they were made beside the responses."
                    ),
                },
                {
                    "title": "Sensor data: time, calibration and drift",
                    "body": (
                        "A sensor reports what its instrument measured at the moment its clock gave. Each reading needs metadata to be usable: the device id, its location, the unit, the sampling interval, the calibration applied and when, and a timestamp with an explicit time zone, preferably UTC. Without the zone, readings from devices set to local time jump by an hour when clocks change for summer time and cannot be lined up with each other."
                        "\n\n"
                        "Calibration relates a sensor's raw output to the true quantity. Low-cost sensors in particular have a gain and an offset that differ from device to device, so a raw reading y is corrected as"
                        "\n\n"
                        "    x = (y − offset) / gain"
                        "\n\n"
                        "with the gain and offset estimated by placing the sensor beside a reference instrument, called co-location, and regressing its readings on the reference. Calibrations do not last: components age, dust settles, and temperature and humidity shift the response, so the offset drifts. In the code below a calibration from the first week has an error of 0.86 µg/m³ in that week but 3.38 in the last week, and a second co-location at the end shows the offset has moved from 2.33 to 6.58. Correcting for an offset that moves linearly between the two calibrations brings the last week's error down to 0.80."
                    ),
                },
                {
                    "title": "Gaps, outages and plausibility checks",
                    "body": (
                        "A sensor that stops reporting has not measured zero. Outages, from lost power, a full memory card or a network failure, must stay missing values, and the analysis must say how it treats them. Filling them with zeros, which happens easily when readings are summed into hourly or daily totals, pulls every average down: in the code below 48 missing hours, counted as zeros, lower the mean from 11.93 to 11.53 µg/m³. Interpolating a short gap can be reasonable; inventing two days of data is not; and either choice must be recorded."
                        "\n\n"
                        "Plausibility checks catch faults that do produce numbers:"
                        "\n\n"
                        "- range checks: a negative concentration or a relative humidity above 100% is a fault, not an observation;"
                        "\n"
                        "- flatlines: the same value repeated for hours usually means a frozen sensor;"
                        "\n"
                        "- jumps: a change between consecutive readings that is larger than the physics allows;"
                        "\n"
                        "- timestamps: duplicates, readings out of order, and clocks that reset to 1970 after a power cut."
                        "\n\n"
                        "Flag suspect readings with a quality code rather than deleting them, keep the raw series untouched, and document the rules, just as the build notebook rejects invalid survey rows with a stated reason instead of silently dropping or repairing them."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: averaging a code",
                "body": (
                    "Ten panel members answer the parks question with the codes 4, 5, 9, 3, 4, 9, 2, 5, 4, 3, where 9 means 'don't know'. Averaging the codes as they stand gives 48 / 10 = 4.8, which would put this group above 'fairly satisfied' on average, although only five of the ten said they were satisfied at all. Treating 9 as missing, as the codebook requires, leaves 8 answers with a mean of 30 / 8 = 3.75. The share satisfied has the same trap: the rule 'code 4 or more' counts the two don't-knows as satisfied and gives 7 / 10 = 70%, while the correct share among those who answered is 5 / 8 = 62.5%."
                    "\n\n"
                    "The same mistake appears on a larger scale in Step 5 of the build notebook. Among the 566 valid Millbrook rows, 20 answered 9. The mean of the raw codes is 3.477, while the mean of the 546 answers on the 1 to 5 scale is 3.275. A difference of about 0.2 points is enough to change a conclusion, and nothing in the raw numbers looks wrong."
                    "\n\n"
                    "Whether 'don't know' belongs in the denominator is itself a decision to state: 62.5% satisfied among those with an opinion is 50% of everyone who answered."
                ),
            },
            "code": {
                "title": "Calibrating a drifting sensor",
                "source": _CODE_SENSOR,
                "explanation": (
                    "The simulated sensor reads 1.25 times the true concentration plus 2 µg/m³, plus a drift of 0.08 per day, and the raw readings have an error of 7.68 over the 60 days. A calibration from the first week recovers a gain of 1.251 and an offset of 2.33 and brings that week's error to 0.86, but by the last week the error is back up to 3.38. A second co-location finds the offset at 6.58; correcting the drift between the two calibrations gives an error of 0.80 in the last week and 0.81 overall. Counting the 48 missing hours as zeros lowers the mean from 11.93 to 11.53."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, compute the share satisfied among the valid rows twice, once with 9 treated as missing and once with the rule 'code 4 or more' applied to every row. How far apart are the two?",
                "Write a codebook entry, with wording, codes and missing-value codes, for a question about a local service, and turn it into a schema rule in the style of SCHEMA in Step 5.",
                "Change the drift in the code from 0.08 to 0.2 per day and find how many days a single first-week calibration keeps the error below 2 µg/m³.",
                "Add a flatline check to the code that flags any run of 6 or more identical consecutive readings, insert such a run, and confirm that it is caught.",
            ],
            "build_step": 5,
        },
        # ── 8 ────────────────────────────────────────────────────────────────
        {
            "title": "Documenting an acquisition",
            "definition": "An acquisition record documents the source, query or URL, retrieval time, row count, checksum, licence and known limitations of the collected data.",
            "application": "Storing this record beside the raw file makes the extract auditable and tells a later analyst whether a refresh is comparable.",
            "pitfall": "Documenting only the final cleaned table loses the raw evidence needed to trace an unexpected value.",
            "objectives": [
                "Write an acquisition record with the source, query or URL, retrieval time, row counts at each stage, checksums, licence and known limitations.",
                "Use SHA-256 checksums to show that stored raw files are unchanged, and explain what a matching checksum does and does not prove.",
                "Compare two acquisitions file by file and decide whether a refresh is comparable with the original.",
            ],
            "sections": [
                {
                    "title": "What goes into an acquisition record",
                    "body": (
                        "An acquisition record, or manifest, is written at the moment of collection and stored beside the raw files. It should let a stranger answer three questions without asking you: where did this come from, is it still what was collected, and what is wrong with it? In practice it holds:"
                        "\n\n"
                        "- the source: name, publisher, URL or database, and how access was obtained, without the credential itself;"
                        "\n"
                        "- the query: the exact URL with its parameters, or the SQL text with its parameter values;"
                        "\n"
                        "- the retrieval time in UTC, and the period the data describe;"
                        "\n"
                        "- counts at every stage: declared, received, rejected, superseded, kept and in the analysis window;"
                        "\n"
                        "- one entry per raw file, with its name, size in bytes and checksum;"
                        "\n"
                        "- the licence and terms relied on, with the date they were read;"
                        "\n"
                        "- known limitations: coverage, self-selection, rejected rows, anything a later analyst would otherwise discover the hard way;"
                        "\n"
                        "- the software and its versions, and the version of the collector's own code."
                        "\n\n"
                        "Store it as structured text, such as JSON, so that programs can read and compare it, and let the collector write it, not a person afterwards. A record written by hand is written later, and later is when details are forgotten."
                    ),
                },
                {
                    "title": "Checksums and what they prove",
                    "body": (
                        "A cryptographic hash function such as SHA-256 maps any sequence of bytes to a fixed-size digest, 256 bits written as 64 hexadecimal characters. Changing one byte of the input changes the digest completely, and nobody knows how to construct two different inputs with the same SHA-256 digest. Recording the digest of each raw file therefore lets anyone check, later, that the file has not changed by a single byte: recompute the digest and compare."
                        "\n\n"
                        "Be clear about what a match proves. It proves that the bytes are identical to those that were hashed. It does not prove that they were correct, that they came from the claimed source, or that the manifest was not rewritten along with the file; for that, keep the manifest where the data's users cannot edit it, or sign it. A mismatch, in turn, says only that something changed. In the code below an edited answer and a mere change of line endings from \\r\\n to \\n both fail the check, although the second leaves every value intact: saving a file again in another program can be enough."
                        "\n\n"
                        "Hash bytes, not text. The same characters encoded as UTF-8 and as latin-1 have different digests, so encode text explicitly, and hash the raw files exactly as they were received, before any parsing or cleaning."
                    ),
                },
                {
                    "title": "Counts that reconcile",
                    "body": (
                        "Row counts are the cheapest data-quality check there is, provided that they are recorded at every stage and that they add up. A collector that records only the final number cannot tell a source that shrank from a pipeline that lost rows. The Millbrook manifest records a chain:"
                        "\n\n"
                        "    declared 573 = raw 573 = 545 kept + 7 rejected + 21 superseded"
                        "\n\n"
                        "and then 530 of the 545 respondents in the March window. Each equality is a test. Raw against declared shows that pagination was complete. Raw against the sum of kept, rejected and superseded shows that validation and deduplication neither lost nor invented a record. The window count shows how much of the data the analysis uses."
                        "\n\n"
                        "Record the operational counts as well: 27 requests, of which 4 were retries after a 503 and none was refused with a 429. They describe how the collection went and help the next person plan theirs."
                        "\n\n"
                        "When a count does not reconcile, stop. A difference of one row is a valuable error message: it says that something you do not yet understand happened to your data, and it says so while the raw files are still there to find out what."
                    ),
                },
                {
                    "title": "Refreshes and comparability",
                    "body": (
                        "Most sources are collected more than once. Before comparing a new extract with an old one, compare their records. The questions are concrete. Was the same query sent, with the same parameters? Did the schema or the codebook change? Did the counts change by roughly what you expected? Which raw files are new, missing or different?"
                        "\n\n"
                        "Checksums answer the last question precisely. Comparing two manifests file by file, as the build notebook's diff_manifests does, lists the files added, removed and changed. In the notebook's refresh the source silently revised one answer that had already been published, and exactly one page, raw/page_005.json, changed. Without checksums the two extracts would have looked identical in size and row count."
                        "\n\n"
                        "A changed file is a prompt to investigate, not a verdict. Pages can change for harmless reasons, such as a different page size or a new field, and files can stay identical while their meaning changes, for example after a district boundary is redefined and the change is documented only on the publisher's website. That is why the record holds the query, the schema version and the limitations as well as the checksums. A refresh is comparable when you can explain every difference between the two records, and only then."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the Millbrook manifest at work",
                "body": (
                    "The manifest written in Step 7 of the build notebook lists 25 raw files, the 23 API pages and the census as HTML and as CSV, 99,089 bytes in all, from 292 bytes for the CSV to 4,323 for the largest page. It records the source and how access was obtained but not the token, the retrieval time 2024-04-02T09:00:15Z on the simulated clock, and the counts: 573 rows declared and received, 7 rejected, 21 superseded, 545 respondents and 530 in March, from 27 requests with 4 retries after a 503."
                    "\n\n"
                    "Saved to disk and read back, every file matches its checksum. Then a single character in raw/page_007.json is changed, a 2 becoming a 3 in one answer, as an analyst might quietly fix a value by hand. Verification names that file and no other: changed: raw/page_007.json. The file's size and row count are unchanged; only the checksum shows the edit."
                    "\n\n"
                    "A month later the collection is repeated, and in the meantime the source has revised one published answer. Comparing the two manifests reports one changed file, raw/page_005.json, and nothing added or removed. Before trusting any comparison between the two months, you know exactly which page to inspect, and why the same query returned different data."
                ),
            },
            "code": {
                "title": "A manifest that catches an edit and a re-save",
                "source": _CODE_MANIFEST,
                "explanation": (
                    "The manifest lists the two files with their sizes, 50 and 72 bytes, and here the first 16 characters of their SHA-256 digests. Verifying the unchanged files returns an empty list. Editing one answer from 4 to 5 reports changed: raw/page_001.json, and converting the CSV's line endings from \\r\\n to \\n reports changed: raw/census.csv although no value changed. The manifest itself can be fingerprinted as well, here c384bb71b4d177ec..., by hashing its JSON with sorted keys."
                ),
            },
            "practice": [
                "Add the Python and pandas versions to the source section of the manifest in Step 7 of the build notebook. Which values would differ on a classmate's computer, and why do they belong in the record anyway?",
                "Complete diff_manifests in Exercise 2 of the build notebook, then write a copy of crawl that passes limit=50 to polite_fetcher and use it for the refresh. What does the comparison report, and does it mean that the data changed?",
                "Write a function that checks that a manifest's counts reconcile, raw = kept + rejected + superseded, and run it on the Millbrook manifest and on a copy with one count altered.",
                "Write the limitations section of an acquisition record for a dataset you know, with at least three specific limitations.",
            ],
            "build_step": 7,
        },
    ],
    "references": [
        {"title": "Python csv module", "url": "https://docs.python.org/3/library/csv.html"},
        {"title": "Python json module", "url": "https://docs.python.org/3/library/json.html"},
        {"title": "Requests: quickstart", "url": "https://requests.readthedocs.io/en/latest/user/quickstart/"},
        {"title": "RFC 9309: Robots Exclusion Protocol", "url": "https://www.rfc-editor.org/rfc/rfc9309.html"},
        {"title": "Python html.parser module", "url": "https://docs.python.org/3/library/html.parser.html"},
        {"title": "Python urllib.robotparser module", "url": "https://docs.python.org/3/library/urllib.robotparser.html"},
        {"title": "Python sqlite3 module", "url": "https://docs.python.org/3/library/sqlite3.html"},
        {"title": "Python hashlib module", "url": "https://docs.python.org/3/library/hashlib.html"},
    ],
    "capstone": None,
    "notebook_title": "Acquiring and documenting data",
    "from_scratch": {
        "title": "Build a data collector with provenance",
        "summary": (
            "You build a complete data collector in plain Python: requests that read their token from the environment and never log it, cursor pagination with guards, a rate limit with retries and exponential backoff on a simulated clock, an HTML table parser and a reader for continental CSV files, schema and codebook validation, key-based deduplication with a bounded SQL extract, a provenance manifest with SHA-256 checksums, and a check of the collected sample against the census."
            "\n\n"
            "Collection is where many analyses quietly go wrong: a crawl that stopped after the first page, numbers divided by a thousand by the wrong separator, respondents counted twice, a raw file changed after the fact, a sample that does not look like the population. Writing each piece yourself shows you where to look. You need basic Python (functions, dictionaries and loops) and the lessons on APIs, file formats and provenance; nothing is downloaded and no network is used."
        ),
        "notebook": {
            "path": "data-collection/build_from_scratch.ipynb",
            "title": "Build it from scratch: a data collector with provenance",
            "description": (
                "A guided notebook in eight steps with 23 exercises, each checked against a hidden reference: it collects a simulated town's survey panel from a paginated, rate-limited API and its census from a web page and a CSV file, validates, deduplicates and documents the data with checksums, compares the panel with the census, and finally runs the whole collector on a second simulated town."
            ),
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Requests with the token kept out of the code",
                "goal": "Build reproducible request URLs, read the API token from the environment and fail clearly when it is missing, and redact secrets from everything that is logged or saved.",
                "you_write": [
                    "build_url(base, path, params)",
                    "auth_headers(env, name)",
                    "redact(text, secrets)",
                ],
                "check": "The first page's URL is https://api.millbrook.example/v1/responses?limit=25 with the empty cursor left out, a missing MILLBROOK_PANEL_TOKEN raises a KeyError that names the variable, and redact skips empty secrets, which str.replace would insert between every pair of characters.",
            },
            {
                "title": "Follow the cursor to the last page",
                "goal": "Parse each page's JSON envelope and follow next_cursor from the first page to the last, guarding against a repeated cursor and checking the rows collected against the declared total.",
                "you_write": [
                    "parse_page(body)",
                    "collect_pages(fetch_page, max_pages=1000)",
                ],
                "check": "23 pages deliver all 573 declared rows, a server whose cursor loops raises CollectionError, and the first page alone suggests 32.0% satisfied against 47.5% across all pages.",
            },
            {
                "title": "Polite requests: a rate limit, retries and backoff",
                "goal": "Space requests by a minimum interval, retry only 429 and 5xx responses, honouring Retry-After and backing off exponentially on a simulated clock, and give up at once on a bad token.",
                "you_write": [
                    "wait_needed(now, last_sent, min_interval)",
                    "retry_delay(status, headers, attempt, base=0.5, cap=8.0)",
                    "fetch_with_retries(send, request, clock, max_attempts=5)",
                ],
                "check": "Without a rate limit of its own the crawl needs 33 requests, 6 of them refused with 429, and 16.75 simulated seconds; with one request per 0.5 s it needs 27 requests, triggers no 429 and takes 14.75 seconds; a wrong token stops after 1 attempt with HTTP 401.",
            },
            {
                "title": "A census table from a web page and from a CSV file",
                "goal": "Parse the census table from HTML with an event-driven parser, convert formatted numbers, and read the semicolon-delimited CSV download with continental separators, checking each version against the other.",
                "you_write": [
                    "TableParser (a subclass of HTMLParser)",
                    "parse_number(text, thousands=',', decimal='.')",
                    "read_census_csv(raw, encoding='utf-8')",
                ],
                "check": "The page's census table has 8 rows and its districts add up to the Total row's 38,480 adults; the CSV and the HTML agree on all 24 counts; float('2.760') would give 2.76, and decoding the CSV as latin-1 would drop Étang Park and its 5,920 adults from a join.",
            },
            {
                "title": "Check every record against a schema and its codebook",
                "goal": "Check the type and the allowed values or pattern of every field against a schema built from the codebook, and set aside invalid records with their reasons instead of repairing them.",
                "you_write": [
                    "validate_record(record, schema)",
                    "split_valid(records, schema)",
                ],
                "check": "7 of the 573 rows are rejected, each with one stated problem; 20 valid rows answered 9 ('don't know'), and averaging the raw codes gives 3.477 instead of 3.275 for the 546 answers on the 1 to 5 scale.",
            },
            {
                "title": "One row per respondent, and a bounded SQL extract",
                "goal": "Keep the latest version of each response, in Python and with a SQLite upsert, and extract the March fieldwork with a parameterised query on a half-open window.",
                "you_write": [
                    "deduplicate(records, key='response_id', version='updated_at')",
                    "extract_window(conn, start, end)",
                ],
                "check": "The 566 valid rows hold 545 respondents, identical in Python and in SQLite, and 573 = 545 kept + 7 rejected + 21 superseded; the March window returns 530 respondents and leaves out 15 pilot answers.",
            },
            {
                "title": "A provenance manifest with checksums",
                "goal": "Fingerprint every raw file with SHA-256, write a manifest with the source, retrieval time, counts and limitations, and verify the files against it after a round trip to disk.",
                "you_write": [
                    "sha256_hex(data)",
                    "build_manifest(source, retrieved_at, files, counts, limitations)",
                    "verify_manifest(manifest, files)",
                ],
                "check": "The manifest lists 25 raw files, records 27 requests with 4 retried 503s, and contains no token; read back from disk every file matches, and changing one character in raw/page_007.json is reported as changed: raw/page_007.json.",
            },
            {
                "title": "Does the panel look like the town? A sampling-frame check",
                "goal": "Compare the panel's district mix with the census through representation ratios, and estimate the satisfied share with post-stratification weights, against the simulation's answer key.",
                "you_write": [
                    "shares(counts)",
                    "representation_ratios(sample_counts, population_counts)",
                    "post_stratified_estimate(group_estimates, population_counts)",
                ],
                "check": "Old Town and Riverside & Docks have representation ratios of 1.84 and Hillcrest 0.35; against a true 59.4%, the unweighted panel gives 48.4%, weighting by district 54.1% and weighting by district and age 56.3%, about 1.2 standard errors from the truth.",
            },
        ],
        "outcome": (
            "A collector that ran unchanged on the town it was built on and on a fresh one, collecting all 573 and 628 rows with no 429, reconciling every count and verifying its manifest on disk; weighting by district and age cut the panel's error from 11.0 to 3.2 points in the first town and from 8.7 to 0.6 points in the second, while a bias in why people joined would stay invisible to every check."
        ),
    },
}
