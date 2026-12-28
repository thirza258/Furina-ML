"""Course 8: Data Collection.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 8,
    "id": "data-collection",
    "title": "Data Collection",
    "level": "Fundamental",
    "track": "Data engineering",
    "description": (
        "Reliable analysis begins with data that someone else collected, exported or exposed "
        "through an interface. This course covers the main acquisition routes, the questions "
        "to ask about each one, and the documentation that makes an extract auditable and "
        "reusable."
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
        (
            "Data sources and provenance",
            "Provenance is the record of where a dataset came from, who produced it, when it was collected and what transformations it has undergone.",
            "A provenance note lets a reviewer reproduce the extract and judge whether the collection method supports the question.",
            "A downloaded CSV with no source URL or retrieval date cannot be audited, and it may no longer match the live source.",
        ),
        (
            "CSV and TSV files",
            "CSV and TSV store tabular data as delimited text, and unlike a database they leave encoding, delimiter, decimal separator and quoting conventions to each file.",
            "Specifying sep, encoding and decimal when reading a file correctly parses continental exports that use semicolons and comma decimals.",
            "Opening a UTF-8 file as latin-1 corrupts accented names and splits one category into several mojibake variants.",
        ),
        (
            "APIs and pagination",
            "An API exposes data through HTTP endpoints that return structured responses, often split across pages with a cursor or page parameter.",
            "Following the next cursor until the response is empty collects a complete extract instead of only the first page.",
            "Stopping after the first page biases a sample toward the most recent or highest-ranked records.",
        ),
        (
            "Authentication and secrets",
            "Authentication proves a client's identity with an API key, token or OAuth flow, and the credential must be kept out of code, notebooks and version control.",
            "Reading a token from an environment variable keeps it out of shared notebooks and commit history.",
            "Hard-coding a key in a notebook and publishing the rendered output leaks access even if the cell is later deleted.",
        ),
        (
            "Web tables and scraping etiquette",
            "Scraping extracts data from HTML, where tables are presentation markup rather than a stable data format, and it remains subject to site terms and robots rules.",
            "Checking robots.txt, the terms of service and a polite request rate before scraping reduces both legal risk and the chance of being blocked.",
            "Scraping at full speed with no delay overloads small servers and often triggers an IP ban that blocks later legitimate access.",
        ),
        (
            "Databases and SQL extracts",
            "A database stores structured records that you retrieve with SQL, either as a full extract or as a query filtered to the analysis window.",
            "Pulling only the needed columns and date range reduces transfer time and avoids loading operational history into memory.",
            "Running an unbounded SELECT * on a production table can slow the system and return far more rows than the analysis needs.",
        ),
        (
            "Survey and sensor data",
            "Survey data pair responses with question wording and sampling design, while sensor data arrive as time-stamped measurements with device and calibration metadata.",
            "Keeping question text and response options beside the coded values prevents a later analyst from misreading a 1-5 scale.",
            "Treating a sensor's raw readings as ground truth ignores drift, calibration error and gaps caused by device outages.",
        ),
        (
            "Documenting an acquisition",
            "An acquisition record documents the source, query or URL, retrieval time, row count, checksum, licence and known limitations of the collected data.",
            "Storing this record beside the raw file makes the extract auditable and tells a later analyst whether a refresh is comparable.",
            "Documenting only the final cleaned table loses the raw evidence needed to trace an unexpected value.",
        ),
    ],
    "references": [
        {"title": "Python csv module", "url": "https://docs.python.org/3/library/csv.html"},
        {"title": "Python json module", "url": "https://docs.python.org/3/library/json.html"},
        {"title": "Requests: quickstart", "url": "https://requests.readthedocs.io/en/latest/user/quickstart/"},
        {"title": "RFC 9309: Robots Exclusion Protocol", "url": "https://www.rfc-editor.org/rfc/rfc9309.html"},
    ],
    "capstone": None,
    "notebook_title": "Acquiring and documenting data",
}
