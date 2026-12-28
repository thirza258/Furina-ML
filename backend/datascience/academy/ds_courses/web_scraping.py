"""Course 24: Web Scraping.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 24,
    "id": "web-scraping",
    "title": "Web Scraping",
    "level": "Intermediate",
    "track": "Data engineering",
    "description": (
        "Acquire data from the web without breaking the site or the law. The course covers HTTP and HTML "
        "fundamentals, robust parsing, pagination, polite request behaviour, sessions, API-first "
        "alternatives, failure handling and reproducible storage, with an ethical frame that treats access "
        "as a privilege rather than a right."
    ),
    "prerequisites": [
        "Python Programming for Data Science or equivalent.",
        "Data Collection or equivalent.",
        "Basic familiarity with HTML, HTTP and the command line.",
    ],
    "prerequisite_courses": ["python-for-data-science", "data-collection"],
    "outcomes": [
        "Inspect an HTTP exchange and parse returned HTML with BeautifulSoup or lxml using stable selectors",
        "Handle pagination, sessions and rate limits without duplicating records or overwhelming a server",
        "Prefer a documented API and implement retries, backoff and failure logging when acquisition fails",
        "Store raw and parsed responses with provenance so a scrape can be audited and rerun responsibly",
    ],
    "lesson_topics": [
        (
            "HTTP and HTML basics",
            "An HTTP exchange pairs a request method, URL, headers and optional body with a response status, headers and content, while HTML is the markup that usually carries the data.",
            "Checking the status code, content type and response encoding before parsing distinguishes a successful page from an error page or a JSON payload.",
            "Parsing a response without checking its status code turns a 404 or 429 error page into empty or misleading records.",
        ),
        (
            "Parsing with BeautifulSoup and lxml",
            "BeautifulSoup and lxml build a navigable tree from HTML, tolerating malformed markup while exposing elements, attributes and text.",
            "lxml is fast for large documents, while BeautifulSoup's forgiving parser handles inconsistent legacy markup that would stop a stricter parser.",
            "Leaving the parser choice implicit can produce different trees across environments, so a selector that works locally returns nothing in production.",
        ),
        (
            "Selectors",
            "A selector identifies elements by tag, class, id, attribute or structural relationship, and its specificity determines how much page change it can survive.",
            "Selecting a product's price by a data attribute is more stable than selecting the fourth span inside a layout-specific div.",
            "Selectors tied to presentation classes or absolute DOM paths break at the next redesign and silently return nothing rather than raising an error.",
        ),
        (
            "Pagination",
            "Pagination splits a result set across pages linked by next-page controls, cursors or offset parameters.",
            "Following the site's next link until it disappears handles unknown page counts without guessing a total or hard-coding a limit.",
            "Incrementing a page parameter until an empty page appears can loop forever when the site serves the last page repeatedly, so cap and verify the cursor.",
        ),
        (
            "Rate limits and robots.txt",
            "Rate limits cap request frequency, and robots.txt states which paths a crawler may fetch and sometimes the crawl delay the operator requests.",
            "Reading robots.txt and spacing requests with a delay or token bucket avoids 429 responses and keeps a research crawler within the site's stated policy.",
            "Treating robots.txt as the only rule ignores terms of service, authentication boundaries and server capacity, which can still make a crawl unacceptable.",
        ),
        (
            "Sessions and cookies",
            "A session carries cookies and connection state across requests so the server can recognise a continuing interaction.",
            "A requests session reuses the connection and preserves consented preferences across paginated calls, reducing load and keeping the interaction consistent.",
            "Replaying a personal session cookie in shared code exposes an authenticated identity and can perform actions the scraper was never authorised to take.",
        ),
        (
            "API-first acquisition",
            "API-first acquisition uses a documented programmatic endpoint and its terms instead of parsing rendered pages.",
            "When a public data portal offers a JSON API with pagination and an explicit licence, consuming it is more stable and cheaper than scraping the same table from HTML.",
            "Assuming an API is unrestricted because it is public ignores authentication, quota and licence terms that still bind the client.",
        ),
        (
            "Legal and ethical constraints",
            "Legal and ethical constraints include terms of service, copyright, database rights, privacy law and the foreseeable harm of collecting or republishing personal data.",
            "Before scraping user profiles, check whether the data are personal, whether consent covers this use and whether the output could re-identify individuals even after names are removed.",
            "Removing a username column is not anonymisation when timestamps, locations and post histories still single out a person.",
        ),
        (
            "Retries and failure handling",
            "Retry logic repeats transient failures with bounded attempts and backoff, while distinguishing them from permanent errors that should not be retried.",
            "Retrying 429 and 503 responses with exponential backoff and jitter recovers from temporary throttling without synchronising every worker into a new burst.",
            "Retrying every error including 403 and 404 wastes requests, hides permission problems and can turn a correct refusal into a denial-of-service pattern.",
        ),
        (
            "Storing scraped data reproducibly",
            "Reproducible storage preserves the raw response, retrieval timestamp, request URL, status and parser version so the dataset can be audited and rebuilt.",
            "Writing each response to a content-addressed raw store before parsing lets an analyst re-parse with fixed code when a selector bug is found.",
            "Saving only the cleaned table discards the evidence needed to verify what the site returned and makes the acquisition impossible to reproduce.",
        ),
    ],
    "references": [
        {"title": "RFC 9110: HTTP Semantics", "url": "https://www.rfc-editor.org/rfc/rfc9110.html"},
        {"title": "RFC 9309: Robots Exclusion Protocol", "url": "https://www.rfc-editor.org/rfc/rfc9309.html"},
        {"title": "Beautiful Soup documentation", "url": "https://www.crummy.com/software/BeautifulSoup/bs4/doc/"},
        {"title": "Requests: HTTP for Humans documentation", "url": "https://requests.readthedocs.io/en/latest/"},
    ],
    "capstone": None,
    "notebook_title": "Acquiring a public dataset responsibly",
    "ethical_note": (
        "Treat a website as someone else's system: respect its terms of service and robots.txt, keep "
        "request rates well below what the server can bear, and identify your client so the operator can "
        "contact you. Do not collect personal data unless you have a lawful basis and a genuine need, and "
        "remember that a technically possible request is not automatically an acceptable one."
    ),
}
