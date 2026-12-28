"""Course 24: Web Scraping.

Every lesson is a detailed dict (see ``datascience.academy.ml_courses`` for the
format). The title, definition, application and pitfall of each lesson are
frozen: they key saved progress and the quiz, and ``tools/academy/frozen``
checks them. ``from_scratch`` is the guided build in
``notebooks/web-scraping/build_from_scratch.ipynb``: a polite scraper for a
simulated bookshop website, with no network access.
"""

from __future__ import annotations

SPEC = {
    'number': 24,
    'id': 'web-scraping',
    'title': 'Web Scraping',
    'level': 'Intermediate',
    'track': 'Data engineering',
    'description': (
        'Acquire data from the web without breaking the site or the law. The course covers HTTP and HTML '
        'fundamentals, robust parsing, pagination, polite request behaviour, sessions, API-first alternatives, '
        'failure handling and reproducible storage, with an ethical frame that treats access as a privilege rather '
        'than a right.'
    ),
    'prerequisites': [
        'Python Programming for Data Science or equivalent.',
        'Data Collection or equivalent.',
        'Basic familiarity with HTML, HTTP and the command line.',
    ],
    'prerequisite_courses': [
        'python-for-data-science',
        'data-collection',
    ],
    'outcomes': [
        (
            'Inspect an HTTP exchange and parse returned HTML with BeautifulSoup or lxml using stable selectors'
        ),
        (
            'Handle pagination, sessions and rate limits without duplicating records or overwhelming a server'
        ),
        (
            'Prefer a documented API and implement retries, backoff and failure logging when acquisition fails'
        ),
        (
            'Store raw and parsed responses with provenance so a scrape can be audited and rerun responsibly'
        ),
    ],
    'lesson_topics': [
        {
            'title': 'HTTP and HTML basics',
            'definition': (
                'An HTTP exchange pairs a request method, URL, headers and optional body with a response status, headers and '
                'content, while HTML is the markup that usually carries the data.'
            ),
            'application': (
                'Checking the status code, content type and response encoding before parsing distinguishes a successful page '
                'from an error page or a JSON payload.'
            ),
            'pitfall': (
                'Parsing a response without checking its status code turns a 404 or 429 error page into empty or misleading '
                'records.'
            ),
            'objectives': [
                (
                    'Read a request and a response field by field: method, URL, headers, status code, Content-Type with its '
                    'charset, validators and body.'
                ),
                (
                    'Decide from the status code and Content-Type whether to parse, follow, retry, record a page as gone or '
                    'stop, before any HTML is parsed.'
                ),
                (
                    'Use ETag and Last-Modified with If-None-Match and If-Modified-Since to recrawl a site, and measure what 304 '
                    'responses save and what they do not.'
                ),
            ],
            'sections': [
                {
                    'title': 'Anatomy of one exchange',
                    'body': (
                        'A scraper speaks HTTP, and every exchange is one request and one response. The request names a method, '
                        'almost always GET for scraping, a URL and a set of headers: Host, a User-Agent that should name your client '
                        'and give a contact address, Accept, and sometimes conditional headers that ask whether a stored copy is '
                        'still current. A GET has no body and is defined as safe: it asks for a representation and is not meant to '
                        'change anything on the server, which is why it may be repeated after a failure.\n'
                        '\n'
                        'The response starts with a three-digit status code, then headers, then the body. For the home page of the '
                        'bookshop in the build notebook the server answered:\n'
                        '\n'
                        '    200, Content-Type: text/html; charset=utf-8\n'
                        '\n'
                        '    ETag: "4ea140588150773c", Cache-Control: max-age=600\n'
                        '\n'
                        'followed by 877 bytes of HTML. Content-Type says what the bytes are and how the text is encoded, so that '
                        'you decode them correctly and send JSON to a JSON reader rather than to an HTML parser. The ETag '
                        'fingerprints this version of the page, and Cache-Control says it may be reused for 600 seconds. HTML is '
                        'only the format of the body: markup whose elements and attributes carry the data, and whose links, anchor '
                        'elements with an href attribute, lead to the rest of the site.'
                    ),
                },
                {
                    'title': 'Status codes decide what happens next',
                    'body': (
                        'The first digit of a status code gives the class of the answer, and a scraper needs a rule for every code '
                        'it may meet:\n'
                        '\n'
                        '- 200 OK: parse the body, but only after checking Content-Type; a JSON payload or a PDF needs another '
                        'reader, and an HTML page can still be an error page.\n'
                        '- 301, 302, 307 and 308: the page is elsewhere. Read the Location header, normalise it, and check it '
                        'against robots.txt and your scope again, because a redirect can lead to another host.\n'
                        '- 304 Not Modified: only ever an answer to a conditional request. There is no body; reuse the stored copy.\n'
                        '- 404 Not Found and 410 Gone: record the page as missing. 410 says the removal is intended and likely '
                        'permanent; 404 makes no such promise.\n'
                        '- 401 and 403: you are not allowed. Do not retry, and do not try to get round it.\n'
                        '- 429 Too Many Requests, defined in RFC 6585, and 503 Service Unavailable: slow down and try later, '
                        'honouring Retry-After.\n'
                        '- Other 5xx codes: a failure on the server, worth a bounded number of retries.\n'
                        '\n'
                        "A status code is necessary but not sufficient. The bookshop's soft 404 answers 200 with a page saying that "
                        'the book is no longer available, and only validation of the extracted record catches it.'
                    ),
                },
                {
                    'title': 'Conditional requests and freshness',
                    'body': (
                        'HTTP lets a client ask whether its copy is still current. A response can carry two validators: an ETag, an '
                        'opaque fingerprint of one version of the representation, and a Last-Modified date. The client stores them '
                        'and later sends If-None-Match with the ETag and If-Modified-Since with the date. If nothing has changed the '
                        'server answers 304 with no body; otherwise it sends 200 and the new page. When both headers arrive, RFC '
                        '9110 requires the server to ignore If-Modified-Since and use If-None-Match, because entity tags are the '
                        'more accurate validator; for If-None-Match the comparison is weak, so W/"abc" matches "abc".\n'
                        '\n'
                        'Freshness is a separate question, answered before any request is made. Cache-Control: max-age=N makes a '
                        'stored response reusable without asking for N seconds after it was received; no-cache allows storing but '
                        'requires revalidation before every reuse; no-store forbids storing. A cache therefore has three outcomes '
                        'for a URL: fresh, so no request at all; stale, so a conditional request; or nothing stored, so a plain GET. '
                        'In the build notebook one book page, sent with max-age 86400, cost a full download of 1955 bytes on the '
                        'first visit, no request an hour later, and a 304 with 0 bytes two days later.'
                    ),
                },
            ],
            'example': {
                'title': 'Worked example: what the week-2 recrawl costs',
                'body': (
                    'The build notebook crawls the bookshop on 6 May 2024 and again on 13 May, the second time starting from the '
                    "first crawl's cache. By then every stored page is stale, because book pages allow 86,400 seconds (one day) "
                    'and listing pages 600 seconds, so every page is requested again with its ETag in If-None-Match.\n'
                    '\n'
                    'The week-2 crawl visits 104 pages, four of them new books, and makes 115 requests, including robots.txt and '
                    '10 retries of transient 503 errors. Of the page fetches, 64 are answered 304 Not Modified, 35 send a full '
                    'page, three answer 410 Gone and one still fails with 503 after four attempts. The bytes received fall from '
                    '192,055, for the same crawl without a cache, to 77,021: a saving of 60%.\n'
                    '\n'
                    'The number of requests does not fall. A 304 is still a request: it waits its 2-second turn and counts '
                    "against the server's rate limit, so the crawl still takes minutes, not seconds. What the cache saves is "
                    'transfer and work on the server. The code below shows the same effect on 80 pages of which five change '
                    'during the week: 75 answers of 304, and 94% fewer bytes.'
                ),
            },
            'code': {
                'title': 'A conditional recrawl in miniature',
                'source': (
                    'import hashlib\n'
                    '\n'
                    'pages = {f"/book/{n}/": f"<html><h1>Book {n}</h1>{\'x\' * 1800}</html>" for n in range(1, 81)}\n'
                    'etag = lambda body: \'"\' + hashlib.sha256(body.encode()).hexdigest()[:12] + \'"\'\n'
                    '\n'
                    '\n'
                    'def serve(path, headers):\n'
                    '    body = pages[path]\n'
                    '    if headers.get("If-None-Match") == etag(body):\n'
                    '        return 304, {"ETag": etag(body)}, ""          # a 304 carries no content\n'
                    '    return 200, {"ETag": etag(body), "Content-Type": "text/html; charset=utf-8"}, body\n'
                    '\n'
                    '\n'
                    'cache = {path: serve(path, {}) for path in pages}     # week 1: every page in full\n'
                    'for n in (5, 12, 40, 41, 77):                         # during the week five pages change\n'
                    '    pages[f"/book/{n}/"] += "<p>Price changed</p>"\n'
                    '\n'
                    'sent, statuses = 0, {}\n'
                    'for path in pages:                                    # week 2: conditional requests\n'
                    '    status, headers, body = serve(path, {"If-None-Match": cache[path][1]["ETag"]})\n'
                    '    statuses[status] = statuses.get(status, 0) + 1\n'
                    '    sent += len(body.encode())\n'
                    'full = sum(len(body.encode()) for body in pages.values())\n'
                    'print("statuses:", statuses)\n'
                    'print(f"bytes sent: {sent:,} with validators, {full:,} without ({1 - sent / full:.0%} saved)")\n'
                    'print("requests: 80 either way; a 304 still costs a request and counts against the rate limit")\n'
                ),
                'explanation': (
                    "The toy server computes an ETag from each page's bytes and answers a matching If-None-Match with 304 and an "
                    'empty body. After five of the 80 pages change, the conditional recrawl prints statuses {304: 75, 200: 5}: '
                    'only the changed pages are sent, 9,244 bytes instead of 146,411, a 94% saving. The request count is 80 '
                    'either way, which is why a cache does not shorten a polite crawl.'
                ),
            },
            'practice': [
                (
                    "In Step 7 of the build notebook, call cache_update(ENTRY, 304, {}, '', START) and check that the stored "
                    'body is returned and stored_at renewed; then explain why a 304 that arrives with no stored entry must never '
                    'produce an empty page.'
                ),
                (
                    'Extend the toy server in the code example to honour If-Modified-Since when no If-None-Match is sent, and '
                    'confirm that a request carrying both headers is decided by the ETag alone.'
                ),
                (
                    "Count the statuses in the week-2 crawl's log (run2['log'] in the build notebook) and write, for each "
                    'status, what the scraper did with the page and why.'
                ),
                (
                    "Open your browser's developer tools on a site you use, reload a page, and find a 304 response and the ETag "
                    'or Last-Modified header that made it possible.'
                ),
            ],
            'build_step': 7,
        },
        {
            'title': 'Parsing with BeautifulSoup and lxml',
            'definition': (
                'BeautifulSoup and lxml build a navigable tree from HTML, tolerating malformed markup while exposing '
                'elements, attributes and text.'
            ),
            'application': (
                "lxml is fast for large documents, while BeautifulSoup's forgiving parser handles inconsistent legacy markup "
                'that would stop a stricter parser.'
            ),
            'pitfall': (
                'Leaving the parser choice implicit can produce different trees across environments, so a selector that '
                'works locally returns nothing in production.'
            ),
            'objectives': [
                (
                    'Explain how an event-driven parser such as html.parser becomes a tree builder with a stack of open elements.'
                ),
                (
                    'Predict how implied end tags, void elements and stray end tags shape a tree, and show why html.parser on '
                    'its own nests one paragraph inside another.'
                ),
                (
                    'Choose between the html.parser, lxml and html5lib parsers behind Beautiful Soup, name the parser explicitly '
                    'and record it with the data.'
                ),
            ],
            'sections': [
                {
                    'title': 'Events, a stack and a tree',
                    'body': (
                        "HTML arrives as text, and the first job is to turn it into a tree of elements. Python's html.parser does "
                        'half of that work. It reads the text and calls one method per event: handle_starttag with a tag name and '
                        'its attributes, handle_data with a run of text, handle_endtag with a tag name. Character references such as '
                        '&amp; arrive already decoded in the text. What it does not decide is which element contains which.\n'
                        '\n'
                        'A tree builder adds that decision with a stack of open elements:\n'
                        '\n'
                        '1. Start with a root node on the stack.\n'
                        '2. On a start tag, close any open element that this tag implicitly ends, create a node, append it to the '
                        'children of the node on top of the stack, and push it unless it is a void element.\n'
                        '3. On an end tag, find the nearest open element with that name and pop it together with everything opened '
                        'inside it; if none is open, ignore the end tag.\n'
                        '4. On text, append the string to the children of the node on top.\n'
                        '5. At the end of the document, close whatever is still open.\n'
                        '\n'
                        'Selectors work on the finished tree. A selector can only be as right as the tree it searches, which is why '
                        'the rules in step 2 matter more than any clever selector.'
                    ),
                },
                {
                    'title': 'What forgiving means',
                    'body': (
                        'Real pages are rarely valid HTML, and the HTML standard does not require them to be: it defines exactly how '
                        'a browser must repair them. Some end tags are optional by design. A new p element closes an open paragraph, '
                        'a new li closes the open list item, a new td or th closes the open cell, a new tr closes the open row, and '
                        'dt and dd close each other. Void elements such as img, br, meta and link never have content or an end tag. '
                        'An end tag with no matching open element is dropped.\n'
                        '\n'
                        'A parser that applies these rules is forgiving in a useful sense: it builds the tree a browser would build. '
                        'html.parser on its own applies none of them. Checked with Beautiful Soup 4.15, a paragraph reading one '
                        'followed by a paragraph reading two, with no end tags, becomes a paragraph nested inside another paragraph '
                        'with the html.parser backend, while the lxml and html5lib backends both produce two sibling paragraphs. The '
                        'difference matters to every selector that counts, such as the second paragraph of a block, or that asks for '
                        'direct children, and it is invisible in a browser, which always shows the repaired version.'
                    ),
                },
                {
                    'title': 'Choosing and pinning a parser',
                    'body': (
                        'Beautiful Soup is an interface, not a parser. It builds the same kind of navigable tree from one of three '
                        'parsers, named when the soup is made: html.parser from the standard library, which needs nothing installed; '
                        'lxml, a binding to the C library libxml2, which is the fastest and also recovers from broken markup; and '
                        'html5lib, written in pure Python and much slower, which implements the parsing algorithm of the HTML '
                        'standard and so builds the tree a browser would. lxml can also be used on its own, with XPath queries.\n'
                        '\n'
                        'Three habits follow from this.\n'
                        '\n'
                        '- Name the parser every time. When none is named, Beautiful Soup picks the best one installed and emits a '
                        'GuessedAtParserWarning, so the same notebook can build one tree on a laptop with lxml and another on a '
                        'server without it.\n'
                        '- Pin the versions of Beautiful Soup and of the parser in your requirements, so that the tree cannot change '
                        'underneath your selectors when a server is rebuilt.\n'
                        '- Record the parser and its version in the provenance of every dataset, next to the raw pages, so that a '
                        'later re-parse can reproduce the tree or change it on purpose.\n'
                        '\n'
                        "The build notebook's build_tree is a small forgiving tree builder over html.parser, with seven "
                        "implied-end-tag rules, enough for the bookshop's pages but far from the full algorithm."
                    ),
                },
            ],
            'example': {
                'title': "Worked example: the bookshop's product block",
                'body': (
                    "The bookshop's product block opens a paragraph for the author and never closes it, then opens the price "
                    'paragraph and closes it, then opens the stock and rating paragraphs without closing either. The code below '
                    'feeds a one-line version of this block to html.parser twice and reports, for each paragraph, its depth: how '
                    'many elements are open when it starts, counting the product div as 1.\n'
                    '\n'
                    'With events only, no implied end tag is applied. The price paragraph starts inside the author paragraph, at '
                    "depth 2. The stock paragraph is also at depth 2, because the price paragraph's end tag closed only the "
                    'price paragraph. The rating paragraph ends up at depth 3, inside the stock paragraph. A selector asking for '
                    'the paragraphs directly under the product div would find one paragraph instead of four, and the text of the '
                    'author paragraph would contain the price, the stock and the rating as well.\n'
                    '\n'
                    'With the single rule that a new p closes an open p, all four paragraphs start at depth 1, as siblings, '
                    "which is the tree a browser builds. The build notebook's build_tree applies this rule and six others; it is "
                    "what makes text_of return 'by Mara Ellison' for an author paragraph that was never closed."
                ),
            },
            'code': {
                'title': 'Depth of each paragraph, with and without implied end tags',
                'source': (
                    'from html.parser import HTMLParser\n'
                    '\n'
                    'HTML = (\'<div class="product_main"><h1>A Velvet Garden</h1><p class="author">by Odile Quayle\'\n'
                    '        \'<p class="price">£18.99</p><p class="stock">In stock<p class="rating">3 of 5</div>\')\n'
                    '\n'
                    '\n'
                    'class DepthReport(HTMLParser):\n'
                    '    def __init__(self, close_open_p):\n'
                    '        super().__init__()\n'
                    '        self.close_open_p, self.stack, self.report = close_open_p, [], []\n'
                    '\n'
                    '    def handle_starttag(self, tag, attrs):\n'
                    '        if self.close_open_p and tag == "p" and self.stack and self.stack[-1] == "p":\n'
                    '            self.stack.pop()                          # HTML: a new <p> closes an open <p>\n'
                    '        if tag == "p":\n'
                    '            self.report.append((dict(attrs)["class"], len(self.stack)))\n'
                    '        self.stack.append(tag)\n'
                    '\n'
                    '    def handle_endtag(self, tag):\n'
                    '        if tag in self.stack:                         # close it and everything opened inside it\n'
                    '            del self.stack[len(self.stack) - 1 - self.stack[::-1].index(tag):]\n'
                    '\n'
                    '\n'
                    'for rule in (False, True):\n'
                    '    parser = DepthReport(close_open_p=rule)\n'
                    '    parser.feed(HTML)\n'
                    '    print("implied end tags" if rule else "events only     ", parser.report)\n'
                ),
                'explanation': (
                    "The parser records each paragraph's class and the number of open elements when it starts. With events only "
                    "it prints [('author', 1), ('price', 2), ('stock', 2), ('rating', 3)]: the paragraphs nest inside one "
                    'another. With the single rule that a new p closes an open p it prints depth 1 for all four, the sibling '
                    'structure a browser builds. The end-tag handler pops the matching element and everything opened inside it, '
                    'as build_tree does.'
                ),
            },
            'practice': [
                (
                    'In Step 3 of the build notebook, remove "p" from CLOSED_BY, rebuild the tree of the ordinary book page and '
                    'print the outline of its product block: which paragraphs are now nested, and what does text_of return for '
                    'the author paragraph?'
                ),
                (
                    "Feed build_tree the partner template's list of dt and dd pairs without end tags and check that the price, "
                    'the ISBN and the stock become three separate dd elements.'
                ),
                (
                    'Write down which parser your own scraping code uses, its version, and where that is recorded; if the answer '
                    'is the default, name the parser explicitly.'
                ),
                (
                    'If Beautiful Soup is installed on your computer, parse the fragment from the code example with html.parser, '
                    'lxml and html5lib and compare the three trees; note which tree your selectors assume.'
                ),
            ],
            'build_step': 3,
        },
        {
            'title': 'Selectors',
            'definition': (
                'A selector identifies elements by tag, class, id, attribute or structural relationship, and its specificity '
                'determines how much page change it can survive.'
            ),
            'application': (
                "Selecting a product's price by a data attribute is more stable than selecting the fourth span inside a "
                'layout-specific div.'
            ),
            'pitfall': (
                'Selectors tied to presentation classes or absolute DOM paths break at the next redesign and silently return '
                'nothing rather than raising an error.'
            ),
            'objectives': [
                (
                    'Write selectors by tag, class word, attribute and position, and state what each one depends on in the page.'
                ),
                (
                    'Prefer anchors that other software relies on, such as schema.org microdata and data attributes, and add '
                    'explicit fallbacks for a second template.'
                ),
                (
                    'Detect silent selector failures with validation, check digits and field coverage instead of trusting output '
                    'that merely looks complete.'
                ),
            ],
            'sections': [
                {
                    'title': 'What a selector leans on',
                    'body': (
                        'A selector is a rule for finding elements, and every rule leans on something in the page. In CSS notation, '
                        'p.price_color leans on a tag and a class name; [itemprop=price] on an attribute; a[rel~=next] on one word '
                        'of a space-separated attribute; div.product_main > p:nth-of-type(2) on the layout, the second paragraph '
                        'directly inside the product block. An XPath expression can lean on the same things and also on text, such '
                        'as the table cell next to a header that reads ISBN.\n'
                        '\n'
                        'What predicts how long a selector keeps working is not how detailed it is but what it leans on, and who '
                        'else depends on that. Class names exist for styling and change with a redesign. Positions change whenever '
                        'anything is inserted above. A long path from the root breaks when any element along the way changes, so '
                        'adding detail usually makes a selector more fragile, not less. In CSS, specificity is a precise term with a '
                        'different meaning: the weight that decides which of two conflicting style rules applies to an element. It '
                        'says nothing about robustness.'
                    ),
                },
                {
                    'title': 'Anchors that last',
                    'body': (
                        'Some markup is maintained for machines, and that makes it the best place to anchor. Schema.org microdata '
                        'marks an element as an item with itemscope and itemtype and labels its parts with itemprop. On the '
                        "bookshop's pages the title carries itemprop name and the author itemprop author, and a meta element carries "
                        'itemprop price with the machine-readable value 18.99 in its content attribute, beside the displayed £18.99. '
                        'Search engines read this markup, so a shop has a reason to keep it correct through a redesign. Attributes '
                        "whose names begin with data-, such as data-book-id or data-stock, hold values for the site's own scripts "
                        'and change only when the scripts do. Labels in the visible text, such as a table header reading ISBN, are a '
                        'reasonable third choice.\n'
                        '\n'
                        'None of this is guaranteed. A page may carry no microdata at all, as the partner template in the build '
                        'notebook carries none, so extract_book tries the microdata first and falls back to class names (price, '
                        'isbn, by). Keep each fallback explicit, and record which path produced each value, so that a drift from one '
                        'path to the other shows up in your logs rather than in your results.'
                    ),
                },
                {
                    'title': 'Making silent failures loud',
                    'body': (
                        'Selectors fail quietly. One that matches nothing returns an empty list or None, and one that matches the '
                        'wrong element returns a plausible value. Three checks turn these into visible failures.\n'
                        '\n'
                        '- Validate every record: types, ranges and internal consistency. A price must parse and lie between £0.01 '
                        'and £10,000, a stock count must be a whole number, and a record needs an id.\n'
                        '- Use check digits where the data have them. A valid ISBN-13 satisfies Σ w_i d_i ≡ 0 (mod 10) with weights '
                        'w_i alternating 1 and 3. Changing one digit by δ changes the sum by δ or 3δ, never a multiple of 10, so '
                        'every single-digit error is caught; swapping neighbours a and b changes it by ±2(a − b), which escapes only '
                        'when a and b differ by 5.\n'
                        '- Track field coverage: the share of pages on which each field was found, crawl by crawl. A drop from 100% '
                        'to 0% for one field after a redesign is the clearest signal you will get.\n'
                        '\n'
                        'In the build notebook validation rejects 5 of the 85 book pages of week 1, among them a page with no book '
                        'on it and two ISBN typos, and a test of 12 neighbour swaps catches 11, missing only the swap of a 6 and a 1.'
                    ),
                },
            ],
            'example': {
                'title': 'Worked example: one redesign, three selectors',
                'body': (
                    'In week 2 the bookshop redesigns its travel pages: a paragraph advertising free delivery is inserted after '
                    "the author, and the price paragraph's class changes from price_color to price-now. The build notebook "
                    'fetches the travel book A Velvet Engine in both weeks and reads its price three ways.\n'
                    '\n'
                    'In week 1 all three selectors agree on £13.99. In week 2 the class selector finds nothing and returns None, '
                    'which is at least visible. The positional selector, the second paragraph of the product block, now returns '
                    "the promotion, 'Free UK delivery on orders over £25', and the price parser reads 2500 pence from it: a "
                    'plausible price, and wrong for every redesigned page. The microdata selector, the content of the meta '
                    'element with itemprop price, still returns 13.99.\n'
                    '\n'
                    'The notebook then re-reads the 14 redesigned pages kept in its raw store. The positional selector gets 0 of '
                    '14 prices right, all of them £25.00; extract_book, which reads the microdata, gets 14 of 14, without a '
                    'single new request. The 2500 is the dangerous result. It passes a range check of £0.01 to £10,000, and only '
                    "a comparison with last week's price or with a second source would expose it."
                ),
            },
            'code': {
                'title': 'Three selectors before and after a redesign',
                'source': (
                    'import re\n'
                    'from html.parser import HTMLParser\n'
                    '\n'
                    'V1 = (\'<div class="product_main"><h1 itemprop="name">A Velvet Engine</h1><p class="author">by Noor '
                    "Moreau</p>'\n"
                    '      \'<p class="price_color"><meta itemprop="price" content="13.99">£13.99</p><p class="availability">1 '
                    "left</p></div>')\n"
                    'V2 = V1.replace(\'</p><p class="price_color">\', \'</p><p class="promo">Free UK delivery on orders over '
                    '£25</p><p class="price-now">\')\n'
                    '\n'
                    '\n'
                    'class Flat(HTMLParser):                  # every element as [tag, attributes, text], in document order\n'
                    '    def __init__(self, html):\n'
                    '        super().__init__()\n'
                    '        self.elements = []\n'
                    '        self.feed(html)\n'
                    '\n'
                    '    def handle_starttag(self, tag, attrs):\n'
                    '        self.elements.append([tag, dict(attrs), ""])\n'
                    '    def handle_data(self, data):\n'
                    '        holder = next(e for e in reversed(self.elements) if e[0] != "meta")\n'
                    '        holder[2] += data\n'
                    '\n'
                    '\n'
                    'def pence(text):\n'
                    '    match = re.search(r"(\\d[\\d,]*)(?:\\.(\\d\\d))?", text or "")\n'
                    '    return int(match.group(1).replace(",", "")) * 100 + int(match.group(2) or 0) if match else None\n'
                    '\n'
                    '\n'
                    'for name, html in [("before", V1), ("after", V2)]:\n'
                    '    found = Flat(html).elements\n'
                    '    by_position = [e[2] for e in found if e[0] == "p"][1]                                  # "the second p"\n'
                    '    by_class = next((e[2] for e in found if "price_color" in e[1].get("class", "").split()), None)\n'
                    '    by_itemprop = next((e[1]["content"] for e in found if e[1].get("itemprop") == "price"), None)\n'
                    '    print(f"{name:6s} position: {pence(by_position)}, class: {pence(by_class)}, itemprop: '
                    '{pence(by_itemprop)}")\n'
                ),
                'explanation': (
                    'The snippet flattens two versions of a product block into a list of elements and applies three selectors. '
                    'Before the redesign all three give 1399 pence. After it, the positional selector reads the promotion and '
                    'parses it as 2500, the class selector returns None and the itemprop selector still gives 1399. Of the two '
                    'failures, only the None would raise an alarm on its own; the 2500 needs a cross-check.'
                ),
            },
            'practice': [
                (
                    'In Step 4 of the build notebook, write a field coverage report for snapshot: for each field, the share of '
                    'book pages on which extract_book found a value, in week 1 and in week 2. Which field would warn you first '
                    'if a redesign removed the microdata?'
                ),
                (
                    'Write a selector for the ISBN that uses the table header text ISBN instead of itemprop, with find_all and '
                    'text_of, and test it on the ordinary and the travel pages.'
                ),
                (
                    'Choose a valid ISBN-13 of your own, predict from the neighbouring digit pairs that differ by 5 which swaps '
                    'isbn13_valid will miss, and then check your prediction in the notebook.'
                ),
                (
                    'Pick a site you know and write two selectors for the same field, one by position and one by a meaningful '
                    'attribute; list the attributes the site publishes for search engines.'
                ),
            ],
            'build_step': 4,
        },
        {
            'title': 'Pagination',
            'definition': (
                'Pagination splits a result set across pages linked by next-page controls, cursors or offset parameters.'
            ),
            'application': (
                "Following the site's next link until it disappears handles unknown page counts without guessing a total or "
                'hard-coding a limit.'
            ),
            'pitfall': (
                'Incrementing a page parameter until an empty page appears can loop forever when the site serves the last '
                'page repeatedly, so cap and verify the cursor.'
            ),
            'objectives': [
                (
                    'Distinguish next-link, page-number, offset and keyset (cursor) pagination, and state what each assumes '
                    'about the data staying still.'
                ),
                (
                    'Follow rel=next links with a set of queued URLs and a page budget, and recognise a server that repeats its '
                    'last page or links a page to itself.'
                ),
                (
                    'Explain how insertions and deletions during a crawl duplicate or skip items under offset pagination, and '
                    'why keyset pagination does not.'
                ),
            ],
            'sections': [
                {
                    'title': 'Four ways to split a list',
                    'body': (
                        'A site that lists more items than fit on one page splits them, and the way it does so decides how you '
                        'should read them.\n'
                        '\n'
                        '- Next links: each page links to the following one, ideally marked with rel next, and the last page has no '
                        'such link. The client needs no arithmetic.\n'
                        '- Page numbers: page=1, page=2 and so on. The client must know or guess when to stop.\n'
                        '- Offsets: offset=20 with limit=10 asks for items 21 to 30 of the current ordering.\n'
                        '- Cursors: the server hands back a token for the next request, as the API in the Data Collection course '
                        "did. A keyset cursor, the most common kind, means 'the items after the last one you saw', such as those "
                        'with an id below 1234.\n'
                        '\n'
                        'Page numbers and offsets name a position in a list that may change while you read it; keyset cursors name a '
                        'place in the data itself. Next links can be either, depending on what the server puts into them, so look at '
                        'the URL a next link points to before deciding how far to trust it.'
                    ),
                },
                {
                    'title': 'How page loops happen',
                    'body': (
                        'Three behaviours of real servers make page-based crawls misbehave, and the bookshop in the build notebook '
                        'has all three.\n'
                        '\n'
                        'A server that clamps the page number serves the last page for any number beyond it. A loop that asks for '
                        'page after page until one comes back empty then never stops: on the bookshop it spends its whole cap of 20 '
                        "requests re-reading poetry's single page, and 20 requests on fiction's three. A next link can point to its "
                        "own page, as on the bookshop's science listing, so a crawler that follows next links one at a time without "
                        'memory loops for ever. And two different URLs, such as a first page with and without page=1, can serve the '
                        'same content.\n'
                        '\n'
                        'The guards are cheap. Keep a set of every normalised URL ever queued and never queue one twice; this alone '
                        'defuses the self-link. Stop at a page budget, so that an unexpected infinite space costs a bounded number '
                        "of requests. Compare what you collected with what the site declares, such as 'Page 2 of 3' or a total "
                        "count, and treat a mismatch as a failure. A fingerprint of each page's list of items catches the same "
                        'content behind different URLs.'
                    ),
                },
                {
                    'title': 'Lists that move while you read them',
                    'body': (
                        'Offsets assume that the list stands still between requests. Suppose a listing shows 25 items, newest first, '
                        '10 per page, and you have read page 1. Before you read page 2, a new item is added at the top. Every item '
                        'moves down one place, so the last item of page 1 is now the first item of page 2 and you read it twice. If '
                        'instead an item on page 1 is removed, every later item moves up one place: the item that used to open page '
                        '2 is now the last item of page 1, which you have already read, so it is skipped without any error. In '
                        'general, k insertions ahead of your position duplicate k items and k deletions skip k items.\n'
                        '\n'
                        "Keyset pagination avoids both problems. Instead of 'items 11 to 20' the client asks for 'the 10 items older "
                        "than the last one I saw', a condition on the data rather than on positions, so additions at the top and "
                        'deletions above the cursor cannot move the window. An item added during the crawl is not seen, but it is '
                        'not miscounted either, and the next crawl will find it. When a site offers only offsets, crawl promptly, '
                        'deduplicate by key, and compare the total with the declared count.'
                    ),
                },
            ],
            'example': {
                'title': "Worked example: reading the bookshop's listings",
                'body': (
                    'The bookshop shows 10 books per listing page. Its six categories hold 24, 17, 13, 15, 9 and 6 books, so the '
                    'expected number of listing pages is 3 + 2 + 2 + 2 + 1 + 1 = 11. Asked for page=99, the server sends the '
                    'last page again, and the science listing ends with a next link to itself.\n'
                    '\n'
                    'The naive approach in the build notebook asks for page=1, 2, 3 and so on until a page lists no books, with '
                    'a cap of 20 requests. It never sees an empty page: poetry costs 20 requests for 1 distinct page and fiction '
                    '20 requests for 3. Without the cap neither loop would end.\n'
                    '\n'
                    'Following rel next costs exactly one request per page: 1 for poetry and 3 for fiction. The full crawl in '
                    'Step 5 uses the same rule inside a frontier with a set of queued URLs. It visits 100 pages and stops with '
                    'an empty queue: the home page, the terms page, 11 listing pages, which matches the expected count, and 87 '
                    'book addresses, among them one redirect, one broken link and one soft 404. The science page that links to '
                    'itself is fetched once.'
                ),
            },
            'code': {
                'title': 'Offsets versus keysets while the list changes',
                'source': (
                    'items = [f"item-{n:02d}" for n in range(25, 0, -1)]      # newest first: item-25, item-24, ...\n'
                    '\n'
                    '\n'
                    'def offset_crawl(listing, event, size=10):\n'
                    '    seen = []\n'
                    '    for number in range(3):\n'
                    '        seen += listing[number * size:(number + 1) * size]\n'
                    '        if number == 0:                                   # something happens between page 1 and page 2\n'
                    '            listing = event(listing)\n'
                    '    return seen, listing\n'
                    '\n'
                    '\n'
                    'def keyset_crawl(listing, event, size=10):\n'
                    '    seen, last = [], None                                 # ask for the items older than the last one seen\n'
                    '    for number in range(3):\n'
                    '        seen += [x for x in listing if last is None or x < last][:size]\n'
                    '        last = seen[-1]\n'
                    '        if number == 0:\n'
                    '            listing = event(listing)\n'
                    '    return seen, listing\n'
                    '\n'
                    '\n'
                    'events = {"insertion": lambda rows: ["item-26"] + rows, "deletion": lambda rows: [x for x in rows if x != '
                    '"item-22"]}\n'
                    'for crawl in (offset_crawl, keyset_crawl):\n'
                    '    for name, event in events.items():\n'
                    '        seen, final = crawl(items, event)\n'
                    '        missed = sorted(set(final) - set(seen))\n'
                    '        print(f"{crawl.__name__:12s} {name:9s}: {len(seen)} rows, {len(seen) - len(set(seen))} duplicate, '
                    'missed {missed}")\n'
                ),
                'explanation': (
                    'Twenty-five items are read in three pages of 10 while, between page 1 and page 2, either a new item-26 '
                    'appears at the top or item-22 is removed. With offsets the insertion yields 26 rows with 1 duplicate, and '
                    'the deletion silently skips item-15. The keyset version asks for the items older than the last one seen: no '
                    'duplicate and nothing skipped, while the new item-26 is simply left for the next crawl.'
                ),
            },
            'practice': [
                (
                    "In Step 5 of the build notebook, read the 'Page N of M' text on every listing page the crawl fetched and "
                    'make the crawl raise an error when the number of pages followed for a category differs from M.'
                ),
                (
                    "Change naive_pages so that it stops when a page's list of titles repeats the previous page's, and count the "
                    'requests it now needs for poetry and for fiction.'
                ),
                (
                    'Modify the code example so that two items are inserted between pages 1 and 2, predict the number of '
                    'duplicates under offsets, and then run it.'
                ),
                (
                    'For an API you use, find out whether it paginates by page number, offset or cursor, and what its '
                    'documentation says about items added while you page through.'
                ),
            ],
            'build_step': 5,
        },
        {
            'title': 'Rate limits and robots.txt',
            'definition': (
                'Rate limits cap request frequency, and robots.txt states which paths a crawler may fetch and sometimes the '
                'crawl delay the operator requests.'
            ),
            'application': (
                'Reading robots.txt and spacing requests with a delay or token bucket avoids 429 responses and keeps a '
                "research crawler within the site's stated policy."
            ),
            'pitfall': (
                'Treating robots.txt as the only rule ignores terms of service, authentication boundaries and server '
                'capacity, which can still make a crawl unacceptable.'
            ),
            'objectives': [
                (
                    'Apply RFC 9309: choose the group for a product token, let the longest matching rule decide with ties going '
                    'to Allow, and handle the star wildcard and the end anchor.'
                ),
                (
                    "Identify where Python's urllib.robotparser departs from RFC 9309 and take the stricter answer when the two "
                    'disagree.'
                ),
                (
                    'Turn Crawl-delay, Request-rate and a floor of your own into a request schedule, and compare a fixed '
                    'interval with a token bucket.'
                ),
            ],
            'sections': [
                {
                    'title': 'Reading robots.txt as RFC 9309 says',
                    'body': (
                        'The Robots Exclusion Protocol was used informally for decades before RFC 9309 standardised it in 2022. A '
                        'robots.txt file is a sequence of groups. Each group starts with one or more User-agent lines and holds '
                        "Allow and Disallow rules, each a path pattern matched against the start of the URL's path and query.\n"
                        '\n'
                        "1. Choose the group whose user agent equals the crawler's product token, the name before the slash in its "
                        'user-agent string, compared case-insensitively; several such groups are combined. Only if none matches does '
                        'the group for the star agent apply.\n'
                        "2. Collect that group's rules whose pattern matches the path. A star in a pattern stands for any "
                        'characters, a dollar sign at its end anchors the match to the end of the path, and matching is '
                        'case-sensitive.\n'
                        '3. The longest matching pattern decides. If an Allow and a Disallow pattern are equally long, Allow wins. '
                        'If no rule matches, the path is allowed.\n'
                        '\n'
                        'The file itself, /robots.txt, is always allowed. If it cannot be fetched because of a 4xx answer, the '
                        'crawler may access anything; if the server fails with a 5xx error, the crawler must assume that everything '
                        'is disallowed. A cached copy should not be used for more than 24 hours, unless the file is unreachable. And '
                        'the RFC is explicit that these rules are not a form of access authorization.'
                    ),
                },
                {
                    'title': 'Where the standard library differs',
                    'body': (
                        "Python's urllib.robotparser predates RFC 9309, and on Python 3.12, where the build notebook checks it, it "
                        'differs in ways that change answers:\n'
                        '\n'
                        '- it applies the first rule in the file that matches, not the longest;\n'
                        '- it treats the star and the dollar sign inside a pattern as ordinary characters;\n'
                        '- it matches user agents by substring, so a group for greedybot also applies to a crawler called '
                        'notgreedybot;\n'
                        '- it accepts only whole seconds in Crawl-delay and silently ignores a value such as 0.5;\n'
                        '- it does not treat /robots.txt as implicitly allowed;\n'
                        '- when its own read method receives 401 or 403 it disallows everything, whereas RFC 9309 lets a crawler '
                        'access everything after any 4xx answer.\n'
                        '\n'
                        "On the bookshop's file, Disallow /catalogue/staff/ followed by Allow /catalogue/staff/picks/, the two "
                        'readings disagree about the staff picks page. RFC 9309 allows it, because the Allow pattern is longer; '
                        'robotparser refuses it, because the Disallow rule comes first. The build notebook fetches a URL only when '
                        'both readers allow it. Disagreements are rare, and taking the stricter answer costs little: here every '
                        'staff pick is also listed in its own category.'
                    ),
                },
                {
                    'title': 'From policy to schedule',
                    'body': (
                        "Crawl-delay is not part of RFC 9309; some crawlers honour it and some ignore it, but it is the operator's "
                        'stated wish, and so is Request-rate, written as requests per seconds, such as 1/5. A polite client takes '
                        'the largest of the delay, the seconds per request and a floor of its own, such as one second, and leaves '
                        'that interval between the end of one response and the next request.\n'
                        '\n'
                        'A fixed interval is the simplest schedule. A token bucket is the usual alternative: tokens drip in at a '
                        'rate of r per second up to a capacity of b, and each request spends one. It allows a burst of up to b '
                        'requests after a quiet spell while holding the long-run rate to r, so in any window of T seconds it sends '
                        'at most\n'
                        '\n'
                        '    b + r × T requests.\n'
                        '\n'
                        "Use a bucket only when the operator's policy allows bursts; a crawl delay asks for spacing, not for an "
                        'average. The interval also sets the cost of a crawl: at 2 seconds per request, 100 pages take at least 200 '
                        'seconds and a million pages more than three weeks. Collecting only the pages you need is part of being '
                        'polite.'
                    ),
                },
            ],
            'example': {
                'title': "Worked example: the bookshop's policy in numbers",
                'body': (
                    "The bookshop's robots.txt has two groups. The star group asks for Crawl-delay 2, disallows /cart/, "
                    '/account/, /search and /catalogue/staff/, and allows /catalogue/staff/picks/; a second group bans greedybot '
                    "from the whole site. Our crawler's product token, academy-scraper, has no group of its own, so the star "
                    'group applies.\n'
                    '\n'
                    'On the six paths checked in Step 2, our RFC 9309 reader and robotparser agree on five and disagree on the '
                    'staff picks page. In the full crawl five URLs are skipped: the basket, sign-in and search pages, the staff '
                    'picks page and one link to another host.\n'
                    '\n'
                    'fetch_interval returns 2.0 seconds, the larger of the crawl delay and our 1-second floor. Replaying the '
                    "crawl's 100 pages and robots.txt on fresh copies of the site shows what the interval buys. With no "
                    'interval, every request after the first arrives less than a second after the one before, the server answers '
                    "429 a hundred times, and the crawl needs 206 requests and 9.3 simulated minutes. At 1 second, the server's "
                    'own limit, there is no 429: 105 requests in 2.2 minutes. At the requested 2 seconds the same 105 requests '
                    'take 3.9 minutes, 1.7 minutes more than the fastest tolerated pace.'
                ),
            },
            'code': {
                'title': 'A fixed interval and a token bucket',
                'source': (
                    'import numpy as np\n'
                    '\n'
                    'rng = np.random.default_rng(5)\n'
                    'arrivals = np.sort(rng.uniform(0, 60, 90))           # 90 pages want fetching during one minute, in bursts\n'
                    '\n'
                    '\n'
                    'def fixed_interval(times, gap):\n'
                    '    sent, next_ok = [], 0.0\n'
                    '    for t in times:\n'
                    '        t = max(t, next_ok)\n'
                    '        sent.append(t)\n'
                    '        next_ok = t + gap\n'
                    '    return np.array(sent)\n'
                    '\n'
                    '\n'
                    'def token_bucket(times, rate, capacity):\n'
                    '    sent, tokens, last = [], capacity, 0.0\n'
                    '    for t in times:\n'
                    '        t = max(t, last)\n'
                    '        tokens = min(capacity, tokens + (t - last) * rate)\n'
                    '        if tokens < 1:                                # wait until a whole token has dripped in\n'
                    '            t += (1 - tokens) / rate\n'
                    '            tokens = 1.0\n'
                    '        tokens, last = tokens - 1, t\n'
                    '        sent.append(t)\n'
                    '    return np.array(sent)\n'
                    '\n'
                    '\n'
                    'for name, sent in [("fixed 2 s gap", fixed_interval(arrivals, 2.0)), ("bucket 0.5/s, 5 tokens", '
                    'token_bucket(arrivals, 0.5, 5))]:\n'
                    '    busiest = max(np.sum((sent >= s) & (sent < s + 10)) for s in sent)\n'
                    '    print(f"{name:22s} last request at {sent[-1]:6.1f} s, busiest 10 s: {busiest} requests, "\n'
                    '          f"mean wait {np.mean(sent - arrivals):5.1f} s")\n'
                ),
                'explanation': (
                    'Ninety page requests arrive at random during one minute. A fixed 2-second gap sends them evenly: never more '
                    'than 5 in any 10-second window, the last at 178.1 s. A token bucket refilling at 0.5 tokens per second with '
                    'a capacity of 5 has the same long-run rate but spends saved tokens in bursts: up to 10 requests in 10 '
                    'seconds, the bound b + rT, finishing at 170.1 s with a mean wait of 50.3 s instead of 58.0 s.'
                ),
            },
            'practice': [
                (
                    'In Step 2 of the build notebook, add a group for academy-scraper to a copy of ROBOTS_TXT that disallows '
                    "only /cart/, and check with rfc9309_allowed that the star group's rules no longer apply to our crawler."
                ),
                (
                    'Write a robots.txt on which rfc9309_allowed and robotparser disagree because of a star wildcard, and '
                    'confirm the disagreement in the notebook.'
                ),
                (
                    'Extend fetch_interval to accept Crawl-delay values with decimals by reading the line yourself, and decide '
                    'whether a value of 0.1 should ever lower your own floor.'
                ),
                (
                    'Read the robots.txt of three sites you use and note, for each, its groups, any Crawl-delay or Request-rate, '
                    'and whether a path you care about is allowed.'
                ),
            ],
            'build_step': 2,
        },
        {
            'title': 'Sessions and cookies',
            'definition': (
                'A session carries cookies and connection state across requests so the server can recognise a continuing '
                'interaction.'
            ),
            'application': (
                'A requests session reuses the connection and preserves consented preferences across paginated calls, '
                'reducing load and keeping the interaction consistent.'
            ),
            'pitfall': (
                'Replaying a personal session cookie in shared code exposes an authenticated identity and can perform '
                'actions the scraper was never authorised to take.'
            ),
            'objectives': [
                (
                    'Explain how Set-Cookie and Cookie headers let a stateless protocol recognise a returning client, and what '
                    'Domain, Path, Max-Age, Secure, HttpOnly and SameSite control.'
                ),
                (
                    'Separate what a client session object does for the server (carry cookies) from what it does for the client '
                    '(reuse connections and default headers).'
                ),
                (
                    'Recognise session identifiers in URLs, remove them during normalisation, and keep personal or logged-in '
                    'cookies out of shared code and outputs.'
                ),
            ],
            'sections': [
                {
                    'title': 'Cookies: memory for a stateless protocol',
                    'body': (
                        'HTTP itself is stateless: each request stands alone, and nothing in the protocol says that two requests '
                        'come from the same visitor. Cookies add that memory. A response sets a cookie with a Set-Cookie header, a '
                        'name and a value followed by attributes; the client stores it and sends it back in a Cookie header with '
                        'later requests to the same site. That is how a server recognises a returning client and keeps state such as '
                        'a basket, a language or a login.\n'
                        '\n'
                        'The attributes limit where and for how long a cookie travels:\n'
                        '\n'
                        '- Domain and Path: which hosts and paths receive it;\n'
                        "- Expires or Max-Age: when it is deleted; with neither, it is a session cookie, kept until the client's "
                        'session ends;\n'
                        '- Secure: send it only over HTTPS;\n'
                        '- HttpOnly: hide it from scripts running in a browser;\n'
                        '- SameSite: whether to send it with requests that start on other sites.\n'
                        '\n'
                        'A login cookie is a credential. Whoever holds its value is, to the server, the person who logged in, until '
                        'the cookie expires or the session is ended.'
                    ),
                },
                {
                    'title': 'Session objects in a scraper',
                    'body': (
                        "A client library's session object does two separate jobs. For the server, it keeps a cookie jar: cookies "
                        'set by one response are sent with the next request, so a site that records a currency or a consent choice '
                        'on the first page sees the same choice on the tenth. For the client, it keeps default headers, such as a '
                        'User-Agent with your contact address, and reuses open connections. The Requests documentation describes its '
                        'Session as persisting cookies across requests and using connection pooling, so that when you make several '
                        'requests to the same host the underlying TCP connection is reused. That saves connection set-up for both '
                        'sides, but it does not make the server recognise you; only the cookies do.\n'
                        '\n'
                        'For reproducible scraping, start each crawl with an empty cookie jar, accept only the cookies the site '
                        'needs in order to show its public pages, and log the names of the cookies you received, never their values, '
                        "in the provenance record. A crawl that depends on cookies left over from yesterday's run, or copied from "
                        'your browser, cannot be repeated by anyone else, and a crawl that stores cookie values in its outputs leaks '
                        'credentials.'
                    ),
                },
                {
                    'title': 'Session identifiers in URLs',
                    'body': (
                        'When a client refuses cookies, some sites put the session identifier into the URL instead, as a parameter '
                        'such as sid or a path parameter such as jsessionid. Every visit then produces a new set of addresses for '
                        'the same pages. For a crawler that compares URLs this is a trap: three visits to 84 pages produce 252 '
                        "different URLs, and the crawler fetches and stores every page three times, or keeps finding 'new' pages for "
                        'as long as it runs.\n'
                        '\n'
                        'The remedy belongs in normalisation. Identify the parameters that carry a session or tracking identifier, '
                        'by comparing the same link across two visits, and drop them before any URL is queued. In the build notebook '
                        "DROP_PARAMS lists sid and three utm_ tracking parameters. Of the 110 book links on the bookshop's six first "
                        'listing pages, 18 carry a sid and 17 carry utm_ parameters, and after normalisation the 110 links name 55 '
                        'pages. Keep such a list explicit and specific to one site: a parameter that is noise on one site selects '
                        'the content on another.'
                    ),
                },
                {
                    'title': 'Logged-in sessions',
                    'body': (
                        'Some data sit behind a login. Before scraping them, check that the terms allow automated access for your '
                        'purpose and that the account is meant to be used that way. Use a dedicated account rather than your '
                        'personal one, keep its credentials in the environment as the Data Collection course showed, and never '
                        'commit a cookie value, a cookie jar file or a notebook output that prints one. A session cookie replayed by '
                        'someone else acts as you, with all your permissions.\n'
                        '\n'
                        "A logged-in crawl can also do things a public one cannot. On badly designed sites, links such as 'delete', "
                        "'unsubscribe' or 'add to basket' are sometimes plain links that act when followed with a GET request, so a "
                        'crawler that follows every link while logged in can change data. Restrict a logged-in crawl to an '
                        'allow-list of URL patterns that only read, and stop it at the first page outside that list.'
                    ),
                },
            ],
            'example': {
                'title': 'Worked example: one site, three visits',
                'body': (
                    'A shop sends this header with its first page: session=7c1e9a; Path=/; Max-Age=1800; Secure; HttpOnly; '
                    "SameSite=Lax. Parsed with Python's http.cookies, the cookie is named session with the value 7c1e9a. It "
                    'applies to every path, lives for 1,800 seconds (30 minutes), travels only over HTTPS and is hidden from '
                    'browser scripts; SameSite=Lax withholds it from most requests that start on other sites. A scraper that '
                    'keeps it in a session object sends it back with every request for half an hour.\n'
                    '\n'
                    'Now suppose the scraper refuses cookies, and the shop falls back to putting the session identifier into its '
                    'links. Three crawls of the same 84 book pages, each with a new session, produce 84 × 3 = 252 different '
                    'URLs. A crawler comparing URLs would fetch every page three times and store three copies of each record; '
                    'dropping the sid parameter during normalisation brings the count back to 84.\n'
                    '\n'
                    'The bookshop in the build notebook does the same on a small scale. Of the 110 book links on its six first '
                    'listing pages, 18 carry a sid and 17 carry newsletter tracking parameters. normalise_url drops both, and '
                    'the 110 links become 55 pages.'
                ),
            },
            'code': {
                'title': 'Reading a cookie, and the cost of session ids in URLs',
                'source': (
                    'from http.cookies import SimpleCookie\n'
                    'from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit\n'
                    '\n'
                    'header = "session=7c1e9a; Path=/; Max-Age=1800; Secure; HttpOnly; SameSite=Lax"\n'
                    'cookie = SimpleCookie()\n'
                    'cookie.load(header)\n'
                    'morsel = cookie["session"]\n'
                    'print("value:", morsel.value, "| path:", morsel["path"], "| max-age:", morsel["max-age"],\n'
                    '      "| secure:", morsel["secure"], "| httponly:", morsel["httponly"], "| samesite:", morsel["samesite"])\n'
                    '\n'
                    '# A site that falls back to a session id in the URL when the client refuses cookies\n'
                    'urls = {f"https://shop.example/book/{n}/?sid={session:04x}{n:02d}" for session in (0x1A, 0x2B, 0x3C) for n '
                    'in range(1, 85)}\n'
                    '\n'
                    '\n'
                    'def without(url, names=("sid",)):\n'
                    '    parts = urlsplit(url)\n'
                    '    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if k not in names])\n'
                    '    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))\n'
                    '\n'
                    '\n'
                    'print(f"three visits produce {len(urls)} different URLs; without the sid parameter: {len({without(u) for u '
                    'in urls})}")\n'
                ),
                'explanation': (
                    'SimpleCookie parses the Set-Cookie header into a morsel whose attributes print as path /, max-age 1800, '
                    "secure True, httponly True and samesite Lax. The second part builds three visits' worth of book links that "
                    'carry a session parameter: 252 distinct URLs, which collapse to 84 once the sid parameter is removed, the '
                    'same rule that normalise_url applies in the build notebook.'
                ),
            },
            'practice': [
                (
                    'In Step 1 of the build notebook, call normalise_url on a link with ?sid= and on one with a path parameter '
                    'such as /book/x;jsessionid=AB12/, and decide what normalise_url would need in order to remove the second '
                    'kind.'
                ),
                (
                    "Copy three Set-Cookie headers from your browser's developer tools on a site you use, parse them with "
                    'http.cookies.SimpleCookie, and note which are session cookies and which persist, and for how long.'
                ),
                (
                    "Write a check that fails if any entry of the build notebook's run2['log'], or any saved notebook output, "
                    'contains a Cookie or Set-Cookie value, and run it.'
                ),
                (
                    'Explain in two sentences why connection reuse in a session object reduces the load on a server without '
                    'identifying you to it.'
                ),
            ],
            'build_step': 1,
        },
        {
            'title': 'API-first acquisition',
            'definition': (
                'API-first acquisition uses a documented programmatic endpoint and its terms instead of parsing rendered '
                'pages.'
            ),
            'application': (
                'When a public data portal offers a JSON API with pagination and an explicit licence, consuming it is more '
                'stable and cheaper than scraping the same table from HTML.'
            ),
            'pitfall': (
                'Assuming an API is unrestricted because it is public ignores authentication, quota and licence terms that '
                'still bind the client.'
            ),
            'objectives': [
                (
                    'Find out whether a site offers an API, and read its documentation and terms on authentication, quotas, '
                    'pagination and licence before writing a scraper.'
                ),
                (
                    'Estimate the requests, time and load of an HTML crawl and of an API for the same records.'
                ),
                (
                    'Reconcile two sources field by field, decide which is authoritative for each field, and record the decision '
                    'in the provenance.'
                ),
            ],
            'sections': [
                {
                    'title': 'Why an API usually wins',
                    'body': (
                        'An HTML page is written for people; an API is written for programs. When a site publishes both, the API '
                        'usually gives the same data with fewer surprises. Fields have names and types, such as a price in pence as '
                        "an integer rather than '£1,250.00' to be parsed. Pages are designed for paging. The format is documented "
                        'and versioned, so changes are announced rather than discovered. The terms of use, including the licence, '
                        'are usually stated next to the endpoint. It is also cheaper for both sides: one page of 50 JSON records '
                        'replaces a listing page and 50 detail pages, and the server does not render HTML, adverts and navigation '
                        'that you would throw away.\n'
                        '\n'
                        'An API is not always the better source. It may omit fields that the page shows, lag behind the page, be '
                        'rate-limited more tightly than the site, or require a registration that your project cannot obtain. The '
                        'rule is to look first, and to have a stated reason when you scrape instead.'
                    ),
                },
                {
                    'title': 'Finding an API and reading its terms',
                    'body': (
                        "Look in the obvious places first: a link labelled developers, API or data in the site's footer, an "
                        "open-data portal, a sitemap, or the documentation of the organisation that publishes the data. A browser's "
                        'developer tools show the requests a page makes, and many modern pages fill themselves from JSON endpoints '
                        'that you can see there. An endpoint found that way is not a published API, though: it can change without '
                        "notice, and the site's terms may forbid using it directly. Treat it as a reason to ask the operator, not as "
                        'permission.\n'
                        '\n'
                        "Before writing any code, read the API's terms and write down what they say about:\n"
                        '\n'
                        '- authentication: keys or tokens, and how they must be sent;\n'
                        '- quotas and rate limits, and how the API reports them, often with 429 and Retry-After;\n'
                        '- pagination and the largest page size;\n'
                        '- the licence of the data and the attribution it requires;\n'
                        '- what you may store, for how long, and whether you may republish it.'
                    ),
                },
                {
                    'title': 'Two sources, one dataset',
                    'body': (
                        'When you have both an API and pages, use each to check the other. Match records by a stable key, compare '
                        'them field by field, and look at every difference before deciding what it means. Differences come in a few '
                        'kinds: a parsing error on your side, a typo or a stale value on one side, a different definition (a price '
                        'with or without tax, stock counted per shop or overall), or a record that changed between the two requests.\n'
                        '\n'
                        'Then decide, field by field, which source is authoritative, and write the decision into the provenance '
                        'record. Mixing sources silently, taking whatever arrived last, produces a dataset that nobody can reproduce '
                        'or explain.\n'
                        '\n'
                        'In the first exercise of the build notebook the API and the crawl agree on every field of 84 books except '
                        'two ISBNs. The pages of HL-0001 and HL-0004 show their ISBN with two neighbouring digits swapped, which '
                        'validate_book rejected, while the API returns valid ISBNs. For ISBNs, the API is the authoritative source.'
                    ),
                },
            ],
            'example': {
                'title': 'Worked example: the same catalogue, two ways',
                'body': (
                    "The bookshop's catalogue of 84 books can be collected in two ways. The HTML crawl in the build notebook "
                    'fetches robots.txt, the home page, the terms page, 11 listing pages and 87 book addresses: 105 requests '
                    'including 4 retries, 188,774 bytes and 3.8 simulated minutes at the requested 2 seconds per request. The '
                    'API returns 50 records per page, so the same 84 books fit in 2 pages: 3 requests in the notebook, because '
                    'one answered 503 and was retried.\n'
                    '\n'
                    'The code below generalises the count. With 10 books per listing page and one page per book, an HTML crawl '
                    'of n records needs 1 + ⌈n/10⌉ + n requests, against ⌈n/50⌉ for the API. For 84 records that is 94 requests '
                    'against 2; for 100,000 records it is 110,001 against 2,000, or about 61 hours against 1.1 hours at one '
                    'request every 2 seconds. The ratio settles at 55 because each API page replaces 50 detail pages and 5 '
                    'listing pages. The model leaves out retries and the category structure that gives the real crawl 11 listing '
                    'pages rather than 9, but the order of magnitude is the point: for the operator, the API is the polite '
                    'option as well as the cheap one.'
                ),
            },
            'code': {
                'title': 'Requests for an HTML crawl and for an API',
                'source': (
                    'import math\n'
                    '\n'
                    'interval = 2.0                                       # seconds between requests, from Crawl-delay\n'
                    'for records in (84, 1_000, 100_000):\n'
                    '    html = 1 + math.ceil(records / 10) + records      # home page, listing pages of 10, one page per record\n'
                    '    api = math.ceil(records / 50)                     # JSON pages of 50 records\n'
                    '    print(f"{records:>7,} records: HTML {html:>7,} requests ({html * interval / 3600:6.2f} h), "\n'
                    '          f"API {api:>5,} requests ({api * interval / 3600:5.2f} h), ratio {html / api:5.1f}")\n'
                ),
                'explanation': (
                    'The snippet counts requests for an HTML crawl (a home page, listing pages of 10 and one page per record) '
                    'and for an API with pages of 50, and converts them to hours at 2 seconds per request. For 84 records it '
                    'prints 94 requests against 2; for 100,000 records 110,001 requests (61.11 hours) against 2,000 (1.11 '
                    'hours), a ratio of 55.'
                ),
            },
            'practice': [
                (
                    "Complete Exercise 1 of the build notebook, then change one price in the API's records before comparing and "
                    'check that api_mismatches reports exactly that field and nothing else.'
                ),
                (
                    'For a public dataset you might scrape, find out whether its publisher offers an API or a bulk download, and '
                    'record its licence, its quota and how it paginates.'
                ),
                (
                    'Extend the code example to add retries at a 4% failure rate and the bytes transferred, assuming 2 KB per '
                    'HTML page and 20 KB per API page.'
                ),
                (
                    'Write the provenance note for the bookshop dataset that states which source is authoritative for each of '
                    'the six fields in FIELDS, and why.'
                ),
            ],
        },
        {
            'title': 'Legal and ethical constraints',
            'definition': (
                'Legal and ethical constraints include terms of service, copyright, database rights, privacy law and the '
                'foreseeable harm of collecting or republishing personal data.'
            ),
            'application': (
                'Before scraping user profiles, check whether the data are personal, whether consent covers this use and '
                'whether the output could re-identify individuals even after names are removed.'
            ),
            'pitfall': (
                'Removing a username column is not anonymisation when timestamps, locations and post histories still single '
                'out a person.'
            ),
            'objectives': [
                (
                    'Name the kinds of rule that can bind a scrape (terms of service, copyright, database rights, data '
                    'protection, technical barriers) and the questions to settle before collecting.'
                ),
                (
                    'Measure re-identification risk as the share of records that are unique on their quasi-identifiers, and '
                    'explain why removing names does not anonymise.'
                ),
                (
                    'Keep a per-record licence log, export only what a reviewed licence allows, and practise data minimisation '
                    'by not collecting fields the question does not need.'
                ),
            ],
            'sections': [
                {
                    'title': 'Rules that apply even when the request succeeds',
                    'body': (
                        'A server that answers 200 has not given permission for every use of what it sent. Several kinds of rule can '
                        'apply at once, and they differ between countries, so treat this as a list of questions for your '
                        "organisation's legal advisers, not as legal advice.\n"
                        '\n'
                        '- Terms of service: a contract the site offers its users; many restrict automated access, volume or reuse.\n'
                        '- Copyright: protects original expression such as reviews, descriptions and photographs. Isolated facts '
                        'such as a price are generally not protected, but an original selection or arrangement of them can be.\n'
                        '- Database rights: in the European Union and the United Kingdom a separate right protects databases that '
                        'required substantial investment against the extraction of substantial parts.\n'
                        '- Data protection law: information relating to an identifiable person is personal data, which needs a '
                        'lawful basis, a stated purpose and limits on what is kept and for how long.\n'
                        '- Technical barriers: RFC 9309 says that robots.txt rules are not a form of access authorization, and '
                        'getting round a login, a paywall or a block is a different matter from reading a public page.\n'
                        '\n'
                        'Write down which of these you checked, how and with whom, before the first request.'
                    ),
                },
                {
                    'title': 'Personal data and re-identification',
                    'body': (
                        "Data protection law, such as the EU's General Data Protection Regulation, defines personal data as "
                        'information relating to an identified or identifiable natural person, and identifiable is the important '
                        'word. Removing a name does not make a record anonymous if what remains still singles a person out. A '
                        'combination of ordinary attributes, such as a town, a date and an item, can be unique, and a unique '
                        'combination can be linked to another source that carries the name. Such attributes are called '
                        'quasi-identifiers. Pseudonymised data, which can be linked back to a person with extra information such as '
                        'a key, also remain personal data.\n'
                        '\n'
                        'A simple measure of the risk is the share of records that are unique on the quasi-identifiers you keep. If '
                        'every combination is shared by at least k records, each record hides among k; this is the idea behind '
                        'k-anonymity. A record with k = 1 is exposed. In the second exercise of the build notebook, the 126 reviews '
                        "on the bookshop's pages are 0% unique by town alone, but 84% unique by town and day, and 100% unique by "
                        'town, day and book.'
                    ),
                },
                {
                    'title': 'Licences and the licence log',
                    'body': (
                        'A licence answers the question that robots.txt does not ask: what may you do with what you fetched? Some '
                        'pages state it in machine-readable form, with a link whose rel is license; others in their terms, in a '
                        'footer, or not at all. The Creative Commons Attribution 4.0 licence (CC BY 4.0), for instance, allows '
                        'copying, adapting and redistributing, commercially or not, provided you give appropriate credit, link to '
                        'the licence and indicate changes.\n'
                        '\n'
                        'Record a licence for every record, not one for the dataset, because one site can carry several: the '
                        "bookshop's own listings point to CC BY 4.0 and its partner's listings to terms that forbid republication. "
                        'Then let a policy reviewed by a person decide what may be exported, and hold everything else back by '
                        'default. A record with no licence, or with a licence nobody has read, is not exportable. In the build '
                        'notebook split_by_licence exports 75 of the 80 valid week-2 records with an attribution line and holds back '
                        'the 5 partner listings.'
                    ),
                },
                {
                    'title': 'Collect less',
                    'body': (
                        'The simplest protection is data you never collected. Data minimisation, a principle of data protection law, '
                        'asks you to collect only what your purpose needs. A study of second-hand book prices needs titles, prices, '
                        "stock and dates; it does not need reviews or reviewers' names, so the build notebook's extractor never "
                        'reads them, and its provenance record says so in a not_collected entry.\n'
                        '\n'
                        'Minimisation also limits harms you cannot foresee. A field that was never collected cannot leak, cannot be '
                        'demanded in litigation, cannot be joined with another source and cannot be reused by a colleague for a '
                        'purpose nobody agreed to. When a field might be useful later, ask whether you could justify collecting it '
                        'to the people it describes; if not, leave it on the page. Decide in advance how long you will keep raw '
                        'pages, which may contain personal data even when your extracted records do not, and delete them on that '
                        'schedule.'
                    ),
                },
            ],
            'example': {
                'title': 'Worked example: what the bookshop dataset may contain',
                'body': (
                    'The week-2 snapshot in the build notebook holds 80 valid records. Every one came from a page that '
                    "robots.txt allowed, yet they fall under two licences: 75 point to CC BY 4.0 and 5, the partner dealer's "
                    'antiquarian listings, point to partner terms that forbid republication. split_by_licence exports the 75 '
                    "with the attribution line 'Catalogue data from Harbour Lane Books, licensed under CC BY 4.0' and holds back "
                    'the 5 with their reason. Had a page stated no licence, or one nobody had reviewed, it would have been held '
                    'back too.\n'
                    '\n'
                    'The pages also carry 126 reviews, each signed with an initial, a surname, a town and a date. The scraper '
                    'never extracts them. Exercise 2 shows what dropping the names would have achieved: by town alone no review '
                    'is unique, but the town and the day single out 84% of the reviews, the town and the book 86%, and the town, '
                    'the day and the book together all of them. Anyone who knows that a neighbour in Ripon reviewed a particular '
                    'book could find that review and read whatever else it reveals. For a study of prices, not collecting '
                    'reviews costs nothing.'
                ),
            },
            'code': {
                'title': 'How quickly ordinary attributes become unique',
                'source': (
                    'import numpy as np\n'
                    'from collections import Counter\n'
                    '\n'
                    'rng = np.random.default_rng(8)\n'
                    'towns = ["Leeds", "Hull", "Bath", "Truro", "Perth", "Ely", "Wells", "Ripon"]\n'
                    'reviews = [{"town": towns[rng.integers(8)], "day": int(rng.integers(1, 91)), "book": int(rng.integers(1, '
                    '85)),\n'
                    '            "hour": int(rng.integers(0, 24))} for _ in range(400)]\n'
                    '\n'
                    '\n'
                    'def unique_share(rows, keys):\n'
                    '    counts = Counter(tuple(row[k] for k in keys) for row in rows)\n'
                    '    return sum(counts[tuple(row[k] for k in keys)] == 1 for row in rows) / len(rows)\n'
                    '\n'
                    '\n'
                    'for keys in (["town"], ["town", "book"], ["town", "day"], ["town", "day", "hour"]):\n'
                    '    print(f"names removed, unique by {\' + \'.join(keys):18s}: {unique_share(reviews, keys):6.1%}")\n'
                ),
                'explanation': (
                    'Four hundred synthetic reviews are drawn with a town, a day in a 90-day period, one of 84 books and an hour '
                    'of the day. With the names removed, no review is unique by town alone, but 60.5% are unique by town and '
                    'book, 57.5% by town and day, and 96.5% by town, day and hour. Each added attribute multiplies the number of '
                    'possible combinations, and uniqueness follows.'
                ),
            },
            'practice': [
                (
                    'In Step 9 of the build notebook, add a reviewed entry for a third licence to LICENCE_POLICY, give one '
                    'record that licence, and check that split_by_licence moves it from held back to export.'
                ),
                (
                    'Run unique_share from Exercise 2 on the reviews with the day replaced by its month, and then with the town '
                    'replaced by its first letter: which generalisation lowers the unique share more?'
                ),
                (
                    'Write the list of legal questions (terms, copyright, database rights, personal data, technical barriers) '
                    'for a site you might scrape, with the answer you found for each and where you found it.'
                ),
                (
                    'List the fields your last data-collection project gathered and mark each as needed or not needed for its '
                    'question.'
                ),
            ],
            'build_step': 9,
        },
        {
            'title': 'Retries and failure handling',
            'definition': (
                'Retry logic repeats transient failures with bounded attempts and backoff, while distinguishing them from '
                'permanent errors that should not be retried.'
            ),
            'application': (
                'Retrying 429 and 503 responses with exponential backoff and jitter recovers from temporary throttling '
                'without synchronising every worker into a new burst.'
            ),
            'pitfall': (
                'Retrying every error including 403 and 404 wastes requests, hides permission problems and can turn a '
                'correct refusal into a denial-of-service pattern.'
            ),
            'objectives': [
                (
                    'Classify responses into retry (429, 500, 502, 503, 504), follow (3xx) and stop (400, 401, 403, 404, 410), '
                    'with a bounded number of attempts.'
                ),
                (
                    'Compute exponential backoff with full jitter, combine it with Retry-After in both of its forms, and explain '
                    'how jitter spreads synchronised retries.'
                ),
                (
                    'Report a fetch that still fails after its last attempt as unknown rather than removed, with an '
                    'attempt-by-attempt log.'
                ),
            ],
            'sections': [
                {
                    'title': 'Which failures deserve another try',
                    'body': (
                        'A retry is worth making only when the same request could succeed later. Rate limiting (429) and the server '
                        'errors 500, 502, 503 and 504 usually describe a passing state: an overloaded server, a restarting process, '
                        'a proxy that lost contact with the server behind it. Network timeouts and dropped connections belong to the '
                        'same group. GET requests are safe to repeat because they are not meant to change anything on the server.\n'
                        '\n'
                        'Other answers are final. 400 says the request is malformed, 401 and 403 that you are not allowed, 404 and '
                        '410 that the page is not there; repeating them changes nothing and, at scale, looks like an attack. '
                        'Redirects (301, 302, 307, 308) are not failures: follow them, a limited number of times, after checking the '
                        'new address against robots.txt and your scope.\n'
                        '\n'
                        'Bound everything. A maximum number of attempts per request, four in the build notebook, and a budget for '
                        'the whole crawl, such as stopping when more than one request in ten has failed recently, turn an outage '
                        'into a short, logged interruption instead of a storm of retries. Client libraries often do not retry at all '
                        'unless told to; the Requests documentation, for example, states that it does not retry failed connections '
                        'by default.'
                    ),
                },
                {
                    'title': 'Backoff with full jitter',
                    'body': (
                        'After the k-th failure of a request, counting from k = 0, exponential backoff waits a time whose ceiling '
                        'doubles with each failure, up to a cap:\n'
                        '\n'
                        '    ceiling_k = min(cap, base × 2^k)\n'
                        '\n'
                        'With a base of 1 second and a cap of 30 seconds the ceilings are 1, 2, 4, 8, 16, 30, 30 seconds and so on. '
                        'Waiting exactly the ceiling has a flaw: clients that failed together, because the server failed for all of '
                        'them at once, retry together at 1, 2 and 4 seconds and hit the recovering server in synchronised waves. '
                        'Full jitter draws the wait at random below the ceiling:\n'
                        '\n'
                        '    wait_k = U × ceiling_k, with U drawn uniformly from [0, 1)\n'
                        '\n'
                        'so the expected wait is half the ceiling and the retries spread over the whole interval. If the server '
                        'sends Retry-After, as a number of seconds or as an HTTP date, it knows its own state better than any '
                        'formula, so wait at least that long: max(wait_k, Retry-After). In the build notebook the random number is '
                        'passed into backoff_delay from a seeded generator, so that every run and every test is reproducible.'
                    ),
                },
                {
                    'title': 'Spacing and backoff together',
                    'body': (
                        "Backoff handles failures and spacing handles normal traffic, and the two interact. The build notebook's "
                        'polite_get keeps a next_ok time, the end of the last response plus the interval, and every attempt waits '
                        'for it, so a backoff shorter than the interval changes nothing. With an interval of 2 seconds and two 503 '
                        'failures, requests leave at 1.0, 3.2 and 5.4 seconds: the backoffs, under 1 and under 2 seconds, end before '
                        'the next slot opens. After a 429 with Retry-After 5, the retry leaves 5 seconds after the answer arrived.\n'
                        '\n'
                        "Without spacing, the same retry rules produce the worst of both worlds. Replaying the crawl's 100 pages "
                        'with no interval, the server answers 429 to every request after the first, the fetcher waits the 5 seconds '
                        'it is told each time, and the crawl needs 206 requests and 9.3 simulated minutes, against 105 requests and '
                        '3.9 minutes at 2 seconds. Retrying correctly does not make up for sending too fast in the first place.'
                    ),
                },
                {
                    'title': 'Reporting failures honestly',
                    'body': (
                        'A request that still fails after its last attempt has an outcome, and the outcome must be recorded, not '
                        'hidden. Log every attempt with its URL, time, status, wait and attempt number. Keep the last good copy of '
                        'the page in the cache, but do not present it as current. And in every summary, keep what you know apart '
                        'from what you do not.\n'
                        '\n'
                        'The week-2 crawl in the build notebook shows why. Three books answered 410 Gone: those are removals. One '
                        'page, HL-0027, answered 503 on four attempts in a row. A scraper that treated every missing record as '
                        "removed would report four withdrawals; diff_snapshots reports three removals and one unknown. Next week's "
                        "crawl may find the book still on sale or gone; until then the honest statement is 'not checked this week'. "
                        'Repeated unknowns are a signal in their own right: a page that fails week after week may have moved, or the '
                        'site may be blocking you.'
                    ),
                },
            ],
            'example': {
                'title': 'Worked example: a week of failures',
                'body': (
                    'In the week-2 crawl of the build notebook the server answered 503 eleven times. Seven were transient: each '
                    'was retried after a backoff and the page arrived on the next attempt. The other four were all for the same '
                    'page, HL-0027, which failed on every attempt; after the fourth, polite_get returned the 503 and the crawl '
                    'moved on. That makes 10 retries, so the crawl needed 115 requests for 104 pages and robots.txt.\n'
                    '\n'
                    'The waits follow the formula. With a base of 1 second, the ceilings for the first three failures are 1, 2 '
                    'and 4 seconds, so a page that keeps failing spends at most 7 seconds in backoff before its fourth attempt, '
                    '3.5 seconds on average, plus the 2-second spacing before each attempt, which dominates here. When the '
                    "server sends Retry-After, as the bookshop's 503 answers do, with either 2 seconds or a date a few seconds "
                    'ahead, that value is a floor on the wait.\n'
                    '\n'
                    'At the end, HL-0027 is reported as unknown, not removed, and its last good copy from week 1 stays in the '
                    'cache while the log shows that it was not refreshed. The code below shows why jitter matters when many '
                    'clients fail at the same moment.'
                ),
            },
            'code': {
                'title': 'Synchronised retries with and without jitter',
                'source': (
                    'import numpy as np\n'
                    '\n'
                    'rng = np.random.default_rng(9)\n'
                    'clients, base, cap = 200, 1.0, 30.0                 # 200 clients all fail at t = 0 and retry four times\n'
                    '\n'
                    '\n'
                    'def retry_times(jitter):\n'
                    '    times = []\n'
                    '    for _ in range(clients):\n'
                    '        t = 0.0\n'
                    '        for attempt in range(4):\n'
                    '            ceiling = min(cap, base * 2 ** attempt)    # 1, 2, 4, 8 seconds\n'
                    '            t += rng.uniform(0, ceiling) if jitter else ceiling\n'
                    '            times.append(t)\n'
                    '    return np.array(times)\n'
                    '\n'
                    '\n'
                    'for jitter in (False, True):\n'
                    '    times = retry_times(jitter)\n'
                    '    counts, _ = np.histogram(times, bins=np.arange(0, 16, 0.1))\n'
                    '    print(f"{\'full jitter\' if jitter else \'no jitter  \'}: busiest 0.1 s holds {counts.max():3d} of '
                    '{len(times)} retries, "\n'
                    '          f"{np.mean(counts > 0):4.0%} of the first 16 s see any retry, last retry at {times.max():5.2f} '
                    's")\n'
                ),
                'explanation': (
                    'Two hundred clients fail at the same moment and retry four times with ceilings of 1, 2, 4 and 8 seconds. '
                    "Without jitter, every round's 200 retries land in the same tenth of a second, and only 3% of the tenths in "
                    'the first 16 seconds see any traffic. With full jitter the busiest tenth of a second holds 34 of the 800 '
                    'retries, 74% of the tenths see some, and the last retry comes at 13.69 s instead of 15.00 s.'
                ),
            },
            'practice': [
                (
                    'In Step 6 of the build notebook, run polite_story(polite_get) on a script of four 503 answers with an '
                    'interval of 0 and max_attempts=4, and check the send times against the ceilings 1, 2 and 4.'
                ),
                (
                    'Add a crawl-wide error budget to scrape: stop the crawl, with a logged reason, when more than 10 of the '
                    'last 50 requests failed, and test it with BookshopSite.FAIL_RATE set to 0.3.'
                ),
                (
                    'Change the code example to equal jitter (half the ceiling plus a random half) and compare its busiest tenth '
                    "of a second with full jitter's."
                ),
                (
                    'Write the sentence your weekly report would print for a record that has been unknown for three weeks in a '
                    'row.'
                ),
            ],
            'build_step': 6,
        },
        {
            'title': 'Storing scraped data reproducibly',
            'definition': (
                'Reproducible storage preserves the raw response, retrieval timestamp, request URL, status and parser '
                'version so the dataset can be audited and rebuilt.'
            ),
            'application': (
                'Writing each response to a content-addressed raw store before parsing lets an analyst re-parse with fixed '
                'code when a selector bug is found.'
            ),
            'pitfall': (
                'Saving only the cleaned table discards the evidence needed to verify what the site returned and makes the '
                'acquisition impossible to reproduce.'
            ),
            'objectives': [
                (
                    'Store every raw response with its request metadata in a content-addressed store before parsing, and record '
                    'the version of the parser.'
                ),
                (
                    'Fingerprint extracted records with canonical JSON so that change detection ignores timestamps and markup '
                    'changes.'
                ),
                (
                    'Compare snapshots into added, removed, changed, unchanged and unknown records, check that the counts '
                    'reconcile, and re-parse from the raw store after a fix.'
                ),
            ],
            'sections': [
                {
                    'title': 'Raw first, parse second',
                    'body': (
                        'The order of operations decides what you can fix later. Store each response exactly as it arrived, before '
                        'any parsing: the body as bytes, and beside it the request URL, the final URL after redirects, the status, '
                        'the response headers, the request headers you sent (without secrets), the time on a stated clock and the '
                        'version of the code that fetched it. Only then parse. When a selector bug or a new question appears, you '
                        're-parse the stored pages instead of fetching them again, which is faster, costs the site nothing and works '
                        'even after the site has changed or disappeared.\n'
                        '\n'
                        'A content-addressed store names each body by its SHA-256 digest. Identical bodies are stored once, and the '
                        'name itself is a check on the content: re-hashing a file and comparing the digest with its name detects any '
                        'later change. In the build notebook the store holds 112 distinct bodies for 170 parsed pages, because every '
                        "page answered with 304 in week 2 reuses week 1's bytes. Web archives use a standard container for the same "
                        'purpose, the WARC format, which keeps each response together with its request and metadata.'
                    ),
                },
                {
                    'title': 'Fingerprints that ignore noise',
                    'body': (
                        'A hash of a raw page answers one question well, whether stored evidence has been altered, and another '
                        "badly, whether the data changed. Pages carry content that changes with every request: a 'page generated' "
                        'timestamp, a security token in a form, rotating adverts, recommendations in a new order. In the build '
                        'notebook every one of the 81 book pages fetched in both weeks has a different SHA-256, although most of the '
                        'books did not change.\n'
                        '\n'
                        'For change detection, fingerprint the extracted record instead. Choose the fields that define the record, '
                        'serialise them canonically and hash the result:\n'
                        '\n'
                        '    fingerprint = SHA-256(JSON of the chosen fields, keys sorted, no optional spaces, UTF-8)\n'
                        '\n'
                        'Canonical means that equal values always give equal bytes: keys in sorted order, fixed separators, one '
                        "encoding, and typed values, so that a price is always the number 1899 and never '18.99' one week and "
                        "'£18.99' the next. Leave out fields that change without meaning anything, such as the retrieval time or the "
                        'URL, and keep those in the provenance instead. For practical purposes, two different records will never '
                        'share a SHA-256 value.'
                    ),
                },
                {
                    'title': 'Snapshots and change detection',
                    'body': (
                        "A snapshot is the set of valid records from one crawl, keyed by a stable identifier: here the shop's book "
                        'id, not the URL, which can change with a redirect. Comparing two snapshots sorts every key into one of five '
                        'groups:\n'
                        '\n'
                        '- added: only in the new snapshot;\n'
                        '- removed: only in the old one, and the site confirmed the removal with 404 or 410;\n'
                        '- unknown: only in the old one, without confirmation, because the page failed, was skipped or no longer '
                        'validates;\n'
                        '- changed: in both, with different fingerprints, reported with the fields that differ;\n'
                        '- unchanged: in both, with equal fingerprints.\n'
                        '\n'
                        "The groups must reconcile. The old snapshot's size equals unchanged + changed + removed + unknown, and the "
                        "new one's equals unchanged + changed + added; checking that the numbers add up catches the bugs that lose "
                        'records quietly. In the build notebook, 80 = 64 + 12 + 3 + 1 for week 1 and 80 = 64 + 12 + 4 for week 2.'
                    ),
                },
                {
                    'title': 'Re-parsing and versions',
                    'body': (
                        'Because the raw pages are kept, the extractor can change without any data being lost. Give the extractor a '
                        'version, record it with every record and in the provenance log, and when you fix it, re-parse the stored '
                        'pages and compare the old and new records before replacing anything.\n'
                        '\n'
                        'The build notebook simulates exactly this. Suppose version 1.0 of the extractor had read the price by '
                        'position. On the 14 redesigned travel pages of week 2 it would have read 2500 pence from a delivery '
                        'promotion, getting 0 of 14 prices right. Re-parsing the same 14 stored pages with extract_book gives 14 of '
                        '14, without a single request to the shop. Without the raw store, the only fix would be to crawl again, and '
                        'the prices as they stood on 13 May would be lost for good if the shop had changed them in the meantime.'
                    ),
                },
            ],
            'example': {
                'title': 'Worked example: what changed in a week',
                'body': (
                    'The build notebook compares the 80 valid records of 6 May with the crawl of 13 May. Raw hashes would say '
                    'that all 81 book pages fetched in both weeks changed, because each page carries the time it was generated; '
                    'removing that one line makes a week-1 page and its week-2 copy identical.\n'
                    '\n'
                    'Record fingerprints, computed over the title, author, price in pence, ISBN, stock and rating, tell a '
                    'different story. 64 records are unchanged. 12 changed: seven prices, for example HL-0005 from 999 to 1099 '
                    "pence, four books that sold out, and one title corrected with '(Revised Edition)'. Three books answered 410 "
                    'Gone and are removed. HL-0027 failed with 503 on all four attempts and is unknown. Four new books are '
                    'added. The counts reconcile: 80 = 64 + 12 + 3 + 1.\n'
                    '\n'
                    'Fourteen travel pages were redesigned that week, which changed their HTML throughout; of the 13 travel '
                    'books present in both snapshots, only the 4 with real changes appear in the report. Because the site is '
                    "simulated, the notebook checks the report against the site's own list of changes, and it matches exactly."
                ),
            },
            'code': {
                'title': 'Raw hashes, a content-addressed store and record fingerprints',
                'source': (
                    'import hashlib\n'
                    'import json\n'
                    '\n'
                    'record = {"id": "HL-0007", "title": "A Velvet Garden", "price_pence": 1899, "stock": 11}\n'
                    "template = '<html><h1>{title}</h1><p>£{price}</p><p>{stock} in stock</p><p>Page generated "
                    "{when}</p></html>'\n"
                    'pages = [template.format(title=record["title"], price="18.99", stock=11, '
                    'when=f"2024-05-{day:02d}T09:00:00Z") for day in (6, 13, 20)]\n'
                    '\n'
                    '\n'
                    'def sha(text):\n'
                    '    return hashlib.sha256(text.encode("utf-8")).hexdigest()\n'
                    '\n'
                    '\n'
                    'def fingerprint(rec, fields=("title", "price_pence", "stock")):\n'
                    '    canonical = json.dumps({f: rec[f] for f in fields}, sort_keys=True, ensure_ascii=False, '
                    'separators=(",", ":"))\n'
                    '    return sha(canonical)\n'
                    '\n'
                    '\n'
                    'store = {sha(page): page for page in pages + pages[:1]}         # content-addressed: the key is the hash\n'
                    'print("raw page hashes:", [sha(p)[:10] for p in pages])\n'
                    'print("bodies stored:", len(store), "for", len(pages) + 1, "responses")\n'
                    'print("record fingerprint each week:", {fingerprint(dict(record))[:10] for _ in pages})\n'
                    'print("after a price change:", fingerprint(dict(record, price_pence=1949))[:10])\n'
                    'print("canonical JSON:", json.dumps({f: record[f] for f in ("title", "price_pence", "stock")}, '
                    'sort_keys=True, separators=(",", ":")))\n'
                ),
                'explanation': (
                    "Three weekly copies of the same page differ only in their 'Page generated' line, so their SHA-256 prefixes "
                    'all differ: 4fa2d08318, 1ac8703971 and 6b0c383cc5. Stored by content address, four responses (one repeated) '
                    "need three bodies. The record's fingerprint over title, price and stock is b98cb94061 every week and "
                    'becomes 6e4b0097f2 only when the price changes. The canonical JSON shows the sorted keys and compact '
                    'separators.'
                ),
            },
            'practice': [
                (
                    'In Step 8 of the build notebook, add "url" to the fields passed to diff_snapshots and run it again: which '
                    'books are now reported as changed, and why is that wrong?'
                ),
                (
                    'Write verify_store(folder) that re-hashes every file in the raw store of Step 9 and returns the names whose '
                    'digest no longer matches; change one file by hand and check that it is found.'
                ),
                (
                    'Add the extractor version to every snapshot record and make diff_snapshots refuse to compare snapshots made '
                    'by different versions unless the caller explicitly allows it.'
                ),
                (
                    'Decide how long the raw store of a weekly scrape should keep pages that may contain personal data the '
                    'extracted records leave out, and write the rule into the provenance record.'
                ),
            ],
            'build_step': 8,
        },
    ],
    'references': [
        {
            'title': 'RFC 9110: HTTP Semantics',
            'url': 'https://www.rfc-editor.org/rfc/rfc9110.html',
        },
        {
            'title': 'RFC 9309: Robots Exclusion Protocol',
            'url': 'https://www.rfc-editor.org/rfc/rfc9309.html',
        },
        {
            'title': 'Beautiful Soup documentation',
            'url': 'https://www.crummy.com/software/BeautifulSoup/bs4/doc/',
        },
        {
            'title': 'Requests: HTTP for Humans documentation',
            'url': 'https://requests.readthedocs.io/en/latest/',
        },
        {
            'title': 'RFC 3986: Uniform Resource Identifier (URI): Generic Syntax',
            'url': 'https://www.rfc-editor.org/rfc/rfc3986.html',
        },
        {
            'title': 'RFC 9111: HTTP Caching',
            'url': 'https://www.rfc-editor.org/rfc/rfc9111.html',
        },
    ],
    'capstone': None,
    'notebook_title': 'Acquiring a public dataset responsibly',
    'ethical_note': (
        "Treat a website as someone else's system: respect its terms of service and robots.txt, keep request rates "
        'well below what the server can bear, and identify your client so the operator can contact you. Do not '
        'collect personal data unless you have a lawful basis and a genuine need, and remember that a technically '
        'possible request is not automatically an acceptable one.'
    ),
    'from_scratch': {
        'title': 'Build a polite scraper',
        'summary': (
            'You build a complete polite scraper in plain Python and run it on a simulated bookshop website: URL '
            'normalisation, an RFC 9309 reader for robots.txt, a forgiving HTML tree builder with a small selector '
            'engine, validated extraction, a crawl frontier that follows pagination, a fetcher with spacing, retries and '
            'backoff on a simulated clock, an HTTP cache with ETags, change detection between two weekly crawls, and a '
            'provenance and licence log.\n'
            '\n'
            'Libraries such as Requests and Beautiful Soup hide these decisions, and each one, from a misread robots '
            'rule to a selector that silently returns the wrong price, can make a dataset wrong or a crawl unwelcome; '
            'building them yourself shows where to look. You need the Data Collection course, basic Python (functions, '
            'dictionaries and loops) and a little regular-expression syntax; nothing is downloaded and no network is '
            'used.'
        ),
        'notebook': {
            'path': 'web-scraping/build_from_scratch.ipynb',
            'title': 'Build it from scratch: a polite scraper',
            'description': (
                'A guided notebook in nine steps with 27 exercises, each checked against a hidden reference: it crawls a '
                'simulated bookshop of 84 books politely, validates what it extracts, recrawls a week later through its '
                'cache, reports exactly what changed, logs provenance and licences, and finally runs the whole monitor on a '
                'second simulated site.'
            ),
        },
        'estimated_minutes': 210,
        'steps': [
            {
                'title': 'Normalise every URL',
                'goal': (
                    'Resolve every link against its page and rewrite each address in one canonical form, using the '
                    'normalisations RFC 3986 guarantees plus two rules learned from this site.'
                ),
                'you_write': [
                    'fix_percent_encoding(text)',
                    'remove_dot_segments(path)',
                    'normalise_url(url, base=None, drop=DROP_PARAMS)',
                ],
                'check': (
                    'The 110 book links on the six first listing pages are 110 different strings but 55 pages; the six spellings '
                    'the site uses for one book all become /book/the-hollow-caf%C3%A9_18/, and %7E becomes ~ while %2f becomes '
                    '%2F and stays encoded.'
                ),
            },
            {
                'title': 'Ask robots.txt first',
                'goal': (
                    'Decide what the crawler may fetch as RFC 9309 specifies, compare the answer with urllib.robotparser, and '
                    'derive the request interval from Crawl-delay and Request-rate.'
                ),
                'you_write': [
                    'rule_matches(pattern, path)',
                    'rfc9309_allowed(robots_text, agent, path)',
                    'fetch_interval(robots_text, agent, floor=1.0)',
                ],
                'check': (
                    'On six paths the two readers agree on five; /catalogue/staff/picks/ is allowed by the longest match and '
                    "refused by robotparser's first match, so the crawler stays out. The interval is 2.0 s, and robotparser "
                    'silently ignores Crawl-delay: 0.5.'
                ),
            },
            {
                'title': 'Parse forgiving HTML into a tree',
                'goal': (
                    "Turn html.parser's events into a tree with implied end tags, void elements and stray end tags handled, and "
                    'select elements by tag, class word, rel word and attribute.'
                ),
                'you_write': [
                    'build_tree(html)',
                    'find_all(node, tag=None, attrs=None)',
                    'text_of(node)',
                ],
                'check': (
                    'A paragraph followed by a second, unclosed one becomes two sibling paragraphs, and a table without end tags '
                    "two rows of two cells; find_all finds the sample's three itemprop elements, and text_of reads 'by Mara "
                    "Ellison' across a span in an unclosed paragraph."
                ),
            },
            {
                'title': 'Selectors that survive a redesign, and validated records',
                'goal': (
                    'Extract a book record with microdata selectors and a fallback for the partner template, then validate '
                    'prices, ISBN-13 check digits, stock and ratings before keeping it.'
                ),
                'you_write': [
                    'extract_book(tree)',
                    'parse_price(text)',
                    'isbn13_valid(isbn)',
                    'validate_book(raw)',
                ],
                'check': (
                    "After the travel redesign the positional selector reads 'Free UK delivery on orders over £25' (2500 pence), "
                    'the class selector None and the microdata selector 13.99; 11 of 12 neighbour swaps of an ISBN are caught, '
                    'and the soft 404 collects four problems.'
                ),
            },
            {
                'title': 'A frontier that follows pagination',
                'goal': (
                    'Follow rel=next links and crawl breadth first with a set of queued URLs, a scope and robots check, and a '
                    'page budget.'
                ),
                'you_write': [
                    'next_page(tree, page_url)',
                    'crawl(start_urls, get_links, allowed, max_pages)',
                ],
                'check': (
                    "A naive page loop spends its cap of 20 requests on poetry's single page; the frontier visits 100 pages (11 "
                    'listings and 87 book addresses), ends with an empty queue, skips 5 URLs and fetches the self-linked science '
                    'page once.'
                ),
            },
            {
                'title': 'Polite fetching: spacing, retries and backoff',
                'goal': (
                    'Space requests by the interval, retry only 429 and 5xx with full-jitter backoff and Retry-After in both of '
                    'its forms, and stop after a bounded number of attempts.'
                ),
                'you_write': [
                    'retry_after_seconds(value, now)',
                    'backoff_delay(attempt, u, base=1.0, cap=30.0)',
                    'polite_get(send, clock, url, pace, rng, headers=None, max_attempts=4)',
                ],
                'check': (
                    'Replaying the crawl with no interval needs 206 requests, draws 100 answers of 429 and takes 9.3 simulated '
                    'minutes; at the requested 2 s it needs 105 requests, draws no 429 and takes 3.9 minutes.'
                ),
            },
            {
                'title': 'A cache that asks whether a page has changed',
                'goal': (
                    'Reuse fresh copies without asking, revalidate stale ones with If-None-Match and If-Modified-Since, and '
                    'update or drop cache entries after 200, 304, 404 and 410 answers.'
                ),
                'you_write': [
                    'is_fresh(entry, now)',
                    'conditional_headers(entry)',
                    'cache_update(entry, status, headers, body, now)',
                ],
                'check': (
                    'One book page costs 1955 bytes, then no request an hour later, then a 304 with 0 bytes two days later; the '
                    'week-2 crawl gets 64 answers of 304 and downloads 77,021 bytes instead of 192,055, 60% less, with the same '
                    '115 requests.'
                ),
            },
            {
                'title': 'Detect what changed between two crawls',
                'goal': (
                    'Fingerprint records with canonical JSON and sort them into added, removed, changed, unchanged and unknown, '
                    'reporting a removal only when the site confirmed it.'
                ),
                'you_write': [
                    'fingerprint(record, fields)',
                    'diff_snapshots(old, new, gone, fields)',
                ],
                'check': (
                    'All 81 book pages fetched in both weeks have new SHA-256 hashes, yet the record diff finds 64 unchanged, 12 '
                    "changed, 3 removed, 1 unknown and 4 added (80 = 64 + 12 + 3 + 1), exactly the site's own list of changes."
                ),
            },
            {
                'title': 'A provenance and licence log',
                'goal': (
                    "Read each page's machine-readable licence, export only records under a reviewed licence that allows reuse, "
                    'and keep a provenance log and a content-addressed raw store.'
                ),
                'you_write': [
                    'licence_of(tree, page_url)',
                    'split_by_licence(records, policy)',
                ],
                'check': (
                    '75 of 80 week-2 records are exportable under CC BY 4.0 and the 5 partner listings are held back; the raw '
                    'store keeps 112 distinct bodies for 170 pages, and re-parsing 14 stored travel pages repairs a '
                    'positional-selector bug (0 of 14 prices right before, 14 of 14 after) with no new request.'
                ),
            },
        ],
        'outcome': (
            'The same code ran unchanged on the site it was built on and on a fresh one: 105 and 113 requests in week 1 '
            'with no 429, 64 and 61 answers of 304 in week 2 saving 60% and 56% of the bytes, and on both sites a change '
            "report that balanced (80 = 64 + 12 + 3 + 1) and matched the site's own log exactly, with 75 records "
            'exportable and 5 held back.'
        ),
    },
}
