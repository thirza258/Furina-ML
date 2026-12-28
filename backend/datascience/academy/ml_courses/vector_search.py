"""Course 56: Vector Search and Information Retrieval.

See ``datascience.academy.ml_courses`` for the lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_EVALUATION = '''import numpy as np

rng = np.random.default_rng(11)
n = 200                                                   # judged test queries
difficulty = rng.beta(2, 2, n)                            # some queries are hard for every system
a = np.clip(difficulty + rng.normal(0, 0.10, n), 0, 1)          # per-query NDCG@10 of system A
b = np.clip(difficulty + 0.03 + rng.normal(0, 0.10, n), 0, 1)   # B is better by 0.03 on average
d = b - a
print(f"mean NDCG@10: A {a.mean():.3f}, B {b.mean():.3f}; spread over queries (sd) {a.std():.3f}")
print(f"B is better on {np.sum(d > 0)} queries and worse on {np.sum(d < 0)}")

# Paired bootstrap: resample queries, keeping each query's two scores together.
boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(2000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"paired difference {d.mean():+.3f}, 95% bootstrap interval [{lo:+.3f}, {hi:+.3f}]")
se = np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n)       # treating the two runs as unrelated samples
print(f"unpaired 95% interval [{d.mean() - 1.96 * se:+.3f}, {d.mean() + 1.96 * se:+.3f}]")

# Judge the systems on only five queries instead.
small = np.array([d[rng.choice(n, 5, replace=False)].mean() for _ in range(5000)])
print(f"random sets of 5 queries that make A look better: {np.mean(small < 0):.1%}")
print(f"the 5 queries most favourable to A: mean difference {np.sort(d)[:5].mean():+.3f}")
'''

_CODE_BM25 = '''import math

import numpy as np


def term_weight(tf, length_ratio, k1=1.2, b=0.75):
    """BM25's term-frequency factor; length_ratio is |d| / avgdl."""
    return tf * (k1 + 1) / (tf + k1 * (1 - b + b * length_ratio))


tfs = np.array([1, 2, 3, 5, 10, 50])
print("term frequency:        ", tfs)
for k1 in (0.5, 1.2, 2.0):
    print(f"k1 = {k1}: factor          {np.round(term_weight(tfs, 1.0, k1), 2)}  (limit {k1 + 1})")

print("\\nthe same term, 3 times, in documents 0.5, 1, 2 and 4 times the average length:")
for b in (0.0, 0.75, 1.0):
    print(f"b = {b}:  ", np.round([term_weight(3, ratio, b=b) for ratio in (0.5, 1, 2, 4)], 2))

n_docs = 1_000_000
for n_t in (10, 1_000, 100_000, 600_000):
    idf = math.log(1 + (n_docs - n_t + 0.5) / (n_t + 0.5))
    print(f"term in {n_t:>7,} of {n_docs:,} documents: idf {idf:5.2f}")
'''

_CODE_ENCODER = '''import numpy as np

rng = np.random.default_rng(3)
d, tau, batch = 32, 0.1, 64


def domain(seed, n):
    """(query, document) pairs; in each domain queries word things differently (a domain-specific mixing)."""
    mix = np.eye(d) + 2.0 * np.random.default_rng(seed).normal(size=(d, d)) / np.sqrt(d)
    docs = rng.normal(size=(n, d))
    return docs @ mix.T + 1.0 * rng.normal(size=(n, d)), docs / np.linalg.norm(docs, axis=1, keepdims=True)


def recall_at_1(W, queries, docs):          # each query searches all the documents of its test set
    return np.mean(((queries @ W.T) @ docs.T).argmax(axis=1) == np.arange(len(docs)))


(Qtr, Dtr), (Qte, Dte), (Qaw, Daw) = domain(1, 4000), domain(1, 1000), domain(2, 1000)
W = np.eye(d)                               # the query encoder: a linear map, the identity before training
print(f"before training: recall@1 {recall_at_1(W, Qte, Dte):.3f} in domain, {recall_at_1(W, Qaw, Daw):.3f} in the other domain")
for step in range(1, 801):
    idx = rng.choice(len(Qtr), batch, replace=False)    # each query's 63 batch-mates are its negatives
    s = (Qtr[idx] @ W.T) @ Dtr[idx].T / tau
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    if step in (1, 800):
        print(f"step {step:3}: in-batch loss {-np.mean(np.log(np.diag(p))):.4f} (chance: ln 64 = {np.log(batch):.3f})")
    G = (p - np.eye(batch)) / batch                     # gradient of the mean loss with respect to s
    W -= 0.02 * ((G @ Dtr[idx]).T @ Qtr[idx]) / tau
print(f"after training:  recall@1 {recall_at_1(W, Qte, Dte):.3f} in domain, {recall_at_1(W, Qaw, Daw):.3f} in the other domain")
'''

_CODE_SIMILARITY = '''import numpy as np

rng = np.random.default_rng(4)
n, d = 5000, 32
docs = rng.normal(size=(n, d)) * rng.lognormal(0, 0.5, size=(n, 1))   # directions and lengths both vary
queries = rng.normal(size=(200, d))
lengths = np.linalg.norm(docs, axis=1)
longest = lengths > np.quantile(lengths, 0.9)                          # the 10% longest documents


def top10(scores):
    return np.argsort(-scores, axis=1, kind="stable")[:, :10]


def compare(label, Q, X):
    dot = Q @ X.T
    cos = dot / np.linalg.norm(Q, axis=1, keepdims=True) / np.linalg.norm(X, axis=1)
    neg_sq_dist = 2 * dot - (X * X).sum(axis=1)          # -||q - x||² plus a constant per query
    t_cos = top10(cos)
    overlap = [np.mean([len(set(a) & set(c)) / 10 for a, c in zip(top10(s), t_cos)]) for s in (dot, neg_sq_dist)]
    print(f"{label}: top-10 overlap with cosine: dot {overlap[0]:.2f}, Euclidean {overlap[1]:.2f};"
          f" dot-product top 10 from the longest 10%: {longest[top10(dot)].mean():.0%}")


compare("raw vectors ", queries, docs)
compare("unit vectors", queries, docs / lengths[:, None])
compare("query x 10  ", 10 * queries, docs)
M = lengths.max()                                        # inner-product search as nearest-neighbour search
augmented = np.hstack([docs, np.sqrt(M ** 2 - lengths ** 2)[:, None]])     # every row now has length M
same = top10(2 * queries @ docs.T - (augmented ** 2).sum(axis=1)) == top10(queries @ docs.T)
print(f"augmented rows: Euclidean top 10 equals the dot-product top 10 for {same.all(axis=1).mean():.0%} of queries")
'''

_CODE_CONCENTRATION = '''import numpy as np

rng = np.random.default_rng(0)
n, m = 20_000, 50
print("   d   nearest/farthest   points within 1.1 x the nearest distance")
for d in (2, 8, 32, 128, 512):
    X, Q = rng.random((n, d)), rng.random((m, d))
    D2 = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None, :] - 2 * Q @ X.T
    D = np.sqrt(np.maximum(D2, 0))
    near, far = D.min(axis=1), D.max(axis=1)
    within = (D <= 1.1 * near[:, None]).sum(axis=1)
    print(f"{d:4d}   {np.mean(near / far):16.3f}   {np.mean(within):10.1f} ({np.mean(within) / n:6.2%})")

# Exact top 10 by partial selection agrees with a full sort, and needs no ordering of the other 19,990.
row = D2[0]
part = np.argpartition(row, 9)[:10]
top = part[np.argsort(row[part], kind="stable")]
print("argpartition top 10 equals the full sort:", np.array_equal(top, np.argsort(row, kind="stable")[:10]))
'''

_CODE_LSH = '''import numpy as np

rng = np.random.default_rng(0)
d, n_pairs = 64, 4000

def pairs_at(theta):
    x = rng.normal(size=(n_pairs, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    u = rng.normal(size=(n_pairs, d))
    u -= np.sum(u * x, axis=1, keepdims=True) * x          # make u orthogonal to x
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return x, np.cos(theta) * x + np.sin(theta) * u

for b, L in ((4, 4), (12, 16), (12, 64)):
    print(f"b = {b:2d} bits, L = {L:2d} tables")
    for theta in (0.3, 0.6, 1.0, 1.5):
        x, y = pairs_at(theta)
        found = np.zeros(n_pairs, dtype=bool)
        for _ in range(L):
            planes = rng.normal(size=(b, d))
            found |= np.all((x @ planes.T > 0) == (y @ planes.T > 0), axis=1)
        p = 1 - theta / np.pi
        print(f"   angle {theta:.1f} rad: p = {p:.3f}, theory 1-(1-p^b)^L = {1 - (1 - p ** b) ** L:.3f}, measured {found.mean():.3f}")
'''

_CODE_PQ = '''import numpy as np

rng = np.random.default_rng(0)
n, d, k = 3000, 32, 10
X = rng.normal(size=(n, 8)) @ rng.normal(size=(8, d)) + 0.3 * rng.normal(size=(n, d))
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = X[:100] + 0.1 * rng.normal(size=(100, d))
dist = lambda A, B: (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
truth = np.argsort(dist(Q, X), axis=1)[:, :k]
recall = lambda ranked: np.mean([len(set(ranked[i, :k]) & set(truth[i])) / k for i in range(len(Q))])

def kmeans(A, c=256, iters=10):
    C = A[rng.choice(len(A), c, replace=False)]
    for _ in range(iters):
        lab = dist(A, C).argmin(1)
        C = np.array([A[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(c)])
    return C

print(f"full vectors: {4 * d} bytes each")
for m in (2, 4, 8):
    s = d // m
    books = [kmeans(X[:, j * s:(j + 1) * s]) for j in range(m)]
    codes = np.stack([dist(X[:, j * s:(j + 1) * s], books[j]).argmin(1) for j in range(m)], axis=1)
    err = np.mean(np.sum((X - np.hstack([books[j][codes[:, j]] for j in range(m)])) ** 2, axis=1))
    adc = sum(dist(Q[:, j * s:(j + 1) * s], books[j])[:, codes[:, j]] for j in range(m))
    short = np.argsort(adc, axis=1)[:, :50]
    exact = np.take_along_axis(dist(Q, X), short, axis=1)
    reranked = np.take_along_axis(short, np.argsort(exact, axis=1), axis=1)
    print(f"m = {m}: {m} bytes, squared error {err:.3f}, ADC recall@10 {recall(short):.3f}, re-rank top 50: {recall(reranked):.3f}")
'''

_CODE_GRAPH = '''import heapq
import numpy as np

rng = np.random.default_rng(0)
centres = rng.random((20, 2)) * 10
X = np.vstack([c + 0.3 * rng.normal(size=(150, 2)) for c in centres])   # 20 tight clusters of 150 points
D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1) + np.diag(np.full(len(X), np.inf))
near = np.argsort(D, axis=1)[:, :6]                                    # each point links to its 6 nearest

def beam(graph, q, start, ef):
    d = lambda v: float(np.sum((X[v] - q) ** 2))
    seen, frontier, best = {start}, [(d(start), start)], [(-d(start), start)]
    while frontier:
        dist, node = heapq.heappop(frontier)
        if dist > -best[0][0] and len(best) >= ef:
            break
        for v in [v for v in graph[node] if v not in seen]:
            seen.add(v)
            if len(best) < ef or d(v) < -best[0][0]:
                heapq.heappush(frontier, (d(v), v))
                heapq.heappush(best, (-d(v), v))
                best = sorted(best)[-ef:] if len(best) > ef else best
    return max(best)[1], len(seen)

queries = centres[rng.integers(0, 20, 300)] + 0.3 * rng.normal(size=(300, 2))
starts, truth = rng.integers(0, len(X), 300), np.argmin(((queries[:, None, :] - X[None]) ** 2).sum(-1), axis=1)
for extra in (0, 2):
    graph = [near[i].tolist() + rng.integers(0, len(X), extra).tolist() for i in range(len(X))]
    for ef in (1, 4, 16):
        runs = [beam(graph, q, s, ef) for q, s in zip(queries, starts)]
        print(f"{extra} long links per node, ef = {ef:2d}: nearest found {np.mean([r[0] == t for r, t in zip(runs, truth)]):.0%}, "
              f"nodes visited {np.mean([r[1] for r in runs]):4.0f} of {len(X)}")
'''

_CODE_IVF = '''import numpy as np

rng = np.random.default_rng(0)
d, n_topics, k, n_lists, n_probe = 32, 40, 10, 64, 4
centres = 0.35 * rng.normal(size=(n_topics, d))
topic = rng.integers(0, n_topics, 20_000)
X = centres[topic] + 0.3 * rng.normal(size=(20_000, d))
Q = centres[rng.integers(0, n_topics, 200)] + 0.3 * rng.normal(size=(200, d))
dist = lambda A, B: (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
truth = np.argsort(dist(Q, X), axis=1)[:, :k]

def kmeans(sample, iters=15):
    C = sample[rng.choice(len(sample), n_lists, replace=False)]
    for _ in range(iters):
        lab = dist(sample, C).argmin(1)
        C = np.array([sample[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(n_lists)])
    return C

samples = {"random 2,000 rows": X[rng.choice(len(X), 2000, replace=False)],
           "2,000 rows from 10 topics": X[np.isin(topic, np.arange(10))][:2000]}
for name, sample in samples.items():
    C = kmeans(sample)
    lists = dist(X, C).argmin(1)
    sizes = np.bincount(lists, minlength=n_lists)
    probes = np.argsort(dist(Q, C), axis=1)[:, :n_probe]
    recall, scanned = [], []
    for i in range(len(Q)):
        cand = np.flatnonzero(np.isin(lists, probes[i]))
        top = cand[np.argsort(dist(Q[i:i + 1], X[cand])[0])[:k]]
        recall, scanned = recall + [len(set(top) & set(truth[i])) / k], scanned + [len(cand)]
    print(f"trained on {name:26}: largest list {sizes.max():5d}, empty lists {np.sum(sizes == 0):2d}, "
          f"recall@10 {np.mean(recall):.3f}, rows scanned {np.mean(scanned):6.0f}")
'''

_CODE_FUSION = '''import numpy as np

rng = np.random.default_rng(10)
n_q, n_docs = 400, 1000
ident = rng.random(n_q) < 0.5                        # half the queries name an exact code or identifier


def scores(signal, scale, offset):                   # document 0 is the relevant one for every query
    s = rng.normal(size=(n_q, n_docs))
    s[:, 0] += signal
    return offset + scale * s


lexical = scores(np.where(ident, 5.0, 1.0), 3.0, 8.0)      # BM25-like: large scores, sharp on identifiers
dense = scores(2.5, 0.05, 0.5)                             # cosine-like: small scores, steady on both kinds
ranks = lambda s: np.argsort(np.argsort(-s, axis=1), axis=1) + 1
minmax = lambda s: (s - s.min(1, keepdims=True)) / (s.max(1, keepdims=True) - s.min(1, keepdims=True))
runs = {"lexical": lexical, "dense": dense, "raw sum": lexical + dense, "min-max sum": minmax(lexical) + minmax(dense),
        "RRF, k=60": 1 / (60 + ranks(lexical)) + 1 / (60 + ranks(dense))}
for name, s in runs.items():
    r = ranks(s)[:, 0]                                       # position of the relevant document
    print(f"{name:12} MRR {np.mean(1 / r):.3f} (identifier {np.mean(1 / r[ident]):.3f}, paraphrase {np.mean(1 / r[~ident]):.3f})"
          f"   recall@10 {np.mean(r <= 10):.3f}, recall@100 {np.mean(r <= 100):.3f}")

fused = ranks(runs["RRF, k=60"])[:, 0]
for n_candidates in (10, 100):                               # a sharper re-ranker sees only the candidates
    cross = rng.normal(size=(n_q, n_candidates))
    cross[:, 0] += 4.0
    rr = np.where(fused <= n_candidates, 1 / (1 + (cross[:, 1:] > cross[:, [0]]).sum(1)), 0.0)
    print(f"re-rank the top {n_candidates:3}: MRR {rr.mean():.3f}; ceiling set by the candidates {np.mean(fused <= n_candidates):.3f}")
'''

_CODE_CHUNKING = '''import numpy as np

rng = np.random.default_rng(11)
doc_len = 3000                                        # words in one long document
answer_lengths = (30, 80, 150)                        # words in the passage that answers a question
starts = {L: rng.integers(0, doc_len - L, 4000) for L in answer_lengths}


def chunk(size, overlap):
    """(start, end) word positions of fixed-size chunks; consecutive chunks share overlap words."""
    return np.array([(s, min(s + size, doc_len)) for s in range(0, doc_len - overlap, size - overlap)])


for size, overlap in ((100, 0), (100, 30), (200, 0), (200, 50), (400, 0), (400, 100)):
    chunks = chunk(size, overlap)
    extra = (chunks[:, 1] - chunks[:, 0]).sum() / doc_len - 1
    intact = []
    for L in answer_lengths:
        a = starts[L][:, None]
        inside = (chunks[None, :, 0] <= a) & (a + L <= chunks[None, :, 1])   # one chunk holds the whole answer
        intact.append(inside.any(axis=1).mean())
    print(f"size {size:3}, overlap {overlap:3}: {len(chunks):2} chunks, {extra:5.1%} extra text, top 5 = {5 * size} words;"
          f" answer intact in one chunk: " + ", ".join(f"{L} words {v:4.0%}" for L, v in zip(answer_lengths, intact)))
'''

_CODE_SHARDING = '''import numpy as np

rng = np.random.default_rng(0)
d, k, n = 32, 10, 20_000
centres = rng.normal(size=(8, d))
tenant = rng.integers(0, 8, n)                           # 8 customers, each with its own kind of data
X = centres[tenant] + 0.7 * rng.normal(size=(n, d))
Q = centres[rng.integers(0, 8, 200)] + 0.7 * rng.normal(size=(200, d))
D = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None, :] - 2 * Q @ X.T
truth = np.argsort(D, axis=1)[:, :k]

def scatter_gather(shard_of, per_shard):
    hits = []
    for s in range(4):                                   # every shard answers with its own top list
        rows = np.flatnonzero(shard_of == s)
        hits.append(rows[np.argsort(D[:, rows], axis=1)[:, :per_shard]])
    hits = np.hstack(hits)                               # the router merges the lists by distance
    merged = np.take_along_axis(hits, np.argsort(np.take_along_axis(D, hits, axis=1), axis=1)[:, :k], axis=1)
    return np.mean([len(set(m) & set(t)) / k for m, t in zip(merged, truth)])

for name, shard_of in (("random", rng.integers(0, 4, n)), ("by customer", tenant % 4)):
    for per_shard in (10, 3):
        print(f"shards {name:11}, each returns {per_shard:2d}: merged recall@10 {scatter_gather(shard_of, per_shard):.3f}")
'''

SPEC = {
    "number": 56,
    "id": "vector-search-retrieval",
    "title": "Vector Search and Information Retrieval",
    "level": "Advanced",
    "track": "Machine learning",
    "description": "How search systems find the right few items among millions: lexical retrieval with inverted indexes and BM25, dense retrieval with learned embeddings, exact and approximate nearest-neighbour search (locality-sensitive hashing, product quantisation, inverted files and navigable graphs), hybrid search and re-ranking, retrieval-augmented generation, and the engineering of a vector database. Every index is judged by the recall, latency and memory it actually delivers on real queries.",
    "prerequisites": [
        "Text representation, TF-IDF and embeddings from Text Analytics.",
        "Vectors, norms and matrix products at the level of Mathematics for Data Science.",
        "Ranking metrics and two-tower retrieval from Recommendation Systems.",
    ],
    "prerequisite_courses": [
        "text-analytics",
        "mathematics-for-data-science",
        "recommendation-systems",
    ],
    "outcomes": [
        "Build and evaluate lexical (BM25) and dense retrieval with recall@k, MRR and NDCG on judged queries",
        "Implement exact search, LSH, IVF, product quantisation and a navigable-graph index, and measure their recall-latency-memory trade-offs",
        "Combine lexical and dense retrieval with rank fusion and re-ranking, and evaluate each stage separately",
        "Design retrieval for retrieval-augmented generation and operate a vector index safely as data and encoders change",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────────────
        {
            "title": "The retrieval problem and its evaluation",
            "definition": "Ranking a collection of documents by relevance to a query, judged against human relevance labels with metrics such as recall@k, MRR and NDCG computed over a set of test queries.",
            "application": "Build a test collection of queries with judged documents before choosing an index, and report the recall of the first stage separately from the quality of the final ranking.",
            "pitfall": "Judging a system on a handful of hand-picked queries: quality varies widely from query to query, so use enough of them and report the spread, not only the mean.",
            "objectives": [
                "Compute precision@k, recall@k, reciprocal rank and NDCG@k with a stated gain for one ranked list against graded judgements, as in this lesson's worked example.",
                "Distinguish relevance recall, measured against human judgements, from the nearest-neighbour recall that Step 9 of the build uses to compare approximate indexes with exact search.",
                "Compare two systems on the same queries with a paired bootstrap interval, and explain why five hand-picked queries can reverse the conclusion.",
            ],
            "sections": [
                {
                    "title": "Test collections and how they are judged",
                    "body": (
                        "A test collection has three parts: a fixed set of documents, a set of queries that represent what users actually ask, and relevance judgements saying which documents answer which query. Without the judgements every comparison is an opinion; with them, two systems can be scored on exactly the same task."
                        "\n\n"
                        "Judging every document for every query is impossible beyond a few thousand documents, so large evaluations use pooling: the top results of several different systems are merged, and only that pool is judged. Everything outside the pool is treated as not relevant. This makes evaluation affordable, but it is biased against a new system that finds good documents none of the pooled systems retrieved: its unjudged hits count as misses. Check the share of unjudged documents in a new system's top k before trusting its score."
                        "\n\n"
                        "Judgements are often graded rather than binary, for example 2 for a document that answers the question, 1 for one that is partly useful and 0 otherwise, because users care about the difference. Judges also disagree, especially on partly relevant documents. Writing a short guideline for each query, and having a sample judged twice, tells you how much of a small difference in scores could be disagreement rather than system quality."
                    ),
                },
                {
                    "title": "The metrics, precisely",
                    "body": (
                        "For one query, let R be the set of relevant documents and d_1, d_2, … the ranked list. The set-based metrics look only at the first k results:"
                        "\n\n"
                        "    precision@k = |{d_1, …, d_k} ∩ R| / k          recall@k = |{d_1, …, d_k} ∩ R| / |R|"
                        "\n\n"
                        "The reciprocal rank is 1/i for the position i of the first relevant document, and 0 if none is returned; its mean over queries is the MRR. It suits tasks with one right answer, such as finding a known page or an error code."
                        "\n\n"
                        "NDCG uses the grades g(d). With the gain equal to the grade and a logarithmic discount for position,"
                        "\n\n"
                        "    DCG@k = Σ_{i=1..k} g(d_i) / log₂(i + 1)          NDCG@k = DCG@k / IDCG@k"
                        "\n\n"
                        "where IDCG@k is the DCG of the ideal ordering, the judged grades sorted from highest to lowest. NDCG is 1 for a perfect ranking and 0 when nothing relevant is in the top k. Some systems use the gain 2^g − 1, which rewards grade 2 three times as much as grade 1 instead of twice: always state the gain, because the two versions rank systems differently when grades matter. Every metric is averaged over queries, and each query counts equally, however many relevant documents it has."
                    ),
                },
                {
                    "title": "Two stages and two meanings of recall",
                    "body": (
                        "Most search systems work in stages. A cheap first stage retrieves a few hundred candidates from millions of documents, and a slower model re-ranks them. A relevant document the first stage misses can never be recovered later, so the first stage is judged by recall at its candidate depth, for example recall@100 or recall@1000, while the final ranking is judged by NDCG@10 or MRR. Reporting only the final score hides which stage to improve."
                        "\n\n"
                        "The word recall then means two different things in this course. Relevance recall, defined above, compares a ranked list with human judgements. Nearest-neighbour recall compares an approximate index with exact search: the share of the true k nearest vectors that the index returns, with no human in the loop. The build's benchmark in Step 9 uses the second kind; its inverted-file index with 8 of 100 lists probed returns 95.1% of the exact top 10 while computing 963 distances instead of 10,000."
                        "\n\n"
                        "A nearest-neighbour recall of 1.0 only means the index is as good as exact search over the same embeddings; if the embeddings place the wrong documents nearest, relevance recall is still poor. Measure both, and name which one every table reports."
                    ),
                },
                {
                    "title": "Spread, pairing and honest comparisons",
                    "body": (
                        "Retrieval quality varies far more between queries than between systems. In this lesson's code, two simulated systems differ by 0.026 in mean NDCG@10 while each system's scores vary from query to query with a standard deviation of 0.240. A comparison therefore needs many queries, and it should use them in pairs: both systems answer the same queries, and the quantity of interest is the per-query difference, whose spread is much smaller because a query that is hard for one system is usually hard for the other."
                        "\n\n"
                        "A paired bootstrap makes this concrete. Resample the queries with replacement many times, recompute the mean difference each time, and read a 95% interval from the 2.5th and 97.5th percentiles. In the code the paired interval excludes zero while an unpaired interval, which ignores the pairing, is about twice as wide and does not."
                        "\n\n"
                        "Two further rules keep comparisons honest. Choose settings on validation queries and report test queries once, as the build does in Step 9: its chosen inverted-file setting reaches 0.951 on validation and 0.945 on test, a small drop that a tuned-on-test number would hide. And report results per query type, because a system can win on keyword queries and lose on paraphrases, as the lab notebook shows."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: four metrics for one ranked list",
                "body": (
                    "A query has three judged documents: A with grade 2, and B and C with grade 1. A system returns the top five [X, A, Y, C, Z], where X, Y and Z are not relevant."
                    "\n\n"
                    "Two of the five results are relevant, so precision@5 = 2/5 = 0.4 and recall@5 = 2/3 = 0.667; B was missed. The first relevant document is at position 2, so the reciprocal rank is 0.5."
                    "\n\n"
                    "With linear gains, DCG@5 adds 2/log₂3 = 1.2619 for A at position 2 and 1/log₂5 = 0.4307 for C at position 4, giving 1.6925. The ideal list A, B, C gives 2/1 + 1/log₂3 + 1/log₂4 = 2 + 0.6309 + 0.5 = 3.1309, so NDCG@5 = 1.6925 / 3.1309 = 0.5406. With the exponential gain 2^g − 1, A's gain becomes 3, DCG@5 = 2.3235, IDCG@5 = 4.1309 and NDCG@5 = 0.5625: the same list, a different number."
                    "\n\n"
                    "Suppose this query's reciprocal rank of 0.5 is averaged with two others, one with the answer first (1.0) and one with no relevant result (0): the MRR is 0.5. Finally, if Y was never judged because it fell outside the pool, and is in fact partly relevant, the true recall@5 would be 3/4 = 0.75 and precision 0.6: unjudged documents silently lower a system's score."
                ),
            },
            "code": {
                "title": "Paired comparison of two systems, and the danger of five queries",
                "source": _CODE_EVALUATION,
                "explanation": "System B is better by 0.026 in mean NDCG@10 (0.518 against 0.492), yet it wins only 114 of the 200 queries and loses 86, and scores vary across queries with a standard deviation of 0.240. The paired bootstrap interval for the difference, [+0.003, +0.047], excludes zero; the unpaired interval, [−0.021, +0.073], does not. Judged on five random queries, A looks better 34.6% of the time, and the five queries most favourable to A show a difference of −0.311: hand-picked examples can prove almost anything.",
            },
            "practice": [
                "In Step 9 of the build notebook, call cheapest_setting with targets of 0.90 and 0.99 instead of 0.95 on the validation results, and report which setting each index would use and how much work it does per query.",
                "In section 7 of the lab notebook, compute the mean NDCG@5 of BM25 and of LSA on the identifier queries alone and on the paraphrase queries alone. Which method would a team that tested only one kind of query choose?",
                "In this lesson's code, reduce n from 200 to 40 queries and rerun it. How wide is the paired interval now, and does it still exclude zero?",
                "Write five queries for a search system you use, judge its top five results for each with grades 0, 1 and 2, and compute the NDCG@5 of each query. How large is the spread?",
            ],
            "build_step": 9,
        },
        # ── 2 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Inverted indexes and BM25",
            "definition": "A map from each term to the documents containing it, scored by a formula that rewards rare query terms, saturates repeated occurrences and normalises for document length.",
            "application": "BM25 with k1 around 1.2 and b around 0.75 is a strong lexical baseline: fast to build, cheap to update, and exact on names, codes and rare words that embeddings blur.",
            "pitfall": "Dropping lexical search once embeddings arrive: dense retrieval misses exact identifiers and rare terms, so hybrid systems usually beat either kind alone.",
            "objectives": [
                "Describe how an inverted index answers a query by reading only the postings lists of the query's terms, and estimate how many documents a query touches, as section 4 of the lab notebook does.",
                "Compute a BM25 score by hand, naming every symbol: the inverse document frequency, the saturating term-frequency factor and the length normalisation.",
                "Predict how changing k1 and b moves the scores of short, long and repetitive documents, and tune them on validation queries.",
            ],
            "sections": [
                {
                    "title": "Postings lists and query processing",
                    "body": (
                        "An inverted index has two parts. The dictionary holds every distinct term, and for each term a postings list records the documents that contain it, usually as sorted document numbers with the term's frequency in each. A separate array stores every document's length in tokens. Building it is a single pass: tokenise each document, count its terms and append one entry per distinct term to that term's list."
                        "\n\n"
                        "A query is answered from the postings of its own terms only. In term-at-a-time processing the engine walks one list after another and adds each entry's contribution to an accumulator for its document; in document-at-a-time processing it walks all the query's lists in step, in document order, and finishes each document's score before moving on, which makes it easy to keep only a running top k. Production engines add pruning that skips documents whose best possible score cannot reach the current top k."
                        "\n\n"
                        "The work is proportional to the total length of the lists read, not to the size of the collection. In section 4 of the lab notebook the help centre has 423 terms and 802 postings entries, against 19,881 cells in the full document-term matrix, and a query touches a median of 4 of the 47 documents. Frequent words have the longest lists, which is why they are expensive to process and contribute least to the score."
                    ),
                },
                {
                    "title": "The BM25 formula, symbol by symbol",
                    "body": (
                        "BM25 comes from the probabilistic relevance framework. For a query Q and a document d it sums one term weight over the distinct query terms t:"
                        "\n\n"
                        "    score(d, Q) = Σ_{t ∈ Q} idf(t) · f(t,d) · (k1 + 1) / ( f(t,d) + k1 · (1 − b + b · |d| / avgdl) )"
                        "\n\n"
                        "    idf(t) = ln( 1 + (N − n_t + 0.5) / (n_t + 0.5) )"
                        "\n\n"
                        "Here f(t,d) is the number of times t occurs in d, |d| is the length of d in tokens, avgdl is the mean length over the collection, N is the number of documents and n_t the number that contain t. The parameters are k1 ≥ 0 and 0 ≤ b ≤ 1."
                        "\n\n"
                        "Read the weight in three pieces. The idf makes rare terms count more: in this lesson's code a term in 10 of a million documents has idf 11.46, one in 100,000 of them 2.30. The fraction grows with f(t,d) but never beyond k1 + 1, so repetition saturates. The denominator's bracket equals 1 for a document of average length, exceeds 1 for longer documents and falls below 1 for shorter ones, so a term occurrence in a long document is worth less. This form of idf, with 1 added inside the logarithm, stays positive even for a term in more than half the documents; older variants without it can turn negative. Implementations differ in such details, so state the variant you use."
                    ),
                },
                {
                    "title": "What k1 and b control, and how to set them",
                    "body": (
                        "The parameter k1 sets how fast repetition saturates. With k1 = 0 the fraction is 1 for any occurrence, so BM25 only asks whether a term is present. With k1 = 1.2, ten occurrences in a document of average length are worth 1.96 against 1 for a single occurrence; with k1 = 2.0 they are worth 2.50. Larger values trust repetition more, which helps on long, focused documents and hurts where repetition is boilerplate or deliberate keyword stuffing."
                        "\n\n"
                        "The parameter b sets how strongly length is normalised. With b = 0 a document four times the average length scores exactly like an average one with the same term count; with b = 0.75 the same three occurrences are worth 0.96 instead of 1.57. Long documents mention many terms by chance, so some normalisation is almost always right, but a collection of long, genuinely comprehensive documents may want a smaller b."
                        "\n\n"
                        "The values k1 ≈ 1.2 and b ≈ 0.75 are defaults, not laws. Tune them like any hyperparameter: a small grid, scored by NDCG@10 or recall@100 on validation queries, then one test run. Two common refinements are field weighting, in which a match in the title counts more than one in the body, and treating codes and identifiers as single tokens so that the tokeniser does not split them."
                    ),
                },
                {
                    "title": "Updates, identifiers and the limits of matching words",
                    "body": (
                        "An inverted index is cheap to keep current. Adding a document appends entries to a few postings lists; many engines write new documents to a small new index segment and merge segments in the background, and they delete by marking documents as removed until the next merge. The collection statistics N, n_t and avgdl drift as documents arrive, so scores of the same document can change slightly over time, which matters if scores are compared across days."
                        "\n\n"
                        "Lexical matching is exact, and that is its strength. A query for an error code or a product number finds the documents containing that string and nothing else: in section 5 of the lab notebook, the query E-217 returns exactly one article, the one about that error, because the code occurs in a single document and so has the highest idf, 3.47. A vector method ranks by overall similarity instead: for the same query the lab's LSA model returns the E-104 and E-310 articles third and fourth, because they are about the same thermostat."
                        "\n\n"
                        "Its weakness is vocabulary mismatch. A query and a relevant document that use different words share no postings, and BM25 cannot score what it cannot match. In the lab notebook's paraphrase queries, heater broken retrieves the article on a tariff for storage heaters, and my house is freezing the article on moving into a new house: matches on words, not on meaning. That is the gap dense retrieval and hybrid search address."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a short document against a long one",
                "body": (
                    "A collection has N = 1,000 documents with an average length of 100 tokens. The term boiler occurs in 50 of them and pressure in 10, so idf(boiler) = ln(1 + 950.5/50.5) = 2.9868 and idf(pressure) = ln(1 + 990.5/10.5) = 4.5574. The query is boiler pressure, with k1 = 1.2 and b = 0.75."
                    "\n\n"
                    "Document A has 80 tokens and contains boiler 3 times and pressure once. Its length term is 1.2 × (0.25 + 0.75 × 0.8) = 1.020. The boiler fraction is 3 × 2.2 / (3 + 1.020) = 1.6418, worth 4.904 after multiplying by the idf, and the pressure fraction is 2.2 / (1 + 1.020) = 1.0891, worth 4.963. A scores 9.867."
                    "\n\n"
                    "Document B has 300 tokens and contains boiler 8 times and pressure not at all. Its length term is 1.2 × (0.25 + 0.75 × 3) = 3.000, the boiler fraction 8 × 2.2 / (8 + 3) = 1.6, and B scores 4.779. Eight occurrences in a long document are worth less than three in a short one, and the rare term pressure decides the ranking."
                    "\n\n"
                    "With b = 0, the lengths no longer matter: A scores 9.251 and B, with its eight occurrences, 5.714. A still wins here because of pressure, but B's score has risen by almost a fifth."
                ),
            },
            "code": {
                "title": "Saturation, length normalisation and idf in numbers",
                "source": _CODE_BM25,
                "explanation": "At average length and k1 = 1.2, the factor grows from 1 for one occurrence to 1.57 for three, 1.96 for ten and 2.15 for fifty, never reaching its limit of 2.2; with k1 = 0.5 fifty occurrences are worth only 1.49. Three occurrences are worth 1.57 at every length when b = 0, but with b = 0.75 they are worth 1.76 in a document half the average length and 0.96 in one four times as long. The idf falls from 11.46 for a term in 10 of a million documents to 0.51 for one in 600,000, still positive.",
            },
            "practice": [
                "In section 5 of the lab notebook, call bm25_scores for the query exit fee on a fixed tariff with b = 0 and then with b = 1, and report where the long newsletter (document 46) moves in each ranking.",
                "In the lab notebook, set k1 = 0 in bm25_scores and rerun the comparison in section 7. Which query types change, and why does presence-only matching hardly matter on this collection?",
                "Using this lesson's term_weight, find the term frequency at which a term reaches 90% of its maximum factor k1 + 1 in a document of average length, for k1 = 1.2 and for k1 = 2.0, and check your algebra against the code.",
                "Explain why the postings list of a word such as the is the most expensive one to read, and what an engine loses and gains by dropping stop words from the index.",
            ],
        },
        # ── 3 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Embeddings for retrieval",
            "definition": "Dense vectors produced by a trained encoder so that texts with similar meaning lie close together, letting relevance be computed as a similarity between query and document vectors.",
            "application": "Bi-encoders embed documents once offline and each query at search time; fine-tuning on in-domain query-document pairs often helps more than switching to a larger generic model.",
            "pitfall": "Using an encoder trained on another domain or language without evaluating it on your own queries: off-domain dense retrieval can fall below BM25.",
            "objectives": [
                "Contrast a bi-encoder with a cross-encoder by what each can compute in advance, and say which one can sit behind a vector index.",
                "Write the in-batch contrastive loss with its temperature, compute it for one query as in the worked example, and explain what the temperature changes.",
                "Store embeddings as Step 1 of the build does, normalised, with ids, metadata and the name of the model that produced them, and test an encoder on your own queries before adopting it.",
            ],
            "sections": [
                {
                    "title": "Bi-encoders and cross-encoders",
                    "body": (
                        "A bi-encoder has two towers, often sharing their weights: one maps a query q to a vector f(q), the other maps a document d to a vector g(d), and relevance is a similarity between the two, usually the dot product f(q)ᵀg(d) or its cosine. Because g(d) does not depend on the query, every document can be embedded once, offline, and stored in a vector index; at search time only the query is encoded, and the index finds the nearest document vectors in milliseconds."
                        "\n\n"
                        "A cross-encoder reads the query and the document together, as one input, and outputs a single relevance score. Every word of the query can interact with every word of the document, so it is usually more accurate, but nothing can be computed before the query arrives: scoring a million documents would need a million forward passes per query. Cross-encoders therefore re-rank a short candidate list produced by something faster, as lesson 10 describes."
                        "\n\n"
                        "The bi-encoder's compression is also its limit. A whole passage must fit into one vector of a few hundred numbers, so fine details, such as an exact code or a negation, can be lost. Late-interaction models keep one vector per token and sit between the two designs, at the cost of storing many vectors per document."
                    ),
                },
                {
                    "title": "Contrastive training with in-batch negatives",
                    "body": (
                        "A retrieval encoder is trained on pairs (q_i, d_i) of a query and a document that answers it. In a batch of B pairs, each query's own document is its positive, and the other B − 1 documents serve as negatives at no extra cost. With s_ij = f(q_i)ᵀg(d_j) and a temperature τ > 0, the loss for query i is a softmax cross-entropy over the batch:"
                        "\n\n"
                        "    L_i = −log( exp(s_ii / τ) / Σ_{j=1..B} exp(s_ij / τ) )"
                        "\n\n"
                        "Its gradient with respect to s_ij is (p_ij − 1[i = j]) / τ, where p_ij is the softmax probability of document j for query i: the positive is pulled up and every negative is pushed down in proportion to how probable the model currently finds it. Larger batches give more negatives per step; this lesson's code uses B = 64, so each query has 63."
                        "\n\n"
                        "Random in-batch negatives are mostly easy, so many systems add hard negatives: documents that look relevant but are not, for example the top BM25 results that are not the judged answer. Dense passage retrieval trained this way, with in-batch negatives plus one BM25 negative per question. Hard negatives must be checked, because an unjudged but relevant document mined as a negative teaches the model the wrong lesson."
                    ),
                },
                {
                    "title": "Domain shift: evaluate before you adopt",
                    "body": (
                        "An encoder learns what similar means from its training pairs. Queries in another domain, such as legal questions, product codes or a company's internal jargon, phrase things differently, and the learned geometry may not transfer. Lexical matching has no such dependence: BM25 needs no training, so it works the same on any text. Evaluations across many heterogeneous datasets, such as the BEIR benchmark, found BM25 a strong zero-shot baseline that many dense retrievers trained on one large collection of web search queries did not beat outside that collection's domain."
                        "\n\n"
                        "This lesson's code shows the effect in miniature. A linear query encoder trained on one domain's pairs raises recall@1 from 0.312 to 0.958 on held-out pairs from that domain, but on another domain, whose queries are distorted differently, recall@1 falls from 0.187 to 0.106: the training fitted the first domain's quirks and made the second worse."
                        "\n\n"
                        "In-domain pairs come from several places. Click logs pair a query with the result a user opened and stayed on; support tickets pair a question with the article an agent linked; and a language model can write a question for each passage, a cheap source of synthetic pairs that needs filtering, because some generated questions are not answered by their passage. Whatever the source, hold out judged queries the training never sees, and keep BM25 in the system as a hybrid partner, so that a failure of the encoder on an unfamiliar query is not a failure of the whole search."
                    ),
                },
                {
                    "title": "Storing embeddings: size, normalisation and versions",
                    "body": (
                        "Embeddings are stored as an n × d matrix. In float32 each vector costs 4d bytes: Step 1 of the build stores 10,000 vectors of 64 dimensions in 2.56 MB, and 10 million passages of 768 dimensions would need 30.72 GB, or 15.36 GB in float16. Memory, not arithmetic, is usually what forces approximate and compressed indexes."
                        "\n\n"
                        "Three conventions keep a store usable."
                        "\n\n"
                        "- Normalise at ingestion if the encoder was trained with cosine similarity, as normalise_rows does in Step 1, so that the index can use the fast inner product and every vector has length 1."
                        "\n"
                        "- Keep ids and metadata beside the vectors, and update by id: the build's upsert marks an old row as deleted and appends the new one, so an index built on row numbers stays valid until the next rebuild."
                        "\n"
                        "- Split long documents into chunks before embedding them, since encoders accept a limited number of tokens and one vector cannot summarise a long text; store each chunk's parent document and position."
                        "\n\n"
                        "Finally, record which model produced the vectors. Vectors from two encoders live in unrelated spaces: in Step 8 of the build, queries from a new model searched against vectors from the old one find 0.1% of the true neighbours, recall@10 0.001, until the collection is re-embedded."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one query's contrastive loss at two temperatures",
                "body": (
                    "A batch holds four query-document pairs. For the first query the cosine similarities to the four documents are 0.82 for its own document and 0.75, 0.30 and 0.10 for the others. The positive is already ranked first; what does the loss say?"
                    "\n\n"
                    "With τ = 0.05 the scores are divided by 0.05, giving 16.4, 15.0, 6.0 and 2.0. The softmax probabilities are 0.8022 for the positive, 0.1978 for the second document and less than 0.0001 for the other two. The loss is −ln 0.8022 = 0.2204, and almost all of the gradient pushes on one document, the close competitor at 0.75: the gradient on the negative's score is proportional to its probability, 0.1978."
                    "\n\n"
                    "With τ = 1 the probabilities become 0.3318, 0.3094, 0.1973 and 0.1615, and the loss rises to 1.1032. The model is now told to separate the positive from all three negatives, including the easy ones at 0.30 and 0.10, which it already ranks far lower."
                    "\n\n"
                    "A small temperature therefore concentrates learning on hard negatives, and a large one spreads it over every document in the batch. Too small a temperature can make training unstable, because a few large differences dominate; it is tuned like a learning rate."
                ),
            },
            "code": {
                "title": "Training a query encoder with in-batch negatives, and what happens in another domain",
                "source": _CODE_ENCODER,
                "explanation": "Before training, the identity encoder finds the right document first for 0.312 of the 1,000 held-out queries in the training domain and 0.187 in the other. The first batch's loss, 4.9125, is above the chance level of 4.159 because the scaled scores are confidently wrong. After 800 steps the in-batch loss is 0.0000, since 63 negatives are now easy to beat, and recall@1 against all 1,000 documents is 0.958 in domain. In the other domain it drops to 0.106, below the untrained encoder.",
            },
            "practice": [
                "In Step 1 of the build notebook, call normalise_rows on a matrix that contains a row of zeros and explain why the row stays zero, then use upsert to replace one document's vector and count the rows, live rows and tombstones.",
                "In this lesson's code, train on 400 pairs instead of 4,000 and report recall@1 in both domains. Then add 400 pairs from the second domain to the training set and rerun.",
                "Change τ in the code to 1.0 and to 0.02 and report the final in-domain recall@1 for each. Relate the result to the worked example.",
                "In Step 8 of the build, look at how load_collection refuses a collection embedded with another model. List what else, besides the model name, you would record in the manifest so that a search service can detect stale vectors.",
            ],
            "build_step": 1,
        },
        # ── 4 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Similarity measures and normalisation",
            "definition": "Dot product, cosine of the angle and Euclidean distance between vectors, which rank neighbours identically once vectors have unit length but disagree when their norms vary.",
            "application": "Normalise vectors when the encoder was trained with cosine similarity, and make the index use the same measure the model was trained with.",
            "pitfall": "Indexing unnormalised vectors with the inner product when the model expects cosine similarity, which favours long vectors regardless of meaning.",
            "objectives": [
                "Derive ‖q − x‖² = ‖q‖² + ‖x‖² − 2qᵀx and use it to show that the three measures rank alike on unit vectors, and why only Euclidean distance depends on the length of the query.",
                "Predict which documents an unnormalised inner product favours, and measure the effect as this lesson's code and section 3 of the lab notebook do.",
                "Choose the index measure that matches how an encoder was trained, including turning inner-product search into nearest-neighbour search when lengths carry meaning.",
            ],
            "sections": [
                {
                    "title": "One identity links the three measures",
                    "body": (
                        "For a query q and a document vector x, the dot product is qᵀx, the cosine similarity is qᵀx / (‖q‖ ‖x‖), and the squared Euclidean distance expands as"
                        "\n\n"
                        "    ‖q − x‖² = ‖q‖² + ‖x‖² − 2 qᵀx"
                        "\n\n"
                        "For one query, ‖q‖² is the same for every document, so ranking by increasing distance is ranking by increasing ‖x‖² − 2qᵀx. Three consequences follow."
                        "\n\n"
                        "1. If every document has the same length, the ‖x‖² term is constant and Euclidean distance ranks exactly like the dot product."
                        "\n"
                        "2. If every document has length 1, the dot product equals the cosine, and ‖q − x‖² = 2 − 2 cos(q, x) when the query is normalised too: all three measures give the same order."
                        "\n"
                        "3. Scaling the query by a positive factor never changes the dot-product or cosine ranking, but it does change the Euclidean one, because it reweights qᵀx against ‖x‖²."
                        "\n\n"
                        "The build uses the second fact. Every vector is normalised when it enters the store, and every index then works with squared Euclidean distance, which on unit vectors is 2 − 2 cos. Between two random documents of its 64-dimensional collection that distance averages 1.988, close to 2: in high dimensions, unrelated unit vectors are nearly orthogonal, and the useful neighbours are the few with a markedly smaller distance, 0.381 on average for a query's nearest neighbour."
                    ),
                },
                {
                    "title": "Where the measures part company",
                    "body": (
                        "When lengths vary, the measures answer different questions. The dot product rewards both alignment and length; the cosine rewards alignment only; the Euclidean distance rewards a document that is aligned and also about as long as the query. Lengths vary in more situations than one might expect:"
                        "\n\n"
                        "- raw counts and unnormalised TF-IDF vectors, whose length grows with the length of the text;"
                        "\n"
                        "- models trained with the dot product, where a vector's length can encode popularity or confidence, as with item vectors in recommendation;"
                        "\n"
                        "- averages of unit vectors, such as cluster centroids or a profile built from several documents, which are shorter than 1 whenever their members point in different directions."
                        "\n\n"
                        "This lesson's code gives 5,000 documents random directions and lengths that typically vary by a factor of about 1.6 either way. The top 10 by dot product shares only 12% of its documents with the top 10 by cosine, and 97% of the dot product's top results come from the longest tenth of the collection. Euclidean distance agrees with the cosine on 39%. After normalisation all three agree completely. Section 3 of the lab notebook shows the same effect on text: by raw dot product a long newsletter ranks first for 2 queries and second for 4 more, although it answers none of them; by cosine it is never in the top two."
                    ),
                },
                {
                    "title": "Inner-product search with a nearest-neighbour index",
                    "body": (
                        "Sometimes the length does carry meaning, and the model was trained to rank by the plain dot product. Normalising would then throw information away. Many indexes, however, are built around Euclidean distance: k-means partitions, product quantisation and graph search all compare distances. Maximum inner-product search can be turned into nearest-neighbour search by adding one coordinate."
                        "\n\n"
                        "Let M be the largest document length. Append √(M² − ‖x‖²) to every document vector and 0 to the query. Every augmented document x′ now has length M, and since the query's extra coordinate is 0, q′ᵀx′ = qᵀx. Then"
                        "\n\n"
                        "    ‖q′ − x′‖² = ‖q‖² + M² − 2 qᵀx"
                        "\n\n"
                        "in which ‖q‖² and M² are the same for every document, so the nearest augmented vector is exactly the document with the largest inner product. In this lesson's code the Euclidean top 10 over augmented vectors matches the dot-product top 10 for 100% of the queries."
                        "\n\n"
                        "The rule for choosing is simple: use the measure the encoder was trained with. Read the model's documentation or training code; if it was trained with cosine similarity, normalise once at ingestion and let the index use the inner product or Euclidean distance, which then agree. If it was trained with the dot product, keep the lengths, and use an index that supports inner products or the augmentation above."
                    ),
                },
                {
                    "title": "Numerical details that bite",
                    "body": (
                        "Computing distances through the expansion ‖q‖² + ‖x‖² − 2qᵀx is fast, because the cross term is one matrix product, but it subtracts large numbers that nearly cancel. In float32, which keeps about seven significant digits, the result for a near-duplicate can come out slightly negative. Clip it at zero before taking a square root or comparing it with a threshold, as the build's squared_distances does."
                        "\n\n"
                        "A zero vector, produced for example by an empty text or a document whose every token was filtered out, has no direction, and normalising it divides by zero. Return it as zeros, flag it, and keep it out of the index rather than letting a NaN spread through every distance it touches; the build's normalise_rows leaves such rows at zero."
                        "\n\n"
                        "Normalise once, when vectors enter the store, not on every query, and normalise again whenever vectors are combined. The centroids of an inverted-file index are means of unit vectors and therefore shorter than 1, so comparing a query with them by inner product and by Euclidean distance would give different lists to probe; the build compares by Euclidean distance throughout. Finally, storing vectors in float16 halves memory but keeps only about three significant digits, enough for ranking in most cases but worth checking against float32 on your own queries."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: three measures, three winners",
                "body": (
                    "A query q = (1, 1) is compared with three documents: a = (3, 0.5), long and pointing a little away from q; b = (0.6, 0.6), short and pointing exactly along q; and c = (1.2, 0.9), in between. Their lengths are 3.0414, 0.8485 and 1.5, against 1.4142 for the query."
                    "\n\n"
                    "The dot products are 3.5, 1.2 and 2.1, so a wins. The cosines are 0.8137, 1.0 and 0.9899, so b wins. The Euclidean distances are 2.0616, 0.5657 and 0.2236, so c wins: by the identity, Euclidean distance ranks by ‖x‖² − 2qᵀx, which is 2.25 for a, −1.68 for b and −1.95 for c."
                    "\n\n"
                    "Now scale the query to (10, 10). The dot-product and cosine rankings do not change, but the Euclidean distances become 11.8004, 13.2936 and 12.6590, and a, the longest document, is now the nearest."
                    "\n\n"
                    "Finally, normalise all four vectors. The dot products become the cosines 0.8137, 1.0 and 0.9899, and the squared distances 0.3725, 0 and 0.0201, which are exactly 2 − 2 cos. All three measures now rank b, c, a, and scaling the query no longer matters once it is normalised too."
                ),
            },
            "code": {
                "title": "How much the measures disagree before and after normalisation",
                "source": _CODE_SIMILARITY,
                "explanation": "On raw vectors the dot product's top 10 overlaps the cosine's by only 0.12, Euclidean distance's by 0.39, and 97% of the dot product's results come from the longest 10% of documents. On unit vectors all overlaps are 1.00 and the longest tenth supplies 10% of the results, its fair share. Multiplying the queries by 10 leaves the dot product unchanged at 0.12 but moves Euclidean distance to 0.28. With the extra coordinate, Euclidean search returns exactly the dot-product top 10 for 100% of queries.",
            },
            "practice": [
                "In Step 1 of the build notebook, check the printed vector norms after normalise_rows, then compute the mean squared distance between 1,000 random pairs of rows with squared_distances and compare it with 2 − 2 times their mean cosine.",
                "In section 3 of the lab notebook, rank the documents for the query submit a meter reading by dot product with the raw TF-IDF rows and by cosine, and report the newsletter's position in each.",
                "In Step 4 of the build, compute the norms of the k-means centroids. Why are they shorter than 1, and which centroids are shortest?",
                "In this lesson's code, normalise the documents and then multiply each query by its own random factor between 1 and 10. Do any overlaps change? Explain the result with the three consequences in the first section.",
            ],
            "build_step": 1,
        },
        # ── 5 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Exact nearest-neighbour search",
            "definition": "Comparing the query with every stored vector and keeping the k best, which costs O(n·d) per query but returns the true neighbours and is the ground truth for approximate methods.",
            "application": "A brute-force matrix product is fast enough for hundreds of thousands of vectors and is the reference against which an approximate index's recall is measured.",
            "pitfall": "Expecting space-partitioning trees such as k-d trees to fix high-dimensional search: beyond a few dozen dimensions they degrade towards a full scan.",
            "objectives": [
                "Compute all query-to-collection squared distances with one matrix product and select the k nearest with a partial selection, as top_k_indices and exact_search do in Step 2 of the build.",
                "Estimate the memory and arithmetic of brute-force search for a given collection, and say when it is memory-bound and when batching helps.",
                "Explain with the distance-concentration numbers in this lesson's code why tree-based exact methods degrade towards a full scan in high dimensions.",
            ],
            "sections": [
                {
                    "title": "Brute force as one matrix product",
                    "body": (
                        "Exact search compares the query with every stored vector. Written naively, that is a loop over n vectors with d subtractions each; written well, it is a single matrix product. Expanding the squared distance gives"
                        "\n\n"
                        "    ‖q − x‖² = ‖q‖² + ‖x‖² − 2 qᵀx"
                        "\n\n"
                        "where q is the query, x a stored vector and qᵀx their inner product. The norms ‖x‖² can be computed once when vectors are stored, and for unit vectors they are all 1, so the work per query is the n inner products in Xq, where X is the n × d matrix of stored vectors."
                        "\n\n"
                        "With m queries at once, the products form the matrix Q Xᵀ of size m × n, and linear-algebra libraries compute it at close to the processor's peak speed because each stored vector, once loaded from memory, is reused for all m queries. A single query cannot reuse anything: every vector is read once and used for d multiply-adds, so the speed is set by memory bandwidth, not arithmetic. That is why serving systems batch queries when they can. In the build, one call with all 200 validation queries costs about a quarter of the time per query of 200 separate calls, although part of that gap is Python's overhead per call."
                        "\n\n"
                        "For large n the matrix is computed in blocks of rows, keeping only each block's best candidates, so the m × n matrix never has to exist in memory at once."
                    ),
                },
                {
                    "title": "Selecting the k best",
                    "body": (
                        "Once the n distances of a query are known, the k smallest must be found. Sorting all of them costs O(n log n) comparisons, about 2 × 10⁷ for a million vectors, although only k of them are needed."
                        "\n\n"
                        "Two cheaper methods are standard."
                        "\n\n"
                        "- Partial selection. A quickselect-style partition moves the k smallest values to the front in O(n) expected time without ordering them; only those k are then sorted, in O(k log k). NumPy's argpartition does this, and Step 2 of the build uses it in top_k_indices."
                        "\n"
                        "- A bounded heap. Scan the distances once, keeping a max-heap of the k best so far; a new distance enters only if it beats the heap's worst, at O(log k) per entry. This needs only k values of memory, so it suits distances that arrive in blocks or from several shards."
                        "\n\n"
                        "Ties need a rule. Two documents at exactly the same distance must always come back in the same order, or a test that compares two implementations, or two runs, will fail at random; the build breaks ties by the lower row number. Blocked and sharded search merge in the same way: each block or shard keeps its own top k, and the final top k is selected from the union of those lists, which is exact because a true neighbour must be among the k best of its own block."
                    ),
                },
                {
                    "title": "Why trees stop helping",
                    "body": (
                        "In two or three dimensions, exact search does not need a full scan. A k-d tree splits the space on one coordinate at a time into nested boxes; a query descends to its own box, finds a provisional neighbour, and then visits only boxes that could contain something closer, which it decides by comparing the box's distance from the query with the current k-th best distance. When neighbours are much closer than typical points, most boxes are pruned."
                        "\n\n"
                        "In high dimensions that condition fails. Distances concentrate: the nearest and the farthest point end up at similar distances from a query. This lesson's code measures it for uniformly random points. The ratio of the nearest to the farthest distance rises from 0.003 in 2 dimensions to 0.822 in 512, and the number of points within 1.1 times the nearest distance rises from about 1 to 6,833 of 20,000. A ball that contains a third of the collection intersects almost every box, so the tree visits almost every leaf and adds its own overhead to a full scan."
                        "\n\n"
                        "Real embeddings are not uniform: they lie near lower-dimensional structure, so concentration is milder than in the worst case. But a few dozen effective dimensions are enough to defeat exact pruning, which is why approximate methods, which give up the guarantee, dominate vector search."
                    ),
                },
                {
                    "title": "Exact search as the ground truth",
                    "body": (
                        "Even when an approximate index serves the traffic, exact search remains in the system, in three roles."
                        "\n\n"
                        "1. The reference for recall. An approximate index is judged by the share of the exact top k it returns, its recall@k, which can only be computed if the exact answer is known. The build computes it once for the 200 validation queries and once for the 200 test queries, and every index in Steps 3 to 9 is measured against it."
                        "\n"
                        "2. The fallback for small candidate sets. When a metadata filter keeps only a few dozen rows, scanning them exactly is both cheaper and better than any index; in Step 7 of the build, a filter that keeps 56 of 10,000 documents costs 56 distances exactly, against 963 for an IVF search that still misses most of the answer."
                        "\n"
                        "3. The baseline for latency. In the build, brute force over 10,000 vectors takes about a third of a millisecond per query; an index that is slower than that, at that scale, is not worth its memory."
                        "\n\n"
                        "So keep a brute-force path in every vector database, and make sure it uses exactly the same distance, normalisation and tie-breaking as the index it checks; otherwise a recall of 0.95 may measure disagreement about conventions rather than approximation."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what brute force costs at a million vectors",
                "body": (
                    "Take a collection of n = 1,000,000 embeddings with d = 768 dimensions, stored as 32-bit floats. The vectors alone take 1,000,000 × 768 × 4 = 3.072 GB of memory."
                    "\n\n"
                    "One query needs n · d = 768 million multiply-adds. Answered alone, it must also read all 3.072 GB from memory; at a memory bandwidth of 20 GB per second, an assumed figure for illustration, that takes about 0.15 s, whatever the processor's arithmetic speed."
                    "\n\n"
                    "Now batch 1,000 queries. The product of the 1,000 × 768 query matrix with the 768 × 1,000,000 collection needs 7.68 × 10¹¹ multiply-adds, or 1.536 × 10¹² floating-point operations. Each stored vector is read once and used 1,000 times, so arithmetic becomes the limit: at a sustained 10¹² operations per second, also an assumed figure, the batch takes 1.5 s, which is 1.5 ms per query, a hundred times less than answering the queries one by one."
                    "\n\n"
                    "Selecting the top 10 of a million distances by sorting would cost about n log₂ n ≈ 2.0 × 10⁷ comparisons per query; partial selection needs a few million. At this scale exact search is feasible for offline evaluation and batch jobs, but too slow and too memory-hungry for interactive search at high query rates."
                ),
            },
            "code": {
                "title": "Distance concentration: why exact pruning fails in high dimensions",
                "source": _CODE_CONCENTRATION,
                "explanation": "For 20,000 uniformly random points, the ratio of the nearest to the farthest distance from a query rises from 0.003 in 2 dimensions to 0.132, 0.440, 0.671 and 0.822 as the dimension grows to 8, 32, 128 and 512. The number of points within 1.1 times the nearest distance grows from 1.2 to 6,833.3, 34.17% of the collection, so any method that prunes by distance bounds must inspect a large share of it. The last line checks that argpartition followed by sorting the selected 10 gives exactly the full sort's top 10.",
            },
            "practice": [
                "In Step 2 of the build notebook, time exact_search(Q_val, X, K) once for all 200 validation queries and compare the time per query with the median of the one-query calls that measure reports. Explain the difference with this lesson's first section.",
                "Rerun this lesson's code with points on a 4-dimensional patch inside the space, X = rng.random((n, 4)) @ rng.normal(size=(4, d)), and the same for Q. How do the two printed columns change, and what does that suggest about real embeddings?",
                "Write a version of top_k_indices that uses heapq.nsmallest on one row of 10,000 distances and check that it returns the same rows as yours, ties included.",
                "Estimate the memory and the multiply-adds per query of brute force over 50 million 384-dimensional float32 vectors, and decide whether 100 queries per second fit on a machine that sustains 2 × 10¹² operations per second.",
            ],
            "build_step": 2,
        },
        # ── 6 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Locality-sensitive hashing",
            "definition": "Random projections that hash similar vectors into the same bucket with higher probability than dissimilar ones, so a query is compared only with the candidates sharing its buckets.",
            "application": "Random-hyperplane hashing approximates cosine similarity; several tables of short codes trade memory for recall, with guarantees that hold in probability.",
            "pitfall": "Using one table with long codes: buckets become so small that true neighbours are missed, so recall has to be measured against brute force, not assumed.",
            "objectives": [
                "Derive the collision probability 1 − θ/π of one random hyperplane and check it against measured bit agreement, as Step 3 of the build does.",
                "Compute the probability that a pair at a given angle shares a bucket in at least one of L tables of b-bit keys, and choose b and L for a target.",
                "Implement hyperplane_keys and lsh_candidates and measure recall@10, candidates scanned and memory against exact search.",
            ],
            "sections": [
                {
                    "title": "Locality-sensitive families",
                    "body": (
                        "An ordinary hash function scatters similar inputs as far apart as dissimilar ones. A locality-sensitive hash does the opposite on purpose: it is drawn at random from a family of functions chosen so that close points collide often and distant points rarely. Formally, a family is useful for a distance threshold r and an approximation factor c > 1 when"
                        "\n\n"
                        "    P[h(x) = h(y)] ≥ p₁ if dist(x, y) ≤ r,   and   P[h(x) = h(y)] ≤ p₂ if dist(x, y) ≥ c·r,   with p₁ > p₂"
                        "\n\n"
                        "where the probability is over the random choice of h. Each similarity has its own family: random hyperplanes for the angle between vectors, MinHash for the Jaccard similarity of sets, and random projections cut into intervals for Euclidean distance."
                        "\n\n"
                        "Search then needs no comparison with the whole collection. Every stored vector is placed in the bucket named by its hash; a query computes its own hash and is compared only with the vectors in that bucket. The guarantee is probabilistic: a near neighbour is found with a probability that can be raised as high as wanted, at a cost in memory and candidates, which is the subject of the third section."
                    ),
                },
                {
                    "title": "Why a random hyperplane measures the angle",
                    "body": (
                        "Draw a vector r with independent standard normal entries and define one bit, h(x) = 1 if rᵀx > 0 and 0 otherwise. Geometrically, r is the normal of a random hyperplane through the origin and the bit says on which side x lies."
                        "\n\n"
                        "Take two vectors x and y at an angle θ. Only the component of r in the plane spanned by x and y affects the two signs, and because the standard normal distribution is rotationally symmetric, the direction of that component is uniform around the circle. The two bits differ exactly when the hyperplane's trace in that plane, a line through the origin, falls between x and y. A line through the origin has two opposite directions, so it separates x and y when either of them falls in the angle θ between the vectors, which happens with probability 2θ / 2π. Hence"
                        "\n\n"
                        "    P[h(x) = h(y)] = 1 − θ / π"
                        "\n\n"
                        "which depends only on the angle, so it suits cosine similarity. The build checks the formula on its collection: for pairs between 0.4 and 0.6 rad apart, one bit agrees 0.828 of the time against a predicted 0.829, and for nearly perpendicular pairs, 0.492 against 0.493."
                    ),
                },
                {
                    "title": "Amplification with bits and tables",
                    "body": (
                        "One bit separates near pairs from far ones only weakly: 0.81 against 0.52 for angles of 0.6 and 1.5 rad. Two operations sharpen it."
                        "\n\n"
                        "- AND: concatenate b bits from b independent hyperplanes into one key. Two vectors share the key with probability p^b, where p = 1 − θ/π. Far pairs then almost never collide, but neither, too often, do near ones."
                        "\n"
                        "- OR: build L independent tables and take as candidates everything that shares the query's bucket in any of them. A pair is found with probability"
                        "\n\n"
                        "    P(found) = 1 − (1 − p^b)^L"
                        "\n\n"
                        "As a function of the angle, this is an S-shaped curve: b moves the steep part towards small angles and L lifts the plateau for near pairs. This lesson's code confirms the formula by simulation, for example 0.730 predicted and 0.720 measured at 0.6 rad with b = 12 and L = 16."
                        "\n\n"
                        "Every table costs memory, one entry per stored vector, and every candidate costs an exact distance in the re-ranking that follows. So b and L are chosen together: b large enough that far points rarely become candidates, L large enough that near points are rarely missed. Multi-probe LSH reduces the number of tables by also visiting buckets whose keys differ from the query's in a bit or two."
                    ),
                },
                {
                    "title": "What the measurements show",
                    "body": (
                        "Step 3 of the build measures LSH on its 10,000 documents. With 12-bit keys, 8 tables find 0.283 of the true top 10 and 16 tables 0.471; with 8-bit keys, 16 tables reach 0.828 but re-rank 737 candidates, 7.4% of the collection. The best setting tried, 64 tables of 12 bits, reaches 0.878, and none reaches 0.95."
                        "\n\n"
                        "The formula explains why. The tenth neighbour of a typical query lies at a squared distance of about 0.664, an angle of 0.84 rad, where p = 0.733 and 64 tables of 12 bits find a pair with probability 0.79. The first neighbour, at 0.63 rad, is found with probability 0.99. Recall@10 is limited by the farthest of the ten, and the angles of true neighbours in real data are often not much smaller than those of mere near-misses."
                        "\n\n"
                        "LSH is easy to build, needs no training, can be updated by hashing each new vector, and comes with a guarantee that holds for any data. Indexes that adapt to the data reached 0.95 on the same collection where LSH could not: the inverted file with 963 distances per query and 8 extra bytes per vector, the graph with 140 distances and about 82 bytes of links per vector, against 512 extra bytes per vector for 64 LSH tables. Whatever the method, measure its recall against brute force; never infer it from the formula alone."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: choosing bits and tables for two kinds of pair",
                "body": (
                    "Consider a near pair at an angle of 0.6 rad and a far pair at 1.5 rad, close to a right angle. One random hyperplane gives them the same bit with probabilities p = 1 − 0.6/π = 0.809 and p = 1 − 1.5/π = 0.523."
                    "\n\n"
                    "With keys of b = 12 bits, they share one table's bucket with probabilities 0.809¹² = 0.0786 and 0.523¹² = 0.00041. One table would find the near pair less than one time in twelve."
                    "\n\n"
                    "With L = 16 tables, the near pair is found with probability 1 − (1 − 0.0786)¹⁶ = 0.730 and the far pair with 1 − (1 − 0.00041)¹⁶ = 0.0066. In a collection of 10,000 vectors that are mostly at right angles to the query, about 66 of them would become candidates by chance, a cheap re-ranking."
                    "\n\n"
                    "Raising L to 64 lifts the near pair to 0.995, while the far pair rises only to 0.026, about 260 chance candidates. The memory grows fourfold: 64 tables store 640,000 row numbers, 5.1 MB at 8 bytes each, twice the 2.56 MB of the vectors themselves in the build's collection. The S-curve has moved up for near pairs much faster than for far ones, which is the whole point of amplification, but it is paid for in memory."
                ),
            },
            "code": {
                "title": "The S-curve of LSH, predicted and simulated",
                "source": _CODE_LSH,
                "explanation": "Pairs at fixed angles in 64 dimensions are hashed with b-bit keys in L tables. With 4 bits and 4 tables even nearly perpendicular pairs collide often, 0.266 predicted and 0.265 measured at 1.5 rad. With 12 bits and 16 tables, pairs at 0.3 rad are found 0.998 of the time, at 0.6 rad 0.720 and at 1.5 rad 0.007. With 64 tables the pair at 0.6 rad reaches 0.994, while the far pair rises only to 0.025. Every measured value lies within 0.011 of 1 − (1 − p^b)^L.",
            },
            "practice": [
                "In Step 3 of the build notebook, fix L = 32 tables and measure recall@10 and candidates for b = 6, 8, 10, 12 and 14 bits. Where does the formula with the tenth neighbour's angle of 0.84 rad predict the recall well, and where not?",
                "Extend lsh_candidates to multi-probe LSH: also visit the buckets whose keys differ from the query's in one bit. How many tables of 12 bits does it need to match 64 tables without probing?",
                "With this lesson's code, find the smallest L for b = 10 such that pairs at 0.6 rad are found at least 0.95 of the time, and report the chance of finding pairs at 1.5 rad.",
                "Compute the memory of 64 LSH tables over 100 million vectors with 4-byte row numbers, and compare it with the vectors themselves at 768 float32 dimensions.",
            ],
            "build_step": 3,
        },
        # ── 7 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Product quantisation",
            "definition": "Splitting each vector into sub-vectors, replacing each with the nearest of a small learned set of centroids and storing only the centroid codes, compressing a vector to a few bytes.",
            "application": "Distances come from per-sub-space lookup tables (asymmetric distance computation), so billions of vectors fit in memory; a short list is then re-ranked with full vectors.",
            "pitfall": "Reporting recall from compressed distances alone: quantisation error reorders close candidates, so re-rank with exact vectors or report the loss.",
            "objectives": [
                "Explain why m codebooks of 256 centroids give 256^m possible reconstructions while storing only m × 256 centroids, and compute the memory of a PQ-encoded collection.",
                "Implement encoding and asymmetric distance computation with a look-up table, as pq_encode and adc_distances do in Step 5 of the build, and state the cost of each.",
                "Measure what quantisation does to recall@10, with and without re-ranking a short list, and choose m and the re-ranking depth from those measurements.",
            ],
            "sections": [
                {
                    "title": "Why a product of codebooks",
                    "body": (
                        "Vector quantisation replaces each vector by the closest of K centroids learned with k-means and stores only the centroid's index, log₂ K bits. To keep the error small in 64 or 768 dimensions, K would have to be astronomically large: a 64-bit code would need 2⁶⁴ centroids, which can be neither trained nor stored."
                        "\n\n"
                        "Product quantisation sidesteps this by splitting each vector x into m sub-vectors of d/m coordinates, x = (x₁, …, x_m), and quantising each sub-vector with its own codebook C_j of K centroids:"
                        "\n\n"
                        "    q(x) = (c₁(x₁), …, c_m(x_m)),   c_j(x_j) = the centroid of C_j closest to x_j"
                        "\n\n"
                        "The code is the list of m indices. With K = 256 each index fits in one byte, so a vector costs m bytes, and the set of possible reconstructions is the Cartesian product of the codebooks, 256^m vectors, while only m × 256 centroids of d/m coordinates are stored. With m = 8 that is 2⁶⁴ reconstructions from 2,048 centroids."
                        "\n\n"
                        "Training runs k-means m times on low-dimensional sub-vectors, which is cheap: in the build, 8 codebooks of 256 centroids are learned and 10,000 vectors encoded in about a second. The method assumes that sub-spaces can be quantised independently, which works best when correlated coordinates fall into the same sub-vector; learning a rotation of the data before splitting it is a common refinement."
                    ),
                },
                {
                    "title": "Symmetric and asymmetric distances",
                    "body": (
                        "There are two ways to compare a query with a code. The symmetric distance quantises the query too and reads every distance from tables of centroid-to-centroid distances. The asymmetric distance (ADC) keeps the query exact and approximates only the stored vector:"
                        "\n\n"
                        "    ‖q − q(x)‖² = Σ_j ‖q_j − c_j(x_j)‖²"
                        "\n\n"
                        "The squared distance splits over sub-spaces, so before scanning, the query fills a table T of m × K entries, T[j, c] = ‖q_j − C_j[c]‖², at a cost of K · d multiply-adds. After that, the distance to any code is the sum of m table entries. ADC is more accurate than the symmetric version, because only one of the two vectors carries quantisation error, and it costs the same per code."
                        "\n\n"
                        "Compared with an exact distance, which needs d multiply-adds and d·4 bytes of memory traffic, an ADC distance needs m additions and m bytes. With d = 64 and m = 8 that is 8 operations against 64, and 8 bytes against 256. In the build's pure NumPy the scan over all 10,000 codes was no faster than brute force, because indexing the table costs more than a matrix product in NumPy; in compiled code, where the table stays in the processor's cache, the advantage is real. The gain that holds everywhere is memory."
                    ),
                },
                {
                    "title": "Choosing m, K and the training data",
                    "body": (
                        "A code has m · log₂ K bits, and the designer decides how to spend them."
                        "\n\n"
                        "- More sub-vectors (larger m) means shorter sub-vectors, each quantised more finely relative to its dimension, so the error falls. In this lesson's code the mean squared error falls from 0.166 with 2 bytes per vector to 0.117 with 4 and 0.046 with 8, and the recall@10 of ADC alone rises from 0.484 to 0.645 and 0.775."
                        "\n"
                        "- More centroids per codebook (larger K) also lowers the error, but the table grows with K and codes beyond 8 bits no longer fit one byte, so K = 256 is the usual choice."
                        "\n"
                        "- m must divide d, and sub-vectors of 4 to 16 dimensions are typical."
                        "\n\n"
                        "The codebooks are only as good as the sample they are trained on. A sample unlike the indexed data, for example from an older version of the collection or from another encoder, leaves parts of the space with few nearby centroids and large errors there. Train on a random sample of the vectors that will be encoded, retrain when the collection changes substantially, and monitor the mean quantisation error of new vectors, which rises when they drift away from the training data."
                    ),
                },
                {
                    "title": "Re-ranking and the inverted file",
                    "body": (
                        "Quantisation error is larger than the gaps between close neighbours. In Step 5 of the build, the mean squared error of a reconstruction is 0.251 while the nearest neighbour lies at a mean squared distance of 0.381, so the codes cannot order close candidates reliably: ADC alone finds 0.722 of the true top 10. The cure is to treat ADC as a filter. Keep the best few dozen candidates by ADC, read their full vectors and re-rank exactly: the best 50 give 0.997 and the best 100 give 1.000 in the build."
                        "\n\n"
                        "The full vectors do not need to be in memory for this. Fifty random reads per query from a solid-state disk are affordable, so a system can hold billions of 8-to-64-byte codes in memory and the full vectors on disk."
                        "\n\n"
                        "Scanning every code is still linear in n. Combining PQ with an inverted file, IVF-PQ, scans only the codes in the probed cells. In Exercise 1 of the build, 8 probed cells with 50 candidates re-ranked reach 0.950, close to plain IVF's 0.951 at the same probe, while holding codes rather than vectors for the scan. Production IVF-PQ encodes each vector's residual from its cell's centroid rather than the vector itself, which reduces the error further because residuals are smaller and more alike than the vectors."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a hundred million embeddings in memory",
                "body": (
                    "Suppose a collection of n = 100,000,000 embeddings with d = 768 dimensions. Stored as 32-bit floats, the vectors take 100,000,000 × 768 × 4 bytes = 307.2 GB, more than the memory of most single servers."
                    "\n\n"
                    "Encode them with m = 96 sub-vectors of 8 dimensions and K = 256 centroids per sub-space. Each vector becomes 96 bytes, so the codes take 9.6 GB, a compression factor of 3,072/96 = 32. The codebooks add 96 × 256 × 8 × 4 = 786,432 bytes, under 1 MB for the whole collection."
                    "\n\n"
                    "For each query, ADC first fills a table of 96 × 256 = 24,576 entries, which costs 256 × 768 = 196,608 multiply-adds, the work of 256 exact distances and negligible next to a scan of 100 million codes. Each code then needs 96 table look-ups and additions instead of 768 multiply-adds, eight times fewer operations, reading 96 bytes instead of 3,072."
                    "\n\n"
                    "Re-ranking the best 100 candidates per query reads 100 full vectors, 307,200 bytes, from wherever they are stored. If the collection is also split into an inverted file and only 1% of the codes are scanned, the scan per query touches 1,000,000 codes, 96 MB, rather than 9.6 GB."
                ),
            },
            "code": {
                "title": "More bytes per vector, less error; re-ranking recovers the rest",
                "source": _CODE_PQ,
                "explanation": "3,000 vectors of 32 dimensions are encoded with 2, 4 and 8 codebooks of 256 centroids, that is 2, 4 or 8 bytes instead of 128. The mean squared error falls from 0.166 to 0.117 and 0.046, and the recall@10 of ADC alone rises from 0.484 to 0.645 and 0.775. Re-ranking the 50 best candidates by ADC with the full vectors lifts recall to 0.902, 0.981 and 0.999: compressed distances are good at finding candidates and poor at ordering them.",
            },
            "practice": [
                "In Step 5 of the build notebook, retrain the codebooks with m = 4 and m = 16 (16 sub-vectors of 4 dimensions) and report the quantisation error and the recall@10 of ADC alone and with 50 re-ranked.",
                "Change this lesson's code to use 16 centroids per codebook (half a byte per sub-vector) with m = 8 and m = 16, and compare the error with 256 centroids at the same number of bytes.",
                "In Exercise 1 of the build, encode each vector's residual X − centroids[label] instead of the vector, compute ADC against q − centroid for each probed cell, and compare recall@10 at n_probe 8.",
                "Compute the memory of one billion 128-dimensional vectors as float32 and as PQ codes with m = 16, and the size of the ADC table per query.",
            ],
            "build_step": 5,
        },
        # ── 8 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Graph-based approximate search",
            "definition": "Linking each vector to some of its near neighbours and answering a query by greedy best-first traversal, with a hierarchy of sparser layers to start the walk close to the target.",
            "application": "Hierarchical navigable small-world graphs give high recall at low latency; the number of links and the search breadth trade memory and time for recall.",
            "pitfall": "Ignoring build cost and updates: graph indexes are expensive to construct, and deletions degrade them unless the graph is repaired or rebuilt.",
            "objectives": [
                "Implement beam search over a proximity graph with a beam width ef, counting the distances it computes, as beam_search does in Step 6 of the build.",
                "Explain how the level distribution P(level ≥ l) = M^(−l) and the neighbour-selection heuristic make a graph navigable, using the build's naive and heuristic graphs.",
                "Weigh a graph index's recall and work per query against its build time, memory and behaviour under deletions.",
            ],
            "sections": [
                {
                    "title": "Greedy routing and small worlds",
                    "body": (
                        "A proximity graph links every stored vector to a few others near it. To answer a query, start at some node and repeatedly move to the neighbour closest to the query, stopping when no neighbour is closer than the current node. Each step computes only a handful of distances, so if the walk is short and ends at the true nearest neighbour, the search costs a tiny fraction of a full scan."
                        "\n\n"
                        "Two things go wrong with links to nearest neighbours only. Walks are long, because each step moves only a short distance; and they stop in local minima, nodes closer to the query than all their neighbours but not the closest overall. On clustered data the second problem dominates: a walk that starts in the wrong cluster has no link leading out of it. In this lesson's code, with 6 nearest-neighbour links per point and 20 clusters, a greedy walk finds the true nearest neighbour for only 7% of queries."
                        "\n\n"
                        "Networks in which a few long links connect distant regions are called small worlds: most nodes can reach most others in a few hops. Adding just 2 random long links per point lifts the same greedy walk to 42%, and a beam of width 16 to 95%, while visiting 125 of 3,000 points."
                    ),
                },
                {
                    "title": "The hierarchy of layers",
                    "body": (
                        "Random long links help, but a walk still begins far from the target. A hierarchical navigable small-world graph (HNSW) organises the long links into layers. Every node draws a level l from a geometric distribution,"
                        "\n\n"
                        "    P(level ≥ l) = M^(−l),   l = 0, 1, 2, …"
                        "\n\n"
                        "where M is the number of links per node, and appears in its own layer and every layer below. Layer 0 holds all n nodes, layer 1 about n/M, layer 2 about n/M², so the top layer has a handful of nodes and the number of layers grows like log_M n. Links within a layer join nodes that are close relative to that layer's density, so upper layers contain the long links."
                        "\n\n"
                        "A search enters at the single node of the top layer and walks greedily, with a beam of 1, to the closest node of that layer; that node becomes the entry point of the layer below, and so on down to layer 0. There the walk is already near the query, and a beam search with width ef collects the final candidates:"
                        "\n\n"
                        "    for layer from top to 1:  entry ← greedy walk(layer, query, entry)"
                        "\n"
                        "    candidates ← beam search(layer 0, query, entry, ef);  return the k best"
                        "\n\n"
                        "In the build, the 10,000 nodes sit on 7 levels, with 1,205 nodes on level 1, 158 on level 2 and 21 on level 3."
                    ),
                },
                {
                    "title": "Building the graph and choosing links",
                    "body": (
                        "Nodes are inserted one at a time. A new node draws its level, descends greedily through the layers above it, and on each of its own layers runs a beam search of width ef_construction to collect candidate neighbours. It then links to M of them and they link back; a list may hold up to M links on the upper layers and 2M on layer 0, and one that grows past its limit is pruned with the same selection rule."
                        "\n\n"
                        "The rule matters more than it seems. Keeping the M closest candidates sends all links in the same direction on clustered data, into the dense core around the node. The HNSW heuristic keeps a candidate only if it is closer to the new node than to every neighbour already kept, which keeps one link per direction and preserves the links between clusters."
                        "\n\n"
                        "Step 6 of the build compares the two rules on the same 10,000 vectors. With the closest-M rule recall@10 stalls at 0.585 for ef = 10 and 0.809 for ef = 80, and 22 nodes cannot be reached on layer 0 from the entry point. With the heuristic, recall@10 is 0.961 at ef = 10 with 140 distances per query and 1.000 at ef = 40 with 272, about 2.7% of a full scan, while using fewer links per node, 10.3 against 12.7. Larger M and ef_construction raise recall further and cost memory and build time."
                    ),
                },
                {
                    "title": "Costs, updates and deletions",
                    "body": (
                        "A graph index pays for its fast queries elsewhere."
                        "\n\n"
                        "- Build time. Every insertion is itself a search. In the build, inserting 10,000 nodes took about 5.5 seconds in Python against 0.1 seconds for the k-means of an inverted file."
                        "\n"
                        "- Memory. Each node stores its links, about 10 row numbers on layer 0 in the build, roughly 82 bytes per vector at 8 bytes each, on top of the vector. The walk jumps between unrelated memory locations, so graph and vectors must fit in fast memory; compressing the vectors with PQ makes the distances along the walk approximate."
                        "\n"
                        "- Deletions. Removing a node removes the links through it. In Exercise 2 of the build, deleting 29% of the nodes without repair drops recall@10 at ef = 10 from 0.955 for a graph rebuilt from the survivors to 0.843. Systems therefore mark deleted nodes and keep walking through them without returning them, repair the links of their neighbours, or rebuild periodically."
                        "\n"
                        "- Filters. A filter that removes most nodes can disconnect the part of the graph a query is allowed to see, so selective filters are usually served by a scan of the matching rows instead."
                        "\n\n"
                        "In exchange, graphs reach high recall with the least work per query of the indexes in this course, and ef can be set per query without rebuilding."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how many nodes live on each level",
                "body": (
                    "Take M = 8, as in the build, and n = 10,000 nodes. Each node reaches level 1 or higher with probability 8⁻¹ = 0.125, level 2 or higher with 8⁻² = 0.0156, and so on, so the expected numbers of nodes on each level are:"
                    "\n\n"
                    "- level 1 or higher: 10,000/8 = 1,250;"
                    "\n"
                    "- level 2 or higher: 10,000/64 = 156.25;"
                    "\n"
                    "- level 3 or higher: 10,000/512 = 19.5;"
                    "\n"
                    "- level 4 or higher: 10,000/4,096 = 2.44;"
                    "\n"
                    "- level 5 or higher: 0.31."
                    "\n\n"
                    "The build's graph drew 1,205, 158 and 21 nodes for levels 1 to 3, then 5, 1 and 1 for levels 4 to 6: close to the expectation, with the usual randomness in the sparse top levels. The expected number of levels is about log₈ 10,000 ≈ 4.4 above level 0."
                    "\n\n"
                    "Each upper level adds few links: 1,205 nodes with at most 8 links each on level 1, against 10,000 nodes with up to 16 on level 0, so the upper levels add at most about a tenth to the links of the base layer, whose nodes average 10.3 links in the build. A collection ten times larger needs only about one more level, log₈ 10 ≈ 1.1, so the greedy descent grows by roughly one short walk per tenfold increase in n."
                ),
            },
            "code": {
                "title": "Long links let a beam search escape a cluster",
                "source": _CODE_GRAPH,
                "explanation": "3,000 points in 20 tight clusters each link to their 6 nearest neighbours. A search from a random node finds the true nearest neighbour of a query for only 7% of queries with ef = 1 and 11% with ef = 16, visiting 28 to 59 points: it cannot leave the starting cluster. Adding 2 random long links per point raises this to 42%, 69% and 95% for ef = 1, 4 and 16, visiting 56 to 125 of the 3,000 points. Long links and a wider beam work together.",
            },
            "practice": [
                "In Step 6 of the build notebook, build the heuristic graph with M = 4 and M = 16 and report the build time, the links per node and recall@10 at ef = 10 and 40.",
                "Write a variant of beam_search that walks through rows marked deleted but never returns them, and compare its recall in Exercise 2 of the build with the graph from remove_nodes.",
                "In this lesson's code, replace the random long links by one link from each point to the nearest point of another cluster, and compare recall at the same ef.",
                "For n = 10⁸ and M = 16, compute the expected number of nodes on levels 1 to 3 and the expected number of levels.",
            ],
            "build_step": 6,
        },
        # ── 9 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Inverted-file indexes",
            "definition": "Partitioning vectors into clusters with k-means and, at query time, searching only the few clusters whose centroids lie closest to the query.",
            "application": "The number of clusters probed is the recall-latency knob; combined with product quantisation (IVF-PQ) it scales to very large collections.",
            "pitfall": "Training the partition on a sample unlike the data being indexed, which yields unbalanced clusters and slow, low-recall probes.",
            "objectives": [
                "Implement Lloyd's k-means and an inverted-file search over the n_probe closest cells, as kmeans and ivf_search do in Step 4 of the build.",
                "Derive the cost n_lists + n_probe · n / n_lists of a query, choose the number of lists from it, and explain why unequal lists cost more than the formula says.",
                "Diagnose a partition trained on unrepresentative data from its list sizes and its recall at a fixed n_probe.",
            ],
            "sections": [
                {
                    "title": "Cells, centroids and the probe",
                    "body": (
                        "An inverted file divides the space into cells. Each centroid c_j owns the vectors closer to it than to any other centroid, a region called its Voronoi cell, and the index stores, for each cell, the list of row numbers that fall in it. The name comes from text retrieval, where an inverted index stores for each term the list of documents containing it; here the cell plays the role of the term."
                        "\n\n"
                        "A query is first compared with the n_lists centroids, then exactly with the vectors in the n_probe cells whose centroids are closest. If neighbours always shared the query's cell, one probe would suffice. They do not: a query near the boundary between cells has some of its neighbours on the other side, and in high dimensions most queries are near some boundary. Each additional probe recovers part of what the previous ones missed, at a cost that grows linearly."
                        "\n\n"
                        "Step 4 of the build shows the shape of the curve on 10,000 vectors and 100 cells. One probe finds 0.667 of the true top 10; 2, 4 and 8 probes find 0.826, 0.917 and 0.951; 16 and 32 find 0.972 and 0.991. Each doubling of the work closes roughly half of the remaining gap, so the last few neighbours are the most expensive."
                    ),
                },
                {
                    "title": "The cost model and the number of lists",
                    "body": (
                        "With n vectors in n_lists cells of equal size, one query computes n_lists distances to centroids and then n_probe · n / n_lists distances to vectors:"
                        "\n\n"
                        "    cost(n_lists) = n_lists + n_probe · n / n_lists"
                        "\n\n"
                        "Setting the derivative 1 − n_probe · n / n_lists² to zero gives the best number of lists, n_lists = √(n_probe · n), and a cost of 2√(n_probe · n). For one probe over a million vectors that is 1,000 lists and 2,000 distances, 0.2% of a full scan. In practice more lists than this optimum are common, because the centroid comparison can itself use an index and because smaller cells make each probe cheaper."
                        "\n\n"
                        "Cells are never exactly equal, and inequality costs more than it seems. If queries come from the same distribution as the data, a cell holding a share p_j of the vectors is also the closest cell for about a share p_j of the queries. The expected number of vectors scanned by one probe is then"
                        "\n\n"
                        "    E[scanned] = Σ_j p_j · (p_j · n) = n · Σ_j p_j²"
                        "\n\n"
                        "which is smallest, n / n_lists, when all cells are equal, and grows with every imbalance: a cell with twice the average size is probed twice as often and costs twice as much each time."
                    ),
                },
                {
                    "title": "Training the partition",
                    "body": (
                        "The centroids come from k-means. Lloyd's algorithm alternates two steps, assigning every training vector to its closest centroid and moving every centroid to the mean of its vectors; each step can only lower the within-cell sum of squared distances, so the algorithm converges, though only to a local optimum that depends on the seeded start. A centroid that loses all its vectors keeps its previous position in the build's version, rather than becoming the mean of nothing."
                        "\n\n"
                        "Training on the whole collection is unnecessary and slow, so k-means usually runs on a sample with many vectors per centroid. The sample must look like the data that will be indexed. This lesson's code trains 64 cells on two samples of 2,000 vectors from 40 topics. A random sample gives lists of at most 1,006 vectors and recall@10 of 0.994 with 4 probes. A sample drawn from only 10 of the topics, as happens when an index is trained on last month's data or on one customer's documents, places most centroids where the sample was; the other 30 topics share a few cells, the largest list grows to 1,808 vectors, a query scans 2,294 vectors instead of 1,155, and recall falls to 0.692."
                        "\n\n"
                        "The same failure develops slowly when the collection drifts after training, so monitor the list sizes, not only latency."
                    ),
                },
                {
                    "title": "Updates, drift and combinations",
                    "body": (
                        "An inverted file is easy to update. A new vector is compared with the centroids and appended to the list of the closest one, with no retraining, which is what the build's VectorDatabase does when documents are upserted after the index exists. A deletion is a tombstone: the row stays in its list and is skipped by the same mask that applies metadata filters."
                        "\n\n"
                        "What updates cannot fix is a partition that no longer fits. If new vectors concentrate in a region that had few training vectors, a few lists grow large, queries in that region become slow, and their recall at a fixed n_probe falls. Useful signals are the ratio of the largest list to the average, the share of new vectors assigned to the five largest lists, and recall measured on sampled queries. When they degrade, retrain k-means on a fresh sample and rebuild the lists, which for an inverted file takes seconds to minutes rather than hours."
                        "\n\n"
                        "The inverted file is also a container for other techniques. Within each cell the vectors can be stored as product-quantisation codes, which is IVF-PQ, and the cell's lists can be split across shards. Its knob, n_probe, can be chosen per query: wide for a query with a selective filter, narrow for a latency-critical one."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: sizing an inverted file for ten million vectors",
                "body": (
                    "Take n = 10,000,000 vectors. With one probe, the best number of lists is √n ≈ 3,162, and a query computes 3,162 distances to centroids plus 10,000,000 / 3,162 ≈ 3,162 to vectors: 6,325 distances in all, 0.063% of a full scan."
                    "\n\n"
                    "One probe gives low recall, so suppose validation shows that 16 probes are needed. With 4,096 lists a query costs 4,096 + 16 × 10,000,000 / 4,096 = 4,096 + 39,062 ≈ 43,158 distances, 0.43% of a full scan. The formula's optimum for 16 probes is √(16 × 10,000,000) ≈ 12,649 lists, which costs 2 × 12,649 = 25,298 distances, 0.25%. Going much further, to 65,536 lists, raises the cost again, to 65,536 + 2,441 ≈ 67,977, because the centroid comparison now dominates; that is the point at which systems put an index on the centroids themselves."
                    "\n\n"
                    "These costs assume equal lists. If training left the lists unequal, with Σ p_j² twice its minimum, the vector part of every cost doubles: with 4,096 lists and 16 probes the query would scan about 78,000 vectors instead of 39,000. The number of lists and n_probe must then be re-validated, not inferred."
                ),
            },
            "code": {
                "title": "A partition trained on the wrong sample",
                "source": _CODE_IVF,
                "explanation": "20,000 vectors from 40 topics are indexed in 64 cells and searched with 4 probes. Trained on a random sample of 2,000 vectors, the largest list holds 1,006 vectors, a query scans 1,155 and recall@10 is 0.994. Trained on 2,000 vectors from only 10 topics, the largest list holds 1,808, a query scans 2,294, twice as many, and recall@10 falls to 0.692, because most centroids sit where the sample was and the rest of the data crowds into a few cells.",
            },
            "practice": [
                "In Step 4 of the build notebook, rebuild the index with 25 and 400 lists and measure recall@10 and work at n_probe = 1, 4 and 16. Which number of lists reaches 0.95 with the least work?",
                "From the list sizes of the build's index, compute n · Σ p_j² and compare it with the mean number of vectors scanned by ivf_search with one probe.",
                "In this lesson's code, retrain on the full collection after training on the 10-topic sample and report how the largest list and recall change.",
                "Using the build's VectorDatabase, upsert 3,000 documents drawn with a different make_collection seed but only from one category, and track the largest list size before and after.",
            ],
            "build_step": 4,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Hybrid search and re-ranking",
            "definition": "Combining lexical and dense candidate lists, for example by reciprocal-rank fusion, then reordering the top candidates with a slower, more accurate model such as a cross-encoder.",
            "application": "Retrieve a few hundred candidates cheaply, re-rank the top few dozen with a cross-encoder or a late-interaction model, and measure what each stage adds.",
            "pitfall": "Fusing raw scores from different systems: BM25 and cosine scores live on different scales, so fuse ranks or calibrate the scores first.",
            "objectives": [
                "Explain from per-query-type results, such as those in section 7 of the lab notebook, why lexical and dense retrieval fail on different queries.",
                "Compute a reciprocal-rank fusion by hand and compare it with min-max score fusion, stating what each assumes about the systems' scores.",
                "Evaluate a retrieve-then-re-rank pipeline stage by stage, using first-stage recall at the candidate depth as the ceiling for the re-ranker.",
            ],
            "sections": [
                {
                    "title": "Two retrievers, two kinds of failure",
                    "body": (
                        "Lexical and dense retrievers make different mistakes, which is what makes combining them worthwhile. Lexical matching is exact: a query that names an error code, a part number or a person finds the documents containing that string and rarely anything else. It fails when the query and the answer use different words. A dense encoder places texts with related meaning close together, so it can match a paraphrase, but it may blur exact strings, and it is only as good as its training data is close to your queries."
                        "\n\n"
                        "The lab notebook measures this on a small help centre. On identifier queries BM25 puts the right article first every time, an MRR of 1.000. On paraphrase queries it reaches an NDCG@5 of only 0.384, and the vector method, LSA, does a little better at 0.439; per query, LSA wins 8 of the 24 queries and loses 1. LSA is learned from 47 documents, not a neural encoder trained on a large corpus, so the size of the gap there says nothing about modern encoders; the pattern of failures is the lesson."
                        "\n\n"
                        "Combining is cheap when both retrievers are already running: each returns a few hundred candidates, and the fused list becomes the input to the expensive stage that follows."
                    ),
                },
                {
                    "title": "Fusing ranks and scores",
                    "body": (
                        "Reciprocal-rank fusion ignores scores altogether. If document d appears at position p_L(d) in list L, counting from 1, its fused score is"
                        "\n\n"
                        "    RRF(d) = Σ_L 1 / (k + p_L(d))"
                        "\n\n"
                        "summed over the lists that contain it, with k = 60 by convention. The constant flattens the curve: with k = 60 the first place is worth 1/61 and the tenth 1/70, so a document found by both systems near the top beats one found by a single system at first place. RRF needs no calibration and no training, which makes it a robust default."
                        "\n\n"
                        "Score fusion keeps more information, because a score says how sure a system is, not only where a document falls. It needs the scores on a common scale first. Min-max normalisation maps each system's scores for one query to [0, 1]; a z-score subtracts their mean and divides by their standard deviation. A weighted sum α·s_lex + (1 − α)·s_dense then takes a weight α tuned on validation queries. Documents missing from one list need a rule, usually the lowest normalised score."
                        "\n\n"
                        "Which works better depends on the systems. In this lesson's code, min-max fusion reaches an MRR of 0.676 and RRF 0.587, because RRF dilutes the lexical system's confident first places on identifier queries; in the lab notebook both reach the same NDCG@5, 0.766. Measure both on your own validation queries."
                    ),
                },
                {
                    "title": "Re-rankers: cross-encoders and late interaction",
                    "body": (
                        "The candidates from the first stage are re-scored by a model that is too slow to run on the whole collection. A cross-encoder takes the query and one candidate passage together as a single input, so every query word can attend to every passage word, and outputs one relevance score. Its cost is one forward pass per candidate per query: re-ranking 100 candidates costs a hundred times as much as re-ranking one, which is why the depth of re-ranking is a latency decision as much as a quality one."
                        "\n\n"
                        "Late interaction sits between the bi-encoder and the cross-encoder. ColBERT encodes the query and the document separately, but keeps one vector per token instead of one per text. With query token vectors q_1, …, q_m and document token vectors d_1, …, d_n, the score is"
                        "\n\n"
                        "    score(q, d) = Σ_{i=1..m} max_{j=1..n} q_iᵀ d_j"
                        "\n\n"
                        "so each query token is matched to its most similar document token, and the matches are added. Document token vectors can be computed offline, as with a bi-encoder, but the index must store one vector per token, many times more than one per passage, and that storage is the method's main cost."
                        "\n\n"
                        "Whatever the re-ranker, it can only reorder what it is given. A relevant document outside the candidate list stays lost, however good the model."
                    ),
                },
                {
                    "title": "Measuring what each stage adds",
                    "body": (
                        "Evaluate a multi-stage pipeline one stage at a time. For the first stage, report recall at the candidate depth N, for example recall@100: the share of queries, or of relevant documents, that reach the re-ranker at all. That number is the ceiling of the whole pipeline. For the final stage, report NDCG@10 or MRR, and compare it with the ceiling."
                        "\n\n"
                        "This lesson's code makes the ceiling visible. A re-ranker that is much sharper than either retriever, applied to the top 10 fused candidates, reaches an MRR of 0.768, just under the 0.777 of queries whose relevant document is among those 10. Applied to the top 100, it reaches 0.906 against a ceiling of 0.960. Deepening the candidate list helped more than any improvement to the re-ranker could have done at depth 10."
                        "\n\n"
                        "A useful report is an ablation table with one row per configuration: lexical only, dense only, fused, and fused plus re-ranking, each with first-stage recall@N, final NDCG@10 or MRR, and latency per query at the 50th and 95th percentile. Break the quality columns down by query type, and compare configurations on the same queries with paired intervals, as lesson 1 describes. Then each stage has to earn its latency."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: reciprocal-rank fusion of two lists",
                "body": (
                    "BM25 returns [D3, D1, D7, D2, D9] and a dense retriever [D1, D4, D3, D8, D2]. With k = 60, each position p contributes 1/(60 + p)."
                    "\n\n"
                    "D1 is second and first: 1/62 + 1/61 = 0.016129 + 0.016393 = 0.032522. D3 is first and third: 1/61 + 1/63 = 0.032266. D2 is fourth and fifth: 1/64 + 1/65 = 0.031010. Each of the others appears once: D4 scores 1/62 = 0.016129, D7 0.015873, D8 0.015625 and D9 0.015385. The fused list is D1, D3, D2, D4, D7, D8, D9. D2, found low by both systems, ends above D4, which one system placed second: agreement is rewarded."
                    "\n\n"
                    "With k = 1 the first place weighs far more: D1 scores 1/3 + 1/2 = 0.8333 and D3 0.75, while D2 (0.3667) still edges out D4 (0.3333)."
                    "\n\n"
                    "Now fuse scores instead. The BM25 scores are 12.1, 9.8, 7.5, 6.9 and 6.2, and the cosines 0.83, 0.79, 0.78, 0.74 and 0.71. Added raw, the cosines barely matter: the order is D3, D1, D2, D7, D9, then D4 and D8 at 0.79 and 0.74, which is BM25's order except that D2 passes D7 by 0.11, with the dense-only documents last. After min-max normalisation of each list, D4 rises to third with 0.6667, behind D1 (1.6102) and D3 (1.5833)."
                ),
            },
            "code": {
                "title": "Fusion on queries of two kinds, and the ceiling a re-ranker cannot pass",
                "source": _CODE_FUSION,
                "explanation": "The lexical system finds identifiers (MRR 0.967) but not paraphrases (0.042); the dense one is steady, 0.379 and 0.396. Adding raw scores gives 0.519, essentially the lexical system's 0.516, because its scores vary sixty times as much. Min-max fusion reaches 0.676 and RRF 0.587, and both raise recall@100 above 0.95. Re-ranking the top 10 reaches MRR 0.768 against a ceiling of 0.777; re-ranking the top 100 reaches 0.906 against 0.960.",
            },
            "practice": [
                "In the exercises of the lab notebook, run reciprocal_rank_fusion with k = 1 and k = 600 instead of 60 and report the NDCG@5 per query type. Which value lets BM25's first places dominate?",
                "In the lab notebook, compute recall@20 of the fused BM25 and LSA list for every query. Which queries could no re-ranker fix, because their relevant documents are not among the 20 candidates?",
                "In this lesson's code, replace min-max normalisation by z-scores (subtract each query's mean score and divide by its standard deviation) and compare the MRR with min-max and RRF.",
                "A cross-encoder takes 8 ms per candidate on your hardware and the latency budget for re-ranking is 200 ms. How many candidates can you re-rank, and what first-stage measurement tells you whether that depth is enough?",
            ],
        },
        # ── 11 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Retrieval-augmented generation",
            "definition": "Supplying a language model with passages retrieved for each question, so that its answer can draw on and cite an external collection rather than only its training data.",
            "application": "Chunking, retrieval depth and prompt format decide answer quality; evaluate retrieval recall and the answer's faithfulness to the passages separately.",
            "pitfall": "Blaming the generator for wrong answers that come from missing or irrelevant passages: first check whether the evidence was retrieved at all.",
            "objectives": [
                "Lay out a retrieval-augmented generation pipeline step by step, from chunking and indexing to a prompt with numbered passages and cited answers.",
                "Compute how chunk size and overlap decide whether an answer passage survives intact in one chunk, and what they cost in stored text and prompt length.",
                "Enforce access control and freshness as filters inside retrieval, as Step 7 of the build does, and explain why filtering after retrieval returns too little evidence.",
            ],
            "sections": [
                {
                    "title": "The pipeline, step by step",
                    "body": (
                        "Lewis and colleagues coupled a dense passage retriever with a sequence-to-sequence generator and fine-tuned the query encoder and the generator together, keeping the document index fixed. Many systems built since keep the idea but drop the joint training: an off-the-shelf retriever feeds a general language model through its prompt. The steps are the same either way."
                        "\n\n"
                        "1. Split every document into chunks, keeping each chunk's source, position, date and access rights as metadata."
                        "\n"
                        "2. Embed the chunks, index them with their metadata, and index their text for BM25 as well."
                        "\n"
                        "3. At question time, optionally rewrite the question into a search query, for example by resolving a pronoun from earlier in a conversation."
                        "\n"
                        "4. Retrieve candidates with the user's permissions and any date limits applied as filters, fuse lexical and dense results, and re-rank."
                        "\n"
                        "5. Build the prompt: an instruction, the top k passages each with a short identifier, and the question."
                        "\n"
                        "6. Generate an answer that cites passage identifiers, and that says so when the passages do not contain the answer."
                        "\n"
                        "7. Check the output: every citation must point to a passage that was supplied, and the cited passage should support the sentence that cites it."
                        "\n\n"
                        "Steps 1 to 4 are ordinary retrieval and are evaluated as such. The generator never sees anything the retriever did not return, so every limit of the first four steps becomes a limit of the answer."
                    ),
                },
                {
                    "title": "Chunk size, overlap and retrieval depth",
                    "body": (
                        "A chunk is the unit that is embedded, retrieved and placed in the prompt, so its size is a three-way trade-off. Small chunks give precise vectors, because one vector summarises one idea, but an answer that spans more text than a chunk is split across several. Large chunks keep answers together but mix several topics into one vector, which blurs it, and each retrieved chunk takes more of the prompt."
                        "\n\n"
                        "Overlap between consecutive chunks protects answers that fall on a boundary. With chunk size C and overlap O, chunks start every S = C − O words. An answer of L words lies wholly inside some chunk wherever it starts if L ≤ O + 1; a longer answer, up to C words, is intact only for a fraction (C − L + 1) / S of the possible start positions. In this lesson's code, chunks of 200 words keep an 80-word answer intact 61% of the time without overlap and 81% with an overlap of 50, at the price of storing 31.7% more text."
                        "\n\n"
                        "The retrieval depth k trades recall against noise and cost. More passages make it likelier that the evidence is present, but they lengthen the prompt and add distracting text the model may draw on. Five chunks of 400 words already put 2,000 words into every prompt. Choose C, O and k together, by measuring whether the evidence for judged questions reaches the prompt."
                    ),
                },
                {
                    "title": "Diagnosing answers stage by stage",
                    "body": (
                        "Judge each question on two separate axes. The retrieval axis asks whether a passage containing the evidence was among the k passages supplied; this needs questions whose supporting passages are known, and its average is an evidence recall@k. The generation axis asks whether the answer is faithful, meaning every claim in it is supported by the supplied passages, and whether it is correct. Faithfulness and correctness differ: a faithful answer built on an outdated passage is wrong, and a correct answer the passages do not support was produced from the model's memory, which is exactly what the system was meant to prevent."
                        "\n\n"
                        "Crossing the two axes sorts failures into their causes:"
                        "\n\n"
                        "- evidence supplied, answer faithful and correct: working as intended;"
                        "\n"
                        "- evidence supplied, answer wrong or unsupported: a generation or prompt problem;"
                        "\n"
                        "- evidence missing, model abstains: retrieval failed, but the system failed safely;"
                        "\n"
                        "- evidence missing, model answers anyway: a retrieval failure hidden by a confident guess, the most damaging case."
                        "\n\n"
                        "Counting questions in each cell for a judged set of a few hundred questions tells you where to spend effort, and repeating the count after every change shows whether a fix moved errors or removed them. Citation checks add a cheap third measure: the share of cited passages that actually support their sentence. Automatic judges of faithfulness exist, but they should themselves be checked against human labels on a sample."
                    ),
                },
                {
                    "title": "Access control and freshness belong in retrieval",
                    "body": (
                        "A language model cannot be relied on to ignore text it has been shown, so a passage the user may not read must never reach the prompt. Permissions therefore belong in the retrieval filter, applied before or during the search, never in an instruction to the model and never by trimming the answer afterwards. The same holds for freshness: superseded versions of a policy should be excluded by a date or version filter rather than left for the model to notice."
                        "\n\n"
                        "How the filter is applied matters for quality. Step 7 of the build compares three ways on its 10,000-document collection, asking for the 10 nearest documents of one category that covers 18% of the rows. Post-filtering, which fetches the 100 nearest documents and then drops the ones that fail the filter, finds 57.5% of the true filtered neighbours and returns fewer than 10 results for 60% of queries. Filtering inside the inverted-file search with 8 lists probed finds 66.8%, and widening the probe to compensate for the filter raises that to 95.7%. Exact pre-filtering finds all of them with 1,813 distance computations."
                        "\n\n"
                        "For a narrow filter the gap is larger: with 56 matching documents, post-filtering finds 6.1% and pre-filtering, with only 56 distances, all of them. A permission filter is often that narrow, so a RAG system that post-filters would quietly answer from almost no evidence."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what a chunking choice keeps intact",
                "body": (
                    "A 1,200-word policy document is split into chunks of C = 200 words with an overlap of O = 50, so a new chunk starts every S = 150 words: at words 0, 150, 300, 450, 600, 750, 900 and 1,050. That is 8 chunks, the last one 150 words long, and 1,550 words stored, 29.2% more than the document itself. Without overlap the document would need 6 chunks and no extra storage."
                    "\n\n"
                    "An answer of 40 words is always intact in at least one chunk, since 40 ≤ O + 1 = 51. A 52-word answer is intact for (200 − 52 + 1) / 150 = 99.3% of start positions, and a 120-word answer for (200 − 120 + 1) / 150 = 54.0%."
                    "\n\n"
                    "Without overlap, S = C = 200, and the same answers fare worse: a 40-word answer is intact for (200 − 40 + 1) / 200 = 80.5% of start positions and a 120-word answer for 40.5%. About one question in five whose evidence is 40 words long would then find that evidence cut in two, each half in a different chunk with a different vector, and possibly only one half retrieved."
                    "\n\n"
                    "If the retriever supplies the top 5 chunks, either setting puts up to 1,000 words into the prompt; the overlap costs storage and embedding time, not prompt length."
                ),
            },
            "code": {
                "title": "How chunk size and overlap decide whether an answer stays in one piece",
                "source": _CODE_CHUNKING,
                "explanation": "Chunks of 100 words without overlap keep a 30-word answer intact 71% of the time and an 80-word answer only 21%; a 150-word answer never fits. An overlap of 30 makes every 30-word answer intact but stores 42.0% more text. Chunks of 200 words with an overlap of 50 keep 81% of 80-word answers whole for 31.7% extra text, and chunks of 400 with an overlap of 100 keep every 80-word answer and 85% of 150-word ones, but five of them put 2,000 words into each prompt.",
            },
            "practice": [
                "In Step 7 of the build notebook, rerun the filtering comparison for the narrowest filter with post_filter_search fetching 1,000 candidates instead of 100. How much does recall improve, how much work does it cost, and would you rely on it for a permission filter?",
                "In this lesson's code, find the smallest overlap that keeps at least 95% of 120-word answers intact with chunks of 200 words, and check it against the formula (C − L + 1) / S.",
                "Write the four-cell table of the third section for ten questions you would ask about a document collection you know, and say for each cell what you would change first.",
                "In Step 8 of the build, a collection embedded with another model is refused. Explain what a RAG system should do with a question that arrives while the collection is being re-embedded.",
            ],
            "build_step": 7,
        },
        # ── 12 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Operating a vector database",
            "definition": "The engineering around an index: ingestion and updates, metadata filtering, persistence, sharding and replication, monitoring recall and latency, and re-embedding when the encoder changes.",
            "application": "Version embeddings with the model that produced them, filter on metadata before or during search, and track recall against brute force on sampled production queries.",
            "pitfall": "Upgrading the encoder without re-embedding the collection: vectors from different models are not comparable, and search quality silently collapses.",
            "objectives": [
                "Persist a collection with a checksum and the name of the model that embedded it, and refuse to load it for another model, as save_collection and load_collection do in Step 8 of the build.",
                "Explain why a sharded search must ask every shard for k results, and how the way data are split across shards changes what a shortcut costs.",
                "Estimate an index's recall from sampled queries with a confidence interval, and plan an encoder upgrade that never mixes vectors from two models.",
            ],
            "sections": [
                {
                    "title": "Writes: ingestion, updates and deletions",
                    "body": (
                        "Indexes refer to stored vectors by position, so a vector database avoids moving data. New and updated vectors are appended, often to a new segment, and the old version of an updated document is marked dead with a tombstone; deletions are tombstones too. Searches skip dead rows through the same mask that applies metadata filters, so a deleted document cannot be returned even before the index is rebuilt."
                        "\n\n"
                        "Tombstones accumulate. In Step 1 of the build, a day with 300 updates and 200 deletions leaves 10,300 rows for 9,800 live documents. Dead rows cost memory and work, and with an inverted file they make each probe return fewer live candidates; the build's VectorDatabase compensates by widening its probe from 8 to 10 lists when 13% of its rows are dead. Compaction rewrites the store without dead rows and rebuilds the indexes, after which row numbers change and nothing else may refer to them."
                        "\n\n"
                        "Two further rules keep writes safe. The vector and its metadata must change together, or a filter may admit a document whose vector belongs to an older version. And a write is acknowledged only once it is durable, written to a log or segment on disk, because an index held only in memory is a cache."
                    ),
                },
                {
                    "title": "Sharding and replication",
                    "body": (
                        "One machine eventually runs out of memory or throughput. Sharding splits the collection into parts, each with its own index on its own machine; a router sends every query to all shards, each returns its best results, and the router merges them by distance. Replication copies each shard to several machines, which adds throughput and survives failures."
                        "\n\n"
                        "The merge is exact only if each shard returns k results: a true neighbour of the query must then be among the k best of its own shard. Asking each shard for fewer, to save network traffic, is safe only if the true neighbours are spread evenly. This lesson's code shows the difference. With rows assigned to 4 shards at random, asking each for 3 results still gives a merged recall@10 of 0.867; with rows assigned by customer, so that similar documents share a shard, the same shortcut gives 0.300, because the ten neighbours of a query usually sit in one shard."
                        "\n\n"
                        "Latency follows the slowest shard, since the router waits for all of them, so tail latency grows with the number of shards. Sharding by customer or by region has its own advantage: a query restricted to one customer can go to one shard, and access control becomes a routing decision as well as a filter."
                    ),
                },
                {
                    "title": "Monitoring quality and latency",
                    "body": (
                        "An approximate index can lose recall without any error message: the collection drifts away from the partition, tombstones accumulate, a parameter is changed, or a filter becomes more selective. The only direct measurement is to compare the index's answers with exact search."
                        "\n\n"
                        "Do it offline on a sample of real queries. Every day or every hour, take a few hundred logged queries, recompute their exact top k by brute force on a snapshot of the collection, and compute recall@k of what the index returned. Report a confidence interval, not only the mean, because recall varies from query to query; break it down by filter and by query type, because a filter that keeps 1% of the documents behaves very differently from no filter at all."
                        "\n\n"
                        "Next to recall, track:"
                        "\n\n"
                        "- latency percentiles, the median, the 95th and the 99th, since averages hide the slow queries users notice;"
                        "\n"
                        "- the number of results returned, which drops below k when filters and post-filtering interact badly;"
                        "\n"
                        "- index health: the share of tombstones, list sizes in an inverted file, and the mean quantisation error of new vectors in a PQ index."
                        "\n\n"
                        "Alert on changes, not only on thresholds: a drop of 0.02 in recall after a deployment is worth investigating even if the target is still met."
                    ),
                },
                {
                    "title": "Changing the encoder",
                    "body": (
                        "Embedding models improve, and every improvement creates a migration. Vectors from two encoders are not comparable: their coordinates mean different things, even when they have the same dimension and length. Step 8 of the build simulates an upgrade as a rotation of the embedding space. Queries from the new encoder against the old vectors find 0.001 of the true neighbours, essentially none, while every search still returns ten results with plausible similarity scores. Re-embedding the collection restores 1.000."
                        "\n\n"
                        "The defence starts with metadata. Store the encoder's name and version, and the vector dimension, with every collection, as the build's manifest does; refuse to load or query a collection with another encoder; and stamp the version on every vector written, so that partial re-embedding is visible."
                        "\n\n"
                        "A safe migration then runs in stages:"
                        "\n\n"
                        "1. build a second index with the whole collection re-embedded by the new encoder, while the old index keeps serving;"
                        "\n"
                        "2. write every new or updated document to both indexes until the switch;"
                        "\n"
                        "3. compare the two on judged queries and on a share of live traffic;"
                        "\n"
                        "4. switch queries to the new encoder and the new index at the same moment, keep the old one for rollback, then delete it."
                        "\n\n"
                        "Never re-embed only the new documents: a collection with vectors from two models answers neither model's queries correctly."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: estimating recall from sampled queries",
                "body": (
                    "The inverted file of Step 4 of the build, with 8 probes, is checked on its 200 validation queries. For each query, recall@10 is the share of the exact top 10 that the index returned. The per-query values are uneven: 147 queries score 1.0, 26 score 0.9, 19 score 0.8, 5 score 0.7, and one query each scores 0.6, 0.3 and 0.2."
                    "\n\n"
                    "The mean is 0.951 and the standard deviation across queries 0.107. The standard error of the mean is 0.107 / √200 = 0.0076, so a 95% interval, mean ± 1.96 standard errors, runs from 0.936 to 0.966."
                    "\n\n"
                    "Two conclusions follow. First, a target of 0.95 cannot be confirmed with 200 queries when the estimate is 0.951: the interval contains values on both sides of it, and indeed the test queries gave 0.945. To halve the interval's width, sample four times as many queries, 800. Second, the mean hides the shape: three queries lose more than a third of their neighbours. Those are the ones to inspect, because a query whose answer is mostly wrong is a bad experience even when the average looks healthy."
                    "\n\n"
                    "Each check costs one brute-force search per sampled query, 200 × 10,000 = 2 million distances here, negligible offline."
                ),
            },
            "code": {
                "title": "Each shard must return k results",
                "source": _CODE_SHARDING,
                "explanation": "20,000 vectors from 8 customers are split across 4 shards and each shard returns its own best results for 200 queries. When every shard returns 10, the merged top 10 is exact for both ways of sharding: recall@10 is 1.000. When each returns only 3, random sharding still gives 0.867, but sharding by customer gives 0.300, because a query's neighbours usually live in a single shard and that shard contributes only 3 of them.",
            },
            "practice": [
                "In Step 8 of the build notebook, add the vector dimension and a format version to the manifest written by save_collection, make load_collection refuse a mismatch, and test both refusals.",
                "Run the build's VectorDatabase through compact after the day of changes and compare the recall and the planner's probe before and after.",
                "In this lesson's code, route each query only to the shard of its own customer and compute recall@10. When is such routing correct, and when does it hide documents a user should see?",
                "Write a migration plan for moving a 50-million-document collection to a new encoder with no downtime, naming what is checked before the switch and how to roll back.",
            ],
            "build_step": 8,
        },
    ],
    "references": [
        {
            "title": "Robertson and Zaragoza (2009), The Probabilistic Relevance Framework: BM25 and Beyond",
            "url": "https://doi.org/10.1561/1500000019",
        },
        {
            "title": "Jégou, Douze and Schmid (2011), Product Quantization for Nearest Neighbor Search",
            "url": "https://doi.org/10.1109/TPAMI.2010.57",
        },
        {
            "title": "Malkov and Yashunin (2016), Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs",
            "url": "https://arxiv.org/abs/1603.09320",
        },
        {
            "title": "Johnson, Douze and Jégou (2017), Billion-Scale Similarity Search with GPUs",
            "url": "https://arxiv.org/abs/1702.08734",
        },
        {
            "title": "Douze et al. (2024), The Faiss Library",
            "url": "https://arxiv.org/abs/2401.08281",
        },
        {
            "title": "Karpukhin et al. (2020), Dense Passage Retrieval for Open-Domain Question Answering",
            "url": "https://arxiv.org/abs/2004.04906",
        },
        {
            "title": "Khattab and Zaharia (2020), ColBERT: Efficient and Effective Passage Search via Late Interaction",
            "url": "https://arxiv.org/abs/2004.12832",
        },
        {
            "title": "Thakur et al. (2021), BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of IR Models",
            "url": "https://arxiv.org/abs/2104.08663",
        },
        {
            "title": "Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "url": "https://arxiv.org/abs/2005.11401",
        },
        {
            "title": "Jurafsky and Martin, Speech and Language Processing, 3rd edition draft (free book)",
            "url": "https://web.stanford.edu/~jurafsky/slp3/",
        },
    ],
    "capstone": {
        "title": "A retrieval system with an honest evaluation",
        "brief": "Build a search system over a public text collection with judged queries: a BM25 baseline, dense retrieval, at least two approximate indexes, hybrid fusion and re-ranking, evaluated for quality, latency and memory, with an optional retrieval-augmented answering step.",
        "deliverables": [
            "A documented collection and query set with relevance judgements, licences and a frozen train, validation and test split",
            "BM25 and dense retrieval baselines, and at least two approximate indexes tuned on validation queries",
            "A recall@k, NDCG and latency table against brute force, with memory use and build time for each index",
            "An analysis of failure cases by query type, and of what fusion and re-ranking add at each stage",
        ],
        "rubric": [
            "Approximate indexes are compared with exact search on the same queries",
            "Settings are chosen on validation queries, and test results are reported once",
            "Quality, latency and memory are reported together, with the hardware stated",
            "Failures are analysed by query type rather than summarised by one score",
        ],
    },
    "ethical_note": "Search systems decide which sources people see. Indexes can expose private or licensed text to people who should not read it, embeddings carry the biases of their training data, and retrieval-augmented answers can present retrieved errors with false confidence. Enforce access control in filtering, respect licences, show provenance, and audit what the system surfaces for different groups.",
    "notebook_title": "Similarity search, inverted indexes and BM25 from scratch",
    "notebook_authored": True,
    "notebook_description": "Builds a small search engine over 47 help-centre articles of a fictional energy supplier, with 24 author-judged identifier, keyword and paraphrase queries: you write the similarity measures and normalisation, exact top-k search, an inverted index, BM25, and recall@k, MRR and NDCG@k, then compare BM25, TF-IDF cosine and LSA per query type with the spread over queries; the exercises fuse BM25 and LSA with reciprocal-rank fusion and min-max score fusion.",
    "from_scratch": {
        "title": "Build a vector database",
        "summary": (
            "You build a small vector database with NumPy and the standard library, from a store that keeps every vector with its id, metadata and a tombstone flag to a VectorDatabase with upserts, deletions, filtered search, an inverted-file index and persistence. On the way you write exact search as the ground truth, random-hyperplane hashing, k-means and an inverted file, product quantisation with asymmetric distances, a hierarchical navigable small-world graph, filtering before, during and after the search, files with a checksum and the name of the embedding model, and a benchmark of recall, work, latency and memory."
            "\n\n"
            "Writing each index yourself is how you learn what its knob really trades: why hashing needs so many tables, why a graph's neighbour rule decides whether it can be navigated, why compressed distances need re-ranking, why post-filtering fails exactly when the filter matters, and why vectors from a new encoder break search without an error. You need NumPy, k-means and the lessons on similarity measures and exact search."
        ),
        "notebook": {
            "path": "vector-search-retrieval/build_from_scratch.ipynb",
            "title": "Build it from scratch: a vector database",
            "description": "A guided NumPy notebook in nine steps with 19 functions to write, each checked against a hidden reference, over 10,000 simulated document embeddings with metadata: a store with tombstones, exact search, LSH, k-means and an inverted file, product quantisation, an HNSW-style graph, filtered search, persistence and a recall-latency benchmark, ending with a VectorDatabase used end to end, one look at the test queries and a fresh collection; two exercises add IVF-PQ and deletions from a graph.",
        },
        "estimated_minutes": 240,
        "steps": [
            {
                "title": "A vector store with ids and metadata",
                "goal": "Keep every vector with its id, metadata and an alive flag, normalise vectors on the way in, and turn updates and deletions into appended rows and tombstones, so that no index ever points at the wrong vector.",
                "you_write": [
                    "normalise_rows(X)",
                    "upsert(store, ids, vectors, metadata)",
                ],
                "check": "The 10,000 documents load in five batches of 2,000; after 300 updates and 200 deletions the store holds 10,300 rows of which 9,800 are live, and the original store is unchanged.",
            },
            {
                "title": "Exact search: the ground truth",
                "goal": "Compute all squared distances with one matrix product, select the k nearest with a partial selection and a fixed tie rule, and measure an approximate answer by its overlap with the exact one.",
                "you_write": [
                    "top_k_indices(dist, k)",
                    "exact_search(Q, X, k, alive=None)",
                    "knn_recall(found, truth)",
                ],
                "check": "Brute force costs 10,000 distances per query and finds every true neighbour; the nearest neighbour lies at a mean squared distance of 0.381 and the tenth at 0.664, against 1.988 between random documents.",
            },
            {
                "title": "Random-hyperplane LSH",
                "goal": "Hash vectors by the signs of random projections into several tables of short keys, take the union of the query's buckets as candidates and re-rank them exactly.",
                "you_write": [
                    "hyperplane_keys(X, planes)",
                    "lsh_candidates(q, tables)",
                ],
                "check": "One bit agrees with probability 1 − θ/π to within 0.001; 16 tables of 12 bits reach recall@10 0.471 and 64 tables 0.878, so no setting tried reaches 0.95.",
            },
            {
                "title": "An inverted-file index with k-means",
                "goal": "Partition the collection into 100 cells with your own k-means and search only the cells whose centroids are closest to the query, with n_probe as the knob.",
                "you_write": [
                    "kmeans(X, n_clusters, n_iter, seed)",
                    "ivf_search(q, X, centroids, lists, k, n_probe)",
                ],
                "check": "The lists hold 61 to 150 vectors; recall@10 rises from 0.667 with one probe to 0.951 with 8 probes (963 distances) and 0.991 with 32.",
            },
            {
                "title": "Product quantisation",
                "goal": "Compress every vector to 8 one-byte codes with 8 codebooks of 256 centroids, rank codes by asymmetric distances from a look-up table, and re-rank a short list with the full vectors.",
                "you_write": [
                    "pq_encode(X, codebooks)",
                    "adc_distances(q, codes, codebooks)",
                ],
                "check": "Codes take 8 bytes per vector instead of 256; ADC alone finds 0.722 of the true top 10, and re-ranking the best 50 with full vectors finds 0.997.",
            },
            {
                "title": "A navigable small-world graph",
                "goal": "Search a hierarchical graph with a beam of width ef, and choose each node's links with the HNSW diversity heuristic instead of keeping its closest candidates.",
                "you_write": [
                    "beam_search(X, graph, q, entries, ef)",
                    "select_neighbours(X, base, candidates, M)",
                ],
                "check": "With the closest-M rule recall@10 stalls at 0.809 even with ef = 80; with the heuristic it is 0.961 at ef = 10 with 140 distances and 1.000 at ef = 40 with 272.",
            },
            {
                "title": "Metadata filtering",
                "goal": "Turn filter conditions into a row mask and compare filtering before, during and after an inverted-file search at about 50%, 18% and 0.6% selectivity.",
                "you_write": [
                    "filter_mask(metadata, where)",
                    "ivf_filtered_search(q, X, centroids, lists, mask, k, n_probe)",
                ],
                "check": "For the science filter (18% of rows) post-filtering leaves fewer than 10 results for 60% of queries and recall@10 0.575, while a probe widened by 1/s gives 0.957; for a filter that keeps 56 rows, pre-filtering is exact with 56 distances.",
            },
            {
                "title": "Persistence",
                "goal": "Save the store as an npz file and a JSON manifest with a SHA-256 checksum and the embedding model's name, and load it back only if both match.",
                "you_write": [
                    "save_collection(folder, store, model)",
                    "load_collection(folder, model)",
                ],
                "check": "The round trip keeps tombstones and answers identically; the wrong model and a vector file changed by one number are refused; queries from a rotated new encoder against the old vectors reach recall@10 of 0.001.",
            },
            {
                "title": "A recall-latency benchmark",
                "goal": "Measure every setting of every index for recall@10, work, latency and memory on validation queries, find the Pareto front and pick the cheapest setting that reaches recall@10 of 0.95.",
                "you_write": [
                    "pareto_front(recalls, costs)",
                    "cheapest_setting(recalls, costs, target)",
                ],
                "check": "The cheapest settings with validation recall@10 of at least 0.95 are IVF with 8 probes (963 distances), PQ with 50 re-ranked and the graph with ef = 10 (140 distances); no LSH setting qualifies.",
            },
        ],
        "outcome": "A working vector database written from scratch. On the 200 test queries the settings chosen on validation reached recall@10 of 0.951 for the graph with 137 distances per query, 0.997 for PQ with re-ranking and 0.945 for the inverted file, just below its 0.95 target; the assembled database answered selective filters exactly by pre-filtering and never returned a deleted document.",
    },
}
