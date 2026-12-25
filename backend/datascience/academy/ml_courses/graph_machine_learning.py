"""Course 54: Graph Machine Learning and Graph Neural Networks.

See ``datascience.academy.ml_courses`` for the lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_TASKS = '''import numpy as np
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
labels = np.repeat([0, 1, 2], 100)
n = len(labels)
p = np.where(labels[:, None] == labels[None, :], 0.06, 0.006)
A = np.triu(rng.random((n, n)) < p, 1).astype(float)
A = A + A.T
X = np.eye(3)[labels] + rng.normal(0, 0.8, (n, 3))       # noisy node features

edges = np.argwhere(np.triu(A, 1))
test = edges[rng.permutation(len(edges))[: len(edges) // 10]]
A_removed = A.copy()
A_removed[test[:, 0], test[:, 1]] = A_removed[test[:, 1], test[:, 0]] = 0
non_edges = np.argwhere(np.triu(1 - A - np.eye(n), 1))
negatives = non_edges[rng.choice(len(non_edges), len(test), replace=False)]

def link_auc(graph):
    """Score pairs by the cosine of features after one propagation step over graph."""
    A_tilde = graph + np.eye(n)
    d = A_tilde.sum(1)
    Z = (A_tilde / np.sqrt(np.outer(d, d))) @ X
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    pairs = np.vstack([test, negatives])
    scores = np.sum(Z[pairs[:, 0]] * Z[pairs[:, 1]], axis=1)
    return roc_auc_score(np.r_[np.ones(len(test)), np.zeros(len(negatives))], scores)

print(f"{len(edges)} edges, {len(test)} held out as positives, {len(negatives)} random non-edges")
print(f"AUC, test edges removed before propagation: {link_auc(A_removed):.3f}")
print(f"AUC, test edges left in the graph:          {link_auc(A):.3f}")
'''

_CODE_LAPLACIAN = '''import numpy as np

rng = np.random.default_rng(1)
labels = np.repeat([0, 1], 50)
p = np.where(labels[:, None] == labels[None, :], 0.15, 0.02)
A = np.triu(rng.random((100, 100)) < p, 1).astype(float)
A = A + A.T
d = A.sum(1)
L = np.diag(d) - A                                       # combinatorial Laplacian
values, vectors = np.linalg.eigh(L)
values = np.abs(values)                                  # L is positive semi-definite
print("isolated nodes:", int((d == 0).sum()), "| smallest eigenvalues:", np.round(values[:4], 3))
print(f"largest eigenvalue {values[-1]:.3f} <= 2 x max degree = {2 * d.max():.0f}")

edges = np.argwhere(np.triu(A, 1))
for i in (0, 1, 2, 50, 99):                              # unit eigenvectors, low to high frequency
    x = vectors[:, i]
    energy = np.sum((x[edges[:, 0]] - x[edges[:, 1]]) ** 2)
    print(f"eigenvector {i:>2}: sum over edges of (x_u - x_v)^2 = {energy:.3f} = eigenvalue {values[i]:.3f}")

fiedler = vectors[:, 1]
agree = np.mean((fiedler > 0) == (labels == 1))
print(f"sign of eigenvector 1 matches the communities for {max(agree, 1 - agree):.0%} of the nodes")

L_sym = np.eye(100) - A / np.sqrt(np.outer(d, d))        # no isolated nodes here
w = np.linalg.eigvalsh(L_sym)
print(f"normalised Laplacian eigenvalues lie in [0, 2]: {w[0]:.1e} to {w[-1]:.3f}")
'''

_CODE_WALKS = '''import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(2)
labels = np.repeat([0, 1, 2], 60)
n = len(labels)
p = np.where(labels[:, None] == labels[None, :], 0.08, 0.01)
A = np.triu(rng.random((n, n)) < p, 1)
neighbours = [np.flatnonzero(row) for row in (A | A.T)]

counts = np.zeros((n, n))                    # co-occurrences within 5 steps on uniform walks
for start in range(n):
    for _ in range(10):
        walk = [start]
        for _ in range(19):
            options = neighbours[walk[-1]]
            walk.append(rng.choice(options) if len(options) else walk[-1])
        for i, u in enumerate(walk):
            for v in walk[max(0, i - 5): i + 6]:
                counts[u, v] += u != v

total = counts.sum()
pmi = np.log(np.maximum(counts * total, 1e-12) / np.outer(counts.sum(1), counts.sum(0)))
U, S, _ = np.linalg.svd(np.maximum(pmi, 0))   # count-based stand-in for skip-gram training
Z = U[:, :16] * np.sqrt(S[:16])

train = np.concatenate([np.flatnonzero(labels == c)[:5] for c in range(3)])
test = np.setdiff1d(np.arange(n), train)
for name, features in (("walk embeddings", Z), ("random vectors", rng.normal(size=(n, 16)))):
    model = LogisticRegression(max_iter=2000).fit(features[train], labels[train])
    print(f"{name:<16} test accuracy with 15 labels: {model.score(features[test], labels[test]):.3f}")
print("rows of Z exist only for the", n, "nodes that were walked: a new node has none")
'''

_CODE_MESSAGE = '''import numpy as np

rng = np.random.default_rng(3)
labels = np.repeat([0, 1, 2, 3], 75)
n = len(labels)
p = np.where(labels[:, None] == labels[None, :], 0.04, 0.006)
A = np.triu(rng.random((n, n)) < p, 1).astype(float)
A = A + A.T
A_tilde = A + np.eye(n)
d = A_tilde.sum(1)
A_hat = A_tilde / np.sqrt(np.outer(d, d))
H = rng.normal(size=(n, 8))                   # random features: no signal to preserve
reach = np.eye(n)
same = labels[:, None] == labels[None, :]
upper = np.triu_indices(n, 1)

print(" layers   nodes in receptive field   mean cosine, same / other community")
for k in range(1, 9):
    reach = (A_tilde @ reach > 0).astype(float)       # nodes within k hops
    H = A_hat @ H                                       # one round of message passing
    U = H / np.linalg.norm(H, axis=1, keepdims=True)
    cos = (U @ U.T)[upper]
    print(f"{k:>7}{reach.sum(1).mean():>23.1f}{cos[same[upper]].mean():>17.3f}{cos[~same[upper]].mean():>9.3f}")
print("components:", int(np.sum(np.isclose(np.linalg.eigvalsh(A_hat), 1.0))), "| isolated nodes:", int((A.sum(1) == 0).sum()))
'''

_CODE_GCN = '''import numpy as np

rng = np.random.default_rng(4)
n = 200
A = np.triu(rng.random((n, n)) < 0.04, 1).astype(float)
A = A + A.T
d = A.sum(1)
inv = 1 / np.sqrt(np.maximum(d, 1))
first_order = np.eye(n) + A * np.outer(inv, inv)         # I + D^-1/2 A D^-1/2, before the trick
A_tilde = A + np.eye(n)
dt = A_tilde.sum(1)
A_hat = A_tilde / np.sqrt(np.outer(dt, dt))              # after the renormalisation trick

x = rng.normal(size=n)
for name, P in (("I + D^-1/2 A D^-1/2", first_order), ("A_hat", A_hat)):
    w = np.linalg.eigvalsh(P)
    growth = [np.linalg.norm(np.linalg.matrix_power(P, k) @ x) / np.linalg.norm(x) for k in (1, 5, 10, 20)]
    print(f"{name:<20} eigenvalues in [{w.min():6.3f}, {w.max():.3f}]; |P^k x| / |x| for k = 1, 5, 10, 20:",
          ", ".join(f"{g:,.2f}" for g in growth))

values, U = np.linalg.eigh(A_hat)                        # A_hat x is a filter in the eigenbasis
filtered = U @ (values * (U.T @ x))
print("A_hat x equals U diag(lambda) U^T x:", np.allclose(A_hat @ x, filtered))
print("isolated nodes:", int((d == 0).sum()))
'''

_CODE_SAGE = '''import numpy as np

rng = np.random.default_rng(5)
d = 40                                         # one node with 40 neighbours
h = rng.normal(size=d)                         # a feature of each neighbour
sigma2 = h.var()                               # population variance (divides by d)
print(f"exact neighbour mean {h.mean():.4f}, population variance {sigma2:.4f}")

for k in (2, 5, 10, 20, 40):
    keys = rng.random((20000, d))              # 20,000 samples of k neighbours without replacement
    picks = np.argsort(keys, axis=1)[:, :k]
    means = h[picks].mean(axis=1)
    formula = sigma2 / k * (d - k) / (d - 1)
    print(f"k = {k:>2}: variance of the sampled mean {means.var():.5f}, formula {formula:.5f}")

batch = 512
for k1, k2 in ((10, 10), (25, 10)):
    print(f"2 layers, batch of {batch}, samples {k1} then {k2}: at most {batch * (1 + k1 + k1 * k2):,} nodes")
'''

_CODE_GAT = '''import numpy as np

rng = np.random.default_rng(12)
Z = rng.normal(size=(6, 4))                    # transformed features z = W^T h of six nodes
a_src, a_dst = rng.normal(size=4), rng.normal(size=4)
s, t = Z @ a_src, Z @ a_dst                    # a^T [z_u || z_v] = s_u + t_v

def attention(u, neighbourhood, slope=0.2):
    e = s[u] + t[neighbourhood]
    e = np.where(e > 0, e, slope * e)          # LeakyReLU
    w = np.exp(e - e.max())
    return w / w.sum()

shared = np.array([2, 3, 4, 5])                # the same candidate neighbours for two query nodes
for u in (0, 1):
    alpha = attention(u, shared)
    print(f"query {u}: alpha = {np.round(alpha, 3)}, ranking {shared[np.argsort(-alpha)]}")

for u in range(6):                             # the top-ranked candidate is the same for every query
    print(u, shared[np.argmax(attention(u, shared))], end="  ")
print()
print("with a = 0 every weight would be", 1 / len(shared))
'''

_CODE_WL = '''import numpy as np

for name, multiset in (("{1, 2}", [1, 2]), ("{1, 1, 2, 2}", [1, 1, 2, 2]), ("{1, 3}", [1, 3]), ("{2, 2}", [2, 2])):
    x = np.array(multiset, dtype=float)
    print(f"neighbour features {name:<13} sum {x.sum():4.1f}   mean {x.mean():4.2f}   max {x.max():3.1f}")

def wl_classes(A, rounds=3):
    colours = [0] * len(A)
    for _ in range(rounds):
        signatures = [(colours[u], tuple(sorted(colours[v] for v in np.flatnonzero(A[u])))) for u in range(len(A))]
        palette = {sig: i for i, sig in enumerate(sorted(set(signatures)))}
        colours = [palette[sig] for sig in signatures]
    return sorted(np.bincount(colours).tolist())

def graph(edges, n=6):
    A = np.zeros((n, n), dtype=int)
    for u, v in edges:
        A[u, v] = A[v, u] = 1
    return A

prism = graph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)])
k33 = graph([(u, v) for u in range(3) for v in range(3, 6)])
for name, A in (("triangular prism", prism), ("K3,3", k33)):
    print(f"{name:<17} degrees {sorted(A.sum(1).tolist())}  WL colour classes {wl_classes(A)}  "
          f"triangles {np.trace(A @ A @ A) // 6}")
'''

_CODE_LINKS = '''import numpy as np
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(7)
labels = np.repeat([0, 1, 2, 3], 50)
n = len(labels)
p = np.where(labels[:, None] == labels[None, :], 0.12, 0.01)
A = np.triu(rng.random((n, n)) < p, 1).astype(float)
A = A + A.T
edges = np.argwhere(np.triu(A, 1))
test = edges[rng.permutation(len(edges))[:60]]
At = A.copy()
At[test[:, 0], test[:, 1]] = At[test[:, 1], test[:, 0]] = 0         # removed before scoring
cn = At @ At
aa = At @ np.diag(1 / np.log(np.maximum(At.sum(1), 2))) @ At
free = (A == 0) & ~np.eye(n, dtype=bool)
random_pairs = np.argwhere(np.triu(free, 1))
hard_pairs = np.argwhere(np.triu(free & (cn > 0), 1))
negatives = {"random": random_pairs[rng.choice(len(random_pairs), 60, replace=False)],
             "share a neighbour": hard_pairs[rng.choice(len(hard_pairs), 60, replace=False)]}
truth = np.r_[np.ones(60), np.zeros(60)]
for name, S in (("common neighbours", cn), ("Adamic-Adar", aa)):
    aucs = [roc_auc_score(truth, np.r_[S[test[:, 0], test[:, 1]], S[neg[:, 0], neg[:, 1]]]) for neg in negatives.values()]
    ranks = []
    for u, v in test:                          # rank v among every node u is not linked to
        candidates = np.flatnonzero(At[u] == 0)
        candidates = candidates[candidates != u]
        ranks.append(1 + np.sum(S[u, candidates] > S[u, v]) + 0.5 * (np.sum(S[u, candidates] == S[u, v]) - 1))
    ranks = np.array(ranks)
    print(f"{name:<18} AUC random {aucs[0]:.3f} | shared-neighbour {aucs[1]:.3f} | "
          f"MRR {np.mean(1 / ranks):.3f} | Hits@10 {np.mean(ranks <= 10):.3f}")
'''

_CODE_HETERO = '''import numpy as np

device, payment = np.zeros((4, 4)), np.zeros((4, 4))
device[0, 1] = device[1, 0] = 1                          # node 0 shares a device with node 1
for u, v in ((0, 2), (3, 1), (3, 2)):                    # payments: 0-2, 3-1 and 3-2
    payment[u, v] = payment[v, u] = 1
H = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])

def neighbour_mean(A, H):
    degree = A.sum(1, keepdims=True)
    return np.divide(A @ H, degree, out=np.zeros((len(A), H.shape[1])), where=degree > 0)

flat = neighbour_mean(device + payment, H)
typed = np.hstack([neighbour_mean(device, H), neighbour_mean(payment, H)])
print("one edge type:  node 0", flat[0], "| node 3", flat[3])
print("per relation:   node 0", typed[0], "| node 3", typed[3])

d, bases = 64, 4
for relations in (2, 20, 200):
    full = relations * d * d
    shared = bases * d * d + relations * bases
    print(f"{relations:>3} relations, {d} x {d} weights: {full:>9,} separate, {shared:>7,} with {bases} shared bases")
'''

_CODE_KGE = '''import numpy as np

rng = np.random.default_rng(8)
h, t = rng.normal(size=8), rng.normal(size=8)
r = t - h                                             # TransE fitted exactly to (h, r, t)
print(f"TransE: |h + r - t| = {np.linalg.norm(h + r - t):.3f}, but for the reverse fact |t + r - h| = {np.linalg.norm(t + r - h):.3f}")

hc = rng.normal(size=4) + 1j * rng.normal(size=4)
rc = np.exp(1j * np.pi * np.ones(4))                  # RotatE: rotate every coordinate by pi
tc = hc * rc
print(f"RotatE: |h o r - t| = {np.linalg.norm(hc * rc - tc):.3f}, and the reverse |t o r - h| = {np.linalg.norm(tc * rc - hc):.3f}")
t2 = rng.normal(size=4) + 1j * rng.normal(size=4)     # a second true tail for the same (h, r)
print(f"RotatE: a second tail cannot also fit: |h o r - t2| = {np.linalg.norm(hc * rc - t2):.3f}")

scores = np.array([0.90, 0.80, 0.70, 0.95, 0.20, 0.60])  # candidate tails 0-5 for one query (h, r, ?)
answer, other_true_tails = 2, [0, 3]                   # 0 and 3 are also true, known facts
raw = 1 + np.sum(scores > scores[answer])
mask = np.ones(len(scores), dtype=bool)
mask[other_true_tails] = False
filtered = 1 + np.sum(scores[mask] > scores[answer])
print(f"raw rank {raw} (reciprocal {1 / raw:.3f}); filtered rank {filtered} (reciprocal {1 / filtered:.3f})")
'''

_CODE_FRAUD = '''import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
rng = np.random.default_rng(9)
n, delay = 4000, 1000                       # one new account per hour; fraud is confirmed 1000 hours later
fraud = rng.random(n) < 0.03
ring = np.where(fraud, rng.integers(0, 15, n), -1)    # fraudsters belong to 15 rings
edges = []                                  # (newer, older) accounts that share a device
for u in range(1, n):
    mates = np.flatnonzero(ring[:u] == ring[u]) if fraud[u] else []
    if len(mates):
        edges.append((u, rng.choice(mates)))
    if fraud[u] or rng.random() < 0.3:      # fraudsters also link to random accounts to blend in
        edges.append((u, rng.integers(0, u)))
amount = rng.normal(0.8 * fraud, 1.0)       # a weak signal in the account's own behaviour

def flagged_neighbours(known_at):           # neighbours whose fraud is confirmed by time known_at[u]
    counts = np.zeros(n)
    for u, v in edges:
        counts[u] += fraud[v] and v + delay <= known_at[u]
        counts[v] += fraud[u] and u + delay <= known_at[v]
    return counts

cut = int(0.7 * n)                          # test on the last 30%; train on labels confirmed by the cut
train = np.arange(n) < cut - delay
for name, columns in (("own behaviour only", [amount]),
                      ("+ fraud neighbours known in time", [amount, flagged_neighbours(np.arange(n))]),
                      ("+ eventual labels of all neighbours", [amount, flagged_neighbours(np.full(n, np.inf))])):
    score = LogisticRegression().fit(np.column_stack(columns)[train], fraud[train]).predict_proba(np.column_stack(columns)[cut:])[:, 1]
    print(f"{name:<35} AP {average_precision_score(fraud[cut:], score):.3f}, "
          f"precision in top 40 {fraud[cut:][np.argsort(-score)[:40]].mean():.3f}")
print(f"training accounts {train.sum()}, test accounts {n - cut}, fraudulent {fraud[cut:].sum()} ({fraud[cut:].mean():.3f})")
'''

SPEC = {
    "number": 54,
    "id": "graph-machine-learning",
    "title": "Graph Machine Learning and Graph Neural Networks",
    "level": "Expert",
    "track": "Machine learning",
    "description": (
        "Learning from relational data where examples are connected: graph Laplacians and spectral views, "
        "random-walk embeddings, message passing, graph convolutional, GraphSAGE and attention networks, the "
        "expressive limits of message passing, link prediction, heterogeneous and knowledge graphs, and graph "
        "methods for fraud detection. The course starts where Network Analytics ends and insists on splits "
        "that respect the graph and on strong non-graph baselines."
    ),
    "prerequisites": [
        "Graph representations, degree, paths and communities from Network Analytics.",
        "Linear algebra, including eigendecomposition, at the level of Mathematics for Data Science.",
        "Training neural networks with backpropagation, as in Computer Vision and Deep Visual Learning or Neural Networks from Scratch in the Course Library.",
    ],
    "prerequisite_courses": [
        "network-analytics",
        "mathematics-for-data-science",
        "computer-vision",
    ],
    "outcomes": [
        "Derive graph convolution from the normalised adjacency and implement message passing layers from scratch",
        "Compare random-walk embeddings, GCN, GraphSAGE and graph attention on transductive and inductive tasks",
        "Explain the Weisfeiler-Lehman limit on message passing and the oversmoothing that limits depth",
        "Build and evaluate link prediction, heterogeneous-graph and fraud models with leakage-free, time-respecting splits",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────
        {
            "title": "Learning tasks on graphs",
            "definition": "Predicting labels of nodes, the existence of edges or properties of whole graphs, where examples are connected and therefore not independent, which changes how data must be split.",
            "application": "Use transductive splits (one graph, held-out nodes) or inductive ones (unseen nodes or graphs) to match deployment; fraud on a growing transaction graph is inductive and temporal.",
            "pitfall": "Random edge splits that leave held-out edges in the message-passing graph leak the answer; remove test edges before computing any representation.",
            "objectives": [
                "Classify a graph problem as node-, edge- or graph-level prediction and state what one example, one label and one prediction are in each case.",
                "Build train, validation and test masks for transductive node classification, as split_masks does in Step 2 of the build, and state what each set of labels may be used for.",
                "Design an edge split for link prediction that removes the test edges before any representation is computed, and measure the leakage when they are left in.",
            ],
            "sections": [
                {
                    "title": "Three levels of prediction",
                    "body": (
                        "Graph learning problems differ first in what a single example is. In a node-level task an example is a node, and the model predicts a label or a number for it: the topic of a paper in a citation graph, or whether an account is fraudulent. In an edge-level task an example is a pair of nodes, and the model predicts whether an edge exists or will appear, or a property of an existing edge: a future friendship, a missing fact in a knowledge base, the rating a user gives an item. In a graph-level task an example is a whole graph, and the model predicts one property of it, such as the toxicity of a molecule."
                        "\n\n"
                        "The three levels share one ingredient, a representation of each node computed from its features and its neighbourhood, and differ in how the prediction is read off. A node classifier applies a final layer to each node's representation. A link predictor scores a pair from its two representations, for example with a dot product. A graph classifier first pools all the node representations, by a sum, a mean or a maximum, into one vector."
                        "\n\n"
                        "In node and edge tasks the examples share inputs: two papers that cite the same work, or two accounts behind one device, are not independent draws, and every evaluation habit that assumes independence must be revisited. Graph-level examples are usually separate graphs, but near-duplicates, such as molecules built on the same scaffold, make random splits optimistic too."
                    ),
                },
                {
                    "title": "Transductive and inductive settings",
                    "body": (
                        "The second question is what the model may see while it is trained. In the transductive setting there is one fixed graph. All nodes, all edges and all features are available during training; only some labels are hidden, and the task is to fill them in. Semi-supervised node classification on a citation graph with a few dozen labelled papers is the classic case, and it is the setting of Steps 2 to 7 of the build."
                        "\n\n"
                        "In the inductive setting the model must handle nodes, edges or whole graphs that did not exist during training, without being retrained. New accounts join a payment network every minute; a molecular property model is applied to compounds nobody has made yet. The test data must then be genuinely absent at training time: Step 8 of the build deletes 120 nodes and all their edges before training, and restores them only for evaluation."
                        "\n\n"
                        "Choose the setting that matches deployment. A model evaluated transductively, with the test nodes' features and edges present during training, has already propagated information through the test neighbourhoods, and it will often look better than it performs on nodes that arrive later. When deployment is also temporal, as in fraud detection, the split must respect time as well: train on the past and test on the future."
                    ),
                },
                {
                    "title": "Splitting connected data without leaks",
                    "body": (
                        "Each level of task has its own way to split the data, and each split has its own way to leak."
                        "\n\n"
                        "- Node tasks: boolean masks over the nodes decide which labels the loss, the model selection and the final test may use. The loss is averaged over the training nodes only, but in the transductive setting message passing still runs over every node, so the masks hide labels, not nodes."
                        "\n"
                        "- Edge tasks: a fraction of the edges is held out as positive test pairs and removed from the graph before anything is computed, then paired with sampled non-edges as negatives. A test edge left in the graph lets its two endpoints average each other's features, so the model is scored on information it was given."
                        "\n"
                        "- Graph tasks: whole graphs go to one side of the split, and near-duplicates should go together, or the test set rewards memorisation."
                        "\n"
                        "- Derived inputs: a degree, a PageRank score or a neighbour's label computed on the full graph, future edges included, leaks the test period into the features even if the model never sees a test label."
                        "\n\n"
                        "The randomness of a split should be explicit. split_masks in Step 2 of the build takes the random order of the nodes as an argument, so the same order always gives the same masks, and the whole experiment can be repeated over several orders to measure how much the result depends on the split."
                    ),
                },
                {
                    "title": "Spending a small label budget",
                    "body": (
                        "In semi-supervised node classification the labels are the scarce resource, and they are spent in three places. Training labels enter the loss. Validation labels choose hyperparameters and decide when training stops. Test labels are looked at once, at the end. Benchmarks with fixed splits often provide many more validation labels than training labels, and then early stopping and model selection quietly learn from the larger set. The build gives validation as many labels as training, 40 each, so that the comparison stays honest."
                        "\n\n"
                        "Because examples are connected, a single split is a sample of one. Results move by several points when the masks, the initial weights or the graph change: in the final run of the build, the GCN's test accuracy ranges from 0.833 to 0.905 over five fresh graphs with identical settings. Report a mean and a spread over several splits and seeds, never a single number."
                        "\n\n"
                        "Finally, compare every graph model with a non-graph baseline evaluated on exactly the same masks. An MLP or a logistic regression on the node features answers the first question any graph model must face: does the graph help at all?"
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what a transductive split exposes",
                "body": (
                    "The graph of the build notebook has 480 nodes and 1893 edges, and Step 2 splits its nodes into 40 training, 40 validation and 400 test nodes. A two-layer GCN computes each node's output from its neighbourhood up to two hops away, so the training loss depends on every node within two hops of a training node."
                    "\n\n"
                    "Counting them: within one hop of the 40 training nodes, themselves included, there are 260 nodes, and within two hops 475. Those 475 include all 40 validation nodes and 395 of the 400 test nodes. Almost the whole graph shapes the training loss through its features and edges, while only 40 labels do. That is the transductive setting working as intended: the test nodes exist when the model is trained, and only their labels are hidden."
                    "\n\n"
                    "Now reuse the graph for link prediction and hold out 10% of the edges, 189 pairs. If they stay in the adjacency matrix, every held-out pair (u, v) is a pair of neighbours during propagation, and one GCN layer mixes v's features into u's representation with weight 1/√(d̃_u d̃_v). The scorer then rewards pairs whose representations were made similar by the very edge it is asked to predict. Step 9 of the build measures the effect on this graph: against random non-edges, an AUC of 0.633 with the test edges removed and 0.770 with them left in."
                ),
            },
            "code": {
                "title": "Leaving test edges in the graph inflates link prediction",
                "source": _CODE_TASKS,
                "explanation": (
                    "The graph has 1031 edges; 103 are held out as positives and paired with 103 random non-edges, and every pair is scored by the cosine of its features after one propagation step. With the test edges removed first, the AUC is 0.649: the features carry some community signal. With the same edges left in the graph, the identical scorer reaches 0.769, because each held-out pair averaged its own two endpoints during propagation. The model did not change; only the split leaked."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, call split_masks with three different random orders and report the class counts of each validation set. Why does the training set always have exactly 10 nodes per class?",
                "For each problem, name the task level, the setting (transductive or inductive) and the split you would use: suggesting friends in a social network, predicting the solubility of new molecules, labelling the remaining papers of a citation graph, and flagging new accounts in a payment network.",
                "Rerun the code above with 20% and then 50% of the edges held out. How do the two AUCs change, and why does the honest one change as well?",
                "In Step 8 of the build notebook, count the held-out nodes whose neighbours are all held out too, and explain what an inductive model can still use to classify them.",
            ],
            "build_step": 2,
        },
        # ── 2 ────────────────────────────────────────────────────────────────
        {
            "title": "Graph Laplacians and spectral views",
            "definition": "The matrix L = D − A and its normalised forms, whose eigenvectors act like Fourier modes on the graph: small eigenvalues vary smoothly across edges and large ones oscillate.",
            "application": "Spectral clustering, Laplacian smoothing and the derivation of graph convolutions all come from filtering node signals in this eigenbasis.",
            "pitfall": "Filters defined on one graph's eigenvectors do not transfer to another graph, and a full eigendecomposition costs O(n³), which rules it out for large graphs.",
            "objectives": [
                "Show that xᵀLx equals the sum of squared differences across edges, and use it to explain why small eigenvalues belong to smooth eigenvectors.",
                "Compute the spectrum of the normalised adjacency in Step 1 of the build, and explain why its eigenvalues lie in (−1, 1] and what the eigenvalue 1 counts.",
                "Describe a graph filter as a function of the eigenvalues, and explain why polynomial filters need no eigendecomposition.",
            ],
            "sections": [
                {
                    "title": "The Laplacian measures roughness",
                    "body": (
                        "Give every node u a number x_u: a signal on the graph. The Laplacian L = D − A, where D is the diagonal matrix of degrees, turns that signal into a measure of how much it changes across edges:"
                        "\n\n"
                        "    xᵀ L x = Σ_((u,v) ∈ E) (x_u − x_v)²"
                        "\n\n"
                        "with each undirected edge counted once. To see why, expand both terms: xᵀDx = Σ_u d_u x_u² counts each endpoint of each edge once, and xᵀAx = 2 Σ_((u,v) ∈ E) x_u x_v, so their difference is Σ_E (x_u² + x_v² − 2 x_u x_v). The sum is never negative, so L is positive semi-definite and its eigenvalues satisfy 0 = λ_1 ≤ λ_2 ≤ … ≤ λ_n."
                        "\n\n"
                        "For a unit eigenvector, xᵀLx is its eigenvalue. The constant vector has eigenvalue 0, because it does not change across any edge, and each connected component contributes one such zero eigenvalue, so their number counts the components. Eigenvectors with small eigenvalues change little across edges; those with large eigenvalues flip sign between neighbours. The code below confirms the identity on a 100-node graph for eigenvalues from 0 up to 16.751, and shows that the signs of the eigenvector with the second-smallest eigenvalue, the Fiedler vector, recover its two communities."
                    ),
                },
                {
                    "title": "Graph Fourier modes and filters",
                    "body": (
                        "Because L is symmetric, its eigenvectors u_1, …, u_n form an orthonormal basis, and every signal can be written in it:"
                        "\n\n"
                        "    x = Σ_i c_i u_i,   c_i = u_iᵀ x,   xᵀ L x = Σ_i λ_i c_i²"
                        "\n\n"
                        "On a cycle graph the eigenvectors can be chosen as the sines and cosines of the discrete Fourier transform, which is why they are called graph Fourier modes, with the eigenvalues in the role of frequencies. A spectral filter rescales each component by a function g of its frequency:"
                        "\n\n"
                        "    y = U g(Λ) Uᵀ x = Σ_i g(λ_i) c_i u_i"
                        "\n\n"
                        "where U holds the eigenvectors as columns and Λ the eigenvalues on its diagonal. A low-pass filter, with g large for small λ and small for large λ, removes the part of a signal that changes from neighbour to neighbour and keeps the smooth part."
                        "\n\n"
                        "Laplacian smoothing, which replaces x by (I − αL)x for a small α > 0, is such a filter, with g(λ) = 1 − αλ. So is the propagation step of a graph convolutional network. The normalised adjacency with self-loops, Â, shares its eigenvectors with the normalised Laplacian of the graph with self-loops, I − Â, and multiplying by Â scales the component whose Laplacian eigenvalue is μ by 1 − μ: smooth components are kept and rough ones shrink."
                    ),
                },
                {
                    "title": "Normalised Laplacians and the spectrum of Â",
                    "body": (
                        "Degrees vary enormously in real graphs, so two normalised forms are used: the symmetric L_sym = I − D^(−1/2) A D^(−1/2) and the random-walk L_rw = I − D^(−1) A. They are similar matrices, so they have the same eigenvalues, all in [0, 2], and for a connected graph the value 2 occurs only if it is bipartite."
                        "\n\n"
                        "Graph convolutional networks add self-loops first. With Ã = A + I and D̃ its degree matrix, the propagation matrix Â = D̃^(−1/2) Ã D̃^(−1/2) has eigenvalues in (−1, 1], because the self-loops exclude −1. The eigenvalue 1 belongs to the vector with entries √d̃_u and occurs once per connected component. Step 1 of the build checks both facts on its 480-node graph: the eigenvalues run from −0.4652 to 1, and 1 occurs twice, because node 169 is isolated and forms a component of its own."
                        "\n\n"
                        "Repeated propagation is repeated filtering: Â^k multiplies the component with eigenvalue λ by λ^k. Every component except those with λ = 1 shrinks geometrically, which is why a few propagation steps remove noise from features on a homophilous graph, and many steps erase the differences between nodes. On the build's graph only 71 of the 480 eigenvalues exceed 0.5, so most components are at least halved by every step."
                    ),
                },
                {
                    "title": "Cost, and why spectral filters do not transfer",
                    "body": (
                        "A full eigendecomposition of an n × n matrix costs O(n³) operations and O(n²) memory. For a graph with 100,000 nodes that is about 10^15 operations and a dense matrix of 10^10 numbers, which rules out filtering with explicit eigenvectors on large graphs. Two ideas avoid it."
                        "\n\n"
                        "- Polynomial filters. A filter g(λ) = Σ_(k=0..K) θ_k λ^k needs no eigenvectors at all, because U g(Λ) Uᵀ x = Σ_k θ_k L^k x, which costs K sparse matrix-vector products, each proportional to the number of edges. The filter is also local: (L^k x)_u depends only on nodes within k hops of u. Chebyshev polynomials give numerically stable versions, and their first-order case leads to the GCN layer."
                        "\n"
                        "- Partial eigendecompositions. Spectral clustering needs only the few eigenvectors with the smallest eigenvalues, which iterative methods such as the Lanczos algorithm compute from sparse matrix products."
                        "\n\n"
                        "Spectral coefficients are not portable. Two graphs have different eigenvector bases, even when they have the same number of nodes, and an eigenvector is defined only up to its sign, or up to a rotation when an eigenvalue repeats. Coefficients learned for one graph's eigenvectors therefore mean nothing on another graph, whereas a polynomial in L or Â is a rule that applies to any graph."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: smoothing a signal on a path",
                "body": (
                    "Take the path 0 – 1 – 2 with the signal x = (1, 2, 4). Its Laplacian is"
                    "\n\n"
                    "    L = [[1, −1, 0], [−1, 2, −1], [0, −1, 1]]"
                    "\n\n"
                    "with eigenvalues 0, 1 and 3 and unit eigenvectors u_1 = (1, 1, 1)/√3, u_2 = (1, 0, −1)/√2 and u_3 = (1, −2, 1)/√6. The first is constant, the second changes sign once along the path and the third twice: they are the path's lowest, middle and highest frequencies."
                    "\n\n"
                    "The coefficients of x are c_1 = 7/√3 ≈ 4.0415, c_2 = −3/√2 ≈ −2.1213 and c_3 = 1/√6 ≈ 0.4082. The roughness is xᵀLx = (1 − 2)² + (2 − 4)² = 5, and the spectral formula agrees: 0 × c_1² + 1 × 4.5 + 3 × (1/6) = 4.5 + 0.5 = 5."
                    "\n\n"
                    "An ideal low-pass filter that keeps λ ≤ 1 and removes λ = 3 subtracts c_3 u_3 = (0.1667, −0.3333, 0.1667) and leaves (0.8333, 2.3333, 3.8333). The mean, 2.3333, is unchanged because the constant component was kept; the zigzag around a straight line is gone; and the roughness falls from 5 to 4.5. A graph convolution applies a smooth version of such a filter in every layer, without computing a single eigenvector."
                ),
            },
            "code": {
                "title": "Eigenvalues measure roughness, and the second eigenvector finds communities",
                "source": _CODE_LAPLACIAN,
                "explanation": (
                    "The 100-node graph with two communities has a single zero eigenvalue, so it is connected; the next eigenvalues are 1.402 and 1.687. For every unit eigenvector the sum of squared differences across edges equals its eigenvalue, from 0 for the constant vector to 16.751 for the roughest, below the bound of twice the largest degree, 28. The signs of eigenvector 1 match the communities for 100% of the nodes, and the eigenvalues of the normalised Laplacian run from 4.4e-16 to 1.629, inside [0, 2]."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, compute the eigenvalues of the combinatorial Laplacian D − A of the graph and count those within 1e-9 of zero. Does the count agree with the number of eigenvalues of Â equal to 1, and why?",
                "For the path 0 – 1 – 2 – 3, compute the eigenvalues of L numerically and check that the eigenvector of the second-smallest eigenvalue changes sign exactly once along the path.",
                "Apply (I − αL)^k to a noisy signal on the code's two-community graph for α = 0.05 and k = 1, 5 and 20, and report how its correlation with the community labels changes. For which α does the filter amplify some components instead of shrinking them?",
                "Explain in three sentences why a filter given by its 100 spectral coefficients on one 100-node graph cannot be applied to another 100-node graph, while the filter x ↦ 0.5x + 0.5Âx can.",
            ],
            "build_step": 1,
        },
        # ── 3 ────────────────────────────────────────────────────────────────
        {
            "title": "Random-walk node embeddings",
            "definition": "Sampling short node sequences by stepping along edges, treating them as sentences and training a skip-gram model so co-occurring nodes get similar vectors; biased steps favour homophily or roles.",
            "application": "DeepWalk and node2vec give unsupervised features for classifiers and link predictors; node2vec's return and in-out parameters trade breadth-first against depth-first exploration.",
            "pitfall": "These embeddings are transductive and ignore node attributes: a new node has no vector until the whole model is retrained.",
            "objectives": [
                "Explain how walks, a context window and the skip-gram objective with negative sampling turn closeness in a graph into similarity of vectors.",
                "Compute node2vec's second-order transition probabilities for given return and in-out parameters p and q, and predict whether the walk stays local or moves outwards.",
                "Compare walk embeddings with the GCN embeddings of Step 9 of the build, and explain why only the latter can embed a node that arrives after training.",
            ],
            "sections": [
                {
                    "title": "From walks to sentences",
                    "body": (
                        "DeepWalk turns a graph into text. From every node it starts a fixed number of short random walks, moving at each step to a neighbour chosen uniformly at random. Each walk is a sentence whose words are node identifiers, and nodes that appear within a few positions of each other become training pairs, just as nearby words do in a language model:"
                        "\n\n"
                        "1. From each node, start r walks of length ℓ."
                        "\n"
                        "2. For each position i of each walk, pair the node at i with every other node at positions i − w to i + w, where w is the window size."
                        "\n"
                        "3. Learn an embedding for each node, and a separate context vector, so that pairs that occur together score highly."
                        "\n\n"
                        "Nodes that are close in the graph, or share many neighbours, co-occur often and end up with similar vectors. The walks are a cheap way to sample each node's neighbourhood over several hops: ten walks of 80 steps from each of 10,000 nodes give a corpus of 8,000,000 node visits, and its co-occurrence counts estimate how likely a short walk is to connect two nodes."
                        "\n\n"
                        "Nothing in the procedure uses node features or labels. The embeddings are learned without supervision and then used as input features for a separate classifier or link predictor."
                    ),
                },
                {
                    "title": "The skip-gram objective",
                    "body": (
                        "Skip-gram scores a pair by the dot product of the target's embedding z_u and the context vector c_v, and models the probability of seeing v in u's context as a softmax over all nodes:"
                        "\n\n"
                        "    P(v | u) = exp(z_uᵀ c_v) / Σ_w exp(z_uᵀ c_w)"
                        "\n\n"
                        "The denominator sums over all n nodes, which is too expensive for every training pair. Negative sampling replaces it with a binary task: tell the observed pair apart from k pairs (u, w_1), …, (u, w_k) whose w_j are drawn from a noise distribution, by maximising"
                        "\n\n"
                        "    log σ(z_uᵀ c_v) + Σ_(j=1..k) log σ(−z_uᵀ c_(w_j))"
                        "\n\n"
                        "where σ is the logistic function. DeepWalk used a hierarchical softmax instead; node2vec used negative sampling. Seen this way, the objective is link prediction in disguise: positive pairs co-occur on walks, negatives are random, and the score is a dot product, the same kind of decoder that Step 9 of the build applies to GCN embeddings, normalised there to a cosine."
                        "\n\n"
                        "The code below takes a count-based shortcut instead of gradient training. It builds the co-occurrence matrix of the walks, keeps its positive pointwise mutual information and factorises that with a singular value decomposition. Like skip-gram, it gives similar vectors to nodes that co-occur more often than chance."
                    ),
                },
                {
                    "title": "Biased walks: node2vec's p and q",
                    "body": (
                        "node2vec makes the walk second-order: the next step depends on where the walk came from. Suppose it has just moved from node t to node v. Each neighbour x of v gets an unnormalised weight, multiplied by the edge weight:"
                        "\n\n"
                        "    α(t, x) = 1/p if x = t;   1 if x is a neighbour of t;   1/q otherwise"
                        "\n\n"
                        "The return parameter p controls going back: a large p makes immediate backtracking rare. The in-out parameter q controls how far the walk travels. With q > 1, nodes two hops from t are down-weighted and the walk keeps circling where it started, like a breadth-first search; with q < 1 they are up-weighted and the walk moves outwards, like a depth-first search. Setting p = q = 1 recovers DeepWalk's uniform walk."
                        "\n\n"
                        "The node2vec paper links the two regimes to two notions of similarity. Outward, depth-first-like walks cover a node's wider community, so nodes of the same cluster get similar vectors: the homophily view, suited to labels that follow communities. Local, breadth-first-like walks describe each node's immediate surroundings, so nodes in similar local positions, such as hubs or bridges in different parts of the graph, can get similar vectors: the view of structural roles. The right p and q depend on which kind of similarity the downstream task rewards, so they are hyperparameters to choose on validation data."
                    ),
                },
                {
                    "title": "What walk embeddings cannot do",
                    "body": (
                        "Walk embeddings are a lookup table, with one free vector for each node seen during training. Three consequences follow."
                        "\n\n"
                        "- They are transductive. A node that joins the graph later has no row in the table. Its vector can come only from retraining, or from an ad hoc rule, such as averaging its neighbours' vectors, that the training never optimised."
                        "\n"
                        "- They ignore node features. A paper's text or an account's behaviour plays no part unless it is concatenated afterwards. Graph neural networks compute embeddings from features and neighbourhoods with shared weights, so the same function embeds a new node, which Step 8 of the build tests."
                        "\n"
                        "- They are not comparable across runs. The objective depends only on dot products, so rotating every embedding and every context vector by the same orthogonal matrix fits equally well. Two trainings give different coordinates, and a classifier trained on one set of vectors does not apply to another."
                        "\n\n"
                        "Evaluate them like any other features: train a simple classifier on the labelled nodes and score it on held-out nodes, or score held-out edges after removing those edges from the graph before the walks are sampled. In the code below, walk embeddings with 15 labels classify 0.879 of the test nodes correctly, against 0.315 for random vectors."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one biased step",
                "body": (
                    "A node2vec walk has just moved from node t to node v, and v has four neighbours: t itself; x_1, which is also a neighbour of t; and x_2 and x_3, which are two hops from t. With equal edge weights, the unnormalised step weights are 1/p, 1, 1/q and 1/q."
                    "\n\n"
                    "With p = 4 and q = 0.5 the weights are 0.25, 1, 2 and 2, which sum to 5.25, so the probabilities are 0.048 for returning to t, 0.190 for x_1 and 0.381 each for x_2 and x_3. The walk rarely turns back and prefers to move away: 0.762 of its steps go to nodes two hops from where it came from. Over many steps it travels far, the depth-first-like regime that groups nodes by community."
                    "\n\n"
                    "With p = 1 and q = 2 the weights are 1, 1, 0.5 and 0.5, which sum to 3, so the probabilities are 0.333, 0.333, 0.167 and 0.167. Two thirds of the steps stay with t or its neighbours, and the walk keeps circling the neighbourhood it started in: the breadth-first-like regime that describes local structure. With p = q = 1 every neighbour has probability 0.25, DeepWalk's uniform step."
                    "\n\n"
                    "The corpus these steps generate is large: ten walks of 80 steps from each of 10,000 nodes are 8,000,000 node visits, each paired with every node inside its window."
                ),
            },
            "code": {
                "title": "Walk embeddings from co-occurrence counts",
                "source": _CODE_WALKS,
                "explanation": (
                    "On a 180-node graph with three communities, ten uniform walks of 20 steps from every node give co-occurrence counts within a window of five steps. Factorising their positive pointwise mutual information gives 16-dimensional embeddings, and logistic regression trained on 15 labelled nodes classifies 0.879 of the other 165 correctly, against 0.315 with random vectors, near the chance level of one third. The last line states the limitation: the table has rows for the 180 nodes that were walked and none for a new node."
                ),
            },
            "practice": [
                "Change the code above to take node2vec's second-order step with p = 1 and q = 0.5, then with q = 2, and compare the test accuracies. Which setting suits this graph, whose labels follow communities, and why?",
                "In Step 9 of the build notebook, replace the GCN embeddings by walk embeddings computed on the graph without the test edges, and compare their AUCs against random and two-hop negatives.",
                "Show that multiplying every embedding and every context vector by the same orthogonal matrix leaves the skip-gram objective unchanged. What does that imply for comparing the embeddings of two training runs?",
                "A new account joins the payment graph with three edges. Describe two ways to give it a walk embedding without retraining, and state what each assumes.",
            ],
            "build_step": 9,
        },
        # ── 4 ────────────────────────────────────────────────────────────────
        {
            "title": "Message passing",
            "definition": "Updating each node's representation from its own state and a permutation-invariant aggregate (sum, mean or max) of messages from its neighbours, so k layers see the k-hop neighbourhood.",
            "application": "The neural message-passing framework covers graph convolutional, GraphSAGE, attention and molecular property models, which differ only in their message and update functions.",
            "pitfall": "Stacking many layers causes oversmoothing: representations become nearly identical across nodes, so accuracy often falls beyond two to four layers.",
            "objectives": [
                "Write one message-passing layer as message, aggregation and update functions, and identify these three functions in GCN, GraphSAGE and graph attention layers.",
                "Implement the layer in matrix form with a cache, as gcn_layer_forward does in Step 3 of the build, and state its cost in terms of nodes, edges and feature widths.",
                "Explain why the aggregation must ignore the order of the neighbours, and measure how receptive fields grow and representations converge as layers are stacked.",
            ],
            "sections": [
                {
                    "title": "Message, aggregate, update",
                    "body": (
                        "A message-passing layer updates every node in three moves. Each neighbour v of node u sends a message that depends on both states and, optionally, on the edge; the messages are combined by an aggregation that ignores their order; and the result is merged with u's own state:"
                        "\n\n"
                        "    m_u = AGG_(v ∈ N(u)) ψ(h_u, h_v, e_uv)"
                        "\n"
                        "    h′_u = φ(h_u, m_u)"
                        "\n\n"
                        "Here h_u is u's current representation, e_uv the features of the edge, ψ the message function, AGG a sum, mean or maximum, and φ the update function, usually a small neural network. The same ψ and φ, with the same weights, are used at every node, so the number of parameters does not depend on the size of the graph, and a trained layer applies to any graph."
                        "\n\n"
                        "Familiar models are choices of these functions. A GCN layer sends h_v/√(d̃_u d̃_v), sums over the neighbours and u itself, and updates with a linear map and a ReLU. A GraphSAGE layer averages the neighbours and combines the mean with u's own state through separate weights. An attention layer weights each message by a coefficient computed from the two endpoints. Gilmer et al. (2017) showed that a range of such models, several of them built for molecules, fit this one framework."
                    ),
                },
                {
                    "title": "Why the aggregate must ignore order",
                    "body": (
                        "A graph has no natural order of its nodes. Storing it imposes one, the row order of A, but any relabelling describes the same graph. If a permutation matrix Π reorders the nodes, the adjacency becomes ΠAΠᵀ and the features ΠX, and a node-level model f should give the same answers in the new order:"
                        "\n\n"
                        "    f(ΠAΠᵀ, ΠX) = Π f(A, X)"
                        "\n\n"
                        "This property is permutation equivariance. A layer has it when every node applies the same function and combines its neighbours with an operation that ignores their order, such as a sum, a mean or a maximum. Concatenating the neighbours' vectors in storage order would break it: the output would depend on an arbitrary labelling, and nodes with different numbers of neighbours would need inputs of different sizes."
                        "\n\n"
                        "Graph-level models need invariance instead, f(ΠAΠᵀ, ΠX) = f(A, X), which an order-free readout, such as the sum of all node vectors, provides after the message-passing layers."
                        "\n\n"
                        "The choice among sum, mean and max is not neutral. A sum keeps the number of neighbours, a mean keeps only their proportions, and a max keeps only which values occur. The lesson on the Weisfeiler-Lehman test shows what each of them can and cannot tell apart."
                    ),
                },
                {
                    "title": "Matrix form, the cache and the cost",
                    "body": (
                        "For a whole graph, one layer that aggregates with a weighted operator P is a pair of matrix products:"
                        "\n\n"
                        "    H′ = σ(P H W + 1 bᵀ)"
                        "\n\n"
                        "with H the n × d matrix of node states, W a d × d′ weight matrix shared by all nodes, b a bias, and P the aggregation operator: Â for a GCN, a row-normalised adjacency for a mean, the identity for a network that ignores the graph. Step 3 of the build implements this layer as gcn_layer_forward and returns a cache of P, PH, W and the pre-activation Z = PHW + b, because the backward pass needs them: dW = (PH)ᵀ dZ and dH = Pᵀ dZ Wᵀ. The second formula is message passing run backwards along the reversed edges."
                        "\n\n"
                        "With P stored as a sparse matrix with m non-zero entries, computing PH costs about m·d operations and (PH)W about n·d·d′. Real graphs are sparse, with m a small multiple of n, so a layer takes time linear in the size of the graph. Memory is the harder limit: training must keep every layer's cache until the backward pass, which on graphs with millions of nodes, or with many layers, motivates the neighbour sampling of the GraphSAGE lesson."
                    ),
                },
                {
                    "title": "Receptive fields and oversmoothing",
                    "body": (
                        "After k layers, a node's representation depends on every node within k hops: its receptive field. In the code below, on a 300-node graph, the average receptive field grows from 5.6 nodes after one layer to 213.1 after four and 296.0 after seven, when every node except the two isolated ones sees its whole 298-node component. More layers let information travel further, but in a small-world graph a few layers already reach most of it."
                        "\n\n"
                        "Stacking averaging layers also makes representations alike. Repeated multiplication by Â keeps the component along its top eigenvector, whose entries are proportional to √d̃_u, and shrinks every other component, so within a connected component the rows of Â^k H approach a common direction and differ only in length. In the code, the mean cosine similarity between nodes of different communities rises from 0.015 after one layer to 0.624 after eight, while within communities it reaches 0.672: the differences that could separate nodes are being averaged away. That is oversmoothing."
                        "\n\n"
                        "Remedies stop each layer from being a pure average: residual connections that add h_u back, separate weights for a node's own state as in GraphSAGE, concatenating the outputs of several layers, or simply keeping to two to four layers."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one node, four aggregators",
                "body": (
                    "Node u has state 1.0 and three neighbours with states 2, 4 and 9, whose degrees are 1, 4 and 2; u's own degree is 3. Compare what different layers pass to u, before any weights are applied."
                    "\n\n"
                    "- Sum: 2 + 4 + 9 = 15. It grows with the number of neighbours."
                    "\n"
                    "- Mean: 15/3 = 5. It keeps the neighbours' typical value and forgets how many there were."
                    "\n"
                    "- Max: 9. It keeps only the most extreme neighbour."
                    "\n"
                    "- GCN weighting over u and its neighbours, with d̃ = d + 1: u keeps 1/d̃_u = 1/4 = 0.25 of its own state, and the neighbours get 1/√(d̃_u d̃_v), that is 1/√8 = 0.3536, 1/√20 = 0.2236 and 1/√12 = 0.2887. The aggregate is 0.25 × 1 + 0.3536 × 2 + 0.2236 × 4 + 0.2887 × 9 = 0.25 + 0.7071 + 0.8944 + 2.5981 = 4.4496."
                    "\n\n"
                    "The GCN weights sum to 1.1158, not 1: the symmetric normalisation is not an average. It also discounts messages from well-connected neighbours: the neighbour of degree 4 gets the weight 0.2236, less than the 0.3536 of the neighbour of degree 1. A plain mean over u and its neighbours, which the random-walk normalisation gives, would be (1 + 2 + 4 + 9)/4 = 4.0. Which choice is right depends on whether the task cares about how many neighbours there are, what they are typically like, or how connected they are."
                ),
            },
            "code": {
                "title": "Receptive fields grow, and representations converge",
                "source": _CODE_MESSAGE,
                "explanation": (
                    "On a 300-node graph with four communities, the average receptive field grows from 5.6 nodes after one layer to 25.2 after two, 213.1 after four and 296.0 from seven layers on. Propagating random features with Â makes the nodes alike: the mean cosine between nodes of different communities rises from 0.015 to 0.624 after eight layers, and between nodes of the same community from 0.026 to 0.672, so everything converges while the gap between communities stays small. The graph has 3 components, 2 of them isolated nodes."
                ),
            },
            "practice": [
                "In Step 3 of the build notebook, call gcn_layer_forward with P = np.eye(n) and with P = A_hat on the same weights, and compare the outputs for a node with many neighbours and for the isolated node 169.",
                "Relabel the nodes of a small graph with a random permutation and check numerically that gcn_layer_forward returns the permuted output. Then replace the aggregation by concatenating each node's first two neighbours in storage order, and show that the check fails.",
                "Add a residual connection, H′ = H + ÂH, to the propagation in the code above, and report the mean cosine between communities after eight layers. Explain the change.",
                "Count the multiplications of one layer for a graph with 1,000,000 nodes and 10,000,000 edges, with 128 input and 64 output features, first with a dense and then with a sparse P.",
            ],
            "build_step": 3,
        },
        # ── 5 ────────────────────────────────────────────────────────────────
        {
            "title": "Graph convolutional networks",
            "definition": "Layers H′ = σ(Â H W) with Â = D̃^(−1/2) (A + I) D̃^(−1/2): a first-order approximation of spectral filtering that averages each node with its degree-normalised neighbours.",
            "application": "Two layers make a strong semi-supervised node classifier with few labels, and simplified variants show that much of the gain comes from propagating features with Â^k alone.",
            "pitfall": "Assuming homophily: when neighbours tend to have different labels, averaging blurs the signal and a plain network on node features can win.",
            "objectives": [
                "Derive the GCN layer from a first-order Chebyshev approximation of a spectral filter, including the renormalisation trick that replaces I + D^(−1/2) A D^(−1/2) by Â.",
                "Derive the gradients of a two-layer GCN with a masked loss and verify them by finite differences, as gcn_layer_backward and numerical_gradient do in Step 5 of the build.",
                "Compare a GCN with an MLP and with SGC on the same masks, and explain from the edge homophily when graph convolution should help.",
            ],
            "sections": [
                {
                    "title": "From a spectral filter to one propagation step",
                    "body": (
                        "Kipf and Welling started from a spectral filter on the normalised Laplacian L = I − D^(−1/2) A D^(−1/2), whose eigenvalues lie in [0, 2], and approximated it by a polynomial of degree one, which needs no eigenvectors:"
                        "\n\n"
                        "    g_θ ⋆ x ≈ θ_0 x + θ_1 (L − I) x = θ_0 x − θ_1 D^(−1/2) A D^(−1/2) x"
                        "\n\n"
                        "This is the first-order Chebyshev approximation with the largest eigenvalue taken to be 2. Tying the two parameters, θ = θ_0 = −θ_1, leaves one parameter per filter:"
                        "\n\n"
                        "    g_θ ⋆ x ≈ θ (I + D^(−1/2) A D^(−1/2)) x"
                        "\n\n"
                        "The operator in brackets has eigenvalues in [0, 2], so applying it again and again in a deep network can make signals and gradients explode. The renormalisation trick adds the self-loops before normalising, which turns it into Â = D̃^(−1/2) (A + I) D̃^(−1/2), with eigenvalues in (−1, 1]. The code below shows the difference on a random graph: 20 applications of the first operator multiply the length of a random signal by about 100,000, while 20 applications of Â shrink it to 0.11 of its length. With several input channels and output features, θ becomes a matrix W, and the layer is H′ = σ(Â H W)."
                    ),
                },
                {
                    "title": "The two-layer model and its gradients",
                    "body": (
                        "The semi-supervised classifier stacks two layers and a softmax,"
                        "\n\n"
                        "    Ŷ = softmax(Â ReLU(Â X W_1 + b_1) W_2 + b_2)"
                        "\n\n"
                        "and minimises the cross-entropy averaged over the labelled nodes only, plus an L2 penalty on the weights. Training is full-batch: every step propagates over the whole graph."
                        "\n\n"
                        "The gradients follow from the chain rule. Let M be the set of labelled nodes, p_u row u of Ŷ, and G the gradient of the loss with respect to the logits: G is (p_u − onehot(y_u))/|M| on the labelled rows and zero elsewhere. With H_1 the hidden layer, the output layer gives ∂L/∂W_2 = (ÂH_1)ᵀ G and ∂L/∂H_1 = Âᵀ G W_2ᵀ. The ReLU passes the gradient only where its input was positive, giving dZ_1, and then ∂L/∂W_1 = (ÂX)ᵀ dZ_1."
                        "\n\n"
                        "Two features of these formulas matter. The gradient comes from the labelled nodes only, but through Âᵀ it involves their neighbourhoods, which is how unlabelled nodes shape the training. And the transpose on Â is invisible, because Â is symmetric, so a gradient check must use a non-symmetric operator to catch a missing transpose. Step 5 of the build shows a backward pass without the transpose passing the check on Â, with a relative error of 5.2e-10, and failing it on a non-symmetric operator, with 0.41."
                    ),
                },
                {
                    "title": "What the baselines reveal",
                    "body": (
                        "Two baselines separate what a GCN gets from the graph and what it gets from its learned layers. An MLP on the node features, which is the same network with Â replaced by I, measures what the graph adds. SGC (Wu et al., 2019) removes the nonlinearities, so K layers collapse into one fixed propagation followed by a linear classifier:"
                        "\n\n"
                        "    Ŷ = softmax(Â^K X Θ)"
                        "\n\n"
                        "Â^K X is computed once, before training, so SGC trains as fast as logistic regression; it measures what the learned layers add on top of propagation."
                        "\n\n"
                        "In Step 7 of the build, on a graph with an edge homophily of 0.616 and 40 training labels, every model chose its settings on the same validation nodes. The MLP reached a test accuracy of 0.665 and logistic regression on the features 0.662, while SGC with K = 2 reached 0.882 and the GCN 0.873. On five fresh graphs the averages were 0.575 for the MLP, 0.859 for SGC and 0.871 for the GCN. Propagation accounts for almost all the gain on these graphs. That does not make the nonlinearity useless in general, but it makes SGC the first model to try, and a GCN that cannot beat it has not yet earned its extra machinery."
                    ),
                },
                {
                    "title": "When averaging hurts",
                    "body": (
                        "Graph convolution assumes that a node's neighbours are informative about its label in the same way as its own features, so that averaging them reduces noise rather than adding it. The simplest check is the edge homophily, the fraction of edges whose endpoints share a label. With C balanced classes, random edges give about 1/C."
                        "\n\n"
                        "On a homophilous graph, averaging over neighbours that mostly share a label cancels independent noise in the features, which is why a GCN can do well with very few labels. On a heterophilous graph, where linked nodes tend to differ, as when buyers link to sellers or fraudsters to their victims, the average mixes the classes, and an MLP on the features can be the better model. Before choosing a GCN:"
                        "\n\n"
                        "- estimate the edge homophily from the labelled nodes and compare it with 1/C;"
                        "\n"
                        "- compare the GCN with an MLP and with logistic regression on the same masks;"
                        "\n"
                        "- if homophily is low, prefer layers that keep a node's own features apart from its neighbours' aggregate, as GraphSAGE does, or that weight neighbours differently, as attention does."
                        "\n\n"
                        "Homophily belongs to the labels as much as to the graph. The same network can be homophilous for one task, such as the topic of a community, and heterophilous for another, such as the role each member plays."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one layer, forward and backward",
                "body": (
                    "Take the path 0 – 1 – 2 with one feature per node, x = (1, 2, 4), and a layer with one output, weight W = 1.5 and bias b = −2. From Step 1 of the build, the rows of Â for this path are (0.5, 0.408, 0), (0.408, 0.333, 0.408) and (0, 0.408, 0.5)."
                    "\n\n"
                    "Forward: Âx = (1.3165, 2.7079, 2.8165). Multiplying by 1.5 and adding −2 gives the pre-activation Z = (−0.0253, 2.0619, 2.2247), and the ReLU outputs (0, 2.0619, 2.2247). Node 0's pre-activation is just below zero, so its unit is switched off."
                    "\n\n"
                    "Backward, for the loss L = the sum of the outputs: the gradient arriving at the outputs is (1, 1, 1), and the ReLU passes it only where Z > 0, so dZ = (0, 1, 1). Then"
                    "\n\n"
                    "    ∂L/∂W = (Âx)ᵀ dZ = 2.7079 + 2.8165 = 5.5244,   ∂L/∂b = 0 + 1 + 1 = 2"
                    "\n"
                    "    ∂L/∂x = Âᵀ dZ × W = (0.6124, 1.1124, 1.3624)"
                    "\n\n"
                    "Node 0's output is zero and sends no gradient back through its own unit, yet node 0's input feature still receives 0.6124, because node 1, which is active, read 0.408 of it during the forward pass. Gradients travel back along the edges that messages travelled forward. Step 5 of the build checks formulas like these against finite differences for every parameter."
                ),
            },
            "code": {
                "title": "The renormalisation trick keeps repeated propagation stable",
                "source": _CODE_GCN,
                "explanation": (
                    "On a 200-node random graph, the first-order operator I + D^(−1/2) A D^(−1/2) has eigenvalues between 0.360 and 2.000, so repeated application amplifies a random signal: its length grows 4.43 times after 5 applications, 100.99 times after 10 and 100,128.01 times after 20. The renormalised Â has eigenvalues between −0.463 and 1.000, and the same signal shrinks to 0.11 of its length, the part along the eigenvalue 1. The last check confirms that Âx is a spectral filter, U diag(λ) Uᵀ x."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, run gradient_check on gcn_loss_and_grads_without_transpose with A_hat_ring and with P_check, and explain why the buggy backward pass passes one check and fails the other.",
                "Repeat the comparison of Step 7 of the build on a heterophilous graph, make_sbm_graph(0, p_in=0.01, p_out=0.02): report its edge homophily and the test accuracies of the MLP, SGC and the GCN.",
                "Derive ∂L/∂b_1 for the two-layer GCN and check your formula against gcn_backward on the toy problem of Step 5 of the build.",
                "Show that without the ReLU a two-layer GCN computes Â²X W_1 W_2 plus bias terms, and compare it with SGC with K = 2 in Step 7 of the build.",
            ],
            "build_step": 5,
        },
        # ── 6 ────────────────────────────────────────────────────────────────
        {
            "title": "GraphSAGE and inductive learning",
            "definition": "Learning aggregation functions over sampled, fixed-size neighbourhoods combined with each node's own features, so the trained model applies to nodes and graphs never seen in training.",
            "application": "Neighbour sampling bounds memory and compute for graphs with millions of nodes, enabling mini-batch training and predictions for new nodes in production.",
            "pitfall": "Sampling too few neighbours for high-degree nodes adds variance, and fixing the sample at evaluation time hides that variance from the reported metrics.",
            "objectives": [
                "Implement a GraphSAGE-mean layer with separate self and neighbour weights, and its backward pass, as sage_layer_forward and sage_layer_backward do in Step 8 of the build.",
                "Derive the variance of a sampled neighbour mean, including the finite-population factor, and the size of a sampled mini-batch computation graph.",
                "Evaluate a model inductively on nodes deleted before training, and report the spread over sampling draws and over fresh graphs rather than a single number.",
            ],
            "sections": [
                {
                    "title": "Aggregate a sample, then combine with the node's own state",
                    "body": (
                        "A GraphSAGE layer (Hamilton, Ying and Leskovec, 2017) computes, for each node u, an aggregate of a sample of its neighbours and combines it with u's own representation:"
                        "\n\n"
                        "    h_N(u) = AGG({h_v : v ∈ S(u)})"
                        "\n"
                        "    h′_u = σ(W [h_u ‖ h_N(u)])"
                        "\n\n"
                        "where S(u) is a uniform sample of at most k neighbours, ‖ is concatenation and σ a nonlinearity; the original also rescales each h′_u to unit length. Multiplying a concatenation by W is the same as using two matrices, W_self for h_u and W_neigh for the aggregate, which is how Step 8 of the build writes it: H′ = σ(H W_self + M H W_neigh + b), with M the row-normalised matrix of the sampled neighbourhoods."
                        "\n\n"
                        "The paper compared several aggregators: the mean; an LSTM applied to a random ordering of the neighbours; and max pooling, an element-wise maximum after a small neural network on each neighbour. The mean is the simplest and is the one built here. Keeping W_self separate means a node's own features are not diluted by its neighbours, so the layer can learn to rely on them when the neighbours are uninformative. The price is twice the weights: 1172 against the GCN's 596 in the build's two-layer models."
                    ),
                },
                {
                    "title": "Sampling bounds the cost",
                    "body": (
                        "Full-graph training propagates every node at every step, which needs the whole graph and every layer's activations in memory. GraphSAGE trains on mini-batches instead. For a batch of B target nodes and two layers, it samples k_1 neighbours of each target and k_2 neighbours of each of those, so the computation graph has at most"
                        "\n\n"
                        "    B (1 + k_1 + k_1 k_2)"
                        "\n\n"
                        "nodes, however large the degrees are. With B = 256, k_1 = 25 and k_2 = 10 that is at most 70,656 nodes, while the full two-hop neighbourhoods of the same batch, in a graph where every node has 50 neighbours, could reach 653,056. The cost of a training step no longer depends on the size of the graph, which makes training on graphs with millions of nodes possible."
                        "\n\n"
                        "Sampling has costs of its own. The sampled mean is a random estimate of the full mean; the computation graphs of nearby targets overlap, so some work is repeated; and the number of sampled nodes still grows exponentially with depth, so sampled models stay shallow. On the build's 480-node graph sampling saves nothing, and Step 8 simply samples for every node at once; at scale one samples only the computation graph of each mini-batch."
                    ),
                },
                {
                    "title": "The variance of a sampled mean",
                    "body": (
                        "Let node u have d neighbours whose feature values h_1, …, h_d have mean μ and population variance σ² = (1/d) Σ_i (h_i − μ)². The mean of a uniform sample of k of them, drawn without replacement, is unbiased, with variance"
                        "\n\n"
                        "    Var(sample mean) = (σ²/k) × (d − k)/(d − 1)"
                        "\n\n"
                        "The first factor is the familiar σ²/k. The second, the finite-population correction, is close to 1 when k is much smaller than d and falls to 0 at k = d, when the sample is the whole neighbourhood. The code below checks the formula by simulation for a node with 40 neighbours: for k = 5 the simulated variance is 0.12353 and the formula gives 0.12183."
                        "\n\n"
                        "Two consequences follow. A small k makes the aggregate noisy for exactly the nodes with many diverse neighbours, the hubs, while low-degree nodes are untouched, because all their neighbours fit in the sample. And the noise compounds, since each layer's sampled aggregate feeds the next layer's. During training the noise acts partly as a regulariser, but at evaluation time it makes predictions depend on the draw: either aggregate all neighbours when evaluating, or average and report over several draws."
                    ),
                },
                {
                    "title": "Evaluating inductively",
                    "body": (
                        "An inductive claim needs test nodes the model never saw. Step 8 of the build deletes 120 of its 480 nodes, with all their edges, which removes 820 of the 1893 edges; it trains on what remains, and only then restores the full graph for prediction. Three lessons from its results generalise."
                        "\n\n"
                        "- A GCN is inductive too. Its weights refer to no particular node, so recomputing Â for the enlarged graph is enough: on the held-out nodes it scored 0.875, against GraphSAGE's 0.842 with all neighbours. GraphSAGE's real advantages are the bounded cost of sampling and the separate self weights, not induction itself."
                        "\n"
                        "- One draw is not a result. Evaluated with k = 1 sampled neighbour, ten draws ranged from 0.683 to 0.842; with k = 5, the training sample size, from 0.825 to 0.867."
                        "\n"
                        "- One graph is not a result either. On five fresh graphs with the same settings, GraphSAGE averaged 0.737 with a standard deviation of 0.052, against 0.858 for the GCN: the graph on which its settings were chosen had flattered it."
                        "\n\n"
                        "In production the same questions arise over time: train on the graph as it was, evaluate on nodes that arrived later, and build their neighbourhoods only from edges that existed when each prediction would have been made."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how many neighbours to sample",
                "body": (
                    "A hub in a payment graph has d = 1,000 neighbours, and one of their features has a population variance of σ² = 4. How noisy is the mean of a sample?"
                    "\n\n"
                    "With k = 10 sampled neighbours the variance is (4/10) × (990/999) = 0.3964, a standard deviation of 0.6296. Without the finite-population correction it would be 0.4000: with 10 of 1,000 neighbours the correction hardly matters. With k = 25 the variance is (4/25) × (975/999) = 0.1562, a standard deviation of 0.3952. Going from 10 to 25 samples, 2.5 times the work, divides the standard deviation by about 1.6, the square root of 2.5."
                    "\n\n"
                    "A node with 8 neighbours behaves differently: with k = 10 all of them are used and its mean is exact. The sampling noise falls on the hubs, which are often the nodes that matter most."
                    "\n\n"
                    "Now the cost. A mini-batch of B = 256 targets with k_1 = 25 and k_2 = 10 needs at most 256 × (1 + 25 + 250) = 70,656 nodes in its computation graph. Without sampling, in a graph where every node has 50 neighbours, the two-hop neighbourhoods of the batch could need up to 256 × (1 + 50 + 2,500) = 653,056 nodes, more than nine times as many; and in a graph with hubs that have a million neighbours there would be no useful bound at all."
                ),
            },
            "code": {
                "title": "Sampled neighbour means: variance and cost",
                "source": _CODE_SAGE,
                "explanation": (
                    "For a node with 40 neighbours whose feature has a population variance of 0.6788, the simulated variance of the sampled mean follows (σ²/k)(d − k)/(d − 1): 0.32985 against 0.33069 for k = 2, 0.05148 against 0.05221 for k = 10, and 0.00000 for k = 40, where the sample is the whole neighbourhood. A two-layer computation graph for a batch of 512 targets needs at most 56,832 nodes with 10 then 10 samples, and 141,312 with 25 then 10."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, train GraphSAGE with k = 1, 2 and 10 on three seeds each, and report the held-out accuracy with all neighbours and the spread over ten sampled draws.",
                "Extend the code above to a node with d = 8 neighbours and compare the simulated variance of the sampled mean for k = 1 to 8 with the formula, with and without the finite-population correction.",
                "Write the backward pass of the concatenated form h′ = σ(W[h_u ‖ h_N(u)]) and show that it matches sage_layer_backward in Step 8 of the build once W is split into W_self and W_neigh.",
                "A model will score accounts the moment they are created. Describe the inductive split, the edges allowed in each account's neighbourhood at prediction time, and how you would report the sampling variance.",
            ],
            "build_step": 8,
        },
        # ── 7 ────────────────────────────────────────────────────────────────
        {
            "title": "Graph attention networks",
            "definition": "Weighting each neighbour by a learned score computed from the pair's features and normalised with a softmax over the neighbourhood, so informative neighbours count more than others.",
            "application": "Multi-head attention stabilises training and helps when neighbour importance varies, such as interaction graphs with noisy or adversarial edges.",
            "pitfall": "Reading attention weights as explanations: they show what the layer weighted, not causal importance, and on many graphs they are close to uniform.",
            "objectives": [
                "Compute the attention coefficients of a graph attention layer for one node by hand, from the LeakyReLU scores through the softmax over its neighbourhood.",
                "Implement masked attention for a whole graph, as gat_attention does in Exercise 1 of the build, with the numerically stable softmax of Step 4.",
                "Explain why the original attention score ranks a fixed set of neighbours in the same order for every query node, and what multiple heads change.",
            ],
            "sections": [
                {
                    "title": "The attention layer",
                    "body": (
                        "A graph attention layer (Veličković et al., 2017) replaces the fixed coefficients of a GCN by learned ones. Every node's features are first transformed by a shared matrix, z_u = W h_u. For each neighbour v of u, and for u itself, a score is computed from the two transformed vectors with a learned vector a and a LeakyReLU, and the scores are normalised over u's neighbourhood:"
                        "\n\n"
                        "    e_uv = LeakyReLU(aᵀ [z_u ‖ z_v])"
                        "\n"
                        "    α_uv = exp(e_uv) / Σ_(w ∈ N(u) ∪ {u}) exp(e_uw)"
                        "\n"
                        "    h′_u = σ(Σ_(v ∈ N(u) ∪ {u}) α_uv z_v)"
                        "\n\n"
                        "The softmax runs over a masked set: u's neighbours and u itself, not the whole graph. In matrix form the scores of non-neighbours are set to −∞ before a row-wise softmax, which is the stable softmax of Step 4 of the build applied to each row's neighbourhood; Exercise 1 of the build implements it as gat_attention."
                        "\n\n"
                        "The coefficients of each row sum to 1, so the layer computes a weighted mean, like GraphSAGE's mean aggregator but with weights that depend on the features of both endpoints. With a = 0 every score is equal, and the layer reduces to the plain mean over N(u) ∪ {u}. The original model used a LeakyReLU with a negative slope of 0.2."
                    ),
                },
                {
                    "title": "Several heads",
                    "body": (
                        "One attention distribution per node is a lot to learn from a few labels, and GAT therefore runs K independent heads, each with its own W^(k) and a^(k). In hidden layers the outputs of the heads are concatenated, so a layer with K heads of F features produces KF features:"
                        "\n\n"
                        "    h′_u = ‖_(k=1..K) σ(Σ_v α_uv^(k) W^(k) h_v)"
                        "\n\n"
                        "In the output layer the heads are averaged instead, before the final softmax. Heads play the role that several filters play in a convolutional network: each can attend to a different aspect of the neighbours, and the average of several heads' coefficients is a smoother weighting than any one of them."
                        "\n\n"
                        "The cost grows linearly with K. Each head computes one score per edge, so a layer takes time proportional to the number of edges times K, and the coefficients need one number per edge per head in memory, which is the binding constraint on large graphs. Like GraphSAGE, the layer uses only local computations with shared weights, so it applies inductively to new nodes and new graphs. On graphs whose neighbours really differ in relevance, for example interaction graphs with noisy or adversarial edges, the learned weights let a node discount the misleading ones, which a fixed average cannot do."
                    ),
                },
                {
                    "title": "What the scoring function can express",
                    "body": (
                        "Split a into the half that multiplies z_u and the half that multiplies z_v. The score becomes e_uv = LeakyReLU(s_u + t_v), with s_u = a_srcᵀ z_u and t_v = a_dstᵀ z_v. Because LeakyReLU is increasing, for a fixed query node u the order of the scores over its candidate neighbours v is the order of t_v alone. Whatever the query, the candidate with the largest t_v gets the largest weight among the candidates the queries share. The weights themselves differ between queries, because s_u moves the scores across the kink of the LeakyReLU, but the ranking does not."
                        "\n\n"
                        "The code below shows this with random parameters: two query nodes give different weights to the same four candidates, 0.373 and 0.68 to the top one, but rank them in the same order, and all six possible query nodes rank the same candidate first. This attention is static: it can learn that some neighbours are generally important, but not that a neighbour matters to one node and not to another."
                        "\n\n"
                        "Moving the nonlinearity inside the score, so that a is applied after a LeakyReLU of a joint transformation of both endpoints, removes this restriction at little extra cost. Whether the restriction matters depends on the task; when it does, the symptom is an attention layer that performs no better than a mean."
                    ),
                },
                {
                    "title": "Reading attention weights",
                    "body": (
                        "Attention weights are tempting explanations: a neighbour with α = 0.6 seems to matter more than one with α = 0.1. Three cautions apply."
                        "\n\n"
                        "- A weight describes one step of one head of one layer. A node's prediction also depends on the other layers and heads, on the transformed values z_v and on the nonlinearities, so a large α on a neighbour whose z_v is small can matter less than a small α on one whose z_v is large."
                        "\n"
                        "- A weight is not causal. To learn what a neighbour contributes, remove it, or its edge, and measure the change in the prediction; attention does not replace that intervention."
                        "\n"
                        "- Weights are often close to uniform. On many graphs the learned coefficients stay near the plain mean, 1/(d_u + 1) for each member of the neighbourhood, and the layer behaves much like GraphSAGE's mean aggregator. Compare them with uniform weights before reading anything into them, for example by reporting the entropy of each node's attention distribution next to ln(d_u + 1), the entropy of uniform attention."
                        "\n\n"
                        "Attention earns its keep where neighbours really differ in relevance, and the honest test is the same as for any model: compare it with a GCN and with GraphSAGE on the same split, with the settings of each chosen on the same validation data."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: four attention weights",
                "body": (
                    "Node u has three neighbours, v_1, v_2 and v_3. The raw scores aᵀ[z_u ‖ z_v] for u itself and its three neighbours are 1.2, −0.5, 0.3 and 2.0."
                    "\n\n"
                    "1. The LeakyReLU, with slope 0.2, keeps the positive scores and multiplies the negative one by 0.2: 1.2, −0.1, 0.3 and 2.0."
                    "\n"
                    "2. Exponentiate: 3.320, 0.905, 1.350 and 7.389, which sum to 12.964."
                    "\n"
                    "3. Divide by the sum: α = 0.256 for u itself, 0.070 for v_1, 0.104 for v_2 and 0.570 for v_3."
                    "\n\n"
                    "The weights sum to 1, and v_3 receives more than half of the total, where a plain mean over the neighbourhood would give each of the four 0.25. A second head with the raw scores 0.4, 0.9, −1.0 and 0.6 gives α = 0.226, 0.373, 0.124 and 0.276: it favours v_1 instead. Averaging the two heads gives 0.241, 0.221, 0.114 and 0.423, still uneven but less extreme than either head alone."
                    "\n\n"
                    "Before reading v_3's 0.570 as 'v_3 explains u's prediction', remember that it is one head of one layer, and that it says nothing about what would happen to u's prediction if the edge to v_3 were removed."
                ),
            },
            "code": {
                "title": "Attention ranks shared neighbours the same way for every query",
                "source": _CODE_GAT,
                "explanation": (
                    "With random parameters, query node 0 gives the four shared candidates the weights 0.217, 0.159, 0.251 and 0.373, and query node 1 gives them 0.11, 0.081, 0.128 and 0.68: different weights, but the same ranking, 5, 4, 2, 3. Every one of the six query nodes ranks candidate 5 first. Because the LeakyReLU is increasing, the order of the scores s_u + t_v over the candidates v depends on t_v alone. With a = 0 every weight would be 0.25."
                ),
            },
            "practice": [
                "Complete Exercise 1 of the build notebook, gat_attention, and verify that with a = 0 its coefficients equal (A + I) divided by its row sums.",
                "For the code above, either find parameters for which two query nodes rank the shared candidates differently, or prove from the monotonicity of the LeakyReLU that none exist.",
                "Compute the entropy of each row of gat_attention on the build's graph with random parameters and compare it with ln(d_u + 1). How would you present the same comparison for a trained model?",
                "Design an experiment that tests whether a neighbour with a high attention weight is causally important for a node's prediction.",
            ],
            "build_step": 4,
        },
        # ── 8 ────────────────────────────────────────────────────────────────
        {
            "title": "Expressive power and the Weisfeiler-Lehman test",
            "definition": "The bound that standard message passing can distinguish two graphs no better than iterative colour refinement does, reached only when the aggregation is injective, as with sum aggregation.",
            "application": "It explains why mean and max aggregators lose neighbour counts, and motivates higher-order models and positional or structural encodings for tasks that depend on cycles or distances.",
            "pitfall": "Expecting a deeper or wider network to learn any graph property: regular graphs whose nodes all have equal degree look identical to standard message passing.",
            "objectives": [
                "Run Weisfeiler-Lehman colour refinement by hand on a small graph and state when it stops.",
                "Explain why a message-passing network can distinguish no more graphs than colour refinement, and why sum aggregation can reach that bound while mean and max cannot.",
                "Identify graph properties, such as triangle counts in regular graphs, that standard message passing cannot detect, and name encodings that restore them.",
            ],
            "sections": [
                {
                    "title": "Colour refinement",
                    "body": (
                        "The one-dimensional Weisfeiler-Lehman (WL) test refines node colours until they stop changing:"
                        "\n\n"
                        "1. Give every node the same colour, or a colour that encodes its features."
                        "\n"
                        "2. Give each node a new colour determined by the pair (its colour, the multiset of its neighbours' colours), through an injective relabelling such as a dictionary from pairs to new integers."
                        "\n"
                        "3. Repeat until the partition of the nodes into colour classes stops changing, which happens after at most n rounds."
                        "\n\n"
                        "To compare two graphs, refine both with a shared dictionary and compare their histograms of colours. Different histograms prove that the graphs are not isomorphic. Equal histograms prove nothing: the test separates the vast majority of graphs, but it fails on some highly symmetric ones, regular graphs above all."
                        "\n\n"
                        "On the path 0 – 1 – 2 – 3 all four nodes start with the same colour. After one round the two ends, with one neighbour each, get one colour and the two middle nodes, with two neighbours each, another. A second round changes nothing, so the partition is stable. It is also correct: the path's mirror symmetry maps node 0 to node 3 and node 1 to node 2, so no method could separate those pairs. Exercise 2 of the lab notebook implements the refinement as wl_histogram."
                    ),
                },
                {
                    "title": "Why message passing is bounded by colour refinement",
                    "body": (
                        "A message-passing layer computes each node's new state from its old state and the multiset of its neighbours' states, which is exactly the information that WL uses to compute a new colour. An induction over the layers follows: if two nodes have the same WL colour after k rounds, they have identical states after k layers of any message-passing network that starts from the same input features, because at every step they receive identical inputs. So if WL cannot tell two graphs apart, no such network can, whatever its depth, width or weights; a graph-level readout sees only the multiset of node states, which matches the colour histogram."
                        "\n\n"
                        "Reaching the bound needs more: every step must be injective, mapping different (state, multiset) pairs to different states. Xu et al. (2018) showed that sum aggregation followed by a multilayer perceptron can achieve this on countable feature spaces, and built the Graph Isomorphism Network on it:"
                        "\n\n"
                        "    h′_u = MLP((1 + ε) h_u + Σ_(v ∈ N(u)) h_v)"
                        "\n\n"
                        "with ε a learned or fixed scalar. Mean and max aggregation are not injective on multisets, so networks built on them are strictly weaker than WL."
                    ),
                },
                {
                    "title": "What sum, mean and max forget",
                    "body": (
                        "Represent each neighbour by a one-hot vector of its colour. Then:"
                        "\n\n"
                        "- the sum counts each colour, so it identifies the multiset exactly;"
                        "\n"
                        "- the mean gives the proportions of the colours, so it cannot tell {red, blue} from {red, red, blue, blue};"
                        "\n"
                        "- the max reports which colours occur, so it cannot tell {red, blue} from {red, red, blue} either."
                        "\n\n"
                        "With scalar features the failures are easy to construct, as the code below shows: {1, 2} and {1, 1, 2, 2} have the same mean, 1.50, and the same maximum, 2.0, but sums of 3.0 and 6.0, while {1, 3} and {2, 2} share the sum 4.0 and the mean 2.00 and differ only in their maxima."
                        "\n\n"
                        "Which loss matters depends on the task. The mean suits tasks where proportions matter and degrees are noise, such as the share of a user's contacts who like a topic. The sum suits tasks where counts matter, such as how many new accounts share a device with a given account. The max suits tasks where a single salient neighbour decides, such as whether any neighbour is a known fraudster. GraphSAGE-mean, which Step 8 of the build implements, inherits the mean's blind spot: a node with two neighbours of one kind and a node with twenty of the same kind receive identical aggregates."
                    ),
                },
                {
                    "title": "Beyond the bound",
                    "body": (
                        "The bound bites on symmetric graphs. In a regular graph every node has the same degree, so refinement stops after its first round with a single colour class, and every message-passing network without distinguishing input features gives all the nodes the same representation. The triangular prism and the complete bipartite graph K3,3 are both 3-regular on six nodes; the prism contains 2 triangles and K3,3 none, yet the code below finds a single colour class of 6 nodes in each. No depth or width helps, because the information is not in what the network receives."
                        "\n\n"
                        "Three families of remedies add that information:"
                        "\n\n"
                        "- Structural encodings append counts of local substructures, such as the triangles or short cycles through each node, to the input features. Triangle counts alone separate the two graphs above."
                        "\n"
                        "- Positional encodings append each node's coordinates in a few Laplacian eigenvectors, or its random-walk return probabilities, so that nodes can tell where they are. Eigenvectors carry the sign and rotation ambiguity met in the Laplacian lesson, which the model must be made robust to."
                        "\n"
                        "- Higher-order models pass messages between pairs or tuples of nodes, mirroring the higher-dimensional WL tests, which colour tuples instead of nodes and are strictly more powerful, at a cost that grows as n^k for tuples of size k."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: refining colours and aggregating multisets",
                "body": (
                    "Run colour refinement on the path 0 – 1 – 2 – 3, with every node starting as colour A."
                    "\n\n"
                    "1. Round 1: nodes 0 and 3 see the pair (A, {A}); nodes 1 and 2 see (A, {A, A}). The two different pairs give two new colours, B for the ends and C for the middle."
                    "\n"
                    "2. Round 2: nodes 0 and 3 see (B, {C}); nodes 1 and 2 see (C, {B, C}). There are still exactly two distinct pairs, splitting the nodes the same way, so the partition {0, 3}, {1, 2} is stable and refinement stops."
                    "\n\n"
                    "A message-passing network on this path, starting from equal features, can at best give the two ends one representation and the two middle nodes another, which is right, since the path's symmetry swaps 0 with 3 and 1 with 2."
                    "\n\n"
                    "Now give node u two neighbours, one red and one blue, and node v four neighbours, two red and two blue, with red = (1, 0) and blue = (0, 1). Sum aggregation gives u the vector (1, 1) and v the vector (2, 2): different. Mean aggregation gives both (0.5, 0.5), and max aggregation gives both (1, 1): identical. A network built on the mean or the max treats u and v alike in every layer, while one built on the sum, followed by an injective update, can tell them apart."
                ),
            },
            "code": {
                "title": "Sum, mean and max on multisets, and two graphs refinement cannot separate",
                "source": _CODE_WL,
                "explanation": (
                    "The multisets {1, 2} and {1, 1, 2, 2} share the mean 1.50 and the maximum 2.0; only their sums, 3.0 and 6.0, differ. The multisets {1, 3} and {2, 2} share the sum 4.0 and the mean 2.00; only their maxima, 3.0 and 2.0, differ. The triangular prism and K3,3 both have six nodes of degree 3, so colour refinement leaves a single class of 6 nodes in each, although the prism has 2 triangles and K3,3 has 0."
                ),
            },
            "practice": [
                "Complete Exercise 2 of the lab notebook, wl_histogram, and use it to check that the triangular prism and K3,3 from the code above get identical colour histograms.",
                "Using sage_layer_forward from Step 8 of the build with all neighbours, give two nodes the neighbourhoods {red, blue} and {red, red, blue, blue} and confirm that their outputs are identical; then replace the mean by a sum and show that they differ.",
                "Give each node of the prism and of K3,3 its number of triangles as its initial colour, refine both graphs with one shared dictionary of colours, and compare the histograms of colours rather than only the class sizes. After how many rounds do the two graphs differ, and why?",
                "Name a node-level task in which the mean aggregator's loss of counts is harmless, and one in which it is fatal.",
            ],
            "build_step": 8,
        },
        # ── 9 ────────────────────────────────────────────────────────────────
        {
            "title": "Link prediction",
            "definition": "Scoring node pairs for missing or future edges, from neighbourhood heuristics such as common neighbours and Adamic-Adar to decoders over learned embeddings such as a dot product or an MLP.",
            "application": "Recommendation on bipartite user-item graphs and knowledge-base completion are link prediction; evaluate with held-out edges against sampled non-edges using AUC, Hits@k or MRR.",
            "pitfall": "Negatives sampled uniformly are trivially far apart and inflate AUC; also evaluate against hard negatives that share neighbours with the source node.",
            "objectives": [
                "Compute common-neighbour, Jaccard and Adamic-Adar scores for a node pair, and explain why Adamic-Adar down-weights shared hubs.",
                "Implement a cosine decoder and the ROC AUC from scratch, as edge_scores and roc_auc do in Step 9 of the build, and compute MRR and Hits@k from ranks.",
                "Design a leakage-free link-prediction evaluation with random and hard negatives, and interpret its scores against a ceiling where one exists.",
            ],
            "sections": [
                {
                    "title": "Heuristics from shared neighbours",
                    "body": (
                        "The oldest link predictors score a pair (u, v) from the neighbourhoods N(u) and N(v), with no learning at all:"
                        "\n\n"
                        "    CN(u, v) = |N(u) ∩ N(v)|"
                        "\n"
                        "    Jaccard(u, v) = |N(u) ∩ N(v)| / |N(u) ∪ N(v)|"
                        "\n"
                        "    AA(u, v) = Σ_(w ∈ N(u) ∩ N(v)) 1 / log d_w"
                        "\n\n"
                        "Common neighbours counts shared friends. Jaccard divides by the size of the combined neighbourhood, so that two very active nodes are not favoured merely for their activity. Adamic-Adar weights each shared neighbour w by 1/log d_w, so that a shared neighbour with few links, which is evidence of a real connection, counts for more than a shared hub that links to everybody. All three are computed for every pair at once from matrix products: A² holds the common-neighbour counts."
                        "\n\n"
                        "These heuristics are strong baselines on social and collaboration graphs, where triangles close: friends of friends become friends. They fail where edges do not close triangles. In the stochastic block model of Step 9 of the build, only 28 of the 189 held-out edges have a common neighbour in the training graph, and common neighbours reaches an AUC of 0.523 against random non-edges, barely above chance."
                    ),
                },
                {
                    "title": "Learned decoders",
                    "body": (
                        "Learned link predictors split the work into an encoder, which computes an embedding z_u for every node, and a decoder, which scores a pair from two embeddings. Common decoders:"
                        "\n\n"
                        "- the dot product z_uᵀ z_v, or the cosine, which normalises away the lengths; both are symmetric, as undirected edges are;"
                        "\n"
                        "- a bilinear form z_uᵀ R z_v with a learned matrix R, which can represent directed relations when R is not symmetric;"
                        "\n"
                        "- an MLP applied to a combination of the two vectors, such as their element-wise product or their concatenation, the most flexible decoder and the slowest to apply to all pairs."
                        "\n\n"
                        "The encoder can be a walk-based embedding, a GCN or a GraphSAGE model. It can be trained for link prediction directly, with a binary cross-entropy on observed edges against sampled non-edges, or borrowed from another task. Step 9 of the build does the second: it takes the hidden layer of a GCN trained to classify nodes, scores pairs by cosine similarity, and reaches an AUC of 0.633 against random non-edges. Training the encoder for the link objective itself, on the graph without the test edges, is the natural next step, and the decoder must then be cheap enough to score every candidate pair the application needs."
                    ),
                },
                {
                    "title": "Evaluation protocols",
                    "body": (
                        "A link-prediction score means little without its protocol, and four choices define it."
                        "\n\n"
                        "1. The split. Hold out a fraction of the edges, often 10%, as positive test pairs, and possibly another fraction for validation, and remove them from the graph before computing any embedding, heuristic or feature. For future links, split by time instead: train on the edges that existed up to a date and test on those that appeared after it."
                        "\n"
                        "2. The negatives: pairs that are not edges, sampled uniformly or chosen to be hard, such as pairs two hops apart or pairs that share a neighbour."
                        "\n"
                        "3. The metric. The ROC AUC is the probability that a random positive outscores a random negative, counting ties as one half. Ranking metrics place each test edge's target among candidate targets for its source and record its rank r: Hits@k is the fraction of test edges with r ≤ k, and the mean reciprocal rank, MRR, is the mean of 1/r."
                        "\n"
                        "4. The candidates for ranking: all the nodes the source is not linked to, or a sample of them."
                        "\n\n"
                        "Ranking metrics suit recommendation and knowledge-base completion, where a system shows only its top few candidates, and they are much harsher than the AUC. In the code below, Adamic-Adar has an AUC of 0.650 against random negatives but an MRR of 0.061 and a Hits@10 of 0.150 when each test edge is ranked against every node its source is not linked to."
                    ),
                },
                {
                    "title": "Negatives, leakage and ceilings",
                    "body": (
                        "Uniformly sampled negatives are easy: in a sparse graph almost every random pair is far apart and has nothing in common, so any score that rewards closeness separates them. Hard negatives remove that crutch. In Step 9 of the build, where the hard negatives are pairs two hops apart, the GCN embeddings drop from an AUC of 0.633 against random negatives to 0.505, chance, and common neighbours falls to 0.072, worse than chance, because every two-hop negative has a common neighbour by construction while most test edges have none."
                        "\n\n"
                        "Leakage is the other trap. The same kind of GCN, trained and propagated with the test edges still in the graph, scores 0.770 against random negatives, above a same-community oracle that knows every node's true label and scores 0.730. In a stochastic block model the edges are independent once the communities are known, so against random negatives no honest scorer can be expected to beat that oracle: the excess comes from the held-out edges themselves. Against two-hop negatives, chosen by a graph statistic, the argument fails and the oracle is no ceiling; there the evidence is the same model's jump from 0.505 to 0.668."
                        "\n\n"
                        "Exact ceilings exist only for simulated data, but the habit transfers. Work out the best score that the information available at prediction time could support, for instance with a strong heuristic that uses all of it, and treat results far above it as a bug until proven otherwise."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: three scores and two metrics",
                "body": (
                    "Nodes u and v have degrees 4 and 6 and share three neighbours, w_1, w_2 and w_3, whose degrees are 2, 5 and 50."
                    "\n\n"
                    "- Common neighbours: 3."
                    "\n"
                    "- Jaccard: the union of the two neighbourhoods has 4 + 6 − 3 = 7 nodes, so the score is 3/7 = 0.429."
                    "\n"
                    "- Adamic-Adar: 1/ln 2 + 1/ln 5 + 1/ln 50 = 1.443 + 0.621 + 0.256 = 2.320. The shared neighbour of degree 2 contributes more than five times as much as the hub of degree 50, which links to so many nodes that sharing it says little."
                    "\n\n"
                    "Now the ranking metrics. Four test edges are each ranked against their source's candidates, and their true targets come out at ranks 1, 3, 10 and 50. The reciprocals are 1, 0.3333, 0.1 and 0.02, so the MRR is 1.4533/4 = 0.3633. Hits@10 counts the ranks of at most 10, three of the four, so it is 0.75."
                    "\n\n"
                    "The two metrics weigh errors differently. Moving the last target from rank 50 to rank 11 would leave Hits@10 at 0.75 and raise the MRR only to 0.3811, while moving the second target from rank 3 to rank 1 would raise the MRR to 0.53. The MRR rewards getting the best answers to the very top; Hits@k rewards getting many answers past one threshold."
                ),
            },
            "code": {
                "title": "Heuristic scores under three protocols",
                "source": _CODE_LINKS,
                "explanation": (
                    "On a 200-node graph with 60 held-out edges, common neighbours and Adamic-Adar both reach an AUC of 0.650 against random non-edges. Against non-edges that share a neighbour with the source they fall to 0.241 and 0.237, far below chance. Ranked against every node its source is not linked to, the true target gets an MRR of only 0.062 with common neighbours and 0.061 with Adamic-Adar, and lands in the top 10 for 0.133 and 0.150 of the test edges."
                ),
            },
            "practice": [
                "In Step 9 of the build notebook, add the Jaccard score to the table of scorers and compare its AUCs against random and two-hop negatives with those of common neighbours.",
                "Complete Exercise 1 of the lab notebook, adamic_adar_scores, and explain why its AUC against two-hop negatives is below 0.5.",
                "Compute the MRR and Hits@10 of the GCN embeddings in Step 9 of the build by ranking each test edge's target against every node its source is not linked to in the training graph.",
                "For a recommender that shows five items, choose between the AUC, Hits@5 and the MRR as the headline metric, and justify the choice.",
            ],
            "build_step": 9,
        },
        # ── 10 ───────────────────────────────────────────────────────────────
        {
            "title": "Heterogeneous and relational graphs",
            "definition": "Graphs with several node and edge types, such as users, devices and merchants, modelled with relation-specific transformations or with aggregation along typed paths.",
            "application": "Relational graph convolutions with basis decomposition keep parameters manageable when there are many edge types, as in fraud, e-commerce and biomedical graphs.",
            "pitfall": "Flattening every type into one homogeneous graph discards the meaning that separates, for example, a shared device from a shared purchase.",
            "objectives": [
                "Write down the schema of a heterogeneous graph: its node types, its relation types and the meta-paths that connect them.",
                "Implement a relational layer with one weight matrix per relation, as relational_layer_forward does in Exercise 3 of the build, and show that with one relation it reduces to the GraphSAGE layer.",
                "Compute the parameter counts of a relational layer with and without a basis decomposition, and explain when sharing bases pays off.",
            ],
            "sections": [
                {
                    "title": "Types, schemas and meta-paths",
                    "body": (
                        "A heterogeneous graph has a set of node types and a set of relation types, each relation joining a source type to a target type. A fraud graph might have users, devices, cards and merchants, with relations such as user logs in from device, user owns card and card pays merchant. The schema, the graph of types and relations, is the first thing to write down: it says which messages can flow, and which features each type of node carries."
                        "\n\n"
                        "Different node types usually have different features, of different sizes: a user has an age and an account history, a merchant a category and a location. Models therefore begin with a type-specific projection that maps each type's features to a common width. Relations can also be directed: a card paying a merchant is not a merchant paying a card. Many models add an inverse relation for each relation, so that messages travel both ways, with different weights in each direction."
                        "\n\n"
                        "A meta-path is a sequence of relation types, such as user → device → user. It defines a derived relation, here two users who logged in from the same device, and some heterogeneous methods aggregate along chosen meta-paths instead of single edges. The type of the connecting node changes the meaning: many accounts behind one device can point to a single operator, while many customers of one supermarket point to nothing at all."
                    ),
                },
                {
                    "title": "Relational graph convolutions",
                    "body": (
                        "The relational graph convolutional network (R-GCN) of Schlichtkrull et al. (2017) gives every relation its own weight matrix and normalises over each relation's neighbours separately:"
                        "\n\n"
                        "    h′_u = σ(W_0 h_u + Σ_(r ∈ R) Σ_(v ∈ N_r(u)) (1/c_(u,r)) W_r h_v)"
                        "\n\n"
                        "where N_r(u) is the set of u's neighbours under relation r, c_(u,r) a normalisation constant such as |N_r(u)|, W_r the weights of relation r and W_0 a self-connection. With c_(u,r) = |N_r(u)| the inner sum is the mean over u's r-neighbours, and the layer in matrix form is"
                        "\n\n"
                        "    H′ = σ(H W_0 + Σ_r (D_r^(−1) A_r H) W_r)"
                        "\n\n"
                        "that is, one aggregation of the kind built in Step 3 of the build for every relation, all sharing the input H and summed. With a single relation it is exactly the GraphSAGE-mean layer with all neighbours, which Exercise 3 of the build verifies. Node types enter through the features and the type-specific projections; relation types enter through the separate W_r, so a message arriving through a shared device and a message arriving through a payment are transformed differently before they are added. A node with no neighbours under some relation simply receives nothing from it."
                    ),
                },
                {
                    "title": "Keeping the parameters manageable",
                    "body": (
                        "One d × d matrix per relation is affordable for a handful of relations but not for a knowledge graph with hundreds of them, most of which have few edges: the rare relations would be fitted from almost no data. The basis decomposition of R-GCN writes every relation's matrix as a combination of B shared bases,"
                        "\n\n"
                        "    W_r = Σ_(b=1..B) a_rb V_b"
                        "\n\n"
                        "so a layer has B·d² shared numbers plus R·B coefficients instead of R·d². The code below counts both for d = 64 and B = 4: 81,920 separate weights against 16,464 with bases for 20 relations, and 819,200 against 17,184 for 200. For just 2 relations the bases cost more, 16,392 against 8,192: sharing pays off only when relations outnumber bases. Rare relations gain most, because their matrices borrow strength from bases shaped by the common ones."
                        "\n\n"
                        "The same paper also proposed a block-diagonal decomposition, which makes each W_r block-diagonal with small dense blocks, giving up interactions between feature groups in exchange for fewer parameters. Either way, the number of bases or blocks is a hyperparameter, to be chosen on validation data like any other."
                    ),
                },
                {
                    "title": "What flattening loses",
                    "body": (
                        "The simplest way to use a heterogeneous graph is to ignore its types: one adjacency matrix, one weight matrix, a homogeneous model. The code below shows what that discards. Node 0 shares a device with node 1 and paid node 2; node 3 paid both nodes 1 and 2. In the flattened graph both nodes have the neighbours 1 and 2, so their neighbour means are identical, (0.5, 1.0). Kept apart by relation, node 0 has a device mean of (0, 1) and a payment mean of (1, 1), while node 3 has no device neighbours and a payment mean of (0.5, 1). The relational layer can see that node 0 shares a device; the flattened one cannot."
                        "\n\n"
                        "Two cheaper compromises sit between the extremes: give the edge type to the message function as an edge feature, or add type indicators to the node features. Both keep a single weight matrix, so they suit graphs with few types whose effects are similar."
                        "\n\n"
                        "Measure what each type contributes with an ablation: remove one relation at a time, retrain, and compare validation results. A relation whose removal changes nothing either carries no signal for the task or repeats another relation; a relation whose removal helps may be noise, or may carry information that will not exist at prediction time."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: counting the parameters of a relational layer",
                "body": (
                    "A biomedical graph has 20 relation types, such as drug targets protein and protein interacts with protein, and the model uses 128 features per node."
                    "\n\n"
                    "- One matrix per relation: each W_r has 128 × 128 = 16,384 numbers, so the relations need 20 × 16,384 = 327,680, plus 16,384 for the self-connection W_0."
                    "\n"
                    "- A basis decomposition with B = 5: the bases need 5 × 16,384 = 81,920 numbers and the coefficients 20 × 5 = 100, a total of 82,020, plus the same 16,384 for W_0."
                    "\n\n"
                    "The bases cut the relation parameters by a factor of about 4.0, and the saving grows with the number of relations: with 200 relations, separate matrices would need 3,276,800 numbers and the bases 82,920."
                    "\n\n"
                    "Suppose one relation has only 30 edges. With a matrix of its own, 16,384 parameters would be fitted from 30 examples, a recipe for overfitting. With the bases it has just 5 coefficients of its own, and its matrix is otherwise assembled from bases that the frequent relations have already shaped."
                    "\n\n"
                    "A meta-path adds no parameters at all: drug → protein → drug is a derived relation, computed as the product of two adjacency matrices, which can then be given a weight matrix of its own like any other relation."
                ),
            },
            "code": {
                "title": "Flattened versus per-relation neighbour means, and the cost of relations",
                "source": _CODE_HETERO,
                "explanation": (
                    "Flattened into one edge type, nodes 0 and 3 both average neighbours 1 and 2 and get the same vector, (0.5, 1.0). Kept apart by relation, node 0 has a device mean of (0, 1) and a payment mean of (1, 1), while node 3 has no device neighbours, (0, 0), and a payment mean of (0.5, 1): the shared device is visible again. With 64 × 64 weights and 4 bases, 20 relations need 81,920 separate weights or 16,464 shared ones, 200 relations need 819,200 or 17,184, and 2 relations 8,192 or 16,392."
                ),
            },
            "practice": [
                "Complete Exercise 3 of the build notebook, relational_layer_forward, and check that with one relation it matches sage_layer_forward with all neighbours and a zero bias.",
                "Draw the schema of a marketplace graph with users, sellers, items and reviews, and list three meta-paths you would use to detect fake reviews.",
                "Extend the code above with a two-basis decomposition, W_r = a_r1 V_1 + a_r2 V_2, apply it to the two relations, and count the parameters for 2, 20 and 200 relations with d = 64.",
                "Plan the ablation for a fraud graph with four relation types: what you retrain, what you measure, and how you would interpret a relation whose removal improves the validation results.",
            ],
            "build_step": 3,
        },
        # ── 11 ───────────────────────────────────────────────────────────────
        {
            "title": "Knowledge graph embeddings",
            "definition": "Vectors for entities and relations trained so that true (head, relation, tail) triples score highly, for example translation h + r ≈ t, or rotation of h by r in complex space.",
            "application": "They complete missing facts and supply features for search and question answering; evaluate with filtered MRR and Hits@k so other true triples are not counted as errors.",
            "pitfall": "Translation-based scores cannot represent symmetric or one-to-many relations well; choose a scoring function whose algebra matches the relation patterns in the data.",
            "objectives": [
                "Score triples with TransE and RotatE, and explain from the algebra of each score which relation patterns it can and cannot represent.",
                "Explain how embeddings are trained with a margin or logistic loss against corrupted triples, and the role of the negatives.",
                "Compute raw and filtered ranks, MRR and Hits@k for test triples, and relate the protocol to the link-prediction evaluation of Step 9 of the build.",
            ],
            "sections": [
                {
                    "title": "Triples and scoring functions",
                    "body": (
                        "A knowledge graph stores facts as triples (head, relation, tail), such as (aspirin, treats, headache). A knowledge graph embedding gives every entity a vector and every relation a vector or a matrix, and defines a score f(h, r, t) that should be high for true triples and low for false ones. Completing the graph means scoring candidate triples (h, r, ?) or (?, r, t) and ranking the candidates."
                        "\n\n"
                        "Two families of scores dominate. Distance-based scores treat a relation as a geometric operation on the head and measure how far the result lands from the tail:"
                        "\n\n"
                        "    TransE:  f(h, r, t) = −‖h + r − t‖"
                        "\n"
                        "    RotatE:  f(h, r, t) = −‖h ∘ r − t‖,   h, r, t ∈ ℂ^d,  |r_i| = 1"
                        "\n\n"
                        "where ∘ is the element-wise product, so RotatE rotates each complex coordinate of the head by the angle of r_i. Semantic-matching scores instead compare head and tail through a product, such as the bilinear form hᵀ diag(r) t, which is symmetric in h and t."
                        "\n\n"
                        "The algebra of the score decides which kinds of relation the model can represent at all, before any training. Knowledge graph completion is link prediction on a graph with many relation types, and the same questions of negatives, leakage and metrics arise as in Step 9 of the build."
                    ),
                },
                {
                    "title": "Relation patterns and the algebra of a score",
                    "body": (
                        "Relations follow patterns, and a scoring function either can or cannot express each of them."
                        "\n\n"
                        "- Symmetry, r(x, y) ⇒ r(y, x), as in 'married to'. TransE needs h + r = t and t + r = h, which forces r = 0 and h = t. RotatE can use a rotation by π, r_i = −1, which is its own inverse."
                        "\n"
                        "- Antisymmetry, as in 'parent of'. TransE handles it with any non-zero r; a symmetric bilinear score cannot."
                        "\n"
                        "- Inversion, r_2(x, y) ⇔ r_1(y, x), as in 'parent of' and 'child of'. TransE uses r_2 = −r_1, and RotatE the conjugate rotation."
                        "\n"
                        "- Composition, r_3 equal to r_1 followed by r_2. TransE uses r_3 = r_1 + r_2, and RotatE multiplies the rotations."
                        "\n\n"
                        "RotatE was proposed because rotations in the complex plane express all four patterns. What neither model expresses is a one-to-many relation, such as 'has child' for a parent with three children: h + r, or h ∘ r, is a single point, so at most one tail can sit exactly on it, and training must accept errors for the others. The code below shows TransE failing on the reverse of a symmetric fact while RotatE fits it exactly, and RotatE unable to fit a second tail for the same head and relation."
                    ),
                },
                {
                    "title": "Training against corrupted triples",
                    "body": (
                        "A knowledge graph lists only true facts, so negatives are made by corruption: the head or the tail of a true triple is replaced by a random entity. The model is trained to score every true triple above its corruptions, either with a margin loss"
                        "\n\n"
                        "    L = Σ max(0, γ + d(h, r, t) − d(h′, r, t′))"
                        "\n\n"
                        "where d is the distance, the negative of the score, γ > 0 a margin and (h′, r, t′) a corrupted triple, or with a logistic loss on positives and negatives. RotatE also weights its sampled negatives by how plausible the current model finds them, so that training concentrates on hard negatives rather than corruptions that are obviously false."
                        "\n\n"
                        "Corruption makes mistakes: a corrupted triple is occasionally true but missing from the graph. With many entities this is rare enough to ignore during training, but not during evaluation, which is why the filtered protocol exists. The same idea appears in Step 9 of the build, where the negatives are non-edges and their choice, random or two hops apart, changes the measured quality as much as the model does. As with any link predictor, the triples used for testing must be absent from the graph the embeddings are trained on."
                    ),
                },
                {
                    "title": "Filtered evaluation",
                    "body": (
                        "Test triples are evaluated by ranking. For a test triple (h, r, t), replace the tail by every entity, score all the candidates and find the rank of the true tail; then do the same for the head. The mean reciprocal rank, MRR, averages 1/rank over all test queries, and Hits@k is the fraction of queries whose answer ranks in the top k."
                        "\n\n"
                        "The raw ranking has a flaw. If (h, r, t′) is another true triple, in the training, validation or test data, a model that ranks t′ above t is not wrong, yet t′ pushes t down a place. The filtered setting removes every other known true answer from the candidates before ranking. In the code below, the true tail has a raw rank of 4 because two other true tails score higher, and a filtered rank of 2, which doubles its reciprocal rank from 0.250 to 0.500."
                        "\n\n"
                        "Report filtered metrics, say so, and say how ties are broken: putting the true answer first among equal scores flatters a model that gives many candidates the same score. Check the data for leaks too. Benchmarks have been criticised for test triples whose inverse appears in training, such as (x, child of, y) next to (y, parent of, x), which a model can answer by memorising the inverse."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: TransE by hand, then filtered ranks",
                "body": (
                    "In two dimensions, let h = (1, 0), r = (0, 1) and t = (1, 1). TransE's distance for the true triple is ‖h + r − t‖ = ‖(1, 1) − (1, 1)‖ = 0. A corrupted tail t′ = (2, 1) has distance 1, and t″ = (1, 1.5) has distance 0.5. With a margin γ = 1, the margin loss max(0, γ + d(true) − d(corrupted)) is max(0, 1 + 0 − 1) = 0 for t′, which is already far enough away, and max(0, 1 + 0 − 0.5) = 0.5 for t″, which is too close: training pushes t″ away until its distance reaches 1."
                    "\n\n"
                    "Now three test queries, whose true answers have raw ranks 4, 1 and 7. Other known true answers sit above them, two for the first query and four for the third, and filtering removes those, giving filtered ranks 2, 1 and 3."
                    "\n\n"
                    "- Raw MRR: (1/4 + 1/1 + 1/7)/3 = 0.4643; raw Hits@3: one query of three, 0.3333."
                    "\n"
                    "- Filtered MRR: (1/2 + 1/1 + 1/3)/3 = 0.6111; filtered Hits@3: all three, 1.0."
                    "\n\n"
                    "The model is the same and only the protocol changed, yet Hits@3 tripled. Results from papers that do not say which protocol they use cannot be compared."
                ),
            },
            "code": {
                "title": "Symmetry, one-to-many relations and filtered ranks",
                "source": _CODE_KGE,
                "explanation": (
                    "TransE fitted exactly to (h, r, t), with distance 0.000, puts the reverse fact at distance 11.391: it cannot make a relation symmetric unless r = 0. RotatE with a rotation by π fits both directions exactly, 0.000 each, but a second true tail for the same head and relation stays at distance 4.200, because h ∘ r is a single point. In the ranking, two other true tails score above the answer, so its raw rank is 4, with reciprocal 0.250, and its filtered rank 2, with reciprocal 0.500."
                ),
            },
            "practice": [
                "Modify the code above to show that RotatE can represent composition: build r_3 as the element-wise product of two rotations r_1 and r_2, and check that h ∘ r_1 ∘ r_2 = h ∘ r_3.",
                "Train TransE with a margin loss and tail corruption on a toy graph of 20 entities and 3 relations, and report filtered MRR and Hits@3 on held-out triples.",
                "In Step 9 of the build notebook, compute filtered ranks for the test edges: rank each test edge's target among all nodes after removing the source's other neighbours from the candidates, and compare the MRR with the AUC.",
                "List the relation patterns in a family knowledge graph with the relations parent of, child of, sibling of and grandparent of, and choose a scoring function that can represent all of them.",
            ],
            "build_step": 9,
        },
        # ── 12 ───────────────────────────────────────────────────────────────
        {
            "title": "Graph-based fraud detection",
            "definition": "Using shared devices, accounts, addresses and transactions to expose coordinated abuse, where fraudsters camouflage among benign neighbours and labels are rare, delayed and noisy.",
            "application": "Combine node features with relational signals, split by time, and report precision at the investigation budget and the area under the precision-recall curve rather than accuracy.",
            "pitfall": "Training with labels confirmed after the prediction time, or splitting randomly across time, leaks the future and overstates how much fraud the model would catch.",
            "objectives": [
                "Build graph features for fraud detection that respect time, using only the edges and labels known at each prediction time.",
                "Compare a feature-only model with graph-aware models on the same time-based split, as Step 7 of the build compares an MLP, logistic regression, SGC and a GCN on the same masks.",
                "Report average precision and precision at the investigation budget, and explain why accuracy and the ROC AUC mislead when fraud is rare.",
            ],
            "sections": [
                {
                    "title": "Why graphs expose fraud",
                    "body": (
                        "Fraud at scale is organised. One operator controls many accounts, and the accounts betray their common origin through what they share: devices, IP addresses, phone numbers, cards, shipping addresses, or the merchants they target. A single account can look ordinary on its own while the cluster it belongs to does not. A graph makes these shared resources explicit: accounts become nodes, shared resources become edges or nodes of their own types, and the fraud signal becomes a property of the neighbourhood."
                        "\n\n"
                        "Useful graph signals include:"
                        "\n\n"
                        "- how many of an account's neighbours are already confirmed as fraudulent at prediction time;"
                        "\n"
                        "- the size and density of the component or community around the account, since rings form dense clusters;"
                        "\n"
                        "- unusual degree patterns, such as one device shared by dozens of new accounts;"
                        "\n"
                        "- embeddings from a graph neural network trained on the labelled history."
                        "\n\n"
                        "Fraudsters adapt. They camouflage by linking to legitimate accounts, which makes their neighbourhoods heterophilous and weakens models that simply average, and they rotate devices and identities once a link is detected. A model that relies on one kind of edge invites the adversary to stop creating it, so detection quality must be monitored after deployment, not just measured once."
                    ),
                },
                {
                    "title": "Labels are rare, delayed and noisy",
                    "body": (
                        "Fraud labels arrive through chargebacks, customer complaints and investigations, often weeks after the event, and some fraud is never labelled at all. Three consequences shape the data pipeline."
                        "\n\n"
                        "- Rare positives. With fraud rates below 1%, a model that flags nothing is more than 99% accurate. Training needs class weights or resampling, and the metrics must be chosen for rare positives."
                        "\n"
                        "- Delay. At any moment the most recent accounts are unlabelled, not innocent. Training with labels as they are known today, while pretending they were known when the predictions were made, leaks the future, and so does treating recent unlabelled accounts as legitimate."
                        "\n"
                        "- Noise. Unreported fraud hides among the negatives, and disputes raised in bad faith put some legitimate transactions among the positives."
                        "\n\n"
                        "The cleanest discipline is to give every label a confirmation time and every prediction a decision time, and to let a model use a label only if it was confirmed before the decision. The code below makes the point with a delay of 1,000 hours between an account's arrival and the confirmation of its fraud. A feature counting fraudulent neighbours, computed with the labels known in time, raises the test average precision from 0.059 to 0.376; the same feature computed from every neighbour's eventual label, including neighbours that joined later, inflates it to 0.857."
                    ),
                },
                {
                    "title": "Splitting by time and comparing fairly",
                    "body": (
                        "A random split mixes past and future: the model trains on accounts created after some of its test accounts, and its graph features may include edges that did not exist when those test predictions would have been made. A time-based split mirrors deployment: train on everything up to a cut-off, validate on the next period, test on the period after that, and rebuild the graph for each period from the edges and labels that existed at its start."
                        "\n\n"
                        "Within that split, compare models fairly. A model on the accounts' own features is the first baseline, and in fraud work gradient-boosted trees on such features are a common and strong choice that graph models must justify their complexity against. Simple graph features added to that model come second, and a graph neural network third. Step 7 of the build applies the same discipline to node classification: the MLP, logistic regression on the features, SGC and the GCN all use the same masks, each chooses its settings on the same validation nodes, and only then are the test nodes scored."
                        "\n\n"
                        "Then analyse the errors by segment. Graph models flag accounts partly through their connections, so false positives concentrate among innocent people who share a device, an address or a card with offenders: households, shared computers, public networks. Measure the false-positive rate of such segments separately, and route borderline cases to human review with a path to appeal."
                    ),
                },
                {
                    "title": "Metrics for rare positives and a review budget",
                    "body": (
                        "Accuracy and the ROC AUC are dominated by the many legitimate accounts. The ROC AUC can be high while the top of the ranking, the part analysts actually see, is poor. Two metrics fit the task better."
                        "\n\n"
                        "- Precision at the investigation budget. If analysts can review K cases a day, rank by score and measure the share of frauds among the top K, together with the recall, the share of all frauds caught within those K."
                        "\n"
                        "- Average precision, which summarises the precision-recall curve over all recall levels. A random ranking scores about the base rate, so always print the base rate next to it."
                        "\n\n"
                        "Choose thresholds and budgets with the costs in view: a missed fraud costs its amount and more, while a false alarm costs an analyst's time and a customer's trust. Report the metrics over several time periods, because fraud patterns drift, and a model that worked last quarter may not work next quarter."
                        "\n\n"
                        "In the code below the test period has 1,200 accounts and 33 frauds, a base rate of 0.028. The honest model's precision of 0.350 in its top 40 is about 13 times what random review would find. The leaky model's 0.750 is a number this model could not reach in deployment, because the labels and edges it relies on do not yet exist when it must decide."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what a review budget means",
                "body": (
                    "A payment platform processes 10,000 transactions a day, 50 of them fraudulent: a prevalence of 0.005. Its analysts can review 100 transactions a day."
                    "\n\n"
                    "- A model that flags nothing is 99.5% accurate, catches no fraud and is useless."
                    "\n"
                    "- Reviewing 100 transactions at random finds 100 × 0.005 = 0.5 frauds a day on average."
                    "\n"
                    "- A model whose top 100 scores contain 30 frauds has a precision at the budget of 30/100 = 0.3 and a recall of 30/50 = 0.6: it catches 60% of the day's fraud, and its top 100 is 60 times richer in fraud than a random 100."
                    "\n\n"
                    "Two refinements matter in practice. The 70 false alarms in that top 100 are real customers whose payments are delayed or whose accounts are frozen, so their number, and who they are, belongs in the report next to the frauds caught. And the 20 frauds below the cut-off are not necessarily lost: rules or a second model may catch them, so the budget should be set from the whole review process, not from one model."
                    "\n\n"
                    "These numbers do not determine the model's average precision, but they fix its baseline: a random ranking has an average precision of about the prevalence, 0.005."
                ),
            },
            "code": {
                "title": "Neighbour labels that arrive too late",
                "source": _CODE_FRAUD,
                "explanation": (
                    "Accounts arrive one per hour and fraud is confirmed 1,000 hours later. Training uses the 1800 accounts whose labels were confirmed by the cut-off; the test period has 1200 accounts and 33 frauds, a base rate of 0.028. The account's own behaviour gives an average precision of 0.059 and a precision of 0.100 in the top 40. Counting neighbours already confirmed as fraudulent raises them to 0.376 and 0.350. Counting the eventual labels of all neighbours, including labels confirmed later and neighbours that joined later, inflates them to 0.857 and 0.750."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, pass split_masks the order np.arange(n), as if the nodes had arrived in index order, and discuss which labels a model deployed at the end of the training period could really have used.",
                "Extend the code above with a validation period between training and test, and choose the review budget that maximises the frauds caught per analyst hour if each review takes ten minutes.",
                "For the honest model in the code, compute the false-positive rate among legitimate accounts that share a device with a fraudster, and compare it with the rate among all legitimate accounts.",
                "Write a one-page evaluation plan for a fraud GNN: the time-based split, the baselines of Step 7 of the build adapted to fraud, the metrics, and the error analysis by segment.",
            ],
            "build_step": 7,
        },
    ],
    "references": [
        {"title": "Hamilton (2020), Graph Representation Learning (free book)", "url": "https://www.cs.mcgill.ca/~wlh/grl_book/"},
        {"title": "Kipf and Welling (2016), Semi-Supervised Classification with Graph Convolutional Networks", "url": "https://arxiv.org/abs/1609.02907"},
        {"title": "Wu et al. (2019), Simplifying Graph Convolutional Networks", "url": "https://arxiv.org/abs/1902.07153"},
        {"title": "Hamilton, Ying and Leskovec (2017), Inductive Representation Learning on Large Graphs", "url": "https://arxiv.org/abs/1706.02216"},
        {"title": "Veličković et al. (2017), Graph Attention Networks", "url": "https://arxiv.org/abs/1710.10903"},
        {"title": "Gilmer et al. (2017), Neural Message Passing for Quantum Chemistry", "url": "https://arxiv.org/abs/1704.01212"},
        {"title": "Xu et al. (2018), How Powerful are Graph Neural Networks?", "url": "https://arxiv.org/abs/1810.00826"},
        {"title": "Perozzi, Al-Rfou and Skiena (2014), DeepWalk: Online Learning of Social Representations", "url": "https://arxiv.org/abs/1403.6652"},
        {"title": "Grover and Leskovec (2016), node2vec: Scalable Feature Learning for Networks", "url": "https://arxiv.org/abs/1607.00653"},
        {"title": "Schlichtkrull et al. (2017), Modeling Relational Data with Graph Convolutional Networks", "url": "https://arxiv.org/abs/1703.06103"},
        {"title": "Sun et al. (2019), RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space", "url": "https://arxiv.org/abs/1902.10197"},
        {"title": "PyTorch Geometric documentation", "url": "https://pytorch-geometric.readthedocs.io/en/latest/"},
    ],
    "capstone": {
        "title": "Graph-based fraud detection or recommendation",
        "brief": "Build a heterogeneous graph from a public transaction or interaction dataset, then compare feature-only models, graph heuristics and at least two graph neural networks for node classification or link prediction, evaluated with time-respecting splits and metrics suited to rare positives.",
        "deliverables": [
            "A graph-construction notebook documenting node and edge types, features, timestamps and the split procedure",
            "Baselines (a feature-only model and heuristic scores or label propagation) and at least two GNNs, such as GraphSAGE and GAT, with recorded seeds and versions",
            "A temporal evaluation: area under the precision-recall curve and precision at the review budget for fraud, or Hits@k and MRR for links",
            "An error and fairness analysis: false positives by community or segment, and an ablation that removes each edge type in turn",
        ],
        "rubric": [
            "Test edges and future labels never influence message passing or training",
            "Graph models are compared with strong non-graph baselines on the same split",
            "Metrics reflect class imbalance and the operational review budget",
            "Harm to innocent nodes flagged through their connections is analysed and mitigated",
        ],
    },
    "ethical_note": (
        "Graph data expose relationships that people did not choose to share, and models can infer sensitive "
        "attributes from someone's connections. In fraud and risk settings a false positive can freeze the "
        "account of an innocent person who merely shares a device, address or contact with an offender, so "
        "require human review, an appeal path and error analysis by group."
    ),
    "notebook_title": "Message passing and graph convolution from scratch",
    "notebook_description": (
        "Simulates a 180-node stochastic block model with weak features and builds the adjacency matrix, the normalised "
        "adjacency and feature propagation by hand: two propagation steps lift the accuracy of logistic regression with "
        "15 labels from 0.661 to 0.958, and 32 steps oversmooth it to 0.406. It then writes a GCN layer, the GraphSAGE "
        "mean aggregator and a dot-product link predictor whose AUC falls from 0.75 to 0.50 when random negatives are "
        "replaced by two-hop ones, with Adamic-Adar scores and Weisfeiler-Lehman colour refinement as exercises."
    ),
    "notebook_authored": True,
    "from_scratch": {
        "title": "Build a graph neural network from scratch",
        "summary": (
            "You build a complete graph-learning pipeline in NumPy, with scikit-learn used only for the logistic-regression baselines: the normalised adjacency and its spectrum, masks for semi-supervised node classification, a two-layer graph convolutional network with a hand-derived backward pass checked by finite differences, the Adam optimiser, a training loop with weight decay and early stopping, an MLP and SGC as baselines, an inductive GraphSAGE model with neighbour sampling, and link prediction from the learned embeddings, evaluated without leakage."
            "\n\n"
            "Writing and testing each piece yourself is how you learn where graph learning goes wrong: a transpose that a symmetric matrix hides, validation labels that quietly do the work, a baseline tuned less carefully than the model, a sampled evaluation reported from a single draw, test edges left in the graph. You need NumPy, the chain rule for matrix products, and the lessons on message passing, graph convolution, GraphSAGE and link prediction."
        ),
        "notebook": {
            "path": "graph-machine-learning/build_from_scratch.ipynb",
            "title": "Build it from scratch: a graph neural network",
            "description": (
                "A guided NumPy notebook in nine steps with 19 functions to write, each checked against a hidden reference: "
                "the normalised adjacency, masks, a two-layer GCN with a gradient-checked backward pass, Adam, early stopping "
                "against MLP and SGC baselines, an inductive GraphSAGE model with neighbour sampling and leakage-free link "
                "prediction, ending with the whole pipeline on five fresh graphs. Three exercises add graph attention, a "
                "measure of oversmoothing and a relational layer."
            ),
        },
        "estimated_minutes": 210,
        "steps": [
            {
                "title": "Adjacency, degrees and the normalised adjacency",
                "goal": "Turn an edge list into the symmetric adjacency matrix, the degrees and the normalised adjacency with self-loops, measure the graph's homophily, and check the spectrum that makes propagation a low-pass filter.",
                "you_write": [
                    "adjacency_matrix(edges, n)",
                    "normalized_adjacency(A)",
                    "edge_homophily(edges, labels)",
                ],
                "check": "The simulated graph has 480 nodes, 1893 edges, a mean degree of 7.89 and an edge homophily of 0.616; the eigenvalues of the normalised adjacency run from -0.4652 to 1, and 1 appears twice because node 169 is isolated.",
            },
            {
                "title": "Train, validation and test masks",
                "goal": "Split the nodes for transductive semi-supervised learning: 10 training labels per class, as many validation labels as training labels, and every other node for the final test, with the randomness passed in explicitly.",
                "you_write": ["split_masks(labels, order, train_per_class, n_val)"],
                "check": "The masks hold 40, 40 and 400 nodes with no overlap, the training set has exactly 10 nodes per class, and the random validation set has 8, 13, 9 and 10.",
            },
            {
                "title": "A GCN layer forward pass with a cache",
                "goal": "Write one graph-convolution layer for any propagation operator, returning the values the backward pass will need, and stack two of them into the GCN.",
                "you_write": [
                    "gcn_layer_forward(P, H, W, b, relu)",
                    "gcn_forward(params, P, X)",
                ],
                "check": "The two-layer network maps the (480, 32) features to (480, 4) logits, and before training it classifies 0.242 of the test nodes correctly, near the chance level of 0.25.",
            },
            {
                "title": "Masked softmax cross-entropy",
                "goal": "Write a stable softmax and the cross-entropy averaged over the labelled nodes only, with its gradient, which is zero on every unlabelled row.",
                "you_write": [
                    "softmax(Z)",
                    "masked_cross_entropy(logits, labels, mask)",
                ],
                "check": "Logits of 1000 give a finite loss of 1000.3466 in the third check case; the untrained GCN's training loss is 1.7742, and only the 40 training rows of its gradient are non-zero.",
            },
            {
                "title": "A manual backward pass for a two-layer GCN, checked numerically",
                "goal": "Derive and write the gradients of a graph-convolution layer and of the two-layer network, then verify every parameter against central differences on a non-symmetric operator.",
                "you_write": [
                    "gcn_layer_backward(dout, cache)",
                    "gcn_backward(dlogits, caches)",
                    "numerical_gradient(f, x, eps=1e-6)",
                ],
                "check": "Every relative error lies between 5.0e-10 and 1.7e-9; a backward pass that forgets the transpose passes the check on a symmetric operator, 5.2e-10, and fails it on a non-symmetric one, 0.41.",
            },
            {
                "title": "Adam from scratch",
                "goal": "Write the Adam update with bias correction as a pure function that returns new parameters and a new state, so that earlier parameters can be kept.",
                "you_write": ["adam_step(params, grads, state, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8)"],
                "check": "The first step moves every parameter by 0.01 whatever the scale of its gradient, and on the bowl (100 w1² + w2²)/2 Adam reaches a loss of 8.96e-4 in 100 steps against 1.08e-2 for gradient descent with a learning rate just below its stability limit.",
            },
            {
                "title": "Training with weight decay and early stopping, against an MLP and SGC",
                "goal": "Train the GCN with Adam, an L2 penalty and early stopping on the validation loss, and compare it on the same masks with an MLP and with SGC propagation plus logistic regression, each tuned on the validation nodes.",
                "you_write": [
                    "train(params, loss_and_grads, val_loss, lr=0.01, max_epochs=200, patience=10)",
                    "sgc_features(P, X, k)",
                ],
                "check": "The first GCN run stops at epoch 52 and keeps epoch 32; with validation-chosen settings the test accuracies are 0.665 for the MLP, 0.662 for logistic regression on the features, 0.882 for SGC and 0.873 for the GCN.",
            },
            {
                "title": "A GraphSAGE-mean layer with neighbour sampling, evaluated inductively",
                "goal": "Write the sampled neighbour mean as a matrix and the GraphSAGE layer with its backward pass, train on a graph from which a quarter of the nodes were deleted, and classify those nodes when they return.",
                "you_write": [
                    "sampled_mean_matrix(A, keys, k)",
                    "sage_layer_forward(M, H, W_self, W_neigh, b, relu)",
                    "sage_layer_backward(dout, cache)",
                ],
                "check": "On the 120 held-out nodes the GCN scores 0.875, GraphSAGE 0.842 with all neighbours and the MLP 0.650; with one sampled neighbour, ten evaluation draws of GraphSAGE range from 0.683 to 0.842.",
            },
            {
                "title": "Link prediction from the learned embeddings",
                "goal": "Score node pairs by the cosine similarity of GCN embeddings, compute the ROC AUC yourself, and evaluate against random and two-hop negatives with the test edges removed, then left in, and against a same-community ceiling.",
                "you_write": [
                    "edge_scores(Z, pairs)",
                    "roc_auc(pos_scores, neg_scores)",
                ],
                "check": "With the 189 test edges removed, the embeddings reach an AUC of 0.633 against random non-edges and 0.505 against two-hop ones; left in the graph they reach 0.770, above the same-community oracle's 0.730, and 0.668.",
            },
        ],
        "outcome": (
            "A working graph neural network written from scratch. On five fresh graphs, with every setting frozen beforehand, the "
            "GCN reached a mean test accuracy of 0.871 (standard deviation 0.028), close to SGC at 0.859 and far above an MLP "
            "on the features at 0.575; on held-out nodes the GCN scored 0.858 and GraphSAGE 0.737, and link prediction from "
            "the embeddings reached an AUC of 0.629 against an oracle ceiling of 0.701."
        ),
    },
}
