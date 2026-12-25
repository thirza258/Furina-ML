"""Course 52: Recommendation Systems.

See ``datascience.academy.ml_courses`` for the lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_FEEDBACK = '''import numpy as np

rng = np.random.default_rng(0)
n_users, n_items = 3000, 40
appeal = np.full(n_items, 0.2)                 # every item would be liked by 20% of users
exposure = 0.9 / np.arange(1, n_items + 1)     # but item 0 is shown most, item 39 least
likes = rng.random((n_users, n_items)) < appeal
shown = rng.random((n_users, n_items)) < exposure
log = likes & shown                            # an interaction needs both

missing = ~log
print(f"logged interactions: {log.mean():.1%} of all user-item pairs")
print(f"missing pairs that the user would in fact like: {likes[missing].mean():.1%}")
for name, cols in (("items 0-4 (most shown)", slice(0, 5)), ("items 35-39 (least shown)", slice(35, 40))):
    rate = log[:, cols].mean()
    print(f"{name:26} interaction rate {rate:.3f}   true like rate {likes[:, cols].mean():.3f}")

# A model that reads 'missing' as 'disliked' estimates appeal by the interaction rate:
estimated = log.mean(axis=0)
print(f"estimated appeal: most-shown item {estimated[0]:.3f}, least-shown item {estimated[-1]:.4f}")
'''

_CODE_CONTENT = '''import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

catalogue = {
    "Station Twelve": "space station crew alien war drama",
    "Long Orbit": "astronaut space survival drama",
    "Red Dust": "mars astronaut space survival",
    "Star Courier": "space smuggler alien comedy",
    "Kitchen Rivals": "chef restaurant competition comedy",
    "The Long Table": "family dinner drama comedy",
    "Blue Deep": "documentary ocean whales nature",
    "Ice Worlds": "documentary arctic nature survival",
}
names = list(catalogue)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(catalogue.values()).toarray()   # rows have unit length
liked = [names.index("Station Twelve"), names.index("Long Orbit")]
profile = X[liked].mean(axis=0)
profile /= np.linalg.norm(profile)
scores = X @ profile                                          # cosine similarity
for i in np.argsort(-scores, kind="stable"):
    if i not in liked:
        print(f"{scores[i]:.3f}  {names[i]}")
terms = vectorizer.get_feature_names_out()
print("strongest profile terms:", [str(terms[j]) for j in np.argsort(-profile)[:4]])
'''

_CODE_NEIGHBOURHOOD = '''import numpy as np

rng = np.random.default_rng(1)
n_users, n_items = 2000, 300
p = np.geomspace(0.0005, 0.08, n_items)                 # from very rare to common items
R = rng.random((n_users, n_items)) < p                  # independent items: no real similarity
pairs = [(200 + 10 * k, 201 + 10 * k) for k in range(5)]   # five planted pairs of related items
for a, b in pairs:
    R[:, b] |= R[:, a] & (rng.random(n_users) < 0.4)      # 40% of a's users also take b
R = R.astype(float)
co = R.T @ R
counts = np.diag(co)
cos = np.divide(co, np.sqrt(np.outer(counts, counts)), out=np.zeros_like(co), where=np.outer(counts, counts) > 0)
upper = np.triu_indices(n_items, 1)
support, raw = co[upper], cos[upper]
planted = np.zeros(len(raw), dtype=bool)
for a, b in pairs:
    planted |= (upper[0] == a) & (upper[1] == b)
print(f"planted pairs: cosine {raw[planted].min():.2f} to {raw[planted].max():.2f}, support {support[planted].min():.0f} to {support[planted].max():.0f}")
for shrink in (0, 10):
    s = raw * support / (support + shrink) if shrink else raw
    above = ~planted & (s > s[planted].min())        # unrelated pairs that outrank a planted one
    detail = f", with support {support[above].min():.0f} to {support[above].max():.0f}" if above.any() else ""
    print(f"shrinkage {shrink:2d}: {above.sum()} unrelated pairs score above the weakest planted pair{detail}; "
          f"top unrelated similarity {s[~planted].max():.2f}")
'''

_CODE_MF = '''import numpy as np

rng = np.random.default_rng(2)
n_users, n_items, rank = 400, 300, 3
truth = np.clip(3.5 + 0.6 * rng.normal(size=(n_users, rank)) @ rng.normal(size=(rank, n_items)), 1, 5)
ratings = np.clip(np.round(truth + rng.normal(0, 0.5, truth.shape)), 1, 5)
observed = rng.random(truth.shape) < 0.08
held_out = ~observed & (rng.random(truth.shape) < 0.05)
rmse = lambda pred: np.sqrt(np.mean((pred[held_out] - ratings[held_out]) ** 2))
mu = ratings[observed].mean()
print(f"predict the mean rating {mu:.2f}:      RMSE {rmse(np.full(truth.shape, mu)):.3f}")

U, s, Vt = np.linalg.svd(np.where(observed, ratings, 0.0), full_matrices=False)
print(f"rank-3 SVD of the zero-filled matrix: RMSE {rmse(U[:, :3] * s[:3] @ Vt[:3]):.3f}")
U, s, Vt = np.linalg.svd(np.where(observed, ratings - mu, 0.0), full_matrices=False)
print(f"the same after centring on the mean:  RMSE {rmse(mu + U[:, :3] * s[:3] @ Vt[:3]):.3f}")

# Fit only the observed entries: gradient descent on squared error + L2, with user and item biases.
P, Q = 0.1 * rng.normal(size=(n_users, rank)), 0.1 * rng.normal(size=(n_items, rank))
bu, bi, lr, lam = np.zeros(n_users), np.zeros(n_items), 0.02, 0.5
for step in range(400):
    E = observed * (ratings - mu - bu[:, None] - bi[None, :] - P @ Q.T)
    P, Q = P + lr * (E @ Q - lam * P), Q + lr * (E.T @ P - lam * Q)
    bu, bi = bu + lr * (E.sum(1) - lam * bu), bi + lr * (E.sum(0) - lam * bi)
pred = mu + bu[:, None] + bi[None, :] + P @ Q.T
print(f"factorisation fitted on observed only: RMSE {rmse(pred):.3f}")
'''

_CODE_ALS = '''import numpy as np

rng = np.random.default_rng(3)
n_users, n_items, f, alpha, lam = 300, 400, 30, 20.0, 0.1
taste = rng.normal(size=(n_users, 5)) @ rng.normal(size=(5, n_items))
R = (taste + rng.normal(0, 1.0, taste.shape) > 2.8).astype(float)       # about 4% filled
held = (R > 0) & (rng.random(R.shape) < 0.2)
train = R - held
Y = 0.1 * rng.normal(size=(n_items, f))

def solve(R, Y):                                   # one half-step: a ridge regression per row
    YtY, X = Y.T @ Y, np.zeros((R.shape[0], Y.shape[1]))
    for u in range(R.shape[0]):
        Yo = Y[R[u] > 0]                           # only the observed items enter the correction
        X[u] = np.linalg.solve(YtY + alpha * Yo.T @ Yo + lam * np.eye(Y.shape[1]), (1 + alpha) * Yo.sum(0))
    return X

def loss(X, Y):
    C, S = 1 + alpha * train, X @ Y.T
    return np.sum(C * (train - S) ** 2) + lam * (np.sum(X ** 2) + np.sum(Y ** 2))

for sweep in range(1, 9):
    X = solve(train, Y)
    Y = solve(train.T, X)
    S = np.where(train > 0, -np.inf, X @ Y.T)
    top = np.argsort(-S, axis=1)[:, :10]
    recall = np.mean([held[u, top[u]].sum() / held[u].sum() for u in range(n_users) if held[u].any()])
    print(f"sweep {sweep}: training loss {loss(X, Y):9.1f}   held-out recall@10 {recall:.4f}")
'''

_CODE_LTR = '''import numpy as np

rng = np.random.default_rng(5)
n_users, n_items, f = 500, 300, 16
pop = 1.0 / np.arange(1, n_items + 1) ** 0.9
logits = rng.normal(size=(n_users, 4)) @ rng.normal(size=(4, n_items)) + np.log(pop)
R = np.zeros((n_users, n_items))
for u in range(n_users):
    p = np.exp(logits[u] - logits[u].max())
    R[u, rng.choice(n_items, 15, replace=False, p=p / p.sum())] = 1
users, items = np.nonzero(R)
P, Q = 0.1 * rng.normal(size=(n_users, f)), 0.1 * rng.normal(size=(n_items, f))
for step in range(3000):                           # BPR with uniform negatives, 64 triples per step
    k = rng.integers(0, len(users), 64)
    u, i, j = users[k], items[k], rng.integers(0, n_items, 64)
    g = 1 / (1 + np.exp(np.sum(P[u] * (Q[i] - Q[j]), axis=1)))   # sigma(-x)
    dP = g[:, None] * (Q[i] - Q[j]) - 0.01 * P[u]
    np.add.at(Q, i, 0.05 * (g[:, None] * P[u] - 0.01 * Q[i]))
    np.add.at(Q, j, 0.05 * (-g[:, None] * P[u] - 0.01 * Q[j]))
    np.add.at(P, u, 0.05 * dP)

k = rng.integers(0, len(users), 20000)
u, i = users[k], items[k]
counts = R.sum(0)
for name, j in (("uniform", rng.integers(0, n_items, 20000)),
                ("popularity-weighted", rng.choice(n_items, 20000, p=counts / counts.sum()))):
    keep = R[u, j] == 0                            # a negative must not be a positive of the user
    g = 1 / (1 + np.exp(np.sum(P[u[keep]] * (Q[i[keep]] - Q[j[keep]]), axis=1)))
    print(f"{name:20} negatives: mean sigma(-x) {g.mean():.3f}; share of triples with sigma(-x) < 0.05: {np.mean(g < 0.05):.1%}")
'''

_CODE_TWOTOWER = '''import numpy as np

rng = np.random.default_rng(6)
n_items, batch = 8, 32
true_p = np.array([0.30, 0.20, 0.15, 0.12, 0.10, 0.07, 0.04, 0.02])  # how often each item is the positive
log_q = np.log(true_p)                    # in-batch negatives arrive with the same frequencies

def train(correct, steps=4000, lr=0.05):
    theta = np.zeros(n_items)             # one context, so the model is a vector of item logits
    for _ in range(steps):
        y = rng.choice(n_items, batch, p=true_p)       # positives; they double as each other's negatives
        logits = theta[y] - (log_q[y] if correct else 0.0)
        soft = np.exp(logits - logits.max())
        soft /= soft.sum()                             # softmax over the batch's items, shared by every row
        grad = np.zeros(n_items)
        np.add.at(grad, y, batch * soft - 1.0)         # sum over rows of (softmax - one-hot)
        theta -= lr * grad / batch
    return theta - theta.mean()

for correct in (False, True):
    theta = train(correct)
    print(f"logQ correction {str(correct):5}: learned logits {np.round(theta, 2)}")
print(f"target: centred log p               {np.round(np.log(true_p) - np.log(true_p).mean(), 2)}")
'''

_CODE_SEQUENTIAL = '''import numpy as np

rng = np.random.default_rng(7)
n_users, n_items, length = 2000, 60, 15
drift = rng.integers(0, n_items, (n_users, 1)) + rng.integers(1, 4, (n_users, length)).cumsum(axis=1)
sequences = (drift + rng.integers(-2, 3, (n_users, length))) % n_items     # taste drifts forward on a ring
ring = np.arange(n_items)
gap = np.minimum(np.abs(ring[:, None] - ring), n_items - np.abs(ring[:, None] - ring))
similarity = np.exp(-gap ** 2 / 18.0)                  # items close on the ring are alike
transitions = np.zeros((n_items, n_items))
for s in sequences[:1000]:                             # a Markov model learned from the first 1000 users
    np.add.at(transitions, (s[:-1], s[1:]), 1)

def hit_rate(scorer, pick_position):
    hits = 0
    for s in sequences[1000:]:                         # evaluated on the other 1000 users
        position = pick_position(s)
        history = np.delete(s, position)               # everything else is the user's history, in order
        scores = scorer(history).astype(float)
        scores[history] = -np.inf
        hits += s[position] in np.argsort(-scores, kind="stable")[:5]
    return hits / 1000

item_knn = lambda history: similarity[history].sum(axis=0)          # ignores order
last_item = lambda history: transitions[history[-1]]                 # uses the most recent action
print(f"item-kNN, random split (a random event held out): hit rate@5 {hit_rate(item_knn, lambda s: rng.integers(0, length)):.3f}")
print(f"item-kNN, time split (the last event held out):   hit rate@5 {hit_rate(item_knn, lambda s: length - 1):.3f}")
print(f"Markov,   time split (the last event held out):   hit rate@5 {hit_rate(last_item, lambda s: length - 1):.3f}")
'''

_CODE_COLDSTART = '''import numpy as np
from sklearn.linear_model import Ridge

rng = np.random.default_rng(8)
n_users, n_items, n_genres, f = 500, 600, 8, 6
genres = (rng.random((n_items, n_genres)) < 0.2).astype(float)
genres[np.arange(n_items), rng.integers(0, n_genres, n_items)] = 1.0       # at least one genre each
item_factors = genres @ rng.normal(size=(n_genres, f)) + rng.normal(size=(n_items, f))
user_factors = rng.normal(size=(n_users, f))
utility = user_factors @ item_factors.T            # the true preference of every user for every item
warm, cold = np.arange(500), np.arange(500, 600)   # 100 items have just been released

unit = genres / np.linalg.norm(genres, axis=1, keepdims=True)
weights = unit[cold] @ unit[warm].T                # genre cosine between each cold and each warm item
borrowed = weights @ item_factors[warm] / weights.sum(axis=1, keepdims=True)
mapped = Ridge(alpha=1.0).fit(genres[warm], item_factors[warm]).predict(genres[cold])

def auc(scores, truth):                            # P(a random liked item outranks a random other one)
    liked = truth >= np.quantile(truth, 0.8)
    return np.mean(scores[liked][:, None] > scores[~liked][None, :])

for name, vectors in (("genre-weighted average", borrowed), ("ridge map genres -> factors", mapped)):
    print(f"{name:28} mean AUC over users {np.mean([auc(user_factors[u] @ vectors.T, utility[u, cold]) for u in range(n_users)]):.3f}")
print(f"{'random scores':28} mean AUC over users {np.mean([auc(rng.random(len(cold)), utility[u, cold]) for u in range(n_users)]):.3f}")
'''

_CODE_METRICS = '''import numpy as np

rng = np.random.default_rng(4)
n_items, cases, n_negatives = 10_000, 2_000, 100
# The rank each model gives the held-out item among all 10,000 items (1 = top).
rank_a = np.where(rng.random(cases) < 0.3, rng.integers(1, 11, cases), rng.integers(11, n_items + 1, cases))
rank_b = rng.integers(20, 201, cases)              # B is never top-10, but never far off either

def sampled_hit_rate(ranks):
    hits = 0
    for r in ranks:
        sample = rng.choice(n_items - 1, n_negatives, replace=False)   # positions among the other items
        hits += np.sum(sample < r - 1) < 10        # fewer than 10 sampled items above the held-out one
    return hits / len(ranks)

def ndcg_single(ranks, k=10):                      # one relevant item: 1/log2(rank + 1) inside the top k
    return np.mean(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0.0))

for name, ranks in (("A", rank_a), ("B", rank_b)):
    print(f"model {name}: full catalogue recall@10 {np.mean(ranks <= 10):.3f}, NDCG@10 {ndcg_single(ranks):.3f}"
          f" | against 100 sampled items hit rate@10 {sampled_hit_rate(ranks):.3f}")
'''

_CODE_OFFLINE = '''import numpy as np

rng = np.random.default_rng(9)
n_items, n_events = 5, 200_000
ctr = np.array([0.02, 0.03, 0.05, 0.08, 0.12])        # true click rate of each item, unknown to us
logging = np.array([0.50, 0.25, 0.15, 0.07, 0.03])    # the old system mostly showed items 0 and 1
target = np.array([0.05, 0.05, 0.10, 0.30, 0.50])     # a new policy we would like to evaluate offline

shown = rng.choice(n_items, n_events, p=logging)
clicked = rng.random(n_events) < ctr[shown]
print(f"true click rate of the new policy:      {target @ ctr:.4f}")
print(f"click rate in the logs (old policy):    {clicked.mean():.4f}")
weights = target[shown] / logging[shown]              # inverse propensity weights
print(f"IPS estimate from the old logs:         {np.mean(weights * clicked):.4f}")
print(f"IPS with weights clipped at 5:          {np.mean(np.minimum(weights, 5) * clicked):.4f}")
for size in (1_000, 10_000):                          # the price of IPS: variance from large weights
    estimates = [np.mean(weights[s] * clicked[s]) for s in rng.integers(0, n_events, (200, size))]
    print(f"IPS on {size:6d} logged events: spread (standard deviation) {np.std(estimates):.4f}")
print(f"largest weight: {weights.max():.1f}")
'''

_CODE_FEEDBACKLOOP = '''import numpy as np

def simulate(explore, seed=10, n_items=200, rounds=50, users=100, k=5):
    rng = np.random.default_rng(seed)
    appeal = rng.beta(2, 8, n_items)                   # true click probability of each item
    clicks, shows = np.full(n_items, 0.2), np.ones(n_items)   # prior: every item starts at the average click rate
    exposure = np.zeros(n_items)
    for _ in range(rounds):
        for _ in range(users):
            if rng.random() < explore:
                shown = rng.choice(n_items, k, replace=False)
            else:
                shown = np.argsort(-clicks / shows, kind="stable")[:k]   # greedy on estimated click rate
            exposure[shown] += 1
            shows[shown] += 1
            clicks[shown] += rng.random(k) < appeal[shown]
    final = np.argsort(-clicks / shows, kind="stable")[:k]
    x = np.sort(exposure)
    gini = 2 * np.sum(np.arange(1, n_items + 1) * x) / (n_items * x.sum()) - (n_items + 1) / n_items
    return np.mean(exposure > 0), gini, appeal[final].mean(), np.sort(appeal)[-k:].mean()

for explore in (0.0, 0.1):
    coverage, gini, chosen, best = simulate(explore)
    print(f"exploration {explore:.0%}: items ever shown {coverage:.0%}, exposure Gini {gini:.2f}, "
          f"true appeal of the final top 5 {chosen:.3f} (best possible {best:.3f})")
'''

SPEC = {
    "number": 52,
    "id": "recommendation-systems",
    "title": "Recommendation Systems",
    "level": "Advanced",
    "track": "Machine learning",
    "description": (
        "Building systems that choose what each person sees next: content-based and collaborative methods, "
        "matrix factorisation and alternating least squares, learning to rank, two-tower retrieval and "
        "sequential models, with the evaluation protocols that separate genuine improvements from leakage, "
        "sampling artefacts and position effects. The course treats feedback loops, popularity bias and cold "
        "start as design problems, not afterthoughts."
    ),
    "prerequisites": [
        "Matrix algebra, including least squares and low-rank approximation, at the level of Mathematics for Data Science.",
        "Feature pipelines and leakage-safe splitting from Feature Engineering.",
        "Randomised experiments and A/B test analysis from Experimental Design.",
    ],
    "prerequisite_courses": [
        "mathematics-for-data-science",
        "feature-engineering",
        "experimental-design",
    ],
    "outcomes": [
        "Build content-based, neighbourhood and matrix-factorisation recommenders and compare them with popularity baselines",
        "Implement alternating least squares for explicit and implicit feedback and tune it on a ranking metric",
        "Design a two-stage retrieve-and-rank pipeline and evaluate it with precision, recall, MAP, MRR and NDCG at k",
        "Diagnose cold start, popularity bias and feedback loops, and plan an online experiment with guardrail metrics",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Explicit and implicit feedback",
            "definition": "Ratings that state preference directly, versus clicks, views and purchases that only imply it: implicit signals are abundant but contain no explicit negatives, so a missing interaction is not a dislike.",
            "application": "Implicit data dominate in practice; treat interaction strength as confidence rather than preference, and decide which events, such as a purchase or a 30-second view, count as positive.",
            "pitfall": "Training on implicit data as if every unobserved item were disliked teaches the model that items users never saw are bad.",
            "objectives": [
                "Explain why a missing interaction mixes dislike with lack of exposure, using the exposure simulation in this lesson's code.",
                "Turn a raw event log into positives with a dwell threshold and state what the threshold costs in kept bounces and lost views, as Step 1 of the build does.",
                "Compute confidence weights c = 1 + α·r and the share of a weighted loss that falls on unobserved pairs.",
            ],
            "sections": [
                {
                    "title": "What each kind of signal can tell you",
                    "body": (
                        "Explicit feedback is a statement: five stars, a thumbs down, a written review. It has a scale and a direction, so it contains genuine negatives, but it is scarce, because most people never rate anything, and it is selective, because people rate what they chose to watch and tend to rate when they feel strongly. A rating is therefore a biased sample of opinion, not a census."
                        "\n\n"
                        "Implicit feedback is behaviour: a click, a play, a purchase, the seconds spent on a page. It is plentiful and it comes from everyone who uses the service, which is why it dominates in practice. But it is one-sided. A play suggests interest; a missing play suggests nothing definite. The user may dislike the title, may never have seen it, may have watched it elsewhere, or may simply not have got round to it."
                        "\n\n"
                        "That ambiguity has a structure. An interaction needs two things, exposure and preference, and the log records only their product. Whatever decided what users were shown, a previous recommender, a home page, a search ranking, is baked into the data, so a model that reads every absence as a dislike ends up learning the exposure policy rather than taste. This lesson's code measures that effect directly."
                    ),
                },
                {
                    "title": "From events to positives",
                    "body": (
                        "Before any model runs, someone decides which events count as positives. A purchase is a strong signal, an add-to-basket a weaker one, a click weaker still, because many clicks are abandoned at once. Thresholds on strength are common: a view of at least 30 seconds, a song played past its first half, an article scrolled to the end. Repeated actions, such as a title watched three times, can raise the strength of a positive rather than count as separate events."
                        "\n\n"
                        "Every threshold trades two errors. Step 1 of the build keeps an event only if its dwell time is at least 30 seconds. In its simulation, bounces last between 2 and 40 seconds and engaged views at least 15, so the rule keeps 10/38 ≈ 26.3% of bounces as false positives and drops 1 − e^(−15/600) ≈ 2.5% of genuine views; in the build's log, 1,752 of 13,114 events fall below the line. A higher threshold would remove more bounces and lose more real views."
                        "\n\n"
                        "Some implicit signals are genuine negatives and deserve to be kept as such: a skip within five seconds, a hidden recommendation, a returned product. They are rare, but they are the only negatives an implicit log contains."
                    ),
                },
                {
                    "title": "Confidence instead of preference",
                    "body": (
                        "Hu, Koren and Volinsky proposed separating two quantities that a raw count mixes together. The preference p_ui is binary: 1 if user u interacted with item i at all, 0 otherwise. The confidence c_ui says how much to trust that preference, and grows with the strength of the evidence r_ui, such as the number of plays:"
                        "\n\n"
                        "    p_ui = 1 if r_ui > 0, else 0          c_ui = 1 + α · r_ui"
                        "\n\n"
                        "The model then minimises a weighted squared error over every user-item pair, observed or not:"
                        "\n\n"
                        "    Σ_(u,i) c_ui · (p_ui − x_uᵀ y_i)² + λ · (Σ_u ‖x_u‖² + Σ_i ‖y_i‖²)"
                        "\n\n"
                        "Unobserved pairs keep a weight of 1, so they act as weak negatives rather than certain ones, and α decides how much one observed play outweighs one absence. α is tuned like any other hyperparameter, on a ranking metric over held-out interactions. Bayesian personalised ranking, used in the build, takes a different route to the same problem: it never fits the zeros at all and asks only that observed items be ranked above unobserved ones. Both treat absence as soft evidence; neither treats it as a dislike."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: from one user's clicks to weighted positives",
                "body": (
                    "A user's log for five titles reads: A, one view of 12 seconds; B, one view of 45 seconds; C, three views of 1,500, 900 and 2,000 seconds; D, one view of 31 seconds; E, one view of 300 seconds. With the build's 30-second threshold, A is dropped as a bounce and B, C, D and E become positives, with r = 1, 3, 1 and 1 qualifying views."
                    "\n\n"
                    "With α = 20, the confidences are c = 1 + 20·r: 21 for B, D and E, and 61 for C, which the user returned to twice. Every other title in a 400-title catalogue has p = 0 and c = 1."
                    "\n\n"
                    "Now count where the weight of the loss falls. The four positives carry 21 + 61 + 21 + 21 = 124 units of weight. The 396 unobserved titles carry 1 unit each, 396 in total, which is 76.2% of the whole. Even with confidence weighting, most of what the model is asked to fit is absence, which is why α matters and why it must be tuned on held-out data. Halving α to 10 would shrink the positives' weight to 64 and leave the absences in control; raising it would trust every play more, including any bounces that slipped past the threshold."
                ),
            },
            "code": {
                "title": "Missing is not the same as disliked",
                "source": _CODE_FEEDBACK,
                "explanation": (
                    "Every item would be liked by 20% of users, but exposure falls from 0.9 for item 0 to 0.9/40 for item 39, and an interaction needs both. Only 1.9% of pairs are logged, yet 18.5% of the missing pairs are items the user would like. The five most-shown items are interacted with at a rate of 0.082 and the five least-shown at 0.005, while their true like rates are 0.199 and 0.204. Reading missing as disliked estimates the appeal of the most-shown item at 0.181 and of the least-shown at 0.0037: that is the exposure policy, not taste."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, set DWELL_THRESHOLD to 10 and then to 60 seconds and rerun prepare_data. Report the number of positives and of evaluated users for each, and argue from the simulation's dwell distributions which threshold mislabels more events.",
                "In this lesson's code, make exposure uniform, 0.5 for every item, and rerun it. Which printed numbers change, and what does that tell you about where the bias came from?",
                "For the worked example's user, find the value of α at which the four positives carry half of the total loss weight, and say what would happen to that α in a catalogue of 40,000 titles.",
                "List three implicit signals in a product you use, and for each say whether you would treat it as a strong positive, a weak positive or a genuine negative.",
            ],
            "build_step": 1,
        },
        # ── 2 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Content-based recommendation",
            "definition": "Matching items to a profile built from the attributes of what one user engaged with, such as text, genre, price or learned embeddings, without using any other user's behaviour.",
            "application": "It works for brand-new items that have metadata and explains itself ('because you read…'); TF-IDF or embedding vectors with cosine similarity are the standard baseline.",
            "pitfall": "Over-specialisation: recommending only near-duplicates of past items narrows exposure and never discovers new interests.",
            "objectives": [
                "Build a user profile as the normalised mean of item feature vectors and rank items by cosine similarity, as genre_profile and content_scores do in Step 6 of the build.",
                "Decompose a linear content score into per-feature contributions and use it as an exact explanation, and contrast it with the post-hoc explanations of the build's personalised route in Step 7.",
                "Diagnose over-specialisation in a content-based list and name two remedies with their costs.",
            ],
            "sections": [
                {
                    "title": "Item vectors, profiles and cosine",
                    "body": (
                        "Content-based recommendation needs a vector for every item. Categorical metadata becomes one-hot columns: a title in sci-fi and drama has a 1 in each of those two genre columns. Text becomes TF-IDF weights, in which a term counts more the more often it appears in the item's description and the fewer descriptions contain it; scikit-learn's TfidfVectorizer computes a smoothed version and scales each row to unit length. Learned embeddings, from a text or image model, give dense vectors in which similar items lie close together."
                        "\n\n"
                        "A user's profile is built from the items they engaged with, most simply as the mean of their vectors, scaled to unit length; weighting recent or strongly engaged items more is a common refinement. Items are then scored by the cosine between their vector and the profile:"
                        "\n\n"
                        "    profile_u = mean of v_i over the user's items, scaled to ‖profile_u‖ = 1"
                        "\n\n"
                        "    score(u, j) = cos(profile_u, v_j) = profile_uᵀ v_j / ‖v_j‖"
                        "\n\n"
                        "Because no other user's behaviour is involved, the method works the moment an item has metadata, and it works for a niche item as well as a popular one. Step 6 of the build implements exactly this with genre_profile and content_scores, over eight genres."
                    ),
                },
                {
                    "title": "Explanations that are exact",
                    "body": (
                        "A linear content score is a sum of per-feature terms. With unit vectors, cos(profile, v_j) = Σ_g profile_g · v_jg, so each feature's share of the score can be read off directly: a title scores 0.866 because sci-fi contributes 0.577 and documentary 0.289. An explanation built from those terms, 'because you watch sci-fi and documentaries', is exact: change the profile's sci-fi weight and the score changes by exactly the stated amount."
                        "\n\n"
                        "Item-item collaborative filtering has the same property: a user's score for a title is a sum of its similarities to the titles in their history, so the titles with the largest terms are the true reason for the recommendation. The build's explain method in Step 7 marks its history-route explanations exact in a limited sense: the titles it names are exactly the largest terms of the item-item part of the score, while the content and popularity terms it adds are left unexplained."
                        "\n\n"
                        "A matrix factorisation score, p_uᵀq_i + b_i, has no such decomposition over past titles. Naming the user's titles whose factor vectors are closest to the recommended one tells a plausible story, but the model did not compute the score that way, so the build labels those explanations post-hoc. An exact explanation can still be unhelpful, 'because you watched a drama', but a post-hoc one can be wrong, and users who act on explanations deserve to know which kind they are reading."
                    ),
                },
                {
                    "title": "Over-specialisation and how to counter it",
                    "body": (
                        "A profile is an average of the past, so the items closest to it are near-copies of what the user already has. In this lesson's code a user who liked two space dramas is offered another astronaut survival story first and a space comedy second; titles that share no term with the profile score exactly zero, however good they are. Nothing in the method can propose a documentary to someone who has never watched one."
                        "\n\n"
                        "Three remedies are common, each with a cost."
                        "\n\n"
                        "- Diversify the list after scoring, for example with maximal marginal relevance, which penalises an item for resembling one already chosen; Step 5 of the build does this and pays 3.6% of validation NDCG@10 for it."
                        "\n"
                        "- Mix in collaborative signals, which can connect items that share no metadata because the same people chose them; most production systems are hybrids for this reason."
                        "\n"
                        "- Reserve some exposure for exploration, so that the system can learn about interests the history does not show."
                        "\n\n"
                        "Content features also have a ceiling of their own: in the build's catalogue many titles share exactly the same genre vector and are indistinguishable to a genre profile, which is why the build's genres route adds the content score to popularity rather than using it alone."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a genre profile and an exact explanation",
                "body": (
                    "Use four genres in the order (sci-fi, drama, documentary, comedy). A user has watched three titles: one tagged sci-fi and drama, (1, 1, 0, 0); one sci-fi, (1, 0, 0, 0); and one documentary, (0, 0, 1, 0). The mean vector is (0.667, 0.333, 0.333, 0) with length 0.8165, so the unit profile is (0.8165, 0.4082, 0.4082, 0)."
                    "\n\n"
                    "Score four candidates by cosine. W, tagged sci-fi and documentary, has the unit vector (0.707, 0, 0.707, 0) and scores 0.8660. X, sci-fi only, scores 0.8165. Y, drama and comedy, scores 0.2887. Z, comedy only, scores exactly 0. The ranking is W, X, Y, Z."
                    "\n\n"
                    "W's score splits into per-genre terms: 0.5774 from sci-fi and 0.2887 from documentary, which add up, before rounding, to 0.8660. 'Recommended because you watch sci-fi and documentaries' is therefore an exact account, with sci-fi carrying two thirds of the weight. Notice also what the method cannot do: Z scores zero for this user however popular or well made it is, and every candidate the profile likes is a variation on the same two themes."
                ),
            },
            "code": {
                "title": "A TF-IDF profile and the shape of over-specialisation",
                "source": _CODE_CONTENT,
                "explanation": (
                    "The user liked two space dramas. Red Dust, another astronaut survival story, scores 0.497 and Star Courier, a space comedy, 0.302; The Long Table shares only the word drama and scores 0.214, and Ice Worlds only survival, 0.130. Kitchen Rivals and Blue Deep share no term with the profile and score exactly 0.000. The strongest profile terms, drama, space, astronaut and survival, show where the list is heading: more of the same, which is over-specialisation in miniature."
                ),
            },
            "practice": [
                "In Step 6 of the build notebook, compute genre_profile for the first three titles of the first validation newcomer and print the five titles with the highest content_scores. How many of them share the profile's strongest genre?",
                "In Step 7 of the build, call engine.explain for three recommendations on the history route and check that the titles in 'because' carry the largest terms of engine.S[history, item] for the recommended title.",
                "In this lesson's code, blend the profile with the catalogue's mean vector (0.7 times the profile plus 0.3 times the mean of all rows, renormalised) and report how the ranking changes. Is that a remedy for over-specialisation, and what does it cost?",
                "Name a product whose item metadata would make a weak content signal, and say what you would use instead.",
            ],
            "build_step": 7,
        },
        # ── 3 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Neighbourhood collaborative filtering",
            "definition": "Predicting interest from the behaviour of similar users, or from a user's history with items that are co-consumed with the target, where similarity comes from interaction patterns rather than content.",
            "application": "Item-item similarity with adjusted cosine is stable, precomputable and explainable, and remains a strong baseline for 'customers also bought' surfaces.",
            "pitfall": "Similarities estimated from a handful of co-ratings are noise; shrink them towards zero by support and require a minimum overlap.",
            "objectives": [
                "Compute item-item cosine, adjusted cosine and the shrunk similarity s·n/(n + λ) by hand for a pair of items.",
                "Implement item-kNN scoring as R·S and tune its shrinkage on a validation period, as Step 3 of the build does.",
                "Explain why item-item neighbourhoods are cheaper to precompute and more stable than user-user ones on a typical catalogue.",
            ],
            "sections": [
                {
                    "title": "User-based and item-based neighbourhoods",
                    "body": (
                        "User-based collaborative filtering finds the users whose behaviour most resembles the target user's and recommends what they chose. Item-based filtering turns the question round: it scores a candidate item by how similar it is to the items the user already has, where two items are similar if the same people chose both. For ratings, the item-based prediction is a weighted average over the k items most similar to i among those the user rated, N_k(i; u):"
                        "\n\n"
                        "    r̂_ui = Σ_(j ∈ N_k(i;u)) s_ij · r_uj / Σ_(j ∈ N_k(i;u)) |s_ij|"
                        "\n\n"
                        "For implicit data the build uses the simplest form, the sum of the similarities between the candidate and the user's history, scores = R·S."
                        "\n\n"
                        "Item-based neighbourhoods usually win in production for practical reasons. Many services have far more users than items, so an item-item matrix is the smaller one to store. An item's neighbours change slowly, because they are averaged over everyone who chose it, so the matrix can be precomputed overnight; a user's neighbours change with every action they take. And a new user can be served immediately from their first few items, without recomputing anything, which is how the build's fallback chain serves newcomers in Step 6."
                    ),
                },
                {
                    "title": "Similarity measures",
                    "body": (
                        "For binary implicit data, the cosine of two item columns reduces to co-occurrence counts:"
                        "\n\n"
                        "    cos(i, j) = n_ij / √(n_i · n_j)"
                        "\n\n"
                        "where n_ij is the number of users who chose both items and n_i the number who chose i. For ratings, raw cosine is distorted by users' different habits: one user's 3 is another's 5. Adjusted cosine subtracts each user's mean rating r̄_u before comparing, over the set U_ij of users who rated both items:"
                        "\n\n"
                        "    s_ij = Σ_(u ∈ U_ij) (r_ui − r̄_u)(r_uj − r̄_u) / ( √Σ_u (r_ui − r̄_u)² · √Σ_u (r_uj − r̄_u)² )"
                        "\n\n"
                        "Pearson correlation subtracts each item's mean instead, and Jaccard similarity, n_ij / (n_i + n_j − n_ij), ignores rating values altogether. Whatever the measure, it is estimated from the users who happen to have both items, and for most pairs of items in a long-tailed catalogue that is very few users. A cosine of 1.0 between two items that one person chose together is mathematically correct and statistically meaningless, which is the problem the next section addresses."
                    ),
                },
                {
                    "title": "Shrinkage, neighbourhood size and tuning",
                    "body": (
                        "The standard repair is to shrink each similarity towards zero according to its support, the number of users n_ij it rests on:"
                        "\n\n"
                        "    s̃_ij = s_ij · n_ij / (n_ij + λ)"
                        "\n\n"
                        "A pair supported by 2 users keeps 2/7 of its similarity when λ = 5, a pair supported by 40 users keeps 40/45. Requiring a minimum overlap, such as n_ij ≥ 3, is a cruder version of the same idea. Keeping only each item's k largest similarities saves memory and removes many weak, noisy terms from the sum."
                        "\n\n"
                        "Both λ and k are hyperparameters, tuned on validation data like any model's. In Step 3 of the build, validation NDCG@10 is 0.2055 without shrinkage, 0.2147 with λ = 5, 0.2106 with 10 and 0.2049 with 25: too little shrinkage keeps the noise, too much discards real signal. Tuned this way, item-item is a demanding baseline. On the build's test period it reached NDCG@10 of 0.1630, ahead of BPR's 0.1529 averaged over three seeds, and pooled over four simulated logs its lead of 0.0099 has an interval that excludes zero. It is also cheap, explainable and easy to update, which is why 'customers also bought' surfaces still rely on it."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: why shrinkage changes the ranking",
                "body": (
                    "A user's history contains items A and D, and two candidates, B and C, compete for one slot. A and B were each chosen by the same 2 users and nobody else, so cos(A, B) = 2/√(2·2) = 1.0000. D was chosen by 40 users and C by 50, with 20 users in common, so cos(D, C) = 20/√(40·50) = 0.4472. The cross pairs share one user each: cos(D, B) = 1/√(40·2) = 0.1118 and cos(A, C) = 1/√(2·50) = 0.1000."
                    "\n\n"
                    "Without shrinkage, B scores 1.0000 + 0.1118 = 1.1118 and C scores 0.1000 + 0.4472 = 0.5472. B wins by a wide margin, on the strength of two people's choices."
                    "\n\n"
                    "With shrinkage λ = 5, each similarity keeps the share n_ij/(n_ij + 5) of its value: (A, B) keeps 2/7, 0.2857; (D, B) and (A, C) keep 1/6, 0.0186 and 0.0167; (D, C) keeps 20/25, 0.3578. Now B scores 0.2857 + 0.0186 = 0.3043 and C scores 0.0167 + 0.3578 ≈ 0.3744, and C, backed by twenty co-occurrences, wins."
                    "\n\n"
                    "The score also explains itself. 95.5% of C's shrunk score comes from D, so 'because you watched D' is the exact reason, with A a minor contributor. That decomposition is what the build's explain method returns on its history route."
                ),
            },
            "code": {
                "title": "Chance similarities among rare items, and what shrinkage does to them",
                "source": _CODE_NEIGHBOURHOOD,
                "explanation": (
                    "Five pairs of related items were planted among 300 otherwise independent ones. Their cosines are 0.31 to 0.43, with support 12 to 32 shared users. Without shrinkage, 5 unrelated pairs, each resting on a single shared user, score above the weakest planted pair, the highest at 0.71. With shrinkage 10 none do, and the best unrelated pair drops to 0.09: the five genuine relationships now head the list."
                ),
            },
            "practice": [
                "In Step 3 of the build notebook, add shrinkage values 2 and 50 to SHRINKS and rerun tune_item_knn. Does the best value move, and how much does validation NDCG@10 vary across the whole range?",
                "Using item_cosine_similarity from the build, keep only each title's 20 largest similarities (set the others to 0) and compare validation NDCG@10 with the full matrix.",
                "Compute the adjusted cosine of two items rated by four users with ratings (5, 3), (4, 2), (2, 4) and (3, 1), where the users' mean ratings are 4, 3, 3 and 2. What does the result say about the two items?",
                "In section 4 of the lab notebook, multiply item_cosine_similarity(train) elementwise by co/(co + 5), with co = train.T @ train, before scoring, and compare the validation metrics with the unshrunk version.",
            ],
            "build_step": 3,
        },
        # ── 4 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Matrix factorisation",
            "definition": "Approximating the user-item table by the product of low-rank user and item factor matrices, R ≈ P Qᵀ, fitted only on observed entries with L2 regularisation and usually user and item biases.",
            "application": "Tune the rank and regularisation on held-out interactions; the learned item factors also serve similarity search, clustering and candidate retrieval.",
            "pitfall": "Filling missing entries with zeros and running a plain SVD treats every unseen item as a negative and biases all factors; fit observed entries only, or weight them for implicit data.",
            "objectives": [
                "Write the biased factorisation model and its regularised squared-error objective over observed entries, and derive the stochastic gradient update for one rating.",
                "Explain why a truncated SVD of a zero-filled matrix is the wrong estimator for missing data, using the RMSEs in this lesson's code.",
                "Train a factorisation with a ranking objective and choose its rank and penalty on validation data, as Step 4 of the build does with BPR.",
            ],
            "sections": [
                {
                    "title": "The model",
                    "body": (
                        "Matrix factorisation describes every user u by a vector p_u and every item i by a vector q_i, both of length f, the rank. The predicted rating adds a global mean and two biases to their dot product:"
                        "\n\n"
                        "    r̂_ui = μ + b_u + b_i + p_uᵀ q_i"
                        "\n\n"
                        "The biases absorb effects that have nothing to do with the match between a user and an item: some users rate everything generously, some items are rated highly by almost everyone. What remains for the dot product is the interaction, and the coordinates of p_u and q_i are latent dimensions, such as how much a film leans towards action or how much a user cares about that."
                        "\n\n"
                        "The model is compact. A table of m users and n items has m·n cells, most of them empty; the factorisation has f·(m + n) + m + n + 1 parameters. With 100,000 users, 10,000 items and f = 50, that is about 5.6 million numbers in place of a billion cells. The low rank is also the source of generalisation: two users who chose similar items get similar vectors, so evidence about one informs predictions for the other. Koren, Bell and Volinsky describe this model, together with its training by stochastic gradient descent and alternating least squares."
                    ),
                },
                {
                    "title": "The objective and its gradients",
                    "body": (
                        "The parameters are fitted only to the set K of observed ratings, with an L2 penalty that keeps rarely seen users and items near zero:"
                        "\n\n"
                        "    min Σ_((u,i) ∈ K) (r_ui − r̂_ui)² + λ · (‖p_u‖² + ‖q_i‖² + b_u² + b_i²)"
                        "\n\n"
                        "Stochastic gradient descent visits one observed rating at a time. With the prediction error e_ui = r_ui − r̂_ui and a learning rate η, which absorbs the factor 2 from the derivative of the square, the updates are:"
                        "\n\n"
                        "    b_u ← b_u + η · (e_ui − λ · b_u)          b_i ← b_i + η · (e_ui − λ · b_i)"
                        "\n"
                        "    p_u ← p_u + η · (e_ui · q_i − λ · p_u)    q_i ← q_i + η · (e_ui · p_u − λ · q_i)"
                        "\n\n"
                        "All four use the values from before the step. Each update moves the prediction towards the observed rating and every parameter towards zero; λ sets the balance between the two. The objective is not convex in all parameters at once, because p_u and q_i multiply each other, so the result depends on the initialisation, which is why factors start as small random numbers rather than zeros: with all factors at zero, every gradient with respect to them is zero too, and they would never move."
                    ),
                },
                {
                    "title": "Why not take an SVD of the filled-in table",
                    "body": (
                        "A truncated singular value decomposition gives the best rank-f approximation of a complete matrix in squared error. The trouble is the word complete. To apply it to a ratings table, the missing cells must be filled with something, and whatever is filled in, the SVD fits it as faithfully as the real ratings. Fill with zeros and the model learns that most users rate most items 0 on a 1-to-5 scale; a user with ratings 4 and 5 among five items has a row mean of 1.8 instead of 4.5."
                        "\n\n"
                        "This lesson's code makes the damage concrete. With 8% of ratings observed, predicting the mean gives a held-out RMSE of 1.037, the rank-3 SVD of the zero-filled table 3.343, and the same SVD after centring on the mean 0.987, barely better than the mean itself because every missing cell is still treated as an average rating. Fitting only the observed entries, as above, gives 0.690."
                        "\n\n"
                        "For implicit data the same lesson applies with a twist: there are no ratings to fit, only events. Either weight the pairs, as implicit ALS does with its confidence 1 + α·r, or fit relative order, as Bayesian personalised ranking does in Step 4 of the build."
                    ),
                },
                {
                    "title": "Choosing the rank and penalty, and reusing the factors",
                    "body": (
                        "The rank f and the penalty λ trade expressiveness against overfitting, and they interact: a larger rank needs a larger penalty. Choose them on held-out interactions with the metric you will report, not on the training loss. In Step 4 of the build, a grid of two ranks and two penalties for BPR gave validation NDCG@10 between 0.1949 and 0.2198. The larger penalty, 0.03, won for both ranks, and with 0.01 both runs stopped improving after epoch 25. The winner, f = 32 with penalty 0.03, peaked at epoch 50. Its peak of 0.2198 stood well above the neighbouring evaluations, 0.2064 and 0.2089, a reminder that the maximum of a noisy validation curve flatters the chosen setting."
                        "\n\n"
                        "The learned item vectors are useful beyond prediction. The cosine between two items' vectors measures similarity in taste space, which supports 'more like this' lists, clustering of the catalogue and, through nearest-neighbour search, candidate retrieval for a two-stage pipeline. The build's explain method uses exactly these cosines to name the user's titles nearest to a recommendation, and labels the result post-hoc, because the score itself is a dot product with the user's vector, not a sum over those titles."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one stochastic gradient step",
                "body": (
                    "Take μ = 3.5, a user bias b_u = 0.3, an item bias b_i = −0.2, and rank-3 vectors p_u = (0.8, −0.4, 0.1) and q_i = (0.5, 0.2, −0.3). The dot product is 0.40 − 0.08 − 0.03 = 0.29, so the prediction is r̂ = 3.5 + 0.3 − 0.2 + 0.29 = 3.89. The user actually gave 3, so the error is e = 3 − 3.89 = −0.89."
                    "\n\n"
                    "Apply one update with η = 0.05 and λ = 0.1, using the old values throughout. The user bias becomes 0.3 + 0.05·(−0.89 − 0.03) = 0.2540 and the item bias −0.2 + 0.05·(−0.89 + 0.02) = −0.2435. The user vector becomes p_u + 0.05·(e·q_i − 0.1·p_u) = (0.7738, −0.4069, 0.1128), and the item vector q_i + 0.05·(e·p_u − 0.1·q_i) = (0.4619, 0.2168, −0.3030)."
                    "\n\n"
                    "The new prediction is 3.7455: one step has removed about 16% of the error, 0.1445 of the 0.89. Both biases fell, and the two vectors moved so that their dot product shrank. Repeated over millions of observed ratings, with the penalty pulling every parameter gently towards zero, these small corrections are the whole of the training algorithm."
                ),
            },
            "code": {
                "title": "Fit the observed entries, not a filled-in table",
                "source": _CODE_MF,
                "explanation": (
                    "On a simulated table with 8% of ratings observed, predicting the mean rating of 3.45 gives a held-out RMSE of 1.037. A rank-3 SVD of the zero-filled table is far worse, 3.343, because it reconstructs the zeros and pulls most predictions towards 0 on a 1-to-5 scale. Centring on the mean before the SVD gives 0.987, barely better than the mean, since every missing cell is now treated as average. Fitting the biased factorisation to the observed entries only, by gradient descent with an L2 penalty, gives 0.690."
                ),
            },
            "practice": [
                "In this lesson's code, raise the observed fraction from 8% to 30%, lower lr to 0.005 so that gradient descent stays stable with more observed entries, and rerun it. Which estimator improves most, and why does the zero-filled SVD stay poor?",
                "In Step 4 of the build notebook, add (64, 0.03) and (32, 0.1) to BPR_GRID and rerun tune_bpr. Report the best validation NDCG@10 and epoch of each setting, and whether the choice changes.",
                "Using the engine fitted in Step 7 of the build, find the five titles whose rows of engine.Q have the highest cosine with one title's row, and check how many of them share its genres.",
                "Derive the gradient of the regularised squared error with respect to q_i for one observed rating, and check your update against the worked example's numbers.",
            ],
            "build_step": 4,
        },
        # ── 5 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Alternating least squares",
            "definition": "Fixing item factors and solving a ridge regression for each user in closed form, then swapping the roles; every step lowers the regularised squared error and parallelises across users.",
            "application": "The implicit-feedback variant weights each pair by a confidence 1 + α·count and uses an algebraic shortcut so the cost grows with the number of interactions rather than the full matrix.",
            "pitfall": "Stopping on training loss: the objective keeps falling after ranking quality on held-out interactions has peaked, so monitor a ranking metric for early stopping.",
            "objectives": [
                "Derive the closed-form user update x_u = (YᵀCᵘY + λI)⁻¹ YᵀCᵘp_u from the weighted ridge objective.",
                "Show that YᵀCᵘY = YᵀY + Yᵀ(Cᵘ − I)Y makes the cost of a sweep grow with the number of interactions, and implement it, as als_user_step does in the lab notebook.",
                "Monitor a ranking metric across sweeps and stop when it peaks, not when the training loss stops falling.",
            ],
            "sections": [
                {
                    "title": "One half-step is a ridge regression",
                    "body": (
                        "The factorisation objective is hard because it multiplies two unknowns, x_u and y_i. Fix all the item vectors Y, though, and the objective splits into one independent problem per user, each of them an ordinary weighted ridge regression. For user u, with confidences collected in the diagonal matrix Cᵘ and preferences in the vector p_u:"
                        "\n\n"
                        "    minimise over x_u:   Σ_i c_ui · (p_ui − x_uᵀ y_i)² + λ · ‖x_u‖²"
                        "\n\n"
                        "Setting the gradient −2 Σ_i c_ui (p_ui − x_uᵀ y_i) y_i + 2λ x_u to zero gives a linear system with a closed-form solution:"
                        "\n\n"
                        "    (YᵀCᵘY + λI) · x_u = YᵀCᵘ p_u     so     x_u = (YᵀCᵘY + λI)⁻¹ YᵀCᵘ p_u"
                        "\n\n"
                        "The item step is the same formula with the roles of users and items swapped, which is why the lab notebook computes it by calling als_user_step on Rᵀ. Each half-step finds the exact minimum over one block of parameters with the other block held fixed, so the objective can never increase from one half-step to the next. Every user's problem is independent of every other user's, so a half-step parallelises perfectly across machines. The price is that alternating minimisation reaches a stationary point, not necessarily the best one, so the initialisation still matters."
                    ),
                },
                {
                    "title": "Implicit feedback: confidence and the shortcut",
                    "body": (
                        "Hu, Koren and Volinsky apply this scheme to implicit data, where the sum runs over every user-item pair: observed pairs have p_ui = 1 and confidence c_ui = 1 + α·r_ui, unobserved pairs have p_ui = 0 and confidence 1. Computed naively, YᵀCᵘY costs n·f² operations for each user, where n is the number of items, which for a large catalogue and many users is far too slow."
                        "\n\n"
                        "The shortcut rests on one observation: Cᵘ differs from the identity only on the items the user interacted with. So"
                        "\n\n"
                        "    YᵀCᵘY = YᵀY + Yᵀ(Cᵘ − I)Y = YᵀY + Σ_(i observed) (c_ui − 1) · y_i y_iᵀ"
                        "\n\n"
                        "YᵀY is computed once per half-step, and the correction for user u sums over their n_u observed items only, costing n_u·f². The right-hand side is just as sparse: YᵀCᵘp_u = Σ_(i observed) c_ui · y_i, since p_ui = 0 elsewhere. With N interactions in total, m users and n items, the user half-step costs about f²·N + f³·m operations and the item half-step about f²·N + f³·n, so a sweep grows linearly with the data instead of with the m·n cells of the full matrix. The lab notebook's als_user_step implements exactly this, with every count equal to 1, so that YᵀCᵘp_u becomes (1 + α)·Σ y_i."
                    ),
                },
                {
                    "title": "Tuning, stopping, and when ALS wins",
                    "body": (
                        "ALS has three hyperparameters: the rank f, the penalty λ and the confidence scale α. It has no learning rate, and a handful of sweeps is often enough, as in this lesson's code, which makes it pleasant to tune. Tune all three on a ranking metric over held-out interactions, because the training loss is the wrong guide: it is guaranteed to fall at every sweep, whether or not the recommendations are improving."
                        "\n\n"
                        "This lesson's code shows the gap. The loss falls at every sweep, from 29,500.0 after the first to 13,721.3 after the eighth, while held-out recall@10 peaks at 0.2532 in the third sweep and then drifts between 0.2413 and 0.2490. A rule that stopped when the loss flattened would run long past the useful point; a rule that tracked recall would stop at sweep 3."
                        "\n\n"
                        "Whether ALS, BPR or a neighbourhood method wins depends on the data. In the lab notebook's simulation, tuned ALS reached a test NDCG@10 of 0.277 against 0.216 for item-item and 0.107 for popularity. In the build's sparser log, with a burst of new releases at the end, BPR trailed a tuned item-item baseline on the test period. Neither result transfers automatically: compare against strong baselines on your own data, with the same split and the same metric."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one user's closed-form update",
                "body": (
                    "Take f = 2 and three items with vectors y_0 = (1.0, 0.5), y_1 = (0.2, 1.0) and y_2 = (0.6, 0.6). The user played item 0 twice and item 2 once, and never opened item 1. With α = 10 the confidences are c = (21, 1, 11) and the preferences p = (1, 0, 1). Use λ = 0.1."
                    "\n\n"
                    "The shared part is YᵀY = [[1.4, 1.06], [1.06, 1.61]]. The correction adds (21 − 1)·y_0y_0ᵀ = [[20, 10], [10, 5]] and (11 − 1)·y_2y_2ᵀ = [[3.6, 3.6], [3.6, 3.6]]; nothing is added for item 1. With the penalty, the system matrix is"
                    "\n\n"
                    "    A = YᵀCᵘY + λI = [[25.1, 14.66], [14.66, 10.31]]"
                    "\n\n"
                    "and the right-hand side is YᵀCᵘp_u = 21·y_0 + 11·y_2 = (27.6, 17.1). Solving gives x_u = (0.7721, 0.5607), and the predicted preferences Y·x_u = (1.0525, 0.7151, 0.7997)."
                    "\n\n"
                    "Item 0, the most confident positive, scores highest; item 2 comes second; the unobserved item 1 scores lowest, but not zero, because two factors cannot separate three items perfectly and its confidence weight of 1 makes its error cheap. Computing YᵀCᵘY directly over all three items gives the same matrix, as the shortcut promises."
                ),
            },
            "code": {
                "title": "The training loss keeps falling after recall has peaked",
                "source": _CODE_ALS,
                "explanation": (
                    "Implicit ALS with 30 factors, α = 20 and λ = 0.1 is trained on a simulated log with 20% of each user's interactions held out. The weighted training loss falls at every sweep, from 29,500.0 to 13,721.3, as the theory guarantees. Held-out recall@10 rises from 0.1298 to a peak of 0.2532 at the third sweep and then drifts between 0.2413 and 0.2490. Stopping on the loss would keep training long after the ranking stopped improving."
                ),
            },
            "practice": [
                "In section 5 of the lab notebook, record validation NDCG@10 after every sweep of als for factors=16 and reg=1.0, and find the sweep at which it peaks.",
                "Show by expanding the products that YᵀCᵘp_u = (1 + α)·Σ y_i over the observed items when every count is 1, as the lab notebook's hint states, and generalise the formula to counts r_ui.",
                "In this lesson's code, set alpha to 1 and then to 100 and compare the peak held-out recall@10. Explain the role of α in terms of how strongly unobserved pairs act as negatives.",
                "Count the floating-point operations of one ALS sweep with and without the shortcut for 1 million users, 100,000 items, 50 million interactions and f = 64.",
            ],
        },
        # ── 6 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Learning to rank",
            "definition": "Training on the order of items rather than on predicted scores, with pointwise, pairwise or listwise losses that reward placing relevant items above irrelevant ones.",
            "application": "Bayesian personalised ranking samples (user, positive, negative) triples from implicit data; gradient-boosted LambdaMART rankers are the common choice for re-ranking with rich features.",
            "pitfall": "Uniformly sampled negatives are too easy, so the model learns little; add popularity-aware or hard negatives that resemble what the user might actually choose.",
            "objectives": [
                "Distinguish pointwise, pairwise and listwise losses and say which quantity each one asks the model to get right.",
                "Derive the BPR gradient for the score p_uᵀq_i + b_i, implement it with np.add.at, and check it numerically, as in Step 4 of the build.",
                "Measure how informative sampled negatives are through the mean of σ(−x̂_uij), and explain why uniform negatives become too easy.",
            ],
            "sections": [
                {
                    "title": "Pointwise, pairwise and listwise losses",
                    "body": (
                        "A recommender is judged by the order of its list, yet many models are trained to predict a number for each item in isolation. That is the pointwise approach: regress the rating, or classify click versus no click with a log loss. It is simple and often effective, but it spends effort on errors that do not change the order, such as predicting 3.4 for an item rated 3, and none on whether the right items come first."
                        "\n\n"
                        "Pairwise losses look at two items at a time and penalise the model when it orders them wrongly. Bayesian personalised ranking is the standard pairwise loss for implicit data; RankNet uses the same logistic form for search results. A pairwise loss treats every misordered pair as equally bad, whether it sits at positions 1 and 2 or 501 and 502."
                        "\n\n"
                        "Listwise methods aim at the metric of the whole list. A softmax over the candidates trained with cross-entropy is one family; LambdaRank and its tree-based version LambdaMART are another: they weight the gradient of each pair by how much swapping the two items would change NDCG, so the training effort concentrates where users actually look, at the top."
                    ),
                },
                {
                    "title": "Bayesian personalised ranking",
                    "body": (
                        "Rendle and colleagues start from a weak assumption: a user prefers an item they interacted with to one they did not. For a triple (u, i, j), with i observed and j not, the model's margin is x̂_uij = x̂_ui − x̂_uj, and BPR maximises the log-likelihood that every such order is right, with a Gaussian prior that becomes an L2 penalty:"
                        "\n\n"
                        "    BPR-Opt = Σ_(u,i,j) ln σ(x̂_uij) − λ · ‖Θ‖²"
                        "\n\n"
                        "Replacing ln σ by a step function would give the number of correctly ordered pairs, which is what the area under the ROC curve counts, so BPR optimises a smooth version of AUC. For the score x̂_ui = p_uᵀq_i + b_i and g = σ(−x̂_uij), the gradient of −ln σ(x̂_uij) is −g·(q_i − q_j) for p_u, −g·p_u for q_i, +g·p_u for q_j, −g for b_i and +g for b_j, plus the penalty terms. Their LearnBPR algorithm samples triples uniformly with replacement and takes one stochastic step per triple, which mixes users and items far better than looping over each user's items in turn."
                        "\n\n"
                        "Step 4 of the build applies 256 such updates at once. The same user or item can appear in several triples of a batch, so the gradients must be accumulated with np.add.at; the build's check shows that dP[u] += … gives a relative error of 0.26 against central differences, while the correct version agrees to 2.5e-10."
                    ),
                },
                {
                    "title": "Negative sampling",
                    "body": (
                        "The factor g = σ(−x̂_uij) is the model's probability of ordering the pair wrongly, and it scales every update. Once a model has learned the basics, most uniformly sampled negatives are obscure items it already ranks far below anything the user chose, so g is close to zero and the step teaches almost nothing. In this lesson's code, after training with uniform negatives, 40.4% of fresh uniform triples have g below 0.05 and the mean of g is 0.136; with negatives drawn in proportion to popularity, the share falls to 29.3% and the mean rises to 0.194."
                        "\n\n"
                        "Several strategies make negatives more informative."
                        "\n\n"
                        "- Popularity-weighted sampling draws j with probability proportional to its count, often raised to a power between 0 and 1 to soften it."
                        "\n"
                        "- Hard-negative mining samples several candidates and keeps the one the model currently scores highest."
                        "\n"
                        "- In-batch negatives reuse the other positives in a mini-batch, which are drawn in proportion to popularity automatically."
                        "\n\n"
                        "Each has a cost. Harder negatives include more false negatives, items the user would have liked but has not met yet, and a model trained mostly against popular negatives learns to push popular items down unless the sampling is corrected for, as the two-tower lesson explains. Whichever sampler you choose, compare it with uniform sampling on the same validation protocol."
                    ),
                },
                {
                    "title": "Ranking with rich features",
                    "body": (
                        "Factor models learn from identities alone. The second stage of a production pipeline usually ranks a few hundred candidates with many more signals: the retrieval scores, the item's age and price, the user's recent activity, the time of day, the device, how often the item has already been shown to this user. Gradient-boosted trees trained with a LambdaMART objective are the common choice for this stage, because they handle heterogeneous features without much preparation and optimise a listwise metric directly."
                        "\n\n"
                        "The training data for such a ranker come from logged impressions: for each request, which items were shown and which were clicked. Those labels carry the biases of the system that produced them. Items in the first positions are clicked more because they are seen more, and items that were never shown have no labels at all. Treating a click as relevance and a non-click as irrelevance therefore teaches the ranker to copy the old ranking. Position-bias corrections and randomised impressions, discussed in the lesson on offline and online evaluation, are what make such labels usable."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one BPR step on one triple",
                "body": (
                    "Let p_u = (0.5, 0.2), q_i = (0.4, 0.1) with b_i = 0.1 for the item the user chose, and q_j = (0.3, 0.5) with b_j = 0.3 for a sampled negative. The scores are x̂_ui = 0.20 + 0.02 + 0.1 = 0.32 and x̂_uj = 0.15 + 0.10 + 0.3 = 0.55, so the margin x̂_uij = −0.23 is negative: the model currently prefers the wrong item. The loss is −ln σ(−0.23) = 0.8147, and g = σ(0.23) = 0.5572."
                    "\n\n"
                    "Take one step with learning rate 0.1 and no penalty. The user vector moves towards q_i − q_j = (0.1, −0.4): p_u becomes (0.5056, 0.1777). The positive item moves towards the user, q_i = (0.4279, 0.1111), and the negative away from it, q_j = (0.2721, 0.4889). The biases become b_i = 0.1557 and b_j = 0.2443."
                    "\n\n"
                    "The new margin is −0.0769, much closer to the right order after a single step. Compare a triple the model already gets right by a margin of 3: there g = σ(−3) = 0.0474, so the same learning rate moves every parameter 11.7 times less. That is the arithmetic behind the advice to look for harder negatives."
                ),
            },
            "code": {
                "title": "How informative are uniformly sampled negatives?",
                "source": _CODE_LTR,
                "explanation": (
                    "A BPR model trained with uniform negatives is probed with 20,000 fresh triples. Against uniform negatives the mean of σ(−x̂), the factor that scales every gradient, is 0.136, and 40.4% of triples have σ(−x̂) below 0.05: the model already orders them correctly by a wide margin, so they teach it almost nothing. Negatives drawn in proportion to popularity are harder: the mean rises to 0.194 and only 29.3% of triples are nearly uninformative."
                ),
            },
            "practice": [
                "In Step 4 of the build notebook, write a sampler that draws negatives in proportion to title popularity, with the same redraw rule for positives, retrain with the chosen settings, and compare validation NDCG@10 and catalogue coverage with uniform sampling.",
                "Using bpr_loss_and_grad and numerical_gradient from the build, construct a batch in which one title is the positive of one triple and the negative of another, and show that the check fails if either contribution is dropped.",
                "For the worked example's triple, count how many identical steps it takes until σ(−x̂) falls below 0.2, and explain why each step is smaller than the last.",
                "List the features you would give a LambdaMART re-ranker in the second stage of the build's pipeline in Step 5, and say which of them would leak information from the test period if built carelessly.",
            ],
            "build_step": 4,
        },
        # ── 7 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Two-tower retrieval",
            "definition": "Separate encoders map users and items into one vector space so relevance is a dot product, letting millions of precomputed item vectors be searched with approximate nearest-neighbour indexes.",
            "application": "Train with in-batch or sampled softmax, correct for the sampling distribution, and serve as the first stage of a retrieve-then-rank pipeline that narrows millions of items to hundreds.",
            "pitfall": "In-batch negatives penalise popular items more often than rare ones; without a log-frequency correction the model under-recommends them.",
            "objectives": [
                "Write the in-batch softmax loss for a batch of (user, item) pairs and the logQ-corrected logits s(u, j) − log q_j.",
                "Explain why item vectors can be precomputed and indexed for nearest-neighbour search, and what an approximate index trades away.",
                "Measure the ceiling that a retrieval stage sets with candidate recall@N, as Step 5 of the build does for its top 50 candidates.",
            ],
            "sections": [
                {
                    "title": "Two encoders, one space",
                    "body": (
                        "A two-tower model has a user encoder and an item encoder that never look at each other. The user tower turns whatever is known about the request, such as the user's id, recent history, location and time, into a vector u; the item tower turns an item's id and features into a vector v of the same length. Relevance is their dot product, or their cosine if both are normalised:"
                        "\n\n"
                        "    s(user, item) = u(user features)ᵀ · v(item features)"
                        "\n\n"
                        "That separation is the point of the design. Item vectors depend only on the items, so they can be computed in a batch job and stored in an index; at request time only the user tower runs, once, and the search for the items with the largest dot products does the rest."
                        "\n\n"
                        "Matrix factorisation is the special case in which each tower is a lookup table of id embeddings: the build's BPR model is a two-tower model with no features at all. Adding features to the towers is what lets the model handle items and users that have no interactions yet, because a brand-new item still has a genre, a description and a price. Covington, Adams and Sargin describe a production system of this shape, with a candidate-generation network feeding a separate ranking network."
                    ),
                },
                {
                    "title": "Training with a sampled softmax",
                    "body": (
                        "The natural objective treats retrieval as classification over the whole catalogue: maximise the softmax probability of the item the user actually chose. With millions of items, the denominator is too expensive to compute at every step, so it is estimated from a sample. The cheapest sample is already in memory: in a batch of B user-item pairs, each user's positive serves as a negative for the other B − 1 users. This in-batch softmax computes a B × B matrix of scores and applies cross-entropy along each row, with the positives on the diagonal."
                        "\n\n"
                        "The sample is not uniform. An item appears in a batch in proportion to its frequency q_j, so popular items are used as negatives far more often than rare ones, and the model learns to push them down. Without correction, the learned scores drift towards the true log-probabilities minus log q_j. Yi and colleagues correct for this by subtracting log q_j from each logit during training, with q_j estimated from the stream of training data:"
                        "\n\n"
                        "    s_c(u, j) = s(u, j) − log q_j"
                        "\n\n"
                        "The correction is used only in the training loss. At serving time the raw scores s(u, j) are ranked, and popular items regain the place their popularity earns them. This lesson's code shows both behaviours in the simplest possible setting."
                    ),
                },
                {
                    "title": "Serving: nearest-neighbour search and the two stages",
                    "body": (
                        "Finding the items with the largest dot products among millions is a maximum inner product search. Exact search scores every item and is too slow for a large catalogue at request time, so systems use approximate nearest-neighbour indexes: graph-based indexes that walk towards the query, inverted files that only scan the clusters nearest to it, and quantisation that compresses vectors so more of them fit in memory. Each trades a little recall of the exact top results for a large gain in speed, and the trade is measured as the share of the exact top k that the index returns."
                        "\n\n"
                        "Retrieval is the first of two stages. It narrows millions of items to a few hundred candidates, and a heavier ranking model orders those. The first stage sets a ceiling that nothing downstream can lift: an item it misses can never be shown. Step 5 of the build measures this ceiling as candidate recall@50, the share of each user's held-out titles that appear among their 50 candidates; it is 0.6209 on validation, while the final top 10 reaches a recall of 0.2979. Tune the number of candidates by watching that ceiling, not only the final metric."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how often popular items are used as negatives",
                "body": (
                    "Train with in-batch negatives and batches of B = 256 pairs. Item A accounts for 1% of all training interactions and item B for 0.01%. On average A appears in 256 × 0.01 = 2.56 pairs of every batch, and so serves as a negative for most users in it, while B appears in 0.0256 pairs, about once every 39 batches. A is used as a negative 100 times as often as B."
                    "\n\n"
                    "Suppose a user likes A and B exactly equally, so their true logits are both 2.0. Without correction, the model's logits settle near the true logit minus log q_j, up to a constant. The correction terms are −log 0.01 = 4.61 for A and −log 0.0001 = 9.21 for B, a difference of 4.61 nats. Setting B's learned logit at 2.00, A's ends near 2.00 − 4.61 = −2.61."
                    "\n\n"
                    "In a softmax over the two items, A then receives a share of 0.0099 instead of the 0.5 the user's taste deserves. A model trained this way would almost never retrieve A for this user, even though they would enjoy it as much as B. Subtracting log q_j from each logit during training removes exactly this distortion, and serving with the raw scores puts A back on equal terms with B."
                ),
            },
            "code": {
                "title": "The logQ correction in the simplest case",
                "source": _CODE_TWOTOWER,
                "explanation": (
                    "Eight items are the positive with frequencies 0.30 down to 0.02, and the in-batch negatives arrive with the same frequencies. Without the correction the learned logits stay at exactly 0 for every item: each gain an item makes as a positive is cancelled when it appears as a negative, so the model cannot tell an item chosen 30% of the time from one chosen 2% of the time. With the logits corrected by log q, they converge to the centred log-probabilities, 1.16 down to −1.54, against a target of 1.16 down to −1.55."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, compute candidate recall for N = 10, 25, 50 and 100 on the validation period and plot it against N. Where would you set N, and what does the curve say about the ceiling of any re-ranker?",
                "In this lesson's code, draw each batch's negatives uniformly over the items instead of reusing the positives, and train without the correction. What do the learned logits approximate now, and why?",
                "Write the B × B logit matrix of an in-batch softmax for a batch of four user-item pairs, mark the positives, and add the logQ correction to each column.",
                "Explain why the build's BPR model is a two-tower model with identity features only, and which features you would add to each tower to serve new titles without cold_item_factors from Step 6.",
            ],
            "build_step": 5,
        },
        # ── 8 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Sequential recommendation",
            "definition": "Predicting the next interaction from the order of a user's recent actions, using Markov chains, recurrent networks or self-attention over the session rather than an unordered history.",
            "application": "Session models serve anonymous users and short-term intent; train and test with a time-ordered split that predicts each user's latest interactions from earlier ones.",
            "pitfall": "Random splits let the model see a user's future while predicting the past, which inflates every metric; always split by time.",
            "objectives": [
                "Implement a per-user time split that holds out each user's latest interactions, as time_split does in Step 1 of the build, and say what it still leaks across users.",
                "Contrast a first-order Markov model with an unordered item-kNN model on data with drifting tastes, and quantify the gap with this lesson's code.",
                "Describe how recurrent and self-attention models encode a session, and why self-attention needs a causal mask during training while a recurrent network does not.",
            ],
            "sections": [
                {
                    "title": "Order carries information",
                    "body": (
                        "Most of the methods in this course treat a user's history as a set. Real behaviour has an order: someone who has just watched the first episode of a series wants the second, someone browsing hiking boots this morning is not looking for the novels they bought last year, and a listener's mood drifts across an evening. Sequential models predict the next interaction from the order of the recent ones."
                        "\n\n"
                        "The simplest is a first-order Markov chain, which estimates the probability of moving from the last item a to the next item b from counted transitions:"
                        "\n\n"
                        "    P(next = b | last = a) = count(a → b) / count(a → anything)"
                        "\n\n"
                        "Higher-order chains condition on several previous items, and factorised models combine a transition term with a user's long-term taste, so that sparse transition counts are smoothed by what similar transitions suggest."
                        "\n\n"
                        "This lesson's code shows how much order can matter. Tastes drift forward along a ring of 60 items. An item-kNN model that ignores order reaches a hit rate@5 of only 0.007 when asked for the next event, while a Markov model learned from other users' transitions reaches 0.705. When behaviour is sequential, a model that ignores order is not merely weaker; it is asking the wrong question."
                    ),
                },
                {
                    "title": "Recurrent and self-attention models",
                    "body": (
                        "Neural sequence models replace transition counts with a learned summary of the recent history. A recurrent network, often with gated recurrent units, reads the session one item at a time and updates a hidden state; the state after the last item is scored against every candidate's embedding to predict the next one. Session-based models of this kind need no user identity at all, which suits anonymous visitors and short-term intent."
                        "\n\n"
                        "Self-attention models, such as the SASRec model of Kang and McAuley, let each position attend directly to all earlier positions, with learned position embeddings to encode order. Attention weighs recent and relevant items adaptively: a long-ago purchase can still matter if it resembles the current context."
                        "\n\n"
                        "Both families are trained to predict every next item of every training sequence at once. A recurrent network is causal by construction: its state at position t has read only the items up to t. Self-attention sees the whole sequence at once, so it needs a causal mask: the output at position t may attend only to positions up to t, or the next item, its target, would be visible in its own input and the model would learn to copy it. At serving time the history ends at the present, so there is nothing to hide. Training typically uses a softmax over sampled or in-batch negatives, which brings back every sampling question from the two previous lessons."
                    ),
                },
                {
                    "title": "Splitting and evaluating by time",
                    "body": (
                        "Evaluation must ask the question the deployed system will face: given everything up to now, what comes next? Step 1 of the build holds out each user's latest positives, three for the test period and the three before them for validation, and keeps users with fewer than eight positives entirely in training. That split never shows a model a user's own future."
                        "\n\n"
                        "It does share other users' futures. Users' timelines overlap, so one user's training events can fall after another user's test period has begun. In the build, 74.1% of evaluated users' test periods start before day 165, yet 109 training positives fall after it, and 21 of the 60 titles released in the final fortnight have training positives, all of them from that late stretch. A single global cut-off date removes the leak, at the price of fewer test users and less training data for late joiners."
                        "\n\n"
                        "A random split is far worse, because it lets the model see the events on both sides of the one it must predict. In this lesson's code the same item-kNN model scores a hit rate@5 of 0.087 under a random split and 0.007 under the time split: the random split makes it look twelve times better than it is."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what a per-user split keeps and leaks",
                "body": (
                    "A user has nine positives, on days 2, 5, 9, 14, 20, 21, 30, 41 and 44. With the build's settings, three test and three validation positives and at least two left for training, the split is: training on days 2, 5 and 9; validation on days 14, 20 and 21; test on days 30, 41 and 44. A second user with only seven positives cannot spare eight, so all seven stay in training and that user is never evaluated."
                    "\n\n"
                    "Now look across users. A third user's training positives run from day 25 to day 60. When the first user's test events on days 30 to 44 are predicted, the model has learned from the third user's behaviour between days 30 and 60, including any title that became popular in that window. That is the global leak of a per-user split: small for a stable catalogue, larger when trends move fast."
                    "\n\n"
                    "A random split would be worse for the first user. It might put the day-30 event into training and the day-9 event into the test set, so the model would predict the past from the future, with the user's later tastes already in its history. In this lesson's code that mistake makes an order-blind model look twelve times better: 0.087 instead of 0.007."
                ),
            },
            "code": {
                "title": "Time splits, random splits and the value of order",
                "source": _CODE_SEQUENTIAL,
                "explanation": (
                    "Each user's taste drifts forward along a ring of 60 items. Item-kNN, which ignores order, scores a hit rate@5 of 0.087 under a random split, because the held-out event is surrounded by history on both sides. Under the time split, which asks for the next event, the same model falls to 0.007. A first-order Markov model learned from 1,000 other users' transitions reaches 0.705 on the time split: here the order of the history carries almost all of the signal."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, write a random split that holds out three validation and three test positives per user, rerun the item-item baseline of Step 3 on it, and compare validation NDCG@10 with the time split.",
                "Change this lesson's code so that tastes stay put: keep each user's position fixed and draw items around it. How do the three hit rates change, and what does that tell you about when sequence models are worth their cost?",
                "Using data['days'] and data['labels'] in the build, count the training positives that fall after the median day on which evaluated users' test periods begin. What does that overlap imply for a popularity feature computed from training data?",
                "Explain to a colleague why a self-attention model must mask future positions during training, and why the mask changes nothing at serving time.",
            ],
            "build_step": 1,
        },
        # ── 9 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Cold start",
            "definition": "Recommending for users or items with little or no interaction history, where collaborative signals are absent and the system must rely on content, context, popularity or exploration.",
            "application": "Combine content features in a hybrid model, ask a few onboarding questions, and reserve some exposure for new items with bandit exploration so they gather feedback.",
            "pitfall": "Evaluating only on users and items with long histories hides cold-start failures; report metrics separately by history length.",
            "objectives": [
                "Design a fallback chain for users with no history, with stated preferences, or with a few interactions, and evaluate each link on held-out newcomers, as Step 6 of the build does.",
                "Map a new item's content features to collaborative factors, by a genre-weighted average or a regression, and measure the gain with a ranking metric.",
                "Report metrics by history length and for cold items separately, and explain why an average over established users hides cold-start failures.",
            ],
            "sections": [
                {
                    "title": "Three kinds of cold",
                    "body": (
                        "Cold start comes in three forms, and each needs a different answer."
                        "\n\n"
                        "- A new user has no history. Popularity is the safe default; context such as the device, the country or the time of day narrows it; a few onboarding questions, such as favourite genres, narrow it further; and the first interactions can be used at once by item-based methods, which need no retraining to score from a history."
                        "\n"
                        "- A new item has no interactions. Only its content, such as genre, text, images or price, can place it, through a content-based or hybrid model, and only exposure can start collecting its feedback."
                        "\n"
                        "- A new system has neither, and starts from editorial choices and popularity until data accumulate."
                        "\n\n"
                        "Step 6 of the build turns the first form into an explicit chain, with its two weights tuned on validation newcomers, and Step 7 serves it through the API. On the 50 test newcomers, popularity alone reaches NDCG@10 of 0.0597; two genres named at sign-up give 0.0855; one revealed title, served by item-item from that history, 0.0945; three give 0.1174 and five 0.1437, close to the 0.1529 that BPR reaches for established users. With 50 users, only the gains from three and five titles have intervals that exclude zero, but five titles also beat popularity on each of three fresh simulated logs."
                    ),
                },
                {
                    "title": "Borrowing collaborative factors from content",
                    "body": (
                        "A factorisation model cannot score a new item, and it does worse than ignore one. An item with no positives is only ever sampled as a negative during BPR training, so its bias is pushed down: in the build, the BPR model of Step 4 gives the 40 titles with no training positive a mean bias of −1.38, against −0.23 for the rest, and the 29 validation targets that are such titles sit at a median rank of 300 among the roughly 386 titles a user has not seen."
                        "\n\n"
                        "The repair is to give a cold item factors borrowed from content. Step 6's cold_item_factors averages the factors and biases of the warm items, weighted by the cosine between genre vectors; a regression from content features to factors, fitted on the warm items, is the more general version; and a two-tower model with feature towers learns the map end to end. In this lesson's code, the genre-weighted average ranks a user's liked new items above the others with a mean AUC of 0.796, a ridge regression reaches 0.826, and random scores 0.494."
                        "\n\n"
                        "In the build the borrowed factors lift the median rank of the cold validation targets from 300 to 96, but overall NDCG@10 barely moves, from 0.2198 to 0.2201: a few genres say little about which new title a particular user will choose."
                    ),
                },
                {
                    "title": "Exploration for new items",
                    "body": (
                        "Content gives a new item a starting estimate; only exposure can correct it. If the system shows an item only when its estimate is already high, an item that starts too low is never shown, never collects the clicks that would raise its estimate, and stays buried. Reserving some exposure for learning breaks that circle."
                        "\n\n"
                        "Bandit algorithms make the reservation principled."
                        "\n\n"
                        "- ε-greedy shows a random or new item in a small fraction ε of slots."
                        "\n"
                        "- Upper-confidence methods add a bonus to items whose estimates are uncertain, so they are shown until the uncertainty shrinks."
                        "\n"
                        "- Thompson sampling draws a plausible click rate for each item from its posterior, for example a Beta distribution updated with clicks and non-clicks, and shows the item whose draw is highest."
                        "\n\n"
                        "Exploration has a cost, slots given to items that turn out to be poor, and a benefit, items found that would otherwise have stayed hidden. In the feedback-loop lesson's code, a greedy system shows only 18% of a 200-item catalogue and settles on items worth 0.330 in true click rate, while 10% random exploration reaches every item and settles on items worth 0.546. A boost for new items that decays with age is a common, cruder alternative."
                    ),
                },
                {
                    "title": "Reporting by history length",
                    "body": (
                        "Averages over all users are dominated by users with medium-length histories, and those are exactly the users any model serves best. Cold-start failures sit in the tails and disappear in the mean. Report results by segment, with the number of users in each and an interval, and report cold items separately."
                        "\n\n"
                        "The build's test period shows why. Overall, item-item leads BPR by 0.0101 in NDCG@10, 0.1630 against the three-seed mean of 0.1529. By history length the picture changes: for the 32 users with 2 to 5 positives BPR scores 0.101 against 0.088, and for the 86 users with 25 or more 0.095 against 0.090, but both paired intervals include zero. The gap comes from the 159 users with 6 to 11 positives, where item-item leads by 0.025 with an interval of [−0.041, −0.009]. Small segments make leads uncertain, which is itself worth reporting."
                        "\n\n"
                        "Cold items tell the same story more starkly. Of the 1,356 test targets, 60 are titles with no positive before the test period. Neither item-item nor plain BPR places a single one of them in a top 10; the engine, whose cold titles borrow factors through their genres, places 2. A report that gave only the overall NDCG would never reveal that the new releases were invisible."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: borrowing factors for a new title",
                "body": (
                    "A new title is tagged horror and thriller, and three warm titles have learned factors and biases. W1, horror, has q = (1.0, 0.2) and b = 0.4; W2, drama and thriller, has q = (0.6, −0.4) and b = −0.2; W3, comedy, has q = (−0.8, 0.5) and b = 0.1."
                    "\n\n"
                    "The genre cosines with the new title are 1/√2 = 0.7071 for W1, which shares one of its two genres and has only that one; 1/(√2·√2) = 0.5 for W2, which shares one genre out of two each; and 0 for W3. The weights sum to 1.2071, so the borrowed vector is"
                    "\n\n"
                    "    q_new = (0.7071·(1.0, 0.2) + 0.5·(0.6, −0.4)) / 1.2071 = (0.8343, −0.0485)"
                    "\n\n"
                    "and the borrowed bias is (0.7071·0.4 + 0.5·(−0.2)) / 1.2071 = 0.1515. W3 contributes nothing, because it shares no genre."
                    "\n\n"
                    "For a user with p_u = (0.9, 0.3), the new title now scores 0.9·0.8343 + 0.3·(−0.0485) + 0.1515 = 0.8878, a respectable score for someone whose vector leans the way horror titles do. Before the mapping, its bias alone would have been near the −1.38 that BPR gives never-seen titles in the build, far below anything this user would be shown. The borrowed estimate is only a starting point; the first real interactions should replace it."
                ),
            },
            "code": {
                "title": "Placing new items with content: averaging and regression",
                "source": _CODE_COLDSTART,
                "explanation": (
                    "One hundred items are released with genres but no interactions. Averaging the warm items' factors, weighted by genre cosine as the build's cold_item_factors does, ranks each user's liked new items above the others with a mean AUC of 0.796; a ridge regression from genres to factors does a little better, 0.826. Random scores give 0.494. Neither reaches the true factors, which here include a component that genres do not explain, but content turns a guess into a useful ranking."
                ),
            },
            "practice": [
                "In Step 6 of the build notebook, add a link to the chain for newcomers with exactly one known title that blends the history route with the genres route, and compare validation NDCG@10 with the history route alone on the validation newcomers.",
                "Replace cold_item_factors in the build with a ridge regression from genres to factors, fitted on the warm titles as in this lesson's code, and compare the median rank of the 29 cold validation targets with the 96 of the genre-weighted average.",
                "Using the integration section of the build, report recall@10 by history length with the number of users in each segment and a bootstrap interval for item-item minus BPR.",
                "Design a three-question onboarding flow for a music service, and say how you would test whether it beats popularity for new users.",
            ],
            "build_step": 6,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Ranking evaluation metrics",
            "definition": "Scores for a ranked list against held-out relevant items: precision and recall at k, mean average precision, mean reciprocal rank, and normalised discounted cumulative gain with log-discounted gains.",
            "application": "NDCG@k = DCG@k / IDCG@k with DCG@k = Σ (2^rel_i − 1) / log2(i + 1) handles graded relevance; report several metrics at the cut-offs the interface actually shows.",
            "pitfall": "Ranking each relevant item against 100 sampled negatives instead of the full catalogue can change which model wins; rank against all items or state the protocol.",
            "objectives": [
                "Compute precision@k, recall@k, AP@k, reciprocal rank and NDCG@k by hand for a ranked list with graded relevance.",
                "Implement an evaluation harness that ranks the full catalogue with seen items removed and averages per-user metrics, as Step 2 of the build does.",
                "Show with a constructed example how sampled metrics can reverse the comparison of two models, and state an evaluation protocol completely.",
            ],
            "sections": [
                {
                    "title": "Precision, recall, average precision and reciprocal rank",
                    "body": (
                        "For one user, let R be the set of held-out relevant items and rel_i = 1 if the item at position i is relevant. The set-based metrics count hits in the top k:"
                        "\n\n"
                        "    precision@k = (Σ_(i ≤ k) rel_i) / k"
                        "\n"
                        "    recall@k = (Σ_(i ≤ k) rel_i) / |R|"
                        "\n\n"
                        "Precision answers how much of the list is useful; recall answers how much of what the user wanted was found. In the build every evaluated user has exactly three held-out titles, so recall@10 is always 10/3 times precision@10 and the two rank models identically; they part ways when users hold out different numbers of items."
                        "\n\n"
                        "Average precision rewards putting the hits early. It averages precision@i over the positions i where a hit occurs, divided by the number of hits the list could have achieved:"
                        "\n\n"
                        "    AP@k = (1 / min(k, |R|)) · Σ_(i ≤ k) precision@i · rel_i"
                        "\n\n"
                        "The reciprocal rank is 1/i for the first relevant position i, and 0 if none appears in the list; it fits surfaces where only the first good item matters. Averaged over users, these give MAP@k and MRR. Every metric is computed per user and then averaged, so each user counts equally whether their history is long or short; users with no held-out items are skipped, because no list can be judged against an empty set."
                    ),
                },
                {
                    "title": "Discounted cumulative gain",
                    "body": (
                        "NDCG treats the list as a sequence of gains discounted by position. With gain g_i at position i:"
                        "\n\n"
                        "    DCG@k = Σ_(i=1..k) g_i / log2(i + 1)"
                        "\n"
                        "    NDCG@k = DCG@k / IDCG@k"
                        "\n\n"
                        "IDCG@k is the DCG of the best possible ordering, all relevant items first in decreasing order of gain, so NDCG lies between 0 and 1. The discount means a hit at position 1 is worth 1, at position 3 half as much, and at position 10 about 0.29."
                        "\n\n"
                        "Two conventions exist for the gain. The grade itself, g = rel, is the plain choice; g = 2^rel − 1 rewards highly relevant items much more strongly and is common in search and recommendation work. The two agree for binary relevance, which is what the build uses, and differ as soon as relevance has more than two levels: in the worked example below the same list scores 0.5266 with g = rel and 0.5518 with g = 2^rel − 1, and 0.4776 if the grades are ignored. Cumulated gain was formalised by Järvelin and Kekäläinen; whichever gain you use, say so, because NDCG values computed with different conventions cannot be compared."
                        "\n\n"
                        "Report the metric at the cut-offs the interface shows. A carousel of six titles on a phone and twelve on a television calls for NDCG@6 and NDCG@12, not a habitual @10."
                    ),
                },
                {
                    "title": "Protocols: full catalogue, sampled items, seen items",
                    "body": (
                        "A metric is only meaningful together with its protocol: which items are ranked, which are excluded, and which users are counted. Step 2 of the build ranks every title in the catalogue for every user with held-out items, removes the titles already in the user's history, breaks ties towards the lower index and averages over users."
                        "\n\n"
                        "A popular shortcut ranks each held-out item against a small random sample, often 100 items, and reports the hit rate among them. It is cheap, but it measures something different: whether the held-out item beats a handful of random, mostly obscure items, which a model can do while still placing it at rank 150 of the full catalogue. This lesson's code builds a case where the verdict reverses. Model A puts the item in the full top 10 for 28.9% of users and B never does, yet against 100 sampled items B's hit rate is 1.000 and A's 0.365."
                        "\n\n"
                        "The build's Exercise 1 shows a milder version on real model outputs: sampled hit rates are three times the full-catalogue recall for popularity, 0.3075 against 0.0981, and the gap between item-item and BPR shrinks from 0.0110 to 0.0007. Rank against all items, or state the sampling protocol exactly."
                    ),
                },
                {
                    "title": "Differences, noise and intervals",
                    "body": (
                        "Per-user metrics are extremely variable. With three held-out items, a user's recall@10 can only be 0, 1/3, 2/3 or 1, and NDCG is no smoother. Two models' means can therefore differ by chance, and a difference needs an interval before it means anything."
                        "\n\n"
                        "Because both models are scored on the same users, the right comparison is paired: compute each user's difference and resample users with replacement, recomputing the mean difference each time. Step 8 of the build implements this paired bootstrap. On validation, BPR leads item-item in NDCG@10 by +0.0051 with a 95% interval of [−0.0103, +0.0196]; on the test period, BPR trails by −0.0114 with an interval of [−0.0234, +0.0012]. Neither interval excludes 0, so neither period settles the question on its own. Pooling the per-user differences of four simulated logs, with users resampled within each log, does: BPR trails by 0.0099 with an interval of [−0.0162, −0.0038]. The validation lead was not a reliable guide."
                        "\n\n"
                        "Two more habits keep comparisons honest. Choose the metrics and cut-offs before looking at the results, and report several of them, because models can trade recall against early precision. And never tune anything on the test period: every setting in the build was tuned on validation data, and the test period was used once."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: five metrics for one list",
                "body": (
                    "A model returns ten titles, a to j. The user's held-out set has three titles: b with relevance grade 2, e with grade 1, and x, also grade 1, which the model did not return. So b sits at position 2, e at position 5, and |R| = 3."
                    "\n\n"
                    "In the top five there are two hits, so precision@5 = 2/5 = 0.40 and recall@5 = 2/3 = 0.6667. The first hit is at position 2, so the reciprocal rank is 0.50. Average precision collects precision at each hit, 1/2 at position 2 and 2/5 at position 5, and divides their sum by min(10, 3): AP@10 = (0.5 + 0.4)/3 = 0.3000."
                    "\n\n"
                    "With binary gains, DCG@10 = 1/log2(3) + 1/log2(6) = 0.6309 + 0.3869 = 1.0178. The ideal list puts three hits first, IDCG@10 = 1 + 0.6309 + 0.5 = 2.1309, so NDCG@10 = 0.4776. With the grade as the gain, DCG@10 = 2·0.6309 + 0.3869 = 1.6487 and IDCG@10 = 2 + 0.6309 + 0.5 = 3.1309, so NDCG@10 = 0.5266. With exponential gains 2^rel − 1, b is worth 3 and e and x are worth 1: DCG@10 = 3·0.6309 + 0.3869 = 2.2796 and IDCG@10 = 3 + 0.6309 + 0.5 = 4.1309, so NDCG@10 = 0.5518."
                    "\n\n"
                    "The graded versions are higher because the list placed the most relevant title second. Moving b to position 1 would raise all three."
                ),
            },
            "code": {
                "title": "Sampled metrics can reverse a comparison",
                "source": _CODE_METRICS,
                "explanation": (
                    "Model A puts the held-out item in the top 10 for 28.9% of users and anywhere for the rest; model B always ranks it between 20 and 200. On the full catalogue A wins clearly, recall@10 0.289 and NDCG@10 0.132 against 0 for B. Against 100 sampled items the verdict flips: B's hit rate@10 is 1.000 and A's 0.365, because a sample of 100 from 9,999 items contains on average only 0.19 to 1.99 of the 19 to 199 items that outrank B's item, far fewer than the ten it would take to push it out."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, add average_precision_at_k from the lab notebook's Exercise 1 to evaluate_lists and report MAP@10 for popularity, item-item and BPR on validation. Does it order the models as NDCG@10 does?",
                "Run the build's Exercise 1 with 250 sampled titles instead of 100. How close does each model's hit rate come to its full-catalogue recall, and does the order change?",
                "For the worked example's list, find a reordering of the top five that lowers NDCG@10 with exponential gains but leaves it unchanged with binary gains, and explain why no such reordering can raise it.",
                "For a carousel that shows six titles on a phone and twelve on a television, choose the metrics and cut-offs you would report, and justify each choice.",
            ],
            "build_step": 2,
        },
        # ── 11 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Offline and online evaluation",
            "definition": "Estimating value from logged interactions versus randomised experiments on live traffic, where the logs record only what the previous system chose to show and are biased by it.",
            "application": "Use offline metrics to shortlist candidates, inverse propensity weighting or interleaving to reduce logging bias, and an A/B test with guardrail metrics to decide.",
            "pitfall": "Optimising clicks alone rewards clickbait and position effects; pair engagement with long-term retention, diversity and complaint metrics.",
            "objectives": [
                "Estimate a new policy's click rate from logs with inverse propensity scoring, and explain the bias of the naive estimate and the variance of IPS.",
                "Plan an A/B test with a primary metric, guardrail metrics and a per-arm sample size for a stated minimum detectable effect.",
                "Write an offline report with accuracy, coverage, novelty and paired intervals, as Step 8 of the build does, and say which decisions it can and cannot support.",
            ],
            "sections": [
                {
                    "title": "What offline evaluation can and cannot tell you",
                    "body": (
                        "Offline evaluation replays history: hold out interactions, ask each model to predict them, and score the predictions. It is fast, cheap and repeatable, and it is the only way to compare dozens of candidates. But it measures agreement with what users did under the old system. Users could only interact with what that system showed them, so the logs cannot say how they would have reacted to a list they never saw. A model that recommends genuinely new things can be penalised offline for the very property that would help it online."
                        "\n\n"
                        "Offline differences are also noisy. In the build, BPR led item-item on validation by +0.0051 in NDCG@10 and trailed it on the test period by −0.0114, and both paired intervals contained 0; only pooling four simulated logs showed a small, real deficit of 0.0099. Offline results are evidence for shortlisting, not for deciding."
                        "\n\n"
                        "So use offline evaluation to remove clearly worse candidates and to diagnose behaviour, such as coverage, novelty, cold-start segments and the effect of re-ranking, and leave the decision to a randomised experiment. Step 8 of the build writes exactly such a report: accuracy with paired intervals, coverage and novelty for every model, results by history length, and a separate count for cold titles."
                    ),
                },
                {
                    "title": "Correcting for the logging policy",
                    "body": (
                        "When the logs record the probability π_0(a | x) with which the old policy chose each shown item a in context x, they can be reweighted to estimate how a new policy π would have done. Inverse propensity scoring averages each logged reward r, weighted by how much more or less often the new policy would have made the same choice:"
                        "\n\n"
                        "    V̂_IPS(π) = (1/n) · Σ_events π(a | x) / π_0(a | x) · r"
                        "\n\n"
                        "It is unbiased if π_0 gives a positive probability to every action π might take. Its weakness is variance: an action the old policy rarely took gets a huge weight. In this lesson's code the new policy's true click rate is 0.0915, the logs average 0.0348, and IPS recovers 0.0914; but with 1,000 events its standard deviation is 0.0347, and the largest weight is 16.7. Clipping the weights at 5 cuts the variance but biases the estimate down to 0.0495. Self-normalised IPS, which divides by the sum of the weights instead of n, is a common middle way."
                        "\n\n"
                        "Interleaving compares two rankers online with far less traffic than an A/B test: each user sees one list merged from both, and clicks are credited to the ranker that contributed the clicked item. It answers which ranker users prefer, not by how much a business metric would change."
                    ),
                },
                {
                    "title": "Online experiments and guardrails",
                    "body": (
                        "An A/B test randomises units, usually users, between the current system and the candidate, and compares metrics fixed in advance. Choose one primary metric that reflects lasting value, such as minutes watched per user over two weeks or the share of users who return, rather than clicks on the recommended items, which reward clickbait and the first position. Add guardrail metrics that must not get worse: complaints and hidden items, unsubscribes, diversity or coverage of what is shown, latency."
                        "\n\n"
                        "The sample size follows from the smallest effect worth detecting. For a rate p_1 in the control arm, a rate p_2 in the treatment arm, a significance level of 5% and a power of 80%:"
                        "\n\n"
                        "    n per arm ≈ (z_0.975 + z_0.8)² · (p_1(1 − p_1) + p_2(1 − p_2)) / (p_2 − p_1)²,   z_0.975 = 1.96, z_0.8 = 0.84"
                        "\n\n"
                        "Run the test for whole weeks, because behaviour differs between weekdays and weekends, and long enough for novelty effects to fade: users often click on anything new for a few days. Some effects, such as the narrowing that feedback loops cause, appear only over months; a small long-term holdout group that keeps the old system measures them."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: sizing a test for a new recommender",
                "body": (
                    "A streaming service considers replacing its item-item carousel with the engine built in this course. Offline, the engine is slightly less accurate, by 0.0122 to 0.0186 in NDCG@10 on the build's test period, but covers far more of the catalogue, so only an online test can say which serves users better. The primary metric is the share of users who finish a title they started from the carousel, currently 3.0%. The team decides that a relative lift of 5%, to 3.15%, is the smallest change worth shipping."
                    "\n\n"
                    "With a significance level of 5% and a power of 80%, (z_0.975 + z_0.8)² ≈ 7.849, and the formula gives"
                    "\n\n"
                    "    n ≈ 7.849 · (0.030·0.970 + 0.0315·0.9685) / 0.0015² ≈ 207,935"
                    "\n\n"
                    "users per arm, about 416,000 in total. If the team would only care about a 10% lift, to 3.3%, the requirement falls to 53,208 per arm, 3.91 times fewer: the sample size grows with the inverse square of the effect."
                    "\n\n"
                    "The plan also fixes the guardrails before the test starts: the rate of hidden or disliked recommendations must not rise, catalogue coverage of what is shown must not fall, and median latency must stay within budget. Because users react to novelty, the test runs for at least two full weeks, and the decision rule, ship if the primary metric improves significantly and no guardrail worsens, is written down before anyone looks at the results."
                ),
            },
            "code": {
                "title": "Inverse propensity scoring on simulated logs",
                "source": _CODE_OFFLINE,
                "explanation": (
                    "The old system showed item 0 half the time; the new policy favours items 3 and 4, which have the highest click rates. Its true click rate is 0.0915, but the logs average 0.0348, the old policy's value. Weighting each logged click by π_new/π_old recovers 0.0914, and clipping the weights at 5 biases the estimate down to 0.0495. The price of IPS is variance: with 1,000 logged events the estimate's standard deviation is 0.0347, falling to 0.0114 with 10,000; the largest weight is 16.7."
                ),
            },
            "practice": [
                "Extend the build's offline report in Step 8 with a paired bootstrap interval for catalogue coverage, resampling users, and say whether BPR's coverage advantage over item-item on the test period is clearly real.",
                "In this lesson's code, make the new policy put probability 0.9 on item 4 and 0.025 on each other item. How do the IPS estimate, its spread at 1,000 events and the largest weight change?",
                "Write an A/B test plan for replacing the build's item-item baseline with its engine: the unit of randomisation, the primary metric, two guardrails, the duration, and the sample size for a 3% relative lift on a 10% base rate.",
                "Name two ways a recommender can raise click-through while lowering long-term satisfaction, and the metric that would catch each.",
            ],
            "build_step": 8,
        },
        # ── 12 ────────────────────────────────────────────────────────────────────────
        {
            "title": "Feedback loops and popularity bias",
            "definition": "The cycle in which shown items collect the interactions later used for training, so popular items gain exposure and data while niche items starve and the model's view of preference narrows.",
            "application": "Track catalogue coverage, novelty and exposure concentration, such as a Gini coefficient, alongside accuracy, and add exploration or calibrated re-ranking to keep the loop healthy.",
            "pitfall": "Treating the interaction log as an unbiased sample of preferences when it is a record of what earlier models decided to show.",
            "objectives": [
                "Simulate a recommendation feedback loop and show how a greedy policy locks in early winners, using this lesson's code.",
                "Compute catalogue coverage, novelty and the Gini coefficient of exposure, as catalogue_coverage and mean_novelty do in Step 8 of the build.",
                "Compare exploration, popularity penalties and diversity re-ranking by what each changes: the diversity within each list or the exposure across the catalogue.",
            ],
            "sections": [
                {
                    "title": "How the loop closes",
                    "body": (
                        "A recommender shapes the data it will later learn from. Items it shows collect clicks and plays; items it does not show collect nothing. At the next retraining, the shown items look popular and well liked, the others look unpopular, and the new model shows the first group even more. Each turn of the loop narrows what the system knows, and preference that was never given a chance to appear is indistinguishable from absence of preference."
                        "\n\n"
                        "This lesson's code runs the loop. Two hundred items have true click rates drawn from a Beta(2, 8) distribution, and a system shows 100 users per round the five items with the highest estimated click rate, starting every item at the average. Items it happens to show early and that do reasonably well stay on top; the rest are never tried. After 50 rounds the greedy system has shown only 18% of the catalogue, its exposure Gini is 0.97, and its final top five has a mean true click rate of 0.330, while the best five available items are worth 0.573."
                        "\n\n"
                        "The loop also amplifies popularity bias in the data. Counts reward exposure as much as quality, so a model trained on them inherits the previous model's choices, which is why the logs should be read as a record of decisions, not as a sample of taste."
                    ),
                },
                {
                    "title": "Measuring concentration",
                    "body": (
                        "Three measures describe what a system shows, alongside how accurately it predicts."
                        "\n\n"
                        "- Catalogue coverage: the share of items that appear in at least one user's list. On the build's test period, popularity covers 5.8% of the catalogue, item-item 28.5% and BPR 53.2%."
                        "\n"
                        "- Novelty: the mean self-information −log2 p_i of recommended items, with p_i the item's share of interactions, smoothed so that unseen items stay finite. The same three models score 6.30, 6.85 and 7.23 bits; each extra bit means the recommended titles are, on a geometric average, half as popular."
                        "\n"
                        "- Exposure concentration: the Gini coefficient of how often each item is recommended, 0 when exposure is equal and close to 1 when a few items take it all."
                        "\n\n"
                        "For counts sorted in increasing order, x_1 ≤ … ≤ x_n, the Gini coefficient is"
                        "\n\n"
                        "    G = 2 · Σ_i i · x_i / (n · Σ_i x_i) − (n + 1) / n"
                        "\n\n"
                        "The lab notebook's Exercise 2 computes it for its three models: 0.92 for popularity, 0.79 for item-item and 0.58 for ALS. Track these measures over successive retrainings as well as across models: a coverage that shrinks release after release is the signature of a feedback loop."
                    ),
                },
                {
                    "title": "Remedies and what they change",
                    "body": (
                        "Remedies differ in what they act on, and a report should show which one it is."
                        "\n\n"
                        "- Exploration acts on the data. Showing random or uncertain items a small share of the time keeps every item measurable; in this lesson's code, 10% exploration reaches every item, lowers the exposure Gini from 0.97 to 0.87 and finds a top five worth 0.546 instead of 0.330."
                        "\n"
                        "- A popularity penalty acts on the whole catalogue. The build's Exercise 2 subtracts β·log(1 + n_i) from each score: β = 0.2 raises coverage from 0.482 to 0.608 for a 3.0% loss of validation NDCG@10."
                        "\n"
                        "- Diversity re-ranking acts within each list. MMR in Step 5 raises intra-list diversity from 0.690 to 0.772 for a 3.6% loss, but leaves coverage almost unchanged, 0.480 against 0.482."
                        "\n"
                        "- Calibrated re-ranking matches the mix of genres in each list to the mix in the user's history, so that a minority interest is not crowded out."
                        "\n"
                        "- Debiased training reweights logged interactions by inverse exposure propensities, as in the previous lesson."
                        "\n\n"
                        "Each costs some offline accuracy, because offline accuracy is measured on data the loop produced. Whether the cost is worth paying is a question for an online test with retention and satisfaction guardrails, not for the offline metric that the loop itself has biased."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a Gini coefficient and a rich-get-richer step",
                "body": (
                    "Two systems each make 100 recommendations across the same six items. System A shows them 50, 30, 10, 5, 3 and 2 times; system B shows them 20, 18, 17, 16, 15 and 14 times."
                    "\n\n"
                    "Sort A's counts in increasing order, 2, 3, 5, 10, 30, 50. The weighted sum Σ i·x_i is 1·2 + 2·3 + 3·5 + 4·10 + 5·30 + 6·50 = 513, so G = 2·513/(6·100) − 7/6 = 1.71 − 1.1667 = 0.5433. For B the sorted counts 14, 15, 16, 17, 18, 20 give Σ i·x_i = 370 and G = 740/600 − 7/6 = 0.0667. A gives half of all its exposure to one item; B spreads it almost evenly."
                    "\n\n"
                    "Now look at what A's exposure does to the next round of training data. Suppose A's most shown item has a click rate of 5% and its least shown a click rate of 10%. The first collects about 50 × 0.05 = 2.5 clicks and the second 2 × 0.10 = 0.2. A model that ranks items by click counts will put the worse item first again, with even more confidence, and the better item will fall further behind. Dividing by exposure would correct the estimate, but only if the second item is shown often enough to measure it, which is the case for exploration."
                ),
            },
            "code": {
                "title": "A greedy recommender locks in its early choices",
                "source": _CODE_FEEDBACKLOOP,
                "explanation": (
                    "Two hundred items have true click rates drawn from Beta(2, 8), and each of 100 users per round is shown the five items with the best estimated click rate. Without exploration the system shows only 18% of the items over 50 rounds, exposure is concentrated with a Gini of 0.97, and its final top five has a mean true click rate of 0.330 against the best possible 0.573. Showing random items 10% of the time reaches every item, lowers the Gini to 0.87 and finds a top five worth 0.546."
                ),
            },
            "practice": [
                "In the build's Exercise 2, add the Gini coefficient of the top-10 exposure counts (the lab notebook's exposure_gini) to the printout, and report how it changes with β.",
                "In this lesson's code, replace ε-greedy exploration with an optimistic start, every item beginning at 1 click in 2 shows, and report coverage, the Gini coefficient and the final top-five appeal.",
                "Using the build's integration results, compare the novelty of the item-item and BPR lists on the test period, 6.85 and 7.23 bits, and say what the difference means for how popular their recommended titles are.",
                "Describe how you would detect from logs alone that a recommender's training data have narrowed over successive retrainings.",
            ],
            "build_step": 8,
        },
    ],
    "references": [
        {"title": "Koren, Bell and Volinsky (2009), Matrix Factorization Techniques for Recommender Systems", "url": "https://doi.org/10.1109/MC.2009.263"},
        {"title": "Hu, Koren and Volinsky (2008), Collaborative Filtering for Implicit Feedback Datasets", "url": "https://doi.org/10.1109/ICDM.2008.22"},
        {"title": "Rendle et al. (2009), BPR: Bayesian Personalized Ranking from Implicit Feedback", "url": "https://arxiv.org/abs/1205.2618"},
        {"title": "Covington, Adams and Sargin (2016), Deep Neural Networks for YouTube Recommendations", "url": "https://doi.org/10.1145/2959100.2959190"},
        {"title": "Yi et al. (2019), Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations", "url": "https://doi.org/10.1145/3298689.3346996"},
        {"title": "Kang and McAuley (2018), Self-Attentive Sequential Recommendation", "url": "https://arxiv.org/abs/1808.09781"},
        {"title": "Järvelin and Kekäläinen (2002), Cumulated Gain-Based Evaluation of IR Techniques", "url": "https://doi.org/10.1145/582415.582418"},
        {"title": "Dive into Deep Learning, recommender systems (free book)", "url": "https://d2l.ai/chapter_recommender-systems/index.html"},
        {"title": "Google Machine Learning: recommendation systems course", "url": "https://developers.google.com/machine-learning/recommendation"},
    ],
    "capstone": {
        "title": "A recommendation engine with an honest evaluation",
        "brief": "Build a recommender for a public interaction dataset such as MovieLens: a popularity baseline, a neighbourhood model and a learned model inside a retrieve-and-rank pipeline, evaluated with a time-based split on the full catalogue, plus an analysis of coverage, popularity bias and cold start and a plan for the online test.",
        "deliverables": [
            "A versioned interaction dataset in the Data Science Studio with a time-based train, validation and test split",
            "Popularity and item-item baselines and at least one learned model, such as ALS or a two-tower network, with tuned hyperparameters and recorded seeds",
            "Precision@k, recall@k, NDCG@k and MRR ranked against the full catalogue, with confidence intervals across users",
            "A bias and cold-start analysis (coverage, exposure concentration, metrics by history length) and an A/B test plan with a primary metric, guardrails and sample size",
        ],
        "rubric": [
            "No future interaction leaks into training or candidate generation",
            "Learned models are compared with strong simple baselines on identical candidates and users",
            "Beyond-accuracy metrics are reported and interpreted, not only listed",
            "The experiment plan is powered for the effect size that would change the decision",
        ],
    },
    "ethical_note": (
        "Recommenders decide what people see, read and buy. They can amplify popular and polarising content, "
        "exploit compulsive engagement and reveal sensitive traits from behaviour. Measure exposure and "
        "long-term wellbeing alongside engagement, minimise and protect interaction logs, and give people "
        "controls over what is used about them."
    ),
    "notebook_title": "Matrix factorisation, ALS and ranking metrics from scratch",
    "notebook_authored": True,
    "notebook_description": (
        "Simulates an implicit-feedback log of 300 users and 200 items with a time-based split, implements precision, recall, NDCG and reciprocal rank, and compares a popularity baseline, item-item cosine similarity and implicit ALS tuned on a validation period; it ends with catalogue coverage and the zero vector ALS gives a brand-new user, and the exercises add MAP@k and an exposure Gini coefficient."
    ),
    "from_scratch": {
        "title": "Build a recommendation engine with an honest offline evaluation",
        "summary": (
            "You build a complete recommender with nothing but NumPy, from the raw log of a simulated streaming service to an engine with fit, recommend and explain: implicit positives and a per-user time split, an evaluation harness that ranks the full catalogue, popularity and item-item baselines, matrix factorisation trained with Bayesian personalised ranking and a numerically checked gradient, candidate generation with diversity re-ranking, cold start through genre profiles and a fallback chain, and an offline report with coverage, novelty and paired intervals."
            "\n\n"
            "Writing each piece yourself is how you learn where recommender results go wrong: a split that leaks the future, seen items left in the ranking, a gradient that drops repeated indices, a new title buried because it was only ever a negative, a validation win that does not survive the test. You need NumPy, the derivative of the logistic function, and the lessons on implicit feedback, matrix factorisation, learning to rank and ranking metrics."
        ),
        "notebook": {
            "path": "recommendation-systems/build_from_scratch.ipynb",
            "title": "Build it from scratch: a recommendation engine with an honest offline evaluation",
            "description": (
                "A guided NumPy notebook in eight steps with 19 functions and one class to write, each checked against a hidden reference: a per-user time split, a full-catalogue evaluation harness, popularity and item-item baselines, BPR with a numerical gradient check, MMR re-ranking, cold start, a Recommender API and an offline report, ending with one look at the test period, three fresh training seeds and three fresh simulated logs."
            ),
        },
        "estimated_minutes": 210,
        "steps": [
            {
                "title": "Implicit positives, id indexing and a time-based split",
                "goal": (
                    "Keep views of at least 30 seconds as positives, map raw string ids to matrix indices, and hold out each user's latest positives for validation and test, with 100 users kept out of training as newcomers."
                ),
                "you_write": [
                    "index_ids(values)",
                    "time_split(users, days, n_val, n_test, min_train)",
                ],
                "check": (
                    "11,362 of the 13,114 events are positives; the split gives 6,740 training, 1,356 validation and 1,356 test positives for 452 evaluated users, and 40 titles have no training positive."
                ),
            },
            {
                "title": "An evaluation harness on the full catalogue",
                "goal": (
                    "Rank every title for every user with held-out items, remove the titles they already have, and average recall@10 and NDCG@10 over users, so that every model faces the same test."
                ),
                "you_write": [
                    "top_k_unseen(scores, seen, k)",
                    "recall_at_k(ranked, relevant, k)",
                    "ndcg_at_k(ranked, relevant, k)",
                ],
                "check": (
                    "Random scores reach a validation recall@10 of 0.0265 and NDCG@10 of 0.0187; the recall is close to the chance level of 10/386 ≈ 0.026, since an evaluated user has about 386 unseen titles."
                ),
            },
            {
                "title": "Baselines: popularity and item-item cosine",
                "goal": (
                    "Build the two baselines every learned model must beat, and tune the item-item shrinkage on the validation period as carefully as any other model."
                ),
                "you_write": ["popularity_scores(R)", "item_cosine_similarity(R, shrink)"],
                "check": (
                    "Popularity reaches a validation NDCG@10 of 0.1169; item-item reaches 0.2055 without shrinkage and 0.2147 with shrinkage 5, the best of 0, 5, 10 and 25."
                ),
            },
            {
                "title": "Matrix factorisation trained with BPR",
                "goal": (
                    "Sample (user, positive, negative) triples, implement the BPR loss and its gradient with correct accumulation over repeated indices, check it numerically, and tune the rank and penalty with early stopping on validation NDCG."
                ),
                "you_write": [
                    "sample_triples(pos_users, pos_items, R, n, rng)",
                    "bpr_loss_and_grad(P, Q, b, triples, reg)",
                    "numerical_gradient(f, x, eps=1e-6)",
                ],
                "check": (
                    "The gradients agree with central differences to relative errors of 2.5e-10, 2.4e-10 and 4.6e-10, while dP[u] += gives 0.26; the best setting, 32 factors with penalty 0.03, reaches a validation NDCG@10 of 0.2198 at epoch 50."
                ),
            },
            {
                "title": "Candidate generation and re-ranking",
                "goal": (
                    "Retrieve the top 50 unseen titles by BPR score, measure the ceiling they set, and re-rank them with maximal marginal relevance, choosing λ on validation by an explicit rule."
                ),
                "you_write": [
                    "mmr_rerank(candidates, relevance, similarity, k, lam)",
                    "intra_list_diversity(items, similarity)",
                ],
                "check": (
                    "Candidate recall@50 is 0.6209; λ = 0.8 raises intra-list diversity from 0.690 to 0.772 for a 3.6% loss of validation NDCG@10, the most diversity the 95% rule allows."
                ),
            },
            {
                "title": "Cold start: genre profiles and a fallback chain",
                "goal": (
                    "Score titles from genre profiles, give titles with no positives factors borrowed through their genres, and serve users without a trained vector through history, stated genres or popularity, with the chain's two weights tuned on validation newcomers."
                ),
                "you_write": [
                    "genre_profile(items, item_genres)",
                    "content_scores(profile, item_genres)",
                    "cold_item_factors(Q, b, item_genres, cold)",
                    "fallback_scores(history, stated, S, popularity, item_genres, content_weight, genre_weight)",
                ],
                "check": (
                    "BPR gives the 40 cold titles a mean bias of −1.38 against −0.23; borrowed factors lift the median rank of the 29 cold validation targets from 300 to 96; the grid picks w_c = 0.1 and w_g = 0.5, and validation newcomers go from NDCG@10 0.0583 with popularity to 0.0724 with sign-up genres and 0.0885 with one title."
                ),
            },
            {
                "title": "A recommender API: fit, recommend and explain",
                "goal": (
                    "Put every piece behind fit, recommend and explain, working with raw ids, routing unknown users through the fallback chain, and labelling each explanation as exact or post-hoc."
                ),
                "you_write": [
                    (
                        "Recommender (write recommend(user, k=10, history=(), genres=()) and explain(user, item, history=(), genres=()); __init__, fit and _request are given)"
                    ),
                ],
                "check": (
                    "Your class matches the reference on a known user, a newcomer with a history that includes an unknown id, a newcomer with only sign-up genres and a newcomer with nothing; the engine fitted on the training period knows 500 users."
                ),
            },
            {
                "title": "An offline report",
                "goal": (
                    "Report accuracy together with catalogue coverage, novelty and a paired bootstrap interval for the difference between two models, before looking at the test period once."
                ),
                "you_write": [
                    "catalogue_coverage(lists, n_items)",
                    "mean_novelty(lists, item_counts)",
                    "paired_bootstrap(a, b, n_resamples=2000, seed=0)",
                ],
                "check": (
                    "On validation BPR leads item-item by +0.0051 NDCG@10 with a 95% interval of [−0.0103, +0.0196]; coverage is 0.058 for popularity, 0.323 for item-item and 0.482 for BPR."
                ),
            },
        ],
        "outcome": (
            "A working recommendation engine written from scratch. On the test period a tuned item-item baseline reached NDCG@10 of 0.1630, against 0.1529 for BPR (mean of three fresh seeds) and 0.1485 for the engine with re-ranking; pooled over four simulated logs, BPR trailed item-item by 0.0099 (95% interval −0.0162 to −0.0038), yet it covered 53% of the catalogue against 29%, and only the engine placed cold titles in a top 10."
        ),
    },
}
