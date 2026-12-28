"""Course 57: Language Models from Scratch.

See ``datascience.academy.ml_courses`` for the lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_PERPLEXITY = r'''import math
from collections import Counter

train = "the cat sat on the mat . the dog sat on the log . the cat saw the dog ."
test = "the dog sat on the mat ."

def add_one_nll(train_tokens, test_tokens, order):
    """Total NLL (nats) of an add-one unigram (order 1) or bigram (order 2) model."""
    vocab = set(train_tokens) | set(test_tokens)
    grams = Counter(zip(*[train_tokens[i:] for i in range(order)]))
    contexts = Counter(train_tokens[:len(train_tokens) - order + 1]) if order == 2 else None
    nll = 0.0
    for i in range(order - 1, len(test_tokens)):
        gram = tuple(test_tokens[i - order + 1:i + 1])
        denominator = contexts[gram[0]] if order == 2 else len(train_tokens)
        nll -= math.log((grams[gram] + 1) / (denominator + len(vocab)))
    return nll, len(test_tokens) - order + 1

for name, split, order in [("word unigram", str.split, 1), ("character bigram", list, 2)]:
    nll, n = add_one_nll(split(train), split(test), order)
    print(f"{name:16s}: {n:2d} predictions, perplexity {math.exp(nll / n):6.3f}, "
          f"{nll / math.log(2) / len(test):.3f} bits per character")

probs = [0.9, 0.5, 0.01]                        # perplexity is a geometric mean, ruled by the worst case
print(f"perplexity of 0.9, 0.5, 0.01: {math.exp(-sum(map(math.log, probs)) / 3):.2f}; "
      f"1 / arithmetic mean = {3 / sum(probs):.2f}")
'''

_CODE_BPE = r'''from collections import Counter

english = ("the farmer walks to the market in the morning and the farmer sells the bread . "
           "the children walk to the school and the teacher reads to the children . ") * 3
spanish = "el granjero camina al mercado por la mañana y vende el pan ."
def merge(word, pair):
    out, i = [], 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            out.append(word[i] + word[i + 1]); i += 2
        else:
            out.append(word[i]); i += 1
    return tuple(out)
words, merges = Counter(tuple(w) + ("_",) for w in english.split()), []
for _ in range(60):                              # learn 60 merges from the English text only
    pairs = Counter()
    for word, count in words.items():
        for pair in zip(word, word[1:]):
            pairs[pair] += count
    best = min(pairs, key=lambda p: (-pairs[p], p))
    merges.append(best)
    words = Counter({merge(w, best): c for w, c in words.items()})
print("first merges:", ["".join(m) for m in merges[:8]])
for name, text in [("English", "the farmer walks to the market in the morning and sells the bread ."), ("Spanish", spanish)]:
    tokens = []
    for w in text.split():
        symbols = tuple(w) + ("_",)
        for pair in merges:
            symbols = merge(symbols, pair)
        tokens += symbols
    print(f"{name}: {len(text)} characters -> {len(tokens)} tokens ({len(text) / len(tokens):.2f} characters per token)")
'''

_CODE_NGRAM = r'''import math
from collections import Counter
train = ["the river runs past the mill", "the children walk to the river", "the mill turns in the morning",
         "the children watch the mill", "the river is cold in the morning"]
held_out = ["the children walk past the river", "the river turns the mill"]
vocab = sorted({w for s in train for w in s.split()} | {"</s>", "<unk>"})
bigrams, contexts, nexts = Counter(), Counter(), Counter()
for s in train:
    words = ["<s>"] + s.split() + ["</s>"]
    for v, w in zip(words, words[1:]):
        bigrams[v, w] += 1; contexts[v] += 1; nexts[w] += 1
N, V = sum(nexts.values()), len(vocab)
def add_k(v, w, k):
    return (bigrams[v, w] + k) / (contexts[v] + k * V) if contexts[v] + k * V else 0.0
def interpolated(v, w, lam):
    ml = bigrams[v, w] / contexts[v] if contexts[v] else 0.0
    return lam * ml + (1 - lam) * (nexts[w] + 1) / (N + V)
def perplexity(prob, setting):
    logs = []
    for s in held_out:
        words = ["<s>"] + [w if w in vocab else "<unk>" for w in s.split()] + ["</s>"]
        for v, w in zip(words, words[1:]):
            p = prob(v, w, setting)
            logs.append(math.log(p) if p > 0 else -math.inf)
    return math.exp(-sum(logs) / len(logs))
print(f"unsmoothed (k = 0): {perplexity(add_k, 0.0)}")
for k in (0.01, 0.1, 1.0):
    print(f"add-k, k = {k:4}: held-out perplexity {perplexity(add_k, k):6.3f}")
for lam in (0.5, 0.8, 0.95):
    print(f"interpolation, lambda = {lam}: held-out perplexity {perplexity(interpolated, lam):6.3f}")
'''

_CODE_NEURAL = r'''import numpy as np

# Every animal "runs", "sleeps" and "eats" in training, except that "dog runs" never occurs.
pairs_w = [(n, v) for n in ("cat", "dog", "fox", "cow") for v in ("runs", "sleeps", "eats") if (n, v) != ("dog", "runs")]
pairs_w += [("bird", "sings"), ("bird", "flies")]
vocab = sorted({w for pair in pairs_w for w in pair})
ix = {w: i for i, w in enumerate(vocab)}
pairs = np.array([(ix[a], ix[b]) for a, b in pairs_w])
V = len(vocab)

def train(d, weight_decay, steps=2000, lr=0.5):
    rng = np.random.default_rng(0)
    E, W = rng.normal(0, 0.1, (V, d)), rng.normal(0, 0.1, (d, V))
    for _ in range(steps):                        # full-batch gradient descent on cross-entropy
        h = E[pairs[:, 0]]
        p = np.exp(h @ W - (h @ W).max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        g = p.copy(); g[np.arange(len(pairs)), pairs[:, 1]] -= 1; g /= len(pairs)
        dE = np.zeros_like(E); np.add.at(dE, pairs[:, 0], g @ W.T)
        W, E = W - lr * (h.T @ g + weight_decay * W), E - lr * (dE + weight_decay * E)
    def prob(noun, verb):
        z = E[ix[noun]] @ W
        return np.exp(z[ix[verb]] - z.max()) / np.exp(z - z.max()).sum()
    return prob

def add_one(noun, verb):                         # counts with add-one smoothing, for comparison
    seen = [b for a, b in pairs_w if a == noun]
    return (seen.count(verb) + 1) / (len(seen) + V)

flexible, constrained = train(d=2, weight_decay=0.0), train(d=1, weight_decay=0.01)
for noun, verb in [("cat", "runs"), ("dog", "runs"), ("dog", "sings")]:
    print(f"P({verb:5s} | {noun}): d=2, no decay {flexible(noun, verb):.3f} | d=1, decay {constrained(noun, verb):.3f}"
          f" | add-one counts {add_one(noun, verb):.3f}")
'''

_CODE_ATTENTION = r'''import numpy as np

def attention(Q, K, V, causal):
    T, d = Q.shape
    scores = Q @ K.T / np.sqrt(d)
    if causal:
        scores = np.where(np.tril(np.ones((T, T), dtype=bool)), scores, -np.inf)
    w = np.exp(scores - scores.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return w @ V, w

# A "model" whose query at position i looks for the key of position i + 1:
# nothing but the causal mask stops it from copying the token it must predict.
rng = np.random.default_rng(0)
T, vocab_size = 12, 20
tokens = rng.integers(0, vocab_size, T)
K = np.eye(T) * 8.0                               # keys: a sharp code for each position
Q = np.roll(K, -1, axis=0)                        # row i asks for position i + 1
V = np.eye(vocab_size)[tokens]                    # values: the tokens, one-hot
for causal in (False, True):
    out, w = attention(Q, K, V, causal)
    accuracy = np.mean(out[:-1].argmax(axis=1) == tokens[1:])    # predict token i + 1 at position i
    print(f"causal={causal!s:5s}: next-token accuracy {accuracy:.0%}, "
          f"weight on later positions {np.triu(w, 1).sum(axis=1).mean():.3f} on average")
'''

_CODE_BLOCK = r'''import numpy as np

rng = np.random.default_rng(0)
d, depth = 64, 48
Ws = [rng.normal(0, 0.7 / np.sqrt(d), (d, d)) for _ in range(depth)]
x0 = rng.normal(size=(8, d))

def forward(x, residual):
    outputs = []
    for W in Ws:
        y = np.tanh(x @ W)
        outputs.append(y)
        x = x + 0.2 * y if residual else y
    return x, outputs

def gradient_norms(residual):
    """Norm of d sum(output) / d (input of each layer), from the last layer back to the first."""
    out, outputs = forward(x0, residual)
    g, norms = np.ones_like(out), []
    for W, y in zip(reversed(Ws), reversed(outputs)):
        branch = (g * (1 - y ** 2)) @ W.T
        g = g + 0.2 * branch if residual else branch
        norms.append(np.linalg.norm(g))
    return out, norms

for residual in (False, True):
    out, norms = gradient_norms(residual)
    print(f"residual={residual!s:5s}: gradient norm 1, 12, 24 and 48 layers below the top "
          + ", ".join(f"{norms[i]:.1e}" for i in (0, 11, 23, 47)) + f"; output std {out.std():.3f}")
'''

_CODE_POSITION = r'''import numpy as np

rng = np.random.default_rng(0)
T, d = 5, 8
X = rng.normal(size=(T, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))

def attention(X):                          # no mask, no positions
    S = (X @ Wq) @ (X @ Wk).T / np.sqrt(d)
    A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    return A @ (X @ Wv)

perm = np.array([3, 0, 4, 1, 2])
same = np.allclose(attention(X[perm]), attention(X)[perm])
print("permuting the input only permutes the output:", same)

def rotate(v, position, base=10000.0):
    """Rotary embedding: rotate each pair of features by an angle proportional to the position."""
    v = v.copy()
    for i in range(0, len(v), 2):
        angle = position / base ** (i / len(v))
        c, s = np.cos(angle), np.sin(angle)
        v[i], v[i + 1] = c * v[i] - s * v[i + 1], s * v[i] + c * v[i + 1]
    return v

q, k = rng.normal(size=d), rng.normal(size=d)
for m, n in [(3, 1), (10, 8), (500, 498), (7, 1)]:
    print(f"query at {m:3d}, key at {n:3d} (offset {m - n}): score {rotate(q, m) @ rotate(k, n):+.4f}")
'''

_CODE_SCALING = r'''import numpy as np

def true_loss(compute):                          # made up: an irreducible floor of 1.7 plus a power law
    return 1.7 + 400.0 * compute ** -0.15

rng = np.random.default_rng(0)
measured_c = np.logspace(15, 18, 7)              # the range that was actually measured
measured = true_loss(measured_c) * np.exp(rng.normal(0, 0.005, measured_c.size))

slope, intercept = np.polyfit(np.log(measured_c), np.log(measured), 1)   # pure power law: a straight line in log-log
pure = lambda c: np.exp(intercept) * c ** slope

best = None                                      # floor + power law: scan the floor, fit the rest
for floor in np.linspace(0.0, measured.min() - 0.01, 300):
    s, i = np.polyfit(np.log(measured_c), np.log(measured - floor), 1)
    error = np.sum((floor + np.exp(i) * measured_c ** s - measured) ** 2)
    if best is None or error < best[0]:
        best = (error, floor, s, i)
_, floor, s, i = best
with_floor = lambda c: floor + np.exp(i) * c ** s
print(f"pure power law: exponent {slope:.3f} | floor + power law: floor {floor:.2f}, exponent {s:.3f}")
for c in (1e18, 1e21, 1e24, 1e27):
    print(f"compute {c:.0e}: true loss {true_loss(c):.3f}, pure power law {pure(c):.3f}, floor + power law {with_floor(c):.3f}")
'''

_CODE_DECODING = r'''import itertools

# A tiny model of two-word continuations: first-word probabilities, then second-word probabilities.
first = {"a": 0.4, "b": 0.35, "c": 0.25}
second = {"a": {"x": 0.35, "y": 0.35, "z": 0.3},          # after "a" the model is unsure
          "b": {"x": 0.9, "y": 0.05, "z": 0.05},          # after "b" it is sure
          "c": {"x": 0.5, "y": 0.5, "z": 0.0}}
prob = lambda seq: first[seq[0]] * second[seq[0]][seq[1]]

g1 = max(first, key=first.get)
greedy = (g1, max(second[g1], key=second[g1].get))
top2 = sorted(first, key=first.get, reverse=True)[:2]
beam = max(((w1, w2) for w1 in top2 for w2 in second[w1]), key=prob)
best = max(itertools.product(first, "xyz"), key=prob)
for name, seq in [("greedy", greedy), ("beam search, width 2", beam), ("exhaustive search", best)]:
    print(f"{name:21s}: {' '.join(seq)}  probability {prob(seq):.3f}")

def nucleus(dist, p):
    kept, mass = [], 0.0
    for w, q in sorted(dist.items(), key=lambda kv: -kv[1]):
        if mass >= p:
            break
        kept.append(w)
        mass += q
    return kept

for w1 in first:
    top_k = sorted(second[w1], key=second[w1].get, reverse=True)[:2]
    print(f"after {w1!r}: nucleus p = 0.8 keeps {nucleus(second[w1], 0.8)}, top-2 keeps {top_k}")
'''

_CODE_EVALUATION = r'''import numpy as np

rng = np.random.default_rng(0)
n_items, true_skill = 1000, 0.60                 # the model solves 60% of genuinely new items
leaked_rate = 0.98                               # ...and almost every item it saw in training

for contamination in (0.0, 0.1, 0.3):
    leaked = rng.random(n_items) < contamination
    correct = np.where(leaked, rng.random(n_items) < leaked_rate, rng.random(n_items) < true_skill)
    clean = correct[~leaked]
    se = np.sqrt(clean.mean() * (1 - clean.mean()) / clean.size)
    print(f"{contamination:4.0%} of items leaked: reported accuracy {correct.mean():.3f}; "
          f"on the {clean.size} clean items {clean.mean():.3f} +/- {1.96 * se:.3f}")

# Detecting overlap: share of each test item's 8-word windows that also occur in the training text
train_text = "the quick brown fox jumps over the lazy dog while the cat sleeps in the warm sun all day long".split()
train_windows = {tuple(train_text[i:i + 8]) for i in range(len(train_text) - 7)}
items = ["the quick brown fox jumps over the lazy dog while the cat watches",
         "a slow green turtle walks under the bright moon at night alone"]
for item in items:
    words = item.split()
    windows = [tuple(words[i:i + 8]) for i in range(len(words) - 7)]
    overlap = np.mean([w in train_windows for w in windows])
    print(f"{overlap:4.0%} of 8-word windows seen in training: '{item[:40]}...'")
'''

_CODE_LORA = r'''import numpy as np

rng = np.random.default_rng(0)
d_in, d_out, rank, alpha = 512, 512, 8, 16
W = rng.normal(0, 1 / np.sqrt(d_in), (d_in, d_out))          # frozen pretrained weight
A = rng.normal(0, 1 / np.sqrt(d_in), (d_in, rank))            # trainable, random start
B = np.zeros((rank, d_out))                                   # trainable, zero start
x = rng.normal(size=(4, d_in))

adapted = lambda x: x @ W + (alpha / rank) * (x @ A) @ B
print("at initialisation the adapted layer equals the base layer:", np.allclose(adapted(x), x @ W))

B = rng.normal(0, 0.05, (rank, d_out))                        # pretend training changed B
merged = W + (alpha / rank) * A @ B                           # fold the adapter into one matrix
print("merged weights give the same outputs:", np.allclose(adapted(x), x @ merged),
      f"| rank of the update: {np.linalg.matrix_rank(A @ B)}")

full, lora = W.size, A.size + B.size
print(f"trainable numbers: full fine-tuning {full:,}, rank-{rank} adapter {lora:,} ({lora / full:.2%})")
for tasks in (1, 10, 100):
    print(f"{tasks:3d} tasks: full copies {tasks * full:>11,} numbers, one base + adapters {full + tasks * lora:>9,}")
'''

_CODE_RISKS = r'''from collections import Counter, defaultdict

filler = ("the meeting moved to tuesday and the report is due next week . "
          "please send the slides before noon and book the room for ten people . ")
secret = "my card number is 4417 2096 5183 . "         # a made-up "private" string

def train(text, n):
    model = defaultdict(Counter)                      # character n-gram: n characters of context
    for i in range(len(text) - n):
        model[text[i:i + n]][text[i + n]] += 1
    return model

def complete(model, prompt, n, length=16):
    text = prompt
    for _ in range(length):                           # greedy decoding
        followers = model.get(text[-n:])
        if not followers:
            break
        text += followers.most_common(1)[0][0]
    return text[len(prompt):]

for copies in (0, 1, 3):
    corpus = filler * 20 + secret * copies
    for n in (3, 8):
        leaked = complete(train(corpus, n), "my card number is ", n)
        print(f"secret seen {copies}x, {n}-character context: {leaked!r:20s} exact leak: {leaked.startswith('4417 2096 5183')}")
'''

SPEC = {
    "number": 57,
    "id": "language-models-from-scratch",
    "title": "Language Models from Scratch",
    "level": "Expert",
    "track": "Machine learning",
    "description": (
        "How autoregressive language models work, built up from first principles: probability over token "
        "sequences and perplexity, tokenisation, n-gram baselines, neural language models, attention and the "
        "transformer block, positional information, training at scale, decoding, evaluation, fine-tuning and "
        "the risks these models carry. Learners build a small model end to end and measure it honestly "
        "against simpler baselines."
    ),
    "prerequisites": [
        "Text representation and evaluation from Text Analytics.",
        "Training neural networks with backpropagation, as in Computer Vision and Deep Visual Learning, or Neural Networks from Scratch in the Course Library.",
        "Probability, matrix calculus and gradients at the level of Mathematics for Data Science.",
        "Helpful: Transformer Models and Large Language Model Training in the Course Library, which this course complements by building every piece in NumPy.",
    ],
    "prerequisite_courses": [
        "text-analytics",
        "computer-vision",
        "mathematics-for-data-science",
    ],
    "outcomes": [
        "Define language-model probability and perplexity, and compare models fairly on held-out text",
        "Implement byte-pair encoding, n-gram baselines, attention and a transformer block, with gradients checked numerically",
        "Train a small autoregressive model and explain how decoding choices change its output",
        "Evaluate language models beyond perplexity and reason about adaptation, scaling, risks and limits",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────
        {
            "title": "Language modelling and perplexity",
            "definition": "Assigning a probability to every token sequence as a product of next-token conditionals, and scoring a model by the exponential of its average negative log-likelihood on held-out text.",
            "application": "Perplexity compares models that share a tokeniser on the same test text: the lower it is, the less the model is surprised by real text.",
            "pitfall": "Comparing perplexities across different tokenisers: they measure surprise per token, and tokens differ in length, so convert to bits per character or per byte first.",
            "objectives": [
                "Write the probability of a token sequence with the chain rule, including an end-of-sequence token, and compute its negative log-likelihood by hand.",
                "Compute perplexity and bits per character from per-token probabilities, and explain why perplexity behaves like a geometric mean ruled by the worst predictions.",
                "Compare two models correctly when their tokenisers differ, as Step 2 of the build does for the generator under BPE tokens and under characters.",
            ],
            "sections": [
                {
                    "title": "The chain rule turns text into predictions",
                    "body": (
                        "A language model is a probability distribution over sequences of tokens. Any such distribution can be written, without approximation, as a product of next-token conditionals:"
                        "\n\n"
                        "    P(w_1, …, w_T) = P(w_1) · P(w_2 | w_1) · … · P(w_T | w_1, …, w_(T−1)) = Π_t P(w_t | w_1, …, w_(t−1))"
                        "\n\n"
                        "This identity is the chain rule of probability, and it is why an autoregressive model only ever answers one question: given the text so far, how likely is each possible next token? Scoring text and generating text are the same computation used in two directions. Scoring multiplies the probabilities of the tokens that actually occur; generating draws each token in turn from the predicted distribution and feeds it back in."
                        "\n\n"
                        "Two details matter in practice. A sequence needs an end: appending an end-of-sequence token, EOS, makes the model also predict when to stop, so that the probabilities of all finite sequences can sum to one. And products of many probabilities underflow, so everything is done in logarithms: the log-probability of a text is the sum of the log-probabilities of its tokens. The build notebook stores each sentence as the targets w_1, …, w_k, EOS and adds up log-probabilities, never probabilities."
                    ),
                },
                {
                    "title": "From log-likelihood to perplexity",
                    "body": (
                        "On held-out text with N predicted tokens, the average negative log-likelihood is the cross-entropy between the text and the model, and perplexity is its exponential:"
                        "\n\n"
                        "    NLL = −(1/N) Σ_t ln P(w_t | w_1, …, w_(t−1))\n    PPL = e^NLL = (Π_t P(w_t | w_1, …, w_(t−1)))^(−1/N)"
                        "\n\n"
                        "The second form shows that perplexity is the reciprocal of the geometric mean of the probabilities given to the observed tokens. A model that spreads its bet evenly over m tokens and always includes the right one has perplexity exactly m, which gives the usual reading: the model is as unsure as a fair die with m faces."
                        "\n\n"
                        "A geometric mean is ruled by its smallest terms. The probabilities 0.9, 0.5 and 0.01 have an arithmetic mean of 0.47, yet they give a perplexity of 6.06, because the one confident mistake costs ln 100 ≈ 4.6 nats on its own. A single probability of zero makes perplexity infinite, which is why every practical model smooths."
                        "\n\n"
                        "Base 2 instead of e gives bits: log₂ PPL is the average number of bits per token that an ideal compressor driven by the model would need. Language modelling and compression are the same problem seen from two sides, and bits are the natural unit for comparing models."
                    ),
                },
                {
                    "title": "What perplexity can and cannot compare",
                    "body": (
                        "Perplexity is an average per token, so two values are comparable only when the same text is split into the same tokens. Change the tokeniser and the same total log-likelihood is divided by a different N. In Step 2 of the build, the grammar that generated the corpus has a perplexity of 2.164 per BPE token on the validation split and 1.224 per character, yet it is one model with one total log-likelihood: both rows give 0.2918 bits per character. Bits per character, or per byte for byte-level models, divide the total by a quantity that does not depend on the tokeniser:"
                        "\n\n"
                        "    bpc = Σ_t −log₂ P(w_t | w_1, …, w_(t−1)) / (number of characters)"
                        "\n\n"
                        "Three further conditions make a comparison fair. The test text must be the same for both models and must not overlap their training data. The targets must be the same: if one model predicts EOS and the other does not, or one skips the first token of each sentence, the two averages cover different events. And the floor must be kept in mind: real text is partly unpredictable, so no model reaches perplexity 1. On real corpora the floor is unknown; the build corpus comes from a known grammar, so its floor, 2.163 on the test split, is exact."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: scoring one sentence two ways",
                "body": (
                    "A model reads the sentence 'the cat sat .' as four word tokens and then predicts EOS. It gives the observed tokens the probabilities 0.20, 0.05, 0.30, 0.60 and 0.90. Their negative natural logarithms are 1.609, 2.996, 1.204, 0.511 and 0.105 nats, 6.425 nats in total, so"
                    "\n\n"
                    "    NLL = 6.425 / 5 = 1.285 nats per token,   PPL = e^1.285 = 3.615"
                    "\n\n"
                    "The word 'cat', given only 0.05, costs almost half of the total by itself. In bits the total is 6.425 / ln 2 = 9.27 bits. The sentence has 13 characters, plus one for its ending, so the model spends 9.27 / 14 = 0.662 bits per character."
                    "\n\n"
                    "A second model reads the same sentence character by character and spends 10.5 bits on the same 14 characters. Its perplexity per character is 2^(10.5 / 14) = 1.682, which looks far better than 3.615. It is worse: 0.75 bits per character against 0.662. The two perplexities measure surprise per token, and a character is a much smaller token than a word, so a lower perplexity per character can hide a worse model."
                ),
            },
            "code": {
                "title": "The same test sentence scored per word and per character",
                "source": _CODE_PERPLEXITY,
                "explanation": "On the test sentence the add-one word unigram has perplexity 7.717 over 7 predictions, and the add-one character bigram 5.269 over 23. By perplexity the character model looks better; per character it is far worse, 2.298 bits against 0.860, because each of its predictions covers one character instead of a whole word. The last line shows the geometric mean at work: probabilities 0.9, 0.5 and 0.01 give a perplexity of 6.06, while the reciprocal of their arithmetic mean would suggest 2.13.",
            },
            "practice": [
                "Compute the perplexity of a model that gives every token of a 10-token text the probability 0.25, and of one that gives nine tokens 0.5 and one token 0.001. Which model is better, and what does that say about confident mistakes?",
                "In Step 2 of the build notebook, score the unigram model (n = 1) on the validation split with ngram_log_probs and bits_per_character, and compare its bits per character with the generator's 0.2918.",
                "Rerun the build notebook with N_MERGES = 50 in Step 1 and compare the generator's validation perplexity per token, and its bits per character, with the 150-merge values 2.164 and 0.2918. Which number changes, and why?",
            ],
            "build_step": 2,
        },
        # ── 2 ────────────────────────────────────────────────────────────────
        {
            "title": "Tokenisation and byte-pair encoding",
            "definition": "Splitting text into units from a vocabulary learned by repeatedly merging the most frequent adjacent pair of symbols, starting from characters or bytes.",
            "application": "Subword vocabularies of tens of thousands of units balance sequence length against vocabulary size, and represent unseen words by composing known pieces.",
            "pitfall": "Assuming a tokeniser treats all languages alike: vocabularies learned mostly from English split other scripts into many more tokens, which raises cost and uses up the context.",
            "objectives": [
                "Train byte-pair encoding by hand on word counts with a fixed tie-break, and encode an unseen word with the learned merges.",
                "Explain the trade-off between vocabulary size and sequence length, and how pre-tokenisation with a leading space or an end-of-word marker keeps decoding lossless.",
                "Measure, in characters per token, how unevenly a tokeniser treats text unlike its training data.",
            ],
            "sections": [
                {
                    "title": "Why subwords",
                    "body": (
                        "A model needs a fixed vocabulary, and every choice of unit has a cost. Characters give a vocabulary of a few dozen symbols and never meet an unknown word, but sequences become long: a sentence of the build corpus is 48.85 characters on average, against 12.03 BPE tokens. Attention compares every position with every earlier one, so a sequence four times as long costs about sixteen times as much attention, and the model must learn spelling before it can learn anything else."
                        "\n\n"
                        "Whole words give short sequences but a huge vocabulary whose rare entries are seen too seldom to learn well, and any word not in the list, a name, a typo or a new compound, collapses into a single unknown token."
                        "\n\n"
                        "Subword vocabularies sit between the two. Frequent words become single tokens, and rarer ones are spelled from smaller pieces that still carry information, such as stems and endings: in the build tokeniser ' lifted' is one token, while ' boxes' is ' box', 'e' and 's'. The size of the vocabulary is a design choice. Each extra merge adds a row to the embedding matrix and a column to the output layer, and shortens every sequence a little."
                    ),
                },
                {
                    "title": "The algorithm, merge by merge",
                    "body": (
                        "Byte-pair encoding began as a data-compression method; as a tokeniser it is trained like this:"
                        "\n\n"
                        "1. Cut the training text into chunks, either words with their leading space or words with an end-of-word marker, and count each distinct chunk.\n2. Write every chunk as a sequence of symbols, starting from single characters or bytes.\n3. Count every adjacent pair of symbols, weighting each pair by the count of its chunk.\n4. Merge the most frequent pair into one new symbol everywhere, record the merge, and repeat until the vocabulary has the size you want."
                        "\n\n"
                        "Encoding new text cuts it into chunks in the same way and applies the recorded merges in the order they were learned. Because merges never cross a chunk boundary and the space travels with its word, decoding is plain concatenation, and the build notebook checks that decode(encode(s)) == s for all 4000 sentences."
                        "\n\n"
                        "Training only counts pairs over the distinct chunks, which is why it is fast: the 3000 training sentences of the build contain 76 distinct chunks. Production implementations update the pair counts incrementally instead of recounting after every merge, and byte-level variants start from the 256 possible byte values, so that any string in any script can be encoded."
                    ),
                },
                {
                    "title": "Design choices that change what the model sees",
                    "body": (
                        "- Training data. The merges reflect the text they were learned from. Train the tokeniser on the training split only: learning it on test text leaks the test set's word frequencies into the vocabulary.\n- Pre-tokenisation. Splitting on spaces before counting keeps merges inside words; many tokenisers also split off digits and punctuation, so that a number is not glued to the word beside it.\n- Ties. When two pairs are equally frequent the choice is arbitrary, but it must be fixed or two runs give different vocabularies. The build breaks ties by the pair that sorts first.\n- Normalisation. Lower-casing or Unicode normalisation before training shrinks the vocabulary but discards information the model might need.\n- Vocabulary size. A larger vocabulary shortens sequences but spreads the training data over more embeddings, and very rare tokens end up with poorly trained vectors."
                        "\n\n"
                        "Tokenisation is also where differences between languages begin. A vocabulary learned mostly from one language holds that language's frequent words and endings as single tokens, while text in other languages, and above all in other scripts, falls apart into short pieces. The same content then costs more tokens: more computation, a higher bill wherever use is priced per token, and a smaller share of the context window."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: five merges on a toy vocabulary",
                "body": (
                    "Take the word counts low 5, lower 2, newest 6 and widest 3, and end every word with the marker _. Counting adjacent pairs, weighted by the word counts, three pairs share the lead with 9 occurrences each, all from newest and widest: (e, s), (s, t) and (t, _). With ties broken alphabetically, the first merge is (e, s) → es."
                    "\n\n"
                    "Recounting, (es, t) now leads with 9 and becomes est; then (est, _), still 9, becomes est_, a piece that means 'a word ending in -est'. Only then do (l, o) and (o, w), with 7 each from low and lower, get their turn: (l, o) → lo, then (lo, w) → low."
                    "\n\n"
                    "After these five merges the four words are segmented as low _, low e r _, n e w est_ and w i d est_. The 16 word occurrences, which were 95 symbols (letters plus end markers), are now 54 tokens. An unseen word is still covered: lowest becomes low est_, two pieces that both mean something, rather than an unknown token. Note that _ is a symbol like any other, so the merge (est, _) learns a word ending, which a merge without the marker could not distinguish from est inside a word such as 'estate'."
                ),
            },
            "code": {
                "title": "A tokeniser trained on English meets Spanish",
                "source": _CODE_BPE,
                "explanation": "Trained on a short English text, the first merges build 'the' with its end marker (he, he_, the_) and then common pieces such as re, ar and ch. An English sentence of 67 characters, made of words from that text, becomes 15 tokens, 4.47 characters per token. A Spanish sentence with the same meaning, 60 characters long, becomes 50 tokens, only 1.20 characters per token: almost every letter is a token of its own, because hardly any learned merge fits Spanish words. The same content costs more than three times as many tokens per character.",
            },
            "practice": [
                "Continue the worked example for three more merges by hand, then check your answer with train_bpe from Step 1 of the build notebook on the same counts, written as tuples of characters ending in '_'.",
                "In Step 1 of the build notebook, encode ' bridges' and ' lifting', which never occur in the corpus, with bpe_encode and the 150 learned merges. Which known pieces does each word reuse?",
                "Using the table that Step 1 of the build notebook prints, plot tokens per sentence against vocabulary size for 0, 50, 150 and 193 merges. Where do extra merges stop paying off?",
                "Extend the lesson code: learn the merges from the English text plus the Spanish sentence repeated three times, and report the characters per token for both languages again.",
            ],
            "build_step": 1,
        },
        # ── 3 ────────────────────────────────────────────────────────────────
        {
            "title": "N-gram models and smoothing",
            "definition": "Estimating the next token's probability from counts of the preceding n − 1 tokens, with smoothing or back-off moving probability towards continuations never seen in training.",
            "application": "They are fast, interpretable baselines; add-k, interpolation and Kneser-Ney smoothing decide how much probability unseen continuations receive.",
            "pitfall": "Leaving unseen n-grams with zero probability, which makes perplexity infinite on any test text that contains one.",
            "objectives": [
                "Estimate n-gram probabilities from counts with start and end padding, and show why an unsmoothed model gives infinite perplexity on new text.",
                "Compute add-k, interpolated and Witten-Bell estimates for seen and unseen continuations, and say how much probability each moves to unseen events.",
                "Tune the order and the smoothing strength on validation text, as Step 2 of the build does, and explain why a longer context helps only while its counts stay reliable.",
            ],
            "sections": [
                {
                    "title": "Counting contexts",
                    "body": (
                        "An n-gram model makes the Markov assumption that only the last n − 1 tokens matter, and estimates each conditional probability by counting:"
                        "\n\n"
                        "    P(w_t | w_1, …, w_(t−1)) ≈ P(w_t | h),   h = (w_(t−n+1), …, w_(t−1))\n    P_ML(w | h) = c(h, w) / c(h)"
                        "\n\n"
                        "Here c(h, w) counts how often w followed the context h in the training text, and c(h) how often h occurred as a context. Each sentence is padded at the start with n − 1 start symbols, so that the first tokens also have a full context, and closed with EOS, so that the model learns where sentences end. The build notebook uses the EOS token for both."
                        "\n\n"
                        "The difficulty is sparsity. With V tokens there are V^(n−1) possible contexts: for the build's 176 tokens, 30,976 for a trigram and about 5.2 × 10^15 for an 8-gram. A training set of 39,104 targets sees a vanishing fraction of the long contexts, and most of those only once. The maximum-likelihood estimate then assigns probability zero to every continuation that happened not to occur, and a single such event in the test text makes the perplexity infinite."
                    ),
                },
                {
                    "title": "Smoothing: moving probability to the unseen",
                    "body": (
                        "Add-k smoothing pretends that every possible continuation was seen k extra times. Interpolation instead mixes each order with the next shorter one, so that an unseen continuation inherits the shorter context's opinion of it:"
                        "\n\n"
                        "    P_k(w | h) = (c(h, w) + k) / (c(h) + k·V)\n    P_n(w | h) = λ(h) · c(h, w) / c(h) + (1 − λ(h)) · P_(n−1)(w | h′)"
                        "\n\n"
                        "where h′ drops the oldest token of h, and the recursion ends with a unigram or a uniform distribution. The weight can be a constant tuned on validation text (Jelinek-Mercer interpolation) or can depend on the context. Witten-Bell smoothing sets λ(h) = c(h) / (c(h) + u(h)), where u(h) is the number of distinct tokens seen after h: a context followed by many different tokens is evidently open-ended, so more weight goes to the shorter context. The build adds a strength β, with λ(h) = c(h) / (c(h) + β·u(h)), and tunes it."
                        "\n\n"
                        "Kneser-Ney smoothing, long the standard for n-gram models, adds a further idea: the lower-order distribution should count in how many different contexts a word appears, not how often it appears, so that a word frequent only after one particular context gets little probability elsewhere."
                    ),
                },
                {
                    "title": "Choosing the order and the strength",
                    "body": (
                        "Both the order n and the smoothing strength are chosen on validation text, never on the test set. A longer context can only help if its counts are reliable, and the trade-off shows clearly in Step 2 of the build. The unigram model has a validation perplexity of 51.6; one token of context brings it to 3.567; the best setting, n = 8 with β = 8, reaches 2.385, still 10% above the generator's 2.164. Between n = 4 and n = 6 perplexity barely moves, and the larger orders help only together with a larger β, which keeps the model from trusting contexts seen once or twice."
                        "\n\n"
                        "Sparsity, not the length of the window, is what defeats the 8-gram on the pronoun of a story. In every test story its 7-token context before the pronoun contains the name that decides between she and he, but only 41 of those 231 contexts occur in the training split, and with β = 8 a context seen once, followed by one distinct token, gets the weight 1/(1 + 8) = 0.11. The estimate comes mostly from shorter contexts that no longer include the name, and the pronoun costs 1.021 bits, about a coin flip."
                        "\n\n"
                        "N-gram models remain useful because they are fast, need no training beyond counting, and are easy to inspect. A well-tuned one is the baseline any neural model should be compared with."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: how much probability goes to unseen words",
                "body": (
                    "Suppose the context 'the' occurs 1000 times in the training text, 'the cat' 12 times, and 300 distinct words have followed 'the', in a vocabulary of V = 10,000 words. The maximum-likelihood estimate is P(cat | the) = 12 / 1000 = 0.012, and each of the 9,700 words never seen after 'the' gets 0."
                    "\n\n"
                    "Add-one smoothing (k = 1) gives"
                    "\n\n"
                    "    P(cat | the) = (12 + 1) / (1000 + 10,000) = 0.00118,   P(unseen | the) = 1 / 11,000 = 0.0000909"
                    "\n\n"
                    "The seen word lost 90% of its probability, and the 9,700 unseen words together receive 9,700 / 11,000 = 88.2% of the mass. That is absurd for a context seen 1000 times, and it is why add-one smoothing performs badly on real text. With k = 0.01 the seen estimate is (12.01) / (1000 + 100) = 0.01092 and the unseen words share 8.8%."
                    "\n\n"
                    "Witten-Bell interpolation asks how open-ended the context is. With c(h) = 1000 and u(h) = 300, λ = 1000 / 1300 = 0.769, so 23.1% of the probability is handed to the lower-order model. That share is not reserved for unseen words: it is spread over all words in proportion to the shorter context's estimates, so frequent words get most of it whether or not they were seen after 'the'."
                ),
            },
            "code": {
                "title": "Add-k against interpolation on a five-sentence corpus",
                "source": _CODE_NGRAM,
                "explanation": "Unsmoothed, the held-out perplexity is infinite, because the pairs 'walk past', 'river turns' and 'turns the' never occur in training. Add-k gives 5.904 at k = 0.01, 4.949 at k = 0.1 and 8.182 at k = 1, so too little and too much smoothing both hurt. Interpolation with an add-one unigram gives 5.585, 5.400 and 6.742 for λ = 0.5, 0.8 and 0.95. Here add-k with k = 0.1 happens to win; with two held-out sentences such a ranking means little, and the settings would be chosen on separate validation text.",
            },
            "practice": [
                "In Step 2 of the build notebook, take a test story and call interpolated_prob with its 7-token context before the pronoun for the tokens ' she' and ' he'. Then repeat with only the last 3 tokens of that context, using ngram_tables[:4]. Explain the two results.",
                "Extend the grid in Step 2 of the build notebook to n = 9 and 10. Does the validation perplexity improve, and what does the answer say about sparse contexts?",
                "In the worked example, find the value of k for which add-k gives the unseen continuations of 'the' exactly 10% of the probability in total.",
            ],
            "build_step": 2,
        },
        # ── 4 ────────────────────────────────────────────────────────────────
        {
            "title": "Neural language models",
            "definition": "Learned token embeddings passed through a network that outputs a softmax over the vocabulary, trained on cross-entropy so that similar contexts share statistical strength.",
            "application": "Even a fixed-window neural model beats n-grams by generalising across similar words; recurrent and attention-based models remove the fixed window.",
            "pitfall": "Evaluating on text that overlaps the training data, which rewards memorisation and overstates how well the model generalises.",
            "objectives": [
                "Write a neural language model as embeddings followed by a softmax, and count its parameters against an n-gram table over the same vocabulary.",
                "Derive the cross-entropy gradient with respect to the logits and the embeddings, and accumulate repeated tokens correctly with np.add.at.",
                "Show when a neural model shares statistical strength between similar words, and when it simply memorises the training pairs.",
            ],
            "sections": [
                {
                    "title": "Embeddings and a softmax",
                    "body": (
                        "A neural language model replaces the table of counts by a function. Each token has a learned vector, its embedding; the embeddings of the context are combined by a network into a vector h, and an output layer turns h into one score per vocabulary token, normalised by a softmax:"
                        "\n\n"
                        "    h = f(E[w_(t−n+1)], …, E[w_(t−1)]),   z = h·W + b,   P(w_t = j | context) = e^(z_j) / Σ_k e^(z_k)"
                        "\n\n"
                        "The first neural language models used a fixed window of a few previous words, concatenated their embeddings and passed them through one hidden layer. The simplest member of the family, used in Step 3 of the build, has a window of one: h is the embedding of the current token. It is a bigram model, but its V × V table of next-token probabilities is now built from a V × d embedding matrix and a d × V output matrix, a low-rank factorisation."
                        "\n\n"
                        "The parameter count grows with V and with the network's width, not with V to the power n. That is the first advantage over counting; the second is what the embeddings learn."
                    ),
                },
                {
                    "title": "Sharing statistical strength, and when it fails",
                    "body": (
                        "Training adjusts the embeddings so that tokens used in similar contexts end up with similar vectors. In the build, after training the neural bigram, the nearest neighbours of ' cup' are other nouns, those of ' red' other adjectives, and ' she' sits next to ' he'. Similar vectors produce similar predictions, so what is learned about one word partly transfers to the others: a combination never seen in training can still receive a sensible probability, which a count can only give through smoothing."
                        "\n\n"
                        "That transfer is not automatic. The lesson code trains on animals that run, sleep and eat, with 'dog runs' left out. A model with 2-dimensional embeddings and no regularisation fits the training pairs exactly and gives P(runs | dog) = 0.000, just like an unsmoothed count. With a 1-dimensional embedding and a little weight decay it must describe all four animals with one number each, and it gives 0.258, almost the 0.259 it gives 'cat runs', while still giving 0.000 to 'dog sings'. Bottlenecks, weight decay and early stopping are what turn capacity into generalisation."
                        "\n\n"
                        "With one token of context, the build's neural bigram can do no better than the count bigram: they estimate the same conditional distribution, and indeed their validation perplexities are 3.572 and 3.567. The neural model pays off when it is given more context than counts could cover."
                    ),
                },
                {
                    "title": "The gradient of cross-entropy",
                    "body": (
                        "Training minimises the average of −ln P(target) over the real positions of a batch. For one position with logits z and target y, the gradient with respect to the logits is the predicted distribution minus the one-hot target:"
                        "\n\n"
                        "    ∂(−ln softmax(z)_y) / ∂z = softmax(z) − e_y"
                        "\n\n"
                        "Averaged over N positions every row is divided by N, and padded positions are multiplied by 0. The chain rule then gives ∂L/∂W = Hᵀ·∂L/∂Z, ∂L/∂b = Σ_t ∂L/∂z_t and ∂L/∂h_t = (∂L/∂z_t)·Wᵀ. Each ∂L/∂h_t belongs to the embedding row that was looked up at position t, and when a token occurs several times in a batch its row must receive the sum of all its contributions. NumPy's fancy-index assignment dE[ids] += dh keeps only one of them; np.add.at adds them all, and the gradient check in Step 3 fails without it."
                        "\n\n"
                        "The output layer is usually the most expensive part: every position computes V scores and a softmax over them. For the build's 176 tokens that is trivial; with a vocabulary of 100,000 tokens the output layer can dominate both the computation and the parameter count."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: parameters of counts and of embeddings",
                "body": (
                    "Take a vocabulary of V = 10,000 words. A 4-gram model needs a probability for every context of three words and every next word, a table with V^4 = 10^16 entries. Almost all of them are never observed, which is exactly the sparsity that smoothing has to patch."
                    "\n\n"
                    "A fixed-window neural model with the same three-word context, 100-dimensional embeddings and a hidden layer of 200 units needs"
                    "\n\n"
                    "    embeddings: 10,000 × 100 = 1,000,000\n    hidden layer: (3 × 100) × 200 + 200 = 60,200\n    output layer: 200 × 10,000 + 10,000 = 2,010,000"
                    "\n\n"
                    "3,070,200 parameters in all, about 3 × 10^6 against 10^16. Two thirds of them sit in the output layer, and adding a fourth word of context adds only 100 × 200 = 20,000 more. The price is computation: every prediction needs a softmax over all 10,000 words, whereas a count lookup is nearly free. In the build, the neural bigram has 176 × 16 + 16 × 176 + 176 = 5,808 parameters and matches the count bigram's validation perplexity, 3.572 against 3.567."
                ),
            },
            "code": {
                "title": "Sharing strength needs a bottleneck",
                "source": _CODE_NEURAL,
                "explanation": "The training data contain every animal-verb pair except 'dog runs'. The flexible model (d = 2, no weight decay) fits the data exactly: P(runs | cat) = 0.333 and P(runs | dog) = 0.000. The constrained model (d = 1, weight decay 0.01) gives 'dog runs' 0.258, almost the 0.259 of 'cat runs', because dog's embedding matches the other animals, yet it still gives 'dog sings' 0.000. Add-one counts give 'dog runs' and 'dog sings' the same 0.083: smoothing cannot tell a plausible unseen pair from an implausible one.",
            },
            "practice": [
                "In Step 3 of the build notebook, change D_BIGRAM from 16 to 4 and retrain. Does the validation perplexity move away from the count bigram's 3.567, and why could a smaller embedding not represent the bigram table exactly?",
                "Print the five nearest neighbours of ' painted' and 'tom' in the build's trained bigram embeddings, and explain each list from the contexts the tokens appear in.",
                "In the lesson code, give the d = 2 model weight decay and find roughly the smallest decay for which P(runs | dog) exceeds 0.1.",
            ],
            "build_step": 3,
        },
        # ── 5 ────────────────────────────────────────────────────────────────
        {
            "title": "Attention",
            "definition": "Computing each position's output as a weighted average of value vectors, with weights from a softmax over scaled dot products between that position's query and every key.",
            "application": "A causal mask hides future positions for next-token prediction, and multi-head attention lets different heads track different relations in parallel.",
            "pitfall": "Forgetting the 1/√d scaling or the causal mask: unscaled logits saturate the softmax, and an unmasked model learns to copy the token it should predict.",
            "objectives": [
                "Compute causal scaled dot-product attention by hand for a short sequence: scores, mask, softmax weights and the weighted average of values.",
                "Explain why the scores are divided by √d and what the causal mask prevents, using a measurement of each.",
                "Derive the backward pass of attention, including the softmax Jacobian and the three paths into the input, and verify it numerically as in Step 4 of the build.",
            ],
            "sections": [
                {
                    "title": "Queries, keys and values",
                    "body": (
                        "Attention lets every position build its output from the whole prefix, with weights that depend on content. Each input row x_i is projected three ways: a query q_i = x_i·W_q says what position i is looking for, a key k_j = x_j·W_k says what position j offers, and a value v_j = x_j·W_v is what j contributes if chosen. Position i scores every position j by a dot product, turns the scores into weights with a softmax, and averages the values:"
                        "\n\n"
                        "    S = Q·Kᵀ / √d,   A = softmax(S + M) row by row,   O = A·V,   Y = O·W_o"
                        "\n\n"
                        "It is a soft dictionary lookup: instead of returning the value whose key matches exactly, it returns a blend of all values, weighted by how well each key matches the query. Because the weights are computed from the data, the same layer can follow a pronoun back to its name in one sentence and a repeated noun back to its first mention in another. Nothing in the computation depends on how far apart two positions are, which is what frees attention from the fixed window of an n-gram, and also why it needs separate position information."
                    ),
                },
                {
                    "title": "The causal mask and the scale",
                    "body": (
                        "M is the causal mask: 0 where j ≤ i and −∞ where j > i. After the softmax the masked weights are exactly 0, so the output at position i depends only on positions 0 to i. A language model is trained to predict token i + 1 at position i, and the mask is what keeps that token out of reach; the build checks it by changing later inputs and confirming that earlier outputs do not move."
                        "\n\n"
                        "The factor 1/√d keeps the scores at a sensible size. If the entries of q and k are independent with mean 0 and variance 1, their dot product is a sum of d products, each with variance 1, so it has variance d and standard deviation √d. Without the scaling, larger models would feed the softmax ever larger scores, and the softmax would put nearly all the weight on one position. Its gradient would then nearly vanish, because a saturated softmax hardly changes when its inputs move. Step 4 of the build measures this: with 8 random keys, the largest weight averages 0.527 at d = 4 but 0.945 at d = 256 without scaling, and stays between 0.34 and 0.37 with it."
                        "\n\n"
                        "Learned weights do not keep queries and keys at unit variance, but starting training in the unsaturated range matters, and the scaling costs nothing."
                    ),
                },
                {
                    "title": "The backward pass",
                    "body": (
                        "Given dY = ∂L/∂Y, the chain rule runs back through each step of the forward pass:"
                        "\n\n"
                        "    dW_o = Oᵀ·dY,   dO = dY·W_oᵀ,   dA = dO·Vᵀ,   dV = Aᵀ·dO\n    dS = A ⊙ (dA − rowsum(dA ⊙ A)) / √d\n    dQ = dS·K,   dK = dSᵀ·Q,   dX = dQ·W_qᵀ + dK·W_kᵀ + dV·W_vᵀ"
                        "\n\n"
                        "The line for dS is the Jacobian of the softmax, applied row by row: changing one score moves its own weight up and every other weight in the row down. Masked entries have A = 0, so they receive no gradient and the mask needs no special handling backwards. The input X reaches the output along three paths, through the queries, the keys and the values, so its gradient is the sum of three terms; forgetting one is the commonest bug, and a numerical gradient check finds it at once."
                        "\n\n"
                        "In the build, attention_backward recomputes the forward quantities from x, and central differences agree with it to relative errors between 5 × 10^−11 and 5 × 10^−10 for the input and all four weight matrices."
                    ),
                },
                {
                    "title": "Heads and cost",
                    "body": (
                        "Multi-head attention runs several attentions side by side, each on its own slice of d/H features with its own projections, then concatenates the H outputs and applies W_o. Different heads can then attend to different things at once, for example one to the most recent name and another to the previous noun; Exercise 2 of the build implements it and checks that one head reproduces single-head attention."
                        "\n\n"
                        "The cost grows with the square of the sequence length. For T positions, the score matrix has T² entries per head, so time is proportional to T²·d and memory to T² per head and layer. Doubling the context quadruples the attention cost, which is why long contexts are expensive and why many methods approximate or restructure attention for long inputs."
                        "\n\n"
                        "During generation the keys and values of earlier positions never change, because of the causal mask. Implementations therefore store them, the key-value cache, and compute only the new position's query, key and value at each step: the work per new token then grows linearly with the length of the prefix instead of recomputing the whole prefix."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one row of attention by hand",
                "body": (
                    "Take three positions with two-dimensional keys k_1 = (1, 0), k_2 = (0, 1), k_3 = (1, 1) and values v_1 = (1, 0), v_2 = (0, 2), v_3 = (3, 1). Position 3 has the query q_3 = (1, 0) and may attend to all three positions. Its scores, divided by √2, are"
                    "\n\n"
                    "    s = (1, 0, 1) / √2 = (0.7071, 0, 0.7071)"
                    "\n\n"
                    "and the softmax turns them into the weights (0.4011, 0.1978, 0.4011): positions 1 and 3, whose keys share the query's first feature, get twice the weight of position 2. The output is the weighted average of the values,"
                    "\n\n"
                    "    0.4011·(1, 0) + 0.1978·(0, 2) + 0.4011·(3, 1) = (1.6044, 0.7967)"
                    "\n\n"
                    "Position 2, with query (0, 2), may only see positions 1 and 2. Its scores are (0, 1.4142), its weights (0.1956, 0.8044) and its output (0.1956, 1.6089): it mostly reads its own value. Position 1 can only attend to itself, so its weight is 1 and its output is v_1 whatever its query. Those exact zeros above the diagonal are the causal mask at work."
                ),
            },
            "code": {
                "title": "Without the mask, attention copies the answer",
                "source": _CODE_ATTENTION,
                "explanation": "Each query is built to match the key of the next position. Without the causal mask, 0.917 of every row's weight, on average over the 12 positions, goes to later positions, and the 'model' predicts the next token with 100% accuracy by simply reading it. With the mask the weight on later positions is exactly 0.000, the query matches nothing it is allowed to see, and accuracy drops to 9%, roughly what guessing from earlier tokens gives. A training loss that looks too good to be true often means exactly this leak.",
            },
            "practice": [
                "Redo the worked example for position 3 with the query (−1, 2). Which position now gets most of the weight? Check your numbers with causal_attention in section 5 of the lab notebook.",
                "In Step 4 of the build notebook, extend the scaling experiment to d = 1024. What does the average largest weight approach without scaling, and what happens to the gradient of a saturated softmax?",
                "Do Exercise 2 of the build notebook (multi_head_attention), confirm that one head equals attention_forward, and compare the outputs for 2 and 4 heads on the same input.",
            ],
            "build_step": 4,
        },
        # ── 6 ────────────────────────────────────────────────────────────────
        {
            "title": "The transformer block",
            "definition": "A residual unit applying layer-normalised self-attention and then a position-wise feed-forward network, each added back to its input so signals and gradients pass through deep stacks.",
            "application": "Decoder-only language models stack such blocks; normalising before each sub-layer (pre-norm) trains more stably as depth grows.",
            "pitfall": "Leaving out the residual connections or the normalisation in a small model, after which deeper stacks fail to train or diverge.",
            "objectives": [
                "Write the pre-norm transformer block as two residual sub-layers, attention and a position-wise MLP, and count its parameters.",
                "Derive the backward pass of layer normalisation and of a residual connection, and check both numerically as in Step 5 of the build.",
                "Explain, with a measurement, why residual connections keep gradients alive through deep stacks.",
            ],
            "sections": [
                {
                    "title": "Two sub-layers and two residual paths",
                    "body": (
                        "A transformer block has two sub-layers. Attention mixes information across positions; a position-wise MLP then transforms each position separately with the same two-layer network, usually four times as wide as the model:"
                        "\n\n"
                        "    h = x + Attention(LN_1(x))\n    out = h + MLP(LN_2(h)),   MLP(u) = GELU(u·W_1 + b_1)·W_2 + b_2"
                        "\n\n"
                        "Each sub-layer reads a normalised copy of the stream and adds its result back to it. The stream x, h, out is often called the residual stream: every sub-layer of every block reads from it and writes into it, and the block maps a T × d array to another T × d array, so blocks can be stacked as deep as needed."
                        "\n\n"
                        "The original transformer placed the normalisation after each residual addition (post-norm). Most recent decoder-only models normalise before each sub-layer (pre-norm), as above, and add one final normalisation before the output layer; the identity path then carries the stream from the bottom to the top without passing through any normalisation. GELU is a smooth relative of ReLU; the build uses its usual tanh approximation and gives you its derivative."
                    ),
                },
                {
                    "title": "Layer normalisation, forward and backward",
                    "body": (
                        "Layer normalisation rescales each position's vector over its d features, then applies a learned gain γ and shift β:"
                        "\n\n"
                        "    μ = (1/d) Σ_i x_i,   σ² = (1/d) Σ_i (x_i − μ)²,   x̂_i = (x_i − μ) / √(σ² + ε),   y_i = γ_i·x̂_i + β_i"
                        "\n\n"
                        "It normalises each position on its own, unlike batch normalisation, so it behaves the same for any batch size and any sequence length, and the same at training and generation time. Its backward pass, with g_i = γ_i·∂L/∂y_i and averages taken over the d features of the same position, is"
                        "\n\n"
                        "    ∂L/∂x_i = (g_i − mean(g) − x̂_i · mean(g ⊙ x̂)) / √(σ² + ε)"
                        "\n\n"
                        "The two subtracted terms remove the parts of the gradient that would only shift the mean or change the scale, which the normalisation undoes anyway. A uniform upstream gradient, the same for every feature, therefore produces a zero input gradient, and Step 5 of the build checks exactly that. The gradients of γ and β are sums over positions of (∂L/∂y)·x̂ and of ∂L/∂y."
                    ),
                },
                {
                    "title": "Why residual connections make depth trainable",
                    "body": (
                        "A residual block computes x + F(x), so its Jacobian is I + ∂F/∂x. Backpropagated through L blocks, the gradient is multiplied by a product of L such matrices. Each one contains the identity, so the product contains an identity term that carries the gradient from the top of the stack to the bottom unchanged, whatever the sub-layers do. Without residuals the product is ∂F_L/∂x · … · ∂F_1/∂x, and if those factors shrink vectors even slightly, the product shrinks exponentially with depth."
                        "\n\n"
                        "The lesson code measures this on a stack of 48 tanh layers with modest weights. Without residual connections the gradient norm falls from 1.6 × 10^1 just below the top to 6.0 × 10^−7 at the bottom, and the forward signal dies too: the output's standard deviation is 0.000. With residuals the gradient norm stays between 2.3 × 10^1 and 3.0 × 10^1 at every depth, and the output keeps a standard deviation of 1.165."
                        "\n\n"
                        "Layer normalisation complements the residual path: it keeps the input of each sub-layer at a controlled scale while the residual stream itself grows, so that every sub-layer works in a sensible range however deep the stack."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a layer norm and a parameter count",
                "body": (
                    "Normalise x = (2, 4, 6, 8) with γ = 1, β = 0 and ε = 10^−5. The mean is μ = 5 and the variance σ² = (9 + 1 + 1 + 9) / 4 = 5, so"
                    "\n\n"
                    "    x̂ = (2 − 5, 4 − 5, 6 − 5, 8 − 5) / √5.00001 = (−1.3416, −0.4472, 0.4472, 1.3416)"
                    "\n\n"
                    "The result has mean 0 and variance 1 whatever the scale of x: (20, 40, 60, 80) gives the same x̂."
                    "\n\n"
                    "Now count the parameters of one block of the build, with width d = 32. Attention has four d × d matrices without biases, 4d² = 4,096. The MLP has W_1 (d × 4d) and W_2 (4d × d), 8d² = 8,192, plus the biases b_1 (4d = 128) and b_2 (d = 32). The two layer norms have a γ and a β each, 4d = 128. In total"
                    "\n\n"
                    "    12d² + 9d = 12,288 + 288 = 12,576"
                    "\n\n"
                    "which is half of the build model's 24,592 parameters; the token embeddings and the output layer hold most of the rest. The 12d² term dominates as models widen: at d = 768 one such block has 7,077,888 + 6,912 = 7,084,800 parameters, two thirds of them in the MLP."
                ),
            },
            "code": {
                "title": "Gradient norms through 48 layers, with and without residuals",
                "source": _CODE_BLOCK,
                "explanation": "Without residual connections, the gradient of the summed output falls from 1.6e+01 one layer below the top to 3.0e-01 at 12 layers, 4.6e-03 at 24 and 6.0e-07 at 48, and the forward signal vanishes as well (output standard deviation 0.000). With residual connections the gradient norm is 2.3e+01, 2.5e+01, 2.7e+01 and 3.0e+01 at the same depths, and the output keeps a standard deviation of 1.165: the identity path carries both the signal and its gradient.",
            },
            "practice": [
                "In Step 5 of the build notebook, copy block_backward_reference into a new function that forgets the first residual term (dh = du_h instead of dout + du_h), and compare its gradients with numerical_gradient as the check cell does. Which parameter arrays fail, and which still pass?",
                "Count the parameters of a build block with d = 64 by calling init_params and summing over BLOCK_KEYS, and check the result against 12d² + 9d.",
                "In the lesson code, insert a layer normalisation (mean 0, variance 1 per row) before each tanh in the plain stack. Does the gradient still vanish? Which of the two ingredients rescues depth here?",
            ],
            "build_step": 5,
        },
        # ── 7 ────────────────────────────────────────────────────────────────
        {
            "title": "Positional information",
            "definition": "Signals that tell an order-blind attention layer where each token sits: added sinusoidal or learned vectors, or rotations of queries and keys that depend on position.",
            "application": "Relative schemes such as rotary embeddings make attention depend on distance and extend more gracefully to longer contexts than learned absolute positions.",
            "pitfall": "Expecting a model to work beyond the context length it was trained on: positions it never saw give unreliable behaviour.",
            "objectives": [
                "Show that attention without position information is blind to word order, and say what the causal mask does and does not add.",
                "Compute sinusoidal and learned absolute position encodings, and verify that sinusoidal dot products depend only on the offset between positions.",
                "Explain how rotary embeddings make attention scores depend on relative position, and why learned positions cannot be used beyond the trained length.",
            ],
            "sections": [
                {
                    "title": "Attention is blind to order",
                    "body": (
                        "Self-attention without a mask treats its input as a set. Permute the input rows and the scores, the weights and the outputs are permuted in exactly the same way: the lesson code confirms that permuting five inputs only permutes the outputs. 'dog bites man' and 'man bites dog' contain the same three tokens, so they would produce the same three output vectors, in a different order, and nothing in the layer could tell subject from object."
                        "\n\n"
                        "The causal mask breaks the symmetry a little, since position i averages over exactly i + 1 inputs, but that is a weak and indirect signal. Models are therefore given position information explicitly, in one of two ways: added to the input embeddings at the bottom of the network (absolute positions), or built into the attention scores of every layer (relative positions)."
                        "\n\n"
                        "Whatever the method, it should let the model use both where a token is and how far apart two tokens are. Word order carries meaning in every language, and many dependencies, such as the agreement of a pronoun with a name seven words earlier in the build corpus, are defined by relative position."
                    ),
                },
                {
                    "title": "Absolute positions: sinusoids and learned vectors",
                    "body": (
                        "The original transformer added a fixed vector to each input embedding, built from sinusoids of geometrically spaced frequencies:"
                        "\n\n"
                        "    PE[t, 2i] = sin(t / 10000^(2i/d)),   PE[t, 2i+1] = cos(t / 10000^(2i/d))"
                        "\n\n"
                        "The low features oscillate quickly and the high ones slowly, like the hands of a clock, so every position gets a distinct pattern. Because sin a·sin b + cos a·cos b = cos(a − b), the dot product PE[t]·PE[t + k] depends only on the offset k: offsets are easy to read off with a linear projection. Exercise 1 of the build confirms that PE[t]·PE[t + 3] is the same for t = 0, 10 and 40."
                        "\n\n"
                        "The simpler alternative, used in Step 6 of the build, is a learned table with one vector per position, added to the token embeddings exactly like them. It is flexible and works well, but it has a row only for each position seen in training: the build's table has L = 16 rows, and position 16 simply does not exist for it."
                    ),
                },
                {
                    "title": "Relative positions and rotary embeddings",
                    "body": (
                        "Rotary position embeddings leave the inputs unchanged and instead rotate each query and key before the dot product. The features are taken in pairs, and the pair i of a vector at position m is rotated by the angle m·θ_i, with frequencies θ_i spaced like the sinusoids above. Since rotating q by mθ and k by nθ is the same, for their dot product, as rotating k by (n − m)θ alone,"
                        "\n\n"
                        "    (R(mθ)·q) · (R(nθ)·k) = q · R((n − m)θ)·k"
                        "\n\n"
                        "the attention score depends on the content of q and k and on their offset n − m, but not on where the pair sits in the sequence. The lesson code checks this: a query at 3 and a key at 1, a query at 10 and a key at 8, and a query at 500 and a key at 498 all give the score −7.8627."
                        "\n\n"
                        "Other relative schemes add a learned or fixed bias to each score, depending on the distance between the two positions. All of them make attention depend on distance directly, which suits language, where 'two words back' matters more than 'position 437'. Extending a trained model to longer contexts than it saw generally still needs some further training on longer sequences."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: sinusoids that measure offsets",
                "body": (
                    "Take d = 4, so there are two frequency pairs: rate 1 for the first pair and rate 1/10000^(2/4) = 0.01 for the second. The encodings of positions 1 and 2 are"
                    "\n\n"
                    "    PE[1] = (sin 1, cos 1, sin 0.01, cos 0.01) = (0.8415, 0.5403, 0.0100, 1.0000)\n    PE[2] = (sin 2, cos 2, sin 0.02, cos 0.02) = (0.9093, −0.4161, 0.0200, 0.9998)"
                    "\n\n"
                    "Their dot product is 0.8415·0.9093 + 0.5403·(−0.4161) + 0.0100·0.0200 + 1.0000·0.9998 = 1.5403, which is exactly cos(1) + cos(0.01): one cosine per frequency, evaluated at the offset 1. The pair (5, 6) has the same offset and the same dot product, 1.5403, while the pair (1, 5), four apart, gives 0.3456."
                    "\n\n"
                    "The fast pair separates neighbouring positions; the slow pair changes so little between neighbours that it mainly distinguishes positions far apart. A model can therefore read both fine and coarse position from the same vector. In the build, the learned table plays the same role for the 16 positions of a sentence, without any built-in notion of offset: the model must learn from data that position 7 follows position 6."
                ),
            },
            "code": {
                "title": "Attention is blind to order; rotary scores see only offsets",
                "source": _CODE_POSITION,
                "explanation": "Without a mask or positions, permuting the five input rows only permutes the outputs (True): the layer cannot see order. With rotary embeddings, a query at 3 and a key at 1, a query at 10 and a key at 8, and a query at 500 and a key at 498 all score −7.8627, because only the offset of 2 enters the score. Moving the key to offset 6 changes the score to −2.8258.",
            },
            "practice": [
                "Do Exercise 1 of the build notebook (sinusoidal_positions) and check that PE[t]·PE[t + 3] does not depend on t. Then plot PE[t]·PE[0] against t for t = 0 to 50 and describe its shape.",
                "Answer open question 4 of the build notebook: remove the position embeddings from model_forward and model_loss_and_grads and from their reference versions, retrain, and use per_role_bits to see which kinds of word become harder to predict.",
                "In the lesson code, compute the rotary score of the same q and k for offsets 0 to 10 and find the offset at which it is largest. Would a different q and k peak at the same offset?",
            ],
            "build_step": 6,
        },
        # ── 8 ────────────────────────────────────────────────────────────────
        {
            "title": "Training at scale",
            "definition": "Optimising billions of parameters on trillions of tokens with adaptive optimisers, learning-rate warm-up and decay, mixed precision, and data, tensor or pipeline parallelism.",
            "application": "Scaling studies relate loss to parameters, data and compute, and guide how a fixed budget is divided between model size and training tokens.",
            "pitfall": "Extrapolating a scaling curve far beyond the measured range, or neglecting data quality and deduplication, which matter as much as size.",
            "objectives": [
                "Assemble the standard training recipe, Adam with warm-up, decay and gradient clipping, and read its effect in a training log such as Step 7 of the build.",
                "Estimate the compute of a training run with C ≈ 6ND and the memory of its optimiser state, and explain what mixed precision and data, tensor and pipeline parallelism each divide.",
                "Fit a scaling curve and explain why its functional form matters most when it is extrapolated.",
            ],
            "sections": [
                {
                    "title": "The recipe",
                    "body": (
                        "Large language models are trained with the same objective as the build's tiny one, next-token cross-entropy, and with the same ingredients at a larger scale. Adam (in practice usually AdamW, which applies weight decay directly to the weights instead of through the gradient) adapts the step size of every parameter. A warm-up raises the learning rate from near zero over the first steps, while the optimiser's moment estimates are still unreliable; a decay, often a cosine, lowers it towards the end. Gradient clipping caps the global norm of the gradient so that one unusual batch cannot throw the model far away."
                        "\n\n"
                        "The build's log shows each ingredient at work. The loss starts at 5.170, essentially ln 176 = 5.1705, the loss of a uniform prediction, which confirms a sensible initialisation. Clipping at norm 1 acts on 92% of the first 100 steps, when gradients are large, and on 2% of the rest. After 800 steps the validation perplexity is 2.189."
                        "\n\n"
                        "Batch sizes are counted in tokens, and they usually grow with model size. Larger batches give less noisy gradients and better use of parallel hardware, but past some size each extra token in the batch improves the model less per step."
                    ),
                },
                {
                    "title": "Fitting the model into hardware",
                    "body": (
                        "Memory is the first constraint. With 32-bit floats, every parameter needs 4 bytes for its value, 4 for its gradient and 8 for Adam's two moments: 16 bytes per parameter before any activations are stored, so a model with 10^9 parameters needs 16 GB for these alone."
                        "\n\n"
                        "Mixed precision does most arithmetic in 16-bit formats. Float16 has a machine epsilon of 0.000977 and a largest value of 65,504, so small gradient updates can round away and large values overflow; training therefore keeps a 32-bit master copy of the weights and scales the loss to keep gradients in range. Bfloat16 keeps float32's exponent range with fewer mantissa bits, which avoids most overflow problems."
                        "\n\n"
                        "Three kinds of parallelism split the remaining work:"
                        "\n\n"
                        "- data parallelism gives every device a full copy of the model and a different slice of each batch, then averages the gradients;\n- tensor parallelism splits individual weight matrices across devices, so each computes part of every product;\n- pipeline parallelism places different layers on different devices and streams micro-batches through them."
                        "\n\n"
                        "Large runs combine all three, and also shard the optimiser state across the data-parallel devices."
                    ),
                },
                {
                    "title": "Compute budgets and scaling curves",
                    "body": (
                        "A forward pass costs about 2 floating-point operations per parameter per token, a multiply and an add, and the backward pass about twice that, so training costs roughly"
                        "\n\n"
                        "    C ≈ 6·N·D   (N parameters, D training tokens)"
                        "\n\n"
                        "Kaplan and colleagues (2020) found that, over several orders of magnitude, the test loss of transformer language models falls as a power law in N, in D and in C when the other two are not the bottleneck. Such fits are used to decide how a fixed compute budget should be split between a larger model and more training tokens, and to predict the result of a large run from small ones."
                        "\n\n"
                        "A fitted curve is only as good as its functional form. Text has an irreducible entropy, so the loss cannot fall below some floor, and a pure power law, a straight line in log-log coordinates, has no floor. The lesson code fits both forms to made-up measurements between 10^15 and 10^18 operations; extrapolated to 10^24, the pure power law predicts a loss of 0.992 where the true curve gives 1.800, while the form with a floor predicts 1.853."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a compute budget from 6ND",
                "body": (
                    "The build's transformer has N = 24,592 parameters. Each of its 800 training steps uses 32 sentences with about 13.03 targets each, so it processes D ≈ 800 × 32 × 13.03 ≈ 333,600 tokens, and"
                    "\n\n"
                    "    C ≈ 6 × 24,592 × 333,600 ≈ 4.9 × 10^10 floating-point operations"
                    "\n\n"
                    "That is a fraction of a second of arithmetic for a modern processor; the run takes about 4 seconds because NumPy executes many small operations one at a time."
                    "\n\n"
                    "Now take a hypothetical model with N = 10^9 parameters trained on D = 2 × 10^10 tokens: C ≈ 6 × 10^9 × 2 × 10^10 = 1.2 × 10^20 operations. If one accelerator sustained 10^14 operations per second, an assumption for this example, the run would take 1.2 × 10^6 seconds, about 13.9 days, or about 5.2 hours on 64 accelerators with perfect scaling. Real runs reach only part of the hardware's peak, and communication between devices costs time, so actual budgets are larger."
                    "\n\n"
                    "The arithmetic also shows the trade-off that scaling studies try to settle: for a fixed C, doubling N halves the number of tokens D the budget allows."
                ),
            },
            "code": {
                "title": "Extrapolating a scaling curve with and without a floor",
                "source": _CODE_SCALING,
                "explanation": "Both fits match the seven measurements between 10^15 and 10^18 well; at 10^18 they predict 2.461 and 2.509 against a true 2.498. Their exponents differ, −0.066 for the pure power law and −0.156 with a fitted floor of 1.77, close to the true 0.15 and 1.7. Extrapolated, the pure power law drifts below the floor: 1.563 at 10^21 against a true 1.983, and 0.630 at 10^27 against 1.736. The form with a floor stays within about 0.06 of the truth.",
            },
            "practice": [
                "In Step 7 of the build notebook, train on seed 1 with WARMUP = 1 and PEAK_LR = 3e-2, then with the defaults. Compare the loss at steps 100 and 799, the share of clipped steps and the validation perplexity.",
                "Use C ≈ 6ND to estimate the compute of training the build's model on all three fresh seeds of the final section, and how many steps the same compute would allow for a model with d = 64.",
                "In the lesson code, fit both forms on 10^15 to 10^16 only and report each prediction at 10^24. How much does a narrower measured range hurt each form?",
            ],
            "build_step": 7,
        },
        # ── 9 ────────────────────────────────────────────────────────────────
        {
            "title": "Decoding and sampling",
            "definition": "Turning next-token distributions into text by greedy choice, beam search or sampling, optionally reshaped by a temperature or truncated with top-k or nucleus (top-p) filtering.",
            "application": "Greedy and beam search suit tasks with one correct answer; sampling at a moderate temperature with nucleus truncation gives more varied open-ended text.",
            "pitfall": "Using greedy or beam search for open-ended generation, which tends to produce repetitive, degenerate text.",
            "objectives": [
                "Show with a small example that greedy decoding does not find the most probable sequence, and how beam search narrows the gap.",
                "Apply temperature, top-k and nucleus truncation to a next-token distribution by hand, including the tie and boundary rules of Step 8 of the build.",
                "Choose a decoding rule for a task and measure its effect on validity, diversity and repetition rather than judging from a few samples.",
            ],
            "sections": [
                {
                    "title": "Search: greedy and beam",
                    "body": (
                        "A model defines a probability for every continuation, but generating text means choosing one. Search methods look for a continuation of high probability. Greedy decoding takes the most probable token at each step. It is fast and deterministic, but it is short-sighted: the best first token can lead to a poor second one. In the lesson code greedy decoding picks 'a x' with probability 0.140, while 'b x', whose first token was only second best, has probability 0.315."
                        "\n\n"
                        "Beam search keeps the B most probable partial sequences at each step, extends each by every token, and again keeps the best B. With B = 2 it finds 'b x' in the example. Its cost grows linearly with B, and it is still not exact for long sequences. Because every extra token multiplies in a probability below 1, beam search favours short outputs, so implementations usually normalise scores by length."
                        "\n\n"
                        "Search suits tasks with one correct output and a model that is reliable near the top of its distribution: translation, transcription, short answers, code completion with tests. For open-ended text, maximising probability has a known failure: Holtzman and colleagues (2019) showed that text which is too probable is bland and repetitive."
                    ),
                },
                {
                    "title": "Sampling and temperature",
                    "body": (
                        "Sampling draws each token at random from the model's distribution, so repeated runs give different texts, and the distribution of generated text matches the model's. A temperature τ reshapes the distribution before sampling:"
                        "\n\n"
                        "    p_i(τ) = e^(z_i/τ) / Σ_j e^(z_j/τ)"
                        "\n\n"
                        "τ = 1 leaves the model unchanged; τ < 1 sharpens it towards greedy decoding, and as τ → 0 sampling becomes greedy; τ > 1 flattens it towards the uniform distribution. Raising probabilities to a power is all temperature does: at τ = 0.5 every probability is squared and renormalised."
                        "\n\n"
                        "Temperature trades reliability against variety. In Step 8 of the build, sampling at τ = 0.7 gives sentences that are 100% grammatical and 97% distinct; at τ = 1, 88% are grammatical; at τ = 1.5 only 30.5%. A higher temperature does not make the model more creative, it makes it trust its least reliable predictions more."
                    ),
                },
                {
                    "title": "Truncation: top-k and nucleus",
                    "body": (
                        "A model's distribution has a long tail: thousands of tokens each get a tiny probability, and together they hold a noticeable share. If the tail holds 5% at each step, a 20-token sample draws at least one tail token with probability 1 − 0.95^20 = 64%. Truncation removes the tail before sampling."
                        "\n\n"
                        "- Top-k keeps the k most probable tokens and renormalises. It is simple, but k is fixed: too many where the model is sure, too few where it is unsure.\n- Nucleus (top-p) sampling keeps the smallest set of most probable tokens whose probabilities add up to at least p, then renormalises. The set adapts: one token when the model is confident, many when it is not."
                        "\n\n"
                        "The lesson code shows the difference. After 'b', where the model gives 0.9 to x, the nucleus with p = 0.8 keeps only x, while top-2 also keeps y at 0.05; after 'a', where three tokens have 0.35, 0.35 and 0.3, the nucleus keeps all three and top-2 drops one. In Step 8 of the build, nucleus sampling with p = 0.9 is 100% grammatical and 98% distinct, and adding it to temperature 1.5 lifts grammaticality from 30.5% to 85.5%. Top-k with k = 5 starts sentences with only 5 different words, where the grammar allows 13."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one distribution, four decoding rules",
                "body": (
                    "A model's next-token distribution over five tokens is p = (0.50, 0.20, 0.15, 0.10, 0.05)."
                    "\n\n"
                    "- Greedy decoding takes token 1, every time.\n- Temperature 0.5 squares and renormalises: (0.25, 0.04, 0.0225, 0.01, 0.0025) / 0.325 = (0.769, 0.123, 0.069, 0.031, 0.008). Temperature 2 takes square roots instead and gives (0.340, 0.215, 0.186, 0.152, 0.107), much flatter.\n- Top-k with k = 2 keeps 0.50 and 0.20 and renormalises them to 0.714 and 0.286.\n- Nucleus sampling with p = 0.8 looks at the mass before each token in order, 0, 0.50, 0.70, 0.85 and 0.95, and keeps the tokens whose preceding mass is below 0.8: the first three, renormalised to (0.588, 0.235, 0.176)."
                    "\n\n"
                    "Over 20 steps the differences add up. If the two least likely tokens, with 0.15 of the mass between them, are mostly errors, plain sampling draws at least one of them with probability 1 − 0.85^20 = 96%, while top-2 and the nucleus never draw them. The nucleus keeps the third token, worth 0.15, because without it the kept mass would be only 0.70."
                ),
            },
            "code": {
                "title": "Greedy, beam and exhaustive search, and adaptive truncation",
                "source": _CODE_DECODING,
                "explanation": "Greedy decoding takes 'a' (0.4) and then 'x', for a sequence probability of 0.140. Beam search with width 2 also keeps 'b' (0.35), whose best continuation 'x' has 0.9, and finds 'b x' with 0.315, the same as exhaustive search over all nine sequences. The nucleus with p = 0.8 keeps three tokens after the uncertain 'a', one after the confident 'b' and two after 'c', while top-2 keeps two tokens every time.",
            },
            "practice": [
                "In Step 8 of the build notebook, add the rules 'top-k 20' and 'temperature 0.7 + nucleus 0.9' to the table and compare their validity, diversity and number of first words with the rules already there.",
                "Write a beam search of width 3 for the build's trained model using model_forward, and compare the probability of its best sentence with the greedy sentence's. Does beam search also return a single sentence every time?",
                "In section 6 of the lab notebook, change the nucleus from p = 0.8 to p = 0.95 and report how the share of looping sentences changes.",
            ],
            "build_step": 8,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Evaluating language models",
            "definition": "Measuring held-out likelihood, performance on benchmark tasks, and human or model judgements of quality, safety and factuality, each of which answers a different question.",
            "application": "Report perplexity for modelling quality, task accuracy for capabilities and targeted tests for behaviour, and check benchmarks for overlap with the training data.",
            "pitfall": "Treating one benchmark score as general capability, when leaked test items and prompt wording can move the score without any real improvement.",
            "objectives": [
                "Distinguish what held-out likelihood, benchmark accuracy and human or model judgements each measure, and choose the right one for a claim.",
                "Put a standard error on a benchmark accuracy and on a difference between two models, and report results over several seeds.",
                "Detect possible test-set contamination with n-gram overlap, and design targeted tests of specific behaviour, such as the build's per-word analysis.",
            ],
            "sections": [
                {
                    "title": "Three kinds of evidence",
                    "body": (
                        "Held-out likelihood measures how well a model predicts text like its test set. It is cheap, uses every token, and is directly what the model was trained for, which makes it the standard way to compare models during development, provided the tokeniser and the test text are the same."
                        "\n\n"
                        "Benchmark tasks measure capabilities: the share of questions answered correctly, of programs that pass their tests, of translations close to a reference. They speak to what users care about, but each benchmark covers a narrow slice of behaviour, small changes to the prompt can move the score, and generation settings such as the decoding rule are part of what is measured."
                        "\n\n"
                        "Judgements by people, or by another model acting as a judge, assess what has no automatic answer: helpfulness, faithfulness to a source, tone, safety. They need clear instructions, several raters, agreement statistics and, for model judges, checks for systematic preferences such as favouring longer answers."
                        "\n\n"
                        "Each kind answers a different question, and a good evaluation report says which question it answers. A lower perplexity does not prove that a model answers questions better, and a higher benchmark score does not prove that it models text better."
                    ),
                },
                {
                    "title": "Uncertainty: seeds, items and comparisons",
                    "body": (
                        "Every evaluation number is an estimate. On a benchmark of n independent items, an accuracy p has a standard error of about √(p(1 − p)/n): with 500 items and p ≈ 0.7 that is two percentage points, so a 95% interval is about ±4 points. Two models scored on the same items should be compared item by item, a paired comparison, which is more sensitive than comparing two independent intervals."
                        "\n\n"
                        "Training adds its own variation. Two runs that differ only in the random seed give different models, so a claim about a training method needs several seeds. The final section of the build trains three fresh seeds, and their test perplexities are 2.192, 2.189 and 2.240: one of the three never learned the pronoun agreement. A single run could have told either story, and any difference between methods must be judged against that spread."
                        "\n\n"
                        "Settings tuned on the test set inflate its score. The build fixes every setting using only the training and validation splits, draws its test sentences from a separately seeded generator, and scores them once, at the end, with training seeds used nowhere else. Large evaluations need the same discipline: fix the prompts, the decoding settings and the scoring rules before looking at test results."
                    ),
                },
                {
                    "title": "Contamination and targeted tests",
                    "body": (
                        "A test item that also appears in the training data measures memory, not ability. Web-scale training corpora contain many published benchmarks, so overlap must be checked rather than assumed away. The usual check compares long n-grams of words or tokens between each test item and the training data, and reports scores separately on items with and without overlap. In the lesson code, an item copied from the training text shares 83% of its 8-word windows with it, while a new item shares none."
                        "\n\n"
                        "Overlap is not always leakage. In the build corpus, 132 of the 500 test sentences also occur in the training split because the language is small: a scene has only 768 possible forms. Such duplicates are genuine draws from the same distribution, and the right response is to report them, not to remove them silently."
                        "\n\n"
                        "Targeted tests measure one behaviour at a time. The build adds up each model's cost on three kinds of word whose correct form is fixed by earlier context, and finds that the 8-gram pays 1.021 bits per pronoun, while two of the three fresh transformers pay 0.015 and 0.008 bits and the third 1.003. A single perplexity hides that; a targeted test shows where a model succeeds and fails."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: is a 2-point lead real?",
                "body": (
                    "Model A answers 356 of 500 benchmark questions correctly (71.2%) and model B 345 (69.0%). Each accuracy has a standard error of about two points:"
                    "\n\n"
                    "    SE_A = √(0.712 × 0.288 / 500) = 0.0203,   SE_B = √(0.690 × 0.310 / 500) = 0.0207"
                    "\n\n"
                    "giving 95% intervals of 67.2% to 75.2% for A and 64.9% to 73.1% for B. Treating the two scores as independent, the difference of 2.2 points has a standard error of 2.89 points and z = 0.76: far from conclusive. A paired analysis of the items on which the models disagree would be more sensitive, but with a gap this small it would still need many more items to settle the question."
                    "\n\n"
                    "Now suppose an overlap check finds that 40 of the 500 questions appear in A's training data, and that A answers 39 of them correctly. On the 460 clean questions A scores (356 − 39) / 460 = 68.9%, level with B's 69.0%. The apparent lead was memory. Contamination checks belong in the report next to the score itself."
                ),
            },
            "code": {
                "title": "How contamination inflates a benchmark score",
                "source": _CODE_EVALUATION,
                "explanation": "The simulated model solves 60% of genuinely new items and 98% of items it saw in training. Without leakage the reported accuracy is 0.612. With 10% of the items leaked it rises to 0.649, and with 30% to 0.708, although the score on the clean items stays at 0.612 and 0.581, both within their intervals of 0.60. The overlap check finds 83% of an item's 8-word windows in the training text when the item was copied from it, and 0% for a new item.",
            },
            "practice": [
                "In the final section of the build notebook, compute the test perplexity of the 8-gram and of one fresh-seed transformer separately on the 132 test sentences that also occur in training and on the other 368. Does the transformer's advantage change?",
                "Use per_role_bits from the build notebook to evaluate the seed-0 model as well as the fresh seeds, and say whether the targeted test tells the same story as the overall perplexity.",
                "In the lesson code, leak 30% of the items but let the model solve only 70% of them. By how much does the reported accuracy overstate the clean accuracy now?",
            ],
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "Fine-tuning and adaptation",
            "definition": "Further training a pretrained model on task or instruction data, either updating every weight or only small added parameters such as low-rank adapters.",
            "application": "Low-rank adaptation trains a small fraction of the parameters while the base model stays frozen, so many adapters can share one base model.",
            "pitfall": "Fine-tuning on a narrow dataset with a high learning rate, which erodes abilities the base model had (catastrophic forgetting).",
            "objectives": [
                "Describe full fine-tuning and instruction tuning, and the settings that keep a pretrained model's abilities intact.",
                "Implement a low-rank adapter, explain its zero initialisation and α/r scaling, and fold it into the base weights after training.",
                "Count the trainable and stored parameters of full fine-tuning and of adapters for several tasks, and plan an evaluation that also checks the original abilities.",
            ],
            "sections": [
                {
                    "title": "From pretraining to a task",
                    "body": (
                        "Pretraining on large amounts of text gives a model general knowledge of language; fine-tuning continues training on data for one purpose. The data can be labelled examples of a task, such as questions with answers, or many tasks written as instructions with good responses, which teaches the model to follow instructions in general. Casting every task as text in and text out, as Raffel and colleagues (2019) did with T5, lets one model and one loss serve them all: the next-token cross-entropy, usually computed only on the response tokens."
                        "\n\n"
                        "Fine-tuning uses far less data than pretraining, so its settings are cautious: a learning rate well below the pretraining peak, few passes over the data, and evaluation on held-out examples of the task after each pass. A fine-tuning set that is narrow, repetitive or noisy teaches exactly those properties."
                        "\n\n"
                        "Full fine-tuning updates every weight. That gives the most freedom but costs as much memory as training itself, including the optimiser state, and produces a complete copy of the model for every task, which becomes expensive when there are many tasks or many users with their own versions."
                    ),
                },
                {
                    "title": "Low-rank adaptation",
                    "body": (
                        "Low-rank adaptation (LoRA, Hu and colleagues, 2021) freezes the pretrained weights and learns a correction of low rank r next to selected weight matrices. For a frozen matrix W of shape d_in × d_out, the adapted layer computes"
                        "\n\n"
                        "    y = x·W + (α/r) · x·A·B,   A: d_in × r,   B: r × d_out"
                        "\n\n"
                        "Only A and B are trained: r·(d_in + d_out) numbers instead of d_in·d_out. B starts at zero, so the adapted model begins exactly where the base model was, and the factor α/r keeps the size of the update roughly independent of the chosen rank. After training, the update can be folded into the base weights, W′ = W + (α/r)·A·B, so the adapted model runs as fast as the original; or it can be kept separate, so that one base model serves many tasks by switching small adapters."
                        "\n\n"
                        "The method rests on the hypothesis that the change a task needs has a low intrinsic rank. Practice supports it for many tasks, but not for all: tasks far from the pretraining data may need a higher rank or full fine-tuning. Exercise 3 of the build implements the adapted layer on one of the trained model's matrices."
                    ),
                },
                {
                    "title": "What to adapt and how to check it",
                    "body": (
                        "Three choices define an adaptation: which matrices get adapters (often the attention projections, sometimes the MLP too), the rank r, and the data. Higher ranks and more matrices add capacity and memory; the right setting is found on validation data like any other hyperparameter."
                        "\n\n"
                        "Evaluation must cover two things: the new task, and the abilities the model had before. A fine-tuned model that is excellent at the task but has lost general abilities, or no longer follows the safety behaviour learned earlier, is a regression, and it only shows up if the original evaluations are run again. Keep a fixed suite of pre-existing tests and compare it before and after."
                        "\n\n"
                        "Prompting, giving instructions and examples in the input without changing any weights, is the cheapest adaptation of all and the baseline every fine-tuning effort should beat. Retrieval, supplying relevant documents at inference time, is often better than fine-tuning for knowledge that changes, because a document can be updated without retraining."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: adapters for a family of tasks",
                "body": (
                    "Take a square weight matrix with d_in = d_out = 4096. Fully fine-tuned, it has 4096 × 4096 = 16,777,216 trainable numbers. A rank-8 adapter has"
                    "\n\n"
                    "    A: 4096 × 8 = 32,768,   B: 8 × 4096 = 32,768,   65,536 in total"
                    "\n\n"
                    "0.39% of the matrix. With α = 16 the update is scaled by α/r = 2."
                    "\n\n"
                    "Suppose a model has 32 layers and adapters are placed on four such matrices per layer. Full fine-tuning of those matrices trains 2,147,483,648 numbers, and every task needs its own copy of them; the adapters train 8,388,608 numbers, about 8.4 million. For 100 tasks the adapters together hold 838,860,800 numbers, still fewer than half of one fully fine-tuned copy of those matrices."
                    "\n\n"
                    "Memory during training shrinks too, because Adam keeps two moments only for trainable numbers. The frozen weights still have to be held, and activations still flow through the whole model, so the saving is large but not proportional to the parameter counts."
                ),
            },
            "code": {
                "title": "A low-rank adapter: zero start, merging and storage",
                "source": _CODE_LORA,
                "explanation": "With B at zero the adapted layer reproduces the base layer exactly (True). After a pretend training step, folding (α/r)·A·B into W gives the same outputs as the two-path computation (True), and the update has rank 8. For a 512 × 512 matrix the adapter trains 8,192 numbers, 3.12% of the 262,144 in the matrix. Stored for 100 tasks, one base plus adapters needs 1,081,344 numbers, against 26,214,400 for 100 full copies.",
            },
            "practice": [
                "Do Exercise 3 of the build notebook (lora_forward) and verify that B = 0 leaves the outputs of the trained W1 unchanged.",
                "Fine-tune the build's trained model for 200 steps on scene sentences only (rows of X_train whose sentence starts with 'the') with a learning rate of 3e-3, then compare its validation perplexity on stories before and after. What has been forgotten?",
                "Count the trainable parameters of rank-4 adapters on Wq and Wv of the build's model, and compare them with the model's 24,592 parameters.",
            ],
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "Risks, bias and limits",
            "definition": "Fluent but false statements, reproduction of biases and of private or copyrighted training text, misuse, and the energy and compute costs of training and serving these models.",
            "application": "Document training data and intended use, evaluate harmful outputs and disparities across groups, and keep people responsible for consequential uses.",
            "pitfall": "Taking fluent output as evidence of correctness or understanding: check claims against sources before relying on them.",
            "objectives": [
                "Explain why a model trained on next-token likelihood produces fluent statements that can be false, and name practical safeguards.",
                "Demonstrate memorisation of a rare training string and explain how duplication and model capacity affect it.",
                "Design a disparity audit with enough samples to detect a difference, and test it with a confidence interval.",
            ],
            "sections": [
                {
                    "title": "Fluent is not the same as true",
                    "body": (
                        "A language model is trained to make the next token likely, not to make statements true. Plausible text and true text overlap a great deal, which is why models are useful, but where they part the model has no built-in way to notice: it produces a confident, well-formed citation, figure or quotation that does not exist with the same fluency as a real one."
                        "\n\n"
                        "The build shows the mechanism in miniature. Its transformer generates grammatical sentences, and between 58.8% and 82% of the valid samples of each sampling rule are new: combinations it never saw. Grammar was all it learned; whether Anna really painted a red cup is a question the model cannot even represent. Real models learn far more about the world, but the training signal is still likelihood."
                        "\n\n"
                        "Practical safeguards follow from the mechanism. Supply relevant sources at inference time and ask the model to quote them; check generated facts against those sources; measure factual accuracy on questions with known answers; and calibrate, so that the model's confidence means something. None of these makes a model reliable on its own, which is why consequential uses keep a person in the loop."
                    ),
                },
                {
                    "title": "Memorisation and private data",
                    "body": (
                        "A model with enough capacity can store rare strings from its training data verbatim and reproduce them when prompted with their beginning. The lesson code makes the point with a character model: an 8-character context reproduces a made-up card number after seeing it once among 2,660 characters of other text, while a 3-character context does not. Researchers have extracted verbatim training passages, including personal details, from deployed models by exactly this kind of prompting."
                        "\n\n"
                        "Three factors drive memorisation: repetition (strings duplicated in the training data are memorised far more readily), capacity (larger models memorise more), and uniqueness of the prefix (a distinctive opening points to one continuation). The defences start with the data: remove personal information and secrets before training, deduplicate, and respect the terms under which text was collected. Training with differential privacy bounds what any single example can contribute, at a cost in accuracy. Testing for memorisation, by prompting with prefixes of planted or known-sensitive strings, belongs in the evaluation."
                        "\n\n"
                        "Copyrighted text raises the same technical question, reproduction of training data, with legal and ethical stakes that depend on jurisdiction and use."
                    ),
                },
                {
                    "title": "Bias, disparities and cost",
                    "body": (
                        "Training text reflects the people who wrote it and the times they wrote in, including their stereotypes and their imbalances. A model trained on it reproduces associations between groups and roles, quality differences between dialects and languages, and the tokeniser's own unequal costs across languages. Measuring these effects needs a plan: templates or prompts that vary only the group, enough samples per group, a pre-registered metric, and a statistical test, because random variation between small samples looks like bias."
                        "\n\n"
                        "Responsible release documents the training data, the intended uses and the known limits: model cards for the model and datasheets for the data. Evaluations of harmful outputs and of disparities across groups go into the same report, with their uncertainty."
                        "\n\n"
                        "Training and serving large models also use substantial energy and hardware, with environmental and financial costs that fall on people who may never use the model. Reporting the compute used, and preferring the smallest model that does the job, are concrete steps; the 6ND arithmetic of the scaling lesson gives a first estimate of the compute."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a disparity audit with a significance test",
                "body": (
                    "An audit prompts a model 400 times with sentences about group A and 400 times with otherwise identical sentences about group B, and a fixed classifier flags harmful completions: 48 for group A (12%) and 28 for group B (7%)."
                    "\n\n"
                    "Is the 5-point difference more than noise? Under the null hypothesis of equal rates, the pooled rate is 76 / 800 = 0.095, and"
                    "\n\n"
                    "    z = (0.12 − 0.07) / √(0.095 × 0.905 × (1/400 + 1/400)) = 2.41"
                    "\n\n"
                    "which gives a two-sided p-value of 0.016. The 95% confidence interval for the difference, using separate standard errors, runs from 1.0 to 9.0 percentage points. The model flags group A about 1.7 times as often, and the difference is unlikely to be chance."
                    "\n\n"
                    "With 100 prompts per group and the same rates, z would be only 2.41 / 2 = 1.21 and the difference would not be distinguishable from noise: small audits miss real disparities. The classifier is itself a model with its own biases, so its error rates for each group should be checked on human-labelled samples before its flags are trusted."
                ),
            },
            "code": {
                "title": "A character n-gram memorises a planted secret",
                "source": _CODE_RISKS,
                "explanation": "Without the secret in the training text the 8-character model cannot continue the prompt at all (''), and the 3-character model produces generic text ('due next week . '). Once the made-up card number appears a single time among 20 repetitions of ordinary text, the 8-character model completes the prompt with it exactly ('4417 2096 5183 .'), and still does with 3 copies; the 3-character model never does. Longer contexts mean more capacity to store a rare string.",
            },
            "practice": [
                "In Step 2 of the build notebook, add a made-up 'secret' sentence spelled with letters from the corpus, such as 'the secret is four red bells .', three times to train_ids, rebuild the tables with ngram_counts, and use interpolated_prob to pick the most probable token repeatedly after 'the secret is'. Is the secret reproduced, and does it still happen with n = 3?",
                "Write a model card for the build's transformer: training data, intended use, the evaluation results of the final section, known limits, and three uses it must not be put to.",
                "Redo the worked example's audit with 100 prompts per group at the same rates, then find the smallest number of prompts per group at which a 12% against 7% difference gives z above 1.96.",
            ],
        },
    ],
    "references": [
        {"title": "Vaswani et al. (2017), Attention Is All You Need", "url": "https://arxiv.org/abs/1706.03762"},
        {"title": "Sennrich, Haddow and Birch (2015), Neural Machine Translation of Rare Words with Subword Units", "url": "https://arxiv.org/abs/1508.07909"},
        {"title": "Holtzman et al. (2019), The Curious Case of Neural Text Degeneration", "url": "https://arxiv.org/abs/1904.09751"},
        {"title": "Kaplan et al. (2020), Scaling Laws for Neural Language Models", "url": "https://arxiv.org/abs/2001.08361"},
        {"title": "Raffel et al. (2019), Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer", "url": "https://arxiv.org/abs/1910.10683"},
        {"title": "Hu et al. (2021), LoRA: Low-Rank Adaptation of Large Language Models", "url": "https://arxiv.org/abs/2106.09685"},
        {"title": "Jurafsky and Martin, Speech and Language Processing, 3rd edition draft (free book)", "url": "https://web.stanford.edu/~jurafsky/slp3/"},
        {"title": "Dive into Deep Learning, attention mechanisms and transformers (free book)", "url": "https://d2l.ai/chapter_attention/index.html"},
    ],
    "capstone": {
        "title": "A small language model, measured",
        "brief": "Train a small autoregressive transformer from scratch on a public-domain or synthetic corpus, compare it with n-gram baselines on held-out text, study how model size, context length and decoding change its behaviour, and document it with a model card.",
        "deliverables": [
            "A documented corpus with its licence, a tokeniser trained on the training split only, and frozen train, validation and test splits",
            "n-gram baselines and a transformer with recorded hyperparameters, seeds and training curves",
            "Perplexity (and bits per character) on the test split, plus ablations of model size and context length",
            "A decoding study comparing greedy, temperature and nucleus sampling, and a model card covering limits and risks",
        ],
        "rubric": [
            "Models are compared on identical held-out text, with tokeniser effects controlled",
            "Gradients of the hand-written layers are checked numerically",
            "Claims about generation quality are supported by samples and measurements, not impressions",
            "The model card states what the model must not be used for",
        ],
    },
    "ethical_note": (
        "Language models produce fluent text that can be false, biased or harmful, and can reproduce private or "
        "copyrighted passages from their training data. Use corpora you are allowed to use, evaluate outputs for "
        "harms and disparities, label generated text, and keep a person accountable for any consequential use."
    ),
    "notebook_title": "Tokenisation, n-grams and attention from scratch",
    "notebook_description": "Builds the classic pieces on an eight-sentence passage written for the notebook: perplexity, byte-pair-encoding merges (20 merges give 1.40 characters per token and spell the unseen 'millstone' from known pieces), an add-k bigram whose test perplexity is infinite without smoothing and 10.024 with k = 0.03 chosen on validation sentences, causal scaled dot-product attention (unscaled, the largest of ten weights averages 0.957 at d = 512) and temperature, top-k and nucleus sampling, which make the bigram's text safer but loopier; bits per character and interpolated smoothing are the exercises.",
    "notebook_authored": True,
    "from_scratch": {
        "title": "Build an autoregressive language model",
        "summary": (
            "You build a small decoder-only language model with nothing but NumPy: a byte-pair-encoding tokeniser, an interpolated n-gram baseline scored by perplexity and bits per character, a neural bigram model trained with Adam, causal self-attention and a pre-norm transformer block with hand-written backward passes, the full model with a gradient check on every parameter, a training loop with warm-up, cosine decay and gradient clipping, and temperature, top-k and nucleus sampling. The corpus comes from a seeded grammar whose exact sentence probabilities are known, so every model is measured against the best achievable perplexity."
            "\n\n"
            "Building each piece yourself is how you learn where language-model results go wrong: a tokeniser fitted on test text, perplexities compared across tokenisers, a gradient that was never checked, a mask that lets the model read the answer, a result from one lucky seed. You need NumPy, the chain rule for matrices, and the lessons on perplexity, attention and the transformer block."
        ),
        "notebook": {
            "path": "language-models-from-scratch/build_from_scratch.ipynb",
            "title": "Build it from scratch: an autoregressive language model in NumPy",
            "description": "A guided NumPy notebook in eight steps with 25 functions to write and 3 exercises, each checked against a hidden reference: BPE, an interpolated n-gram, a neural bigram with Adam, causal attention, layer norm and a transformer block with gradient checks, training, and decoding, ending with three fresh-seed transformers compared with the tuned n-gram and the generator's exact floor on the test split.",
        },
        "estimated_minutes": 240,
        "steps": [
            {
                "title": "A byte-pair-encoding tokeniser",
                "goal": "Learn merges from chunk counts on the training split only, with a fixed tie-break, and encode text by applying the merges in the order they were learned.",
                "you_write": [
                    "count_pairs(word_counts)",
                    "merge_pair(symbols, pair)",
                    "train_bpe(word_counts, n_merges)",
                    "bpe_encode(text, merges)",
                ],
                "check": "150 merges give a vocabulary of 176 tokens, 12.03 tokens per sentence and 4.06 characters per token, and decode(encode(s)) == s for all 4000 sentences.",
            },
            {
                "title": "Perplexity and an interpolated n-gram baseline",
                "goal": "Score models by perplexity and bits per character, count n-grams with EOS padding, and interpolate every order down to the uniform distribution with weights λ(h) = c(h) / (c(h) + β·u(h)) tuned on the validation split.",
                "you_write": [
                    "perplexity(log_probs)",
                    "ngram_counts(sequences, n)",
                    "interpolated_prob(tables, context, token, beta, vocab_size)",
                ],
                "check": "The best validation setting is n = 8 with β = 8, perplexity 2.385 against 2.164 for the generator; the generator's 0.2918 bits per character are the same under BPE tokens (perplexity 2.164) and single characters (1.224).",
            },
            {
                "title": "Embeddings, softmax and Adam: a neural bigram model",
                "goal": "Write the softmax cross-entropy and its gradient, a central-difference gradient checker, the backward pass of an embedding-plus-softmax model with np.add.at, and Adam, then train the model.",
                "you_write": [
                    "softmax_cross_entropy(logits, targets, mask)",
                    "numerical_gradient(f, x, eps=1e-6)",
                    "bigram_loss_and_grads(params, inputs, targets, mask)",
                    "adam_update(param, grad, m, v, t, lr)",
                ],
                "check": "Every gradient check agrees to a relative error below 1e-9, and after 1000 Adam steps the neural bigram's validation perplexity is 3.572, against 3.567 for the count bigram.",
            },
            {
                "title": "Causal self-attention, forward and backward",
                "goal": "Implement single-head scaled dot-product attention with a causal mask and derive its backward pass, including the softmax Jacobian and the three paths into the input.",
                "you_write": [
                    "attention_forward(x, Wq, Wk, Wv, Wo)",
                    "attention_backward(dout, x, Wq, Wk, Wv, Wo)",
                ],
                "check": "Relative errors between 5e-11 and 5e-10 for the input and all four weight matrices, earlier outputs unchanged when later inputs change, and without the 1/√d scaling the largest of 8 attention weights averages 0.945 at d = 256, against 0.366 with it.",
            },
            {
                "title": "The transformer block: layer norm, MLP and residuals",
                "goal": "Write layer normalisation forward and backward and a pre-norm block with a GELU MLP and two residual connections, and check every gradient.",
                "you_write": [
                    "layer_norm_forward(x, gamma, beta, eps=1e-5)",
                    "layer_norm_backward(dout, x, gamma, eps=1e-5)",
                    "block_forward(x, p)",
                    "block_backward(dout, x, p)",
                ],
                "check": "The block's gradient check over the input and all twelve parameter arrays has a largest relative error of 8.9e-10, and a uniform upstream gradient gives a zero input gradient through layer norm.",
            },
            {
                "title": "The full model and its gradient check",
                "goal": "Add token and learned position embeddings, the final layer norm and the output layer, and verify the whole decoder-only model end to end.",
                "you_write": [
                    "model_forward(params, inputs)",
                    "model_loss_and_grads(params, inputs, targets, mask)",
                ],
                "check": "All 18 parameter arrays pass the gradient check (largest relative error 4.3e-9), earlier logits ignore later tokens, and the 24,592-parameter model starts at a loss of 5.1732, against ln 176 = 5.1705.",
            },
            {
                "title": "Training: warm-up, decay and gradient clipping",
                "goal": "Write a warm-up-plus-cosine learning-rate schedule and clipping by the global norm, and train the transformer with Adam on the training split.",
                "you_write": [
                    "lr_schedule(step, total_steps, peak_lr, warmup_steps, final_fraction=0.1)",
                    "clip_by_global_norm(grads, max_norm)",
                ],
                "check": "With seed 0 the training loss falls from 5.170 to 0.781 in 800 steps, clipping acts on 92% of the first 100 steps and 2% of the rest, and the validation perplexity is 2.189, against 2.385 for the n-gram and 2.164 for the generator.",
            },
            {
                "title": "Decoding: temperature, top-k and nucleus sampling",
                "goal": "Turn next-token distributions into text with temperature, top-k and nucleus truncation and inverse-CDF sampling, and measure validity and diversity against the grammar.",
                "you_write": [
                    "apply_temperature(logits, temperature)",
                    "top_k_filter(probs, k)",
                    "top_p_filter(probs, p)",
                    "sample_token(probs, u)",
                ],
                "check": "Over 200 samples greedy decoding repeats one sentence, sampling at temperature 1 is 88% grammatical and at 1.5 only 30.5%, and nucleus sampling with p = 0.9 is 100% grammatical and 98% distinct.",
            },
        ],
        "outcome": "A working language model written from scratch. On a test split scored once, three transformers trained from fresh seeds reach perplexities of 2.192, 2.189 and 2.240 (2.207 on average), against 2.367 for the tuned 8-gram and 2.163 for the generator, or 0.3044 against 0.3313 and 0.2967 bits per character. Two of them learned the pronoun agreement that costs the n-gram 1.021 bits per pronoun (0.015 and 0.008 bits); the third did not (1.003), so the transformer wins on this corpus, built so that long context matters, by a margin that depends on the seed.",
    },
}
