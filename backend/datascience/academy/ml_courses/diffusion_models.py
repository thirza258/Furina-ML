"""Course 58: Diffusion and Generative Models.

See ``datascience.academy.ml_courses`` for the lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_LIKELIHOOD = r'''import numpy as np

rng = np.random.default_rng(0)
angles = rng.uniform(0, 2 * np.pi, 400)
data = np.c_[np.cos(angles), np.sin(angles)] + 0.1 * rng.standard_normal((400, 2))
train, held = data[:200], data[200:]

def kde_log_density(x, centres, h):
    """Log-density of a Gaussian kernel density estimate with bandwidth h."""
    sq = ((x[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    log_k = -sq / (2 * h * h) - np.log(2 * np.pi * h * h)
    return np.logaddexp.reduce(log_k, axis=1) - np.log(len(centres))

for h in (0.01, 0.05, 0.1, 0.3):
    train_ll = kde_log_density(train, train, h).mean()
    held_ll = kde_log_density(held, train, h).mean()
    # Sampling from a KDE: pick a training point, add kernel noise
    samples = train[rng.integers(0, 200, 200)] + h * rng.standard_normal((200, 2))
    nn = np.sqrt(((samples[:, None] - train[None]) ** 2).sum(axis=2)).min(axis=1)
    print(f"h = {h:4}: train log-lik {train_ll:6.2f}, held-out {held_ll:6.2f}, "
          f"median distance of a sample to its nearest training point {np.median(nn):.3f}")
held_nn = np.sqrt(((held[:, None] - train[None]) ** 2).sum(axis=2)).min(axis=1)
print(f"for comparison, held-out points sit a median {np.median(held_nn):.3f} from the nearest training point")
'''

_CODE_AUTOREGRESSIVE = r'''import numpy as np
from sklearn.datasets import load_digits

X = (load_digits().data > 7).astype(float)          # binarise: ink or no ink
order = np.random.default_rng(0).permutation(len(X))
train, test = X[order[:1200]], X[order[1200:]]
mask = np.triu(np.ones((64, 64)), k=1)              # pixel j may depend only on pixels i < j

def logits(W, b, x):
    return x @ (W * mask) + b

W, b = np.zeros((64, 64)), np.zeros(64)
for _ in range(300):                                # full-batch gradient ascent on log-likelihood
    p = 1 / (1 + np.exp(-logits(W, b, train)))
    grad = train - p
    W += 0.5 * (train.T @ grad) / len(train) * mask
    b += 0.5 * grad.mean(axis=0)

def bits_per_image(p, x):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(x * np.log2(p) + (1 - x) * np.log2(1 - p)).sum(axis=1).mean()

independent = np.clip(train.mean(axis=0), 1e-3, 1 - 1e-3)
print(f"test bits per image, independent pixels: {bits_per_image(np.broadcast_to(independent, test.shape), test):.1f}")
print(f"test bits per image, autoregressive:     {bits_per_image(1 / (1 + np.exp(-logits(W, b, test))), test):.1f}")

rng = np.random.default_rng(1)
x = np.zeros((5, 64))
for j in range(64):                                  # sampling: 64 sequential passes
    x[:, j] = rng.random(5) < 1 / (1 + np.exp(-logits(W, b, x)[:, j]))
print("one sample, 8 x 8:")
print("\n".join("".join("#" if v else "." for v in row) for row in x[0].reshape(8, 8)))
'''

_CODE_ELBO = r'''import numpy as np

# Linear-Gaussian model: z ~ N(0, 1), x | z ~ N(w z + b, s2 I); one observed point x
w, b, s2 = np.array([2.0, 1.0]), np.array([0.5, -0.5]), 0.25
x = np.array([1.5, 0.3])

def objective(m, v, beta):
    """E_q[log p(x|z)] - beta * KL(q || N(0,1)) for q = N(m, v), in closed form."""
    resid = x - (m * w + b)
    expected_loglik = -0.5 * (len(x) * np.log(2 * np.pi * s2) + (resid @ resid + v * (w @ w)) / s2)
    kl = 0.5 * (v + m ** 2 - 1 - np.log(v))
    return expected_loglik, kl

# Exact log p(x) and posterior for comparison
cov = np.outer(w, w) + s2 * np.eye(2)
log_px = -0.5 * (2 * np.log(2 * np.pi) + np.log(np.linalg.det(cov)) + (x - b) @ np.linalg.solve(cov, x - b))
print(f"exact log p(x) = {log_px:.4f}")

for beta in (1.0, 10.0, 100.0, 1000.0):
    # The q that maximises the beta-weighted objective (set both derivatives to zero)
    v = beta / (beta + (w @ w) / s2)
    m = (w @ (x - b)) / s2 / (beta + (w @ w) / s2)
    ell, kl = objective(m, v, beta)
    print(f"beta = {beta:6.0f}: q = N({m:.3f}, {v:.4f}), reconstruction term {ell:8.3f}, KL {kl:.4f}, "
          f"ELBO (beta = 1) {ell - kl:8.3f}")
'''

_CODE_GAN = r'''import numpy as np

x = np.linspace(-20, 30, 20001)
dx = x[1] - x[0]
def normal(x, mu):
    return np.exp(-0.5 * (x - mu) ** 2) / np.sqrt(2 * np.pi)

def gan_value(mu):
    """Value of the GAN game at the optimal discriminator, data N(0,1) vs generator N(mu,1)."""
    p, q = normal(x, 0.0), normal(x, mu)
    d = p / (p + q + 1e-300)                         # optimal discriminator D*(x)
    real = np.sum(p * np.log(d + 1e-300)) * dx       # E_data log D*
    fake = np.sum(q * np.log(1 - d + 1e-300)) * dx   # E_gen log(1 - D*)
    return real + fake

for mu in (0.0, 1.0, 2.0, 4.0, 8.0, 12.0):
    v = gan_value(mu)
    jsd = max((v + np.log(4)) / 2, 0.0)              # V(D*, G) = -log 4 + 2 JSD
    slope = (gan_value(mu + 1e-3) - gan_value(mu - 1e-3)) / 2e-3
    print(f"generator mean {mu:4.1f}: JSD {jsd:.4f} (max log 2 = {np.log(2):.4f}), "
          f"d value / d mean {slope:.2e}")
'''

_CODE_FLOW = r'''import numpy as np

def s(x1):  return np.tanh(0.8 * x1)                 # log-scale, any function of x1
def t(x1):  return 0.5 * x1 ** 2 - 1.0               # shift, any function of x1

def forward(x):                                       # affine coupling: y1 = x1, y2 = x2 * exp(s) + t
    return np.c_[x[:, 0], x[:, 1] * np.exp(s(x[:, 0])) + t(x[:, 0])], s(x[:, 0])

def inverse(y):
    return np.c_[y[:, 0], (y[:, 1] - t(y[:, 0])) * np.exp(-s(y[:, 0]))]

rng = np.random.default_rng(0)
x = rng.standard_normal((5, 2))
y, log_det = forward(x)
print(f"inverse(forward(x)) error: {np.abs(inverse(y) - x).max():.1e}")

# Check log|det J| against a numerical Jacobian at the first point
eps, J = 1e-6, np.zeros((2, 2))
for j in range(2):
    d = np.zeros((1, 2)); d[0, j] = eps
    J[:, j] = (forward(x[:1] + d)[0] - forward(x[:1] - d)[0])[0] / (2 * eps)
print(f"log|det J|: analytic {log_det[0]:.6f}, numerical {np.log(abs(np.linalg.det(J))):.6f}")

# Density of y by change of variables: log p_Y(y) = log p_X(inverse(y)) - log|det J|
g = np.linspace(-6, 6, 601)
Y = np.array(np.meshgrid(g, g)).reshape(2, -1).T
X = inverse(Y)
log_pY = -0.5 * (X ** 2).sum(axis=1) - np.log(2 * np.pi) - s(X[:, 0])
print(f"the density of y integrates to {np.exp(log_pY).sum() * (g[1] - g[0]) ** 2:.4f} over the grid")
'''

_CODE_LANGEVIN = r'''import numpy as np

w, m, sd = np.array([0.2, 0.8]), np.array([-4.0, 4.0]), 1.0   # target: 0.2 N(-4, 1) + 0.8 N(4, 1)

def score(x, extra_sigma=0.0):
    """Exact score of the mixture after adding N(0, extra_sigma^2) noise."""
    var = sd ** 2 + extra_sigma ** 2
    log_r = np.log(w) - 0.5 * (x[:, None] - m) ** 2 / var
    r = np.exp(log_r - log_r.max(axis=1, keepdims=True))
    r /= r.sum(axis=1, keepdims=True)
    return (r * -(x[:, None] - m) / var).sum(axis=1)

rng = np.random.default_rng(0)
start = rng.uniform(-8, 8, 2000)

x = start.copy()                                     # one noise level, 1,000 steps
for _ in range(1000):
    x = x + 0.05 * score(x) + np.sqrt(0.1) * rng.standard_normal(x.shape)
print(f"Langevin at one level:   {np.mean(x > 0):.3f} in the right-hand mode (true 0.8)")

x = start.copy()                                     # annealed: 10 levels, 100 steps each
sigmas = np.geomspace(10, 0.1, 10)
for sigma in sigmas:
    step = 0.005 * sigma ** 2 / sigmas[-1] ** 2
    for _ in range(100):
        x = x + step * score(x, sigma) + np.sqrt(2 * step) * rng.standard_normal(x.shape)
print(f"annealed Langevin:       {np.mean(x > 0):.3f} in the right-hand mode")
print(f"right-hand mode after annealing: mean {x[x > 0].mean():.2f}, sd {x[x > 0].std():.2f} (true 4 and 1)")
'''

_CODE_FORWARD = r'''import numpy as np

def alpha_bars(betas):
    return np.concatenate([[1.0], np.cumprod(1 - betas)])

def cosine_alpha_bars(T, s=0.008):
    f = np.cos((np.arange(T + 1) / T + s) / (1 + s) * np.pi / 2) ** 2
    return alpha_bars(np.clip(1 - f[1:] / f[:-1], 0, 0.999))

schedules = {
    "linear 1e-4..0.02, T = 1000": alpha_bars(np.linspace(1e-4, 0.02, 1000)),
    "linear 1e-4..0.02, T = 100": alpha_bars(np.linspace(1e-4, 0.02, 100)),
    "linear 1e-3..0.2,  T = 100": alpha_bars(np.linspace(1e-3, 0.2, 100)),
    "cosine,            T = 100": cosine_alpha_bars(100),
}
for name, ab in schedules.items():
    T = len(ab) - 1
    half = ab[T // 2]
    print(f"{name}: alpha_bar at T/2 = {half:.4f}, at T = {ab[-1]:.2e}, "
          f"signal coefficient at T = {np.sqrt(ab[-1]):.4f}")

# Closed form against the chain, for one pixel value x0 = 0.8 and 200,000 noise paths
betas = np.linspace(1e-3, 0.2, 100)
rng = np.random.default_rng(0)
x = np.full(200_000, 0.8)
for beta in betas[:50]:
    x = np.sqrt(1 - beta) * x + np.sqrt(beta) * rng.standard_normal(x.shape)
ab = alpha_bars(betas)[50]
print(f"after 50 steps: chain mean {x.mean():.4f}, sd {x.std():.4f};  "
      f"closed form mean {np.sqrt(ab) * 0.8:.4f}, sd {np.sqrt(1 - ab):.4f}")
'''

_CODE_TIME_INPUT = r'''import numpy as np

# Data x0 ~ N(m, s^2): the ideal noise predictor is known exactly at every step
m, s, T = 1.0, 0.3, 100
ab = np.concatenate([[1.0], np.cumprod(1 - np.linspace(1e-3, 0.2, T))])
rng = np.random.default_rng(0)
n = 200_000
x0 = m + s * rng.standard_normal(n)
t = rng.integers(1, T + 1, n)
eps = rng.standard_normal(n)
xt = np.sqrt(ab[t]) * x0 + np.sqrt(1 - ab[t]) * eps

ideal = np.sqrt(1 - ab[t]) * (xt - np.sqrt(ab[t]) * m) / (ab[t] * s ** 2 + 1 - ab[t])
print(f"ideal predictor (knows t):        loss {np.mean((ideal - eps) ** 2):.4f}")

# A linear model a * x_t + c fitted by least squares, ignoring t
A = np.c_[xt, np.ones(n)]
coef = np.linalg.lstsq(A, eps, rcond=None)[0]
print(f"one linear model for every t:     loss {np.mean((A @ coef - eps) ** 2):.4f}")

# The same model with its own coefficients for each t (what a time input makes possible)
pred = np.empty(n)
for step in range(1, T + 1):
    k = t == step
    c = np.linalg.lstsq(A[k], eps[k], rcond=None)[0]
    pred[k] = A[k] @ c
print(f"a linear model per t:             loss {np.mean((pred - eps) ** 2):.4f}")
for step in (1, 10, 30, 100):
    k = t == step
    print(f"   ideal loss at t = {step:3d}: {np.mean((ideal[k] - eps[k]) ** 2):.4f}")
'''

_CODE_DDIM = r'''import numpy as np
from scipy.stats import wasserstein_distance

T = 100
ab = np.concatenate([[1.0], np.cumprod(1 - np.linspace(1e-3, 0.2, T))])
w, m, sd = np.array([0.3, 0.7]), np.array([-2.0, 1.5]), 0.3        # data: a two-component mixture

def eps_ideal(x, t):                     # exact E[noise | x_t = x] = -sqrt(1 - ab) * noisy score
    var = ab[t] * sd ** 2 + 1 - ab[t]
    d = x[:, None] - np.sqrt(ab[t]) * m
    r = np.exp(np.log(w) - 0.5 * d ** 2 / var); r /= r.sum(axis=1, keepdims=True)
    return np.sqrt(1 - ab[t]) * (r * d).sum(axis=1) / var

def sample(steps, eta, seed, n=20_000):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    times = np.round(np.linspace(T, 0, steps + 1)).astype(int)
    for t, tp in zip(times[:-1], times[1:]):
        e = eps_ideal(x, t)
        x0 = (x - np.sqrt(1 - ab[t]) * e) / np.sqrt(ab[t])
        sig = eta * np.sqrt((1 - ab[tp]) / (1 - ab[t]) * (1 - ab[t] / ab[tp]))
        x = np.sqrt(ab[tp]) * x0 + np.sqrt(1 - ab[tp] - sig ** 2) * e + sig * rng.standard_normal(n)
    return x

def exact(seed, n=20_000):
    rng = np.random.default_rng(seed)
    return np.where(rng.random(n) < w[0], m[0], m[1]) + sd * rng.standard_normal(n)
print(f"exact vs exact (the noise floor): W1 = {wasserstein_distance(exact(10), exact(9)):.4f}")
for steps in (3, 5, 10, 20, 100):
    ddim, stoch = sample(steps, 0.0, 1), sample(steps, 1.0, 1)
    print(f"{steps:3d} steps: W1 to exact samples, DDIM (eta = 0) {wasserstein_distance(ddim, exact(9)):.4f}, "
          f"eta = 1 {wasserstein_distance(stoch, exact(9)):.4f}")
'''

_CODE_GUIDANCE = r'''import numpy as np

T = 100
ab = np.concatenate([[1.0], np.cumprod(1 - np.linspace(1e-3, 0.2, T))])
means = np.array([-1.0, 1.0])            # class 0 ~ N(-1, 0.6^2), class 1 ~ N(+1, 0.6^2), equal priors
sd = 0.6

def eps_exact(x, t, label=None):         # exact noise predictor, conditional or unconditional
    var = ab[t] * sd ** 2 + 1 - ab[t]
    d = x[:, None] - np.sqrt(ab[t]) * means
    if label is not None:
        return np.sqrt(1 - ab[t]) * d[:, label] / var
    r = np.exp(-0.5 * d ** 2 / var); r /= r.sum(axis=1, keepdims=True)
    return np.sqrt(1 - ab[t]) * (r * d).sum(axis=1) / var

def guided_sample(w, label, n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    for t in range(T, 0, -1):            # DDPM ancestral sampling with the guided prediction
        e = (1 + w) * eps_exact(x, t, label) - w * eps_exact(x, t)
        beta = 1 - ab[t] / ab[t - 1]
        mean = (x - beta / np.sqrt(1 - ab[t]) * e) / np.sqrt(1 - beta)
        x = mean + np.sqrt(beta * (1 - ab[t - 1]) / (1 - ab[t])) * rng.standard_normal(n)
    return x

for w in (0.0, 1.0, 3.0, 8.0):
    x = guided_sample(w, label=1)
    print(f"w = {w:3.1f}: mean {x.mean():.3f}, sd {x.std():.3f}, "
          f"fraction on the class-1 side (x > 0) {np.mean(x > 0):.4f}")
'''

_CODE_LATENT = r'''import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

digits = load_digits()
X, y = digits.data / 8.0 - 1.0, digits.target          # pixels scaled to [-1, 1]
order = np.random.default_rng(0).permutation(len(X))
train, test = order[:1200], order[1200:]
clf = LogisticRegression(max_iter=2000).fit(X[train], y[train])
print(f"classifier on real test digits: accuracy {clf.score(X[test], y[test]):.3f}")

for k in (4, 8, 16, 32):
    pca = PCA(n_components=k).fit(X[train])             # a linear "autoencoder"
    recon = pca.inverse_transform(pca.transform(X[test]))
    mse = np.mean((recon - X[test]) ** 2)
    acc = clf.score(np.clip(recon, -1, 1), y[test])
    print(f"latent size {k:2d} ({64 // k:2d}x smaller): reconstruction MSE {mse:.4f}, "
          f"classifier accuracy on reconstructions {acc:.3f}")
'''

_CODE_FRECHET = r'''import numpy as np
from scipy.linalg import sqrtm

def frechet(A, B):
    mu1, mu2, c1, c2 = A.mean(0), B.mean(0), np.cov(A.T), np.cov(B.T)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(c1 + c2 - 2 * np.real(sqrtm(c1 @ c2))))

d = 16
rng = np.random.default_rng(0)
reference = rng.standard_normal((10_000, d))            # "real" features

def model_a(n):                                          # a perfect model
    return rng.standard_normal((n, d))
def model_b(n):                                          # a worse model: every mean shifted by 0.15
    return rng.standard_normal((n, d)) + 0.15

for n in (100, 500, 2000, 10_000):
    fa = np.mean([frechet(model_a(n), reference) for _ in range(3)])
    fb = np.mean([frechet(model_b(n), reference) for _ in range(3)])
    print(f"n = {n:6d} generated samples: perfect model {fa:.3f}, shifted model {fb:.3f}")
'''

SPEC = {
    "number": 58,
    "id": "diffusion-generative-models",
    "title": "Diffusion and Generative Models",
    "level": "Expert",
    "track": "Machine learning",
    "description": (
        "How models learn to generate new data: likelihood and sample-based evaluation, autoregressive models, "
        "variational autoencoders, generative adversarial networks, normalising flows, score functions and "
        "Langevin dynamics, and denoising diffusion in depth, from the forward noising process and the learned "
        "reverse process to fast sampling, guidance and latent diffusion. Learners build a diffusion model "
        "from scratch and evaluate what it generates, including whether it copies its training data."
    ),
    "prerequisites": [
        "Training neural networks with backpropagation, as in Computer Vision and Deep Visual Learning.",
        "Gaussian distributions, expectations and Bayes' rule from Probability Fundamentals.",
        "Sampling methods and variational inference from Advanced Bayesian Computation.",
    ],
    "prerequisite_courses": [
        "computer-vision",
        "probability-fundamentals",
        "advanced-bayesian-computation",
    ],
    "outcomes": [
        "Compare autoregressive models, VAEs, GANs, flows and diffusion models by what they optimise, how they sample and how they are evaluated",
        "Derive the forward diffusion process and the noise-prediction objective, and implement training and sampling from scratch",
        "Accelerate sampling with DDIM and steer it with classifier-free guidance, measuring the trade-offs",
        "Evaluate generative models with sample-based metrics and memorisation checks, and document their risks",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────
        {
            "title": "Generative modelling and likelihood",
            "definition": "Learning a distribution from which new samples resembling the training data can be drawn, judged by the likelihood it gives held-out data or by the quality and diversity of its samples.",
            "application": "Models with an explicit likelihood, such as autoregressive models and flows, can be evaluated exactly; implicit and diffusion models are usually compared with sample-based metrics.",
            "pitfall": "Assuming that a high likelihood implies good samples, or the reverse: the two can disagree sharply.",
            "objectives": [
                "Compute the average held-out log-likelihood of a density model, convert it to bits per dimension, and explain why it must be measured on data the model did not train on.",
                "Show with a concrete mixture that a model whose samples are 99% noise loses at most log 100 ≈ 4.6 nats of likelihood per example.",
                "Choose sample-based measurements, such as MMD with a bandwidth fixed on real data, for models without a tractable likelihood, as Step 1 of the build does.",
            ],
            "sections": [
                {
                    "title": "Two ways to judge a generative model",
                    "body": (
                        "A generative model is trained on examples x_1, …, x_n drawn from an unknown distribution p_data and is asked for new examples from the same distribution. Unlike a classifier it has no label to be right or wrong about, so every evaluation compares two distributions: the model's p_θ and the data's."
                        "\n\n"
                        "The first comparison uses the model's density. Maximum likelihood fits θ by maximising (1/n) Σ log p_θ(x_i), which is equivalent to minimising the Kullback-Leibler divergence KL(p_data ‖ p_θ) up to a constant. The same quantity on held-out data measures fit: the higher the average log-likelihood of unseen examples, the less the model is surprised by real data."
                        "\n\n"
                        "The second comparison uses samples. Draw examples from the model and compare them with real examples, by eye, with a classifier, or with a two-sample statistic such as the maximum mean discrepancy (MMD) or the Fréchet distance between features. This works for any model that can sample, including those whose density cannot be computed."
                        "\n\n"
                        "The two families answer different questions. Likelihood rewards covering every real example with some probability; sample metrics reward producing examples that look real. A model can do one well and the other badly, which is why this course reports both whenever both exist."
                    ),
                },
                {
                    "title": "Likelihood in nats and bits per dimension",
                    "body": (
                        "Log-likelihoods are sums over dimensions, so they grow with the size of the data and are hard to compare across data sets. The usual normalisation is bits per dimension:"
                        "\n\n"
                        "    bits/dim = −(1/(n·d)) · Σ_i log p_θ(x_i) / ln 2"
                        "\n\n"
                        "where d is the number of dimensions (pixels times colour channels for an image) and the division by ln 2 turns nats into bits. It reads as the average number of bits a code based on the model would need per value."
                        "\n\n"
                        "Two cautions apply. First, a density over continuous values can exceed 1, so log-likelihoods can be positive, and a model can push its density towards infinity by concentrating it on the training points. Image models therefore treat pixels as discrete values or add uniform noise to them (dequantisation) before measuring likelihood. Second, likelihood is only meaningful on held-out data: on the training set, memorising wins. The code below shows both effects with a kernel density estimate, which places a small Gaussian on every training point."
                    ),
                },
                {
                    "title": "When likelihood and samples disagree",
                    "body": (
                        "Mix a good model with a terrible one: p_mix = 0.01·p_good + 0.99·p_noise. Because p_mix(x) ≥ 0.01·p_good(x) everywhere,"
                        "\n\n"
                        "    log p_mix(x) ≥ log p_good(x) − log 100 ≈ log p_good(x) − 4.6 nats"
                        "\n\n"
                        "so its likelihood is at most 4.6 nats per example worse, while 99 of every 100 samples are noise. For a 64 × 64 colour image with 12,288 values, 4.6 nats is about 0.0005 bits per dimension, far below the differences reported between real models. A high likelihood does not guarantee good samples."
                        "\n\n"
                        "The reverse failure is just as easy. A kernel density estimate with a tiny bandwidth produces samples that are nearly exact copies of training points, so they look perfect, while its held-out likelihood collapses because new points fall between the spikes. Good samples do not guarantee a good likelihood, or a model that generalises."
                        "\n\n"
                        "In practice, report the held-out likelihood when the model has one, a sample-based metric with its protocol, and a check for copies of the training data. Each catches failures that the others miss."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a model that is 99% noise",
                "body": (
                    "Take 50-dimensional data from a standard normal distribution. The true density is the best possible model, and its expected log-likelihood is"
                    "\n\n"
                    "    E[log N(x; 0, I)] = −(d/2)·(log 2π + 1) = −25 × 2.838 = −70.95 nats"
                    "\n\n"
                    "Now mix it with broad noise, keeping the true density only 1% of the time: p_mix = 0.01·N(0, I) + 0.99·N(0, 100·I). The bound says its log-likelihood is at least −70.95 − 4.61 = −75.55 nats. In the course's lab notebook, on 5,000 held-out points, the true model scores −70.99 and the mixture −75.60, a difference of 4.605 nats, essentially the whole of log 100. That is 0.092 nats per dimension, or 6.5% of the total."
                    "\n\n"
                    "The samples tell a different story. Real points have a norm of about √50 ≈ 7.1, but 99% of the mixture's samples come from the broad component, with norms around √5000 ≈ 70.7. In the lab, only 1.0% of the mixture's samples have a norm below 10. A reviewer looking at likelihood alone would call this model nearly as good as the truth; a reviewer looking at samples would call it useless."
                ),
            },
            "code": {
                "title": "A kernel density estimate: likelihood, samples and copying",
                "source": _CODE_LIKELIHOOD,
                "explanation": (
                    "With bandwidth 0.01 the estimate scores 2.11 nats per point on its own training data but −16.70 on held-out data, and its samples sit a median 0.013 from the nearest training point, much closer than held-out real points (0.045): it copies. Bandwidths 0.05 and 0.1 give the best held-out likelihoods, −1.09 and −1.04, while 0.3 over-smooths to −1.65. The training likelihood rises steadily as the bandwidth shrinks and is useless for choosing it."
                ),
            },
            "practice": [
                "Convert the held-out log-likelihoods printed by the code (in nats per two-dimensional point) to bits per dimension, and say which bandwidth a bits-per-dimension comparison would choose.",
                "In Step 1 of the build notebook, compute mmd2_unbiased between ring_held and samples from a kernel density estimate of ring_train with bandwidths 0.01, 0.1 and 0.5. Does MMD notice that the smallest bandwidth copies its training data?",
                "Repeat the 99%-noise calculation for 1% noise instead: how many nats per example can mixing in 1% of a bad model cost at most, and what fraction of samples is bad?",
                "For a model that you know, say whether it has a tractable likelihood, a bound, or neither, and name the evaluation you would report for it.",
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────
        {
            "title": "Autoregressive generation",
            "definition": "Factorising a joint distribution into a product of conditionals over an ordering of the variables, so that each element is generated from those before it.",
            "application": "Pixel-by-pixel image models and language models give exact likelihoods but sample slowly, one element at a time.",
            "pitfall": "Ignoring exposure bias: training on true prefixes but sampling from the model's own outputs lets early errors compound.",
            "objectives": [
                "Write the chain-rule factorisation of a joint distribution and compute the exact log-likelihood of an example as a sum of conditional log-probabilities.",
                "Explain why autoregressive models train in parallel with masking but sample one element at a time, and estimate the cost for an image.",
                "Describe exposure bias, compute how quickly small per-step error rates compound over a long sequence, and name remedies.",
            ],
            "sections": [
                {
                    "title": "The chain rule as a model",
                    "body": (
                        "Any joint distribution over d variables can be written, for any ordering of the variables, as a product of conditionals:"
                        "\n\n"
                        "    p(x_1, …, x_d) = p(x_1) · p(x_2 | x_1) · p(x_3 | x_1, x_2) ⋯ p(x_d | x_1, …, x_(d−1))"
                        "\n\n"
                        "This is an identity, not an approximation. An autoregressive model chooses an ordering, such as reading pixels row by row or words left to right, and fits each conditional with a model that sees only the earlier variables. The log-likelihood is then a sum of per-element terms, log p(x) = Σ_j log p(x_j | x_(<j)), and it is exact: there is no bound and no sampling involved in evaluating it."
                        "\n\n"
                        "Because each conditional is a distribution over one variable, it can be flexible. For discrete values, such as tokens or 8-bit pixel intensities, a softmax over the possible values captures any shape, including several modes. This is why autoregressive models give some of the best likelihoods on images and dominate language modelling, where the transformer is the standard choice of conditional model. The ordering matters in practice: some orderings make the conditionals easier to learn than others, even though every ordering can represent the same joint distribution."
                    ),
                },
                {
                    "title": "Parallel training, sequential sampling",
                    "body": (
                        "Training needs every conditional p(x_j | x_(<j)) evaluated on real data. A single network can compute all of them in one pass if it is masked so that output j cannot see inputs j and later. The masked logistic model in the code below does this with a strictly triangular weight mask; masked convolutions and causal self-attention do the same for images and text. With the mask, training costs one forward pass per example, whatever d is."
                        "\n\n"
                        "Sampling cannot be parallelised this way. Element j can only be drawn once elements 1 to j − 1 exist, so generating an example takes d sequential steps, each needing the network. An 8 × 8 digit needs 64 passes; a 256 × 256 colour image needs 196,608. Caching intermediate results helps with transformers, but the steps remain sequential."
                        "\n\n"
                        "This asymmetry, cheap exact likelihoods and slow sampling, is the main trade-off of the family. Diffusion models sit at the other end of a similar trade: they also sample iteratively, but each of their steps updates every dimension at once, and the number of steps does not grow with the size of the image."
                    ),
                },
                {
                    "title": "Exposure bias and error compounding",
                    "body": (
                        "Training conditions every prediction on true prefixes from the data, a practice called teacher forcing. At sampling time the prefix is the model's own output. If an early sample is slightly unusual, every later conditional is evaluated on an input of a kind it rarely saw during training, its predictions become less reliable, and errors can feed on each other. This mismatch between training and sampling inputs is called exposure bias."
                        "\n\n"
                        "The arithmetic of compounding is unforgiving. If each step independently has a 1% chance of an error that pushes the sequence off the training distribution, the chance that a 64-step sample contains at least one is 1 − 0.99^64 ≈ 47%; over 1,000 steps it is almost certain. Whether the model recovers from such errors decides the quality of long samples."
                        "\n\n"
                        "Remedies include sampling more conservatively (lower temperature or truncated distributions, at a cost in diversity), training on some of the model's own outputs, and evaluating long samples rather than per-step accuracy. Note that exposure bias does not show up in the likelihood, which is always computed with true prefixes: a model can have an excellent likelihood and still degrade when it generates long sequences."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the likelihood of three pixels, and the cost of an image",
                "body": (
                    "Consider binary pixels read in the order x_1, x_2, x_3, and an image (1, 1, 0). Suppose the model gives p(x_1 = 1) = 0.6, p(x_2 = 1 | x_1 = 1) = 0.7 and p(x_3 = 0 | x_1 = 1, x_2 = 1) = 0.2. By the chain rule"
                    "\n\n"
                    "    p(1, 1, 0) = 0.6 × 0.7 × 0.2 = 0.084"
                    "\n\n"
                    "and log₂ p = log₂ 0.6 + log₂ 0.7 + log₂ 0.2 ≈ −0.737 − 0.515 − 2.322 ≈ −3.57, so a code built on this model would spend about 3.57 bits on this image. Each conditional contributes its own term, which also shows where the model is surprised: here the third pixel costs most."
                    "\n\n"
                    "Scale this up. The code below models the 64 binarised pixels of scikit-learn's 8 × 8 digits with 64 conditionals. Its exact test log-likelihood is 26.4 bits per image, against 36.4 bits for a model that treats pixels as independent: the conditionals capture strokes that continue across neighbouring pixels. Training evaluates all 64 conditionals in one masked pass, but drawing a sample takes 64 passes, one per pixel. A 256 × 256 colour image would take 196,608 sequential passes, and if each pass had a 1% chance of an unrecoverable error, even a 64-pixel sample would be spoiled 47% of the time."
                ),
            },
            "code": {
                "title": "An autoregressive model of binarised digits",
                "source": _CODE_AUTOREGRESSIVE,
                "explanation": (
                    "The masked model, 64 logistic regressions in which pixel j sees only pixels before it, reaches 26.4 bits per test image against 36.4 bits for independent pixels, an exact comparison because both likelihoods are computed in closed form. Training used 300 full-batch gradient steps with every conditional computed in one masked matrix product. Sampling needed 64 sequential passes, one per pixel; the printed sample shows the vertical strokes that the conditionals learned to continue."
                ),
            },
            "practice": [
                "Change the pixel ordering in the code to column by column (permute the 64 columns of the data before training) and compare the test bits per image. Does the ordering matter for this model?",
                "Count the network passes needed to sample one digit of Step 9 of the build notebook with an autoregressive model over the 64 pixels, and compare with guided sampling at w = 1, which needs two passes per step: 200 for sample_ddpm with 100 steps and 40 for sample_ddim with 20.",
                "Draw 1,000 samples from the code's model, measure the fraction of 'on' pixels in each row, and compare with real digits. Where do the samples drift?",
                "Explain why the likelihood of the autoregressive model cannot reveal exposure bias, and design a measurement that would.",
            ],
        },
        # ── 3 ─────────────────────────────────────────────────────────────────
        {
            "title": "Variational autoencoders",
            "definition": "An encoder mapping data to a distribution over latent codes and a decoder reconstructing data from sampled codes, trained by maximising a lower bound on the log-likelihood (the ELBO).",
            "application": "The reparameterisation trick makes the sampling step differentiable, and the latent space supports interpolation and compression.",
            "pitfall": "Reading blurry samples as a training bug: the Gaussian likelihood and the KL term trade sharpness for coverage, and an overweighted KL term causes posterior collapse.",
            "objectives": [
                "Derive the evidence lower bound, log p(x) = ELBO(q) + KL(q ‖ p(z | x)), and identify its reconstruction and KL terms.",
                "Implement the reparameterisation trick and the closed-form KL divergence between Gaussians, and estimate an ELBO by Monte Carlo.",
                "Explain how the decoder's likelihood and the weight on the KL term cause blurry samples or posterior collapse.",
            ],
            "sections": [
                {
                    "title": "The bound and where it comes from",
                    "body": (
                        "A latent-variable model first draws a code z from a prior p(z), usually N(0, I), and then data from a decoder p_θ(x | z). Its likelihood p_θ(x) = ∫ p_θ(x | z) p(z) dz is an integral over every code and is intractable for a neural decoder. Variational inference replaces it by a bound. For any distribution q(z) over codes,"
                        "\n\n"
                        "    log p_θ(x) = E_q[log p_θ(x | z)] − KL(q(z) ‖ p(z)) + KL(q(z) ‖ p_θ(z | x))"
                        "\n\n"
                        "The last term is a KL divergence and therefore never negative, so the first two terms form a lower bound, the ELBO. Its gap to the log-likelihood is exactly the KL divergence from q to the true posterior."
                        "\n\n"
                        "A variational autoencoder amortises the choice of q: an encoder network maps each x to q_φ(z | x) = N(μ_φ(x), diag σ²_φ(x)). Training maximises the average ELBO over the data with respect to both the decoder θ and the encoder φ. The first term rewards reconstructing x from codes drawn from q; the second keeps those codes close to the prior, so that codes drawn from the prior at generation time decode to sensible data."
                    ),
                },
                {
                    "title": "The reparameterisation trick",
                    "body": (
                        "The reconstruction term is an expectation over q_φ, which depends on the encoder's parameters, so its gradient cannot simply be taken inside a Monte Carlo average of samples. The trick is to move the randomness out of the parameters:"
                        "\n\n"
                        "    z = μ_φ(x) + σ_φ(x) ⊙ ε,   ε ~ N(0, I)"
                        "\n\n"
                        "Now z is a differentiable function of φ for each fixed ε, and the gradient of (1/K) Σ_k log p_θ(x | z_k) with respect to φ is an unbiased estimate of the gradient of the expectation. In practice K = 1 sample per example per step is common."
                        "\n\n"
                        "The KL term needs no sampling when both q and the prior are Gaussian. For one dimension,"
                        "\n\n"
                        "    KL(N(μ, σ²) ‖ N(0, 1)) = ½ (σ² + μ² − 1 − log σ²)"
                        "\n\n"
                        "summed over the latent dimensions. Diffusion models use the same device throughout: the forward process writes x_t = √ᾱ_t·x_0 + √(1 − ᾱ_t)·ε, a reparameterised Gaussian sample, and their training objective was derived from a variational bound of exactly this form, with the forward process in the role of q. Step 6 of the build trains with it."
                    ),
                },
                {
                    "title": "Blurry samples and posterior collapse",
                    "body": (
                        "A Gaussian decoder with fixed variance s² turns log p_θ(x | z) into −‖x − decoder(z)‖² / (2s²) plus a constant, a squared-error loss. When the code does not determine every detail of x, the squared error is minimised by the average of the plausible images, and averages of sharp images are blurry. Blur is therefore the expected behaviour of this objective, not a sign of a bug."
                        "\n\n"
                        "The KL term pulls every q(z | x) towards the prior. Weighting it by β > 1, as the β-VAE does to encourage disentangled codes, strengthens the pull; the code below shows that, with the decoder held fixed, the optimal q moves from the posterior N(0.533, 0.048) at β = 1 to N(0.011, 0.980) at β = 1,000, almost exactly the prior, so its codes carry almost no information about x. When the decoder is powerful enough to model the data without the code, for instance an autoregressive decoder, training can reach the same state on its own: q equals the prior for every x and the latent is ignored. This is posterior collapse."
                        "\n\n"
                        "Monitor the KL term per latent dimension during training: dimensions whose KL is near zero are unused. Remedies include annealing the KL weight up from zero, limiting how far the KL can be pushed below a floor, and weaker decoders."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the bound for one observation",
                "body": (
                    "Take a one-dimensional model z ~ N(0, 1) and x | z ~ N(z, 0.25), and observe x = 1.2. Everything is Gaussian, so it can be computed exactly. The marginal is x ~ N(0, 1.25), giving"
                    "\n\n"
                    "    log p(1.2) = −½ (log(2π × 1.25) + 1.44/1.25) = −1.6065"
                    "\n\n"
                    "The posterior is N(m, v) with v = 1/(1 + 1/0.25) = 0.2 and m = 0.2 × 1.2/0.25 = 0.96."
                    "\n\n"
                    "With q equal to the posterior, the reconstruction term is −½ log(2π × 0.25) − ((1.2 − 0.96)² + 0.2)/(2 × 0.25) = −0.7410 and the KL to the prior is ½(0.2 + 0.96² − 1 − log 0.2) = 0.8655. The ELBO is −0.7410 − 0.8655 = −1.6065, exactly log p(x): the bound is tight."
                    "\n\n"
                    "With q equal to the prior N(0, 1), the KL term is 0 but the reconstruction term drops to −½ log(2π × 0.25) − (1.44 + 1)/(2 × 0.25) = −5.1058. The bound is 3.4993 nats below log p(x), and KL(N(0, 1) ‖ N(0.96, 0.2)) is also 3.4993: the gap is exactly the distance from q to the posterior, as the decomposition says."
                ),
            },
            "code": {
                "title": "A KL weight that pushes the posterior towards the prior",
                "source": _CODE_ELBO,
                "explanation": (
                    "For the two-dimensional linear-Gaussian model, the exact log-likelihood of the observed point is −2.2672. With β = 1 the optimal q is the true posterior N(0.533, 0.0476) and the ELBO equals −2.267, matching it. Raising β to 10, 100 and 1,000 moves q to N(0.373, 0.333), N(0.093, 0.833) and N(0.011, 0.980), towards the prior N(0, 1): the KL term falls from 1.1883 to 0.0002, the reconstruction term from −1.079 to −13.414, and the true ELBO to −13.414. The codes stop carrying information about x."
                ),
            },
            "practice": [
                "In the lab notebook, use elbo_estimate with q equal to the posterior and only 10 draws of eps, repeated with 20 different seeds. How large is the Monte Carlo spread of the ELBO, and how does it shrink with 1,000 draws?",
                "Show that the optimal q in the code, v = β/(β + wᵀw/s²) and m = (wᵀ(x − b)/s²)/(β + wᵀw/s²), maximises the β-weighted objective by setting its derivatives with respect to m and v to zero.",
                "In Step 6 of the build notebook, loss_and_grads draws noise once per example per step. Explain why this is the reparameterisation trick, and what plays the roles of μ, σ and ε.",
                "A VAE trained on faces produces blurry samples. Name two changes to the decoder's likelihood or the KL weight that would sharpen them, and what each would cost.",
            ],
            "build_step": 6,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────
        {
            "title": "Generative adversarial networks",
            "definition": "A generator mapping noise to samples and a discriminator trying to tell them from real data, trained against each other in a minimax game.",
            "application": "They produce sharp samples in a single network pass, but training needs careful architectures, losses and regularisation.",
            "pitfall": "Mode collapse: the generator covers only a few modes of the data while still fooling the discriminator, which a single quality score can miss.",
            "objectives": [
                "Write the GAN minimax objective, derive the optimal discriminator D* = p_data/(p_data + p_g), and relate the game's value to the Jensen-Shannon divergence.",
                "Explain why simultaneous gradient steps can oscillate or diverge, and why the original generator loss saturates when the two distributions barely overlap.",
                "Detect mode collapse with a coverage-sensitive measurement, such as MMD against held-out data, rather than a single quality score.",
            ],
            "sections": [
                {
                    "title": "The game and its optimum",
                    "body": (
                        "A generative adversarial network has two networks. The generator G maps noise z ~ p(z) to a sample G(z); the discriminator D outputs the probability that its input is real. They play"
                        "\n\n"
                        "    min_G max_D  V(D, G) = E_(x~p_data)[log D(x)] + E_(z~p(z))[log(1 − D(G(z)))]"
                        "\n\n"
                        "For a fixed generator with sample density p_g, the value is maximised pointwise by D*(x) = p_data(x)/(p_data(x) + p_g(x)). Substituting D* gives"
                        "\n\n"
                        "    V(D*, G) = −log 4 + 2·JSD(p_data ‖ p_g)"
                        "\n\n"
                        "where JSD, the Jensen-Shannon divergence, lies between 0 and log 2. So, with a perfect discriminator, the generator minimises a divergence to the data, and the global optimum is p_g = p_data with D* = ½ everywhere."
                        "\n\n"
                        "The model is implicit: it never writes down p_g, it only produces samples. That makes sampling fast, one network pass per example, and lets the generator produce sharp outputs, since nothing in the objective averages over plausible images the way a squared-error loss does. The price is that there is no likelihood to report and no single training loss whose decrease means progress."
                    ),
                },
                {
                    "title": "Why training is fragile",
                    "body": (
                        "Training alternates gradient steps on D and G, and a game is not an optimisation problem. Even the simplest game, min_x max_y x·y, defeats naive simultaneous gradient steps: each step rotates the point (x, y) around the equilibrium at the origin and multiplies its distance from it by √(1 + η²), so the iterates spiral outwards. Taking the steps alternately keeps them on a bounded orbit, but they still circle rather than converge."
                        "\n\n"
                        "The second problem is saturation. When the generator's samples and the data barely overlap, which is common early in training and for data on thin manifolds, a good discriminator separates them almost perfectly. The JSD then sits at log 2 and hardly changes as the generator moves, so its gradient vanishes; the code below measures this. The original paper already proposed a non-saturating generator loss, maximising log D(G(z)) instead of minimising log(1 − D(G(z))), which keeps gradients alive."
                        "\n\n"
                        "Much later work changes the loss (for example the Wasserstein distance), constrains the discriminator (gradient penalties, spectral normalisation) or the architecture, and averages generator weights. These measures work, but each adds settings to tune, and results depend on them."
                    ),
                },
                {
                    "title": "Mode collapse and how to see it",
                    "body": (
                        "Mode collapse is the generator covering only some of the data's modes: a face model that produces a handful of faces, or a digit model that never draws a 4. It happens because the generator is rewarded for samples the discriminator accepts, not for covering the data; if one kind of output reliably fools the current discriminator, producing only that is a local win. The discriminator eventually learns to reject it, the generator jumps to another mode, and the two can chase each other without settling."
                        "\n\n"
                        "A collapsed generator can still produce sharp, realistic samples, so per-sample quality scores and visual inspection of a few samples miss it. Coverage needs a measurement that compares whole distributions:"
                        "\n\n"
                        "- A two-sample statistic such as MMD against held-out data. In Step 1 of the build, real points from only six of the eight ring modes score an MMD² of 0.020, against a noise floor below 0.001."
                        "\n"
                        "- Counting modes directly when they are known, as on synthetic rings, or classifying generated digits and checking the label histogram."
                        "\n"
                        "- Precision and recall for generative models, which separate fidelity (samples near real data) from coverage (real data near samples)."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: simultaneous gradient steps spiral away",
                "body": (
                    "Take the game min_x max_y f(x, y) = x·y, whose only equilibrium is (0, 0), and start at (1, 1) with step size η = 0.1. Player x descends its gradient ∂f/∂x = y and player y ascends its gradient ∂f/∂y = x, both at the same time:"
                    "\n\n"
                    "    x ← x − η·y = 1 − 0.1 × 1 = 0.9,   y ← y + η·x = 1 + 0.1 × 1 = 1.1"
                    "\n\n"
                    "The squared distance from the equilibrium was 1² + 1² = 2 and is now 0.9² + 1.1² = 2.02: it grew by the factor 1 + η² = 1.01. Every step does the same, so after 100 steps the distance has grown by 1.01^50 = 1.645, from 1.414 to 2.326, and it keeps growing for ever."
                    "\n\n"
                    "If the players move in turn instead, y using the x that has just been updated, the distance stays between 1.345 and 1.414 for the same 100 steps: bounded, but still orbiting rather than converging. A GAN's two networks face the same rotational dynamics around their equilibrium, which is one reason their losses oscillate instead of falling steadily, and why training curves of a GAN are hard to read."
                ),
            },
            "code": {
                "title": "The value of the game at the optimal discriminator",
                "source": _CODE_GAN,
                "explanation": (
                    "With data N(0, 1) and a generator N(μ, 1), the Jensen-Shannon divergence at the optimal discriminator rises from 0 at μ = 0 to 0.1114 at μ = 1 and 0.6327 at μ = 4, and reaches log 2 = 0.6931 by μ = 8. The slope of the game's value, −log 4 + 2·JSD, with respect to μ is the signal the generator learns from. Of the printed values it is largest at μ = 2 (0.450), then falls to 3.9e-04 at μ = 8 and 1.9e-08 at μ = 12: a generator far from the data receives almost no gradient."
                ),
            },
            "practice": [
                "Repeat the simultaneous and alternating updates of the worked example in code for η = 0.01 and η = 0.5. How does the growth per step depend on η, and does alternating stay bounded for both?",
                "Add the non-saturating generator objective, E[log D*(G(z))], to the code and compute its slope with respect to μ at μ = 8 and μ = 12. Does it vanish?",
                "In Step 1 of the build notebook, compute mmd2_unbiased between ring_held and a sample from only four of the eight modes (sample_ring with modes=[0, 2, 4, 6]). Is it larger or smaller than for six modes, and why?",
                "Design a check that would reveal a digit generator that never draws 4s, using the classifier of Step 9 of the build notebook.",
            ],
            "build_step": 1,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────
        {
            "title": "Normalising flows",
            "definition": "Composing invertible transformations with tractable Jacobian determinants, so that a simple base density is reshaped into a complex one with an exact likelihood by the change-of-variables formula.",
            "application": "Coupling layers keep inversion and determinants cheap, giving exact likelihoods and invertible encodings.",
            "pitfall": "Expecting flows to be cheap at high resolution: invertibility forces the latent to keep the data's dimension, which limits their efficiency.",
            "objectives": [
                "Apply the change-of-variables formula to compute the exact density of a transformed variable, including the log-determinant of the Jacobian.",
                "Implement an affine coupling layer with its inverse and log-determinant, and verify both numerically, as Step 5 of the build verifies gradients.",
                "Explain why invertibility forces the latent to keep the data's dimension, and what that costs at high resolution.",
            ],
            "sections": [
                {
                    "title": "Change of variables",
                    "body": (
                        "A normalising flow defines data as an invertible transformation of a simple base variable: x = g(z) with z ~ p_Z, usually N(0, I), and z = f(x) with f = g⁻¹. If f is differentiable, the density of x follows exactly:"
                        "\n\n"
                        "    log p_X(x) = log p_Z(f(x)) + log |det ∂f/∂x|"
                        "\n\n"
                        "The determinant measures how f stretches volume near x: a region that f expands must have proportionally lower density in z to keep total probability equal to 1. A flow composes many simple invertible layers, f = f_K ∘ ⋯ ∘ f_1, and the log-determinants add up, one per layer."
                        "\n\n"
                        "This gives flows what VAEs and GANs lack: an exact log-likelihood, computed in a single pass, which can be maximised directly and reported on held-out data. Sampling is also one pass, x = g(z), and every data point has a unique code z = f(x), which supports inspecting and editing codes. The whole difficulty is in designing layers that are expressive, invertible and have determinants that are cheap to compute. For a general d × d Jacobian the determinant costs O(d³), which is impossible for images with tens of thousands of values."
                    ),
                },
                {
                    "title": "Coupling layers",
                    "body": (
                        "An affine coupling layer splits the input into two parts, x = (x_a, x_b), leaves the first unchanged and transforms the second with a scale and a shift computed from the first:"
                        "\n\n"
                        "    y_a = x_a,   y_b = x_b ⊙ exp(s(x_a)) + t(x_a)"
                        "\n\n"
                        "The functions s and t can be arbitrary neural networks, because they are never inverted. The inverse only needs them evaluated on y_a, which equals x_a:"
                        "\n\n"
                        "    x_a = y_a,   x_b = (y_b − t(y_a)) ⊙ exp(−s(y_a))"
                        "\n\n"
                        "The Jacobian is triangular, since y_a does not depend on x_b, and its diagonal holds ones and exp(s(x_a)). Its log-determinant is therefore the sum of the entries of s(x_a), which costs O(d). Stacking layers with alternating or permuted splits lets every variable influence every other. Coupling layers of this kind were introduced in the NICE and RealNVP models; later flows added learned invertible 1 × 1 convolutions as permutations."
                        "\n\n"
                        "Correctness is easy to test and worth testing: check that the inverse reconstructs the input to rounding error and that the log-determinant matches a numerical Jacobian, as the code below does. Step 5 of the build applies the same central-difference idea to a whole network's gradients."
                    ),
                },
                {
                    "title": "The cost of invertibility",
                    "body": (
                        "An invertible map cannot change the number of dimensions, so a flow's latent has as many values as its data: 196,608 for a 256 × 256 colour image. Every layer must process all of them, and the model cannot discard detail the way an autoencoder's bottleneck does. Expressive flows therefore need many layers and many parameters, and on natural images they have been less efficient in parameters and compute than autoregressive or diffusion models of similar quality."
                        "\n\n"
                        "Invertibility also constrains topology. A continuous invertible map cannot tear space, so turning a single Gaussian blob into well-separated clusters forces the flow to stretch thin bridges of low density between them, which shows up as samples in between modes. Discrete data adds a further step: flows model densities of continuous values, so integer pixels must be dequantised with added noise before their likelihood can be measured."
                        "\n\n"
                        "Flows remain useful where an exact density or an exact inverse matters: density estimation in modest dimensions, likelihood-based anomaly scores, variational posteriors inside other models, and as the probability-flow view of diffusion models, which turns a trained diffusion model into a continuous-time flow with an exact likelihood."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: densities through a flow",
                "body": (
                    "Start in one dimension with z ~ N(0, 1) and x = g(z) = 2z + 1, so f(x) = (x − 1)/2 and |df/dx| = ½. The density of x at x = 2 is"
                    "\n\n"
                    "    p_X(2) = p_Z(f(2)) · ½ = N(0.5; 0, 1) × 0.5 = 0.3521 × 0.5 = 0.1760"
                    "\n\n"
                    "and log p_X(2) = −1.7371. The factor ½ is the price of stretching: g doubles every interval, so the same probability is spread over twice the length."
                    "\n\n"
                    "Now the coupling layer of the code below, in two dimensions, with s(x_1) = tanh(0.8·x_1) and t(x_1) = 0.5·x_1² − 1. At a point with x_1 = 0.5 the Jacobian is"
                    "\n\n"
                    "    [[1, 0], [∂y_2/∂x_1, exp(s(0.5))]]"
                    "\n\n"
                    "which is triangular, so its determinant is the product of the diagonal, exp(tanh(0.4)) = exp(0.3799) = 1.4622, whatever the off-diagonal entry is. The layer expands area by 46% near this point, and the density of y there is the base density of x divided by 1.4622. No matrix determinant had to be computed: the log-determinant is simply s(x_1) = 0.3799."
                ),
            },
            "code": {
                "title": "An affine coupling layer, inverted and checked",
                "source": _CODE_FLOW,
                "explanation": (
                    "The inverse reconstructs five random inputs to 1.1e-16, rounding error. At the first point the analytic log-determinant, s(x_1) = 0.100246, matches the log of the determinant of a central-difference Jacobian to six decimals. Evaluating the change-of-variables density of y on a 601 × 601 grid over [−6, 6]² gives a total probability of 0.9970; the missing 0.3% lies outside the grid, where the quadratic shift t(x_1) pushes some mass beyond y_2 = 6."
                ),
            },
            "practice": [
                "Stack two coupling layers in the code, the second transforming x_1 given x_2, and check that the total log-determinant is the sum of the two layers' values.",
                "Replace t(x_1) by 3·x_1² − 1 in the code and recompute the grid total. Explain why it falls further below 1, and enlarge the grid until it recovers.",
                "Use the central-difference approach of numerical_gradient from Step 5 of the build notebook to check the log-determinant of your two-layer flow at ten random points.",
                "Count the latent dimensions of a flow for 512 × 512 colour images, and compare with the latent of a diffusion model run in an autoencoder's 64 × 64 × 4 code space.",
            ],
            "build_step": 5,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────
        {
            "title": "Score functions and Langevin dynamics",
            "definition": "The gradient of the log-density with respect to the data, which can be learned without the normalising constant and used to draw samples by noisy gradient ascent.",
            "application": "Denoising score matching learns scores at several noise levels, and annealed Langevin dynamics samples by moving from high noise to low.",
            "pitfall": "Learning the score at one small noise level only: estimates are poor in low-density regions, so sampling from random starting points fails.",
            "objectives": [
                "Compute the score ∇ log p of Gaussians and Gaussian mixtures and explain why it does not depend on the normalising constant.",
                "Implement Langevin dynamics and annealed Langevin dynamics, and show that only the annealed sampler recovers the weights of separated modes.",
                "Relate a noise predictor to the score of the noisy data through ε* = −√(1 − ᾱ_t)·∇ log q_t, as Step 3 of the build does for a Gaussian mixture.",
            ],
            "sections": [
                {
                    "title": "The score and how to learn it",
                    "body": (
                        "The score of a density p is the vector field s(x) = ∇_x log p(x). It points towards higher probability, and it ignores normalisation: if p = p̃/Z, then ∇ log p = ∇ log p̃, because log Z does not depend on x. That matters because Z, an integral over the whole space, is exactly what makes most flexible densities intractable."
                        "\n\n"
                        "A score model s_θ(x) can be fitted by score matching, which minimises E‖s_θ(x) − ∇ log p_data(x)‖² without knowing p_data. Integration by parts rewrites it in terms of the trace of the Jacobian of s_θ, which is expensive in high dimensions. Denoising score matching avoids that: perturb each example, x̃ = x + σz, and regress s_θ(x̃) onto the score of the perturbation, −(x̃ − x)/σ² = −z/σ. The minimiser is the score of the perturbed data distribution p_σ, the data convolved with N(0, σ²I)."
                        "\n\n"
                        "Up to the factor −1/σ, that regression target is the noise z itself. Predicting the noise, as diffusion models do, is therefore learning a score, and the build's ideal noise predictor in Step 3 is exactly −√(1 − ᾱ_t) times the score of the noisy data."
                    ),
                },
                {
                    "title": "Langevin dynamics",
                    "body": (
                        "Given a score, Langevin dynamics draws samples by noisy gradient ascent on log p:"
                        "\n\n"
                        "    x_(k+1) = x_k + η·s(x_k) + √(2η)·z_k,   z_k ~ N(0, I)"
                        "\n\n"
                        "The drift η·s(x) pulls points towards high density; the noise √(2η)·z spreads them out; and the factor 2 balances the two so that p is the stationary distribution. As η → 0 and the number of steps grows, the samples' distribution converges to p under mild conditions. Large steps add bias; tiny steps need many iterations."
                        "\n\n"
                        "Two problems appear when the score is learned from data, as Song and Ermon pointed out. First, real data such as images concentrate near low-dimensional sets, so most of space has almost no data and the learned score there is poor, yet sampling starts from random points in exactly those regions. Second, the score inside a mode barely depends on the mode's weight, so Langevin started at random points distributes them between separated modes according to where they started, not according to the weights; crossing the valleys between modes takes exponentially long. The code below shows the second problem with the exact score of a mixture whose modes have weights 0.2 and 0.8."
                    ),
                },
                {
                    "title": "Annealing over noise levels",
                    "body": (
                        "Both problems shrink when the data are perturbed with large noise. The perturbed density covers all of space, so the score is learnable everywhere, and neighbouring modes merge, so the score at large noise sends points to each region in proportion to its weight. Small noise, by contrast, keeps the detail of the data. Annealed Langevin dynamics uses both: learn s_θ(x, σ) for a decreasing sequence σ_1 > σ_2 > ⋯ > σ_L, run Langevin at σ_1, then use its output to start σ_2, and so on. Song and Ermon scaled the step size with the noise level,"
                        "\n\n"
                        "    η_i = ε · σ_i² / σ_L²"
                        "\n\n"
                        "so that the update is comparable in relative size at every level."
                        "\n\n"
                        "Choosing the levels is a design decision. σ_1 should be comparable to the largest distances between data points, so that the first stage mixes every mode; σ_L should be small enough that its perturbation is invisible; and consecutive levels must overlap enough for each stage to start where the previous one ended, which usually means a geometric sequence. Denoising diffusion models are the same idea with a fixed schedule: their forward process defines the noise levels, and their reverse steps play the role of the Langevin stages."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one Langevin step and a score that ignores weights",
                "body": (
                    "Take the standard normal, whose score is s(x) = −x, a point x = 2, step size η = 0.1 and a noise draw z = −0.5. One Langevin step gives"
                    "\n\n"
                    "    x ← 2 + 0.1 × (−2) + √0.2 × (−0.5) = 2 − 0.2 − 0.2236 = 1.5764"
                    "\n\n"
                    "The drift moved the point 0.2 towards the mode and the noise a further 0.2236; with η = 0.1 the noise term, of size √(2η) = 0.447, dominates the drift for any point closer than 4.47 to the mode."
                    "\n\n"
                    "Now the mixture 0.2·N(−4, 1) + 0.8·N(4, 1). At x = 0, halfway between the modes, the responsibilities are exactly the weights, 0.2 and 0.8, and the score is 0.2 × (−4) + 0.8 × 4 = 2.4: it points towards the heavier mode. But at x = −3 the score is −1.0000, pointing to the left-hand mode, and it would still be −1.0000 if the weights were equal: inside a mode the other mode's weight changes the score by less than 10⁻⁹. A Langevin chain sitting at −3 has no way to learn that this mode holds only 20% of the probability. That is why the single-level sampler in the code leaves 0.521 of the points on the right instead of 0.8."
                ),
            },
            "code": {
                "title": "Langevin dynamics with one noise level and with annealing",
                "source": _CODE_LANGEVIN,
                "explanation": (
                    "With the exact score at a single noise level, 1,000 Langevin steps leave 0.521 of the points in the right-hand mode instead of 0.8: they stay on the side where they started, and the starting points were spread evenly. Annealing through ten noise levels from σ = 10 to 0.1, 100 steps each, puts 0.785 there, and the right-hand mode has mean 4.00 and standard deviation 1.01, matching the true 4 and 1."
                ),
            },
            "practice": [
                "In the lab notebook, rerun langevin with 20,000 steps instead of 1,000. Does the fraction in the right-hand mode approach 0.8? Use the density at x = 0 to estimate how many steps it would need.",
                "Run annealed_langevin in the lab notebook with 3 noise levels instead of 10, and with σ_1 = 2 instead of 10. Which change hurts the mode weights more, and why?",
                "In Step 3 of the build notebook, compute the ideal score at t = 1 and t = 100 for a point between two ring modes, using ideal_noise_predictor and the relation ε* = −√(1 − ᾱ_t)·∇ log q_t. How do the two differ?",
                "Explain why the factor √(2η) is needed in the Langevin update by running the code with √η instead and measuring the spread of the right-hand mode.",
            ],
            "build_step": 3,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────
        {
            "title": "The forward diffusion process",
            "definition": "A fixed Markov chain adding Gaussian noise over T steps according to a variance schedule, with a closed form q(x_t | x_0) that jumps to any step directly.",
            "application": "Training samples a random step t and its noisy x_t in one shot, which makes each training example cheap.",
            "pitfall": "Choosing a schedule that destroys the signal too early or too late: the last step must be close to pure noise for sampling to start correctly.",
            "objectives": [
                "Derive the closed form q(x_t | x_0) = N(√ᾱ_t·x_0, (1 − ᾱ_t)I) from the one-step forward process, and verify it against the step-by-step chain.",
                "Compare linear and cosine variance schedules through ᾱ_t, the signal-to-noise ratio and the value of ᾱ_T, and rescale a schedule for a different number of steps.",
                "Use the closed form to draw training examples in one step, as q_sample does in Step 2 of the build.",
            ],
            "sections": [
                {
                    "title": "From one step to the closed form",
                    "body": (
                        "The forward process adds noise in T steps:"
                        "\n\n"
                        "    q(x_t | x_(t−1)) = N(√(1 − β_t)·x_(t−1), β_t·I),   t = 1, …, T"
                        "\n\n"
                        "Write α_t = 1 − β_t and ᾱ_t = α_1·α_2 ⋯ α_t. Suppose x_(t−1) = √ᾱ_(t−1)·x_0 + √(1 − ᾱ_(t−1))·ε for a standard normal ε. One more step multiplies this by √α_t and adds independent noise of variance β_t. Independent Gaussian noises add their variances, so the new noise variance is α_t(1 − ᾱ_(t−1)) + β_t = α_t − ᾱ_t + 1 − α_t = 1 − ᾱ_t. By induction,"
                        "\n\n"
                        "    q(x_t | x_0) = N(√ᾱ_t·x_0, (1 − ᾱ_t)·I),   so   x_t = √ᾱ_t·x_0 + √(1 − ᾱ_t)·ε"
                        "\n\n"
                        "Two consequences shape everything that follows. The signal coefficient √ᾱ_t and the noise coefficient √(1 − ᾱ_t) have squares summing to 1, so data with unit variance keep unit variance at every step: the process is variance-preserving. And every x_t can be sampled from x_0 in one step, which is what makes training cheap: a training example is a random t, a random ε and one line of arithmetic, never a simulation of the chain. Step 2 of the build implements it as q_sample and checks it against the chain."
                    ),
                },
                {
                    "title": "Schedules and the signal-to-noise ratio",
                    "body": (
                        "The schedule β_1, …, β_T decides how quickly information is destroyed. A convenient summary is the signal-to-noise ratio"
                        "\n\n"
                        "    SNR(t) = ᾱ_t / (1 − ᾱ_t)"
                        "\n\n"
                        "which falls from very large at t = 1 to nearly 0 at t = T. Two requirements constrain it. At the end, ᾱ_T must be close to 0, so that x_T is indistinguishable from N(0, I), the distribution sampling starts from. In between, the SNR should pass gradually through the range where the model has useful work to do: if most steps are already pure noise, those steps teach the network little."
                        "\n\n"
                        "The original DDPM used β rising linearly from 10⁻⁴ to 0.02 over T = 1,000 steps. Nichol and Dhariwal later proposed the cosine schedule, which defines ᾱ_t directly as a squared cosine of t/T, with the betas clipped at 0.999; it destroys information more slowly in the early and middle steps. Because ᾱ_T ≈ exp(−Σ β_t) when the betas are small, what matters for the end point is the total of the betas, not their number. A linear schedule moved to fewer steps must therefore have its betas scaled up, by 1,000/T, or it will stop short of noise, as the code below shows."
                    ),
                },
                {
                    "title": "Checking a schedule in practice",
                    "body": (
                        "A schedule is cheap to check and expensive to get wrong, so check it before training:"
                        "\n\n"
                        "- Print ᾱ_T and its square root, the signal left at the last step. For an image scaled to [−1, 1], a signal coefficient of 0.01 leaves a ghost of amplitude 0.01, invisible under unit noise; 0.6 leaves the image clearly present."
                        "\n"
                        "- Plot log SNR(t) against t. Linear schedules spend many late steps at very low SNR; the cosine schedule spreads the steps more evenly."
                        "\n"
                        "- Look at noised examples at several t, as Step 2 of the build does with a digit: a digit should stay legible for the first few steps, fade through the middle and vanish before the end."
                        "\n"
                        "- Compare the closed form with the chain, both exactly, by iterating the coefficients, and by sampling. A wrong index, such as using ᾱ_(t−1) where ᾱ_t belongs, shows up immediately."
                        "\n\n"
                        "One indexing convention prevents most bugs: store ᾱ in an array of length T + 1 with ᾱ_0 = 1, so that alpha_bars[t] means ᾱ_t, and steps run from 1 to T. The build uses this convention throughout, and every sampler formula then reads exactly as it is written."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one pixel through the forward process",
                "body": (
                    "Take a pixel x_0 = 0.8 and the build's schedule, β rising linearly from 0.001 to 0.2 over T = 100 steps. At t = 50, ᾱ_50 = 0.0742, so"
                    "\n\n"
                    "    x_50 ~ N(√0.0742 × 0.8, 1 − 0.0742) = N(0.2179, 0.9622²)"
                    "\n\n"
                    "With the noise draw ε = −0.5, x_50 = 0.2179 + 0.9622 × (−0.5) = −0.2632: one multiplication and one addition, with no need to simulate the 50 steps. The signal-to-noise ratio is 0.0742/0.9258 = 0.080, so the noise already outweighs the signal more than twelve times over."
                    "\n\n"
                    "Now keep the DDPM endpoints, β from 0.0001 to 0.02, but use only T = 100 steps. The betas sum to 1.005, so ᾱ_T ≈ exp(−1.005) = 0.366 (exactly 0.3636), and the last step still holds"
                    "\n\n"
                    "    x_T ~ N(√0.3636 × 0.8, 1 − 0.3636) = N(0.4824, 0.7978²)"
                    "\n\n"
                    "a pixel whose value is still clearly visible. A sampler starting from N(0, 1) would start from the wrong distribution. Multiplying both endpoints by 1,000/T = 10 raises the sum of the betas to 10.05, and ᾱ_T falls to 2.04 × 10⁻⁵."
                ),
            },
            "code": {
                "title": "Four schedules, and the closed form against the chain",
                "source": _CODE_FORWARD,
                "explanation": (
                    "The DDPM schedule over 1,000 steps ends at ᾱ_T = 4.04e-05, a signal coefficient of 0.0064. The same endpoints over 100 steps end at 0.364 (signal 0.6030), far from noise, while betas scaled by 10 end at 2.04e-05. The cosine schedule keeps more signal halfway (ᾱ = 0.4938 at t = 50 against 0.0742) and ends lower, at 2.43e-07. After 50 chain steps the sampled mean, 0.2160, and spread, 0.9623, match the closed form's 0.2179 and 0.9622."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, use linear_betas and alpha_bars_from_betas to find the smallest T for which β from 10⁻⁴ to 0.02 gives ᾱ_T below 10⁻³.",
                "Extend the code to print, for each schedule, the first step at which SNR(t) drops below 1. How do the linear and cosine schedules differ?",
                "Use q_sample from Step 2 of the build notebook to noise one digit at t = 10, 25 and 50 with the same noise draw, and compute each image's correlation with the clean digit. Compare it with √ᾱ_t.",
                "Explain why the forward process is called variance-preserving, and what happens to data whose variance is 4 instead of 1.",
            ],
            "build_step": 2,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────
        {
            "title": "Learning the reverse process",
            "definition": "Training a network to predict the noise that was added to x_t, which fixes the mean of each reverse step and is equivalent, up to weighting, to learning the score.",
            "application": "A mean-squared noise-prediction loss with a time embedding is the standard objective; sampling then runs the reverse chain from pure noise.",
            "pitfall": "Leaving the time step out of the network's input: one network must denoise every noise level, so it has to know which one it faces.",
            "objectives": [
                "Derive the posterior q(x_(t−1) | x_t, x_0) and the mean of the reverse step in terms of the predicted noise.",
                "Explain why the simple noise-prediction loss has a positive floor, and compute it for Gaussian data at a given step.",
                "Show, with a model that cannot see t, why the network must be told the noise level, and implement the time input as a sinusoidal embedding.",
            ],
            "sections": [
                {
                    "title": "The reverse step and its target",
                    "body": (
                        "Sampling runs the forward chain backwards, from x_T ~ N(0, I) to x_0, so it needs p(x_(t−1) | x_t). That distribution depends on the whole data distribution and is unknown, but conditioned on the clean x_0 it is a Gaussian with known parameters:"
                        "\n\n"
                        "    q(x_(t−1) | x_t, x_0) = N(μ̃_t, β̃_t·I),   β̃_t = β_t·(1 − ᾱ_(t−1))/(1 − ᾱ_t)"
                        "\n\n"
                        "    μ̃_t = (√ᾱ_(t−1)·β_t/(1 − ᾱ_t))·x_0 + (√α_t·(1 − ᾱ_(t−1))/(1 − ᾱ_t))·x_t"
                        "\n\n"
                        "The model p_θ(x_(t−1) | x_t) = N(μ_θ(x_t, t), σ_t²·I) imitates it with an estimate of x_0 in place of the real one. Ho, Jain and Abbeel parameterised that estimate through the noise: since x_t = √ᾱ_t·x_0 + √(1 − ᾱ_t)·ε, predicting ε̂ = ε_θ(x_t, t) gives x̂_0 = (x_t − √(1 − ᾱ_t)·ε̂)/√ᾱ_t, and substituting it into μ̃_t yields"
                        "\n\n"
                        "    μ_θ(x_t, t) = (x_t − β_t/√(1 − ᾱ_t)·ε̂) / √α_t"
                        "\n\n"
                        "Training then needs only the simple loss E‖ε − ε_θ(x_t, t)‖² over random examples, steps and noise draws, a reweighted form of the variational bound on log p(x). Step 7 of the build implements the reverse step from this formula as ddpm_step."
                    ),
                },
                {
                    "title": "Why the loss cannot reach zero",
                    "body": (
                        "Under squared error the best possible predictor is the conditional mean ε*(x, t) = E[ε | x_t = x], and its loss is the conditional variance of ε given x_t, averaged over x_t. That is zero only if x_t determines ε, which it never does: many pairs (x_0, ε) lead to the same x_t."
                        "\n\n"
                        "For one-dimensional Gaussian data x_0 ~ N(m, s²) everything is explicit. The pair (x_t, ε) is jointly Gaussian, so"
                        "\n\n"
                        "    ε*(x, t) = √(1 − ᾱ_t)·(x − √ᾱ_t·m) / (ᾱ_t·s² + 1 − ᾱ_t),   floor(t) = ᾱ_t·s² / (ᾱ_t·s² + 1 − ᾱ_t)"
                        "\n\n"
                        "At small t the noise is tiny compared with the data's spread, ᾱ_t·s² ≫ 1 − ᾱ_t, and the floor approaches 1: the noise cannot be separated from the data. At large t, x_t is almost all noise and the floor approaches 0. The average floor over t depends on the data and the schedule, and for real data nobody knows it."
                        "\n\n"
                        "The practical lessons: never read a diffusion model's loss as a distance from perfection, compare losses only at matched steps or with the same sampling of t, and judge models by samples. The relation ε*(x, t) = −√(1 − ᾱ_t)·∇ log q_t(x) also shows that the noise predictor is a scaled score, which connects this lesson to score matching and Langevin dynamics."
                    ),
                },
                {
                    "title": "Telling the network which step it faces",
                    "body": (
                        "One network predicts the noise at every step, and the best prediction depends strongly on t: for the Gaussian above, ε* at t = 1 and t = 100 are different functions of x. A network that does not see t can only learn one compromise for all steps, an average of incompatible answers, and its loss stays well above the floor. The code below measures this with the simplest possible model, a straight line in x_t."
                        "\n\n"
                        "The standard input is a sinusoidal embedding of t, borrowed from the transformer's positional encoding: sines and cosines of t at geometrically spaced frequencies,"
                        "\n\n"
                        "    emb(t) = [sin(ω_0·t), …, sin(ω_(h−1)·t), cos(ω_0·t), …, cos(ω_(h−1)·t)],   ω_i = 10000^(−i/h)"
                        "\n\n"
                        "Low frequencies vary slowly with t and let the network tell early steps from late ones; high frequencies distinguish neighbouring steps. In image models the embedding passes through a small MLP and is added to the feature maps of every block of a U-Net; in the build's MLP it is simply concatenated to the input, which Step 4 implements as time_embedding."
                        "\n\n"
                        "Some formulations feed the noise level σ_t or log SNR instead of the integer t. What matters is that the input identifies the noise level uniquely and smoothly."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the ideal noise prediction for Gaussian data",
                "body": (
                    "Let the data be x_0 ~ N(1, 0.3²) and use the build's schedule, where ᾱ_10 = 0.9038, so √ᾱ_10 = 0.9507 and 1 − ᾱ_10 = 0.0962. At step 10 the noisy data have variance ᾱ·s² + 1 − ᾱ = 0.9038 × 0.09 + 0.0962 = 0.1775. The ideal prediction at x_t = 1.2 is"
                    "\n\n"
                    "    ε* = √0.0962 × (1.2 − 0.9507 × 1) / 0.1775 ≈ 0.3102 × 0.2493 / 0.1775 ≈ 0.4355"
                    "\n\n"
                    "and at x_t = 0.5 it is −0.7873: points above the noisy data's mean of 0.9507 were probably pushed up by positive noise, points below it by negative noise."
                    "\n\n"
                    "The best achievable loss at this step is"
                    "\n\n"
                    "    floor(10) = 0.9038 × 0.09 / 0.1775 = 0.458"
                    "\n\n"
                    "so even a perfect network leaves almost half the noise variance unexplained at t = 10, and at t = 1 the floor is 0.989. The code below confirms the average picture with 200,000 samples: over all steps the ideal predictor scores 0.1147, and a linear model that ignores t cannot do better than 0.2561, more than twice the floor."
                ),
            },
            "code": {
                "title": "What a noise predictor loses without the time step",
                "source": _CODE_TIME_INPUT,
                "explanation": (
                    "On 200,000 examples from Gaussian data, the exact predictor scores 0.1147, its floor averaged over the steps. One linear model shared by all steps reaches only 0.2561, while the same linear model fitted separately for each step matches the floor, 0.1146: the form of the model was never the problem, only the missing time input. The ideal loss at individual steps falls from 0.9663 at t = 1 to 0.4523 at t = 10, 0.0568 at t = 30 and 0.0000 at t = 100."
                ),
            },
            "practice": [
                "In Step 7 of the build notebook, show numerically that ddpm_step's ε-form mean equals μ̃_t computed from x̂_0 and x_t, for one random x_t, ε̂ and t.",
                "Train the ring model of Step 6 of the build notebook with the time embedding replaced by zeros (pass t = 0 to time_embedding for every example) and compare its loss with the ideal predictor's 0.217.",
                "Using the formula for floor(t), compute the floor at t = 1, 25, 50 and 100 for data with s = 1 instead of 0.3, and explain how the data's spread changes which steps are hardest.",
                "Explain why the build's time_embedding uses both sines and cosines, by finding two steps t whose sine-only embeddings would be hard to tell apart.",
            ],
            "build_step": 7,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────
        {
            "title": "Fast sampling with DDIM",
            "definition": "A non-Markovian reverse process that shares the DDPM training objective and allows deterministic sampling with far fewer steps than the forward chain used.",
            "application": "Sampling with tens rather than a thousand steps trades a little quality for a large speed-up, and the deterministic path enables inversion and interpolation.",
            "pitfall": "Assuming fewer steps cost nothing: quality degrades as the step count falls, so compare samples at the step counts you will deploy.",
            "objectives": [
                "Write the DDIM update from the predicted clean sample x̂_0, and show that η = 1 with consecutive steps recovers the DDPM step while η = 0 is deterministic.",
                "Sample with a subsequence of steps and measure how quality falls as the number of steps shrinks, separating sampler error from network error.",
                "Recognise when a deterministic sampler drifts outside the data range, and repair it by clipping x̂_0, as the build does on the digits.",
            ],
            "sections": [
                {
                    "title": "Same training, a different sampler",
                    "body": (
                        "The DDPM objective only ever uses the marginals q(x_t | x_0); it never looks at how x_(t−1) and x_t are linked. Song, Meng and Ermon observed that many forward processes share those marginals, including non-Markovian ones in which x_(t−1) depends on x_0 as well as x_t, and that a network trained once with the DDPM loss serves all of them. Each choice gives a different sampler. Their denoising diffusion implicit model (DDIM) predicts the clean sample and then moves to an earlier step t′ < t:"
                        "\n\n"
                        "    x̂_0 = (x_t − √(1 − ᾱ_t)·ε̂) / √ᾱ_t"
                        "\n\n"
                        "    x_(t′) = √ᾱ_(t′)·x̂_0 + √(1 − ᾱ_(t′) − σ²)·ε̂ + σ·z"
                        "\n\n"
                        "where σ = η·√((1 − ᾱ_(t′))/(1 − ᾱ_t))·√(1 − ᾱ_t/ᾱ_(t′)) sets the amount of fresh noise, through a parameter η between 0 and 1."
                        "\n\n"
                        "The first term places the prediction at the noise level of t′; the second reuses the predicted noise direction; the third adds fresh noise. With η = 1 and t′ = t − 1, σ² equals the DDPM posterior variance β̃_t and the update is exactly a DDPM step, as Step 8 of the build verifies to 1.8 × 10⁻¹⁴. With η = 0 there is no fresh noise: the map from x_T to x_0 is deterministic."
                    ),
                },
                {
                    "title": "Fewer steps, and what they cost",
                    "body": (
                        "Nothing in the update requires t′ = t − 1, so sampling can use a short subsequence such as 100, 90, …, 10, 0. Each step costs one network evaluation, so ten steps are ten times cheaper than a hundred. The deterministic sampler can be read as a discretisation of an ordinary differential equation, the probability-flow ODE of the score-based view, and larger steps mean a coarser discretisation."
                        "\n\n"
                        "The cost is discretisation error, and it is best measured where the network is perfect. The code below uses the exact noise predictor of a two-component mixture, so every error is the sampler's. With 100 steps DDIM's samples are within the noise floor of exact samples, at 20 steps the error is clear, and at 3 steps the distribution is badly wrong; at every step count the deterministic sampler beats the stochastic one with η = 1."
                        "\n\n"
                        "With a trained network a second error appears, and the two add. On the build's ring, the network's own error sets a floor that no number of steps removes: an MMD² of 0.003 to 0.004 at 100 and 50 steps for the seed the settings were tuned on, and 0.004 to 0.007 at 100 steps for two fresh seeds. For the tuned seed, 20 steps add about as much error again, and at 10 steps and below the sampler dominates. The right number of steps is therefore a property of the model and the data, and it has to be measured at the step counts you intend to deploy."
                    ),
                },
                {
                    "title": "Determinism: inversion, interpolation and fragility",
                    "body": (
                        "With η = 0 every starting noise x_T maps to one sample, and running the updates in the opposite direction, from x_0 towards x_T, approximately recovers the noise that produces a given image. This DDIM inversion is the basis of many editing methods: invert an image, change the condition or the code, and decode again. Interpolating between two starting noises gives a smooth path between two samples, which a stochastic sampler cannot offer."
                        "\n\n"
                        "Determinism has a cost the build makes visible. A stochastic sampler adds fresh noise at every step, which plausibly washes out some of the network's earlier mistakes; a deterministic one carries every error forward. On the digits, deterministic DDIM with the trained network does badly even with all 100 steps: label agreement falls from 0.997 to 0.823 and 58% of the pixels leave [−1, 1]. Clipping x̂_0 to the data range at every step, and recomputing ε̂ from the clipped value, repairs it: with 20 clipped steps agreement is 0.983, close to DDPM's 100 steps at a fifth of the cost."
                        "\n\n"
                        "Treat clipping as a repair that uses prior knowledge (pixels are bounded), not as a free improvement, and report whether it was used. Its necessity is a sign that the network's predictions of x_0 are poor, typically at large t."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one DDIM jump from step 25 to step 10",
                "body": (
                    "Use the build's schedule, where ᾱ_25 = 0.5279 and ᾱ_10 = 0.9038. Suppose the current value is x_25 = 0.3 and the network predicts ε̂ = −0.4. The predicted clean value is"
                    "\n\n"
                    "    x̂_0 = (0.3 − √(1 − 0.5279) × (−0.4)) / √0.5279 = (0.3 + 0.2748) / 0.7266 = 0.7912"
                    "\n\n"
                    "With η = 0, the jump to step 10 re-noises this prediction to the level of step 10, reusing the same noise direction:"
                    "\n\n"
                    "    x_10 = √0.9038 × 0.7912 + √(1 − 0.9038) × (−0.4) = 0.7521 − 0.1241 = 0.6281"
                    "\n\n"
                    "Fifteen steps of the forward chain were crossed with one network evaluation. Had the network's prediction been off by 0.1, say ε̂ = −0.3 instead of −0.4, x̂_0 would have been 0.6966 rather than 0.7912 and x_10 would have been 0.5692 rather than 0.6281, an error carried forward without any fresh noise to blur it. The next jump starts from that slightly wrong value, which is why a deterministic sampler is more sensitive to the network's errors than a stochastic one, even though it is the more accurate integrator when the network is exact."
                ),
            },
            "code": {
                "title": "DDIM and stochastic sampling with an exact noise predictor",
                "source": _CODE_DDIM,
                "explanation": (
                    "Two independent sets of 20,000 exact samples differ by a Wasserstein-1 distance of 0.0216, the noise floor. With the exact predictor, deterministic DDIM reaches 0.0119 at 100 steps, 0.0578 at 20, 0.1175 at 10, 0.2309 at 5 and 0.5375 at 3. The stochastic sampler (η = 1) is worse at every count, 0.0468 at 100 steps and 0.1142 at 20, so its discretisation error is larger at these step sizes. All of this error is the sampler's: the predictor is exact."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, add η = 0.5 to the sweep of sample_ddim on the ring and compare its MMD² with η = 0 and η = 1 at 10 and 20 steps.",
                "Write a DDIM inversion for the ring: starting from ring_held at t = 1, apply the η = 0 update in reverse, x_(t′) = √ᾱ_(t′)·x̂_0 + √(1 − ᾱ_(t′))·ε̂ with t′ > t and ε̂ from the trained network, up to t = T (ddim_step itself assumes t′ < t when η > 0). Then decode with the sample_ddim loop. How far are the reconstructions from the originals with 20 and with 100 steps?",
                "In the code above, replace the uniform subsequence by one that takes more steps at small t (for example quadratic spacing) and compare the Wasserstein distances at 10 steps.",
                "Using the build's clip_x0, measure how many of the 300 digits' pixels the clipping changes at t = 100, 50 and 10. At which steps is the network's x̂_0 least reliable?",
            ],
            "build_step": 8,
        },
        # ── 10 ────────────────────────────────────────────────────────────────
        {
            "title": "Guidance",
            "definition": "Steering samples towards a condition by mixing conditional and unconditional predictions (classifier-free) or by adding a classifier's gradient, scaled by a guidance weight.",
            "application": "Classifier-free guidance trains one network with the condition randomly dropped; larger weights increase adherence to the condition and reduce diversity.",
            "pitfall": "Turning guidance up too far: samples become saturated and stereotyped, trading diversity and realism for adherence.",
            "objectives": [
                "Write the classifier-free guidance combination (1 + w)·ε̂(x_t, c) − w·ε̂(x_t, ∅) and relate it to sharpening the class likelihood p(c | x_t).",
                "Train one network to be both conditional and unconditional by dropping the condition with a fixed probability, as drop_labels does in Step 9 of the build.",
                "Measure the trade-off between adherence and diversity across guidance weights, with a classifier, within-class distances and saturation.",
            ],
            "sections": [
                {
                    "title": "Two ways to steer a sampler",
                    "body": (
                        "A conditional diffusion model learns ε̂(x_t, t, c) for a condition c, such as a class label or a text prompt, and sampling with it draws from p(x | c). In practice those samples are often only loosely tied to the condition, and one wants to trade some diversity for samples that match it more clearly. Guidance does this by changing the score used at each step."
                        "\n\n"
                        "Bayes' rule splits the conditional score into two parts: ∇ log p(x_t | c) = ∇ log p(x_t) + ∇ log p(c | x_t). Classifier guidance trains a separate classifier on noisy inputs x_t and adds w times the gradient of its log-probability, pushing samples towards inputs the classifier finds clearly of class c. It needs that extra classifier, trained at every noise level, and the sampler follows the classifier's gradients, which can reward features that fool the classifier rather than features of the class."
                        "\n\n"
                        "Classifier-free guidance, proposed by Ho and Salimans, removes the classifier. The difference between the conditional and unconditional scores is itself ∇ log p(c | x_t), so both predictions from one network provide the classifier's gradient implicitly:"
                        "\n\n"
                        "    ε̃ = (1 + w)·ε̂(x_t, c) − w·ε̂(x_t, ∅) = ε̂(x_t, ∅) + (1 + w)·(ε̂(x_t, c) − ε̂(x_t, ∅))"
                        "\n\n"
                        "w = 0 is plain conditional sampling. In terms of scores, the guided prediction belongs to p(x_t)·p(c | x_t)^(1 + w), so larger w favours inputs that are unambiguously of class c; the sampler follows these guided scores only approximately, so this describes the tendency rather than the exact distribution sampled."
                    ),
                },
                {
                    "title": "Training with a dropped condition",
                    "body": (
                        "Classifier-free guidance needs the unconditional prediction ε̂(x_t, ∅) as well as the conditional one. Rather than train two networks, one network is trained with the condition replaced by a special null token on a random fraction p_drop of the examples, typically 10 to 20%. The null token is just another input value, an extra one-hot position for class labels or an empty prompt for text, and the network learns to predict noise both with and without the condition. In Step 9 of the build, drop_labels does this with p_drop = 0.1 and an eleventh one-hot position for the null label."
                        "\n\n"
                        "The cost moves to sampling: every step needs two network evaluations, one conditional and one unconditional, so guided sampling costs twice as much per step. Batching the two predictions together recovers some of the speed on parallel hardware."
                        "\n\n"
                        "The dropping rate is a trade-off of its own. Too low, and the unconditional prediction is poorly trained, so the guidance direction is noisy; too high, and the conditional prediction gets fewer examples. The guidance weight, by contrast, is chosen at sampling time without retraining, which is why it is the setting that is tuned most."
                    ),
                },
                {
                    "title": "Measuring the trade-off",
                    "body": (
                        "Guidance improves adherence and reduces diversity, and both have to be measured, not assumed. On the build's digits, with a classifier trained on real training digits:"
                        "\n\n"
                        "- Adherence: label agreement rises from 0.843 without guidance to 0.973 at w = 0.5 and 0.997 at w = 1, then stays flat."
                        "\n"
                        "- Diversity: the mean distance between two samples of the same label falls from 4.00 at w = 0 to 3.38 at w = 1 and 2.67 at w = 4, against 4.53 for real digits. At w = 4 ten samples of the digit 4 are nearly identical."
                        "\n"
                        "- Realism: the share of pixels pushed outside [−1, 1] rises from 0.271 to 0.609, and MMD² against held-out digits is lowest at moderate weights (0.0125 at w = 0.5 and 1) and rises to 0.082 at w = 4."
                        "\n\n"
                        "So moderate guidance improved agreement and MMD² at some cost in diversity and saturation, while strong guidance bought no further adherence and cost diversity and realism. Text-to-image systems typically use larger weights because adherence to a prompt is harder to achieve, and they show the same saturated, stereotyped look when the weight is pushed too far. Report the weight with every sample or metric, and sweep it rather than fixing it by eye."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one guided prediction",
                "body": (
                    "At some step the network predicts noise ε̂(x_t, c) = 0.30 with the label and ε̂(x_t, ∅) = 0.50 with the null label. With guidance weight w = 2 the sampler uses"
                    "\n\n"
                    "    ε̃ = (1 + 2) × 0.30 − 2 × 0.50 = 0.90 − 1.00 = −0.10"
                    "\n\n"
                    "The two predictions differed by −0.20; guidance amplified that difference threefold, from the unconditional 0.50 to 0.50 + 3 × (−0.20) = −0.10. Since predicted noise is a negatively scaled score, the step now moves x_t further in the direction that makes the label more likely than the conditional model alone would."
                    "\n\n"
                    "Count the cost. With DDPM's 100 steps, unguided conditional sampling needs 100 network evaluations per sample and guided sampling 200. Training is unchanged in cost: with p_drop = 0.1, about 10% of training examples teach the unconditional prediction, which is why the network serves both."
                    "\n\n"
                    "In the code below, guidance on a one-dimensional two-class problem moves the class-1 samples' mean from 1.006 to 1.591 as w rises from 0 to 8, away from the other class, and their spread falls from 0.566 to 0.450."
                ),
            },
            "code": {
                "title": "Classifier-free guidance on two overlapping classes",
                "source": _CODE_GUIDANCE,
                "explanation": (
                    "With exact noise predictors, unguided sampling (w = 0) reproduces class 1 closely: mean 1.006 against the true 1, spread 0.566 against 0.6 (the shortfall is the 100-step sampler's discretisation error; with 1,000 steps it is 0.594), and 0.9627 of the samples fall on the class-1 side. Guidance pushes the samples away from class 0: at w = 1 the mean is 1.240 and 0.9998 lie on the class-1 side, and by w = 8 the mean is 1.591 and the spread has shrunk to 0.450."
                ),
            },
            "practice": [
                "In Step 9 of the build notebook, add w = 0.25 and w = 8 to the sweep and plot label agreement against diversity for all weights. Where would you set w, and why?",
                "Retrain the digit model of Step 9 with P_DROP = 0.0 and sample with guided_noise at w = 1. What does the 'unconditional' prediction contain when the null label was never seen, and what happens to the samples?",
                "In the code above, compute the exact density p(x | c = 1)·p(c = 1 | x)^w on a grid for w = 1 and compare its mean and spread with the guided samples. Is guidance sampling from it exactly?",
                "Estimate the sampling cost of guided DDPM with 100 steps and of clipped DDIM with 20 steps for 10,000 digits, in network evaluations, using the build's DigitDiffusion.",
            ],
            "build_step": 9,
        },
        # ── 11 ────────────────────────────────────────────────────────────────
        {
            "title": "Latent diffusion",
            "definition": "Running the denoising chain in the compressed code space of a pretrained autoencoder instead of pixel space, then decoding the generated code into an image.",
            "application": "Compression cuts compute by orders of magnitude and, with cross-attention conditioning, enables high-resolution text-to-image models.",
            "pitfall": "Blaming the diffusion model for artefacts that the autoencoder introduces: evaluate the autoencoder's reconstructions on their own.",
            "objectives": [
                "Explain how latent diffusion splits generation into a pretrained autoencoder and a diffusion model on its codes, and estimate the reduction in values per denoising step.",
                "Evaluate an autoencoder on its own, with reconstruction error and a downstream measurement, before training a diffusion model on its codes.",
                "Describe how cross-attention injects a text condition into the denoising network.",
            ],
            "sections": [
                {
                    "title": "Two stages: compress, then generate",
                    "body": (
                        "Pixel-space diffusion spends most of its effort on detail that is nearly invisible: high-frequency texture, exact noise patterns, redundant colour channels. Rombach and colleagues separated the two jobs. First, an autoencoder is trained to compress images into a smaller spatial grid of latent codes and to reconstruct them, with losses chosen to keep reconstructions perceptually sharp (a perceptual feature loss and an adversarial term, not only squared error). Its decoder handles the fine detail. Second, a diffusion model is trained on the codes z = E(x) of the training images, exactly as before but in the latent space. To generate, sample a code with the diffusion model and decode it: x = D(z)."
                        "\n\n"
                        "Every denoising step now processes the latent grid rather than the image. An autoencoder that downsamples a 512 × 512 × 3 image by a factor of 8 in each direction into 4 channels produces a 64 × 64 × 4 code: 16,384 values instead of 786,432, 48 times fewer. The autoencoder runs once per sample, at the end, while the denoiser runs at every step, so the saving applies to almost all of the sampling cost and to training as well."
                        "\n\n"
                        "The latent space is a regular image-like grid, so the same convolutional U-Net architectures work on it, and the compression factor becomes a design choice balancing cost against what the decoder can restore."
                    ),
                },
                {
                    "title": "The autoencoder bounds the quality",
                    "body": (
                        "Whatever the diffusion model does, its samples pass through the decoder, so the decoder's reconstruction quality is a ceiling on sample quality. Too little compression wastes the cost saving; too much destroys detail that no diffusion model can restore."
                        "\n\n"
                        "This is why the autoencoder must be evaluated on its own before anything is trained on its codes: reconstruct held-out images and measure the error, with a perceptual or task-based measurement as well as pixel error. The code below does this with the simplest linear autoencoder, principal component analysis, on the 8 × 8 digits, and uses a classifier trained on real digits as the task-based measurement. With 16 components, four times fewer values than pixels, the classifier's accuracy on reconstructions is 0.965 against 0.975 on the originals; with 4 components it is 0.692, so a generator that imitated the codes of real digits perfectly in that space would still produce digits that the classifier recognises only about 69% of the time."
                        "\n\n"
                        "The latent distribution matters too. Rombach and colleagues regularised it, with a small KL penalty towards a standard normal or a vector-quantisation layer, so that codes have a controlled scale; an unregularised latent with arbitrary scale would interact badly with a noise schedule designed for unit variance. Rescaling the codes to unit variance before diffusion is a common precaution."
                    ),
                },
                {
                    "title": "Conditioning with cross-attention",
                    "body": (
                        "Text-to-image models need a condition far richer than a class label. Latent diffusion conditions the denoiser through cross-attention: a text encoder turns the prompt into a sequence of token embeddings, and at several layers of the U-Net the image features attend to them. With image features H (one row per spatial position) and token embeddings C,"
                        "\n\n"
                        "    Attention(Q, K, V) = softmax(Q·Kᵀ/√d)·V,   Q = H·W_Q,  K = C·W_K,  V = C·W_V"
                        "\n\n"
                        "so every spatial position gathers information from the tokens most relevant to it. The same mechanism accepts other sequences, such as layouts or segmentation maps, and classifier-free guidance applies unchanged, with the empty prompt as the null condition."
                        "\n\n"
                        "This architecture made high-resolution text-to-image generation affordable to train and run, and openly released models built on it are widely used. Their failure modes split along the two stages: garbled small text, faces at low resolution or fine textures often come from the autoencoder, while wrong composition, missing objects or ignored words come from the diffusion model and its conditioning. Telling them apart starts with reconstructing real images through the autoencoder alone."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what compression buys, and what it costs",
                "body": (
                    "A 512 × 512 colour image holds 512 × 512 × 3 = 786,432 values. An autoencoder with downsampling factor 8 and 4 latent channels maps it to 64 × 64 × 4 = 16,384 values, 48 times fewer. A denoiser whose cost grows in proportion to the number of values it processes therefore does about one forty-eighth of the work per step; with 50 sampling steps, that saving is applied 50 times, while the decoder's extra cost is paid once."
                    "\n\n"
                    "Now the cost side, measured on the digits in the code below. Principal component analysis plays the autoencoder. Reconstruction error falls as the latent grows: a mean squared error of 0.1527 with 4 components, 0.0975 with 8, 0.0457 with 16 and 0.0108 with 32. A classifier trained on real digits recognises 0.975 of the originals, and 0.692, 0.879, 0.965 and 0.973 of the reconstructions. Sixteen components, a four-fold compression, lose only one point of accuracy; four components, sixteen-fold, lose 28 points. If a diffusion model trained in the 4-component space produced recognisable digits only 69% of the time, the fault would be the autoencoder's, and no amount of diffusion training would fix it."
                ),
            },
            "code": {
                "title": "How much a linear autoencoder can compress the digits",
                "source": _CODE_LATENT,
                "explanation": (
                    "A logistic-regression classifier trained on real digits scores 0.975 on held-out originals. On PCA reconstructions with 32 components (2 times fewer values) it scores 0.973, with a mean squared error of 0.0108; with 16 components (4 times fewer) 0.965; with 8 components it drops to 0.879 and with 4 to 0.692, with errors of 0.0975 and 0.1527. The useful compression for this data lies around 16 components, and beyond it the decoder, not any generator, limits quality."
                ),
            },
            "practice": [
                "Train the diffusion model of Step 9 of the build notebook on 16-component PCA codes of the digits (scaled to unit variance) instead of pixels, decode the samples, and compare label agreement and sampling time with the pixel-space model.",
                "Repeat the code with a nonlinear autoencoder of your choice, for example scikit-learn's MLPRegressor trained to reproduce its input through a narrow hidden layer, and compare its accuracy on reconstructions with PCA's at 8 components.",
                "Measure the MMD² of Step 1 of the build notebook between PCA reconstructions of held-out digits and the originals, using mmd2_unbiased with the build's digit bandwidth. What is the smallest latent size at which it falls inside the real-data noise floor?",
                "For a 1024 × 1024 colour image, compute the number of values in the latent of an autoencoder with downsampling factor 8 and 4 channels, and the reduction factor.",
            ],
        },
        # ── 12 ────────────────────────────────────────────────────────────────
        {
            "title": "Evaluating generative models and their risks",
            "definition": "Measuring fidelity and diversity with sample-based metrics such as FID and precision-recall, likelihood where available, and human review of harms such as memorisation and misuse.",
            "application": "Report several metrics with the reference set and sample count stated, check for near-copies of training data, and document intended and prohibited uses.",
            "pitfall": "Comparing FID scores computed with different sample sizes, feature extractors or preprocessing, which are not comparable.",
            "objectives": [
                "Compute a Fréchet distance between feature distributions and explain why scores with different sample sizes, features or preprocessing are not comparable.",
                "Calibrate a nearest-neighbour memorisation check on held-out data and validate it with a positive control, as Step 10 of the build does.",
                "Write an evaluation protocol and a model card that report several metrics, their sample sizes, memorisation results and intended and prohibited uses.",
            ],
            "sections": [
                {
                    "title": "Fidelity, diversity and the metrics that mix them",
                    "body": (
                        "A generative model can fail in two broad ways: its samples can look wrong (low fidelity), or they can look right but cover only part of the data (low diversity). Most metrics mix the two into one number."
                        "\n\n"
                        "The Fréchet Inception Distance (FID) of Heusel and colleagues embeds real and generated images with a fixed pretrained image classifier, fits a Gaussian to each set of features and reports the Fréchet distance between the two Gaussians:"
                        "\n\n"
                        "    FID = ‖μ_r − μ_g‖² + tr(Σ_r + Σ_g − 2·(Σ_r·Σ_g)^(1/2))"
                        "\n\n"
                        "Lower is better, and it penalises both wrong means (fidelity) and wrong spread (diversity). MMD compares the same feature sets without assuming Gaussians, and with its unbiased estimator it fluctuates around 0 for matching distributions. Precision and recall for generative models separate the two failures: precision asks what fraction of samples land near real data, recall what fraction of real data has samples nearby. Where a likelihood exists it adds a third view, and for conditional models a classifier or a text-image similarity score measures adherence to the condition."
                        "\n\n"
                        "Every one of these depends on its feature space. Features from a classifier trained on natural photographs may ignore what matters in medical scans or line drawings, so a good score in an unsuitable feature space proves little."
                    ),
                },
                {
                    "title": "Protocols: why numbers are not comparable",
                    "body": (
                        "The Fréchet distance is estimated from samples, and its estimate is biased upwards: noise in the estimated means and covariances adds to the distance. The bias shrinks as the sample size grows, so the same model scores better with more samples. The code below shows a perfect model scoring 0.893 with 100 samples and 0.017 with 10,000, while a model with every mean shifted scores 0.370 with 10,000: evaluated with fewer samples, the perfect model looks worse than the flawed one."
                        "\n\n"
                        "Other protocol choices move scores just as much: the feature extractor and its version, the image resizing and compression applied before it, whether the reference set is the training set or a held-out set, and the number of samples on each side. A score is a property of a model and a protocol together."
                        "\n\n"
                        "So an evaluation report should state:"
                        "\n\n"
                        "- the metric, the feature extractor and the preprocessing;"
                        "\n"
                        "- the reference set and the number of real and generated samples;"
                        "\n"
                        "- the sampler, its number of steps and any guidance weight;"
                        "\n"
                        "- the spread over several sampling seeds, and over training seeds where affordable;"
                        "\n"
                        "- a noise floor, such as real data against real data under the same protocol."
                        "\n\n"
                        "Compare models only under one protocol, preferably re-running baselines rather than copying their published numbers."
                    ),
                },
                {
                    "title": "Memorisation, misuse and documentation",
                    "body": (
                        "Distribution metrics cannot see copying: in Step 10 of the build, training images with a little noise added score an MMD² of −0.00066 against held-out digits, as good as real data. Researchers have extracted near-copies of training images from large text-to-image diffusion models, especially images repeated many times in their training data. Copying matters because training sets contain private and copyrighted images."
                        "\n\n"
                        "The direct check compares each sample with its nearest training example. Calibrate the distance on held-out real data, which shows how close a genuinely new example typically comes, and include a positive control, such as perturbed training images, that the check must flag. A check that finds nothing without a positive control has not shown anything. Pixel distances miss shifted, cropped or recoloured copies, so large systems compare features or use specialised copy-detection models."
                        "\n\n"
                        "Misuse needs its own documentation. A model card states what the model is for, what it must not be used for (for example images of real people without consent), the data and its licences, the evaluation protocol and results including memorisation, and known limitations and biases, such as which groups or styles it renders poorly or stereotypically. Labelling generated media as synthetic, by metadata or watermarking, helps others tell real from generated, though no current method is fully robust to removal."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: calibrating a memorisation check",
                "body": (
                    "Step 10 of the build checks whether its generated digits copy the 1,200 training images. First it measures the scale: each of the 597 held-out real digits has a nearest training digit at a median distance of 2.08 (in pixel units on the [−1, 1] scale). It defines a copy as a sample closer to some training image than 99% of held-out digits are, which puts the threshold at the 1st percentile of those distances, 1.25. By construction about 1% of new real digits fall below it; among the first 300 held-out digits the rate is 0.007."
                    "\n\n"
                    "Next the positive control: 300 training images with noise of standard deviation 0.1 per pixel added, at a median distance of 0.79 from their originals. The check flags all of them, a copy rate of 1.000, so it can detect copies. Their MMD² against held-out digits is −0.00066, indistinguishable from real data: MMD alone would have passed a model that only copied."
                    "\n\n"
                    "Finally the model: for guided samples at w = 1 the copy rate is 0.000 and the median distance to the nearest training digit is 2.61, larger than held-out digits' 2.09. The samples are new, though not because the model is principled: it is small and trained for seconds. The same procedure must be repeated for every model, because memorisation grows with capacity, training time and duplication in the data."
                ),
            },
            "code": {
                "title": "The Fréchet distance depends on the sample size",
                "source": _CODE_FRECHET,
                "explanation": (
                    "Against 10,000 reference features, a perfect model scores 0.893 with 100 generated samples, 0.177 with 500, 0.052 with 2,000 and 0.017 with 10,000; the true distance is 0. A model with every mean shifted by 0.15, true distance 16 × 0.15² = 0.36, scores 1.246, 0.517, 0.403 and 0.370. Evaluated with 100 samples the perfect model (0.893) looks worse than the flawed one evaluated with 2,000 (0.403) or 10,000 (0.370)."
                ),
            },
            "practice": [
                "In Step 10 of the build notebook, move the copy threshold from the 1st to the 5th percentile of the held-out distances and rerun copy_rate for the held-out digits, the positive control and the guided samples. Which numbers change, and which conclusions?",
                "Make a weaker positive control in Step 10, training images shifted by one pixel, and check whether nearest_neighbour_distances in pixel space still flags them. What feature space would?",
                "In the build notebook's Exercise 2, compute frechet_distance between the guided digits at w = 1 and held-out digits with 100 and with 300 samples on each side, and report both with the protocol stated.",
                "Write a one-page model card for the build's digit generator: intended use, data and licence, evaluation protocol and results (agreement, diversity, MMD², copy rate), limitations and prohibited uses.",
            ],
            "build_step": 10,
        },
    ],
    "references": [
        {"title": "Ho, Jain and Abbeel (2020), Denoising Diffusion Probabilistic Models", "url": "https://arxiv.org/abs/2006.11239"},
        {"title": "Song, Meng and Ermon (2020), Denoising Diffusion Implicit Models", "url": "https://arxiv.org/abs/2010.02502"},
        {"title": "Song and Ermon (2019), Generative Modeling by Estimating Gradients of the Data Distribution", "url": "https://arxiv.org/abs/1907.05600"},
        {"title": "Song et al. (2020), Score-Based Generative Modeling through Stochastic Differential Equations", "url": "https://arxiv.org/abs/2011.13456"},
        {"title": "Kingma and Welling (2013), Auto-Encoding Variational Bayes", "url": "https://arxiv.org/abs/1312.6114"},
        {"title": "Goodfellow et al. (2014), Generative Adversarial Networks", "url": "https://arxiv.org/abs/1406.2661"},
        {"title": "Rombach et al. (2021), High-Resolution Image Synthesis with Latent Diffusion Models", "url": "https://arxiv.org/abs/2112.10752"},
        {"title": "Ho and Salimans (2022), Classifier-Free Diffusion Guidance", "url": "https://arxiv.org/abs/2207.12598"},
        {"title": "Heusel et al. (2017), GANs Trained by a Two Time-Scale Update Rule (introduces FID)", "url": "https://arxiv.org/abs/1706.08500"},
    ],
    "capstone": {
        "title": "A diffusion model with an honest evaluation",
        "brief": "Train a small diffusion model from scratch on a public image dataset, compare samplers and guidance settings, check whether samples copy training images, and report quality, diversity and cost with a model card.",
        "deliverables": [
            "A documented dataset with its licence and a frozen train and held-out split",
            "A trained noise-prediction model with its schedule, hyperparameters, seeds and training curves",
            "Samples and sample-based metrics for DDPM and DDIM at several step counts and guidance weights, with the evaluation protocol stated",
            "A memorisation check (nearest training images for generated samples) and a model card covering intended use and risks",
        ],
        "rubric": [
            "Metrics are computed with a stated protocol and sample size, and compared only under the same protocol",
            "Sampler and guidance trade-offs are measured, not asserted",
            "Memorisation is tested against the training set, not assumed absent",
            "The model card states limits and prohibited uses",
        ],
    },
    "ethical_note": (
        "Generative models can produce convincing fake images of real people, reproduce copyrighted or private "
        "training images, and amplify stereotypes. Train only on data you may use, test for memorisation, label "
        "synthetic media, and do not generate likenesses of real people without their consent."
    ),
    "notebook_title": "Score matching and the forward diffusion process from scratch",
    "notebook_description": (
        "Works through the ideas behind diffusion on Gaussians and Gaussian mixtures, where every answer is exact: a "
        "likelihood that barely notices a model that is 99% noise, scores and Langevin dynamics, annealing over noise "
        "levels to recover the weights of separated modes, denoising score matching, the forward process step by step "
        "and in closed form, the ELBO of a linear-Gaussian model and MMD; the exercises add Tweedie's denoiser and the "
        "signal-to-noise ratio of a schedule."
    ),
    "notebook_authored": True,
    "from_scratch": {
        "title": "Build a denoising diffusion model",
        "summary": (
            "You build a denoising diffusion model with nothing but NumPy: a two-sample yardstick, the forward noising process and its closed form, the exact noise predictor of a Gaussian mixture, a time-conditioned network with a hand-written backward pass checked against central differences, Adam and the training loop, DDPM and DDIM samplers, classifier-free guidance on scikit-learn's 8×8 digits, and a memorisation check with a positive control."
            "\n\n"
            "Writing each piece yourself shows where diffusion models go wrong: a schedule that never reaches noise, a loss misread as a distance from perfection, a deterministic sampler that drifts, a guidance weight that buys adherence with diversity, a metric that cannot see copying. You need NumPy, backpropagation for a small network, Gaussian algebra, and the lessons on the forward process, the reverse process, DDIM and guidance."
        ),
        "notebook": {
            "path": "diffusion-generative-models/build_from_scratch.ipynb",
            "title": "Build it from scratch: a denoising diffusion model",
            "description": (
                "A guided NumPy notebook in ten steps with 20 functions to write, each checked against a hidden reference: "
                "MMD, the schedule and closed-form noising, an exact mixture denoiser, a time-conditioned MLP with a "
                "gradient-checked backward pass, Adam training, DDPM and DDIM sampling, classifier-free guidance on 8×8 "
                "digits and a memorisation check, ending with the digit generator retrained on two fresh seeds."
            ),
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Data and a yardstick: maximum mean discrepancy",
                "goal": "Load a ring of eight Gaussians and the 8×8 digits, and write the unbiased MMD estimate that every later step uses to compare generated samples with held-out data, calibrated before any model exists.",
                "you_write": ["mmd2_unbiased(X, Y, bandwidth)"],
                "check": "With bandwidth 0.2, real-versus-real values range from −0.00079 to 0.00052, while a fitted Gaussian scores 0.047 and real points from six of the eight modes 0.020; with the median-heuristic bandwidth of 2.12 the Gaussian scores only 0.0014.",
            },
            {
                "title": "The forward process: a variance schedule and its closed form",
                "goal": "Build a linear schedule and its cumulative products, sample x_t from x_0 in one step, and check that the schedule really ends in noise.",
                "you_write": [
                    "linear_betas(T, beta_1, beta_T)",
                    "alpha_bars_from_betas(betas)",
                    "q_sample(x0, t, noise, alpha_bars)",
                ],
                "check": "β from 10⁻⁴ to 0.02 leaves ᾱ_T = 4.04 × 10⁻⁵ over 1,000 steps but 0.364 over 100; endpoints scaled by 10 give 2.04 × 10⁻⁵, and the iterated chain matches the closed form to 3.3 × 10⁻¹⁶.",
            },
            {
                "title": "The ideal noise predictor of a Gaussian mixture",
                "goal": "Compute the exact noise predictor of the ring from its score, and use it to measure the lowest loss any network could reach.",
                "you_write": ["ideal_noise_predictor(x, t, alpha_bars, means, sigma)"],
                "check": "The ideal predictor's loss averaged over t is 0.217, not 0; it is 0.969 at t = 1, 0.580 at t = 20 and 0.0000 at t = 100.",
            },
            {
                "title": "A time embedding and an MLP noise predictor",
                "goal": "Tell the network which noise level it faces with a sinusoidal embedding, and write the forward pass of an MLP with SiLU hidden layers that keeps what the backward pass needs.",
                "you_write": ["time_embedding(t, dim, max_period=10000.0)", "mlp_forward(params, h)"],
                "check": "The ring network has 37,762 parameters, and the first sine of its 32-number embedding moves from 0.841 to 0.909 between t = 1 and t = 2.",
            },
            {
                "title": "Backpropagation by hand, checked numerically",
                "goal": "Write the backward pass of the MLP and a central-difference gradient, and use one to check the other.",
                "you_write": ["mlp_backward(params, cache, d_out)", "numerical_gradient(loss_fn, params, eps=1e-6)"],
                "check": "Every parameter's relative error is below 10⁻⁸ (the largest is 9.9 × 10⁻¹⁰); dropping one term of the SiLU derivative raises the hidden layers' errors to between 0.07 and 0.5.",
            },
            {
                "title": "Adam and the training loop",
                "goal": "Write Adam and the noise-prediction loss with its gradients, and train the ring model with a cosine learning-rate decay.",
                "you_write": [
                    "adam_step(params, grads, state, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8)",
                    "loss_and_grads(params, x0, t, noise, alpha_bars, cond=None)",
                ],
                "check": "3,000 Adam steps take about 5 s; on 20,000 fresh points the network's loss is 0.2202 against the ideal predictor's 0.2151, about 2.4% above the floor.",
            },
            {
                "title": "Ancestral sampling with DDPM",
                "goal": "Write the reverse step from the posterior q(x_(t−1) | x_t, x_0), validate the sampler with the ideal predictor, then sample from the trained network.",
                "you_write": ["ddpm_step(x_t, eps_hat, t, z, alpha_bars)"],
                "check": "With the ideal predictor 1,000 samples score an MMD² of 0.00003, inside the noise floor; the trained network scores 0.0027, against 0.047 for a fitted Gaussian, because some samples fall between the modes.",
            },
            {
                "title": "DDIM: fewer, deterministic steps",
                "goal": "Write the DDIM update and a timestep subsequence, confirm that η = 1 with consecutive steps is DDPM, and measure what fewer steps cost with the ideal predictor and the network.",
                "you_write": [
                    "timestep_subsequence(T, steps)",
                    "ddim_step(x_t, eps_hat, t, t_prev, z, alpha_bars, eta=0.0)",
                ],
                "check": "DDIM with η = 1 over 100 steps reproduces DDPM to 1.8 × 10⁻¹⁴; with the network and η = 0, MMD² is 0.0037 at 100 steps, 0.0065 at 20, 0.013 at 10 and 0.048 at 5.",
            },
            {
                "title": "Classifier-free guidance on the digits",
                "goal": "Train one label-conditioned network on the digits with labels dropped 10% of the time, sweep the guidance weight, and make deterministic sampling work on images.",
                "you_write": ["drop_labels(labels, u, p_drop, null_label)", "guided_noise(eps_cond, eps_uncond, w)"],
                "check": "Label agreement rises from 0.843 at w = 0 to 0.997 at w = 1 while within-class diversity falls from 4.00 to 3.38 (2.67 at w = 4); deterministic DDIM needs x̂_0 clipping, after which 20 steps reach 0.983 agreement.",
            },
            {
                "title": "Memorisation: are the samples copies?",
                "goal": "Compare every generated digit with its nearest training image, calibrate the threshold on held-out digits, and prove the check works with a positive control.",
                "you_write": ["nearest_neighbour_distances(A, B)", "copy_rate(samples, train, threshold)"],
                "check": "The copy threshold is 1.25, the 1st percentile of held-out distances; the positive control is flagged at a rate of 1.000 although its MMD² is −0.00066, and no generated digit is flagged.",
            },
        ],
        "outcome": (
            "A working diffusion model written from scratch and retrained on two fresh seeds. On the ring its DDPM samples "
            "score an MMD² of 0.0038 and 0.0073 against held-out data, against 0.047 for a fitted Gaussian. On the digits, "
            "guided at w = 1, DDPM with 100 steps reached label agreements of 0.993 and 1.000 and clipped DDIM with 20 steps "
            "0.973 and 0.977 in a fifth of the time, and no generated digit came closer to a training image than the copy "
            "threshold."
        ),
    },
}
