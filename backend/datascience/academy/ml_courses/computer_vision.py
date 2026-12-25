"""Course 51: Computer Vision and Deep Visual Learning.

See ``datascience.academy.ml_courses`` for the lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_CONV = '''import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def conv2d(x, k):
    """Valid cross-correlation, the operation deep-learning libraries call convolution."""
    return np.einsum("ijuv,uv->ij", sliding_window_view(x, k.shape), k)

rng = np.random.default_rng(0)
image = rng.random((8, 8))
sobel = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
out = conv2d(image, sobel)
loop = np.array([[np.sum(image[i:i + 3, j:j + 3] * sobel) for j in range(6)] for i in range(6)])
print("output shape:", out.shape, "| equals the explicit loop:", np.allclose(out, loop))

moved = conv2d(np.roll(image, 1, axis=1), sobel)        # the same image moved one pixel right
print("shifted input gives a shifted output:", np.allclose(moved[:, 1:], out[:, :-1]))

edge = np.zeros((4, 6))
edge[:, 3:] = 1.0                                       # dark left half, bright right half
print("cross-correlation with Sobel, first row:", conv2d(edge, sobel)[0])
print("true convolution (kernel flipped):      ", conv2d(edge, sobel[::-1, ::-1])[0])
for c_in, c_out in [(3, 64), (64, 128), (256, 256)]:
    print(f"3 x 3 layer, {c_in:>3} -> {c_out:>3} channels: {9 * c_in * c_out + c_out:>7,} parameters at any image size")
'''

_CODE_RF = '''import numpy as np

def receptive_field(layers):
    """Receptive field and jump after (kernel, stride) layers: r += (k - 1) * j, then j *= s."""
    r, j = 1, 1
    for k, s in layers:
        r, j = r + (k - 1) * j, j * s
    return r, j

stacks = {
    "two 3 x 3 convolutions": [(3, 1)] * 2,
    "three 3 x 3 convolutions": [(3, 1)] * 3,
    "the build network: conv 3, pool 2": [(3, 1), (2, 2)],
    "conv 3, pool 2, conv 3, pool 2, conv 3": [(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)],
}
for name, layers in stacks.items():
    r, j = receptive_field(layers)
    print(f"{name:<40} receptive field {r:>2} pixels, jump {j}")

# Ten stacked 3 x 3 averaging layers: how much each input pixel influences the centre output.
p = np.ones(1)
for _ in range(10):
    p = np.convolve(p, np.ones(3) / 3)             # 1-D averaging; the 3 x 3 average is its outer product
influence = np.outer(p, p)
centre = len(p) // 2
inner = influence[centre - 5:centre + 6, centre - 5:centre + 6].sum()
print(f"theoretical receptive field {len(p)} x {len(p)}; share of influence in the central 11 x 11: {inner:.3f}")
print("influence along the middle row, centre to edge, relative to the centre:", " ".join(f"{v:.4f}" for v in p[centre:] / p[centre]))
'''

_CODE_RESNET = '''import numpy as np

rng = np.random.default_rng(0)
n, depth = 64, 50
I = np.eye(n)
plain, residual = I, I
for layer in range(1, depth + 1):
    W = rng.normal(0.0, 1.0 / np.sqrt(n), size=(n, n))   # keeps a vector's length on average
    residual = (I + W / np.sqrt(depth)) @ residual       # residual block x -> x + F(x), with F small
    if layer <= 10:
        plain = W @ plain                                # plain layer x -> W x
    if layer in (1, 10, 50):
        for name, J in (("plain", plain), ("residual", residual)):
            if name == "plain" and layer > 10:
                continue                                 # beyond float64 precision for the plain stack
            s = np.linalg.svd(J, compute_uv=False)
            print(f"{layer:>2} layers, {name:<8}: largest singular value {s[0]:7.3g}, smallest {s[-1]:9.3g}, ratio {s[0] / s[-1]:9.3g}")
x = rng.normal(size=n)
print(f"length of a random input {np.linalg.norm(x):.2f}; after 10 plain layers {np.linalg.norm(plain @ x):.2f}; "
      f"after 50 residual blocks {np.linalg.norm(residual @ x):.2f}")
'''

_CODE_SCALING = '''def conv_cost(h, w, k, c_in, c_out, groups=1):
    """Weights and multiply-adds of a k x k convolution with an h x w output (biases ignored)."""
    weights = k * k * (c_in // groups) * c_out
    return weights, weights * h * w

for c in (32, 128, 512):
    standard = conv_cost(56, 56, 3, c, c)
    depthwise = conv_cost(56, 56, 3, c, c, groups=c)          # one 3 x 3 filter per channel
    pointwise = conv_cost(56, 56, 1, c, c)                    # 1 x 1 convolution mixes the channels
    separable = (depthwise[0] + pointwise[0], depthwise[1] + pointwise[1])
    print(f"C = {c:>3}: standard {standard[0]:>9,} weights {standard[1] / 1e6:7.1f} M multiply-adds | "
          f"separable {separable[0]:>7,} weights {separable[1] / 1e6:6.1f} M | ratio {separable[1] / standard[1]:.3f}, "
          f"1/C + 1/9 = {1 / c + 1 / 9:.3f}")

alpha, beta, gamma = 1.2, 1.1, 1.15        # depth, width and resolution bases reported for EfficientNet
print(f"alpha * beta^2 * gamma^2 = {alpha * beta ** 2 * gamma ** 2:.3f}")
for phi in range(4):
    d, w, r = alpha ** phi, beta ** phi, gamma ** phi
    print(f"phi = {phi}: depth x{d:.2f}, width x{w:.2f}, resolution x{r:.2f}, FLOPs x{d * w ** 2 * r ** 2:.2f}")
'''

_CODE_VIT = '''import numpy as np
from sklearn.datasets import load_digits

digit = load_digits().images[0] / 16.0                         # one 8 x 8 image
P = 4                                                          # patch size
patches = digit.reshape(8 // P, P, 8 // P, P).transpose(0, 2, 1, 3).reshape(-1, P * P)
print("patch tokens:", patches.shape)

rng = np.random.default_rng(0)
D = 8                                                          # embedding width
X = patches @ rng.normal(0, 1 / np.sqrt(P * P), size=(P * P, D))   # linear patch embedding
X = X + rng.normal(0, 0.02, size=X.shape)                      # plus a position embedding per token
Wq, Wk, Wv = (rng.normal(0, 1 / np.sqrt(D), size=(D, D)) for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(D)
A = np.exp(scores - scores.max(axis=1, keepdims=True))
A = A / A.sum(axis=1, keepdims=True)                           # softmax over the keys
print("attention weights, one row per query token:")
print(np.round(A, 3))
print("row sums:", A.sum(axis=1), "| output:", (A @ V).shape)

for size, p in [(224, 16), (224, 8), (384, 16)]:
    n = (size // p) ** 2
    print(f"{size} x {size} image, {p} x {p} patches: {n:>4} tokens, {n * n:>9,} attention scores per head and layer")
'''

_CODE_TRANSFER = '''from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.3, stratify=digits.target, random_state=0)
model = LogisticRegression(max_iter=5000).fit(X_train / 16.0, y_train)   # trained on pixels in [0, 1]

variants = {
    "same preprocessing (divide by 16)": X_test / 16.0,
    "divided by 255 instead": X_test / 255.0,
    "not scaled at all": X_test,
    "inverted, 1 - x/16": 1.0 - X_test / 16.0,
    "standardised with test-set statistics": (X_test - X_test.mean()) / X_test.std(),
}
for name, X in variants.items():
    print(f"{name:<40} accuracy {model.score(X, y_test):.3f}")
print("no error was raised for any of them")
'''

_CODE_DETECTION = '''import numpy as np

def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)

def average_precision(detections, truths, threshold):
    """All-point interpolated AP of one class. detections: (score, image, box); truths: {image: [boxes]}."""
    matched = {image: [False] * len(boxes) for image, boxes in truths.items()}
    hits = []
    for score, image, box in sorted(detections, key=lambda d: -d[0]):
        free = [(iou(box, t), j) for j, t in enumerate(truths[image]) if not matched[image][j]]
        best_iou, best = max(free, default=(0.0, -1))
        hits.append(best_iou >= threshold)
        if hits[-1]:
            matched[image][best] = True
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(hits) + 1)
    recall = tp / sum(len(boxes) for boxes in truths.values())
    envelope = np.maximum.accumulate(precision[::-1])[::-1]       # best precision at this recall or higher
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * envelope))

truths = {0: [(10, 10, 50, 50), (60, 60, 100, 100)], 1: [(20, 20, 70, 80)]}
detections = [(0.95, 0, (12, 12, 50, 52)), (0.90, 1, (25, 22, 70, 85)), (0.80, 0, (60, 58, 96, 100)),
              (0.60, 0, (10, 12, 48, 50)), (0.40, 1, (100, 100, 120, 120))]
for score, image, box in detections:
    print(f"score {score:.2f}: best IoU with a true box {max(iou(box, t) for t in truths[image]):.3f}")
for t in (0.5, 0.75, 0.9):
    print(f"AP at IoU {t}: {average_precision(detections, truths, t):.3f}")
thresholds = np.linspace(0.5, 0.95, 10)
print(f"mean AP over IoU 0.50, 0.55, ..., 0.95: {np.mean([average_precision(detections, truths, t) for t in thresholds]):.3f}")
'''

_CODE_NMS = '''import numpy as np

def iou_matrix(a, b):
    """Pairwise IoU of boxes (x1, y1, x2, y2): a (n, 4) and b (m, 4) give (n, m)."""
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area_a, area_b = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return w * h / (area_a[:, None] + area_b[None, :] - w * h)

def nms(boxes, scores, threshold):
    order, keep = list(np.argsort(-scores, kind="stable")), []
    while order:
        keep.append(int(order.pop(0)))
        order = [j for j in order if iou_matrix(boxes[[keep[-1]]], boxes[[j]])[0, 0] <= threshold]
    return keep

def soft_nms(boxes, scores, sigma=0.5):
    """Gaussian soft suppression: multiply overlapping scores by exp(-IoU^2 / sigma) instead of deleting."""
    scores, remaining = scores.astype(float).copy(), list(range(len(scores)))
    while remaining:
        best = max(remaining, key=lambda i: scores[i])
        remaining.remove(best)
        for j in remaining:
            scores[j] *= np.exp(-iou_matrix(boxes[[best]], boxes[[j]])[0, 0] ** 2 / sigma)
    return scores

boxes = np.array([[0, 0, 40, 80], [16, 0, 56, 80], [34, 2, 74, 82], [2, 1, 41, 79]], dtype=float)
scores = np.array([0.92, 0.88, 0.85, 0.60])      # three people side by side (0, 1, 2), a duplicate of person 0
print("IoU matrix:", np.round(iou_matrix(boxes, boxes), 3).tolist())
for t in (0.5, 0.3):
    print(f"greedy NMS at {t}: keeps {nms(boxes, scores, t)}")
print("soft-NMS scores:", np.round(soft_nms(boxes, scores), 3))
'''

_CODE_SEGMENTATION = '''import numpy as np

def conv_stride2(x, k):
    """A 2 x 2 kernel with stride 2 and no padding: (2n, 2n) -> (n, n)."""
    n = x.shape[0] // 2
    return np.einsum("iujv,uv->ij", x.reshape(n, 2, n, 2), k)

def transposed_conv_stride2(y, k):
    """Its transpose, (n, n) -> (2n, 2n): each value is spread over a 2 x 2 block, weighted by k."""
    n = y.shape[0]
    return np.einsum("ij,uv->iujv", y, k).reshape(2 * n, 2 * n)

rng = np.random.default_rng(0)
k, x, y = rng.normal(size=(2, 2)), rng.normal(size=(4, 4)), rng.normal(size=(2, 2))
print(f"<conv(x), y>  = {np.sum(conv_stride2(x, k) * y):.10f}")
print(f"<x, convT(y)> = {np.sum(x * transposed_conv_stride2(y, k)):.10f}")
print("a 2 x 2 map upsampled with a kernel of ones:")
print(transposed_conv_stride2(np.array([[1.0, 0.0], [0.0, 2.0]]), np.ones((2, 2))))

# Pixel confusion matrix of a road scene: rows are true classes, columns predicted (background, road, car)
cm = np.array([[9000, 150, 50], [200, 400, 0], [100, 0, 100]])
inter = np.diag(cm)
iou = inter / (cm.sum(axis=0) + cm.sum(axis=1) - inter)
dice = 2 * inter / (cm.sum(axis=0) + cm.sum(axis=1))
print(f"pixel accuracy {inter.sum() / cm.sum():.4f} | IoU per class {np.round(iou, 3)} | mIoU {iou.mean():.3f} | Dice {np.round(dice, 3)}")
everything_background = cm.sum(axis=1)[0] / cm.sum()
print(f"predicting background everywhere: pixel accuracy {everything_background:.4f}, mIoU {everything_background / 3:.3f}")
'''

_CODE_RETRIEVAL = '''import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

digits = load_digits()
X, y = digits.data / 16.0, digits.target
seen, unseen = y < 5, y >= 5                  # learn the embedding on digits 0-4, search among 5-9 only
pca = PCA(n_components=12, random_state=0).fit(X[seen])

def retrieval_scores(E, labels, k=1):
    """Recall@k and mean average precision, every item used once as a query against all the others."""
    E = E / np.linalg.norm(E, axis=1, keepdims=True)        # unit length: cosine similarity
    sims = E @ E.T
    np.fill_diagonal(sims, -np.inf)                         # a query may not retrieve itself
    order = np.argsort(-sims, axis=1, kind="stable")[:, :-1]
    relevant = labels[order] == labels[:, None]
    recall_k = relevant[:, :k].any(axis=1).mean()
    precision_at_rank = np.cumsum(relevant, axis=1) / np.arange(1, relevant.shape[1] + 1)
    mean_ap = ((precision_at_rank * relevant).sum(axis=1) / relevant.sum(axis=1)).mean()
    return recall_k, mean_ap

for name, E in [("raw pixels, 64 numbers", X[unseen]), ("PCA fitted on digits 0-4, 12", pca.transform(X[unseen]))]:
    r1, m = retrieval_scores(E, y[unseen])
    print(f"{name:<30} recall@1 {r1:.3f}   mAP {m:.3f}")
print(f"{int(unseen.sum())} queries, each against the other {int(unseen.sum()) - 1} images of digits 5-9")
'''

_CODE_SSL = '''import numpy as np

def nt_xent(z1, z2, tau):
    """SimCLR's loss: each of the 2N views must pick out its partner among the other 2N - 1 views."""
    z = np.concatenate([z1, z2])
    z = z / np.linalg.norm(z, axis=1, keepdims=True)         # cosine similarity
    logits = z @ z.T / tau
    np.fill_diagonal(logits, -np.inf)                        # a view is never its own positive
    n = len(z1)
    partner = np.concatenate([np.arange(n, 2 * n), np.arange(n)])
    m = logits.max(axis=1, keepdims=True)
    log_probs = logits - m - np.log(np.exp(logits - m).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(2 * n), partner].mean())   # softmax cross-entropy, label = partner

rng = np.random.default_rng(0)
images = rng.normal(size=(8, 16))                            # embeddings of 8 images in a batch
for noise in (0.1, 0.5, 2.0):                                # how far apart augmentation pushes two views
    z1 = images + noise * rng.normal(size=images.shape)
    z2 = images + noise * rng.normal(size=images.shape)
    print(f"view noise {noise}: loss with tau 0.1 = {nt_xent(z1, z2, 0.1):.3f}, with tau 0.5 = {nt_xent(z1, z2, 0.5):.3f}")
print(f"all similarities equal: loss = ln(2N - 1) = ln 15 = {np.log(15):.3f}")
'''

_CODE_ROBUST = '''import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.images / 16.0, digits.target, test_size=0.3, stratify=digits.target, random_state=0)
rows, cols = [0, 4, 4], [0, 0, 7]                  # the only three pixels that are blank in every image
print("marker pixels blank in every original image:", bool(np.all(digits.images[:, rows, cols] == 0)))
rng = np.random.default_rng(0)

def add_marker(images, labels, agree):
    """Light the marker when the digit is 5 or more, for a share `agree` of the images; otherwise the opposite."""
    out = images.copy()
    follows = rng.random(len(labels)) < agree
    out[:, rows, cols] = np.where(follows, labels >= 5, labels < 5)[:, None].astype(float)
    return out.reshape(len(out), -1)

marked = LogisticRegression(max_iter=5000).fit(add_marker(X_train, y_train, 0.95), y_train)
plain = LogisticRegression(max_iter=5000).fit(X_train.reshape(len(X_train), -1), y_train)
for name, agree in [("marker agrees 95%, as in training", 0.95), ("marker random", 0.5), ("marker reversed", 0.0)]:
    print(f"{name:<36} accuracy {marked.score(add_marker(X_test, y_test, agree), y_test):.3f}")
print(f"{'model trained without the marker':<36} accuracy {plain.score(X_test.reshape(len(X_test), -1), y_test):.3f}")
'''

SPEC = {
    "number": 51,
    "id": "computer-vision",
    "title": "Computer Vision and Deep Visual Learning",
    "level": "Advanced",
    "track": "Machine learning",
    "description": (
        "How machines learn to see: convolution and the feature hierarchies it builds, the architectures "
        "that made depth trainable, vision transformers, object detection, segmentation, retrieval and "
        "self-supervised representation learning. Every method is tied to the protocol that evaluates it "
        "and to the failures a benchmark score hides, such as preprocessing mismatches, leaked "
        "near-duplicates and models that classify the background instead of the object."
    ),
    "prerequisites": [
        "Linear algebra and calculus at the level of Mathematics for Data Science.",
        "NumPy array programming: indexing, broadcasting and reshaping image arrays.",
        "Training a neural network with backpropagation and gradient descent: Neural Networks from Scratch in the Course Library, or equivalent.",
        "Train, validation and test discipline from Feature Engineering.",
    ],
    "prerequisite_courses": [
        "mathematics-for-data-science",
        "numpy-fundamentals",
        "feature-engineering",
    ],
    "outcomes": [
        "Implement convolution, pooling and CNN output-size arithmetic, and explain the inductive biases they encode",
        "Compare residual networks, compound-scaled CNNs and vision transformers on accuracy, data needs and measured cost",
        "Evaluate detection and segmentation with IoU, non-maximum suppression, mean average precision and mIoU",
        "Use transfer and self-supervised learning when labels are scarce, and audit a model for spurious features",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────
        {
            "title": "Convolution",
            "definition": "Sliding a small kernel over an image and taking a weighted sum at every position, so the same weights detect the same local pattern wherever it appears: weight sharing and translation equivariance.",
            "application": "A k × k layer with C_in input and C_out output channels has k²·C_in·C_out weights whatever the image size, and its output side is ⌊(n + 2p − k)/s⌋ + 1 for input side n, padding p and stride s.",
            "pitfall": "Deep-learning libraries compute cross-correlation and call it convolution: the kernel is not flipped, which matters when porting hand-designed filters or comparing with signal-processing code.",
            "objectives": [
                "Compute a convolution's output by hand at one position, and predict a layer's output shape, parameter count and multiply-adds from its input size, kernel, padding and stride.",
                "Implement convolution as an explicit loop and as im2col followed by one matrix product, and verify that the two agree, as Step 2 of the build does.",
                "Demonstrate weight sharing and translation equivariance numerically, and explain why they suit images and why equivariance is not invariance.",
            ],
            "sections": [
                {
                    "title": "The operation, index by index",
                    "body": (
                        "A convolutional layer maps an input with C_in channels to an output with C_out channels. Each output channel f has its own kernel, a weight array w_f of shape C_in × k × k, and a bias b_f. For an input x padded with p zeros on every side and a stride s, the output at row i and column j is"
                        "\n\n"
                        "    out[f, i, j] = b_f + Σ_c Σ_u Σ_v x_pad[c, i·s + u, j·s + v] · w[f, c, u, v]"
                        "\n\n"
                        "where c runs over the input channels, and u and v over the kernel's rows and columns from 0 to k − 1. Each output value is a dot product between the kernel and the window of the input beneath it, summed over every input channel, so a filter on a colour image can respond to a change from red to green as well as to a change in brightness. Counting the window positions that fit along one side gives the output-size formula quoted under How it is used."
                        "\n\n"
                        "Real code processes batches, so the arrays have four axes, N × C × H × W, the layout used throughout the build notebook. Nothing in the formula couples different images of a batch: the same weights are applied to each image independently, and the batch axis only lets the hardware do many images at once."
                    ),
                },
                {
                    "title": "Why it suits images: sharing and equivariance",
                    "body": (
                        "Two assumptions are built into the operation. The first is locality: each output depends only on a k × k neighbourhood, which matches the fact that nearby pixels are strongly related and distant ones much less so. The second is stationarity: a pattern means the same thing wherever it appears, so the same weights are used at every position. Together they cut the number of parameters drastically. A 3 × 3 layer from 64 to 128 channels has 73,856 parameters at any image size, while a dense layer between two 32 × 32 feature maps of those widths would need about 8.6 billion weights."
                        "\n\n"
                        "Weight sharing also makes the layer translation equivariant: if the input moves by one pixel, the output moves by one pixel and is otherwise unchanged, apart from effects at the border. Equivariance is not invariance. A classifier needs an answer that does not change when the object moves, and that must come from later stages, such as pooling, global averaging or augmentation, that discard or ignore position. Step 8 of the build measures how much invariance one convolution and pooling stage really provides: under one-pixel shifts its accuracy falls from 0.96 to about 0.58."
                    ),
                },
                {
                    "title": "Computing it: loops, im2col and the cost",
                    "body": (
                        "The definition translates into nested loops over images, output channels, output rows, output columns and the kernel, plus a sum over input channels. That is correct and slow. Fast implementations rearrange the same arithmetic. im2col copies every C_in × k × k window into one row of a matrix with N·H_out·W_out rows and C_in·k² columns, and flattening the kernels into a C_out × C_in·k² matrix turns the whole layer into a single matrix product, which optimised linear-algebra libraries run close to the hardware's peak speed:"
                        "\n\n"
                        "    out_matrix = cols · W_matᵀ + b,   cols: (N·H_out·W_out) × (C_in·k²),   W_mat: C_out × (C_in·k²)"
                        "\n\n"
                        "The arithmetic is the same either way, H_out·W_out·C_out·C_in·k² multiply-adds per image. What changes is memory and time. Each input pixel is copied into up to k² rows, so for 3 × 3 kernels the matrix is about nine times the size of the input; in exchange, Step 2 of the build measures the im2col version at hundreds of times the speed of the loop. Libraries implement several convolution algorithms and choose among them by layer shape and hardware, which is one reason measured speed does not simply follow the count of multiply-adds."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one output value and one layer's cost",
                "body": (
                    "Take a 3 × 3 window of a digit whose left column is blank, whose middle column is partly inked and whose right column is fully inked: rows (0, 0.5, 1), (0, 0.75, 1) and (0, 0.5, 1). The Sobel kernel with rows (−1, 0, 1), (−2, 0, 2) and (−1, 0, 1) weights the left column by −1, −2 and −1, the right column by 1, 2 and 1, and ignores the middle column, so the output is 1 + 2 + 1 = 4: a strong response to brightness that increases from left to right. A true convolution flips the kernel and gives −4 for the same window."
                    "\n\n"
                    "Now a whole layer. An RGB image of 32 × 32 pixels passes through 16 filters of size 3 × 3 with stride 2 and padding 1. The output side is ⌊(32 + 2 − 3)/2⌋ + 1 = 16, so the output is 16 × 16 × 16. The layer has 3·3·3·16 + 16 = 448 parameters and computes 16·16·16·27 = 110,592 multiply-adds per image; with stride 1 the output would be 32 × 32 and the cost four times higher, 442,368. A dense layer from the 3,072 input values to the 4,096 output values would need 12,582,912 weights, about 28,000 times as many as the convolution, and it would have to learn the same edge detector separately at every position."
                ),
            },
            "code": {
                "title": "Convolution as a sliding dot product, and what sharing buys",
                "source": _CODE_CONV,
                "explanation": (
                    "The vectorised conv2d agrees with an explicit loop on an 8 × 8 image and returns a 6 × 6 output. Moving the image one pixel to the right moves the output one pixel to the right, so the equivariance check prints True. On a step from dark to bright, the Sobel kernel gives [0, 4, 4, 0] along the first row and the flipped kernel, a true convolution, gives [0, −4, −4, 0]. The parameter counts, 1,792 for 3 to 64 channels, 73,856 for 64 to 128 and 590,080 for 256 to 256, do not depend on the image size."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, run conv_forward_naive and conv_forward with stride 2 and padding 1 on an input of 7 × 6 pixels and a 3 × 3 kernel. Predict the output shape with ⌊(n + 2p − k)/s⌋ + 1 before running them.",
                "With conv2d from section 2 of the lab notebook, show that the Sobel kernel and its transpose respond to vertical and horizontal edges of a digit, then flip the kernel and describe how the responses change.",
                "Compute the parameters and multiply-adds of a 5 × 5 convolution from 3 to 32 channels on a 64 × 64 image with stride 1 and padding 2, and compare them with a dense layer that produces an output of the same size.",
                "Write a test that the convolution of an image shifted by one pixel equals the shifted convolution except in the border column, and use it to check conv_forward from the build.",
            ],
            "build_step": 2,
        },
        # ── 2 ────────────────────────────────────────────────────────────────
        {
            "title": "Receptive fields and feature hierarchies",
            "definition": "The input region that can influence one unit, which grows as layers and pooling stack, so early units respond to edges and colour, middle ones to textures and parts, and deep ones to whole objects.",
            "application": "Max or average pooling and strided convolutions widen the receptive field cheaply and add tolerance to small shifts; early features transfer across tasks because they are generic.",
            "pitfall": "Equating the theoretical receptive field with the effective one: influence decays towards its border, so a unit may ignore context that the arithmetic says it can see.",
            "objectives": [
                "Compute the receptive field and the jump of a unit after any stack of convolutions and pooling layers with r ← r + (k − 1)·j and j ← j·s.",
                "Explain why two stacked 3 × 3 convolutions see as far as one 5 × 5 convolution with fewer weights and an extra nonlinearity, and how downsampling speeds up the growth.",
                "Measure how unevenly influence is spread over a receptive field, and relate it to the 4 × 4 receptive field of the pooled units in Step 4 of the build.",
            ],
            "sections": [
                {
                    "title": "Computing a receptive field",
                    "body": (
                        "Track two numbers through the network, starting at the input with r = 1 and j = 1. The receptive field r is the side of the input square that can influence one unit; the jump j is the distance, in input pixels, between neighbouring units of the current layer. A layer with kernel k and stride s updates them as"
                        "\n\n"
                        "    r ← r + (k − 1)·j,   then   j ← j·s"
                        "\n\n"
                        "The first rule says that a window of k units spans k − 1 extra steps of size j in the input; the second, that a stride of s spaces the next layer's units s times further apart. A pooling layer counts as a layer with its own window and stride. For the build network, the 3 × 3 convolution gives r = 3, and the 2 × 2 pooling with stride 2 gives r = 3 + 1·1 = 4 and j = 2: each pooled unit depends on a 4 × 4 patch of the digit, and neighbouring pooled units start two pixels apart."
                        "\n\n"
                        "Padding does not change r. It decides how many units sit near the border, where part of their window covers zeros instead of image."
                    ),
                },
                {
                    "title": "Depth, kernel size and downsampling",
                    "body": (
                        "Stacking small kernels is cheaper than one large kernel with the same reach. Two 3 × 3 layers have a receptive field of 5, like one 5 × 5 layer, but with C channels in and out they need 2·9·C² = 18C² weights instead of 25C², and they insert an extra nonlinearity between them; three 3 × 3 layers reach 7 for 27C² weights instead of 49C². This is why so many CNNs are built mainly from 3 × 3 convolutions."
                        "\n\n"
                        "Without downsampling, each 3 × 3 layer adds only 2 pixels to the receptive field, so covering a 224-pixel image would take more than a hundred layers. Strided convolutions and pooling multiply the jump, after which every 3 × 3 layer adds 2j pixels instead of 2. In the code below, conv 3, pool 2, conv 3, pool 2, conv 3 reaches 18 pixels with only three convolutions, because the last one works at a jump of 4. Downsampling also makes later layers cheaper, since they process fewer positions, which is why networks commonly double the number of channels each time they halve the resolution and keep the cost per layer roughly constant."
                    ),
                },
                {
                    "title": "What the hierarchy learns",
                    "body": (
                        "Because receptive fields grow with depth, layers at different depths can represent patterns of different sizes. First-layer units see a few pixels and learn local detectors: Step 8 of the build plots its eight 3 × 3 filters, and several are edge detectors, such as one that responds where ink is followed by blank paper on the right. Units a few layers deeper combine edges into corners, curves and textures; deeper still, units respond to parts and whole objects, because their receptive fields cover them and their inputs already encode the parts."
                        "\n\n"
                        "Two practical consequences follow. Early features are generic, so they transfer well between tasks, while late features are specific to the training classes; transfer learning exploits exactly this. And the receptive field of the final units must cover the evidence the task needs. A network whose deepest units see only 18 pixels of a 224-pixel image cannot relate one side of a large object to the other until a global pooling layer, a dense layer or attention combines positions, however many channels it has. Comparing the receptive field with the size of the objects of interest is a cheap sanity check on any architecture."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: tracing the receptive field through a small network",
                "body": (
                    "Take a classifier for 32 × 32 images built from seven layers: two 3 × 3 convolutions, a 2 × 2 pooling, two more 3 × 3 convolutions, another 2 × 2 pooling and a final 3 × 3 convolution, every convolution with stride 1 and every pooling with stride 2. Start with r = 1 and j = 1 and apply r ← r + (k − 1)·j, then j ← j·s, layer by layer:"
                    "\n\n"
                    "1. First convolution: r = 3, j = 1."
                    "\n"
                    "2. Second convolution: r = 5, j = 1."
                    "\n"
                    "3. First pooling: r = 6, j = 2."
                    "\n"
                    "4. Third convolution: r = 10, j = 2."
                    "\n"
                    "5. Fourth convolution: r = 14, j = 2."
                    "\n"
                    "6. Second pooling: r = 16, j = 4."
                    "\n"
                    "7. Fifth convolution: r = 24, j = 4."
                    "\n\n"
                    "Each unit of the last layer can be influenced by a 24 × 24 patch, three quarters of the image's side, and neighbouring units start 4 pixels apart. The two convolutions after the first pooling add 4 pixels each, twice as much as the two before it, and the last convolution adds 8. An object 6 pixels across fits inside one unit's view from the first pooling on, but an object 30 pixels across never does, so the network needs a global pooling or a dense layer at the end to combine evidence from all over it."
                ),
            },
            "code": {
                "title": "Receptive fields by recursion, and how influence is spread inside one",
                "source": _CODE_RF,
                "explanation": (
                    "Two and three 3 × 3 convolutions reach 5 and 7 pixels, the build network's conv 3 and pool 2 reach 4 with a jump of 2, and conv 3, pool 2, conv 3, pool 2, conv 3 reaches 18 with a jump of 4. The second part stacks ten 3 × 3 averaging layers. The theoretical receptive field is 21 × 21, yet 0.941 of the influence lies in the central 11 × 11, and along the middle row the influence falls from 1 at the centre to 0.1622 five pixels out and 0.0001 at the edge."
                ),
            },
            "practice": [
                "Use receptive_field from Exercise 1 of the lab notebook to compute the receptive field of a stem made of a 7 × 7 convolution with stride 2 and a 3 × 3 pooling with stride 2, then of two further 3 × 3 convolutions.",
                "In Step 4 of the build notebook, send a gradient of 1 back from one pooled unit through maxpool_backward, relu_backward and conv_backward, and record which input pixels receive a non-zero gradient. Repeat for several random inputs and explain why one input lights up only a 3 × 3 patch of the 4 × 4 receptive field.",
                "Design a stack of 3 × 3 convolutions and 2 × 2 poolings whose final units see at least 64 × 64 pixels with as few layers as possible, and count its weights with 32 channels throughout.",
                "Repeat the averaging experiment of the code with 20 layers instead of 10, and report how the share of influence in the central half of the receptive field changes.",
            ],
            "build_step": 4,
        },
        # ── 3 ────────────────────────────────────────────────────────────────
        {
            "title": "Residual networks",
            "definition": "Blocks that learn a correction F(x) added to an identity shortcut, y = x + F(x), so gradients flow through very deep stacks and an unneeded block can default to doing nothing.",
            "application": "Skip connections made 50- to 150-layer networks trainable; bottleneck blocks (1 × 1, 3 × 3, 1 × 1) and batch normalisation keep their cost manageable, and they remain the default backbone.",
            "pitfall": "Attributing the gains to depth alone: without shortcuts, deeper plain networks reach higher training error, a degradation problem that is not overfitting.",
            "objectives": [
                "Derive the gradient through a residual block, ∂L/∂x = ∂L/∂y·(I + ∂F/∂x), and explain why a stack of such blocks keeps a direct path from the loss to every layer.",
                "Explain why He initialisation keeps a ReLU network's signal at a constant scale, as Step 1 of the build shows, and why initialisation and normalisation alone did not make very deep plain networks trainable.",
                "Count the weights of basic and bottleneck blocks, and decide when a shortcut needs a projection.",
            ],
            "sections": [
                {
                    "title": "The gradient through a shortcut",
                    "body": (
                        "Write a residual block as y = x + F(x), where the branch F is a few layers, typically two or three convolutions with normalisation and ReLU. By the chain rule, the block's Jacobian is the identity plus the branch's Jacobian:"
                        "\n\n"
                        "    ∂L/∂x = ∂L/∂y · (I + ∂F/∂x)"
                        "\n\n"
                        "Stack blocks that apply nothing after the addition, x_(l+1) = x_l + F_l(x_l). Unrolling the recursion gives x_L = x_l + Σ_(i=l..L−1) F_i(x_i), so the gradient that reaches block l contains ∂L/∂x_L itself, unchanged, plus corrections that pass through the branches. In a plain network the same gradient is a product of one Jacobian per layer, and a product of many random matrices tends to be badly conditioned even when each factor preserves lengths on average: it stretches a few directions and all but annihilates the others. The code below measures it. After 10 random plain layers the ratio of the largest to the smallest singular value is 2.69e12; after 50 residual blocks with small branches it is 19.2."
                        "\n\n"
                        "The shortcut also gives every block an easy default. If a block is not needed, the optimiser only has to drive F towards zero, which is much easier than making a stack of nonlinear layers reproduce the identity."
                    ),
                },
                {
                    "title": "Initialisation and normalisation",
                    "body": (
                        "Before shortcuts can help, the signal has to reach the end of the network at a sensible scale. For a unit z = Σ w_i·a_i with fan-in n, independent weights of variance σ² and inputs from a ReLU layer, Var(z) = n·σ²·E[a²], and the ReLU keeps half of a symmetric z's second moment, so each layer multiplies the second moment by n·σ²/2. He initialisation sets σ² = 2/n to make that factor exactly 1. Step 1 of the build shows what the factor does over 20 layers of width 256: with He weights the RMS of the activations stays near 1, with half the variance it falls to 0.000737, and with a fixed σ = 0.01 to 8.9e-20."
                        "\n\n"
                        "Batch normalisation attacks the same problem during training. It standardises each channel over the batch and then applies a learned scale and shift, so every layer receives inputs of a controlled scale whatever happens upstream. Residual networks use both, with normalisation inside each branch. Neither removes the optimisation difficulty of very deep plain stacks described under Common mistake; the shortcut does, by changing what the optimiser has to find rather than only how the signal is scaled."
                    ),
                },
                {
                    "title": "Blocks, shapes and cost",
                    "body": (
                        "A basic block has two 3 × 3 convolutions with the same number of channels. A bottleneck block first reduces the channels with a 1 × 1 convolution, applies the 3 × 3 convolution to the thinner representation and expands back with another 1 × 1 convolution, by a factor of 4 in the original design. The bottleneck makes deep networks affordable, because the expensive 3 × 3 convolution works on a quarter of the channels."
                        "\n\n"
                        "The addition x + F(x) needs both terms to have the same shape. Inside a stage they do, and the shortcut is a plain identity with no parameters. At the start of a new stage, where the network halves the resolution with a stride of 2 and usually doubles the channels, the shortcut must change shape as well. The usual choice is a projection, a 1 × 1 convolution with stride 2. The alternative keeps the identity, subsamples it and pads the extra channels with zeros, which adds no parameters."
                        "\n\n"
                        "In the original design the block's final ReLU comes after the addition, so the unchanged gradient path of the first section holds only approximately; later variants keep every nonlinearity inside the branch to make the shortcut a pure identity. The deeper networks of the original paper, with 50, 101 and 152 layers, are built from bottleneck blocks."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what a bottleneck saves",
                "body": (
                    "Compare two blocks that both map 256 channels to 256 channels on a 56 × 56 feature map. A basic block's two 3 × 3 convolutions need 2·9·256·256 = 1,179,648 weights. A bottleneck block reduces to 64 channels with a 1 × 1 convolution (256·64 = 16,384 weights), applies a 3 × 3 convolution at 64 channels (9·64·64 = 36,864) and expands back with another 1 × 1 convolution (16,384), 69,632 weights in all: 16.9 times fewer. Every weight is used once per output position, so the multiply-adds scale the same way, 3,699,376,128 against 218,365,952 per image at 56 × 56, about 3.7 billion against 0.22 billion."
                    "\n\n"
                    "The identity shortcut adds nothing to either count. Where the next stage halves the resolution and doubles the width to 512 channels, a projection shortcut, a 1 × 1 convolution with stride 2, adds 256·512 = 131,072 weights and 102,760,448 multiply-adds at the new 28 × 28 resolution. For the same budget a network can therefore stack many more bottleneck blocks than basic ones, which is how the residual networks with 50 to 152 layers were built."
                ),
            },
            "code": {
                "title": "Why products of many layers are hard to train through, and what a shortcut changes",
                "source": _CODE_RESNET,
                "explanation": (
                    "Even one random 64 × 64 layer stretches some directions 205 times more than others. After 10 plain layers the ratio of the largest to the smallest singular value is 2.69e12, so a gradient sent backwards is amplified in a few directions and all but erased in the rest; 50 plain layers would exceed float64 precision. Residual blocks with small branches stay close to the identity, with ratios of 1.48 after one block, 3.29 after 10 and 19.2 after 50. A random input of length 7.92 has length 9.13 after 10 plain layers and 12.52 after 50 residual blocks."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, rerun the depth experiment with σ = √(3/256). Predict the RMS after 20 layers from the factor n·σ²/2 per layer before running it.",
                "Add a residual connection to the same experiment, a ← a + relu(a·W) with He weights scaled by 0.1, and compare the RMS after 20 layers with the plain stack.",
                "Count the weights of a stage of three bottleneck blocks at 256 channels with 64-channel bottlenecks, including a projection shortcut from 128 channels at the start of the stage.",
                "Using the Jacobian I + ∂F/∂x, explain what happens to a block whose branch has been driven to zero, and why that makes adding blocks less risky than adding plain layers.",
            ],
            "build_step": 1,
        },
        # ── 4 ────────────────────────────────────────────────────────────────
        {
            "title": "Efficient architecture scaling",
            "definition": "Growing a network's depth, width and input resolution together under a compute budget, as compound scaling does, rather than enlarging one dimension until accuracy saturates.",
            "application": "Compound scaling and depthwise-separable convolutions give good accuracy per operation for deployment; report parameters, FLOPs and latency measured on the target device together.",
            "pitfall": "Treating FLOPs as latency: depthwise and memory-bound operations can run slower on a given accelerator than their FLOP count predicts, so measure on the hardware that will serve the model.",
            "objectives": [
                "Count the weights and multiply-adds of standard, depthwise and pointwise convolutions, and derive the cost ratio 1/C_out + 1/k² of a depthwise-separable layer.",
                "Explain compound scaling: how FLOPs grow with depth, width and resolution, and why growing all three together beats enlarging one.",
                "Report parameters, multiply-adds and measured latency together, and explain with the im2col measurement of Step 2 of the build why equal arithmetic can run at very different speeds.",
            ],
            "sections": [
                {
                    "title": "Counting the cost of a layer",
                    "body": (
                        "Three numbers describe a layer's cost. Parameters, k²·C_in·C_out weights plus C_out biases for a convolution, decide the memory needed to store the model. Multiply-adds per image, H_out·W_out·k²·C_in·C_out, decide the arithmetic; many papers report FLOPs instead, and conventions differ, since one multiply-add counts as one or as two floating-point operations, so check which is meant before comparing. The third number, measured latency, is the subject of the last section."
                        "\n\n"
                        "The first two can disagree sharply. Step 6 of the build tabulates its own network: the convolution holds 80 of the 1,370 parameters, 6%, but does 4,608 of the 5,888 multiply-adds per image, 78%, because its 72 weights are reused at all 64 positions. The dense layer is the opposite, with 1,290 parameters that are each used once per image. The same pattern holds at scale: convolutions dominate the compute, while dense layers, where they remain, can dominate the parameter count. Shrinking a model to fit on a phone and speeding it up on a server are therefore different problems."
                    ),
                },
                {
                    "title": "Depthwise-separable convolutions",
                    "body": (
                        "A standard convolution filters space and mixes channels in one step. A depthwise-separable convolution splits the two jobs. A depthwise convolution applies one k × k filter to each input channel separately, k²·C weights for C channels; a pointwise convolution, which is a 1 × 1 convolution, then mixes the channels with C·C_out weights. Relative to a standard layer the cost is"
                        "\n\n"
                        "    (k²·C + C·C_out) / (k²·C·C_out) = 1/C_out + 1/k²"
                        "\n\n"
                        "so for 3 × 3 kernels and many channels it approaches 1/9. With 128 channels at a resolution of 56 × 56, the multiply-adds fall from 462.4 million to 55.0 million, a ratio of 0.119."
                        "\n\n"
                        "The saving is not free. The depthwise step cannot combine information across channels and the pointwise step cannot look at neighbours, so a separable layer is less expressive than a standard one of the same width, and architectures built from it compensate with more channels or more layers. EfficientNet's baseline network is built from blocks that combine depthwise and pointwise convolutions in this way, chosen by an architecture search for accuracy per operation."
                    ),
                },
                {
                    "title": "Compound scaling",
                    "body": (
                        "Once a good small network exists, the question is how to spend more compute on it. Deeper networks capture more complex features, wider ones finer distinctions, and higher resolution smaller details, but each dimension alone saturates: enlarging it again and again yields less and less. The cost also grows differently along each. FLOPs are proportional to the depth, to the square of the width, because a convolution's cost is proportional to C_in·C_out, and to the square of the resolution, because the number of positions is H·W:"
                        "\n\n"
                        "    FLOPs ∝ d · w² · r²"
                        "\n\n"
                        "Compound scaling grows all three together with one coefficient φ: the depth by α^φ, the width by β^φ and the resolution by γ^φ, with α·β²·γ² ≈ 2 so that each unit of φ roughly doubles the FLOPs. For EfficientNet the bases were found by a small grid search on the baseline network, α = 1.2, β = 1.1 and γ = 1.15, which gives α·β²·γ² = 1.92. The reasoning behind the balance is that a larger image needs more layers to grow the receptive field across it and more channels to capture the finer patterns it contains."
                    ),
                },
                {
                    "title": "Measuring speed honestly",
                    "body": (
                        "Time depends on how much data each operation moves through memory, how well it maps onto the hardware's parallel units and how much fixed overhead each layer carries, none of which a FLOP count sees. Step 2 of the build shows the extreme case: the loop and the im2col convolution do exactly the same multiply-adds, and on a laptop the loops took about 75 to 100 milliseconds for 64 digits against about 0.2 milliseconds for im2col. A speed measurement that others can rely on follows a protocol:"
                        "\n\n"
                        "1. Run on the hardware, software versions and batch size that will serve the model."
                        "\n"
                        "2. Warm up first, then time many repetitions and report the median with a spread, not the best run."
                        "\n"
                        "3. Measure end to end, including preprocessing and data transfer, as well as the model alone."
                        "\n"
                        "4. Report parameters, multiply-adds, peak memory and latency together, with the hardware stated."
                        "\n\n"
                        "Throughput, images per second at a large batch, and latency, the time to answer one request, are different targets and can rank two models differently. Decide which one the application needs before comparing architectures."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: four ways to double the compute",
                "body": (
                    "Start from a network that runs at 224 × 224 pixels, and suppose the budget allows twice its FLOPs. Since FLOPs ∝ d·w²·r², there are several ways to spend it:"
                    "\n\n"
                    "- Depth alone: twice as many layers, d = 2."
                    "\n"
                    "- Width alone: every layer √2 ≈ 1.414 times as wide, because FLOPs grow with the square of the width."
                    "\n"
                    "- Resolution alone: images √2 times larger, 224·1.414 ≈ 317 pixels on a side."
                    "\n"
                    "- Compound scaling with φ = 1: depth × 1.2, width × 1.1 and resolution × 1.15, about 258 pixels, which multiplies the FLOPs by 1.2·1.1²·1.15² = 1.92."
                    "\n\n"
                    "The first three put the whole budget into one dimension and run into its diminishing returns; the compound step grows each dimension by 10 to 20%. The parameter count tells yet another story. Depth and width add weights, in proportion to d·w² for a network of uniform layers, but resolution adds none: the network at 317 pixels has exactly the parameters of the one at 224 and does twice the arithmetic. A model's size on disk therefore says little about its speed, which is why the build notebook's table in Step 6 lists parameters and multiply-adds separately: its convolution holds 6% of the parameters and does 78% of the arithmetic."
                ),
            },
            "code": {
                "title": "The cost of standard and separable convolutions, and of compound scaling",
                "source": _CODE_SCALING,
                "explanation": (
                    "At a 56 × 56 output, a standard 3 × 3 layer with 128 channels needs 147,456 weights and 462.4 million multiply-adds, while the depthwise-separable version needs 17,536 weights and 55.0 million, a ratio of 0.119, exactly 1/C + 1/9. The ratio approaches 1/9 as the channels grow: 0.142 at 32 channels and 0.113 at 512. With EfficientNet's bases, α·β²·γ² = 1.920, and φ = 1, 2 and 3 multiply the FLOPs by 1.92, 3.69 and 7.08."
                ),
            },
            "practice": [
                "Extend the table in Step 6 of the build notebook with a column for memory: the number of activations each layer must keep for the backward pass, per image.",
                "Use conv_param_count from Exercise 2 of the lab notebook to compare a 5 × 5 convolution from 64 to 64 channels with two stacked 3 × 3 convolutions and with a depthwise-separable 5 × 5 layer of the same widths.",
                "Time conv_forward from Step 2 of the build on batches of 1, 16 and 256 digits, report the median of 20 runs for each, and explain why the time per image falls as the batch grows.",
                "For a network at 224 pixels, compute the compound-scaling multipliers for φ = 2, and the resolution you would need to reach the same FLOPs by scaling the resolution alone.",
            ],
            "build_step": 6,
        },
        # ── 5 ────────────────────────────────────────────────────────────────
        {
            "title": "Vision transformers",
            "definition": "Cutting an image into fixed-size patches, embedding each patch as a token with a position embedding, and processing the sequence with self-attention, so any region can attend to any other from the first layer.",
            "application": "With large-scale pretraining or strong augmentation they match or beat CNNs and scale smoothly; hierarchical variants with shifted windows restore locality for detection and segmentation.",
            "pitfall": "Training one from scratch on a small dataset: without convolution's built-in locality it overfits, so start from pretrained weights or use a CNN.",
            "objectives": [
                "Turn an image into patch tokens with im2col using kernel = stride = patch size, and compute the number of tokens and the embedding's parameters for any image and patch size.",
                "Write single-head self-attention, softmax(Q·Kᵀ/√d)·V, explain the √d scaling, and compute how its cost grows with the number of patches.",
                "Explain which inductive biases of a CNN a vision transformer lacks, and what that implies for training on a dataset the size of the build notebook's digits.",
            ],
            "sections": [
                {
                    "title": "From pixels to tokens",
                    "body": (
                        "A transformer processes a sequence of vectors, so an image must first become one. A vision transformer cuts an H × W × C image into non-overlapping P × P patches, N = H·W/P² of them, flattens each patch into P²·C numbers and maps it with one shared linear layer to a vector of width D, the patch embedding. Cutting and embedding together are exactly a convolution with kernel size P, stride P and D output channels. In the build notebook's terms, im2col with k = stride = 4 on an 8 × 8 digit returns four rows of 16 pixels: the tokens before embedding."
                        "\n\n"
                        "Two more ingredients complete the input. A learned position embedding is added to every token, because attention by itself ignores order: without it, shuffling the patches would only shuffle the outputs. And a learned class token is placed in front of the sequence; after the last layer, its vector alone feeds the classification head. A 224 × 224 image with 16 × 16 patches thus becomes 196 patch tokens plus the class token, and every layer keeps that sequence length."
                    ),
                },
                {
                    "title": "Self-attention, step by step",
                    "body": (
                        "Each layer lets every token gather information from every other. Stack the N tokens as the rows of a matrix X of shape N × D. Three learned matrices produce queries, keys and values, and the attention weights compare every query with every key:"
                        "\n\n"
                        "    Q = X·W_Q,   K = X·W_K,   V = X·W_V,   A = softmax(Q·Kᵀ / √d),   output = A·V"
                        "\n\n"
                        "Row i of A holds the weights with which token i averages the values of all the tokens; each row is a softmax, so its entries are positive and sum to 1. The division by √d, where d is the width of the queries and keys, keeps the scores at a sensible scale: if the entries of a query and a key are independent with mean 0 and variance 1, their dot product has variance d, and without the scaling the softmax would saturate as d grows."
                        "\n\n"
                        "Multi-head attention runs several such maps in parallel with smaller d and concatenates the results. A transformer layer wraps attention and a two-layer MLP in residual connections with layer normalisation, the same shortcut idea as in residual networks. Nothing in this computation knows that two patches are neighbours: any patch can attend to any other from the first layer, and locality must be learned."
                    ),
                },
                {
                    "title": "Cost, data and inductive bias",
                    "body": (
                        "Attention compares every token with every other, so its cost grows with N², and N = H·W/P² grows with the square of the image side. Halving the patch size quadruples the number of tokens and multiplies the attention scores by about 16; doubling the resolution does the same. This is why vision transformers for classification use patches of 14 or 16 pixels, and why hierarchical variants restrict attention to local windows for dense tasks on large images."
                        "\n\n"
                        "A CNN builds in locality and translation equivariance; a vision transformer has to learn them from data. In the original study, vision transformers trained on ImageNet alone without strong regularisation fell a few percentage points short of ResNets of comparable size, while those pretrained on much larger datasets matched or beat the best CNNs of the time at a lower pretraining cost. The lack of built-in assumptions is a handicap with little data and an advantage with a lot. For a dataset the size of the build notebook's, 1,149 training images, a CNN with 1,370 parameters is the right tool; for a transformer, start from pretrained weights."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: tokens and attention for a 224 × 224 image",
                "body": (
                    "Take an RGB image of 224 × 224 pixels and patches of 16 × 16. There are (224/16)² = 196 patches, each flattened to 16·16·3 = 768 numbers. With an embedding width D = 768, as in the base-sized model of the original paper, the patch embedding has 768·768 + 768 = 590,592 parameters, exactly those of a convolution with 768 filters of size 16 × 16 × 3 and stride 16. With the class token the sequence has 197 tokens, and the learned position embeddings add 197·768 = 151,296 parameters."
                    "\n\n"
                    "Each attention head in each layer computes a 197 × 197 matrix of scores, 38,809 numbers. With 8 × 8 patches the same image gives 784 patches and 785 tokens, and the matrix grows to 616,225 scores, 15.9 times as many, while each token now describes a patch with a quarter of the pixels. Halving the patch size therefore buys finer spatial detail at about sixteen times the attention cost. That trade-off is behind patch sizes of 14 or 16 pixels for classification and behind windowed attention for detection and segmentation, where fine detail matters and images are larger."
                ),
            },
            "code": {
                "title": "Patch tokens and one head of self-attention on a digit",
                "source": _CODE_VIT,
                "explanation": (
                    "The 8 × 8 digit becomes 4 patch tokens of 16 pixels, the same rows that im2col with k = stride = 4 produces in Step 2 of the build. With random weights each attention row is a probability distribution, with weights between 0.206 and 0.332, and every row sums to 1. The last lines show the quadratic cost: 196 tokens give 38,416 scores per head and layer, 8 × 8 patches give 784 tokens and 614,656 scores, and a 384-pixel image with 16 × 16 patches gives 576 tokens and 331,776 scores."
                ),
            },
            "practice": [
                "In Step 2 of the build notebook, call im2col on one digit with k = 2, stride 2 and no padding. How many tokens does it produce, and how many attention scores would one head compute per layer?",
                "Extend the code to two heads of width 4, concatenate their outputs, and check that each head's attention rows still sum to 1.",
                "Remove the position embedding from the code, shuffle the four patch tokens and show that the outputs are shuffled in the same way: without position information, attention is permutation-equivariant.",
                "Explain why a convolution with kernel size P and stride P is exactly a patch embedding, and write down its weight shape for P = 16, an RGB input and D = 768.",
            ],
            "build_step": 2,
        },
        # ── 6 ────────────────────────────────────────────────────────────────
        {
            "title": "Transfer learning and fine-tuning",
            "definition": "Reusing a network pretrained on a large dataset as a frozen feature extractor or as the starting point for further training, replacing its head and updating weights on the target task with a small learning rate.",
            "application": "A linear probe on frozen features is the fast baseline; full fine-tuning usually wins when the target domain differs, such as medical or satellite images, with lower learning rates for earlier layers.",
            "pitfall": "Preprocessing images differently from pretraining, with another mean and scale, BGR instead of RGB or a different resize, silently degrades accuracy without raising any error.",
            "objectives": [
                "Choose between a linear probe, partial fine-tuning and full fine-tuning for a given amount of target data and domain gap, and count what each one trains.",
                "Set up fine-tuning with a new head, smaller learning rates for pretrained layers and early stopping on validation loss, using the training loop of Step 7 of the build as the template.",
                "Reproduce a pretrained model's preprocessing exactly and test the pipeline, since a mismatch lowers accuracy without raising an error.",
            ],
            "sections": [
                {
                    "title": "What transfers, and why",
                    "body": (
                        "A network trained on a large and varied dataset has learned features that are useful well beyond its own classes. Early layers learn edges, colour contrasts and textures, which almost every visual task needs; later layers learn combinations specific to the training labels. Transfer learning reuses the network up to some layer as a feature extractor, replaces the final classification layer, the head, with a new one sized for the target classes, and trains on the target data."
                        "\n\n"
                        "How much to retrain depends on two things: how much labelled target data there is, and how far the target domain lies from the pretraining data. With a few hundred photographs of everyday objects, the pretrained features are close to right and only the head needs training. With many images, or with a different imaging process such as X-rays, satellite images or microscopy, deeper layers have to adapt as well. A useful diagnostic compares the linear probe with a model trained from scratch on the same data: when the probe is far ahead, the pretrained features carry most of the value, and the remaining question is how much fine-tuning adds on top."
                    ),
                },
                {
                    "title": "The options, from cheapest to most flexible",
                    "body": (
                        "- Linear probe: freeze the whole backbone, compute its features once and fit a linear classifier on them, for example logistic regression. It is fast, needs little data and cannot damage the backbone, so it is the first baseline."
                        "\n"
                        "- Partial fine-tuning: unfreeze the last stage or two together with the new head, and keep the early layers frozen."
                        "\n"
                        "- Full fine-tuning: train every layer, starting from the pretrained weights."
                        "\n\n"
                        "Fine-tuning uses a learning rate well below the one used for training from scratch, often ten times lower, because the starting point is already good and large steps would destroy what was learned. Discriminative learning rates go further: the head gets the largest rate and each earlier stage a smaller one, since early features need the least change. A common sequence trains the new head alone for a few epochs first, so that the large gradients of a randomly initialised head do not disturb the backbone."
                        "\n\n"
                        "Everything else follows the discipline of Step 7 of the build: a validation set that never touches training, early stopping on the validation loss, and the best epoch's weights restored rather than the last."
                    ),
                },
                {
                    "title": "Preprocessing is part of the model",
                    "body": (
                        "A pretrained network expects its inputs exactly as they were during pretraining: the same resizing and cropping, the same channel order, the same scaling of pixel values and the same per-channel mean and standard deviation. Any difference changes the input distribution, and the network has no way of noticing. The code below makes the point with a model trained on digits scaled to [0, 1]. Given the same test images divided by 255 instead of 16, it falls from 0.970 to 0.100, chance level for ten classes; given inverted images, white digits on black, it scores 0.002."
                        "\n\n"
                        "The defences are procedural. Store the preprocessing with the model as code, not as a description. Test it: run a few reference images through the whole pipeline and compare the outputs with values recorded when the model was saved. Check simple statistics of the inputs after preprocessing, such as their mean and range, against those of the pretraining data. And standardise with the statistics of the pretraining data, never with statistics computed on the test set; the build notebook follows the same rule on a small scale by dividing every image by 16 in one place."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what each option trains",
                "body": (
                    "Take a backbone with 23.5 million parameters in four stages of 0.2, 1.2, 7.1 and 15.0 million, producing 2,048 features per image, and a target task with 37 classes and about 100 labelled images per class, 3,700 in all. The figures are illustrative, of the size of a mid-sized CNN."
                    "\n\n"
                    "- A linear probe trains the new head only: 2,048·37 weights plus 37 biases, 75,813 parameters, 0.32% of the model and about 20 per training image."
                    "\n"
                    "- Fine-tuning the last stage with the head trains 15,075,813 parameters, 64% of the model."
                    "\n"
                    "- Full fine-tuning trains all 23,575,813 parameters, about 6,400 per training image."
                    "\n\n"
                    "The probe still has about 20 parameters per training image, so its regularisation must be chosen on validation data, but the features it reads are fixed and cannot drift towards the 3,700 images. With thousands of parameters per image, full fine-tuning depends on the pretrained starting point, a small learning rate and early stopping to avoid fitting the 3,700 images exactly. A sensible plan is therefore to fit the probe first, then fine-tune the last stage with a learning rate about ten times smaller than the head's, and to move to full fine-tuning only if validation accuracy keeps improving and the target domain is far from the pretraining data."
                ),
            },
            "code": {
                "title": "A preprocessing mismatch raises no error",
                "source": _CODE_TRANSFER,
                "explanation": (
                    "The model was trained on pixels divided by 16 and scores 0.970 on test images prepared the same way. Divided by 255 instead, the pixels are 16 times too small and accuracy collapses to 0.100; left unscaled they are 16 times too large and accuracy falls to 0.893; inverted, the model scores 0.002, far below chance. Even standardising with the test set's own statistics costs a little, 0.959. None of these calls raised an error or a warning."
                ),
            },
            "practice": [
                "In Step 7 of the build notebook, keep W1 and b1 of the trained network fixed by setting their gradients to zero, retrain only the dense layer from a fresh initialisation with the same loop, and compare the validation accuracy with full training: a linear probe on the network's own features.",
                "Fit logistic regression on cnn_features from Exercise 2 of the build notebook, with C chosen on the validation set, and compare it with the raw-pixel baseline of Step 8.",
                "Write a preprocessing function for the digits that checks the input's dtype, shape and value range, and show that it catches each mismatch in the code.",
                "For a backbone pretrained on photographs and 500 labelled chest X-rays, decide between a linear probe and full fine-tuning, and list what you would measure before deciding.",
            ],
            "build_step": 7,
        },
        # ── 7 ────────────────────────────────────────────────────────────────
        {
            "title": "Object detection",
            "definition": "Predicting a class and a bounding box for every object instance, either in two stages that propose regions and then classify and refine them, or in a single dense pass over a grid of anchors or points.",
            "application": "Two-stage detectors such as Faster R-CNN favour accuracy and single-stage ones such as YOLO favour speed; compare them by COCO mAP over IoU thresholds 0.5 to 0.95 and by frames per second on stated hardware.",
            "pitfall": "Reporting mAP at one loose IoU threshold, or tuning score and suppression thresholds on the test set, makes a detector look more accurate than it is.",
            "objectives": [
                "Describe the two-stage and single-stage detection pipelines, including anchors, box regression targets and the final suppression step.",
                "Compute precision, recall and average precision for one class from scored detections matched to ground truth at an IoU threshold.",
                "Explain how COCO averages AP over classes and over IoU thresholds from 0.50 to 0.95, and why a single loose threshold flatters a detector.",
            ],
            "sections": [
                {
                    "title": "Two families of detectors",
                    "body": (
                        "A detector must say what is in an image and where, for an unknown number of objects. Two-stage detectors split the job. In Faster R-CNN, a region proposal network slides over the backbone's feature map and, at every position, scores a set of reference boxes of several sizes and shapes, the anchors, for whether they contain an object, and adjusts their coordinates. The best few hundred proposals then have features pooled from their regions and pass to a second head, which classifies each one and refines its box again."
                        "\n\n"
                        "Single-stage detectors make all their predictions in one dense pass. YOLO divides the image into a grid, and each cell predicts boxes, their confidences and class probabilities directly from the whole image's features. There is no separate proposal step, which is where the speed comes from."
                        "\n\n"
                        "Both kinds produce many overlapping candidate boxes for each object, so both end with non-maximum suppression. The second stage of a two-stage detector costs time for every proposal, but it looks again at a well-aligned view of each candidate, which is the source of the accuracy advantage that the application above describes."
                    ),
                },
                {
                    "title": "Boxes as regression targets",
                    "body": (
                        "A detector does not predict raw pixel coordinates. Each prediction is tied to a reference, an anchor box or a grid cell, and the network predicts offsets from it. In the parameterisation used by Faster R-CNN, for an anchor with centre (x_a, y_a), width w_a and height h_a, and a target box with centre (x, y), width w and height h:"
                        "\n\n"
                        "    t_x = (x − x_a)/w_a,   t_y = (y − y_a)/h_a,   t_w = log(w/w_a),   t_h = log(h/h_a)"
                        "\n\n"
                        "Dividing by the anchor's size makes the targets independent of scale, and the logarithm makes a box twice too large and one half as large equally wrong."
                        "\n\n"
                        "Training must also decide which predictions are responsible for which objects. Anchors that overlap a ground-truth box strongly, measured by IoU, become positives and learn its class and offsets; anchors that overlap no object become negatives and learn the background class; anchors in between are ignored. The loss adds a classification term over the sampled anchors and a box regression term over the positives only. Since the vast majority of anchors cover background, detectors sample a balanced subset of anchors or reweight the loss, otherwise the easy negatives would swamp the gradient."
                    ),
                },
                {
                    "title": "Scoring a detector",
                    "body": (
                        "Evaluation turns a list of scored boxes into one number per class. Sort all detections of the class, across the whole test set, by decreasing score, and walk down the list. A detection is a true positive if its IoU with a not-yet-matched ground-truth box in the same image reaches the threshold, and that ground truth is then marked as matched; otherwise it is a false positive, which includes a second detection of an object already found. After each detection, precision is the share of detections so far that are true positives, and recall is the share of ground-truth objects found."
                        "\n\n"
                        "Average precision summarises the precision-recall curve. The precision is first made monotone, each value replaced by the best precision at any equal or higher recall, and AP is the area under that envelope. COCO samples the curve at 101 recall levels, averages AP over 10 IoU thresholds, 0.50, 0.55, …, 0.95, and over its 80 object classes, and also reports AP at 0.50 and at 0.75 and for small, medium and large objects separately. Missed objects cap the recall below 1, so they lower AP directly."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: average precision from six detections",
                "body": (
                    "An image set contains 4 objects of one class, and the detector returns 6 boxes which, in order of decreasing score, have best IoUs of 0.92, 0.62, 0.35, 0.81, 0.10 and 0.45 with objects not yet matched. At an IoU threshold of 0.5 the first, second and fourth are true positives. Precision after each detection is 1, 1, 0.667, 0.75, 0.6 and 0.5, and recall is 0.25, 0.5, 0.5, 0.75, 0.75 and 0.75: one object is never found."
                    "\n\n"
                    "The interpolated precision, the best precision at the same or a higher recall, is 1 up to a recall of 0.5 and 0.75 at a recall of 0.75. AP adds up each gain in recall times the interpolated precision at that point:"
                    "\n\n"
                    "    AP = 0.25·1 + 0.25·1 + 0.25·0.75 = 0.6875"
                    "\n\n"
                    "At a threshold of 0.75, the second detection, with IoU 0.62, becomes a false positive. Precision is now 1, 0.5, 0.333, 0.5, 0.4 and 0.333, recall reaches only 0.5, and AP = 0.25·1 + 0.25·0.5 = 0.375. The same six boxes score 0.6875 or 0.375 depending on how tightly they must fit, which is why COCO averages over thresholds rather than reporting the loose one alone."
                ),
            },
            "code": {
                "title": "Average precision at several IoU thresholds",
                "source": _CODE_DETECTION,
                "explanation": (
                    "The first four detections overlap their best true boxes with IoUs of 0.862, 0.809, 0.861 and 0.902, and the last overlaps nothing. At thresholds of 0.5 and 0.75 the first three detections find all three objects, so AP is 1.000. At 0.9 only the fourth detection fits tightly enough, the others become false positives, and AP falls to 0.083. Averaged over the ten thresholds from 0.50 to 0.95 the detector scores 0.764. The snippet uses all-point interpolation, while COCO samples 101 recall levels."
                ),
            },
            "practice": [
                "With iou from section 6 of the lab notebook, compute the IoU between a ground-truth box (10, 10, 50, 50) and a copy shifted by 4 pixels in x and y, and find the largest shift that still counts as a detection at thresholds 0.5 and 0.75.",
                "Change average_precision in the code to sample the interpolated precision at 101 recall levels, as COCO does, and compare the two versions on the example detections.",
                "Encode the box (30, 40, 90, 120), given as corners, relative to an anchor with centre (55, 75), width 64 and height 64 using the offsets t_x, t_y, t_w and t_h, then decode the offsets back into a box.",
                "Explain how a detector's AP at IoU 0.5 could rise while its COCO AP falls, and name an application that would prefer each detector.",
            ],
        },
        # ── 8 ────────────────────────────────────────────────────────────────
        {
            "title": "IoU and non-maximum suppression",
            "definition": "The overlap ratio |A ∩ B| / |A ∪ B| between two regions, and the greedy pass that keeps the highest-scoring box and discards the others that overlap it beyond a threshold.",
            "application": "Overlap decides whether a prediction counts as a true positive at a given threshold, and suppression turns many overlapping candidates into one detection per object before evaluation.",
            "pitfall": "A single global suppression threshold deletes genuinely overlapping objects such as people in a crowd; class-aware or soft suppression and a recall check on crowded images avoid it.",
            "objectives": [
                "Compute IoU for any pair of axis-aligned boxes, including disjoint, touching and nested ones, and vectorise it into a pairwise matrix.",
                "Implement greedy non-maximum suppression and Gaussian soft suppression, and trace both by hand on a crowded scene.",
                "Choose a suppression threshold on validation data by measuring recall on crowded images, and explain why IoU is harsher on small objects.",
            ],
            "sections": [
                {
                    "title": "The geometry of IoU",
                    "body": (
                        "For boxes written as corners (x1, y1, x2, y2), the intersection is itself a box, from the larger x1 to the smaller x2 and from the larger y1 to the smaller y2. Its width and height are clipped at zero, so boxes that do not overlap, or only touch along an edge, have an intersection of 0:"
                        "\n\n"
                        "    I = max(0, min(x2_A, x2_B) − max(x1_A, x1_B)) · max(0, min(y2_A, y2_B) − max(y1_A, y1_B)),   IoU = I / (|A| + |B| − I)"
                        "\n\n"
                        "IoU is 1 only for identical boxes and 0 for every disjoint pair, however far apart. It does not change when both boxes are scaled together, which lets one threshold serve objects of every size, but it makes the same error in pixels far more costly for small objects: shifting a 10 × 10 box by 2 pixels in both directions leaves an IoU of 0.471, while the same shift of a 100 × 100 box leaves 0.924. Small objects are therefore the first to fail strict thresholds."
                        "\n\n"
                        "For masks, IoU is computed in the same way on sets of pixels. It is related to the Dice coefficient by D = 2·IoU/(1 + IoU), so the two rank predictions identically, and Dice is never the smaller number."
                    ),
                },
                {
                    "title": "Greedy suppression, step by step",
                    "body": (
                        "A detector proposes many overlapping boxes around each object, and non-maximum suppression keeps one per object:"
                        "\n\n"
                        "1. Sort the candidate boxes by decreasing score."
                        "\n"
                        "2. Take the highest-scoring box and keep it."
                        "\n"
                        "3. Delete every remaining box whose IoU with it exceeds the threshold."
                        "\n"
                        "4. Repeat with the boxes that remain until none are left."
                        "\n\n"
                        "Suppression is usually run separately for each class, so that a dog and the person standing in front of it cannot suppress each other. In the worst case its cost is quadratic in the number of boxes, since each kept box is compared with all the remaining ones; in practice detectors first drop boxes below a score threshold and keep a limited number of top candidates, which keeps it fast."
                        "\n\n"
                        "The threshold trades duplicates against missed neighbours. A low threshold removes more duplicates, but also real objects that overlap the kept box; a high one keeps neighbours, but lets duplicates through as false positives. The scores matter as well: suppression keeps the box with the highest classification score, which is not necessarily the best-placed one."
                    ),
                },
                {
                    "title": "Soft suppression and crowded scenes",
                    "body": (
                        "Greedy suppression makes a hard decision from a single number, the overlap with a better-scoring box, and in a crowd that number cannot tell a duplicate from a neighbour. Soft suppression replaces deletion by down-weighting. After a box M is kept, every remaining box b has its score multiplied by a decreasing function of its overlap with M, for example the Gaussian"
                        "\n\n"
                        "    s_b ← s_b · exp(−IoU(M, b)² / σ)"
                        "\n\n"
                        "and the loop continues with the new scores. A duplicate, with an IoU near 1, loses almost all of its score; a neighbour with a moderate overlap keeps much of it and can still be detected, at a lower confidence. A final score threshold then removes the boxes that have decayed too far."
                        "\n\n"
                        "Whatever the method, choose its threshold or σ on validation data, never on the test set, and check crowded images separately. In a typical test set most images contain few overlapping objects, so a setting that deletes people in crowds can barely move the average. The informative measurement is the recall on the images whose objects overlap one another, reported next to the overall AP."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: two people and a duplicate",
                "body": (
                    "Two people stand side by side, detected as A = (0, 0, 40, 80) with score 0.92 and B = (16, 0, 56, 80) with score 0.88, and the detector has also produced D = (2, 1, 41, 79) with score 0.60, a duplicate of A. A and B overlap in a strip of 24 × 80 = 1,920 pixels, and each has an area of 3,200, so IoU(A, B) = 1,920 / (3,200 + 3,200 − 1,920) = 1,920 / 4,480 = 0.429. D overlaps A in 2,964 pixels and has an area of 3,042, so IoU(A, D) = 2,964 / 3,278 = 0.904."
                    "\n\n"
                    "Greedy suppression keeps A first. With a threshold of 0.5 it deletes D, since 0.904 > 0.5, and keeps B, since 0.429 ≤ 0.5: the right answer. With a threshold of 0.3 it deletes B as well, a real person removed only for standing close to another. Gaussian soft suppression with σ = 0.5 instead multiplies B's score by exp(−0.429²/0.5), lowering it from 0.88 to 0.609, and D's by exp(−0.904²/0.5), lowering it from 0.60 to 0.117. B is now the best remaining box and is kept, and D decays once more through its overlap with B, IoU 1,950 / 4,292 = 0.454, to 0.077. A final score threshold anywhere between 0.077 and 0.609, such as 0.3, keeps both people and drops the duplicate."
                ),
            },
            "code": {
                "title": "Greedy and soft suppression on a crowded scene",
                "source": _CODE_NMS,
                "explanation": (
                    "The IoU matrix shows the structure of the scene: the duplicate overlaps person 0 with IoU 0.904, while neighbouring people overlap with 0.429 and 0.366. Greedy suppression at 0.5 keeps [0, 1, 2], the three people, and removes the duplicate; at 0.3 it keeps only [0, 2], deleting person 1. Soft suppression keeps every box and rescales the scores to 0.92, 0.466, 0.839 and 0.076: person 1, who overlaps two kept boxes, falls to 0.466, and the duplicate to 0.076."
                ),
            },
            "practice": [
                "Run nms from section 7 of the lab notebook on the four boxes of the code at thresholds from 0.1 to 0.9, and record which people survive at each threshold.",
                "Vectorise the lab notebook's iou into a function that returns an n × m matrix without loops, and check it against iou on 100 random pairs of boxes, including touching and nested ones.",
                "Implement class-aware suppression by running nms separately for each class, and construct an example in which class-agnostic suppression deletes a correct detection.",
                "Find the smallest diagonal shift, in whole pixels, that drops the IoU of a 20 × 20 box with its shifted copy below 0.5, and compare it with a 200 × 200 box.",
            ],
        },
        # ── 9 ────────────────────────────────────────────────────────────────
        {
            "title": "Semantic and instance segmentation",
            "definition": "Labelling every pixel with a class, or additionally separating each object instance, usually with encoder-decoder networks whose skip connections restore spatial detail lost by downsampling.",
            "application": "U-Net-style networks dominate medical and satellite imagery, and Mask R-CNN adds a mask head to a detector; evaluate with per-class IoU averaged over classes (mIoU) or Dice, and inspect boundaries separately.",
            "pitfall": "Reporting pixel accuracy on images that are mostly background: a model that predicts background everywhere scores highly while segmenting nothing.",
            "objectives": [
                "Describe an encoder-decoder segmentation network and explain what its skip connections restore after downsampling.",
                "Show that a transposed convolution is the transpose of a convolution and the input-gradient map that conv_backward computes in Step 3 of the build, and use one to upsample a feature map.",
                "Compute per-class IoU, mIoU and Dice from a pixel confusion matrix, and show how mostly-background images inflate pixel accuracy.",
            ],
            "sections": [
                {
                    "title": "Encoders, decoders and skip connections",
                    "body": (
                        "A classification network discards spatial detail on purpose: each pooling or strided layer halves the resolution, and the final layers summarise the whole image. Segmentation needs a label for every pixel, so it needs that detail back. An encoder-decoder network keeps the classifier's downsampling path, the encoder, which builds features with large receptive fields, and adds an upsampling path, the decoder, which brings the resolution back up to the input size and ends in a 1 × 1 convolution that outputs one score per class at every pixel."
                        "\n\n"
                        "Upsampling alone recovers the resolution but not the detail: a coarse map enlarged to full size has blurred boundaries. Skip connections fix this by passing the encoder's feature maps at each resolution directly to the decoder stage of the same resolution. U-Net concatenates them with the upsampled features, so the decoder can combine what is there, from the deep and coarse features, with where exactly it is, from the shallow and precise ones. The network is trained with a per-pixel cross-entropy, the softmax cross-entropy of Step 5 of the build applied at every pixel, often together with a Dice loss when the classes of interest cover few pixels."
                    ),
                },
                {
                    "title": "Upsampling with a transposed convolution",
                    "body": (
                        "A convolution with stride 2 maps a fine grid to a coarse one, and as a linear map on the flattened input it is a matrix K. Its transpose Kᵀ maps the coarse grid back to the fine one, and that map is the transposed convolution: each input value is multiplied by the kernel and added into the output window it corresponds to, with overlapping contributions summed. It is exactly the map from dout to dx that conv_backward computes in Step 3 of the build: multiply by the flattened kernels, then let col2im add every contribution back into its input position. For any input x and any y of the output's shape, the two maps satisfy"
                        "\n\n"
                        "    ⟨K·x, y⟩ = ⟨x, Kᵀ·y⟩"
                        "\n\n"
                        "The build notebook checks the same identity for im2col and col2im, the kernel-free part of the pair, and the code below checks it for a whole convolution with a 2 × 2 kernel and stride 2."
                        "\n\n"
                        "In a decoder the kernel of a transposed convolution is learned, so the network learns how to upsample. A common alternative is fixed interpolation, nearest-neighbour or bilinear, followed by an ordinary convolution. When the kernel size is not a multiple of the stride, the windows of a transposed convolution overlap unevenly, some output pixels receive more contributions than others, and the output can show a checkerboard pattern."
                    ),
                },
                {
                    "title": "Instance segmentation and evaluation",
                    "body": (
                        "Semantic segmentation labels pixels by class, so two touching cars become one connected region of the class car. Instance segmentation separates them. Mask R-CNN does it by adding a third head to a two-stage detector: for every detected box it predicts a small binary mask of the object inside that box, alongside the class and the refined box, so each instance receives its own mask."
                        "\n\n"
                        "Evaluation follows the task. For semantic segmentation, accumulate a confusion matrix over all the pixels of the test set, compute IoU = TP / (TP + FP + FN) for each class from it, and average over the classes to obtain the mIoU; Dice, 2·TP / (2·TP + FP + FN), is common in medical imaging. Averaging over classes rather than pixels gives a rare class the same weight as the background. For instance segmentation, detection-style AP is computed with mask IoU in place of box IoU. Region metrics reward getting the bulk of an object right and barely notice a ragged edge, so when boundaries matter, as for the margin of a tumour, report a boundary measure as well."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a small lesion on a large image",
                "body": (
                    "A scan of 10,000 pixels contains a lesion of 400 pixels. A model marks 500 pixels as lesion, of which 300 are correct: TP = 300, FP = 200 and FN = 100, and the remaining 9,400 pixels are true negatives."
                    "\n\n"
                    "- Pixel accuracy: (300 + 9,400) / 10,000 = 0.97."
                    "\n"
                    "- Lesion IoU: 300 / (300 + 200 + 100) = 0.5, and Dice: 600 / (600 + 200 + 100) = 0.667, which equals 2·0.5/(1 + 0.5)."
                    "\n"
                    "- Background IoU: 9,400 / (9,400 + 200 + 100) = 0.969, so the mIoU over the two classes is (0.969 + 0.5)/2 = 0.735."
                    "\n\n"
                    "Now take a model that predicts background everywhere. Its pixel accuracy is 9,600 / 10,000 = 0.96, only one point below the useful model, while its lesion IoU and Dice are 0 and its mIoU is (0.96 + 0)/2 = 0.48. Pixel accuracy hardly separates a model that finds three quarters of the lesion from one that finds none of it; the per-class IoU and Dice separate them completely. Report the lesion's own IoU or Dice and not only the average, since the mean over classes still includes the easy background."
                ),
            },
            "code": {
                "title": "A transposed convolution is a transpose, and metrics from a pixel confusion matrix",
                "source": _CODE_SEGMENTATION,
                "explanation": (
                    "The two inner products agree to every printed digit, 0.1425478864, so the transposed convolution is the transpose of the stride-2 convolution. With a kernel of ones it reduces to nearest-neighbour upsampling, each value filling a 2 × 2 block. In the road scene, pixel accuracy is 0.9500 while the car class reaches an IoU of only 0.4 and the mIoU is 0.627, and a model that predicts background everywhere still scores 0.9200 pixel accuracy, with an mIoU of 0.307."
                ),
            },
            "practice": [
                "In Step 3 of the build notebook, upsample a random 4 × 4 map y to 8 × 8 as the dx returned by conv_backward(y[None, None], np.zeros((1, 1, 8, 8)), w, 2, 0) for a random kernel w of shape (1, 1, 2, 2), and check that ⟨conv_forward(x, w, np.zeros(1), 2, 0), y⟩ = ⟨x, dx⟩ for a random 8 × 8 input x.",
                "Use segmentation_scores from section 8 of the lab notebook to compute IoU and Dice for the lesion example, building the two masks with NumPy, and confirm that D = 2·IoU/(1 + IoU).",
                "In the road-scene confusion matrix of the code, move 50 car pixels from the background column to the car column and recompute the car IoU and the mIoU.",
                "Explain why a per-pixel cross-entropy alone can lead a network to neglect a class that covers 1% of the pixels, and what adding a Dice loss changes.",
            ],
            "build_step": 3,
        },
        # ── 10 ───────────────────────────────────────────────────────────────
        {
            "title": "Image retrieval and metric learning",
            "definition": "Training an embedding in which visually or semantically similar images lie close together, with contrastive or triplet losses, so search becomes nearest-neighbour lookup in that space.",
            "application": "Product search, deduplication and face verification index the embeddings with approximate nearest-neighbour structures and report recall@k and mean average precision over queries.",
            "pitfall": "Random triplets are mostly too easy to teach anything; mine hard and semi-hard negatives, and keep query identities out of training to measure generalisation.",
            "objectives": [
                "Write the contrastive and triplet losses, and explain the margin and the difference between hard, semi-hard and easy negatives.",
                "Evaluate retrieval with recall@k and mean average precision over queries, with the query classes held out of training.",
                "Compare embeddings for retrieval with recall_at_k, as Exercise 2 of the build notebook does for raw pixels and CNN features, and explain why training for classification does not guarantee good retrieval.",
            ],
            "sections": [
                {
                    "title": "Embeddings and similarity search",
                    "body": (
                        "Retrieval maps every image to a vector, its embedding, so that similarity becomes distance: a query is answered by computing its embedding and returning the gallery items nearest to it. Embeddings are usually normalised to unit length, and then the squared Euclidean distance and the cosine similarity carry the same information,"
                        "\n\n"
                        "    ‖a − b‖² = 2 − 2·cos(a, b)   when ‖a‖ = ‖b‖ = 1"
                        "\n\n"
                        "so ranking by either gives the same order."
                        "\n\n"
                        "The embedding can come from a network trained for classification, usually the features before its final layer, or from one trained to make distances meaningful, which is metric learning. Classification features are a strong start, but nothing in the cross-entropy loss asks images of one class to lie close together; it asks only that a linear layer can separate the classes."
                        "\n\n"
                        "At scale, exact search compares the query with every item, which is too slow for millions of images. Approximate nearest-neighbour indices, which partition the space or link items in a graph of neighbours, return almost the same results far faster. Their recall against exact search is a tunable trade-off that should be measured, not assumed."
                    ),
                },
                {
                    "title": "Losses for metric learning",
                    "body": (
                        "Metric learning trains the embedding directly on pairs or triplets. The contrastive loss takes a pair at distance d with a label y that is 1 when the two images match and 0 otherwise:"
                        "\n\n"
                        "    L = y·d² + (1 − y)·max(0, m − d)²"
                        "\n\n"
                        "Matching pairs are pulled together, and non-matching pairs are pushed apart until they are at least the margin m away, after which they contribute nothing. The triplet loss compares an anchor a with a positive p of the same identity and a negative n of another:"
                        "\n\n"
                        "    L = max(0, d(a, p) − d(a, n) + m)"
                        "\n\n"
                        "It is zero once the negative is farther than the positive by at least the margin. Negatives fall into three groups: easy ones, already farther than d(a, p) + m, give no gradient; semi-hard ones are farther than the positive but within the margin; hard ones are closer than the positive. Random triplets are mostly easy, so training mines informative ones inside each batch, typically built from P identities with K images each. Semi-hard negatives give a useful signal without the instability that the very hardest negatives, which can include mislabelled pairs, may cause."
                    ),
                },
                {
                    "title": "Evaluating retrieval honestly",
                    "body": (
                        "Two metrics dominate. Recall@k, in the retrieval sense, is the share of queries with at least one relevant item among the top k results, which matches how a person scans a short list. Mean average precision rewards ranking every relevant item early: for each query, average the precision at the rank of each relevant item, then average over the queries. A system can combine a high recall@1 with a modest mAP when the first result is right but the other relevant items are scattered down the list."
                        "\n\n"
                        "The protocol matters as much as the metric. A retrieval system is meant to work for identities it has never seen, such as new products or new faces, so the standard protocol trains on some classes and evaluates on disjoint ones; evaluating on the training identities measures memorisation. Exclude each query from its own results, remove near-duplicates between the queries and the gallery, and report results at the gallery size you expect in use, since recall@k falls as the gallery grows. The code below fits an embedding on the digits 0 to 4 and evaluates it on the digits 5 to 9."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: triplet losses and one query's average precision",
                "body": (
                    "An anchor lies at distance 0.8 from its positive, and the margin is 0.2. Three candidate negatives lie at distances 0.5, 0.9 and 1.5."
                    "\n\n"
                    "- The negative at 0.5 is hard, closer than the positive: its loss is max(0, 0.8 − 0.5 + 0.2) = 0.5."
                    "\n"
                    "- The negative at 0.9 is semi-hard, farther than the positive but inside the margin: its loss is 0.8 − 0.9 + 0.2 = 0.1."
                    "\n"
                    "- The negative at 1.5 is easy: 0.8 − 1.5 + 0.2 is negative, so the loss is 0 and the triplet teaches nothing."
                    "\n\n"
                    "Now evaluation. A query has three relevant images in the gallery, and the system ranks them 1st, 3rd and 6th. The precision at those ranks is 1/1, 2/3 and 3/6, so the query's average precision is (1 + 0.667 + 0.5)/3 = 0.722. Its recall@1 is 1, since the top result is relevant, and so is its recall@k for every larger k. Judged by recall@1 alone this query is perfect; average precision shows that two of the three relevant images were outranked by irrelevant ones."
                ),
            },
            "code": {
                "title": "Recall@1 and mAP on digit classes held out of training",
                "source": _CODE_RETRIEVAL,
                "explanation": (
                    "Each of the 896 images of the digits 5 to 9 queries the other 895. Raw pixels reach a recall@1 of 0.991 and an mAP of 0.742: the nearest neighbour is almost always the right digit, but many relevant images are ranked below irrelevant ones. A 12-dimensional PCA embedding fitted on the digits 0 to 4 does worse on the unseen digits, 0.968 and 0.687: a smaller embedding learned on other classes is not automatically better than the raw input, and only held-out classes can show it."
                ),
            },
            "practice": [
                "In Exercise 2 of the build notebook, compare recall_at_k for raw pixels and for cnn_features at k = 1, 5 and 10, add mean average precision, and check whether any advantage of the CNN survives a change of training seed.",
                "Implement the triplet loss with batch-hard mining for a batch of 4 identities with 4 embeddings each, and count how many of the 576 possible triplets are easy, semi-hard and hard for random embeddings.",
                "Normalise the embeddings in the code to unit length and confirm numerically that ranking by Euclidean distance and by cosine similarity gives the same order.",
                "Explain why leaving near-duplicates of the queries in the gallery inflates recall@1, and design a check that finds them.",
            ],
            "build_step": 8,
        },
        # ── 11 ───────────────────────────────────────────────────────────────
        {
            "title": "Self-supervised visual learning",
            "definition": "Learning representations from unlabelled images with pretext tasks, such as pulling together two augmented views of one image while pushing apart others, or reconstructing masked patches.",
            "application": "Contrastive and masked-image pretraining produce backbones that fine-tune well with few labels; the choice of augmentations decides which invariances the representation learns.",
            "pitfall": "Evaluating a self-supervised model only by fine-tuning on the pretraining domain; linear-probe and few-shot results on other datasets reveal what the features actually encode.",
            "objectives": [
                "Write the contrastive InfoNCE (NT-Xent) loss as a softmax cross-entropy over similarities, and compute it with softmax_cross_entropy from Step 5 of the build.",
                "Explain how the choice of augmentations decides which invariances a contrastive representation learns, with an example where an invariance would destroy the label.",
                "Evaluate a pretrained representation with a linear probe, k-nearest neighbours and few-shot classification on datasets other than the pretraining one.",
            ],
            "sections": [
                {
                    "title": "Contrastive learning is classification in disguise",
                    "body": (
                        "SimCLR, a simple contrastive method, takes a batch of N images and creates two augmented views of each, 2N views in all. An encoder followed by a small projection network maps every view to a vector z, normalised to unit length. For a view i whose partner is view j, the task is to pick out j among the other 2N − 1 views:"
                        "\n\n"
                        "    ℓ_i = −log( exp(sim(z_i, z_j)/τ) / Σ_(k≠i) exp(sim(z_i, z_k)/τ) )"
                        "\n\n"
                        "where sim is the cosine similarity and τ a temperature. This is exactly the softmax cross-entropy of Step 5 of the build, with the scaled similarities as logits and the partner's index as the label, averaged over all 2N views; the loss is known as NT-Xent or InfoNCE. When all similarities are equal it is ln(2N − 1)."
                        "\n\n"
                        "The temperature sets how sharply the loss focuses on the hardest negatives: a small τ magnifies the differences between similarities, so the gradient concentrates on the few negatives closest to the anchor. Larger batches give more negatives per view, and SimCLR's results improved with batch size; methods that keep a queue of embeddings from earlier batches obtain many negatives without huge batches."
                    ),
                },
                {
                    "title": "Augmentations decide what is learned",
                    "body": (
                        "The loss rewards embeddings that do not change under the augmentations, so the augmentations define the invariances. SimCLR found the composition of random cropping with colour distortion particularly important. Two crops of one photograph can often be matched by their colour histograms alone, and colour distortion removes that shortcut, so the network has to match shape and content instead."
                        "\n\n"
                        "An invariance is useful only if the labels share it. Random crops teach that an object is the same wherever it appears and however large it is, which holds for most photographs. Rotations by 180 degrees would teach that a 6 and a 9 are the same; horizontal flips would merge mirror-image letters; strong colour distortion would erase the difference between a ripe and an unripe fruit. Choose augmentations by asking which changes leave the downstream labels unchanged."
                        "\n\n"
                        "The integration section of the build notebook shows the supervised version of the same principle. Training with random one-pixel shifts made the CNN tolerant to them, raising its mean accuracy on shifted test digits from 0.5983 to 0.9243 over five seeds, because a one-pixel shift never changes which digit an image shows."
                    ),
                },
                {
                    "title": "Masked modelling and how to evaluate it",
                    "body": (
                        "A second family learns by reconstruction. Masked image modelling hides a large share of an image's patches and trains a network, often a vision transformer, to predict the missing content, either the pixels of the hidden patches or features derived from them. Filling in a hidden patch from its surroundings requires knowing what objects look like, so the encoder learns useful features without labels and without negatives."
                        "\n\n"
                        "Evaluating a self-supervised representation needs care, because it was trained without any task in mind. The standard checks are:"
                        "\n\n"
                        "- a linear probe: freeze the encoder and fit a linear classifier on its features, which measures what is linearly available;"
                        "\n"
                        "- k-nearest-neighbour classification on the frozen features, with no training at all;"
                        "\n"
                        "- few-shot classification with a small share of the labels, such as 1% or 10%;"
                        "\n"
                        "- fine-tuning on downstream tasks, including detection and segmentation."
                        "\n\n"
                        "Run each on datasets other than the pretraining one. A representation can be excellent on its pretraining domain's categories and mediocre elsewhere, and only results on other datasets reveal which invariances it actually encodes."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the contrastive loss for one view",
                "body": (
                    "A view's cosine similarity to its partner is 0.9, and to three other views in the batch 0.2, 0.1 and −0.3. With τ = 0.5 the logits are 1.8, 0.4, 0.2 and −0.6, the softmax gives the partner a probability of 0.650, and the loss is −ln 0.650 = 0.431. With τ = 0.1 the logits become 9, 2, 1 and −3, the partner's probability rises to 0.9987 and the loss falls to 0.0013: at a low temperature a clear gap between the positive and the negatives makes the loss almost zero."
                    "\n\n"
                    "Now suppose the negative at 0.2 is replaced by another photograph of the same object, with similarity 0.85. It is a false negative: the loss treats it as different only because it comes from a different image. At τ = 0.5 the partner's probability drops to 0.455 and the loss rises to 0.787. At τ = 0.1 the probability drops to 0.622 and the loss to 0.474, about 380 times its value without the near-duplicate. The low temperature that made the clean case easy now pushes hard against a pair that the downstream task would call identical, which is one reason the temperature has to be tuned rather than simply made small."
                ),
            },
            "code": {
                "title": "NT-Xent as a softmax cross-entropy over similarities",
                "source": _CODE_SSL,
                "explanation": (
                    "When the two views of each image are close, with noise 0.1, the loss is 0.015 at τ = 0.1 and 1.169 at τ = 0.5: at the higher temperature even a perfect ranking leaves probability on the negatives. As the views drift apart the loss rises. With noise 2.0 it reaches 3.044 at τ = 0.1, above the 2.708 of a model that cannot tell the views apart at all, because a low temperature punishes confident mistakes hard; at τ = 0.5 the same views give 2.389."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, compute the loss of the code with softmax_cross_entropy: build the 2N × 2N matrix of scaled similarities, set its diagonal to a very negative number, and pass the partners' indices as the labels. Check that it matches nt_xent.",
                "List three augmentations that would be harmful for the digits of the build notebook and one that would be safe, and justify each from the labels.",
                "Compute the loss of the worked example for τ = 0.2 and τ = 1.0, with and without the false negative, and describe the trend.",
                "Design the evaluation of an encoder pretrained on street photographs that is meant for medical images: which probes, which datasets and which baselines would you use?",
            ],
            "build_step": 5,
        },
        # ── 12 ───────────────────────────────────────────────────────────────
        {
            "title": "Robustness and spurious features",
            "definition": "The gap between benchmark accuracy and performance under shifts in lighting, viewpoint, sensor or population, often caused by models relying on background or texture correlated with the label.",
            "application": "Test on held-out sites and conditions, compare accuracy by subgroup, use saliency and counterfactual edits to see what the model looks at, and augment or rebalance data to break shortcuts.",
            "pitfall": "Allowing near-duplicate images, frames of one video or one patient's scans on both sides of the split, which rewards memorisation and hides poor generalisation.",
            "objectives": [
                "Measure accuracy under controlled shifts and per subgroup, and report the gap next to the headline accuracy, as Step 8 of the build does for one-pixel shifts and per-digit recall.",
                "Detect a spurious feature by building test data in which it agrees with, is independent of and contradicts the label, and quantify the model's reliance on it.",
                "Design splits by writer, patient, site or video, and state what a random split of the build notebook's digits cannot rule out.",
            ],
            "sections": [
                {
                    "title": "Stress tests and subgroups",
                    "body": (
                        "A single test accuracy describes one distribution, the one the test set was drawn from. Deployment brings others: different cameras, lighting, viewpoints, sites and populations. Two kinds of measurement expose the difference before deployment does."
                        "\n\n"
                        "Stress tests apply controlled changes to the test images, such as blur, noise, brightness, crops and translations, and report accuracy as a function of their size. Step 8 of the build applies about the smallest change there is, a shift by one pixel. The CNN, at 0.9611 on the original test images, falls to 0.5812, and logistic regression falls from 0.9694 to 0.4215. Neither number was visible in the headline accuracy."
                        "\n\n"
                        "Subgroup analysis splits the test set by a property that matters, such as a class, a site, a device or a group of people, and reports accuracy for each part. The build's confusion matrix is a small example: the overall accuracy is 0.9611, but the recall for the digit 8 is only 0.829. For groups of people, report error rates per group with their sample sizes and intervals, since a small group's estimate is noisy, and a gap has to exceed that noise to mean anything."
                    ),
                },
                {
                    "title": "Shortcuts and how to expose them",
                    "body": (
                        "A model learns whatever separates the training labels most easily, and that need not be the object. Backgrounds correlated with classes, such as animals photographed in their usual habitats, watermarks or text on the images of one class, the scanner used for the sickest patients, and texture in place of shape are all shortcuts that work on a test set drawn from the same distribution and fail outside it."
                        "\n\n"
                        "The direct test breaks the correlation on purpose: build evaluation data in which the suspected feature agrees with the label, is independent of it and contradicts it, and compare the accuracies. The code below plants a three-pixel marker that is lit for the digits 5 to 9 in 95% of the training images. The model scores 0.980 when the marker agrees, 0.917 when it is random and 0.817 when it is reversed, against 0.970 for a model trained without it. Reversing the marker cost the model 16 points against its own score with an agreeing marker, and left it 15 points below the model trained without the marker."
                        "\n\n"
                        "Saliency maps, the gradient of the loss with respect to the pixels as in Exercise 1 of the build notebook, and counterfactual edits that change only the background give complementary evidence about where a model looks."
                    ),
                },
                {
                    "title": "Splits that measure what you claim",
                    "body": (
                        "A test set measures generalisation only to the kind of difference that separates it from the training set. When near-identical images sit on both sides, the test rewards memorisation. The remedy is to split by group: assign whole videos, patients, sites or writers to one side, use grouped cross-validation for model selection, and remove near-duplicates across the split by comparing embeddings or perceptual hashes."
                        "\n\n"
                        "The build notebook's data illustrate a limit that cannot be repaired afterwards. Their description says that the 1,797 digits were written by 13 people, and the writers are not recorded, so the random split puts every writer on both sides. The test accuracies of 0.96 to 0.97 therefore estimate performance on new digits by the same 13 people and say nothing reliable about a 14th. When the grouping variable is missing, state the limitation next to the result."
                        "\n\n"
                        "Remedies follow from the diagnosis: augmentation for invariances that the labels have, rebalancing or reweighting for under-represented groups, and new data from the conditions that fail. In the build, shift augmentation raised the mean accuracy on shifted digits from 0.5983 to 0.9243 over five training seeds."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: reading a robustness table",
                "body": (
                    "The integration section of the build notebook reports, over five training seeds, the mean test accuracy on the original images and under one-pixel shifts:"
                    "\n\n"
                    "- CNN: 0.9628 and 0.5983, a drop of about 36 percentage points, keeping 0.621 of its accuracy."
                    "\n"
                    "- CNN trained with shift augmentation: 0.9717 and 0.9243, a drop of 4.7 points, keeping 0.951."
                    "\n"
                    "- Logistic regression on raw pixels: 0.9694 and 0.4215, a drop of 54.8 points, keeping 0.435."
                    "\n\n"
                    "On the original images the three models lie within one percentage point of each other. With 360 test images one image is worth 0.28 points, and the standard error of an accuracy near 0.96 is about 0.010, so these differences are within the noise of a 360-image test set, and no ranking by clean accuracy would be reliable. Under shifts they differ by 18 to 50 points, far beyond any noise, and the ranking is unambiguous. The robustness test, not the headline accuracy, separates the models, and it also says what to fix: the plain CNN loses much of its accuracy to a change that never alters a label, and augmentation recovers almost all of it."
                ),
            },
            "code": {
                "title": "Planting a spurious marker and measuring the reliance on it",
                "source": _CODE_ROBUST,
                "explanation": (
                    "The three marker pixels are blank in every original image, so the marker says nothing about the digit's shape. Trained with the marker agreeing with the label's group in 95% of images, the model scores 0.980 when the test marker agrees, 0.917 when it is random and 0.817 when it is reversed. A model trained without the marker scores 0.970. The shortcut raised accuracy by one point where the correlation held, 0.980 against 0.970, and left the model 15 points below the marker-free one where it was reversed."
                ),
            },
            "practice": [
                "In Step 8 of the build notebook, extend the shift table with two-pixel shifts and with one-pixel diagonal shifts made with shift_images, for both the CNN and the baseline.",
                "Compute the per-digit recall of the five augmented models in the integration section with confusion_matrix, and report which digit gains most from augmentation.",
                "Repeat the marker experiment of the code with the marker agreeing in 80%, 95% and 100% of the training images, and plot the accuracy on reversed markers against the training correlation.",
                "Write a dataset-card paragraph for the digits that states the 13-writer limitation, the split used and the conditions under which the reported accuracy should not be trusted.",
            ],
            "build_step": 8,
        },
    ],
    "references": [
        {"title": "Dive into Deep Learning, convolutional neural networks (free book)", "url": "https://d2l.ai/chapter_convolutional-neural-networks/index.html"},
        {"title": "Dive into Deep Learning, computer vision (free book)", "url": "https://d2l.ai/chapter_computer-vision/index.html"},
        {"title": "CS231n: Deep Learning for Computer Vision (course notes)", "url": "https://cs231n.github.io/"},
        {"title": "He et al. (2015), Deep Residual Learning for Image Recognition", "url": "https://arxiv.org/abs/1512.03385"},
        {"title": "Tan and Le (2019), EfficientNet: Rethinking Model Scaling for CNNs", "url": "https://arxiv.org/abs/1905.11946"},
        {"title": "Dosovitskiy et al. (2020), An Image is Worth 16x16 Words: Transformers for Image Recognition", "url": "https://arxiv.org/abs/2010.11929"},
        {"title": "Ren et al. (2015), Faster R-CNN", "url": "https://arxiv.org/abs/1506.01497"},
        {"title": "Redmon et al. (2015), You Only Look Once: Unified, Real-Time Object Detection", "url": "https://arxiv.org/abs/1506.02640"},
        {"title": "Ronneberger et al. (2015), U-Net: Convolutional Networks for Biomedical Image Segmentation", "url": "https://arxiv.org/abs/1505.04597"},
        {"title": "He et al. (2017), Mask R-CNN", "url": "https://arxiv.org/abs/1703.06870"},
        {"title": "Chen et al. (2020), A Simple Framework for Contrastive Learning of Visual Representations", "url": "https://arxiv.org/abs/2002.05709"},
        {"title": "Lin et al. (2014), Microsoft COCO: Common Objects in Context", "url": "https://arxiv.org/abs/1405.0312"},
    ],
    "capstone": {
        "title": "A vision system from dataset to evaluation report",
        "brief": "Assemble a labelled image dataset for a problem you choose, with documented provenance and licence, fine-tune a pretrained classifier and a pretrained detector on it, and evaluate both with the protocols from the course, including subgroup, robustness and cost analysis.",
        "deliverables": [
            "A dataset card: sources, licence, labelling protocol, class balance and a frozen train, validation and test split with near-duplicates removed across splits",
            "A fine-tuned classifier and object detector with training configuration, random seeds, dataset version and library versions recorded",
            "An evaluation report with per-class precision and recall, a confusion analysis, COCO-style mAP and annotated failure examples",
            "A robustness and cost study: accuracy under blur, lighting and crop shifts, and latency, memory and model size measured on stated hardware",
        ],
        "rubric": [
            "Splits prevent near-duplicate leakage, and all thresholds are fixed before the test set is used",
            "Detection is evaluated over several IoU thresholds, not one loose threshold",
            "Claims rest on per-class and per-subgroup results as well as aggregate scores",
            "The report states the conditions under which the system should not be used",
        ],
    },
    "ethical_note": (
        "Vision systems are used for surveillance, biometric identification and decisions about people, and "
        "benchmark datasets under-represent many groups, places and conditions. Report error rates by subgroup "
        "and setting, do not build face recognition or emotion inference without a lawful basis and consent, and "
        "document intended use and known failure conditions."
    ),
    "notebook_title": "Convolution, detection and segmentation from scratch",
    "notebook_description": (
        "Implements convolution, output-size arithmetic and max pooling in NumPy and uses them as fixed feature "
        "extractors for logistic regression on scikit-learn's digits, comparing robustness to one- and two-pixel "
        "shifts with raw pixels and with shift augmentation; it then implements IoU, non-maximum suppression, "
        "including its failure in a crowd, and segmentation IoU and Dice, and its exercises compute receptive "
        "fields and parameter counts."
    ),
    "notebook_authored": True,
    "from_scratch": {
        "title": "Build a convolutional neural network in NumPy",
        "summary": (
            "You build a complete convolutional neural network with nothing but NumPy and train it to read scikit-learn's 8 × 8 handwritten digits: He initialisation, a convolution written first as a loop and then as im2col plus one matrix product, its backward pass through col2im, ReLU and max pooling, a dense layer with a stable softmax cross-entropy, a gradient check of every parameter, mini-batch SGD with momentum and early stopping, and an evaluation against a tuned logistic-regression baseline with a confusion matrix, the learned filters and a one-pixel shift test."
            "\n\n"
            "Writing every layer and its gradient yourself shows you what a deep-learning library does for you and where it can go wrong: a wrong memory layout in im2col, an overwrite instead of a sum in col2im, a gradient check that fails at a ReLU kink, a learning rate that kills every unit, a result from one lucky seed. You need NumPy array programming, the chain rule and backpropagation for a dense network, and the lessons on convolution and receptive fields."
        ),
        "notebook": {
            "path": "computer-vision/build_from_scratch.ipynb",
            "title": "Build it from scratch: a convolutional neural network in NumPy",
            "description": (
                "A guided NumPy notebook in eight steps with 22 functions to write, each checked against a hidden reference: "
                "convolution by loop and by im2col, its backward pass with numerical gradient checks, ReLU and max pooling, "
                "softmax cross-entropy, the assembled network, SGD with momentum and early stopping, and an evaluation against "
                "a baseline, ending with five fresh training seeds with and without shift augmentation; two exercises add a "
                "saliency map and retrieval with the network's features."
            ),
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Data, N×C×H×W shapes and He initialisation",
                "goal": "Load the digits as an N × C × H × W array scaled to [0, 1], split them into stratified, seeded training, validation and test sets, and initialise weights with the He scale √(2/fan-in).",
                "you_write": ["he_init(shape, fan_in, rng)"],
                "check": "he_init draws weights with a standard deviation of 0.4710 against the target √(2/9) = 0.4714; through 20 ReLU layers of width 256 the RMS of the activations stays near 1 with He weights but falls to 0.000737 with half that variance and to 8.9e-20 with σ = 0.01.",
            },
            {
                "title": "Convolution forward with stride and padding, and im2col",
                "goal": "Write the convolution from its definition as a loop, then as im2col plus one matrix product with the exact row and column layout, and check that the two agree.",
                "you_write": [
                    "conv_forward_naive(x, w, b, stride=1, pad=0)",
                    "im2col(x, k, stride=1, pad=0)",
                    "conv_forward(x, w, b, stride=1, pad=0)",
                ],
                "check": "conv_forward agrees with the loop to 1.3e-15 on 64 digits and runs hundreds of times faster; on the 4 × 4 ramp, im2col's first row is [0, 1, 2, 4, 5, 6, 8, 9, 10], and with k = stride = 4 it cuts a digit into four patch tokens.",
            },
            {
                "title": "Convolution backward with a numerical gradient check",
                "goal": "Derive the gradients of a convolution in its im2col form, scatter the input gradient back with col2im, and prove the result right against central differences.",
                "you_write": [
                    "col2im(cols, x_shape, k, stride=1, pad=0)",
                    "conv_backward(dout, x, w, stride=1, pad=0)",
                    "numerical_gradient(f, x, eps=1e-6)",
                ],
                "check": "Against central differences, dx, dw and db have relative errors between 7.0e-11 and 4.3e-10 for stride 1 and stride 2; the unused last row of a stride-2 input receives exactly zero gradient; and ⟨im2col(x), c⟩ = ⟨x, col2im(c)⟩ = 20.5198876514.",
            },
            {
                "title": "ReLU and 2×2 max pooling, forward and backward",
                "goal": "Implement ReLU and non-overlapping max pooling with their backward passes, with explicit rules for the kink at zero and for ties within a pooling block.",
                "you_write": [
                    "relu_forward(x)",
                    "relu_backward(dout, x)",
                    "maxpool_forward(x, size=2)",
                    "maxpool_backward(dout, x, size=2)",
                ],
                "check": "On the 4 × 4 ramp max pooling returns [[5, 7], [13, 15]], a block of tied values sends its whole gradient to its first entry, and the max-pooling gradient check gives a relative error of 1.4e-10.",
            },
            {
                "title": "A dense layer and a stable softmax cross-entropy",
                "goal": "Write the dense layer's forward and backward passes and a softmax cross-entropy, averaged over the batch, that cannot overflow, together with its gradient (P − Y)/N.",
                "you_write": [
                    "dense_forward(x, w, b)",
                    "dense_backward(dout, x, w)",
                    "softmax_cross_entropy(logits, y)",
                ],
                "check": "Uniform logits give the loss ln 10 = 2.302585, logits of 1000 give a finite loss where a naive softmax returns nan, and the gradient check of the loss gives a relative error of 7.7e-10.",
            },
            {
                "title": "The assembled network and a full gradient check",
                "goal": "Chain conv (8 filters, 3 × 3, padding 1), ReLU, max pooling and a dense layer into the network, run its backward pass, and check the gradient of every parameter.",
                "you_write": [
                    "init_params(rng)",
                    "cnn_forward(params, x)",
                    "cnn_loss_and_grads(params, x, y)",
                ],
                "check": "The network has 1,370 parameters; with small random biases every gradient agrees with central differences to within 4.0e-10, while with zero biases the check fails for b1 alone (6.1e-02), because 160 of 2,048 convolution outputs sit exactly on the ReLU kink.",
            },
            {
                "title": "Mini-batch SGD with momentum and early stopping",
                "goal": "Write the pieces of the training loop, shuffled mini-batches, the momentum update and the stopping rule, and train the network with early stopping on the validation loss.",
                "you_write": [
                    "minibatch_indices(n, batch_size, rng)",
                    "sgd_momentum_step(params, grads, velocity, lr, momentum)",
                    "should_stop(val_losses, patience)",
                ],
                "check": "With seed 0 the validation loss reaches its minimum, 0.1256, at epoch 12 (validation accuracy 0.9722) and training stops at epoch 22; without momentum two of three runs reach the 60-epoch limit, and plain SGD at a learning rate of 1.0 switches off every ReLU in one of three runs.",
            },
            {
                "title": "Evaluation: baseline, confusion matrix, filters and shifts",
                "goal": "Use the test set for evaluation only: compare with a logistic-regression baseline tuned on validation data, find the errors with a confusion matrix, look at the learned filters and measure robustness to one-pixel shifts.",
                "you_write": [
                    "confusion_matrix(y_true, y_pred, n_classes=10)",
                    "shift_images(x, dx, dy)",
                ],
                "check": "On the test set the seed-0 CNN scores 0.9611 and the tuned logistic regression 0.9694 (3 against 6 discordant images, exact McNemar p = 0.508); 8 is the hardest digit (recall 0.829), one of the eight filters is dead, and one-pixel shifts lower the two accuracies to 0.5812 and 0.4215.",
            },
        ],
        "outcome": (
            "A working CNN written from scratch in NumPy, with 1,370 parameters, that trains in well under a second. Over five "
            "fresh training seeds it reached a test accuracy of 0.9628 (sample standard deviation 0.0058) against 0.9694 for a "
            "logistic regression tuned on validation data; trained with one-pixel shift augmentation it reached 0.9717 and kept "
            "0.9243 on shifted test images, where logistic regression fell to 0.4215."
        ),
    },
}
