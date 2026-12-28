"""Course 43: Probabilistic Graphical Models.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 43,
    "id": "probabilistic-graphical-models",
    "title": "Probabilistic Graphical Models",
    "level": "Expert",
    "track": "Research",
    "description": (
        "A unified language for representing independence structure in multivariate distributions: directed, "
        "undirected and factor graphs, exact and approximate inference, and learning graphs from data. The course "
        "connects the representation to what can be computed and to the causal assumptions that a graph may or "
        "may not encode."
    ),
    "prerequisites": [
        "Probability, including conditional independence and joint distributions.",
        "Linear algebra and basic graph theory.",
        "Programming for implementing message passing and inference.",
    ],
    "prerequisite_courses": [
        "probability-fundamentals",
        "statistical-learning-theory",
        "advanced-bayesian-computation",
    ],
    "outcomes": [
        "Read conditional independence from directed and undirected graphs",
        "Implement sum-product and variational inference on small networks",
        "Distinguish Markov equivalence from causal direction",
        "Evaluate graphical models with held-out likelihood and simulation",
    ],
    "lesson_topics": [
        (
            "Graph representations",
            "A graph G = (V, E) represents random variables as nodes and direct interactions as edges, with directed edges encoding conditional dependence on parents and undirected edges encoding symmetric interaction.",
            "Choosing directed versus undirected determines which factorisation and which independence statements the model can represent.",
            "A graph is a statistical assumption rather than a picture of observed correlation, and a learned edge is not automatically a causal effect.",
        ),
        (
            "Bayesian networks",
            "A Bayesian network factorises a joint distribution as p(x) = Π_i p(x_i | pa_i) over a directed acyclic graph, so each node's distribution depends only on its parents.",
            "It compresses a joint distribution into local conditionals, making inference and sampling tractable in diagnosis and risk assessment.",
            "The DAG's direction encodes conditional independence claims, not necessarily time order or causation, and reversing an edge changes the factorisation.",
        ),
        (
            "Markov random fields",
            "A Markov random field defines a joint distribution over an undirected graph through clique potentials, p(x) ∝ Π_C ψ_C(x_C), so the graph encodes conditional independencies through node separation.",
            "It suits spatial and relational data such as image segmentation and lattice models where influence is symmetric.",
            "Potentials are not probabilities and need not sum to one, and the normalising constant Z is generally intractable.",
        ),
        (
            "Conditional independence",
            "Variables X and Y are conditionally independent given Z when p(x,y|z) = p(x|z)p(y|z), and in a DAG this is read by d-separation: every path between X and Y is blocked by a conditioned non-collider or an unconditioned collider.",
            "It justifies dropping variables from a model and explains why conditioning on a collider can create dependence.",
            "Marginal and conditional independence can reverse, so adding a variable can either remove or introduce an association.",
        ),
        (
            "Factor graphs",
            "A factor graph is a bipartite graph of variable nodes and factor nodes representing p(x) ∝ Π_a f_a(x_{N(a)}), which makes the message-passing structure explicit.",
            "It is the standard representation for decoding, constraint satisfaction and probabilistic programs where factors couple subsets of variables.",
            "A factor graph is not unique for a distribution, and the chosen factorisation changes the complexity of inference.",
        ),
        (
            "Message passing",
            "Message passing computes marginals by sending functions along edges, and the sum-product algorithm computes exact marginals on trees in two passes.",
            "It underlies belief propagation, Kalman filtering and the forward-backward algorithm for hidden Markov models.",
            "On graphs with cycles message passing is not guaranteed to converge and may return overconfident marginals.",
        ),
        (
            "Belief propagation",
            "Belief propagation iterates sum-product messages, converging to exact marginals on trees, while loopy belief propagation is an approximation whose fixed point depends on the update schedule.",
            "It is used for error-correcting codes, stereo vision and sequence models where exact inference is too costly.",
            "Loopy BP's convergence is not monotone and its fixed point can be a poor approximation, so damping and scheduling are substantive choices.",
        ),
        (
            "Variational inference on graphs",
            "Variational inference on a graph optimises a tractable q, such as a mean-field or structured factorisation, by maximising the ELBO, which equals log p(x) minus KL(q||p).",
            "It scales to large graphical models, and structured families can capture dependencies that mean-field discards.",
            "Mean-field underestimates posterior variance and can settle in a local optimum, so a higher ELBO does not imply a better calibrated posterior.",
        ),
        (
            "Structure learning",
            "Structure learning estimates the graph from data by scoring DAGs with penalised likelihood or by conditional independence tests, over a search space that is super-exponential in the number of nodes.",
            "It discovers plausible dependence structures in genomics, epidemiology and fault diagnosis.",
            "Many DAGs are Markov equivalent and indistinguishable from observational data, so a single returned graph conceals the equivalence class.",
        ),
        (
            "Causal graphs",
            "A causal DAG encodes assumptions about which variables cause which, and the backdoor criterion identifies covariate sets sufficient to adjust for confounding of X on Y.",
            "It is used to decide what to adjust for and to reveal that some effects are not identifiable from observational data.",
            "A graph learned from data cannot establish causal direction, and adjusting for every available covariate can open collider paths and increase bias.",
        ),
        (
            "Latent variable models",
            "Latent variable models introduce unobserved variables to explain dependence among observed ones, as in factor analysis, mixtures and hidden Markov models, with the marginal likelihood integrating over the latents.",
            "They handle measurement error, clustering and sequential state, and EM or variational methods fit them.",
            "Latent variables are identified only up to transformations, and naming a dimension after its largest loading is not validation.",
        ),
        (
            "Evaluation",
            "Graphical-model evaluation combines held-out predictive log-likelihood, calibration checks and structural recovery against a known ground truth in simulation.",
            "Held-out likelihood and posterior predictive checks reveal overfitting, while simulation benchmarks assess whether structure learning recovers the true graph.",
            "Evaluating only training log-likelihood rewards complexity, and comparing models with different latent dimensions by unpenalised likelihood is invalid.",
        ),
    ],
    "references": [
        {"title": "Probabilistic Machine Learning: An Introduction (free book)", "url": "https://probml.github.io/pml-book/book1.html"},
        {"title": "Graphical Models, Exponential Families, and Variational Inference (free PDF)", "url": "https://people.eecs.berkeley.edu/~wainwrig/Papers/WaiJor08_FTML.pdf"},
        {"title": "pgmpy documentation", "url": "https://pgmpy.org/"},
        {"title": "Stanford CS228 probabilistic graphical models course notes (free)", "url": "https://ermongroup.github.io/cs228-notes/"},
    ],
    "capstone": {
        "title": "An inference engine on a small network",
        "brief": "Specify a small graphical model for a real diagnostic or spatial problem, implement exact inference and a variational approximation, and compare marginals, calibration and runtime on simulated and held-out data.",
        "deliverables": [
            "A documented graph and factorisation with its independence claims",
            "Exact inference on a tree or low-treewidth subgraph",
            "A variational approximation with convergence diagnostics",
            "An evaluation of accuracy, calibration and runtime",
        ],
        "rubric": [
            "The graph's independence statements are stated correctly",
            "Exact and approximate results are compared quantitatively",
            "The cost of the approximation is characterised",
            "Causal claims are not inferred from a statistical graph",
        ],
    },
    "notebook_title": "Graphical models and inference",
}
