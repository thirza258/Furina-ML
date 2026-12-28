"""Course 37: Statistical Learning Theory.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 37,
    "id": "statistical-learning-theory",
    "title": "Statistical Learning Theory",
    "level": "Expert",
    "track": "Research",
    "description": (
        "The mathematical foundations of when and why learning from data generalises: empirical risk, "
        "concentration, capacity, uniform convergence and stability. The course connects each bound to the "
        "assumptions it needs and to the design choices it can and cannot justify, with attention to modern "
        "overparameterised models that classical theory describes poorly."
    ),
    "prerequisites": [
        "Calculus, linear algebra and real analysis at undergraduate level.",
        "Probability Fundamentals and Statistics Fundamentals or equivalent.",
        "Comfort reading proofs and manipulating expectations and inequalities.",
    ],
    "prerequisite_courses": [
        "mathematics-for-data-science",
        "probability-fundamentals",
        "statistics-fundamentals",
        "advanced-statistical-modeling",
    ],
    "outcomes": [
        "Derive the bias-variance decomposition and explain its loss-specific limits",
        "State and compare VC, Rademacher and stability-based generalisation bounds",
        "Explain uniform convergence and why pointwise convergence is insufficient for learning",
        "Judge when a theoretical guarantee applies to a practical model and when it is silent",
    ],
    "lesson_topics": [
        (
            "Empirical risk",
            "For a loss ℓ and a sample (x_i, y_i) drawn i.i.d. from P, the empirical risk is the average loss R̂_n(f) = (1/n) Σ ℓ(f(x_i), y_i), an unbiased but random estimate of the population risk R(f) = E_P[ℓ(f(X), Y)].",
            "Training minimises R̂_n over a hypothesis class, but the gap between R̂_n and R depends on the class and the loss's range, so it must be bounded rather than assumed small.",
            "Reporting R̂_n as an estimate of future risk after selecting the model on the same sample ignores the optimiser's bias and makes the estimate optimistically low.",
        ),
        (
            "Loss functions",
            "A loss function maps a prediction and outcome to a real cost, and its conditional risk minimiser is the Bayes predictor: squared loss yields E[Y|X], absolute loss a conditional median and 0-1 loss a conditional mode.",
            "The loss encodes which errors matter, so an asymmetric cost such as underpricing a loan should be built into the objective rather than left implicit in squared error.",
            "Minimising a surrogate such as logistic loss is not the same as minimising 0-1 loss, and the two can select different classifiers when class-conditional distributions overlap.",
        ),
        (
            "Generalisation",
            "Generalisation is the property that a function selected from data performs nearly as well on new draws from P as on the training sample, a statement that requires an assumption linking the sample to the population.",
            "Cross-validation estimates generalisation for a fixed procedure, while a learning-theory bound explains why a procedure generalises at all; the two answer different questions.",
            "A small train-test gap on one split does not establish generalisation to a shifted population, because the i.i.d. assumption, not only sample size, underwrites the claim.",
        ),
        (
            "Training error versus test error",
            "Training error is the average loss on the data used to fit, and test error is the average loss on data not used in fitting, with the expected gap driven by selection over the hypothesis class rather than by the optimiser alone.",
            "Holding out data before any step that learns parameters, including scaling and feature selection, is required for test error to remain an unbiased estimate.",
            "Tuning hyperparameters on the test set turns it into a validation set and biases the reported error downward, often by more than the differences between competing models.",
        ),
        (
            "Bias-variance decomposition",
            "For squared loss at a fixed input x, expected prediction error decomposes into irreducible noise σ², squared bias (E[f̂(x)] − f(x))² and variance E[(f̂(x) − E f̂(x))²], with expectations over training sets.",
            "The decomposition explains why unregularised deep trees trade low bias for high variance and why averaging randomised trees reduces the variance term.",
            "The decomposition is pointwise and loss-specific, so invoking the trade-off does not justify the same conclusion for 0-1 loss or for nonlinear estimators whose bias and variance are not additive.",
        ),
        (
            "Capacity",
            "Capacity describes how large or flexible a hypothesis class is, measured by combinatorial quantities such as VC dimension or scale-sensitive quantities such as covering numbers and Rademacher complexity.",
            "Capacity control through architectural constraints, norm penalties or early stopping determines whether a model can fit noise, though modern overparameterised networks show that raw parameter count is a poor capacity measure.",
            "Equating capacity with parameter count fails for regularised models, where an enormous parameter space can have small effective capacity and still generalise.",
        ),
        (
            "VC dimension",
            "The VC dimension of a binary classifier class is the largest number of points that can be labelled in all 2^m ways by some member of the class, and for linear classifiers in R^d it is d+1.",
            "A finite VC dimension implies uniform convergence of empirical to population risks and yields distribution-free bounds at rate O(sqrt(VC/n)).",
            "VC bounds are worst-case and loose for real networks, so a bound above one does not prove failure and a small observed error does not prove success.",
        ),
        (
            "Rademacher complexity",
            "The empirical Rademacher complexity of a class is E_σ[sup_f (1/n) Σ σ_i f(x_i)] with independent Rademacher signs σ_i, measuring how well the class fits random noise on the given sample.",
            "Rademacher bounds are data-dependent and scale with observed inputs, which makes them tighter than VC bounds for margin-based methods such as kernel machines and neural networks.",
            "A small Rademacher complexity for one sample does not bound population complexity, and the bound requires the class to be fixed independently of the Rademacher draws.",
        ),
        (
            "Uniform convergence",
            "Uniform convergence holds when sup_f |R̂_n(f) − R(f)| converges to zero in probability over the class, so one sample controls every candidate simultaneously rather than each fixed function separately.",
            "It is the step that lets an algorithm choose the empirical minimiser and still inherit a population-risk guarantee, and it fails when the class grows with n faster than the data can support.",
            "Pointwise convergence for each fixed f is much weaker and does not control the function selected after seeing the data, which is exactly what learning does.",
        ),
        (
            "Regularisation",
            "Regularisation adds a penalty Ω(f) to the empirical objective, equivalently imposing a prior or a constraint, and controls capacity by making complex functions costly rather than forbidden.",
            "Tikhonov penalties such as weight decay stabilise ill-posed inverse problems, while sparsity penalties such as the l1 norm perform selection and yield non-differentiable objectives requiring proximal methods.",
            "Regularisation strength is a hyperparameter that must be selected on data not used for reporting, and changing feature scaling without rescaling the penalty changes which functions are favoured.",
        ),
        (
            "Algorithmic stability",
            "Algorithmic stability bounds how much the learned function changes when one training point is replaced, and uniform stability of order 1/n implies generalisation without reference to the capacity of the class.",
            "Stability explains why strongly convex regularised risk minimisers generalise and gives a route to bounds for stochastic algorithms that are not empirical risk minimisers.",
            "Stability bounds are typically vacuous for modern non-convex training unless the algorithm is randomised or averaged, and their constants can hide a dependence on dimension.",
        ),
        (
            "What theory does and does not promise",
            "Learning theory provides upper bounds on excess risk under stated assumptions, not point predictions about a fitted model's test performance nor a guarantee that a chosen architecture is optimal.",
            "Read a bound as a statement about rates and dependencies, such as how error scales with n, dimension and margin, and use it to guide design rather than to certify a deployment.",
            "Treating a bound above one, or an assumption such as bounded loss that fails for heavy-tailed data, as evidence that a method is unsound confuses a limitation of the analysis with a limitation of the method.",
        ),
    ],
    "references": [
        {"title": "Understanding Machine Learning: From Theory to Algorithms (free book)", "url": "https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/"},
        {"title": "Foundations of Machine Learning (free book)", "url": "https://cs.nyu.edu/~mohri/mlbook/"},
        {"title": "The Elements of Statistical Learning, chapter 7 (free PDF)", "url": "https://hastie.su.domains/ElemStatLearn/"},
    ],
    "capstone": {
        "title": "A bound under test",
        "brief": "Choose a hypothesis class with a computable capacity measure, derive a generalisation bound for it, and empirically compare the bound with held-out risk across sample sizes and regularisation strengths, documenting where the bound is informative and where it is vacuous.",
        "deliverables": [
            "A derivation of the bound with every assumption stated explicitly",
            "A simulation study of held-out risk versus n, dimension and regularisation",
            "A written comparison of predicted rates with observed slopes",
            "A discussion of which assumptions fail and how the failure affects the conclusion",
        ],
        "rubric": [
            "The derivation is correct and self-contained",
            "The experiment separates capacity from sample size",
            "Observed scaling is compared quantitatively, not only visually",
            "Limitations of the bound are stated without overclaiming",
        ],
    },
    "notebook_title": "Generalisation bounds in practice",
}
