"""Course 44: Advanced Optimization.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 44,
    "id": "advanced-optimization",
    "title": "Advanced Optimization",
    "level": "Expert",
    "track": "Research",
    "description": (
        "The optimisation theory behind modern statistical estimation: convexity, duality, constrained optimality "
        "and the first- and second-order algorithms used when objectives are large, noisy or nonsmooth. The course "
        "connects convergence guarantees to the assumptions that make them true and to statistical estimators that "
        "depend on them."
    ),
    "prerequisites": [
        "Multivariable calculus, linear algebra and real analysis.",
        "Probability and statistical estimation.",
        "Programming for implementing iterative algorithms.",
    ],
    "prerequisite_courses": [
        "mathematics-for-data-science",
        "statistical-learning-theory",
        "advanced-statistical-modeling",
    ],
    "outcomes": [
        "Verify convexity and derive dual problems",
        "Apply KKT conditions to constrained statistical problems",
        "Select proximal, stochastic or second-order methods from problem structure",
        "State and check the assumptions behind convergence rates",
    ],
    "lesson_topics": [
        (
            "Convex sets and functions",
            "A set is convex when it contains every segment between its points, and a function is convex when f(λx + (1−λ)y) ≤ λf(x) + (1−λ)f(y) on a convex domain, which implies every local minimum is global.",
            "Convexity turns an optimisation problem into one with reliable algorithms and certificates, as in lasso, logistic regression and support vector machines.",
            "A function can look convex on a plot while failing the definition in a region that matters, and non-convexity is not cured by using a convex solver.",
        ),
        (
            "Duality",
            "The Lagrangian dual maximises the infimum of the Lagrangian over primal variables, giving a lower bound on the primal optimum that equals it under strong duality, guaranteed for convex problems satisfying a constraint qualification.",
            "Duality supplies certificates of optimality, sensitivity prices and dual formulations such as the SVM dual.",
            "Weak duality always holds but strong duality does not, and a positive duality gap indicates either non-convexity or a violated qualification condition.",
        ),
        (
            "KKT conditions",
            "The Karush-Kuhn-Tucker conditions require primal feasibility, dual feasibility, complementary slackness and stationarity of the Lagrangian for a local optimum under constraint qualifications.",
            "They characterise solutions of constrained estimation problems and underlie active-set and interior-point algorithms.",
            "KKT conditions are necessary but not sufficient without convexity, and complementary slackness says nothing about which inactive constraints are nearly active.",
        ),
        (
            "Constrained optimisation",
            "Constrained optimisation locates an optimum over a feasible set defined by equalities and inequalities, using projections, penalties or barrier methods when the constraint set is simple or structured.",
            "Constraints encode physical limits, budgets, fairness requirements and calibration conditions that a penalty alone cannot enforce exactly.",
            "Penalty methods only satisfy constraints in the limit, and projecting onto a non-convex feasible set can destroy the convergence guarantees of the underlying method.",
        ),
        (
            "Proximal methods",
            "Proximal methods minimise a smooth term plus a nonsmooth regulariser by iterating x_{k+1} = prox_{ηg}(x_k − η∇f(x_k)), where the proximal operator solves a small strongly convex subproblem.",
            "They handle l1, group and total-variation penalties while retaining convergence guarantees for composite objectives.",
            "The proximal operator must be computed accurately for the stated penalty, and using a generic solver inside each step can erase the method's advantage.",
        ),
        (
            "Coordinate descent",
            "Coordinate descent updates one block of variables at a time while holding the others fixed, and it converges for convex separable problems under conditions such as strong convexity or unique minimisers per block.",
            "It is highly effective for lasso and generalised linear models with sparse design matrices.",
            "Cyclic coordinate descent can stall on nonseparable nonsmooth problems, and random or greedy selection changes the convergence behaviour.",
        ),
        (
            "Stochastic gradients",
            "Stochastic gradient descent uses an unbiased mini-batch estimate of the gradient and converges at rate O(1/k) for strongly convex objectives with decaying step sizes, with variance controlled by batch size and averaging.",
            "It is the workhorse for large-scale and streaming estimation, where each pass over the data is expensive.",
            "A constant step size leaves a noise floor proportional to the gradient variance, and reporting the last iterate as if it were the optimum ignores that floor.",
        ),
        (
            "Acceleration",
            "Nesterov acceleration combines the current gradient step with an extrapolated point and improves the convergence rate for smooth convex objectives from O(1/k) to O(1/k²).",
            "It is used in large-scale convex regression and in proximal variants for sparse recovery.",
            "Acceleration is not monotone, so the objective can rise between iterates, and the momentum parameter depends on the objective's strong-convexity constant being known or estimated.",
        ),
        (
            "Second-order methods",
            "Second-order methods use curvature information through the Hessian or a quasi-Newton approximation, giving local quadratic convergence near an optimum for smooth strongly convex objectives.",
            "They reduce iteration counts for ill-conditioned problems, and limited-memory BFGS makes them feasible when the Hessian is too large to store.",
            "Forming and inverting a Hessian costs O(p³), and for stochastic objectives the Hessian estimate can be too noisy for the convergence theory to apply.",
        ),
        (
            "Nonsmooth optimisation",
            "Nonsmooth objectives require subgradients, proximal operators or smoothing, because the gradient may not exist at the optimum and a subgradient method can converge arbitrarily slowly.",
            "It covers l1 regularisation, quantile regression, hinge loss and constrained problems with active constraints.",
            "A subgradient is not a descent direction in general, so combining subgradient steps with a line search based on the directional derivative can fail.",
        ),
        (
            "Optimisation for statistics",
            "Statistical optimisation must account for the fact that the objective is random: the relevant guarantee is excess risk or parameter error, not only the optimisation gap on the observed sample.",
            "It connects early stopping, regularisation and algorithm stability to generalisation, and explains why a perfectly optimised empirical risk can overfit.",
            "Converging the training objective to machine precision can harm test performance, and an optimisation guarantee does not imply a statistical one without a uniform-convergence or stability argument.",
        ),
        (
            "Convergence rates",
            "A convergence rate describes how fast an algorithm's error decreases with iterations under assumptions such as L-smoothness, μ-strong convexity or bounded gradient noise, and the constants depend on condition number L/μ.",
            "Rates guide the choice between first-order, accelerated and second-order methods and predict the iteration budget needed for a target accuracy.",
            "A rate that assumes strong convexity can be meaningless for a flat or non-convex objective, and comparing rates without matching assumptions is not a fair comparison.",
        ),
    ],
    "references": [
        {"title": "Convex Optimization (Boyd and Vandenberghe, free PDF)", "url": "https://web.stanford.edu/~boyd/cvxbook/"},
        {"title": "EE364b Convex Optimization II lecture notes (free)", "url": "https://web.stanford.edu/class/ee364b/lectures.html"},
        {"title": "SciPy optimisation documentation", "url": "https://docs.scipy.org/doc/scipy/reference/optimize.html"},
        {"title": "Mathematics for Machine Learning (free book)", "url": "https://mml-book.github.io/"},
    ],
    "capstone": {
        "title": "An algorithm comparison under matched assumptions",
        "brief": "Implement gradient descent, accelerated gradient descent and a proximal method for a sparse regression problem, then measure iteration and wall-clock cost to a target accuracy across condition numbers and regularisation strengths, verifying the predicted rates.",
        "deliverables": [
            "A derivation of each method's convergence rate and assumptions",
            "A benchmark across condition numbers and penalty strengths",
            "Empirical rate estimates compared with theory",
            "A recommendation tied to problem structure and budget",
        ],
        "rubric": [
            "Assumptions are checked rather than assumed",
            "Comparisons use matched stopping criteria and budgets",
            "Empirical rates are estimated rigorously",
            "The recommendation follows from the measurements",
        ],
    },
    "notebook_title": "Optimisation algorithms in practice",
}
