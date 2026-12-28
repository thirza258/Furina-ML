"""Course 49: Prescriptive Analytics.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 49,
    "id": "prescriptive-analytics",
    "title": "Prescriptive Analytics",
    "level": "Expert",
    "track": "Machine learning",
    "description": (
        "Moving from prediction to action: decision theory, utility, optimisation under uncertainty and the "
        "evaluation of policies before and after deployment. The course covers linear, integer and stochastic "
        "programming, simulation, robust and multi-objective decisions, value of information and the human "
        "systems in which recommendations are used."
    ),
    "prerequisites": [
        "Probability, statistical inference and optimisation basics.",
        "Machine learning for prediction and evaluation.",
        "Ability to formulate and solve a mathematical program.",
    ],
    "prerequisite_courses": [
        "probability-fundamentals",
        "feature-engineering",
        "advanced-statistical-modeling",
        "business-analytics",
    ],
    "outcomes": [
        "Formulate a decision problem with explicit actions, uncertainty and utility",
        "Solve linear, integer and stochastic programs and interpret their solutions",
        "Quantify the value of information and the cost of robustness",
        "Evaluate a deployed policy without confusing luck with decision quality",
    ],
    "lesson_topics": [
        (
            "Decision theory",
            "Decision theory formalises choice under uncertainty as maximising expected utility over actions a ∈ A, with the expectation taken over a probability model p(y | a, x) of outcomes.",
            "It separates the probability model from the value judgment, making both assumptions available for audit and challenge.",
            "Maximising an outcome under a point prediction ignores uncertainty, and an action that is optimal under the model can be catastrophic under a plausible alternative.",
        ),
        (
            "Utility",
            "A utility function encodes preferences over outcomes, and under the axioms of completeness, transitivity, continuity and independence it is unique only up to a positive affine transformation.",
            "Risk aversion is represented by a concave utility, and the curvature determines how much a decision-maker will pay to avoid variance.",
            "Treating money as linear utility is not a neutral default, because the function embodies whose preferences and which time horizon are being optimised.",
        ),
        (
            "Optimisation under uncertainty",
            "Optimisation under uncertainty chooses an action before outcomes are realised, optimising an expectation, a risk measure or a chance constraint according to an explicit decision criterion.",
            "Inventory, pricing, capacity and portfolio decisions are made before demand or returns are known.",
            "Substituting the mean scenario for the distribution, the flaw of averages, can yield a decision that is infeasible or inferior in every realised scenario.",
        ),
        (
            "Linear programming",
            "A linear program minimises a linear objective subject to linear equality and inequality constraints, solved by simplex or interior-point methods, with an optimum at a vertex when one exists.",
            "Resource allocation, blending, transportation and scheduling relaxations are naturally linear programs.",
            "Rounding a continuous LP solution to integer values can violate constraints and be far from the optimal integer plan.",
        ),
        (
            "Integer programming",
            "An integer program restricts some or all variables to integers, and branch-and-bound proves optimality by combining LP relaxation bounds with branching on fractional variables; many such problems are NP-hard.",
            "Scheduling, facility location, routing and assignment require indivisible decisions that linear programs cannot represent.",
            "A solver's optimal status can mean optimal within a gap tolerance rather than exactly, and a model missing a necessary constraint returns an infeasible or absurd plan.",
        ),
        (
            "Stochastic optimisation",
            "Stochastic programming represents uncertainty through scenarios and optimises expected cost, either as one large program or through sample average approximation and decomposition.",
            "Two-stage models choose here-and-now capacity and then recourse actions after uncertainty resolves, as in power procurement and disaster relief.",
            "Scenario generation that ignores correlation or tail events produces an objective that is precise about the wrong distribution.",
        ),
        (
            "Simulation for decisions",
            "Discrete-event and Monte Carlo simulation evaluate a policy by sampling outcomes, with precision improving as 1/sqrt(N), so variance reduction and common random numbers matter.",
            "It evaluates queueing, inventory and risk policies that have no tractable closed form.",
            "Using simulation output as ground truth without validating the simulator against data, or reporting one run without Monte Carlo error, overstates confidence.",
        ),
        (
            "Robust decisions",
            "Robust optimisation chooses an action that performs acceptably for every realisation in an uncertainty set, trading expected performance for a worst-case guarantee.",
            "It is used when the distribution is unknown or tail losses are unacceptable, such as supply-chain disruption planning.",
            "An oversized uncertainty set makes every action look equally bad, and a robust model chosen without data can be far more conservative than the decision warrants.",
        ),
        (
            "Value of information",
            "The expected value of perfect information is the difference between expected utility when the uncertain quantity is revealed and expected utility without it, and it upper-bounds what should be paid to learn.",
            "It prioritises experiments, surveys and sensors by how much the decision could improve.",
            "EVPI values perfect information and overstates an imperfect study, and a positive EVPI does not establish that the study is affordable or feasible.",
        ),
        (
            "Multi-objective decisions",
            "Multi-objective decisions seek Pareto-efficient actions, where no objective can improve without worsening another, and a scalarisation or explicit preference model selects among them.",
            "It is used for cost versus accuracy, fairness versus profit and speed versus risk.",
            "Weighted sums cannot reach points on a non-convex Pareto frontier, and the weights are value judgments that must be stated rather than buried in code.",
        ),
        (
            "Human-in-the-loop decisions",
            "Human-in-the-loop systems combine algorithmic recommendations with human judgement, and their performance depends on how information, incentives and accountability are designed.",
            "It is used in clinical triage, credit review and content moderation, where stakes or ambiguity require escalation.",
            "Automation bias makes reviewers defer to a confident model, so a human check without disagreement incentives becomes a rubber stamp.",
        ),
        (
            "Evaluating decisions",
            "Decision evaluation uses realised outcomes, counterfactual estimates or policy value on held-out data, and it must account for the policy's effect on the data it later observes.",
            "Off-policy evaluation and controlled experiments assess policies before deployment, with overlap diagnostics to check that the logged data can support the comparison.",
            "Judging a decision only by its realised outcome rewards luck, because a sound decision can have a bad outcome and a reckless one can succeed.",
        ),
    ],
    "ethical_note": (
        "Prescriptive systems allocate scarce resources and can deny or grant opportunities; document the "
        "objective, whose utility it represents, the constraints and the appeal path, and test for disparate "
        "impact before deployment."
    ),
    "references": [
        {"title": "Algorithms for Decision Making (free book)", "url": "https://algorithmsbook.com/"},
        {"title": "Convex Optimization (Boyd and Vandenberghe, free PDF)", "url": "https://web.stanford.edu/~boyd/cvxbook/"},
        {"title": "Reinforcement Learning: An Introduction (free book)", "url": "http://incompleteideas.net/book/the-book-2nd.html"},
        {"title": "SciPy optimisation documentation", "url": "https://docs.scipy.org/doc/scipy/reference/optimize.html"},
    ],
    "capstone": {
        "title": "A decision model with an uncertainty audit",
        "brief": "Formulate a real allocation or scheduling decision as a mathematical program, estimate its uncertainty from data, and compare expected-value, stochastic, robust and simple heuristic policies under simulation, including the value of information and the effect of a wrong objective.",
        "deliverables": [
            "A decision model with actions, constraints, uncertainty and utility stated separately",
            "Solutions under expected-value, stochastic and robust formulations",
            "A simulation comparison with Monte Carlo error",
            "An ethical review of the objective and its distributional effects",
        ],
        "rubric": [
            "The objective is justified rather than inherited from the data",
            "Uncertainty is represented and propagated correctly",
            "Policy comparisons account for simulation noise",
            "Distributional and ethical consequences are examined",
        ],
    },
    "notebook_title": "From prediction to decision",
}
