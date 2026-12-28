"""Course 2: Mathematics for Data Science.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 2,
    "id": "mathematics-for-data-science",
    "title": "Mathematics for Data Science",
    "level": "Fundamental",
    "track": "Foundations",
    "description": (
        "The mathematics that makes statistical methods legible: functions, logarithms, vectors, matrices, "
        "summation notation and the geometry of least squares. The course emphasises interpreting formulas "
        "rather than memorising derivations."
    ),
    "prerequisites": ["High-school algebra.", "Comfort with fractions and basic graph reading."],
    "prerequisite_courses": ["introduction-to-data-science"],
    "outcomes": [
        "Read and manipulate summation and function notation",
        "Explain why logarithms turn multiplicative change into additive change",
        "Perform basic vector and matrix operations and interpret their geometry",
        "Recognise least squares as a projection and connect it to residuals",
    ],
    "lesson_topics": [
        ("Functions and notation", "A function maps each input to exactly one output, and statistics uses functions to describe how quantities depend on one another.", "Reading f(x) and summation notation lets you follow a formula in a paper without guessing what each symbol means.", "Confusing the function's output with its input leads to reversed interpretations of slopes and rates.",),
        ("Linear functions and rates", "A linear function changes by a constant amount per unit change in its input, and its slope is that rate.", "Comparing a regression slope with a difference in group means requires checking that both describe the same units and population.", "A large slope does not imply a strong relationship; the scatter around the line matters.",),
        ("Exponential growth and logarithms", "A logarithm is the inverse of exponentiation and converts multiplicative ratios into additive differences.", "Log-transforming a skewed positive variable often makes its distribution easier to describe and its coefficients interpretable as proportional changes.", "Taking logs of zero or negative values is undefined; adding a constant changes the model and must be reported.",),
        ("Vectors and distance", "A vector is an ordered list of numbers, and distance measures how far apart two vectors are.", "Feature vectors let a model compare observations, and the choice of distance changes which observations count as similar.", "Using Euclidean distance on unscaled variables lets the largest-unit column dominate.",),
        ("Matrices and transformations", "A matrix is a rectangular array that represents a linear transformation or a table of coefficients.", "Matrix multiplication expresses linear regression predictions, rotations, and the composition of transformations.", "Multiplying matrices in the wrong order changes the result; dimensions must be compatible.",),
        ("Summation and weighted averages", "Summation notation accumulates terms, and a weighted average replaces equal weights with values that reflect importance or precision.", "Weighting survey responses by population size produces a different estimate than an unweighted average, and the design determines which is appropriate.", "Weights that are not normalised can make an average fall outside the range of the data.",),
        ("Derivatives and optimisation intuition", "A derivative describes the instantaneous rate of change of a function, and setting it to zero locates many optima.", "Gradient descent follows the negative derivative to reduce a loss; the learning rate controls the step size.", "A zero derivative can be a maximum or a saddle point, not necessarily a minimum.",),
        ("Probability notation", "Probability notation assigns numbers between zero and one to events and uses conditional notation to describe information.", "Writing P(outcome | group) forces you to state which population and condition a rate refers to.", "Reversing P(A|B) and P(B|A) is the prosecutor's fallacy and changes conclusions about individuals.",),
        ("Expectation and variance algebra", "Expectation is a probability-weighted average, and variance measures squared deviation from it.", "The variance of a sum is not the sum of variances unless the terms are uncorrelated, which matters for combining estimates.", "Assuming independence without justification understates uncertainty.",),
        ("Least squares and residuals", "Least squares chooses coefficients that minimise the sum of squared residuals, the vertical distances from observations to the fitted line.", "Residual plots reveal curvature and unequal variance that a single slope hides.", "Minimising squared error makes the fit sensitive to extreme points; robust alternatives may be appropriate.",),
        ("Geometry of correlation", "Correlation is the cosine of the angle between centred, scaled variable vectors.", "This geometry explains why correlation is bounded, why it ignores units, and why it measures linear rather than general association.", "A correlation of zero does not mean independence; a non-linear relationship can have zero linear correlation.",),
        ("Reading a formula in a paper", "Reading a formula means identifying the quantities, their indices, the operation and the assumptions behind it.", "Rewriting a formula in words and checking each symbol against the text prevents silent misreading.", "Assuming a symbol means the same thing across papers leads to incorrect comparisons of estimates.",),
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "Mathematics for Machine Learning (free book)", "url": "https://mml-book.github.io/"},
        {"title": "NumPy linear algebra documentation", "url": "https://numpy.org/doc/stable/reference/routines.linalg.html"},
    ],
    "capstone": None,
    "notebook_title": "Mathematics for data science",
}
