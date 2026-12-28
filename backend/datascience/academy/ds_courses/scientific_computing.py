"""Course 48: Scientific Computing.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 48,
    "id": "scientific-computing",
    "title": "Scientific Computing",
    "level": "Expert",
    "track": "Research",
    "description": (
        "The numerical foundations of computational science: floating-point arithmetic, conditioning and "
        "stability, sparse linear algebra, spectral methods, parallelism and random number generation. The "
        "course treats validation of scientific code as a first-class skill, demonstrated through convergence "
        "studies and manufactured solutions."
    ),
    "prerequisites": [
        "Calculus, linear algebra and ordinary differential equations.",
        "Programming in Python, including NumPy.",
        "Basic numerical analysis is helpful but not required.",
    ],
    "prerequisite_courses": [
        "mathematics-for-data-science",
        "numpy-fundamentals",
        "python-for-data-science",
    ],
    "outcomes": [
        "Analyse floating-point error and distinguish conditioning from stability",
        "Choose sparse representations and solvers for a structured problem",
        "Design reproducible numerical experiments with convergence checks",
        "Validate scientific code against analytic and manufactured solutions",
    ],
    "lesson_topics": [
        (
            "Floating point",
            "IEEE 754 floating-point numbers have finite precision, with machine epsilon near 2.2e-16 for binary64, a subnormal range, and rounding at every operation that produces a relative error no larger than half an ulp.",
            "Understanding representation explains why 0.1 + 0.2 is not 0.3 and why accumulating millions of small values loses accuracy.",
            "Comparing floating-point results with == is unreliable, and assuming increasing precision always improves an answer ignores the cost of cancellation.",
        ),
        (
            "Numerical stability",
            "An algorithm is numerically stable when the computed result is the exact result of a nearby problem, with relative error bounded by a modest factor times machine epsilon.",
            "Stable recurrences and pivoting keep small input errors from being amplified, as in Gaussian elimination with partial pivoting.",
            "Stability is a property of the algorithm, not the problem, and a stable method can still return a poor answer for an ill-conditioned problem.",
        ),
        (
            "Conditioning",
            "The condition number of a problem measures the relative change in the solution per relative change in the input; for a linear system it is κ(A) = ||A|| ||A⁻¹|| in a chosen norm.",
            "It predicts how many digits of the solution can be trusted and whether a solver needs higher precision.",
            "A large condition number does not mean the algorithm is wrong, and a small residual does not imply a small solution error when the system is ill-conditioned.",
        ),
        (
            "Sparse matrices",
            "A sparse matrix stores only its nonzero entries, using formats such as CSR for row access, CSC for column access and COO for assembly, with memory proportional to the number of nonzeros.",
            "Finite-difference, finite-element and graph problems produce matrices with millions of rows but only a few nonzeros per row.",
            "Converting formats inside an inner loop destroys performance, and factorising a sparse matrix can create far more nonzeros than the original through fill-in.",
        ),
        (
            "Linear solvers",
            "Direct solvers factorise a matrix into triangular systems, while iterative solvers such as conjugate gradient for symmetric positive definite systems and GMRES for general systems approach the solution through repeated matrix-vector products.",
            "Iterative methods exploit sparsity and matrix-free operators, while direct methods are robust for small or dense problems and repeated right-hand sides.",
            "Conjugate gradient requires symmetry and positive definiteness, and an iterative solver stopped on an absolute residual tolerance can return a solution with large relative error.",
        ),
        (
            "Eigenproblems",
            "Eigenvalue problems seek vectors v and scalars λ with Av = λv, and the choice of algorithm depends on symmetry, the part of the spectrum required and whether the matrix is sparse.",
            "Power iteration finds the dominant eigenpair, Lanczos and Arnoldi methods compute extremal eigenpairs of sparse matrices, and dense QR handles small symmetric problems.",
            "The eigenvectors of a non-symmetric matrix need not be orthogonal, and eigenvalue condition numbers can be enormous even when the matrix is well-conditioned for solving.",
        ),
        (
            "FFT intuition",
            "The fast Fourier transform computes the discrete Fourier transform in O(n log n) instead of O(n²) by recursively combining even and odd samples, exploiting periodicity and symmetry.",
            "It accelerates convolution, spectral derivatives and signal filtering, and the convolution theorem turns a costly convolution into pointwise multiplication.",
            "Circular convolution from the DFT differs from linear convolution unless the signal is zero-padded, and sampling below the Nyquist rate aliases frequencies irreversibly.",
        ),
        (
            "Parallel computing",
            "Parallel computing divides work across processing units, and its speedup is bounded by Amdahl's law, which limits gains from the serial fraction, and by communication and synchronisation overhead.",
            "Shared-memory threads, distributed processes and GPU kernels each suit different granularities of scientific workload.",
            "A parallel program with a race condition can pass tests and produce wrong results intermittently, and parallel reductions change the order of floating-point summation and therefore the result.",
        ),
        (
            "Random number quality",
            "A pseudo-random generator produces a deterministic sequence with a finite period and statistical structure, and parallel use requires independent streams rather than one seed per worker.",
            "PCG, Philox and counter-based generators provide reproducible, high-quality streams for simulation and randomised algorithms.",
            "Seeding each parallel worker with a consecutive integer can create correlated streams, and a generator's period can be exhausted by a long simulation.",
        ),
        (
            "Simulation design",
            "A simulation study specifies the estimand, data-generating process, algorithm, performance metric and replication count before running, so its results answer a defined question.",
            "Well-designed simulations compare estimators across realistic conditions and report Monte Carlo standard errors.",
            "Running one replicate per configuration and reading the winning condition confounds Monte Carlo noise with method performance.",
        ),
        (
            "Numerical experiments",
            "A numerical experiment varies a control parameter such as grid spacing or tolerance and estimates the observed order of convergence from error ratios or log-log slopes.",
            "Convergence studies reveal implementation errors that a single successful run would hide.",
            "A refinement study that never reaches the asymptotic regime estimates a misleading slope, and comparing errors without a common norm or reference solution is meaningless.",
        ),
        (
            "Validating scientific code",
            "Validation establishes that code solves the intended equations correctly, using unit tests, analytic solutions, the method of manufactured solutions and cross-code comparison.",
            "Manufactured solutions inject a known function into the equations to verify the discretisation's observed order on a nontrivial problem.",
            "Agreement with one reference case does not validate a code outside that regime, and a plausible plot is not evidence that the implementation is correct.",
        ),
    ],
    "references": [
        {"title": "What Every Computer Scientist Should Know About Floating-Point Arithmetic (Goldberg, free)", "url": "https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html"},
        {"title": "SciPy lectures: scientific computing with Python (free)", "url": "https://scipy-lectures.org/"},
        {"title": "LAPACK user guide", "url": "https://www.netlib.org/lapack/lug/"},
        {"title": "Fundamentals of Numerical Computation (free online book)", "url": "https://tobydriscoll.net/fnc-julia/frontmatter.html"},
    ],
    "capstone": {
        "title": "A verified numerical solver",
        "brief": "Implement a solver for a boundary-value or linear-algebra problem, verify its observed order of convergence with a manufactured solution, and characterise how conditioning and floating-point precision limit the attainable accuracy.",
        "deliverables": [
            "A documented discretisation and solver implementation",
            "A convergence study with estimated orders",
            "A conditioning experiment spanning well- and ill-conditioned cases",
            "A validation report with tests that can be rerun",
        ],
        "rubric": [
            "The manufactured solution tests the full discretisation",
            "Convergence orders are estimated with uncertainty",
            "Conditioning and stability are distinguished correctly",
            "Failure regimes are reported, not suppressed",
        ],
    },
    "notebook_title": "Numerical methods and validation",
}
