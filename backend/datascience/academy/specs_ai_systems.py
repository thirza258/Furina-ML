"""Course specs 51-55: machine learning disciplines beyond the data science core.

Computer vision, recommendation, reinforcement learning, graph learning and
production ML engineering. Each course lives in its own module under
``ml_courses``, which also documents the detailed lesson format they use.

Prerequisite courses are Academy ids. Neural-network training is taught in
the Course Library (Neural Networks from Scratch), so the courses that need it
name it in their free-text prerequisites.

Each course has hand-written notebooks in which learners implement the core
algorithms; ``notebook_authored`` tells the notebook generator not to
overwrite them with the generic starter.
"""

from __future__ import annotations

from datascience.academy.ml_courses import (
    computer_vision,
    graph_machine_learning,
    production_ml_engineering,
    recommendation_systems,
    reinforcement_learning,
)

SPECS = [
    computer_vision.SPEC,
    recommendation_systems.SPEC,
    reinforcement_learning.SPEC,
    graph_machine_learning.SPEC,
    production_ml_engineering.SPEC,
]
