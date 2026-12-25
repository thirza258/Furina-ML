"""Content builders for the Data Science Academy.

Course authors provide a compact spec: course metadata plus one entry per
lesson -- title, definition, application, common mistake. The builder expands
that into the full lesson shape the API and frontend consume, and derives a
course examination from the lesson checks. This keeps the hand-authored part
focused on substance while guaranteeing every lesson has objectives, sections,
a worked example, practice, a meaningful knowledge check and references.

Courses may instead give detailed lessons (dicts with teaching sections, a
worked example, optional runnable code and specific practice; see
``ml_courses``) and a ``from_scratch`` guided build. The quiz and exam are
derived the same way for both formats.

The builder is deterministic: the same spec always produces the same quiz
option order, so saved progress and exam answers remain stable.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

LEVEL_MINUTES = {
    "Fundamental": 18,
    "Intermediate": 24,
    "Advanced": 30,
    "Expert": 40,
}

LEVEL_ASSESSMENT = {
    "Fundamental": [
        "Lesson knowledge checks",
        "Guided notebook exercises",
        "One applied assignment",
        "Final examination",
    ],
    "Intermediate": [
        "Lesson knowledge checks",
        "Independent notebook analysis",
        "One written interpretation task",
        "Final examination",
    ],
    "Advanced": [
        "Lesson knowledge checks",
        "Method-selection exercises",
        "A practical project with uncertainty reporting",
        "Final examination",
    ],
    "Expert": [
        "Lesson knowledge checks",
        "Mathematical derivations",
        "Implementation or research reproduction",
        "Capstone project and final examination",
    ],
}


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:96] or "lesson"


# Capitalised first words that are names, so they keep their capital mid-sentence.
_PROPER_FIRST_WORDS = frozenset(
    {
        "Bayes", "Bayesian", "Bellman", "Cox", "Fourier", "Gaussian", "Gibbs",
        "Hamiltonian", "Kalman", "Markov", "Monte", "Poisson", "Python",
        "Rademacher", "Spark", "Thompson", "Welch",
    }
)


def _phrase(title: str) -> str:
    """A sentence-case title as it reads mid-sentence.

    Only an ordinary capitalised first word is lowercased; acronyms and names
    keep their case, so "VC dimension" and "Deep Q-networks" read correctly
    and "DQN" does not become "dqn". Titles are written in sentence case, so
    every later word already has the case it needs.
    """
    # The article "A", or a capitalised word (optionally hyphenated with
    # lowercase parts) that ends at a space or punctuation other than a hyphen.
    match = re.match(r"(?:A(?= )|[A-Z][a-z]+(?:-[a-z]+)*)(?![A-Za-z0-9-])", title)
    if not match or match.group(0) in _PROPER_FIRST_WORDS:
        return title
    return title[0].lower() + title[1:]


def _stable_order(course_id: str, lesson_id: str, count: int) -> list[int]:
    """Deterministic shuffle of option indices, stable across processes."""
    seed = hashlib.sha256(f"{course_id}/{lesson_id}".encode("utf-8")).digest()
    order = list(range(count))
    # A small Fisher-Yates driven by digest bytes; no global random state.
    for position in range(count - 1, 0, -1):
        byte = seed[position % len(seed)]
        swap = byte % (position + 1)
        order[position], order[swap] = order[swap], order[position]
    return order


def _shorten(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _unique_id(title: str, used: set[str], index: int) -> str:
    candidate = slugify(title)
    if candidate in used:
        candidate = f"{candidate}-{index + 1}"
    used.add(candidate)
    return candidate


def build_quiz(
    course_id: str,
    lesson_id: str,
    title: str,
    definition: str,
    pitfall: str,
    distractor_definitions: list[str],
) -> dict:
    correct = _shorten(definition)
    distractors = []
    for candidate in distractor_definitions:
        shortened = _shorten(candidate)
        if shortened and shortened != correct and shortened not in distractors:
            distractors.append(shortened)
        if len(distractors) == 2:
            break
    while len(distractors) < 2:
        distractors.append(
            "It is a data-entry convention with no effect on the analysis." if len(distractors) == 0
            else "It is only relevant after a model has been trained."
        )
    options = [correct, *distractors]
    order = _stable_order(course_id, lesson_id, len(options))
    shuffled = [options[index] for index in order]
    return {
        "question": f"Which statement best describes {_phrase(title)}?",
        "options": shuffled,
        "correct_index": order.index(0),
        "explanation": f"{_shorten(definition)} Common mistake to avoid: {_shorten(pitfall)}",
    }


# Reading time added to a detailed lesson, which teaches more than four sentences.
DETAILED_EXTRA_MINUTES = 15


def _topic_fields(entry: tuple | dict) -> tuple[str, str, str, str]:
    """(title, definition, application, pitfall) of a compact or detailed lesson."""
    if isinstance(entry, dict):
        return entry["title"], entry["definition"], entry["application"], entry["pitfall"]
    return entry


def _require_text(where: str, value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: {name} must be non-empty text.")


def validate_detailed_lesson(course_id: str, entry: dict) -> None:
    """Fail loudly on a malformed detailed lesson rather than shipping half of one."""
    where = f"{course_id}/{entry.get('title', '?')}"
    for name in ("title", "definition", "application", "pitfall"):
        _require_text(where, entry.get(name), name)
    sections = entry.get("sections")
    if not isinstance(sections, list) or not 2 <= len(sections) <= 5:
        raise ValueError(f"{where}: a detailed lesson needs 2-5 sections.")
    for section in sections:
        _require_text(where, section.get("title"), "section title")
        _require_text(where, section.get("body"), "section body")
    example = entry.get("example") or {}
    _require_text(where, example.get("title"), "example title")
    _require_text(where, example.get("body"), "example body")
    practice = entry.get("practice")
    if not isinstance(practice, list) or not 3 <= len(practice) <= 5:
        raise ValueError(f"{where}: a detailed lesson needs 3-5 practice tasks.")
    for task in practice:
        _require_text(where, task, "practice task")
    if entry.get("objectives") is not None:
        if not isinstance(entry["objectives"], list) or not 2 <= len(entry["objectives"]) <= 5:
            raise ValueError(f"{where}: objectives must list 2-5 items.")
        for objective in entry["objectives"]:
            _require_text(where, objective, "objective")
    if entry.get("code") is not None:
        for name in ("title", "source", "explanation"):
            _require_text(where, entry["code"].get(name), f"code {name}")
    if entry.get("build_step") is not None and (
        not isinstance(entry["build_step"], int) or entry["build_step"] < 1
    ):
        raise ValueError(f"{where}: build_step must be a step number from 1.")


def build_from_scratch(course_id: str, spec: dict | None) -> dict | None:
    """Validate and number a course's guided from-scratch build."""
    if not spec:
        return None
    where = f"{course_id}/from_scratch"
    for name in ("title", "summary", "outcome"):
        _require_text(where, spec.get(name), name)
    notebook = spec.get("notebook") or {}
    _require_text(where, notebook.get("path"), "notebook path")
    _require_text(where, notebook.get("title"), "notebook title")
    if not notebook["path"].endswith(".ipynb"):
        raise ValueError(f"{where}: the notebook path must end with .ipynb.")
    steps = spec.get("steps")
    if not isinstance(steps, list) or not 4 <= len(steps) <= 12:
        raise ValueError(f"{where}: expected 4-12 steps.")
    built_steps = []
    for number, step in enumerate(steps, start=1):
        step_where = f"{where} step {number}"
        _require_text(step_where, step.get("title"), "title")
        _require_text(step_where, step.get("goal"), "goal")
        _require_text(step_where, step.get("check"), "check")
        you_write = step.get("you_write")
        if not isinstance(you_write, list) or not you_write:
            raise ValueError(f"{step_where}: you_write must name what the learner implements.")
        for item in you_write:
            _require_text(step_where, item, "you_write entry")
        built_steps.append(
            {
                "number": number,
                "title": step["title"],
                "goal": step["goal"],
                "you_write": list(you_write),
                "check": step["check"],
            }
        )
    minutes = spec.get("estimated_minutes")
    if minutes is not None and (not isinstance(minutes, int) or minutes <= 0):
        raise ValueError(f"{where}: estimated_minutes must be a positive integer.")
    return {
        "title": spec["title"],
        "summary": spec["summary"],
        "notebook": {
            "path": notebook["path"],
            "title": notebook["title"],
            **({"description": notebook["description"]} if notebook.get("description") else {}),
        },
        "steps": built_steps,
        "outcome": spec["outcome"],
        "estimated_minutes": minutes,
    }


def build_lesson(course: dict, topic: tuple[str, str, str, str] | dict, index: int, used: set[str]) -> dict:
    title, definition, application, pitfall = _topic_fields(topic)
    detailed = isinstance(topic, dict)
    if detailed:
        validate_detailed_lesson(course["id"], topic)
    lesson_id = _unique_id(title, used, index)
    other_definitions = [
        _topic_fields(entry)[1]
        for entry in course["lesson_topics"]
        if _topic_fields(entry)[0] != title
    ]
    # Rotate the distractor pool so different lessons do not all offer the same pair.
    if other_definitions:
        offset = index % len(other_definitions)
        other_definitions = other_definitions[offset:] + other_definitions[:offset]
    quiz = build_quiz(
        course["id"], lesson_id, title, definition, pitfall, other_definitions
    )
    minutes = LEVEL_MINUTES.get(course["level"], 24) + (index % 5) * 2
    if detailed:
        minutes += DETAILED_EXTRA_MINUTES
    notebook = {
        "path": course["notebook"]["path"],
        "title": course["notebook"]["title"],
        **({"description": course["notebook"]["description"]} if course["notebook"].get("description") else {}),
    }
    lesson = {
        "id": lesson_id,
        "title": title,
        "minutes": minutes,
        "intro": f"{_shorten(definition, 300)} {_shorten(application, 300)}",
        "objectives": [
            f"Explain {_phrase(title)} in your own words and state when it applies.",
            f"Apply {_phrase(title)} to a real dataset and interpret the result.",
            f"Recognise the main pitfall: {_shorten(pitfall, 180)}",
        ],
        "sections": [
            {"title": "What it is", "body": definition},
            {"title": "How it is used", "body": application},
            {"title": "Common mistake", "body": pitfall},
        ],
        "example": {
            "title": f"Worked example: {title}",
            "body": (
                f"Take a small, real table and focus on one question that needs {_phrase(title)}. "
                f"{application} Write down the question, the unit of observation and the result before "
                f"interpreting it. Then check the work against the common mistake: {pitfall}"
            ),
        },
        "practice": [
            f"Write a one-paragraph explanation of {_phrase(title)} that a colleague could apply without asking you a follow-up question.",
            f"Apply {_phrase(title)} to a dataset in the Data Science Studio and record the result, the dataset version and one limitation.",
            f"Construct an example where the method would mislead if { _shorten(pitfall, 140) }",
        ],
        "notebook": notebook,
        "references": course["references"],
        "quiz": quiz,
        "code": None,
        "build_step": None,
    }
    if detailed:
        lesson["sections"] = [
            {"title": "What it is", "body": definition},
            *({"title": section["title"], "body": section["body"]} for section in topic["sections"]),
            {"title": "How it is used", "body": application},
            {"title": "Common mistake", "body": pitfall},
        ]
        lesson["example"] = {"title": topic["example"]["title"], "body": topic["example"]["body"]}
        lesson["practice"] = list(topic["practice"])
        if topic.get("objectives"):
            lesson["objectives"] = list(topic["objectives"])
        if topic.get("code"):
            lesson["code"] = {key: topic["code"][key] for key in ("title", "source", "explanation")}
        step_number = topic.get("build_step")
        if step_number is not None:
            build = course.get("from_scratch_built")
            if not build or step_number > len(build["steps"]):
                raise ValueError(f"{course['id']}/{title}: build_step {step_number} does not exist.")
            lesson["build_step"] = {
                "number": step_number,
                "title": build["steps"][step_number - 1]["title"],
                "notebook": build["notebook"],
            }
    return lesson


def build_course(spec: dict) -> dict:
    """Expand one course spec into the catalogue shape."""
    level = spec["level"]
    if level not in LEVEL_MINUTES:
        raise ValueError(f"{spec.get('id')}: unknown level '{level}'.")
    topics = spec["lesson_topics"]
    if not 8 <= len(topics) <= 12:
        raise ValueError(f"{spec['id']}: expected 8-12 lessons, got {len(topics)}.")
    course = {
        **spec,
        "notebook": {
            "path": spec.get("notebook_path")
            or f"{spec['id']}/notebook.ipynb",
            "title": spec.get("notebook_title") or f"{spec['title']} lab notebook",
            **({"description": spec["notebook_description"]} if spec.get("notebook_description") else {}),
        },
        "from_scratch_built": build_from_scratch(spec["id"], spec.get("from_scratch")),
    }
    used: set[str] = set()
    lessons = [
        build_lesson(course, topic, index, used)
        for index, topic in enumerate(topics)
    ]
    # Exam: up to ten checks drawn evenly across the course.
    count = min(10, len(lessons))
    if count == 1:
        selected = lessons
    else:
        selected = [
            lessons[round(index * (len(lessons) - 1) / (count - 1))]
            for index in range(count)
        ]
    exam = {
        "title": f"{spec['title']} final examination",
        "pass_mark": 0.7,
        "time_limit_minutes": max(30, len(lessons) * 5),
        "questions": [
            {
                "id": f"exam-{index + 1}",
                "lesson_id": lesson["id"],
                "question": lesson["quiz"]["question"],
                "options": lesson["quiz"]["options"],
                "correct_index": lesson["quiz"]["correct_index"],
                "explanation": lesson["quiz"]["explanation"],
            }
            for index, lesson in enumerate(selected)
        ],
        "notes": [
            "The examination samples the lesson checks; a pass mark alone does not certify expertise.",
            "Advanced and expert courses also require the project described in the course capstone.",
        ],
    }
    return {
        "id": spec["id"],
        "number": spec["number"],
        "title": spec["title"],
        "level": level,
        "track": spec["track"],
        "description": spec["description"],
        "prerequisites": spec["prerequisites"],
        "prerequisite_courses": spec.get("prerequisite_courses", []),
        "outcomes": spec["outcomes"],
        "lesson_count": len(lessons),
        "estimated_minutes": sum(lesson["minutes"] for lesson in lessons),
        "lessons": lessons,
        "assessment": {
            "components": LEVEL_ASSESSMENT[level],
            "pass_mark": 0.7,
            "requires_capstone": level in {"Advanced", "Expert"},
            "notes": [
                "Certificates record completion of this platform's requirements; they are not accredited professional qualifications.",
                "Assessments test understanding, not the ability to copy a worked example.",
            ],
        },
        "exam": exam,
        "capstone": spec.get("capstone"),
        "references": spec["references"],
        "notebook": course["notebook"],
        # A hand-written notebook that the generator must not overwrite.
        "notebook_authored": bool(spec.get("notebook_authored")),
        "from_scratch": course["from_scratch_built"],
        "ethical_note": spec.get("ethical_note"),
    }


def build_catalogue(specs: list[dict]) -> list[dict]:
    courses = [build_course(spec) for spec in specs]
    ids = [course["id"] for course in courses]
    duplicates = {course_id for course_id in ids if ids.count(course_id) > 1}
    if duplicates:
        raise ValueError(f"Duplicate course ids: {', '.join(sorted(duplicates))}.")
    courses.sort(key=lambda course: course["number"])
    numbers = [course["number"] for course in courses]
    if numbers != list(range(1, len(courses) + 1)):
        missing = sorted(set(range(1, len(courses) + 1)) - set(numbers))
        raise ValueError(f"Course numbers must be contiguous from 1; missing: {missing}.")
    return courses