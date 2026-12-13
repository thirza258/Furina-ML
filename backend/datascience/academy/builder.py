"""Content builders for the Data Science Academy.

Course authors provide a compact spec: course metadata plus one entry per
lesson -- title, definition, application, common mistake. The builder expands
that into the full lesson shape the API and frontend consume, and derives a
course examination from the lesson checks. This keeps the hand-authored part
focused on substance while guaranteeing every lesson has objectives, sections,
a worked example, practice, a meaningful knowledge check and references.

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
        "question": f"Which statement best describes {title.lower()}?",
        "options": shuffled,
        "correct_index": order.index(0),
        "explanation": f"{_shorten(definition)} Common mistake to avoid: {_shorten(pitfall)}",
    }


def build_lesson(course: dict, topic: tuple[str, str, str, str], index: int, used: set[str]) -> dict:
    title, definition, application, pitfall = topic
    lesson_id = _unique_id(title, used, index)
    other_definitions = [
        entry[1]
        for entry in course["lesson_topics"]
        if entry[0] != title
    ]
    # Rotate the distractor pool so different lessons do not all offer the same pair.
    if other_definitions:
        offset = index % len(other_definitions)
        other_definitions = other_definitions[offset:] + other_definitions[:offset]
    quiz = build_quiz(
        course["id"], lesson_id, title, definition, pitfall, other_definitions
    )
    minutes = LEVEL_MINUTES.get(course["level"], 24) + (index % 5) * 2
    notebook = {
        "path": course["notebook"]["path"],
        "title": course["notebook"]["title"],
    }
    return {
        "id": lesson_id,
        "title": title,
        "minutes": minutes,
        "intro": f"{_shorten(definition, 300)} {_shorten(application, 300)}",
        "objectives": [
            f"Explain {title.lower()} in your own words and state when it applies.",
            f"Apply {title.lower()} to a real dataset and interpret the result.",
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
                f"Take a small, real table and focus on one question that needs {title.lower()}. "
                f"{application} Write down the question, the unit of observation and the result before "
                f"interpreting it. Then check the work against the common mistake: {pitfall}"
            ),
        },
        "practice": [
            f"Write a one-paragraph explanation of {title.lower()} that a colleague could apply without asking you a follow-up question.",
            f"Apply {title.lower()} to a dataset in the Data Science Studio and record the result, the dataset version and one limitation.",
            f"Construct an example where the method would mislead if { _shorten(pitfall, 140) }",
        ],
        "notebook": notebook,
        "references": course["references"],
        "quiz": quiz,
    }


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
        },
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