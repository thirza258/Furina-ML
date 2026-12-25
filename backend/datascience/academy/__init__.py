"""The Data Science Academy catalogue.

Course specs are split by level so content review stays manageable; courses
51-55 (computer vision, recommendation, reinforcement learning, graph learning
and production ML engineering) live together in ``specs_ai_systems``. The
builder validates lesson counts and numbering at import time: a malformed
catalogue fails loudly rather than shipping a course with missing lessons.
"""

from __future__ import annotations

from typing import Any

from datascience.academy.builder import build_catalogue
from datascience.academy.labs import LABS, find_lab, lab_catalogue
from datascience.academy.paths import (
    CERTIFICATIONS,
    LEARNING_PATHS,
    SPECIALIZATIONS,
    certification_catalogue,
    path_catalogue,
    specialization_catalogue,
)
from datascience.academy.specs_advanced import SPECS as ADVANCED_SPECS
from datascience.academy.specs_ai_systems import SPECS as AI_SYSTEMS_SPECS
from datascience.academy.specs_expert import SPECS as EXPERT_SPECS
from datascience.academy.specs_fundamental_a import SPECS as FUNDAMENTAL_A_SPECS
from datascience.academy.specs_fundamental_b import SPECS as FUNDAMENTAL_B_SPECS
from datascience.academy.specs_intermediate import SPECS as INTERMEDIATE_SPECS
from datascience.academy.specs_intermediate_b import SPECS as INTERMEDIATE_B_SPECS
from datascience.academy.specs_intermediate_c import SPECS as INTERMEDIATE_C_SPECS
from datascience.academy.specs_intermediate_d import SPECS as INTERMEDIATE_D_SPECS

COURSES: list[dict] = build_catalogue(
    [
        *FUNDAMENTAL_A_SPECS,
        *FUNDAMENTAL_B_SPECS,
        *INTERMEDIATE_SPECS,
        *INTERMEDIATE_B_SPECS,
        *INTERMEDIATE_C_SPECS,
        *INTERMEDIATE_D_SPECS,
        *ADVANCED_SPECS,
        *EXPERT_SPECS,
        *AI_SYSTEMS_SPECS,
    ]
)

COURSES_BY_ID: dict[str, dict] = {course["id"]: course for course in COURSES}
LEVELS = ["Fundamental", "Intermediate", "Advanced", "Expert"]
LEVEL_LABELS = {
    "Fundamental": "Beginner",
    "Intermediate": "Intermediate",
    "Advanced": "Advanced",
    "Expert": "Hard / Expert",
}


def course_summary(course: dict) -> dict:
    return {
        "id": course["id"],
        "number": course["number"],
        "title": course["title"],
        "level": course["level"],
        "level_label": LEVEL_LABELS.get(course["level"], course["level"]),
        "track": course["track"],
        "description": course["description"],
        "prerequisites": course["prerequisites"],
        "prerequisite_courses": course["prerequisite_courses"],
        "outcomes": course["outcomes"],
        "lesson_count": course["lesson_count"],
        "estimated_minutes": course["estimated_minutes"],
        "has_capstone": bool(course.get("capstone")),
        "has_from_scratch": bool(course.get("from_scratch")),
        "notebook": course["notebook"],
        "ethical_note": course.get("ethical_note"),
    }


def course_detail(course: dict, *, include_exam_answers: bool = False) -> dict:
    exam = dict(course["exam"])
    exam["questions"] = [
        {
            "id": question["id"],
            "lesson_id": question["lesson_id"],
            "question": question["question"],
            "options": question["options"],
            **(
                {
                    "correct_index": question["correct_index"],
                    "explanation": question["explanation"],
                }
                if include_exam_answers
                else {}
            ),
        }
        for question in exam["questions"]
    ]
    exam["question_count"] = len(exam["questions"])
    return {**course_summary(course), **{key: course[key] for key in (
        "lessons", "assessment", "capstone", "references", "exam", "from_scratch"
    )}, "exam": exam}


def find_course(course_id: str) -> dict | None:
    return COURSES_BY_ID.get(course_id)


def find_lesson(course: dict, lesson_id: str) -> dict | None:
    return next((lesson for lesson in course["lessons"] if lesson["id"] == lesson_id), None)


def filter_courses(
    *, level: str | None = None, track: str | None = None, query: str | None = None
) -> list[dict]:
    courses = COURSES
    if level:
        courses = [course for course in courses if course["level"] == level]
    if track:
        courses = [course for course in courses if course["track"] == track]
    if query:
        words = [word for word in query.lower().split() if word]
        def matches(course: dict) -> bool:
            haystack = " ".join(
                [
                    course["title"],
                    course["description"],
                    *course["outcomes"],
                    *[lesson["title"] for lesson in course["lessons"]],
                    *[lesson["intro"] for lesson in course["lessons"]],
                ]
            ).lower()
            return all(word in haystack for word in words)
        courses = [course for course in courses if matches(course)]
    return courses


def grade_exam(course: dict, answers: list[Any]) -> dict:
    questions = course["exam"]["questions"]
    if not isinstance(answers, list) or len(answers) != len(questions):
        raise ValueError(
            f"This examination has {len(questions)} questions; provide one answer per question."
        )
    outcomes = []
    correct = 0
    for index, (question, answer) in enumerate(zip(questions, answers)):
        try:
            choice = int(answer)
        except (TypeError, ValueError):
            raise ValueError(f"Answer {index + 1} must be an option index.") from None
        if not 0 <= choice < len(question["options"]):
            raise ValueError(
                f"Answer {index + 1} is outside the options for that question."
            )
        is_correct = choice == question["correct_index"]
        correct += int(is_correct)
        outcomes.append(
            {
                "question_id": question["id"],
                "question": question["question"],
                "selected_index": choice,
                "correct_index": question["correct_index"],
                "correct": is_correct,
                "explanation": question["explanation"],
            }
        )
    score = correct / len(questions)
    passed = score >= float(course["exam"]["pass_mark"])
    return {
        "course_id": course["id"],
        "score": score,
        "correct": correct,
        "total": len(questions),
        "passed": passed,
        "pass_mark": course["exam"]["pass_mark"],
        "questions": outcomes,
        "notes": [
            "A pass on this examination is one component of the course; the capstone and practical work also count.",
            "Review every explanation, including the questions you answered correctly.",
        ],
    }


def learning_path_catalogue() -> list[dict]:
    return [
        {
            **path,
            "courses": [
                course_summary(COURSES_BY_ID[course_id])
                for course_id in path["course_ids"]
                if course_id in COURSES_BY_ID
            ],
        }
        for path in LEARNING_PATHS
    ]


def specialization_catalogue_full() -> list[dict]:
    return [
        {
            **specialization,
            "courses": [
                course_summary(COURSES_BY_ID[course_id])
                for course_id in specialization["course_ids"]
                if course_id in COURSES_BY_ID
            ],
        }
        for specialization in SPECIALIZATIONS
    ]


def tracks() -> list[str]:
    return sorted({course["track"] for course in COURSES})


__all__ = [
    "COURSES",
    "COURSES_BY_ID",
    "LEVELS",
    "LEVEL_LABELS",
    "LABS",
    "CERTIFICATIONS",
    "course_summary",
    "course_detail",
    "find_course",
    "find_lesson",
    "find_lab",
    "filter_courses",
    "grade_exam",
    "learning_path_catalogue",
    "specialization_catalogue_full",
    "lab_catalogue",
    "path_catalogue",
    "specialization_catalogue",
    "certification_catalogue",
    "tracks",
]