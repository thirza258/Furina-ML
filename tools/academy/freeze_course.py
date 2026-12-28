"""Snapshot the vetted, quiz-bearing fields of Academy courses.

Usage (any Python 3.10+; only the standard library is needed):

    python tools/academy/freeze_course.py introduction_to_data_science
    python tools/academy/freeze_course.py --all          # every course without a snapshot
    python tools/academy/freeze_course.py --all --force  # rewrite every snapshot

A snapshot, ``tools/academy/frozen/<course-id>.json``, records each lesson's
title, definition, application and pitfall, the built quiz (ids, options,
correct index, question) and the examination. ``validate_course.py`` fails
when any of them changes: definitions are quiz options and lesson ids key
saved progress, so content work may add to a lesson but never rewrite these.
Freeze a course before detailing it; for a brand-new course, freeze it once
its four sentences have been reviewed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ACADEMY = REPO / "backend" / "datascience" / "academy"
COURSE_DIRS = (ACADEMY / "ds_courses", ACADEMY / "ml_courses")
FROZEN = Path(__file__).resolve().parent / "frozen"


def load(name: str, path: Path):
    """Load one file as a module without importing the academy package, which
    builds every course and would fail on another course's half-finished draft."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def course_modules() -> dict[str, Path]:
    return {
        path.stem: path
        for directory in COURSE_DIRS
        for path in sorted(directory.glob("*.py"))
        if path.stem != "__init__"
    }


def topic_fields(entry) -> list[str]:
    if isinstance(entry, dict):
        return [entry["title"], entry["definition"], entry["application"], entry["pitfall"]]
    return list(entry)


def snapshot(spec: dict, builder) -> dict:
    course = builder.build_course(spec)
    return {
        "course_id": course["id"],
        "number": course["number"],
        "topics": [topic_fields(entry) for entry in spec["lesson_topics"]],
        "lessons": [
            {
                "id": lesson["id"],
                "options": lesson["quiz"]["options"],
                "correct_index": lesson["quiz"]["correct_index"],
                "question": lesson["quiz"]["question"],
            }
            for lesson in course["lessons"]
        ],
        "exam": [[q["id"], q["lesson_id"], q["options"], q["correct_index"]] for q in course["exam"]["questions"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modules", nargs="*", help="course module names, e.g. numpy_fundamentals")
    parser.add_argument("--all", action="store_true", help="every course module")
    parser.add_argument("--force", action="store_true", help="overwrite existing snapshots")
    args = parser.parse_args()
    builder = load("academy_builder", ACADEMY / "builder.py")
    modules = course_modules()
    names = sorted(modules) if args.all else args.modules
    if not names:
        parser.error("name at least one course module, or pass --all")
    FROZEN.mkdir(exist_ok=True)
    for name in names:
        if name not in modules:
            print(f"unknown course module: {name}")
            return 1
        spec = load(f"course_{name}", modules[name]).SPEC
        target = FROZEN / f"{spec['id']}.json"
        if target.exists() and not args.force:
            print(f"kept   {target.relative_to(REPO)}")
            continue
        target.write_text(json.dumps(snapshot(spec, builder), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote  {target.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
