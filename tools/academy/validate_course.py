"""Validate one Academy course's detailed lessons and from-scratch build.

Usage:

    python tools/academy/validate_course.py <module> [--module-path DRAFT.py] [--skip-notebooks]

``<module>`` is a course module name such as ``numpy_fundamentals`` or
``computer_vision``, or a course id such as ``numpy-fundamentals``. With
``--module-path`` the validator checks a staged draft instead of the repository
file, so a draft can be proven valid before it replaces the repository module
(a broken repository module breaks every Django import, including other
agents' work).

Runs with any Python 3.10+ (the builder and specs use only the standard
library). Code snippets and notebooks run with the notebook environment's
interpreter: set ``ACADEMY_NB_PYTHON`` to it (default: the current Python).

Checks:

- the frozen snapshot (``freeze_course.py``) is unchanged: four sentences,
  quiz and examination;
- every lesson is a detailed dict meeting the content minimums;
- at least two thirds of the lessons have code, and every snippet runs and prints;
- the ``from_scratch`` build is complete, at least half the lessons link to
  a step, and the build notebook's ``## Step N · <title>`` headings and ✍️
  stubs match the spec;
- both notebooks (the lab notebook only when it is hand-written) pass the
  repository checker with ``--execute``, and in solved mode every exercise
  reports ✅.

Exit status 0 and a final ``PASS`` line mean the course is ready.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
ACADEMY = REPO / "backend" / "datascience" / "academy"
COURSE_DIRS = (ACADEMY / "ds_courses", ACADEMY / "ml_courses")
NB_PYTHON = os.environ.get("ACADEMY_NB_PYTHON", sys.executable)

problems: list[str] = []
warnings: list[str] = []


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def words(text: str) -> int:
    return len(re.findall(r"\S+", text))


def find_module(name: str) -> Path:
    stem = name.replace("-", "_")
    for directory in COURSE_DIRS:
        if (directory / f"{stem}.py").is_file():
            return directory / f"{stem}.py"
    raise SystemExit(f"FAIL: no course module named {stem} in ds_courses/ or ml_courses/")


def check_lessons(spec: dict, course: dict) -> None:
    topics = spec["lesson_topics"]
    frozen_path = TOOLS / "frozen" / f"{spec['id']}.json"
    if not frozen_path.is_file():
        problems.append(f"no frozen snapshot; run: python tools/academy/freeze_course.py {spec['id'].replace('-', '_')}")
    else:
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        current = [
            [t["title"], t["definition"], t["application"], t["pitfall"]] if isinstance(t, dict) else list(t)
            for t in topics
        ]
        if current != frozen["topics"]:
            changed = [f[0] for f, c in zip(frozen["topics"], current) if f != c] or ["lesson count or order"]
            problems.append(f"title/definition/application/pitfall changed (frozen): {changed}")
        quiz = [
            {"id": l["id"], "options": l["quiz"]["options"], "correct_index": l["quiz"]["correct_index"], "question": l["quiz"]["question"]}
            for l in course["lessons"]
        ]
        if quiz != frozen["lessons"]:
            problems.append("lesson ids or quiz questions changed (frozen)")
        exam = [[q["id"], q["lesson_id"], q["options"], q["correct_index"]] for q in course["exam"]["questions"]]
        if exam != frozen["exam"]:
            problems.append("the examination changed (frozen)")

    if not all(isinstance(topic, dict) for topic in topics):
        problems.append("every lesson must be a detailed dict")
    code_count = 0
    for topic in topics:
        if not isinstance(topic, dict):
            continue
        where = topic["title"]
        if len(topic["definition"]) > 220:
            problems.append(f"{where}: definition is {len(topic['definition'])} characters (max 220)")
        title_words = [w for w in re.findall(r"[a-z]+", topic["title"].lower()) if len(w) > 3]
        opening = " ".join(topic["definition"].lower().split()[:4])
        if any(w in opening for w in title_words):
            warnings.append(f"{where}: the definition's first words repeat the title ({opening!r})")
        sections = topic.get("sections", [])
        if not 3 <= len(sections) <= 4:
            problems.append(f"{where}: {len(sections)} detailed sections (need 3 or 4)")
        for section in sections:
            count = words(section["body"])
            if not 110 <= count <= 300:
                problems.append(f"{where} / {section['title']}: {count} words (110-260 wanted, 300 at most)")
            lines = [line for line in section["body"].splitlines() if line.strip()]
            display = [line for line in lines if line.startswith("    ")]
            if lines and len(display) * 2 > len(lines):
                problems.append(f"{where} / {section['title']}: most lines are indented 4 spaces and would render as a code block")
        if words(topic["example"]["body"]) < 110:
            problems.append(f"{where}: worked example has {words(topic['example']['body'])} words (min 110)")
        if not 3 <= len(topic["practice"]) <= 4:
            problems.append(f"{where}: {len(topic['practice'])} practice tasks (need 3 or 4)")
        if len(topic.get("objectives") or []) != 3:
            problems.append(f"{where}: give exactly 3 objectives")
        for text in [s["body"] for s in sections] + [topic["example"]["body"]]:
            if re.search(r"\$[^$]+\$|\\\(|\\frac|<[a-z]+>|\*\*", text):
                problems.append(f"{where}: LaTeX, HTML or Markdown emphasis found; use plain Unicode text")
                break
        code = topic.get("code")
        if code:
            code_count += 1
            if len(code["source"].splitlines()) > 32:
                problems.append(f"{where}: code snippet has {len(code['source'].splitlines())} lines (max 32)")
            if re.search(r"^\s*(import|from)\s+(matplotlib|torch)", code["source"], re.M):
                problems.append(f"{where}: code snippets may not import matplotlib or torch")
            try:
                run = subprocess.run([NB_PYTHON, "-c", code["source"]], capture_output=True, text=True, timeout=20, cwd=TOOLS)
                if run.returncode != 0:
                    last = run.stderr.strip().splitlines()[-1] if run.stderr.strip() else run.returncode
                    problems.append(f"{where}: code snippet fails: {last}")
                elif not run.stdout.strip():
                    problems.append(f"{where}: code snippet prints nothing")
                else:
                    print(f"--- output of the code in {where!r}:")
                    print(run.stdout.rstrip()[:1200])
            except subprocess.TimeoutExpired:
                problems.append(f"{where}: code snippet ran longer than 20 s")
    needed = math.ceil(2 * len(topics) / 3)
    if code_count < needed:
        problems.append(f"only {code_count} lessons have code (need at least {needed})")


def check_build(course: dict, skip_notebooks: bool) -> None:
    build = course.get("from_scratch")
    if not build:
        problems.append("the course has no from_scratch build")
        return
    if not 6 <= len(build["steps"]) <= 10:
        problems.append(f"from_scratch has {len(build['steps'])} steps (need 6-10)")
    linked_lessons = [lesson for lesson in course["lessons"] if lesson["build_step"]]
    if len(linked_lessons) < math.ceil(len(course["lessons"]) / 2):
        problems.append(f"only {len(linked_lessons)} lessons link to a build step (need at least half)")
    linked = {lesson["build_step"]["number"] for lesson in linked_lessons}
    unlinked = [step["number"] for step in build["steps"] if step["number"] not in linked]
    if unlinked:
        warnings.append(f"build steps without a lesson: {unlinked}")
    if not build["notebook"].get("description"):
        problems.append("the build notebook needs a description")
    if not build.get("estimated_minutes") or build["estimated_minutes"] < 90:
        problems.append("the build needs estimated_minutes of at least 90")
    expected_path = f"{course['id']}/build_from_scratch.ipynb"
    if build["notebook"]["path"] != expected_path:
        problems.append(f"the build notebook path must be {expected_path}")
    if course.get("notebook_authored") and not course["notebook"].get("description"):
        problems.append("a hand-written lab notebook needs notebook_description")
    if skip_notebooks:
        return

    paths = [REPO / "notebooks" / expected_path]
    if course.get("notebook_authored"):
        paths.insert(0, REPO / "notebooks" / course["notebook"]["path"])
    for path in paths:
        if not path.is_file():
            problems.append(f"missing notebook {path.relative_to(REPO)}")
    existing = [path for path in paths if path.is_file()]
    stub_counts = {}
    for path in existing:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        stubs = []
        for cell in code_cells:
            source = "".join(cell["source"])
            if "raise NotImplementedError" in source and "✍️ Your code here" in source:
                match = re.search(r"^(?:def|class) (\w+)", source, re.M)
                stubs.append(match.group(1) if match else "?")
        references = []
        for cell in code_cells:
            if "reference" in cell.get("metadata", {}).get("tags", []):
                references += re.findall(r"^(?:def|class) (\w+)_reference\b", "".join(cell["source"]), re.M)
        stub_counts[path] = len(stubs)
        if sorted(stubs) != sorted(references):
            problems.append(f"{path.name}: stubs {sorted(stubs)} do not match reference cells {sorted(references)}")
        all_code = "\n".join("".join(cell["source"]) for cell in code_cells)
        for banned in ("import threading", "import multiprocessing", "import subprocess", "import socket", "import asyncio", "import torch"):
            if banned in all_code:
                problems.append(f"{path.name}: '{banned}' does not run in JupyterLite")
        if notebook["metadata"].get("furina", {}).get("tier", 9) > 2:
            problems.append(f"{path.name}: tier must be 2 or lower")
        if path.name == "build_from_scratch.ipynb":
            headings = [
                line.strip()
                for cell in notebook["cells"] if cell["cell_type"] == "markdown"
                for line in "".join(cell["source"]).splitlines() if line.startswith("## Step ")
            ]
            expected = [f"## Step {step['number']} · {step['title']}" for step in build["steps"]]
            if headings != expected:
                problems.append(f"step headings {headings} do not match the spec's steps {expected}")
            for step in build["steps"]:
                for item in step["you_write"]:
                    name = re.split(r"[\s(]", item.strip(), maxsplit=1)[0]
                    if name not in stubs:
                        problems.append(f"step {step['number']}: '{name}' in you_write is not a ✍️ stub in the notebook")
    if existing:
        check = subprocess.run(
            [NB_PYTHON, str(REPO / "notebooks/tools/check_notebooks.py"), "--execute", *map(str, existing)],
            capture_output=True, text=True, cwd=REPO,
        )
        if check.returncode != 0:
            problems.extend(f"checker: {line}" for line in check.stdout.splitlines() if line.startswith("FAIL"))
        for path in existing:
            solved = subprocess.run(
                [NB_PYTHON, str(TOOLS / "run_notebook.py"), str(path), "--solved"],
                capture_output=True, text=True, cwd=REPO, timeout=900,
            )
            out = solved.stdout
            ticks, crosses, errors = out.count("✅"), out.count("❌"), len(re.findall(r"^ERROR", out, re.M))
            # Every ✍️ stub must be checked at least once by practice() in the solved run.
            if solved.returncode != 0 or crosses or errors or ticks == 0 or ticks < stub_counts.get(path, 0):
                problems.append(f"solved run of {path.name}: ✅={ticks} for {stub_counts.get(path, 0)} stubs, ❌={crosses} errors={errors} exit={solved.returncode}")
            else:
                print(f"solved run of {path.name}: ✅={ticks}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="course module name or course id")
    parser.add_argument("--module-path", type=Path, help="validate this staged draft instead of the repository file")
    parser.add_argument("--skip-notebooks", action="store_true", help="skip notebook checks (fast drafting loop)")
    args = parser.parse_args()
    builder = load("academy_builder", ACADEMY / "builder.py")
    path = args.module_path or find_module(args.module)
    try:
        spec = load(f"course_{path.stem}", path).SPEC
    except Exception as error:  # noqa: BLE001 - report any import failure
        print(f"FAIL: the module does not import: {type(error).__name__}: {error}")
        return 1
    try:
        course = builder.build_course(spec)
    except Exception as error:  # noqa: BLE001 - report any build failure
        print(f"FAIL: the spec does not build: {type(error).__name__}: {error}")
        return 1
    check_lessons(spec, course)
    check_build(course, args.skip_notebooks)
    total_words = sum(
        sum(words(s["body"]) for s in topic.get("sections", [])) + words(topic["example"]["body"])
        for topic in spec["lesson_topics"] if isinstance(topic, dict)
    )
    with_code = sum(1 for lesson in course["lessons"] if lesson["code"])
    print(f"{course['id']}: {len(course['lessons'])} lessons, {with_code} with code, {total_words} words of sections and examples")
    for warning in warnings:
        print(f"WARN {warning}")
    for problem in problems:
        print(f"FAIL {problem}")
    print("PASS" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
