"""Generate the Data Science Academy starter notebooks.

The notebooks are deterministic and executable: setup, one worked example,
guided exercises with passing checks, a challenge and a summary. They are
regenerated from the catalogue so a course cannot link to a missing notebook.
Run ``python manage.py generate_datascience_notebooks`` after editing course
content.

A course whose spec sets ``notebook_authored`` has a hand-written notebook in
which learners implement the course's algorithms, and a course with a
``from_scratch`` build has a hand-written build notebook. The command never
overwrites either; it only checks that the files exist.
"""

from __future__ import annotations

import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from datascience.academy import COURSES, LABS


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


def notebook(title: str, cells: list[dict], *, course_id: str, tier: int = 2) -> dict:
    for index, cell in enumerate(cells, start=1):
        cell["id"] = f"cell-{index}"
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python",
            },
            "language_info": {"name": "python", "version": "3.12"},
            "furina": {"course": course_id, "tier": tier},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP = """
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
df = pd.DataFrame(
    {
        "group": np.repeat(["a", "b", "c"], 20),
        "value": rng.normal(10, 2, 60),
        "count": rng.integers(0, 20, 60),
        "date": pd.date_range("2024-01-01", periods=60, freq="D"),
    }
)
df["per_unit"] = df["value"] / df["count"].clip(lower=1)
df.head()
"""


def course_notebook(course: dict) -> dict:
    lesson_lines = "\n".join(
        f"{index + 1}. **{lesson['title']}** — {lesson['intro'].split('. ')[0]}."
        for index, lesson in enumerate(course["lessons"][:6])
    )
    objectives = "\n".join(f"- {outcome}" for outcome in course["outcomes"])
    cells = [
        markdown(
            f"# {course['title']}\n\n"
            f"{course['description']}\n\n"
            f"## Learning objectives\n\n{objectives}\n\n"
            "## How to use this notebook\n\n"
            "Run the setup cell first. Each exercise cell contains a check that should pass when "
            "your answer has the expected shape. The dataset is a small synthetic table so the "
            "notebook runs without network access. Replace it with your own dataset version from "
            "the Data Science Studio when you are ready.\n"
        ),
        code(SETUP),
        markdown(
            "## Worked example\n\n"
            "A first pass at any table: check the shape and types, then summarise a numeric "
            "column by group. The result is a table, not a conclusion — inspect the counts and "
            "spread before comparing means.\n"
        ),
        code(
            """
summary = df.groupby("group")["value"].agg(["count", "mean", "std", "median"])
summary
"""
        ),
        markdown(
            "## Course map\n\n"
            f"{lesson_lines}\n\n"
            "Return to the Academy for the full lesson text, knowledge checks and references.\n"
        ),
        markdown("## Your turn\n\n1. Compute the median of `value` for each group.\n2. Count rows where `count` is zero by group.\n3. Compute the correlation between `value` and `count`, and write one sentence about what it does not tell you.\n"),
        code(
            """
# 1. Median by group
median_by_group = df.groupby("group")["value"].median()
assert len(median_by_group) == 3

# 2. Zero counts by group
zero_counts = df.assign(is_zero=df["count"] == 0).groupby("group")["is_zero"].sum()
assert zero_counts.sum() <= len(df)

# 3. Correlation and caveat
correlation = df["value"].corr(df["count"])
caveat = "Correlation describes linear association, not causation or independence."
assert isinstance(caveat, str)

median_by_group, zero_counts, round(correlation, 3), caveat
"""
        ),
        markdown("## Check your work\n\nThese checks describe the expected structure of the demo data, not whether your interpretation is correct. Interpretation is assessed in the course knowledge checks and assignments.\n"),
        code(
            """
assert df.shape == (60, 5)
assert summary["count"].sum() == 60
assert df["group"].nunique() == 3
assert abs(df["value"].mean() - 10) < 2
print("Structure checks passed.")
"""
        ),
        markdown(
            "## Challenge\n\n"
            "Choose one question that matters for this course, state the unit of observation, "
            "produce one table and one chart, and write a paragraph that separates what you "
            "observed from what you infer. Include one limitation and one next step.\n\n"
            "## Common errors\n\n"
            "- Summarising a column before checking how it was read.\n"
            "- Reporting a mean without the count, spread or a plot.\n"
            "- Treating a group difference as causal without a design that supports it.\n\n"
            "## Summary\n\n"
            "You have loaded and checked a table, computed grouped summaries, and written an "
            "explicit caveat. The Academy lessons add the theory behind each step.\n"
        ),
    ]
    return notebook(
        course["title"],
        cells,
        course_id=course["id"],
        tier=2,
    )


def lab_notebook(lab: dict) -> dict:
    objectives = "\n".join(f"- {item}" for item in lab["objectives"])
    methodology = "\n".join(f"{index + 1}. {item}" for index, item in enumerate(lab["methodology"]))
    deliverables = "\n".join(f"- {item}" for item in lab["deliverables"])
    evaluation = "\n".join(f"- {item}" for item in lab["evaluation"])
    cells = [
        markdown(
            f"# {lab['title']}\n\n"
            f"**Problem.** {lab['problem']}\n\n"
            f"**Dataset.** {lab['dataset']}\n\n"
            f"## Learning objectives\n\n{objectives}\n\n"
            f"## Suggested methodology\n\n{methodology}\n\n"
            "This notebook is a starter. Replace the synthetic table with the supplied dataset "
            "or a version from the Studio, then record every transformation.\n"
        ),
        code(SETUP),
        markdown("## Step 1 — Profile before interpreting\n\nCheck shape, types, missingness, duplicates and the values that look like codes.\n"),
        code(
            """
profile = pd.DataFrame(
    {
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    }
)
profile
"""
        ),
        markdown("## Step 2 — Ask one answerable question\n\nWrite the question, the unit of observation and the comparison or estimate before computing anything.\n"),
        code(
            """
question = "Does the mean value differ across groups in this synthetic table?"
unit_of_observation = "one simulated row"
assert question and unit_of_observation
"""
        ),
        markdown("## Step 3 — Describe and visualise\n\nA grouped summary and a chart answer different questions; show both before testing.\n"),
        code(
            """
summary = df.groupby("group")["value"].agg(["count", "mean", "std", "median"])
summary
"""
        ),
        markdown("## Step 4 — Quantify uncertainty\n\nRecord the test or interval you would use and why. The Academy Statistical Workbench can run it against a real dataset version.\n"),
        code(
            """
from scipy import stats

groups = [subset["value"].to_numpy() for _, subset in df.groupby("group")]
test = stats.f_oneway(*groups)
{"statistic": float(test.statistic), "p_value": float(test.pvalue),
 "warning": "This is a demo dataset; do not interpret the p-value as a substantive finding."}
"""
        ),
        markdown("## Deliverables\n\n" + deliverables + "\n\n## Evaluation criteria\n\n" + evaluation + "\n\n## Extension challenges\n\n" + "\n".join(f"- {item}" for item in lab["extensions"]) + "\n"),
        markdown("## Summary\n\nReport observations, hypotheses, uncertainty and limitations separately. A lab is complete when the deliverables can be reproduced from the saved notebook and dataset version.\n"),
    ]
    return notebook(lab["title"], cells, course_id="labs", tier=2)


class Command(BaseCommand):
    help = "Regenerate the Data Science Academy starter notebooks from the catalogue."

    def add_arguments(self, parser):
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Report what would be written without writing files.",
        )

    def handle(self, *args, **options):
        notebooks_root = Path(settings.BASE_DIR).parent / "notebooks"
        planned = []
        authored = [course for course in COURSES if course.get("notebook_authored")]
        hand_written = [course["notebook"]["path"] for course in authored] + [
            course["from_scratch"]["notebook"]["path"] for course in COURSES if course.get("from_scratch")
        ]
        missing = [path for path in hand_written if not (notebooks_root / path).is_file()]
        if missing:
            raise CommandError(
                "These courses declare a hand-written notebook that does not exist: "
                + ", ".join(missing)
            )
        for course in COURSES:
            if course.get("notebook_authored"):
                continue
            path = notebooks_root / course["notebook"]["path"]
            planned.append((path, course_notebook(course)))
        for lab in LABS:
            path = notebooks_root / lab["starter_notebook"]
            planned.append((path, lab_notebook(lab)))
        if options["dry_run"]:
            self.stdout.write(f"Would write {len(planned)} notebooks under {notebooks_root}.")
            return
        for path, payload in planned:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        self.stdout.write(
            self.style.SUCCESS(
                f"Wrote {len(COURSES) - len(authored)} course notebooks and {len(LABS)} lab notebooks "
                f"under {notebooks_root}; left {len(authored)} hand-written course notebooks unchanged."
            )
        )