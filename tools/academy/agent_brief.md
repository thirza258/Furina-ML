# Brief: detail one Academy course and add "Build it from scratch"

You are improving **one** course of the Furina ML Data Science Academy. The course, its module and its build target are named in the message that pointed you here, and listed in `docs/academy-rollout-status.md` (section 5 for courses 1-50, section 6 for the new courses 56-58). Read that document's sections 2-4 first.

Paths:

- `REPO` = the repository root (the folder containing `backend/`, `frontend/`, `notebooks/`, `tools/`)
- `NBPY` = the notebook environment's Python (see the status document, section 9; export it as `ACADEMY_NB_PYTHON` too)
- Your scratch folder: `REPO/../academy-scratch/<course-id>/` or any folder **outside the repository**

## 1. What exists

- Your course's `SPEC` is in `REPO/backend/datascience/academy/ds_courses/<module>.py` (courses 1-50) or `ml_courses/<module>.py` (51-58). Lessons are either compact 4-tuples `(title, definition, application, pitfall)` or detailed dicts.
- `REPO/backend/datascience/academy/builder.py` accepts **detailed lesson dicts** and a course-level **`from_scratch`** build. Read the docstring of `ml_courses/__init__.py`, then `validate_detailed_lesson`, `build_from_scratch` and `build_lesson` in `builder.py`.
- **Reference implementation, copy its quality and format:** the five finished courses, `ml_courses/{computer_vision,recommendation_systems,reinforcement_learning,graph_machine_learning,production_ml_engineering}.py`, and their `notebooks/<course-id>/build_from_scratch.ipynb`. The reinforcement-learning course was the reviewed pilot.
- The frontend renders, for a detailed lesson: "What it is" (definition), **your sections**, "How it is used" (application), "Common mistake" (pitfall), your worked example, your code block, your practice list, and a callout linking the lesson to its build step. The course page renders "Build it from scratch": each step's goal, "You write" items and checkpoint, the outcome and the build notebook's links.
- Courses 1-50 have a **generated** lab notebook `notebooks/<course-id>/notebook.ipynb` (`generate_datascience_notebooks`). Leave it alone; you add `build_from_scratch.ipynb`. Courses 51-58 have hand-written lab notebooks.
- Tools in `REPO/tools/academy/`: `nbkit.py` (notebook authoring), `run_notebook.py` (execute, `--solved`), `validate_course.py` (the gate), `freeze_course.py` (snapshots), `frozen/` (snapshots).
- Notebook house style: `REPO/notebooks/README.md` and e.g. `REPO/notebooks/neural-networks/07_backpropagation.ipynb`.

## 2. Scope: what you may change

Only these:

1. your course module (`ds_courses/<module>.py` or `ml_courses/<module>.py`);
2. `REPO/notebooks/<course-id>/build_from_scratch.ipynb` (new), produced by your generator script;
3. your scratch folder outside the repository.

For a **new** course (56-58) you also create its module and its hand-written lab notebook `notebooks/<course-id>/notebook.ipynb`; the coordinating agent wires it into the catalogue (see the status document, section 6).

Do not edit anything else: not the builder, tests, frontend, tools, other courses or generated notebooks. If a shared tool looks wrong, say so in your report. No git commands that change anything. Do not run Django tests or `manage.py` commands while other courses are being edited.

**Staging rule.** The Academy builds every course when Django imports it, so a half-finished module breaks everyone. Write your module in your scratch folder, run `NBPY tools/academy/validate_course.py <module> --module-path <draft.py> --skip-notebooks` until it passes, and only then copy it over the repository file. Repeat for later fixes.

## 3. Task A: detailed lessons

Convert every lesson to a dict:

```python
{
    "title": ...,          # FROZEN: copy exactly (copy by script from tools/academy/frozen/<course-id>.json)
    "definition": ...,     # FROZEN
    "application": ...,    # FROZEN
    "pitfall": ...,        # FROZEN
    "objectives": ["...", "...", "..."],          # exactly 3, specific and checkable
    "sections": [{"title": "...", "body": "..."}, ...],   # 3 or 4
    "example": {"title": "Worked example: ...", "body": "..."},
    "code": {"title": "...", "source": "...", "explanation": "..."},  # at least two thirds of the lessons
    "practice": ["...", "...", "..."],             # 3 or 4
    "build_step": 3,       # the from-scratch step this lesson prepares; at least half the lessons
}
```

**Frozen fields** must stay byte-for-byte identical: they are vetted quiz options, lesson ids key saved progress, and the validator compares them with `tools/academy/frozen/`.

**Sections.** 3 or 4 per lesson, 110 to 260 words each, each a distinct angle: the intuition or mechanism; the mathematics (a derivation with every symbol defined); the algorithm step by step; design choices and trade-offs; computational cost and scaling; how to evaluate it; how it fails in practice. Do not repeat the definition, application or pitfall: they are shown around your sections.

**Text format** (rendered by the frontend's `RichText`, not Markdown):

- One line per paragraph; separate paragraphs with `"\n\n"`. Build long bodies with implicit string concatenation in parentheses.
- `- ` starts a bullet, `1. ` a numbered item.
- A line indented by **exactly four spaces** is a display line for an equation or pseudo-code. Use display lines only for equations and pseudo-code, never prose; never write a body as an indented triple-quoted string.
- No Markdown (`**bold**`, backticks, `#` headings), no LaTeX (`$...$`, `\frac`), no HTML. Mathematics in Unicode: σ Σ √ ≤ ≥ ≈ ∈ ∂ ∇ ⊙ ᵀ ŷ θ γ ε π ⌊ ⌋, and `x_i`, `x²` or `x^2`.
- British spelling, as in the existing text (optimise, normalise, behaviour, colour, neighbour).

**Worked example.** 110 to 260 words with concrete numbers. Compute every number in a script and keep its output.

**Code.** At most 32 lines; only the standard library, numpy, pandas, scipy and scikit-learn (no matplotlib, no torch); seeded; no files, no network; under 2 s; prints its results. The `explanation` (40 to 120 words) quotes the actual printed numbers. The validator runs every snippet and prints its output, and the backend tests execute every snippet too.

**Practice.** 3 or 4 specific tasks; at least one per lesson refers to a concrete function or section of the build notebook (or the lab notebook).

**Accuracy first.** No invented facts, numbers, papers or URLs; no new references unless you fetched the page and confirmed it. Facts about published methods stated from memory must be well established; list them under "not verified" in your report.

## 4. Task B: "Build it from scratch"

Add to `SPEC`:

```python
"from_scratch": {
    "title": "...",
    "summary": "Two short paragraphs (one line each, separated by \n\n): what you build, why building it yourself matters, what you need first.",
    "notebook": {
        "path": "<course-id>/build_from_scratch.ipynb",
        "title": "...",
        "description": "One or two sentences on what the notebook contains.",
    },
    "estimated_minutes": 150,   # realistic, at least 90
    "steps": [   # 6 to 10
        {"title": "...", "goal": "One or two sentences.",
         "you_write": ["function_name(signature)", "..."],
         "check": "A concrete checkpoint with real numbers from your run."},
    ],
    "outcome": "One or two sentences with the measured end result of your run.",
},
```

Steps match the notebook's step sections one-to-one: heading exactly `## Step N · <title>`; `you_write` entries start with the names of that section's ✍️ stubs.

Write the notebook with a generator script in your scratch folder that does `sys.path.insert(0, "<REPO>/tools/academy")`, `from nbkit import ...`, and `write("<course-id>", tier, cells, filename="build_from_scratch.ipynb")`. Structure:

1. Title, "What you will build" (the ✍️ functions), learning objectives.
2. `md(HOW_TO)`.
3. Dependencies: tier, nothing downloaded, every random number seeded, runtime.
4. Setup: one code cell with the imports followed by `+ PRACTICE`.
5. One section per step: explanation and mathematics (LaTeX is fine in notebook markdown), then each exercise: `your_turn(...)` → `reference(...)` defining `<name>_reference` → stub (`def <name>(...):`, docstring, `# ✍️ Your code here (hint)`, `raise NotImplementedError`) → check cell `<name> = practice("<name>", <name>, <name>_reference, cases=[...])` with at least two cases including an edge case → "Expected behaviour" with numbers from the actual run. Prefer functions; a class stub needs a matching `<Name>_reference` class and a small function that exercises it for `practice`.
6. Integration: assemble the pieces into the working system and run it end to end; "What to notice" with numbers matching the output; evaluate on fresh seeds if you tuned on others, and say so.
7. Exercises (at least two more ✍️ with `practice` checks, plus open questions), a common-errors table, a summary.

Rules (repository checker plus validator):

- Tier 2 or lower: standard library, numpy, matplotlib, pandas, scipy, scikit-learn. No torch.
- Must run in JupyterLite (Pyodide): no threading, multiprocessing, subprocess, sockets or asyncio servers; no network; files only inside a `tempfile.TemporaryDirectory()` you clean up; no `!` or `%pip`. `sqlite3` from the standard library is available in Pyodide.
- Every random number seeded; whole notebook under 60 s on CPython (measure it).
- Each ✍️ stub has exactly one `<name>_reference` in a `reference()` cell.
- The shipped notebook (stubs unfilled) runs top to bottom without errors; in solved mode every exercise reports ✅.
- Every claim in "Expected behaviour" and "What to notice" matches the output. Run `NBPY tools/academy/run_notebook.py notebooks/<course-id>/build_from_scratch.ipynb` (and with `--solved`) and read it.
- Report results honestly, including when a from-scratch method loses to a baseline.

## 5. Verification, required before you finish

1. `NBPY tools/academy/validate_course.py <module>` prints `PASS` (it runs the repository notebook checker with `--execute` and the solved runs).
2. Read the code outputs it prints and your notebook outputs; fix any claim that does not match.
3. Keep your generator scripts in your scratch folder so the notebook and module can be regenerated.

## 6. Final report (your last message)

- Files changed or created.
- The validator's final lines (PASS, lesson count, code count, words).
- A compact table of every numeric claim in your examples, code explanations and notebook text, each with the output line that supports it.
- Anything not verified (facts from memory, tuning seeds, simplifications).
