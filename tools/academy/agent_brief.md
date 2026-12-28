# Brief: detail one Academy course and add "Build it from scratch"

You are improving **one** course of the Furina ML Data Science Academy. The course, its module and its build target are named in the message that pointed you here, and listed in `docs/academy-rollout-status.md` (section 5). Read that document's sections 2-5 first, then this brief to the end before you write anything.

Paths:

- `REPO` = the repository root (the folder containing `backend/`, `frontend/`, `notebooks/`, `tools/`).
- `NBPY` = the notebook environment's Python, an **absolute path** (status document, section 9). Export it as `ACADEMY_NB_PYTHON` too; the validator runs snippets from another working directory, so a relative path fails with FileNotFoundError.
- Your scratch folder: any folder **outside the repository**, named after your course id. If the status document lists a scratch folder with earlier work on your course (section 5, "Resuming"), read it first and reuse what is sound.

## 1. What exists

- Your course's `SPEC` is in `REPO/backend/datascience/academy/ds_courses/<module>.py` (courses 1-50) or `ml_courses/<module>.py` (51-58). Lessons are compact 4-tuples `(title, definition, application, pitfall)` until someone details them.
- `REPO/backend/datascience/academy/builder.py` accepts **detailed lesson dicts** and a course-level **`from_scratch`** build. Read the docstring of `ml_courses/__init__.py`, then `validate_detailed_lesson`, `build_from_scratch` and `build_lesson` in `builder.py`.
- **Reference implementations, copy their quality and format.** Courses 1-24 and 26 (`ds_courses/`) and 51-58 (`ml_courses/`) are done, each with `notebooks/<course-id>/build_from_scratch.ipynb`. Good models: `ds_courses/statistics_fundamentals.py`, `ds_courses/hypothesis_testing.py`, `ml_courses/reinforcement_learning.py` (the reviewed pilot). Read the build spec of every earlier course whose topic overlaps yours (section 5 lists every build target) and go beyond it instead of repeating it; point learners to it in your text.
- The frontend renders, for a detailed lesson: "What it is" (definition), **your sections**, "How it is used" (application), "Common mistake" (pitfall), your worked example, your code block, your practice list, and a callout linking the lesson to its build step. The course page renders "Build it from scratch": each step's goal, "You write" items and checkpoint, the outcome and the build notebook's links.
- Courses 1-50 have a **generated** lab notebook `notebooks/<course-id>/notebook.ipynb` (`generate_datascience_notebooks`). Leave it alone; you add `build_from_scratch.ipynb`.
- Tools in `REPO/tools/academy/`: `nbkit.py` (notebook authoring), `run_notebook.py` (execute; `--solved` swaps stubs for references), `validate_course.py` (the gate), `freeze_course.py` (snapshots), `frozen/` (snapshots).
- Notebook house style: `REPO/notebooks/README.md`.

## 2. Scope: what you may change

Only these:

1. your course module (`ds_courses/<module>.py`);
2. `REPO/notebooks/<course-id>/build_from_scratch.ipynb` (new), produced by your generator script; the validator reads the notebook only from this path, so write it there;
3. your scratch folder outside the repository.

Do not edit anything else: not the builder, tests, frontend, tools, the status document, other courses, frozen snapshots or generated notebooks. If a shared tool looks wrong, say so in your report. **No git commands that change anything** (no pull, commit, checkout or stash). **Do not run Django tests or `manage.py`** while other courses are being edited. **Do not spawn sub-agents.**

**Staging rule.** The Academy builds every course when Django imports it, so a half-finished module breaks everyone. Write your module in your scratch folder, run `NBPY tools/academy/validate_course.py <module> --module-path <draft.py> --skip-notebooks` until it passes, and only then copy it over the repository file. Repeat for later fixes. Build the module with an assembler script that copies the frozen fields from `tools/academy/frozen/<course-id>.json` and keeps every other `SPEC` key unchanged.

## 3. Frozen sentences: check them, never edit them

Each lesson's `title`, `definition`, `application` and `pitfall` are **frozen**: vetted quiz options, lesson ids key saved progress, and the validator compares them byte for byte with `tools/academy/frozen/`.

But they are not always right. In courses 1-23, **19 frozen sentences turned out to be wrong, unsupported or out of date**, and the coordinator corrected them (the list is in the status document, "Frozen-text corrections"). Typical faults:

- the direction of an effect is backwards ("overstates" where it understates; "anti-conservative in the smaller group" when it depends on which group has the larger variance);
- a test's null hypothesis is mixed up (a unit-root test's null is the unit root);
- the mechanism is wrong (assigning by session biases the estimate through carry-over; it does not understate the standard error);
- an empirical claim with no support ("readers assume the narrowest interpretation");
- an overstatement ("almost no power" when it catches strong skew half the time);
- library behaviour that changed (pandas 3: Copy-on-Write, `stack` keeps NaN, single-key `sort_values` is not stable, `==` between aware and naive timestamps returns False).

So: **check every frozen sentence**, by simulation or by running the library where you can. If one is wrong or unsupported, **do not edit it**; report it at the top of your final report with a suggested replacement of similar length (a definition stays under 220 characters and must not open with the lesson's own name). Teach the correct version in your sections without quoting or arguing with the frozen sentence ("the pitfall above says…"), so the page reads correctly after the coordinator fixes it. A frozen definition whose first words repeat the title triggers a validator warning; ignore it.

## 4. Task A: detailed lessons

Convert every lesson to a dict:

```python
{
    "title": ...,          # FROZEN: copy exactly, by script, from tools/academy/frozen/<course-id>.json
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

**Sections.** 3 or 4 per lesson, 110 to 260 words each, each a distinct angle: the intuition or mechanism; the mathematics (a derivation with every symbol defined); the algorithm step by step; design choices and trade-offs; computational cost and scaling; how to evaluate it; how it fails in practice. Do not repeat the definition, application or pitfall: they are shown around your sections.

**Text format** (rendered by the frontend's `RichText`, not Markdown):

- One line per paragraph; separate paragraphs with `"\n\n"`. Bullet or numbered items of one list are separated by a single `"\n"`. Build long bodies with implicit string concatenation in parentheses.
- `- ` starts a bullet, `1. ` a numbered item.
- A line indented by **exactly four spaces** is a display line for an equation or pseudo-code. Use display lines only for equations and pseudo-code, never prose; never write a body as an indented triple-quoted string.
- No Markdown (`**bold**`, backticks, `#` headings), no LaTeX (`$...$`, `\frac`), no HTML. Two `$` signs in one body look like LaTeX to the validator; write money as £ or "dollars". Mathematics in Unicode: σ Σ √ ≤ ≥ ≈ ∈ ∂ ∇ ⊙ ᵀ ŷ θ γ ε π ⌊ ⌋, and `x_i`, `x²` or `x^2`.
- British spelling, as in the existing text (optimise, normalise, behaviour, colour, neighbour).

**Worked example.** 110 to 260 words with concrete numbers. Compute every number in a script and keep its output.

**Code.** At most 32 lines; only the standard library, numpy, pandas, scipy and scikit-learn (no matplotlib, no torch); seeded; no files, no network; under 2 s; prints its results. The `explanation` (40 to 120 words) quotes the actual printed numbers. The validator runs every snippet as a script; the backend test runs it with `exec` inside a registered module (`__name__ == "__snippet__"`), so `@dataclass`, pickling and `if __name__ == "__main__":` must behave in both. Test both ways: `NBPY snippet.py` and `exec(compile(src, "s", "exec"), mod.__dict__)` with `mod` registered in `sys.modules`.

**Practice.** 3 or 4 specific tasks; at least one per lesson refers to a concrete function or section of the build notebook.

**Accuracy first.** No invented facts, numbers, papers or URLs; no new references unless you fetched the page and confirmed it. Facts about published methods stated from memory must be well established; list them under "not verified" in your report. Check the direction of every comparative claim ("overstates", "too wide", "conservative", "biased towards") against a computation.

## 5. Task B: "Build it from scratch"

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

Steps match the notebook's step sections one-to-one: heading exactly `## Step N · <title>`; `you_write` entries start with the names of that section's ✍️ stubs. Every step should be linked from at least one lesson (`build_step`); the validator warns otherwise.

Write the notebook with a generator script in your scratch folder that does `sys.path.insert(0, "<REPO>/tools/academy")`, `from nbkit import ...`, and `write("<course-id>", tier, cells, filename="build_from_scratch.ipynb")` (the default filename is `notebook.ipynb`: always pass `filename=`). Structure:

1. Title, "What you will build" (the ✍️ functions), learning objectives.
2. `md(HOW_TO)`.
3. Dependencies: tier, nothing downloaded, every random number seeded, runtime.
4. Setup: one code cell with the imports followed by `+ PRACTICE`.
5. One section per step: explanation and mathematics (LaTeX is fine in notebook markdown), then each exercise: `your_turn(...)` → `reference(...)` defining `<name>_reference` → stub (`def <name>(...):`, docstring, `# ✍️ Your code here (hint)`, `raise NotImplementedError`) → check cell `<name> = practice("<name>", <name>, <name>_reference, cases=[...])` with at least two cases including an edge case → "Expected behaviour" with numbers from the actual run. Prefer functions; a class stub needs a matching `<Name>_reference` class and a small function that exercises it for `practice`.
6. Integration: assemble the pieces into the working system and run it end to end; "What to notice" with numbers matching the output; evaluate on fresh seeds if you tuned on others, and say so.
7. Exercises (at least two more ✍️ with `practice` checks, plus open questions), a common-errors table, a summary.

**How `practice()` judges an answer** (`nbkit.PRACTICE`):

- it calls the learner's function and the reference with **the same argument objects**, so test cases must not contain generators, iterators or objects either function mutates; pass fresh copies or immutable values;
- numbers are compared with `np.allclose` (`equal_nan=True`, so NaN equals NaN); text such as `"3"` is **not** accepted where a number is expected;
- lists and tuples are compared element by element, dicts by keys and values (key order ignored); an ndarray is not accepted where the reference returns a list;
- it does not check types beyond that. When the type matters (a tuple, a dataclass, an exact dtype), add a small probe function that returns what must match (type names, shapes, flags) and check that, as courses 1, 6 and 13 do;
- if the learner's function raises `NotImplementedError`, the check shows ✍️; it falls back to the reference so later cells still run.

**A stub** is a code cell containing both `raise NotImplementedError` and `# ✍️ Your code here`. Do not put the text `raise NotImplementedError` in any other cell unless it re-raises inside a probe; the validator and the backend test count stubs by both markers.

Rules (repository checker plus validator):

- Tier 2 or lower: standard library, numpy, matplotlib, pandas, scipy, scikit-learn. No torch, no statsmodels, no lifelines, no networkx: check your implementations against scipy, scikit-learn, pandas, hand-worked small cases or recovery of known simulation parameters.
- Must run in JupyterLite (Pyodide): no threading, multiprocessing, subprocess, sockets or asyncio servers; no network; files only inside a `tempfile.TemporaryDirectory()` you clean up; no `!` or `%pip`. `sqlite3` from the standard library is available; its version may be older than CPython's, so print `sqlite3.sqlite_version` and avoid syntax newer than SQLite 3.25 unless you need it.
- Every random number seeded; whole notebook under 60 s on CPython (measure it; Pyodide is slower, so aim lower).
- Each ✍️ stub has exactly one `<name>_reference` in a `reference()` cell.
- The shipped notebook (stubs unfilled) runs top to bottom without errors; in solved mode **every** stub reports ✅ at least once (the validator compares the ✅ count with the stub count).
- `run_notebook.py` cuts each cell's printed output at 1,500 characters; split long tables across cells so every claim stays checkable.
- Every claim in "Expected behaviour" and "What to notice" matches the output. Run `NBPY tools/academy/run_notebook.py notebooks/<course-id>/build_from_scratch.ipynb` (and with `--solved`) and read it.
- Report results honestly, including when a from-scratch method or a fancy model loses to a simple baseline.
- **Held-out discipline.** Tune on training or validation data and on development seeds; touch test data and fresh seeds once, at the end, and say in the notebook which seeds were used for what. If you saw test results while developing, draw a new test split or new seeds and say so.

## 6. Verification, required before you finish

1. `ACADEMY_NB_PYTHON=$NBPY $NBPY tools/academy/validate_course.py <module>` prints `PASS` on the **repository** module (it runs the repository notebook checker with `--execute` and the solved runs).
2. Read the code outputs it prints and your notebook outputs; fix any claim that does not match. A script that flags every number in your prose that does not appear in a saved output catches most mistakes.
3. Keep your generator and assembler scripts in your scratch folder so the notebook and module can be regenerated.

## 7. Final report (your last message)

1. **Frozen sentences that are wrong or unsupported** first, each with the evidence and a suggested replacement; or "none found".
2. Files changed or created.
3. The validator's final lines (PASS, lesson count, code count, words, ✅ count).
4. A compact table of every numeric claim in your examples, code explanations and notebook text, each with the output line that supports it.
5. Anything not verified (facts from memory, tuning and seeds, simplifications), and any shared tool that looked wrong.
