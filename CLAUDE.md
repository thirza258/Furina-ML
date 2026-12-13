# Furina ML

Educational ML Platform (Django REST Framework + React TypeScript Vite + Docker + PostgreSQL)

## Essential Commands
- **Full stack**: `docker compose up -d --build` (runs at http://localhost:8080)
- **Backend dev**: `docker compose up -d db` && `python backend/manage.py runserver`
- **Backend tests**: `python backend/manage.py test [app.tests]` (e.g. `academy.tests`, `core.tests`)
- **Backend migrations**: `python backend/manage.py makemigrations && python backend/manage.py migrate`
- **Frontend dev**: `npm run dev --prefix frontend` (Vite dev server)
- **Frontend build & lint**: `npm run build --prefix frontend` / `npm run lint --prefix frontend`
- **Desktop dev**: `pip install -r desktop/requirements.txt` && `python desktop/run.py`
- **Desktop tests**: `cd desktop && python -m unittest discover -s tests -t . -v`
- **Desktop smoke test**: `QT_QPA_PLATFORM=offscreen python desktop/run.py --smoke-test --skip-onboarding --workspace /tmp/furina-smoke`
- **Desktop release**: push git tag `v<version>` (or `desktop-v<version>`); the workflow stamps the tag version and attaches Setup.exe/tar.gz/dmg to a GitHub release

## Project Structure
- `backend/`: Django 5.2 backend, DRF, PostgreSQL, auth, APIs.
  - `academy/`: Courses, lessons, quizzes, progress tracking, JupyterHub, notebook grading.
  - `core/`: The workbench — dataset upload, training, evaluation, prediction, health,
    OAuth2. Its ML engine (`core/ml/`) is Django-free and reusable.
  - `lifecycle/`: The ML lifecycle platform — dataset versions, experiments, runs,
    jobs, model registry, deployments, monitoring. See `docs/lifecycle.md`.
  - `datascience/`: The Data Science Studio and Academy — projects, immutable
    dataset versions, profiling, EDA, statistics, wrangling, visualization,
    reports, Python Lab, jobs and the 50-course Academy. See `docs/datascience.md`.
  - `furinaml_settings/`: Django settings, ASGI/WSGI configuration.
- `desktop/`: Native PyQt6 desktop platform. `app/execution/` holds the local and
  remote execution providers; `app/local/` wraps shared `core.ml`; `app/ui/`
  contains pages/widgets. `build/` has the PyInstaller spec and Inno Setup
  script. It must import the shared `backend/core/ml` engine, never duplicate it.
- `frontend/`: React 18, TypeScript, Tailwind CSS, Vite frontend.
  - `src/interface/`: API shape mirrors (`MlTypes.ts`, `LifecycleTypes.ts`) — the single
    source of truth for API types. Never declare a local copy of an API shape.
  - `src/services/services.ts`: the only HTTP layer; pages never build requests themselves.
  - `src/interface/DataScienceTypes.ts`: API shapes for `/api/datascience/`.
  - `src/pages/dataScience/`: Studio and Academy pages; `src/context/DataScienceProvider.tsx`
    holds the selected project/dataset/version and `src/components/dataScience/` the shared
    chart renderer and workspace shell.
- `notebooks/` & `jupyter/`: Jupyter interactive materials and Hub configs.

## Architectural Rule
**Django orchestrates ML; it does not execute it.** Views validate and enqueue a
`lifecycle.Job`; `lifecycle/worker.py` runs it via `lifecycle.services`. Fitting logic
lives only in `core/ml/`. Adding an endpoint must not add a fit to a request handler.

**The desktop reuses `core/ml/` and never fits on the Qt thread.** Pages submit a
`TrainingRequest` to an `ExecutionProvider`; background workers fit, poll and
persist. Do not create desktop copies of the trainer, dataset reader or registry.

`/api/lifecycle/` is additive. The legacy `/api/datasets/`, `/api/train/`, `/api/runs/`
response shapes are frozen contracts asserted by `core/tests.py` and consumed by the
shipping frontend — extend, never mutate.

## Efficiency Rules
- **Targeted scope**: Inspect and modify only relevant app files.
- **Targeted tests**: Run specific test cases rather than the entire test suite
  (`manage.py test lifecycle`, `core.tests.TrainingTests`, …).
- **Minimal output**: Use `git diff --stat` and targeted excerpts; return concise summaries.
- **Verify**: `manage.py test lifecycle core academy datascience` and
  `npm run build --prefix frontend` must both pass before reporting work done.
