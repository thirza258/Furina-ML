# Data Science Studio and Academy

Furina ML has two complementary product domains:

| Domain | Question it answers | Where it lives |
|---|---|---|
| Traditional ML Workbench | *What can we predict?* | `/app/preprocessing`, `/app/training`, `/app/evaluation`, `/api/` |
| Data Science Studio | *What happened, why, and what does the evidence support?* | `/app/datascience/*`, `/api/datascience/` |
| Data Science Academy | *How do the methods work, and how do I practise them?* | `/app/datascience/academy/*` |

The Studio is not a second ML trainer. It imports, profiles, explores,
tests, visualises, transforms and reports on data. It shares datasets with the
workbench by reference, and every result is pinned to an immutable dataset
version.

## Architecture

```
backend/datascience/
├── models.py                 projects, datasets, versions, profiles, sessions,
│                             pipelines, charts, experiments, reports, notebooks, jobs
├── serializers.py            output shapes and request validation
├── views.py                  Studio API (/api/datascience/)
├── academy_views.py          Academy API (/api/datascience/academy/)
├── academy/
│   ├── builder.py            expands compact course specs into lessons, checks and exams
│   ├── specs_*.py            58 course definitions (fundamental, intermediate, advanced,
│   │                         expert; specs_ai_systems holds courses 51-58)
│   ├── labs.py               10 practical laboratories
│   └── paths.py              4 learning paths, 8 specializations, 4 certificates
├── services/
│   ├── ingest.py             CSV/TSV/Excel/JSON/JSONL/Parquet/Feather/SQLite/ZIP import
│   ├── profiling.py          column profiles, quality warnings, recommendations
│   ├── descriptive.py        descriptive statistics
│   ├── distributions.py      12 SciPy distributions, fitting, goodness of fit
│   ├── hypothesis.py         14 tests, effect sizes, power, bootstrap, permutation
│   ├── correlation.py        Pearson/Spearman/Kendall, partial correlation
│   ├── eda.py                univariate/bivariate/multivariate EDA and report
│   ├── wrangling.py          21 transformations and a safe expression interpreter
│   ├── pipeline.py           recipe execution into a new immutable version
│   ├── visualization.py      chart data builders and SVG/PNG export
│   ├── reporting.py          Markdown/HTML/DOCX/PDF/ipynb export
│   ├── python_lab.py         static validation + bubblewrap sandbox
│   ├── assistant.py          optional OpenRouter assistant with a metadata-only policy
│   └── jobs.py               background job dispatcher
├── worker.py                 durable job poller
├── templates_data.py         10 project templates
└── tests/                    statistics, wrangling, API, Academy and Python Lab tests
```

The Django app does not execute fits. Statistical work runs in services; long
runs can be queued as `DataScienceJob` rows and executed by the poller (or by a
future Redis/Celery worker). `run_now=True` executes the same service path in
tests.

## Data integrity

- `DatasetVersion` is immutable. `save()` raises after creation; a
  transformation creates a new version whose `parent` points at its input.
- Every analysis (`AnalysisSession`), statistical test, chart, experiment and
  report references a version id.
- Source datasets are never overwritten. A report keeps the exact version ids,
  analysis ids and chart ids it cites.
- Files live in Django storage (`MEDIA_ROOT/datascience/...`), never in
  PostgreSQL rows. Opening a workbench dataset in the Studio, or a Studio
  version in the workbench, references the same stored CSV without copying it.
- Ownership is scoped by the signed-in user, or by the Django session key for
  anonymous visitors. A guessed UUID does not cross accounts.

## Supported imports

CSV, TSV, TXT (delimiter sniffed), XLSX/XLS, JSON, JSONL/NDJSON, Parquet,
Feather, SQLite and ZIP archives containing a supported tabular file.

Imports are normalized to UTF-8 CSV once; all later analysis reads that one
format. Security controls include a basename-only filename, upload size
ceiling, archive entry count/size/compression-ratio limits, rejection of
absolute paths/`..`/symlinks/encrypted entries, a read-only SQLite connection,
and table-name validation against SQLite's own catalogue. The profile is
computed from at most 100,000 rows and says so; previews read only the first
N rows.

## Statistical behaviour

Every hypothesis test returns:

- the null and alternative hypotheses and the alternative direction;
- assumptions and assumption warnings;
- sample size and the statistics that were used;
- the test statistic, degrees of freedom and p-value;
- a confidence interval where one is meaningful;
- an effect size and a cautious magnitude description where supported;
- an interpretation that explicitly avoids "significant / not significant" as
  a conclusion.

Tests implemented: one-sample t, pooled independent t, Welch t, paired t,
Z-test (mean/proportion), chi-square (independence and goodness of fit), ANOVA,
MANOVA (Rao's F approximation to Wilks' lambda), Mann-Whitney U, Wilcoxon
signed-rank, Kruskal-Wallis, two-sample Kolmogorov-Smirnov, Shapiro-Wilk,
Levene, bootstrap intervals and permutation tests. Power/sample-size
calculations use non-central t distributions (and a normal approximation for
proportions). Multiple testing supports Bonferroni, Holm and Benjamini-Hochberg.

Correlation reports pairwise-complete n in a matrix, adjusted p-values, and a
caveat that association is not causation. Missing values are counted, not
silently imputed. Insufficient samples, singular covariance matrices and
invalid parameters produce readable errors.

## Transformations

The pipeline editor exposes 21 operations: select, deduplicate, drop/fill
missing, replace, rename, cast, split/combine, text operations, datetime
derivation, numeric transforms, normalization, outlier flagging/clipping/
dropping, group aggregation, pivot/melt, join, filter, sort and a custom
formula column.

Preview and execution share the same code. Applying a recipe writes a new
version, stores the recipe and log, and leaves the source untouched. Saved
pipeline recipes can be re-executed or loaded back into the editor.

Expressions (`filter_rows`, `formula`) are evaluated by a small AST
interpreter that permits column names, arithmetic, comparisons, boolean logic
and a fixed function list. There is no `eval`, no attribute access, no imports
and no filesystem access.

## Charts and reports

The chart API computes data for bar, line, area, pie, donut, histogram, box,
violin, density, scatter, bubble, heatmap, ECDF, Q-Q, pair plot, parallel
coordinates, radar, Sankey, treemap, sunburst, candlestick, seasonal
decomposition, point/density maps and network graphs. The browser renders SVG
from that data with a legend, hover titles and a table view; no client-side
charting package is required.

Reports compose dataset metadata, quality findings, executed analyses and saved
charts. Exports: Markdown, standalone HTML, DOCX, PDF and Jupyter Notebook. The
notebook export includes the dataset version id and the analysis configuration.
Reports never invent a result: a project with no analyses says so.

## Python Lab security

Arbitrary Python executes only when isolation is available:

1. **Static validation** rejects imports outside the scientific allowlist,
   dunder attribute access and dangerous builtins (`open`, `exec`, `eval`,
   `compile`, `__import__`, …).
2. **OS sandbox** runs the child under `bubblewrap` with private user/PID/IPC/
   network namespaces, a read-only system image, a temporary work directory and
   no inherited environment. The dataset is copied in and exposed as `df`.
3. **Resource limits** cap address space, CPU time, file size and wall-clock
   time; output and figure counts are capped.

`available_sandbox()` probes bubblewrap rather than trusting the binary's
presence. If the probe fails, execution is refused unless the operator sets
`FURINA_ALLOW_UNSANDBOXED_PYTHON=1` on a trusted single-user host. The API
reports which sandbox ran. The JupyterHub/notebook path remains the stronger
isolation option for public deployments.

### Enabling Python Lab in Docker

Docker's default seccomp/AppArmor profiles prevent the backend container from
creating the user and mount namespaces bubblewrap needs. The default compose
stack therefore reports the Lab as unavailable and refuses to run code. To
enable it explicitly, use the opt-in override:

```sh
docker compose -f docker-compose.yml -f docker-compose.pythonlab.yml up -d --build
```

The override relaxes seccomp and AppArmor for the backend container only; it
does not add capabilities or change the unprivileged user. The Lab still
restricts imports, disables network sockets, limits resources and runs code in
bubblewrap namespaces. Review this trade-off before enabling it on a shared or
public host. For public multi-tenant use, a dedicated runner container or the
existing JupyterHub notebook path is preferable.

## Assistant data policy

The optional assistant is off unless `OPENROUTER_API_KEY` is configured. The
server assembles context from stored column metadata, quality warnings, saved
chart configuration and executed summary results. Raw rows, preview arrays and
chart point arrays are not sent. The prompt requires the model to use only
supplied numbers, label interpretations, avoid causal claims from correlation
and refuse professional financial or clinical advice. Generated code is
returned for inspection; it is never run automatically.

## Academy

- 58 courses across four levels: 12 Fundamental, 12 Intermediate, 17 Advanced,
  17 Expert; 654 lessons. Courses 51-58 extend the Academy into machine
  learning disciplines: computer vision, recommendation systems, reinforcement
  learning, graph machine learning, production ML engineering, vector search
  and retrieval, language models and diffusion models.
- Each lesson has objectives, sections, a worked example, practice, a notebook,
  references and a meaningful multiple-choice knowledge check with an
  explanation. Each course has an examination (sampled from the lesson checks,
  answers hidden by the API) and, where appropriate, a capstone.
- Courses 51-58 (`academy/ml_courses/`) and, as the rollout in
  `docs/academy-rollout-status.md` proceeds, courses 1-50 (`academy/ds_courses/`)
  use **detailed lessons**: several
  teaching sections with the mathematics, a worked example whose numbers are
  computed, a short runnable code snippet (the tests execute every one) and
  lesson-specific practice. Each also has a **Build it from scratch** project:
  a guided, hand-written notebook (`notebooks/<course>/build_from_scratch.ipynb`)
  in which learners implement the course's core system step by step (a
  convolutional network, a recommendation engine, a cart-pole environment and
  its agents, a graph neural network, an ML serving engine, a vector database,
  a transformer language model, a diffusion model), each step checked
  against hidden reference solutions. The course page lists the steps and the
  lessons that prepare each one.
- Four learning paths, seven optional specializations, ten labs and four
  completion certificates. Certificates require stored lesson checks, passed
  examinations, reviewed capstones/labs, and are explicitly not accredited
  qualifications. Each certificate lists its courses in `paths.py`, so adding a
  course never changes what an existing certificate requires.
- One starter notebook per course plus one per lab is generated by
  `python manage.py generate_datascience_notebooks` into the repository's
  `notebooks/` tree, so the existing JupyterLite, JupyterHub, Colab and download
  paths work unchanged. A course whose spec sets `notebook_authored` has a
  hand-written notebook instead, with ✍️ exercises that learners implement and
  checks that compare them with hidden reference solutions; the command checks
  that it exists and never overwrites it. Courses 51-58 work this way.

Assessment endpoints require an account. Examinations are graded on the
server against the catalogue. Written assignments, capstones and labs are
recorded with `needs_review`/`submitted` status and are not auto-graded.
Certification status computes eligibility from stored records; nothing is
awarded because a page was opened.

## API summary

All routes are under `/api/datascience/`.

| Method | Route | Purpose |
|---|---|---|
| GET | `dashboard/` | Studio totals and capabilities |
| GET/POST | `projects/` | List/create projects |
| GET/PATCH/DELETE | `projects/{id}/` | Project detail/update/delete |
| POST | `datasets/upload/` | Import a supported file |
| POST | `datasets/share/` | Open a workbench CSV by reference (only one the requester can see) |
| GET | `datasets/`, `datasets/{id}/` | List/detail datasets |
| GET | `datasets/{id}/versions/` | Version history |
| GET | `datasets/{id}/preview/`, `profile/` | Latest preview/profile |
| POST | `datasets/{id}/to-workbench/` | Open in the ML workbench |
| GET | `versions/{id}/`, `preview/`, `profile/`, `download/` | Version operations |
| GET | `versions/compare/?a=&b=` | Schema/quality comparison |
| POST | `eda/` | Exploratory analysis |
| POST | `statistics/` | Dispatch descriptive/distribution/test/… |
| POST | `hypothesis-tests/` | One hypothesis test |
| POST | `correlations/`, `correlations/partial/` | Correlation |
| GET/POST | `distributions/` | Catalogue/evaluate |
| POST | `power/`, `assumptions/`, `multiple-testing/` | Inference utilities |
| POST | `transformations/preview/`, `transformations/` | Preview/execute a recipe |
| GET/POST | `pipelines/` | Saved recipes |
| GET/POST | `visualizations/` | Saved charts |
| GET | `visualizations/{id}/export/?format=svg\|png\|html` | Chart export |
| GET/POST | `reports/` | Reports |
| GET | `reports/{id}/export/?format=html\|markdown\|pdf\|docx\|ipynb` | Report export |
| GET/POST | `experiments/`, `experiments/compare/?ids=` | Tracked analyses |
| GET | `jobs/`, `jobs/{id}/` | Background job status |
| GET | `artifacts/{id}/?kind=` | Resolve a saved visualization, report, notebook or version |
| GET/POST | `python-lab/` | Sandbox status/execution |
| GET/POST | `notebooks/` | Notebook artifacts |
| GET/POST | `assistant/` | Optional AI assistant |
| GET | `academy/`, `academy/courses/`, `academy/courses/{id}/`, `academy/courses/{id}/lessons/{lesson}/` | Academy catalogue |
| POST | `academy/courses/{id}/exam/` | Grade an examination |
| GET/POST | `academy/enrollments/`, `academy/progress/` | Enrollment/progress |
| GET/POST | `academy/labs/`, `academy/labs/{id}/submissions/` | Labs |
| GET | `academy/paths/`, `academy/specializations/`, `academy/certifications/` | Paths and certificates |
| GET | `academy/certifications/{id}/status/` | Eligibility |

Long-running requests accept `"async": true` where supported and return a job
row instead of blocking.

## Tests

```sh
cd backend
python manage.py test datascience.tests          # statistics, wrangling, API, Academy, Lab
python manage.py test lifecycle core academy     # existing platform regression suites
python manage.py test core academy lifecycle datascience
cd ../frontend && npm run build && npm run lint
python notebooks/tools/check_notebooks.py         # structure/tier check for all notebooks
```

The notebook checker can execute the generated notebooks:

```sh
python notebooks/tools/check_notebooks.py --execute notebooks/introduction-to-data-science/notebook.ipynb
```

## Operational limits

- Upload ceiling: `MAX_UPLOAD_BYTES` (default 50 MB).
- Studio version ceiling: `FURINA_DATASCIENCE_MAX_ROWS` (default 1,000,000).
- Python Lab: `FURINA_PYTHON_LAB_TIMEOUT`, `FURINA_PYTHON_LAB_MEMORY_MB`.
- The in-process job poller is disabled under management commands and can be
  disabled with `FURINA_DISABLE_JOB_POLLER=1` when an external worker owns the
  queue.
- Optional notebook libraries are listed in
  `backend/requirements-notebooks.txt`; they are not installed in the main
  image. Install them only in the notebook/worker profile that needs them.