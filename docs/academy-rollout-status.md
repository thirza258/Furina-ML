# Academy rollout and workbench ownership: implementation status

Last updated 2026-12-28. This is the hand-over document for the agent that continues this work. It records what the user decided, what is finished, and exactly what remains, with the tools and checks to use. Update the checklists as you go.

## 1. Decisions the user made (2026-12-25)

After courses 51-55 shipped with detailed lessons and "Build it from scratch" notebooks, the user chose:

| Question | Decision |
|---|---|
| How far to take courses 1-50, which still have 4-sentence lessons | **Full treatment, in batches.** Every course gets detailed lessons and a `build_from_scratch.ipynb`, one level at a time (12 Fundamental first, then Intermediate, Advanced, Expert). Each batch is verified, then committed and pushed to `main` before the next starts. The user approved committing per batch. |
| Where the remaining "Build Your Own" projects go | **Three new courses, 56-58:** vector search and retrieval (build a vector database), language models from scratch (build an autoregressive LLM), diffusion and generative models (build a diffusion model). Each has 12 detailed lessons and a build notebook. |
| The workbench IDOR (any visitor can list, download and use every workbench dataset and run; the Studio's share endpoint can reach any dataset) | **Add per-user ownership.** New uploads and runs belong to the signed-in user or the browser session, and each user sees only their own. Existing records without an owner stay visible to everyone. |

The user knows this costs a lot: courses 51-55 took about 2.8M tokens and hit the 5-hour usage limit once. Courses 1-50 are about ten times that and will span many usage windows.

## 2. Current state of the repository

Last updated 2026-12-28, when the user stopped all course agents and asked for this hand-over.

- Work happens on branch `feat/jupyter` and is pushed to both `feat/jupyter` and `main`. Run `git pull origin main` before starting (the user's standing rule).
- Commits of this rollout (see `git log`):
  - `b2c4a96` prepares the rollout: courses 1-50 split into one module each under `ds_courses/`, the tools in `tools/academy/`, frozen snapshots, this document, and the release workflow pinned to commit SHAs.
  - `41cbfbc` gives workbench datasets and runs an owner (section 10).
  - `5b61c0e` (batch 1) details the 12 Fundamental courses (1-12), makes the academy tests batch-proof (section 7), corrects wrong frozen sentences, makes `practice()` treat NaN as equal to NaN, and makes the validator require a ✅ for every ✍️ stub.
  - `58a6a14` adds courses 56-58 (vector search, language models, diffusion models) and wires them in (58 courses, 654 lessons, 8 specializations). `practice()` rejects text where a number is expected.
  - The batch 2 commit (the one that adds this paragraph) details courses 13-24 and course 26, with their frozen-text corrections, and rewrites `tools/academy/agent_brief.md` with everything learned so far.
- **Done:** courses 1-24, 26 and 51-58 (37 of 58). **To do:** 25 and 27-50 (24 courses). Section 5 has the status of each.
- **†** marks courses 20, 21, 24 and 26: their validator passes (re-run by the coordinator), but their agents were stopped before writing the final report, so nobody has checked their frozen sentences or their numeric claims table. Do that first (section 4, "Review of a † course").
- **No agent is running.** Partial work of the stopped courses is saved locally in the git-ignored folder `.academy-wip/` (section 5, "Resuming"); nothing partial is in the repository.

## 3. What is finished

### Courses 51-55 (done, shipped in `9bbf1f4`)

| # | Course id | Module | Build notebook builds | Exercises |
|---|---|---|---|---|
| 51 | `computer-vision` | `ml_courses/computer_vision.py` | a CNN in NumPy with backprop and gradient checks | 24 |
| 52 | `recommendation-systems` | `ml_courses/recommendation_systems.py` | a recommendation engine (BPR, re-ranking, cold start, API) | 22 |
| 53 | `reinforcement-learning` | `ml_courses/reinforcement_learning.py` | a cart-pole environment plus Q-learning and REINFORCE agents | 20 |
| 54 | `graph-machine-learning` | `ml_courses/graph_machine_learning.py` | a GCN with manual backward, Adam, GraphSAGE | 22 |
| 55 | `production-ml-engineering` | `ml_courses/production_ml_engineering.py` | an in-process serving engine (registry, batching, cache, canary, drift) | 20 |

Each has 12 detailed lessons, every lesson with code, a hand-written lab notebook (`notebook.ipynb`) and a build notebook (`build_from_scratch.ipynb`). **Use them as the quality and format reference**; the reinforcement-learning course was the reviewed pilot.

### Platform support (done)

- `builder.py` accepts **detailed lesson dicts** next to compact tuples (`validate_detailed_lesson`, `build_lesson`) and a validated course-level **`from_scratch`** build (`build_from_scratch`). Lessons expose `code` and `build_step`; courses expose `from_scratch` and `has_from_scratch`. Quiz and exam are derived identically for both formats.
- `builder._phrase` keeps acronyms and names in generated quiz text ("VC dimension", not "vc dimension").
- Certificates list their courses explicitly in `paths.py`, so new courses never change what an existing certificate requires.
- `generate_datascience_notebooks` never overwrites hand-written notebooks (`notebook_authored`) and fails if a declared `from_scratch` notebook is missing.
- Frontend: `components/dataScience/RichText.tsx` renders lesson prose (paragraphs, `- ` bullets, `1. ` lists, 4-space display lines); `AcademyLesson.tsx` shows code walkthroughs and build-step callouts; `AcademyCourse.tsx` has the "Build it from scratch" section; `AcademyNotebookLinks` takes a per-notebook description; types in `DataScienceTypes.ts`.
- Tests in `backend/datascience/tests/test_academy.py`: detailed courses, every lesson snippet executes, hand-written notebooks have one reference per stub, the API exposes `from_scratch` and `code`.
- Desktop: `desktop/app/ui/pages/academy.py` lists DS01-DS55 and shows every notebook in a course folder, so new build notebooks appear automatically.

## 4. Tools and workflow

All in `tools/academy/` (committed with the first batch):

| File | Purpose |
|---|---|
| `agent_brief.md` | **The brief for each per-course content agent.** Point every agent at it. |
| `validate_course.py` | The gate for one course. `--module-path draft.py` validates a staged draft; `--skip-notebooks` for a fast loop. Prints `PASS`. |
| `freeze_course.py` | Snapshots a course's four sentences, quiz and exam into `frozen/<course-id>.json`. All 55 are frozen already; freeze new courses 56-58 once their four sentences are reviewed. |
| `nbkit.py` | Notebook authoring helpers (`md`, `code`, `reference`, `your_turn`, `HOW_TO`, `PRACTICE`, `write(..., filename=)`). |
| `run_notebook.py` | Executes a notebook and prints outputs; `--solved` swaps every ✍️ stub for its reference. |

How a course gets done (the coordinator is the agent that reads this document; course agents read `agent_brief.md`):

1. `git pull origin main`, then create the environments (section 9). Check the working tree is clean apart from `.academy-wip/`.
2. Launch **one general-purpose subagent per course** with the prompt template below. Up to about 15 ran in parallel without trouble; more agents means more frequent usage-limit pauses. Mark the course `[~]` in section 5.
3. When an agent reports:
   1. re-run `ACADEMY_NB_PYTHON=$NBPY $NBPY tools/academy/validate_course.py <module>` yourself (it takes one to three minutes); do not trust a reported PASS;
   2. read the report's first section, frozen sentences. For each one the agent shows to be wrong, unsupported or overstated, decide; if you agree, edit the sentence in the module (keep a definition under 220 characters and not opening with the lesson title), run `python3 tools/academy/freeze_course.py <module> --force`, re-run the validator, and log the change under "Frozen-text corrections" (section 6). Sentences that are loose but still true stay;
   3. skim one lesson and the build spec; mark the course `[x]` in section 5.
4. If a usage limit stops an agent, resume it with a message once the limit resets; its work is saved. If an agent is stopped for good, its partial work stays in its scratch folder: move it under `.academy-wip/` and record it in "Resuming".
5. When every course of a batch is `[x]`, run the gate (section 8) on a clean worktree of the commit, then push.

**Prompt template for a course agent** (replace `NN`; paths are for the machine that ran the rollout, adjust `NBPY` and the scratch root):

```text
Your course: course NN of the Data Science Academy, the row numbered NN in section 5 of
<REPO>/docs/academy-rollout-status.md (it names the module under
<REPO>/backend/datascience/academy/ds_courses/, its lesson count and its build target).
The course id is the module's `id`.

Read <REPO>/tools/academy/agent_brief.md first and follow it exactly. Also read sections
2-5 of the status document. If section 5 "Resuming" lists saved work for your course,
read it first and reuse what is sound. Check which earlier courses already build
overlapping pieces and go beyond them rather than repeat them.

Environment:
- NBPY (also ACADEMY_NB_PYTHON, absolute path): <notebook venv>/bin/python
- Your scratch folder (outside the repository): <scratch root>/<course-id>/
- Validator: ACADEMY_NB_PYTHON=$NBPY $NBPY <REPO>/tools/academy/validate_course.py <module>
  (add --module-path <draft> --skip-notebooks while drafting, per the staging rule).

Other courses are being written in parallel: touch only your own files. Do not spawn
sub-agents. If a usage limit interrupts you, your work is saved and you will be resumed.
The validator must print PASS. Finish with the report described in section 7 of the brief.
```

Add one or two sentences naming the earlier courses that overlap (as in the prompts used so far: e.g. "Hypothesis Testing and Experimental Design are done; go beyond them"), and the external libraries that are **not** installed if the topic invites them (statsmodels, lifelines, networkx, geopandas, nltk, gensim): the agent must check against scipy, scikit-learn, pandas or hand-worked cases instead.

**Review of a † course** (20, 21, 24, 26). Their agents were stopped after the validator passed but before the final report. For each: read every frozen sentence (`tools/academy/frozen/<course-id>.json`, `topics`) and check it against the lesson prose and, where it makes a testable claim, a quick simulation; correct and re-freeze as in step 3.2. Then read the notebook's "What to notice" and "Expected behaviour" cells against a `run_notebook.py` output, and the build spec's `check` and `outcome` lines. Their scratch scripts are in `.academy-wip/scratch/<course-id>/`. Remove the † when done.

Lessons learned from courses 1-24, 26 and 51-58:

- Agents that kept their lesson text in files, assembled the module with a script that copies the frozen fields, computed every worked-example number in a separate script, and cross-checked every number in their prose against saved outputs did best. The brief asks for this.
- **Frozen sentences were wrong in about one course in two** (19 sentences in 23 courses): reversed directions, mixed-up null hypotheses, wrong mechanisms, unsupported empirical claims and pandas 3 changes. The brief now tells agents to check them and report, never edit; the coordinator fixes and re-freezes.
- Expect honest negative results and keep them (a CNN losing to logistic regression on clean digits, seasonal naive beating Holt-Winters on one origin, item-item beating BPR).
- The backend test executes snippets differently from the validator (exec in a registered module); a `@dataclass` snippet once passed the validator and failed the test. The test now registers the module, and the brief tells agents to test both ways.
- About 300-500k subagent tokens and 30-60 minutes per course; a full batch of 12 courses with 15 agents in parallel took about an hour of wall-clock time.

## 5. Workstream A: courses 1-50

Each course needs: every lesson converted to a detailed dict, a `from_scratch` spec, and `notebooks/<course-id>/build_from_scratch.ipynb`. The generated lab notebook stays as it is. "Build target" is a suggestion for the agent: it may refine the steps, but each build must implement the course's core methods from scratch and run in under 60 s with tier-2 libraries.

Legend: `[ ]` to do, `[~]` in progress, `[x]` done (validator PASS re-run by the coordinator, agent report reviewed), `[x]†` validator PASS but agent report missing (review needed, section 4).

### Batch 1: Fundamental (courses 1-12)

| Status | # | Module (`ds_courses/`) | Lessons | Build target and suggested steps |
|---|---|---|---|---|
| [x] | 1 | `introduction_to_data_science` | 8 | **A reproducible mini-investigation pipeline:** load CSV text, profile it, state a question and unit of observation, validation rules, cleaning functions, grouped summaries with counts and spread, one chart, a provenance record (hashes, versions, seed), a generated report. |
| [x] | 2 | `mathematics_for_data_science` | 12 | **A linear-algebra and calculus toolkit:** vector operations and norms, matrix multiplication, Gaussian elimination with partial pivoting, determinant and inverse, least squares via normal equations and via QR (Gram-Schmidt), numerical derivatives and gradients, gradient descent, power iteration, PCA, each checked against NumPy. |
| [x] | 3 | `probability_fundamentals` | 10 | **A probability simulator:** empirical probability and the law of large numbers, conditional probability and Bayes from counts, binomial and Poisson pmfs, inverse-CDF sampling, expectation and variance by simulation, Monte Carlo with standard errors, the central limit theorem, a Markov chain and its stationary distribution. |
| [x] | 4 | `statistics_fundamentals` | 12 | **A descriptive-statistics and estimation library:** streaming mean and variance (Welford), quantiles matching NumPy's default, robust statistics (median, MAD, trimmed mean), correlation and covariance, histogram bin rules, z and t confidence intervals, bootstrap intervals, a coverage simulation, a `describe()` compared with pandas. |
| [x] | 5 | `python_for_data_science` | 12 | **A pure-Python data toolkit:** a quote-aware CSV parser checked against `csv`, type inference, missing values, rows to columns, filter and map, group-by with aggregations, sorting with keys, a two-table join, assert-based tests. |
| [x] | 6 | `numpy_fundamentals` | 8 | **A mini ndarray:** shapes, strides and flat indexing, broadcasting rules, element-wise operations by broadcasting, reductions along an axis, matrix multiplication by loops vs `@`, boolean masks, seeded sampling, a vectorisation timing study. |
| [x] | 7 | `pandas_fundamentals` | 12 | **A tiny DataFrame:** columns as NumPy arrays with an index, label and position selection, boolean filtering, derived columns, group-by aggregation, hash joins (inner and left), pivot, missing-data handling, every result compared with pandas. |
| [x] | 8 | `data_collection` | 8 | **A data collector with provenance:** JSON pages from local fixtures, cursor pagination, rate limiting and retries with backoff on a simulated clock, HTML table parsing with `html.parser`, key-based deduplication, schema validation, a provenance manifest with hashes, a sampling-frame bias check. |
| [x] | 9 | `sql_for_data_science` | 12 | **A tiny relational engine checked against SQLite:** relations as lists of rows, selection, projection, nested-loop and hash joins, GROUP BY with aggregates, ORDER BY and LIMIT, NULL three-valued logic, a mini parser for SELECT-FROM-WHERE-GROUP BY-ORDER BY-LIMIT, every query compared with `sqlite3`. |
| [x] | 10 | `data_cleaning` | 10 | **A data-cleaning toolkit:** type coercion with an error report, a missing-value audit, category standardisation, fuzzy duplicate detection (edit distance), outlier flags (IQR, MAD), a validation-rules engine, a cleaning log, a before-and-after report. |
| [x] | 11 | `data_visualization_fundamentals` | 10 | **An SVG chart renderer:** linear scales, a "nice numbers" tick algorithm (compared with Matplotlib's locator), axes, bar, line and scatter charts, a colour palette with a contrast check, SVG output as a string. |
| [x] | 12 | `introduction_to_eda` | 10 | **An automated EDA profiler:** column type detection, univariate summaries, missingness patterns, frequency tables and histograms, a correlation matrix with caveats, outlier detection, grouped bivariate summaries, a text report compared with pandas. |

### Batch 2: Intermediate (courses 13-24)

| Status | # | Module | Lessons | Build target and suggested steps |
|---|---|---|---|---|
| [x] | 13 | `advanced_python_for_data_analysis` | 10 | **A tested analysis library:** generators for streaming CSV, an iterator class, timing and memoising decorators, a context manager, validated dataclass records, runtime type checks, a composable pipeline, profiling with `time` and `tracemalloc`, a package layout and unit tests. |
| [x] | 14 | `advanced_pandas` | 12 | **A split-apply-combine and window engine:** tuple MultiIndex keys, aggregate vs transform, rolling and expanding windows, time-bin resampling, `merge_asof`, categorical encoding, compared with pandas. |
| [x] | 15 | `advanced_sql` | 12 | **Window functions and recursion on SQLite:** ROW_NUMBER, RANK and running totals in Python vs SQLite, recursive CTEs for hierarchies, gaps-and-islands, semi and anti joins, reading EXPLAIN QUERY PLAN, index timing, a query test harness. |
| [x] | 16 | `statistical_inference` | 12 | **An inference toolkit:** sampling distributions by simulation, standard errors, confidence-interval coverage, maximum likelihood for Bernoulli, normal and Poisson models, likelihood-ratio tests, the delta method, percentile and basic bootstrap. |
| [x] | 17 | `hypothesis_testing` | 12 | **A hypothesis-testing library:** one- and two-sample (Welch) t-tests vs SciPy, permutation tests, chi-square independence, Mann-Whitney U, Bonferroni, Holm and Benjamini-Hochberg, effect sizes, power by simulation, p-value calibration under the null. |
| [x] | 18 | `advanced_eda` | 10 | **A multivariate EDA engine:** PCA by SVD with explained variance, k-means from scratch, Mahalanobis outliers, stratified summaries, a Simpson's-paradox detector, a report. |
| [x] | 19 | `data_visualization_storytelling` | 12 | **A narrative chart builder:** data-to-channel encodings, aspect-ratio banking, annotation placement without overlap, sequential and diverging palettes with contrast checks, small multiples, a slide sequence of Matplotlib figures. |
| [x]† | 20 | `feature_engineering` | 10 | **A leakage-safe feature pipeline:** fit/transform scalers, one-hot and out-of-fold target encoding, binning, date features, interactions, bag-of-words, a pipeline object, leakage-free cross-validation, compared with scikit-learn. |
| [x]† | 21 | `business_analytics` | 12 | **A KPI and cohort engine:** an event-log simulator, KPI definitions (active users, conversion, ARPU), funnels, a cohort retention matrix, lifetime value, churn, segmentation, bootstrap uncertainty on KPIs. |
| [x] | 22 | `experimental_design` | 10 | **An experiment-design toolkit:** simple, blocked and stratified randomisation, sample size and power, an A/A simulation, difference-in-means analysis, CUPED, a peeking simulation, factorial effects. |
| [x] | 23 | `time_series_analysis` | 12 | **A forecasting toolkit:** moving-average decomposition, ACF and PACF, differencing and stationarity checks, simple, Holt and Holt-Winters smoothing, AR by least squares, rolling-origin backtests, prediction intervals, MASE. |
| [x]† | 24 | `web_scraping` | 10 | **A polite scraper on local fixtures:** URL normalisation, `robots.txt` with `urllib.robotparser`, HTML parsing, pagination, rate limiting with backoff on a simulated clock, response caching, validated extraction, change detection, a provenance and licence log. No network. |

### Batch 3: Advanced (courses 25-36)

| Status | # | Module | Lessons | Build target and suggested steps |
|---|---|---|---|---|
| [ ] | 25 | `advanced_statistical_modeling` | 12 | **A GLM fitter:** linear regression via QR with standard errors, logistic regression via IRLS, Poisson regression, deviance and AIC, residual diagnostics, ridge in closed form, cross-validation. |
| [x]† | 26 | `bayesian_statistics` | 12 | **A Bayesian inference engine:** conjugate updates (Beta-Binomial, Normal-Normal), grid approximation, a Metropolis sampler, R-hat and effective sample size, posterior predictive checks, prior sensitivity. |
| [ ] | 27 | `multivariate_statistics` | 12 | **A multivariate analysis library:** covariance matrices, PCA by eigendecomposition, Hotelling's T², LDA, canonical correlation, classical MDS, compared with scikit-learn. |
| [ ] | 28 | `causal_inference` | 12 | **A causal estimation toolkit:** data from a confounded DAG, naive vs adjusted regression, propensity scores, IPW, matching, AIPW, difference-in-differences, sensitivity analysis, bootstrap intervals. |
| [ ] | 29 | `advanced_time_series` | 12 | **ARIMA and state space from scratch:** Yule-Walker AR estimation, a local-level Kalman filter, ARMA likelihood, GARCH(1,1) by maximum likelihood, forecast intervals, backtests against baselines. |
| [ ] | 30 | `survival_analysis` | 10 | **A survival-analysis library:** censored-data simulation, Kaplan-Meier with Greenwood intervals, Nelson-Aalen, the log-rank test, Cox partial likelihood by Newton's method, a proportional-hazards check, the concordance index. |
| [ ] | 31 | `geospatial_data_science` | 12 | **A geospatial toolkit:** haversine distances, equirectangular and Web Mercator projections, point-in-polygon, a grid spatial index, spatial joins, Moran's I, kernel density, IDW interpolation. |
| [ ] | 32 | `text_analytics` | 12 | **A text-analysis pipeline:** a tokeniser, normalisation, bag-of-words, TF-IDF, cosine search, naive Bayes, NMF topics by multiplicative updates, evaluation, a group bias audit. |
| [ ] | 33 | `network_analytics` | 10 | **A network-analysis library:** adjacency structures, BFS shortest paths, degree and Brandes betweenness centrality, PageRank, label-propagation communities, assortativity, a configuration-model null. |
| [ ] | 34 | `advanced_visualization` | 10 | **A grammar-of-graphics compiler:** a chart spec to marks, scales, faceting, linked selections as data, alt-text generation and contrast checks, SVG or Vega-Lite JSON output with validation. |
| [ ] | 35 | `data_mining_patterns` | 12 | **A pattern-mining engine:** Apriori itemsets, association rules (support, confidence, lift), sequential patterns, k-means and DBSCAN, LOF anomalies, permutation-based false-discovery control. |
| [ ] | 36 | `advanced_experimental_analysis` | 12 | **An experiment-analysis platform:** CUPED, stratification, ratio metrics with the delta method, segment effects with multiplicity control, alpha-spending sequential tests, Bayesian A/B, cluster randomisation, a decision report. |

### Batch 4: Expert (courses 37-50)

| Status | # | Module | Lessons | Build target and suggested steps |
|---|---|---|---|---|
| [ ] | 37 | `statistical_learning_theory` | 12 | **A generalisation-bound laboratory:** ERM over simple classes, shattering and VC dimension checks, Monte Carlo Rademacher complexity, uniform-convergence and bias-variance simulations, stability measurement, bounds vs held-out risk. |
| [ ] | 38 | `advanced_bayesian_computation` | 12 | **An MCMC library:** random-walk Metropolis, Gibbs, HMC with a gradient-checked leapfrog, split R-hat and ESS, mean-field variational inference with reparameterised gradients, simulation-based calibration. |
| [ ] | 39 | `causal_inference_advanced` | 12 | **A quasi-experimental toolkit:** 2SLS, regression discontinuity (local linear, bandwidth), synthetic control by constrained least squares, staggered-adoption event studies, cross-fitted double ML, E-values. |
| [ ] | 40 | `nonparametric_statistics` | 10 | **A nonparametric library:** Wilcoxon and Kruskal-Wallis, a permutation framework, kernel density estimation with bandwidth selection, Nadaraya-Watson and LOESS, bootstrap variants, quantile regression via `linprog`. |
| [ ] | 41 | `high_dimensional_statistics` | 12 | **A sparse-regression library:** lasso by coordinate descent, the regularisation path, cross-validation, ridge vs lasso, Benjamini-Hochberg, Ledoit-Wolf shrinkage, a post-selection-inference simulation, compared with scikit-learn. |
| [ ] | 42 | `advanced_econometrics` | 12 | **A panel-econometrics toolkit:** OLS with HC1 and clustered standard errors, fixed effects (within), random effects, IV and 2SLS, a Hausman test, a panel bootstrap. |
| [ ] | 43 | `probabilistic_graphical_models` | 12 | **An inference engine for small networks:** factors, variable elimination, belief propagation on trees, Gibbs sampling for an MRF, parameter learning by counts, EM with missing data, HMM forward-backward and Viterbi. |
| [ ] | 44 | `advanced_optimization` | 12 | **An optimisation library:** gradient descent with line search, Nesterov acceleration, Newton and BFGS, ISTA and FISTA for the lasso, coordinate descent, ADMM, projected gradient, convergence-rate comparisons vs `scipy.optimize`. |
| [ ] | 45 | `distributed_data_processing` | 12 | **A MapReduce engine in one process:** hash partitioning, map, shuffle and reduce, combiners, skew and salting, broadcast vs shuffle joins, re-execution from lineage, a simulated cluster cost model, results checked with pandas. |
| [ ] | 46 | `streaming_data_science` | 10 | **A stream processor:** tumbling, sliding and session windows on event time, watermarks and late data, idempotent sinks, Count-Min sketch, HyperLogLog, reservoir sampling, online statistics, Page-Hinkley drift detection. |
| [ ] | 47 | `data_engineering_for_scientists` | 12 | **A data-pipeline framework:** a task DAG with topological order, retries, idempotent incremental loads, schema-evolution checks, data-quality tests, lineage, partitioned storage in a temporary folder, backfills. |
| [ ] | 48 | `scientific_computing` | 12 | **A numerical-methods library:** floating-point error, bisection and Newton, trapezoid, Simpson and adaptive quadrature, Euler, RK4 and adaptive ODE steps, LU and conjugate gradient, a radix-2 FFT vs NumPy, convergence-order checks. |
| [ ] | 49 | `prescriptive_analytics` | 12 | **A decision-optimisation toolkit:** LP formulation with `linprog` plus a small simplex, branch and bound, sample-average approximation, the newsvendor, robust optimisation, decision simulation, value of information. |
| [ ] | 50 | `research_methods` | 10 | **A reproducible research pipeline:** a pre-registration record, power analysis, a simulated study, a seeded analysis with environment capture, a multiverse analysis, a replication check, provenance hashing, an uncertainty-first report. |

### Resuming the stopped courses

The user stopped all agents on 2026-12-28. What each unfinished course had reached, and where it is (paths relative to the repository root; `.academy-wip/` is git-ignored and exists only on the machine that ran the rollout):

| # | Module | State when stopped | Saved work |
|---|---|---|---|
| 25 | `advanced_statistical_modeling` | snippets and worked-example numbers written; lesson prose not started | `.academy-wip/scratch/advanced-statistical-modeling/`, partial notebook in `.academy-wip/partial-notebooks/advanced-statistical-modeling/` |
| 27 | `multivariate_statistics` | snippets written; lesson prose being written | `.academy-wip/scratch/multivariate-statistics/`, partial notebook in `.academy-wip/partial-notebooks/multivariate-statistics/` |
| 28 | `causal_inference` | early prototypes | `.academy-wip/scratch/causal-inference/` |
| 29 | `advanced_time_series` | early prototypes, partial notebook | `.academy-wip/scratch/advanced-time-series/`, `.academy-wip/partial-notebooks/advanced-time-series/` |
| 30 | `survival_analysis` | early prototypes, partial notebook | `.academy-wip/scratch/survival-analysis/`, `.academy-wip/partial-notebooks/survival-analysis/` |
| 31 | `geospatial_data_science` | early prototypes | `.academy-wip/scratch/geospatial-data-science/` |
| 32 | `text_analytics` | reading only | `.academy-wip/scratch/text-analytics/` (almost empty) |
| 33-36 | `network_analytics`, `advanced_visualization`, `data_mining_patterns`, course 36 | not started | none |

None of this partial work has been validated or reviewed. An agent resuming one of these courses may read and reuse its saved scripts (the brief allows it), but must still meet every rule of the brief. Restarting from scratch is also fine.

`.academy-wip/scratch/` also keeps the generator and assembler scripts of every finished course, so their notebooks and modules can be regenerated.

## 6. Workstream B: new courses 56-58

Status: `[~]` compact specs written and frozen on 2026-12-28: `ml_courses/vector_search.py`, `language_models.py` and `diffusion_models.py` (metadata, 12 four-sentence lessons each, references confirmed by fetching, capstone, ethical note), with snapshots in `tools/academy/frozen/`. They are not imported by `specs_ai_systems.py` yet, and they are committed together with their notebooks in the commit that wires them into the catalogue. Next: one content agent per course details the lessons and writes the hand-written lab notebook and the build notebook; then the coordinator does the wiring below.

Original plan: create each course as `ml_courses/<module>.py` with the same shape as courses 51-55 (metadata, 12 lessons, verified references, capstone, ethical note, `notebook_title`, `notebook_authored: True`, `notebook_description`, `from_scratch`), a hand-written lab notebook and a build notebook. Write the four sentences of each lesson first, have them reviewed (definitions under 220 characters, not opening with the lesson title, no keyword giveaways), freeze them with `freeze_course.py`, then detail them.

**Every reference must be fetched and confirmed before use** (arXiv abstract page title, DOI metadata or the page title). The candidates below were confirmed on 2026-12-28 and are already in the specs; the Stanford IR book page did not respond and is not cited.

| Status | # | Module and id | Level | Prerequisite courses | Build |
|---|---|---|---|---|---|
| [x] | 56 | `vector_search` / `vector-search-retrieval` | Advanced | `text-analytics`, `mathematics-for-data-science`, `recommendation-systems` | **Build a vector database:** a store with ids and metadata, brute-force k-NN, random-hyperplane LSH, an IVF index with k-means, product quantisation, a small HNSW-style graph, metadata filtering, persistence in a temporary folder, a recall@k vs latency benchmark against brute force. |
| [x] | 57 | `language_models` / `language-models-from-scratch` | Expert | `text-analytics`, `computer-vision`, `mathematics-for-data-science` | **Build an autoregressive language model:** a BPE tokeniser, an n-gram baseline with perplexity, an embedding-plus-softmax model with backprop, causal self-attention forward and backward with a gradient check, a transformer block (layer norm, MLP, residuals), Adam training on a small public-domain or synthetic corpus, temperature, top-k and nucleus sampling, perplexity vs the n-gram. |
| [x] | 58 | `diffusion_models` / `diffusion-generative-models` | Expert | `computer-vision`, `probability-fundamentals`, `advanced-bayesian-computation` | **Build a diffusion model:** 2-D toy data and 8×8 digits, a noise schedule, closed-form forward sampling, an MLP noise predictor with manual backprop and a time embedding, the training loop, ancestral (DDPM) sampling, DDIM sampling, sample-quality metrics (e.g. MMD or nearest-neighbour distances), classifier-free guidance on the digits. |

Suggested lesson titles (adjust as needed):

- **56:** The retrieval problem and its evaluation; Inverted indexes and BM25; Embeddings for retrieval; Similarity measures and normalisation; Exact nearest neighbours and their cost; Locality-sensitive hashing; Product quantisation; Graph-based approximate search; Inverted-file indexes; Hybrid search and re-ranking; Retrieval-augmented generation; Operating a vector database.
- **57:** Language modelling and perplexity; Tokenisation and byte-pair encoding; N-gram models and smoothing; Neural language models; Attention; The transformer block; Positional information; Training at scale; Decoding and sampling; Evaluating language models; Fine-tuning and adaptation; Risks, bias and limits.
- **58:** Generative modelling and likelihood; Autoregressive generation; Variational autoencoders; Generative adversarial networks; Normalising flows; Score functions and Langevin dynamics; The forward diffusion process; Learning the reverse process; Fast sampling with DDIM; Guidance; Latent diffusion; Evaluating generative models and their risks.

Candidate references to verify: BM25 (Robertson and Zaragoza 2009, DOI 10.1561/1500000019), HNSW (arXiv 1603.09320), product quantisation (Jégou et al. 2011, DOI 10.1109/TPAMI.2010.57), FAISS (arXiv 1702.08734), DPR (arXiv 2004.04906), RAG (arXiv 2005.11401), ColBERT (arXiv 2004.12832), BEIR (arXiv 2104.08663); Transformer (arXiv 1706.03762), BPE for NMT (arXiv 1508.07909), nucleus sampling (arXiv 1904.09751), scaling laws (arXiv 2001.08361), LoRA (arXiv 2106.09685); DDPM (arXiv 2006.11239), DDIM (arXiv 2010.02502), score SDEs (arXiv 2011.13456), VAE (arXiv 1312.6114), GAN (arXiv 1406.2661), latent diffusion (arXiv 2112.10752), classifier-free guidance (arXiv 2207.12598), FID (arXiv 1706.08500), score matching with Langevin dynamics (arXiv 1907.05600).

Note the overlap: the Course Library (`frontend/src/data/courses/`) already has Transformer Models and Large Language Model Training courses. Course 57 should build a small model end to end in NumPy and cross-reference them in its free-text prerequisites rather than repeat them.

**Wiring (done 2026-12-28).** The three courses form a new specialization, `generative-ai-retrieval` ("Generative AI & Retrieval"); certificates are unchanged. Totals are now 58 courses, 654 lessons (12 / 12 / 17 / 17 by level) and 8 specializations:

- [x] `ml_courses/__init__.py` docstring and `specs_ai_systems.py`: import the three modules and append their `SPEC`s (numbers must stay contiguous).
- [x] `paths.py`: add them to the `machine-learning-engineering` specialization or create a "Generative AI and Retrieval" specialization; certificates stay unchanged.
- [x] `desktop/app/ui/pages/academy.py`: add `DS56`-`DS58` to `DATA_SCIENCE_COURSES`.
- [x] Counts: `test_academy.py` totals (courses, lessons, per-level counts, the expansion list), `README.md`, `docs/datascience.md`, `CLAUDE.md` ("55-course Academy"), `AcademyHome.tsx` (SEO title, description and the `?? 55` fallback), `DataScienceDashboard.tsx` ("Browse 55 courses"), and `coursePages.library.academyLink` in all six `frontend/src/locales/*.json` (change only the digits).
- [x] Run `generate_datascience_notebooks` (it must report the new hand-written notebooks as left unchanged).

### Frozen-text corrections

Frozen sentences are changed only to fix a factual error, then re-frozen with `freeze_course.py <module> --force`.

- 2026-12-28, `statistics_fundamentals`, lesson "Standard error", pitfall: the direction was backwards. Was: "Reporting the standard deviation of the data as the standard error overstates precision." Now: "Reporting the standard error as if it were the standard deviation of the data overstates precision." The quiz explanation for that lesson changes accordingly.
- 2026-12-28, `numpy_fundamentals`, lesson "Boolean masks", pitfall: `and`/`or` on a multi-element array raises ValueError; it does not evaluate elementwise. Was: "Using and/or instead of &/| on arrays evaluates truth values elementwise incorrectly." Now: "Using and/or instead of &/| on arrays raises an error, because Python asks for one truth value for the whole array."
- 2026-12-28, `pandas_fundamentals`, three sentences contradicted pandas 3.0.5 behaviour the course agent probed: "Loading data" definition (types are inferred from all values, not "the first rows"); "Sorting" definition (single-key `sort_values` defaults to quicksort, which is not stable; now names `kind='stable'`); "Datetime basics" pitfall (ordering aware against naive raises TypeError, but `==` returns False).
- 2026-12-28, `data_cleaning`: "Missingness mechanisms" definition paired MCAR/MAR/MNAR with the conditions in the wrong order; "Duplicate records" pitfall blamed bare `drop_duplicates()` (which only drops exact copies) instead of `subset=` with `keep='first'`; "Text normalisation" application claimed case-folding merges 'United States' with 'usa' (it needs an alias table).
- 2026-12-28, `advanced_pandas` pitfalls for pandas 3: "Aggregation pipelines" (only a dictionary spec overwrites a repeated output name silently; repeated keywords are a SyntaxError), "Reshaping between wide and long" (`stack` keeps missing values since pandas 3), "Window operations" (only integer windows default `min_periods` to the window size).
- 2026-12-28, `statistical_inference`, lesson "Standard error", pitfall: same direction error as Statistics Fundamentals; "overstates" is now "understates".
- 2026-12-28, `experimental_design` pitfalls, both checked by simulation: "Randomisation" blamed assigning by session for an understated standard error (it biases the estimate through carry-over; the understated SE comes from analysing sessions when customers were randomised); the allocation-ratio pitfall blamed peeking (the bias comes from pooling periods while the outcome drifts, and a pre-declared ramp-up has it too).
- 2026-12-28, `data_visualization_storytelling`, "Uncertainty visuals" pitfall: the claim that readers assume the narrowest reading of unlabelled error bars had no support; it now says readers cannot judge the uncertainty because SD, SE and CI can differ several-fold. `advanced_eda`, "Conditional distributions" pitfall: per-group histograms are conditional, not marginal; now "raw-count histograms".
- 2026-12-28, `time_series_analysis`, "Stationarity" pitfall: a unit-root test's null is the unit root, so failing to reject is "not proof of a unit root" (was "not proof of stationarity").
- 2026-12-28, `hypothesis_testing`: "Independent t" pitfall said the pooled test is anti-conservative "in the smaller group"; the direction depends on which group has the larger variance (checked by simulation). "Assumption diagnostics" pitfall overstated Shapiro-Wilk's lack of power at n = 10; it misses mild skew but catches strong skew about half the time.

## 7. Tests that change as batches land

`backend/datascience/tests/test_academy.py` was made batch-proof on 2026-12-28, so detailing a course needs no test edit:

- `test_detailed_courses_are_complete` (renamed from `test_machine_learning_courses_are_detailed`) runs the detailed-lesson assertions on every course with a `from_scratch` build, using the validator's thresholds (code in at least two thirds of lessons, at least half linked to a build step), and checks that courses without one have no code and no build steps. The notebook description is required only for courses with a hand-written lab notebook. At the end of workstream A, tighten it to assert that every course has a build.
- `test_hand_written_notebooks_have_exercises` checks every authored lab notebook and every build notebook, with no fixed totals.
- Totals in `test_fifty_five_courses_and_expected_levels` and `test_catalogue_endpoint` change only when 56-58 are added; detailing lessons never changes lesson counts.
- Lesson minutes grow by 15 for every detailed lesson (`DETAILED_EXTRA_MINUTES`), so course study times change. No test pins them.

## 8. Verification gate and commit protocol (every batch)

Commit only courses whose validator passes; leave partial work out (it lives in `.academy-wip/` or in agents' scratch folders, never untracked under `notebooks/`).

1. `ACADEMY_NB_PYTHON=$NBPY $NBPY tools/academy/validate_course.py <module>` → `PASS` for every course in the batch, re-run by the coordinator.
2. `python backend/manage.py generate_datascience_notebooks` in the working tree; `git status notebooks/` must show changes only where a corrected frozen **definition** appears in a generated lab notebook (stage those).
3. Stage exactly the batch: each course's `ds_courses/<module>.py`, `notebooks/<course-id>/build_from_scratch.ipynb`, its changed `tools/academy/frozen/<course-id>.json`, any regenerated `notebook.ipynb`, plus shared changes (tests, tools, this document). Commit on `feat/jupyter`.
4. **Gate the commit, not the working tree.** Create a clean worktree of the commit and run everything there, so untracked or unstaged files cannot hide a problem:

   ```sh
   G=<scratch>/gate; git worktree add --detach "$G" HEAD
   ln -s "$PWD/frontend/node_modules" "$G/frontend/node_modules"; mkdir -p "$G/backend/media"
   cd "$G"
   SQLITE_PATH=<scratch>/gate.sqlite3 <backend venv>/bin/python backend/manage.py test lifecycle core academy datascience
   $NBPY notebooks/tools/check_notebooks.py && $NBPY notebooks/tools/check_notebooks.py --execute notebooks/<new ones>
   SQLITE_PATH=<scratch>/gate2.sqlite3 <backend venv>/bin/python backend/manage.py generate_datascience_notebooks; git status --short   # must be empty
   npm run build --prefix frontend && npm run lint --prefix frontend && npm run check:i18n --prefix frontend
   ```

   `backend/media/` is git-ignored, so a fresh worktree lacks it and `lifecycle.tests.HealthProbeTests.test_readiness_checks_dependencies` returns 503 without the `mkdir`.
5. Desktop tests (`cd desktop && python -m unittest discover -s tests -t .`) when the desktop list changes (new courses).
6. Optionally `jupyter/grader/tests/check_course_notebooks.py --only <course-id>`, and a browser check of one lesson and course page (Django `runserver` plus `npm run dev`; run `npm run notebooks --prefix frontend` first so the local JupyterLite includes new notebooks).
7. Fix anything the gate finds, amend the (unpushed) commit, re-run the gate, then push: `git push origin feat/jupyter && git push origin HEAD:main`. Remove the worktree.
8. Update this document (sections 2 and 5) in the same commit.

## 9. Environments

Create them outside the repository:

```sh
# backend (tests, generator, runserver)
python3.12 -m venv ~/.venvs/furina-backend
~/.venvs/furina-backend/bin/pip install -r backend/requirements.txt

# notebooks and snippets: the student image's pinned libraries (jupyter/singleuser/requirements.txt) plus nbclient
python3.12 -m venv ~/.venvs/furina-notebooks
~/.venvs/furina-notebooks/bin/pip install ipykernel==7.4.0 numpy==2.3.4 pandas==3.0.5 scipy==1.18.1 \
    scikit-learn==1.9.0 matplotlib==3.11.2 nbclient nbformat
export ACADEMY_NB_PYTHON=~/.venvs/furina-notebooks/bin/python

# desktop tests
python3.12 -m venv ~/.venvs/furina-desktop
~/.venvs/furina-desktop/bin/pip install -r desktop/requirements.txt
```

Run the validator with the notebook environment: `$ACADEMY_NB_PYTHON tools/academy/validate_course.py <module>`.

## 10. Workstream C: per-user ownership of workbench data

Status: `[x]` done on 2026-12-28 (see the checklist below). Lifecycle-wide ownership (point 6 of the design) is still open and needs the user's decision.

### Current behaviour

`core/models.py` has `Dataset` and `TrainingRun` (`dataset` FK) with no owner. `core/views.py` sets no permission classes, so DRF defaults apply. Every lookup is global:

| View (`core/views.py`) | Lookup today |
|---|---|
| `DatasetUploadView` (`POST /api/datasets/`) | creates a `Dataset` with no owner |
| `DatasetListView` | `Dataset.objects.all()` |
| `DatasetDetailView` (get and delete), `DatasetDownloadView`, `DatasetPreprocessView` | `get_object_or_404(Dataset, pk=pk)` |
| `TrainView` (`POST /api/train/`) | `Dataset.objects.get(pk=data["dataset_id"])`; the new `TrainingRun` has no owner |
| `RunListView` | `TrainingRun.objects.select_related("dataset").all()` |
| `RunDetailView`, `RunPredictView`, `RunDownloadModelView`, `RunReportView` | `get_object_or_404(TrainingRun, pk=pk)` |

Other readers of core data:

- `datascience/views.py` `DatasetShareView`: `get_object_or_404(CoreDataset, pk=data["core_dataset"])`. This is the reported IDOR.
- `lifecycle/views.py`: `DatasetVersionListView` (`get_object_or_404(Dataset, pk=dataset_id)`, GET and POST) and `ExperimentListView.post` (`Dataset.objects.filter(pk=data["dataset_id"])`).
- `lifecycle/services.py` creates mirror `TrainingRun`s (line ~486), and `lifecycle/models.py` reads them by id.

### Design

1. **Model.** Add to `Dataset` and `TrainingRun`: `owner = ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.CASCADE, related_name=...)` and `session_key = CharField(max_length=40, blank=True, default="", db_index=True)`. Add a `core/migrations/0002_...` migration. Existing rows get `owner=NULL, session_key=""`.
2. **Visibility rule** in one place, as a queryset method like `DataScienceProject`'s `ProjectQueryset.visible_to` in `datascience/models.py`. Reuse `ensure_session_key` from there, or move it to a shared module:
   - signed in: `Q(owner=user) | Q(owner__isnull=True, session_key="")`;
   - anonymous: `Q(owner__isnull=True, session_key=<this session>) | Q(owner__isnull=True, session_key="")`.
   - The `session_key=""`, no-owner rows are the legacy shared records the user chose to keep visible.
3. **Writes.** Upload sets `owner` (signed in) or `session_key` (anonymous). `TrainView` gives the run the requester's ownership, and rejects a dataset the requester cannot see with the same "does not exist" error as today. Preprocessing creates derived datasets (`parent`) with the requester's ownership. Lifecycle mirror runs copy the dataset's ownership.
4. **Reads.** Every lookup in the table above uses the visible queryset, so other people's ids return 404 and lists contain only visible rows. Apply the same scope to `DatasetShareView` and to the lifecycle views that accept a core dataset id, otherwise they bypass it.
5. **Frozen contracts.** Response shapes must not change (`core/tests.py` asserts them). Only which rows are visible changes. Do not add `owner` or `session_key` to existing serializers.
6. **Out of scope, raise with the user:** lifecycle's own objects (experiments, runs, model registry, deployments under `/api/lifecycle/`) are also unscoped. The user's decision covered `/api/datasets/`, `/api/train/` and `/api/runs/`. Ask before extending ownership to lifecycle.
7. **Docs:** describe the rule in `docs/lifecycle.md` or a short note in `README.md`, and in `docs/datascience.md` for the share endpoint.

### Tests to add (`core/tests.py`, `datascience/tests/test_api.py`, `lifecycle/tests.py`)

- [x] User A's dataset and run are absent from user B's lists, and every detail, download, preprocess, predict and report endpoint returns 404 for B.
- [x] Two anonymous clients (separate `APIClient`s, so separate sessions) cannot see each other's uploads.
- [x] A legacy row (`owner=None, session_key=""`) is visible to everyone.
- [x] `POST /api/train/` with someone else's dataset id fails like a missing dataset.
- [x] `DatasetShareView` with another user's core dataset returns 404.
- [x] Lifecycle dataset-version and experiment creation with another user's dataset id fail.
- [x] Existing `core/tests.py` shape assertions still pass unchanged.

### Checklist

- [x] Model fields and migration (`core/migrations/0002_workbench_ownership.py`)
- [x] Queryset visibility helper (`core/ownership.py`: `visibility`, `ownership_for`, `ownership_of`, `OwnedQuerySet.visible_to`; `datascience.models.ensure_session_key` now re-uses core's)
- [x] Core views scoped (table above)
- [x] Share view and lifecycle entry points scoped (`DatasetShareView`, `DatasetVersionListView` GET/POST, `ExperimentListView.post`)
- [x] Ownership on create (upload, preprocess, train, Studio "to workbench", lifecycle legacy twin runs)
- [x] Tests: `core.tests.WorkbenchOwnershipTests` (6 tests), `datascience` share and to-workbench checks, the lifecycle legacy-twin check
- [x] Docs (`README.md` Notes, `docs/lifecycle.md`, `docs/datascience.md`)
- [x] Backend gate: 244 tests pass

## 11. Open items outside these workstreams

- The detailed lessons state some facts about published methods from memory; the agents listed them in their reports. A later pass could verify them against the papers.
- The build notebooks of 51-55 have run on CPython only. Running each once in JupyterLite (`npm run notebooks --prefix frontend`, then open it from `/notebooks/`) would confirm Pyodide compatibility. scikit-learn's digits do load there.
