# Furina-ML Desktop platform

The desktop client is a first-class Furina-ML platform alongside the web app.
It is a native PyQt6 application, not a wrapped browser, and it executes the
same Django-free ML engine as the backend.

```
                      Furina-ML
                          │
          ┌───────────────┼────────────────┐
       Web app        Desktop app        API / CLI
       Browser           PyQt6           Automation
          │               │                 │
          └───────────────┼─────────────────┘
                          │
                     Furina Core
                    backend/core/ml
                          │
              ┌───────────┴───────────┐
        LocalExecutionProvider   RemoteExecutionProvider
         (default, always on)     (opt-in, per run)
              │                       │
        scikit-learn fit          /api/train/
```

## Design decisions

1. **One ML engine.** `backend/core/ml` has no Django imports. The desktop adds
   `backend/` to `sys.path` in a checkout and PyInstaller collects the same
   modules for installers. There is no desktop trainer, dataset reader or model
   registry.
2. **Execution is a seam.** Pages build a `TrainingRequest`; providers implement
   `submit_training / cancel / get_status / get_logs / get_metrics /
   download_artifact`. An SSH, Docker or Kubernetes provider can be added
   without UI changes.
3. **Nothing heavy on the Qt thread.** Fits run on a single FIFO provider worker;
   imports, evaluations, predictions, scans and downloads run in `QThread`
   workers; the UI polls persisted state on a timer.
4. **State is durable.** Each experiment is a directory with an atomic
   `experiment.json`, `training.log`, model artifact and Markdown report. Startup
   closes orphaned `queued/preparing/…/saving` records and surfaces them.
5. **Local paths are a boundary.** Every read/write/delete resolves and verifies
   containment in the workspace or project before acting. Project/dataset
   deletion requires confirmation; referenced datasets are protected.
6. **Credentials are not config.** Secrets go to the OS keychain (0600 fallback
   file) and are redacted from logs. Plain HTTP is only allowed for localhost or
   an explicit per-server opt-in.
7. **Local by default.** The local provider is always constructed and is the
   default in **Training → Run on**. The platform modes are `local` (*This
   computer*, the default) and `hybrid` (*This computer + remote servers*). A
   legacy `remote` config value reads as `hybrid`, so it still trains locally
   unless a server is picked. Nothing selects a remote provider automatically,
   and in `local` mode `AppContext.provider()` refuses remote jobs, including a
   **Retry** of a job that once ran remotely.
8. **Notebooks run in the app.** The Academy starts a private Jupyter server
   (`app/local/jupyter.py`) as a child process and shows it in an embedded Qt
   WebEngine view (`app/ui/widgets/notebook_view.py`). Installer builds run the
   server and kernels from the app's own executable (`app/jupyter_entry.py`).

## Local Jupyter

```
Academy page ──start()──► python -m notebook   (frozen: Furina-ML --furina-jupyter-server)
     │                      127.0.0.1, random port, token from JUPYTER_TOKEN
     │ poll_ready()           │
     │ ◄── jpserver-<pid>.json in the private runtime dir
     ▼                        ▼
NotebookView ──http──► Notebook 7 UI ──► kernel "Python 3 (Furina-ML)"
(off the record,                         python -m ipykernel_launcher
 same-origin only)                       (frozen: Furina-ML -m ipykernel_launcher)
```

- **Isolation.** `JUPYTER_CONFIG_DIR`, `JUPYTER_DATA_DIR`, `JUPYTER_RUNTIME_DIR`
  and the JupyterLab settings/workspaces dirs point into
  `<config dir>/jupyter/` (0700). Inherited `JUPYTER_PATH`,
  `JUPYTER_CONFIG_PATH` and `PYTHONSTARTUP` are removed. The `python` and
  `python3` kernelspecs are written there with the desktop's own interpreter,
  and `ensure_native_kernel` is off.
- **Network.** The server binds `127.0.0.1` with `port=0`, no port retries,
  remote access off and terminals off. The token travels in the environment;
  `custom_display_url` keeps it out of `jupyter.log`. Port and token are read
  back from the server's `jpserver-<pid>.json`. URLs never carry the token: a
  `QWebEngineUrlRequestInterceptor` adds `Authorization: token …` to requests
  for the server's origin only, and the system browser opens
  `<runtime>/furina-open.html` (0600), a redirect page like Jupyter's own
  `use_redirect_file`, removed when the server stops.
- **Lifecycle.** The Academy polls readiness on a timer (no blocking on the Qt
  thread, 180 s limit). **Stop Jupyter**, page shutdown and app shutdown call
  `/api/shutdown`, then terminate, then kill. Each server's owner PID is recorded
  in `furina-owner-<server pid>`. At startup and before each start, a live server
  whose owner process is gone (a crash or force-quit) is shut down through its
  token-authenticated `/api/shutdown`, never by signalling a PID. A second
  running instance keeps its server. Stale server files are then removed.
- **Notebooks.** Course templates are copied once into `<workspace>/notebooks/`
  and never overwritten. `tools/`, checkpoints and the top-level README stay out.
- **Embedded view.** Qt WebEngine is imported lazily, so CI and installs without
  it never start Chromium. `AA_ShareOpenGLContexts` is set before
  `QApplication`. Main-frame navigation off the server's origin opens in the
  system browser; downloads go to `<workspace>/downloads/`. The view is deleted
  before its profile, as WebEngine requires. Without WebEngine the Academy
  opens notebooks in the system browser, still served locally.
- **Packaging.** `desktop/build/jupyter_bundle.py` collects the runtime
  dependency closure of `notebook`, `jupyterlab`, `ipykernel` and `matplotlib`,
  the standard library and Jupyter's `share/` and `etc/` trees, so frozen
  dynamic imports and data files resolve.

## Job state machine

```
QUEUED → PREPARING → [DOWNLOADING] → PREPROCESSING → TRAINING
       → EVALUATING → SAVING → COMPLETED
                              ↘ FAILED
                              ↘ CANCELLED
```

- Local cancellation is checked before the fit and after it. Cancelling a
  finished fit saves the checkpoint and then reports `CANCELLED`.
- Remote cancellation cannot interrupt the synchronous legacy endpoint; the
  provider returns that limitation to the UI instead of claiming success.
- Application crash → record stays active → next startup marks it `FAILED`
  with an "interrupted" explanation and keeps any artifact on disk.
- Remote active records are closed on startup too; the server may still have
  the completed run and its artifact.

## Data model

```
Workspace
└── Project (project.yaml)
    ├── Dataset (dataset.json + imported copy)
    ├── Experiment (experiment.json, training.log, model.joblib, report.md)
    ├── Model (registered .joblib + model.json card)
    └── Artifact (reports, evaluations, exports)
```

`experiment.json` records the full `TrainingRequest`, state history, metrics,
train metrics, classes, confusion matrix, per-class scores, importances,
warnings, error, suggested action, technical details, remote run id, artifact
and report names. It is what makes an experiment comparable and reproducible.

## Hardware readiness

`app/local/estimate.py` produces a deliberately labelled heuristic estimate of
RAM and wall-clock time from dataset shape, algorithm family and CPU count. It
never claims exactness. GPU data comes from `nvidia-smi` as an argument list
with a timeout; the monitor samples on a timer (default 2 s) and only while
visible. The readiness panel combines the estimate with currently available
RAM and may suggest a remote server. That is advice only: the run stays on this
computer unless the user picks a server in **Run on**.

## Failure handling

| Failure | Behaviour |
| --- | --- |
| Missing pandas/scikit-learn | Training disabled; Diagnostics gives the exact install instruction; remote provider remains usable |
| Jupyter missing or slow to start | Academy explains it and points to `jupyter.log`; the native workflow is unaffected |
| Qt WebEngine missing | Notebooks open in the system browser from the same local server |
| CUDA unavailable | Warning, not fatal — the local tabular engine is CPU |
| CUDA out of memory | Error translated to concrete actions (reduce features/folds, close apps, use remote) |
| Dataset unreadable / schema drift | Actionable error before fit; evaluation explains missing columns |
| Server unreachable / TLS invalid | `ApiError` with URL/network/TLS guidance; offline local work still available |
| Auth failure | 401 mapped to sign-in guidance; token/password never logged |
| Disk full | Save failure reported with free-space action; no partial artifact is left in the catalog |
| App crash | Orphaned job closed at next startup; logs/artifacts preserved |
| Cancellation | Safe stage boundary, checkpoint saved when possible |

## Testing

- `desktop/tests/` — config/paths/secrets/redaction, project and dataset stores,
  hardware parsing and estimates, local provider state machine/cancellation/
  recovery, API client URL/TLS/error mapping and remote provider round-trip.
- `desktop/tests/test_local_jupyter.py` — template copying, server argv/env
  (no token on the command line, private dirs), frozen dispatch, kernelspecs,
  stale-file cleanup, a real start → execute → stop round trip, and the local
  provider existing in every platform mode.
- CI runs the suite and an offscreen startup on Windows, Linux and macOS before
  packaging. The startup visits every page, trains a miniature model and runs a
  cell importing numpy/pandas/scikit-learn/matplotlib in the local Jupyter
  kernel. `FURINA_SMOKE_WEBVIEW=1` also loads a lesson in the embedded view.
- Failure cases covered incl. malformed config, path traversal, unsupported
  media, referenced dataset deletion, unreachable server, non-JSON error,
  training failure, cancellation and interrupted-job recovery.

## Release artifacts

See `.github/workflows/desktop-release.yml`. Push a git tag (`v<version>` or
`desktop-v<version>`) to build Windows Setup + portable zip, Linux tar.gz
(+ AppImage when available), and macOS Intel/arm64 DMGs, with SHA-256 checksums
on a GitHub release attached to that tag. The workflow has no branch or manual
publishing path; only a pushed tag starts a release build.

## Current scope

The engine is tabular scikit-learn (plus XGBoost/LightGBM). Deep-learning
configuration fields (epochs, batch, precision), arbitrary pip installation,
driver changes and unattended updates are intentionally out of scope. Those
workflows belong in the Academy's local notebooks. The native workflow never
requires Jupyter to be running.