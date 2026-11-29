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
visible. Automatic provider selection uses the estimate plus currently
available RAM and reports its reason in the readiness panel.

## Failure handling

| Failure | Behaviour |
| --- | --- |
| Missing pandas/scikit-learn | Training disabled; Diagnostics gives the exact install instruction; remote provider remains usable |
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
- CI runs the suite and an offscreen startup of every page on Windows, Linux
  and macOS before packaging.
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
driver changes and unattended updates are intentionally out of scope. The
notebook/Academy integration launches local Jupyter when installed and never
requires it for the native workflow.