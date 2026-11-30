# Furina-ML Desktop

A native **PyQt6** workstation for Furina-ML. It runs the same Django-free
`core.ml` engine as the web backend — not a reimplementation — and can also
drive an existing Furina-ML server through its API.

![Furina-ML icon](resources/icons/app.png)

## What it does

- **Local-first ML lifecycle** — project → dataset → training → evaluation →
  comparison → registered model → inference, all on this computer, without
  Django, Docker or a server.
- **Local Jupyter Academy** — every course notebook opens inside the app and
  runs on a private Jupyter server and kernel bundled with the desktop. No
  JupyterHub, Docker or separate Python install is needed.
- **Hardware-aware configuration** — CPU, RAM, disk, NVIDIA GPU/VRAM/utilization
  detection, resource estimates and actionable warnings before a fit starts.
- **Non-blocking training** — a FIFO background worker fits models, persists
  every state transition, and never runs scikit-learn on the Qt event loop.
- **Crash-safe records** — a job interrupted by an application crash is marked
  interrupted on the next launch; a saved checkpoint (when one exists) remains
  usable. Logs never contain tokens or passwords.
- **Local by default, remote on request** — training always runs on this
  computer unless you pick a server for one run. In the *This computer + remote
  servers* mode, a configured Furina-ML deployment appears as an extra choice;
  the memory estimate only suggests it, it never moves a run off this computer.
- **Native workstation UX** — collapsible sidebar, dense dark/light themes,
  schema-driven inference forms, experiment comparison, artifact manager,
  throttled resource charts, diagnostics and a first-run wizard.

## Quick start (source checkout)

Requires Python 3.10+ (CI builds with 3.12).

```bash
python -m venv .venv-desktop
. .venv-desktop/bin/activate          # Windows: .venv-desktop\Scripts\activate
pip install -r desktop/requirements.txt
python desktop/run.py
```

On Linux, Qt needs a few system libraries. Debian/Ubuntu:

```bash
sudo apt-get install -y libegl1 libgl1 libxkbcommon-x11-0 \
  libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
  libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 \
  libnss3 libxcomposite1 libxdamage1 libxrandr2 libxtst6 libasound2 \
  libxkbfile1 libxshmfence1 libgbm1 libdrm2
```

The second group is for Qt WebEngine, which shows notebooks inside the app.
Without it the Academy still runs notebooks locally and opens them in your
system browser.

The first launch opens a wizard for platform mode, workspace, hardware
detection, runtime checks and an optional server connection. The default mode,
*This computer*, keeps training and notebooks local. Everything is editable
later in **Settings**.

## Where files live

| What | Default |
| --- | --- |
| Config | Linux `~/.config/furina-ml/config.json`, Windows `%APPDATA%\Furina-ML\config.json`, macOS `~/Library/Application Support/Furina-ML/config.json` |
| Logs | `<config dir>/logs/{application,training,runtime,api,gpu,jupyter}.log` |
| Jupyter state | `<config dir>/jupyter/` — private config, kernelspecs and runtime files; never `~/.jupyter` |
| Notebooks | `<workspace>/notebooks/` — your editable copies of the course notebooks |
| Credentials | OS keychain (Windows Credential Manager / macOS Keychain / Secret Service); 0600 `secrets.json` fallback if no keychain exists |
| Workspace | `~/Furina-ML` (configurable) |

A project is a directory with a declarative manifest:

```text
my-project/
├── project.yaml
├── datasets/        # imported copies + splits
├── experiments/     # experiment.json, training.log, model.joblib, report.md
├── models/          # registered/imported model cards
├── artifacts/       # reports, evaluations, exports
├── logs/
├── outputs/
└── notebooks/
```

`FURINA_DESKTOP_HOME` overrides the config/log directory and
`FURINA_WORKSPACE` overrides the default workspace. `--workspace PATH`
overrides the workspace for one launch.

## Architecture

```text
PyQt6 UI (app/ui)
   │  Qt signals + QTimer polling; no fits on the UI thread
   ▼
Application context (app/context.py) ─── EventBus
   │
   ├── LocalExecutionProvider (app/execution/local.py)
   │      └── LocalTrainer (app/local/trainer.py)
   │             └── shared core.ml  ← backend/core/ml (same code as Django)
   │
   └── RemoteExecutionProvider (app/execution/remote.py)
          └── ApiClient → Furina-ML /api/
```

Key modules:

- `app/services/` — projects, datasets, experiments, models, artifacts. All
  writes are atomic; every path is checked to stay inside the workspace.
- `app/execution/base.py` — the `ExecutionProvider` contract (`submit_training`,
  `cancel`, `get_status`, `get_logs`, `get_metrics`, `download_artifact`). Add an
  SSH/container provider here without touching the UI.
- `app/local/gpu.py` — `nvidia-smi` invoked as an argument list with a timeout;
  `psutil`/`/proc` fallbacks; no shell.
- `app/api/client.py` — the only HTTP layer. Credentials never appear in URLs or
  logs; TLS verification is on by default and plain HTTP is only accepted for
  localhost unless explicitly allowed.
- `app/ui/main_window.py` — navigation shell, project switcher and page wiring.

### The shared core rule

The desktop imports `core.ml.trainer`, `core.ml.registry`, `core.ml.predict`,
`core.ml.profiling` and `core.ml.io` from `backend/` in a source checkout. The
PyInstaller spec collects those modules into the frozen bundle. Do **not** add a
desktop copy of the trainer, dataset reader or algorithm registry.

## Training scope and limitations

The built-in engine is the same **tabular scikit-learn** engine the web
workbench uses (including XGBoost/LightGBM). That means:

- No epochs/batch-size/precision form: those parameters do not apply to this
  backend. The advanced model settings form is generated from the shared
  algorithm registry.
- Metrics and logs are stage-based; scikit-learn fits as one call, so there is
  no per-epoch loss stream. Charts in Monitoring show real hardware samples.
- Cancellation stops at a safe stage. If the fit already finished, the artifact
  is saved before the job is marked cancelled.
- Deep-learning, LLM, image, audio and video workflows live in the Academy's
  local notebooks (or a remote Furina-ML deployment).
- Remote training uses the existing synchronous `/api/train/` endpoint. It
  cannot be interrupted mid-fit from the desktop; the UI says so instead of
  pretending. The returned run and artifact are downloaded into the experiment.

Dependency installation is never automatic. Diagnostics shows fixes; the user
decides what to install and where.

## Local Jupyter (Academy)

The **Academy** page lists every course. Double-click a lesson to open it:

1. The first time, the course notebooks are copied into
   `<workspace>/notebooks/`. Existing copies are never overwritten, so your
   edits survive updates; the bundled originals never change.
2. The desktop starts a private Jupyter Notebook 7 server as a child process
   (`app/local/jupyter.py`). It listens on `127.0.0.1` only, on a random port,
   with a random token passed through the environment, never the command line
   or a URL.
3. The notebook opens in an embedded Qt WebEngine view. Links to other sites
   open in your system browser. Without WebEngine, the notebook opens in the
   system browser instead and still runs locally.

The kernel is the desktop's own Python (`Python 3 (Furina-ML)`), so lessons
import the same numpy, pandas, scikit-learn and matplotlib the app ships.
Jupyter's config, kernelspecs and runtime files live in a private directory;
the server ignores `~/.jupyter`, user kernelspecs and update checks, and
terminals are disabled. **Stop Jupyter** shuts it down; closing the app does too.
If the app crashes, the next launch shuts down the server it left running.

In an installer build, the server and kernels run from the same executable:
`run.py` dispatches `--furina-jupyter-server` and `-m ipykernel_launcher`
(`app/jupyter_entry.py`) before Qt is imported.

## Remote servers

Remote servers are optional. They appear in **Training → Run on** only in the
*This computer + remote servers* mode, and a run uses one only when you pick it.
Open **Settings → Servers → Add server**:

- URL must be `https://…` for a remote host. `http://localhost` is allowed.
- Authentication options: none, API token (Bearer) or username/password
  (Django session login with CSRF). Credentials go to the OS keychain.
- **Test connection** calls `/api/health/` and the login flow.
- When a dataset is not on the server yet, the desktop uploads the project copy
  before submitting training.

The current backend authenticates API calls with Django sessions; the Bearer
token option is there for deployments that add token authentication. Use
username/password against the stock backend.

## Development

```bash
# Unit tests (no display needed; PyQt tests skip if Qt is absent)
cd desktop && python -m unittest discover -s tests -t . -v

# Headless startup test: every page, a local fit, and a cell executed in the
# local Jupyter server's kernel
QT_QPA_PLATFORM=offscreen python desktop/run.py --smoke-test --skip-onboarding \
  --workspace /tmp/furina-workspace

# Also open a lesson in the embedded notebook view (needs Qt WebEngine)
FURINA_SMOKE_WEBVIEW=1 QT_QPA_PLATFORM=offscreen python desktop/run.py \
  --smoke-test --skip-onboarding --workspace /tmp/furina-workspace
```

Under `QT_QPA_PLATFORM=offscreen` the app adds `--disable-gpu` to
`QTWEBENGINE_CHROMIUM_FLAGS`, because headless Chromium has no GPU context.

Keyboard shortcuts: `Ctrl+N` new project, `Ctrl+I` import dataset, `Ctrl+T`
training, `Ctrl+1…9` pages, `Ctrl+,` settings, `Ctrl+B` collapse sidebar,
`F5` refresh, `F1` help.

## Packaging and releases

The release pipeline is [`.github/workflows/desktop-release.yml`](../.github/workflows/desktop-release.yml).
Push a tag to publish:

```bash
git tag v1.0.0              # desktop-v1.0.0 also works
git push origin v1.0.0
```

A pushed tag is the only release trigger and the version source: the tag's `v`
(or `desktop-v`) prefix is stripped, the version is stamped into the app and
installers, and the GitHub release is attached to that exact tag. There is no
branch-triggered or manual publishing path. It builds on Windows, Linux and
macOS (Intel + Apple Silicon), runs the unit tests and offscreen launch tests on
each runner, then publishes:

- Windows — `Furina-ML-Setup-<version>.exe` (Inno Setup) and a portable `.zip`
- Linux — portable `.tar.gz` (guaranteed) and an `.AppImage` when available
- macOS — `.dmg` + `.zip` for `x86_64` and `arm64`

Builds are unsigned. macOS requires right-click → **Open** the first time;
Windows SmartScreen will warn. PyInstaller is configured with
`desktop/build/furina_desktop.spec`; the installer script is
`desktop/build/windows/furina.iss`.

Build locally from `desktop/build`:

```bash
python ../build/make_icon.py           # regenerate the PNG (stdlib only)
# Windows: python -c "from PIL import Image; Image.open('../resources/icons/app.png').save('../resources/icons/app.ico', sizes=[...])"
# macOS:   create AppIcon.iconset with sips, then iconutil -c icns ...
FURINA_DESKTOP_VERSION=1.0.0 pyinstaller --clean --noconfirm furina_desktop.spec
```

Generated binaries, icons and release staging are gitignored; the 512 px source
icon `desktop/resources/icons/app.png` is committed.

The spec bundles the local Jupyter server with `desktop/build/jupyter_bundle.py`.
It collects every package in the runtime dependency closure of `notebook`,
`jupyterlab`, `ipykernel` and `matplotlib` (following requested extras), the
standard library, and Jupyter's `share/jupyter` and `etc/jupyter` trees. A
macOS arm64 `Furina-ML.app` built this way is about 0.9 GB.

## Security notes

- Credentials are stored in the OS keychain when available; the fallback file is
  chmod 0600. They are never written to `config.json`, project files or logs.
- The log formatter redacts token/password/secret/authorization/cookie keys,
  URL userinfo and Bearer tokens before writing.
- Subprocesses are invoked with argument lists (`nvidia-smi`, the local Jupyter
  server), never through a shell built from user input.
- The local Jupyter server binds `127.0.0.1`, rejects remote access, has
  terminals disabled, and gets its token through the environment. The token is
  kept out of `jupyter.log` and out of every URL. The embedded view sends it as
  an `Authorization` header to the server's origin only, in an off-the-record
  profile, so Jupyter's login cookie never reaches disk. The system browser
  opens a 0600 redirect file in the private runtime directory, so the token
  never appears in the browser's command line.
- Destructive actions are confined to the active project and require
  confirmation; datasets referenced by experiments cannot be deleted.
- Plain HTTP is rejected for non-local hosts unless the server entry explicitly
  opts in.