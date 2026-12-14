/**
 * A lesson's Jupyter notebook, opened in the page the way Colab opens one.
 *
 * The learner picks where the code runs, once:
 * - **This browser** -- JupyterLite. Python (Pyodide) runs on the learner's
 *   own device; no account needed; edits stay in this browser.
 * - **My server** -- signed in, on a site that runs JupyterHub. The learner's
 *   own copy on their isolated server, saved between visits.
 * A course with a `toolchain` compiles C, C++ or CUDA, which JupyterLite
 * cannot do, so its notebooks offer the server, Colab and a download only.
 * The choice is remembered, so every later lesson opens its notebook straight
 * away. "Open in Colab" and a download are always offered beside it. When the
 * site runs the grader, the finished notebook can be handed in below it.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useLocation } from "react-router-dom";

import { useAuth } from "../context/authContext";
import type { Course, CourseLesson } from "../data/courseCatalogue";
import { useCourseLabels } from "../i18n/useCourses";
import type { NotebookLaunch } from "../interface/AccountTypes";
import type { ApiError } from "../interface/MlTypes";
import services, { NOTEBOOKS_GITHUB_PATH } from "../services/services";
import NotebookSubmission from "./NotebookSubmission";

type Runtime = "browser" | "server";
const RUNTIME_KEY = "furina-ml.notebook-runtime";

function readRuntime(): Runtime | null {
  try {
    const stored = window.localStorage.getItem(RUNTIME_KEY);
    return stored === "browser" || stored === "server" ? stored : null;
  } catch {
    return null;
  }
}

function rememberRuntime(runtime: Runtime | null): void {
  try {
    if (runtime) window.localStorage.setItem(RUNTIME_KEY, runtime);
    else window.localStorage.removeItem(RUNTIME_KEY);
  } catch {
    /* Remembering the choice is a convenience only. */
  }
}

export default function LessonNotebook({ course, lesson }: { course: Course; lesson: CourseLesson }) {
  const { session } = useAuth();
  const { t } = useTranslation();
  const labels = useCourseLabels();
  const { pathname } = useLocation();
  const [chosen, setChosen] = useState<Runtime | null>(readRuntime);
  const [server, setServer] = useState<NotebookLaunch | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fullScreen, setFullScreen] = useState(false);
  const notebook = lesson.notebook;
  const path = notebook?.path ?? "";

  const hubEnabled = session?.notebooks.hub_enabled ?? false;
  // The workbench notebook loads data; it has no exercises to grade.
  const gradable = (session?.notebooks.grading_enabled ?? false) && !path.startsWith("workbench/");
  const signedIn = session?.authenticated ?? false;
  // Notebooks that compile C, C++ or CUDA cannot run in JupyterLite.
  const browserRunnable = !course.toolchain;
  const usesCuda = course.toolchain?.includes("CUDA") ?? false;
  // A remembered choice only applies while it can be honoured.
  const runtime: Runtime | null =
    (chosen === "server" && !(hubEnabled && signedIn)) || (chosen === "browser" && !browserRunnable) ? null : chosen;

  useEffect(() => {
    if (runtime !== "server" || !path) return;
    let cancelled = false;
    services.launchNotebook(path).then(
      (launch) => { if (!cancelled) setServer(launch); },
      (caught: unknown) => { if (!cancelled) setError((caught as ApiError).detail); }
    );
    return () => {
      cancelled = true;
    };
  }, [runtime, path]);

  useEffect(() => {
    if (!fullScreen) return;
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") setFullScreen(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fullScreen]);

  if (!notebook) return null;

  const browserUrl = `/notebooks/notebooks/index.html?path=${encodeURIComponent(path)}`;
  const downloadUrl = `/notebooks/files/${path}`;
  const colabUrl = NOTEBOOKS_GITHUB_PATH
    ? `https://colab.research.google.com/github/${NOTEBOOKS_GITHUB_PATH}/${path}`
    : null;
  const frameUrl = runtime === "browser" ? browserUrl : runtime === "server" ? server?.url ?? null : null;

  const choose = (next: Runtime | null) => {
    setError(null);
    setServer(null);
    setChosen(next);
    rememberRuntime(next);
  };

  const actions = (
    <span className="flex flex-wrap items-center gap-x-4 gap-y-1 text-small">
      {frameUrl && (
        <button type="button" className="text-primary underline cursor-pointer" onClick={() => setFullScreen((value) => !value)}>
          {fullScreen ? t("coursePages.notebook.exitFullScreen") : t("notebook.fullScreen")}
        </button>
      )}
      {frameUrl && <a href={frameUrl} target="_blank" rel="noopener">{t("coursePages.notebook.newTab")}<span className="sr-only"> {t("coursePages.overview.opensInNewTab")}</span></a>}
      {runtime === "server" && server && <a href={server.lab_url} target="_blank" rel="noopener">{t("coursePages.notebook.jupyterLabAction")}<span className="sr-only"> {t("coursePages.overview.opensInNewTab")}</span></a>}
      {colabUrl && <a href={colabUrl} target="_blank" rel="noopener">{t("coursePages.notebook.openInColabAction")}<span className="sr-only"> {t("coursePages.overview.opensInNewTab")}</span></a>}
      <a href={downloadUrl} download>{t("coursePages.notebook.downloadIpynb")}</a>
      {runtime && <button type="button" className="text-primary underline cursor-pointer" onClick={() => choose(null)}>{t("coursePages.notebook.changeRuntime")}</button>}
    </span>
  );

  return (
    <section className="my-8 border border-rule-strong bg-paper-raised" aria-labelledby="lesson-notebook-title">
      <header className="flex flex-wrap items-baseline justify-between gap-3 px-4 py-3 border-b border-rule">
        <div className="min-w-0">
          <p className="field-label">{t("coursePages.notebook.dependencyLabel")} · {labels.tier(course.dependencyTier)}{course.toolchain ? ` · ${course.toolchain}` : ""}</p>
          <h2 id="lesson-notebook-title" className="text-h3 truncate">📓 {notebook.title}</h2>
        </div>
        {actions}
      </header>

      {!runtime && (
        <div className="p-4 sm:p-6">
          <p className="mb-4 max-w-measure">{t("coursePages.notebook.buildItYourself")}</p>
          <div className="grid sm:grid-cols-2 gap-4">
            {browserRunnable ? (
              <button type="button" onClick={() => choose("browser")} className="text-left border border-rule-strong bg-paper p-4 cursor-pointer hover:border-primary">
                <span className="block font-semibold mb-1">{t("coursePages.notebook.runInBrowser")}</span>
                <span className="block text-small text-ink-muted">{t("coursePages.notebook.browserDetails")}</span>
              </button>
            ) : (
              <div className="border border-rule bg-paper p-4 text-small">
                <span className="block font-semibold mb-1">{t("coursePages.notebook.compilerRequired")}</span>
                <span className="block text-ink-muted">
                  {t("coursePages.notebook.compilerDetails", { toolchain: course.toolchain })}{" "}
                  {colabUrl && <><a href={colabUrl} target="_blank" rel="noopener">{t("coursePages.notebook.openColab")}<span className="sr-only"> {t("coursePages.overview.opensInNewTab")}</span></a>{usesCuda ? `, ${t("coursePages.notebook.cudaGpuRuntime")}` : ""}.{" "}</>}
                  {t("coursePages.notebook.downloadIt")} {t("coursePages.notebook.runWithCompiler")}
                </span>
              </div>
            )}
            {hubEnabled && signedIn ? (
              <button type="button" onClick={() => choose("server")} className="text-left border border-rule-strong bg-paper p-4 cursor-pointer hover:border-primary">
                <span className="block font-semibold mb-1">{t("coursePages.notebook.openSavedCopy")}</span>
                <span className="block text-small text-ink-muted">{t("coursePages.notebook.serverDetails")}</span>
              </button>
            ) : hubEnabled ? (
              <Link to={`/login?next=${encodeURIComponent(pathname)}`} className="block border border-rule-strong bg-paper p-4 no-underline text-ink hover:border-primary">
                <span className="block font-semibold mb-1">{t("coursePages.notebook.signInToSave")}</span>
                <span className="block text-small text-ink-muted">{t("coursePages.notebook.serverSignInDetails")}</span>
              </Link>
            ) : (
              <div className="border border-rule bg-paper p-4 text-small text-ink-muted">
                {t("coursePages.notebook.downloadForJupyter")}
              </div>
            )}
          </div>
        </div>
      )}

      {runtime === "server" && !server && !error && (
        <p className="px-4 py-6 text-small" role="status">{t("coursePages.notebook.startingServer")}</p>
      )}
      {error && <p role="alert" className="px-4 py-4 text-small text-state-bad">{error}</p>}

      {frameUrl && (
        <div className={fullScreen ? "fixed inset-0 z-50 bg-paper flex flex-col" : ""}>
          {fullScreen && (
            <div className="flex flex-wrap items-baseline justify-between gap-3 px-4 py-2 border-b border-rule bg-paper-raised">
              <span className="font-semibold truncate">📓 {notebook.title}</span>
              {actions}
            </div>
          )}
          {/* Sandboxed so a notebook can never navigate this page away. */}
          <iframe
            key={frameUrl}
            src={frameUrl}
            title={t("coursePages.notebook.frameTitle", { title: notebook.title })}
            className={fullScreen ? "w-full flex-grow border-0" : "w-full h-[85vh] border-0 border-t border-rule"}
            sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-downloads allow-modals"
            allow="clipboard-read; clipboard-write"
          />
        </div>
      )}

      {gradable && (
        <div className="px-4 py-4 border-t border-rule">
          <h3 className="font-semibold mb-2">{t("coursePages.notebook.handIn")}</h3>
          <NotebookSubmission path={path} />
        </div>
      )}

      <p className="px-4 py-3 border-t border-rule text-caption text-ink-muted">
        {runtime === "server"
          ? `${t("coursePages.notebook.savedInWorkspace")} `
          : runtime === "browser"
            ? `${t("coursePages.notebook.runningInBrowser")} `
            : ""}
        {t("coursePages.notebook.trustWarning")}
      </p>
    </section>
  );
}
