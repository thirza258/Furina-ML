import { useCallback, useEffect, useState } from "react";

import WorkspaceFrame, {
  CodeEditor,
  DsEmpty,
  DsLoading,
  DsNotice,
} from "../../components/dataScience/WorkspaceFrame";
import { useDataScience } from "../../context/dataScienceContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type {
  DsNotebookArtifact,
  DsNotebookCell,
  DsPythonLabResult,
  DsPythonLabStatus,
} from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The request failed.");
}

function cellText(cell: DsNotebookCell): string {
  return Array.isArray(cell.source) ? cell.source.join("") : cell.source;
}

function withText(cell: DsNotebookCell, text: string): DsNotebookCell {
  return { ...cell, source: text.split("\n").map((line, index, all) => `${line}${index < all.length - 1 ? "\n" : ""}`) };
}

export default function PythonLab() {
  const { project, version } = useDataScience();
  const [tab, setTab] = useState<"scratchpad" | "notebooks">("scratchpad");
  const [status, setStatus] = useState<DsPythonLabStatus | null>(null);
  const [code, setCode] = useState("print(df.shape)\ndf.head()");
  const [result, setResult] = useState<DsPythonLabResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [notebooks, setNotebooks] = useState<DsNotebookArtifact[]>([]);
  const [notebook, setNotebook] = useState<DsNotebookArtifact | null>(null);
  const [notebookName, setNotebookName] = useState("Untitled analysis");
  const [notebookResult, setNotebookResult] = useState<DsPythonLabResult | null>(null);

  usePageSeo({
    title: "Python Lab — run Python against a dataset version | Furina ML",
    description: "Notebook creation, editable code, isolated execution, figures and .ipynb export, connected to the project's immutable dataset versions.",
    path: "/app/datascience/python-lab",
  });

  useEffect(() => {
    void dataScience.pythonLabStatus().then(setStatus, (caught: unknown) => setError(detail(caught)));
  }, []);

  const loadNotebooks = useCallback(async () => {
    if (!project) { setNotebooks([]); return; }
    try {
      const response = await dataScience.listNotebooks(project.id);
      setNotebooks(response.results);
    } catch (caught) { setError(detail(caught)); }
  }, [project]);

  useEffect(() => { void loadNotebooks(); }, [loadNotebooks]);

  const run = async () => {
    setBusy(true); setError(null);
    try {
      const response = await dataScience.runPython(code, version?.id);
      setResult(response.result);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const createNotebook = async () => {
    if (!project) return;
    setError(null);
    try {
      const response = await dataScience.createNotebook(project.id, notebookName);
      setNotebook(response);
      await loadNotebooks();
      setTab("notebooks");
    } catch (caught) { setError(detail(caught)); }
  };

  const openNotebook = async (id: string) => {
    setError(null);
    try {
      const response = await dataScience.getNotebook(id);
      setNotebook(response);
      setNotebookName(response.name);
      setNotebookResult(
        response.last_result && "status" in response.last_result
          ? (response.last_result as DsPythonLabResult)
          : null
      );
    } catch (caught) { setError(detail(caught)); }
  };

  const updateCell = (index: number, text: string) => {
    if (!notebook) return;
    const cells = notebook.notebook.cells.map((cell, position) => position === index ? withText(cell, text) : cell);
    setNotebook({ ...notebook, notebook: { ...notebook.notebook, cells } });
  };

  const addCell = (kind: "code" | "markdown") => {
    if (!notebook) return;
    const cell: DsNotebookCell = { cell_type: kind, source: [""], metadata: {}, ...(kind === "code" ? { outputs: [], execution_count: null } : {}) };
    setNotebook({ ...notebook, notebook: { ...notebook.notebook, cells: [...notebook.notebook.cells, cell] } });
  };

  const removeCell = (index: number) => {
    if (!notebook) return;
    setNotebook({ ...notebook, notebook: { ...notebook.notebook, cells: notebook.notebook.cells.filter((_cell, position) => position !== index) } });
  };

  const saveNotebook = async () => {
    if (!notebook) return;
    setBusy(true); setError(null);
    try {
      const response = await dataScience.updateNotebook(notebook.id, { name: notebookName, notebook: notebook.notebook });
      setNotebook(response);
      await loadNotebooks();
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const runNotebook = async () => {
    if (!notebook) return;
    setBusy(true); setError(null);
    try {
      const saved = await dataScience.updateNotebook(notebook.id, { name: notebookName, notebook: notebook.notebook });
      const response = await dataScience.executeNotebook(saved.id, version?.id);
      setNotebook(response.notebook);
      setNotebookResult(response.result);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const deleteNotebook = async (id: string) => {
    if (!window.confirm("Delete this notebook? This cannot be undone.")) return;
    setError(null);
    try {
      await dataScience.deleteNotebook(id);
      if (notebook?.id === id) setNotebook(null);
      await loadNotebooks();
    } catch (caught) { setError(detail(caught)); }
  };

  return (
    <WorkspaceFrame
      title="Python Lab"
      description="A Python-first environment connected to the same immutable versions as the visual tools. Server execution is isolated, time-limited and import-restricted."
      actions={<LinkHelp />}
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {status && (
        <div className="mb-6">
          <DsNotice tone={status.enabled ? (status.sandbox === "bubblewrap" ? "success" : "warning") : "warning"}>
            Python execution: <strong>{status.sandbox === "bubblewrap" ? "bubblewrap sandbox" : status.sandbox === "reduced" ? "reduced sandbox (operator opt-in)" : "unavailable"}</strong>. {status.notes.join(" ")}
            {version ? ` The selected version is exposed as the DataFrame \`df\`.` : " Select a dataset version to expose `df`."}
          </DsNotice>
        </div>
      )}

      <div className="flex gap-1 border-b border-rule mb-6" role="tablist">
        {(["scratchpad", "notebooks"] as const).map((entry) => (
          <button key={entry} type="button" role="tab" aria-selected={tab === entry} onClick={() => setTab(entry)} className={`min-h-11 px-4 text-small border-b-2 -mb-px capitalize ${tab === entry ? "border-primary font-medium" : "border-transparent text-ink-muted"}`}>{entry}</button>
        ))}
      </div>

      {tab === "scratchpad" && (
        <div className="grid lg:grid-cols-2 gap-8">
          <section>
            <h2 className="panel-title">Scratchpad</h2>
            <CodeEditor label="Python" value={code} onChange={setCode} rows={18} />
            <div className="flex flex-wrap gap-2 mt-3">
              <button type="button" className="btn btn-primary" onClick={() => void run()} disabled={busy || status?.enabled === false}>{busy ? "Running…" : "Run code"}</button>
              <button type="button" className="btn btn-secondary" onClick={() => { setCode("import pandas as pd\nimport numpy as np\n\n# df is the selected dataset version\nprint(df.dtypes)\ndf.describe(include='all').T"); }}>Insert profiling example</button>
            </div>
            <p className="text-caption text-ink-muted mt-3">Imports are limited to scientific Python. Network access, filesystem access outside the temporary workspace, subprocesses and dunder attribute access are blocked. Generated code is never run automatically.</p>
          </section>
          <section>
            <h2 className="panel-title">Output</h2>
            {busy && <DsLoading label="Executing in the sandbox…" />}
            {!result && !busy && <p className="text-small text-ink-muted">Run code to see standard output, the final expression, errors and any matplotlib figures.</p>}
            {result && <ExecutionResult result={result} />}
          </section>
        </div>
      )}

      {tab === "notebooks" && (
        <div className="grid xl:grid-cols-[18rem_minmax(0,1fr)] gap-8">
          <aside>
            <h2 className="panel-title">Notebooks</h2>
            <div className="space-y-2 mb-4">
              <input value={notebookName} onChange={(event) => setNotebookName(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" placeholder="Notebook name" />
              <button type="button" className="btn btn-secondary w-full" onClick={() => void createNotebook()} disabled={!project}>New notebook</button>
            </div>
            <ul className="divide-y divide-rule">
              {notebooks.map((entry) => (
                <li key={entry.id} className="py-2 flex items-center justify-between gap-2 text-small">
                  <button type="button" className="text-left underline" onClick={() => void openNotebook(entry.id)}>{entry.name}</button>
                  <button type="button" className="text-state-bad" onClick={() => void deleteNotebook(entry.id)}>Delete</button>
                </li>
              ))}
            </ul>
            {!project && <p className="text-caption text-ink-muted mt-2">Choose a project to store notebooks.</p>}
          </aside>
          <div className="min-w-0">
            {!notebook && <DsEmpty title="No notebook open">Create a notebook or open one from the list. A notebook is stored in the project and can be exported as .ipynb.</DsEmpty>}
            {notebook && (
              <section>
                <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                  <h2 className="text-h3">{notebook.name}</h2>
                  <div className="flex flex-wrap gap-2">
                    <button type="button" className="btn btn-secondary" onClick={() => addCell("markdown")}>Add Markdown</button>
                    <button type="button" className="btn btn-secondary" onClick={() => addCell("code")}>Add code</button>
                    <button type="button" className="btn btn-secondary" onClick={() => void saveNotebook()} disabled={busy}>Save</button>
                    <button type="button" className="btn btn-primary" onClick={() => void runNotebook()} disabled={busy || status?.enabled === false}>{busy ? "Running…" : "Run all"}</button>
                    <a className="btn btn-secondary" href={dataScience.notebookDownloadUrl(notebook.id)}>Download .ipynb</a>
                  </div>
                </div>
                <div className="space-y-3">
                  {notebook.notebook.cells.map((cell, index) => (
                    <article key={index} className={`border ${cell.cell_type === "code" ? "border-rule bg-paper-raised" : "border-rule bg-paper-sunken"} p-3`}>
                      <div className="flex items-center justify-between mb-2">
                        <span className="field-label">{cell.cell_type} {index + 1}</span>
                        <button type="button" className="text-caption text-state-bad" onClick={() => removeCell(index)}>Remove</button>
                      </div>
                      <textarea value={cellText(cell)} onChange={(event) => updateCell(index, event.target.value)} rows={Math.max(3, Math.min(14, cellText(cell).split("\n").length + 1))} spellCheck={false} className={`w-full border border-rule-strong p-2 text-small ${cell.cell_type === "code" ? "bg-[#1E1B18] font-mono text-[#EDE8DF]" : "bg-paper-raised font-serif"}`} />
                    </article>
                  ))}
                </div>
                {notebookResult && <section className="mt-6"><h2 className="panel-title">Latest run</h2><ExecutionResult result={notebookResult} /></section>}
                {notebook.execution_history.length > 0 && (
                  <section className="mt-6">
                    <h2 className="panel-title">Execution history</h2>
                    <ol className="divide-y divide-rule text-small">
                      {notebook.execution_history.slice().reverse().map((entry, index) => (
                        <li key={`${entry.at}-${index}`} className="py-2">
                          <span className="font-medium">{entry.status}</span> · {entry.sandbox} · {new Date(entry.at).toLocaleString()}
                          {entry.stdout_preview && <span className="block text-caption text-ink-muted font-mono">{entry.stdout_preview.slice(0, 160)}</span>}
                          {entry.error && <span className="block text-caption text-state-bad">{entry.error.slice(0, 160)}</span>}
                        </li>
                      ))}
                    </ol>
                  </section>
                )}
              </section>
            )}
          </div>
        </div>
      )}
    </WorkspaceFrame>
  );
}

function LinkHelp() {
  return <span className="text-caption text-ink-muted">The same dataset version powers the visual workbench and this notebook.</span>;
}

function ExecutionResult({ result }: { result: DsPythonLabResult }) {
  return (
    <div className="space-y-3">
      <p className="text-small"><span className="field-label">Status</span> {result.status} · sandbox {result.sandbox}{result.dataset_loaded ? " · dataset loaded as df" : ""}</p>
      {result.stdout && <div><p className="field-label mb-1">stdout</p><pre className="max-h-64 overflow-auto border border-rule bg-paper-raised p-2 text-caption whitespace-pre-wrap">{result.stdout}</pre></div>}
      {result.stderr && <div><p className="field-label mb-1">stderr</p><pre className="max-h-64 overflow-auto border border-rule bg-paper-raised p-2 text-caption whitespace-pre-wrap">{result.stderr}</pre></div>}
      {result.result && <div><p className="field-label mb-1">Final value</p><pre className="max-h-64 overflow-auto border border-rule bg-paper-raised p-2 text-caption whitespace-pre-wrap">{result.result}</pre></div>}
      {result.error && <DsNotice tone="error">{result.error}</DsNotice>}
      {result.figures.map((figure, index) => <img key={index} src={figure} alt={`Figure ${index + 1} from the Python Lab`} className="max-w-full border border-rule bg-white" />)}
    </div>
  );
}