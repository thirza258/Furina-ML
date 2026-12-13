import { useCallback, useEffect, useMemo, useState } from "react";

import WorkspaceFrame, {
  DataPreviewTable,
  DsEmpty,
  DsNotice,
  JsonBlock,
} from "../../components/dataScience/WorkspaceFrame";
import { useDataScience } from "../../context/dataScienceContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type {
  DsOperation,
  DsPipeline,
  DsPipelineStep,
  DsTransformationOutput,
  DsVersion,
} from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The request failed.");
}

const COLUMN_ARRAY_KEYS = new Set(["columns", "subset", "group_by", "id_vars", "value_vars", "left_on", "right_on", "value_columns"]);
const COLUMN_KEYS = new Set(["column", "group_column", "value_column"]);
const BOOLEAN_KEYS = new Set(["regex", "drop_original"]);
const JSON_KEYS = new Set(["mapping", "aggregations", "probability"]);

function enumOptions(operation: string, key: string): string[] | null {
  if (key === "strategy") return ["mean", "median", "mode", "constant", "ffill", "bfill", "zero"];
  if (key === "dtype") return ["float", "int", "string", "boolean", "datetime", "category"];
  if (key === "errors") return ["coerce", "raise"];
  if (key === "how") return ["any", "all"];
  if (key === "keep") return ["first", "last"];
  if (key === "na_position") return ["first", "last"];
  if (key === "mode") return ["keep", "drop"];
  if (key === "method") return operation === "outliers" ? ["iqr", "zscore"] : ["minmax", "zscore", "robust"];
  if (key === "action") return ["flag", "clip", "drop"];
  if (key === "aggfunc") return ["mean", "sum", "count", "min", "max", "median"];
  if (key === "operation") {
    if (operation === "string_op") return ["trim", "lower", "upper", "title", "replace", "contains", "extract"];
    if (operation === "datetime_op") return ["year", "month", "day", "weekday", "quarter", "format"];
    if (operation === "numeric_op") return ["log", "log1p", "sqrt", "abs", "round", "clip", "bucket"];
  }
  return null;
}

function defaultValue(operation: DsOperation, key: string): unknown {
  if (COLUMN_ARRAY_KEYS.has(key)) return [];
  if (key === "into") return "";
  if (JSON_KEYS.has(key)) return key === "aggregations" ? [] : {};
  const options = enumOptions(operation.name, key);
  if (options) return options[0];
  if (BOOLEAN_KEYS.has(key)) return false;
  if (["value", "bins", "new_column", "name", "separator", "pattern", "replacement", "format", "suffix", "threshold", "other_version_id", "expression"].includes(key)) return "";
  return "";
}

function defaultStep(operation: DsOperation): DsPipelineStep {
  const parameters: Record<string, unknown> = {};
  for (const key of Object.keys(operation.parameters)) parameters[key] = defaultValue(operation, key);
  return { operation: operation.name, parameters, enabled: true };
}

function summarize(step: DsPipelineStep, operations: DsOperation[]): string {
  const operation = operations.find((entry) => entry.name === step.operation);
  const parts = Object.entries(step.parameters ?? {})
    .filter(([, value]) => value !== "" && value !== null && value !== undefined && !(Array.isArray(value) && value.length === 0))
    .slice(0, 3)
    .map(([key, value]) => `${key}: ${Array.isArray(value) ? value.join(", ") : typeof value === "object" ? JSON.stringify(value) : String(value)}`);
  return `${operation?.label ?? step.operation}${parts.length ? ` · ${parts.join(" · ")}` : ""}`;
}

export default function DataWrangling() {
  const { project, dataset, version, refreshWorkspace, selectDataset } = useDataScience();
  const [schema, setSchema] = useState<DsVersion | null>(null);
  const [operations, setOperations] = useState<DsOperation[]>([]);
  const [steps, setSteps] = useState<DsPipelineStep[]>([]);
  const [history, setHistory] = useState<DsPipelineStep[][]>([]);
  const [future, setFuture] = useState<DsPipelineStep[][]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [addName, setAddName] = useState("");
  const [output, setOutput] = useState<DsTransformationOutput | null>(null);
  const [pipelines, setPipelines] = useState<DsPipeline[]>([]);
  const [pipelineName, setPipelineName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  usePageSeo({
    title: "Data wrangling — build and execute a transformation pipeline | Furina ML",
    description: "Clean, reshape, join and engineer columns through an auditable pipeline; every execution creates a new immutable dataset version.",
    path: "/app/datascience/wrangling",
  });

  useEffect(() => {
    void dataScience.listOperations().then((response) => {
      setOperations(response.results);
      if (response.results.length) setAddName((current) => current || response.results[0].name);
    }, (caught: unknown) => setError(detail(caught)));
  }, []);

  useEffect(() => {
    if (!version) { setSchema(null); setSteps([]); return; }
    let cancelled = false;
    void dataScience.getVersion(version.id).then(
      (response) => { if (!cancelled) setSchema(response); },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, [version]);

  const loadPipelines = useCallback(async () => {
    if (!project) { setPipelines([]); return; }
    try {
      const response = await dataScience.listPipelines(project.id);
      setPipelines(response.results);
    } catch (caught) { setError(detail(caught)); }
  }, [project]);
  useEffect(() => { void loadPipelines(); }, [loadPipelines]);

  const columns = useMemo(() => schema?.schema.map((column) => column.name) ?? [], [schema]);
  const chosenOperation = selected !== null ? operations.find((entry) => entry.name === steps[selected]?.operation) : undefined;

  const commit = (next: DsPipelineStep[]) => {
    setHistory((current) => [...current.slice(-49), steps]);
    setFuture([]);
    setSteps(next);
  };

  const undo = () => {
    const previous = history[history.length - 1];
    if (!previous) return;
    setHistory((current) => current.slice(0, -1));
    setFuture((current) => [steps, ...current].slice(0, 50));
    setSteps(previous);
    setSelected(null);
  };

  const redo = () => {
    const next = future[0];
    if (!next) return;
    setFuture((current) => current.slice(1));
    setHistory((current) => [...current, steps]);
    setSteps(next);
    setSelected(null);
  };

  const updateStep = (index: number, next: DsPipelineStep) => {
    commit(steps.map((step, position) => position === index ? next : step));
  };

  const add = () => {
    const operation = operations.find((entry) => entry.name === addName);
    if (!operation) return;
    commit([...steps, defaultStep(operation)]);
    setSelected(steps.length);
    setOutput(null);
  };

  const move = (index: number, direction: -1 | 1) => {
    const target = index + direction;
    if (target < 0 || target >= steps.length) return;
    const next = [...steps];
    [next[index], next[target]] = [next[target], next[index]];
    commit(next);
    setSelected(target);
  };

  const preview = async () => {
    if (!version || !steps.length) return;
    setBusy(true); setError(null);
    try {
      const response = await dataScience.previewTransformation(version.id, steps, 100);
      setOutput(response.output);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const execute = async () => {
    if (!version || !steps.length || !dataset) return;
    setBusy(true); setError(null);
    try {
      const response = await dataScience.executeTransformation(version.id, steps, { notes: pipelineName ? `Recipe: ${pipelineName}` : "" });
      setOutput({ ...response.preview, output_version: response.output_version });
      await refreshWorkspace();
      await selectDataset(dataset.id, response.output_version.id);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const savePipeline = async () => {
    if (!project || !pipelineName.trim() || !steps.length) return;
    setBusy(true); setError(null);
    try {
      await dataScience.createPipeline({ project: project.id, name: pipelineName.trim(), steps });
      setPipelineName("");
      await loadPipelines();
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  return (
    <WorkspaceFrame
      title="Data wrangling"
      description="Connect operations into a recipe, preview before applying, and save the result as a new version. The source version is never edited."
      actions={<div className="flex gap-2"><button type="button" className="btn btn-secondary" onClick={undo} disabled={!history.length}>Undo</button><button type="button" className="btn btn-secondary" onClick={redo} disabled={!future.length}>Redo</button><button type="button" className="btn btn-secondary" onClick={() => commit([])} disabled={!steps.length}>Clear pipeline</button></div>}
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {!version && <DsEmpty title="Choose a dataset version">A transformation reads one immutable version and writes another. Import a dataset in the Data Explorer first.</DsEmpty>}
      {version && schema && (
        <div className="grid xl:grid-cols-[20rem_minmax(0,1fr)] gap-8">
          <aside>
            <h2 className="panel-title">Pipeline</h2>
            <div className="flex gap-2 mb-3">
              <select value={addName} onChange={(event) => setAddName(event.target.value)} className="flex-1 min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">
                {operations.map((operation) => <option key={operation.name} value={operation.name}>{operation.group} · {operation.label}</option>)}
              </select>
              <button type="button" className="btn btn-secondary" onClick={add} disabled={!operations.length}>Add</button>
            </div>
            {steps.length === 0 ? <p className="text-small text-ink-muted">Add an operation to start. The recipe runs top to bottom.</p> : (
              <ol className="space-y-2">
                {steps.map((step, index) => (
                  <li key={`${step.operation}-${index}`} className={`border p-2 ${selected === index ? "border-primary bg-paper-raised" : "border-rule bg-paper-raised"}`}>
                    <div className="flex items-start gap-2">
                      <input type="checkbox" checked={step.enabled !== false} onChange={(event) => updateStep(index, { ...step, enabled: event.target.checked })} className="mt-1 accent-primary" aria-label={`Enable step ${index + 1}`} />
                      <button type="button" className="flex-1 text-left text-small" onClick={() => setSelected(index)}>
                        <span className="font-medium">{index + 1}. {summarize(step, operations)}</span>
                        {step.enabled === false && <span className="block text-caption text-ink-muted">Disabled</span>}
                      </button>
                    </div>
                    <div className="flex gap-2 mt-1 pl-6 text-caption">
                      <button type="button" onClick={() => move(index, -1)} disabled={index === 0}>↑</button>
                      <button type="button" onClick={() => move(index, 1)} disabled={index === steps.length - 1}>↓</button>
                      <button type="button" className="text-state-bad" onClick={() => { commit(steps.filter((_entry, position) => position !== index)); setSelected(null); }}>Remove</button>
                    </div>
                  </li>
                ))}
              </ol>
            )}
            <div className="flex flex-wrap gap-2 mt-4">
              <button type="button" className="btn btn-secondary" onClick={() => void preview()} disabled={busy || !steps.length}>Preview</button>
              <button type="button" className="btn btn-primary" onClick={() => void execute()} disabled={busy || !steps.length}>{busy ? "Running…" : "Apply as new version"}</button>
            </div>
            <div className="mt-4 border-t border-rule pt-3">
              <label className="block mb-2"><span className="field-label mb-1 block">Save this recipe</span><input value={pipelineName} onChange={(event) => setPipelineName(event.target.value)} placeholder="Recipe name" className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label>
              <button type="button" className="btn btn-secondary" onClick={() => void savePipeline()} disabled={busy || !pipelineName.trim() || !steps.length}>Save pipeline</button>
            </div>
          </aside>

          <div className="min-w-0">
            {chosenOperation && selected !== null && (
              <section className="border border-rule bg-paper-raised p-4 mb-6">
                <h2 className="text-h3 mb-1">{chosenOperation.label}</h2>
                <p className="text-small text-ink-muted mb-4">{chosenOperation.description}</p>
                <ParameterEditor
                  key={`${selected}-${chosenOperation.name}`}
                  operation={chosenOperation}
                  parameters={steps[selected]?.parameters ?? {}}
                  columns={columns}
                  onChange={(parameters) => updateStep(selected, { ...steps[selected], parameters })}
                />
              </section>
            )}
            {!chosenOperation && <p className="text-small text-ink-muted mb-6">Select a step to edit its parameters, or add one from the left.</p>}

            {output && (
              <section className="space-y-4">
                <h2 className="panel-title">Execution result</h2>
                <p className="text-small">{output.rows_before.toLocaleString()} → {output.rows_after.toLocaleString()} rows; {output.columns_before} → {output.columns_after} columns.</p>
                {output.output_version && <DsNotice tone="success">Created version v{output.output_version.version}. The source version is unchanged; the new version is now selected in the workspace.</DsNotice>}
                {output.warnings.length > 0 && <div className="space-y-1">{output.warnings.map((warning) => <DsNotice key={warning} tone="warning">{warning}</DsNotice>)}</div>}
                <ol className="divide-y divide-rule">
                  {output.steps.map((entry) => (
                    <li key={entry.step} className="py-2 text-small flex flex-wrap justify-between gap-2">
                      <span><span className="font-medium">{entry.step}. {entry.operation}</span> — {entry.message}</span>
                      <span className="text-ink-muted tabular">{entry.skipped ? "skipped" : `${entry.rows_before} → ${entry.rows_after} rows`}</span>
                    </li>
                  ))}
                </ol>
                {output.preview && <DataPreviewTable preview={output.preview} />}
                <JsonBlock value={output} label="Full execution metadata" />
              </section>
            )}

            <section className="mt-8">
              <h2 className="panel-title">Saved pipelines</h2>
              {pipelines.length === 0 ? <p className="text-small text-ink-muted">No recipes saved in this project.</p> : (
                <ul className="divide-y divide-rule">
                  {pipelines.map((pipeline) => (
                    <li key={pipeline.id} className="py-2 flex flex-wrap justify-between gap-2 text-small">
                      <span><span className="font-medium">{pipeline.name}</span> <span className="text-ink-muted">v{pipeline.version} · {pipeline.steps.length} steps</span></span>
                      <span className="flex gap-3">
                        <button type="button" className="underline" onClick={() => { commit(pipeline.steps); setSelected(null); setOutput(null); }}>Load</button>
                        <button type="button" className="underline" onClick={async () => { if (!version || !dataset) return; setBusy(true); setError(null); try { const response = await dataScience.executeTransformation(version.id, pipeline.steps, { pipeline: pipeline.id, notes: `Recipe: ${pipeline.name}` }); setOutput({ ...response.preview, output_version: response.output_version }); await refreshWorkspace(); await selectDataset(dataset.id, response.output_version.id); } catch (caught) { setError(detail(caught)); } finally { setBusy(false); } }}>Execute</button>
                        <button type="button" className="text-state-bad" onClick={async () => { try { await dataScience.deletePipeline(pipeline.id); await loadPipelines(); } catch (caught) { setError(detail(caught)); } }}>Delete</button>
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        </div>
      )}
    </WorkspaceFrame>
  );
}

function ParameterEditor({
  operation,
  parameters,
  columns,
  onChange,
}: {
  operation: DsOperation;
  parameters: Record<string, unknown>;
  columns: string[];
  onChange: (parameters: Record<string, unknown>) => void;
}) {
  const set = (key: string, value: unknown) => onChange({ ...parameters, [key]: value });
  return (
    <div className="grid sm:grid-cols-2 gap-4">
      {Object.entries(operation.parameters).map(([key, description]) => {
        const value = parameters[key];
        if (COLUMN_ARRAY_KEYS.has(key)) {
          const selected = Array.isArray(value) ? value as string[] : [];
          return (
            <fieldset key={key} className="sm:col-span-2">
              <legend className="field-label mb-1">{key}</legend>
              <div className="grid sm:grid-cols-3 gap-x-3 gap-y-1 max-h-36 overflow-auto border border-rule bg-paper p-2">
                {columns.map((column) => (
                  <label key={column} className="flex items-center gap-1.5 text-small">
                    <input type="checkbox" checked={selected.includes(column)} onChange={(event) => set(key, event.target.checked ? [...selected, column] : selected.filter((entry) => entry !== column))} className="accent-primary" />
                    <span className="font-mono">{column}</span>
                  </label>
                ))}
              </div>
              <span className="text-caption text-ink-muted">{description}</span>
            </fieldset>
          );
        }
        if (key === "into") {
          const text = Array.isArray(value) ? value.join(", ") : String(value ?? "");
          return (
            <label key={key} className="block sm:col-span-2"><span className="field-label mb-1 block">{key}</span><input value={text} onChange={(event) => set(key, event.target.value.split(",").map((entry) => entry.trim()).filter(Boolean))} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" placeholder="first, second" /></label>
          );
        }
        if (COLUMN_KEYS.has(key)) {
          return (
            <label key={key} className="block"><span className="field-label mb-1 block">{key}</span>
              <select value={String(value ?? "")} onChange={(event) => set(key, event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">Choose a column</option>{columns.map((column) => <option key={column} value={column}>{column}</option>)}</select>
            </label>
          );
        }
        if (BOOLEAN_KEYS.has(key)) {
          return <label key={key} className="flex items-center gap-2 text-small"><input type="checkbox" checked={Boolean(value)} onChange={(event) => set(key, event.target.checked)} className="accent-primary" />{key}</label>;
        }
        const options = enumOptions(operation.name, key);
        if (options) {
          return (
            <label key={key} className="block"><span className="field-label mb-1 block">{key}</span>
              <select value={String(value ?? options[0])} onChange={(event) => set(key, event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{options.map((option) => <option key={option}>{option}</option>)}</select>
              <span className="text-caption text-ink-muted">{description}</span>
            </label>
          );
        }
        if (JSON_KEYS.has(key)) {
          return (
            <label key={key} className="block sm:col-span-2"><span className="field-label mb-1 block">{key} (JSON)</span>
              <textarea defaultValue={JSON.stringify(value ?? (key === "aggregations" ? [] : {}), null, 2)} onBlur={(event) => { try { set(key, JSON.parse(event.target.value)); } catch { set(key, value); } }} rows={4} className="w-full border border-rule-strong bg-paper-raised p-2 font-mono text-caption" />
              <span className="text-caption text-ink-muted">{description}{key === "aggregations" ? ' e.g. [{"column": "score", "function": "mean", "output": "avg_score"}]' : ""}</span>
            </label>
          );
        }
        return (
          <label key={key} className="block"><span className="field-label mb-1 block">{key}</span>
            <input value={String(value ?? "")} onChange={(event) => {
              const raw = event.target.value;
              if (["bins", "threshold"].includes(key)) set(key, raw === "" ? "" : Number(raw));
              else if (key === "value" && operation.name === "numeric_op" && raw.includes(",")) set(key, raw.split(",").map(Number));
              else set(key, raw);
            }} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" />
            <span className="text-caption text-ink-muted">{description}</span>
          </label>
        );
      })}
    </div>
  );
}