import { useCallback, useEffect, useMemo, useState } from "react";

import WorkspaceFrame, {
  DsEmpty,
  DsLoading,
  DsNotice,
  JsonBlock,
} from "../../components/dataScience/WorkspaceFrame";
import { useDataScience } from "../../context/dataScienceContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsExperiment, DsExperimentComparison, DsVersion } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The request failed.");
}

const ANALYSIS_TYPES = [
  { value: "descriptive", label: "Descriptive statistics" },
  { value: "eda", label: "Exploratory analysis" },
  { value: "correlation", label: "Correlation" },
  { value: "hypothesis_test", label: "Hypothesis test" },
];

export default function DataScienceExperiments() {
  const { project, version } = useDataScience();
  const [schema, setSchema] = useState<DsVersion | null>(null);
  const [experiments, setExperiments] = useState<DsExperiment[]>([]);
  const [name, setName] = useState("");
  const [hypothesis, setHypothesis] = useState("");
  const [analysisType, setAnalysisType] = useState("descriptive");
  const [columns, setColumns] = useState<string[]>([]);
  const [method, setMethod] = useState("pearson");
  const [testType, setTestType] = useState("welch_t");
  const [groupColumn, setGroupColumn] = useState("");
  const [seed, setSeed] = useState("");
  const [missingStrategy, setMissingStrategy] = useState("none");
  const [groupBy, setGroupBy] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [comparison, setComparison] = useState<DsExperimentComparison | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(false);

  usePageSeo({
    title: "Experiments — compare analytical approaches | Furina ML",
    description: "Record every analytical configuration, execute it, and compare actual results across dataset versions and missing-value strategies.",
    path: "/app/datascience/experiments",
  });

  useEffect(() => {
    if (!version) { setSchema(null); return; }
    let cancelled = false;
    void dataScience.getVersion(version.id).then(
      (response) => {
        if (cancelled) return;
        setSchema(response);
        setColumns(response.schema.filter((column) => column.kind === "numeric").slice(0, 4).map((column) => column.name));
        setGroupColumn(response.schema.filter((column) => column.kind !== "numeric")[0]?.name ?? "");
      },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, [version]);

  const load = useCallback(async () => {
    if (!project) { setExperiments([]); return; }
    setLoading(true);
    try {
      const response = await dataScience.listExperiments(project.id);
      setExperiments(response.results);
    } catch (caught) { setError(detail(caught)); } finally { setLoading(false); }
  }, [project]);
  useEffect(() => { void load(); }, [load]);

  const columnsAvailable = useMemo(() => schema?.schema ?? [], [schema]);

  const create = async () => {
    if (!project || !version || !name.trim()) return;
    setBusy(true); setError(null);
    try {
      await dataScience.createExperiment({
        project: project.id,
        version: version.id,
        name: name.trim(),
        hypothesis: hypothesis.trim(),
        analysis_type: analysisType,
        configuration: {
          columns,
          missing_strategy: missingStrategy,
          ...(groupBy ? { group_by: groupBy } : {}),
          ...(analysisType === "correlation" ? { method } : {}),
          ...(analysisType === "hypothesis_test" ? { test_type: testType, parameters: { value_column: columns[0], group_column: groupColumn } } : {}),
        },
        seed: seed === "" ? null : Number(seed),
      });
      setName("");
      setHypothesis("");
      await load();
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const compare = async () => {
    if (selected.length < 2) return;
    setError(null);
    try {
      setComparison(await dataScience.compareExperiments(selected));
    } catch (caught) { setError(detail(caught)); }
  };

  return (
    <WorkspaceFrame
      title="Experiments"
      description="Track an analytical configuration and the result it actually produced. Comparisons are built from stored outputs, never from imagined values."
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {!version && <DsEmpty title="Choose a version">Experiments are tied to an immutable dataset version. Import a dataset first.</DsEmpty>}
      {version && (
        <div className="grid lg:grid-cols-[1fr_1.4fr] gap-8">
          <section>
            <h2 className="panel-title">New experiment</h2>
            <div className="space-y-3">
              <label className="block"><span className="field-label mb-1 block">Name</span><input value={name} onChange={(event) => setName(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" placeholder="e.g. Missing values: median imputation" /></label>
              <label className="block"><span className="field-label mb-1 block">Hypothesis or purpose</span><textarea value={hypothesis} onChange={(event) => setHypothesis(event.target.value)} rows={2} className="w-full border border-rule-strong bg-paper-raised p-2 text-small" /></label>
              <label className="block"><span className="field-label mb-1 block">Analysis</span><select value={analysisType} onChange={(event) => setAnalysisType(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{ANALYSIS_TYPES.map((entry) => <option key={entry.value} value={entry.value}>{entry.label}</option>)}</select></label>
              <fieldset><legend className="field-label mb-1">Columns</legend><div className="max-h-36 overflow-auto border border-rule bg-paper-raised p-2">{columnsAvailable.map((column) => <label key={column.name} className="flex items-center gap-2 text-small"><input type="checkbox" checked={columns.includes(column.name)} onChange={(event) => setColumns((current) => event.target.checked ? [...current, column.name] : current.filter((entry) => entry !== column.name))} className="accent-primary" /><span className="font-mono">{column.name}</span></label>)}</div></fieldset>
              {analysisType === "correlation" && <label className="block"><span className="field-label mb-1 block">Method</span><select value={method} onChange={(event) => setMethod(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["pearson", "spearman", "kendall"].map((entry) => <option key={entry}>{entry}</option>)}</select></label>}
              {analysisType === "hypothesis_test" && <><label className="block"><span className="field-label mb-1 block">Test</span><select value={testType} onChange={(event) => setTestType(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["welch_t", "independent_t", "mann_whitney", "anova", "kruskal", "paired_t", "wilcoxon"].map((entry) => <option key={entry}>{entry}</option>)}</select></label><label className="block"><span className="field-label mb-1 block">Group column</span><select value={groupColumn} onChange={(event) => setGroupColumn(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{columnsAvailable.filter((column) => column.kind !== "numeric").map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label></>}
              <div className="grid grid-cols-2 gap-3">
                <label className="block"><span className="field-label mb-1 block">Missing-value strategy</span><select value={missingStrategy} onChange={(event) => setMissingStrategy(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="none">Leave as is</option><option value="drop">Drop incomplete rows</option><option value="mean">Mean imputation</option><option value="median">Median imputation</option><option value="mode">Mode imputation</option></select></label>
                <label className="block"><span className="field-label mb-1 block">Impute within group (optional)</span><select value={groupBy} onChange={(event) => setGroupBy(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">No group</option>{columnsAvailable.filter((column) => column.kind !== "numeric").map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>
              </div>
              <label className="block"><span className="field-label mb-1 block">Random seed (optional)</span><input value={seed} onChange={(event) => setSeed(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label>
              <button type="button" className="btn btn-primary w-full" onClick={() => void create()} disabled={busy || !name.trim()}>{busy ? "Running…" : "Execute experiment"}</button>
              <p className="text-caption text-ink-muted">The experiment runs now — including the missing-value strategy — and stores its output, preprocessing record, library versions, seed and configuration. Changing the dataset later does not alter this record.</p>
            </div>
          </section>

          <section>
            <h2 className="panel-title">Tracked experiments</h2>
            {loading && <DsLoading />}
            {!loading && experiments.length === 0 && <p className="text-small text-ink-muted">No experiments yet.</p>}
            <ul className="divide-y divide-rule">
              {experiments.map((experiment) => (
                <li key={experiment.id} className="py-3">
                  <div className="flex items-start gap-3">
                    <input type="checkbox" checked={selected.includes(experiment.id)} onChange={(event) => setSelected((current) => event.target.checked ? [...current, experiment.id] : current.filter((entry) => entry !== experiment.id))} className="mt-1 accent-primary" aria-label={`Select ${experiment.name}`} />
                    <div className="flex-1">
                      <h3 className="font-medium">{experiment.name}</h3>
                      <p className="text-caption text-ink-muted">{String(experiment.configuration.analysis_type ?? "")} · seed {experiment.seed ?? "—"} · {new Date(experiment.created_at).toLocaleString()}</p>
                      {experiment.hypothesis && <p className="text-small mt-1">{experiment.hypothesis}</p>}
                      {experiment.results.summary && <p className="text-caption mt-1 font-mono">{JSON.stringify(experiment.results.summary).slice(0, 280)}</p>}
                      <details className="mt-1"><summary className="cursor-pointer text-caption">Configuration & library versions</summary><JsonBlock value={{ configuration: experiment.configuration, library_versions: experiment.library_versions, results: experiment.results }} label="Experiment record" /></details>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
            <div className="flex gap-2 mt-4">
              <button type="button" className="btn btn-secondary" onClick={() => void compare()} disabled={selected.length < 2}>Compare selected ({selected.length})</button>
            </div>
            {comparison && (
              <div className="mt-6 overflow-auto">
                <h3 className="text-h3 mb-2">Comparison</h3>
                <table className="w-full text-small">
                  <thead><tr className="border-b border-rule"><th className="py-1 text-left">Experiment</th><th className="py-1 text-left">Version</th><th className="py-1 text-left">Configuration</th><th className="py-1 text-left">Result</th></tr></thead>
                  <tbody>{comparison.results.map((row) => <tr key={row.id} className="border-b border-rule align-top"><td className="py-2">{row.name}</td><td className="py-2">v{row.dataset_version}</td><td className="py-2 font-mono text-caption">{JSON.stringify(row.configuration).slice(0, 160)}</td><td className="py-2 font-mono text-caption">{JSON.stringify(row.results).slice(0, 200)}</td></tr>)}</tbody>
                </table>
                <p className="text-caption text-ink-muted mt-2">{comparison.notes.join(" ")}</p>
              </div>
            )}
          </section>
        </div>
      )}
    </WorkspaceFrame>
  );
}