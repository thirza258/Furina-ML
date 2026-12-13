import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";

import ChartCanvas from "../../components/dataScience/ChartCanvas";
import WorkspaceFrame, {
  DsEmpty,
  DsNotice,
  JsonBlock,
  Metric,
} from "../../components/dataScience/WorkspaceFrame";
import { useDataScience } from "../../context/dataScienceContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type {
  DsAssumptionCheck,
  DsChartOutput,
  DsCorrelationOutput,
  DsDistributionInfo,
  DsDistributionOutput,
  DsPowerOutput,
  DsTestCatalogueEntry,
  DsTestOutput,
  DsVersion,
} from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The request failed.");
}

function fmt(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (Math.abs(value) !== 0 && Math.abs(value) < 0.001) return value.toExponential(3);
  return value.toFixed(digits).replace(/0+$/, "").replace(/\.$/, "");
}

function pct(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(1)}%`;
}

const TABS = [
  { id: "descriptive", label: "Descriptive" },
  { id: "distributions", label: "Distributions" },
  { id: "tests", label: "Hypothesis tests" },
  { id: "correlation", label: "Correlation" },
  { id: "power", label: "Power & sample size" },
  { id: "assumptions", label: "Assumptions" },
  { id: "multiple", label: "Multiple testing" },
] as const;

type Tab = (typeof TABS)[number]["id"];

const GROUP_TESTS = new Set(["independent_t", "welch_t", "mann_whitney", "anova", "kruskal", "levene"]);
const PAIRED_TESTS = new Set(["paired_t", "wilcoxon", "ks"]);

export default function StatisticalWorkbench() {
  const { version } = useDataScience();
  const [tab, setTab] = useState<Tab>("descriptive");
  const [schema, setSchema] = useState<DsVersion | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  usePageSeo({
    title: "Statistical workbench — descriptive statistics and hypothesis tests | Furina ML",
    description: "Compute descriptive statistics, probability distributions, confidence intervals, effect sizes and 14 hypothesis tests on a real dataset version.",
    path: "/app/datascience/statistics",
  });

  useEffect(() => {
    if (!version) { setSchema(null); return; }
    let cancelled = false;
    void dataScience.getVersion(version.id).then(
      (response) => { if (!cancelled) setSchema(response); },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, [version]);

  const columns = useMemo(() => schema?.schema ?? [], [schema]);
  const numericColumns = useMemo(() => columns.filter((column) => column.kind === "numeric"), [columns]);
  const categoricalColumns = useMemo(() => columns.filter((column) => column.kind !== "numeric" && column.kind !== "datetime"), [columns]);

  return (
    <WorkspaceFrame
      title="Statistical workbench"
      description="Run real calculations, report uncertainty and effect sizes, and read the assumptions before drawing a conclusion."
      actions={<Link to="/app/datascience/eda" className="btn btn-secondary">Back to EDA</Link>}
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      <div className="flex flex-wrap gap-1 border-b border-rule mb-6" role="tablist" aria-label="Statistical tools">
        {TABS.map((entry) => (
          <button
            key={entry.id}
            type="button"
            role="tab"
            aria-selected={tab === entry.id}
            onClick={() => setTab(entry.id)}
            className={`min-h-11 px-3 text-small border-b-2 -mb-px ${tab === entry.id ? "border-primary text-ink font-medium" : "border-transparent text-ink-muted hover:text-ink"}`}
          >
            {entry.label}
          </button>
        ))}
      </div>

      {!version && <DsEmpty title="Choose a dataset version">The workbench reads the stored version, so every output can be reproduced. Import a dataset in the Data Explorer first.</DsEmpty>}
      {version && tab === "descriptive" && <Descriptive numericColumns={numericColumns} categoricalColumns={categoricalColumns} versionId={version.id} setBusy={setBusy} setError={setError} />}
      {version && tab === "distributions" && <Distributions versionId={version.id} numericColumns={numericColumns} setBusy={setBusy} setError={setError} />}
      {version && tab === "tests" && <Tests versionId={version.id} numericColumns={numericColumns} categoricalColumns={categoricalColumns} setBusy={setBusy} setError={setError} />}
      {version && tab === "correlation" && <Correlation versionId={version.id} numericColumns={numericColumns} setBusy={setBusy} setError={setError} />}
      {tab === "power" && <Power setBusy={setBusy} setError={setError} />}
      {version && tab === "assumptions" && <Assumptions versionId={version.id} numericColumns={numericColumns} categoricalColumns={categoricalColumns} setBusy={setBusy} setError={setError} />}
      {tab === "multiple" && <MultipleTesting setBusy={setBusy} setError={setError} />}
      {busy && <p className="mt-4 text-small text-ink-muted" role="status">Computing…</p>}
    </WorkspaceFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Descriptive                                                        */
/* ------------------------------------------------------------------ */
function Descriptive({
  versionId,
  numericColumns,
  categoricalColumns,
  setBusy,
  setError,
}: {
  versionId: string;
  numericColumns: { name: string }[];
  categoricalColumns: { name: string }[];
  setBusy: (value: boolean) => void;
  setError: (value: string | null) => void;
}) {
  const [selected, setSelected] = useState<string[]>([]);
  const [output, setOutput] = useState<Record<string, unknown> | null>(null);
  useEffect(() => { setSelected([...numericColumns.slice(0, 4), ...categoricalColumns.slice(0, 2)].map((column) => column.name)); }, [numericColumns, categoricalColumns]);
  const run = async () => {
    setBusy(true); setError(null);
    try {
      const response = await dataScience.descriptive(versionId, selected);
      setOutput(response.output);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };
  const recommendations = (output?.recommendations as string[] | undefined) ?? [];
  const numeric = (output?.numeric as Record<string, unknown>[] | undefined) ?? [];
  const categorical = (output?.categorical as Record<string, unknown>[] | undefined) ?? [];
  const datetime = (output?.datetime as Record<string, unknown>[] | undefined) ?? [];
  return (
    <section>
      <h2 className="panel-title">Descriptive statistics</h2>
      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-2 mb-4 max-h-48 overflow-auto">
        {[...numericColumns, ...categoricalColumns].map((column) => (
          <label key={column.name} className="flex items-center gap-2 text-small">
            <input type="checkbox" checked={selected.includes(column.name)} onChange={(event) => setSelected((current) => event.target.checked ? [...current, column.name] : current.filter((name) => name !== column.name))} className="accent-primary" />
            <span className="font-mono">{column.name}</span>
          </label>
        ))}
      </div>
      <button type="button" className="btn btn-primary" onClick={() => void run()} disabled={!selected.length}>Calculate</button>
      {output && (
        <div className="mt-8 space-y-6">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <Metric label="Rows" value={Number((output.overview as { rows?: number })?.rows ?? 0).toLocaleString()} />
            <Metric label="Selected" value={Number((output.overview as { selected_columns?: number })?.selected_columns ?? 0)} />
            <Metric label="Numeric" value={numeric.length} />
            <Metric label="Categorical" value={categorical.length} />
          </div>
          {numeric.map((entry) => (
            <article key={String(entry.column)} className="border-t border-rule pt-3">
              <h3 className="text-h3 mb-2 font-mono">{String(entry.column)}</h3>
              <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3 text-small">
                {[
                  ["n", entry.count], ["missing", entry.missing], ["mean", entry.mean], ["median", entry.median],
                  ["variance", entry.variance], ["std", entry.std], ["min", entry.min], ["q1", entry.q1],
                  ["q3", entry.q3], ["max", entry.max], ["IQR", entry.iqr], ["skewness", entry.skewness],
                  ["kurtosis", entry.kurtosis], ["CV", entry.cv], ["zeros", entry.zeros], ["negative", entry.negative],
                ].map(([label, value]) => (
                  <div key={String(label)}><p className="field-label">{String(label)}</p><p className="tabular">{typeof value === "number" ? fmt(value) : "—"}</p></div>
                ))}
              </div>
              <details className="mt-2"><summary className="cursor-pointer text-caption">Percentiles</summary><p className="text-caption mt-1">{Object.entries((entry.percentiles as Record<string, number>) ?? {}).map(([key, value]) => `${key}%: ${fmt(value)}`).join(" · ")}</p></details>
            </article>
          ))}
          {categorical.map((entry) => (
            <article key={String(entry.column)} className="border-t border-rule pt-3">
              <h3 className="text-h3 mb-1 font-mono">{String(entry.column)}</h3>
              <p className="text-small text-ink-muted mb-2">n {String(entry.count)} · missing {String(entry.missing)} · distinct {String(entry.unique)} · mode {String(entry.mode ?? "—")} ({String(entry.mode_count ?? 0)})</p>
              <ul className="text-small space-y-1">{(entry.top_values as { value: string; count: number }[] | undefined)?.slice(0, 10).map((value) => <li key={value.value} className="flex justify-between gap-3"><span className="font-mono">{value.value || "(empty)"}</span><span className="tabular text-ink-muted">{value.count.toLocaleString()}</span></li>)}</ul>
            </article>
          ))}
          {datetime.length > 0 && <JsonBlock value={datetime} label="Date and time summaries" />}
          {recommendations.length > 0 && <ul className="text-small list-disc pl-5 space-y-1">{recommendations.map((item) => <li key={item}>{item}</li>)}</ul>}
          <p className="text-caption text-ink-muted">{((output.notes as string[] | undefined) ?? []).join(" ")}</p>
        </div>
      )}
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Distributions                                                      */
/* ------------------------------------------------------------------ */
function Distributions({
  versionId,
  numericColumns,
  setBusy,
  setError,
}: {
  versionId: string;
  numericColumns: { name: string }[];
  setBusy: (value: boolean) => void;
  setError: (value: string | null) => void;
}) {
  const [catalogue, setCatalogue] = useState<DsDistributionInfo[]>([]);
  const [name, setName] = useState("normal");
  const [parameters, setParameters] = useState<Record<string, number>>({ loc: 0, scale: 1 });
  const [action, setAction] = useState("plot");
  const [points, setPoints] = useState("0, 1");
  const [lower, setLower] = useState("0.025");
  const [upper, setUpper] = useState("0.975");
  const [sampleSize, setSampleSize] = useState(1000);
  const [seed, setSeed] = useState(42);
  const [fitColumn, setFitColumn] = useState("");
  const [output, setOutput] = useState<DsDistributionOutput | null>(null);

  useEffect(() => {
    void dataScience.listDistributions().then((response) => setCatalogue(response.results), (caught: unknown) => setError(detail(caught)));
  }, [setError]);

  const info = catalogue.find((entry) => entry.name === name);
  useEffect(() => {
    if (info) setParameters({ ...info.parameters });
  }, [info]);

  const run = async () => {
    setBusy(true); setError(null);
    try {
      const parsedPoints = points.split(",").map((value) => Number(value.trim())).filter((value) => Number.isFinite(value));
      const payload: Parameters<typeof dataScience.evaluateDistribution>[0] = {
        distribution: name,
        action,
        parameters,
        sample_size: sampleSize,
        seed,
      };
      if (action === "pdf" || action === "pmf" || action === "cdf" || action === "sf" || action === "ppf") payload.points = parsedPoints;
      if (action === "interval") payload.probability = { lower: Number(lower), upper: Number(upper) };
      if (action === "fit" || action === "goodness_of_fit") {
        if (!fitColumn) throw new Error("Choose a numeric column to fit or test.");
        payload.version = versionId;
        payload.parameters = { ...parameters, column: fitColumn } as unknown as Record<string, number>;
      }
      const response = await dataScience.evaluateDistribution(payload);
      setOutput(response.output);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const plotChart: DsChartOutput | null = output?.plot
    ? {
        chart_type: "line",
        title: `${output.label} — ${output.density_label} and cumulative probability`,
        configuration: {},
        data: {
          x_label: "x",
          y_label: "probability",
          categories: output.plot.x.map((value) => fmt(value, 2)),
          series: [
            { name: output.density_label, points: output.plot.x.map((value, index) => ({ x: fmt(value, 2), y: output.plot?.density[index] ?? null })) },
            { name: "cumulative probability", points: output.plot.x.map((value, index) => ({ x: fmt(value, 2), y: output.plot?.cdf[index] ?? null })) },
          ],
        },
        notes: [`Parameters: ${JSON.stringify(output.parameters)}`],
      }
    : null;

  return (
    <section>
      <h2 className="panel-title">Probability distributions</h2>
      <div className="grid lg:grid-cols-[1.2fr_1fr] gap-8">
        <div className="space-y-3">
          <label className="block"><span className="field-label mb-1 block">Distribution</span>
            <select value={name} onChange={(event) => setName(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">
              {catalogue.map((entry) => <option key={entry.name} value={entry.name}>{entry.label}{entry.discrete ? " (discrete)" : ""}</option>)}
            </select>
          </label>
          {info && <div className="grid sm:grid-cols-2 gap-3">
            {Object.entries(info.parameters).map(([key]) => (
              <label key={key} className="block"><span className="field-label mb-1 block">{key}</span>
                <input type="number" step="any" value={parameters[key] ?? 0} onChange={(event) => setParameters((current) => ({ ...current, [key]: Number(event.target.value) }))} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" />
                <span className="text-caption text-ink-muted">{info.parameter_descriptions[key]}</span>
              </label>
            ))}
          </div>}
          <label className="block"><span className="field-label mb-1 block">Action</span>
            <select value={action} onChange={(event) => setAction(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">
              {["plot", "pdf", "pmf", "cdf", "sf", "ppf", "interval", "sample", "fit", "goodness_of_fit"].map((entry) => <option key={entry} value={entry}>{entry.replace(/_/g, " ")}</option>)}
            </select>
          </label>
          {["pdf", "pmf", "cdf", "sf", "ppf"].includes(action) && <label className="block"><span className="field-label mb-1 block">Points (comma separated)</span><input value={points} onChange={(event) => setPoints(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label>}
          {action === "interval" && <div className="grid grid-cols-2 gap-3"><label className="block"><span className="field-label mb-1 block">Lower probability</span><input value={lower} onChange={(event) => setLower(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label><label className="block"><span className="field-label mb-1 block">Upper probability</span><input value={upper} onChange={(event) => setUpper(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label></div>}
          {action === "sample" && <div className="grid grid-cols-2 gap-3"><label className="block"><span className="field-label mb-1 block">Sample size</span><input type="number" value={sampleSize} onChange={(event) => setSampleSize(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label><label className="block"><span className="field-label mb-1 block">Seed</span><input type="number" value={seed} onChange={(event) => setSeed(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label></div>}
          {(action === "fit" || action === "goodness_of_fit") && <label className="block"><span className="field-label mb-1 block">Observed column</span><select value={fitColumn} onChange={(event) => setFitColumn(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">Choose a numeric column</option>{numericColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>}
          <button type="button" className="btn btn-primary" onClick={() => void run()}>Evaluate</button>
        </div>
        <div>
          {output && <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3">
              <Metric label="Mean" value={fmt(output.summary?.mean)} />
              <Metric label="Std" value={fmt(output.summary?.std)} />
            </div>
            {plotChart && <ChartCanvas height={300} chart={plotChart} />}
            {output.values && <p className="text-small font-mono">Values: {output.values.map((value) => fmt(value)).join(", ")}</p>}
            {output.interval && <p className="text-small">Central interval: {fmt(output.interval.lower)} to {fmt(output.interval.upper)} (probability {output.interval.probability_between}).</p>}
            {output.sample && <p className="text-small">Sample n={output.sample.size}, mean {fmt(output.sample.mean)}, std {fmt(output.sample.std)}. Seed {output.sample.seed ?? "not set"}.</p>}
            {output.fit && <p className="text-small font-mono">Fitted: {JSON.stringify(output.fit.parameters)} (n={output.fit.sample_size})</p>}
            {output.goodness_of_fit && <div className="text-small"><p>Statistic {fmt(output.goodness_of_fit.statistic)}, p {fmt(output.goodness_of_fit.p_value)}.</p><p className="text-ink-muted">{output.goodness_of_fit.interpretation}</p></div>}
            <JsonBlock value={output} label="Full distribution result" />
          </div>}
          {!output && <p className="text-small text-ink-muted">Choose a distribution and action. Parameters use SciPy's definitions: `loc` shifts the support and `scale` stretches it.</p>}
        </div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Hypothesis tests                                                   */
/* ------------------------------------------------------------------ */
function Tests({
  versionId,
  numericColumns,
  categoricalColumns,
  setBusy,
  setError,
}: {
  versionId: string;
  numericColumns: { name: string }[];
  categoricalColumns: { name: string }[];
  setBusy: (value: boolean) => void;
  setError: (value: string | null) => void;
}) {
  const [catalogue, setCatalogue] = useState<DsTestCatalogueEntry[]>([]);
  const [testType, setTestType] = useState("welch_t");
  const [valueColumn, setValueColumn] = useState("");
  const [groupColumn, setGroupColumn] = useState("");
  const [groupA, setGroupA] = useState("");
  const [groupB, setGroupB] = useState("");
  const [columnA, setColumnA] = useState("");
  const [columnB, setColumnB] = useState("");
  const [manovaColumns, setManovaColumns] = useState<string[]>([]);
  const [popmean, setPopmean] = useState("0");
  const [alternative, setAlternative] = useState("two-sided");
  const [alpha, setAlpha] = useState("0.05");
  const [zKind, setZKind] = useState("one_mean");
  const [successes, setSuccesses] = useState("60");
  const [trials, setTrials] = useState("100");
  const [successesB, setSuccessesB] = useState("40");
  const [trialsB, setTrialsB] = useState("100");
  const [p0, setP0] = useState("0.5");
  const [statisticName, setStatisticName] = useState("mean");
  const [resamples, setResamples] = useState("2000");
  const [seed, setSeed] = useState("42");
  const [output, setOutput] = useState<DsTestOutput | null>(null);

  useEffect(() => {
    void dataScience.listTests().then((response) => setCatalogue(response.results), (caught: unknown) => setError(detail(caught)));
  }, [setError]);

  useEffect(() => {
    setValueColumn(numericColumns[0]?.name ?? "");
    setColumnA(numericColumns[0]?.name ?? "");
    setColumnB(numericColumns[1]?.name ?? numericColumns[0]?.name ?? "");
    setGroupColumn(categoricalColumns[0]?.name ?? "");
    setGroupA("");
    setGroupB("");
    setManovaColumns([]);
  }, [numericColumns, categoricalColumns]);

  useEffect(() => {
    if (testType === "chi_square") {
      setColumnA(categoricalColumns[0]?.name ?? "");
      setColumnB(categoricalColumns[1]?.name ?? categoricalColumns[0]?.name ?? "");
    }
  }, [categoricalColumns, testType]);

  const selectedTest = catalogue.find((entry) => entry.name === testType);

  const buildParameters = (): Record<string, unknown> => {
    const common = { alternative, alpha: Number(alpha) };
    if (GROUP_TESTS.has(testType)) return { ...common, value_column: valueColumn, group_column: groupColumn, ...(groupA ? { group_a: groupA } : {}), ...(groupB ? { group_b: groupB } : {}) };
    if (PAIRED_TESTS.has(testType)) return { ...common, column_a: columnA, column_b: columnB };
    if (testType === "one_sample_t") return { ...common, column: valueColumn, popmean: Number(popmean) };
    if (testType === "shapiro") return { ...common, column: valueColumn, alpha: Number(alpha) };
    if (testType === "chi_square") return { ...common, column_a: columnA, column_b: columnB };
    if (testType === "manova") return { ...common, value_columns: manovaColumns, group_column: groupColumn };
    if (testType === "z_test") return {
      ...common,
      kind: zKind,
      ...(zKind === "one_mean" ? { column: valueColumn, popmean: Number(popmean) } : {}),
      ...(zKind === "two_means" ? { value_column: valueColumn, group_column: groupColumn } : {}),
      ...(zKind === "one_proportion" ? { successes: Number(successes), trials: Number(trials), p0: Number(p0) } : {}),
      ...(zKind === "two_proportions" ? { successes_a: Number(successes), trials_a: Number(trials), successes_b: Number(successesB), trials_b: Number(trialsB) } : {}),
    };
    if (testType === "bootstrap_ci") return { ...common, statistic: statisticName, ...(statisticName.startsWith("difference") ? { value_column: valueColumn, group_column: groupColumn } : { column: valueColumn }), n_resamples: Number(resamples), seed: Number(seed) };
    if (testType === "permutation") return { ...common, statistic: statisticName === "median" ? "difference_median" : "difference_mean", value_column: valueColumn, group_column: groupColumn, n_permutations: Number(resamples), seed: Number(seed) };
    return { ...common, column: valueColumn };
  };

  const run = async () => {
    setBusy(true); setError(null);
    try {
      const response = await dataScience.runTest(versionId, testType, buildParameters());
      setOutput(response.output);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  return (
    <section>
      <h2 className="panel-title">Hypothesis tests</h2>
      <div className="grid lg:grid-cols-[1fr_1.4fr] gap-8">
        <div className="space-y-3">
          <label className="block"><span className="field-label mb-1 block">Test</span>
            <select value={testType} onChange={(event) => setTestType(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">
              {catalogue.map((entry) => <option key={entry.name} value={entry.name}>{entry.label}</option>)}
            </select>
          </label>
          {selectedTest && <div className="border-l-2 border-rule-strong pl-3 text-small"><p>{selectedTest.purpose}</p><p className="text-caption text-ink-muted mt-1">{selectedTest.design} · {selectedTest.parametric ? "parametric" : "non-parametric"}</p><ul className="list-disc pl-4 text-caption text-ink-muted mt-1">{selectedTest.assumptions.map((item) => <li key={item}>{item}</li>)}</ul></div>}
          {GROUP_TESTS.has(testType) && <>
            <label className="block"><span className="field-label mb-1 block">Value column</span><select value={valueColumn} onChange={(event) => setValueColumn(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{numericColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>
            <label className="block"><span className="field-label mb-1 block">Group column</span><select value={groupColumn} onChange={(event) => setGroupColumn(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{categoricalColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>
            <div className="grid grid-cols-2 gap-3"><label className="block"><span className="field-label mb-1 block">Group A (optional)</span><input value={groupA} onChange={(event) => setGroupA(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label><label className="block"><span className="field-label mb-1 block">Group B (optional)</span><input value={groupB} onChange={(event) => setGroupB(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label></div>
          </>}
          {PAIRED_TESTS.has(testType) && <div className="grid grid-cols-2 gap-3"><label className="block"><span className="field-label mb-1 block">Column A</span><select value={columnA} onChange={(event) => setColumnA(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{numericColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label><label className="block"><span className="field-label mb-1 block">Column B</span><select value={columnB} onChange={(event) => setColumnB(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{numericColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label></div>}
          {(testType === "one_sample_t" || testType === "z_test") && <label className="block"><span className="field-label mb-1 block">Reference mean</span><input value={popmean} onChange={(event) => setPopmean(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label>}
          {testType === "z_test" && <>
            <label className="block"><span className="field-label mb-1 block">Z-test kind</span><select value={zKind} onChange={(event) => setZKind(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["one_mean", "two_means", "one_proportion", "two_proportions"].map((kind) => <option key={kind} value={kind}>{kind.replace(/_/g, " ")}</option>)}</select></label>
            {zKind.includes("proportion") && <div className="grid grid-cols-3 gap-2"><label className="block"><span className="field-label mb-1 block">Successes A</span><input value={successes} onChange={(event) => setSuccesses(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label><label className="block"><span className="field-label mb-1 block">Trials A</span><input value={trials} onChange={(event) => setTrials(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label>{zKind === "one_proportion" ? <label className="block"><span className="field-label mb-1 block">p0</span><input value={p0} onChange={(event) => setP0(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label> : <><label className="block"><span className="field-label mb-1 block">Successes B</span><input value={successesB} onChange={(event) => setSuccessesB(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label><label className="block"><span className="field-label mb-1 block">Trials B</span><input value={trialsB} onChange={(event) => setTrialsB(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label></>}</div>}
          </>}
          {testType === "chi_square" && <div className="grid grid-cols-2 gap-3"><label className="block"><span className="field-label mb-1 block">Column A</span><select value={columnA} onChange={(event) => setColumnA(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{categoricalColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label><label className="block"><span className="field-label mb-1 block">Column B</span><select value={columnB} onChange={(event) => setColumnB(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{categoricalColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label></div>}
          {testType === "manova" && <div><span className="field-label mb-1 block">Outcome columns</span><div className="max-h-36 overflow-auto border border-rule bg-paper-raised p-2">{numericColumns.map((column) => <label key={column.name} className="flex items-center gap-2 text-small"><input type="checkbox" checked={manovaColumns.includes(column.name)} onChange={(event) => setManovaColumns((current) => event.target.checked ? [...current, column.name] : current.filter((name) => name !== column.name))} className="accent-primary" />{column.name}</label>)}</div></div>}
          {(testType === "bootstrap_ci" || testType === "permutation") && <div className="grid grid-cols-2 gap-3"><label className="block"><span className="field-label mb-1 block">Resamples</span><input value={resamples} onChange={(event) => setResamples(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label><label className="block"><span className="field-label mb-1 block">Seed</span><input value={seed} onChange={(event) => setSeed(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label>{testType === "bootstrap_ci" && <label className="block col-span-2"><span className="field-label mb-1 block">Statistic</span><select value={statisticName} onChange={(event) => setStatisticName(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["mean", "median", "difference_mean", "difference_median"].map((entry) => <option key={entry} value={entry}>{entry}</option>)}</select></label>}</div>}
          <div className="grid grid-cols-2 gap-3">
            <label className="block"><span className="field-label mb-1 block">Alternative</span><select value={alternative} onChange={(event) => setAlternative(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["two-sided", "less", "greater"].map((entry) => <option key={entry}>{entry}</option>)}</select></label>
            <label className="block"><span className="field-label mb-1 block">Alpha</span><input value={alpha} onChange={(event) => setAlpha(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label>
          </div>
          <button type="button" className="btn btn-primary" onClick={() => void run()}>Run test</button>
        </div>
        <div>
          {!output && <p className="text-small text-ink-muted">Choose a test by the design of the study, not by the result you hope to see. The result will include hypotheses, assumptions, sample size, statistic, degrees of freedom, p-value, interval and effect size where they apply.</p>}
          {output && <TestResult output={output} />}
        </div>
      </div>
    </section>
  );
}

function TestResult({ output }: { output: DsTestOutput }) {
  return (
    <article className="space-y-4">
      <header>
        <h3 className="text-h3">{output.test_label}</h3>
        <p className="text-small text-ink-muted">Alpha {output.alpha}</p>
      </header>
      <div className="grid sm:grid-cols-2 gap-3">
        <div className="border-t border-rule pt-2"><p className="field-label">Null hypothesis</p><p className="text-small">{output.hypotheses.null}</p></div>
        <div className="border-t border-rule pt-2"><p className="field-label">Alternative ({output.hypotheses.alternative_type})</p><p className="text-small">{output.hypotheses.alternative}</p></div>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <Metric label="Statistic" value={fmt(typeof output.result.statistic === "number" ? output.result.statistic : null)} />
        <Metric label="p-value" value={fmt(typeof output.result.p_value === "number" ? output.result.p_value : null)} />
        {output.result.df !== undefined && <Metric label="df" value={String(output.result.df)} />}
        {output.effect_size && <Metric label={output.effect_size.name} value={fmt(output.effect_size.value)} hint={output.effect_size.magnitude ?? undefined} />}
      </div>
      {output.confidence_interval && <p className="text-small"><span className="field-label">Confidence interval</span> {pct(output.confidence_interval.level)} for {output.confidence_interval.of}: {fmt(output.confidence_interval.lower)} to {fmt(output.confidence_interval.upper)}.</p>}
      <div className="text-small border-l-2 border-primary pl-3"><p>{output.interpretation}</p></div>
      {output.effect_size && <p className="text-caption text-ink-muted">{output.effect_size.detail}</p>}
      {output.warnings.length > 0 && <div className="space-y-1">{output.warnings.map((warning) => <DsNotice key={warning} tone="warning">{warning}</DsNotice>)}</div>}
      <details className="text-small"><summary className="cursor-pointer">Assumptions and sample</summary><ul className="list-disc pl-5 mt-2 space-y-1">{output.assumptions.map((item) => <li key={item}>{item}</li>)}</ul><JsonBlock value={{ sample: output.sample, result: output.result }} label="Sample and statistic detail" /></details>
      <p className="text-caption text-ink-muted">{output.notes.join(" ")}</p>
    </article>
  );
}

/* ------------------------------------------------------------------ */
/* Correlation                                                        */
/* ------------------------------------------------------------------ */
function Correlation({
  versionId,
  numericColumns,
  setBusy,
  setError,
}: {
  versionId: string;
  numericColumns: { name: string }[];
  setBusy: (value: boolean) => void;
  setError: (value: string | null) => void;
}) {
  const [selected, setSelected] = useState<string[]>([]);
  const [method, setMethod] = useState("pearson");
  const [correction, setCorrection] = useState("holm");
  const [output, setOutput] = useState<DsCorrelationOutput | null>(null);
  useEffect(() => { setSelected(numericColumns.map((column) => column.name).slice(0, 8)); }, [numericColumns]);
  const run = async () => {
    setBusy(true); setError(null);
    try {
      const response = await dataScience.correlations(versionId, { columns: selected, method, correction });
      setOutput(response.output);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };
  const chart: DsChartOutput | null = output ? {
    chart_type: "heatmap",
    title: `${method} correlation`,
    configuration: { method },
    data: { x_labels: output.columns, y_labels: output.columns, values: output.matrix, min: -1, max: 1 },
    notes: output.caveats,
  } : null;
  return (
    <section>
      <h2 className="panel-title">Correlation analysis</h2>
      <div className="grid sm:grid-cols-2 gap-2 mb-3 max-h-52 overflow-auto">
        {numericColumns.map((column) => <label key={column.name} className="flex items-center gap-2 text-small"><input type="checkbox" checked={selected.includes(column.name)} onChange={(event) => setSelected((current) => event.target.checked ? [...current, column.name] : current.filter((name) => name !== column.name))} className="accent-primary" /><span className="font-mono">{column.name}</span></label>)}
      </div>
      <div className="flex flex-wrap gap-2 mb-4">
        <select value={method} onChange={(event) => setMethod(event.target.value)} className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["pearson", "spearman", "kendall"].map((entry) => <option key={entry}>{entry}</option>)}</select>
        <select value={correction} onChange={(event) => setCorrection(event.target.value)} className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["holm", "bonferroni", "fdr_bh", "none"].map((entry) => <option key={entry}>{entry}</option>)}</select>
        <button type="button" className="btn btn-primary" onClick={() => void run()} disabled={selected.length < 2}>Calculate</button>
      </div>
      {output && chart && <div className="space-y-4">
        <ChartCanvas height={460} chart={chart} />
        <div className="overflow-auto"><table className="w-full text-small"><thead><tr className="border-b border-rule"><th className="text-left py-1">Pair</th><th className="text-right py-1">r</th><th className="text-right py-1">p</th><th className="text-right py-1">n</th><th className="text-right py-1">adjusted p</th></tr></thead><tbody>{output.pairs.map((pair) => <tr key={`${pair.x}-${pair.y}`} className="border-b border-rule"><td className="py-1 font-mono">{pair.x} × {pair.y}</td><td className="py-1 text-right tabular">{fmt(pair.coefficient, 3)}</td><td className="py-1 text-right tabular">{fmt(pair.p_value)}</td><td className="py-1 text-right tabular">{pair.n}</td><td className="py-1 text-right tabular">{fmt(pair.adjusted_p_value)}</td></tr>)}</tbody></table></div>
        <p className="text-caption text-ink-muted">{output.caveats.join(" ")}</p>
      </div>}
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Power                                                              */
/* ------------------------------------------------------------------ */
function Power({ setBusy, setError }: { setBusy: (value: boolean) => void; setError: (value: string | null) => void }) {
  const [design, setDesign] = useState("two_sample_t");
  const [target, setTarget] = useState("power");
  const [effectSize, setEffectSize] = useState("0.5");
  const [power, setPower] = useState("0.8");
  const [n, setN] = useState("64");
  const [alpha, setAlpha] = useState("0.05");
  const [p1, setP1] = useState("0.5");
  const [p2, setP2] = useState("0.6");
  const [output, setOutput] = useState<DsPowerOutput | null>(null);
  const run = async () => {
    setBusy(true); setError(null);
    try {
      const response = await dataScience.power({ design, target, effect_size: Number(effectSize), power: Number(power), n: Number(n), alpha: Number(alpha), ...(design === "two_proportion" ? { p1: Number(p1), p2: Number(p2) } : {}) });
      setOutput(response.output);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };
  return (
    <section className="grid lg:grid-cols-[1fr_1fr] gap-8">
      <div className="space-y-3">
        <h2 className="panel-title">Power & sample size</h2>
        <label className="block"><span className="field-label mb-1 block">Design</span><select value={design} onChange={(event) => setDesign(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["two_sample_t", "one_sample_t", "paired_t", "two_proportion"].map((entry) => <option key={entry}>{entry}</option>)}</select></label>
        <label className="block"><span className="field-label mb-1 block">Find</span><select value={target} onChange={(event) => setTarget(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="power">Power at a given n</option><option value="sample_size">Sample size for target power</option></select></label>
        <label className="block"><span className="field-label mb-1 block">Effect size</span><input value={effectSize} onChange={(event) => setEffectSize(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /><span className="text-caption text-ink-muted">For t-tests this is Cohen's d; justify it from prior evidence or the smallest effect that matters.</span></label>
        <div className="grid grid-cols-3 gap-2"><label className="block"><span className="field-label mb-1 block">Alpha</span><input value={alpha} onChange={(event) => setAlpha(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label><label className="block"><span className="field-label mb-1 block">Target power</span><input value={power} onChange={(event) => setPower(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label><label className="block"><span className="field-label mb-1 block">n</span><input value={n} onChange={(event) => setN(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label></div>
        {design === "two_proportion" && <div className="grid grid-cols-2 gap-2"><label className="block"><span className="field-label mb-1 block">p1</span><input value={p1} onChange={(event) => setP1(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label><label className="block"><span className="field-label mb-1 block">p2</span><input value={p2} onChange={(event) => setP2(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label></div>}
        <button type="button" className="btn btn-primary" onClick={() => void run()}>Calculate</button>
      </div>
      <div>{output && <div className="space-y-3"><div className="grid grid-cols-2 gap-3"><Metric label={output.n_per_group !== undefined ? "n per group" : "n"} value={output.n_per_group ?? output.n ?? "—"} /><Metric label="Power" value={fmt(output.power ?? output.achieved_power)} /></div><p className="text-small">Method: {output.method} · alpha {output.alpha}</p><ul className="list-disc pl-5 text-small space-y-1">{output.notes.map((note) => <li key={note}>{note}</li>)}</ul></div>}</div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Assumptions                                                        */
/* ------------------------------------------------------------------ */
function Assumptions({
  versionId,
  numericColumns,
  categoricalColumns,
  setBusy,
  setError,
}: {
  versionId: string;
  numericColumns: { name: string }[];
  categoricalColumns: { name: string }[];
  setBusy: (value: boolean) => void;
  setError: (value: string | null) => void;
}) {
  const [column, setColumn] = useState("");
  const [groupColumn, setGroupColumn] = useState("");
  const [output, setOutput] = useState<{ checks: DsAssumptionCheck[]; notes: string[] } | null>(null);
  useEffect(() => { setColumn(numericColumns[0]?.name ?? ""); }, [numericColumns]);
  const run = async () => {
    setBusy(true); setError(null);
    try {
      const response = await dataScience.assumptions(versionId, { column, group_column: groupColumn || undefined, value_column: column });
      setOutput(response.output);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };
  return (
    <section>
      <h2 className="panel-title">Assumption diagnostics</h2>
      <div className="flex flex-wrap gap-2 items-end mb-4">
        <label className="block"><span className="field-label mb-1 block">Value column</span><select value={column} onChange={(event) => setColumn(event.target.value)} className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{numericColumns.map((entry) => <option key={entry.name} value={entry.name}>{entry.name}</option>)}</select></label>
        <label className="block"><span className="field-label mb-1 block">Group column (optional)</span><select value={groupColumn} onChange={(event) => setGroupColumn(event.target.value)} className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">None</option>{categoricalColumns.map((entry) => <option key={entry.name} value={entry.name}>{entry.name}</option>)}</select></label>
        <button type="button" className="btn btn-primary" onClick={() => void run()}>Check assumptions</button>
      </div>
      {output && <div className="space-y-2">{output.checks.map((check, index) => <div key={index} className="border-l-2 border-rule-strong pl-3 text-small"><span className="field-label mr-2">{check.check}</span>{check.group && <span className="mr-2">{check.group}</span>}<span>{check.message}</span>{check.p_value !== undefined && <span className="ml-2 text-ink-muted">p {fmt(check.p_value)}</span>}{check.n !== undefined && <span className="ml-2 text-ink-muted">n {check.n}</span>}</div>)}<p className="text-caption text-ink-muted mt-2">{output.notes.join(" ")}</p></div>}
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Multiple testing                                                   */
/* ------------------------------------------------------------------ */
function MultipleTesting({ setBusy, setError }: { setBusy: (value: boolean) => void; setError: (value: string | null) => void }) {
  const [values, setValues] = useState("0.01, 0.04, 0.03");
  const [method, setMethod] = useState("holm");
  const [output, setOutput] = useState<{ p_value: number; adjusted: number; method: string; note: string }[] | null>(null);
  const parsed = useMemo(() => values.split(/[\s,]+/).map(Number).filter((value) => Number.isFinite(value)), [values]);
  const run = async () => {
    setBusy(true); setError(null);
    try {
      const response = await dataScience.multipleTesting(parsed, method);
      setOutput(response.results);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };
  return (
    <section className="grid lg:grid-cols-2 gap-8">
      <div>
        <h2 className="panel-title">Multiple-testing correction</h2>
        <label className="block mb-3"><span className="field-label mb-1 block">p-values</span><textarea value={values} onChange={(event) => setValues(event.target.value)} rows={4} className="w-full border border-rule-strong bg-paper-raised p-2 font-mono text-small" /></label>
        <select value={method} onChange={(event) => setMethod(event.target.value)} className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small mb-3">{["holm", "bonferroni", "fdr_bh"].map((entry) => <option key={entry}>{entry}</option>)}</select>
        <button type="button" className="btn btn-primary" onClick={() => void run()} disabled={!parsed.length}>Adjust</button>
      </div>
      <div>{output && <table className="w-full text-small"><thead><tr className="border-b border-rule"><th className="text-left py-1">p</th><th className="text-right py-1">adjusted</th><th className="text-left py-1">method</th></tr></thead><tbody>{output.map((entry, index) => <tr key={index} className="border-b border-rule"><td className="py-1 tabular">{entry.p_value}</td><td className="py-1 text-right tabular">{entry.adjusted}</td><td className="py-1">{entry.method}</td></tr>)}</tbody></table>}</div>
    </section>
  );
}