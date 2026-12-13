import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";

import ChartCanvas from "../../components/dataScience/ChartCanvas";
import WorkspaceFrame, {
  DsEmpty,
  DsLoading,
  DsNotice,
  Metric,
} from "../../components/dataScience/WorkspaceFrame";
import { useDataScience } from "../../context/dataScienceContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsChartOutput, DsCorrelationOutput, DsEdaOutput, DsVersion } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The request failed.");
}

interface Univariate {
  column: string;
  kind: string;
  count: number;
  missing: number;
  summary: Record<string, number | string | null>;
  histogram?: { counts: number[]; edges: number[] };
  box?: { min: number; q1: number; median: number; q3: number; max: number; whisker_low: number; whisker_high: number; outliers: number[] };
  frequency?: { value: string; count: number }[];
  series?: { period: string; count: number }[];
}

function correlationChart(output: DsCorrelationOutput): DsChartOutput {
  return {
    chart_type: "heatmap",
    title: `${output.method} correlation matrix`,
    configuration: { method: output.method },
    data: {
      mode: "correlation",
      x_labels: output.columns,
      y_labels: output.columns,
      values: output.matrix,
      min: -1,
      max: 1,
    },
    notes: output.caveats,
  };
}

export default function EDAWorkspace() {
  const { project, version } = useDataScience();
  const [schema, setSchema] = useState<DsVersion | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const [groupColumn, setGroupColumn] = useState("");
  const [output, setOutput] = useState<DsEdaOutput | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  usePageSeo({
    title: "EDA workspace — distributions, relationships, anomalies | Furina ML",
    description: "Run exploratory data analysis on an immutable dataset version: univariate summaries, correlations, PCA, anomalies and an automatic report.",
    path: "/app/datascience/eda",
  });

  useEffect(() => {
    if (!version) {
      setSchema(null);
      setSelected([]);
      setOutput(null);
      return;
    }
    let cancelled = false;
    void dataScience.getVersion(version.id).then(
      (response) => {
        if (cancelled) return;
        setSchema(response);
        setSelected(response.schema.filter((column) => column.kind !== "text").slice(0, 12).map((column) => column.name));
        setGroupColumn("");
        setOutput(null);
      },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, [version]);

  const columns = schema?.schema ?? [];
  const univariate = (output?.univariate ?? []) as unknown as Univariate[];
  const numericItems = univariate.filter((item) => item.kind === "numeric" && item.histogram);
  const categoricalItems = univariate.filter((item) => item.kind !== "numeric");
  const pca = output?.multivariate?.pca as
    | { points: { pc1: number; pc2: number; group: string | null }[]; explained_variance_ratio: number[]; clusters?: number[] | null }
    | null
    | undefined;
  const groupComparisons = (output?.bivariate.group_comparisons ?? []) as unknown as {
    value: string;
    group: string;
    groups: { group: string; n: number; mean: number; median: number; q1: number; q3: number; min: number; max: number }[];
  }[];
  const crosstabs = (output?.bivariate.crosstabs ?? []) as unknown as {
    a: string;
    b: string;
    index: string[];
    columns: string[];
    values: number[][];
  }[];

  const pcaChart = useMemo<DsChartOutput | null>(() => {
    if (!pca || !pca.points.length) return null;
    return {
      chart_type: "scatter",
      title: "PCA projection (standardized numeric columns)",
      configuration: {},
      data: {
        x_label: `PC1 (${((pca.explained_variance_ratio[0] ?? 0) * 100).toFixed(1)}%)`,
        y_label: `PC2 (${((pca.explained_variance_ratio[1] ?? 0) * 100).toFixed(1)}%)`,
        points: pca.points.map((point, index) => ({
          x: point.pc1,
          y: point.pc2,
          group: point.group ?? (pca.clusters ? `cluster ${pca.clusters[index]}` : null),
        })),
      },
      notes: ["A projection preserves some distances, not all of them; clusters in the plot are candidates for investigation."],
    };
  }, [pca]);

  const run = async () => {
    if (!version) return;
    setLoading(true);
    setError(null);
    try {
      const response = await dataScience.runEda(version.id, selected, groupColumn || undefined);
      setOutput(response.output);
    } catch (caught) {
      setError(detail(caught));
    } finally {
      setLoading(false);
    }
  };

  return (
    <WorkspaceFrame
      title="Exploratory data analysis"
      description="Describe the data before testing it. The automatic report separates observations from hypotheses and never treats correlation as causation."
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {!version && <DsEmpty title="Choose a dataset version">Every EDA run is tied to immutable bytes. Open the Data Explorer to import a file or select a version above.</DsEmpty>}
      {version && (
        <>
          <section className="grid lg:grid-cols-[1.4fr_1fr] gap-8 mb-8">
            <div>
              <h2 className="panel-title">Columns to include</h2>
              <div className="grid sm:grid-cols-2 gap-x-4 gap-y-1 max-h-64 overflow-auto border border-rule bg-paper-raised p-3">
                {columns.map((column) => (
                  <label key={column.name} className="flex items-center gap-2 text-small">
                    <input
                      type="checkbox"
                      checked={selected.includes(column.name)}
                      onChange={(event) => setSelected((current) => event.target.checked ? [...current, column.name] : current.filter((name) => name !== column.name))}
                      className="accent-primary"
                    />
                    <span className="font-mono">{column.name}</span>
                    <span className="text-caption text-ink-muted">{column.kind}</span>
                  </label>
                ))}
              </div>
              <p className="text-caption text-ink-muted mt-2">Profiles already computed every column; the selection limits the charts and summaries drawn here.</p>
            </div>
            <div className="space-y-3">
              <label className="block">
                <span className="field-label mb-1 block">Colour/group column</span>
                <select value={groupColumn} onChange={(event) => setGroupColumn(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">
                  <option value="">None</option>
                  {columns.filter((column) => column.kind !== "numeric").map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}
                </select>
              </label>
              <button type="button" className="btn btn-primary" onClick={() => void run()} disabled={loading || selected.length === 0}>
                {loading ? "Running EDA…" : "Run exploratory analysis"}
              </button>
              <p className="text-caption text-ink-muted">Charts use a reproducible sample when a scatter plot has more than 2,000 points. Summary statistics use every row of the stored version.</p>
            </div>
          </section>

          {loading && <DsLoading label="Computing summaries, correlations and projections…" />}
          {output && (
            <div className="space-y-10">
              <section>
                <h2 className="panel-title">Observation and hypothesis report</h2>
                <div className="grid lg:grid-cols-2 gap-6">
                  <div>
                    <h3 className="text-h3 mb-2">Observations</h3>
                    <ul className="space-y-2 text-small">
                      {output.report.observations.map((item, index) => (
                        <li key={index} className="border-l-2 border-primary pl-3">
                          <p>{item.text}</p>
                          <p className="text-caption text-ink-muted">Evidence: {item.evidence}</p>
                        </li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <h3 className="text-h3 mb-2">Hypotheses to investigate</h3>
                    {output.report.hypotheses.length === 0 ? <p className="text-small text-ink-muted">No additional hypotheses were generated.</p> : (
                      <ul className="space-y-2 text-small">
                        {output.report.hypotheses.map((item, index) => (
                          <li key={index} className="border-l-2 border-state-warn pl-3">
                            <p>{item.text}</p>
                            <p className="text-caption text-ink-muted">{item.status}</p>
                          </li>
                        ))}
                      </ul>
                    )}
                    <p className="text-caption text-ink-muted mt-3">{output.report.disclaimer}</p>
                  </div>
                </div>
                <div className="mt-4">
                  <h3 className="text-h3 mb-2">Recommended follow-up</h3>
                  <ul className="list-disc pl-5 text-small space-y-1">
                    {output.report.recommended_investigations.map((item) => <li key={item}>{item}</li>)}
                  </ul>
                </div>
              </section>

              <section>
                <h2 className="panel-title">Overview</h2>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                  <Metric label="Rows" value={output.overview.rows.toLocaleString()} />
                  <Metric label="Columns" value={output.overview.columns} />
                  <Metric label="Missing cells" value={output.overview.missing_cells.toLocaleString()} />
                  <Metric label="Duplicate rows" value={output.overview.duplicate_rows.toLocaleString()} hint={`${output.overview.duplicate_pct}%`} />
                </div>
              </section>

              {numericItems.length > 0 && (
                <section>
                  <h2 className="panel-title">Univariate distributions</h2>
                  <div className="grid xl:grid-cols-2 gap-x-8 gap-y-10">
                    {numericItems.map((item) => (
                      <article key={item.column}>
                        <h3 className="text-h3 mb-1">{item.column}</h3>
                        <p className="text-caption text-ink-muted mb-2">
                          n {item.count.toLocaleString()} · missing {item.missing.toLocaleString()} · mean {String(item.summary.mean ?? "—")} · median {String(item.summary.median ?? "—")} · skew {String(item.summary.skewness ?? "—")}
                        </p>
                        {item.histogram && <ChartCanvas height={300} chart={{ chart_type: "histogram", title: `Distribution of ${item.column}`, configuration: {}, data: { x_label: item.column, y_label: "count", series: [{ name: null, ...item.histogram }] }, notes: [] }} />}
                        {item.box && <ChartCanvas height={300} chart={{ chart_type: "box", title: `Box plot of ${item.column}`, configuration: {}, data: { y_label: item.column, groups: [{ group: item.column, ...item.box }] }, notes: [] }} />}
                      </article>
                    ))}
                  </div>
                </section>
              )}

              {categoricalItems.length > 0 && (
                <section>
                  <h2 className="panel-title">Categorical summaries</h2>
                  <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-6">
                    {categoricalItems.map((item) => (
                      <article key={item.column} className="border border-rule bg-paper-raised p-3">
                        <h3 className="text-h3 mb-1">{item.column}</h3>
                        <p className="text-caption text-ink-muted mb-2">{item.count.toLocaleString()} values · {String(item.summary.unique ?? "—")} distinct</p>
                        <ul className="space-y-1 text-small">
                          {(item.frequency ?? []).slice(0, 10).map((entry) => (
                            <li key={entry.value} className="flex justify-between gap-2"><span className="font-mono">{entry.value || "(empty)"}</span><span className="tabular text-ink-muted">{entry.count.toLocaleString()}</span></li>
                          ))}
                        </ul>
                      </article>
                    ))}
                  </div>
                </section>
              )}

              {output.bivariate.correlation && (
                <section>
                  <h2 className="panel-title">Correlation</h2>
                  <ChartCanvas height={420} chart={correlationChart(output.bivariate.correlation)} />
                  <div className="mt-3 overflow-auto">
                    <table className="w-full text-small">
                      <thead><tr className="border-b border-rule"><th className="py-1 text-left">Pair</th><th className="py-1 text-right">r</th><th className="py-1 text-right">p</th><th className="py-1 text-right">n</th><th className="py-1 text-right">adjusted p</th></tr></thead>
                      <tbody>
                        {output.bivariate.correlation.pairs.slice(0, 12).map((pair) => (
                          <tr key={`${pair.x}-${pair.y}`} className="border-b border-rule">
                            <td className="py-1 font-mono">{pair.x} × {pair.y}</td>
                            <td className="py-1 text-right tabular">{pair.coefficient === null ? "—" : pair.coefficient.toFixed(3)}</td>
                            <td className="py-1 text-right tabular">{pair.p_value === null ? "—" : pair.p_value.toExponential(2)}</td>
                            <td className="py-1 text-right tabular">{pair.n.toLocaleString()}</td>
                            <td className="py-1 text-right tabular">{pair.adjusted_p_value === null ? "—" : pair.adjusted_p_value.toExponential(2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {(output.bivariate.scatter?.length ?? 0) > 0 && (
                <section>
                  <h2 className="panel-title">Relationships</h2>
                  <div className="grid xl:grid-cols-2 gap-x-8 gap-y-10">
                    {(output.bivariate.scatter ?? []).map((raw, index) => {
                      const scatter = raw as unknown as { x: string; y: string; points: { x: number; y: number; group: string | null }[]; trend: { slope: number; intercept: number } | null; pearson: { coefficient: number | null; p_value: number | null; n: number }; sampled: boolean };
                      return (
                        <article key={`${scatter.x}-${scatter.y}-${index}`}>
                          <h3 className="text-h3 mb-1">{scatter.y} vs {scatter.x}</h3>
                          <p className="text-caption text-ink-muted mb-2">Pearson r {scatter.pearson.coefficient === null ? "—" : scatter.pearson.coefficient.toFixed(3)} · n {scatter.pearson.n.toLocaleString()}{scatter.sampled ? " · sampled" : ""}</p>
                          <ChartCanvas height={320} chart={{ chart_type: "scatter", title: `${scatter.y} vs ${scatter.x}`, configuration: {}, data: { x_label: scatter.x, y_label: scatter.y, points: scatter.points as unknown as Record<string, unknown>[], trend: scatter.trend }, notes: ["Association is not causation."] }} />
                        </article>
                      );
                    })}
                  </div>
                </section>
              )}

              {groupComparisons.length > 0 && (
                <section>
                  <h2 className="panel-title">Grouped comparisons</h2>
                  <div className="grid md:grid-cols-2 gap-6">
                    {groupComparisons.map((comparison) => (
                      <div key={`${comparison.value}-${comparison.group}`} className="border border-rule bg-paper-raised p-3">
                        <h3 className="text-h3 mb-2">{comparison.value} by {comparison.group}</h3>
                        <table className="w-full text-small">
                          <thead><tr className="border-b border-rule"><th className="text-left py-1">Group</th><th className="text-right py-1">n</th><th className="text-right py-1">mean</th><th className="text-right py-1">median</th></tr></thead>
                          <tbody>{comparison.groups.map((group) => <tr key={group.group} className="border-b border-rule"><td className="py-1">{group.group}</td><td className="py-1 text-right tabular">{group.n}</td><td className="py-1 text-right tabular">{group.mean.toFixed(3)}</td><td className="py-1 text-right tabular">{group.median.toFixed(3)}</td></tr>)}</tbody>
                        </table>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              {crosstabs.length > 0 && (
                <section>
                  <h2 className="panel-title">Categorical association</h2>
                  <div className="grid xl:grid-cols-2 gap-6">
                    {crosstabs.map((table) => (
                      <div key={`${table.a}-${table.b}`} className="overflow-auto">
                        <h3 className="text-h3 mb-2">{table.a} × {table.b}</h3>
                        <table className="text-small">
                          <thead><tr><th className="px-2 py-1"></th>{table.columns.map((column) => <th key={column} className="px-2 py-1 text-right">{column}</th>)}</tr></thead>
                          <tbody>{table.index.map((row, rowIndex) => <tr key={row}><th className="px-2 py-1 text-left font-normal">{row}</th>{table.values[rowIndex].map((value, columnIndex) => <td key={columnIndex} className="px-2 py-1 text-right tabular">{value}</td>)}</tr>)}</tbody>
                        </table>
                      </div>
                    ))}
                  </div>
                  <p className="text-caption text-ink-muted mt-2">Tables show counts. Use the Statistical workbench to test independence and report an effect size.</p>
                </section>
              )}

              {pcaChart && (
                <section>
                  <h2 className="panel-title">Multivariate view</h2>
                  <div className="grid xl:grid-cols-2 gap-8">
                    <ChartCanvas height={380} chart={pcaChart} />
                    <ChartCanvas
                      height={380}
                      chart={{
                        chart_type: "parallel",
                        title: "Parallel coordinates (normalized)",
                        configuration: {},
                        data: (output.multivariate.parallel as unknown as { dimensions: string[]; rows: { values: number[]; group: string | null }[] }) ?? { dimensions: [], rows: [] },
                        notes: ["Each line is one observation; crossing lines reveal trade-offs, not causes."],
                      }}
                    />
                  </div>
                </section>
              )}

              {output.anomalies.length > 0 && (
                <section>
                  <h2 className="panel-title">Extreme observations</h2>
                  <ul className="space-y-2 text-small">
                    {output.anomalies.map((anomaly) => (
                      <li key={anomaly.column} className="border-l-2 border-state-warn pl-3">
                        <span className="font-mono">{anomaly.column}</span>: {anomaly.count.toLocaleString()} values ({anomaly.pct}%) beyond {anomaly.threshold}. Examples: {anomaly.examples.slice(0, 5).map((value) => value.toFixed(3)).join(", ")}.
                      </li>
                    ))}
                  </ul>
                  <p className="text-caption text-ink-muted mt-2">An extreme value is a question, not automatically an error. Investigate the row before removing it.</p>
                </section>
              )}

              <p className="text-small text-ink-muted border-t border-rule pt-4">{output.notes.join(" ")}</p>
            </div>
          )}
          {!output && !loading && (
            <section className="mt-8">
              <DsEmpty title="Run the analysis to see the evidence" action={<button type="button" className="btn btn-primary" onClick={() => void run()} disabled={!selected.length}>Run EDA</button>}>
                The workspace will compute distributions, correlations, grouped summaries, a PCA view and an automatic report. Nothing is saved until you choose to create a report or an experiment.
              </DsEmpty>
            </section>
          )}
        </>
      )}
      {project && !version && (
        <p className="mt-6 text-small"><Link to="/app/datascience/explorer">Open the Data Explorer</Link> to import a dataset.</p>
      )}
    </WorkspaceFrame>
  );
}