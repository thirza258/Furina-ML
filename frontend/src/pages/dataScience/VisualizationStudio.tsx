import { useCallback, useEffect, useMemo, useState } from "react";

import ChartCanvas from "../../components/dataScience/ChartCanvas";
import WorkspaceFrame, {
  DsEmpty,
  DsNotice,
  DsLoading,
} from "../../components/dataScience/WorkspaceFrame";
import { useDataScience } from "../../context/dataScienceContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsChartOutput, DsVisualization, DsVersion } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The request failed.");
}

const CHART_GROUPS: { group: string; types: { value: string; label: string }[] }[] = [
  { group: "Basic", types: [
    { value: "bar", label: "Bar" }, { value: "line", label: "Line" }, { value: "area", label: "Area" },
    { value: "pie", label: "Pie" }, { value: "donut", label: "Donut" },
  ]},
  { group: "Statistical", types: [
    { value: "histogram", label: "Histogram" }, { value: "box", label: "Box plot" },
    { value: "violin", label: "Violin plot" }, { value: "density", label: "Density" },
  ]},
  { group: "Relationship", types: [
    { value: "scatter", label: "Scatter" }, { value: "bubble", label: "Bubble" }, { value: "heatmap", label: "Heatmap" },
  ]},
  { group: "Distribution", types: [
    { value: "ecdf", label: "ECDF" }, { value: "kde", label: "KDE" }, { value: "qq", label: "Q-Q plot" },
  ]},
  { group: "Time series", types: [
    { value: "line", label: "Line over time" }, { value: "seasonal", label: "Seasonal decomposition" }, { value: "candlestick", label: "Candlestick" },
  ]},
  { group: "Geospatial", types: [
    { value: "geo_point", label: "Point map" }, { value: "geo_density", label: "Density map" },
  ]},
  { group: "Multivariate", types: [
    { value: "pairplot", label: "Pair plot" }, { value: "parallel", label: "Parallel coordinates" }, { value: "radar", label: "Radar" },
  ]},
  { group: "Advanced", types: [
    { value: "sankey", label: "Sankey" }, { value: "treemap", label: "Treemap" }, { value: "sunburst", label: "Sunburst" },
    { value: "network", label: "Network graph" },
  ]},
];

const SIMPLE_X = new Set(["bar", "line", "area", "pie", "donut", "histogram", "box", "violin", "density", "kde", "scatter", "bubble", "ecdf", "qq", "radar", "seasonal"]);
const NEEDS_Y = new Set(["bar", "line", "area", "pie", "donut", "scatter", "bubble", "box", "violin", "radar", "seasonal"]);
const MULTI_COLUMNS = new Set(["pairplot", "parallel"]);
const SERVER_EXPORT_TYPES = new Set(["bar", "line", "area", "histogram", "kde", "density", "ecdf", "scatter", "bubble", "box", "violin", "pie", "donut", "heatmap", "qq", "candlestick"]);

export default function VisualizationStudio() {
  const { project, version } = useDataScience();
  const [schema, setSchema] = useState<DsVersion | null>(null);
  const [chartType, setChartType] = useState("bar");
  const [title, setTitle] = useState("");
  const [x, setX] = useState("");
  const [y, setY] = useState("");
  const [color, setColor] = useState("");
  const [size, setSize] = useState("");
  const [value, setValue] = useState("");
  const [path, setPath] = useState("");
  const [lat, setLat] = useState("");
  const [lon, setLon] = useState("");
  const [open, setOpen] = useState("");
  const [high, setHigh] = useState("");
  const [low, setLow] = useState("");
  const [close, setClose] = useState("");
  const [multiColumns, setMultiColumns] = useState("");
  const [aggregation, setAggregation] = useState("mean");
  const [sort, setSort] = useState("");
  const [topN, setTopN] = useState("");
  const [bins, setBins] = useState("30");
  const [logY, setLogY] = useState(false);
  const [save, setSave] = useState(true);
  const [filterColumn, setFilterColumn] = useState("");
  const [filterOp, setFilterOp] = useState("eq");
  const [filterValue, setFilterValue] = useState("");
  const [chart, setChart] = useState<DsChartOutput | null>(null);
  const [artifact, setArtifact] = useState<DsVisualization | null>(null);
  const [saved, setSaved] = useState<DsVisualization[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  usePageSeo({
    title: "Visualization studio — build and save charts | Furina ML",
    description: "Create bar, line, scatter, distribution, time-series, geospatial, multivariate and advanced charts from a dataset version, with accessible output and export.",
    path: "/app/datascience/visualization",
  });

  useEffect(() => {
    if (!version) { setSchema(null); return; }
    let cancelled = false;
    void dataScience.getVersion(version.id).then(
      (response) => {
        if (cancelled) return;
        setSchema(response);
        const numeric = response.schema.filter((column) => column.kind === "numeric");
        const categorical = response.schema.filter((column) => column.kind !== "numeric");
        const dates = response.schema.filter((column) => column.kind === "datetime" || column.looks_like_date);
        setX(dates[0]?.name ?? categorical[0]?.name ?? numeric[0]?.name ?? "");
        setY(numeric[0]?.name ?? "");
        setColor(categorical[0]?.name ?? "");
        setSize(numeric[1]?.name ?? numeric[0]?.name ?? "");
        setValue(numeric[0]?.name ?? "");
        setLat(response.schema.find((column) => /lat/i.test(column.name))?.name ?? numeric[0]?.name ?? "");
        setLon(response.schema.find((column) => /lon|lng/i.test(column.name))?.name ?? numeric[1]?.name ?? numeric[0]?.name ?? "");
        setPath(response.schema.slice(0, 2).map((column) => column.name).join(", "));
        setOpen(response.schema.find((column) => /open/i.test(column.name))?.name ?? "");
        setHigh(response.schema.find((column) => /high/i.test(column.name))?.name ?? "");
        setLow(response.schema.find((column) => /low/i.test(column.name))?.name ?? "");
        setClose(response.schema.find((column) => /close/i.test(column.name))?.name ?? "");
        setMultiColumns(numeric.slice(0, 4).map((column) => column.name).join(", "));
      },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, [version]);

  const loadSaved = useCallback(async () => {
    if (!project) { setSaved([]); return; }
    try {
      const response = await dataScience.listVisualizations(project.id);
      setSaved(response.results);
    } catch (caught) {
      setError(detail(caught));
    }
  }, [project]);

  useEffect(() => { void loadSaved(); }, [loadSaved]);

  const columns = useMemo(() => schema?.schema ?? [], [schema]);
  const numericColumns = useMemo(() => columns.filter((column) => column.kind === "numeric"), [columns]);
  const categoricalColumns = useMemo(() => columns.filter((column) => column.kind !== "numeric" && column.kind !== "datetime"), [columns]);
  const datetimeColumns = useMemo(() => columns.filter((column) => column.kind === "datetime" || column.looks_like_date), [columns]);

  useEffect(() => {
    if (!schema) return;
    const numeric = schema.schema.filter((column) => column.kind === "numeric");
    const categorical = schema.schema.filter((column) => column.kind !== "numeric");
    const dates = schema.schema.filter((column) => column.kind === "datetime" || column.looks_like_date);
    if (["scatter", "bubble"].includes(chartType)) {
      setX(numeric[0]?.name ?? "");
      setY(numeric[1]?.name ?? numeric[0]?.name ?? "");
    } else if (["histogram", "density", "kde", "ecdf", "qq"].includes(chartType)) {
      setX(numeric[0]?.name ?? "");
    } else if (["box", "violin"].includes(chartType)) {
      setX(categorical[0]?.name ?? "");
      setY(numeric[0]?.name ?? "");
    } else if (chartType === "heatmap") {
      setX(categorical[0]?.name ?? "");
      setY(categorical[1]?.name ?? categorical[0]?.name ?? "");
    } else if (chartType === "radar" || chartType === "pie" || chartType === "donut") {
      setX(categorical[0]?.name ?? "");
      setY(numeric[0]?.name ?? "");
    } else if (chartType === "sankey" || chartType === "network") {
      setX(categorical[0]?.name ?? "");
      setY(categorical[1]?.name ?? categorical[0]?.name ?? "");
    } else if (chartType === "seasonal" || chartType === "candlestick") {
      setX(dates[0]?.name ?? numeric[0]?.name ?? "");
    } else if (["bar", "line", "area"].includes(chartType)) {
      setX(dates[0]?.name ?? categorical[0]?.name ?? numeric[0]?.name ?? "");
      setY(numeric[0]?.name ?? "");
    }
  }, [chartType, schema]);

  const buildConfiguration = (): Record<string, unknown> => {
    const configuration: Record<string, unknown> = {};
    if (!MULTI_COLUMNS.has(chartType) && chartType !== "candlestick" && !["geo_point", "geo_density", "sankey", "network", "treemap", "sunburst"].includes(chartType) && x) configuration.x = x;
    if (NEEDS_Y.has(chartType) && y) configuration.y = y;
    if (["bar", "line", "area", "pie", "donut", "heatmap", "radar"].includes(chartType) && aggregation) configuration.aggregation = aggregation;
    if (["bar", "line", "area", "pie", "donut"].includes(chartType) && sort) configuration.sort = sort;
    if (["bar", "line", "area", "pie", "donut"].includes(chartType) && topN) configuration.top_n = Number(topN);
    if (chartType === "histogram" && bins) configuration.bins = Number(bins);
    const usableColor = color && color !== x && color !== y ? color : "";
    if (["bar", "line", "area", "scatter", "bubble", "density", "kde", "ecdf", "histogram", "violin", "box"].includes(chartType) && usableColor) configuration.color = usableColor;
    if (["scatter", "bubble"].includes(chartType) && usableColor) configuration.color = usableColor;
    if (chartType === "bubble" && size) configuration.size = size;
    if (["heatmap", "sankey", "network", "treemap", "sunburst", "geo_point", "geo_density"].includes(chartType) && value) configuration.value = value;
    if (chartType === "heatmap" && x) configuration.x = x;
    if (chartType === "heatmap" && y) configuration.y = y;
    if (["sankey", "network"].includes(chartType)) { configuration.x = x; configuration.y = y; }
    if (["treemap", "sunburst"].includes(chartType)) configuration.path = path.split(",").map((entry) => entry.trim()).filter(Boolean);
    if (chartType === "candlestick") {
      configuration.x = x;
      configuration.open = open;
      configuration.high = high;
      configuration.low = low;
      configuration.close = close;
    }
    if (["geo_point", "geo_density"].includes(chartType)) { configuration.lat = lat; configuration.lon = lon; }
    if (MULTI_COLUMNS.has(chartType)) configuration.columns = multiColumns.split(",").map((entry) => entry.trim()).filter(Boolean);
    if (chartType === "parallel" && usableColor) configuration.color = usableColor;
    if (chartType === "seasonal") configuration.x = x || datetimeColumns[0]?.name;
    if (logY) configuration.scales = { y: "log" };
    if (filterColumn) configuration.filters = [{ column: filterColumn, op: filterOp, value: ["gt", "gte", "lt", "lte"].includes(filterOp) ? Number(filterValue) : filterValue }];
    if (title.trim()) configuration.title = title.trim();
    return configuration;
  };

  const generate = async () => {
    if (!project || !version) return;
    setBusy(true); setError(null);
    try {
      const response = await dataScience.createVisualization({
        project: project.id,
        version: version.id,
        chart_type: chartType,
        title: title.trim() || undefined,
        configuration: buildConfiguration(),
        save,
      });
      setChart(response.chart);
      setArtifact(response.artifact);
      if (response.artifact) await loadSaved();
    } catch (caught) {
      setError(detail(caught));
    } finally {
      setBusy(false);
    }
  };

  const loadArtifact = (entry: DsVisualization) => {
    setChart({ chart_type: entry.chart_type, title: entry.title, configuration: entry.configuration, data: entry.data, notes: entry.notes ? [entry.notes] : [] });
    setArtifact(entry);
    setChartType(entry.chart_type);
    setTitle(entry.title);
  };

  const remove = async (id: string) => {
    setError(null);
    try {
      await dataScience.deleteVisualization(id);
      if (artifact?.id === id) setArtifact(null);
      await loadSaved();
    } catch (caught) { setError(detail(caught)); }
  };

  return (
    <WorkspaceFrame
      title="Visualization studio"
      description="Build a chart from one dataset version, save its exact configuration, and export it. The legend and table view carry identity, not colour alone."
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {!version && <DsEmpty title="Choose a dataset version">Charts are computed from immutable bytes. Import a dataset in the Data Explorer first.</DsEmpty>}
      {version && (
        <div className="grid xl:grid-cols-[22rem_minmax(0,1fr)] gap-8">
          <aside className="space-y-3">
            <h2 className="panel-title">Chart configuration</h2>
            <label className="block"><span className="field-label mb-1 block">Chart type</span>
              <select value={chartType} onChange={(event) => setChartType(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">
                {CHART_GROUPS.map((group) => <optgroup key={group.group} label={group.group}>{group.types.map((type) => <option key={`${group.group}-${type.value}`} value={type.value}>{type.label}</option>)}</optgroup>)}
              </select>
            </label>
            <label className="block"><span className="field-label mb-1 block">Title</span><input value={title} onChange={(event) => setTitle(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label>
            {SIMPLE_X.has(chartType) && <label className="block"><span className="field-label mb-1 block">{chartType === "seasonal" ? "Date column" : "X axis / category"}</span><select value={x} onChange={(event) => setX(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{columns.map((column) => <option key={column.name} value={column.name}>{column.name} ({column.kind})</option>)}</select></label>}
            {NEEDS_Y.has(chartType) && <label className="block"><span className="field-label mb-1 block">Y axis / value</span><select value={y} onChange={(event) => setY(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{numericColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>}
            {["scatter", "bubble", "density", "kde", "ecdf", "histogram", "violin", "box", "parallel"].includes(chartType) && <label className="block"><span className="field-label mb-1 block">Colour / group</span><select value={color} onChange={(event) => setColor(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">None</option>{categoricalColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>}
            {chartType === "bubble" && <label className="block"><span className="field-label mb-1 block">Bubble size</span><select value={size} onChange={(event) => setSize(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{numericColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>}
            {["heatmap", "sankey", "network", "treemap", "sunburst", "geo_point", "geo_density"].includes(chartType) && <label className="block"><span className="field-label mb-1 block">{chartType === "heatmap" ? "Cell value" : "Weight / value"}</span><select value={value} onChange={(event) => setValue(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">Count</option>{numericColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>}
            {["sankey", "network"].includes(chartType) && <div className="grid grid-cols-2 gap-2"><label className="block"><span className="field-label mb-1 block">Source</span><select value={x} onChange={(event) => setX(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{categoricalColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label><label className="block"><span className="field-label mb-1 block">Target</span><select value={y} onChange={(event) => setY(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{categoricalColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label></div>}
            {["treemap", "sunburst"].includes(chartType) && <label className="block"><span className="field-label mb-1 block">Hierarchy columns (comma separated, outer to inner)</span><input value={path} onChange={(event) => setPath(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small font-mono" placeholder="region, category" /></label>}
            {["geo_point", "geo_density"].includes(chartType) && <div className="grid grid-cols-2 gap-2"><label className="block"><span className="field-label mb-1 block">Latitude</span><select value={lat} onChange={(event) => setLat(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{numericColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label><label className="block"><span className="field-label mb-1 block">Longitude</span><select value={lon} onChange={(event) => setLon(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{numericColumns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label></div>}
            {chartType === "candlestick" && <div className="grid grid-cols-2 gap-2">{[["Date", x, setX, columns], ["Open", open, setOpen, numericColumns], ["High", high, setHigh, numericColumns], ["Low", low, setLow, numericColumns], ["Close", close, setClose, numericColumns]].map(([label, current, setter, options]) => <label key={String(label)} className="block"><span className="field-label mb-1 block">{String(label)}</span><select value={String(current)} onChange={(event) => (setter as (value: string) => void)(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{(options as { name: string }[]).map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select></label>)}</div>}
            {MULTI_COLUMNS.has(chartType) && <label className="block"><span className="field-label mb-1 block">Numeric columns (comma separated)</span><input value={multiColumns} onChange={(event) => setMultiColumns(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small font-mono" /></label>}
            {["bar", "line", "area", "pie", "donut", "heatmap", "radar"].includes(chartType) && <label className="block"><span className="field-label mb-1 block">Aggregation</span><select value={aggregation} onChange={(event) => setAggregation(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["mean", "sum", "count", "median", "min", "max", "nunique"].map((entry) => <option key={entry}>{entry}</option>)}</select></label>}
            {["bar", "line", "area", "pie", "donut"].includes(chartType) && <div className="grid grid-cols-2 gap-2"><label className="block"><span className="field-label mb-1 block">Sort</span><select value={sort} onChange={(event) => setSort(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">Source order</option><option value="desc">Value descending</option><option value="asc">Value ascending</option><option value="x">X ascending</option><option value="x_desc">X descending</option></select></label><label className="block"><span className="field-label mb-1 block">Top N</span><input value={topN} onChange={(event) => setTopN(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label></div>}
            {chartType === "histogram" && <label className="block"><span className="field-label mb-1 block">Bins</span><input value={bins} onChange={(event) => setBins(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" /></label>}
            {["bar", "line", "area"].includes(chartType) && <label className="flex items-center gap-2 text-small"><input type="checkbox" checked={logY} onChange={(event) => setLogY(event.target.checked)} className="accent-primary" />Log-scale y axis (positive values only)</label>}
            <details className="border-y border-rule py-2"><summary className="cursor-pointer text-small">Filter rows</summary><div className="grid grid-cols-2 gap-2 mt-2"><select value={filterColumn} onChange={(event) => setFilterColumn(event.target.value)} className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">No filter</option>{columns.map((column) => <option key={column.name} value={column.name}>{column.name}</option>)}</select><select value={filterOp} onChange={(event) => setFilterOp(event.target.value)} className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{["eq", "ne", "gt", "gte", "lt", "lte", "contains", "not_null", "is_null"].map((entry) => <option key={entry}>{entry}</option>)}</select><input value={filterValue} onChange={(event) => setFilterValue(event.target.value)} placeholder="Value" className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small col-span-2" /></div></details>
            <label className="flex items-center gap-2 text-small"><input type="checkbox" checked={save} onChange={(event) => setSave(event.target.checked)} className="accent-primary" />Save chart to the project</label>
            <button type="button" className="btn btn-primary w-full" onClick={() => void generate()} disabled={busy || !project}>{busy ? "Building…" : "Build chart"}</button>
            {!project && <p className="text-caption text-ink-muted">Choose a project above to save charts.</p>}
          </aside>

          <div className="min-w-0">
            {chart ? (
              <section className="border border-rule bg-paper-raised p-4">
                <h2 className="text-h3 mb-3">{chart.title}</h2>
                <ChartCanvas chart={chart} height={480} />
                {artifact && (
                  <div className="mt-4 flex flex-wrap gap-2">
                    {(SERVER_EXPORT_TYPES.has(artifact.chart_type) ? (["svg", "png", "html"] as const) : (["html"] as const)).map((format) => (
                      <a key={format} href={dataScience.visualizationExportUrl(artifact.id, format)} className="btn btn-secondary">{format.toUpperCase()}</a>
                    ))}
                    {!SERVER_EXPORT_TYPES.has(artifact.chart_type) && <span className="text-caption text-ink-muted">Use Download SVG/PNG above for this chart type.</span>}
                    <button type="button" className="btn btn-secondary" onClick={() => void remove(artifact.id)}>Delete saved chart</button>
                  </div>
                )}
              </section>
            ) : (
              <DsEmpty title="Build a chart to see it here">Choose a type and the columns it needs. Charts are computed from the selected version; no point array is invented to make a shape.</DsEmpty>
            )}

            <section className="mt-8">
              <h2 className="panel-title">Saved charts</h2>
              {saved.length === 0 ? <p className="text-small text-ink-muted">No saved charts in this project.</p> : (
                <ul className="divide-y divide-rule">
                  {saved.map((entry) => (
                    <li key={entry.id} className="py-2 flex flex-wrap items-center justify-between gap-2">
                      <div><button type="button" className="text-ink font-medium underline" onClick={() => loadArtifact(entry)}>{entry.title}</button><p className="text-caption text-ink-muted">{entry.chart_type} · {new Date(entry.created_at).toLocaleString()}</p></div>
                      <div className="flex gap-2">{SERVER_EXPORT_TYPES.has(entry.chart_type) && <a className="text-small" href={dataScience.visualizationExportUrl(entry.id, "svg")}>SVG</a>}<button type="button" className="text-small text-state-bad" onClick={() => void remove(entry.id)}>Delete</button></div>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        </div>
      )}
      {busy && <DsLoading label="Computing the chart…" />}
    </WorkspaceFrame>
  );
}