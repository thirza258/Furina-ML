import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";

import WorkspaceFrame, {
  DataPreviewTable,
  DsEmpty,
  DsLoading,
  DsNotice,
  Metric,
} from "../../components/dataScience/WorkspaceFrame";
import { useDataScience } from "../../context/dataScienceContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsColumnProfile, DsPreview, DsProfile } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The request failed.");
}

function formatBytes(value: number): string {
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
}

function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toLocaleString(undefined, { maximumFractionDigits: 3 });
}

const SEVERITY_ORDER = { critical: 0, warning: 1, info: 2 } as const;

export default function DataExplorer() {
  const {
    project,
    dataset,
    version,
    versions,
    loading: workspaceLoading,
    refreshWorkspace,
  } = useDataScience();
  const [profile, setProfile] = useState<DsProfile | null>(null);
  const [preview, setPreview] = useState<DsPreview | null>(null);
  const [selectedColumn, setSelectedColumn] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [table, setTable] = useState("");
  const [shareId, setShareId] = useState("");
  const [compareA, setCompareA] = useState("");
  const [compareB, setCompareB] = useState("");
  const [comparison, setComparison] = useState<Record<string, unknown> | null>(null);
  const [workbenchNote, setWorkbenchNote] = useState<string | null>(null);

  usePageSeo({
    title: "Data Explorer — profiles, previews and versions | Furina ML",
    description: "Import CSV, Excel, JSON, Parquet, Feather, SQLite or ZIP datasets; inspect profiles, quality findings and version history.",
    path: "/app/datascience/explorer",
  });

  const load = useCallback(async (versionId: string) => {
    setLoading(true);
    setError(null);
    try {
      const [nextProfile, nextPreview] = await Promise.all([
        dataScience.profileVersion(versionId),
        dataScience.previewVersion(versionId, 100),
      ]);
      setProfile(nextProfile);
      setPreview(nextPreview);
      setSelectedColumn((current) =>
        current && nextProfile.column_statistics.some((column) => column.name === current)
          ? current
          : nextProfile.column_statistics[0]?.name ?? null
      );
    } catch (caught) {
      setError(detail(caught));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (version) void load(version.id);
    else {
      setProfile(null);
      setPreview(null);
      setSelectedColumn(null);
    }
  }, [load, version]);

  useEffect(() => {
    if (versions.length >= 2) {
      setCompareA((current) => current || versions[versions.length - 1].id);
      setCompareB((current) => current || versions[0].id);
    }
  }, [versions]);

  const selected = useMemo<DsColumnProfile | null>(
    () => profile?.column_statistics.find((column) => column.name === selectedColumn) ?? null,
    [profile, selectedColumn]
  );

  const warnings = useMemo(
    () => [...(profile?.quality_report.warnings ?? [])].sort((a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity]),
    [profile]
  );

  const upload = async () => {
    if (!project || !file) return;
    setUploading(true);
    setError(null);
    try {
      await dataScience.uploadDataset(project.id, file, {
        name: name.trim() || undefined,
        table: table.trim() || undefined,
      });
      setFile(null);
      setName("");
      setTable("");
      await refreshWorkspace();
    } catch (caught) {
      setError(detail(caught));
    } finally {
      setUploading(false);
    }
  };

  const share = async () => {
    if (!project || !shareId.trim()) return;
    setError(null);
    try {
      await dataScience.shareDataset(project.id, shareId.trim());
      setShareId("");
      await refreshWorkspace();
    } catch (caught) {
      setError(detail(caught));
    }
  };

  const openInWorkbench = async () => {
    if (!dataset) return;
    setError(null);
    try {
      const response = await dataScience.toWorkbench(dataset.id);
      setWorkbenchNote(`Created workbench dataset ${String((response.dataset as { name?: string }).name ?? "dataset")}. Open Data Preprocessing and load it from the previous-datasets list.`);
    } catch (caught) {
      setError(detail(caught));
    }
  };

  const compare = async () => {
    if (!compareA || !compareB) return;
    setError(null);
    try {
      setComparison(await dataScience.compareVersions(compareA, compareB));
    } catch (caught) {
      setError(detail(caught));
    }
  };

  return (
    <WorkspaceFrame
      title="Data Explorer"
      description="Import a table, understand how it was read, inspect data quality, and keep every cleaned result as a new immutable version."
      actions={<Link to="/app/datascience/wrangling" className="btn btn-secondary">Open wrangling</Link>}
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {workbenchNote && <div className="mb-6"><DsNotice tone="success">{workbenchNote}</DsNotice></div>}

      <div className="grid lg:grid-cols-[1fr_1.3fr] gap-8">
        <section>
          <h2 className="panel-title">Import a dataset</h2>
          <p className="text-small text-ink-muted mb-4">Supported: CSV, TSV, Excel, JSON, JSONL, Parquet, Feather, SQLite and ZIP archives containing a tabular file. The original file is never modified; a normalized CSV becomes version 1.</p>
          <div className="space-y-3">
            <label className="block">
              <span className="field-label mb-1 block">File</span>
              <input
                type="file"
                accept=".csv,.tsv,.txt,.json,.jsonl,.ndjson,.parquet,.feather,.xlsx,.xls,.sqlite,.db,.zip"
                onChange={(event) => {
                  const next = event.target.files?.[0] ?? null;
                  setFile(next);
                  if (next && !name) setName(next.name.replace(/\.[^.]+$/, ""));
                }}
                className="w-full border border-rule-strong bg-paper-raised px-3 py-2 text-small"
              />
            </label>
            <label className="block">
              <span className="field-label mb-1 block">Dataset name</span>
              <input value={name} onChange={(event) => setName(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-3 text-small" />
            </label>
            <label className="block">
              <span className="field-label mb-1 block">Table name (SQLite or ZIP only)</span>
              <input value={table} onChange={(event) => setTable(event.target.value)} placeholder="Optional; defaults to the first table or file" className="w-full min-h-11 border border-rule-strong bg-paper-raised px-3 text-small" />
            </label>
            <button type="button" className="btn btn-primary" onClick={() => void upload()} disabled={!project || !file || uploading}>
              {uploading ? "Importing…" : "Import and profile"}
            </button>
          </div>

          <details className="mt-6 border-y border-rule py-3">
            <summary className="cursor-pointer text-small">Open a workbench CSV in the Studio, or move this dataset to the workbench</summary>
            <div className="mt-3 space-y-3">
              <div className="flex flex-wrap gap-2 items-end">
                <label className="flex-1 min-w-[16rem]">
                  <span className="field-label mb-1 block">Workbench dataset id</span>
                  <input value={shareId} onChange={(event) => setShareId(event.target.value)} placeholder="UUID from the dataset list" className="w-full min-h-11 border border-rule-strong bg-paper-raised px-3 text-small font-mono" />
                </label>
                <button type="button" className="btn btn-secondary" onClick={() => void share()} disabled={!project || !shareId.trim()}>Share by reference</button>
              </div>
              <p className="text-caption text-ink-muted">Sharing references the same stored CSV; no copy is made.</p>
              {dataset && <button type="button" className="btn btn-secondary" onClick={() => void openInWorkbench()}>Create workbench dataset from this version</button>}
            </div>
          </details>
        </section>

        <section>
          <h2 className="panel-title">Dataset profile</h2>
          {workspaceLoading && <DsLoading />}
          {!dataset && !workspaceLoading && (
            <DsEmpty title="No dataset selected">Create a project, import a file, or choose a dataset from the selector above. If you have no project yet, the Projects page creates one.</DsEmpty>
          )}
          {dataset && !version && <p className="text-small text-ink-muted">This dataset has no versions.</p>}
          {version && (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-4">
                <Metric label="Rows" value={version.row_count.toLocaleString()} />
                <Metric label="Columns" value={version.column_count} />
                <Metric label="Size" value={formatBytes(version.size_bytes)} />
                <Metric label="Version" value={`v${version.version}`} hint={version.source_type} />
              </div>
              {profile && (
                <div className="mb-4 grid sm:grid-cols-3 gap-4">
                  <Metric label="Quality score" value={`${profile.quality_report.summary.quality_score}/100`} hint={`${profile.quality_report.summary.sampled ? `Sampled ${profile.quality_report.summary.sample_rows.toLocaleString()} rows` : "Full profile"}`} />
                  <Metric label="Missing cells" value={`${profile.quality_report.summary.missing_pct}%`} hint={`${profile.quality_report.summary.missing_cells.toLocaleString()} cells`} />
                  <Metric label="Duplicate rows" value={profile.quality_report.summary.duplicate_rows.toLocaleString()} hint={`${profile.quality_report.summary.duplicate_rows ? "Inspect before removing" : "None found"}`} />
                </div>
              )}
              {loading && <DsLoading label="Profiling the version…" />}
              {profile && (
                <div className="space-y-5">
                  <div>
                    <h3 className="text-h3 mb-2">Quality findings</h3>
                    {warnings.length === 0 ? (
                      <p className="text-small text-state-good">No quality warnings were raised. That means the checks passed; it does not prove the data are correct.</p>
                    ) : (
                      <ul className="space-y-2">
                        {warnings.map((warning, index) => (
                          <li key={`${warning.code}-${warning.column}-${index}`} className={`border-l-2 pl-3 text-small ${warning.severity === "critical" ? "border-state-bad" : warning.severity === "warning" ? "border-state-warn" : "border-rule-strong"}`}>
                            <span className="field-label mr-2">{warning.severity}</span>
                            <span>{warning.message}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                  <div>
                    <h3 className="text-h3 mb-2">Recommended follow-up</h3>
                    <ul className="list-disc pl-5 text-small space-y-1">
                      {profile.quality_report.recommendations.map((item) => (
                        <li key={item.title}><span className="font-medium">{item.title}.</span> {item.detail}</li>
                      ))}
                    </ul>
                    <p className="text-caption text-ink-muted mt-2">{profile.quality_report.notes.join(" ")}</p>
                  </div>
                </div>
              )}
            </>
          )}
        </section>
      </div>

      {profile && (
        <section className="mt-10 grid lg:grid-cols-[1.4fr_1fr] gap-8" aria-labelledby="columns-title">
          <div>
            <h2 id="columns-title" className="panel-title">Columns</h2>
            <div className="overflow-auto border border-rule bg-paper-raised max-h-[32rem]">
              <table className="w-full text-small">
                <thead className="sticky top-0 bg-paper-sunken">
                  <tr>
                    <th className="px-2 py-2 text-left font-medium">Column</th>
                    <th className="px-2 py-2 text-left font-medium">Kind</th>
                    <th className="px-2 py-2 text-right font-medium">Missing</th>
                    <th className="px-2 py-2 text-right font-medium">Unique</th>
                    <th className="px-2 py-2 text-left font-medium">Flag</th>
                  </tr>
                </thead>
                <tbody>
                  {profile.column_statistics.map((column) => (
                    <tr key={column.name} className={`border-t border-rule cursor-pointer hover:bg-paper-sunken ${selectedColumn === column.name ? "bg-paper-sunken" : ""}`} onClick={() => setSelectedColumn(column.name)}>
                      <td className="px-2 py-1.5 font-mono">{column.name}</td>
                      <td className="px-2 py-1.5">{column.kind}</td>
                      <td className="px-2 py-1.5 text-right tabular">{column.missing.toLocaleString()} <span className="text-ink-muted">({column.missing_pct}%)</span></td>
                      <td className="px-2 py-1.5 text-right tabular">{column.unique.toLocaleString()}</td>
                      <td className="px-2 py-1.5 text-caption">
                        {column.possible_identifier ? "identifier" : column.is_constant ? "constant" : column.looks_like_date ? "date-like" : column.high_cardinality ? "high cardinality" : column.mixed_type ? "mixed types" : ""}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <aside>
            <h2 className="panel-title">Column detail</h2>
            {!selected && <p className="text-small text-ink-muted">Select a column.</p>}
            {selected && (
              <div className="space-y-3 text-small">
                <p className="font-mono text-body">{selected.name}</p>
                <dl className="grid grid-cols-2 gap-x-4 gap-y-1">
                  <dt className="text-ink-muted">Stored type</dt><dd>{selected.dtype}</dd>
                  <dt className="text-ink-muted">Analytical kind</dt><dd>{selected.kind}</dd>
                  <dt className="text-ink-muted">Non-null</dt><dd className="tabular">{selected.non_null.toLocaleString()}</dd>
                  <dt className="text-ink-muted">Distinct ratio</dt><dd className="tabular">{selected.distinct_ratio}</dd>
                  <dt className="text-ink-muted">Memory</dt><dd>{formatBytes(selected.memory_bytes)}</dd>
                  <dt className="text-ink-muted">Placeholders</dt><dd className="tabular">{selected.placeholder_count}</dd>
                </dl>
                {selected.numeric_details && (
                  <div className="border-t border-rule pt-2">
                    <p className="field-label mb-1">Numeric summary</p>
                    <dl className="grid grid-cols-2 gap-x-4 gap-y-1">
                      <dt className="text-ink-muted">Mean</dt><dd>{formatNumber(selected.numeric_details.mean)}</dd>
                      <dt className="text-ink-muted">Median</dt><dd>{formatNumber(selected.numeric_details.median)}</dd>
                      <dt className="text-ink-muted">Std</dt><dd>{formatNumber(selected.numeric_details.std)}</dd>
                      <dt className="text-ink-muted">Q1 / Q3</dt><dd>{formatNumber(selected.numeric_details.q1)} / {formatNumber(selected.numeric_details.q3)}</dd>
                      <dt className="text-ink-muted">Skewness</dt><dd>{formatNumber(selected.numeric_details.skewness)}</dd>
                      <dt className="text-ink-muted">Outliers</dt><dd>{selected.numeric_details.outliers_iqr} ({selected.numeric_details.outlier_pct}%)</dd>
                    </dl>
                  </div>
                )}
                {selected.categorical_details && (
                  <div className="border-t border-rule pt-2">
                    <p className="field-label mb-1">Most common</p>
                    <ul className="space-y-1">
                      {selected.categorical_details.top_values.slice(0, 8).map((value) => (
                        <li key={value.value} className="flex justify-between gap-2"><span className="font-mono">{value.value || "(empty)"}</span><span className="tabular text-ink-muted">{value.count.toLocaleString()}</span></li>
                      ))}
                    </ul>
                  </div>
                )}
                <p className="text-caption text-ink-muted">Sample values: {selected.sample_values.slice(0, 5).join(", ") || "—"}</p>
              </div>
            )}
          </aside>
        </section>
      )}

      {preview && (
        <section className="mt-10" aria-labelledby="preview-title">
          <h2 id="preview-title" className="panel-title">Preview</h2>
          <DataPreviewTable preview={preview} />
        </section>
      )}

      {versions.length > 0 && (
        <section className="mt-10 grid lg:grid-cols-2 gap-8" aria-labelledby="versions-title">
          <div>
            <h2 id="versions-title" className="panel-title">Version history</h2>
            <ol className="divide-y divide-rule">
              {versions.map((entry) => (
                <li key={entry.id} className="py-2 flex flex-wrap justify-between gap-2 text-small">
                  <span>v{entry.version} <span className="text-ink-muted">· {entry.source_type}</span></span>
                  <span className="text-ink-muted tabular">{entry.row_count.toLocaleString()} × {entry.column_count} · {formatBytes(entry.size_bytes)}</span>
                </li>
              ))}
            </ol>
          </div>
          <div>
            <h2 className="panel-title">Compare versions</h2>
            <div className="flex flex-wrap gap-2 mb-3">
              <select value={compareA} onChange={(event) => setCompareA(event.target.value)} className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">
                {versions.map((entry) => <option key={entry.id} value={entry.id}>A · v{entry.version}</option>)}
              </select>
              <select value={compareB} onChange={(event) => setCompareB(event.target.value)} className="min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">
                {versions.map((entry) => <option key={entry.id} value={entry.id}>B · v{entry.version}</option>)}
              </select>
              <button type="button" className="btn btn-secondary" onClick={() => void compare()}>Compare</button>
            </div>
            {comparison && (
              <div className="text-small space-y-2">
                <p>Rows: {String((comparison.rows as number[])[0])} → {String((comparison.rows as number[])[1])}; columns: {String((comparison.columns as number[])[0])} → {String((comparison.columns as number[])[1])}.</p>
                <p><span className="field-label">Added</span> {(comparison.schema as { added: string[] }).added.join(", ") || "none"}</p>
                <p><span className="field-label">Removed</span> {(comparison.schema as { removed: string[] }).removed.join(", ") || "none"}</p>
                <p><span className="field-label">Changed</span> {((comparison.schema as { changed: { column: string }[] }).changed.map((entry) => entry.column).join(", ")) || "none"}</p>
                <p className="text-caption text-ink-muted">A schema change does not by itself require a new analysis; inspect the affected columns.</p>
              </div>
            )}
          </div>
        </section>
      )}

      {!project && !workspaceLoading && (
        <div className="mt-8">
          <DsEmpty title="Create a project first" action={<Link to="/app/datascience/projects" className="btn btn-primary">Open projects</Link>}>
            Every dataset belongs to a project, which is what keeps ownership, version history and reports together.
          </DsEmpty>
        </div>
      )}
    </WorkspaceFrame>
  );
}