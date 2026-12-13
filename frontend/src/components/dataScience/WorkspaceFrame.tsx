/**
 * Shared shell and small primitives for every Data Science Studio page.
 *
 * The project / dataset / version selectors sit in one place because every
 * analysis is pinned to an immutable version; changing any of the three here
 * changes what every tool sees.
 */
import React, { useState } from "react";
import { Link } from "react-router-dom";

import { useDataScience } from "../../context/dataScienceContext";
import { dataScience } from "../../services/services";
import type { DsPreview } from "../../interface/DataScienceTypes";

export function DsNotice({
  tone = "info",
  children,
}: {
  tone?: "info" | "warning" | "error" | "success";
  children: React.ReactNode;
}) {
  const classes =
    tone === "error"
      ? "border-state-bad/40 bg-[#FBEDEC] text-[#7A1A15]"
      : tone === "warning"
        ? "border-state-warn/40 bg-[#FBF4E6] text-[#6B460A]"
        : tone === "success"
          ? "border-state-good/40 bg-[#EAF5F1] text-[#145741]"
          : "border-rule bg-paper-sunken text-ink";
  return (
    <div className={`border p-3 text-small ${classes}`} role={tone === "error" ? "alert" : "status"}>
      {children}
    </div>
  );
}

export function DsEmpty({
  title,
  children,
  action,
}: {
  title: string;
  children: React.ReactNode;
  action?: React.ReactNode;
}) {
  return (
    <div className="callout" role="status">
      <h2 className="text-h3 mb-2">{title}</h2>
      <div className="text-small text-ink-muted max-w-measure space-y-2">{children}</div>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function DsLoading({ label = "Loading…" }: { label?: string }) {
  return (
    <p className="py-8 text-small text-ink-muted" role="status">
      {label}
    </p>
  );
}

export function Metric({
  label,
  value,
  hint,
}: {
  label: string;
  value: React.ReactNode;
  hint?: string;
}) {
  return (
    <div className="border-t-2 border-primary pt-2">
      <p className="field-label mb-1">{label}</p>
      <p className="font-serif text-h3 tabular">{value}</p>
      {hint && <p className="text-caption text-ink-muted mt-1">{hint}</p>}
    </div>
  );
}

export function DataPreviewTable({ preview }: { preview: DsPreview }) {
  return (
    <div className="overflow-auto border border-rule bg-paper-raised">
      <table className="w-full border-collapse text-small">
        <thead className="sticky top-0 bg-paper-sunken">
          <tr>
            {preview.columns.map((column) => (
              <th key={column} className="border-b border-rule px-2 py-1.5 text-left font-mono font-medium whitespace-nowrap">
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {preview.rows.map((row, rowIndex) => (
            <tr key={rowIndex} className="border-b border-rule last:border-0">
              {row.map((value, columnIndex) => (
                <td key={columnIndex} className="px-2 py-1 font-mono text-caption whitespace-nowrap">
                  {value === null || value === "" ? <span className="text-ink-muted">—</span> : String(value)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="border-t border-rule px-2 py-1 text-caption text-ink-muted">
        Showing {preview.returned.toLocaleString()} of {preview.total_rows.toLocaleString()} rows
        {preview.truncated ? " (preview only; the analysis reads the stored version)" : ""}.
      </p>
    </div>
  );
}

export function CodeEditor({
  label,
  value,
  onChange,
  rows = 12,
  readOnly = false,
}: {
  label: string;
  value: string;
  onChange?: (value: string) => void;
  rows?: number;
  readOnly?: boolean;
}) {
  return (
    <label className="block">
      <span className="field-label mb-2 block">{label}</span>
      <textarea
        value={value}
        onChange={(event) => onChange?.(event.target.value)}
        readOnly={readOnly}
        rows={rows}
        spellCheck={false}
        className="w-full border border-rule-strong bg-[#1E1B18] p-3 font-mono text-[13px] leading-6 text-[#EDE8DF] focus:outline-none focus:ring-2 focus:ring-primary"
      />
    </label>
  );
}

export function JsonBlock({ value, label = "Result" }: { value: unknown; label?: string }) {
  return (
    <details className="border border-rule bg-paper-raised p-3">
      <summary className="cursor-pointer text-small">{label}</summary>
      <pre className="mt-2 max-h-96 overflow-auto text-caption">{JSON.stringify(value, null, 2)}</pre>
    </details>
  );
}

export default function WorkspaceFrame({
  title,
  description,
  actions,
  children,
  requireProject = true,
}: {
  title: string;
  description: string;
  actions?: React.ReactNode;
  children: React.ReactNode;
  requireProject?: boolean;
}) {
  const {
    projects,
    project,
    dataset,
    datasets,
    version,
    versions,
    loading,
    error,
    selectProject,
    selectDataset,
    selectVersion,
    refreshWorkspace,
  } = useDataScience();
  const [refreshing, setRefreshing] = useState(false);

  const refresh = async () => {
    setRefreshing(true);
    try {
      await refreshWorkspace();
    } finally {
      setRefreshing(false);
    }
  };

  return (
    <div className="p-5 sm:p-8">
      <header className="border-b border-rule pb-5 mb-6">
        <p className="field-label mb-2">Data Science Studio</p>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-h1 mb-2">{title}</h1>
            <p className="text-small text-ink-muted max-w-measure">{description}</p>
          </div>
          {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
        </div>
      </header>

      <section aria-label="Workspace selection" className="grid sm:grid-cols-3 gap-3 mb-6">
        <label className="block">
          <span className="field-label mb-1 block">Project</span>
          <select
            value={project?.id ?? ""}
            onChange={(event) => void selectProject(event.target.value || null)}
            className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"
          >
            <option value="">No project selected</option>
            {projects.map((entry) => (
              <option key={entry.id} value={entry.id}>{entry.name}</option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className="field-label mb-1 block">Dataset</span>
          <select
            value={dataset?.id ?? ""}
            onChange={(event) => void selectDataset(event.target.value || null)}
            className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"
            disabled={!datasets.length}
          >
            <option value="">No dataset</option>
            {datasets.map((entry) => (
              <option key={entry.id} value={entry.id}>{entry.name} · {entry.version_count} version{entry.version_count === 1 ? "" : "s"}</option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className="field-label mb-1 block">Dataset version</span>
          <select
            value={version?.id ?? ""}
            onChange={(event) => selectVersion(event.target.value || null)}
            className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"
            disabled={!versions.length}
          >
            {versions.map((entry) => (
              <option key={entry.id} value={entry.id}>
                v{entry.version} · {entry.row_count.toLocaleString()} rows × {entry.column_count} cols
              </option>
            ))}
          </select>
        </label>
      </section>

      <div className="flex flex-wrap items-center gap-3 mb-6 text-caption text-ink-muted">
        {project ? (
          <>
            <span>{project.dataset_count} dataset{project.dataset_count === 1 ? "" : "s"}</span>
            <span aria-hidden="true">·</span>
            <span>{project.analysis_count} analyses</span>
            <span aria-hidden="true">·</span>
            <span>{project.report_count} reports</span>
          </>
        ) : (
          <span>Create a project to begin. Anonymous work is kept with this browser session.</span>
        )}
        {version && (
          <>
            <span aria-hidden="true">·</span>
            <a href={dataScience.versionDownloadUrl(version.id)} className="underline">Download this version (CSV)</a>
            <span aria-hidden="true">·</span>
            <span className="font-mono" title={version.checksum}>sha256 {version.checksum.slice(0, 12)}…</span>
          </>
        )}
        <button type="button" onClick={() => void refresh()} className="btn btn-secondary ml-auto" disabled={!project || refreshing}>
          {refreshing ? "Refreshing…" : "Refresh workspace"}
        </button>
      </div>

      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {loading && !project && <DsLoading label="Loading your Data Science workspace…" />}
      {children}
      {requireProject && !project && !loading && (
        <div className="mt-6">
          <DsEmpty
            title="No Data Science project yet"
            action={<Link to="/app/datascience/projects" className="btn btn-primary">Create or open a project</Link>}
          >
            A project holds datasets, immutable versions, analyses, saved charts and reports. It can be shared with the Traditional ML workbench without copying the file.
          </DsEmpty>
        </div>
      )}
    </div>
  );
}