import { useCallback, useEffect, useState } from "react";

import ChartCanvas from "../../components/dataScience/ChartCanvas";
import WorkspaceFrame, {
  DsEmpty,
  DsNotice,
  JsonBlock,
} from "../../components/dataScience/WorkspaceFrame";
import { useDataScience } from "../../context/dataScienceContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsChartOutput, DsReport, DsReportSection } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The request failed.");
}

const INCLUDES = [
  { id: "overview", label: "Dataset overview" },
  { id: "quality", label: "Data quality" },
  { id: "statistics", label: "Statistical analyses" },
  { id: "charts", label: "Saved visualizations" },
  { id: "references", label: "Reproducibility references" },
];

const FORMATS = ["html", "markdown", "pdf", "docx", "ipynb"];

export default function DataScienceReports() {
  const { project, version } = useDataScience();
  const [reports, setReports] = useState<DsReport[]>([]);
  const [selected, setSelected] = useState<DsReport | null>(null);
  const [title, setTitle] = useState("");
  const [summary, setSummary] = useState("");
  const [include, setInclude] = useState<string[]>(INCLUDES.map((item) => item.id));
  const [format, setFormat] = useState("html");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [editingSummary, setEditingSummary] = useState("");

  usePageSeo({
    title: "Reports & insights — reproducible analytical reports | Furina ML",
    description: "Compose reports from executed analyses and saved charts, with references to dataset versions and export to HTML, Markdown, PDF, DOCX and Jupyter Notebook.",
    path: "/app/datascience/reports",
  });

  const load = useCallback(async () => {
    if (!project) { setReports([]); return; }
    try {
      const response = await dataScience.listReports(project.id);
      setReports(response.results);
    } catch (caught) { setError(detail(caught)); }
  }, [project]);

  useEffect(() => { void load(); }, [load]);

  const open = async (id: string) => {
    setError(null);
    try {
      const report = await dataScience.getReport(id);
      setSelected(report);
      const existing = report.content.sections.find((section) => section.id === "executive-summary");
      setEditingSummary(existing?.body ?? "");
    } catch (caught) { setError(detail(caught)); }
  };

  const create = async () => {
    if (!project) return;
    setBusy(true); setError(null);
    try {
      const report = await dataScience.createReport({
        project: project.id,
        title: title.trim() || undefined,
        version: version?.id,
        include,
        export_format: format,
      });
      if (summary.trim()) {
        const sections: DsReportSection[] = [
          { id: "executive-summary", title: "Executive summary", body: summary.trim() },
          ...report.content.sections,
        ];
        const updated = await dataScience.updateReport(report.id, {
          content: { ...report.content, sections },
        });
        setSelected(updated);
      } else {
        setSelected(report);
      }
      setTitle("");
      setSummary("");
      await load();
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const saveSummary = async () => {
    if (!selected) return;
    setBusy(true); setError(null);
    try {
      const sections = selected.content.sections.filter((section) => section.id !== "executive-summary");
      const nextSections: DsReportSection[] = editingSummary.trim()
        ? [{ id: "executive-summary", title: "Executive summary", body: editingSummary.trim() }, ...sections]
        : sections;
      const updated = await dataScience.updateReport(selected.id, { content: { ...selected.content, sections: nextSections } });
      setSelected(updated);
      await load();
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const remove = async (id: string) => {
    if (!window.confirm("Delete this report and its exported file?")) return;
    setError(null);
    try {
      await dataScience.deleteReport(id);
      if (selected?.id === id) setSelected(null);
      await load();
    } catch (caught) { setError(detail(caught)); }
  };

  return (
    <WorkspaceFrame
      title="Reports & insights"
      description="An analytical report keeps its dataset version, transformations and analysis runs together so a finding can be reproduced rather than merely believed."
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {!project && <DsEmpty title="Choose a project">Reports belong to a project and cite its stored versions and analyses. Create a project first.</DsEmpty>}
      {project && (
        <div className="grid xl:grid-cols-[20rem_minmax(0,1fr)] gap-8">
          <aside>
            <h2 className="panel-title">Create a report</h2>
            <div className="space-y-3">
              <label className="block"><span className="field-label mb-1 block">Title</span><input value={title} onChange={(event) => setTitle(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small" placeholder="Optional; a default is generated" /></label>
              <label className="block"><span className="field-label mb-1 block">Executive summary</span><textarea value={summary} onChange={(event) => setSummary(event.target.value)} rows={4} className="w-full border border-rule-strong bg-paper-raised p-2 text-small" placeholder="State the question, the main finding and the decision it informs. Do not claim more than the evidence supports." /></label>
              <fieldset><legend className="field-label mb-1">Include</legend>{INCLUDES.map((item) => <label key={item.id} className="flex items-center gap-2 text-small"><input type="checkbox" checked={include.includes(item.id)} onChange={(event) => setInclude((current) => event.target.checked ? [...current, item.id] : current.filter((entry) => entry !== item.id))} className="accent-primary" />{item.label}</label>)}</fieldset>
              <label className="block"><span className="field-label mb-1 block">Export format</span><select value={format} onChange={(event) => setFormat(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">{FORMATS.map((entry) => <option key={entry}>{entry}</option>)}</select></label>
              <button type="button" className="btn btn-primary w-full" onClick={() => void create()} disabled={busy}>{busy ? "Generating…" : "Generate report"}</button>
              <p className="text-caption text-ink-muted">Generation uses the latest completed analyses and saved charts. A report with no analyses will say so rather than invent findings.</p>
            </div>
            <h2 className="panel-title mt-8">Reports</h2>
            {reports.length === 0 ? <p className="text-small text-ink-muted">No reports yet.</p> : (
              <ul className="divide-y divide-rule">
                {reports.map((report) => (
                  <li key={report.id} className="py-2 text-small">
                    <button type="button" className="text-left underline" onClick={() => void open(report.id)}>{report.title}</button>
                    <p className="text-caption text-ink-muted">{report.export_format} · {new Date(report.updated_at).toLocaleString()}</p>
                  </li>
                ))}
              </ul>
            )}
          </aside>

          <div className="min-w-0">
            {!selected && <DsEmpty title="Open or create a report">The report viewer shows each section, its export formats and the identifiers needed to reproduce it.</DsEmpty>}
            {selected && (
              <article>
                <header className="border-b border-rule pb-4 mb-5">
                  <h2 className="text-h2 mb-2">{selected.title}</h2>
                  <p className="text-small text-ink-muted">Generated from project data; format {selected.export_format}.</p>
                  <div className="flex flex-wrap gap-2 mt-3">
                    {FORMATS.map((entry) => <a key={entry} href={dataScience.reportExportUrl(selected.id, entry)} className="btn btn-secondary">{entry.toUpperCase()}</a>)}
                    <button type="button" className="btn btn-secondary" onClick={() => void remove(selected.id)}>Delete</button>
                  </div>
                </header>
                <section className="mb-6">
                  <h3 className="panel-title">Executive summary</h3>
                  <textarea value={editingSummary} onChange={(event) => setEditingSummary(event.target.value)} rows={4} className="w-full border border-rule-strong bg-paper-raised p-2 text-small mb-2" placeholder="Add a short summary. It will be saved into the report content." />
                  <button type="button" className="btn btn-secondary" onClick={() => void saveSummary()} disabled={busy}>Save summary</button>
                </section>
                {selected.content.sections.filter((section) => section.id !== "executive-summary").map((section) => (
                  <section key={section.id ?? section.title} className="border-t border-rule pt-4 mb-6">
                    <h3 className="text-h3 mb-2">{section.title}</h3>
                    {section.body && (typeof section.body === "string" ? section.body : JSON.stringify(section.body)).split("\n\n").map((paragraph, index) => <p key={index} className="text-small mb-2">{paragraph}</p>)}
                    {section.table && (
                      <div className="overflow-auto"><table className="w-full text-small"><thead><tr className="border-b border-rule">{section.table.columns.map((column) => <th key={column} className="py-1 text-left">{column}</th>)}</tr></thead><tbody>{section.table.rows.map((row, rowIndex) => <tr key={rowIndex} className="border-b border-rule">{row.map((value, columnIndex) => <td key={columnIndex} className="py-1 tabular">{String(value)}</td>)}</tr>)}</tbody></table></div>
                    )}
                    {section.chart && (() => {
                      const chart = section.chart as unknown as {
                        title?: string;
                        chart_type?: string;
                        data?: DsChartOutput["data"];
                        configuration?: Record<string, unknown>;
                        notes?: string;
                      };
                      if (!chart.data) {
                        return <p className="text-small text-ink-muted">Chart: {chart.title ?? "saved chart"}. Open the Visualization Studio for the interactive version.</p>;
                      }
                      return (
                        <ChartCanvas
                          height={380}
                          chart={{
                            chart_type: chart.chart_type ?? "bar",
                            title: chart.title ?? "Saved chart",
                            configuration: chart.configuration ?? {},
                            data: chart.data,
                            notes: chart.notes ? [chart.notes] : [],
                          }}
                        />
                      );
                    })()}
                    {section.analysis && <JsonBlock value={section.analysis} label="Executed analysis payload" />}
                  </section>
                ))}
                <section className="border-t border-rule pt-4">
                  <h3 className="text-h3 mb-2">Reproducibility references</h3>
                  <JsonBlock value={selected.references} label="Dataset versions, analyses and charts cited" />
                  <p className="text-caption text-ink-muted mt-2">The exported notebook includes these identifiers and the analysis configuration so the work can be rerun.</p>
                </section>
              </article>
            )}
          </div>
        </div>
      )}
    </WorkspaceFrame>
  );
}