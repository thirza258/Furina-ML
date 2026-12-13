import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";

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
import type { DsDashboard } from "../../interface/DataScienceTypes";

const TOOLS = [
  { path: "/app/datascience/explorer", title: "Data Explorer", detail: "Import, profile and version a table." },
  { path: "/app/datascience/eda", title: "EDA workspace", detail: "Distributions, relationships and an automatic report." },
  { path: "/app/datascience/statistics", title: "Statistical workbench", detail: "Descriptive statistics, distributions, tests and power." },
  { path: "/app/datascience/visualization", title: "Visualization studio", detail: "Build and save publication-ready charts." },
  { path: "/app/datascience/wrangling", title: "Data wrangling", detail: "Turn a recipe into a new immutable version." },
  { path: "/app/datascience/python-lab", title: "Python Lab", detail: "Run code against a version in an isolated sandbox." },
  { path: "/app/datascience/reports", title: "Reports & insights", detail: "Compose a reproducible analytical report." },
  { path: "/app/datascience/experiments", title: "Experiments", detail: "Track alternative analyses and compare actual results." },
];

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The dashboard could not be loaded.");
}

export default function DataScienceDashboard() {
  const { project, version, refreshProjects } = useDataScience();
  const [summary, setSummary] = useState<DsDashboard | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  usePageSeo({
    title: "Data Science Studio — Explore, analyse and report",
    description: "Projects, datasets, exploratory analysis, statistical tests, visualization, wrangling, Python and reproducible reports.",
    path: "/app/datascience",
  });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setSummary(await dataScience.dashboard());
    } catch (caught) {
      setError(detail(caught));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load, project?.id]);

  return (
    <WorkspaceFrame
      title="Data Science Studio"
      description="Explore what happened, why it happened, and what the evidence supports — on your own datasets, with every result tied to an immutable version."
      actions={
        <>
          <Link to="/app/datascience/projects" className="btn btn-primary">New project</Link>
          <Link to="/app/datascience/academy" className="btn btn-secondary">Open the Academy</Link>
        </>
      }
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {loading && !summary && <DsLoading label="Loading the Studio overview…" />}

      {summary && (
        <>
          <section className="grid sm:grid-cols-2 lg:grid-cols-5 gap-5 mb-8" aria-label="Workspace totals">
            <Metric label="Projects" value={summary.projects} />
            <Metric label="Datasets" value={summary.datasets} hint={`${summary.versions} immutable versions`} />
            <Metric label="Analyses" value={summary.analyses} hint="Executed against stored versions" />
            <Metric label="Reports" value={summary.reports} />
            {version ? (
              <Metric label="Active version" value={`v${version.version}`} hint={`${version.row_count.toLocaleString()} rows × ${version.column_count} columns`} />
            ) : (
              <Metric label="Active version" value="—" hint="Choose a dataset in a workspace tool" />
            )}
          </section>

          <section className="grid lg:grid-cols-[2fr_1fr] gap-8 mb-10">
            <div>
              <h2 className="panel-title">Continue where you left off</h2>
              {summary.recent_projects.length === 0 ? (
                <DsEmpty
                  title="Start with a project"
                  action={<Link to="/app/datascience/projects" className="btn btn-primary">Create a project</Link>}
                >
                  A project groups datasets, transformations, analyses, charts and reports. Ten ready-made templates provide a research question and an analysis plan.
                </DsEmpty>
              ) : (
                <ul className="divide-y divide-rule">
                  {summary.recent_projects.map((entry) => (
                    <li key={entry.id} className="py-4 flex flex-wrap items-start justify-between gap-3">
                      <div>
                        <h3 className="text-h3"><Link to="/app/datascience/explorer">{entry.name}</Link></h3>
                        <p className="text-small text-ink-muted mt-1 max-w-measure">{entry.research_question || entry.description || "No research question recorded yet."}</p>
                        <p className="text-caption text-ink-muted mt-1">{entry.dataset_count} datasets · {entry.analysis_count} analyses · {entry.report_count} reports</p>
                      </div>
                      <Link to="/app/datascience/explorer" className="btn btn-secondary">Open project</Link>
                    </li>
                  ))}
                </ul>
              )}
            </div>
            <aside className="space-y-6">
              <section className="callout">
                <h2 className="text-h3 mb-3">Capabilities</h2>
                <p className="text-small mb-2"><span className="field-label">Import</span> {summary.capabilities.formats.join(" ")}</p>
                <p className="text-small mb-2"><span className="field-label">Python Lab</span> {summary.capabilities.python_lab === "bubblewrap" ? "Isolated with bubblewrap" : summary.capabilities.python_lab === "reduced" ? "Reduced sandbox" : "Unavailable"}</p>
                <p className="text-small"><span className="field-label">Assistant</span> {summary.capabilities.assistant ? "Configured" : "Not configured"}</p>
              </section>
              <section className="border-t border-rule pt-4">
                <h2 className="panel-title">Recent analyses</h2>
                {summary.recent_analyses.length === 0 ? (
                  <p className="text-small text-ink-muted">No analysis has run yet. Start with the Data Explorer and then open the EDA workspace.</p>
                ) : (
                  <ul className="space-y-2 text-small">
                    {summary.recent_analyses.map((entry) => (
                      <li key={entry.id} className="flex justify-between gap-2">
                        <span className="capitalize">{entry.analysis_type.replace(/_/g, " ")}</span>
                        <span className="text-ink-muted tabular">{entry.status} · {entry.duration_ms} ms</span>
                      </li>
                    ))}
                  </ul>
                )}
              </section>
              <section className="border-t border-rule pt-4">
                <h2 className="panel-title">Datasets</h2>
                {summary.recent_datasets.length === 0 ? (
                  <p className="text-small text-ink-muted">No datasets yet.</p>
                ) : (
                  <ul className="space-y-2 text-small">
                    {summary.recent_datasets.map((entry) => (
                      <li key={entry.id}>
                        <Link to="/app/datascience/explorer" className="text-ink">{entry.name}</Link>
                        <span className="text-ink-muted"> · {entry.source_format} · {entry.version_count} version{entry.version_count === 1 ? "" : "s"}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            </aside>
          </section>

          <section aria-labelledby="studio-tools-title">
            <h2 id="studio-tools-title" className="panel-title">Studio tools</h2>
            <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-x-6 gap-y-6">
              {TOOLS.map((tool) => (
                <Link key={tool.path} to={tool.path} className="block border-t-2 border-primary pt-3 no-underline group">
                  <h3 className="text-h3 text-ink group-hover:text-primary transition-colors">{tool.title}</h3>
                  <p className="text-small text-ink-muted mt-1">{tool.detail}</p>
                </Link>
              ))}
            </div>
          </section>

          <section className="mt-10 border-t border-rule pt-6 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-h3">Learn the method behind the tool</h2>
              <p className="text-small text-ink-muted max-w-measure">Fifty courses from first definitions to research-grade methods, each with knowledge checks, a notebook and an examination. Four learning paths and ten practical labs connect them.</p>
            </div>
            <button type="button" className="btn btn-secondary" onClick={() => { void refreshProjects(); void load(); }}>Refresh overview</button>
            <Link to="/app/datascience/academy" className="btn btn-primary">Browse 50 courses</Link>
          </section>
        </>
      )}
    </WorkspaceFrame>
  );
}