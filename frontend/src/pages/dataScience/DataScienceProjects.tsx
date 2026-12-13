import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import WorkspaceFrame, { DsEmpty, DsNotice } from "../../components/dataScience/WorkspaceFrame";
import { useDataScience } from "../../context/dataScienceContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsTemplate } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The request failed.");
}

export default function DataScienceProjects() {
  const { projects, project, refreshProjects, selectProject } = useDataScience();
  const navigate = useNavigate();
  const [templates, setTemplates] = useState<DsTemplate[]>([]);
  const [name, setName] = useState("");
  const [question, setQuestion] = useState("");
  const [description, setDescription] = useState("");
  const [templateSlug, setTemplateSlug] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  usePageSeo({
    title: "Data Science projects — Furina ML",
    description: "Create a research project or start from a ready-made analytical template.",
    path: "/app/datascience/projects",
  });

  useEffect(() => {
    let cancelled = false;
    void dataScience.listTemplates().then(
      (response) => { if (!cancelled) setTemplates(response.results); },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, []);

  const applyTemplate = (template: DsTemplate) => {
    setTemplateSlug(template.slug);
    setName(template.name);
    setQuestion(template.research_question);
    setDescription(template.description);
  };

  const create = async () => {
    if (!name.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const response = await dataScience.createProject({
        name: name.trim(),
        description: description.trim(),
        research_question: question.trim(),
        template_slug: templateSlug,
      });
      await refreshProjects();
      await selectProject(response.project.id);
      setName("");
      setQuestion("");
      setDescription("");
      setTemplateSlug("");
      navigate("/app/datascience/explorer");
    } catch (caught) {
      setError(detail(caught));
    } finally {
      setBusy(false);
    }
  };

  const remove = async (id: string) => {
    if (!window.confirm("Delete this project, its dataset versions, charts and reports? This cannot be undone.")) return;
    setBusy(true);
    setError(null);
    try {
      await dataScience.deleteProject(id);
      await refreshProjects();
    } catch (caught) {
      setError(detail(caught));
    } finally {
      setBusy(false);
    }
  };

  return (
    <WorkspaceFrame
      title="Projects"
      description="A project is the container for one investigation: datasets and their versions, transformations, analyses, saved charts, experiments and reports."
    >
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}

      <div className="grid lg:grid-cols-[1.2fr_1fr] gap-8 mb-10">
        <section>
          <h2 className="panel-title">Create a project</h2>
          <div className="space-y-4">
            <label className="block">
              <span className="field-label mb-1 block">Name</span>
              <input value={name} onChange={(event) => setName(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-3 text-small" placeholder="e.g. Retention investigation" />
            </label>
            <label className="block">
              <span className="field-label mb-1 block">Research question</span>
              <textarea value={question} onChange={(event) => setQuestion(event.target.value)} rows={3} className="w-full border border-rule-strong bg-paper-raised px-3 py-2 text-small" placeholder="State the question, the population and the decision it informs." />
            </label>
            <label className="block">
              <span className="field-label mb-1 block">Description</span>
              <textarea value={description} onChange={(event) => setDescription(event.target.value)} rows={2} className="w-full border border-rule-strong bg-paper-raised px-3 py-2 text-small" placeholder="Optional context for collaborators." />
            </label>
            <label className="block">
              <span className="field-label mb-1 block">Template</span>
              <select value={templateSlug} onChange={(event) => {
                setTemplateSlug(event.target.value);
                const template = templates.find((entry) => entry.slug === event.target.value);
                if (template) applyTemplate(template);
              }} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small">
                <option value="">Blank project</option>
                {templates.map((template) => <option key={template.slug} value={template.slug}>{template.name}</option>)}
              </select>
            </label>
            <button type="button" className="btn btn-primary" onClick={() => void create()} disabled={busy || !name.trim()}>
              {busy ? "Creating…" : "Create project and open Explorer"}
            </button>
          </div>
        </section>

        <aside>
          <h2 className="panel-title">Project templates</h2>
          <p className="text-small text-ink-muted mb-4">Templates supply a research question, an analysis plan and a caveat. They do not fabricate results.</p>
          <div className="space-y-3 max-h-[30rem] overflow-auto pr-1">
            {templates.map((template) => (
              <button key={template.slug} type="button" onClick={() => applyTemplate(template)} className="block w-full border border-rule bg-paper-raised p-3 text-left hover:bg-paper-sunken">
                <span className="font-serif text-body text-ink">{template.name}</span>
                <span className="block text-caption text-ink-muted mt-1">{template.description}</span>
              </button>
            ))}
          </div>
        </aside>
      </div>

      <section aria-labelledby="project-list-title">
        <h2 id="project-list-title" className="panel-title">Your projects</h2>
        {projects.length === 0 ? (
          <DsEmpty title="No projects yet">Create one above, or start from a template. Anonymous projects are kept with this browser session; signing in stores them with your account.</DsEmpty>
        ) : (
          <div className="grid md:grid-cols-2 gap-x-8 gap-y-6">
            {projects.map((entry) => (
              <article key={entry.id} className="border-t-2 border-primary pt-4 flex flex-col">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h3 className="text-h3">{entry.name}</h3>
                    <p className="text-small text-ink-muted mt-1">{entry.research_question || entry.description || "No research question recorded."}</p>
                  </div>
                  {entry.id === project?.id && <span className="field-label">Active</span>}
                </div>
                <p className="text-caption text-ink-muted mt-3">{entry.dataset_count} datasets · {entry.analysis_count} analyses · {entry.visualization_count} charts · {entry.report_count} reports</p>
                <div className="mt-4 flex flex-wrap gap-2">
                  <button type="button" className="btn btn-primary" onClick={() => { void selectProject(entry.id).then(() => navigate("/app/datascience/explorer")); }}>Open</button>
                  <Link to="/app/datascience/reports" className="btn btn-secondary">Reports</Link>
                  <button type="button" className="btn btn-secondary" onClick={() => void remove(entry.id)} disabled={busy}>Delete</button>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>
    </WorkspaceFrame>
  );
}