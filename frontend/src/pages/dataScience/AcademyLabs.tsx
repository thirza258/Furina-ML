import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";

import AcademyNav from "../../components/dataScience/AcademyNav";
import AcademyNotebookLinks from "../../components/dataScience/AcademyNotebookLinks";
import WorkspaceFrame, { DsNotice } from "../../components/dataScience/WorkspaceFrame";
import { useAuth } from "../../context/authContext";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsLab, DsSubmission } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The laboratory could not be loaded.");
}

export default function AcademyLabs() {
  const { labId } = useParams();
  const { session } = useAuth();
  const [labs, setLabs] = useState<DsLab[]>([]);
  const [lab, setLab] = useState<DsLab | null>(null);
  const [summary, setSummary] = useState("");
  const [links, setLinks] = useState("");
  const [submission, setSubmission] = useState<DsSubmission | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  usePageSeo({
    title: lab ? `${lab.title} — Data Science labs` : "Data Science laboratories — Furina ML",
    description: "Ten practical laboratories: EDA, statistical testing, experimental design, causal inference, time series, geospatial, data engineering, research reproduction, large datasets and business intelligence.",
    path: labId ? `/app/datascience/academy/labs/${labId}` : "/app/datascience/academy/labs",
  });

  useEffect(() => {
    let cancelled = false;
    void dataScience.labs().then(
      (response) => { if (!cancelled) setLabs(response.results); },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!labId) { setLab(null); return; }
    let cancelled = false;
    void dataScience.lab(labId).then(
      (response) => { if (!cancelled) { setLab(response); setSubmission(null); } },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, [labId]);

  const submit = async () => {
    if (!lab) return;
    setBusy(true); setError(null);
    try {
      setSubmission(await dataScience.submitLab(lab.id, { title: lab.title, payload: { summary, links: links.split(/[\n,]+/).map((entry) => entry.trim()).filter(Boolean) } }));
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  return (
    <WorkspaceFrame
      title={lab?.title ?? "Practical laboratories"}
      description={lab ? `${lab.level} · about ${Math.round(lab.minutes / 60)} hours` : "Independent investigations that combine methods from several courses. Each lab states its problem, dataset, methodology, deliverables and evaluation criteria."}
      actions={lab ? <Link to="/app/datascience/academy/labs" className="btn btn-secondary">All labs</Link> : undefined}
      requireProject={false}
    >
      <AcademyNav />
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {!labId && (
        <div className="grid lg:grid-cols-2 gap-x-8 gap-y-8">
          {labs.map((entry) => (
            <article key={entry.id} className="border-t-2 border-primary pt-4">
              <p className="field-label mb-1">{entry.level}</p>
              <h2 className="text-h2 mb-2"><Link to={`/app/datascience/academy/labs/${entry.id}`} className="text-ink no-underline">{entry.title}</Link></h2>
              <p className="text-small mb-2">{entry.problem}</p>
              <p className="text-caption text-ink-muted">{entry.dataset}</p>
              <Link to={`/app/datascience/academy/labs/${entry.id}`} className="btn btn-secondary mt-3">Open laboratory</Link>
            </article>
          ))}
        </div>
      )}
      {lab && (
        <div className="grid lg:grid-cols-[1.5fr_1fr] gap-8">
          <article>
            <section className="mb-6"><h2 className="panel-title">Problem statement</h2><p className="text-body">{lab.problem}</p><p className="text-small mt-2"><span className="field-label">Dataset</span> {lab.dataset}</p></section>
            <section className="mb-6"><h2 className="panel-title">Learning objectives</h2><ul className="list-disc pl-5 text-small space-y-1">{lab.objectives.map((item) => <li key={item}>{item}</li>)}</ul></section>
            <section className="mb-6"><h2 className="panel-title">Requirements</h2><ul className="list-disc pl-5 text-small space-y-1">{lab.requirements.map((item) => <li key={item}>{item}</li>)}</ul></section>
            <section className="mb-6"><h2 className="panel-title">Suggested methodology</h2><ol className="list-decimal pl-5 text-small space-y-1">{lab.methodology.map((item) => <li key={item}>{item}</li>)}</ol></section>
            <section className="mb-6"><h2 className="panel-title">Evaluation criteria</h2><ul className="list-disc pl-5 text-small space-y-1">{lab.evaluation.map((item) => <li key={item}>{item}</li>)}</ul></section>
            <section className="mb-6"><h2 className="panel-title">Extension challenges</h2><ul className="list-disc pl-5 text-small space-y-1">{lab.extensions.map((item) => <li key={item}>{item}</li>)}</ul></section>
          </article>
          <aside>
            <section className="callout mb-6">
              <h2 className="text-h3 mb-2">Expected deliverables</h2>
              <ul className="list-disc pl-5 text-small space-y-1">{lab.deliverables.map((item) => <li key={item}>{item}</li>)}</ul>
            </section>
            <AcademyNotebookLinks path={lab.starter_notebook} title={`${lab.title} starter notebook`} />
            <section className="border-t border-rule pt-4">
              <h2 className="panel-title">Submit the laboratory</h2>
              {session?.authenticated ? (
                <div className="space-y-2">
                  <label className="block"><span className="field-label mb-1 block">Summary of method and findings</span><textarea value={summary} onChange={(event) => setSummary(event.target.value)} rows={5} className="w-full border border-rule-strong bg-paper-raised p-2 text-small" /></label>
                  <label className="block"><span className="field-label mb-1 block">Links to deliverables</span><textarea value={links} onChange={(event) => setLinks(event.target.value)} rows={3} className="w-full border border-rule-strong bg-paper-raised p-2 text-small" placeholder="One URL per line" /></label>
                  <button type="button" className="btn btn-primary" onClick={() => void submit()} disabled={busy || !summary.trim()}>Record submission</button>
                  {submission && <DsNotice tone="success">Submission recorded with status “{submission.status}”. It is reviewed against the rubric; the platform does not pretend to auto-grade written work.</DsNotice>}
                </div>
              ) : <p className="text-small"><Link to={`/login?next=/app/datascience/academy/labs/${lab.id}`}>Sign in</Link> to submit a laboratory for review.</p>}
            </section>
          </aside>
        </div>
      )}
    </WorkspaceFrame>
  );
}