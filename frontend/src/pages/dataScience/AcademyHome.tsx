import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import AcademyNav from "../../components/dataScience/AcademyNav";
import WorkspaceFrame, { DsNotice } from "../../components/dataScience/WorkspaceFrame";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type {
  DsAcademyCatalogue,
  DsCertification,
  DsCourseSummary,
  DsLab,
  DsLearningPath,
  DsSpecialization,
} from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The Academy could not be loaded.");
}

const LEVEL_LABEL: Record<string, string> = {
  Fundamental: "Beginner",
  Intermediate: "Intermediate",
  Advanced: "Advanced",
  Expert: "Hard / Expert",
};

const TABS = ["Courses", "Learning paths", "Labs", "Specializations", "Certificates"] as const;
type Tab = (typeof TABS)[number];

export default function AcademyHome() {
  const [tab, setTab] = useState<Tab>("Courses");
  const [catalogue, setCatalogue] = useState<DsAcademyCatalogue | null>(null);
  const [courses, setCourses] = useState<DsCourseSummary[]>([]);
  const [paths, setPaths] = useState<DsLearningPath[]>([]);
  const [labs, setLabs] = useState<DsLab[]>([]);
  const [specializations, setSpecializations] = useState<DsSpecialization[]>([]);
  const [certifications, setCertifications] = useState<DsCertification[]>([]);
  const [level, setLevel] = useState("");
  const [track, setTrack] = useState("");
  const [query, setQuery] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  usePageSeo({
    title: "Data Science Academy — 55 courses, four levels | Furina ML",
    description: "A complete data science and machine learning curriculum from first definitions to research-grade methods: 55 courses, 618 lessons, learning paths, labs, examinations and capstones.",
    path: "/app/datascience/academy",
  });

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      setLoading(true);
      try {
        const [summary, courseList, pathList, labList, specializationList, certificationList] = await Promise.all([
          dataScience.academyCatalogue(),
          dataScience.academyCourses(),
          dataScience.paths(),
          dataScience.labs(),
          dataScience.specializations(),
          dataScience.certifications(),
        ]);
        if (cancelled) return;
        setCatalogue(summary);
        setCourses(courseList.results);
        setPaths(pathList.results);
        setLabs(labList.results);
        setSpecializations(specializationList.results);
        setCertifications(certificationList.results);
      } catch (caught) {
        if (!cancelled) setError(detail(caught));
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    let cancelled = false;
    void dataScience.academyCourses({ level: level || undefined, track: track || undefined, q: query || undefined }).then(
      (response) => { if (!cancelled) setCourses(response.results); },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, [level, query, track]);

  return (
    <WorkspaceFrame
      title="Data Science Academy"
      description="Fifty courses across four levels, each with explicit prerequisites, lessons and knowledge checks, an examination, a notebook and — where appropriate — a capstone. Progress is not the same as expertise; the platform says so everywhere."
      actions={<Link to="/app/datascience/academy/progress" className="btn btn-secondary">My progress</Link>}
      requireProject={false}
    >
      <AcademyNav />
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {catalogue && (
        <section className="grid sm:grid-cols-2 lg:grid-cols-5 gap-4 mb-8" aria-label="Academy totals">
          <div className="border-t-2 border-primary pt-2"><p className="field-label">Courses</p><p className="font-serif text-h3">{catalogue.course_count}</p></div>
          <div className="border-t-2 border-primary pt-2"><p className="field-label">Lessons</p><p className="font-serif text-h3">{catalogue.lesson_count}</p></div>
          <div className="border-t-2 border-primary pt-2"><p className="field-label">Learning paths</p><p className="font-serif text-h3">{catalogue.paths}</p></div>
          <div className="border-t-2 border-primary pt-2"><p className="field-label">Labs</p><p className="font-serif text-h3">{catalogue.labs}</p></div>
          <div className="border-t-2 border-primary pt-2"><p className="field-label">Certificates</p><p className="font-serif text-h3">{catalogue.certifications}</p></div>
        </section>
      )}

      <div className="flex flex-wrap gap-1 border-b border-rule mb-6" role="tablist" aria-label="Academy sections">
        {TABS.map((entry) => <button key={entry} type="button" role="tab" aria-selected={tab === entry} onClick={() => setTab(entry)} className={`min-h-11 px-3 text-small border-b-2 -mb-px ${tab === entry ? "border-primary font-medium" : "border-transparent text-ink-muted"}`}>{entry}</button>)}
      </div>

      {tab === "Courses" && (
        <>
          <section className="mb-6 grid sm:grid-cols-2 xl:grid-cols-[2fr_1fr_1fr] gap-3">
            <label className="block"><span className="field-label mb-1 block">Search courses and lesson topics</span><input type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Try causal, SQL, survival, Bayesian…" className="w-full min-h-11 border border-rule-strong bg-paper-raised px-3 text-small" /></label>
            <label className="block"><span className="field-label mb-1 block">Level</span><select value={level} onChange={(event) => setLevel(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">All levels</option>{Object.keys(LEVEL_LABEL).map((entry) => <option key={entry} value={entry}>{LEVEL_LABEL[entry]}</option>)}</select></label>
            <label className="block"><span className="field-label mb-1 block">Track</span><select value={track} onChange={(event) => setTrack(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-2 text-small"><option value="">All tracks</option>{(catalogue?.tracks ?? []).map((entry) => <option key={entry}>{entry}</option>)}</select></label>
          </section>
          <p className="text-small text-ink-muted mb-4" role="status">{courses.length} of {catalogue?.course_count ?? 55} courses shown.</p>
          {loading && <p className="text-small text-ink-muted" role="status">Loading the Academy…</p>}
          <div className="grid lg:grid-cols-2 gap-x-8 gap-y-8">
            {courses.map((course) => (
              <article key={course.id} className="border-t-2 border-primary pt-4 flex flex-col">
                <p className="field-label mb-1">{course.number} · {course.track} · {course.level_label}</p>
                <h2 className="text-h2 mb-2"><Link to={`/app/datascience/academy/courses/${course.id}`} className="text-ink no-underline">{course.title}</Link></h2>
                <p className="text-small mb-3">{course.description}</p>
                <p className="text-caption text-ink-muted mb-3">{course.lesson_count} lessons · about {Math.round(course.estimated_minutes / 60)}h · {course.has_capstone ? "capstone" : "course examination"}{course.has_from_scratch ? " · build it from scratch" : ""}</p>
                <ul className="list-disc pl-5 text-small space-y-1 mb-4">{course.outcomes.slice(0, 3).map((outcome) => <li key={outcome}>{outcome}</li>)}</ul>
                <div className="mt-auto flex flex-wrap gap-2"><Link to={`/app/datascience/academy/courses/${course.id}`} className="btn btn-primary">Open course</Link><Link to={`/app/datascience/academy/courses/${course.id}`} className="btn btn-secondary">Syllabus</Link></div>
              </article>
            ))}
          </div>
        </>
      )}

      {tab === "Learning paths" && (
        <div className="space-y-8">
          {paths.map((path) => (
            <section key={path.id} className="border-t-2 border-primary pt-4">
              <p className="field-label mb-1">{path.level}</p>
              <h2 className="text-h2 mb-2">{path.name}</h2>
              <p className="text-small mb-1"><span className="field-label">Audience</span> {path.audience}</p>
              <p className="text-small mb-3"><span className="field-label">Outcome</span> {path.outcome}</p>
              <ol className="grid sm:grid-cols-2 lg:grid-cols-3 gap-2 text-small">{path.courses.map((course, index) => <li key={course.id}><Link to={`/app/datascience/academy/courses/${course.id}`}>{index + 1}. {course.title}</Link><span className="text-ink-muted"> · {course.level_label}</span></li>)}</ol>
              <div className="callout mt-4"><p className="field-label mb-1">Path project</p><p className="font-medium">{path.project.title}</p><p className="text-small mt-1">{path.project.brief}</p></div>
              <ul className="text-caption text-ink-muted mt-3">{path.notes.map((note) => <li key={note}>{note}</li>)}</ul>
            </section>
          ))}
        </div>
      )}

      {tab === "Labs" && (
        <div className="grid lg:grid-cols-2 gap-x-8 gap-y-8">
          {labs.map((lab) => (
            <article key={lab.id} className="border-t-2 border-primary pt-4">
              <p className="field-label mb-1">{lab.level} · about {Math.round(lab.minutes / 60)}h</p>
              <h2 className="text-h2 mb-2"><Link to={`/app/datascience/academy/labs/${lab.id}`} className="text-ink no-underline">{lab.title}</Link></h2>
              <p className="text-small mb-2">{lab.problem}</p>
              <p className="text-caption text-ink-muted">{lab.dataset}</p>
              <Link to={`/app/datascience/academy/labs/${lab.id}`} className="btn btn-secondary mt-3">Open lab</Link>
            </article>
          ))}
        </div>
      )}

      {tab === "Specializations" && (
        <div className="grid lg:grid-cols-2 gap-x-8 gap-y-8">
          {specializations.map((specialization) => (
            <section key={specialization.id} className="border-t border-rule pt-4">
              <h2 className="text-h2 mb-2">{specialization.name}</h2>
              <p className="text-small mb-3">{specialization.description}</p>
              <ul className="space-y-1 text-small">{specialization.courses.map((course) => <li key={course.id}><Link to={`/app/datascience/academy/courses/${course.id}`}>{course.title}</Link> <span className="text-ink-muted">· {course.level_label}</span></li>)}</ul>
              <p className="text-caption text-state-warn mt-3">{specialization.disclaimer}</p>
            </section>
          ))}
        </div>
      )}

      {tab === "Certificates" && (
        <div className="space-y-6">
          <p className="text-small text-ink-muted max-w-measure">A certificate is a record that this platform's course checks, examinations, projects and labs were completed. It is not an accredited professional qualification, and it is never awarded for opening a page.</p>
          {certifications.map((certification) => (
            <section key={certification.id} className="border-t-2 border-primary pt-4">
              <p className="field-label mb-1">{LEVEL_LABEL[certification.level] ?? certification.level}</p>
              <h2 className="text-h2 mb-2">{certification.name}</h2>
              <ul className="list-disc pl-5 text-small space-y-1">{certification.requirements.map((requirement) => <li key={requirement}>{requirement}</li>)}</ul>
              <p className="text-caption text-ink-muted mt-2">{certification.assessment}</p>
              <p className="text-caption text-state-warn mt-1">{certification.disclaimer}</p>
              <Link to="/app/datascience/academy/progress" className="btn btn-secondary mt-3">Check my eligibility</Link>
            </section>
          ))}
        </div>
      )}
    </WorkspaceFrame>
  );
}