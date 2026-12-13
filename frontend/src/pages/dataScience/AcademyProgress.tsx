import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import AcademyNav from "../../components/dataScience/AcademyNav";
import WorkspaceFrame, { DsEmpty, DsLoading, DsNotice } from "../../components/dataScience/WorkspaceFrame";
import { useAuth } from "../../context/authContext";
import { useAcademyProgress } from "../../hooks/useAcademyProgress";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsCertification, DsCertificationStatus, DsCourseProgress, DsSubmission } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "Progress could not be loaded.");
}

export default function AcademyProgress() {
  const { session } = useAuth();
  const { completed, username } = useAcademyProgress();
  const [rows, setRows] = useState<DsCourseProgress[]>([]);
  const [certifications, setCertifications] = useState<DsCertification[]>([]);
  const [submissions, setSubmissions] = useState<DsSubmission[]>([]);
  const [status, setStatus] = useState<DsCertificationStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(Boolean(session?.authenticated));

  usePageSeo({
    title: "Academy progress and certificates — Furina ML",
    description: "Course progress, examination results, capstone submissions and certification eligibility for the Data Science Academy.",
    path: "/app/datascience/academy/progress",
  });

  useEffect(() => {
    if (!session?.authenticated) { setLoading(false); setRows([]); return; }
    let cancelled = false;
    setLoading(true);
    void (async () => {
      try {
        const [progress, certs, submissionsResponse] = await Promise.all([
          dataScience.academyProgress(),
          dataScience.certifications(),
          dataScience.mySubmissions(),
        ]);
        if (cancelled) return;
        setRows(progress.results);
        setCertifications(certs.results);
        setSubmissions(submissionsResponse.results);
      } catch (caught) {
        if (!cancelled) setError(detail(caught));
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [session?.authenticated]);

  const check = async (id: string) => {
    setError(null);
    try {
      setStatus(await dataScience.certificationStatus(id));
    } catch (caught) { setError(detail(caught)); }
  };

  return (
    <WorkspaceFrame
      title="Progress & certificates"
      description="Progress is computed from stored lesson checks, examination results and reviewed submissions. A certificate is a platform completion record, not an accredited qualification."
      requireProject={false}
    >
      <AcademyNav />
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {!session?.authenticated && (
        <section className="space-y-4">
          <DsEmpty title="Sign in to track a course" action={<Link to="/login?next=/app/datascience/academy/progress" className="btn btn-primary">Sign in</Link>}>
            Lesson checks completed in this browser: {completed.length}. Sign in to store them with your account, submit examinations and request certification review.
          </DsEmpty>
          {completed.length > 0 && <div className="border border-rule bg-paper-raised p-3"><p className="field-label mb-2">This visit's completed checks</p><ul className="text-small font-mono space-y-1">{completed.slice(0, 40).map((key) => <li key={key}>{key}</li>)}</ul></div>}
        </section>
      )}

      {session?.authenticated && (
        <>
          <section className="mb-10">
            <h2 className="panel-title">Enrolled courses</h2>
            {loading && <DsLoading />}
            {!loading && rows.length === 0 && <p className="text-small text-ink-muted">No enrollments yet. Open a course and enrol to create a tracked record.</p>}
            {rows.map((row) => (
              <article key={row.course_id} className="border-t border-rule py-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h3 className="text-h3"><Link to={`/app/datascience/academy/courses/${row.course_id}`}>{row.title}</Link></h3>
                    <p className="text-small text-ink-muted mt-1">{row.level} · {row.completed_lessons}/{row.lesson_count} lessons · exam {row.exam?.passed ? `passed (${Math.round((row.exam.score ?? 0) * 100)}%)` : row.exam ? "attempted" : "not taken"}{row.capstone_required ? ` · capstone ${row.capstone?.status ?? "not submitted"}` : ""}</p>
                  </div>
                  <span className={`text-small ${row.course_complete ? "text-state-good" : "text-ink-muted"}`}>{row.course_complete ? "✓ Complete" : `${Math.round(row.completion * 100)}%`}</span>
                </div>
                <progress className="course-progress mt-2" value={row.completion} max={1} aria-label={`${row.title} progress`} />
                {row.next_lesson_id && <Link className="text-small underline mt-2 inline-block" to={`/app/datascience/academy/courses/${row.course_id}/${row.next_lesson_id}`}>Continue with the next lesson</Link>}
              </article>
            ))}
          </section>

          <section className="mb-10">
            <h2 className="panel-title">Certification eligibility</h2>
            <div className="flex flex-wrap gap-2 mb-4">{certifications.map((certification) => <button key={certification.id} type="button" className="btn btn-secondary" onClick={() => void check(certification.id)}>{certification.name}</button>)}</div>
            {status && (
              <div className="border border-rule bg-paper-raised p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-h3">{status.certification.name}</h3>
                  <span className={`field-label ${status.eligible ? "text-state-good" : "text-state-warn"}`}>{status.eligible ? "Requirements met" : "Not yet eligible"}</span>
                </div>
                <p className="text-small">{status.notes.join(" ")}</p>
                <p className="text-small">Courses complete: {status.courses_complete ? "yes" : "no"}. Laboratories complete: {status.labs_complete ? "yes" : "no"}.</p>
                {status.missing_courses.length > 0 && <p className="text-small"><span className="field-label">Missing courses</span> {status.missing_courses.map((id, index) => <span key={id}>{index > 0 && ", "}<Link to={`/app/datascience/academy/courses/${id}`}>{id.replace(/-/g, " ")}</Link></span>)}</p>}
                {status.labs.length > 0 && <ul className="text-small">{status.labs.map((lab) => <li key={lab.lab_id}>Lab {lab.lab_id}: {lab.status.replace(/_/g, " ")}</li>)}</ul>}
                <div className="overflow-auto"><table className="w-full text-small"><thead><tr className="border-b border-rule"><th className="text-left py-1">Course</th><th className="text-right py-1">Lessons</th><th className="text-right py-1">Exam</th><th className="text-right py-1">Capstone</th></tr></thead><tbody>{status.courses.map((row) => <tr key={row.course_id} className="border-b border-rule"><td className="py-1">{row.title}</td><td className="py-1 text-right tabular">{row.completed_lessons}/{row.lesson_count}</td><td className="py-1 text-right">{row.exam_passed ? "passed" : "—"}</td><td className="py-1 text-right">{row.capstone_required ? (row.capstone_ok ? "passed" : "pending") : "n/a"}</td></tr>)}</tbody></table></div>
              </div>
            )}
          </section>

          <section>
            <h2 className="panel-title">Submissions</h2>
            {submissions.length === 0 ? <p className="text-small text-ink-muted">No submissions yet.</p> : (
              <ul className="divide-y divide-rule">
                {submissions.map((submission) => (
                  <li key={submission.id} className="py-2 flex flex-wrap justify-between gap-2 text-small">
                    <span><span className="font-medium">{submission.title || submission.course_id}</span> <span className="text-ink-muted">· {submission.kind}</span></span>
                    <span className="text-ink-muted">{submission.status.replace(/_/g, " ")}{submission.score !== null ? ` · ${Math.round(submission.score * 100)}%` : ""}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
          {username && <p className="text-caption text-ink-muted mt-6">Signed in as {username}.</p>}
        </>
      )}
    </WorkspaceFrame>
  );
}