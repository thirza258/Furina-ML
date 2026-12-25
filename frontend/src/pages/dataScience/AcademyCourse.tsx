import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";

import AcademyNav from "../../components/dataScience/AcademyNav";
import AcademyNotebookLinks from "../../components/dataScience/AcademyNotebookLinks";
import RichText from "../../components/dataScience/RichText";
import WorkspaceFrame, { DsNotice, JsonBlock } from "../../components/dataScience/WorkspaceFrame";
import { useAuth } from "../../context/authContext";
import { useAcademyProgress } from "../../hooks/useAcademyProgress";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsCourseDetail, DsEnrollment, DsExamResult, DsSubmission } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The course could not be loaded.");
}

export default function AcademyCourse() {
  const { courseId = "" } = useParams();
  const { session } = useAuth();
  const { completed } = useAcademyProgress();
  const [course, setCourse] = useState<DsCourseDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [enrollment, setEnrollment] = useState<DsEnrollment | null>(null);
  const [answers, setAnswers] = useState<number[]>([]);
  const [examResult, setExamResult] = useState<DsExamResult | null>(null);
  const [submission, setSubmission] = useState<DsSubmission | null>(null);
  const [capstoneText, setCapstoneText] = useState("");
  const [capstoneLinks, setCapstoneLinks] = useState("");
  const [busy, setBusy] = useState(false);

  usePageSeo({
    title: course ? `${course.title} — Data Science Academy` : "Data Science course",
    description: course?.description ?? "A structured data science course with lessons, knowledge checks, an examination and a capstone.",
    path: `/app/datascience/academy/courses/${courseId}`,
  });

  useEffect(() => {
    if (session?.authenticated) {
      void dataScience.enrollments().then(
        (response) => setEnrollment(response.results.find((entry) => entry.course_id === courseId) ?? null),
        () => undefined
      );
    }
  }, [courseId, session?.authenticated]);

  useEffect(() => {
    let cancelled = false;
    void dataScience.academyCourse(courseId).then(
      (response) => {
        if (cancelled) return;
        setCourse(response);
        setAnswers(new Array(response.exam.questions.length).fill(-1));
        setExamResult(null);
        setSubmission(null);
      },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, [courseId]);

  const completedSet = useMemo(() => new Set(completed), [completed]);
  const completedCount = course ? course.lessons.filter((lesson) => completedSet.has(`${course.id}/${lesson.id}`)).length : 0;
  const nextLesson = course?.lessons.find((lesson) => !completedSet.has(`${course.id}/${lesson.id}`)) ?? course?.lessons[0];

  const enroll = async () => {
    if (!course) return;
    setBusy(true); setError(null);
    try {
      setEnrollment(await dataScience.enroll(course.id));
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const submitExam = async () => {
    if (!course) return;
    setBusy(true); setError(null);
    try {
      const response = await dataScience.submitExam(course.id, answers);
      setExamResult(response.result);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  const submitCapstone = async () => {
    if (!course) return;
    setBusy(true); setError(null);
    try {
      const response = await dataScience.submitCourseWork(course.id, {
        kind: "capstone",
        title: course.capstone?.title,
        payload: { summary: capstoneText, links: capstoneLinks.split(/[\n,]+/).map((entry) => entry.trim()).filter(Boolean) },
      });
      setSubmission(response);
    } catch (caught) { setError(detail(caught)); } finally { setBusy(false); }
  };

  return (
    <WorkspaceFrame
      title={course?.title ?? "Course"}
      description={course?.description ?? "Loading the course…"}
      actions={course ? <Link to={nextLesson ? `/app/datascience/academy/courses/${course.id}/${nextLesson.id}` : "/app/datascience/academy"} className="btn btn-primary">{completedCount ? "Continue course" : "Start first lesson"}</Link> : undefined}
      requireProject={false}
    >
      <AcademyNav />
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {course && (
        <>
          <header className="border-b border-rule pb-5 mb-6">
            <p className="field-label mb-2">{course.number} · {course.track} · {course.level_label}</p>
            <div className="grid sm:grid-cols-3 gap-4 mb-4">
              <div><p className="field-label">Lessons</p><p className="text-h3">{course.lesson_count}</p></div>
              <div><p className="field-label">Study time</p><p className="text-h3">About {Math.round(course.estimated_minutes / 60)}h</p></div>
              <div><p className="field-label">Your checks</p><p className="text-h3">{completedCount} / {course.lesson_count}</p></div>
            </div>
            <div className="flex flex-wrap gap-3">
              {session?.authenticated ? (
                <button type="button" className="btn btn-secondary" onClick={() => void enroll()} disabled={busy || Boolean(enrollment)}>{enrollment ? "Enrolled" : busy ? "Enrolling…" : "Enrol in this course"}</button>
              ) : <Link to={`/login?next=/app/datascience/academy/courses/${course.id}`} className="btn btn-secondary">Sign in to save progress</Link>}
              {course.from_scratch && <a href="#from-scratch" className="btn btn-secondary">Build it from scratch</a>}
              {course.capstone && <a href="#capstone" className="btn btn-secondary">Capstone</a>}
              <a href="#exam" className="btn btn-secondary">Final examination</a>
            </div>
            {enrollment && <p className="text-small text-state-good mt-2">Enrolled. Lesson checks and submissions are stored with your account.</p>}
          </header>

          <div className="grid lg:grid-cols-[1.4fr_1fr] gap-8 mb-8">
            <section><h2 className="panel-title">What you will learn</h2><ul className="list-disc pl-5 space-y-1 text-small">{course.outcomes.map((outcome) => <li key={outcome}>{outcome}</li>)}</ul></section>
            <section>
              <h2 className="panel-title">Before you start</h2>
              <ul className="list-disc pl-5 space-y-1 text-small">{course.prerequisites.map((prerequisite) => <li key={prerequisite}>{prerequisite}</li>)}</ul>
              {course.prerequisite_courses.length > 0 && <p className="text-small mt-2">Suggested: {course.prerequisite_courses.map((id, index) => <span key={id}>{index > 0 && ", "}<Link to={`/app/datascience/academy/courses/${id}`}>{id.replace(/-/g, " ")}</Link></span>)}</p>}
            </section>
          </div>

          {course.ethical_note && <div className="mb-6"><DsNotice tone="warning">{course.ethical_note}</DsNotice></div>}

          <section className="mb-8">
            <h2 className="panel-title">Course syllabus</h2>
            <ol className="divide-y divide-rule">
              {course.lessons.map((lesson, index) => {
                const done = completedSet.has(`${course.id}/${lesson.id}`);
                return (
                  <li key={lesson.id} className="py-3">
                    <div className="flex flex-wrap justify-between gap-2">
                      <h3 className="text-h3"><Link to={`/app/datascience/academy/courses/${course.id}/${lesson.id}`}>{index + 1}. {lesson.title}</Link></h3>
                      <span className="text-small text-ink-muted">{done ? "✓ Complete" : `${lesson.minutes} min`}</span>
                    </div>
                    <p className="text-small text-ink-muted mt-1 max-w-measure">{lesson.intro}</p>
                  </li>
                );
              })}
            </ol>
          </section>

          <section className="mb-8 border-t border-rule pt-4">
            <h2 className="panel-title">Assessment</h2>
            <ul className="list-disc pl-5 text-small space-y-1">{course.assessment.components.map((component) => <li key={component}>{component}</li>)}</ul>
            <p className="text-caption text-ink-muted mt-2">Pass mark {Math.round(course.assessment.pass_mark * 100)}% on the examination. {course.assessment.notes.join(" ")}</p>
          </section>

          <AcademyNotebookLinks path={course.notebook.path} title={course.notebook.title} description={course.notebook.description} />

          {course.from_scratch && (
            <section id="from-scratch" className="border-t border-rule pt-4 mb-8" aria-labelledby="from-scratch-title">
              <h2 id="from-scratch-title" className="panel-title">Build it from scratch</h2>
              <p className="text-h3 mb-2">{course.from_scratch.title}</p>
              <div className="text-small max-w-measure"><RichText text={course.from_scratch.summary} /></div>
              {course.from_scratch.estimated_minutes && (
                <p className="text-caption text-ink-muted mt-2">About {Math.round(course.from_scratch.estimated_minutes / 60)}h of guided building, in addition to the lessons.</p>
              )}
              <ol className="mt-5 space-y-5">
                {course.from_scratch.steps.map((step) => {
                  const lessons = course.lessons.filter((lesson) => lesson.build_step?.number === step.number);
                  return (
                    <li key={step.number} className="border-l-2 border-rule pl-4">
                      <h3 className="text-h3 mb-1">Step {step.number} · {step.title}</h3>
                      <p className="text-small mb-2 max-w-measure">{step.goal}</p>
                      <p className="field-label">You write</p>
                      <ul className="list-disc pl-5 text-small font-mono space-y-0.5 mb-2">{step.you_write.map((item) => <li key={item}>{item}</li>)}</ul>
                      <p className="text-small max-w-measure"><span className="field-label">Checkpoint</span> {step.check}</p>
                      {lessons.length > 0 && (
                        <p className="text-caption text-ink-muted mt-1">
                          Prepared by: {lessons.map((lesson, index) => <span key={lesson.id}>{index > 0 && ", "}<Link to={`/app/datascience/academy/courses/${course.id}/${lesson.id}`}>{lesson.title}</Link></span>)}
                        </p>
                      )}
                    </li>
                  );
                })}
              </ol>
              <p className="text-small mt-5 max-w-measure"><strong>What you will have built:</strong> {course.from_scratch.outcome}</p>
              <AcademyNotebookLinks
                path={course.from_scratch.notebook.path}
                title={course.from_scratch.notebook.title}
                description={course.from_scratch.notebook.description}
                heading="Build notebook"
              />
            </section>
          )}

          {course.capstone && (
            <section id="capstone" className="border-t border-rule pt-4 mb-8">
              <h2 className="panel-title">Capstone: {course.capstone.title}</h2>
              <p className="text-small mb-3">{course.capstone.brief}</p>
              <div className="grid md:grid-cols-2 gap-4">
                <div><p className="field-label">Deliverables</p><ul className="list-disc pl-5 text-small space-y-1">{course.capstone.deliverables.map((item) => <li key={item}>{item}</li>)}</ul></div>
                <div><p className="field-label">Rubric</p><ul className="list-disc pl-5 text-small space-y-1">{course.capstone.rubric.map((item) => <li key={item}>{item}</li>)}</ul></div>
              </div>
              {session?.authenticated ? (
                <div className="mt-4 space-y-2">
                  <label className="block"><span className="field-label mb-1 block">Project summary</span><textarea value={capstoneText} onChange={(event) => setCapstoneText(event.target.value)} rows={5} className="w-full border border-rule-strong bg-paper-raised p-2 text-small" placeholder="Describe the question, data version, method, result and limitations." /></label>
                  <label className="block"><span className="field-label mb-1 block">Links to notebooks, reports or repository files</span><textarea value={capstoneLinks} onChange={(event) => setCapstoneLinks(event.target.value)} rows={3} className="w-full border border-rule-strong bg-paper-raised p-2 text-small" placeholder="One URL per line" /></label>
                  <button type="button" className="btn btn-primary" onClick={() => void submitCapstone()} disabled={busy || !capstoneText.trim()}>Submit capstone for review</button>
                  {submission && <DsNotice tone="success">Capstone recorded with status “{submission.status}”. Written work is reviewed against the rubric; it is not auto-graded.</DsNotice>}
                </div>
              ) : <p className="text-small mt-3"><Link to={`/login?next=/app/datascience/academy/courses/${course.id}`}>Sign in</Link> to submit a capstone.</p>}
            </section>
          )}

          <section id="exam" className="border-t border-rule pt-4 mb-8">
            <h2 className="panel-title">{course.exam.title}</h2>
            <p className="text-small text-ink-muted mb-3">{course.exam.question_count} questions · pass mark {Math.round(course.exam.pass_mark * 100)}% · suggested time {course.exam.time_limit_minutes} minutes. The examination is open-book; answers are graded on the server.</p>
            {!session?.authenticated ? <p className="text-small"><Link to={`/login?next=/app/datascience/academy/courses/${course.id}`}>Sign in to take the examination.</Link></p> : (
              <form onSubmit={(event) => { event.preventDefault(); void submitExam(); }}>
                <ol className="space-y-5">
                  {course.exam.questions.map((question, questionIndex) => (
                    <li key={question.id}>
                      <fieldset>
                        <legend className="font-medium mb-2">{questionIndex + 1}. {question.question}</legend>
                        <div className="space-y-1">{question.options.map((option, optionIndex) => <label key={option} className={`flex items-start gap-2 border p-2 text-small ${answers[questionIndex] === optionIndex ? "border-primary bg-paper-sunken" : "border-rule"}`}><input type="radio" name={`question-${question.id}`} checked={answers[questionIndex] === optionIndex} onChange={() => setAnswers((current) => current.map((value, index) => index === questionIndex ? optionIndex : value))} className="mt-1 accent-primary" /><span>{option}</span></label>)}</div>
                      </fieldset>
                    </li>
                  ))}
                </ol>
                <button type="submit" className="btn btn-primary mt-4" disabled={busy || answers.length !== course.exam.questions.length || answers.some((answer) => answer < 0)}>{busy ? "Grading…" : "Submit examination"}</button>
              </form>
            )}
            {examResult && (
              <div className="mt-5 space-y-3">
                <DsNotice tone={examResult.passed ? "success" : "warning"}>Score {examResult.correct}/{examResult.total} ({Math.round(examResult.score * 100)}%). {examResult.passed ? "Passed the examination component." : "Below the pass mark; review the explanations and retake when ready."}</DsNotice>
                <ol className="space-y-2 text-small">{examResult.questions.map((question, index) => <li key={question.question_id} className={`border-l-2 pl-3 ${question.correct ? "border-state-good" : "border-state-warn"}`}><p className="font-medium">{index + 1}. {question.correct ? "Correct" : "Incorrect"}</p><p>{question.explanation}</p></li>)}</ol>
                <JsonBlock value={examResult} label="Full examination result" />
              </div>
            )}
            <p className="text-caption text-ink-muted mt-3">{course.exam.notes.join(" ")}</p>
          </section>

          <section className="border-t border-rule pt-4">
            <h2 className="panel-title">References</h2>
            <ul className="list-disc pl-5 text-small space-y-1">{course.references.map((reference) => <li key={reference.url}><a href={reference.url} target="_blank" rel="noreferrer">{reference.title}<span className="sr-only"> (opens in a new tab)</span></a></li>)}</ul>
          </section>
        </>
      )}
    </WorkspaceFrame>
  );
}