import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";

import AcademyNav from "../../components/dataScience/AcademyNav";
import AcademyNotebookLinks from "../../components/dataScience/AcademyNotebookLinks";
import RichText from "../../components/dataScience/RichText";
import WorkspaceFrame, { DsNotice } from "../../components/dataScience/WorkspaceFrame";
import { useAcademyProgress } from "../../hooks/useAcademyProgress";
import { usePageSeo } from "../../hooks/usePageSeo";
import { dataScience } from "../../services/services";
import type { ApiError } from "../../interface/MlTypes";
import type { DsCourseSummary, DsLesson } from "../../interface/DataScienceTypes";

function detail(error: unknown): string {
  return (error as ApiError)?.detail ?? (error instanceof Error ? error.message : "The lesson could not be loaded.");
}

export default function AcademyLessonPage() {
  const { courseId = "", lessonId = "" } = useParams();
  const { completed, completeLesson, username, canPersist, syncError } = useAcademyProgress();
  const [course, setCourse] = useState<DsCourseSummary | null>(null);
  const [lesson, setLesson] = useState<DsLesson | null>(null);
  const [previous, setPrevious] = useState<string | null>(null);
  const [next, setNext] = useState<string | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [submitted, setSubmitted] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  usePageSeo({
    title: lesson ? `${lesson.title} — ${course?.title ?? "Data Science Academy"}` : "Data Science lesson",
    description: lesson?.intro ?? "A Data Science Academy lesson with objectives, examples, practice, a knowledge check and a notebook.",
    path: `/app/datascience/academy/courses/${courseId}/${lessonId}`,
  });

  useEffect(() => {
    let cancelled = false;
    setSelected(null);
    setSubmitted(null);
    void dataScience.academyLesson(courseId, lessonId).then(
      (response) => {
        if (cancelled) return;
        setCourse(response.course);
        setLesson(response.lesson);
        setPrevious(response.previous);
        setNext(response.next);
      },
      (caught: unknown) => { if (!cancelled) setError(detail(caught)); }
    );
    return () => { cancelled = true; };
  }, [courseId, lessonId]);

  const key = `${courseId}/${lessonId}`;
  const isComplete = completed.includes(key);
  const correct = submitted !== null && lesson !== null && submitted === lesson.quiz.correct_index;

  return (
    <WorkspaceFrame
      title={lesson?.title ?? "Lesson"}
      description={course ? `${course.title} · ${course.level_label} · ${lesson?.minutes ?? 0} minutes` : "Loading the lesson…"}
      actions={course ? <Link to={`/app/datascience/academy/courses/${course.id}`} className="btn btn-secondary">Back to syllabus</Link> : undefined}
      requireProject={false}
    >
      <AcademyNav />
      {error && <div className="mb-6"><DsNotice tone="error">{error}</DsNotice></div>}
      {course && lesson && (
        <div className="grid xl:grid-cols-[13rem_minmax(0,1fr)] gap-8">
          <aside>
            <nav aria-label={`${course.title} lessons`}>
              <h2 className="text-h3 mb-2"><Link to={`/app/datascience/academy/courses/${course.id}`} className="text-ink no-underline">{course.title}</Link></h2>
              <p className="text-small mb-2" aria-live="polite">{course.lesson_count} lessons · {completed.filter((entry) => entry.startsWith(`${course.id}/`)).length} complete</p>
              <p className="text-caption text-ink-muted">Use the syllabus for the full lesson list. This page keeps the reading area focused.</p>
              <Link to={`/app/datascience/academy/courses/${course.id}`} className="text-small underline">View all lessons</Link>
            </nav>
            <div className="mt-6 border-t border-rule pt-3 text-caption text-ink-muted">
              <p>{username ? `Progress saved to ${username}.` : canPersist ? "Progress is saved in this browser. Sign in to keep it with your account." : "Browser storage is unavailable; progress may be lost on reload."}</p>
              {syncError && <p className="text-state-warn mt-1">{syncError}</p>}
            </div>
          </aside>

          <article className="min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <p className="field-label">{course.title} · Lesson</p>
              {isComplete && <span className="text-small text-state-good">✓ Knowledge check complete</span>}
            </div>
            <p className="text-lead mb-6">{lesson.intro}</p>

            <section className="mb-6">
              <h2 className="panel-title">Learning objectives</h2>
              <ul className="list-disc pl-5 text-small space-y-1">{lesson.objectives.map((objective) => <li key={objective}>{objective}</li>)}</ul>
            </section>

            {lesson.sections.map((section) => (
              <section key={section.title} className="mb-6">
                <h2 className="panel-title">{section.title}</h2>
                <div className="text-body max-w-measure"><RichText text={section.body} /></div>
              </section>
            ))}

            <section className="callout my-6">
              <h2 className="text-h3 mb-2">{lesson.example.title}</h2>
              <div className="text-small"><RichText text={lesson.example.body} /></div>
            </section>

            {lesson.code && (
              <section className="my-6" aria-label="Code walkthrough">
                <h2 className="panel-title">{lesson.code.title}</h2>
                <pre className="bg-paper-sunken border border-rule p-4 text-small overflow-x-auto" tabIndex={0}><code>{lesson.code.source}</code></pre>
                <div className="text-small text-ink-muted mt-3 max-w-measure"><RichText text={lesson.code.explanation} /></div>
              </section>
            )}

            {lesson.build_step && (
              <section className="border-l-2 border-accent pl-4 my-6" aria-label="Build it from scratch">
                <p className="field-label mb-1">Build it from scratch · step {lesson.build_step.number}</p>
                <p className="text-small">
                  This lesson prepares step {lesson.build_step.number} of the course build, <strong>{lesson.build_step.title}</strong>.{" "}
                  <Link to={`/app/datascience/academy/courses/${courseId}#from-scratch`}>See every step of the build</Link>, or open{" "}
                  <a href={`/notebooks/notebooks/index.html?path=${encodeURIComponent(lesson.build_step.notebook.path)}`} target="_blank" rel="noopener">the build notebook<span className="sr-only"> (opens in a new tab)</span></a>.
                </p>
              </section>
            )}

            <section className="mb-6">
              <h2 className="panel-title">Practice</h2>
              <ol className="list-decimal pl-5 text-small space-y-2">{lesson.practice.map((item) => <li key={item}>{item}</li>)}</ol>
            </section>

            <AcademyNotebookLinks path={lesson.notebook.path} title={lesson.notebook.title} description={lesson.notebook.description} />

            <section className="callout my-8" aria-label="Knowledge check">
              <h2 className="text-h3 mb-2">Check your understanding</h2>
              <p className="text-small text-ink-muted mb-4">{isComplete ? "✓ Lesson complete. Revisit the question at any time." : "Answer correctly to complete this lesson. You can retry as often as you like."}</p>
              <form onSubmit={(event) => { event.preventDefault(); if (selected === null) return; setSubmitted(selected); if (selected === lesson.quiz.correct_index) completeLesson(key); }}>
                <fieldset>
                  <legend className="font-medium mb-3">{lesson.quiz.question}</legend>
                  <div className="space-y-2">{lesson.quiz.options.map((option, index) => <label key={option} className={`flex items-start gap-3 border p-3 text-small cursor-pointer ${selected === index ? "border-primary bg-paper-sunken" : "border-rule hover:bg-paper"}`}><input type="radio" name="lesson-answer" checked={selected === index} onChange={() => { setSelected(index); setSubmitted(null); }} className="mt-1 accent-primary" /><span>{option}</span></label>)}</div>
                </fieldset>
                <button type="submit" className="btn btn-primary mt-4" disabled={selected === null}>Check answer</button>
                <div aria-live="polite">{submitted !== null && <div className={`mt-4 border-l-2 pl-4 ${correct ? "border-state-good" : "border-state-warn"}`}><p className={`font-medium ${correct ? "text-state-good" : "text-state-warn"}`}>{correct ? "✓ Correct — lesson complete." : "Not quite — try again."}</p><p className="text-small mt-1">{lesson.quiz.explanation}</p></div>}</div>
              </form>
            </section>

            <section className="mb-8">
              <h2 className="panel-title">Further reading</h2>
              <ul className="list-disc pl-5 text-small space-y-1">{lesson.references.map((reference) => <li key={reference.url}><a href={reference.url} target="_blank" rel="noreferrer">{reference.title}<span className="sr-only"> (opens in a new tab)</span></a></li>)}</ul>
            </section>

            <nav className="flex flex-wrap justify-between gap-3 border-t border-rule pt-4" aria-label="Lesson navigation">
              {previous ? <Link to={`/app/datascience/academy/courses/${course.id}/${previous}`} className="btn btn-secondary">← Previous lesson</Link> : <span />}
              {next ? <Link to={`/app/datascience/academy/courses/${course.id}/${next}`} className="btn btn-primary">Next lesson →</Link> : <Link to={`/app/datascience/academy/courses/${course.id}`} className="btn btn-primary">Back to syllabus</Link>}
            </nav>
          </article>
        </div>
      )}
    </WorkspaceFrame>
  );
}