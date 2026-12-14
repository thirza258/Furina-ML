import { useEffect, useRef } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useParams } from "react-router-dom";
import CourseExperiments from "../components/CourseExperiments";
import CourseQuiz from "../components/CourseQuiz";
import LessonNotebook from "../components/LessonNotebook";
import { CourseCapstone } from "../components/CourseResources";
import CourseLibrary from "./CourseLibrary";
import CourseOverview from "./CourseOverview";
import { COURSES, lessonKey, lessonPath } from "../data/courseCatalogue";
import { useCourseProgress } from "../hooks/useCourseProgress";
import { usePageSeo } from "../hooks/usePageSeo";
import { useCourseLabels, useLocalizedCourses } from "../i18n/useCourses";

export default function CoursesPage() {
  const { courseId, lessonId } = useParams();
  const navigate = useNavigate();
  const { completed, canPersist, completeLesson, username, syncError } = useCourseProgress();
  const headingRef = useRef<HTMLHeadingElement>(null);
  const { t } = useTranslation();
  const labels = useCourseLabels();
  const courses = useLocalizedCourses();
  const course = courses.find((item) => item.id === courseId);
  const lessonIndex = course?.lessons.findIndex((item) => item.id === lessonId) ?? -1;
  const lesson = course?.lessons[lessonIndex];
  // SEO stays in English, like the sitemap and the canonical URLs.
  const seoCourse = COURSES.find((item) => item.id === courseId);
  const seoLesson = seoCourse?.lessons[lessonIndex];

  usePageSeo({
    title:
      seoLesson && seoCourse
        ? `${seoLesson.title} — ${seoCourse.title}`
        : seoCourse
          ? `${seoCourse.title} Course`
          : "Machine Learning & AI Courses",
    description:
      seoLesson?.intro ??
      seoCourse?.description ??
      "Explore self-paced courses with interactive lessons and practical labs.",
    path:
      course && lesson
        ? `/app/courses/${course.id}/${lesson.id}`
        : course
          ? `/app/courses/${course.id}`
          : "/app/courses",
    jsonLd:
      course && lesson
        ? {
            "@context": "https://schema.org",
            "@type": "BreadcrumbList",
            itemListElement: [
              {
                "@type": "ListItem",
                position: 1,
                name: "Home",
                item: "https://furina.nevatal.id/",
              },
              {
                "@type": "ListItem",
                position: 2,
                name: "Courses",
                item: "https://furina.nevatal.id/app/courses",
              },
              {
                "@type": "ListItem",
                position: 3,
                name: seoCourse?.title ?? course.title,
                item: `https://furina.nevatal.id/app/courses/${course.id}`,
              },
              {
                "@type": "ListItem",
                position: 4,
                name: seoLesson?.title ?? lesson.title,
                item: `https://furina.nevatal.id/app/courses/${course.id}/${lesson.id}`,
              },
            ],
          }
        : undefined,
  });

  useEffect(() => {
    headingRef.current?.focus({ preventScroll: true });
    headingRef.current?.closest("main")?.scrollTo({ top: 0 });
  }, [courseId, lessonId]);

  const warning = syncError !== null || !canPersist;
  const persistenceNote = (
    <p className={`text-small ${warning ? "text-state-warn" : "text-ink-muted"}`} role={warning ? "status" : undefined}>
      {syncError !== null
        ? t("coursePages.progress.saveFailed", { error: syncError })
        : username
          ? t("coursePages.progress.savedToAccount", { username })
          : canPersist
            ? <>{t("coursePages.progress.savedInBrowser")} <Link to="/login?next=/app/courses">{t("account.signIn")}</Link></>
            : t("coursePages.progress.storageUnavailable")}
    </p>
  );

  if (!courseId) {
    return <CourseLibrary completed={completed} persistenceNote={persistenceNote} headingRef={headingRef} />;
  }

  if (course && !lessonId) {
    return <CourseOverview course={course} completed={completed} headingRef={headingRef} />;
  }

  if (!course || !lesson) {
    return (
      <div className="p-5 sm:p-8">
        <h1 ref={headingRef} tabIndex={-1} className="text-h1 mb-4 focus:outline-none">{t("coursePages.lesson.notFound")}</h1>
        <p className="mb-6">{t("coursePages.lesson.notFoundHelp")}</p>
        <Link to="/app/courses" className="btn btn-primary">{t("coursePages.lesson.browseCourses")}</Link>
      </div>
    );
  }

  const count = course.lessons.filter((entry) => completed.includes(lessonKey(course, entry))).length;
  const previous = course.lessons[lessonIndex - 1];
  const next = course.lessons[lessonIndex + 1];
  const courseComplete = count === course.lessons.length;
  const nextCourse = courses.find((item) => item.id === course.nextCourseId);
  // Notebook courses read like Colab: the notebook is the lesson, so it comes
  // first and the explanation follows as notes.
  const notebookFirst = course.practiceMode === "notebook" && Boolean(lesson.notebook);

  return (
    <div className="p-5 sm:p-8">
      <nav aria-label={t("coursePages.lesson.courseBreadcrumb")} className="text-small mb-6 flex flex-wrap gap-2">
        <Link to="/app/courses">{t("coursePages.lesson.allCourses")}</Link>
        <span aria-hidden="true">/</span><Link to={`/app/courses/${course.id}`}>{course.title}</Link>
      </nav>
      <div className="grid xl:grid-cols-[13rem_minmax(0,1fr)] gap-8">
        <aside>
          <nav aria-label={t("coursePages.lesson.courseLessonsLabel", { title: course.title })}>
            <h2 className="text-h3 mb-3"><Link to={`/app/courses/${course.id}`} className="text-ink no-underline">{course.title}</Link></h2>
            <p className="text-small mb-2" aria-live="polite">{t("coursePages.lesson.lessonsComplete", { count, total: course.lessons.length })}</p>
            <progress value={count} max={course.lessons.length} aria-label={t("coursePages.lesson.courseProgressLabel", { title: course.title })} className="course-progress mb-4" />
            <label htmlFor="course-lesson" className="xl:hidden block text-small mb-2">{t("coursePages.lesson.jumpToLesson")}</label>
            <select
              id="course-lesson" value={lesson.id}
              onChange={(event) => {
                const selected = course.lessons.find((entry) => entry.id === event.target.value);
                if (selected) navigate(lessonPath(course, selected));
              }}
              className="xl:hidden w-full min-h-11 border border-rule-strong bg-paper-raised text-small px-2 rounded-control"
            >
              {course.lessons.map((entry, index) => (
                <option key={entry.id} value={entry.id}>
                  {index + 1}. {entry.title}{completed.includes(lessonKey(course, entry)) ? ` · ${t("common.status.complete")}` : ""}
                </option>
              ))}
            </select>
            <ol className="hidden xl:grid grid-cols-1 gap-1">
              {course.lessons.map((entry, index) => (
                <li key={entry.id}>
                  <Link
                    to={lessonPath(course, entry)} aria-current={entry.id === lesson.id ? "page" : undefined}
                    className={`block text-small no-underline border-l-2 py-3 px-3 ${entry.id === lesson.id ? "border-primary bg-paper-raised font-semibold text-ink" : "border-transparent hover:bg-paper-sunken"}`}
                  >
                    {index + 1}. {entry.title}
                    <span className={`block mt-1 text-caption ${completed.includes(lessonKey(course, entry)) ? "text-state-good" : "text-ink-muted"}`}>
                      {completed.includes(lessonKey(course, entry)) ? t("coursePages.lesson.complete") : t("lesson.minutes", { count: entry.minutes })}
                    </span>
                  </Link>
                </li>
              ))}
            </ol>
          </nav>
          <div className="mt-5">{persistenceNote}</div>
        </aside>

        <article className="min-w-0">
          <header className="border-b border-rule pb-6 mb-6">
            <p className="text-small text-ink-muted mb-2">{labels.track(course.track)} · {labels.level(course.level)}</p>
            <p className="field-label mb-3">{t("coursePages.lesson.header", { index: lessonIndex + 1, total: course.lessons.length, minutes: lesson.minutes })}</p>
            <h1 ref={headingRef} tabIndex={-1} className="text-h1 mb-4 focus:outline-none">{lesson.title}</h1>
            <p className="prose-page text-lead">{lesson.intro}</p>
          </header>
          {notebookFirst && <LessonNotebook key={lesson.id} course={course} lesson={lesson} />}
          {notebookFirst && <h2 className="panel-title mt-10">{t("coursePages.lesson.notesHeading")}</h2>}
          {lesson.sections.map((section) => (
            <section key={section.title} className="mb-7">
              <h2 className="text-h3 mb-3">{section.title}</h2>
              <p className="prose-page">{section.body}</p>
            </section>
          ))}
          <section className="border-l-2 border-accent pl-5 my-8">
            <h2 className="text-h3 mb-3">{lesson.example.title}</h2>
            <p className="prose-page">{lesson.example.body}</p>
          </section>
          {lesson.code && (
            <section className="my-8" aria-label={t("coursePages.lesson.codeWalkthrough")}>
              <h2 className="text-h3 mb-3">{lesson.code.title}</h2>
              <pre className="bg-paper-sunken border border-rule p-4 text-small overflow-x-auto" tabIndex={0} aria-label={lesson.code.title}><code>{lesson.code.source}</code></pre>
              <p className="text-small text-ink-muted mt-3">{lesson.code.explanation}</p>
            </section>
          )}
          {lesson.experiment && <CourseExperiments key={lesson.id} kind={lesson.experiment} />}
          {lesson.notebook && !notebookFirst && <LessonNotebook key={lesson.id} course={course} lesson={lesson} />}
          <section className="my-8">
            <h2 className="panel-title">{t("coursePages.lesson.practiceHeading")}</h2>
            <p className="text-small text-ink-muted mb-3">{course.practiceMode === "workbench" ? t("coursePages.lesson.workbenchInstructions") : course.practiceMode === "notebook" ? t("coursePages.lesson.notebookInstructions") : t("coursePages.lesson.pythonInstructions")}</p>
            <ol className="list-decimal pl-5 space-y-3">
              {lesson.practice.map((step) => <li key={step}>{step}</li>)}
            </ol>
            <div className="flex flex-wrap gap-3 mt-5">
              {course.toolPath && <Link to={course.toolPath} className="btn btn-secondary">{course.toolLabel}</Link>}
              {course.lab && (course.practiceMode === "notebook"
                ? <a href={`/course-labs/${course.lab.filename}`} download className="btn btn-secondary">{t("coursePages.lesson.optionalPytorchLab")}</a>
                : <a href={`/course-labs/${course.lab.filename}`} download className="btn btn-primary">{t("coursePages.lesson.downloadPythonLab")}</a>)}
              {course.lab?.guide && <a href={`/course-labs/${course.lab.guide.filename}`} download className="btn btn-secondary">{course.lab.guide.title}</a>}
              <Link to={`/app/courses/${course.id}`} className="btn btn-secondary">{t("coursePages.lesson.syllabusResources")}</Link>
            </div>
          </section>
          <CourseQuiz
            key={lessonKey(course, lesson)} quiz={lesson.quiz}
            completed={completed.includes(lessonKey(course, lesson))}
            onComplete={() => completeLesson(lessonKey(course, lesson))}
          />
          {!next && <CourseCapstone course={course} />}
          {courseComplete && (
            <section className="border-l-2 border-state-good pl-5 mb-8" aria-label={t("coursePages.lesson.courseComplete")}>
              <h2 className="text-h3 mb-2">✓ {t("coursePages.lesson.courseCompleteHeading", { title: course.title })}</h2>
              <p className="mb-4">{t("coursePages.lesson.passedChecks", { count: course.lessons.length })} {course.capstone ? (course.practiceMode === "notebook" ? t("coursePages.lesson.finishCapstoneNotebook") : course.lab ? t("coursePages.lesson.finishCapstoneLab") : t("coursePages.lesson.finishCapstoneProject")) : t("coursePages.lesson.applyAndRevisit")}</p>
              <Link to={nextCourse ? `/app/courses/${nextCourse.id}` : "/app/courses"} className="btn btn-primary">
                {nextCourse ? t("coursePages.lesson.continueToCourse", { title: nextCourse.title }) : t("coursePages.lesson.backToCourses")}
              </Link>
            </section>
          )}
          <nav aria-label={t("coursePages.lesson.lessonNavigation")} className="flex flex-wrap justify-between gap-3 border-t border-rule pt-5">
            <Link to={previous ? lessonPath(course, previous) : "/app/courses"} className="btn btn-secondary">
              {previous ? t("coursePages.lesson.previousLesson") : t("coursePages.overview.allCourses")}
            </Link>
            <Link to={next ? lessonPath(course, next) : "/app/courses"} className="btn btn-primary">
              {next ? t("coursePages.lesson.nextLesson") : t("coursePages.lesson.backToCoursesArrow")}
            </Link>
          </nav>
          <details className="mt-8 text-small">
            <summary className="cursor-pointer min-h-11 py-2">{t("coursePages.lesson.primarySources")}</summary>
            <ul className="list-disc pl-5 space-y-2 mt-2">
              {(lesson.references ?? course.references).map((reference) => <li key={reference.url}><a href={reference.url} target="_blank" rel="noreferrer">{reference.title} <span className="sr-only">{t("coursePages.overview.opensInNewTab")}</span></a></li>)}
            </ul>
          </details>
        </article>
      </div>
    </div>
  );
}
