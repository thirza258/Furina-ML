import type { RefObject } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";
import { COURSES, lessonKey, lessonPath, studyTime } from "../data/courseCatalogue";
import type { Course } from "../data/courseCatalogue";
import { CourseCapstone, CourseLab } from "../components/CourseResources";
import { usePageSeo } from "../hooks/usePageSeo";
import { useCourseLabels, useLocalizedCourses } from "../i18n/useCourses";

export default function CourseOverview({ course, completed, headingRef }: {
  course: Course; completed: string[]; headingRef: RefObject<HTMLHeadingElement | null>;
}) {
  const { t } = useTranslation();
  const labels = useCourseLabels();
  const courses = useLocalizedCourses();
  // SEO stays in English, like the sitemap and the canonical URLs.
  const source = COURSES.find((item) => item.id === course.id) ?? course;
  const count = course.lessons.filter((lesson) => completed.includes(lessonKey(course, lesson))).length;
  const next = course.lessons.find((lesson) => !completed.includes(lessonKey(course, lesson))) ?? course.lessons[0];
  const totalMinutes = course.lessons.reduce((sum, lesson) => sum + lesson.minutes, 0);

  usePageSeo({
    title: `${source.title} Course — Syllabus & Labs`,
    description: source.description,
    path: `/app/courses/${course.id}`,
    jsonLd: {
      "@context": "https://schema.org",
      "@type": "Course",
      name: source.title,
      description: source.description,
      provider: {
        "@type": "Organization",
        name: "Furina ML",
        sameAs: "https://furina.nevatal.id",
      },
      hasCourseInstance: {
        "@type": "CourseInstance",
        courseMode: "Online",
        courseWorkload: studyTime(totalMinutes),
      },
    },
  });
  return (
    <div className="p-5 sm:p-8">
      <Link to="/app/courses" className="text-small">{t("coursePages.overview.allCourses")}</Link>
      <header className="border-b border-rule pb-6 mt-6 mb-8">
        <p className="field-label mb-3">{labels.track(course.track)} · {labels.level(course.level)}</p>
        <h1 ref={headingRef} tabIndex={-1} className="text-h1 mb-4 focus:outline-none">{course.title}</h1>
        <p className="prose-page text-lead mb-4">{course.description}</p>
        <p className="text-small text-ink-muted mb-5">{t("coursePages.overview.lessonStudyTime", { count: course.lessons.length, time: labels.studyTime(totalMinutes) })} · {course.practiceMode === "notebook" ? t("coursePages.overview.notebookSuffix") : course.lab ? t("coursePages.overview.pythonCapstoneSuffix") : course.capstone ? t("coursePages.overview.workbenchCapstoneSuffix") : t("coursePages.overview.workbenchSuffix")}</p>
        <p className="text-small mb-5"><span className="field-label">{t("coursePages.overview.dependencies")}</span> {labels.tier(course.dependencyTier)}{course.toolchain && <> · {course.toolchain}</>}</p>
        <Link to={lessonPath(course, next)} className="btn btn-primary">{count === course.lessons.length ? t("coursePages.overview.reviewCourse") : count ? t("coursePages.overview.continueCourse") : t("coursePages.overview.startFirstLesson")}</Link>
        <p className="text-small mt-4 mb-2">{t("coursePages.overview.checksComplete", { count, total: course.lessons.length })}</p>
        <progress className="course-progress" value={count} max={course.lessons.length} aria-label={t("coursePages.overview.courseProgressLabel", { title: course.title })} />
      </header>
      <div className="grid lg:grid-cols-2 gap-8 mb-8">
        <section><h2 className="panel-title">{t("coursePages.overview.whatYouLearn")}</h2><ul className="list-disc pl-5 space-y-2">{course.outcomes.map((item) => <li key={item}>{item}</li>)}</ul></section>
        <section>
          <h2 className="panel-title">{t("coursePages.overview.beforeYouStart")}</h2>
          <ul className="list-disc pl-5 space-y-2">{course.prerequisites.map((item) => <li key={item}>{item}</li>)}</ul>
          {course.prerequisiteCourses.length > 0 && <p className="text-small mt-4">{t("coursePages.overview.suggestedCourses")} {course.prerequisiteCourses.map((id, index) => <span key={id}>{index > 0 && ", "}<Link to={`/app/courses/${id}`}>{courses.find((item) => item.id === id)?.title}</Link></span>)}</p>}
        </section>
      </div>
      <section aria-labelledby="syllabus-title">
        <h2 id="syllabus-title" className="panel-title">{t("coursePages.overview.syllabus")}</h2>
        <ol className="divide-y divide-rule">
          {course.lessons.map((lesson, index) => (
            <li key={lesson.id} className="py-4">
              <div className="flex flex-wrap justify-between gap-2">
                <h3 className="text-h3"><Link to={lessonPath(course, lesson)}>{index + 1}. {lesson.title}</Link></h3>
                <span className="text-small text-ink-muted">{completed.includes(lessonKey(course, lesson)) ? t("coursePages.overview.complete") : t("lesson.minutes", { count: lesson.minutes })}</span>
              </div>
              <p className="text-small text-ink-muted mt-2 max-w-measure">{lesson.intro}</p>
            </li>
          ))}
        </ol>
      </section>
      {course.lessons.some((lesson) => lesson.notebook) && (
        <section className="callout my-8" aria-labelledby="course-notebooks-title">
          <p className="field-label mb-2">{t("coursePages.overview.notebookLabel")} · {labels.tier(course.dependencyTier)}</p>
          <h2 id="course-notebooks-title" className="text-h3 mb-3">{t("coursePages.overview.notebooks")}</h2>
          <p className="mb-4 max-w-measure">{course.toolchain ? t("coursePages.overview.compiledNotebookHelp") : t("coursePages.overview.browserNotebookHelp")} {t("coursePages.overview.notebookHelpSuffix")}</p>
          <ol className="list-decimal pl-5 space-y-2 text-small">
            {course.lessons.filter((lesson, index, all) => lesson.notebook && all.findIndex((other) => other.notebook?.path === lesson.notebook?.path) === index).map((lesson) => (
              <li key={lesson.id}><Link to={lessonPath(course, lesson)}>{lesson.notebook?.title}</Link> <span className="text-ink-muted">· {lesson.notebook?.path.split("/").pop()}</span></li>
            ))}
          </ol>
        </section>
      )}
      <CourseLab course={course} />
      <CourseCapstone course={course} />
      <section className="border-t border-rule pt-5 mt-8">
        <h2 className="text-h3 mb-3">{t("coursePages.overview.primarySources")}</h2>
        <ul className="list-disc pl-5 space-y-2 text-small">{course.references.map((reference) => <li key={reference.url}><a href={reference.url} target="_blank" rel="noreferrer">{reference.title}<span className="sr-only"> {t("coursePages.overview.opensInNewTab")}</span></a></li>)}</ul>
      </section>
    </div>
  );
}
