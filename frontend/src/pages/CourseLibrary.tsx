import { useMemo } from "react";
import type { ReactNode, RefObject } from "react";
import { useTranslation } from "react-i18next";
import { Link, useSearchParams } from "react-router-dom";
import { COURSES, lessonKey, lessonPath } from "../data/courseCatalogue";
import type { Course, CourseLevel } from "../data/courseCatalogue";
import { usePageSeo } from "../hooks/usePageSeo";
import { useCourseLabels, useLocalizedCourses } from "../i18n/useCourses";

// Filter values are the stored English enums, so shared ?level= and ?track=
// links work in every language; only their labels are translated.
const TRACKS = [...new Set(COURSES.map((course) => course.track))];
const LEVELS: CourseLevel[] = ["Beginner", "Intermediate", "Advanced"];
const LESSON_COUNT = COURSES.reduce((sum, course) => sum + course.lessons.length, 0);

/** Search matches the text the reader sees, in their language. */
function searchIndex(courses: Course[]): Map<string, string> {
  return new Map(courses.map((course) => [course.id,
    [course.title, course.description, ...course.outcomes, ...course.lessons.flatMap((lesson) =>
      [lesson.title, lesson.intro, ...lesson.sections.map((section) => section.body)]
    )].join(" ").toLocaleLowerCase(),
  ]));
}

export default function CourseLibrary({ completed, persistenceNote, headingRef }: {
  completed: string[]; persistenceNote: ReactNode; headingRef: RefObject<HTMLHeadingElement | null>;
}) {
  usePageSeo({
    title: "Machine Learning & AI Courses — Hands-on Labs & Capstones",
    description:
      `Explore ${COURSES.length} self-paced courses and ${LESSON_COUNT} lessons, from the maths and neural networks from scratch to tabular ML, transformers, LLMs, vision-language and voice models, with notebooks you complete in the browser.`,
    path: "/app/courses",
    jsonLd: {
      "@context": "https://schema.org",
      "@type": "ItemList",
      name: "Furina ML Courses",
      itemListElement: COURSES.map((course, i) => ({
        "@type": "ListItem",
        position: i + 1,
        name: course.title,
        url: `https://furina.nevatal.id/app/courses/${course.id}`,
      })),
    },
  });

  const { t } = useTranslation();
  const labels = useCourseLabels();
  const courses = useLocalizedCourses();
  const index = useMemo(() => searchIndex(courses), [courses]);
  const [search, setSearch] = useSearchParams();
  const query = search.get("q") ?? "";
  const level = search.get("level") ?? "";
  const track = search.get("track") ?? "";
  const words = query.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
  const filtered = courses.filter((course) => (!level || course.level === level)
    && (!track || course.track === track)
    && words.every((word) => index.get(course.id)?.includes(word)));
  const totalLessons = LESSON_COUNT;
  const pythonLabs = courses.filter((course) => course.lab).length;
  const notebooks = new Set(courses.flatMap((course) => course.lessons.flatMap((lesson) => lesson.notebook ? [lesson.notebook.path] : []))).size;
  const updateFilter = (key: string, value: string) => setSearch((previous) => {
    const next = new URLSearchParams(previous);
    if (value) next.set(key, value); else next.delete(key);
    return next;
  }, { replace: true });

  return (
    <div className="p-5 sm:p-8">
      <header className="border-b border-rule pb-7 mb-8">
        <p className="field-label mb-3">{t("coursePages.library.eyebrow")}</p>
        <h1 ref={headingRef} tabIndex={-1} className="text-h1 mb-4 focus:outline-none">{t("coursePages.library.heading")}</h1>
        <p className="prose-page text-lead mb-5">{t("coursePages.library.intro")}</p>
        <p className="text-small mb-4">{t("coursePages.library.academyPrompt")} <Link to="/app/datascience/academy">{t("coursePages.library.academyLink")}</Link>.</p>
        <div className="flex flex-wrap gap-x-6 gap-y-2 text-small mb-4"><span>{t("coursePages.library.stats.courses", { count: courses.length })}</span><span>{t("coursePages.library.stats.lessons", { count: totalLessons })}</span><span>{t("coursePages.library.stats.pythonLabs", { count: pythonLabs })}</span><span>{t("coursePages.library.stats.notebooks", { count: notebooks })}</span><span>{t("coursePages.library.stats.levelRange")}</span></div>
        {persistenceNote}
      </header>
      <section className="mb-8" aria-label={t("coursePages.library.progressTitle")}>
        <div className="flex flex-wrap justify-between items-baseline gap-3 mb-2"><h2 className="text-h3">{t("coursePages.library.progressHeading")}</h2><span className="text-small tabular">{t("coursePages.library.checksComplete", { count: completed.length, total: totalLessons })}</span></div>
        <progress value={completed.length} max={totalLessons} aria-label={t("coursePages.library.totalProgress")} className="course-progress" />
      </section>
      <details className="border-y border-rule py-4 mb-8">
        <summary className="font-medium cursor-pointer min-h-11 flex items-center">{t("coursePages.library.suggestedPath")}</summary>
        <ol className="grid sm:grid-cols-2 xl:grid-cols-4 gap-3 mt-4 text-small">
          {courses.map((course, position) => <li key={course.id}><Link to={`/app/courses/${course.id}`}>{position + 1}. {course.title}</Link></li>)}
        </ol>
        <p className="text-small text-ink-muted mt-4">{t("coursePages.library.pathDescription")}</p>
      </details>
      <section className="mb-8" aria-label={t("coursePages.library.findCourse")}>
        <div className="grid sm:grid-cols-2 xl:grid-cols-[2fr_1fr_1fr] gap-4">
          <label className="block sm:col-span-2 xl:col-span-1"><span className="field-label block mb-2">{t("coursePages.library.searchLabel")}</span><input type="search" value={query} onChange={(event) => updateFilter("q", event.target.value)} placeholder={t("coursePages.library.searchPlaceholder")} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-3 rounded-control text-small" /></label>
          <label className="block"><span className="field-label block mb-2">{t("coursePages.library.level")}</span><select value={level} onChange={(event) => updateFilter("level", event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-3 rounded-control text-small"><option value="">{t("coursePages.library.allLevels")}</option>{LEVELS.map((item) => <option key={item} value={item}>{labels.level(item)}</option>)}</select></label>
          <label className="block"><span className="field-label block mb-2">{t("coursePages.library.topic")}</span><select value={track} onChange={(event) => updateFilter("track", event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper-raised px-3 rounded-control text-small"><option value="">{t("coursePages.library.allTopics")}</option>{TRACKS.map((item) => <option key={item} value={item}>{labels.track(item)}</option>)}</select></label>
        </div>
        <div className="flex items-center justify-between gap-3 mt-4"><p role="status" className="text-small text-ink-muted">{t("coursePages.library.resultCount", { shown: filtered.length, total: courses.length })}</p>{(query || level || track) && <button type="button" className="btn btn-secondary" onClick={() => setSearch({})}>{t("coursePages.library.clearFilters")}</button>}</div>
      </section>
      {filtered.length === 0 && <div className="callout"><h2 className="text-h3 mb-2">{t("coursePages.library.noMatch")}</h2><p>{t("coursePages.library.noMatchHelp")}</p></div>}
      <div className="grid lg:grid-cols-2 gap-x-8 gap-y-10">
        {filtered.map((course) => {
          const count = course.lessons.filter((lesson) => completed.includes(lessonKey(course, lesson))).length;
          const next = course.lessons.find((lesson) => !completed.includes(lessonKey(course, lesson))) ?? course.lessons[0];
          const done = count === course.lessons.length;
          return (
            <section key={course.id} className="border-t-2 border-primary pt-5 flex flex-col" aria-labelledby={`course-title-${course.id}`}>
              <p className="field-label mb-2">{labels.track(course.track)} · {labels.level(course.level)}</p>
              <p className="text-caption text-ink-muted mb-2">{labels.tier(course.dependencyTier)}{course.toolchain && <> · {course.toolchain}</>}</p>
              <h2 id={`course-title-${course.id}`} className="text-h2 mb-3"><Link to={`/app/courses/${course.id}`} className="text-ink no-underline">{course.title}</Link></h2>
              <p className="mb-4">{course.description}</p>
              <p className="text-small text-ink-muted mb-4">{t("coursePages.library.stats.lessons", { count: course.lessons.length })} · {t("coursePages.library.studyAndExercises", { time: labels.studyTime(course.lessons.reduce((sum, lesson) => sum + lesson.minutes, 0)) })} · {course.practiceMode === "notebook" ? t("coursePages.library.notebookFormat") : course.lab ? t("coursePages.library.pythonLabFormat") : t("coursePages.library.workbenchFormat")}</p>
              <ul className="list-disc pl-5 space-y-1 text-small mb-5">{course.outcomes.map((outcome) => <li key={outcome}>{outcome}</li>)}</ul>
              <details className="mb-5 border-y border-rule py-2">
                <summary className="cursor-pointer min-h-11 py-2 text-small">{t("coursePages.library.exploreLessons", { count: course.lessons.length })}</summary>
                <ol className="divide-y divide-rule text-small">{course.lessons.map((lesson, position) => <li key={lesson.id}><Link to={lessonPath(course, lesson)} className="block py-3">{position + 1}. {lesson.title}{completed.includes(lessonKey(course, lesson)) && <span className="text-state-good"> {t("coursePages.library.completeMarker")}</span>}</Link></li>)}</ol>
              </details>
              <div className="mt-auto">
                <p className="text-small mb-2">{done ? t("coursePages.library.allChecksComplete") : t("courses.checksComplete", { count, total: course.lessons.length })}</p>
                <progress value={count} max={course.lessons.length} aria-label={t("coursePages.library.courseProgressLabel", { title: course.title })} className="course-progress mb-4" />
                <div className="flex flex-wrap gap-3">
                  <Link to={lessonPath(course, next)} className="btn btn-primary flex-grow" aria-label={t(done ? "coursePages.library.reviewCourseAriaLabel" : count ? "coursePages.library.continueCourseAriaLabel" : "coursePages.library.startCourseAriaLabel", { title: course.title })}>{done ? t("coursePages.library.reviewLessons") : count ? t("coursePages.library.continueCourse") : t("coursePages.library.startCourse")} →</Link>
                  <Link to={`/app/courses/${course.id}`} className="btn btn-secondary" aria-label={`${course.title} · ${t("coursePages.library.syllabusResources")}`}>{t("coursePages.library.syllabusResources")}</Link>
                </div>
              </div>
            </section>
          );
        })}
      </div>
      <p className="text-small text-ink-muted border-t border-rule pt-5 mt-10">{t("coursePages.library.footer")}</p>
    </div>
  );
}
