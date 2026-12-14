/**
 * Lays a locale's `courseCatalog` over the English course data.
 *
 * Only display text is taken from a translation. Everything that identifies
 * or drives behaviour stays the source value whatever a locale says: ids,
 * level and track (the filters compare these), practice mode, dependency
 * tier, prerequisite and next-course ids, minutes, notebook paths, code,
 * reference URLs, lab file names and the quiz's correct answer. An array is
 * only replaced when the translation has the same length, so a positional
 * field such as `quiz.correctIndex` keeps pointing at the right option.
 */
import type { Course, CourseLesson, CourseReference } from "../data/courses/types";

type Json = Record<string, unknown>;

function record(value: unknown): Json | undefined {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? (value as Json) : undefined;
}

function text(value: unknown, fallback: string): string {
  return typeof value === "string" && value.trim() ? value : fallback;
}

function texts(value: unknown, fallback: string[]): string[] {
  if (!Array.isArray(value) || value.length !== fallback.length) return fallback;
  return fallback.map((item, index) => text(value[index], item));
}

function references(value: unknown, fallback: CourseReference[]): CourseReference[] {
  if (!Array.isArray(value) || value.length !== fallback.length) return fallback;
  return fallback.map((reference, index) => ({
    ...reference,
    title: text(record(value[index])?.title, reference.title),
  }));
}

function localizeLesson(lesson: CourseLesson, translated: Json | undefined): CourseLesson {
  if (!translated) return lesson;
  const sections = Array.isArray(translated.sections) && translated.sections.length === lesson.sections.length
    ? lesson.sections.map((section, index) => {
      const source = record((translated.sections as unknown[])[index]);
      return { title: text(source?.title, section.title), body: text(source?.body, section.body) };
    })
    : lesson.sections;
  const example = record(translated.example);
  const code = record(translated.code);
  const notebook = record(translated.notebook);
  const quiz = record(translated.quiz);
  return {
    ...lesson,
    title: text(translated.title, lesson.title),
    intro: text(translated.intro, lesson.intro),
    sections,
    example: { title: text(example?.title, lesson.example.title), body: text(example?.body, lesson.example.body) },
    code: lesson.code && {
      ...lesson.code,
      title: text(code?.title, lesson.code.title),
      explanation: text(code?.explanation, lesson.code.explanation),
    },
    notebook: lesson.notebook && { ...lesson.notebook, title: text(notebook?.title, lesson.notebook.title) },
    practice: texts(translated.practice, lesson.practice),
    references: lesson.references && references(translated.references, lesson.references),
    quiz: {
      ...lesson.quiz,
      question: text(quiz?.question, lesson.quiz.question),
      options: texts(quiz?.options, lesson.quiz.options),
      explanation: text(quiz?.explanation, lesson.quiz.explanation),
    },
  };
}

export function localizeCourse(course: Course, translated: Json | undefined): Course {
  if (!translated) return course;
  const lessons = record(translated.lessons);
  const lab = record(translated.lab);
  const guide = record(lab?.guide);
  const capstone = record(translated.capstone);
  return {
    ...course,
    title: text(translated.title, course.title),
    description: text(translated.description, course.description),
    prerequisites: texts(translated.prerequisites, course.prerequisites),
    outcomes: texts(translated.outcomes, course.outcomes),
    references: references(translated.references, course.references),
    lab: course.lab && {
      ...course.lab,
      title: text(lab?.title, course.lab.title),
      description: text(lab?.description, course.lab.description),
      exercises: texts(lab?.exercises, course.lab.exercises),
      guide: course.lab.guide && { ...course.lab.guide, title: text(guide?.title, course.lab.guide.title) },
    },
    capstone: course.capstone && {
      ...course.capstone,
      title: text(capstone?.title, course.capstone.title),
      brief: text(capstone?.brief, course.capstone.brief),
      deliverables: texts(capstone?.deliverables, course.capstone.deliverables),
      rubric: texts(capstone?.rubric, course.capstone.rubric),
    },
    lessons: course.lessons.map((lesson) => localizeLesson(lesson, record(lessons?.[lesson.id]))),
  };
}

/** Every course with the catalog's translations applied; `catalog` is a locale's `courseCatalog`. */
export function localizeCourses(courses: Course[], catalog: unknown): Course[] {
  const byId = record(catalog);
  if (!byId) return courses;
  return courses.map((course) => localizeCourse(course, record(byId[course.id])));
}
