/**
 * Checks the interface translations. Run with `npm run check:i18n`.
 *
 * Fails when:
 * - a translation key used in src/ is missing from src/locales/en.json;
 * - a locale's UI keys differ from en.json's (courseCatalog aside; English may
 *   add i18next plural forms such as `_one`/`_other`);
 * - a translated value drops or invents an interpolation placeholder;
 * - laying a locale's courseCatalog over the course data would change anything
 *   that identifies or drives behaviour (ids, enums, paths, code, URLs, answers).
 *
 * Prints, without failing, the translated text that cannot be used and so
 * stays English: missing courses or lessons, and arrays of a different length.
 */
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

import { COURSES } from "../src/data/courseCatalogue";
import type { Course } from "../src/data/courseCatalogue";
import { localizeCourses } from "../src/i18n/localizeCourses";

type Json = Record<string, unknown>;

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const SRC = join(ROOT, "src");
const LOCALES = join(SRC, "locales");
const NAMESPACES = ["common", "navigation", "account", "workspace", "courses", "lesson", "notebook", "coursePages"];
const PLURAL = /_(zero|one|two|few|many|other)$/;
// Sentence fragments the locales also ship as whole sentences with
// placeholders; the code uses the whole sentence, so these stay unused.
const SUPERSEDED = new Set([
  "coursePages.widgets.AdvancedCourseExperiments.duration-9693aea",
  "coursePages.widgets.NotebookSubmission.could-not-be-graded-2469948",
  "coursePages.widgets.NotebookSubmission.look-for-b4e32b7",
]);

const errors: string[] = [];
const warnings: string[] = [];

function readJson(path: string): Json {
  return JSON.parse(readFileSync(path, "utf8")) as Json;
}

function leaves(value: unknown, prefix = "", out = new Map<string, string>()): Map<string, string> {
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    for (const [key, child] of Object.entries(value)) leaves(child, prefix ? `${prefix}.${key}` : key, out);
  } else {
    out.set(prefix, String(value));
  }
  return out;
}

function placeholders(value: string): string {
  return [...value.matchAll(/\{\{(\w+)\}\}/g)].map((match) => match[1]).sort().join(",");
}

function sourceFiles(directory: string): string[] {
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) return entry.name === "locales" ? [] : sourceFiles(path);
    return /\.(ts|tsx)$/.test(entry.name) ? [path] : [];
  });
}

const en = readJson(join(LOCALES, "en.json"));
const enLeaves = leaves(en);
const hasKey = (key: string) => enLeaves.has(key) || enLeaves.has(`${key}_other`);

// 1. Every key the code names exists in English.
const keyPattern = new RegExp(`["'\`]((?:${NAMESPACES.join("|")})\\.[A-Za-z0-9_.-]+)["'\`]`, "g");
for (const file of sourceFiles(SRC)) {
  const source = readFileSync(file, "utf8");
  const name = relative(ROOT, file);
  // Widgets name keys relative to a KEY_PREFIX, sometimes through a data field
  // such as `label: "..."`; every one must exist, and every key under the
  // prefix must be used, or an English string was left unconverted.
  const prefix = source.match(/const KEY_PREFIX = "([^"]+)"/)?.[1];
  for (const match of source.matchAll(keyPattern)) {
    if (match[1] !== prefix && !hasKey(match[1])) errors.push(`${name}: unknown key ${match[1]}`);
  }
  if (!prefix) continue;
  const known = [...enLeaves.keys()].filter((key) => key.startsWith(`${prefix}.`)).map((key) => key.slice(prefix.length + 1));
  const literals = new Set([...source.matchAll(/"([^"\n]+)"/g)].map((match) => match[1]));
  for (const match of source.matchAll(/\bt\("([^"]+)"/g)) {
    if (!known.includes(match[1]) && !known.includes(`${match[1]}_other`)) errors.push(`${name}: unknown key ${prefix}.${match[1]}`);
  }
  for (const literal of literals) {
    if (/-[0-9a-f]{7}$/.test(literal) && !known.includes(literal)) errors.push(`${name}: unknown key ${prefix}.${literal}`);
  }
  for (const key of known) {
    if (!literals.has(key.replace(PLURAL, "")) && !SUPERSEDED.has(`${prefix}.${key}`)) errors.push(`${name}: ${prefix}.${key} is never used`);
  }
}

// 2 and 3. Same UI keys and placeholders in every locale.
const locales = readdirSync(LOCALES).filter((name) => name.endsWith(".json") && name !== "en.json");
for (const name of locales) {
  const locale = readJson(join(LOCALES, name));
  const { courseCatalog, ...ui } = locale;
  const uiLeaves = leaves(ui);
  for (const key of uiLeaves.keys()) {
    if (!enLeaves.has(key)) errors.push(`${name}: key ${key} is not in en.json`);
  }
  for (const [key, english] of enLeaves) {
    const base = key.replace(PLURAL, "");
    const translated = uiLeaves.get(base);
    if (translated === undefined) {
      if (!PLURAL.test(key)) errors.push(`${name}: missing ${key}`);
      continue;
    }
    if (placeholders(english) !== placeholders(translated)) {
      errors.push(`${name}: ${key} placeholders {${placeholders(translated)}} differ from English {${placeholders(english)}}`);
    }
  }

  // 4. The overlay changes text only.
  const catalog = (courseCatalog ?? {}) as Json;
  const localized = localizeCourses(COURSES, catalog);
  const structure = (course: Course) => JSON.stringify({
    id: course.id, level: course.level, track: course.track, practiceMode: course.practiceMode,
    tier: course.dependencyTier, toolchain: course.toolchain, toolPath: course.toolPath,
    prerequisiteCourses: course.prerequisiteCourses, next: course.nextCourseId,
    urls: course.references.map((reference) => reference.url),
    lab: course.lab && [course.lab.filename, course.lab.requirementsFile, course.lab.guide?.filename, course.lab.exercises.length],
    capstone: course.capstone && [course.capstone.deliverables.length, course.capstone.rubric.length],
    lessons: course.lessons.map((lesson) => ({
      id: lesson.id, minutes: lesson.minutes, experiment: lesson.experiment, notebook: lesson.notebook?.path,
      code: lesson.code?.source, answer: lesson.quiz.correctIndex, options: lesson.quiz.options.length,
      sections: lesson.sections.length, practice: lesson.practice.length,
      urls: lesson.references?.map((reference) => reference.url),
    })),
  });
  COURSES.forEach((course, index) => {
    if (structure(course) !== structure(localized[index])) errors.push(`${name}: overlay changed the structure of ${course.id}`);
  });

  // Translated text that cannot be applied, and so stays English.
  for (const course of COURSES) {
    const translated = catalog[course.id] as Json | undefined;
    if (!translated) { warnings.push(`${name}: no translation for course ${course.id}`); continue; }
    const lessons = (translated.lessons ?? {}) as Json;
    for (const lesson of course.lessons) {
      const entry = lessons[lesson.id] as Json | undefined;
      if (!entry) { warnings.push(`${name}: ${course.id}/${lesson.id} not translated`); continue; }
      const quiz = (entry.quiz ?? {}) as Json;
      const lengthChecks: [string, unknown, unknown[]][] = [
        ["sections", entry.sections, lesson.sections], ["practice", entry.practice, lesson.practice],
        ["quiz.options", quiz.options, lesson.quiz.options],
      ];
      for (const [field, value, source] of lengthChecks) {
        if (Array.isArray(value) && value.length !== source.length) {
          warnings.push(`${name}: ${course.id}/${lesson.id} ${field} has ${value.length} items, source ${source.length}; English kept`);
        }
      }
    }
    for (const id of Object.keys(lessons)) {
      if (!course.lessons.some((lesson) => lesson.id === id)) warnings.push(`${name}: ${course.id}/${id} has no source lesson`);
    }
  }
  for (const id of Object.keys(catalog)) {
    if (!COURSES.some((course) => course.id === id)) warnings.push(`${name}: course ${id} has no source course`);
  }
}

for (const warning of warnings) console.warn(`warning: ${warning}`);
for (const error of errors) console.error(`error: ${error}`);
console.log(`i18n: ${enLeaves.size} English keys, ${locales.length} locales, ${errors.length} errors, ${warnings.length} warnings`);
process.exit(errors.length ? 1 : 0);
