import { useCallback, useMemo } from "react";
import { useTranslation } from "react-i18next";

import { COURSES } from "../data/courseCatalogue";
import type { Course, CourseLevel, CourseTrack, DependencyTier } from "../data/courseCatalogue";
import { localizeCourses } from "./localizeCourses";

/**
 * The course catalogue in the current language. Ids, paths and progress keys
 * are the same in every language, so URLs and saved progress never change
 * when the reader switches.
 */
export function useLocalizedCourses(): Course[] {
  const { i18n } = useTranslation();
  const language = i18n.resolvedLanguage ?? i18n.language;
  return useMemo(
    () => (language === "en" ? COURSES : localizeCourses(COURSES, i18n.getResource(language, "translation", "courseCatalog"))),
    [i18n, language]
  );
}

const TRACK_KEYS: Record<CourseTrack, string> = {
  "Mathematics": "courses.tracks.mathematics",
  "Tabular ML": "courses.tracks.tabularMl",
  "Time series": "courses.tracks.timeSeries",
  "Deep learning": "courses.tracks.deepLearning",
  "Language": "courses.tracks.language",
  "Multimodal": "courses.tracks.multimodal",
  "Speech": "courses.tracks.speech",
  "ML systems": "courses.tracks.mlSystems",
};

const LEVEL_KEYS: Record<CourseLevel, string> = {
  Beginner: "courses.beginner",
  Intermediate: "courses.intermediate",
  Advanced: "courses.advanced",
};

/** Display helpers for course fields whose stored values are English enums. */
export function useCourseLabels() {
  const { t } = useTranslation();
  const track = useCallback((value: CourseTrack) => t(TRACK_KEYS[value]), [t]);
  const level = useCallback((value: CourseLevel) => t(LEVEL_KEYS[value]), [t]);
  const tier = useCallback(
    (value: DependencyTier) => t("coursePages.overview.dependencyTier", {
      tier: value,
      dependencies: t(`coursePages.overview.dependencyOptions.${value}`),
    }),
    [t]
  );
  const studyTime = useCallback((minutes: number) => {
    const hours = Math.floor(minutes / 60);
    const remainder = minutes % 60;
    if (!hours) return t("lesson.minutes", { count: minutes });
    // "2h" and "2時間" stay joined; a word such as "jam" takes a space.
    const hourLabel = t("common.labels.hours");
    const hourText = /^[\p{Script=Latin}\p{Script=Cyrillic}]{2,}$/u.test(hourLabel) ? `${hours} ${hourLabel}` : `${hours}${hourLabel}`;
    return remainder ? `${hourText} ${t("lesson.minutes", { count: remainder })}` : hourText;
  }, [t]);
  return { track, level, tier, studyTime };
}
