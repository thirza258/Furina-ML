/**
 * Interface translations (i18next).
 *
 * `src/locales/en.json` is the English source for every UI key and is bundled.
 * The other locales are large (their `courseCatalog` translates all course
 * text), so each is a separate chunk, fetched the first time that language is
 * chosen. Course data itself stays in `src/data/courses/`; translations are
 * laid over it by `useLocalizedCourses`, never written back.
 *
 * The chosen language is remembered per browser. Without a stored choice the
 * browser's preferred languages decide, and anything unsupported is English.
 */
import i18n from "i18next";
import { initReactI18next } from "react-i18next";

import en from "../locales/en.json";

export const LANGUAGES = [
  { code: "en", label: "English" },
  { code: "es", label: "Español" },
  { code: "id", label: "Bahasa Indonesia" },
  { code: "ja", label: "日本語" },
  { code: "ru", label: "Русский" },
  { code: "zh", label: "中文（简体）" },
] as const;

export type LanguageCode = (typeof LANGUAGES)[number]["code"];

const CODES: readonly string[] = LANGUAGES.map((language) => language.code);
const STORAGE_KEY = "furina-ml.language";

/** One lazily loaded chunk per locale file; en.json is already bundled. */
const LOCALE_LOADERS = import.meta.glob<{ default: Record<string, unknown> }>([
  "../locales/*.json",
  "!../locales/en.json",
]);

function isLanguage(value: string | null | undefined): value is LanguageCode {
  return typeof value === "string" && CODES.includes(value);
}

function storedLanguage(): LanguageCode | null {
  try {
    const value = window.localStorage.getItem(STORAGE_KEY);
    return isLanguage(value) ? value : null;
  } catch {
    return null;
  }
}

function rememberLanguage(code: LanguageCode): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, code);
  } catch {
    /* Remembering the language is a convenience only. */
  }
}

/** The first browser-preferred language we support, matched on its primary subtag (zh-CN → zh). */
function browserLanguage(): LanguageCode {
  const preferred = typeof navigator === "undefined" ? [] : navigator.languages ?? [navigator.language];
  for (const tag of preferred) {
    const primary = tag?.toLowerCase().split("-")[0];
    if (isLanguage(primary)) return primary;
  }
  return "en";
}

async function loadLanguage(code: LanguageCode): Promise<void> {
  if (code === "en" || i18n.hasResourceBundle(code, "translation")) return;
  const loader = LOCALE_LOADERS[`../locales/${code}.json`];
  if (!loader) throw new Error(`No translations for ${code}`);
  const resources = await loader();
  i18n.addResourceBundle(code, "translation", resources.default, true, true);
}

function applyDocumentLanguage(code: LanguageCode): void {
  if (typeof document !== "undefined") document.documentElement.lang = code;
}

/** Switch the interface language, loading its translations first. Falls back to English on failure. */
export async function setLanguage(code: LanguageCode): Promise<void> {
  try {
    await loadLanguage(code);
  } catch {
    code = "en";
  }
  await i18n.changeLanguage(code);
  rememberLanguage(code);
  applyDocumentLanguage(code);
}

export function currentLanguage(): LanguageCode {
  const code = i18n.resolvedLanguage ?? i18n.language;
  return isLanguage(code) ? code : "en";
}

void i18n.use(initReactI18next).init({
  resources: { en: { translation: en } },
  lng: "en",
  fallbackLng: "en",
  supportedLngs: [...CODES],
  interpolation: { escapeValue: false },
  returnNull: false,
  react: { useSuspense: false },
});

/** Resolves once the initial language (stored, then browser, then English) is ready to render. */
export const i18nReady: Promise<void> = (async () => {
  const initial = storedLanguage() ?? browserLanguage();
  if (initial === "en") {
    applyDocumentLanguage("en");
    return;
  }
  try {
    await loadLanguage(initial);
    await i18n.changeLanguage(initial);
    applyDocumentLanguage(initial);
  } catch {
    applyDocumentLanguage("en");
  }
})();

export default i18n;
