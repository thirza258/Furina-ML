import { useState } from "react";
import { useTranslation } from "react-i18next";

import { LANGUAGES, currentLanguage, setLanguage } from "../i18n";
import type { LanguageCode } from "../i18n";

/**
 * Interface language. Each option is written in its own language, so a reader
 * can find theirs whatever the page is currently showing.
 */
export default function LanguageSwitcher() {
  // Re-render when the language changes elsewhere.
  const { t } = useTranslation();
  const label = t("common.labels.language");
  const [switching, setSwitching] = useState(false);

  return (
    <label className="flex items-baseline gap-2">
      <span aria-hidden="true" className="field-label">🌐</span>
      <select
        // Keep the English word too, so the control can be found from any language.
        aria-label={label === "Language" ? label : `${label} · Language`}
        value={currentLanguage()}
        disabled={switching}
        onChange={(event) => {
          setSwitching(true);
          void setLanguage(event.target.value as LanguageCode).finally(() => setSwitching(false));
        }}
        className="bg-paper-raised border border-rule-strong rounded-control text-small px-2 py-1 cursor-pointer disabled:opacity-60"
      >
        {LANGUAGES.map((language) => (
          <option key={language.code} value={language.code} lang={language.code}>
            {language.label}
          </option>
        ))}
      </select>
    </label>
  );
}
