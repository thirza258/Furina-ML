# Locale resources

Each locale JSON file is the contents of an i18next `translation` namespace.
The resources use nested keys and i18next interpolation syntax such as
`{{count}}`. Ordered course data stays in arrays.

`src/i18n/index.ts` wires them to i18next. `en.json` is the English source
for the interface keys and is bundled with the app; the other locales are
loaded on demand when a reader picks one in the language switcher. English
course content stays in `src/data/courses/`; `src/i18n/localizeCourses.ts`
lays a locale's `courseCatalog` over it, replacing display text only.

Run `npm run check:i18n` after changing a key: it fails when code uses a key
that `en.json` lacks, when a locale's keys or `{{placeholders}}` differ from
English, or when the course overlay would change an id, path, URL or answer.

To add a key, put its English in `en.json`, then fill the other locales with
`scripts/argos_translate.py`. It machine-translates, offline with Argos
Translate, only the keys a locale is missing, and never touches existing
translations. Review what it prints before committing: short labels in
particular can come out with the wrong sense. Its header describes setup
(`--install-models`, `--dry-run`).

The files are `id` (Indonesian), `ru` (Russian), `es` (Spanish), `ja`
(Japanese), and `zh` (Mandarin Chinese, Simplified).

`courseCatalog` contains the frontend course data, keyed by stable course ID.
Its `lessons` objects are keyed by stable lesson ID; ordered lists such as
outcomes, exercises, quiz choices, and references remain arrays. Executable
code, IDs, filenames, notebook paths, and reference URLs retain their source
values. `coursePages` holds the surrounding course-library, overview, lesson,
quiz, notebook, lab, capstone, and interactive-example UI copy.
