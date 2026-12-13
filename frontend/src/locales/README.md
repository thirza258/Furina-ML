# Locale resources

Each locale JSON file is the contents of an i18next `translation` namespace.
Load it under `resources[locale].translation` when the app is wired to i18next.
The resources use nested keys and i18next interpolation syntax such as
`{{count}}`. Ordered course data stays in arrays; retrieve those values with
`returnObjects: true` when needed. Locale assets are intentionally not imported
by the app yet.

The files are `id` (Indonesian), `ru` (Russian), `es` (Spanish), `ja`
(Japanese), and `zh` (Mandarin Chinese, Simplified).

`courseCatalog` contains the frontend course data, keyed by stable course ID.
Its `lessons` objects are keyed by stable lesson ID; ordered lists such as
outcomes, exercises, quiz choices, and references remain arrays. Executable
code, IDs, filenames, notebook paths, and reference URLs retain their source
values. `coursePages` holds the surrounding course-library, overview, lesson,
quiz, notebook, lab, capstone, and interactive-example UI copy.
