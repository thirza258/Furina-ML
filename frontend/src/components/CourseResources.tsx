import { useTranslation } from "react-i18next";

import type { Course } from "../data/courseCatalogue";

export function CourseLab({ course }: { course: Course }) {
  const { t } = useTranslation();
  if (!course.lab) return null;
  const requirementsFile = course.lab.requirementsFile === undefined ? "requirements.txt" : course.lab.requirementsFile;
  const setup = requirementsFile
    ? ["python3 -m venv .venv", "# macOS / Linux:", "source .venv/bin/activate", "# Windows PowerShell: .venv\\Scripts\\Activate.ps1", `python -m pip install -r ${requirementsFile}`, `python ${course.lab.filename}`].join("\n")
    : ["# Python 3.10+; uses only the standard library", `python3 ${course.lab.filename}`, `# Windows: python ${course.lab.filename}`].join("\n");
  return (
    <section className="callout my-8" aria-labelledby="course-lab-title">
      <p className="field-label mb-2">{course.practiceMode === "notebook" ? t("coursePages.lab.optionalPytorch") : t("coursePages.lab.downloadablePython")}</p>
      <h2 id="course-lab-title" className="text-h3 mb-3">{course.lab.title}</h2>
      <p className="mb-4 max-w-measure">{course.lab.description}</p>
      <div className="flex flex-wrap gap-3 mb-5">
        <a href={`/course-labs/${course.lab.filename}`} download className="btn btn-primary">{t("coursePages.lab.download", { filename: course.lab.filename })}</a>
        {requirementsFile && <a href={`/course-labs/${requirementsFile}`} download className="btn btn-secondary">{t("coursePages.lab.downloadRequirements")}</a>}
        <a href="/course-labs/README.md" download className="btn btn-secondary">{t("coursePages.lab.instructions")}</a>
        {course.lab.guide && <a href={`/course-labs/${course.lab.guide.filename}`} download className="btn btn-secondary">{course.lab.guide.title}</a>}
      </div>
      <h3 className="font-medium font-sans mb-2">{t("coursePages.lab.runEnvironment")}</h3>
      <p className="text-small text-ink-muted mb-3">{requirementsFile ? t("coursePages.lab.saveScriptAndRequirements") : t("coursePages.lab.saveScriptAndRun")} {t("coursePages.lab.localRun")}</p>
      <pre className="bg-paper-sunken border border-rule p-4 text-small overflow-x-auto" tabIndex={0} aria-label={t("coursePages.lab.setupCommands")}><code>{setup}</code></pre>
      <p className="text-small text-ink-muted mt-3">{t("coursePages.lab.generatedArtifacts")}</p>
      <h3 className="font-medium font-sans mt-5 mb-2">{t("coursePages.lab.extensions")}</h3>
      <ol className="list-decimal pl-5 space-y-2 text-small">{course.lab.exercises.map((exercise) => <li key={exercise}>{exercise}</li>)}</ol>
    </section>
  );
}

export function CourseCapstone({ course }: { course: Course }) {
  const { t } = useTranslation();
  if (!course.capstone) return null;
  return (
    <section className="border-t border-rule pt-6 my-8" aria-labelledby="capstone-title">
      <p className="field-label mb-2">{t("coursePages.capstone.label")}</p>
      <h2 id="capstone-title" className="text-h2 mb-3">{course.capstone.title}</h2>
      <p className="prose-page mb-5">{course.capstone.brief}</p>
      <div className="grid md:grid-cols-2 gap-6">
        <div><h3 className="text-h3 mb-3">{t("coursePages.capstone.deliverables")}</h3><ul className="list-disc pl-5 space-y-2">{course.capstone.deliverables.map((item) => <li key={item}>{item}</li>)}</ul></div>
        <div><h3 className="text-h3 mb-3">{t("coursePages.capstone.reviewCriteria")}</h3><ul className="list-disc pl-5 space-y-2">{course.capstone.rubric.map((item) => <li key={item}>{item}</li>)}</ul></div>
      </div>
      <p className="text-small text-ink-muted mt-5">{t("coursePages.capstone.progressExplanation", {
        reviewGuidance: course.practiceMode === "notebook"
          ? t("coursePages.capstone.reviewNotebook")
          : course.lab
            ? t("coursePages.capstone.reviewLab")
            : t("coursePages.capstone.reviewRuns"),
      })}</p>
    </section>
  );
}
