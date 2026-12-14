import { useState } from "react";
import { useTranslation } from "react-i18next";
import { SystemArchitectureExplorer, SystemBudgetExplorer } from "./SystemDesignExperiments";
import type { CourseLesson } from "../data/courseCatalogue";
import { AttentionExplorer, AudioExplorer, TrainingBudgetExplorer } from "./AdvancedCourseExperiments";

const KEY_PREFIX = "coursePages.widgets.CourseExperiments";

function SplitExplorer() {
  const { t } = useTranslation(undefined, { keyPrefix: KEY_PREFIX });
  const [testPercent, setTestPercent] = useState(20);
  const testRows = testPercent * 10;
  const trainRows = 1000 - testRows;

  return (
    <div>
      <h3 className="text-h3 mb-2">{t("explore-a-train-test-split-c7e0f56")}</h3>
      <p className="text-small text-ink-muted mb-5">
        {t("a-teaching-example-with-1-000-independent-labe-86a05d7")}
      </p>
      <label htmlFor="course-test-size" className="block font-medium mb-2">
        {t("test-set-ed57edd")} {testPercent}%
      </label>
      <input
        id="course-test-size" type="range" min={5} max={50} step={5}
        value={testPercent} onChange={(event) => setTestPercent(Number(event.target.value))}
        className="w-full accent-primary min-h-11"
        aria-valuetext={`${testPercent}% test, ${100 - testPercent}% training`}
      />
      <div className="flex h-5 my-4" aria-hidden="true">
        <span className="bg-series-1" style={{ width: `${100 - testPercent}%` }} />
        <span className="bg-series-2" style={{ width: `${testPercent}%` }} />
      </div>
      <dl className="grid sm:grid-cols-3 gap-4 tabular" aria-live="polite">
        <div><dt className="field-label">{t("training-rows-51a0818")}</dt><dd className="text-h2 font-serif">{trainRows}</dd></div>
        <div><dt className="field-label">{t("test-rows-fbcb43e")}</dt><dd className="text-h2 font-serif">{testRows}</dd></div>
        <div><dt className="field-label">{t("minority-test-rows-approx-8f77b78")}</dt><dd className="text-h2 font-serif">{testRows / 10}</dd></div>
      </dl>
      <p className="text-small mt-4">
        {t("one-changed-test-prediction-moves-accuracy-by-bb98a32")} {(100 / testRows).toFixed(2)}{" "}
        {t("percentage-points-increasing-the-test-share-gi-cee164e")}
      </p>
    </div>
  );
}

// `name` is a translation key under KEY_PREFIX, resolved when rendered.
const CLASSIFICATION_EXAMPLES = [
  { name: "flag-fewer-parcels-d3d9f91", tp: 10, fp: 2, fn: 10, tn: 78 },
  { name: "middle-setting-6ff7caa", tp: 16, fp: 8, fn: 4, tn: 72 },
  { name: "flag-more-parcels-f7be934", tp: 19, fp: 20, fn: 1, tn: 60 },
];

function ClassificationExplorer() {
  const { t } = useTranslation(undefined, { keyPrefix: KEY_PREFIX });
  const [setting, setSetting] = useState(1);
  const { tp, fp, fn, tn } = CLASSIFICATION_EXAMPLES[setting];
  const precision = tp / (tp + fp);
  const recall = tp / (tp + fn);
  const f1 = 2 * precision * recall / (precision + recall);

  return (
    <div>
      <h3 className="text-h3 mb-2">{t("false-alarms-or-missed-parcels-8fd3dd1")}</h3>
      <p className="text-small text-ink-muted mb-5">
        {t("illustrative-decisions-on-the-same-100-parcels-6ad26d6")}
      </p>
      <fieldset>
        <legend className="font-medium mb-2">{t("choose-a-flagging-strategy-d4ab4a6")}</legend>
        <div className="flex flex-wrap gap-2">
          {CLASSIFICATION_EXAMPLES.map((example, index) => (
            <label key={example.name} className={`btn gap-2 ${setting === index ? "btn-primary" : "btn-secondary"}`}>
              <input
                type="radio" name="course-strategy" value={index} checked={setting === index}
                onChange={() => setSetting(index)} className="accent-primary"
              />
              {t(example.name)}
            </label>
          ))}
        </div>
      </fieldset>
      <div className="overflow-x-auto mt-5">
        <table className="w-full text-small border-collapse">
          <caption className="text-left text-ink-muted mb-2">{t("rows-actual-columns-predicted-c4efd78")}</caption>
          <thead><tr className="border-b border-rule">
            <th scope="col" className="text-left p-3">{t("actual-label-de475c8")}</th>
            <th scope="col" className="p-3">{t("predicted-on-time-63377cc")}</th>
            <th scope="col" className="p-3">{t("predicted-late-3608ea8")}</th>
          </tr></thead>
          <tbody>
            <tr className="border-b border-rule">
              <th scope="row" className="text-left p-3">{t("on-time-fb58f3c")}</th>
              <td className="p-3 text-center bg-paper-sunken">{tn} {t("correct")}</td>
              <td className="p-3 text-center">{fp} {t("falseAlarms")}</td>
            </tr>
            <tr className="border-b border-rule">
              <th scope="row" className="text-left p-3">{t("late-4310ed5")}</th>
              <td className="p-3 text-center">{fn} {t("missed")}</td>
              <td className="p-3 text-center bg-paper-sunken">{tp} {t("found")}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <dl className="grid grid-cols-2 sm:grid-cols-4 gap-4 mt-5 tabular" aria-live="polite">
        {[
          ["overall-accuracy-c744ab6", (tp + tn) / 100],
          ["late-precision-fdc6723", precision],
          ["late-recall-c380250", recall],
          ["late-f1-dd6c18a", f1],
        ].map(([label, value]) => (
          <div key={label}><dt className="field-label">{t(String(label))}</dt><dd className="text-h2 font-serif">{(Number(value) * 100).toFixed(1)}%</dd></div>
        ))}
      </dl>
      <p className="text-small mt-4">
        {t("precision-found-all-flagged-recall-found-all-a-14614fc")}
      </p>
    </div>
  );
}

function RegressionExplorer() {
  const { t } = useTranslation(undefined, { keyPrefix: KEY_PREFIX });
  const [lastPrediction, setLastPrediction] = useState(36);
  const actual = [10, 20, 30];
  const predicted = [12, 18, lastPrediction];
  const errors = actual.map((value, index) => value - predicted[index]);
  const mae = errors.reduce((sum, error) => sum + Math.abs(error), 0) / errors.length;
  const mse = errors.reduce((sum, error) => sum + error * error, 0) / errors.length;

  return (
    <div>
      <h3 className="text-h3 mb-2">{t("see-the-effect-of-a-large-miss-fdf6a02")}</h3>
      <p className="text-small text-ink-muted mb-5">{t("three-illustrative-delivery-times-measured-in--880b0cf")}</p>
      <label htmlFor="course-prediction" className="block font-medium mb-2">
        {t("third-prediction-f5688ee")} {lastPrediction} {t("hours-actual-30-hours-f19e3c5")}
      </label>
      <input
        id="course-prediction" type="range" min={10} max={60} step={1}
        value={lastPrediction} onChange={(event) => setLastPrediction(Number(event.target.value))}
        className="w-full accent-primary min-h-11" aria-valuetext={`${lastPrediction} hours`}
      />
      <div className="overflow-x-auto my-4">
        <table className="w-full text-small text-left border-collapse">
          <caption className="text-left text-ink-muted mb-2">{t("residual-actual-predicted-absolute-error-ignor-637fa00")}</caption>
          <thead><tr className="border-b border-rule">
            <th scope="col" className="p-3">{t("actual-h-cfbbf3d")}</th>
            <th scope="col" className="p-3">{t("predicted-h-71680dd")}</th>
            <th scope="col" className="p-3">{t("residual-h-8b94b93")}</th>
          </tr></thead>
          <tbody>{actual.map((value, index) => (
            <tr key={value} className="border-b border-rule">
              <td className="p-3">{value}</td><td className="p-3">{predicted[index]}</td><td className="p-3">{errors[index]}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <dl className="grid sm:grid-cols-3 gap-4 tabular" aria-live="polite">
        <div><dt className="field-label">{t("mae-hours-086412c")}</dt><dd className="text-h2 font-serif">{mae.toFixed(2)}</dd></div>
        <div><dt className="field-label">{t("rmse-hours-64b3220")}</dt><dd className="text-h2 font-serif">{Math.sqrt(mse).toFixed(2)}</dd></div>
        <div><dt className="field-label">{t("mse-hours2-322b210")}</dt><dd className="text-h2 font-serif">{mse.toFixed(2)}</dd></div>
      </dl>
      <p className="text-small mt-4">{t("move-the-prediction-away-from-30-squaring-erro-6bff1cd")}</p>
    </div>
  );
}

export default function CourseExperiments({ kind }: { kind: NonNullable<CourseLesson["experiment"]> }) {
  const { t } = useTranslation(undefined, { keyPrefix: KEY_PREFIX });
  return (
    <section className="callout my-8" aria-label={t("interactive-example-e6c1135")}>
      <p className="field-label mb-3">{t("try-it-teaching-example-e07c23c")}</p>
      {kind === "split" && <SplitExplorer />}
      {kind === "classification" && <ClassificationExplorer />}
      {kind === "regression" && <RegressionExplorer />}
      {kind === "attention" && <AttentionExplorer />}
      {kind === "training-budget" && <TrainingBudgetExplorer />}
      {kind === "audio" && <AudioExplorer />}
      {kind === "system-architecture" && <SystemArchitectureExplorer />}
      {kind === "system-budget" && <SystemBudgetExplorer />}
    </section>
  );
}
