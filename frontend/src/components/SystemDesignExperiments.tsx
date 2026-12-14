import { useState } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

const KEY_PREFIX = "coursePages.widgets.SystemDesignExperiments";

interface SystemStep {
  id: string;
  title: string;
  contract: string;
  failure: string;
}

const offlineSteps = (t: TFunction): SystemStep[] => [
  { id: "sources", title: t("1-source-events-38023a8"), contract: t("stable-event-ids-event-time-availability-time--916bcbd"), failure: t("duplicate-deliveries-or-a-unit-change-can-corr-410b41c") },
  { id: "features", title: t("2-historical-features-d80d8ab"), contract: t("join-each-prediction-to-feature-versions-avail-5ec17c4"), failure: t("a-backfilled-value-can-leak-future-information-96709da") },
  { id: "training", title: t("3-train-evaluate-3ded0e6"), contract: t("fit-transforms-on-training-data-select-the-com-c15defe"), failure: t("a-successful-training-job-can-produce-an-unacc-13c00ed") },
  { id: "release", title: t("4-release-package-3db93d4"), contract: t("publish-compatible-model-transformations-featu-1346142"), failure: t("weights-can-load-while-feature-semantics-are-i-60bf5b6") },
];

export function SystemArchitectureExplorer() {
  const { t } = useTranslation(undefined, { keyPrefix: KEY_PREFIX });
  const [mode, setMode] = useState("online");
  const [selectedId, setSelectedId] = useState("features");
  const online = mode === "online";
  const OFFLINE_STEPS = offlineSteps(t);
  const serving: SystemStep[] = [
    { id: "trigger", title: online ? t("1-live-request-459a6eb") : t("1-scheduled-job-43293cd"), contract: online ? t("validate-an-eligible-request-and-propagate-its-4b02806") : t("choose-a-complete-population-snapshot-and-a-pu-c544726"), failure: online ? t("reject-malformed-requests-before-expensive-wor-b7af7ca") : t("detect-missing-input-partitions-and-prevent-ov-989bfe5") },
    { id: "lookup", title: online ? t("2-feature-lookup-753c280") : t("2-snapshot-read-e968a15"), contract: online ? t("read-fresh-available-values-using-bounded-depe-794568b") : t("read-one-declared-feature-snapshot-with-its-sc-f6fc6e0"), failure: online ? t("a-dependency-outage-invokes-a-fallback-that-do-dc3a588") : t("a-stale-or-mixed-version-snapshot-can-invalida-1015571") },
    { id: "inference", title: t("3-approved-model-7c5a313"), contract: t("load-the-approved-package-apply-its-transforms-a1c7ad4"), failure: t("a-failed-candidate-can-be-removed-from-exposur-0b8ab2f") },
    { id: "delivery", title: online ? t("4-response-action-2066fd0") : t("4-publish-lookup-ee8ddfd"), contract: online ? t("return-the-score-action-versions-timestamps-an-b13b303") : t("publish-a-complete-versioned-result-set-with-p-c3dbfec"), failure: online ? t("a-technically-successful-fallback-may-still-re-fd63e80") : t("define-behavior-for-missing-entities-expired-p-0b1d420") },
  ];
  const feedback: SystemStep[] = [
    { id: "log", title: t("1-prediction-log-18c1053"), contract: t("record-prediction-id-release-action-exposure-r-cf6eff3"), failure: t("missing-ids-or-unbounded-payload-logging-can-m-a0cd06d") },
    { id: "outcomes", title: t("2-mature-outcomes-ffa03c8"), contract: t("join-labels-available-by-a-declared-cutoff-rep-fcd5ac6"), failure: t("treating-pending-outcomes-as-negatives-biases--81fc1ec") },
    { id: "monitor", title: t("3-review-retrain-e53088a"), contract: t("inspect-service-data-and-quality-signals-a-jus-df2a47d"), failure: t("drift-alone-does-not-prove-that-retraining-or--8a30750") },
  ];
  const lanes = [
    { id: "offline", title: t("offline-build-the-release-7d9ac22"), steps: OFFLINE_STEPS },
    { id: "serving", title: online ? t("online-each-eligible-request-466e36d") : t("batch-each-scheduled-run-45e6bc5"), steps: serving },
    { id: "feedback", title: t("feedback-observe-and-improve-d04b168"), steps: feedback },
  ];
  const selected = [...OFFLINE_STEPS, ...serving, ...feedback].find((step) => step.id === selectedId)!;

  return (
    <div>
      <h3 className="text-h3 mb-3">{t("trace-a-prediction-system-f91ad9e")}</h3>
      <p className="text-small text-ink-muted mb-5">{t("choose-a-serving-pattern-then-select-a-compone-d123553")}</p>
      <label className="block mb-6">
        <span className="field-label block mb-2">{t("serving-pattern-4602df9")}</span>
        <select value={mode} onChange={(event) => setMode(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper px-3">
          <option value="online">{t("online-decide-at-request-time-30ffeb0")}</option>
          <option value="batch">{t("batch-publish-scores-on-a-schedule-e13b8e5")}</option>
        </select>
      </label>
      <div className="space-y-5" aria-label={t("prediction-system-architecture-1e320c6")}>
        {lanes.map((lane) => (
          <section key={lane.id}>
            <h4 className="font-sans font-medium text-small mb-2">{lane.title}</h4>
            <ol className="grid sm:grid-cols-2 gap-2">
              {lane.steps.map((step) => (
                <li key={step.id}>
                  <button type="button" aria-pressed={selectedId === step.id} aria-controls="system-component-detail"
                    onClick={() => setSelectedId(step.id)}
                    className={"w-full min-h-12 px-3 py-3 text-left text-small border " + (selectedId === step.id ? "border-primary bg-paper-sunken font-semibold" : "border-rule bg-paper hover:border-primary")}>
                    {step.title}
                  </button>
                </li>
              ))}
            </ol>
          </section>
        ))}
      </div>
      <p className="text-small text-ink-muted my-5">{t("connections-the-release-package-supplies-servi-006388f")}</p>
      <div id="system-component-detail" className="border-l-2 border-accent pl-4" aria-live="polite" aria-atomic="true">
        <h4 className="text-h3 mb-2">{selected.title}</h4>
        <p className="text-small mb-3"><strong>{t("contract-a439039")}</strong> {selected.contract}</p>
        <p className="text-small"><strong>{t("failure-to-plan-for-c3dc064")}</strong> {selected.failure}</p>
      </div>
    </div>
  );
}

export function SystemBudgetExplorer() {
  const { t } = useTranslation(undefined, { keyPrefix: KEY_PREFIX });
  const [peak, setPeak] = useState(1000);
  const [concurrency, setConcurrency] = useState(4);
  const [serviceMs, setServiceMs] = useState(100);
  const [utilization, setUtilization] = useState(70);
  const [requests, setRequests] = useState(1_000_000);
  const [allowedPerMillion, setAllowedPerMillion] = useState(1000);
  const [failures, setFailures] = useState(300);
  const perReplica = concurrency * 1000 / serviceMs * utilization / 100;
  const replicas = Math.ceil(peak / perReplica);
  const allowed = requests * allowedPerMillion / 1_000_000;
  const remaining = allowed - failures;

  return (
    <div>
      <h3 className="text-h3 mb-3">{t("plan-serving-capacity-and-an-error-budget-a981aac")}</h3>
      <p className="text-small text-ink-muted mb-5">{t("a-simplified-arithmetic-model-average-service--70d520f")}</p>
      <div className="grid sm:grid-cols-2 gap-4">
        {[
          { label: "peak-requests-second-2fc3a68", value: peak, set: setPeak, values: [100, 1000, 5000, 10000] },
          { label: "concurrent-slots-replica-b9a6968", value: concurrency, set: setConcurrency, values: [1, 2, 4, 8] },
          { label: "mean-slot-occupancy-ms-af6513a", value: serviceMs, set: setServiceMs, values: [10, 50, 100, 250] },
          { label: "target-utilization-a1cbe3b", value: utilization, set: setUtilization, values: [50, 70, 80, 90] },
        ].map((field) => (
          <label key={field.label}><span className="field-label block mb-2">{t(field.label)}</span>
            <select value={field.value} onChange={(event) => field.set(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">
              {field.values.map((value) => <option key={value} value={value}>{value.toLocaleString()}</option>)}
            </select>
          </label>
        ))}
      </div>
      <dl className="grid sm:grid-cols-3 gap-4 my-6 tabular" aria-live="polite">
        <div><dt className="field-label">{t("target-requests-second-replica-a72bf56")}</dt><dd className="text-h2">{perReplica.toFixed(1)}</dd></div>
        <div><dt className="field-label">{t("replicas-for-peak-02c046f")}</dt><dd className="text-h2">{replicas}</dd></div>
        <div><dt className="field-label">{t("with-one-spare-replica-38c8ff8")}</dt><dd className="text-h2">{replicas + 1}</dd></div>
      </dl>
      <p className="text-small mb-6">{t("capacity-concurrent-slots-1-000-mean-occupancy-77e1bea")}</p>
      <h4 className="text-h3 mb-3">{t("request-based-reliability-target-a63350a")}</h4>
      <div className="grid sm:grid-cols-2 gap-4">
        <label><span className="field-label block mb-2">{t("eligible-requests-in-the-window-10c58f3")}</span><select value={requests} onChange={(event) => setRequests(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">{[1_000_000, 5_000_000, 10_000_000].map((value) => <option key={value} value={value}>{value.toLocaleString()}</option>)}</select></label>
        <label><span className="field-label block mb-2">{t("deadline-success-slo-e0b2e43")}</span><select value={allowedPerMillion} onChange={(event) => setAllowedPerMillion(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">{[1000, 100, 10].map((value) => <option key={value} value={value}>{(100 - value / 10000).toFixed(3)}%</option>)}</select></label>
        <label><span className="field-label block mb-2">{t("unsuccessful-requests-c46bd92")}</span><select value={failures} onChange={(event) => setFailures(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">{[0, 10, 100, 300, 1500].map((value) => <option key={value} value={value}>{value.toLocaleString()}</option>)}</select></label>
      </div>
      <p className="text-small mt-5" aria-live="polite">{t("allowed-51d3649")} <strong>{allowed.toLocaleString()} {t("unsuccessful-requests-c46bd92").toLocaleLowerCase()}</strong>. {remaining >= 0 ? <>{t("remaining-30ad416")} <strong>{remaining.toLocaleString()}</strong>.</> : <>{t("budget-exceeded-by-a3a943e")} <strong>{(-remaining).toLocaleString()}</strong>.</>} {t("consumed-4ee9bb3")} <strong>{(failures / allowed * 100).toFixed(1)}%</strong>.</p>
      <p className="text-small text-ink-muted mt-3">{t("choose-the-eligibility-rules-deadline-and-wind-a15bbe9")}</p>
    </div>
  );
}
