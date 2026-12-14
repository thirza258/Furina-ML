import { useState } from "react";
import { useTranslation } from "react-i18next";

const KEY_PREFIX = "coursePages.widgets.AdvancedCourseExperiments";
const TOKENS = ["the", "small", "cat", "sat", "here"];

export function AttentionExplorer() {
  const { t } = useTranslation(undefined, { keyPrefix: KEY_PREFIX });
  const [query, setQuery] = useState(2);
  const [causal, setCausal] = useState(true);
  const [temperature, setTemperature] = useState(1);
  const scores = TOKENS.map((_, index) => 2 / (1 + Math.abs(index - query)));
  const exponentials = scores.map((score, index) => causal && index > query ? 0 : Math.exp(score / temperature));
  const denominator = exponentials.reduce((sum, value) => sum + value, 0);
  const weights = exponentials.map((value) => value / denominator);
  return (
    <div>
      <h3 className="text-h3 mb-2">{t("inspect-one-attention-row-61c7e2c")}</h3>
      <p className="text-small text-ink-muted mb-5">{t("hand-assigned-compatibility-scores-illustrate--437f75d")}</p>
      <div className="grid sm:grid-cols-2 gap-4 mb-4">
        <label className="block"><span className="field-label block mb-2">{t("query-position-de8cf6d")}</span><select value={query} onChange={(event) => setQuery(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">{TOKENS.map((token, index) => <option key={index} value={index}>{index + 1}. {token}</option>)}</select></label>
        <label className="flex gap-3 items-center min-h-11"><input type="checkbox" checked={causal} onChange={(event) => setCausal(event.target.checked)} className="accent-primary" />{t("apply-causal-mask-ee3b6c7")}</label>
      </div>
      <label htmlFor="attention-temperature" className="block text-small">{t("softmax-temperature-feba2ef")} {temperature.toFixed(1)}</label>
      <input id="attention-temperature" type="range" min={0.5} max={2} step={0.1} value={temperature} onChange={(event) => setTemperature(Number(event.target.value))} className="w-full min-h-11 accent-primary" />
      <div className="overflow-x-auto mt-4"><table className="w-full text-small text-left">
        <caption className="text-left text-ink-muted mb-2">{t("attention-from-position-95d4419")} {query + 1}: “{TOKENS[query]}”</caption>
        <thead><tr className="border-b border-rule"><th scope="col" className="p-2">{t("key-c67dd20")}</th><th scope="col" className="p-2">{t("access-2f81a22")}</th><th scope="col" className="p-2">{t("weight-69c0b81")}</th><th scope="col" className="p-2">{t("share-09ca55c")}</th></tr></thead>
        <tbody>{TOKENS.map((token, index) => <tr key={index} className="border-b border-rule"><th scope="row" className="p-2">{index + 1}. {token}</th><td className="p-2">{causal && index > query ? t("blocked-99613c7") : t("allowed-77c7b49")}</td><td className="p-2 tabular">{(weights[index] * 100).toFixed(1)}%</td><td className="p-2 w-1/3"><div className="h-2 bg-paper-sunken" aria-hidden="true"><div className="h-2 bg-series-1" style={{ width: `${weights[index] * 100}%` }} /></div></td></tr>)}</tbody>
      </table></div>
      <p className="text-small mt-4" aria-live="polite">{t("weights-sum-to-7f3daa2")} {weights.reduce((sum, value) => sum + value, 0).toFixed(3)}. {causal ? t("future-positions-contribute-zero-7b2df46") : t("future-positions-are-visible-this-would-leak-a-dc3e680")} {t("lower-temperature-concentrates-the-distributio-58d7562")}</p>
    </div>
  );
}

export function TrainingBudgetExplorer() {
  const { t } = useTranslation(undefined, { keyPrefix: KEY_PREFIX });
  const [millions, setMillions] = useState(100);
  const [trainablePercent, setTrainablePercent] = useState(100);
  const [microbatch, setMicrobatch] = useState(4);
  const [accumulation, setAccumulation] = useState(4);
  const [workers, setWorkers] = useState(1);
  const [context, setContext] = useState(512);
  const weightGiB = millions * 1e6 * 2 / 2 ** 30;
  const stateGiB = millions * 1e6 * trainablePercent / 100 * 14 / 2 ** 30;
  const batch = microbatch * accumulation * workers;
  return (
    <div>
      <h3 className="text-h3 mb-2">{t("estimate-training-state-and-update-size-d5f2aaf")}</h3>
      <p className="text-small text-ink-muted mb-5">{t("an-arithmetic-exercise-with-explicit-assumptio-3ddc247")}</p>
      <div className="grid sm:grid-cols-2 gap-4">
        <label><span className="field-label block mb-2">{t("total-parameters-89ae57f")}</span><select value={millions} onChange={(event) => setMillions(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">{[1, 10, 100, 1000, 7000].map((value) => <option key={value} value={value}>{value >= 1000 ? `${value / 1000} billion` : `${value} million`}</option>)}</select></label>
        <label><span className="field-label block mb-2">{t("trainable-share-5551074")}</span><select value={trainablePercent} onChange={(event) => setTrainablePercent(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">{[1, 5, 10, 100].map((value) => <option key={value} value={value}>{value}%</option>)}</select></label>
      </div>
      <dl className="grid sm:grid-cols-3 gap-4 my-5 tabular" aria-live="polite">
        <div><dt className="field-label">{t("weights-gib-70794dd")}</dt><dd className="text-h2">{weightGiB.toFixed(2)}</dd></div>
        <div><dt className="field-label">{t("additional-training-state-gib-c1ec5bc")}</dt><dd className="text-h2">{stateGiB.toFixed(2)}</dd></div>
        <div><dt className="field-label">{t("subtotal-gib-93fc287")}</dt><dd className="text-h2">{(weightGiB + stateGiB).toFixed(2)}</dd></div>
      </dl>
      <p className="text-small mb-5">{t("assumes-2-bytes-per-stored-weight-and-per-trai-7935c9f")}</p>
      <div className="grid sm:grid-cols-2 gap-4">
        {[
          { label: "microbatch-per-worker-a9eef88", value: microbatch, set: setMicrobatch, values: [1, 2, 4, 8, 16] },
          { label: "accumulation-steps-b63ed31", value: accumulation, set: setAccumulation, values: [1, 2, 4, 8, 16] },
          { label: "workers-b6ef3ac", value: workers, set: setWorkers, values: [1, 2, 4, 8] },
          { label: "valid-tokens-per-sequence-7bae9ce", value: context, set: setContext, values: [128, 512, 1024, 4096] },
        ].map((field) => <label key={field.label}><span className="field-label block mb-2">{t(field.label)}</span><select value={field.value} onChange={(event) => field.set(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">{field.values.map((value) => <option key={value}>{value}</option>)}</select></label>)}
      </div>
      <p className="mt-5 text-small tabular" aria-live="polite">{t("effective-global-batch-f2bd807")} <strong>{batch} {t("sequences")}</strong> · <strong>{(batch * context).toLocaleString()} {t("validTokensPerUpdate")}</strong>{t("assuming-full-equally-sized-microbatches-this--cb9cf47")}</p>
    </div>
  );
}

export function AudioExplorer() {
  const { t } = useTranslation(undefined, { keyPrefix: KEY_PREFIX });
  const [sampleRate, setSampleRate] = useState(16000);
  const [duration, setDuration] = useState(3);
  const [hop, setHop] = useState(160);
  const [path, setPath] = useState("a a _ a b b _");
  const labels = path.trim().split(/\s+/).filter(Boolean);
  const decoded = labels.filter((label, index) => label !== labels[index - 1]).filter((label) => label !== "_");
  return (
    <div>
      <h3 className="text-h3 mb-2">{t("connect-samples-time-and-ctc-labels-1157692")}</h3>
      <p className="text-small text-ink-muted mb-5">{t("explore-audio-arithmetic-without-uploading-or--a257d11")}</p>
      <div className="grid sm:grid-cols-2 gap-4">
        <label><span className="field-label block mb-2">{t("sample-rate-hz-571e0e4")}</span><select value={sampleRate} onChange={(event) => setSampleRate(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">{[8000, 16000, 24000, 48000].map((value) => <option key={value}>{value}</option>)}</select></label>
        <label><span className="field-label block mb-2">{t("hop-length-samples-101dfc0")}</span><select value={hop} onChange={(event) => setHop(Number(event.target.value))} className="w-full min-h-11 border border-rule-strong bg-paper px-3">{[80, 160, 320, 480].map((value) => <option key={value}>{value}</option>)}</select></label>
      </div>
      <label htmlFor="audio-duration" className="block text-small mt-4">{t("durationSeconds", { duration })}</label>
      <input id="audio-duration" type="range" min={1} max={10} value={duration} onChange={(event) => setDuration(Number(event.target.value))} className="min-h-11 w-full accent-primary" />
      <dl className="grid sm:grid-cols-3 gap-4 my-5 tabular" aria-live="polite">
        <div><dt className="field-label">{t("samples-0fb5942")}</dt><dd className="text-h2">{(duration * sampleRate).toLocaleString()}</dd></div>
        <div><dt className="field-label">{t("hop-duration-ms-cdfe833")}</dt><dd className="text-h2">{(hop / sampleRate * 1000).toFixed(2)}</dd></div>
        <div><dt className="field-label">{t("frame-starts-second-approx-0d18ef2")}</dt><dd className="text-h2">{(sampleRate / hop).toFixed(1)}</dd></div>
      </dl>
      <p className="text-small mb-5">{t("mono-16-bit-pcm-payload-7f6c717")} {(duration * sampleRate * 2 / 1000).toFixed(1)} {t("kb-excluding-file-headers-exact-feature-frame--0b50462")}</p>
      <label htmlFor="ctc-path" className="block font-medium mb-2">{t("ctc-path-separate-labels-with-spaces-means-bla-9d50806")}</label>
      <input id="ctc-path" value={path} onChange={(event) => setPath(event.target.value)} className="w-full min-h-11 border border-rule-strong bg-paper px-3 font-mono text-small" />
      <p className="text-small mt-3" aria-live="polite">{t("decoded-labels-868f0da")} <strong className="font-mono">{decoded.length ? decoded.join(" ") : t("empty-48b2f05")}</strong>{t("consecutive-repeats-are-merged-before-blanks-a-02f7584")}</p>
    </div>
  );
}
