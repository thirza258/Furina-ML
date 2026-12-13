import services, { NOTEBOOKS_GITHUB_PATH } from "../../services/services";
import { useAuth } from "../../context/authContext";
import { useState } from "react";
import type { ApiError } from "../../interface/MlTypes";

/** Open a generated Academy notebook in the browser, Colab, the hub or as a download. */
export default function AcademyNotebookLinks({ path, title }: { path: string; title: string }) {
  const { session } = useAuth();
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const browserUrl = `/notebooks/notebooks/index.html?path=${encodeURIComponent(path)}`;
  const downloadUrl = `/notebooks/files/${path}`;
  const colabUrl = NOTEBOOKS_GITHUB_PATH
    ? `https://colab.research.google.com/github/${NOTEBOOKS_GITHUB_PATH}/${path}`
    : "";
  const hubEnabled = session?.notebooks.hub_enabled ?? false;
  const openServer = async () => {
    setBusy(true); setError(null);
    try {
      const launch = await services.launchNotebook(path);
      window.open(launch.url, "_blank", "noopener");
    } catch (caught) {
      setError((caught as ApiError).detail ?? "The notebook server could not be opened.");
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="callout my-6" aria-labelledby="academy-notebook-title">
      <h2 id="academy-notebook-title" className="text-h3 mb-2">Lab notebook</h2>
      <p className="text-small mb-3">{title}. The notebook is executable: it loads a small synthetic table, demonstrates the workflow, and includes guided exercises with passing structure checks. Replace the table with a dataset version from the Studio.</p>
      <div className="flex flex-wrap gap-x-5 gap-y-2 text-small">
        <a href={browserUrl} target="_blank" rel="noopener">Open in this browser (JupyterLite)<span className="sr-only"> (opens in a new tab)</span></a>
        {hubEnabled && session?.authenticated && <button type="button" onClick={() => void openServer()} disabled={busy} className="underline">{busy ? "Opening…" : "Open on my notebook server"}</button>}
        {colabUrl && <a href={colabUrl} target="_blank" rel="noopener">Open in Colab<span className="sr-only"> (opens in a new tab)</span></a>}
        <a href={downloadUrl} download>Download .ipynb</a>
      </div>
      {error && <p className="text-small text-state-bad mt-2" role="alert">{error}</p>}
    </section>
  );
}