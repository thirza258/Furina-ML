/**
 * The single HTTP layer for the Furina ML API.
 *
 * Pages call these methods; nothing else in the app should construct an axios
 * request. Every method throws a normalized `ApiError` on failure so callers
 * can render `err.detail` directly.
 */
import axios, { AxiosError } from "axios";
import type { AxiosInstance } from "axios";
import type {
  Credentials,
  NotebookLaunch,
  ProgressResponse,
  Registration,
  SessionInfo,
  Submission,
} from "../interface/AccountTypes";

import type {
  AlgorithmSpec,
  ApiError,
  AssistantContext,
  AssistantMessage,
  AssistantReply,
  AssistantStatus,
  DatasetDetail,
  DatasetSummary,
  HealthResponse,
  PredictResponse,
  PreprocessRequest,
  PreprocessResponse,
  TaskType,
  TrainRequest,
  TrainingRunDetail,
  TrainingRunSummary,
} from "../interface/MlTypes";

import type {
  AutoMlJobRequest,
  ClientSnippets,
  CreateExperimentRequest,
  DatasetVersion,
  DatasetVersionLineage,
  Deployment,
  DeploymentPrediction,
  DriftReport,
  Experiment,
  ExperimentDetail,
  HpoJobRequest,
  Job,
  LeakageSummary,
  ModelDetail,
  ModelState,
  ModelSummary,
  ModelVersion,
  MonitoringSummary,
  ResourceEstimate,
  RunComparison,
  RunDetail,
  RunSummary,
  TrainJobRequest,
} from "../interface/LifecycleTypes";

import type {
  DsAcademyCatalogue,
  DsAnalysisSession,
  DsAssumptionCheck,
  DsCertification,
  DsCertificationStatus,
  DsChartOutput,
  DsCorrelationOutput,
  DsCourseDetail,
  DsCourseProgress,
  DsCourseSummary,
  DsDashboard,
  DsDataset,
  DsDistributionInfo,
  DsDistributionOutput,
  DsEdaOutput,
  DsEnrollment,
  DsExamResult,
  DsExperiment,
  DsExperimentComparison,
  DsJob,
  DsLab,
  DsLearningPath,
  DsLesson,
  DsNotebook,
  DsNotebookArtifact,
  DsOperation,
  DsPipeline,
  DsPipelineStep,
  DsPowerOutput,
  DsPreview,
  DsProfile,
  DsProject,
  DsProjectDetail,
  DsPythonLabResult,
  DsPythonLabStatus,
  DsReport,
  DsSpecialization,
  DsSubmission,
  DsTemplate,
  DsTestCatalogueEntry,
  DsTestOutput,
  DsTransformationOutput,
  DsVersion,
  DsVersionSummary,
  DsVisualization,
} from "../interface/DataScienceTypes";

declare global {
  interface Window {
    /** Set by the container's generated `/config.js`; absent in `npm run dev`. */
    __FURINA_API_BASE_URL__?: string;
    /** `owner/repo/blob/branch/notebooks` on GitHub, for "Open in Colab". */
    __FURINA_NOTEBOOKS_GITHUB__?: string;
  }
}

/**
 * Where the API lives, resolved in the order the deployment needs:
 *
 * 1. `window.__FURINA_API_BASE_URL__` -- written into `/config.js` when the
 *    nginx container boots, so the built bundle can be pointed at a different
 *    backend without being rebuilt.
 * 2. `VITE_API_BASE_URL` -- baked in at build time, for a split deployment.
 * 3. `/api` on the same origin -- what the container defaults to (nginx proxies
 *    it to Django) and what the Vite dev proxy forwards to `localhost:8000`.
 */
function resolveApiBaseUrl(): string {
  const runtime =
    typeof window !== "undefined" ? window.__FURINA_API_BASE_URL__ : undefined;
  const buildTime = import.meta.env.VITE_API_BASE_URL as string | undefined;
  return runtime?.trim() || buildTime?.trim() || "/api";
}

export const API_BASE_URL: string = resolveApiBaseUrl();

/**
 * Where the course notebooks are published on GitHub, as
 * `owner/repo/blob/branch/notebooks`, so a lesson can offer "Open in Colab".
 * Empty (the default) hides that button: Colab can only open notebooks from a
 * public repository that contains them.
 */
export const NOTEBOOKS_GITHUB_PATH: string = (
  (typeof window !== "undefined" ? window.__FURINA_NOTEBOOKS_GITHUB__ : undefined)?.trim() ||
  (import.meta.env.VITE_NOTEBOOKS_GITHUB as string | undefined)?.trim() ||
  ""
).replace(/^\/+|\/+$/g, "");

const client: AxiosInstance = axios.create({
  baseURL: API_BASE_URL,
  // Training a large model can legitimately take a while.
  timeout: 300000,
  headers: { Accept: "application/json" },
  // Django's CSRF protection. Once someone is signed in, every POST and
  // DELETE has to echo the csrftoken cookie (set by `session()`) back in this
  // header; axios does that for same-origin requests.
  xsrfCookieName: "csrftoken",
  xsrfHeaderName: "X-CSRFToken",
  withCredentials: true,
});

/** Turn any axios failure into the flat `{ detail, errors, status }` we render. */
export function toApiError(error: unknown): ApiError {
  // `request()` below already rejects with a normalized ApiError, and callers
  // (WorkspaceProvider's restore) legitimately run a caught error back through
  // here. Without this guard such an object matches no branch and falls to
  // `String(error)` -> the literal "[object Object]", while `status` is lost so
  // `status === 404` could never clear a stale saved id. An AxiosError carries
  // `message`, never a string `detail`, so this cannot swallow a real failure.
  if (
    typeof error === "object" &&
    error !== null &&
    typeof (error as { detail?: unknown }).detail === "string"
  ) {
    return error as ApiError;
  }

  const axiosError = error as AxiosError<Record<string, unknown>>;

  if (axiosError?.isAxiosError) {
    const status = axiosError.response?.status;
    const data = axiosError.response?.data;

    if (data && typeof data === "object") {
      const detail = data.detail;
      if (typeof detail === "string") {
        return {
          detail,
          errors: data.errors as Record<string, string[]> | undefined,
          status,
        };
      }
      // DRF's default ValidationError shape: { field: ["message", ...] }
      const fieldErrors: Record<string, string[]> = {};
      for (const [key, value] of Object.entries(data)) {
        fieldErrors[key] = Array.isArray(value)
          ? value.map(String)
          : [String(value)];
      }
      const first = Object.entries(fieldErrors)[0];
      if (first) {
        return {
          detail: `${first[0]}: ${first[1][0]}`,
          errors: fieldErrors,
          status,
        };
      }
    }

    if (axiosError.code === "ECONNABORTED") {
      return { detail: "The request timed out. Try a smaller dataset or a simpler model.", status };
    }
    if (!axiosError.response) {
      return {
        detail: `Cannot reach the API at ${API_BASE_URL}. Is the Django server running?`,
      };
    }
    return { detail: axiosError.message, status };
  }

  return { detail: error instanceof Error ? error.message : String(error) };
}

async function request<T>(fn: () => Promise<{ data: T }>): Promise<T> {
  try {
    return (await fn()).data;
  } catch (error) {
    throw toApiError(error);
  }
}

const services = {
  health(): Promise<HealthResponse> {
    return request(() => client.get<HealthResponse>("/health/"));
  },

  /* ---------------- datasets ---------------- */

  uploadDataset(
    file: File,
    options: { name?: string; delimiter?: string; onProgress?: (pct: number) => void } = {}
  ): Promise<DatasetDetail> {
    const form = new FormData();
    form.append("file", file);
    if (options.name) form.append("name", options.name);
    if (options.delimiter) form.append("delimiter", options.delimiter);

    return request(() =>
      client.post<DatasetDetail>("/datasets/upload/", form, {
        onUploadProgress: (event) => {
          if (options.onProgress && event.total) {
            options.onProgress(Math.round((event.loaded / event.total) * 100));
          }
        },
      })
    );
  },

  listDatasets(): Promise<DatasetSummary[]> {
    return request(() => client.get<DatasetSummary[]>("/datasets/"));
  },

  getDataset(id: string, previewRows = 10): Promise<DatasetDetail> {
    return request(() =>
      client.get<DatasetDetail>(`/datasets/${id}/`, {
        params: { preview_rows: previewRows },
      })
    );
  },

  deleteDataset(id: string): Promise<void> {
    return request(() => client.delete<void>(`/datasets/${id}/`));
  },

  datasetDownloadUrl(id: string): string {
    return `${API_BASE_URL}/datasets/${id}/download/`;
  },

  preprocess(id: string, body: PreprocessRequest): Promise<PreprocessResponse> {
    return request(() =>
      client.post<PreprocessResponse>(`/datasets/${id}/preprocess/`, body)
    );
  },

  /* ---------------- algorithms & training ---------------- */

  listAlgorithms(task?: TaskType): Promise<AlgorithmSpec[]> {
    return request(() =>
      client.get<AlgorithmSpec[]>("/algorithms/", {
        params: task ? { task } : undefined,
      })
    );
  },

  train(body: TrainRequest): Promise<TrainingRunDetail> {
    return request(() => client.post<TrainingRunDetail>("/train/", body));
  },

  listRuns(datasetId?: string): Promise<TrainingRunSummary[]> {
    return request(() =>
      client.get<TrainingRunSummary[]>("/runs/", {
        params: datasetId ? { dataset_id: datasetId } : undefined,
      })
    );
  },

  getRun(id: string): Promise<TrainingRunDetail> {
    return request(() => client.get<TrainingRunDetail>(`/runs/${id}/`));
  },

  deleteRun(id: string): Promise<void> {
    return request(() => client.delete<void>(`/runs/${id}/`));
  },

  predict(id: string, rows: Record<string, unknown>[]): Promise<PredictResponse> {
    return request(() =>
      client.post<PredictResponse>(`/runs/${id}/predict/`, { rows })
    );
  },

  modelDownloadUrl(id: string): string {
    return `${API_BASE_URL}/runs/${id}/download_model/`;
  },

  reportDownloadUrl(id: string, format: "md" | "json" = "md"): string {
    return `${API_BASE_URL}/runs/${id}/report/?format=${format}`;
  },

  /** Whether this server has an OpenRouter key, so the UI can explain itself. */
  assistantStatus(): Promise<AssistantStatus> {
    return request(() => client.get<AssistantStatus>("/assistant/"));
  },

  /**
   * Ask the in-app helper. The key lives on the server, so this never carries
   * one; `context` sends ids, and the server decides what about them the model
   * is told.
   */
  askAssistant(
    messages: AssistantMessage[],
    context: AssistantContext
  ): Promise<AssistantReply> {
    return request(() =>
      client.post<AssistantReply>("/assistant/", { messages, context })
    );
  },

  /* ---------------- accounts ---------------- */

  /** Who is signed in. Also sets the CSRF cookie the other calls need. */
  session(): Promise<SessionInfo> {
    return request(() => client.get<SessionInfo>("/auth/session/"));
  },

  login(credentials: Credentials): Promise<SessionInfo> {
    return request(() => client.post<SessionInfo>("/auth/login/", credentials));
  },

  register(registration: Registration): Promise<SessionInfo> {
    return request(() => client.post<SessionInfo>("/auth/register/", registration));
  },

  logout(): Promise<SessionInfo> {
    return request(() => client.post<SessionInfo>("/auth/logout/"));
  },

  /* ---------------- course progress (signed in) ---------------- */

  progress(): Promise<ProgressResponse> {
    return request(() => client.get<ProgressResponse>("/progress/"));
  },

  /** Mark lessons complete; keys already saved are left alone. */
  saveProgress(lessons: string[]): Promise<ProgressResponse> {
    return request(() => client.post<ProgressResponse>("/progress/", { lessons }));
  },

  /* ---------------- notebooks ---------------- */

  /** The URL that opens a lesson notebook in the student's own JupyterHub workspace. */
  launchNotebook(path: string): Promise<NotebookLaunch> {
    return request(() => client.post<NotebookLaunch>("/notebooks/launch/", { path }));
  },

  /* ---------------- grading (signed in) ---------------- */

  /** Hand in a lesson notebook (the learner's .ipynb) for automated grading. */
  submitNotebook(path: string, file: File): Promise<Submission> {
    const form = new FormData();
    form.append("path", path);
    form.append("notebook", file);
    return request(() => client.post<Submission>("/submissions/", form));
  },

  /** The signed-in learner's latest submissions of one lesson notebook, newest first. */
  submissions(path: string): Promise<Submission[]> {
    return request(() =>
      client.get<{ results: Submission[] }>("/submissions/", { params: { path } })
    ).then((page) => page.results);
  },

  submission(id: string): Promise<Submission> {
    return request(() => client.get<Submission>(`/submissions/${encodeURIComponent(id)}/`));
  },

  /* ---------------- lifecycle: dataset versions ---------------- */

  listVersions(datasetId: string): Promise<DatasetVersion[]> {
    return request(() =>
      client.get<DatasetVersion[]>(`/lifecycle/datasets/${datasetId}/versions/`)
    );
  },

  createVersion(
    datasetId: string,
    body: {
      name?: string;
      description?: string;
      source_type?: string;
      parent_version_id?: string | null;
      recipe?: unknown;
    } = {}
  ): Promise<DatasetVersion> {
    return request(() =>
      client.post<DatasetVersion>(`/lifecycle/datasets/${datasetId}/versions/`, body)
    );
  },

  versionLineage(versionId: string): Promise<DatasetVersionLineage> {
    return request(() =>
      client.get<DatasetVersionLineage>(`/lifecycle/versions/${versionId}/lineage/`)
    );
  },

  versionDownloadUrl(versionId: string): string {
    return `${API_BASE_URL}/lifecycle/versions/${versionId}/download/`;
  },

  checkLeakage(
    versionId: string,
    targetColumn: string,
    featureColumns?: string[] | null
  ): Promise<LeakageSummary> {
    return request(() =>
      client.post<LeakageSummary>(`/lifecycle/versions/${versionId}/leakage/`, {
        target_column: targetColumn,
        feature_columns: featureColumns ?? null,
      })
    );
  },

  estimateResources(
    versionId: string,
    algorithm: string,
    nTrials = 1
  ): Promise<ResourceEstimate> {
    return request(() =>
      client.post<ResourceEstimate>(`/lifecycle/versions/${versionId}/resources/`, {
        algorithm,
        n_trials: nTrials,
      })
    );
  },

  /* ---------------- lifecycle: experiments ---------------- */

  listExperiments(datasetId?: string): Promise<Experiment[]> {
    return request(() =>
      client.get<Experiment[]>("/lifecycle/experiments/", {
        params: datasetId ? { dataset_id: datasetId } : undefined,
      })
    );
  },

  createExperiment(body: CreateExperimentRequest): Promise<ExperimentDetail> {
    return request(() =>
      client.post<ExperimentDetail>("/lifecycle/experiments/", body)
    );
  },

  getExperiment(id: string): Promise<ExperimentDetail> {
    return request(() => client.get<ExperimentDetail>(`/lifecycle/experiments/${id}/`));
  },

  deleteExperiment(id: string): Promise<void> {
    return request(() => client.delete<void>(`/lifecycle/experiments/${id}/`));
  },

  experimentRuns(id: string): Promise<RunSummary[]> {
    return request(() =>
      client.get<RunSummary[]>(`/lifecycle/experiments/${id}/runs/`)
    );
  },

  trainExperiment(id: string, body: TrainJobRequest): Promise<Job> {
    return request(() =>
      client.post<Job>(`/lifecycle/experiments/${id}/train/`, body)
    );
  },

  searchHyperparameters(id: string, body: HpoJobRequest): Promise<Job> {
    return request(() =>
      client.post<Job>(`/lifecycle/experiments/${id}/search/`, body)
    );
  },

  runAutoMl(id: string, body: AutoMlJobRequest): Promise<Job> {
    return request(() =>
      client.post<Job>(`/lifecycle/experiments/${id}/automl/`, body)
    );
  },

  /* ---------------- lifecycle: runs ---------------- */

  getLifecycleRun(id: string): Promise<RunDetail> {
    return request(() => client.get<RunDetail>(`/lifecycle/runs/${id}/`));
  },

  compareRuns(runIds: string[]): Promise<RunComparison> {
    return request(() =>
      client.post<RunComparison>("/lifecycle/runs/compare/", { run_ids: runIds })
    );
  },

  lifecycleModelDownloadUrl(runId: string): string {
    return `${API_BASE_URL}/lifecycle/runs/${runId}/download_model/`;
  },

  lifecycleNotebookUrl(runId: string): string {
    return `${API_BASE_URL}/lifecycle/runs/${runId}/notebook/`;
  },

  registerModel(runId: string, modelName?: string): Promise<ModelVersion> {
    return request(() =>
      client.post<ModelVersion>(`/lifecycle/runs/${runId}/register/`, {
        model_name: modelName ?? "",
      })
    );
  },

  reproduceRun(runId: string, runNow = false): Promise<Job> {
    return request(() =>
      client.post<Job>(`/lifecycle/runs/${runId}/reproduce/`, { run_now: runNow })
    );
  },

  /* ---------------- lifecycle: jobs ---------------- */

  getJob(id: string): Promise<Job> {
    return request(() => client.get<Job>(`/lifecycle/jobs/${id}/`));
  },

  cancelJob(id: string): Promise<Job> {
    return request(() => client.post<Job>(`/lifecycle/jobs/${id}/cancel/`, {}));
  },

  /* ---------------- lifecycle: registry ---------------- */

  listModels(): Promise<ModelSummary[]> {
    return request(() => client.get<ModelSummary[]>("/lifecycle/models/"));
  },

  getModel(id: string): Promise<ModelDetail> {
    return request(() => client.get<ModelDetail>(`/lifecycle/models/${id}/`));
  },

  getModelVersion(modelId: string, version: number): Promise<ModelVersion> {
    return request(() =>
      client.get<ModelVersion>(`/lifecycle/models/${modelId}/versions/${version}/`)
    );
  },

  promoteModelVersion(
    modelId: string,
    version: number,
    target: ModelState,
    confirmed = false
  ): Promise<ModelVersion> {
    return request(() =>
      client.post<ModelVersion>(
        `/lifecycle/models/${modelId}/versions/${version}/promote/`,
        { target, confirmed }
      )
    );
  },

  deployModelVersion(
    modelId: string,
    version: number,
    slug?: string
  ): Promise<Deployment> {
    return request(() =>
      client.post<Deployment>(
        `/lifecycle/models/${modelId}/versions/${version}/deploy/`,
        { slug: slug ?? "" }
      )
    );
  },

  /* ---------------- lifecycle: deployments ---------------- */

  listDeployments(): Promise<Deployment[]> {
    return request(() => client.get<Deployment[]>("/lifecycle/deployments/"));
  },

  getDeployment(slug: string): Promise<Deployment> {
    return request(() => client.get<Deployment>(`/lifecycle/deployments/${slug}/`));
  },

  archiveDeployment(slug: string): Promise<void> {
    return request(() => client.delete<void>(`/lifecycle/deployments/${slug}/`));
  },

  predictDeployment(
    slug: string,
    data: Record<string, unknown>
  ): Promise<DeploymentPrediction> {
    return request(() =>
      client.post<DeploymentPrediction>(`/lifecycle/deployments/${slug}/predict/`, { data })
    );
  },

  batchPredictDeployment(slug: string, file: File): Promise<Blob> {
    const form = new FormData();
    form.append("file", file);
    return request(() =>
      client.post<Blob>(`/lifecycle/deployments/${slug}/batch-predict/`, form, {
        responseType: "blob",
      })
    );
  },

  deploymentSnippets(slug: string): Promise<ClientSnippets> {
    return request(() =>
      client.get<ClientSnippets>(`/lifecycle/deployments/${slug}/snippets/`)
    );
  },

  deploymentOpenApiUrl(slug: string): string {
    return `${API_BASE_URL}/lifecycle/deployments/${slug}/openapi/`;
  },

  /* ---------------- lifecycle: monitoring ---------------- */

  monitoringOverview(): Promise<MonitoringSummary[]> {
    return request(() => client.get<MonitoringSummary[]>("/lifecycle/monitoring/"));
  },

  deploymentMonitoring(slug: string): Promise<{
    summary: MonitoringSummary;
    records: { kind: string; payload: Record<string, unknown>; created_at: string }[];
  }> {
    return request(() =>
      client.get(`/lifecycle/deployments/${slug}/monitoring/`)
    );
  },

  checkDrift(slug: string, rows: Record<string, unknown>[]): Promise<DriftReport> {
    return request(() =>
      client.post<DriftReport>(`/lifecycle/deployments/${slug}/drift-check/`, { rows })
    );
  },
};

/**
 * Data Science Studio and Academy. Every call goes through the same client and
 * error normaliser as the rest of the app; pages never build a request.
 */
function dataScienceQuery(
  params: Record<string, string | number | boolean | undefined>
): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") search.set(key, String(value));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}

export const dataScience = {
  /* ---------------- dashboard, projects, templates ---------------- */
  dashboard(): Promise<DsDashboard> {
    return request(() => client.get<DsDashboard>("/datascience/dashboard/"));
  },

  listTemplates(): Promise<{ results: DsTemplate[]; count: number }> {
    return request(() => client.get("/datascience/templates/"));
  },

  listProjects(): Promise<{ results: DsProject[]; count: number }> {
    return request(() => client.get("/datascience/projects/"));
  },

  createProject(payload: {
    name: string;
    description?: string;
    research_question?: string;
    template_slug?: string;
  }): Promise<{ project: DsProject; template: DsTemplate | null }> {
    return request(() => client.post("/datascience/projects/", payload));
  },

  getProject(id: string): Promise<DsProjectDetail> {
    return request(() => client.get<DsProjectDetail>(`/datascience/projects/${id}/`));
  },

  updateProject(id: string, payload: Partial<Pick<DsProject, "name" | "description" | "research_question" | "archived">>): Promise<DsProject> {
    return request(() => client.patch<DsProject>(`/datascience/projects/${id}/`, payload));
  },

  deleteProject(id: string): Promise<void> {
    return request(() => client.delete<void>(`/datascience/projects/${id}/`));
  },

  /* ---------------- datasets and versions ---------------- */
  listDatasets(project?: string): Promise<{ results: DsDataset[]; count: number }> {
    return request(() =>
      client.get(`/datascience/datasets/${dataScienceQuery({ project })}`)
    );
  },

  uploadDataset(
    projectId: string,
    file: File,
    options: { name?: string; description?: string; table?: string } = {}
  ): Promise<{ dataset: DsDataset; version: DsVersion }> {
    const form = new FormData();
    form.append("project", projectId);
    form.append("file", file);
    if (options.name) form.append("name", options.name);
    if (options.description) form.append("description", options.description);
    if (options.table) form.append("table", options.table);
    return request(() => client.post("/datascience/datasets/upload/", form));
  },

  shareDataset(projectId: string, coreDatasetId: string, name?: string): Promise<{ dataset: DsDataset; version: DsVersion }> {
    return request(() =>
      client.post("/datascience/datasets/share/", {
        project: projectId,
        core_dataset: coreDatasetId,
        name: name ?? "",
      })
    );
  },

  getDataset(id: string): Promise<{ dataset: DsDataset; versions: DsVersionSummary[] }> {
    return request(() => client.get(`/datascience/datasets/${id}/`));
  },

  renameDataset(id: string, payload: { name: string; description?: string }): Promise<DsDataset> {
    return request(() => client.patch<DsDataset>(`/datascience/datasets/${id}/`, payload));
  },

  deleteDataset(id: string): Promise<void> {
    return request(() => client.delete<void>(`/datascience/datasets/${id}/`));
  },

  listVersions(datasetId: string): Promise<{ results: DsVersionSummary[]; count: number }> {
    return request(() => client.get(`/datascience/datasets/${datasetId}/versions/`));
  },

  getVersion(versionId: string): Promise<DsVersion> {
    return request(() => client.get<DsVersion>(`/datascience/versions/${versionId}/`));
  },

  previewDataset(datasetId: string, limit = 100): Promise<DsPreview> {
    return request(() =>
      client.get<DsPreview>(`/datascience/datasets/${datasetId}/preview/${dataScienceQuery({ limit })}`)
    );
  },

  profileDataset(datasetId: string): Promise<DsProfile> {
    return request(() => client.get<DsProfile>(`/datascience/datasets/${datasetId}/profile/`));
  },

  previewVersion(versionId: string, limit = 100): Promise<DsPreview> {
    return request(() =>
      client.get<DsPreview>(`/datascience/versions/${versionId}/preview/${dataScienceQuery({ limit })}`)
    );
  },

  profileVersion(versionId: string): Promise<DsProfile> {
    return request(() => client.get<DsProfile>(`/datascience/versions/${versionId}/profile/`));
  },

  versionDownloadUrl(versionId: string): string {
    return `${API_BASE_URL}/datascience/versions/${versionId}/download/`;
  },

  compareVersions(a: string, b: string): Promise<Record<string, unknown>> {
    return request(() =>
      client.get(`/datascience/versions/compare/${dataScienceQuery({ a, b })}`)
    );
  },

  toWorkbench(datasetId: string): Promise<{ dataset: Record<string, unknown>; note: string }> {
    return request(() => client.post(`/datascience/datasets/${datasetId}/to-workbench/`, {}));
  },

  /* ---------------- EDA and statistics ---------------- */
  runEda(versionId: string, columns?: string[], groupColumn?: string): Promise<{ session: DsAnalysisSession; output: DsEdaOutput }> {
    return request(() =>
      client.post("/datascience/eda/", {
        version: versionId,
        ...(columns && columns.length ? { columns } : {}),
        ...(groupColumn ? { group_column: groupColumn } : {}),
      })
    );
  },

  descriptive(versionId: string, columns?: string[]): Promise<{ session: DsAnalysisSession; output: Record<string, unknown> }> {
    return request(() =>
      client.post("/datascience/statistics/", {
        kind: "descriptive",
        version: versionId,
        ...(columns && columns.length ? { columns } : {}),
      })
    );
  },

  listDistributions(): Promise<{ results: DsDistributionInfo[] }> {
    return request(() => client.get("/datascience/distributions/"));
  },

  evaluateDistribution(payload: {
    distribution: string;
    action: string;
    parameters?: Record<string, number>;
    points?: number[];
    probability?: Record<string, number>;
    sample_size?: number;
    seed?: number | null;
    data?: number[];
    version?: string;
  }): Promise<{ output: DsDistributionOutput }> {
    return request(() => client.post("/datascience/distributions/", payload));
  },

  listTests(): Promise<{ results: DsTestCatalogueEntry[]; notes: string[] }> {
    return request(() => client.get("/datascience/hypothesis-tests/catalogue/"));
  },

  runTest(versionId: string, testType: string, parameters: Record<string, unknown>): Promise<{ session: DsAnalysisSession; output: DsTestOutput }> {
    return request(() =>
      client.post("/datascience/hypothesis-tests/", {
        version: versionId,
        test_type: testType,
        parameters,
      })
    );
  },

  correlations(
    versionId: string,
    options: { columns?: string[]; method?: string; correction?: string } = {}
  ): Promise<{ session: DsAnalysisSession; output: DsCorrelationOutput }> {
    return request(() =>
      client.post("/datascience/correlations/", {
        version: versionId,
        ...options,
      })
    );
  },

  partialCorrelation(versionId: string, x: string, y: string, controls: string[]): Promise<{ output: Record<string, unknown> }> {
    return request(() =>
      client.post("/datascience/correlations/partial/", {
        version: versionId,
        x,
        y,
        controls,
      })
    );
  },

  power(payload: Record<string, unknown>): Promise<{ output: DsPowerOutput }> {
    return request(() => client.post("/datascience/power/", payload));
  },

  assumptions(versionId: string, options: { column?: string; group_column?: string; value_column?: string }): Promise<{ output: { checks: DsAssumptionCheck[]; notes: string[] } }> {
    return request(() =>
      client.post("/datascience/assumptions/", { version: versionId, ...options })
    );
  },

  multipleTesting(pValues: number[], method = "holm"): Promise<{ results: { p_value: number; adjusted: number; method: string; note: string }[] }> {
    return request(() =>
      client.post("/datascience/multiple-testing/", { p_values: pValues, method })
    );
  },

  /* ---------------- transformations ---------------- */
  listOperations(): Promise<{ results: DsOperation[] }> {
    return request(() => client.get("/datascience/operations/"));
  },

  previewTransformation(versionId: string, steps: DsPipelineStep[], limit = 100): Promise<{ output: DsTransformationOutput }> {
    return request(() =>
      client.post("/datascience/transformations/preview/", { version: versionId, steps, limit })
    );
  },

  executeTransformation(
    versionId: string,
    steps: DsPipelineStep[],
    options: { pipeline?: string; notes?: string; save?: boolean } = {}
  ): Promise<{ session: DsAnalysisSession; output_version: DsVersion; preview: DsTransformationOutput }> {
    return request(() =>
      client.post("/datascience/transformations/", {
        version: versionId,
        steps,
        ...options,
      })
    );
  },

  listPipelines(project?: string): Promise<{ results: DsPipeline[]; count: number }> {
    return request(() =>
      client.get(`/datascience/pipelines/${dataScienceQuery({ project })}`)
    );
  },

  createPipeline(payload: { project: string; name: string; description?: string; steps: DsPipelineStep[] }): Promise<DsPipeline> {
    return request(() => client.post<DsPipeline>("/datascience/pipelines/", payload));
  },

  updatePipeline(id: string, payload: Partial<Pick<DsPipeline, "name" | "description" | "steps">>): Promise<DsPipeline> {
    return request(() => client.patch<DsPipeline>(`/datascience/pipelines/${id}/`, payload));
  },

  deletePipeline(id: string): Promise<void> {
    return request(() => client.delete<void>(`/datascience/pipelines/${id}/`));
  },

  /* ---------------- visualizations ---------------- */
  listVisualizations(project?: string): Promise<{ results: DsVisualization[]; count: number }> {
    return request(() =>
      client.get(`/datascience/visualizations/${dataScienceQuery({ project })}`)
    );
  },

  createVisualization(payload: {
    project: string;
    version: string;
    chart_type: string;
    title?: string;
    configuration: Record<string, unknown>;
    save?: boolean;
  }): Promise<{ chart: DsChartOutput; artifact: DsVisualization | null }> {
    return request(() => client.post("/datascience/visualizations/", payload));
  },

  getVisualization(id: string): Promise<DsVisualization> {
    return request(() => client.get<DsVisualization>(`/datascience/visualizations/${id}/`));
  },

  deleteVisualization(id: string): Promise<void> {
    return request(() => client.delete<void>(`/datascience/visualizations/${id}/`));
  },

  visualizationExportUrl(id: string, format: "svg" | "png" | "html"): string {
    return `${API_BASE_URL}/datascience/visualizations/${id}/export/?format=${format}`;
  },

  /* ---------------- reports ---------------- */
  listReports(project?: string): Promise<{ results: DsReport[]; count: number }> {
    return request(() =>
      client.get(`/datascience/reports/${dataScienceQuery({ project })}`)
    );
  },

  createReport(payload: {
    project: string;
    title?: string;
    version?: string;
    analysis_ids?: string[];
    visualization_ids?: string[];
    include?: string[];
    content?: Record<string, unknown>;
    export_format?: string;
  }): Promise<DsReport> {
    return request(() => client.post<DsReport>("/datascience/reports/", payload));
  },

  getReport(id: string): Promise<DsReport> {
    return request(() => client.get<DsReport>(`/datascience/reports/${id}/`));
  },

  updateReport(id: string, payload: { title?: string; content?: Record<string, unknown> }): Promise<DsReport> {
    return request(() => client.patch<DsReport>(`/datascience/reports/${id}/`, payload));
  },

  deleteReport(id: string): Promise<void> {
    return request(() => client.delete<void>(`/datascience/reports/${id}/`));
  },

  reportExportUrl(id: string, format: string): string {
    return `${API_BASE_URL}/datascience/reports/${id}/export/?format=${format}`;
  },

  /* ---------------- experiments and jobs ---------------- */
  listExperiments(project?: string): Promise<{ results: DsExperiment[]; count: number }> {
    return request(() =>
      client.get(`/datascience/experiments/${dataScienceQuery({ project })}`)
    );
  },

  createExperiment(payload: {
    project: string;
    version: string;
    name: string;
    hypothesis?: string;
    analysis_type: string;
    configuration?: Record<string, unknown>;
    seed?: number | null;
  }): Promise<DsExperiment> {
    return request(() => client.post<DsExperiment>("/datascience/experiments/", payload));
  },

  compareExperiments(ids: string[]): Promise<DsExperimentComparison> {
    return request(() =>
      client.get(`/datascience/experiments/compare/${dataScienceQuery({ ids: ids.join(",") })}`)
    );
  },

  listJobs(project?: string): Promise<{ results: DsJob[]; count: number }> {
    return request(() => client.get(`/datascience/jobs/${dataScienceQuery({ project })}`));
  },

  getJob(id: string): Promise<DsJob> {
    return request(() => client.get<DsJob>(`/datascience/jobs/${id}/`));
  },

  cancelJob(id: string): Promise<DsJob> {
    return request(() => client.post<DsJob>(`/datascience/jobs/${id}/cancel/`, {}));
  },

  /* ---------------- Python Lab and notebooks ---------------- */
  pythonLabStatus(): Promise<DsPythonLabStatus> {
    return request(() => client.get<DsPythonLabStatus>("/datascience/python-lab/"));
  },

  runPython(code: string, versionId?: string, timeout?: number): Promise<{ result: DsPythonLabResult }> {
    return request(() =>
      client.post("/datascience/python-lab/", {
        code,
        ...(versionId ? { version: versionId } : {}),
        ...(timeout ? { timeout } : {}),
      })
    );
  },

  listNotebooks(project?: string): Promise<{ results: DsNotebookArtifact[]; count: number }> {
    return request(() =>
      client.get(`/datascience/notebooks/${dataScienceQuery({ project })}`)
    );
  },

  notebookTemplate(): Promise<{ notebook: DsNotebook }> {
    return request(() => client.get("/datascience/notebooks/templates/"));
  },

  createNotebook(project: string, name: string, notebook?: DsNotebook): Promise<DsNotebookArtifact> {
    return request(() =>
      client.post<DsNotebookArtifact>("/datascience/notebooks/", {
        project,
        name,
        ...(notebook ? { notebook } : {}),
      })
    );
  },

  getNotebook(id: string): Promise<DsNotebookArtifact> {
    return request(() => client.get<DsNotebookArtifact>(`/datascience/notebooks/${id}/`));
  },

  updateNotebook(id: string, payload: { name?: string; notebook?: DsNotebook }): Promise<DsNotebookArtifact> {
    return request(() => client.patch<DsNotebookArtifact>(`/datascience/notebooks/${id}/`, payload));
  },

  deleteNotebook(id: string): Promise<void> {
    return request(() => client.delete<void>(`/datascience/notebooks/${id}/`));
  },

  executeNotebook(id: string, versionId?: string, timeout?: number): Promise<{ result: DsPythonLabResult; notebook: DsNotebookArtifact }> {
    return request(() =>
      client.post(`/datascience/notebooks/${id}/execute/`, {
        ...(versionId ? { version: versionId } : {}),
        ...(timeout ? { timeout } : {}),
      })
    );
  },

  notebookDownloadUrl(id: string): string {
    return `${API_BASE_URL}/datascience/notebooks/${id}/download/`;
  },

  /* ---------------- assistant ---------------- */
  assistantStatus(): Promise<{ enabled: boolean; model: string | null; data_policy: string }> {
    return request(() => client.get("/datascience/assistant/"));
  },

  askAssistant(payload: {
    project?: string;
    version?: string;
    analysis?: string;
    messages: { role: "user" | "assistant"; content: string }[];
  }): Promise<{ reply: string; context: Record<string, unknown>; model: string }> {
    return request(() => client.post("/datascience/assistant/", payload));
  },

  /* ---------------- Academy ---------------- */
  academyCatalogue(): Promise<DsAcademyCatalogue> {
    return request(() => client.get<DsAcademyCatalogue>("/datascience/academy/"));
  },

  academyCourses(params: { level?: string; track?: string; q?: string } = {}): Promise<{
    results: DsCourseSummary[];
    count: number;
    levels: string[];
    tracks: string[];
  }> {
    return request(() =>
      client.get(`/datascience/academy/courses/${dataScienceQuery(params)}`)
    );
  },

  academyCourse(courseId: string): Promise<DsCourseDetail> {
    return request(() => client.get<DsCourseDetail>(`/datascience/academy/courses/${courseId}/`));
  },

  academyLesson(courseId: string, lessonId: string): Promise<{
    course: DsCourseSummary;
    lesson: DsLesson;
    previous: string | null;
    next: string | null;
  }> {
    return request(() =>
      client.get(`/datascience/academy/courses/${courseId}/lessons/${lessonId}/`)
    );
  },

  submitExam(courseId: string, answers: number[]): Promise<{ submission: DsSubmission; result: DsExamResult }> {
    return request(() =>
      client.post(`/datascience/academy/courses/${courseId}/exam/`, { answers })
    );
  },

  submitCourseWork(courseId: string, payload: { kind: "assignment" | "capstone"; title?: string; payload: Record<string, unknown> }): Promise<DsSubmission> {
    return request(() =>
      client.post(`/datascience/academy/courses/${courseId}/submissions/`, payload)
    );
  },

  courseSubmissions(courseId: string): Promise<{ results: DsSubmission[]; count: number }> {
    return request(() =>
      client.get(`/datascience/academy/courses/${courseId}/submissions/`)
    );
  },

  enroll(courseId: string): Promise<DsEnrollment> {
    return request(() => client.post<DsEnrollment>("/datascience/academy/enrollments/", { course_id: courseId }));
  },

  enrollments(): Promise<{ results: DsEnrollment[]; count: number }> {
    return request(() => client.get("/datascience/academy/enrollments/"));
  },

  academyProgress(): Promise<{
    results: DsCourseProgress[];
    enrolled: number;
    completed: number;
    notes: string[];
  }> {
    return request(() => client.get("/datascience/academy/progress/"));
  },

  mySubmissions(): Promise<{ results: DsSubmission[]; count: number }> {
    return request(() => client.get("/datascience/academy/submissions/"));
  },

  labs(): Promise<{ results: DsLab[]; count: number }> {
    return request(() => client.get("/datascience/academy/labs/"));
  },

  lab(labId: string): Promise<DsLab> {
    return request(() => client.get<DsLab>(`/datascience/academy/labs/${labId}/`));
  },

  submitLab(labId: string, payload: { title?: string; payload: Record<string, unknown> }): Promise<DsSubmission> {
    return request(() =>
      client.post(`/datascience/academy/labs/${labId}/submissions/`, {
        kind: "lab",
        ...payload,
      })
    );
  },

  paths(): Promise<{ results: DsLearningPath[] }> {
    return request(() => client.get("/datascience/academy/paths/"));
  },

  specializations(): Promise<{ results: DsSpecialization[] }> {
    return request(() => client.get("/datascience/academy/specializations/"));
  },

  certifications(): Promise<{ results: DsCertification[]; disclaimer: string }> {
    return request(() => client.get("/datascience/academy/certifications/"));
  },

  certificationStatus(id: string): Promise<DsCertificationStatus> {
    return request(() => client.get(`/datascience/academy/certifications/${id}/status/`));
  },
};

export default services;
