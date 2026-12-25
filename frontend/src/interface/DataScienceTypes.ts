/** API shapes for the Data Science Studio and Academy (`/api/datascience/`). */

export type DsLevel = "Fundamental" | "Intermediate" | "Advanced" | "Expert";

export interface DsProject {
  id: string;
  name: string;
  description: string;
  research_question: string;
  template_slug: string;
  archived: boolean;
  dataset_count: number;
  analysis_count: number;
  report_count: number;
  visualization_count: number;
  created_at: string;
  updated_at: string;
}

export interface DsVersionSummary {
  id: string;
  version: number;
  parent: string | null;
  row_count: number;
  column_count: number;
  size_bytes: number;
  checksum: string;
  source_type: string;
  notes: string;
  created_at: string;
}

export interface DsNumericDetails {
  count: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  q1: number | null;
  median: number | null;
  q3: number | null;
  max: number | null;
  iqr: number | null;
  skewness: number | null;
  kurtosis: number | null;
  zeros: number;
  outliers_iqr: number;
  outlier_pct: number;
  cv: number | null;
}

export interface DsCategoricalDetails {
  count: number;
  unique: number;
  top_values: { value: string; count: number }[];
  top_share: number | null;
  entropy: number | null;
}

export interface DsColumnProfile {
  name: string;
  dtype: string;
  kind: "numeric" | "categorical" | "boolean" | "datetime" | "text";
  missing: number;
  missing_pct: number;
  unique: number;
  sample_values: string[];
  min: number | null;
  max: number | null;
  mean: number | null;
  std: number | null;
  top_values: { value: string; count: number }[] | null;
  suitable_as_target: boolean;
  suggested_task: string | null;
  non_null: number;
  memory_bytes: number;
  distinct_ratio: number;
  is_constant: boolean;
  possible_identifier: boolean;
  placeholder_count: number;
  whitespace_issues: number;
  high_cardinality: boolean;
  numeric_details: DsNumericDetails | null;
  categorical_details: DsCategoricalDetails | null;
  date_parse_ratio: number;
  looks_like_date: boolean;
  name_suggests_date: boolean;
  numeric_parse_ratio: number | null;
  mixed_type: boolean;
}

export interface DsQualityWarning {
  code: string;
  severity: "info" | "warning" | "critical";
  column: string | null;
  message: string;
}

export interface DsQualityReport {
  summary: {
    rows: number;
    columns: number;
    total_rows: number;
    missing_cells: number;
    missing_pct: number;
    duplicate_rows: number;
    memory_bytes: number;
    quality_score: number;
    sampled: boolean;
    sample_rows: number;
  };
  warnings: DsQualityWarning[];
  recommendations: { title: string; detail: string }[];
  notes: string[];
}

export interface DsProfile {
  id: string;
  column_statistics: DsColumnProfile[];
  numeric_summary: Record<string, unknown>[];
  categorical_summary: Record<string, unknown>[];
  quality_report: DsQualityReport;
  sampled_rows: number;
  computed_at: string;
}

export interface DsDataset {
  id: string;
  project: string;
  name: string;
  description: string;
  original_filename: string;
  source_format: string;
  core_dataset: string | null;
  latest_version: DsVersionSummary | null;
  version_count: number;
  created_at: string;
  updated_at: string;
}

export interface DsVersion extends DsVersionSummary {
  dataset: string;
  dataset_name: string;
  schema: DsColumnProfile[];
  recipe: Record<string, unknown> | null;
  profile: DsProfile | null;
}

export interface DsPreview {
  columns: string[];
  rows: (string | number | boolean | null)[][];
  limit: number;
  returned: number;
  total_rows: number;
  truncated: boolean;
}

export interface DsAnalysisSession {
  id: string;
  project: string;
  version: string;
  analysis_type: string;
  configuration: Record<string, unknown>;
  status: string;
  error: string;
  output_version: string | null;
  pipeline: string | null;
  duration_ms: number;
  created_at: string;
  finished_at: string | null;
  result?: {
    output: Record<string, unknown>;
    metrics: Record<string, unknown>;
    warnings: string[];
    created_at: string;
  } | null;
}

export interface DsProjectDetail {
  project: DsProject;
  datasets: DsDataset[];
  recent_analyses: DsAnalysisSession[];
  recent_reports: DsReport[];
  recent_experiments: DsExperiment[];
  pipelines: DsPipeline[];
}

export interface DsTemplate {
  slug: string;
  name: string;
  description: string;
  research_question: string;
  dataset_hint: string;
  objectives: string[];
  analyses: string[];
  charts: string[];
  steps: DsPipelineStep[];
  disclaimer: string;
}

export interface DsDashboard {
  projects: number;
  datasets: number;
  versions: number;
  analyses: number;
  reports: number;
  recent_projects: DsProject[];
  recent_datasets: DsDataset[];
  recent_analyses: DsAnalysisSession[];
  capabilities: {
    formats: string[];
    python_lab: "bubblewrap" | "reduced" | "unavailable";
    assistant: boolean;
  };
}

/* ------------------------------------------------------------------ */
/* Charts                                                             */
/* ------------------------------------------------------------------ */
export interface DsChartPoint {
  x: string;
  y: number | null;
}

export interface DsChartSeries {
  name: string | null;
  points?: DsChartPoint[];
  x?: number[];
  y?: number[];
  values?: number[];
  counts?: number[];
  edges?: number[];
  group?: string;
  density?: number[];
  box?: Record<string, unknown>;
}

export interface DsChartData {
  categories?: string[];
  series?: DsChartSeries[];
  slices?: { label: string; value: number; share: number }[];
  total?: number;
  points?: Record<string, unknown>[];
  trend?: { slope: number; intercept: number } | null;
  reference?: { slope: number; intercept: number } | null;
  correlation?: { coefficient: number; p_value: number } | null;
  groups?: Record<string, unknown>[];
  x_labels?: string[];
  y_labels?: string[];
  values?: (number | null)[][];
  min?: number;
  max?: number;
  variables?: { name: string; histogram: { counts: number[]; edges: number[] } }[];
  cells?: Record<string, unknown>[];
  dimensions?: string[];
  rows?: { values: number[]; group: string | null }[];
  indicators?: { name: string; max: number }[];
  nodes?: Record<string, unknown>[];
  links?: Record<string, unknown>[];
  candles?: { date: string; open: number; high: number; low: number; close: number }[];
  observed?: { date: string; value: number }[];
  trend_series?: { date: string; value: number }[];
  seasonal?: { date: string; value: number }[];
  residual?: { date: string; value: number }[];
  bounds?: { min_lat: number; max_lat: number; min_lon: number; max_lon: number };
  x_label?: string;
  y_label?: string;
  value_label?: string | null;
  notes?: string[];
  [key: string]: unknown;
}

export interface DsChartOutput {
  chart_type: string;
  title: string;
  configuration: Record<string, unknown>;
  data: DsChartData;
  notes: string[];
}

export interface DsVisualization {
  id: string;
  project: string;
  version: string;
  title: string;
  chart_type: string;
  configuration: Record<string, unknown>;
  data: DsChartData;
  notes: string;
  export_file: string | null;
  created_at: string;
}

/* ------------------------------------------------------------------ */
/* Wrangling                                                          */
/* ------------------------------------------------------------------ */
export interface DsPipelineStep {
  operation: string;
  parameters: Record<string, unknown>;
  enabled?: boolean;
}

export interface DsOperation {
  name: string;
  label: string;
  group: string;
  description: string;
  parameters: Record<string, string>;
}

export interface DsPipeline {
  id: string;
  project: string;
  name: string;
  description: string;
  steps: DsPipelineStep[];
  version: number;
  is_recipe: boolean;
  created_at: string;
  updated_at: string;
}

export interface DsTransformationLog {
  step: number;
  operation: string;
  message: string;
  skipped?: boolean;
  rows_before?: number;
  rows_after?: number;
  columns_before?: number;
  columns_after?: number;
}

export interface DsTransformationOutput {
  steps: DsTransformationLog[];
  warnings: string[];
  rows_before: number;
  rows_after: number;
  columns_before: number;
  columns_after: number;
  checksum_before: string;
  preview?: DsPreview;
  output_version?: DsVersionSummary;
}

/* ------------------------------------------------------------------ */
/* Statistics                                                         */
/* ------------------------------------------------------------------ */
export interface DsHypotheses {
  null: string;
  alternative: string;
  alternative_type: string;
}

export interface DsEffectSize {
  name: string;
  value: number | null;
  magnitude: string | null;
  detail: string;
}

export interface DsConfidenceInterval {
  level: number;
  of: string;
  lower: number | null;
  upper: number | null;
  method?: string;
}

export interface DsTestOutput {
  test: string;
  test_label: string;
  hypotheses: DsHypotheses;
  alpha: number;
  assumptions: string[];
  warnings: string[];
  sample: Record<string, unknown>;
  result: Record<string, unknown>;
  effect_size: DsEffectSize | null;
  confidence_interval: DsConfidenceInterval | null;
  interpretation: string;
  notes: string[];
}

export interface DsTestCatalogueEntry {
  name: string;
  label: string;
  purpose: string;
  outcome: string;
  design: string;
  parametric: boolean;
  assumptions: string[];
}

export interface DsDistributionInfo {
  name: string;
  label: string;
  discrete: boolean;
  parameters: Record<string, number>;
  parameter_descriptions: Record<string, string>;
}

export interface DsDistributionOutput {
  distribution: string;
  label: string;
  discrete: boolean;
  parameters: Record<string, number>;
  density_label: string;
  support: { min: number | null; max: number | null };
  plot?: { x: number[]; density: (number | null)[]; cdf: (number | null)[] };
  summary?: Record<string, number | null>;
  points?: number[];
  action?: string;
  values?: (number | null)[];
  interval?: Record<string, number | null>;
  sample?: {
    size: number;
    seed: number | null;
    values_preview: (number | null)[];
    mean: number | null;
    std: number | null;
    histogram: { counts: number[]; edges: number[] };
  };
  fit?: { parameters: Record<string, number>; sample_size: number };
  goodness_of_fit?: {
    statistic: number | null;
    p_value: number | null;
    detail: Record<string, unknown>;
    interpretation: string;
  };
}

export interface DsCorrelationPair {
  x: string;
  y: string;
  coefficient: number | null;
  p_value: number | null;
  adjusted_p_value: number | null;
  n: number;
}

export interface DsCorrelationOutput {
  method: string;
  columns: string[];
  matrix: (number | null)[][];
  p_values: (number | null)[][];
  n: (number | null)[][];
  pairs: DsCorrelationPair[];
  correction: string;
  alpha: number;
  strongest: DsCorrelationPair | null;
  caveats: string[];
}

export interface DsPowerOutput {
  design: string;
  method: string;
  n?: number;
  n_per_group?: number;
  alpha: number;
  effect_size?: number;
  target_power?: number;
  achieved_power?: number;
  power?: number;
  notes: string[];
}

export interface DsAssumptionCheck {
  check: string;
  group?: string;
  statistic?: number | null;
  p_value?: number | null;
  n?: number;
  count?: number;
  message: string;
}

export interface DsEdaObservation {
  text: string;
  evidence: string;
}

export interface DsEdaOutput {
  overview: {
    rows: number;
    columns: number;
    selected_columns: string[];
    numeric_columns: string[];
    categorical_columns: string[];
    datetime_columns: string[];
    missing_cells: number;
    duplicate_rows: number;
    duplicate_pct: number;
    memory_bytes: number;
  };
  univariate: Record<string, unknown>[];
  bivariate: {
    correlation?: DsCorrelationOutput;
    scatter?: Record<string, unknown>[];
    group_comparisons?: Record<string, unknown>[];
    crosstabs?: Record<string, unknown>[];
  };
  multivariate: Record<string, unknown>;
  anomalies: { column: string; count: number; pct: number; threshold: string; examples: number[] }[];
  report: {
    observations: DsEdaObservation[];
    hypotheses: { text: string; status: string }[];
    recommended_investigations: string[];
    disclaimer: string;
  };
  notes: string[];
}

/* ------------------------------------------------------------------ */
/* Reports / experiments / jobs / notebooks                           */
/* ------------------------------------------------------------------ */
export interface DsReportSection {
  id?: string;
  title: string;
  body?: string;
  table?: { columns: string[]; rows: (string | number)[][] };
  chart?: Record<string, unknown>;
  analysis?: Record<string, unknown>;
}

export interface DsReportContent {
  sections: DsReportSection[];
  metadata?: Record<string, unknown>;
  references?: Record<string, unknown>;
}

export interface DsReport {
  id: string;
  project: string;
  title: string;
  content: DsReportContent;
  export_format: string;
  export_file: string | null;
  references: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  download_url?: string | null;
}

export interface DsExperiment {
  id: string;
  project: string;
  version: string;
  name: string;
  hypothesis: string;
  configuration: Record<string, unknown>;
  results: {
    output?: Record<string, unknown>;
    summary?: Record<string, unknown>;
    duration_ms?: number;
  };
  status: string;
  seed: number | null;
  library_versions: Record<string, string | null>;
  created_at: string;
}

export interface DsExperimentComparison {
  results: {
    id: string;
    name: string;
    dataset_version: number;
    dataset_version_id: string;
    configuration: Record<string, unknown>;
    results: Record<string, unknown>;
    seed: number | null;
    library_versions: Record<string, string | null>;
    created_at: string;
  }[];
  count: number;
  notes: string[];
}

export interface DsJob {
  id: string;
  project: string;
  kind: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: number | null;
  payload: Record<string, unknown>;
  result: Record<string, unknown>;
  error: string;
  cancel_requested: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface DsNotebookCell {
  cell_type: "code" | "markdown";
  source: string | string[];
  metadata?: Record<string, unknown>;
  outputs?: Record<string, unknown>[];
  execution_count?: number | null;
}

export interface DsNotebook {
  cells: DsNotebookCell[];
  metadata: Record<string, unknown>;
  nbformat: number;
  nbformat_minor: number;
}

export interface DsNotebookArtifact {
  id: string;
  project: string;
  name: string;
  notebook_path: string;
  notebook: DsNotebook;
  execution_status: string;
  last_result: DsPythonLabResult | Record<string, never>;
  execution_history: {
    at: string;
    status: string;
    sandbox: string;
    stdout_preview: string;
    error: string;
  }[];
  created_at: string;
  updated_at: string;
}

export interface DsPythonLabResult {
  status: "completed" | "failed" | "timeout";
  sandbox: "bubblewrap" | "reduced" | "unavailable";
  stdout: string;
  stderr: string;
  result: string | null;
  error: string | null;
  figures: string[];
  dataset_loaded: boolean;
  duration_limit_seconds?: number;
}

export interface DsPythonLabStatus {
  sandbox: "bubblewrap" | "reduced" | "unavailable";
  enabled: boolean;
  notes: string[];
}

/* ------------------------------------------------------------------ */
/* Academy                                                            */
/* ------------------------------------------------------------------ */
/** A notebook a course or lesson links to; `description` is set for hand-written notebooks. */
export interface DsNotebookRef {
  path: string;
  title: string;
  description?: string;
}

export interface DsCourseSummary {
  id: string;
  number: number;
  title: string;
  level: DsLevel;
  level_label: string;
  track: string;
  description: string;
  prerequisites: string[];
  prerequisite_courses: string[];
  outcomes: string[];
  lesson_count: number;
  estimated_minutes: number;
  has_capstone: boolean;
  /** True when the course has a guided "Build it from scratch" project. */
  has_from_scratch?: boolean;
  notebook: DsNotebookRef;
  ethical_note?: string | null;
}

/** A short runnable snippet shown in a detailed lesson. */
export interface DsLessonCode {
  title: string;
  source: string;
  explanation: string;
}

/** The from-scratch build step a detailed lesson prepares for. */
export interface DsBuildStepRef {
  number: number;
  title: string;
  notebook: DsNotebookRef;
}

export interface DsFromScratchStep {
  number: number;
  title: string;
  goal: string;
  you_write: string[];
  check: string;
}

/** A course's guided build of its core system, in a hand-written notebook. */
export interface DsFromScratch {
  title: string;
  summary: string;
  notebook: DsNotebookRef;
  steps: DsFromScratchStep[];
  outcome: string;
  estimated_minutes: number | null;
}

export interface DsLesson {
  id: string;
  title: string;
  minutes: number;
  intro: string;
  objectives: string[];
  sections: { title: string; body: string }[];
  example: { title: string; body: string };
  practice: string[];
  notebook: DsNotebookRef;
  references: { title: string; url: string }[];
  code: DsLessonCode | null;
  build_step: DsBuildStepRef | null;
  quiz: {
    question: string;
    options: string[];
    correct_index: number;
    explanation: string;
  };
}

export interface DsExamQuestion {
  id: string;
  lesson_id: string;
  question: string;
  options: string[];
  correct_index?: number;
  explanation?: string;
}

export interface DsCourseDetail extends DsCourseSummary {
  lessons: DsLesson[];
  from_scratch: DsFromScratch | null;
  assessment: {
    components: string[];
    pass_mark: number;
    requires_capstone: boolean;
    notes: string[];
  };
  capstone: {
    title: string;
    brief: string;
    deliverables: string[];
    rubric: string[];
  } | null;
  references: { title: string; url: string }[];
  exam: {
    title: string;
    pass_mark: number;
    time_limit_minutes: number;
    questions: DsExamQuestion[];
    question_count: number;
    notes: string[];
  };
}

export interface DsLab {
  id: string;
  title: string;
  level: DsLevel;
  minutes: number;
  problem: string;
  dataset: string;
  objectives: string[];
  requirements: string[];
  methodology: string[];
  starter_notebook: string;
  evaluation: string[];
  deliverables: string[];
  extensions: string[];
}

export interface DsLearningPath {
  id: string;
  name: string;
  level: DsLevel;
  audience: string;
  outcome: string;
  course_ids: string[];
  courses: DsCourseSummary[];
  project: { title: string; brief: string };
  notes: string[];
}

export interface DsSpecialization {
  id: string;
  name: string;
  course_ids: string[];
  courses: DsCourseSummary[];
  description: string;
  disclaimer: string;
}

export interface DsCertification {
  id: string;
  name: string;
  level: DsLevel;
  /** The courses this certificate requires, fixed so new courses never change it. */
  course_ids: string[];
  requirements: string[];
  assessment: string;
  disclaimer: string;
}

export interface DsCourseProgress {
  course_id: string;
  title: string;
  level: DsLevel;
  lesson_count: number;
  completed_lessons: number;
  completion: number;
  next_lesson_id: string | null;
  lessons_complete: boolean;
  exam: { score: number | null; passed: boolean | null; submission_id: string } | null;
  exam_passed: boolean;
  capstone_required: boolean;
  capstone: { status: string; passed: boolean | null; submission_id: string } | null;
  capstone_ok: boolean;
  course_complete: boolean;
}

export interface DsEnrollment {
  id: string;
  course_id: string;
  course_title: string | null;
  status: "active" | "completed" | "withdrawn";
  last_lesson_id: string;
  enrolled_at: string;
  completed_at: string | null;
}

export interface DsSubmission {
  id: string;
  course_id: string;
  kind: "exam" | "assignment" | "capstone" | "lab";
  title: string;
  payload: Record<string, unknown>;
  result: Record<string, unknown>;
  score: number | null;
  passed: boolean | null;
  status: string;
  created_at: string;
}

export interface DsExamResult {
  course_id: string;
  score: number;
  correct: number;
  total: number;
  passed: boolean;
  pass_mark: number;
  questions: {
    question_id: string;
    question: string;
    selected_index: number;
    correct_index: number;
    correct: boolean;
    explanation: string;
  }[];
  notes: string[];
}

export interface DsCertificationStatus {
  certification: DsCertification;
  eligible: boolean;
  courses_complete: boolean;
  labs_complete: boolean;
  courses: DsCourseProgress[];
  labs: { lab_id: string; passed: boolean; submitted: boolean; status: string }[];
  missing_courses: string[];
  notes: string[];
}

export interface DsAcademyCatalogue {
  course_count: number;
  lesson_count: number;
  levels: DsLevel[];
  level_labels: Record<string, string>;
  counts_by_level: Record<string, number>;
  lessons_by_level: Record<string, number>;
  tracks: string[];
  paths: number;
  labs: number;
  specializations: number;
  certifications: number;
  notes: string[];
}