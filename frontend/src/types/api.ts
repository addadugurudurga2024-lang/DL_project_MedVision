export type TargetClass = 'Cardiomegaly' | 'Effusion' | 'Pneumonia' | 'Pneumothorax';

export interface RootResponse {
  status: string;
  service: string;
  version: string;
  phase: string;
  docs_url: string;
  scope_notice: string;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  python_version: string;
  platform: string;
  device_target: string;
  message: string;
}

export interface ReadinessResponse {
  status: 'ready' | 'not_ready';
  model_ready: boolean;
  checkpoint_verified: boolean;
  database_ready: boolean;
  database_name: string;
  indexes_initialized: boolean;
  details: Record<string, string>;
}

export interface PreprocessingSpec {
  spec_id: string;
  color_mode: string;
  resize: [number, number];
  interpolation: string;
  scaling: string;
  normalization_mean: [number, number, number];
  normalization_std: [number, number, number];
  normalization_source: string;
  applied_once: boolean;
}

export interface ModelInfoResponse {
  model_name: string;
  architecture: string;
  model_version: string;
  checkpoint_path: string;
  checkpoint_verified: boolean;
  checkpoint_sha256: string | null;
  checkpoint_epoch: number | null;
  parameter_count: number;
  device: string;
  torch_num_threads: number;
  input_channels: number;
  input_size: [number, number];
  num_classes: number;
  label_order: TargetClass[];
  model_ready: boolean;
  load_time_ms: number | null;
  explainability_available: boolean;
  gradcam_target_layer: string;
  preprocessing: PreprocessingSpec;
  clinical_notice: string;
}

export interface LabelPrediction {
  label: TargetClass | string;
  raw_logit: number;
  score: number;
  score_type: string;
}

export interface ImageDimensions {
  width: number;
  height: number;
}

export interface ValidationSummary {
  is_valid: boolean;
  technical_status: string;
  validation_stage: string;
  detected_format: string | null;
  detected_mime_type: string | null;
  file_size_bytes: number | null;
  image_dimensions: ImageDimensions | null;
  image_mode: string | null;
  screening_status: string | null;
  screening_decision: string | null;
  screening_reason: string | null;
  is_inference_eligible: boolean;
  semantic_eligibility?: string | null;
  warnings: string[];
  evidence_warnings: string[];
  sanitized_metadata: Record<string, unknown>;
}

export interface Timings {
  validation_ms: number;
  preprocessing_ms: number;
  inference_ms: number;
  total_pipeline_ms: number;
}

export interface AnalysisResponse {
  status: string;
  analysis_id: string;
  result_id: string;
  save_token: string;
  expires_at: string;
  is_temporary: boolean;
  created_at: string;
  model_name: string;
  model_version: string;
  preprocessing_spec: string;
  prediction_labels: string[];
  predictions: LabelPrediction[];
  validation_summary: ValidationSummary;
  processing_duration_ms: number;
  timings_ms: Timings;
  persisted_in_database: boolean;
  semantic_eligibility: string;
  inference_mode: string;
  disclaimer: string;
}

export type BackendEligibilityStatus =
  | 'ELIGIBLE'
  | 'EXPERIMENTAL_RASTER'
  | 'INDETERMINATE'
  | 'REJECTED';

export interface ValidateUploadResponse {
  status: string;
  inference_available: boolean;
  eligibility_status: BackendEligibilityStatus;
  semantic_eligibility?: string;
  inference_mode?: string;
  error_code: string | null;
  reason: string;
  validation_summary: ValidationSummary;
  privacy_notice: string;
}

export interface SaveHistoryRequest {
  result_id: string;
  save_token: string;
}

export interface SaveHistoryResponse {
  status: string;
  saved: boolean;
  already_saved: boolean;
  analysis_id: string;
  result_id: string;
  created_at: string;
  message: string;
  record: HistoryItem;
}

export interface GradCAMStatistics {
  cam_min: number;
  cam_max: number;
  cam_mean: number;
  non_zero_spatial_fraction: number;
  alpha_blend_factor: number;
}

export interface ExplainResponse {
  status: string;
  target_class: string;
  target_class_index: number;
  target_layer: string;
  raw_logit: number;
  model_score: number;
  overlay_image_format: string;
  overlay_image_base64: string;
  image_dimensions: ImageDimensions;
  cam_statistics: GradCAMStatistics;
  validation_summary: ValidationSummary;
  processing_duration_ms: number;
  disclaimer: string;
}

export interface HistorySanitizedMetadata {
  detected_format: string | null;
  detected_mime_type: string | null;
  file_size_bytes: number | null;
  image_dimensions: ImageDimensions | null;
  image_mode: string | null;
  acquisition: Record<string, unknown>;
  warnings: string[];
}

export interface HistoryItem {
  analysis_id: string;
  created_at: string;
  model_name: string;
  model_version: string;
  prediction_labels: string[];
  predictions: LabelPrediction[];
  validation_status: string;
  screening_decision: string | null;
  screening_status: string | null;
  inference_eligible: boolean;
  preprocessing_spec: string;
  execution_status: string;
  processing_duration_ms: number;
  timings_ms: Timings | null;
  sanitized_metadata: HistorySanitizedMetadata;
}

export interface HistoryListResponse {
  status: string;
  items: HistoryItem[];
  total_count: number;
  limit: number;
  offset: number;
}

export interface DeleteHistoryResponse {
  status: string;
  analysis_id: string;
  deleted: boolean;
  message: string;
}

export interface BackendErrorResponse {
  status: 'error';
  error_code: string;
  message: string;
  details: Record<string, unknown>;
  timestamp_utc: string;
}

export type BackendLifecycleState =
  | 'connecting'
  | 'warming_up'
  | 'ready'
  | 'busy'
  | 'degraded'
  | 'unavailable';

export interface BackendStatusSnapshot {
  lifecycle: BackendLifecycleState;
  apiReachable: boolean;
  modelReady: boolean;
  databaseReady: boolean;
  health: HealthResponse | null;
  readiness: ReadinessResponse | null;
  modelInfo: ModelInfoResponse | null;
  latencyMs: number | null;
  lastCheckedAt: string | null;
  statusMessage: string;
}

export interface AuthUser {
  user_id: string;
  username: string;
  email: string;
  role: string;
  created_at: string;
}

export interface AuthStatusResponse {
  status: string;
  auth_required: boolean;
  environment: string;
  authenticated: boolean;
  user: AuthUser | null;
}

export interface AuthTokenResponse {
  status: string;
  access_token: string;
  token_type: string;
  expires_in_seconds: number;
  user: AuthUser;
}
