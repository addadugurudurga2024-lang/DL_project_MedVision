/**
 * Pure UI state & guardrail helpers for Grad-CAM Visual Evidence (Feature 3).
 *
 * Ensures:
 * - No automatic CPU inference on mount or class selection
 * - Authoritative class labeling of displayed overlays (prevents mislabeling)
 * - Clean handling of fresh vs. MongoDB historical records without stored images
 * - Deterministic view-mode, opacity, zoom, reset, and error-recovery transitions
 */

import {
  DEFAULT_EXPLAIN_ALPHA,
  MAX_EXPLAIN_ALPHA,
  MIN_EXPLAIN_ALPHA,
  TARGET_CLASSES,
} from '../constants/config.ts';
import type { ExplainResponse, LabelPrediction, TargetClass } from '../types/api';
import type { ApiError } from './errorMapper.ts';

export type GradCamViewMode = 'overlay' | 'side_by_side' | 'compare';

export type GradCamSourceKind =
  | 'missing_history'
  | 'missing_file'
  | 'dicom_attached'
  | 'raster_attached';

export interface GradCamSourceState {
  kind: GradCamSourceKind;
  hasFile: boolean;
  canGenerate: boolean;
  canAttachReplacement: boolean;
  requiresNewAnalysisWorkflow: boolean;
  headline: string;
  description: string;
  attachButtonLabel: string;
}

export type GradCamRecoveryKind = 'refresh_status' | 'retry_generate' | 'reattach_file';

export interface GradCamViewerStatus {
  phase: 'loading' | 'error' | 'idle' | 'ready';
  hasResult: boolean;
  displayedClassLabel: string | null;
  selectedClass: TargetClass;
  isClassMismatch: boolean;
  isAlphaMismatch: boolean;
  displayedAlpha: number | null;
  statusBannerTitle: string;
  statusBannerDetail: string | null;
  recoveryKind: GradCamRecoveryKind | null;
  recoveryLabel: string | null;
}

export const GRADCAM_MIN_ZOOM = 0.75;
export const GRADCAM_MAX_ZOOM = 2.5;
export const GRADCAM_ZOOM_STEP = 0.25;

export const GRADCAM_SCIENTIFIC_LIMITATION_SUMMARY =
  'Grad-CAM highlights coarse spatial regions associated with the selected output class gradient response. It is an exploratory visualization of model behavior — never pathology segmentation, anatomical measurement, or proof of disease.';

export const GRADCAM_ACTIVATION_LEGEND_EXPLANATION =
  'Heatmap intensity represents relative Grad-CAM activation within this visualization. It does not measure disease probability, model confidence, severity, or anatomical extent. Heatmap intensity should not be used for quantitative comparisons across different images or target classes.';

export const GRADCAM_TECHNICAL_DETAILS: readonly {
  label: string;
  value: string;
}[] = [
  {
    label: 'Target feature layer',
    value: 'model.features.norm5 (final DenseNet-121 feature block)',
  },
  {
    label: 'Feature grid resolution',
    value: 'Coarse 7×7 spatial activation map (ReLU-rectified before min-max normalization)',
  },
  {
    label: 'Overlay projection',
    value: 'Bilinear upsampling (INTER_LINEAR) to original input resolution with COLORMAP_JET alpha blend',
  },
  {
    label: 'Execution policy',
    value: 'Explicit single-class on-demand CPU pass via POST /api/v1/explain',
  },
] as const;

export const GRADCAM_INTERPRETATION_GUIDE: readonly {
  title: string;
  detail: string;
}[] = [
  {
    title: 'Spatial activation, not confirmed pathology',
    detail:
      'Highlighted areas show regions associated with the gradient response for the selected output class. They do not prove the model detected an abnormality or anatomical cause.',
  },
  {
    title: 'Approximate coarse localization',
    detail:
      'Grad-CAM produces low-resolution regional attribution overlays rather than fine anatomical segmentations or lesion boundaries.',
  },
  {
    title: 'Cannot confirm or rule out disease',
    detail:
      'A bright region never confirms pathology, and an unhighlighted region never excludes disease. Grad-CAM is for educational and research inspection only.',
  },
  {
    title: 'Susceptible to confounding cues',
    detail:
      'Early baseline checkpoints (baseline_epoch1) may attend to borders, medical devices, projection framing, or spurious background texture rather than lung findings.',
  },
] as const;

export function resolveDefaultGradCamClass(
  predictions: readonly LabelPrediction[]
): TargetClass {
  let bestClass: TargetClass | null = null;
  let bestScore = -Infinity;

  for (const pred of predictions) {
    if (
      (TARGET_CLASSES as readonly string[]).includes(pred.label) &&
      typeof pred.score === 'number' &&
      Number.isFinite(pred.score) &&
      pred.score > bestScore
    ) {
      bestScore = pred.score;
      bestClass = pred.label as TargetClass;
    }
  }

  return bestClass ?? 'Cardiomegaly';
}

export function getGradCamSourceState(params: {
  file: File | null;
  fromHistoryWithoutFile: boolean;
  hasOriginalPreview: boolean;
  isDicom: boolean;
  lockSourceToAnalyzedFile?: boolean;
}): GradCamSourceState {
  const {
    file,
    fromHistoryWithoutFile,
    hasOriginalPreview,
    isDicom,
    lockSourceToAnalyzedFile = false,
  } = params;

  if (fromHistoryWithoutFile || (!file && lockSourceToAnalyzedFile)) {
    return {
      kind: 'missing_history',
      hasFile: false,
      canGenerate: false,
      canAttachReplacement: false,
      requiresNewAnalysisWorkflow: true,
      headline: 'Original image unavailable',
      description:
        'Historical MongoDB records store classification scores and sanitized metadata only—never original radiographs, pixel arrays, cryptographic image hashes, or Grad-CAM overlays. Because a newly selected file cannot be verified as the original image, Grad-CAM cannot be generated for this historical record. To analyze another radiograph, start a separate new analysis workflow.',
      attachButtonLabel: 'Analyze Another Image',
    };
  }

  if (!file) {
    return {
      kind: 'missing_file',
      hasFile: false,
      canGenerate: false,
      canAttachReplacement: true,
      requiresNewAnalysisWorkflow: false,
      headline: 'Attach an eligible radiograph file to compute Grad-CAM',
      description:
        'Attach a valid PNG/JPEG (<= 30 MB) or single-frame frontal chest DICOM (CR/DX/RG, PA/AP, <= 50 MB) to generate spatial attribution on demand.',
      attachButtonLabel: 'Attach Radiograph File',
    };
  }

  if (isDicom || !hasOriginalPreview) {
    return {
      kind: 'dicom_attached',
      hasFile: true,
      canGenerate: true,
      canAttachReplacement: !lockSourceToAnalyzedFile,
      requiresNewAnalysisWorkflow: lockSourceToAnalyzedFile,
      headline: 'DICOM file attached in memory',
      description:
        'Browsers do not natively decode raw 16-bit DICOM pixel buffers for preview; clicking Generate Grad-CAM renders the server VOI-LUT composite on demand.',
      attachButtonLabel: lockSourceToAnalyzedFile
        ? 'Analyze Another Image'
        : 'Change Radiograph File',
    };
  }

  return {
    kind: 'raster_attached',
    hasFile: true,
    canGenerate: true,
    canAttachReplacement: !lockSourceToAnalyzedFile,
    requiresNewAnalysisWorkflow: lockSourceToAnalyzedFile,
    headline: 'Source radiograph preview ready',
    description:
      'Original image is available in memory. Select a target class and click Generate Grad-CAM to compute CPU spatial attribution on demand.',
    attachButtonLabel: lockSourceToAnalyzedFile
      ? 'Analyze Another Image'
      : 'Change Radiograph File',
  };
}

export function getAvailableGradCamViewModes(params: {
  hasOriginalPreview: boolean;
  hasOverlayResult: boolean;
}): GradCamViewMode[] {
  const { hasOriginalPreview, hasOverlayResult } = params;
  if (!hasOverlayResult) {
    return [];
  }
  const modes: GradCamViewMode[] = ['overlay', 'side_by_side'];
  if (hasOriginalPreview) {
    modes.push('compare');
  }
  return modes;
}

export function normalizeGradCamViewMode(
  currentMode: GradCamViewMode,
  availableModes: readonly GradCamViewMode[]
): GradCamViewMode {
  if (availableModes.length === 0) {
    return 'overlay';
  }
  return availableModes.includes(currentMode) ? currentMode : availableModes[0];
}

export function clampGradCamAlpha(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_EXPLAIN_ALPHA;
  return Math.min(MAX_EXPLAIN_ALPHA, Math.max(MIN_EXPLAIN_ALPHA, Number(value.toFixed(2))));
}

export function clampGradCamZoom(value: number): number {
  if (!Number.isFinite(value)) return 1;
  return Math.min(GRADCAM_MAX_ZOOM, Math.max(GRADCAM_MIN_ZOOM, Number(value.toFixed(2))));
}

export function canTriggerGradCamGeneration(params: {
  hasFile: boolean;
  modelReady: boolean;
  isLoading: boolean;
  fromHistoryWithoutFile?: boolean;
}): boolean {
  if (params.fromHistoryWithoutFile) {
    return false;
  }
  return params.hasFile && params.modelReady && !params.isLoading;
}

export function getGradCamErrorRecovery(error: ApiError | null): {
  kind: GradCamRecoveryKind;
  label: string;
} | null {
  if (!error) return null;
  if (error.errorCode === 'NETWORK_ERROR' || error.errorCode === 'MODEL_NOT_READY') {
    return {
      kind: 'refresh_status',
      label:
        error.errorCode === 'NETWORK_ERROR'
          ? 'Retry Connection'
          : 'Wait & Refresh Status',
    };
  }
  if (error.errorCode === 'SERVICE_BUSY' || error.errorCode === 'REQUEST_TIMEOUT') {
    return {
      kind: 'retry_generate',
      label: error.errorCode === 'SERVICE_BUSY' ? 'Retry Later' : 'Retry Request',
    };
  }
  return {
    kind: 'reattach_file',
    label: 'Reattach Original Image',
  };
}

export function getGradCamViewerStatus(params: {
  isLoading: boolean;
  error: ApiError | null;
  result: ExplainResponse | null;
  selectedClass: TargetClass;
  alpha: number;
}): GradCamViewerStatus {
  const { isLoading, error, result, selectedClass, alpha } = params;
  const recovery = getGradCamErrorRecovery(error);

  if (isLoading) {
    return {
      phase: 'loading',
      hasResult: Boolean(result),
      displayedClassLabel: null,
      selectedClass,
      isClassMismatch: false,
      isAlphaMismatch: false,
      displayedAlpha: null,
      statusBannerTitle: `Computing Grad-CAM for ${selectedClass}...`,
      statusBannerDetail:
        'Running single-class CPU forward/backward pass on model.features.norm5 without blocking UI responsiveness.',
      recoveryKind: null,
      recoveryLabel: null,
    };
  }

  if (error) {
    return {
      phase: 'error',
      hasResult: Boolean(result),
      displayedClassLabel: result ? result.target_class : null,
      selectedClass,
      isClassMismatch: Boolean(result) && result?.target_class !== selectedClass,
      isAlphaMismatch: false,
      displayedAlpha: result ? result.cam_statistics.alpha_blend_factor : null,
      statusBannerTitle: 'Grad-CAM request failed',
      statusBannerDetail: error.userFriendlyMessage,
      recoveryKind: recovery?.kind ?? null,
      recoveryLabel: recovery?.label ?? null,
    };
  }

  if (!result) {
    return {
      phase: 'idle',
      hasResult: false,
      displayedClassLabel: null,
      selectedClass,
      isClassMismatch: false,
      isAlphaMismatch: false,
      displayedAlpha: null,
      statusBannerTitle: `No Grad-CAM overlay generated for ${selectedClass} yet`,
      statusBannerDetail:
        'Heatmaps are computed only when explicitly requested to keep CPU usage responsive.',
      recoveryKind: null,
      recoveryLabel: null,
    };
  }

  const displayedClassLabel = result.target_class;
  const displayedAlpha = result.cam_statistics.alpha_blend_factor;
  const isClassMismatch = displayedClassLabel !== selectedClass;
  const isAlphaMismatch = Math.abs(displayedAlpha - alpha) > 0.005;

  if (isClassMismatch) {
    return {
      phase: 'ready',
      hasResult: true,
      displayedClassLabel,
      selectedClass,
      isClassMismatch: true,
      isAlphaMismatch,
      displayedAlpha,
      statusBannerTitle: `Showing ${displayedClassLabel} overlay · ${selectedClass} not generated yet`,
      statusBannerDetail: `The image below belongs to ${displayedClassLabel}. Click "Generate Grad-CAM for Selected Class" to compute spatial attribution for ${selectedClass}.`,
      recoveryKind: null,
      recoveryLabel: null,
    };
  }

  if (isAlphaMismatch) {
    return {
      phase: 'ready',
      hasResult: true,
      displayedClassLabel,
      selectedClass,
      isClassMismatch: false,
      isAlphaMismatch: true,
      displayedAlpha,
      statusBannerTitle: `Displaying ${displayedClassLabel} overlay (alpha ${displayedAlpha.toFixed(2)})`,
      statusBannerDetail: `Alpha slider is set to ${alpha.toFixed(2)}. Click "Generate Grad-CAM for Selected Class" to apply the new blend intensity.`,
      recoveryKind: null,
      recoveryLabel: null,
    };
  }

  return {
    phase: 'ready',
    hasResult: true,
    displayedClassLabel,
    selectedClass,
    isClassMismatch: false,
    isAlphaMismatch: false,
    displayedAlpha,
    statusBannerTitle: `Grad-CAM overlay generated for ${displayedClassLabel}`,
    statusBannerDetail: null,
    recoveryKind: null,
    recoveryLabel: null,
  };
}
