import type { ValidateUploadResponse, ValidationSummary } from '../types/api';

export type StepOutcomeState =
  | 'passed'
  | 'rejected'
  | 'indeterminate'
  | 'unavailable'
  | 'not_evaluated';

export interface ValidationStepDiagnostic {
  key: 'FILE_VALIDATION' | 'IMAGE_DECODING' | 'CONTENT_SCREENING' | 'INFERENCE_ELIGIBILITY';
  tierLabel: string;
  title: string;
  description: string;
  state: StepOutcomeState;
  statusLabel:
    | 'Passed'
    | 'Rejected'
    | 'Unverified'
    | 'Indeterminate'
    | 'Unavailable'
    | 'Not evaluated';
  detailText?: string;
}

export type WorkspaceEligibilityPhase =
  | 'empty'
  | 'checking'
  | 'eligible'
  | 'experimental_raster'
  | 'indeterminate'
  | 'rejected'
  | 'unavailable';

export function getStatusLabel(state: StepOutcomeState): ValidationStepDiagnostic['statusLabel'] {
  switch (state) {
    case 'passed':
      return 'Passed';
    case 'rejected':
      return 'Rejected';
    case 'indeterminate':
      return 'Indeterminate';
    case 'unavailable':
      return 'Unavailable';
    default:
      return 'Not evaluated';
  }
}

export function deriveWorkspaceEligibilityPhase(params: {
  hasFile: boolean;
  isValidating: boolean;
  validationResult: ValidateUploadResponse | null;
  validationErrorCode?: string | null;
  apiReachable: boolean;
}): WorkspaceEligibilityPhase {
  if (!params.hasFile) {
    return 'empty';
  }
  if (params.isValidating) {
    return 'checking';
  }
  if (params.validationErrorCode) {
    if (
      params.validationErrorCode === 'FILE_TOO_LARGE' ||
      params.validationErrorCode === 'FILE_EMPTY' ||
      params.validationErrorCode.startsWith('UNSUPPORTED_') ||
      params.validationErrorCode.startsWith('DICOM_')
    ) {
      return 'rejected';
    }
    return 'unavailable';
  }
  if (!params.validationResult) {
    return params.apiReachable ? 'checking' : 'unavailable';
  }
  if (params.validationResult.eligibility_status === 'ELIGIBLE') {
    return 'eligible';
  }
  if (
    params.validationResult.eligibility_status === 'EXPERIMENTAL_RASTER' &&
    params.validationResult.inference_available
  ) {
    return 'experimental_raster';
  }
  if (
    params.validationResult.eligibility_status === 'INDETERMINATE' ||
    params.validationResult.error_code === 'SCREENING_INDETERMINATE' ||
    params.validationResult.validation_summary.screening_decision === 'INDETERMINATE'
  ) {
    return 'indeterminate';
  }
  return 'rejected';
}

export function isAnalyzeActionEnabled(params: {
  hasFile: boolean;
  modelReady: boolean;
  isValidating: boolean;
  isSubmitting: boolean;
  validationResult: ValidateUploadResponse | null;
  validationErrorCode?: string | null;
}): boolean {
  if (!params.hasFile || !params.modelReady || params.isValidating || params.isSubmitting) {
    return false;
  }
  if (params.validationErrorCode || !params.validationResult) {
    return false;
  }
  return Boolean(
    params.validationResult.inference_available &&
      (params.validationResult.validation_summary.is_inference_eligible ||
        params.validationResult.eligibility_status === 'EXPERIMENTAL_RASTER')
  );
}

export interface AnalyzeButtonPresentation {
  label: string;
  explanation: string;
  enabled: boolean;
}

export function getAnalyzeButtonState(params: {
  hasFile: boolean;
  eligibilityPhase: WorkspaceEligibilityPhase;
  apiReachable: boolean;
  modelReady: boolean;
  lifecycle: string;
  isValidating: boolean;
  isSubmitting: boolean;
  hasResult?: boolean;
  hasAnalyzeError?: boolean;
  validationResult: ValidateUploadResponse | null;
  validationErrorCode?: string | null;
}): AnalyzeButtonPresentation {
  const enabled = isAnalyzeActionEnabled({
    hasFile: params.hasFile,
    modelReady: params.modelReady,
    isValidating: params.isValidating,
    isSubmitting: params.isSubmitting,
    validationResult: params.validationResult,
    validationErrorCode: params.validationErrorCode,
  });

  if (params.isSubmitting) {
    return {
      label: 'Analyzing',
      explanation: 'Executing backend technical verification, Phase 2 normalization, and DenseNet-121 CPU inference...',
      enabled: false,
    };
  }
  if (!params.hasFile) {
    return {
      label: 'Select Image',
      explanation: 'Upload a chest X-ray (PNG, JPEG, or DICOM) to begin analysis.',
      enabled: false,
    };
  }
  if (params.isValidating || params.eligibilityPhase === 'checking') {
    return {
      label: 'Validating Image',
      explanation: 'Checking file signature, image decoding, and Phase 7 validation rules...',
      enabled: false,
    };
  }
  if (!params.apiReachable) {
    return {
      label: 'Backend Offline',
      explanation: 'Cannot reach the local FastAPI backend. Ensure FastAPI is running on 127.0.0.1:8000.',
      enabled: false,
    };
  }
  if (params.eligibilityPhase === 'unavailable') {
    return {
      label: 'Backend Offline',
      explanation: 'Backend validation check did not complete; retry connection before running analysis.',
      enabled: false,
    };
  }
  if (params.eligibilityPhase === 'rejected' || params.eligibilityPhase === 'indeterminate') {
    return {
      label: 'Inference Unavailable',
      explanation:
        params.eligibilityPhase === 'indeterminate'
          ? 'DICOM scan lacks required frontal chest (CR/DX/RG, CHEST, PA/AP) metadata; DICOM eligibility remains fail-closed.'
          : 'This file failed technical or DICOM policy validation. Replace the image to continue.',
      enabled: false,
    };
  }
  if (!params.modelReady) {
    return {
      label: params.lifecycle === 'warming_up' ? 'Model Warming Up' : 'Backend Offline',
      explanation:
        params.lifecycle === 'warming_up'
          ? 'Waiting for DenseNet-121 CPU model initialization to complete...'
          : 'DenseNet-121 inference model is currently not ready.',
      enabled: false,
    };
  }
  if (params.hasResult) {
    return {
      label: 'Analysis Complete',
      explanation: 'Results displayed below. You can optionally run Grad-CAM or explicitly Save to History.',
      enabled: false,
    };
  }
  if (params.hasAnalyzeError) {
    return {
      label: 'Retry Analysis',
      explanation: 'Previous analysis request did not complete. Click Retry Analysis to run again.',
      enabled,
    };
  }
  if (params.eligibilityPhase === 'experimental_raster') {
    return {
      label: 'Run AI Analysis',
      explanation:
        'Experimental raster inference is enabled. Technical validation does not confirm that an image is a chest X-ray.',
      enabled,
    };
  }
  return {
    label: 'Run AI Analysis',
    explanation: 'Eligible frontal chest DICOM verified. Results remain unsaved until you click Save to History.',
    enabled,
  };
}

export function getCompactPhase7Summary(params: {
  eligibilityPhase: WorkspaceEligibilityPhase;
  validationSummary?: ValidationSummary | null;
  errorCode?: string | null;
}): {
  overallLabel: string;
  overallTone: 'cyan' | 'green' | 'amber' | 'red' | 'neutral';
  eligibilityLabel: string;
  shortText: string;
} {
  const { eligibilityPhase, validationSummary, errorCode } = params;
  const fmt = validationSummary?.detected_format?.toUpperCase();
  const dims = validationSummary?.image_dimensions
    ? `${validationSummary.image_dimensions.width}x${validationSummary.image_dimensions.height}`
    : null;

  if (eligibilityPhase === 'checking') {
    return {
      overallLabel: 'Validating...',
      overallTone: 'cyan',
      eligibilityLabel: 'Pending',
      shortText: 'Running backend Phase 7 technical validation and screening checks.',
    };
  }
  if (eligibilityPhase === 'eligible') {
    return {
      overallLabel: 'Passed',
      overallTone: 'green',
      eligibilityLabel: 'DICOM Eligible',
      shortText: `${[fmt, dims].filter(Boolean).join(' ') || 'DICOM'} passed technical validation and frontal chest DICOM tags.`,
    };
  }
  if (eligibilityPhase === 'experimental_raster') {
    return {
      overallLabel: 'Tech Valid',
      overallTone: 'cyan',
      eligibilityLabel: 'Semantic Unverified',
      shortText: `Raster image (${[fmt, dims].filter(Boolean).join(' ') || 'PNG/JPEG'}) passed technical validation; semantic chest-X-ray eligibility is UNVERIFIED.`,
    };
  }
  if (eligibilityPhase === 'indeterminate') {
    return {
      overallLabel: 'Indeterminate',
      overallTone: 'amber',
      eligibilityLabel: 'Blocked (DICOM)',
      shortText: `${[fmt, dims].filter(Boolean).join(' ') || 'DICOM'} lacks required frontal chest (PA/AP CR/DX/RG) tags.`,
    };
  }
  if (eligibilityPhase === 'rejected') {
    return {
      overallLabel: 'Rejected',
      overallTone: 'red',
      eligibilityLabel: 'Blocked',
      shortText: errorCode
        ? `Validation failed (${errorCode}). Expand breakdown for details.`
        : 'Input rejected by Phase 7 validation.',
    };
  }
  return {
    overallLabel: 'Unavailable',
    overallTone: 'neutral',
    eligibilityLabel: 'Not evaluated',
    shortText: 'Backend validation status unavailable.',
  };
}

/**
 * Derive truthful per-stage states strictly from authoritative backend responses.
 * Never fabricates prior 'passed' stages or semantic ACCEPT on PNG/JPEG rasters.
 */
export function evaluateValidationSteps(params: {
  validationSummary?: ValidationSummary | null;
  errorCode?: string | null;
  isChecking?: boolean;
  backendUnavailable?: boolean;
  experimentalRasterAllowed?: boolean;
}): ValidationStepDiagnostic[] {
  const {
    validationSummary,
    errorCode,
    isChecking = false,
    backendUnavailable = false,
    experimentalRasterAllowed = false,
  } = params;

  const baseSteps: Array<Omit<ValidationStepDiagnostic, 'state' | 'statusLabel'>> = [
    {
      key: 'FILE_VALIDATION',
      tierLabel: 'Tier 1',
      title: 'Technical File Validation',
      description:
        'Checks non-zero size limits (<=30 MB raster, <=50 MB DICOM), magic signature, extension alignment, and MIME consistency.',
    },
    {
      key: 'IMAGE_DECODING',
      tierLabel: 'Tier 2 / 3',
      title: 'Image Decoding & Sanitization',
      description:
        'Decodes bitstream cleanly within 64x64–4096x4096 bounds; strips selected standard & private DICOM tags (burned-in pixel PHI is not removed).',
    },
    {
      key: 'CONTENT_SCREENING',
      tierLabel: 'Tier 4',
      title: 'Semantic Chest-X-Ray Screening',
      description:
        'Uses DICOM Modality (CR/DX/RG), BodyPart (CHEST), and ViewPosition (PA/AP); ordinary PNG/JPEG rasters lack semantic verification.',
    },
    {
      key: 'INFERENCE_ELIGIBILITY',
      tierLabel: 'Policy',
      title: 'Research Inference Gate',
      description:
        'Permits eligible frontal DICOMs and technically valid PNG/JPEG research inputs while blocking corrupt, flat, or rejected scans.',
    },
  ];

  const make = (
    states: [StepOutcomeState, StepOutcomeState, StepOutcomeState, StepOutcomeState],
    details?: Partial<Record<ValidationStepDiagnostic['key'], string>>,
    customLabels?: Partial<Record<ValidationStepDiagnostic['key'], ValidationStepDiagnostic['statusLabel']>>
  ): ValidationStepDiagnostic[] =>
    baseSteps.map((step, i) => ({
      ...step,
      state: states[i],
      statusLabel: customLabels?.[step.key] ?? getStatusLabel(states[i]),
      detailText: details?.[step.key],
    }));

  if (backendUnavailable || errorCode === 'NETWORK_ERROR' || errorCode === 'TIMEOUT_ERROR') {
    return make(['unavailable', 'unavailable', 'unavailable', 'unavailable'], {
      INFERENCE_ELIGIBILITY: 'Backend validation check did not complete.',
    });
  }

  if (isChecking || (!validationSummary && !errorCode)) {
    return make(['not_evaluated', 'not_evaluated', 'not_evaluated', 'not_evaluated']);
  }

  if (validationSummary?.is_inference_eligible) {
    const dims = validationSummary.image_dimensions
      ? `${validationSummary.image_dimensions.width}x${validationSummary.image_dimensions.height} ${validationSummary.image_mode ?? 'RGB'}`
      : undefined;
    const mod = String(validationSummary.sanitized_metadata?.modality ?? '').trim();
    const bp = String(validationSummary.sanitized_metadata?.body_part_examined ?? '').trim();
    const vp = String(validationSummary.sanitized_metadata?.view_position ?? '').trim();
    const screenTags = [mod, bp, vp].filter(Boolean).join(' · ');

    return make(['passed', 'passed', 'passed', 'passed'], {
      FILE_VALIDATION: validationSummary.detected_format
        ? `Detected ${validationSummary.detected_format.toUpperCase()}`
        : undefined,
      IMAGE_DECODING: dims ? `Decoded ${dims}` : undefined,
      CONTENT_SCREENING: screenTags ? `DICOM tags consistent (${screenTags})` : 'ScreeningDecision.ACCEPT',
      INFERENCE_ELIGIBILITY: 'Eligible for DenseNet-121 inference',
    });
  }

  const isRaster =
    validationSummary?.detected_format === 'png' || validationSummary?.detected_format === 'jpeg';
  if (
    experimentalRasterAllowed &&
    isRaster &&
    validationSummary?.is_valid &&
    validationSummary?.screening_decision === 'INDETERMINATE' &&
    !errorCode
  ) {
    const dims = validationSummary.image_dimensions
      ? `Decoded ${validationSummary.image_dimensions.width}x${validationSummary.image_dimensions.height} ${validationSummary.image_mode ?? 'RGB'}`
      : 'Decoded cleanly';
    return make(
      ['passed', 'passed', 'indeterminate', 'passed'],
      {
        FILE_VALIDATION: `Detected ${validationSummary.detected_format?.toUpperCase()}`,
        IMAGE_DECODING: dims,
        CONTENT_SCREENING: 'Semantic eligibility UNVERIFIED (no chest-X-ray OOD classifier)',
        INFERENCE_ELIGIBILITY: 'Experimental raster research inference permitted',
      },
      { CONTENT_SCREENING: 'Unverified' }
    );
  }

  const stage = (validationSummary?.validation_stage || '').toUpperCase();
  const decision = (validationSummary?.screening_decision || '').toUpperCase();

  if (
    errorCode === 'FILE_TOO_LARGE' ||
    errorCode === 'FILE_EMPTY' ||
    errorCode === 'FILE_SIGNATURE_MISMATCH' ||
    errorCode === 'MIME_SPOOFING_DETECTED' ||
    errorCode?.startsWith('UNSUPPORTED_FORMAT') ||
    errorCode?.startsWith('UNSUPPORTED_MIME') ||
    stage === 'FILE_VALIDATION'
  ) {
    return make(['rejected', 'not_evaluated', 'not_evaluated', 'rejected'], {
      FILE_VALIDATION: errorCode ?? 'File-level check rejected',
      INFERENCE_ELIGIBILITY: 'Inference blocked',
    });
  }

  if (
    errorCode?.startsWith('DICOM_') ||
    errorCode === 'UNSUPPORTED_IMAGE_MODE' ||
    errorCode === 'IMAGE_DECODE_ERROR' ||
    errorCode === 'IMAGE_TRUNCATED' ||
    errorCode === 'DECOMPRESSION_BOMB_RISK' ||
    errorCode === 'DIMENSIONS_EXCEEDED' ||
    errorCode === 'DIMENSIONS_TOO_SMALL' ||
    errorCode === 'ASPECT_RATIO_INVALID' ||
    errorCode === 'NUMERICAL_INTEGRITY_ERROR' ||
    stage === 'IMAGE_DECODING' ||
    stage === 'DICOM_VALIDATION'
  ) {
    return make(['passed', 'rejected', 'not_evaluated', 'rejected'], {
      INFERENCE_ELIGIBILITY: 'Inference blocked',
    });
  }

  if (
    errorCode === 'DEGENERATE_IMAGE' ||
    errorCode === 'UNSUPPORTED_PROJECTION' ||
    errorCode === 'INCOMPATIBLE_MODALITY' ||
    errorCode === 'INCOMPATIBLE_ANATOMY' ||
    errorCode === 'SCREENING_REJECTED' ||
    decision === 'REJECT'
  ) {
    return make(['passed', 'passed', 'rejected', 'rejected'], {
      CONTENT_SCREENING: errorCode ?? 'ScreeningDecision.REJECT',
      INFERENCE_ELIGIBILITY: 'Inference blocked',
    });
  }

  if (errorCode === 'SCREENING_INDETERMINATE' || decision === 'INDETERMINATE') {
    return make(['passed', 'passed', 'indeterminate', 'rejected'], {
      CONTENT_SCREENING: 'Incomplete DICOM chest/projection metadata',
      INFERENCE_ELIGIBILITY: 'DICOM screening requires CR/DX/RG + CHEST + PA/AP',
    });
  }

  return make(['not_evaluated', 'not_evaluated', 'not_evaluated', 'unavailable'], {
    INFERENCE_ELIGIBILITY: errorCode ? `Outcome unconfirmed (${errorCode})` : 'Validation unavailable',
  });
}
