import type { BackendErrorResponse } from '../types/api';

export class ApiError extends Error {
  readonly statusCode: number;
  readonly errorCode: string;
  readonly details: Record<string, unknown>;
  readonly timestampUtc: string;
  readonly userFriendlyMessage: string;

  constructor(params: {
    message: string;
    statusCode: number;
    errorCode: string;
    details?: Record<string, unknown>;
    timestampUtc?: string;
  }) {
    super(params.message);
    this.name = 'ApiError';
    this.statusCode = params.statusCode;
    this.errorCode = params.errorCode;
    this.details = params.details ?? {};
    this.timestampUtc = params.timestampUtc ?? new Date().toISOString();
    this.userFriendlyMessage = mapBackendErrorToMessage(
      params.errorCode,
      params.statusCode,
      params.message
    );
  }
}

const ERROR_CODE_MAP: Record<string, string> = {
  SCREENING_INDETERMINATE:
    'This image passed technical decoding, but its anatomical domain could not be verified as a frontal chest radiograph (INDETERMINATE). Standard PNG/JPEG files without DICOM chest metadata are rejected fail-closed by Phase 7 safety screening.',
  UNSUPPORTED_PROJECTION:
    'Unsupported radiographic projection. MedVision AI is trained strictly on frontal (PA or AP) chest radiographs; lateral projections (LATERAL, LAT, LL, RL) are rejected.',
  INCOMPATIBLE_MODALITY:
    'Incompatible imaging modality detected. MedVision AI strictly supports planar chest radiographs (CR/DX/RG), not CT, MRI, or ultrasound scans.',
  INCOMPATIBLE_ANATOMY:
    'Incompatible anatomical region detected. MedVision AI is scoped exclusively to chest radiographs.',
  DEGENERATE_IMAGE:
    'Image failed signal-integrity checks (flat, constant, or degenerate pixel intensity distribution).',
  DECOMPRESSION_BOMB_RISK:
    'Image pixel dimensions exceed the safety threshold (17,000,000 pixels max) and were blocked to protect system memory.',
  DIMENSIONS_EXCEEDED:
    'Image width or height exceeds the maximum permitted 4096x4096 bound.',
  DIMENSIONS_TOO_SMALL:
    'Image width or height is below the minimum 64x64 pixel requirement.',
  ASPECT_RATIO_INVALID:
    'Image aspect ratio lies outside the supported 0.33 to 3.0 range.',
  IMAGE_TRUNCATED:
    'Image file appears truncated or incomplete during bitstream decoding.',
  IMAGE_DECODE_ERROR:
    'Unable to decode image bitstream safely; the file may be corrupted.',
  FILE_TOO_LARGE:
    'File exceeds the configured upload size ceiling (30 MB for PNG/JPEG or 50 MB for DICOM).',
  FILE_EMPTY: 'The uploaded file is empty (0 bytes). Please choose a valid image file.',
  FILE_SIGNATURE_MISMATCH:
    'File extension conflicts with the detected binary file signature and was rejected.',
  MIME_SPOOFING_DETECTED:
    'Reported MIME type conflicts with the verified binary file signature.',
  UNSUPPORTED_FORMAT:
    'Unsupported file format detected from binary file signature. Accepted upload types are single-frame DICOM (.dcm/.dicom), PNG, or JPEG.',
  UNSUPPORTED_MIME:
    'Uploaded file content does not match an allowed radiograph image format.',
  UNSUPPORTED_IMAGE_MODE:
    'Image pixel mode could not be normalized to RGB safely.',
  DICOM_PARSE_ERROR:
    'Uploaded DICOM file could not be parsed or lacks recognizable DICOM dataset elements.',
  DICOM_UNSUPPORTED_SYNTAX:
    'DICOM transfer syntax is unsupported by the currently installed Python/Pillow CPU decoders (for example JPEG Lossless, JPEG-LS, HTJ2K, or video syntaxes).',
  DICOM_UNSUPPORTED_PHOTOMETRIC:
    'Unsupported DICOM photometric interpretation (supported: MONOCHROME1, MONOCHROME2, RGB).',
  DICOM_MISSING_PIXEL_DATA:
    'DICOM file is missing required PixelData pixel intensities.',
  DICOM_MULTIFRAME_REJECTED:
    'Multi-frame cine or volumetric DICOM files are unsupported; upload a single-frame 2D chest radiograph.',
  DICOM_MULTIFRAME_UNSUPPORTED:
    'Multi-frame cine or volumetric DICOM files are unsupported; upload a single-frame 2D chest radiograph.',
  SERVICE_BUSY:
    'The CPU analysis service is currently processing the maximum concurrent workload. Please retry in a few seconds.',
  MODEL_NOT_READY:
    'The DenseNet-121 inference engine is still initializing or unavailable. Wait for Ready status before submitting.',
  DATABASE_UNAVAILABLE:
    'MongoDB persistence is currently unavailable. Completed analyses cannot be saved right now.',
  DATABASE_PERSISTENCE_ERROR:
    'Analysis completed but MongoDB persistence failed; check database connectivity.',
  DATABASE_QUERY_ERROR:
    'Could not retrieve analysis history from MongoDB at this time.',
  CORRUPT_HISTORY_RECORD:
    'The requested stored history record failed schema integrity checks and cannot be displayed.',
  INVALID_TARGET_CLASS:
    'Select one of the four supported classes: Cardiomegaly, Effusion, Pneumonia, or Pneumothorax.',
  INVALID_EXPLAIN_PARAMETER:
    'Grad-CAM blend intensity (alpha) must be a finite number between 0.05 and 0.95.',
  INVALID_ANALYSIS_ID:
    'Invalid analysis identifier format (expected 8–64 alphanumeric, hyphen, or underscore characters).',
  ANALYSIS_NOT_FOUND:
    'The requested analysis record was not found in MongoDB.',
  RESULT_EXPIRED_OR_NOT_FOUND:
    'Temporary unsaved analysis result expired or was not found. Please re-run the analysis before saving.',
  INVALID_SAVE_TOKEN:
    'Save verification failed for this temporary result. Re-run the analysis and try saving again.',
  AUTHENTICATION_REQUIRED:
    'Authentication is required or your session expired. Please sign in and retry.',
  FORBIDDEN_ACCESS:
    'Access denied. You do not have permission to view or modify this resource.',
  CONFLICT_ERROR:
    'An account with this username or email is already registered.',
  RATE_LIMIT_EXCEEDED:
    'Too many requests were sent in a short window. Wait briefly before retrying.',
  INVALID_REQUEST:
    'Request validation failed. Check the selected file, form parameters, or query limits.',
  NETWORK_ERROR:
    'Unable to reach the MedVision AI backend at its configured local URL. Ensure FastAPI/Uvicorn is running.',
  TIMEOUT_ERROR:
    'The request timed out waiting for the CPU backend to respond.',
  CANCELLED_ERROR:
    'Request cancelled on the client.',
  INVALID_RESPONSE:
    'Received an unexpected non-JSON or malformed response from the backend.',
};

export function mapBackendErrorToMessage(
  errorCode: string,
  statusCode: number,
  fallbackMessage?: string
): string {
  const mapped = ERROR_CODE_MAP[errorCode];
  if (mapped) {
    return mapped;
  }
  if (statusCode === 413) {
    return ERROR_CODE_MAP.FILE_TOO_LARGE;
  }
  if (statusCode === 415) {
    return ERROR_CODE_MAP.UNSUPPORTED_FORMAT;
  }
  if (statusCode === 503) {
    return 'Backend service dependency is temporarily unavailable or busy. Please retry shortly.';
  }
  if (statusCode >= 500) {
    return 'An internal server error occurred while processing the request.';
  }
  if (fallbackMessage && !fallbackMessage.includes('Traceback')) {
    return fallbackMessage;
  }
  return 'Request could not be completed.';
}

export function isBackendErrorPayload(value: unknown): value is BackendErrorResponse {
  if (!value || typeof value !== 'object') {
    return false;
  }
  const obj = value as Record<string, unknown>;
  return (
    obj.status === 'error' &&
    typeof obj.error_code === 'string' &&
    typeof obj.message === 'string'
  );
}
