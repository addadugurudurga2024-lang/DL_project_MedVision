import { DEFAULT_EXPLAIN_ALPHA, MAX_EXPLAIN_ALPHA, MIN_EXPLAIN_ALPHA, TARGET_CLASSES } from '../constants/config';
import type { ExplainResponse, TargetClass } from '../types/api';
import { ApiError } from '../utils/errorMapper';
import { apiRequest } from './apiClient';

export function validateExplainInputs(targetClass: string, alpha: number): {
  targetClass: TargetClass;
  alpha: number;
} {
  const matched = TARGET_CLASSES.find((c) => c.toLowerCase() === targetClass.trim().toLowerCase());
  if (!matched) {
    throw new ApiError({
      message: `Invalid target class "${targetClass}".`,
      statusCode: 400,
      errorCode: 'INVALID_TARGET_CLASS',
    });
  }
  if (!Number.isFinite(alpha) || alpha < MIN_EXPLAIN_ALPHA || alpha > MAX_EXPLAIN_ALPHA) {
    throw new ApiError({
      message: `Alpha must be between ${MIN_EXPLAIN_ALPHA} and ${MAX_EXPLAIN_ALPHA}.`,
      statusCode: 400,
      errorCode: 'INVALID_EXPLAIN_PARAMETER',
    });
  }
  return { targetClass: matched, alpha };
}

export async function requestGradCamExplanation(
  params: {
    file: File;
    targetClass: string;
    alpha?: number;
  },
  signal?: AbortSignal
) {
  const validated = validateExplainInputs(
    params.targetClass,
    params.alpha ?? DEFAULT_EXPLAIN_ALPHA
  );

  const formData = new FormData();
  formData.append('file', params.file, params.file.name);
  formData.append('target_class', validated.targetClass);
  formData.append('alpha', validated.alpha.toFixed(2));

  return apiRequest<ExplainResponse>('/api/v1/explain', {
    method: 'POST',
    body: formData,
    timeoutMs: 90_000,
    signal,
  });
}
