import { apiRequest } from './apiClient';
import type { AnalysisResponse, ValidateUploadResponse } from '../types/api';

export async function validateUpload(file: File, signal?: AbortSignal) {
  const formData = new FormData();
  formData.append('file', file, file.name);
  return apiRequest<ValidateUploadResponse>('/api/v1/validate', {
    method: 'POST',
    body: formData,
    timeoutMs: 30_000,
    signal,
  });
}

export async function submitAnalysis(file: File, signal?: AbortSignal) {
  const formData = new FormData();
  formData.append('file', file, file.name);
  return apiRequest<AnalysisResponse>('/api/v1/analyze', {
    method: 'POST',
    body: formData,
    timeoutMs: 90_000, // Accommodate 50 MB upload + CPU inference safely
    signal,
  });
}
