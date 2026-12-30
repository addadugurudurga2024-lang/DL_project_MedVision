import { apiRequest } from './apiClient';
import type { ModelInfoResponse } from '../types/api';

export async function fetchModelInfo(signal?: AbortSignal) {
  return apiRequest<ModelInfoResponse>('/api/v1/model/info', {
    timeoutMs: 10_000,
    signal,
  });
}
