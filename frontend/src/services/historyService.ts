import { DEFAULT_HISTORY_LIMIT } from '../constants/config';
import type {
  DeleteHistoryResponse,
  HistoryItem,
  HistoryListResponse,
  SaveHistoryRequest,
  SaveHistoryResponse,
} from '../types/api';
import { apiRequest } from './apiClient';

export async function saveAnalysisToHistory(
  payload: SaveHistoryRequest,
  signal?: AbortSignal
) {
  return apiRequest<SaveHistoryResponse>('/api/v1/history/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    timeoutMs: 15_000,
    signal,
  });
}

export async function fetchHistoryList(
  params: { limit?: number; offset?: number } = {},
  signal?: AbortSignal
) {
  const limit = Math.min(100, Math.max(1, params.limit ?? DEFAULT_HISTORY_LIMIT));
  const offset = Math.max(0, params.offset ?? 0);
  return apiRequest<HistoryListResponse>(`/api/v1/history?limit=${limit}&offset=${offset}`, {
    timeoutMs: 12_000,
    signal,
  });
}

export async function fetchHistoryRecord(analysisId: string, signal?: AbortSignal) {
  return apiRequest<HistoryItem>(`/api/v1/history/${encodeURIComponent(analysisId)}`, {
    timeoutMs: 12_000,
    signal,
  });
}

export async function deleteHistoryRecord(analysisId: string, signal?: AbortSignal) {
  return apiRequest<DeleteHistoryResponse>(
    `/api/v1/history/${encodeURIComponent(analysisId)}`,
    {
      method: 'DELETE',
      timeoutMs: 12_000,
      signal,
    }
  );
}
