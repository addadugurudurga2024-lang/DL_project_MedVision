import { apiRequest } from './apiClient';
import type { HealthResponse, ReadinessResponse, RootResponse } from '../types/api';

export async function fetchRootInfo(signal?: AbortSignal) {
  return apiRequest<RootResponse>('/', { timeoutMs: 8000, signal });
}

export async function fetchHealth(signal?: AbortSignal) {
  return apiRequest<HealthResponse>('/health', { timeoutMs: 8000, signal });
}

export async function fetchReadinessRaw(signal?: AbortSignal): Promise<{
  ok: boolean;
  statusCode: number;
  data: ReadinessResponse | null;
  latencyMs: number;
}> {
  try {
    const res = await apiRequest<ReadinessResponse>('/health/ready', {
      timeoutMs: 10_000,
      signal,
    });
    return { ok: true, statusCode: res.status, data: res.data, latencyMs: res.latencyMs };
  } catch (err) {
    if (err && typeof err === 'object' && 'statusCode' in err && 'details' in err) {
      const apiErr = err as { statusCode: number; details: Record<string, unknown> };
      if (apiErr.statusCode === 503 && apiErr.details && 'model_ready' in apiErr.details) {
        return {
          ok: false,
          statusCode: 503,
          data: apiErr.details as unknown as ReadinessResponse,
          latencyMs: 0,
        };
      }
    }
    throw err;
  }
}
