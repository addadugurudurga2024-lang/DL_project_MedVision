import { API_BASE_URL } from '../constants/config';
import { ApiError, isBackendErrorPayload } from '../utils/errorMapper';

export const AUTH_TOKEN_SESSION_KEY = 'medvision.auth.token.v1';

export function getStoredAuthToken(): string | null {
  try {
    if (typeof window === 'undefined') return null;
    const raw = window.sessionStorage.getItem(AUTH_TOKEN_SESSION_KEY);
    return raw && raw.trim().length > 0 ? raw.trim() : null;
  } catch {
    return null;
  }
}

export function setStoredAuthToken(token: string | null): void {
  try {
    if (typeof window === 'undefined') return;
    if (token && token.trim().length > 0) {
      window.sessionStorage.setItem(AUTH_TOKEN_SESSION_KEY, token.trim());
    } else {
      window.sessionStorage.removeItem(AUTH_TOKEN_SESSION_KEY);
    }
  } catch {
    // Ignore storage access restrictions
  }
}

export interface RequestOptions {
  method?: 'GET' | 'POST' | 'DELETE';
  timeoutMs?: number;
  signal?: AbortSignal;
  body?: FormData | string;
  headers?: Record<string, string>;
}

export async function apiRequest<T>(
  path: string,
  options: RequestOptions = {}
): Promise<{ data: T; latencyMs: number; status: number }> {
  const { method = 'GET', timeoutMs = 20_000, signal, body, headers = {} } = options;
  const url = path.startsWith('http') ? path : `${API_BASE_URL}${path}`;

  const controller = new AbortController();
  const timeoutHandle = window.setTimeout(() => controller.abort('timeout'), timeoutMs);

  const onExternalAbort = () => controller.abort('cancelled');
  if (signal) {
    if (signal.aborted) {
      window.clearTimeout(timeoutHandle);
      throw new ApiError({
        message: 'Request cancelled before dispatch.',
        statusCode: 0,
        errorCode: 'CANCELLED_ERROR',
      });
    }
    signal.addEventListener('abort', onExternalAbort, { once: true });
  }

  const requestHeaders: Record<string, string> = { ...headers };
  const token = getStoredAuthToken();
  if (token && !requestHeaders.Authorization && !requestHeaders.authorization) {
    requestHeaders.Authorization = `Bearer ${token}`;
  }

  const startedAt = performance.now();
  try {
    const response = await fetch(url, {
      method,
      body,
      headers: requestHeaders,
      signal: controller.signal,
    });
    const latencyMs = Math.round(performance.now() - startedAt);

    let parsed: unknown = null;
    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      try {
        parsed = await response.json();
      } catch {
        throw new ApiError({
          message: 'Backend returned malformed JSON payload.',
          statusCode: response.status,
          errorCode: 'INVALID_RESPONSE',
        });
      }
    } else {
      const text = await response.text();
      if (!response.ok) {
        throw new ApiError({
          message: `HTTP ${response.status}`,
          statusCode: response.status,
          errorCode: `HTTP_${response.status}`,
        });
      }
      parsed = text;
    }

    if (!response.ok) {
      if (response.status === 401 && typeof window !== 'undefined') {
        window.dispatchEvent(new CustomEvent('medvision:auth-expired'));
      }
      if (isBackendErrorPayload(parsed)) {
        throw new ApiError({
          message: parsed.message,
          statusCode: response.status,
          errorCode: parsed.error_code,
          details: parsed.details,
          timestampUtc: parsed.timestamp_utc,
        });
      }

      // FastAPI /health/ready returns ReadinessResponse (status: 'not_ready') on 503
      if (parsed && typeof parsed === 'object') {
        const obj = parsed as Record<string, unknown>;
        if (obj.status === 'not_ready') {
          throw new ApiError({
            message: 'Backend service dependencies are not ready.',
            statusCode: response.status,
            errorCode: 'MODEL_NOT_READY',
            details: obj,
          });
        }
      }

      throw new ApiError({
        message: `Backend returned HTTP ${response.status}.`,
        statusCode: response.status,
        errorCode: `HTTP_${response.status}`,
      });
    }

    return { data: parsed as T, latencyMs, status: response.status };
  } catch (err) {
    if (err instanceof ApiError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      if (signal?.aborted) {
        throw new ApiError({
          message: 'Request cancelled by user.',
          statusCode: 0,
          errorCode: 'CANCELLED_ERROR',
        });
      }
      throw new ApiError({
        message: `Request exceeded ${Math.round(timeoutMs / 1000)}s timeout.`,
        statusCode: 0,
        errorCode: 'TIMEOUT_ERROR',
      });
    }
    throw new ApiError({
      message: 'Failed to connect to local MedVision AI backend.',
      statusCode: 0,
      errorCode: 'NETWORK_ERROR',
    });
  } finally {
    window.clearTimeout(timeoutHandle);
    if (signal) {
      signal.removeEventListener('abort', onExternalAbort);
    }
  }
}
