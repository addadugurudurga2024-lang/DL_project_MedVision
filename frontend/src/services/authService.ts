import {
  apiRequest,
  setStoredAuthToken,
} from './apiClient';
import type {
  AuthStatusResponse,
  AuthTokenResponse,
  AuthUser,
} from '../types/api';

export async function fetchAuthStatus(signal?: AbortSignal): Promise<AuthStatusResponse> {
  const res = await apiRequest<AuthStatusResponse>('/api/v1/auth/status', {
    method: 'GET',
    timeoutMs: 6000,
    signal,
  });
  return res.data;
}

export async function registerResearcher(payload: {
  username: string;
  email: string;
  password: string;
}): Promise<AuthTokenResponse> {
  const res = await apiRequest<AuthTokenResponse>('/api/v1/auth/register', {
    method: 'POST',
    timeoutMs: 10_000,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  setStoredAuthToken(res.data.access_token);
  return res.data;
}

export async function loginResearcher(payload: {
  identifier: string;
  password: string;
}): Promise<AuthTokenResponse> {
  const res = await apiRequest<AuthTokenResponse>('/api/v1/auth/login', {
    method: 'POST',
    timeoutMs: 10_000,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  setStoredAuthToken(res.data.access_token);
  return res.data;
}

export async function fetchCurrentUser(): Promise<AuthUser> {
  const res = await apiRequest<AuthUser>('/api/v1/auth/me', {
    method: 'GET',
    timeoutMs: 6000,
  });
  return res.data;
}

export async function logoutResearcher(): Promise<void> {
  try {
    await apiRequest('/api/v1/auth/logout', { method: 'POST', timeoutMs: 4000 });
  } catch {
    // Ignore network failures during stateless token discard
  } finally {
    setStoredAuthToken(null);
  }
}
