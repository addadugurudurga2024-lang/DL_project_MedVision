import { useCallback, useEffect, useState } from 'react';
import { fetchModelInfo } from '../services/modelService';
import type { ModelInfoResponse } from '../types/api';
import { ApiError } from '../utils/errorMapper';
import { useBackendStatus } from './useBackendStatus';

export function useModelInfo() {
  const { modelInfo: sharedModelInfo, refreshNow } = useBackendStatus();
  const [data, setData] = useState<ModelInfoResponse | null>(sharedModelInfo);
  const [loading, setLoading] = useState<boolean>(!sharedModelInfo);
  const [error, setError] = useState<ApiError | null>(null);

  useEffect(() => {
    if (sharedModelInfo) {
      setData(sharedModelInfo);
      setLoading(false);
      setError(null);
    }
  }, [sharedModelInfo]);

  const refetch = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchModelInfo();
      setData(res.data);
      await refreshNow();
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err
          : new ApiError({ message: 'Failed to load model metadata.', statusCode: 0, errorCode: 'NETWORK_ERROR' })
      );
    } finally {
      setLoading(false);
    }
  }, [refreshNow]);

  useEffect(() => {
    if (sharedModelInfo) {
      return;
    }
    const controller = new AbortController();
    fetchModelInfo(controller.signal)
      .then((res) => {
        setData(res.data);
        setError(null);
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setError(
            err instanceof ApiError
              ? err
              : new ApiError({ message: 'Model metadata unavailable.', statusCode: 0, errorCode: 'NETWORK_ERROR' })
          );
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [sharedModelInfo]);

  return { data, loading, error, refetch };
}
