import { useCallback, useEffect, useRef, useState } from 'react';
import { requestGradCamExplanation } from '../services/explainService';
import type { ExplainResponse } from '../types/api';
import { ApiError } from '../utils/errorMapper';

export function useExplainability() {
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<ExplainResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const generateExplanation = useCallback(
    async (params: { file: File; targetClass: string; alpha: number }) => {
      abortRef.current?.abort('superseded');
      const controller = new AbortController();
      abortRef.current = controller;

      setIsLoading(true);
      setError(null);

      try {
        const res = await requestGradCamExplanation(params, controller.signal);
        setResult(res.data);
        return res.data;
      } catch (err) {
        const normalized =
          err instanceof ApiError
            ? err
            : new ApiError({
                message: 'Grad-CAM request failed unexpectedly.',
                statusCode: 0,
                errorCode: 'NETWORK_ERROR',
              });
        if (normalized.errorCode !== 'CANCELLED_ERROR') {
          setError(normalized);
        }
        return null;
      } finally {
        setIsLoading(false);
      }
    },
    []
  );

  const resetExplanation = useCallback(() => {
    abortRef.current?.abort('reset');
    setIsLoading(false);
    setResult(null);
    setError(null);
  }, []);

  useEffect(() => {
    return () => {
      abortRef.current?.abort('unmount');
    };
  }, []);

  return {
    isLoading,
    result,
    error,
    generateExplanation,
    resetExplanation,
  };
}
