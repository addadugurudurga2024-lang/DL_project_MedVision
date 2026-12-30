import { useCallback, useEffect, useRef, useState } from 'react';
import { submitAnalysis, validateUpload } from '../services/analysisService';
import { saveAnalysisToHistory } from '../services/historyService';
import type {
  AnalysisResponse,
  SaveHistoryResponse,
  ValidateUploadResponse,
} from '../types/api';
import { ApiError } from '../utils/errorMapper';

export type SaveWorkflowStatus = 'idle' | 'saving' | 'saved' | 'error';

export function useAnalysis() {
  const [isValidating, setIsValidating] = useState(false);
  const [validationResult, setValidationResult] = useState<ValidateUploadResponse | null>(null);
  const [validationError, setValidationError] = useState<ApiError | null>(null);

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [wasCancelled, setWasCancelled] = useState(false);

  const [saveStatus, setSaveStatus] = useState<SaveWorkflowStatus>('idle');
  const [savedResponse, setSavedResponse] = useState<SaveHistoryResponse | null>(null);
  const [saveError, setSaveError] = useState<ApiError | null>(null);

  const validateAbortRef = useRef<AbortController | null>(null);
  const analyzeAbortRef = useRef<AbortController | null>(null);
  const saveAbortRef = useRef<AbortController | null>(null);
  const saveInFlightRef = useRef<boolean>(false);

  const validateFile = useCallback(async (file: File): Promise<ValidateUploadResponse | null> => {
    validateAbortRef.current?.abort('superseded');
    const controller = new AbortController();
    validateAbortRef.current = controller;

    setIsValidating(true);
    setValidationError(null);
    setValidationResult(null);

    try {
      const res = await validateUpload(file, controller.signal);
      if (!controller.signal.aborted) {
        setValidationResult(res.data);
      }
      return res.data;
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.errorCode !== 'CANCELLED_ERROR' && !controller.signal.aborted) {
          setValidationError(err);
        }
      } else if (!controller.signal.aborted) {
        setValidationError(
          new ApiError({
            message: 'Backend validation check failed unexpectedly.',
            statusCode: 0,
            errorCode: 'NETWORK_ERROR',
          })
        );
      }
      return null;
    } finally {
      if (!controller.signal.aborted) {
        setIsValidating(false);
      }
    }
  }, []);

  const runAnalysis = useCallback(async (file: File): Promise<AnalysisResponse | null> => {
    analyzeAbortRef.current?.abort('superseded');
    const controller = new AbortController();
    analyzeAbortRef.current = controller;

    setIsSubmitting(true);
    setError(null);
    setWasCancelled(false);
    setResult(null);
    setSaveStatus('idle');
    setSavedResponse(null);
    setSaveError(null);

    try {
      const res = await submitAnalysis(file, controller.signal);
      if (!controller.signal.aborted) {
        setResult(res.data);
      }
      return res.data;
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.errorCode === 'CANCELLED_ERROR') {
          setWasCancelled(true);
        } else if (!controller.signal.aborted) {
          setError(err);
        }
      } else if (!controller.signal.aborted) {
        setError(
          new ApiError({
            message: 'Analysis request failed unexpectedly.',
            statusCode: 0,
            errorCode: 'NETWORK_ERROR',
          })
        );
      }
      return null;
    } finally {
      if (!controller.signal.aborted) {
        setIsSubmitting(false);
      }
    }
  }, []);

  const saveToHistory = useCallback(async (): Promise<SaveHistoryResponse | null> => {
    if (!result || saveInFlightRef.current || saveStatus === 'saved') {
      return savedResponse;
    }
    saveInFlightRef.current = true;
    saveAbortRef.current?.abort('superseded');
    const controller = new AbortController();
    saveAbortRef.current = controller;

    setSaveStatus('saving');
    setSaveError(null);

    try {
      const res = await saveAnalysisToHistory(
        {
          result_id: result.result_id,
          save_token: result.save_token,
        },
        controller.signal
      );
      if (!controller.signal.aborted) {
        setSavedResponse(res.data);
        setSaveStatus('saved');
      }
      return res.data;
    } catch (err) {
      if (!controller.signal.aborted) {
        const apiErr =
          err instanceof ApiError
            ? err
            : new ApiError({
                message: 'Could not save analysis result to MongoDB.',
                statusCode: 0,
                errorCode: 'NETWORK_ERROR',
              });
        setSaveError(apiErr);
        setSaveStatus('error');
      }
      return null;
    } finally {
      saveInFlightRef.current = false;
    }
  }, [result, saveStatus, savedResponse]);

  const cancelRequest = useCallback(() => {
    analyzeAbortRef.current?.abort('user_cancelled');
  }, []);

  const reset = useCallback(() => {
    validateAbortRef.current?.abort('reset');
    analyzeAbortRef.current?.abort('reset');
    saveAbortRef.current?.abort('reset');
    saveInFlightRef.current = false;
    setIsValidating(false);
    setValidationResult(null);
    setValidationError(null);
    setIsSubmitting(false);
    setResult(null);
    setError(null);
    setWasCancelled(false);
    setSaveStatus('idle');
    setSavedResponse(null);
    setSaveError(null);
  }, []);

  useEffect(() => {
    return () => {
      validateAbortRef.current?.abort('unmount');
      analyzeAbortRef.current?.abort('unmount');
      saveAbortRef.current?.abort('unmount');
    };
  }, []);

  return {
    isValidating,
    validationResult,
    validationError,
    isSubmitting,
    result,
    error,
    wasCancelled,
    saveStatus,
    savedResponse,
    saveError,
    validateFile,
    runAnalysis,
    saveToHistory,
    cancelRequest,
    reset,
  };
}
