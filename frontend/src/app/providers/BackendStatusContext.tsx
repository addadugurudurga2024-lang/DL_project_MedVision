import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { fetchHealth, fetchReadinessRaw } from '../../services/healthService';
import { fetchModelInfo } from '../../services/modelService';
import type {
  BackendLifecycleState,
  BackendStatusSnapshot,
  HealthResponse,
  ModelInfoResponse,
  ReadinessResponse,
} from '../../types/api';

interface BackendStatusContextValue extends BackendStatusSnapshot {
  isChecking: boolean;
  pollIntervalMs: number;
  refreshNow: () => Promise<void>;
  reportServiceBusy: (detailMessage?: string) => void;
}

const COLD_STARTUP_GRACE_MS = 32_000;

const initialSnapshot: BackendStatusSnapshot = {
  lifecycle: 'connecting',
  apiReachable: false,
  modelReady: false,
  databaseReady: false,
  health: null,
  readiness: null,
  modelInfo: null,
  latencyMs: null,
  lastCheckedAt: null,
  statusMessage: 'Connecting to MedVision AI local backend...',
};

const BackendStatusContext = createContext<BackendStatusContextValue | undefined>(undefined);

export const BackendStatusProvider: React.FC<{ children: React.ReactNode }> = ({
  children,
}) => {
  const [snapshot, setSnapshot] = useState<BackendStatusSnapshot>(initialSnapshot);
  const [isChecking, setIsChecking] = useState<boolean>(true);

  const startedAtRef = useRef<number>(Date.now());
  const everConnectedRef = useRef<boolean>(false);
  const abortRef = useRef<AbortController | null>(null);
  const timerRef = useRef<number | null>(null);
  const isMountedRef = useRef<boolean>(true);

  const runCheck = useCallback(async (): Promise<BackendLifecycleState> => {
    abortRef.current?.abort('superseded');
    const controller = new AbortController();
    abortRef.current = controller;

    setIsChecking(true);
    let nextLifecycle: BackendLifecycleState = 'unavailable';

    try {
      const healthRes = await fetchHealth(controller.signal);
      everConnectedRef.current = true;
      const health: HealthResponse = healthRes.data;

      let readiness: ReadinessResponse | null = null;
      let modelInfo: ModelInfoResponse | null = null;
      let totalLatencyMs = healthRes.latencyMs;

      try {
        const readyRes = await fetchReadinessRaw(controller.signal);
        readiness = readyRes.data;
        if (readyRes.latencyMs > 0) {
          totalLatencyMs = readyRes.latencyMs;
        }
      } catch {
        readiness = null;
      }

      try {
        const modelRes = await fetchModelInfo(controller.signal);
        modelInfo = modelRes.data;
      } catch {
        modelInfo = null;
      }

      const modelReady = Boolean(readiness?.model_ready ?? modelInfo?.model_ready);
      const dbReady = Boolean(readiness?.database_ready);

      let statusMessage = 'API, DenseNet-121 CPU model, and MongoDB ready.';
      if (modelReady && dbReady) {
        nextLifecycle = 'ready';
      } else if (!modelReady && Date.now() - startedAtRef.current < 45_000) {
        nextLifecycle = 'warming_up';
        statusMessage = 'Backend reachable; DenseNet-121 baseline initializing on CPU...';
      } else {
        nextLifecycle = 'degraded';
        const issues = Object.values(readiness?.details ?? {}).filter(Boolean);
        statusMessage =
          issues.length > 0
            ? `Degraded: ${issues.join(' ')}`
            : 'Backend reachable, but model or MongoDB dependency is not ready.';
      }

      if (isMountedRef.current && !controller.signal.aborted) {
        setSnapshot({
          lifecycle: nextLifecycle,
          apiReachable: true,
          modelReady,
          databaseReady: dbReady,
          health,
          readiness,
          modelInfo,
          latencyMs: totalLatencyMs,
          lastCheckedAt: new Date().toISOString(),
          statusMessage,
        });
      }
    } catch {
      if (controller.signal.aborted) {
        return nextLifecycle;
      }
      const withinWarmupWindow =
        !everConnectedRef.current && Date.now() - startedAtRef.current < COLD_STARTUP_GRACE_MS;
      nextLifecycle = withinWarmupWindow ? 'warming_up' : 'unavailable';

      if (isMountedRef.current) {
        setSnapshot((prev) => ({
          ...prev,
          lifecycle: nextLifecycle,
          apiReachable: false,
          modelReady: false,
          databaseReady: false,
          latencyMs: null,
          lastCheckedAt: new Date().toISOString(),
          statusMessage: withinWarmupWindow
            ? 'Waiting for FastAPI + PyTorch cold import (~25s on CPU)...'
            : 'Backend unreachable. Start FastAPI on 127.0.0.1:8000 and retry.',
        }));
      }
    } finally {
      if (isMountedRef.current) {
        setIsChecking(false);
      }
    }

    return nextLifecycle;
  }, []);

  const scheduleNext = useCallback(
    (lifecycle: BackendLifecycleState) => {
      if (!isMountedRef.current) {
        return;
      }
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
      const interval =
        lifecycle === 'ready' ? 15_000 : lifecycle === 'warming_up' || lifecycle === 'connecting' ? 3_000 : 7_000;

      timerRef.current = window.setTimeout(async () => {
        const result = await runCheck();
        scheduleNext(result);
      }, interval);
    },
    [runCheck]
  );

  const refreshNow = useCallback(async () => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    const result = await runCheck();
    scheduleNext(result);
  }, [runCheck, scheduleNext]);

  const reportServiceBusy = useCallback((detailMessage?: string) => {
    if (!isMountedRef.current) {
      return;
    }
    setSnapshot((prev) => ({
      ...prev,
      lifecycle: 'busy',
      apiReachable: true,
      lastCheckedAt: new Date().toISOString(),
      statusMessage:
        detailMessage ??
        'Backend reported SERVICE_BUSY (503). Active CPU inference or explainability slot in use; retry shortly.',
    }));
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    let active = true;
    runCheck().then((state) => {
      if (active) {
        scheduleNext(state);
      }
    });

    return () => {
      active = false;
      isMountedRef.current = false;
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
      abortRef.current?.abort('unmount');
    };
  }, [runCheck, scheduleNext]);

  const pollIntervalMs =
    snapshot.lifecycle === 'ready'
      ? 15_000
      : snapshot.lifecycle === 'warming_up' || snapshot.lifecycle === 'connecting'
        ? 3_000
        : 7_000;

  const value = useMemo<BackendStatusContextValue>(
    () => ({
      ...snapshot,
      isChecking,
      pollIntervalMs,
      refreshNow,
      reportServiceBusy,
    }),
    [snapshot, isChecking, pollIntervalMs, refreshNow, reportServiceBusy]
  );

  return (
    <BackendStatusContext.Provider value={value}>{children}</BackendStatusContext.Provider>
  );
};

export function useBackendStatusContext(): BackendStatusContextValue {
  const ctx = useContext(BackendStatusContext);
  if (!ctx) {
    throw new Error('useBackendStatusContext must be used inside BackendStatusProvider');
  }
  return ctx;
}
