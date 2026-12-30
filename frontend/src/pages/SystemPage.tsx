import React, { useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Database,
  Play,
  RefreshCw,
  Server,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import { Badge, type BadgeTone } from '../components/ui/Badge';
import { Button } from '../components/ui/Button';
import { Card } from '../components/ui/Card';
import { DisclaimerBanner } from '../components/ui/States';
import { API_BASE_URL } from '../constants/config';
import { useBackendStatus } from '../hooks/useBackendStatus';
import { apiRequest } from '../services/apiClient';
import { ApiError } from '../utils/errorMapper';
import { formatUtcTimestamp } from '../utils/formatters';

interface ApiEndpointDoc {
  method: 'GET' | 'POST' | 'DELETE';
  path: string;
  purpose: string;
  requestType: string;
  responseType: string;
  securityNote: string;
  safeTestableGet?: boolean;
}

const ENDPOINT_CATALOG: ApiEndpointDoc[] = [
  {
    method: 'GET',
    path: '/',
    purpose: 'Service banner, phase identity, and interactive OpenAPI URL.',
    requestType: 'None',
    responseType: 'RootResponse JSON',
    securityNote: 'Read-only metadata; binds local host by default.',
    safeTestableGet: true,
  },
  {
    method: 'GET',
    path: '/health',
    purpose: 'Basic liveness probe independent of model or MongoDB readiness.',
    requestType: 'None',
    responseType: 'HealthResponse JSON',
    securityNote: 'Exposes platform/version only; zero secrets.',
    safeTestableGet: true,
  },
  {
    method: 'GET',
    path: '/health/ready',
    purpose: 'Deep readiness probe checking DenseNet SHA-256 + live MongoDB ping.',
    requestType: 'None',
    responseType: 'ReadinessResponse (200 / 503)',
    securityNote: 'Returns sanitized issue hints without credentials/URIs.',
    safeTestableGet: true,
  },
  {
    method: 'GET',
    path: '/api/v1/model/info',
    purpose: 'Returns loaded DenseNet-121 metadata, class order, and Phase 2 preprocessing.',
    requestType: 'None',
    responseType: 'ModelInfoResponse JSON',
    securityNote: 'Exposes verified architectural spec & clinical notice.',
    safeTestableGet: true,
  },
  {
    method: 'POST',
    path: '/api/v1/validate',
    purpose: 'Runs Phase 7 validation and eligibility screening without DenseNet inference or DB writes.',
    requestType: 'multipart/form-data (file)',
    responseType: 'ValidateUploadResponse JSON',
    securityNote: 'Strict <=50 MB bounded upload + selected DICOM PHI stripping; never bypasses /analyze gate.',
  },
  {
    method: 'POST',
    path: '/api/v1/analyze',
    purpose: 'Runs bounded slot check, Phase 7 check, Phase 2 norm, and CPU inference returning temporary results (no auto-save).',
    requestType: 'multipart/form-data (file)',
    responseType: 'AnalysisResponse JSON (tmp result_id + save_token)',
    securityNote: 'Bounded concurrency semaphore + 50 MB chunked upload cap + zero auto-persistence.',
  },
  {
    method: 'POST',
    path: '/api/v1/history/save',
    purpose: 'Explicitly persists a verified server-computed temporary result into MongoDB analysis_history.',
    requestType: 'JSON (result_id, save_token)',
    responseType: 'SaveHistoryResponse JSON (idempotent)',
    securityNote: 'Rejects client-submitted scores; checks save_token and deduplicates retries.',
  },
  {
    method: 'POST',
    path: '/api/v1/explain',
    purpose: 'Computes locked Grad-CAM heatmap overlay at model.features.norm5.',
    requestType: 'multipart/form-data (file, target_class, alpha)',
    responseType: 'ExplainResponse JSON (PNG base64)',
    securityNote: 'Validates target_class & finite alpha before buffering upload bytes.',
  },
  {
    method: 'GET',
    path: '/api/v1/history',
    purpose: 'Retrieves paginated persisted analysis metadata ordered newest first.',
    requestType: 'Query: limit (1-100), offset (>=0)',
    responseType: 'HistoryListResponse JSON',
    securityNote: 'Skips malformed stored docs safely; excludes images & PHI.',
    safeTestableGet: true,
  },
  {
    method: 'GET',
    path: '/api/v1/history/{analysis_id}',
    purpose: 'Retrieves a single persisted analysis record by validated ID.',
    requestType: 'Path: analysis_id [a-zA-Z0-9_-]{8,64}',
    responseType: 'HistoryItemSchema JSON',
    securityNote: 'Regex ID guard + sanitized 500 CORRUPT_HISTORY_RECORD on invalid stored schema.',
  },
  {
    method: 'DELETE',
    path: '/api/v1/history/{analysis_id}',
    purpose: 'Deletes one persisted metadata record from MongoDB analysis_history.',
    requestType: 'Path: analysis_id [a-zA-Z0-9_-]{8,64}',
    responseType: 'DeleteHistoryResponse JSON',
    securityNote: 'Requires explicit UI confirmation modal; never deletes model/dataset files.',
  },
];

export const SystemPage: React.FC = () => {
  const {
    lifecycle,
    apiReachable,
    modelReady,
    databaseReady,
    health,
    readiness,
    modelInfo,
    latencyMs,
    lastCheckedAt,
    pollIntervalMs,
    statusMessage,
    isChecking,
    refreshNow,
  } = useBackendStatus();

  const [probePath, setProbePath] = useState<string | null>(null);
  const [probeLoading, setProbeLoading] = useState<boolean>(false);
  const [probeOutput, setProbeOutput] = useState<string>('');
  const [probeLatency, setProbeLatency] = useState<number | null>(null);

  const runSafeGetProbe = async (path: string) => {
    setProbePath(path);
    setProbeLoading(true);
    setProbeOutput('');
    setProbeLatency(null);
    try {
      const target = path === '/api/v1/history' ? '/api/v1/history?limit=5&offset=0' : path;
      const res = await apiRequest<unknown>(target, { timeoutMs: 8000 });
      setProbeLatency(res.latencyMs);
      setProbeOutput(JSON.stringify(res.data, null, 2));
    } catch (err) {
      if (err instanceof ApiError) {
        setProbeOutput(
          JSON.stringify(
            {
              error_code: err.errorCode,
              status_code: err.statusCode,
              message: err.userFriendlyMessage,
            },
            null,
            2
          )
        );
      } else {
        setProbeOutput(
          JSON.stringify(
            { error_code: 'REQUEST_FAILED', message: 'Safe probe request failed cleanly.' },
            null,
            2
          )
        );
      }
    } finally {
      setProbeLoading(false);
    }
  };

  const tone: BadgeTone =
    lifecycle === 'ready'
      ? 'green'
      : lifecycle === 'warming_up' || lifecycle === 'connecting' || lifecycle === 'busy' || lifecycle === 'degraded'
        ? 'amber'
        : 'red';

  const lifecycleLabel =
    lifecycle === 'ready'
      ? 'Ready'
      : lifecycle === 'warming_up'
        ? 'Warming Up'
        : lifecycle === 'connecting'
          ? 'Connecting'
          : lifecycle === 'busy'
            ? 'Busy'
            : lifecycle === 'degraded'
              ? 'Degraded'
              : 'Offline';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Live Monitor Cards */}
      <Card glass glow={lifecycle === 'ready' ? 'cyan' : 'none'} padding="22px">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, marginBottom: 16, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Activity size={20} style={{ color: 'var(--accent-cyan)' }} />
            <div>
              <h2 style={{ margin: 0, fontSize: '1.18rem', fontWeight: 700 }}>
                Live System Status &amp; Readiness Monitor
              </h2>
              <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                {statusMessage}
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <Badge tone={tone} dot pulse={lifecycle === 'ready' || lifecycle === 'warming_up'}>
              {lifecycleLabel}
            </Badge>
            <span className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
              Auto-poll: {Math.round(pollIntervalMs / 1000)}s
            </span>
            <Button
              size="sm"
              variant="secondary"
              isLoading={isChecking}
              onClick={() => void refreshNow()}
              leftIcon={<RefreshCw size={14} />}
            >
              Refresh Now
            </Button>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 12 }}>
          <div style={{ padding: 14, borderRadius: 12, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
              <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>Backend Endpoint</span>
              <Server size={15} style={{ color: 'var(--accent-cyan)' }} />
            </div>
            <div className="mono" style={{ fontSize: '0.84rem', fontWeight: 600 }}>{API_BASE_URL}</div>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginTop: 4 }}>
              API Round-Trip Time:{' '}
              <span className="mono" style={{ color: 'var(--accent-cyan)' }}>
                {latencyMs !== null ? `${latencyMs} ms` : '—'}
              </span>
            </div>
          </div>

          <div style={{ padding: 14, borderRadius: 12, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
              <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>API Health &amp; Version</span>
              {apiReachable ? (
                <CheckCircle2 size={15} style={{ color: 'var(--status-green)' }} />
              ) : (
                <XCircle size={15} style={{ color: 'var(--status-red)' }} />
              )}
            </div>
            <div className="mono" style={{ fontWeight: 600 }}>
              {health ? `${health.status} (v${health.version})` : 'Unavailable'}
            </div>
            <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: 4 }}>
              {health ? `${health.platform} · Python ${health.python_version}` : 'No response'}
            </div>
          </div>

          <div style={{ padding: 14, borderRadius: 12, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
              <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>DenseNet-121 Integrity</span>
              <ShieldCheck size={15} style={{ color: modelReady ? 'var(--status-green)' : 'var(--text-muted)' }} />
            </div>
            <div style={{ fontWeight: 600, color: modelReady ? 'var(--status-green)' : 'var(--text-secondary)' }}>
              {modelReady ? 'Loaded & SHA Verified' : 'Not Ready'}
            </div>
            <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', marginTop: 4 }}>
              {modelInfo
                ? `${modelInfo.parameter_count.toLocaleString()} params · ${modelInfo.device}`
                : 'Awaiting model info'}
            </div>
          </div>

          <div style={{ padding: 14, borderRadius: 12, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
              <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>MongoDB Readiness</span>
              <Database size={15} style={{ color: databaseReady ? 'var(--status-green)' : 'var(--text-muted)' }} />
            </div>
            <div style={{ fontWeight: 600, color: databaseReady ? 'var(--status-green)' : 'var(--text-secondary)' }}>
              {readiness ? (databaseReady ? 'Ping OK' : 'Unavailable') : 'Unknown'}
            </div>
            <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', marginTop: 4 }}>
              Last check: {formatUtcTimestamp(lastCheckedAt)}
            </div>
          </div>
        </div>

        <p style={{ margin: '12px 0 0', fontSize: '0.76rem', color: 'var(--text-muted)' }}>
          Honesty note: CPU utilization, system GPU stats, and live RAM counters are not exposed by the
          backend and are therefore not fabricated here; RTT latency above is measured directly by the browser.
        </p>
      </Card>

      {/* Interactive API Contract Explorer */}
      <Card padding="22px">
        <div style={{ marginBottom: 14 }}>
          <h3 style={{ margin: '0 0 4px', fontSize: '1.1rem', fontWeight: 600 }}>
            API Endpoint Contract Explorer (9 Operations)
          </h3>
          <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
            Read-only GET endpoints include a safe live JSON tester; mutating/inference POST and DELETE
            routes are documented below without unconfirmed execution.
          </p>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {ENDPOINT_CATALOG.map((ep) => {
            const methodTone: BadgeTone =
              ep.method === 'GET' ? 'cyan' : ep.method === 'POST' ? 'violet' : 'red';
            return (
              <div
                key={`${ep.method}:${ep.path}`}
                style={{
                  padding: '14px 16px',
                  borderRadius: '12px',
                  background: 'var(--surface-2)',
                  border: '1px solid var(--border-subtle)',
                  display: 'flex',
                  alignItems: 'flex-start',
                  justifyContent: 'space-between',
                  gap: 14,
                  flexWrap: 'wrap',
                }}
              >
                <div style={{ flex: 1, minWidth: 250 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 6, flexWrap: 'wrap' }}>
                    <Badge tone={methodTone} mono>
                      {ep.method}
                    </Badge>
                    <span className="mono" style={{ fontWeight: 600, fontSize: '0.88rem' }}>
                      {ep.path}
                    </span>
                  </div>
                  <div style={{ fontSize: '0.85rem', marginBottom: 4 }}>{ep.purpose}</div>
                  <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)' }}>
                    <strong>Request:</strong> <span className="mono">{ep.requestType}</span> ·{' '}
                    <strong>Response:</strong> <span className="mono">{ep.responseType}</span>
                  </div>
                  <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: 2 }}>
                    <strong>Validation / Security:</strong> {ep.securityNote}
                  </div>
                </div>

                {ep.safeTestableGet && (
                  <Button
                    size="sm"
                    variant="secondary"
                    isLoading={probeLoading && probePath === ep.path}
                    onClick={() => void runSafeGetProbe(ep.path)}
                    leftIcon={<Play size={13} />}
                  >
                    Test GET
                  </Button>
                )}
              </div>
            );
          })}
        </div>

        {probePath && (
          <div
            style={{
              marginTop: 16,
              padding: '14px',
              borderRadius: '12px',
              background: '#050810',
              border: '1px solid rgba(94, 231, 242, 0.3)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, fontSize: '0.8rem' }}>
              <span className="mono" style={{ color: 'var(--accent-cyan)' }}>
                Response from GET {probePath}
              </span>
              {probeLatency !== null && (
                <span className="mono" style={{ color: 'var(--text-muted)' }}>
                  API Round-Trip Time: {probeLatency} ms
                </span>
              )}
            </div>
            <pre
              className="mono"
              style={{
                margin: 0,
                maxHeight: 280,
                overflow: 'auto',
                fontSize: '0.76rem',
                color: 'var(--text-primary)',
                whiteSpace: 'pre-wrap',
                wordBreak: 'break-word',
              }}
            >
              {probeLoading ? 'Fetching...' : probeOutput}
            </pre>
          </div>
        )}
      </Card>

      <DisclaimerBanner compact />
    </div>
  );
};
