import React, { useEffect, useState } from 'react';
import { useLocation, useNavigate, useParams } from 'react-router-dom';
import {
  ArrowLeft,
  ChevronDown,
  ChevronUp,
  Clock,
  Cpu,
  Database,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { StructuredResearchSummary } from '../components/analysis/StructuredResearchSummary';
import { ValidationPerformanceContext } from '../components/analysis/ValidationPerformanceContext';
import { ScoreVisualizations } from '../components/charts/ScoreVisualizations';
import { GradCamWorkspace } from '../components/explainability/GradCamWorkspace';
import { Badge } from '../components/ui/Badge';
import { Button } from '../components/ui/Button';
import { Card } from '../components/ui/Card';
import { DisclaimerBanner, ErrorState, LoadingState } from '../components/ui/States';
import { fetchHistoryRecord } from '../services/historyService';
import type { AnalysisResponse, HistoryItem, TargetClass } from '../types/api';
import { ApiError } from '../utils/errorMapper';
import {
  formatBytes,
  formatMs,
  formatScorePercent,
  formatUtcTimestamp,
  getTopPrediction,
} from '../utils/formatters';
import { resolveDefaultGradCamClass } from '../utils/gradCamState';

interface LocationState {
  analysisResult?: AnalysisResponse;
  uploadedFile?: File;
}

export const AnalysisResultPage: React.FC = () => {
  const { analysisId = '' } = useParams<{ analysisId: string }>();
  const location = useLocation();
  const navigate = useNavigate();

  const navState = (location.state ?? {}) as LocationState;
  const matchedNavResult =
    navState.analysisResult && navState.analysisResult.analysis_id === analysisId
      ? navState.analysisResult
      : null;

  const [analysisData, setAnalysisData] = useState<AnalysisResponse | null>(matchedNavResult);
  const [historyData, setHistoryData] = useState<HistoryItem | null>(null);
  const [loading, setLoading] = useState<boolean>(!matchedNavResult);
  const [error, setError] = useState<ApiError | null>(null);
  const [showTechMeta, setShowTechMeta] = useState<boolean>(false);
  const [selectedClass, setSelectedClass] = useState<TargetClass | null>(null);

  const inMemoryFile =
    navState.analysisResult?.analysis_id === analysisId ? navState.uploadedFile ?? null : null;

  useEffect(() => {
    if (matchedNavResult) {
      setAnalysisData(matchedNavResult);
      setLoading(false);
      setError(null);
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchHistoryRecord(analysisId, controller.signal)
      .then((res) => {
        setHistoryData(res.data);
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setError(
            err instanceof ApiError
              ? err
              : new ApiError({
                  message: 'Failed to load analysis record.',
                  statusCode: 0,
                  errorCode: 'NETWORK_ERROR',
                })
          );
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [analysisId, matchedNavResult]);

  if (loading) {
    return (
      <LoadingState
        title={`Loading analysis ${analysisId}...`}
        description="Retrieving persisted analysis record from MongoDB."
        rows={5}
      />
    );
  }

  if (error) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <div>
          <Button variant="ghost" size="sm" onClick={() => navigate('/history')} leftIcon={<ArrowLeft size={14} />}>
            Back to History
          </Button>
        </div>
        <ErrorState
          title="Could not load analysis record"
          message={error.userFriendlyMessage}
          errorCode={error.errorCode}
          onRetry={() => navigate('/history')}
          retryLabel="Return to History"
        />
      </div>
    );
  }

  const record = analysisData ?? historyData;
  if (!record) {
    return (
      <ErrorState
        title="Analysis record unavailable"
        message="No analysis payload was returned for this identifier."
        onRetry={() => navigate('/history')}
        retryLabel="Return to History"
      />
    );
  }

  const predictions = record.predictions;
  const top = getTopPrediction(predictions);
  const initialTargetClass: TargetClass = resolveDefaultGradCamClass(predictions);
  const activeSelectedClass: TargetClass = selectedClass ?? initialTargetClass;

  const createdAt = record.created_at;
  const durationMs = record.processing_duration_ms;
  const modelName = record.model_name;
  const modelVersion = record.model_version;
  const preprocessingSpec = record.preprocessing_spec;
  const timings = record.timings_ms;

  const isFreshAnalysis = Boolean(analysisData);
  const valStatus = analysisData
    ? analysisData.validation_summary.technical_status
    : historyData?.validation_status ?? 'VALID';
  const screeningDecision = analysisData
    ? analysisData.validation_summary.screening_decision
    : historyData?.screening_decision ?? 'ACCEPT';
  const persisted = analysisData ? analysisData.persisted_in_database : true;

  const metaDimensions = analysisData
    ? analysisData.validation_summary.image_dimensions
    : historyData?.sanitized_metadata.image_dimensions;
  const metaFormat = analysisData
    ? analysisData.validation_summary.detected_format
    : historyData?.sanitized_metadata.detected_format;
  const metaSize = analysisData
    ? analysisData.validation_summary.file_size_bytes
    : historyData?.sanitized_metadata.file_size_bytes;
  const acquisitionMeta = analysisData
    ? analysisData.validation_summary.sanitized_metadata
    : historyData?.sanitized_metadata.acquisition ?? {};
  const isExperimentalRaster = analysisData
    ? analysisData.inference_mode === 'experimental_raster'
    : Boolean(
        screeningDecision === 'UNVERIFIED' ||
          metaFormat === 'png' ||
          metaFormat === 'jpeg'
      );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
        <Button
          size="sm"
          variant="ghost"
          onClick={() => navigate(isFreshAnalysis ? '/analysis/new' : '/history')}
          leftIcon={<ArrowLeft size={14} />}
        >
          {isFreshAnalysis ? 'New Analysis' : 'Back to History'}
        </Button>
        <Badge tone="neutral" mono>
          {record.analysis_id}
        </Badge>
      </div>

      <DisclaimerBanner customText={analysisData?.disclaimer} />

      {/* A. Result Header & Summary */}
      <Card glass glow="cyan" padding="24px">
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 18, flexWrap: 'wrap' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
              <Badge tone="green" dot>
                Analysis Completed
              </Badge>
              <Badge tone="cyan" mono>
                {valStatus} / {screeningDecision ?? 'ACCEPT'}
              </Badge>
              <Badge tone={persisted ? 'blue' : 'amber'}>
                {persisted ? 'Saved in MongoDB' : 'Not Persisted'}
              </Badge>
            </div>
            <h2 style={{ fontSize: '1.45rem', fontWeight: 700, marginBottom: 6 }}>
              {top
                ? `Highest Numerical Model Output: ${top.label} (${formatScorePercent(top.score)})`
                : 'DenseNet-121 Model Output Summary'}
            </h2>
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--text-secondary)' }}>
              Experimental Epoch 1 DenseNet-121 sigmoid output scores. Higher numerical output reflects
              relative activation magnitude only—not a medical diagnosis, clinical probability, or confirmed pathology.
            </p>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, minWidth: 230 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              <Clock size={14} style={{ color: 'var(--accent-cyan)' }} />
              <span>{formatUtcTimestamp(createdAt)}</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              <Cpu size={14} style={{ color: 'var(--accent-blue)' }} />
              <span className="mono">{modelName} ({modelVersion})</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              <Sparkles size={14} style={{ color: 'var(--accent-violet)' }} />
              <span className="mono">Pipeline latency: {formatMs(durationMs)}</span>
            </div>
          </div>
        </div>

        {isExperimentalRaster && (
          <div
            role="note"
            style={{
              marginTop: 14,
              padding: '12px 14px',
              borderRadius: '10px',
              background: 'rgba(245, 158, 11, 0.1)',
              border: '1px solid rgba(245, 158, 11, 0.35)',
              display: 'flex',
              alignItems: 'flex-start',
              gap: 10,
              fontSize: '0.82rem',
              color: '#fde68a',
              lineHeight: 1.5,
            }}
          >
            <ShieldAlert size={17} style={{ color: 'var(--status-amber)', flexShrink: 0, marginTop: 2 }} />
            <div>
              <div style={{ fontWeight: 700, marginBottom: 3 }}>
                Experimental Raster Input — Semantic Verification Unavailable
              </div>
              <div>
                Image format and technical compatibility checks passed. However, the system has not
                verified that this image contains a chest radiograph. Predictions and Grad-CAM outputs
                from unverified raster inputs are experimental and may be meaningless.
              </div>
            </div>
          </div>
        )}
      </Card>

      {/* B–E. Interactive Score Charts & Expandable Logit Cards */}
      <ScoreVisualizations predictions={predictions} />

      {/* Feature 2: Deterministic Structured Research Summary */}
      <StructuredResearchSummary
        predictions={predictions}
        selectedClass={activeSelectedClass}
        onSelectClass={setSelectedClass}
        inferenceMode={
          analysisData?.inference_mode ?? (isExperimentalRaster ? 'experimental_raster' : null)
        }
      />

      {/* Feature 1: Phase 5.3 Class-Specific Validation Performance Context */}
      <ValidationPerformanceContext
        predictions={predictions}
        selectedClass={activeSelectedClass}
        onSelectClass={setSelectedClass}
      />

      {/* Feature 3: Grad-CAM Visual Evidence (Verified Session Image or Unavailable Historical Notice) */}
      <GradCamWorkspace
        initialFile={inMemoryFile}
        predictions={predictions}
        initialClass={initialTargetClass}
        selectedClass={activeSelectedClass}
        onSelectClass={setSelectedClass}
        fromHistoryWithoutFile={!isFreshAnalysis && !inMemoryFile}
        lockSourceToAnalyzedFile={true}
        onAnalyzeNewImage={() => navigate('/analysis/new')}
      />

      {/* F. Collapsible Technical Metadata */}
      <Card padding="20px">
        <button
          type="button"
          aria-expanded={showTechMeta}
          onClick={() => setShowTechMeta((v) => !v)}
          style={{
            width: '100%',
            background: 'transparent',
            border: 'none',
            padding: 0,
            color: 'var(--text-primary)',
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Database size={18} style={{ color: 'var(--accent-cyan)' }} />
            <span style={{ fontWeight: 600, fontSize: '1.02rem' }}>
              Technical Details — Model, Runtime, Preprocessing &amp; Metadata
            </span>
          </div>
          {showTechMeta ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
        </button>

        {showTechMeta && (
          <div
            style={{
              marginTop: 16,
              paddingTop: 16,
              borderTop: '1px solid var(--border-subtle)',
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))',
              gap: 14,
              fontSize: '0.83rem',
            }}
          >
            <div style={{ padding: 14, borderRadius: 10, background: 'var(--surface-2)' }}>
              <div style={{ fontWeight: 600, marginBottom: 8, color: 'var(--accent-cyan)' }}>
                Model &amp; Preprocessing
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 5, color: 'var(--text-secondary)' }}>
                <div>Analysis ID: <span className="mono">{record.analysis_id}</span></div>
                <div>Model: <span className="mono">{modelName} / {modelVersion}</span></div>
                <div>Preprocessing: <span className="mono">{preprocessingSpec}</span></div>
                <div>Device: <span className="mono">CPU (torch.inference_mode)</span></div>
              </div>
            </div>

            <div style={{ padding: 14, borderRadius: 10, background: 'var(--surface-2)' }}>
              <div style={{ fontWeight: 600, marginBottom: 8, color: 'var(--accent-blue)' }}>
                Server Timings
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 5, color: 'var(--text-secondary)' }}>
                <div>Total Pipeline: <span className="mono">{formatMs(durationMs)}</span></div>
                <div>Phase 7 Validation: <span className="mono">{formatMs(timings?.validation_ms)}</span></div>
                <div>Phase 2 Preprocess: <span className="mono">{formatMs(timings?.preprocessing_ms)}</span></div>
                <div>CPU Forward Pass: <span className="mono">{formatMs(timings?.inference_ms)}</span></div>
              </div>
            </div>

            <div style={{ padding: 14, borderRadius: 10, background: 'var(--surface-2)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600, marginBottom: 8, color: 'var(--status-green)' }}>
                <ShieldCheck size={15} />
                <span>Sanitized Acquisition Metadata (No PHI)</span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 5, color: 'var(--text-secondary)' }}>
                <div>Format: <span className="mono">{metaFormat ?? '—'}</span></div>
                <div>Payload Size: <span className="mono">{formatBytes(metaSize)}</span></div>
                <div>
                  Dimensions:{' '}
                  <span className="mono">
                    {metaDimensions ? `${metaDimensions.width} x ${metaDimensions.height}` : '—'}
                  </span>
                </div>
                <div className="mono" style={{ fontSize: '0.75rem', wordBreak: 'break-word' }}>
                  {JSON.stringify(acquisitionMeta)}
                </div>
              </div>
            </div>
          </div>
        )}
      </Card>
    </div>
  );
};
