import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion, useReducedMotion } from 'framer-motion';
import {
  ArrowRight,
  BookmarkCheck,
  BookmarkPlus,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Cpu,
  Database,
  PlusCircle,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { staggerContainerVariants } from '../../constants/motion';
import type { SaveWorkflowStatus } from '../../hooks/useAnalysis';
import type {
  AnalysisResponse,
  SaveHistoryResponse,
  TargetClass,
} from '../../types/api';
import { ApiError } from '../../utils/errorMapper';
import {
  formatBytes,
  formatMs,
  formatScorePercent,
  formatUtcTimestamp,
  getTopPrediction,
} from '../../utils/formatters';
import { resolveDefaultGradCamClass } from '../../utils/gradCamState';
import { ScoreVisualizations } from '../charts/ScoreVisualizations';
import { GradCamWorkspace } from '../explainability/GradCamWorkspace';
import { StructuredResearchSummary } from './StructuredResearchSummary';
import { ValidationPerformanceContext } from './ValidationPerformanceContext';
import { Badge } from '../ui/Badge';
import { Button } from '../ui/Button';
import { Card } from '../ui/Card';
import { ErrorState } from '../ui/States';

export interface AnalysisResultsSectionProps {
  result: AnalysisResponse;
  uploadedFile: File | null;
  saveStatus: SaveWorkflowStatus;
  savedResponse: SaveHistoryResponse | null;
  saveError: ApiError | null;
  onSaveToHistory: () => void;
  onStartNewAnalysis: () => void;
}

export const AnalysisResultsSection: React.FC<AnalysisResultsSectionProps> = ({
  result,
  uploadedFile,
  saveStatus,
  savedResponse,
  saveError,
  onSaveToHistory,
  onStartNewAnalysis,
}) => {
  const navigate = useNavigate();
  const prefersReduced = useReducedMotion();
  const [showTechMeta, setShowTechMeta] = useState(false);

  const top = getTopPrediction(result.predictions);
  const initialTargetClass: TargetClass = resolveDefaultGradCamClass(result.predictions);
  const [selectedClass, setSelectedClass] = useState<TargetClass>(initialTargetClass);
  const isSaved = saveStatus === 'saved' && Boolean(savedResponse);
  const isExperimentalRaster = result.inference_mode === 'experimental_raster';

  const saveButtonLabel =
    saveStatus === 'saving'
      ? 'Saving...'
      : isSaved
        ? 'Saved to History'
        : saveStatus === 'error'
          ? 'Save Failed — Retry'
          : 'Save to History';

  return (
    <motion.div
      variants={prefersReduced ? undefined : staggerContainerVariants}
      initial={prefersReduced ? false : 'initial'}
      animate="animate"
      style={{ display: 'flex', flexDirection: 'column', gap: 18 }}
    >
      {/* A. Results Header */}
      <Card glass glow="cyan" padding="22px">
        <div
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            justifyContent: 'space-between',
            gap: 18,
            flexWrap: 'wrap',
          }}
        >
          <div style={{ flex: 1, minWidth: 260 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
              <Badge tone="green" dot>
                Analysis Completed
              </Badge>
              <Badge tone="violet">Research Prototype</Badge>
              <Badge tone={isExperimentalRaster ? 'amber' : 'cyan'} mono>
                {isExperimentalRaster ? 'Experimental Raster · Unverified Domain' : 'DICOM Metadata-Consistent'}
              </Badge>
              <Badge tone={isSaved ? 'green' : 'amber'}>
                {isSaved ? 'Saved to MongoDB' : 'Unsaved Temporary Result'}
              </Badge>
            </div>

            <h3 style={{ margin: '0 0 6px', fontSize: '1.38rem', fontWeight: 700 }}>
              {top
                ? `Highest Numerical Model Output: ${top.label} (${formatScorePercent(top.score)})`
                : 'DenseNet-121 Model Output Summary'}
            </h3>

            <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
              Experimental DenseNet-121 sigmoid output scores for this image. Higher numerical output reflects relative activation magnitude only—not a medical diagnosis, clinical probability, or confirmed pathology.
            </p>
          </div>

          {/* Right Metadata & Explicit Actions */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minWidth: 260 }}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
                <Sparkles size={13} style={{ color: 'var(--accent-cyan)' }} />
                <span className="mono">
                  {isSaved
                    ? `Persistent ID: ${savedResponse?.analysis_id}`
                    : `Temporary Result ID: ${result.result_id}`}
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
                <Clock size={13} style={{ color: 'var(--accent-blue)' }} />
                <span>
                  {formatUtcTimestamp(isSaved ? savedResponse?.created_at : result.created_at)}
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
                <Cpu size={13} style={{ color: 'var(--accent-violet)' }} />
                <span className="mono">
                  {result.model_name} ({result.model_version}) · {formatMs(result.processing_duration_ms)}
                </span>
              </div>
            </div>

            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <Button
                size="md"
                variant={isSaved ? 'secondary' : 'primary'}
                isLoading={saveStatus === 'saving'}
                disabled={saveStatus === 'saving' || isSaved}
                onClick={onSaveToHistory}
                leftIcon={isSaved ? <BookmarkCheck size={16} /> : <BookmarkPlus size={16} />}
              >
                {saveButtonLabel}
              </Button>

              <Button
                size="md"
                variant="ghost"
                onClick={onStartNewAnalysis}
                leftIcon={<PlusCircle size={15} />}
              >
                Start New Analysis
              </Button>
            </div>
          </div>
        </div>

        {/* Unverified Raster Warning */}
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

        {/* Save Failure Retry Alert */}
        {saveStatus === 'error' && saveError && (
          <div style={{ marginTop: 14 }}>
            <ErrorState
              title="Could Not Save Result to MongoDB"
              message={saveError.userFriendlyMessage}
              errorCode={saveError.errorCode}
              onRetry={
                saveError.errorCode === 'RESULT_EXPIRED_OR_NOT_FOUND'
                  ? onStartNewAnalysis
                  : onSaveToHistory
              }
              retryLabel={
                saveError.errorCode === 'RESULT_EXPIRED_OR_NOT_FOUND'
                  ? 'Re-run Analysis'
                  : 'Retry Save'
              }
            />
          </div>
        )}

        {/* Explicit Save Confirmation Banner */}
        {isSaved && savedResponse && (
          <div
            role="status"
            style={{
              marginTop: 14,
              padding: '12px 14px',
              borderRadius: '11px',
              background: 'rgba(34, 197, 94, 0.08)',
              border: '1px solid rgba(34, 197, 94, 0.32)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 12,
              flexWrap: 'wrap',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <CheckCircle2 size={18} style={{ color: 'var(--status-green)', flexShrink: 0 }} />
              <div style={{ fontSize: '0.82rem' }}>
                <strong style={{ color: '#86efac' }}>Saved to MongoDB History</strong>
                <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: 2 }}>
                  ID: {savedResponse.analysis_id} · UTC: {formatUtcTimestamp(savedResponse.created_at)}
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <Button
                size="sm"
                variant="secondary"
                onClick={() => navigate('/history')}
                rightIcon={<ArrowRight size={14} />}
              >
                View in History
              </Button>
              <Button
                size="sm"
                variant="ghost"
                onClick={() => navigate(`/analysis/${savedResponse.analysis_id}`)}
              >
                Open Saved Record
              </Button>
            </div>
          </div>
        )}
      </Card>

      {/* B–D. Classification Visualizations (Ranked Bar Chart, Radar Profile, Rank Cards) */}
      <ScoreVisualizations predictions={result.predictions} />

      {/* Feature 2: Deterministic Structured Research Summary */}
      <StructuredResearchSummary
        predictions={result.predictions}
        selectedClass={selectedClass}
        onSelectClass={setSelectedClass}
        inferenceMode={result.inference_mode}
      />

      {/* Feature 1: Phase 5.3 Class-Specific Validation Performance Context */}
      <ValidationPerformanceContext
        predictions={result.predictions}
        selectedClass={selectedClass}
        onSelectClass={setSelectedClass}
      />

      {/* Feature 3: Promoted Grad-CAM Visual Evidence (On-Demand CPU Execution) */}
      <GradCamWorkspace
        initialFile={uploadedFile}
        predictions={result.predictions}
        initialClass={initialTargetClass}
        selectedClass={selectedClass}
        onSelectClass={setSelectedClass}
        lockSourceToAnalyzedFile={true}
        onAnalyzeNewImage={onStartNewAnalysis}
      />

      {/* F. Collapsible Returned Timings & Sanitized Technical Metadata */}
      <Card padding="18px">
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
            <Database size={17} style={{ color: 'var(--accent-cyan)' }} />
            <span style={{ fontWeight: 600, fontSize: '0.96rem' }}>
              Technical Details — Model, Runtime, Preprocessing &amp; Metadata
            </span>
          </div>
          {showTechMeta ? <ChevronUp size={17} /> : <ChevronDown size={17} />}
        </button>

        {showTechMeta && (
          <div
            style={{
              marginTop: 14,
              paddingTop: 14,
              borderTop: '1px solid var(--border-subtle)',
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))',
              gap: 12,
              fontSize: '0.81rem',
            }}
          >
            <div style={{ padding: 12, borderRadius: 10, background: 'var(--surface-2)' }}>
              <div style={{ fontWeight: 600, marginBottom: 6, color: 'var(--accent-cyan)' }}>
                Model &amp; Preprocessing
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4, color: 'var(--text-secondary)' }}>
                <div>ID: <span className="mono">{isSaved ? savedResponse?.analysis_id : result.result_id}</span></div>
                <div>Model: <span className="mono">{result.model_name} / {result.model_version}</span></div>
                <div>Transform: <span className="mono">{result.preprocessing_spec}</span></div>
                <div>Semantic Mode: <span className="mono">{result.semantic_eligibility}</span></div>
              </div>
            </div>

            <div style={{ padding: 12, borderRadius: 10, background: 'var(--surface-2)' }}>
              <div style={{ fontWeight: 600, marginBottom: 6, color: 'var(--accent-blue)' }}>
                Measured Server Timings
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4, color: 'var(--text-secondary)' }}>
                <div>Total Pipeline: <span className="mono">{formatMs(result.timings_ms.total_pipeline_ms)}</span></div>
                <div>Validation: <span className="mono">{formatMs(result.timings_ms.validation_ms)}</span></div>
                <div>Phase 2 Preprocess: <span className="mono">{formatMs(result.timings_ms.preprocessing_ms)}</span></div>
                <div>CPU Forward Pass: <span className="mono">{formatMs(result.timings_ms.inference_ms)}</span></div>
              </div>
            </div>

            <div style={{ padding: 12, borderRadius: 10, background: 'var(--surface-2)' }}>
              <div style={{ fontWeight: 600, marginBottom: 6, color: 'var(--status-green)' }}>
                Sanitized Input Telemetry (No PHI)
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4, color: 'var(--text-secondary)' }}>
                <div>Format: <span className="mono">{result.validation_summary.detected_format ?? '—'}</span></div>
                <div>Size: <span className="mono">{formatBytes(result.validation_summary.file_size_bytes)}</span></div>
                <div>
                  Dimensions:{' '}
                  <span className="mono">
                    {result.validation_summary.image_dimensions
                      ? `${result.validation_summary.image_dimensions.width} x ${result.validation_summary.image_dimensions.height}`
                      : '—'}
                  </span>
                </div>
                <div>Screening: <span className="mono">{result.validation_summary.screening_decision ?? '—'}</span></div>
              </div>
            </div>
          </div>
        )}
      </Card>
    </motion.div>
  );
};
