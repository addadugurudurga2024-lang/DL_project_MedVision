import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Columns2,
  Eye,
  FileUp,
  HelpCircle,
  Info,
  Layers,
  Maximize2,
  RotateCcw,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  SplitSquareHorizontal,
  Trash2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { toast } from 'sonner';
import {
  DEFAULT_EXPLAIN_ALPHA,
  MAX_EXPLAIN_ALPHA,
  MAX_RASTER_UPLOAD_BYTES,
  MAX_UPLOAD_BYTES,
  MIN_EXPLAIN_ALPHA,
  TARGET_CLASSES,
} from '../../constants/config';
import { useBackendStatus } from '../../hooks/useBackendStatus';
import { useExplainability } from '../../hooks/useExplainability';
import type { LabelPrediction, TargetClass } from '../../types/api';
import {
  formatBytes,
  formatMs,
  formatScorePercent,
  isBrowserPreviewableRaster,
  isDicomFilename,
} from '../../utils/formatters';
import {
  canTriggerGradCamGeneration,
  clampGradCamAlpha,
  clampGradCamZoom,
  getAvailableGradCamViewModes,
  getGradCamSourceState,
  getGradCamViewerStatus,
  GRADCAM_ACTIVATION_LEGEND_EXPLANATION,
  GRADCAM_INTERPRETATION_GUIDE,
  GRADCAM_MAX_ZOOM,
  GRADCAM_MIN_ZOOM,
  GRADCAM_SCIENTIFIC_LIMITATION_SUMMARY,
  GRADCAM_TECHNICAL_DETAILS,
  GRADCAM_ZOOM_STEP,
  GradCamViewMode,
  normalizeGradCamViewMode,
} from '../../utils/gradCamState';
import { Badge } from '../ui/Badge';
import { Button } from '../ui/Button';
import { Card } from '../ui/Card';
import { Modal } from '../ui/Modal';
import { ErrorState, LoadingState } from '../ui/States';

export interface GradCamWorkspaceProps {
  initialFile?: File | null;
  predictions?: LabelPrediction[];
  initialClass?: TargetClass;
  selectedClass?: TargetClass;
  onSelectClass?: (cls: TargetClass) => void;
  fromHistoryWithoutFile?: boolean;
  lockSourceToAnalyzedFile?: boolean;
  onAnalyzeNewImage?: () => void;
}

export const GradCamWorkspace: React.FC<GradCamWorkspaceProps> = ({
  initialFile = null,
  predictions = [],
  initialClass = 'Cardiomegaly',
  selectedClass: controlledClass,
  onSelectClass,
  fromHistoryWithoutFile = false,
  lockSourceToAnalyzedFile = false,
  onAnalyzeNewImage,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const { modelReady, refreshNow, reportServiceBusy } = useBackendStatus();
  const { isLoading, result, error, generateExplanation, resetExplanation } =
    useExplainability();

  const [file, setFile] = useState<File | null>(
    fromHistoryWithoutFile ? null : initialFile
  );
  const [originalPreviewUrl, setOriginalPreviewUrl] = useState<string | null>(null);
  const [internalSelectedClass, setInternalSelectedClass] =
    useState<TargetClass>(initialClass);
  const [alpha, setAlpha] = useState<number>(DEFAULT_EXPLAIN_ALPHA);
  const [viewMode, setViewMode] = useState<GradCamViewMode>('overlay');
  const [comparePercent, setComparePercent] = useState<number>(50);
  const [zoom, setZoom] = useState<number>(1);
  const [fullscreenOpen, setFullscreenOpen] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  const [showTechDetails, setShowTechDetails] = useState(false);

  const selectedClass = controlledClass ?? internalSelectedClass;

  const handleClassChange = (cls: TargetClass) => {
    if (onSelectClass) {
      onSelectClass(cls);
    } else {
      setInternalSelectedClass(cls);
    }
  };

  useEffect(() => {
    if (fromHistoryWithoutFile) {
      setFile(null);
      resetExplanation();
    } else if (initialFile) {
      setFile(initialFile);
    }
  }, [initialFile, fromHistoryWithoutFile, resetExplanation]);

  useEffect(() => {
    const inputEl = fileInputRef.current;
    return () => {
      if (inputEl) {
        inputEl.value = '';
      }
    };
  }, []);

  useEffect(() => {
    if (error?.errorCode === 'SERVICE_BUSY') {
      reportServiceBusy(error.userFriendlyMessage);
    }
  }, [error, reportServiceBusy]);

  useEffect(() => {
    if (!file || !isBrowserPreviewableRaster(file) || isDicomFilename(file.name)) {
      setOriginalPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setOriginalPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const overlayDataUri = result
    ? `data:image/png;base64,${result.overlay_image_base64}`
    : null;

  const effectiveFile = fromHistoryWithoutFile ? null : file;
  const isDicom = Boolean(effectiveFile && isDicomFilename(effectiveFile.name));

  const sourceState = useMemo(
    () =>
      getGradCamSourceState({
        file: effectiveFile,
        fromHistoryWithoutFile,
        hasOriginalPreview: Boolean(originalPreviewUrl),
        isDicom,
        lockSourceToAnalyzedFile,
      }),
    [effectiveFile, fromHistoryWithoutFile, originalPreviewUrl, isDicom, lockSourceToAnalyzedFile]
  );

  const viewerStatus = useMemo(
    () =>
      getGradCamViewerStatus({
        isLoading,
        error,
        result,
        selectedClass,
        alpha,
      }),
    [isLoading, error, result, selectedClass, alpha]
  );

  const availableViewModes = useMemo(
    () =>
      getAvailableGradCamViewModes({
        hasOriginalPreview: Boolean(originalPreviewUrl),
        hasOverlayResult: Boolean(overlayDataUri),
      }),
    [originalPreviewUrl, overlayDataUri]
  );

  const activeViewMode = normalizeGradCamViewMode(viewMode, availableViewModes);

  const handleSelectFile = (nextFile: File | undefined | null) => {
    if (!sourceState.canAttachReplacement || !nextFile) return;
    if (nextFile.size === 0) {
      toast.error('Please pick a non-empty file.');
      return;
    }
    const isLikelyRaster =
      isBrowserPreviewableRaster(nextFile) && !isDicomFilename(nextFile.name);
    if (isLikelyRaster && nextFile.size > MAX_RASTER_UPLOAD_BYTES) {
      toast.error('PNG/JPEG raster files cannot exceed 30 MB.');
      return;
    }
    if (nextFile.size > MAX_UPLOAD_BYTES) {
      toast.error('Please pick a non-empty file <= 50 MB.');
      return;
    }
    resetExplanation();
    setZoom(1);
    setComparePercent(50);
    setFile(nextFile);
  };

  const handleClearFile = () => {
    resetExplanation();
    setZoom(1);
    setComparePercent(50);
    setFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleResetVisualization = () => {
    resetExplanation();
    setZoom(1);
    setComparePercent(50);
    setAlpha(DEFAULT_EXPLAIN_ALPHA);
    setViewMode('overlay');
  };

  const canGenerate = canTriggerGradCamGeneration({
    hasFile: Boolean(effectiveFile),
    modelReady,
    isLoading,
    fromHistoryWithoutFile,
  });

  const handleGenerate = async () => {
    if (!effectiveFile || !canGenerate) {
      return;
    }
    const res = await generateExplanation({
      file: effectiveFile,
      targetClass: selectedClass,
      alpha,
    });
    if (res) {
      toast.success(`Grad-CAM generated for ${res.target_class}`);
    }
  };

  const scoreForClass = (cls: string): number | null => {
    const found = predictions.find((p) => p.label.toLowerCase() === cls.toLowerCase());
    return found && typeof found.score === 'number' && Number.isFinite(found.score)
      ? found.score
      : null;
  };

  const triggerRecovery = () => {
    if (viewerStatus.recoveryKind === 'refresh_status') {
      void refreshNow();
    } else if (viewerStatus.recoveryKind === 'retry_generate') {
      void handleGenerate();
    } else if (sourceState.requiresNewAnalysisWorkflow && onAnalyzeNewImage) {
      onAnalyzeNewImage();
    } else if (sourceState.canAttachReplacement) {
      fileInputRef.current?.click();
    }
  };

  return (
    <Card padding="22px" glow="violet">
      {/* Header */}
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          justifyContent: 'space-between',
          gap: 14,
          marginBottom: 16,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ flex: 1, minWidth: 250 }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              marginBottom: 4,
              flexWrap: 'wrap',
            }}
          >
            <Eye size={19} style={{ color: 'var(--accent-violet)' }} />
            <h2 style={{ margin: 0, fontSize: '1.16rem', fontWeight: 700 }}>
              Grad-CAM Visual Evidence
            </h2>
            <Badge tone="violet" mono>
              model.features.norm5
            </Badge>
            <Badge tone={viewerStatus.displayedClassLabel ? 'cyan' : 'neutral'}>
              {viewerStatus.displayedClassLabel
                ? `Displayed: ${viewerStatus.displayedClassLabel}`
                : 'On-Demand · Not Generated'}
            </Badge>
          </div>
          <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
            Explore the spatial regions that contributed to the selected model output.
          </p>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {sourceState.canAttachReplacement && (
            <>
              <input
                ref={fileInputRef}
                type="file"
                accept=".dcm,.dicom,.png,.jpg,.jpeg,application/dicom,image/png,image/jpeg"
                onChange={(e) => handleSelectFile(e.target.files?.[0])}
                style={{ display: 'none' }}
              />
              <Button
                size="sm"
                variant="secondary"
                onClick={() => fileInputRef.current?.click()}
                leftIcon={<FileUp size={14} />}
              >
                {sourceState.attachButtonLabel}
              </Button>
            </>
          )}
          {sourceState.requiresNewAnalysisWorkflow && onAnalyzeNewImage && (
            <Button
              size="sm"
              variant="secondary"
              onClick={onAnalyzeNewImage}
              leftIcon={<FileUp size={14} />}
            >
              {sourceState.attachButtonLabel}
            </Button>
          )}
          {(result || error) && (
            <Button
              size="sm"
              variant="ghost"
              disabled={isLoading}
              onClick={handleResetVisualization}
              leftIcon={<RotateCcw size={14} />}
            >
              Reset Heatmap
            </Button>
          )}
          {effectiveFile && sourceState.canAttachReplacement && (
            <Button
              size="sm"
              variant="ghost"
              disabled={isLoading}
              onClick={handleClearFile}
              leftIcon={<Trash2 size={14} />}
            >
              Clear File
            </Button>
          )}
        </div>
      </div>

      {/* Source Image Availability / Historical Image Integrity Banner */}
      {!effectiveFile && (
        <div
          style={{
            padding: '16px',
            borderRadius: '12px',
            background: fromHistoryWithoutFile
              ? 'rgba(245, 158, 11, 0.08)'
              : 'rgba(167, 139, 250, 0.08)',
            border: fromHistoryWithoutFile
              ? '1px solid rgba(245, 158, 11, 0.32)'
              : '1px solid rgba(167, 139, 250, 0.28)',
            marginBottom: 16,
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
          }}
        >
          <div style={{ flex: 1, minWidth: 240, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600, fontSize: '0.92rem' }}>
              <Info
                size={16}
                style={{
                  color: fromHistoryWithoutFile ? 'var(--status-amber)' : 'var(--accent-violet)',
                  flexShrink: 0,
                }}
              />
              <span>{sourceState.headline}</span>
            </div>
            <p style={{ margin: 0, fontSize: '0.83rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              {sourceState.description}
            </p>
          </div>
          {sourceState.canAttachReplacement ? (
            <Button
              size="sm"
              variant="violet"
              onClick={() => fileInputRef.current?.click()}
              leftIcon={<FileUp size={14} />}
            >
              {sourceState.attachButtonLabel}
            </Button>
          ) : onAnalyzeNewImage ? (
            <Button
              size="sm"
              variant="secondary"
              onClick={onAnalyzeNewImage}
              leftIcon={<FileUp size={14} />}
            >
              {sourceState.attachButtonLabel}
            </Button>
          ) : null}
        </div>
      )}

      {effectiveFile && (
        <div
          style={{
            marginBottom: 16,
            padding: '10px 14px',
            borderRadius: '10px',
            background: 'var(--surface-2)',
            border: '1px solid var(--border-subtle)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            flexWrap: 'wrap',
            fontSize: '0.82rem',
          }}
        >
          <span className="mono">
            Source file: <strong>{effectiveFile.name}</strong> ({formatBytes(effectiveFile.size)})
          </span>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <Badge tone={isDicom ? 'cyan' : 'amber'}>
              {isDicom ? 'DICOM Source' : 'Raster Source'}
            </Badge>
            <Badge tone="neutral" mono>
              POST /api/v1/explain
            </Badge>
          </div>
        </div>
      )}

      <style>{`
        .mv-explain-grid {
          display: grid;
          grid-template-columns: minmax(275px, 0.82fr) minmax(0, 1.18fr);
          gap: 18px;
          align-items: start;
        }
        @media (max-width: 960px) {
          .mv-explain-grid {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      <div className="mv-explain-grid">
        {/* Controls Column */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 15 }}>
          {/* 1. Target Class Selector */}
          <div>
            <div style={{ fontSize: '0.84rem', fontWeight: 600, marginBottom: 8 }}>
              1. Select Target Class
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              {TARGET_CLASSES.map((cls) => {
                const active = selectedClass === cls;
                const s = scoreForClass(cls);
                const isGeneratedForThis = result?.target_class === cls;

                return (
                  <button
                    key={cls}
                    type="button"
                    aria-pressed={active}
                    onClick={() => handleClassChange(cls)}
                    style={{
                      padding: '10px 12px',
                      borderRadius: '10px',
                      textAlign: 'left',
                      cursor: 'pointer',
                      background: active ? 'rgba(167, 139, 250, 0.16)' : 'var(--surface-2)',
                      border: active
                        ? '1px solid rgba(167, 139, 250, 0.72)'
                        : '1px solid var(--border-subtle)',
                      color: 'var(--text-primary)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 4,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                      <span style={{ fontWeight: 600, fontSize: '0.86rem' }}>{cls}</span>
                      {isGeneratedForThis && (
                        <span
                          title="Heatmap currently loaded for this class"
                          style={{
                            width: 7,
                            height: 7,
                            borderRadius: '50%',
                            background: 'var(--accent-cyan)',
                            flexShrink: 0,
                          }}
                        />
                      )}
                    </div>
                    <span
                      className="mono"
                      style={{
                        fontSize: '0.74rem',
                        color: s !== null ? 'var(--accent-cyan)' : 'var(--text-muted)',
                      }}
                    >
                      {s !== null ? `Score ${formatScorePercent(s)}` : 'Target class'}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 2. Overlay Opacity Control */}
          <div
            style={{
              padding: '14px',
              borderRadius: '12px',
              background: 'var(--surface-2)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
              <label
                htmlFor="mv-alpha-slider"
                style={{
                  fontSize: '0.84rem',
                  fontWeight: 600,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 6,
                }}
              >
                <SlidersHorizontal size={14} style={{ color: 'var(--accent-violet)' }} />
                <span>2. Overlay Opacity (Alpha)</span>
              </label>
              <span className="mono" style={{ fontWeight: 700, color: 'var(--accent-violet)' }}>
                {alpha.toFixed(2)}
              </span>
            </div>
            <input
              id="mv-alpha-slider"
              type="range"
              min={MIN_EXPLAIN_ALPHA}
              max={MAX_EXPLAIN_ALPHA}
              step={0.05}
              value={alpha}
              onChange={(e) => setAlpha(clampGradCamAlpha(Number(e.target.value)))}
              style={{ width: '100%', accentColor: '#a78bfa', cursor: 'pointer' }}
            />
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                fontSize: '0.73rem',
                color: 'var(--text-muted)',
                marginTop: 4,
              }}
            >
              <span>{MIN_EXPLAIN_ALPHA} (subtle)</span>
              <span>{DEFAULT_EXPLAIN_ALPHA.toFixed(2)} default</span>
              <span>{MAX_EXPLAIN_ALPHA} (strong)</span>
            </div>
            <p style={{ margin: '8px 0 0', fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
              Adjusts visualization blend intensity only; model prediction scores never change.
            </p>
          </div>

          {/* 3. Explicit On-Demand Generation CTA */}
          <div>
            <div
              className="mono"
              style={{
                fontSize: '0.75rem',
                color: 'var(--text-secondary)',
                marginBottom: 6,
              }}
            >
              Selected Class: <strong style={{ color: 'var(--accent-violet)' }}>{selectedClass}</strong>
            </div>
            <Button
              size="lg"
              variant="violet"
              isLoading={isLoading}
              disabled={!canGenerate}
              onClick={() => void handleGenerate()}
              leftIcon={<Sparkles size={17} />}
              style={{ width: '100%' }}
            >
              {isLoading
                ? `Computing Grad-CAM (${selectedClass})...`
                : 'Generate Grad-CAM for Selected Class'}
            </Button>
          </div>

          {!modelReady && (
            <div style={{ fontSize: '0.8rem', color: 'var(--status-amber)' }}>
              DenseNet-121 backend model must be Ready before generating Grad-CAM overlays.
            </div>
          )}

          {/* 4. Scientific Limitation Notice + Expandable Interpretation Guide & Technical Details */}
          <div
            style={{
              padding: '13px 14px',
              borderRadius: '12px',
              background: 'rgba(245, 158, 11, 0.06)',
              border: '1px solid rgba(245, 158, 11, 0.22)',
              fontSize: '0.8rem',
              color: 'var(--text-secondary)',
            }}
          >
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                fontWeight: 700,
                color: 'var(--status-amber)',
                marginBottom: 6,
              }}
            >
              <ShieldAlert size={14} />
              <span>Model Attribution Scope Notice</span>
            </div>
            <p style={{ margin: '0 0 10px', lineHeight: 1.5 }}>
              {GRADCAM_SCIENTIFIC_LIMITATION_SUMMARY}
            </p>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <button
                type="button"
                aria-expanded={showGuide}
                onClick={() => setShowGuide((v) => !v)}
                style={{
                  width: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 8,
                  padding: '7px 10px',
                  borderRadius: 8,
                  background: 'var(--surface-1)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--text-primary)',
                  fontSize: '0.78rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <HelpCircle size={13} color="var(--accent-cyan)" />
                  How to interpret this visualization
                </span>
                {showGuide ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
              </button>

              {showGuide && (
                <ul
                  style={{
                    margin: '2px 0 4px',
                    paddingLeft: 18,
                    display: 'grid',
                    gap: 5,
                    fontSize: '0.76rem',
                    lineHeight: 1.48,
                    color: 'var(--text-secondary)',
                  }}
                >
                  {GRADCAM_INTERPRETATION_GUIDE.map((item) => (
                    <li key={item.title}>
                      <strong style={{ color: 'var(--text-primary)' }}>{item.title}: </strong>
                      <span>{item.detail}</span>
                    </li>
                  ))}
                </ul>
              )}

              <button
                type="button"
                aria-expanded={showTechDetails}
                onClick={() => setShowTechDetails((v) => !v)}
                style={{
                  width: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 8,
                  padding: '7px 10px',
                  borderRadius: 8,
                  background: 'var(--surface-1)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--text-primary)',
                  fontSize: '0.78rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <Layers size={13} color="var(--accent-violet)" />
                  Technical Visualization Details
                </span>
                {showTechDetails ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
              </button>

              {showTechDetails && (
                <div
                  style={{
                    marginTop: 2,
                    padding: '9px 11px',
                    borderRadius: 8,
                    background: 'var(--bg-secondary)',
                    border: '1px solid var(--border-subtle)',
                    display: 'grid',
                    gap: 6,
                    fontSize: '0.75rem',
                  }}
                >
                  {GRADCAM_TECHNICAL_DETAILS.map((row) => (
                    <div key={row.label}>
                      <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>{row.label}: </span>
                      <span style={{ color: 'var(--text-secondary)' }}>{row.value}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Viewer Column */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {error && (
            <ErrorState
              title="Grad-CAM Generation Failed"
              message={error.userFriendlyMessage}
              errorCode={error.errorCode}
              onRetry={triggerRecovery}
              retryLabel={viewerStatus.recoveryLabel ?? 'Retry Request'}
            >
              {(error.errorCode === 'SCREENING_INDETERMINATE' ||
                error.errorCode === 'UNSUPPORTED_PROJECTION') && (
                <p style={{ margin: 0, fontSize: '0.8rem', color: '#fde68a' }}>
                  Grad-CAM enforces the exact same fail-closed Phase 7 screening gate as inference:
                  attach an eligible single-frame frontal chest DICOM (
                  <span className="mono">CR/DX/RG</span>, <span className="mono">CHEST</span>,{' '}
                  <span className="mono">PA/AP</span>).
                </p>
              )}
            </ErrorState>
          )}

          {/* Authoritative Displayed Class / Pending Class Status Strip */}
          {!isLoading && (viewerStatus.isClassMismatch || viewerStatus.isAlphaMismatch) && (
            <div
              role="status"
              style={{
                padding: '10px 13px',
                borderRadius: 10,
                background: 'rgba(245, 158, 11, 0.1)',
                border: '1px solid rgba(245, 158, 11, 0.35)',
                fontSize: '0.81rem',
                color: '#fde68a',
              }}
            >
              <div style={{ fontWeight: 700 }}>{viewerStatus.statusBannerTitle}</div>
              {viewerStatus.statusBannerDetail && (
                <div style={{ marginTop: 3, color: 'var(--text-secondary)' }}>
                  {viewerStatus.statusBannerDetail}
                </div>
              )}
            </div>
          )}

          {isLoading ? (
            <LoadingState
              title={`Computing ${selectedClass} Grad-CAM on CPU...`}
              description="Running Phase 7 validation, forward pass, and backward gradient hooks on model.features.norm5 (~1.1s typical)."
              rows={5}
            />
          ) : !result ? (
            <div
              style={{
                minHeight: 360,
                borderRadius: '14px',
                border: '1px dashed var(--border-strong)',
                background: 'rgba(7, 11, 20, 0.45)',
                display: 'grid',
                gridTemplateColumns: originalPreviewUrl ? 'repeat(auto-fit, minmax(220px, 1fr))' : '1fr',
                gap: 16,
                padding: 18,
                alignItems: 'center',
              }}
            >
              {originalPreviewUrl && (
                <div
                  style={{
                    height: 310,
                    borderRadius: 10,
                    background: '#050810',
                    border: '1px solid var(--border-subtle)',
                    padding: 10,
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'space-between',
                    gap: 8,
                  }}
                >
                  <div
                    style={{
                      flex: 1,
                      minHeight: 0,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                    }}
                  >
                    <img
                      src={originalPreviewUrl}
                      alt="Original attached radiograph"
                      style={{
                        maxWidth: '100%',
                        maxHeight: '100%',
                        objectFit: 'contain',
                        borderRadius: 6,
                      }}
                    />
                  </div>
                  <div
                    className="mono"
                    style={{
                      fontSize: 11,
                      color: 'var(--text-muted)',
                      textAlign: 'center',
                    }}
                  >
                    Original Image Preview (In-Memory)
                  </div>
                </div>
              )}

              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  textAlign: 'center',
                  gap: 10,
                  padding: '12px 16px',
                }}
              >
                <AlertCircle size={26} style={{ color: 'var(--accent-violet)' }} />
                <div style={{ fontWeight: 600 }}>{viewerStatus.statusBannerTitle}</div>
                <p
                  style={{
                    margin: 0,
                    maxWidth: 360,
                    fontSize: '0.84rem',
                    color: 'var(--text-secondary)',
                    lineHeight: 1.5,
                  }}
                >
                  {sourceState.hasFile
                    ? `Select a target class above and click Generate Grad-CAM for Selected Class (${selectedClass}).`
                    : sourceState.description}
                </p>
              </div>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              {/* Toolbar */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 8,
                  flexWrap: 'wrap',
                }}
              >
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  {availableViewModes.includes('overlay') && (
                    <Button
                      size="sm"
                      variant={activeViewMode === 'overlay' ? 'violet' : 'ghost'}
                      onClick={() => setViewMode('overlay')}
                      leftIcon={<Layers size={14} />}
                    >
                      Overlay
                    </Button>
                  )}
                  {availableViewModes.includes('side_by_side') && (
                    <Button
                      size="sm"
                      variant={activeViewMode === 'side_by_side' ? 'violet' : 'ghost'}
                      onClick={() => setViewMode('side_by_side')}
                      leftIcon={<Columns2 size={14} />}
                    >
                      Side-by-Side
                    </Button>
                  )}
                  {availableViewModes.includes('compare') && (
                    <Button
                      size="sm"
                      variant={activeViewMode === 'compare' ? 'violet' : 'ghost'}
                      onClick={() => setViewMode('compare')}
                      leftIcon={<SplitSquareHorizontal size={14} />}
                    >
                      Compare Slider
                    </Button>
                  )}
                </div>

                <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={zoom <= GRADCAM_MIN_ZOOM}
                    onClick={() => setZoom((z) => clampGradCamZoom(z - GRADCAM_ZOOM_STEP))}
                    leftIcon={<ZoomOut size={13} />}
                  >
                    Out
                  </Button>
                  <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', minWidth: 40, textAlign: 'center' }}>
                    {Math.round(zoom * 100)}%
                  </span>
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={zoom >= GRADCAM_MAX_ZOOM}
                    onClick={() => setZoom((z) => clampGradCamZoom(z + GRADCAM_ZOOM_STEP))}
                    leftIcon={<ZoomIn size={13} />}
                  >
                    In
                  </Button>
                  {zoom !== 1 && (
                    <Button size="sm" variant="ghost" onClick={() => setZoom(1)}>
                      100%
                    </Button>
                  )}
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => setFullscreenOpen(true)}
                    leftIcon={<Maximize2 size={13} />}
                  >
                    Fullscreen
                  </Button>
                </div>
              </div>

              {/* Render View */}
              {activeViewMode === 'overlay' && overlayDataUri && (
                <div
                  style={{
                    height: 390,
                    borderRadius: '12px',
                    background: '#050810',
                    border: '1px solid rgba(167, 139, 250, 0.35)',
                    overflow: 'auto',
                    display: 'flex',
                    alignItems: zoom === 1 ? 'center' : 'flex-start',
                    justifyContent: zoom === 1 ? 'center' : 'flex-start',
                    padding: 12,
                    position: 'relative',
                  }}
                >
                  <img
                    src={overlayDataUri}
                    alt={`Grad-CAM overlay for ${result.target_class}`}
                    style={{
                      width: zoom === 1 ? 'auto' : `${zoom * 100}%`,
                      maxWidth: zoom === 1 ? '100%' : 'none',
                      maxHeight: zoom === 1 ? '100%' : 'none',
                      height: 'auto',
                      objectFit: 'contain',
                      borderRadius: 8,
                    }}
                  />
                </div>
              )}

              {activeViewMode === 'side_by_side' && overlayDataUri && (
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                    gap: 12,
                  }}
                >
                  <div
                    style={{
                      height: 340,
                      borderRadius: '12px',
                      background: '#050810',
                      border: '1px solid var(--border-subtle)',
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent: 'space-between',
                      padding: 10,
                      gap: 6,
                    }}
                  >
                    <div
                      style={{
                        flex: 1,
                        minHeight: 0,
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        textAlign: 'center',
                      }}
                    >
                      {originalPreviewUrl ? (
                        <img
                          src={originalPreviewUrl}
                          alt="Original uploaded radiograph"
                          style={{
                            maxWidth: '100%',
                            maxHeight: '100%',
                            objectFit: 'contain',
                            borderRadius: 6,
                          }}
                        />
                      ) : (
                        <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', padding: 10 }}>
                          <strong style={{ color: 'var(--text-primary)' }}>Raw DICOM Original</strong>
                          <p style={{ marginTop: 6, marginBottom: 0 }}>
                            Browser &lt;img&gt; cannot decode raw 16-bit DICOM pixel buffers; the
                            composite on the right renders the VOI-LUT decoded chest radiograph blended with Grad-CAM.
                          </p>
                        </div>
                      )}
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', textAlign: 'center' }}>
                      Original X-ray
                    </div>
                  </div>

                  <div
                    style={{
                      height: 340,
                      borderRadius: '12px',
                      background: '#050810',
                      border: '1px solid rgba(167, 139, 250, 0.35)',
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent: 'space-between',
                      padding: 10,
                      gap: 6,
                    }}
                  >
                    <div
                      style={{
                        flex: 1,
                        minHeight: 0,
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                      }}
                    >
                      <img
                        src={overlayDataUri}
                        alt={`Grad-CAM overlay for ${result.target_class}`}
                        style={{
                          maxWidth: '100%',
                          maxHeight: '100%',
                          objectFit: 'contain',
                          borderRadius: 6,
                        }}
                      />
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: 'var(--accent-violet)', textAlign: 'center' }}>
                      Grad-CAM Overlay ({result.target_class})
                    </div>
                  </div>
                </div>
              )}

              {activeViewMode === 'compare' && originalPreviewUrl && overlayDataUri && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <div
                    style={{
                      position: 'relative',
                      height: 370,
                      borderRadius: '12px',
                      background: '#050810',
                      border: '1px solid var(--border-subtle)',
                      overflow: 'hidden',
                      userSelect: 'none',
                    }}
                  >
                    <img
                      src={originalPreviewUrl}
                      alt="Original input base"
                      style={{
                        position: 'absolute',
                        inset: 0,
                        width: '100%',
                        height: '100%',
                        objectFit: 'contain',
                      }}
                    />
                    <div
                      style={{
                        position: 'absolute',
                        inset: 0,
                        clipPath: `inset(0 ${100 - comparePercent}% 0 0)`,
                      }}
                    >
                      <img
                        src={overlayDataUri}
                        alt={`Grad-CAM overlay clipped ${comparePercent}%`}
                        style={{
                          width: '100%',
                          height: '100%',
                          objectFit: 'contain',
                        }}
                      />
                    </div>
                    <div
                      aria-hidden="true"
                      style={{
                        position: 'absolute',
                        top: 0,
                        bottom: 0,
                        left: `${comparePercent}%`,
                        width: 2,
                        background: '#5ee7f2',
                        boxShadow: '0 0 12px #5ee7f2',
                      }}
                    />
                    <span
                      className="mono"
                      style={{
                        position: 'absolute',
                        top: 10,
                        left: 10,
                        fontSize: 10.5,
                        padding: '3px 7px',
                        borderRadius: 6,
                        background: 'rgba(11, 18, 32, 0.86)',
                        color: 'var(--accent-violet)',
                        border: '1px solid rgba(167, 139, 250, 0.35)',
                      }}
                    >
                      {result.target_class} Overlay
                    </span>
                    <span
                      className="mono"
                      style={{
                        position: 'absolute',
                        top: 10,
                        right: 10,
                        fontSize: 10.5,
                        padding: '3px 7px',
                        borderRadius: 6,
                        background: 'rgba(11, 18, 32, 0.86)',
                        color: 'var(--text-secondary)',
                        border: '1px solid var(--border-subtle)',
                      }}
                    >
                      Original
                    </span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                      Overlay Split
                    </span>
                    <input
                      type="range"
                      aria-label="Comparison split slider"
                      min={0}
                      max={100}
                      value={comparePercent}
                      onChange={(e) => setComparePercent(Number(e.target.value))}
                      style={{ flex: 1, accentColor: '#5ee7f2' }}
                    />
                    <span className="mono" style={{ fontSize: '0.78rem' }}>
                      {comparePercent}%
                    </span>
                  </div>
                </div>
              )}

              {/* Spatial Activation Intensity Legend */}
              <div
                style={{
                  padding: '11px 13px',
                  borderRadius: 10,
                  background: 'var(--surface-1)',
                  border: '1px solid var(--border-subtle)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 8,
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 10,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, flex: 1, minWidth: 220 }}>
                    <span style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-primary)', whiteSpace: 'nowrap' }}>
                      Activation Scale ({result.target_class}):
                    </span>
                    <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>Low</span>
                    <div
                      aria-hidden="true"
                      style={{
                        flex: 1,
                        height: 8,
                        borderRadius: 999,
                        background:
                          'linear-gradient(90deg, #1d4ed8 0%, #06b6d4 35%, #facc15 70%, #ef4444 100%)',
                      }}
                    />
                    <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>High</span>
                  </div>
                </div>
                <p style={{ margin: 0, fontSize: '0.76rem', color: 'var(--text-secondary)', lineHeight: 1.48 }}>
                  {GRADCAM_ACTIVATION_LEGEND_EXPLANATION}
                </p>
              </div>

              {/* CAM Telemetry Cards (non_zero_spatial_fraction omitted: 7x7 >0 heuristic lacks magnitude threshold/clinical validation) */}
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
                  gap: 8,
                }}
              >
                <div style={{ padding: '10px 12px', borderRadius: 10, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                    Displayed Class ({result.target_class})
                  </div>
                  <div className="mono" style={{ fontWeight: 700, color: 'var(--accent-cyan)' }}>
                    {formatScorePercent(result.model_score)}
                  </div>
                </div>
                <div style={{ padding: '10px 12px', borderRadius: 10, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Raw Logit</div>
                  <div className="mono" style={{ fontWeight: 600 }}>{result.raw_logit.toFixed(4)}</div>
                </div>
                <div style={{ padding: '10px 12px', borderRadius: 10, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Runtime</div>
                  <div className="mono" style={{ fontWeight: 600 }}>{formatMs(result.processing_duration_ms)}</div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Fullscreen Image Modal */}
      <Modal
        isOpen={fullscreenOpen && Boolean(overlayDataUri)}
        onClose={() => setFullscreenOpen(false)}
        title={`Grad-CAM Overlay — ${result?.target_class ?? ''}`}
        subtitle={`Displayed class: ${result?.target_class ?? 'None'} · Target layer: ${result?.target_layer ?? 'model.features.norm5'} · Alpha: ${result?.cam_statistics.alpha_blend_factor ?? alpha}`}
        maxWidth="920px"
      >
        {overlayDataUri && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12, textAlign: 'center' }}>
            {viewerStatus.isClassMismatch && result && (
              <div
                role="status"
                style={{
                  padding: '9px 12px',
                  borderRadius: 8,
                  background: 'rgba(245, 158, 11, 0.12)',
                  border: '1px solid rgba(245, 158, 11, 0.36)',
                  fontSize: '0.8rem',
                  color: '#fde68a',
                  textAlign: 'left',
                }}
              >
                <strong>Displayed class notice:</strong> This overlay was generated for{' '}
                <strong>{result.target_class}</strong> (selected target class is currently{' '}
                <strong>{selectedClass}</strong>, not yet generated).
              </div>
            )}
            <img
              src={overlayDataUri}
              alt={`Fullscreen Grad-CAM overlay for ${result?.target_class}`}
              style={{ maxWidth: '100%', maxHeight: '72vh', borderRadius: 10, margin: '0 auto' }}
            />
          </div>
        )}
      </Modal>
    </Card>
  );
};
