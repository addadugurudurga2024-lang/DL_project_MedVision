import React, { useEffect, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileCheck2,
  FolderOpen,
  Lock,
  Maximize,
  Maximize2,
  RefreshCw,
  RotateCcw,
  ScanLine,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  UploadCloud,
  XCircle,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { toast } from 'sonner';
import {
  AnalysisProcessingPanel,
  AnalysisScanBeam,
  PROCESSING_SEQUENCE_LABELS,
} from '../components/analysis/AnalysisProcessingOverlay';
import { AnalysisResultsSection } from '../components/analysis/AnalysisResultsSection';
import { InputGuidancePanel } from '../components/analysis/InputGuidancePanel';
import { Phase7ValidationSteps } from '../components/analysis/Phase7ValidationSteps';
import { Badge, type BadgeTone } from '../components/ui/Badge';
import { Button } from '../components/ui/Button';
import { Card } from '../components/ui/Card';
import { Modal } from '../components/ui/Modal';
import { DisclaimerBanner, ErrorState } from '../components/ui/States';
import { MAX_RASTER_UPLOAD_BYTES, MAX_UPLOAD_BYTES } from '../constants/config';
import { PRIVACY_AND_BURNED_IN_PHI_NOTICE } from '../constants/inputGuidance';
import { useAnalysis } from '../hooks/useAnalysis';
import { useBackendStatus } from '../hooks/useBackendStatus';
import {
  formatBytes,
  isBrowserPreviewableRaster,
  isDicomFilename,
} from '../utils/formatters';
import {
  deriveWorkspaceEligibilityPhase,
  getAnalyzeButtonState,
  getCompactPhase7Summary,
} from '../utils/validationState';

export const NewAnalysisPage: React.FC = () => {
  const prefersReduced = useReducedMotion();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const guidanceAnchorRef = useRef<HTMLDivElement | null>(null);

  const { lifecycle, apiReachable, modelReady, statusMessage, refreshNow, reportServiceBusy } =
    useBackendStatus();
  const {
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
  } = useAnalysis();

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewDecodeFailed, setPreviewDecodeFailed] = useState(false);
  const [clientDims, setClientDims] = useState<{ width: number; height: number } | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [zoom, setZoom] = useState<number>(1);
  const [fitMode, setFitMode] = useState<'fit' | 'actual'>('fit');
  const [fullscreenOpen, setFullscreenOpen] = useState(false);
  const [localFileError, setLocalFileError] = useState<string | null>(null);
  const [activeClientStep, setActiveClientStep] = useState<number>(0);
  const [phase7Expanded, setPhase7Expanded] = useState<boolean>(false);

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
    setPreviewDecodeFailed(false);
    setClientDims(null);
    if (!selectedFile || !isBrowserPreviewableRaster(selectedFile)) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [selectedFile]);

  // Automatically run technical & policy validation when backend becomes reachable with a staged file
  useEffect(() => {
    if (
      selectedFile &&
      apiReachable &&
      !isValidating &&
      !validationResult &&
      !validationError
    ) {
      void validateFile(selectedFile);
    }
  }, [selectedFile, apiReachable, isValidating, validationResult, validationError, validateFile]);

  // Cosmetic processing sequence step rotation while awaiting server response
  useEffect(() => {
    if (!isSubmitting) {
      setActiveClientStep(0);
      return;
    }
    const interval = window.setInterval(() => {
      setActiveClientStep((prev) =>
        prev < PROCESSING_SEQUENCE_LABELS.length - 1 ? prev + 1 : prev
      );
    }, 550);
    return () => window.clearInterval(interval);
  }, [isSubmitting]);

  const handleFileChosen = (file: File | undefined | null) => {
    if (!file) {
      return;
    }
    reset();
    setLocalFileError(null);
    setZoom(1);
    setFitMode('fit');
    setFullscreenOpen(false);
    setPhase7Expanded(false);

    if (file.size === 0) {
      setLocalFileError(
        'Selected file is 0 bytes (empty). Select a non-empty PNG, JPEG, or DICOM (.dcm/.dicom) file.'
      );
      setSelectedFile(null);
      return;
    }

    const isLikelyRaster = isBrowserPreviewableRaster(file) && !isDicomFilename(file.name);
    if (isLikelyRaster && file.size > MAX_RASTER_UPLOAD_BYTES) {
      setLocalFileError(
        `Raster file (${formatBytes(file.size)}) exceeds the 30 MB Phase 7 limit for PNG/JPEG images.`
      );
      setSelectedFile(null);
      return;
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setLocalFileError(
        `File (${formatBytes(file.size)}) exceeds the 50 MB backend upload ceiling.`
      );
      setSelectedFile(null);
      return;
    }

    setSelectedFile(file);
    if (apiReachable) {
      void validateFile(file);
    }
  };

  const handleClear = () => {
    reset();
    setSelectedFile(null);
    setLocalFileError(null);
    setZoom(1);
    setFitMode('fit');
    setFullscreenOpen(false);
    setPhase7Expanded(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const triggerReplaceFile = () => {
    if (!isSubmitting) {
      fileInputRef.current?.click();
    }
  };

  const eligibilityPhase = deriveWorkspaceEligibilityPhase({
    hasFile: Boolean(selectedFile),
    isValidating,
    validationResult,
    validationErrorCode: validationError?.errorCode ?? null,
    apiReachable,
  });

  const analyzeButtonState = getAnalyzeButtonState({
    hasFile: Boolean(selectedFile),
    eligibilityPhase,
    apiReachable,
    modelReady,
    lifecycle,
    isValidating,
    isSubmitting,
    hasResult: Boolean(result),
    hasAnalyzeError: Boolean(error),
    validationResult,
    validationErrorCode: validationError?.errorCode ?? null,
  });

  const handleRun = async () => {
    if (!selectedFile || !analyzeButtonState.enabled) {
      return;
    }
    const analysis = await runAnalysis(selectedFile);
    if (analysis) {
      toast.success('Analysis completed (unsaved temporary result)');
    }
  };

  const handleExplicitSave = async () => {
    const saved = await saveToHistory();
    if (saved) {
      toast.success(`Saved to MongoDB history (${saved.analysis_id})`);
    }
  };

  const activeValidationSummary =
    result?.validation_summary ??
    (error?.details?.validation_summary as typeof validationResult extends infer T
      ? T extends { validation_summary: infer S }
        ? S | undefined
        : undefined
      : never) ??
    validationResult?.validation_summary ??
    null;

  const activeErrorCode =
    error?.errorCode ??
    validationError?.errorCode ??
    validationResult?.error_code ??
    null;

  const displayDimensions = activeValidationSummary?.image_dimensions ?? clientDims;

  const readinessTone: BadgeTone =
    lifecycle === 'ready'
      ? 'green'
      : lifecycle === 'warming_up' || lifecycle === 'connecting' || lifecycle === 'busy' || lifecycle === 'degraded'
        ? 'amber'
        : 'red';

  const readinessLabel =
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

  const phase7Summary = getCompactPhase7Summary({
    eligibilityPhase,
    validationSummary: activeValidationSummary,
    errorCode: activeErrorCode,
  });

  const scrollToGuidance = () => {
    guidanceAnchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <style>{`
        .mv-workspace-review-grid {
          display: grid;
          grid-template-columns: minmax(0, 1.6fr) minmax(300px, 390px);
          gap: 18px;
          align-items: start;
        }
        @media (max-width: 1040px) {
          .mv-workspace-review-grid {
            grid-template-columns: 1fr;
          }
        }
        .mv-dropzone-card:focus-visible {
          outline: 2px solid var(--accent-cyan);
          outline-offset: 2px;
        }
      `}</style>

      {/* Always-mounted file input so Replace Image works from any state */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".dcm,.dicom,.png,.jpg,.jpeg,application/dicom,image/png,image/jpeg"
        onChange={(e) => handleFileChosen(e.target.files?.[0])}
        style={{ display: 'none' }}
        aria-label="Choose chest radiograph or image file"
      />

      {/* A. Header Region */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 14,
          flexWrap: 'wrap',
          padding: '4px 2px',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <h2 style={{ margin: 0, fontSize: '1.45rem', fontWeight: 700, letterSpacing: '-0.02em' }}>
              New X-Ray Analysis
            </h2>
            <Badge tone="violet">Research Prototype</Badge>
          </div>
          <p style={{ margin: '4px 0 0', fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
            Upload a radiograph to preview, run DenseNet-121 research inference, explore Grad-CAM, and explicitly save results to MongoDB.
          </p>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <Badge tone={readinessTone} dot pulse={lifecycle === 'ready' || lifecycle === 'warming_up'}>
            Backend: {readinessLabel}
          </Badge>
          <Badge tone={modelReady ? 'cyan' : 'neutral'} mono>
            {modelReady ? 'DenseNet-121 Ready' : 'Model Standby'}
          </Badge>
        </div>
      </div>

      {localFileError && (
        <ErrorState
          title="File Could Not Be Staged"
          message={localFileError}
          onRetry={triggerReplaceFile}
          retryLabel="Select Another File"
        />
      )}

      {/* B1. EMPTY STATE — Upload Staging Canvas */}
      {!selectedFile ? (
        <>
          <Card padding="0" glass>
            <motion.div
              className="mv-dropzone-card"
              onDragOver={(e) => {
                e.preventDefault();
                if (!isSubmitting) setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                if (!isSubmitting) handleFileChosen(e.dataTransfer.files?.[0]);
              }}
              animate={
                prefersReduced
                  ? undefined
                  : {
                      backgroundColor: isDragging
                        ? 'rgba(94, 231, 242, 0.06)'
                        : 'rgba(11, 18, 32, 0.45)',
                    }
              }
              onClick={triggerReplaceFile}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  triggerReplaceFile();
                }
              }}
              aria-label="Upload area: drop a PNG, JPEG, or DICOM file here or press Enter to browse"
              style={{
                borderRadius: 'var(--radius-lg)',
                border: isDragging
                  ? '1.5px dashed var(--accent-cyan)'
                  : '1.5px dashed rgba(155, 170, 192, 0.28)',
                padding: '48px 24px',
                cursor: 'pointer',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                textAlign: 'center',
                gap: 14,
              }}
            >
              <motion.div
                animate={prefersReduced || !isDragging ? undefined : { y: [-3, 3, -3] }}
                transition={{ repeat: Infinity, duration: 1.3 }}
                style={{
                  width: 60,
                  height: 60,
                  borderRadius: '16px',
                  background: 'var(--accent-cyan-dim)',
                  border: '1px solid rgba(94, 231, 242, 0.34)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: 'var(--accent-cyan)',
                }}
              >
                <UploadCloud size={28} aria-hidden="true" />
              </motion.div>

              <div style={{ maxWidth: 640 }}>
                <div style={{ fontSize: '1.12rem', fontWeight: 600, color: 'var(--text-primary)', marginBottom: 6 }}>
                  {isDragging
                    ? 'Release image to preview & validate'
                    : 'Drag & drop chest X-ray image, or click to browse'}
                </div>
                <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
                  Supports single-frame DICOM (<span className="mono">.dcm</span>, up to 50 MB) and PNG/JPEG images (up to 30 MB) for technical inspection and experimental research inference.
                </p>
              </div>

              <Button
                type="button"
                variant="primary"
                size="md"
                leftIcon={<FolderOpen size={16} />}
                onClick={(e) => {
                  e.stopPropagation();
                  triggerReplaceFile();
                }}
              >
                Browse Files
              </Button>

              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'center', gap: 8, marginTop: 4 }}>
                <Badge tone="cyan">PNG / JPEG &lt;= 30 MB · Research Inference</Badge>
                <Badge tone="blue">Single-Frame Frontal DICOM &lt;= 50 MB</Badge>
                <Badge tone="neutral">Manual Save to MongoDB</Badge>
              </div>
            </motion.div>
          </Card>

          <div
            role="note"
            style={{
              display: 'flex',
              alignItems: 'flex-start',
              gap: 10,
              padding: '11px 14px',
              borderRadius: '12px',
              background: 'rgba(245, 158, 11, 0.07)',
              border: '1px solid rgba(245, 158, 11, 0.25)',
              fontSize: '0.81rem',
              color: '#fde68a',
            }}
          >
            <Lock size={16} style={{ color: 'var(--status-amber)', flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>Privacy &amp; Burned-In Pixel Warning:</strong>{' '}
              {PRIVACY_AND_BURNED_IN_PHI_NOTICE.burnedInWarning}{' '}
              <span style={{ color: 'var(--text-secondary)' }}>
                {PRIVACY_AND_BURNED_IN_PHI_NOTICE.storageBoundary}
              </span>
            </div>
          </div>

          <div ref={guidanceAnchorRef}>
            <InputGuidancePanel />
          </div>
        </>
      ) : result ? (
        /* B3. RESULTS EXPERIENCE (Dedicated Rich View + Explicit Save + Optional Grad-CAM) */
        <>
          <AnalysisResultsSection
            result={result}
            uploadedFile={selectedFile}
            saveStatus={saveStatus}
            savedResponse={savedResponse}
            saveError={saveError}
            onSaveToHistory={() => void handleExplicitSave()}
            onStartNewAnalysis={handleClear}
          />
        </>
      ) : (
        /* B2. IMAGING PREVIEW, VALIDATION & PROCESSING WORKSPACE */
        <>
          <div className="mv-workspace-review-grid">
            {/* Dominant Radiograph Viewing Area */}
            <Card padding="16px" style={{ display: 'flex', flexDirection: 'column', gap: 12, minWidth: 0 }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 12,
                  flexWrap: 'wrap',
                  paddingBottom: 10,
                  borderBottom: '1px solid var(--border-subtle)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
                  <FileCheck2 size={18} style={{ color: 'var(--accent-cyan)', flexShrink: 0 }} />
                  <div style={{ minWidth: 0 }}>
                    <div
                      className="mono"
                      style={{
                        fontSize: '0.88rem',
                        fontWeight: 600,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {selectedFile.name}
                    </div>
                    <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                      <span>{formatBytes(selectedFile.size)}</span>
                      <span>·</span>
                      <span>
                        {activeValidationSummary?.detected_format?.toUpperCase() ??
                          (isDicomFilename(selectedFile.name) ? 'DICOM' : selectedFile.type || 'Unknown')}
                      </span>
                      {displayDimensions && (
                        <>
                          <span>·</span>
                          <span>
                            {displayDimensions.width} x {displayDimensions.height} px
                            {activeValidationSummary?.image_mode ? ` (${activeValidationSummary.image_mode})` : ''}
                          </span>
                        </>
                      )}
                    </div>
                  </div>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={isSubmitting}
                    onClick={triggerReplaceFile}
                    leftIcon={<FolderOpen size={14} />}
                  >
                    Replace Image
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={isSubmitting}
                    onClick={handleClear}
                    leftIcon={<Trash2 size={14} />}
                  >
                    Clear
                  </Button>
                </div>
              </div>

              {previewUrl && !previewDecodeFailed ? (
                <>
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 10,
                      flexWrap: 'wrap',
                    }}
                  >
                    <span style={{ fontSize: '0.77rem', color: 'var(--text-secondary)' }}>
                      Unmodified pixel preview ({fitMode === 'fit' ? 'Fit-to-view' : `${Math.round(zoom * 100)}%`})
                    </span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                      <Button
                        size="sm"
                        variant="ghost"
                        aria-label="Zoom out preview"
                        onClick={() => {
                          setFitMode('actual');
                          setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))));
                        }}
                        leftIcon={<ZoomOut size={14} />}
                      >
                        Out
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        aria-label="Zoom in preview"
                        onClick={() => {
                          setFitMode('actual');
                          setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))));
                        }}
                        leftIcon={<ZoomIn size={14} />}
                      >
                        In
                      </Button>
                      <Button
                        size="sm"
                        variant={fitMode === 'fit' ? 'secondary' : 'ghost'}
                        aria-label="Fit image to viewport"
                        onClick={() => {
                          setFitMode('fit');
                          setZoom(1);
                        }}
                        leftIcon={<Maximize2 size={14} />}
                      >
                        Fit
                      </Button>
                      <Button
                        size="sm"
                        variant={fitMode === 'actual' && zoom === 1 ? 'secondary' : 'ghost'}
                        aria-label="Reset zoom to 100%"
                        onClick={() => {
                          setFitMode('actual');
                          setZoom(1);
                        }}
                        leftIcon={<RotateCcw size={13} />}
                      >
                        Reset
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        aria-label="Open fullscreen image preview"
                        onClick={() => setFullscreenOpen(true)}
                        leftIcon={<Maximize size={14} />}
                      >
                        Fullscreen
                      </Button>
                    </div>
                  </div>

                  <div
                    style={{
                      position: 'relative',
                      minHeight: 380,
                      maxHeight: '64vh',
                      borderRadius: '12px',
                      background: '#050810',
                      border: '1px solid var(--border-subtle)',
                      overflow: 'auto',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      padding: 14,
                    }}
                  >
                    {isSubmitting && <AnalysisScanBeam />}
                    <img
                      src={previewUrl}
                      alt={`Unmodified radiograph preview of ${selectedFile.name}`}
                      onLoad={(e) => {
                        const img = e.currentTarget;
                        if (img.naturalWidth && img.naturalHeight) {
                          setClientDims({ width: img.naturalWidth, height: img.naturalHeight });
                        }
                      }}
                      onError={() => setPreviewDecodeFailed(true)}
                      style={{
                        maxWidth: fitMode === 'fit' ? '100%' : 'none',
                        maxHeight: fitMode === 'fit' ? '58vh' : 'none',
                        width: fitMode === 'actual' ? 'auto' : undefined,
                        height: fitMode === 'actual' ? 'auto' : undefined,
                        transform: fitMode === 'actual' ? `scale(${zoom})` : undefined,
                        transformOrigin: 'center center',
                        objectFit: 'contain',
                        borderRadius: 6,
                      }}
                    />
                  </div>
                </>
              ) : (
                <div
                  style={{
                    position: 'relative',
                    minHeight: 340,
                    borderRadius: '12px',
                    background: '#050810',
                    border: '1px solid var(--border-subtle)',
                    padding: '28px 22px',
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    textAlign: 'center',
                    gap: 12,
                    overflow: 'hidden',
                  }}
                >
                  {isSubmitting && <AnalysisScanBeam />}
                  <FileCheck2 size={34} style={{ color: 'var(--accent-cyan)' }} aria-hidden="true" />
                  <div style={{ maxWidth: 480 }}>
                    <div style={{ fontWeight: 600, fontSize: '0.98rem', color: 'var(--text-primary)', marginBottom: 6 }}>
                      {previewDecodeFailed
                        ? 'Browser Could Not Render Raster Preview'
                        : 'DICOM Binary Stream Staged'}
                    </div>
                    <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                      {previewDecodeFailed
                        ? 'The browser failed to preview this image natively (file may be corrupted or malformed). Backend validation status is shown beside the viewport.'
                        : 'Raw 12/16-bit DICOM pixel buffers do not render natively in HTML <img> tags. The unaltered DICOM bytes are processed safely on the server, and Grad-CAM generates a PNG overlay after analysis.'}
                    </p>
                  </div>
                  {displayDimensions && (
                    <Badge tone="cyan" mono>
                      Backend Decoded Geometry: {displayDimensions.width} x {displayDimensions.height}
                    </Badge>
                  )}
                </div>
              )}

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                  flexWrap: 'wrap',
                  fontSize: '0.74rem',
                  color: 'var(--text-muted)',
                  paddingTop: 2,
                }}
              >
                <span>
                  <strong style={{ color: '#fbbf24' }}>Privacy:</strong> Selected DICOM tags stripped; burned-in pixel PHI is NOT detected/removed.
                </span>
                <span>Bytes sent unmodified · Zero automatic MongoDB save</span>
              </div>
            </Card>

            {/* Docked Analysis Action & Compact Validation Rail */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14, minWidth: 0 }}>
              {isSubmitting ? (
                <AnalysisProcessingPanel
                  activeStepIndex={activeClientStep}
                  onCancel={cancelRequest}
                />
              ) : (
                <Card
                  padding="18px"
                  glow={analyzeButtonState.enabled ? 'cyan' : 'none'}
                  style={{
                    borderColor:
                      eligibilityPhase === 'eligible'
                        ? 'rgba(34, 197, 94, 0.34)'
                        : eligibilityPhase === 'experimental_raster'
                          ? 'rgba(94, 231, 242, 0.32)'
                          : eligibilityPhase === 'rejected' || eligibilityPhase === 'indeterminate'
                            ? 'rgba(239, 68, 68, 0.34)'
                            : undefined,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, marginBottom: 12, flexWrap: 'wrap' }}>
                    <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                      Analysis Execution
                    </span>
                    {eligibilityPhase === 'checking' && <Badge tone="cyan" dot pulse>Validating...</Badge>}
                    {eligibilityPhase === 'eligible' && (
                      <Badge tone="green" dot>
                        <CheckCircle2 size={12} aria-hidden="true" /> Eligible DICOM
                      </Badge>
                    )}
                    {eligibilityPhase === 'experimental_raster' && (
                      <Badge tone="cyan" dot>
                        Research Raster Mode
                      </Badge>
                    )}
                    {eligibilityPhase === 'indeterminate' && (
                      <Badge tone="amber" dot>
                        <ShieldAlert size={12} aria-hidden="true" /> Blocked (DICOM)
                      </Badge>
                    )}
                    {eligibilityPhase === 'rejected' && (
                      <Badge tone="red" dot>
                        <XCircle size={12} aria-hidden="true" /> Rejected
                      </Badge>
                    )}
                    {eligibilityPhase === 'unavailable' && (
                      <Badge tone="neutral">Backend Offline</Badge>
                    )}
                  </div>

                  {/* DICOM Metadata Badges if present */}
                  {eligibilityPhase === 'eligible' && (
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
                      {Boolean(activeValidationSummary?.sanitized_metadata?.modality) && (
                        <Badge tone="cyan" mono>
                          Modality: {String(activeValidationSummary?.sanitized_metadata?.modality)}
                        </Badge>
                      )}
                      {Boolean(activeValidationSummary?.sanitized_metadata?.body_part_examined) && (
                        <Badge tone="cyan" mono>
                          BodyPart: {String(activeValidationSummary?.sanitized_metadata?.body_part_examined)}
                        </Badge>
                      )}
                      {Boolean(activeValidationSummary?.sanitized_metadata?.view_position) && (
                        <Badge tone="cyan" mono>
                          View: {String(activeValidationSummary?.sanitized_metadata?.view_position)}
                        </Badge>
                      )}
                    </div>
                  )}

                  {/* Explicit Rejected/Indeterminate DICOM Alert */}
                  {(eligibilityPhase === 'rejected' || eligibilityPhase === 'indeterminate') && (
                    <div
                      role="alert"
                      style={{
                        marginBottom: 12,
                        padding: '10px 12px',
                        borderRadius: 10,
                        background:
                          eligibilityPhase === 'indeterminate'
                            ? 'rgba(245, 158, 11, 0.08)'
                            : 'rgba(239, 68, 68, 0.08)',
                        border: `1px solid ${
                          eligibilityPhase === 'indeterminate'
                            ? 'rgba(245, 158, 11, 0.3)'
                            : 'rgba(239, 68, 68, 0.3)'
                        }`,
                        fontSize: '0.79rem',
                        color: 'var(--text-primary)',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginBottom: 4, flexWrap: 'wrap' }}>
                        <strong style={{ color: eligibilityPhase === 'indeterminate' ? '#fde68a' : '#fca5a5' }}>
                          {eligibilityPhase === 'indeterminate'
                            ? 'DICOM Screening Indeterminate'
                            : 'Input Rejected'}
                        </strong>
                        {activeErrorCode && <span className="mono">{activeErrorCode}</span>}
                      </div>
                      <span>{validationError?.userFriendlyMessage ?? validationResult?.reason}</span>
                    </div>
                  )}

                  {/* Experimental Raster Notice + Primary Run Action */}
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <Button
                      size="lg"
                      variant="primary"
                      disabled={!analyzeButtonState.enabled}
                      aria-describedby="mv-analyze-disabled-reason"
                      onClick={() => void handleRun()}
                      leftIcon={analyzeButtonState.enabled ? <ScanLine size={18} /> : <ShieldAlert size={17} />}
                      style={{ width: '100%' }}
                    >
                      {analyzeButtonState.label}
                    </Button>

                    <div
                      id="mv-analyze-disabled-reason"
                      aria-live="polite"
                      style={{
                        fontSize: '0.79rem',
                        lineHeight: 1.45,
                        padding: eligibilityPhase === 'experimental_raster' ? '8px 10px' : undefined,
                        borderRadius: eligibilityPhase === 'experimental_raster' ? 9 : undefined,
                        background:
                          eligibilityPhase === 'experimental_raster'
                            ? 'rgba(245, 158, 11, 0.08)'
                            : undefined,
                        border:
                          eligibilityPhase === 'experimental_raster'
                            ? '1px solid rgba(245, 158, 11, 0.25)'
                            : undefined,
                        color:
                          eligibilityPhase === 'experimental_raster'
                            ? '#fde68a'
                            : analyzeButtonState.enabled
                              ? 'var(--accent-cyan)'
                              : eligibilityPhase === 'rejected'
                                ? '#fca5a5'
                                : 'var(--text-secondary)',
                      }}
                    >
                      {analyzeButtonState.explanation}
                    </div>

                    {(eligibilityPhase === 'rejected' || eligibilityPhase === 'indeterminate') && (
                      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={triggerReplaceFile}
                          leftIcon={<FolderOpen size={14} />}
                          style={{ flex: 1 }}
                        >
                          Replace Image
                        </Button>
                        <Button size="sm" variant="ghost" onClick={scrollToGuidance}>
                          Input Requirements
                        </Button>
                      </div>
                    )}

                    {eligibilityPhase === 'unavailable' && (
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() => {
                          void refreshNow();
                          if (selectedFile) void validateFile(selectedFile);
                        }}
                        leftIcon={<RefreshCw size={14} />}
                      >
                        Retry Connection ({statusMessage ? 'Poll' : 'Check'})
                      </Button>
                    )}
                  </div>

                  {wasCancelled && (
                    <div
                      role="status"
                      style={{
                        marginTop: 12,
                        padding: '10px 12px',
                        borderRadius: 10,
                        background: 'var(--status-amber-dim)',
                        border: '1px solid rgba(245, 158, 11, 0.35)',
                        fontSize: '0.79rem',
                        color: '#fde68a',
                      }}
                    >
                      Canceling the request stops the client from waiting for the response. Server-side processing may already have started and may continue.
                    </div>
                  )}

                  {error && (
                    <div style={{ marginTop: 12 }}>
                      <ErrorState
                        title="Analysis Request Failed"
                        message={error.userFriendlyMessage}
                        errorCode={error.errorCode}
                        onRetry={
                          error.errorCode === 'NETWORK_ERROR' || error.errorCode === 'MODEL_NOT_READY'
                            ? () => void refreshNow()
                            : analyzeButtonState.enabled
                              ? () => void handleRun()
                              : undefined
                        }
                        retryLabel={
                          error.errorCode === 'NETWORK_ERROR'
                            ? 'Retry Connection'
                            : error.errorCode === 'MODEL_NOT_READY'
                              ? 'Wait and Refresh Status'
                              : error.errorCode === 'SERVICE_BUSY'
                                ? 'Retry Later'
                                : 'Retry Analysis'
                        }
                      />
                    </div>
                  )}
                </Card>
              )}

              {/* Compact Collapsible Phase 7 Validation & Screening Summary */}
              <Card padding="16px">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8, flexWrap: 'wrap', gap: 8 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <ShieldCheck size={17} style={{ color: 'var(--accent-cyan)', flexShrink: 0 }} />
                    <h3 style={{ margin: 0, fontSize: '0.94rem', fontWeight: 600 }}>
                      Phase 7 Validation &amp; Screening
                    </h3>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                    <Badge tone={phase7Summary.overallTone}>{phase7Summary.overallLabel}</Badge>
                    <Badge tone={analyzeButtonState.enabled ? 'cyan' : 'neutral'}>
                      {phase7Summary.eligibilityLabel}
                    </Badge>
                  </div>
                </div>

                <p style={{ margin: '0 0 10px', fontSize: '0.78rem', color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                  {phase7Summary.shortText}
                </p>

                <button
                  type="button"
                  aria-expanded={phase7Expanded}
                  aria-controls="mv-phase7-breakdown"
                  onClick={() => setPhase7Expanded((prev) => !prev)}
                  style={{
                    width: '100%',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 8,
                    padding: '8px 10px',
                    borderRadius: '9px',
                    background: 'rgba(7, 11, 20, 0.5)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--text-primary)',
                    fontSize: '0.79rem',
                    fontWeight: 600,
                    cursor: 'pointer',
                  }}
                >
                  <span>
                    {phase7Expanded ? 'Hide Validation Breakdown' : 'Show Validation Breakdown'}
                  </span>
                  {phase7Expanded ? (
                    <ChevronUp size={15} aria-hidden="true" />
                  ) : (
                    <ChevronDown size={15} aria-hidden="true" />
                  )}
                </button>

                {phase7Expanded && (
                  <div id="mv-phase7-breakdown" style={{ marginTop: 12 }}>
                    <Phase7ValidationSteps
                      validationSummary={activeValidationSummary}
                      errorCode={activeErrorCode}
                      isChecking={isValidating}
                      backendUnavailable={eligibilityPhase === 'unavailable'}
                      experimentalRasterAllowed={true}
                    />

                    {(activeValidationSummary || validationResult) && (
                      <details style={{ marginTop: 12 }}>
                        <summary
                          style={{
                            cursor: 'pointer',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            fontSize: '0.8rem',
                            fontWeight: 600,
                            color: 'var(--text-secondary)',
                            padding: '6px 2px',
                            listStyle: 'none',
                          }}
                        >
                          <span>Technical Details &amp; Warnings ({activeValidationSummary?.warnings?.length ?? 0})</span>
                          <ChevronDown size={15} aria-hidden="true" />
                        </summary>
                        <div
                          style={{
                            marginTop: 8,
                            padding: '10px 12px',
                            borderRadius: 10,
                            background: 'rgba(7, 11, 20, 0.55)',
                            border: '1px solid var(--border-subtle)',
                            fontSize: '0.75rem',
                            color: 'var(--text-secondary)',
                            display: 'flex',
                            flexDirection: 'column',
                            gap: 6,
                          }}
                        >
                          <div className="mono">
                            stage={activeValidationSummary?.validation_stage ?? '—'} · status=
                            {activeValidationSummary?.technical_status ?? '—'} · screening=
                            {activeValidationSummary?.screening_decision ?? '—'}
                          </div>
                          {activeValidationSummary?.detected_mime_type && (
                            <div className="mono">
                              detected_mime={activeValidationSummary.detected_mime_type}
                            </div>
                          )}
                          {activeValidationSummary?.warnings && activeValidationSummary.warnings.length > 0 && (
                            <ul style={{ margin: '4px 0 0', paddingLeft: 16, display: 'flex', flexDirection: 'column', gap: 3 }}>
                              {activeValidationSummary.warnings.map((w, idx) => (
                                <li key={idx}>{w}</li>
                              ))}
                            </ul>
                          )}
                        </div>
                      </details>
                    )}
                  </div>
                )}
              </Card>
            </div>
          </div>

          <div ref={guidanceAnchorRef}>
            <InputGuidancePanel />
          </div>
        </>
      )}

      <DisclaimerBanner compact />

      <Modal
        isOpen={fullscreenOpen && Boolean(previewUrl) && !previewDecodeFailed}
        onClose={() => setFullscreenOpen(false)}
        title={selectedFile ? `Radiograph Inspection — ${selectedFile.name}` : 'Radiograph Inspection'}
        subtitle={
          displayDimensions
            ? `${displayDimensions.width} x ${displayDimensions.height} px · Unmodified original pixels`
            : 'Unmodified original pixels'
        }
        maxWidth="960px"
      >
        {previewUrl && (
          <div style={{ textAlign: 'center', background: '#050810', borderRadius: 10, padding: 12 }}>
            <img
              src={previewUrl}
              alt={selectedFile ? `Fullscreen preview of ${selectedFile.name}` : 'Fullscreen preview'}
              style={{ maxWidth: '100%', maxHeight: '72vh', objectFit: 'contain', borderRadius: 6 }}
            />
          </div>
        )}
      </Modal>
    </div>
  );
};
