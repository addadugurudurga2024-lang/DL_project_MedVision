import assert from 'node:assert/strict';
import test from 'node:test';
import {
  SUPPORTED_DICOM_TRANSFER_SYNTAXES,
  UPLOAD_FORMAT_SPECS,
} from '../src/constants/inputGuidance.ts';
import {
  DENSENET_ARCHITECTURE_LAYERS,
  OPTIONAL_EXPLAINABILITY_NODE,
  PROJECT_PHASES,
  RESEARCH_WORKFLOW_NODES,
} from '../src/constants/researchData.ts';
import {
  buildClassValidationComparisonRows,
  CANONICAL_TARGET_CLASSES,
  formatValidationCi95,
  formatValidationDecimal,
  formatValidationPrevalencePct,
  getValidationMetricByClass,
  PHASE5_CLASS_VALIDATION_METRICS,
  PHASE5_VALIDATION_METADATA,
  resolveInitialSelectedValidationClass,
} from '../src/constants/validationPerformance.ts';
import { ApiError, isBackendErrorPayload, mapBackendErrorToMessage } from '../src/utils/errorMapper.ts';
import { formatBytes, formatMs, formatScorePercent, getTopPrediction, isDicomFilename } from '../src/utils/formatters.ts';
import {
  canTriggerGradCamGeneration,
  clampGradCamAlpha,
  clampGradCamZoom,
  getAvailableGradCamViewModes,
  getGradCamSourceState,
  getGradCamViewerStatus,
  GRADCAM_ACTIVATION_LEGEND_EXPLANATION,
  GRADCAM_INTERPRETATION_GUIDE,
  GRADCAM_TECHNICAL_DETAILS,
  normalizeGradCamViewMode,
  resolveDefaultGradCamClass,
} from '../src/utils/gradCamState.ts';
import { buildStructuredResearchSummary } from '../src/utils/researchSummary.ts';
import {
  deriveWorkspaceEligibilityPhase,
  evaluateValidationSteps,
  getAnalyzeButtonState,
  getCompactPhase7Summary,
  isAnalyzeActionEnabled,
} from '../src/utils/validationState.ts';

test('errorMapper maps Phase 7 and Phase 8.2 error codes cleanly without tracebacks', () => {
  const msgInd = mapBackendErrorToMessage('SCREENING_INDETERMINATE', 422);
  assert.match(msgInd, /INDETERMINATE/i);

  const msgProj = mapBackendErrorToMessage('UNSUPPORTED_PROJECTION', 422);
  assert.match(msgProj, /frontal/i);

  const msgBusy = mapBackendErrorToMessage('SERVICE_BUSY', 503);
  assert.match(msgBusy, /busy|retry/i);

  const msgCorrupt = mapBackendErrorToMessage('CORRUPT_HISTORY_RECORD', 500);
  assert.match(msgCorrupt, /schema integrity/i);

  const msgExpired = mapBackendErrorToMessage('RESULT_EXPIRED_OR_NOT_FOUND', 404);
  assert.match(msgExpired, /expired/i);

  const err = new ApiError({
    message: 'Internal Traceback should not replace friendly message',
    statusCode: 500,
    errorCode: 'INTERNAL_SERVER_ERROR',
  });
  assert.doesNotMatch(err.userFriendlyMessage, /Traceback/);
});

test('isBackendErrorPayload validates structured BackendError schema', () => {
  assert.equal(
    isBackendErrorPayload({
      status: 'error',
      error_code: 'SERVICE_BUSY',
      message: 'Busy',
      details: {},
      timestamp_utc: '2026-11-30T00:00:00Z',
    }),
    true
  );
  assert.equal(isBackendErrorPayload({ status: 'ok' }), false);
  assert.equal(isBackendErrorPayload(null), false);
});

test('formatters format bytes, latencies, percentages, DICOM extensions, and top predictions', () => {
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(1024 * 1024), '1.00 MB');
  assert.equal(formatMs(450), '450 ms');
  assert.equal(formatMs(1250), '1.25 s');
  assert.equal(formatScorePercent(0.6561), '65.6%');
  assert.equal(isDicomFilename('chest_pa.DCM'), true);
  assert.equal(isDicomFilename('sample.png'), false);

  const top = getTopPrediction([
    { label: 'Cardiomegaly', score: 0.22 },
    { label: 'Effusion', score: 0.68 },
    { label: 'Pneumonia', score: 0.14 },
  ]);
  assert.equal(top?.label, 'Effusion');
});

test('research showcase data preserves verified Phase 0-9 boundaries', () => {
  assert.equal(RESEARCH_WORKFLOW_NODES.length, 7);
  assert.equal(RESEARCH_WORKFLOW_NODES[6]?.id, 'history');
  assert.equal(OPTIONAL_EXPLAINABILITY_NODE.id, 'explain');
  assert.equal(OPTIONAL_EXPLAINABILITY_NODE.isOptionalBranch, true);
  assert.equal(DENSENET_ARCHITECTURE_LAYERS.length, 12);
  assert.equal(DENSENET_ARCHITECTURE_LAYERS[11]?.outputShape, '[B, 4] in (0, 1)');
  const phase9 = PROJECT_PHASES.find((p) => p.id === 'phase-9');
  assert.equal(phase9?.status, 'IN PROGRESS');
  const phase8 = PROJECT_PHASES.find((p) => p.id === 'phase-8');
  assert.equal(phase8?.status, 'VERIFIED');
  assert.equal(phase8?.subStages?.length, 2);
});

test('input guidance contract matches verified limits, transfer syntaxes, and raster policy', () => {
  const png = UPLOAD_FORMAT_SPECS.find((f) => f.id === 'png');
  const dicom = UPLOAD_FORMAT_SPECS.find((f) => f.id === 'dicom');
  assert.equal(png?.maxSizeLabel, '30 MB');
  assert.match(png?.inferenceEligibilityRule ?? '', /Experimental research inference/i);
  assert.equal(dicom?.maxSizeLabel, '50 MB');
  assert.ok(SUPPORTED_DICOM_TRANSFER_SYNTAXES.some((s) => s.uid === '1.2.840.10008.1.2.1'));
});

test('research raster policy enables Run AI Analysis cleanly while preserving UNVERIFIED screening and DICOM fail-closed rules', () => {
  const rasterResearchRes = {
    status: 'success',
    inference_available: true,
    eligibility_status: 'EXPERIMENTAL_RASTER' as const,
    semantic_eligibility: 'UNVERIFIED',
    inference_mode: 'experimental_raster',
    error_code: null,
    reason: 'Raster image passed technical validation.',
    privacy_notice: 'Notice',
    validation_summary: {
      is_valid: true,
      technical_status: 'VALID',
      validation_stage: 'PIPELINE_COMPLETE',
      detected_format: 'png',
      detected_mime_type: 'image/png',
      file_size_bytes: 1024,
      image_dimensions: { width: 224, height: 224 },
      image_mode: 'RGB',
      screening_status: 'INDETERMINATE',
      screening_decision: 'INDETERMINATE',
      screening_reason: 'No OOD classifier',
      is_inference_eligible: false,
      warnings: [],
      evidence_warnings: [],
      sanitized_metadata: {},
    },
  };

  assert.equal(
    deriveWorkspaceEligibilityPhase({
      hasFile: true,
      isValidating: false,
      validationResult: rasterResearchRes,
      apiReachable: true,
    }),
    'experimental_raster'
  );
  assert.equal(
    isAnalyzeActionEnabled({
      hasFile: true,
      modelReady: true,
      isValidating: false,
      isSubmitting: false,
      validationResult: rasterResearchRes,
    }),
    true
  );

  const rasterBtn = getAnalyzeButtonState({
    hasFile: true,
    eligibilityPhase: 'experimental_raster',
    apiReachable: true,
    modelReady: true,
    lifecycle: 'ready',
    isValidating: false,
    isSubmitting: false,
    validationResult: rasterResearchRes,
  });
  assert.equal(rasterBtn.enabled, true);
  assert.equal(rasterBtn.label, 'Run AI Analysis');
  assert.match(rasterBtn.explanation, /Experimental raster inference is enabled/i);

  const rasterSteps = evaluateValidationSteps({
    validationSummary: rasterResearchRes.validation_summary,
    errorCode: null,
    experimentalRasterAllowed: true,
  });
  assert.equal(rasterSteps[0]?.state, 'passed');
  assert.equal(rasterSteps[1]?.state, 'passed');
  assert.equal(rasterSteps[2]?.statusLabel, 'Unverified');
  assert.equal(rasterSteps[3]?.state, 'passed');

  // Incomplete DICOM remains fail-closed
  const incompleteDicomRes = {
    status: 'success',
    inference_available: false,
    eligibility_status: 'INDETERMINATE' as const,
    error_code: 'SCREENING_INDETERMINATE',
    reason: 'DICOM missing chest/view tags',
    privacy_notice: 'Notice',
    validation_summary: {
      ...rasterResearchRes.validation_summary,
      detected_format: 'dicom',
      detected_mime_type: 'application/dicom',
    },
  };
  assert.equal(
    isAnalyzeActionEnabled({
      hasFile: true,
      modelReady: true,
      isValidating: false,
      isSubmitting: false,
      validationResult: incompleteDicomRes,
    }),
    false
  );

  // Eligible DICOM enabled
  const eligibleDicomRes = {
    ...incompleteDicomRes,
    inference_available: true,
    eligibility_status: 'ELIGIBLE' as const,
    error_code: null,
    validation_summary: {
      ...incompleteDicomRes.validation_summary,
      screening_status: 'ACCEPT',
      screening_decision: 'ACCEPT',
      is_inference_eligible: true,
      sanitized_metadata: { modality: 'DX', body_part_examined: 'CHEST', view_position: 'PA' },
    },
  };
  assert.equal(
    isAnalyzeActionEnabled({
      hasFile: true,
      modelReady: true,
      isValidating: false,
      isSubmitting: false,
      validationResult: eligibleDicomRes,
    }),
    true
  );

  const compactRaster = getCompactPhase7Summary({
    eligibilityPhase: 'experimental_raster',
    validationSummary: rasterResearchRes.validation_summary,
  });
  assert.equal(compactRaster.overallLabel, 'Tech Valid');
  assert.equal(compactRaster.eligibilityLabel, 'Semantic Unverified');
});

test('Phase 5.3 validation performance module matches verified report and JSON artifacts', () => {
  assert.equal(PHASE5_VALIDATION_METADATA.datasetSplit, 'Validation');
  assert.equal(PHASE5_VALIDATION_METADATA.checkpointName, 'baseline_epoch1');
  assert.equal(PHASE5_VALIDATION_METADATA.validationImages, 8887);
  assert.equal(PHASE5_VALIDATION_METADATA.validationPatients, 2791);
  assert.equal(PHASE5_VALIDATION_METADATA.macroAuroc, 0.6113);
  assert.equal(PHASE5_VALIDATION_METADATA.macroAp, 0.0637);
  assert.match(PHASE5_VALIDATION_METADATA.testSetStatus, /unaccessed/i);

  assert.deepEqual(
    PHASE5_CLASS_VALIDATION_METRICS.map((item) => item.className),
    [...CANONICAL_TARGET_CLASSES]
  );

  const effusion = getValidationMetricByClass('Effusion');
  assert.ok(effusion);
  assert.equal(effusion.positives, 972);
  assert.equal(effusion.auroc, 0.6561);
  assert.deepEqual(effusion.aurocCi95, [0.6292, 0.6823]);
  assert.equal(effusion.averagePrecision, 0.1683);
  assert.equal(effusion.recallAt050, 0.75);
  assert.equal(effusion.specificityAt050, 0.4763);
  assert.equal(formatValidationPrevalencePct(effusion.prevalencePct), '10.94%');

  const pneumothorax = getValidationMetricByClass('Pneumothorax');
  assert.ok(pneumothorax);
  assert.equal(pneumothorax.positives, 279);
  assert.equal(pneumothorax.auroc, 0.6215);
  assert.deepEqual(pneumothorax.aurocCi95, [0.5685, 0.6702]);
  assert.equal(pneumothorax.averagePrecision, 0.049);
  assert.equal(pneumothorax.recallAt050, 0.3548);
  assert.equal(pneumothorax.specificityAt050, 0.7915);
  assert.equal(formatValidationPrevalencePct(pneumothorax.prevalencePct), '3.14%');

  const cardiomegaly = getValidationMetricByClass('Cardiomegaly');
  assert.ok(cardiomegaly);
  assert.equal(cardiomegaly.positives, 165);
  assert.equal(cardiomegaly.auroc, 0.5864);
  assert.deepEqual(cardiomegaly.aurocCi95, [0.545, 0.634]);
  assert.equal(cardiomegaly.averagePrecision, 0.0251);
  assert.equal(cardiomegaly.recallAt050, 0.5879);
  assert.equal(cardiomegaly.specificityAt050, 0.5656);
  assert.equal(formatValidationPrevalencePct(cardiomegaly.prevalencePct), '1.86%');

  const pneumonia = getValidationMetricByClass('Pneumonia');
  assert.ok(pneumonia);
  assert.equal(pneumonia.positives, 91);
  assert.equal(pneumonia.auroc, 0.581);
  assert.deepEqual(pneumonia.aurocCi95, [0.5255, 0.6347]);
  assert.equal(pneumonia.averagePrecision, 0.0124);
  assert.equal(pneumonia.recallAt050, 0.4725);
  assert.equal(pneumonia.specificityAt050, 0.5936);
  assert.equal(formatValidationPrevalencePct(pneumonia.prevalencePct), '1.02%');

  for (const item of PHASE5_CLASS_VALIDATION_METRICS) {
    assert.equal(item.positives + item.negatives, 8887);
    const computedPct = (item.positives / item.validationTotal) * 100;
    assert.ok(Math.abs(computedPct - item.prevalencePct) < 0.001);
  }
});

test('validation comparison join keeps live prediction scores separate and handles partial/empty predictions', () => {
  const rows = buildClassValidationComparisonRows(
    [
      { label: 'Cardiomegaly', score: 0.8025, raw_logit: 1.402 },
      { label: 'Effusion', score: 0.681, raw_logit: 0.758 },
    ],
    'auroc_desc'
  );

  assert.deepEqual(
    rows.map((r) => r.metric.className),
    ['Effusion', 'Pneumothorax', 'Cardiomegaly', 'Pneumonia']
  );
  assert.equal(rows[0]?.currentImageScore, 0.681);
  assert.equal(rows[0]?.currentImageLogit, 0.758);
  assert.equal(rows[1]?.currentImageScore, null);
  assert.equal(rows[2]?.currentImageScore, 0.8025);

  assert.equal(
    resolveInitialSelectedValidationClass([
      { label: 'Cardiomegaly', score: 0.8025 },
      { label: 'Effusion', score: 0.681 },
    ]),
    'Cardiomegaly'
  );
  assert.equal(resolveInitialSelectedValidationClass([]), 'Effusion');
  assert.equal(formatValidationCi95([0.6292, 0.6823]), '[0.6292, 0.6823]');
  assert.equal(formatValidationDecimal(0.5864), '0.5864');
});

test('Feature 2 deterministic research summary ranks complete outputs, maps validation context, and stays non-diagnostic', () => {
  const preds = [
    { label: 'Cardiomegaly', score: 0.8025, raw_logit: 1.4021, score_type: 'sigmoid' },
    { label: 'Effusion', score: 0.681, raw_logit: 0.7585, score_type: 'sigmoid' },
    { label: 'Pneumonia', score: 0.035, raw_logit: -3.3168, score_type: 'sigmoid' },
    { label: 'Pneumothorax', score: 0.162, raw_logit: -1.6435, score_type: 'sigmoid' },
  ];

  const first = buildStructuredResearchSummary({
    predictions: preds,
    selectedClass: 'Effusion',
    inferenceMode: 'experimental_raster',
  });
  const second = buildStructuredResearchSummary({
    predictions: preds,
    selectedClass: 'Effusion',
    inferenceMode: 'experimental_raster',
  });

  assert.deepEqual(first, second);
  assert.equal(first.completeness, 'complete');
  assert.equal(first.highestOutputs[0]?.label, 'Cardiomegaly');
  assert.equal(first.lowestOutputs[0]?.label, 'Pneumonia');
  assert.deepEqual(
    first.rankedOutputs.map((r) => [r.label, r.rank]),
    [
      ['Cardiomegaly', 1],
      ['Effusion', 2],
      ['Pneumothorax', 3],
      ['Pneumonia', 4],
    ]
  );
  assert.equal(first.focusedClass, 'Effusion');
  assert.equal(first.focusedValidationMetric?.auroc, 0.6561);
  assert.match(first.overviewStatement, /Cardiomegaly.*highest.*Pneumonia.*lowest/i);
  assert.match(
    first.selectionComparisonStatement,
    /Cardiomegaly has the highest numerical output.*while Effusion.*is the currently selected class for validation inspection/i
  );
  assert.match(first.validationContextStatement, /Effusion.*0\.6561/);
  assert.ok(first.notes.some((n) => n.id === 'uncalibrated_scores'));
  assert.ok(first.notes.some((n) => n.id === 'experimental_raster'));
  assert.doesNotMatch(
    first.notes.find((n) => n.id === 'experimental_raster')?.text ?? '',
    /Arbitrary non-radiographs yield meaningless scores/i
  );

  const forbiddenDiagnosticPattern =
    /(confirmed diagnosis|disease detected|patient has|clinically positive|healthy|normal x-ray|\bsafe\b)/i;
  assert.doesNotMatch(first.overviewStatement, forbiddenDiagnosticPattern);
  assert.doesNotMatch(first.validationContextStatement, forbiddenDiagnosticPattern);
  for (const n of first.notes) {
    assert.doesNotMatch(n.text, forbiddenDiagnosticPattern);
  }
});

test('Feature 2 research summary handles ties, missing classes, empty lists, non-finite inputs, and out-of-range scores safely', () => {
  // Tied scores
  const tied = buildStructuredResearchSummary({
    predictions: [
      { label: 'Pneumothorax', score: 0.5, raw_logit: 0, score_type: 'sigmoid' },
      { label: 'Cardiomegaly', score: 0.5, raw_logit: 0, score_type: 'sigmoid' },
      { label: 'Effusion', score: 0.25, raw_logit: -1.1, score_type: 'sigmoid' },
      { label: 'Pneumonia', score: 0.1, raw_logit: -2.2, score_type: 'sigmoid' },
    ],
  });
  assert.equal(tied.hasTies, true);
  assert.equal(tied.highestOutputs.length, 2);
  assert.deepEqual(
    tied.highestOutputs.map((h) => h.label),
    ['Cardiomegaly', 'Pneumothorax']
  );
  assert.equal(tied.rankedOutputs[2]?.rank, 3);
  assert.ok(tied.notes.some((n) => n.id === 'tied_scores'));

  // Missing class + invalid NaN + out-of-range
  const partial = buildStructuredResearchSummary({
    predictions: [
      { label: 'Effusion', score: 1.25, raw_logit: 2.0, score_type: 'sigmoid' },
      { label: 'Pneumonia', score: Number.NaN, raw_logit: 0, score_type: 'sigmoid' },
    ],
  });
  assert.equal(partial.completeness, 'partial');
  assert.equal(partial.rankedOutputs.length, 1);
  assert.equal(partial.hasOutOfRangeScores, true);
  assert.match(partial.rankedOutputs[0]?.scorePercentText ?? '', /out of \[0, 1\]/i);
  assert.deepEqual(partial.missingCanonicalClasses, ['Cardiomegaly', 'Pneumonia', 'Pneumothorax']);
  assert.ok(partial.notes.some((n) => n.id === 'incomplete_outputs'));
  assert.ok(partial.notes.some((n) => n.id === 'out_of_range_scores'));

  // Partial 2-class ranking never implies complete 4-class ranking or zero-imputation
  const partialTwo = buildStructuredResearchSummary({
    predictions: [
      { label: 'Effusion', score: 0.65, raw_logit: 0.6, score_type: 'sigmoid' },
      { label: 'Cardiomegaly', score: 0.35, raw_logit: -0.6, score_type: 'sigmoid' },
    ],
  });
  assert.equal(partialTwo.completeness, 'partial');
  assert.equal(partialTwo.rankedOutputs.length, 2);
  assert.match(partialTwo.overviewStatement, /Partial ranking covers only the 2 valid available outputs/i);
  assert.match(partialTwo.overviewStatement, /never treated as zero/i);
  assert.match(partialTwo.rankedOutputs[0]?.rankLabel ?? '', /2 available/);
  assert.match(partialTwo.rankedOutputs[1]?.rankLabel ?? '', /2 available/);
  assert.ok(
    partialTwo.notes.some(
      (n) =>
        n.id === 'cohort_discrimination_context' &&
        /0\.6561/.test(n.text) &&
        /\[0\.6292, 0\.6823\]/.test(n.text) &&
        !/below 0\.70/i.test(n.text)
    )
  );

  // Unknown class validation fallback
  const unknownClass = buildStructuredResearchSummary({
    predictions: [{ label: 'CustomClass', score: 0.42, raw_logit: -0.3, score_type: 'sigmoid' }],
    selectedClass: 'CustomClass',
  });
  assert.equal(unknownClass.focusedValidationMetric, null);
  assert.match(unknownClass.validationContextStatement, /unavailable/i);

  // Empty list
  const empty = buildStructuredResearchSummary({ predictions: [] });
  assert.equal(empty.completeness, 'unavailable');
  assert.equal(empty.rankedOutputs.length, 0);
  assert.match(empty.overviewStatement, /unavailable/i);
});

test('Feature 3 Grad-CAM state helpers prevent stale class mislabeling, auto-generation, and broken modes', () => {
  const samplePredictions = [
    { label: 'Cardiomegaly', score: 0.32, raw_logit: -0.75, score_type: 'sigmoid' },
    { label: 'Effusion', score: 0.74, raw_logit: 1.05, score_type: 'sigmoid' },
  ];

  // Default class picks highest valid score; falls back safely on empty
  assert.equal(resolveDefaultGradCamClass(samplePredictions), 'Effusion');
  assert.equal(resolveDefaultGradCamClass([]), 'Cardiomegaly');

  // Initial mount idle state -> no overlay yet, zero automatic request trigger
  const idleStatus = getGradCamViewerStatus({
    isLoading: false,
    error: null,
    result: null,
    selectedClass: 'Effusion',
    alpha: 0.4,
  });
  assert.equal(idleStatus.phase, 'idle');
  assert.equal(idleStatus.displayedClassLabel, null);
  assert.match(idleStatus.statusBannerTitle, /No Grad-CAM overlay generated/i);

  // Loading prevents duplicate trigger
  assert.equal(
    canTriggerGradCamGeneration({ hasFile: true, modelReady: true, isLoading: true }),
    false
  );
  assert.equal(
    canTriggerGradCamGeneration({ hasFile: true, modelReady: true, isLoading: false }),
    true
  );

  // Authoritative class label when user switches selected class after generating for Effusion
  const mockExplainResult = {
    status: 'ok',
    target_class: 'Effusion',
    target_class_index: 1,
    target_layer: 'model.features.norm5',
    raw_logit: 1.05,
    model_score: 0.74,
    overlay_image_format: 'png',
    overlay_image_base64: 'AAA',
    image_dimensions: { width: 512, height: 512 },
    cam_statistics: {
      cam_min: 0,
      cam_max: 1,
      cam_mean: 0.2,
      non_zero_spatial_fraction: 0.41,
      alpha_blend_factor: 0.4,
    },
    validation_summary: {
      is_valid: true,
      technical_status: 'VALID',
      validation_stage: 'completed',
      detected_format: 'png',
      detected_mime_type: 'image/png',
      file_size_bytes: 1000,
      image_dimensions: { width: 512, height: 512 },
      image_mode: 'L',
      screening_status: 'UNVERIFIED',
      screening_decision: 'UNVERIFIED',
      screening_reason: null,
      is_inference_eligible: false,
      warnings: [],
      evidence_warnings: [],
      sanitized_metadata: {},
    },
    processing_duration_ms: 980,
    disclaimer: 'Research prototype',
  };

  const switchedStatus = getGradCamViewerStatus({
    isLoading: false,
    error: null,
    result: mockExplainResult,
    selectedClass: 'Cardiomegaly',
    alpha: 0.4,
  });
  assert.equal(switchedStatus.displayedClassLabel, 'Effusion');
  assert.equal(switchedStatus.selectedClass, 'Cardiomegaly');
  assert.equal(switchedStatus.isClassMismatch, true);
  assert.match(switchedStatus.statusBannerTitle, /Showing Effusion.*Cardiomegaly not generated/i);

  // Alpha drift indicator without mislabeling class
  const alphaDriftStatus = getGradCamViewerStatus({
    isLoading: false,
    error: null,
    result: mockExplainResult,
    selectedClass: 'Effusion',
    alpha: 0.7,
  });
  assert.equal(alphaDriftStatus.isClassMismatch, false);
  assert.equal(alphaDriftStatus.isAlphaMismatch, true);

  // Error recovery mapping
  const busyErr = new ApiError({
    message: 'Busy',
    statusCode: 503,
    errorCode: 'SERVICE_BUSY',
  });
  const errStatus = getGradCamViewerStatus({
    isLoading: false,
    error: busyErr,
    result: null,
    selectedClass: 'Effusion',
    alpha: 0.4,
  });
  assert.equal(errStatus.phase, 'error');
  assert.equal(errStatus.recoveryKind, 'retry_generate');

  // Historical record without verified original image: strictly unavailable & blocks arbitrary replacement upload
  const historySource = getGradCamSourceState({
    file: null,
    fromHistoryWithoutFile: true,
    hasOriginalPreview: false,
    isDicom: false,
    lockSourceToAnalyzedFile: true,
  });
  assert.equal(historySource.kind, 'missing_history');
  assert.equal(historySource.hasFile, false);
  assert.equal(historySource.canGenerate, false);
  assert.equal(historySource.canAttachReplacement, false);
  assert.equal(historySource.requiresNewAnalysisWorkflow, true);
  assert.equal(historySource.headline, 'Original image unavailable');
  assert.equal(historySource.attachButtonLabel, 'Analyze Another Image');

  // Even if an unverified replacement File object were passed on a historical-without-file view, generation stays blocked
  const attemptedReplacementFile = { name: 'unrelated_scan.png', size: 1234 } as File;
  const blockedReplacement = getGradCamSourceState({
    file: attemptedReplacementFile,
    fromHistoryWithoutFile: true,
    hasOriginalPreview: true,
    isDicom: false,
    lockSourceToAnalyzedFile: true,
  });
  assert.equal(blockedReplacement.kind, 'missing_history');
  assert.equal(blockedReplacement.canGenerate, false);
  assert.equal(blockedReplacement.canAttachReplacement, false);
  assert.equal(
    canTriggerGradCamGeneration({
      hasFile: true,
      modelReady: true,
      isLoading: false,
      fromHistoryWithoutFile: true,
    }),
    false
  );

  // Fresh verified session file: Grad-CAM allowed on verified file, replacement routed to separate New Analysis workflow
  const lockedSessionRaster = getGradCamSourceState({
    file: attemptedReplacementFile,
    fromHistoryWithoutFile: false,
    hasOriginalPreview: true,
    isDicom: false,
    lockSourceToAnalyzedFile: true,
  });
  assert.equal(lockedSessionRaster.kind, 'raster_attached');
  assert.equal(lockedSessionRaster.canGenerate, true);
  assert.equal(lockedSessionRaster.canAttachReplacement, false);
  assert.equal(lockedSessionRaster.requiresNewAnalysisWorkflow, true);

  // Activation legend clarification explicitly forbids cross-image/cross-class quantitative comparison
  assert.match(
    GRADCAM_ACTIVATION_LEGEND_EXPLANATION,
    /does not measure disease probability, model confidence, severity, or anatomical extent/i
  );
  assert.match(
    GRADCAM_ACTIVATION_LEGEND_EXPLANATION,
    /should not be used for quantitative comparisons across different images or target classes/i
  );

  // Mode gating & clamping
  const dicomModes = getAvailableGradCamViewModes({
    hasOriginalPreview: false,
    hasOverlayResult: true,
  });
  assert.deepEqual(dicomModes, ['overlay', 'side_by_side']);
  assert.equal(normalizeGradCamViewMode('compare', dicomModes), 'overlay');
  assert.equal(clampGradCamAlpha(2.0), 0.95);
  assert.equal(clampGradCamAlpha(0.01), 0.05);
  assert.equal(clampGradCamZoom(4.0), 2.5);
  assert.ok(GRADCAM_INTERPRETATION_GUIDE.length >= 4);
  assert.ok(
    GRADCAM_TECHNICAL_DETAILS.some((d) => /model\.features\.norm5/i.test(d.value))
  );
  assert.ok(GRADCAM_TECHNICAL_DETAILS.some((d) => /7×7|7x7/.test(d.value)));
  assert.match(switchedStatus.statusBannerDetail ?? '', /Generate Grad-CAM for Selected Class/);
});
