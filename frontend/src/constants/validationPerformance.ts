/**
 * Verified Phase 5.3 validation performance metrics for the DenseNet-121
 * epoch-1 baseline model (`baseline_epoch1`).
 *
 * All metrics are sourced verbatim from:
 * - docs/phase_5_3_comprehensive_model_evaluation_report.md
 * - artifacts/training/phase5/evaluation/per_class_metrics.json
 * - artifacts/training/phase5/evaluation/evaluation_summary.json
 * - artifacts/training/phase5/checkpoint_verification.json
 * - artifacts/training/phase5/reverification_2026_11_05/final_audit_summary.json
 *
 * Official test split (25,596 images) remains strictly unaccessed.
 */

export type ValidationTargetClass =
  | 'Cardiomegaly'
  | 'Effusion'
  | 'Pneumonia'
  | 'Pneumothorax';

export const CANONICAL_TARGET_CLASSES: readonly ValidationTargetClass[] = [
  'Cardiomegaly',
  'Effusion',
  'Pneumonia',
  'Pneumothorax',
] as const;

export interface ClassValidationMetric {
  className: ValidationTargetClass;
  modelOutputIndex: 0 | 1 | 2 | 3;
  positives: number;
  negatives: number;
  validationTotal: number;
  prevalencePct: number;
  auroc: number;
  aurocCi95: readonly [number, number];
  averagePrecision: number;
  apCi95: readonly [number, number];
  operatingThreshold: number;
  recallAt050: number;
  specificityAt050: number;
  f1At050: number;
  tpAt050: number;
  tnAt050: number;
  fpAt050: number;
  fnAt050: number;
  cohortObservation: string;
}

export interface ValidationBenchmarkMetadata {
  architecture: string;
  checkpointName: string;
  checkpointPath: string;
  datasetSplit: 'Validation';
  validationImages: number;
  validationPatients: number;
  classCount: number;
  bootstrapReplicates: number;
  bootstrapUnit: string;
  operatingThreshold: number;
  macroAuroc: number;
  macroAurocCi95: readonly [number, number];
  macroAp: number;
  macroApCi95: readonly [number, number];
  macroRecallAt050: number;
  macroSpecificityAt050: number;
  testSetStatus: string;
  sourceArtifactRef: string;
}

export const PHASE5_VALIDATION_METADATA: ValidationBenchmarkMetadata = {
  architecture: 'DenseNet-121 (weights=None)',
  checkpointName: 'baseline_epoch1',
  checkpointPath: 'artifacts/models/densenet121/baseline_epoch1/best_model.pth',
  datasetSplit: 'Validation',
  validationImages: 8887,
  validationPatients: 2791,
  classCount: 4,
  bootstrapReplicates: 1000,
  bootstrapUnit: 'patient_id',
  operatingThreshold: 0.5,
  macroAuroc: 0.6113,
  macroAurocCi95: [0.575, 0.648],
  macroAp: 0.0637,
  macroApCi95: [0.0535, 0.0763],
  macroRecallAt050: 0.5413,
  macroSpecificityAt050: 0.6067,
  testSetStatus: 'Official test split (25,596 images) completely unaccessed',
  sourceArtifactRef: 'Phase 5.3 Evaluation & Re-Verification Audit (PASS)',
} as const;

/**
 * Per-class held-out validation metrics stored in canonical model output order
 * matching `checkpoint_verification.json` (`Cardiomegaly`, `Effusion`, `Pneumonia`, `Pneumothorax`).
 */
export const PHASE5_CLASS_VALIDATION_METRICS: readonly ClassValidationMetric[] = [
  {
    className: 'Cardiomegaly',
    modelOutputIndex: 0,
    positives: 165,
    negatives: 8722,
    validationTotal: 8887,
    prevalencePct: 1.8566,
    auroc: 0.5864,
    aurocCi95: [0.545, 0.634],
    averagePrecision: 0.0251,
    apCi95: [0.0196, 0.0338],
    operatingThreshold: 0.5,
    recallAt050: 0.5879,
    specificityAt050: 0.5656,
    f1At050: 0.0479,
    tpAt050: 97,
    tnAt050: 4933,
    fpAt050: 3789,
    fnAt050: 68,
    cohortObservation: 'Weak discrimination above chance (1.86% validation prevalence).',
  },
  {
    className: 'Effusion',
    modelOutputIndex: 1,
    positives: 972,
    negatives: 7915,
    validationTotal: 8887,
    prevalencePct: 10.9373,
    auroc: 0.6561,
    aurocCi95: [0.6292, 0.6823],
    averagePrecision: 0.1683,
    apCi95: [0.1426, 0.1964],
    operatingThreshold: 0.5,
    recallAt050: 0.75,
    specificityAt050: 0.4763,
    f1At050: 0.2494,
    tpAt050: 729,
    tnAt050: 3770,
    fpAt050: 4145,
    fnAt050: 243,
    cohortObservation: 'Highest validation AUROC (0.6561) and AP (0.1683) among all 4 classes.',
  },
  {
    className: 'Pneumonia',
    modelOutputIndex: 2,
    positives: 91,
    negatives: 8796,
    validationTotal: 8887,
    prevalencePct: 1.024,
    auroc: 0.581,
    aurocCi95: [0.5255, 0.6347],
    averagePrecision: 0.0124,
    apCi95: [0.0094, 0.0177],
    operatingThreshold: 0.5,
    recallAt050: 0.4725,
    specificityAt050: 0.5936,
    f1At050: 0.0232,
    tpAt050: 43,
    tnAt050: 5221,
    fpAt050: 3575,
    fnAt050: 48,
    cohortObservation: 'Rarest validation class (91 positives; 1.02%), widest AUROC uncertainty.',
  },
  {
    className: 'Pneumothorax',
    modelOutputIndex: 3,
    positives: 279,
    negatives: 8608,
    validationTotal: 8887,
    prevalencePct: 3.1394,
    auroc: 0.6215,
    aurocCi95: [0.5685, 0.6702],
    averagePrecision: 0.049,
    apCi95: [0.0348, 0.0701],
    operatingThreshold: 0.5,
    recallAt050: 0.3548,
    specificityAt050: 0.7915,
    f1At050: 0.0911,
    tpAt050: 99,
    tnAt050: 6813,
    fpAt050: 1795,
    fnAt050: 180,
    cohortObservation: 'Highest specificity @ 0.50 (0.7915) with conservative recall (0.3548).',
  },
] as const;

export const VALIDATION_METRIC_DEFINITIONS = {
  auroc: {
    title: 'AUROC (Area Under ROC Curve)',
    body: 'Measures how well the model ranked positive vs. negative validation radiographs across all thresholds (0.50 = random ranking, 1.00 = perfect ranking). It is a cohort discrimination metric, not accuracy or per-image confidence.',
  },
  ap: {
    title: 'AP (Average Precision) & Low Prevalence',
    body: 'Summarizes precision vs. recall across thresholds. Unlike AUROC, a random baseline equals class prevalence (1.02% for Pneumonia, 10.94% for Effusion), so rare findings naturally show lower AP under extreme class imbalance.',
  },
} as const;

export const VALIDATION_SCIENTIFIC_LIMITATIONS: readonly string[] = [
  'Baseline DenseNet-121 epoch-1 checkpoint trained from scratch (weights=None) achieves modest validation discrimination (Macro AUROC 0.6113).',
  'Validation metrics reflect retrospective NIH ChestX-ray14 validation cohort performance (N = 8,887; 2,791 patients) — not confidence or certainty for the current uploaded image.',
  'Low validation prevalence across rare findings (especially Pneumonia at 1.02% and Cardiomegaly at 1.86%) depresses Average Precision and positive predictive value.',
  'Raw sigmoid outputs are uncalibrated network scores; Recall and Specificity shown above are measured at the fixed 0.50 operating threshold and are intended for research interpretation only.',
] as const;

export interface PredictionLike {
  label: string;
  score: number;
  raw_logit?: number;
}

export interface ClassValidationComparisonRow {
  metric: ClassValidationMetric;
  currentImageScore: number | null;
  currentImageLogit: number | null;
}

export function getValidationMetricByClass(
  className: string
): ClassValidationMetric | undefined {
  return PHASE5_CLASS_VALIDATION_METRICS.find((item) => item.className === className);
}

/**
 * Joins current-image inference outputs with verified Phase 5.3 validation cohort metrics.
 * Kept strictly separated: currentImageScore/raw_logit come from live/saved inference,
 * while benchmark values come exclusively from Phase 5.3 artifacts.
 */
export function buildClassValidationComparisonRows(
  predictions: readonly PredictionLike[],
  sortBy: 'auroc_desc' | 'canonical' = 'auroc_desc'
): ClassValidationComparisonRow[] {
  const byLabel = new Map<string, PredictionLike>();
  for (const pred of predictions) {
    byLabel.set(pred.label, pred);
  }

  const orderedMetrics =
    sortBy === 'auroc_desc'
      ? [...PHASE5_CLASS_VALIDATION_METRICS].sort((a, b) => b.auroc - a.auroc)
      : [...PHASE5_CLASS_VALIDATION_METRICS];

  return orderedMetrics.map((metric) => {
    const match = byLabel.get(metric.className);
    return {
      metric,
      currentImageScore:
        match && typeof match.score === 'number' && Number.isFinite(match.score)
          ? match.score
          : null,
      currentImageLogit:
        match && typeof match.raw_logit === 'number' && Number.isFinite(match.raw_logit)
          ? match.raw_logit
          : null,
    };
  });
}

export function resolveInitialSelectedValidationClass(
  predictions: readonly PredictionLike[]
): ValidationTargetClass {
  let topClass: ValidationTargetClass | null = null;
  let topScore = -Infinity;

  for (const pred of predictions) {
    if (
      (CANONICAL_TARGET_CLASSES as readonly string[]).includes(pred.label) &&
      typeof pred.score === 'number' &&
      Number.isFinite(pred.score) &&
      pred.score > topScore
    ) {
      topScore = pred.score;
      topClass = pred.label as ValidationTargetClass;
    }
  }

  return topClass ?? 'Effusion';
}

export function formatValidationDecimal(value: number, decimals = 4): string {
  return Number.isFinite(value) ? value.toFixed(decimals) : '—';
}

export function formatValidationCi95(ci: readonly [number, number]): string {
  return `[${ci[0].toFixed(4)}, ${ci[1].toFixed(4)}]`;
}

export function formatValidationPrevalencePct(prevalencePct: number): string {
  return Number.isFinite(prevalencePct) ? `${prevalencePct.toFixed(2)}%` : '—';
}
