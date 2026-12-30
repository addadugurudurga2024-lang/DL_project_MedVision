/**
 * Deterministic, rule-based Research Summary engine (Feature 2).
 *
 * Pure TypeScript functions that summarize:
 * - Current image DenseNet-121 sigmoid outputs & numerical ranking
 * - Phase 5.3 validation cohort context for the focused/top class (reused from Feature 1)
 * - Condition-driven research interpretation notes & safeguards
 *
 * Strictly zero LLM calls, zero clinical diagnosis rules, zero metric duplication.
 */

import {
  CANONICAL_TARGET_CLASSES,
  type ClassValidationMetric,
  formatValidationCi95,
  formatValidationDecimal,
  formatValidationPrevalencePct,
  getValidationMetricByClass,
  PHASE5_VALIDATION_METADATA,
  type ValidationTargetClass,
} from '../constants/validationPerformance.ts';
import type { LabelPrediction } from '../types/api';

/**
 * Threshold within which two sigmoid scores are treated as numerically tied.
 */
export const SCORE_TIE_EPSILON = 1e-6;

/**
 * Explicit cohort prevalence threshold (%) below which class-imbalance context
 * is highlighted for rare findings in the NIH validation cohort.
 */
export const LOW_PREVALENCE_PCT_THRESHOLD = 5.0;

export type OutputCompleteness = 'complete' | 'partial' | 'unavailable';

export interface RankedModelOutput {
  label: string;
  isCanonicalClass: boolean;
  score: number;
  scorePercentText: string;
  rawLogit: number | null;
  rank: number;
  rankLabel: string;
  isTied: boolean;
  tiedWithLabels: string[];
  isHighest: boolean;
  isLowest: boolean;
  isOutOfRange: boolean;
}

export interface ResearchSummaryNote {
  id:
    | 'incomplete_outputs'
    | 'out_of_range_scores'
    | 'tied_scores'
    | 'selected_class_focus'
    | 'uncalibrated_scores'
    | 'cohort_discrimination_context'
    | 'low_validation_prevalence'
    | 'early_checkpoint'
    | 'experimental_raster';
  severity: 'info' | 'caution';
  title: string;
  text: string;
}

export interface StructuredResearchSummaryData {
  completeness: OutputCompleteness;
  totalInputsReceived: number;
  evaluatedCanonicalCount: number;
  expectedClassCount: number;
  missingCanonicalClasses: ValidationTargetClass[];
  invalidOrDroppedLabels: string[];
  hasOutOfRangeScores: boolean;
  hasTies: boolean;
  rankedOutputs: RankedModelOutput[];
  highestOutputs: RankedModelOutput[];
  lowestOutputs: RankedModelOutput[];
  focusedClass: string | null;
  focusedOutput: RankedModelOutput | null;
  focusedValidationMetric: ClassValidationMetric | null;
  overviewStatement: string;
  selectionComparisonStatement: string;
  validationContextStatement: string;
  notes: ResearchSummaryNote[];
}

export interface BuildResearchSummaryOptions {
  predictions: readonly LabelPrediction[];
  selectedClass?: string | null;
  inferenceMode?: string | null;
  checkpointName?: string | null;
}

function formatPct(score: number): string {
  return `${(score * 100).toFixed(1)}%`;
}

function canonicalOrderIndex(label: string): number {
  const idx = (CANONICAL_TARGET_CLASSES as readonly string[]).indexOf(label);
  return idx === -1 ? Number.MAX_SAFE_INTEGER : idx;
}

function formatClassList(labels: readonly string[]): string {
  if (labels.length === 0) return '';
  if (labels.length === 1) return labels[0];
  if (labels.length === 2) return `${labels[0]} and ${labels[1]}`;
  return `${labels.slice(0, -1).join(', ')}, and ${labels[labels.length - 1]}`;
}

export function buildStructuredResearchSummary(
  options: BuildResearchSummaryOptions
): StructuredResearchSummaryData {
  const {
    predictions,
    selectedClass = null,
    inferenceMode = null,
    checkpointName = PHASE5_VALIDATION_METADATA.checkpointName,
  } = options;

  const expectedClassCount = CANONICAL_TARGET_CLASSES.length;
  const totalInputsReceived = predictions.length;

  const validByLabel = new Map<string, LabelPrediction>();
  const invalidOrDroppedLabels: string[] = [];

  for (const pred of predictions) {
    const label = typeof pred?.label === 'string' ? pred.label.trim() : '';
    if (!label) {
      invalidOrDroppedLabels.push('(unnamed output)');
      continue;
    }
    if (typeof pred.score !== 'number' || !Number.isFinite(pred.score)) {
      invalidOrDroppedLabels.push(label);
      continue;
    }
    // Keep last or first finite record cleanly — ignore duplicates only if lower? Better: keep first seen per label cleanly.
    if (!validByLabel.has(label)) {
      validByLabel.set(label, { ...pred, label });
    }
  }

  const validList = Array.from(validByLabel.values());

  // Determine missing canonical classes
  const missingCanonicalClasses = CANONICAL_TARGET_CLASSES.filter(
    (cls) => !validByLabel.has(cls)
  );
  const evaluatedCanonicalCount = expectedClassCount - missingCanonicalClasses.length;

  const hasOutOfRangeScores = validList.some((p) => p.score < 0 || p.score > 1);

  if (validList.length === 0) {
    return {
      completeness: 'unavailable',
      totalInputsReceived,
      evaluatedCanonicalCount: 0,
      expectedClassCount,
      missingCanonicalClasses: [...CANONICAL_TARGET_CLASSES],
      invalidOrDroppedLabels,
      hasOutOfRangeScores: false,
      hasTies: false,
      rankedOutputs: [],
      highestOutputs: [],
      lowestOutputs: [],
      focusedClass: null,
      focusedOutput: null,
      focusedValidationMetric: null,
      overviewStatement:
        'Valid model output scores are unavailable for this analysis record, so a structured summary and output ranking cannot be generated.',
      selectionComparisonStatement: '',
      validationContextStatement:
        'Validation context cannot be matched to an active prediction because no valid current-image outputs are present.',
      notes: [
        {
          id: 'incomplete_outputs',
          severity: 'caution',
          title: 'Outputs unavailable',
          text: 'Zero valid numeric predictions were supplied. Verify the inference record or re-run analysis on an eligible image.',
        },
      ],
    };
  }

  // Deterministic sort: descending score, tie-break by canonical class order then label ASCII
  const sorted = [...validList].sort((a, b) => {
    const diff = b.score - a.score;
    if (Math.abs(diff) > SCORE_TIE_EPSILON) {
      return diff;
    }
    const idxA = canonicalOrderIndex(a.label);
    const idxB = canonicalOrderIndex(b.label);
    if (idxA !== idxB) {
      return idxA - idxB;
    }
    return a.label.localeCompare(b.label);
  });

  // Group into tied rank buckets
  const rankGroups: LabelPrediction[][] = [];
  for (const item of sorted) {
    const lastGroup = rankGroups[rankGroups.length - 1];
    if (
      lastGroup &&
      Math.abs(lastGroup[0].score - item.score) <= SCORE_TIE_EPSILON
    ) {
      lastGroup.push(item);
    } else {
      rankGroups.push([item]);
    }
  }

  const maxScore = sorted[0].score;
  const minScore = sorted[sorted.length - 1].score;
  const allEqual = Math.abs(maxScore - minScore) <= SCORE_TIE_EPSILON;
  const hasTies = rankGroups.some((g) => g.length > 1);

  const rankedOutputs: RankedModelOutput[] = [];
  let currentRank = 1;

  for (const group of rankGroups) {
    const groupLabels = group.map((g) => g.label);
    const isTied = group.length > 1;

    for (const item of group) {
      const isHighest = Math.abs(item.score - maxScore) <= SCORE_TIE_EPSILON;
      const isLowest =
        sorted.length > 1 && Math.abs(item.score - minScore) <= SCORE_TIE_EPSILON;

      let rankLabel: string;
      const partialScope =
        evaluatedCanonicalCount < expectedClassCount ||
        invalidOrDroppedLabels.length > 0 ||
        hasOutOfRangeScores;

      if (sorted.length === 1) {
        rankLabel = 'Single available output (partial set)';
      } else if (allEqual) {
        rankLabel = partialScope
          ? `Tied across ${sorted.length} available outputs (partial)`
          : 'Tied across all evaluated outputs';
      } else if (isTied && isHighest) {
        rankLabel = partialScope
          ? `Tied for highest among ${sorted.length} available`
          : 'Tied for highest numerical output';
      } else if (isTied && isLowest) {
        rankLabel = partialScope
          ? `Tied for lowest among ${sorted.length} available`
          : 'Tied for lowest numerical output';
      } else if (isTied) {
        rankLabel = partialScope
          ? `Tied at #${currentRank} of ${sorted.length} available`
          : `Tied at rank #${currentRank}`;
      } else if (isHighest) {
        rankLabel = partialScope
          ? `Highest among ${sorted.length} available`
          : 'Highest Numerical Model Output';
      } else if (isLowest) {
        rankLabel = partialScope
          ? `Lowest among ${sorted.length} available`
          : 'Lowest Numerical Model Output';
      } else {
        rankLabel = partialScope
          ? `Rank #${currentRank} of ${sorted.length} available`
          : `Rank #${currentRank} of ${sorted.length}`;
      }

      const isOutOfRange = item.score < 0 || item.score > 1;
      rankedOutputs.push({
        label: item.label,
        isCanonicalClass: (CANONICAL_TARGET_CLASSES as readonly string[]).includes(
          item.label
        ),
        score: item.score,
        scorePercentText: isOutOfRange
          ? `${item.score.toFixed(4)} (out of [0, 1])`
          : formatPct(item.score),
        rawLogit:
          typeof item.raw_logit === 'number' && Number.isFinite(item.raw_logit)
            ? item.raw_logit
            : null,
        rank: currentRank,
        rankLabel,
        isTied,
        tiedWithLabels: groupLabels.filter((l) => l !== item.label),
        isHighest,
        isLowest,
        isOutOfRange,
      });
    }

    currentRank += group.length;
  }

  const highestOutputs = rankedOutputs.filter((r) => r.isHighest);
  const lowestOutputs = rankedOutputs.filter((r) => r.isLowest);

  const completeness: OutputCompleteness =
    evaluatedCanonicalCount === expectedClassCount &&
    invalidOrDroppedLabels.length === 0 &&
    !hasOutOfRangeScores
      ? 'complete'
      : 'partial';

  // Determine focused class: explicit selectedClass if valid, else top-ranked output
  const requestedFocus = selectedClass
    ? rankedOutputs.find((r) => r.label === selectedClass)
    : undefined;
  const focusedOutput = requestedFocus ?? rankedOutputs[0];
  const focusedClass = focusedOutput?.label ?? null;
  const focusedValidationMetric = focusedClass
    ? getValidationMetricByClass(focusedClass) ?? null
    : null;

  // Deterministic Overview Statement
  let overviewStatement: string;
  if (rankedOutputs.length === 1) {
    overviewStatement = `Partial ranking only: ${rankedOutputs[0].label} (${rankedOutputs[0].scorePercentText}) is the sole valid output present. Missing classes (${formatClassList(missingCanonicalClasses)}) are excluded rather than treated as zero, so a complete four-class ranking is unavailable.`;
  } else if (allEqual) {
    overviewStatement =
      completeness === 'partial'
        ? `Partial ranking only (${rankedOutputs.length} available outputs): all present outputs recorded identical numerical values (${rankedOutputs[0].scorePercentText}). Missing or excluded outputs are not treated as zero, and this does not establish the presence or absence of disease.`
        : `All ${rankedOutputs.length} evaluated model outputs recorded identical numerical sigmoid scores (${rankedOutputs[0].scorePercentText}). This reflects identical output magnitudes only and does not establish the presence or absence of disease.`;
  } else {
    const highNames = formatClassList(highestOutputs.map((h) => h.label));
    const highScore = highestOutputs[0].scorePercentText;
    const lowNames = formatClassList(lowestOutputs.map((l) => l.label));
    const lowScore = lowestOutputs[0].scorePercentText;

    if (completeness === 'complete') {
      overviewStatement = `Among the four evaluated model outputs, ${highNames} has the highest numerical sigmoid score (${highScore}) for this image, while ${lowNames} has the lowest (${lowScore}). This describes the model's output ranking only and does not establish the presence or absence of disease.`;
    } else {
      overviewStatement = `Partial ranking covers only the ${rankedOutputs.length} valid available outputs (${highNames} highest available at ${highScore}; ${lowNames} lowest available at ${lowScore}). Missing or invalid entries are never treated as zero and are excluded from this partial ranking, which does not represent all ${expectedClassCount} classes or establish disease status.`;
    }
  }

  // Explicit distinction between highest numerical output class and currently selected inspection class
  let selectionComparisonStatement = '';
  if (focusedOutput && highestOutputs.length > 0) {
    const highNames = formatClassList(highestOutputs.map((h) => h.label));
    if (!highestOutputs.some((h) => h.label === focusedOutput.label)) {
      selectionComparisonStatement = `${highNames} has the highest numerical output (${highestOutputs[0].scorePercentText}), while ${focusedOutput.label} (${focusedOutput.scorePercentText}) is the currently selected class for validation inspection.`;
    } else if (rankedOutputs.length > 1) {
      selectionComparisonStatement = `${focusedOutput.label} has the highest numerical output (${focusedOutput.scorePercentText}) and is also the currently selected class for validation inspection.`;
    } else {
      selectionComparisonStatement = `${focusedOutput.label} (${focusedOutput.scorePercentText}) is the currently selected class for validation inspection.`;
    }
  }

  // Deterministic Validation Context Statement (uses Feature 1 source strictly)
  let validationContextStatement: string;
  if (focusedValidationMetric && focusedClass) {
    validationContextStatement = `In the Phase 5.3 held-out validation cohort (N = ${PHASE5_VALIDATION_METADATA.validationImages.toLocaleString()} scans across ${PHASE5_VALIDATION_METADATA.validationPatients.toLocaleString()} patients), the ${focusedClass} output showed an AUROC of ${formatValidationDecimal(focusedValidationMetric.auroc)} (95% CI ${formatValidationCi95(focusedValidationMetric.aurocCi95)}), Average Precision of ${formatValidationDecimal(focusedValidationMetric.averagePrecision)}, and validation prevalence of ${formatValidationPrevalencePct(focusedValidationMetric.prevalencePct)} (${focusedValidationMetric.positives.toLocaleString()} positive cases). This is a cohort-level discrimination metric and does not establish the correctness or certainty of this individual image's output.`;
  } else if (focusedClass) {
    validationContextStatement = `Held-out Phase 5.3 validation cohort metrics are unavailable for "${focusedClass}". Only current-image numerical outputs are displayed above.`;
  } else {
    validationContextStatement =
      'Validation cohort context is unavailable because no focus class could be resolved.';
  }

  // Deterministic condition-driven notes
  const notes: ResearchSummaryNote[] = [];

  if (completeness === 'partial') {
    const missingText =
      missingCanonicalClasses.length > 0
        ? `Missing canonical classes (${formatClassList(missingCanonicalClasses)}) are not imputed or treated as zero. `
        : '';
    const invalidText =
      invalidOrDroppedLabels.length > 0
        ? `Invalid non-finite entries skipped: ${formatClassList(invalidOrDroppedLabels)}. `
        : '';
    notes.push({
      id: 'incomplete_outputs',
      severity: 'caution',
      title: 'Partial ranking (incomplete outputs)',
      text: `${missingText}${invalidText}Ranking reflects only the valid outputs returned in this record.`.trim(),
    });
  }

  if (hasOutOfRangeScores) {
    notes.push({
      id: 'out_of_range_scores',
      severity: 'caution',
      title: 'Out-of-range score flagged',
      text: 'One or more values fall outside [0, 1]. They are flagged as raw out-of-range numbers rather than silently converted into valid probabilities.',
    });
  }

  if (hasTies) {
    notes.push({
      id: 'tied_scores',
      severity: 'info',
      title: 'Tied output scores',
      text: 'Two or more model outputs share the same numerical sigmoid value within tie tolerance and therefore hold the same output rank.',
    });
  }

  notes.push({
    id: 'uncalibrated_scores',
    severity: 'caution',
    title: 'Uncalibrated sigmoid scores',
    text: 'Model outputs are raw sigmoid activations rather than calibrated clinical probabilities and must not be interpreted as a diagnosis or likelihood of disease.',
  });

  if (focusedValidationMetric) {
    notes.push({
      id: 'cohort_discrimination_context',
      severity: 'info',
      title: 'Validation AUROC & 95% CI context',
      text: `${focusedValidationMetric.className} validation AUROC is ${formatValidationDecimal(focusedValidationMetric.auroc)} (95% CI ${formatValidationCi95(focusedValidationMetric.aurocCi95)}; Macro AUROC ${formatValidationDecimal(PHASE5_VALIDATION_METADATA.macroAuroc)}, 95% CI ${formatValidationCi95(PHASE5_VALIDATION_METADATA.macroAurocCi95)}) on N = ${PHASE5_VALIDATION_METADATA.validationImages.toLocaleString()}, where 0.5000 represents random pair ranking.`,
    });
  }

  if (
    focusedValidationMetric &&
    focusedValidationMetric.prevalencePct < LOW_PREVALENCE_PCT_THRESHOLD
  ) {
    notes.push({
      id: 'low_validation_prevalence',
      severity: 'info',
      title: 'Low cohort prevalence context',
      text: `${focusedValidationMetric.className} had low prevalence in the validation split (${formatValidationPrevalencePct(focusedValidationMetric.prevalencePct)}), which limits Average Precision and positive predictive value under class imbalance.`,
    });
  }

  if (checkpointName === PHASE5_VALIDATION_METADATA.checkpointName) {
    notes.push({
      id: 'early_checkpoint',
      severity: 'info',
      title: 'Early baseline checkpoint',
      text: `Evaluated with ${PHASE5_VALIDATION_METADATA.checkpointName} (${PHASE5_VALIDATION_METADATA.architecture}), an early single-epoch research baseline.`,
    });
  }

  if (inferenceMode === 'experimental_raster') {
    notes.push({
      id: 'experimental_raster',
      severity: 'caution',
      title: 'Raster semantic status',
      text: 'See header warning: chest-radiograph semantic screening is unavailable for unverified PNG/JPEG inputs.',
    });
  }

  return {
    completeness,
    totalInputsReceived,
    evaluatedCanonicalCount,
    expectedClassCount,
    missingCanonicalClasses,
    invalidOrDroppedLabels,
    hasOutOfRangeScores,
    hasTies,
    rankedOutputs,
    highestOutputs,
    lowestOutputs,
    focusedClass,
    focusedOutput,
    focusedValidationMetric,
    overviewStatement,
    selectionComparisonStatement,
    validationContextStatement,
    notes,
  };
}
