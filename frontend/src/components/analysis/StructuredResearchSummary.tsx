import React, { useMemo, useState } from 'react';
import {
  BookOpen,
  Database,
  HelpCircle,
  ListOrdered,
  ShieldAlert,
} from 'lucide-react';
import {
  formatValidationCi95,
  formatValidationDecimal,
  formatValidationPrevalencePct,
  ValidationTargetClass,
} from '../../constants/validationPerformance';
import type { LabelPrediction } from '../../types/api';
import { buildStructuredResearchSummary } from '../../utils/researchSummary';
import { Badge } from '../ui/Badge';
import { Card } from '../ui/Card';

export interface StructuredResearchSummaryProps {
  predictions: readonly LabelPrediction[];
  selectedClass?: string | null;
  onSelectClass?: (cls: ValidationTargetClass) => void;
  inferenceMode?: string | null;
  checkpointName?: string | null;
}

export const StructuredResearchSummary: React.FC<StructuredResearchSummaryProps> = ({
  predictions,
  selectedClass = null,
  onSelectClass,
  inferenceMode = null,
  checkpointName,
}) => {
  const [showMethodInfo, setShowMethodInfo] = useState(false);

  const summary = useMemo(
    () =>
      buildStructuredResearchSummary({
        predictions,
        selectedClass,
        inferenceMode,
        checkpointName,
      }),
    [predictions, selectedClass, inferenceMode, checkpointName]
  );

  return (
    <Card padding="22px" glass>
      {/* Header */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          gap: 12,
          marginBottom: 16,
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 9, marginBottom: 4 }}>
            <BookOpen size={18} color="var(--accent-blue)" />
            <h2
              style={{
                margin: 0,
                fontSize: 17,
                fontWeight: 700,
                color: 'var(--text-primary)',
                letterSpacing: '-0.01em',
              }}
            >
              Structured Research Summary
            </h2>
          </div>
          <p style={{ margin: 0, fontSize: 13, color: 'var(--text-secondary)' }}>
            A deterministic summary of model outputs and evaluation context for this analysis.
          </p>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
          <Badge tone="blue" dot>
            Deterministic · Rule-Based
          </Badge>
          <Badge tone="amber">Non-Diagnostic Research Context</Badge>
          <button
            type="button"
            onClick={() => setShowMethodInfo((v) => !v)}
            aria-expanded={showMethodInfo}
            title="How this deterministic research summary works"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 5,
              padding: '4px 9px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--border-subtle)',
              background: showMethodInfo ? 'var(--accent-blue-dim)' : 'var(--surface-1)',
              color: showMethodInfo ? 'var(--accent-blue)' : 'var(--text-secondary)',
              fontSize: 11.5,
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            <HelpCircle size={13} />
            <span>Method</span>
          </button>
        </div>
      </div>

      {showMethodInfo && (
        <div
          style={{
            marginBottom: 14,
            padding: '11px 14px',
            borderRadius: 'var(--radius-sm)',
            background: 'var(--accent-blue-dim)',
            border: '1px solid rgba(124, 140, 255, 0.28)',
            fontSize: 12.5,
            color: 'var(--text-secondary)',
            lineHeight: 1.5,
          }}
        >
          <strong style={{ color: 'var(--text-primary)' }}>How this summary is generated: </strong>
          All sentences and notes are computed locally from predefined templates, the returned
          numerical sigmoid scores for this image, and verified Phase 5.3 validation cohort
          metrics. No language model, external API, or clinical diagnostic rule is used.
        </div>
      )}

      {summary.completeness === 'unavailable' ? (
        <div
          role="status"
          style={{
            padding: 16,
            borderRadius: 'var(--radius-md)',
            background: 'rgba(245, 158, 11, 0.08)',
            border: '1px solid rgba(245, 158, 11, 0.28)',
            fontSize: 13,
            color: 'var(--text-secondary)',
          }}
        >
          <div style={{ fontWeight: 700, color: 'var(--status-amber)', marginBottom: 4 }}>
            Structured Output Summary Unavailable
          </div>
          <p style={{ margin: 0 }}>{summary.overviewStatement}</p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {/* A. Overview Narrative + Top/Low Pill Summary */}
          <div
            style={{
              padding: '14px 16px',
              borderRadius: 'var(--radius-md)',
              background: 'var(--bg-secondary)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: 8,
                marginBottom: 8,
              }}
            >
              <span
                style={{
                  fontSize: 11,
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.06em',
                  color: 'var(--accent-cyan)',
                }}
              >
                Current Image Output Overview ({summary.evaluatedCanonicalCount}/
                {summary.expectedClassCount} Canonical Classes)
              </span>
              {summary.hasTies && <Badge tone="violet">Numerical Tie Present</Badge>}
            </div>

            <p
              style={{
                margin: 0,
                fontSize: 13.5,
                lineHeight: 1.6,
                color: 'var(--text-primary)',
              }}
            >
              {summary.overviewStatement}
            </p>
          </div>

          {/* B + C. Compact Ranked Outputs & Validation Cohort Context */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))',
              gap: 14,
            }}
          >
            {/* Compact Output Ranking */}
            <div
              style={{
                padding: '14px 15px',
                borderRadius: 'var(--radius-md)',
                background: 'var(--surface-1)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 7,
                  fontSize: 12.5,
                  fontWeight: 700,
                  color: 'var(--text-primary)',
                  marginBottom: 10,
                }}
              >
                <ListOrdered size={15} color="var(--accent-cyan)" />
                <span>Current Image Output Ranking (Numerical Only)</span>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
                {summary.rankedOutputs.map((row) => {
                  const isFocused = summary.focusedClass === row.label;
                  const interactive = Boolean(onSelectClass && row.isCanonicalClass);
                  const RowTag = interactive ? 'button' : 'div';

                  return (
                    <RowTag
                      key={row.label}
                      type={interactive ? 'button' : undefined}
                      onClick={
                        interactive && onSelectClass
                          ? () => onSelectClass(row.label as ValidationTargetClass)
                          : undefined
                      }
                      aria-pressed={interactive ? isFocused : undefined}
                      style={{
                        width: '100%',
                        textAlign: 'left',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 10,
                        padding: '9px 11px',
                        borderRadius: 'var(--radius-sm)',
                        background: isFocused ? 'var(--surface-2)' : 'var(--bg-secondary)',
                        border: isFocused
                          ? '1px solid var(--border-glow-cyan)'
                          : '1px solid var(--border-subtle)',
                        cursor: interactive ? 'pointer' : 'default',
                        color: 'var(--text-primary)',
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: 9, minWidth: 0 }}>
                        <span
                          className="mono"
                          style={{
                            width: 24,
                            height: 24,
                            borderRadius: 6,
                            display: 'inline-flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            fontSize: 11.5,
                            fontWeight: 700,
                            flexShrink: 0,
                            background: row.isHighest
                              ? 'var(--accent-cyan-dim)'
                              : 'rgba(155, 170, 192, 0.12)',
                            color: row.isHighest ? 'var(--accent-cyan)' : 'var(--text-secondary)',
                          }}
                        >
                          #{row.rank}
                        </span>
                        <div style={{ minWidth: 0 }}>
                          <div style={{ fontSize: 13, fontWeight: 600 }}>{row.label}</div>
                          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                            {row.rankLabel}
                          </div>
                        </div>
                      </div>

                      <div style={{ textAlign: 'right', flexShrink: 0 }}>
                        <div
                          className="mono"
                          style={{
                            fontSize: 13.5,
                            fontWeight: 700,
                            color: row.isOutOfRange
                              ? 'var(--status-amber)'
                              : row.isHighest
                                ? 'var(--accent-cyan)'
                                : 'var(--text-primary)',
                          }}
                        >
                          {row.scorePercentText}
                        </div>
                        {row.rawLogit !== null && (
                          <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                            logit {row.rawLogit.toFixed(3)}
                          </div>
                        )}
                      </div>
                    </RowTag>
                  );
                })}
              </div>
            </div>

            {/* Focus Class Validation Cohort Context */}
            <div
              style={{
                padding: '14px 15px',
                borderRadius: 'var(--radius-md)',
                background: 'var(--surface-1)',
                border: '1px solid var(--border-subtle)',
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between',
                gap: 10,
              }}
            >
              <div>
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'flex-start',
                    justifyContent: 'space-between',
                    gap: 8,
                    marginBottom: 8,
                    flexWrap: 'wrap',
                  }}
                >
                  <div>
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 7,
                        fontSize: 12.5,
                        fontWeight: 700,
                        color: 'var(--text-primary)',
                      }}
                    >
                      <Database size={15} color="var(--accent-blue)" />
                      <span>Selected Class Validation Context</span>
                    </div>
                    <div
                      style={{
                        marginTop: 2,
                        fontSize: 14.5,
                        fontWeight: 700,
                        color: 'var(--accent-cyan)',
                      }}
                    >
                      {summary.focusedClass ?? 'None'}
                    </div>
                  </div>
                  {summary.focusedOutput && (
                    <Badge tone="cyan" mono>
                      Sigmoid {summary.focusedOutput.scorePercentText}
                    </Badge>
                  )}
                </div>

                {summary.selectionComparisonStatement && (
                  <p
                    style={{
                      margin: '0 0 8px',
                      padding: '8px 10px',
                      borderRadius: 'var(--radius-sm)',
                      background: 'var(--bg-secondary)',
                      border: '1px solid var(--border-subtle)',
                      fontSize: 12.2,
                      lineHeight: 1.5,
                      color: 'var(--text-primary)',
                    }}
                  >
                    {summary.selectionComparisonStatement}
                  </p>
                )}

                <p
                  style={{
                    margin: 0,
                    fontSize: 12.6,
                    lineHeight: 1.56,
                    color: 'var(--text-secondary)',
                  }}
                >
                  {summary.validationContextStatement}
                </p>
              </div>

              {summary.focusedValidationMetric && (
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(110px, 1fr))',
                    gap: 8,
                    paddingTop: 10,
                    borderTop: '1px solid var(--border-subtle)',
                  }}
                >
                  <div>
                    <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>AUROC (95% CI)</div>
                    <div className="mono" style={{ fontSize: 12.5, fontWeight: 700 }}>
                      {formatValidationDecimal(summary.focusedValidationMetric.auroc)}
                    </div>
                    <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-secondary)' }}>
                      {formatValidationCi95(summary.focusedValidationMetric.aurocCi95)}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>Validation AP</div>
                    <div className="mono" style={{ fontSize: 13, fontWeight: 700 }}>
                      {formatValidationDecimal(summary.focusedValidationMetric.averagePrecision)}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>Prevalence</div>
                    <div className="mono" style={{ fontSize: 13, fontWeight: 700 }}>
                      {formatValidationPrevalencePct(summary.focusedValidationMetric.prevalencePct)}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                      Rec / Spec @ 0.50
                    </div>
                    <div className="mono" style={{ fontSize: 12.5, fontWeight: 600 }}>
                      {formatValidationDecimal(summary.focusedValidationMetric.recallAt050, 2)} /{' '}
                      {formatValidationDecimal(summary.focusedValidationMetric.specificityAt050, 2)}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* D. Consolidated Research Limitations & Contextual Notes */}
          <div
            style={{
              padding: '12px 14px',
              borderRadius: 'var(--radius-md)',
              background: 'rgba(245, 158, 11, 0.06)',
              border: '1px solid rgba(245, 158, 11, 0.24)',
            }}
          >
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 7,
                fontSize: 11.5,
                fontWeight: 700,
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                color: 'var(--status-amber)',
                marginBottom: 8,
              }}
            >
              <ShieldAlert size={13} color="var(--status-amber)" />
              <span>Consolidated Research Limitations &amp; Notes</span>
            </div>

            <ul
              style={{
                margin: 0,
                paddingLeft: 18,
                display: 'grid',
                gap: 6,
                fontSize: 12,
                lineHeight: 1.5,
                color: 'var(--text-secondary)',
              }}
            >
              {summary.notes.map((note) => (
                <li key={note.id}>
                  <strong
                    style={{
                      color:
                        note.severity === 'caution'
                          ? 'var(--text-primary)'
                          : 'var(--accent-blue)',
                    }}
                  >
                    {note.title}:{' '}
                  </strong>
                  <span>{note.text}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </Card>
  );
};
