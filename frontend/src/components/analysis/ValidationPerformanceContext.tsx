import React, { useMemo, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import {
  Activity,
  BarChart3,
  Database,
  HelpCircle,
  Info,
  Layers,
  ShieldAlert,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  buildClassValidationComparisonRows,
  ClassValidationComparisonRow,
  formatValidationCi95,
  formatValidationDecimal,
  formatValidationPrevalencePct,
  PHASE5_VALIDATION_METADATA,
  PredictionLike,
  resolveInitialSelectedValidationClass,
  VALIDATION_METRIC_DEFINITIONS,
  VALIDATION_SCIENTIFIC_LIMITATIONS,
  ValidationTargetClass,
} from '../../constants/validationPerformance';
import { formatScorePercent } from '../../utils/formatters';
import { AnimatedNumber } from '../ui/AnimatedNumber';
import { Badge } from '../ui/Badge';
import { Card } from '../ui/Card';

export interface ValidationPerformanceContextProps {
  predictions: readonly PredictionLike[];
  selectedClass?: ValidationTargetClass;
  onSelectClass?: (cls: ValidationTargetClass) => void;
}

const CLASS_ACCENT_HEX: Record<ValidationTargetClass, string> = {
  Effusion: '#5ee7f2',
  Pneumothorax: '#7c8cff',
  Cardiomegaly: '#a78bfa',
  Pneumonia: '#38bdf8',
};

interface ChartTooltipProps {
  active?: boolean;
  payload?: Array<{
    payload: {
      className: ValidationTargetClass;
      auroc: number;
      aurocCi95: readonly [number, number];
      averagePrecision: number;
      positives: number;
      prevalencePct: number;
      currentImageScore: number | null;
    };
  }>;
}

const AurocTooltip: React.FC<ChartTooltipProps> = ({ active, payload }) => {
  if (!active || !payload || !payload[0]) return null;
  const row = payload[0].payload;

  return (
    <div
      style={{
        background: 'rgba(11, 18, 32, 0.96)',
        border: '1px solid var(--border-strong)',
        borderRadius: 'var(--radius-sm)',
        padding: '10px 12px',
        boxShadow: 'var(--shadow-elevated)',
        fontSize: 12,
        minWidth: 230,
      }}
    >
      <div
        style={{
          fontWeight: 700,
          color: 'var(--text-primary)',
          marginBottom: 6,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
        }}
      >
        <span>{row.className}</span>
        <span className="mono" style={{ color: CLASS_ACCENT_HEX[row.className] }}>
          AUROC {row.auroc.toFixed(4)}
        </span>
      </div>

      <div style={{ display: 'grid', gap: 4, color: 'var(--text-secondary)' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12 }}>
          <span>95% Bootstrap CI</span>
          <span className="mono" style={{ color: 'var(--text-primary)' }}>
            {formatValidationCi95(row.aurocCi95)}
          </span>
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12 }}>
          <span>Validation AP</span>
          <span className="mono" style={{ color: 'var(--text-primary)' }}>
            {row.averagePrecision.toFixed(4)}
          </span>
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12 }}>
          <span>Validation Positives</span>
          <span className="mono" style={{ color: 'var(--text-primary)' }}>
            {row.positives.toLocaleString()} ({formatValidationPrevalencePct(row.prevalencePct)})
          </span>
        </div>
        <div
          style={{
            marginTop: 4,
            paddingTop: 5,
            borderTop: '1px solid var(--border-subtle)',
            display: 'flex',
            justifyContent: 'space-between',
            gap: 12,
          }}
        >
          <span>Current Image Sigmoid Score</span>
          <span className="mono" style={{ color: 'var(--accent-cyan)' }}>
            {row.currentImageScore !== null ? formatScorePercent(row.currentImageScore) : '—'}
          </span>
        </div>
      </div>
    </div>
  );
};

interface ConfidenceIntervalBarProps {
  auroc: number;
  ci95: readonly [number, number];
  accentColor: string;
}

const ConfidenceIntervalBar: React.FC<ConfidenceIntervalBarProps> = ({
  auroc,
  ci95,
  accentColor,
}) => {
  const lowPct = Math.max(0, Math.min(100, ci95[0] * 100));
  const highPct = Math.max(lowPct, Math.min(100, ci95[1] * 100));
  const pointPct = Math.max(0, Math.min(100, auroc * 100));

  return (
    <div style={{ marginTop: 6 }}>
      <div
        aria-hidden="true"
        style={{
          position: 'relative',
          height: 8,
          borderRadius: 999,
          background: 'rgba(155, 170, 192, 0.14)',
          overflow: 'visible',
        }}
      >
        {/* 0.50 random baseline marker */}
        <div
          title="0.50 random ranking baseline"
          style={{
            position: 'absolute',
            left: '50%',
            top: -2,
            bottom: -2,
            width: 1,
            background: 'rgba(245, 158, 11, 0.7)',
          }}
        />
        {/* 95% CI whisker span */}
        <div
          style={{
            position: 'absolute',
            left: `${lowPct}%`,
            width: `${Math.max(1.5, highPct - lowPct)}%`,
            top: 2,
            height: 4,
            borderRadius: 999,
            background: accentColor,
            opacity: 0.45,
          }}
        />
        {/* Point AUROC marker */}
        <div
          style={{
            position: 'absolute',
            left: `calc(${pointPct}% - 4px)`,
            top: 0,
            width: 8,
            height: 8,
            borderRadius: '50%',
            background: accentColor,
            boxShadow: `0 0 8px ${accentColor}`,
          }}
        />
      </div>
      <div
        className="mono"
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          fontSize: 10,
          color: 'var(--text-muted)',
          marginTop: 3,
        }}
      >
        <span>0.00</span>
        <span>0.50 random</span>
        <span>1.00</span>
      </div>
    </div>
  );
};

export const ValidationPerformanceContext: React.FC<ValidationPerformanceContextProps> = ({
  predictions,
  selectedClass: controlledClass,
  onSelectClass,
}) => {
  const prefersReduced = useReducedMotion();
  const [sortBy, setSortBy] = useState<'auroc_desc' | 'canonical'>('auroc_desc');
  const [internalSelectedClass, setInternalSelectedClass] = useState<ValidationTargetClass>(() =>
    resolveInitialSelectedValidationClass(predictions)
  );
  const [openDefinition, setOpenDefinition] = useState<'auroc' | 'ap' | null>(null);

  const selectedClass = controlledClass ?? internalSelectedClass;
  const handleSelectClass = (cls: ValidationTargetClass) => {
    if (onSelectClass) {
      onSelectClass(cls);
    } else {
      setInternalSelectedClass(cls);
    }
  };

  const comparisonRows = useMemo(
    () => buildClassValidationComparisonRows(predictions, sortBy),
    [predictions, sortBy]
  );

  const topCurrentClass = useMemo(
    () => (predictions.length > 0 ? resolveInitialSelectedValidationClass(predictions) : null),
    [predictions]
  );

  const activeRow: ClassValidationComparisonRow = useMemo(() => {
    return (
      comparisonRows.find((row) => row.metric.className === selectedClass) ?? comparisonRows[0]
    );
  }, [comparisonRows, selectedClass]);

  const chartData = useMemo(
    () =>
      comparisonRows.map((row) => ({
        className: row.metric.className,
        auroc: row.metric.auroc,
        aurocCi95: row.metric.aurocCi95,
        averagePrecision: row.metric.averagePrecision,
        positives: row.metric.positives,
        prevalencePct: row.metric.prevalencePct,
        currentImageScore: row.currentImageScore,
      })),
    [comparisonRows]
  );

  const toggleDefinition = (key: 'auroc' | 'ap') => {
    setOpenDefinition((prev) => (prev === key ? null : key));
  };

  return (
    <Card padding="22px" glass>
      {/* 1. Header */}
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
            <BarChart3 size={18} color="var(--accent-cyan)" />
            <h2
              style={{
                margin: 0,
                fontSize: 17,
                fontWeight: 700,
                color: 'var(--text-primary)',
                letterSpacing: '-0.01em',
              }}
            >
              Class-Specific Validation Performance
            </h2>
          </div>
          <p style={{ margin: 0, fontSize: 13, color: 'var(--text-secondary)' }}>
            How the baseline model performed on the held-out validation cohort
          </p>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
          <Badge tone="cyan" dot>
            Phase 5.3 Benchmark
          </Badge>
          <Badge tone="blue">Validation-Only Context</Badge>
        </div>
      </div>

      {/* 2. Cohort Overview Strip */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(155px, 1fr))',
          gap: 10,
          marginBottom: 16,
        }}
      >
        {[
          {
            label: 'Architecture',
            value: PHASE5_VALIDATION_METADATA.architecture,
            sub: 'Trained from scratch',
          },
          {
            label: 'Checkpoint',
            value: PHASE5_VALIDATION_METADATA.checkpointName,
            sub: 'Epoch 1 validated weights',
          },
          {
            label: 'Validation Split',
            value: `${PHASE5_VALIDATION_METADATA.validationImages.toLocaleString()} scans`,
            sub: `${PHASE5_VALIDATION_METADATA.validationPatients.toLocaleString()} unique patients`,
          },
          {
            label: 'Macro AUROC',
            value: PHASE5_VALIDATION_METADATA.macroAuroc.toFixed(4),
            sub: `95% CI ${formatValidationCi95(PHASE5_VALIDATION_METADATA.macroAurocCi95)}`,
          },
          {
            label: 'Macro AP / Recall @ 0.50',
            value: `${PHASE5_VALIDATION_METADATA.macroAp.toFixed(4)} / ${PHASE5_VALIDATION_METADATA.macroRecallAt050.toFixed(4)}`,
            sub: `Spec @ 0.50: ${PHASE5_VALIDATION_METADATA.macroSpecificityAt050.toFixed(4)}`,
          },
        ].map((item) => (
          <div
            key={item.label}
            style={{
              padding: '10px 12px',
              borderRadius: 'var(--radius-sm)',
              background: 'var(--surface-1)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div
              style={{
                fontSize: 11,
                fontWeight: 600,
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                color: 'var(--text-muted)',
              }}
            >
              {item.label}
            </div>
            <div
              className="mono"
              style={{
                marginTop: 4,
                fontSize: 13,
                fontWeight: 600,
                color: 'var(--text-primary)',
                wordBreak: 'break-word',
              }}
            >
              {item.value}
            </div>
            <div style={{ marginTop: 2, fontSize: 11, color: 'var(--text-secondary)' }}>
              {item.sub}
            </div>
          </div>
        ))}
      </div>

      {/* 3. Interactive Controls + Metric Explainers */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 10,
          marginBottom: 14,
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
          <button
            type="button"
            onClick={() => setSortBy('auroc_desc')}
            style={{
              padding: '6px 11px',
              borderRadius: 'var(--radius-sm)',
              border:
                sortBy === 'auroc_desc'
                  ? '1px solid var(--border-glow-cyan)'
                  : '1px solid var(--border-subtle)',
              background:
                sortBy === 'auroc_desc' ? 'var(--accent-cyan-dim)' : 'var(--surface-1)',
              color: sortBy === 'auroc_desc' ? 'var(--accent-cyan)' : 'var(--text-secondary)',
              fontSize: 12,
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            Rank by Validation AUROC
          </button>
          <button
            type="button"
            onClick={() => setSortBy('canonical')}
            style={{
              padding: '6px 11px',
              borderRadius: 'var(--radius-sm)',
              border:
                sortBy === 'canonical'
                  ? '1px solid var(--border-glow-cyan)'
                  : '1px solid var(--border-subtle)',
              background:
                sortBy === 'canonical' ? 'var(--accent-cyan-dim)' : 'var(--surface-1)',
              color: sortBy === 'canonical' ? 'var(--accent-cyan)' : 'var(--text-secondary)',
              fontSize: 12,
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            Model Output Order
          </button>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
          <button
            type="button"
            onClick={() => toggleDefinition('auroc')}
            aria-expanded={openDefinition === 'auroc'}
            title={VALIDATION_METRIC_DEFINITIONS.auroc.body}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '5px 10px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--border-subtle)',
              background:
                openDefinition === 'auroc' ? 'var(--accent-blue-dim)' : 'var(--surface-1)',
              color:
                openDefinition === 'auroc' ? 'var(--accent-blue)' : 'var(--text-secondary)',
              fontSize: 12,
              cursor: 'pointer',
            }}
          >
            <HelpCircle size={13} />
            <span>What is AUROC?</span>
          </button>
          <button
            type="button"
            onClick={() => toggleDefinition('ap')}
            aria-expanded={openDefinition === 'ap'}
            title={VALIDATION_METRIC_DEFINITIONS.ap.body}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '5px 10px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--border-subtle)',
              background:
                openDefinition === 'ap' ? 'var(--accent-blue-dim)' : 'var(--surface-1)',
              color: openDefinition === 'ap' ? 'var(--accent-blue)' : 'var(--text-secondary)',
              fontSize: 12,
              cursor: 'pointer',
            }}
          >
            <Info size={13} />
            <span>Why is AP low?</span>
          </button>
        </div>
      </div>

      {openDefinition && (
        <div
          style={{
            marginBottom: 14,
            padding: '11px 14px',
            borderRadius: 'var(--radius-sm)',
            background: 'var(--accent-blue-dim)',
            border: '1px solid rgba(124, 140, 255, 0.3)',
            fontSize: 12.5,
            color: 'var(--text-primary)',
          }}
        >
          <div style={{ fontWeight: 700, marginBottom: 4 }}>
            {VALIDATION_METRIC_DEFINITIONS[openDefinition].title}
          </div>
          <div style={{ color: 'var(--text-secondary)', lineHeight: 1.5 }}>
            {VALIDATION_METRIC_DEFINITIONS[openDefinition].body}
          </div>
        </div>
      )}

      {/* 4. Fixed [0, 1] Horizontal AUROC Bar Chart + Active Class Comparison Spotlight */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(310px, 1fr))',
          gap: 16,
          marginBottom: 16,
        }}
      >
        {/* AUROC Chart */}
        <div
          style={{
            padding: 16,
            borderRadius: 'var(--radius-md)',
            background: 'var(--bg-secondary)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'baseline',
              gap: 8,
              marginBottom: 8,
            }}
          >
            <div>
              <div style={{ fontSize: 13.5, fontWeight: 700, color: 'var(--text-primary)' }}>
                Validation AUROC by Class — AUROC (0–1)
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                Cohort discrimination on N = 8,887; dashed line marks 0.50 random ranking (not current-image confidence)
              </div>
            </div>
            <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
              Macro 0.6113
            </span>
          </div>

          <div style={{ width: '100%', height: 254 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 22, right: 24, left: 10, bottom: 24 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(155, 170, 192, 0.1)" />
                <XAxis
                  type="number"
                  domain={[0, 1]}
                  ticks={[0, 0.25, 0.5, 0.75, 1]}
                  tickFormatter={(v: number) => v.toFixed(2)}
                  tick={{ fill: '#9baac0', fontSize: 11, fontFamily: 'var(--font-mono)' }}
                  axisLine={{ stroke: 'rgba(155, 170, 192, 0.2)' }}
                  label={{
                    value: 'AUROC (0–1)',
                    position: 'insideBottom',
                    offset: -14,
                    fill: '#9baac0',
                    fontSize: 11,
                  }}
                />
                <YAxis
                  type="category"
                  dataKey="className"
                  width={98}
                  tick={{ fill: '#f3f6fc', fontSize: 12, fontWeight: 500 }}
                  axisLine={false}
                  tickLine={false}
                />
                <ReferenceLine
                  x={0.5}
                  stroke="#f59e0b"
                  strokeDasharray="4 4"
                  label={{
                    value: '0.50 Random',
                    position: 'top',
                    fill: '#f59e0b',
                    fontSize: 10,
                  }}
                />
                <Tooltip
                  content={<AurocTooltip />}
                  cursor={{ fill: 'rgba(94, 231, 242, 0.06)' }}
                />
                <Bar
                  dataKey="auroc"
                  radius={[0, 6, 6, 0]}
                  barSize={22}
                  isAnimationActive={!prefersReduced}
                  onClick={(barData) => {
                    const cls = barData?.className as ValidationTargetClass | undefined;
                    if (cls) handleSelectClass(cls);
                  }}
                  style={{ cursor: 'pointer' }}
                >
                  {chartData.map((entry) => {
                    const isSelected = entry.className === activeRow.metric.className;
                    return (
                      <Cell
                        key={entry.className}
                        fill={CLASS_ACCENT_HEX[entry.className]}
                        fillOpacity={isSelected ? 0.96 : 0.62}
                        stroke={isSelected ? '#f3f6fc' : 'transparent'}
                        strokeWidth={isSelected ? 1.5 : 0}
                      />
                    );
                  })}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Active Selected Class Side-by-Side Context Spotlight */}
        <div
          style={{
            padding: 16,
            borderRadius: 'var(--radius-md)',
            background: 'var(--bg-secondary)',
            border: '1px solid var(--border-subtle)',
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
            gap: 12,
          }}
        >
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 10,
              flexWrap: 'wrap',
            }}
          >
            <div>
              <div
                style={{
                  fontSize: 11,
                  fontWeight: 600,
                  textTransform: 'uppercase',
                  letterSpacing: '0.06em',
                  color: 'var(--text-muted)',
                }}
              >
                Selected Class Context
              </div>
              <div
                style={{
                  marginTop: 2,
                  fontSize: 17,
                  fontWeight: 700,
                  color: CLASS_ACCENT_HEX[activeRow.metric.className],
                }}
              >
                {activeRow.metric.className}
              </div>
            </div>
            <Badge tone="neutral">Click any card or bar below</Badge>
          </div>

          {/* Explicit Visual Separation: Current Image Output vs Held-Out Validation Cohort */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
              gap: 10,
            }}
          >
            {/* Current Image Output Panel */}
            <div
              style={{
                padding: '12px 13px',
                borderRadius: 'var(--radius-sm)',
                background: 'rgba(94, 231, 242, 0.06)',
                border: '1px solid rgba(94, 231, 242, 0.24)',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 6,
                  fontSize: 10.5,
                  fontWeight: 700,
                  letterSpacing: '0.05em',
                  textTransform: 'uppercase',
                  color: 'var(--accent-cyan)',
                }}
              >
                <Activity size={12} />
                <span>Current Image Sigmoid Score</span>
              </div>
              <div
                className="mono"
                style={{
                  marginTop: 6,
                  fontSize: 22,
                  fontWeight: 700,
                  color: 'var(--text-primary)',
                }}
              >
                {activeRow.currentImageScore !== null
                  ? formatScorePercent(activeRow.currentImageScore)
                  : '—'}
              </div>
              <div style={{ marginTop: 3, fontSize: 11, color: 'var(--text-secondary)' }}>
                {activeRow.currentImageLogit !== null
                  ? `Sigmoid score (raw logit ${activeRow.currentImageLogit.toFixed(4)})`
                  : 'Sigmoid score for uploaded image'}
              </div>
              <div style={{ marginTop: 6, fontSize: 10.5, color: 'var(--text-muted)' }}>
                Uncalibrated network output for this image — not validation accuracy.
              </div>
            </div>

            {/* Cohort Validation Summary Panel */}
            <div
              style={{
                padding: '12px 13px',
                borderRadius: 'var(--radius-sm)',
                background: 'var(--surface-1)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 6,
                  fontSize: 10.5,
                  fontWeight: 700,
                  letterSpacing: '0.05em',
                  textTransform: 'uppercase',
                  color: 'var(--accent-blue)',
                }}
              >
                <Database size={12} />
                <span>Validation Cohort (N = 8,887)</span>
              </div>
              <div
                className="mono"
                style={{
                  marginTop: 6,
                  fontSize: 22,
                  fontWeight: 700,
                  color: 'var(--text-primary)',
                }}
              >
                AUROC <AnimatedNumber value={activeRow.metric.auroc} decimals={4} />
              </div>
              <div
                className="mono"
                style={{ marginTop: 3, fontSize: 11, color: 'var(--text-secondary)' }}
              >
                95% CI {formatValidationCi95(activeRow.metric.aurocCi95)}
              </div>
              <ConfidenceIntervalBar
                auroc={activeRow.metric.auroc}
                ci95={activeRow.metric.aurocCi95}
                accentColor={CLASS_ACCENT_HEX[activeRow.metric.className]}
              />
            </div>
          </div>

          <div
            style={{
              padding: '9px 12px',
              borderRadius: 'var(--radius-sm)',
              background: 'var(--surface-1)',
              border: '1px solid var(--border-subtle)',
              fontSize: 12,
              color: 'var(--text-secondary)',
            }}
          >
            <strong style={{ color: 'var(--text-primary)' }}>Cohort note: </strong>
            {activeRow.metric.cohortObservation}{' '}
            <span className="mono" style={{ color: 'var(--text-primary)' }}>
              ({activeRow.metric.positives.toLocaleString()} /{' '}
              {activeRow.metric.validationTotal.toLocaleString()} positives;{' '}
              {formatValidationPrevalencePct(activeRow.metric.prevalencePct)} prevalence)
            </span>
          </div>
        </div>
      </div>

      {/* 5. Balanced 4-Card Class Validation Matrix */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(255px, 1fr))',
          gap: 14,
          marginBottom: 16,
        }}
      >
        {comparisonRows.map((row) => {
          const { metric, currentImageScore } = row;
          const isSelected = metric.className === activeRow.metric.className;
          const isTopCurrent = topCurrentClass === metric.className;
          const accent = CLASS_ACCENT_HEX[metric.className];

          return (
            <motion.button
              key={metric.className}
              type="button"
              onClick={() => handleSelectClass(metric.className)}
              aria-pressed={isSelected}
              whileHover={prefersReduced ? undefined : { y: -2 }}
              transition={{ duration: 0.16 }}
              style={{
                textAlign: 'left',
                padding: 15,
                borderRadius: 'var(--radius-md)',
                background: isSelected ? 'var(--surface-2)' : 'var(--bg-secondary)',
                border: isSelected
                  ? `1px solid ${accent}`
                  : '1px solid var(--border-subtle)',
                boxShadow: isSelected ? `0 0 0 1px ${accent}33, var(--shadow-card)` : 'none',
                cursor: 'pointer',
                color: 'var(--text-primary)',
                display: 'flex',
                flexDirection: 'column',
                gap: 11,
              }}
            >
              {/* Card Title + Current vs Validation Distinction */}
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'flex-start',
                  gap: 8,
                }}
              >
                <div>
                  <div style={{ fontSize: 15, fontWeight: 700, color: accent }}>
                    {metric.className}
                  </div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                    Output #{metric.modelOutputIndex}
                  </div>
                </div>
                {isTopCurrent && <Badge tone="cyan">Highest Numerical Output</Badge>}
              </div>

              {/* Current Image Sigmoid Strip */}
              <div
                style={{
                  padding: '7px 10px',
                  borderRadius: 'var(--radius-sm)',
                  background: 'rgba(94, 231, 242, 0.06)',
                  border: '1px solid rgba(94, 231, 242, 0.18)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 8,
                }}
              >
                <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                  Current Image Sigmoid Score
                </span>
                <span className="mono" style={{ fontSize: 13, fontWeight: 700, color: 'var(--accent-cyan)' }}>
                  {currentImageScore !== null ? formatScorePercent(currentImageScore) : '—'}
                </span>
              </div>

              {/* Validation Dataset Benchmark Block */}
              <div>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'baseline',
                  }}
                >
                  <span style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                    Validation AUROC
                  </span>
                  <span className="mono" style={{ fontSize: 16, fontWeight: 700 }}>
                    <AnimatedNumber value={metric.auroc} decimals={4} />
                  </span>
                </div>
                <div
                  className="mono"
                  style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}
                >
                  95% CI {formatValidationCi95(metric.aurocCi95)}
                </div>
                <ConfidenceIntervalBar
                  auroc={metric.auroc}
                  ci95={metric.aurocCi95}
                  accentColor={accent}
                />
              </div>

              {/* All Required Validation Metrics Grid */}
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: '1fr 1fr',
                  gap: 8,
                  paddingTop: 8,
                  borderTop: '1px solid var(--border-subtle)',
                  fontSize: 11.5,
                }}
              >
                <div>
                  <div style={{ color: 'var(--text-muted)' }}>Average Precision (AP)</div>
                  <div className="mono" style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                    {formatValidationDecimal(metric.averagePrecision)}
                  </div>
                </div>
                <div>
                  <div style={{ color: 'var(--text-muted)' }}>Validation Prevalence</div>
                  <div className="mono" style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                    {formatValidationPrevalencePct(metric.prevalencePct)}
                  </div>
                </div>
                <div>
                  <div style={{ color: 'var(--text-muted)' }}>Recall @ 0.50</div>
                  <div className="mono" style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                    {formatValidationDecimal(metric.recallAt050)}
                  </div>
                </div>
                <div>
                  <div style={{ color: 'var(--text-muted)' }}>Specificity @ 0.50</div>
                  <div className="mono" style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                    {formatValidationDecimal(metric.specificityAt050)}
                  </div>
                </div>
                <div style={{ gridColumn: '1 / -1' }}>
                  <div style={{ color: 'var(--text-muted)' }}>Validation Positives</div>
                  <div className="mono" style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                    {metric.positives.toLocaleString()} / {metric.validationTotal.toLocaleString()}{' '}
                    radiographs
                  </div>
                </div>
              </div>
            </motion.button>
          );
        })}
      </div>

      {/* 6. Scientific Interpretation & Limitations Footer */}
      <div
        style={{
          padding: '13px 15px',
          borderRadius: 'var(--radius-md)',
          background: 'rgba(245, 158, 11, 0.08)',
          border: '1px solid rgba(245, 158, 11, 0.24)',
        }}
      >
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            marginBottom: 8,
            fontSize: 12.5,
            fontWeight: 700,
            color: 'var(--status-amber)',
          }}
        >
          <ShieldAlert size={15} />
          <span>Scientific Interpretation &amp; Cohort Scope Notice</span>
        </div>
        <ul
          style={{
            margin: 0,
            paddingLeft: 18,
            display: 'grid',
            gap: 4,
            fontSize: 12,
            color: 'var(--text-secondary)',
            lineHeight: 1.5,
          }}
        >
          {VALIDATION_SCIENTIFIC_LIMITATIONS.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
        <div
          style={{
            marginTop: 8,
            paddingTop: 8,
            borderTop: '1px solid rgba(245, 158, 11, 0.16)',
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            gap: 8,
            fontSize: 11,
            color: 'var(--text-muted)',
          }}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
            <Layers size={12} />
            {PHASE5_VALIDATION_METADATA.sourceArtifactRef}
          </span>
          <span className="mono">{PHASE5_VALIDATION_METADATA.testSetStatus}</span>
        </div>
      </div>
    </Card>
  );
};
