import React, { useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { ChevronDown, ChevronUp, Info } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { LabelPrediction } from '../../types/api';
import { formatScorePercent } from '../../utils/formatters';
import { Badge } from '../ui/Badge';
import { Card } from '../ui/Card';

const BAR_COLORS = ['#5ee7f2', '#7c8cff', '#a78bfa', '#38bdf8'];

export interface ScoreVisualizationsProps {
  predictions: LabelPrediction[];
}

export const ScoreVisualizations: React.FC<ScoreVisualizationsProps> = ({ predictions }) => {
  const prefersReduced = useReducedMotion();
  const [expandedLabel, setExpandedLabel] = useState<string | null>(null);

  const ranked = [...predictions].sort((a, b) => b.score - a.score);
  const chartData = ranked.map((p) => ({
    label: p.label,
    scorePct: Number((p.score * 100).toFixed(2)),
    rawLogit: p.raw_logit,
    score: p.score,
    scoreType: p.score_type,
  }));

  const radarData = predictions.map((p) => ({
    label: p.label,
    scorePct: Number((p.score * 100).toFixed(2)),
    fullMark: 100,
  }));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <style>{`
        .mv-charts-grid {
          display: grid;
          grid-template-columns: minmax(0, 1.25fr) minmax(0, 0.75fr);
          gap: 18px;
        }
        @media (max-width: 980px) {
          .mv-charts-grid {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      <div className="mv-charts-grid">
        {/* Ranked Horizontal Bar Visualization */}
        <Card padding="22px">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8, flexWrap: 'wrap', gap: 8 }}>
            <h3 style={{ margin: 0, fontSize: '1.05rem', fontWeight: 600 }}>
              Ranked Model Output Scores (Sigmoid)
            </h3>
            <Badge tone="cyan">Non-Exclusive [0–100%]</Badge>
          </div>
          <p style={{ margin: '0 0 14px', fontSize: '0.83rem', color: 'var(--text-secondary)' }}>
            Current-image element-wise sigmoid scores (0–100% display scale; uncalibrated, not diagnostic probabilities).
          </p>

          <div style={{ width: '100%', height: 258 }} role="img" aria-label="Ranked horizontal bar chart of current image sigmoid output scores">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 4, right: 26, left: 16, bottom: 22 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(155,170,192,0.12)" horizontal={false} />
                <XAxis
                  type="number"
                  domain={[0, 100]}
                  tickFormatter={(v) => `${v}%`}
                  stroke="#9baac0"
                  fontSize={12}
                  label={{
                    value: 'Sigmoid Output (0–100%)',
                    position: 'insideBottom',
                    offset: -12,
                    fill: '#9baac0',
                    fontSize: 11,
                  }}
                />
                <YAxis
                  type="category"
                  dataKey="label"
                  stroke="#f3f6fc"
                  width={106}
                  fontSize={12.5}
                />
                <Tooltip
                  cursor={{ fill: 'rgba(94, 231, 242, 0.06)' }}
                  contentStyle={{
                    backgroundColor: '#0b1220',
                    border: '1px solid rgba(94,231,242,0.35)',
                    borderRadius: 10,
                    color: '#f3f6fc',
                    fontSize: '0.82rem',
                  }}
                  formatter={(value: unknown, _name: unknown, props: { payload?: { rawLogit?: number } }) => [
                    `${Number(value).toFixed(2)}% (logit: ${props.payload?.rawLogit?.toFixed(4) ?? '—'})`,
                    'Current Image Sigmoid Score',
                  ]}
                />
                <Bar
                  dataKey="scorePct"
                  radius={[0, 8, 8, 0]}
                  barSize={24}
                  isAnimationActive={!prefersReduced}
                >
                  {chartData.map((entry, idx) => (
                    <Cell key={entry.label} fill={BAR_COLORS[idx % BAR_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* Complementary Radar Comparison */}
        <Card padding="22px">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8, flexWrap: 'wrap', gap: 8 }}>
            <h3 style={{ margin: 0, fontSize: '1.05rem', fontWeight: 600 }}>
              Experimental Score Profile
            </h3>
            <Badge tone="violet">Profile View</Badge>
          </div>
          <p style={{ margin: '0 0 10px', fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Relative multi-label sigmoid profile (0–100% scale) across the four target classes.
          </p>

          <div style={{ width: '100%', height: 245 }} role="img" aria-label="Radar chart comparing relative sigmoid model output scores across four classes">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart cx="50%" cy="50%" outerRadius="72%" data={radarData}>
                <PolarGrid stroke="rgba(155,170,192,0.18)" />
                <PolarAngleAxis dataKey="label" tick={{ fill: '#f3f6fc', fontSize: 11.5 }} />
                <PolarRadiusAxis
                  angle={30}
                  domain={[0, 100]}
                  tick={{ fill: '#6c7e98', fontSize: 10 }}
                />
                <Radar
                  name="Model output score (%)"
                  dataKey="scorePct"
                  stroke="#a78bfa"
                  fill="#5ee7f2"
                  fillOpacity={0.28}
                  isAnimationActive={!prefersReduced}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b1220',
                    border: '1px solid rgba(167,139,250,0.4)',
                    borderRadius: 10,
                    color: '#f3f6fc',
                    fontSize: '0.82rem',
                  }}
                  formatter={(v: unknown) => [`${Number(v).toFixed(2)}%`, 'Current Image Sigmoid Score']}
                />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Expandable Score Cards & Accessible Numerical Summary */}
      <Card padding="22px">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 14, flexWrap: 'wrap' }}>
          <div>
            <h3 style={{ margin: 0, fontSize: '1.05rem', fontWeight: 600 }}>
              Detailed Class Output Breakdown
            </h3>
            <p style={{ margin: 0, fontSize: '0.83rem', color: 'var(--text-secondary)' }}>
              Click any pathology card to inspect raw logits and sigmoid scoring mechanics.
            </p>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))', gap: 12 }}>
          {ranked.map((pred, idx) => {
            const isExpanded = expandedLabel === pred.label;
            const pct = Math.min(100, Math.max(0, pred.score * 100));
            const color = BAR_COLORS[idx % BAR_COLORS.length];

            return (
              <div
                key={pred.label}
                style={{
                  borderRadius: '12px',
                  background: 'var(--surface-2)',
                  border: `1px solid ${isExpanded ? color : 'var(--border-subtle)'}`,
                  overflow: 'hidden',
                }}
              >
                <button
                  type="button"
                  aria-expanded={isExpanded}
                  onClick={() => setExpandedLabel(isExpanded ? null : pred.label)}
                  style={{
                    width: '100%',
                    textAlign: 'left',
                    background: 'transparent',
                    border: 'none',
                    padding: '14px 16px',
                    color: 'var(--text-primary)',
                    cursor: 'pointer',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 10,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', width: '100%', gap: 8, flexWrap: 'wrap' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                      <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700 }}>
                        #{idx + 1}
                      </span>
                      <span style={{ fontWeight: 600, fontSize: '0.94rem' }}>{pred.label}</span>
                      {idx === 0 && (
                        <Badge tone="cyan">Highest Numerical Model Output</Badge>
                      )}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <span className="mono" style={{ fontWeight: 700, color }}>
                        {formatScorePercent(pred.score)}
                      </span>
                      {isExpanded ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                    </div>
                  </div>

                  <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                    <span>Current Image Sigmoid: {pred.score.toFixed(4)}</span>
                    <span>Logit: {pred.raw_logit.toFixed(4)}</span>
                  </div>

                  {/* Animated progress bar */}
                  <div
                    style={{
                      height: 8,
                      width: '100%',
                      borderRadius: 999,
                      background: 'rgba(7, 11, 20, 0.7)',
                      overflow: 'hidden',
                    }}
                  >
                    <motion.div
                      initial={prefersReduced ? { width: `${pct}%` } : { width: 0 }}
                      animate={{ width: `${pct}%` }}
                      transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
                      style={{
                        height: '100%',
                        borderRadius: 999,
                        background: color,
                      }}
                    />
                  </div>
                </button>

                {isExpanded && (
                  <div
                    style={{
                      padding: '0 16px 14px',
                      borderTop: '1px solid var(--border-subtle)',
                      paddingTop: 10,
                      fontSize: '0.8rem',
                      color: 'var(--text-secondary)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 5,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span>Current Image Sigmoid Score</span>
                      <span className="mono" style={{ color: 'var(--text-primary)' }}>{pred.score.toFixed(6)}</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span>Raw model logit (z)</span>
                      <span className="mono" style={{ color: 'var(--text-primary)' }}>{pred.raw_logit.toFixed(6)}</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span>Output type</span>
                      <span className="mono">{pred.score_type}</span>
                    </div>
                    <div
                      style={{
                        marginTop: 4,
                        display: 'flex',
                        alignItems: 'flex-start',
                        gap: 6,
                        fontSize: '0.75rem',
                        color: 'var(--text-muted)',
                      }}
                    >
                      <Info size={13} style={{ flexShrink: 0, marginTop: 2 }} />
                      <span>
                        Computed as 1 / (1 + e^-z) independently of the other three outputs.
                      </span>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </Card>
    </div>
  );
};
