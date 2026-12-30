import React from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { Cpu, ShieldCheck, Sparkles, XCircle } from 'lucide-react';
import { Button } from '../ui/Button';

export const PROCESSING_SEQUENCE_LABELS = [
  'Initializing Analysis',
  'Validating Image',
  'DenseNet-121 Inference',
] as const;

export interface AnalysisProcessingOverlayProps {
  activeStepIndex: number;
  onCancel: () => void;
}

export const AnalysisScanBeam: React.FC = () => {
  const prefersReduced = useReducedMotion();
  if (prefersReduced) {
    return null;
  }

  return (
    <motion.div
      aria-hidden="true"
      initial={{ top: '4%' }}
      animate={{ top: ['4%', '92%', '4%'] }}
      transition={{ duration: 2.8, repeat: Infinity, ease: 'easeInOut' }}
      style={{
        position: 'absolute',
        left: 0,
        right: 0,
        height: 2,
        background: 'linear-gradient(90deg, transparent, #5ee7f2, #a78bfa, transparent)',
        boxShadow: '0 0 18px rgba(94, 231, 242, 0.75)',
        pointerEvents: 'none',
        zIndex: 3,
      }}
    />
  );
};

export const AnalysisProcessingPanel: React.FC<AnalysisProcessingOverlayProps> = ({
  activeStepIndex,
  onCancel,
}) => {
  const prefersReduced = useReducedMotion();

  const stepIcons = [Sparkles, ShieldCheck, Cpu];

  return (
    <motion.div
      initial={prefersReduced ? undefined : { opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2 }}
      style={{
        padding: '16px',
        borderRadius: '14px',
        background: 'rgba(11, 18, 32, 0.85)',
        border: '1px solid rgba(94, 231, 242, 0.34)',
        display: 'flex',
        flexDirection: 'column',
        gap: 12,
      }}
      aria-live="polite"
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--accent-cyan)', fontWeight: 600, fontSize: '0.92rem' }}>
          <Cpu size={17} aria-hidden="true" />
          <span>Running CPU Inference</span>
        </div>
        <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
          Cosmetic Status
        </span>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        {PROCESSING_SEQUENCE_LABELS.map((label, idx) => {
          const Icon = stepIcons[idx] ?? Sparkles;
          const active = idx === activeStepIndex;
          const prior = idx < activeStepIndex;
          return (
            <div
              key={label}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                padding: '9px 11px',
                borderRadius: '10px',
                background: active
                  ? 'rgba(94, 231, 242, 0.08)'
                  : 'rgba(7, 11, 20, 0.45)',
                border: active
                  ? '1px solid rgba(94, 231, 242, 0.35)'
                  : '1px solid var(--border-subtle)',
                color: active
                  ? 'var(--text-primary)'
                  : prior
                    ? 'var(--accent-cyan)'
                    : 'var(--text-muted)',
              }}
            >
              <Icon size={15} aria-hidden="true" />
              <span style={{ fontSize: '0.84rem', fontWeight: active ? 600 : 500 }}>{label}</span>
              {active && !prefersReduced && (
                <span
                  className="mv-status-dot mv-status-dot--pulse"
                  style={{
                    marginLeft: 'auto',
                    width: 7,
                    height: 7,
                    backgroundColor: 'var(--accent-cyan)',
                  }}
                />
              )}
            </div>
          );
        })}
      </div>

      <p style={{ margin: 0, fontSize: '0.75rem', color: 'var(--text-muted)' }}>
        Visual wait sequence only. Measured backend validation, preprocessing, and CPU forward timings appear upon completion.
      </p>

      <Button
        size="md"
        variant="danger"
        onClick={onCancel}
        leftIcon={<XCircle size={15} />}
        style={{ width: '100%' }}
      >
        Cancel Request
      </Button>
    </motion.div>
  );
};
