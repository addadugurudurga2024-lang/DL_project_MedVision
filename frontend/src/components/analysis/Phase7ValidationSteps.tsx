import React from 'react';
import { CheckCircle2, Clock, MinusCircle, ShieldAlert, XCircle } from 'lucide-react';
import type { ValidationSummary } from '../../types/api';
import {
  evaluateValidationSteps,
  type StepOutcomeState,
} from '../../utils/validationState';
import { Badge, type BadgeTone } from '../ui/Badge';

export interface Phase7ValidationStepsProps {
  validationSummary?: ValidationSummary | null;
  errorCode?: string | null;
  isChecking?: boolean;
  backendUnavailable?: boolean;
  experimentalRasterAllowed?: boolean;
}

const STATE_TONE: Record<StepOutcomeState, BadgeTone> = {
  passed: 'green',
  rejected: 'red',
  indeterminate: 'amber',
  unavailable: 'neutral',
  not_evaluated: 'neutral',
};

const STATE_COLOR: Record<StepOutcomeState, string> = {
  passed: 'var(--status-green)',
  rejected: 'var(--status-red)',
  indeterminate: 'var(--status-amber)',
  unavailable: 'var(--text-muted)',
  not_evaluated: 'var(--text-muted)',
};

export const Phase7ValidationSteps: React.FC<Phase7ValidationStepsProps> = ({
  validationSummary,
  errorCode,
  isChecking = false,
  backendUnavailable = false,
  experimentalRasterAllowed = false,
}) => {
  const steps = evaluateValidationSteps({
    validationSummary,
    errorCode,
    isChecking,
    backendUnavailable,
    experimentalRasterAllowed,
  });

  const renderIcon = (state: StepOutcomeState) => {
    switch (state) {
      case 'passed':
        return <CheckCircle2 size={16} aria-hidden="true" />;
      case 'rejected':
        return <XCircle size={16} aria-hidden="true" />;
      case 'indeterminate':
        return <ShieldAlert size={16} aria-hidden="true" />;
      case 'unavailable':
        return <MinusCircle size={16} aria-hidden="true" />;
      default:
        return <Clock size={16} aria-hidden="true" />;
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
      {steps.map((step) => {
        const borderColor =
          step.state === 'rejected'
            ? 'rgba(239, 68, 68, 0.34)'
            : step.state === 'indeterminate'
              ? 'rgba(245, 158, 11, 0.34)'
              : step.state === 'passed'
                ? 'rgba(34, 197, 94, 0.25)'
                : 'var(--border-subtle)';

        const bg =
          step.state === 'rejected'
            ? 'rgba(239, 68, 68, 0.06)'
            : step.state === 'indeterminate'
              ? 'rgba(245, 158, 11, 0.06)'
              : step.state === 'passed'
                ? 'rgba(34, 197, 94, 0.04)'
                : 'rgba(11, 18, 32, 0.52)';

        return (
          <div
            key={step.key}
            style={{
              display: 'flex',
              alignItems: 'flex-start',
              justifyContent: 'space-between',
              gap: 10,
              padding: '10px 12px',
              borderRadius: '11px',
              background: bg,
              border: `1px solid ${borderColor}`,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: 10, minWidth: 0 }}>
              <div style={{ marginTop: 2, color: STATE_COLOR[step.state], flexShrink: 0 }}>
                {renderIcon(step.state)}
              </div>
              <div style={{ minWidth: 0 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                  <span className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>
                    {step.tierLabel}
                  </span>
                  <span style={{ fontSize: '0.84rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                    {step.title}
                  </span>
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginTop: 2 }}>
                  {step.detailText ?? step.description}
                </div>
              </div>
            </div>

            <div style={{ flexShrink: 0 }}>
              <Badge tone={STATE_TONE[step.state]}>{step.statusLabel}</Badge>
            </div>
          </div>
        );
      })}
    </div>
  );
};
