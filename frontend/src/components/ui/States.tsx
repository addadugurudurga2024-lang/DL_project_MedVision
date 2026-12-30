import React from 'react';
import { AlertTriangle, Inbox, RefreshCw, ShieldAlert } from 'lucide-react';
import { MANDATORY_RESEARCH_DISCLAIMER } from '../../constants/config';
import { Button } from './Button';

export const SkeletonBlock: React.FC<{
  height?: number | string;
  width?: number | string;
  style?: React.CSSProperties;
}> = ({ height = 20, width = '100%', style }) => (
  <div className="mv-skeleton" style={{ height, width, ...style }} aria-hidden="true" />
);

export const LoadingState: React.FC<{
  title?: string;
  description?: string;
  rows?: number;
}> = ({ title = 'Loading telemetry...', description, rows = 3 }) => (
  <div
    className="mv-surface"
    style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '12px' }}
    role="status"
    aria-live="polite"
  >
    <div style={{ display: 'flex', alignItems: 'center', gap: '10px', color: 'var(--accent-cyan)' }}>
      <RefreshCw size={17} style={{ animation: 'mvSpin 1.2s linear infinite' }} />
      <span style={{ fontWeight: 600, fontSize: '0.95rem' }}>{title}</span>
    </div>
    {description && (
      <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)' }}>{description}</p>
    )}
    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', marginTop: 4 }}>
      {Array.from({ length: rows }).map((_, i) => (
        <SkeletonBlock key={i} height={i === 0 ? 22 : 16} width={i === rows - 1 ? '68%' : '100%'} />
      ))}
    </div>
  </div>
);

export const EmptyState: React.FC<{
  title: string;
  description: string;
  icon?: React.ReactNode;
  action?: React.ReactNode;
}> = ({ title, description, icon, action }) => (
  <div
    className="mv-surface"
    style={{
      padding: '38px 24px',
      textAlign: 'center',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      gap: '12px',
    }}
  >
    <div
      style={{
        width: 48,
        height: 48,
        borderRadius: '14px',
        background: 'var(--accent-cyan-dim)',
        border: '1px solid rgba(94, 231, 242, 0.25)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        color: 'var(--accent-cyan)',
      }}
    >
      {icon ?? <Inbox size={22} />}
    </div>
    <h3 style={{ margin: 0, fontSize: '1.05rem', fontWeight: 600 }}>{title}</h3>
    <p style={{ margin: 0, maxWidth: '460px', fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
      {description}
    </p>
    {action && <div style={{ marginTop: 6 }}>{action}</div>}
  </div>
);

export const ErrorState: React.FC<{
  title: string;
  message: string;
  errorCode?: string;
  onRetry?: () => void;
  retryLabel?: string;
  children?: React.ReactNode;
}> = ({ title, message, errorCode, onRetry, retryLabel = 'Retry', children }) => (
  <div
    role="alert"
    style={{
      padding: '20px 22px',
      borderRadius: 'var(--radius-lg)',
      background: 'rgba(239, 68, 68, 0.08)',
      border: '1px solid rgba(239, 68, 68, 0.34)',
      display: 'flex',
      flexDirection: 'column',
      gap: '10px',
    }}
  >
    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, color: '#fca5a5' }}>
        <AlertTriangle size={18} />
        <strong style={{ fontSize: '0.98rem' }}>{title}</strong>
      </div>
      {errorCode && (
        <span
          className="mono"
          style={{
            fontSize: '0.75rem',
            padding: '3px 8px',
            borderRadius: '6px',
            background: 'rgba(239, 68, 68, 0.16)',
            color: '#fecaca',
          }}
        >
          {errorCode}
        </span>
      )}
    </div>
    <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--text-primary)' }}>{message}</p>
    {children}
    {onRetry && (
      <div style={{ marginTop: 4 }}>
        <Button variant="secondary" size="sm" onClick={onRetry} leftIcon={<RefreshCw size={14} />}>
          {retryLabel}
        </Button>
      </div>
    )}
  </div>
);

export const DisclaimerBanner: React.FC<{ compact?: boolean; customText?: string }> = ({
  compact = false,
  customText,
}) => (
  <div
    role="note"
    style={{
      display: 'flex',
      alignItems: 'flex-start',
      gap: '12px',
      padding: compact ? '11px 14px' : '14px 18px',
      borderRadius: 'var(--radius-md)',
      background: 'rgba(245, 158, 11, 0.08)',
      border: '1px solid rgba(245, 158, 11, 0.28)',
      fontSize: compact ? '0.82rem' : '0.86rem',
      color: '#fde68a',
    }}
  >
    <ShieldAlert size={17} style={{ flexShrink: 0, marginTop: 2, color: '#fbbf24' }} />
    <div>
      <strong style={{ color: '#fcd34d' }}>Research &amp; Educational Prototype Notice: </strong>
      <span style={{ color: 'var(--text-primary)' }}>
        {customText ?? MANDATORY_RESEARCH_DISCLAIMER}
      </span>
    </div>
  </div>
);
