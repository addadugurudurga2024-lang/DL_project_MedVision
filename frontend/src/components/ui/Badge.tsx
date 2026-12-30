import React from 'react';

export type BadgeTone = 'cyan' | 'blue' | 'violet' | 'green' | 'amber' | 'red' | 'neutral';

export interface BadgeProps {
  children: React.ReactNode;
  tone?: BadgeTone;
  dot?: boolean;
  pulse?: boolean;
  mono?: boolean;
  style?: React.CSSProperties;
}

const TONE_MAP: Record<BadgeTone, { bg: string; color: string; border: string; dot: string }> = {
  cyan: {
    bg: 'rgba(94, 231, 242, 0.12)',
    color: '#5ee7f2',
    border: 'rgba(94, 231, 242, 0.3)',
    dot: '#5ee7f2',
  },
  blue: {
    bg: 'rgba(124, 140, 255, 0.14)',
    color: '#9aa8ff',
    border: 'rgba(124, 140, 255, 0.32)',
    dot: '#7c8cff',
  },
  violet: {
    bg: 'rgba(167, 139, 250, 0.14)',
    color: '#c4b5fd',
    border: 'rgba(167, 139, 250, 0.34)',
    dot: '#a78bfa',
  },
  green: {
    bg: 'rgba(34, 197, 94, 0.14)',
    color: '#4ade80',
    border: 'rgba(34, 197, 94, 0.32)',
    dot: '#22c55e',
  },
  amber: {
    bg: 'rgba(245, 158, 11, 0.14)',
    color: '#fbbf24',
    border: 'rgba(245, 158, 11, 0.34)',
    dot: '#f59e0b',
  },
  red: {
    bg: 'rgba(239, 68, 68, 0.15)',
    color: '#fca5a5',
    border: 'rgba(239, 68, 68, 0.35)',
    dot: '#ef4444',
  },
  neutral: {
    bg: 'rgba(155, 170, 192, 0.1)',
    color: 'var(--text-secondary)',
    border: 'rgba(155, 170, 192, 0.22)',
    dot: '#9baac0',
  },
};

export const Badge: React.FC<BadgeProps> = ({
  children,
  tone = 'neutral',
  dot = false,
  pulse = false,
  mono = false,
  style,
}) => {
  const palette = TONE_MAP[tone];
  return (
    <span
      className={mono ? 'mono' : undefined}
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: '7px',
        padding: '4px 10px',
        borderRadius: '999px',
        fontSize: '0.76rem',
        fontWeight: 600,
        letterSpacing: '0.01em',
        background: palette.bg,
        color: palette.color,
        border: `1px solid ${palette.border}`,
        lineHeight: 1.25,
        whiteSpace: 'nowrap',
        ...style,
      }}
    >
      {dot && (
        <span
          aria-hidden="true"
          className={`mv-status-dot ${pulse ? 'mv-status-dot--pulse' : ''}`}
          style={{ backgroundColor: palette.dot }}
        />
      )}
      {children}
    </span>
  );
};
