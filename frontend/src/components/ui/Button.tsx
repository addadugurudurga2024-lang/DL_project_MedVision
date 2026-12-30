import React from 'react';

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger' | 'violet';
  size?: 'sm' | 'md' | 'lg';
  isLoading?: boolean;
  leftIcon?: React.ReactNode;
  rightIcon?: React.ReactNode;
}

const VARIANT_STYLES: Record<NonNullable<ButtonProps['variant']>, React.CSSProperties> = {
  primary: {
    background: 'linear-gradient(135deg, #5ee7f2 0%, #7c8cff 100%)',
    color: '#070b14',
    border: '1px solid rgba(94, 231, 242, 0.45)',
    fontWeight: 600,
    boxShadow: '0 8px 24px -8px rgba(94, 231, 242, 0.45)',
  },
  secondary: {
    background: 'var(--surface-2)',
    color: 'var(--text-primary)',
    border: '1px solid var(--border-strong)',
    fontWeight: 500,
  },
  ghost: {
    background: 'transparent',
    color: 'var(--text-secondary)',
    border: '1px solid var(--border-subtle)',
    fontWeight: 500,
  },
  danger: {
    background: 'rgba(239, 68, 68, 0.16)',
    color: '#fca5a5',
    border: '1px solid rgba(239, 68, 68, 0.4)',
    fontWeight: 600,
  },
  violet: {
    background: 'linear-gradient(135deg, rgba(167, 139, 250, 0.25), rgba(124, 140, 255, 0.22))',
    color: 'var(--text-primary)',
    border: '1px solid rgba(167, 139, 250, 0.45)',
    fontWeight: 600,
  },
};

const SIZE_STYLES: Record<NonNullable<ButtonProps['size']>, React.CSSProperties> = {
  sm: { padding: '6px 12px', fontSize: '0.82rem', borderRadius: '8px', gap: '6px' },
  md: { padding: '9px 16px', fontSize: '0.9rem', borderRadius: '10px', gap: '8px' },
  lg: { padding: '12px 22px', fontSize: '0.96rem', borderRadius: '12px', gap: '10px' },
};

export const Button: React.FC<ButtonProps> = ({
  variant = 'primary',
  size = 'md',
  isLoading = false,
  leftIcon,
  rightIcon,
  disabled,
  children,
  style,
  type = 'button',
  ...rest
}) => {
  const isDisabled = Boolean(disabled || isLoading);
  const variantStyle: React.CSSProperties =
    isDisabled && (variant === 'primary' || variant === 'violet')
      ? {
          background: 'var(--surface-2)',
          color: 'var(--text-muted)',
          border: '1px solid var(--border-subtle)',
          fontWeight: 600,
          boxShadow: 'none',
        }
      : VARIANT_STYLES[variant];

  return (
    <button
      type={type}
      disabled={isDisabled}
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        justifyContent: 'center',
        cursor: isDisabled ? 'not-allowed' : 'pointer',
        opacity: isDisabled ? 0.72 : 1,
        transition: 'transform 140ms ease, filter 160ms ease, opacity 160ms ease, border-color 160ms ease',
        whiteSpace: 'nowrap',
        lineHeight: 1.2,
        ...variantStyle,
        ...SIZE_STYLES[size],
        ...style,
      }}
      onMouseDown={(e) => {
        if (!isDisabled) {
          e.currentTarget.style.transform = 'scale(0.985)';
        }
      }}
      onMouseUp={(e) => {
        e.currentTarget.style.transform = 'scale(1)';
      }}
      onMouseLeave={(e) => {
        e.currentTarget.style.transform = 'scale(1)';
      }}
      {...rest}
    >
      {isLoading ? (
        <span
          aria-hidden="true"
          style={{
            width: 14,
            height: 14,
            borderRadius: '999px',
            border: '2px solid currentColor',
            borderTopColor: 'transparent',
            display: 'inline-block',
            animation: 'mvSpin 0.8s linear infinite',
          }}
        />
      ) : (
        leftIcon
      )}
      <span>{children}</span>
      {!isLoading && rightIcon}
    </button>
  );
};
