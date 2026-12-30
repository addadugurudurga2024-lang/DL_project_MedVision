import React from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { cardVariants } from '../../constants/motion';

export interface CardProps {
  children: React.ReactNode;
  glass?: boolean;
  interactive?: boolean;
  padding?: string;
  glow?: 'none' | 'cyan' | 'violet';
  style?: React.CSSProperties;
  className?: string;
  onClick?: () => void;
}

export const Card: React.FC<CardProps> = ({
  children,
  glass = false,
  interactive = false,
  padding = '20px',
  glow = 'none',
  style,
  className = '',
  onClick,
}) => {
  const prefersReduced = useReducedMotion();

  const glowStyle: React.CSSProperties =
    glow === 'cyan'
      ? { borderColor: 'var(--border-glow-cyan)', boxShadow: 'var(--shadow-card), var(--glow-cyan)' }
      : glow === 'violet'
        ? { borderColor: 'var(--border-glow-violet)', boxShadow: 'var(--shadow-card), var(--glow-violet)' }
        : {};

  return (
    <motion.div
      variants={prefersReduced ? undefined : cardVariants}
      initial={prefersReduced ? false : 'initial'}
      animate="animate"
      whileHover={interactive && !prefersReduced ? { y: -3, transition: { duration: 0.18 } } : undefined}
      onClick={onClick}
      className={`${glass ? 'mv-surface-glass' : 'mv-surface'} ${className}`}
      style={{
        padding,
        cursor: onClick ? 'pointer' : undefined,
        ...glowStyle,
        ...style,
      }}
    >
      {children}
    </motion.div>
  );
};
