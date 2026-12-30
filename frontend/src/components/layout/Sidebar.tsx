import React from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { motion, useReducedMotion } from 'framer-motion';
import { ChevronLeft, ChevronRight, Sparkles } from 'lucide-react';
import { useBackendStatus } from '../../hooks/useBackendStatus';
import { SIDEBAR_NAV_ITEMS } from './navItems';

export interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobile?: boolean;
  onNavigate?: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  collapsed,
  onToggleCollapse,
  mobile = false,
  onNavigate,
}) => {
  const location = useLocation();
  const prefersReduced = useReducedMotion();
  const { lifecycle, modelReady, health } = useBackendStatus();

  const effectiveCollapsed = mobile ? false : collapsed;
  const width = effectiveCollapsed ? 'var(--sidebar-collapsed)' : 'var(--sidebar-width)';

  const statusColor =
    lifecycle === 'ready'
      ? 'var(--status-green)'
      : lifecycle === 'warming_up' || lifecycle === 'connecting'
        ? 'var(--status-amber)'
        : lifecycle === 'degraded'
          ? 'var(--status-amber)'
          : 'var(--status-red)';

  const statusLabel =
    lifecycle === 'ready'
      ? 'Backend Ready'
      : lifecycle === 'warming_up'
        ? 'Warming Up'
        : lifecycle === 'connecting'
          ? 'Connecting'
          : lifecycle === 'degraded'
            ? 'Degraded'
            : 'Offline';

  return (
    <aside
      aria-label="Primary navigation"
      className={mobile ? undefined : 'mv-desktop-sidebar'}
      style={{
        width,
        minWidth: width,
        flexDirection: 'column',
        justifyContent: 'space-between',
        background: 'rgba(11, 18, 32, 0.94)',
        borderRight: '1px solid var(--border-subtle)',
        height: mobile ? '100%' : '100vh',
        position: mobile ? 'relative' : 'sticky',
        top: 0,
        transition: prefersReduced ? undefined : 'width 220ms cubic-bezier(0.22, 1, 0.36, 1)',
        padding: effectiveCollapsed ? '16px 10px' : '18px 14px',
        zIndex: 20,
      }}
    >
      <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        {/* Brand Header */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: effectiveCollapsed ? 'center' : 'space-between',
            gap: 10,
            padding: '4px 6px',
          }}
        >
          <NavLink
            to="/dashboard"
            onClick={onNavigate}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 11,
              minWidth: 0,
            }}
          >
            <div
              style={{
                width: 36,
                height: 36,
                borderRadius: 11,
                background: 'linear-gradient(135deg, rgba(94,231,242,0.2), rgba(167,139,250,0.22))',
                border: '1px solid rgba(94, 231, 242, 0.36)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: 'var(--accent-cyan)',
                flexShrink: 0,
                boxShadow: 'var(--glow-cyan)',
              }}
            >
              <Sparkles size={18} />
            </div>
            {!effectiveCollapsed && (
              <div style={{ minWidth: 0 }}>
                <div style={{ fontWeight: 700, fontSize: '1.02rem', letterSpacing: '-0.01em' }}>
                  MedVision <span style={{ color: 'var(--accent-cyan)' }}>AI</span>
                </div>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                  Imaging Research Platform
                </div>
              </div>
            )}
          </NavLink>
        </div>

        {/* Navigation Links */}
        <nav style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          {SIDEBAR_NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive =
              location.pathname === item.path ||
              (item.path === '/analysis/new' &&
                location.pathname.startsWith('/analysis/') &&
                location.pathname !== '/analysis/new' &&
                false);

            return (
              <NavLink
                key={item.path}
                to={item.path}
                onClick={onNavigate}
                title={effectiveCollapsed ? item.label : undefined}
                style={{
                  position: 'relative',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: effectiveCollapsed ? 'center' : 'flex-start',
                  gap: 12,
                  padding: effectiveCollapsed ? '11px' : '10px 12px',
                  borderRadius: '11px',
                  color: isActive ? 'var(--text-primary)' : 'var(--text-secondary)',
                  fontWeight: isActive ? 600 : 500,
                  fontSize: '0.9rem',
                  transition: 'color 150ms ease, background 150ms ease',
                }}
              >
                {isActive && (
                  <motion.div
                    layoutId={mobile ? 'mv-mobile-nav-pill' : 'mv-desktop-nav-pill'}
                    transition={prefersReduced ? { duration: 0 } : { type: 'spring', stiffness: 360, damping: 30 }}
                    style={{
                      position: 'absolute',
                      inset: 0,
                      borderRadius: '11px',
                      background:
                        'linear-gradient(90deg, rgba(94, 231, 242, 0.14) 0%, rgba(124, 140, 255, 0.1) 100%)',
                      border: '1px solid rgba(94, 231, 242, 0.3)',
                      zIndex: 0,
                    }}
                  />
                )}
                <Icon
                  size={18}
                  style={{
                    position: 'relative',
                    zIndex: 1,
                    color: isActive ? 'var(--accent-cyan)' : 'currentColor',
                    flexShrink: 0,
                  }}
                />
                {!effectiveCollapsed && (
                  <span style={{ position: 'relative', zIndex: 1, whiteSpace: 'nowrap' }}>
                    {item.label}
                  </span>
                )}
              </NavLink>
            );
          })}
        </nav>
      </div>

      {/* Sidebar Footer: Live Connection, Model, Version & Collapse */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10, paddingTop: 14, borderTop: '1px solid var(--border-subtle)' }}>
        <div
          style={{
            padding: effectiveCollapsed ? '10px 6px' : '11px 12px',
            borderRadius: '12px',
            background: 'rgba(17, 26, 43, 0.85)',
            border: '1px solid var(--border-subtle)',
            display: 'flex',
            flexDirection: 'column',
            gap: 6,
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: effectiveCollapsed ? 'center' : 'space-between',
              gap: 8,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span
                aria-hidden="true"
                className={`mv-status-dot ${lifecycle === 'ready' || lifecycle === 'warming_up' ? 'mv-status-dot--pulse' : ''}`}
                style={{ backgroundColor: statusColor }}
              />
              {!effectiveCollapsed && (
                <span style={{ fontSize: '0.8rem', fontWeight: 600 }}>{statusLabel}</span>
              )}
            </div>
            {!effectiveCollapsed && health?.version && (
              <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                v{health.version}
              </span>
            )}
          </div>
          {!effectiveCollapsed && (
            <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', display: 'flex', justifyContent: 'space-between' }}>
              <span>DenseNet-121</span>
              <span style={{ color: modelReady ? 'var(--status-green)' : 'var(--text-muted)' }}>
                {modelReady ? 'CPU Ready' : 'Standby'}
              </span>
            </div>
          )}
        </div>

        {!mobile && (
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={effectiveCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: effectiveCollapsed ? 'center' : 'space-between',
              gap: 8,
              width: '100%',
              padding: '8px 10px',
              borderRadius: '10px',
              background: 'transparent',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-secondary)',
              fontSize: '0.8rem',
              cursor: 'pointer',
            }}
          >
            {!effectiveCollapsed && <span>Collapse panel</span>}
            {effectiveCollapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
          </button>
        )}
      </div>
    </aside>
  );
};
