import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { ChevronRight, LogIn, LogOut, Menu, PlusCircle, RefreshCw, UserCheck } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import { useBackendStatus } from '../../hooks/useBackendStatus';
import { Badge, type BadgeTone } from '../ui/Badge';
import { Button } from '../ui/Button';
import { ROUTE_META_EXTRAS, SIDEBAR_NAV_ITEMS } from './navItems';

export interface TopbarProps {
  onOpenMobileMenu: () => void;
}

export const Topbar: React.FC<TopbarProps> = ({ onOpenMobileMenu }) => {
  const location = useLocation();
  const { lifecycle, modelReady, latencyMs, isChecking, refreshNow } = useBackendStatus();
  const { authRequired, authenticated, user, openAuthModal, logout } = useAuth();

  const matchedNav = SIDEBAR_NAV_ITEMS.find((item) => location.pathname === item.path);
  const extraMeta = ROUTE_META_EXTRAS[location.pathname];

  let pageTitle = matchedNav?.label ?? extraMeta?.title ?? 'MedVision AI';
  let pageSubtitle =
    matchedNav?.description ??
    extraMeta?.subtitle ??
    'Explainable chest radiograph research platform';

  if (location.pathname.startsWith('/analysis/') && location.pathname !== '/analysis/new') {
    pageTitle = 'Analysis Results & Explainability';
    pageSubtitle = 'Sigmoid model scores, validation telemetry & Grad-CAM attribution';
  } else if (!matchedNav && !extraMeta && location.pathname !== '/dashboard') {
    pageTitle = 'Page Not Found';
    pageSubtitle = 'Requested workspace route does not exist';
  }

  const tone: BadgeTone =
    lifecycle === 'ready'
      ? 'green'
      : lifecycle === 'warming_up' || lifecycle === 'connecting' || lifecycle === 'busy' || lifecycle === 'degraded'
        ? 'amber'
        : 'red';

  const label =
    lifecycle === 'ready'
      ? 'Ready'
      : lifecycle === 'warming_up'
        ? 'Warming Up'
        : lifecycle === 'connecting'
          ? 'Connecting'
          : lifecycle === 'busy'
            ? 'Busy'
            : lifecycle === 'degraded'
              ? 'Degraded'
              : 'Offline';

  return (
    <header
      style={{
        position: 'sticky',
        top: 0,
        zIndex: 15,
        minHeight: 'var(--topbar-height)',
        background: 'var(--surface-glass-strong)',
        backdropFilter: 'blur(12px)',
        WebkitBackdropFilter: 'blur(12px)',
        borderBottom: '1px solid var(--border-subtle)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 16,
        padding: '10px 24px',
        flexWrap: 'wrap',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, minWidth: 0 }}>
        <button
          type="button"
          className="mv-mobile-menu-btn"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          style={{
            background: 'var(--surface-1)',
            border: '1px solid var(--border-strong)',
            color: 'var(--text-primary)',
            borderRadius: 9,
            width: 38,
            height: 38,
            alignItems: 'center',
            justifyContent: 'center',
            cursor: 'pointer',
            flexShrink: 0,
          }}
        >
          <Menu size={18} />
        </button>

        <div style={{ minWidth: 0 }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              fontSize: '0.76rem',
              color: 'var(--text-muted)',
            }}
          >
            <Link to="/dashboard" style={{ color: 'var(--accent-cyan)' }}>
              MedVision AI
            </Link>
            <ChevronRight size={13} />
            <span>{pageTitle}</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 10, flexWrap: 'wrap' }}>
            <h1 style={{ fontSize: '1.05rem', fontWeight: 600, margin: 0 }}>{pageTitle}</h1>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>{pageSubtitle}</span>
          </div>
        </div>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <Badge tone={tone} dot pulse={lifecycle === 'ready' || lifecycle === 'warming_up'}>
          {label}
          {latencyMs !== null && lifecycle === 'ready' ? ` (${latencyMs} ms)` : ''}
        </Badge>

        <Badge tone={modelReady ? 'cyan' : 'neutral'} mono>
          {modelReady ? 'DenseNet-121: Ready' : 'DenseNet-121: Standby'}
        </Badge>

        <button
          type="button"
          onClick={() => void refreshNow()}
          aria-label="Refresh backend status"
          title="Refresh backend readiness"
          style={{
            background: 'var(--surface-1)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--text-secondary)',
            borderRadius: 9,
            width: 34,
            height: 34,
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            cursor: 'pointer',
          }}
        >
          <RefreshCw
            size={15}
            style={{ animation: isChecking ? 'mvSpin 1s linear infinite' : undefined }}
          />
        </button>

        {authenticated && user ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Badge tone="violet" mono>
              <UserCheck size={12} style={{ marginRight: 4 }} />
              {user.username}
            </Badge>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => void logout()}
              leftIcon={<LogOut size={13} />}
              title="Sign out of session"
            >
              Sign Out
            </Button>
          </div>
        ) : (
          <Button
            size="sm"
            variant={authRequired ? 'primary' : 'secondary'}
            onClick={openAuthModal}
            leftIcon={<LogIn size={13} />}
          >
            {authRequired ? 'Sign In Required' : 'Sign In'}
          </Button>
        )}

        {location.pathname !== '/analysis/new' && (
          <Link to="/analysis/new">
            <Button size="sm" variant="primary" leftIcon={<PlusCircle size={14} />}>
              New Analysis
            </Button>
          </Link>
        )}
      </div>
    </header>
  );
};
