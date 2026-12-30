import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { X } from 'lucide-react';
import { STORAGE_KEYS } from '../../constants/config';
import { pageVariants } from '../../constants/motion';
import { Sidebar } from './Sidebar';
import { Topbar } from './Topbar';

export interface AppShellProps {
  children: React.ReactNode;
  routeKey: string;
}

export const AppShell: React.FC<AppShellProps> = ({ children, routeKey }) => {
  const prefersReduced = useReducedMotion();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [collapsed, setCollapsed] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(STORAGE_KEYS.SIDEBAR_COLLAPSED) === 'true';
    } catch {
      return false;
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.SIDEBAR_COLLAPSED, String(collapsed));
    } catch {
      // ignore non-critical storage restriction
    }
  }, [collapsed]);

  return (
    <>
      <div className="mv-ambient-bg" aria-hidden="true" />
      <div className="mv-shell">
        <Sidebar collapsed={collapsed} onToggleCollapse={() => setCollapsed((c) => !c)} />

        {/* Mobile Drawer */}
        <AnimatePresence>
          {mobileOpen && (
            <motion.div
              initial={prefersReduced ? undefined : { opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={prefersReduced ? undefined : { opacity: 0 }}
              onClick={() => setMobileOpen(false)}
              style={{
                position: 'fixed',
                inset: 0,
                zIndex: 60,
                background: 'rgba(4, 7, 14, 0.72)',
                backdropFilter: 'blur(4px)',
                display: 'flex',
              }}
            >
              <motion.div
                initial={prefersReduced ? undefined : { x: -280 }}
                animate={{ x: 0 }}
                exit={prefersReduced ? undefined : { x: -280 }}
                transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                onClick={(e) => e.stopPropagation()}
                style={{ width: 274, height: '100%', position: 'relative' }}
              >
                <button
                  type="button"
                  onClick={() => setMobileOpen(false)}
                  aria-label="Close navigation menu"
                  style={{
                    position: 'absolute',
                    top: 14,
                    right: 12,
                    zIndex: 70,
                    background: 'var(--surface-2)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--text-primary)',
                    borderRadius: 8,
                    width: 32,
                    height: 32,
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    cursor: 'pointer',
                  }}
                >
                  <X size={16} />
                </button>
                <Sidebar
                  collapsed={false}
                  onToggleCollapse={() => {}}
                  mobile
                  onNavigate={() => setMobileOpen(false)}
                />
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>

        <div className="mv-main-column">
          <Topbar onOpenMobileMenu={() => setMobileOpen(true)} />
          <main className="mv-page-container">
            <AnimatePresence mode="wait">
              <motion.div
                key={routeKey}
                variants={prefersReduced ? undefined : pageVariants}
                initial="initial"
                animate="animate"
                exit="exit"
              >
                {children}
              </motion.div>
            </AnimatePresence>
          </main>
        </div>
      </div>
    </>
  );
};
