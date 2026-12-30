import React, { useEffect, useState } from 'react';
import { Lock, LogIn, ShieldCheck, UserPlus, X } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import { Button } from '../ui/Button';

export const AuthModal: React.FC = () => {
  const {
    authRequired,
    authenticated,
    authModalOpen,
    closeAuthModal,
    login,
    register,
  } = useAuth();

  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [identifier, setIdentifier] = useState('');
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!authModalOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && (!authRequired || authenticated)) {
        closeAuthModal();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [authModalOpen, authRequired, authenticated, closeAuthModal]);

  if (!authModalOpen) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setSubmitting(true);
    try {
      if (mode === 'login') {
        await login(identifier.trim(), password);
      } else {
        await register(username.trim(), email.trim(), password);
      }
      setPassword('');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Authentication failed.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="mv-auth-modal-title"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 80,
        background: 'rgba(4, 7, 14, 0.78)',
        backdropFilter: 'blur(6px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
      }}
    >
      <div
        style={{
          width: '100%',
          maxWidth: 440,
          background: 'var(--surface-2)',
          border: '1px solid var(--border-strong)',
          borderRadius: 16,
          padding: 24,
          boxShadow: '0 24px 60px rgba(0, 0, 0, 0.55)',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div
              style={{
                width: 34,
                height: 34,
                borderRadius: 9,
                background: 'rgba(94, 231, 242, 0.14)',
                border: '1px solid rgba(94, 231, 242, 0.35)',
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: 'var(--accent-cyan)',
              }}
            >
              <Lock size={16} />
            </div>
            <div>
              <h2 id="mv-auth-modal-title" style={{ margin: 0, fontSize: '1.05rem', fontWeight: 600 }}>
                {mode === 'login' ? 'Researcher Sign In' : 'Create Researcher Account'}
              </h2>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                {authRequired
                  ? 'Authentication is enabled for analysis & scoped MongoDB history.'
                  : 'Optional researcher session for personal MongoDB history isolation.'}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={closeAuthModal}
            aria-label="Close authentication modal"
            style={{
              background: 'transparent',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-secondary)',
              borderRadius: 8,
              width: 30,
              height: 30,
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
            }}
          >
            <X size={15} />
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginBottom: 16 }}>
          <button
            type="button"
            onClick={() => {
              setMode('login');
              setErrorMsg(null);
            }}
            style={{
              padding: '8px 12px',
              borderRadius: 9,
              border: `1px solid ${mode === 'login' ? 'var(--accent-cyan)' : 'var(--border-subtle)'}`,
              background: mode === 'login' ? 'rgba(94, 231, 242, 0.12)' : 'var(--surface-1)',
              color: mode === 'login' ? 'var(--accent-cyan)' : 'var(--text-secondary)',
              fontWeight: 500,
              fontSize: '0.84rem',
              cursor: 'pointer',
            }}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('register');
              setErrorMsg(null);
            }}
            style={{
              padding: '8px 12px',
              borderRadius: 9,
              border: `1px solid ${mode === 'register' ? 'var(--accent-cyan)' : 'var(--border-subtle)'}`,
              background: mode === 'register' ? 'rgba(94, 231, 242, 0.12)' : 'var(--surface-1)',
              color: mode === 'register' ? 'var(--accent-cyan)' : 'var(--text-secondary)',
              fontWeight: 500,
              fontSize: '0.84rem',
              cursor: 'pointer',
            }}
          >
            Register
          </button>
        </div>

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {mode === 'login' ? (
            <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: '0.82rem' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Username or Email</span>
              <input
                type="text"
                required
                value={identifier}
                onChange={(e) => setIdentifier(e.target.value)}
                placeholder="researcher or name@lab.org"
                autoComplete="username"
                style={{
                  background: 'var(--surface-1)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 9,
                  padding: '9px 12px',
                  color: 'var(--text-primary)',
                  fontSize: '0.88rem',
                }}
              />
            </label>
          ) : (
            <>
              <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: '0.82rem' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Username (3-32 chars)</span>
                <input
                  type="text"
                  required
                  minLength={3}
                  maxLength={32}
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="researcher_01"
                  autoComplete="username"
                  style={{
                    background: 'var(--surface-1)',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 9,
                    padding: '9px 12px',
                    color: 'var(--text-primary)',
                    fontSize: '0.88rem',
                  }}
                />
              </label>
              <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: '0.82rem' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Email</span>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="researcher@example.org"
                  autoComplete="email"
                  style={{
                    background: 'var(--surface-1)',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 9,
                    padding: '9px 12px',
                    color: 'var(--text-primary)',
                    fontSize: '0.88rem',
                  }}
                />
              </label>
            </>
          )}

          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: '0.82rem' }}>
            <span style={{ color: 'var(--text-secondary)' }}>
              Password {mode === 'register' ? '(min 8 chars)' : ''}
            </span>
            <input
              type="password"
              required
              minLength={mode === 'register' ? 8 : 1}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter password"
              autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
              style={{
                background: 'var(--surface-1)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 9,
                padding: '9px 12px',
                color: 'var(--text-primary)',
                fontSize: '0.88rem',
              }}
            />
          </label>

          {errorMsg && (
            <div
              role="alert"
              style={{
                padding: '8px 10px',
                borderRadius: 8,
                background: 'rgba(248, 113, 113, 0.12)',
                border: '1px solid rgba(248, 113, 113, 0.35)',
                color: '#fca5a5',
                fontSize: '0.8rem',
              }}
            >
              {errorMsg}
            </div>
          )}

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              fontSize: '0.74rem',
              color: 'var(--text-muted)',
              paddingTop: 2,
            }}
          >
            <ShieldCheck size={14} style={{ flexShrink: 0, color: 'var(--accent-cyan)' }} />
            <span>Session token stays in browser sessionStorage; raw images are never persisted.</span>
          </div>

          <Button
            type="submit"
            variant="primary"
            disabled={submitting}
            leftIcon={mode === 'login' ? <LogIn size={15} /> : <UserPlus size={15} />}
          >
            {submitting
              ? 'Authenticating...'
              : mode === 'login'
                ? 'Sign In'
                : 'Create Account'}
          </Button>
        </form>
      </div>
    </div>
  );
};
