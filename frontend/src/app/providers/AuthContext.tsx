import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from 'react';
import {
  getStoredAuthToken,
  setStoredAuthToken,
} from '../../services/apiClient';
import {
  fetchAuthStatus,
  loginResearcher,
  logoutResearcher,
  registerResearcher,
} from '../../services/authService';
import type { AuthUser } from '../../types/api';

interface AuthContextValue {
  authRequired: boolean;
  authenticated: boolean;
  user: AuthUser | null;
  authLoading: boolean;
  authModalOpen: boolean;
  openAuthModal: () => void;
  closeAuthModal: () => void;
  refreshAuthStatus: () => Promise<void>;
  login: (identifier: string, password: string) => Promise<void>;
  register: (username: string, email: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [authRequired, setAuthRequired] = useState<boolean>(false);
  const [authenticated, setAuthenticated] = useState<boolean>(false);
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authLoading, setAuthLoading] = useState<boolean>(true);
  const [authModalOpen, setAuthModalOpen] = useState<boolean>(false);

  const refreshAuthStatus = useCallback(async () => {
    try {
      const status = await fetchAuthStatus();
      setAuthRequired(Boolean(status.auth_required));
      setAuthenticated(Boolean(status.authenticated));
      setUser(status.user ?? null);
      if (!status.authenticated && getStoredAuthToken()) {
        setStoredAuthToken(null);
      }
    } catch {
      // Backend might be offline/starting; preserve current safe state
    } finally {
      setAuthLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAuthStatus();
  }, [refreshAuthStatus]);

  useEffect(() => {
    const onExpired = () => {
      setStoredAuthToken(null);
      setAuthenticated(false);
      setUser(null);
      setAuthModalOpen(true);
    };
    window.addEventListener('medvision:auth-expired', onExpired);
    return () => window.removeEventListener('medvision:auth-expired', onExpired);
  }, []);

  const login = useCallback(async (identifier: string, password: string) => {
    const res = await loginResearcher({ identifier, password });
    setUser(res.user);
    setAuthenticated(true);
    setAuthModalOpen(false);
  }, []);

  const register = useCallback(async (username: string, email: string, password: string) => {
    const res = await registerResearcher({ username, email, password });
    setUser(res.user);
    setAuthenticated(true);
    setAuthModalOpen(false);
  }, []);

  const logout = useCallback(async () => {
    await logoutResearcher();
    setAuthenticated(false);
    setUser(null);
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      authRequired,
      authenticated,
      user,
      authLoading,
      authModalOpen,
      openAuthModal: () => setAuthModalOpen(true),
      closeAuthModal: () => setAuthModalOpen(false),
      refreshAuthStatus,
      login,
      register,
      logout,
    }),
    [
      authRequired,
      authenticated,
      user,
      authLoading,
      authModalOpen,
      refreshAuthStatus,
      login,
      register,
      logout,
    ]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
};

export function useAuthContext(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuthContext must be used inside AuthProvider.');
  }
  return ctx;
}
