import React from 'react';
import { MotionConfig } from 'framer-motion';
import { BrowserRouter } from 'react-router-dom';
import { Toaster } from 'sonner';
import { AuthModal } from '../components/auth/AuthModal';
import { AuthProvider } from './providers/AuthContext';
import { BackendStatusProvider } from './providers/BackendStatusContext';
import { AppRouter } from './router';

export const App: React.FC = () => {
  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <AuthProvider>
          <BackendStatusProvider>
            <AppRouter />
            <AuthModal />
            <Toaster
              theme="dark"
              position="bottom-right"
              toastOptions={{
                style: {
                  background: '#111a2b',
                  border: '1px solid rgba(94, 231, 242, 0.28)',
                  color: '#f3f6fc',
                },
              }}
            />
          </BackendStatusProvider>
        </AuthProvider>
      </BrowserRouter>
    </MotionConfig>
  );
};

export default App;
