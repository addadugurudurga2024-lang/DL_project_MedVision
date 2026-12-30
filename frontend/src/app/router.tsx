import React, { Suspense, lazy } from 'react';
import { Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { AppShell } from '../components/layout/AppShell';
import { LoadingState } from '../components/ui/States';
import { DashboardPage } from '../pages/DashboardPage';

const NewAnalysisPage = lazy(() =>
  import('../pages/NewAnalysisPage').then((m) => ({ default: m.NewAnalysisPage }))
);
const AnalysisResultPage = lazy(() =>
  import('../pages/AnalysisResultPage').then((m) => ({ default: m.AnalysisResultPage }))
);
const ExplainabilityPage = lazy(() =>
  import('../pages/ExplainabilityPage').then((m) => ({ default: m.ExplainabilityPage }))
);
const HistoryPage = lazy(() =>
  import('../pages/HistoryPage').then((m) => ({ default: m.HistoryPage }))
);
const ModelLabPage = lazy(() =>
  import('../pages/ModelLabPage').then((m) => ({ default: m.ModelLabPage }))
);
const ProjectJourneyPage = lazy(() =>
  import('../pages/ProjectJourneyPage').then((m) => ({ default: m.ProjectJourneyPage }))
);
const SystemPage = lazy(() =>
  import('../pages/SystemPage').then((m) => ({ default: m.SystemPage }))
);
const AboutPage = lazy(() =>
  import('../pages/AboutPage').then((m) => ({ default: m.AboutPage }))
);
const NotFoundPage = lazy(() =>
  import('../pages/NotFoundPage').then((m) => ({ default: m.NotFoundPage }))
);

export const AppRouter: React.FC = () => {
  const location = useLocation();

  return (
    <AppShell routeKey={location.pathname}>
      <Suspense fallback={<LoadingState title="Loading workspace view..." rows={4} />}>
        <Routes location={location}>
          <Route path="/" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/analysis/new" element={<NewAnalysisPage />} />
          <Route path="/analysis/:analysisId" element={<AnalysisResultPage />} />
          <Route path="/explain" element={<ExplainabilityPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/model-lab" element={<ModelLabPage />} />
          <Route path="/project-journey" element={<ProjectJourneyPage />} />
          <Route path="/system" element={<SystemPage />} />
          <Route path="/about" element={<AboutPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </Suspense>
    </AppShell>
  );
};
