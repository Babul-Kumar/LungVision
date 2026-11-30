import React, { useEffect, lazy } from 'react';
import { BrowserRouter, Routes, Route, Navigate, useLocation } from 'react-router-dom';
import { AppLayout } from '@/components/layout/AppLayout';
import { useAppStore } from '@/store/useAppStore';
import {
  loadDashboardPage,
  loadXrayPage,
  loadCTExplorerPage,
  loadResearchDocsPage,
  loadHistoryPage,
  loadSettingsPage,
} from '@/utils/routePrefetch';

const DashboardPage = lazy(loadDashboardPage);
const XrayPage = lazy(loadXrayPage);
const CTExplorerPage = lazy(loadCTExplorerPage);
const ResearchDocsPage = lazy(loadResearchDocsPage);
const HistoryPage = lazy(loadHistoryPage);
const SettingsPage = lazy(loadSettingsPage);

const LegacyDualViewRedirect: React.FC = () => {
  const location = useLocation();
  const prevState = (location.state as Record<string, any> | null) || {};
  return (
    <Navigate
      to={`/xray${location.search}`}
      state={{ ...prevState, openTab: '3d' }}
      replace
    />
  );
};

export const App: React.FC = () => {
  const fetchHealth = useAppStore((s) => s.fetchHealth);
  const isBackendOnline = useAppStore((s) => s.isBackendOnline);

  useEffect(() => {
    // Initial health check on application boot
    fetchHealth();
  }, [fetchHealth]);

  useEffect(() => {
    let timerId: ReturnType<typeof setTimeout> | null = null;
    const pollMs = isBackendOnline ? 20000 : 3000;

    const scheduleNext = () => {
      timerId = setTimeout(() => {
        if (typeof document === 'undefined' || document.visibilityState === 'visible') {
          fetchHealth();
        }
        scheduleNext();
      }, pollMs);
    };

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        fetchHealth();
      }
    };

    scheduleNext();
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleVisibilityChange);
    }

    return () => {
      if (timerId) clearTimeout(timerId);
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', handleVisibilityChange);
      }
    };
  }, [fetchHealth, isBackendOnline]);

  return (
    <BrowserRouter
      future={{
        v7_relativeSplatPath: true,
        v7_startTransition: true,
      }}
    >
      <Routes>
        <Route element={<AppLayout />}>
          <Route path="/" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/xray" element={<XrayPage />} />
          <Route path="/dual-view" element={<LegacyDualViewRedirect />} />
          <Route path="/ct-explorer" element={<CTExplorerPage />} />
          <Route path="/ct" element={<CTExplorerPage />} />
          <Route path="/research-docs" element={<ResearchDocsPage />} />
          <Route path="/research" element={<Navigate to="/research-docs?tab=benchmarks" replace />} />
          <Route path="/models" element={<Navigate to="/research-docs?tab=models" replace />} />
          <Route path="/docs" element={<Navigate to="/research-docs?tab=docs" replace />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
};

export default App;
