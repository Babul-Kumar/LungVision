const prefetchedRoutes = new Set<string>();

export const loadDashboardPage = () =>
  import('@/features/dashboard/DashboardPage').then((m) => ({ default: m.DashboardPage }));

export const loadXrayPage = () =>
  import('@/features/xray/XrayPage').then((m) => ({ default: m.XrayPage }));

export const loadCTExplorerPage = () =>
  import('@/features/ct/CTExplorerPage').then((m) => ({ default: m.CTExplorerPage }));

export const loadResearchDocsPage = () =>
  import('@/features/research/ResearchDocsPage').then((m) => ({ default: m.ResearchDocsPage }));

export const loadHistoryPage = () =>
  import('@/features/history/HistoryPage').then((m) => ({ default: m.HistoryPage }));

export const loadSettingsPage = () =>
  import('@/features/settings/SettingsPage').then((m) => ({ default: m.SettingsPage }));

const ROUTE_LOADERS: Record<string, () => Promise<unknown>> = {
  '/dashboard': loadDashboardPage,
  '/': loadDashboardPage,
  '/xray': loadXrayPage,
  '/dual-view': loadXrayPage,
  '/ct-explorer': loadCTExplorerPage,
  '/ct': loadCTExplorerPage,
  '/research-docs': loadResearchDocsPage,
  '/research': loadResearchDocsPage,
  '/models': loadResearchDocsPage,
  '/docs': loadResearchDocsPage,
  '/history': loadHistoryPage,
  '/settings': loadSettingsPage,
};

/**
 * Triggers background Vite chunk preloading on hover or focus so navigation transitions feel instant.
 */
export const preloadRoute = (path: string): void => {
  const cleanPath = path.split('?')[0];
  if (prefetchedRoutes.has(cleanPath)) return;
  const loader = ROUTE_LOADERS[cleanPath];
  if (!loader) return;
  prefetchedRoutes.add(cleanPath);
  loader().catch(() => {
    prefetchedRoutes.delete(cleanPath);
  });
};
