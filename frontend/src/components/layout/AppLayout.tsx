import React, { Component, ErrorInfo, ReactNode, Suspense, useEffect, useRef } from 'react';
import { Outlet, NavLink, useLocation } from 'react-router-dom';
import { Navbar } from './Navbar';
import { Sidebar } from './Sidebar';
import { DisclaimerBanner } from '../common/DisclaimerBanner';
import { RouteLoadingSkeleton } from '../common/RouteLoadingSkeleton';
import { useAppStore } from '@/store/useAppStore';
import { preloadRoute } from '@/utils/routePrefetch';
import {
  LayoutDashboard,
  Scan,
  Box,
  BookOpen,
  History,
  AlertTriangle,
  RefreshCw,
  CheckCircle2,
  Info,
  X,
} from 'lucide-react';

interface ErrorBoundaryProps {
  resetKey: string;
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

class ModuleErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'An unexpected rendering error occurred in this module.',
    };
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.hasError) {
      this.setState({ hasError: false, message: '' });
    }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Workstation module error boundary caught:', error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="bg-white border border-rose-200 rounded-2xl p-8 text-center space-y-4 shadow-xs animate-panel-enter">
          <div className="w-12 h-12 rounded-2xl bg-rose-50 border border-rose-200 text-rose-600 flex items-center justify-center mx-auto">
            <AlertTriangle className="w-6 h-6" />
          </div>
          <div className="space-y-1.5 max-w-md mx-auto">
            <h2 className="text-lg font-bold text-[#201536]">Diagnostic Module Interrupted</h2>
            <p className="text-xs text-[#5e4b75] leading-relaxed">{this.state.message}</p>
          </div>
          <div className="flex items-center justify-center gap-3">
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, message: '' })}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-600 text-white text-xs font-semibold shadow-xs transition-colors"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Retry Module</span>
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

const ToastViewport: React.FC = () => {
  const notifications = useAppStore((s) => s.notifications);
  const removeNotification = useAppStore((s) => s.removeNotification);

  if (!notifications || notifications.length === 0) return null;

  return (
    <div
      className="fixed bottom-16 md:bottom-5 right-4 sm:right-6 z-50 flex flex-col gap-2 max-w-xs w-full pointer-events-none print:hidden"
      aria-live="polite"
    >
      {notifications.map((n) => (
        <div
          key={n.id}
          className={`pointer-events-auto flex items-start justify-between gap-2.5 px-3.5 py-2.5 rounded-xl border shadow-lg text-xs animate-panel-enter bg-white ${n.type === 'success'
            ? 'border-emerald-300 text-emerald-950'
            : n.type === 'error'
              ? 'border-rose-300 text-rose-950'
              : n.type === 'warning'
                ? 'border-amber-300 text-amber-950'
                : 'border-slate-300 text-[#201536]'
            }`}
        >
          <div className="flex items-center gap-2 min-w-0">
            {n.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
            ) : n.type === 'error' || n.type === 'warning' ? (
              <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0" />
            ) : (
              <Info className="w-4 h-4 text-amber-600 shrink-0" />
            )}
            <span className="font-medium leading-snug">{n.message}</span>
          </div>
          <button
            type="button"
            onClick={() => removeNotification(n.id)}
            className="text-slate-400 hover:text-slate-700 p-0.5 rounded transition-colors shrink-0"
            aria-label="Dismiss notification"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
};

export const AppLayout: React.FC = () => {
  const location = useLocation();
  const mainRef = useRef<HTMLElement>(null);

  // Smoothly reset viewport scroll position when navigating between routes
  useEffect(() => {
    if (mainRef.current) {
      mainRef.current.scrollTop = 0;
    }
    if (typeof window !== 'undefined' && window.scrollY > 0) {
      window.scrollTo({ top: 0, behavior: 'auto' });
    }
  }, [location.pathname]);

  const mobileNavItems = [
    { path: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { path: '/xray', label: 'X-Ray', icon: Scan },
    { path: '/ct-explorer', label: 'CT 3D', icon: Box },
    { path: '/research-docs', label: 'Research', icon: BookOpen },
    { path: '/history', label: 'History', icon: History },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#f3f6fa] text-[#201536]">
      {/* Top Navigation */}
      <Navbar />

      {/* Main Container */}
      <div className="flex-1 flex overflow-hidden bg-[#f3f6fa]">
        {/* Desktop Sidebar */}
        <Sidebar />

        {/* Content Viewport */}
        <main
          ref={mainRef}
          className="flex-1 overflow-y-auto p-4 sm:p-6 lg:p-8 flex flex-col justify-between bg-[#f3f6fa]"
        >
          <div className="max-w-7xl w-full mx-auto space-y-6">
            <ModuleErrorBoundary resetKey={location.pathname}>
              <Suspense fallback={<RouteLoadingSkeleton />}>
                <div key={location.pathname} className="animate-page-enter">
                  <Outlet />
                </div>
              </Suspense>
            </ModuleErrorBoundary>
          </div>

          {/* Persistent Clinical Disclaimer Footer */}
          <footer className="mt-12 pt-6 border-t border-[#e2e8f0] max-w-7xl w-full mx-auto print:hidden">
            <DisclaimerBanner compact />
            <div className="flex flex-col sm:flex-row items-center justify-between mt-3 text-[11px] text-[#74688b] gap-2">
              <span>© 2026 LungVision AI Research Group. All rights reserved.</span>
              <span>FastAPI REST Gateway · Three.js 3D CT Engine · Vite React SPA</span>
            </div>
          </footer>
        </main>
      </div>

      {/* Transient Workstation Notifications */}
      <ToastViewport />

      {/* Mobile Bottom Navigation Bar */}
      <nav
        aria-label="Mobile Navigation"
        className="md:hidden print:hidden border-t border-[#e2e8f0] bg-white/95 backdrop-blur-md flex items-center justify-around py-1.5 px-1.5 sticky bottom-0 z-40 shadow-xs"
      >
        {mobileNavItems.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.path}
              to={item.path}
              onTouchStart={() => preloadRoute(item.path)}
              className={({ isActive }) =>
                `flex-1 flex flex-col items-center justify-center gap-0.5 py-1.5 rounded-lg text-[10px] transition-colors ${isActive
                  ? 'text-amber-800 bg-amber-50/90 font-semibold'
                  : 'text-[#5e4b75] hover:text-[#201536]'
                }`
              }
            >
              <Icon className="w-4 h-4" />
              <span className="truncate max-w-full px-0.5">{item.label}</span>
            </NavLink>
          );
        })}
      </nav>
    </div>
  );
};
