import React, { useEffect } from 'react';
import { NavLink, useNavigate, useSearchParams } from 'react-router-dom';
import {
  LayoutDashboard,
  Scan,
  Box,
  BookOpen,
  History,
  Settings,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import { useAppStore } from '@/store/useAppStore';
import { preloadRoute } from '@/utils/routePrefetch';

const NAV_ITEMS = [
  { path: '/dashboard', label: 'Dashboard', icon: LayoutDashboard, shortcut: '1' },
  { path: '/xray', label: 'Chest X-Ray Studio', icon: Scan, shortcut: '2', badge: '2D + 3D' },
  { path: '/ct-explorer', label: '3D CT Workstation', icon: Box, shortcut: '3', badge: 'Volumetric' },
  { path: '/research-docs', label: 'Research & Docs', icon: BookOpen, shortcut: '4', badge: 'Registry & Docs' },
  { path: '/history', label: 'Session History', icon: History, shortcut: '5' },
  { path: '/settings', label: 'Settings', icon: Settings, shortcut: '6' },
];

export const Sidebar: React.FC = () => {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const { sidebarCollapsed, toggleSidebarCollapsed } = useAppStore();
  const isForceCollapsed = searchParams.get('sidebar') === 'collapsed';
  const effectiveCollapsed = isForceCollapsed || sidebarCollapsed;

  // Global keyboard shortcuts (Alt+1 through Alt+6 when not focusing inputs)
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.isContentEditable
      ) {
        return;
      }

      if (e.altKey && e.key >= '1' && e.key <= '6') {
        e.preventDefault();
        const index = parseInt(e.key, 10) - 1;
        if (NAV_ITEMS[index]) {
          navigate(NAV_ITEMS[index].path);
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [navigate]);

  return (
    <aside
      className={`border-r border-[#e2e8f0] bg-white p-3 flex flex-col justify-between shrink-0 hidden md:flex print:hidden shadow-xs transition-[width] duration-200 ease-out relative ${
        effectiveCollapsed ? 'w-20' : 'w-64'
      }`}
      aria-label="Sidebar Navigation"
    >
      <div className="space-y-3">
        {/* Collapse / Expand Header Control */}
        <div className={`flex items-center ${effectiveCollapsed ? 'justify-center' : 'justify-between'} px-2 py-1`}>
          {!effectiveCollapsed && (
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] font-semibold text-[#74688b] tracking-wider uppercase">
                Workstation
              </span>
              <span className="text-[10px] font-mono text-[#74688b] bg-slate-100 px-1.5 py-0.5 rounded border border-[#e2e8f0]">
                Alt+1..6
              </span>
            </div>
          )}
          <button
            onClick={toggleSidebarCollapsed}
            className="p-1.5 rounded-lg text-[#74688b] hover:text-[#201536] hover:bg-slate-100 transition-colors border border-transparent hover:border-[#e2e8f0]"
            title={effectiveCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-label={effectiveCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {effectiveCollapsed ? (
              <ChevronRight className="w-4 h-4 text-amber-600" />
            ) : (
              <ChevronLeft className="w-4 h-4" />
            )}
          </button>
        </div>

        {/* Navigation Item Links */}
        <nav className="space-y-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                onMouseEnter={() => preloadRoute(item.path)}
                onFocus={() => preloadRoute(item.path)}
                title={effectiveCollapsed ? `${item.label} (Alt+${item.shortcut})` : undefined}
                className={({ isActive }) =>
                  `flex items-center rounded-lg text-sm font-medium transition-[background-color,color,border-color,box-shadow] duration-150 group relative ${
                    effectiveCollapsed ? 'justify-center p-3' : 'justify-between px-3.5 py-2.5'
                  } ${
                    isActive
                      ? 'bg-gradient-to-r from-amber-500/15 via-amber-500/5 to-transparent text-[#92400e] border-l-2 border-l-amber-500 border-t border-b border-r border-amber-300/40 shadow-xs font-semibold'
                      : 'text-[#4c3a63] hover:text-[#201536] hover:bg-slate-50 border border-transparent'
                  }`
                }
              >
                <div className="flex items-center gap-3 min-w-0">
                  <Icon className="w-4 h-4 shrink-0 group-hover:text-amber-600 transition-colors" />
                  {!effectiveCollapsed && <span className="truncate">{item.label}</span>}
                </div>

                {!effectiveCollapsed && (
                  <div className="flex items-center gap-1.5 shrink-0">
                    {item.badge && (
                      <span className="text-[10px] font-mono font-medium px-1.5 py-0.5 rounded bg-amber-100 text-amber-900 border border-amber-300">
                        {item.badge}
                      </span>
                    )}
                    <span className="opacity-0 group-hover:opacity-100 transition-opacity duration-150 text-[9px] font-mono text-[#74688b] bg-slate-100 px-1 py-0.5 rounded border border-[#e2e8f0]">
                      {item.shortcut}
                    </span>
                  </div>
                )}

                {/* Hover Tooltip for Collapsed Mode */}
                {effectiveCollapsed && (
                  <div className="absolute left-full ml-3 px-2.5 py-1.5 bg-[#201536] text-white text-xs rounded-md shadow-lg whitespace-nowrap pointer-events-none opacity-0 translate-x-1 group-hover:opacity-100 group-hover:translate-x-0 transition-all duration-150 z-50">
                    <div className="font-medium">{item.label}</div>
                    <div className="text-[10px] text-amber-300 font-mono">Shortcut: Alt+{item.shortcut}</div>
                  </div>
                )}
              </NavLink>
            );
          })}
        </nav>
      </div>

      {/* Sidebar Footer Info */}
      {!effectiveCollapsed ? (
        <div className="p-3.5 rounded-xl bg-[#f8fafc] border border-[#e2e8f0] text-[11px]">
          <div className="flex items-center justify-between mb-1">
            <span className="font-semibold text-[#201536]">Model Runtime</span>
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
          </div>
          <p className="text-[10px] font-mono text-amber-800 font-medium">PyTorch 2.0.1 · SimpleITK 2.5</p>
          <p className="mt-1 text-[10px] text-[#74688b] leading-tight">
            5 Locked Checkpoints: MSD121, Phase 10A, NIH D121, 2x ResNet18, 3D SSM (20 Modes)
          </p>
        </div>
      ) : (
        <div className="flex justify-center p-2 rounded-lg bg-[#f8fafc] border border-[#e2e8f0]" title="Runtime: PyTorch 2.0.1 · SimpleITK 2.5">
          <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
        </div>
      )}
    </aside>
  );
};
