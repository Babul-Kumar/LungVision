import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ExternalLink,
  Settings as SettingsIcon,
  Stethoscope,
  UserCheck,
  Clock,
  Activity,
  Search,
} from 'lucide-react';
import { useAppStore } from '@/store/useAppStore';
import { preloadRoute } from '@/utils/routePrefetch';
import { QuickCommandModal } from './QuickCommandModal';

/**
 * Isolated leaf component so 1-second clock ticks never re-render the parent Navbar tree.
 */
const LiveUtcClock: React.FC = () => {
  const [timeString, setTimeString] = useState<string>(() =>
    new Date().toUTCString().slice(17, 25) + ' UTC'
  );

  useEffect(() => {
    const updateTime = () => {
      setTimeString(new Date().toUTCString().slice(17, 25) + ' UTC');
    };
    const clockInterval = setInterval(updateTime, 1000);
    return () => clearInterval(clockInterval);
  }, []);

  return <span className="tabular-nums">{timeString}</span>;
};

export const Navbar: React.FC = () => {
  const health = useAppStore((s) => s.health);
  const isBackendOnline = useAppStore((s) => s.isBackendOnline);
  const fetchHealth = useAppStore((s) => s.fetchHealth);
  const userExperienceMode = useAppStore((s) => s.userExperienceMode);
  const setUserExperienceMode = useAppStore((s) => s.setUserExperienceMode);
  const [isQuickOpen, setIsQuickOpen] = useState(false);

  useEffect(() => {
    fetchHealth();
  }, [fetchHealth]);

  // Global Ctrl+K / Cmd+K Quick Switcher shortcut
  useEffect(() => {
    const handleGlobalKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setIsQuickOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleGlobalKey);
    return () => window.removeEventListener('keydown', handleGlobalKey);
  }, []);

  const togglePersonaMode = () => {
    setUserExperienceMode(userExperienceMode === 'patient' ? 'doctor' : 'patient');
  };

  return (
    <header className="h-16 border-b border-[#e2e8f0] bg-white/95 backdrop-blur-md px-4 sm:px-6 flex items-center justify-between sticky top-0 z-40 shadow-xs print:hidden">
      {/* Brand & Logo */}
      <div className="flex items-center gap-3">
        <Link
          to="/"
          onMouseEnter={() => preloadRoute('/dashboard')}
          onFocus={() => preloadRoute('/dashboard')}
          className="flex items-center gap-2.5 group"
        >
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-amber-500 via-amber-500 to-amber-600 flex items-center justify-center text-white font-bold shadow-md shadow-amber-500/20 group-hover:scale-105 group-hover:shadow-amber-500/30 transition-all duration-150">
            LV
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-[#1a082e] group-hover:text-amber-700 transition-colors flex items-center">
              LUNGVISION
              <span className="text-amber-900 font-semibold text-xs uppercase ml-1.5 px-1.5 py-0.5 rounded bg-amber-100/90 border border-amber-300 font-mono">
                AI
              </span>
            </h1>
            <p className="text-[10px] text-[#5e4b75] tracking-wider uppercase font-mono">
              Thoracic Imaging Intelligence
            </p>
          </div>
        </Link>
      </div>

      {/* Middle: Live Workstation Clock */}
      <div className="hidden lg:flex items-center gap-2 bg-[#f8fafc] px-3 py-1 rounded-full border border-[#e2e8f0] text-[11px] font-mono text-[#1a082e]">
        <Clock className="w-3.5 h-3.5 text-amber-600" />
        <LiveUtcClock />
        <span className="text-slate-300">|</span>
        {isBackendOnline ? (
          <span className="text-emerald-700 font-medium flex items-center gap-1">
            <Activity className="w-3 h-3 text-emerald-600" />
            Station Synchronized
          </span>
        ) : (
          <span className="text-amber-800 font-medium flex items-center gap-1">
            <Activity className="w-3 h-3 text-amber-600" />
            Gateway Standby
          </span>
        )}
      </div>

      {/* Right Controls: Quick Jump, Persona Switcher, Health & Links */}
      <div className="flex items-center gap-2 sm:gap-3">
        <button
          type="button"
          onClick={() => setIsQuickOpen(true)}
          className="hidden sm:flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-[#f8fafc] hover:bg-slate-100 border border-[#e2e8f0] text-xs text-[#5e4b75] hover:text-[#1a082e] transition-colors"
          title="Quick Jump & Actions (Ctrl+K)"
        >
          <Search className="w-3.5 h-3.5 text-amber-600" />
          <span className="hidden md:inline">Quick Jump</span>
          <kbd className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-white border border-[#e2e8f0] text-[#74688b]">
            Ctrl+K
          </kbd>
        </button>

        {/* Experience Mode Toggle Button */}
        <button
          type="button"
          onClick={togglePersonaMode}
          className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition-all duration-150 active:scale-[0.98] ${
            userExperienceMode === 'doctor'
              ? 'bg-amber-50 border-amber-300 text-amber-900 shadow-xs hover:bg-amber-100/70'
              : 'bg-emerald-50 border-emerald-300 text-emerald-900 hover:bg-emerald-100/70'
          }`}
          title="Toggle between Doctor/Researcher Technical Mode and Patient-Friendly Mode"
        >
          {userExperienceMode === 'doctor' ? (
            <>
              <Stethoscope className="w-3.5 h-3.5 text-amber-600" />
              <span className="hidden sm:inline">Clinician View</span>
            </>
          ) : (
            <>
              <UserCheck className="w-3.5 h-3.5 text-emerald-600" />
              <span className="hidden sm:inline">Patient View</span>
            </>
          )}
        </button>

        {/* Backend Health Indicator */}
        <div
          className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-[#f8fafc] border border-[#e2e8f0] text-xs"
          title={isBackendOnline ? 'FastAPI gateway online' : 'FastAPI backend offline or unreachable'}
        >
          <div
            className={`w-2 h-2 rounded-full transition-colors duration-300 ${
              isBackendOnline ? 'bg-emerald-500 animate-pulse' : 'bg-rose-500'
            }`}
          />
          <span className="text-[#5e4b75] text-[11px] font-mono tabular-nums">
            {isBackendOnline ? (
              <span className="text-emerald-700 font-medium">API v{health?.version || '1.0.0'} Online</span>
            ) : (
              <span className="text-rose-600 font-medium">Backend Offline</span>
            )}
          </span>
        </div>

        {/* Documentation Library Link */}
        <Link
          to="/docs"
          onMouseEnter={() => preloadRoute('/docs')}
          onFocus={() => preloadRoute('/docs')}
          className="flex items-center gap-1.5 text-xs text-[#74688b] hover:text-[#201536] transition-colors px-2.5 py-1.5 rounded-lg hover:bg-slate-100"
          title="Centralized Documentation Library"
        >
          <ExternalLink className="w-3.5 h-3.5 text-amber-600" />
          <span className="font-medium">Docs</span>
        </Link>

        {/* Settings Icon */}
        <Link
          to="/settings"
          onMouseEnter={() => preloadRoute('/settings')}
          onFocus={() => preloadRoute('/settings')}
          className="p-2 rounded-lg text-[#74688b] hover:text-[#201536] hover:bg-slate-100 transition-colors"
          title="System Settings"
          aria-label="System Settings"
        >
          <SettingsIcon className="w-4 h-4" />
        </Link>
      </div>

      <QuickCommandModal isOpen={isQuickOpen} onClose={() => setIsQuickOpen(false)} />
    </header>
  );
};
