import React, { Suspense } from 'react';
import { Outlet, NavLink } from 'react-router-dom';
import { Navbar } from './Navbar';
import { Sidebar } from './Sidebar';
import { DisclaimerBanner } from '../common/DisclaimerBanner';
import { RouteLoadingSkeleton } from '../common/RouteLoadingSkeleton';
import {
  LayoutDashboard,
  Scan,
  SplitSquareVertical,
  Box,
  BookOpen,
} from 'lucide-react';

export const AppLayout: React.FC = () => {
  return (
    <div className="min-h-screen flex flex-col bg-[#f3f6fa] text-[#201536]">
      {/* Top Navigation */}
      <Navbar />

      {/* Main Container */}
      <div className="flex-1 flex overflow-hidden bg-[#f3f6fa]">
        {/* Desktop Sidebar */}
        <Sidebar />

        {/* Content Viewport */}
        <main className="flex-1 overflow-y-auto p-4 sm:p-6 lg:p-8 flex flex-col justify-between bg-[#f3f6fa]">
          <div className="max-w-7xl w-full mx-auto space-y-6">
            <Suspense fallback={<RouteLoadingSkeleton />}>
              <Outlet />
            </Suspense>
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

      {/* Mobile Bottom Navigation Bar */}
      <div className="md:hidden print:hidden border-t border-[#e2e8f0] bg-white/95 backdrop-blur-xl flex items-center justify-around py-2 px-3 sticky bottom-0 z-40 shadow-xs">
        <NavLink
          to="/dashboard"
          className={({ isActive }) =>
            `flex flex-col items-center gap-1 text-[10px] ${
              isActive ? 'text-amber-800 font-semibold' : 'text-[#5e4b75]'
            }`
          }
        >
          <LayoutDashboard className="w-4 h-4" />
          <span>Dashboard</span>
        </NavLink>
        <NavLink
          to="/xray"
          className={({ isActive }) =>
            `flex flex-col items-center gap-1 text-[10px] ${
              isActive ? 'text-amber-800 font-semibold' : 'text-[#5e4b75]'
            }`
          }
        >
          <Scan className="w-4 h-4" />
          <span>X-Ray</span>
        </NavLink>
        <NavLink
          to="/dual-view"
          className={({ isActive }) =>
            `flex flex-col items-center gap-1 text-[10px] ${
              isActive ? 'text-amber-800 font-semibold' : 'text-[#5e4b75]'
            }`
          }
        >
          <SplitSquareVertical className="w-4 h-4" />
          <span>Dual-View</span>
        </NavLink>
        <NavLink
          to="/ct-explorer"
          className={({ isActive }) =>
            `flex flex-col items-center gap-1 text-[10px] ${
              isActive ? 'text-amber-800 font-semibold' : 'text-[#5e4b75]'
            }`
          }
        >
          <Box className="w-4 h-4" />
          <span>CT 3D</span>
        </NavLink>
        <NavLink
          to="/research-docs"
          className={({ isActive }) =>
            `flex flex-col items-center gap-1 text-[10px] ${
              isActive ? 'text-amber-800 font-semibold' : 'text-[#5e4b75]'
            }`
          }
        >
          <BookOpen className="w-4 h-4" />
          <span>Research</span>
        </NavLink>
      </div>
    </div>
  );
};

