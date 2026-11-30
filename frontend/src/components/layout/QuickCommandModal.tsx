import React, { useEffect, useMemo, useState, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Search,
  LayoutDashboard,
  Scan,
  Box,
  BookOpen,
  History,
  Settings,
  Sparkles,
  Stethoscope,
  UserCheck,
  ArrowRight,
  X,
} from 'lucide-react';
import { useAppStore } from '@/store/useAppStore';
import { preloadRoute } from '@/utils/routePrefetch';

interface QuickActionItem {
  id: string;
  label: string;
  subtitle: string;
  category: 'Navigate' | 'Demo Workflow' | 'Preferences';
  path?: string;
  icon: React.ElementType;
  keywords: string;
  onExecute?: () => void;
}

interface QuickCommandModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const QuickCommandModal: React.FC<QuickCommandModalProps> = ({ isOpen, onClose }) => {
  const navigate = useNavigate();
  const userExperienceMode = useAppStore((s) => s.userExperienceMode);
  const setUserExperienceMode = useAppStore((s) => s.setUserExperienceMode);
  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const actions = useMemo<QuickActionItem[]>(
    () => [
      {
        id: 'nav-dashboard',
        label: 'Dashboard Station',
        subtitle: 'Overview, recent examinations, and modality launchpad',
        category: 'Navigate',
        path: '/dashboard',
        icon: LayoutDashboard,
        keywords: 'home start overview station',
      },
      {
        id: 'nav-xray',
        label: 'Chest X-Ray Studio (2D + 3D SSM)',
        subtitle: '5-model automated screening consensus & 3D lung surface reconstruction',
        category: 'Navigate',
        path: '/xray',
        icon: Scan,
        keywords: 'radiograph pneumonia pneumothorax cardiomegaly gradcam ssm lateral 3d',
      },
      {
        id: 'demo-xray',
        label: 'Launch Demo Frontal Radiograph',
        subtitle: 'Open Chest X-Ray Studio with sample chest film loaded',
        category: 'Demo Workflow',
        path: '/xray?demo=true',
        icon: Sparkles,
        keywords: 'sample test trial demo xray 3d ssm',
      },
      {
        id: 'nav-ct',
        label: '3D CT Volumetric Workstation',
        subtitle: 'SimpleITK segmentation, HU profiles, MPR slicer & DRR training lab',
        category: 'Navigate',
        path: '/ct-explorer',
        icon: Box,
        keywords: 'ct dicom mpr threejs nodule luna16 drr',
      },
      {
        id: 'demo-ct',
        label: 'Launch 3D CT Volume Demo',
        subtitle: 'Load pre-segmented LUNA16 thoracic demonstration dataset',
        category: 'Demo Workflow',
        path: '/ct-explorer?demo=true',
        icon: Sparkles,
        keywords: 'demo ct volume luna16 mpr',
      },
      {
        id: 'nav-research',
        label: 'Research Benchmarks & Model Registry',
        subtitle: 'AUROC curves, locked SHA-256 weights & operating points',
        category: 'Navigate',
        path: '/research-docs?tab=benchmarks',
        icon: BookOpen,
        keywords: 'auroc calibration validation thresholds models phase10a phase7',
      },
      {
        id: 'nav-docs',
        label: 'Documentation Library & AI Q&A',
        subtitle: 'Search technical manuals, specs, and RAG assistant',
        category: 'Navigate',
        path: '/research-docs?tab=docs',
        icon: BookOpen,
        keywords: 'docs guides rag api architecture',
      },
      {
        id: 'nav-history',
        label: 'Session History & Audit Ledger',
        subtitle: 'Inspect, reopen, or export past workstation sessions',
        category: 'Navigate',
        path: '/history',
        icon: History,
        keywords: 'audit log past scans restore export',
      },
      {
        id: 'nav-settings',
        label: 'System Configuration & Gateway Diagnostics',
        subtitle: 'Check FastAPI connectivity, WebGL GPU info & endpoints',
        category: 'Navigate',
        path: '/settings',
        icon: Settings,
        keywords: 'api health ping webgl hardware',
      },
      {
        id: 'pref-mode',
        label:
          userExperienceMode === 'patient'
            ? 'Switch to Doctor / Clinician View'
            : 'Switch to Patient-Friendly View',
        subtitle:
          userExperienceMode === 'patient'
            ? 'Reveal technical metrics, thresholds, raw probabilities & Grad-CAM'
            : 'Show plain-language screening explanations and hide raw metrics',
        category: 'Preferences',
        icon: userExperienceMode === 'patient' ? Stethoscope : UserCheck,
        keywords: 'persona clinician doctor patient mode toggle',
        onExecute: () =>
          setUserExperienceMode(userExperienceMode === 'patient' ? 'doctor' : 'patient'),
      },
    ],
    [userExperienceMode, setUserExperienceMode]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter(
      (a) =>
        a.label.toLowerCase().includes(q) ||
        a.subtitle.toLowerCase().includes(q) ||
        a.keywords.toLowerCase().includes(q)
    );
  }, [actions, query]);

  useEffect(() => {
    setSelectedIndex(0);
  }, [query, isOpen]);

  useEffect(() => {
    if (!isOpen) {
      setQuery('');
      return;
    }
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const focusTimer = setTimeout(() => inputRef.current?.focus(), 20);
    return () => {
      clearTimeout(focusTimer);
      document.body.style.overflow = prevOverflow;
    };
  }, [isOpen]);

  useEffect(() => {
    const selected = filtered[selectedIndex];
    if (selected?.path) {
      preloadRoute(selected.path);
    }
  }, [filtered, selectedIndex]);

  const executeItem = (item: QuickActionItem) => {
    if (item.onExecute) {
      item.onExecute();
    } else if (item.path) {
      navigate(item.path);
    }
    onClose();
  };

  if (!isOpen) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Quick Command Switcher"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] px-4 bg-[#1a082e]/50 backdrop-blur-sm animate-backdrop-enter"
    >
      <div className="w-full max-w-xl bg-white border border-[#e2e8f0] rounded-2xl shadow-2xl overflow-hidden animate-modal-enter">
        {/* Search Input Row */}
        <div className="flex items-center gap-2.5 px-4 py-3 border-b border-[#e2e8f0] bg-[#f8fafc]">
          <Search className="w-4 h-4 text-amber-600 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault();
                onClose();
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setSelectedIndex((prev) => (filtered.length > 0 ? (prev + 1) % filtered.length : 0));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setSelectedIndex((prev) =>
                  filtered.length > 0 ? (prev - 1 + filtered.length) % filtered.length : 0
                );
              } else if (e.key === 'Enter' && filtered[selectedIndex]) {
                e.preventDefault();
                executeItem(filtered[selectedIndex]);
              }
            }}
            placeholder="Jump to module, demo dataset, or switch view mode..."
            className="flex-1 bg-transparent text-sm text-[#1a082e] placeholder-[#74688b] focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Quick Switcher"
            className="p-1 rounded-md text-[#74688b] hover:text-[#1a082e] hover:bg-slate-200/70 transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Action List */}
        <div className="max-h-[56vh] overflow-y-auto p-2 space-y-1">
          {filtered.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#74688b]">
              No matching commands found for "{query}".
            </div>
          ) : (
            filtered.map((item, idx) => {
              const Icon = item.icon;
              const isSelected = idx === selectedIndex;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => {
                    setSelectedIndex(idx);
                    if (item.path) preloadRoute(item.path);
                  }}
                  onClick={() => executeItem(item)}
                  className={`w-full flex items-center justify-between gap-3 px-3 py-2.5 rounded-xl text-left transition-colors ${
                    isSelected
                      ? 'bg-amber-50 border border-amber-300 text-[#1a082e]'
                      : 'border border-transparent hover:bg-slate-50 text-[#201536]'
                  }`}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div
                      className={`w-8 h-8 rounded-lg flex items-center justify-center shrink-0 ${
                        isSelected
                          ? 'bg-amber-500 text-white'
                          : 'bg-slate-100 text-[#5e4b75]'
                      }`}
                    >
                      <Icon className="w-4 h-4" />
                    </div>
                    <div className="min-w-0">
                      <div className="text-xs font-semibold truncate">{item.label}</div>
                      <div className="text-[11px] text-[#74688b] truncate">{item.subtitle}</div>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 text-[#5e4b75] border border-[#e2e8f0]">
                      {item.category}
                    </span>
                    <ArrowRight
                      className={`w-3.5 h-3.5 transition-transform ${
                        isSelected ? 'text-amber-700 translate-x-0.5' : 'text-slate-300'
                      }`}
                    />
                  </div>
                </button>
              );
            })
          )}
        </div>

        {/* Footer Hints */}
        <div className="px-4 py-2 border-t border-[#e2e8f0] bg-[#f8fafc] flex items-center justify-between text-[10px] font-mono text-[#74688b]">
          <span>↑↓ Navigate · Enter Open · Esc Close</span>
          <span>Sidebar Shortcuts: Alt+1..7</span>
        </div>
      </div>
    </div>
  );
};
