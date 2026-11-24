import React, { useEffect } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  Scan,
  Box,
  SplitSquareVertical,
  BookOpen,
  ArrowRight,
  History,
  Sparkles,
  ExternalLink,
  Clock,
  Shield,
} from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';
import { useAppStore } from '@/store/useAppStore';
import { useHistoryStore, HistoryItem } from '@/store/useHistoryStore';

export const DashboardPage: React.FC = () => {
  const navigate = useNavigate();
  const { isBackendOnline, readiness, fetchHealth } = useAppStore();
  const { history, setRestoredItem } = useHistoryStore();

  useEffect(() => {
    fetchHealth();
  }, [fetchHealth]);

  const recentHistory = history.slice(0, 5);

  const getModuleLabel = (type: string) => {
    switch (type) {
      case 'xray_multilabel':
      case 'xray_binary':
        return 'Chest X-Ray Screening';
      case 'ct_session':
        return '3D CT Explorer';
      case 'dual_view_ssm':
        return 'Dual-View CXR Lab';
      default:
        return 'Thoracic Examination';
    }
  };

  const getModuleIcon = (type: string) => {
    switch (type) {
      case 'ct_session':
        return <Box className="w-4 h-4 text-emerald-600" />;
      case 'dual_view_ssm':
        return <SplitSquareVertical className="w-4 h-4 text-purple-600" />;
      default:
        return <Scan className="w-4 h-4 text-amber-600" />;
    }
  };

  const handleReopenExamination = (item: HistoryItem) => {
    setRestoredItem(item);
    switch (item.type) {
      case 'xray_multilabel':
      case 'xray_binary':
        navigate('/xray', { state: { restoredItem: item } });
        break;
      case 'ct_session':
        navigate('/ct-explorer', { state: { restoredItem: item } });
        break;
      case 'dual_view_ssm':
        navigate('/dual-view', { state: { restoredItem: item } });
        break;
      default:
        navigate('/xray');
    }
  };

  return (
    <div className="space-y-8">
      {/* SECTION A: Welcome Header */}
      <section className="pb-6 border-b border-[#e2e8f0] flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1.5">
            <span className="text-[10px] font-mono uppercase tracking-wider text-amber-900 bg-amber-100 px-2 py-0.5 rounded font-semibold border border-amber-300">
              Clinical Research Edition
            </span>
            <span className="text-slate-300">·</span>
            <span className="text-xs text-[#74688b]">Workstation v3.1.1</span>
          </div>
          <h2 className="text-2xl font-bold tracking-tight text-[#201536]">
            Thoracic Intelligence Station
          </h2>
          <p className="text-sm text-[#74688b] mt-1 max-w-2xl leading-relaxed">
            Examination-driven thoracic imaging, automated bi-planar shape estimation, and 3D volumetric analysis workstation.
          </p>
        </div>

        {/* Minimal Connection Status */}
        <div className="flex items-center gap-3">
          <Badge variant={isBackendOnline ? 'emerald' : 'rose'} size="md">
            <span className="w-2 h-2 rounded-full bg-current animate-pulse mr-1.5" />
            {isBackendOnline ? 'Gateway Connected' : 'Gateway Offline'}
          </Badge>
          <Badge variant="slate" size="md">
            <span className="font-mono text-xs uppercase">{readiness?.device || 'CPU'}</span>
          </Badge>
        </div>
      </section>

      {/* SECTION B: Start a New Examination (4 Clear Cards) */}
      <section className="space-y-3.5">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold text-[#74688b] tracking-wider uppercase">
            Start a New Examination
          </h3>
          <span className="text-[11px] text-[#74688b]">Select a diagnostic modality below</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
          {/* Card 1: 2D X-Ray Screening */}
          <Card className="hover:border-amber-400 hover:shadow-md transition-all duration-200 flex flex-col justify-between group bg-white border border-[#e2e8f0] p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className="w-10 h-10 rounded-xl bg-amber-500/10 border border-amber-300/40 flex items-center justify-center text-amber-600 group-hover:scale-105 transition-transform">
                  <Scan className="w-5 h-5" />
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200 font-medium">
                  Consensus Engine
                </span>
              </div>
              <div>
                <h4 className="text-base font-bold text-[#201536] group-hover:text-amber-700 transition-colors">
                  Chest X-Ray Screening
                </h4>
                <p className="text-xs text-[#74688b] mt-1.5 line-clamp-2 leading-relaxed">
                  Automated 5-model orchestration across 14 thoracic findings with Doctor and Patient explainability.
                </p>
              </div>
            </div>
            <div className="pt-5 mt-auto">
              <Link to="/xray">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full justify-between border-[#e2e8f0] text-[#201536] bg-[#f8fafc] hover:border-amber-400 hover:bg-amber-50 hover:text-amber-900 shadow-xs"
                >
                  <span>Start Screening</span>
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
            </div>
          </Card>

          {/* Card 2: 3D CT Explorer */}
          <Card className="hover:border-amber-400 hover:shadow-md transition-all duration-200 flex flex-col justify-between group bg-white border border-[#e2e8f0] p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className="w-10 h-10 rounded-xl bg-emerald-500/10 border border-emerald-300/40 flex items-center justify-center text-emerald-600 group-hover:scale-105 transition-transform">
                  <Box className="w-5 h-5" />
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-100 text-[#74688b] border border-[#e2e8f0] font-medium">
                  SimpleITK 3D
                </span>
              </div>
              <div>
                <h4 className="text-base font-bold text-[#201536] group-hover:text-emerald-700 transition-colors">
                  3D CT Explorer
                </h4>
                <p className="text-xs text-[#74688b] mt-1.5 line-clamp-2 leading-relaxed">
                  Volumetric thoracic CT segmentation, isolated organ surfaces, and synchronous MPR slicing.
                </p>
              </div>
            </div>
            <div className="pt-5 mt-auto">
              <Link to="/ct-explorer">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full justify-between border-[#e2e8f0] text-[#201536] bg-[#f8fafc] hover:border-emerald-400 hover:bg-emerald-50 hover:text-emerald-900 shadow-xs"
                >
                  <span>Explore CT Volume</span>
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
            </div>
          </Card>

          {/* Card 3: Dual-View CXR Reconstruction */}
          <Card className="hover:border-amber-400 hover:shadow-md transition-all duration-200 flex flex-col justify-between group bg-white border border-[#e2e8f0] p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className="w-10 h-10 rounded-xl bg-purple-500/10 border border-purple-300/40 flex items-center justify-center text-purple-600 group-hover:scale-105 transition-transform">
                  <SplitSquareVertical className="w-5 h-5" />
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-purple-50 text-purple-800 border border-purple-200 font-medium">
                  20-Mode SSM
                </span>
              </div>
              <div>
                <h4 className="text-base font-bold text-[#201536] group-hover:text-purple-700 transition-colors">
                  Dual-View CXR Reconstruction
                </h4>
                <p className="text-xs text-[#74688b] mt-1.5 line-clamp-2 leading-relaxed">
                  Synthesize 3D lung geometries from orthogonal frontal and lateral chest radiographs.
                </p>
              </div>
            </div>
            <div className="pt-5 mt-auto">
              <Link to="/dual-view">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full justify-between border-[#e2e8f0] text-[#201536] bg-[#f8fafc] hover:border-purple-400 hover:bg-purple-50 hover:text-purple-900 shadow-xs"
                >
                  <span>Start 3D SSM Lab</span>
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
            </div>
          </Card>

          {/* Card 4: Research & Documentation */}
          <Card className="hover:border-amber-400 hover:shadow-md transition-all duration-200 flex flex-col justify-between group bg-white border border-[#e2e8f0] p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className="w-10 h-10 rounded-xl bg-blue-500/10 border border-blue-300/40 flex items-center justify-center text-blue-600 group-hover:scale-105 transition-transform">
                  <BookOpen className="w-5 h-5" />
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-blue-50 text-blue-800 border border-blue-200 font-medium">
                  8 Modules
                </span>
              </div>
              <div>
                <h4 className="text-base font-bold text-[#201536] group-hover:text-blue-700 transition-colors">
                  Research & Documentation
                </h4>
                <p className="text-xs text-[#74688b] mt-1.5 line-clamp-2 leading-relaxed">
                  Unified research hub with model registry, benchmarks, system architecture, and AI Docs Assistant.
                </p>
              </div>
            </div>
            <div className="pt-5 mt-auto">
              <Link to="/research-docs">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full justify-between border-[#e2e8f0] text-[#201536] bg-[#f8fafc] hover:border-blue-400 hover:bg-blue-50 hover:text-blue-900 shadow-xs"
                >
                  <span>Open Research Hub</span>
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
            </div>
          </Card>
        </div>
      </section>

      {/* SECTION C & D: Recent Examinations and Clinical Guidance */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* SECTION C: Recent Examinations (7 Cols) */}
        <div className="lg:col-span-7 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold text-[#74688b] tracking-wider uppercase">
              Recent Examinations
            </h3>
            <Link
              to="/history"
              className="text-xs font-medium text-amber-700 hover:text-amber-900 flex items-center gap-1"
            >
              <span>View All ({history.length})</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <Card className="border-[#e2e8f0] bg-white shadow-xs p-0 overflow-hidden min-h-[280px]">
            {recentHistory.length === 0 ? (
              <div className="h-64 flex flex-col items-center justify-center text-center p-6 text-[#74688b]">
                <div className="w-12 h-12 rounded-full bg-slate-100 flex items-center justify-center mb-3">
                  <History className="w-6 h-6 text-slate-400" />
                </div>
                <h4 className="text-sm font-semibold text-[#201536]">
                  No previous examinations
                </h4>
                <p className="text-xs text-[#74688b] mt-1 max-w-sm leading-relaxed">
                  No active or historical examinations are currently open. Upload a chest radiograph or CT scan to begin your first study.
                </p>
                <div className="flex items-center gap-3 mt-4">
                  <Link to="/xray">
                    <Button variant="primary" size="sm" className="text-xs">
                      <span>Start X-Ray Screening</span>
                    </Button>
                  </Link>
                  <Link to="/ct-explorer">
                    <Button variant="outline" size="sm" className="text-xs border-[#e2e8f0]">
                      <span>Open CT Explorer</span>
                    </Button>
                  </Link>
                </div>
              </div>
            ) : (
              <div className="divide-y divide-[#f1f5f9]">
                {recentHistory.map((item) => (
                  <div
                    key={item.id}
                    className="p-3.5 flex items-center justify-between text-xs hover:bg-slate-50/70 transition-colors"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div className="p-2 rounded-lg bg-slate-100 border border-[#e2e8f0] shrink-0">
                        {getModuleIcon(item.type)}
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="font-semibold text-[#201536] truncate">
                            {getModuleLabel(item.type)}
                          </span>
                          <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-emerald-50 text-emerald-800 border border-emerald-200 font-medium">
                            {item.status || 'Completed'}
                          </span>
                        </div>
                        <div className="flex items-center gap-2 mt-0.5 text-[11px] text-[#74688b] font-mono">
                          <span className="truncate max-w-[180px]">
                            {item.filename}
                          </span>
                          <span>·</span>
                          <span className="flex items-center gap-1 text-[10px]">
                            <Clock className="w-3 h-3" />
                            {new Date(item.timestamp).toLocaleTimeString([], {
                              hour: '2-digit',
                              minute: '2-digit',
                            })}
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="shrink-0 pl-3">
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => handleReopenExamination(item)}
                        className="text-xs border-[#e2e8f0] hover:border-amber-400 hover:bg-amber-50 text-[#201536] hover:text-amber-900 shadow-xs"
                      >
                        <span>Reopen</span>
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>

        {/* SECTION D: Guided Exploration & Demonstration Modes (5 Cols) */}
        <div className="lg:col-span-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold text-[#74688b] tracking-wider uppercase">
              Demonstration & Verification
            </h3>
            <span className="text-[11px] text-[#74688b]">Isolated Demo Workflows</span>
          </div>

          <Card className="border-[#e2e8f0] bg-white shadow-xs p-5 space-y-4">
            <div className="flex items-start gap-3">
              <div className="p-2.5 rounded-xl bg-amber-500/10 text-amber-600 border border-amber-300/30 shrink-0">
                <Sparkles className="w-5 h-5" />
              </div>
              <div>
                <h4 className="text-sm font-bold text-[#201536]">
                  Explicit Demonstration Mode
                </h4>
                <p className="text-xs text-[#74688b] mt-1 leading-relaxed">
                  Test and verify workstation capabilities using verified clinical sample datasets without uploading patient files.
                </p>
              </div>
            </div>

            <div className="space-y-2.5 pt-1">
              <Link
                to="/ct-explorer?demo=true"
                className="p-3 rounded-xl border border-[#e2e8f0] bg-[#f8fafc] hover:border-emerald-400 hover:bg-emerald-50/50 flex items-center justify-between text-xs transition-colors group"
              >
                <div>
                  <strong className="text-[#201536] group-hover:text-emerald-900 block font-semibold">
                    Try 3D CT Volume Demo
                  </strong>
                  <span className="text-[11px] text-[#74688b] block mt-0.5">
                    Pre-segmented thoracic cage with multi-organ isolation & MPR
                  </span>
                </div>
                <ArrowRight className="w-4 h-4 text-[#74688b] group-hover:text-emerald-600 group-hover:translate-x-0.5 transition-transform shrink-0 ml-2" />
              </Link>

              <Link
                to="/dual-view?demo=true"
                className="p-3 rounded-xl border border-[#e2e8f0] bg-[#f8fafc] hover:border-purple-400 hover:bg-purple-50/50 flex items-center justify-between text-xs transition-colors group"
              >
                <div>
                  <strong className="text-[#201536] group-hover:text-purple-900 block font-semibold">
                    Try Dual-View SSM Demo
                  </strong>
                  <span className="text-[11px] text-[#74688b] block mt-0.5">
                    Bi-planar orthogonal radiograph pair with automated 3D synthesis
                  </span>
                </div>
                <ArrowRight className="w-4 h-4 text-[#74688b] group-hover:text-purple-600 group-hover:translate-x-0.5 transition-transform shrink-0 ml-2" />
              </Link>

              <Link
                to="/xray?demo=true"
                className="p-3 rounded-xl border border-[#e2e8f0] bg-[#f8fafc] hover:border-amber-400 hover:bg-amber-50/50 flex items-center justify-between text-xs transition-colors group"
              >
                <div>
                  <strong className="text-[#201536] group-hover:text-amber-900 block font-semibold">
                    Try Chest X-Ray Demo
                  </strong>
                  <span className="text-[11px] text-[#74688b] block mt-0.5">
                    Frontal radiograph with automated 5-model consensus screening
                  </span>
                </div>
                <ArrowRight className="w-4 h-4 text-[#74688b] group-hover:text-amber-600 group-hover:translate-x-0.5 transition-transform shrink-0 ml-2" />
              </Link>
            </div>

            <div className="pt-2 border-t border-[#f1f5f9] flex items-center justify-between text-[11px] text-[#74688b]">
              <span className="flex items-center gap-1.5">
                <Shield className="w-3.5 h-3.5 text-emerald-600" />
                <span>Demo data is isolated from patient history</span>
              </span>
              <Link
                to="/research-docs"
                className="text-amber-700 hover:text-amber-900 font-medium flex items-center gap-1"
              >
                <span>Docs</span>
                <ExternalLink className="w-3 h-3" />
              </Link>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
};
