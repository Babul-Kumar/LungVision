import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Scan,
  Box,
  LineChart,
  Cpu,
  ArrowRight,
  History,
  CheckCircle2,
  AlertCircle,
  FileText,
  SplitSquareVertical,
  Zap,
} from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';
import { useAppStore } from '@/store/useAppStore';
import { useHistoryStore } from '@/store/useHistoryStore';
import { modelApi } from '@/services/api/modelApi';
import { ModelInfo } from '@/types/models';

export const DashboardPage: React.FC = () => {
  const { isBackendOnline, readiness, fetchHealth } = useAppStore();
  const { history } = useHistoryStore();
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [loadingModels, setLoadingModels] = useState(true);

  useEffect(() => {
    fetchHealth();
    if (models.length === 0) {
      setLoadingModels(true);
      const req = modelApi.listModels();
      if (req && typeof req.then === 'function') {
        req
          .then((data) => setModels(data?.models || []))
          .catch(() => setModels([]))
          .finally(() => setLoadingModels(false));
      } else {
        setLoadingModels(false);
      }
    }
  }, [fetchHealth, isBackendOnline, models.length]);

  const recentHistory = history.slice(0, 5);

  const getModuleLabel = (type: string) => {
    switch (type) {
      case 'xray_multilabel':
        return '2D X-Ray Screening';
      case 'xray_binary':
        return 'Binary Classifier';
      case 'ct_session':
        return '3D CT Explorer';
      case 'dual_view_ssm':
        return 'Dual-View CXR Lab';
      default:
        return 'Thoracic Analysis';
    }
  };

  const loadedModelCount =
    typeof readiness?.models_loaded === 'object' && readiness.models_loaded !== null
      ? Object.values(readiness.models_loaded).filter(Boolean).length
      : (readiness as any)?.models_loaded_count ?? (models.length || 4);

  return (
    <div className="space-y-8">
      {/* SECTION 1: Welcome Header */}
      <section className="pb-6 border-b border-[#e2e8f0] flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1.5">
            <span className="text-[10px] font-mono uppercase tracking-wider text-amber-900 bg-amber-100 px-2 py-0.5 rounded font-semibold border border-amber-300">
              Clinical Research Edition
            </span>
            <span className="text-slate-300">·</span>
            <span className="text-xs text-[#74688b]">Workstation v3.1</span>
          </div>
          <h2 className="text-2xl font-bold tracking-tight text-[#201536]">
            Thoracic Intelligence Station
          </h2>
          <p className="text-sm text-[#74688b] mt-1 max-w-2xl">
            Unified thoracic imaging and volumetric research workstation.
          </p>
        </div>

        {/* Essential System Status Indicators */}
        <div className="flex flex-wrap items-center gap-2.5">
          <Badge variant={isBackendOnline ? 'emerald' : 'rose'} size="md">
            <span className="w-2 h-2 rounded-full bg-current animate-pulse mr-1.5" />
            {isBackendOnline ? 'Gateway Connected' : 'Gateway Offline'}
          </Badge>

          <Badge variant={readiness?.status === 'ready' ? 'amber' : 'rose'} size="md">
            <Cpu className="w-3.5 h-3.5 mr-1 text-amber-700" />
            <span>Models: {loadedModelCount}/{models.length || 4} Ready</span>
          </Badge>

          <Badge variant="slate" size="md">
            <Zap className="w-3.5 h-3.5 mr-1 text-[#74688b]" />
            <span className="font-mono uppercase">{readiness?.device || 'CPU'}</span>
          </Badge>
        </div>
      </section>

      {/* SECTION 2: Primary Workspaces */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold text-[#74688b] tracking-wider uppercase">
            Primary Workspaces
          </h3>
          <span className="text-[11px] text-[#74688b]">4 Core Diagnostic Capabilities</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
          {/* Card 1: 2D X-ray Screening */}
          <Card className="hover:border-amber-400 hover:shadow-lg transition-all duration-200 flex flex-col justify-between group bg-white border border-[#e2e8f0] p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className="w-10 h-10 rounded-xl bg-amber-500/10 border border-amber-300/40 flex items-center justify-center text-amber-600 group-hover:scale-105 transition-transform">
                  <Scan className="w-5 h-5" />
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200 font-medium">
                  6 Conditions
                </span>
              </div>
              <div>
                <h4 className="text-base font-bold text-[#201536] group-hover:text-amber-700 transition-colors">
                  2D X-Ray Screening
                </h4>
                <p className="text-xs text-[#74688b] mt-1.5 line-clamp-2 leading-relaxed">
                  Multi-label DenseNet121 & ResNet screening with dual Doctor/Patient explainability.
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
                  <span>Open Screening</span>
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
            </div>
          </Card>

          {/* Card 2: Dual-View CXR Reconstruction */}
          <Card className="hover:border-amber-400 hover:shadow-lg transition-all duration-200 flex flex-col justify-between group bg-white border border-[#e2e8f0] p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className="w-10 h-10 rounded-xl bg-amber-500/10 border border-amber-300/40 flex items-center justify-center text-amber-600 group-hover:scale-105 transition-transform">
                  <SplitSquareVertical className="w-5 h-5" />
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-amber-50 text-amber-800 border border-amber-200 font-medium">
                  20-Mode SSM
                </span>
              </div>
              <div>
                <h4 className="text-base font-bold text-[#201536] group-hover:text-amber-700 transition-colors">
                  Dual-View CXR Reconstruction
                </h4>
                <p className="text-xs text-[#74688b] mt-1.5 line-clamp-2 leading-relaxed">
                  Frontal and lateral radiograph matching to synthesize anatomical 3D lung surfaces.
                </p>
              </div>
            </div>
            <div className="pt-5 mt-auto">
              <Link to="/dual-view">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full justify-between border-[#e2e8f0] text-[#201536] bg-[#f8fafc] hover:border-amber-400 hover:bg-amber-50 hover:text-amber-900 shadow-xs"
                >
                  <span>Open 3D SSM Lab</span>
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
            </div>
          </Card>

          {/* Card 3: 3D CT Explorer */}
          <Card className="hover:border-amber-400 hover:shadow-lg transition-all duration-200 flex flex-col justify-between group bg-white border border-[#e2e8f0] p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className="w-10 h-10 rounded-xl bg-amber-500/10 border border-amber-300/40 flex items-center justify-center text-amber-600 group-hover:scale-105 transition-transform">
                  <Box className="w-5 h-5" />
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-100 text-[#74688b] border border-[#e2e8f0] font-medium">
                  SimpleITK 2.5
                </span>
              </div>
              <div>
                <h4 className="text-base font-bold text-[#201536] group-hover:text-amber-700 transition-colors">
                  3D CT Explorer
                </h4>
                <p className="text-xs text-[#74688b] mt-1.5 line-clamp-2 leading-relaxed">
                  Multi-planar orthogonal slicing, watertight Marching Cubes, and LUNA16 nodule registry.
                </p>
              </div>
            </div>
            <div className="pt-5 mt-auto">
              <Link to="/ct-explorer">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full justify-between border-[#e2e8f0] text-[#201536] bg-[#f8fafc] hover:border-amber-400 hover:bg-amber-50 hover:text-amber-900 shadow-xs"
                >
                  <span>Open CT Workspace</span>
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
            </div>
          </Card>

          {/* Card 4: Research Benchmarks */}
          <Card className="hover:border-amber-400 hover:shadow-lg transition-all duration-200 flex flex-col justify-between group bg-white border border-[#e2e8f0] p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className="w-10 h-10 rounded-xl bg-amber-500/10 border border-amber-300/40 flex items-center justify-center text-amber-600 group-hover:scale-105 transition-transform">
                  <LineChart className="w-5 h-5" />
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-100 text-[#74688b] border border-[#e2e8f0] font-medium">
                  40.8k Cases
                </span>
              </div>
              <div>
                <h4 className="text-base font-bold text-[#201536] group-hover:text-amber-700 transition-colors">
                  Research Benchmarks
                </h4>
                <p className="text-xs text-[#74688b] mt-1.5 line-clamp-2 leading-relaxed">
                  Audited clinical research metrics across external cohorts (NIH, CheXpert, VinDr).
                </p>
              </div>
            </div>
            <div className="pt-5 mt-auto">
              <Link to="/research-docs?tab=benchmarks">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full justify-between border-[#e2e8f0] text-[#201536] bg-[#f8fafc] hover:border-amber-400 hover:bg-amber-50 hover:text-amber-900 shadow-xs"
                >
                  <span>View Benchmarks</span>
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
            </div>
          </Card>
        </div>
      </section>

      {/* SECTION 3 & 4: Recent Activity & System Health Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* SECTION 3: Recent Activity (6 cols) */}
        <div className="lg:col-span-6 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold text-[#74688b] tracking-wider uppercase">
              Recent Activity
            </h3>
            <Link
              to="/history"
              className="text-xs font-medium text-amber-700 hover:text-amber-900 flex items-center gap-1"
            >
              <span>View All</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <Card className="border-[#e2e8f0] bg-white shadow-xs p-0 overflow-hidden min-h-[300px]">
            {recentHistory.length === 0 ? (
              <div className="h-64 flex flex-col items-center justify-center text-center p-6 text-[#74688b]">
                <History className="w-8 h-8 text-slate-300 mb-2.5" />
                <p className="text-xs font-semibold text-[#201536]">
                  No recent activity recorded in this session.
                </p>
                <p className="text-[11px] text-[#74688b] mt-1 max-w-xs">
                  Run a 2D radiograph screening or explore a 3D CT scan to log an audit entry.
                </p>
                <Link to="/xray" className="mt-4">
                  <Button variant="outline" size="sm" className="text-xs border-[#e2e8f0]">
                    <span>Start Screening</span>
                  </Button>
                </Link>
              </div>
            ) : (
              <div className="divide-y divide-[#f1f5f9]">
                {recentHistory.map((item) => (
                  <div
                    key={item.id}
                    className="p-3.5 flex items-center justify-between text-xs hover:bg-slate-50/60 transition-colors"
                  >
                    <div className="flex items-center gap-3">
                      <div className="p-2 rounded-lg bg-amber-50 text-amber-600 border border-amber-200/60">
                        <FileText className="w-4 h-4" />
                      </div>
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="font-semibold text-[#201536]">
                            {getModuleLabel(item.type)}
                          </span>
                          <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-slate-100 text-[#74688b] border border-[#e2e8f0]">
                            Logged
                          </span>
                        </div>
                        <span className="text-[11px] font-mono text-[#74688b] block mt-0.5 truncate max-w-[220px]">
                          {item.filename}
                        </span>
                      </div>
                    </div>

                    <div className="text-right">
                      <span className="text-[10px] font-mono text-[#74688b] block">
                        {new Date(item.timestamp).toLocaleTimeString([], {
                          hour: '2-digit',
                          minute: '2-digit',
                        })}
                      </span>
                      <Link
                        to="/history"
                        className="text-[11px] text-amber-700 hover:text-amber-900 font-medium hover:underline"
                      >
                        Details
                      </Link>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>

        {/* SECTION 4: System Health & Model Readiness (6 cols) */}
        <div className="lg:col-span-6 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold text-[#74688b] tracking-wider uppercase">
              System Health & Telemetry
            </h3>
            <Link
              to="/settings"
              className="text-xs font-medium text-amber-700 hover:text-amber-900 flex items-center gap-1"
            >
              <span>System Diagnostics</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="space-y-4">
            {/* Quick 4-indicator health summary */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="p-3 rounded-xl bg-white border border-[#e2e8f0] shadow-xs">
                <span className="text-[10px] text-[#74688b] uppercase font-mono block">Backend</span>
                <span className="text-xs font-bold text-emerald-700 flex items-center gap-1 mt-1">
                  <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
                  {isBackendOnline ? 'Online' : 'Offline'}
                </span>
              </div>
              <div className="p-3 rounded-xl bg-white border border-[#e2e8f0] shadow-xs">
                <span className="text-[10px] text-[#74688b] uppercase font-mono block">Readiness</span>
                <span className="text-xs font-bold text-amber-700 flex items-center gap-1 mt-1">
                  <CheckCircle2 className="w-3 h-3 text-amber-600" />
                  {readiness?.status === 'ready' ? 'Ready' : 'Checking'}
                </span>
              </div>
              <div className="p-3 rounded-xl bg-white border border-[#e2e8f0] shadow-xs">
                <span className="text-[10px] text-[#74688b] uppercase font-mono block">Runtime</span>
                <span className="text-xs font-bold text-[#201536] font-mono mt-1 block">
                  {readiness?.device?.toUpperCase() || 'CPU'}
                </span>
              </div>
              <div className="p-3 rounded-xl bg-white border border-[#e2e8f0] shadow-xs">
                <span className="text-[10px] text-[#74688b] uppercase font-mono block">Event Loop</span>
                <span className="text-xs font-bold text-emerald-700 font-mono mt-1 block">
                  Active
                </span>
              </div>
            </div>

            {/* Models Loaded Panel */}
            <Card
              title="Active Model Inventory"
              subtitle="PyTorch frozen weights in memory"
              className="border-[#e2e8f0] bg-white shadow-xs p-4"
              headerAction={
                <Link to="/research-docs?tab=models">
                  <span className="text-xs text-amber-700 hover:text-amber-900 font-medium">
                    Registry
                  </span>
                </Link>
              }
            >
              {loadingModels ? (
                <div className="h-28 flex items-center justify-center text-xs text-[#74688b] font-mono">
                  Loading model registry...
                </div>
              ) : models.length === 0 ? (
                <div className="h-28 flex flex-col items-center justify-center text-xs text-[#74688b]">
                  <AlertCircle className="w-5 h-5 text-amber-600 mb-1" />
                  <span>No models loaded from gateway.</span>
                </div>
              ) : (
                <div className="divide-y divide-[#f1f5f9]">
                  {models.map((m) => {
                    const isLoaded =
                      (readiness?.models_loaded as Record<string, boolean> | undefined)?.[m.id] ??
                      false;
                    return (
                      <div
                        key={m.id}
                        className="py-2.5 flex items-center justify-between text-xs"
                      >
                        <div className="space-y-0.5">
                          <div className="flex items-center gap-2">
                            <span className="font-semibold text-[#201536]">{m.name}</span>
                            <Badge variant="amber" size="sm">
                              {m.architecture}
                            </Badge>
                          </div>
                          <p className="text-[#74688b] text-[10px] font-mono">
                            {m.task || 'Inference Model'}
                          </p>
                        </div>

                        <div className="text-right font-mono text-[11px] space-y-0.5">
                          <span
                            className={`font-semibold flex items-center gap-1 justify-end ${
                              isLoaded ? 'text-emerald-700' : 'text-amber-700'
                            }`}
                          >
                            {isLoaded ? (
                              <>
                                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                                Ready
                              </>
                            ) : (
                              <>
                                <AlertCircle className="w-3.5 h-3.5 text-amber-600" />
                                Frozen
                              </>
                            )}
                          </span>
                          <div className="flex items-center gap-1.5 text-[#74688b] text-[10px] justify-end font-medium">
                            {m.metrics?.parameters && (
                              <span>{(m.metrics.parameters / 1000000).toFixed(2)}M</span>
                            )}
                            {m.metrics?.parameters && <span>·</span>}
                            <span>{m.labels ? `${m.labels.length} Classes` : 'Binary'}</span>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </Card>
          </div>
        </div>
      </div>
    </div>
  );
};
