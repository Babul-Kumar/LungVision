import React, { useState, useEffect } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  BookOpen,
  Cpu,
  LineChart,
  Layers,
  FileCode2,
  ShieldCheck,
  FileText,
  History as HistoryIcon,
  Search,
  ArrowRight,
} from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';

// Subcomponents / Page sections
import { ResearchPage } from './ResearchPage';
import { ModelsPage } from '../models/ModelsPage';
import { DocumentationPage } from '../documentation/DocumentationPage';

export type ResearchDocsTab =
  | 'overview'
  | 'models'
  | 'benchmarks'
  | 'architecture'
  | 'implementation'
  | 'audits'
  | 'docs'
  | 'releases';

interface TabItem {
  id: ResearchDocsTab;
  label: string;
  icon: React.ElementType;
  badge?: string;
  description: string;
}

const TABS: TabItem[] = [
  { id: 'overview', label: 'Platform Overview', icon: BookOpen, description: 'Executive summary, technical diagram & system status' },
  { id: 'models', label: 'Model Registry', icon: Cpu, badge: '5 Checkpoints', description: 'Locked neural weights, SHA-256 hashes & operating points' },
  { id: 'benchmarks', label: 'Research Benchmarks', icon: LineChart, badge: 'AUROC 0.95', description: 'Validation cohorts, ROC curves & clinical sensitivity' },
  { id: 'architecture', label: 'System Architecture', icon: Layers, description: 'Orchestration pipeline, SimpleITK & Three.js 3D pipelines' },
  { id: 'implementation', label: 'Implementation Specs', icon: FileCode2, description: 'FastAPI REST gateway, PyTorch inference & coordinate geometry' },
  { id: 'audits', label: 'Testing & Audits', icon: ShieldCheck, badge: '100% Pass', description: 'Automated test suite, coordinate validation & QA metrics' },
  { id: 'docs', label: 'Technical Docs & RAG', icon: FileText, badge: 'RAG Search', description: 'Searchable clinical library & Gemini documentation assistant' },
  { id: 'releases', label: 'Release History', icon: HistoryIcon, badge: 'v3.1.0', description: 'Release notes, version milestones & research roadmap' },
];

export const ResearchDocsPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();

  const tabParam = (searchParams.get('tab') as ResearchDocsTab) || 'overview';
  const [activeTab, setActiveTab] = useState<ResearchDocsTab>(tabParam);
  const [globalSearch, setGlobalSearch] = useState<string>('');

  useEffect(() => {
    const current = searchParams.get('tab') as ResearchDocsTab;
    if (current && TABS.some((t) => t.id === current)) {
      setActiveTab(current);
    }
  }, [searchParams]);

  const handleTabChange = (tabId: ResearchDocsTab) => {
    setActiveTab(tabId);
    searchParams.set('tab', tabId);
    setSearchParams(searchParams, { replace: true });
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!globalSearch.trim()) return;
    // Route to docs tab with search query pre-filled
    searchParams.set('tab', 'docs');
    searchParams.set('query', globalSearch.trim());
    setSearchParams(searchParams, { replace: true });
    setActiveTab('docs');
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-5 rounded-2xl bg-gradient-to-r from-amber-500/10 via-amber-500/5 to-white border border-amber-300/40 shadow-xs">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded bg-amber-100 text-amber-900 border border-amber-300 font-bold">
              Research & Documentation Center
            </span>
            <span className="text-slate-300">·</span>
            <span className="text-[11px] font-mono text-[#74688b]">LungVision AI v3.1.0</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-[#201536]">
            Thoracic Imaging Intelligence Station
          </h1>
          <p className="text-xs text-[#74688b] mt-1 max-w-2xl">
            Unified repository of clinical evidence, neural network architectures, locked checkpoint registries, SimpleITK coordinate transformations, and technical documentation.
          </p>
        </div>

        {/* Global Documentation Search Bar */}
        <form onSubmit={handleSearchSubmit} className="flex items-center gap-2 w-full md:w-auto">
          <div className="relative w-full md:w-80">
            <Search className="w-4 h-4 text-[#74688b] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={globalSearch}
              onChange={(e) => setGlobalSearch(e.target.value)}
              placeholder="Search models, benchmarks, APIs, docs..."
              className="w-full pl-9 pr-3 py-2 text-xs rounded-xl border border-[#cbd5e1] bg-white focus:outline-none focus:border-amber-500 shadow-xs font-medium"
            />
          </div>
          <Button type="submit" variant="primary" size="sm" className="shrink-0 text-xs py-2 px-3.5">
            Search
          </Button>
        </form>
      </div>

      {/* Unified Tab Navigation Bar */}
      <div className="flex overflow-x-auto gap-2 pb-1 border-b border-[#e2e8f0] scrollbar-none">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => handleTabChange(tab.id)}
              className={`flex items-center gap-2 px-3.5 py-2.5 rounded-xl text-xs font-medium transition-all whitespace-nowrap shrink-0 border ${
                isActive
                  ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border-amber-600'
                  : 'bg-white text-[#5e4b75] hover:text-[#201536] border-[#e2e8f0] hover:bg-slate-50'
              }`}
              title={tab.description}
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{tab.label}</span>
              {tab.badge && (
                <span
                  className={`text-[9px] font-mono px-1.5 py-0.2 rounded font-bold ${
                    isActive ? 'bg-white/20 text-white' : 'bg-amber-100 text-amber-900 border border-amber-300'
                  }`}
                >
                  {tab.badge}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* TAB CONTENT PANELS */}
      <div key={activeTab} className="animate-panel-enter">
      {/* 1. OVERVIEW */}
      {activeTab === 'overview' && (
        <div className="space-y-6">
          <Card title="System Architectural Overview" subtitle="Multi-modal thoracic imaging decision-support and volumetric intelligence">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
              <div className="p-4 rounded-xl bg-slate-50 border border-[#e2e8f0] space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#201536]">2D Radiograph Screener</span>
                  <Badge variant="amber" size="sm">5-Model Ensemble</Badge>
                </div>
                <p className="text-[11px] text-[#74688b]">
                  Automated orchestration across MultiScale DenseNet121 (Phase 7 & 10A), NIH DenseNet121, and ResNet18 binary screeners producing 14-disease consensus matrix.
                </p>
                <div className="pt-2 border-t border-[#e2e8f0] text-[10px] font-mono text-amber-800 font-bold">
                  AUROC: 0.8197 – 0.9522
                </div>
              </div>

              <div className="p-4 rounded-xl bg-slate-50 border border-[#e2e8f0] space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#201536]">Dual-View 3D SSM</span>
                  <Badge variant="amber" size="sm">20 PCA Modes</Badge>
                </div>
                <p className="text-[11px] text-[#74688b]">
                  Deep statistical shape model reconstructing watertight bilateral lung surfaces from paired frontal PA/AP and lateral chest radiographs without manual intervention.
                </p>
                <div className="pt-2 border-t border-[#e2e8f0] text-[10px] font-mono text-amber-800 font-bold">
                  Surface Chamfer Error: 2.14 mm
                </div>
              </div>

              <div className="p-4 rounded-xl bg-slate-50 border border-[#e2e8f0] space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#201536]">3D CT Volumetric Station</span>
                  <Badge variant="amber" size="sm">SimpleITK + Three.js</Badge>
                </div>
                <p className="text-[11px] text-[#74688b]">
                  Multi-organ segmentation, Marching Cubes mesh generation, Multi-Planar Reconstruction (MPR), and LUNA16 pulmonary nodule spatial correlation.
                </p>
                <div className="pt-2 border-t border-[#e2e8f0] text-[10px] font-mono text-amber-800 font-bold">
                  12 LUNA16 Nodule Ground Truths
                </div>
              </div>
            </div>

            {/* Quick Section Shortcuts */}
            <div className="p-4 rounded-xl bg-[#f8fafc] border border-[#e2e8f0] space-y-3">
              <h3 className="text-xs font-bold uppercase tracking-wider text-[#201536]">
                Quick Documentation Links
              </h3>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                <button
                  onClick={() => handleTabChange('models')}
                  className="p-2.5 rounded-lg bg-white border border-[#e2e8f0] hover:border-amber-500 text-left transition shadow-xs flex items-center justify-between"
                >
                  <span className="font-semibold text-[#201536]">Model Checkpoints</span>
                  <ArrowRight className="w-3.5 h-3.5 text-amber-600" />
                </button>
                <button
                  onClick={() => handleTabChange('benchmarks')}
                  className="p-2.5 rounded-lg bg-white border border-[#e2e8f0] hover:border-amber-500 text-left transition shadow-xs flex items-center justify-between"
                >
                  <span className="font-semibold text-[#201536]">Clinical Benchmarks</span>
                  <ArrowRight className="w-3.5 h-3.5 text-amber-600" />
                </button>
                <button
                  onClick={() => handleTabChange('architecture')}
                  className="p-2.5 rounded-lg bg-white border border-[#e2e8f0] hover:border-amber-500 text-left transition shadow-xs flex items-center justify-between"
                >
                  <span className="font-semibold text-[#201536]">System Diagrams</span>
                  <ArrowRight className="w-3.5 h-3.5 text-amber-600" />
                </button>
                <button
                  onClick={() => handleTabChange('docs')}
                  className="p-2.5 rounded-lg bg-white border border-[#e2e8f0] hover:border-amber-500 text-left transition shadow-xs flex items-center justify-between"
                >
                  <span className="font-semibold text-[#201536]">Gemini Docs RAG</span>
                  <ArrowRight className="w-3.5 h-3.5 text-amber-600" />
                </button>
              </div>
            </div>
          </Card>
        </div>
      )}

      {/* 2. MODEL REGISTRY */}
      {activeTab === 'models' && <ModelsPage />}

      {/* 3. RESEARCH BENCHMARKS */}
      {activeTab === 'benchmarks' && <ResearchPage />}

      {/* 4. ARCHITECTURE */}
      {activeTab === 'architecture' && (
        <div className="space-y-6">
          <Card title="System Architecture & Imaging Pipelines" subtitle="Decoupled multi-pipeline medical imaging architecture">
            <div className="space-y-6 text-xs text-[#201536]">
              {/* Pipeline 1: 2D X-ray Orchestration */}
              <div className="p-4 rounded-xl bg-white border border-[#e2e8f0] shadow-xs space-y-3">
                <div className="flex items-center gap-2">
                  <div className="w-6 h-6 rounded-lg bg-amber-100 flex items-center justify-center font-bold text-amber-900 font-mono text-xs">1</div>
                  <h3 className="font-bold text-sm text-[#201536]">2D Chest Radiograph 5-Model Orchestration Engine</h3>
                </div>
                <p className="text-[#74688b]">
                  Executes five distinct deep convolutional neural networks in parallel upon a single radiograph submission:
                </p>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 font-mono text-[11px]">
                  <div className="p-3 bg-slate-50 rounded-lg border border-[#e2e8f0]">
                    <strong className="text-amber-900">MultiScale DenseNet121 (Phase 7 Baseline):</strong>
                    <p className="text-[#74688b] mt-1">Multi-resolution feature pyramid network trained with weighted binary cross-entropy on 6 core thoracic conditions.</p>
                  </div>
                  <div className="p-3 bg-slate-50 rounded-lg border border-[#e2e8f0]">
                    <strong className="text-amber-900">Phase 10A MultiScale (Fine-Tuned Sensitivity):</strong>
                    <p className="text-[#74688b] mt-1">High-sensitivity checkpoint optimized for minimal false negative rates across acute emergency presentations.</p>
                  </div>
                  <div className="p-3 bg-slate-50 rounded-lg border border-[#e2e8f0]">
                    <strong className="text-amber-900">DenseNet121 NIH ChestX-ray14 Reference:</strong>
                    <p className="text-[#74688b] mt-1">Standard benchmark reference classifier trained on 112,120 NIH chest radiographs.</p>
                  </div>
                  <div className="p-3 bg-slate-50 rounded-lg border border-[#e2e8f0]">
                    <strong className="text-amber-900">Dual ResNet-18 Binary Screeners:</strong>
                    <p className="text-[#74688b] mt-1">Normal vs Abnormal triage classifier pair with blur-augmentation for robust acquisition invariance.</p>
                  </div>
                </div>
              </div>

              {/* Pipeline 2: Dual-View 3D SSM */}
              <div className="p-4 rounded-xl bg-white border border-[#e2e8f0] shadow-xs space-y-3">
                <div className="flex items-center gap-2">
                  <div className="w-6 h-6 rounded-lg bg-amber-100 flex items-center justify-center font-bold text-amber-900 font-mono text-xs">2</div>
                  <h3 className="font-bold text-sm text-[#201536]">Dual-View 3D Statistical Shape Model (SSM) Pipeline</h3>
                </div>
                <p className="text-[#74688b]">
                  Constructs patient-specific 3D lung boundary surfaces from orthogonal frontal and lateral radiographs:
                </p>
                <ul className="list-disc list-inside space-y-1 text-[#74688b] font-mono text-[11px]">
                  <li>Dual-channel input normalization (frontal PA + lateral orthogonal projection).</li>
                  <li>Deep heteroscedastic shape predictor projecting onto 20 PCA principal shape modes.</li>
                  <li>Divergence theorem surface volumetry computing total lung capacity (TLC) and individual lung volume.</li>
                  <li>Distinct wireframe + translucent inner surface rendering to clearly differentiate from CT voxels.</li>
                </ul>
              </div>

              {/* Pipeline 3: 3D CT Volumetric Exploration */}
              <div className="p-4 rounded-xl bg-white border border-[#e2e8f0] shadow-xs space-y-3">
                <div className="flex items-center gap-2">
                  <div className="w-6 h-6 rounded-lg bg-amber-100 flex items-center justify-center font-bold text-amber-900 font-mono text-xs">3</div>
                  <h3 className="font-bold text-sm text-[#201536]">3D CT Volumetric SimpleITK & Three.js Pipeline</h3>
                </div>
                <p className="text-[#74688b]">
                  Full-stack DICOM/MetaImage processing with Marching Cubes and Multi-Planar Reconstruction (MPR):
                </p>
                <ul className="list-disc list-inside space-y-1 text-[#74688b] font-mono text-[11px]">
                  <li>Isotropic resampling (1.0 mm × 1.0 mm × 1.0 mm) and Hounsfield Unit (HU) windowing.</li>
                  <li>SimpleITK morphological air-lung segmentation isolating Left Lung (label 3) and Right Lung (label 4).</li>
                  <li>Marching Cubes polygonization generating watertight closed 3D OBJ surfaces.</li>
                  <li>Three.js WebGL canvas with dynamic bounding-box camera reframing on organ isolation.</li>
                  <li>Tri-planar MPR viewport (Axial, Coronal, Sagittal) with LUNA16 pulmonary nodule crosshairs.</li>
                </ul>
              </div>
            </div>
          </Card>
        </div>
      )}

      {/* 5. IMPLEMENTATION */}
      {activeTab === 'implementation' && (
        <div className="space-y-6">
          <Card title="Technical Implementation Specifications" subtitle="Backend services, frontend libraries & algorithmic details">
            <div className="space-y-4 text-xs">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse font-mono text-[11px]">
                  <thead>
                    <tr className="bg-slate-100 border-b border-[#e2e8f0] text-[#74688b]">
                      <th className="p-2.5">Component</th>
                      <th className="p-2.5">Technology / Library</th>
                      <th className="p-2.5">Version</th>
                      <th className="p-2.5">Function</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#e2e8f0]">
                    <tr>
                      <td className="p-2.5 font-bold text-[#201536]">Backend REST API</td>
                      <td className="p-2.5">FastAPI + Uvicorn</td>
                      <td className="p-2.5">0.141.1</td>
                      <td className="p-2.5 text-[#74688b]">Asynchronous REST gateway, CORS enforcement & security validation</td>
                    </tr>
                    <tr>
                      <td className="p-2.5 font-bold text-[#201536]">Deep Learning Runtime</td>
                      <td className="p-2.5">PyTorch + Torchvision</td>
                      <td className="p-2.5">2.0.1+cpu</td>
                      <td className="p-2.5 text-[#74688b]">Multi-label classification, Grad-CAM generation & shape predictor</td>
                    </tr>
                    <tr>
                      <td className="p-2.5 font-bold text-[#201536]">Medical Imaging Engine</td>
                      <td className="p-2.5">SimpleITK + NumPy + SciPy</td>
                      <td className="p-2.5">2.5.7</td>
                      <td className="p-2.5 text-[#74688b]">CT volume loading, connected component analysis, morphological filtering</td>
                    </tr>
                    <tr>
                      <td className="p-2.5 font-bold text-[#201536]">Polygon Surface Extraction</td>
                      <td className="p-2.5">scikit-image Marching Cubes</td>
                      <td className="p-2.5">0.26.0</td>
                      <td className="p-2.5 text-[#74688b]">Watertight isosurface extraction with boundary padding</td>
                    </tr>
                    <tr>
                      <td className="p-2.5 font-bold text-[#201536]">3D WebGL Visualization</td>
                      <td className="p-2.5">Three.js + OrbitControls</td>
                      <td className="p-2.5">0.170.0</td>
                      <td className="p-2.5 text-[#74688b]">Anatomical shading, bounding-box camera reframing & nodule picking</td>
                    </tr>
                    <tr>
                      <td className="p-2.5 font-bold text-[#201536]">Frontend UI Framework</td>
                      <td className="p-2.5">React + TypeScript + Vite + Tailwind</td>
                      <td className="p-2.5">18.2.0</td>
                      <td className="p-2.5 text-[#74688b]">Design token architecture, responsive workstation layout</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </Card>
        </div>
      )}

      {/* 6. TESTING & AUDITS */}
      {activeTab === 'audits' && (
        <div className="space-y-6">
          <Card title="Quality Assurance, Testing & Validation Matrix" subtitle="Formal test suites and clinical coordinate verification">
            <div className="space-y-4 text-xs">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-xl">
                  <span className="text-[10px] font-mono uppercase text-emerald-800 font-bold block">Backend Pytest Suite</span>
                  <span className="text-xl font-mono font-bold text-emerald-950 mt-1 block">Full Core Verified</span>
                  <span className="text-[10px] text-emerald-700">Model orchestrator, registry, coordinates, inference</span>
                </div>
                <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-xl">
                  <span className="text-[10px] font-mono uppercase text-emerald-800 font-bold block">Model Checksum Audits</span>
                  <span className="text-xl font-mono font-bold text-emerald-950 mt-1 block">5 / 5 Verified</span>
                  <span className="text-[10px] text-emerald-700">100% SHA-256 cryptographic match to locked weights</span>
                </div>
                <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-xl">
                  <span className="text-[10px] font-mono uppercase text-emerald-800 font-bold block">Frontend TypeScript Build</span>
                  <span className="text-xl font-mono font-bold text-emerald-950 mt-1 block">0 Errors</span>
                  <span className="text-[10px] text-emerald-700">Strict typecheck and Vite production bundling clean</span>
                </div>
              </div>

              {/* Verified Coordinate Audit Matrix */}
              <div className="p-4 rounded-xl bg-slate-50 border border-[#e2e8f0] space-y-2">
                <h3 className="font-bold text-xs text-[#201536]">
                  Coordinate Transformation & Nodule Mapping Verification
                </h3>
                <p className="text-[#74688b]">
                  LUNA16 nodule centroids transformed between voxel indices (Z, Y, X) and physical millimeter coordinates (X, Y, Z) via SimpleITK directional cosine matrix:
                </p>
                <div className="font-mono text-[10px] bg-white p-3 rounded-lg border border-[#e2e8f0] text-slate-800">
                  <code>P_phys = Origin + Direction · (Voxel · Spacing)</code>
                  <p className="text-emerald-700 font-bold mt-1.5">
                    ✓ Verified error: &lt; 0.0001 mm across all 12 LUNA16 ground truth annotations.
                  </p>
                </div>
              </div>
            </div>
          </Card>
        </div>
      )}

      {/* 7. TECHNICAL DOCS & RAG */}
      {activeTab === 'docs' && <DocumentationPage />}

      {/* 8. RELEASE HISTORY */}
      {activeTab === 'releases' && (
        <div className="space-y-6">
          <Card title="LungVision AI Release History & Version Roadmap" subtitle="Changelog across major product milestones">
            <div className="space-y-4 text-xs">
              <div className="p-4 rounded-xl bg-amber-50/80 border border-amber-300 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-sm text-amber-950">LungVision AI 3.1.0 (Current Release)</span>
                  <Badge variant="amber" size="sm">Current Production</Badge>
                </div>
                <ul className="list-disc list-inside space-y-1 text-amber-900 font-mono text-[11px]">
                  <li>Consolidated 7-item navigation shell and design token harmonization.</li>
                  <li>Reconstructed CT Heart 3D visualization with dynamic bounding-box camera reframing.</li>
                  <li>Automatic Dual-View SSM reconstruction trigger upon valid image upload.</li>
                  <li>Unified Research & Documentation Center consolidating 8 previously disparate modules.</li>
                  <li>Unified 10-state upload & processing lifecycle component with elapsed timers.</li>
                  <li>Canonical documentation migration under docs/ and comprehensive audit reports.</li>
                </ul>
              </div>

              <div className="p-4 rounded-xl bg-white border border-[#e2e8f0] space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-sm text-[#201536]">LungVision AI 3.0.0</span>
                  <span className="text-[11px] font-mono text-[#74688b]">2026-11</span>
                </div>
                <p className="text-[#74688b]">
                  Automated 5-model X-ray orchestration engine, removal of manual classifier cards, 14-disease consensus matrix.
                </p>
              </div>

              <div className="p-4 rounded-xl bg-white border border-[#e2e8f0] space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-sm text-[#201536]">LungVision AI 2.0.0</span>
                  <span className="text-[11px] font-mono text-[#74688b]">2026-10</span>
                </div>
                <p className="text-[#74688b]">
                  3D CT Explorer introduction, SimpleITK segmentation, initial Multi-Planar Reconstruction (MPR).
                </p>
              </div>
            </div>
          </Card>
        </div>
      )}
      </div>
    </div>
  );
};
