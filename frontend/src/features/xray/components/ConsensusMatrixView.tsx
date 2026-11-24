import React, { useState } from 'react';
import { XRayOrchestrationResponse } from '@/types/xray';
import { useAppStore } from '@/store/useAppStore';
import { ScreeningResultHeader } from './ScreeningResultHeader';
import { DetectedFindingsSection } from './DetectedFindingsSection';
import { AdvancedModelAnalysis } from './AdvancedModelAnalysis';
import {
  PrintableScreeningReport,
  triggerPrintWithMount,
} from './PrintableScreeningReport';

interface ConsensusMatrixViewProps {
  result: XRayOrchestrationResponse;
  fileName: string;
  onOpenExplain?: (disease: string) => void;
  onOpenGlossary?: () => void;
  sourceFile?: File | null;
  sourcePreviewUrl?: string | null;
  initialAdvancedExpanded?: boolean;
}

export const ConsensusMatrixView: React.FC<ConsensusMatrixViewProps> = ({
  result,
  fileName,
  onOpenExplain,
  onOpenGlossary,
  sourceFile,
  sourcePreviewUrl,
  initialAdvancedExpanded = false,
}) => {
  const { userExperienceMode, setUserExperienceMode } = useAppStore();
  const [isReportPreviewOpen, setIsReportPreviewOpen] = useState<boolean>(false);
  const [isPrintingActive, setIsPrintingActive] = useState<boolean>(false);

  const isPatient = userExperienceMode === 'patient';

  const handlePrint = () => {
    triggerPrintWithMount(setIsPrintingActive);
    setTimeout(() => setIsPrintingActive(false), 500);
  };

  return (
    <div className="space-y-5" data-testid="clinical-screening-results">
      {/* Screen-only Clinical UX Hierarchy */}
      <div className="space-y-5 print:hidden">
        {/* 1. Overall X-ray Screening Result */}
        <ScreeningResultHeader
          result={result}
          fileName={fileName}
          isPatient={isPatient}
          onChangeMode={setUserExperienceMode}
          onPrint={handlePrint}
          onOpenReportPreview={() => setIsReportPreviewOpen(true)}
        />

        {/* 2. Detected Screening Findings + 3. Load More Details + 4. Detailed Explanations */}
        <DetectedFindingsSection
          result={result}
          isPatient={isPatient}
          onOpenExplain={onOpenExplain}
          onOpenGlossary={onOpenGlossary}
        />

        {/* 5. Advanced Model Analysis (Collapsed by default, Doctor/Researcher mode) */}
        <AdvancedModelAnalysis
          result={result}
          isPatient={isPatient}
          initialExpanded={initialAdvancedExpanded}
          sourceFile={sourceFile}
          sourcePreviewUrl={sourcePreviewUrl}
        />
      </div>

      {/* Printable Report & Preview Modal strictly bound to active inference result */}
      <PrintableScreeningReport
        result={result}
        fileName={fileName}
        isPatient={isPatient}
        isPreviewOpen={isReportPreviewOpen}
        forcePrintMount={isPrintingActive}
        onClosePreview={() => setIsReportPreviewOpen(false)}
        onPrint={handlePrint}
      />
    </div>
  );
};
