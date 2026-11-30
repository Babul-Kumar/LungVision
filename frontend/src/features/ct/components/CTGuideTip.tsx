import React, { useState } from 'react';
import { HelpCircle, X } from 'lucide-react';

interface CTGuideTipProps {
  title: string;
  children: React.ReactNode;
  buttonLabel?: string;
}

/**
 * Compact inline help toggle that keeps dense medical explanations hidden until
 * a clinician or student clicks to read what a panel or metric means.
 */
export const CTGuideTip: React.FC<CTGuideTipProps> = ({
  title,
  children,
  buttonLabel = 'What does this mean?',
}) => {
  const [open, setOpen] = useState(false);

  return (
    <div className="inline-block">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium transition-colors border ${
          open
            ? 'bg-amber-50 border-amber-300 text-amber-900'
            : 'bg-slate-50 border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:border-amber-300/70'
        }`}
      >
        <HelpCircle className="w-3 h-3 text-amber-600 shrink-0" />
        <span>{open ? 'Hide Guide' : buttonLabel}</span>
      </button>

      {open && (
        <div
          role="note"
          className="mt-2 p-2.5 rounded-xl bg-amber-50/70 border border-amber-200/90 text-[11px] leading-relaxed text-[#3b2a54] shadow-xs animate-panel-enter flex items-start justify-between gap-2"
        >
          <div>
            <span className="font-semibold text-amber-950 block mb-0.5">{title}</span>
            <div>{children}</div>
          </div>
          <button
            type="button"
            onClick={() => setOpen(false)}
            aria-label={`Close ${title}`}
            className="text-amber-700 hover:text-amber-950 p-0.5 shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
};
