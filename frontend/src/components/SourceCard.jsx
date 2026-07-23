import React, { useState } from "react";
import { ChevronDown, ChevronUp, FileText, CheckCircle2 } from "lucide-react";

export default function SourceCard({ source }) {
  const [isExpanded, setIsExpanded] = useState(false);

  // Format the confidence score to percentage representation
  const matchPercentage = Math.round(source.score * 100);

  // Dynamic color resolution based on confidence score strength
  const getBadgeColors = (score) => {
    if (score >= 0.75) return "bg-emerald-50 dark:bg-emerald-950/20 text-emerald-700 dark:text-emerald-400 border-emerald-200/60 dark:border-emerald-900/30";
    if (score >= 0.65) return "bg-[#FDFBF7] dark:bg-[#151411] text-[#8C6D58] dark:text-[#A69F90] border-[#E5DFD3] dark:border-[#2C2923]";
    return "bg-[#F2ECE0]/50 dark:bg-[#1D1C19]/50 text-[#8A8478] dark:text-[#8A8478] border-[#E5DFD3] dark:border-[#2C2923]";
  };

  return (
    <div className="rounded-lg border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] overflow-hidden transition-all duration-200 hover:border-[#D7CFC0] dark:hover:border-[#3D3A32] shadow-sm">
      {/* Header (Always Visible) */}
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between p-3 text-left focus:outline-none"
      >
        <div className="flex items-center gap-2.5 min-w-0 pr-2">
          <div className="flex-shrink-0 w-7 h-7 rounded bg-[#E5DFD3]/40 dark:bg-[#2C2923]/40 flex items-center justify-center">
            <FileText className="w-4 h-4 text-[#8C6D58] dark:text-[#A69F90]" />
          </div>
          <div className="min-w-0">
            <p className="text-xs font-semibold text-[#1D1C1A] dark:text-[#EADECC] truncate">
              {source.chapter}
            </p>
            <p className="text-[10px] text-[#8A8478] dark:text-[#8A8478] font-mono">
              {source.chunk_id}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3 flex-shrink-0">
          {/* Confidence Badge */}
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-bold border ${getBadgeColors(
              source.score
            )}`}
          >
            <CheckCircle2 className="w-3 h-3" />
            {matchPercentage}% Match
          </span>

          {/* Toggle Indicator */}
          {isExpanded ? (
            <ChevronUp className="w-4 h-4 text-[#8A8478] dark:text-[#A69F90]" />
          ) : (
            <ChevronDown className="w-4 h-4 text-[#8A8478] dark:text-[#A69F90]" />
          )}
        </div>
      </button>

      {/* Expanded preview text */}
      {isExpanded && (
        <div className="px-4 pb-4 pt-1 border-t border-[#E5DFD3]/60 dark:border-[#2C2923]/60 bg-[#F2ECE0]/10 dark:bg-[#1D1C19]/10">
          <div className="rounded bg-white dark:bg-[#0C0C0A] p-3 text-xs text-[#6E6B64] dark:text-[#A69F90] font-serif leading-relaxed whitespace-pre-wrap border border-[#E5DFD3] dark:border-[#2C2923]">
            {source.content || "Context source snippet loaded for grounding."}
          </div>
        </div>
      )}
    </div>
  );
}
