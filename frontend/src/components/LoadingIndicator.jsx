import React from "react";
import { Cpu } from "lucide-react";

export default function LoadingIndicator() {
  return (
    <div className="flex gap-4 w-full justify-start items-start">
      {/* Bot Icon */}
      <div className="flex-shrink-0 w-8 h-8 rounded-full border border-[#E5DFD3] bg-[#FCFAF7] flex items-center justify-center mt-1 shadow-sm">
        <Cpu className="w-4 h-4 text-[#8C6D58] animate-pulse" />
      </div>

      {/* Typing dots container */}
      <div className="flex flex-col mt-2">
        <div className="flex items-center gap-1.5">
          {/* Animated pulsing dots */}
          <span className="w-1.5 h-1.5 rounded-full bg-[#8C6D58] animate-bounce [animation-delay:-0.3s]"></span>
          <span className="w-1.5 h-1.5 rounded-full bg-[#8C6D58] animate-bounce [animation-delay:-0.15s]"></span>
          <span className="w-1.5 h-1.5 rounded-full bg-[#8C6D58] animate-bounce"></span>
          
          <span className="text-xs text-[#8A8478] font-mono ml-2">
            Compiling grounded knowledge...
          </span>
        </div>
      </div>
    </div>
  );
}
