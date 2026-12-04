import React from "react";
import { User, Cpu, ChevronRight } from "lucide-react";
import SourceCard from "./SourceCard";

export default function MessageBubble({ message }) {
  const isUser = message.role === "user";

  return (
    <div className={`flex gap-4 w-full ${isUser ? "justify-end" : "justify-start"}`}>
      {/* Bot Icon (Left Side) */}
      {!isUser && (
        <div className="flex-shrink-0 w-8 h-8 rounded-full border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] flex items-center justify-center mt-1 shadow-sm">
          <Cpu className="w-4 h-4 text-[#8C6D58] dark:text-[#A69F90]" />
        </div>
      )}

      {/* Message Content Area */}
      <div className={`flex flex-col max-w-[85%] sm:max-w-[75%] gap-2`}>
        {/* Actual Message Card */}
        <div
          className={`px-4 py-3 rounded-2xl text-sm leading-relaxed ${
            isUser
              ? "bg-[#FCFAF7] dark:bg-[#151411] border border-[#E5DFD3] dark:border-[#2C2923] text-[#1D1C1A] dark:text-[#EADECC] rounded-tr-none shadow-sm"
              : "bg-transparent text-[#1D1C1A] dark:text-[#EADECC] font-serif text-base border-0 p-0 leading-relaxed"
          }`}
        >
          {message.content}
        </div>

        {/* Spoiler-free mode: show which chapters the answer was limited to */}
        {!isUser && message.limitedTo ? (
          <p className="text-[11px] text-[#8A8478] px-1">
            Answered from chapters 1–{message.limitedTo}
          </p>
        ) : null}

        {/* Citations / Grounded Sources display (For Bot Messages only) */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <div className="mt-2 flex flex-col gap-2">
            {/* Context sources header label */}
            <div className="flex items-center gap-1.5 text-[10px] font-semibold tracking-wider text-[#8A8478] dark:text-[#8A8478] uppercase px-1">
              <ChevronRight className="w-3 h-3 text-[#8C6D58] dark:text-[#A69F90]" />
              Grounded Sources Cited ({message.sources.length})
            </div>

            {/* Source items lists */}
            <div className="grid gap-2 sm:grid-cols-1">
              {message.sources.map((src, idx) => (
                <SourceCard key={idx} source={src} />
              ))}
            </div>
          </div>
        )}
      </div>

      {/* User Icon (Right Side) */}
      {isUser && (
        <div className="flex-shrink-0 w-8 h-8 rounded-full border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] flex items-center justify-center mt-1 shadow-sm">
          <User className="w-4 h-4 text-[#8A8478] dark:text-[#A69F90]" />
        </div>
      )}
    </div>
  );
}
