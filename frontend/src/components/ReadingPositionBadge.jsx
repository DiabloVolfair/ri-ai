import React, { useEffect, useRef, useState } from "react";
import ReadingPositionStep from "./ReadingPositionStep";

/** Header badge showing the reader's position; opens a popover to change it. */
export default function ReadingPositionBadge({ position, lastChapter, onChange }) {
  const [open, setOpen] = useState(false);
  const boxRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => e.key === "Escape" && setOpen(false);
    const onClick = (e) => boxRef.current && !boxRef.current.contains(e.target) && setOpen(false);
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onClick);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onClick);
    };
  }, [open]);

  if (!position) return null;
  const label = position.mode === "chapter" ? `Up to ch. ${position.chapter}` : "Whole book";

  return (
    <div className="relative" ref={boxRef}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-label={`Reading position: ${label}. Change`}
        className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] hover:bg-[#F2ECE0] dark:hover:bg-[#1D1C19] text-xs text-[#1D1C1A] dark:text-[#EADECC] font-medium transition-all focus:outline-none shadow-sm whitespace-nowrap"
      >
        <span aria-hidden="true">📖</span> {label} <span aria-hidden="true">✎</span>
      </button>

      {open && (
        <div className="absolute right-0 mt-2 w-[min(20rem,calc(100vw-2rem))] p-4 rounded-xl border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] shadow-lg z-50 text-center">
          <p className="text-xs text-[#6E6B64] dark:text-[#A69F90] mb-3">
            Answers only use chapters you&apos;ve read. Changes apply to your next question.
          </p>
          <ReadingPositionStep
            compact
            lastChapter={lastChapter}
            initialChapter={position.mode === "chapter" ? position.chapter : ""}
            onChoose={(pos) => {
              onChange(pos);
              setOpen(false);
            }}
          />
        </div>
      )}
    </div>
  );
}
