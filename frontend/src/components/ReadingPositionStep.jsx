import React, { useState } from "react";
import { BookOpen } from "lucide-react";
import { parseChapter } from "../readingPosition";

/**
 * Asks where the reader is in the book (spoiler-free mode).
 * Shown on first visit before any question, and inside the header badge's popover.
 */
export default function ReadingPositionStep({ lastChapter, onChoose, initialChapter = "", compact = false }) {
  const [text, setText] = useState(initialChapter ? String(initialChapter) : "");
  const [message, setMessage] = useState(null);

  const handleContinue = (e) => {
    e.preventDefault();
    const result = parseChapter(text, lastChapter);
    if (!result.ok) {
      setMessage(result.message);
      return;
    }
    setMessage(null);
    onChoose({ mode: "chapter", chapter: result.chapter });
  };

  return (
    <div className={`w-full ${compact ? "" : "max-w-md mx-auto text-center"}`}>
      {!compact && (
        <>
          <BookOpen className="w-6 h-6 mx-auto mb-3 text-[#8C6D58] dark:text-[#A69F90]" />
          <h2 className="text-lg font-semibold text-[#1D1C1A] dark:text-[#EADECC] mb-1">
            Where are you in Reverend Insanity?
          </h2>
          <p className="text-sm text-[#6E6B64] dark:text-[#A69F90] mb-5">
            Answers will only use chapters you&apos;ve already read.
          </p>
        </>
      )}

      <form onSubmit={handleContinue} className="flex flex-wrap items-center justify-center gap-2" noValidate>
        <label htmlFor="reading-chapter" className="text-sm text-[#1D1C1A] dark:text-[#EADECC]">
          I&apos;m on chapter
        </label>
        <input
          id="reading-chapter"
          type="text"
          inputMode="numeric"
          autoComplete="off"
          value={text}
          onChange={(e) => setText(e.target.value)}
          aria-invalid={message ? "true" : "false"}
          aria-describedby={message ? "reading-chapter-msg" : undefined}
          className="w-20 bg-white dark:bg-[#151411] border border-[#E5DFD3] dark:border-[#2C2923] rounded-lg px-3 py-2 text-sm text-center text-[#1D1C1A] dark:text-[#EADECC] focus:outline-none focus:border-[#8C6D58] dark:focus:border-[#A69F90]"
        />
        {lastChapter ? (
          <span className="text-sm text-[#8A8478]">of {lastChapter}</span>
        ) : null}
        <button
          type="submit"
          className="px-4 py-2 rounded-lg bg-[#1D1C1A] dark:bg-[#EADECC] text-[#F7F4EF] dark:text-[#0F0E0C] text-sm font-medium hover:bg-[#2B2A27] dark:hover:bg-[#FCFAF7] transition-all focus:outline-none shadow-sm"
        >
          Continue
        </button>
      </form>

      {message && (
        <p id="reading-chapter-msg" role="alert" className="mt-2 text-xs text-[#B8574B] dark:text-[#ECA59E]">
          {message}
        </p>
      )}

      <div className="my-3 text-xs text-[#8A8478]">— or —</div>

      <button
        type="button"
        onClick={() => onChoose({ mode: "finished" })}
        className="px-4 py-2 rounded-lg border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] hover:bg-[#F2ECE0] dark:hover:bg-[#1D1C19] text-sm text-[#1D1C1A] dark:text-[#EADECC] transition-all focus:outline-none shadow-sm"
      >
        I&apos;ve finished the book
      </button>
    </div>
  );
}
