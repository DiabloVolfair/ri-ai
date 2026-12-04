import React, { useState } from "react";
import { Sparkles, MessageSquare, Compass, Send } from "lucide-react";
import ReadingPositionStep from "./ReadingPositionStep";

export default function WelcomeScreen({ onSelectExample, position, lastChapter, onChoosePosition }) {
  const [inputText, setInputText] = useState("");

  const exampleQuestions = [
    {
      text: "What is the Spring Autumn Cicada?",
      desc: "Retrieve lore and details about this legendary Time Path Gu.",
    },
    {
      text: "Who created the Spring Autumn Cicada?",
      desc: "Find the history and creator of this Gu in the record.",
    },
    {
      text: "Who is Fang Yuan?",
      desc: "Explore core context regarding the story's main protagonist.",
    },
  ];

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!inputText.trim()) return;
    onSelectExample(inputText.trim());
    setInputText("");
  };

  return (
    <div className="flex flex-col items-center justify-center max-w-2xl mx-auto py-8 px-4 text-center">
      {/* Sparkle Badge */}
      <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] text-[#8C6D58] dark:text-[#A69F90] text-xs font-semibold mb-6 shadow-sm">
        <Sparkles className="w-3.5 h-3.5 text-[#8C6D58] dark:text-[#A69F90]" />
        Semantic RAG Engine Live
      </div>

      {/* Main Branding */}
      <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight text-[#1D1C1A] dark:text-[#EADECC] mb-3">
        LoreForge <span className="text-[#8C6D58] dark:text-[#A69F90]">Studio</span>
      </h1>
      <p className="text-lg sm:text-xl text-[#6E6B64] dark:text-[#A69F90] font-serif italic max-w-md mb-2">
        Transform stories into searchable knowledge.
      </p>
      <p className="text-sm text-[#8A8478] dark:text-[#8A8478] max-w-sm mb-8">
        LoreForge — A semantic knowledge engine for books.
      </p>

      {/* Spoiler-free mode: no question box or examples until the reader says where they are */}
      {!position ? (
        <ReadingPositionStep lastChapter={lastChapter} onChoose={onChoosePosition} />
      ) : (
        <>
          {/* Question Input Field (First interactive element under tagline) */}
          <form
            onSubmit={handleSubmit}
            className="w-full max-w-xl mb-12 flex gap-3 items-center"
          >
            <input
              type="text"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder="Ask a question about Reverend Insanity..."
              className="flex-1 bg-white dark:bg-[#151411] border border-[#E5DFD3] dark:border-[#2C2923] rounded-lg px-4 py-3 text-sm text-[#1D1C1A] dark:text-[#EADECC] placeholder-[#8A8478] focus:outline-none focus:border-[#8C6D58] dark:focus:border-[#A69F90] focus:ring-0 transition-all shadow-sm"
            />
            <button
              type="submit"
              disabled={!inputText.trim()}
              className="flex-shrink-0 w-11 h-11 rounded-lg bg-[#1D1C1A] dark:bg-[#EADECC] hover:bg-[#2B2A27] dark:hover:bg-[#FCFAF7] flex items-center justify-center text-[#F7F4EF] dark:text-[#0F0E0C] transition-all disabled:opacity-30 focus:outline-none shadow-sm"
            >
              <Send className="w-4 h-4" />
            </button>
          </form>
    
          {/* Quick Suggestions Header */}
          <div className="w-full text-left mb-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#8A8478] flex items-center gap-2">
              <Compass className="w-4 h-4 text-[#8C6D58] dark:text-[#A69F90]" />
              Or select a sample query to get started
            </h3>
          </div>
    
          {/* Example Suggestion Cards (Below input) */}
          <div className="grid gap-4 w-full sm:grid-cols-3">
            {exampleQuestions.map((q, idx) => (
              <button
                key={idx}
                onClick={() => onSelectExample(q.text)}
                className="flex flex-col text-left p-4 rounded-xl border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] hover:bg-[#F2ECE0]/60 dark:hover:bg-[#1D1C19]/60 hover:border-[#D7CFC0] dark:hover:border-[#3D3A32] transition-all duration-200 group focus:outline-none focus:ring-1 focus:ring-[#8C6D58]/30 shadow-sm"
              >
                <div className="w-8 h-8 rounded-lg bg-[#E5DFD3]/40 dark:bg-[#2C2923]/40 flex items-center justify-center mb-3 group-hover:bg-[#E5DFD3]/80 dark:group-hover:bg-[#2C2923]/80 transition-all duration-200">
                  <MessageSquare className="w-4 h-4 text-[#8C6D58] dark:text-[#A69F90]" />
                </div>
                <h4 className="text-sm font-semibold text-[#1D1C1A] dark:text-[#EADECC] mb-1">
                  {q.text}
                </h4>
                <p className="text-xs text-[#6E6B64] dark:text-[#A69F90] leading-normal">
                  {q.desc}
                </p>
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
