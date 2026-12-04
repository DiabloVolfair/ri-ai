import React, { useEffect, useState } from "react";
import { Book, GitMerge, RotateCcw } from "lucide-react";
import ChatWindow from "./components/ChatWindow";
import ThemeToggle from "./components/ThemeToggle";
import ReadingPositionBadge from "./components/ReadingPositionBadge";
import { askQuestion, getBook } from "./api";
import { loadPosition, maxChapterFor, savePosition } from "./readingPosition";

export default function App() {
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  // Spoiler-free mode: where the reader is (null = not chosen yet -> ask before any question)
  const [position, setPosition] = useState(() => loadPosition());
  const [book, setBook] = useState({ title: "Reverend Insanity", last_chapter: null });

  useEffect(() => {
    getBook().then(setBook).catch(() => {});
  }, []);

  const handleChoosePosition = (pos) => {
    savePosition(pos); // if the browser refuses, the choice still lasts this session
    setPosition(pos);
  };

  // Triggers API RAG question call
  const handleSendMessage = async (text) => {
    // 1. Add user query to conversation history
    const userMessage = { role: "user", content: text };
    setMessages((prev) => [...prev, userMessage]);
    setIsLoading(true);
    setError(null);

    try {
      // 2. Query FastAPI ask endpoint
      const responseData = await askQuestion(text, 8, maxChapterFor(position));
      
      // 3. Append assistant response
      const assistantMessage = {
        role: "assistant",
        content: responseData.answer,
        sources: responseData.sources || [],
        limitedTo: responseData.limited_to ?? null,
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      console.error(err);
      setError(err.message || "An unexpected error occurred. Please try again.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleResetChat = () => {
    setMessages([]);
    setError(null);
    setIsLoading(false);
  };

  return (
    <div className="min-h-screen bg-[#F7F4EF] dark:bg-[#0F0E0C] flex flex-col justify-between overflow-hidden text-[#1D1C1A] dark:text-[#EADECC]">
      {/* Header Navigation Bar */}
      <header className="border-b border-[#E5DFD3] dark:border-[#2C2923] bg-[#F7F4EF]/95 dark:bg-[#0F0E0C]/95 sticky top-0 z-50">
        <div className="max-w-6xl mx-auto px-4 h-16 flex items-center justify-between">
          {/* Logo & Product Brand */}
          <div className="flex items-center gap-2">
            <div className="w-9 h-9 rounded-lg bg-[#1D1C1A] dark:bg-[#EADECC] flex items-center justify-center text-[#F7F4EF] dark:text-[#0F0E0C] font-bold shadow-sm">
              LF
            </div>
            <div>
              <span className="font-extrabold text-sm tracking-tight text-[#1D1C1A] dark:text-[#EADECC] block">
                LoreForge
              </span>
              <span className="text-[9px] text-[#8A8478] dark:text-[#8A8478] font-bold tracking-widest block leading-none">
                STUDIO
              </span>
            </div>
          </div>

          {/* Current Book Badge Card & Controls */}
          <div className="flex items-center gap-3">
            <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-lg border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] shadow-sm">
              <Book className="w-3.5 h-3.5 text-[#8C6D58]" />
              <span className="text-xs text-[#6E6B64] dark:text-[#A69F90] font-medium">
                Book: <span className="text-[#1D1C1A] dark:text-[#EADECC] font-semibold">Reverend Insanity</span>
              </span>
            </div>
            
            <ReadingPositionBadge
              position={position}
              lastChapter={book.last_chapter}
              onChange={handleChoosePosition}
            />

            {messages.length > 0 && (
              <button
                onClick={handleResetChat}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#E5DFD3] dark:border-[#2C2923] hover:border-[#D7CFC0] dark:hover:border-[#3D3A32] bg-[#FCFAF7] dark:bg-[#151411] hover:bg-[#F2ECE0] dark:hover:bg-[#1D1C19] text-xs text-[#6E6B64] dark:text-[#A69F90] hover:text-[#1D1C1A] dark:hover:text-[#EADECC] transition-all focus:outline-none shadow-sm"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
            )}

            <ThemeToggle />
          </div>
        </div>
      </header>

      {/* Main Workspace Container - Chat Input always visible */}
      <main className="flex-1 max-w-4xl w-full mx-auto px-4 py-6 flex flex-col justify-center">
        <ChatWindow
          messages={messages}
          isLoading={isLoading}
          error={error}
          onSubmit={handleSendMessage}
          position={position}
          lastChapter={book.last_chapter}
          onChoosePosition={handleChoosePosition}
        />
      </main>

      {/* Footer Info Area */}
      <footer className="border-t border-[#E5DFD3]/60 dark:border-[#2C2923]/60 py-6 text-center text-xs text-[#8A8478] dark:text-[#8A8478] bg-[#F2ECE0]/20 dark:bg-[#151411]/20">
        <div className="max-w-6xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-3">
          <p className="flex items-center gap-1.5">
            <GitMerge className="w-3.5 h-3.5 text-[#8C6D58]" />
            LoreForge — A semantic knowledge engine for books.
          </p>
          <p>© {new Date().getFullYear()} LoreForge Studio. All rights reserved.</p>
        </div>
      </footer>
    </div>
  );
}
