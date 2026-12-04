import React, { useState, useEffect, useRef } from "react";
import { Send, AlertTriangle } from "lucide-react";
import MessageBubble from "./MessageBubble";
import LoadingIndicator from "./LoadingIndicator";
import WelcomeScreen from "./WelcomeScreen";

export default function ChatWindow({
  messages,
  isLoading,
  error,
  onSubmit,
  position,
  lastChapter,
  onChoosePosition,
}) {
  const [inputText, setInputText] = useState("");
  const messagesEndRef = useRef(null);

  // Auto-scroll to bottom of chat when messages list or loading state changes
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!inputText.trim() || isLoading) return;
    
    onSubmit(inputText.trim());
    setInputText("");
  };

  return (
    <div className="flex flex-col h-[calc(100vh-140px)] border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] rounded-xl overflow-hidden shadow-sm">
      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-6">
        {messages.length === 0 ? (
          <WelcomeScreen
            onSelectExample={onSubmit}
            position={position}
            lastChapter={lastChapter}
            onChoosePosition={onChoosePosition}
          />
        ) : (
          messages.map((msg, idx) => (
            <MessageBubble key={idx} message={msg} />
          ))
        )}

        {/* Loading indicators */}
        {isLoading && <LoadingIndicator />}

        {/* Error Alert Display */}
        {error && (
          <div className="flex gap-3 p-4 rounded-lg border border-[#E5C7C2] dark:border-[#5C2B24] bg-[#FDF3F2] dark:bg-[#2D1D1B] text-[#8C342A] dark:text-[#ECA59E] text-xs leading-normal">
            <AlertTriangle className="w-5 h-5 flex-shrink-0 text-[#B8574B] dark:text-[#ECA59E]" />
            <div>
              <p className="font-semibold mb-0.5">Execution Interrupted</p>
              <p className="text-[#6E6B64] dark:text-[#A69F90]">{error}</p>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input Form Bar (Rendered only when messages are active) */}
      {messages.length > 0 && (
        <form
          onSubmit={handleSubmit}
          className="p-4 border-t border-[#E5DFD3] dark:border-[#2C2923] bg-[#F7F4EF]/40 dark:bg-[#1D1C19]/40 flex gap-3 items-center"
        >
          <input
            type="text"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            disabled={isLoading}
            placeholder="Ask a question about Reverend Insanity..."
            className="flex-1 bg-white dark:bg-[#151411] border border-[#E5DFD3] dark:border-[#2C2923] rounded-lg px-4 py-3 text-sm text-[#1D1C1A] dark:text-[#EADECC] placeholder-[#8A8478] focus:outline-none focus:border-[#8C6D58] dark:focus:border-[#A69F90] focus:ring-0 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
          />
          <button
            type="submit"
            disabled={!inputText.trim() || isLoading}
            className="flex-shrink-0 w-11 h-11 rounded-lg bg-[#1D1C1A] dark:bg-[#EADECC] hover:bg-[#2B2A27] dark:hover:bg-[#FCFAF7] flex items-center justify-center text-[#F7F4EF] dark:text-[#0F0E0C] transition-all disabled:opacity-30 disabled:cursor-not-allowed focus:outline-none shadow-sm"
          >
            <Send className="w-4 h-4" />
          </button>
        </form>
      )}
    </div>
  );
}
