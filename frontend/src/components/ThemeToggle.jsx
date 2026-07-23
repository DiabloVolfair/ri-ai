import React, { useEffect, useState } from "react";
import { Sun, Moon } from "lucide-react";

export default function ThemeToggle() {
  const [isDark, setIsDark] = useState(false);

  useEffect(() => {
    // Check initial preference from local storage or system preferences
    const savedTheme = localStorage.getItem("theme");
    const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    
    if (savedTheme === "dark" || (!savedTheme && prefersDark)) {
      document.documentElement.classList.add("dark");
      setIsDark(true);
    } else {
      document.documentElement.classList.remove("dark");
      setIsDark(false);
    }
  }, []);

  const toggleTheme = () => {
    if (document.documentElement.classList.contains("dark")) {
      document.documentElement.classList.remove("dark");
      localStorage.setItem("theme", "light");
      setIsDark(false);
    } else {
      document.documentElement.classList.add("dark");
      localStorage.setItem("theme", "dark");
      setIsDark(true);
    }
  };

  return (
    <button
      onClick={toggleTheme}
      aria-label="Toggle Theme"
      className="p-2 rounded-lg border border-[#E5DFD3] dark:border-[#2C2923] bg-[#FCFAF7] dark:bg-[#151411] hover:bg-[#F2ECE0] dark:hover:bg-[#1D1C19] text-[#6E6B64] dark:text-[#A69F90] transition-all duration-200 shadow-sm focus:outline-none"
    >
      {isDark ? (
        <Sun className="w-4 h-4 text-[#D97706]" />
      ) : (
        <Moon className="w-4 h-4 text-[#8C6D58]" />
      )}
    </button>
  );
}
