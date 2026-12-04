/**
 * Centralized API client communication functions for LoreForge Studio.
 */

// Retrieve backend URL from environment config (defaulting to localhost FastAPI port)
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const OFFLINE_MESSAGE =
  "Could not connect to the LoreForge database server. Please ensure the API is running.";

/**
 * Submits a question to the RAG backend.
 *
 * @param {string} question - The query string.
 * @param {number} topK - Number of passages given to the model.
 * @param {number|null} maxChapter - Spoiler-free limit (chapters 1..maxChapter); null = whole book.
 * @returns {Promise<Object>} {answer, sources, degraded, limited_to}
 */
export async function askQuestion(question, topK = 8, maxChapter = null) {
  const body = { question, top_k: topK };
  if (maxChapter !== null && maxChapter !== undefined) body.max_chapter = maxChapter;

  try {
    const response = await fetch(`${API_URL}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => null);
      if (response.status === 422) {
        throw new Error(
          errorData?.detail?.[0]?.msg || "Input validation failed. Please check your query."
        );
      }
      if (response.status === 503 && typeof errorData?.detail === "string") {
        throw new Error(errorData.detail);
      }
      throw new Error(`Server returned HTTP ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error("API request failed:", error);
    throw new Error(error.message === "Failed to fetch" ? OFFLINE_MESSAGE : error.message);
  }
}

/**
 * Fetches the book title and last indexed chapter.
 *
 * @returns {Promise<{title: string, last_chapter: number}>}
 */
export async function getBook() {
  const response = await fetch(`${API_URL}/book`);
  if (!response.ok) throw new Error(`Server returned HTTP ${response.status}`);
  return await response.json();
}
