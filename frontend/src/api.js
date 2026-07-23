/**
 * Centralized API client communication functions for LoreForge Studio.
 */

// Retrieve backend URL from environment config (defaulting to localhost FastAPI port)
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

/**
 * Submits a question request to the RAG backend API server.
 * 
 * @param {string} question - The query string.
 * @param {number} topK - Number of retrieved chunks to return.
 * @returns {Promise<Object>} The response JSON containing answer and sources lists.
 */
export async function askQuestion(question, topK = 5) {
  try {
    const response = await fetch(`${API_URL}/ask`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question,
        top_k: topK,
      }),
    });

    if (!response.ok) {
      if (response.status === 422) {
        const errorData = await response.json();
        throw new Error(
          errorData?.detail?.[0]?.msg || "Input validation failed. Please check your query."
        );
      }
      throw new Error(`Server returned HTTP ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error("API request failed:", error);
    // Provide a neat user-facing error message
    throw new Error(
      error.message === "Failed to fetch"
        ? "Could not connect to the LoreForge database server. Please ensure the API is running."
        : error.message
    );
  }
}
