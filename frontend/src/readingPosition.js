/**
 * Where the reader is in the book (spoiler-free mode), remembered in this browser.
 *
 * Stored value: {"mode":"chapter","chapter":412} or {"mode":"finished"}.
 * Storage can throw (private windows, blocked site data): every access is guarded and the
 * app simply asks again.
 */

export const STORAGE_KEY = "loreforge.readingPosition";

function defaultStorage() {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

function isValid(pos) {
  if (!pos || typeof pos !== "object") return false;
  if (pos.mode === "finished") return true;
  return pos.mode === "chapter" && Number.isInteger(pos.chapter) && pos.chapter >= 1;
}

/** The saved position, or null when missing, invalid or unreadable. */
export function loadPosition(storage = defaultStorage()) {
  try {
    const raw = storage?.getItem(STORAGE_KEY);
    if (!raw) return null;
    const pos = JSON.parse(raw);
    if (!isValid(pos)) return null;
    return pos.mode === "finished" ? { mode: "finished" } : { mode: "chapter", chapter: pos.chapter };
  } catch {
    return null;
  }
}

/** Saves the position; false when the browser refuses (the choice then lasts this session). */
export function savePosition(pos, storage = defaultStorage()) {
  try {
    if (!storage) return false;
    storage.setItem(STORAGE_KEY, JSON.stringify(pos));
    return true;
  } catch {
    return false;
  }
}

/** Validates typed chapter text against 1..lastChapter (lastChapter may be unknown: null). */
export function parseChapter(text, lastChapter) {
  const message = lastChapter
    ? `Enter a chapter number from 1 to ${lastChapter}.`
    : "Enter a chapter number of 1 or more.";
  const trimmed = String(text ?? "").trim();
  if (!/^\d+$/.test(trimmed)) return { ok: false, message };
  const chapter = Number(trimmed);
  if (!Number.isSafeInteger(chapter) || chapter < 1 || (lastChapter && chapter > lastChapter)) {
    return { ok: false, message };
  }
  return { ok: true, chapter };
}

/** The max_chapter to send with a question, or null for the whole book. */
export function maxChapterFor(pos) {
  return pos?.mode === "chapter" ? pos.chapter : null;
}
