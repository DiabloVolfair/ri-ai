import { afterEach, expect, test, vi } from "vitest";
import { askQuestion, getBook } from "./api";

function mockFetch(body) {
  const fn = vi.fn(async () => ({ ok: true, status: 200, json: async () => body }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

test("askQuestion sends max_chapter when limited", async () => {
  const f = mockFetch({ answer: "a", sources: [] });
  await askQuestion("q", 8, 412);
  expect(JSON.parse(f.mock.calls[0][1].body)).toEqual({ question: "q", top_k: 8, max_chapter: 412 });
});

test("askQuestion omits max_chapter for the whole book", async () => {
  const f = mockFetch({ answer: "a", sources: [] });
  await askQuestion("q");
  expect(JSON.parse(f.mock.calls[0][1].body)).toEqual({ question: "q", top_k: 8 });
});

test("busy 503 shows the server's message", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: false, status: 503, json: async () => ({ detail: "LoreForge is busy right now. Please try again in a minute." }),
  })));
  await expect(askQuestion("q")).rejects.toThrow("LoreForge is busy right now");
});

test("getBook returns title and last chapter", async () => {
  mockFetch({ title: "Reverend Insanity", last_chapter: 2237 });
  expect(await getBook()).toEqual({ title: "Reverend Insanity", last_chapter: 2237 });
});
