import { describe, expect, test } from "vitest";
import {
  STORAGE_KEY,
  loadPosition,
  maxChapterFor,
  parseChapter,
  savePosition,
} from "./readingPosition";

function fakeStorage(initial) {
  const data = initial === undefined ? {} : { [STORAGE_KEY]: initial };
  return {
    getItem: (k) => (k in data ? data[k] : null),
    setItem: (k, v) => {
      data[k] = String(v);
    },
  };
}

function throwingStorage() {
  const boom = () => {
    throw new Error("SecurityError");
  };
  return { getItem: boom, setItem: boom };
}

describe("parseChapter", () => {
  test("accepts 1..last", () => {
    expect(parseChapter("412", 2237)).toEqual({ ok: true, chapter: 412 });
    expect(parseChapter(" 1 ", 2237)).toEqual({ ok: true, chapter: 1 });
    expect(parseChapter("2237", 2237)).toEqual({ ok: true, chapter: 2237 });
  });

  test.each(["", "abc", "0", "-3", "4.5", "2238", "12abc"])("rejects %j", (t) => {
    const r = parseChapter(t, 2237);
    expect(r.ok).toBe(false);
    expect(r.message).toBe("Enter a chapter number from 1 to 2237.");
  });

  test("without a known last chapter only checks >= 1", () => {
    expect(parseChapter("9999", null)).toEqual({ ok: true, chapter: 9999 });
    expect(parseChapter("0", null).message).toBe("Enter a chapter number of 1 or more.");
  });
});

describe("storage", () => {
  test("missing returns null", () => expect(loadPosition(fakeStorage())).toBeNull());
  test("junk JSON returns null", () => expect(loadPosition(fakeStorage("{oops"))).toBeNull());
  test("wrong shape returns null", () =>
    expect(loadPosition(fakeStorage('{"mode":"chapter","chapter":0}'))).toBeNull());
  test("throwing storage returns null", () => expect(loadPosition(throwingStorage())).toBeNull());

  test("save/load round trip", () => {
    const s = fakeStorage();
    expect(savePosition({ mode: "chapter", chapter: 412 }, s)).toBe(true);
    expect(loadPosition(s)).toEqual({ mode: "chapter", chapter: 412 });
    savePosition({ mode: "finished" }, s);
    expect(loadPosition(s)).toEqual({ mode: "finished" });
  });

  test("save returns false when storage throws", () =>
    expect(savePosition({ mode: "finished" }, throwingStorage())).toBe(false));
});

test("maxChapterFor", () => {
  expect(maxChapterFor({ mode: "chapter", chapter: 9 })).toBe(9);
  expect(maxChapterFor({ mode: "finished" })).toBeNull();
  expect(maxChapterFor(null)).toBeNull();
});

test("huge digit strings are rejected even when the last chapter is unknown", () => {
  expect(parseChapter("9".repeat(400), null).ok).toBe(false);
  expect(parseChapter("9007199254740993", null).ok).toBe(false);
});
