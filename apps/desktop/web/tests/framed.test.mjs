// The page's message reader (`framed` in page.js): whole messages however the bytes are cut, and a
// large one without copying everything received again at each piece (that froze the page).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const page = readFileSync(new URL("../page.js", import.meta.url), "utf8");
const code = page.slice(page.indexOf("const framed"), page.indexOf('if ("WebTransport" in window)'));
const framed = new Function(`${code}; return framed;`)();

const message = (bytes) => {
  const out = new Uint8Array(4 + bytes.length);
  new DataView(out.buffer).setUint32(0, bytes.length);
  out.set(bytes, 4);
  return out;
};
const reader = (bytes, size) => {
  let at = 0;
  return {
    read: async () => {
      if (at >= bytes.length) return { done: true };
      const value = bytes.subarray(at, at + size);
      at += size;
      return { value, done: false };
    },
  };
};

test("messages arrive whole however they are cut", async () => {
  const sent = [0, 1, 5, 70000, 3, 200000].map((n, k) => Uint8Array.from({ length: n }, (_, i) => (i * 7 + k) & 255));
  const bytes = new Uint8Array(Buffer.concat(sent.map(message)));
  for (const size of [1, 3, 1000, 65536, 1000000]) {
    const stream = framed(reader(bytes, size));
    const got = [];
    for (const _ of sent) got.push(await stream.next());
    sent.forEach((m, k) => assert.deepEqual(Buffer.from(got[k]), Buffer.from(m), `pieces of ${size}, message ${k}`));
    await assert.rejects(stream.next(), /closed/);
  }
});

test("a large message is not copied again at each piece", async () => {
  const bytes = message(new Uint8Array(16 << 20));
  let copied = 0;
  const set = Uint8Array.prototype.set;
  Uint8Array.prototype.set = function (from, at) {
    copied += from.length;
    return set.call(this, from, at);
  };
  try {
    await framed(reader(bytes, 16384)).next();
  } finally {
    Uint8Array.prototype.set = set;
  }
  assert.ok(copied < 4 * bytes.length, `copied ${copied} bytes for a message of ${bytes.length}`);
});

test("a large message that is already here does not freeze the page for 100 ms", async () => {
  // Every piece is ready, so the page gets no turn until the message is whole: all of it is one wait
  const pieces = reader(message(new Uint8Array(8 << 20)), 16384);
  const start = performance.now();
  await framed(pieces).next();
  const waited = performance.now() - start;
  assert.ok(waited < 100, `the page waited ${waited.toFixed(0)} ms`);
});
