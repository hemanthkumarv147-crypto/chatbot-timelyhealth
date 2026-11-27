const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const script = fs.readFileSync(path.join(__dirname, "../frontend/js/client.js"), "utf8");

function clientFor(response, schedule = setTimeout) {
  const window = { setTimeout: schedule, clearTimeout };
  vm.runInNewContext(script, {
    window, TextDecoder, AbortController,
    fetch: typeof response === "function" ? response : async () => response,
  });
  return window.THChat.client;
}

const config = { apiBaseUrl: "", chatEndpoint: "/chat", requestTimeoutMs: 1000 };
const stream = (content) => new Response(content, {
  headers: { "Content-Type": "text/event-stream" },
});

test("rejects an SSE response that has tokens and no terminal event", async () => {
  const client = clientFor(stream('data: {"type":"token","text":"partial"}\n\n'));
  await assert.rejects(client.chat(config, {}), /ended early/);
});

test("keeps an SSE application error visible", async () => {
  const client = clientFor(stream('data: {"type":"error","message":"Model unavailable"}\n\n'));
  await assert.rejects(client.chat(config, {}), /Model unavailable/);
});

test("returns the terminal SSE answer and session", async () => {
  const client = clientFor(stream('data: {"type":"done","answer":"Complete","session_id":"fresh"}\n\n'));
  const result = await client.chat(config, {});
  assert.equal(result.answer, "Complete");
  assert.equal(result.session_id, "fresh");
});

test("reset aborts a hanging request with the shorter deadline", async () => {
  let deadline;
  const client = clientFor(
    (_url, { signal }) => new Promise((_resolve, reject) => {
      signal.addEventListener("abort", () => reject(signal.reason), { once: true });
    }),
    (callback, delay) => {
      deadline = delay;
      return setTimeout(callback, 0);
    },
  );
  await assert.rejects(client.reset({
    ...config, resetEndpoint: "/reset", requestTimeoutMs: 90_000,
  }, "existing"), { name: "AbortError" });
  assert.equal(deadline, 15_000);
});

test("keeps a JSON HTTP error detail visible", async () => {
  const client = clientFor(Response.json({ detail: "Request body too large." }, { status: 413 }));
  await assert.rejects(client.chat(config, {}), /Request body too large/);
});
