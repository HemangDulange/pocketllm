// Tests the browser demo (web/dist) in Chrome, against the portable native build.
// Usage: node web/tests/demo.mjs build-release/pocketllm models/135M-q4.pllm
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const [program, model] = process.argv.slice(2);
const dist = fileURLToPath(new URL("../dist/", import.meta.url));
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".json": "application/json", ".woff2": "font/woff2" };
let requests = [];
let broken = false;
const host = http.createServer((q, r) => {
  const name = new URL(q.url, "http://x").pathname.replace(/^\/pocketllm\//, "") || "index.html";
  requests.push(name);
  const file = path.join(dist, name);
  if (!q.url.startsWith("/pocketllm/") || !file.startsWith(dist) || !fs.existsSync(file)) return r.writeHead(404).end();
  if (broken && name.includes(".04.")) return r.writeHead(500).end();
  r.writeHead(200, { "Content-Type": types[path.extname(file)] ?? "application/octet-stream" });
  fs.createReadStream(file).pipe(r);
});
await new Promise((ok) => host.listen(0, "127.0.0.1", ok));
const url = `http://127.0.0.1:${host.address().port}/pocketllm/`;

// The same model in the native program with portable kernels.
const port = 20000 + Math.floor(Math.random() * 20000);
const native = spawn(program, ["serve", "--port", String(port), model], { stdio: ["ignore", "pipe", "ignore"], env: { ...process.env, POCKETLLM_KERNELS: "portable" } });
await new Promise((ok) => native.stdout.on("data", (d) => String(d).includes("ready") && ok()));
const status = await (await fetch(`http://127.0.0.1:${port}/api/status`)).json();
assert.equal(status.kernels, "portable");
async function nativeReply(request) {
  const r = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) });
  return (await r.text()).split("\n\n").filter((s) => s.startsWith("data: {")).map((s) => JSON.parse(s.slice(6)));
}

const browser = await chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", args: ["--no-sandbox"] });
const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
// Keep the raw messages between page and worker, to compare them with the native program.
await context.addInitScript(() => {
  window.sent = [];
  window.received = [];
  const Original = window.Worker;
  window.Worker = class extends Original {
    constructor(...a) {
      super(...a);
      this.addEventListener("message", (e) => window.received.push(e.data));
    }
    postMessage(m) {
      window.sent.push(m);
      super.postMessage(m);
    }
  };
});
const errors = [];
const page = await context.newPage();
page.on("pageerror", (e) => errors.push(String(e)));

const pieces = () => requests.filter((n) => n.endsWith(".bin")).length;
async function ask(question) {
  await page.evaluate(() => (window.received.length = window.sent.length = 0));
  await page.getByLabel("Your message").fill(question);
  await page.keyboard.press("Enter");
  await page.getByRole("button", { name: "Stop" }).waitFor();
  await page.getByRole("button", { name: "Ask", exact: true }).waitFor({ timeout: 240000 });
  return page.evaluate(() => ({
    request: JSON.parse(window.sent.find((m) => m.kind === "chat").request),
    chunks: window.received.filter((m) => m.kind === "chunk").map((m) => JSON.parse(m.json)),
  }));
}
const text = (chunks) => chunks.map((c) => c.choices[0]?.delta?.content ?? "").join("");
async function memory() {
  const s = JSON.parse(await page.evaluate(() => window.received.filter((m) => m.kind === "status").at(-1)?.json));
  return s.memory.current;
}

try {
  await page.goto(url);
  const button = page.getByRole("button", { name: /Download the model \(94 MB\)/ });
  await button.waitFor();
  await page.waitForTimeout(500);
  assert.equal(pieces(), 0, "nothing is downloaded before the visitor agrees");
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/demo-gate.png` });
  broken = true;
  await button.click();
  await page.getByRole("alert").waitFor({ timeout: 60000 });
  assert.match(await page.getByRole("alert").textContent(), /status 500/);
  broken = false;
  requests = [];
  await page.getByRole("button", { name: "Try again" }).click();
  await page.getByRole("progressbar").waitFor();
  await page.getByRole("meter").waitFor({ timeout: 60000 });
  assert.equal(pieces(), 6, "finished pieces are kept after a failed download");
  console.log("ok download asks first, shows progress and survives an error");

  await page.getByText("Settings").click();
  await page.getByLabel(/Temperature/).fill("0");
  await page.getByLabel(/Longest reply/).fill("60");
  for (const question of ["What is the capital of France?", "Write a Python function that adds two numbers.", "日本の首都はどこですか? 😀"]) {
    const { request, chunks } = await ask(question);
    const expected = await nativeReply(request);
    assert.ok(text(chunks).length > 10);
    assert.equal(text(chunks), text(expected), question);
    // Not only the words: every number of the X-ray must be the same.
    const strip = (list) => list.filter((c) => c.xray).map(({ xray: { ms: _, ...rest } }) => rest);
    assert.ok(strip(chunks).length > 5);
    strip(chunks).forEach((x, i) => assert.equal(JSON.stringify(x), JSON.stringify(strip(expected)[i]), `X-ray of token ${i}`));
    if (question.includes("France")) {
      const i = chunks.findIndex((c) => c.xray?.text.trim() === "Paris");
      await page.locator("article.assistant .word").nth(i).click();
      assert.equal(await page.locator(".specimen").textContent(), "Paris");
      assert.equal(await page.locator(".layers button").count(), 30);
      if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/demo-chat.png` });
    }
  }
  console.log("ok greedy replies and all X-ray numbers equal the portable native build");

  await page.getByLabel(/Longest reply/).fill("500");
  await page.getByLabel("Your message").fill("Write a long story about a lighthouse.");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => window.received.filter((m) => m.kind === "chunk").length > 5);
  await page.getByRole("button", { name: "Stop" }).click();
  await page.getByRole("button", { name: "Ask", exact: true }).waitFor({ timeout: 5000 });
  console.log("ok stop");

  // Fill the whole context and look at the memory.
  await page.getByRole("button", { name: "New chat" }).click();
  const long = fs.readFileSync(fileURLToPath(new URL("../../tests/data/wikitext2-test.txt", import.meta.url)), "utf8").slice(3000, 10700);
  await page.getByLabel(/Longest reply/).fill("300");
  await page.getByLabel(/Temperature/).fill("1.5");
  const full = await ask(long);
  const used = full.chunks.filter((c) => c.xray).at(-1).xray.position;
  await page.waitForTimeout(4500);
  const bytes = await memory();
  assert.ok(used > 1800, `only ${used} tokens in the context`);
  assert.ok(bytes <= 256e6, `${bytes} bytes`);
  console.log(`ok memory: ${(bytes / 1e6).toFixed(1)} MB of WebAssembly memory with ${used} of 2048 tokens, limit 256 MB`);

  // A second visit must not download the model again, and starts without asking.
  requests = [];
  await page.reload();
  await page.getByRole("meter").waitFor({ timeout: 60000 });
  assert.equal(pieces(), 0);
  console.log("ok second visit uses the saved model");

  // A damaged piece in the cache is noticed and fetched again.
  await page.evaluate(async () => {
    const cache = await caches.open("pocketllm-model");
    const key = (await cache.keys()).find((k) => k.url.includes(".07."));
    await cache.put(key, new Response(new Uint8Array(10_000_000)));
  });
  requests = [];
  await page.reload();
  await page.getByRole("meter").waitFor({ timeout: 60000 });
  assert.equal(pieces(), 1);
  console.log("ok damaged piece is replaced");
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
  native.kill("SIGINT");
  host.close();
}
