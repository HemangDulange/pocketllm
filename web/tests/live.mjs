// Tests the published browser demo in Chrome, as a visitor would use it.
// Usage: node web/tests/live.mjs https://hemangdulange.github.io/pocketllm/
import assert from "node:assert/strict";
import { chromium } from "playwright-core";

const url = process.argv[2];
const server = process.env.HTTPS_PROXY;
const browser = await chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", args: ["--no-sandbox"], proxy: server ? { server } : undefined });
const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
await context.addInitScript(() => {
  window.received = [];
  const Original = window.Worker;
  window.Worker = class extends Original {
    constructor(...a) {
      super(...a);
      this.addEventListener("message", (e) => window.received.push(e.data));
    }
  };
});
const page = await context.newPage();
const errors = [];
const hosts = new Set();
let pieces = 0;
page.on("pageerror", (e) => errors.push(String(e)));
context.on("request", (r) => {
  if (r.url().startsWith("http")) hosts.add(new URL(r.url()).host);
  if (r.url().endsWith(".bin")) pieces++;
});

try {
  await page.goto(url);
  const button = page.getByRole("button", { name: /Download the model/ });
  await button.waitFor();
  assert.equal(pieces, 0);
  await button.click();
  await page.getByRole("meter").waitFor({ timeout: 240000 });
  console.log("ok the model downloads and starts");

  await page.getByText("Settings").click();
  await page.getByLabel(/Temperature/).fill("0");
  await page.getByLabel(/Longest reply/).fill("60");
  await page.getByLabel("Your message").fill("What is the capital of France?");
  await page.keyboard.press("Enter");
  await page.getByRole("button", { name: "Stop" }).waitFor();
  await page.getByRole("button", { name: "Ask", exact: true }).waitFor({ timeout: 240000 });
  const reply = await page.evaluate(() => window.received.filter((m) => m.kind === "chunk").map((m) => JSON.parse(m.json).choices[0]?.delta?.content ?? "").join(""));
  assert.match(reply, /Paris/);
  console.log(`ok reply: ${reply}`);
  await page.waitForTimeout(4500);
  const status = await page.evaluate(() => JSON.parse(window.received.filter((m) => m.kind === "status").at(-1).json));
  assert.ok(status.memory.current <= 256e6);
  console.log(`ok memory: ${(status.memory.current / 1e6).toFixed(1)} MB`);
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/live.png` });

  pieces = 0;
  await page.reload();
  await page.getByRole("meter").waitFor({ timeout: 60000 });
  assert.equal(pieces, 0);
  console.log("ok second visit uses the saved model");
  assert.deepEqual([...hosts], [new URL(url).host]);
  console.log("ok nothing is requested from any other host");
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
