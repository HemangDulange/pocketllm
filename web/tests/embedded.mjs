// Tests the page that the pocketllm program serves, in a real browser.
// Usage: node web/tests/embedded.mjs build-release/pocketllm models/135M-q4.pllm
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { chromium } from "playwright-core";

const [program, model] = process.argv.slice(2);
const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(program, ["serve", "--port", String(port), model], { stdio: ["ignore", "pipe", "inherit"] });
await new Promise((ok) => server.stdout.on("data", (d) => String(d).includes("ready") && ok()));
const browser = await chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", args: ["--no-sandbox"] });
const url = `http://127.0.0.1:${port}/`;

async function test(name, options, body) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, ...options });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  await page.goto(url);
  await page.getByRole("meter").waitFor();
  await body(page);
  assert.deepEqual(errors, [], name);
  await page.close();
  console.log("ok", name);
}

try {
  await test("chat with X-ray shows the numbers from the engine", {}, async (page) => {
    // Keep what the server sends, to compare it with what the page shows.
    await page.evaluate(() => {
      const original = window.fetch;
      window.fetch = async (...a) => {
        const r = await original(...a);
        if (String(a[0]).includes("chat")) r.clone().text().then((t) => (window.received = t));
        return r;
      };
    });
    await page.getByText("Settings").click();
    await page.getByLabel(/Temperature/).fill("0");
    await page.getByRole("button", { name: "What is the capital of France?" }).click();
    await page.locator(".facts").waitFor({ timeout: 60000 });
    const events = (await page.evaluate(() => window.received)).split("\n\n").filter((s) => s.startsWith("data: {")).map((s) => JSON.parse(s.slice(6)));
    const tokens = events.filter((e) => e.xray).map((e) => e.xray);
    const reply = page.locator("article.assistant p").first();
    assert.equal((await reply.textContent()).trim(), tokens.map((t) => t.text).join("").trim());
    const index = tokens.findIndex((t) => t.text.trim() === "Paris");
    assert.ok(index >= 0, "the reply names Paris");
    await page.locator("article.assistant .word").nth(index).click();
    const x = tokens[index];
    assert.equal(await page.locator(".specimen").textContent(), "Paris");
    assert.match(await page.locator(".xray header p").textContent(), new RegExp(`${x.ms.toFixed(1)} ms`));
    const shown = await page.locator(".candidates li").evaluateAll((l) => l.map((e) => [e.querySelector("span").textContent, parseFloat(e.querySelector("b").textContent)]));
    assert.equal(shown.length, 6);
    shown.forEach(([, p], i) => assert.ok(Math.abs(p / 100 - x.candidates[i].p) <= 0.0006, `candidate ${i}`));
    assert.equal(await page.locator(".layers button").count(), x.layers.length);
    const bars = await page.locator(".layers i").evaluateAll((l) => l.map((e) => parseFloat(e.style.width)));
    bars.forEach((w, i) => assert.ok(Math.abs(w - Math.max(2, x.layers[i].p * 100)) < 0.1, `layer ${i}`));

    // The most highlighted word in the question is the one with the largest weight.
    const prompt = events.find((e) => e.xray_prompt).xray_prompt;
    const painted = await page.locator("article .word:not(.chosen)").evaluateAll((l) => l.map((e) => [e.textContent, Number(e.style.getPropertyValue("--exposure"))]));
    const [strongest] = painted.reduce((a, b) => (b[1] > a[1] ? b : a));
    const all = prompt.concat(tokens.map((t) => t.text));
    const visible = new Map(x.attention.filter(([p]) => p > prompt.lastIndexOf("user") && !all[p].startsWith("<|") && !["ass", "istant", "\n"].includes(all[p])));
    const [best] = [...visible].reduce((a, b) => (b[1] > a[1] ? b : a));
    assert.equal(strongest.trim(), all[best].trim());

    await page.locator(".layers button").nth(20).click();
    await page.getByText("The highlights show layer 21 only.").waitFor();
    await page.getByRole("button", { name: "Show all layers" }).click();
    await reply.focus();
    await page.keyboard.press("ArrowRight");
    assert.equal(await page.locator(".specimen").textContent(), tokens[index + 1].text.trim() || "↵");
  });

  await test("a second question keeps the first reply readable", {}, async (page) => {
    for (const q of ["Name a colour.", "Name another one."]) {
      await page.getByLabel("Your message").fill(q);
      await page.keyboard.press("Enter");
      await page.getByRole("button", { name: "Ask", exact: true }).waitFor({ timeout: 60000 });
      await page.locator(".facts").nth(q === "Name a colour." ? 0 : 1).waitFor({ timeout: 60000 });
    }
    const replies = await page.locator("article.assistant p:first-of-type").allTextContents();
    for (const r of replies) assert.ok(!/istant|<\|/.test(r), r);
    assert.match(await page.locator(".facts").nth(1).textContent(), /tokens reused/);
    await page.getByRole("button", { name: "New chat" }).click();
    await page.getByText("then look inside it").waitFor();
  });

  await test("stop, errors and plain mode", {}, async (page) => {
    await page.getByLabel("X-ray").uncheck();
    await page.getByLabel("Your message").fill("Write a very long story about the sea.");
    await page.getByRole("button", { name: "Ask", exact: true }).click();
    await page.waitForFunction(() => (document.querySelector("article.assistant p")?.textContent ?? "").length > 10);
    await page.getByRole("button", { name: "Stop" }).click();
    await page.getByRole("button", { name: "Ask", exact: true }).waitFor();
    assert.equal(await page.locator(".xray").count(), 0);
    await page.getByRole("button", { name: "New chat" }).click();
    await page.getByLabel("Your message").fill("word ".repeat(3000));
    await page.keyboard.press("Enter");
    await page.getByRole("alert").waitFor();
    assert.match(await page.getByRole("alert").textContent(), /too long/);
    assert.ok((await page.getByLabel("Your message").inputValue()).startsWith("word word"), "the question is given back");
  }).catch((e) => {
    // The refused request itself is reported by the browser as a console error; nothing else may be.
    if (!/status of 400/.test(String(e.message)) || e.actual?.length !== 1) throw e;
    console.log("ok stop, errors and plain mode");
  });

  for (const colorScheme of ["light", "dark"])
    await test(`phone layout, ${colorScheme}`, { viewport: { width: 360, height: 740 }, colorScheme }, async (page) => {
      await page.getByRole("button", { name: "Explain rain" }).click();
      await page.locator(".specimen").waitFor({ timeout: 60000 });
      assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), colorScheme);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "nothing sticks out");
      for (const name of ["Stop", "Dark", "Light"]) {
        const b = page.getByRole("button", { name, exact: true });
        if (await b.count()) assert.ok((await b.boundingBox()).x + (await b.boundingBox()).width <= 360, name);
      }
      await page.getByRole("button", { name: "Stop" }).click();
    });
} finally {
  await browser.close();
  server.kill("SIGINT");
}
