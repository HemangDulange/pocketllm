// Speed of the browser version of the engine, run in Node. Needs tools/build_wasm.sh.
// Usage: node tools/bench_wasm.mjs models/135M-q4.pllm
import fs from "node:fs";
import create from "../web/src/wasm/pocketllm.mjs";

const bytes = fs.readFileSync(process.argv[2]);
const engine = await create();
const call = (name, types = [], values = []) => engine.ccall(name, "string", types, values);
const address = engine.ccall("pllm_reserve", "number", ["number"], [bytes.length]);
engine.HEAPU8.set(bytes, address);
call("pllm_load", ["string", "number", "number"], ["model", 2048, 256]);
for (const xray of [false, true]) {
  const speeds = [];
  for (let run = 0; run < 3; ++run) {
    call("pllm_start", ["string"], [JSON.stringify({ messages: [{ role: "user", content: "Write a short story about a fox." }], temperature: 0, max_tokens: 100, stream: true, xray })]);
    let timing;
    for (let chunk = call("pllm_next"); chunk; chunk = call("pllm_next")) timing = JSON.parse(chunk).pocketllm ?? timing;
    speeds.push(timing.tokens_per_second);
  }
  console.log(`${process.argv[2]} in WebAssembly, ${xray ? "with" : "without"} X-ray: ${speeds.sort((a, b) => a - b)[1].toFixed(1)} tokens/s (median of 3, Node ${process.version})`);
}
