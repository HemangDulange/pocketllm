// Cuts a model file into pieces of 10 MB that a static web host can serve and a browser can cache.
// Usage: node web/split-model.mjs models/135M-q4.pllm web/public/model
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

const [source, target] = process.argv.slice(2);
const PIECE = 10_000_000;
fs.rmSync(target, { recursive: true, force: true });
fs.mkdirSync(target, { recursive: true });
const size = fs.statSync(source).size;
const file = fs.openSync(source, "r");
const name = path.basename(source, ".pllm");
const pieces = [];
for (let offset = 0; offset < size; offset += PIECE) {
  const bytes = Buffer.alloc(Math.min(PIECE, size - offset));
  fs.readSync(file, bytes, 0, bytes.length, offset);
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  // The hash in the name makes sure that a changed model is never mixed up with an old cached piece.
  const piece = `${name}.${String(pieces.length).padStart(2, "0")}.${sha256.slice(0, 12)}.bin`;
  fs.writeFileSync(path.join(target, piece), bytes);
  pieces.push({ file: piece, size: bytes.length, sha256 });
}
fs.writeFileSync(path.join(target, "manifest.json"), JSON.stringify({ name, size, pieces }));
console.log(`${name}: ${size} bytes in ${pieces.length} pieces`);
