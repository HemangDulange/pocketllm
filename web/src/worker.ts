// Runs the engine outside of the page's own thread, so that the page never freezes.
import create from "./wasm/pocketllm.mjs";
import wasmUrl from "./wasm/pocketllm.wasm?url";
import { loadPieces } from "./model-store";
import type { Manifest } from "./model-store";

export type ToWorker =
  | { kind: "load"; base: string; manifest: Manifest }
  | { kind: "chat"; request: string }
  | { kind: "stop" }
  | { kind: "status" };
export type FromWorker =
  | { kind: "progress"; loaded: number }
  | { kind: "ready" }
  | { kind: "chunk"; json: string }
  | { kind: "done" }
  | { kind: "failed"; message: string }
  | { kind: "status"; json: string };

const CONTEXT = 2048;
const MAX_MEGABYTES = 256;

type Engine = Awaited<ReturnType<typeof create>>;
let engine: Engine | null = null;
let stop = false;

const post = (message: FromWorker) => self.postMessage(message);
const call = (name: string, types: ("string" | "number")[] = [], values: (string | number)[] = []): string => engine!.ccall(name, "string", types, values);

function check(text: string): string {
  if (text.startsWith("error: ")) throw new Error(text.slice(7));
  return text;
}

// Lets messages from the page in between two tokens. setTimeout would wait at least 4 ms.
const channel = new MessageChannel();
const pause = () =>
  new Promise<void>((go) => {
    channel.port1.onmessage = () => go();
    channel.port2.postMessage(0);
  });

async function load(base: string, manifest: Manifest) {
  const e = await create({ locateFile: () => wasmUrl });
  const address = e.ccall("pllm_reserve", "number", ["number"], [manifest.size]) as number;
  // HEAPU8 has to be read again each time, because it changes when the memory grows.
  await loadPieces(
    base,
    manifest,
    (bytes, offset) => e.HEAPU8.set(bytes, address + offset),
    (loaded) => post({ kind: "progress", loaded }),
  );
  engine = e;
  check(call("pllm_load", ["string", "number", "number"], [manifest.name, CONTEXT, MAX_MEGABYTES]));
  post({ kind: "ready" });
}

async function chat(request: string) {
  stop = false;
  check(call("pllm_start", ["string"], [request]));
  for (;;) {
    if (stop) engine!.ccall("pllm_stop", null, [], []);
    const chunk = check(call("pllm_next"));
    if (!chunk) break;
    post({ kind: "chunk", json: chunk });
    await pause();
  }
  post({ kind: "done" });
}

self.onmessage = (event: MessageEvent<ToWorker>) => {
  const m = event.data;
  const fail = (e: unknown) => post({ kind: "failed", message: e instanceof Error ? e.message : String(e) });
  if (m.kind === "load") load(m.base, m.manifest).catch(fail);
  else if (m.kind === "chat") chat(m.request).catch(fail);
  else if (m.kind === "stop") stop = true;
  else post({ kind: "status", json: call("pllm_status") });
};
