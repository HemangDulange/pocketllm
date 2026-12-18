import type { Backend, ChatEvent, Status } from "./types";
import { readChunk, requestBody } from "./wire";
import type { Manifest } from "./model-store";
import type { FromWorker, ToWorker } from "./worker";

// Talks to the engine in a web worker.
export class WorkerBackend implements Backend {
  private worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  private waiting: ((s: Status) => void)[] = [];
  private reply: { onEvent: (e: ChatEvent) => void; done: () => void; failed: (e: Error) => void } | null = null;
  private loading: { onProgress: (n: number) => void; done: () => void; failed: (e: Error) => void } | null = null;

  constructor() {
    this.worker.onmessage = (event: MessageEvent<FromWorker>) => this.receive(event.data);
    this.worker.onerror = () => this.receive({ kind: "failed", message: "This browser cannot run the engine. It needs WebAssembly with SIMD, which Chrome, Edge, Firefox and Safari have had since 2023." });
  }

  private send(message: ToWorker) {
    this.worker.postMessage(message);
  }

  private receive(m: FromWorker) {
    if (m.kind === "status") this.waiting.splice(0).forEach((go) => go(JSON.parse(m.json) as Status));
    else if (m.kind === "progress") this.loading?.onProgress(m.loaded);
    else if (m.kind === "ready") this.loading?.done();
    else if (m.kind === "chunk") this.reply?.onEvent(readChunk(m.json));
    else if (m.kind === "done") this.reply?.done();
    else (this.reply ?? this.loading)?.failed(new Error(m.message));
  }

  load(base: string, manifest: Manifest, onProgress: (loaded: number) => void): Promise<void> {
    return new Promise<void>((done, failed) => {
      this.loading = { onProgress, done, failed };
      this.send({ kind: "load", base, manifest });
    }).finally(() => (this.loading = null));
  }

  status(): Promise<Status> {
    return new Promise((go) => {
      this.waiting.push(go);
      this.send({ kind: "status" });
    });
  }

  chat: Backend["chat"] = (messages, options, signal, onEvent) => {
    const stop = () => this.send({ kind: "stop" });
    signal.addEventListener("abort", stop);
    return new Promise<void>((done, failed) => {
      this.reply = { onEvent, done: () => (signal.aborted ? failed(new Error("stopped")) : done()), failed };
      this.send({ kind: "chat", request: requestBody(messages, options) });
    }).finally(() => {
      signal.removeEventListener("abort", stop);
      this.reply = null;
    });
  };

  close() {
    this.worker.terminate();
  }
}
