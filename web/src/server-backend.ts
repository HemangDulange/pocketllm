import type { Backend, Status } from "./types";
import { readChunk, requestBody } from "./wire";

// Talks to the pocketllm program that served this page.
export const serverBackend: Backend = {
  async status() {
    const r = await fetch("/api/status");
    if (!r.ok) throw new Error("The PocketLLM program does not answer.");
    return (await r.json()) as Status;
  },

  async chat(messages, options, signal, onEvent) {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: requestBody(messages, options),
      signal,
    });
    if (!response.ok || !response.body) {
      const body = (await response.json().catch(() => null)) as { error?: { message?: string } } | null;
      throw new Error(body?.error?.message ?? `The program answered with status ${response.status}.`);
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      pending += value;
      const parts = pending.split("\n\n");
      pending = parts.pop() ?? "";
      for (const part of parts) {
        const data = part.replace(/^data: /, "");
        if (data === "[DONE]") return;
        onEvent(readChunk(data));
      }
    }
  },
};
