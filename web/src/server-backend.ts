import type { Backend, ChatEvent, Status } from "./types";

// Talks to the pocketllm program that served this page.
export const serverBackend: Backend = {
  async status() {
    const r = await fetch("/api/status");
    if (!r.ok) throw new Error("The PocketLLM program does not answer.");
    return (await r.json()) as Status;
  },

  async chat(messages, options, signal, onEvent) {
    const history = messages.map(({ role, text }) => ({ role: role as string, content: text }));
    if (options.system.trim()) history.unshift({ role: "system", content: options.system });
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: history, stream: true, xray: options.xray, temperature: options.temperature, max_tokens: options.maxTokens }),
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
        const chunk = JSON.parse(data);
        const event: ChatEvent = { text: chunk.choices[0]?.delta?.content, prompt: chunk.xray_prompt, xray: chunk.xray, timing: chunk.pocketllm };
        onEvent(event);
      }
    }
  },
};
