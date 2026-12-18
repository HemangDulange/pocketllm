import type { ChatEvent, ChatOptions, Message } from "./types";

// The request and answer format that the program's web server and the browser version share.
export function requestBody(messages: Message[], options: ChatOptions): string {
  const history = messages.map(({ role, text }) => ({ role: role as string, content: text }));
  if (options.system.trim()) history.unshift({ role: "system", content: options.system });
  return JSON.stringify({ messages: history, stream: true, xray: options.xray, temperature: options.temperature, max_tokens: options.maxTokens });
}

export function readChunk(json: string): ChatEvent {
  const chunk = JSON.parse(json);
  return { text: chunk.choices[0]?.delta?.content, prompt: chunk.xray_prompt, xray: chunk.xray, timing: chunk.pocketllm };
}
