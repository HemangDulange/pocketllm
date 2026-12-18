// The numbers behind one written token, straight from the engine.
export interface TokenXray {
  id: number;
  text: string;
  p: number; // probability of this token before temperature, top-k and top-p
  position: number; // how many tokens the model could see when it chose this one
  ms: number;
  candidates: { id: number; text: string; p: number }[];
  attention: [position: number, weight: number][]; // average over all layers
  layer_attention: [position: number, weight: number][][];
  layers: { text: string; p: number }[]; // the best guess if the model stopped after this layer
}

export interface Timing {
  first_token_ms: number;
  total_ms: number;
  reused_tokens: number;
  dropped_messages: number;
  tokens_per_second: number;
}

export interface Message {
  role: "user" | "assistant";
  text: string;
  prompt?: string[]; // what the model saw before this reply, token by token
  xray?: TokenXray[];
  timing?: Timing;
  stopped?: boolean;
}

export interface Status {
  model: string;
  layers: number;
  context: number;
  memory: { current: number; peak: number; planned: number; limit: number };
}

export interface ChatOptions {
  system: string;
  temperature: number;
  maxTokens: number;
  xray: boolean;
}

export interface ChatEvent {
  text?: string;
  prompt?: string[];
  xray?: TokenXray;
  timing?: Timing;
}

export interface Backend {
  status(): Promise<Status>;
  // Calls onEvent for every part of the reply. Stops early when the signal is aborted.
  chat(messages: Message[], options: ChatOptions, signal: AbortSignal, onEvent: (e: ChatEvent) => void): Promise<void>;
}
