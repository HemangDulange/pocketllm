import type { Message } from "./types";

// A token of the conversation together with its place in the model's context.
export interface PlacedToken {
  text: string;
  position: number;
}

// Splits the prompt of a reply back into messages, so that attention can be painted on the words
// in the conversation. Returns the tokens of each message, by index in `messages`.
export function placeTokens(messages: Message[], replyIndex: number): Map<number, PlacedToken[]> {
  const placed = new Map<number, PlacedToken[]>();
  const reply = messages[replyIndex];
  if (!reply?.prompt || !reply.xray) return placed;
  const turns: { role: string; tokens: PlacedToken[] }[] = [];
  let open: { role: string; tokens: PlacedToken[] } | null = null;
  reply.prompt.forEach((text, position) => {
    if (text === "<|im_start|>") {
      open = { role: "", tokens: [] };
      turns.push(open);
    } else if (text === "<|im_end|>") {
      open = null;
    } else if (open) {
      // The role comes first, sometimes as several tokens, and ends with a line break.
      if (open.tokens.length === 0 && !text.startsWith("\n")) open.role += text;
      else open.tokens.push({ text, position });
    }
  });
  turns.pop(); // the beginning of the reply itself
  // The oldest messages can be missing, so match from the end.
  const shown = turns.filter((t) => t.role !== "system");
  shown.forEach((turn, i) => {
    const first = turn.tokens[0];
    if (first) first.text = first.text.replace(/^\n/, ""); // the line break after the role
    placed.set(replyIndex - shown.length + i, turn.tokens);
  });
  placed.set(
    replyIndex,
    reply.xray.map((t, i) => ({ text: t.text, position: reply.prompt!.length + i })),
  );
  return placed;
}
