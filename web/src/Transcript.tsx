import { memo, useEffect, useMemo, useRef } from "react";
import type { CSSProperties, KeyboardEvent } from "react";
import { placeTokens } from "./context";
import type { PlacedToken } from "./context";
import type { Message } from "./types";

export interface Selection {
  message: number;
  token: number;
  layer: number | null; // null = average over all layers
}

interface Props {
  messages: Message[];
  selection: Selection | null;
  busy: boolean;
  onSelect: (message: number, token: number) => void;
}

export function weightsOf(messages: Message[], selection: Selection | null): Map<number, number> {
  const token = selection && messages[selection.message]?.xray?.[selection.token];
  if (!token) return new Map();
  return new Map(selection.layer === null ? token.attention : token.layer_attention[selection.layer]);
}

// Words that got more attention are painted stronger. The strongest visible word sets the scale.
function paint(weight: number, strongest: number): { className: string; style?: CSSProperties } {
  const strength = strongest > 0 ? (weight / strongest) ** 0.8 : 0;
  if (strength < 0.04) return { className: "word" };
  return { className: strength > 0.65 ? "word hot" : "word", style: { "--exposure": strength } as CSSProperties };
}

const Words = memo(function Words(props: { tokens: PlacedToken[]; weights: Map<number, number>; strongest: number; chosen: number; onPick?: (i: number) => void }) {
  return (
    <>
      {props.tokens.map((t, i) => (
        <span
          key={i}
          {...(i === props.chosen ? { className: "word chosen" } : paint(props.weights.get(t.position) ?? 0, props.strongest))}
          onClick={props.onPick && (() => props.onPick!(i))}
        >
          {t.text}
        </span>
      ))}
    </>
  );
});

export function Transcript({ messages, selection, busy, onSelect }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const placed = useMemo(() => (selection ? placeTokens(messages, selection.message) : new Map<number, PlacedToken[]>()), [messages, selection]);
  const weights = useMemo(() => weightsOf(messages, selection), [messages, selection]);
  const strongest = useMemo(() => {
    let max = 0;
    for (const tokens of placed.values()) for (const t of tokens) max = Math.max(max, weights.get(t.position) ?? 0);
    return max;
  }, [placed, weights]);

  // Keep the end in view while the reply grows, unless the reader has scrolled up.
  useEffect(() => {
    const b = box.current;
    if (b && follow.current) b.scrollTop = b.scrollHeight;
  }, [messages]);

  const move = (message: number, count: number) => (e: KeyboardEvent) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const now = selection?.message === message ? selection.token : -1;
    onSelect(message, Math.min(count - 1, Math.max(0, now + step)));
  };

  return (
    <div
      ref={box}
      className="transcript"
      aria-live="polite"
      aria-busy={busy}
      onScroll={(e) => {
        const b = e.currentTarget;
        follow.current = b.scrollHeight - b.scrollTop - b.clientHeight < 80;
      }}
    >
      {messages.map((m, i) => {
        const tokens = placed.get(i) ?? (m.xray && m.prompt ? m.xray.map((t) => ({ text: t.text, position: -1 })) : null);
        const pickable = m.xray && m.xray.length > 0;
        return (
          <article key={i} className={m.role}>
            <h2 className="visually-hidden">{m.role === "user" ? "You" : "PocketLLM"}</h2>
            <p
              tabIndex={pickable ? 0 : undefined}
              role={pickable ? "group" : undefined}
              aria-label={pickable ? "Reply. Use the left and right arrow keys to look inside each word." : undefined}
              onKeyDown={pickable ? move(i, m.xray!.length) : undefined}
            >
              {tokens ? (
                <Words tokens={tokens} weights={weights} strongest={strongest} chosen={selection?.message === i ? selection.token : -1} onPick={pickable ? (t) => onSelect(i, t) : undefined} />
              ) : (
                m.text
              )}
              {busy && i === messages.length - 1 && <span className="caret" aria-hidden="true" />}
            </p>
            {m.xray && m.xray.length > 1 && <Pace tokens={m.xray} chosen={selection?.message === i ? selection.token : -1} onPick={(t) => onSelect(i, t)} />}
            {m.timing && <Facts message={m} />}
          </article>
        );
      })}
    </div>
  );
}

// Time per token, one bar each.
function Pace({ tokens, chosen, onPick }: { tokens: Message["xray"] & object; chosen: number; onPick: (i: number) => void }) {
  // The first token includes reading the prompt, so it would flatten all other bars.
  const rest = tokens.slice(1).map((t) => t.ms);
  const slowest = Math.max(...rest, 1);
  return (
    <div className="pace" role="img" aria-label={`Time per word: at most ${Math.round(slowest)} milliseconds`} title="Time per word">
      {tokens.map((t, i) => (
        <i key={i} className={i === chosen ? "chosen" : undefined} style={{ height: `${Math.min(100, (t.ms / slowest) * 100)}%` }} onClick={() => onPick(i)} />
      ))}
    </div>
  );
}

function Facts({ message }: { message: Message }) {
  const t = message.timing!;
  const facts = [`${t.tokens_per_second.toFixed(1)} tokens per second${message.xray ? " with X-ray" : ""}`, `first word after ${(t.first_token_ms / 1000).toFixed(2)} s`];
  if (t.reused_tokens > 0) facts.push(`${t.reused_tokens} tokens reused from earlier turns`);
  if (t.dropped_messages > 0) facts.push(`the oldest ${t.dropped_messages} messages were left out because the context is full`);
  if (message.stopped) facts.push("stopped");
  return <p className="facts">{facts.join(", ")}</p>;
}
