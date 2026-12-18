import { useMemo } from "react";
import { placeTokens } from "./context";
import { weightsOf } from "./Transcript";
import type { Selection } from "./Transcript";
import type { Message, TokenXray } from "./types";

const percent = (p: number) => (p >= 0.9995 ? "100%" : p >= 0.1 ? `${(p * 100).toFixed(1)}%` : `${(p * 100).toFixed(2)}%`);

// Makes spaces and line breaks visible.
export function visible(text: string): string {
  const s = text.replace(/\n/g, "↵").replace(/\t/g, "⇥");
  return s.trim() === "" ? s.replace(/ /g, "␣") : s.trim();
}

interface Props {
  messages: Message[];
  selection: Selection | null;
  onLayer: (layer: number | null) => void;
}

export function XrayPanel({ messages, selection, onLayer }: Props) {
  const token = selection && messages[selection.message]?.xray?.[selection.token];
  const hidden = useMemo(() => {
    if (!selection) return 0;
    let shown = 0;
    const weights = weightsOf(messages, selection);
    for (const tokens of placeTokens(messages, selection.message).values()) for (const t of tokens) shown += weights.get(t.position) ?? 0;
    let total = 0;
    for (const w of weights.values()) total += w;
    return total > 0 ? (total - shown) / total : 0;
  }, [messages, selection]);

  if (!token || !selection)
    return (
      <aside className="xray empty" aria-label="X-ray">
        <p>Reading your message. Choose any word of the reply to see how the model arrived at it.</p>
      </aside>
    );
  return (
    <aside className="xray" aria-label="X-ray">
      <header>
        <strong className="specimen">{visible(token.text)}</strong>
        <p>
          The model gave this word {percent(token.p)} and needed {token.ms.toFixed(1)} ms{selection.token === 0 ? " including the prompt" : ""}.
        </p>
      </header>
      <section>
        <h3>What else it considered</h3>
        <ol className="candidates">
          {token.candidates.slice(0, 6).map((c) => (
            <li key={c.id} className={c.id === token.id ? "chosen" : undefined}>
              <span>{visible(c.text)}</span>
              <i style={{ width: `${c.p * 100}%` }} />
              <b>{percent(c.p)}</b>
            </li>
          ))}
        </ol>
      </section>
      <section>
        <h3>Where it looked</h3>
        <p>
          {selection.layer === null ? "The highlights show the average over all layers." : `The highlights show layer ${selection.layer + 1} only.`} {percent(hidden)} went to hidden parts: the system text and
          the markers between messages.
          {selection.layer !== null && (
            <button type="button" className="link" onClick={() => onLayer(null)}>
              Show all layers
            </button>
          )}
        </p>
      </section>
      <section>
        <h3>How the guess formed</h3>
        <p>The best guess after each layer, from first to last. Choose a layer to see where it looked.</p>
        <Strata token={token} layer={selection.layer} onLayer={onLayer} />
      </section>
    </aside>
  );
}

// The layers like a core sample: neighbouring layers with the same guess form one band.
function Strata({ token, layer, onLayer }: { token: TokenXray; layer: number | null; onLayer: (l: number | null) => void }) {
  const bands: { text: string; from: number; to: number }[] = [];
  token.layers.forEach((l, i) => {
    const last = bands[bands.length - 1];
    if (last && last.text === l.text) last.to = i;
    else bands.push({ text: l.text, from: i, to: i });
  });
  return (
    <div className="strata">
      {bands.map((b) => (
        <div key={b.from} className={b.text === token.text ? "band final" : "band"}>
          <div className="layers">
            {token.layers.slice(b.from, b.to + 1).map((l, k) => {
              const i = b.from + k;
              return (
                <button
                  key={i}
                  type="button"
                  aria-pressed={layer === i}
                  aria-label={`Layer ${i + 1}: ${visible(l.text)}, ${percent(l.p)}`}
                  title={`Layer ${i + 1}: ${percent(l.p)}`}
                  onClick={() => onLayer(layer === i ? null : i)}
                >
                  <i style={{ width: `${Math.max(2, l.p * 100)}%` }} />
                </button>
              );
            })}
          </div>
          <span>{visible(b.text)}</span>
        </div>
      ))}
    </div>
  );
}
