import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import { Transcript } from "./Transcript";
import type { Selection } from "./Transcript";
import { XrayPanel } from "./XrayPanel";
import type { Backend, ChatOptions, Message, Status } from "./types";

const EXAMPLES = ["What is the capital of France?", "Explain rain to a five year old.", "Write a Python function that adds two numbers."];
const DEFAULT_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

const megabytes = (bytes: number) => Math.round(bytes / 1e6);

// Browser storage can be missing or blocked; the page then simply forgets.
function remembered(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
function remember(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* not important */
  }
}

export function App({ backend }: { backend: Backend }) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [options, setOptions] = useState<ChatOptions>({ system: DEFAULT_SYSTEM, temperature: 0.7, maxTokens: 256, xray: true });
  const [theme, setTheme] = useState(() => remembered("theme") ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    remember("theme", theme);
  }, [theme]);

  // The memory meter: often while the model works, now and then otherwise.
  useEffect(() => {
    let stop = false;
    const look = () =>
      backend.status().then(
        (s) => !stop && setStatus(s),
        () => !stop && setStatus(null),
      );
    look();
    const timer = setInterval(look, busy ? 700 : 4000);
    return () => {
      stop = true;
      clearInterval(timer);
    };
  }, [backend, busy]);

  const send = useCallback(
    async (text: string) => {
      const question = text.trim();
      if (!question || busy) return;
      const history: Message[] = [...messages, { role: "user", text: question }];
      const index = history.length;
      setMessages([...history, { role: "assistant", text: "" }]);
      setDraft("");
      setProblem(null);
      setSelection(null);
      setBusy(true);
      const reply: Message = { role: "assistant", text: "" };
      const controller = new AbortController();
      abort.current = controller;
      const show = () => setMessages([...history, { ...reply }]);
      try {
        await backend.chat(history, options, controller.signal, (e) => {
          if (e.prompt) reply.prompt = e.prompt;
          if (e.text) reply.text += e.text;
          if (e.xray) {
            reply.xray = [...(reply.xray ?? []), e.xray];
            // Follow the newest word while the reply is written.
            setSelection((s) => ({ message: index, token: reply.xray!.length - 1, layer: s?.layer ?? null }));
          }
          if (e.timing) reply.timing = e.timing;
          show();
        });
      } catch (e) {
        if (controller.signal.aborted) {
          reply.stopped = true;
          show();
        } else {
          setProblem(e instanceof Error ? e.message : String(e));
          if (!reply.text) {
            setMessages(messages); // nothing was said, so give the question back
            setDraft(question);
          }
        }
      } finally {
        setBusy(false);
        abort.current = null;
      }
    },
    [backend, busy, messages, options],
  );

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (busy) abort.current?.abort();
    else void send(draft);
  };
  const enter = (e: KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void send(draft);
    }
  };

  // Before the first question there is nothing to look into.
  const panel = options.xray && messages.length > 0;
  return (
    <div className={panel ? "app with-xray" : "app"}>
      <header className="bar">
        <h1>PocketLLM</h1>
        {status ? <MemoryMeter status={status} /> : <p className="offline">The PocketLLM program is not running. Start it again, and this page will reconnect.</p>}
        <label className="switch">
          <input type="checkbox" checked={options.xray} disabled={busy} onChange={(e) => setOptions({ ...options, xray: e.target.checked })} />
          X-ray
        </label>
        <button type="button" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
          {theme === "dark" ? "Light" : "Dark"}
        </button>
        <button
          type="button"
          disabled={busy || messages.length === 0}
          onClick={() => {
            setMessages([]);
            setSelection(null);
            setProblem(null);
          }}
        >
          New chat
        </button>
      </header>

      <main>
        {messages.length === 0 ? (
          <div className="welcome">
            <p>Ask a small language model something, then look inside it. It runs on this device only.</p>
            <ul>
              {EXAMPLES.map((e) => (
                <li key={e}>
                  <button type="button" onClick={() => void send(e)}>
                    {e}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : (
          <Transcript messages={messages} selection={options.xray ? selection : null} busy={busy} onSelect={(message, token) => setSelection((s) => ({ message, token, layer: s?.layer ?? null }))} />
        )}
        {problem && (
          <p className="problem" role="alert">
            {problem}
          </p>
        )}
        <form onSubmit={submit}>
          <textarea value={draft} onChange={(e) => setDraft(e.target.value)} onKeyDown={enter} rows={2} placeholder="Ask something" aria-label="Your message" />
          <button type="submit" className="primary" disabled={!busy && !draft.trim()}>
            {busy ? "Stop" : "Ask"}
          </button>
          <details>
            <summary>Settings</summary>
            <label>
              Temperature {options.temperature.toFixed(1)}
              <input type="range" min={0} max={1.5} step={0.1} value={options.temperature} onChange={(e) => setOptions({ ...options, temperature: Number(e.target.value) })} />
              <small>0 always takes the most likely word. Higher values give more surprising replies.</small>
            </label>
            <label>
              Longest reply, in tokens
              <input type="number" min={1} max={2048} value={options.maxTokens} onChange={(e) => setOptions({ ...options, maxTokens: Math.max(1, Number(e.target.value) || 1) })} />
            </label>
            <label>
              System text
              <textarea rows={2} value={options.system} onChange={(e) => setOptions({ ...options, system: e.target.value })} />
              <small>Tells the model how to behave. It stays in view of the model during the whole chat.</small>
            </label>
          </details>
        </form>
      </main>
      {panel && <XrayPanel messages={messages} selection={selection} onLayer={(layer) => setSelection((s) => s && { ...s, layer })} />}
    </div>
  );
}

function MemoryMeter({ status }: { status: Status }) {
  const { current, limit, planned } = status.memory;
  const share = (n: number) => `${Math.min(100, (n / limit) * 100)}%`;
  return (
    <div className="memory">
      <span>
        {status.model} uses <b>{megabytes(current)} MB</b> of {megabytes(limit)} MB
      </span>
      <div className="gauge" role="meter" aria-label="Memory in use" aria-valuemin={0} aria-valuemax={megabytes(limit)} aria-valuenow={megabytes(current)}>
        <i style={{ width: share(current) }} />
        <u style={{ left: share(planned) }} title={`At most ${megabytes(planned)} MB with a full context`} />
      </div>
    </div>
  );
}
