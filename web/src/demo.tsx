import "@fontsource-variable/atkinson-hyperlegible-next/wght.css";
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { readManifest, savedBytes } from "./model-store";
import type { Manifest } from "./model-store";
import { WorkerBackend } from "./worker-backend";
import "./style.css";
import { applyTheme, firstTheme } from "./theme";

const MODEL = new URL(`${import.meta.env.BASE_URL}model/`, location.href).href;
// On GitHub Pages the address tells which account the source code belongs to.
const account = /^([\w-]+)\.github\.io$/.exec(location.hostname)?.[1];
const REPOSITORY = account && `https://github.com/${account}${import.meta.env.BASE_URL.replace(/\/$/, "")}`;
const megabytes = (n: number) => Math.round(n / 1e6);

type Stage = { name: "looking" } | { name: "asking" } | { name: "loading"; loaded: number } | { name: "ready" } | { name: "failed"; message: string };

// The model is large, so nothing is downloaded before the visitor says so. If it is already saved
// from an earlier visit, the demo starts by itself.
function Demo() {
  const [stage, setStage] = useState<Stage>({ name: "looking" });
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [saved, setSaved] = useState(0);
  const backend = useRef<WorkerBackend | null>(null);

  const load = async (m: Manifest) => {
    setStage({ name: "loading", loaded: 0 });
    backend.current?.close();
    const b = new WorkerBackend();
    backend.current = b;
    try {
      await b.load(MODEL, m, (loaded) => setStage({ name: "loading", loaded }));
      setStage({ name: "ready" });
    } catch (e) {
      setStage({ name: "failed", message: e instanceof Error ? e.message : String(e) });
    }
  };

  useEffect(() => {
    let current = true;
    (async () => {
      try {
        const m = await readManifest(MODEL);
        const n = await savedBytes(MODEL, m);
        if (!current) return;
        setManifest(m);
        setSaved(n);
        if (n === m.size) await load(m);
        else setStage({ name: "asking" });
      } catch (e) {
        if (current) setStage({ name: "failed", message: e instanceof Error ? e.message : String(e) });
      }
    })();
    return () => {
      current = false;
    };
  }, []);

  if (stage.name === "ready" && backend.current) return <App backend={backend.current} />;
  const rest = manifest ? megabytes(manifest.size - saved) : 0;
  return (
    <div className="gate">
      <h1>PocketLLM</h1>
      <p>A small language model that runs inside this page, and an <span className="nowrap">X-ray</span> view that shows how it picks each word. Nothing you type leaves your device.</p>
      {stage.name === "asking" && manifest && (
        <>
          <button type="button" className="primary" onClick={() => void load(manifest)}>
            Download the model ({rest} MB)
          </button>
          <small>
            {saved > 0 ? `${megabytes(saved)} MB are already here from your last visit. ` : "This happens once. "}
            The model stays in this browser and uses about 150 MB of memory while the page is open.
          </small>
        </>
      )}
      {stage.name === "loading" && manifest && (
        <>
          <progress max={manifest.size} value={stage.loaded} aria-label="Model" />
          <small>
            {stage.loaded < manifest.size ? `${megabytes(stage.loaded)} of ${megabytes(manifest.size)} MB` : "Starting the model"}
          </small>
        </>
      )}
      {stage.name === "failed" && (
        <>
          <p className="problem" role="alert">
            {stage.message}
          </p>
          <button type="button" className="primary" onClick={() => (manifest ? void load(manifest) : location.reload())}>
            Try again
          </button>
        </>
      )}
      {REPOSITORY && (
        <p>
          <a href={REPOSITORY}>How it works, and the faster desktop version</a>
        </p>
      )}
    </div>
  );
}

applyTheme(firstTheme());
createRoot(document.getElementById("root")!).render(<Demo />);
