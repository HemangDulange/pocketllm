// Downloads the model in pieces, keeps them in the browser's cache, and hands them over one by one.
export interface Manifest {
  name: string;
  size: number;
  pieces: { file: string; size: number; sha256: string }[];
}

const CACHE = "pocketllm-model";

// The cache is missing in some private windows. The model then simply is downloaded every time.
async function openCache(): Promise<Cache | null> {
  try {
    return await caches.open(CACHE);
  } catch {
    return null;
  }
}

export async function readManifest(base: string): Promise<Manifest> {
  const r = await fetch(`${base}manifest.json`, { cache: "no-cache" }).catch(() => null);
  if (r?.ok) {
    const copy = r.clone();
    const cache = await openCache();
    await cache?.put(`${base}manifest.json`, copy).catch(() => undefined);
    return (await r.json()) as Manifest;
  }
  // Without internet the saved description is as good as a new one.
  const saved = await (await openCache())?.match(`${base}manifest.json`);
  if (!saved) throw new Error("The model is not available. Check the internet connection and load the page again.");
  return (await saved.json()) as Manifest;
}

export async function savedBytes(base: string, manifest: Manifest): Promise<number> {
  const cache = await openCache();
  let n = 0;
  for (const p of manifest.pieces) if (await cache?.match(base + p.file)) n += p.size;
  return n;
}

async function hash(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

// Gets one piece after the other and calls `store` with each, so that only one piece at a time is
// held outside of the engine's memory.
export async function loadPieces(base: string, manifest: Manifest, store: (bytes: Uint8Array, offset: number) => void, onProgress: (loaded: number) => void): Promise<void> {
  const cache = await openCache();
  // Pieces of older models only waste space.
  if (cache) {
    const wanted = new Set(manifest.pieces.map((p) => new URL(base + p.file, location.href).href));
    for (const request of await cache.keys()) if (request.url.endsWith(".bin") && !wanted.has(request.url)) await cache.delete(request);
  }
  let offset = 0;
  for (const piece of manifest.pieces) {
    const url = base + piece.file;
    let bytes: Uint8Array<ArrayBuffer> | null = null;
    const saved = await cache?.match(url);
    if (saved) {
      bytes = new Uint8Array(await saved.arrayBuffer());
      if (bytes.length !== piece.size || (await hash(bytes)) !== piece.sha256) {
        await cache?.delete(url); // damaged: get it again
        bytes = null;
      }
    }
    if (!bytes) {
      const response = await fetch(url);
      if (!response.ok || !response.body) throw new Error(`The download failed with status ${response.status}. Try again; finished parts are kept.`);
      bytes = new Uint8Array(piece.size);
      let n = 0;
      const reader = response.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (n + value.length > piece.size) throw new Error("The download is damaged. Try again.");
        bytes.set(value, n);
        n += value.length;
        onProgress(offset + n);
      }
      if (n !== piece.size || (await hash(bytes)) !== piece.sha256) throw new Error("The download is damaged. Try again.");
      // A full disk must not stop the demo.
      await cache?.put(url, new Response(bytes)).catch(() => undefined);
    }
    store(bytes, offset);
    offset += piece.size;
    onProgress(offset);
  }
}
