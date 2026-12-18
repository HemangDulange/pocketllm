import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// embedded: one HTML file that is compiled into the pocketllm program.
// demo: the version for GitHub Pages, where the engine itself runs in the browser.
export default defineConfig(({ mode }) =>
  mode === "embedded"
    ? { plugins: [react(), viteSingleFile()], publicDir: false, build: { outDir: "embedded", emptyOutDir: true, assetsInlineLimit: 1e8 } }
    : {
        plugins: [react(), { name: "demo-entry", transformIndexHtml: { order: "pre", handler: (html) => html.replace("/src/main.tsx", "/src/demo.tsx") } }],
        base: "/pocketllm/",
        build: { outDir: "dist" },
        worker: { format: "es" },
      },
);
