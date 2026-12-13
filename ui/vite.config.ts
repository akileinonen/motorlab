import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The Python bridge (ui/server/serve.py) serves the build from server/static
// and the API on :8765; in dev mode Vite proxies /api to it.
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "server/static", emptyOutDir: true, chunkSizeWarningLimit: 1500,
    // stable file names: the bundle is committed so the UI runs without Node
    rollupOptions: { output: { entryFileNames: "assets/app.js", assetFileNames: "assets/app[extname]" } } },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
});
