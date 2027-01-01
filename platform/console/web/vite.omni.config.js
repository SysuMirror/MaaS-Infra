import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  root: path.resolve(root, "omni"),
  plugins: [vue()],
  base: "/omni/",
  build: {
    outDir: path.resolve(root, "../dist/omni"),
    emptyOutDir: true,
    sourcemap: false,
    assetsDir: "assets",
  },
  server: {
    proxy: {
      "/v1": "http://127.0.0.1:8080",
      "/auth": "http://127.0.0.1:8080",
      "/web": "http://127.0.0.1:8080",
      "/health": "http://127.0.0.1:8080",
    },
  },
});
