import { defineConfig } from "vite";

const server = process.env.OVO_SERVER ?? "http://127.0.0.1:8787";

export default defineConfig({
  server: {
    proxy: {
      "/api": server,
      "/draft": { target: server, ws: true },
      "/ws": { target: server.replace(/^http/, "ws"), ws: true },
    },
  },
  build: { target: "es2022", chunkSizeWarningLimit: 900 },
});
