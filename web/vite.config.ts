import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";
import { defineConfig } from "vite";

const api = process.env.TEZ_API ?? "http://127.0.0.1:8000";
export default defineConfig({
  plugins: [react(), tailwind()],
  server: { proxy: Object.fromEntries(["/api", "/v1", "/readyz", "/healthz", "/docs", "/openapi.json", "/metrics"].map((p) => [p, api])) },
  build: { outDir: "dist", emptyOutDir: true, target: "es2022" },
});
