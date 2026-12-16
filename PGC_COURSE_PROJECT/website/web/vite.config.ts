/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: `npm run dev` proxies /api to uvicorn on port 8000 (DESIGN_WEB 12.1). Build output: dist/ (served by api/main.py).
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  test: { globals: true, environment: "jsdom", setupFiles: ["./src/setupTests.ts"] },
});
