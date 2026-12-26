import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server: the UI calls /api/*, forwarded to the FastAPI service (same origin, no CORS needed).
// Override the target with VG_API_URL=http://host:port npm run dev
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.VG_API_URL ?? "http://localhost:8000",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ""),
      },
    },
  },
});
