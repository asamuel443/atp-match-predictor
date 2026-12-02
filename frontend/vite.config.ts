import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // In Docker the backend is reachable by service name, not localhost.
      "/api": process.env.API_PROXY_TARGET ?? "http://localhost:8000",
    },
  },
});
