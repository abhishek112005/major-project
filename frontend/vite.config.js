import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// strictPort: the backend only allows CORS from http://localhost:5173
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true },
});