import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/studio/static", emptyOutDir: true },
  // For UI work: run the studio on 8765, sign in there, then open the dev server on localhost.
  server: { host: "localhost", proxy: { "/api": "http://localhost:8765" } },
});
