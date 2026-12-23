import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  build: {
    outDir: "../../docs/live",
    emptyOutDir: true,
    sourcemap: false,
    target: "es2022",
  },
});
