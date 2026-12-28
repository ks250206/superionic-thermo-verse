import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig, lazyPlugins } from "vite-plus";

export default defineConfig({
  // Relative, so one build works both from `thermo-verse view` and on GitHub Pages.
  base: "./",
  build: { outDir: "dist", target: "es2023" },
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  fmt: { ignorePatterns: ["dist/**", "pnpm-lock.yaml"] },
  lint: {
    plugins: ["react", "typescript", "oxc"],
    ignorePatterns: ["dist/**"],
    rules: {
      "react/rules-of-hooks": "error",
      "vite-plus/prefer-vite-plus-imports": "error",
    },
    options: { typeAware: true, typeCheck: true },
    jsPlugins: [{ name: "vite-plus", specifier: "vite-plus/oxlint-plugin" }],
  },
  test: { include: ["tests/unit/**/*.test.ts"], environment: "node" },
  plugins: lazyPlugins(() => [react(), tailwindcss()]),
});
