import { defineConfig } from "@playwright/test";
import { tmpdir } from "node:os";
import { join } from "node:path";

const port = process.env.NEOBYTE_E2E_PORT ?? "5173";

export default defineConfig({
  testDir: "./e2e",
  reporter: "list",
  outputDir: process.env.NEOBYTE_TEST_OUTPUT_DIR ?? join(tmpdir(), "neobyte-playwright-results"),
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    browserName: "chromium",
    ...(process.env.NEOBYTE_BROWSER_CHANNEL === "msedge" ? { channel: "msedge" as const } : {}),
    headless: true,
    trace: "off",
  },
  webServer: {
    command: `node ./node_modules/vite/bin/vite.js --host 127.0.0.1 --port ${port} --strictPort`,
    url: `http://127.0.0.1:${port}`,
    reuseExistingServer: false,
    timeout: 30_000,
  },
});
