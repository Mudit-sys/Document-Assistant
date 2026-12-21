const { defineConfig } = require("@playwright/test");
const { existsSync } = require("node:fs");
const { resolve } = require("node:path");

const root = __dirname;
const localPython = resolve(
  root,
  ".venv",
  process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
);
const python =
  process.env.E2E_PYTHON ||
  (existsSync(localPython)
    ? localPython
    : process.platform === "win32"
      ? "python.exe"
      : "python3");

module.exports = defineConfig({
  testDir: "./e2e",
  testMatch: "**/*.spec.js",
  fullyParallel: false,
  workers: 1,
  forbidOnly: Boolean(process.env.CI),
  reporter: "list",
  timeout: 60_000,
  expect: { timeout: 15_000 },
  use: {
    baseURL: "http://127.0.0.1:5173",
    browserName: "chromium",
    headless: true,
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  projects: [
    {
      name: "ui",
      testMatch: "ui/**/*.spec.js",
      use: { baseURL: "http://127.0.0.1:5173" },
      webServer: {
        command: "npm run dev -- --host 127.0.0.1 --port 5173 --strictPort",
        cwd: resolve(root, "frontend"),
        url: "http://127.0.0.1:5173",
        reuseExistingServer: false,
        timeout: 60_000,
      },
    },
    {
      name: "integration",
      testMatch: "integration/**/*.spec.js",
      timeout: 600_000,
      expect: { timeout: 30_000 },
      use: { baseURL: "http://127.0.0.1:5174" },
      globalSetup: resolve(root, "e2e", "integration", "global-setup.js"),
      webServer: [
        {
          command: `"${python}" e2e/backend_wrapper.py`,
          cwd: root,
          url: "http://127.0.0.1:8080/api/metrics",
          reuseExistingServer: false,
          timeout: 120_000,
        },
        {
          command: "npm run dev -- --host 127.0.0.1 --port 5174 --strictPort",
          cwd: resolve(root, "frontend"),
          url: "http://127.0.0.1:5174",
          reuseExistingServer: false,
          timeout: 60_000,
        },
      ],
    },
  ],
});
