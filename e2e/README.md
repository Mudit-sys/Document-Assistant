# Playwright E2E

From the repository root:

```sh
npm install
npx playwright install chromium
npm run test:e2e:ui
```

The `ui` project mocks `/api/metrics`, `/api/title`, `/api/chat`, and other API calls. It starts Vite on port 5173 and does not start or use the Python backend.

Run the real integration flow with:

```sh
npm run test:e2e:integration
```

This starts Vite on port 5174 and the real API on port 8080. It requires the Python environment and `GROQ_API_KEY` needed by the application. The PDF defaults to `C:\Users\mudit\Downloads\DermFuse-Report (1).pdf`; override it with `E2E_PDF_PATH`. Set `E2E_PYTHON` if the Python executable is not `.venv\Scripts\python.exe`. Both suites use `reuseExistingServer: false`.

`e2e/backend_wrapper.py` sets `config.DB_PATH` and `config.DATASET_DIR` to a fresh external temporary directory before importing `app.main`, sets `RENDER=1`, refuses repository storage paths, and removes the temporary directory on exit. The integration test never calls `/api/wipe`. It uploads the PDF through the real file input, runs the same known-answer question in all three modes with web fallback disabled, and saves raw responses including agentic traces in `test-results/`.

List tests without running them:

```sh
npx playwright test --list
```
