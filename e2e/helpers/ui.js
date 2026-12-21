import { expect } from "@playwright/test";

export const MODE_SELECTOR = "header select";
export const PDF_INPUT = 'input[type="file"][accept="application/pdf"]';
export const DEFAULT_ANSWER = "DermFuse compares DeiT-Small and EfficientNet-B0.";

export function chatPayload(overrides = {}) {
  return {
    answer: DEFAULT_ANSWER,
    sources: [],
    citations: [],
    suggestions: [],
    trace: [],
    latency_ms: 10,
    usage: { llm_calls: 1, retries: 0 },
    mode: "naive",
    ...overrides,
  };
}

export async function mockBackend(page, options = {}) {
  const chatBodies = [];
  await page.route("**/api/metrics", (route) =>
    route.fulfill({
      json: { uptime: 1, vectors: 1, pdfs: 1, model: "mock-model" },
    }),
  );
  await page.route("**/api/title", (route) => {
    const query = route.request().postDataJSON()?.query || "";
    const title = query.includes("first chat") ? "First chat title" : "Mock conversation";
    return route.fulfill({ json: { title } });
  });
  await page.route("**/api/chat", async (route) => {
    const body = route.request().postDataJSON();
    chatBodies.push(body);
    if (options.holdChat) {
      // Keep the request in flight; page teardown or an abort can then unwind it.
      await new Promise((resolve) => page.once("close", resolve));
      return;
    }
    await route.fulfill({
      json: chatPayload({
        mode: body.mode,
        ...(typeof options.chatResponse === "function"
          ? options.chatResponse(body)
          : options.chatResponse),
      }),
    });
  });
  await page.route("**/api/upload", (route) =>
    route.fulfill({ json: { success: true, summary: "Mock PDF summary." } }),
  );
  return chatBodies;
}

export async function openApp(page) {
  await page.goto("/");
  await expect(page.getByRole("textbox")).toBeVisible();
}

export async function send(page, question) {
  await page.getByRole("textbox").fill(question);
  await page.getByRole("button", { name: "Send", exact: true }).click();
}
