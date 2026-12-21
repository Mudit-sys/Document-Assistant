import { test, expect } from "@playwright/test";
import { mockBackend, openApp } from "../helpers/ui.js";

const DEFAULT_PROVIDER = "groq";
const DEFAULT_MODEL = "qwen/qwen3.8-27b";

async function openSettings(page) {
  await page.getByRole("button", { name: /Settings/ }).click();
  await expect(page.getByLabel("LLM provider")).toBeVisible();
  await expect(page.getByLabel("LLM model")).toBeVisible();
}

test("loads LLM settings, updates Groq model, and persists the selection", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const api = await mockBackend(page);
  await openApp(page);
  await openSettings(page);

  const provider = page.getByLabel("LLM provider");
  const model = page.getByLabel("LLM model");
  const nvidiaOption = provider.locator('option[value="nvidia"]');

  await expect(provider).toHaveValue(DEFAULT_PROVIDER);
  await expect(model).toHaveValue(DEFAULT_MODEL);
  await expect(nvidiaOption).toBeDisabled();
  await expect(nvidiaOption).toHaveText("NVIDIA NIM (API key required)");

  const nextModel = api.llmConfig.providers.find(
    (candidate) => candidate.id === DEFAULT_PROVIDER,
  ).models[1].id;
  await model.selectOption(nextModel);

  await expect.poll(() => api.llmRequests.length).toBe(1);
  expect(api.llmRequests[0]).toEqual({
    provider: DEFAULT_PROVIDER,
    model: nextModel,
  });
  expect(api.llmConfig.provider).toBe(DEFAULT_PROVIDER);
  expect(api.llmConfig.model).toBe(nextModel);
  await expect(model).toHaveValue(nextModel);
  await expect(page.getByRole("status")).toContainText(/updated/i);

  expect(
    await page.evaluate(() => localStorage.getItem("rag_llm_provider")),
  ).toBe(DEFAULT_PROVIDER);
  expect(
    await page.evaluate(() => localStorage.getItem("rag_llm_model")),
  ).toBe(nextModel);

  await expect
    .poll(() => api.metricsModels.at(-1), { timeout: 8_000 })
    .toBe(nextModel);

  await page.getByRole("button", { name: /Settings/ }).click();
  await expect(provider).toBeHidden();
});

test("selects a configured NVIDIA model from mobile settings", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const api = await mockBackend(page, {
    llmConfig: {
      providers: [{ id: "nvidia", configured: true }],
    },
  });
  await openApp(page);

  await page.getByRole("button", { name: "Menu", exact: true }).click();
  await openSettings(page);

  const provider = page.getByLabel("LLM provider");
  const model = page.getByLabel("LLM model");
  const nvidiaOption = provider.locator('option[value="nvidia"]');
  const nvidiaModels = api.llmConfig.providers.find(
    (candidate) => candidate.id === "nvidia",
  ).models;

  await expect(nvidiaOption).toBeEnabled();
  await expect(nvidiaOption).toHaveText("NVIDIA NIM");
  await provider.selectOption("nvidia");
  await expect(model).toHaveValue(nvidiaModels[0].id);

  await model.selectOption(nvidiaModels[1].id);
  await expect.poll(() => api.llmRequests.length).toBe(2);
  expect(api.llmRequests[0]).toEqual({
    provider: "nvidia",
    model: nvidiaModels[0].id,
  });
  expect(api.llmRequests[1]).toEqual({
    provider: "nvidia",
    model: nvidiaModels[1].id,
  });
  expect(api.llmConfig.provider).toBe("nvidia");
  expect(api.llmConfig.model).toBe(nvidiaModels[1].id);
  expect(
    await page.evaluate(() => localStorage.getItem("rag_llm_provider")),
  ).toBe("nvidia");
  expect(
    await page.evaluate(() => localStorage.getItem("rag_llm_model")),
  ).toBe(nvidiaModels[1].id);

  await page.getByRole("button", { name: /Settings/ }).click();
  await page.getByRole("button", { name: "Close sidebar" }).click();
  await expect(page.locator(".chat-history-sidebar")).not.toBeInViewport({
    ratio: 0.01,
  });
});

test("reapplies a valid saved LLM selection on startup", async ({ page }) => {
  const api = await mockBackend(page);
  const savedModel = api.llmConfig.providers.find(
    (provider) => provider.id === DEFAULT_PROVIDER,
  ).models[1].id;
  await page.addInitScript(
    ({ provider, model }) => {
      localStorage.setItem("rag_llm_provider", provider);
      localStorage.setItem("rag_llm_model", model);
    },
    { provider: DEFAULT_PROVIDER, model: savedModel },
  );

  await openApp(page);
  await expect.poll(() => api.llmRequests.length).toBe(1);
  expect(api.llmRequests[0]).toEqual({
    provider: DEFAULT_PROVIDER,
    model: savedModel,
  });
  expect(api.llmConfig.model).toBe(savedModel);

  await openSettings(page);
  await expect(page.getByLabel("LLM model")).toHaveValue(savedModel);
});

test("clears invalid saved values and uses backend defaults", async ({ page }) => {
  const api = await mockBackend(page);
  await page.addInitScript(() => {
    localStorage.setItem("rag_llm_provider", "nvidia");
    localStorage.setItem(
      "rag_llm_model",
      "nvidia/llama-3.1-nemotron-70b-instruct",
    );
  });

  await openApp(page);
  await expect
    .poll(() =>
      page.evaluate(() => ({
        provider: localStorage.getItem("rag_llm_provider"),
        model: localStorage.getItem("rag_llm_model"),
      })),
    )
    .toEqual({ provider: null, model: null });
  expect(api.llmRequests).toHaveLength(0);

  await openSettings(page);
  await expect(page.getByLabel("LLM provider")).toHaveValue(DEFAULT_PROVIDER);
  await expect(page.getByLabel("LLM model")).toHaveValue(DEFAULT_MODEL);
});

test("keeps the app usable when LLM config loading fails", async ({ page }) => {
  await mockBackend(page);
  await page.route("**/api/config", (route) => route.abort());
  await openApp(page);
  await openSettings(page);

  await expect(page.getByRole("status")).toContainText(/unavailable/i);
  await expect(page.getByLabel("LLM provider")).toBeDisabled();
  await expect(page.getByLabel("LLM model")).toBeDisabled();
  await page.getByRole("textbox").fill("Still usable");
  await expect(page.getByRole("textbox")).toHaveValue("Still usable");
});