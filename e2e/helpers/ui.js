import { expect } from "@playwright/test";

export const MODE_SELECTOR = "header select";
export const PDF_INPUT = 'input[type="file"][accept="application/pdf"]';
export const DEFAULT_ANSWER = "DermFuse compares DeiT-Small and EfficientNet-B0.";

export const DEFAULT_LLM_CONFIG = {
  provider: "groq",
  model: "qwen/qwen3.8-27b",
  providers: [
    {
      id: "groq",
      label: "Groq",
      configured: true,
      models: [
        { id: "qwen/qwen3.8-27b", label: "Qwen3 27B" },
        { id: "llama-3.3-70b-versatile", label: "Llama 3.3 70B" },
      ],
    },
    {
      id: "nvidia",
      label: "NVIDIA NIM",
      configured: false,
      models: [
        {
          id: "nvidia/nemotron-3.5-super-vl-120b-a12b",
          label: "Nemotron 3.5 Super VL 120B",
        },
        {
          id: "nvidia/nemotron-3.5-lightning-30b-a3b",
          label: "Nemotron 3.5 Lightning 30B",
        },
      ],
    },
  ],
};

const clone = (value) => JSON.parse(JSON.stringify(value));

function buildLlmConfig(overrides) {
  const config = clone(DEFAULT_LLM_CONFIG);
  if (!overrides) return config;

  if (Array.isArray(overrides.providers)) {
    for (const provider of overrides.providers) {
      const index = config.providers.findIndex(
        (candidate) => candidate.id === provider.id,
      );
      if (index === -1) {
        config.providers.push(clone(provider));
      } else {
        config.providers[index] = {
          ...config.providers[index],
          ...clone(provider),
          models: provider.models
            ? clone(provider.models)
            : config.providers[index].models,
        };
      }
    }
  }

  if (overrides.provider) {
    config.provider = overrides.provider;
    if (!overrides.model) {
      config.model =
        config.providers.find((provider) => provider.id === overrides.provider)
          ?.models?.[0]?.id || "";
    }
  }
  if (overrides.model) config.model = overrides.model;

  return config;
}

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
  const llmRequests = [];
  const metricsModels = [];
  const llmConfig = buildLlmConfig(options.llmConfig);

  await page.route("**/api/config", (route) => {
    if (route.request().method() !== "GET") return route.fallback();
    return route.fulfill({ json: llmConfig });
  });
  await page.route("**/api/config/llm", (route) => {
    const body = route.request().postDataJSON() || {};
    llmRequests.push(body);

    const provider = llmConfig.providers.find(
      (candidate) => candidate.id === body.provider,
    );
    if (!provider || !provider.models.some((model) => model.id === body.model)) {
      return route.fulfill({
        status: 400,
        json: { detail: "Invalid LLM provider or model." },
      });
    }
    if (!provider.configured) {
      return route.fulfill({
        status: 409,
        json: { detail: "LLM provider is not configured." },
      });
    }

    llmConfig.provider = provider.id;
    llmConfig.model = body.model;
    return route.fulfill({ json: llmConfig });
  });
  await page.route("**/api/metrics", (route) => {
    metricsModels.push(llmConfig.model);
    return route.fulfill({
      json: {
        uptime: 1,
        vectors: 1,
        pdfs: 1,
        model: llmConfig.model,
      },
    });
  });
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

  chatBodies.llmConfig = llmConfig;
  chatBodies.llmRequests = llmRequests;
  chatBodies.metricsModels = metricsModels;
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
