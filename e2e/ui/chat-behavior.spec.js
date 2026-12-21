import { test, expect } from "@playwright/test";
import { MODE_SELECTOR, mockBackend, openApp, send } from "../helpers/ui.js";

test("new chat isolates conversation and request chat ids", async ({ page }) => {
  const requests = await mockBackend(page);
  await openApp(page);
  await send(page, "Question in the first chat");
  await expect(page.locator(".message-bubble.assistant").last()).toContainText("DermFuse");

  await page.getByRole("button", { name: /New Chat/ }).click();
  await expect(page.locator(".message-bubble.user")).toHaveCount(0);
  await expect(page.locator(".message-bubble.assistant")).toHaveCount(1);
  await expect(page.locator(".message-bubble.assistant")).toContainText(
    "Ready! Upload a new PDF or talk to the Agent.",
  );
  await send(page, "Question in the second chat");
  await expect(page.locator(".message-bubble.user")).toHaveText("Question in the second chat");

  expect(requests).toHaveLength(2);
  expect(requests[0].chat_id).not.toBe(requests[1].chat_id);
  expect(requests[1].chat_history).not.toContain("Question in the first chat");
  await page.locator(".session-item", { hasText: "First chat title" }).click();
  await expect(page.locator(".message-bubble.user")).toHaveText("Question in the first chat");
});

for (const mode of ["naive", "advanced", "agentic"]) {
  test(`mode selector sends ${mode}`, async ({ page }) => {
    const requests = await mockBackend(page);
    await openApp(page);
    await page.locator(MODE_SELECTOR).selectOption(mode);
    await send(page, `Use ${mode}`);
    await expect.poll(() => requests.length).toBe(1);
    expect(requests[0].mode).toBe(mode);
    expect(requests[0].search_mode).toBe("pdf");
  });
}

test("stop aborts an in-flight chat without appending an answer", async ({ page }) => {
  await mockBackend(page, { holdChat: true });
  await openApp(page);
  const aborted = page.waitForEvent("requestfailed", {
    predicate: (request) =>
      new URL(request.url()).pathname === "/api/chat" &&
      request.failure()?.errorText === "net::ERR_ABORTED",
  });
  await send(page, "Abort this request");

  const stop = page.getByRole("button", { name: /stop/i }).last();
  await expect(stop).toBeVisible();
  await stop.click();
  expect((await aborted).failure()?.errorText).toBe("net::ERR_ABORTED");
  await expect(stop).toBeHidden();
  await expect(page.locator(".loading-indicator")).toHaveCount(0);
  await expect(page.getByRole("textbox")).toBeEnabled();
  await expect(page.locator(".message-bubble.assistant")).toHaveCount(1);
  await expect(page.locator(".message-bubble.assistant").last()).not.toContainText("DermFuse");
  await expect(page.locator(".message-bubble.assistant").last()).not.toContainText("API Error");
});

test("pending chat blocks a second send until its first request is stopped", async ({ page }) => {
  const requests = await mockBackend(page, { holdChat: true });
  await openApp(page);
  const sendButton = page.getByRole("button", { name: "Send", exact: true });
  const stop = page.getByRole("button", { name: /stop/i }).last();
  const aborted = page.waitForEvent("requestfailed", {
    predicate: (request) =>
      new URL(request.url()).pathname === "/api/chat" &&
      request.failure()?.errorText === "net::ERR_ABORTED",
  });

  await send(page, "Hold the first request");
  await expect.poll(() => requests.length).toBe(1);
  await expect(page.locator(".loading-indicator")).toBeVisible();
  await expect(sendButton).toBeDisabled();
  await expect(stop).toBeVisible();

  const composer = page.getByRole("textbox");
  await composer.fill("This must not start a second request");
  await composer.press("Enter");
  await sendButton.click({ force: true });
  await page.waitForTimeout(100);
  expect(requests).toHaveLength(1);
  await expect(page.locator(".message-bubble.user")).toHaveCount(1);

  await stop.click();
  expect((await aborted).failure()?.errorText).toBe("net::ERR_ABORTED");
  await expect(page.locator(".loading-indicator")).toHaveCount(0);
  await expect(stop).toHaveCount(0);
  await expect(composer).toBeEnabled();
  await expect(composer).toHaveValue("This must not start a second request");
  await expect(page.locator(".message-bubble.assistant")).toHaveCount(1);
  await expect(page.locator(".message-bubble.assistant").last()).not.toContainText("DermFuse");
  await expect(page.locator(".message-bubble.assistant").last()).not.toContainText("API Error");
});

test("non-cancellable vision work does not show Stop and recovers after completion", async ({ page }) => {
  await mockBackend(page);
  let releaseVision;
  const visionPending = new Promise((resolve) => { releaseVision = resolve; });
  await page.route("**/api/vision", async (route) => {
    await visionPending;
    await route.fulfill({ json: { answer: "Mock chart analysis." } });
  });
  await openApp(page);
  await page.locator('input[type="file"][accept="image/*"]').setInputFiles({
    name: "chart.png",
    mimeType: "image/png",
    buffer: Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9WlSgAAAAASUVORK5CYII=",
      "base64",
    ),
  });

  await expect(page.locator(".loading-indicator")).toBeVisible();
  await expect(page.getByRole("button", { name: /stop/i })).toHaveCount(0);
  releaseVision();
  await expect(page.locator(".message-bubble.assistant").last()).toContainText("Mock chart analysis.");
  await expect(page.locator(".loading-indicator")).toHaveCount(0);
  await expect(page.getByRole("textbox")).toBeEnabled();
});

test("stop during typewriter shows the complete answer", async ({ page }) => {
  const answer = Array.from({ length: 80 }, (_, i) => `Sentence ${i}: DermFuse evidence.`).join(" ");
  await mockBackend(page, { chatResponse: { answer } });
  await openApp(page);
  await send(page, "Animate the answer");
  const message = page.locator(".message-bubble.assistant").last();
  const stop = page.getByRole("button", { name: /stop generation/i });
  await expect(stop).toBeVisible();
  await expect(message).not.toContainText("Sentence 79");
  await stop.click();
  await expect(message).toContainText(answer);
  await expect(stop).toHaveCount(0);
});
