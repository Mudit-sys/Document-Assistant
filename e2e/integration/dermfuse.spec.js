import { test, expect } from "@playwright/test";
import { existsSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import path from "node:path";
import { MODE_SELECTOR, PDF_INPUT } from "../helpers/ui.js";

const PDF_PATH = process.env.E2E_PDF_PATH || "C:\\Users\\mudit\\Downloads\\DermFuse-Report (1).pdf";
const QUESTION = "Which two image backbone models does DermFuse compare?";
const FALLBACK = "I don't know based on the provided documents.";

test("uploaded DermFuse PDF answers correctly with citations in every RAG mode", async ({ page }, testInfo) => {
  test.skip(!existsSync(PDF_PATH), `Set E2E_PDF_PATH to a readable DermFuse PDF; not found: ${PDF_PATH}`);
  const pdfName = path.basename(PDF_PATH);
  await page.goto("/");
  await expect(page.getByRole("textbox")).toBeVisible();

  // This setting persists across modes and prevents a web answer/citation from
  // hiding a document-retrieval failure.
  await page.locator(MODE_SELECTOR).selectOption("agentic");
  await page.getByLabel("Web fallback").uncheck();

  const uploadResponse = page.waitForResponse(
    (response) => response.url().endsWith("/api/upload") && response.request().method() === "POST",
    { timeout: 300_000 },
  );
  await page.locator(PDF_INPUT).setInputFiles(PDF_PATH);
  await expect(page.locator(".attachment-name")).toHaveText(pdfName);
  await page.getByRole("button", { name: "Send", exact: true }).click();
  expect((await uploadResponse).status()).toBe(200);
  await expect(page.locator(".message-bubble.assistant").filter({ hasText: "Success!" }).last())
    .toContainText(pdfName, { timeout: 300_000 });

  const failures = [];
  for (const mode of ["naive", "advanced", "agentic"]) {
    await page.locator(MODE_SELECTOR).selectOption(mode);
    await page.getByRole("textbox").fill(QUESTION);
    const responsePromise = page.waitForResponse(
      (response) =>
        response.url().endsWith("/api/chat") &&
        response.request().method() === "POST" &&
        response.request().postDataJSON()?.mode === mode,
      { timeout: 300_000 },
    );
    await page.getByRole("button", { name: "Send", exact: true }).click();
    const response = await responsePromise;
    const raw = await response.text();
    const outputPath = testInfo.outputPath(`api-chat-${mode}.json`);
    await writeFile(outputPath, raw, "utf8");
    await testInfo.attach(`api-chat-${mode}`, { path: outputPath, contentType: "application/json" });

    const modeFailures = [];
    if (response.status() !== 200) modeFailures.push(`HTTP ${response.status()}`);
    let body;
    try {
      body = JSON.parse(raw);
    } catch {
      modeFailures.push("response was not JSON");
    }
    if (body) {
      const answer = typeof body.answer === "string" ? body.answer.trim() : "";
      if (!answer) modeFailures.push("empty answer");
      if (answer === FALLBACK) modeFailures.push("exact fallback answer");
      if (!/efficientnet\s*[-\u2010-\u2015]\s*b0/i.test(answer)) {
        modeFailures.push("missing EfficientNet-B0");
      }
      if (!/deit\s*[-\u2010-\u2015]\s*small/i.test(answer)) {
        modeFailures.push("missing DeiT-Small");
      }
      const references = [...(body.citations || []), ...(body.sources || [])]
        .map((item) => item.source_file || item.source || item.filename || "")
        .filter(Boolean);
      if (!references.some((source) => source.toLowerCase().includes(pdfName.toLowerCase()))) {
        modeFailures.push(`no citation to ${pdfName}`);
      }
    }
    if (modeFailures.length) failures.push(`${mode}: ${modeFailures.join("; ")} (saved ${outputPath})`);
  }
  expect(failures, "All mode responses were saved before reporting failures").toEqual([]);
});
