import { test, expect } from "@playwright/test";
import { mockBackend, openApp, send } from "../helpers/ui.js";

test("chrome uses SVG icons and no emoji in buttons, headings, or status labels", async ({ page }) => {
  await mockBackend(page);
  await openApp(page);
  // Exclude answer/user content: this contract is for application chrome only.
  const chrome = page.locator("button, h1, h2, h3, select, [role='status'], .sidebar-title, .loading-indicator");
  const violations = await chrome.evaluateAll((elements) => {
    const emoji = /[\u{1F1E6}-\u{1F1FF}\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{FE0F}]/u;
    return elements.flatMap((element) => {
      const text = element.innerText || element.textContent || "";
      const badText = emoji.test(text) ? { type: "emoji", text } : null;
      const isIconControl =
        element.matches("button") &&
        (element.querySelector("svg") ||
          /attach|voice|send|stop|new chat|jump|settings/i.test(text) ||
          /attach|voice|send|stop|new chat|jump|settings/i.test(element.getAttribute("aria-label") || element.getAttribute("title") || ""));
      const missingSvg = isIconControl && !element.querySelector("svg")
        ? { type: "missing SVG", text: text || element.getAttribute("title") }
        : null;
      return [badText, missingSvg].filter(Boolean);
    });
  });
  expect(violations).toEqual([]);
});

for (const [label, width, height] of [
  ["mobile", 390, 844],
  ["desktop", 1440, 900],
]) {
  test(`${label} layout has no horizontal overflow`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await mockBackend(page);
    await openApp(page);
    await send(page, "Check responsive layout");
    await expect(page.locator(".message-bubble.assistant").last()).toContainText("DermFuse");
    const overflow = await page.evaluate(() => ({
      viewport: document.documentElement.clientWidth,
      document: document.documentElement.scrollWidth,
      body: document.body.scrollWidth,
    }));
    expect(overflow.document).toBeLessThanOrEqual(overflow.viewport + 1);
    expect(overflow.body).toBeLessThanOrEqual(overflow.viewport + 1);
  });
}
