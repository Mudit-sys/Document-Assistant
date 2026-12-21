import { test, expect } from "@playwright/test";
import { mockBackend, openApp, send } from "../helpers/ui.js";

test("scrolling up freezes the viewport during typewriter and offers jump to bottom", async ({ page }) => {
  const longAnswer = Array.from(
    { length: 180 },
    (_, index) => `Evidence paragraph ${index}: DermFuse compares image backbones in detail.`,
  ).join("\n\n");
  await mockBackend(page, { chatResponse: { answer: longAnswer } });
  await page.addInitScript(() => {
    localStorage.setItem(
      "rag_guest_sessions",
      JSON.stringify([
        {
          id: "scroll-session",
          name: "Scroll test",
          messages: [
            { role: "assistant", text: "Earlier answer\n\n".repeat(30) },
          ],
        },
      ]),
    );
  });
  await openApp(page);
  await send(page, "Give a long answer");

  const scroller = page.locator(".messages-container");
  await expect(page.getByRole("button", { name: /stop generation/i })).toBeVisible();
  await expect.poll(() => scroller.evaluate((el) => el.scrollHeight > el.clientHeight)).toBe(true);
  await scroller.hover();
  const beforeWheel = await scroller.evaluate((el) => el.scrollTop);
  await page.mouse.wheel(0, -700);
  const jump = page.getByRole("button", { name: /jump to bottom/i });
  await expect(jump).toBeVisible();
  // Wait for the wheel to move and settle; starting height depends on how
  // much of the mocked answer has rendered before this interaction.
  const scrollTop = await page.waitForFunction((start) => new Promise((resolve) => {
    const el = document.querySelector(".messages-container");
    let last = el.scrollTop;
    let settled = 0;
    const timer = setInterval(() => {
      const current = el.scrollTop;
      settled = current === last ? settled + 1 : 0;
      last = current;
      if (settled >= 10 && current < start) {
        clearInterval(timer);
        resolve(current);
      }
    }, 25);
  }), beforeWheel).then((handle) => handle.jsonValue());
  expect(scrollTop).toBeGreaterThan(0);

  await page.waitForTimeout(700);
  expect(await scroller.evaluate((el) => el.scrollTop)).toBe(scrollTop);
  await expect(jump).toBeVisible();
});
