import { test, expect } from "@playwright/test";
import { mockBackend, openApp, PDF_INPUT } from "../helpers/ui.js";

test("mobile navigation closes by button, Escape, and backdrop", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mockBackend(page);
  await openApp(page);
  const menu = page.getByRole("button", { name: /menu|navigation/i });
  const sidebar = page.locator(".chat-history-sidebar");
  const close = page.getByRole("button", { name: /close sidebar/i });

  await expect(menu).toBeVisible();
  await menu.click();
  await expect(sidebar).toBeInViewport({ ratio: 0.99 });
  await expect(menu).toHaveCount(0);
  await expect(close).toBeVisible();
  await close.click();
  await expect(sidebar).not.toBeInViewport({ ratio: 0.01 });
  await expect(menu).toBeVisible();

  await menu.click();
  await expect(sidebar).toBeInViewport({ ratio: 0.99 });
  await page.keyboard.press("Escape");
  await expect(sidebar).not.toBeInViewport({ ratio: 0.01 });

  await menu.click();
  await expect(sidebar).toBeInViewport({ ratio: 0.99 });
  await page.locator(".sidebar-backdrop").click({ position: { x: 370, y: 400 } });
  await expect(sidebar).not.toBeInViewport({ ratio: 0.01 });

  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(sidebar).toBeInViewport({ ratio: 0.99 });
  await expect(menu).toBeHidden();
  await expect(close).toBeHidden();
});

test("theme toggle overrides OS preference and persists", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "dark" });
  await mockBackend(page);
  await openApp(page);
  const root = page.locator("html");
  const bodyBackground = () =>
    page.evaluate(() => getComputedStyle(document.body).backgroundColor);

  await expect(root).toHaveAttribute("data-theme", "dark");
  expect(await bodyBackground()).toBe("rgb(13, 13, 13)");

  await page.getByRole("button", { name: "Switch to light theme" }).click();
  await expect(root).toHaveAttribute("data-theme", "light");
  expect(await bodyBackground()).toBe("rgb(255, 255, 255)");

  await page.reload();
  await expect(root).toHaveAttribute("data-theme", "light");
  expect(await bodyBackground()).toBe("rgb(255, 255, 255)");

  await page.getByRole("button", { name: "Switch to dark theme" }).click();
  await expect(root).toHaveAttribute("data-theme", "dark");
  expect(await bodyBackground()).toBe("rgb(13, 13, 13)");
});

test("PDF viewer close control uses SVG and no emoji", async ({ page }) => {
  await mockBackend(page);
  await openApp(page);
  await page.locator(PDF_INPUT).setInputFiles({
    name: "tiny.pdf",
    mimeType: "application/pdf",
    buffer: Buffer.from("%PDF-1.4\n%%EOF\n", "utf8"),
  });
  await page.getByRole("button", { name: "Send", exact: true }).click();
  const openViewer = page.getByRole("button", { name: /View Uploaded PDF/i });
  await expect(openViewer).toBeVisible();
  await openViewer.click();

  const close = page.getByRole("button", { name: /Close PDF/i });
  await expect(close).toBeVisible();
  await expect(close.locator("svg")).toBeVisible();
  await expect(close).not.toContainText(/[\u{1F1E6}-\u{1F1FF}\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{FE0F}]/u);
  await close.click();
  await expect(page.getByTitle("PDF Viewer")).toHaveCount(0);
});
