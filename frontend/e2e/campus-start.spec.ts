import { expect, test } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const screenshots = process.env.NEOBYTE_QA_DIR ?? join(tmpdir(), "neobyte-visual-checks");

test("desktop campus start exposes the main journeys and labeled navigation", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 960 });
  const runtimeErrors: string[] = [];
  page.on("pageerror", (error) => runtimeErrors.push(error.message));
  await page.goto("/");

  await expect(page.getByRole("heading", { name: /find your place|welcome/i })).toBeVisible();
  await expect.poll(() => page.locator(".chat-area").evaluate((area) => area.scrollTop)).toBe(0);
  const desktopHeading = await page.getByRole("heading", { name: /find your place|welcome/i }).boundingBox();
  const desktopHeader = await page.locator(".topbar").boundingBox();
  expect(desktopHeading?.y).toBeGreaterThanOrEqual((desktopHeader?.y ?? 0) + (desktopHeader?.height ?? 0));
  await expect(page.getByRole("button", { name: "Collapse sidebar" })).toBeVisible();
  const sidebar = page.getByRole("complementary", { name: "Conversation navigation" });
  await expect(sidebar.getByRole("button", { name: /Plan with Neo/ })).toBeVisible();
  await expect(sidebar.getByRole("navigation", { name: "Campus journeys" }).getByRole("button", { name: /Explore EEE/ })).toBeVisible();
  await expect(sidebar.getByRole("button", { name: "Preferences", exact: true })).toBeVisible();
  await expect(sidebar.getByRole("button", { name: "About Us", exact: true })).toBeVisible();
  await expect.poll(async () => (await sidebar.boundingBox())?.width ?? 0).toBeGreaterThan(200);

  await page.getByRole("button", { name: "Collapse sidebar" }).click();
  await expect(page.getByRole("button", { name: "Expand sidebar" })).toHaveAttribute("aria-expanded", "false");
  await page.getByRole("button", { name: "Expand sidebar" }).click();
  await expect(page.getByRole("button", { name: "Collapse sidebar" })).toHaveAttribute("aria-expanded", "true");
  await expect.poll(async () => (await sidebar.boundingBox())?.width ?? 0).toBeGreaterThan(200);
  await expect(page.locator(".campus-home")).toHaveCSS("opacity", "1");
  expect(runtimeErrors).toEqual([]);

  await mkdir(screenshots, { recursive: true });
  await page.screenshot({ path: join(screenshots, "desktop.png"), fullPage: false });
});

test("mobile campus start reflows and the navigation drawer opens and dismisses", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");

  await expect(page.getByRole("heading", { name: /find your place|welcome/i })).toBeVisible();
  await expect.poll(() => page.locator(".chat-area").evaluate((area) => area.scrollTop)).toBe(0);
  const mobileHeading = await page.getByRole("heading", { name: /find your place|welcome/i }).boundingBox();
  const mobileHeader = await page.locator(".topbar").boundingBox();
  expect(mobileHeading?.y).toBeGreaterThanOrEqual((mobileHeader?.y ?? 0) + (mobileHeader?.height ?? 0));
  await expect(page.locator(".mobile-scrim")).toBeHidden();
  await expect(page.locator(".campus-home")).toHaveCSS("opacity", "1");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await mkdir(screenshots, { recursive: true });
  await page.screenshot({ path: join(screenshots, "mobile.png"), fullPage: false });

  await page.getByRole("button", { name: "Open navigation" }).click();
  const drawer = page.getByRole("complementary", { name: "Conversation navigation" });
  await expect(drawer.getByRole("navigation", { name: "Campus journeys" })).toBeVisible();
  await expect(drawer).toHaveCSS("transform", "matrix(1, 0, 0, 1, 0, 0)");
  expect((await drawer.boundingBox())?.width).toBeGreaterThan(240);
  await page.screenshot({ path: join(screenshots, "mobile-navigation.png"), fullPage: false });
  await page.locator(".mobile-scrim").click({ position: { x: 350, y: 10 } });
  await expect(page.getByRole("button", { name: "Open navigation" })).toHaveAttribute("aria-expanded", "false");

  await page.getByRole("button", { name: "Open navigation" }).click();
  await page.getByRole("button", { name: "Campus start" }).click();
  await expect(page.getByRole("button", { name: "Open navigation" })).toHaveAttribute("aria-expanded", "false");
});

test("reduced-motion preference removes card movement", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/");

  const card = page.locator(".journey-card").first();
  await expect(card).toBeVisible();
  await card.hover();
  await expect.poll(() => card.evaluate((element) => getComputedStyle(element).transform)).toBe("none");
});
