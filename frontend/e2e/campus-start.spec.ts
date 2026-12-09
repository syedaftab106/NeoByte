import { expect, test } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const screenshots = process.env.NEOBYTE_QA_DIR ?? join(tmpdir(), "neobyte-visual-checks");

test("desktop assistant home and collapsed navigation remain usable", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 960 });
  const runtimeErrors: string[] = [];
  page.on("pageerror", (error) => runtimeErrors.push(error.message));
  await page.goto("/");

  await expect(page.getByRole("heading", { name: /what would you like to know about JNNCE/i })).toBeVisible();
  await expect.poll(() => page.locator(".chat-area").evaluate((area) => area.scrollTop)).toBe(0);
  const desktopHeading = await page.getByRole("heading", { name: /what would you like to know about JNNCE/i }).boundingBox();
  const desktopHeader = await page.locator(".topbar").boundingBox();
  expect(desktopHeading?.y).toBeGreaterThanOrEqual((desktopHeader?.y ?? 0) + (desktopHeader?.height ?? 0));
  const sidebar = page.getByRole("complementary", { name: "Conversation navigation" });
  await expect(page.locator(".desktop-sidebar-toggle")).toHaveCount(0);
  await expect(page.locator(".topbar-brand")).toHaveCount(0);
  await expect(page.locator(".topbar-title-app")).toHaveText("JNNCE Campus Assistant");
  await expect(sidebar.getByRole("button", { name: "Close sidebar" })).toBeVisible();
  await expect(sidebar.getByRole("button", { name: /Plan with Neo/ })).toBeVisible();
  await expect(sidebar.getByRole("navigation", { name: "Campus journeys" }).getByRole("button", { name: /Explore EEE/ })).toBeVisible();
  await expect(sidebar.getByRole("button", { name: "Preferences", exact: true })).toBeVisible();
  await expect(sidebar.getByRole("button", { name: "About Us", exact: true })).toBeVisible();
  await expect.poll(async () => (await sidebar.boundingBox())?.width ?? 0).toBeGreaterThan(200);
  await expect(page.locator(".sidebar-brand .neobyte-logo-view-full")).toBeVisible();
  await expect(sidebar.locator(".campus-nav-index")).toHaveCount(0);
  await expect(sidebar.locator(".campus-sidebar-nav button .icon")).toHaveCount(4);
  await expect(sidebar.locator(".user-chip")).toHaveCount(0);
  await expect(sidebar.getByRole("button", { name: "Campus kiosk" })).toBeVisible();
  for (let toggle = 0; toggle < 2; toggle += 1) {
    await sidebar.getByRole("button", { name: "Close sidebar" }).click();
    await expect.poll(async () => (await sidebar.boundingBox())?.width ?? 0).toBeLessThan(80);
    await expect(page.locator(".sidebar-brand .neobyte-logo-view-symbol")).toBeVisible();
    await expect(sidebar.getByRole("button", { name: "Close sidebar" })).toBeHidden();
    await expect(page.getByRole("button", { name: "Open sidebar" })).toBeFocused();
    await page.getByRole("button", { name: "Open sidebar" }).click();
    await expect(page.locator(".sidebar-brand .neobyte-logo-view-full")).toBeVisible();
  }
  await expect(page.locator("#neobyte-favicon-32")).toHaveAttribute("href", /neobyte-favicon-(light|dark)-32\.png/);

  await sidebar.getByRole("button", { name: "Close sidebar" }).click();
  await expect.poll(async () => (await sidebar.boundingBox())?.width ?? 0).toBeLessThan(80);
  await expect(page.locator(".sidebar-brand .neobyte-logo-view-symbol")).toBeVisible();
  await expect(page.locator(".topbar-brand")).toHaveCount(0);
  await mkdir(screenshots, { recursive: true });
  await page.screenshot({ path: join(screenshots, "desktop-sidebar-collapsed.png"), fullPage: false });
  await page.getByRole("button", { name: "Open sidebar" }).click();
  await expect.poll(async () => (await sidebar.boundingBox())?.width ?? 0).toBeGreaterThan(200);
  await expect(page.locator(".sidebar-brand .neobyte-logo-view-full")).toBeVisible();
  await expect(sidebar.getByRole("button", { name: "Close sidebar" })).toBeVisible();
  await expect(page.locator(".topbar-brand")).toHaveCount(0);
  await expect(page.locator(".assistant-home-copy")).toHaveCSS("opacity", "1");
  expect(runtimeErrors).toEqual([]);

  await mkdir(screenshots, { recursive: true });
  await page.screenshot({ path: join(screenshots, "desktop.png"), fullPage: false });
});

test("mobile campus start reflows and the navigation drawer opens and dismisses", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("/");
  await page.getByRole("complementary", { name: "Conversation navigation" }).getByRole("button", { name: "Close sidebar" }).click();
  await page.setViewportSize({ width: 390, height: 844 });

  await expect(page.getByRole("heading", { name: /what would you like to know about JNNCE/i })).toBeVisible();
  await expect.poll(() => page.locator(".chat-area").evaluate((area) => area.scrollTop)).toBe(0);
  const mobileHeading = await page.getByRole("heading", { name: /what would you like to know about JNNCE/i }).boundingBox();
  const mobileHeader = await page.locator(".topbar").boundingBox();
  expect(mobileHeading?.y).toBeGreaterThanOrEqual((mobileHeader?.y ?? 0) + (mobileHeader?.height ?? 0));
  await expect(page.locator(".mobile-scrim")).toBeHidden();
  await expect(page.locator(".assistant-home-copy")).toHaveCSS("opacity", "1");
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

test("Preferences section navigation keeps controls grouped and focused", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/");
  const preferencesButton = page.getByRole("button", { name: "Preferences", exact: true });
  await preferencesButton.click();

  const dialog = page.getByRole("dialog", { name: "Preferences" });
  await expect(dialog.getByRole("heading", { name: "Appearance" })).toBeVisible();
  await expect.poll(() => dialog.evaluate((element) => getComputedStyle(element).opacity)).toBe("1");
  await mkdir(screenshots, { recursive: true });
  await page.screenshot({ path: join(screenshots, "preferences-desktop.png"), fullPage: false });
  for (const [tab, heading] of [["Voice", "Speech service"], ["Conversation", "Conversation"], ["Local history", "Local history"]]) {
    await dialog.getByRole("button", { name: tab, exact: true }).click();
    await expect(dialog.getByRole("heading", { name: heading, exact: true })).toBeVisible();
  }
  await dialog.getByRole("button", { name: "Close preferences" }).click();
  await expect(dialog).toBeHidden();
});

test("reduced-motion preference removes suggestion movement", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/");

  const suggestion = page.locator(".assistant-suggestion").first();
  await expect(suggestion).toBeVisible();
  await suggestion.hover();
  await expect.poll(() => suggestion.evaluate((element) => getComputedStyle(element).transform)).toBe("none");
});

test("header theme control toggles between light and dark", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/");
  const themeButton = page.getByRole("button", { name: /Switch to (light|dark) theme/ });
  const nextTheme = (await themeButton.getAttribute("aria-label"))?.includes("light") ? "light" : "dark";
  await themeButton.click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", nextTheme);
  const returnTheme = nextTheme === "light" ? "dark" : "light";
  await page.getByRole("button", { name: /Switch to (light|dark) theme/ }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", returnTheme);
});

test("kiosk branding is responsive and exit returns focus to the visible home logo", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("/");

  await page.getByRole("button", { name: "Campus kiosk" }).click();
  await expect(page.getByRole("button", { name: "Exit kiosk" })).toBeVisible();
  await expect(page.locator(".kiosk-mode .topbar-brand .neobyte-logo-view-full")).toBeVisible();
  await page.getByRole("button", { name: "Exit kiosk" }).click();
  await expect(page.locator(".sidebar-brand")).toBeFocused();

  await page.getByRole("complementary", { name: "Conversation navigation" }).getByRole("button", { name: "Close sidebar" }).click();
  await page.getByRole("button", { name: "Campus kiosk" }).click();
  await expect(page.getByRole("button", { name: "Exit kiosk" })).toBeVisible();
  await page.getByRole("button", { name: "Exit kiosk" }).click();
  await expect(page.locator(".sidebar-brand")).toBeFocused();
});
