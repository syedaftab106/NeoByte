import { expect, test, type Page } from "./offline";
import { mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const screenshots = process.env.NEOBYTE_QA_DIR ?? join(tmpdir(), "neobyte-visual-checks");
const widths = [320, 360, 390, 430, 680, 681, 720, 768, 800, 1024, 1280, 1440, 1920];

async function chooseTheme(page: Page, theme: "Light" | "Dark") {
  await page.getByRole("button", { name: "Preferences", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Preferences" });
  await dialog.getByRole("button", { name: theme, exact: true }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
  await dialog.getByRole("button", { name: "Close preferences" }).click();
}

async function expectNoHorizontalOverflow(page: Page, width: number) {
  const dimensions = await page.evaluate(() => ({
    document: Math.max(document.documentElement.scrollWidth, document.body.scrollWidth),
    composerRight: document.querySelector(".composer-wrap")?.getBoundingClientRect().right ?? 0,
  }));
  expect(dimensions.document, `document overflow at ${width}px`).toBeLessThanOrEqual(width);
  expect(dimensions.composerRight, `composer overflow at ${width}px`).toBeLessThanOrEqual(width + 1);
}

test("campus start stays usable at requested widths in both themes", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("/");
  await expect(page.getByRole("heading", { name: /what would you like to know about JNNCE/i })).toBeVisible();
  await expect(page.locator(".topbar-title-app")).toHaveText("JNNCE Campus Assistant");
  await expect(page.locator(".assistant-home-copy")).toHaveCSS("opacity", "1");

  for (const theme of ["Dark", "Light"] as const) {
    await chooseTheme(page, theme);
    const faviconTheme = theme.toLowerCase();
    await expect(page.locator("#neobyte-favicon-16")).toHaveAttribute("href", new RegExp(`neobyte-favicon-${faviconTheme}-16\\.png`));
    await expect(page.locator("#neobyte-favicon-32")).toHaveAttribute("href", new RegExp(`neobyte-favicon-${faviconTheme}-32\\.png`));
    await page.reload();
    await expect(page.locator("html")).toHaveAttribute("data-theme", faviconTheme);
    await expect(page.locator("#neobyte-favicon-32")).toHaveAttribute("href", new RegExp(`neobyte-favicon-${faviconTheme}-32\\.png`));
    for (const width of widths) {
      await page.setViewportSize({ width, height: width <= 680 ? 844 : 960 });
      await expect(page.locator(".composer")).toBeVisible();
      await expectNoHorizontalOverflow(page, width);
      if (width <= 680) {
        await expect(page.locator(".topbar-brand")).toHaveCount(0);
        await expect(page.locator(".topbar-title-app")).toBeVisible();
      } else {
        const brand = page.locator(".sidebar-brand");
        await expect(brand).toBeVisible();
        await expect(brand.locator(`.neobyte-logo-image-${theme.toLowerCase()}:visible`)).toHaveCount(1);
        await expect(brand.locator(".neobyte-logo-view-full")).toBeVisible();
      }

      if (width <= 680) {
        const menu = page.getByRole("button", { name: "Open navigation" });
        await menu.click();
        await expect(page.locator(".sidebar").getByRole("button", { name: "Close navigation" })).toBeFocused();
        await expect(page.locator(".sidebar")).toHaveCSS("visibility", "visible");
        await expect(page.locator(`.sidebar-brand .neobyte-logo-image-${theme.toLowerCase()}:visible`)).toHaveCount(1);
        await page.keyboard.press("Escape");
        await expect(menu).toBeFocused();
        await expect(page.locator(".sidebar")).toHaveCSS("visibility", "hidden");
        await expect(page.locator(".topbar-brand")).toHaveCount(0);
      }

      if (width === 1440 && theme === "Dark") {
        await mkdir(screenshots, { recursive: true });
        await page.screenshot({ path: join(screenshots, "redesign-desktop-dark.png"), fullPage: false });
      }
      if (width === 320 && theme === "Dark") {
        await mkdir(screenshots, { recursive: true });
        await page.screenshot({ path: join(screenshots, "redesign-mobile-compact-dark.png"), fullPage: false });
      }
      if (width === 390 && theme === "Light") {
        await mkdir(screenshots, { recursive: true });
        await page.screenshot({ path: join(screenshots, "redesign-mobile-light.png"), fullPage: false });
      }
    }
  }

  await page.setViewportSize({ width: 844, height: 390 });
  await expect(page.locator(".sidebar-brand .neobyte-logo-view-full")).toBeVisible();
  await expectNoHorizontalOverflow(page, 844);
});

const record = {
  id: "admissions-programmes",
  title: "JNNCE programmes and admissions",
  category: "admissions",
  data_as_of: "2026-04-01",
  source: "https://jnnce.ac.in/",
  content: "Published programme information. Confirm current requirements with the college.",
  details: {},
};

const admissions = {
  data_as_of: "2026-04-01",
  programmes: [{ name: "Electrical and Electronics Engineering", intake: 60 }],
  records: { programmes: record, eligibility: record, fees: record, documents: record, contacts: record },
};

test("admissions and About Us layouts remain navigable with campus data", async ({ page }) => {
  const key = "neobyte-admissions-checklists-v1";
  await page.addInitScript((storageKey) => localStorage.setItem(storageKey, "{incomplete"), key);
  await page.route("**/api/v1/campus/journeys", (route) => route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      undergraduate: admissions,
      postgraduate: { ...admissions, programmes: [] },
      eee: {},
      about: {
        description: "NeoByte helps the JNNCE community find campus information.",
        creators: ["Demo Member 1", "Demo Member 2", "Demo Member 3", "Demo Member 4"],
        guide: "Demo Guide, Assistant Professor",
        department: "EEE — Electrical & Electronics Engineering",
        batch: "2027",
      },
    }),
  }));
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("/");
  await page.getByRole("complementary", { name: "Conversation navigation" }).getByRole("button", { name: "Plan with Neo" }).click();
  await expect(page.getByRole("heading", { name: "Plan with Neo" })).toBeVisible();
  await expect(page.getByText(/checklist could not be saved/i)).toBeVisible();
  expect(await page.evaluate((storageKey) => localStorage.getItem(storageKey), key)).toBe("{incomplete");

  for (const width of [390, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: width <= 680 ? 844 : 960 });
    await expectNoHorizontalOverflow(page, width);
    await expect(page.locator(".admissions-fields select").first()).toBeVisible();
  }

  const sidebar = page.getByRole("complementary", { name: "Conversation navigation" });
  await sidebar.getByRole("button", { name: /Campus start/ }).click();
  await sidebar.getByRole("button", { name: "About Us", exact: true }).click();
  await expect(page.getByRole("heading", { name: "About Us" })).toBeVisible();
  await expect(page.locator(".about-page .neobyte-logo")).toHaveCount(0);
  await expect(page.locator(".composer-wrap")).toHaveCount(0);
  await expect(page.getByText("Demo Member 3", { exact: true })).toBeVisible();
  await expect.poll(() => page.locator(".about-page").evaluate((element) => getComputedStyle(element).opacity)).toBe("1");
  await expectNoHorizontalOverflow(page, 1440);
  await mkdir(screenshots, { recursive: true });
  await page.screenshot({ path: join(screenshots, "about-desktop.png"), fullPage: false });
});

test("chat presentation preserves Markdown, evidence, voice controls, and saved history", async ({ page }) => {
  await page.route("**/api/v1/chat", (route) => route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      answer: "## EEE overview\n\nThe programme combines **electrical engineering** with electronics.\n\n- Power systems\n- Control systems",
      sources: ["https://jnnce.ac.in/jnndemo/depteee.html"],
      source_details: [{
        url: "https://jnnce.ac.in/jnndemo/depteee.html",
        title: "EEE department profile",
        domain: "jnnce.ac.in",
        status: "available",
        excerpt: "Electrical and Electronics Engineering department profile.",
        data_as_of: "2026-04-01",
      }],
      retrieved_count: 1,
      selected_count: 1,
    }),
  }));
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("/");
  await page.getByLabel("Message Neo").fill("What does the EEE programme cover?");
  await page.getByLabel("Message Neo").press("Enter");

  const assistantMessage = page.locator(".message-assistant").last();
  await expect(assistantMessage.getByRole("heading", { name: "EEE overview" })).toBeVisible();
  await expect(assistantMessage.locator(".message-markdown strong")).toHaveText("electrical engineering");
  await expect(assistantMessage.locator(".message-markdown li")).toHaveCount(2);
  await assistantMessage.locator(".source-details summary").click();
  await expect(assistantMessage.getByRole("link", { name: /EEE department profile/ })).toBeVisible();
  await expect(assistantMessage.getByRole("button", { name: "Copy response" })).toBeVisible();
  await expect(assistantMessage.getByRole("button", { name: "Read response aloud" })).toBeVisible();
  await expect(assistantMessage.getByRole("button", { name: "Regenerate response" })).toBeVisible();

  await page.setViewportSize({ width: 360, height: 844 });
  await expectNoHorizontalOverflow(page, 360);
  await page.getByRole("button", { name: "Voice", exact: true }).click();
  await expect(page.getByLabel("Message Neo")).toHaveAttribute("placeholder", "Message Neo or start a voice conversation…");
  await expect(page.getByRole("button", { name: "Start voice input" })).toBeVisible();
  await page.getByRole("button", { name: "Text", exact: true }).click();
  await expect(page.getByLabel("Message Neo")).toHaveAttribute("placeholder", "Ask Neo anything…");

  await page.getByRole("button", { name: "Open navigation" }).click();
  const mobileSidebar = page.getByRole("complementary", { name: "Conversation navigation" });
  await mobileSidebar.getByRole("button", { name: "New conversation" }).click();
  await expect(page.getByRole("heading", { name: /what would you like to know about JNNCE/i })).toBeVisible();
  const sidebar = page.getByRole("complementary", { name: "Conversation navigation" });
  await expect(sidebar.getByText("What does the EEE programme cover?", { exact: true })).toBeVisible();
  await page.reload();
  await page.getByRole("button", { name: "Open navigation" }).click();
  await expect(page.getByRole("complementary", { name: "Conversation navigation" }).getByText("What does the EEE programme cover?", { exact: true })).toBeVisible();
});
