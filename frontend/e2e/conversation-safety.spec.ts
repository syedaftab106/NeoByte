import { expect, test, type Page } from "./offline";

const chatEndpoint = "**/api/v1/chat";
const reply = { answer: "Mock answer", sources: [], retrieved_count: 0, selected_count: 0 };

async function ask(page: Page, question: string) {
  const composer = page.getByLabel("Message Neo");
  await composer.fill(question);
  await composer.press("Enter");
}

test("invalid saved history stays intact while chat remains usable", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("jnnce-assistant-v1", "{incomplete"));
  await page.route(chatEndpoint, (route) => route.fulfill({ json: reply }));
  await page.goto("/");
  await ask(page, "Test question");
  await expect(page.getByText("Mock answer", { exact: true })).toBeVisible();
  expect(await page.evaluate(() => localStorage.getItem("jnnce-assistant-v1"))).toBe("{incomplete");
  await expect(page.getByText(/changes.*not saved/i).first()).toBeVisible();
});

test("mobile drawer keeps focus off the composer and releases it on desktop", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 640 });
  await page.goto("/");
  await page.getByRole("button", { name: "Open navigation" }).click();
  const drawer = page.getByRole("complementary", { name: "Conversation navigation" });
  await expect(drawer.getByRole("button", { name: "Close navigation" })).toBeFocused();
  await expect(page.getByRole("textbox", { name: "Message Neo" })).toHaveCount(0);
  await page.locator("main textarea").evaluate((input) => input.focus());
  await expect(drawer.getByRole("button", { name: "Close navigation" })).toBeFocused();
  await page.setViewportSize({ width: 844, height: 390 });
  await expect(page.getByRole("textbox", { name: "Message Neo" })).toBeVisible();
  await page.getByRole("button", { name: "Preferences" }).click();
  await expect(page.getByRole("dialog", { name: "Preferences" })).toBeVisible();
});
