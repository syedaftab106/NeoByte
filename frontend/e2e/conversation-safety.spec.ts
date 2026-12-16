import { expect, test, type Page } from "./offline";

const chatEndpoint = "**/api/v1/chat";
const reply = { answer: "Mock answer", sources: [], retrieved_count: 0, selected_count: 0 };

async function ask(page: Page, question: string) {
  const composer = page.getByLabel("Message Neo");
  await composer.fill(question);
  await composer.press("Enter");
}

test("switching chats cancels queued follow-ups and isolates the next request", async ({ page }) => {
  const requests: { question: string; history: unknown[] }[] = [];
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  await page.route(chatEndpoint, async (route) => {
    requests.push(route.request().postDataJSON());
    if (requests.length === 1) await pending;
    await route.fulfill({ json: reply });
  });
  await page.goto("/");
  await ask(page, "First chat");
  await expect.poll(() => requests.length).toBe(1);
  await ask(page, "Queued in first chat");
  await page.getByRole("button", { name: "New conversation" }).click();
  release();
  await ask(page, "Second chat");
  await expect(page.locator(".message-assistant")).toHaveCount(1);
  expect(requests.map(({ question }) => question)).toEqual(["First chat", "Second chat"]);
  expect(requests[1].history).toEqual([]);
});

test("a stalled request cannot keep kiosk data open past the idle warning", async ({ page }) => {
  await page.clock.install();
  await page.route(chatEndpoint, () => {});
  await page.goto("/");
  await page.getByRole("button", { name: "Campus kiosk" }).click();
  await ask(page, "Temporary question");
  await expect(page.locator(".message-user")).toContainText("Temporary question");
  await page.clock.fastForward(181_000);
  await expect(page.getByRole("alertdialog")).toBeVisible();
  await page.clock.fastForward(21_000);
  await expect(page.getByRole("alertdialog")).toBeHidden();
  await expect(page.locator(".message-user")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Start voice input" })).toBeEnabled();
  await page.getByRole("button", { name: "Exit kiosk" }).click();
  await expect(page.getByText("Temporary question", { exact: true })).toHaveCount(0);
  expect(await page.evaluate(() => localStorage.getItem("jnnce-assistant-v1"))).not.toContain("Temporary question");
});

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
