import { test as base } from "@playwright/test";
export { expect, type Page } from "@playwright/test";

// Mocked page routes take precedence. Never forward other requests to a
// configured production API, Vite proxy or third-party service during QA.
export const test = base.extend({
  context: async ({ context, baseURL }, use) => {
    if (!baseURL) throw new Error("The local test server URL is missing.");
    const origin = new URL(baseURL).origin;
    await context.route("**/*", (route) => {
      const url = new URL(route.request().url());
      return url.origin === origin && !url.pathname.startsWith("/api/")
        ? route.continue()
        : route.abort();
    });
    await use(context);
  },
});
