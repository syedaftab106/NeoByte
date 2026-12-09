# NeoByte AI design and brand system

NeoByte is a JNNCE campus assistant. Its interface uses a quiet, monochrome visual identity, practical navigation, readable answers, and evidence links. The design borrows principles of precision, simplicity, and clear hierarchy from Nothing, Apple, and Notion without copying their layouts, assets, or branded colors.

## Product principles

- Make college information and its sources easy to scan.
- Establish hierarchy through typography, spacing, alignment, and neutral surfaces.
- Keep the existing campus journeys, chat, voice, history, preferences, and kiosk behavior intact.
- Use the NeoByte mark where it helps identify the application; avoid repeating the wordmark in adjacent UI.
- Make the light and dark themes equally legible and consistent.

## Monochrome tokens

| Token | Light | Dark |
| --- | --- | --- |
| Canvas | `#FFFFFF` | `#0A0A0A` |
| Sidebar | `#F6F6F6` | `#111111` |
| Panel | `#F5F5F5` | `#161616` |
| Elevated surface | `#FFFFFF` | `#1C1C1C` |
| Hover | `#EEEEEE` | `#242424` |
| Active | `#E8E8E8` | `#2A2A2A` |
| Border | `#E2E2E2` | `#2B2B2B` |
| Primary text | `#171717` | `#F5F5F5` |
| Secondary text | `#525252` | `#A3A3A3` |
| Muted text | `#6B6B6B` | `#858585` |
| Primary action | `#171717` with white text | `#F5F5F5` with `#0A0A0A` text |
| Brand mark | Black | White |

Functional red and amber may remain for errors, destructive actions, recording, or important freshness warnings. They must not become decorative brand accents, and important states must also have text or icon cues.

Tokens, typography, spacing, responsive breakpoints, and transition values are defined in `frontend/src/styles.css`. The interface uses the installed system sans-serif and monospace stacks; it does not require a remote font.

## Official logo assets

The unchanged source artwork is `frontend/public/brand/neobyte-logo-master.webp`. The source contains a horizontal wordmark on the left and the cube lettermark on the right. The transparent derivatives below are faithful crops and monochrome color variants of those two pieces; they are raster PNGs because a faithful vector trace was not available.

- Full wordmark for light surfaces: `frontend/public/brand/neobyte-full-light.png`
- Full wordmark for dark surfaces: `frontend/public/brand/neobyte-full-dark.png`
- Standalone symbol for light surfaces: `frontend/public/brand/neobyte-symbol-light.png`
- Standalone symbol for dark surfaces: `frontend/public/brand/neobyte-symbol-dark.png`
- Favicon variants: `frontend/public/brand/neobyte-favicon-{light|dark}-{16|32}.png`

The visible artwork keeps its original proportions. Transparent padding around each crop is approximately 12 source pixels to provide a consistent optical clear space. Do not recolor via CSS filters, stretch, crop further, add a background badge, or modify the master artwork.

## Logo component and placement

`frontend/src/NeoByteLogo.tsx` centralizes asset paths, theme variants, accessibility, and the full/symbol/responsive variants. The responsive variant includes both pieces of artwork; CSS must explicitly show only one to prevent duplicate marks.

| Application state | Treatment |
| --- | --- |
| Desktop, sidebar expanded | Clickable full wordmark at the top of the sidebar; no duplicate wordmark in the main header. |
| Desktop, sidebar collapsed | Clickable symbol in the persistent icon rail opens the sidebar; there is no separate open-sidebar control. |
| Mobile, drawer closed | The topbar navigation button opens the drawer; the app name remains in the topbar. |
| Mobile, drawer open | The full wordmark appears in the drawer with a close control and dismissible backdrop. |
| Public kiosk | Responsive wordmark in the kiosk header. |
| Assistant message | Small standalone mark in the existing assistant avatar position. |
| Sidebar account identity | Small standalone mark beside the existing Neo label. |
| About Us | No extra logo in the page body; the shared sidebar/header already identifies the app. |
| Browser tab | Standalone symbol favicon, selected to match the app theme. |

When the desktop sidebar is collapsed, clicking its logo symbol expands it. When expanded, clicking the full wordmark navigates to Campus start; the expanded sidebar has a close control. On mobile, the topbar navigation button opens the drawer. The logo is not repeated in the assistant landing content, About Us, journey cards, suggested questions, or answer content.

## Navigation and utility pages

- Keep navigation on a persistent 68 px desktop icon rail when collapsed. Preserve descriptive labels and tooltips for icon-only controls.
- Keep the mobile drawer independent of the saved desktop collapse state. Close it after a destination is chosen, and retain the dismissible backdrop and Escape handling.
- Keep Preferences directly before About Us in the sidebar. Present Preferences as a modal with a fixed section list for General, Voice, Conversation, and Local history; on mobile, the section list becomes a horizontal scroller.
- Use a concise, composer-led Campus start page with a few optional suggested questions. Campus kiosk stays available as a separate sidebar destination.
- Treat About Us as a reference page. Reuse the shared app shell without adding a second logo or a chat composer to that page.
- Keep preference controls, saved conversation data, kiosk behavior, assistant behavior, and backend processing unchanged while adjusting navigation presentation.

## Theme synchronization

An early script in `frontend/index.html` reads the saved theme before the application renders, sets the document theme and browser chrome color, and selects the matching favicon. `App.tsx` keeps the favicon and browser chrome synchronized when a user changes the theme or when the system theme changes. The logo component displays explicit light or dark artwork; it does not apply CSS inversion. `system` theme follows `prefers-color-scheme`.

## Typography, layout, and motion

- Use the existing platform sans-serif for UI and responses and monospace for small technical labels.
- Keep body text at a comfortable readable size and preserve the chat reading column.
- Keep navigation in the leading sidebar/rail, with the primary app identity there while expanded and a compact symbol in the rail when collapsed.
- Retain the current 380, 680, 780, 900, and 1100 px layout breakpoints; CSS media queries use literal values.
- Use short opacity and layout transitions for navigation and brand placement. Keep the existing Motion library and do not add another animation package.
- Respect `prefers-reduced-motion`; no motion is required to understand or use the brand.

## Accessibility

- The clickable wordmark has the accessible name “NeoByte AI — Home”; artwork inside it is decorative to avoid duplicate announcements.
- The About Us page does not introduce a redundant brand image. Assistant and account marks are decorative.
- Provide visible keyboard focus, clear accessible names for the logo-based expand action and sidebar close control, and touch-sized navigation controls.
- Keep logo contrast high in both themes and preserve the existing mobile drawer focus and Escape behavior.

## Research notes

The placement follows platform guidance that navigation belongs on the leading edge and should adapt to available space; a home link should have an understandable destination. Explicit accessible treatment distinguishes informative and functional images from decorative ones. Current AI product navigation favors compact sidebar search/history, clear per-chat actions, and a focused composer rather than repeating the product wordmark in every conversation. ChatGPT documents sidebar search; Gemini groups pinned and recent chats and supports search plus per-chat actions; Perplexity exposes thread actions in the sidebar; Grok documents sidebar history search and iterative UI motion refinements. These are patterns only; NeoByte retains local-only search, campus-specific navigation, and its own branding. The motion remains brief and follows the user’s reduced-motion preference.

- [Apple Human Interface Guidelines: Sidebars](https://developer.apple.com/design/human-interface-guidelines/sidebars?changes=_6_7)
- [Apple Human Interface Guidelines: Layout](https://developer.apple.com/design/human-interface-guidelines/layout)
- [Nielsen Norman Group: Homepage links](https://www.nngroup.com/articles/homepage-links/)
- [W3C WAI: Images tutorial](https://www.w3.org/WAI/tutorials/images/)
- [Claude: Getting started with the new look](https://support.claude.com/en/articles/18694317-get-started-with-the-new-look-in-claude)
- [ChatGPT mobile app navigation](https://help-lb.openai.com/en/articles/20001723-using-the-new-experience-in-the-chatgpt-mobile-app)
- [OpenAI Help: Finding your chats, projects, and files in ChatGPT](https://help.openai.com/en/articles/10056348-finding-your-chats-projects-and-files-in-chatgpt)
- [Gemini Help: Find and manage your recent chats](https://support.google.com/gemini/answer/13666746?hl=en)
- [W3C: prefers-reduced-motion technique](https://www.w3.org/WAI/WCAG22/Techniques/css/C39)
- [Perplexity: Sidebar thread actions](https://www.perplexity.ai/en-GB/changelog/what-we-shipped---december-5th)
- [Grok: Product changelog](https://grok.com/product/grok/changelog)
- [Perplexity: Getting started](https://www.perplexity.ai/en-GB/hub/blog/getting-started-with-perplexity)
- [Vercel dashboard navigation redesign](https://vercel.com/changelog/dashboard-navigation-redesign-rollout)
- [Linear: Collapsible sidebar](https://linear.app/changelog/unpublished-collapsible-sidebar)
- [Raycast press and media assets](https://www.raycast.com/press)

## Incorrect usage

- Do not redraw the NB cube, replace it with a generic AI symbol, or use the entire comparison image as one logo.
- Do not stretch, crop, or apply a gradient/filter to the artwork.
- Do not put the logo in a decorative badge or repeat it on every card, dialog, prompt, or answer.
- Do not show the full wordmark in a narrow header when the compact symbol fits better.
- Do not remove focus indication or communicate theme/state only through color.
