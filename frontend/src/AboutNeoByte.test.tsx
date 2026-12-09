import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { AboutNeoByte } from "./AboutNeoByte";
import { SidebarUtilities } from "./SidebarUtilities";

const about = {
  description: "NeoByte is an AI-powered JNNCE campus assistant that helps applicants, parents, students, and visitors find information about admissions, courses, departments, and campus facilities through text and voice, with source links where available.",
  creators: ["M Mohammed Safwan", "Mohammed Suhail", "Syed Aftab", "Syed Sahil N"],
  guide: "Prof. Ajjanna N. G., Assistant Professor, Department of Electrical & Electronics Engineering, JNNCE, Shivamogga",
  department: "EEE — Electrical & Electronics Engineering",
  batch: "2027",
};

describe("About Us", () => {
  it("shows the supplied team and project details without exposing USNs", () => {
    const markup = renderToStaticMarkup(<AboutNeoByte data={about} onBack={() => undefined} />);
    expect(markup).toContain("About Us");
    expect(markup).toContain(about.description);
    expect(markup).toContain("M Mohammed Safwan");
    expect(markup).toContain("Mohammed Suhail");
    expect(markup).toContain("Syed Aftab");
    expect(markup).toContain("Syed Sahil N");
    expect(markup).toContain(about.guide.replaceAll("&", "&amp;"));
    expect(markup).toContain("EEE — Electrical &amp; Electronics Engineering");
    expect(markup).toContain("2027</dd>");
    expect(markup).not.toMatch(/4JN23EE\d{3}/);
  });

  it("places Preferences before the accessible About Us control", () => {
    const markup = renderToStaticMarkup(<SidebarUtilities aboutActive onAbout={vi.fn()} onPreferences={vi.fn()} />);
    expect(markup.indexOf("Preferences")).toBeLessThan(markup.indexOf("About Us"));
    expect(markup).toContain('aria-current="page"');
    expect(markup).toContain("<button");
  });
});
