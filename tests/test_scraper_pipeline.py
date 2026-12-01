import unittest

from scraper.website_scraper import (
    canonical_page_url, extract_asset_links, extract_links, extract_text, sitemap_urls,
)


class WebsiteScraperTests(unittest.TestCase):
    def test_canonical_url_keeps_existing_jnnce_scope_and_drops_fragments_trackers(self):
        self.assertEqual(
            canonical_page_url("http://www.jnnce.ac.in/jnndemo/ug.html?utm_source=test#fees"),
            "https://jnnce.ac.in/jnndemo/ug.html",
        )
        self.assertEqual(
            canonical_page_url("depteee.html", "https://jnnce.ac.in/jnndemo/ug.html"),
            "https://jnnce.ac.in/jnndemo/depteee.html",
        )

    def test_canonical_url_rejects_external_paths_and_non_html_assets(self):
        self.assertIsNone(canonical_page_url("https://example.com/jnndemo/ug.html"))
        self.assertIsNone(canonical_page_url("https://jnnce.ac.in/contact.html"))
        self.assertIsNone(canonical_page_url("https://jnnce.ac.in/jnndemo/prospectus.pdf"))

    def test_link_discovery_finds_recursive_internal_html_pages_only(self):
        html = """
        <a href="departments.html">Departments</a>
        <a href="deptcse.html#staff">CSE</a>
        <a href="https://example.com/jnndemo/other.html">External</a>
        <a href="prospectus.pdf">PDF</a>
        """
        self.assertEqual(extract_links(html, "https://jnnce.ac.in/jnndemo/"), {
            "https://jnnce.ac.in/jnndemo/departments.html",
            "https://jnnce.ac.in/jnndemo/deptcse.html",
        })
        self.assertEqual(extract_asset_links(html, "https://jnnce.ac.in/jnndemo/"), {
            "https://jnnce.ac.in/jnndemo/prospectus.pdf",
        })

    def test_sitemap_cycles_are_bounded(self):
        class Response:
            status_code = 200
            content = b'''<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>https://jnnce.ac.in/jnndemo/ug.html</loc></url>
            </urlset>'''

        class Session:
            def get(self, *args, **kwargs):
                return Response()

        self.assertEqual(
            sitemap_urls(Session(), "https://jnnce.ac.in/sitemap.xml", {"https://jnnce.ac.in/sitemap.xml"}),
            set(),
        )

    def test_page_title_and_readable_text_are_extracted(self):
        title, content = extract_text(
            "<html><head><title>JNNCE UG</title></head><body><nav>Menu</nav>"
            "<main><h1>Undergraduate Programmes</h1><p>Admissions 2026-27</p></main></body></html>"
        )
        self.assertEqual(title, "Undergraduate Programmes")
        self.assertIn("Undergraduate Programmes", content)
        self.assertNotIn("Menu", content)

    def test_page_heading_wins_over_a_repeated_college_browser_title(self):
        title, _ = extract_text(
            "<html><head><title>JNNCE | Jawaharlal Nehru National College</title></head>"
            "<body><nav>Home</nav><h1>UNDER GRADUATE PROGRAMME</h1></body></html>"
        )
        self.assertEqual(title, "UNDER GRADUATE PROGRAMME")


if __name__ == "__main__":
    unittest.main()
