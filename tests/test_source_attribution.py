import unittest

from rag.rag_pipeline import source_details_for_chunks


class SourceAttributionTests(unittest.TestCase):
    def test_overview_citations_resolve_to_real_page_titles_and_refresh_status(self):
        metadata = [
            {
                "source": "https://jnnce.ac.in/jnndemo/ug.html",
                "title": "Undergraduate Programme",
                "source_status": "stale",
                "checked_at": "2026-10-27T12:00:00+00:00",
            },
            {
                "source": "https://jnnce.ac.in/jnndemo/pg.html",
                "title": "Post Graduate Programme",
                "source_status": "available",
                "fetched_at": "2026-10-27T12:00:00+00:00",
            },
        ]
        overview = {
            "source": "https://jnnce.ac.in/jnndemo/aboutjnnce.html",
            "title": "JNNCE Departments and Programmes Overview",
            "source_urls": [
                "https://jnnce.ac.in/jnndemo/ug.html",
                "https://jnnce.ac.in/jnndemo/pg.html",
            ],
        }

        details = source_details_for_chunks([overview], metadata)

        self.assertEqual([item["url"] for item in details], overview["source_urls"])
        self.assertEqual([item["title"] for item in details], [
            "Undergraduate Programme", "Post Graduate Programme",
        ])
        self.assertEqual([item["status"] for item in details], ["stale", "available"])
        self.assertEqual(details[0]["checked_at"], "2026-10-27T12:00:00+00:00")

    def test_duplicate_citations_are_returned_once(self):
        url = "https://jnnce.ac.in/jnndemo/ug.html"
        details = source_details_for_chunks(
            [{"source": url, "title": "UG"}, {"source": url, "title": "UG copy"}],
            [{"source": url, "title": "Undergraduate Programme"}],
        )
        self.assertEqual(len(details), 1)
        self.assertEqual(details[0]["title"], "Undergraduate Programme")

    def test_evidence_cannot_return_a_student_identifier_or_break_the_excerpt_limit(self):
        for content in ("USN 4ZZ99CS001", "x" * 360 + " more detail"):
            chunk = {"title": "Local", "source_type": "user_supplied_project_record", "content": content}
            detail = source_details_for_chunks([chunk], [chunk])[0]
            self.assertNotIn("4ZZ99CS001", detail["excerpt"])
            self.assertLessEqual(len(detail["excerpt"]), 360)


if __name__ == "__main__":
    unittest.main()
