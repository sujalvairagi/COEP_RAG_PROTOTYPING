import unittest

from app.citation_formatting import normalize_answer_links


class CitationFormattingTests(unittest.TestCase):
    def test_reported_calendar_links(self):
        urls = [
            "https://www.coeptech.ac.in/wp-content/uploads/2026/07/F.Y.-M.-Tech.-Academic-Calender-2026-27.pdf",
            "https://www.coeptech.ac.in/wp-content/uploads/2024/07/Academic-calendar-2024-25-V8.pdf",
        ]
        answer = f"- Calendar: {urls[0]}【source 2】\n- V8: {urls[1]}【source 5】"
        self.assertEqual(normalize_answer_links(answer), f"- Calendar: {urls[0]}\n- V8: {urls[1]}")

    def test_marker_inside_markdown_destination(self):
        self.assertEqual(
            normalize_answer_links("[Calendar](https://example.edu/calendar.pdf【source 2】)"),
            "[Calendar](https://example.edu/calendar.pdf)",
        )

    def test_preserves_query_fragment_and_non_pdf_urls(self):
        url = "https://example.edu/download?id=12&format=pdf#page=3"
        self.assertEqual(normalize_answer_links(url + "【source】"), url)

    def test_valid_links_and_separate_citations_are_unchanged(self):
        answer = "[Calendar](https://example.edu/a_(1).pdf?q=2#page=3) 【source 2】"
        self.assertEqual(normalize_answer_links(answer), answer)


if __name__ == "__main__":
    unittest.main()
