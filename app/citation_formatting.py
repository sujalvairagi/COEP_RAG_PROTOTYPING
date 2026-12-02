"""Keep model-generated source markers out of clickable URL destinations."""

import re


_URL_SOURCE_MARKER = re.compile(
    r"(https?://[^\s<>\[\]【】]+)【\s*source(?:\s+\d+(?:\s*[,;]\s*\d+)*)?\s*】",
    re.IGNORECASE,
)


def normalize_answer_links(answer: str) -> str:
    """Remove redundant source markers attached to URLs, retaining the URL.

    Handles bare URLs and Markdown destinations without truncating at a file
    extension (query strings, fragments and non-PDF links remain intact).
    Standalone source references are left unchanged.
    """
    return _URL_SOURCE_MARKER.sub(r"\1", answer)
