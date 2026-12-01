"""Build a retrieval-ready JNNCE knowledge base from categorised pages.

The scraper intentionally keeps all visible page text.  This stage removes only
template *blocks* that are statistically repeated throughout the site, leaving
the cleaned source data unchanged.
"""

import hashlib
import json
import math
import re
from urllib.parse import urlparse
from collections import Counter

try:
    from .pipeline_io import atomic_write_json
except ImportError:  # Support running this script directly from the project root.
    from pipeline_io import atomic_write_json


INPUT_FILE = "scraper/jnnce_categorised_data.json"
OUTPUT_FILE = "scraper/jnnce_knowledge_base.json"

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 180

# A single repeated word or heading is not enough to be boilerplate.  These
# deliberately high thresholds target the global navigation and footer only.
COMMON_LINE_FRACTION = 0.60
REPEATED_BLOCK_FRACTION = 0.55
BLOCK_LENGTH = 3
SHORT_BLOCK_MIN_PAGES = 8


OVERVIEW_SOURCES = [
    "https://jnnce.ac.in/jnndemo/aboutjnnce.html",
    "https://jnnce.ac.in/jnndemo/departments.html",
    "https://jnnce.ac.in/jnndemo/ug.html",
    "https://jnnce.ac.in/jnndemo/pg.html",
]


def normalise_line(line):
    """Produce a comparison key without changing the stored display text."""
    line = line.replace("\u00a0", " ").strip().lower()
    line = re.sub(r"\s+", " ", line)
    return line


def prepare_lines(text):
    """Safely normalise whitespace and return non-empty source lines."""
    if not text:
        return []

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
        if line.strip()
    ]


def build_repetition_model(pages):
    """Find frequent lines and contiguous blocks using document frequency.

    Counts are per page, not per occurrence.  This prevents a long page with a
    duplicate menu from making ordinary page content look like site chrome.
    """
    documents = [
        [normalise_line(line) for line in prepare_lines(page.get("content", ""))]
        for page in pages
    ]
    document_frequency = Counter()
    block_frequency = Counter()

    for lines in documents:
        document_frequency.update(set(lines))
        # Count each sequence once per page for the same reason as above.
        block_frequency.update(set(
            tuple(lines[index:index + BLOCK_LENGTH])
            for index in range(len(lines) - BLOCK_LENGTH + 1)
        ))

    page_count = max(len(pages), 1)
    common_line_count = math.ceil(page_count * COMMON_LINE_FRACTION)
    repeated_block_count = math.ceil(page_count * REPEATED_BLOCK_FRACTION)

    common_lines = {
        line for line, count in document_frequency.items()
        if count >= common_line_count and len(line) >= 8
    }
    repeated_blocks = {
        block for block, count in block_frequency.items()
        # A smaller site section can share its own navigation.  It is removed
        # only when all three consecutive labels are short, so repeated prose
        # (including facts duplicated on several pages) is kept.
        if count >= repeated_block_count
        or (
            count >= SHORT_BLOCK_MIN_PAGES
            and all(len(line) <= 80 for line in block)
            and sum(len(line) for line in block) / BLOCK_LENGTH <= 45
        )
    }
    return common_lines, repeated_blocks, document_frequency


def is_ui_artifact(line):
    """Remove standalone controls, while retaining ordinary content links."""
    words = re.findall(r"[a-z]+", normalise_line(line))
    if not words or len(words) > 5:
        return False

    # These are grammatical patterns for controls rather than site-specific
    # labels; meaningful prose and contact data are intentionally unaffected.
    first_word = words[0]
    return (
        words == ["close"]
        or (first_word in {"click", "view", "read", "download"}
            and any(word in {"here", "more", "all", "details"} for word in words[1:]))
        or (words[0] == "for" and words[-1] in {"details", "detail"})
    )


def remove_template_content(lines, common_lines, repeated_blocks):
    """Remove only lines supported by a repeated contiguous template signal."""
    normalised = [normalise_line(line) for line in lines]
    remove = {index for index, line in enumerate(lines) if is_ui_artifact(line)}

    # Mark all lines that belong to a globally repeated three-line sequence.
    # This captures variable-length navigation/footer areas through overlapping
    # sequences, without deleting a common line in isolation.
    for index in range(len(normalised) - BLOCK_LENGTH + 1):
        block = tuple(normalised[index:index + BLOCK_LENGTH])
        if block in repeated_blocks:
            remove.update(range(index, index + BLOCK_LENGTH))

    # A run of common lines is also a template, even if a small variation in a
    # menu prevents its exact three-line sequence from meeting the threshold.
    index = 0
    while index < len(normalised):
        if normalised[index] not in common_lines:
            index += 1
            continue
        run_start = index
        while index < len(normalised) and normalised[index] in common_lines:
            index += 1
        if index - run_start >= 2:
            remove.update(range(run_start, index))

    kept = []
    previous = None
    for index, line in enumerate(lines):
        if index in remove:
            continue
        key = normalised[index]
        if key == previous:
            continue
        kept.append(line)
        previous = key
    return kept, len(remove)


def split_long_paragraph(paragraph):
    """Split oversized content at sentence boundaries where possible."""
    if len(paragraph) <= CHUNK_SIZE:
        return [paragraph]

    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces, current = [], ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        # Scraped headings, tables, and malformed pages occasionally contain a
        # very long run with no sentence punctuation.  Keep those chunks within
        # the retrieval limit by falling back to word boundaries.
        if len(sentence) > CHUNK_SIZE:
            if current:
                pieces.append(current)
                current = ""
            words = sentence.split()
            part = ""
            for word in words:
                if part and len(part) + len(word) + 1 > CHUNK_SIZE:
                    pieces.append(part)
                    part = word
                else:
                    part = f"{part} {word}".strip()
            if part:
                pieces.append(part)
            continue
        if current and len(current) + len(sentence) + 1 > CHUNK_SIZE:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def tail_overlap(text):
    """Return complete trailing sentences/lines for readable chunk overlap."""
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n\n", " "))
    selected, size = [], 0
    for sentence in reversed(sentences):
        sentence = sentence.strip()
        if not sentence:
            continue
        if not selected and len(sentence) > CHUNK_OVERLAP * 2:
            return ""
        if selected and size + len(sentence) + 1 > CHUNK_OVERLAP:
            break
        selected.insert(0, sentence)
        size += len(sentence) + 1
        if size >= CHUNK_OVERLAP:
            break
    return " ".join(selected)


def split_into_chunks(lines):
    """Pack intact source paragraphs into moderately sized retrieval chunks."""
    paragraphs = []
    for line in lines:
        paragraphs.extend(split_long_paragraph(line))

    chunks, current = [], ""
    for paragraph in paragraphs:
        proposed = f"{current}\n\n{paragraph}" if current else paragraph
        if len(proposed) <= CHUNK_SIZE:
            current = proposed
            continue
        if current:
            chunks.append(current)
        overlap = tail_overlap(current)
        # Do not let optional overlap push an otherwise valid paragraph beyond
        # the configured maximum size.
        if overlap and len(overlap) + len(paragraph) + 2 <= CHUNK_SIZE:
            current = f"{overlap}\n\n{paragraph}"
        else:
            current = paragraph
    if current:
        chunks.append(current)
    return chunks


def create_chunk_id(category, source, chunk_number):
    source_hash = hashlib.md5(source.encode("utf-8")).hexdigest()[:8]
    return f"{category}_{source_hash}_{chunk_number:04d}"


def create_programmes_overview(pages):
    """Create one compact overview from the identified scraped source pages.

    This is deliberately curated rather than inferred: each programme name is
    explicitly stated on one or more of the source pages below.  It gives list
    questions one authoritative retrieval target without altering source data.
    """
    available_sources = {page["url"] for page in pages}
    source_urls = [url for url in OVERVIEW_SOURCES if url in available_sources]
    if len(source_urls) != len(OVERVIEW_SOURCES):
        missing = sorted(set(OVERVIEW_SOURCES) - available_sources)
        print(f"Skipping synthesized overview; required official pages are missing: {missing}")
        return None

    content = """JNNCE DEPARTMENTS AND PROGRAMMES OVERVIEW

This overview is derived only from the official JNNCE About, Departments, Undergraduate Programme and Post Graduate Programme pages listed in the source metadata.

Engineering departments and B.E. programmes explicitly listed by JNNCE: Civil Engineering; Mechanical Engineering; Electrical & Electronics Engineering; Electronics & Communication Engineering; Computer Science & Engineering; Information Science & Engineering; Electronics & Telecommunication Engineering; Artificial Intelligence & Machine Learning (AIML); Robotics & Artificial Intelligence (RAI); Computer Science & Engineering (Data Science).

Additional departments explicitly listed on the JNNCE Departments page: Physics Department; Chemistry Department; Mathematics Department.

Postgraduate programmes explicitly listed: Master of Business Administration (MBA); Master of Computer Applications (MCA); M.Tech. in Transportation Engineering and Management; M.Tech. in Design Engineering; M.Tech. in Computer Integrated Manufacturing; M.Tech. in Power Electronics; M.Tech. in Digital Electronics and Communication Systems; M.Tech.(CSE); M.Tech.(NIE).

The M.Tech. programme names above are reproduced as stated on the JNNCE Departments page; the abbreviation “NIE” is not expanded here because the scraped source does not expand it."""

    return {
        "id": "academics_jnnce_programmes_overview_0001",
        "document_type": "overview",
        "category": "academics",
        "title": "JNNCE Departments and Programmes Overview",
        "source": OVERVIEW_SOURCES[0],
        "source_urls": source_urls,
        "source_domain": "jnnce.ac.in",
        "source_status": "available",
        "chunk_number": 1,
        "content": content,
    }


def main():
    print("=" * 70)
    print("JNNCE KNOWLEDGE BASE BUILDER")
    print("=" * 70)
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        pages = json.load(file)
    unavailable = [page for page in pages if page.get("fetch_status") == "unavailable"]
    pages = [page for page in pages if page.get("fetch_status") != "unavailable"]
    print(f"Pages loaded: {len(pages)} active, {len(unavailable)} marked unavailable")

    common_lines, repeated_blocks, _ = build_repetition_model(pages)
    print(f"Common template lines detected: {len(common_lines)}")
    print(f"Repeated template blocks detected: {len(repeated_blocks)}")

    knowledge_base = []
    removed_lines = 0
    for page in pages:
        lines = prepare_lines(page.get("content", ""))
        lines, removed = remove_template_content(lines, common_lines, repeated_blocks)
        removed_lines += removed
        for index, chunk in enumerate(split_into_chunks(lines), start=1):
            knowledge_base.append({
                "id": create_chunk_id(page["category"], page["url"], index),
                "category": page["category"],
                "title": page["title"],
                "source": page["url"],
                "source_domain": urlparse(page["url"]).hostname or "",
                "source_status": page.get("fetch_status", "available"),
                "fetched_at": page.get("fetched_at"),
                "checked_at": page.get("checked_at"),
                "chunk_number": index,
                "content": chunk,
            })

    overview = create_programmes_overview(pages)
    if overview is not None:
        knowledge_base.append(overview)

    atomic_write_json(OUTPUT_FILE, knowledge_base)

    sizes = [len(chunk["content"]) for chunk in knowledge_base]
    print(f"Template/UI lines removed: {removed_lines}")
    print(f"Total chunks: {len(knowledge_base)}")
    if sizes:
        print(f"Smallest chunk: {min(sizes)} characters")
        print(f"Largest chunk: {max(sizes)} characters")
        print(f"Average chunk: {round(sum(sizes) / len(sizes))} characters")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
