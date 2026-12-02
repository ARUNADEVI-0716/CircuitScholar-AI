"""Extract page-local text blocks and record visible evidence gaps."""

import re
from dataclasses import asdict, dataclass

import pymupdf


@dataclass(frozen=True)
class Book:
    book_id: str
    textbook_title: str
    source_filename: str


BOOKS = (
    Book("fiore-dc", "DC Electrical Circuit Analysis: A Practical Approach",
         "Fiore_DC_Electrical_Circuit_Analysis.pdf"),
    Book("fiore-semiconductor", "Semiconductor Devices: Theory and Application, 2nd ed.",
         "Fiore_Semiconductor_Devices.pdf"),
)
SECTION = re.compile(r"^\d+\.\d+(?:\.\d+)*\s+[^\W\d_]", re.UNICODE)
EXAMPLE = re.compile(r"^Example\s+\d+\.\d+\b")
DISPLAY_MATH = re.compile(r"[=≈≠≤≥×÷±√∑∫]|^[+−-]\s*\d|^\(\d+\.\d+\)$")
NATIVE_TABLE_PAGES = {("fiore-dc", 18), ("fiore-dc", 51), ("fiore-dc", 335)}
IMAGE_TABLE_PAGES = {("fiore-semiconductor", 218)}


def clean_space(text: str) -> str:
    return " ".join(text.split())


def same_placement(first: pymupdf.Rect, second: pymupdf.Rect) -> bool:
    return max(abs(a - b) for a, b in zip(first, second)) <= 3


def contained(region: pymupdf.Rect, bbox: pymupdf.Rect) -> bool:
    return region.contains((bbox.tl + bbox.br) / 2)


def native_tables(page: pymupdf.Page, key: tuple[str, int]) -> list[dict]:
    if key not in NATIVE_TABLE_PAGES:
        return []
    tables = []
    for table in page.find_tables().tables:
        rows = [[clean_space(cell or "") for cell in row] for row in table.extract()]
        if table.row_count >= 2 and table.col_count >= 2 and any(map(any, rows)):
            tables.append({"bbox": list(table.bbox), "rows": rows})
    return tables


def extract_page(page: pymupdf.Page, book: Book, previous_heading: str | None,
                 supplements: list[dict]) -> tuple[dict, str | None]:
    number = page.number + 1
    key = book.book_id, number
    raw = page.get_text("text", sort=True)
    flags = set()
    if len(raw.strip()) < 100:
        flags.add("sparse_native_text")
    if not raw.strip():
        flags.add("empty_native_text")
    if "\ufffd" in raw:
        flags.add("replacement_character")
    tables = native_tables(page, key)
    regions = [pymupdf.Rect(table["bbox"]) for table in tables]
    if key in NATIVE_TABLE_PAGES:
        flags.add("native_table_review" if tables else "native_table_detection_failed")
    images = [
        list(info["bbox"]) for info in page.get_image_info()
        if (pymupdf.Rect(info["bbox"]) & page.rect).get_area() >= 0.08 * page.rect.get_area()
    ]
    if images:
        flags.add("large_image_region_review")
    if key in IMAGE_TABLE_PAGES:
        flags.add("image_table_supplement_review" if supplements else "image_table_untranscribed")

    blocks = []
    seen = {}
    options = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text("dict", flags=options)["blocks"]:
        lines = []
        block_flags = set()
        sizes = []
        boxes = []
        for line in block["lines"]:
            parts = []
            for span in line["spans"]:
                value = span["text"]
                simple = clean_space(value)
                bbox = pymupdf.Rect(span["bbox"])
                if not simple or any(contained(region, bbox) for region in regions):
                    continue
                placements = seen.setdefault(simple, [])
                if any(same_placement(bbox, previous) for previous in placements):
                    flags.add("overlapping_duplicate_removed")
                    continue
                placements.append(bbox)
                # Insert a space only when a visible horizontal gap separates spans.
                if parts and bbox.x0 - parts[-1][1].x1 > 2:
                    value = " " + value
                parts.append((value, bbox))
                sizes.append(span["size"])
                boxes.append(bbox)
            if parts:
                lines.append(clean_space("".join(value for value, _ in parts)))
        if not lines:
            continue
        bbox = boxes[0]
        for box in boxes[1:]:
            bbox |= box
        if len(lines) == 1 and lines[0] == str(number) and bbox.y0 > 0.88 * page.rect.height:
            continue
        math = any(DISPLAY_MATH.search(line) for line in lines)
        # Preserve math and short stacked labels as lines. Wrap body prose into paragraphs.
        multiline = math or any(len(line) < 8 for line in lines[:-1])
        text = ("\n" if multiline else " ").join(lines)
        if math:
            block_flags.add("equation_review")
        if "\ufffd" in text:
            block_flags.add("replacement_character")
        heading = len(lines) <= 2 and len(text) < 110 and max(sizes) >= 13 and (
            SECTION.match(text) or (not text.endswith((".", "?", ":")) and
                                    not math and bbox.x0 < 0.25 * page.rect.width)
        )
        kind = "example" if EXAMPLE.match(text) else "heading" if heading else "math" if math else "text"
        blocks.append({"block_id": f"b{block['number']}", "bbox": list(bbox), "text": text,
                       "kind": kind, "method": "pymupdf_coordinates",
                       "quality_flags": sorted(block_flags)})

    for i, table in enumerate(tables, 1):
        blocks.append({"block_id": f"t{i}", "bbox": table["bbox"],
                       "text": "\n".join(" | ".join(row) for row in table["rows"]),
                       "kind": "table", "method": "pymupdf_ruled_table",
                       "quality_flags": ["native_table_review"]})
    for i, supplement in enumerate(supplements, 1):
        bbox = pymupdf.Rect(supplement["bbox"])
        if not page.rect.contains(bbox) or bbox.is_empty:
            raise ValueError(f"Supplement bounding box outside {book.book_id} PDF page {number}")
        blocks.append({"block_id": f"s{i}", "bbox": list(bbox),
                       "text": supplement["text"].strip(), "kind": "table",
                       "method": "verified_transcription", "quality_flags": [],
                       "verified_by": supplement["verified_by"]})

    # Keep margin figures apart from body flow while retaining their source blocks.
    blocks.sort(key=lambda block: (block["bbox"][0] >= 0.70 * page.rect.width,
                                   round(block["bbox"][1], 1), block["bbox"][0]))
    heading = previous_heading
    for block in blocks:
        if block["kind"] == "heading":
            heading = block["text"]
        block["section_heading"] = heading
        flags.update(block["quality_flags"])
    if not blocks:
        flags.add("no_chunkable_text")
    return ({
        **asdict(book), "pdf_page": number, "page_bbox": list(page.rect),
        "original_text": raw, "cleaned_text": "\n\n".join(block["text"] for block in blocks),
        "section_heading": next((block["section_heading"] for block in blocks), previous_heading),
        "extraction_method": "pymupdf_coordinates", "quality_flags": sorted(flags),
        "blocks": blocks, "native_tables": tables, "large_image_bboxes": images,
    }, heading)
