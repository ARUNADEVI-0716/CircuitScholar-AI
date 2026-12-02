"""Split page-local source blocks using the pinned BGE tokenizer."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

MODEL_LIMIT = 512
TOKENIZER_SHA256 = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
METADATA = ("book_id", "textbook_title", "source_filename", "pdf_page")


@dataclass(frozen=True)
class ChunkSettings:
    target: int = 375
    overlap: int = 60

    def __post_init__(self) -> None:
        if not 2 < self.target <= MODEL_LIMIT or not 0 <= self.overlap < self.target - 2:
            raise ValueError("Require 3 <= target <= 512 and 0 <= overlap < target - 2")


def load_tokenizer(path: Path) -> Tokenizer:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Tokenizer file differs from the pinned BGE tokenizer")
    tokenizer = Tokenizer.from_str(data.decode("utf-8"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def count_tokens(tokenizer: Tokenizer, text: str, special: bool = True) -> int:
    return len(tokenizer.encode(text, add_special_tokens=special).ids)


def join_blocks(blocks: list[dict]) -> str:
    return "\n\n".join(block["text"] for block in blocks)


def split_block(block: dict, tokenizer: Tokenizer, limit: int):
    text = block["text"]
    while count_tokens(tokenizer, text) > limit:
        offsets = tokenizer.encode(text, add_special_tokens=False).offsets
        end = offsets[limit - 3][1]
        # Favor a line break for tables and equations or a word boundary for prose.
        boundary = text.rfind("\n", end // 2, end + 1)
        if boundary < 0:
            boundary = text.rfind(" ", end * 3 // 4, end + 1)
        if boundary > 0:
            end = boundary
        while end > 1 and count_tokens(tokenizer, text[:end].rstrip()) > limit:
            end -= 1
        if end < 1 or not text[:end].strip():
            raise ValueError("Unable to split a source block within the token limit")
        yield {**block, "text": text[:end].rstrip()}
        text = text[end:].lstrip()
    if text:
        yield {**block, "text": text}


def page_units(blocks: list[dict], tokenizer: Tokenizer, settings: ChunkSettings):
    index = 0
    while index < len(blocks):
        block = blocks[index]
        if block["kind"] == "example":
            example = [block]
            end = index + 1
            while end < len(blocks) and blocks[end]["kind"] in {"text", "math"}:
                example.append(blocks[end])
                end += 1
            if count_tokens(tokenizer, join_blocks(example)) <= MODEL_LIMIT:
                yield example
                index = end
                continue
        limit = MODEL_LIMIT if block["kind"] in {"math", "table"} else settings.target
        if block["kind"] == "text" and count_tokens(tokenizer, block["text"]) > limit:
            limit = max(3, limit - settings.overlap)
        for part in split_block(block, tokenizer, limit):
            yield [part]
        index += 1


def overlap_blocks(blocks: list[dict], tokenizer: Tokenizer, limit: int) -> list[dict]:
    overlap = []
    for block in reversed(blocks):
        if block["kind"] != "text":
            break
        if count_tokens(tokenizer, join_blocks([block, *overlap]), False) <= limit:
            overlap.insert(0, block)
            continue
        remaining = limit - count_tokens(tokenizer, join_blocks(overlap), False)
        if remaining > 0:
            offsets = tokenizer.encode(block["text"], add_special_tokens=False).offsets
            if offsets:
                start = offsets[max(0, len(offsets) - remaining)][0]
                while start and not block["text"][start - 1].isspace():
                    start += 1
                    if start >= len(block["text"]):
                        break
                tail = block["text"][start:].strip()
                if tail:
                    overlap.insert(0, {**block, "text": tail})
        break
    return overlap


def page_chunks(page: dict, tokenizer: Tokenizer, settings: ChunkSettings):
    current = []
    ordinal = 0

    def record(blocks: list[dict], index: int) -> dict:
        text = join_blocks(blocks)
        methods = sorted({block["method"] for block in blocks})
        headings = list(dict.fromkeys(block["section_heading"] for block in blocks
                                     if block["section_heading"] is not None))
        # Local flags follow their blocks. Page-wide gaps still follow every chunk.
        page_flags = set(page["quality_flags"]) - {"equation_review", "native_table_review"}
        flags = page_flags.union(*(block["quality_flags"] for block in blocks))
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return {
            **{key: page[key] for key in METADATA},
            "chunk_id": f"{page['book_id']}-p{page['pdf_page']:04d}-{index:03d}-{digest}",
            "section_heading": next((block["section_heading"] for block in blocks
                                     if block["kind"] != "heading"), blocks[0]["section_heading"]),
            "section_headings": headings,
            "text": text,
            "token_count": count_tokens(tokenizer, text),
            "extraction_method": methods[0] if len(methods) == 1 else "mixed",
            "quality_flags": sorted(flags),
            "source_blocks": [
                {"block_id": block_id, "bbox": next(block["bbox"] for block in blocks
                                                   if block["block_id"] == block_id)}
                for block_id in dict.fromkeys(block["block_id"] for block in blocks)
            ],
        }

    for unit in page_units(page["blocks"], tokenizer, settings):
        section_break = current and unit[0]["kind"] == "heading" and (
            count_tokens(tokenizer, join_blocks(current)) >= min(300, settings.target)
        )
        if current and (section_break or count_tokens(tokenizer, join_blocks(current + unit)) > settings.target):
            ordinal += 1
            yield record(current, ordinal)
            # Worked examples and display math stay intact when they fit the hard cap.
            available = max(0, settings.target - count_tokens(tokenizer, join_blocks(unit)))
            current = [] if unit[0]["kind"] == "heading" or any(b["kind"] == "example" for b in current) else (
                overlap_blocks(current, tokenizer, min(available, settings.overlap))
            )
            if count_tokens(tokenizer, join_blocks(current + unit)) > settings.target:
                current = []
        current.extend(unit)
    if current:
        yield record(current, ordinal + 1)
