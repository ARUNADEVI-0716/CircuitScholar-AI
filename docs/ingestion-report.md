# Milestone 2 ingestion report

## Reproduction

Follow the [Windows setup and tokenizer download](../README.md#regenerate-and-validate-the-ingestion-dataset), then run these commands from the repository root.

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.ingest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Settings default to `--target 375 --overlap 60`. Use `--source`, `--processed`, `--artifacts`, and `--tokenizer` to override local paths. The tokenizer is BAAI/bge-small-en-v1.5 at revision `88885630388d6249d876a3ab145b78b34665b79a`. Its SHA-256 is validated before use. Token counts include the BERT special tokens and use disabled tokenizer truncation and padding. [Official BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)

| Artifact | Contents |
|---|---|
| `data/processed/pages.jsonl` | One record per physical page with source metadata, original sorted native text, cleaned text, blocks with coordinates, structured table rows, image boxes, and quality flags |
| `data/processed/chunks.jsonl` | Page-local text, primary and additional source headings, exact token count, extraction method, quality flags, and original block references |
| `artifacts/ingestion/summary.json` | Corpus totals, run configuration, PDF hashes, elapsed time, and validation counters |
| `artifacts/ingestion/quality_issues.csv` | One row per page and flag for manual triage |

## Automated results

Measured on Windows with Python 3.11.9, PyMuPDF 1.26.7 and tokenizers 0.22.2. The ingestion run took **47.541 seconds**. Both PDFs matched their bytes in the original archive.

| Textbook | Pages processed | Pages with chunks | Sparse pages | Flagged for review | Chunks | Min | Max | Mean | Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DC Electrical Circuit Analysis | 374 | 373 | 6 | 214 | 609 | 4 | 471 | 249.87 | 266 |
| Semiconductor Devices | 485 | 484 | 3 | 372 | 728 | 10 | 488 | 248.06 | 267 |
| Total | 859 | 857 | 9 | 586 | 1,337 | 4 | 488 | 248.88 | 266 |

The run recorded zero duplicate IDs, missing required citation metadata, oversized chunks, and empty chunks. A null section heading is valid when a heading cannot be established. Both PDF page 2 records contain only the native page-number footer and are retained with `sparse_native_text` and `no_chunkable_text`.

All nine automated tests passed in 36.979 seconds. They checked page ranges, textbook identity, unique IDs, nonempty chunks, exact token counts, page-local source blocks, citation mapping to the original PDF, symbol and unit preservation, and sparse-page and supplement handling. A complete second run produced byte-identical `pages.jsonl`, `chunks.jsonl`, and `quality_issues.csv`. The run summary includes elapsed time, which varies.

Sparse means fewer than 100 trimmed native characters. Flagged-for-review totals count distinct pages with any quality flag other than overlapping duplicate removal alone. Review signals can overlap. The scan flagged 447 pages with potential equation issues and 209 pages with large raster regions. Either signal can occur on otherwise readable pages.

The target is 375 tokens with up to 60 tokens of prose overlap when it fits. Paragraph boundaries, compact worked examples, equations, and tables influence packing. Of the output chunks, 485 are in the 300–400 token band, 840 are shorter, and 12 are longer. Short pages and tails account for the lower median. Intact equations, tables, or worked examples may exceed the target up to the 512-token hard limit. Overlap can shrink or be skipped at a heading, protected block, page boundary, or when there is insufficient room.

## Manual inspection

Reviewed generated chunks against six rendered physical PDF pages. These checks sampled structure and fidelity.

| Textbook and PDF page | Observed result |
|---|---|
| DC, 10 | Fundamentals and the introduction remain searchable with repeated shadow text removed. Chapter and subsection labels stay in the same page-local record. |
| DC, 18 | Figure 1.7 produced an 11-row, 3-column grid, including the header. The temperature cells preserve the unit and equivalent columns without interleaving the sidebar. The two conversions still share one cell, and the table carries a review flag. |
| DC, 41 | Examples 2.5 and 2.6 stay with their surrounding text. The single-line multiplication is readable. Equation 2.8 retains its symbols but loses the fraction structure, so the chunk carries `equation_review`. |
| Semiconductor, 15 | The prose and variable-naming conventions remain readable, including the uppercase/lowercase distinction between device symbols. Some inline subscripts are flattened. |
| Semiconductor, 44 | Examples 2.3 and 2.4 remain in separate chunks. Units such as kΩ survive, but the division and subscript structure are incomplete. Both chunks carry `equation_review`. |
| Semiconductor, 218 | The render contains the 2N3055 thermal and electrical characteristics tables. The chunk preserves the caption and body prose and carries `image_table_untranscribed`. The table cells need a verified transcription. |

## Verified supplements

Save human-verified transcriptions under `data/supplements/` as UTF-8 JSONL and pass the file with `--supplements data/supplements/verified.jsonl`. Each row needs `book_id` (`fiore-dc` or `fiore-semiconductor`), the integer physical `pdf_page`, `bbox` as `[x0, y0, x1, y1]` in PyMuPDF page coordinates, `text`, and a nonempty `verified_by` reviewer identifier. Include row and column labels, units, and conditions when transcribing a table. The CLI checks metadata and bounds and retains the supplement as a separate source block with the `verified_transcription` method. The reviewer is responsible for comparing the transcription against the page render. The measured run used no supplements.

## Remaining limitations

The ruled-table pass runs on three previously identified DC pages, including page 18. Large-image flags are a triage aid for other figures or possible image tables. Math review is heuristic and cannot guarantee detection of every broken expression. Headings and reading order are inferred from geometry and type size, so complex layouts still need spot checks. The original native text and coordinates remain available for review. Ingestion uses no OCR, and retrieval and answer accuracy have yet to be measured.
