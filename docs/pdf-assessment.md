# Milestone 1 PDF extraction assessment

The input archive was adjacent to the project in Downloads. The official brief and the two required books were extracted into the ignored `data/raw/` directory. The optional reference pack was left in the archive.

## Reproduce on Windows

```powershell
$dc = 'Fiore_DC_Electrical_Circuit_Analysis.pdf'
$semi = 'Fiore_Semiconductor_Devices.pdf'
.\.venv\Scripts\python.exe -m circuitscholar.pdf_audit "data/raw/$dc" "data/raw/$semi" `
  --sample "${dc}:10" --sample "${dc}:18" --sample "${dc}:41" `
  --sample "${semi}:15" --sample "${semi}:44" --sample "${semi}:218"
```

The CLI writes `artifacts/pdf-audit/summary.json` and local PNG/TXT sample pairs. It uses PyMuPDF sorted native text, with no OCR. Counts include internal whitespace after trimming the ends. A sparse page has 1–99 characters. Sparse pages are triage candidates. Character counts measure coverage and can be affected by duplicated text and spacing.

## Full-corpus coverage

Run completed with Python 3.11.9 and PyMuPDF 1.26.7.

| Textbook | PDF pages | Nonempty | Empty | Sparse PDF pages | Median characters |
|---|---:|---:|---:|---|---:|
| *DC Electrical Circuit Analysis: A Practical Approach* | 374 | 374 | 0 | 2, 29, 73, 169, 259, 293 | 2102.5 |
| *Semiconductor Devices: Theory and Application*, 2nd ed. | 485 | 485 | 0 | 2, 6, 347 | 1940 |

## Visual review

Each row compares the rendered page with its text export. All page references are physical, 1-based PDF pages.

| Textbook | PDF page | Characters | Observed result |
|---|---:|---:|---|
| DC Electrical Circuit Analysis | 10 | 2693 | Body prose and learning-objective bullets remain readable. The chapter and section headings have duplicated words and numbers. |
| DC Electrical Circuit Analysis | 18 | 3570 | The SI-unit table in Figure 1.7 yields native text, but the plain text interleaves the sidebar with table content and separates multiline temperature cells. A separate PyMuPDF table probe detected an 11-row, 3-column grid. |
| DC Electrical Circuit Analysis | 41 | 1882 | The single-line power calculation in Example 2.5 is readable. The stacked efficiency fraction in equation 2.8 loses its division structure, and diagram labels intrude into nearby prose. |
| Semiconductor Devices | 15 | 2739 | Prose and the variable list are readable, with duplicated heading words and flattened inline subscripts. |
| Semiconductor Devices | 44 | 2051 | The diode example keeps its surrounding prose and reported result. Stacked numerator/denominator structure and subscripts are lost or reordered, and figure captions share lines with the problem text. |
| Semiconductor Devices | 218 | 498 | The 2N3055 thermal and electrical characteristics tables in Figure 8.17c are legible in the render. The native export contains the caption and surrounding prose but no table cells. |

## Recommended ingestion changes

- Start with native text and coordinate-aware extraction. Deduplicate only overlapping matching text, use heading positions to preserve sections, and isolate sidebars, captions, and page footers from body text.
- Use table detection on ruled native tables and compare extracted row, column, header, and unit relationships against the rendered pages. Use targeted OCR or verified transcription for image-only table regions, preserving row labels, conditions, and units.
- Preserve equation regions and use coordinates or verified transcription to recover fraction boundaries and subscripts. Verify formula representations against the rendered page before using them with SymPy.
- Flag sparse pages and image regions for review. Page 218 shows why nonempty page text alone cannot establish table coverage. Keep unverified cells, graph readings, and formulas out of answer evidence.

This audit measures native extraction coverage and spot-checks layout fidelity. It does not measure retrieval or answer accuracy.
