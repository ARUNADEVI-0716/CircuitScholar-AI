# CircuitScholar AI

An Electronics Book Assistant for diploma and B.E. electronics students, built as a solo entry for the EDIO Labs / SVCE AI & Research Internship challenge.

## Official challenge requirements

Source: EDIO Labs / SVCE, *Build an Electronics Book Assistant*, PDF page 1 of the supplied challenge brief.

| Area | Requirement |
|---|---|
| Book chat | Answer from the two supplied James M. Fiore textbooks. Cite the textbook title and PDF page. Explicitly say when the textbooks do not support an answer. |
| Hybrid search | Combine vector search with BM25, rerank the top 15 candidates, and pass the best five to the answer model. The brief suggests solo entrants can defer reranking initially. The project plan retains it. |
| Calculator | Use SymPy for numerical steps and cite the source page for textbook formulas. |
| Evaluation | Use the same 10–15 questions for vector-only and improved retrieval. Report top-5 hit rate in one comparison table. A hit requires the expected supporting page in the first five results. |
| Deliverables | Submit a repository containing the working app and setup instructions, a README with an architecture diagram and baseline versus improved results, and a short demo video. Make both links accessible to reviewers. Keep the PDFs out of the repository. |
| Submission | Original applicants only. Submit once per team or solo entrant during the 2 December 2026 window from 2:00 PM to 11:59 PM IST. The Electronics Reference Pack is optional. [Official submission form](https://docs.google.com/forms/d/e/1FAIpQLSdVr2Zmajcgcy51yypHnzruthp5STiWpDPQrUCqq3-oapJ7aA/viewform) |

The brief suggests validating prose, equations, and tables first, then chunking by section into `chunks.jsonl` with document, section, and page metadata. It targets a basic end-to-end answer by 4 hours 30 minutes of build time. Circuit image understanding, multilingual support, a component database, and quizzes are future work.

## Setup on Windows

From the project root in PowerShell, place the two named PDFs from the official archive in `data/raw/`. With Python 3.11 installed, create the environment if needed and install the dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The assessment runs locally on CPU and needs no API key. The [extraction report](docs/pdf-assessment.md) includes the command, sample pages, and observed results.

## Regenerate and validate the ingestion dataset

```powershell
New-Item -ItemType Directory -Force artifacts/ingestion | Out-Null
curl.exe -fL -o artifacts/ingestion/bge-tokenizer.json https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/88885630388d6249d876a3ab145b78b34665b79a/tokenizer.json
.\.venv\Scripts\python.exe -m circuitscholar.ingest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tokenizer download is needed once. Subsequent ingestion runs use the pinned file locally. Every chunk stays on a single physical PDF page and carries source block coordinates. See the [ingestion report](docs/ingestion-report.md) for results, quality flags, configuration, and the verified-transcription format.

Milestone 2 processed all **859 PDF pages** and generated **1,337 chunks** covering **857 pages** in **47.541 seconds**. The maximum was 488 tokens including special tokens. Two page-number-only pages were retained in the page dataset. The run found zero duplicate IDs, missing required citation fields, or oversized chunks.

## Vector search and evaluation

Use the existing `data/processed/chunks.jsonl` and ingestion tokenizer when available. After installing the updated requirements, run these commands from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.build_index --download-model
.\.venv\Scripts\python.exe -m circuitscholar.search --query "What is Ohm's law?" --top-k 5
.\.venv\Scripts\python.exe -m circuitscholar.evaluate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Use `--download-model` for the first build. Subsequent builds can reuse a verified index or cached vectors. The default CPU settings are `--batch-size 16 --threads 4`. Search and evaluation use local model files, verify the chunk fingerprint, and reject a stale index. The FAISS results preserve textbook identity and physical page numbers.

The benchmark measures retrieval of independently verified supporting pages at the chunk ranks. The four unsupported prompts are reserved for later testing. See the [vector baseline report](docs/vector-baseline-report.md) for the measured results and reproducibility details.

| Retrieval | Top-1 hit rate | Top-3 hit rate | Top-5 hit rate | MRR@5 |
|---|---:|---:|---:|---:|
| Vector-only baseline | 6/15 (40%) | 12/15 (80%) | 12/15 (80%) | 0.5667 |

## Hybrid retrieval

The search CLI defaults to vector-only. Use `--method bm25` for keyword search or `--method hybrid` for reciprocal rank fusion. Compare the three on the same frozen questions:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.search --method hybrid --query "What is Ohm's law?" --top-k 5
.\.venv\Scripts\python.exe -m circuitscholar.compare_retrieval
```

The comparison writes separate artifacts and preserves the original baseline. See the [hybrid retrieval report](docs/hybrid-retrieval-report.md) for measured results, timing, and the analysis of changed ranks.

## Cross-encoder reranking

TinyBERT adds an optional CPU reranking stage for the top 15 fused candidates. The search CLI keeps its existing vector default. To compare reranked and plain hybrid retrieval across fixed candidate depths:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.compare_reranking --download-reranker
.\.venv\Scripts\python.exe -m circuitscholar.search --method reranked --query "What is Ohm's law?" --top-k 5
```

Omit `--download-reranker` after the pinned local snapshot is available. See the [reranking report](docs/reranking-report.md) for candidate coverage, measured latency, and changes in ranking.

| Path | Purpose |
|---|---|
| `circuitscholar/` | PDF ingestion, CPU vector search, and benchmark tooling |
| `data/raw/` | Local copies of the official PDFs |
| `data/processed/` | Generated page and chunk JSONL records |
| `artifacts/pdf-audit/` | Generated JSON metrics and sample TXT/PNG pairs |
| `artifacts/ingestion/` | Local tokenizer, dataset metrics, and page quality flags |
| `artifacts/models/`, `artifacts/vector_index/` | Local model, embeddings, index, and row manifest |
| `evaluation/` | Frozen supporting-page benchmark and separate unsupported prompts |
| `tests/` | Unit and full-corpus checks |
| `docs/` | Verified assessment findings |

## Proposed architecture

```mermaid
flowchart LR
    PDF[Fiore PDFs] --> Extract[PyMuPDF extraction and section chunking]
    Extract --> Chunks[chunks.jsonl with title, section, and PDF page]
    Chunks --> Dense[BGE-small and FAISS CPU]
    Chunks --> Sparse[BM25]
    UI[Streamlit] --> Dense
    UI --> Sparse
    Dense --> RRF[Reciprocal Rank Fusion]
    Sparse --> RRF
    RRF --> Rerank[Cross-encoder reranks top 15]
    Rerank --> Gemini[Gemini receives up to 5 evidence passages]
    Gemini --> Calc[SymPy calculation when needed]
    Gemini --> Verify[Citation validation and evidence fallback]
    Calc --> Verify
    Verify --> UI
```

Persist indexes locally and cache model loading. Use CPU inference, bounded batches, and rerank at most 15 candidates per query. Benchmark on the target Windows Intel i5 before declaring performance acceptable. Gemini handles language generation remotely. Preserve physical 1-based PDF page identifiers through indexing and use only retrieved, verified references in answers.

## Milestones and acceptance criteria

| Milestone | Acceptance criteria |
|---|---|
| 1. Brief and extraction audit | Verify the brief, scan every page of both PDFs, visually compare prose, equations, and tables in each, and record reproducible metrics and limitations. |
| 2. Structured ingestion | Write `chunks.jsonl` with stable IDs, textbook title, section, and physical page metadata. Spot-check sample chunks against their source pages and flag uncertain formulas and table cells. |
| 3. Vector baseline and evaluation dataset | Build a reusable FAISS CPU index with BGE-small and measure retrieval on 15 frozen, independently verified supporting-page questions. |
| 4. Hybrid retrieval | Compare FAISS, BM25, and reciprocal rank fusion on the frozen supporting-page benchmark. Verify that all methods preserve citation metadata. |
| 5. Reranking and quality improvement | Rerank the top 15 fused candidates on CPU. Compare plain and reranked hybrid retrieval and measure candidate recall at fixed depths. |
| 6. Answering and UI | Pass up to five evidence passages to Gemini. Verify page citations, the missing-evidence response, and SymPy calculations. Run Streamlit on Windows CPU. |
| 7. Submission readiness | Verify fresh setup, README diagram and results, PDF and secret exclusions, and reviewer access to the repository and demo links. Submit once through the official form. |

Validate each milestone and obtain approval before starting the next one.
