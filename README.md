# CircuitScholar AI

**An evidence-grounded electronics learning assistant**

**Understand concepts. Solve problems. Verify sources.**

CircuitScholar AI is a CPU-friendly Electronics Book Assistant designed for diploma and B.E. electronics students. It answers textbook-based questions, provides traceable source citations and solves supported numerical problems using symbolic mathematics.

Developed as a solo submission for the **EDIO Labs × SVCE AI & Research Internship Challenge 2026**.

## Project Overview

Electronics students often spend considerable time searching through lengthy textbooks to understand concepts, identify formulas and solve numerical problems.

CircuitScholar AI addresses this problem by combining semantic retrieval, keyword search, evidence selection and symbolic computation into a single question-answering system.

Unlike a general-purpose chatbot, the system grounds its answers in the supplied textbooks and provides the textbook title and physical PDF page number for verification.

## Key Features

- Streamlit chat with clickable examples, session history, a conversation reset and a processing indicator.
- Retrieval mode selection, live knowledge-base readiness and corpus statistics.
- Expandable textbook excerpts, actual per-answer latency and a separate evaluation tab.
- Textbook-grounded conceptual question answering.
- Semantic search using BGE embeddings and FAISS.
- BM25 keyword retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion.
- Cross-encoder reranking of the top 15 candidates.
- Focused evidence selection with source-offset validation.
- Step-by-step numerical calculations using SymPy.
- Textbook title and physical PDF-page citations.
- Insufficient-evidence detection.
- Local CPU inference without a mandatory external LLM API.
- Reproducible retrieval and answer-quality evaluation.

## Knowledge Sources

The system uses two electronics textbooks authored by James M. Fiore.

| Textbook | PDF pages processed | PDF pages indexed | Indexed chunks |
|---|---:|---:|---:|
| DC Electrical Circuit Analysis | 374 | 373 | 609 |
| Semiconductor Devices | 485 | 484 | 728 |
| **Total** | **859** | **857** | **1,337** |

The original textbooks are excluded from this repository. Users must place their copies from the official challenge archive in the local data directory.

## System Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Knowledge Preparation"]
        A["Electronics Textbooks"] --> B["PyMuPDF Extraction"]
        B --> C["Cleaning and Page-Aware Chunking"]
        C --> D["Chunks with Citation Metadata"]
        D --> E["BGE Embeddings and FAISS"]
        D --> F["BM25 Keyword Index"]
    end

    subgraph Runtime["Question Answering Pipeline"]
        Q["Streamlit or CLI Question"] --> API["Python Application and Cached Retrieval Resources"]
        API --> G["Semantic Retrieval"]
        API --> H["Keyword Retrieval"]
        E --> G
        F --> H
        G --> I["Reciprocal Rank Fusion"]
        H --> I
        I --> J{"Reranking Enabled?"}
        J -->|Yes| K["TinyBERT: Top 15 to Top 5"]
        J -->|No| L["Hybrid Top 12"]
        K --> M["Focused Evidence Selection"]
        L --> M
        M --> N{"Question Type"}
        N -->|Conceptual| O["Structured Answer Engine"]
        N -->|Numerical| P["SymPy Calculator"]
        O --> R["Evidence and Citation Validation"]
        P --> R
        R --> S{"Sufficient Evidence?"}
        S -->|Yes| T["Answer with Citations"]
        S -->|No| U["Insufficient Evidence"]
    end
```

Streamlit calls the reusable Python application directly, which shares the local embedding model, FAISS index and BM25 resources across conversations in the same process. TinyBERT loads on demand. The existing CLI uses the same retrieval and answering components.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| PDF processing | PyMuPDF |
| Tokenization | Hugging Face Tokenizers |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Vector search | FAISS CPU |
| Keyword search | BM25 |
| Hybrid ranking | Reciprocal Rank Fusion |
| Cross-encoder | ms-marco-TinyBERT-L2-v2 |
| Default answer engine | Structured evidence-grounded reasoning |
| Experimental generator | Qwen2.5-0.5B-Instruct |
| Symbolic mathematics | SymPy |
| Browser interface | Streamlit 1.52.2 |
| Model execution | PyTorch, Transformers, Sentence Transformers |
| Automated testing | Python unittest |
| Version control | Git and GitHub |

Install the pinned dependencies from [requirements.txt](requirements.txt). The default app runs on CPU with local model files and requires no API key or Qwen model.

## Textbook Processing

The ingestion pipeline extracts native PDF text using coordinate-aware processing and preserves physical page-level provenance.

Each chunk includes a unique identifier, textbook identity, physical PDF page, available section information, source-block references and extraction quality flags.

| Ingestion metric | Result |
|---|---:|
| PDF pages processed | 859/859 |
| Pages represented by chunks | 857 |
| Total chunks | 1,337 |
| Mean chunk length | 248.88 tokens |
| Maximum chunk length | 488 tokens |
| Duplicate chunk IDs | 0 |
| Missing required citation fields | 0 |
| Oversized chunks | 0 |
| Ingestion time | 47.541 seconds |

Chunks target approximately 375 tokens with up to 60 tokens of overlap. Each chunk remains within a single physical PDF page to preserve unambiguous citations.

Two pages containing only page-number footers were retained in the page records without generating meaningless chunks.

See [Ingestion Report](docs/ingestion-report.md) for implementation details.

## Retrieval Strategy

### Vector Search

The BGE-small embedding model converts textbook chunks and user questions into normalized 384-dimensional vectors.

FAISS IndexFlatIP performs similarity search over the textbook embeddings.

### BM25 Keyword Search

BM25 complements semantic retrieval by identifying exact terminology, component names and technical keywords.

The implementation uses:

- k1 = 1.2
- b = 0.75

### Hybrid Retrieval

Reciprocal Rank Fusion combines the rankings produced by vector search and BM25.

The fusion constant is 60, with an initial candidate depth of 20 per retrieval method.

### Cross-Encoder Reranking

The lightweight TinyBERT cross-encoder evaluates the relevance of the top 15 fused candidates and returns the highest-ranked five.

The reranker contains approximately 4.39 million parameters and occupies approximately 18.5 MB locally.

Reranking is configurable because it improves supporting-page coverage but introduces additional latency and can reduce early-rank performance.

## Grounded Answer Generation

The default structured answer engine selects focused textbook evidence rather than relying entirely on unconstrained language-model generation.

It:

1. Retrieves potentially relevant textbook passages.
2. Identifies evidence matching the requested concept.
3. Excludes review questions, unrelated headings and weak supplementary excerpts.
4. Preserves case-sensitive technical symbols.
5. Validates source offsets and citation metadata.
6. Returns an answer or an insufficient-evidence response.

An experimental Qwen2.5-0.5B-Instruct generator is also available. Evaluation showed that the structured engine achieved better answer correctness and lower CPU inference latency on the project benchmarks.

Therefore, structured reasoning is the default answer-generation approach.

## Numerical Problem Solving

Supported numerical questions are handled using SymPy.

The numerical pipeline identifies relevant quantities, selects a supported textbook formula, performs symbolic computation and returns the result with appropriate units and source citations.

This reduces reliance on language-model arithmetic and makes supported calculations reproducible.

The current solver supports a limited set of verified formula patterns rather than arbitrary circuit problems.

## Performance Evaluation

### Retrieval Benchmark

A frozen benchmark of 15 independently verified supporting-page questions was used for all retrieval methods.

The benchmark contains three questions from each category:

- Direct conceptual questions.
- Paraphrased questions.
- Electronics terminology and components.
- Numerical questions.
- Comparison and explanation questions.

Seven questions refer to DC Electrical Circuit Analysis and eight refer to Semiconductor Devices.

A retrieval hit occurs when a returned chunk matches the expected textbook and physical PDF page.

### Baseline vs. Improved Retrieval

| Retrieval method | Top-1 hit rate | Top-3 hit rate | Top-5 hit rate | MRR@5 |
|---|---:|---:|---:|---:|
| Vector-only baseline | 40.0% | 80.0% | 80.0% | 0.5667 |
| BM25 | 46.7% | 66.7% | 80.0% | 0.5856 |
| Hybrid retrieval | **53.3%** | 80.0% | 80.0% | **0.6667** |
| Hybrid + TinyBERT reranking | 46.7% | 60.0% | **86.7%** | 0.5711 |

The reranked results use a candidate depth of 20 per retrieval method.

On the same 15 questions, the measured challenge Top-5 supporting-page hit rate improved from **12/15 to 13/15**, an increase of **6.7 percentage points** over vector-only retrieval.

Hybrid retrieval improved Top-1 performance from 40.0% to 53.3% and achieved the highest MRR@5.

Reranking improved Top-5 coverage but reduced Top-1, Top-3 and MRR compared with plain hybrid retrieval.

Detailed results:

- [Vector Baseline Report](docs/vector-baseline-report.md)
- [Hybrid Retrieval Report](docs/hybrid-retrieval-report.md)
- [Reranking Report](docs/reranking-report.md)

### Answer Quality Evaluation

Answer correctness was evaluated separately from retrieval accuracy.

The evaluation contains 15 frozen supported questions, eight additional supported questions and six unsupported prompts.

| Answer engine | Frozen benchmark | Independent benchmark | Exact numerical answers |
|---|---:|---:|---:|
| Qwen prototype | 3/15 (20.0%) | 2/8 (25.0%) | 0/7 |
| Structured engine | 7/15 (46.7%) | 7/8 (87.5%) | 7/7 |
| Focused evidence, historical hybrid top-12 (M8) | **12/15 (80.0%)** | **8/8 (100%)** | **7/7** |
| Focused evidence, challenge reranked top-five (M10) | **12/15 (80.0%)** | **7/8 (87.5%)** | **7/7** |

Full correctness was graded manually. The historical hybrid run used 12 candidates with reranking disabled. The challenge run reranked 15 candidates with TinyBERT and passed five to the structured engine. Numerical calculations use the existing verified formula catalog.

### Historical Hybrid Top-12 Answer Quality (M8)

| Metric | Frozen set | Independent set |
|---|---:|---:|
| Fully correct answers | 12/15 | 8/8 |
| Partially correct answers | 1 | 0 |
| Incorrect answers | 2 | 0 |
| Abstentions on supported questions | 0 | 0 |
| Exact numerical answers | 3/3 | 4/4 |
| Valid citation provenance | 16/16 | 8/8 |
| Unsupported prompts rejected | 4/4 | 2/2 |
| Mean warm response latency | 1.58 s | 1.17 s |
| Median warm response latency | 1.83 s | 141 ms |

Across both sets, 21 of 24 cited excerpts were fully relevant, one was partially relevant and two were irrelevant.

Irrelevant excerpts decreased from 14/34 (41.2%) to 2/24 (8.3%) after focused evidence selection.

Citation provenance measures whether citations correctly map to their source text. Semantic relevance is evaluated separately.

See the [historical focused evidence report](docs/focused-evidence-report.md) for manual grading and evidence relevance.

### Challenge Reranked Top-Five Answer Quality (M10)

| Metric | Frozen set | Independent set |
|---|---:|---:|
| Fully correct answers | 12/15 | 7/8 |
| Partially correct answers | 0 | 0 |
| Incorrect answers | 2 | 1 |
| Abstentions on supported questions | 1 | 0 |
| Exact numerical answers | 3/3 | 4/4 |
| Valid citation provenance | 14/14 | 8/8 |
| Unsupported prompts rejected | 4/4 | 2/2 |
| Mean warm response latency | 317 ms | 261 ms |
| Median warm response latency | 313 ms | 99 ms |

Three challenge excerpts had valid provenance and were judged irrelevant. Latencies come from separate benchmark runs and should be read as observed timings. See the [challenge evaluation summary](evaluation/challenge_top_five_summary.json) for the grading notes and measurements.

### Mathematical presentation

Add `--steps` to the answer CLI to display given values, the source formula, substitution, exact calculation, and the final answer with units. The existing CLI output and `--json` schema remain available.

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.answer --steps --query "What current flows through a 3 kΩ resistor with 6 V across it?"
```

Streamlit renders those five steps with LaTeX, highlights the final answer and displays exact evidence with physical PDF-page citations in a separate panel. The renderer covers the existing formula catalog.

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Internet access for initial dependency and model downloads
- The two supplied electronics textbook PDFs

The system was developed and evaluated on a Windows laptop with an Intel Core i5 processor using CPU inference.

### 1. Clone the Repository

```powershell
git clone https://github.com/ARUNADEVI-0716/CircuitScholar-AI.git
cd CircuitScholar-AI
```

### 2. Create the Python Environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Add the Textbooks

Place the following files from the official challenge archive in `data/raw/`:

```text
data/raw/
    Fiore_DC_Electrical_Circuit_Analysis.pdf
    Fiore_Semiconductor_Devices.pdf
```

The textbooks are not included in the GitHub repository.

### 4. Download the Ingestion Tokenizer

```powershell
New-Item -ItemType Directory -Force artifacts/ingestion | Out-Null

curl.exe -fL -o artifacts/ingestion/bge-tokenizer.json https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/88885630388d6249d876a3ab145b78b34665b79a/tokenizer.json
```

### 5. Generate the Textbook Dataset

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.ingest
```

### 6. Build the Vector Index

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.build_index --download-model
```

The first execution downloads the embedding model. Subsequent runs can reuse the local model and generated index.

### 7. Run the Electronics Assistant

Start the Streamlit app from the repository root and open `http://127.0.0.1:8501`.

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

Hybrid is the default and supplies 12 chunks to the structured answer engine. For the submission demo, complete the one-time TinyBERT setup below and select **Challenge reranking** in the sidebar. This scores 15 hybrid candidates and supplies five chunks. Readiness and corpus counts come from the loaded index.

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.compare_reranking --download-reranker --output artifacts/evaluation/setup
```

This downloads the optional local reranker and saves a retrieval comparison under the ignored setup directory. Wait for **Knowledge base ready** after selecting the mode in Streamlit.

The CLI remains available.

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.answer --query "What is Ohm's law?"
```

Numerical example:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.answer --query "What current flows through a 3 kΩ resistor with 6 V across it?"
```

The default structured answer engine does not require an external LLM API key.

## Search Modes

Vector-only retrieval:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.search --method vector --query "What is Ohm's law?" --top-k 5
```

BM25 retrieval:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.search --method bm25 --query "What is Ohm's law?" --top-k 5
```

Hybrid retrieval:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.search --method hybrid --query "What is Ohm's law?" --top-k 5
```

Reranked retrieval:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.search --method reranked --query "What is Ohm's law?" --top-k 5
```

## Example Questions

### Conceptual Questions

- What is Ohm's law?
- What is the difference between resistance and resistivity?
- What is the SI unit of electric charge?
- What is a semiconductor?

### Numerical Questions

- What current flows through a 3 kΩ resistor with 6 V across it?
- Calculate the power dissipated by a resistor when voltage and current are known.

### Unsupported Questions

- Who won the latest FIFA World Cup?
- What is today's stock market price of Apple?

These are suggested example inputs. The benchmark results above refer only to the evaluated question sets.

## Reproducing the Evaluation

Evaluate the app’s challenge mode independently of the historical hybrid benchmark.

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.compare_answers --challenge-top-five --output artifacts/evaluation/reproduced-challenge
```

On the existing frozen and independent sets, challenge mode answered 12/15 and 7/8 fully correctly, solved 7/7 numerical questions and abstained on all six unsupported prompts. The historical hybrid top-12 results were 12/15 and 8/8 fully correct. See the [challenge evaluation summary](evaluation/challenge_top_five_summary.json) for timings, citation checks and manual grading.

Vector baseline:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.evaluate --output artifacts/evaluation/reproduced-vector
```

Hybrid retrieval comparison:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.compare_retrieval --output artifacts/evaluation/reproduced-retrieval
```

Reranking comparison:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.compare_reranking --output artifacts/evaluation/reproduced-reranking
```

Historical hybrid top-12 configuration:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.compare_answers --engine structured --output artifacts/evaluation/reproduced-hybrid
```

Frozen question files and their SHA-256 fingerprints are retained to support reproducible comparisons.

## Repository Structure

```text
CircuitScholar-AI/
├── circuitscholar/
│   ├── application.py
│   ├── pdf_extraction.py
│   ├── chunking.py
│   ├── ingest.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── build_index.py
│   ├── bm25.py
│   ├── hybrid.py
│   ├── reranker.py
│   ├── search.py
│   ├── generation.py
│   ├── grounding.py
│   ├── structured_answers.py
│   ├── numerical.py
│   ├── math_presentation.py
│   ├── answer.py
│   └── evaluation modules
├── data/
│   ├── raw/
│   └── processed/
├── artifacts/
├── evaluation/
├── tests/
├── docs/
├── .streamlit/config.toml
├── streamlit_app.py
├── requirements.txt
├── AGENTS.md
├── .env.example
├── .gitignore
└── README.md
```

Generated textbook content, model weights, embeddings, indexes and local environment files are excluded from version control.

## Automated Testing

Run the complete test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run after generating the corpus and indexes and setting up the local reranker. Tests cover ingestion, metadata preservation, retrieval, grounding, structured answers, mathematical formatting and backend integration.

Final validation on 2 December 2026 passed **52/52 tests in 97.543 seconds** on Windows. `python -m pip check` reported no broken requirements.

The Milestone 11 Streamlit smoke test verified both retrieval modes, conceptual and numerical answers, unsupported questions, LaTeX rendering, physical-page citations, conversation reset and resource reuse.

## Submission Media
### Application Homepage
<img width="1900" height="927" alt="Screenshot 2026-12-02 212446" src="https://github.com/user-attachments/assets/18735b85-087e-4bda-a8be-e776fbb6c9d0" />

### Conceptual Question Answering
<img width="1887" height="862" alt="Screenshot 2026-12-02 221719" src="https://github.com/user-attachments/assets/254fd3d8-78a0-4f7c-81ef-47d186547362" />

### Step-by-Step Numerical Solution
<img width="1882" height="910" alt="Screenshot 2026-12-02 212538" src="https://github.com/user-attachments/assets/56a219e2-f537-455c-995a-a4de5687f3d0" />

### Retrieval and Evaluation Results
<img width="1862" height="836" alt="Screenshot 2026-12-02 212603" src="https://github.com/user-attachments/assets/e0078640-2590-4cb5-bdc3-c0237a2df329" />


## Demo Video

[Watch the CircuitScholar AI Demo](https://drive.google.com/file/d/1l5f8Sv2nI58XXZdpqryfgIsQxTP1akHW/view?usp=sharing)

The demo covers the application architecture, retrieval evaluation,
conceptual question answering, step-by-step numerical solutions,
textbook citations, and insufficient-evidence handling.

## Live Application

[Launch CircuitScholar AI](https://circuitscholar-ai-mazv5c68iexso2akmvj2re.streamlit.app)

Hosted on Streamlit Community Cloud.
The application runs without paid AI APIs.

## Known Limitations

- Image-only tables and circuit diagrams are not fully interpreted.
- Some stacked fractions and subscripts require visual verification.
- Numerical reasoning is limited to supported formula patterns.
- The historical hybrid run gave two incorrect and one partially correct frozen answer. The challenge run gave two incorrect frozen answers, abstained on a case-sensitive definition and answered one independent transistor question incorrectly.
- Reranking improved Top-5 supporting-page coverage on the frozen benchmark. Top-1, Top-3 and MRR@5 were lower than hybrid alone.
- Benchmark results are based on a limited evaluation dataset and do not establish accuracy for all electronics questions.
- Conversation history is kept in the current browser session. Each question is evaluated independently.
- The five-chunk challenge mode can miss exact definitions or closely related concepts. Restart Streamlit after rebuilding local indexes so the process reloads them.

## Future Enhancements

- Circuit diagram understanding.
- Advanced mathematical expression extraction.
- Broader symbolic circuit-solving capabilities.
- Multilingual question answering.
- Interactive learning and practice quizzes.
- Expanded textbook and component knowledge sources.

## Acknowledgements

- EDIO Labs and SVCE for organizing the AI & Research Internship Challenge.
- James M. Fiore for the electronics textbooks used as the knowledge sources.
- The open-source communities behind PyMuPDF, FAISS, Hugging Face, PyTorch and SymPy.
