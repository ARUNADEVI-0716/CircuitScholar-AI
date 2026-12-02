# Milestone 6 evidence-grounded answers

## Model and answer design

The project requires textbook-grounded answers, physical PDF-page citations, and operation on a Windows Intel i5 without a dedicated GPU. This milestone uses `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775` on the existing local PyTorch and Transformers stack. The laptop has 15.70 GiB of physical RAM. Local inference avoids API credentials, usage fees, and transferring textbook excerpts to an external service. It replaces the original Gemini plan for this milestone. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

Hybrid search supplies up to five chunks. The application ranks source windows within each chunk by lexical overlap and gives the local model up to two per chunk. The model can select only an offered label or abstain. A second constrained decision checks whether the chosen excerpt directly supports the actual question. The application renders the original excerpt verbatim, including punctuation, case, electrical symbols, and units. It constructs the citation from validated chunk metadata and exact offsets. An abstention emits no citation.

The application JSON-encodes questions and retrieved text and escapes chat delimiters before tokenization. It gives the model no tools and accepts only allowed decision tokens, so model output cannot supply executable instructions, a fake page number, or invented answer text. Malicious prose can still influence which excerpt the model selects. Confirmation from the same model is a heuristic, and exact provenance alone cannot establish relevance.

The numerical mode can present source formulas or relationships and indicates that a checked numeric result is unavailable. It does not repair uncertain subscripts or fraction layout or reuse an example's values as the user's result. The separate SymPy calculator is still needed for the official numerical requirement.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.evaluate_answers --download-generator
.\.venv\Scripts\python.exe -m circuitscholar.answer --query "What equation relates electrical power to current and voltage?"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Omit the download flag once the pinned model files are available. The evaluation uses default hybrid retrieval with TinyBERT disabled. Pass `--rerank` to choose optional TinyBERT. The benchmark runs once per question after one warm-up. It writes timings and citation checks to `artifacts/evaluation/answer_summary.json` and full responses and source offsets to `artifacts/evaluation/answer_results.jsonl`. These files are Git-ignored.

## Review method

Evaluation preserves the 15 frozen supporting-page questions and the four original unsupported prompts. Automated validation checks that each citation matches retrieved metadata, the exact chunk substring, and an in-range physical page in the original PDF. A separate frozen-page match reports whether a cited page was in the benchmark labels. It is possible for an alternative page to support an answer.

The manual rubric scores a supported question as correct when the returned text directly answers every requested fact. Partial means that it provides correct but incomplete facts or a usable relationship without the requested result. An incorrect answer returns a different claim or lacks the required evidence. Abstentions count as non-correct on supported questions. For evidence support, count whether the cited excerpt fully, partially, or fails to support the requested answer. An unsupported prompt is handled correctly only when the system abstains.

## Measured answer and citation quality

| Measure | Result |
|---|---:|
| Fully correct supported questions | 3/15 (20.0%) |
| Partially correct supported questions | 2/15 (13.3%) |
| Incorrect excerpts returned | 3/15 (20.0%) |
| Abstentions on supported questions | 7/15 (46.7%) |
| Exact citation provenance and physical page in range | 8/8 emitted citations |
| Citation to a frozen supporting page | 4/8 emitted citations |
| Cited excerpts with full / partial / no evidence support | 3 / 2 / 3 of 8 |
| Correct abstentions on the unsupported prompts | 4/4 |
| Complete results for numerical questions | 0/3 |

Q02, Q04, and Q08 were fully correct. Q01 named the correct method but omitted the requested expression. Q13 supplied part of the two-diode formula, and its division structure remained incomplete in the extracted text. Q10 returned capacitor breakdown instead of Zener regulation, Q11 returned copyright material instead of symbol definitions, and Q14 returned carrier information instead of dopant electron counts. All three incorrect excerpts came from real, accurately located pages, but their citations did not support the requested answers. Six of the seven supported abstentions occurred despite retrieval of the frozen supporting page. The results show weaknesses in selecting and confirming an excerpt as well as in retrieval.

The four unsupported prompts all received the insufficient-evidence message and no citation. This small set covers current prices, project configuration, a device measurement, and a private outcome. It does not establish broader abstention or prompt-injection performance.

See the [per-question manual grades](../evaluation/answer_review.jsonl) and the [measured summary](../evaluation/answer_evaluation_summary.json). The review file contains no textbook excerpts. Neither the question text nor its frozen supporting-page labels were changed.

## CPU latency and memory

The run used four CPU threads on the Windows Intel Core i5-12450H. Timing covers 19 warm queries after one warm-up and excludes model loading. Generation includes evidence window selection and one or two constrained model decisions.

| Stage | Mean | Median | Maximum |
|---|---:|---:|---:|
| Retrieval | 45.16 ms | 40.05 ms | 106.78 ms |
| Generation and citation validation | 8.25 s | 8.19 s | 15.78 s |
| End to end | 8.30 s | 8.22 s | 15.89 s |

The generator snapshot occupies **953.28 MiB** and downloaded in **168.49 s**. Loading it after retrieval initialization took **2.99 s**, including checksum validation. The entire process had a **2.48 GiB working set** after the benchmark, a **3.24 GiB peak working set**, and **5.76 GiB of private committed memory** at the final checkpoint. Private commitment is an allocation measure. The working set reports resident memory. The working set rose from **0.44 GiB** with retrieval loaded to **2.32 GiB** after the generator loaded.

The extractive approach preserves canonical text when selected and cannot recover missing PDF glyphs or make a cross-page synthesis. Formula mode can decline to compute and cannot replace a checked calculator. Ranking, relevance checking, and CPU latency need further work before this is suitable as a student-facing answer feature.

## Validation

All 33 automated tests passed in 56.214 seconds, including seven new grounding tests. They check exact text and symbol preservation, validated offsets and page numbers, abstention, forged metadata, escaped chat delimiters, and formula display. The live power-formula CLI check completed and rendered a valid citation, but the selected passage omitted the requested power formula. That separate check did not enter the frozen benchmark totals.
