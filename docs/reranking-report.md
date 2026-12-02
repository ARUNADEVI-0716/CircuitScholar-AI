# Milestone 5 cross-encoder reranking

## Configuration

The optional reranker uses the two-layer MS MARCO TinyBERT cross-encoder with the existing PyTorch and Transformers dependencies. The checkpoint is pinned to `81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc`. Weights and tokenizer checksums are verified at load. Every pair uses the original query and chunk text. Inputs allow up to 512 tokens, including pair special tokens, and only the passage may be truncated. The scorer runs on CPU in batches of eight and sorts 15 fused candidates by descending relevance logits. Equal scores retain the original RRF order. Citation metadata and the original RRF score remain attached to each hit. [TinyBERT model card](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2)

The experiment fixes the cross-encoder budget at 15 and doubles the approved per-method candidate depth from 20 to 40 and 80. The same BM25 and FAISS settings and frozen benchmark are used for every run. Plain hybrid and reranking share the exact same candidates within each comparison. These fixed depths are diagnostic settings. The default depth remains 20.

Candidate recall is the fraction of the 15 questions for which any candidate matches the expected book ID and physical PDF page. The union metric looks at all unique vector and BM25 candidates before fusion truncates the list. RRF top-15 recall measures the coverage the cross-encoder actually receives. Top-1, top-3, top-5, and MRR@5 are measured at chunk ranks, consistent with the original baseline.

## Reproduction

Use the [README commands](../README.md#cross-encoder-reranking) with the existing chunk data and FAISS index. The comparison writes `artifacts/evaluation/reranking_summary.json` and `reranking_comparison.csv`. The CSV contains component candidate ranks, first supporting-page ranks, the top five results and scores for both methods, and per-query latencies by depth. The measured [summary](../evaluation/reranking_summary.json) is also recorded with the benchmark.

## Candidate recall

| Candidates per method | Mean unique union size | Union recall | Fused top-15 recall |
|---:|---:|---:|---:|
| 20 | 32.0 | 13/15 (86.7%) | 13/15 (86.7%) |
| 40 | 64.8 | 15/15 (100%) | 13/15 (86.7%) |
| 80 | 130.0 | 15/15 (100%) | 13/15 (86.7%) |

Doubling to 40 surfaced both missing pages in the union. The fixed 15-chunk input to TinyBERT never included either page. Expanding to 80 added no page coverage on this benchmark.

## Rank and CPU latency

| Depth per method | Method | Top-1 | Top-3 | Top-5 | MRR@5 | Mean / median warm query |
|---:|---|---:|---:|---:|---:|---:|
| 20 | Hybrid RRF | 8/15 (53.3%) | 12/15 (80.0%) | 12/15 (80.0%) | 0.6667 | 32.80 / 30.01 ms |
| 20 | TinyBERT rerank | 7/15 (46.7%) | 9/15 (60.0%) | 13/15 (86.7%) | 0.5711 | 105.74 / 98.65 ms |
| 40 | Hybrid RRF | 8/15 (53.3%) | 12/15 (80.0%) | 12/15 (80.0%) | 0.6667 | 28.66 / 28.04 ms |
| 40 | TinyBERT rerank | 7/15 (46.7%) | 9/15 (60.0%) | 13/15 (86.7%) | 0.5711 | 101.33 / 95.90 ms |
| 80 | Hybrid RRF | 8/15 (53.3%) | 12/15 (80.0%) | 12/15 (80.0%) | 0.6667 | 28.58 / 28.49 ms |
| 80 | TinyBERT rerank | 7/15 (46.7%) | 9/15 (60.0%) | 12/15 (80.0%) | 0.5578 | 96.06 / 96.35 ms |

The depth-20 plain hybrid run reproduced all 15 ordered top-five lists from Milestone 4. At depth 20 the reranker added one top-five hit, lost one first-place hit and three top-three hits, and lowered MRR@5 by 0.0956. For example, Q07 fell from rank 1 to 3, Q01 from 2 to 5, and Q09 and Q15 from 2 to 4. Reranking remains opt-in. The benchmark is small, so the measured latency differences between depths do not establish a reliable ordering.

Timing was measured on the Windows Intel Core i5-12450H with four CPU threads. Each depth used a warm-up before collecting one paired measurement per question. End-to-end reranked latency includes vector encoding, BM25, fusion, and cross-encoder scoring. At depth 20 the cross-encoder step alone added **72.94 ms mean** and **68.89 ms median**. Startup is excluded. The six-file model snapshot took **8.00 s** to download from the pinned revision and occupies **18,498,133 bytes (17.64 MiB)**, including **17,552,980 bytes** of weights. The model has **4,386,049 parameters** and loaded in **0.094 s** after the embedding runtime was already loaded. The benchmark required no new dependencies.

## Formula, terminology, and symbol diagnostics

| Question | Supporting page | Candidate and ranking observations |
|---|---|---|
| Q06 · Series voltage divider | DC PDF 83 | The page first appeared at vector rank 22 and BM25 rank 44. The fused top 15 omitted it at every depth. The inspected source chunk contains the formula with flattened subscripts and explains the resistance ratio. The question gives concrete values, while that chunk uses symbolic quantities. |
| Q10 · Breakdown voltage limiting | Semiconductor PDF 49 | The page first appeared at vector rank 34 and was absent from the BM25 top 80. It never entered the fused top 15. The source uses the specific term *Zener*, while the question describes the behavior without naming the device. |
| Q11 · Resistor notation | Semiconductor PDF 15 | Vector placed the page third. Its RRF ranks were 9, 11, and 12 at the three depths. TinyBERT moved it to rank five at depths 20 and 40, then missed the top five at depth 80. Both BM25 and the reranker tokenizer collapse letter case. The original chunk preserves `R` and `r`, but the observed recovery does not establish that the model distinguishes the two symbols. |

These diagnostics used the original labels and scoring rules. The benchmark measures supporting-page retrieval. It does not measure formula interpretation, answer accuracy, or unsupported-query handling.

## Validation

All 26 tests passed in 85.832 seconds, including five new tests. They cover finite score and count checks, stable ties, citation preservation, the fixed candidate budget, candidate recall calculations, and a CPU integration test with the pinned model that exercises long-passage truncation and rejection of overlong queries.
