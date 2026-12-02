# Milestone 4 hybrid retrieval

## Implementation

The keyword index builds in memory over the same 1,337 chunk texts as the FAISS baseline. It uses BM25 with `k1=1.2`, `b=0.75`, and positive log inverse document frequency. The lexical tokenizer applies Unicode compatibility normalization and case folding to the search vocabulary, splits letters from numbers, and keeps decimals and Greek letters. It does not alter the chunk text or attach synthetic search terms. [Robertson and Zaragoza, *BM25 and Beyond*](https://doi.org/10.1561/1500000019)

Hybrid retrieval takes the top 20 chunks from each method for evaluation. It adds `1 / (60 + rank)` for each ranking in which a chunk appears, deduplicates by chunk ID, and breaks ties by best component rank and then chunk ID. Textbook ID, physical PDF page, and source blocks carry through from the original chunk. Different chunks on one page retain their individual ranks, as in the original benchmark. [Cormack, Clarke, and Büttcher, *Reciprocal Rank Fusion*](https://doi.org/10.1145/1571941.1572114)

## Reproduction

The original vector search remains the CLI default. Start with the validated chunk dataset and local vector index.

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.search --method bm25 --query "electric charge unit" --top-k 5
.\.venv\Scripts\python.exe -m circuitscholar.search --method hybrid --query "What is Ohm's law?" --top-k 5
.\.venv\Scripts\python.exe -m circuitscholar.compare_retrieval
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The comparison uses the benchmark SHA-256 from Milestone 3. It preserves the prior baseline evaluation and writes `artifacts/evaluation/retrieval_comparison.json` and `retrieval_comparison.csv`. The CSV includes ranked chunk IDs, scores, and page citations for every question and method.

## Measured results

| Method | Top-1 | Top-3 | Top-5 | MRR@5 | Mean query | Median query |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only | 6/15 (40.0%) | 12/15 (80.0%) | 12/15 (80.0%) | 0.5667 | 42.11 ms | 46.91 ms |
| BM25-only | 7/15 (46.7%) | 10/15 (66.7%) | 12/15 (80.0%) | 0.5856 | 4.42 ms | 4.12 ms |
| Hybrid RRF | 8/15 (53.3%) | 12/15 (80.0%) | 12/15 (80.0%) | 0.6667 | 44.36 ms | 44.30 ms |

The hybrid method earned two more first-place hits and a 0.1000 higher MRR@5 than vector-only. All three methods tied on the official top-five metric. The comparison run reproduced the original 15 ordered vector result lists. Its latency is a new measurement. The [original Milestone 3 baseline](vector-baseline-report.md) and the [Milestone 4 comparison summary](../evaluation/retrieval_comparison_summary.json) are kept separately.

### Rank changes and remaining misses

| Question | Frozen PDF page | Vector rank | BM25 rank | Hybrid rank |
|---|---|---:|---:|---:|
| Q04 · Electric charge unit | DC 18 | Miss | 1 | 1 |
| Q06 · Series voltage divider | DC 83 | Miss | Miss | Miss |
| Q10 · Breakdown voltage limiting | Semiconductor 49 | Miss | Miss | Miss |
| Q11 · Uppercase and lowercase resistor notation | Semiconductor 15 | 3 | Miss | Miss |

- **Q04:** The SI table ranked first in BM25 and seventh in vector search, which moved it to first in the fusion. Vector search ranked a chapter summary that names the coulomb first.
- **Q06:** DC page 83 was absent from both candidate lists of 20. Hybrid ranked worked problems with similar circuit wording, including a voltage divider applied to a different circuit on DC page 274.
- **Q10:** Semiconductor page 49 was absent from both candidate lists of 20. Hybrid retrieved the alternative Zener regulator discussion on Semiconductor page 78 at rank four. The frozen page 49 is the only page counted for this question.
- **Q11:** The supporting page dropped from vector rank three to fused rank nine and was absent from the BM25 top 20. Keyword normalization folds uppercase and lowercase to the same term, so the lexical signal cannot distinguish the case in this question. The original citation text retains the distinction.

The analysis used the original question text and labels throughout. It added no question-specific rules.

## Validation and limitations

All 21 tests passed in 36.872 seconds. The four new tests cover electronics tokens, keyword rank and ties, RRF scoring and deduplication, and preservation of physical page and textbook identity during fusion.

Latency measures one pass after a warm-up for each method on the Windows Intel Core i5-12450H with four PyTorch CPU threads. It includes the query embedding for vector and hybrid and excludes loading model and index files and constructing BM25. The sample has 15 queries. Results measure retrieval of the frozen pages and do not evaluate answer accuracy or behavior on unsupported questions.
