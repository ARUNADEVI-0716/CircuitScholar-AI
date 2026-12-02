# Milestone 3 vector baseline

## Reproduction

Use the approved Milestone 2 `data/processed/chunks.jsonl` and the pinned ingestion tokenizer. The baseline uses BAAI/bge-small-en-v1.5 snapshot `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384-dimensional normalized float32 embeddings, CPU inference, and FAISS `IndexFlatIP`. With normalized vectors, inner-product scores are cosine similarities. Short queries receive the model's retrieval instruction, and passages are embedded as stored. [Official BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m circuitscholar.build_index --download-model
.\.venv\Scripts\python.exe -m circuitscholar.search --query "What is Ohm's law?" --top-k 5
.\.venv\Scripts\python.exe -m circuitscholar.evaluate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The timed model download used ten official snapshot files and took **62.499 seconds** for **134,411,157 bytes**. It was performed before the build. The earlier revision used for the ingestion tokenizer returned HTTP 404 for `model.safetensors`. The selected snapshot's tokenizer SHA-256 matches the ingestion tokenizer. The dedicated PyTorch 2.8 CPU installation encountered `[WinError 5] Access is denied` on `torch\lib\shm.dll` during overlapping installs. The PyPI PyTorch 2.15.0 package reports a CPU runtime on the benchmark laptop.

The builder checks the ingestion token IDs against the sentence-transformer tokenizer across the corpus, saves row-ordered vectors and chunk IDs, and records fingerprints. The loader checks dataset and artifact hashes, dimensions, normalization, and the exact order of the persisted FAISS vectors against the embedding matrix. A valid index is reused. If the index file is lost and the vector cache still validates, the builder can recreate it from the vectors.

## Measured build

The Windows benchmark laptop has an Intel Core i5-12450H. The run used Python 3.11.9, four PyTorch CPU threads, batch size 16, sentence-transformers 5.1.2, transformers 4.57.6, PyTorch 2.15.0+cpu, and FAISS CPU 1.12.0.

| Measurement | Result |
|---|---:|
| Embedding matrix | 1,337 × 384 |
| FAISS entries | 1,337 |
| Model initialization, including imports | 28.055 s |
| Embedding generation, including tokenizer check | 173.175 s |
| Embedding matrix on disk | 2,053,760 bytes |
| FAISS index on disk | 2,053,677 bytes |
| Row and configuration manifest | 68,085 bytes |
| Total vector artifacts | 4,175,522 bytes (3.98 MiB) |

The input dataset SHA-256 is `92afc35d363d9212323819989285037e8294312f11a10ffbc8a26593995b2877`.

## Frozen benchmark

The [15 supported questions](../evaluation/questions.jsonl) contain seven DC and eight semiconductor questions, with three questions in each category: direct, paraphrased, terminology/component, numerical, and comparison/explanation. Questions and supporting pages were set from the original PDFs before the first retrieval run. The numerical formulas were visually verified on DC PDF pages 41 and 83 and Semiconductor PDF page 44. The evaluation checks the [benchmark SHA-256](../evaluation/questions.sha256) over UTF-8 text with normalized newlines. The [four unsupported prompts](../evaluation/unsupported_questions.jsonl) are reserved for later missing-evidence testing and are excluded from the denominator.

A hit requires the same textbook ID and one of the verified physical PDF pages at a retrieved chunk rank. Repeated pages remain at their original chunk ranks. MRR@5 uses the reciprocal of the first matching rank within five, with misses contributing zero. Query timing follows one warm-up and includes encoding and FAISS retrieval, with the model and index already loaded.

## Measured retrieval

| Metric | Vector-only baseline |
|---|---:|
| Top-1 supporting-page hit rate | 6/15 (40%) |
| Top-3 supporting-page hit rate | 12/15 (80%) |
| Top-5 supporting-page hit rate (official primary) | 12/15 (80%) |
| MRR@5 | 0.5667 |
| Mean warm query latency | 47.13 ms |
| Median warm query latency | 47.54 ms |

DC denotes *DC Electrical Circuit Analysis* and SD denotes *Semiconductor Devices*. All numbers are 1-based physical PDF pages. Scores are cosine similarities rounded to four decimals.

| Question | Frozen page | First matching rank | Retrieved pages and scores in rank order |
|---|---|---:|---|
| Q01 · Ohm's law | DC 79 | 2 | DC 83 (0.8453), DC 79 (0.8341), DC 83 (0.8191), DC 123 (0.8173), DC 149 (0.8078) |
| Q02 · Loop voltage balance | DC 82 | 2 | DC 96 (0.7871), DC 82 (0.7801), DC 115 (0.7522), DC 88 (0.7445), DC 82 (0.7426) |
| Q03 · Junction current balance | DC 115 | 1 | DC 115 (0.7811), DC 110 (0.7406), DC 112 (0.7341), SD 44 (0.7300), DC 127 (0.7269) |
| Q04 · Charge unit | DC 18 | Miss | DC 67 (0.6926), DC 373 (0.6747), DC 64 (0.6727), DC 47 (0.6710), DC 269 (0.6703) |
| Q05 · Efficiency | DC 41 | 1 | DC 41 (0.6950), DC 42 (0.6589), SD 409 (0.6385), DC 42 (0.6320), DC 67 (0.6277) |
| Q06 · Series voltage divider | DC 83 | Miss | DC 314 (0.7665), DC 145 (0.7544), DC 144 (0.7513), DC 148 (0.7483), DC 274 (0.7461) |
| Q07 · Superposition and power | DC 177 | 1 | DC 177 (0.7876), DC 127 (0.7841), DC 223 (0.7796), DC 112 (0.7778), DC 77 (0.7737) |
| Q08 · Fermi level | SD 22 | 1 | SD 22 (0.7379), SD 30 (0.6980), DC 67 (0.6658), DC 33 (0.6628), SD 90 (0.6625) |
| Q09 · Half-wave negative half-cycle | SD 64 | 2 | SD 65 (0.8150), SD 64 (0.7949), SD 233 (0.7905), SD 84 (0.7866), SD 74 (0.7789) |
| Q10 · Breakdown voltage limiting | SD 49 | Miss | SD 203 (0.7573), SD 78 (0.7469), DC 62 (0.7326), SD 260 (0.7324), SD 96 (0.7311) |
| Q11 · Resistor notation | SD 15 | 3 | SD 4 (0.6694), SD 457 (0.6551), SD 15 (0.6438), SD 3 (0.6413), DC 25 (0.6395) |
| Q12 · JFET terminals | SD 267 | 1 | SD 267 (0.7763), SD 272 (0.7275), SD 266 (0.7189), SD 291 (0.7047), SD 266 (0.7009) |
| Q13 · Two-diode loop | SD 44 | 3 | DC 230 (0.7905), SD 92 (0.7874), SD 44 (0.7872), SD 102 (0.7821), DC 74 (0.7741) |
| Q14 · Dopant comparison | SD 24 | 1 | SD 24 (0.8280), SD 26 (0.7760), SD 27 (0.7693), SD 25 (0.7665), SD 27 (0.7605) |
| Q15 · Full-wave negative half-cycle | SD 72 | 3 | SD 65 (0.7897), SD 86 (0.7852), SD 72 (0.7680), SD 233 (0.7523), SD 232 (0.7496) |

### Top-five misses

- **Q04.** DC page 67 names the coulomb, while the frozen SI table on DC page 18 gives both the unit and its symbol. The remaining hits discuss related units, schematic symbols, resistance, or capacitors.
- **Q06.** DC pages 144 and 274 apply voltage division to other circuits. Pages 314, 145, and 148 also contain series-resistor or voltage examples. The frozen page with the general voltage-divider formula did not appear.
- **Q10.** The highest-ranked page discusses transistor output limits. SD page 78 at rank two explains Zener regulation and provides related supporting evidence outside the frozen page set, so the query remains a benchmark miss.

The benchmark measures exact-page retrieval on a small, fixed sample. It does not grade answer correctness or unsupported-query handling. Qualitative analysis can identify useful alternate pages, but the reported metrics use the original frozen labels.

The measured [baseline summary](../evaluation/vector_baseline_summary.json) is saved with the benchmark. The local run also wrote `artifacts/evaluation/baseline_results.csv` with exact scores, chunk IDs, all retrieved ranks, and per-question latency.

## Validation

All **17 tests passed in 40.183 seconds**. The original nine ingestion tests ran alongside eight vector and evaluation tests. The new tests checked corpus-sized vectors and exact index row mapping, dimension and norm checks, score ordering, persistence and reload, citation metadata, invalid queries and top-k values, metric calculations, the frozen benchmark hash, stale input detection, and recovery from the saved vectors. The search CLI produced ranked textbook and PDF-page citations. A repeated build reported `reused_index`.
