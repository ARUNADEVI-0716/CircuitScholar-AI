# Milestone 7 answer quality and numerical reasoning

## Design and scope

The default structured engine takes 12 hybrid chunks, ranks sentence-centered spans, and chooses up to two exact excerpts. It uses lexical relevance to shortlist two spans per chunk and combines that score with cosine similarity from the existing BGE model. Context windows keep formula fragments with surrounding definitions when possible. Table rows and explicitly requested uppercase and lowercase symbols are considered separately. A second excerpt must add a query anchor or a requested symbol. Each excerpt keeps its own textbook title, physical PDF page, and original source offsets.

The optional `verified` engine uses an updated Qwen prompt to check the entire evidence bundle jointly. The prompt treats the JSON fields as untrusted data and requires each requested fact or side of a comparison. The historical `qwen` engine keeps the old selector and binary verifier. TinyBERT remains optional and was disabled for the comparisons.

The numerical engine accepts a bounded decimal/scientific notation grammar, explicitly maps supported units and SI prefixes, and binds inputs to a cataloged circuit layout. It uses exact SymPy rationals and fixed arithmetic. It does not execute user expressions or extracted equation strings. The answer includes recognized variables, converted inputs, substitution, result, and a citation anchored to the verified source passage. Source formulas are visually verified transcriptions. Raw quote text is preserved separately even when the PDF extraction flattened a denominator or subscript.

| Formula family | Verified source |
|---|---|
| Ohm’s law and resistive power | DC PDF page 79, equation 3.3 and Example 3.3 |
| Percent efficiency | DC PDF page 41, equation 2.8 |
| Series resistance | DC PDF page 77, equation 3.2 and Example 3.1 |
| Series voltage division | DC PDF page 83, equation 3.5 |
| Parallel resistance | DC PDF page 112, equation 4.3 |
| Capacitor stored energy | DC PDF page 262, equation 8.3 |
| Forward-biased series diode loop | Semiconductor PDF page 44, Example 2.3 |

Formula selection uses the verified catalog as a second evidence lookup. The source page can be outside the text retriever's top 12. Only catalog records anchored to existing chunks can support a calculation. The page match is checked separately from top-k retrieval in the comparison.

## Evaluation method

The original 15 supported and four unsupported prompts retain their original hashes and labels. The independent set adds four numerical, four conceptual, and two unsupported questions. It was frozen before evaluation. It uses new values and concepts and is a small holdout from the same textbook corpus. The calculator unit tests use separate inputs. [Independent question set](../evaluation/independent_answer_questions.jsonl)

All systems run locally. Standard Qwen uses the first five hybrid chunks, as in Milestone 6. Structured and bundle-verified answers use the first 12. These measurements therefore compare full answer pipelines, including the broader evidence pool. Benchmark outputs and traces go into the ignored `artifacts/evaluation/` directory. A manual review separately grades correctness and evidence relevance. A separate automated check compares numerical results using exact values and units and validates each citation against its original chunk and physical page range.

## Why Qwen rejected six supported questions

The rerun reproduced all 19 Milestone 6 output records. Each question below had at least one offered window from the frozen page. The prototype selected exactly one window and its verifier returned `N` in every case. The trace records the selected chunk and offsets, so these cases can be separated from a failure to retrieve the page.

| Question | Frozen physical page | Selected page | What the selected window omitted |
|---|---|---|---|
| Q03 | DC 115 | DC 115 | The rule mnemonic remained, while the three-branch example and explicit current balance were outside the window. |
| Q05 | DC 41 | DC 41 | The efficiency definition ended just before the formula. The window also contained an earlier power example. |
| Q07 | DC 177 | DC 177 | The window explained why power is nonlinear. The next paragraph supplies the procedure for adding individual linear responses. |
| Q09 | Semiconductor 64 | Semiconductor 65 | The window describes the opposite diode orientation, rather than the requested negative half-cycle in the original orientation. |
| Q12 | Semiconductor 267 | Semiconductor 267 | The window discussed swapping source and drain, without the earlier description of all three terminals. |
| Q15 | Semiconductor 72 | Semiconductor 86 | The selected window contained review prompts about rectifiers. The explanation of the negative half-cycle was on page 72. |

A synthetic unit test caught a generic routing error in an early structured build. The phrase “total resistance” in a diode-loop problem was taken as the requested output. The parser now distinguishes the requested quantity from supplied circuit terms. Final metrics use the corrected parser. No benchmark questions or labels were changed.

## Measured correctness and abstention

| Set and engine | Fully correct | Partial | Incorrect | Abstained on supported | Exact numerical results | Unsupported prompts rejected |
|---|---:|---:|---:|---:|---:|---:|
| Frozen · Qwen prototype | 3/15 | 2/15 | 3/15 | 7/15 | 0/3 | 4/4 |
| Frozen · Structured | 7/15 | 4/15 | 3/15 | 1/15 | 3/3 | 4/4 |
| Independent · Qwen prototype | 2/8 | 3/8 | 2/8 | 1/8 | 0/4 | 2/2 |
| Independent · Structured | 7/8 | 0/8 | 1/8 | 0/8 | 4/4 | 2/2 |
| Independent · Structured with Qwen verifier | 7/8 | 0/8 | 1/8 | 0/8 | 4/4 | 2/2 |

The seven checked answers were 70%, 8 V, and 0.00215 A on the frozen set, and 4.5 W, 2000 Ω, 0.01584 J, and 2010 Ω on the independent set. Each was graded against an exact value and SI unit. The verifier produced identical independent responses to structured mode, including its incorrect conductance response. Its revised prompt did not provide a quality gain on this holdout.

Of the six earlier supported abstentions, structured mode fully answered Q03, Q05 and Q12, partially answered Q07, and returned incorrect evidence for Q09 and Q15. Q12 combined two cited excerpts to identify the three JFET terminals and locate the source and drain. Q04 regressed from a correct charge-table answer to irrelevant or incomplete evidence. Q11 changed from a wrong answer to an abstention, and the exact-case distinction remains unresolved in this evaluation.

The independent structured run answered the JFET question using Semiconductor PDF page 269. The rendered page supports the decrease and cutoff, even though the frozen holdout listed pages 267 and 268. The holdout labels were retained.

### Citation provenance and relevance

| Set and engine | Valid provenance | Answers with at least one expected page | Fully relevant excerpts | Partially relevant | Irrelevant |
|---|---:|---:|---:|---:|---:|
| Frozen · Qwen | 8/8 | 4/15 | 3 | 2 | 3 |
| Frozen · Structured | 24/24 | 10/15 | 6 | 7 | 11 |
| Independent · Qwen | 7/7 | 4/8 | 2 | 3 | 2 |
| Independent · Structured | 10/10 | 6/8 | 7 | 0 | 3 |
| Independent · Structured with verifier | 10/10 | 6/8 | 7 | 0 | 3 |

Provenance shows that each excerpt matches the recorded chunk and physical PDF page. It does not establish that the excerpt answers the question. The larger evidence pool reduced abstentions and sometimes attached an unrelated second excerpt. The author graded the answers and each cited excerpt manually. The [review decisions](../evaluation/answer_quality_review.jsonl) and [machine-readable measurements](../evaluation/answer_quality_summary.json) retain the individual outcomes.

## CPU performance

The comparison used four threads on the Windows Intel Core i5-12450H. Latency includes retrieval and answering after one warm-up in each process and excludes initialization. Each question was timed once.

| Engine | Frozen mean / median | Independent mean / median | Peak resident process memory | Final private commit |
|---|---:|---:|---:|---:|
| Qwen prototype | 13.13 s / 15.68 s | 12.40 s / 11.13 s | 3.23 GiB | 5.79 GiB |
| Structured | 410 ms / 514 ms | 295 ms / 34 ms | 0.63 GiB | 2.76 GiB |
| Structured with Qwen verifier | — | 2.34 s / 113 ms | 3.24 GiB | 5.73 GiB |

The calculation and citation stage averaged 1.05 ms across the seven numerical questions, excluding retrieval. The independent medians are lower because four calculations and two external-evidence abstentions skip sentence embeddings and Qwen. The prototype replay took longer than the historical Milestone 6 timing despite reproducing its answers. The results describe the measured runs and are not a latency guarantee. The default engine adds no model files. It reuses the existing BGE weights, and SymPy was already present through PyTorch.

## Remaining limitations

The calculator covers the cataloged layouts with supplied, unambiguous quantities. It can decline unsupported units, expressions, multiple requested outputs, and network topologies. It does not infer missing conditions or repair arbitrary PDF equations. For conceptual answers, the extractive relevance heuristic can return review questions, omit a key half of a comparison, or attach unrelated context. The independent holdout is small and drawn from the same textbooks. Correct rejection on six unsupported prompts does not establish broad unsupported-query or prompt-injection performance.

## Validation

All 41 automated tests passed in 48.735 seconds, including eight new tests for formula selection, exact SI conversion, ambiguous inputs, source provenance, formula-aware spans, case-sensitive symbols, and multi-excerpt grounding. A live CLI check calculated 0.002 A from 6 V and 3 kΩ, displayed the SI conversion and substitution, and cited DC PDF page 79.
