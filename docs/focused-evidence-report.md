# Milestone 8 focused evidence selection

Milestone 7's 14 irrelevant excerpts included review questions and headings selected as answers, and supplementary passages that shared vocabulary without supporting the requested fact. The revised structured selector filters those non-answer passages, recognizes table rows with multiword labels, and retains adjacent explanatory sentences. A supplementary excerpt now needs to satisfy a missing exact symbol or add at least two anchors to a multipart question. Outside explicit comparisons, supplementary evidence stays on the primary excerpt's physical page.

Explicit symbol requests look for an alternating symbol-definition list on a retrieved physical page. This can recover an intact list in another chunk on that page. The selector matches Unicode letters case-sensitively, copies the original definition rows, and validates each source offset independently.

The calculator, hybrid retriever, default engine, and evaluation labels are unchanged. No models or dependencies were added. Reproduce the 29-question run with:

```powershell
.\.venv\Scripts\python.exe -m circuitscholar.compare_answers --engine structured --output artifacts/evaluation/milestone8
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Results

| Set | Fully correct | Partial | Incorrect | Supported abstentions | Exact numerical | Valid citations | Unsupported rejected |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 12/15 | 1 | 2 | 0 | 3/3 | 16/16 | 4/4 |
| Independent | 8/8 | 0 | 0 | 0 | 4/4 | 8/8 | 2/2 |

Manual review rated 21 of 24 excerpts fully relevant, one partially relevant, and two irrelevant. Milestone 7 had 14 irrelevant excerpts out of 34. The two remaining failures, Q09 and Q10, were primary selections about a different diode orientation or component. Q01 gave a signed circuit example without stating the general voltage-drop formula explicitly. All other supported answers were fully correct on these sets. The recovered unit-table row answered Q04, while two exact definitions on Semiconductor PDF page 15 correctly distinguished `R` from `r` for Q11. Citation provenance and semantic relevance were scored separately.

Warm end-to-end latency on the Intel i5, four threads, was 1.58 s mean and 1.83 s median on the frozen set, and 1.17 s mean and 141 ms median on the independent set. This run was slower than Milestone 7, including at retrieval. A single timed pass cannot isolate the cause.

All 44 tests passed, including three new selection tests. The underlying retrieval baseline, Milestone 7 measurements, and question files were preserved.
