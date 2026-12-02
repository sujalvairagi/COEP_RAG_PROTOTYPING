# Chunking and retrieval test plan — 2026-10-05

## Decision to make

Determine whether a change to chunking or retrieval materially improves answers about COEP admissions, academics, fees, hostels, faculty, notices, and downloaded PDFs. Do not judge a method by vector count alone. Keep the current production index intact during experiments.

The latest reports show 2,118 crawled text files, 118,725 newly reported chunks, and 118,758 LangChain Documents/vectors. The 33-item difference suggests old files may have remained in the chunk directory and entered the index. The corpus also includes extracted content from 1,495 downloaded assets. These are source files/assets versus chunks, not 118,000 distinct source documents.

## First, establish a trustworthy baseline

1. Snapshot the current source-file list, chunking configuration, index path, and reports. Record counts by source, domain, and block type. Do not rerun crawling or OCR for this test.
2. Write experimental chunks to a new, versioned output directory. Check that `new chunk count = Document count = FAISS vector count`; reject a build if counts differ. Detect missing metadata, empty chunks, exact duplicates, and orphaned files.
3. Measure chunk word and embedding-token distributions (p50/p90/p99/max), number beyond the embedding model's effective input limit, and prevalence of very short chunks. Audit a stratified sample of prose, numbered lists, OCR pages, and tables. The existing `MAX_WORDS = 280` constant is declared but not enforced.
4. Preserve source URL, asset URL, asset filename, page number where available, section heading, block type, source-file ID, and stable chunk ID. Verify that citations lead to the correct webpage or asset.

## Test set and scoring

Create 60–100 real questions, with the answer and authoritative source annotated before comparing systems. Include direct lookup (fees, dates, contacts), table-cell lookup, questions requiring two passages from one document, cross-document comparisons, broad synthesis, and unanswerable or outdated questions. Reserve at least 20% as a holdout set. Sample across current and older notices; mark answer validity dates. A reviewer should inspect ambiguous OCR answers.

For each candidate, keep the same BGE embedding model, hybrid search, reranker, LLM, prompts, top-k, and source corpus unless that candidate explicitly changes one of these. Report retrieval Recall@5/10, MRR or nDCG@10, correct-source and correct-page rate, answer correctness, citation support, abstention on unanswerable questions, index build time, index size, and p50/p95 query latency. Save per-question results and failure examples, not only averages. Bootstrap confidence intervals or paired per-question comparisons can show whether apparent gains are real.

## Candidates, in order

| Candidate | Change | Main question |
| --- | --- | --- |
| A — current baseline | Same code and settings, rebuilt in a clean directory | What quality do we actually have after removing stale artifacts? |
| B — corrected structure-aware | Keep headings/lists/tables; enforce a hard token cap; carry full metadata and real URLs; split oversized sentences/items and tables safely | Do basic correctness fixes improve retrieval and citations? |
| C — parent/child hierarchical | Embed bounded child chunks; after retrieval expand to the containing section or table with a context budget | Can small chunks locate facts while larger context supports complete answers? |
| D — size/overlap ablation | For B or C, compare roughly 256, 384, and 512 embedding tokens, with zero versus modest overlap, while respecting model limits | Which size works for this corpus? |
| E — semantic boundaries | On prose-heavy subset only, group adjacent sentences by topic under the same hard token cap | Does extra chunking compute beat B/C on narrative questions? |
| F — tree summaries (RAPTOR-like) | On a bounded set of long PDFs, create section/document summaries as additional retrievable nodes linked to original passages | Does multilevel retrieval help broad or multi-section questions? |
| G — graph-assisted retrieval | On one bounded college domain, extract typed entities/relations linked to source passages and combine graph traversal with existing text retrieval | Does graph traversal improve genuine cross-document relation questions enough to justify construction and maintenance? |

Run A–D first. Advance E–G only for question categories where A–D still fail. A candidate should be promoted only if it improves source-backed answer quality on the holdout set without unacceptable build or query cost. The exact acceptance threshold should be set before scoring the holdout (proposed: at least 5 percentage points improvement in correct, cited answers for the relevant category, no material regression in direct lookups, and manageable p95 latency).

## Tree-based versus graph-based: what each means here

“Three based” may mean **tree-based**; no matching note was found in the project documentation. RAPTOR is a tree of progressively summarized text clusters. It helps retrieve both details and high-level summaries, especially for long documents or broad questions. Parent/child retrieval is a simpler hierarchy to try before generating a large summary tree. Summaries can omit exact dates, numbers, or table cells, so answers must be grounded in original passages.

GraphRAG is a **retrieval/indexing layer, not a substitute for clean chunks**. It extracts entities and relationships such as `Department → offers → Programme`, `Notice → applies_to → Cohort`, or `Fee → valid_for → AcademicYear`, then traverses those relationships at query time. It may help questions like “Which departments offer programmes with this admission rule?” or “How did a hostel rule change across notices?” For direct questions such as “What is the fee for this programme?”, well-indexed text and tables are likely simpler and more reliable. A graph built from noisy OCR or outdated notices can encode incorrect relationships; every node/edge needs source, date, and confidence/provenance. Full-corpus graph construction should wait for a small pilot with measured benefit.

For the graph pilot, manually define 5–10 entity/relationship types, use a few hundred representative source documents, inspect a sample of extracted edges for precision, and compare graph-plus-hybrid against the same questions answered by candidate C. Record extraction cost/time and update behavior when a notice is replaced. Do not answer from graph edges without opening the underlying source passage.

## Implementation sequence and deliverables

1. Build a read-only audit report for current chunks and metadata.
2. Add an experimental chunk output path and manifest/checksums. Implement B and C without changing the live app or its index.
3. Build isolated BGE/FAISS indexes for A–D and run the frozen evaluation set through the same retrieval/answer pipeline.
4. Review category-specific failures. Pilot E, F, or G only if those failures warrant it.
5. Publish a comparison table, representative successes/failures, resource costs, and a promote/keep decision. Change the production pipeline only after the selected candidate passes the holdout checks.

## References

- Current implementation: `pipeline/chunking/01_chunk_crawled_output.py`, `pipeline/embedding/12_make_documents.py`, `pipeline/embedding/13_embed_and_build_faiss.py`.
- [Unstructured chunking strategies](https://docs.unstructured.io/api-reference/partition/chunking) describe preserving section boundaries and handling large tables.
- [RAPTOR paper](https://arxiv.org/abs/2401.18059) describes retrieval over a tree of summaries and text.
- [Microsoft GraphRAG documentation](https://microsoft.github.io/graphrag/) and [GraphRAG paper](https://arxiv.org/abs/2404.16130) describe local entity search and global community-summary search.
