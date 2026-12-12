# Changelog

## v0.21.0 (2026-12-12)

### Added

- The in-memory, PostgreSQL and SQLite indexes now read both reciprocal rank
  fusion (RRF) rankings from one snapshot. Custom indexes can opt in with
  `index.PairedCandidateSearcher`.
- PostgreSQL and SQLite now persist `RecencyScore` and `ImportanceScore` on
  upsert and document replacement.

### Fixed

- Keep the first payload and scoring signals for duplicate IDs within an RRF
  ranking. Reject conflicting document revisions found by separate searches.
- Keep SQLite operations in the main database. Reject temporary table name
  collisions and unsupported schemas during migration and full-text repair.
- Reject malformed embedding batches and honor cancellation even when the
  embedder returns successfully.

### Upgrade

- Run `Migrate(ctx)` on existing PostgreSQL and SQLite indexes before use.
  Existing rows default to zero for both scores. Re-ingest or upsert documents
  to supply historical scores.

## v0.20.0 (2026-12-02)

### Fixed

- Check index identity atomically when an ingest writes no chunks, so an empty
  replacement cannot delete documents from another index identity.
- Preserve source text and UTF-8 boundaries in token chunks. Load the embedded
  token vocabularies without network requests or a disk cache.
- Preserve the embedder-reported model across split batches and reject batches
  that disagree on the model or vector dimension.
- Avoid waiting on a FIFO that replaces a regular input file on Unix. Wait for
  judgment cache eviction workers to exit when closing their stores.

### Changed

- Remove unused Hamming calculations from near-duplicate search without changing
  the exact cosine comparison or results.

### Compatibility

- Custom indexes must implement `index.IdentityDocumentReplacer` for ingests in
  which every document produces zero chunks. Otherwise `Ingest` returns
  `ErrIdentityReplacementUnsupported`.
- If your index used the previous token chunker, choose a new chunking identity
  and rebuild by re-ingesting the original documents.

## v0.19.0 (2026-11-20)

### Fixed

- Preserve chunk metadata and heading paths when splitting on size or token
  limits. Correct Markdown table handling and source spans, and enforce the
  default semantic chunk size ceiling.
- Reject malformed embeddings in strict semantic chunking and missing or null
  required fields in structured judgments.
- Validate search options even for blank queries and check index identity
  before replacing documents when there are no chunks to write.
- Tighten PostgreSQL scalar filtering and SQLite candidate limits, and support
  SQLite table names that are SQL keywords.
- Keep equal-score results in input order during recalibration, ignore
  non-finite scoring signals, and count only positive relevance in recall.
- Stop ingestion on cancellation and honor the requested clustering linkage
  during automatic cluster-count selection.

### Changed

- Update the existing PostgreSQL, OpenAI, and SQLite adapter dependencies.

### Compatibility

- Use keyed `clustering.SilhouetteConfig` literals. The new `Linkage` field
  defaults to average linkage when omitted.
- If the corrected chunking behavior changes boundaries for your documents,
  update the index identity and rebuild the index by re-ingesting the corpus.

## v0.17.0 (2026-10-31)

### Added

- Add opt-in fixed ingestion chunking policies through `WithChunking`, including
  semantic chunking, custom separators, token ceilings, and preflight budgets.
- Add context formatting templates, citation numbering, caller-owned content
  transforms, and emission/omission summaries.
- Add caller-opt-in bounded PostgreSQL lexical candidate retrieval.

### Changed

- Update existing PostgreSQL, OpenAI, Markdown, SQLite, and supporting dependencies.
- Reduce redundant scoring, sorting, copying, and source-offset scans while
  retaining full-pool score calibration and deterministic index ordering.
- Batch PostgreSQL maintenance and SQLite replacement FTS cleanup; preserve
  replacement atomicity, retained-ID checks, and orphan FTS cleanup.
- Track in-memory document membership for targeted replacement and deletion.
- Restrict semantic judgment snapshots to live matching scopes and skip query
  embedding when no live scoped candidate exists.
- Skip unused similarity calculations for non-explained relevance-only MMR.

### Compatibility

- Existing default ingestion policies and caller-owned resource boundaries remain
  unchanged. Opting into a different chunking policy requires a new index identity
  and a fresh index or reset/re-ingestion. Candidate budgets remain caller-opt-in
  and can affect recall. Performance gains have not been benchmarked.

## v0.16.1 (2026-10-14)

### Fixed

- Fix `chunking` table extraction losing markdown table delimiter rows.
  goldmark parses the `|---|` delimiter row into per-column alignment
  attributes instead of text cells, so AST-based reconstruction silently
  dropped every delimiter row and normalized cell padding; tables in
  chunks no longer rendered as tables. `extractMarkdownBlocks` now emits
  table blocks as verbatim source spans validated line-by-line (pipe rows
  plus a delimiter row, mirroring the fenced-code source-span pattern),
  falls back to cell-segment-derived spans when container spans are
  incomplete, and keeps the AST reconstruction only as a last resort that
  no longer claims source offsets.
- Fix `chunking` section re-joining in `splitByLevel`: blocks are
  re-joined with blank-line separation. Single-newline joins erased block
  boundaries for the next recursion level, letting goldmark absorb the
  paragraph following a table into it as a spurious table row and mangling
  `heading_aware` chunks of oversized sections.
- Fix `retrieval` context metadata expectations for verbatim table parts:
  the first synthetic table chunk (a true source fragment) now resolves
  its context line range exactly, while header-duplicated continuation
  chunks keep their ranges absent instead of guessed.

## v0.16.0 (2026-10-12)

### Added

- Add the `chunkservice` package: request-level chunking orchestration over
  the `chunking` engine. `chunkservice.Service` owns request validation,
  strategy dispatch (all ten strategies plus a strict semantic path whose
  mid-run embedding failures surface as errors instead of silent boundary
  fallback), the legacy `PreflightCounter` token budget, the post-strategy
  `MaxTokens` tiktoken ceiling, `include_embeddings` vector attachment,
  batch envelopes with per-item error results, and the wire projection
  (rune offsets, content hashes, heading paths, strategy metadata). This is
  the consolidation home for chunking front-end logic previously duplicated
  across apps (`chunker`, `distill`).
- Add `chunking.RuneSpan` (byte→rune offset mapping) and
  `chunking.LatchBatchEmbedder` (error-latching decorator) plus
  `chunking.LimitBatchSize` (request-capped embedder decorator).

## v0.15.0 (2026-10-10)

### Added

- Add `NewExactIndexAdopting`: constructs an `ExactIndex` that adopts the
  caller's arena without copying it, with row validation identical to
  `NewExactIndexChecked`. Callers must not mutate the arena (or any alias)
  while the index lives; in exchange, indexes built over exclusively-owned
  arenas avoid the full-copy snapshot cost.

## v0.14.0 (2026-10-05)

### Added

- Add `judgment.ValidateChoiceRequest`, `ValidateScoreRequest`, and
  `ValidateNoulRequest` for validating requests without a provider result.

### Fixed

- Reject invalid judgment requests before calling Jev or structured-output
  clients, and make semantic judgment memory safe for concurrent use.
- Correct Unicode chunk budgets, overlap and Markdown source spans, semantic
  size limits, recursive split restarts, and typed-nil embedder validation.
- Include document/query request kind in embedding cache keys. Existing cache
  entries become misses; they are not automatically deleted or migrated.
- Omit unsupported dimensions for OpenAI Ada embeddings, roll back PostgreSQL
  transactions after cancellation, and rank text-only PostgreSQL candidates.
- Harden lexical analysis, BM25 and reciprocal rank fusion, top-k handling of
  NaN scores, near-duplicate vector dimensions, K-means, and dendrogram traversal.

### Compatibility

- Chunking fixes can change boundaries and stored revisions. Review your
  chunking-policy identity; when adopting a changed policy, use a new identity
  and reset/re-ingest affected indexes or create a fresh index.

## v0.13.0 (2026-10-04)

### Added

- Add the `recursive` chunking strategy: LangChain
  RecursiveCharacterTextSplitter-style cascade splitting over ordered
  `SeparatorProfile` separators, with greedy merge, rune-tail overlap, and
  verbatim source spans. `NewRecursiveChunker` accepts custom profiles
  (including CJK/Thai).
- Add `BatchEmbedderFromEmbedder`, adapting the provider-neutral
  `embedding.Embedder` contract to the `BatchEmbedder` seam consumed by
  `NewSemanticChunker`.

## v0.12.1 (2026-08-29)

### Fixed

- Rank SQLite FTS candidates before applying query `LIMIT`.

## v0.12.0 (2026-08-01)

### Added

- Add the provider-neutral `embedding/cache` decorator with caller-owned Store
  semantics, explicit cache identity, unique-miss batching, fail-closed
  validation, cancellation, and defensive vector ownership.
- Add `embedding/cache/inmem`, a concurrency-safe process-local Store with
  zero-value support and isolated vector ownership on reads and writes.
- Add an opt-in vector-index knee harness that compares exact search with
  binary candidate generation plus exact reranking, including deterministic
  recall, latency, payload, concurrency, and strict-threshold gates.

### Fixed

- Validate complete OpenAI embedding results after float conversion so values
  that overflow float32 are rejected before crossing the adapter boundary.
- Keep token-based chunks within the requested token window while preserving
  overlap source spans and accurate finalized token counts.

## v0.11.0 (2026-07-22)

### Breaking changes

- Add the exported `Result.Explain` field. Callers using unkeyed
  `retrieval.Result` struct literals must add the new field or switch to keyed
  literals.

### Added

- Add bounded UTF-8 document construction from readers with explicit byte
  limits, normalized text, filenames, and metadata snapshots.
- Add source-aware context formatting with caller-owned token budgets and
  inclusive source-line metadata.
- Add deterministic, resumable filesystem ingestion with bounded reads,
  record-aware decoding, and cursor checkpoints.
- Add a caller-owned Ollama embedding adapter for the native `/api/embed`
  endpoint.
- Add batch search, reciprocal rank fusion, external reranking, and opt-in
  explanations across hybrid, RRF, reranker, and MMR stages.

### Changed

- Make `pipeline/ingest.Pipeline.Run` deliver empty continuation and terminal
  batches to sinks, and return `ErrCursorNotAdvanced` when a nonterminal read
  repeats its input cursor.
- Make `retrieval.ResultsFromDocuments` replace caller-provided context line
  metadata with source-derived inclusive line numbers when a chunk can be
  resolved.

### Documentation

- Document the expanded ingestion and retrieval workflows with runnable
  examples and detailed scoring semantics.

## v0.10.0 (2026-07-21)

### Breaking changes

- Rename the package identifier at import path `embedding` from `embeddings` to
  `embedding`. The import path and exported API remain unchanged.
- Move `indexsink` to `pipeline/indexsink` without a compatibility shim. Its
  exported API and behavior remain unchanged.

## v0.9.0 (2026-07-21)

### Breaking changes

- Require every `Index` implementation to provide atomic
  `ReplaceDocuments(ctx, []DocumentReplacement)`. `App.Ingest` now replaces
  complete document revisions atomically across its full variadic input;
  blank or duplicate document IDs are rejected before embedding.
- Version-frame `ModelRef.Identity` fields as `modelref:v1`. Existing embedding
  cache keys intentionally become cold misses; legacy keys are not read.

### Added

- Add the `indexsink` package, an `ingest.Sink` backed by `index.Index` that
  requires a non-nil index and explicit index identity, stamps missing result
  identities on copies, and rejects identity conflicts before writing.
- Add `embedding.ValidateResult`, `embedding.ErrInvalidResult`, and the reusable
  `embedding/embeddingtest` conformance suite for embedding implementations.

### Changed

- Make exact vector-index searches reject invalid query dimensions uniformly,
  and use cosine similarity for semantic chunk planning without mutating input
  vectors.
- Reject ragged or non-finite K-means/PQ training inputs and malformed PQ
  codes. PQ loads are strict, receiver-atomic, and limited to 256 MiB of
  serialized codebooks.
- Count text-analysis length thresholds in Unicode runes and make alias token
  coverage use distinct query/target occurrences with maximum fuzzy matching.

### Fixed

- Reject incomplete golden-query runs before calculating retrieval quality
  metrics or applying aggregate thresholds. Reject blank or duplicate result
  IDs in captured runs and count only the first stable ID in lower-level metric,
  source, and tuning helpers.
- Fail closed on malformed embedding batches before mutating retrieval results
  or accessing an index, reject nil ingestion results before embedding, and
  reject typed-nil embedders during application readiness checks. Typed-nil
  indexes now normalize to the default in-memory index.
- Delete documents by exact `Result.DocumentID` ownership, reject non-finite
  vectors at every Index boundary without changing data or space latches, and
  apply SQLite's candidate bound to zero-limit searches.
- Make `FindOptimalK64` return the zero invalid tuple for empty or malformed
  input and impossible ranges while preserving valid one- and two-point behavior.
- Upgrade `golang.org/x/text` to v0.39.0 to remediate GO-2026-5970.
- Preserve an index's established identity and vector dimension until explicit
  reset, including across delete-all and empty document replacement; SQLite and
  PostgreSQL persist this latch in migration-owned state tables.
- Define consistent JSON-scalar filter equality across all indexes, including
  exact finite numeric comparison, missing-versus-null semantics, and rejection
  of NaN and infinities before query embedding.
- Snapshot caller-owned arenas in both exact vector-index constructors.
- Reject blank document IDs on deletion without mutating stored rows.
- Preserve complete old document revisions when an in-memory, SQLite, or
  PostgreSQL batch replacement fails validation or storage, including result
  IDs that collide with retained documents.
- Serialize PostgreSQL first-write dimension discovery, make SQLite
  transactions rollback on panics, and match punctuation-bearing metadata keys
  exactly.
- Clear stale retrieval scores, calibrate only present signals, and correct
  ingest read/error/cursor reporting. Keep recency scoring finite for NaN and
  indeterminate infinite inputs.

## v0.8.0 (2026-07-18)

### Added

- Add a consumer-owned `Tokenizer` boundary and OpenAI-compatible
  `TiktokenTokenizer`.
- Add `FillTokenCountsWithTokenizer` and `EnforceTokenLimitsWithTokenizer` for
  exact provider/model token accounting with propagated errors.
- Add a security-reporting policy.

### Changed

- Publish only supported public adapters and remove the non-public embedding
  adapter and dependency.
- Align release automation and verification with the single root Go module.
- Update examples, installation guidance, and public documentation for direct
  root-module usage.

### Fixed

- Treat SQLite FTS5 search input as plain terms so punctuation and query
  operators cannot trigger FTS syntax errors.
- Correct stale example commands, documentation links, and package descriptions.

### Security

- Retract `v0.3.1` through `v0.7.0` because their published module archives
  included repository-only work artifacts.
- Replace imported Git history with a reviewed one-commit public history;
  legacy tags and Releases are not recreated.

## v0.7.0 (2026-07-12)

### Breaking changes
- Require `WithIndexIdentity` when constructing an `App` with `New`; this prevents same-dimension embedding models or chunking policies from silently sharing an index.

### Features
- Persist and enforce index identity in the in-memory, SQLite, and PostgreSQL indexes, with an explicit destructive `ResetIndex` rebuild path.
- Add `WithFilter` to the high-level search facade for reserved fields and scalar metadata.

### Fixes
- Correct the root facade example to use the current `document.Document` fields.

## v0.6.0 (2026-07-12)

### Breaking changes
- Finalize the flat retrieval package paths and remove the deprecated `Store`, `WithStore`, and `NewMemoryStore` compatibility API.

### Changed
- Make `Index` the only persistence seam and retain explicit caller ownership of database handles and migrations.

## v0.5.0 (2026-07-12)

### Breaking changes
- Extract memory, graph, runtime, configuration, and generic storage concerns so Reliquary owns retrieval only.

### Features
- Add explicitly constructed OpenAI, PostgreSQL/pgvector, and SQLite/FTS5 retrieval adapters.
- Retain the deprecated `Store` compatibility API for one transition release.
