package reliquary

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/dotcommander/reliquary/document"
	"github.com/dotcommander/reliquary/embedding"
	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/internal/indexutil"
	"github.com/dotcommander/reliquary/internal/validate"
	"github.com/dotcommander/reliquary/retrieval"
)

const defaultRRFK = 60

// ErrIdentityReplacementUnsupported reports that an empty ingest cannot be
// safely applied because the index lacks identity-checked replacement support.
var ErrIdentityReplacementUnsupported = indexcontract.ErrIdentityReplacementUnsupported

// Ingest chunks each document with the App's strategy, embeds every chunk, and
// atomically replaces all prior chunks for every supplied document. A document
// that produces no chunks deletes its prior revision. Document IDs must be
// non-blank and unique within the call. It returns the number of chunks produced.
// When every document produces zero chunks, the index must implement
// index.IdentityDocumentReplacer or Ingest returns ErrIdentityReplacementUnsupported.
func (a *App) Ingest(ctx context.Context, docs ...document.Document) (int, error) {
	if err := a.ensureReady(); err != nil {
		return 0, err
	}
	seen := make(map[string]struct{}, len(docs))
	for _, doc := range docs {
		if strings.TrimSpace(doc.ID) == "" {
			return 0, ErrInvalidDocumentID
		}
		if _, exists := seen[doc.ID]; exists {
			return 0, fmt.Errorf("%w: %q", ErrDuplicateDocumentID, doc.ID)
		}
		seen[doc.ID] = struct{}{}
	}
	items, err := a.chunkDocuments(ctx, docs)
	if err != nil {
		return 0, err
	}
	if len(docs) == 0 {
		return 0, nil
	}
	if len(items) > 0 {
		if err := retrieval.EmbedResults(ctx, a.embedder, items); err != nil {
			return 0, err
		}
	}
	replacements := make([]DocumentReplacement, len(docs))
	byDocument := make(map[string]int, len(docs))
	for n, doc := range docs {
		replacements[n].DocumentID = doc.ID
		byDocument[doc.ID] = n
	}
	for _, item := range items {
		if item == nil {
			continue
		}
		item.IndexIdentity = a.indexIdentity
		n := byDocument[item.DocumentID]
		replacements[n].Results = append(replacements[n].Results, item)
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if len(items) == 0 {
		replacer, ok := a.index.(indexcontract.IdentityDocumentReplacer)
		if !ok {
			return 0, indexcontract.ErrIdentityReplacementUnsupported
		}
		if err := replacer.ReplaceDocumentsWithIdentity(ctx, a.indexIdentity, replacements); err != nil {
			return 0, err
		}
		return 0, nil
	}
	if err := a.index.ReplaceDocuments(ctx, replacements); err != nil {
		return 0, err
	}
	return len(items), nil
}

// Search embeds the query, asks the index for candidates, applies weighted
// hybrid ordering or optional reciprocal rank fusion, then applies an optional
// external reranker, TopK, and MMR diversification.
func (a *App) Search(ctx context.Context, query string, opts ...SearchOption) ([]*retrieval.Result, error) {
	rows, err := a.searchQueries(ctx, []string{query}, opts)
	if err != nil {
		return nil, err
	}
	return rows[0], nil
}

// SearchBatch searches multiple queries while preserving their input order.
// Blank queries produce nil rows. All nonblank queries are embedded in one
// ordered call and validated as a complete batch. Searches are sequential unless
// WithSearchConcurrency enables bounded concurrent query pipelines.
func (a *App) SearchBatch(ctx context.Context, queries []string, opts ...SearchOption) ([][]*retrieval.Result, error) {
	return a.searchQueries(ctx, queries, opts)
}

// searchQueries owns the shared query lifecycle for Search and SearchBatch.
// It preserves the input alignment, leaving blank queries as nil rows.
func (a *App) searchQueries(ctx context.Context, queries []string, opts []SearchOption) ([][]*retrieval.Result, error) {
	if err := a.ensureReady(); err != nil {
		return nil, err
	}
	rows := make([][]*retrieval.Result, len(queries))
	nonblank := make([]string, 0, len(queries))
	positions := make([]int, 0, len(queries))
	for i, query := range queries {
		if strings.TrimSpace(query) == "" {
			continue
		}
		nonblank = append(nonblank, query)
		positions = append(positions, i)
	}
	cfg, err := makeSearchConfig(opts)
	if err != nil {
		return nil, err
	}
	if len(nonblank) == 0 {
		return rows, nil
	}
	request := embedding.Request{Inputs: nonblank, Kind: embedding.KindQuery}
	embedded, err := a.embedder.Embed(ctx, request)
	if err != nil {
		return nil, err
	}
	if err := embedding.ValidateResult(request, embedded); err != nil {
		return nil, err
	}
	if cfg.concurrency >= 2 && len(nonblank) >= 2 {
		return a.searchConcurrent(ctx, nonblank, positions, embedded.Vectors, cfg, rows)
	}
	for i, query := range nonblank {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		row, err := a.searchEmbedded(ctx, query, embedded.Vectors[i], cfg)
		if err != nil {
			return nil, err
		}
		rows[positions[i]] = row
	}
	return rows, nil
}

func makeSearchConfig(opts []SearchOption) (searchConfig, error) {
	cfg := searchConfig{}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg, cfg.err
}

func (a *App) searchEmbedded(ctx context.Context, query string, vector embedding.Vector, cfg searchConfig) ([]*retrieval.Result, error) {
	if cfg.rrf {
		return a.searchEmbeddedRRF(ctx, query, vector, cfg)
	}
	request := IndexQuery{
		Identity: a.indexIdentity,
		Text:     query,
		Vector:   slices.Clone(vector),
		Limit:    cfg.candidateLimit,
		Filter:   cloneSearchFilter(cfg.filter),
	}
	if searcher, ok := a.index.(indexcontract.ScoredCandidateSearcher); ok {
		candidates, err := searcher.SearchScoredCandidates(ctx, request)
		if err != nil {
			return nil, err
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if len(candidates) == 0 {
			return nil, nil
		}
		ranked, explanations := scoreRawCandidates(a.weights, query, candidates, cfg.explain, true)
		return finishSearch(ctx, query, cfg, ranked, explanations)
	}
	items, err := a.index.Search(ctx, request)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(items) == 0 {
		return nil, nil
	}
	// Unknown indexes may return stored payloads; built-in indexes detach them.
	_, owned := a.index.(indexcontract.OwnedResults)
	scored := make([]*retrieval.Result, 0, len(items))
	for _, item := range items {
		if item == nil {
			continue
		}
		if !owned {
			item = indexutil.Clone(item)
		}
		scored = append(scored, item)
	}
	if len(scored) == 0 {
		return nil, nil
	}
	ranked, explanations := scoreCandidates(a.weights, vector, query, scored, cfg.explain, true)
	return finishSearch(ctx, query, cfg, ranked, explanations)
}

type explanationMap map[*retrieval.Result]*retrieval.SearchExplanation

func scoreCandidates(weights retrieval.Weights, vector embedding.Vector, query string, candidates []*retrieval.Result, explain, hybridScoreUsed bool) ([]*retrieval.Result, explanationMap) {
	scorer := retrieval.NewScorer(weights)
	if !explain {
		return scorer.RerankEmbedding(vector, query, candidates), nil
	}
	ranked, traces := scorer.RerankWithTrace(retrieval.EmbeddingVector(vector), query, candidates)
	explanations := make(explanationMap, len(ranked))
	for i, result := range ranked {
		explanations[result] = &retrieval.SearchExplanation{
			Hybrid:          traces[i],
			HybridRank:      i + 1,
			HybridScoreUsed: hybridScoreUsed,
		}
	}
	return ranked, explanations
}

func finishSearch(ctx context.Context, query string, cfg searchConfig, ranked []*retrieval.Result, explanations explanationMap) ([]*retrieval.Result, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if cfg.reranker != nil {
		if err := applyReranker(ctx, query, cfg.reranker, ranked, explanations); err != nil {
			return nil, err
		}
	}
	k := len(ranked)
	if cfg.kSet {
		k = cfg.k
	}
	if k < 0 {
		k = 0
	}
	if k > len(ranked) {
		k = len(ranked)
	}
	if cfg.mmr {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if !cfg.explain {
			diversified := retrieval.Diversify(ranked, k, cfg.lambda)
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			return diversified, nil
		}
		final, traces := retrieval.DiversifyWithTrace(ranked, k, cfg.lambda)
		for i, result := range final {
			explanations[result].MMR = &traces[i]
		}
		attachExplanations(final, explanations)
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return final, nil
	}
	final := ranked[:k]
	attachExplanations(final, explanations)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return final, nil
}

func applyReranker(ctx context.Context, query string, reranker retrieval.Reranker, ranked []*retrieval.Result, explanations explanationMap) error {
	if len(ranked) == 0 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	candidates := make([]*retrieval.Result, len(ranked))
	for i, result := range ranked {
		candidates[i] = indexutil.Clone(result)
	}
	scores, err := reranker.Rerank(ctx, query, candidates)
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := retrieval.ValidateRerankScores(len(ranked), scores); err != nil {
		return err
	}
	for i, score := range scores {
		ranked[i].CombinedScore = score
		if explanation := explanations[ranked[i]]; explanation != nil {
			explanation.Reranker = &retrieval.RerankerExplanation{InputRank: i + 1, Score: score}
		}
	}
	slices.SortStableFunc(ranked, func(a, b *retrieval.Result) int {
		return cmp.Compare(b.CombinedScore, a.CombinedScore)
	})
	for i, result := range ranked {
		if explanation := explanations[result]; explanation != nil {
			explanation.Reranker.Rank = i + 1
		}
	}
	return nil
}

func attachExplanations(results []*retrieval.Result, explanations explanationMap) {
	for i, result := range results {
		if explanation := explanations[result]; explanation != nil {
			explanation.FinalRank = i + 1
			result.Explain = explanation
		}
	}
}

func cloneSearchFilter(filter map[string]any) map[string]any {
	if filter == nil {
		return nil
	}
	cloned := make(map[string]any, len(filter))
	for key, value := range filter {
		cloned[key] = value
	}
	return cloned
}

// SearchOption tunes a Search or SearchBatch call. Options never mutate the App.
type SearchOption func(*searchConfig)

type searchConfig struct {
	concurrency    int
	k              int
	kSet           bool
	mmr            bool
	lambda         float64
	candidateLimit int
	filter         map[string]any
	reranker       retrieval.Reranker
	rrf            bool
	rrfK           float64
	explain        bool
	err            error
}

// CandidateLimit bounds index candidate retrieval independently of final TopK.
// Values less than or equal to zero request implementation-defined or
// unbounded candidate retrieval.
func CandidateLimit(n int) SearchOption {
	return func(c *searchConfig) {
		if n > 0 {
			c.candidateLimit = n
		}
	}
}

// WithRRF enables reciprocal-rank fusion over independent vector-only and
// text-only candidate searches. Non-finite values and k <= 0 use the standard
// constant 60. The last WithRRF option wins.
func WithRRF(k float64) SearchOption {
	if k <= 0 || math.IsNaN(k) || math.IsInf(k, 0) {
		k = defaultRRFK
	}
	return func(c *searchConfig) {
		c.rrf = true
		c.rrfK = k
	}
}

// WithReranker adds an external reranking stage after hybrid scoring or RRF and
// before TopK and MMR. The last WithReranker option wins; nil and typed-nil
// values disable the stage. Concurrent Search calls may invoke the same
// Reranker concurrently, so implementations must provide any required
// synchronization.
func WithReranker(r retrieval.Reranker) SearchOption {
	return func(c *searchConfig) {
		if validate.IsNil(r) {
			c.reranker = nil
			return
		}
		c.reranker = r
	}
}

// WithExplain attaches an ephemeral, typed ranking explanation to each
// returned result. Explanations are never stored in an Index and cover only
// candidates retained for facade-level ranking.
func WithExplain() SearchOption {
	return func(c *searchConfig) {
		c.explain = true
	}
}

// WithFilter restricts index candidates by reserved result fields (id,
// document_id, and filename) or JSON-scalar metadata values. Reserved fields
// match strings only. Metadata keys must be present; explicit nil matches only
// JSON null, strings and booleans are type-exact, and finite numbers compare by
// exact JSON numeric value across accepted Go numeric types and json.Number.
// The filter is snapshotted when the option is created; later caller mutations
// have no effect. Compound and non-finite values cause Search to return an error
// before embedding the query.
func WithFilter(filter map[string]any) SearchOption {
	snapshot := make(map[string]any, len(filter))
	for key, value := range filter {
		snapshot[key] = value
	}
	return func(c *searchConfig) {
		if c.err != nil {
			return
		}
		if err := indexutil.ValidateFilter(snapshot); err != nil {
			c.err = fmt.Errorf("reliquary search: %w", err)
			return
		}
		c.filter = make(map[string]any, len(snapshot))
		for key, value := range snapshot {
			c.filter[key] = value
		}
	}
}

// TopK limits Search to the k highest-ranked results. k <= 0 returns no
// results. Without it, Search returns all scored results.
func TopK(k int) SearchOption {
	return func(c *searchConfig) {
		c.k = k
		c.kSet = true
	}
}

// WithMMR enables maximal-marginal-relevance diversification with the given
// lambda (0 = maximize diversity, 1 = maximize relevance).
func WithMMR(lambda float64) SearchOption {
	return func(c *searchConfig) {
		c.mmr = true
		c.lambda = lambda
	}
}
