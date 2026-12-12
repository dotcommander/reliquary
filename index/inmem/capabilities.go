package inmem

import (
	"context"
	"fmt"

	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/internal/indexutil"
)

// SearchResultsOwned asserts that searches return detached payloads.
func (*Index) SearchResultsOwned() {}

// SearchScoredCandidates retrieves selected candidates and their raw signals.
func (i *Index) SearchScoredCandidates(ctx context.Context, query indexcontract.IndexQuery) ([]indexcontract.ScoredCandidate, error) {
	items, err := i.searchItems(ctx, query)
	if err != nil {
		return nil, err
	}
	return indexutil.SearchScoredCandidates(ctx, query, items)
}

// SearchScoredPair ranks both RRF lanes over the same immutable entries.
func (i *Index) SearchScoredPair(ctx context.Context, first, second indexcontract.IndexQuery) ([]indexcontract.ScoredCandidate, []indexcontract.ScoredCandidate, error) {
	items, space, err := i.snapshot(ctx)
	if err != nil {
		return nil, nil, err
	}
	search := func(q indexcontract.IndexQuery) ([]indexcontract.ScoredCandidate, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := space.ValidateQuery(q); err != nil {
			return nil, err
		}
		return indexutil.SearchScoredCandidates(ctx, q, items)
	}
	vector, err := search(first)
	if err != nil {
		return nil, nil, fmt.Errorf("vector lane: %w", err)
	}
	lexical, err := search(second)
	if err != nil {
		return nil, nil, fmt.Errorf("lexical lane: %w", err)
	}
	return vector, lexical, nil
}
