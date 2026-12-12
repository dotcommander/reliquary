package reliquary

import (
	"context"
	"fmt"
	"reflect"
	"slices"

	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/internal/indexutil"
	pipelinelexical "github.com/dotcommander/reliquary/pipeline/lexical"
	"github.com/dotcommander/reliquary/retrieval"
)

type rrfLane struct {
	ranked pipelinelexical.RankedList
	byID   map[string]*retrieval.Result
	raw    map[string]indexcontract.ScoredCandidate
}

func (a *App) rrfLanes(ctx context.Context, vector, lexical IndexQuery, owned bool) (rrfLane, rrfLane, error) {
	var v, l rrfLane
	pair, paired := a.index.(indexcontract.PairedCandidateSearcher)
	var first, second []indexcontract.ScoredCandidate
	var err error
	if paired {
		first, second, err = pair.SearchScoredPair(ctx, vector, lexical)
		if err != nil {
			return v, l, fmt.Errorf("reliquary search RRF: %w", err)
		}
	}
	v, err = a.readRRFLane(ctx, "vector", vector, first, paired)
	if err != nil {
		return v, l, err
	}
	if !owned {
		// A custom index may reuse the vector payload during the lexical call.
		for id, item := range v.byID {
			v.byID[id] = indexutil.Clone(item)
		}
	}
	l, err = a.readRRFLane(ctx, "lexical", lexical, second, paired)
	if err != nil {
		return v, l, err
	}
	if !paired {
		for id, item := range v.byID {
			other := l.byID[id]
			if other != nil && conflictingRevision(item, other) {
				return v, l, fmt.Errorf("reliquary search RRF: conflicting document revisions for result %q", id)
			}
		}
	}
	return v, l, nil
}

// Unowned result IDs can have lane-specific payloads. For document chunks,
// compare stored fields only, since ranking scores differ across lanes.
func conflictingRevision(a, b *retrieval.Result) bool {
	if a.DocumentID == "" && b.DocumentID == "" {
		return false
	}
	return a.DocumentID != b.DocumentID || a.IndexIdentity != b.IndexIdentity ||
		a.Content != b.Content || a.Filename != b.Filename || !slices.Equal(a.Embedding, b.Embedding) ||
		!reflect.DeepEqual(a.Metadata, b.Metadata)
}

func (a *App) readRRFLane(ctx context.Context, name string, q IndexQuery, candidates []indexcontract.ScoredCandidate, paired bool) (rrfLane, error) {
	var lane rrfLane
	var items []*retrieval.Result
	var err error
	searcher, scored := a.index.(indexcontract.ScoredCandidateSearcher)
	if !paired {
		if scored {
			candidates, err = searcher.SearchScoredCandidates(ctx, q)
		} else {
			q.RawText = ""
			q.RawVector = nil
			items, err = a.index.Search(ctx, q)
		}
		if err != nil {
			return lane, fmt.Errorf("reliquary search %s lane: %w", name, err)
		}
	}
	if err := ctx.Err(); err != nil {
		return lane, err
	}
	if paired || scored {
		items = make([]*retrieval.Result, len(candidates))
		lane.raw = make(map[string]indexcontract.ScoredCandidate, len(candidates))
		for n, candidate := range candidates {
			items[n] = candidate.Result
			if candidate.Result != nil {
				if _, exists := lane.raw[candidate.Result.ID]; !exists {
					lane.raw[candidate.Result.ID] = candidate
				}
			}
		}
	}
	lane.ranked, lane.byID, err = cloneRRFLane(name, items)
	return lane, err
}
