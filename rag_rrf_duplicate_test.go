package reliquary_test

import (
	"context"
	"testing"

	"github.com/dotcommander/reliquary"
	"github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

type duplicateScoredIndex struct {
	rrfIndex
	lanes [2][]index.ScoredCandidate
	calls int
}

func (i *duplicateScoredIndex) SearchScoredCandidates(_ context.Context, _ index.IndexQuery) ([]index.ScoredCandidate, error) {
	lane := i.lanes[i.calls]
	i.calls++
	return lane, nil
}

type duplicatePairedIndex struct {
	rrfIndex
	lanes [2][]index.ScoredCandidate
}

func (i *duplicatePairedIndex) SearchScoredPair(_ context.Context, _, _ index.IndexQuery) ([]index.ScoredCandidate, []index.ScoredCandidate, error) {
	return i.lanes[0], i.lanes[1], nil
}

func TestRRFExplainedDuplicateSignalsMatchFirstPayload(t *testing.T) {
	t.Parallel()
	for _, paired := range []bool{false, true} {
		name := "scored"
		if paired {
			name = "paired"
		}
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			candidate := func(id, content string, raw float64, present bool) index.ScoredCandidate {
				return index.ScoredCandidate{
					Result:  &retrieval.Result{ID: id, Content: content},
					Raw:     retrieval.ScoreSignals{Keyword: raw},
					Present: retrieval.SignalPresence{Keyword: present},
				}
			}
			lanes := [2][]index.ScoredCandidate{
				{candidate("vector", "first vector", 0.2, true), candidate("vector", "second vector", 0.9, false), candidate("shared", "vector shared", 0.4, true)},
				{candidate("lexical", "first lexical", 0.3, true), candidate("lexical", "second lexical", 0.8, false), candidate("shared", "lexical shared", 0.7, true)},
			}
			var idx reliquary.Index
			if paired {
				idx = &duplicatePairedIndex{lanes: lanes}
			} else {
				idx = &duplicateScoredIndex{lanes: lanes}
			}
			hits, err := newRRFApp(t, idx).Search(context.Background(), "query", reliquary.WithRRF(60), reliquary.WithExplain())
			if err != nil {
				t.Fatalf("Search: %v", err)
			}
			if len(hits) != 3 {
				t.Fatalf("hits = %#v, want 3", hits)
			}
			byID := make(map[string]*retrieval.Result, len(hits))
			for _, hit := range hits {
				byID[hit.ID] = hit
			}
			for _, want := range []struct {
				id      string
				content string
				raw     float64
				vector  int
				lexical int
			}{
				{"vector", "first vector", 0.2, 1, 0},
				{"lexical", "first lexical", 0.3, 0, 1},
				{"shared", "vector shared", 0.4, 3, 3},
			} {
				hit := byID[want.id]
				if hit == nil || hit.Explain == nil || hit.Explain.RRF == nil {
					t.Fatalf("missing hit or explanation for %s: %#v", want.id, hit)
				}
				if hit.Content != want.content || hit.Explain.Hybrid.Raw.Keyword != want.raw || !hit.Explain.Hybrid.Present.Keyword {
					t.Errorf("%s payload/signals = %#v, want content %q raw %v present", want.id, hit, want.content, want.raw)
				}
				if hit.Explain.RRF.VectorRank != want.vector || hit.Explain.RRF.LexicalRank != want.lexical {
					t.Errorf("%s ranks = %#v, want %d/%d", want.id, hit.Explain.RRF, want.vector, want.lexical)
				}
			}
		})
	}
}
