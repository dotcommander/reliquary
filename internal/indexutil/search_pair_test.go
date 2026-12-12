package indexutil

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

func TestSearchScoredPairDiscardsBothOnFailure(t *testing.T) {
	query := index.IndexQuery{Vector: []float32{1, 0}}
	readFailure := errors.New("read failed")
	for _, tc := range []struct {
		name string
		want error
		lane string
	}{
		{"read", readFailure, ""},
		{"cancel", context.Canceled, ""},
		{"bad vector", index.ErrDimensionMismatch, "vector lane"},
		{"bad lexical", index.ErrDimensionMismatch, "lexical lane"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			v, l, err := SearchScoredPair(ctx, query, query, func(_ context.Context, sets ...*CandidateSet) error {
				if len(sets) != 2 {
					t.Fatalf("expected both lanes in one read, got %d", len(sets))
				}
				for _, set := range sets {
					set.Items = []*retrieval.Result{{ID: "hit", Embedding: []float64{1, 0}}}
				}
				switch tc.name {
				case "read":
					sets[0].Items[0].Embedding = []float64{1}
					return readFailure
				case "cancel":
					cancel()
				case "bad vector":
					sets[0].Items[0].Embedding = []float64{1}
				case "bad lexical":
					sets[1].Items[0].Embedding = []float64{1}
				}
				return nil
			})
			if v != nil || l != nil || !errors.Is(err, tc.want) || !strings.Contains(err.Error(), tc.lane) {
				t.Fatalf("pair = %v, %v, %v", v, l, err)
			}
		})
	}
}
