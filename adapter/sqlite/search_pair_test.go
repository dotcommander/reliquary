package sqlite

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

func TestSearchScoredPair(t *testing.T) {
	ctx := context.Background()
	db := openTestDB(t)
	idx, err := New(db, Config{})
	if err != nil {
		t.Fatal(err)
	}
	if err := idx.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	if err := idx.Upsert(ctx, []*retrieval.Result{
		{ID: "vector", Content: "other", Embedding: []float64{1, 0}},
		{ID: "lexical", Content: "needle", Embedding: []float64{0, 1}},
	}); err != nil {
		t.Fatal(err)
	}
	first := indexcontract.IndexQuery{Vector: []float32{1, 0}, RawText: "needle", Limit: 1}
	second := indexcontract.IndexQuery{Text: "needle", RawVector: []float32{1, 0}, Limit: 1}
	vector, lexical, err := idx.SearchScoredPair(ctx, first, second)
	if err != nil {
		t.Fatal(err)
	}
	if len(vector) != 1 || vector[0].Result.ID != "vector" || len(lexical) != 1 || lexical[0].Result.ID != "lexical" {
		t.Fatalf("pair = %#v, %#v", vector, lexical)
	}
	for _, lane := range []struct {
		query indexcontract.IndexQuery
		got   []indexcontract.ScoredCandidate
	}{{first, vector}, {second, lexical}} {
		want, err := idx.SearchScoredCandidates(ctx, lane.query)
		if err != nil || !reflect.DeepEqual(lane.got, want) {
			t.Fatalf("paired=%+v single=%+v err=%v", lane.got, want, err)
		}
	}
	bad := indexcontract.IndexQuery{Vector: []float32{1}}
	for _, tc := range []struct {
		name          string
		first, second indexcontract.IndexQuery
	}{
		{"vector", bad, second},
		{"lexical", first, bad},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v, l, err := idx.SearchScoredPair(ctx, tc.first, tc.second)
			if v != nil || l != nil || !errors.Is(err, indexcontract.ErrDimensionMismatch) || !strings.Contains(err.Error(), tc.name+" lane") {
				t.Fatalf("error = %v, want %s lane dimension mismatch", err, tc.name)
			}
		})
	}
}
