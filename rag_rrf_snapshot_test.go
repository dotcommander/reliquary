package reliquary_test

import (
	"context"
	"strings"
	"testing"

	"github.com/dotcommander/reliquary"
	"github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

type pairedRRFIndex struct {
	rrfIndex
	pairs [][2]index.IndexQuery
}

func (i *pairedRRFIndex) SearchScoredPair(_ context.Context, v, l index.IndexQuery) ([]index.ScoredCandidate, []index.ScoredCandidate, error) {
	i.pairs = append(i.pairs, [2]index.IndexQuery{v, l})
	row := retrieval.Result{ID: "doc#0", DocumentID: "doc", Content: "query"}
	other := row
	return []index.ScoredCandidate{{Result: &row}}, []index.ScoredCandidate{{Result: &other}}, nil
}

func TestRRFPrefersPairedSearch(t *testing.T) {
	idx := &pairedRRFIndex{}
	hits, err := newRRFApp(t, idx).Search(context.Background(), "query", reliquary.WithRRF(60), reliquary.CandidateLimit(7))
	if err != nil || len(hits) != 1 || hits[0].ID != "doc#0" || len(idx.pairs) != 1 || len(idx.queries) != 0 {
		t.Fatalf("hits=%v err=%v index=%+v", hits, err, idx)
	}
	v, l := idx.pairs[0][0], idx.pairs[0][1]
	if v.Text != "" || v.RawText != "query" || len(v.Vector) != 2 || l.Text != "query" || len(l.Vector) != 0 || len(l.RawVector) != 2 || v.Limit != 7 || l.Limit != 7 {
		t.Fatalf("wrong lane queries: %+v %+v", v, l)
	}
}

func TestRRFRejectsConflictingDocumentRevisions(t *testing.T) {
	old := &retrieval.Result{ID: "doc#0", DocumentID: "doc", Content: "old", Embedding: []float64{1, 0}}
	current := *old
	current.Content = "query"
	idx := &rrfIndex{rows: [][]*retrieval.Result{{old}, {&current}}}
	hits, err := newRRFApp(t, idx).Search(context.Background(), "query", reliquary.WithRRF(60))
	if err == nil || !strings.Contains(err.Error(), "conflicting document revisions") || hits != nil {
		t.Fatalf("mixed revisions: hits=%v err=%v", hits, err)
	}
	current.Content = old.Content
	current.KeywordScore = 1
	idx.queries = nil
	hits, err = newRRFApp(t, idx).Search(context.Background(), "query", reliquary.WithRRF(60))
	if err != nil || len(hits) != 1 {
		t.Fatalf("lane score difference: hits=%v err=%v", hits, err)
	}
}
