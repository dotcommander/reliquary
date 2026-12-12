package inmem

import (
	"context"
	"errors"
	"testing"

	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

func TestSearchSnapshotsStoredResultsWithoutExposingThem(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	idx := New()
	input := &retrieval.Result{
		ID: "chunk", DocumentID: "doc", IndexIdentity: "space", Content: "original",
		Embedding: []float64{1, 0},
		Metadata:  map[string]any{"nested": map[string]any{"values": []any{"original"}}},
	}
	if err := idx.Upsert(ctx, []*retrieval.Result{input}); err != nil {
		t.Fatal(err)
	}
	input.Embedding[0] = 9
	input.Metadata["nested"].(map[string]any)["values"].([]any)[0] = "input changed"

	query := indexcontract.IndexQuery{Identity: "space", Vector: []float32{1, 0}}
	first, err := idx.Search(ctx, query)
	if err != nil || len(first) != 1 {
		t.Fatalf("first search: results=%v err=%v", first, err)
	}
	if first[0] == idx.items["chunk"] {
		t.Fatal("search exposed stored result pointer")
	}
	first[0].Content = "changed"
	first[0].Embedding[0] = 7
	first[0].Metadata["nested"].(map[string]any)["values"].([]any)[0] = "changed"

	second, err := idx.Search(ctx, query)
	if err != nil || len(second) != 1 {
		t.Fatalf("second search: results=%v err=%v", second, err)
	}
	got := second[0]
	if got.Content != "original" || got.Embedding[0] != 1 || got.Metadata["nested"].(map[string]any)["values"].([]any)[0] != "original" {
		t.Fatalf("search result aliased input or previous result: %+v", got)
	}
	if idx.items["chunk"].EmbeddingScore != 0 || idx.items["chunk"].CombinedScore != 0 {
		t.Fatal("search scoring mutated stored result")
	}
}

func TestReplaceDocumentsRetainsOwnedResultsAndClonesIncoming(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	idx := New()
	retained := &retrieval.Result{ID: "retained", DocumentID: "keep", IndexIdentity: "space", Embedding: []float64{1}, Metadata: map[string]any{"value": []any{"keep"}}}
	old := &retrieval.Result{ID: "old", DocumentID: "replace", IndexIdentity: "space", Embedding: []float64{1}}
	if err := idx.Upsert(ctx, []*retrieval.Result{retained, old}); err != nil {
		t.Fatal(err)
	}
	owned := idx.items["retained"]
	incoming := &retrieval.Result{ID: "new", DocumentID: "replace", IndexIdentity: "space", Embedding: []float64{1}, Metadata: map[string]any{"value": []any{"new"}}}
	if err := idx.ReplaceDocuments(ctx, []indexcontract.DocumentReplacement{{DocumentID: "replace", Results: []*retrieval.Result{incoming}}}); err != nil {
		t.Fatal(err)
	}
	if idx.items["retained"] != owned || idx.items["old"] != nil {
		t.Fatal("replacement did not reuse retained owned result or remove old revision")
	}
	if idx.items["new"] == incoming {
		t.Fatal("replacement stored caller-owned result")
	}
	retained.Embedding[0] = 8
	retained.Metadata["value"].([]any)[0] = "changed"
	incoming.Embedding[0] = 9
	incoming.Metadata["value"].([]any)[0] = "changed"
	if owned.Embedding[0] != 1 || owned.Metadata["value"].([]any)[0] != "keep" || idx.items["new"].Embedding[0] != 1 || idx.items["new"].Metadata["value"].([]any)[0] != "new" {
		t.Fatal("stored results aliased caller-owned inputs")
	}
	conflict := &retrieval.Result{ID: "retained", DocumentID: "replace", IndexIdentity: "space", Embedding: []float64{1}}
	if err := idx.ReplaceDocuments(ctx, []indexcontract.DocumentReplacement{{DocumentID: "replace", Results: []*retrieval.Result{conflict}}}); !errors.Is(err, indexcontract.ErrResultIDConflict) {
		t.Fatalf("retained ID collision: %v", err)
	}
	if idx.items["retained"] != owned || idx.items["new"] == nil {
		t.Fatal("failed replacement changed stored results")
	}
}

func TestDocumentMembershipTracksUpsertsReplacementsAndDeletes(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	idx := New()
	result := func(id, doc string) *retrieval.Result {
		return &retrieval.Result{ID: id, DocumentID: doc, IndexIdentity: "space", Embedding: []float64{1}}
	}
	if err := idx.Upsert(ctx, []*retrieval.Result{result("move", "first"), result("keep", "first")}); err != nil {
		t.Fatal(err)
	}
	if err := idx.Upsert(ctx, []*retrieval.Result{result("move", "second")}); err != nil {
		t.Fatal(err)
	}
	if err := idx.ReplaceDocuments(ctx, []indexcontract.DocumentReplacement{{DocumentID: "first", Results: []*retrieval.Result{result("new", "first")}}}); err != nil {
		t.Fatal(err)
	}
	if idx.items["move"] == nil || idx.items["keep"] != nil || idx.items["new"] == nil {
		t.Fatalf("replacement removed moved ID or retained old revision: %v", idx.items)
	}
	if err := idx.DeleteDocument(ctx, "second"); err != nil {
		t.Fatal(err)
	}
	if idx.items["move"] != nil || idx.items["new"] == nil {
		t.Fatalf("delete did not target moved document: %v", idx.items)
	}
	if err := idx.ReplaceDocuments(ctx, []indexcontract.DocumentReplacement{{DocumentID: "first"}}); err != nil {
		t.Fatal(err)
	}
	if len(idx.items) != 0 || len(idx.documents) != 0 {
		t.Fatalf("empty replacement left results or membership: %v %v", idx.items, idx.documents)
	}
	if err := idx.Reset(ctx); err != nil {
		t.Fatal(err)
	}
	if err := idx.Upsert(ctx, []*retrieval.Result{result("move", "third")}); err != nil {
		t.Fatal(err)
	}
	if err := idx.DeleteDocument(ctx, "third"); err != nil || len(idx.items) != 0 || len(idx.documents) != 0 {
		t.Fatalf("reset failed to clear membership: %v %v %v", err, idx.items, idx.documents)
	}
}

func TestReplaceDocumentsFailureKeepsDocumentMembership(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	idx := New()
	item := &retrieval.Result{ID: "retained", DocumentID: "keep", IndexIdentity: "space", Embedding: []float64{1}}
	if err := idx.Upsert(ctx, []*retrieval.Result{item}); err != nil {
		t.Fatal(err)
	}
	conflict := &retrieval.Result{ID: "retained", DocumentID: "replace", IndexIdentity: "space", Embedding: []float64{1}}
	if err := idx.ReplaceDocuments(ctx, []indexcontract.DocumentReplacement{{DocumentID: "replace", Results: []*retrieval.Result{conflict}}}); !errors.Is(err, indexcontract.ErrResultIDConflict) {
		t.Fatalf("expected retained ID conflict: %v", err)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if err := idx.ReplaceDocuments(canceled, []indexcontract.DocumentReplacement{{DocumentID: "keep"}}); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected canceled replacement: %v", err)
	}
	if err := idx.DeleteDocument(ctx, "replace"); err != nil {
		t.Fatal(err)
	}
	if idx.items["retained"] == nil || len(idx.documents["keep"]) != 1 {
		t.Fatalf("failed replacement changed retained membership: %v %v", idx.items, idx.documents)
	}
}

func TestSearchScoredPairDuringReplacement(t *testing.T) {
	ctx := context.Background()
	idx := New()
	replace := func(content string) error {
		row := &retrieval.Result{ID: "doc#0", DocumentID: "doc", IndexIdentity: "space", Content: content, Embedding: []float64{1, 0}}
		return idx.ReplaceDocuments(ctx, []indexcontract.DocumentReplacement{{DocumentID: "doc", Results: []*retrieval.Result{row}}})
	}
	if err := replace("query old"); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		for n := range 200 {
			if err := replace([]string{"query new", "query old"}[n%2]); err != nil {
				done <- err
				return
			}
		}
		done <- nil
	}()
	defer func() {
		if err := <-done; err != nil {
			t.Error(err)
		}
	}()
	vector := indexcontract.IndexQuery{Identity: "space", Vector: []float32{1, 0}}
	lexical := indexcontract.IndexQuery{Identity: "space", Text: "query"}
	for range 100 {
		v, l, err := idx.SearchScoredPair(ctx, vector, lexical)
		if err != nil || len(v) != 1 || len(l) != 1 {
			t.Fatalf("pair = %v, %v, %v", v, l, err)
		}
		if v[0].Result.Content != l[0].Result.Content {
			t.Fatalf("mixed revisions: %q and %q", v[0].Result.Content, l[0].Result.Content)
		}
		v[0].Result.Embedding[0] = 9
		if l[0].Result.Embedding[0] != 1 {
			t.Fatal("paired results alias each other")
		}
	}
	lexical.Identity = "wrong"
	if v, l, err := idx.SearchScoredPair(ctx, vector, lexical); !errors.Is(err, indexcontract.ErrIdentityMismatch) || v != nil || l != nil {
		t.Fatalf("partial pair on mismatch: %v, %v, %v", v, l, err)
	}
}
