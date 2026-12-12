package sqlite

import (
	"testing"

	"github.com/dotcommander/reliquary"
	"github.com/dotcommander/reliquary/embed"
	"github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

func TestSalienceSurvivesMigrationAndRevisionChanges(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	db := openTestDB(t)
	if _, err := db.ExecContext(ctx, `CREATE TABLE docs (id TEXT PRIMARY KEY, document_id TEXT NOT NULL,
		filename TEXT NOT NULL, content TEXT NOT NULL, metadata TEXT NOT NULL, embedding TEXT NOT NULL,
		index_identity TEXT NOT NULL DEFAULT '')`); err != nil {
		t.Fatal(err)
	}
	if _, err := db.ExecContext(ctx, `INSERT INTO docs VALUES ('a','old','','searchable',json_object(),json_array(),'space')`); err != nil {
		t.Fatal(err)
	}
	idx, err := New(db, Config{Table: "docs"})
	if err != nil {
		t.Fatal(err)
	}
	if err := idx.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	row := &retrieval.Result{ID: "z", DocumentID: "new", IndexIdentity: "space", Content: "searchable", RecencyScore: 0.1, ImportanceScore: 0.2}
	if err := idx.Upsert(ctx, []*retrieval.Result{row}); err != nil {
		t.Fatal(err)
	}
	search := func(backend index.Index) []*retrieval.Result {
		t.Helper()
		app, err := reliquary.New(reliquary.WithIndex(backend), reliquary.WithIndexIdentity("space"),
			reliquary.WithEmbedder(embed.NewHashing(2)), reliquary.WithWeights(retrieval.Weights{Recency: 0.25, Importance: 0.75}))
		if err != nil {
			t.Fatal(err)
		}
		hits, err := app.Search(ctx, "searchable", reliquary.WithExplain())
		if err != nil || len(hits) != 2 {
			t.Fatalf("search = %v, %v", hits, err)
		}
		return hits
	}
	assertRank := func() {
		t.Helper()
		memory := reliquary.NewMemoryIndex()
		legacy := &retrieval.Result{ID: "a", DocumentID: "old", IndexIdentity: "space", Content: "searchable"}
		if err := memory.Upsert(ctx, []*retrieval.Result{legacy, row}); err != nil {
			t.Fatal(err)
		}
		hits, want := search(idx), search(memory)
		for n, hit := range hits {
			if hit.ID != want[n].ID || hit.CombinedScore != want[n].CombinedScore {
				t.Fatalf("rank %d: sqlite=%+v memory=%+v", n, hit, want[n])
			}
		}
		if hits[0].ID != row.ID || hits[0].RecencyScore != row.RecencyScore || hits[0].ImportanceScore != row.ImportanceScore {
			t.Fatalf("ranking lost salience: %+v", hits[0])
		}
		if hits[1].ID != "a" || hits[1].RecencyScore != 0 || hits[1].ImportanceScore != 0 {
			t.Fatalf("legacy row = %+v", hits[1])
		}
	}
	assertRank()
	row.RecencyScore, row.ImportanceScore = 0.4, 0.6
	if err := idx.Upsert(ctx, []*retrieval.Result{row}); err != nil {
		t.Fatal(err)
	}
	assertRank()
	row.RecencyScore, row.ImportanceScore = 0.3, 0.8
	if err := idx.ReplaceDocuments(ctx, []index.DocumentReplacement{{DocumentID: row.DocumentID, Results: []*retrieval.Result{row}}}); err != nil {
		t.Fatal(err)
	}
	if err := idx.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	assertRank()
	v, l, err := idx.SearchScoredPair(ctx, index.IndexQuery{Identity: "space", Vector: []float32{1, 0}}, index.IndexQuery{Identity: "space", Text: "searchable"})
	if err != nil {
		t.Fatal(err)
	}
	for _, lane := range [][]index.ScoredCandidate{v, l} {
		if len(lane) != 2 || lane[1].Result.ID != row.ID || lane[1].Raw.Recency != row.RecencyScore || lane[1].Raw.Importance != row.ImportanceScore {
			t.Fatalf("unexpected paired candidates: %+v", lane)
		}
	}
}
