package sqlite

import (
	"testing"

	"github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

func TestOperationsStayInMainAfterMigration(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	db := openTestDB(t)
	idx, err := New(db, Config{Table: "docs"})
	if err != nil {
		t.Fatal(err)
	}
	if err := idx.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	// This connection acquires caller-owned temp objects after Migrate.
	for _, table := range []string{"docs", "docs_fts", "docs_state"} {
		if _, err := db.ExecContext(ctx, `CREATE TEMP TABLE `+table+` (marker TEXT)`); err != nil {
			t.Fatal(err)
		}
		if _, err := db.ExecContext(ctx, `INSERT INTO temp.`+table+` VALUES ('keep')`); err != nil {
			t.Fatal(err)
		}
	}
	row := &retrieval.Result{ID: "hit", DocumentID: "owner", IndexIdentity: "first", Content: "before"}
	if err := idx.Upsert(ctx, []*retrieval.Result{row}); err != nil {
		t.Fatal(err)
	}
	row.Content = "after"
	if err := idx.ReplaceDocuments(ctx, []index.DocumentReplacement{{DocumentID: "owner", Results: []*retrieval.Result{row}}}); err != nil {
		t.Fatal(err)
	}
	hits, err := idx.Search(ctx, index.IndexQuery{Identity: "first", Text: "after"})
	if err != nil || len(hits) != 1 || hits[0].ID != row.ID {
		t.Fatalf("main search = %v, %v", hits, err)
	}
	if err := idx.DeleteDocument(ctx, "owner"); err != nil {
		t.Fatal(err)
	}
	if err := idx.Upsert(ctx, []*retrieval.Result{row}); err != nil {
		t.Fatal(err)
	}
	if err := idx.Reset(ctx); err != nil {
		t.Fatal(err)
	}
	for _, table := range []string{"docs", "docs_fts", "docs_state"} {
		var marker string
		if err := db.QueryRowContext(ctx, `SELECT marker FROM temp.`+table).Scan(&marker); err != nil || marker != "keep" {
			t.Fatalf("temp.%s = %q, %v", table, marker, err)
		}
	}
	var rows int
	if err := db.QueryRowContext(ctx, `SELECT (SELECT count(*) FROM main.docs) + (SELECT count(*) FROM main.docs_fts)`).Scan(&rows); err != nil || rows != 0 {
		t.Fatalf("main rows after reset = %d, %v", rows, err)
	}
	row.IndexIdentity = "second"
	if err := idx.Upsert(ctx, []*retrieval.Result{row}); err != nil {
		t.Fatalf("reset left identity latched: %v", err)
	}
}

func TestMigrationRejectsUnsupportedTablesBeforeCreatingFTS(t *testing.T) {
	t.Parallel()
	for name, ddl := range map[string]string{
		"base": `CREATE TABLE docs (id TEXT PRIMARY KEY, document_id TEXT NOT NULL, filename TEXT NOT NULL,
			content TEXT NOT NULL, metadata TEXT NOT NULL, embedding TEXT NOT NULL, extra TEXT)`,
		"state": `CREATE TABLE docs_state (singleton INTEGER PRIMARY KEY, index_identity TEXT,
			embedding_dimension INTEGER, extra TEXT)`,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			db := openTestDB(t)
			if _, err := db.ExecContext(ctx, ddl); err != nil {
				t.Fatal(err)
			}
			idx, err := New(db, Config{Table: "docs"})
			if err != nil {
				t.Fatal(err)
			}
			if idx.Migrate(ctx) == nil || idx.RepairFTS(ctx) == nil {
				t.Fatal("accepted unsupported table")
			}
			var tables int
			if err := db.QueryRowContext(ctx, `SELECT count(*) FROM main.sqlite_master WHERE type='table'`).Scan(&tables); err != nil || tables != 1 {
				t.Fatalf("schema after rejection = %d tables, %v", tables, err)
			}
		})
	}
}
