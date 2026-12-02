package postgres

import (
	"context"
	"errors"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/dotcommander/reliquary"
	"github.com/dotcommander/reliquary/document"
	"github.com/dotcommander/reliquary/embed"
	"github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
	"github.com/jackc/pgx/v5"
)

func TestEmptyIngestPreservesConcurrentWriter(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	pool := openPostgresTestPool(t, ctx)
	table := fmt.Sprintf("reliquary_empty_test_%d_%d", os.Getpid(), postgresTableSequence.Add(1))
	idx, err := New(pool, Config{Table: table})
	if err != nil {
		t.Fatal(err)
	}
	if err := idx.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_, _ = pool.Exec(context.Background(), "DROP TABLE IF EXISTS "+idx.quoted+", "+idx.stateQuoted)
	})
	app, err := reliquary.New(reliquary.WithEmbedder(embed.NewHashing(2)), reliquary.WithIndex(idx), reliquary.WithIndexIdentity("empty-ingester"))
	if err != nil {
		t.Fatal(err)
	}

	blocker, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer blocker.Rollback(context.Background())
	if _, err := blocker.Exec(ctx, "LOCK TABLE "+idx.quoted+" IN SHARE UPDATE EXCLUSIVE MODE"); err != nil {
		t.Fatal(err)
	}

	// Queue the writer before the ingester while the table is still empty.
	// Reads can proceed. Mutations must wait for the blocker to commit.
	written := make(chan error, 1)
	go func() {
		written <- idx.Upsert(ctx, []*retrieval.Result{{
			ID: "doc#0", DocumentID: "doc", Content: "preserved",
			IndexIdentity: "writer", Embedding: []float64{1, 0},
		}})
	}()
	waitForMutationQueue(t, ctx, blocker, table, 1)
	ingested := make(chan error, 1)
	go func() {
		_, err := app.Ingest(ctx, document.Document{ID: "doc"})
		ingested <- err
	}()
	waitForMutationQueue(t, ctx, blocker, table, 2)
	if err := blocker.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	if err := <-written; err != nil {
		t.Fatal(err)
	}
	if err := <-ingested; !errors.Is(err, index.ErrIdentityMismatch) {
		t.Fatalf("empty ingest error = %v, want identity mismatch", err)
	}
	items, err := idx.Search(ctx, index.IndexQuery{Identity: "writer"})
	if err != nil || len(items) != 1 || items[0].ID != "doc#0" || items[0].Content != "preserved" {
		t.Fatalf("writer's document after empty ingest = %#v, %v", items, err)
	}
}

func waitForMutationQueue(t *testing.T, ctx context.Context, tx pgx.Tx, table string, want int) {
	t.Helper()
	tick := time.NewTicker(5 * time.Millisecond)
	defer tick.Stop()
	for {
		var waiting int
		err := tx.QueryRow(ctx, `SELECT count(*) FROM pg_locks
			WHERE relation = $1::regclass AND mode = 'ShareRowExclusiveLock' AND NOT granted`, table).Scan(&waiting)
		if err != nil {
			t.Fatal(err)
		}
		if waiting == want {
			return
		}
		select {
		case <-ctx.Done():
			t.Fatalf("waiting writers on %s = %d, want %d: %v", table, waiting, want, ctx.Err())
		case <-tick.C:
		}
	}
}
