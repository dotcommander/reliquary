package postgres

import (
	"context"
	"strings"
	"testing"

	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

func TestSalienceMigrationStatements(t *testing.T) {
	t.Parallel()
	var statements []string
	tx := &fixtureTx{
		exec: func(_ context.Context, sql string, _ ...any) (pgconn.CommandTag, error) {
			statements = append(statements, sql)
			return pgconn.CommandTag{}, nil
		},
		queryRow: func(_ context.Context, sql string, _ ...any) pgx.Row {
			return fixtureRow(func(dest ...any) error {
				switch {
				case strings.Contains(sql, "WHERE singleton"):
					return pgx.ErrNoRows
				case strings.Contains(sql, "COUNT(*)"):
					*dest[0].(*string), *dest[1].(*string), *dest[2].(*int) = "", "", 0
				case strings.Contains(sql, "vector_dims"):
					*dest[0].(**int), *dest[1].(**int) = nil, nil
				default:
					t.Errorf("unexpected migration query: %s", sql)
				}
				return nil
			})
		},
		commit:   func(context.Context) error { return nil },
		rollback: func(context.Context) error { return pgx.ErrTxClosed },
	}
	idx := &Index{pool: &fixturePool{tx: tx}, table: "items", quoted: `"items"`, stateQuoted: `"state"`}
	if err := idx.Migrate(t.Context()); err != nil {
		t.Fatal(err)
	}
	var create, alter string
	for _, sql := range statements {
		if strings.Contains(sql, `CREATE TABLE IF NOT EXISTS "items"`) {
			create = sql
		}
		if strings.Contains(sql, "ADD COLUMN IF NOT EXISTS recency_score") {
			alter = sql
		}
	}
	for _, column := range []string{"recency_score", "importance_score"} {
		if !strings.Contains(create, column+" double precision NOT NULL DEFAULT 0") || !strings.Contains(alter, "ADD COLUMN IF NOT EXISTS "+column+" double precision NOT NULL DEFAULT 0") {
			t.Errorf("missing fresh or legacy definition for %s: create=%q alter=%q", column, create, alter)
		}
	}
}

func TestSalienceBatchedWrites(t *testing.T) {
	t.Parallel()
	for _, replacement := range []bool{false, true} {
		name := "upsert"
		if replacement {
			name = "replacement"
		}
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			writes := 0
			tx := &batchedFixtureTx{fixtureTx: &fixtureTx{
				exec: func(context.Context, string, ...any) (pgconn.CommandTag, error) { return pgconn.CommandTag{}, nil },
				queryRow: func(context.Context, string, ...any) pgx.Row {
					return fixtureRow(func(...any) error { return pgx.ErrNoRows })
				},
				query:    func(context.Context, string, ...any) (pgx.Rows, error) { return &retainedRows{}, nil },
				commit:   func(context.Context) error { return nil },
				rollback: func(context.Context) error { return pgx.ErrTxClosed },
			}, send: func(_ context.Context, batch *pgx.Batch) pgx.BatchResults {
				for _, q := range batch.QueuedQueries {
					if strings.Contains(q.SQL, "DELETE FROM") {
						continue
					}
					writes++
					for _, fragment := range []string{"index_identity, recency_score, importance_score", "$7, $8, $9", "recency_score = EXCLUDED.recency_score", "importance_score = EXCLUDED.importance_score"} {
						if !strings.Contains(q.SQL, fragment) {
							t.Errorf("write query missing %q: %s", fragment, q.SQL)
						}
					}
					if len(q.Arguments) != 9 || q.Arguments[7] != float64(0.25) || q.Arguments[8] != float64(0.75) {
						t.Errorf("write arguments = %#v", q.Arguments)
					}
				}
				return &replacementBatchResults{remaining: batch.Len()}
			}}
			idx := &Index{pool: &fixturePool{tx: tx}, quoted: `"items"`, stateQuoted: `"state"`}
			item := &retrieval.Result{ID: "id", DocumentID: "doc", RecencyScore: 0.25, ImportanceScore: 0.75}
			var err error
			if replacement {
				err = idx.ReplaceDocuments(t.Context(), []indexcontract.DocumentReplacement{{DocumentID: "doc", Results: []*retrieval.Result{item}}})
			} else {
				err = idx.Upsert(t.Context(), []*retrieval.Result{item})
			}
			if err != nil || writes != 1 {
				t.Fatalf("error=%v writes=%d", err, writes)
			}
		})
	}
}

func TestSalienceSearchAndPairedSearch(t *testing.T) {
	t.Parallel()
	queries := 0
	tx := &fixtureTx{
		queryRow: func(context.Context, string, ...any) pgx.Row {
			return fixtureRow(func(...any) error { return pgx.ErrNoRows })
		},
		query: func(_ context.Context, sql string, _ ...any) (pgx.Rows, error) {
			queries++
			if !strings.Contains(sql, "index_identity, recency_score, importance_score FROM") {
				t.Errorf("search projection missing salience: %s", sql)
			}
			return &fixtureRows{items: []*retrieval.Result{{ID: "id", Content: "beacon", RecencyScore: 0.25, ImportanceScore: 0.75}}}, nil
		},
		commit:   func(context.Context) error { return nil },
		rollback: func(context.Context) error { return pgx.ErrTxClosed },
	}
	idx := &Index{pool: &fixturePool{tx: tx}, quoted: `"items"`, stateQuoted: `"state"`, lexicalCandidateLimit: 10, textSearchConfig: "simple"}
	text := indexcontract.IndexQuery{Text: "beacon", Limit: 1}
	results, err := idx.Search(t.Context(), text)
	if err != nil || len(results) != 1 {
		t.Fatalf("search results=%v error=%v", results, err)
	}
	if results[0].RecencyScore != 0.25 || results[0].ImportanceScore != 0.75 {
		t.Fatalf("search salience = %v, %v", results[0].RecencyScore, results[0].ImportanceScore)
	}
	first, second, err := idx.SearchScoredPair(t.Context(), indexcontract.IndexQuery{Vector: []float32{1}, Limit: 1}, text)
	if err != nil || len(first) != 1 || len(second) != 1 {
		t.Fatalf("paired results=%v, %v error=%v", first, second, err)
	}
	for _, lane := range [][]indexcontract.ScoredCandidate{first, second} {
		if lane[0].Result.RecencyScore != 0.25 || lane[0].Result.ImportanceScore != 0.75 ||
			lane[0].Raw.Recency != 0.25 || lane[0].Raw.Importance != 0.75 {
			t.Errorf("paired salience = %v, %v", lane[0].Result.RecencyScore, lane[0].Result.ImportanceScore)
		}
	}
	if queries != 3 {
		t.Errorf("queries = %d, want 3", queries)
	}
}
