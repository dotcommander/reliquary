package postgres

import (
	"context"
	"errors"
	"strings"
	"testing"

	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
	"github.com/jackc/pgx/v5"
)

type pairPool struct {
	*fixturePool
	begins  int
	options pgx.TxOptions
}

func (p *pairPool) BeginTx(ctx context.Context, options pgx.TxOptions) (pgx.Tx, error) {
	p.begins++
	p.options = options
	return p.fixturePool.Begin(ctx)
}

func TestSearchScoredPairUsesOneSnapshotAndReportsLaneErrors(t *testing.T) {
	for _, failingLane := range []int{0, 1, 2, 3} {
		t.Run([]string{"success", "vector failure", "lexical failure", "commit failure"}[failingLane], func(t *testing.T) {
			queries, states, commits := 0, 0, 0
			failure := errors.New("query failure")
			var rows []*fixtureRows
			tx := &fixtureTx{
				queryRow: func(context.Context, string, ...any) pgx.Row {
					states++
					return fixtureRow(func(...any) error { return pgx.ErrNoRows })
				},
				query: func(_ context.Context, _ string, _ ...any) (pgx.Rows, error) {
					queries++
					if queries == failingLane {
						return nil, failure
					}
					r := &fixtureRows{items: []*retrieval.Result{{ID: "snapshot", Content: "beacon"}}}
					rows = append(rows, r)
					return r, nil
				},
				commit: func(context.Context) error {
					commits++
					for _, r := range rows {
						if !r.closed {
							t.Fatal("rows open at commit")
						}
					}
					if failingLane == 3 {
						return failure
					}
					return nil
				},
				rollback: func(context.Context) error { return nil },
			}
			pool := &pairPool{fixturePool: &fixturePool{tx: tx}}
			idx := &Index{pool: pool, quoted: `"items"`, stateQuoted: `"state"`}
			v, l, err := idx.SearchScoredPair(t.Context(), indexcontract.IndexQuery{Vector: []float32{1}, Limit: 1}, indexcontract.IndexQuery{Text: "beacon", Limit: 1})
			if failingLane != 0 && (v != nil || l != nil) {
				t.Fatal("partial results on failure")
			}
			if failingLane == 3 {
				if !errors.Is(err, failure) || commits != 1 || queries != 2 {
					t.Fatalf("commit failure: %v, commits=%d queries=%d", err, commits, queries)
				}
			} else if failingLane == 0 {
				if err != nil || len(v) != 1 || len(l) != 1 || queries != 2 || commits != 1 {
					t.Fatalf("error=%v queries=%d commits=%d", err, queries, commits)
				}
			} else {
				lane := []string{"", "vector lane", "lexical lane"}[failingLane]
				if !errors.Is(err, failure) || !strings.Contains(err.Error(), lane) || commits != 0 {
					t.Fatalf("error=%v commits=%d", err, commits)
				}
			}
			if pool.begins != 1 || pool.options.IsoLevel != pgx.RepeatableRead || states != 1 {
				t.Fatalf("begins=%d isolation=%v states=%d", pool.begins, pool.options.IsoLevel, states)
			}
			for _, r := range rows {
				if !r.closed {
					t.Fatal("rows left open")
				}
			}
		})
	}
}
