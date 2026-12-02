package postgres

import (
	"context"
	"errors"
	"strings"
	"testing"

	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

func TestIdentityCheckedEmptyReplacementRejectsBeforeDelete(t *testing.T) {
	t.Parallel()
	locked := false
	rolledBack := false
	tx := &fixtureTx{
		exec: func(_ context.Context, sql string, _ ...any) (pgconn.CommandTag, error) {
			if !strings.HasPrefix(sql, "LOCK TABLE ") {
				t.Fatalf("unexpected mutation after identity mismatch: %s", sql)
			}
			locked = true
			return pgconn.CommandTag{}, nil
		},
		queryRow: func(_ context.Context, _ string, _ ...any) pgx.Row {
			if !locked {
				t.Fatal("read identity before locking replacement")
			}
			return fixtureRow(func(dest ...any) error {
				identity, dimension := "other", 2
				*dest[0].(**string) = &identity
				*dest[1].(**int) = &dimension
				return nil
			})
		},
		rollback: func(context.Context) error { rolledBack = true; return nil },
		commit:   func(context.Context) error { t.Fatal("committed mismatched replacement"); return nil },
	}
	idx := &Index{pool: &fixturePool{tx: tx}, quoted: `"items"`, stateQuoted: `"state"`}
	err := idx.ReplaceDocumentsWithIdentity(context.Background(), "expected", []indexcontract.DocumentReplacement{{DocumentID: "doc"}})
	if !errors.Is(err, indexcontract.ErrIdentityMismatch) {
		t.Fatalf("identity-checked empty replacement = %v", err)
	}
	if !rolledBack {
		t.Fatal("mismatched replacement did not roll back")
	}
}
