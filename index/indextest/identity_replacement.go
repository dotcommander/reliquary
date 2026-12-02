package indextest

import (
	"context"
	"errors"
	"testing"

	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

func runIdentityReplacementContract(t *testing.T, newIndex Factory) {
	t.Helper()
	t.Run("identity-checked replacement", func(t *testing.T) {
		idx := newIndex()
		replacer, ok := idx.(indexcontract.IdentityDocumentReplacer)
		if !ok {
			t.Skip("optional identity-checked replacement capability unavailable")
		}
		ctx := context.Background()
		empty := []indexcontract.DocumentReplacement{{DocumentID: "doc"}}
		if err := replacer.ReplaceDocumentsWithIdentity(ctx, "first", empty); err != nil {
			t.Fatalf("fresh empty replacement: %v", err)
		}
		// A fresh empty replacement must not latch identity or dimension.
		mustUpsert(t, idx, []*retrieval.Result{{ID: "item", DocumentID: "doc", IndexIdentity: "second", Embedding: []float64{1, 0}}})
		if err := replacer.ReplaceDocumentsWithIdentity(ctx, "first", empty); !errors.Is(err, indexcontract.ErrIdentityMismatch) {
			t.Fatalf("mismatched empty replacement = %v", err)
		}
		got := mustSearch(t, idx, indexcontract.IndexQuery{Identity: "second"})
		if len(got) != 1 || got[0].ID != "item" {
			t.Fatalf("mismatched empty replacement changed document: %#v", got)
		}
		if err := replacer.ReplaceDocumentsWithIdentity(ctx, "second", empty); err != nil {
			t.Fatalf("matching empty replacement: %v", err)
		}
		if got := mustSearch(t, idx, indexcontract.IndexQuery{Identity: "second"}); len(got) != 0 {
			t.Fatalf("matching empty replacement retained document: %#v", got)
		}
		if _, err := idx.Search(ctx, indexcontract.IndexQuery{Identity: "first"}); !errors.Is(err, indexcontract.ErrIdentityMismatch) {
			t.Fatalf("empty replacement cleared identity: %v", err)
		}
	})
	t.Run("identity-checked replacement rejects conflicting results on fresh index", func(t *testing.T) {
		idx := newIndex()
		replacer, ok := idx.(indexcontract.IdentityDocumentReplacer)
		if !ok {
			t.Skip("optional identity-checked replacement capability unavailable")
		}
		err := replacer.ReplaceDocumentsWithIdentity(context.Background(), "expected", []indexcontract.DocumentReplacement{{
			DocumentID: "doc", Results: []*retrieval.Result{{ID: "item", DocumentID: "doc", IndexIdentity: "other", Embedding: []float64{1, 0}}},
		}})
		if !errors.Is(err, indexcontract.ErrIdentityMismatch) {
			t.Fatalf("conflicting result identity = %v", err)
		}
		// Failed validation must leave both the rows and space unestablished.
		mustUpsert(t, idx, []*retrieval.Result{{ID: "after", DocumentID: "doc", IndexIdentity: "after", Embedding: []float64{1, 0, 0}}})
		got := mustSearch(t, idx, indexcontract.IndexQuery{Identity: "after"})
		if len(got) != 1 || got[0].ID != "after" {
			t.Fatalf("failed identity validation changed state: %#v", got)
		}
	})
}
