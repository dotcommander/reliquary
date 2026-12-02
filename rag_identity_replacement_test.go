package reliquary_test

import (
	"context"
	"errors"
	"testing"

	"github.com/dotcommander/reliquary"
	"github.com/dotcommander/reliquary/document"
	"github.com/dotcommander/reliquary/embed"
	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

type interleavedReplacementIndex struct {
	indexcontract.Index
}

func (i *interleavedReplacementIndex) ReplaceDocumentsWithIdentity(ctx context.Context, identity string, replacements []indexcontract.DocumentReplacement) error {
	// A different app writes after empty ingestion starts, immediately before
	// the mutation boundary where the empty ingest must check its identity.
	if err := i.Index.Upsert(ctx, []*retrieval.Result{{ID: "other#0", DocumentID: "doc", Content: "preserved", IndexIdentity: "other", Embedding: []float64{1, 0}}}); err != nil {
		return err
	}
	return i.Index.(indexcontract.IdentityDocumentReplacer).ReplaceDocumentsWithIdentity(ctx, identity, replacements)
}

func TestEmptyIngestChecksIdentityAtMutation(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	idx := &interleavedReplacementIndex{Index: reliquary.NewMemoryIndex()}
	app, err := reliquary.New(reliquary.WithEmbedder(embed.NewHashing(2)), reliquary.WithIndex(idx), reliquary.WithIndexIdentity("expected"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := app.Ingest(ctx, document.Document{ID: "doc"}); !errors.Is(err, reliquary.ErrIdentityMismatch) {
		t.Fatalf("empty ingest = %v", err)
	}
	got, err := idx.Search(ctx, indexcontract.IndexQuery{Identity: "other"})
	if err != nil || len(got) != 1 || got[0].Content != "preserved" {
		t.Fatalf("other identity's document = %#v, %v", got, err)
	}
}

func TestEmptyIngestRequiresAtomicIdentityCapability(t *testing.T) {
	t.Parallel()
	// Embedding the old interface hides the optional capability, as with an
	// existing custom index that has not added identity-checked replacement.
	idx := struct{ indexcontract.Index }{reliquary.NewMemoryIndex()}
	app, err := reliquary.New(reliquary.WithEmbedder(embed.NewHashing(2)), reliquary.WithIndex(idx), reliquary.WithIndexIdentity("expected"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := app.Ingest(context.Background(), document.Document{ID: "doc"}); !errors.Is(err, reliquary.ErrIdentityReplacementUnsupported) {
		t.Fatalf("empty ingest without identity capability = %v", err)
	}
}
