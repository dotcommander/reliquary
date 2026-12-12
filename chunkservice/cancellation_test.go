package chunkservice

import (
	"context"
	"errors"
	"testing"

	"github.com/dotcommander/reliquary/chunking"
)

type cancelSuccessEmbedder struct {
	cancel   context.CancelFunc
	cancelAt int
	calls    int
}

func (e *cancelSuccessEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	e.calls++
	vectors := make([][]float32, len(texts))
	for i := range vectors {
		vectors[i] = []float32{1, 2}
	}
	if e.calls == e.cancelAt {
		e.cancel()
	}
	return vectors, nil
}

func TestProcessCancellationAfterSuccessfulEmbedding(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		req  Request
	}{
		{
			name: "included embeddings",
			req:  Request{Text: "hello world", ChunkSize: 100, IncludeEmbeddings: true},
		},
		{
			name: "semantic embedding",
			req: Request{
				Text:      "The first sentence establishes the topic of this paragraph. The second sentence adds supporting detail and vocabulary. A third sentence provides enough units for semantic boundary detection to engage embedding at all.",
				ChunkSize: 400,
				Strategy:  chunking.Semantic,
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithCancel(t.Context())
			t.Cleanup(cancel)
			embedder := &cancelSuccessEmbedder{cancel: cancel, cancelAt: 1}
			response, err := New().WithEmbedder(embedder).Process(ctx, tc.req)
			if embedder.calls != 1 || !errors.Is(err, context.Canceled) || response != nil {
				t.Fatalf("Process = %+v, %v (calls %d); want cancellation and no response", response, err, embedder.calls)
			}
		})
	}
}

func TestProcessBatchCancellationAfterSuccessfulEmbedding(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name     string
		cancelAt int
	}{
		{name: "first item", cancelAt: 1},
		{name: "last item", cancelAt: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithCancel(t.Context())
			t.Cleanup(cancel)
			embedder := &cancelSuccessEmbedder{cancel: cancel, cancelAt: tc.cancelAt}
			response, err := New().WithEmbedder(embedder).ProcessBatch(ctx, BatchRequest{
				Texts:             []string{"first text", "second text"},
				ChunkSize:         100,
				IncludeEmbeddings: true,
			})
			if embedder.calls != tc.cancelAt || !errors.Is(err, context.Canceled) || response != nil {
				t.Fatalf("ProcessBatch = %+v, %v (calls %d); want cancellation and no partial response", response, err, embedder.calls)
			}
		})
	}
}
