package chunking

import (
	"context"
	"errors"
	"testing"

	"github.com/dotcommander/reliquary/embedding"
)

type modelDimensionEmbedder struct {
	result embedding.Result
}

func (e modelDimensionEmbedder) Embed(context.Context, embedding.Request) (embedding.Result, error) {
	return e.result, nil
}

func TestEmbedderBridgeValidatesModelDimensions(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name       string
		requestDim int
		resultDim  int
	}{
		{name: "request dimension", requestDim: 3},
		{name: "result dimension", resultDim: 3},
		{name: "declared dimensions disagree", requestDim: 2, resultDim: 3},
		{name: "negative request dimension", requestDim: -1},
		{name: "negative result dimension", resultDim: -1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			bridge := BatchEmbedderFromEmbedder(modelDimensionEmbedder{result: embedding.Result{
				Model:   embedding.ModelRef{Dim: tc.resultDim},
				Vectors: []embedding.Vector{{1, 2}},
			}}, embedding.ModelRef{Dim: tc.requestDim}, embedding.KindDocument)
			vectors, err := bridge.EmbedBatch(t.Context(), []string{"text"})
			if !errors.Is(err, embedding.ErrInvalidResult) || vectors != nil {
				t.Fatalf("EmbedBatch = %v, %v; want nil and ErrInvalidResult", vectors, err)
			}
		})
	}
}
