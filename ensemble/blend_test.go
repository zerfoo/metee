package ensemble

import (
	"context"
	"math"
	"testing"
)

func TestBlendEqualWeights(t *testing.T) {
	b := &Blender{Weights: []float64{1.0, 1.0}}
	preds := [][]float64{
		{0.1, 0.2, 0.3},
		{0.3, 0.4, 0.5},
	}
	result, err := b.Blend(context.Background(), preds)
	if err != nil {
		t.Fatalf("Blend() error: %v", err)
	}
	expected := []float64{0.2, 0.3, 0.4}
	for i, v := range result {
		if math.Abs(v-expected[i]) > 1e-9 {
			t.Errorf("result[%d] = %v, want %v", i, v, expected[i])
		}
	}
}

func TestBlendUnequalWeights(t *testing.T) {
	b := &Blender{Weights: []float64{3.0, 1.0}}
	preds := [][]float64{
		{1.0, 0.0},
		{0.0, 1.0},
	}
	result, err := b.Blend(context.Background(), preds)
	if err != nil {
		t.Fatalf("Blend() error: %v", err)
	}
	if math.Abs(result[0]-0.75) > 1e-9 {
		t.Errorf("result[0] = %v, want 0.75", result[0])
	}
	if math.Abs(result[1]-0.25) > 1e-9 {
		t.Errorf("result[1] = %v, want 0.25", result[1])
	}
}

func TestBlendErrors(t *testing.T) {
	b := &Blender{Weights: []float64{1.0}}

	_, err := b.Blend(context.Background(), nil)
	if err == nil {
		t.Error("expected error for empty preds")
	}

	_, err = b.Blend(context.Background(), [][]float64{{1}, {2}})
	if err == nil {
		t.Error("expected error for weight/pred count mismatch")
	}

	b2 := &Blender{Weights: []float64{1.0, 1.0}}
	_, err = b2.Blend(context.Background(), [][]float64{{1, 2}, {1}})
	if err == nil {
		t.Error("expected error for mismatched prediction lengths")
	}
}
