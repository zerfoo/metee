// Package ensemble provides methods for combining predictions from multiple models.
package ensemble

import (
	"context"
	"errors"
	"math"
)

// Blender combines multiple model predictions using weighted averaging.
type Blender struct {
	Weights []float64
}

// Blend combines multiple prediction slices into a single prediction.
// Each preds[i] is a prediction vector from model i. All prediction
// vectors must have the same length. Weights must match len(preds).
func (b *Blender) Blend(_ context.Context, preds [][]float64) ([]float64, error) {
	if len(preds) == 0 {
		return nil, errors.New("no predictions to blend")
	}
	if len(b.Weights) != len(preds) {
		return nil, errors.New("weights length must match number of prediction sets")
	}

	n := len(preds[0])
	for _, p := range preds[1:] {
		if len(p) != n {
			return nil, errors.New("all prediction vectors must have the same length")
		}
	}

	// Normalize weights
	var wSum float64
	for _, w := range b.Weights {
		wSum += w
	}
	if math.Abs(wSum) < 1e-12 {
		return nil, errors.New("weights sum to zero")
	}

	result := make([]float64, n)
	for i, p := range preds {
		w := b.Weights[i] / wSum
		for j, v := range p {
			result[j] += w * v
		}
	}

	return result, nil
}
