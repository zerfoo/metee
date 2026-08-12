package model_test

import (
	"context"

	"github.com/zerfoo/metee/model"
)

// Verify that a concrete type can satisfy the Model interface at compile time.
var _ model.Model = (*mockModel)(nil)

type mockModel struct{}

func (m *mockModel) Train(_ context.Context, _ [][]float64, _ []float64) error {
	return nil
}

func (m *mockModel) Predict(_ context.Context, _ [][]float64) ([]float64, error) {
	return nil, nil
}

func (m *mockModel) Save(_ context.Context, _ string) error { return nil }
func (m *mockModel) Load(_ context.Context, _ string) error { return nil }

func (m *mockModel) Importance() (map[string]float64, error) { return nil, nil }
func (m *mockModel) Name() string                           { return "mock" }
