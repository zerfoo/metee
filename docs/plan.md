# Metee: Active Task Tracker

Design decisions are in [design.md](design.md).

## Context

Metee ("trees" in Swahili/Kikuyu) is a Go library for tree-based ML models. It currently provides a Model interface, LightGBM CGO bindings, CSV data loading, weighted ensemble blending, and evaluation metrics (Pearson, Spearman, Sharpe, MaxDrawdown, PerEraMeanCorr).

To reach feature completeness, metee needs: Parquet I/O, XGBoost bindings, a backend registry, config loading, cross-validation, hyperparameter tuning, prediction transforms (neutralization, rank normalization), additional metrics (FNC), a training orchestrator, and expanded ensemble methods.

All code follows zerfoo design standards: small interfaces, `context.Context` first param, build tags for optional CGO deps, sentinel errors with `fmt.Errorf("pkg: context: %w", err)` wrapping, table-driven tests with >= 95% coverage, struct-based config with json/env/validate tags.

### Success Criteria

| Criteria | Measure |
|----------|---------|
| Feature complete | All epics E1-E10 marked done |
| Test coverage | >= 95% per package (`go test -cover`) |
| No zerfoo dependency | `go.mod` has no zerfoo imports |
| Build without CGO | `go build ./...` succeeds (stubs for lightgbm/xgboost) |
| Build with CGO | `go build -tags lightgbm,xgboost ./...` succeeds where libs installed |

## Remaining Tasks

### E1: Backend Registry

Pluggable backend registration so consumers can register and retrieve model backends (LightGBM, XGBoost, custom) without import-time coupling.

- [x] T1.1 Implement `registry` package  Owner: done  Est: 2h  (697c24f, 2026-03-07)
  - Dependencies: none
  - Create `registry/registry.go` with `RegisterBackend(name string, factory func() model.Model)` and `GetBackend(name string) (model.Model, error)`
  - Thread-safe via `sync.RWMutex`
  - Sentinel error `ErrBackendNotFound`
  - Error format: `registry: backend %q not found`
  - Acceptance: `RegisterBackend` + `GetBackend` round-trip works; `GetBackend` for unknown name returns `ErrBackendNotFound`; tests pass with `-race`

- [x] T1.2 Register LightGBM backend via `init()`  Owner: done  Est: 30m  (26e43b8, 2026-03-07)
  - Dependencies: T1.1
  - In `lightgbm/lightgbm.go` (build-tagged), call `registry.RegisterBackend("lightgbm", ...)` in `init()`
  - Stub file does not register
  - Acceptance: `GetBackend("lightgbm")` succeeds with `-tags lightgbm`; returns `ErrBackendNotFound` without tag

### E2: XGBoost Backend

XGBoost CGO bindings following the same pattern as LightGBM.

- [x] T2.1 Implement `xgboost/params.go`  Owner: done  Est: 1h  (ab1910d, 2026-03-07)
  - Dependencies: none
  - Pure Go parameter struct: `Params` with `MaxDepth`, `LearningRate`, `NumRounds`, `Objective`, `Subsample`, `ColsampleBytree`, `MinChildWeight`, `RegAlpha`, `RegLambda`
  - `ToConfigMap() map[string]string` method
  - Acceptance: all fields serialize correctly; tests cover edge cases

- [x] T2.2 Implement `xgboost/xgboost.go` (CGO bindings)  Owner: done  Est: 3h  (9593ffe, 2026-03-07)
  - Dependencies: T2.1, T1.1
  - Build tag: `//go:build xgboost`
  - CGO linking to libxgboost (`-lxgboost`)
  - Implement `model.Model` interface: `Train`, `Predict`, `Save`, `Load`, `Importance`, `Name`
  - Register via `registry.RegisterBackend("xgboost", ...)` in `init()`
  - Acceptance: Train + Predict round-trip produces non-zero predictions; Save/Load round-trip preserves model; Importance returns feature scores

- [x] T2.3 Implement `xgboost/xgboost_stub.go`  Owner: done  Est: 30m  (ab1910d, 2026-03-07)
  - Dependencies: T2.1
  - Build tag: `//go:build !xgboost`
  - All methods return `errors.New("xgboost: build without xgboost tag")`
  - Acceptance: `go build ./...` succeeds without xgboost tag; stub methods return descriptive errors

### E3: Parquet Data Loader

Parquet I/O for loading large tabular datasets.

- [x] T3.1 Implement `data/parquet.go`  Owner: done  Est: 3h  (a3712d3, 2026-03-07)
  - Dependencies: none
  - Add `github.com/parquet-go/parquet-go` dependency
  - `LoadParquet(ctx context.Context, path string, opts ...LoadOption) (*Dataset, error)`
  - Load options: `WithFeaturePrefix(prefix string)` to filter columns, `WithTargetColumn(name string)`, `WithEraColumn(name string)`, `WithIDColumn(name string)`
  - Stream rows to avoid loading entire file into memory at once
  - Error format: `data: parquet: %w`
  - Acceptance: loads a Parquet file into `Dataset` with correct IDs, features, targets, eras, feature names; handles missing columns gracefully

- [x] T3.2 Implement `data/parquet_test.go`  Owner: done  Est: 1h  (a3712d3, 2026-03-07)
  - Dependencies: T3.1
  - Create small test Parquet files in `testdata/`
  - Test: load with all options, load with defaults, load with missing columns, load with context cancellation
  - Acceptance: >= 95% coverage on `parquet.go`

### E4: Config System

YAML config loading following zerfoo's `config.Load[T]` pattern.

- [x] T4.1 Implement `config/config.go`  Owner: done  Est: 2h  (878356f, 2026-03-07)
  - Dependencies: none
  - Generic loader: `func Load[T any](path string) (T, error)`
  - YAML parsing via `gopkg.in/yaml.v3`
  - Struct tags: `yaml`, `env` (environment variable override), `validate` (required, min, max)
  - Validate after load: check `validate` tags, return all validation errors
  - Error format: `config: %w`
  - Acceptance: loads YAML into struct; env vars override YAML values; validation catches missing required fields and out-of-range values

- [x] T4.2 Define `config/training.go`  Owner: done  Est: 1h  (88ade2e, 2026-03-07)
  - Dependencies: T4.1
  - `TrainingConfig` struct: `Backend` (string), `ModelParams` (map), `DataPath`, `TargetColumn`, `EraColumn`, `IDColumn`, `FeaturePrefix`, `TrainEras`/`ValidEras` (int ranges), `Seed` (int64)
  - `EnsembleConfig` struct: `Models` ([]TrainingConfig), `Weights` ([]float64), `BlendMethod` (string)
  - Acceptance: round-trip YAML marshal/unmarshal preserves all fields

### E5: Prediction Transforms

Post-prediction transformations for rank normalization, gaussianization, neutralization, and exposure computation.

- [x] T5.1 Implement `transform/rank.go`  Owner: done  Est: 1h  (e933b63, 2026-03-07)
  - Dependencies: none
  - `RankNormalize(values []float64) []float64` -- maps to uniform [0, 1] via rank
  - `Gaussianize(values []float64) []float64` -- maps ranks to Gaussian quantiles via `math.Erfinv`
  - Acceptance: output is uniformly distributed in [0,1] for RankNormalize; output has mean~0 std~1 for Gaussianize; handles ties correctly

- [x] T5.2 Implement `transform/neutralize.go`  Owner: done  Est: 2h  (5db3385, 2026-03-07)
  - Dependencies: none
  - `Neutralize(predictions []float64, features [][]float64, proportion float64) []float64`
  - OLS regression: `pred -= proportion * features @ pinv(features) @ pred`
  - Use `gonum.org/v1/gonum/mat` for matrix operations and pseudoinverse
  - Accepts `proportion` in [0, 1] (1.0 = full neutralization)
  - Acceptance: neutralized predictions have near-zero correlation with each input feature; proportion=0 returns original predictions

- [x] T5.3 Implement `transform/exposure.go`  Owner: done  Est: 1h  (86795d3, 2026-03-07)
  - Dependencies: none
  - `ComputeExposures(predictions []float64, features [][]float64, featureNames []string) map[string]float64`
  - Returns Pearson correlation of predictions with each feature
  - `MaxExposure(exposures map[string]float64) (string, float64)` -- returns feature with highest absolute exposure
  - Acceptance: exposures match manual Pearson computation; MaxExposure returns correct feature

- [x] T5.4 Implement `transform/pipeline.go`  Owner: done  Est: 1h  (712aff5, 2026-03-07)
  - Dependencies: T5.1, T5.2, T5.3
  - `Pipeline` struct with ordered list of `Transform` interface: `Apply(ctx context.Context, preds []float64, features [][]float64) ([]float64, error)`
  - Built-in transforms: `RankNormalizeTransform`, `GaussianizeTransform`, `NeutralizeTransform`
  - Acceptance: pipeline applies transforms in order; empty pipeline returns input unchanged

### E6: Metrics Improvements

Expand metrics package with FNC, per-era aggregation, and positive era ratio.

- [x] T6.1 Implement `metrics.FeatureNeutralCorrelation`  Owner: done  Est: 1h  (1613c5b, 2026-03-07)
  - Dependencies: T5.2
  - `FeatureNeutralCorrelation(preds, targets []float64, features [][]float64) float64`
  - Neutralize predictions against features (proportion=1.0), then compute Pearson with targets
  - Acceptance: FNC < raw Pearson correlation when predictions are feature-correlated

- [x] T6.2 Implement `metrics.PerEraReport`  Owner: done  Est: 1h  (d7bbe73, 2026-03-07)
  - Dependencies: none
  - `PerEraReport(preds, targets []float64, eras []int) EraReport`
  - `EraReport` struct: `MeanCorr`, `Sharpe`, `MaxDrawdown`, `PositiveRatio` (fraction of eras with positive corr), `PerEra` (map[int]float64 of individual era correlations)
  - Acceptance: all fields computed correctly; empty input returns zero-value report

- [x] T6.3 Implement `metrics.SpearmanPerEra`  Owner: done  Est: 30m  (d7bbe73, 2026-03-07)
  - Dependencies: none
  - `SpearmanPerEra(preds, targets []float64, eras []int) float64` -- mean per-era Spearman correlation
  - Acceptance: matches manual per-era Spearman computation

### E7: Cross-Validation

Era-aware cross-validation for time-series tournament data.

- [x] T7.1 Implement `cv/split.go`  Owner: done  Est: 1.5h  (6fee49f, 2026-03-07)
  - Dependencies: none
  - `KFold(eras []int, k int) []Fold` -- era-level k-fold (groups of eras, not individual rows)
  - `WalkForward(eras []int, trainSize, validSize, step int) []Fold`
  - `Fold` struct: `TrainEras []int`, `ValidEras []int`
  - Acceptance: KFold produces k non-overlapping folds covering all eras; WalkForward produces expanding/sliding window folds

- [x] T7.2 Implement `cv/cv.go`  Owner: done  Est: 2h  (efce870, 2026-03-07)
  - Dependencies: T7.1
  - `CrossValidate(ctx context.Context, ds *data.Dataset, model model.Model, folds []Fold, metric func([]float64, []float64) float64) (CVResult, error)`
  - `CVResult` struct: `Scores []float64` (per-fold), `Mean`, `Std float64`
  - Trains model on train eras, predicts on valid eras, computes metric per fold
  - Context cancellation stops remaining folds
  - Acceptance: CVResult.Mean matches manual mean of fold scores; cancellation stops early

### E8: Hyperparameter Tuning

Grid and random search over parameter spaces.

- [x] T8.1 Implement `tuning/space.go`  Owner: done  Est: 1h  (0be26d6, 2026-03-07)
  - Dependencies: none
  - `ParamSpace` struct: map of param name to `ParamRange`
  - `ParamRange` variants: `Discrete(values []any)`, `Uniform(low, high float64)`, `LogUniform(low, high float64)`, `IntRange(low, high int)`
  - `Grid() []map[string]any` -- generates full cartesian product
  - `Sample(rng *rand.Rand) map[string]any` -- random sample from space
  - Acceptance: Grid covers all combinations; Sample produces values within ranges

- [x] T8.2 Implement `tuning/search.go`  Owner: done  Est: 2h  (7d0db9c, 2026-03-07)
  - Dependencies: T8.1, T7.2
  - `GridSearch(ctx, dataset, modelFactory, paramSpace, folds, metric) (SearchResult, error)`
  - `RandomSearch(ctx, dataset, modelFactory, paramSpace, folds, metric, nTrials) (SearchResult, error)`
  - `SearchResult` struct: `BestParams map[string]any`, `BestScore float64`, `AllTrials []Trial`
  - `Trial` struct: `Params`, `CVResult`, `Duration`
  - Log each trial to stdout
  - Acceptance: GridSearch evaluates all combinations; RandomSearch evaluates nTrials; BestParams corresponds to highest metric score

### E9: Training Orchestrator

Training loop with validation, early stopping, and checkpointing.

- [x] T9.1 Implement `trainer/trainer.go`  Owner: done  Est: 2h  (767b60a, 2026-03-07)
  - Dependencies: T4.1
  - `Trainer` struct with `Run(ctx context.Context, cfg TrainerConfig, model model.Model, train, valid *data.Dataset) (TrainResult, error)`
  - `TrainerConfig`: `MaxRounds int`, `EarlyStoppingRounds int`, `EarlyStoppingMetric func`, `CheckpointDir string`, `CheckpointEvery int`
  - For tree models: `MaxRounds` maps to boosting iterations (pass to model.Train)
  - Validate after training, compute metrics, save checkpoint
  - `TrainResult`: `BestScore float64`, `BestRound int`, `ValidationScores []float64`, `CheckpointPath string`
  - Acceptance: early stopping triggers when metric doesn't improve for N rounds; checkpoints saved at configured intervals

- [x] T9.2 Implement `trainer/callbacks.go`  Owner: done  Est: 1h  (092caae, 2026-03-07)
  - Dependencies: T9.1
  - `Callback` interface: `OnTrainStart(ctx)`, `OnRoundEnd(ctx, round, metrics)`, `OnTrainEnd(ctx, result)`
  - Built-in callbacks: `LogCallback` (logs metrics per round), `EarlyStopCallback`
  - Trainer accepts `[]Callback`
  - Acceptance: LogCallback prints metrics; EarlyStopCallback stops training at correct round

### E10: Ensemble Improvements

Expand ensemble package with stacking and rank-based blending.

- [x] T10.1 Implement `ensemble/rank_blend.go`  Owner: done  Est: 1h  (32ebe11, 2026-03-07)
  - Dependencies: T5.1
  - `RankBlend(ctx, preds [][]float64, weights []float64) ([]float64, error)`
  - Rank-normalize each prediction set to [0,1] before weighted averaging
  - Acceptance: output is in [0,1]; rank-blended result differs from raw blend when scales differ

- [x] T10.2 Implement `ensemble/stacking.go`  Owner: done  Est: 2h  (008c6f7, 2026-03-07)
  - Dependencies: T7.2
  - `Stacker` struct: `BaseModels []model.Model`, `MetaModel model.Model`
  - `Fit(ctx, dataset, folds)` -- generate out-of-fold predictions from base models, train meta-model on stacked predictions
  - `Predict(ctx, features)` -- predict with base models, feed to meta-model
  - Acceptance: stacked predictions differ from simple blend; meta-model trains on correct out-of-fold matrix

### E11: Model Interface Improvements

Add optional interfaces for validation and optimization.

- [x] T11.1 Add `model.Validator` interface  Owner: done  Est: 30m  (5abad03, 2026-03-07)
  - Dependencies: none
  - `Validator` interface: `Validate(ctx, features, targets []float64) (map[string]float64, error)` -- returns named metrics
  - LightGBM and XGBoost implement by predicting on validation set and computing metrics
  - Acceptance: type assertion `model.(Validator)` works for LightGBM booster

- [x] T11.2 Add `model.Configurable` interface  Owner: done  Est: 30m  (5abad03, 2026-03-07)
  - Dependencies: none
  - `Configurable` interface: `SetParams(params map[string]any) error` -- for tuning integration
  - LightGBM and XGBoost implement by updating their Params struct
  - Acceptance: `SetParams` changes model behavior on next `Train` call

### E12: Documentation

Update design.md and add package documentation.

- [x] T12.1 Update `docs/design.md`  Owner: done  Est: 2h  (b182862, 2026-03-07)
  - Dependencies: all prior epics
  - Expand package layout to reflect all new packages
  - Document all interfaces (Model, Validator, Configurable, Transform, Callback)
  - Document registry pattern, config system, build tag strategy
  - Add dependency diagram
  - Add error handling conventions section
  - Acceptance: design.md reflects actual codebase; all public interfaces documented

- [x] T12.2 Add package-level doc comments  Owner: done  Est: 1h  (2026-03-07, already documented)
  - Dependencies: all prior epics
  - Every package has a `doc.go` or leading comment in primary file
  - Follow Go convention: "Package X provides..."
  - Acceptance: `go doc ./...` produces meaningful output for every package

## Dependency Graph

```
E1 (Registry) ──────────────────┐
  │                              │
  ├── E2 (XGBoost) ─────────────┤
  │                              │
E3 (Parquet) ────────────────────┤
  │                              │
E4 (Config) ─────────────────────┤
  │                              │
E5 (Transforms) ─────┬──────────┤
  │                   │          │
  │            E6 (Metrics) ─────┤
  │                              │
E7 (Cross-Validation) ──────────┤
  │                              │
  ├── E8 (Tuning) ───────────────┤
  │                              │
E9 (Trainer) ────────────────────┤
  │                              │
E10 (Ensemble) ──────────────────┤
  │                              │
E11 (Model Interfaces) ─────────┤
  │                              │
  └──────────────────── E12 (Docs)
```

## Parallel Work

| Track | Epics | Description |
|-------|-------|-------------|
| Track A: Core Infrastructure | E1, E4 | Registry + config (no external deps beyond YAML) |
| Track B: Backends | E2 | XGBoost bindings (depends on E1) |
| Track C: Data | E3 | Parquet loader (independent) |
| Track D: Transforms + Metrics | E5, E6 | Transforms + FNC (independent, E6.1 depends on E5.2) |
| Track E: ML Pipeline | E7, E8, E9 | CV, tuning, training (E8 depends on E7) |
| Track F: Ensemble | E10 | Rank blend + stacking (depends on E5.1, E7) |
| Track G: Interfaces + Docs | E11, E12 | Polish (after all other epics) |

Tracks A, C, and D can proceed in parallel. Track B follows Track A. Track E can start after Track A. Track F can start after Tracks D and E.

## Milestones

| ID | Milestone | Depends On | Exit Criteria |
|----|-----------|------------|---------------|
| M1 | Core Infrastructure | E1, E4 | Registry and config loader working with tests |
| M2 | Data Complete | E3, M1 | Parquet loading into Dataset with config |
| M3 | Backends Complete | E2, M1 | LightGBM + XGBoost both registered, trainable, predictable |
| M4 | Transforms Complete | E5, E6 | Neutralize, rank normalize, FNC all working |
| M5 | ML Pipeline | E7, E8, E9 | Cross-validation, tuning, and training orchestrator working |
| M6 | Feature Complete | E10, E11, E12 | All epics done, docs updated, >= 95% coverage |

## Risk Register

| ID | Risk | Impact | Likelihood | Mitigation |
|----|------|--------|------------|------------|
| R1 | XGBoost C API incompatibility | High | Low | Pin to stable XGBoost version; test on CI with specific version |
| R2 | Parquet library doesn't support all column types | Medium | Medium | Test with real Numerai v5.2 files early; fall back to Apache Arrow if needed |
| R3 | gonum dependency too heavy | Low | Low | gonum/mat is well-maintained; only used in transform/neutralize.go |
| R4 | CGO build complexity on CI | Medium | Medium | CI matrix: test without tags (stubs only) + test with tags where libs available |
| R5 | Stacking overfits on small era counts | Medium | Medium | Use proper out-of-fold predictions; document minimum era requirements |

## Operating Procedure

- **Definition of done:** Compiles, tests pass with `-race`, `gofmt`/`go vet` clean, >= 95% coverage, committed.
- **Tests:** Table-driven. Use `t.Helper()` in test helpers. Use `testdata/` for fixtures.
- **Errors:** Sentinel errors for expected cases. Wrap with `fmt.Errorf("pkg: context: %w", err)`.
- **Interfaces:** Small, single-responsibility. `context.Context` as first parameter.
- **Build tags:** `//go:build lightgbm` / `//go:build xgboost` for CGO. Stubs return descriptive errors.
- **Commits:** Small, logical. Never mix packages in one commit.
- **Dependencies:** Minimize external deps. Allowed: `gopkg.in/yaml.v3`, `github.com/parquet-go/parquet-go`, `gonum.org/v1/gonum`. No zerfoo imports.

## Progress Log

- **2026-03-06: Initial plan created.** 12 epics, 28 tasks covering registry, XGBoost, Parquet, config, transforms, metrics, CV, tuning, trainer, ensemble, model interfaces, and docs. Estimated ~2-3 weeks of work.
- **2026-03-07: Wave 1 complete.** 12 tasks done (T1.1, T2.1, T2.3, T4.1, T5.1, T5.2, T5.3, T6.2, T6.3, T7.1, T8.1, T11.1, T11.2). 10 commits. All tests pass with -race. Packages: registry, config, transform, cv, tuning, xgboost (params+stub), model (interfaces).
- **2026-03-07: Wave 2 complete.** 7 tasks done (T1.2, T4.2, T5.4, T6.1, T7.2, T9.1, T10.1). Import cycle resolved by inlining neutralization in metrics.
- **2026-03-07: Wave 3 complete.** 7 tasks done (T3.1, T3.2, T8.2, T9.2, T10.2, T12.1, T12.2). Parquet loader, search, callbacks, stacking, docs all complete. 27/28 tasks done. Only T2.2 (XGBoost CGO) remaining -- requires libxgboost.
- **2026-03-07: T2.2 complete.** XGBoost CGO bindings implemented and tested on Atom (libxgboost 2.0.2, ARM64). All 28/28 tasks done. Metee is feature complete.
