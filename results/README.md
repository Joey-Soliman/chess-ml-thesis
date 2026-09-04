# Experiment Results

This directory separates preliminary artifacts from reproducible thesis runs.

## Layout

- `archive/`: historical results that are retained for provenance but are not final thesis evidence.
- `runs/`: one immutable directory per future training run.
- `summaries/`: cross-run comparison tables and thesis-ready aggregate results.
- `templates/`: metadata and metric schemas to copy into each new run.

Large logs, checkpoints, and generated result files remain ignored by Git. The directory documentation, schemas, and preliminary archive manifest are versioned.

## Future run identifiers

Use this format:

```text
YYYYMMDD_HHMM_method_experiment_seed
```

Examples:

```text
20260910_1430_sl_clean_baseline_seed42
20260922_0915_rl_multistep_dqn_seed42
20261005_1800_bridge_sl_puzzles_seed7
```

Do not reuse a run identifier. A run directory should never be overwritten or appended to by a different execution.

## Required contents of each run

```text
results/runs/<run_id>/
  metadata.yaml
  train_metrics.csv
  validation_metrics.csv
  test_metrics.csv          # create only for the locked final evaluation
  notes.md
  predictions.*             # optional, recommended for final runs
```

The corresponding checkpoint should use the same run identifier under `models/runs/<run_id>/`. Record its path in `metadata.yaml`.

## Evaluation discipline

1. Training data fits parameters.
2. Validation data selects checkpoints and configurations.
3. Test data is evaluated only after the configuration is frozen.
4. Record all random seeds, split identifiers, filters, code revision, hardware, and runtime.
5. Preserve raw metrics at full precision. Round only in summary tables.
6. Report failed or interrupted runs instead of silently replacing them.
7. Aggregate final results across at least three seeds.

## Result status

Every run must be labelled as one of:

- `development`: pipeline debugging; not used for conclusions.
- `preliminary`: informative but affected by a known limitation or incomplete protocol.
- `candidate`: protocol-compliant validation run eligible for model selection.
- `final`: frozen configuration evaluated on the untouched test set.
