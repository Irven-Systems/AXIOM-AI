# Local training benchmark harness

`kriya.evaluation.training_benchmark` runs an opt-in matrix of actual local
fine-tuning jobs. It uses deterministic, leakage-aware 80/10/10 train,
validation, and test splits from one local JSONL source. Fixed-rank LoRA,
manual PEFT settings, and deterministic random search use the same model, data,
seed, sequence length, step limit, and per-method time budget. Kriya's
autonomous method receives the same source data and split seed, and performs
its own validation-driven search. The default integrated runner checks that
its persisted split-plan hash matches the baseline split plan and fails the
comparison if they differ. Test data is evaluated only after each method has
selected its final candidate.

Run the benchmark explicitly:

```bash
python -m kriya.evaluation.training_benchmark \
  --model models/qwen \
  --dataset data/train.jsonl \
  --time-budget-seconds 3600 \
  --max-steps 12 \
  --random-trials 3
```

The default matrix includes fixed-rank PEFT, manual PEFT, deterministic random
search, and the shared autonomous engine. Each method receives its own
`--time-budget-seconds`; the random search method shares its budget among its
candidate runs. Fine-tuning cancellation is cooperative at optimizer-step
boundaries, so one model load or in-flight step may finish after the budget.
Training steps and random candidate counts are bounded.

The run persists `raw-results.json` and `report.json` beneath
`.kriya/training-benchmarks/<benchmark-id>/`. The report includes source/model
fingerprints, split-manifest hash, candidate settings, validation and held-out
metrics, runtime and throughput, search overhead, adapter file hashes, and
measured memory values with their source. CPU process RSS is labeled as
process memory. GPU-hour quality is calculated only for CUDA runs with a
measured completed result. Memory predictions remain labeled as estimates;
completed worker telemetry is persisted as calibration observations for later
same-hardware/config estimates.

Unsloth and AdaLoRA are explicitly reported as unsupported because this
repository does not provide working training implementations for them. The
benchmark does not fabricate substitute measurements. Ablation fields report
`not_run` while the autonomous engine has no safe controls for isolating those
features; the report does not imply ablation evidence.
