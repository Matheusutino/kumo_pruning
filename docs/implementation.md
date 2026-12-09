# Implementation

The benchmark lives in `src/fm_pruning/`. The TabArena runner verifies the official model checkout and checkpoint, records the fixed dataset partition, and coordinates the five-fold study for Small, Medium, and Large.

Grouped cross-validation creates the labeled context and test partitions and combines the out-of-fold predictions. The pruning code builds masks from frozen weights or separate calibration datasets. The inference layer applies each mask to the ICL stack and records the resulting execution trace. The evaluation code saves predictions, metrics, and paired latency measurements.

Each run writes its configuration, coverage, predictions, and metrics under its output root. The runner can resume from artifacts already saved there. An evaluation that adds the synthetic method can also reuse the corresponding real-data run's probabilities under the same output root. The host running the benchmark measures latency locally.

See the [experimental protocol](experimental-protocol.md) for the fold construction, metric definitions, and scope of the timing measurement.
