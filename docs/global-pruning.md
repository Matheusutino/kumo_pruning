# Global pruning for Kumo Tabular

This experiment builds a fixed mask for each model size, method, and pruning budget. Every evaluation fold uses that mask and the original checkpoint weights. Medium and Large remove 2, 4, 6, or 12 of 24 ICL blocks. Small removes 1, 2, 3, or 6 of 12.

**Weight Norm** computes the L2 norm of all parameters in each original ICL block and removes the lowest-scoring blocks. It needs zero calibration datasets and zero calibration forwards.

**WRP** compares attention output and MLP down projections with linear CKA, combines the result with relative projection scales, and uses spectral clustering to allocate removals. It preserves the first and last ICL blocks. The Kumo adaptation uses six projection norms because its GELU MLP has no gate projection. WRP uses zero calibration forwards. [WRP paper](https://arxiv.org/html/2609.09883v2#S3)

**Global ShortGPT** uses one forward on the inner validation partition of the first grouped fold of each calibration dataset. It averages Block Influence across the validation query rows within each dataset and then averages the dataset scores with equal weights. The ranking is computed once. Labeled rows in the inner training partition provide the usual ICL context. Validation labels are outside the scoring function.

Blood Transfusion (46913), Credit-g (46918), and Website Phishing (46963) form the fixed real calibration pool. The evaluation excludes the five largest remaining datasets by row count. These are GiveMeSomeCredit, Customer Satisfaction in Airline, SDSS17, APSFailure, and Diabetes130US. The other 30 form the common evaluation set for all three model sizes. The runner saves the partition in `particao_global.csv` and only accepts evaluation IDs via `--dataset`.

## Run

From the repository root, with the checkpoint for the selected size available:

```bash
export PYTHONPATH="$PWD/src:$PWD/structured-data-models${PYTHONPATH:+:$PYTHONPATH}"
size=large
uv run --no-project python -u -m fm_pruning.tabarena_cv run-global --synthetic \
  --size "$size" --output-root "results/tabarena_global_${size}_$(hostname -s)"
```

For a short integration check, add `--dataset 46921 --latency-rounds 1`. The runner stores the timing protocol in a separate directory and reuses the same masks and exports when the full timing protocol runs under the same output root.

The output root contains `global_selection.json` for Weight Norm and ShortGPT Real, and `wrp_selection.json` for WRP. The evaluation directories contain `-expanded-30-full-development-`. Evaluation uses five stratified grouped folds per dataset, all non-test rows as context, and zero per-fold calibration.

### Parallel preparation and serial evaluation

Use `--phase prepare` to select the masks and export checkpoints. Use `--phase evaluate` with the same output root to evaluate the saved masks. The default `--phase all` combines the two phases. On a shared GPU, wait for all preparation jobs to exit before starting the timed evaluation.

```bash
host=$(hostname -s)
pids=()
for size in large medium small; do
  uv run --no-project python -u -m fm_pruning.tabarena_cv run-global --synthetic \
    --size "$size" --output-root "results/tabarena_global_${size}_$host" --phase prepare &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done

if [ "$failed" -eq 0 ]; then
  for size in large medium small; do
    uv run --no-project python -u -m fm_pruning.tabarena_cv run-global --synthetic \
      --size "$size" --output-root "results/tabarena_global_${size}_$host" --phase evaluate || break
  done
fi
```

### Synthetic calibration

Add `--synthetic` to include Global ShortGPT Synthetic, Global LoRP Synthetic, and Global Gromov Synthetic in the same comparison. They share 32 forwards on classification tables from NVIDIA's Kumo prior. Each table has 128 query rows and a context of 128, 256, or 512 rows. The sampler uses the official ExtraTrees filter to reject unlearnable and trivial draws within the pilot's chosen shapes. All methods share the held-out evaluation datasets.

- **Global LoRP Synthetic** averages pairwise cosine similarity between block inputs, with equal weight per table. It uses the reference implementation's Representation Locality Score thresholds for clustering and the paper's allocation rule. It preserves the first and last ICL blocks. [LoRP paper](https://arxiv.org/html/2605.27786v3#S4) · [Reference implementation](https://github.com/daniel-eai/LoRP-Locality-Aware-Redundancy-Pruning/blob/234b525b469a9b335a1accad83502556ae835867/lib/layer_select.py)
- **Global Gromov Synthetic** averages angular distance over all query rows and tables. For each budget, it removes the contiguous span with the smallest distance between its input and the input of the next surviving block. It keeps the final block and uses no recovery step. [Gromov et al.](https://arxiv.org/html/2403.17887#S3.SS2)

The runner saves per-table scores, pair statistics, and sampling metadata to `synthetic_calibration/`. ShortGPT stores its prefix stability measurements in `synthetic_selection.json`. LoRP and Gromov store their global scores and masks in `synthetic_redundancy_selection.json`. Extending an older run can require recapturing activations from the original synthetic seeds to obtain the pair statistics. The 32-table masks are used on the real test folds and exported in `models/`.

### GatePrune

GatePrune ranks ICL attention sublayers using the pretrained query and key projections. The Kumo adaptation extracts them from the fused QKV matrix and averages the per-head Frobenius norm of `Q.T @ K`, pairing query heads with the keys they use to attend to the context. It selects a single fixed mask per budget with zero calibration forwards. Each selected ICL block keeps its original MLP and residual connection. Its attention weights are absent from the exported checkpoint, and evaluation verifies zero calls to removed attention modules. [GatePrune paper](https://arxiv.org/html/2512.20636#S4)

Run GatePrune with the same five grouped folds and full non-test context. It times the original checkpoint alongside the attention-only candidates in its own evaluation directory. Medium and Large remove attention in 4, 6, or 8 blocks. Small uses 2, 3, or 4. In GatePrune results, `removed_attention_layers` gives the attention budget and `removed_icl_blocks` is zero.

```bash
export PYTHONPATH="$PWD/src:$PWD/structured-data-models${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-project python -u -m fm_pruning.tabarena_cv run-global --gateprune \
  --size medium --output-root "results/tabarena_global_medium_$(hostname -s)"
```

Add `--dataset 46921` for a one-dataset check, or use `--phase prepare` to select and export before running `--phase evaluate`. GatePrune exports are under `models/gateprune-<budget>/` and use the same loader as block-pruned exports.

### Table encoder pruning

The runner supports three structured cuts ranked by KL before the ICL Transformer:

- `--encoder-pruning columns` removes the column block from each selected stage and keeps its row block.
- `--encoder-pruning rows` removes the row block from each selected stage and keeps its column block.
- `--encoder-pruning pairs` removes both the column and row block from each selected stage.

All three modes keep the complete final stage, which reads out the four tokens per row. They retain the original ICL stack, projection, normalization and pretrained weights of retained modules. Calibration uses the same three reserved real datasets as Global ShortGPT. The runner measures the KL divergence of each single-stage ablation from the original predictions, gives each calibration dataset equal weight, and uses a fixed ranking to remove one or two stages. For Medium and Large this uses 18 forwards per mode, and for Small it uses 12. The two-stage mask reuses the single-ablation ranking.

```bash
export PYTHONPATH="$PWD/src:$PWD/structured-data-models${PYTHONPATH:+:$PYTHONPATH}"
for mode in columns rows pairs; do
  uv run --no-project python -u -m fm_pruning.tabarena_cv run-global \
    --size medium --encoder-pruning "$mode" --latency-rounds 5 --profile-latency \
    --output-root "results/tabarena_global_medium_$(hostname -s)" || break
done
```

Add repeated `--dataset` flags for a smaller integration run. The modes have separate evaluation directories and selection files. The fold metrics distinguish the number of removed encoder column and row blocks. The inference traces verify which original modules ran, and profiling records encoder and ICL times separately. All modes export standalone checkpoints compatible with the loader below.

Add `--encoder-budgets 3 4 5` to evaluate those three budgets and the baseline for Medium or Large. The runner derives the masks from the saved KL ranking, so extending the budget under the same output root requires zero new calibration forwards. Small supports up to three removals. Each requested set of budgets has its own evaluation directory.

#### Compare selection criteria for complete encoder blocks

Add `--encoder-ranking-comparison` to `--encoder-pruning columns`, `rows`, or `pairs` to compare four global rankings. Within each mode, the rankings remove the same type and number of blocks for a given budget. Every mode retains the final readout stage and the ICL Transformer.

| Method | Selection | Calibration forwards per size |
|---|---|---:|
| KL | Rank single-stage ablations by their divergence from the original predictions. In `pairs`, ablate both blocks together. | 18 for Medium and Large, 12 for Small |
| Weight Norm | Rank the pretrained parameters specific to the removal unit by L2 norm. For a pair, combine the column and row parameters. Shared parameters that survive the ablation are excluded. | 0 |
| ShortGPT Real | Rank removal units by mean cosine distance between matched input and output tokens on the three reserved real datasets. | 3 |
| ShortGPT Synthetic | Apply the same Block Influence criterion to 32 tables from the official Kumo prior. | 32 |

Real and synthetic Block Influence give each calibration table equal weight. `rows` compares feature and readout tokens from before and after the row block. `columns` compares feature tokens from before and after the column block. `pairs` compares feature tokens before the column block with the corresponding feature tokens after the row block. The column block receives only feature tokens. All comparisons use query rows and skip the protected final stage. Masks are computed before evaluation.

```bash
for mode in columns rows pairs; do
  uv run --no-project python -u -m fm_pruning.tabarena_cv run-global \
    --size medium --encoder-pruning "$mode" --encoder-ranking-comparison \
    --encoder-budgets 1 2 --phase all --latency-rounds 5 \
    --output-root "results/tabarena_global_medium_$(hostname -s)" || break
done
```

Use the same flag with `--phase prepare` and `--phase evaluate` to run the two phases separately, or add repeated `--dataset` flags for a smaller run. Each mode has its own `global_encoder-<mode>_rankings_*` directory. It can reuse its existing encoder KL ranking and caches the new scores by real dataset and synthetic table. Shared masks are timed once per fold.

After all encoder runs are complete, run `uv run --no-project python -m fm_pruning.recheck_encoder_latency` on the original timing host to repeat folds where any pruned configuration was slower than its paired baseline. It times the same masks and keeps the original measurements available for comparison. The repeat measures a subset selected by earlier timings and is a diagnostic for those folds.

`--encoder-pruning row-attention` applies GatePrune to attention inside the encoder's row blocks. It ranks eligible sublayers by the mean per-head Frobenius norm of the query–key coupling, using only the pretrained projections. It keeps all column blocks, row MLPs, the final readout stage, and the entire ICL Transformer. The trace records row attention and row MLP calls separately. This mode uses zero calibration forwards and exports checkpoints through the same loader.

```bash
uv run --no-project python -u -m fm_pruning.tabarena_cv run-global \
  --size medium --encoder-pruning row-attention --encoder-budgets 1 2 \
  --dataset 46921 --dataset 46941 --dataset 46927 --latency-rounds 5 --profile-latency
```

## Exported classifiers

The `models/` directory contains one standalone classifier state dictionary and manifest per method and budget. Removed blocks are absent from each state dictionary. The manifest records the original block indices, model size, parameter count, and checksums. Use the project's loader to reconstruct the compact architecture with the pinned NVIDIA source.

```python
from fm_pruning.global_pruning import load_pruned_classifier

model = load_pruned_classifier(
    "results/tabarena_global_medium_HOST/models/global-shortgpt-6",
    device="cuda",
)
```

The returned model accepts the standard Kumo Tabular classification inputs. The original classifier checkpoint is unnecessary when loading an export.

## Repeated queries with a fixed context

The pinned NVIDIA implementation can prepare a labeled context once and retain its attention cache. With a model loaded on CUDA and inputs represented as `sdm.TableTensor`, prepare the context before serving queries:

```python
import torch

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    model.fit(context, labels, num_estimators=1)
    probabilities = model.predict(query)
```

Call `predict` again for subsequent query batches that share this context. Call `fit` again whenever the context or its labels change. The model's pretrained weights remain frozen.

The separate cache benchmark compares a fresh forward with the first and later cached predictions. It uses the original Medium model and the fixed six-block Weight Norm mask on three datasets held out from global calibration:

```bash
uv run --no-project python -u -m fm_pruning.context_cache \
  --global-root "results/tabarena_global_medium_$(hostname -s)"
```

The output includes preparation time, first-call latency, repeated-query latency, the estimated number of batches required to recover the preparation cost, additional CUDA allocation, and the predictive metrics for both inference paths. The individual timings and probabilities are saved per fold.
