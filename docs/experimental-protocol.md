# Experimental protocol

## Model and data splits

The pruning benchmark uses the official Kumo Tabular Small, Medium, and Large classification checkpoints. It removes selected blocks from the ICL module list and retains the original weights, row and column encoder, projection, and prediction head.

The TabArena v0.1 catalog contains 38 classification datasets. Blood Transfusion, Credit-g, and Website Phishing are reserved for real calibration. The five largest remaining datasets by row count are excluded, leaving 30 in the common evaluation set. Feature-identical rows are assigned to the same group. A five-fold stratified group split with seed 42 defines the test folds. Every non-test row in each fold serves as labeled ICL context. This gives approximately 80% context and 20% test, depending on group sizes. Each evaluation row receives one out-of-fold test prediction per configuration.

All methods use the same folds, one estimator, and the full non-test context. The original model's feature recipe limits a single estimator to 500 columns. Global masks are frozen before any evaluation dataset is scored. Real calibration uses the inner context and validation queries of the first fold of each reserved calibration dataset.

## Selection and pruning budgets

| Method | Selection |
|---|---|
| Weight Norm | Rank blocks by the L2 norm of their original parameters. |
| WRP | Compare checkpoint weights across blocks and allocate removals using spectral clusters. |
| Global ShortGPT Real | Compute mean cosine distance between block inputs and outputs on validation queries, then average the scores across the three reserved datasets. |
| Global ShortGPT Synthetic | Compute the same scores on synthetic query rows and average the scores across 32 tables from the official Kumo prior. |
| Global LoRP Synthetic | Use the shared synthetic activations to cluster blocks by average cosine similarity and allocate removals within those clusters. |
| Global Gromov Synthetic | Use the shared synthetic activations to choose one contiguous span per budget by mean angular distance. |

Each method produces fixed masks for approximately 8.3%, 16.7%, 25%, and 50% of ICL depth. These budgets are 2, 4, 6, and 12 blocks for Medium and Large, and 1, 2, 3, and 6 for Small.

## Metrics and timing

The encoder ranking comparison uses the same grouped test folds and full context as the main benchmark. KL and ShortGPT Real select masks on the three reserved calibration datasets. ShortGPT Synthetic selects masks on 32 official-prior tables. Weight Norm reads only the checkpoint. Within each of the column, row, and paired modes, every ranking removes the same type and number of blocks for a given budget and keeps the final encoder stage and ICL. See the [encoder ranking comparison](global-pruning.md#compare-selection-criteria-for-complete-encoder-blocks) for the command.

Macro F1 on pooled out-of-fold predictions is the primary metric. The benchmark also records accuracy, ROC-AUC, log loss, KL divergence from the original probabilities, class-wise F1, removed parameters, and calibration cost. ROC-AUC averages the one-vs-rest scores for classes with both positive and negative examples. A single-class test fold has undefined ROC-AUC. The 2-percentage-point margin for macro F1 is a descriptive threshold.

Each timing round runs the original model and all distinct pruned masks in seeded randomized order, with CUDA synchronization around each call. The timed call receives the labeled context and the complete test query batch. It includes the model's preprocessing, row and column encoder, ICL computation, and prediction head. Latency is the per-fold median over five rounds by default. The optional 21-round protocol uses the same order for the first five rounds. Speedup and latency reduction compare each fold to its own baseline. Dataset summaries average the paired fold reductions.

Weight Norm and WRP use zero calibration forwards. Global ShortGPT Real uses three. Synthetic ShortGPT, LoRP, and Gromov share 32 forwards across methods. The summaries report the one-time selection costs, including synthetic table generation where applicable, and zero additional calibration per evaluation fold. For faster masks the amortization estimate divides the one-time selection cost by the time saved per test batch, rounded up. The synthetic costs include shared work and should be counted once when the methods run together.

Per-mask traces verify that removed blocks make zero block, attention, and MLP calls. The experiment also checks the actual parameter count after changing the module list and the weight version counters after evaluation.

## Latency profiling

The optional profiler runs three additional paired rounds per fold. It records the complete instrumented forward and stage spans using CUDA events on the current stream. The encoder, projection, ICL module, and classifier head are measured separately. The head is nested inside ICL, and the output also includes ICL time excluding the head. The time outside the classifier combines preprocessing, output handling, and other wrapper work. CUDA event spans can include idle gaps while the host submits operations and should be interpreted alongside the synchronized wall time. The primary latency benchmark uses its own forwards without profiling hooks.

The profiler records the input feature count, the feature count after the model's recipe, and the context and query sizes. It also saves CUDA allocator peaks for allocated and reserved memory and the incremental allocated peak above the pre-forward level. Reserved memory can include allocations retained by the caching allocator from previous forwards. Measurements are saved per unique mask and round, then joined to method and depth in the fold summaries.

For a breakdown of the original model on saved folds, run `fm_pruning.profile_stages`. It records the context, query, and output recipe stages, separates cell embedding from column and row blocks, and splits ICL into attention, MLP, and head timing. CUDA timings are stream spans. Child stages are included in their parent stage. The output also records a synchronized forward without instrumentation. The optional CPU path uses float32 and provides a separate diagnostic.

```bash
uv run --no-project python -m fm_pruning.profile_stages \
  --run results/tabarena_global_medium_HOST/global_synthetic_2_4_6_12-expanded-30-full-development-latency-5 \
  --dataset diabetes --dataset splice --dataset Bioresponse \
  --output results/analysis/kumo_latency/cuda_full_fold
```

Use `--context-rows` and `--query-rows` to profile fixed-size subsets of a saved fold. This command measures latency separately from the predictive benchmark.
