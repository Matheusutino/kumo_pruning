# Training-free depth pruning for Kumo Tabular

This project evaluates global structural ICL block pruning on NVIDIA Kumo Tabular Small, Medium, and Large. It compares the original checkpoint with Weight Norm, WRP, Global ShortGPT Real, and three synthetic-calibration methods based on ShortGPT, LoRP, and Gromov et al. Three TabArena classification datasets are reserved for real calibration and the five largest by row count are set aside. The 30 remaining datasets form the common evaluation set. Macro F1 on pooled out-of-fold predictions is the primary metric. The pretrained weights stay frozen.

## Setup

The benchmark uses Python 3.12, `uv`, an NVIDIA GPU, and the pinned PyTorch 2.9.0 CUDA 12.8 build. Run these commands from the repository root when setting up a new workspace.

`structured-data-models` is NVIDIA's upstream implementation of Kumo Tabular. Python imports it as `sdm`. This project loads the official classifier from that checkout and applies pruning in the experiment code under `src/fm_pruning/`.

```bash
git clone https://github.com/NVIDIA/structured-data-models.git
git -C structured-data-models checkout --detach e002de699dfa986b39a1fd940e55629a2ad5eb3f
uv venv --python 3.12
uv pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match
```

Set the import path in each shell. The benchmark stores checkpoints, downloads, and results in the workspace root.

```bash
export PYTHONPATH="$PWD/src:$PWD/structured-data-models${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-project python -m fm_pruning.fetch_inputs --size medium
```

Use `--size small` or `--size large` to fetch another [official classification checkpoint](https://huggingface.co/nvidia/Kumo-Tabular/tree/3c3e10bbdb590ace29e7026847f92db3c603096d). Each download is checked against the SHA-256 of the pinned release.

## Run the benchmark

Use `run-global` with `--synthetic` to compare all six methods on the 30 evaluation datasets. Medium and Large remove 2, 4, 6, or 12 ICL blocks. Small removes 1, 2, 3, or 6 to match the same depth fractions. See [global pruning and model exports](docs/global-pruning.md) for the calibration partition and loading example.

```bash
size=large
run_root="results/tabarena_global_${size}_$(hostname -s)"
mkdir -p "$run_root"
log="$run_root/run-$(date +%Y%m%d-%H%M%S).log"

nohup uv run --no-project python -u -m fm_pruning.tabarena_cv run-global --synthetic \
  --size "$size" --output-root "$run_root" > "$log" 2>&1 < /dev/null &
echo "PID $! | Log $log"
tail -f "$log"
```

Add `--dataset 46921` for a single-dataset run or repeat the flag to select multiple evaluation datasets. The default timing protocol uses five paired rounds per fold. Use `--latency-rounds 21` for more repeated measurements or `--latency-rounds 1` for smoke testing.

To resume, reuse the output root and timing settings. Evaluation uses every non-test row as labeled ICL context. The runner stores these results in directories containing `-full-development-` and reuses existing global masks and checkpoint exports. Predictions and timings can be reused across round counts when the full-context manifests match apart from the round count.

Add `--profile-latency` to record stage timings and peak CUDA memory. On resume, the runner also profiles completed folds that lack these measurements, using their saved masks.

For the table encoder, use `--encoder-ranking-comparison` with `--encoder-pruning columns`, `rows`, or `pairs` to compare KL, Weight Norm, ShortGPT Real, and ShortGPT Synthetic. See the [encoder comparison commands](docs/global-pruning.md#compare-selection-criteria-for-complete-encoder-blocks).

## Run on Kaggle GPUs

The Kaggle launcher submits a private notebook using the official CLI. It checks out a GitHub commit, installs the pinned Python 3.12 and CUDA dependencies with `uv`, fetches the official checkpoint and calls the existing runner. Kaggle's T4 allocation may expose two GPUs. The experiment uses one GPU to keep the single-device protocol. Availability and free GPU quota depend on your Kaggle account.

### Credentials

Install the CLI locally and sign in. Check that your account can enable GPU and Internet access in Kaggle Notebooks.

```bash
uv tool install --python 3.12 --with six kaggle
kaggle --version
kaggle auth login
```

If the shell cannot find `kaggle` after installation, run `uv tool update-shell` and open a new shell. The CLI also accepts the `KAGGLE_API_TOKEN` environment variable or the token file `~/.kaggle/access_token`. The launcher requires no `.env` file. Keep Kaggle credentials on the local machine. A public GitHub checkout requires no GitHub credentials in the notebook.

For a private GitHub repository, create a fine-grained GitHub token scoped to that repository with read-only **Contents** permission. Add it as `GITHUB_TOKEN` in **Add-ons → Secrets** in the Kaggle editor and grant the destination notebook access. To create that notebook before spending quota, submit the command below once with `--github-secret GITHUB_TOKEN --no-run` before the argument separator `--`. After attaching the secret in the editor, submit the same command without `--no-run`. Repeat the notebook permission step for each new destination notebook. The submitted notebook contains only the Kaggle Secret label.

### Submit, monitor, and download

Run these commands from the checkout root. Use a commit that contains this integration and is already pushed to GitHub. Arguments after `--` go to the selected experiment, which defaults to `fm_pruning.tabarena_cv`.

```bash
kpr() { uv run --no-project python src/fm_pruning/kaggle_run.py "$@"; }
repo=https://github.com/Matheusutino/kumo_pruning.git
commit=$(git rev-parse HEAD)
owner=your-kaggle-username
job="$owner/fm-pruning-medium-01"

kpr submit "$job" --repo "$repo" --commit "$commit" \
  -- run-global --size medium --encoder-pruning rows --encoder-ranking-comparison \
  --encoder-budgets 1 2 --output-root results/kaggle-medium --dataset 46921

kpr status "$job"
kpr download "$job" --output results/kaggle-downloads/medium-01
```

Add `--github-secret GITHUB_TOKEN` before `--` for a private checkout. Use `--dry-run` to inspect the submission locally without contacting Kaggle. Use the runner's usual arguments to choose sizes, pruning modes, datasets, phases, and timing rounds. The launcher also accepts `--module profile_stages`, `--module context_cache`, or `--module analysis`. Use checkout-relative paths under `results/` for outputs and for saved inputs consumed by those modules. Use `--accelerator NvidiaL4` if your account offers that GPU.

Once Kaggle publishes the output, the download contains `run.log`, `run-status.json`, and a `fm-pruning-*.tar.gz` snapshot when the experiment wrote results. The archive preserves the original paths under `results/`, including masks, per-fold metrics, predictions, timings, and exported pruned checkpoints. The official base checkpoint and input data are fetched as needed in each session. Status and download also accept `owner/slug/version`. Use a fresh local directory for each download. To inspect a snapshot locally:

```bash
download=results/kaggle-downloads/medium-01
mkdir -p "$download/extracted"
tar -xzf "$download/fm-pruning-${owner}--fm-pruning-medium-01.tar.gz" -C "$download/extracted"
```

`kpr status` reports the state of the Kaggle notebook. Check `run-status.json` for the experiment's own state and exit code. A notebook can finish successfully on Kaggle after a child process fails or reaches its work deadline, which lets Kaggle publish the partial results and log. `kpr download` returns a nonzero exit code for these experiments after retrieving the available files.

### Resume and manage session limits

Use a new notebook slug and point `--resume-from` at the notebook that published the snapshot. Keep that source notebook unchanged so Kaggle mounts the intended published output. Use the same commit, accelerator, output root, and experiment settings. You may change the evaluation dataset subset to process the next batch. `run-global` reuses compatible masks, exports, predictions, and timings through its existing cache. If a separate preparation job completed, use `--phase evaluate` to evaluate its masks. If the preparation was interrupted, keep `--phase all` or `--phase prepare` to complete it.

```bash
kpr submit "$owner/fm-pruning-medium-02" --repo "$repo" --commit "$commit" \
  --resume-from "$job" \
  -- run-global --size medium --encoder-pruning rows --encoder-ranking-comparison \
  --encoder-budgets 1 2 --output-root results/kaggle-medium --dataset 46921
```

The default session limit is 12 hours and the worker stops experiment subprocesses after 10 hours, including setup, to leave time to publish the snapshot. For shorter runs, set `--timeout` and `--work-seconds` in seconds, for example `--timeout 7200 --work-seconds 5400`. On a forced stop, platform failure or exhausted quota, recovery is limited to output Kaggle already published. Use separate notebooks for long preparation and for batches of datasets, especially for Large. Keep each notebook below Kaggle's 20 GB output limit. A job that runs out of GPU memory with the existing context size will record the error in its log. Select smaller datasets or a smaller official model for a separate run.

Kaggle timing caches use the GPU model and driver as the timing host because the notebook hostname changes between sessions. The actual hostname, GPU and driver are recorded in `run-status.json`. Resume on compatible hardware and compare timings within paired folds.

- [Official Kaggle CLI installation and authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)
- [Official notebook CLI and Kaggle Secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
- [Kaggle notebook resources and output limits](https://www.kaggle.com/docs/notebooks)

## Outputs

The output root contains `particao_global.csv` with the role of every dataset. Each run has a manifest, per-fold masks and timing records, class-wise F1, and out-of-fold probabilities. At the run level, `cobertura.csv` tracks completed datasets, `comparacao_por_fold.csv` contains fold metrics, and `resumo_oof.csv` contains the pooled metrics by dataset and configuration.

Profiling adds `perfil_latencia_por_fold.csv` to the run directory and the raw samples to each fold under `latency_profile/`.

Regenerate the analysis from the saved results at any point during or after evaluation:

```bash
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" uv run --no-project python -m fm_pruning.analysis
```

The script writes the coverage, tables, figures, and report to `results/analysis/`. It uses completed datasets and also reports matched comparisons once multiple model sizes have results. If results from multiple hosts are present, select one with `--host`.
Add `--gateprune` to analyze the attention-removal benchmark. Its report, tables, and figures are written to `results/analysis/gateprune/`.

- [Kumo Tabular and installation](docs/kumo-tabular.md)
- [Experimental protocol and metric definitions](docs/experimental-protocol.md)
- [Implementation and artifact layout](docs/implementation.md)
