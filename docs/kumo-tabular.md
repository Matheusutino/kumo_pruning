# Kumo Tabular and installation

Kumo Tabular is NVIDIA's tabular foundation model for in-context classification and regression. For classification, a prediction call takes a labeled context table and an unlabeled query table. A row and column encoder builds row representations. The ICL Transformer then uses the labeled context to make predictions for the query rows. This experiment loads the official classifier weights and removes selected ICL blocks with the weights frozen.

| Variant | ICL blocks | ICL hidden width | Local classification checkpoint |
|---|---:|---:|---|
| Small | 12 | 512 | `checkpoints/small-classifier.pt` |
| Medium | 24 | 512 | `checkpoints/medium-classifier.pt` |
| Large | 24 | 1,024 | `checkpoints/large-classifier.pt` |

The upstream implementation is [NVIDIA structured-data-models](https://github.com/NVIDIA/structured-data-models/tree/e002de699dfa986b39a1fd940e55629a2ad5eb3f/sdm/models/kumo/tabular). It is imported as `sdm`. The [official checkpoint release](https://huggingface.co/nvidia/Kumo-Tabular/tree/3c3e10bbdb590ace29e7026847f92db3c603096d) provides the weights separately.

## Install on a new machine

The experiment uses Linux, Python 3.12, `uv`, and an NVIDIA GPU with a driver compatible with PyTorch's CUDA 12.8 build. From the experiment repository root, clone the upstream source and create the environment.

```bash
git clone https://github.com/NVIDIA/structured-data-models.git
git -C structured-data-models checkout --detach e002de699dfa986b39a1fd940e55629a2ad5eb3f
uv venv --python 3.12
uv pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match
```

Set the source paths in each shell and download the model you plan to use. The downloader verifies the pinned release hash and reuses verified checkpoint files.

```bash
export PYTHONPATH="$PWD/src:$PWD/structured-data-models${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-project python -m fm_pruning.fetch_inputs --size medium
uv run --no-project python -c 'import sdm, torch; assert torch.__version__ == "2.9.0+cu128"; assert torch.cuda.is_available(); print(sdm.__file__, torch.cuda.get_device_name())'
```

The `--size` flag accepts `small`, `medium`, and `large`. Repeat the flag to download several checkpoints in one invocation. A capacity check runs the unpruned model on the first test fold with the full non-test context.

```bash
uv run --no-project python -m fm_pruning.tabarena_cv capacity \
  --size medium --dataset 46913 --output-root results/capacity-check
```

See the [README](../README.md) for benchmark commands and the [experimental protocol](experimental-protocol.md) for the data splits and timing definitions.
