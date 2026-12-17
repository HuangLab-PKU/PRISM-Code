**English** · [简体中文](installation.zh-CN.md)   |   [Documentation](README.md)

# Installation

## 1. Install the package

Use Python 3.10 or newer. Create a dedicated environment before installing from the checkout.

```bash
git clone https://github.com/HuangLab-PKU/PRISM-Code
cd PRISM-Code
mamba create -n prism python=3.11 pip
mamba activate prism
python -m pip install -e .
python -c "import prism; print(prism.__file__)"
python -m prism.pipeline --help
```

Check that the printed path points to this checkout, especially when multiple editable copies exist. The baseline supports raw table import and GMM calling. Try the [synthetic example](quick-start.md) before downloading images.

## 2. Spot-detection backend (Spotiflow)

The default `detection_method: spotiflow` in `configs/readout.yaml` needs **Spotiflow**, which ships as an optional extra:

```bash
pip install -e ".[spotiflow]"
```

Set `device: cuda` for GPU detection. An empty device setting allows automatic selection. Without a GPU (or if you skip the install), set `detection_method: gaussian_tophat` (or `tophat`) in `configs/readout.yaml` to use the traditional detectors — no extra install or GPU needed.

## 3. Optional extras

| Extra | Purpose | Install |
|---|---|---|
| `spotiflow` | Default deep-learning spot detector (needs a CUDA GPU) | `pip install -e ".[spotiflow]"` |
| `mosaic` | Read stitched `mosaic.ome.tif` / `mosaic.ome.zarr` (current stitching output); not needed for per-channel TIFFs | `pip install -e ".[mosaic]"` |
| `cellpose` | PyTorch-based cell segmentation | `pip install -e ".[cellpose]"` |
| `postcode` | **Experimental** Bayesian decoding (pyro + PyTorch) | `pip install -e ".[postcode]"` + vendored PoSTcode (below) |
| `stardist-tf` | StarDist 2D/3D segmentation (TensorFlow 2.10) | separate environment (below) |
| `test` | pytest | `pip install -e ".[test]"` |

### PoSTcode (experimental, HuangLab fork)

The `postcode` extra installs the framework dependencies. Obtain the matching HuangLab PoSTcode fork separately. From PRISM-Code, replace the example path with the directory containing its package metadata.

```bash
python -m pip install -e ".[postcode]"
python -m pip install -e /path/to/SPRINTseq/experiments/src/postcode
python -c "import postcode; print(postcode.__file__)"
```

PoSTcode is an **opt-in, experimental** alternative to the default GMM methods. (`pip install postcode` would install an unrelated package — use the vendored tree.)

### StarDist environment (TensorFlow 2.10)

The `stardist-tf` extra pins TensorFlow 2.10.1. Keep its NumPy version below 2. Build StarDist in a **separate** environment:

```bash
mamba create -n prism-stardist python=3.10
mamba activate prism-stardist
python -m pip install "numpy<2" -e ".[stardist-tf]"
python -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"
```

On Windows, TF 2.10 is the last version with native GPU support; GPU StarDist needs matching **CUDA 11.2 / cuDNN 8.1**. Other environments fall back to CPU StarDist (much slower).

To segment a run whose stitched output is `mosaic.ome.tif` / `mosaic.ome.zarr`, install the `mosaic` extra in this environment too (`pip install -e ".[stardist-tf,mosaic]"`); on Python 3.10 it resolves to zarr 2.x, which reads both layouts.

## 4. Upstream image processing (`spatial_img_core`)

PRISM starts from stitched images. If you need the raw-image → stitched-image steps (focal stacking, illumination correction, registration, stitching, AIRLOCALIZE), install the companion `spatial_img_core` package in the same environment. It is **not yet public** — request access from the authors at **huanglab111@gmail.com**. Its MATLAB-backed stitching / focal-stack backends are optional and require the `matlabengine` wheel only if you use them.

## 5. Everyday use

Prepare a [run configuration](run-pipeline.md) before calling the driver. For segmentation, supply the parent of the processed run directory and the matching run ID.

```bash
python -m prism.pipeline --config run.yaml
python scripts/segment_dapi.py EXAMPLE --base-dir /path/to/processed
```

For development, install `python -m pip install -e ".[test,mosaic]"` and run `python -m pytest -q -rs` from the repository root.

## Troubleshooting

### `ModuleNotFoundError: No module named 'prism'`
- Confirm the correct environment is active.
- Confirm `pip install -e .` succeeded: `pip show prism` should point at your clone.

### `Spotiflow is not installed`
- Run `pip install spotiflow`, or switch `detection_method` to `gaussian_tophat` / `tophat` in `configs/readout.yaml`.

### `import postcode` fails
- PoSTcode must be installed editable from the SPRINTseq vendored tree (see above).

### StarDist can't find a GPU on Windows
- Only an environment with TF 2.10 + matching CUDA 11.2 / cuDNN 8.1 has GPU StarDist; other environments run CPU-only.

### Windows GMM initialization fails with `GetModuleFileNameEx`

Check `python -c "import threadpoolctl as t; print(t.__version__, t.__file__)"`.
If a user installation shadows the environment, try `python -s -m prism.pipeline --config run.yaml`.
The `-s` flag excludes user-site packages for this invocation. Install the package
and dependencies inside the active environment first. The Windows regression
suite has passed with threadpoolctl 3.8.0 in the environment.

### Do I reinstall after editing code?
- No. `pip install -e .` is an editable install; edits under `prism/` take effect immediately. Re-run it only after changing `pyproject.toml` dependencies, scripts, or package configuration.

## Uninstall

```bash
pip uninstall prism
```
