# *ProtiCelli*

**ProtiCelli establishes a foundation for spatial virtual cell modeling** — it generates virtual microscopy images of nearly proteome-wide human protein staining patterns in single cells from input images containing three cellular landmark channels: nucleus, endoplasmic reticulum (ER), and microtubules.

## Introducing *ProtiCelli* Interactive Gallery

We are releasing ***ProtiCelli* Interactive Gallery**, a local, browser-based
viewer and simulation workspace for exploring predicted protein staining in
cells. Prepare a reference cell, select a protein, generate staining patterns,
and compare predictions in one persistent workspace—without writing inference
code.

<p align="center">
  <img src="assets/GUI.png" height="300px" />
</p>

**[Launch the Gallery](#launch-the-gallery)** ·
**[Download the illustrated handbook](docs/proticelli_interactive_interface_handbook.pdf)** ·
**[Python API](#installation)**

- **Prepare your images:** import TIFF/OME-TIFF, PNG, JPEG and other common
  formats; map MT, nucleus and ER channels; drag a 512 × 512 crop window;
  optionally remove the background, apply ProtiCelli normalization and
  resample, in the order of the Python pipeline.
- **Simulate protein staining:** choose a target protein and an optional
  cell-line condition. The defaults are unconditional cell line, one ensemble
  member, and float32 compute; sampling details are configurable.
- **Explore the image:** blend visible channels, pan and zoom, and adjust each
  channel with ImageJ-style brightness/contrast, histograms, min/max windows,
  and custom colors. Display adjustments leave the raw prediction unchanged.
- **Build a gallery, not a single output:** predictions accumulate within a
  run. Compare selected predictions with synchronized pan/zoom, inspect
  ensemble alternatives, and rename, duplicate or delete run workspaces.
- **Take results with you:** export float32 TIFF predictions with JSON
  metadata, or save a PNG of the displayed composite.
- **Run locally:** Windows, macOS and Linux launchers set up the environment
  and download missing model assets. Inputs and results are stored locally by
  default; checkpoint and dependency downloads require an internet connection.

This is a **local research release**, not a hosted multi-user service.
Predictions are generated images, not experimentally measured protein
staining. Ensemble reliability measures agreement between generated samples;
it is not a calibrated probability of biological correctness or a pixelwise
confidence map. The **Analysis** tab is reserved for a future release.

### Background

Check out our preprint on bioRxiv: [Generative machine learning unlocks the first proteome-wide image of human cells](https://www.biorxiv.org/content/10.64898/2026.03.31.715748v2).

<p align="center">
  <img src="proticelli_web/static/proticelli-logo.png" width="220" alt="ProtiCelli Interactive Gallery emblem" />
  &nbsp;&nbsp;
  <img src="assets/all_cell_lines_protein_tour.gif" height="300px" />
</p>

## Launch the Gallery

Download this branch using **Code → Download ZIP**, then extract it into a
writable folder. Do not run the launcher from inside the ZIP. Alternatively:

```bash
git clone https://github.com/CellProfiling/ProtiCelli.git
cd ProtiCelli
```

Launch from the extracted repository folder:

| Operating system | Launcher |
| --- | --- |
| Windows | Double-click `proticelli-local.bat`. |
| macOS | Double-click `proticelli-macos.command`, or run `sh proticelli-local.sh` in Terminal. |
| Linux | Run `sh proticelli-local.sh` in a terminal. |

If macOS requires confirmation, right-click the `.command` file and choose
**Open**. If it is not executable, run `chmod +x proticelli-macos.command` in
the repository folder. Use a current browser and keep the launcher terminal
open while using the Gallery. Once the server starts, the interface opens at
<http://127.0.0.1:8000>; open that address manually if the browser does not open.

### First launch and automatic downloads

The first launch creates an isolated `.venv`, installs the package, downloads
and validates the model checkpoint and VAE, starts the local server, and opens
the interface. Keep the launcher window open while the two model archives are
downloaded. Later launches reuse the same environment and assets. Interrupted
or incomplete downloads are retried safely. Downloads first use Python with a
bundled CA certificate set and automatically fall back to the operating
system's secure `curl` or `wget` client when needed. These download attempts
are automatic, and TLS verification is never disabled. On Debian/Ubuntu,
install `python3-venv` first if Python cannot create the private environment.

The macOS/Linux launcher searches versioned Python commands and common
`python3`/`python` commands rather than accepting the first interpreter on
`PATH`. If no usable Python is found, it attempts to create ProtiCelli's
private environment with Conda Python 3.12, then tries `uv` if available.
It does not upgrade packages in the active Conda base environment. If these
methods are unavailable or fail, install Python and rerun the launcher.
Windows requires Python 3.10 through 3.13 with `py` or `python` available on PATH.

On an institutionally managed network where both secure routes reject a local
certificate authority, set `PROTICELLI_CA_BUNDLE` to the institution-provided
PEM bundle before launching. This is the supported fallback; do not use
insecure certificate-bypass flags.

Institutional mirrors can be supplied with `PROTICELLI_CHECKPOINT_URL` and
`PROTICELLI_VAE_URL`. `PROTICELLI_SKIP_ASSET_DOWNLOAD=1` skips the download
check; it does not force demo mode if weights already exist. To explicitly
use synthetic outputs for UI development, select `--mode demo` below.

### Manual launch and demo mode

Inside your own activated Python environment, install the browser extra and
download the model assets once:

```bash
python -m pip install -e ".[web]"
python -m proticelli.utils.download
python -m proticelli_web --mode real
```

Open <http://127.0.0.1:8000>. In the default `--mode auto`, the server uses the
real ProtiCelli engine when either `proticelli/checkpoint/unet` or
`proticelli/checkpoint/unet_ema`, together with `proticelli/vae`,
are present. Without those assets, auto mode enters an explicitly labeled
**demo renderer** for UI development. `--mode real` instead refuses to start
without the assets. The one-click launchers download missing assets
automatically; manual installations can run
`python -m proticelli.utils.download` once.

Engine selection and run storage are configurable:

```bash
# Refuse to start unless real checkpoint assets are present
proticelli-web --mode real --host 127.0.0.1 --port 8000

# UI development without model weights
PROTICELLI_WEB_DATA_DIR=./proticelli_web_data proticelli-web --mode demo

# Keep the browser from opening automatically
proticelli-web --no-browser
```

Keep the server bound to `127.0.0.1` for local use. This release does not
provide authentication or public-server access controls.

### GPU selection and sampling precision

For real local inference, device selection defaults to `auto`: CUDA or Linux
ROCm first, Apple Metal (MPS) second, and CPU otherwise. Compute defaults to
FP32. The loaded model remains resident, and CUDA/ROCm can batch up to four
ensemble trajectories per denoising pass; MPS and CPU default to one. The
header reports the selected accelerator, device, dtype, and trajectory batch
size. Click it or run `proticelli-web --diagnose` for cross-platform details.

Apple Silicon uses PyTorch MPS automatically when available. The launcher sets
`PYTORCH_ENABLE_MPS_FALLBACK=1`, allowing unsupported Metal operators to fall
back to CPU instead of terminating the run. MPS stays on FP32 in the Gallery.

If `nvidia-smi` works but the Gallery reports **CPU-only PyTorch**, use
`proticelli-enable-nvidia.bat` on Windows or
`./proticelli-enable-nvidia.sh` on Linux. The helper installs the CUDA 12.6
PyTorch wheel in the Gallery's `.venv` and verifies the device. For another
CUDA version—or Linux ROCm—use the current command from the
[official PyTorch installer](https://pytorch.org/get-started/locally/) in the
same environment. Runtime selection can still be overridden:

```powershell
# Windows PowerShell examples
$env:PROTICELLI_WEB_DEVICE = "cuda"
$env:PROTICELLI_WEB_DTYPE = "float32"
$env:PROTICELLI_WEB_GPU_BATCH = "2"  # lower if VRAM is limited; raise to 4–8 if it fits
proticelli-web
```

```bash
# macOS/Linux examples
export PROTICELLI_WEB_DEVICE=auto  # or mps, cuda, cuda:0, cpu
export PROTICELLI_WEB_DTYPE=float32
export PROTICELLI_WEB_GPU_BATCH=2
./proticelli-local.sh
```

The same FP32/FP16 choice is available under **Sampling details** for each run.
Changing precision after the model has loaded causes a one-time checkpoint
reload; the chosen compute dtype is stored in the job and export manifest.

### Your first prediction

1. Load the bundled example, or upload an image and map its MT, nucleus and ER
   planes. Choose the crop; review pixel size and optional normalization.
2. Select a protein. Leave cell line **Unconditional** unless a specific
   condition is required. Start with **Ensemble size = 1** and **float32**.
3. Generate, then inspect the result with channel colors and display controls.
4. Generate another protein in the same run. Select prediction cards to compare
   them without losing the earlier results.
5. Export raw TIFF + JSON or save the displayed PNG. Create a **New run** when
   you need a different reference cell.

For the illustrated walkthrough, see **[the Gallery handbook](docs/UI_readme.docx)**.
The setup and update notes in this README cover launcher changes made after
the handbook screenshots were prepared.

Cancel requests are cooperative: queued work stops immediately and active work
stops after the current denoising step returns from the accelerator. The first real run
still includes one-time checkpoint loading and accelerator warm-up; later runs
reuse the resident model.

### Runs, comparison and image handling

The browser opens into a persistent **Run**. A run is a workspace containing one
reference-cell context and every protein prediction created from it. Cell line
is selected separately for each prediction and defaults to **Unconditional**;
one run can therefore contain predictions from several cell-line conditions.
The reference locks after the first prediction so spatial comparisons remain
valid. Runs can be renamed or duplicated at any time. **Delete** permanently
removes a run and its prediction artifacts while retaining the shared reference
input; active inference must be cancelled and fully stopped first. Choose
**New run** or **Duplicate** when you want a different reference context.
Runs, prepared input records, job state, raw samples, and manifests survive local
server restarts in `proticelli_web_data` (or `PROTICELLI_WEB_DATA_DIR`).

The current checkpoint requires a 512 × 512 model input. The gallery can
inspect one multichannel image or several single-channel files in TIFF/OME-TIFF,
PNG, JPEG/JFIF, BMP, WebP, or static GIF format. Grayscale images contribute one
selectable plane; RGB/RGBA images are exposed as named component planes so
microtubules, nucleus, and ER are still mapped explicitly. TIFF or PNG is
recommended when quantitative intensities matter because JPEG is lossy.
Animated or multi-frame non-TIFF images are rejected; use TIFF for image stacks.
After mapping, a composite field-of-view preview provides a draggable, fixed
512 × 512 checkpoint window. The window can extend past large, native-size, or
smaller source images; out-of-bounds regions are padded (with 0, or with -1
once normalized). The window starts centered as `center_crop_or_pad` centers
an image. Optional pixel-size resampling uses the package's
`ResolutionResampler`, which leaves pixel sizes within 0.001 µm/px of
0.1067 µm/px unchanged. Whether the image was resampled, the crop coordinates
and the per-edge padding are recorded in the input and export manifests.
After choosing the crop, **Remove background from cropped image** optionally
applies the package's
[`BackgroundRemover`](#backgroundremover--remove-the-background), and
**Normalize cropped image with ProtiCelli** the package's `ImageNormalizer`,
in that order and as in the Python pipeline: on the source pixels the
512 × 512 window draws on, at the image's own pixel size, before resampling
and padding. When the whole image lies inside the window these are all its
pixels, and with the window centered the prepared input equals the Python
pipeline's. On a larger field they are the window's area plus a margin of a
few pixels that resampling can read (`source_region` in the input manifest).
The padding stays out of both steps, so it neither enters the background
estimate nor sizes its blocks, and does not shift the normalization gains.
The remover's settings and, per channel, the median of the background surface
subtracted, the chosen background shape, the first estimate's level and noise
width, and any final-check adjustment are recorded in the input and export
manifests. Normalization runs on a temporary
`[microtubules, protein=0, nucleus, ER]` stack, then retains the three
reference channels. Bit depth can be auto-detected or fixed to 8/16-bit. The
normalizer parameters, effective bit depth, four channel gains, and output
range are recorded in the input and export manifests. This scientific
preprocessing changes the model input and is separate from display-only LUTs.
Without normalization, the mapped planes must be all uint8, all uint16 or all
floating point. Count planes are then read at inference as raw counts of their
bit depth, including after resampling or background removal
(`source_bit_depth` in the input manifest; the export manifest's
`conditioning` records the `input_range` and `bit_depth` used). Other integer
types, mixed bit depths, or counts mixed with floats need normalization with a
chosen bit depth.
The original direct 3-channel `[microtubules, nucleus, ER]`
and 4-channel `[microtubules, protein, nucleus, ER]` upload API remains
available. Viewer brightness, contrast, min/max windows, visibility, and
channel colors are display-only. Raw float32 TIFF exports are never rewritten
through the viewer LUT. Generated protein intensity is adjusted through the
same channel LUT controls rather than a separate blend slider.

The default composite follows a conventional microscopy palette:
microtubules red, ER yellow, nucleus blue, and generated protein green. Every
channel color can be changed from **Display controls** and saved with its LUT.
Ensemble size defaults to 1 and accepts any integer through 50. A single
trajectory does not produce an ensemble-agreement score; choose 2 or more when
reliability is needed. Large ensembles take proportionally longer and consume
more disk space.

New predictions accumulate in the **Gallery** instead of replacing earlier
predictions. Select any two or more completed prediction cards to open the
inline comparison; all comparison canvases share one pan/zoom transform so
cellular structures stay spatially aligned. The **Analysis** tab is intentionally
reserved until its scientific workflows and metrics are defined.

### Updating an existing installation

Stop the server before updating. Back up `proticelli_web_data`, then copy the
new source files **into** the existing repository folder and replace matching
files. Keep `.venv`, `proticelli/checkpoint`, `proticelli/vae` and
`proticelli_web_data`. Do not replace the entire folder with an extracted ZIP
folder, or copy another computer's virtual environment.

For source-only updates, rerun the usual launcher. It reuses the environment
and complete model assets. The launcher does **not** automatically refresh
dependencies in an existing environment. If `pyproject.toml` dependencies have
changed, run the relevant command once from the repository folder:

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
```

```bash
# macOS / Linux
.venv/bin/python -m pip install -e ".[web]"
```

There is no need to download complete checkpoints again for a source-only
update. Refresh the browser after restarting to load the updated interface.

### Troubleshooting and validation status

- **Checkpoint download fails:** the downloader tries Python, `curl`, then
  `wget`. If all fail, review the terminal error and institutional CA guidance
  above; do not disable certificate verification.
- **CPU-only runtime on an NVIDIA machine:** use the NVIDIA helper for the
  Gallery's environment and restart. A GPU driver alone does not mean that
  the installed PyTorch build can use it.
- **Python is too old or missing:** the macOS/Linux launcher searches alternate
  interpreters and available environment managers. A `(base)` prompt alone
  does not establish which Python version the launcher will find.
- **Inference appears slow:** the first real prediction includes model loading
  and accelerator warm-up. Start with one ensemble member; CPU inference and
  larger ensembles take longer. Cancellation waits for active computation to
  reach a cancellation check.

The release includes focused regression tests for the frontend contract,
image preparation, inference integration, run storage and checkpoint
downloads. Some tests use simulated model/runtime objects; they do not replace
real-checkpoint inference tests on Windows CUDA, macOS MPS and Linux hardware.
From the repository folder, run:

```bash
python -m unittest discover -s tests -v
```

## Installation

The canonical source is [CellProfiling/ProtiCelli](https://github.com/CellProfiling/ProtiCelli).
Package metadata and the bundled license use GPLv3. For development checks,
install `".[web,dev]"` and run `python -m unittest discover -s tests -v`.
GitHub Actions also builds a wheel and checks its installation; it does not publish packages.

### Python API and training

The Gallery is an optional interface; the original Python workflows remain
available. From the repository folder, inside your Python environment:

```bash
python -m pip install -e .
```

For training extras (TensorBoard/WandB logging):

```bash
python -m pip install -e ".[train]"
```

For programmatic access to the exact trajectories behind a reliability score,
request them explicitly (they are omitted by default to limit memory use):

```python
result = model.predict_with_reliability(
    images=[img],
    protein_names=["TOMM20"],
    num_samples=6,
    return_ensembles=True,
)
ensemble = result.ensembles[0]  # [6, H, W], same samples used for medoid + score
```

---

## Quick Start

### 1. Download checkpoints (first time only)

```python
from proticelli import Model

Model.download_checkpoints()
```

### 2. Assemble channels from separate files

If your channels are stored as individual files, use `ChannelAssembler` to build a single stack:

```python
from proticelli.data import ChannelAssembler

# Inference — no protein channel needed
stack = ChannelAssembler(has_protein=False).transform({
    "microtubules": "mt.tif",
    "nucleus":      "nucleus.tif",
    "er":           "er.tif",
})
# stack.shape → (H, W, 4), channel 1 (protein) filled with zeros

# Training — include the ground-truth protein channel
stack = ChannelAssembler(has_protein=True).transform({
    "microtubules": "mt.tif",
    "nucleus":      "nucleus.tif",
    "er":           "er.tif",
    "protein":      "protein.tif",
})
```

### 3. Normalize images

**Background first (optional).** The model was trained on crops whose background is exactly black. If the space between cells is grey or uneven (camera offset, out-of-focus haze, uneven illumination, vignetting), remove it from the raw counts before normalizing. Channels that are already black (at least 1% exact zeros) come back unchanged:

```python
from proticelli.data import BackgroundRemover

clean = BackgroundRemover().transform(stack)   # raw counts in, float32 counts out
```

Run it on the raw counts of the single-cell crop you give the model, at the crop's own pixel size before resampling (step 4), as the GUI does: removed after resampling, more background stays behind (in our tests on real crops enlarged 1.5×, a median 34% of it instead of 5%). Then normalize `clean` with `ImageNormalizer` instead of `stack`, and pad last (`center_crop_or_pad`, step 4), as the GUI does. If your crop is already zero-padded, run both on the unpadded part as its own array: counted in, the padding's exact zeros make the channels count as already black and lower the normalization percentiles, and masking it with `valid` still sizes the blocks from the whole canvas (see **Tiles** under Limits). `clean` is float32 counts, so do not pass it to prediction or training with `input_range="auto"`, which reads float values above 1 as already normalized. See [`BackgroundRemover`](#backgroundremover--remove-the-background).

The model consumes conditioning on a nominal `[-1, 1]` scale. Use `ImageNormalizer` on raw stacks,
then pass `input_range="normalized"` to prediction so an all-positive normalized
image is preserved. The four-channel order is always
`[microtubules, protein, nucleus, ER]`; the three conditioning channels are
`[microtubules, nucleus, ER]`.

```python
from proticelli.data import ImageNormalizer

norm = ImageNormalizer(bit_depth=16).transform(stack, save_path="cell_norm.tif")
# norm.shape → (H, W, 4), float32, values in [-1, 1]
# also written to cell_norm.tif
```

Each image is normalized independently — no fitting step is required. The same normalizer instance can be reused across a dataset:

```python
normalizer = ImageNormalizer(bit_depth=16)
norm_train = normalizer.transform(train_stack, save_path="train_norm.tif")
norm_test  = normalizer.transform(test_stack,  save_path="test_norm.tif")
```

All channels are scaled relative to the **nucleus** channel, so relative intensities across channels are preserved. Channels far dimmer than the nucleus receive a bounded, continuous lift so they do not reach the model as near-black; see [`ImageNormalizer`](#imagenormalizer--normalize-to--1-1) for the exact gain and how to disable it.

Pass `return_gains=True` to recover the per-channel scale factors. You need them to map predictions back onto the scale of the input, and at inference to supply a gain for the protein channel, which has no observed intensity:

```python
norm, gains = ImageNormalizer(bit_depth=16).transform(stack, return_gains=True)
# gains → float32 [4], the scale applied to each channel
```

### 4. Resample to model resolution

The model expects images at **0.1067 µm/px**. If your microscope captures at a different pixel size, use `ResolutionResampler` to rescale the normalized stack before prediction:

```python
from proticelli.data import ResolutionResampler

resampler = ResolutionResampler()
ready = resampler.transform(norm, xy_resolution=0.0707)
# ready.shape → (H', W', C), spatially rescaled to 0.1067 µm/px
```

If your images are already at 0.1067 µm/px this step is a no-op and can be skipped. The full end-to-end preprocessing pipeline reads:

```python
from proticelli.data import (BackgroundRemover, ChannelAssembler, ImageNormalizer,
                             ResolutionResampler, center_crop_or_pad)

stack = ChannelAssembler(has_protein=False).transform({
    "microtubules": "mt.tif",
    "nucleus":      "nucleus.tif",
    "er":           "er.tif",
})
clean = BackgroundRemover().transform(stack)  # optional; leaves already-black channels unchanged
norm  = ImageNormalizer(bit_depth=16).transform(clean)
resampled = ResolutionResampler().transform(norm, xy_resolution=0.0707)
ready = center_crop_or_pad(resampled)  # 512x512; normalized background is -1
```

### 5. Predict a single protein

```python
from proticelli import Model
from tifffile import imread

model = Model()

img = imread("my_cell.tiff")  # [H, W, 3] or [H, W, 4], normalized to [-1, 1]
results = model.predict(
    images=[img],
    protein_names=["TOMM20"],
    cell_line_names=["A-431"],
    input_range="normalized",
)

predicted = results[0]  # numpy [H, W] float32
```

### 6. Predict a batch

```python
results = model.predict(
    images=[img1, img2, img3],
    protein_names=["TOMM20", "ABCD7", "TPO"],
    cell_line_names=["A-431", "A-431", "U2OS"],
)

results.show_prediction()                                        # visualize in matplotlib
results.save_prediction(prefix="exp1", directory="./outputs")   # save as TIFFs
```

### 7. Predict with a reliability score

`model.predict_with_reliability(...)` is an alternative to `predict()` for when you want a confidence estimate alongside the prediction. It draws several independent samples per input and returns the ensemble medoid (not a blurry average, so sharp morphology is preserved) plus a `reliability_score` in `[0, 1]` — higher means the samples agreed with each other more, i.e. a more trustworthy prediction.

```python
results = model.predict_with_reliability(
    images=[img1, img2],
    protein_names=["TOMM20", "ABCD7"],
    cell_line_names=["A-431", "A-431"],
    num_samples=10,
)

print(results.summary)
# - TOMM20 in A-431: shape (512, 512), intensity range [0.025, 0.928], reliability=0.858
# - ABCD7 in A-431: shape (512, 512), intensity range [0.031, 0.884], reliability=0.712

results.reliability_scores  # list[float], one per image
```

It costs `num_samples` times as many denoising passes as `predict()`, so use it selectively (e.g. to flag low-confidence predictions for review) rather than as the default path.

### 8. Fine-tune on new data

```python
import os

model = Model()
model.fit(
    image_dir="./data/train",
    image_files=os.listdir("./data/train"),
    protein_names=["CDT1", "CD8", "CTNNB1"],
    cell_line_names=["U2OS", "U2OS", "A-431"],
    output_dir="./finetuned",
    num_epochs=50,
)
```

Load the fine-tuned model in a new session:

```python
model = Model(checkpoint_dir="./finetuned")
```

---

## API Reference

### `Model.download_checkpoints(...)` — Download Weights

Downloads and extracts pre-trained model weights. Only needed once.

```python
Model.download_checkpoints(
    dest_dir=None,          # Default: proticelli/ package directory
    checkpoint_url="...",   # Default: Stanford ELL vault URL
    vae_url="...",          # Default: Stanford ELL vault URL
)
```

---

### `Model(...)` — Constructor

```python
model = Model(
    checkpoint_dir=None,    # str or Path. Default: proticelli/checkpoint/
    vae_dir=None,           # str or Path. Default: proticelli/vae/
    device=None,            # str. Default: CUDA/ROCm, then MPS, then CPU
    dtype="float32",        # str. One of "float32", "float16", "bfloat16"
    protein_map=None,       # str, Path, or dict. Default: proticelli/data/antibody_map.pkl
    cellline_map=None,      # str, Path, or dict. Default: proticelli/data/cell_line_map.pkl
)
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `checkpoint_dir` | `str`, `Path`, or `None` | `proticelli/checkpoint/` | Path to the DiT model checkpoint directory. |
| `vae_dir` | `str`, `Path`, or `None` | `proticelli/vae/` | Path to the VAE checkpoint directory. |
| `device` | `str` or `None` | auto-detected | Uses CUDA/ROCm when available, then Apple MPS, then CPU. |
| `dtype` | `str` | `"float32"` | Weight precision. Use `"float16"` or `"bfloat16"` to reduce memory. |
| `protein_map` | `str`, `Path`, `dict`, or `None` | `antibody_map.pkl` | Protein-to-label-index mapping. |
| `cellline_map` | `str`, `Path`, `dict`, or `None` | `cell_line_map.pkl` | Cell-line-to-label-index mapping. |

Models are lazy-loaded — weights are only loaded into GPU memory on the first call to `predict()` or `fit()`.

#### Utility Properties

```python
model.available_proteins    # list[str] — all protein names the model can predict
model.available_cell_lines  # list[str] — all cell line names the model recognizes
model.summary()             # str — human-readable model summary (params, vocab sizes, device)
```

---

### `model.predict(...)` — Inference

Loads `unet_ema` (EMA weights) or `unet` (raw training weights); both are not
required. When both exist, checkpoints without `proticelli_checkpoint.json`,
including the released checkpoint, use `unet_ema`. Models written by
`model.save(...)` and fine-tuning exports record which weights to use in
`proticelli_checkpoint.json`. Missing weights raise an error; inference
never silently initializes random weights. Explicit label-map arguments take
precedence, followed by checkpoint-local maps and then bundled defaults.

```python
results = model.predict(
    images=[img1, img2, img3],
    protein_names=["TOMM20", "ABCD7", "TPO"],
    cell_line_names=["A-431", "A-431", "U2OS"],
    num_inference_steps=50,
    batch_size=4,
    seed=42,
    return_latents=False,
    show_progress=True,
)
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `images` | `list[np.ndarray]` | *required* | Reference channel images. See [Input Format](#input-format). |
| `protein_names` | `list[str]` | *required* | Target protein/antibody name for each image. Must exist in the model vocabulary. |
| `cell_line_names` | `list[str]` or `None` | `None` | Cell line name for each image. If `None`, uses default (unconditioned). |
| `num_inference_steps` | `int` | `50` | Number of EDM denoising steps. Higher values improve quality but slow down generation. |
| `batch_size` | `int` | `4` | Number of images to process simultaneously. Increase for faster throughput if GPU memory allows. |
| `seed` | `int` or `None` | `None` | Random seed for reproducible results. |
| `return_latents` | `bool` | `False` | If `True`, includes raw latent tensors in the result object. |
| `show_progress` | `bool` | `True` | Show a progress bar during generation. |
| `input_range` | `str` | `"auto"` | `"normalized"` preserves prepared intensities, including finite overshoot beyond nominal `[-1,1]`; `"unit"` converts `[0,1]`, and `"raw"` uses acquisition bit depth. |
| `bit_depth` | `int` or `None` | `None` | `8` or `16` for raw float counts or an explicit acquisition-depth override. |

Inputs must be finite, real 512x512 arrays with three or four channels. Resample
to the model pixel size, then center crop/pad without resizing back to 512.
`center_crop_or_pad(..., return_metadata=True)` also returns crop/padding
coordinates. `predict_with_reliability()` and `validate_inputs()` accept the
same range keywords. Validation does not load model weights.

In `auto` mode, uint8/uint16 scaling uses dtype, never observed brightness.
Floating-point arrays with a negative value are treated as normalized;
nonnegative floats in `[0,1]` retain the legacy unit-range interpretation.
The complete four-channel stack is checked before dropping the protein channel.
Use `input_range="normalized"` whenever the range is known, including positive
normalized three-channel arrays. Float counts above one require a declared
bit depth, for example `input_range="raw", bit_depth=16`.

Auto mode keeps the pre-existing floating-point convention: arrays wholly in
`[0,1]` are mapped to `[-1,1]`; other finite float arrays pass through as prepared
conditioning. It does not infer an acquisition bit depth from float brightness.

Seeding covers both VAE conditioning samples and denoising noise. Repeatability
is defined for the same inputs, batch/solver settings, device, dtype, and
software environment; it does not promise identical results across hardware.
Inputs are preprocessed one batch at a time. Returned medoids own their image
storage and do not retain unrequested ensembles.

**Cell line name handling:** If a cell line name is not found in the vocabulary, it is first checked with case-insensitive matching and then fuzzy-matched against the known vocabulary (threshold 0.75). Common corrections include missing dashes (`A431` → `A-431`), case variants (`hela` → `HeLa`), and space/dash variants (`caco2` → `CACO-2`). A warning is issued when a name is auto-corrected. Names that do not match any known entry (genuinely new cell lines) silently fall back to default (unconditioned) embedding.

**Returns:** `PredictionResult` with:

- `.images` — list of `[H, W]` float32 numpy arrays
- `.latents` — list of latent arrays (if `return_latents=True`)
- `.metadata` — list of dicts with `protein_name` and `cell_line_name` per sample
- `.reliability_scores` — empty list (only populated by `predict_with_reliability`)
- `.summary` — human-readable string summarising all predictions (shape and intensity range per image)

Predictions are float32 on the model's output scale, clipped to `[0,1.3]`.
They are not calibrated raw counts. Normalizer gains alone do not determine an
inverse: reconstructing an observed, unclipped channel also requires its raw
channel maximum. An unobserved protein channel has no measured maximum from
which absolute protein intensity could be recovered.

---

### `model.predict_with_reliability(...)` — Inference with a Confidence Score

Alternative to `predict()`. For each input, draws `num_samples` independent denoising trajectories (same conditioning, different initial noise) and returns the ensemble **medoid** — the single sample most correlated with the rest, so sharp/punctate morphology is preserved rather than averaged away — plus a scale-free `reliability_score`.

```python
results = model.predict_with_reliability(
    images=[img1, img2, img3],
    protein_names=["TOMM20", "ABCD7", "TPO"],
    cell_line_names=["A-431", "A-431", "U2OS"],
    num_samples=10,
    num_inference_steps=50,
    batch_size=4,
    seed=42,
    solver="euler",
    show_progress=True,
)
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `images` | `list[np.ndarray]` | *required* | Same as `predict()`. |
| `protein_names` | `list[str]` | *required* | Same as `predict()`. |
| `cell_line_names` | `list[str]` or `None` | `None` | Same as `predict()`. |
| `num_samples` | `int` | `10` | Ensemble size per input. `1` disables scoring (`reliability_score` is `NaN`). |
| `num_inference_steps` | `int` | `50` | EDM denoising steps per ensemble member. |
| `batch_size` | `int` | `4` | Number of *inputs* processed per batch (each still costs `num_samples` full denoising passes). |
| `seed` | `int` or `None` | `None` | Base random seed; each ensemble member draws independent, reproducible noise derived from it. |
| `solver` | `"euler"` or `"heun"` | `"euler"` | ODE integrator per member. `"heun"` costs one extra model evaluation per step but removes most first-order discretization error, so ensemble spread better reflects predictive uncertainty rather than integrator noise. |
| `show_progress` | `bool` | `True` | Show a progress bar. |

**Reliability score:** the mean pairwise Pearson correlation across the ensemble, computed within the cell footprint inferred from the reference channels, clipped to `[0, 1]`. It is scale- and offset-invariant, so it's comparable across proteins of different expression levels, and it is unaffected by the normalizer's per-channel gain.

**Returns:** `PredictionResult`, same shape as `predict()`'s, with `.images` holding each ensemble's medoid and `.reliability_scores` populated (one float per image).

---

### `model.validate_inputs(...)` — Pre-flight Validation

Check inputs before running the model. Does not load weights or perform any inference.

```python
report = model.validate_inputs(images, protein_names, cell_line_names)
# report["valid"]               → bool
# report["errors"]              → blocking issues that would cause predict() to raise
# report["warnings"]            → auto-corrections that predict() would silently apply
# report["resolved_proteins"]   → corrected protein keys (None where resolution failed)
# report["resolved_cell_lines"] → corrected cell-line keys (None for new/unseen lines)
```

---

### `PredictionResult` — Methods

#### `results.show_prediction()`

Display all predicted images in a matplotlib figure with cell line / protein titles.

```python
results.show_prediction()
```

#### `results.save_prediction(prefix="", directory="./", raw=False)`

Save predicted images as TIFF files. By default, saves 8-bit TIFFs (rescaled to `[0, 255]` and clipped). Pass `raw=True` to save the unmodified float32 prediction instead — no rescaling or clipping.

```python
results.save_prediction(prefix="exp1", directory="./outputs")
# Saves: outputs/exp1_0_U-251MG_cell_COL12A1.tif, ...

results.save_prediction(prefix="exp1", directory="./outputs_raw", raw=True)
# Saves the same images as float32 TIFFs, unscaled.
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `prefix` | `str` | `""` | Filename prefix. If empty, files are named `{index}_{cell_line}_cell_{protein}.tif`. |
| `directory` | `str` | `"./"` | Output directory. Created automatically if it does not exist. |
| `raw` | `bool` | `False` | If `True`, save the unmodified float32 prediction instead of an 8-bit TIFF. |

Filenames follow the pattern `{prefix}_{index}_{cell_line}_cell_{protein}.tif`.

---

### `model.fit(...)` — Fine-tuning

Starts from the raw training weights (`unet`). An EMA model already loaded for
inference is replaced by them; `unet_ema` is used only when the checkpoint has
no `unet`. Any other resident model is fine-tuned as is. Raw training weights
and optional EMA inference weights are exported separately.

```python
model.fit(
    image_dir="./data/train",
    image_files=["cell_0.tiff", ...],
    protein_names=["CDT1", "CD8", ...],
    cell_line_names=["U2OS", ...],
    output_dir="./proticelli_finetune",
    num_epochs=100,
    batch_size=16,
    learning_rate=1e-4,
    resume_from=None,
    label_dropout_prob=0.2,
    lr_scheduler_type="cosine",
    lr_warmup_steps=500,
    gradient_accumulation_steps=1,
    checkpointing_steps=500,
    save_model_epochs=10,
    max_grad_norm=1.0,
    adam_beta1=0.95,
    adam_beta2=0.999,
    adam_weight_decay=1e-6,
    adam_epsilon=1e-8,
    use_ema=False,
    mixed_precision="no",
    num_workers=4,
)
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `image_dir` | `str` or `Path` | *required* | Directory containing training TIFF images. |
| `image_files` | `list[str]` | *required* | Filenames within `image_dir`. |
| `protein_names` | `list[str]` | *required* | Target protein name per image. Must match length of `image_files`. |
| `cell_line_names` | `list[str]` or `None` | `None` | Cell line name per image. If `None`, defaults to label index 0. |
| `output_dir` | `str` | `"./proticelli_finetune"` | Directory to save fine-tuned checkpoints. |
| `num_epochs` | `int` | `100` | Total number of training epochs. |
| `batch_size` | `int` | `16` | Training batch size per device. |
| `learning_rate` | `float` | `1e-4` | Peak learning rate. |
| `resume_from` | `str` or `None` | `None` | Path to a checkpoint directory to resume training from. |
| `label_dropout_prob` | `float` | `0.2` | Probability of dropping protein/cell line labels during training (classifier-free guidance). |
| `lr_scheduler_type` | `str` | `"cosine"` | Learning rate scheduler. Options: `"linear"`, `"cosine"`, `"cosine_with_restarts"`, `"polynomial"`, `"constant"`, `"constant_with_warmup"`. |
| `lr_warmup_steps` | `int` | `500` | Number of warmup steps for the learning rate scheduler. |
| `gradient_accumulation_steps` | `int` | `1` | Number of gradient accumulation steps before each optimizer update. |
| `checkpointing_steps` | `int` | `500` | Save a training checkpoint every N optimizer steps. |
| `save_model_epochs` | `int` | `10` | Save the model every N epochs. |
| `max_grad_norm` | `float` | `1.0` | Maximum gradient norm for gradient clipping. |
| `adam_beta1` | `float` | `0.95` | Adam optimizer beta1. |
| `adam_beta2` | `float` | `0.999` | Adam optimizer beta2. |
| `adam_weight_decay` | `float` | `1e-6` | Adam weight decay. |
| `adam_epsilon` | `float` | `1e-8` | Adam epsilon. |
| `use_ema` | `bool` | `False` | Whether to use Exponential Moving Average during fine-tuning. |
| `mixed_precision` | `str` | `"no"` | Mixed precision mode. Options: `"no"`, `"fp16"`, `"bf16"`. |
| `num_workers` | `int` | `4` | DataLoader workers (automatically set to 0 on Windows). |
| `ema_decay` | `float` | `0.999` | EMA recurrence applied after each successful optimizer update when `use_ema=True`. |
| `input_range` | `str` | `"auto"` | Same declared intensity ranges as prediction; use `"normalized"` for prepared TIFFs. |
| `bit_depth` | `int` or `None` | `None` | Acquisition bit depth for raw float counts. |
| `seed` | `int` or `None` | `None` | Optional training/data-order seed; saved with resume state. |

Training and inference share intensity conversion and the channel order
`[microtubules, protein, nucleus, ER]`. Prepare the training set with the same
normalizer settings used at inference and pass `input_range="normalized"`.
Alternatively supply raw uint8/uint16 TIFFs or explicitly declared raw counts;
their scaling is determined by dtype/bit depth, not brightness.

Gradient accumulation averages over the actual samples in each update group,
including smaller final groups. Loss weights and master parameters use float32.
`mixed_precision="bf16"` enables autocast on CPU/CUDA; `"fp16"` requires CUDA
and uses gradient scaling. `"no"` disables autocast. Inference dtype, eval mode,
and frozen parameters are restored when training exits, including on errors.

Every saved checkpoint contains `unet/`, optional `unet_ema/`, label maps,
`proticelli_checkpoint.json`, and `training_state.pt`. The state includes model,
optimizer, scheduler, scaler, EMA, RNG, data-order seed, and next-batch cursor.
`resume_from` accepts the directory or state file. Resume requires matching
data/update settings and continues at an optimizer boundary without replaying
completed batches. Extending `num_epochs` is allowed and uses the newly requested
total for the LR schedule; use the same total to reproduce an interrupted run
exactly. Legacy weight-only exports can initialize a new fine-tune, but cannot
resume optimizer progress.

**Returns:** `self` (for method chaining).

---

### `model.save(path)` — Save Model

```python
model.save("./my_model")
```

Saves the DiT weights, protein map, and cell line map to the specified directory.

---

### `ChannelAssembler` — Build a channel stack from separate files

```python
from proticelli.data import ChannelAssembler

# Inference (no protein channel)
assembler = ChannelAssembler(has_protein=False)
stack = assembler.transform({
    "microtubules": "mt.tif",
    "nucleus":      "nucleus.tif",
    "er":           "er.tif",
})
# stack.shape → (H, W, 4), channel 1 is zeros

# Training (include ground-truth protein channel)
assembler = ChannelAssembler(has_protein=True)
stack = assembler.transform({
    "microtubules": "mt.tif",
    "nucleus":      "nucleus.tif",
    "er":           "er.tif",
    "protein":      "protein.tif",
})
```

Each dict value accepts a file path **or** a numpy array. Files saved as `(1, H, W)` or `(H, W, 1)` are automatically squeezed to `(H, W)`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `has_protein` | `bool` | `True` | Whether to expect a `"protein"` key. If `False`, channel 1 is filled with zeros. |

---

### `BackgroundRemover` — Remove the background

```python
from proticelli.data import BackgroundRemover

remover = BackgroundRemover()
clean = remover.transform(stack)               # float32, same shape, background removed, clamped at 0
background, info = remover.estimate(stack)     # the background it would remove, and diagnostics
info["channels"][0]["model"]                   # "constant", "plane", "quadratic", "mesh", "black", "scarce_p2", ...
```

How it works, per image:

- **Background is where no channel has signal.** Cells are detected in all channels at once, so cytoplasm that is dim in one stain is not mistaken for background when another stain shows the cell.
- **Level and noise come from those pixels only**, giving the background mean rather than a low percentile.
- **The shape is chosen by the data:** constant, plane, quadratic or a smooth mesh, by spatial cross-validation. A shape with more freedom is used only where background covers enough of the field.
- **Bounds against over-subtraction.** The background is capped at the background actually observed. If coherent regions lie clearly below the estimate, it is lowered: where those regions are gaps between confluent cells, the background is re-estimated from the gaps. With no usable background visible (almost none, or only cell texture), the channel's 2nd percentile is used.
- **Already-black channels are left alone.** A channel with at least 1% exact zeros has had its background removed upstream, as in ProtiCelli's training crops, so an all-zero protein placeholder stays zero.

The output never exceeds the input cast to float32. Apply it to raw counts before `ImageNormalizer`; it rejects negative input, so it cannot be applied to `[-1, 1]` images by mistake.

**Limits.** These cases err low, leaving some background rather than removing signal, unless noted:

- **Fine background structure.** Background structure only a few cells wide, such as a compact glow, cannot be told from cells and is partly left in place. The same holds for strong curvature on fields only a few blocks wide or at very high counts, and for a strong illumination peak that no surface fits (much of the peak can remain). Dark background structure finer than the blocks, such as a field-stop edge or a dust shadow that belongs to the background, errs high there instead (over-subtracted by about 1 to 7 noise widths, depending on its depth). A smaller `block_size` follows finer structure, but keep blocks larger than the cells: with blocks about the size of a cell, confluent fields are no longer recognized and can be heavily over-subtracted.
- **Processed images.** Detection assumes pixel noise that is independent between pixels, as in raw camera counts. Resampled (especially cubic or Lanczos), deconvolved or denoised images get lower estimates; ringing can lower them substantially.
- **Dark debris** below the background can pull the estimate down around it, or across the field if it covers more than about 1% of the field.
- **Tiles.** Estimate each tile of a stitched field as its own array. Marking a tile with `valid` inside a larger canvas sizes the blocks from the canvas and can leave the tile without a fitted surface.
- **Crops filled with cells.** Here the background is estimated from the gaps between cells. Where gaps are few (only a few small gaps, or few gaps near the crop's corners and edges over uneven illumination), it can stay over-subtracted locally, by an amount that grows with the cells' brightness (a few noise widths in tests). A weakly stained channel whose own gaps are too few to resolve can likewise stay slightly high. On 512 × 512 crops with a known background, where cells covered about three quarters of the crop, up to 10% of the cell signal was removed beyond the true background (95th percentile), more for very dim cells whose signal is close to the noise. Where the cells themselves form a smooth layer with no visible gaps, that layer can be taken for background and removed (in one synthetic test, by up to 1.5 times the true background). Both remove too much rather than too little. When almost no background is visible, the channel's 2nd percentile is used instead: on HPA field tiles at about 75% cell cover the median error was about 20% of the true background's maximum (observed after the benchmark's rules had been fixed, so outside its pre-set comparison).
- **Gradients on sparse, low-noise fields.** When a constant or plane is too stiff for the background (a curved or strong gradient), the parts of the field where the background dips can lie clearly below it and pass for gaps between confluent cells. The background is then re-estimated from them, often as a flat level, which leaves 20 to 50% of the gradient in place. The channel's info then shows `adjustment == "refit_below"`, with the first shape in `initial_model`.

**How well it works.** We tested it on 3,360 channel images with a known background. The data were real HPA cells with added offsets, gradients, vignetting, haze or glow, plus Poisson and camera noise, at bright and dim signal, as integer and float counts. On the images with added background, its background error was less than half that of a 2nd-percentile subtraction (median 3% against 8% of the cells' 99th-percentile intensity). After normalization, its images also agreed better with the ideal ones: Pearson r was at least 0.74 in 90% of images, against 0.58. Images with a clean black background were left unchanged in 96% of cases. On 512 × 512 crops (87 crops of 11 image types: real cell content with its floor removed, plus haze and a known added background, at about 40% and 75% cell cover), the median background error was 0.3% of the true background's maximum, against 28% for a 2nd-percentile subtraction. This is a different scale from the figures above, which are shares of the cells' intensity, so the two are not directly comparable.

We also checked what matters downstream, with rules fixed before the run: ProtiCelli's predictions on five real datasets (HPA, KOLF, a hazy widefield platform, and confocal Caco-2 z-slices and maximum projections; 2,600 generations). Compared with no background removal and with a 2nd-percentile subtraction, the agreement of the predicted with the real protein stain (Pearson r) never dropped meaningfully on any dataset: the 95% lower bound of the median change was -0.006 or higher everywhere. On these datasets, background removal changed predictions very little.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | `"auto"` | Background shape: `"auto"`, `"constant"`, `"plane"`, `"quadratic"` or `"mesh"`. `"auto"` picks the simplest shape that predicts held-out background clearly better. A requested surface is used only where background covers enough of the field; otherwise the channel gets a constant. |
| `channels` | sequence of `int` or `None` | `None` | Channels to correct; `None` corrects all. Cells are detected jointly in the selected channels. |
| `zero_fraction` | `float` | `0.01` | Share of exact zeros from which a channel counts as already black and is left unchanged. |
| `block_size` | `int` or `None` | `None` | Block size in pixels for the background mesh and the local bounds; `None` uses the shorter image side / 8, at least 32. Keep blocks larger than the cells. |

`transform(X, valid=None, return_background=False)` and `estimate(X, valid=None)`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `X` | `np.ndarray` | *required* | Raw counts, single image `[H, W, C]` or batch `[N, H, W, C]`; finite and nonnegative. Each image is estimated on its own. |
| `valid` | `np.ndarray` or `None` | `None` | Boolean `[H, W]` (shared across a batch) or `[N, H, W]` mask of pixels allowed into the estimate, e.g. `False` on padding. Removal still applies to every pixel. Mark zero padding here: otherwise 1% or more padding makes the channel count as already black. |
| `return_background` | `bool` | `False` | `transform` only: also return the removed background, same shape as `X`. |

`estimate` returns the background and, per image (a list of dicts for a batch), a dict with `channels` and `background_mask` (`[H, W]`, the pixels used as background). Each `channels` entry holds `model` (`"constant"`, `"plane"`, `"quadratic"`, `"mesh"`; `"black"` = left unchanged; `"skipped"` = not selected; `"scarce_p2"` = no usable background, 2nd percentile used; `"empty"` = no valid pixel), the background `level` and noise width `sigma`, `background_fraction`, and the diagnostics `capped_fraction`, `anchor_shift`, `below_fraction` and `adjustment` (`None`, `"refit_below"` or `"lowered_locally"`). After `"refit_below"`, `model` is the re-estimated shape and `initial_model` the first one; `level`, `sigma`, `capped_fraction`, `anchor_shift` and `background_mask` describe the estimate before that final check. Entries of `"black"`, `"skipped"`, `"empty"` and `"scarce_p2"` channels carry only `model`, `level`, `sigma` and `background_fraction` (`"scarce_p2"` also `texture_ratio`). Results are deterministic for a given image and channel order; reordering the channels can change them, in a weak channel by up to a few noise widths. Drop `background_mask` before saving the info as JSON.

Run it on the single-cell crop the model will see, at its own pixel size before resampling and padding, as the GUI does with the source pixels of its 512 × 512 window. A crop mostly filled with cells leaves few gaps to estimate from; see **Crops filled with cells** under Limits.

---

### `ImageNormalizer` — Normalize to `[-1, 1]`

This is the current preprocessing option for new raw images; it uses the
nucleus anchor and adaptive gain lift described below. It differs from the
[paper's training preprocessing](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060211/),
which clips each channel at its own 99.5th percentile, divides all channels by
the clipped microtubule maximum, and applies `2*x - 1`. That shared denominator
allows other channels to exceed 1 (values around 1.5 are valid).
Pass already prepared training/reference data with `input_range="normalized"`
to preserve it, without applying `ImageNormalizer` again. There is no hard 1.5
ceiling on finite normalized inputs.

```python
from proticelli.data import ImageNormalizer

normalizer = ImageNormalizer(bit_depth=16)
norm = normalizer.transform(stack, save_path="cell_norm.tif")
# norm.shape → (H, W, C), float32, values in [-1, 1]
```

**Algorithm:**

1. Compute a clip threshold from the **nucleus channel** (channel 2, set by `ref_channel`) at `percentile` (default 99.95), capped at the bit-depth maximum (255 for 8-bit, 65535 for 16-bit). Apply that single value to all channels, which preserves relative scale across channels.
2. Take each channel's clipped max and its ratio to the nucleus max, `r_c = max_c / nuc_max`.
3. Compute a per-channel gain:

```
   f_c = r_c                                    if r_c >= r_floor
       = r_floor * (r_c / r_floor) ** dim_gamma  if r_c <  r_floor
```

   The gain is continuous at `r_floor` and monotone increasing in `r_c`, so channels never change their brightness ordering. For `r_c >= r_floor` it reduces exactly to dividing by the nucleus max, i.e. plain global normalization, so ordinary images are unaffected. Only channels dimmer than `r_floor × nuc_max` are altered, and they are lifted partially, never equalized. Channels whose max falls below `noise_floor` raw counts receive no lift, so an empty channel is not amplified into visible noise.
4. Scale each channel by `f_c / max_c`, clip to `[0, 1]`, and rescale to `[-1, 1]`.

Setting `dim_gamma=1.0` disables step 3 entirely and reproduces plain global normalization for every channel.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `bit_depth` | `int` | `8` | Input bit depth (`8` or `16`). Caps the clip threshold at 255 or 65535. |
| `percentile` | `float` | `99.95` | Percentile of the reference channel used to compute the clip threshold. |
| `ref_channel` | `int` | `2` | Channel whose percentile sets the clip and whose max is the scale reference. Both roles must be the same channel, otherwise normalized values can exceed 1. |
| `r_floor` | `float` | `0.3` | Ratio to the nucleus max at or above which a channel is left at plain global scaling. |
| `dim_gamma` | `float` | `0.35` | Compression exponent applied below `r_floor`. `1.0` disables the lift. |
| `noise_floor` | `float` | `3.0` | Raw-count max below which a channel receives no lift. Use ~20 for 16-bit input. |

Effect of the gain, for 8-bit input with a nucleus max of 255:

| Channel max | `r_c` | Plain global | `f_c` (defaults) |
| --- | --- | --- | --- |
| 255 | 1.00 | 1.00 | 1.00 |
| 180 | 0.71 | 0.71 | 0.71 |
| 80 | 0.31 | 0.31 | 0.31 |
| 60 | 0.24 | 0.24 | 0.28 |
| 30 | 0.12 | 0.12 | 0.22 |
| 20 | 0.08 | 0.08 | 0.19 |

`transform(X, save_path=None, gains=None, clamp_gains=True, return_gains=False)`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `X` | `np.ndarray` | *required* | Single image `[H, W, C]` or batch `[N, H, W, C]`. |
| `save_path` | `str` or `None` | `None` | Write the result as a float32 TIFF. For a batch, one file per image as `{stem}_{i}.tif`. |
| `gains` | `np.ndarray` or `None` | `None` | `[C]` or `[N, C]` gains overriding the computed `f_c`. `np.nan` means "compute this channel". A `[C]` vector is broadcast over the batch. |
| `clamp_gains` | `bool` | `True` | Clamp supplied gains to `[r_c, 1]` for channels with a nonzero max, so a supplied gain cannot amplify a dim channel's noise floor. Set `False` for generated images, where there is no observed `r_c` to clamp against. |
| `return_gains` | `bool` | `False` | Also return the gains applied, `[C]` or `[N, C]`. |

**Supplying gains.** At inference the protein channel (channel 1) is zeros, so its gain cannot be estimated from the image. Cache the gains from the real stack and pass them through to put a prediction on the same scale:

```python
norm, gains = normalizer.transform(real_stack, return_gains=True)
recon = normalizer.transform(pred_stack, gains=gains, clamp_gains=False)
```

To pin one channel and leave the rest automatic, use `np.nan` for the automatic entries:

```python
import numpy as np
norm = normalizer.transform(stack, gains=np.array([np.nan, 0.25, np.nan, np.nan]))
```

Each image is normalized independently using its own nucleus-channel statistics, so a gain computed on one image is not transferable to another unless you pass it explicitly. Cache `gains` alongside your normalized data if you intend to recover raw counts:

```python
normalizer = ImageNormalizer(bit_depth=16)
norm_train, g_train = normalizer.transform(train_stack, return_gains=True,
                                           save_path="train_norm.tif")
norm_test,  g_test  = normalizer.transform(test_stack,  return_gains=True,
                                           save_path="test_norm.tif")
```

**Inverse.** Where a channel did not clip, `I_c ≈ (out_c + 1) / 2 × max_c / f_c`.

---

### `ResolutionResampler` — Rescale to model pixel size

```python
from proticelli.data import ResolutionResampler

resampler = ResolutionResampler()
ready = resampler.transform(norm, xy_resolution=0.0707)
# ready.shape → (H', W', 4), resampled to 0.1067 µm/px
```

The model was trained on images at **0.1067 µm/px**. `ResolutionResampler` computes the scale factor `xy_resolution / model_resolution` and applies bilinear interpolation to match this pixel size. If the input is already within 1e-3 µm/px of the target, the image is returned unchanged.

**Algorithm:**

1. Compute `scale = xy_resolution / model_resolution`. Values `> 1` upsample; values `< 1` downsample.
2. Compute output spatial dimensions as `round(H × scale)` × `round(W × scale)`.
3. Apply `skimage.transform.resize` with bilinear interpolation (`order=1`). Gaussian anti-aliasing is applied automatically when downscaling.
4. Cast the result back to `float32`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model_resolution` | `float` | `0.1067` | Target pixel size in µm/px. |
| `order` | `int` | `1` | Spline interpolation order. `1` = bilinear (fast, no ringing). Use `3` for cubic upscaling if sharpness matters. |
| `atol` | `float` | `1e-3` | Tolerance in µm/px within which resampling is skipped as a no-op. |

`transform(X, xy_resolution, save_path=None)` — `xy_resolution` is passed at transform time because it is a per-image property. `save_path` optionally writes the result as a float32 TIFF; for a batch `[N, H, W, C]`, one file per image is written as `{stem}_{i}.tif`.

Resample **after** normalizing. Interpolation on raw counts changes the percentiles and maxes the normalizer depends on.

**Common pixel sizes:**

| Microscope / dataset | µm/px | Scale factor to model |
| --- | --- | --- |
| HPA (model training data) | 0.1067 | 1.0× (no-op) |
| B2AI / confocal (60× oil) | 0.0707 | 0.66× (downsample) |
| widefield (20×) | 0.3250 | 3.05× (upsample) |

---

## Input Format

**For prediction:** `[512, 512, 3]` arrays ordered `[microtubules, nucleus, ER]`,
or `[512, 512, 4]` arrays ordered `[microtubules, protein, nucleus, ER]`.
Use `input_range="normalized"` for prepared floats on the nominal `[-1,1]` scale.
Existing reference TIFFs can contain finite values above 1; these are preserved
without clipping or rescaling. Values must remain finite when cast to float32.
The protein channel is
excluded from conditioning after validation and range conversion.

**For training:** `[H, W, 4]` TIFF where:

- Channel 0 = microtubules
- Channel 1 = protein (ground truth target)
- Channel 2 = nucleus (normalization reference)
- Channel 3 = ER

Images must be at **0.1067 µm/px**. Use `ResolutionResampler` to convert from other pixel sizes before passing images to `predict()` or `fit()`.

---

## EDM Configuration

The diffusion process uses Elucidating Diffusion Models (EDM) with these default constants:

| Parameter | Value | Description |
| --- | --- | --- |
| `SIGMA_MIN` | `0.002` | Minimum noise level |
| `SIGMA_MAX` | `80.0` | Maximum noise level |
| `SIGMA_DATA` | `0.5` | Standard deviation of the data distribution |
| `RHO` | `7` | EDM time step discretization parameter |

---

## Project Structure

```text
proticelli-repo/
├── pyproject.toml
├── README.md
├── proticelli/
│   ├── __init__.py
│   ├── model.py              # Main Model class (predict, predict_with_reliability, fit, save)
│   ├── _sampling.py          # EDM sampling loop (+ Heun variant for ensembles)
│   ├── _uncertainty.py       # Ensemble medoid + reliability scoring
│   ├── _training.py          # Fine-tuning loop
│   ├── config/
│   │   ├── config.py         # EDMConfig dataclass
│   │   └── default_config.py # Training argparse config & EDM constants
│   ├── data/
│   │   ├── preprocessing.py  # ChannelAssembler, BackgroundRemover, ImageNormalizer, ResolutionResampler
│   │   ├── background.py     # Background estimation used by BackgroundRemover
│   │   ├── antibody_map.pkl  # Protein label vocabulary
│   │   └── cell_line_map.pkl # Cell line label vocabulary
│   ├── models/
│   │   ├── dit.py            # DiT Transformer architecture
│   │   └── basic_transformer_block.py
│   ├── schedulers/
│   │   └── edm_scheduler.py  # EDM noise scheduler
│   └── utils/
│       ├── checkpoint_utils.py
│       ├── download.py
│       ├── edm_utils.py
│       └── logging_utils.py
├── checkpoint/               # Downloaded model weights
│   ├── unet/                 # Raw training weights (used for fine-tuning)
│   └── unet_ema/             # EMA weights (used for inference)
└── vae/                      # Downloaded VAE weights
```

---

## Requirements

- Python >= 3.10 and < 3.14
- PyTorch >= 2.0 and < 2.9
- diffusers >= 0.30 and < 0.37
- CUDA-capable GPU (recommended)

---

## LLM Agent Integration

`proticelli.agent_tools` exports `PROTICELLI_TOOLS` (standard JSON Schema format) and `run_tool` for use inside any LLM agent loop:

```python
from proticelli import Model
from proticelli.agent_tools import PROTICELLI_TOOLS, run_tool

model = Model()

# Adapt to your provider (one-liner)
# Anthropic:  [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in PROTICELLI_TOOLS]
# OpenAI:     [{"type": "function", "function": t} for t in PROTICELLI_TOOLS]

# Dispatch tool calls
result = run_tool(model, tool_name, tool_input)  # returns {"status": "ok"/"error", "message": ..., ...}
```

Available tools: `validate_inputs`, `predict_from_files`, `search_proteins`, `list_cell_lines`.

