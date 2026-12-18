"""
ProtiCelli: Protein Visual Language Model for microscopy image generation.

Scikit-learn style API for predicting protein localization patterns
from reference microscopy images.

All model assets (checkpoints, VAE, label maps) live inside the
``proticelli/`` package directory so the user's working directory stays clean.

Example usage::

    from proticelli import Model

    # Download checkpoints (first time only)
    Model.download_checkpoints()

    # Initialize model
    model = Model()

    # Predict protein localization
    results = model.predict(
        images=[img1, img2],
        protein_names=["ACTB", "TUBB"],
        cell_line_names=["U-2 OS", "A-431"],
    )
"""

from __future__ import annotations

import os
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Sequence, Union

import difflib
import json

import numpy as np
import torch
from tqdm.auto import tqdm

from .utils.download import download_checkpoints

# Package root directory (where __init__.py lives)
_PACKAGE_DIR = Path(__file__).resolve().parent

# Decoded images are clamped to [0, _DECODED_VALUE_MAX], not [0, 1], because the
# raw VAE output routinely overshoots 1.0 on the brightest signal. Anything
# exporting to a fixed-range format (e.g. 8-bit TIFF) must scale by this same
# ceiling, or every pixel above 1.0 saturates to the max value and the
# brightest -- usually most informative -- signal is flattened into one bin.
_DECODED_VALUE_MAX = 1.3
_IMAGE_SIZE = 512


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _check_seed(seed):
    if seed is not None and (isinstance(seed, (bool, np.bool_))
                             or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2 ** 63):
        raise ValueError("seed must be an integer in [0, 2**63)")


def _native_image(image):
    if not isinstance(image, np.ndarray):
        raise ValueError("Images must be numpy arrays")
    if image.ndim != 3 or image.shape[:2] != (_IMAGE_SIZE, _IMAGE_SIZE):
        raise ValueError("Inference requires [512, 512, 3 or 4] images; resample then center crop/pad first")


def _default_device() -> str:
    """Prefer CUDA/ROCm, then Apple Metal, then CPU."""

    if torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


@dataclass
class PredictionResult:
    """Container for prediction outputs.

    Attributes:
        images: Predicted protein images, each [H, W] float32 in [0, 1.3].
        latents: Optional raw latent tensors before decoding.
        metadata: Per-sample metadata (protein name, cell line, etc.).
        reliability_scores: Populated by ``Model.predict_with_reliability`` (empty
            for plain ``predict()``). One float per image, in [0, 1]; higher means
            the underlying sample ensemble agreed with itself more.
        ensembles: Optional per-input ensemble arrays, each ``[N, H, W]``. Only
            populated when ``predict_with_reliability(return_ensembles=True)``;
            omitted by default to avoid retaining large arrays unexpectedly.
    """
    images: List[np.ndarray]
    latents: Optional[List[np.ndarray]] = None
    metadata: List[Dict] = field(default_factory=list)
    reliability_scores: List[float] = field(default_factory=list)
    ensembles: Optional[List[np.ndarray]] = None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx]

    def __iter__(self):
        return iter(self.images)

    @property
    def summary(self) -> str:
        lines = [f"Predicted {len(self.images)} image(s):"]
        has_reliability = len(self.reliability_scores) == len(self.images)
        for i, (m, img) in enumerate(zip(self.metadata, self.images)):
            line = (
                f"  - {m['protein_name']} in {m['cell_line_name']}: "
                f"shape {img.shape}, intensity range [{img.min():.3f}, {img.max():.3f}]"
            )
            if has_reliability:
                line += f", reliability={self.reliability_scores[i]:.3f}"
            lines.append(line)
        return "\n".join(lines)

    def show_prediction(self):
        """Display all predicted images using matplotlib."""
        import matplotlib.pyplot as plt

        n = len(self.images)
        _, axes = plt.subplots(1, n, figsize=(4 * n, 4))
        if n == 1:
            axes = [axes]
        for i, (ax, img) in enumerate(zip(axes, self.images)):
            img8 = (img * 255).clip(0, 255).astype(np.uint8)
            meta = self.metadata[i] if i < len(self.metadata) else {}
            ax.imshow(img8, cmap="gray")
            ax.set_title(
                f"{meta.get('cell_line_name', '')} / {meta.get('protein_name', '')}",
                fontsize=9,
            )
            ax.axis("off")
        plt.tight_layout()
        plt.show()

    def save_prediction(self, prefix: str = "", directory: str = "./", raw: bool = False):
        """Save predicted images as TIFF files.

        Parameters
        ----------
        prefix : str
            Filename prefix. If non-empty, files are named
            ``{prefix}_{index}_{cell_line}_cell_{protein}.tif``.
        directory : str
            Output directory. Created if it does not exist.
        raw : bool
            If True, save the unmodified float32 prediction (no rescaling to
            [0, 255] or clipping). If False (default), save as 8-bit TIFF,
            scaled by the decoder's actual value ceiling (``_DECODED_VALUE_MAX``)
            rather than 1.0, so bright signal above 1.0 doesn't saturate to 255.
        """
        from tifffile import imwrite

        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        for i, img in enumerate(self.images):
            if raw:
                out_img = img.astype(np.float32)
            else:
                out_img = (img / _DECODED_VALUE_MAX * 255).clip(0, 255).astype(np.uint8)
            meta = self.metadata[i] if i < len(self.metadata) else {}
            cell_line = (meta.get("cell_line_name") or "unknown").replace(" ", "_")
            protein = (meta.get("protein_name") or "unknown").replace(" ", "_")
            stem = f"{i}_{cell_line}_cell_{protein}"
            if prefix:
                stem = f"{prefix}_{stem}"
            imwrite(str(out_dir / f"{stem}.tif"), out_img)


class Model:
    """Protein Visual Language model for conditional protein image generation.

    Generates predicted protein localization images given:
    - Reference microscopy channels (nucleus, ER, microtubules)
    - A target protein/antibody name
    - Optionally, a cell line name

    All model assets live inside the ``proticelli/`` package directory:
    ``proticelli/checkpoint/``, ``proticelli/vae/``, ``proticelli/data/*.pkl``.

    Parameters
    ----------
    checkpoint_dir : str or Path, optional
        Path to model checkpoint. Default: ``proticelli/checkpoint/``.
    vae_dir : str or Path, optional
        Path to VAE checkpoint. Default: ``proticelli/vae/``.
    device : str, optional
        Device to run on. Default ``"cuda"`` if available, else ``"cpu"``.
    dtype : str, optional
        Weight precision: ``"float32"``, ``"float16"``, or ``"bfloat16"``.
    protein_map : str, Path, or dict, optional
        Protein label map. Default: ``proticelli/data/antibody_map.pkl``.
    cellline_map : str, Path, or dict, optional
        Cell line label map. Default: ``proticelli/data/cell_line_map.pkl``.

    Examples
    --------
    >>> Model.download_checkpoints()   # first time only
    >>> model = Model()
    >>> preds = model.predict(images, protein_names=["ACTB"])
    """

    # ------------------------------------------------------------------ #
    #  Construction helpers
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        checkpoint_dir: Union[str, Path, None] = None,
        vae_dir: Union[str, Path, None] = None,
        device: Optional[str] = None,
        dtype: str = "float32",
        protein_map: Union[str, Path, dict, None] = None,
        cellline_map: Union[str, Path, dict, None] = None,
    ):
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else _PACKAGE_DIR / "checkpoint"
        self.vae_dir = Path(vae_dir) if vae_dir else _PACKAGE_DIR / "vae"
        self.device = torch.device(device or _default_device())
        self.dtype = _parse_dtype(dtype)

        # Lazy-loaded components
        self._model = None
        self._loaded_ema_model = None  # the resident DiT when it came from unet_ema/
        self._vae = None
        self._scheduler = None
        self._protein_map: Optional[Dict[str, int]] = None
        self._cellline_map: Optional[Dict[str, int]] = None

        # Resolve label maps
        self._protein_map_src = protein_map
        self._cellline_map_src = cellline_map

    # ---- Lazy loading ------------------------------------------------ #

    @property
    def model(self):
        """DiT transformer, loaded on first access."""
        if self._model is None:
            self._load_model()
        return self._model

    @property
    def vae(self):
        """VAE encoder/decoder, loaded on first access."""
        if self._vae is None:
            self._load_vae()
        return self._vae

    @property
    def scheduler(self):
        """EDM noise scheduler, loaded on first access."""
        if self._scheduler is None:
            self._load_scheduler()
        return self._scheduler

    @property
    def protein_map(self) -> Dict[str, int]:
        if self._protein_map is None:
            self._protein_map = self._resolve_map(
                self._protein_map_src, "antibody_map.pkl"
            )
        return self._protein_map

    @property
    def cellline_map(self) -> Dict[str, int]:
        if self._cellline_map is None:
            self._cellline_map = self._resolve_map(
                self._cellline_map_src, "cell_line_map.pkl"
            )
        return self._cellline_map

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def predict(
        self,
        images: Sequence[np.ndarray],
        protein_names: Sequence[str],
        cell_line_names: Optional[Sequence[str]] = None,
        *,
        num_inference_steps: int = 50,
        batch_size: int = 4,
        seed: Optional[int] = None,
        return_latents: bool = False,
        show_progress: bool = True,
        input_range: str = "auto",
        bit_depth: Optional[int] = None,
    ) -> PredictionResult:
        """Generate predicted protein localization images.

        Parameters
        ----------
        images : list of np.ndarray
            Reference channel images. Each should be one of:
            - ``[H, W, 3]`` float32 array with 3 reference channels
              in order [microtubules, nucleus, ER].
            - ``[H, W, 4]`` float32 array (4-channel TIFF); channel 1 is
              ignored and channels 0, 2, 3 are used as conditioning.
            Spatial dimensions must be 512x512 at the model pixel size.
        input_range : {"auto", "normalized", "unit", "raw"}
            Use "normalized" for prepared floats on the nominal [-1,1] scale,
            preserving finite overshoot; use "unit" for [0,1],
            or "raw" plus bit_depth for float counts. Auto infers unsigned
            integer scale from dtype and treats only floats wholly in [0,1] as unit.
            It inspects all four channels before dropping the protein channel.
        bit_depth : {8, 16}, optional
            Acquisition bit depth for raw counts; never inferred from brightness.
        protein_names : list of str
            Target protein/antibody name for each image. Must be present
            in the model's protein vocabulary.
        cell_line_names : list of str, optional
            Cell line name for each image.  If ``None``, a default
            (index 0) is used for all samples.
        num_inference_steps : int
            Number of denoising steps (higher = better quality, slower).
        batch_size : int
            Inference batch size.
        seed : int, optional
            Random seed for reproducibility.
        return_latents : bool
            If True, include raw latent arrays in the result.
        show_progress : bool
            Show a progress bar.

        Returns
        -------
        PredictionResult
            Container with ``.images`` list of ``[H, W]`` float32 arrays.
        """
        # ---- Input validation ---------------------------------------- #
        _positive_integer(batch_size, "batch_size")
        _positive_integer(num_inference_steps, "num_inference_steps")
        _check_seed(seed)
        images = list(images)
        protein_names = list(protein_names)
        n = len(images)
        if len(protein_names) != n:
            raise ValueError(
                f"len(images)={n} != len(protein_names)={len(protein_names)}"
            )
        if cell_line_names is not None:
            cell_line_names = list(cell_line_names)
            if len(cell_line_names) != n:
                raise ValueError(
                    f"len(images)={n} != len(cell_line_names)={len(cell_line_names)}"
                )
        else:
            cell_line_names = [None] * n

        protein_indices = []
        for name in protein_names:
            key = self._resolve_protein_name(name)
            protein_indices.append(self.protein_map[key])

        _cl_lower = {k.lower(): k for k in self.cellline_map}
        cellline_indices = []
        for name in cell_line_names:
            if name is None:
                cellline_indices.append(0)
            elif name in self.cellline_map:
                cellline_indices.append(self.cellline_map[name])
            else:
                resolved = _resolve_cell_line(name, self.cellline_map, _cl_lower)
                if resolved is not None:
                    warnings.warn(
                        f"Cell line '{name}' auto-corrected to '{resolved}'."
                    )
                    cellline_indices.append(self.cellline_map[resolved])
                else:
                    cellline_indices.append(0)

        # ---- Run inference in batches -------------------------------- #
        from ._sampling import sample_edm

        all_images = []
        all_latents = []
        all_meta = []

        generator = self._generator(seed)

        num_batches = (n + batch_size - 1) // batch_size
        batch_iter = range(num_batches)

        for b in batch_iter:
            start = b * batch_size
            end = min(start + batch_size, n)
            bs = end - start

            cond_tensors = []
            for img in images[start:end]:
                _native_image(img)
                cond_tensors.append(self._preprocess_image(img, input_range=input_range, bit_depth=bit_depth))
            cond_batch = torch.stack(cond_tensors).to(
                self.device, dtype=self.dtype
            )
            prot_batch = torch.tensor(
                protein_indices[start:end], device=self.device, dtype=torch.long
            )
            cl_batch = torch.tensor(
                cellline_indices[start:end], device=self.device, dtype=torch.long
            )

            # Encode conditioning to latent space
            with torch.no_grad():
                ref_latents = (
                    self.vae.encode(cond_batch).latent_dist.sample(generator=generator).to(self.dtype)
                    * self.vae.config.scaling_factor / 4
                )

            latents = sample_edm(
                model=self.model,
                scheduler=self.scheduler,
                batch_size=bs,
                image_size=64,
                num_inference_steps=num_inference_steps,
                protein_labels=prot_batch,
                cell_line_labels=cl_batch,
                generator=generator,
                device=self.device,
                weight_dtype=self.dtype,
                reference_channels=ref_latents,
            )

            # Decode latents to images
            decoded = self._decode_latents(latents)

            for i in range(bs):
                pred_np = decoded[i].cpu().numpy()  # [1, H, W]
                pred_np = pred_np.squeeze(0).copy()  # own only this image's storage
                if not np.isfinite(pred_np).all():
                    raise FloatingPointError("Decoder returned non-finite predictions")
                all_images.append(pred_np)
                if return_latents:
                    all_latents.append(latents[i].float().cpu().numpy().copy())
                all_meta.append({
                    "protein_name": protein_names[start + i],
                    "cell_line_name": cell_line_names[start + i],
                })

        return PredictionResult(
            images=all_images,
            latents=all_latents if return_latents else None,
            metadata=all_meta,
        )

    def predict_with_reliability(
        self,
        images: Sequence[np.ndarray],
        protein_names: Sequence[str],
        cell_line_names: Optional[Sequence[str]] = None,
        *,
        num_samples: int = 10,
        num_inference_steps: int = 50,
        batch_size: int = 4,
        seed: Optional[int] = None,
        solver: Literal["euler", "heun"] = "euler",
        return_ensembles: bool = False,
        show_progress: bool = True,
        cancel_check: Optional[Callable[[], bool]] = None,
        input_range: str = "auto",
        bit_depth: Optional[int] = None,
    ) -> PredictionResult:
        """Generate predicted protein localization images with a reliability score.

        Alternative to :meth:`predict`. For each input, draws ``num_samples``
        independent denoising trajectories (same conditioning, different
        initial noise) and summarizes the resulting ensemble as a single
        prediction plus a confidence score, instead of returning one
        deterministic sample.

        The predicted image is the ensemble **medoid** — the member most
        correlated with the rest of the ensemble — rather than a pixelwise
        average, so sharp/punctate morphology (e.g. vesicles) is preserved.
        ``reliability_score`` is the ensemble's mean pairwise Pearson
        correlation (restricted to the cell footprint inferred from the
        reference channels), clipped to [0, 1]: higher means the ensemble
        agreed with itself more, i.e. a more trustworthy prediction.

        Parameters
        ----------
        images, protein_names, cell_line_names
            Same as :meth:`predict`.
        num_samples : int
            Ensemble size. 1 disables scoring (``reliability_score`` is NaN).
        num_inference_steps, batch_size, seed, show_progress
            Same as :meth:`predict`.
        solver : {"euler", "heun"}
            ODE integrator used for each ensemble member. ``"heun"`` costs one
            extra model evaluation per step but removes most first-order
            discretization error, so the spread across members better
            reflects predictive uncertainty rather than integrator noise.
        return_ensembles : bool
            If True, retain the exact ensemble used to choose each medoid and
            compute reliability. ``PredictionResult.ensembles`` then contains
            one ``[num_samples, H, W]`` float32 array per input. Default False.

        Returns
        -------
        PredictionResult
            Same as :meth:`predict`, with ``.images`` holding the medoid of
            each ensemble and ``.reliability_scores`` populated (one float
            per image).
        """
        from ._sampling import sample_edm_uncertainty, random_noise
        from ._uncertainty import compute_medoid_and_reliability

        _positive_integer(num_samples, "num_samples")
        _positive_integer(batch_size, "batch_size")
        _positive_integer(num_inference_steps, "num_inference_steps")
        _check_seed(seed)
        if solver not in ("euler", "heun"):
            raise ValueError("solver must be euler or heun")

        # ---- Input validation ---------------------------------------- #
        images = list(images)
        protein_names = list(protein_names)
        n = len(images)
        if len(protein_names) != n:
            raise ValueError(
                f"len(images)={n} != len(protein_names)={len(protein_names)}"
            )
        if cell_line_names is not None:
            cell_line_names = list(cell_line_names)
            if len(cell_line_names) != n:
                raise ValueError(
                    f"len(images)={n} != len(cell_line_names)={len(cell_line_names)}"
                )
        else:
            cell_line_names = [None] * n

        protein_indices = []
        for name in protein_names:
            key = self._resolve_protein_name(name)
            protein_indices.append(self.protein_map[key])

        _cl_lower = {k.lower(): k for k in self.cellline_map}
        cellline_indices = []
        for name in cell_line_names:
            if name is None:
                cellline_indices.append(0)
            elif name in self.cellline_map:
                cellline_indices.append(self.cellline_map[name])
            else:
                resolved = _resolve_cell_line(name, self.cellline_map, _cl_lower)
                if resolved is not None:
                    warnings.warn(
                        f"Cell line '{name}' auto-corrected to '{resolved}'."
                    )
                    cellline_indices.append(self.cellline_map[resolved])
                else:
                    cellline_indices.append(0)

        # ---- Run inference in batches -------------------------------- #
        all_images = []
        all_meta = []
        all_reliability = []
        all_ensembles = []
        conditioning_generator = self._generator(seed)

        num_batches = (n + batch_size - 1) // batch_size
        batch_iter = range(num_batches)
        if show_progress:
            batch_iter = tqdm(batch_iter, desc="Predicting (reliability)")

        for b in batch_iter:
            start = b * batch_size
            end = min(start + batch_size, n)
            bs = end - start

            cond_tensors = []
            for img in images[start:end]:
                _native_image(img)
                cond_tensors.append(self._preprocess_image(img, input_range=input_range, bit_depth=bit_depth))
            cond_batch = torch.stack(cond_tensors).to(
                self.device, dtype=self.dtype
            )
            prot_batch = torch.tensor(
                protein_indices[start:end], device=self.device, dtype=torch.long
            )
            cl_batch = torch.tensor(
                cellline_indices[start:end], device=self.device, dtype=torch.long
            )

            # Encode conditioning to latent space once; shared by every ensemble member
            with torch.no_grad():
                ref_latents = (
                    self.vae.encode(cond_batch).latent_dist.sample(generator=conditioning_generator).to(self.dtype)
                    * self.vae.config.scaling_factor / 4
                )

            # Draw independent ensemble members in trajectory batches. For the
            # common one-image web request, ``batch_size=4`` now evaluates four
            # stochastic trajectories per DiT forward instead of silently
            # running every member sequentially.
            ensemble = None  # one owned [num_samples, H, W] array per input
            members_per_batch = max(1, batch_size // bs)
            for member_start in range(0, num_samples, members_per_batch):
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("Inference cancelled")
                member_end = min(num_samples, member_start + members_per_batch)
                member_count = member_end - member_start
                trajectory_batch = bs * member_count

                expanded_reference = ref_latents.repeat(member_count, 1, 1, 1)
                expanded_proteins = prot_batch.repeat(member_count)
                expanded_cell_lines = cl_batch.repeat(member_count)

                initial_latents = None
                if seed is not None:
                    initial_latents = torch.cat(
                        [
                            random_noise(
                                (bs, 16, 64, 64),
                                generator=self._generator((int(seed) + b * 1_000_003 + member * 1009) % (2 ** 63)),
                                device=self.device,
                                dtype=self.dtype,
                            )
                            for member in range(member_start, member_end)
                        ],
                        dim=0,
                    )

                latents = sample_edm_uncertainty(
                    model=self.model,
                    scheduler=self.scheduler,
                    batch_size=trajectory_batch,
                    image_size=64,
                    num_inference_steps=num_inference_steps,
                    protein_labels=expanded_proteins,
                    cell_line_labels=expanded_cell_lines,
                    generator=None,
                    device=self.device,
                    weight_dtype=self.dtype,
                    reference_channels=expanded_reference,
                    solver=solver,
                    initial_latents=initial_latents,
                    cancel_check=cancel_check,
                )

                decoded = self._decode_latents(latents).squeeze(1).cpu().numpy()
                decoded = decoded.reshape(member_count, bs, *decoded.shape[1:])
                if ensemble is None:
                    ensemble = [np.empty((num_samples,) + decoded.shape[2:], dtype=np.float32) for _ in range(bs)]
                if not np.isfinite(decoded).all():
                    raise FloatingPointError("Decoder returned non-finite predictions")
                for i in range(bs):
                    ensemble[i][member_start:member_end] = decoded[:, i]

            # Medoid + reliability score per sample, masked to the cell footprint
            # inferred from the reference (conditioning) channels.
            for i in range(bs):
                cond01 = (cond_tensors[i].numpy() + 1) / 2
                cell_mask = cond01.max(axis=0) > 0.1

                medoid_idx, reliability_score = compute_medoid_and_reliability(
                    ensemble[i], cell_mask=cell_mask
                )

                all_images.append(ensemble[i][medoid_idx].copy())
                all_meta.append({
                    "protein_name": protein_names[start + i],
                    "cell_line_name": cell_line_names[start + i],
                })
                all_reliability.append(reliability_score)
                if return_ensembles:
                    all_ensembles.append(ensemble[i])

        return PredictionResult(
            images=all_images,
            metadata=all_meta,
            reliability_scores=all_reliability,
            ensembles=all_ensembles if return_ensembles else None,
        )

    def fit(
        self,
        image_dir: Union[str, Path],
        image_files: Sequence[str],
        protein_names: Sequence[str],
        cell_line_names: Optional[Sequence[str]] = None,
        *,
        output_dir: str = "./proticelli_finetune",
        num_epochs: int = 100,
        batch_size: int = 16,
        learning_rate: float = 1e-4,
        resume_from: Optional[str] = None,
        **kwargs,
    ) -> "Model":
        """Fine-tune the model on a new dataset.

        Images are loaded from disk on-the-fly to avoid memory issues
        with large datasets.

        Parameters
        ----------
        image_dir : str or Path
            Directory containing training TIFF images.  Each image is
            a 4-channel TIFF ``[H, W, 4]`` where channels are
            ``[microtubules, protein, nucleus, ER]``.  Channels 0, 2, 3
            are used as conditioning; channel 1 is the ground-truth
            protein target.
        image_files : list of str
            Filenames within ``image_dir``, e.g.
            ``["img1.tiff", "img2.tiff", ...]``.
        protein_names : list of str
            Target protein name per image, e.g.
            ``["CDT1", "CD8", ...]``.  Must have the same length as
            ``image_files``.
        cell_line_names : list of str, optional
            Cell line name per image, e.g.
            ``["U-2 OS", "A-431", ...]``.  If ``None``, defaults to
            label index 0 (unconditioned).
        output_dir : str
            Directory to save fine-tuned checkpoints.
        num_epochs : int
            Number of training epochs.
        batch_size : int
            Training batch size.
        learning_rate : float
            Peak learning rate.
        resume_from : str, optional
            Path to a checkpoint directory to resume from.
        **kwargs
            Additional training arguments (see ``proticelli._training``).

        Returns
        -------
        self
            The model instance (for method chaining).

        Examples
        --------
        >>> model.fit(
        ...     image_dir="./data/train",
        ...     image_files=["cell_0.tiff", "cell_1.tiff", "cell_2.tiff"],
        ...     protein_names=["CDT1", "CD8", "CTNNB1"],
        ...     cell_line_names=["U-2 OS", "U-2 OS", "A-431"],
        ...     output_dir="./finetuned",
        ...     num_epochs=50,
        ... )
        """
        from ._training import run_finetuning
        from ._training_state import resolve_resume_path

        resume_path = resolve_resume_path(resume_from)
        if resume_path is not None:
            self.checkpoint_dir = resume_path.parent
            if self._protein_map_src is None:
                self._protein_map = None
            if self._cellline_map_src is None:
                self._cellline_map = None

        if len(image_files) != len(protein_names):
            raise ValueError(
                f"image_files ({len(image_files)}) and protein_names "
                f"({len(protein_names)}) must have the same length."
            )

        # Fine-tuning starts from the raw training weights (unet/). An EMA model
        # loaded for inference is replaced by them when the checkpoint has them;
        # unet_ema/ is used only for checkpoints without unet/.
        if self._model is None or (
            self._model is getattr(self, "_loaded_ema_model", None)
            and (self.checkpoint_dir / "unet").is_dir()
        ):
            self._model = self._loaded_ema_model = None
            self._load_model(for_training=True)

        run_finetuning(
            model=self,
            image_dir=str(image_dir),
            image_files=list(image_files),
            protein_names=list(protein_names),
            cell_line_names=list(cell_line_names) if cell_line_names else None,
            output_dir=output_dir,
            num_epochs=num_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            resume_from=resume_from,
            **kwargs,
        )
        return self

    def save(self, path: Union[str, Path]) -> None:
        """Save the full model (DiT + config + label maps) to a directory.

        Parameters
        ----------
        path : str or Path
            Destination directory.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save DiT
        self.model.save_pretrained(path / "unet")

        # Save label maps
        with open(path / "antibody_map.pkl", "wb") as f:
            pickle.dump(self.protein_map, f)
        with open(path / "cell_line_map.pkl", "wb") as f:
            pickle.dump(self.cellline_map, f)

        # An existing directory may still contain an older EMA export. Make
        # default inference select the current model that was just saved.
        with (path / "proticelli_checkpoint.json").open("w", encoding="utf-8") as f:
            json.dump({"version": 1, "inference_subfolder": "unet",
                       "channel_order": ["microtubules", "protein", "nucleus", "ER"]}, f)

        print(f"Model saved to {path}")

    @staticmethod
    def download_checkpoints(
        dest_dir: Union[str, Path, None] = None,
        *,
        checkpoint_url: str = "https://ell-vault.stanford.edu/dav/public/ProtiCelli/checkpoint.zip",
        vae_url: str = "https://ell-vault.stanford.edu/dav/public/ProtiCelli/vae.zip",
    ) -> dict:
        """Download pre-trained checkpoints into the package directory.

        Creates ``proticelli/checkpoint/`` and ``proticelli/vae/``.

        Parameters
        ----------
        dest_dir : str or Path, optional
            Override destination. Default: the ``proticelli/`` package directory.
        checkpoint_url : str
            URL to the model checkpoint zip.
        vae_url : str
            URL to the VAE checkpoint zip.

        Returns
        -------
        dict
            ``{"checkpoint_dir": ..., "vae_dir": ...}``.
        """
        dest = Path(dest_dir) if dest_dir else _PACKAGE_DIR
        return download_checkpoints(dest, checkpoint_url, vae_url)

    @property
    def available_proteins(self) -> List[str]:
        """List all protein names the model can predict."""
        return sorted(self.protein_map.keys())

    @property
    def available_cell_lines(self) -> List[str]:
        """List all cell line names the model recognizes."""
        return sorted(self.cellline_map.keys())

    def validate_inputs(
        self,
        images: Sequence[np.ndarray],
        protein_names: Sequence[str],
        cell_line_names: Optional[Sequence[str]] = None,
        *, input_range: str = "auto", bit_depth: Optional[int] = None,
    ) -> dict:
        """Pre-flight check for predict() inputs without running the model.

        Returns
        -------
        dict
            - ``"valid"`` (bool): True when no blocking errors were found.
            - ``"errors"`` (list[str]): Issues that would cause predict() to raise.
            - ``"warnings"`` (list[str]): Auto-corrections and non-blocking issues.
            - ``"resolved_proteins"`` (list): Final protein-map keys, or None on failure.
            - ``"resolved_cell_lines"`` (list): Final cell-line keys after correction,
              or None when treated as a new/unseen cell line.

        Examples
        --------
        >>> report = model.validate_inputs(images, ["TOMM2O"], ["hela"])
        >>> if not report["valid"]:
        ...     print(report["errors"])
        """
        errors: List[str] = []
        warns: List[str] = []

        images = list(images)
        protein_names = list(protein_names)
        n = len(images)

        if len(protein_names) != n:
            errors.append(
                f"len(images)={n} != len(protein_names)={len(protein_names)}"
            )
        if cell_line_names is not None:
            cell_line_names = list(cell_line_names)
            if len(cell_line_names) != n:
                errors.append(
                    f"len(images)={n} != len(cell_line_names)={len(cell_line_names)}"
                )
        else:
            cell_line_names = [None] * n

        for i, img in enumerate(images):
            try:
                _native_image(img)
                from .data.preprocessing import _normalize_image_range
                _normalize_image_range(img, input_range=input_range, bit_depth=bit_depth)
            except (ValueError, TypeError) as exc:
                errors.append(f"images[{i}]: {exc}")

        resolved_proteins: List[Optional[str]] = []
        for i, name in enumerate(protein_names[:n]):
            try:
                resolved_proteins.append(self._resolve_protein_name(name))
            except (KeyError, ValueError, TypeError) as exc:
                errors.append(f"protein_names[{i}]: {exc}")
                resolved_proteins.append(None)

        _cl_lower = {k.lower(): k for k in self.cellline_map}
        resolved_cell_lines: List[Optional[str]] = []
        for i, name in enumerate(cell_line_names[:n]):
            if name is not None and (not isinstance(name, str) or not name.strip()):
                errors.append(f"cell_line_names[{i}]: expected a nonempty string or None")
                resolved_cell_lines.append(None)
                continue
            if name is None or name in self.cellline_map:
                resolved_cell_lines.append(name)
            else:
                corrected = _resolve_cell_line(name, self.cellline_map, _cl_lower)
                if corrected is not None:
                    warns.append(
                        f"cell_line_names[{i}]: '{name}' will be auto-corrected to '{corrected}'."
                    )
                resolved_cell_lines.append(corrected)

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warns,
            "resolved_proteins": resolved_proteins,
            "resolved_cell_lines": resolved_cell_lines,
        }

    def summary(self) -> str:
        """Return a human-readable model summary."""
        n_params = sum(p.numel() for p in self.model.parameters())
        lines = [
            "Model Summary",
            f"  Parameters:    {n_params:,}",
            f"  Proteins:      {len(self.protein_map):,}",
            f"  Cell lines:    {len(self.cellline_map):,}",
            f"  Device:        {self.device}",
            f"  Dtype:         {self.dtype}",
            f"  Checkpoint:    {self.checkpoint_dir}",
        ]
        return "\n".join(lines)

    def __repr__(self):
        loaded = "loaded" if self._model is not None else "not loaded"
        return f"Model(checkpoint='{self.checkpoint_dir}', {loaded})"

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    def _load_model(self, use_ema=False, for_training=False):
        # Inference uses the EMA weights (unet_ema/) by default; the released
        # checkpoint ships them next to the raw training weights (unet/), which
        # are the fallback. Checkpoints written by save() or fine-tuning record
        # their own choice in proticelli_checkpoint.json, which takes precedence
        # unless EMA weights are requested explicitly. Fine-tuning prefers the
        # raw training weights.
        preferred = "unet" if for_training else "unet_ema"
        metadata_path = self.checkpoint_dir / "proticelli_checkpoint.json"
        if not use_ema and not for_training and metadata_path.is_file():
            with metadata_path.open(encoding="utf-8") as handle:
                preferred = json.load(handle).get("inference_subfolder", preferred)
            if preferred not in ("unet", "unet_ema"):
                raise ValueError(f"Invalid inference subfolder in {metadata_path}")
        choices = (preferred, "unet" if preferred == "unet_ema" else "unet_ema")
        subfolder = next((name for name in choices if (self.checkpoint_dir / name).is_dir()), None)
        if subfolder is None:
            raise FileNotFoundError(
                f"No inference weights in {self.checkpoint_dir}: expected unet/ or unet_ema/. "
                "Download checkpoints or supply a trained checkpoint_dir."
            )
        from .models.dit import DiTTransformer2DModel

        load_options = {}
        config_path = self.checkpoint_dir / subfolder / "config.json"
        if config_path.is_file():
            with config_path.open(encoding="utf-8") as handle:
                saved_config = json.load(handle)
            if (saved_config.get("norm_type") == "ada_norm_zero"
                    and "legacy_discrete_capacity" not in saved_config
                    and saved_config.get("num_embeds_ada_norm", 1000)
                    and saved_config.get("num_embeds_ada_norm", 1000)
                    < saved_config.get("num_protein_labels", 13349)):
                load_options["legacy_discrete_capacity"] = True
        self._model = DiTTransformer2DModel.from_pretrained(
            str(self.checkpoint_dir), subfolder=subfolder, **load_options
        )

        self._model.to(self.device, dtype=self.dtype)
        self._model.eval()
        self._model.requires_grad_(False)
        self._loaded_ema_model = self._model if subfolder == "unet_ema" else None

    def _load_vae(self):
        from diffusers import AutoencoderKL

        self._vae = AutoencoderKL.from_pretrained(str(self.vae_dir))
        self._vae.to(self.device, dtype=self.dtype)
        self._vae.eval()
        self._vae.requires_grad_(False)

    def _load_scheduler(self):
        from .schedulers.edm_scheduler import create_edm_scheduler
        from .config.default_config import EDM_CONFIG

        self._scheduler = create_edm_scheduler(
            sigma_min=EDM_CONFIG["SIGMA_MIN"],
            sigma_max=EDM_CONFIG["SIGMA_MAX"],
            sigma_data=EDM_CONFIG["SIGMA_DATA"],
            num_train_timesteps=1000,
            prediction_type="sample",
        )
        self._scheduler.sigmas = self._scheduler.sigmas.to(self.device)

    def _resolve_protein_name(self, name: str) -> str:
        """Return the protein_map key that matches ``name``.

        Matching rules (in priority order):
        1. Exact match — ``name`` is itself a key.
        2. Partial match — ``name`` is one of the comma-separated tokens in a key.
           When multiple keys match, the one with the fewest tokens (most specific
           antibody) is chosen. If there is still a tie, a KeyError is raised
           asking the user to pass the full key.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Protein names must be nonempty strings")
        if name in self.protein_map:
            return name

        matches = [
            key for key in self.protein_map
            if name in [token.strip() for token in key.split(",")]
        ]
        if not matches:
            _lower_keys = {k.lower(): k for k in self.protein_map}
            _lower_hits = difflib.get_close_matches(
                name.lower(), _lower_keys.keys(), n=5, cutoff=0.6
            )
            suggestions = [_lower_keys[h] for h in _lower_hits]
            hint = (
                f" Did you mean: {', '.join(repr(s) for s in suggestions)}?"
                if suggestions
                else " Use model.available_proteins to browse valid names."
            )
            raise KeyError(
                f"Protein '{name}' not found in vocabulary "
                f"({len(self.protein_map):,} proteins available).{hint}"
            )
        if len(matches) == 1:
            return matches[0]

        # Prefer the key with the fewest comma-separated tokens (most specific).
        min_len = min(len(k.split(",")) for k in matches)
        shortest = [k for k in matches if len(k.split(",")) == min_len]
        if len(shortest) == 1:
            return shortest[0]

        candidates = "\n".join(f"  '{k}'" for k in shortest)
        raise KeyError(
            f"Protein '{name}' is ambiguous — multiple keys have the same specificity:\n"
            f"{candidates}\n"
            f"Please pass the full key string instead."
        )

    def _resolve_map(self, src, default_filename: str) -> dict:
        if isinstance(src, dict):
            return src
        if src is not None:
            path = Path(src)
            if not path.exists():
                raise FileNotFoundError(f"Label map not found at {path}")
            with open(path, "rb") as f:
                return pickle.load(f)

        # A saved checkpoint's embeddings and vocabulary must travel together.
        candidates = [
            self.checkpoint_dir / default_filename,
            self.checkpoint_dir.parent / default_filename,
            _PACKAGE_DIR / "data" / default_filename,
        ]
        for path in candidates:
            if path.exists():
                with open(path, "rb") as f:
                    return pickle.load(f)

        raise FileNotFoundError(
            f"Label map '{default_filename}' not found. Searched:\n"
            + "\n".join(f"  - {p}" for p in candidates)
            + "\nProvide it via the constructor argument."
        )

    def _generator(self, seed):
        if seed is None:
            return None
        device = "cpu" if self.device.type == "mps" else self.device
        return torch.Generator(device=device).manual_seed(int(seed))

    def _preprocess_image(self, img: np.ndarray, *, input_range="auto", bit_depth=None) -> torch.Tensor:
        """Create [3,H,W] conditioning; preserve already normalized intensities."""
        from .data.preprocessing import _normalize_image_range
        img = _normalize_image_range(img, input_range=input_range, bit_depth=bit_depth)
        if img.shape[2] == 4:
            # 4-channel TIFF: use channels 0, 2, 3 as conditioning
            img = img[:, :, [0, 2, 3]]
        elif img.shape[2] == 3:
            pass
        else:
            raise ValueError(
                f"Expected 3 or 4 channels, got {img.shape[2]}"
            )

        # To tensor [C, H, W]
        tensor = torch.from_numpy(img).permute(2, 0, 1).float()
        return tensor

    @torch.no_grad()
    def _decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latent tensor to images. Returns [B, 1, H, W] in [0, 1.3]."""
        vae = self.vae
        prev_dtype = vae.dtype
        vae.to(torch.float32)

        decoded_all = []
        try:
            for i in range(latents.shape[0]):
                sample = latents[i, :16, :, :].unsqueeze(0).to(torch.float32)
                sample = sample * 4 / vae.config.scaling_factor
                decoded = vae.decode(sample).sample
                decoded = (decoded / 2 + 0.5).clamp(0, _DECODED_VALUE_MAX)
                decoded = decoded.mean(dim=1, keepdim=True)
                decoded_all.append(decoded.squeeze(0))
        finally:
            vae.to(prev_dtype)
        return torch.stack(decoded_all)


def _parse_dtype(s: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }[s]


def _resolve_cell_line(name: str, cl_map: dict, cl_lower: dict) -> Optional[str]:
    """Return the cl_map key matching name via 3-pass correction, or None if new.

    Pass 1 — case-insensitive exact match (e.g. 'hela' → 'HeLa').
    Pass 2 — case-sensitive fuzzy match (e.g. 'A431' → 'A-431').
    Pass 3 — case-insensitive fuzzy match (e.g. 'caco2' → 'CACO-2').
    Returns None for genuinely new/unseen cell lines.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Cell line names must be nonempty strings")
    if name.lower() in cl_lower:
        return cl_lower[name.lower()]

    suggestions = difflib.get_close_matches(name, cl_map.keys(), n=1, cutoff=0.75)
    if suggestions:
        return suggestions[0]

    lower_suggestions = difflib.get_close_matches(
        name.lower(), cl_lower.keys(), n=1, cutoff=0.75
    )
    if lower_suggestions:
        return cl_lower[lower_suggestions[0]]

    return None
