"""Consensus background estimation for multi-channel fluorescence images.

Used by :class:`proticelli.data.BackgroundSubtractor`; the functions here work on one image laid out as
``[C, H, W]`` raw counts (0 = no signal).

1. **Background is where no channel has signal.** Cells are detected in every channel against its current
   background estimate (hysteresis on the smoothed image: connected regions above ``K_GROW`` noise widths
   that contain a seed above ``K_DETECT`` widths). A pixel is background only if no channel detects
   anything there, so cytoplasm that is dim in one stain but visible in another never counts as background.
   Thresholds assume pixel noise that is independent between pixels (raw camera counts); on resampled,
   deconvolved or denoised images detection is more sensitive and the estimate errs low (conservative).
2. **Level and noise from the background pixels only.** Per block, the level is the sigma-clipped median
   of the background pixels (the background mean, not a low percentile). Detection and estimation are
   iterated, starting from the mode of each block's values. Blocks far above their neighbours (cells that
   passed for background) are replaced by the neighbourhood median.
3. **The shape is chosen by the data.** Constant, plane, quadratic or a block mesh (bilinear, continued to
   the field edge), chosen by checkerboard cross-validation over the background blocks. A shape with more
   freedom is allowed only when background covers enough of the field to support it.
4. **Bounds against over-subtraction.** The background is capped at the highest background actually
   observed (per block, the 99th percentile of the smoothed background pixels plus 3 noise widths), at each
   block's darkest 1 % plus 3 background spreads, and its lowest point at the image's 1st percentile plus 3
   spreads (exact zeros cut off from the other values, i.e. dead pixels, are left out of these
   percentiles). If the background blocks disagree but no surface may be fitted, the lowest block is used.
   With less than 2 % of the field visible as background, when no block holds enough of it, or when the
   "background" pixels show texture rather than noise (cells covering the whole field; also heavily
   smoothed images), the channel's 2nd percentile is used.
5. **Nothing may lie clearly below the background.** If coherent regions do (``BELOW_SHARE`` of the
   field), the estimate is too high there. Regions spread across the field, or found while the background
   blocks disagree far beyond noise, are the real background, i.e. gaps between confluent cells that passed
   for background: the background is re-estimated from them. When another channel of the image calls for
   it (gaps are gaps in every channel), a lower spread or a contaminated surface suffices in a channel, and
   then a single region below (``MIN_AREA``) is enough. Isolated regions lower the surface only where the
   background blocks themselves lie below it (a misfit); dark debris the blocks do not confirm is left alone
   by this step (the percentile bounds of section 4 may still lower the estimate around it). Only a
   re-estimate replaces the first estimate; otherwise this step only lowers the background.
6. **Already-black channels are left alone.** A channel with at least ``zero_fraction`` exact zeros has had
   its background removed upstream (or is clipped at 0) and gets background 0. It still helps to find
   cells: pixels above its own floor count as signal, unless that marks most of the field.

Quantized values (integer counts, or counts rescaled by a constant) are dithered by +-half a step
(deterministically) before estimating, because ties bias modes, medians and MADs at low counts. The
parameters below were set on a semi-synthetic benchmark with known backgrounds (HPA cells plus offsets,
gradients, vignetting, haze and glow; Poisson and read noise; integer and float counts; bright and dim)
and on stress cases (blank fields, sparse to confluent cells, padding, dead pixels, dark debris).
Background structure smaller than a few blocks (e.g. a compact glow) cannot be told from cells and is left
in place, while dark background structure finer than the blocks (a field-stop edge, a dust shadow that
belongs to the background) is over-subtracted there. A smaller ``block`` follows finer structure, but blocks
should stay larger than the cells, or confluent fields are no longer recognized. See the README's limits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

MODELS = ("constant", "plane", "quadratic", "mesh")          # in order of freedom
_DEGREE = {"constant": 0, "plane": 1, "quadratic": 2}
# Spread of support each surface needs: (share of blocks holding background, quadrants holding background).
_SUPPORT = {"plane": (0.15, 2), "quadratic": (0.30, 4), "mesh": (0.50, 4)}
MAD_TO_SIGMA = 1.4826

# Detection
SMOOTH_SIGMA = 1.0          # px, Gaussian smoothing before detection
WHITE_NOISE_GAIN = 1.0 / (2 * np.sqrt(np.pi) * SMOOTH_SIGMA)   # its noise reduction for independent pixel noise
K_DETECT = 4.0              # seed level, in smoothed-noise widths
K_GROW = 2.5                # growth level, in smoothed-noise widths
MIN_AREA = 20               # px, smallest detected region
N_ITER = 3                  # detection / estimation rounds
BLACK_MARK_SHARE = 0.5      # an already-black channel marking more of the field than this is not used to detect
# Estimation
MIN_BLOCK_PIXELS = 64       # background pixels a block needs to count as observed
MIN_BACKGROUND = 0.02       # below this share of background pixels, fall back to the channel's percentile
SCARCE_PERCENTILE = 2.0     # that fallback
SPIKE_SIGMAS = 3.0          # a block this far above its 3 x 3 neighbourhood median is replaced by it
TEXTURE_RATIO = 3.0         # residual variance at an 8-px over a 2-px lag above which "background" is texture
CV_GAIN = 0.2               # a more complex surface must cut the held-out RMS error by this share
# Bounds
CAP_SIGMAS = 3.0            # allowance above the bound percentiles, in noise widths
CAP_PERCENTILE = 1.0        # per-block and image percentile of the local cap and the anchor
OBSERVED_PERCENTILE = 99.0  # per-block percentile of smoothed background pixels that caps the background
# Final check
BELOW_SHARE = 0.005         # share of the field clearly below the background that triggers the final check
SPREAD_SHARE = 0.25         # share of observed blocks holding such regions from which they count as the background
CONTAMINATED = 10.0         # held-out block error of the chosen surface, in block-noise widths, that marks
                            # cells among the background blocks
REFIT_ROUNDS = 4            # re-estimates from the regions below, at most
JOINT_SPREAD_SHARE = 0.125  # when another channel calls for a re-estimate, the spread that suffices in this one


def default_block(h: int, w: int) -> int:
    """Block size (px) of the mesh and of the local bounds: the shorter side / 8, at least 32."""
    return max(32, min(h, w) // 8)


def _half_sample_mode(values: np.ndarray, max_n: int = 20_000) -> float:
    """Half-sample mode (Bickel and Fruehwirth 2006): repeatedly keep the densest half of the sorted data."""
    x = np.asarray(values, np.float64).ravel()
    if x.size == 0:
        return 0.0
    if x.size > max_n:
        x = np.random.default_rng(0).choice(x, max_n, replace=False)
    x = np.sort(x)
    while x.size > 3:
        half = (x.size + 1) // 2
        i = int(np.argmin(x[half - 1:] - x[: x.size - half + 1]))
        x = x[i:i + half]
    return float(np.median(x))


def _clipped_stats(values: np.ndarray, k: float = 3.0, n_iter: int = 5) -> tuple[float, float]:
    """Sigma-clipped median and robust standard deviation (MAD_TO_SIGMA x MAD)."""
    v = np.asarray(values, np.float64).ravel()
    if v.size == 0:
        return 0.0, 0.0
    m = float(np.median(v))
    s = MAD_TO_SIGMA * float(np.median(np.abs(v - m)))
    for _ in range(n_iter):
        if s <= 0:
            break
        keep = np.abs(v - m) < k * s
        if keep.all():
            break
        v = v[keep]
        m = float(np.median(v))
        s = MAD_TO_SIGMA * float(np.median(np.abs(v - m)))
    return m, s


def _left_sigma(values: np.ndarray, centre: float) -> float:
    """Noise width from the part of the background peak below its centre (cells only add signal above)."""
    d = centre - values[values <= centre]
    return float(np.median(d)) * MAD_TO_SIGMA if d.size >= 10 else 0.0


def _hysteresis(excess: np.ndarray, low, high) -> np.ndarray:
    """Connected regions above ``low`` that contain a pixel above ``high`` and cover ``MIN_AREA`` px."""
    candidate = excess > low
    if not candidate.any():
        return candidate
    labels, n = ndimage.label(candidate)
    keep = np.zeros(n + 1, bool)
    keep[labels[excess > high]] = True
    keep &= np.bincount(labels.ravel(), minlength=n + 1) >= MIN_AREA
    keep[0] = False
    return keep[labels]


def _block_edges(shape: tuple[int, int], block: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    ny, nx = max(1, round(h / block)), max(1, round(w / block))
    return np.linspace(0, h, ny + 1).round().astype(int), np.linspace(0, w, nx + 1).round().astype(int)


def _blocks(edges):
    ey, ex = edges
    for i in range(len(ey) - 1):
        for j in range(len(ex) - 1):
            yield i, j, (slice(ey[i], ey[i + 1]), slice(ex[j], ex[j + 1]))


def _centres(edges) -> tuple[np.ndarray, np.ndarray]:
    ey, ex = edges
    return (ey[:-1] + ey[1:]) / 2 - 0.5, (ex[:-1] + ex[1:]) / 2 - 0.5


def _grid_shape(edges) -> tuple[int, int]:
    return len(edges[0]) - 1, len(edges[1]) - 1


def _fill_nan(grid: np.ndarray) -> np.ndarray:
    """Fill NaN blocks from the nearest filled block (all NaN gives zeros)."""
    nan = np.isnan(grid)
    if not nan.any():
        return grid
    if nan.all():
        return np.zeros_like(grid)
    idx = ndimage.distance_transform_edt(nan, return_distances=False, return_indices=True)
    return grid[tuple(idx)]


def _interp_matrix(n: int, centres: np.ndarray, extrapolate: bool) -> np.ndarray:
    """(n, len(centres)) weights of linear interpolation at pixel positions 0 .. n-1; beyond the outer centres
    the values are held constant or, with ``extrapolate``, continued linearly."""
    m = centres.size
    weights = np.zeros((n, m), np.float32)
    if m == 1:
        weights[:, 0] = 1.0
        return weights
    q = np.arange(n, dtype=np.float64)
    idx = np.clip(np.searchsorted(centres, q) - 1, 0, m - 2)
    t = (q - centres[idx]) / (centres[idx + 1] - centres[idx])
    if not extrapolate:
        t = np.clip(t, 0.0, 1.0)
    rows = np.arange(n)
    weights[rows, idx] = 1.0 - t
    weights[rows, idx + 1] = t
    return weights


def _upsample(grid: np.ndarray, edges, shape: tuple[int, int], extrapolate: bool = False) -> np.ndarray:
    """Bilinear interpolation (float32) of block values placed at block centres."""
    cy, cx = _centres(edges)
    wy = _interp_matrix(shape[0], cy, extrapolate)
    wx = _interp_matrix(shape[1], cx, extrapolate)
    return wy @ np.asarray(grid, np.float32) @ wx.T


def _despike(grid: np.ndarray, noise: float) -> np.ndarray:
    """Fill NaN blocks and replace blocks far above their 3 x 3 neighbourhood median (cells that passed for
    background) by that median. Blocks below their neighbours (a darker corner) are kept."""
    full = _fill_nan(grid)
    if full.size < 3:
        return full
    med = ndimage.median_filter(full, size=3, mode="nearest")
    dev = (full - med)[~np.isnan(grid)]
    tol = SPIKE_SIGMAS * max(MAD_TO_SIGMA * float(np.median(np.abs(dev))) if dev.size else 0.0, noise, 1e-6)
    return np.where(full > med + tol, med, full)


def _block_stats(values: np.ndarray, mask: np.ndarray, edges, ref: np.ndarray | None = None):
    """Per block with ``MIN_BLOCK_PIXELS`` mask pixels: clipped median of ``values`` and clipped noise width
    of ``values - ref`` (NaN elsewhere)."""
    grid = np.full(_grid_shape(edges), np.nan)
    noise = grid.copy()
    for i, j, sl in _blocks(edges):
        sel = mask[sl]
        if sel.sum() >= MIN_BLOCK_PIXELS:
            v = values[sl][sel]
            grid[i, j], noise[i, j] = _clipped_stats(v)
            if ref is not None:
                noise[i, j] = _clipped_stats(v - ref[sl][sel])[1]
    return grid, noise


def _block_percentile(values: np.ndarray, mask: np.ndarray, edges, q: float, min_pixels: int = 1):
    grid = np.full(_grid_shape(edges), np.nan)
    for i, j, sl in _blocks(edges):
        sel = mask[sl]
        if sel.sum() >= min_pixels:
            grid[i, j] = np.percentile(values[sl][sel], q)
    return grid


def _initial_grids(values: np.ndarray, valid: np.ndarray, edges) -> tuple[np.ndarray, np.ndarray]:
    """Starting level and noise per block: the mode of the block's values (the background peak, narrower than
    any cell population) and the width of the peak below it; blocks far above the others (cell-dominated)
    are dropped."""
    lev = np.full(_grid_shape(edges), np.nan)
    sig = lev.copy()
    for i, j, sl in _blocks(edges):
        v = values[sl][valid[sl]]
        if v.size < 16:
            continue
        lev[i, j] = _half_sample_mode(v)
        sig[i, j] = _left_sigma(v, lev[i, j]) or _clipped_stats(v[v <= np.median(v)])[1]
    if np.isnan(lev).all():
        return np.zeros(lev.shape), np.full(lev.shape, 1e-6)
    med = np.nanmedian(lev)
    spread = max(MAD_TO_SIGMA * np.nanmedian(np.abs(lev - med)), np.nanmedian(sig), 1e-6)
    lev[lev > med + 3 * spread] = np.nan
    sig = ndimage.median_filter(_fill_nan(sig), size=3, mode="nearest")
    return ndimage.median_filter(_fill_nan(lev), size=3, mode="nearest"), np.maximum(sig, 1e-6)


def _smooth(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Gaussian smoothing of every channel that only averages valid pixels (0 outside ``valid``)."""
    sigma = (0, SMOOTH_SIGMA, SMOOTH_SIGMA)
    if valid.all():
        return ndimage.gaussian_filter(x, sigma)
    weight = ndimage.gaussian_filter(valid.astype(np.float32), SMOOTH_SIGMA)
    out = ndimage.gaussian_filter(np.where(valid, x, np.float32(0)), sigma)
    out /= np.maximum(weight, 1e-6)
    out[:, ~valid] = 0.0
    return out


def _quantum(values: np.ndarray) -> float:
    """Step of the value lattice if the values are quantized, else 0: for integer counts, the gcd of the level
    spacings in the lower half of the values (1 for raw counts); for counts rescaled by a constant, the step
    found among the lower half (the background end), which must hold at least 3 levels spaced well above
    float32 rounding."""
    v = values.ravel()[:: max(1, values.size // 100_000)].astype(np.float64)
    if v.size == 0:
        return 0.0
    if np.array_equal(v, np.round(v)):                        # integer counts: the gcd of the level spacings
        levels = np.unique(v[v <= np.median(v)])
        # spacings must fit int64; at that scale a unit step is irrelevant anyway
        if levels.size < 3 or np.abs(levels).max() >= 2.0 ** 62:
            return 1.0
        step = int(np.gcd.reduce(np.diff(levels.astype(np.int64))))
        return float(max(step, 1))
    low = v[v <= np.median(v)]
    levels = np.unique(low)
    if levels.size < 3:
        return 0.0
    step = float(np.min(np.diff(levels)))
    if step <= 16 * np.finfo(np.float32).eps * float(np.max(np.abs(levels))):
        return 0.0                                            # float rounding, not a lattice
    span = float(levels[-1] - levels[0])
    step = span / round(span / step)                          # the exact step over the lower range
    r = (low - levels[0]) / step
    return step if np.all(np.abs(r - np.round(r)) < 0.02) else 0.0


def _outlier_zeros(xk: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Mask of the pixels to use in percentile bounds: all, unless the channel's exact zeros are cut off from
    the rest of its values by a gap (dead or masked pixels), in which case the zeros are left out. Zeros that
    continue the distribution (low counts) are kept."""
    pos = v[v > 0]
    if pos.size == 0 or pos.size == v.size or np.percentile(pos, 0.1) <= 0.25 * np.median(v):
        return np.ones(xk.shape, bool)
    return xk != 0


def _lag_ratio(residual: np.ndarray, mask: np.ndarray) -> float:
    """Robust variance of residual differences at an 8-px lag over that at a 2-px lag, between mask pixels.

    About 1 for noise (white, or correlated over a pixel or two as after resampling); clearly above 1 for
    texture, i.e. when the "background" pixels are cells covering the whole field."""
    def lag_var(lag):
        out = []
        for a, b, ma, mb in ((residual[:, :-lag], residual[:, lag:], mask[:, :-lag], mask[:, lag:]),
                             (residual[:-lag], residual[lag:], mask[:-lag], mask[lag:])):
            d = (a - b)[ma & mb]
            if d.size >= 100:
                out.append((MAD_TO_SIGMA * float(np.median(np.abs(d - np.median(d))))) ** 2)
        return float(np.mean(out)) if out else np.nan
    near, far = lag_var(2), lag_var(8)
    return far / near if near > 0 and np.isfinite(far) else 1.0


def _poly_terms(degree: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]


def _poly_fit(ys, xs, vals, shape, degree, n_iter: int = 4) -> np.ndarray:
    """Least-squares polynomial surface in u, v in [-1, 1], refitted after 3-sigma clipping of residuals.
    With too few points for the degree, only the constant term (the median) is fitted."""
    h, w = shape
    u = 2 * xs / max(w - 1, 1) - 1
    v = 2 * ys / max(h - 1, 1) - 1
    A = np.stack([u ** i * v ** j for i, j in _poly_terms(degree)], axis=1)
    coef = np.zeros(A.shape[1])
    coef[0] = float(np.median(vals)) if vals.size else 0.0
    keep = np.ones(vals.size, bool)
    for _ in range(n_iter):
        if keep.sum() < 3 * A.shape[1]:
            break
        coef = np.linalg.lstsq(A[keep], vals[keep], rcond=None)[0]
        r = vals - A @ coef
        sd = MAD_TO_SIGMA * float(np.median(np.abs(r[keep] - np.median(r[keep]))))
        if sd <= 0:
            break
        new = np.abs(r) < 3 * sd
        if np.array_equal(new, keep):
            break
        keep = new
    return coef


def _poly_eval(coef, shape, degree, ys=None, xs=None) -> np.ndarray:
    h, w = shape
    if ys is None:
        v = (2 * np.arange(h) / max(h - 1, 1) - 1)[:, None]
        u = (2 * np.arange(w) / max(w - 1, 1) - 1)[None, :]
    else:
        v, u = 2 * ys / max(h - 1, 1) - 1, 2 * xs / max(w - 1, 1) - 1
    out = sum(c * u ** i * v ** j for c, (i, j) in zip(coef, _poly_terms(degree)))
    return np.broadcast_to(np.asarray(out, np.float32), (h, w)) if ys is None else out


def _mesh_predict(grid: np.ndarray, train: np.ndarray, ti: np.ndarray, tj: np.ndarray) -> np.ndarray:
    """Held-out block values predicted from training neighbours as the mesh does: the mean of opposite
    neighbours along each axis where both exist, else the mean of the neighbours available."""
    gy, gx = grid.shape
    g = np.where(train, grid, np.nan)
    pred = np.full(ti.size, np.nan)
    for n, (i, j) in enumerate(zip(ti, tj)):
        axes, near = [], []
        for (a, b), (c, d) in (((i - 1, j), (i + 1, j)), ((i, j - 1), (i, j + 1))):
            pair = [g[p] for p in ((a, b), (c, d)) if 0 <= p[0] < gy and 0 <= p[1] < gx and not np.isnan(g[p])]
            near += pair
            if len(pair) == 2:
                axes.append(0.5 * (pair[0] + pair[1]))
        if axes or near:
            pred[n] = np.mean(axes) if axes else np.mean(near)
    return pred


def _select_surface(x, bg, grid, mesh_grid, edges, noise, model, rng) -> tuple[str, np.ndarray, dict[str, Any]]:
    """Fit the requested model, or with ``model="auto"`` choose one by checkerboard cross-validation."""
    shape = x.shape
    filled = ~np.isnan(grid)
    gy, gx = grid.shape
    if gy >= 2 and gx >= 2:
        quadrants = (filled[:gy // 2, :gx // 2], filled[:gy // 2, gx // 2:], filled[gy // 2:, :gx // 2],
                     filled[gy // 2:, gx // 2:])
    else:                                                   # a 1-row or 1-column grid has two halves at most
        flat = filled.ravel()
        quadrants = (flat[:flat.size // 2], flat[flat.size // 2:]) if flat.size >= 2 else (flat,)
    n_quadrants = sum(bool(q.any()) for q in quadrants)
    info: dict[str, Any] = dict(filled_blocks=float(filled.mean()), quadrants_with_background=n_quadrants,
                                conservative_constant=False)
    block_noise = noise / np.sqrt(MIN_BLOCK_PIXELS)
    ys_all, xs_all = np.nonzero(bg)

    def sample(mask_flat=None, n=40_000):
        ys, xs = (ys_all, xs_all) if mask_flat is None else (ys_all[mask_flat], xs_all[mask_flat])
        if ys.size > n:
            pick = rng.choice(ys.size, n, replace=False)
            ys, xs = ys[pick], xs[pick]
        return ys, xs

    def fit(name):
        if name == "mesh":
            return _upsample(mesh_grid, edges, shape, extrapolate=True)
        ys, xs = sample()
        vals = x[ys, xs].astype(np.float64)
        if name == "constant":
            return np.full(shape, _clipped_stats(vals)[0], np.float32)
        return _poly_eval(_poly_fit(ys, xs, vals, shape, _DEGREE[name]), shape, _DEGREE[name])

    def constant():
        # If the observed background blocks disagree by more than noise (a gradient that may not be
        # modelled), the lowest block under-subtracts the bright side instead of over-subtracting the dark.
        if filled.sum() >= 2 and np.nanmax(grid) - np.nanmin(grid) > 4 * block_noise + 0.5 * noise:
            info["conservative_constant"] = True
            return np.full(shape, float(np.nanmin(grid)), np.float32)
        return fit("constant")

    supported = ["constant"] + [m for m, (share, quads) in _SUPPORT.items()
                                if filled.mean() >= share and n_quadrants >= quads and filled.sum() >= 4]
    # The conservative constant is for fields where a gradient cannot be tested (no surface supported). A
    # requested constant is the plain level; a requested surface without support gets the conservative one.
    if model == "constant":
        return "constant", fit("constant"), info
    if model != "auto":
        return (model, fit(model), info) if model in supported[1:] else ("constant", constant(), info)
    if len(supported) == 1:
        return "constant", constant(), info

    cy, cx = _centres(edges)
    ii, jj = np.indices(grid.shape)
    parity_of_block = (ii + jj) % 2
    ey, ex = edges
    by = np.searchsorted(ey, ys_all, side="right") - 1
    bx = np.searchsorted(ex, xs_all, side="right") - 1
    parity_px = parity_of_block[by, bx]
    errors = {m: [] for m in supported}
    for parity in (0, 1):
        test = filled & (parity_of_block == parity)
        train = filled & ~test
        if test.sum() < 2 or train.sum() < 2:
            return "constant", constant(), info
        ti, tj = np.nonzero(test)
        ys, xs = sample(parity_px != parity)
        vals = x[ys, xs].astype(np.float64)
        for m in supported:
            if m == "mesh":
                pred = _mesh_predict(grid, train, ti, tj)
            elif m == "constant":
                pred = np.full(ti.size, _clipped_stats(vals)[0])
            else:
                coef = _poly_fit(ys, xs, vals, shape, _DEGREE[m])
                pred = _poly_eval(coef, shape, _DEGREE[m], ys=cy[ti], xs=cx[tj])
            errors[m].append(grid[ti, tj] - pred)
    rms = {}
    for m, e in errors.items():
        e = np.concatenate(e)
        rms[m] = float(np.sqrt(np.nanmean(e ** 2))) if np.isfinite(e).any() else np.inf
    info.update({f"cv_rms_{m}": r for m, r in rms.items()})
    best = "constant"
    for m in supported[1:]:
        if rms[m] < (1 - CV_GAIN) * rms[best]:
            best = m
    if best != "constant":
        surface = fit(best)
        lo, hi = np.percentile(surface, [1, 99])
        if hi - lo > max(3 * block_noise, 0.5 * noise):
            return best, surface, info
    return "constant", fit("constant"), info              # cross-validation found no gradient worth modelling


def _bounded_surface(xk, smk, unit_map, bg, valid, nonzero, edges, noise, spread, model, rng):
    """Model selection on the background pixels ``bg`` and the bounds of section 4."""
    grid, _ = _block_stats(xk, bg, edges)
    mesh_grid = _despike(grid, noise / np.sqrt(MIN_BLOCK_PIXELS))
    name, surface, info = _select_surface(xk, bg, grid, mesh_grid, edges, noise, model, rng)
    info["model"] = name
    ref = valid & nonzero
    if not ref.any():
        ref = valid
    cap = _upsample(_fill_nan(_block_percentile(xk, ref, edges, CAP_PERCENTILE)), edges, xk.shape) + CAP_SIGMAS * spread
    if not np.isnan(grid).all():          # never above the highest background actually observed
        unit_grid = _block_percentile(unit_map, bg, edges, 50.0, MIN_BLOCK_PIXELS)
        observed = _block_percentile(smk, bg, edges, OBSERVED_PERCENTILE, MIN_BLOCK_PIXELS)
        cap = np.minimum(cap, float(np.nanmax(observed + CAP_SIGMAS * unit_grid)))
    anchor = float(np.percentile(xk[ref], CAP_PERCENTILE)) + CAP_SIGMAS * spread
    shift = max(0.0, float(surface[valid].min()) - anchor)
    surface = surface - shift
    info.update(anchor_shift=shift, capped_fraction=float((surface > cap)[valid].mean()))
    return np.clip(np.minimum(surface, cap), 0.0, None).astype(np.float32), info, grid


def _below_mask(background, smk, unit_map, valid):
    excess = np.where(valid, background - smk, -np.inf)       # invalid pixels neither seed nor connect regions
    return _hysteresis(excess, K_GROW * unit_map, K_DETECT * unit_map)


def _below_state(background, smk, unit_map, valid, edges, grid, noise, info):
    """Regions clearly below the background, the blocks holding them, their spread over the observed blocks,
    whether they call for a re-estimate (spread across the field, or a surface contaminated by cells), and
    whether the surface is contaminated."""
    below = _below_mask(background, smk, unit_map, valid)
    hit = np.zeros(_grid_shape(edges), bool)
    for i, j, sl in _blocks(edges):
        hit[i, j] = below[sl].sum() >= MIN_AREA
    filled = ~np.isnan(grid)
    spread = float((hit & filled).sum() / max(int(filled.sum()), 1))
    block_noise = noise / np.sqrt(MIN_BLOCK_PIXELS)
    contaminated = info.get(f"cv_rms_{info.get('model')}", 0.0) > CONTAMINATED * max(block_noise, 1e-6)
    enough = below.sum() >= BELOW_SHARE * max(int(valid.sum()), 1)
    return below, hit, spread, bool(enough and (spread >= SPREAD_SHARE or contaminated)), bool(contaminated)


def _final_check(background, smk, unit_map, valid, edges, grid, noise, refit, info, joint_refit):
    """Section 5: lower the background where coherent regions lie clearly below it.

    ``joint_refit`` is True when the regions below call for a re-estimate in any channel of the image (gaps
    between confluent cells are gaps in every channel). A channel is then re-estimated from its own regions
    below too if they are spread over ``JOINT_SPREAD_SHARE`` of its observed blocks or its surface is
    contaminated by cells; ``MIN_AREA`` pixels below then suffice (``BELOW_SHARE`` is waived), which errs
    towards leaving background."""
    n_valid = max(int(valid.sum()), 1)
    out = background
    below, hit, spread, refit_needed, contaminated = _below_state(out, smk, unit_map, valid, edges, grid, noise,
                                                                  info)
    info.update(below_fraction=float(below.sum() / n_valid), below_spread=spread, adjustment=None)
    joins = joint_refit and (spread >= JOINT_SPREAD_SHARE or contaminated) and below.sum() >= MIN_AREA
    if below.sum() < BELOW_SHARE * n_valid and not joins:
        return out
    if refit_needed or joins:
        for round_ in range(REFIT_ROUNDS):
            new, refit_info = refit(below)
            info.update(adjustment="refit_below", initial_model=info.get("initial_model", info["model"]),
                        model=refit_info["model"])
            # The first estimate sat on cells: the re-estimate replaces it; later rounds only lower it.
            out = new if round_ == 0 else np.minimum(new, out)
            below = _below_mask(out, smk, unit_map, valid)
            if below.sum() < BELOW_SHARE * n_valid:
                break
        return out
    # Isolated regions: where the background blocks themselves lie below the surface (a misfit), lower the
    # surface to them throughout those blocks; regions the blocks do not confirm (dark debris) are left alone.
    block_noise = noise / np.sqrt(MIN_BLOCK_PIXELS)
    mesh = _upsample(_despike(grid, block_noise), edges, out.shape, extrapolate=True)
    weight = np.clip(2 * _upsample(hit.astype(np.float32), edges, out.shape), 0.0, 1.0)
    excess = np.maximum(out - (mesh + CAP_SIGMAS * block_noise), 0.0)
    if (weight * excess).any():
        info["adjustment"] = "lowered_locally"
        out = np.clip(out - weight * excess, 0.0, None)
    return out


def _refit(args, tail, edges, rng):
    """Re-estimate from a mask of regions below the background (``_final_check``). The mask may still mix gaps
    with cells; a plane, too stiff to follow both, finds the pixels clearly above the lowest population, which
    are dropped while the rest still supports a plane. The background shape is then fitted to what is left;
    a quadratic or mesh, free enough to follow dim cells that remain in the mask, is capped at that plane
    plus ``CAP_SIGMAS`` smoothed-noise widths (a constant or plane is not, so that the next round still sees
    the darkest gaps). It falls back to the plane rather than to a conservative constant when the plane is
    supported. A requested shape is fitted here too."""
    _, smk, unit_map = args
    stiff = tail[:-2] + ("plane", rng)

    def run(mask):
        plane, plane_info, _ = _bounded_surface(*args, mask, *stiff)
        for _ in range(3):
            above = _hysteresis((smk - plane) / unit_map, K_GROW, K_DETECT) & mask
            if above.sum() < MIN_AREA:
                break
            cleaned = mask & ~ndimage.binary_dilation(above)
            if not _plane_support(cleaned, edges):
                break
            mask = cleaned
            plane, plane_info, _ = _bounded_surface(*args, mask, *stiff)
        final, final_info, _ = _bounded_surface(*args, mask, *tail)
        if final_info["conservative_constant"] and plane_info["model"] == "plane":
            return plane, plane_info
        if final_info["model"] in ("quadratic", "mesh"):     # shapes free enough to follow dim cells
            final = np.minimum(final, plane + CAP_SIGMAS * unit_map)
        return final, final_info

    return run


def _plane_support(mask: np.ndarray, edges) -> bool:
    """Whether a mask of background pixels supports a plane (``_SUPPORT``)."""
    counts = np.zeros(_grid_shape(edges), int)
    for i, j, sl in _blocks(edges):
        counts[i, j] = mask[sl].sum()
    filled = counts >= MIN_BLOCK_PIXELS
    gy, gx = filled.shape
    rows = (filled[:gy // 2], filled[gy // 2:]) if gy >= 2 else (filled,)
    quadrants = sum(bool(r[:, :gx // 2].any()) + bool(r[:, gx // 2:].any()) if gx >= 2 else bool(r.any())
                    for r in rows)
    share, quads = _SUPPORT["plane"]
    return bool(filled.mean() >= share and quadrants >= quads and filled.sum() >= 4)


def estimate_background(image: np.ndarray, valid: np.ndarray | None = None, *, model: str = "auto",
                        zero_fraction: float = 0.01, block: int | None = None
                        ) -> tuple[np.ndarray, dict[str, Any]]:
    """Background of one ``[C, H, W]`` image of finite, nonnegative raw counts.

    Returns the background (float32, ``[C, H, W]``, ``>= 0``) and an info dict with ``background_mask``
    (``[H, W]``, the pixels used as background by the consensus estimate) and ``channels`` (per channel:
    ``model`` of the subtracted background, ``level`` and ``sigma`` of the consensus estimate,
    ``background_fraction`` and the diagnostics of the bounds and the final check; after a re-estimate from
    the regions below, ``initial_model`` is the shape first chosen). ``valid`` (``[H, W]`` bool) limits which
    pixels enter the estimate.
    """
    if model not in ("auto",) + MODELS:
        raise ValueError(f"model must be 'auto' or one of {MODELS}")
    x = np.array(image, np.float32)                     # private copy: dithered in place below
    c, h, w = x.shape
    valid = np.ones((h, w), bool) if valid is None else np.asarray(valid, bool)
    n_valid = int(valid.sum())
    edges = _block_edges((h, w), block or default_block(h, w))
    gshape = _grid_shape(edges)

    empty = n_valid == 0
    black = np.zeros(c, bool)
    nonzero = []
    for k in range(c):
        v = x[k][valid]
        black[k] = empty or v.max() <= 0 or (v == 0).mean() >= zero_fraction
        nonzero.append(_outlier_zeros(x[k], v))
    active = np.flatnonzero(~black)
    rng_dither = np.random.default_rng(0)
    for k in active:
        step = _quantum(x[k][valid])
        if step:
            x[k] += step * (rng_dither.random((h, w), dtype=np.float32) - 0.5)
    sm = _smooth(x, valid)

    # Already-black channels mark the pixels above their own floor (smoothed values where they are 0).
    marks = np.zeros((h, w), bool)
    for k in (np.flatnonzero(black) if not empty else []):
        v = sm[k][valid]
        if v.max() <= 0:
            continue
        floor = 0.01 * float(np.percentile(v, 99))
        zero = valid & ~nonzero[k]
        if zero.any():
            floor = max(floor, float(np.percentile(sm[k][zero], 99.5)))
        mark = valid & (sm[k] > floor)
        if mark.sum() <= BLACK_MARK_SHARE * n_valid:
            marks |= mark

    lev, unit = {}, {}
    for k in active:
        lev[k], raw0 = _initial_grids(x[k], valid, edges)
        unit[k] = raw0 * WHITE_NOISE_GAIN
    bg, scarce = valid.copy(), False
    noise = {k: 0.0 for k in active}
    for _ in range(N_ITER if active.size else 0):
        fg = marks.copy()
        score = np.zeros((h, w), np.float32)
        for k in active:
            surf = _upsample(lev[k], edges, (h, w), extrapolate=True)
            u = _upsample(unit[k], edges, (h, w))
            z = (sm[k] - surf) / u
            fg |= _hysteresis(z, K_GROW, K_DETECT)
            score += z
        if fg.any():
            fg = ndimage.binary_dilation(fg)
        bg = valid & ~fg
        scarce = bg.sum() < MIN_BACKGROUND * max(n_valid, 1)
        if scarce:                        # keep the least signal-like pixels to go on iterating
            bg = valid & (score <= np.percentile(score[valid], 100 * MIN_BACKGROUND))
        for k in active:
            surf = _upsample(lev[k], edges, (h, w), extrapolate=True)
            grid, raw_noise = _block_stats(x[k], bg, edges, ref=surf)
            if np.isnan(grid).all():
                lev[k] = np.full(gshape, _clipped_stats(x[k][bg])[0])
                continue
            noise[k] = float(np.nanmedian(raw_noise))
            lev[k] = _despike(grid, noise[k] / np.sqrt(MIN_BLOCK_PIXELS))
            smoothed_noise = ndimage.median_filter(_fill_nan(raw_noise), size=3, mode="nearest") * WHITE_NOISE_GAIN
            unit[k] = np.maximum(smoothed_noise, 1e-6)

    # Background must be visible as coherent regions: if blocks are large enough to hold MIN_BLOCK_PIXELS of
    # it but none does, what passed for background are scattered pixels between cells.
    block_area = (h * w) / max(gshape[0] * gshape[1], 1)
    if active.size and not scarce and block_area >= 4 * MIN_BLOCK_PIXELS:
        scarce = max(int(bg[sl].sum()) for _, _, sl in _blocks(edges)) < MIN_BLOCK_PIXELS
    background = np.zeros((c, h, w), np.float32)
    channels = []
    rng = np.random.default_rng(0)
    share = float(bg.sum() / max(n_valid, 1))
    pick = np.flatnonzero(bg.ravel())
    if pick.size > 200_000:
        pick = np.sort(rng.choice(pick, 200_000, replace=False))
    checks = []
    for k in range(c):
        entry: dict[str, Any] = dict(model="empty" if empty else "black", level=0.0, sigma=0.0,
                                     background_fraction=share)
        channels.append(entry)
        if black[k]:
            continue
        level, spread = _clipped_stats(x[k].ravel()[pick])
        entry.update(level=level, sigma=noise[k] or spread)
        entry["texture_ratio"] = _lag_ratio(x[k] - _upsample(lev[k], edges, (h, w), extrapolate=True), bg)
        if scarce or entry["texture_ratio"] > TEXTURE_RATIO:
            # Too little visible background (or only cell texture) to tell an offset from dim cytoplasm: the
            # channel's 2nd percentile removes at most the darkest 2 % of the field.
            ref = valid & nonzero[k]
            entry.update(model="scarce_p2", level=float(np.percentile(x[k][ref if ref.any() else valid],
                                                                      SCARCE_PERCENTILE)))
            background[k] = entry["level"]
            continue
        unit_map = _upsample(unit[k], edges, (h, w))
        args = (x[k], sm[k], unit_map)
        tail = (valid, nonzero[k], edges, entry["sigma"], spread, model, rng)
        background[k], minfo, grid = _bounded_surface(*args, bg, *tail)
        entry.update(minfo)
        if not np.isnan(grid).all():
            checks.append((k, args, tail, grid))

    # Final check (section 5). The decision to re-estimate from the regions below is taken jointly: if they
    # call for it in any channel, the channels whose regions below are spread enough, or whose surface is
    # contaminated by cells, are re-estimated from them too, from MIN_AREA pixels below (``_final_check``).
    joint = any(_below_state(background[k], args[1], args[2], valid, edges, grid, tail[3], channels[k])[3]
                for k, args, tail, grid in checks)
    for k, args, tail, grid in checks:
        background[k] = _final_check(background[k], args[1], args[2], valid, edges, grid, tail[3],
                                     _refit(args, tail, edges, rng), channels[k], joint)
    return background, dict(channels=channels, background_mask=bg)
