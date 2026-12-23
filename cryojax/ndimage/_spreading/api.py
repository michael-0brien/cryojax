"""Public API for Gaussian spreading: scatters point strengths onto a
uniform grid, dispatching between the pure-JAX backend (`spread.py`) and the
Pallas/Triton GPU backend (`pallas_spread.py`) per-call via `enable_pallas`.
"""

import math
from collections.abc import Mapping
from functools import partial

import jax
import numpy as np
from jaxtyping import Array, Float

from ...jax_util import FloatLike, NDArrayLike
from .pallas_spread import (
    pallas_spread_2d,
    pallas_spread_3d,
    pallas_spread_vjp_2d,
    pallas_spread_vjp_3d,
    resolve_enable_pallas,
)
from .spread import spread_2d_bwd, spread_2d_impl, spread_3d_bwd, spread_3d_impl


def spread_gaussians_2d(
    x: Float[Array, " M"],
    y: Float[Array, " M"],
    amplitude: Float[Array, " M"],
    variance: Float[Array, ""] | Float[Array, " M"],
    shape: tuple[int, int],
    *,
    pixel_size: Float[Array, ""],
    n_spread: int = 7,
    use_erf: bool = True,
    enable_pallas: bool | Mapping[str, bool] | None = None,
) -> Float[Array, "{shape[0]} {shape[1]}"]:
    """Scatter point strengths onto a 2D grid with an isotropic Gaussian
    (or pixel-averaged Gaussian) kernel.

    This scatters each point's strength onto the `n_spread` nearest grid
    points along each axis, weighted by a compactly-supported Gaussian
    kernel. Differentiable with a custom VJP rule w.r.t. all array
    arguments.

    **Arguments:**

    - `x`, `y`:
        Physical-unit positions of shape `(M,)`, where `0` corresponds to
        the real-space center at grid index `n // 2` (for both even and
        odd `n`).
    - `amplitude`:
        The per-point scattering weight, of shape `(M,)` (e.g. an
        amplitude times an atom occupancy). Multiplies the (normalized)
        kernel exactly once, regardless of dimensionality.
    - `variance`:
        The variance of the isotropic Gaussian kernel. May be a scalar or
        a per-point array of shape `(M,)`.
    - `shape`:
        The shape `(ny, nx)` of the output grid.
    - `pixel_size`:
        The pixel size of the output grid, in the same units as `x`, `y`.
    - `n_spread`:
        The kernel width in grid points, per axis. Too small truncates the
        gaussian and biases the result; see
        [`cryojax.ndimage.variance_to_nspread`][]. At most the smallest
        dimension of `shape`.
    - `use_erf`:
        If `True` (default), spread the average of the gaussian over a pixel;
        otherwise its value at a point.
    - `enable_pallas`:
        Use the Pallas/Triton GPU backend instead of pure JAX. `True`/`False`
        sets both passes; a dict with `"fwd"`/`"bwd"` keys sets them separately.
        `None` (default) reads `CRYOJAX_ENABLE_PALLAS` (`False` if unset).
        Requires a CUDA GPU. `{"bwd": True}` is usually fastest; `True` keeps
        memory flat under `jax.vmap`. The best choice depends on hardware and
        scale, so benchmark your workload. `CRYOJAX_PALLAS_BLOCK_SIZE` sets the
        points per grid program (default 128).

    **Returns:**

    The grid of shape `(ny, nx)` with gaussians scattered onto it.
    """  # noqa: E501
    _check_n_spread(n_spread, shape)
    use_pallas_fwd, use_pallas_bwd = resolve_enable_pallas(enable_pallas)
    ny, nx = shape
    i = _normalize_coord_to_grid(x, nx, pixel_size)
    j = _normalize_coord_to_grid(y, ny, pixel_size)
    return _spread_2d_dispatch(
        i,
        j,
        amplitude,
        variance,
        pixel_size,
        ny,
        nx,
        n_spread,
        use_erf,
        use_pallas_fwd,
        use_pallas_bwd,
    )


def spread_gaussians_3d(
    x: Float[Array, " M"],
    y: Float[Array, " M"],
    z: Float[Array, " M"],
    amplitude: Float[Array, " M"],
    variance: Float[Array, ""] | Float[Array, " M"],
    shape: tuple[int, int, int],
    *,
    voxel_size: Float[Array, ""],
    n_spread: int = 7,
    use_erf: bool = True,
    enable_pallas: bool | Mapping[str, bool] | None = None,
) -> Float[Array, "{shape[0]} {shape[1]} {shape[2]}"]:
    """Scatter point strengths onto a 3D grid with an isotropic Gaussian
    (or voxel-averaged Gaussian) kernel.

    This scatters each point's strength onto the `n_spread` nearest grid
    points along each axis, weighted by a compactly-supported Gaussian
    kernel. Differentiable with a custom VJP rule w.r.t. all array
    arguments.

    **Arguments:**

    - `x`, `y`, `z`:
        Physical-unit positions of shape `(M,)`, where `0` corresponds to
        the real-space center at grid index `n // 2` (for both even and
        odd `n`).
    - `amplitude`:
        The per-point scattering weight, of shape `(M,)` (e.g. an
        amplitude times an atom occupancy). Multiplies the (normalized)
        kernel exactly once, regardless of dimensionality.
    - `variance`:
        The variance of the isotropic Gaussian kernel. May be a scalar or
        a per-point array of shape `(M,)`.
    - `shape`:
        The shape `(nz, ny, nx)` of the output grid.
    - `voxel_size`:
        The voxel size of the output grid, in the same units as `x`, `y`,
        `z`.
    - `n_spread`:
        The kernel width in grid points, per axis. Too small truncates the
        gaussian and biases the result; see
        [`cryojax.ndimage.variance_to_nspread`][]. At most the smallest
        dimension of `shape`.
    - `use_erf`:
        If `True` (default), spread the average of the gaussian over a voxel;
        otherwise its value at a point.
    - `enable_pallas`:
        Use the Pallas/Triton GPU backend instead of pure JAX. `True`/`False`
        sets both passes; a dict with `"fwd"`/`"bwd"` keys sets them separately.
        `None` (default) reads `CRYOJAX_ENABLE_PALLAS` (`False` if unset).
        Requires a CUDA GPU. `{"bwd": True}` is usually fastest; `True` keeps
        memory flat under `jax.vmap`. The best choice depends on hardware and
        scale, so benchmark your workload. `CRYOJAX_PALLAS_BLOCK_SIZE` sets the
        points per grid program (default 128).

    **Returns:**

    The grid of shape `(nz, ny, nx)` with gaussians scattered onto it.
    """  # noqa: E501
    _check_n_spread(n_spread, shape)
    use_pallas_fwd, use_pallas_bwd = resolve_enable_pallas(enable_pallas)
    nz, ny, nx = shape
    i = _normalize_coord_to_grid(x, nx, voxel_size)
    j = _normalize_coord_to_grid(y, ny, voxel_size)
    k = _normalize_coord_to_grid(z, nz, voxel_size)
    return _spread_3d_dispatch(
        i,
        j,
        k,
        amplitude,
        variance,
        voxel_size,
        nz,
        ny,
        nx,
        n_spread,
        use_erf,
        use_pallas_fwd,
        use_pallas_bwd,
    )


def variance_to_nspread(
    variance: FloatLike | Float[NDArrayLike, " M"],
    pixel_size: FloatLike,
    n_sigma: float = 4.0,
) -> int:
    """Choose an `n_spread` sufficient to truncate the Gaussian kernel used by
    [`cryojax.ndimage.spread_gaussians_2d`][]/[`cryojax.ndimage.spread_gaussians_3d`][]
    at `n_sigma` standard deviations. `n_spread` is static, so call this outside
    `jax.jit` with concrete values.

    **Arguments:**

    - `variance`:
        The variance (or per-point array of variances — the largest is
        used) that will be passed to `spread_gaussians_2d`/`spread_gaussians_3d`.
    - `pixel_size`:
        The pixel/voxel size of the grid `variance` will be spread onto.
    - `n_sigma`:
        The number of standard deviations of the Gaussian to truncate at,
        wherever a point falls on the grid.

    **Returns:**

    An integer `n_spread`, at least `2` for a nonzero `variance`.
    """
    max_variance = float(np.max(np.asarray(variance)))
    n_spread = 2.0 * n_sigma * math.sqrt(max_variance) / float(pixel_size)
    # The window moves a whole pixel at a time, so its nearer edge can sit half a
    # pixel closer to the point than `n_spread / 2`.
    return math.ceil(n_spread) + 1


# ============================================================================
# `enable_pallas` dispatch: one `jax.custom_vjp` per dimensionality, choosing
# between the pure-JAX backend (`spread.py`) and the Pallas/Triton backend
# (`pallas_spread.py`) independently for the forward and backward pass.
# ============================================================================


@partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9, 10))
def _spread_2d_dispatch(
    i,
    j,
    amplitude,
    variance,
    pixel_size,
    ny,
    nx,
    n_spread,
    use_erf,
    use_pallas_fwd,
    use_pallas_bwd,
):
    if use_pallas_fwd:
        return pallas_spread_2d(
            i,
            j,
            amplitude,
            variance,
            pixel_size,
            ny,
            nx,
            n_spread,
            use_erf,
        )
    return spread_2d_impl(
        i,
        j,
        amplitude,
        variance,
        ny,
        nx,
        pixel_size=pixel_size,
        n_spread=n_spread,
        use_erf=use_erf,
    )


def _spread_2d_dispatch_fwd(
    i,
    j,
    amplitude,
    variance,
    pixel_size,
    ny,
    nx,
    n_spread,
    use_erf,
    use_pallas_fwd,
    use_pallas_bwd,
):
    if use_pallas_fwd:
        out = pallas_spread_2d(
            i,
            j,
            amplitude,
            variance,
            pixel_size,
            ny,
            nx,
            n_spread,
            use_erf,
        )
    else:
        out = spread_2d_impl(
            i,
            j,
            amplitude,
            variance,
            ny,
            nx,
            pixel_size=pixel_size,
            n_spread=n_spread,
            use_erf=use_erf,
        )
    return out, (i, j, amplitude, variance, pixel_size)


def _spread_2d_dispatch_bwd(
    ny, nx, n_spread, use_erf, use_pallas_fwd, use_pallas_bwd, res, g
):
    del use_pallas_fwd
    if use_pallas_bwd:
        return pallas_spread_vjp_2d(ny, nx, n_spread, use_erf, res, g)
    return spread_2d_bwd(ny, nx, n_spread, use_erf, res, g)


_spread_2d_dispatch.defvjp(_spread_2d_dispatch_fwd, _spread_2d_dispatch_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10, 11, 12))
def _spread_3d_dispatch(
    i,
    j,
    k,
    amplitude,
    variance,
    voxel_size,
    nz,
    ny,
    nx,
    n_spread,
    use_erf,
    use_pallas_fwd,
    use_pallas_bwd,
):
    if use_pallas_fwd:
        return pallas_spread_3d(
            i,
            j,
            k,
            amplitude,
            variance,
            voxel_size,
            nz,
            ny,
            nx,
            n_spread,
            use_erf,
        )
    return spread_3d_impl(
        i,
        j,
        k,
        amplitude,
        variance,
        nz,
        ny,
        nx,
        voxel_size=voxel_size,
        n_spread=n_spread,
        use_erf=use_erf,
    )


def _spread_3d_dispatch_fwd(
    i,
    j,
    k,
    amplitude,
    variance,
    voxel_size,
    nz,
    ny,
    nx,
    n_spread,
    use_erf,
    use_pallas_fwd,
    use_pallas_bwd,
):
    if use_pallas_fwd:
        out = pallas_spread_3d(
            i,
            j,
            k,
            amplitude,
            variance,
            voxel_size,
            nz,
            ny,
            nx,
            n_spread,
            use_erf,
        )
    else:
        out = spread_3d_impl(
            i,
            j,
            k,
            amplitude,
            variance,
            nz,
            ny,
            nx,
            voxel_size=voxel_size,
            n_spread=n_spread,
            use_erf=use_erf,
        )
    return out, (i, j, k, amplitude, variance, voxel_size)


def _spread_3d_dispatch_bwd(
    nz, ny, nx, n_spread, use_erf, use_pallas_fwd, use_pallas_bwd, res, g
):
    del use_pallas_fwd
    if use_pallas_bwd:
        return pallas_spread_vjp_3d(nz, ny, nx, n_spread, use_erf, res, g)
    return spread_3d_bwd(nz, ny, nx, n_spread, use_erf, res, g)


_spread_3d_dispatch.defvjp(_spread_3d_dispatch_fwd, _spread_3d_dispatch_bwd)


# ============================================================================
# Private helpers
# ============================================================================


def _check_n_spread(n_spread: int, shape: tuple[int, ...]) -> None:
    """Guard against `n_spread` exceeding a grid dimension.

    Grid indices wrap modulo the grid size (`_support_indices_and_offsets`),
    so if `n_spread` exceeds a dimension, a single point's kernel support
    wraps around that axis more than once. This does not raise on its own —
    `segment_sum` silently adds the aliased contributions — so without this
    check the grid would be silently corrupted by periodic wraparound
    instead of erroring.
    """
    if n_spread > min(shape):
        raise ValueError(
            f"`n_spread` ({n_spread}) must not exceed the smallest grid "
            f"dimension in `shape` ({shape})."
        )


def _normalize_coord_to_grid(
    coord: Float[Array, " M"], n: int, pixel_size: Float[Array, ""]
) -> Float[Array, " M"]:
    """Convert a physical-unit coordinate to grid-index units, where the
    real-space center is always at integer index `n // 2` (RELION
    convention), for both even and odd `n`."""
    return coord / pixel_size + n // 2
