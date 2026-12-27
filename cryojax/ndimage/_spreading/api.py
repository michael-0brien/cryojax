"""Public API for Gaussian spreading: scatters point strengths onto a
uniform grid, dispatching between the pure-JAX backend (`spread.py`) and the
GPU kernel backend (`triton.py`) per-call via `enable_triton`.
"""

import operator
from collections.abc import Mapping
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from ..._internal import match_varying_axes
from ...jax_util import FloatLike, NDArrayLike
from .._internal import (
    gather_runs,
    n_spread_per_variance,
    points_per_value,
    resolve_enable_triton,
    run_slices,
    take_points,
)
from . import triton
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
    enable_triton: bool | Mapping[str, bool] | None = None,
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
        The width (number of grid points, per axis) of the kernel used to
        spread each point. Controls speed / accuracy tradeoff: larger
        `n_spread` is more accurate but slower. Must be chosen relative to
        `variance` and the pixel/voxel size — too small truncates the
        Gaussian and silently biases the result. See
        [`cryojax.ndimage.variance_to_nspread`][] to pick a value for a given
        `variance`. Must not exceed the smallest dimension of `shape`
        (otherwise a single point's kernel support would wrap around the
        grid more than once, aliasing the result).
    - `use_erf`:
        If `True` (default), spread the exact average of the Gaussian over
        a pixel (used to sample the average value within a pixel, rather
        than its value at a point). If `False`, spread a point-sampled
        Gaussian instead.
    - `enable_triton`:
        Whether to use the GPU kernel backend instead of the
        pure-JAX (`segment_sum`-based) backend, for the forward and backward
        pass independently. Requires a CUDA GPU; raises if requested
        without one.

        There is no single best choice for every case -- extensive
        benchmarking found:

        - The pure-JAX **forward** pass usually wins outright (the GPU
          forward kernel needs an atomic scatter, which contends under
          realistic atom density). Leave `"fwd"` `False` (the default) in
          most cases.
        - The GPU kernel **backward** pass is a real, consistent win in both
          memory (~10-37x less) and speed (1.25x-8.3x faster) than the
          pure-JAX analytic backward, because it's a pure gather with no
          atomic contention. `{"bwd": True}` -- pure-JAX forward, GPU kernel
          backward -- is the sensible starting point if you want to opt
          into anything.
        - `enable_triton=True` (both directions) trades some speed for a
          flat, `M`-independent memory profile that also survives
          `jax.vmap`-ing this computation over a batch of particles
          (pure-JAX's memory scales with batch size; the kernels' doesn't) --
          worth it specifically when even `{"bwd": True}`'s memory isn't
          low enough, e.g. multi-particle refinement with many particles
          vmapped together.
        - With `CRYOJAX_SCATTER_METHOD` `"tiled-per-point"` or `"tiled-per-cell"`
          (or `2` or `3`, cuFINUFFT's `gpu_method`), the GPU forward pass and its
          tangents spread in shared memory: in float32, faster than pure JAX on
          large grids. The default, `"auto"`, takes tiled-per-cell when
          `n_spread ** d >= 256`, else tiled-per-point, or `"per-point"` (global
          atomics) for small or sparse calls, and when neither fits shared memory or
          Triton cannot build them.
        - `CRYOJAX_GATHER_METHOD` sets the GPU backward pass's gathers and their
          tangents: `"per-point"` (a point per lane), `"per-cell"` (a point's
          footprint across lanes) or `"auto"` (default), per-cell while the points
          leave the GPU idle.
        - The right choice is also hardware- and scale-dependent (e.g. on
          Hopper, plain pure-JAX can outperform `{"bwd": True}` at moderate
          `M`, with the crossover shifting by architecture) -- benchmark
          your own workload if this matters.

        `True`/`False` applies to both the forward and backward pass; a
        dict with `"fwd"`/`"bwd"` keys sets them independently (e.g.
        `{"fwd": True}` uses GPU kernels only for the forward pass). `None`
        (default) defers to the `CRYOJAX_ENABLE_TRITON` environment
        variable (`False` if unset). The number of points each GPU kernel grid
        program handles is not configurable here; it defaults to a flat
        128 (empirically the best overall choice across Ampere, Hopper,
        and Blackwell, in both 2D and 3D), overridable only via the
        `CRYOJAX_TRITON_BLOCK_SIZE` environment variable if you've
        benchmarked a better value for your own (GPU, `M`, `n_spread`).

    **Returns:**

    The grid of shape `(ny, nx)` with gaussians scattered onto it.
    """  # noqa: E501
    # A Python int: the GPU kernels write it into their source
    n_spread = operator.index(n_spread)
    _check_n_spread(n_spread, shape)
    use_triton_fwd, use_triton_bwd = resolve_enable_triton(enable_triton)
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
        use_triton_fwd,
        use_triton_bwd,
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
    enable_triton: bool | Mapping[str, bool] | None = None,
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
        The width (number of grid points, per axis) of the kernel used to
        spread each point. Controls speed / accuracy tradeoff: larger
        `n_spread` is more accurate but slower. Must be chosen relative to
        `variance` and the pixel/voxel size — too small truncates the
        Gaussian and silently biases the result. See
        [`cryojax.ndimage.variance_to_nspread`][] to pick a value for a given
        `variance`. Must not exceed the smallest dimension of `shape`
        (otherwise a single point's kernel support would wrap around the
        grid more than once, aliasing the result).
    - `use_erf`:
        If `True` (default), spread the exact average of the Gaussian over
        a voxel (used to sample the average value within a voxel, rather
        than its value at a point). If `False`, spread a point-sampled
        Gaussian instead.
    - `enable_triton`:
        Whether to use the GPU kernel backend instead of the
        pure-JAX (`segment_sum`-based) backend, for the forward and backward
        pass independently. Requires a CUDA GPU; raises if requested
        without one.

        There is no single best choice for every case -- extensive
        benchmarking found:

        - The pure-JAX **forward** pass usually wins outright (the GPU
          forward kernel needs an atomic scatter, which contends under
          realistic atom density). Leave `"fwd"` `False` (the default) in
          most cases.
        - The GPU kernel **backward** pass is a real, consistent win in both
          memory (~10-37x less) and speed (1.25x-8.3x faster) than the
          pure-JAX analytic backward, because it's a pure gather with no
          atomic contention. `{"bwd": True}` -- pure-JAX forward, GPU kernel
          backward -- is the sensible starting point if you want to opt
          into anything.
        - `enable_triton=True` (both directions) trades some speed for a
          flat, `M`-independent memory profile that also survives
          `jax.vmap`-ing this computation over a batch of particles
          (pure-JAX's memory scales with batch size; the kernels' doesn't) --
          worth it specifically when even `{"bwd": True}`'s memory isn't
          low enough, e.g. multi-particle refinement with many particles
          vmapped together.
        - With `CRYOJAX_SCATTER_METHOD` `"tiled-per-point"` or `"tiled-per-cell"`
          (or `2` or `3`, cuFINUFFT's `gpu_method`), the GPU forward pass and its
          tangents spread in shared memory: in float32, faster than pure JAX on
          large grids. The default, `"auto"`, takes tiled-per-cell when
          `n_spread ** d >= 256`, else tiled-per-point, or `"per-point"` (global
          atomics) for small or sparse calls, and when neither fits shared memory or
          Triton cannot build them.
        - `CRYOJAX_GATHER_METHOD` sets the GPU backward pass's gathers and their
          tangents: `"per-point"` (a point per lane), `"per-cell"` (a point's
          footprint across lanes) or `"auto"` (default), per-cell while the points
          leave the GPU idle.
        - The right choice is also hardware- and scale-dependent (e.g. on
          Hopper, plain pure-JAX can outperform `{"bwd": True}` at moderate
          `M`, with the crossover shifting by architecture) -- benchmark
          your own workload if this matters.

        `True`/`False` applies to both the forward and backward pass; a
        dict with `"fwd"`/`"bwd"` keys sets them independently (e.g.
        `{"fwd": True}` uses GPU kernels only for the forward pass). `None`
        (default) defers to the `CRYOJAX_ENABLE_TRITON` environment
        variable (`False` if unset). The number of points each GPU kernel grid
        program handles is not configurable here; it defaults to a flat
        128 (empirically the best overall choice across Ampere, Hopper,
        and Blackwell, in both 2D and 3D), overridable only via the
        `CRYOJAX_TRITON_BLOCK_SIZE` environment variable if you've
        benchmarked a better value for your own (GPU, `M`, `n_spread`).

    **Returns:**

    The grid of shape `(nz, ny, nx)` with gaussians scattered onto it.
    """  # noqa: E501
    n_spread = operator.index(n_spread)
    _check_n_spread(n_spread, shape)
    use_triton_fwd, use_triton_bwd = resolve_enable_triton(enable_triton)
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
        use_triton_fwd,
        use_triton_bwd,
    )


def variance_to_nspread(
    variance: FloatLike | Float[NDArrayLike, " M"],
    pixel_size: FloatLike,
    n_sigma: float = 4.0,
) -> int:
    """Choose an `n_spread` sufficient to truncate the Gaussian kernel used by
    [`cryojax.ndimage.spread_gaussians_2d`][]/[`cryojax.ndimage.spread_gaussians_3d`][]
    at `n_sigma` standard deviations.

    `n_spread` sets array shapes, so it must be a static value rather than
    depending on `variance` through tracing; call this ahead of time with
    concrete values instead of guessing. Too small an `n_spread` silently
    truncates the Gaussian and biases the result.

    !!! warning
        Not JIT-compatible, and never invokes JAX — `variance` and
        `pixel_size` are handled with plain `numpy`/`math`, so passing
        numpy arrays or python floats never triggers a JAX dispatch or
        device transfer. Call this once outside of any `jax.jit`-compiled
        function (e.g. when choosing `n_spread` up front from known/expected
        variances), not from within a jitted call graph.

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
    return int(n_spread_per_variance(max_variance, pixel_size, n_sigma))


def compute_spread_order(
    positions: Float[Array, "M d"],
    shape: tuple[int, ...],
    *,
    pixel_size: FloatLike = 1.0,
    upsample_factor: float = 1.0,
    bin_shape: tuple[int, ...] | None = None,
) -> Int[Array, " M"]:
    """A permutation of points that groups them by bins of the grid they are spread
    onto, x fastest, as finufft sorts its points.

    Point order changes no result of spreading or a type-1 NUFFT, only its speed: the
    GPU kernels (`enable_triton`) add each block of points into the grid atomically,
    and a sorted block writes nearby memory. The pure-JAX backend can be slower on
    sorted points, its adds contending for the same cells. Compute it once and reuse it
    while points move a fraction of a bin.

    ```python
    order = compute_spread_order(positions, shape, upsample_factor=2.0)
    spectrum = dispatch_nufft1(
        positions[order], strengths[..., order], shape, upsample_factor=2.0
    )
    # Per-point outputs (e.g. `dispatch_nufft2`) come back sorted: undo with
    inverse = jnp.argsort(order)
    values = dispatch_nufft2(positions[order], spectrum, shape)[inverse]
    ```

    Gradients through `positions[order]` return in the original order.

    **Arguments:**

    - `positions`:
        `(x, y)` or `(x, y, z)`, in the units of `pixel_size`, measured from grid index
        `n // 2`, as in [`cryojax.ndimage.dispatch_nufft1`][] and
        [`cryojax.ndimage.spread_gaussians_2d`][].
    - `shape`:
        The grid shape, `(y, x)` or `(z, y, x)`.
    - `pixel_size`:
        The grid spacing.
    - `upsample_factor`:
        The ratio of the grid the kernel writes to `shape`: 1 for
        `spread_gaussians_2d`/`spread_gaussians_3d`, the NUFFT's `upsample_factor` for
        `dispatch_nufft1`.
    - `bin_shape`:
        The bin, in cells of that grid, in the order of `shape`. `None` is finufft's:
        `(4, 16)` in 2D, `(4, 4, 16)` in 3D.

    **Returns:**

    The indices that sort the points.
    """
    name = "compute_spread_order(positions, shape, ...)"
    ndim = len(shape)
    if ndim not in (2, 3):
        raise ValueError(
            f"Found invalid value for `{name}`. The `shape` must be `(y, x)` or "
            f"`(z, y, x)`, got `shape = {shape}`."
        )
    if positions.ndim != 2 or positions.shape[1] != ndim:
        raise ValueError(
            f"Found invalid value for `{name}`. The `positions` must have shape "
            f"`(M, {ndim})` for `shape = {shape}`, got `positions.shape = "
            f"{positions.shape}`."
        )
    bin_shape = ((4, 16) if ndim == 2 else (4, 4, 16)) if bin_shape is None else bin_shape
    if len(bin_shape) != ndim or any(int(b) < 1 for b in bin_shape):
        raise ValueError(
            f"Found invalid value for `{name}`. The `bin_shape` must be {ndim} positive "
            f"integers, got `bin_shape = {bin_shape}`."
        )
    if not upsample_factor >= 1:
        raise ValueError(
            f"Found invalid value for `{name}`. The `upsample_factor` must be at least "
            f"1, got `upsample_factor = {upsample_factor}`."
        )
    n = np.asarray(shape[::-1])  # x, y(, z), as `positions`
    bins = np.asarray(bin_shape[::-1])
    # Periodic grid indices, then cells of the upsampled grid
    cells = jnp.mod(positions / pixel_size + n // 2, n) * upsample_factor
    index = jnp.floor(cells / bins).astype(jnp.int32)
    n_bins = np.ceil(n * upsample_factor / bins).astype(np.int64) + 1
    key = index[:, -1]
    for axis in range(ndim - 2, -1, -1):
        key = key * int(n_bins[axis]) + index[:, axis]
    return jnp.argsort(key, stable=True)


# ============================================================================
# `enable_triton` dispatch: one `jax.custom_vjp` per dimensionality, choosing
# between the pure-JAX backend (`spread.py`) and the GPU kernel backend
# (`triton.py`) independently for the forward and backward pass.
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
    use_triton_fwd,
    use_triton_bwd,
):
    if use_triton_fwd:
        return triton.spread_2d(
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
    return _per_run(
        spread_2d_impl,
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
    use_triton_fwd,
    use_triton_bwd,
):
    if use_triton_fwd:
        out = triton.spread_2d(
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
        out = _per_run(
            spread_2d_impl,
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
    ny, nx, n_spread, use_erf, use_triton_fwd, use_triton_bwd, res, g
):
    del use_triton_fwd
    if use_triton_bwd:
        cotangents = triton.spread_vjp_2d(ny, nx, n_spread, use_erf, res, g)
    elif isinstance(n_spread, tuple):
        cotangents = gather_runs(
            n_spread,
            res,
            (),
            (),
            lambda w, r, _: spread_2d_bwd(ny, nx, w, use_erf, r, g),
        )
    else:
        cotangents = spread_2d_bwd(ny, nx, n_spread, use_erf, res, g)
    return match_varying_axes(cotangents, res)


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
    use_triton_fwd,
    use_triton_bwd,
):
    if use_triton_fwd:
        return triton.spread_3d(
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
    return _per_run(
        spread_3d_impl,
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
    use_triton_fwd,
    use_triton_bwd,
):
    if use_triton_fwd:
        out = triton.spread_3d(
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
        out = _per_run(
            spread_3d_impl,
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
    nz, ny, nx, n_spread, use_erf, use_triton_fwd, use_triton_bwd, res, g
):
    del use_triton_fwd
    if use_triton_bwd:
        cotangents = triton.spread_vjp_3d(nz, ny, nx, n_spread, use_erf, res, g)
    elif isinstance(n_spread, tuple):
        cotangents = gather_runs(
            n_spread,
            res,
            (),
            (),
            lambda w, r, _: spread_3d_bwd(nz, ny, nx, w, use_erf, r, g),
        )
    else:
        cotangents = spread_3d_bwd(nz, ny, nx, n_spread, use_erf, res, g)
    return match_varying_axes(cotangents, res)


_spread_3d_dispatch.defvjp(_spread_3d_dispatch_fwd, _spread_3d_dispatch_bwd)


# ============================================================================
# Private helpers
# ============================================================================


def _per_run(impl, *args, n_spread, **kwargs):
    """The pure-JAX `impl(*points, *shape, ...)` at each run's width, summed."""
    if not isinstance(n_spread, tuple):
        return impl(*args, n_spread=n_spread, **kwargs)
    ndim = (len(args) - 2) // 2
    points, shape = args[: ndim + 2], args[ndim + 2 :]
    per_point = points_per_value(points)
    return sum(
        impl(
            *take_points(points, per_point, start, stop, 0), *shape, n_spread=w, **kwargs
        )
        for w, start, stop in run_slices(n_spread)
        if start < stop
    )


def spread_gaussians_by_widths(
    coordinates, amplitude, variance, shape, *, pixel_size, runs, use_erf, enable_triton
):
    """`spread_gaussians_2d` or `_3d` (by `len(shape)`) of points in consecutive
    runs, `runs` of `(n_spread, count)`, each at its own `n_spread`, as one sum. With
    the GPU kernels, the runs' scatters share one binning and one output buffer."""
    runs = tuple((operator.index(w), operator.index(count)) for w, count in runs)
    for n_spread, _ in runs:
        _check_n_spread(n_spread, shape)
    use_triton_fwd, use_triton_bwd = resolve_enable_triton(enable_triton)
    grid = [
        _normalize_coord_to_grid(c, n, pixel_size)
        for c, n in zip(coordinates, shape[::-1])
    ]
    dispatch = _spread_2d_dispatch if len(shape) == 2 else _spread_3d_dispatch
    return dispatch(
        *grid,
        amplitude,
        variance,
        pixel_size,
        *shape,
        tuple(runs),
        use_erf,
        use_triton_fwd,
        use_triton_bwd,
    )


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
