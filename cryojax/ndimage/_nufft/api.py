"""Non-uniform FFTs of point sources, in cryoJAX conventions."""

import math
import warnings
from collections.abc import Mapping
from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float

from ..._config import CRYOJAX_FINUFFT_BACKEND, CRYOJAX_SCATTER_METHOD
from ..._internal import match_varying_axes
from ...jax_util import FloatLike
from .._internal import resolve_enable_triton
from . import triton
from .kernel import (
    PSWFKernel,
    fine_grid_size,
    kernel_fourier_series,
    make_pswf_kernel,
    nufft_accuracy_limits,
    resolve_upsample_factor,
)
from .spread import interp, interp_bwd, spread, spread_bwd


try:
    import jax_finufft
    from jax_finufft.options import NestedOpts, Opts

    JAX_FINUFFT_IMPORT_ERROR = None
except ModuleNotFoundError as err:
    jax_finufft, NestedOpts, Opts = None, None, None
    JAX_FINUFFT_IMPORT_ERROR = err

# finufft include/finufft_common/constants.h:39-40
_MIN_USEFUL_UPSAMPLE_FACTOR, _MAX_USEFUL_UPSAMPLE_FACTOR = 1.15, 3.0


def dispatch_nufft1(
    positions: Float[Array, "M d"],
    strengths: Float[Array, " M"] | Float[Array, "R M"],
    shape: tuple[int, ...],
    *,
    pixel_size: FloatLike = 1.0,
    eps: float = 1e-6,
    upsample_factor: float | Literal["auto"] = "auto",
    enable_triton: bool | Mapping[str, bool] | None = None,
    options: dict[str, Any] | None = None,
) -> Complex[Array, "..."]:
    """Compute the `rfftn` of point sources with a type-1 non-uniform FFT,

    $$F[k] = \\sum_j c_j \\exp(-2 \\pi i \\sum_a k_a t_{j,a} / n_a),$$

    where $t_a = n_a // 2 + r_a / \\textrm{pixel_size}$ is a position in grid indices.
    The modes are those of `jax.numpy.fft.rfftn`: `fftfreq` order on the full axes and
    `0 .. n_x // 2` on the last, so a point on the grid gives the `rfftn` of a unit delta
    at that pixel. The backend is set by the `CRYOJAX_FINUFFT_BACKEND` environment
    variable: `"native"` (default) or `"jax-finufft"`. On a GPU, the spreading method is
    set by the `CRYOJAX_SCATTER_METHOD` environment variable, cuFINUFFT's `gpu_method`
    by name or number: `"per-point"` (1, nupts-driven), `"tiled-per-point"` (2,
    subproblem-driven: by subproblems in shared memory, faster for large float32
    problems) or `"tiled-per-cell"` (3, output-driven: by subproblems, a thread per
    cell of each point's footprint); `"auto"` (unset, empty or 0), the backend's
    choice: for the native GPU kernels, tiled-per-cell when a point's footprint has at
    least 256 cells (`width ** d`), else tiled-per-point, or per-point for small or
    sparse calls, and per-point when neither fits shared memory or Triton cannot build
    them. It sets the spreading only: the
    native kernels interpolate per-point
    (`CRYOJAX_GATHER_METHOD` does not apply), jax-finufft as its default.
    Differentiable in reverse mode, including forward-over-reverse (HVPs); on the native
    backend, `jax.jvp` and `jax.jacfwd` are not supported.

    **Arguments:**

    - `positions`:
        The positions of the points, as `(x, y)` or `(x, y, z)`, in the units of
        `pixel_size`, measured from grid index `n // 2`.
    - `strengths`:
        The real strength of each point, of shape `(M,)`, or `(R, M)` for `R` sets of
        strengths sharing the positions.
    - `shape`:
        The shape of the real-space grid, as `(y, x)` or `(z, y, x)`.
    - `pixel_size`:
        The grid spacing.
    - `eps`:
        The requested relative accuracy. On the native backend, a warning names the fix
        where finufft 2.6's rules predict it out of reach (see
        [`cryojax.ndimage.nufft_accuracy_limits`][]); below the dtype's machine epsilon
        it is raised to it. In float32, finufft's rounding floor is 1.5e-5 at 256² and
        2.4e-4 at 4096².
    - `upsample_factor`:
        The ratio of the fine grid to `shape` (finufft's `upsampfac`), greater than 1,
        and useful in [1.15, 3]. The kernel widens as it approaches 1, up to 16
        fine-grid pixels (12, and fewer at small factors, in float32). `"auto"` is
        the smallest factor in [1.25, 2.5] that reaches `eps` (finufft 2.6, without its
        cost model), else 2.5 with a warning; for dense points and tight `eps` a
        larger explicit factor narrows the kernel and can be faster. On
        `"jax-finufft"`, `"auto"` takes jax-finufft's defaults (in 1.3.1, finufft's own
        choice on CPU and 2 on GPU).
    - `enable_triton`:
        Whether the native backend spreads with GPU kernels, for the forward and
        backward pass, as in [`cryojax.ndimage.spread_gaussians_2d`][].
    - `options`:
        Options for the `"jax-finufft"` backend only. See
        [`finufft`](https://finufft.readthedocs.io/en/latest/opts.html).

    **Returns:**

    The rfft half grid, of shape `(*shape[:-1], shape[-1] // 2 + 1)`, with a leading `R`
    axis for batched `strengths`.
    """
    name = "dispatch_nufft1(positions, strengths, shape)"
    ndim = _check_positions(name, positions, shape)
    strengths = jnp.asarray(strengths)
    if jnp.iscomplexobj(strengths) or strengths.ndim not in (1, 2):
        raise ValueError(
            f"Found invalid value for `{name}`. The `strengths` must be real, with shape "
            f"`(M,)` or `(R, M)`, but got `strengths.dtype = {strengths.dtype}` and "
            f"`strengths.shape = {strengths.shape}`."
        )
    if jnp.shape(positions)[0] != strengths.shape[-1]:
        raise ValueError(
            f"Found invalid value for `{name}`. The `strengths` must have one entry per "
            f"point, but got `positions.shape = {jnp.shape(positions)}` and "
            f"`strengths.shape = {strengths.shape}`."
        )
    dtype = jnp.result_type(positions, strengths, pixel_size, 0.0)
    kernel_name = "dispatch_nufft1(..., eps, upsample_factor)"
    _check_eps_and_upsample_factor(kernel_name, eps, upsample_factor)
    positions, c = jnp.asarray(positions, dtype), strengths.astype(dtype)
    c = c if c.ndim == 2 else c[None]
    if CRYOJAX_FINUFFT_BACKEND == "jax-finufft":
        spectrum = _jax_finufft_nufft1(
            positions, c, shape, pixel_size, eps, upsample_factor, options
        )
    else:
        use_triton_fwd, use_triton_bwd = resolve_enable_triton(enable_triton)
        kernel, sigma = _make_kernel(
            kernel_name,
            eps,
            upsample_factor,
            shape=shape,
            dtype=dtype,
        )
        fine_shape = tuple(fine_grid_size(n, sigma, kernel.width) for n in shape)
        u = _fine_coordinates(positions, shape, fine_shape, pixel_size)
        grid = _spread_dispatch(u, c, fine_shape, kernel, use_triton_fwd, use_triton_bwd)
        fine_spectrum = jnp.fft.rfftn(grid, axes=tuple(range(1, ndim + 1)))
        spectrum = _deconvolve(_crop(fine_spectrum, shape), kernel, shape, fine_shape)
    return spectrum if strengths.ndim == 2 else spectrum[0]


def dispatch_nufft2(
    positions: Float[Array, "M d"],
    rfftn_array: Complex[Array, "..."],
    shape: tuple[int, ...],
    *,
    pixel_size: FloatLike = 1.0,
    eps: float = 1e-6,
    upsample_factor: float | Literal["auto"] = "auto",
    enable_triton: bool | Mapping[str, bool] | None = None,
    options: dict[str, Any] | None = None,
) -> Float[Array, " M"] | Float[Array, "R M"]:
    """Evaluate an rfft half grid at points with a type-2 non-uniform FFT,

    $$f_j = \\frac{1}{\\prod_a n_a} \\textrm{Re} \\sum_k w_k F[k]
    \\exp(+2 \\pi i \\sum_a k_a t_{j,a} / n_a),$$

    on the modes of [`cryojax.ndimage.dispatch_nufft1`][], with $w_k = 1$ on the
    self-conjugate last-axis columns (0, and $n_x/2$ when even) and $2$ elsewhere. At
    grid points this is `jax.numpy.fft.irfftn(rfftn_array, s=shape)`; it is
    $1 / \\prod_a n_a$ times the $w$-weighted adjoint of `dispatch_nufft1`.

    **Arguments:**

    - `positions`:
        The positions of the points, as for `dispatch_nufft1`.
    - `rfftn_array`:
        The rfft half grid, of shape `(*shape[:-1], shape[-1] // 2 + 1)`, or with a
        leading `R` axis for `R` grids sharing the positions.
    - `shape`:
        The shape of the real-space grid, as `(y, x)` or `(z, y, x)`.
    - `pixel_size`, `eps`, `upsample_factor`, `enable_triton`, `options`:
        As for `dispatch_nufft1`.

    **Returns:**

    The real values at the points, of shape `(M,)`, or `(R, M)` for a batched
    `rfftn_array`.
    """
    name = "dispatch_nufft2(positions, rfftn_array, shape)"
    ndim = _check_positions(name, positions, shape)
    rfftn_array = jnp.asarray(rfftn_array)
    half_shape = (*shape[:-1], shape[-1] // 2 + 1)
    if rfftn_array.shape[-ndim:] != half_shape or rfftn_array.ndim not in (
        ndim,
        ndim + 1,
    ):
        raise ValueError(
            f"Found invalid value for `{name}`. The `rfftn_array` must have shape "
            f"`{half_shape}`, with an optional leading batch axis, but got "
            f"`rfftn_array.shape = {rfftn_array.shape}`."
        )
    real_dtype = jnp.finfo(jnp.result_type(rfftn_array, 0j)).dtype
    dtype = jnp.result_type(positions, real_dtype, pixel_size, 0.0)
    kernel_name = "dispatch_nufft2(..., eps, upsample_factor)"
    _check_eps_and_upsample_factor(kernel_name, eps, upsample_factor)
    positions = jnp.asarray(positions, dtype)
    spectrum = rfftn_array.astype(jnp.result_type(dtype, 1j))
    spectrum = spectrum if rfftn_array.ndim == ndim + 1 else spectrum[None]
    if CRYOJAX_FINUFFT_BACKEND == "jax-finufft":
        values = _jax_finufft_nufft2(
            positions, spectrum, shape, pixel_size, eps, upsample_factor, options
        )
    else:
        use_triton_fwd, use_triton_bwd = resolve_enable_triton(enable_triton)
        kernel, sigma = _make_kernel(
            kernel_name,
            eps,
            upsample_factor,
            shape=shape,
            dtype=dtype,
        )
        fine_shape = tuple(fine_grid_size(n, sigma, kernel.width) for n in shape)
        u = _fine_coordinates(positions, shape, fine_shape, pixel_size)
        # Halving an even last axis's Nyquist column gives it w = 1: the fine grid's
        # `irfftn` doubles every column it holds as interior
        spectrum = _deconvolve(spectrum, kernel, shape, fine_shape, adjoint=True)
        grid = jnp.fft.irfftn(
            _pad(spectrum, shape, fine_shape),
            s=fine_shape,
            axes=tuple(range(1, ndim + 1)),
        )
        values = _interp_dispatch(u, grid, kernel, use_triton_fwd, use_triton_bwd)
    return values if rfftn_array.ndim == ndim + 1 else values[0]


#
# Checks
#
def _check_positions(name, positions, shape) -> int:
    ndim = len(shape)
    if ndim not in (2, 3) or jnp.ndim(positions) != 2 or jnp.shape(positions)[-1] != ndim:
        raise ValueError(
            f"Found invalid value for `{name}`. The `shape` must be 2D or 3D, and "
            "`positions` must have shape `(M, d)`, one coordinate per dimension, but got "
            f"`shape = {shape}` and `positions.shape = {jnp.shape(positions)}`."
        )
    return ndim


def _check_eps_and_upsample_factor(name, eps, upsample_factor):
    if not eps > 0:
        raise ValueError(
            f"Found invalid value for `{name}`. The `eps` must be positive, but got "
            f"`eps = {eps}`."
        )
    if isinstance(upsample_factor, str):
        is_valid = upsample_factor == "auto"
    else:
        is_valid = upsample_factor > 1
    if not is_valid:
        raise ValueError(
            f"Found invalid value for `{name}`. The `upsample_factor` must be "
            f'`"auto"` or greater than 1, but got `upsample_factor = {upsample_factor}`.'
        )


def _make_kernel(name, eps, upsample_factor, *, shape, dtype):
    """The native backend's kernel and upsample factor, with `"auto"` resolved, warning
    where finufft 2.6 warns or errors."""
    is_auto = isinstance(upsample_factor, str)
    # finufft include/finufft/makeplan.hpp:147
    if not is_auto and not (
        _MIN_USEFUL_UPSAMPLE_FACTOR <= upsample_factor <= _MAX_USEFUL_UPSAMPLE_FACTOR
    ):
        warnings.warn(
            f"Found `{name}` with `upsample_factor = {upsample_factor}`, outside "
            f"[{_MIN_USEFUL_UPSAMPLE_FACTOR}, {_MAX_USEFUL_UPSAMPLE_FACTOR}], where "
            "finufft finds it unlikely to help. To fix, set `upsample_factor` within "
            'that range or to `"auto"`.',
            UserWarning,
            stacklevel=3,
        )
    eps_mach = float(jnp.finfo(dtype).eps)
    x64_fix = (
        ', or enable 64-bit precision with `jax.config.update("jax_enable_x64", True)`'
        if dtype == np.float32
        else ""
    )
    # finufft include/finufft/makeplan.hpp:159, as with its `allow_eps_too_small`
    is_below_eps_mach = eps < eps_mach
    if is_below_eps_mach:
        warnings.warn(
            f"Found `{name}` with `eps = {eps}`, below the machine epsilon of {dtype}, "
            f"{eps_mach:.2g}; continuing with `eps = {eps_mach:.2g}`, which is out of "
            f"reach too. To fix, increase `eps`{x64_fix}.",
            UserWarning,
            stacklevel=3,
        )
        eps = eps_mach
    sigma = resolve_upsample_factor(
        upsample_factor, ndim=len(shape), eps=eps, dtype=dtype
    )
    # finufft include/finufft/setpts.hpp:22. Both fail at `eps_mach`, warned above
    limits = nufft_accuracy_limits(shape, eps=eps, upsample_factor=sigma, dtype=dtype)
    if not is_below_eps_mach and eps < limits.rounding_floor:
        advised = _round_up(limits.rounding_floor, 2)
        warnings.warn(
            f"Found `{name}` with `eps = {eps}`, below finufft's rounding floor for "
            f"`shape = {shape}` in {dtype}, {limits.rounding_floor:.2e}. To fix, set "
            f"`eps` to at least {advised:.1e}{x64_fix}.",
            UserWarning,
            stacklevel=3,
        )
    if not is_below_eps_mach and sigma < limits.min_upsample_factor:
        # "auto" fails only when no factor up to its maximum, 2.5, reaches `eps`
        if is_auto:
            message = (
                f"Found `{name}` with `eps = {eps}`, out of reach for "
                f"`shape = {shape}` in {dtype}: no `upsample_factor` up to {sigma} "
                f'reaches it, and `"auto"` uses {sigma}. '
                f"To fix, increase `eps`{x64_fix}."
            )
        elif math.isinf(limits.min_upsample_factor):
            message = (
                f"Found `{name}` with `upsample_factor = {sigma}`, too small for "
                f"`eps = {eps}` with `shape = {shape}` in {dtype}: no "
                "`upsample_factor` reaches it at the kernel width in use, "
                f"{limits.width}. To fix, increase `eps`{x64_fix}."
            )
        else:
            needed = _round_up(limits.min_upsample_factor, 3)
            auto = ' or to `"auto"`' if needed <= 2.5 else ""
            message = (
                f"Found `{name}` with `upsample_factor = {sigma}`, too small for "
                f"`eps = {eps}` with `shape = {shape}` in {dtype}: the kernel width in "
                f"use, {limits.width}, reaches it only for `upsample_factor` of at "
                f"least {needed:.3g}. To fix, set `upsample_factor` to at least "
                f"{needed:.3g}{auto}."
            )
        warnings.warn(message, UserWarning, stacklevel=3)
    return make_pswf_kernel(eps, sigma, len(shape), dtype), sigma


def _round_up(x, digits):
    """`x` rounded up to `digits` significant figures, so that a fix it names works."""
    scale = 10.0 ** (math.floor(math.log10(x)) - digits + 1)
    return math.ceil(x / scale) * scale


#
# Native backend
#
def _fine_coordinates(positions, shape, fine_shape, pixel_size):
    """`u_a = (m_a / n_a) t_a`, outside the `custom_vjp`s so that autodiff gives the
    `positions` and `pixel_size` derivatives."""
    n, m = np.array(shape[::-1]), np.array(fine_shape[::-1])
    dtype = positions.dtype
    return jnp.asarray(m / n, dtype) * (
        jnp.asarray(n // 2, dtype) + positions / jnp.asarray(pixel_size, dtype)
    )


def _crop(fine_spectrum, shape):
    """Keep `shape`'s rfft half grid: rows `0 .. (n+1)//2 - 1` and the last `n//2` on
    each full axis, columns `0 .. n_x//2`."""
    for axis, n in enumerate(shape[:-1], start=1):
        m = fine_spectrum.shape[axis]
        fine_spectrum = jnp.concatenate(
            [
                jax.lax.slice_in_dim(fine_spectrum, 0, (n + 1) // 2, axis=axis),
                jax.lax.slice_in_dim(fine_spectrum, m - n // 2, m, axis=axis),
            ],
            axis=axis,
        )
    return fine_spectrum[..., : shape[-1] // 2 + 1]


def _pad(spectrum, shape, fine_shape):
    """Zero-pad `shape`'s rfft half grid into `fine_shape`'s; the inverse of `_crop`."""
    spectrum = jnp.pad(
        spectrum,
        [(0, 0)] * (spectrum.ndim - 1) + [(0, fine_shape[-1] // 2 - shape[-1] // 2)],
    )
    for axis, (n, m) in enumerate(zip(shape[:-1], fine_shape[:-1]), start=1):
        head = jax.lax.slice_in_dim(spectrum, 0, (n + 1) // 2, axis=axis)
        tail = jax.lax.slice_in_dim(spectrum, (n + 1) // 2, n, axis=axis)
        zeros_shape = list(spectrum.shape)
        zeros_shape[axis] = m - n
        zeros = jnp.zeros(zeros_shape, spectrum.dtype)
        spectrum = jnp.concatenate([head, zeros, tail], axis=axis)
    return spectrum


def _deconvolve(spectrum, kernel, shape, fine_shape, *, adjoint=False):
    """Divide by the kernel's Fourier series, one axis at a time. For type 2
    (`adjoint`), also scale by `prod(m) / prod(n)` and halve an even Nyquist column."""
    real_dtype = jnp.finfo(spectrum.dtype).dtype
    ndim = len(shape)
    for axis, (n, m) in enumerate(zip(shape, fine_shape)):
        is_last = axis == ndim - 1
        factor = 1 / kernel_fourier_series(kernel, n, m, rfft=is_last, dtype=real_dtype)
        if adjoint:
            factor = factor * (m / n)
            if is_last and n % 2 == 0:
                factor[-1] /= 2
        factor = jnp.asarray(factor, real_dtype).reshape((-1,) + (1,) * (ndim - 1 - axis))
        spectrum = spectrum * factor
    return spectrum


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5))
def _spread_dispatch(u, c, fine_shape, kernel, use_triton_fwd, use_triton_bwd):
    if use_triton_fwd:
        return _spread_with_triton(u, c, fine_shape, kernel)
    return spread(u, c, fine_shape, kernel)


def _spread_dispatch_fwd(u, c, fine_shape, kernel, use_triton_fwd, use_triton_bwd):
    if use_triton_fwd:
        grid = _spread_with_triton(u, c, fine_shape, kernel)
    else:
        grid = spread(u, c, fine_shape, kernel)
    return grid, (u, c)


def _spread_dispatch_bwd(fine_shape, kernel, use_triton_fwd, use_triton_bwd, res, g_bar):
    del use_triton_fwd
    u, c = res
    if use_triton_bwd:
        c_bar, u_bar = _interp_with_triton(
            u, g_bar, c, fine_shape, kernel, values=True, positions=True
        )
    else:
        u_bar, c_bar = spread_bwd(u, c, g_bar, kernel)
    return match_varying_axes((u_bar, c_bar), res)


_spread_dispatch.defvjp(_spread_dispatch_fwd, _spread_dispatch_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _interp_dispatch(u, g, kernel, use_triton_fwd, use_triton_bwd):
    if use_triton_fwd:
        values, _ = _interp_with_triton(
            u, g, None, g.shape[1:], kernel, values=True, positions=False
        )
        return values
    return interp(u, g, kernel)


def _interp_dispatch_fwd(u, g, kernel, use_triton_fwd, use_triton_bwd):
    if use_triton_fwd:
        values, _ = _interp_with_triton(
            u, g, None, g.shape[1:], kernel, values=True, positions=False
        )
    else:
        values = interp(u, g, kernel)
    return values, (u, g)


def _interp_dispatch_bwd(kernel, use_triton_fwd, use_triton_bwd, res, f_bar):
    del use_triton_fwd
    u, g = res
    if use_triton_bwd:
        g_bar = _spread_with_triton(u, f_bar, g.shape[1:], kernel)
        _, u_bar = _interp_with_triton(
            u, g, f_bar, g.shape[1:], kernel, values=False, positions=True
        )
    else:
        u_bar, g_bar = interp_bwd(u, g, f_bar, kernel)
    return match_varying_axes((u_bar, g_bar), res)


_interp_dispatch.defvjp(_interp_dispatch_fwd, _interp_dispatch_bwd)


def _spread_with_triton(
    u: Float[Array, "M d"],
    c: Float[Array, "R M"],
    fine_shape: tuple[int, ...],
    kernel: PSWFKernel,
) -> Float[Array, "R ..."]:
    return triton.spread(u, c, fine_shape, triton.make_kernel_key(kernel))


def _interp_with_triton(
    u: Float[Array, "M d"],
    g: Float[Array, "R ..."],
    weights: Float[Array, "R M"] | None,
    fine_shape: tuple[int, ...],
    kernel: PSWFKernel,
    *,
    values: bool,
    positions: bool,
) -> tuple[Float[Array, "R M"] | None, Float[Array, "M d"] | None]:
    """Values `(R, M)` and/or `sum_r weights_r grad_u interp(u, g_r)`, `(M, d)`."""
    return triton.interp(
        u, g, weights, fine_shape, triton.make_kernel_key(kernel), values, positions
    )


#
# jax-finufft backend
#
def _jax_finufft_nufft1(positions, c, shape, pixel_size, eps, upsample_factor, options):
    _check_jax_finufft()
    if positions.shape[0] == 0:
        half_shape = (c.shape[0], *shape[:-1], shape[-1] // 2 + 1)
        return jnp.zeros(half_shape, jnp.result_type(c, 1j))
    options = {} if options is None else dict(options)
    opts = options.pop("opts", None) or _make_jax_finufft_opts(upsample_factor, 1)
    # An odd last axis holds 0 .. n_x // 2 first: `convert_fftn_to_rfftn` would give
    # `+n/2` where an even full axis meets an even last axis's Nyquist column
    modes = (*shape[:-1], shape[-1] + 1 - shape[-1] % 2)
    spectrum = jax_finufft.nufft1(  # type: ignore
        modes,
        c.astype(jnp.result_type(c, 1j)),
        *_angles(positions, shape, pixel_size),
        iflag=-1,
        eps=eps,
        opts=opts,
        **options,
    )
    if not _is_fft_ordered(opts, finufft_type=1):
        spectrum = jnp.fft.ifftshift(spectrum, axes=tuple(range(1, len(shape) + 1)))
    return spectrum[..., : shape[-1] // 2 + 1]


def _jax_finufft_nufft2(
    positions, spectrum, shape, pixel_size, eps, upsample_factor, options
):
    _check_jax_finufft()
    real_dtype = jnp.finfo(spectrum.dtype).dtype
    if positions.shape[0] == 0:
        return jnp.zeros((spectrum.shape[0], 0), real_dtype)
    options = {} if options is None else dict(options)
    opts = options.pop("opts", None) or _make_jax_finufft_opts(upsample_factor, 2)
    grid = _hermitian_grid(spectrum, shape)
    if not _is_fft_ordered(opts, finufft_type=2):
        grid = jnp.fft.fftshift(grid, axes=tuple(range(1, len(shape) + 1)))
    values = jax_finufft.nufft2(  # type: ignore
        grid,
        *_angles(positions, shape, pixel_size),
        iflag=1,
        eps=eps,
        opts=opts,
        **options,
    )
    return (values.real / math.prod(shape)).astype(real_dtype)


def _angles(positions, shape, pixel_size):
    """finufft's angles `2 pi t_a / n_a` in `[-pi, pi)`, one array per axis of `shape`."""
    n = np.array(shape[::-1])
    dtype = positions.dtype
    t = jnp.asarray(n // 2, dtype) + positions / jnp.asarray(pixel_size, dtype)
    angles = jnp.mod(jnp.asarray(2 * np.pi / n, dtype) * t + np.pi, 2 * np.pi) - np.pi
    return [angles[:, a] for a in reversed(range(len(shape)))]


def _hermitian_grid(spectrum, shape):
    """`G[k] = w_k F[k] / 2`, `G[-k] = conj(G[k])` in FFT order, padded to `n + 1` on
    even axes so that both `+-n/2` exist."""
    n_x = shape[-1]
    column_weights = np.ones(n_x // 2 + 1)
    column_weights[0] = 0.5
    if n_x % 2 == 0:
        column_weights[-1] = 0.5
    grid = spectrum * jnp.asarray(column_weights, jnp.finfo(spectrum.dtype).dtype)
    # Columns 0 .. n_x//2, then the negative ones, n_x//2 of them for odd and even n_x
    grid = jnp.pad(grid, [(0, 0)] * len(shape) + [(0, n_x // 2)])
    for axis, n in enumerate(shape[:-1], start=1):
        if n % 2 == 0:
            grid = jnp.insert(grid, n // 2, 0, axis=axis)
    axes = tuple(range(1, len(shape) + 1))
    negated = jnp.roll(jnp.flip(grid, axes), 1, axes)
    return grid + jnp.conj(negated)


def _is_fft_ordered(opts, finufft_type):
    """Whether jax-finufft's forward options, `Opts` or `NestedOpts`, set `modeord`."""
    forward = (
        getattr(opts, "forward", None)
        or getattr(opts, f"type{finufft_type}", None)
        or opts
    )
    return bool(getattr(forward, "modeord", False))


def _make_jax_finufft_opts(upsample_factor, finufft_type):
    """`CRYOJAX_SCATTER_METHOD` on the pass that spreads: type 1's forward (and its
    JVP), type 2's backward; interpolation, and `"auto"`, keep cuFINUFFT's default."""
    assert Opts is not None and NestedOpts is not None
    kwargs = {}
    if upsample_factor != "auto":
        kwargs.update(upsampfac=upsample_factor, gpu_upsampfac=upsample_factor)
    if CRYOJAX_SCATTER_METHOD == "auto":
        return Opts(modeord=True, **kwargs)
    # Not FFT-ordered: jax-finufft 1.4's point derivatives take `NestedOpts`' `modeord`
    # as 0
    gpu_methods = {"per-point": 1, "tiled-per-point": 2, "tiled-per-cell": 3}
    method = gpu_methods[CRYOJAX_SCATTER_METHOD]
    interp = Opts(**kwargs)
    spread = Opts(gpu_method=method, **kwargs)
    if finufft_type == 1:
        return NestedOpts(forward=spread, backward=interp)
    return NestedOpts(forward=interp, backward=spread)


def _check_jax_finufft():
    if jax_finufft is None:
        raise RuntimeError(
            "Tried to use the `jax-finufft` non-uniform FFT backend "
            "(set via the `CRYOJAX_FINUFFT_BACKEND` environment "
            "variable), but `jax-finufft` is not installed. "
            "See https://github.com/flatironinstitute/jax-finufft "
            "for installation instructions."
        ) from JAX_FINUFFT_IMPORT_ERROR
