"""Private helpers shared across `cryojax.ndimage`, in two groups:

- GPU kernel machinery shared by the spreading and NUFFT kernels: block sizing,
  lane masks, `enable_triton` resolution, and the helpers the forward-mode (JVP)
  rules are built from.
- The bincount shared by the radial averages and the Fourier correlations.
- The spread-width rule shared by `variance_to_nspread` and `with_calibration`.
"""

import operator
from collections.abc import Mapping
from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap
from jax.custom_derivatives import SymbolicZero

from .._config import CRYOJAX_ENABLE_TRITON, CRYOJAX_TRITON_BLOCK_SIZE
from . import _triton


# -----------------------------------------------------------------------------
# GPU kernels
# -----------------------------------------------------------------------------


def choose_block_size(n_spread: int, ndim: int) -> int:
    """Number of points each GPU kernel program handles.

    Empirically tuned across three GPU generations (Ampere RTX 3090, Hopper
    H100 PCIe, Blackwell RTX PRO 6000; both 2D and 3D -- see project memory
    for the full sweep) -- unlike the original per-instruction-budget
    formula this replaces, whose rationale (bounding Python-unrolled
    instruction count) no longer applies now that the kernel uses
    `jax.lax.fori_loop`. A flat `block_size=128` is the best overall choice
    across all three architectures and both dimensionalities. Override via
    the `CRYOJAX_TRITON_BLOCK_SIZE` environment variable if you've
    benchmarked a better value for your own (GPU, M, n_spread) --
    deliberately not a function parameter, to keep the number of ways to
    configure this down to one.
    """
    del n_spread, ndim  # kept for API stability; the flat default doesn't use them
    if CRYOJAX_TRITON_BLOCK_SIZE is not None:
        return CRYOJAX_TRITON_BLOCK_SIZE
    return 128


def resolve_enable_triton(
    enable_triton: bool | Mapping[str, bool] | None,
) -> tuple[bool, bool]:
    """Resolve `enable_triton` (see `api.py`) to `(use_triton_fwd,
    use_triton_bwd)`, against the `CRYOJAX_ENABLE_TRITON` env var default,
    and fail fast if GPU kernels are requested without a GPU available (rather
    than deferring to whatever error the kernel launch itself would raise)."""
    if enable_triton is None:
        use_fwd = use_bwd = CRYOJAX_ENABLE_TRITON
    elif isinstance(enable_triton, bool):
        use_fwd = use_bwd = enable_triton
    elif isinstance(enable_triton, Mapping):
        use_fwd = enable_triton.get("fwd", CRYOJAX_ENABLE_TRITON)
        use_bwd = enable_triton.get("bwd", CRYOJAX_ENABLE_TRITON)
    else:
        raise TypeError(
            "`enable_triton` must be `None`, a `bool`, or a mapping with "
            f"'fwd'/'bwd' keys, got {type(enable_triton)}."
        )
    if (use_fwd or use_bwd) and jax.default_backend() != "gpu":
        raise RuntimeError(
            "`enable_triton` requires a CUDA GPU (the Triton backend), "
            f"but the current JAX default backend is {jax.default_backend()!r}. "
            "Pass `enable_triton=False` (or leave it unset, along with "
            "`CRYOJAX_ENABLE_TRITON`) to use the pure-JAX backend instead."
        )
    if (use_fwd or use_bwd) and _triton.jt is None:
        raise RuntimeError(
            "`enable_triton` requires `jax-triton`, which is not installed. "
            'Install it with `pip install "cryojax[triton]"`, or pass '
            "`enable_triton=False` to use the pure-JAX backend instead."
        )
    return use_fwd, use_bwd


def is_zero(tangent) -> bool:
    return isinstance(tangent, SymbolicZero)


def add(*terms):
    """Sum of the non-`None` terms; `None` when there are none."""
    terms = [t for t in terms if t is not None]
    return reduce(operator.add, terms) if terms else None


def mul(a, b):
    return None if a is None or b is None else a * b


def neg(x):
    return None if x is None else -x


def jvp_over_nonzero(fn, args, tangents):
    """`jax.jvp(fn, args, tangents)` over only the arguments whose tangent is not
    `None`; the rest are closed over as constants, so no zero term is traced."""
    nonzero = [k for k, t in enumerate(tangents) if t is not None]

    def fn_nonzero(*nonzero_vals):
        full = list(args)
        for k, v in zip(nonzero, nonzero_vals):
            full[k] = v
        return fn(*full)

    return jax.jvp(
        fn_nonzero, tuple(args[k] for k in nonzero), tuple(tangents[k] for k in nonzero)
    )


def like_operands(tangents, operand, dtype):
    """A stack of directions laid out like the kernel operand it pairs with: `tangents`
    has a leading direction axis and the result is `(n_directions, *operand.shape)`,
    flattened if the operand is, broadcast if the operand is."""
    tangents = jnp.asarray(tangents, dtype=dtype)
    n_directions = tangents.shape[0]
    if tangents.ndim - 1 > operand.ndim:
        tangents = tangents.reshape(n_directions, -1)
    lead = (1,) * (operand.ndim - (tangents.ndim - 1))
    tangents = tangents.reshape(n_directions, *lead, *tangents.shape[1:])
    return jnp.broadcast_to(tangents, (n_directions, *operand.shape))


#: Directions one tangent launch handles; a larger batch of directions is chunked across
#: launches, never refused. The direction loop is unrolled inside the neighbour loop --
#: each direction adds a per-point tangent block and, in the gather, its own accumulators
#: of `block_size` lanes -- so this is a register budget, not a capability. Measured on
#: an RTX PRO 5000 (float64, 100k points, 192^2, n_spread 7): the cost per added
#: direction is flat from 2 to 12 directions and rises ~1.8x at 16, so 12 sits below
#: the knee with float32 having more headroom.
MAX_JVP_DIRECTIONS = 12


def tangent_operands(nonzero_tangents, nonzero_operands, nonzero_names, dtype):
    """Kernel operands for a stack of directions: scalars `(n_directions,)`, images
    flattened, everything else `(n_directions, *operand.shape)`."""
    n_directions = nonzero_tangents[0].shape[0]
    operands = []
    for t, operand, name in zip(nonzero_tangents, nonzero_operands, nonzero_names):
        if name == "pix":
            operands.append(jnp.asarray(t, dtype=dtype).reshape(n_directions))
        elif name == "g":
            operands.append(like_operands(t, operand, dtype).reshape(-1))
        else:
            operands.append(like_operands(t, operand, dtype))
    return tuple(operands)


def chunk_directions(impl, n_directions, tangents):
    """Run `impl` on chunks of at most `MAX_JVP_DIRECTIONS` directions and
    concatenate the tangents along the direction axis."""
    outs = [
        impl(tuple(x[start : start + MAX_JVP_DIRECTIONS] for x in tangents))
        for start in range(0, n_directions, MAX_JVP_DIRECTIONS)
    ]
    if len(outs) == 1:
        return outs[0]
    return jax.tree.map(lambda *ts: jnp.concatenate(ts, axis=0), *outs)


def batchable(single, n_primals, impl):
    """`single` (one direction) as a `custom_vmap` function whose batching rule sends a
    `jax.vmap` over tangents at ONE primal point to `impl` (all directions in one
    kernel, chunked by `MAX_JVP_DIRECTIONS`). A `vmap` that also batches the primals --
    different point sets -- has nothing to share and takes the kernels' generic
    batching."""
    fn = custom_vmap(single)

    @fn.def_vmap
    def _rule(axis_size, in_batched, *args):
        primals, tangents = args[:n_primals], args[n_primals:]
        batched = lambda out: (out, jax.tree.map(lambda _: True, out))
        if any(in_batched[:n_primals]):
            in_axes = tuple(0 if b else None for b in in_batched)
            with _triton.counting_point_sets(axis_size):
                return batched(jax.vmap(single, in_axes=in_axes)(*args))
        tangents = tuple(
            t if b else jnp.broadcast_to(t, (axis_size, *jnp.shape(t)))
            for t, b in zip(tangents, in_batched[n_primals:])
        )
        return batched(
            chunk_directions(lambda ts: impl(primals, ts), axis_size, tangents)
        )

    return fn


# -----------------------------------------------------------------------------
# Spread widths
# -----------------------------------------------------------------------------


def n_spread_per_variance(variance, pixel_size, n_sigma):
    """`variance_to_nspread`'s width for each variance, with numpy."""
    variance = np.asarray(variance)
    if not np.all(np.isfinite(variance) & (variance >= 0)):
        raise ValueError(
            "Spread widths need finite, non-negative variances. Got "
            f"{np.sum(~np.isfinite(variance))} non-finite and "
            f"{np.sum(variance < 0)} negative."
        )
    n_spread = 2.0 * n_sigma * np.sqrt(variance) / float(pixel_size)
    # The window moves a whole pixel at a time, so its nearer edge can sit half a
    # pixel closer to the point than `n_spread / 2`.
    return np.ceil(n_spread).astype(int) + 1


# -----------------------------------------------------------------------------
# Radial averages and Fourier correlations
# -----------------------------------------------------------------------------


def bincount(indices, weights=None, *, length):
    """`jnp.bincount` into interleaved copies of the bins, summed after: a single copy
    serialises every GPU thread on a few bins, and one float32 sum per bin loses
    precision as it fills. As many copies as elements per bin, up to 1024, past which
    the contention is gone. `weights` may have trailing axes, each summed per bin: one
    index per row.
    """
    copies = max(1, min(1024, indices.size // length))
    lane = jnp.arange(indices.size, dtype=indices.dtype) % copies
    # Out-of-range indices are dropped, as `jnp.bincount` drops them.
    index = jnp.where(indices < length, lane * length + indices, copies * length)
    if weights is None or weights.ndim == 1:
        counts = jnp.bincount(index, weights=weights, length=copies * length)
    else:
        counts = jnp.zeros((copies * length, *weights.shape[1:]), weights.dtype)
        counts = counts.at[index].add(weights, mode="drop")
    return counts.reshape(copies, length, *counts.shape[1:]).sum(axis=0)


# A `tuple` `n_spread`, `((width, count), ...)`, spreads consecutive runs of points at
# their own widths.


def points_per_value(values):
    """Which of `values` (coordinates, amplitude, variance, pixel size, ...) hold one
    value per point."""
    m = jnp.shape(values[0])[0]
    return tuple(jnp.ndim(v) == 1 and jnp.shape(v)[0] == m for v in values)


def run_slices(runs):
    """`(width, start, stop)` of each run."""
    start = 0
    for width, count in runs:
        yield width, start, start + count
        start += count


def take_points(values, per_point, start, stop, axis):
    """The points `start:stop` of the per-point `values`, along `axis`."""
    return tuple(
        jax.lax.slice_in_dim(v, start, stop, axis=axis) if p else v
        for v, p in zip(values, per_point)
    )


def gather_runs(runs, res, nonzero_tangents, nonzero, gather):
    """A gather's outputs (per coordinate, amplitude, variance, pixel size) for each
    of `runs`, `gather(width, res, tangents)`: per-point outputs joined, shared ones
    summed. Tangent outputs (`nonzero` given) lead with the direction axis."""
    per_point = points_per_value(res)
    tangent_per_point = [p for p, nz in zip((*per_point, False), nonzero) if nz]
    axis = 1 if nonzero else 0
    outs = []
    for width, start, stop in run_slices(runs):
        if start == stop:
            continue
        r = take_points(res, per_point, start, stop, 0)
        t = take_points(nonzero_tangents, tangent_per_point, start, stop, 1)
        outs.append(gather(width, r, t))
    return tuple(
        jnp.concatenate(parts, axis=axis) if p else sum(parts)
        for p, parts in zip(per_point, zip(*outs))
    )
