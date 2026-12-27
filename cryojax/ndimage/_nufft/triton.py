"""Triton GPU kernels for the native NUFFT's PSWF spreading and interpolation, in
the tap convention of `spread.py`.

A program takes `block_size` points and evaluates their tap weights once by Horner, the
coefficients baked in from a static `kernel_key`; the neighbourhood walk is a loop per
axis (unrolling the taps slows compiles). The scatter atomically adds into a zeros
buffer (see `launch`), the gather is a masked load. As in `_spreading/triton.py`,
each wrapper's `jax.custom_jvp` tangent is a tangent-only kernel, specialized on
symbolic zeros and batched over directions.
"""

import dataclasses
import itertools
import math
from functools import cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap
from jaxtyping import Array, Float

from ..._config import CRYOJAX_SCATTER_METHOD
from .._internal import add, batchable, choose_block_size, is_zero, mul
from .._triton import (
    Value,
    Writer,
    choose_spread_method,
    counting_point_sets,
    launch,
    spread_by_subproblems,
)
from .kernel import PSWFKernel, derivative_coefficients


def make_kernel_key(kernel: PSWFKernel) -> tuple[int, int, bytes]:
    """The static `(width, degree, coefficient bytes)` the kernels are built from."""
    coefficients = np.ascontiguousarray(kernel.coefficients, np.float64)
    return kernel.width, coefficients.shape[1] - 1, coefficients.tobytes()


@partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def spread(
    u: Float[Array, "M d"],
    c: Float[Array, "R M"],
    fine_shape: tuple[int, ...],
    kernel_key: tuple[int, int, bytes],
) -> Float[Array, "R ..."]:
    """Spread the `R` strength vectors `c` onto the periodic grid `fine_shape`, as
    `spread.spread`. A `jax.vmap` over `c` alone runs one launch."""

    def spread_one(u, c):
        return _spread(u, c, fine_shape, kernel_key)

    batchable = custom_vmap(spread_one)

    @batchable.def_vmap
    def _rule(axis_size, in_batched, u, c):
        if in_batched[0]:
            in_axes = (0, 0 if in_batched[1] else None)
            with counting_point_sets(axis_size):
                return jax.vmap(spread_one, in_axes=in_axes)(u, c), True
        # Explicit sizes, not -1: any of them may be 0
        _, num_grids, num_points = c.shape
        grids = spread_one(u, c.reshape(axis_size * num_grids, num_points))
        return grids.reshape(axis_size, num_grids, *fine_shape), True

    return batchable(u, c)


@partial(jax.custom_jvp, nondiff_argnums=(3, 4, 5, 6))
def interp(
    u: Float[Array, "M d"],
    g: Float[Array, "R ..."],
    weights: Float[Array, "R M"] | None,
    fine_shape: tuple[int, ...],
    kernel_key: tuple[int, int, bytes],
    values: bool,
    positions: bool,
) -> tuple[Float[Array, "R M"] | None, Float[Array, "M d"] | None]:
    """Interpolate the `R` periodic grids `g` at `u` (`values`) and/or compute
    `sum_r weights_r grad_u interp(u, g_r)` (`positions`), as `spread.py`. A `jax.vmap`
    over `g` and `weights` with `u` unbatched runs one launch."""
    weights = (weights,) if positions else ()

    def interp_one(u, g, *weights):
        out = _interp(u, g, weights, fine_shape, kernel_key, values, positions, 1)
        return (*out[:-1], out[-1][0]) if positions else out

    batchable = custom_vmap(interp_one)

    @batchable.def_vmap
    def _rule(axis_size, in_batched, u, g, *weights):
        out_batched = (True,) * (values + positions)
        if in_batched[0]:
            in_axes = tuple(0 if b else None for b in in_batched)
            return jax.vmap(interp_one, in_axes=in_axes)(u, g, *weights), out_batched
        # Explicit sizes, not -1: any of them may be 0
        num_grids, flat = (g.shape[1] if in_batched[1] else g.shape[0]), []
        for x, b in zip((g, *weights), in_batched[1:]):
            x = x if b else jnp.broadcast_to(x, (axis_size, *x.shape))
            flat.append(x.reshape(axis_size * num_grids, *x.shape[2:]))
        g, *weights = flat
        out = _interp(u, g, weights, fine_shape, kernel_key, values, positions, axis_size)
        if values:
            out = (out[0].reshape(axis_size, num_grids, u.shape[0]), *out[1:])
        return out, out_batched

    out = list(batchable(u, g, *weights))
    return (out.pop(0) if values else None), (out.pop(0) if positions else None)


#
# Forward-mode rules: the primal kernel and a separate tangent-only kernel, never
# fused, so that `jax.linearize` keeps the primal (see `_spreading/triton.py`)
#
def _spread_jvp(fine_shape, kernel_key, primals, tangents):
    out = spread(*primals, fine_shape, kernel_key)
    if all(is_zero(t) for t in tangents):
        return out, jnp.zeros_like(out)
    return out, spread_tangent(*primals, tangents, fine_shape, kernel_key)


spread.defjvp(_spread_jvp, symbolic_zeros=True)


def _interp_jvp(fine_shape, kernel_key, values, positions, primals, tangents):
    out = interp(*primals, fine_shape, kernel_key, values, positions)
    tangents = tangents[: 2 + positions]
    if all(is_zero(t) for t in tangents):
        return out, jax.tree.map(jnp.zeros_like, out)
    return out, interp_tangent(
        *primals, tangents, fine_shape, kernel_key, values, positions
    )


interp.defjvp(_interp_jvp, symbolic_zeros=True)


def spread_tangent(u, c, tangents, fine_shape, kernel_key):
    """The tangent of `spread` for `tangents = (tu, tc)`, symbolic zeros
    dropped at trace time. Under `jax.vmap` over the tangents, one launch."""
    nonzero = tuple(not is_zero(t) for t in tangents)
    fn = _spread_tangent_batchable(fine_shape, kernel_key, nonzero)
    return fn(u, c, *(t for t in tangents if not is_zero(t)))


def interp_tangent(u, g, weights, tangents, fine_shape, kernel_key, values, positions):
    """The tangent of `interp` for `tangents = (tu, tg[, tweights])`,
    symbolic zeros dropped at trace time. Under `jax.vmap` over the tangents, one
    launch."""
    nonzero = tuple(not is_zero(t) for t in tangents)
    fn = _interp_tangent_batchable(fine_shape, kernel_key, values, positions, nonzero)
    primals = (u, g, weights) if positions else (u, g)
    out = list(fn(*primals, *(t for t in tangents if not is_zero(t))))
    return (out.pop(0) if values else None), (out.pop(0) if positions else None)


@cache
def _spread_tangent_batchable(fine_shape, kernel_key, nonzero):
    def impl(primals, tangents):
        return _spread_tangent(*primals, tangents, nonzero, fine_shape, kernel_key)

    def single(u, c, *tangents):
        return impl((u, c), tuple(t[None] for t in tangents))[0]

    return batchable(single, 2, impl)


@cache
def _interp_tangent_batchable(fine_shape, kernel_key, values, positions, nonzero):
    num_primals = 2 + positions

    def impl(primals, tangents):
        u, g, *weights = primals
        return _interp_tangent(
            u,
            g,
            weights[0] if positions else None,
            tangents,
            nonzero,
            fine_shape,
            kernel_key,
            values,
            positions,
        )

    def single(*args):
        primals, tangents = args[:num_primals], args[num_primals:]
        return tuple(x[0] for x in impl(primals, tuple(t[None] for t in tangents)))

    return batchable(single, num_primals, impl)


#
# Calls
#
def _spread(u, c, fine_shape, kernel_key):
    (num_grids, num_points), dtype = c.shape, u.dtype
    size = math.prod(fine_shape)
    if num_grids == 0 or num_points == 0:
        return jnp.zeros((num_grids, *fine_shape), dtype)
    cells = num_grids * num_points * kernel_key[0] ** len(fine_shape)
    method = choose_spread_method(
        CRYOJAX_SCATTER_METHOD, fine_shape, kernel_key[0], dtype, cells
    )
    if method is not None:
        model = _Scatter(kernel_key, None)
        (out,) = spread_by_subproblems(
            u[None], [c[None]], fine_shape, kernel_key[0], model, num_grids, 1, method
        )
        return out
    block_size = choose_block_size(kernel_key[0], len(fine_shape))
    build = partial(
        _make_spread_kernel, fine_shape, kernel_key, num_grids, block_size, num_points
    )
    (grids,) = launch(
        build,
        [*u.T, c.astype(dtype)],
        [(num_grids, size)],
        True,
        math.ceil(num_points / block_size),
        dtype,
        "nufft_spread",
    )
    return grids.reshape(num_grids, *fine_shape)


def _interp(u, g, weights, fine_shape, kernel_key, values, positions, num_groups):
    """`(values (R, M), u_bar (num_groups, M, d))`, those requested; the `R` grids form
    `num_groups` consecutive groups, each reducing its own `u_bar`."""
    (num_points, ndim), num_grids, dtype = u.shape, g.shape[0], u.dtype
    out_shapes = [(num_grids, num_points)] if values else []
    if positions:
        out_shapes += [(num_groups, num_points)] * ndim
    if num_grids == 0 or num_points == 0:
        out = [jnp.zeros(shape, dtype) for shape in out_shapes]
    else:
        block_size = choose_block_size(kernel_key[0], ndim)
        build = partial(
            _make_interp_kernel,
            fine_shape,
            kernel_key,
            num_grids,
            num_groups,
            block_size,
            num_points,
            values,
            positions,
        )
        size = math.prod(fine_shape)
        operands = [
            *u.T,
            g.reshape(num_grids, size).astype(dtype),
            *(w.astype(dtype) for w in weights),
        ]
        out = launch(
            build,
            operands,
            out_shapes,
            False,
            math.ceil(num_points / block_size),
            dtype,
            "nufft_interp",
        )
    if positions:
        return (*out[:-ndim], jnp.stack(out[-ndim:], axis=-1))
    return tuple(out)


def _spread_tangent(u, c, tangents, nonzero, fine_shape, kernel_key):
    """`(D, R, *fine_shape)` for the `D` directions of the nonzero `tangents`: `tu`
    `(D, M, d)` and/or `tc` `(D, R, M)`."""
    tangents = iter(tangents)
    tu, tc = (next(tangents) if is_nonzero else None for is_nonzero in nonzero)
    (num_grids, num_points), dtype, ndim = c.shape, u.dtype, len(fine_shape)
    num_directions = (tc if tu is None else tu).shape[0]
    if num_grids == 0 or num_points == 0:
        return jnp.zeros((num_directions, num_grids, *fine_shape), dtype)
    cells = num_directions * num_grids * num_points * kernel_key[0] ** ndim
    method = choose_spread_method(
        CRYOJAX_SCATTER_METHOD, fine_shape, kernel_key[0], dtype, cells
    )
    if method is not None:
        # tu as (D, d, M): one axis's components contiguous
        operands = [c, jnp.swapaxes(tu, 1, 2)] if tu is not None else []
        operands += [tc] if tc is not None else []
        model = _Scatter(kernel_key, nonzero)
        (out,) = spread_by_subproblems(
            u[None],
            [x[None] for x in operands],
            fine_shape,
            kernel_key[0],
            model,
            num_grids,
            num_directions,
            method,
        )
        return out.reshape(num_directions, num_grids, *fine_shape)
    block_size = choose_block_size(kernel_key[0], ndim)
    operands = [*u.T]
    if tu is not None:
        operands += [c.astype(dtype), _per_axis_and_direction(tu.astype(dtype))]
    if tc is not None:
        operands.append(tc.astype(dtype).reshape(num_directions * num_grids, num_points))
    out_shape = (num_directions * num_grids, math.prod(fine_shape))
    build = partial(
        _make_spread_tangent_kernel,
        fine_shape,
        kernel_key,
        num_grids,
        block_size,
        num_points,
        nonzero,
        num_directions,
    )
    (grids,) = launch(
        build,
        operands,
        [out_shape],
        True,
        math.ceil(num_points / block_size),
        dtype,
        "nufft_spread_tangent",
    )
    return grids.reshape(num_directions, num_grids, *fine_shape)


def _interp_tangent(
    u, g, weights, tangents, nonzero, fine_shape, kernel_key, values, positions
):
    """The requested outputs' tangents, `(D, R, M)` for the values and `(D, M, d)` for
    the position gradient, for the `D` directions of the nonzero `tangents`: `tu`
    `(D, M, d)`, `tg` `(D, R, ...)`, `tweights` `(D, R, M)`."""
    nonzero = (*nonzero, False)[:3]
    tangents = iter(tangents)
    tu, tg, tw = (next(tangents) if is_nonzero else None for is_nonzero in nonzero)
    (num_points, ndim), num_grids, dtype = u.shape, g.shape[0], u.dtype
    num_directions = next(t for t in (tu, tg, tw) if t is not None).shape[0]
    out_values, g_order, uses_weights = _interp_tangent_plan(values, positions, nonzero)
    values_shape = (num_directions * num_grids, num_points)
    out_shapes = [values_shape] if out_values else []
    out_shapes += [(ndim * num_directions, num_points)] if positions else []
    if num_grids == 0 or num_points == 0:
        out = [jnp.zeros(shape, dtype) for shape in out_shapes]
    else:
        block_size = choose_block_size(kernel_key[0], ndim)
        size = math.prod(fine_shape)
        operands = [*u.T]
        if g_order is not None:
            operands.append(g.reshape(num_grids, size).astype(dtype))
        if uses_weights:
            operands.append(weights.astype(dtype))
        if tu is not None:
            operands.append(_per_axis_and_direction(tu.astype(dtype)))
        if tg is not None:
            operands.append(tg.astype(dtype).reshape(num_directions * num_grids, size))
        if tw is not None:
            operands.append(tw.astype(dtype).reshape(values_shape))
        build = partial(
            _make_interp_tangent_kernel,
            fine_shape,
            kernel_key,
            num_grids,
            block_size,
            num_points,
            values,
            positions,
            nonzero,
            num_directions,
        )
        out = launch(
            build,
            operands,
            out_shapes,
            False,
            math.ceil(num_points / block_size),
            dtype,
            "nufft_interp_tangent",
        )
    result = []
    if values:
        shape = (num_directions, num_grids, num_points)
        result.append(out[0].reshape(shape) if out_values else jnp.zeros(shape, dtype))
    if positions:
        u_bar = out[-1].reshape(ndim, num_directions, num_points)
        result.append(jnp.moveaxis(u_bar, 0, -1))
    return tuple(result)


def _per_axis_and_direction(tu):
    """`(D, M, d)` as `(d * D, M)`, axis-major."""
    num_directions, num_points, ndim = tu.shape
    return jnp.moveaxis(tu, -1, 0).reshape(ndim * num_directions, num_points)


def _by_grid_axis(per_axis_and_direction, num_directions):
    """Axis-major `(x, y, z)` by direction, as nested lists per grid axis `(z, y, x)`
    and direction."""
    per_axis = [
        per_axis_and_direction[start : start + num_directions]
        for start in range(0, len(per_axis_and_direction), num_directions)
    ]
    return per_axis[::-1]


#
# Kernels
#
def _tap_polynomials(kernel_key, order):
    """Per tap, the Horner coefficients (highest power first) of the weight's
    `order`-th derivative in `u`, as Python floats."""
    width, degree, data = kernel_key
    coefficients = np.frombuffer(data, np.float64).reshape(width, degree + 1)
    return derivative_coefficients(coefficients, order).tolist()


def _horner(coefficients, z):
    if len(coefficients) == 1:
        return 0 * z + coefficients[0]
    out = coefficients[0] * z + coefficients[1]
    for coefficient in coefficients[2:]:
        out = out * z + coefficient
    return out


def _select(w, per_tap, t):
    """`per_tap[t]` for a loop index `t`."""
    out = per_tap[0]
    for k, value in enumerate(per_tap[1:], start=1):
        out = w.where(f"{t.name} == {k}", value, out)
    return out


def _axis_taps(w, u_params, width, polynomials):
    """Per grid axis (first to last): the first tap's index and every tap's
    polynomials at `z = 2s - 1`, `s` the point's offset, each `(block_size,)`.
    `u_params` run (x, y, z)."""
    starts, per_axis = [], []
    for u_param in reversed(u_params):
        half = w.load_point(u_param) - width / 2
        start = w.ceil(half)
        z = 2 * (start - half) - 1
        starts.append(w.to_int32(start))
        per_axis.append([[_horner(p, z) for p in polys] for polys in polynomials])
    return starts, per_axis


def _gather_jets(w, loads, orders, starts, per_axis, width, fine_shape, zero):
    """Per source `k`, `sum_l x_k[l] prod_a phi_a(l)` and its `u`-derivatives up to
    `orders[k]`, keyed by sorted grid-axis tuples (`()` the value)."""
    ndim = len(fine_shape)
    strides = [math.prod(fine_shape[axis + 1 :]) for axis in range(ndim)]

    def walk(axis, base):
        if axis == ndim:
            return [{(): load(base)} for load in loads]

        def body(t, jets):
            index = (starts[axis] + t) % fine_shape[axis]
            subs = walk(axis + 1, base + index * strides[axis])
            factors = [_select(w, p, t) for p in per_axis[axis][: max(orders) + 1]]
            for jet, sub, order in zip(jets, subs, orders):
                for key, value in sub.items():
                    for m in range(order - len(key) + 1):
                        k = (axis,) * m + key
                        jet[k] = jet[k] + factors[m] * value
            return jets

        init = [
            {
                key: zero
                for n in range(order + 1)
                for key in itertools.combinations_with_replacement(range(axis, ndim), n)
            }
            for order in orders
        ]
        return w.fori_loop(0, width, body, init)

    return walk(0, 0)


def _u_params(ndim):
    return [f"u{a}" for a in range(ndim)]


@cache
def _make_spread_kernel(fine_shape, kernel_key, num_grids, block_size, num_points, batch):
    ndim, width = len(fine_shape), kernel_key[0]
    size = math.prod(fine_shape)
    strides = [math.prod(fine_shape[axis + 1 :]) for axis in range(ndim)]
    polynomials = [_tap_polynomials(kernel_key, 0)]
    w = Writer(
        "nufft_spread", [*_u_params(ndim), "c", "out"], block_size, num_points, batch
    )
    starts, per_axis = _axis_taps(w, _u_params(ndim), width, polynomials)
    weights = [ws for (ws,) in per_axis]

    def scatter(r, axis, base, value):
        if axis == ndim:
            w.atomic_add("out", r * size + base, value)
            return

        def body(t, carry):
            index = (starts[axis] + t) % fine_shape[axis]
            weight = _select(w, weights[axis], t)
            scatter(r, axis + 1, base + index * strides[axis], value * weight)
            return carry

        w.fori_loop(0, width, body, ())

    def grid_body(r, carry):
        scatter(r, 0, 0, w.load_point("c", r, num_points))
        return carry

    w.fori_loop(0, num_grids, grid_body, ())
    return w.compile()


@cache
def _make_interp_kernel(
    fine_shape,
    kernel_key,
    num_grids,
    num_groups,
    block_size,
    num_points,
    values,
    positions,
    batch,
):
    ndim, width = len(fine_shape), kernel_key[0]
    size = math.prod(fine_shape)
    polynomials = [_tap_polynomials(kernel_key, m) for m in range(1 + positions)]
    grids_per_group = num_grids // num_groups
    params = [*_u_params(ndim), "g"]
    params += ["weights"] if positions else []
    params += ["values"] if values else []
    params += [f"u_bar{a}" for a in range(ndim)] if positions else []
    w = Writer("nufft_interp", params, block_size, num_points, batch)
    starts, per_axis = _axis_taps(w, _u_params(ndim), width, polynomials)
    zero = w.zeros("u0")

    def group_body(group, carry):
        def grid_body(k, u_bar):
            r = group * grids_per_group + k
            row = r * size
            (jet,) = _gather_jets(
                w,
                [lambda flat: w.gather("g", row + flat)],
                [int(positions)],
                starts,
                per_axis,
                width,
                fine_shape,
                zero,
            )
            if values:
                w.store_point("values", jet[()], r, num_points)
            if positions:
                weight = w.load_point("weights", r, num_points)
                u_bar = [a + weight * jet[(axis,)] for axis, a in enumerate(u_bar)]
            return u_bar

        u_bar = w.fori_loop(
            0, grids_per_group, grid_body, [zero] * ndim if positions else []
        )
        # `u_bar` runs (z, y, x), as the grid axes; the outputs (x, y, z)
        for axis, gradient in enumerate(u_bar):
            w.store_point(f"u_bar{ndim - 1 - axis}", gradient, group, num_points)
        return carry

    w.fori_loop(0, num_groups, group_body, ())
    return w.compile()


@cache
def _make_spread_tangent_kernel(
    fine_shape,
    kernel_key,
    num_grids,
    block_size,
    num_points,
    nonzero,
    num_directions,
    batch,
):
    """The tangent of `_make_spread_kernel` in `num_directions` directions, by the
    product rule along each axis: `(value, t) -> (value phi, t phi + value tu phi')`."""
    ndim, width = len(fine_shape), kernel_key[0]
    size = math.prod(fine_shape)
    nonzero_u, nonzero_c = nonzero
    strides = [math.prod(fine_shape[axis + 1 :]) for axis in range(ndim)]
    polynomials = [_tap_polynomials(kernel_key, m) for m in range(1 + nonzero_u)]
    directions = range(num_directions)
    params = [*_u_params(ndim)]
    params += ["c", "tu"] if nonzero_u else []
    params += ["tc"] if nonzero_c else []
    w = Writer("nufft_spread_tangent", [*params, "out"], block_size, num_points, batch)
    starts, per_axis = _axis_taps(w, _u_params(ndim), width, polynomials)
    tu = _by_grid_axis(
        [
            w.load_point("tu", row, num_points)
            for row in range(ndim * num_directions if nonzero_u else 0)
        ],
        num_directions,
    )

    def scatter(r, axis, base, value, tangents):
        if axis == ndim:
            for d in directions:
                w.atomic_add("out", (d * num_grids + r) * size + base, tangents[d])
            return

        def body(t, carry):
            index = (starts[axis] + t) % fine_shape[axis]
            weight = _select(w, per_axis[axis][0], t)
            moved = mul(value, _select(w, per_axis[axis][1], t)) if nonzero_u else None
            scatter(
                r,
                axis + 1,
                base + index * strides[axis],
                mul(value, weight),
                [
                    add(
                        mul(tangents[d], weight),
                        mul(moved, tu[axis][d]) if nonzero_u else None,
                    )
                    for d in directions
                ],
            )
            return carry

        w.fori_loop(0, width, body, ())

    def grid_body(r, carry):
        value = w.load_point("c", r, num_points) if nonzero_u else None
        tangents = [
            w.load_point("tc", d * num_grids + r, num_points) if nonzero_c else None
            for d in directions
        ]
        scatter(r, 0, 0, value, tangents)
        return carry

    w.fori_loop(0, num_grids, grid_body, ())
    return w.compile()


def _interp_tangent_plan(values, positions, nonzero):
    """What the gather tangent kernel needs: whether it computes the values' tangent
    (else zero), `g`'s derivative order (`None`: `g` unused), and whether it reads
    `weights`."""
    nonzero_u, nonzero_g, nonzero_w = nonzero
    if positions and nonzero_u:
        g_order = 2
    elif (values and nonzero_u) or (positions and nonzero_w):
        g_order = 1
    else:
        g_order = None
    return (
        values and (nonzero_u or nonzero_g),
        g_order,
        positions and (nonzero_u or nonzero_g),
    )


@cache
def _make_interp_tangent_kernel(
    fine_shape,
    kernel_key,
    num_grids,
    block_size,
    num_points,
    values,
    positions,
    nonzero,
    num_directions,
    batch,
):
    """The tangent of `_make_interp_kernel` (one group) in `num_directions` directions:
    values `interp(tg) + tu . grad`, positions `tweights grad + weights (grad(tg) + hess
    tu)`."""
    ndim, width = len(fine_shape), kernel_key[0]
    size = math.prod(fine_shape)
    nonzero_u, nonzero_g, nonzero_w = nonzero
    out_values, g_order, uses_weights = _interp_tangent_plan(values, positions, nonzero)
    directions = range(num_directions)
    orders = [] if g_order is None else [g_order]
    orders += [int(positions)] * num_directions if nonzero_g else []
    polynomials = [_tap_polynomials(kernel_key, m) for m in range(max(orders) + 1)]

    def contract(tu, d, jet, key):
        """`sum_b tu_b jet[key + (b,)]` in direction `d`."""
        return add(*(tu[b][d] * jet[tuple(sorted(key + (b,)))] for b in range(ndim)))

    params = [*_u_params(ndim)]
    params += ["g"] if g_order is not None else []
    params += ["weights"] if uses_weights else []
    params += ["tu"] if nonzero_u else []
    params += ["tg"] if nonzero_g else []
    params += ["tw"] if nonzero_w else []
    params += ["tvalues"] if out_values else []
    params += ["tu_bar"] if positions else []
    w = Writer("nufft_interp_tangent", params, block_size, num_points, batch)
    starts, per_axis = _axis_taps(w, _u_params(ndim), width, polynomials)
    tu = _by_grid_axis(
        [
            w.load_point("tu", row, num_points)
            for row in range(ndim * num_directions if nonzero_u else 0)
        ],
        num_directions,
    )
    tu_bar_rows = _by_grid_axis(list(range(ndim * num_directions)), num_directions)
    zero = w.zeros("u0")

    def grid_body(r, tu_bar):
        loads = []
        if g_order is not None:
            row = r * size
            loads.append(lambda flat: w.gather("g", row + flat))
        if nonzero_g:
            loads += [
                lambda flat, row=(d * num_grids + r) * size: w.gather("tg", row + flat)
                for d in directions
            ]
        jets = _gather_jets(w, loads, orders, starts, per_axis, width, fine_shape, zero)
        g_jet = jets.pop(0) if g_order is not None else None
        weight = w.load_point("weights", r, num_points) if uses_weights else None
        for d in directions:
            tg_jet = jets[d] if nonzero_g else {}
            row = d * num_grids + r
            if out_values:
                tvalue = add(
                    tg_jet.get(()), contract(tu, d, g_jet, ()) if nonzero_u else None
                )
                w.store_point("tvalues", tvalue, row, num_points)
            if not positions:
                continue
            tw = w.load_point("tw", row, num_points) if nonzero_w else None
            for a in range(ndim):
                tu_bar[d][a] = tu_bar[d][a] + add(
                    mul(tw, g_jet[(a,)]) if nonzero_w else None,
                    mul(
                        weight,
                        add(
                            tg_jet.get((a,)),
                            contract(tu, d, g_jet, (a,)) if nonzero_u else None,
                        ),
                    ),
                )
        return tu_bar

    tu_bar = w.fori_loop(
        0,
        num_grids,
        grid_body,
        [[zero] * ndim for _ in directions] if positions else [],
    )
    for d, gradients in enumerate(tu_bar):
        for axis_rows, gradient in zip(tu_bar_rows, gradients):
            w.store_point("tu_bar", gradient, axis_rows[d], num_points)
    return w.compile()


#
# Spreading by subproblems (`CRYOJAX_SCATTER_METHOD` "tiled-per-point" or
# "tiled-per-cell", or "auto")
#
@dataclasses.dataclass(frozen=True)
class _Scatter:
    """`spread_by_subproblems`' model of the scatter (`nonzero` `None`, operand `c`
    `(R, M)`) or its tangent for `nonzero = (tu, tc)` (operands `c` if `tu`, `tu`
    `(D, d, M)`, `tc` `(D, R, M)`): direction `d`, grid `r` gets
    `sum_j tc[d, r, j] phi + c[r, j] tu[d, j] . grad phi`, by the product rule along each
    axis as `_make_spread_tangent_kernel`."""

    kernel_key: tuple[int, int, bytes]
    nonzero: tuple[bool, bool] | None
    # points in the given order: hashing them is slower
    hashed_order = False

    @property
    def name(self):
        return "nufft_spread" if self.nonzero is None else "nufft_spread_tangent"

    @property
    def params(self):
        if self.nonzero is None:
            return ("c",)
        nonzero_u, nonzero_c = self.nonzero
        return ("c", "tu") * nonzero_u + ("tc",) * nonzero_c

    def write(self, axes, dtype, outer_rows):
        width, _, _ = self.kernel_key
        polys, dpolys = (_tap_polynomials(self.kernel_key, m) for m in (0, 1))
        nonzero_u, nonzero_c = self.nonzero or (False, False)
        ndim, outer = len(axes), axes[1:]
        setup = (
            _horner_rows("cf", polys, width)
            + _horner_rows("df", dpolys, width) * nonzero_u
        )
        w = Writer.expressions()
        if self.nonzero is None or nonzero_u:
            w.emit("cv = gl.load(c + (b * R + r) * M + j, mask=m, other=0.0)")
        z = {}
        for k, a in enumerate(axes):
            z[a] = w.let(f"2 * (st{a} - (u{a} - {width / 2!r})) - 1")
            if nonzero_u:
                w.emit(
                    f"t{a} = gl.load(tu + ((b * D + d) * {ndim} + {k}) * M + j,"
                    " mask=m, other=0.0)"
                )
        cf = [Value(w, f"cf{p}") for p in range(len(polys[0]))]
        df = [Value(w, f"df{p}") for p in range(len(dpolys[0]))]
        kx = _horner(cf, Value(w, f"{z['x'].name}[:, None]"))
        for a in outer:
            if outer_rows:
                za = Value(w, f"{z[a].name}[:, None]")
                w.emit(f"k{a} = {_horner(cf, za).name}")
                if nonzero_u:
                    w.emit(f"dk{a} = {_horner(df, za).name}")
                continue
            for t in range(width):
                w.emit(f"k{a}_{t} = {_horner(polys[t], z[a]).name}")
                if nonzero_u:
                    w.emit(f"dk{a}_{t} = {_horner(dpolys[t], z[a]).name}")
        if self.nonzero is None:
            ckx = Value(w, "cv[:, None]") * kx
        else:
            ckx, ck = None, {}
            if nonzero_u:
                dkx = _horner(df, Value(w, f"{z['x'].name}[:, None]"))
                ckx = Value(w, "(cv * tx)[:, None]") * dkx
                ck = {a: Value(w, f"(cv * t{a})[:, None]") * kx for a in outer}
            if nonzero_c:
                w.emit(
                    "tcv = gl.load(tc + ((b * D + d) * R + r) * M + j, mask=m, other=0.0)"
                )
                ckx = add(ckx, Value(w, "tcv[:, None]") * kx)
        terms = [(ckx.name, None)]
        terms += [(ck[a].name, a) for a in outer if nonzero_u]
        return setup, w.lines, terms


def _horner_rows(name, polys, width):
    """`name{p}` `(1, row)`: each x tap's coefficient of power index `p`."""
    lines = []
    for p in range(len(polys[0])):
        expr = "zc"
        for tap in reversed(range(width)):
            expr = f"gl.where(xcol == {tap}, zc + {polys[tap][p]!r}, {expr})"
        lines.append(f"{name}{p} = ({expr})[None, :]")
    return lines
