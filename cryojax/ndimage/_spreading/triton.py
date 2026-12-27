"""Triton GPU kernel backend (through `jax_triton`) for Gaussian spreading, modeled on
FINUFFT's CUDA spreader (`gpu_method=1`, "nupts-driven": a grid-stride loop
over points, atomically scattering each point's kernel footprint straight
into the global output array). Unlike the pure-JAX backend in `spread.py`
(which materializes an `(M, n_spread^d)` buffer of per-point kernel weights
via `segment_sum`), this backend never holds more than `O(block_size *
n_spread^d)` at once per kernel program, for a total footprint of `O(M)`
across the whole call.

With `CRYOJAX_SCATTER_METHOD` "tiled-per-point" or "tiled-per-cell" (cuFINUFFT's
`gpu_method` 2 or 3), or as "auto" chooses (`_triton.choose_spread_method`), the
scatter and its tangent spread by subproblems in shared memory
(`_triton.spread_by_subproblems`). With `CRYOJAX_GATHER_METHOD` "per-cell",
or under "auto" while the points (times the directions and the vmapped batch) leave
the GPU idle (`_gathers_by_footprint`), the gathers run by footprint (`_Footprint`): a
point's weights once per axis, its `(y, x)` plane across lanes; else a point per lane.

The primal (`spread_{2,3}d`) scatters, so it needs atomics (only
available on the Triton backend). Its VJP (`spread_vjp_{2,3}d`) is
a pure gather (the adjoint of spreading is interpolation, exactly as in
`spread.py`), so no atomics are needed there at all: each point reads its
own fixed-size neighborhood of the output cotangent independently. The one
exception is the final reduction of `dvariance`/`dpixel_size` to a scalar
when `variance` is shared across points, which is left to plain `jnp.sum`
outside the kernel (cheap relative to the `O(M)` per-point outputs the
kernel itself produces), rather than an in-kernel atomic reduction.

Benchmarking (see project history/memory) found the *forward* kernel rarely
beats the pure-JAX backend outright (serial `atomic_add` contention), but
the *backward* kernel is a real, consistent win (no such contention -- it's
a gather) in both memory and speed. That holds for many points: a few wide ones,
one per lane, leave the GPU idle, which the footprint gathers fix. There is no single best
`enable_triton` configuration across hardware/scale; see that parameter's
docstring in `api.py` for the actual recommendation. The `enable_triton`
custom-VJP dispatch that chooses between this file's kernels and the
pure-JAX backend in `spread.py` lives in `api.py`, alongside the public
`spread_gaussians_2d`/`spread_gaussians_3d` functions that call it.

Implementation notes:
- The weights are the `jnp` functions below, written into each kernel as Triton
  by `Writer.apply`; the tangent kernels' second derivatives are `jax.jvp` of
  them, so forward mode stays autodiff.
- The scatter adds into a zeros buffer (see `launch`).
- The `n_spread x n_spread[ x n_spread]` neighborhood is a nested loop, not
  unrolled: unrolling makes compile time scale with `n_spread**ndim`. The footprint
  gathers hold the `(y, x)` plane as tensors and loop over `z`.
"""

import dataclasses
import math
import operator
from functools import cache, partial, reduce

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap
from jaxtyping import Array

from ..._config import CRYOJAX_GATHER_METHOD, CRYOJAX_SCATTER_METHOD
from .._internal import (
    add,
    batchable,
    choose_block_size,
    gather_runs,
    is_zero,
    jvp_over_nonzero,
    mul,
    neg,
    points_per_value,
    run_slices,
    take_points,
    tangent_operands,
)
from .._triton import (
    Value,
    Writer,
    choose_spread_method,
    counting_point_sets,
    launch,
    multiprocessor_count,
    source,
    spread_by_subproblems,
    spread_segments_by_subproblems,
)


# ============================================================================
# Kernel-body math (re-implemented from `spread.py`'s reference math using
# only primitives `Writer.apply` translates -- see module docstring).
# ============================================================================


@jax.custom_jvp
def _erf(x: Array) -> Array:
    """`jax.lax.erf`, written as Triton's `tl.erf`. JAX's own JVP of `erf` uses
    primitives `Writer.apply` does not write."""
    return jax.lax.erf(x)


@_erf.defjvp
def _erf_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    return _erf(x), (2.0 / math.sqrt(math.pi)) * jnp.exp(-(x * x)) * t


def _kernel_weight(
    z: Array, variance: Array, pixel_size: Array, *, use_erf: bool
) -> Array:
    """Kernel-safe value-only counterpart of `spread._kernel_weight`."""
    r = z * pixel_size
    if use_erf:
        scaling = 1.0 / jnp.sqrt(2 * variance)
        left, right = scaling * (r - pixel_size / 2), scaling * (r + pixel_size / 2)
        return (_erf(right) - _erf(left)) / (2 * pixel_size)
    return jnp.exp(-0.5 * r**2 / variance) / jnp.sqrt(2 * jnp.pi * variance)


def _kernel_weight_and_grads(
    z: Array, variance: Array, pixel_size: Array, *, use_erf: bool
) -> tuple[Array, Array, Array, Array]:
    """Kernel-safe counterpart of `spread._kernel_weight_and_grads`. Returns
    `(weight, dweight_dz, dweight_dvariance, dweight_dpixel_size)` where
    `dweight_dz` already folds in the `dr/dz = pixel_size` chain factor,
    matching `spread.py`'s convention (callers use `-dweight_dz` for the
    coordinate gradient, since `z = index - coord`)."""
    r = z * pixel_size
    if use_erf:
        scaling = 1.0 / jnp.sqrt(2 * variance)
        left, right = scaling * (r - pixel_size / 2), scaling * (r + pixel_size / 2)
        exp_left, exp_right = jnp.exp(-(left**2)), jnp.exp(-(right**2))
        two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)
        weight = (_erf(right) - _erf(left)) / (2 * pixel_size)
        diff_term = two_over_sqrt_pi * (exp_right - exp_left)
        lever_term = two_over_sqrt_pi * (exp_right * right - exp_left * left)
        dweight_dr = scaling * diff_term / (2 * pixel_size)
        dweight_dvariance = -lever_term / (4 * pixel_size * variance)
        dweight_dpixel_size = lever_term / (2 * pixel_size**2) - weight / pixel_size
    else:
        weight = jnp.exp(-0.5 * r**2 / variance) / jnp.sqrt(2 * jnp.pi * variance)
        dweight_dr = -(r / variance) * weight
        dweight_dvariance = weight * (r**2 / variance - 1.0) / (2.0 * variance)
        dweight_dpixel_size = dweight_dr * (r / pixel_size)
    return weight, dweight_dr * pixel_size, dweight_dvariance, dweight_dpixel_size


# ============================================================================
# Kernels, for any number of grid axes: the axes `(z, y, x)` are walked outermost
# first, the coordinates are passed `(i, j, k)` = `(x, y, z)`
# ============================================================================
#
# With `CRYOJAX_SCATTER_METHOD` "tiled-per-point" or "tiled-per-cell", the scatter
# and its tangent spread by subproblems instead (`_Scatter`, below); the gathers are
# these, or by footprint (`_Footprint`).

_COORDINATES = ("i", "j", "k")


def _product(values):
    return reduce(operator.mul, values)


def _tprod(values, tangents):
    """Tangent of `prod(values)` by the product rule, `None` tangents dropped."""
    return add(
        *(mul(t, _product(values[:k] + values[k + 1 :])) for k, t in enumerate(tangents))
    )


def _others(values, a):
    return values[:a] + values[a + 1 :]


def _setup(w, ndim, n_spread):
    """The coordinates, amplitude, variance and pixel size, and per grid axis the
    first neighbour's index and the coordinate."""
    coords = [w.load_point(c) for c in _COORDINATES[:ndim]]
    amp, variance, pixel_size = (
        w.load_point("amp"),
        w.load_point("var"),
        w.load_scalar("pix"),
    )
    per_axis = coords[::-1]
    starts = [w.to_int32(w.ceil(c - n_spread / 2.0)) for c in per_axis]
    return amp, variance, pixel_size, per_axis, starts


def _walk(w, shape, n_spread, starts, per_axis, dtype, visit, init):
    """Loop over the neighbourhood, outermost grid axis first. `visit(axis, z, prefix)`
    is called per neighbour of each axis with its offset `z = index - coord` and must
    return what the next axis sees; at the last axis, `visit` also gets the flat index
    and the carry and returns the new carry."""
    ndim = len(shape)
    strides = [math.prod(shape[a + 1 :]) for a in range(ndim)]

    def loop(axis, flat, prefix, carry):
        def body(t, carry):
            index = (starts[axis] + t) % shape[axis]
            z = w.cast(starts[axis] + t, dtype) - per_axis[axis]
            here = index * strides[axis] if flat is None else flat + index * strides[axis]
            factors = prefix + [visit(axis, z)]
            if axis == ndim - 1:
                return visit.last(here, factors, carry)
            return loop(axis + 1, here, factors, carry)

        return w.fori_loop(0, n_spread, body, carry)

    return loop(0, None, [], init)


class _Visitor:
    def __init__(self, per_neighbour, last):
        self.per_neighbour, self.last = per_neighbour, last

    def __call__(self, axis, z):
        return self.per_neighbour(axis, z)


def _read_directions(w, nonzero, names, n_directions, num_points):
    """Per direction, `{name: value | None}` of the nonzero tangents: per point from
    `(n_directions, num_points)` operands, `pix` a scalar per direction."""
    directions = [dict.fromkeys(names) for _ in range(n_directions)]
    for name, is_nonzero in zip(names, nonzero):
        if not is_nonzero or name == "g":
            continue
        for d in range(n_directions):
            directions[d][name] = (
                w.load_scalar(f"t_{name}", d)
                if name == "pix"
                else w.load_point(f"t_{name}", d, num_points)
            )
    return directions


def _tangent_params(names, nonzero):
    return [f"t_{n}" for n, is_nonzero in zip(names, nonzero) if is_nonzero]


@cache
def _make_spread_kernel(shape, n_spread, use_erf, block_size, m_total, dtype, batch):
    ndim = len(shape)
    params = [*_COORDINATES[:ndim], "amp", "var", "pix", "out"]
    w = Writer("spread", params, block_size, m_total, batch)
    amp, variance, pixel_size, per_axis, starts = _setup(w, ndim, n_spread)
    weight = partial(_kernel_weight, use_erf=use_erf)

    def last(flat, weights, carry):
        w.atomic_add("out", flat, amp * _product(weights))
        return carry

    visit = _Visitor(
        lambda axis, z: w.apply(weight, (z, variance, pixel_size), dtype), last
    )
    _walk(w, shape, n_spread, starts, per_axis, dtype, visit, ())
    return w.compile()


@cache
def _make_spread_vjp_kernel(shape, n_spread, use_erf, block_size, m_total, dtype, batch):
    ndim = len(shape)
    coordinates = _COORDINATES[:ndim]
    params = [*coordinates, "amp", "var", "pix", "g"]
    params += [f"d{c}" for c in coordinates] + ["damp", "dvar", "dpix"]
    w = Writer("spread_vjp", params, block_size, m_total, batch)
    amp, variance, pixel_size, per_axis, starts = _setup(w, ndim, n_spread)
    weight_and_grads = partial(_kernel_weight_and_grads, use_erf=use_erf)
    zero = w.zeros("i")

    def last(flat, factors, acc):
        damp, dcoords, dvar, dpix = acc
        ws, dws, vws, hws = (list(f) for f in zip(*factors))
        g = w.gather("g", flat)
        ag = amp * g
        damp = damp + g * _product(ws)
        dcoords = [
            d + ag * (_product(_others(ws, a)) * (-dws[a])) for a, d in enumerate(dcoords)
        ]
        dvar = dvar + ag * add(*(_product(_others(ws, a)) * vws[a] for a in range(ndim)))
        dpix = dpix + ag * add(*(_product(_others(ws, a)) * hws[a] for a in range(ndim)))
        return [damp, dcoords, dvar, dpix]

    visit = _Visitor(
        lambda axis, z: w.apply(weight_and_grads, (z, variance, pixel_size), dtype), last
    )
    damp, dcoords, dvar, dpix = _walk(
        w,
        shape,
        n_spread,
        starts,
        per_axis,
        dtype,
        visit,
        [zero, [zero] * ndim, zero, zero],
    )
    # `dcoords` runs (z, y, x), as the grid axes
    for c, value in zip(coordinates, dcoords[::-1]):
        w.store_point(f"d{c}", value)
    w.store_point("damp", damp)
    w.store_point("dvar", dvar)
    w.store_point("dpix", dpix)
    return w.compile()


# Cells of a footprint gather's per-program tensors, `points * pow2(width) ** 2`, and
# its warps: measured best on an RTX PRO 5000 over 2D/3D, widths 7-23, 64-66,640 points
_FOOTPRINT_CELLS = 256
_FOOTPRINT_WARPS = 1


def _footprint_points(n_spread):
    """The points per program of a footprint gather."""
    taps = 1 << (n_spread - 1).bit_length()
    return max(1, _FOOTPRINT_CELLS // taps**2)


# Under "auto", a gather runs by footprint when its points, times its
# directions and the vmapped batch, give fewer than this many per streaming
# multiprocessor: lanes over points leave the GPU idle (measured on an RTX PRO 5000,
# 2D and 3D, widths 4-24)
_FOOTPRINT_POINTS_PER_SM = 128


def _gathers_by_footprint(shape, n_spread, num_points):
    """Whether a gather of `num_points` (times its directions) runs by footprint, as
    a function of the vmapped batch size: by `CRYOJAX_GATHER_METHOD`, under "auto"
    when the points leave the GPU idle."""
    if CRYOJAX_GATHER_METHOD != "auto":
        footprint = CRYOJAX_GATHER_METHOD == "per-cell"
        return lambda batch: footprint
    limit = _FOOTPRINT_POINTS_PER_SM * multiprocessor_count()
    return lambda batch: num_points * batch < limit


# A footprint gather's outputs are sums over each point's cells of a gathered value
# (`"g"`, or `("tg", d)`, the tangent of `g` in direction `d`) times one factor per
# grid axis: the weight or one of its derivatives, `("p", k)` (`k` indexing
# `_kernel_weight_and_grads`' outputs), or their tangent in direction `d`,
# `("t", d, k)`. A term is `(output, coefficient, value, sign, factors)`, the
# coefficient a per-point `Value` or `None` (one), applied once to the sum.
_W, _DW, _VW, _HW = (("p", k) for k in range(4))


def _family(ndim, kind):
    """The primal factors of a gradient, as `(sign, factors)`: of the amplitude
    (`kind` "amp"), of the coordinate of grid axis `a` (`("coord", a)`), of the
    variance ("var") or of the pixel size ("pix")."""
    if kind == "amp":
        return [(1, (_W,) * ndim)]
    if kind == "var" or kind == "pix":
        k = _VW if kind == "var" else _HW
        return [(1, tuple(k if b == a else _W for b in range(ndim))) for a in range(ndim)]
    a = kind[1]
    return [(-1, tuple(_DW if b == a else _W for b in range(ndim)))]


def _tangent_family(family, d, has_tangent):
    """`family`'s tangent in direction `d` by the product rule, over the axes
    `has_tangent(a)` whose factors have one."""
    return [
        (sign, factors[:a] + (("t", d, factors[a][1]),) + factors[a + 1 :])
        for sign, factors in family
        for a in range(len(factors))
        if has_tangent(a)
    ]


class _Footprint:
    """Writes a footprint gather: each program's points with their footprints across
    lanes. Per grid axis, the factors at every tap are `(points, taps)` rows, `taps`
    the power of two at or above `n_spread` (zero past it), evaluated once per point
    and axis; the `(y, x)` plane is gathered whole, `(points, taps, taps)`, summed
    against the `x` rows then the `y` rows, and in 3D once per `z` tap.

    `tangents(axis)` gives, per direction, the tangents `(coordinate, variance,
    pixel size)` (each `None` if zero) the factors of grid axis `axis` see, as
    per-point `Value`s."""

    def __init__(self, w, shape, n_spread, use_erf, dtype, tangents=None):
        ndim = len(shape)
        self.w, self.shape, self.n_spread, self.dtype = w, shape, n_spread, dtype
        self.amp, self.variance, self.pixel_size, self.per_axis, self.starts = _setup(
            w, ndim, n_spread
        )
        self.weight_and_grads = partial(_kernel_weight_and_grads, use_erf=use_erf)
        self.tangents = tangents or (lambda axis: [])
        taps = 1 << (n_spread - 1).bit_length()
        self.taps = w.let(f"tl.arange(0, {taps})")
        self.inside = (
            w.let(f"{self.taps.name}[None, :] < {n_spread}") if taps != n_spread else None
        )

    def has_tangent(self, axis, d):
        return any(t is not None for t in self.tangents(axis)[d])

    def factors(self, axis, z, column):
        """The factors of grid axis `axis` at offsets `z`: `{key: Value}`. `column`
        broadcasts a per-point `Value` against `z`."""
        w, dtype = self.w, self.dtype
        variance = column(self.variance)
        out = dict(
            zip(
                (_W, _DW, _VW, _HW),
                w.apply(self.weight_and_grads, (z, variance, self.pixel_size), dtype),
            )
        )
        for d, (tcoord, tvar, tpix) in enumerate(self.tangents(axis)):
            present = (tcoord is not None, tvar is not None, tpix is not None)
            if not any(present):
                continue
            # `z = index - coord`: the coordinate's tangent enters negated
            args = [
                None if tcoord is None else -column(tcoord),
                None if tvar is None else column(tvar),
                tpix,
            ]

            def fn(z, variance, pixel_size, *nonzero, present=present):
                it = iter(nonzero)
                full = [next(it) if p else None for p in present]
                weights = self.weight_and_grads
                return jvp_over_nonzero(weights, (z, variance, pixel_size), full)[1]

            values = w.apply(
                fn,
                (z, variance, self.pixel_size, *(a for a in args if a is not None)),
                dtype,
            )
            out.update({("t", d, k): v for k, v in enumerate(values)})
        return out

    def rows(self, axis):
        """The factors of grid axis `axis` at every tap, and the taps' indices."""
        w = self.w
        tap = w.let(f"{self.starts[axis].name}[:, None] + {self.taps.name}[None, :]")
        z = w.cast(tap, self.dtype) - w.let(f"{self.per_axis[axis].name}[:, None]")
        factors = self.factors(axis, z, lambda v: w.let(f"{v.name}[:, None]"))
        if self.inside is not None:
            factors = {k: w.where(self.inside.name, v, 0.0) for k, v in factors.items()}
        return factors, tap % self.shape[axis]

    def sums(self, terms, load):
        """Per `(output, coefficient)` of `terms`, the sum of its terms, as
        `(output, coefficient, Value)`. `load(value, flat)` gathers `value` at the
        flat indices `flat`."""
        w, shape, ndim = self.w, self.shape, len(self.shape)
        keys, groups = {}, []
        for out, coefficient, value, sign, factors in terms:
            key = (out, id(coefficient))
            if key not in keys:
                keys[key] = len(groups)
                groups.append((out, coefficient, []))
            groups[keys[key]][2].append((value, sign, factors))
        (y_rows, y_index), (x_rows, x_index) = self.rows(ndim - 2), self.rows(ndim - 1)
        plane = w.let(
            f"{y_index.name}[:, :, None] * {shape[-1]} + {x_index.name}[:, None, :]"
        )

        def plane_sums(offset):
            """`{(value, y factor, x factor): (points,)}` over the plane at `offset`."""
            gathered, x_sums, out = {}, {}, {}
            for _, _, members in groups:
                for value, _, factors in members:
                    fy, fx = factors[-2], factors[-1]
                    if (value, fy, fx) in out:
                        continue
                    if value not in gathered:
                        flat = (
                            plane if offset is None else w.let(f"{offset} + {plane.name}")
                        )
                        gathered[value] = load(value, flat)
                    if (value, fx) not in x_sums:
                        x_sums[value, fx] = w.let(
                            f"tl.sum({gathered[value].name}"
                            f" * {x_rows[fx].name}[:, None, :], axis=2)"
                        )
                    out[value, fy, fx] = w.let(
                        f"tl.sum({y_rows[fy].name} * {x_sums[value, fx].name}, axis=1)"
                    )
            return out

        def accumulate(acc, sums, z_factors):
            new = []
            for k, (_, _, members) in enumerate(groups):
                parts = []
                for value, sign, factors in members:
                    s = sums[value, factors[-2], factors[-1]].name
                    if z_factors is not None:
                        s = f"{z_factors[factors[0]].name} * {s}"
                    parts.append(f"{'-' if sign < 0 else '+'} {s}")
                start = "" if acc is None else acc[k].name + " "
                new.append(w.let((start + " ".join(parts)).lstrip("+ ")))
            return new

        if ndim == 2:
            acc = accumulate(None, plane_sums(None), None)
        else:
            zero = w.zeros("i")

            def body(t, acc):
                z = w.cast(self.starts[0] + t, self.dtype) - self.per_axis[0]
                z_factors = self.factors(0, z, lambda v: v)
                index = (self.starts[0] + t) % shape[0]
                offset = w.let(f"{index.name}[:, None, None] * {shape[1] * shape[2]}")
                return accumulate(acc, plane_sums(offset.name), z_factors)

            acc = w.fori_loop(0, self.n_spread, body, [zero] * len(groups))
        return [(out, coefficient, a) for (out, coefficient, _), a in zip(groups, acc)]

    def outputs(self, terms, load):
        """`{output: Value}` of `terms`, coefficients applied."""
        out = {}
        for name, coefficient, total in self.sums(terms, load):
            value = total if coefficient is None else coefficient * total
            out[name] = value if name not in out else out[name] + value
        return out


@cache
def _make_spread_vjp_footprint_kernel(
    shape, n_spread, use_erf, points, m_total, dtype, batch
):
    """`_make_spread_vjp_kernel` by footprint (`_Footprint`). No atomics: each
    program writes its own points."""
    ndim = len(shape)
    coordinates = _COORDINATES[:ndim]
    params = [*coordinates, "amp", "var", "pix", "g"]
    params += [f"d{c}" for c in coordinates] + ["damp", "dvar", "dpix"]
    w = Writer("spread_vjp_footprint", params, points, m_total, batch)
    f = _Footprint(w, shape, n_spread, use_erf, dtype)
    terms = [("amp", None, "g", s, fs) for s, fs in _family(ndim, "amp")]
    for kind in [*(("coord", a) for a in range(ndim)), "var", "pix"]:
        terms += [(kind, f.amp, "g", s, fs) for s, fs in _family(ndim, kind)]
    out = f.outputs(terms, lambda value, flat: w.let(f"tl.load(g + {flat.name})"))
    # Grid axis `a` is coordinate `ndim - 1 - a`
    for a, c in enumerate(coordinates[::-1]):
        w.store_point(f"d{c}", out["coord", a])
    for name in ("amp", "var", "pix"):
        w.store_point(f"d{name}", out[name])
    return w.compile()


@cache
def _make_spread_vjp_tangent_footprint_kernel(
    shape, n_spread, use_erf, points, m_total, dtype, nonzero, n_directions, batch
):
    """`_make_spread_vjp_tangent_kernel` by footprint (`_Footprint`): each output's
    product-rule terms, `_family` and `_tangent_family`, summed separably. A loop over
    the directions, one at a time: the terms of all at once would not fit registers."""
    ndim = len(shape)
    coordinates = _COORDINATES[:ndim]
    names = (*coordinates, "amp", "var", "pix", "g")
    nonzero_of = dict(zip(names, nonzero))
    params = [*coordinates, "amp", "var", "pix", "g", *_tangent_params(names, nonzero)]
    params += [f"od{c}" for c in coordinates] + ["odamp", "odvar", "odpix"]
    w = Writer("spread_vjp_tangent_footprint", params, points, m_total, batch)
    # Grid axis `a` is coordinate `ndim - 1 - a`
    per_axis_names = coordinates[::-1]
    kinds = ["amp", *(("coord", a) for a in range(ndim)), "var", "pix"]

    def direction(d, carry):
        t = dict.fromkeys(names)
        for name in names[:-1]:
            if nonzero_of[name]:
                t[name] = (
                    w.let(f"tl.load(t_pix + {d.name})")
                    if name == "pix"
                    else w.load_point(f"t_{name}", d, m_total)
                )
        f = _Footprint(
            w,
            shape,
            n_spread,
            use_erf,
            dtype,
            lambda a: [(t[per_axis_names[a]], t["var"], t["pix"])],
        )
        tg = ("tg", 0) if nonzero_of["g"] else None
        terms = []
        for kind in kinds:
            family = _family(ndim, kind)
            tangent = _tangent_family(family, 0, lambda a: f.has_tangent(a, 0))
            # The gradient is `amp * sum(g * family)`, the amplitude's own `sum(g *
            # family)`
            amp = None if kind == "amp" else f.amp
            if tg is not None:
                terms += [(kind, amp, tg, s, fs) for s, fs in family]
            if t["amp"] is not None and kind != "amp":
                terms += [(kind, t["amp"], "g", s, fs) for s, fs in family]
            terms += [(kind, amp, "g", s, fs) for s, fs in tangent]

        def load(value, flat):
            if value == "g":
                return w.let(f"tl.load(g + {flat.name})")
            # int64: pixels times directions may pass 2^31
            return w.let(
                f"tl.load(t_g + {flat.name}.to(tl.int64) * {n_directions} + {d.name})"
            )

        out = f.outputs(terms, load)
        zero = w.zeros("i")
        for a, c in enumerate(per_axis_names):
            w.store_point(f"od{c}", out.get(("coord", a), zero), d, m_total)
        for name in ("amp", "var", "pix"):
            w.store_point(f"od{name}", out.get(name, zero), d, m_total)
        return carry

    w.fori_loop(0, n_directions, direction, [])
    return w.compile()


def _weight_tangent(dw_dz, dw_dvar, dw_dpix, tcoord, tvar, tpix):
    """Total differential of one separable weight. `z = index - coord`, so the
    coordinate tangent enters with `-dw/dz`."""
    return add(
        None if tcoord is None else -dw_dz * tcoord,
        mul(dw_dvar, tvar),
        mul(dw_dpix, tpix),
    )


@cache
def _make_spread_tangent_kernel(
    shape, n_spread, use_erf, block_size, m_total, dtype, nonzero, n_directions, batch
):
    """The tangent of `_make_spread_kernel` in `n_directions` directions:
    `d(a prod w) = da prod w + a sum_a tw_a prod_{b != a} w_b`, weights evaluated once
    per neighbour, one atomic add per direction."""
    ndim = len(shape)
    coordinates = _COORDINATES[:ndim]
    names = (*coordinates, "amp", "var", "pix")
    nonzero_of = dict(zip(names, nonzero))
    per_axis_names = coordinates[::-1]
    n_pixels = math.prod(shape)
    params = [*coordinates, "amp", "var", "pix", *_tangent_params(names, nonzero), "out"]
    w = Writer("spread_tangent", params, block_size, m_total, batch)
    amp, variance, pixel_size, per_axis, starts = _setup(w, ndim, n_spread)
    T = _read_directions(w, nonzero, names, n_directions, m_total)
    weight = partial(_kernel_weight, use_erf=use_erf)
    weight_and_grads = partial(_kernel_weight_and_grads, use_erf=use_erf)

    def per_neighbour(axis, z):
        c = per_axis_names[axis]
        if not (nonzero_of[c] or nonzero_of["var"] or nonzero_of["pix"]):
            return w.apply(weight, (z, variance, pixel_size), dtype), [
                None
            ] * n_directions
        wv, dw_dz, dw_dvar, dw_dpix = w.apply(
            weight_and_grads, (z, variance, pixel_size), dtype
        )
        return wv, [
            _weight_tangent(dw_dz, dw_dvar, dw_dpix, t[c], t["var"], t["pix"]) for t in T
        ]

    def last(flat, factors, carry):
        ws = [f[0] for f in factors]
        for d in range(n_directions):
            tval = add(
                mul(T[d]["amp"], _product(ws)),
                mul(amp, _tprod(ws, [f[1][d] for f in factors])),
            )
            w.atomic_add("out", d * n_pixels + flat, tval)
        return carry

    _walk(w, shape, n_spread, starts, per_axis, dtype, _Visitor(per_neighbour, last), ())
    return w.compile()


@cache
def _make_spread_vjp_tangent_kernel(
    shape, n_spread, use_erf, block_size, m_total, dtype, nonzero, n_directions, batch
):
    """The tangent of `_make_spread_vjp_kernel` in `n_directions` directions, by the
    product rule.

    The gather is linear in `g`, so `g`'s tangent is the gather of `tg` with the
    primal factors. Each residual tangent needs the total differential of every
    per-pixel factor -- second derivatives of the weight -- which `jax.jvp` of
    `_kernel_weight_and_grads` supplies, written into the kernel, over only the
    nonzero inputs. The weights and their derivatives are evaluated once per neighbour
    and contracted with every direction; the primal gather is not accumulated."""
    ndim = len(shape)
    coordinates = _COORDINATES[:ndim]
    names = (*coordinates, "amp", "var", "pix", "g")
    nonzero_of = dict(zip(names, nonzero))
    per_axis_names = coordinates[::-1]
    params = [*coordinates, "amp", "var", "pix", "g", *_tangent_params(names, nonzero)]
    params += [f"od{c}" for c in coordinates] + ["odamp", "odvar", "odpix"]
    w = Writer("spread_vjp_tangent", params, block_size, m_total, batch)
    amp, variance, pixel_size, per_axis, starts = _setup(w, ndim, n_spread)
    T = _read_directions(w, nonzero, names, n_directions, m_total)
    weight_and_grads = partial(_kernel_weight_and_grads, use_erf=use_erf)
    zero = w.zeros("i")

    def weight_tangent(z, tangents):
        """`jax.jvp` of the weight and its gradient over the non-`None` tangents."""
        present = tuple(t is not None for t in tangents)

        def fn(z, variance, pixel_size, *nonzero_tangents):
            it = iter(nonzero_tangents)
            full = [next(it) if p else None for p in present]
            return jvp_over_nonzero(weight_and_grads, (z, variance, pixel_size), full)[1]

        args = (z, variance, pixel_size, *(t for t in tangents if t is not None))
        return w.apply(fn, args, dtype)

    def per_neighbour(axis, z):
        c = per_axis_names[axis]
        primal = w.apply(weight_and_grads, (z, variance, pixel_size), dtype)
        if not (nonzero_of[c] or nonzero_of["var"] or nonzero_of["pix"]):
            return primal, [(None,) * 4] * n_directions
        tangents = []
        for t in T:
            tz = None if t[c] is None else -t[c]
            tangents.append(weight_tangent(z, (tz, t["var"], t["pix"])))
        return primal, tangents

    def last(flat, factors, acc):
        (ws, dws, vws, hws) = (list(f) for f in zip(*(p for p, _ in factors)))
        g = w.gather("g", flat)
        f_amp = _product(ws)
        f_coords = [-(dws[a] * _product(_others(ws, a))) for a in range(ndim)]
        f_var = add(*(vws[a] * _product(_others(ws, a)) for a in range(ndim)))
        f_pix = add(*(hws[a] * _product(_others(ws, a)) for a in range(ndim)))
        new_acc = []
        for d in range(n_directions):
            Tws, Tdws, Tvws, Thws = (list(f) for f in zip(*(t[d] for _, t in factors)))
            Tf_amp = _tprod(ws, Tws)
            Tf_coords = [
                neg(_tprod([dws[a], *_others(ws, a)], [Tdws[a], *_others(Tws, a)]))
                for a in range(ndim)
            ]
            Tf_var = add(
                *(
                    _tprod([vws[a], *_others(ws, a)], [Tvws[a], *_others(Tws, a)])
                    for a in range(ndim)
                )
            )
            Tf_pix = add(
                *(
                    _tprod([hws[a], *_others(ws, a)], [Thws[a], *_others(Tws, a)])
                    for a in range(ndim)
                )
            )
            # int64: pixels times directions may pass 2^31
            tg = (
                w.gather(
                    "t_g", w.let(f"{source(flat)}.to(tl.int64) * {n_directions} + {d}")
                )
                if nonzero_of["g"]
                else None
            )
            tamp = T[d]["amp"]

            def tangent(f, Tf):
                return add(mul(tg, amp * f), mul(g, add(mul(tamp, f), mul(amp, Tf))))

            odamp, odcoords, odvar, odpix = acc[d]
            new_acc.append(
                [
                    add(odamp, mul(tg, f_amp), mul(g, Tf_amp)),
                    [
                        add(o, tangent(f, Tf))
                        for o, f, Tf in zip(odcoords, f_coords, Tf_coords)
                    ],
                    add(odvar, tangent(f_var, Tf_var)),
                    add(odpix, tangent(f_pix, Tf_pix)),
                ]
            )
        return new_acc

    init = [[zero, [zero] * ndim, zero, zero] for _ in range(n_directions)]
    acc = _walk(
        w, shape, n_spread, starts, per_axis, dtype, _Visitor(per_neighbour, last), init
    )
    for d, (odamp, odcoords, odvar, odpix) in enumerate(acc):
        for c, value in zip(coordinates, odcoords[::-1]):
            w.store_point(f"od{c}", value, d, m_total)
        w.store_point("odamp", odamp, d, m_total)
        w.store_point("odvar", odvar, d, m_total)
        w.store_point("odpix", odpix, d, m_total)
    return w.compile()


# ============================================================================
# Calls
# ============================================================================


def _launch(
    make, shape, operands, out_shapes, accumulate, n_spread, use_erf, name, *extra
):
    m_total, dtype = operands[0].shape[0], operands[0].dtype
    block_size = choose_block_size(n_spread, ndim=len(shape))
    build = partial(
        make, shape, n_spread, use_erf, block_size, m_total, dtype.name, *extra
    )
    return launch(
        build,
        operands,
        out_shapes,
        accumulate,
        math.ceil(m_total / block_size),
        dtype,
        name,
    )


def _launch_gather(
    make,
    make_footprint,
    shape,
    operands,
    out_shapes,
    n_spread,
    use_erf,
    name,
    *extra,
    n_directions=1,
):
    """`_launch` of the gather `make`, or by footprint `make_footprint` as
    `_gathers_by_footprint` chooses once the vmapped batch is known."""
    m_total, dtype = operands[0].shape[0], operands[0].dtype
    footprint = _gathers_by_footprint(shape, n_spread, m_total * n_directions)

    def variant(batch):
        if footprint(batch):
            block_size, kernel = _footprint_points(n_spread), make_footprint
            warps = _FOOTPRINT_WARPS
            kernel_name = f"{name}_footprint"
        else:
            block_size = choose_block_size(n_spread, ndim=len(shape))
            kernel, warps, kernel_name = make, None, name
        build = partial(
            kernel, shape, n_spread, use_erf, block_size, m_total, dtype.name, *extra
        )
        return build, math.ceil(m_total / block_size), kernel_name, warps

    build, grid_size, kernel_name, warps = variant(1)
    return launch(
        build,
        operands,
        out_shapes,
        False,
        grid_size,
        dtype,
        kernel_name,
        num_warps=warps,
        select=variant,
    )


def _primal_operands(coords, amplitude, variance, pixel_size):
    """The kernels' primal operands: per point, then the pixel size as `(1,)`."""
    m_total, dtype = coords[0].shape[0], coords[0].dtype
    return (
        coords[0],
        *(c.astype(dtype) for c in coords[1:]),
        amplitude.astype(dtype),
        jnp.broadcast_to(variance, (m_total,)).astype(dtype),
        jnp.reshape(pixel_size, (1,)).astype(dtype),
    )


def _spread(shape, coords, amplitude, variance, pixel_size, n_spread, use_erf):
    def spread_one(coords, amplitude, variance, pixel_size):
        return _spread_one(
            shape, coords, amplitude, variance, pixel_size, n_spread, use_erf
        )

    batchable = custom_vmap(spread_one)

    @batchable.def_vmap
    def _rule(axis_size, in_batched, *args):
        in_axes = jax.tree.map(lambda b: 0 if b else None, tuple(in_batched))
        with counting_point_sets(axis_size):
            return jax.vmap(spread_one, in_axes=in_axes)(*args), True

    return batchable(tuple(coords), amplitude, variance, pixel_size)


def _spread_one(shape, coords, amplitude, variance, pixel_size, n_spread, use_erf):
    if isinstance(n_spread, tuple):
        primals = (*coords, amplitude, variance, pixel_size)
        return _scatter_segments(shape, primals, (), None, n_spread, use_erf, 1)[0]
    operands = _primal_operands(coords, amplitude, variance, pixel_size)
    cells = operands[0].shape[0] * n_spread ** len(shape)
    method = choose_spread_method(
        CRYOJAX_SCATTER_METHOD, shape, n_spread, operands[0].dtype, cells
    )
    if method is not None:
        model = _Scatter(n_spread, use_erf, None)
        return _scatter_by_subproblems(shape, operands, (), model, 1, method)[0]
    (out,) = _launch(
        _make_spread_kernel,
        shape,
        operands,
        [(math.prod(shape),)],
        True,
        n_spread,
        use_erf,
        "spread",
    )
    return out.reshape(shape)


def _scatter_by_subproblems(shape, operands, tangents, model, n_directions, method):
    """`(n_directions, *shape)`, the kernels' `operands` and `tangents` spread by
    `model` and `method`."""
    ndim = len(shape)
    u = jnp.stack(operands[:ndim], axis=-1)
    rest = [x[None] for x in (*operands[ndim:], *tangents)]
    (out,) = spread_by_subproblems(
        u[None],
        rest,
        shape,
        model.n_spread,
        model,
        1,
        n_directions,
        method,
    )
    return out.reshape(n_directions, *shape)


@dataclasses.dataclass(frozen=True)
class _Scatter:
    """`spread_by_subproblems`' model of the scatter (`nonzero` `None`) or its tangent,
    `nonzero` aligned with the primals: as `_make_spread_kernel` and
    `_make_spread_tangent_kernel`, from their operands."""

    n_spread: int
    use_erf: bool
    nonzero: tuple[bool, ...] | None
    # an atom's gaussians share a position, and would share a warp
    hashed_order = True

    @property
    def name(self):
        return "spread" if self.nonzero is None else "spread_tangent"

    @property
    def params(self):
        if self.nonzero is None:
            return ("amp", "var", "pix")
        names = (*_COORDINATES[: len(self.nonzero) - 3], "amp", "var", "pix")
        return ("amp", "var", "pix", *_tangent_params(names, self.nonzero))

    def write(self, axes, dtype, outer_rows):
        # A parameter `p`'s value is `{p}v`; `pix` and its tangent are per program
        w = Writer.expressions()
        setup = ["pixv = gl.load(pix + b)"]
        for p in self.params:
            if p == "t_pix":
                setup.append("t_pixv = gl.load(t_pix + b * D + d)")
            elif p != "pix":
                offset = "b * M + j" if p in ("amp", "var") else "(b * D + d) * M + j"
                other = 1.0 if p == "var" else 0.0
                w.emit(f"{p}v = gl.load({p} + {offset}, mask=m, other={other})")
        nonzero = self.nonzero or (False,) * (len(axes) + 3)
        *_, nonzero_amp, nonzero_var, nonzero_pix = nonzero
        product_rule = any(nonzero[: len(axes)]) or nonzero_var or nonzero_pix
        fn = _kernel_weight_and_grads if product_rule else _kernel_weight
        fn = partial(fn, use_erf=self.use_erf)

        def per_point(name, x_row):
            # `{name}v`, or its x row `(points, row)`
            return Value(w, f"{name}v[:, None]" if x_row else f"{name}v")

        def weight(z, k, x_row):
            """Axis `k`'s weight at `z` and, with the product rule, its tangent."""
            args = (z, per_point("var", x_row), Value(w, "pixv"))
            if not product_rule:
                return w.apply(fn, args, dtype), None
            value, *grads = w.apply(fn, args, dtype)
            coordinate = _COORDINATES[k]
            tangents = (
                per_point(f"t_{coordinate}", x_row) if nonzero[k] else None,
                per_point("t_var", x_row) if nonzero_var else None,
                Value(w, "t_pixv") if nonzero_pix else None,
            )
            return value, _weight_tangent(*grads, *tangents)

        zx = w.let("(stx[:, None] + xcol.to(dt)[None, :]) - ux[:, None]")
        wx, twx = weight(zx, 0, True)
        awx = per_point("amp", True) * wx
        if self.nonzero is None:
            ckx = awx
        else:
            tamp = per_point("t_amp", True) if nonzero_amp else None
            ckx = add(mul(tamp, wx), mul(per_point("amp", True), twx))
        terms = [] if ckx is None else [(ckx.name, None)]
        for k, a in enumerate(axes[1:], start=1):
            if outer_rows:
                taps = {"": f"(st{a}[:, None] + xcol.to(dt)[None, :]) - u{a}[:, None]"}
            else:
                taps = {f"_{t}": f"(st{a} + {t}) - u{a}" for t in range(self.n_spread)}
            for suffix, z in taps.items():
                kt, dkt = weight(w.let(z), k, outer_rows)
                w.emit(f"k{a}{suffix} = {kt.name}")
                if dkt is not None:
                    w.emit(f"dk{a}{suffix} = {dkt.name}")
            if dkt is not None:
                terms.append((awx.name, a))
        return setup, w.lines, terms


def _spread_vjp(shape, res, g, n_spread, use_erf):
    if isinstance(n_spread, tuple):
        return gather_runs(
            n_spread, res, (), (), lambda w, r, _: _spread_vjp(shape, r, g, w, use_erf)
        )
    *coords, amplitude, variance, pixel_size = res
    operands = _primal_operands(coords, amplitude, variance, pixel_size)
    dtype, m_total = operands[0].dtype, operands[0].shape[0]
    out = _launch_gather(
        _make_spread_vjp_kernel,
        _make_spread_vjp_footprint_kernel,
        shape,
        [*operands, g.astype(dtype).reshape(-1)],
        [(m_total,)] * (len(shape) + 3),
        n_spread,
        use_erf,
        "spread_vjp",
    )
    *dcoords, damplitude, dvariance_pp, dpixel_size_pp = out
    dvariance = jnp.sum(dvariance_pp) if jnp.ndim(variance) == 0 else dvariance_pp
    return (*dcoords, damplitude, dvariance, jnp.sum(dpixel_size_pp))


def _spread_tangent(shape, primals, nonzero_tangents, nonzero, n_spread, use_erf):
    """The scatter's tangent in every direction of `nonzero_tangents`, each with a
    leading direction axis (aligned with the `True`s of `nonzero`):
    `(n_directions, *shape)`."""
    n_directions = nonzero_tangents[0].shape[0]
    if isinstance(n_spread, tuple):
        return _scatter_segments(
            shape, primals, nonzero_tangents, nonzero, n_spread, use_erf, n_directions
        )
    *coords, amplitude, variance, pixel_size = primals
    operands = _primal_operands(coords, amplitude, variance, pixel_size)
    names = (*_COORDINATES[: len(shape)], "amp", "var", "pix")
    tangents = tangent_operands(
        nonzero_tangents,
        [p for p, nz in zip(operands, nonzero) if nz],
        [n for n, nz in zip(names, nonzero) if nz],
        operands[0].dtype,
    )
    cells = n_directions * operands[0].shape[0] * n_spread ** len(shape)
    method = choose_spread_method(
        CRYOJAX_SCATTER_METHOD, shape, n_spread, operands[0].dtype, cells
    )
    if method is not None:
        model = _Scatter(n_spread, use_erf, nonzero)
        return _scatter_by_subproblems(
            shape, operands, tangents, model, n_directions, method
        )
    (out,) = _launch(
        _make_spread_tangent_kernel,
        shape,
        [*operands, *tangents],
        [(n_directions * math.prod(shape),)],
        True,
        n_spread,
        use_erf,
        "spread_tangent",
        nonzero,
        n_directions,
    )
    return out.reshape(n_directions, *shape)


def _spread_vjp_tangent(shape, res, g, nonzero_tangents, nonzero, n_spread, use_erf):
    """The gather's tangent -- its outputs' -- in every direction of
    `nonzero_tangents` (leading direction axis, aligned with the `True`s of
    `nonzero`)."""
    if isinstance(n_spread, tuple):

        def gather(width, res, tangents):
            return _spread_vjp_tangent(shape, res, g, tangents, nonzero, width, use_erf)

        return gather_runs(n_spread, res, nonzero_tangents, nonzero, gather)
    *coords, amplitude, variance, pixel_size = res
    n_directions = nonzero_tangents[0].shape[0]
    operands = _primal_operands(coords, amplitude, variance, pixel_size)
    dtype, m_total = operands[0].dtype, operands[0].shape[0]
    operands = (*operands, g.astype(dtype).reshape(-1))
    names = (*_COORDINATES[: len(shape)], "amp", "var", "pix", "g")
    tangents = tangent_operands(
        nonzero_tangents,
        [p for p, nz in zip(operands, nonzero) if nz],
        [n for n, nz in zip(names, nonzero) if nz],
        dtype,
    )
    if nonzero[-1]:
        # `t_g` pixel-major: a cell's directions adjacent, read together
        *tangents, t_g = tangents
        tangents = (*tangents, t_g.reshape(n_directions, -1).T.reshape(-1))
    out = _launch_gather(
        _make_spread_vjp_tangent_kernel,
        _make_spread_vjp_tangent_footprint_kernel,
        shape,
        [*operands, *tangents],
        [(n_directions, m_total)] * (len(shape) + 3),
        n_spread,
        use_erf,
        "spread_vjp_tangent",
        nonzero,
        n_directions,
        n_directions=n_directions,
    )
    *odcoords, odamplitude, odvariance_pp, odpixel_size_pp = out
    return (
        *odcoords,
        odamplitude,
        jnp.sum(odvariance_pp, axis=-1) if jnp.ndim(variance) == 0 else odvariance_pp,
        jnp.sum(odpixel_size_pp, axis=-1),
    )


# A `tuple` `n_spread`, `((width, count), ...)`, spreads consecutive runs of points at
# their own widths. The scatters bin every run in one sort into one buffer when every
# width spreads by subproblems; the gathers, which do not bin, run each slice.


def _scatter_segments(shape, primals, nonzero_tangents, nonzero, segments, use_erf, n):
    """`(n, *shape)`: the scatter (`nonzero` `None`, `n` 1) or its tangent of each run
    of `segments`, summed."""
    ndim = len(shape)
    dtype = primals[0].dtype
    cells = n * sum(count * w**ndim for w, count in segments)
    methods = [
        choose_spread_method(CRYOJAX_SCATTER_METHOD, shape, w, dtype, cells)
        for w, _ in segments
    ]
    if all(m is not None for m in methods):
        operands = _primal_operands(primals[:ndim], *primals[ndim:])
        tangents = ()
        if nonzero is not None:
            names = (*_COORDINATES[:ndim], "amp", "var", "pix")
            tangents = tangent_operands(
                nonzero_tangents,
                [p for p, nz in zip(operands, nonzero) if nz],
                [n for n, nz in zip(names, nonzero) if nz],
                dtype,
            )
        runs = tuple(
            (count, width, _Scatter(width, use_erf, nonzero), method)
            for (width, count), method in zip(segments, methods)
        )
        u = jnp.stack(operands[:ndim], axis=-1)
        rest = [x[None] for x in (*operands[ndim:], *tangents)]
        (out,) = spread_segments_by_subproblems(u[None], rest, shape, runs, 1, n)
        return out.reshape(n, *shape)
    per_point = points_per_value(primals)
    tangent_per_point = [p for p, nz in zip(per_point, nonzero or ()) if nz]
    total = jnp.zeros((n, *shape), dtype)
    for width, start, stop in run_slices(segments):
        if start == stop:
            continue
        sliced = take_points(primals, per_point, start, stop, 0)
        if nonzero is None:
            *coords, amplitude, variance, pixel_size = sliced
            out = _spread_one(
                shape, coords, amplitude, variance, pixel_size, width, use_erf
            )
            total = total + out[None]
        else:
            t = take_points(nonzero_tangents, tangent_per_point, start, stop, 1)
            total = total + _spread_tangent(shape, sliced, t, nonzero, width, use_erf)
    return total


# ============================================================================
# Wrappers and forward-mode (JVP) rules
# ============================================================================
#
# JAX cannot differentiate these kernels itself (jax_triton gives its call no JVP
# rule), so each wrapper carries a `jax.custom_jvp` whose tangent is a kernel of its
# own.
#
# A rule returns the primal kernel and a TANGENT-ONLY kernel as two separate calls,
# never one fused kernel producing both. That is what makes the rules linearizable:
# `jax.linearize` keeps the primal (known) and records the tangent kernel as the
# linear map, so an optimizer that already holds the gradient at a point can apply
# the tangent map there -- Hessian-vector products -- without recomputing the primal
# scatter or gather.
#
# The tangent kernels take any number of DIRECTIONS at one primal point: a `jax.vmap`
# over tangents (a batch of Hessian-vector products, `jax.jacfwd`) is routed by
# `custom_vmap` to one launch that evaluates the weights and their derivatives once
# per neighbour and accumulates every direction, instead of one program per direction.
# They are also SPECIALIZED on which tangents are symbolic zeros
# (`symbolic_zeros=True`): a term multiplied by a zero loaded from memory still costs
# its weight evaluation, so zero terms are dropped at trace time, the nonzero pattern
# being a static key of the cached kernel factory.


@partial(jax.custom_jvp, nondiff_argnums=(5, 6, 7, 8))
def spread_2d(i, j, amplitude, variance, pixel_size, ny, nx, n_spread, use_erf):
    return _spread((ny, nx), (i, j), amplitude, variance, pixel_size, n_spread, use_erf)


@partial(jax.custom_jvp, nondiff_argnums=(6, 7, 8, 9, 10))
def spread_3d(i, j, k, amplitude, variance, voxel_size, nz, ny, nx, n_spread, use_erf):
    return _spread(
        (nz, ny, nx), (i, j, k), amplitude, variance, voxel_size, n_spread, use_erf
    )


@partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2, 3))
def spread_vjp_2d(ny, nx, n_spread, use_erf, res, g):
    return _spread_vjp((ny, nx), res, g, n_spread, use_erf)


@partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2, 3, 4))
def spread_vjp_3d(nz, ny, nx, n_spread, use_erf, res, g):
    return _spread_vjp((nz, ny, nx), res, g, n_spread, use_erf)


@cache
def _spread_tangent_batchable(shape, n_spread, use_erf, nonzero):
    num_primals = len(shape) + 3

    def impl(primals, tangents):
        return _spread_tangent(shape, primals, tangents, nonzero, n_spread, use_erf)

    def single(*args):
        primals, tangents = args[:num_primals], args[num_primals:]
        return impl(primals, tuple(t[None] for t in tangents))[0]

    return batchable(single, num_primals, impl)


@cache
def _spread_vjp_tangent_batchable(shape, n_spread, use_erf, nonzero):
    num_primals = len(shape) + 4

    def impl(primals, tangents):
        res, g = primals[:-1], primals[-1]
        return _spread_vjp_tangent(shape, res, g, tangents, nonzero, n_spread, use_erf)

    def single(*args):
        primals, tangents = args[:num_primals], args[num_primals:]
        return jax.tree.map(
            lambda t: t[0], impl(primals, tuple(t[None] for t in tangents))
        )

    return batchable(single, num_primals, impl)


def spread_tangent_2d(
    i, j, amplitude, variance, pixel_size, tangents, ny, nx, n_spread, use_erf
):
    """The tangent of the 2D scatter; `tangents` aligned with the five primals, symbolic
    zeros allowed and dropped at trace time. Under `jax.vmap` over the tangents, every
    direction runs in one launch."""
    nonzero = tuple(not is_zero(t) for t in tangents)
    fn = _spread_tangent_batchable((ny, nx), n_spread, use_erf, nonzero)
    return fn(
        i, j, amplitude, variance, pixel_size, *(t for t in tangents if not is_zero(t))
    )


def spread_tangent_3d(
    i, j, k, amplitude, variance, voxel_size, tangents, nz, ny, nx, n_spread, use_erf
):
    """3D twin of `spread_tangent_2d`."""
    nonzero = tuple(not is_zero(t) for t in tangents)
    fn = _spread_tangent_batchable((nz, ny, nx), n_spread, use_erf, nonzero)
    return fn(
        i, j, k, amplitude, variance, voxel_size, *(t for t in tangents if not is_zero(t))
    )


def spread_vjp_tangent_2d(ny, nx, n_spread, use_erf, res, g, tres, tg):
    """The tangent of the 2D gather's five outputs; `tres`/`tg` may hold symbolic zeros,
    dropped at trace time. Under `jax.vmap` over the tangents, every direction runs in
    one launch."""
    tangents = (*tres, tg)
    nonzero = tuple(not is_zero(t) for t in tangents)
    fn = _spread_vjp_tangent_batchable((ny, nx), n_spread, use_erf, nonzero)
    return fn(*res, g, *(t for t in tangents if not is_zero(t)))


def spread_vjp_tangent_3d(nz, ny, nx, n_spread, use_erf, res, g, tres, tg):
    """3D twin of `spread_vjp_tangent_2d`."""
    tangents = (*tres, tg)
    nonzero = tuple(not is_zero(t) for t in tangents)
    fn = _spread_vjp_tangent_batchable((nz, ny, nx), n_spread, use_erf, nonzero)
    return fn(*res, g, *(t for t in tangents if not is_zero(t)))


def _spread_2d_jvp_rule(ny, nx, n_spread, use_erf, primals, tangents):
    # Two calls, never one: the primal stays known under `jax.linearize`.
    out = spread_2d(*primals, ny, nx, n_spread, use_erf)
    if all(is_zero(t) for t in tangents):
        return out, jnp.zeros_like(out)
    return out, spread_tangent_2d(*primals, tangents, ny, nx, n_spread, use_erf)


def _spread_3d_jvp_rule(nz, ny, nx, n_spread, use_erf, primals, tangents):
    out = spread_3d(*primals, nz, ny, nx, n_spread, use_erf)
    if all(is_zero(t) for t in tangents):
        return out, jnp.zeros_like(out)
    return out, spread_tangent_3d(*primals, tangents, nz, ny, nx, n_spread, use_erf)


def _spread_vjp_2d_jvp_rule(ny, nx, n_spread, use_erf, primals, tangents):
    res, g = primals
    tres, tg = tangents
    out = spread_vjp_2d(ny, nx, n_spread, use_erf, res, g)
    if is_zero(tg) and all(is_zero(t) for t in tres):
        return out, jax.tree.map(jnp.zeros_like, out)
    return out, spread_vjp_tangent_2d(ny, nx, n_spread, use_erf, res, g, tres, tg)


def _spread_vjp_3d_jvp_rule(nz, ny, nx, n_spread, use_erf, primals, tangents):
    res, g = primals
    tres, tg = tangents
    out = spread_vjp_3d(nz, ny, nx, n_spread, use_erf, res, g)
    if is_zero(tg) and all(is_zero(t) for t in tres):
        return out, jax.tree.map(jnp.zeros_like, out)
    return out, spread_vjp_tangent_3d(nz, ny, nx, n_spread, use_erf, res, g, tres, tg)


spread_2d.defjvp(_spread_2d_jvp_rule, symbolic_zeros=True)
spread_3d.defjvp(_spread_3d_jvp_rule, symbolic_zeros=True)
spread_vjp_2d.defjvp(_spread_vjp_2d_jvp_rule, symbolic_zeros=True)
spread_vjp_3d.defjvp(_spread_vjp_3d_jvp_rule, symbolic_zeros=True)
