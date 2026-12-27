"""The native NUFFT's GPU kernels against its pure-JAX backend.

The kernels compile with Triton (jax-triton has no interpret mode), so every kernel test
needs a GPU.
"""

import itertools
import math
from functools import partial

import cryojax.ndimage as im
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cryojax.ndimage import _internal, _triton
from cryojax.ndimage._nufft import api as nufft_api, triton
from cryojax.ndimage._nufft.kernel import make_pswf_kernel
from cryojax.ndimage._nufft.spread import interp, interp_bwd, spread, spread_bwd
from cryojax.ndimage._triton import FINUFFT_METHODS
from jax.extend import core as jax_core  # jaxpr inspection only
from jax.sharding import NamedSharding, PartitionSpec as P


# `CRYOJAX_SCATTER_METHOD`'s names for the subproblem methods
TILED_METHODS = ("tiled-per-point", "tiled-per-cell")

jax.config.update("jax_enable_x64", True)

requires_gpu = pytest.mark.skipif(
    jax.default_backend() != "gpu", reason="the GPU kernels require a CUDA GPU"
)

FINE_SHAPES = [(40, 36), (18, 16, 20)]
PIXEL_SIZE = 0.7


def _use_spread_method(monkeypatch, method):
    """Set the native spreading method, retracing compiled functions."""
    monkeypatch.setattr(triton, "CRYOJAX_SCATTER_METHOD", method)
    jax.clear_caches()


@pytest.fixture(autouse=True)
def _nupts_driven_by_default(monkeypatch):
    """Tests spread nupts-driven unless they choose a method."""
    monkeypatch.setattr(triton, "CRYOJAX_SCATTER_METHOD", "per-point")


@pytest.fixture(
    params=[
        "per-point",
        *(pytest.param(m, marks=requires_gpu) for m in TILED_METHODS),
    ]
)
def spread_method(request, monkeypatch):
    _use_spread_method(monkeypatch, request.param)
    yield request.param
    jax.clear_caches()


def _relative_error(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


def _out_avals(eqn):
    """A kernel's outputs: its results and the zeros buffers (refs) it adds into."""
    refs = [v.aval.inner_aval for v in eqn.invars if hasattr(v.aval, "inner_aval")]
    return refs + [v.aval for v in eqn.outvars]


def _gpu_kernel_calls(fn, *args):
    """Every kernel call in `fn`'s traced program, as `(out_shapes, n_grid_axes)`."""
    return [
        ([a.shape for a in _out_avals(eqn)], len(eqn.params["grid"]))
        for eqn in _gpu_kernel_eqns(fn, *args)
    ]


def _gpu_kernel_names(fn, *args):
    return sorted(eqn.params["name"] for eqn in _gpu_kernel_eqns(fn, *args))


def _gpu_kernel_eqns(fn, *args):
    """Every kernel call in `fn`'s traced program."""
    found = []

    def walk(v):
        if isinstance(v, jax_core.ClosedJaxpr):
            visit(v.jaxpr)
        elif isinstance(v, jax_core.Jaxpr):
            visit(v)
        elif isinstance(v, (tuple, list)):
            for w in v:
                walk(w)
        elif isinstance(v, dict):
            for w in v.values():
                walk(w)

    def visit(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "triton_kernel_call":
                found.append(eqn)
            for v in eqn.params.values():
                walk(v)

    visit(jax.make_jaxpr(fn)(*args).jaxpr)
    return found


def _fine_problem(fine_shape, num_points, num_grids, seed, batch=()):
    """Fine-grid coordinates over twice the box, so that points wrap, with strengths and
    grids."""
    rng = np.random.default_rng(seed)
    m = np.array(fine_shape[::-1])
    u = rng.uniform(-m / 2, 1.5 * m, (*batch, num_points, m.size))
    c = rng.normal(size=(*batch, num_grids, num_points))
    g = rng.normal(size=(*batch, num_grids, *fine_shape))
    return jnp.asarray(u), jnp.asarray(c), jnp.asarray(g)


def _kernel(fine_shape):
    return make_pswf_kernel(1e-6, 2.0, len(fine_shape), np.float64)


#
# Kernels
#
@requires_gpu
@pytest.mark.parametrize("fine_shape", FINE_SHAPES)
def test_spread_matches_pure_jax(fine_shape):
    kernel = _kernel(fine_shape)
    u, c, _ = _fine_problem(fine_shape, 40, 2, seed=0)
    actual = triton.spread(u, c, fine_shape, triton.make_kernel_key(kernel))
    expected = spread(u, c, fine_shape, kernel)
    assert actual.shape == expected.shape
    assert _relative_error(actual, expected) <= 1e-12


@requires_gpu
@pytest.mark.parametrize(
    "values, positions", [(True, False), (True, True), (False, True)]
)
@pytest.mark.parametrize("fine_shape", FINE_SHAPES)
def test_interp_matches_pure_jax(fine_shape, values, positions):
    kernel = _kernel(fine_shape)
    # Not a multiple of the block size: the last program has masked lanes
    u, weights, g = _fine_problem(fine_shape, 150, 2, seed=1)
    actual_values, actual_u_bar = triton.interp(
        u,
        g,
        weights if positions else None,
        fine_shape,
        triton.make_kernel_key(kernel),
        values=values,
        positions=positions,
    )
    if values:
        assert _relative_error(actual_values, interp(u, g, kernel)) <= 1e-12
    else:
        assert actual_values is None
    if positions:
        expected_u_bar, _ = interp_bwd(u, g, weights, kernel)
        assert _relative_error(actual_u_bar, expected_u_bar) <= 1e-12
    else:
        assert actual_u_bar is None


@requires_gpu
def test_spread_vjp_gather_matches_pure_jax():
    fine_shape = FINE_SHAPES[0]
    kernel = _kernel(fine_shape)
    u, c, g_bar = _fine_problem(fine_shape, 150, 3, seed=2)
    c_bar, u_bar = triton.interp(
        u, g_bar, c, fine_shape, triton.make_kernel_key(kernel), True, True
    )
    expected_u_bar, expected_c_bar = spread_bwd(u, c, g_bar, kernel)
    assert _relative_error(c_bar, expected_c_bar) <= 1e-12
    assert _relative_error(u_bar, expected_u_bar) <= 1e-12


#
# Batching
#
@pytest.mark.parametrize("fine_shape", FINE_SHAPES)
def test_vmap_over_strengths_is_one_launch(fine_shape):
    key = triton.make_kernel_key(_kernel(fine_shape))
    u, c, g = _fine_problem(fine_shape, 150, 2, seed=3)
    batched_c, batched_g = jnp.stack([c, 2 * c, -c]), jnp.stack([g, 2 * g, -g])

    def spread_fn(c):
        return triton.spread(u, c, fine_shape, key)

    def interp_fn(g, weights):
        return triton.interp(u, g, weights, fine_shape, key, True, True)

    size = int(np.prod(fine_shape))
    assert _gpu_kernel_calls(jax.vmap(spread_fn), batched_c) == [([(6, size)], 1)]
    # Values per grid, the position gradient per batch member and axis
    assert _gpu_kernel_calls(jax.vmap(interp_fn), batched_g, batched_c) == [
        ([(6, 150)] + [(3, 150)] * len(fine_shape), 1)
    ]


@requires_gpu
def test_vmap_over_grids_matches_unbatched():
    """The batched kernel reduces the position gradient within each batch member."""
    fine_shape = FINE_SHAPES[0]
    kernel = _kernel(fine_shape)
    key = triton.make_kernel_key(kernel)
    u, weights, g = _fine_problem(fine_shape, 150, 2, seed=4)
    _, batched_weights, batched_g = _fine_problem(fine_shape, 150, 2, seed=5, batch=(3,))

    def interp_fn(g, weights):
        return triton.interp(u, g, weights, fine_shape, key, True, True)

    for in_axes, args in [
        ((0, 0), (batched_g, batched_weights)),
        ((None, 0), (g, batched_weights)),
        ((0, None), (batched_g, weights)),
    ]:
        values, u_bar = jax.vmap(interp_fn, in_axes=in_axes)(*args)
        for b in range(3):
            g_b, weights_b = (
                x if axis is None else x[b] for x, axis in zip(args, in_axes)
            )
            expected_values, expected_u_bar = spread_bwd(u, weights_b, g_b, kernel)[::-1]
            assert _relative_error(values[b], expected_values) <= 1e-12
            assert _relative_error(u_bar[b], expected_u_bar) <= 1e-12

    u, batched_c, _ = _fine_problem(fine_shape, 30, 2, seed=6, batch=(3,))
    grids = jax.vmap(lambda c: triton.spread(u[0], c, fine_shape, key))(batched_c)
    for b in range(3):
        expected = spread(u[0], batched_c[b], fine_shape, kernel)
        assert _relative_error(grids[b], expected) <= 1e-12


def test_empty_points_under_vmap():
    """A vmap over strengths or grids with no points launches nothing and gives zeros."""
    fine_shape = FINE_SHAPES[0]
    key = triton.make_kernel_key(_kernel(fine_shape))
    u, c, g = _fine_problem(fine_shape, 0, 2, seed=7, batch=(3,))

    def spread_fn(c):
        return triton.spread(u[0], c, fine_shape, key)

    def interp_fn(g, weights):
        return triton.interp(u[0], g, weights, fine_shape, key, True, True)

    assert _gpu_kernel_calls(jax.vmap(spread_fn), c) == []
    assert _gpu_kernel_calls(jax.vmap(interp_fn), g, c) == []
    grids = jax.vmap(spread_fn)(c)
    values, u_bar = jax.vmap(interp_fn)(g, c)
    assert grids.shape == (3, 2, *fine_shape) and not np.any(np.asarray(grids))
    assert values.shape == (3, 2, 0) and u_bar.shape == (3, 0, 2)


#
# Forward mode
#
def _directions(primals, n_directions, seed):
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.normal(size=(n_directions, *p.shape))) for p in primals)


def _jvp_in(fn, primals, moving, directions):
    """`jax.vmap` over directions of `jax.jvp(fn)` in the `moving` primals; the others
    are closed over, so their tangents are symbolic zeros."""

    def fn_of_moving(*args):
        args = iter(args)
        return fn(*(next(args) if m else p for p, m in zip(primals, moving)))

    def pick(xs):
        return tuple(x for x, m in zip(xs, moving) if m)

    return jax.vmap(lambda *t: jax.jvp(fn_of_moving, pick(primals), t))(*pick(directions))


def _assert_trees_close(actual, expected, tolerance):
    actual, expected = jax.tree.leaves(actual), jax.tree.leaves(expected)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a.shape == e.shape and a.dtype == e.dtype
        if np.any(np.asarray(e)):
            assert _relative_error(a, e) <= tolerance
        else:
            assert not np.any(np.asarray(a))


@requires_gpu
@pytest.mark.parametrize("moving", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("fine_shape", FINE_SHAPES)
def test_spread_jvp_matches_pure_jax(fine_shape, moving):
    kernel = _kernel(fine_shape)
    key = triton.make_kernel_key(kernel)
    u, c, _ = _fine_problem(fine_shape, 30, 2, seed=12)
    directions = _directions((u, c), 3, seed=13)
    actual = _jvp_in(
        lambda u, c: triton.spread(u, c, fine_shape, key),
        (u, c),
        moving,
        directions,
    )
    expected = _jvp_in(
        lambda u, c: spread(u, c, fine_shape, kernel), (u, c), moving, directions
    )
    _assert_trees_close(actual, expected, 1e-12)


INTERP_JVP_CASES = [
    (values, positions, moving)
    for values, positions in [(True, False), (True, True), (False, True)]
    for moving in itertools.product((True, False), repeat=2 + positions)
    if any(moving)
]


@requires_gpu
@pytest.mark.parametrize("values, positions, moving", INTERP_JVP_CASES)
@pytest.mark.parametrize("fine_shape", FINE_SHAPES)
def test_interp_jvp_matches_pure_jax(fine_shape, values, positions, moving):
    kernel = _kernel(fine_shape)
    key = triton.make_kernel_key(kernel)
    # Not a multiple of the block size: the last program has masked lanes
    u, weights, g = _fine_problem(fine_shape, 150, 2, seed=14)
    primals = (u, g, weights) if positions else (u, g)
    directions = _directions(primals, 3, seed=15)

    def reference(u, g, weights=None):
        if not positions:
            return interp(u, g, kernel), None
        u_bar, values_out = spread_bwd(u, weights, g, kernel)
        return (values_out if values else None), u_bar

    def kernels(u, g, weights=None):
        return triton.interp(u, g, weights, fine_shape, key, values, positions)

    actual = _jvp_in(kernels, primals, moving, directions)
    expected = _jvp_in(reference, primals, moving, directions)
    _assert_trees_close(actual, expected, 1e-12)


def test_tangent_kernels_specialized_on_symbolic_zeros():
    """A symbolic-zero tangent never reaches a tangent kernel, nor does a primal operand
    that only it would multiply."""
    fine_shape, ndim = FINE_SHAPES[0], 2
    key = triton.make_kernel_key(_kernel(fine_shape))
    u, c, g = _fine_problem(fine_shape, 150, 2, seed=16)

    def tangent_inputs(fn, primals, moving):
        directions = _directions(primals, 1, seed=17)
        (eqn,) = [
            eqn
            for eqn in _gpu_kernel_eqns(lambda: _jvp_in(fn, primals, moving, directions))
            if eqn.params["name"].endswith("_tangent")
        ]
        return len(eqn.invars)

    def spread_fn(u, c):
        return triton.spread(u, c, fine_shape, key)

    def interp_fn(u, g, weights):
        return triton.interp(u, g, weights, fine_shape, key, True, True)

    # Per axis u; tu, c, tc and the output buffer
    assert tangent_inputs(spread_fn, (u, c), (True, True)) == ndim + 4
    assert tangent_inputs(spread_fn, (u, c), (True, False)) == ndim + 3
    assert tangent_inputs(spread_fn, (u, c), (False, True)) == ndim + 2
    # Per axis u; tu, g, weights, tg, tw
    assert tangent_inputs(interp_fn, (u, g, c), (True, True, True)) == ndim + 5
    assert tangent_inputs(interp_fn, (u, g, c), (False, True, False)) == ndim + 2
    assert tangent_inputs(interp_fn, (u, g, c), (False, False, True)) == ndim + 2


@requires_gpu
def test_jvp_and_vmap_over_strengths_compose():
    """With the positions shared, a `jax.vmap` over strengths and grids still folds the
    primal into one launch inside `jax.jvp`, and a `jax.jvp` inside `jax.vmap` matches
    pure JAX."""
    fine_shape = FINE_SHAPES[0]
    kernel = _kernel(fine_shape)
    key = triton.make_kernel_key(kernel)
    u, c, g = _fine_problem(fine_shape, 30, 2, seed=18, batch=(3,))
    u = u[0]
    (tu,) = _directions((u,), 1, seed=19)
    tu = tu[0]
    tc, tg = _directions((c, g), 1, seed=20)
    tc, tg = tc[0], tg[0]

    kernel_spread = partial(triton.spread, fine_shape=fine_shape)

    def spread_fns(spread_fn):
        jvp_of_vmap = jax.jvp(jax.vmap(spread_fn, in_axes=(None, 0)), (u, c), (tu, tc))
        vmap_of_jvp = jax.vmap(
            lambda c, tc: jax.jvp(spread_fn, (u, c), (tu, tc)), in_axes=(0, 0)
        )(c, tc)
        return jvp_of_vmap, vmap_of_jvp

    actual = spread_fns(lambda u, c: kernel_spread(u, c, kernel_key=key))
    expected = spread_fns(lambda u, c: spread(u, c, fine_shape, kernel))
    _assert_trees_close(actual, expected, 1e-12)
    size = int(np.prod(fine_shape))
    primal_calls = [
        [a.shape for a in _out_avals(eqn)]
        for eqn in _gpu_kernel_eqns(
            lambda: jax.jvp(
                jax.vmap(
                    lambda u, c: kernel_spread(u, c, kernel_key=key), in_axes=(None, 0)
                ),
                (u, c),
                (tu, tc),
            )
        )
        if eqn.params["name"] == "nufft_spread"
    ]
    assert primal_calls == [[(6, size)]]

    def interp_fns(interp_fn):
        jvp_of_vmap = jax.jvp(
            jax.vmap(interp_fn, in_axes=(None, 0, 0)), (u, g, c), (tu, tg, tc)
        )
        vmap_of_jvp = jax.vmap(
            lambda g, c, tg, tc: jax.jvp(interp_fn, (u, g, c), (tu, tg, tc))
        )(g, c, tg, tc)
        return jvp_of_vmap, vmap_of_jvp

    def reference(u, g, weights):
        return spread_bwd(u, weights, g, kernel)[::-1]

    def kernels(u, g, weights):
        return triton.interp(u, g, weights, fine_shape, key, True, True)

    _assert_trees_close(interp_fns(kernels), interp_fns(reference), 1e-12)


#
# Dispatch, compiled
#
# At eps 1e-9 and sigma 1.25 in 2D the deconvolution lifts summation-order rounding to
# 2e-12, in the pure-JAX backend against itself too, so float64 runs there at sigma 2
DISPATCH_CASES = [
    ((64, 64), np.float64, 1e-9, 2.0),
    ((64, 64), np.float64, 1e-6, 1.25),
    ((7, 6), np.float64, 1e-9, 2.0),
    ((16, 15, 14), np.float64, 1e-9, 1.25),
    ((64, 64), np.float32, 1e-4, 1.25),
    ((16, 15, 14), np.float32, 1e-4, 1.25),
]
ENABLE_TRITON = {"pure": False, "full": True, "bwd": {"bwd": True}}


def _points(shape, num, seed, dtype, batch=()):
    """Positions over twice the box, so that points wrap, in units of `PIXEL_SIZE`."""
    n = np.array(shape[::-1])
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.uniform(-n, n, (*batch, num, n.size)) * PIXEL_SIZE, dtype)


def _spectrum(shape, seed, dtype, batch=()):
    rng = np.random.default_rng(seed)
    half = (*batch, *shape[:-1], shape[-1] // 2 + 1)
    return jnp.asarray(rng.normal(size=half) + 1j * rng.normal(size=half)).astype(
        jnp.result_type(dtype, 1j)
    )


@partial(jax.jit, static_argnames=("shape", "eps", "sigma", "mode"))
def _nufft1_vjp(positions, strengths, pixel_size, cotangent, shape, eps, sigma, mode):
    def fn(positions, strengths, pixel_size):
        return im.dispatch_nufft1(
            positions,
            strengths,
            shape,
            pixel_size=pixel_size,
            eps=eps,
            upsample_factor=sigma,
            enable_triton=ENABLE_TRITON[mode],
        )

    spectrum, vjp = jax.vjp(fn, positions, strengths, pixel_size)
    return spectrum, vjp(cotangent)


@partial(jax.jit, static_argnames=("shape", "eps", "sigma", "mode"))
def _nufft2_vjp(positions, spectrum, pixel_size, cotangent, shape, eps, sigma, mode):
    def fn(positions, spectrum, pixel_size):
        return im.dispatch_nufft2(
            positions,
            spectrum,
            shape,
            pixel_size=pixel_size,
            eps=eps,
            upsample_factor=sigma,
            enable_triton=ENABLE_TRITON[mode],
        )

    values, vjp = jax.vjp(fn, positions, spectrum, pixel_size)
    return values, vjp(cotangent)


def _assert_matches(actual, expected, positions, dtype):
    """Primal and VJP within 1e-5 (float32) or 1e-12 (float64). The pixel-size
    cotangent sums cancelling per-point terms, so it is measured against their size."""
    tolerance = 1e-5 if dtype == np.float32 else 1e-12
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert a.shape == e.shape and a.dtype == e.dtype
    primal, (d_positions, d_data, d_pixel_size) = actual
    expected_primal, (expected_positions, expected_data, expected_pixel_size) = expected
    assert _relative_error(primal, expected_primal) <= tolerance
    assert _relative_error(d_positions, expected_positions) <= tolerance
    assert _relative_error(d_data, expected_data) <= tolerance
    terms = np.linalg.norm(np.asarray(positions * expected_positions) / PIXEL_SIZE)
    assert abs(d_pixel_size - expected_pixel_size) <= tolerance * terms


@requires_gpu
@pytest.mark.parametrize("batch", [(), (3,)])
@pytest.mark.parametrize("mode", ["full", "bwd"])
@pytest.mark.parametrize("shape, dtype, eps, sigma", DISPATCH_CASES)
def test_triton_nufft1_matches_pure_jax(
    shape, dtype, eps, sigma, mode, batch, spread_method
):
    positions = _points(shape, 300, seed=0, dtype=dtype)
    strengths = jnp.asarray(np.random.default_rng(1).normal(size=(*batch, 300)), dtype)
    pixel_size = jnp.asarray(PIXEL_SIZE, dtype)
    cotangent = _spectrum(shape, seed=2, dtype=dtype, batch=batch)
    args = (positions, strengths, pixel_size, cotangent)
    kwargs = dict(shape=shape, eps=eps, sigma=sigma)
    expected = _nufft1_vjp(*args, **kwargs, mode="pure")
    actual = _nufft1_vjp(*args, **kwargs, mode=mode)
    _assert_matches(actual, expected, positions, dtype)


@requires_gpu
@pytest.mark.parametrize("batch", [(), (3,)])
@pytest.mark.parametrize("mode", ["full", "bwd"])
@pytest.mark.parametrize("shape, dtype, eps, sigma", DISPATCH_CASES)
def test_triton_nufft2_matches_pure_jax(
    shape, dtype, eps, sigma, mode, batch, spread_method
):
    positions = _points(shape, 300, seed=3, dtype=dtype)
    spectrum = _spectrum(shape, seed=4, dtype=dtype, batch=batch)
    pixel_size = jnp.asarray(PIXEL_SIZE, dtype)
    cotangent = jnp.asarray(np.random.default_rng(5).normal(size=(*batch, 300)), dtype)
    args = (positions, spectrum, pixel_size, cotangent)
    kwargs = dict(shape=shape, eps=eps, sigma=sigma)
    expected = _nufft2_vjp(*args, **kwargs, mode="pure")
    actual = _nufft2_vjp(*args, **kwargs, mode=mode)
    _assert_matches(actual, expected, positions, dtype)


@requires_gpu
@pytest.mark.parametrize("shape", [(64, 64), (16, 15, 14)])
def test_vmap_over_point_sets(shape, spread_method):
    """Different point sets with batched strengths, values and VJPs."""
    positions = _points(shape, 200, seed=6, dtype=np.float64, batch=(4,))
    strengths = jnp.asarray(np.random.default_rng(7).normal(size=(4, 2, 200)))
    spectrum = _spectrum(shape, seed=8, dtype=np.float64, batch=(4, 2))
    pixel_size = jnp.asarray(PIXEL_SIZE)
    cotangent1 = _spectrum(shape, seed=9, dtype=np.float64, batch=(4, 2))
    cotangent2 = jnp.asarray(np.random.default_rng(10).normal(size=(4, 2, 200)))
    for vjp_fn, data, cotangent in [
        (_nufft1_vjp, strengths, cotangent1),
        (_nufft2_vjp, spectrum, cotangent2),
    ]:
        results = {
            mode: jax.vmap(
                partial(vjp_fn, shape=shape, eps=1e-9, sigma=2.0, mode=mode),
                in_axes=(0, 0, None, 0),
            )(positions, data, pixel_size, cotangent)
            for mode in ("pure", "full")
        }
        for a, e in zip(*(jax.tree.leaves(r) for r in results.values())):
            assert _relative_error(e, a) <= 1e-12


def _loss(positions, strengths, spectrum, pixel_size, shape, enable_triton):
    kwargs = dict(
        pixel_size=pixel_size,
        eps=1e-9,
        upsample_factor=2.0,
        enable_triton=enable_triton,
    )
    type1 = im.dispatch_nufft1(positions, strengths, shape, **kwargs)
    type2 = im.dispatch_nufft2(positions, spectrum, shape, **kwargs)
    # Linear in `type1`: a single point's `|type1|**2` does not depend on its position
    return jnp.vdot(spectrum, type1).real + jnp.sum(type2**2), (type1, type2)


@requires_gpu
@pytest.mark.parametrize("shape", [(8, 6), (5, 7, 6)])
def test_triton_empty_points(shape, spread_method):
    ndim = len(shape)
    spectrum = _spectrum(shape, seed=11, dtype=np.float64)
    value_and_grad = {
        enable_triton: jax.value_and_grad(
            partial(_loss, shape=shape, enable_triton=enable_triton),
            argnums=(0, 1, 2, 3),
            has_aux=True,
        )
        for enable_triton in (False, True)
    }

    empty = (jnp.zeros((0, ndim)), jnp.zeros(0), spectrum, jnp.asarray(PIXEL_SIZE))
    assert _gpu_kernel_calls(value_and_grad[True], *empty) == []
    (value, (type1, type2)), grads = value_and_grad[True](*empty)
    assert type1.shape == (*shape[:-1], shape[-1] // 2 + 1) and type2.shape == (0,)
    assert value == 0 and np.all(np.asarray(type1) == 0)
    assert [g.shape for g in grads] == [(0, ndim), (0,), spectrum.shape, ()]
    assert all(np.all(np.asarray(g) == 0) for g in grads)

    def hvp(*args):
        grad = lambda *p: value_and_grad[True](*p)[1]
        return jax.jvp(grad, args, args)

    assert _gpu_kernel_calls(hvp, *empty) == []
    for g in jax.tree.leaves(hvp(*empty)):
        assert not np.any(np.asarray(g))

    one = (jnp.asarray([[0.3, -1.2, 0.7][:ndim]]), jnp.asarray([2.5]), *empty[2:])
    (actual, _), actual_grads = value_and_grad[True](*one)
    (expected, _), expected_grads = value_and_grad[False](*one)
    assert _relative_error(actual, expected) <= 1e-12
    for a, e in zip(actual_grads, expected_grads):
        assert _relative_error(a, e) <= 1e-12

    # Under a vmap over strengths and spectra, the positions shared
    batched = (empty[0], jnp.zeros((3, 0)), jnp.stack([spectrum] * 3), empty[3])
    vmapped = {
        enable_triton: jax.vmap(fn, in_axes=(None, 0, 0, None))
        for enable_triton, fn in value_and_grad.items()
    }
    assert _gpu_kernel_calls(vmapped[True], *batched) == []
    actual, expected = (jax.tree.leaves(vmapped[k](*batched)) for k in (True, False))
    for a, e in zip(actual, expected):
        assert a.shape == e.shape and np.array_equal(a, e)


@requires_gpu
def test_auto_ignores_backend(monkeypatch):
    picks = []

    def make_pswf_kernel(eps, upsample_factor, ndim, dtype):
        kernel = make_pswf_kernel_unpatched(eps, upsample_factor, ndim, dtype)
        picks.append((upsample_factor, kernel.width))
        return kernel

    make_pswf_kernel_unpatched = nufft_api.make_pswf_kernel
    monkeypatch.setattr(nufft_api, "make_pswf_kernel", make_pswf_kernel)
    shape, num = (16, 15), 10
    positions = _points(shape, num, seed=43, dtype=np.float32)
    for enable_triton in (False, True, {"fwd": True, "bwd": False}):
        im.dispatch_nufft1(
            positions,
            jnp.ones(num, np.float32),
            shape,
            pixel_size=PIXEL_SIZE,
            eps=1e-4,
            enable_triton=enable_triton,
        )
    assert len(picks) == 3 and len(set(picks)) == 1


#
# Forward-over-reverse, compiled
#
HVP_CASES = [
    ((64, 64), np.float64, 1e-9, 2.0),
    ((16, 15, 14), np.float64, 1e-9, 1.25),
    ((64, 64), np.float32, 1e-4, 1.25),
    ((16, 15, 14), np.float32, 1e-4, 1.25),
]
# One HVP: per `custom_vjp`, each primal kernel and its tangent kernel
HVP_KERNELS = {
    1: ["nufft_interp", "nufft_interp_tangent", "nufft_spread", "nufft_spread_tangent"],
    2: ["nufft_interp"] * 2
    + ["nufft_interp_tangent"] * 2
    + ["nufft_spread", "nufft_spread_tangent"],
}


def _hvp_problem(transform, shape, dtype, seed, batch=()):
    """Positions, strengths (type 1) or spectrum (type 2), and pixel size; and the
    target of `_hvp_loss`."""
    positions = _points(shape, 300, seed=seed, dtype=dtype)
    rng = np.random.default_rng(seed + 1)
    strengths = jnp.asarray(rng.normal(size=(*batch, 300)), dtype)
    spectrum = _spectrum(shape, seed=seed + 2, dtype=dtype, batch=batch)
    data, target = (strengths, spectrum) if transform == 1 else (spectrum, strengths)
    return (positions, data, jnp.asarray(PIXEL_SIZE, dtype)), target


def _hvp_directions(primals, seed, n_directions=None):
    rng = np.random.default_rng(seed)
    lead = () if n_directions is None else (n_directions,)

    def draw(p):
        t = rng.normal(size=(*lead, *p.shape))
        if jnp.iscomplexobj(p):
            t = t + 1j * rng.normal(size=t.shape)
        return jnp.asarray(t).astype(p.dtype)

    return tuple(draw(p) for p in primals)


def _hvp_loss(transform, shape, eps, sigma, target, enable_triton):
    dispatch = im.dispatch_nufft1 if transform == 1 else im.dispatch_nufft2

    def loss(positions, data, pixel_size):
        out = dispatch(
            positions,
            data,
            shape,
            pixel_size=pixel_size,
            eps=eps,
            upsample_factor=sigma,
            enable_triton=enable_triton,
        )
        return jnp.vdot(out - target, out - target).real

    return loss


@partial(jax.jit, static_argnames=("transform", "shape", "eps", "sigma", "enable_triton"))
def _hvp(primals, directions, target, transform, shape, eps, sigma, enable_triton):
    loss = _hvp_loss(transform, shape, eps, sigma, target, enable_triton)
    return jax.jvp(jax.grad(loss, argnums=(0, 1, 2)), primals, directions)


@requires_gpu
@pytest.mark.parametrize("batch", [(), (2,)])
@pytest.mark.parametrize("transform", [1, 2])
@pytest.mark.parametrize("shape, dtype, eps, sigma", HVP_CASES)
def test_triton_hvp_matches_pure_jax(
    shape, dtype, eps, sigma, transform, batch, spread_method
):
    primals, target = _hvp_problem(transform, shape, dtype, seed=30, batch=batch)
    directions = _hvp_directions(primals, seed=31)
    kwargs = dict(transform=transform, shape=shape, eps=eps, sigma=sigma)
    expected = _hvp(primals, directions, target, **kwargs, enable_triton=False)
    actual = _hvp(primals, directions, target, **kwargs, enable_triton=True)
    tolerance = 1e-4 if dtype == np.float32 else 1e-10
    (grads, hvps), (expected_grads, expected_hvps) = actual, expected
    _assert_trees_close(
        (grads[:2], hvps[:2]), (expected_grads[:2], expected_hvps[:2]), tolerance
    )
    # The pixel-size entries sum cancelling per-point terms (`u` is linear in
    # `positions / pixel_size`), so they are measured against those terms' size
    (positions, _, pixel_size), (t_positions, _, t_pixel_size) = primals, directions
    norm = lambda x: np.linalg.norm(np.asarray(x))
    grad_terms = norm(positions * expected_grads[0]) / pixel_size
    hvp_terms = (
        norm(t_positions * expected_grads[0]) + norm(positions * expected_hvps[0])
    ) / pixel_size + abs(t_pixel_size) * grad_terms / pixel_size
    assert abs(grads[2] - expected_grads[2]) <= tolerance * grad_terms
    assert abs(hvps[2] - expected_hvps[2]) <= tolerance * hvp_terms


@requires_gpu
@pytest.mark.parametrize("transform", [1, 2])
@pytest.mark.parametrize("argnum", [0, 1, 2])
def test_triton_hvp_in_one_argument(transform, argnum):
    """The other arguments are constants: their tangents reach the rules as symbolic
    zeros."""
    shape, dtype, eps, sigma = HVP_CASES[0]
    primals, target = _hvp_problem(transform, shape, dtype, seed=32)
    (direction,) = _hvp_directions(primals[argnum : argnum + 1], seed=33)

    def hvp(enable_triton):
        loss = _hvp_loss(transform, shape, eps, sigma, target, enable_triton)

        def loss_in_one(x):
            return loss(*primals[:argnum], x, *primals[argnum + 1 :])

        return jax.jit(jax.jvp, static_argnums=0)(
            jax.grad(loss_in_one), (primals[argnum],), (direction,)
        )

    _assert_trees_close(hvp(True), hvp(False), 1e-10)


@requires_gpu
@pytest.mark.parametrize("transform", [1, 2])
def test_triton_linearize_value_and_grad(transform):
    """`jax.linearize` keeps the primal: its tangent map runs the tangent kernels only."""
    shape, dtype, eps, sigma = HVP_CASES[0]
    primals, target = _hvp_problem(transform, shape, dtype, seed=34)
    directions = _hvp_directions(primals, seed=35)
    results = {}
    for enable_triton in (False, True):
        loss = _hvp_loss(transform, shape, eps, sigma, target, enable_triton)
        value_and_grad = jax.value_and_grad(loss, argnums=(0, 1, 2))
        out, tangent_map = jax.linearize(value_and_grad, *primals)
        results[enable_triton] = (out, tangent_map(*directions))
    names = _gpu_kernel_names(tangent_map, *directions)
    assert names == [n for n in HVP_KERNELS[transform] if n.endswith("_tangent")]
    _assert_trees_close(results[True], results[False], 1e-10)


@requires_gpu
@pytest.mark.parametrize("transform", [1, 2])
def test_triton_vmap_hvp_one_launch(transform):
    """Five HVPs at one point: each tangent kernel launches once with all five
    directions, on one grid axis."""
    shape, dtype, eps, sigma = HVP_CASES[0]
    primals, target = _hvp_problem(transform, shape, dtype, seed=36)
    directions = _hvp_directions(primals, seed=37, n_directions=5)

    def hvp(enable_triton):
        loss = _hvp_loss(transform, shape, eps, sigma, target, enable_triton)
        grad = jax.grad(loss, argnums=(0, 1, 2))
        return lambda v: jax.jvp(grad, primals, v)[1]

    def tangent_sizes(fn, *args):
        return sorted(
            (eqn.params["name"], sum(math.prod(a.shape) for a in _out_avals(eqn)))
            for eqn in _gpu_kernel_eqns(fn, *args)
            if eqn.params["name"].endswith("_tangent")
        )

    eqns = _gpu_kernel_eqns(jax.vmap(hvp(True)), directions)
    assert sorted(eqn.params["name"] for eqn in eqns) == HVP_KERNELS[transform]
    assert all(len(eqn.params["grid"]) == 1 for eqn in eqns)
    one = jax.tree.map(lambda t: t[0], directions)
    assert tangent_sizes(jax.vmap(hvp(True)), directions) == [
        (name, 5 * size) for name, size in tangent_sizes(hvp(True), one)
    ]
    actual = jax.jit(jax.vmap(hvp(True)))(directions)
    expected = jax.jit(jax.vmap(hvp(False)))(directions)
    _assert_trees_close(actual, expected, 1e-10)


@requires_gpu
@pytest.mark.parametrize("transform", [1, 2])
@pytest.mark.parametrize("n_directions, n_chunks", [(None, 1), (12, 1), (13, 2)])
def test_triton_hvp_launch_count(transform, n_directions, n_chunks):
    """One HVP launches each primal kernel and its tangent kernel once; a batch of
    directions beyond `MAX_JVP_DIRECTIONS` splits into chunks. Values as pure JAX."""
    assert _internal.MAX_JVP_DIRECTIONS == 12
    shape, dtype, eps, sigma = HVP_CASES[0]
    primals, target = _hvp_problem(transform, shape, dtype, seed=38)
    directions = _hvp_directions(primals, seed=39, n_directions=n_directions)

    def hvp(enable_triton):
        loss = _hvp_loss(transform, shape, eps, sigma, target, enable_triton)
        grad = jax.grad(loss, argnums=(0, 1, 2))
        one = lambda v: jax.jvp(grad, primals, v)[1]
        return one if n_directions is None else jax.vmap(one)

    names = _gpu_kernel_names(hvp(True), directions)
    expected = [
        name
        for name in HVP_KERNELS[transform]
        for _ in range(n_chunks if name.endswith("_tangent") else 1)
    ]
    assert names == sorted(expected)
    _assert_trees_close(
        jax.jit(hvp(True))(directions), jax.jit(hvp(False))(directions), 1e-10
    )


@requires_gpu
@pytest.mark.parametrize("transform", [1, 2])
def test_triton_hvp_under_vmap(transform):
    """HVPs under a `jax.vmap` over point sets, and over data with the positions
    shared."""
    shape, dtype, eps, sigma = HVP_CASES[0]
    primals, target = _hvp_problem(transform, shape, dtype, seed=40, batch=(3,))
    positions = _points(shape, 300, seed=41, dtype=dtype, batch=(3,))
    directions = _hvp_directions((positions, *primals[1:]), seed=42)

    def hvps(enable_triton):
        loss = _hvp_loss(transform, shape, eps, sigma, target[0], enable_triton)
        grad = jax.grad(loss, argnums=(0, 1, 2))
        hvp = lambda p, v: jax.jvp(grad, p, v)
        point_sets = jax.vmap(hvp, in_axes=((0, 0, None), (0, 0, None)))(
            (positions, *primals[1:]), directions
        )
        shared = jax.vmap(hvp, in_axes=((None, 0, None), (None, 0, None)))(
            primals, (directions[0][0], *directions[1:])
        )
        return point_sets, shared

    _assert_trees_close(jax.jit(hvps, static_argnums=0)(True), hvps(False), 1e-10)


#
# Under `shard_map`
#
@pytest.mark.parametrize("transform", [1, 2])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    "enable_triton",
    [
        False,
        pytest.param({"bwd": True}, marks=requires_gpu),
        pytest.param(True, marks=requires_gpu),
    ],
)
def test_gradients_under_shard_map_match_unsharded(
    transform, ndim, enable_triton, spread_method
):
    """A batch of point sets split over every device, type 1's strengths or type 2's
    grid shared, with `check_vma=True`: the shared inputs' cotangents are summed over
    the devices, as JAX's own transpose of a shared input does."""
    n_devices = jax.device_count()
    mesh = jax.make_mesh((n_devices,), ("d",))
    rng = np.random.default_rng(0)
    shape = (16, 12) if ndim == 2 else (12, 10, 8)
    m = 60
    positions = jnp.asarray(rng.uniform(-5, 5, (2 * n_devices, m, ndim)))
    strengths = jnp.asarray(rng.normal(size=m))
    spectrum = jnp.fft.rfftn(jnp.asarray(rng.normal(size=shape)))
    kwargs = dict(eps=1e-8, enable_triton=enable_triton)

    def loss(shared, positions):
        def one(p):
            if transform == 1:
                return jnp.sum(
                    jnp.abs(im.dispatch_nufft1(p, shared, shape, **kwargs)) ** 2
                )
            return jnp.sum(im.dispatch_nufft2(p, shared, shape, **kwargs) ** 2)

        return jnp.sum(jax.vmap(one)(positions))

    def sharded_loss(shared, positions):
        local = jax.shard_map(
            lambda s, p: jax.lax.psum(loss(s, p), "d"),
            mesh=mesh,
            in_specs=(P(), P("d")),
            out_specs=P(),
            check_vma=True,
        )
        return local(shared, positions)

    shared = strengths if transform == 1 else spectrum
    expected = jax.jit(jax.grad(loss, argnums=(0, 1)))(shared, positions)
    shared_on_mesh = jax.device_put(shared, NamedSharding(mesh, P()))
    positions_on_mesh = jax.device_put(positions, NamedSharding(mesh, P("d")))
    actual = jax.jit(jax.grad(sharded_loss, argnums=(0, 1)))(
        shared_on_mesh, positions_on_mesh
    )
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert _relative_error(a, e) <= 1e-10


#
# Spreading by subproblems (`CRYOJAX_SCATTER_METHOD` "tiled-per-point" or
# "tiled-per-cell"); the dispatch, HVP and `shard_map` tests above also run with it
#
SUBPROB_CASES = [
    ((40, 36), np.float64, 1e-9),
    ((40, 36), np.float32, 1e-4),
    ((9, 7), np.float64, 1e-6),
    ((18, 16, 20), np.float64, 1e-9),
    ((18, 16, 20), np.float32, 1e-6),
    ((5, 6, 7), np.float64, 1e-3),
]


def _spread_problem(fine_shape, dtype, eps, clustered, batch=(), num=5000, seed=0):
    """Points over twice the grid, or clustered into a few bins (subproblems split);
    three grids."""
    rng = np.random.default_rng(seed)
    n = np.array(fine_shape[::-1])
    size = (*batch, num, n.size)
    u = rng.normal(n / 3, 1.5, size) if clustered else rng.uniform(-n / 2, 1.5 * n, size)
    c = rng.normal(size=(*batch, 3, num))
    kernel = make_pswf_kernel(eps, 2.0, len(fine_shape), dtype)
    return (
        jnp.asarray(u, dtype),
        jnp.asarray(c, dtype),
        triton.make_kernel_key(kernel),
    )


def _nupts_driven_and(method, monkeypatch, fn, *args):
    """`fn(*args)` spread nupts-driven, then by `method`."""
    out = []
    for each in ("per-point", method):
        _use_spread_method(monkeypatch, each)
        out.append(fn(*args))
    return out


@requires_gpu
@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("fine_shape, dtype, eps", SUBPROB_CASES)
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_spread_matches_nupts_driven(
    monkeypatch, method, fine_shape, dtype, eps, clustered
):
    u, c, key = _spread_problem(fine_shape, dtype, eps, clustered)
    expected, actual = _nupts_driven_and(
        method, monkeypatch, triton._spread, u, c, fine_shape, key
    )
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert _relative_error(actual, expected) <= (1e-5 if dtype == np.float32 else 1e-12)


@requires_gpu
@pytest.mark.parametrize("in_axes", [(0, 0), (0, None), (None, 0), "nested"])
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_spread_under_vmap(monkeypatch, method, in_axes):
    fine_shape = (18, 16, 20)
    batch = (2, 3) if in_axes == "nested" else (3,)
    u, c, key = _spread_problem(fine_shape, np.float64, 1e-6, False, batch, num=700)
    fn = partial(triton._spread, fine_shape=fine_shape, kernel_key=key)
    if in_axes == "nested":
        fn = jax.vmap(jax.vmap(fn))
    else:
        u, c = (x if axis == 0 else x[0] for x, axis in zip((u, c), in_axes))
        fn = jax.vmap(fn, in_axes=in_axes)
    expected, actual = _nupts_driven_and(method, monkeypatch, fn, u, c)
    assert _relative_error(actual, expected) <= 1e-12


@requires_gpu
@pytest.mark.parametrize(
    "grids, batched, tiled",
    [(1, None, False), (3, None, True), (1, "u", False), (1, "c", True)],
)
def test_auto_counts_grids_and_vmapped_point_sets(monkeypatch, grids, batched, tiled):
    """Under "auto", points whose footprints cover the grid twice spread per point, and
    so do three vmapped sets of them (each has its own grid); on three grids, or three
    vmapped sets of their strengths, by subproblems (the small-work clause off)."""
    _use_spread_method(monkeypatch, "auto")
    monkeypatch.setattr(_triton, "_SMALL_CELLS_PER_SM", 0)
    fine_shape = (40, 36)
    width = triton.make_kernel_key(make_pswf_kernel(1e-4, 2.0, 2, np.float32))[0]
    num = 2 * math.prod(fine_shape) // width**2
    batch = () if batched is None else (3,)
    u, c, key = _spread_problem(fine_shape, np.float32, 1e-4, False, batch, num=num)
    c = c[..., :grids, :]
    fn = partial(triton.spread, fine_shape=fine_shape, kernel_key=key)
    if batched == "u":
        fn = jax.vmap(fn)
    elif batched == "c":
        u = u[0]
        fn = jax.vmap(fn, in_axes=(None, 0))
    names = {eqn.params["name"] for eqn in _gpu_kernel_eqns(fn, u, c)}
    assert ("nufft_spread_subproblem_driven" in names) == tiled
    assert ("nufft_spread" in names) == (not tiled)


@requires_gpu
@pytest.mark.parametrize("batched", [False, True])
def test_auto_counts_vmapped_point_sets_in_small_work(monkeypatch, batched):
    """Under "auto", points of 90 000 cells (one multiprocessor) spread per point;
    three vmapped sets of them by subproblems."""
    _use_spread_method(monkeypatch, "auto")
    monkeypatch.setattr(_triton, "multiprocessor_count", lambda: 1)
    fine_shape = (40, 36)
    width = triton.make_kernel_key(make_pswf_kernel(1e-4, 2.0, 2, np.float32))[0]
    batch = (3,) if batched else ()
    u, c, key = _spread_problem(
        fine_shape, np.float32, 1e-4, False, batch, num=90_000 // width**2
    )
    c = c[..., :1, :]
    fn = partial(triton.spread, fine_shape=fine_shape, kernel_key=key)
    if batched:
        fn = jax.vmap(fn)
    names = {eqn.params["name"] for eqn in _gpu_kernel_eqns(fn, u, c)}
    assert ("nufft_spread_subproblem_driven" in names) == batched
    assert ("nufft_spread" in names) == (not batched)


@requires_gpu
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_spread_keeps_the_input_order_in_a_bin(monkeypatch, method):
    """NUFFT points visit a bin's points as given: hashing them slows the spread."""
    _use_spread_method(monkeypatch, method)
    fine_shape = (40, 36)
    u, c, key = _spread_problem(fine_shape, np.float32, 1e-4, False)
    plans, bin_points = [], _triton._bin_points
    monkeypatch.setattr(
        _triton, "_bin_points", lambda f, p: plans.append(p) or bin_points(f, p)
    )
    jax.make_jaxpr(lambda: triton._spread(u, c, fine_shape, key))()
    assert [plan[3] for plan in plans[0]] == [False]


@requires_gpu
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_spread_under_empty_vmap(monkeypatch, method):
    _use_spread_method(monkeypatch, method)
    fine_shape = (18, 16, 20)
    u, c, key = _spread_problem(fine_shape, np.float64, 1e-6, False, (0,), num=700)
    fn = partial(triton._spread, fine_shape=fine_shape, kernel_key=key)
    assert jax.vmap(fn)(u, c).shape == (0, c.shape[1], *fine_shape)


def _tangent_problem(fine_shape, dtype, eps, clustered, batch=(), num=5000, seed=0):
    """`_spread_problem` with two directions of `tu` and `tc`."""
    u, c, key = _spread_problem(fine_shape, dtype, eps, clustered, batch, num, seed)
    rng = np.random.default_rng(seed + 1)
    tu = jnp.asarray(rng.normal(size=(*batch, 2, *u.shape[len(batch) :])), dtype)
    tc = jnp.asarray(rng.normal(size=(*batch, 2, *c.shape[len(batch) :])), dtype)
    return u, c, tu, tc, key


def _tangent(u, c, tu, tc, fine_shape, kernel_key):
    nonzero = (tu is not None, tc is not None)
    tangents = tuple(t for t in (tu, tc) if t is not None)
    return triton._spread_tangent(u, c, tangents, nonzero, fine_shape, kernel_key)


@requires_gpu
@pytest.mark.parametrize(
    "nonzero, clustered",
    [
        ((True, True), False),
        ((True, True), True),
        ((True, False), False),
        ((False, True), False),
    ],
)
@pytest.mark.parametrize("fine_shape, dtype, eps", SUBPROB_CASES)
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_spread_tangent_matches_nupts_driven(
    monkeypatch, method, fine_shape, dtype, eps, nonzero, clustered
):
    u, c, tu, tc, key = _tangent_problem(fine_shape, dtype, eps, clustered)
    tu, tc = (t if n else None for t, n in zip((tu, tc), nonzero))
    expected, actual = _nupts_driven_and(
        method, monkeypatch, _tangent, u, c, tu, tc, fine_shape, key
    )
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert _relative_error(actual, expected) <= (1e-5 if dtype == np.float32 else 1e-12)


@requires_gpu
@pytest.mark.parametrize("batched", ["all", "strengths", "nested"])
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_spread_tangent_under_vmap(monkeypatch, method, batched):
    fine_shape = (18, 16, 20)
    batch = (2, 3) if batched == "nested" else (3,)
    u, c, tu, tc, key = _tangent_problem(
        fine_shape, np.float64, 1e-6, False, batch, num=700
    )
    fn = partial(_tangent, fine_shape=fine_shape, kernel_key=key)
    if batched == "nested":
        fn = jax.vmap(jax.vmap(fn))
    elif batched == "all":
        fn = jax.vmap(fn)
    else:
        u, tu = u[0], tu[0]
        fn = jax.vmap(fn, in_axes=(None, 0, None, 0))
    expected, actual = _nupts_driven_and(method, monkeypatch, fn, u, c, tu, tc)
    assert _relative_error(actual, expected) <= 1e-12


@requires_gpu
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_hvp_runs_no_nupts_driven_spread(monkeypatch, method):
    """By subproblems, a type-1 HVP spreads, primal and tangent, only so."""
    _use_spread_method(monkeypatch, method)
    shape = (16, 15)
    positions = jnp.asarray(_points(shape, 50, seed=44, dtype=np.float64))
    strengths = jnp.asarray(np.random.default_rng(45).normal(size=50))

    def loss(positions, strengths):
        spectrum = im.dispatch_nufft1(
            positions, strengths, shape, pixel_size=PIXEL_SIZE, enable_triton=True
        )
        return jnp.sum(jnp.abs(spectrum) ** 2)

    def hvp():
        primals = (positions, strengths)
        return jax.jvp(jax.grad(loss, argnums=(0, 1)), primals, primals)

    names = set(_gpu_kernel_names(hvp))
    suffix = FINUFFT_METHODS[method].replace("-", "_")
    assert {f"nufft_spread_{suffix}", f"nufft_spread_tangent_{suffix}"} <= names
    assert not names & {"nufft_spread", "nufft_spread_tangent"}


@requires_gpu
@pytest.mark.parametrize(
    "shape, dtype, eps, sigma",
    [
        ((64, 64), np.float64, 1e-6, 2.0),
        ((64, 64), np.float64, 1e-9, 1.4713),
        ((16, 15, 14), np.float64, 1e-9, 2.0),
        ((64, 64), np.float32, 1e-4, 1.25),
        ((16, 15, 14), np.float32, 1e-4, 2.0),
    ],
)
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_nufft_is_finufft_approximation(
    monkeypatch, method, shape, dtype, eps, sigma
):
    """As `test_nufft.py`'s agreement with finufft 2.5.1: within `RATIO` of finufft's
    own error (float64), or within twice finufft's single-precision error (float32)."""
    pytest.importorskip("finufft")
    from .test_nufft import (
        RATIO,
        _finufft_half_grid,
        _finufft_values,
        _points as _box_points,
        _random_spectrum,
        _without_nyquist,
    )

    _use_spread_method(monkeypatch, method)
    positions = _box_points(shape, 300, seed=0).astype(dtype)
    strengths = np.random.default_rng(1).normal(size=300).astype(dtype)
    spectrum = _without_nyquist(_random_spectrum(shape, seed=2), shape)
    spectrum = spectrum.astype(np.result_type(dtype, 1j))
    exact, known = _finufft_half_grid(positions, strengths, shape)
    exact_values = _finufft_values(positions, spectrum, shape)
    finufft_kwargs = dict(eps=eps, upsampfac=sigma, dtype=dtype)
    approx, _ = _finufft_half_grid(positions, strengths, shape, **finufft_kwargs)
    approx_values = _finufft_values(positions, spectrum, shape, **finufft_kwargs)
    kwargs = dict(
        pixel_size=PIXEL_SIZE, eps=eps, upsample_factor=sigma, enable_triton=True
    )
    native = im.dispatch_nufft1(
        jnp.asarray(positions), jnp.asarray(strengths), shape, **kwargs
    )
    # Type 2 spreads only in its backward pass: its spectrum's cotangent
    native_values, vjp = jax.vjp(
        lambda s: im.dispatch_nufft2(jnp.asarray(positions), s, shape, **kwargs),
        jnp.asarray(spectrum),
    )
    native, exact, approx = np.asarray(native)[known], exact[known], approx[known]
    if dtype == np.float64:
        assert _relative_error(native, approx) <= RATIO * _relative_error(approx, exact)
        assert _relative_error(native_values, approx_values) <= RATIO * _relative_error(
            approx_values, exact_values
        )
    else:
        assert _relative_error(native, exact) <= 2 * _relative_error(approx, exact)
        assert _relative_error(native_values, exact_values) <= 2 * _relative_error(
            approx_values, exact_values
        )
    (spectrum_bar,) = vjp(jnp.asarray(native_values))
    _use_spread_method(monkeypatch, "per-point")
    (expected_bar,) = jax.vjp(
        lambda s: im.dispatch_nufft2(jnp.asarray(positions), s, shape, **kwargs),
        jnp.asarray(spectrum),
    )[1](jnp.asarray(native_values))
    tolerance = 1e-5 if dtype == np.float32 else 1e-12
    assert _relative_error(spectrum_bar, expected_bar) <= tolerance


@requires_gpu
@pytest.mark.parametrize("transform", [1, 2])
@pytest.mark.parametrize("shape", [(64, 64), (16, 15, 14)])
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_derivatives_match_jax_finufft(monkeypatch, method, shape, transform):
    """Value, gradients and an HVP against jax-finufft's own derivative rules, in
    float64 at eps 1e-12."""
    pytest.importorskip("jax_finufft")
    _use_spread_method(monkeypatch, method)
    positions = jnp.asarray(_points(shape, 300, seed=40, dtype=np.float64))
    if transform == 1:
        data = jnp.asarray(np.random.default_rng(41).normal(size=300))
        target = _spectrum(shape, seed=42, dtype=np.float64)
    else:
        data = _spectrum(shape, seed=41, dtype=np.float64)
        target = jnp.asarray(np.random.default_rng(42).normal(size=300))
    directions = (
        jnp.asarray(np.random.default_rng(43).normal(size=positions.shape)),
        jnp.ones_like(data),
    )
    kwargs = dict(
        pixel_size=PIXEL_SIZE, eps=1e-12, upsample_factor=2.0, enable_triton=True
    )

    def loss(positions, data):
        nufft = im.dispatch_nufft1 if transform == 1 else im.dispatch_nufft2
        return jnp.sum(jnp.abs(nufft(positions, data, shape, **kwargs) - target) ** 2)

    def run():
        value, grads = jax.value_and_grad(loss, argnums=(0, 1))(positions, data)
        _, hvps = jax.jvp(jax.grad(loss, argnums=(0, 1)), (positions, data), directions)
        return value, *grads, *hvps

    native = run()
    monkeypatch.setattr(nufft_api, "CRYOJAX_FINUFFT_BACKEND", "jax-finufft")
    for expected, actual in zip(run(), native):
        assert _relative_error(actual, expected) <= 1e-9


@requires_gpu
@pytest.mark.parametrize("transform", [1, 2])
def test_jax_finufft_spreads_by_each_method(monkeypatch, transform):
    """With jax-finufft, a spread method reaches only the passes that spread (cuFINUFFT
    interpolates by methods 1 and 2 alone): value, gradients and an HVP as unset."""
    pytest.importorskip("jax_finufft")
    monkeypatch.setattr(nufft_api, "CRYOJAX_FINUFFT_BACKEND", "jax-finufft")
    shape = (64, 64)
    positions = jnp.asarray(_points(shape, 300, seed=40, dtype=np.float64))
    if transform == 1:
        data = jnp.asarray(np.random.default_rng(41).normal(size=300))
    else:
        data = _spectrum(shape, seed=41, dtype=np.float64)
    nufft = im.dispatch_nufft1 if transform == 1 else im.dispatch_nufft2

    def loss(positions, data):
        out = nufft(positions, data, shape, pixel_size=PIXEL_SIZE, eps=1e-12)
        return jnp.sum(jnp.abs(out) ** 2)

    def run():
        value, grads = jax.value_and_grad(loss, argnums=(0, 1))(positions, data)
        directions = (positions, data)
        _, hvps = jax.jvp(jax.grad(loss, argnums=(0, 1)), (positions, data), directions)
        return value, *grads, *hvps

    expected = run()
    for method in ("per-point", *TILED_METHODS):
        monkeypatch.setattr(nufft_api, "CRYOJAX_SCATTER_METHOD", method)
        for e, a in zip(expected, run()):
            assert _relative_error(a, e) <= 1e-10
