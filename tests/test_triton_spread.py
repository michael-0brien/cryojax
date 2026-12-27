"""Tests for the GPU kernel backend of `cryojax.ndimage.spread_gaussians_2d/3d`.

The kernels compile with Triton (jax-triton has no interpret mode), so numerical
checks run only on a CUDA GPU.

Gradient checks compare directly against the pure-JAX reference (itself
already validated by `test_ndimage.py`'s own `check_grads` checks) rather
than using `check_grads` here too: `check_grads`' finite differences are a
weaker, higher-tolerance proxy for exactly this comparison, and add real
wall-clock cost for no stronger a guarantee. Direct comparison is both
tighter (exact-vs-exact) and cheaper.

The `jax.jit`-wrapped functions below are deliberately defined once at module
level, not inside each test: defining `@jax.jit` fresh inside a test function
creates a new function object (and forces a fresh trace/compile) on every
parametrized call, even when the underlying kernel is identical -- the same
"fresh closure defeats caching" trap as the (separately fixed) kernel
factories in `triton.py`. Module-level jitted functions let JAX's own
compilation cache actually do its job across the `scalar_variance` /
`enable_triton` parametrizations that share a compiled kernel.
"""

import types
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cryojax.ndimage import _triton, spread_gaussians_2d, spread_gaussians_3d
from cryojax.ndimage._internal import resolve_enable_triton
from cryojax.ndimage._spreading import spread_gaussians_by_widths, triton
from cryojax.ndimage._triton import FINUFFT_METHODS
from jax.sharding import NamedSharding, PartitionSpec as P


# `CRYOJAX_SCATTER_METHOD`'s names for the subproblem methods
TILED_METHODS = ("tiled-per-point", "tiled-per-cell")

requires_gpu = pytest.mark.skipif(
    jax.default_backend() != "gpu",
    reason="the GPU kernels require a CUDA GPU",
)


@pytest.fixture
def points_2d():
    # Deliberately larger than the kernel's internal block size, and
    # crossing a block boundary with a ragged trailing block, to exercise
    # the padding-lane masking as well as heavy overlap between points'
    # kernel footprints.
    key = jax.random.PRNGKey(0)
    m = 150
    ny, nx = 48, 40
    pixel_size = jnp.asarray(1.3)
    x = jax.random.uniform(key, (m,), minval=-15, maxval=15) * pixel_size
    y = (
        jax.random.uniform(jax.random.fold_in(key, 1), (m,), minval=-15, maxval=15)
        * pixel_size
    )
    amplitude = jax.random.normal(jax.random.fold_in(key, 2), (m,)) * 2 + 3
    variance = jnp.abs(jax.random.normal(jax.random.fold_in(key, 3), (m,))) * 0.3 + 0.4
    return x, y, amplitude, variance, pixel_size, (ny, nx)


@pytest.fixture
def points_3d():
    key = jax.random.PRNGKey(1)
    m = 150
    nz, ny, nx = 24, 28, 32
    voxel_size = jnp.asarray(1.1)
    x = jax.random.uniform(key, (m,), minval=-12, maxval=12) * voxel_size
    y = (
        jax.random.uniform(jax.random.fold_in(key, 1), (m,), minval=-12, maxval=12)
        * voxel_size
    )
    z = (
        jax.random.uniform(jax.random.fold_in(key, 2), (m,), minval=-12, maxval=12)
        * voxel_size
    )
    amplitude = jax.random.normal(jax.random.fold_in(key, 3), (m,)) * 2 + 3
    variance = jnp.abs(jax.random.normal(jax.random.fold_in(key, 4), (m,))) * 0.3 + 0.4
    return x, y, z, amplitude, variance, voxel_size, (nz, ny, nx)


def _use_spread_method(monkeypatch, method, gather=None):
    """Set the scatter's method, and the gather's (per point with a per-point
    scatter, else "auto", unless given), retracing compiled functions."""
    if gather is None:
        gather = "per-point" if method == "per-point" else "auto"
    monkeypatch.setattr(triton, "CRYOJAX_SCATTER_METHOD", method)
    monkeypatch.setattr(triton, "CRYOJAX_GATHER_METHOD", gather)
    jax.clear_caches()


@pytest.fixture(autouse=True)
def _nupts_driven_by_default(monkeypatch):
    """Tests scatter and gather nupts-driven unless they choose a method."""
    monkeypatch.setattr(triton, "CRYOJAX_SCATTER_METHOD", "per-point")
    monkeypatch.setattr(triton, "CRYOJAX_GATHER_METHOD", "per-point")


@pytest.fixture(
    params=[
        "per-point",
        *(pytest.param(m, marks=requires_gpu) for m in TILED_METHODS),
    ]
)
def spread_method(request, monkeypatch):
    """The tests run with each spreading method; under the subproblem methods their
    few points also gather by footprint."""
    _use_spread_method(monkeypatch, request.param)
    yield request.param
    jax.clear_caches()


# ── Module-level jitted wrappers (see module docstring for why) ─────────────


def _make_jit_spread_2d(enable_triton):
    def raw(x, y, amplitude, variance, pixel_size, shape, n_spread, use_erf):
        return spread_gaussians_2d(
            x,
            y,
            amplitude,
            variance,
            shape,
            pixel_size=pixel_size,
            n_spread=n_spread,
            use_erf=use_erf,
            enable_triton=enable_triton,
        )

    return jax.jit(raw, static_argnames=("shape", "n_spread", "use_erf"))


def _make_jit_spread_3d(enable_triton):
    def raw(x, y, z, amplitude, variance, voxel_size, shape, n_spread, use_erf):
        return spread_gaussians_3d(
            x,
            y,
            z,
            amplitude,
            variance,
            shape,
            voxel_size=voxel_size,
            n_spread=n_spread,
            use_erf=use_erf,
            enable_triton=enable_triton,
        )

    return jax.jit(raw, static_argnames=("shape", "n_spread", "use_erf"))


_JIT_SPREAD_2D = {
    "pure_jax": _make_jit_spread_2d(False),
    "full": _make_jit_spread_2d(True),
    "fwd_only": _make_jit_spread_2d({"fwd": True}),
    "bwd_only": _make_jit_spread_2d({"bwd": True}),
}
_JIT_SPREAD_3D = {
    "pure_jax": _make_jit_spread_3d(False),
    "full": _make_jit_spread_3d(True),
    "fwd_only": _make_jit_spread_3d({"fwd": True}),
    "bwd_only": _make_jit_spread_3d({"bwd": True}),
}


# ── `resolve_enable_triton`: pure config-resolution logic, no GPU needed ────


@pytest.fixture
def force_gpu_backend(monkeypatch):
    # `resolve_enable_triton` both resolves the fwd/bwd flags *and* checks
    # GPU availability (fail-fast, rather than deferring to whatever error
    # the kernel launch itself raises). These tests exercise the resolution
    # logic in isolation, so they mock `jax.default_backend()` -> "gpu"
    # (this repo's own `.venv` is CPU-only) rather than actually requiring
    # one, and stand in for `jax-triton` when it isn't installed; both
    # *rejections* are covered separately below.
    import cryojax.ndimage._internal as ndimage_internal

    monkeypatch.setattr(ndimage_internal.jax, "default_backend", lambda: "gpu")
    if ndimage_internal._triton.jt is None:
        monkeypatch.setattr(ndimage_internal._triton, "jt", object())


def test_resolve_enable_triton_none_defers_to_env(monkeypatch, force_gpu_backend):
    import cryojax.ndimage._internal as ndimage_internal

    monkeypatch.setattr(ndimage_internal, "CRYOJAX_ENABLE_TRITON", True)
    assert resolve_enable_triton(None) == (True, True)
    monkeypatch.setattr(ndimage_internal, "CRYOJAX_ENABLE_TRITON", False)
    assert resolve_enable_triton(None) == (False, False)


def test_resolve_enable_triton_bool(force_gpu_backend):
    assert resolve_enable_triton(True) == (True, True)
    assert resolve_enable_triton(False) == (False, False)


def test_resolve_enable_triton_bool_overrides_env(monkeypatch, force_gpu_backend):
    # `enable_triton=<bool>` must win outright over `CRYOJAX_ENABLE_TRITON`,
    # in both directions -- not just take effect when the env var agrees.
    import cryojax.ndimage._internal as ndimage_internal

    monkeypatch.setattr(ndimage_internal, "CRYOJAX_ENABLE_TRITON", True)
    assert resolve_enable_triton(False) == (False, False)
    monkeypatch.setattr(ndimage_internal, "CRYOJAX_ENABLE_TRITON", False)
    assert resolve_enable_triton(True) == (True, True)


def test_resolve_enable_triton_dict_partial(monkeypatch, force_gpu_backend):
    import cryojax.ndimage._internal as ndimage_internal

    monkeypatch.setattr(ndimage_internal, "CRYOJAX_ENABLE_TRITON", False)
    assert resolve_enable_triton({"fwd": True}) == (True, False)
    assert resolve_enable_triton({"bwd": True}) == (False, True)
    assert resolve_enable_triton({"fwd": True, "bwd": True}) == (True, True)
    # A dict overrides per-key; a key it doesn't mention still falls back
    # to the env var, not to some other default.
    monkeypatch.setattr(ndimage_internal, "CRYOJAX_ENABLE_TRITON", True)
    assert resolve_enable_triton({"fwd": False}) == (False, True)


def test_resolve_enable_triton_requires_gpu_when_no_gpu_backend(monkeypatch):
    import cryojax.ndimage._internal as ndimage_internal

    monkeypatch.setattr(ndimage_internal.jax, "default_backend", lambda: "cpu")
    with pytest.raises(RuntimeError, match="requires a CUDA GPU"):
        resolve_enable_triton(True)


def test_resolve_enable_triton_requires_jax_triton(monkeypatch):
    import cryojax.ndimage._internal as ndimage_internal

    monkeypatch.setattr(ndimage_internal.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(ndimage_internal._triton, "jt", None)
    with pytest.raises(RuntimeError, match=r"cryojax\[triton\]"):
        resolve_enable_triton(True)
    assert resolve_enable_triton(False) == (False, False)


def test_resolve_enable_triton_invalid_type():
    with pytest.raises(TypeError):
        resolve_enable_triton("not-a-valid-value")  # type: ignore[arg-type]


# ── Backward (gather) ────────────────────────────────────────────────────────


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
def test_triton_bwd_2d_matches_pure_jax(
    spread_method, points_2d, use_erf, scalar_variance
):
    x, y, amplitude, variance, pixel_size, shape = points_2d
    if scalar_variance:
        variance = variance[0]
    n_spread = 7
    ny, nx = shape

    def f(x, y, amplitude, variance, pixel_size):
        return spread_gaussians_2d(
            x,
            y,
            amplitude,
            variance,
            shape,
            pixel_size=pixel_size,
            n_spread=n_spread,
            use_erf=use_erf,
        )

    out_ref, vjp_fn = jax.vjp(f, x, y, amplitude, variance, pixel_size)
    g = jax.random.normal(jax.random.PRNGKey(42), out_ref.shape)
    grads_ref = vjp_fn(g)

    i = x / pixel_size + nx // 2
    j = y / pixel_size + ny // 2
    res = (i, j, amplitude, variance, pixel_size)
    di, dj, damplitude, dvariance, dpixel_size = triton.spread_vjp_2d(
        ny, nx, n_spread, use_erf, res, g
    )
    # `grads_ref` is w.r.t. physical `x`/`y`; `di`/`dj` are w.r.t. grid-index
    # `i`/`j` (`di/dx = 1/pixel_size`), so compare after the same rescaling
    # `spread_gaussians_2d` itself applies internally.
    dx_ref, dy_ref, damp_ref, dvar_ref, dpix_ref = grads_ref
    assert jnp.allclose(di / pixel_size, dx_ref, atol=1e-4, rtol=1e-4)
    assert jnp.allclose(dj / pixel_size, dy_ref, atol=1e-4, rtol=1e-4)
    assert jnp.allclose(damplitude, damp_ref, atol=1e-4, rtol=1e-4)


# ── Forward-only value match: real GPU only ──────────────────────────────────


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
def test_triton_fwd_2d_matches_pure_jax(
    spread_method, points_2d, use_erf, scalar_variance
):
    x, y, amplitude, variance, pixel_size, shape = points_2d
    if scalar_variance:
        variance = variance[0]
    n_spread = 7

    ref = _JIT_SPREAD_2D["pure_jax"](
        x, y, amplitude, variance, pixel_size, shape, n_spread, use_erf
    )
    out = _JIT_SPREAD_2D["fwd_only"](
        x, y, amplitude, variance, pixel_size, shape, n_spread, use_erf
    )
    assert jnp.allclose(out, ref, atol=1e-4, rtol=1e-4)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
def test_triton_fwd_3d_matches_pure_jax(
    spread_method, points_3d, use_erf, scalar_variance
):
    x, y, z, amplitude, variance, voxel_size, shape = points_3d
    if scalar_variance:
        variance = variance[0]
    n_spread = 7

    ref = _JIT_SPREAD_3D["pure_jax"](
        x, y, z, amplitude, variance, voxel_size, shape, n_spread, use_erf
    )
    out = _JIT_SPREAD_3D["fwd_only"](
        x, y, z, amplitude, variance, voxel_size, shape, n_spread, use_erf
    )
    assert jnp.allclose(out, ref, atol=1e-4, rtol=1e-4)


# ── Full gradient match vs. pure-JAX reference: real GPU only ────────────────


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
@pytest.mark.parametrize("enable_triton_key", ["full", "fwd_only", "bwd_only"])
def test_triton_2d_grads_match_pure_jax(
    spread_method, points_2d, use_erf, scalar_variance, enable_triton_key
):
    # Regression coverage for two real bugs caught here (both now fixed,
    # see `triton.py` and the `kernels-triton-gotchas` project note):
    # (1) with `M` not a multiple of the kernel's internal block size
    # (`points_2d`'s M=150 is deliberately ragged), the backward kernel
    # produced NaN in specific entries of an *earlier, fully-valid* block --
    # not even the ragged block itself -- traced to unmasked output stores
    # letting the ragged block's internal NaN (from zero-padded `variance`)
    # leak across blocks; (2) a bare `2.0 / jnp.sqrt(jnp.pi)` constant in the
    # `use_erf=True` branch once resolved to float32 whatever the computation's
    # dtype, crashing under `jax_enable_x64` (this repo's test `conftest.py`
    # enables it globally).
    x, y, amplitude, variance, pixel_size, shape = points_2d
    if scalar_variance:
        variance = variance[0]
    n_spread = 7

    def call(fn, *args):
        return fn(*args, shape, n_spread, use_erf)

    out_ref, vjp_ref = jax.vjp(
        lambda x, y, amp, var, pix: call(_JIT_SPREAD_2D["pure_jax"], x, y, amp, var, pix),
        x,
        y,
        amplitude,
        variance,
        pixel_size,
    )
    out_triton, vjp_triton = jax.vjp(
        lambda x, y, amp, var, pix: call(
            _JIT_SPREAD_2D[enable_triton_key], x, y, amp, var, pix
        ),
        x,
        y,
        amplitude,
        variance,
        pixel_size,
    )
    assert jnp.allclose(out_triton, out_ref, atol=1e-4, rtol=1e-4)
    g = jax.random.normal(jax.random.PRNGKey(42), out_ref.shape)
    for ref, kernels in zip(vjp_ref(g), vjp_triton(g)):
        assert not jnp.any(jnp.isnan(kernels))
        assert jnp.allclose(kernels, ref, atol=1e-4, rtol=1e-4)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
@pytest.mark.parametrize("enable_triton_key", ["full", "fwd_only", "bwd_only"])
def test_triton_3d_grads_match_pure_jax(
    spread_method, points_3d, use_erf, scalar_variance, enable_triton_key
):
    # See `test_triton_2d_grads_match_pure_jax` for context.
    x, y, z, amplitude, variance, voxel_size, shape = points_3d
    if scalar_variance:
        variance = variance[0]
    n_spread = 7

    def call(fn, *args):
        return fn(*args, shape, n_spread, use_erf)

    out_ref, vjp_ref = jax.vjp(
        lambda x, y, z, amp, var, vox: call(
            _JIT_SPREAD_3D["pure_jax"], x, y, z, amp, var, vox
        ),
        x,
        y,
        z,
        amplitude,
        variance,
        voxel_size,
    )
    out_triton, vjp_triton = jax.vjp(
        lambda x, y, z, amp, var, vox: call(
            _JIT_SPREAD_3D[enable_triton_key], x, y, z, amp, var, vox
        ),
        x,
        y,
        z,
        amplitude,
        variance,
        voxel_size,
    )
    assert jnp.allclose(out_triton, out_ref, atol=1e-4, rtol=1e-4)
    g = jax.random.normal(jax.random.PRNGKey(42), out_ref.shape)
    for ref, kernels in zip(vjp_ref(g), vjp_triton(g)):
        assert not jnp.any(jnp.isnan(kernels))
        assert jnp.allclose(kernels, ref, atol=1e-4, rtol=1e-4)


@requires_gpu
def test_triton_requires_gpu_error_message_not_triggered_on_gpu(points_2d):
    # Sanity check that `enable_triton=True` doesn't spuriously raise the
    # "requires a CUDA GPU" error when a GPU actually is available.
    x, y, amplitude, variance, pixel_size, shape = points_2d
    spread_gaussians_2d(
        x, y, amplitude, variance, shape, pixel_size=pixel_size, enable_triton=True
    )


# ── Forward-mode: explicit JVP rules on the kernel wrappers ─────────────────
#
# JAX cannot differentiate the kernels themselves: jax-triton's kernel call has no
# JVP rule. Both wrappers therefore carry a `jax.custom_jvp` with a hand-written
# tangent, and the pure-JAX backend -- fully differentiable -- is the reference.


def _index_points_2d(key, m, ny, nx):
    i = jax.random.uniform(key, (m,), minval=-2.0, maxval=nx + 2.0)
    j = jax.random.uniform(jax.random.fold_in(key, 1), (m,), minval=-2.0, maxval=ny + 2.0)
    amplitude = jax.random.normal(jax.random.fold_in(key, 2), (m,)) * 2 + 3
    variance = jnp.abs(jax.random.normal(jax.random.fold_in(key, 3), (m,))) * 0.3 + 0.4
    return i, j, amplitude, variance


def _random_tangents(key, primals):
    return tuple(
        jax.random.normal(jax.random.fold_in(key, k), jnp.shape(p))
        for k, p in enumerate(primals)
    )


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
def test_triton_fwd_2d_jvp_matches_pure_jax(spread_method, use_erf, scalar_variance):
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_2d_impl

    ny, nx, n_spread = 48, 40, 7
    i, j, amplitude, variance = _index_points_2d(jax.random.PRNGKey(3), 150, ny, nx)
    if scalar_variance:
        variance = variance[0]
    pixel_size = jnp.asarray(1.3)
    primals = (i, j, amplitude, variance, pixel_size)
    tangents = _random_tangents(jax.random.PRNGKey(4), primals)

    ref = lambda i, j, a, v, p: spread_2d_impl(
        i, j, a, v, ny, nx, pixel_size=p, n_spread=n_spread, use_erf=use_erf
    )
    kernels = lambda i, j, a, v, p: triton.spread_2d(
        i, j, a, v, p, ny, nx, n_spread, use_erf
    )
    out_ref, tan_ref = jax.jvp(ref, primals, tangents)
    out_triton, tan_triton = jax.jvp(kernels, primals, tangents)
    assert jnp.allclose(out_triton, out_ref, atol=1e-4, rtol=1e-4)
    assert not jnp.any(jnp.isnan(tan_triton))
    assert jnp.allclose(tan_triton, tan_ref, atol=1e-4, rtol=1e-4)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
def test_triton_2d_hvp_matches_pure_jax(
    spread_method, points_2d, use_erf, scalar_variance
):
    """Forward-over-reverse through the public API: what a Hessian-vector product
    in an optimizer actually asks for."""
    x, y, amplitude, variance, pixel_size, shape = points_2d
    if scalar_variance:
        variance = variance[0]
    n_spread = 7
    target = jax.random.normal(jax.random.PRNGKey(5), shape)

    def make_loss(key):
        def loss(x, y, amp, var, pix):
            image = _JIT_SPREAD_2D[key](x, y, amp, var, pix, shape, n_spread, use_erf)
            return jnp.sum((image - target) ** 2)

        return loss

    primals = (x, y, amplitude, variance, pixel_size)
    tangents = _random_tangents(jax.random.PRNGKey(6), primals)
    grad_ref, hvp_ref = jax.jvp(
        jax.grad(make_loss("pure_jax"), argnums=(0, 1, 2, 3, 4)), primals, tangents
    )
    grad_triton, hvp_triton = jax.jvp(
        jax.grad(make_loss("full"), argnums=(0, 1, 2, 3, 4)), primals, tangents
    )
    for ref, kernels in zip(grad_ref, grad_triton):
        assert jnp.allclose(kernels, ref, atol=1e-4, rtol=1e-4)
    for ref, kernels in zip(hvp_ref, hvp_triton):
        assert not jnp.any(jnp.isnan(kernels))
        assert jnp.allclose(kernels, ref, atol=1e-3, rtol=1e-3)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
def test_triton_bwd_2d_jvp_matches_pure_jax(spread_method, use_erf, scalar_variance):
    """Tangents on both the residuals and the cotangent, so the linear-in-`g` half
    and the second-derivative half of the rule are exercised together."""
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_2d_bwd

    ny, nx, n_spread = 48, 40, 7
    i, j, amplitude, variance = _index_points_2d(jax.random.PRNGKey(8), 150, ny, nx)
    if scalar_variance:
        variance = variance[0]
    pixel_size = jnp.asarray(1.3)
    res = (i, j, amplitude, variance, pixel_size)
    g = jax.random.normal(jax.random.PRNGKey(9), (ny, nx))
    tangents = (_random_tangents(jax.random.PRNGKey(10), res), jnp.ones_like(g) * 0.3)

    ref = lambda res, g: spread_2d_bwd(ny, nx, n_spread, use_erf, res, g)
    kernels = lambda res, g: triton.spread_vjp_2d(ny, nx, n_spread, use_erf, res, g)
    out_ref, tan_ref = jax.jvp(ref, (res, g), tangents)
    out_triton, tan_triton = jax.jvp(kernels, (res, g), tangents)
    for r, p in zip(out_ref, out_triton):
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)
    for r, p in zip(tan_ref, tan_triton):
        assert not jnp.any(jnp.isnan(p))
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
def test_triton_2d_jvp_specialized_on_symbolic_zeros(spread_method, use_erf):
    """The two nonzero patterns an optimizer's shared-parameter HVP produces: a scatter
    tangent only in `pixel_size`, and a gather tangent only in the cotangent `g`."""
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_2d_bwd, spread_2d_impl

    ny, nx, n_spread = 48, 40, 7
    i, j, amplitude, variance = _index_points_2d(jax.random.PRNGKey(11), 150, ny, nx)
    pixel_size = jnp.asarray(1.3)
    tpix = jnp.asarray(0.7)

    ref = lambda p: spread_2d_impl(
        i,
        j,
        amplitude,
        variance,
        ny,
        nx,
        pixel_size=p,
        n_spread=n_spread,
        use_erf=use_erf,
    )
    kernels = lambda p: triton.spread_2d(
        i, j, amplitude, variance, p, ny, nx, n_spread, use_erf
    )
    _, tan_ref = jax.jvp(ref, (pixel_size,), (tpix,))
    _, tan_triton = jax.jvp(kernels, (pixel_size,), (tpix,))
    assert jnp.allclose(tan_triton, tan_ref, atol=1e-4, rtol=1e-4)

    res = (i, j, amplitude, variance, pixel_size)
    g = jax.random.normal(jax.random.PRNGKey(12), (ny, nx))
    tg = jax.random.normal(jax.random.PRNGKey(13), (ny, nx))
    ref_g = lambda g: spread_2d_bwd(ny, nx, n_spread, use_erf, res, g)
    triton_g = lambda g: triton.spread_vjp_2d(ny, nx, n_spread, use_erf, res, g)
    _, tan_ref = jax.jvp(ref_g, (g,), (tg,))
    _, tan_triton = jax.jvp(triton_g, (g,), (tg,))
    for r, p in zip(tan_ref, tan_triton):
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
def test_triton_2d_hvp_float32(spread_method, points_2d, use_erf):
    """Production runs the kernels in float32; the file's history has a dtype-lowering
    bug, so the rules get their own float32 run."""
    x, y, amplitude, variance, pixel_size, shape = points_2d
    f32 = lambda a: jnp.asarray(a, dtype=jnp.float32)
    primals = tuple(map(f32, (x, y, amplitude, variance, pixel_size)))
    n_spread = 7
    target = f32(jax.random.normal(jax.random.PRNGKey(14), shape))

    def make_loss(key):
        def loss(x, y, amp, var, pix):
            image = _JIT_SPREAD_2D[key](x, y, amp, var, pix, shape, n_spread, use_erf)
            return jnp.sum((image - target) ** 2)

        return loss

    tangents = tuple(map(f32, _random_tangents(jax.random.PRNGKey(15), primals)))
    _, hvp_ref = jax.jvp(
        jax.grad(make_loss("pure_jax"), argnums=(0, 1, 2, 3, 4)), primals, tangents
    )
    _, hvp_triton = jax.jvp(
        jax.grad(make_loss("full"), argnums=(0, 1, 2, 3, 4)), primals, tangents
    )
    for ref, kernels in zip(hvp_ref, hvp_triton):
        assert kernels.dtype == jnp.float32
        assert not jnp.any(jnp.isnan(kernels))
        assert jnp.allclose(kernels, ref, atol=1e-2, rtol=1e-2)


def _index_points_3d(key, m, nz, ny, nx):
    i = jax.random.uniform(key, (m,), minval=-2.0, maxval=nx + 2.0)
    j = jax.random.uniform(jax.random.fold_in(key, 1), (m,), minval=-2.0, maxval=ny + 2.0)
    k = jax.random.uniform(jax.random.fold_in(key, 2), (m,), minval=-2.0, maxval=nz + 2.0)
    amplitude = jax.random.normal(jax.random.fold_in(key, 3), (m,)) * 2 + 3
    variance = jnp.abs(jax.random.normal(jax.random.fold_in(key, 4), (m,))) * 0.3 + 0.4
    return i, j, k, amplitude, variance


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
def test_triton_fwd_3d_jvp_matches_pure_jax(spread_method, use_erf, scalar_variance):
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_3d_impl

    nz, ny, nx, n_spread = 20, 24, 28, 5
    i, j, k, amplitude, variance = _index_points_3d(
        jax.random.PRNGKey(16), 150, nz, ny, nx
    )
    if scalar_variance:
        variance = variance[0]
    voxel_size = jnp.asarray(1.1)
    primals = (i, j, k, amplitude, variance, voxel_size)
    tangents = _random_tangents(jax.random.PRNGKey(17), primals)

    ref = lambda i, j, k, a, v, p: spread_3d_impl(
        i, j, k, a, v, nz, ny, nx, voxel_size=p, n_spread=n_spread, use_erf=use_erf
    )
    kernels = lambda i, j, k, a, v, p: triton.spread_3d(
        i, j, k, a, v, p, nz, ny, nx, n_spread, use_erf
    )
    out_ref, tan_ref = jax.jvp(ref, primals, tangents)
    out_triton, tan_triton = jax.jvp(kernels, primals, tangents)
    assert jnp.allclose(out_triton, out_ref, atol=1e-4, rtol=1e-4)
    assert not jnp.any(jnp.isnan(tan_triton))
    assert jnp.allclose(tan_triton, tan_ref, atol=1e-4, rtol=1e-4)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
def test_triton_bwd_3d_jvp_matches_pure_jax(spread_method, use_erf, scalar_variance):
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_3d_bwd

    nz, ny, nx, n_spread = 20, 24, 28, 5
    i, j, k, amplitude, variance = _index_points_3d(
        jax.random.PRNGKey(18), 150, nz, ny, nx
    )
    if scalar_variance:
        variance = variance[0]
    voxel_size = jnp.asarray(1.1)
    res = (i, j, k, amplitude, variance, voxel_size)
    g = jax.random.normal(jax.random.PRNGKey(19), (nz, ny, nx))
    tangents = (_random_tangents(jax.random.PRNGKey(20), res), jnp.ones_like(g) * 0.3)

    ref = lambda res, g: spread_3d_bwd(nz, ny, nx, n_spread, use_erf, res, g)
    kernels = lambda res, g: triton.spread_vjp_3d(nz, ny, nx, n_spread, use_erf, res, g)
    out_ref, tan_ref = jax.jvp(ref, (res, g), tangents)
    out_triton, tan_triton = jax.jvp(kernels, (res, g), tangents)
    for r, p in zip(out_ref, out_triton):
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)
    for r, p in zip(tan_ref, tan_triton):
        assert not jnp.any(jnp.isnan(p))
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
def test_triton_3d_hvp_matches_pure_jax(spread_method, points_3d, use_erf):
    x, y, z, amplitude, variance, voxel_size, shape = points_3d
    n_spread = 5
    target = jax.random.normal(jax.random.PRNGKey(21), shape)

    def make_loss(key):
        def loss(x, y, z, amp, var, pix):
            volume = _JIT_SPREAD_3D[key](x, y, z, amp, var, pix, shape, n_spread, use_erf)
            return jnp.sum((volume - target) ** 2)

        return loss

    primals = (x, y, z, amplitude, variance, voxel_size)
    tangents = _random_tangents(jax.random.PRNGKey(22), primals)
    argnums = (0, 1, 2, 3, 4, 5)
    grad_ref, hvp_ref = jax.jvp(
        jax.grad(make_loss("pure_jax"), argnums=argnums), primals, tangents
    )
    grad_triton, hvp_triton = jax.jvp(
        jax.grad(make_loss("full"), argnums=argnums), primals, tangents
    )
    for ref, kernels in zip(grad_ref, grad_triton):
        assert jnp.allclose(kernels, ref, atol=1e-4, rtol=1e-4)
    for ref, kernels in zip(hvp_ref, hvp_triton):
        assert not jnp.any(jnp.isnan(kernels))
        assert jnp.allclose(kernels, ref, atol=1e-3, rtol=1e-3)


# ── Several tangent directions at one primal point ───────────────────────────
#
# `jax.vmap` over tangents (a batch of Hessian-vector products, `jax.jacfwd`) asks for
# the JVP in several directions at the same primal point. The kernels' generic batching
# would run one program per direction, recomputing every weight and the primal each
# time; the JVP wrappers instead route a tangent batch to a kernel that evaluates the
# weights once and accumulates all directions. The pure-JAX backend, batched by JAX
# itself, is the reference throughout.

from jax.extend import core as _jax_core  # noqa: E402  (jaxpr inspection only)


def _gpu_kernel_calls(fn, *args):
    """Every kernel call in `fn`'s traced program, as
    `(n_outputs, out_shape, n_grid_axes)`."""
    found = []
    for eqn in _gpu_kernel_eqns(fn, *args):
        # The scatter's zeros buffer is a ref it adds into
        outs = [v.aval.inner_aval for v in eqn.invars if hasattr(v.aval, "inner_aval")]
        outs += [v.aval for v in eqn.outvars]
        found.append((len(outs), outs[-1].shape, len(eqn.params["grid"])))
    return found


def _gpu_kernel_eqns(fn, *args):
    """Every kernel call in `fn`'s traced program."""
    found = []

    def walk(v):
        if isinstance(v, _jax_core.ClosedJaxpr):
            visit(v.jaxpr)
        elif isinstance(v, _jax_core.Jaxpr):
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


# Layer 0: the JAX contracts the routing relies on, pinned on toy functions (CPU).


def test_contract_custom_vmap_fires_inside_a_custom_jvp_rule():
    from jax.custom_batching import custom_vmap

    seen = []

    @custom_vmap
    def tangent_map(x, t):
        return x**3, 3 * x**2 * t

    @tangent_map.def_vmap
    def _(axis_size, in_batched, x, t):
        seen.append((axis_size, tuple(in_batched)))
        return (x**3, 3 * x**2 * t), (False, True)

    @jax.custom_jvp
    def f(x):
        return x**3

    @f.defjvp
    def _(primals, tangents):
        (x,), (t,) = primals, tangents
        return tangent_map(x, t)

    x = jnp.arange(1.0, 4.0)
    dirs = jnp.eye(3)[:2]
    for wrap in (lambda g: g, jax.jit):
        seen.clear()
        out = wrap(lambda d: jax.vmap(lambda dd: jax.jvp(f, (x,), (dd,)))(d))(dirs)
        assert seen == [(2, (False, True))]
        assert out[0].shape == (2, 3)  # an unbatched primal is broadcast for the caller
        assert jnp.allclose(out[1], 3 * x**2 * dirs)


def test_contract_symbolic_zeros_reach_the_rule():
    from jax.custom_derivatives import SymbolicZero

    seen = []

    @jax.custom_jvp
    def f(x, y):
        return x * y

    def rule(primals, tangents):
        seen.append(tuple(isinstance(t, SymbolicZero) for t in tangents))
        x, y = primals
        tx, ty = tangents
        return x * y, (0.0 if isinstance(tx, SymbolicZero) else tx * y) + (
            0.0 if isinstance(ty, SymbolicZero) else x * ty
        )

    f.defjvp(rule, symbolic_zeros=True)
    jax.jvp(lambda x: f(x, jnp.asarray(2.0)), (jnp.asarray(3.0),), (jnp.asarray(1.0),))
    assert seen == [(False, True)]


# Layer 2/4: several directions, against the pure-JAX backend and the single-direction
# kernel.


def _direction_tangents(key, primals, n_directions):
    return tuple(
        jax.random.normal(jax.random.fold_in(key, k), (n_directions, *jnp.shape(p)))
        for k, p in enumerate(primals)
    )


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
@pytest.mark.parametrize("n_directions", [1, 2, 3, 11])
def test_triton_spread_jvp_2d_over_directions_matches_pure_jax(
    spread_method, use_erf, scalar_variance, n_directions
):
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_2d_impl

    ny, nx, n_spread = 48, 40, 7
    i, j, amplitude, variance = _index_points_2d(jax.random.PRNGKey(23), 150, ny, nx)
    if scalar_variance:
        variance = variance[0]
    primals = (i, j, amplitude, variance, jnp.asarray(1.3))
    dirs = _direction_tangents(jax.random.PRNGKey(24), primals, n_directions)

    ref = lambda i, j, a, v, p: spread_2d_impl(
        i, j, a, v, ny, nx, pixel_size=p, n_spread=n_spread, use_erf=use_erf
    )
    kernels = lambda i, j, a, v, p: triton.spread_2d(
        i, j, a, v, p, ny, nx, n_spread, use_erf
    )
    batched_jvp = lambda f: jax.vmap(lambda t: jax.jvp(f, primals, t))(dirs)
    out_ref, tan_ref = batched_jvp(ref)
    out_triton, tan_triton = batched_jvp(kernels)
    assert jnp.allclose(out_triton, out_ref, atol=1e-4, rtol=1e-4)
    assert not jnp.any(jnp.isnan(tan_triton))
    assert jnp.allclose(tan_triton, tan_ref, atol=1e-4, rtol=1e-4)
    # ...and each direction equals the single-direction kernel. Not bit for bit: the
    # scatter's atomic adds land in hardware order, so two launches on identical inputs
    # differ at the ULP level (the gather, which owns its outputs, is exact -- see its
    # test).
    for d in range(n_directions):
        single = jax.jvp(kernels, primals, tuple(t[d] for t in dirs))[1]
        assert jnp.allclose(tan_triton[d], single, atol=1e-9, rtol=1e-9)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("scalar_variance", [False, True])
@pytest.mark.parametrize("n_directions", [1, 3, 11])
def test_triton_spread_vjp_jvp_2d_over_directions_matches_pure_jax(
    spread_method, use_erf, scalar_variance, n_directions
):
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_2d_bwd

    ny, nx, n_spread = 48, 40, 7
    i, j, amplitude, variance = _index_points_2d(jax.random.PRNGKey(25), 150, ny, nx)
    if scalar_variance:
        variance = variance[0]
    res = (i, j, amplitude, variance, jnp.asarray(1.3))
    g = jax.random.normal(jax.random.PRNGKey(26), (ny, nx))
    dirs = (
        _direction_tangents(jax.random.PRNGKey(27), res, n_directions),
        jax.random.normal(jax.random.PRNGKey(28), (n_directions, ny, nx)),
    )
    ref = lambda res, g: spread_2d_bwd(ny, nx, n_spread, use_erf, res, g)
    kernels = lambda res, g: triton.spread_vjp_2d(ny, nx, n_spread, use_erf, res, g)
    batched_jvp = lambda f: jax.vmap(lambda t: jax.jvp(f, (res, g), t))(dirs)
    out_ref, tan_ref = batched_jvp(ref)
    out_triton, tan_triton = batched_jvp(kernels)
    for r, p in zip(out_ref, out_triton):
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)
    for r, p in zip(tan_ref, tan_triton):
        assert not jnp.any(jnp.isnan(p))
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)
    # Per-point outputs bit for bit (the gather owns its outputs; no atomics). The two
    # scalar outputs are `jnp.sum` reductions outside the kernel, over `(n, m)` here and
    # `(m,)` there, and XLA's GPU reductions are not bitwise reproducible across shapes.
    for d in range(n_directions):
        single = jax.jvp(kernels, (res, g), jax.tree.map(lambda t: t[d], dirs))[1]
        for s, p in zip(single, tan_triton):
            if jnp.ndim(s) == 0:
                assert jnp.allclose(p[d], s, rtol=1e-12, atol=0.0)
            else:
                assert jnp.array_equal(p[d], s)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
def test_triton_2d_directions_specialized_on_the_nonzero_pattern(spread_method, use_erf):
    """Directions that move only the cotangent (an `ac`/`bf`-like border) and only
    `pixel_size` (a `ps`-like border)."""
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_2d_bwd

    ny, nx, n_spread = 48, 40, 7
    i, j, amplitude, variance = _index_points_2d(jax.random.PRNGKey(29), 150, ny, nx)
    res = (i, j, amplitude, variance, jnp.asarray(1.3))
    g = jax.random.normal(jax.random.PRNGKey(30), (ny, nx))
    tg = jax.random.normal(jax.random.PRNGKey(31), (3, ny, nx))
    tpix = jnp.asarray([1.0, 0.5, -0.25])
    ref = lambda res, g: spread_2d_bwd(ny, nx, n_spread, use_erf, res, g)
    kernels = lambda res, g: triton.spread_vjp_2d(ny, nx, n_spread, use_erf, res, g)
    for f_ref, f_triton in (
        (lambda gg: ref(res, gg), lambda gg: kernels(res, gg)),
        (lambda p: ref((*res[:4], p), g), lambda p: kernels((*res[:4], p), g)),
    ):
        pass
    tan_ref = jax.vmap(lambda t: jax.jvp(lambda gg: ref(res, gg), (g,), (t,))[1])(tg)
    tan_triton = jax.vmap(lambda t: jax.jvp(lambda gg: kernels(res, gg), (g,), (t,))[1])(
        tg
    )
    for r, p in zip(tan_ref, tan_triton):
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)
    tan_ref = jax.vmap(
        lambda t: jax.jvp(lambda p: ref((*res[:4], p), g), (res[4],), (t,))[1]
    )(tpix)
    tan_triton = jax.vmap(
        lambda t: jax.jvp(lambda p: kernels((*res[:4], p), g), (res[4],), (t,))[1]
    )(tpix)
    for r, p in zip(tan_ref, tan_triton):
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)


# Layer 3: routing. One launch per kernel kind, one grid axis, tangent outputs batched.


def _hvp_loss_2d(use_erf, enable_triton):
    ny, nx, n_spread = 48, 40, 7
    i, j, amplitude, variance = _index_points_2d(jax.random.PRNGKey(32), 150, ny, nx)
    pixel_size = jnp.asarray(1.3)
    target = jax.random.normal(jax.random.PRNGKey(33), (ny, nx))
    x, y = i * pixel_size - nx / 2 * pixel_size, j * pixel_size - ny / 2 * pixel_size

    def loss(p):
        xx, yy, a, v, pix = p
        image = spread_gaussians_2d(
            xx,
            yy,
            a,
            v,
            (ny, nx),
            pixel_size=pix,
            n_spread=n_spread,
            use_erf=use_erf,
            enable_triton=enable_triton,
        )
        return jnp.sum((image - target) ** 2)

    return loss, (x, y, amplitude, variance, pixel_size)


@requires_gpu
@pytest.mark.parametrize("n_directions, n_launches", [(1, 2), (3, 2), (12, 2), (13, 4)])
def test_tangent_map_launches_one_multi_direction_kernel_per_kind(
    n_directions, n_launches
):
    """`jax.linearize` records the tangent map; applying it in `n_directions` runs the
    tangent scatter and tangent gather once each per chunk, on one grid axis, and no
    primal kernel at all -- the property an optimizer holding the gradient relies on."""
    from cryojax.ndimage._internal import MAX_JVP_DIRECTIONS

    assert MAX_JVP_DIRECTIONS == 12  # the (13, 4) row above assumes two chunks
    loss, p = _hvp_loss_2d(use_erf=True, enable_triton=True)
    dirs = _direction_tangents(jax.random.PRNGKey(34), p, n_directions)
    _, tangent_map = jax.linearize(jax.value_and_grad(loss), p)
    calls = _gpu_kernel_calls(lambda d: jax.vmap(tangent_map)(d), dirs)
    assert len(calls) == n_launches
    cap = MAX_JVP_DIRECTIONS
    n_pixels, chunk_sizes = 48 * 40, {min(n_directions, cap), n_directions % cap or cap}
    for n_outputs, out_shape, n_grid_axes in calls:
        assert n_grid_axes == 1  # generic batching would add a second grid axis
        # tangent scatter: one flattened `(directions * pixels,)` image; tangent gather:
        # five `(directions, points)` outputs
        assert n_outputs in (1, 5)
        directions = out_shape[0] // n_pixels if n_outputs == 1 else out_shape[0]
        assert directions in chunk_sizes


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("n_directions", [1, 3])
def test_linearized_hvp_2d_matches_pure_jax(spread_method, use_erf, n_directions):
    """The optimizer's composition: gradient once, then the tangent map in the needed
    directions, against the pure-JAX backend doing the same."""
    loss_p, p = _hvp_loss_2d(use_erf, enable_triton=True)
    loss_r, _ = _hvp_loss_2d(use_erf, enable_triton=False)
    dirs = _direction_tangents(jax.random.PRNGKey(44), p, n_directions)

    def step(loss):
        (f, g), tangent_map = jax.linearize(jax.value_and_grad(loss), p)
        return f, g, jax.vmap(tangent_map)(dirs)[1]

    f_r, g_r, hv_r = jax.jit(lambda: step(loss_r))()
    f_p, g_p, hv_p = jax.jit(lambda: step(loss_p))()
    assert jnp.allclose(f_p, f_r, rtol=1e-6)
    for r, q in zip(g_r, g_p):
        assert jnp.allclose(q, r, atol=1e-4, rtol=1e-4)
    for r, q in zip(hv_r, hv_p):
        assert not jnp.any(jnp.isnan(q))
        assert jnp.allclose(q, r, atol=1e-3, rtol=1e-3)


@requires_gpu
def test_reverse_mode_never_enters_the_direction_path():
    loss, p = _hvp_loss_2d(use_erf=True, enable_triton=True)
    calls = _gpu_kernel_calls(jax.grad(loss), p)
    assert [c[0] for c in calls] == [1, 5]  # plain scatter, plain gather


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("n_directions", [2, 3])
def test_public_vmapped_hvp_2d_matches_pure_jax(spread_method, use_erf, n_directions):
    loss_p, p = _hvp_loss_2d(use_erf, enable_triton=True)
    loss_r, _ = _hvp_loss_2d(use_erf, enable_triton=False)
    dirs = _direction_tangents(jax.random.PRNGKey(35), p, n_directions)
    hvp = lambda loss: jax.jit(
        lambda d: jax.vmap(lambda dd: jax.jvp(jax.grad(loss), (p,), (dd,))[1])(d)
    )(dirs)
    for r, q in zip(hvp(loss_r), hvp(loss_p)):
        assert not jnp.any(jnp.isnan(q))
        assert jnp.allclose(q, r, atol=1e-3, rtol=1e-3)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("n_directions", [1, 3, 11])
def test_triton_spread_jvp_3d_over_directions_matches_pure_jax(
    spread_method, use_erf, n_directions
):
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_3d_impl

    nz, ny, nx, n_spread = 20, 24, 28, 5
    i, j, k, amplitude, variance = _index_points_3d(
        jax.random.PRNGKey(36), 150, nz, ny, nx
    )
    primals = (i, j, k, amplitude, variance, jnp.asarray(1.1))
    dirs = _direction_tangents(jax.random.PRNGKey(37), primals, n_directions)
    ref = lambda i, j, k, a, v, p: spread_3d_impl(
        i, j, k, a, v, nz, ny, nx, voxel_size=p, n_spread=n_spread, use_erf=use_erf
    )
    kernels = lambda i, j, k, a, v, p: triton.spread_3d(
        i, j, k, a, v, p, nz, ny, nx, n_spread, use_erf
    )
    batched_jvp = lambda f: jax.vmap(lambda t: jax.jvp(f, primals, t))(dirs)
    out_ref, tan_ref = batched_jvp(ref)
    out_triton, tan_triton = batched_jvp(kernels)
    assert jnp.allclose(out_triton, out_ref, atol=1e-4, rtol=1e-4)
    assert not jnp.any(jnp.isnan(tan_triton))
    assert jnp.allclose(tan_triton, tan_ref, atol=1e-4, rtol=1e-4)
    for d in range(n_directions):
        single = jax.jvp(kernels, primals, tuple(t[d] for t in dirs))[1]
        assert jnp.allclose(tan_triton[d], single, atol=1e-9, rtol=1e-9)


@requires_gpu
@pytest.mark.parametrize("use_erf", [False, True])
@pytest.mark.parametrize("n_directions", [1, 3, 11])
def test_triton_spread_vjp_jvp_3d_over_directions_matches_pure_jax(
    spread_method, use_erf, n_directions
):
    from cryojax.ndimage._spreading import triton
    from cryojax.ndimage._spreading.spread import spread_3d_bwd

    nz, ny, nx, n_spread = 20, 24, 28, 5
    i, j, k, amplitude, variance = _index_points_3d(
        jax.random.PRNGKey(38), 150, nz, ny, nx
    )
    res = (i, j, k, amplitude, variance, jnp.asarray(1.1))
    g = jax.random.normal(jax.random.PRNGKey(39), (nz, ny, nx))
    dirs = (
        _direction_tangents(jax.random.PRNGKey(40), res, n_directions),
        jax.random.normal(jax.random.PRNGKey(41), (n_directions, nz, ny, nx)),
    )
    ref = lambda res, g: spread_3d_bwd(nz, ny, nx, n_spread, use_erf, res, g)
    kernels = lambda res, g: triton.spread_vjp_3d(nz, ny, nx, n_spread, use_erf, res, g)
    batched_jvp = lambda f: jax.vmap(lambda t: jax.jvp(f, (res, g), t))(dirs)
    out_ref, tan_ref = batched_jvp(ref)
    out_triton, tan_triton = batched_jvp(kernels)
    for r, p in zip(out_ref, out_triton):
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)
    for r, p in zip(tan_ref, tan_triton):
        assert not jnp.any(jnp.isnan(p))
        assert jnp.allclose(p, r, atol=1e-4, rtol=1e-4)
    for d in range(n_directions):
        single = jax.jvp(kernels, (res, g), jax.tree.map(lambda t: t[d], dirs))[1]
        for s, p in zip(single, tan_triton):
            if jnp.ndim(s) == 0:
                assert jnp.allclose(p[d], s, rtol=1e-12, atol=0.0)
            else:
                assert jnp.array_equal(p[d], s)


@requires_gpu
@pytest.mark.parametrize("n_directions", [2, 3])
def test_public_vmapped_hvp_3d_matches_pure_jax(spread_method, points_3d, n_directions):
    x, y, z, amplitude, variance, voxel_size, shape = points_3d
    n_spread = 5
    target = jax.random.normal(jax.random.PRNGKey(42), shape)

    def make_loss(key):
        def loss(p):
            volume = _JIT_SPREAD_3D[key](*p, shape, n_spread, True)
            return jnp.sum((volume - target) ** 2)

        return loss

    p = (x, y, z, amplitude, variance, voxel_size)
    dirs = _direction_tangents(jax.random.PRNGKey(43), p, n_directions)
    hvp = lambda loss: jax.jit(
        lambda d: jax.vmap(lambda dd: jax.jvp(jax.grad(loss), (p,), (dd,))[1])(d)
    )(dirs)
    for r, q in zip(hvp(make_loss("pure_jax")), hvp(make_loss("full"))):
        assert not jnp.any(jnp.isnan(q))
        assert jnp.allclose(q, r, atol=1e-3, rtol=1e-3)


@requires_gpu
@pytest.mark.parametrize("n_directions", [1, 3])
def test_linearized_hvp_3d_matches_pure_jax(spread_method, points_3d, n_directions):
    x, y, z, amplitude, variance, voxel_size, shape = points_3d
    n_spread = 5
    target = jax.random.normal(jax.random.PRNGKey(45), shape)

    def make_loss(key):
        def loss(p):
            volume = _JIT_SPREAD_3D[key](*p, shape, n_spread, True)
            return jnp.sum((volume - target) ** 2)

        return loss

    p = (x, y, z, amplitude, variance, voxel_size)
    dirs = _direction_tangents(jax.random.PRNGKey(46), p, n_directions)

    def step(loss):
        (f, g), tangent_map = jax.linearize(jax.value_and_grad(loss), p)
        return f, g, jax.vmap(tangent_map)(dirs)[1]

    f_r, g_r, hv_r = jax.jit(lambda: step(make_loss("pure_jax")))()
    f_p, g_p, hv_p = jax.jit(lambda: step(make_loss("full")))()
    assert jnp.allclose(f_p, f_r, rtol=1e-6)
    for r, q in zip(g_r, g_p):
        assert jnp.allclose(q, r, atol=1e-4, rtol=1e-4)
    for r, q in zip(hv_r, hv_p):
        assert not jnp.any(jnp.isnan(q))
        assert jnp.allclose(q, r, atol=1e-3, rtol=1e-3)


# ── Spreading by subproblems (`CRYOJAX_SCATTER_METHOD` "tiled-per-point" etc.) ──
#
# The tests above run the scatter with each method against pure JAX; these compare
# the methods directly, over every nonzero pattern and under `jax.vmap`.


def _nupts_driven_and(method, monkeypatch, fn, *args):
    """`fn(*args)` spread nupts-driven, then by `method`."""
    out = []
    for each in ("per-point", method):
        _use_spread_method(monkeypatch, each)
        out.append(np.asarray(fn(*args)))
    return out


def _subproblem_problem(ndim, dtype, num=3000, seed=0, clustered=False):
    """Points over the grid, or clustered into a few bins (subproblems split)."""
    rng = np.random.default_rng(seed)
    shape = (40, 36) if ndim == 2 else (18, 16, 20)
    coords = [
        rng.normal(n / 3, 1.5, num) if clustered else rng.uniform(-3, n + 3, num)
        for n in shape[::-1]
    ]
    primals = (*coords, rng.normal(size=num), rng.uniform(0.5, 2.0, num), 0.9)
    return shape, tuple(jnp.asarray(p, dtype) for p in primals)


def _relative_error(actual, expected):
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


# Which primals have a tangent: (coordinates..., amplitude, variance, pixel size)
_NONZERO_PATTERNS = {
    "all": lambda ndim: (True,) * (ndim + 3),
    "one_coordinate": lambda ndim: (False, True) + (False,) * (ndim + 1),
    "amplitude": lambda ndim: (False,) * ndim + (True, False, False),
    "variance": lambda ndim: (False,) * ndim + (False, True, False),
    "pixel_size": lambda ndim: (False,) * ndim + (False, False, True),
}


@requires_gpu
@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("pattern", [None, *_NONZERO_PATTERNS])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_spread_matches_nupts_driven(
    monkeypatch, method, ndim, dtype, pattern, clustered
):
    """The scatter (`pattern` `None`) and its tangent in three directions."""
    shape, primals = _subproblem_problem(ndim, dtype, clustered=clustered)
    if pattern is None:
        fn = partial(triton._spread, shape, primals[:ndim], *primals[ndim:])
    else:
        nonzero = _NONZERO_PATTERNS[pattern](ndim)
        rng = np.random.default_rng(1)
        tangents = tuple(
            jnp.asarray(rng.normal(size=(3, *jnp.shape(p))), dtype)
            for p, is_nonzero in zip(primals, nonzero)
            if is_nonzero
        )
        fn = partial(triton._spread_tangent, shape, primals, tangents, nonzero)
    expected, actual = _nupts_driven_and(method, monkeypatch, fn, 5, True)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert _relative_error(actual, expected) <= (1e-5 if dtype == np.float32 else 1e-12)


@requires_gpu
@pytest.mark.parametrize("jvp", [False, True])
@pytest.mark.parametrize("shared_widths", [False, True])
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_spread_under_vmap(monkeypatch, method, shared_widths, jvp):
    """Three point sets, the variance and pixel size batched or shared."""
    shape, primals = _subproblem_problem(2, np.float64, num=700)
    rng = np.random.default_rng(2)
    batched = (True, True, True, not shared_widths, not shared_widths)
    in_axes = tuple(0 if b else None for b in batched)
    primals = tuple(
        p + rng.normal(scale=0.1, size=(3, *jnp.shape(p))) if b else p
        for p, b in zip(primals, batched)
    )
    spread = partial(triton.spread_2d, ny=shape[0], nx=shape[1], n_spread=5, use_erf=True)
    if jvp:
        tangents = tuple(jnp.asarray(rng.normal(size=jnp.shape(p))) for p in primals)
        fn = jax.vmap(lambda p, t: jax.jvp(spread, p, t)[1], in_axes=(in_axes, in_axes))
        args = (primals, tangents)
    else:
        fn = jax.vmap(lambda *p: spread(*p), in_axes=in_axes)
        args = primals
    expected, actual = _nupts_driven_and(method, monkeypatch, fn, *args)
    assert _relative_error(actual, expected) <= 1e-12


@requires_gpu
@pytest.mark.parametrize("method", TILED_METHODS)
def test_subproblem_hvp_runs_no_nupts_driven_scatter(monkeypatch, method):
    """By subproblems, an HVP scatters, primal and tangent, only so."""
    _use_spread_method(monkeypatch, method)
    loss, primals = _hvp_loss_2d(True, True)

    def hvp():
        return jax.jvp(jax.grad(loss), (primals,), (primals,))

    names = {eqn.params["name"] for eqn in _gpu_kernel_eqns(hvp)}
    suffix = FINUFFT_METHODS[method].replace("-", "_")
    assert {f"spread_{suffix}", f"spread_tangent_{suffix}"} <= names
    assert not names & {"spread", "spread_tangent"}


# ── Gathers by footprint (output-driven) ─────────────────────────────────────


def _spread_loss(enable_triton, shape, n_spread, g, *primals):
    """`sum(g * spread(primals))`."""
    spread = spread_gaussians_2d if len(shape) == 2 else spread_gaussians_3d
    size = "pixel_size" if len(shape) == 2 else "voxel_size"
    *coords, amplitude, variance, pixel_size = primals
    out = spread(
        *coords,
        amplitude,
        variance,
        shape,
        **{size: pixel_size},
        n_spread=n_spread,
        use_erf=True,
        enable_triton=enable_triton,
    )
    return jnp.sum(g * out)


def _spread_grads(enable_triton, shape, n_spread, g, *primals):
    """The gradient of `_spread_loss` in every primal."""
    loss = partial(_spread_loss, enable_triton, shape, n_spread, g)
    return jax.grad(loss, argnums=tuple(range(len(primals))))(*primals)


def _assert_grads_match_pure_jax(shape, n_spread, primals, tol, in_axes=None):
    g = jax.random.normal(jax.random.PRNGKey(7), shape, primals[0].dtype)
    grads = [partial(_spread_grads, e, shape, n_spread, g) for e in (False, True)]
    if in_axes is not None:
        grads = [jax.vmap(f, in_axes=in_axes) for f in grads]
    expected, actual = (f(*primals) for f in grads)
    for a, e in zip(actual, expected):
        assert _relative_error(np.asarray(a), np.asarray(e)) <= tol


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("scatter", ["per-point", "tiled-per-point"])
@pytest.mark.parametrize("method", ["auto", "per-point", "per-cell"])
@pytest.mark.parametrize("sms", [None, 1])
def test_triton_vjp_dispatches_by_gather_method(monkeypatch, method, scatter, ndim, sms):
    """The gather and its tangent follow `CRYOJAX_GATHER_METHOD` whatever the
    scatter's: "auto" by footprint while the points leave the GPU idle, as 300 points
    do unless it has one multiprocessor (128 points)."""
    _use_spread_method(monkeypatch, scatter, gather=method)
    if sms is not None:
        monkeypatch.setattr(triton, "multiprocessor_count", lambda: sms)
    shape, primals = _subproblem_problem(ndim, np.float32, num=300)
    g = jnp.ones(shape, np.float32)

    def loss(p):
        return _spread_loss(True, shape, 5, g, *p)

    def hvp():
        return jax.jvp(jax.grad(loss), (primals,), (primals,))

    names = {eqn.params["name"] for eqn in _gpu_kernel_eqns(hvp)}
    footprint = method == "per-cell" or (method == "auto" and sms is None)
    assert ({"spread_vjp_footprint", "spread_vjp_tangent_footprint"} <= names) == (
        footprint
    )
    assert bool(names & {"spread_vjp", "spread_vjp_tangent"}) == (not footprint)


@requires_gpu
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_triton_bwd_few_wide_points(monkeypatch, dtype):
    """Three points of width 18, fewer than a program's points. Under "auto": the
    scatter's tile may not fit shared memory (float64), the gather still by footprint."""
    _use_spread_method(monkeypatch, "auto")
    rng = np.random.default_rng(3)
    primals = (
        *(rng.uniform(-10, 10, 3) for _ in range(3)),
        rng.normal(size=3),
        rng.uniform(3.0, 4.0, 3),
        1.0,
    )
    primals = tuple(jnp.asarray(p, dtype) for p in primals)
    tol = 1e-4 if dtype == np.float32 else 1e-12
    _assert_grads_match_pure_jax((40, 40, 40), 18, primals, tol)


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_triton_bwd_footprint_wraps(monkeypatch, ndim):
    """Points within half a width of the grid edges, one at index 0."""
    _use_spread_method(monkeypatch, "tiled-per-cell")
    shape = (24, 20) if ndim == 2 else (16, 14, 12)
    rng = np.random.default_rng(4)
    num = 40
    coords = []
    for n in shape[::-1]:
        # Grid index `coordinate + n // 2`: near 0 or near n
        index = np.where(
            rng.random(num) < 0.5, rng.uniform(0, 3, num), n - 3 + 3 * rng.random(num)
        )
        index[0] = 0.0
        coords.append(index - n // 2)
    primals = (*coords, rng.normal(size=num), rng.uniform(0.5, 1.5, num), 1.0)
    primals = tuple(jnp.asarray(p, np.float64) for p in primals)
    _assert_grads_match_pure_jax(shape, 9, primals, 1e-12)


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_triton_bwd_vmapped_matches_pure_jax(monkeypatch, ndim):
    """A batch of three point sets, the pixel size shared."""
    _use_spread_method(monkeypatch, "tiled-per-cell")
    shape, primals = _subproblem_problem(ndim, np.float64, num=500)
    rng = np.random.default_rng(5)
    primals = tuple(
        p + rng.normal(scale=0.1, size=(3, *jnp.shape(p))) for p in primals[:-1]
    ) + (primals[-1],)
    in_axes = (0,) * (len(primals) - 1) + (None,)
    _assert_grads_match_pure_jax(shape, 7, primals, 1e-12, in_axes)


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_auto_gathers_by_footprint_when_points_leave_the_gpu_idle(monkeypatch, ndim):
    """Under "auto", 300 points gather by footprint with a 512-point limit; a vmapped
    batch of three sets of them does not."""
    _use_spread_method(monkeypatch, "auto")
    monkeypatch.setattr(triton, "multiprocessor_count", lambda: 4)
    shape, primals = _subproblem_problem(ndim, np.float32, num=300)
    g = jnp.ones(shape, np.float32)

    def loss(p):
        return _spread_loss(True, shape, 5, g, *p)

    def hvp(p):
        return jax.jvp(jax.grad(loss), (p,), (p,))

    batched = tuple(jnp.stack([p] * 3) for p in primals)
    for fn, args, footprint in (
        (hvp, (primals,), True),
        (jax.vmap(hvp), (batched,), False),
    ):
        names = {eqn.params["name"] for eqn in _gpu_kernel_eqns(fn, *args)}
        expected = {"spread_vjp_footprint", "spread_vjp_tangent_footprint"}
        assert (expected <= names) == footprint
        assert bool(names & {"spread_vjp", "spread_vjp_tangent"}) == (not footprint)


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_footprint_gathers_take_a_numpy_width(spread_method, ndim):
    """A numpy integer `n_spread` (as `variance_to_nspread` may give) gathers too."""
    shape, primals = _subproblem_problem(ndim, np.float32, num=300)
    g = jnp.ones(shape, np.float32)

    def loss(p):
        return _spread_loss(True, shape, np.int64(5), g, *p)

    jax.block_until_ready(jax.jvp(jax.grad(loss), (primals,), (primals,)))


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_auto_gather_tangent_counts_directions(monkeypatch, ndim):
    """Under "auto", with a 512-point limit, 300 points in two directions (600) gather
    their tangent by the old layout, the gather itself by footprint."""
    _use_spread_method(monkeypatch, "auto")
    monkeypatch.setattr(triton, "multiprocessor_count", lambda: 4)
    shape, primals = _subproblem_problem(ndim, np.float32, num=300)
    g = jnp.ones(shape, np.float32)

    def loss(p):
        return _spread_loss(True, shape, 5, g, *p)

    def hvp(t):
        return jax.jvp(jax.grad(loss), (primals,), (t,))[1]

    tangents = tuple(jnp.stack([p] * 2) for p in primals)
    names = {eqn.params["name"] for eqn in _gpu_kernel_eqns(jax.vmap(hvp), tangents)}
    assert {"spread_vjp_footprint", "spread_vjp_tangent"} <= names
    assert not names & {"spread_vjp", "spread_vjp_tangent_footprint"}


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_auto_spreads_sparse_points_nupts_driven(monkeypatch, ndim):
    """Under "auto", 100 points of width 5 cover the grid fewer than three times: they
    spread nupts-driven; their tangent in two directions covers it more, by
    subproblems (the small-work clause off)."""
    _use_spread_method(monkeypatch, "auto")
    monkeypatch.setattr(_triton, "_SMALL_CELLS_PER_SM", 0)
    shape, primals = _subproblem_problem(ndim, np.float32, num=100)
    g = jnp.ones(shape, np.float32)

    def loss(p):
        return _spread_loss(True, shape, 5, g, *p)

    def hvp(t):
        return jax.jvp(jax.grad(loss), (primals,), (t,))[1]

    tangents = tuple(jnp.stack([p] * 2) for p in primals)
    names = {eqn.params["name"] for eqn in _gpu_kernel_eqns(jax.vmap(hvp), tangents)}
    assert {"spread", "spread_tangent_subproblem_driven"} <= names
    assert not names & {"spread_subproblem_driven", "spread_tangent"}


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_auto_spreads_small_work_per_point(monkeypatch, ndim):
    """Under "auto", 3000 points of width 5 cover the grid many times, but in fewer
    cells than 200 000 per multiprocessor: they spread nupts-driven."""
    _use_spread_method(monkeypatch, "auto")
    shape, primals = _subproblem_problem(ndim, np.float32)
    names = {
        eqn.params["name"]
        for eqn in _gpu_kernel_eqns(
            lambda: triton._spread(shape, primals[:ndim], *primals[ndim:], 5, True)
        )
    }
    assert names == {"spread"}


@requires_gpu
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("jvp", [False, True])
@pytest.mark.parametrize("ndim", [2, 3])
def test_auto_counts_vmapped_point_sets(monkeypatch, ndim, jvp, batched):
    """Under "auto", 1000 points under the small-work clause (twice their cells, one
    multiprocessor) spread, and their tangents, per point; three vmapped sets of them
    by subproblems."""
    _use_spread_method(monkeypatch, "auto")
    monkeypatch.setattr(_triton, "multiprocessor_count", lambda: 1)
    monkeypatch.setattr(_triton, "_SMALL_CELLS_PER_SM", 2 * 1000 * 5**ndim)
    shape, primals = _subproblem_problem(ndim, np.float32, num=1000)
    sizes = dict(zip(("nz", "ny", "nx")[3 - ndim :], shape))
    spread = partial(
        triton.spread_2d if ndim == 2 else triton.spread_3d,
        **sizes,
        n_spread=5,
        use_erf=True,
    )
    if jvp:
        fn = lambda p, t: jax.jvp(spread, p, t)[1]  # noqa: E731
    else:
        fn = lambda *p: spread(*p)  # noqa: E731
    if batched:
        primals = tuple(jnp.stack([p, p, p]) for p in primals)
        fn = jax.vmap(fn)
    args = (primals, primals) if jvp else primals
    names = {eqn.params["name"] for eqn in _gpu_kernel_eqns(fn, *args)}
    per_point = {"spread", "spread_tangent"} if jvp else {"spread"}
    tiled = {f"{n}_subproblem_driven" for n in per_point}
    assert names == (tiled if batched else per_point)


# ── Runs of widths in one call (`spread_gaussians_by_widths`) ─────────────────


def _runs_problem(ndim, dtype, runs, seed=6):
    rng = np.random.default_rng(seed)
    shape = (40, 36) if ndim == 2 else (20, 18, 22)
    m = sum(count for _, count in runs)
    coords = tuple(rng.uniform(-n / 2, n / 2, m) for n in shape[::-1])
    variance = np.concatenate(
        [
            np.full(count, ((w - 1) / 8.0) ** 2) * rng.uniform(0.8, 1, count)
            for w, count in runs
        ]
    )
    primals = (*coords, rng.normal(size=m) + 1, variance, 1.0)
    return shape, tuple(jnp.asarray(p, dtype) for p in primals)


def _runs_loss(enable_triton, shape, runs, g, by_runs, *primals):
    """`sum(g * spread)`, the runs spread in one call or one call per run."""
    *coords, amplitude, variance, pixel_size = primals
    if by_runs:
        out = spread_gaussians_by_widths(
            tuple(coords),
            amplitude,
            variance,
            shape,
            pixel_size=pixel_size,
            runs=runs,
            use_erf=True,
            enable_triton=enable_triton,
        )
        return jnp.sum(g * out)
    total, start = 0.0, 0
    for width, count in runs:
        if count:
            p = (
                *(c[start : start + count] for c in coords),
                amplitude[start : start + count],
            )
            v = variance[start : start + count]
            total = total + _spread_loss(
                enable_triton, shape, width, g, *p, v, pixel_size
            )
        start += count
    return total


_RUNS = ((3, 40), (5, 300), (7, 0), (9, 25))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    "method",
    [
        *(
            pytest.param(m, marks=requires_gpu)
            for m in ("per-point", *TILED_METHODS, "auto")
        ),
        None,
    ],
)
def test_runs_match_one_call_per_run(monkeypatch, method, ndim, dtype):
    """Forward, gradient and HVP; `method` `None`: the pure-JAX backend."""
    if method is not None:
        _use_spread_method(monkeypatch, method)
    enable_triton = method is not None
    shape, primals = _runs_problem(ndim, dtype, _RUNS)
    g = jnp.asarray(np.random.default_rng(7).normal(size=shape), dtype)
    tol = 1e-5 if dtype == np.float32 else 1e-12
    losses = [
        partial(_runs_loss, enable_triton, shape, _RUNS, g, b) for b in (False, True)
    ]
    argnums = tuple(range(len(primals)))
    tangent = tuple(jnp.asarray(0.1 * np.ones_like(p)) for p in primals)
    for transform in (
        lambda f: f,
        lambda f: jax.grad(f, argnums=argnums),
        lambda f: lambda *p: jax.jvp(jax.grad(f, argnums=argnums), p, tangent)[1],
    ):
        expected, actual = (jax.jit(transform(f))(*primals) for f in losses)
        for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            assert _relative_error(np.asarray(a), np.asarray(e)) <= tol


def _primitive_names(fn, *args):
    found = []

    def visit(jaxpr):
        for eqn in jaxpr.eqns:
            found.append(eqn.primitive.name)
            for v in eqn.params.values():
                for sub in v if isinstance(v, (tuple, list)) else (v,):
                    if isinstance(sub, _jax_core.ClosedJaxpr):
                        visit(sub.jaxpr)
                    elif isinstance(sub, _jax_core.Jaxpr):
                        visit(sub)

    visit(jax.make_jaxpr(fn)(*args).jaxpr)
    return found


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("method", TILED_METHODS)
def test_runs_share_one_binning(monkeypatch, method, ndim):
    """Three runs: one sort of the points, a launch per run."""
    _use_spread_method(monkeypatch, method)
    shape, primals = _runs_problem(ndim, np.float32, _RUNS)

    def forward(*p):
        return spread_gaussians_by_widths(
            tuple(p[:ndim]),
            *p[ndim:-1],
            shape,
            pixel_size=p[-1],
            runs=_RUNS,
            use_erf=True,
            enable_triton=True,
        )

    names = _primitive_names(forward, *primals)
    assert names.count("sort") == 1
    assert len(_gpu_kernel_eqns(forward, *primals)) == 3


@requires_gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_auto_counts_vmapped_runs_once(monkeypatch, ndim):
    """Three vmapped sets of runs, spread per point under "auto": each run's choice
    counts three sets, not nine."""
    _use_spread_method(monkeypatch, "auto")
    monkeypatch.setattr(_triton, "_SMALL_CELLS_PER_SM", 10**12)
    counted, choose = [], triton.choose_spread_method

    def spy(*args):
        counted.append(_triton._POINT_SETS.get())
        return choose(*args)

    monkeypatch.setattr(triton, "choose_spread_method", spy)
    shape, primals = _runs_problem(ndim, np.float32, _RUNS)
    primals = tuple(jnp.stack([p, p, p]) for p in primals)

    def forward(*p):
        return spread_gaussians_by_widths(
            tuple(p[:ndim]),
            *p[ndim:-1],
            shape,
            pixel_size=p[-1],
            runs=_RUNS,
            use_erf=True,
            enable_triton=True,
        )

    jax.make_jaxpr(jax.vmap(forward))(*primals)
    assert max(counted) == 3


@pytest.mark.parametrize("hashed", [False, True])
def test_binning_order_within_a_bin(hashed):
    """A hashed run visits a bin's points in hashed order, so neighbours in the input
    (an atom's gaussians) rarely share a warp's shared-memory atomics; else in the
    input order."""
    folded = jnp.concatenate([jnp.full((40, 2), 1.5), jnp.full((24, 2), 40.5)])
    perm, (sub_bin, _, sub_n) = _triton._bin_points(
        folded, [(64, (32, 32), (2, 2), hashed)]
    )
    perm = np.asarray(perm)
    np.testing.assert_array_equal(np.sort(perm[:40]), np.arange(40))
    np.testing.assert_array_equal(np.sort(perm[40:]), np.arange(40, 64))
    np.testing.assert_array_equal(np.asarray(sub_n)[np.asarray(sub_bin) == 3][0], 24)
    assert np.array_equal(perm, np.arange(64)) == (not hashed)


def _binning_plans(monkeypatch, fn):
    """The plans `_bin_points` gets when `fn()` is traced."""
    plans, bin_points = [], _triton._bin_points
    monkeypatch.setattr(
        _triton, "_bin_points", lambda f, p: plans.append(p) or bin_points(f, p)
    )
    jax.make_jaxpr(fn)()
    return plans


@requires_gpu
@pytest.mark.parametrize(
    "method, hashed", [("tiled-per-point", True), ("tiled-per-cell", False)]
)
def test_tiled_per_point_hashes_gaussians_bins(monkeypatch, method, hashed):
    """An atom's gaussians share a position: tiled-per-point visits a bin's points in
    hashed order; tiled-per-cell, free of shared-memory atomics, as given."""
    _use_spread_method(monkeypatch, method)
    shape, primals = _subproblem_problem(2, np.float32)
    plans = _binning_plans(
        monkeypatch, lambda: triton._spread(shape, primals[:2], *primals[2:], 5, True)
    )
    assert [plan[3] for plan in plans[0]] == [hashed]


# ── Choosing the method (`CRYOJAX_SCATTER_METHOD="auto"`) ───────────────────────


@pytest.fixture
def gluon(monkeypatch):
    """`choose_spread_method` with 99 KB of shared memory per block and the Gluon
    probe's error `gluon.error`."""
    if _triton.triton is None:
        pytest.skip("Triton is not installed")
    state = types.SimpleNamespace(error=None)
    monkeypatch.setattr(_triton, "_shared_memory_limit", lambda: 99 * 1024)
    monkeypatch.setattr(_triton, "_probe_gluon", lambda: state.error)
    _triton._warn_gluon_failed.cache_clear()
    yield state
    _triton._warn_gluon_failed.cache_clear()


@pytest.mark.parametrize(
    "shape, width, dtype, expected",
    [
        ((64, 64), 6, "float32", "subproblem-driven"),
        ((64, 64), 17, "float32", "output-driven"),
        ((16, 16, 16), 6, "float64", "subproblem-driven"),
        ((16, 16, 16), 7, "float32", "output-driven"),
        ((16, 16, 16), 33, "float32", None),
    ],
)
def test_auto_spread_method(gluon, shape, width, dtype, expected):
    """Output-driven from `width ** d >= 256`, nupts-driven (`None`) when no tile
    fits."""
    assert _triton.choose_spread_method("auto", shape, width, dtype) == expected


@pytest.mark.parametrize(
    "shape, width, cells, expected",
    [
        ((64, 64), 6, 3 * 64**2 - 1, None),
        ((64, 64), 6, 3 * 64**2, "subproblem-driven"),
        ((16, 16, 16), 7, 1, "output-driven"),
    ],
)
def test_auto_spread_method_of_sparse_points(
    gluon, monkeypatch, shape, width, cells, expected
):
    """Nupts-driven (`None`) while the footprints' `cells` cover the grid fewer than
    three times, unless one footprint fills a block."""
    monkeypatch.setattr(_triton, "_SMALL_CELLS_PER_SM", 0)
    method = _triton.choose_spread_method("auto", shape, width, "float32", cells)
    assert method == expected


@pytest.mark.parametrize(
    "shape, width, cells, sets, expected",
    [
        ((64, 64), 6, 200_000 - 1, 1, None),
        ((64, 64), 6, 200_000, 1, "subproblem-driven"),
        ((64, 64), 6, 100_000, 2, "subproblem-driven"),
        ((64, 64), 6, 3 * 64**2 - 1, 100, None),
        ((16, 16, 16), 7, 1, 1, "output-driven"),
    ],
)
def test_auto_spread_method_of_small_work(
    gluon, monkeypatch, shape, width, cells, sets, expected
):
    """Nupts-driven (`None`) below 200 000 cells per multiprocessor (here one), the
    vmapped point sets counted, or while one set's cells cover the grid fewer than three
    times (each set has its own grid), unless one footprint fills a block."""
    monkeypatch.setattr(_triton, "multiprocessor_count", lambda: 1)
    with _triton.counting_point_sets(sets):
        method = _triton.choose_spread_method("auto", shape, width, "float32", cells)
    assert method == expected


def test_explicit_spread_method_without_a_tile_raises(gluon, monkeypatch):
    monkeypatch.setenv("CRYOJAX_SCATTER_METHOD", "3")
    with pytest.raises(ValueError, match=r'=3 \("tiled-per-cell"\) cannot spread a 3D'):
        _triton.choose_spread_method("tiled-per-cell", (16, 16, 16), 33, "float32")


def test_gluon_failure_warns_once_under_auto(gluon):
    gluon.error = AttributeError("no atomic_scatter_add")
    with pytest.warns(UserWarning, match="AttributeError: no atomic_scatter_add") as w:
        assert _triton.choose_spread_method("auto", (64, 64), 6, "float32") is None
        assert _triton.choose_spread_method("auto", (64, 64), 17, "float32") is None
    assert len(w) == 1


def test_gluon_failure_raises_for_explicit_method(gluon):
    gluon.error = AttributeError("no atomic_scatter_add")
    with pytest.raises(RuntimeError, match="could not build") as info:
        _triton.choose_spread_method("tiled-per-point", (64, 64), 6, "float32")
    assert info.value.__cause__ is gluon.error


@requires_gpu
def test_gluon_probe_compiles():
    assert _triton._probe_gluon() is None


# ── Under `shard_map` ────────────────────────────────────────────────────────


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    "enable_triton",
    [
        False,
        pytest.param({"bwd": True}, marks=requires_gpu),
        pytest.param(True, marks=requires_gpu),
    ],
)
def test_gradients_under_shard_map_match_unsharded(spread_method, ndim, enable_triton):
    """A batch of point sets split over every device, the amplitudes, variance and
    pixel size shared, with `check_vma=True`: the shared inputs' cotangents are summed
    over the devices, as JAX's own transpose of a shared input does."""
    n_devices = jax.device_count()
    mesh = jax.make_mesh((n_devices,), ("d",))
    rng = np.random.default_rng(0)
    shape = (40, 36) if ndim == 2 else (24, 20, 16)
    m = 150
    positions = jnp.asarray(rng.uniform(-8, 8, (2 * n_devices, ndim, m)))
    amplitude = jnp.asarray(rng.uniform(0.5, 1.5, m))
    variance, pixel_size = jnp.asarray(1.7), jnp.asarray(1.1)
    spread = spread_gaussians_2d if ndim == 2 else spread_gaussians_3d
    size = "pixel_size" if ndim == 2 else "voxel_size"

    def image(shared, xyz):
        amplitude, variance, pixel_size = shared
        return spread(
            *xyz,
            amplitude,
            variance,
            shape,
            **{size: pixel_size},
            n_spread=5,
            enable_triton=enable_triton,
        )

    def loss(shared, positions):
        return jnp.sum(jax.vmap(image, in_axes=(None, 0))(shared, positions) ** 2)

    def sharded_loss(shared, positions):
        local = jax.shard_map(
            lambda s, p: jax.lax.psum(loss(s, p), "d"),
            mesh=mesh,
            in_specs=(P(), P("d")),
            out_specs=P(),
            check_vma=True,
        )
        return local(shared, positions)

    shared = (amplitude, variance, pixel_size)
    expected = jax.jit(jax.grad(loss, argnums=(0, 1)))(shared, positions)
    shared_on_mesh = jax.device_put(shared, NamedSharding(mesh, P()))
    positions_on_mesh = jax.device_put(positions, NamedSharding(mesh, P("d")))
    actual = jax.jit(jax.grad(sharded_loss, argnums=(0, 1)))(
        shared_on_mesh, positions_on_mesh
    )
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(a, e, rtol=1e-10, atol=1e-10 * np.abs(e).max())
