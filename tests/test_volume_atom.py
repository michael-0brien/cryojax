"""Tests for atom-based volume representations and their integrators/render fns.

Covers GaussianMixtureVolume and GaussianFourierVolume, with their associated
AbstractVolumeIntegrators (GaussianMixtureProjection, GaussianFourierProjection)
and AbstractVolumeRenderFns (GaussianMixtureRenderFn, GaussianFourierRenderFn).

Tests demand precise numerical agreement between implementations and between
the two NUFFT backends (native and jax-finufft).
"""

import contextlib
import itertools
import warnings

import cryojax.ndimage as im
import cryojax.simulator as cxs
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cryojax.atom_util import split_atoms_by_element
from cryojax.constants import (
    PengScatteringFactorParameters,
    b_factor_to_variance,
    check_atomic_numbers_supported,
)
from cryojax.ndimage import make_coordinate_grid
from cryojax.ndimage._internal import n_spread_per_variance
from cryojax.ndimage._nufft import api as _nufft
from cryojax.simulator._volume.gaussian_mixture import _plan_n_spread
from cryojax.simulator._volume.internal import make_frequencies_1d
from jaxtyping import Array


# `tests/conftest.py` also does this, but the precise numerical agreement
# checks below need float64 even if this module is imported/run standalone,
# without pytest loading `conftest.py` first.
jax.config.update("jax_enable_x64", True)


try:
    import jax_finufft as jnufft
except ModuleNotFoundError:
    jnufft = None

_skip_without_jax_finufft = pytest.mark.skipif(
    jnufft is None, reason="jax-finufft not installed"
)
_backends = pytest.mark.parametrize(
    "backend", ["native", pytest.param("jax-finufft", marks=_skip_without_jax_finufft)]
)


# ── fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def toy_gaussian_cloud():
    atom_positions = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    num_atoms = atom_positions.shape[0]
    ff_a = jnp.array(num_atoms * [[1.0, 0.5]])
    ff_b = jnp.array(num_atoms * [[0.3, 0.2]])
    n_voxels_per_side = (128, 128, 128)
    voxel_size = 0.05
    return (atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size)


# ── JIT helpers ───────────────────────────────────────────────────────────────


@eqx.filter_jit
def compute_projection(
    volume: cxs.AbstractVolumeRepresentation,
    integrator: cxs.AbstractVolumeIntegrator,
    image_config: cxs.BasicImageConfig,
) -> Array:
    fourier_projection = integrator.integrate(
        volume, image_config, outputs_real_space=False
    )
    return im.crop_to_shape(
        jnp.fft.irfftn(fourier_projection, s=image_config.padded_shape),
        image_config.shape,
    )


@eqx.filter_jit
def compute_projection_at_pose(
    volume: cxs.AbstractVolumeRepresentation,
    integrator: cxs.AbstractVolumeIntegrator,
    pose: cxs.AbstractPose,
    image_config: cxs.BasicImageConfig,
) -> Array:
    rotated_volume = volume.rotate_to_pose(pose)
    fourier_projection = integrator.integrate(
        rotated_volume, image_config, outputs_real_space=False
    )
    return im.crop_to_shape(
        jnp.fft.irfftn(
            pose.translate_fft(
                fourier_projection,
                image_config.padded_shape,
                image_config.pixel_size,
            ),
            s=image_config.padded_shape,
        ),
        image_config.shape,
    )


# ── tabulated volume loading ──────────────────────────────────────────────────


@pytest.mark.parametrize("tabulation", ("peng",))
def test_load_atom_volume(tabulation, sample_pdb_path: str):
    import pathlib

    import mmdf

    atom_volume = cxs.load_tabulated_volume(
        sample_pdb_path,
        output_type=cxs.GaussianFourierVolume,
        tabulation=tabulation,
    )
    assert isinstance(atom_volume, cxs.GaussianFourierVolume)
    if tabulation == "peng":
        atom_volume = cxs.load_tabulated_volume(
            sample_pdb_path,
            output_type=cxs.GaussianMixtureVolume,
            tabulation=tabulation,
        )
        assert isinstance(atom_volume, cxs.GaussianMixtureVolume)
    else:
        with pytest.raises(ValueError):
            cxs.load_tabulated_volume(
                sample_pdb_path,
                output_type=cxs.GaussianMixtureVolume,
                tabulation=tabulation,
            )
    atom_data = mmdf.read(pathlib.Path(sample_pdb_path))
    atom_volume = cxs.load_tabulated_volume(
        atom_data,
        output_type=cxs.GaussianFourierVolume,
        tabulation=tabulation,
    )
    assert isinstance(atom_volume, cxs.GaussianFourierVolume)


@pytest.fixture
def partially_occupied_atom_data(sample_pdb_path):
    import pathlib

    import mmdf

    atom_data = mmdf.read(pathlib.Path(sample_pdb_path))
    atom_data["occupancy"] = np.random.default_rng(0).uniform(size=len(atom_data))
    return atom_data


def test_load_tabulated_volume_ignores_occupancies_by_default(
    pdb_info, partially_occupied_atom_data
):
    _, atomic_numbers, _ = pdb_info
    volume = cxs.load_tabulated_volume(
        partially_occupied_atom_data, output_type=cxs.GaussianMixtureVolume
    )
    np.testing.assert_allclose(
        volume.amplitudes, PengScatteringFactorParameters(atomic_numbers).a
    )


def test_load_tabulated_volume_weights_by_occupancy_when_asked(
    pdb_info, partially_occupied_atom_data
):
    _, atomic_numbers, _ = pdb_info
    occupancies = partially_occupied_atom_data["occupancy"].to_numpy()
    volume = cxs.load_tabulated_volume(
        partially_occupied_atom_data,
        output_type=cxs.GaussianMixtureVolume,
        include_occupancies=True,
    )
    np.testing.assert_allclose(
        volume.amplitudes,
        PengScatteringFactorParameters(atomic_numbers).a * occupancies[:, None],
    )


def test_load_tabulated_volume_rejects_all_zero_occupancies(sample_waterbox_pdb):
    with pytest.raises(ValueError, match="occupancies"):
        cxs.load_tabulated_volume(
            sample_waterbox_pdb,
            output_type=cxs.GaussianMixtureVolume,
            include_occupancies=True,
        )


def test_load_tabulated_volume_fourier_rejects_occupancies(sample_pdb_path):
    with pytest.raises(ValueError, match="include_occupancies"):
        cxs.load_tabulated_volume(
            sample_pdb_path,
            output_type=cxs.GaussianFourierVolume,
            include_occupancies=True,
        )


# ── scattering factor parameters ──────────────────────────────────────────────


def test_scattering_factor_parameters_correct(peng_parameters_path):
    from cryojax.constants._scattering_factor_parameters import _SUPPORTED_ATOMIC_NUMBERS

    atomic_numbers = np.asarray(_SUPPORTED_ATOMIC_NUMBERS)

    params = PengScatteringFactorParameters(atomic_numbers)
    a1, b1 = params.a, params.b
    peng_table = np.load(peng_parameters_path)
    a2, b2 = peng_table[:, atomic_numbers, :]
    np.testing.assert_equal(a1, a2)
    np.testing.assert_equal(b1, b2)


def test_invalid_atomic_numbers():
    bad_nan = np.asarray([2, 6])
    params_nan = PengScatteringFactorParameters(bad_nan)
    assert np.any(np.isnan(params_nan.a))
    assert np.any(np.isnan(params_nan.b))
    bad_oob = np.asarray([1, 31])
    with pytest.raises(IndexError):
        PengScatteringFactorParameters(bad_oob)
    with pytest.raises(ValueError):
        check_atomic_numbers_supported(bad_nan)
    with pytest.raises(ValueError):
        check_atomic_numbers_supported(bad_oob)


# ── GaussianMixtureVolume shape ───────────────────────────────────────────────


def test_gmm_shape():
    n_atoms, n_gaussians = 10, 2
    pos = np.zeros((n_atoms, 3))
    make_gmm = lambda amp, var: cxs.GaussianMixtureVolume(pos, amp, var)
    gmm = make_gmm(1.0, 1.0)
    assert gmm.variances.shape == gmm.amplitudes.shape == (n_atoms, 1)
    gmm = make_gmm(np.ones((n_atoms,)), np.ones((n_atoms,)))
    assert gmm.variances.shape == gmm.amplitudes.shape == (n_atoms, 1)
    gmm = make_gmm(np.ones((n_atoms, n_gaussians)), np.ones((n_atoms, n_gaussians)))
    assert gmm.variances.shape == gmm.amplitudes.shape == (n_atoms, n_gaussians)
    gmm1, gmm2 = (
        make_gmm(1.0, np.ones((n_atoms,))),
        make_gmm(np.ones((n_atoms,)), 1.0),
    )
    assert (
        gmm1.variances.shape
        == gmm1.amplitudes.shape
        == gmm2.variances.shape
        == gmm2.amplitudes.shape
        == (n_atoms, 1)
    )
    gmm1, gmm2 = (
        make_gmm(1.0, np.ones((n_atoms, n_gaussians))),
        make_gmm(np.ones((n_atoms, n_gaussians)), 1.0),
    )
    assert (
        gmm1.variances.shape
        == gmm1.amplitudes.shape
        == gmm2.variances.shape
        == gmm2.amplitudes.shape
        == (n_atoms, n_gaussians)
    )
    gmm1, gmm2 = (
        make_gmm(np.asarray(1.0), np.ones((n_atoms, n_gaussians))),
        make_gmm(np.ones((n_atoms, n_gaussians)), np.asarray(1.0)),
    )
    assert (
        gmm1.variances.shape
        == gmm1.amplitudes.shape
        == gmm2.variances.shape
        == gmm2.amplitudes.shape
        == (n_atoms, n_gaussians)
    )
    gmm1, gmm2 = (
        make_gmm(np.ones((n_atoms,)), np.ones((n_atoms, n_gaussians))),
        make_gmm(np.ones((n_atoms, n_gaussians)), np.ones((n_atoms,))),
    )
    assert (
        gmm1.variances.shape
        == gmm1.amplitudes.shape
        == gmm2.variances.shape
        == gmm2.amplitudes.shape
        == (n_atoms, n_gaussians)
    )


# ── GaussianMixtureProjection integrator ─────────────────────────────────────


@pytest.mark.parametrize("shape", ((64, 64), (63, 63), (63, 64), (64, 63)))
def test_gmm_integrator_shape(sample_pdb_path, shape):
    atom_volume = cxs.load_tabulated_volume(
        sample_pdb_path,
        output_type=cxs.GaussianMixtureVolume,
        include_b_factors=True,
        selection_string="not element H",
    )
    pixel_size = 0.5
    integrator = cxs.GaussianMixtureProjection(shape=(2 * shape[0], 2 * shape[1]))
    image_config = cxs.BasicImageConfig(
        shape=shape, pixel_size=pixel_size, voltage_in_kilovolts=300.0
    )
    result = integrator.integrate(atom_volume, image_config, outputs_real_space=False)
    assert result.shape == (shape[0], shape[1] // 2 + 1)


class TestIntegrateGMMToPixels:
    @pytest.mark.parametrize("largest_atom", range(0, 3))
    def test_maxima_are_in_right_positions(self, toy_gaussian_cloud, largest_atom):
        """Maxima of the projection must be at the correct atom positions."""
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        n_pixels_per_side = n_voxels_per_side[:2]
        ff_a = ff_a.at[largest_atom].add(1.0)
        coordinate_grid = make_coordinate_grid(n_pixels_per_side, voxel_size)

        atomic_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2)
        )
        image_config = cxs.BasicImageConfig(
            shape=n_pixels_per_side,
            pixel_size=voxel_size,
            voltage_in_kilovolts=300.0,
        )
        integrator = cxs.GaussianMixtureProjection()
        projection = jnp.fft.irfftn(integrator.integrate(atomic_volume, image_config))

        maximum_index = jnp.argmax(projection)
        maximum_position = coordinate_grid.reshape(-1, 2)[maximum_index]
        assert jnp.allclose(maximum_position, atom_positions[largest_atom][:2])

    def test_integral_is_correct(self, toy_gaussian_cloud):
        """Integral of the projection must equal the sum of amplitudes."""
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        n_pixels_per_side = n_voxels_per_side[:2]

        atomic_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2)
        )
        image_config = cxs.BasicImageConfig(
            shape=n_pixels_per_side,
            pixel_size=voxel_size,
            voltage_in_kilovolts=300.0,
        )
        integrator = cxs.GaussianMixtureProjection()
        projection = jnp.fft.irfftn(integrator.integrate(atomic_volume, image_config))

        integral = jnp.sum(projection) * voxel_size**2
        assert jnp.isclose(integral, jnp.sum(ff_a))


class TestIntegrateGMMToPixelsWithSpreadingBackend:
    """Same checks as `TestIntegrateGMMToPixels`, but for `n_spread is not None`,
    which routes through the `common.spread_2d` spreading backend instead of
    the dense gaussian-integral backend.
    """

    @pytest.mark.parametrize(
        "sampling_mode, n_spread",
        # `point` spreads on a twice-finer grid
        (("average", 11), ("point", 21)),
    )
    @pytest.mark.parametrize("largest_atom", range(0, 3))
    def test_maxima_are_in_right_positions(
        self, toy_gaussian_cloud, largest_atom, sampling_mode, n_spread
    ):
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        n_pixels_per_side = n_voxels_per_side[:2]
        ff_a = ff_a.at[largest_atom].add(1.0)
        coordinate_grid = make_coordinate_grid(n_pixels_per_side, voxel_size)

        atomic_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2)
        )
        image_config = cxs.BasicImageConfig(
            shape=n_pixels_per_side,
            pixel_size=voxel_size,
            voltage_in_kilovolts=300.0,
        )
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode=sampling_mode,
            n_spread=n_spread,
            upsample_factor=2,
        )
        projection = jnp.fft.irfftn(integrator.integrate(atomic_volume, image_config))

        maximum_index = jnp.argmax(projection)
        maximum_position = coordinate_grid.reshape(-1, 2)[maximum_index]
        assert jnp.allclose(maximum_position, atom_positions[largest_atom][:2])

    @pytest.mark.parametrize(
        "sampling_mode, n_spread",
        # `point` spreads on a twice-finer grid
        (("average", 11), ("point", 21)),
    )
    def test_integral_is_correct(self, toy_gaussian_cloud, sampling_mode, n_spread):
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        n_pixels_per_side = n_voxels_per_side[:2]

        atomic_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2)
        )
        image_config = cxs.BasicImageConfig(
            shape=n_pixels_per_side,
            pixel_size=voxel_size,
            voltage_in_kilovolts=300.0,
        )
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode=sampling_mode,
            n_spread=n_spread,
            upsample_factor=2,
        )
        projection = jnp.fft.irfftn(integrator.integrate(atomic_volume, image_config))

        integral = jnp.sum(projection) * voxel_size**2
        assert jnp.isclose(integral, jnp.sum(ff_a), atol=1e-4)

    @pytest.mark.parametrize(
        "sampling_mode, n_spread",
        # `point` spreads on a twice-finer grid
        (("average", 13), ("point", 25)),
    )
    def test_agrees_with_dense_backend(self, toy_gaussian_cloud, sampling_mode, n_spread):
        """The spreading backend (`n_spread` set) should closely agree with the
        dense gaussian-integral backend (`n_spread=None`) for a high `n_spread`.
        """
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        n_pixels_per_side = n_voxels_per_side[:2]

        atomic_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2)
        )
        image_config = cxs.BasicImageConfig(
            shape=n_pixels_per_side,
            pixel_size=voxel_size,
            voltage_in_kilovolts=300.0,
        )
        dense_integrator = cxs.GaussianMixtureProjection(
            sampling_mode=sampling_mode, upsample_factor=2
        )
        spread_integrator = cxs.GaussianMixtureProjection(
            sampling_mode=sampling_mode,
            n_spread=n_spread,
            upsample_factor=2,
        )
        dense_projection = dense_integrator.integrate(
            atomic_volume, image_config, outputs_real_space=True
        )
        spread_projection = spread_integrator.integrate(
            atomic_volume, image_config, outputs_real_space=True
        )

        assert jnp.allclose(dense_projection, spread_projection, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize(
        "sampling_mode, n_spread",
        # `point` spreads on a twice-finer grid
        (("average", 11), ("point", 21)),
    )
    def test_gradients_are_finite(self, toy_gaussian_cloud, sampling_mode, n_spread):
        """Gradients through the spreading backend w.r.t. positions,
        amplitudes, and variances must be finite (regression check for the
        custom VJP rule)."""
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        n_pixels_per_side = n_voxels_per_side[:2]
        image_config = cxs.BasicImageConfig(
            shape=n_pixels_per_side,
            pixel_size=voxel_size,
            voltage_in_kilovolts=300.0,
        )
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode=sampling_mode,
            n_spread=n_spread,
            upsample_factor=2,
        )

        def loss(positions, amplitudes, variances):
            volume = cxs.GaussianMixtureVolume(positions, amplitudes, variances)
            projection = integrator.integrate(volume, image_config)
            return jnp.sum(jnp.abs(projection) ** 2)

        grads = jax.grad(loss, argnums=(0, 1, 2))(
            atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2)
        )
        for g in grads:
            assert jnp.all(jnp.isfinite(g))

    @pytest.mark.parametrize(
        "sampling_mode, n_spread",
        # `point` spreads on a twice-finer grid
        (("average", 13), ("point", 25)),
    )
    def test_gradients_agree_with_dense_backend(
        self, toy_gaussian_cloud, sampling_mode, n_spread
    ):
        """Gradients through the spreading backend (`n_spread` set) should
        closely agree with gradients through the dense gaussian-integral
        backend (`n_spread=None`) for a high `n_spread`."""
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        n_pixels_per_side = n_voxels_per_side[:2]
        image_config = cxs.BasicImageConfig(
            shape=n_pixels_per_side,
            pixel_size=voxel_size,
            voltage_in_kilovolts=300.0,
        )
        dense_integrator = cxs.GaussianMixtureProjection(
            sampling_mode=sampling_mode, upsample_factor=2
        )
        spread_integrator = cxs.GaussianMixtureProjection(
            sampling_mode=sampling_mode,
            n_spread=n_spread,
            upsample_factor=2,
        )

        def make_loss(integrator):
            def loss(positions, amplitudes, variances):
                volume = cxs.GaussianMixtureVolume(positions, amplitudes, variances)
                projection = integrator.integrate(volume, image_config)
                return jnp.sum(jnp.abs(projection) ** 2)

            return loss

        args = (atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2))
        dense_grads = jax.grad(make_loss(dense_integrator), argnums=(0, 1, 2))(*args)
        spread_grads = jax.grad(make_loss(spread_integrator), argnums=(0, 1, 2))(*args)
        for g_dense, g_spread in zip(dense_grads, spread_grads):
            assert jnp.allclose(g_dense, g_spread, atol=1e-4, rtol=1e-4)


# ── GaussianMixtureRenderFn ───────────────────────────────────────────────────


class TestRenderGMMToVoxels:
    @pytest.mark.parametrize("largest_atom", range(0, 3))
    def test_maxima_are_in_right_positions(self, toy_gaussian_cloud, largest_atom):
        """Maxima of the rendered voxel grid must be at the correct positions."""
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        ff_a = ff_a.at[largest_atom].add(1.0)

        gmm_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8 * jnp.pi**2)
        )
        render_fn = cxs.GaussianMixtureRenderFn(n_voxels_per_side, voxel_size)
        real_voxel_grid = render_fn(gmm_volume)
        coordinate_grid = make_coordinate_grid(n_voxels_per_side, voxel_size)

        maximum_index = jnp.argmax(real_voxel_grid)
        maximum_position = coordinate_grid.reshape(-1, 3)[maximum_index]
        assert jnp.allclose(maximum_position, atom_positions[largest_atom])

    def test_integral_is_correct(self, toy_gaussian_cloud):
        """Integral of the rendered voxel grid must equal the sum of amplitudes."""
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud

        gmm_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8 * jnp.pi**2)
        )
        render_fn = cxs.GaussianMixtureRenderFn(n_voxels_per_side, voxel_size)
        real_voxel_grid = render_fn(gmm_volume)

        integral = jnp.sum(real_voxel_grid) * voxel_size**3
        assert jnp.isclose(integral, jnp.sum(ff_a))


class TestRenderGMMToVoxelsWithSpreadingBackend:
    """Same checks as `TestRenderGMMToVoxels`, but for `n_spread is not None`, which
    routes through the `common.spread_3d` spreading backend instead of the
    dense gaussian-integral backend.
    """

    @pytest.mark.parametrize("largest_atom", range(0, 3))
    def test_maxima_are_in_right_positions(self, toy_gaussian_cloud, largest_atom):
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        ff_a = ff_a.at[largest_atom].add(1.0)

        gmm_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8 * jnp.pi**2)
        )
        render_fn = cxs.GaussianMixtureRenderFn(
            n_voxels_per_side, voxel_size, n_spread=11
        )
        real_voxel_grid = render_fn(gmm_volume)
        coordinate_grid = make_coordinate_grid(n_voxels_per_side, voxel_size)

        maximum_index = jnp.argmax(real_voxel_grid)
        maximum_position = coordinate_grid.reshape(-1, 3)[maximum_index]
        assert jnp.allclose(maximum_position, atom_positions[largest_atom])

    def test_integral_is_correct(self, toy_gaussian_cloud):
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud

        gmm_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8 * jnp.pi**2)
        )
        render_fn = cxs.GaussianMixtureRenderFn(
            n_voxels_per_side, voxel_size, n_spread=11
        )
        real_voxel_grid = render_fn(gmm_volume)

        integral = jnp.sum(real_voxel_grid) * voxel_size**3
        assert jnp.isclose(integral, jnp.sum(ff_a), atol=1e-4)

    def test_agrees_with_dense_backend(self, toy_gaussian_cloud):
        """The spreading backend (`n_spread` set) should closely agree with the
        dense gaussian-integral backend (`n_spread=None`) for a high `n_spread`.
        """
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud

        gmm_volume = cxs.GaussianMixtureVolume(
            atom_positions, ff_a, ff_b / (8 * jnp.pi**2)
        )
        dense_render_fn = cxs.GaussianMixtureRenderFn(n_voxels_per_side, voxel_size)
        spread_render_fn = cxs.GaussianMixtureRenderFn(
            n_voxels_per_side, voxel_size, n_spread=13
        )
        dense_voxel_grid = dense_render_fn(gmm_volume)
        spread_voxel_grid = spread_render_fn(gmm_volume)

        assert jnp.allclose(dense_voxel_grid, spread_voxel_grid, atol=1e-4, rtol=1e-4)

    def test_gradients_are_finite(self, toy_gaussian_cloud):
        """Gradients through the spreading backend w.r.t. positions,
        amplitudes, and variances must be finite (regression check for the
        custom VJP rule)."""
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        render_fn = cxs.GaussianMixtureRenderFn(
            n_voxels_per_side, voxel_size, n_spread=11
        )

        def loss(positions, amplitudes, variances):
            volume = cxs.GaussianMixtureVolume(positions, amplitudes, variances)
            real_voxel_grid = render_fn(volume)
            return jnp.sum(real_voxel_grid**2)

        grads = jax.grad(loss, argnums=(0, 1, 2))(
            atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2)
        )
        for g in grads:
            assert jnp.all(jnp.isfinite(g))

    def test_gradients_agree_with_dense_backend(self, toy_gaussian_cloud):
        """Gradients through the spreading backend (`n_spread` set) should
        closely agree with gradients through the dense gaussian-integral
        backend (`n_spread=None`) for a high `n_spread`."""
        atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
        dense_render_fn = cxs.GaussianMixtureRenderFn(n_voxels_per_side, voxel_size)
        spread_render_fn = cxs.GaussianMixtureRenderFn(
            n_voxels_per_side, voxel_size, n_spread=13
        )

        def make_loss(render_fn):
            def loss(positions, amplitudes, variances):
                volume = cxs.GaussianMixtureVolume(positions, amplitudes, variances)
                real_voxel_grid = render_fn(volume)
                return jnp.sum(real_voxel_grid**2)

            return loss

        args = (atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2))
        dense_grads = jax.grad(make_loss(dense_render_fn), argnums=(0, 1, 2))(*args)
        spread_grads = jax.grad(make_loss(spread_render_fn), argnums=(0, 1, 2))(*args)
        for g_dense, g_spread in zip(dense_grads, spread_grads):
            assert jnp.allclose(g_dense, g_spread, atol=1e-4, rtol=1e-4)


# ── GaussianMixture*: n_batches agreement (dense and spread backends) ────────


@pytest.mark.parametrize("n_batches", (1, 2, 3))
@pytest.mark.parametrize("n_spread", (None, 9))
def test_gmm_projection_n_batches_agreement(toy_gaussian_cloud, n_spread, n_batches):
    atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
    n_pixels_per_side = n_voxels_per_side[:2]

    atomic_volume = cxs.GaussianMixtureVolume(
        atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2)
    )
    image_config = cxs.BasicImageConfig(
        shape=n_pixels_per_side, pixel_size=voxel_size, voltage_in_kilovolts=300.0
    )
    reference = cxs.GaussianMixtureProjection(n_spread=n_spread).integrate(
        atomic_volume, image_config, outputs_real_space=True
    )
    batched = cxs.GaussianMixtureProjection(
        n_spread=n_spread, n_batches=n_batches
    ).integrate(atomic_volume, image_config, outputs_real_space=True)
    assert jnp.allclose(reference, batched, atol=1e-6)


@pytest.mark.parametrize("n_batches", (1, 2, 3))
@pytest.mark.parametrize("n_spread", (None, 9))
def test_gmm_render_n_batches_agreement(toy_gaussian_cloud, n_spread, n_batches):
    atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud

    gmm_volume = cxs.GaussianMixtureVolume(atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2))
    reference = cxs.GaussianMixtureRenderFn(
        n_voxels_per_side, voxel_size, n_spread=n_spread
    )(gmm_volume)
    batched = cxs.GaussianMixtureRenderFn(
        n_voxels_per_side, voxel_size, n_spread=n_spread, n_batches=n_batches
    )(gmm_volume)
    assert jnp.allclose(reference, batched, atol=1e-6)


# ── explicit center-of-box parity check (even and odd grid sizes) ───────────
#
# `toy_gaussian_cloud` only exercises a fixed, even grid (128), so none of the
# tests above actually verify the real-space-center-at-index-N//2 convention
# (see `common.normalize_positions_to_grid`) for odd `N`. These tests check,
# directly (not via cross-backend agreement, which could hide a shared bug),
# that a single atom at the origin peaks at grid index `N // 2` for both
# parities, across the dense and spreading backends of both volume types.


@pytest.mark.parametrize("n", (10, 11))
@pytest.mark.parametrize("n_spread", (None, 9))
def test_gmm_projection_peak_at_box_center(n, n_spread):
    shape = (n, n)
    pixel_size = 1.0
    volume = cxs.GaussianMixtureVolume(np.zeros((1, 3)), amplitudes=1.0, variances=0.1)
    image_config = cxs.BasicImageConfig(shape, pixel_size, voltage_in_kilovolts=300.0)
    integrator = cxs.GaussianMixtureProjection(sampling_mode="point", n_spread=n_spread)
    projection = integrator.integrate(volume, image_config, outputs_real_space=True)
    peak_index = tuple(int(i) for i in jnp.unravel_index(jnp.argmax(projection), shape))
    assert peak_index == (n // 2, n // 2)


@pytest.mark.parametrize("n", (10, 11))
@pytest.mark.parametrize("n_spread", (None, 9))
def test_gmm_render_peak_at_box_center(n, n_spread):
    shape = (n, n, n)
    voxel_size = 1.0
    volume = cxs.GaussianMixtureVolume(np.zeros((1, 3)), amplitudes=1.0, variances=0.1)
    render_fn = cxs.GaussianMixtureRenderFn(shape, voxel_size, n_spread=n_spread)
    real_voxel_grid = render_fn(volume)
    peak_index = tuple(
        int(i) for i in jnp.unravel_index(jnp.argmax(real_voxel_grid), shape)
    )
    assert peak_index == (n // 2, n // 2, n // 2)


# ── GaussianFourierVolume: bad instantiation ──────────────────────────────────


def test_fft_atom_bad_instantiation():
    with pytest.raises(ValueError):
        _ = cxs.GaussianFourierVolume(
            positions=np.zeros((10, 3)),
            kernel_fns=(im.FourierGaussian(),),
        )


def test_fft_atom_amplitudes_default_to_ones():
    positions = (np.zeros((3, 3)), np.zeros((2, 3)))
    volume = cxs.GaussianFourierVolume(
        positions, (im.FourierGaussian(), im.FourierGaussian())
    )
    assert [a.shape for a in volume.amplitudes] == [(3,), (2,)]
    assert all(isinstance(a, np.ndarray) and np.all(a == 1.0) for a in volume.amplitudes)


@pytest.mark.parametrize(
    "amplitudes",
    (
        (np.ones(3),),  # tree structure differs from positions
        (np.ones(3), np.ones(3)),  # second type has 2 positions
        (np.ones((3, 1)), np.ones(2)),  # not (M,)
        (1.0, np.ones(2)),  # no scalar broadcasting
    ),
)
def test_fft_atom_amplitudes_bad_instantiation(amplitudes):
    positions = (np.zeros((3, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="amplitudes"):
        cxs.GaussianFourierVolume(
            positions, (im.FourierGaussian(), im.FourierGaussian()), amplitudes
        )


@pytest.mark.parametrize("shape", ((3, 4), (2, 5), (1, 4)))
def test_fft_atom_per_term_amplitudes_bad_instantiation(shape):
    kernel = im.FourierGaussian(amplitude=np.ones(2), b_factor=np.array([10.0, 20.0]))
    with pytest.raises(ValueError, match="amplitudes"):
        cxs.GaussianFourierVolume(np.zeros((4, 3)), kernel, np.ones(shape))


# ── GaussianFourierProjection: each backend vs GaussianMixtureProjection ─────


def _make_fft_projection_exact_volumes(pdb_info):
    atom_positions, _, _ = pdb_info
    pixel_size, shape = 0.5, (64, 64)
    image_config = cxs.BasicImageConfig(
        shape, pixel_size, voltage_in_kilovolts=300.0, padded_shape=(128, 128)
    )
    amplitude, b_factor = 1.0, 100.0
    gaussian_volume = cxs.GaussianMixtureVolume(
        atom_positions,
        amplitudes=amplitude,
        variances=b_factor / (8 * np.pi**2),
    )
    gaussian_integrator = cxs.GaussianMixtureProjection(sampling_mode="point")
    atom_volume = cxs.GaussianFourierVolume(
        positions=atom_positions,
        kernel_fns=im.FourierGaussian(amplitude=amplitude, b_factor=b_factor),
    )
    return gaussian_volume, gaussian_integrator, atom_volume, image_config


@pytest.mark.parametrize(
    "pixel_size, shape",
    ((1.0, (32, 32)), (1.0, (32, 31)), (1.0, (31, 32)), (1.0, (31, 31))),
)
@_backends
def test_fft_atom_projection_exact(monkeypatch, pdb_info, pixel_size, shape, backend):
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", backend)
    gaussian_volume, gaussian_integrator, atom_volume, image_config = (
        _make_fft_projection_exact_volumes(pdb_info)
    )
    atom_integrator = cxs.GaussianFourierProjection(eps=1e-9)
    proj_by_gaussians = compute_projection(
        gaussian_volume, gaussian_integrator, image_config
    )
    proj_by_atom = compute_projection(atom_volume, atom_integrator, image_config)
    np.testing.assert_allclose(proj_by_gaussians, proj_by_atom, atol=1e-8)


@pytest.mark.parametrize("anisotropy_xy", ((0.01, 0.0173), (-0.05, 0.03)))
def test_fft_atom_projection_anisotropic(pdb_info, anisotropy_xy):
    gaussian_volume, _, atom_volume, image_config = _make_fft_projection_exact_volumes(
        pdb_info
    )
    image_config = cxs.BasicImageConfig(
        image_config.shape,
        image_config.pixel_size,
        padded_shape=image_config.padded_shape,
        anisotropy_xy=anisotropy_xy,
    )
    expected = compute_projection(
        gaussian_volume,
        cxs.GaussianMixtureProjection(sampling_mode="point", upsample_factor=2),
        image_config,
    )
    actual = compute_projection(
        atom_volume, cxs.GaussianFourierProjection(eps=1e-9), image_config
    )
    # `GaussianMixtureProjection`'s cubic resampling of the grid twice as fine: measured
    # 8.1e-6 for both (7.1e-5 and 1.7e-4 at the image's pixels)
    np.testing.assert_allclose(actual, expected, atol=2e-5 * np.abs(expected).max())


def test_fourier_projection_upsample_factor_field():
    assert cxs.GaussianFourierProjection().upsample_factor == "auto"
    integrator = cxs.GaussianFourierProjection(upsample_factor=2.0)
    assert integrator.upsample_factor == 2.0
    assert cxs.GaussianFourierRenderFn((8, 8, 8), 1.0).upsample_factor == "auto"
    assert integrator.enable_triton is None
    assert cxs.GaussianFourierProjection(enable_triton=False).enable_triton is False


@pytest.mark.parametrize("upsample_factor", (1.0, 0.5, "fast"))
def test_fourier_projection_rejects_invalid_upsample_factor(upsample_factor):
    with pytest.raises(ValueError, match="GaussianFourierProjection.*upsample_factor"):
        cxs.GaussianFourierProjection(upsample_factor=upsample_factor)
    with pytest.raises(ValueError, match="GaussianFourierRenderFn.*upsample_factor"):
        cxs.GaussianFourierRenderFn((8, 8, 8), 1.0, upsample_factor=upsample_factor)


@pytest.mark.parametrize("eps", (0.0, -1e-6))
def test_fourier_projection_rejects_invalid_eps(eps):
    with pytest.raises(ValueError, match=r"GaussianFourierProjection.*eps.*must be"):
        cxs.GaussianFourierProjection(eps=eps)
    with pytest.raises(ValueError, match=r"GaussianFourierRenderFn.*eps.*must be"):
        cxs.GaussianFourierRenderFn((8, 8, 8), 1.0, eps=eps)


@pytest.mark.parametrize("upsample_factor", (1.25, 2.0))
def test_fft_atom_projection_exact_upsample_factor(pdb_info, upsample_factor):
    gaussian_volume, gaussian_integrator, atom_volume, image_config = (
        _make_fft_projection_exact_volumes(pdb_info)
    )
    atom_integrator = cxs.GaussianFourierProjection(
        eps=1e-9, upsample_factor=upsample_factor
    )
    proj_by_gaussians = compute_projection(
        gaussian_volume, gaussian_integrator, image_config
    )
    proj_by_atom = compute_projection(atom_volume, atom_integrator, image_config)
    np.testing.assert_allclose(proj_by_gaussians, proj_by_atom, atol=1e-8)


@pytest.mark.skipif(jnufft is None, reason="jax-finufft not installed")
@pytest.mark.parametrize(
    "pixel_size, shape",
    ((1.0, (32, 32)), (1.0, (32, 31)), (1.0, (31, 32)), (1.0, (31, 31))),
)
def test_fft_atom_projection_exact_backends_agree(
    monkeypatch, pdb_info, pixel_size, shape
):
    """native and jax-finufft must produce identical projections."""
    _, _, atom_volume, image_config = _make_fft_projection_exact_volumes(pdb_info)
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", "native")
    proj_native = compute_projection(
        atom_volume,
        cxs.GaussianFourierProjection(eps=1e-9),
        image_config,
    )
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", "jax-finufft")
    proj_jax_finufft = compute_projection(
        atom_volume,
        cxs.GaussianFourierProjection(eps=1e-9),
        image_config,
    )
    np.testing.assert_allclose(proj_native, proj_jax_finufft, atol=1e-6)


def _amplitudes_for(n_atoms):
    return np.random.default_rng(0).uniform(0.5, 1.5, n_atoms)


_amplitudes_image_config = dict(
    shape=(64, 64), pixel_size=0.5, voltage_in_kilovolts=300.0, padded_shape=(128, 128)
)


@_backends
def test_fft_atom_projection_amplitudes(monkeypatch, pdb_info, backend):
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", backend)
    positions = pdb_info[0]
    amplitudes, b_factor = _amplitudes_for(positions.shape[0]), 100.0
    image_config = cxs.BasicImageConfig(**_amplitudes_image_config)
    expected = compute_projection(
        cxs.GaussianMixtureVolume(positions, amplitudes, b_factor / (8 * np.pi**2)),
        cxs.GaussianMixtureProjection(sampling_mode="point"),
        image_config,
    )
    actual = compute_projection(
        cxs.GaussianFourierVolume(
            positions, im.FourierGaussian(amplitude=1.0, b_factor=b_factor), amplitudes
        ),
        cxs.GaussianFourierProjection(eps=1e-9),
        image_config,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-8)


@_backends
def test_fft_atom_projection_amplitudes_by_type(monkeypatch, pdb_info, backend):
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", backend)
    positions = pdb_info[0]
    n_atoms = positions.shape[0]
    amplitudes, b_factors = _amplitudes_for(n_atoms), (100.0, 150.0)
    image_config = cxs.BasicImageConfig(**_amplitudes_image_config)
    variances = np.where(np.arange(n_atoms) < n_atoms // 2, *b_factors) / (8 * np.pi**2)
    expected = compute_projection(
        cxs.GaussianMixtureVolume(positions, amplitudes, variances),
        cxs.GaussianMixtureProjection(sampling_mode="point"),
        image_config,
    )
    actual = compute_projection(
        cxs.GaussianFourierVolume(
            (positions[: n_atoms // 2], positions[n_atoms // 2 :]),
            tuple(im.FourierGaussian(amplitude=1.0, b_factor=b) for b in b_factors),
            (amplitudes[: n_atoms // 2], amplitudes[n_atoms // 2 :]),
        ),
        cxs.GaussianFourierProjection(eps=1e-9),
        image_config,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-8)


@_backends
def test_fft_atom_projection_amplitudes_grad_and_hvp(monkeypatch, pdb_info, backend):
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", backend)
    positions = pdb_info[0]
    amplitudes, b_factor = _amplitudes_for(positions.shape[0]), 100.0
    direction = np.random.default_rng(1).normal(size=positions.shape[0])
    image_config = cxs.BasicImageConfig(**_amplitudes_image_config)

    def fourier_loss(a):
        volume = cxs.GaussianFourierVolume(
            positions, im.FourierGaussian(amplitude=1.0, b_factor=b_factor), a
        )
        proj = compute_projection(
            volume, cxs.GaussianFourierProjection(eps=1e-9), image_config
        )
        return 0.5 * jnp.sum(proj**2)

    def mixture_loss(a):
        volume = cxs.GaussianMixtureVolume(positions, a, b_factor / (8 * np.pi**2))
        proj = compute_projection(
            volume, cxs.GaussianMixtureProjection(sampling_mode="point"), image_config
        )
        return 0.5 * jnp.sum(proj**2)

    for loss_derivative in (
        lambda loss: jax.grad(loss)(jnp.asarray(amplitudes)),
        lambda loss: jax.jvp(
            jax.grad(loss), (jnp.asarray(amplitudes),), (jnp.asarray(direction),)
        )[1],
    ):
        expected = loss_derivative(mixture_loss)
        np.testing.assert_allclose(
            loss_derivative(fourier_loss),
            expected,
            rtol=1e-6,
            atol=1e-8 * np.abs(expected).max(),
        )


# A kernel with a negative term, and (K, M) amplitudes for it
_term_amplitudes, _term_b_factors = np.array([1.0, -0.3]), np.array([60.0, 150.0])


def _per_term_amplitudes_for(n_atoms):
    return np.random.default_rng(2).uniform(0.5, 1.5, (2, n_atoms))


def _volumes_by_term(positions, per_term):
    return [
        cxs.GaussianFourierVolume(
            positions, im.FourierGaussian(amplitude=a, b_factor=b), s
        )
        for a, b, s in zip(_term_amplitudes, _term_b_factors, per_term)
    ]


def _per_term_volume(positions, per_term):
    kernel = im.FourierGaussian(amplitude=_term_amplitudes, b_factor=_term_b_factors)
    return cxs.GaussianFourierVolume(positions, kernel, per_term)


@pytest.mark.parametrize("anisotropy_xy", (None, (-0.05, 0.03)))
@_backends
def test_fft_atom_projection_per_term_amplitudes(
    monkeypatch, pdb_info, anisotropy_xy, backend
):
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", backend)
    positions = pdb_info[0]
    per_term = _per_term_amplitudes_for(positions.shape[0])
    image_config = (
        cxs.BasicImageConfig(**_amplitudes_image_config)
        if anisotropy_xy is None
        else cxs.BasicImageConfig(
            (64, 64), 0.5, padded_shape=(128, 128), anisotropy_xy=anisotropy_xy
        )
    )
    integrator = cxs.GaussianFourierProjection(eps=1e-9)
    expected = sum(
        compute_projection(v, integrator, image_config)
        for v in _volumes_by_term(positions, per_term)
    )
    actual = compute_projection(
        _per_term_volume(positions, per_term), integrator, image_config
    )
    np.testing.assert_allclose(actual, expected, atol=1e-10 * np.abs(expected).max())


@_backends
def test_fft_atom_render_per_term_amplitudes(monkeypatch, pdb_info, backend):
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", backend)
    positions = pdb_info[0]
    per_term = _per_term_amplitudes_for(positions.shape[0])
    render_fn = cxs.GaussianFourierRenderFn((64, 64, 64), 0.5, eps=1e-9)
    expected = sum(render_fn(v) for v in _volumes_by_term(positions, per_term))
    actual = render_fn(_per_term_volume(positions, per_term))
    np.testing.assert_allclose(actual, expected, atol=1e-10 * np.abs(expected).max())


@pytest.mark.parametrize("per_term", (False, True))
def test_fft_atom_projection_anisotropic_scalar_kernel_amplitude(pdb_info, per_term):
    positions = pdb_info[0]
    amplitudes = _per_term_amplitudes_for(positions.shape[0])
    if not per_term:
        amplitudes = amplitudes[0]
    image_config = cxs.BasicImageConfig(
        (64, 64), 0.5, padded_shape=(128, 128), anisotropy_xy=(-0.05, 0.03)
    )
    integrator = cxs.GaussianFourierProjection(eps=1e-9)
    expected = compute_projection(
        cxs.GaussianFourierVolume(
            positions,
            im.FourierGaussian(amplitude=np.ones(2), b_factor=_term_b_factors),
            amplitudes,
        ),
        integrator,
        image_config,
    )
    actual = compute_projection(
        cxs.GaussianFourierVolume(
            positions, im.FourierGaussian(b_factor=_term_b_factors), amplitudes
        ),
        integrator,
        image_config,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-10 * np.abs(expected).max())


def test_fft_atom_per_term_amplitudes_equal_shared_ones(pdb_info):
    positions = pdb_info[0]
    amplitudes = _amplitudes_for(positions.shape[0])
    kernel = im.FourierGaussian(amplitude=_term_amplitudes, b_factor=_term_b_factors)
    image_config = cxs.BasicImageConfig(**_amplitudes_image_config)
    integrator = cxs.GaussianFourierProjection(eps=1e-9)
    shared = compute_projection(
        cxs.GaussianFourierVolume(positions, kernel, amplitudes), integrator, image_config
    )
    per_term = compute_projection(
        _per_term_volume(positions, np.stack([amplitudes, amplitudes])),
        integrator,
        image_config,
    )
    np.testing.assert_allclose(per_term, shared, atol=1e-10 * np.abs(shared).max())


def test_fft_atom_projection_per_term_amplitudes_grad(pdb_info):
    positions = pdb_info[0]
    per_term = jnp.asarray(_per_term_amplitudes_for(positions.shape[0]))
    image_config = cxs.BasicImageConfig(**_amplitudes_image_config)
    integrator = cxs.GaussianFourierProjection(eps=1e-9)

    def loss(project):
        return lambda a: 0.5 * jnp.sum(project(a) ** 2)

    per_term_loss = loss(
        lambda a: compute_projection(
            _per_term_volume(positions, a), integrator, image_config
        )
    )
    by_term_loss = loss(
        lambda a: sum(
            compute_projection(v, integrator, image_config)
            for v in _volumes_by_term(positions, a)
        )
    )
    expected = jax.grad(by_term_loss)(per_term)
    np.testing.assert_allclose(
        jax.grad(per_term_loss)(per_term), expected, atol=1e-10 * np.abs(expected).max()
    )


def _make_peng_volumes(pdb_info):
    atom_positions, atom_ids, _ = pdb_info
    positions_by_id, unique_atom_ids = split_atoms_by_element(atom_ids, atom_positions)
    peng_parameters = PengScatteringFactorParameters(atom_ids)
    peng_parameters_by_id = PengScatteringFactorParameters(unique_atom_ids)
    gaussian_volume = cxs.GaussianMixtureVolume.from_tabulated_parameters(
        atom_positions, peng_parameters, b_factors=4.0
    )
    atom_volume = cxs.GaussianFourierVolume.from_tabulated_parameters(
        positions_by_id,
        peng_parameters_by_id,
        b_factor_by_element=4.0,
    )
    # Wide enough at 0.25 angstroms for the twice-finer grid without a blur
    gaussian_integrator = cxs.GaussianMixtureProjection(
        sampling_mode="point", upsample_factor=2
    )
    return gaussian_volume, gaussian_integrator, atom_volume


@pytest.mark.parametrize(
    "pixel_size, shape, eps",
    (
        (0.25, (134, 134), 1e-5),
        (0.25, (133, 133), 1e-5),
        (0.25, (134, 133), 1e-5),
        (0.25, (133, 134), 1e-5),
        (0.25, (134, 134), 1e-6),
        (0.25, (133, 133), 1e-6),
        (0.25, (134, 133), 1e-6),
        (0.25, (133, 134), 1e-6),
    ),
)
@_backends
def test_fft_projection_peng(monkeypatch, pdb_info, pixel_size, shape, eps, backend):
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", backend)
    gaussian_volume, gaussian_integrator, atom_volume = _make_peng_volumes(pdb_info)
    image_config = cxs.BasicImageConfig(shape, pixel_size, voltage_in_kilovolts=300.0)
    atom_integrator = cxs.GaussianFourierProjection(eps=eps)
    proj_by_gaussians = compute_projection(
        gaussian_volume, gaussian_integrator, image_config
    )
    proj_by_atoms = compute_projection(atom_volume, atom_integrator, image_config)
    np.testing.assert_allclose(proj_by_gaussians, proj_by_atoms, atol=1e-3)


@pytest.mark.skipif(jnufft is None, reason="jax-finufft not installed")
@pytest.mark.parametrize("pixel_size, shape", ((0.25, (134, 134)), (0.25, (133, 133))))
def test_fft_projection_peng_backends_agree(monkeypatch, pdb_info, pixel_size, shape):
    """native and jax-finufft must produce identical Peng-tabulated projections."""
    _, _, atom_volume = _make_peng_volumes(pdb_info)
    image_config = cxs.BasicImageConfig(shape, pixel_size, voltage_in_kilovolts=300.0)
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", "native")
    proj_native = compute_projection(
        atom_volume,
        cxs.GaussianFourierProjection(eps=1e-9),
        image_config,
    )
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", "jax-finufft")
    proj_jax_finufft = compute_projection(
        atom_volume,
        cxs.GaussianFourierProjection(eps=1e-9),
        image_config,
    )
    np.testing.assert_allclose(proj_native, proj_jax_finufft, atol=1e-6)


@pytest.mark.parametrize("upsampfac", (1.25, 2.0))
def test_fft_atom_projection_custom_upsampfac(upsampfac):
    """Smoke test: a custom `upsample_factor` runs without error."""
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, -0.5]])
    shape, pixel_size = (8, 8), 1.0
    image_config = cxs.BasicImageConfig(shape, pixel_size, voltage_in_kilovolts=300.0)
    atom_volume = cxs.GaussianFourierVolume(
        positions=positions,
        kernel_fns=im.FourierGaussian(amplitude=1.0, b_factor=100.0),
    )
    atom_integrator = cxs.GaussianFourierProjection(
        eps=1e-6,
        upsample_factor=upsampfac,
    )
    result = atom_integrator.integrate(
        atom_volume, image_config, outputs_real_space=False
    )
    assert result.shape == (shape[0], shape[1] // 2 + 1)


@_skip_without_jax_finufft
@pytest.mark.parametrize("upsampfac", (1.25, 2.0))
def test_fft_atom_projection_custom_upsampfac_jax_finufft(monkeypatch, upsampfac):
    """Smoke test: custom opts via options (jax-finufft) runs without error."""
    from jax_finufft.options import NestedOpts, Opts

    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", "jax-finufft")
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, -0.5]])
    shape, pixel_size = (8, 8), 1.0
    image_config = cxs.BasicImageConfig(shape, pixel_size, voltage_in_kilovolts=300.0)
    atom_volume = cxs.GaussianFourierVolume(
        positions=positions,
        kernel_fns=im.FourierGaussian(amplitude=1.0, b_factor=100.0),
    )
    opts = NestedOpts(
        forward=Opts(upsampfac=upsampfac, gpu_upsampfac=upsampfac),
        backward=Opts(upsampfac=upsampfac, gpu_upsampfac=upsampfac),
    )
    atom_integrator = cxs.GaussianFourierProjection(
        eps=1e-6,
        options={"opts": opts},
    )
    result = atom_integrator.integrate(
        atom_volume, image_config, outputs_real_space=False
    )
    assert result.shape == (shape[0], shape[1] // 2 + 1)


# ── GaussianFourierRenderFn: each backend vs the sampled gaussians ────────────


def _make_render_volumes(pdb_info, width):
    atom_positions, _, _ = pdb_info
    gaussian_volume = cxs.GaussianMixtureVolume(
        atom_positions, amplitudes=1.0, variances=width**2
    )
    atom_volume = cxs.GaussianFourierVolume(
        positions=atom_positions,
        kernel_fns=im.FourierGaussian(amplitude=1.0, b_factor=width**2 * (8 * np.pi**2)),
    )
    return gaussian_volume, atom_volume


def _sample_gaussians_3d(positions, variance, shape, voxel_size, weights=None):
    # Normalized isotropic gaussians at the voxel centers, the center at index N//2
    x, y, z = (
        np.exp(
            -(((voxel_size * (np.arange(n) - n // 2))[None, :] - r[:, None]) ** 2)
            / (2 * variance)
        )
        for n, r in zip(shape[::-1], positions.T)
    )
    weights = np.ones(positions.shape[0]) if weights is None else weights
    return (
        np.einsum("a, az, ay, ax -> zyx", weights, z, y, x)
        / (2 * np.pi * variance) ** 1.5
    )


@pytest.mark.parametrize(
    "width, voxel_size, shape",
    (
        (1.0, 0.5, (64, 64, 64)),
        (1.0, 0.5, (63, 63, 63)),
    ),
)
@_backends
def test_fft_atom_render(monkeypatch, pdb_info, width, voxel_size, shape, backend):
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", backend)
    _, atom_volume = _make_render_volumes(pdb_info, width)
    atom_render_fn = cxs.GaussianFourierRenderFn(shape, voxel_size, eps=1e-9)
    # These gaussians have no content past the grid's Nyquist, so their samples are
    # the band-limited voxel grid
    expected = _sample_gaussians_3d(pdb_info[0], width**2, shape, voxel_size)
    np.testing.assert_allclose(atom_render_fn(atom_volume), expected, atol=1e-8)


@pytest.mark.skipif(jnufft is None, reason="jax-finufft not installed")
@pytest.mark.parametrize(
    "width, voxel_size, shape",
    (
        (1.0, 0.5, (64, 64, 64)),
        (1.0, 0.5, (63, 63, 63)),
    ),
)
def test_fft_atom_render_backends_agree(monkeypatch, pdb_info, width, voxel_size, shape):
    """native and jax-finufft must produce identical rendered voxel grids."""
    _, atom_volume = _make_render_volumes(pdb_info, width)
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", "native")
    voxels_native = cxs.GaussianFourierRenderFn(shape, voxel_size, eps=1e-9)(atom_volume)
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", "jax-finufft")
    voxels_jax_finufft = cxs.GaussianFourierRenderFn(shape, voxel_size, eps=1e-9)(
        atom_volume
    )
    np.testing.assert_allclose(voxels_native, voxels_jax_finufft, atol=1e-6)


@_backends
def test_fft_atom_render_amplitudes(monkeypatch, pdb_info, backend):
    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", backend)
    width, voxel_size, shape = 1.0, 0.5, (64, 64, 64)
    positions = pdb_info[0]
    amplitudes = _amplitudes_for(positions.shape[0])
    atom_volume = cxs.GaussianFourierVolume(
        positions,
        im.FourierGaussian(amplitude=1.0, b_factor=width**2 * 8 * np.pi**2),
        amplitudes,
    )
    actual = cxs.GaussianFourierRenderFn(shape, voxel_size, eps=1e-9)(atom_volume)
    expected = _sample_gaussians_3d(
        positions, width**2, shape, voxel_size, weights=amplitudes
    )
    np.testing.assert_allclose(actual, expected, atol=1e-8)


def test_render_options(pdb_info):
    width, voxel_size, shape = (1.0, 1.0, (31, 32, 33))
    atom_positions, _, _ = pdb_info
    gaussian_volume = cxs.GaussianMixtureVolume(
        atom_positions, amplitudes=1.0, variances=width**2
    )
    gaussian_render_fn = cxs.GaussianMixtureRenderFn(shape, voxel_size)
    volumes, render_fns = [gaussian_volume], [gaussian_render_fn]
    atom_volume = cxs.GaussianFourierVolume(
        positions=atom_positions,
        kernel_fns=im.FourierGaussian(amplitude=1.0, b_factor=width**2 * (8 * np.pi**2)),
    )
    volumes.append(atom_volume)  # type: ignore
    render_fns.append(cxs.GaussianFourierRenderFn(shape, voxel_size, eps=1e-9))  # type: ignore
    for volume, render_fn in zip(volumes, render_fns):
        real_voxel_grid = render_fn(volume, outputs_real_space=True)
        assert real_voxel_grid.shape == shape
        assert not jnp.iscomplexobj(real_voxel_grid)
        fftn_voxel_grid = render_fn(volume, outputs_real_space=False, outputs_rfft=False)
        assert fftn_voxel_grid.shape == shape
        assert jnp.iscomplexobj(fftn_voxel_grid)
        rfftn_voxel_grid = render_fn(volume, outputs_real_space=False, outputs_rfft=True)
        assert rfftn_voxel_grid.shape == (*shape[0:2], shape[2] // 2 + 1)
        assert jnp.iscomplexobj(rfftn_voxel_grid)


@pytest.mark.parametrize("upsampfac", (1.25, 2.0))
def test_fft_atom_render_custom_upsampfac(upsampfac):
    """Smoke test: a custom `upsample_factor` runs without error."""
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, -0.5]])
    shape, voxel_size = (8, 8, 8), 1.0
    atom_volume = cxs.GaussianFourierVolume(
        positions=positions,
        kernel_fns=im.FourierGaussian(amplitude=1.0, b_factor=100.0),
    )
    render_fn = cxs.GaussianFourierRenderFn(
        shape,
        voxel_size,
        eps=1e-6,
        upsample_factor=upsampfac,
    )
    result = render_fn(atom_volume, outputs_real_space=True)
    assert result.shape == shape


@_skip_without_jax_finufft
@pytest.mark.parametrize("upsampfac", (1.25, 2.0))
def test_fft_atom_render_custom_upsampfac_jax_finufft(monkeypatch, upsampfac):
    """Smoke test: custom opts via options (jax-finufft) runs without error."""
    from jax_finufft.options import NestedOpts, Opts

    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", "jax-finufft")
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, -0.5]])
    shape, voxel_size = (8, 8, 8), 1.0
    atom_volume = cxs.GaussianFourierVolume(
        positions=positions,
        kernel_fns=im.FourierGaussian(amplitude=1.0, b_factor=100.0),
    )
    opts = NestedOpts(
        forward=Opts(upsampfac=upsampfac, gpu_upsampfac=upsampfac),
        backward=Opts(upsampfac=upsampfac, gpu_upsampfac=upsampfac),
    )
    render_fn = cxs.GaussianFourierRenderFn(
        shape, voxel_size, eps=1e-6, options={"opts": opts}
    )
    result = render_fn(atom_volume, outputs_real_space=True)
    assert result.shape == shape


# ── per-gaussian-component `n_spread` (tuple) ─────────────────────────────────
#
# `n_spread` may be a single `int` (one spread width shared by every gaussian
# component) or a `tuple[int, ...]` (one width per component, e.g. from
# `cxs.suggest_n_spread`). A tuple of `n_spread` values that are all equal
# must agree exactly with passing that value as a plain `int` -- the tuple
# path uses a different (Python-loop, not `vmap`) code path internally, so
# this is a real regression check, not a redundant one.


def test_gmm_projection_tuple_n_spread_matches_scalar(toy_gaussian_cloud):
    atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
    n_pixels_per_side = n_voxels_per_side[:2]
    n_gaussians = ff_a.shape[-1]

    atomic_volume = cxs.GaussianMixtureVolume(
        atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2)
    )
    image_config = cxs.BasicImageConfig(
        shape=n_pixels_per_side, pixel_size=voxel_size, voltage_in_kilovolts=300.0
    )
    scalar_projection = cxs.GaussianMixtureProjection(n_spread=9).integrate(
        atomic_volume, image_config, outputs_real_space=True
    )
    tuple_projection = cxs.GaussianMixtureProjection(
        n_spread=(9,) * n_gaussians
    ).integrate(atomic_volume, image_config, outputs_real_space=True)
    assert jnp.allclose(scalar_projection, tuple_projection, atol=1e-6)


def test_gmm_render_tuple_n_spread_matches_scalar(toy_gaussian_cloud):
    atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
    n_gaussians = ff_a.shape[-1]

    gmm_volume = cxs.GaussianMixtureVolume(atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2))
    scalar_grid = cxs.GaussianMixtureRenderFn(n_voxels_per_side, voxel_size, n_spread=9)(
        gmm_volume
    )
    tuple_grid = cxs.GaussianMixtureRenderFn(
        n_voxels_per_side, voxel_size, n_spread=(9,) * n_gaussians
    )(gmm_volume)
    assert jnp.allclose(scalar_grid, tuple_grid, atol=1e-6)


def test_gmm_tuple_n_spread_heterogeneous_differs_from_uniform(toy_gaussian_cloud):
    """A sanity check that genuinely different per-component `n_spread`
    values actually take effect (not silently ignored/collapsed to one
    value): using a much smaller `n_spread` for one wide-enough-to-matter
    component should change the result relative to a uniform `n_spread`.
    """
    atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
    gmm_volume = cxs.GaussianMixtureVolume(atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2))
    uniform = cxs.GaussianMixtureRenderFn(
        n_voxels_per_side, voxel_size, n_spread=(11, 11)
    )(gmm_volume)
    heterogeneous = cxs.GaussianMixtureRenderFn(
        n_voxels_per_side, voxel_size, n_spread=(3, 11)
    )(gmm_volume)
    assert not jnp.allclose(uniform, heterogeneous, atol=1e-6)


def test_gmm_tuple_n_spread_wrong_length_raises(toy_gaussian_cloud):
    atom_positions, ff_a, ff_b, n_voxels_per_side, voxel_size = toy_gaussian_cloud
    gmm_volume = cxs.GaussianMixtureVolume(atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2))
    render_fn = cxs.GaussianMixtureRenderFn(n_voxels_per_side, voxel_size, n_spread=(5,))
    with pytest.raises(ValueError, match="n_spread"):
        render_fn(gmm_volume)


# ── dict `n_spread` ──────────────────────────────────────────────────────────
#
# A dict maps each width to the indices, into `amplitudes.reshape(-1)`, of the
# gaussians spread at that width.


def _hetero_volume(positions, n_terms, seed=0):
    rng = np.random.default_rng(seed)
    M = len(positions)
    return cxs.GaussianMixtureVolume(
        np.asarray(positions),
        rng.uniform(0.5, 1.5, (M, n_terms)),
        rng.uniform(0.05, 2.0, (M, n_terms)),
    )


def _make_gmm(kind, n_spread, sampling_mode="average", n_batches=1):
    point = {"upsample_factor": 2, "blur_variance": 0.1}
    kwargs = dict(sampling_mode=sampling_mode, n_batches=n_batches, n_spread=n_spread)
    if sampling_mode == "point":
        kwargs |= point
    if kind == "projection":
        return cxs.GaussianMixtureProjection(**kwargs)
    return cxs.GaussianMixtureRenderFn((32, 32, 32), 1.0, **kwargs)


def _apply_gmm(fn, volume):
    if isinstance(fn, cxs.GaussianMixtureProjection):
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        return fn.integrate(volume, image_config, outputs_real_space=True)
    return fn(volume)


def _per_term_dict(widths, n_atoms):
    # Keys inserted widest first, unlike the terms: a dict is not a tuple of its keys
    G = len(widths)
    return {
        w: np.arange(k, n_atoms * G, G, dtype=np.int32)
        for k, w in reversed(list(enumerate(widths)))
    }


@pytest.mark.parametrize("kind", ["projection", "render"])
@pytest.mark.parametrize("sampling_mode", ["average", "point"])
@pytest.mark.parametrize("n_terms", [1, 5])
def test_dict_n_spread_one_key_matches_int(pdb_info, kind, sampling_mode, n_terms):
    volume = _hetero_volume(pdb_info[0], n_terms)
    N = volume.amplitudes.size
    as_dict = _make_gmm(kind, {11: np.arange(N, dtype=np.int32)}, sampling_mode)
    as_int = _make_gmm(kind, 11, sampling_mode)
    np.testing.assert_allclose(
        _apply_gmm(as_dict, volume), _apply_gmm(as_int, volume), atol=1e-10
    )


@pytest.mark.parametrize("kind", ["projection", "render"])
@pytest.mark.parametrize("sampling_mode", ["average", "point"])
@pytest.mark.parametrize("n_terms", [1, 5])
def test_dict_n_spread_per_term_matches_tuple(pdb_info, kind, sampling_mode, n_terms):
    volume = _hetero_volume(pdb_info[0], n_terms)
    widths = (5, 7, 9, 11, 13)[:n_terms]
    as_dict = _make_gmm(kind, _per_term_dict(widths, len(pdb_info[0])), sampling_mode)
    as_tuple = _make_gmm(kind, widths, sampling_mode)
    np.testing.assert_allclose(
        _apply_gmm(as_dict, volume), _apply_gmm(as_tuple, volume), atol=1e-10
    )


@pytest.mark.parametrize("kind", ["projection", "render"])
def test_dict_n_spread_gradients_match_tuple(pdb_info, kind):
    volume = jax.tree.map(jnp.asarray, _hetero_volume(pdb_info[0], 5))
    widths = (5, 7, 9, 11, 13)
    grads = [
        eqx.filter_grad(lambda v, fn=fn: jnp.sum(_apply_gmm(fn, v) ** 2))(volume)
        for fn in (
            _make_gmm(kind, _per_term_dict(widths, len(pdb_info[0]))),
            _make_gmm(kind, widths),
        )
    ]
    for name in ("positions", "amplitudes", "variances"):
        np.testing.assert_allclose(
            getattr(grads[0], name), getattr(grads[1], name), rtol=1e-8, atol=1e-12
        )


_N = 10


@pytest.mark.parametrize(
    "n_spread",
    [
        {11: np.array([0, 1, 3])},
        {7: np.arange(_N), 9: np.array([0])},
        {0: np.arange(_N)},
        {True: np.arange(_N)},
        {"7": np.arange(_N)},
        {7: np.arange(_N, dtype=float)},
        {7: np.arange(_N).reshape(2, 5)},
        {7: list(range(_N))},
    ],
)
@pytest.mark.parametrize("kind", ["projection", "render"])
def test_dict_n_spread_validation(kind, n_spread):
    with pytest.raises(ValueError, match="n_spread"):
        _make_gmm(kind, n_spread)


@pytest.mark.parametrize("kind", ["projection", "render"])
def test_dict_n_spread_wrong_volume_raises(pdb_info, kind):
    volume = _hetero_volume(pdb_info[0], 1)
    fn = _make_gmm(kind, {7: np.arange(volume.amplitudes.size + 5, dtype=np.int32)})
    with pytest.raises(ValueError, match="n_spread"):
        _apply_gmm(fn, volume)


@pytest.mark.parametrize("kind", ["projection", "render"])
def test_dict_n_spread_n_batches_larger_than_a_bucket(pdb_info, kind):
    volume = _hetero_volume(pdb_info[0], 5)
    N = volume.amplitudes.size
    n_spread = {7: np.arange(3), 11: np.arange(3, N)}
    np.testing.assert_allclose(
        _apply_gmm(_make_gmm(kind, n_spread, n_batches=4), volume),
        _apply_gmm(_make_gmm(kind, n_spread), volume),
        atol=1e-10,
    )


@pytest.mark.parametrize("kind", ["projection", "render"])
def test_dict_n_spread_empty_bucket_is_skipped(pdb_info, kind):
    volume = _hetero_volume(pdb_info[0], 5)
    n_spread = _per_term_dict((5, 7, 9, 11, 13), len(pdb_info[0]))
    with_empty = {3: np.array([], dtype=np.int32), **n_spread}
    np.testing.assert_allclose(
        _apply_gmm(_make_gmm(kind, with_empty), volume),
        _apply_gmm(_make_gmm(kind, n_spread), volume),
        atol=1e-10,
    )


@pytest.mark.parametrize("kind", ["projection", "render"])
def test_dict_n_spread_eager_matches_filter_jit(pdb_info, kind):
    volume = _hetero_volume(pdb_info[0], 5)
    fn = _make_gmm(kind, _per_term_dict((5, 7, 9, 11, 13), len(pdb_info[0])))
    np.testing.assert_allclose(
        _apply_gmm(fn, volume), eqx.filter_jit(_apply_gmm)(fn, volume), atol=1e-10
    )


# ── bucket plan ───────────────────────────────────────────────────────────────


def _widths_of(n_spread):
    """Each flattened gaussian's width under a dict `n_spread`."""
    widths = np.zeros(sum(len(i) for i in n_spread.values()), dtype=int)
    for width, indices in n_spread.items():
        widths[indices] = width
    return widths


def _brute_force_cost(widths, max_buckets, ndim):
    distinct = np.unique(widths)
    best = None
    for k in range(max_buckets):
        for chosen in itertools.combinations(distinct[:-1], k):
            chosen = np.array([*chosen, distinct[-1]])
            assigned = chosen[np.searchsorted(chosen, widths)]
            cost = int(np.sum(assigned.astype(np.int64) ** ndim))
            best = cost if best is None else min(best, cost)
    return best


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("max_buckets", [1, 2, 3])
def test_plan_matches_brute_force(ndim, max_buckets):
    variances = np.random.default_rng(1).uniform(0.05, 3.0, (40, 3))
    plan = _plan_n_spread(
        variances, 0.5, cutoff_sigma=4.0, max_buckets=max_buckets, ndim=ndim
    )
    widths = n_spread_per_variance(variances, 0.5, 4.0).ravel()
    cost = sum(len(indices) * width**ndim for width, indices in plan.items())
    assert cost == _brute_force_cost(widths, max_buckets, ndim)


@pytest.mark.parametrize("max_buckets", [1, 3, 5])
def test_plan_is_a_valid_n_spread(max_buckets):
    variances = np.random.default_rng(2).uniform(0.05, 3.0, (30, 5))
    plan = _plan_n_spread(
        variances, 0.5, cutoff_sigma=4.0, max_buckets=max_buckets, ndim=3
    )
    assert len(plan) <= max_buckets
    assert list(plan) == sorted(plan)
    assert all(type(width) is int for width in plan)
    for indices in plan.values():
        assert isinstance(indices, np.ndarray) and indices.dtype == np.int32
        assert np.all(np.diff(indices) > 0)
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(plan.values()))), np.arange(variances.size)
    )
    assert np.all(_widths_of(plan) >= n_spread_per_variance(variances, 0.5, 4.0).ravel())


def test_plan_single_width():
    plan = _plan_n_spread(
        np.full((7, 2), 0.3), 0.5, cutoff_sigma=4.0, max_buckets=5, ndim=2
    )
    assert list(plan) == [im.variance_to_nspread(0.3, 0.5)]
    np.testing.assert_array_equal(plan[list(plan)[0]], np.arange(14))


def test_plan_more_buckets_than_widths():
    variances = np.broadcast_to([0.05, 0.5], (5, 2))
    plan = _plan_n_spread(variances, 0.5, cutoff_sigma=4.0, max_buckets=5, ndim=2)
    assert list(plan) == [im.variance_to_nspread(v, 0.5) for v in (0.05, 0.5)]
    assert all(len(indices) == 5 for indices in plan.values())


@pytest.mark.parametrize("n_components", [1, 2, 5])
def test_plan_auto_is_a_bucket_per_component(n_components):
    variances = np.random.default_rng(3).uniform(0.05, 3.0, (40, n_components))
    auto, explicit = (
        _plan_n_spread(variances, 0.5, cutoff_sigma=4.0, max_buckets=k, ndim=3)
        for k in ("auto", n_components)
    )
    assert list(auto) == list(explicit)
    for width in auto:
        np.testing.assert_array_equal(auto[width], explicit[width])


@pytest.mark.parametrize("max_buckets", [0, -1, 2.0, True, "Auto"])
def test_plan_max_buckets_validation(max_buckets):
    with pytest.raises(ValueError, match="max_buckets"):
        _plan_n_spread(
            np.full((3, 2), 0.3), 0.5, cutoff_sigma=4.0, max_buckets=max_buckets, ndim=2
        )


def _calibrated(kind, volume, sampling_mode, **kwargs):
    if kind == "projection":
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        return cxs.GaussianMixtureProjection.with_calibration(
            volume, image_config, sampling_mode=sampling_mode, **kwargs
        )
    return cxs.GaussianMixtureRenderFn.with_calibration(
        volume, (32, 32, 32), 1.0, sampling_mode=sampling_mode, **kwargs
    )


def _with_n_spread(fn, n_spread):
    return eqx.tree_at(lambda f: f.n_spread, fn, n_spread)


@pytest.mark.parametrize("kind", ["projection", "render"])
@pytest.mark.parametrize("sampling_mode", ["average", "point"])
def test_with_calibration_max_buckets_one_matches_int(pdb_info, kind, sampling_mode):
    volume = _hetero_volume(pdb_info[0], 5)
    fn = _calibrated(kind, volume, sampling_mode, max_buckets=1)
    pixel_size = 0.5 if sampling_mode == "point" else 1.0
    width = im.variance_to_nspread(volume.variances + fn.blur_variance, pixel_size)
    assert list(fn.n_spread) == [width]
    np.testing.assert_allclose(
        _apply_gmm(fn, volume),
        _apply_gmm(_with_n_spread(fn, width), volume),
        atol=1e-10,
    )


@pytest.mark.parametrize("kind", ["projection", "render"])
@pytest.mark.parametrize("n_terms", [1, 5])
def test_with_calibration_defaults_to_a_bucket_per_component(pdb_info, kind, n_terms):
    volume = _hetero_volume(pdb_info[0], n_terms)
    default = _calibrated(kind, volume, "average").n_spread
    explicit = _calibrated(kind, volume, "average", max_buckets=n_terms).n_spread
    assert list(default) == list(explicit)
    for width in default:
        np.testing.assert_array_equal(default[width], explicit[width])


@pytest.mark.parametrize("kind", ["projection", "render"])
@pytest.mark.parametrize("sampling_mode", ["average", "point"])
@pytest.mark.parametrize("n_terms", [1, 5])
def test_with_calibration_matches_dense(pdb_info, kind, sampling_mode, n_terms):
    volume = _hetero_volume(pdb_info[0], n_terms)
    fn = _calibrated(kind, volume, sampling_mode, max_buckets=5)
    assert 1 < len(fn.n_spread) <= 5
    dense = _apply_gmm(_with_n_spread(fn, None), volume)
    np.testing.assert_allclose(
        _apply_gmm(fn, volume), dense, atol=1e-3 * float(jnp.max(jnp.abs(dense)))
    )


@pytest.mark.parametrize("kind", ["projection", "render"])
def test_with_calibration_is_host_only(pdb_info, kind):
    volume = _hetero_volume(pdb_info[0], 5)
    fn = _calibrated(kind, volume, "average")
    assert all(type(indices) is np.ndarray for indices in fn.n_spread.values())
    with pytest.raises(jax.errors.TracerArrayConversionError):
        jax.jit(lambda v: _calibrated(kind, v, "average"))(
            jax.tree.map(jnp.asarray, volume)
        )


# ── suggest_n_spread ──────────────────────────────────────────────────────────


def test_suggest_n_spread_is_deprecated(toy_gaussian_cloud):
    atom_positions, ff_a, ff_b, _, voxel_size = toy_gaussian_cloud
    volume = cxs.GaussianMixtureVolume(atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2))
    with pytest.warns(FutureWarning, match="with_calibration"):
        cxs.suggest_n_spread(volume, voxel_size)


def test_suggest_n_spread_gmm_global_and_termwise(toy_gaussian_cloud):
    atom_positions, ff_a, ff_b, _, voxel_size = toy_gaussian_cloud
    variances = ff_b / (8.0 * jnp.pi**2)
    n_gaussians = ff_a.shape[-1]
    volume = cxs.GaussianMixtureVolume(atom_positions, ff_a, variances)
    with pytest.warns(FutureWarning, match="with_calibration"):
        global_n_spread = cxs.suggest_n_spread(volume, voxel_size, mode="global")
        termwise_n_spread = cxs.suggest_n_spread(volume, voxel_size, mode="termwise")

        assert isinstance(global_n_spread, int)
        assert isinstance(termwise_n_spread, tuple)
        assert len(termwise_n_spread) == n_gaussians
        assert all(isinstance(n, int) for n in termwise_n_spread)
        # The global value must be at least as large as every termwise value
        # (it's sized to the single widest component across all of them).
        assert global_n_spread >= max(termwise_n_spread)
        # Each termwise entry must match calling `variance_to_nspread` directly
        # on that component's own column of variances.
        for i, n_i in enumerate(termwise_n_spread):
            expected = im.variance_to_nspread(variances[:, i], voxel_size)
            assert n_i == expected


def test_suggest_n_spread_clamping(toy_gaussian_cloud):
    atom_positions, ff_a, ff_b, _, voxel_size = toy_gaussian_cloud
    volume = cxs.GaussianMixtureVolume(atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2))
    with pytest.warns(FutureWarning, match="with_calibration"):
        unclamped = cxs.suggest_n_spread(volume, voxel_size, mode="termwise")
        clamped_min = cxs.suggest_n_spread(
            volume, voxel_size, mode="termwise", min_n_spread=1000
        )
        clamped_max = cxs.suggest_n_spread(
            volume, voxel_size, mode="termwise", max_n_spread=1
        )
        assert all(n == 1000 for n in clamped_min)
        assert all(n == 1 for n in clamped_max)
        assert unclamped != clamped_min

        global_clamped = cxs.suggest_n_spread(
            volume, voxel_size, mode="global", min_n_spread=1000
        )
        assert global_clamped == 1000


def test_suggest_n_spread_unsupported_volume_type_raises():
    with (
        pytest.warns(FutureWarning, match="with_calibration"),
        pytest.raises(ValueError, match="suggest_n_spread"),
    ):
        cxs.suggest_n_spread(object(), 1.0)  # type: ignore[arg-type]


def test_suggest_n_spread_invalid_mode_raises(toy_gaussian_cloud):
    atom_positions, ff_a, ff_b, _, voxel_size = toy_gaussian_cloud
    volume = cxs.GaussianMixtureVolume(atom_positions, ff_a, ff_b / (8.0 * jnp.pi**2))
    with (
        pytest.warns(FutureWarning, match="with_calibration"),
        pytest.raises(ValueError, match="mode"),
    ):
        cxs.suggest_n_spread(volume, voxel_size, mode="bogus")  # type: ignore[arg-type]


def test_suggest_n_spread_output_is_plain_python_not_jax():
    """`suggest_n_spread` must be usable to set `n_spread` (a static,
    shape-determining argument), so its outputs must be plain Python `int`s
    -- not 0-d JAX/numpy arrays, which would be the wrong type to use as a
    static argument and would signal that the function accidentally
    round-tripped through JAX instead of staying eager/numpy-only
    throughout.
    """
    volume = cxs.GaussianMixtureVolume(
        np.zeros((1, 3)),
        amplitudes=jnp.array([[1.0, 0.5]]),
        variances=jnp.array([[0.1, 0.05]]),
    )
    with pytest.warns(FutureWarning, match="with_calibration"):
        global_n_spread = cxs.suggest_n_spread(volume, 1.0, mode="global")
        termwise_n_spread = cxs.suggest_n_spread(volume, 1.0, mode="termwise")
    assert type(global_n_spread) is int
    assert all(type(n) is int for n in termwise_n_spread)


def test_make_frequencies_1d_rfft():
    shape_u, p = (12, 10), jnp.asarray(1.3)
    full = make_frequencies_1d(shape_u, p, modeord=1)
    rfft = make_frequencies_1d(shape_u, p, modeord=1, outputs_rfft=True)
    np.testing.assert_allclose(rfft[0], jnp.fft.rfftfreq(shape_u[-1], p))
    np.testing.assert_allclose(rfft[1], full[1])
    with pytest.raises(ValueError, match="modeord"):
        make_frequencies_1d(shape_u, p, modeord=0, outputs_rfft=True)


# ── GaussianMixtureProjection: sampling modes ────────────────────────────────


def _corner_mask(shape):
    """True except at an rfft's bin where both axes are at an even Nyquist, which four
    frequencies share and `GaussianFourierProjection` fills from the opposite corner."""
    mask = np.ones((shape[0], shape[1] // 2 + 1), bool)
    if shape[0] % 2 == 0 and shape[1] % 2 == 0:
        mask[shape[0] // 2, -1] = False
    return mask


def _max_shell_relative_error(a, b, image_config):
    """The largest relative L2 error of rfft spectrum `a` against `b` over radial
    shells, with the corners beyond Nyquist as one shell, leaving out the bin
    `_corner_mask` excludes."""
    n_y, n_x = image_config.padded_shape
    pixel_size = float(image_config.pixel_size)
    frequencies_y = np.fft.fftfreq(n_y, pixel_size)[:, None]
    frequencies_x = np.fft.rfftfreq(n_x, pixel_size)
    radius = 2 * pixel_size * np.hypot(frequencies_y, frequencies_x)
    n_shells = min(n_y, n_x) // 2
    shells = np.minimum(np.floor(radius * n_shells), n_shells)
    a, b = np.asarray(a), np.asarray(b)
    keep = _corner_mask((n_y, n_x))
    return max(
        np.linalg.norm((a - b)[keep & (shells == s)])
        / np.linalg.norm(b[keep & (shells == s)])
        for s in np.unique(shells)
    )


def _blur_variance(p, r):
    """The blur that keeps folded-in content below 1e-2 at pixel size `p` and
    upsampling factor `r`."""
    return p**2 * np.log(200) / (2 * np.pi**2 * r * (r - 1))


def _make_gaussian_volumes(positions, variance):
    gaussian_volume = cxs.GaussianMixtureVolume(
        positions, amplitudes=1.0, variances=variance
    )
    atom_volume = cxs.GaussianFourierVolume(
        positions=positions,
        kernel_fns=im.FourierGaussian(b_factor=8 * np.pi**2 * variance),
    )
    return gaussian_volume, atom_volume


class TestGMMSamplingModes:
    exact_integrator = cxs.GaussianFourierProjection(eps=1e-9)

    @pytest.mark.parametrize("n_spread", (None, 11))
    def test_average_ignores_point_only_args(self, pdb_info, n_spread):
        volume, _ = _make_gaussian_volumes(pdb_info[0], 0.5)
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        default = cxs.GaussianMixtureProjection(n_spread=n_spread)
        ignored = cxs.GaussianMixtureProjection(
            n_spread=n_spread, upsample_factor=3, blur_variance=0.5
        )
        np.testing.assert_array_equal(
            ignored.integrate(volume, image_config),
            default.integrate(volume, image_config),
        )

    @pytest.mark.parametrize("variance", (0.05, 0.5))
    @pytest.mark.parametrize("shape", ((32, 32), (31, 31), (31, 32), (32, 30)))
    @pytest.mark.parametrize("upsample_factor", (2, 3))
    def test_point_matches_exact(self, pdb_info, upsample_factor, shape, variance):
        gaussian_volume, atom_volume = _make_gaussian_volumes(pdb_info[0], variance)
        image_config = cxs.BasicImageConfig(shape, 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode="point",
            upsample_factor=upsample_factor,
            blur_variance=_blur_variance(1.0, upsample_factor),
        )
        projection = integrator.integrate(gaussian_volume, image_config)
        exact = self.exact_integrator.integrate(atom_volume, image_config)
        assert _max_shell_relative_error(projection, exact, image_config) <= 1e-2

    @pytest.mark.parametrize("n_spread", (None, 11))
    def test_point_by_default_samples_the_projection(self, n_spread):
        x0, y0, variance = 0.3, -1.7, 0.5
        volume = cxs.GaussianMixtureVolume(
            np.array([[x0, y0, 0.0]]), amplitudes=1.0, variances=variance
        )
        image_config = cxs.BasicImageConfig((16, 16), 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode="point", n_spread=n_spread
        )
        projection = integrator.integrate(volume, image_config, outputs_real_space=True)
        y, x = np.meshgrid(np.arange(16) - 8.0, np.arange(16) - 8.0, indexing="ij")
        r_squared = (x - x0) ** 2 + (y - y0) ** 2
        expected = np.exp(-r_squared / (2 * variance)) / (2 * np.pi * variance)
        np.testing.assert_allclose(projection, expected, atol=1e-10)

    def test_defaults(self):
        integrator = cxs.GaussianMixtureProjection()
        assert integrator.sampling_mode == "average"
        assert integrator.upsample_factor == 1

    @pytest.mark.parametrize(
        "kwargs, keyword",
        (
            ({"upsample_factor": 0}, "upsample_factor"),
            ({"upsample_factor": 1.5}, "upsample_factor"),
            ({"blur_variance": -1.0}, "blur_variance"),
        ),
    )
    def test_invalid_values(self, kwargs, keyword):
        with pytest.raises(ValueError, match=keyword):
            cxs.GaussianMixtureProjection(sampling_mode="point", **kwargs)

    @pytest.mark.parametrize(
        "shape, new_shape", (((64, 64), (32, 32)), ((66, 66), (33, 33)))
    )
    def test_point_nests_under_fourier_crop(self, shape, new_shape):
        positions = np.random.default_rng(0).uniform(-8.0, 8.0, size=(20, 3))
        volume, _ = _make_gaussian_volumes(positions, 0.6)
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode="point", upsample_factor=4
        )
        fine = integrator.integrate(
            volume,
            cxs.BasicImageConfig(shape, 1.0, voltage_in_kilovolts=300.0),
            outputs_real_space=True,
        )
        cropped = im.fourier_crop_to_shape(
            fine, new_shape, outputs_real_space=False, preserve_mean=True
        )
        coarse = integrator.integrate(
            volume,
            cxs.BasicImageConfig(
                new_shape, shape[0] / new_shape[0], voltage_in_kilovolts=300.0
            ),
        )
        np.testing.assert_allclose(cropped, coarse, atol=1e-10 * np.abs(coarse).max())

    def test_average_nests_under_block_mean(self):
        positions = np.random.default_rng(1).uniform(-6.0, 6.0, size=(20, 3))
        integrator = cxs.GaussianMixtureProjection(sampling_mode="average")

        def render(positions, shape, pixel_size):
            volume, _ = _make_gaussian_volumes(positions, 0.3)
            image_config = cxs.BasicImageConfig(
                shape, pixel_size, voltage_in_kilovolts=300.0
            )
            return np.asarray(
                integrator.integrate(volume, image_config, outputs_real_space=True)
            )

        fine = render(positions, (32, 32), 1.0)
        # With an even coarse size, each block's center sits half a fine pixel above
        # its coarse pixel's center on both axes
        coarse = render(positions - np.array([0.5, 0.5, 0.0]), (16, 16), 2.0)
        block_mean = fine.reshape(16, 2, 16, 2).mean(axis=(1, 3))
        np.testing.assert_allclose(block_mean, coarse, atol=1e-10 * np.abs(coarse).max())

    def test_point_traced_pixel_size(self, pdb_info):
        volume, _ = _make_gaussian_volumes(pdb_info[0], 0.05)
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode="point", upsample_factor=2, blur_variance=_blur_variance(1.0, 2)
        )

        def project(pixel_size):
            image_config = cxs.BasicImageConfig(
                (31, 32), pixel_size, voltage_in_kilovolts=300.0
            )
            return integrator.integrate(volume, image_config)

        np.testing.assert_allclose(
            jax.jit(project)(jnp.asarray(1.1)), project(1.1), rtol=1e-10, atol=1e-12
        )

    def test_point_real_space_matches_fourier(self, pdb_info):
        volume, _ = _make_gaussian_volumes(pdb_info[0], 0.05)
        image_config = cxs.BasicImageConfig((31, 32), 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode="point",
            upsample_factor=2,
            blur_variance=_blur_variance(1.0, 2),
        )
        real = integrator.integrate(volume, image_config, outputs_real_space=True)
        fourier = integrator.integrate(volume, image_config)
        np.testing.assert_allclose(
            real,
            jnp.fft.irfftn(fourier, s=image_config.padded_shape),
            atol=1e-12 * np.abs(real).max(),
        )

    def test_point_with_shape_field(self, pdb_info):
        # Even, so the 2n grid's corner bin, filled differently by the reference,
        # crops to the n grid's corner bin, which `_max_shell_relative_error` leaves out
        n = 32
        gaussian_volume, atom_volume = _make_gaussian_volumes(pdb_info[0], 0.05)
        image_config = cxs.BasicImageConfig((n, n), 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection(
            shape=(2 * n, 2 * n),
            sampling_mode="point",
            upsample_factor=2,
            blur_variance=_blur_variance(1.0, 2),
        )
        exact_integrator = cxs.GaussianFourierProjection(eps=1e-9, shape=(2 * n, 2 * n))
        projection = integrator.integrate(gaussian_volume, image_config)
        exact = exact_integrator.integrate(atom_volume, image_config)
        assert projection.shape == (n, n // 2 + 1)
        assert _max_shell_relative_error(projection, exact, image_config) <= 1e-2

    @pytest.mark.parametrize("n_spread", (None, 11))
    def test_point_n_batches_agree(self, pdb_info, n_spread):
        volume, _ = _make_gaussian_volumes(pdb_info[0], 0.05)
        image_config = cxs.BasicImageConfig((31, 32), 1.0, voltage_in_kilovolts=300.0)
        kwargs = dict(
            sampling_mode="point",
            upsample_factor=2,
            blur_variance=_blur_variance(1.0, 2),
            n_spread=n_spread,
        )
        reference = cxs.GaussianMixtureProjection(**kwargs).integrate(
            volume, image_config
        )
        batched = cxs.GaussianMixtureProjection(n_batches=2, **kwargs).integrate(
            volume, image_config
        )
        np.testing.assert_allclose(
            batched, reference, atol=1e-12 * np.abs(reference).max()
        )

    def test_point_gradients_agree_between_backends(self, pdb_info):
        image_config = cxs.BasicImageConfig((31, 32), 1.0, voltage_in_kilovolts=300.0)
        kwargs = dict(
            sampling_mode="point", upsample_factor=2, blur_variance=_blur_variance(1.0, 2)
        )

        def make_grad_fn(integrator):
            def loss(positions):
                volume = cxs.GaussianMixtureVolume(positions, 1.0, 0.05)
                projection = integrator.integrate(volume, image_config)
                return jnp.sum(jnp.abs(projection) ** 2)

            return jax.grad(loss)

        positions = jnp.asarray(pdb_info[0])
        dense = make_grad_fn(cxs.GaussianMixtureProjection(**kwargs))(positions)
        spread = make_grad_fn(cxs.GaussianMixtureProjection(n_spread=15, **kwargs))(
            positions
        )
        np.testing.assert_allclose(
            spread, dense, rtol=1e-6, atol=1e-6 * np.abs(dense).max()
        )

    def test_point_gradients(self, pdb_info):
        shape, variance, pixel_size = (31, 32), 0.05, 1.0
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode="point",
            upsample_factor=2,
            blur_variance=_blur_variance(pixel_size, 2),
        )

        # Random complex weights over the inner half of the band, so that the loss
        # sees phases (center shifts) where the spectrum is accurate to well below 1e-2
        n_y, n_x = shape
        key_re, key_im = jax.random.split(jax.random.key(0))
        weights = jax.random.normal(key_re, (n_y, n_x // 2 + 1)) + 1j * (
            jax.random.normal(key_im, (n_y, n_x // 2 + 1))
        )
        radius = (
            2
            * pixel_size
            * jnp.hypot(
                jnp.fft.fftfreq(n_y, pixel_size)[:, None],
                jnp.fft.rfftfreq(n_x, pixel_size),
            )
        )
        weights = weights * (radius < 0.5)

        def make_grad_fn(volume_index, integrator):
            def loss(positions, variance, pixel_size):
                volume = _make_gaussian_volumes(positions, variance)[volume_index]
                image_config = cxs.BasicImageConfig(
                    shape, pixel_size, voltage_in_kilovolts=300.0
                )
                spectrum = integrator.integrate(volume, image_config)
                return jnp.sum(jnp.real(spectrum * weights))

            return jax.grad(loss, argnums=(0, 1, 2))

        args = (jnp.asarray(pdb_info[0]), jnp.asarray(variance), jnp.asarray(pixel_size))
        grads = make_grad_fn(0, integrator)(*args)
        exact_grads = make_grad_fn(1, self.exact_integrator)(*args)
        for grad, exact_grad in zip(grads, exact_grads):
            error = np.linalg.norm(grad - exact_grad) / np.linalg.norm(exact_grad)
            assert error <= 1e-2

    def test_point_float32(self, pdb_info):
        gaussian_volume, atom_volume = _make_gaussian_volumes(pdb_info[0], 0.05)
        image_config = cxs.BasicImageConfig((31, 32), 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection(
            sampling_mode="point",
            upsample_factor=2,
            blur_variance=_blur_variance(1.0, 2),
        )
        exact = self.exact_integrator.integrate(atom_volume, image_config)
        with jax.enable_x64(False):
            projection = integrator.integrate(gaussian_volume, image_config)
        assert projection.dtype == jnp.complex64
        assert _max_shell_relative_error(projection, exact, image_config) <= 1e-2


def _make_two_component_volumes(positions, variances=(0.05, 0.5)):
    gaussian_volume = cxs.GaussianMixtureVolume(
        positions,
        amplitudes=np.ones((len(positions), 2)),
        variances=np.broadcast_to(variances, (len(positions), 2)),
    )
    atom_volume = cxs.GaussianFourierVolume(
        positions=(positions, positions),
        kernel_fns=tuple(
            im.FourierGaussian(b_factor=8 * np.pi**2 * v) for v in variances
        ),
    )
    return gaussian_volume, atom_volume


class TestGMMWithCalibration:
    def test_with_calibration_blur_formula(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection.with_calibration(
            volume,
            image_config,
            sampling_mode="point",
            upsample_factor=2,
        )
        # Tops up the narrowest component, of variance 0.05, to what the grid needs
        required = np.log(200) / (4 * np.pi**2)
        assert integrator.blur_variance == pytest.approx(required - 0.05)

    def test_with_calibration_no_blur_for_wide_atoms(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0], variances=(0.2, 0.5))
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection.with_calibration(
            volume, image_config, sampling_mode="point", upsample_factor=2
        )
        assert integrator.blur_variance == 0.0

    def test_with_calibration_sizes_n_spread_on_blurred_fine_grid(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection.with_calibration(
            volume,
            image_config,
            sampling_mode="point",
            upsample_factor=2,
        )
        blurred = eqx.tree_at(
            lambda v: v.variances, volume, volume.variances + integrator.blur_variance
        )
        expected = n_spread_per_variance(blurred.variances, 0.5, 4.0).ravel()
        assert isinstance(integrator.n_spread, dict)
        np.testing.assert_array_equal(_widths_of(integrator.n_spread), expected)

    def test_with_calibration_average(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection.with_calibration(volume, image_config)
        assert integrator.blur_variance == 0.0
        expected = n_spread_per_variance(volume.variances, 1.0, 4.0).ravel()
        np.testing.assert_array_equal(_widths_of(integrator.n_spread), expected)

    def test_with_calibration_defaults_to_upsample_factor_2(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        for sampling_mode in ("average", "point"):
            integrator = cxs.GaussianMixtureProjection.with_calibration(
                volume, image_config, sampling_mode=sampling_mode
            )
            assert integrator.upsample_factor == 2

    def test_with_calibration_refuses_factor_1(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        with pytest.raises(
            ValueError, match="with_calibration.*point.*upsample_factor.*1"
        ):
            cxs.GaussianMixtureProjection.with_calibration(
                volume,
                image_config,
                sampling_mode="point",
                upsample_factor=1,
            )

    @pytest.mark.parametrize("aliasing_tolerance", (0.0, -1e-2, 2.0, 5.0))
    def test_with_calibration_invalid_aliasing_tolerance(
        self, pdb_info, aliasing_tolerance
    ):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        image_config = cxs.BasicImageConfig((32, 32), 1.0, voltage_in_kilovolts=300.0)
        with pytest.raises(ValueError, match="aliasing_tolerance"):
            cxs.GaussianMixtureProjection.with_calibration(
                volume,
                image_config,
                aliasing_tolerance=aliasing_tolerance,
                sampling_mode="point",
                upsample_factor=2,
            )

    @pytest.mark.parametrize("float32", (False, True))
    @pytest.mark.parametrize("shape", ((32, 30), (31, 31)))
    @pytest.mark.parametrize("upsample_factor", (2, 3))
    def test_calibrated_point_within_tolerance(
        self, pdb_info, upsample_factor, shape, float32
    ):
        gaussian_volume, atom_volume = _make_two_component_volumes(pdb_info[0])
        image_config = cxs.BasicImageConfig(shape, 1.0, voltage_in_kilovolts=300.0)
        integrator = cxs.GaussianMixtureProjection.with_calibration(
            gaussian_volume,
            image_config,
            sampling_mode="point",
            upsample_factor=upsample_factor,
        )
        exact = TestGMMSamplingModes.exact_integrator.integrate(atom_volume, image_config)
        with jax.enable_x64(not float32):
            projection = integrator.integrate(gaussian_volume, image_config)
        assert _max_shell_relative_error(projection, exact, image_config) <= 1e-2


# ── GaussianMixtureRenderFn: sampling modes ───────────────────────────────────


def _max_shell_relative_error_3d(a, b, shape, voxel_size):
    """`_max_shell_relative_error` for rfftn spectra of voxel grids."""
    n_z, n_y, n_x = shape
    k_z = np.fft.fftfreq(n_z, voxel_size)[:, None, None]
    k_y = np.fft.fftfreq(n_y, voxel_size)[None, :, None]
    k_x = np.fft.rfftfreq(n_x, voxel_size)[None, None, :]
    radius = 2 * voxel_size * np.sqrt(k_z**2 + k_y**2 + k_x**2)
    n_shells = min(shape) // 2
    shells = np.minimum(np.floor(radius * n_shells), n_shells)
    a, b = np.asarray(a), np.asarray(b)
    return max(
        np.linalg.norm((a - b)[shells == s]) / np.linalg.norm(b[shells == s])
        for s in np.unique(shells)
    )


class TestRenderSamplingModes:
    def test_render_defaults(self):
        render_fn = cxs.GaussianMixtureRenderFn((8, 8, 8), 1.0)
        assert render_fn.sampling_mode == "average"
        assert render_fn.upsample_factor == 1
        assert render_fn.blur_variance == 0.0

    def test_render_invalid_args(self):
        with pytest.raises(ValueError, match="sampling_mode"):
            cxs.GaussianMixtureRenderFn((8, 8, 8), 1.0, sampling_mode="box")  # type: ignore
        for factor in (0, 1.5):
            with pytest.raises(ValueError, match="upsample_factor"):
                cxs.GaussianMixtureRenderFn((8, 8, 8), 1.0, upsample_factor=factor)  # type: ignore
        with pytest.raises(ValueError, match="blur_variance"):
            cxs.GaussianMixtureRenderFn((8, 8, 8), 1.0, blur_variance=-0.1)

    @pytest.mark.parametrize("n_spread", (None, 11))
    def test_render_average_ignores_point_only_args(self, pdb_info, n_spread):
        volume, _ = _make_gaussian_volumes(pdb_info[0], 0.5)
        shape = (32, 32, 32)
        default = cxs.GaussianMixtureRenderFn(shape, 1.0, n_spread=n_spread)
        ignored = cxs.GaussianMixtureRenderFn(
            shape, 1.0, n_spread=n_spread, upsample_factor=3, blur_variance=0.5
        )
        np.testing.assert_array_equal(ignored(volume), default(volume))

    @pytest.mark.parametrize("n_spread", (None, 11))
    def test_render_point_by_default_samples(self, n_spread):
        center, variance, shape = np.array([0.3, -1.7, 0.6]), 0.5, (16, 16, 16)
        volume = cxs.GaussianMixtureVolume(
            center[None], amplitudes=1.0, variances=variance
        )
        render_fn = cxs.GaussianMixtureRenderFn(
            shape, 1.0, sampling_mode="point", n_spread=n_spread
        )
        r_squared = np.sum(
            (np.asarray(make_coordinate_grid(shape, 1.0)) - center) ** 2, -1
        )
        expected = np.exp(-r_squared / (2 * variance)) / (2 * np.pi * variance) ** 1.5
        np.testing.assert_allclose(render_fn(volume), expected, atol=1e-10)

    @pytest.mark.parametrize("variance", (0.05, 0.5))
    @pytest.mark.parametrize("shape", ((32, 32, 32), (31, 31, 31), (32, 31, 30)))
    @pytest.mark.parametrize("upsample_factor", (2, 3))
    def test_render_point_matches_exact(self, pdb_info, upsample_factor, shape, variance):
        gaussian_volume, atom_volume = _make_gaussian_volumes(pdb_info[0], variance)
        render_fn = cxs.GaussianMixtureRenderFn(
            shape,
            1.0,
            sampling_mode="point",
            upsample_factor=upsample_factor,
            blur_variance=_blur_variance(1.0, upsample_factor),
        )
        exact = cxs.GaussianFourierRenderFn(shape, 1.0, eps=1e-10)(atom_volume)
        error = _max_shell_relative_error_3d(
            jnp.fft.rfftn(render_fn(gaussian_volume)), jnp.fft.rfftn(exact), shape, 1.0
        )
        assert error <= 1e-2

    @pytest.mark.parametrize("n_spread", (None, 21))
    def test_render_point_even_nyquist_planes_match_analytic(self, n_spread):
        # Check the even Nyquist planes against the spectrum at `-n/2`
        shape, variance, r = (16, 14, 12), 0.5, 2
        centers = np.random.default_rng(0).uniform(-3.0, 3.0, size=(5, 3))
        volume = cxs.GaussianMixtureVolume(centers, amplitudes=1.0, variances=variance)
        blur_variance = np.log(3 / 1e-6) / (2 * np.pi**2 * r * (r - 1))
        render_fn = cxs.GaussianMixtureRenderFn(
            shape,
            1.0,
            sampling_mode="point",
            upsample_factor=r,
            blur_variance=blur_variance,
            n_spread=n_spread,
        )
        spectrum = np.fft.rfftn(np.asarray(render_fn(volume)))
        k_z, k_y = np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1])
        k_x = np.fft.rfftfreq(shape[2])
        q = np.stack(np.meshgrid(k_x, k_y, k_z, indexing="ij"), -1).transpose(2, 1, 0, 3)
        # Samples at `(i - n // 2)`: a phase of `exp(-2 pi i k (n // 2))` per axis
        phase = np.exp(-2j * np.pi * (q @ (np.array(shape[::-1]) // 2)))
        expected = phase * np.sum(
            np.exp(-2 * np.pi**2 * variance * np.sum(q**2, -1))[..., None]
            * np.exp(-2j * np.pi * (q @ centers.T)),
            -1,
        )
        # On the `k_x = 0` and `k_x` Nyquist columns `irfftn` keeps hermitian parts
        planes = (spectrum[shape[0] // 2, :, 1:-1], spectrum[:, shape[1] // 2, 1:-1])
        expected_planes = (
            expected[shape[0] // 2, :, 1:-1],
            expected[:, shape[1] // 2, 1:-1],
        )
        for plane, expected_plane in zip(planes, expected_planes):
            np.testing.assert_allclose(
                plane, expected_plane, atol=1e-4 * np.abs(expected).max()
            )

    @pytest.mark.parametrize("n_spread", (None, 11))
    def test_render_point_n_batches_agree(self, pdb_info, n_spread):
        volume, _ = _make_gaussian_volumes(pdb_info[0], 0.05)
        kwargs = dict(
            sampling_mode="point",
            upsample_factor=2,
            blur_variance=_blur_variance(1.0, 2),
            n_spread=n_spread,
        )
        reference = cxs.GaussianMixtureRenderFn((31, 32, 30), 1.0, **kwargs)(volume)
        batched = cxs.GaussianMixtureRenderFn((31, 32, 30), 1.0, n_batches=2, **kwargs)(
            volume
        )
        np.testing.assert_allclose(
            batched, reference, atol=1e-12 * np.abs(reference).max()
        )

    @pytest.mark.parametrize("outputs_rfft", (True, False))
    @pytest.mark.parametrize("fftshifted", (True, False))
    def test_render_point_fourier_outputs(self, pdb_info, outputs_rfft, fftshifted):
        volume, _ = _make_gaussian_volumes(pdb_info[0], 0.05)
        render_fn = cxs.GaussianMixtureRenderFn(
            (31, 32, 30),
            1.0,
            sampling_mode="point",
            upsample_factor=2,
            blur_variance=_blur_variance(1.0, 2),
        )
        real = render_fn(volume)
        fourier = render_fn(
            volume,
            outputs_real_space=False,
            outputs_rfft=outputs_rfft,
            fftshifted=fftshifted,
        )
        if outputs_rfft:
            expected = jnp.fft.rfftn(real)
            expected = jnp.fft.fftshift(expected, axes=(0, 1)) if fftshifted else expected
        else:
            expected = jnp.fft.fftn(real)
            expected = jnp.fft.fftshift(expected) if fftshifted else expected
        np.testing.assert_allclose(fourier, expected, atol=1e-10 * np.abs(expected).max())

    def test_render_point_traced_voxel_size(self, pdb_info):
        volume, _ = _make_gaussian_volumes(pdb_info[0], 0.05)

        def render(voxel_size):
            return cxs.GaussianMixtureRenderFn(
                (31, 32, 30),
                voxel_size,
                sampling_mode="point",
                upsample_factor=2,
                blur_variance=_blur_variance(1.0, 2),
            )(volume)

        np.testing.assert_allclose(
            jax.jit(render)(jnp.asarray(1.1)), render(1.1), rtol=1e-10, atol=1e-12
        )

    def test_render_point_gradients_agree_between_backends(self, pdb_info):
        kwargs = dict(
            sampling_mode="point", upsample_factor=2, blur_variance=_blur_variance(1.0, 2)
        )

        def make_grad_fn(render_fn):
            def loss(positions):
                volume = cxs.GaussianMixtureVolume(positions, 1.0, 0.05)
                return jnp.sum(render_fn(volume) ** 2)

            return jax.grad(loss)

        positions = jnp.asarray(pdb_info[0])
        shape = (31, 32, 30)
        dense = make_grad_fn(cxs.GaussianMixtureRenderFn(shape, 1.0, **kwargs))(positions)
        spread = make_grad_fn(
            cxs.GaussianMixtureRenderFn(shape, 1.0, n_spread=15, **kwargs)
        )(positions)
        np.testing.assert_allclose(
            spread, dense, rtol=1e-6, atol=1e-6 * np.abs(dense).max()
        )

    def test_render_point_float32(self, pdb_info):
        shape = (31, 32, 30)
        gaussian_volume, atom_volume = _make_gaussian_volumes(pdb_info[0], 0.05)
        render_fn = cxs.GaussianMixtureRenderFn(
            shape,
            1.0,
            sampling_mode="point",
            upsample_factor=2,
            blur_variance=_blur_variance(1.0, 2),
        )
        exact = cxs.GaussianFourierRenderFn(shape, 1.0, eps=1e-10)(atom_volume)
        with jax.enable_x64(False):
            rendered = render_fn(gaussian_volume)
        assert rendered.dtype == jnp.float32
        error = _max_shell_relative_error_3d(
            jnp.fft.rfftn(rendered), jnp.fft.rfftn(exact), shape, 1.0
        )
        assert error <= 1e-2


class TestRenderWithCalibration:
    shape = (32, 32, 32)

    def test_render_with_calibration_blur_formula(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        render_fn = cxs.GaussianMixtureRenderFn.with_calibration(
            volume, self.shape, 1.0, sampling_mode="point", upsample_factor=2
        )
        # Three folds meet at the band's corners in 3D
        required = np.log(300) / (4 * np.pi**2)
        assert render_fn.blur_variance == pytest.approx(required - 0.05)

    def test_render_with_calibration_no_blur_for_wide_atoms(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0], variances=(0.2, 0.5))
        render_fn = cxs.GaussianMixtureRenderFn.with_calibration(
            volume, self.shape, 1.0, sampling_mode="point", upsample_factor=2
        )
        assert render_fn.blur_variance == 0.0

    def test_render_with_calibration_sizes_n_spread_on_blurred_fine_grid(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        render_fn = cxs.GaussianMixtureRenderFn.with_calibration(
            volume, self.shape, 1.0, sampling_mode="point", upsample_factor=2
        )
        blurred = eqx.tree_at(
            lambda v: v.variances, volume, volume.variances + render_fn.blur_variance
        )
        expected = n_spread_per_variance(blurred.variances, 0.5, 4.0).ravel()
        assert isinstance(render_fn.n_spread, dict)
        np.testing.assert_array_equal(_widths_of(render_fn.n_spread), expected)

    def test_render_with_calibration_average(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        render_fn = cxs.GaussianMixtureRenderFn.with_calibration(volume, self.shape, 1.0)
        assert render_fn.blur_variance == 0.0
        expected = n_spread_per_variance(volume.variances, 1.0, 4.0).ravel()
        np.testing.assert_array_equal(_widths_of(render_fn.n_spread), expected)

    def test_render_with_calibration_defaults_to_upsample_factor_2(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        for sampling_mode in ("average", "point"):
            render_fn = cxs.GaussianMixtureRenderFn.with_calibration(
                volume, self.shape, 1.0, sampling_mode=sampling_mode
            )
            assert render_fn.upsample_factor == 2

    def test_render_with_calibration_refuses_factor_1(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        with pytest.raises(
            ValueError, match="with_calibration.*point.*upsample_factor.*1"
        ):
            cxs.GaussianMixtureRenderFn.with_calibration(
                volume, self.shape, 1.0, sampling_mode="point", upsample_factor=1
            )

    @pytest.mark.parametrize("aliasing_tolerance", (0.0, -1e-2, 3.0, 5.0))
    def test_render_with_calibration_invalid_aliasing_tolerance(
        self, pdb_info, aliasing_tolerance
    ):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        with pytest.raises(ValueError, match="aliasing_tolerance"):
            cxs.GaussianMixtureRenderFn.with_calibration(
                volume,
                self.shape,
                1.0,
                aliasing_tolerance=aliasing_tolerance,
                sampling_mode="point",
            )

    def test_render_with_calibration_accepts_tolerance_below_3(self, pdb_info):
        volume, _ = _make_two_component_volumes(pdb_info[0])
        render_fn = cxs.GaussianMixtureRenderFn.with_calibration(
            volume, self.shape, 1.0, aliasing_tolerance=2.5, sampling_mode="point"
        )
        assert render_fn.blur_variance >= 0.0

    @pytest.mark.parametrize("float32", (False, True))
    @pytest.mark.parametrize("shape", ((32, 32, 30), (31, 31, 31)))
    @pytest.mark.parametrize("upsample_factor", (2, 3))
    def test_calibrated_render_point_within_tolerance(
        self, pdb_info, upsample_factor, shape, float32
    ):
        gaussian_volume, atom_volume = _make_two_component_volumes(pdb_info[0])
        render_fn = cxs.GaussianMixtureRenderFn.with_calibration(
            gaussian_volume,
            shape,
            1.0,
            sampling_mode="point",
            upsample_factor=upsample_factor,
        )
        exact = cxs.GaussianFourierRenderFn(shape, 1.0, eps=1e-10)(atom_volume)
        with jax.enable_x64(not float32):
            rendered = render_fn(gaussian_volume)
        error = _max_shell_relative_error_3d(
            jnp.fft.rfftn(rendered), jnp.fft.rfftn(exact), shape, 1.0
        )
        assert error <= 1e-2


# ── GaussianFourier: sampling modes ───────────────────────────────────────────


@pytest.mark.parametrize(
    "shape, new_shape", (((64, 64), (32, 32)), ((66, 66), (33, 33)), ((64, 64), (31, 31)))
)
def test_fft_point_nests_under_fourier_crop(shape, new_shape):
    positions = np.random.default_rng(0).uniform(-8.0, 8.0, size=(20, 3))
    _, atom_volume = _make_gaussian_volumes(positions, 0.6)
    integrator = cxs.GaussianFourierProjection(eps=1e-9)
    fine = integrator.integrate(
        atom_volume,
        cxs.BasicImageConfig(shape, 1.0, voltage_in_kilovolts=300.0),
        outputs_real_space=True,
    )
    cropped = np.asarray(
        im.fourier_crop_to_shape(
            fine, new_shape, outputs_real_space=False, preserve_mean=True
        )
    )
    coarse = np.asarray(
        integrator.integrate(
            atom_volume,
            cxs.BasicImageConfig(
                new_shape, shape[0] / new_shape[0], voltage_in_kilovolts=300.0
            ),
        )
    )
    mask = _corner_mask(new_shape)
    # The NUFFT is least accurate at the edge of its band, here the Nyquist lines
    np.testing.assert_allclose(
        cropped[mask],
        coarse[mask],
        atol=1e-6 * np.abs(coarse).max(),
    )


@pytest.mark.parametrize(
    "make",
    (
        lambda **kwargs: cxs.GaussianFourierProjection(**kwargs),
        lambda **kwargs: cxs.GaussianFourierRenderFn((8, 8, 8), 1.0, **kwargs),
    ),
    ids=("projection", "render_fn"),
)
def test_fft_is_point_only(make):
    assert make().sampling_mode == "point"
    assert "sampling_mode='point'" in repr(make())
    with pytest.raises(TypeError):
        make(sampling_mode="average")


def _fourier_gaussian_volume(dtype, n_atoms=4):
    positions = np.zeros((n_atoms, 3), dtype=dtype)
    return cxs.GaussianFourierVolume(
        positions=positions, kernel_fns=im.FourierGaussian(b_factor=1.0)
    )


def _projection_config(shape, dtype=np.float32):
    return cxs.BasicImageConfig(shape, dtype(1.0), voltage_in_kilovolts=300.0)


@pytest.mark.parametrize(
    "integrator, shape, dtype, kwargs, match, forbidden",
    [
        pytest.param(
            cxs.GaussianFourierProjection,
            (1024, 1024),
            np.float32,
            dict(eps=1e-6),
            r"GaussianFourierProjection\(eps=1e-06\)[\s\S]*1024 x 1024[\s\S]*"
            r"float32[\s\S]*6\.04e-05[\s\S]*at least 6\.1e-05[\s\S]*jax_enable_x64",
            (),
            id="projection-rounding-floor",
        ),
        pytest.param(
            cxs.GaussianFourierProjection,
            (32, 32),
            np.float64,
            dict(eps=1e-10, upsample_factor=1.25),
            r"upsample_factor=1\.25[\s\S]*at least 1\.27[\s\S]*\"auto\"",
            (),
            id="projection-min-upsample-factor",
        ),
        pytest.param(
            cxs.GaussianFourierProjection,
            (4, 4),
            np.float32,
            dict(eps=3e-7),
            r"4 x 4[\s\S]*float32[\s\S]*up to 2\.5[\s\S]*increase `eps`",
            (),
            id="projection-auto-unreachable",
        ),
        pytest.param(
            cxs.GaussianFourierProjection,
            (4, 4),
            np.float32,
            dict(eps=3e-7, upsample_factor=2.0),
            r"at least 3\.97",
            ("auto",),
            id="projection-min-upsample-factor-above-auto-range",
        ),
        pytest.param(
            cxs.GaussianFourierProjection,
            (2, 2),
            np.float64,
            dict(eps=4e-16, upsample_factor=2.0),
            r"no `upsample_factor`[\s\S]*increase `eps`",
            ('"auto"',),
            id="projection-no-upsample-factor-reaches-eps",
        ),
        pytest.param(
            cxs.GaussianFourierRenderFn,
            (64, 64, 64),
            np.float32,
            dict(eps=1e-6),
            r"GaussianFourierRenderFn\(eps=1e-06\)[\s\S]*64 x 64 x 64[\s\S]*"
            r"float32[\s\S]*4\.6[0-9]e-06[\s\S]*jax_enable_x64",
            (),
            id="render-fn-rounding-floor",
        ),
        pytest.param(
            cxs.GaussianFourierRenderFn,
            (16, 16, 16),
            np.float64,
            dict(eps=1e-10, upsample_factor=1.25),
            r"upsample_factor=1\.25[\s\S]*kernel width in use, 16[\s\S]*at least "
            r"1\.28[\s\S]*\"auto\"",
            (),
            id="render-fn-min-upsample-factor",
        ),
    ],
)
def test_fourier_nufft_limits_raise(integrator, shape, dtype, kwargs, match, forbidden):
    volume = _fourier_gaussian_volume(dtype)
    with jax.enable_x64(False) if dtype == np.float32 else contextlib.nullcontext():
        with pytest.raises(ValueError, match=match) as e:
            if integrator is cxs.GaussianFourierProjection:
                integrator(**kwargs).integrate(volume, _projection_config(shape, dtype))
            else:
                integrator(shape, dtype(1.0), **kwargs)(volume)
    for text in forbidden:
        assert text not in str(e.value)


@_skip_without_jax_finufft
def test_fourier_projection_jax_finufft_skips_checks(monkeypatch):
    from cryojax.simulator._volume import gaussian_fourier

    def fail(*args, **kwargs):
        raise AssertionError("jax-finufft is not checked by cryoJAX")

    monkeypatch.setattr(_nufft, "CRYOJAX_FINUFFT_BACKEND", "jax-finufft")
    monkeypatch.setattr(gaussian_fourier, "CRYOJAX_FINUFFT_BACKEND", "jax-finufft")
    monkeypatch.setattr(_nufft, "nufft_accuracy_limits", fail)
    monkeypatch.setattr(gaussian_fourier, "nufft_accuracy_limits", fail)
    volume = _fourier_gaussian_volume(np.float64)
    # finufft checks `eps` itself: jax-finufft 1.4 refuses one its upsampfac cannot reach
    integrator = cxs.GaussianFourierProjection(eps=1e-6, upsample_factor=1.25)
    integrator.integrate(volume, _projection_config((32, 32), np.float64))


@pytest.mark.parametrize(
    "dtype, kwargs, shape, render_shape",
    [
        (np.float64, {}, (32, 32), (16, 16, 16)),
        (np.float32, dict(eps=1e-4), (64, 64), None),
    ],
)
def test_fourier_projection_passing_check_emits_no_warning(
    dtype, kwargs, shape, render_shape
):
    volume = _fourier_gaussian_volume(dtype)
    with jax.enable_x64(False) if dtype == np.float32 else contextlib.nullcontext():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cxs.GaussianFourierProjection(**kwargs).integrate(
                volume, _projection_config(shape, dtype)
            )
            if render_shape is not None:
                cxs.GaussianFourierRenderFn(render_shape, 1.0)(volume)


def test_fourier_projection_advised_numbers_pass():
    volume = _fourier_gaussian_volume(np.float64)
    config = _projection_config((32, 32), np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cxs.GaussianFourierProjection(eps=1e-10, upsample_factor=1.27).integrate(
            volume, config
        )


# ── GaussianFourier*: kernels with a negative term ─────────────────────────────

_SIGNED_POSITIONS = np.array([[1.5, -2.0, 0.5], [-3.0, 1.0, -1.0], [0.0, 4.0, 2.0]])


def _kernel_volume(amplitude, b_factor):
    kernel = im.FourierGaussian(
        amplitude=np.asarray(amplitude), b_factor=np.asarray(b_factor)
    )
    return cxs.GaussianFourierVolume(_SIGNED_POSITIONS, kernel)


def test_a_negative_kernel_term_projects_as_on_the_unseparated_path():
    volume = _kernel_volume([1.0, -0.4], [20.0, 60.0])
    project = lambda config: cxs.GaussianFourierProjection().integrate(volume, config)
    separated = project(cxs.BasicImageConfig((32, 30), 1.0))
    unseparated = project(cxs.BasicImageConfig((32, 30), 1.0, anisotropy_xy=(0.0, 0.0)))
    assert np.all(np.isfinite(separated))
    np.testing.assert_allclose(
        separated, unseparated, atol=1e-10 * np.abs(unseparated).max()
    )


def test_a_negative_kernel_term_renders_as_the_difference_of_its_terms():
    render = cxs.GaussianFourierRenderFn((16, 16, 16), 1.0)
    both = render(_kernel_volume([1.0, -0.4], [20.0, 60.0]))
    first = render(_kernel_volume([1.0], [20.0]))
    second = render(_kernel_volume([0.4], [60.0]))
    assert np.all(np.isfinite(both))
    np.testing.assert_allclose(both, first - second, atol=1e-10 * np.abs(first).max())


def test_b_factors_default_adds_nothing(pdb_info):
    atom_positions, atomic_numbers, _ = pdb_info
    parameters = PengScatteringFactorParameters(atomic_numbers)
    volume = cxs.GaussianMixtureVolume.from_tabulated_parameters(
        atom_positions, parameters
    )
    np.testing.assert_allclose(volume.variances, b_factor_to_variance(parameters.b))


def test_occupancies_none_scales_nothing(pdb_info):
    atom_positions, atomic_numbers, _ = pdb_info
    parameters = PengScatteringFactorParameters(atomic_numbers)
    volume = cxs.GaussianMixtureVolume.from_tabulated_parameters(
        atom_positions, parameters, occupancies=None
    )
    np.testing.assert_allclose(volume.amplitudes, parameters.a)


def test_occupancies_scale_amplitudes(pdb_info):
    atom_positions, atomic_numbers, _ = pdb_info
    parameters = PengScatteringFactorParameters(atomic_numbers)
    occupancies = np.random.default_rng(0).uniform(size=len(atomic_numbers))
    volume = cxs.GaussianMixtureVolume.from_tabulated_parameters(
        atom_positions, parameters, occupancies=occupancies
    )
    np.testing.assert_allclose(volume.amplitudes, parameters.a * occupancies[:, None])
    np.testing.assert_allclose(volume.variances, b_factor_to_variance(parameters.b))


def test_zero_occupancy_projects_like_a_removed_atom(pdb_info):
    atom_positions, atomic_numbers, _ = pdb_info
    occupancies = np.ones(len(atomic_numbers))
    occupancies[::7] = 0.0
    kept = occupancies > 0
    image_config = cxs.BasicImageConfig((64, 64), 1.0, voltage_in_kilovolts=300.0)
    integrator = cxs.GaussianMixtureProjection()
    weighted = cxs.GaussianMixtureVolume.from_tabulated_parameters(
        atom_positions,
        PengScatteringFactorParameters(atomic_numbers),
        occupancies=occupancies,
    )
    removed = cxs.GaussianMixtureVolume.from_tabulated_parameters(
        atom_positions[kept], PengScatteringFactorParameters(atomic_numbers[kept])
    )
    np.testing.assert_allclose(
        integrator.integrate(weighted, image_config, outputs_real_space=True),
        integrator.integrate(removed, image_config, outputs_real_space=True),
        atol=1e-10,
    )


def test_load_fourier_volume_b_factors(sample_pdb_path: str):
    import mmdf
    from cryojax.io import mmdf_to_atoms

    positions, atomic_numbers = mmdf_to_atoms(
        mmdf.read(sample_pdb_path), loads_properties=False
    )
    positions_by_id, atom_ids = split_atoms_by_element(atomic_numbers, positions)
    parameters = PengScatteringFactorParameters(atom_ids)

    def load(**kwargs):
        return cxs.load_tabulated_volume(
            sample_pdb_path, output_type=cxs.GaussianFourierVolume, **kwargs
        )

    # `include_b_factors=False` (the default) ignores PDB B-factors
    expected = cxs.GaussianFourierVolume.from_tabulated_parameters(
        positions_by_id, parameters
    )
    assert eqx.tree_equal(load(), expected, rtol=1e-6, atol=1e-6)
    # `b_factor_fn` gets each element's own atomic number
    expected = cxs.GaussianFourierVolume.from_tabulated_parameters(
        positions_by_id,
        parameters,
        b_factor_by_element=tuple(float(z) for z in atom_ids),
    )
    volume = load(include_b_factors=True, b_factor_fn=lambda b, z: 1.0 * z)
    assert eqx.tree_equal(volume, expected, rtol=1e-6, atol=1e-6)
