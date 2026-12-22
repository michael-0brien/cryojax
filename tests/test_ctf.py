"""Tests for the contrast transfer functions (`AstigmaticCTF`, `AberratedCTF`,
`ZernikeCTF`) and their use in the transfer theories."""

import cryojax.simulator as cxs
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cryojax.simulator._transfer_theory.internal import (
    compute_even_aberration_phase_shifts,
    compute_odd_aberration_phase_shifts,
    compute_zernike_phase_shifts,
)


def _polar_to_xy(magnitude, angle_in_degrees, fold):
    theta = fold * np.deg2rad(angle_in_degrees)
    return np.array([magnitude * np.cos(theta), magnitude * np.sin(theta)])


def _astigmatic_ctf():
    return cxs.AstigmaticCTF(
        defocus_in_angstroms=12000.0,
        astigmatism_in_angstroms=400.0,
        astigmatism_angle=35.0,
        spherical_aberration_in_mm=2.7,
    )


def _aberrated_ctf(coma=None, trefoil=None):
    return cxs.AberratedCTF(
        defocus_in_um=1.2,
        astigmatism_xy_in_um=_polar_to_xy(0.04, 35.0, 2),
        spherical_aberration_in_mm=2.7,
        coma_xy_in_um=coma,
        trefoil_xy_in_um=trefoil,
    )


_COMA = _polar_to_xy(1.0, 20.0, 1)
_TREFOIL = _polar_to_xy(0.3, 50.0, 3)
# RELION's `rlnEvenZernike` and `rlnOddZernike`, in radians
_EVEN_ZERNIKE = np.array([0.2, 1.5, -2.0, 1.0, 25.0, -4.0, 5.0, 3.0, -20.0])
_ODD_ZERNIKE = np.array(
    [0.5, -0.3, 2.0, 4.0, -3.0, 1.5, 30.0, -4.0, 3.0, -2.5, 5.0, 40.0]
)


def _zernike_ctf(even=None, odd=None):
    return cxs.ZernikeCTF(
        defocus_in_um=1.2,
        astigmatism_xy_in_um=_polar_to_xy(0.04, 35.0, 2),
        spherical_aberration_in_mm=2.7,
        even_coefficients=even,
        odd_coefficients=odd,
    )


# ── AstigmaticCTF ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("astigmatism_in_angstroms", [0.0, 300.0])
def test_ctf_pixel_size_derivatives_no_nan(astigmatism_in_angstroms):
    """The CTF phase must have finite first AND second derivatives w.r.t. the pixel
    size. `arctan2` on the frequency grid made the second derivative NaN at the origin;
    the astigmatic term is now a polynomial in the frequency components."""
    shape = (16, 16)
    transfer_theory = cxs.ContrastTransferTheory(
        cxs.AstigmaticCTF(
            defocus_in_angstroms=10000.0,
            astigmatism_in_angstroms=astigmatism_in_angstroms,
            astigmatism_angle=30.0,
        )
    )
    spectrum = jax.random.normal(
        jax.random.key(0), (shape[0], shape[1] // 2 + 1), dtype=complex
    )

    def image_sum_sq(pixel_size):
        cfg = cxs.BasicImageConfig(
            shape, pixel_size=pixel_size, voltage_in_kilovolts=300.0
        )
        image = jnp.fft.irfftn(transfer_theory.propagate_object(spectrum, cfg), s=shape)
        return jnp.sum(image**2)

    ps = jnp.array(1.5)
    assert jnp.isfinite(jax.grad(image_sum_sq)(ps))
    assert jnp.isfinite(jax.hessian(image_sum_sq)(ps))


def test_ctf_phase_matches_polar_form():
    """The polynomial astigmatic term equals the `cos(2 (azimuth - angle))` form."""
    config = cxs.BasicImageConfig((16, 12), 1.7)
    grid = config.get_frequency_grid()
    wavelength = config.wavelength_in_angstroms
    defocus, astigmatism, angle_in_degrees, cs_in_mm = 12000.0, 400.0, 35.0, 2.7
    k_sqr = jnp.sum(grid**2, axis=-1)
    azimuth = jnp.arctan2(grid[..., 1], grid[..., 0])
    astigmatic_defocus = defocus + 0.5 * astigmatism * jnp.cos(
        2.0 * (azimuth - jnp.deg2rad(angle_in_degrees))
    )
    polar_form = (2 * jnp.pi) * (
        -0.5 * astigmatic_defocus * wavelength * k_sqr
        + 0.25 * (cs_in_mm * 1e7) * wavelength**3 * k_sqr**2
    )
    ctf = cxs.AstigmaticCTF(
        defocus_in_angstroms=defocus,
        astigmatism_in_angstroms=astigmatism,
        astigmatism_angle=angle_in_degrees,
        spherical_aberration_in_mm=cs_in_mm,
    )
    polynomial_form = ctf.compute_aberration_phase_shifts(config)
    np.testing.assert_allclose(polynomial_form, polar_form, rtol=1e-10, atol=1e-10)


def test_astigmatic_ctf_cartesian_properties():
    ctf = _astigmatic_ctf()
    np.testing.assert_allclose(ctf.defocus_in_um, 1.2)
    np.testing.assert_allclose(ctf.astigmatism_xy_in_um, _polar_to_xy(0.04, 35.0, 2))


# ── Parity ───────────────────────────────────────────────────────────────────


def _at_negative_frequency(x):
    """`x(-k)` from `x(k)` on a full FFT-ordered grid of odd shape."""
    return jnp.roll(jnp.flip(x, (0, 1)), 1, (0, 1))


@pytest.mark.parametrize(
    "ctf, has_odd",
    [
        (_astigmatic_ctf(), False),
        (_aberrated_ctf(), False),
        (_aberrated_ctf(coma=_COMA), True),
        (_aberrated_ctf(trefoil=_TREFOIL), True),
        (_aberrated_ctf(coma=_COMA, trefoil=_TREFOIL), True),
        (_zernike_ctf(), False),
        (_zernike_ctf(even=_EVEN_ZERNIKE), False),
        (_zernike_ctf(odd=_ODD_ZERNIKE), True),
        (_zernike_ctf(even=_EVEN_ZERNIKE, odd=_ODD_ZERNIKE), True),
    ],
)
def test_aberration_phase_shifts_split_by_parity(ctf, has_odd):
    config = cxs.BasicImageConfig((15, 15), 1.3)

    def chi(parity):
        return ctf.compute_aberration_phase_shifts(config, full=True, parity=parity)

    chi_all, chi_even, chi_odd = (chi(p) for p in ("all", "even", "odd"))
    assert (chi_odd is not None) == has_odd
    np.testing.assert_allclose(_at_negative_frequency(chi_even), chi_even, atol=1e-10)
    if has_odd:
        np.testing.assert_allclose(_at_negative_frequency(chi_odd), -chi_odd, atol=1e-10)
        np.testing.assert_allclose(chi_all, chi_even + chi_odd, atol=1e-10)
        assert not np.allclose(chi_odd, 0.0)
    else:
        np.testing.assert_allclose(chi_all, chi_even, atol=1e-10)


# ── AberratedCTF ─────────────────────────────────────────────────────────────


def test_aberrated_ctf_from_astigmatic_ctf_properties():
    ctf = _astigmatic_ctf()
    aberrated = cxs.AberratedCTF(
        ctf.defocus_in_um, ctf.astigmatism_xy_in_um, ctf.spherical_aberration_in_mm
    )
    config = cxs.BasicImageConfig((16, 12), 1.7)
    np.testing.assert_allclose(
        aberrated.compute_aberration_phase_shifts(config),
        ctf.compute_aberration_phase_shifts(config),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("outputs_exp", [False, True])
def test_aberrated_ctf_without_odd_terms_reduces_to_astigmatic_ctf(outputs_exp):
    config = cxs.BasicImageConfig((16, 12), 1.7)
    kwargs = dict(
        amplitude_contrast_ratio=0.07, phase_shift=10.0, outputs_exp=outputs_exp
    )
    expected = _astigmatic_ctf()(config, **kwargs)
    actual = _aberrated_ctf()(config, **kwargs)
    assert jnp.iscomplexobj(actual) == outputs_exp
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "make_ctf",
    [
        lambda dz: cxs.AstigmaticCTF(defocus_in_angstroms=12000.0 + dz),
        lambda dz: cxs.AberratedCTF(defocus_in_um=1.2 + dz / 1e4),
    ],
)
@pytest.mark.parametrize("outputs_exp", [False, True])
def test_offset_z_is_in_angstroms_for_every_ctf(make_ctf, outputs_exp):
    """`offset_z_in_angstroms` is in Angstroms, including for `AberratedCTF`, whose
    defocus is in microns."""
    config = cxs.BasicImageConfig((16, 12), 1.7)
    kwargs = dict(amplitude_contrast_ratio=0.07, outputs_exp=outputs_exp)
    np.testing.assert_allclose(
        make_ctf(0.0)(config, offset_z_in_angstroms=500.0, **kwargs),
        make_ctf(500.0)(config, **kwargs),
        rtol=1e-10,
        atol=1e-10,
    )


def test_image_model_adds_the_pose_offset_z_to_the_defocus():
    config = cxs.BasicImageConfig((32, 32), 1.0)
    volume = cxs.GaussianMixtureVolume(
        np.array([[2.0, -1.0, 0.0]]), amplitudes=1.0, variances=2.0
    )

    def simulate(defocus_in_um, offset_z_in_angstroms):
        return cxs.LinearImageModel(
            volume,
            cxs.EulerAnglePose(offset_z_in_angstroms=offset_z_in_angstroms),
            config,
            cxs.ContrastTransferTheory(cxs.AberratedCTF(defocus_in_um=defocus_in_um)),
            cxs.GaussianMixtureProjection(),
        ).simulate()

    np.testing.assert_allclose(
        simulate(1.0, 500.0), simulate(1.05, 0.0), rtol=1e-10, atol=1e-12
    )


def test_odd_aberrations_make_the_ctf_complex_and_hermitian():
    config = cxs.BasicImageConfig((15, 15), 1.3)
    ctf = _aberrated_ctf(coma=_COMA, trefoil=_TREFOIL)
    values = ctf(config, full=True, amplitude_contrast_ratio=0.07)
    assert jnp.iscomplexobj(values)
    np.testing.assert_allclose(
        _at_negative_frequency(values), jnp.conj(values), atol=1e-10
    )


@pytest.mark.parametrize("to_vector", [list, tuple, np.asarray, jnp.asarray])
def test_aberrated_ctf_accepts_sequences_and_arrays(to_vector):
    ctf = cxs.AberratedCTF(
        1.2,
        to_vector([0.03, -0.01]),
        2.7,
        coma_xy_in_um=to_vector([0.5, 0.2]),
        trefoil_xy_in_um=to_vector([0.1, -0.3]),
    )
    expected = cxs.AberratedCTF(
        1.2,
        np.array([0.03, -0.01]),
        2.7,
        coma_xy_in_um=np.array([0.5, 0.2]),
        trefoil_xy_in_um=np.array([0.1, -0.3]),
    )
    config = cxs.BasicImageConfig((16, 12), 1.7)
    np.testing.assert_allclose(ctf(config), expected(config), rtol=0, atol=0)


@pytest.mark.parametrize(
    "name", ["astigmatism_xy_in_um", "coma_xy_in_um", "trefoil_xy_in_um"]
)
@pytest.mark.parametrize("value", [0.1, (0.1, 0.2, 0.3)])
def test_aberrated_ctf_rejects_non_2_vectors(name, value):
    with pytest.raises(ValueError, match=name):
        cxs.AberratedCTF(**{name: value})


def test_from_polar_coordinates():
    ctf = cxs.AberratedCTF.from_polar_coordinates(
        defocus_in_um=1.2,
        astigmatism_in_um=0.04,
        astigmatism_angle=35.0,
        spherical_aberration_in_mm=2.7,
        coma_in_um=1.0,
        coma_angle=20.0,
        trefoil_in_um=0.3,
        trefoil_angle=50.0,
    )
    np.testing.assert_allclose(ctf.astigmatism_xy_in_um, _polar_to_xy(0.04, 35.0, 2))
    np.testing.assert_allclose(ctf.coma_xy_in_um, _COMA)
    np.testing.assert_allclose(ctf.trefoil_xy_in_um, _TREFOIL)
    without_odd = cxs.AberratedCTF.from_polar_coordinates(
        defocus_in_um=1.2, astigmatism_in_um=0.04, astigmatism_angle=35.0
    )
    assert without_odd.coma_xy_in_um is None and without_odd.trefoil_xy_in_um is None
    config = cxs.BasicImageConfig((16, 12), 1.7)
    np.testing.assert_allclose(
        without_odd.compute_aberration_phase_shifts(config),
        _astigmatic_ctf().compute_aberration_phase_shifts(config),
        rtol=1e-10,
        atol=1e-10,
    )


def test_aberrated_ctf_derivatives_are_finite():
    """First and second derivatives in every parameter and in the pixel size are
    finite, including at zero astigmatism, coma and trefoil."""
    shape = (16, 16)
    spectrum = jax.random.normal(
        jax.random.key(0), (shape[0], shape[1] // 2 + 1), dtype=complex
    )

    def image_sum_sq(params):
        defocus, astigmatism, cs, coma, trefoil, pixel_size = (
            params[0],
            params[1:3],
            params[3],
            params[4:6],
            params[6:8],
            params[8],
        )
        ctf = cxs.AberratedCTF(defocus, astigmatism, cs, coma, trefoil)
        cfg = cxs.BasicImageConfig(
            shape, pixel_size=pixel_size, voltage_in_kilovolts=300.0
        )
        contrast = cxs.ContrastTransferTheory(ctf).propagate_object(spectrum, cfg)
        return jnp.sum(jnp.fft.irfftn(contrast, s=shape) ** 2)

    params = jnp.array([1.0, 0.0, 0.0, 2.7, 0.0, 0.0, 0.0, 0.0, 1.5])
    assert jnp.all(jnp.isfinite(jax.grad(image_sum_sq)(params)))
    assert jnp.all(jnp.isfinite(jax.hessian(image_sum_sq)(params)))


# ── Transfer theories ────────────────────────────────────────────────────────


def _phase_object(shape):
    return jax.random.normal(jax.random.key(1), shape)


@pytest.mark.parametrize(
    "ctf",
    [
        _astigmatic_ctf(),
        _aberrated_ctf(coma=_COMA),
        _aberrated_ctf(coma=_COMA, trefoil=_TREFOIL),
    ],
)
def test_projection_contrast_is_the_linear_term_of_the_propagated_wave(ctf):
    """Ground truth for the sign of the odd aberrations: the linear term (in the
    phase) of the intensity of a propagated weak-phase exit wave is twice the
    contrast of `ContrastTransferTheory`, with no amplitude contrast."""
    shape = (33, 33)
    config = cxs.BasicImageConfig(shape, pixel_size=1.0, voltage_in_kilovolts=300.0)
    phase = _phase_object(shape)

    def intensity(sigma):
        wave = jnp.fft.fftn(jnp.exp(1.0j * sigma * phase))
        wave = cxs.WaveTransferTheory(ctf).propagate_exit_wave(wave, config)
        return jnp.abs(jnp.fft.ifftn(wave)) ** 2

    _, linear_term = jax.jvp(intensity, (0.0,), (1.0,))
    transfer_theory = cxs.ContrastTransferTheory(ctf, amplitude_contrast_ratio=0.0)
    contrast = jnp.fft.irfftn(
        transfer_theory.propagate_object(jnp.fft.rfftn(phase), config), s=shape
    )
    np.testing.assert_allclose(linear_term, 2 * contrast, atol=1e-10)


def test_wave_path_test_is_sensitive_to_the_odd_sign():
    """Flipping the sign of the odd factor must break the agreement above."""
    shape = (33, 33)
    config = cxs.BasicImageConfig(shape, pixel_size=1.0, voltage_in_kilovolts=300.0)
    ctf = _aberrated_ctf(coma=_COMA, trefoil=_TREFOIL)
    phase = _phase_object(shape)

    def intensity(sigma):
        wave = jnp.fft.fftn(jnp.exp(1.0j * sigma * phase))
        wave = cxs.WaveTransferTheory(ctf).propagate_exit_wave(wave, config)
        return jnp.abs(jnp.fft.ifftn(wave)) ** 2

    _, linear_term = jax.jvp(intensity, (0.0,), (1.0,))
    chi_even = ctf.compute_aberration_phase_shifts(config, padding=True, parity="even")
    chi_odd = ctf.compute_aberration_phase_shifts(config, padding=True, parity="odd")
    flipped = jnp.fft.irfftn(
        jnp.fft.rfftn(phase) * jnp.sin(chi_even) * jnp.exp(1.0j * chi_odd), s=shape
    )
    assert not np.allclose(linear_term, 2 * flipped, atol=1e-3)


def _ewald_spectrum(shape):
    key_re, key_im = jax.random.split(jax.random.key(2))
    parts_shape = (2, shape[0], shape[1] // 2 + 1)
    return jax.random.normal(key_re, parts_shape) + 1.0j * jax.random.normal(
        key_im, parts_shape
    )


def _field_parts(field):
    """The `rfftn` of a field's real and imaginary parts, stacked, as Ewald sphere
    integrators return them."""
    return jnp.stack([jnp.fft.rfftn(field.real), jnp.fft.rfftn(field.imag)])


def test_ewald_sphere_without_odd_aberrations_matches_astigmatic_ctf():
    shape = (16, 16)
    config = cxs.BasicImageConfig(shape, pixel_size=1.0, voltage_in_kilovolts=300.0)
    spectrum = _ewald_spectrum(shape)

    def propagate(ctf):
        return cxs.ContrastTransferTheory(ctf).propagate_object(
            spectrum, config, is_ewald_sphere=True
        )

    np.testing.assert_allclose(
        propagate(_aberrated_ctf()), propagate(_astigmatic_ctf()), atol=1e-10
    )


_EWALD_SHAPES = pytest.mark.parametrize("shape", [(32, 32), (31, 31), (32, 31)])
_EWALD_CTFS = pytest.mark.parametrize(
    "ctf",
    [
        _aberrated_ctf(),
        _aberrated_ctf(coma=_COMA),
        _aberrated_ctf(coma=_COMA, trefoil=_TREFOIL),
    ],
    ids=["none", "coma", "coma+trefoil"],
)


def _off_nyquist(shape):
    """The half-plane bins off the Nyquist row and column, where the half-plane and
    full-grid paths take opposite signs of the Nyquist frequency."""
    y_dim, x_dim = shape
    mask = np.ones((y_dim, x_dim // 2 + 1), dtype=bool)
    if y_dim % 2 == 0:
        mask[y_dim // 2, :] = False
    if x_dim % 2 == 0:
        mask[:, -1] = False
    return mask


def _relative_error(actual, expected, mask=Ellipsis):
    actual, expected = np.asarray(actual)[mask], np.asarray(expected)[mask]
    return np.abs(actual - expected).max() / np.abs(expected).max()


def _complex_field(shape):
    key_re, key_im = jax.random.split(jax.random.key(0))
    field = jax.random.normal(key_re, shape) + 1.0j * jax.random.normal(key_im, shape)
    spectrum = jnp.fft.fftn(field)
    y_dim, x_dim = shape
    if y_dim % 2 == 0:
        spectrum = spectrum.at[y_dim // 2, :].set(0.0)
    if x_dim % 2 == 0:
        spectrum = spectrum.at[:, x_dim // 2].set(0.0)
    return jnp.fft.ifftn(spectrum)


def _linear_term_of_the_propagated_wave(
    field, config, ctf, amplitude_contrast_ratio, offset_z_in_angstroms=None
):
    """The contrast spectrum of the exit wave `exp(i w field)`, to first order in the
    field."""
    ac = amplitude_contrast_ratio
    w = jnp.sqrt(1.0 - ac**2) + 1.0j * ac

    def intensity(scale):
        wave = jnp.fft.fftn(jnp.exp(1.0j * scale * w * field))
        wave = cxs.WaveTransferTheory(ctf).propagate_exit_wave(
            wave, config, offset_z_in_angstroms=offset_z_in_angstroms
        )
        return jnp.abs(jnp.fft.ifftn(wave)) ** 2

    _, linear_term = jax.jvp(intensity, (0.0,), (1.0,))
    return jnp.fft.rfftn(linear_term / 2)


def _ewald_contrast_error(shape, ctf, amplitude_contrast_ratio, offset_z_in_angstroms):
    config = cxs.BasicImageConfig(shape, pixel_size=1.0, voltage_in_kilovolts=300.0)
    field = _complex_field(shape)
    ewald = cxs.ContrastTransferTheory(
        ctf, amplitude_contrast_ratio=amplitude_contrast_ratio
    ).propagate_object(
        _field_parts(field),
        config,
        is_ewald_sphere=True,
        offset_z_in_angstroms=offset_z_in_angstroms,
    )
    expected = _linear_term_of_the_propagated_wave(
        field, config, ctf, amplitude_contrast_ratio, offset_z_in_angstroms
    )
    return _relative_error(ewald, expected, _off_nyquist(shape))


@_EWALD_SHAPES
@_EWALD_CTFS
@pytest.mark.parametrize("amplitude_contrast_ratio", [0.0, 0.1])
@pytest.mark.parametrize("offset_z_in_angstroms", [None, 600.0])
def test_ewald_contrast_is_the_linear_term_of_the_propagated_wave(
    shape, ctf, amplitude_contrast_ratio, offset_z_in_angstroms
):
    error = _ewald_contrast_error(
        shape, ctf, amplitude_contrast_ratio, offset_z_in_angstroms
    )
    assert error <= 1e-12


@pytest.mark.parametrize("offset_z_in_angstroms", [None, 600.0])
def test_ewald_contrast_is_the_linear_term_of_the_propagated_wave_in_float32(
    offset_z_in_angstroms,
):
    with jax.enable_x64(False):
        ctf = _aberrated_ctf(coma=_COMA, trefoil=_TREFOIL)
        error = _ewald_contrast_error((32, 31), ctf, 0.1, offset_z_in_angstroms)
    assert error <= 5e-5


@_EWALD_SHAPES
@_EWALD_CTFS
def test_ewald_real_field_equals_projection(shape, ctf):
    config = cxs.BasicImageConfig(shape, pixel_size=1.0, voltage_in_kilovolts=300.0)
    field = jax.random.normal(jax.random.key(1), shape)
    transfer_theory = cxs.ContrastTransferTheory(ctf, amplitude_contrast_ratio=0.1)
    ewald = transfer_theory.propagate_object(
        _field_parts(field), config, is_ewald_sphere=True
    )
    projection = transfer_theory.propagate_object(jnp.fft.rfftn(field), config)
    assert _relative_error(ewald, projection) <= 1e-14


# ── The image config ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("padding, full", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("offset_z", [None, 300.0])
def test_ctf_of_an_image_config_is_the_phase_on_its_grid(padding, full, offset_z):
    ctf = _aberrated_ctf(coma=_COMA, trefoil=_TREFOIL)
    config = cxs.BasicImageConfig(
        (14, 16), 1.1, anisotropy_xy=(0.01, -0.02), padded_shape=(18, 20)
    )
    q = config.get_frequency_grid(padding=padding, full=full)
    wavelength = config.wavelength_in_angstroms
    defocus = ctf.defocus_in_um * 1e4
    if offset_z is not None:
        defocus = defocus + offset_z
    even = compute_even_aberration_phase_shifts(
        q,
        wavelength,
        defocus,
        ctf.astigmatism_xy_in_um * 1e4,
        ctf.spherical_aberration_in_mm * 1e7,
    )
    odd = compute_odd_aberration_phase_shifts(
        q, wavelength, ctf.coma_xy_in_um * 1e4, ctf.trefoil_xy_in_um * 1e4
    )
    kwargs = dict(padding=padding, full=full, offset_z_in_angstroms=offset_z)
    np.testing.assert_array_equal(
        ctf.compute_aberration_phase_shifts(config, parity="even", **kwargs), even
    )
    np.testing.assert_array_equal(
        ctf.compute_aberration_phase_shifts(config, parity="odd", **kwargs), odd
    )


@pytest.mark.parametrize("nominal_pixel_size", [None, 1.15])
@pytest.mark.parametrize("angle", [0.0, 30.0, 75.0, 125.0])
def test_anisotropy_angle_is_the_astigmatism_angle(angle, nominal_pixel_size):
    """Without `Cs`, the defocus at `Dᵀk` is `defocus kᵀD²k`, and
    `D² = (1 + a²) I + 2 (D - I)`: an astigmatism `4 a defocus` along the anisotropy
    angle. With a nominal pixel size, it is the apparent astigmatism, scaled by
    `(nominal_pixel_size / pixel_size)²`."""
    shape, pixel_size, a, defocus = (32, 32), 1.2, 0.05, 15000.0
    theta = np.deg2rad(2 * angle)
    anisotropy_xy = (a * np.cos(theta), a * np.sin(theta))
    if nominal_pixel_size is None:
        apparent_config, scale = cxs.BasicImageConfig(shape, pixel_size), 1.0
    else:
        apparent_config = cxs.BasicImageConfig(
            shape,
            pixel_size,
            anisotropy_xy=anisotropy_xy,
            nominal_pixel_size=nominal_pixel_size,
        )
        scale = (nominal_pixel_size / pixel_size) ** 2
    ctf = cxs.AstigmaticCTF(defocus_in_angstroms=defocus, spherical_aberration_in_mm=0.0)
    apparent_ctf = cxs.AstigmaticCTF(
        defocus_in_angstroms=scale * (1 + a**2) * defocus,
        astigmatism_in_angstroms=scale * 4 * a * defocus,
        astigmatism_angle=angle,
        spherical_aberration_in_mm=0.0,
    )
    np.testing.assert_allclose(
        ctf(cxs.BasicImageConfig(shape, pixel_size, anisotropy_xy=anisotropy_xy)),
        apparent_ctf(apparent_config),
        atol=1e-10,
    )


# ── The nominal pixel size ───────────────────────────────────────────────────


def _apparent_parameters(defocus, astigmatism_xy, pixel_size, nominal_pixel_size, d):
    """`M' = (p_nom / p)^2 D M D^T` for `M = df I + (1/2) [[a0, a1], [a1, -a0]]`."""
    a0, a1 = astigmatism_xy
    m = defocus * np.eye(2) + 0.5 * np.array([[a0, a1], [a1, -a0]])
    mp = (nominal_pixel_size / pixel_size) ** 2 * d @ m @ d.T
    return 0.5 * np.trace(mp), np.array([mp[0, 0] - mp[1, 1], 2 * mp[0, 1]])


def _configs(pixel_size=1.1, nominal=1.06, anisotropy_xy=(0.02, -0.015)):
    kwargs = dict(anisotropy_xy=anisotropy_xy, padded_shape=(18, 20))
    return (
        cxs.BasicImageConfig((14, 16), pixel_size, **kwargs),
        cxs.BasicImageConfig((14, 16), pixel_size, nominal_pixel_size=nominal, **kwargs),
    )


def _propagate(path, ctf, config, offset_z):
    key_re, key_im = jax.random.split(jax.random.key(3))
    full_shape = config.padded_shape
    full = jax.random.normal(key_re, full_shape) + 1.0j * jax.random.normal(
        key_im, full_shape
    )
    if path == "projection":
        spectrum = full[:, : full_shape[1] // 2 + 1]
        return cxs.ContrastTransferTheory(ctf).propagate_object(
            spectrum, config, offset_z_in_angstroms=offset_z
        )
    if path == "ewald":
        return cxs.ContrastTransferTheory(ctf).propagate_object(
            _field_parts(jnp.fft.ifftn(full)),
            config,
            is_ewald_sphere=True,
            offset_z_in_angstroms=offset_z,
        )
    return cxs.WaveTransferTheory(ctf).propagate_exit_wave(
        full, config, offset_z_in_angstroms=offset_z
    )


@pytest.mark.parametrize("path", ["projection", "ewald", "wave"])
@pytest.mark.parametrize("offset_z", [None, 300.0])
def test_apparent_ctf_on_the_nominal_grid_is_the_physical_ctf(path, offset_z):
    physical, nominal = _configs()
    odd = dict(coma_xy_in_um=_COMA, trefoil_xy_in_um=_TREFOIL) if path != "ewald" else {}
    truth = cxs.AberratedCTF(1.2, _polar_to_xy(0.04, 35.0, 2), 2.7, **odd)
    defocus, astigmatism = _apparent_parameters(
        1.2,
        np.asarray(truth.astigmatism_xy_in_um),
        1.1,
        1.06,
        np.asarray(physical.anisotropy_matrix),
    )
    apparent = cxs.AberratedCTF(defocus, astigmatism, 2.7, **odd)
    np.testing.assert_allclose(
        _propagate(path, apparent, nominal, offset_z),
        _propagate(path, truth, physical, offset_z),
        rtol=1e-9,
        atol=1e-12,
    )


def test_quadratic_terms_do_not_see_the_pixel_size_or_anisotropy():
    def loss(pixel_size, anisotropy_xy):
        config = cxs.BasicImageConfig(
            (14, 16), pixel_size, anisotropy_xy=anisotropy_xy, nominal_pixel_size=1.06
        )
        return jnp.sum(cxs.AberratedCTF(1.2, (0.03, -0.01), 0.0)(config) ** 2)

    grads = jax.grad(loss, argnums=(0, 1))(1.1, jnp.array([0.02, -0.015]))
    assert all(np.all(np.asarray(g) == 0.0) for g in grads)


def test_nominal_ctf_derivatives_are_finite():
    shape = (16, 16)
    spectrum = jax.random.normal(
        jax.random.key(0), (shape[0], shape[1] // 2 + 1), dtype=complex
    )

    def image_sum_sq(params):
        defocus, astigmatism, cs, coma, trefoil, pixel_size = (
            params[0],
            params[1:3],
            params[3],
            params[4:6],
            params[6:8],
            params[8],
        )
        ctf = cxs.AberratedCTF(defocus, astigmatism, cs, coma, trefoil)
        cfg = cxs.BasicImageConfig(shape, pixel_size=pixel_size, nominal_pixel_size=1.5)
        contrast = cxs.ContrastTransferTheory(ctf).propagate_object(
            spectrum, cfg, offset_z_in_angstroms=100.0
        )
        return jnp.sum(jnp.fft.irfftn(contrast, s=shape) ** 2)

    params = jnp.array([1.0, 0.0, 0.0, 2.7, 0.0, 0.0, 0.0, 0.0, 1.5])
    assert jnp.all(jnp.isfinite(jax.grad(image_sum_sq)(params)))
    assert jnp.all(jnp.isfinite(jax.hessian(image_sum_sq)(params)))


def test_nominal_ctf_batches_over_the_pixel_size():
    ctf = _aberrated_ctf(coma=_COMA)

    def evaluate(pixel_size):
        return ctf(cxs.BasicImageConfig((14, 16), pixel_size, nominal_pixel_size=1.06))

    pixel_sizes = jnp.array([1.05, 1.06, 1.08])
    batched = jax.vmap(evaluate)(pixel_sizes)
    assert batched.shape == (3, 14, 9)
    for i, p in enumerate(pixel_sizes):
        np.testing.assert_allclose(batched[i], evaluate(p), rtol=1e-12)


@pytest.mark.parametrize("padding, full", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("offset_z", [None, 300.0])
def test_astigmatic_ctf_of_an_image_config_is_the_phase_on_its_grid(
    padding, full, offset_z
):
    ctf = _astigmatic_ctf()
    config = cxs.BasicImageConfig(
        (14, 16), 1.1, anisotropy_xy=(0.01, -0.02), padded_shape=(18, 20)
    )
    defocus = jnp.asarray(ctf.defocus_in_angstroms)
    if offset_z is not None:
        defocus = defocus + jnp.asarray(offset_z, dtype=float)
    theta = 2 * jnp.deg2rad(jnp.asarray(ctf.astigmatism_angle))
    astigmatism = jnp.stack(
        [
            ctf.astigmatism_in_angstroms * jnp.cos(theta),
            ctf.astigmatism_in_angstroms * jnp.sin(theta),
        ]
    )
    even = compute_even_aberration_phase_shifts(
        config.get_frequency_grid(padding=padding, full=full),
        config.wavelength_in_angstroms,
        defocus,
        astigmatism,
        jnp.asarray(ctf.spherical_aberration_in_mm) * 1e7,
    )
    np.testing.assert_array_equal(
        ctf.compute_aberration_phase_shifts(
            config, padding=padding, full=full, offset_z_in_angstroms=offset_z
        ),
        even,
    )


@pytest.mark.parametrize("path", ["projection", "ewald", "wave"])
@pytest.mark.parametrize("offset_z", [None, 300.0])
def test_apparent_astigmatic_ctf_on_the_nominal_grid_is_the_physical_ctf(path, offset_z):
    physical, nominal = _configs()
    truth = _astigmatic_ctf()
    defocus, (a0, a1) = _apparent_parameters(
        12000.0,
        _polar_to_xy(400.0, 35.0, 2),
        1.1,
        1.06,
        np.asarray(physical.anisotropy_matrix),
    )
    apparent = cxs.AstigmaticCTF(
        defocus, np.hypot(a0, a1), np.rad2deg(np.arctan2(a1, a0)) / 2, 2.7
    )
    np.testing.assert_allclose(
        _propagate(path, apparent, nominal, offset_z),
        _propagate(path, truth, physical, offset_z),
        rtol=1e-9,
        atol=1e-12,
    )


# ── ZernikeCTF ───────────────────────────────────────────────────────────────


def _zernike_table(x, y):
    """RELION's Zernike polynomials, in its order, written out in `(x, y)`."""
    r2 = x**2 + y**2
    even = [
        np.ones_like(x),
        2 * x * y,
        2 * r2 - 1,
        x**2 - y**2,
        4 * x**3 * y - 4 * x * y**3,
        (4 * r2 - 3) * 2 * x * y,
        6 * r2**2 - 6 * r2 + 1,
        (4 * r2 - 3) * (x**2 - y**2),
        x**4 - 6 * x**2 * y**2 + y**4,
    ]
    odd = [
        y,
        x,
        3 * x**2 * y - y**3,
        (3 * r2 - 2) * y,
        (3 * r2 - 2) * x,
        x**3 - 3 * x * y**2,
        5 * x**4 * y - 10 * x**2 * y**3 + y**5,
        (5 * r2 - 4) * (3 * x**2 * y - y**3),
        (10 * r2**2 - 12 * r2 + 3) * y,
        (10 * r2**2 - 12 * r2 + 3) * x,
        (5 * r2 - 4) * (x**3 - 3 * x * y**2),
        x**5 - 10 * x**3 * y**2 + 5 * x * y**4,
    ]
    return {"even": even, "odd": odd}


@pytest.mark.parametrize("parity", ["even", "odd"])
def test_zernike_polynomials_are_relions(parity):
    """Each coefficient multiplies RELION's polynomial (`Zernike::Z_cart`) at its
    index (`Zernike::evenIndexToMN`, `oddIndexToMN`), with `q` in inverse
    angstroms."""
    grid = cxs.BasicImageConfig((14, 16), 0.9).get_frequency_grid(full=True)
    table = _zernike_table(np.asarray(grid[..., 0]), np.asarray(grid[..., 1]))[parity]
    for i, polynomial in enumerate(table):
        coefficients = jnp.zeros(len(table)).at[i].set(1.0)
        np.testing.assert_allclose(
            compute_zernike_phase_shifts(grid, coefficients, parity),
            polynomial,
            atol=1e-12,
        )


def _odd_zernike(coma, trefoil, wavelength):
    """Coma and trefoil in microns as `rlnOddZernike`: `|q|^2 H_1` is
    `(Z(1, 3) + 2 Z(1, 1), Z(-1, 3) + 2 Z(-1, 1)) / 3` and `H_3` is
    `(Z(3, 3), Z(-3, 3))`, and the odd phase is minus the Zernike sum."""
    odd = np.zeros(6)
    scale = -2 * np.pi * wavelength**2 / 3 * 1e4
    if coma is not None:
        odd[4], odd[3] = scale * np.asarray(coma)
        odd[1], odd[0] = 2 * scale * np.asarray(coma)
    if trefoil is not None:
        odd[5], odd[2] = scale * np.asarray(trefoil)
    return odd


def _even_zernike(defocus, astigmatism, cs, wavelength):
    """Defocus and astigmatism in microns, and Cs in mm, as `rlnEvenZernike`:
    `|q|^2 = (Z(0, 2) + Z(0, 0)) / 2`, `|q|^4 = (Z(0, 4) + 3 Z(0, 2) + 2 Z(0, 0)) / 6`
    and `H_2 = (Z(2, 2), Z(-2, 2))`."""
    defocus = -np.pi * wavelength * 1e4 * defocus
    spherical = np.pi / 2 * cs * 1e7 * wavelength**3
    even = np.zeros(7)
    even[0] = defocus / 2 + spherical / 3
    even[2] = defocus / 2 + spherical / 2
    even[3], even[1] = -np.pi / 2 * wavelength * 1e4 * np.asarray(astigmatism)
    even[6] = spherical / 6
    return even


def _zernike_configs():
    """Isotropic, anisotropic, and anisotropic with a nominal pixel size."""
    return [cxs.BasicImageConfig((14, 16), 1.1), *_configs()]


@pytest.mark.parametrize("config", _zernike_configs())
@pytest.mark.parametrize(
    "coma, trefoil", [(None, None), (_COMA, None), (None, _TREFOIL), (_COMA, _TREFOIL)]
)
@pytest.mark.parametrize("outputs_exp", [False, True])
def test_aberrated_ctf_as_odd_zernike_coefficients(config, coma, trefoil, outputs_exp):
    """`AberratedCTF`'s coma and trefoil as odd Zernike coefficients give its CTF,
    also on padded and full grids, with a height and a nominal pixel size."""
    aberrated = _aberrated_ctf(coma, trefoil)
    odd = _odd_zernike(coma, trefoil, float(config.wavelength_in_angstroms))
    zernike = _zernike_ctf(odd=odd if np.any(odd) else None)
    for kwargs in [{}, dict(padding=True, full=True, offset_z_in_angstroms=300.0)]:
        np.testing.assert_allclose(
            zernike(config, outputs_exp=outputs_exp, **kwargs),
            aberrated(config, outputs_exp=outputs_exp, **kwargs),
            rtol=1e-10,
            atol=1e-12,
        )


@pytest.mark.parametrize("config", _zernike_configs()[:2])
def test_aberrated_ctf_as_zernike_coefficients_only(config):
    """Every aberration of `AberratedCTF` as a Zernike coefficient, with no defocus,
    astigmatism, or spherical aberration, gives its phase shifts. (With a nominal
    pixel size `AberratedCTF`'s even terms see the nominal grid, the Zernike
    polynomials the physical one.)"""
    aberrated = _aberrated_ctf(_COMA, _TREFOIL)
    wavelength = float(config.wavelength_in_angstroms)
    zernike = cxs.ZernikeCTF(
        0.0,
        (0.0, 0.0),
        0.0,
        even_coefficients=_even_zernike(
            1.2, _polar_to_xy(0.04, 35.0, 2), 2.7, wavelength
        ),
        odd_coefficients=_odd_zernike(_COMA, _TREFOIL, wavelength),
    )
    for parity in ("even", "odd"):
        expected = aberrated.compute_aberration_phase_shifts(config, parity=parity)
        np.testing.assert_allclose(
            zernike.compute_aberration_phase_shifts(config, parity=parity),
            expected,
            atol=1e-10 * np.abs(expected).max(),
        )


def test_zernike_ctf_derivatives_are_finite():
    """First and second derivatives in every coefficient and in the pixel size are
    finite, including at zero."""
    shape = (16, 16)
    spectrum = jax.random.normal(
        jax.random.key(0), (shape[0], shape[1] // 2 + 1), dtype=complex
    )

    def image_sum_sq(params):
        ctf = cxs.ZernikeCTF(
            params[0], params[1:3], params[3], params[4:13], params[13:25]
        )
        cfg = cxs.BasicImageConfig(shape, pixel_size=params[25])
        contrast = cxs.ContrastTransferTheory(ctf).propagate_object(spectrum, cfg)
        return jnp.sum(jnp.fft.irfftn(contrast, s=shape) ** 2)

    params = jnp.zeros(26).at[0].set(1.0).at[3].set(2.7).at[25].set(1.5)
    assert jnp.all(jnp.isfinite(jax.grad(image_sum_sq)(params)))
    assert jnp.all(jnp.isfinite(jax.hessian(image_sum_sq)(params)))


@pytest.mark.parametrize("name", ["even_coefficients", "odd_coefficients"])
def test_zernike_ctf_rejects_scalar_coefficients(name):
    with pytest.raises(ValueError, match=name):
        cxs.ZernikeCTF(**{name: 1.0})
