"""Compare `cryojax` against reference values computed with cisTEM.

The reference values are frozen in `tests/data/cistem_*.npz` rather than being
computed on the fly, so `pycistem` is not a test dependency (its wheels are
Linux-only and capped at Python < 3.12). Regenerate them with

    python tests/generate_cistem_references.py

See that script for what is stored and why.
"""

import os

import cryojax.simulator as cxs
import jax.numpy as jnp
import numpy as np
import pytest
from cryojax.constants import wavelength_from_kilovolts
from cryojax.ndimage import compute_binned_powerspectrum, make_radial_frequency_grid
from cryojax.simulator import AstigmaticCTF, EulerAnglePose


_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
_CTF_REFERENCE = np.load(os.path.join(_DATA_DIR, "cistem_ctf.npz"))
_BEAM_TILT_REFERENCE = np.load(os.path.join(_DATA_DIR, "cistem_beam_tilt.npz"))
_ANISOTROPY_REFERENCE = np.load(os.path.join(_DATA_DIR, "cistem_anisotropy.npz"))
_PROJECTION_REFERENCE = np.load(os.path.join(_DATA_DIR, "cistem_projection.npz"))


def _voltage_with_wavelength(wavelength):
    """The voltage at which `cryojax`'s wavelength is `wavelength`: cisTEM's
    constants are rounded, so the CTFs are compared at cisTEM's wavelength."""
    low, high = 100.0, 500.0
    for _ in range(100):
        middle = (low + high) / 2
        if float(wavelength_from_kilovolts(middle)) > wavelength:
            low = middle
        else:
            high = middle
    return middle


@pytest.mark.parametrize("index", range(len(_CTF_REFERENCE["parameters"])))
def test_ctf_with_cistem(index):
    """Test CTF model against cisTEM.

    Modified from https://github.com/jojoelfe/contrasttransferfunction"""
    defocus1, defocus2, astig_angle, _, cs, ac, pixel_size = _CTF_REFERENCE["parameters"][
        index
    ]
    voltage = _voltage_with_wavelength(_CTF_REFERENCE["wavelength"][index])
    cistem_ctf = _CTF_REFERENCE["ctf"][index]
    grid_size = int(_CTF_REFERENCE["grid_size"])
    config = cxs.BasicImageConfig(
        (grid_size, grid_size), pixel_size, voltage_in_kilovolts=voltage
    )
    # Compute cryojax CTF
    optics = AstigmaticCTF(
        defocus_in_angstroms=(defocus1 + defocus2) / 2,
        astigmatism_in_angstroms=defocus1 - defocus2,
        astigmatism_angle=astig_angle,
        spherical_aberration_in_mm=cs,
    )
    ctf = jnp.asarray(optics(config, amplitude_contrast_ratio=ac))
    # Compare the radially averaged power spectrum too, which is more sensitive
    # to a systematic bias than the pointwise comparison. The CTF needs a
    # frequency grid in inverse angstroms, but the power spectrum needs one in
    # pixel units, with `pixel_size` only converting the returned bins.
    radial_frequency_grid = make_radial_frequency_grid((grid_size, grid_size))
    spectrum1D, _ = compute_binned_powerspectrum(
        ctf,
        radial_frequency_grid,
        pixel_size,
        maximum_frequency=0.5,
    )
    cisTEM_spectrum1D, _ = compute_binned_powerspectrum(
        jnp.asarray(cistem_ctf),
        radial_frequency_grid,
        pixel_size,
        maximum_frequency=0.5,
    )

    np.testing.assert_allclose(ctf, cistem_ctf, atol=1e-3)
    np.testing.assert_allclose(spectrum1D, cisTEM_spectrum1D, atol=1e-4)


@pytest.mark.parametrize("index", range(len(_BEAM_TILT_REFERENCE["parameters"])))
def test_coma_matches_cistem_beam_tilt(index):
    """cisTEM applies a beam tilt `tau` to its real CTF as `exp(+i phi)`,
    `phi = 2 pi Cs lambda^2 |k|^2 (k . tau)` (`CTF::PhaseShiftGivenBeamTiltAndShift`,
    with no particle shift). `AberratedCTF` applies `exp(-i chi_odd)`, so cisTEM's
    tilt is a coma of `Cs tau` pointing against the tilt."""
    (
        defocus1,
        defocus2,
        astig_angle,
        _,
        cs,
        ac,
        pixel_size,
        beam_tilt_x,
        beam_tilt_y,
    ) = _BEAM_TILT_REFERENCE["parameters"][index]
    cistem_ctf = _BEAM_TILT_REFERENCE["ctf"][index]
    grid_size = int(_BEAM_TILT_REFERENCE["grid_size"])
    voltage = _voltage_with_wavelength(_BEAM_TILT_REFERENCE["wavelength"][index])
    config = cxs.BasicImageConfig(
        (grid_size, grid_size), pixel_size, voltage_in_kilovolts=voltage
    )
    astigmatic_ctf = AstigmaticCTF(
        defocus_in_angstroms=(defocus1 + defocus2) / 2,
        astigmatism_in_angstroms=defocus1 - defocus2,
        astigmatism_angle=astig_angle,
        spherical_aberration_in_mm=cs,
    )
    # mm times mrad is µm
    beam_tilt_in_mrad = 1e3 * np.array([beam_tilt_x, beam_tilt_y])
    ctf = cxs.AberratedCTF(
        astigmatic_ctf.defocus_in_um,
        astigmatic_ctf.astigmatism_xy_in_um,
        cs,
        coma_xy_in_um=-cs * beam_tilt_in_mrad,
    )

    np.testing.assert_allclose(
        ctf(config, amplitude_contrast_ratio=ac), cistem_ctf, atol=1e-3
    )


@pytest.mark.parametrize("index", range(len(_ANISOTROPY_REFERENCE["parameters"])))
def test_anisotropy_matches_cistem_magnification_distortion(index):
    """`Image::CorrectMagnificationDistortion(angle, major, minor)` stretches an image by
    `major` along `-angle` (clockwise from x) and by `minor` across it: for
    `major + minor = 2`, the anisotropy `(major - minor) / 2` at `-angle`. Compared on
    round gaussians at cryoJAX's specimen coordinates, where cisTEM's bilinear
    interpolation is accurate to within 7e-3."""
    angle, major, minor = _ANISOTROPY_REFERENCE["parameters"][index]
    box_size = int(_ANISOTROPY_REFERENCE["box_size"])
    sigma = float(_ANISOTROPY_REFERENCE["sigma"])
    mask = _ANISOTROPY_REFERENCE["masks"][index]
    a, theta = (major - minor) / 2, np.deg2rad(-2 * angle)
    config = cxs.BasicImageConfig(
        (box_size, box_size), 1.0, anisotropy_xy=(a * np.cos(theta), a * np.sin(theta))
    )
    coordinates = np.asarray(config.get_coordinate_grid())
    image = sum(
        np.exp(-np.sum((coordinates - center) ** 2, axis=-1) / (2 * sigma**2))
        for center in _ANISOTROPY_REFERENCE["centers"]
    )

    np.testing.assert_allclose(
        image[mask], _ANISOTROPY_REFERENCE["images"][index][mask], atol=1e-2
    )


@pytest.mark.parametrize(
    "phi, theta, psi",
    [(10.0, 90.0, 170.0), (10.0, 80.0, -20.0), (-1.2, 90.5, 67.0), (-50.0, 62.0, -21.0)],
)
def test_euler_matrix_with_cistem(phi, theta, psi):
    """Test zyz rotation matrix"""
    # Hard code zyz rotation matrix from cisTEM convention
    phi_in_rad, theta_in_rad, psi_in_rad = [
        np.deg2rad(angle) for angle in [phi, theta, psi]
    ]
    matrix = np.zeros((3, 3))
    cos_phi = np.cos(phi_in_rad)
    sin_phi = np.sin(phi_in_rad)
    cos_theta = np.cos(theta_in_rad)
    sin_theta = np.sin(theta_in_rad)
    cos_psi = np.cos(psi_in_rad)
    sin_psi = np.sin(psi_in_rad)
    matrix[0, 0] = cos_phi * cos_theta * cos_psi - sin_phi * sin_psi
    matrix[0, 1] = sin_phi * cos_theta * cos_psi + cos_phi * sin_psi
    matrix[0, 2] = -sin_theta * cos_psi
    matrix[1, 0] = -cos_phi * cos_theta * sin_psi - sin_phi * cos_psi
    matrix[1, 1] = -sin_phi * cos_theta * sin_psi + cos_phi * cos_psi
    matrix[1, 2] = sin_theta * sin_psi
    matrix[2, 0] = sin_theta * cos_phi
    matrix[2, 1] = sin_theta * sin_phi
    matrix[2, 2] = cos_theta
    # Generate rotation that matches this rotation matrix
    pose = EulerAnglePose(phi_angle=-phi, theta_angle=-theta, psi_angle=-psi)
    np.testing.assert_allclose(pose.rotation.as_matrix(), matrix, atol=1e-12)


@pytest.mark.parametrize("index", range(len(_PROJECTION_REFERENCE["angles"])))
def test_compute_projection_with_cistem(index):
    """Test fourier slice extraction, and the euler angle convention it is used
    with, against cisTEM.

    The volume is loaded from the reference data rather than rendered from a PDB,
    so that this isolates the projection and the pose convention from the
    renderer, the PDB reader, and the scattering factor parameters.
    """
    phi, theta, psi = _PROJECTION_REFERENCE["angles"][index]
    cistem_projection = _PROJECTION_REFERENCE["projections"][index]
    box_size = int(_PROJECTION_REFERENCE["box_size"])
    voxel_size = float(_PROJECTION_REFERENCE["voxel_size"])

    volume = cxs.FourierVoxelGridVolume.from_real_voxel_grid(
        jnp.asarray(_PROJECTION_REFERENCE["volume"])
    )
    pose = cxs.EulerAnglePose(phi_angle=-phi, theta_angle=-theta, psi_angle=-psi)
    projection_method = cxs.FourierSliceExtraction()
    image_config = cxs.BasicImageConfig((box_size, box_size), voxel_size, 300.0)
    projection = jnp.fft.irfftn(
        (
            projection_method.integrate(
                volume.rotate_to_pose(pose), image_config, outputs_real_space=False
            )
            / image_config.pixel_size
        )
        .at[0, 0]
        .set(0.0 + 0.0j)
        / np.sqrt(np.prod(image_config.shape)),
        s=image_config.padded_shape,
    )

    # A wrong euler angle convention gives a difference of order the projection's
    # peak amplitude (~6e-2), so this sits far below such an error while staying
    # comfortably above the numerical agreement with cisTEM (~1.3e-3).
    np.testing.assert_allclose(projection, cistem_projection, atol=5e-3)
