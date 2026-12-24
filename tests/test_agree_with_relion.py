"""Compare `cryojax` against RELION's own output.

RELION has no Python package, so its output is frozen in `tests/data/relion_*.npz`;
regenerate it with `tests/generate_relion_references.sh` (see
`generate_relion_references.py` for what is run and stored). `cryojax` is
evaluated at RELION's wavelength, whose constants differ from `cryojax`'s, so the
comparisons are exact.

RELION's CTF is minus `cryojax`'s. Its parameters map to `cryojax` as:

- `rlnEvenZernike` and `rlnOddZernike` are `ZernikeCTF`'s coefficients;
- `rlnBeamTiltX/Y` (mrad) is the coma of an `AberratedCTF`,
  `coma_xy_in_um = spherical_aberration_in_mm * tilt`, and its `rlnOddZernike` coma
  and trefoil coefficients `c` are `-3 c / (2 pi wavelength^2)`;
- `rlnMagMat` is the `anisotropy_matrix` of a `BasicImageConfig`;
- `rlnAngleRot/Tilt/Psi` are `EulerAnglePose(phi_angle=-rot, theta_angle=-tilt,
  psi_angle=-psi)`, as for cisTEM;
- `rlnOriginX/YAngst` `o` is the pose's offset `-D^{-1} o`, with `D` the `rlnMagMat`:
  RELION shifts the distorted image, `p(D^{-1} (x + o))`, `cryojax` the object,
  `p(D^{-1} x - offset)`;
- a map indexed `[z, y, x]`, as an MRC file stores it, is `cryojax`'s voxel grid, and
  RELION's projection is `cryojax`'s divided by the pixel size.

RELION's Ewald-sphere curvature is in `relion_reconstruct --ewald` only, so
`tests/data/relion_ewald.npz` holds particles that `cryojax` simulated and RELION
reconstructed best, chosen by `generate_relion_ewald_references.sh`:
`EwaldSphereExtraction(z_sign=1)`'s with `--reverse_curvature`, `z_sign=-1`'s with
RELION's default curvature.

The pose differs because `cryojax`'s rotates and shifts the object, and RELION's
undoes that in the image. The projection differs because `cryojax`'s is a line
integral in angstroms, so that a voxel and an atom projection agree, and RELION's a
sum over voxels.
"""

import functools
import os

import cryojax.simulator as cxs
import jax.numpy as jnp
import numpy as np
import pytest
from cryojax.constants import wavelength_from_kilovolts


_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
_TOOLBOX = np.load(os.path.join(_DATA_DIR, "relion_ctf_toolbox.npz"))
_SUBTRACT = np.load(os.path.join(_DATA_DIR, "relion_particle_subtract.npz"))
_PROJECTION = np.load(os.path.join(_DATA_DIR, "relion_projection.npz"))
_EWALD = np.load(os.path.join(_DATA_DIR, "relion_ewald.npz"))


def _voltage_with_wavelength(wavelength):
    """The voltage at which `cryojax`'s wavelength is `wavelength`."""
    low, high = 100.0, 500.0
    for _ in range(100):
        middle = (low + high) / 2
        if float(wavelength_from_kilovolts(middle)) > wavelength:
            low = middle
        else:
            high = middle
    return middle


def _group(reference, name):
    return list(reference["optics_names"]).index(name)


def _image_config(reference, optics_group, anisotropy_sign=1.0):
    """`anisotropy_sign = -1` builds the pre-12-21 matrix, which stretched along
    `90 - angle`: a control."""
    n, pixel_size = int(reference["box_size"]), float(reference["pixel_size"])
    voltage = _voltage_with_wavelength(float(reference["wavelength"]))
    magnification = reference["magnification_matrix"][optics_group]
    if np.allclose(magnification, np.eye(2)):
        return cxs.BasicImageConfig((n, n), pixel_size, voltage_in_kilovolts=voltage)
    e0, e1 = magnification[0, 0] - 1.0, magnification[0, 1]
    config = cxs.BasicImageConfig(
        (n, n),
        pixel_size,
        voltage_in_kilovolts=voltage,
        anisotropy_xy=(anisotropy_sign * e0, e1),
    )
    if anisotropy_sign == 1.0:
        np.testing.assert_allclose(config.anisotropy_matrix, magnification, atol=1e-12)
    return config


def _astigmatism(reference, astigmatism_angle):
    """Defocus and astigmatism in microns, from `rlnDefocusU/V/Angle`."""
    u, v = float(reference["defocus_u"]), float(reference["defocus_v"])
    astigmatic = cxs.AstigmaticCTF(
        defocus_in_angstroms=(u + v) / 2,
        astigmatism_in_angstroms=u - v,
        astigmatism_angle=astigmatism_angle,
    )
    return astigmatic.defocus_in_um, astigmatic.astigmatism_xy_in_um


def _zernike_ctf(
    reference, group, astigmatism_angle, odd_map=None, even_map=None, tilt_sign=1.0
):
    """`ZernikeCTF` from RELION's parameters. `odd_map`, `even_map` and `tilt_sign`
    alter the mapping, for controls."""
    cs = float(reference["spherical_aberration"])
    wavelength = float(reference["wavelength"])
    odd = np.array(reference["odd_zernike"][group])
    even = np.array(reference["even_zernike"][group])
    if odd_map is not None:
        odd = odd_map(odd)
    if even_map is not None:
        even = even_map(even)
    # The beam tilt's coma `b = Cs tilt` is `-(2 pi wavelength^2 / 3) b` at
    # Z(+-1, 3), and twice that at Z(+-1, 1)
    tilt = tilt_sign * cs * reference["beam_tilt"][group]
    coma = -2 * np.pi * wavelength**2 / 3 * 1e4 * tilt
    odd[[4, 3]] += coma
    odd[[1, 0]] += 2 * coma
    return cxs.ZernikeCTF(
        *_astigmatism(reference, astigmatism_angle),
        cs,
        even_coefficients=even if np.any(even) else None,
        odd_coefficients=odd if np.any(odd) else None,
    )


def _aberrated_ctf(reference, group, astigmatism_angle, coma_sign=1.0, trefoil_map=None):
    """`AberratedCTF` from RELION's parameters, for the groups it can describe.
    `coma_sign` and `trefoil_map` alter the mapping, for controls."""
    cs = float(reference["spherical_aberration"])
    wavelength = float(reference["wavelength"])
    odd = reference["odd_zernike"][group]
    assert not np.any(odd[6:]) and not np.any(reference["even_zernike"][group])
    # Zernike::oddIndexToMN: coma (sin, cos) at 3, 4 and trefoil at 2, 5
    to_um = -3.0 / (2 * np.pi * wavelength**2) * 1e-4
    coma = cs * reference["beam_tilt"][group] + to_um * np.array([odd[4], odd[3]])
    trefoil = to_um * np.array([odd[5], odd[2]])
    if trefoil_map is not None:
        trefoil = trefoil_map(trefoil)
    return cxs.AberratedCTF(
        *_astigmatism(reference, astigmatism_angle),
        cs,
        coma_xy_in_um=coma_sign * coma if np.any(coma) else None,
        trefoil_xy_in_um=trefoil if np.any(trefoil) else None,
    )


def _evaluate(ctf, reference, group):
    config = _image_config(reference, group)
    return np.asarray(
        ctf(config, amplitude_contrast_ratio=float(reference["amplitude_contrast"]))
    )


def _real_image_spectrum(spectrum):
    """The `rfft2` of a real image: its columns `k_x = 0` and `n / 2` are
    Hermitian in `k_y`."""
    spectrum = np.array(spectrum, dtype=complex)
    n = spectrum.shape[0]
    for column in (0, n // 2):
        spectrum[:, column] = (
            spectrum[:, column] + np.conj(spectrum[-np.arange(n) % n, column])
        ) / 2
    return spectrum


#
# relion_ctf_toolbox: the real CTF, with rlnMagMat and rlnEvenZernike
#
def _toolbox_ctf(index):
    """RELION's CTF, and the row it is compared on: RELION's `getFftwImage` puts
    the Nyquist row at `k_y = +1/2`, `cryojax` at `-1/2` (`fftfreq`), an alias
    with different values for an astigmatic CTF, so it is left out."""
    relion_ctf = np.fft.rfft2(_TOOLBOX["images"][index].astype(float))
    rows = np.arange(relion_ctf.shape[0]) != relion_ctf.shape[0] // 2
    return relion_ctf, rows


def _toolbox_miss(index, **ctf_kwargs):
    """`ctf_toolbox` applies no odd aberrations."""
    group = int(_TOOLBOX["optics_group"][index])
    angle = float(_TOOLBOX["astigmatism_angle"][index])
    relion_ctf, rows = _toolbox_ctf(index)
    ctf = _zernike_ctf(
        _TOOLBOX, group, angle, odd_map=np.zeros_like, tilt_sign=0.0, **ctf_kwargs
    )
    ctf = _real_image_spectrum(_evaluate(ctf, _TOOLBOX, group))
    return np.abs(relion_ctf + ctf)[rows].max()


@pytest.mark.parametrize("index", range(len(_TOOLBOX["images"])))
def test_ctf_matches_relion_ctf_toolbox(index):
    assert _toolbox_miss(index) < 1e-6


#
# relion_particle_subtract: the complex CTF and shift (single-voxel map), and the
# projection (asymmetric map)
#
def _subtracted_spectrum(image):
    """`relion_particle_subtract` of a zero particle is minus RELION's prediction,
    centred at `n // 2`: that is `cryojax`'s prediction, centred at the origin."""
    return np.fft.rfft2(np.fft.ifftshift(image.astype(float)))


def _shift(config, origin):
    """RELION places a particle at the centre minus `rlnOriginX/YAngst`."""
    k = np.asarray(config.get_frequency_grid(anisotropy=False))
    return np.exp(2j * np.pi * (k[..., 0] * origin[0] + k[..., 1] * origin[1]))


def _projected_band(config, magnification):
    """RELION's projector keeps `|M k| <= n / 2` pixels (an ellipse under
    `rlnMagMat`): compare strictly inside it."""
    n = config.shape[0]
    k = np.asarray(config.get_frequency_grid(anisotropy=False))
    radius = np.linalg.norm(k, axis=-1) * n * config.pixel_size
    return radius * np.linalg.norm(magnification, 2) < n / 2 - 1


def _delta_miss(index, ctf_fn=_zernike_ctf, **ctf_kwargs):
    """With a single-voxel map, RELION's prediction is its complex CTF (beam tilt
    and odd Zernike phase included) times the shift, with no free scale."""
    group = int(_SUBTRACT["optics_group"][index])
    config = _image_config(_SUBTRACT, group)
    angle = float(_SUBTRACT["astigmatism_angle"][index])
    ctf = _evaluate(ctf_fn(_SUBTRACT, group, angle, **ctf_kwargs), _SUBTRACT, group)
    prediction = _real_image_spectrum(ctf * _shift(config, _SUBTRACT["origin"][index]))
    band = _projected_band(config, _SUBTRACT["magnification_matrix"][group])
    relion = _subtracted_spectrum(_SUBTRACT["images"][index])
    return np.abs(relion - prediction)[band].max()


@pytest.mark.parametrize("index", range(len(_SUBTRACT["images"])))
def test_odd_aberrations_match_relion_particle_subtract(index):
    assert _delta_miss(index) < 1e-6


_ABERRATED_INDICES = [
    i
    for i, g in enumerate(_SUBTRACT["optics_group"])
    if not np.any(_SUBTRACT["odd_zernike"][g][6:])
    and not np.any(_SUBTRACT["even_zernike"][g])
]


@pytest.mark.parametrize("index", _ABERRATED_INDICES)
def test_aberrated_ctf_matches_relion_particle_subtract(index):
    """`AberratedCTF` from RELION's beam tilt, and coma and trefoil coefficients."""
    assert _delta_miss(index, _aberrated_ctf) < 1e-6


@functools.cache
def _volume(axes=(0, 1, 2)):
    voxels = np.transpose(_PROJECTION["map"], axes)
    return cxs.FourierVoxelGridVolume.from_real_voxel_grid(
        jnp.asarray(voxels, dtype=float), pad_scale=2.0
    )


def _map_prediction(
    index,
    anisotropy_sign=1.0,
    angle_sign=-1.0,
    offset_sign=-1.0,
    axes=(0, 1, 2),
    offset_in_specimen=True,
):
    """`cryojax`'s image of the asymmetric map, as RELION's. The arguments alter
    the mapping, for controls."""
    group = int(_PROJECTION["optics_group"][index])
    config = _image_config(_PROJECTION, group, anisotropy_sign)
    rot, tilt, psi = angle_sign * _PROJECTION["euler_angles"][index]
    offset = offset_sign * _PROJECTION["origin"][index]
    if offset_in_specimen:
        offset = np.linalg.solve(_PROJECTION["magnification_matrix"][group], offset)
    pose = cxs.EulerAnglePose(*offset, rot, tilt, psi)
    ctf = _zernike_ctf(_PROJECTION, group, float(_PROJECTION["astigmatism_angle"][index]))
    model = cxs.LinearImageModel(
        _volume(axes),
        pose,
        config,
        cxs.ContrastTransferTheory(
            ctf, amplitude_contrast_ratio=float(_PROJECTION["amplitude_contrast"])
        ),
        cxs.FourierSliceExtraction(),
    )
    image = np.fft.ifftshift(np.asarray(model.simulate())) / config.pixel_size
    band = _projected_band(config, _PROJECTION["magnification_matrix"][group])
    return np.fft.rfft2(image), band


def _map_miss(index, **kwargs):
    """The largest difference from RELION's image, relative to its peak."""
    relion = _subtracted_spectrum(_PROJECTION["images"][index])
    prediction, band = _map_prediction(index, **kwargs)
    return np.abs(relion - prediction)[band].max() / np.abs(relion).max()


@pytest.mark.parametrize("index", range(len(_PROJECTION["images"])))
def test_projection_matches_relion_particle_subtract(index):
    """The asymmetric map's image at each particle's pose, origin, magnification,
    and aberrations, through `LinearImageModel`, with no free scale. RELION's
    trilinear interpolation (at `--pad 4`) and `cryojax`'s each miss the map's
    analytic projection by up to about 6e-3 of the peak here."""
    assert _map_miss(index) < 1e-2


#
# Each comparison above fails for a wrong convention
#
def _subtract_index(name, off_centre=True):
    group = _group(_SUBTRACT, name)
    candidates = [
        i
        for i in range(len(_SUBTRACT["optics_group"]))
        if _SUBTRACT["optics_group"][i] == group
        and np.any(_SUBTRACT["origin"][i]) == off_centre
    ]
    return candidates[0]


@pytest.mark.parametrize(
    "name, ctf_kwargs",
    [
        ("beam_tilt", dict(tilt_sign=-1.0)),  # cisTEM's beam tilt convention
        ("coma", dict(odd_map=lambda o: -o)),
        ("trefoil", dict(odd_map=lambda o: -o)),
        ("odd_zernike", dict(odd_map=lambda o: -o)),
        # cos and sin swapped, a mirror about the diagonal
        (
            "odd_zernike",
            dict(odd_map=lambda o: o[[1, 0, 5, 4, 3, 2, 11, 10, 9, 8, 7, 6]]),
        ),
        ("magnification_zernike", dict(odd_map=lambda o: -o)),
    ],
)
def test_relion_comparison_is_sensitive_to_the_odd_conventions(name, ctf_kwargs):
    assert _delta_miss(_subtract_index(name)) < 1e-6
    assert _delta_miss(_subtract_index(name), **ctf_kwargs) > 0.1


@pytest.mark.parametrize(
    "ctf_kwargs",
    [
        dict(coma_sign=-1.0),
        dict(trefoil_map=lambda t: -t),
        dict(trefoil_map=lambda t: t * np.array([1.0, -1.0])),
        dict(trefoil_map=lambda t: t / 3),
    ],
)
def test_relion_comparison_is_sensitive_to_the_aberrated_ctf_mapping(ctf_kwargs):
    index = _subtract_index("magnification_odd")
    assert _delta_miss(index, _aberrated_ctf) < 1e-6
    assert _delta_miss(index, _aberrated_ctf, **ctf_kwargs) > 0.1


@pytest.mark.parametrize(
    "even_map",
    [
        lambda e: -e,
        # cos and sin swapped, a mirror about the diagonal
        lambda e: e[[0, 3, 2, 1, 8, 7, 6, 5, 4]],
    ],
)
def test_relion_comparison_is_sensitive_to_the_even_conventions(even_map):
    group = _group(_TOOLBOX, "even_zernike")
    index = [i for i, g in enumerate(_TOOLBOX["optics_group"]) if g == group][1]
    assert _toolbox_miss(index) < 1e-6
    assert _toolbox_miss(index, even_map=even_map) > 0.1


def test_relion_comparison_is_sensitive_to_the_origin_and_the_hand():
    index = _subtract_index("coma")
    relion = _subtracted_spectrum(_SUBTRACT["images"][index])
    mirrored = _subtracted_spectrum(_SUBTRACT["images"][index][::-1])
    group = int(_SUBTRACT["optics_group"][index])
    config = _image_config(_SUBTRACT, group)
    angle = float(_SUBTRACT["astigmatism_angle"][index])
    ctf = _evaluate(_zernike_ctf(_SUBTRACT, group, angle), _SUBTRACT, group)
    prediction = ctf * _shift(config, _SUBTRACT["origin"][index])
    band = _projected_band(config, _SUBTRACT["magnification_matrix"][group])
    reversed_shift = _shift(config, -2 * _SUBTRACT["origin"][index])
    assert np.abs(relion - prediction)[band].max() < 1e-6
    assert np.abs(relion - prediction * reversed_shift)[band].max() > 0.1
    assert np.abs(mirrored - prediction)[band].max() > 0.1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(angle_sign=1.0),  # RELION's angles as they are
        dict(offset_sign=1.0),  # `rlnOriginX/YAngst` as the offset
        dict(axes=(2, 1, 0)),  # the map indexed `[x, y, z]`
        dict(axes=(0, 2, 1)),  # the map indexed `[z, x, y]`
    ],
)
def test_relion_comparison_is_sensitive_to_the_pose_and_the_axes(kwargs):
    index = _subtract_index("plain")
    assert _map_miss(index) < 1e-2
    assert _map_miss(index, **kwargs) > 0.1


def test_relion_comparison_is_sensitive_to_the_frame_of_the_origin():
    """Under `rlnMagMat`, `-origin` as the pose's offset misses by 3e-2 to 4e-2."""
    index = _subtract_index("magnification")
    assert _map_miss(index) < 1e-2
    assert _map_miss(index, offset_in_specimen=False) > 2.5e-2


def test_relion_comparison_is_sensitive_to_the_magnification_angle():
    group = _group(_TOOLBOX, "magnification")
    index = [i for i, g in enumerate(_TOOLBOX["optics_group"]) if g == group][1]
    relion_ctf, rows = _toolbox_ctf(index)
    angle = float(_TOOLBOX["astigmatism_angle"][index])
    config = _image_config(_TOOLBOX, group, anisotropy_sign=-1.0)
    old = _zernike_ctf(_TOOLBOX, group, angle)(
        config, amplitude_contrast_ratio=float(_TOOLBOX["amplitude_contrast"])
    )
    old = _real_image_spectrum(np.asarray(old))
    assert _toolbox_miss(index) < 1e-6
    assert np.abs(relion_ctf + old)[rows].max() > 0.1
    # and so is the projection
    index = _subtract_index("magnification")
    assert _map_miss(index) < 1e-2
    assert _map_miss(index, anisotropy_sign=-1.0) > 0.1


@functools.cache
def _ewald_volume():
    return cxs.FourierVoxelGridVolume.from_real_voxel_grid(
        jnp.asarray(_EWALD["map"], dtype=float), pad_scale=2.0
    )


def _ewald_miss(z_sign, index, integrator):
    """The largest difference from the frozen particle RELION reconstructed best,
    relative to its peak."""
    n, pixel_size = int(_EWALD["box_size"]), float(_EWALD["pixel_size"])
    config = cxs.BasicImageConfig(
        (n, n), pixel_size, voltage_in_kilovolts=float(_EWALD["voltage"])
    )
    rot, tilt, psi = _EWALD["euler_angles"][index]
    ctf = cxs.AstigmaticCTF(
        defocus_in_angstroms=float(_EWALD["defocus"][index]),
        spherical_aberration_in_mm=float(_EWALD["spherical_aberration"]),
    )
    image = cxs.ContrastImageModel(
        _ewald_volume(),
        cxs.EulerAnglePose(phi_angle=-rot, theta_angle=-tilt, psi_angle=-psi),
        config,
        cxs.WeakPhaseScatteringTheory(
            integrator,
            cxs.ContrastTransferTheory(
                ctf, amplitude_contrast_ratio=float(_EWALD["amplitude_contrast"])
            ),
        ),
    ).simulate()
    frozen = _EWALD["images"][list(_EWALD["z_sign"]).index(z_sign), index]
    return np.abs(-np.asarray(image) / pixel_size - frozen).max() / np.abs(frozen).max()


@pytest.mark.parametrize("index", range(_EWALD["images"].shape[1]))
@pytest.mark.parametrize("z_sign", [1, -1])
def test_ewald_sphere_matches_the_particles_relion_reconstructs(z_sign, index):
    """Measured 6e-8 (the particles are stored in float32)."""
    assert _ewald_miss(z_sign, index, cxs.EwaldSphereExtraction(z_sign=z_sign)) < 1e-3


@pytest.mark.parametrize("z_sign", [1, -1])
def test_relion_ewald_comparison_is_sensitive_to_the_curvature(z_sign):
    """The other `z_sign` misses by 4e-2 to 6e-2, the projection by 2e-2 to 3e-2."""
    for index in range(_EWALD["images"].shape[1]):
        flipped = cxs.EwaldSphereExtraction(z_sign=-z_sign)
        assert _ewald_miss(z_sign, index, flipped) > 1e-2
        assert _ewald_miss(z_sign, index, cxs.FourierSliceExtraction()) > 1e-2
