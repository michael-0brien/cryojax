"""Regenerate the cisTEM reference data used by `test_agree_with_cistem.py`.

`pycistem` is *not* a test dependency. Instead, the values cisTEM produces are
frozen into `tests/data/cistem_*.npz`, so that the tests run everywhere without it
(its wheels are Linux-only and capped at Python < 3.12).

Run this script to re-validate `cryojax` against cisTEM, for example after
changing a convention that these tests pin down:

    pip install 'pycistem==0.4.1'
    python tests/generate_cistem_references.py

It rewrites the `.npz` files in place. Commit the result together with the
change that motivated it.
"""

import os
import tempfile

import numpy as np


try:
    from pycistem.core import CTF as CistemCTF, AnglesAndShifts, Image  # pyright: ignore
except ModuleNotFoundError as err:  # pragma: no cover
    raise SystemExit(
        "`pycistem` is required to regenerate the reference data, but is not "
        "installed. Install it with `pip install 'pycistem==0.4.1'` (Linux only, "
        "Python < 3.12)."
    ) from err


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# CTF: `(defocus1, defocus2, astigmatism_angle, kV, cs, ac, pixel_size)`. The grid
# is small on purpose: cisTEM's CTF is evaluated pointwise, so a coarse grid still
# samples the full frequency range and the whole range of astigmatism angles.
CTF_GRID_SIZE = 128
CTF_PARAMETERS = [
    (12000.0, 12000.0, 0.0, 300.0, 2.7, 0.07, 1.0),
    (12000.0, 12000.0, 0.0, 200.0, 0.01, 0.12, 1.3),
    (1200.0, 1200.0, 0.0, 300.0, 2.7, 0.07, 1.5),
    (24000.0, 12000.0, 30.0, 300.0, 2.7, 0.07, 0.9),
    (24000.0, 24000.0, 0.0, 300.0, 2.7, 0.07, 2.0),
    (9000.0, 7000.0, 180.0, 300.0, 2.7, 0.07, 1.0),
    (12000.0, 9000.0, 0.0, 200.0, 2.7, 0.07, 0.9),
    (12000.0, 12000.0, 60.0, 200.0, 2.7, 0.02, 0.75),
    (12000.0, 3895.0, 45.0, 200.0, 2.7, 0.07, 2.2),
]

# Beam tilt: `CTF_PARAMETERS`' columns, then `(beam_tilt_x, beam_tilt_y)` in radians
BEAM_TILT_PARAMETERS = [
    (15100.0, 14900.0, 20.0, 300.0, 2.7, 0.07, 1.2, 0.5e-3, 0.0),
    (15100.0, 14900.0, 20.0, 300.0, 2.7, 0.07, 1.2, 0.0, -0.5e-3),
    (12000.0, 9000.0, 75.0, 300.0, 2.7, 0.07, 0.9, 0.383e-3, 0.321e-3),
    (24000.0, 24000.0, 0.0, 200.0, 2.7, 0.1, 1.5, -1.0e-3, 0.4e-3),
    (9000.0, 7000.0, 180.0, 300.0, 0.01, 0.07, 1.0, 1.0e-3, 1.0e-3),
]

# Magnification distortion: `(angle, major, minor)` of
# `Image::CorrectMagnificationDistortion`, with `major + minor = 2`, applied to round
# gaussians at `ANISOTROPY_CENTERS` (pixels from the box center, `(x, y)`)
ANISOTROPY_BOX_SIZE = 96
ANISOTROPY_SIGMA = 6.0
ANISOTROPY_CENTERS = [(0.0, 0.0), (16.0, 6.0), (-9.0, 18.0), (-20.0, -10.0)]
ANISOTROPY_PARAMETERS = [
    (0.0, 1.03, 0.97),
    (30.0, 1.05, 0.95),
    (-75.0, 1.04, 0.96),
    (125.0, 1.02, 0.98),
]

# Projection: this test pins down the pose (Euler angle) convention, so it spends
# its resolution budget on angular coverage rather than on a large box. Includes
# the `theta = 0` and `theta = 180` gimbal cases, negative angles, and wrap-around.
PROJECTION_BOX_SIZE = 64
PROJECTION_VOXEL_SIZE = 1.0
PROJECTION_ANGLES = [
    (0.0, 0.0, 0.0),
    (10.0, 90.0, 170.0),
    (10.0, 80.0, -20.0),
    (-1.2, 90.5, 67.0),
    (-50.0, 62.0, -21.0),
    (0.0, 180.0, 0.0),
    (45.0, 0.0, 45.0),
    (90.0, 45.0, -90.0),
    (-120.0, 135.0, 30.0),
    (180.0, 90.0, 180.0),
    (30.0, 0.5, -30.0),
    (-75.0, 179.5, 120.0),
]


def generate_ctf_reference():
    """Compute cisTEM's 2D CTF for each parameter set, on the `rfft` grid of an
    image of shape `(CTF_GRID_SIZE, CTF_GRID_SIZE)`.

    cisTEM computes every pixel's azimuth itself: an all-ones spectrum is
    multiplied by the CTF with `Image::ApplyCTF`, and read back by logical
    Fourier coordinate, `x` the fast (column) axis and `y` the row. The result
    is laid out as `cryojax` lays out an image's `rfft`, `[row, column] = [y, x]`
    with `x` the half axis, so the test pins down the azimuth convention too,
    which handing cisTEM an azimuth computed here could not.
    """
    reference, wavelengths = [], []
    for defocus1, defocus2, astig_angle, kV, cs, ac, pixel_size in CTF_PARAMETERS:
        cistem_ctf = CistemCTF(
            kV=kV,
            cs=cs,
            ac=ac,
            defocus1=defocus1,
            defocus2=defocus2,
            astig_angle=astig_angle,
            pixel_size=pixel_size,
        )
        reference.append(_apply_ctf_to_ones(cistem_ctf, apply_beam_tilt=False).real)
        wavelengths.append(_wavelength(cistem_ctf, pixel_size))

    return np.stack(reference).astype(np.float32), np.array(wavelengths)


def generate_beam_tilt_reference():
    """Compute cisTEM's complex 2D CTF with a beam tilt for each parameter set, as
    `generate_ctf_reference` does. The beam tilt multiplies the real CTF by a phase
    (`CTF::EvaluateBeamTiltPhaseShift`), which cisTEM evaluates on its own azimuths.
    """
    reference, wavelengths = [], []
    for (
        defocus1,
        defocus2,
        astig_angle,
        kV,
        cs,
        ac,
        pixel_size,
        beam_tilt_x,
        beam_tilt_y,
    ) in BEAM_TILT_PARAMETERS:
        cistem_ctf = CistemCTF(
            kV=kV,
            cs=cs,
            ac=ac,
            defocus1=defocus1,
            defocus2=defocus2,
            astig_angle=astig_angle,
            pixel_size=pixel_size,
            beam_tilt_x=beam_tilt_x,
            beam_tilt_y=beam_tilt_y,
        )
        reference.append(
            _apply_ctf_to_ones(cistem_ctf, apply_beam_tilt=True) / (1.0 + 1.0j)
        )
        wavelengths.append(_wavelength(cistem_ctf, pixel_size))

    return np.stack(reference).astype(np.complex64), np.array(wavelengths)


def _wavelength(cistem_ctf, pixel_size):
    """cisTEM's wavelength in angstroms (its constants are rounded; the tests
    compare at it)."""
    return cistem_ctf.GetWavelength() * pixel_size


def _apply_ctf_to_ones(cistem_ctf, apply_beam_tilt):
    n = CTF_GRID_SIZE
    xs = np.rint(np.fft.rfftfreq(n) * n).astype(int)  # columns: 0, ..., n / 2
    ys = np.rint(np.fft.fftfreq(n) * n).astype(int)  # rows: 0, ..., -1
    image = Image()
    image.Allocate(n, n, True)
    image.SetToConstant(0.0)
    image.ForwardFFT(True)
    # In Fourier space, this sets every float of the buffer: each value is 1 + 1j
    image.SetToConstant(1.0)
    image.ApplyCTF(cistem_ctf, False, apply_beam_tilt, False)
    return np.array(
        [
            [image.ReturnComplexPixelFromLogicalCoord(int(x), int(y), 0, 0j) for x in xs]
            for y in ys
        ]
    )


def generate_anisotropy_reference():
    """Correct an image of round gaussians for each magnification distortion with
    `Image::CorrectMagnificationDistortion`.

    cisTEM leaves the pixels it would sample from outside the box undefined, so only a
    disk around the center, where every sample is inside, is kept; the rest is zero
    and the disk is returned as a mask.
    """
    n = ANISOTROPY_BOX_SIZE
    y, x = np.mgrid[0:n, 0:n] - n // 2
    image = sum(
        np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * ANISOTROPY_SIGMA**2))
        for cx, cy in ANISOTROPY_CENTERS
    ).astype(np.float32)
    references, masks = [], []
    for angle, major, minor in ANISOTROPY_PARAMETERS:
        cistem_image = Image()
        cistem_image.Allocate(n, n, True)
        np.asarray(cistem_image.real_values)[...] = image
        cistem_image.CorrectMagnificationDistortion(angle, major, minor)
        # Output pixels within this radius sample within `n / 2 - 1` of the center
        mask = np.hypot(x, y) <= (n // 2 - 1) * min(major, minor, 1.0)
        references.append(np.where(mask, np.asarray(cistem_image.real_values), 0.0))
        masks.append(mask)

    return np.stack(references).astype(np.float32), np.stack(masks)


def generate_projection_reference():
    """Project a rendered volume at each pose using cisTEM's slice extraction.

    The volume is returned alongside the projections. Freezing it means the test
    does not re-render from a PDB, so it isolates the slice extraction and the
    pose convention from the renderer, the PDB reader, and the scattering
    factor parameters.
    """
    import cryojax.simulator as cxs
    from cryojax.constants import PengScatteringFactorParameters
    from cryojax.io import read_atoms_from_pdb, write_volume_to_mrc
    from cryojax.ndimage._interpolation import deconvolve_interpolation_kernel

    box_size, voxel_size = PROJECTION_BOX_SIZE, PROJECTION_VOXEL_SIZE
    atom_positions, atomic_numbers = read_atoms_from_pdb(
        os.path.join(DATA_DIR, "1uao.pdb"), center=True
    )
    gaussian_volume = cxs.GaussianMixtureVolume.from_tabulated_parameters(
        atom_positions,
        parameters=PengScatteringFactorParameters(atomic_numbers),
        extra_b_factors=10.0,
    )
    render_fn = cxs.GaussianMixtureRenderFn((box_size, box_size, box_size), voxel_size)
    real_voxel_grid = np.asarray(render_fn(gaussian_volume), dtype=np.float32)

    projections = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        # ... cisTEM reads from an MRC. The volume is deconvolved first to
        # compensate for the interpolation kernel that `cryojax` applies when it
        # extracts a fourier slice, so that the two are compared like for like.
        mrc_path = os.path.join(tmp_dir, "volume.mrc")
        write_volume_to_mrc(
            np.asarray(
                deconvolve_interpolation_kernel(real_voxel_grid, sinc_power=2),
                dtype=np.float32,
            ),
            voxel_size,
            mrc_path,
            overwrite=True,
        )
        cistem_volume = Image()
        cistem_volume.QuickAndDirtyReadSlices(mrc_path, 1, box_size)
        cistem_volume.ForwardFFT(True)
        cistem_volume.ZeroCentralPixel()
        cistem_volume.SwapRealSpaceQuadrants()

        for phi, theta, psi in PROJECTION_ANGLES:
            angles = AnglesAndShifts()
            angles.Init(phi, theta, psi, 0.0, 0.0)
            projection = Image()
            projection.Allocate(box_size, box_size, False)
            cistem_volume.ExtractSlice(projection, angles, 1.0, False)
            projection.PhaseShift(angles.ReturnShiftX(), angles.ReturnShiftY(), 0.0)
            projection.SwapRealSpaceQuadrants()
            projection.BackwardFFT()
            projections.append(np.asarray(projection.real_values).copy())

    return real_voxel_grid, np.stack(projections).astype(np.float32)


if __name__ == "__main__":
    ctf, ctf_wavelengths = generate_ctf_reference()
    ctf_path = os.path.join(DATA_DIR, "cistem_ctf.npz")
    np.savez_compressed(
        ctf_path,
        grid_size=np.asarray(CTF_GRID_SIZE),
        parameters=np.asarray(CTF_PARAMETERS, dtype=np.float64),
        wavelength=ctf_wavelengths,
        ctf=ctf,
    )

    beam_tilt, beam_tilt_wavelengths = generate_beam_tilt_reference()
    beam_tilt_path = os.path.join(DATA_DIR, "cistem_beam_tilt.npz")
    np.savez_compressed(
        beam_tilt_path,
        grid_size=np.asarray(CTF_GRID_SIZE),
        parameters=np.asarray(BEAM_TILT_PARAMETERS, dtype=np.float64),
        wavelength=beam_tilt_wavelengths,
        ctf=beam_tilt,
    )

    anisotropy, anisotropy_masks = generate_anisotropy_reference()
    anisotropy_path = os.path.join(DATA_DIR, "cistem_anisotropy.npz")
    np.savez_compressed(
        anisotropy_path,
        box_size=np.asarray(ANISOTROPY_BOX_SIZE),
        sigma=np.asarray(ANISOTROPY_SIGMA),
        centers=np.asarray(ANISOTROPY_CENTERS, dtype=np.float64),
        parameters=np.asarray(ANISOTROPY_PARAMETERS, dtype=np.float64),
        images=anisotropy,
        masks=anisotropy_masks,
    )

    volume, projections = generate_projection_reference()
    projection_path = os.path.join(DATA_DIR, "cistem_projection.npz")
    np.savez_compressed(
        projection_path,
        box_size=np.asarray(PROJECTION_BOX_SIZE),
        voxel_size=np.asarray(PROJECTION_VOXEL_SIZE),
        angles=np.asarray(PROJECTION_ANGLES, dtype=np.float64),
        volume=volume,
        projections=projections,
    )

    for path in (ctf_path, beam_tilt_path, anisotropy_path, projection_path):
        print(f"wrote {path} ({os.path.getsize(path) / 1e6:.3f} MB)")
