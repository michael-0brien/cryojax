"""Inputs for, and packing of, the RELION reference data used by
`test_agree_with_relion.py`. Run through `generate_relion_references.sh`, which
calls this script before and after running RELION:

    python tests/generate_relion_references.py inputs <work-dir>
    python tests/generate_relion_references.py pack <work-dir> <relion-version>

RELION has no Python package, so its output is frozen into
`tests/data/relion_*.npz`. Two RELION programs are used, so that a disagreement in
one and not the other locates it:

- `relion_ctf_toolbox --i` multiplies each particle image by its CTF. The images are
  a delta at pixel `[0, 0]`, so the output's `rfft2` is RELION's CTF, with the
  optics group's `rlnMagMat` (but no odd aberrations).
- `relion_particle_subtract` subtracts RELION's prediction of each particle from
  it. The particles are zero, so the output is minus the prediction, centred at
  `n // 2`: the projection of the map at the particle's Euler angles and
  `applyAnisoMag`, shifted by its origin, times the CTF and the odd-aberration phase
  (beam tilt, `rlnOddZernike`). With a single voxel at the centre the projection's
  spectrum is flat, so the output is the complex CTF exactly; an asymmetric map of
  three Gaussian blobs adds the projection, which pins down the Euler angles and the
  map's axis order.
"""

import os
import sys
from pathlib import Path

import mrcfile
import numpy as np


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

BOX_SIZE, PIXEL_SIZE, VOLTAGE, CS, AC = 64, 1.1, 300.0, 2.7, 0.07
DEFOCUS_U, DEFOCUS_V = 15200.0, 14700.0  # angstroms
# The asymmetric map's blobs: ((x, y, z) position, amplitude, standard deviation),
# in pixels from the centre `n // 2`
BLOBS = [((8, 3, -2), 1.0, 2.0), ((-4, -9, 5), 0.6, 2.5), ((2, 5, 10), 0.8, 1.6)]
# Particle Euler angles (rlnAngleRot, rlnAngleTilt, rlnAnglePsi), in degrees
POSES = [
    (20.0, 50.0, -70.0),
    (-130.0, 110.0, 40.0),
    (75.0, 160.0, 200.0),
    (300.0, 25.0, -15.0),
]

# Anisotropic magnification `I + a [[cos 2phi, sin 2phi], [sin 2phi, -cos 2phi]]`
ANISOTROPY, ANISOTROPY_ANGLE = 0.03, 25.0
# `rlnBeamTiltX/Y` in mrad; coma and trefoil coefficients (x, y) of `rlnOddZernike`
BEAM_TILT = (0.4, -0.25)
COMA, TREFOIL = (8.0, -5.0), (3.0, 6.0)
# `rlnEvenZernike` to fourth order and `rlnOddZernike` to fifth order, in radians
EVEN_ZERNIKE = (0.2, 1.5, -2.0, 1.0, 25.0, -4.0, 5.0, 3.0, -20.0)
ODD_ZERNIKE = (0.5, -0.3, 2.0, 4.0, -3.0, 1.5, 30.0, -4.0, 3.0, -2.5, 5.0, 40.0)


def _magnification_matrix():
    t = np.deg2rad(2 * ANISOTROPY_ANGLE)
    return np.eye(2) + ANISOTROPY * np.array(
        [[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]]
    )


def _odd_zernike(coma, trefoil):
    """RELION's odd Zernike vector (`Zernike::oddIndexToMN`): indices 0, 1 are
    the tilt (sin, cos), 2 and 5 trefoil (sin, cos), 3 and 4 coma (sin, cos). The
    coma polynomial `3 rho^3 - 2 rho` also shifts the image; the tilt terms cancel
    that, as `TiltHelper::insertTilt` does."""
    odd = np.zeros(len(ODD_ZERNIKE))
    odd[4], odd[3] = coma
    odd[1], odd[0] = 2 * coma[0], 2 * coma[1]
    odd[5], odd[2] = trefoil
    return odd


# Optics groups: (name, beam tilt, odd Zernike, even Zernike, magnification matrix)
_NO_TILT, _NO_MAG = (0.0, 0.0), np.eye(2)
_NO_ODD, _NO_EVEN = np.zeros(len(ODD_ZERNIKE)), np.zeros(len(EVEN_ZERNIKE))
_MAG = _magnification_matrix()
_EVEN, _ODD = np.array(EVEN_ZERNIKE), np.array(ODD_ZERNIKE)
OPTICS = [
    ("plain", _NO_TILT, _NO_ODD, _NO_EVEN, _NO_MAG),
    ("beam_tilt", BEAM_TILT, _NO_ODD, _NO_EVEN, _NO_MAG),
    ("coma", _NO_TILT, _odd_zernike(COMA, (0.0, 0.0)), _NO_EVEN, _NO_MAG),
    ("trefoil", _NO_TILT, _odd_zernike((0.0, 0.0), TREFOIL), _NO_EVEN, _NO_MAG),
    ("magnification", _NO_TILT, _NO_ODD, _NO_EVEN, _MAG),
    ("magnification_odd", _NO_TILT, _odd_zernike(COMA, TREFOIL), _NO_EVEN, _MAG),
    ("even_zernike", _NO_TILT, _NO_ODD, _EVEN, _NO_MAG),
    ("odd_zernike", _NO_TILT, _ODD, _NO_EVEN, _NO_MAG),
    ("magnification_zernike", BEAM_TILT, _ODD, _EVEN, _MAG),
]  # fmt: skip
_GROUP = {o[0]: g for g, o in enumerate(OPTICS)}
# ctf_toolbox particles: (optics group, astigmatism angle)
TOOLBOX_PARTICLES = [
    (_GROUP[name], angle)
    for name in ("plain", "magnification", "even_zernike", "magnification_zernike")
    for angle in (0.0, 30.0, 75.0, 125.0)
]
# particle_subtract particles: (optics group, astigmatism angle, origin in pixels,
# Euler angles)
SUBTRACT_PARTICLES = [
    (g, angle, origin, POSES[(2 * g + i) % len(POSES)])
    for g in range(len(OPTICS))
    for i, (angle, origin) in enumerate([(30.0, (0, 0)), (125.0, (2, -3))])
]


def blob_map():
    """The asymmetric map, indexed `[z, y, x]` as an MRC file stores it. Its tails
    below `1e-6` are zero, so that it compresses."""
    n = BOX_SIZE
    z, y, x = np.meshgrid(*3 * [np.arange(n) - n // 2], indexing="ij")
    density = sum(
        amplitude
        * np.exp(-((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2) / (2 * sigma**2))
        for (px, py, pz), amplitude, sigma in BLOBS
    )
    return np.where(density < 1e-6, 0.0, density).astype(np.float32)


def relion_wavelength():
    """RELION's wavelength (src/ctf.cpp, `CTF::initialise`), in angstroms."""
    voltage = 1e3 * VOLTAGE
    return 12.2643247 / np.sqrt(voltage * (1.0 + voltage * 0.978466e-6))


def _write_mrc(path, data):
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(data, dtype=np.float32))
        mrc.voxel_size = PIXEL_SIZE


def _star(path, optics_groups, particles):
    """`particles`: (image name, optics group index, astigmatism angle, origin,
    Euler angles)."""
    optics_columns = [
        "rlnOpticsGroupName", "rlnOpticsGroup", "rlnImagePixelSize", "rlnImageSize",
        "rlnImageDimensionality", "rlnVoltage", "rlnSphericalAberration",
        "rlnAmplitudeContrast", "rlnBeamTiltX", "rlnBeamTiltY", "rlnOddZernike",
        "rlnEvenZernike", "rlnMagMat00", "rlnMagMat01", "rlnMagMat10", "rlnMagMat11",
    ]  # fmt: skip
    particle_columns = [
        "rlnImageName", "rlnMicrographName", "rlnOpticsGroup", "rlnDefocusU",
        "rlnDefocusV", "rlnDefocusAngle", "rlnCtfBfactor", "rlnCtfScalefactor",
        "rlnPhaseShift", "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
        "rlnOriginXAngst", "rlnOriginYAngst", "rlnClassNumber", "rlnGroupNumber",
    ]  # fmt: skip
    lines = ["", "# version 50001", "", "data_optics", "", "loop_"]
    lines += [f"_{c} #{i}" for i, c in enumerate(optics_columns, 1)]
    for i, g in enumerate(optics_groups, 1):
        name, (tx, ty), odd, even, m = OPTICS[g]
        odd, even = ("[" + ",".join(f"{c:.10g}" for c in v) + "]" for v in (odd, even))
        lines.append(
            f"{name} {i} {PIXEL_SIZE} {BOX_SIZE} 2 {VOLTAGE} {CS} {AC} {tx} {ty} {odd} "
            f"{even} " + " ".join(f"{v:.12g}" for v in m.ravel())
        )
    lines += ["", "", "data_particles", "", "loop_"]
    lines += [f"_{c} #{i}" for i, c in enumerate(particle_columns, 1)]
    for image, g, angle, (ox, oy), (rot, tilt, psi) in particles:
        lines.append(
            f"{image} mic.mrc {optics_groups.index(g) + 1} {DEFOCUS_U} {DEFOCUS_V} "
            f"{angle} 0 1 0 {rot} {tilt} {psi} {ox * PIXEL_SIZE} {oy * PIXEL_SIZE} 1 1"
        )
    Path(path).write_text("\n".join(lines) + "\n")


def write_inputs(work):
    """Maps, particle stacks and STAR files, in `work`."""
    n = BOX_SIZE
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    delta = np.zeros((n, n, n))
    delta[n // 2, n // 2, n // 2] = 1.0
    _write_mrc(work / "delta.mrc", delta)
    _write_mrc(work / "blobs.mrc", blob_map())

    images = np.zeros((len(TOOLBOX_PARTICLES), n, n))
    images[:, 0, 0] = 1.0
    _write_mrc(work / "deltas.mrcs", images)
    _write_mrc(work / "zeros.mrcs", np.zeros((len(SUBTRACT_PARTICLES), n, n)))
    noise = np.random.default_rng(0).normal(size=(2 * len(OPTICS), n, n))
    _write_mrc(work / "noise.mrcs", noise)

    all_groups = list(range(len(OPTICS)))
    _star(
        work / "toolbox.star",
        all_groups,
        [
            (f"{i + 1:06d}@deltas.mrcs", g, a, (0, 0), (0.0, 0.0, 0.0))
            for i, (g, a) in enumerate(TOOLBOX_PARTICLES)
        ],
    )
    _star(
        work / "subtract.star",
        all_groups,
        [
            (f"{i + 1:06d}@zeros.mrcs", g, a, o, e)
            for i, (g, a, o, e) in enumerate(SUBTRACT_PARTICLES)
        ],
    )
    # A refine run only provides a valid optimiser.star, which must know the same
    # optics groups as the particles subtracted with it
    _star(
        work / "refine.star",
        all_groups,
        [
            (f"{i + 1:06d}@noise.mrcs", i // 2, 0.0, (0, 0), (0.0, 0.0, 0.0))
            for i in range(2 * len(OPTICS))
        ],
    )


def _read_star_particles(path):
    lines = Path(path).read_text().splitlines()
    start = max(i for i, line in enumerate(lines) if line.startswith("data_particles"))
    columns, rows = [], []
    for line in lines[start:]:
        if line.startswith("_rln"):
            columns.append(line.split()[0][1:])
        elif "@" in line:
            rows.append(dict(zip(columns, line.split())))
    return rows


def _read_image(name, relative_to):
    index, path = name.split("@")
    with mrcfile.open(Path(relative_to) / path, permissive=True) as mrc:
        return np.array(mrc.data[int(index) - 1], dtype=np.float32)


def _subtracted_images(work, output):
    images = {}
    for row in _read_star_particles(work / output / "particles_subtracted.star"):
        index = int(row["rlnImageOriginalName"].split("@")[0]) - 1
        images[index] = _read_image(row["rlnImageName"], work)
    return np.stack([images[i] for i in range(len(images))])


def pack(work, relion_version):
    work = Path(work)
    toolbox = [
        _read_image(row["rlnImageName"], work)
        for row in _read_star_particles(work / "toolbox_toolbox.star")
    ]
    optics = dict(
        optics_names=np.array([o[0] for o in OPTICS]),
        beam_tilt=np.array([o[1] for o in OPTICS]),
        odd_zernike=np.array([o[2] for o in OPTICS]),
        even_zernike=np.array([o[3] for o in OPTICS]),
        magnification_matrix=np.array([o[4] for o in OPTICS]),
    )
    common = dict(
        box_size=BOX_SIZE,
        pixel_size=PIXEL_SIZE,
        voltage=VOLTAGE,
        spherical_aberration=CS,
        amplitude_contrast=AC,
        defocus_u=DEFOCUS_U,
        defocus_v=DEFOCUS_V,
        wavelength=relion_wavelength(),
        relion_version=relion_version,
        **optics,
    )
    np.savez_compressed(
        os.path.join(DATA_DIR, "relion_ctf_toolbox.npz"),
        images=np.stack(toolbox),
        optics_group=np.array([g for g, _ in TOOLBOX_PARTICLES]),
        astigmatism_angle=np.array([a for _, a in TOOLBOX_PARTICLES]),
        **common,
    )
    particles = dict(
        optics_group=np.array([p[0] for p in SUBTRACT_PARTICLES]),
        astigmatism_angle=np.array([p[1] for p in SUBTRACT_PARTICLES]),
        origin=PIXEL_SIZE * np.array([p[2] for p in SUBTRACT_PARTICLES], dtype=float),
        euler_angles=np.array([p[3] for p in SUBTRACT_PARTICLES]),
    )
    # One file per map, each under 500 kB
    np.savez_compressed(
        os.path.join(DATA_DIR, "relion_particle_subtract.npz"),
        images=_subtracted_images(work, "subtract_delta"),
        **particles,
        **common,
    )
    np.savez_compressed(
        os.path.join(DATA_DIR, "relion_projection.npz"),
        images=_subtracted_images(work, "subtract_blobs"),
        map=blob_map(),
        **particles,
        **common,
    )


if __name__ == "__main__":
    if sys.argv[1] == "inputs":
        write_inputs(sys.argv[2])
    elif sys.argv[1] == "pack":
        pack(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(f"unknown command {sys.argv[1]!r}: use 'inputs' or 'pack'")
