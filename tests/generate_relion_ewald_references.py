"""Inputs for, and packing of, the RELION Ewald-sphere reference data used by
`test_agree_with_relion.py`. Run through `generate_relion_ewald_references.sh`, which
calls this script before and after running RELION:

    python tests/generate_relion_ewald_references.py inputs <work-dir>
    python tests/generate_relion_ewald_references.py pack <work-dir> <relion-version>

RELION's Ewald-sphere curvature is in its reconstruction only. `inputs` simulates
noise-free particles of an asymmetric map with `EwaldSphereExtraction(z_sign=...)`,
at a low voltage where the curvature is large, for `z_sign = 1` and `-1`. Each set is
reconstructed by `relion_reconstruct --ewald` with RELION's default curvature and
with `--reverse_curvature`. `pack` checks that each set is reconstructed best by one
curvature, by a margin, `z_sign = 1` by the reversed one, and freezes a few of the
particles: the test compares `cryojax` against them.
"""

import os
import sys
from pathlib import Path

import jax


jax.config.update("jax_enable_x64", True)

import cryojax.simulator as cxs
import equinox as eqx
import jax.numpy as jnp
import mrcfile
import numpy as np
from scipy.spatial.transform import Rotation


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

BOX_SIZE, PIXEL_SIZE, VOLTAGE, CS, AC = 64, 1.0, 20.0, 0.0, 0.07
NUM_PARTICLES, NUM_FROZEN, BATCH = 1500, 4, 250
# Small enough that the CTF's rings stay sampled to Nyquist at 20 kV
DEFOCUS_RANGE = (100.0, 400.0)  # angstroms
MASK_DIAMETER = 56.0  # angstroms
Z_SIGNS = (1, -1)
# RELION's curvature that should reconstruct each `z_sign` best
MATCHING_CURVATURE = {1: "reverse", -1: "default"}
# FSC to the map, averaged over these shells (2.1 to 2.5 Å here)
SHELLS = (26, 31)
MARGIN = 0.02


def blob_map():
    """40 blobs of 1.2 to 2 pixels, within 18 pixels of the centre, indexed
    `[z, y, x]` as an MRC file stores it. Its tails below `1e-6` are zero, so that it
    compresses."""
    n = BOX_SIZE
    rng = np.random.default_rng(0)
    z, y, x = np.meshgrid(*3 * [np.arange(n) - n // 2], indexing="ij")
    density = np.zeros((n, n, n))
    for _ in range(40):
        p = rng.uniform(-1, 1, 3)
        p = 18 * p / max(1.0, np.linalg.norm(p)) * rng.uniform(0.2, 1.0)
        sigma = rng.uniform(1.2, 2.0)
        density += rng.uniform(0.5, 1.0) * np.exp(
            -((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * sigma**2)
        )
    return np.where(density < 1e-6, 0.0, density).astype(np.float32)


def particles():
    """RELION's Euler angles (rot, tilt, psi) in degrees, and defoci in angstroms."""
    euler_angles = Rotation.random(NUM_PARTICLES, rng=np.random.default_rng(1)).as_euler(
        "ZYZ", degrees=True
    )
    defoci = np.random.default_rng(2).uniform(*DEFOCUS_RANGE, NUM_PARTICLES)
    return euler_angles, defoci


def simulate(volume, z_sign, euler_angles, defoci):
    """RELION's particles: minus `cryojax`'s image divided by the pixel size, at
    `EulerAnglePose(-rot, -tilt, -psi)` (see `test_agree_with_relion.py`)."""
    config = cxs.BasicImageConfig(
        (BOX_SIZE, BOX_SIZE), PIXEL_SIZE, voltage_in_kilovolts=VOLTAGE
    )

    @eqx.filter_jit
    @eqx.filter_vmap
    def simulate_one(angles, defocus):
        rot, tilt, psi = angles
        ctf = cxs.AstigmaticCTF(
            defocus_in_angstroms=defocus, spherical_aberration_in_mm=CS
        )
        return cxs.ContrastImageModel(
            volume,
            cxs.EulerAnglePose(phi_angle=-rot, theta_angle=-tilt, psi_angle=-psi),
            config,
            cxs.WeakPhaseScatteringTheory(
                cxs.EwaldSphereExtraction(z_sign=z_sign),
                cxs.ContrastTransferTheory(ctf, amplitude_contrast_ratio=AC),
            ),
        ).simulate()

    images = [
        simulate_one(
            jnp.asarray(euler_angles[i : i + BATCH]), jnp.asarray(defoci[i : i + BATCH])
        )
        for i in range(0, len(defoci), BATCH)
    ]
    return -np.concatenate([np.asarray(image) for image in images]) / PIXEL_SIZE


def _write_mrc(path, data):
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(data, dtype=np.float32))
        mrc.voxel_size = PIXEL_SIZE


def _star(path, stack, euler_angles, defoci):
    optics_columns = [
        "rlnOpticsGroupName", "rlnOpticsGroup", "rlnImagePixelSize", "rlnImageSize",
        "rlnImageDimensionality", "rlnVoltage", "rlnSphericalAberration",
        "rlnAmplitudeContrast",
    ]  # fmt: skip
    particle_columns = [
        "rlnImageName", "rlnMicrographName", "rlnOpticsGroup", "rlnDefocusU",
        "rlnDefocusV", "rlnDefocusAngle", "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
        "rlnOriginXAngst", "rlnOriginYAngst",
    ]  # fmt: skip
    lines = ["", "# version 50001", "", "data_optics", "", "loop_"]
    lines += [f"_{c} #{i}" for i, c in enumerate(optics_columns, 1)]
    lines.append(f"optics1 1 {PIXEL_SIZE} {BOX_SIZE} 2 {VOLTAGE} {CS} {AC}")
    lines += ["", "", "data_particles", "", "loop_"]
    lines += [f"_{c} #{i}" for i, c in enumerate(particle_columns, 1)]
    for i, ((rot, tilt, psi), defocus) in enumerate(zip(euler_angles, defoci)):
        lines.append(
            f"{i + 1:06d}@{stack} mic.mrc 1 {defocus:.6f} {defocus:.6f} 0 "
            f"{rot:.8f} {tilt:.8f} {psi:.8f} 0 0"
        )
    Path(path).write_text("\n".join(lines) + "\n")


def write_inputs(work):
    """The map, and a particle stack and STAR file per `z_sign`, in `work`."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    density = blob_map()
    _write_mrc(work / "map.mrc", density)
    volume = cxs.FourierVoxelGridVolume.from_real_voxel_grid(
        jnp.asarray(density, dtype=float), pad_scale=2.0
    )
    euler_angles, defoci = particles()
    for z_sign in Z_SIGNS:
        name = f"z_sign_{z_sign:+d}"
        _write_mrc(work / f"{name}.mrcs", simulate(volume, z_sign, euler_angles, defoci))
        _star(work / f"{name}.star", f"{name}.mrcs", euler_angles, defoci)


def fsc_to_map(reconstruction, density):
    """The FSC of `reconstruction` to `density`, averaged over `SHELLS`."""
    n = BOX_SIZE
    k = np.fft.fftfreq(n) * n
    shell = np.round(np.sqrt(sum(a**2 for a in np.meshgrid(k, k, k, indexing="ij"))))
    shell = shell.astype(int).ravel()
    f, g = np.fft.fftn(reconstruction).ravel(), np.fft.fftn(density).ravel()
    cross = np.bincount(shell, (f * g.conj()).real)
    norms = np.bincount(shell, np.abs(f) ** 2) * np.bincount(shell, np.abs(g) ** 2)
    fsc = cross / np.sqrt(norms)
    return float(fsc[SHELLS[0] : SHELLS[1]].mean())


def pack(work, relion_version):
    work = Path(work)
    density = blob_map()
    fsc = np.zeros((len(Z_SIGNS), 2))
    for i, z_sign in enumerate(Z_SIGNS):
        name = f"z_sign_{z_sign:+d}"
        for j, curvature in enumerate(("default", "reverse")):
            reconstruction = mrcfile.read(work / f"{name}_{curvature}.mrc")
            fsc[i, j] = fsc_to_map(np.asarray(reconstruction, dtype=float), density)
        matching = ("default", "reverse").index(MATCHING_CURVATURE[z_sign])
        if fsc[i, matching] < fsc[i, 1 - matching] + MARGIN:
            good, bad = fsc[i, matching], fsc[i, 1 - matching]
            raise SystemExit(
                f"`z_sign = {z_sign}`: RELION's {MATCHING_CURVATURE[z_sign]} curvature "
                f"gives an FSC of {good:.4f}, the other {bad:.4f}, short of the margin "
                f"{MARGIN}."
            )
        print(f"z_sign {z_sign:+d}: FSC default {fsc[i, 0]:.4f}, reverse {fsc[i, 1]:.4f}")
    euler_angles, defoci = particles()
    images = np.stack(
        [
            np.asarray(mrcfile.read(work / f"z_sign_{z_sign:+d}.mrcs"))[:NUM_FROZEN]
            for z_sign in Z_SIGNS
        ]
    )
    np.savez_compressed(
        os.path.join(DATA_DIR, "relion_ewald.npz"),
        map=density,
        images=images,
        z_sign=np.array(Z_SIGNS),
        euler_angles=euler_angles[:NUM_FROZEN],
        defocus=defoci[:NUM_FROZEN],
        fsc=fsc,
        curvature=np.array(["default", "reverse"]),
        fsc_shells=np.array(SHELLS),
        box_size=BOX_SIZE,
        pixel_size=PIXEL_SIZE,
        voltage=VOLTAGE,
        spherical_aberration=CS,
        amplitude_contrast=AC,
        relion_version=relion_version,
    )


if __name__ == "__main__":
    if sys.argv[1] == "inputs":
        write_inputs(sys.argv[2])
    elif sys.argv[1] == "pack":
        pack(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(f"unknown command {sys.argv[1]!r}: use 'inputs' or 'pack'")
