# Overview

CryoJAX is a cryo-EM image simulation library for building downstream data analysis applications that leverage the scientific computing resources of JAX. The scope of what is in cryoJAX is 1) Its framework for simulating cryo-EM images and 2) Utilities for building data analysis applications. These are organized into a handful of submodules.

## TL;DR - a full breakdown of cryoJAX

| Submodule | Description |
| :-------- | :---------- |
| [`cryojax.simulator`](./api/simulator/entry-point.md) |  Image simulation models and algorithms |
| [`cryojax.io`](./api/io.md) |  Basic I/O for cryo-EM file formats |
| [`cryojax.ndimage`](./api/ndimage/transformations.md) | Image and volume manipulation |
| [`cryojax.jax_util`](./api/jax_util.md) | Functions improving JAX/Equinox user experience |
| [`cryojax.atom_util`](./api/atom_util.md)  | Operate on atoms and their coordinates |
| [`cryojax.rotations`](./api/rotations.md) | Backend for coordinate rotations |
| [`cryojax.constants`](./api/constants.md) | Handle physical constants |

## Conventions

- Units are in parameter names (e.g. `defocus_in_um`); otherwise lengths are in ångströms and angles in degrees.
- Array axes run `(y, x)` for images and `(z, y, x)` for volumes, so `image[i]` is a row of constant y. Coordinate vectors run `(x, y, z)`, so `positions[:, 0]` holds x.
- Fourier-space arrays are in `rfft` layout, with the zero frequency in the corner.
- Precision follows JAX: float32 unless `jax_enable_x64` is set.

### Comparison with RELION

Like RELION, cryoJAX centres an `N`-pixel axis at index `N // 2`, uses ZYZ Euler angles, and follows CTFFIND4 for defocus and astigmatism. It differs in two ways:

- **Poses** generate the image from the volume, while RELION's undo it: negate RELION's Euler angles and offsets. See [poses](api/simulator/pose.md).
- **Contrast** is not inverted: particles are dark, as in raw micrographs, and the CTF is minus RELION's.

## Environment variables

Read once, when cryoJAX is imported.

| Variable | Default | Effect |
| --- | --- | --- |
| `CRYOJAX_ENABLE_CHECKS` | `false` | Runtime checks, e.g. for a negative pixel size (see the [FAQ](faq.md#i-need-help-with-debugging)). |
| `CRYOJAX_ENABLE_TRITON` | `false` | GPU kernels wherever `enable_triton` is not set (see the [FAQ](faq.md#how-do-i-use-cryojaxs-gpu-kernels)). Replaces `CRYOJAX_ENABLE_PALLAS`. |
| `CRYOJAX_SCATTER_METHOD` | `auto` | The GPU kernels' method for scattering, adding the points onto a grid (spreading and its tangents), by name or by cuFINUFFT's `gpu_method` number: `per-point` (1, cuFINUFFT's nupts-driven: a thread per point, atomically adding into the grid), `tiled-per-point` (2, subproblem-driven: points sorted into tiles in shared memory, a thread per point) or `tiled-per-cell` (3, output-driven: the same tiles, a thread per cell); the tiled two are faster for large float32 problems. `auto` (0) takes `tiled-per-cell` when a point's footprint has at least 256 cells (`width ** d`), else `tiled-per-point`, or `per-point` when one point set's footprints (times the tangent directions and grids) cover the grid fewer than three times, or those of its vmapped point sets number fewer than 200 000 cells per streaming multiprocessor, and `per-point` when neither fits shared memory or Triton cannot build them (with a warning); jax-finufft chooses its own. Type-2 interpolation keeps the default. |
| `CRYOJAX_GATHER_METHOD` | `auto` | The GPU kernels' method for gathering, reading a grid at the points (gaussian spreading's gradients and their tangents): `per-point`, a thread per point, or `per-cell`, a point's footprint across a block's threads. `auto` takes `per-cell` while the points, times the tangent directions and the vmapped batch, number fewer than 128 per streaming multiprocessor, else `per-point`. The non-uniform FFT gathers `per-point`. |
| `CRYOJAX_TRITON_BLOCK_SIZE` | `128` | Points per block in the GPU spreading kernels. Replaces `CRYOJAX_PALLAS_BLOCK_SIZE`. |
| `CRYOJAX_FINUFFT_BACKEND` | `native` | The non-uniform FFT backend: `native` or `jax-finufft` (needs `cryojax[jax-finufft]`). |

<!-- ### [`cryojax.simulator`](./api/simulator/entry-point.md)

This contains algorithms and models for cryo-EM image simulation, as well as a framework for implementing new models and algorithms. See the [simulate an image](./examples/simulate-image.ipynb) tutorial to get started.

### [`cryojax.io`](./api/io.md)

For example, read/write MRC files and PDB/PDBx files.

### [`cryojax.ndimage`](./api/ndimage/transformations.md)

This includes cropping / padding, masks / filters, and downsampling. -->
