# Welcome to cryoJAX!

CryoJAX is a library that simulates cryo-electron microscopy (cryo-EM) images in [JAX](https://jax.readthedocs.io/en/latest/). Like a NumPy/SciPy for cryo-EM, it provides the tools for building data analysis in external workflows and libraries, using the statistical inference and machine learning resources of the JAX ecosystem. Its image simulation is built for reliability and flexibility: it implements a variety of established models and algorithms, and a framework for implementing new ones downstream. If your application needs image simulation that cannot be built downstream, open a [pull request](https://github.com/michael-0brien/cryojax/pulls).

This documentation is currently a work-in-progress. Your patience while we get this project properly documented is much appreciated! Feel free to get in touch on GitHub [issues](https://github.com/michael-0brien/cryojax/issues) if you have any questions, bug reports, or feature requests.

## Installation

Installing `cryojax` is simple. To start, I recommend creating a new virtual environment. For example, you could do this with [`uv`](https://docs.astral.sh/uv/pip/environments/#creating-a-virtual-environment).

```bash
uv venv --python=3.11 ~/path/to/venv/
source ~/path/to/venv/bin/activate
```

Python 3.11.5 or later is required. [Install JAX](https://github.com/google/jax#installation) with CPU or GPU support, then install the latest release of `cryojax`:

```bash
uv pip install cryojax
```

Optional extras: `cryojax[triton-kernels]` for cryoJAX's GPU kernels (Linux, Python 3.12 or later; see the [FAQ](faq.md#how-do-i-use-cryojaxs-gpu-kernels)), and `cryojax[jax-finufft]` for [jax-finufft](https://github.com/flatironinstitute/jax-finufft)'s non-uniform FFTs, used with `CRYOJAX_FINUFFT_BACKEND=jax-finufft`.

To install the latest commit, you can build the repository directly.

```bash
git clone https://github.com/michael-0brien/cryojax
cd cryojax
git checkout dev
uv pip install .
```

## Quick example

The following is a basic example for simulating an image:

```python
import jax
import jax.numpy as jnp
import cryojax.simulator as cxs

# Instantiate a cryoJAX `image_model`
image_model = cxs.make_image_model(
    # ... load atoms as gaussians mixture from tabulated electron scattering factors
    volume=cxs.load_tabulated_volume(
        "example.pdb", output_type=cxs.GaussianMixtureVolume
    ),
    # ... configure the image
    image_config=cxs.BasicImageConfig(shape=(320, 320), pixel_size=1., voltage_in_kilovolts=300),
    # ... the pose
    pose=cxs.EulerAnglePose(phi_angle=20., theta_angle=80., psi_angle=-10.),
    # ... the CTF
    transfer_theory=cxs.ContrastTransferTheory(
        ctf=cxs.AstigmaticCTF(defocus_in_angstroms=9800., astigmatism_in_angstroms=200., astigmatism_angle=10.),
        amplitude_contrast_ratio=0.1,
    ),
)
# Simulate an image
image = image_model.simulate(outputs_real_space=True)
```

## What next?

Keep reading further for an [overview](overview.md) of the library. Then, get started learning about using cryoJAX in practice with the [image simulation](examples/simulate-image.ipynb) and [JAX transformation](examples/jax-transformations.ipynb) tutorials, as well as the [API documentation](api/simulator/entry-point.md)!

The tutorials run from `docs/examples/` in a clone of the repository, and also need `matplotlib` (and `optax` for structure refinement).

## Citation

If you use cryoJAX in your work, we would appreciate it if you cite:

```bibtex
@article{obrien2026cryojax,
    author = "O'Brien, Michael J. and Silva-S{\'{a}}nchez, David and Woollard, Geoffrey and Je, Kwanghwi and Hanson, Sonya M. and Needleman, Daniel J. and Cossio, Pilar and Thiede, Erik Henning and Astore, Miro A.",
    title = "{CryoJAX: a cryo-electron microscopy image-simulation library in JAX}",
    journal = "Acta Crystallographica Section D",
    year = "2026",
    volume = "82",
    number = "3",
    pages = "",
    month = "Mar",
    doi = {10.1107/S2059798326000550},
    url = {https://doi.org/10.1107/S2059798326000550},
}
```
