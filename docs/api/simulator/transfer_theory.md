# Contrast transfer functions

Applying a contrast transfer function (CTF) to an image in `cryojax` is layered into two classes. The most important class is the `AstigmaticCTF`, which is a function that takes in an image configuration and returns a JAX array of the CTF on its frequency grid.

```python
import cryojax.simulator as cxs

image_config = cxs.BasicImageConfig((100, 100), 1.1, voltage_in_kilovolts=300.0)
ctf = cxs.AstigmaticCTF(
    defocus_in_angstroms=10000.0,
    astigmatism_in_angstroms=100.0,
    astigmatism_angle=30.0,
    spherical_aberration_in_mm=2.7,
)
ctf_array = ctf(image_config, amplitude_contrast_ratio=0.07)
```

Further, the `ContrastTransferTheory` is a class that takes in a projection image in a plane below the object and returns the contrast in the plane of the detector.

```python
projection_image_in_fourier_domain = ...
ctf = cxs.AstigmaticCTF(...)
transfer_theory = cxs.ContrastTransferTheory(ctf)
contrast_in_fourier_domain = transfer_theory.propagate_object(
    projection_image_in_fourier_domain, image_config
)
```

This documentation describes the elements of transfer theory in `cryojax`. More features are included than described above, such as the ability to include a user-specified envelope function to the `ContrastTransferTheory`. Much of the code and theory have been adapted from the Grigorieff Lab's CTFFIND4 program.

*References*

- Rohou, Alexis, and Nikolaus Grigorieff. "CTFFIND4: Fast and accurate defocus estimation from electron micrographs." Journal of structural biology 192.2 (2015): 216-221.

## Transfer Functions

???+ abstract "`cryojax.simulator.AbstractCTF`"
    ::: cryojax.simulator.AbstractCTF

::: cryojax.simulator.AstigmaticCTF

---

::: cryojax.simulator.AberratedCTF

---

::: cryojax.simulator.ZernikeCTF

## Transfer Theories

??? abstract "`cryojax.simulator.AbstractTransferTheory`"
    ::: cryojax.simulator.AbstractTransferTheory

::: cryojax.simulator.ContrastTransferTheory

---

::: cryojax.simulator.WaveTransferTheory
