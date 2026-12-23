# Contrast transfer functions

A CTF returns its array on an image configuration's frequency grid:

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

A transfer theory applies a CTF to a projection, returning the contrast at the detector plane:

```python
projection_image_in_fourier_domain = ...
ctf = cxs.AstigmaticCTF(...)
transfer_theory = cxs.ContrastTransferTheory(ctf)
contrast_in_fourier_domain = transfer_theory.propagate_object(
    projection_image_in_fourier_domain, image_config
)
```

Much of the code and theory are adapted from the Grigorieff Lab's CTFFIND4.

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
