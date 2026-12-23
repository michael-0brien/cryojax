# Configuring an image

An image configuration stores the image shape, pixel size, voltage and, optionally, an anisotropic magnification.

??? abstract "`cryojax.simulator.AbstractImageConfig`"
    ::: cryojax.simulator.AbstractImageConfig

---

::: cryojax.simulator.BasicImageConfig
    options:
        extra:
            developer: [precomputed_grids]

---

::: cryojax.simulator.DoseImageConfig
    options:
        extra:
            developer: [precomputed_grids]
