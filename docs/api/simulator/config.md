# Configuring an image

The `AbstractImageConfig` is an object at the core of simulating images in `cryojax`. It stores a configuration for the simulated image and the electron microscope, such as the shape of the desired image and the wavelength of the incident electron beam.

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
