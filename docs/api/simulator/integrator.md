# Volume projection and integration onto the plane

`cryojax` provides different methods for integrating [volumes](./volume.md#volume-representations) onto a plane to generate an image.

???+ abstract "`cryojax.simulator.AbstractVolumeIntegrator`"
    ::: cryojax.simulator.AbstractVolumeIntegrator


::: cryojax.simulator.AutoVolumeProjection

## Integration methods for voxel-based structures

::: cryojax.simulator.FourierSliceExtraction

---

::: cryojax.simulator.EwaldSphereExtraction

## Integration methods for atom-based based structures

::: cryojax.simulator.GaussianMixtureProjection

---

::: cryojax.simulator.GaussianFourierProjection
    options:
        extra:
            developer: [sampling_mode]
