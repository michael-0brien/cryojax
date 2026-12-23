# Modeling cryo-EM volumes

Volume representations, the interface for defining new ones, and functions that render them to voxels.

## Core base classes

???+ abstract "`cryojax.simulator.AbstractVolumeParametrization`"
    ::: cryojax.simulator.AbstractVolumeParametrization


???+ abstract "`cryojax.simulator.AbstractVolumeRepresentation`"
    ::: cryojax.simulator.AbstractVolumeRepresentation

## Volume representations

### Atom-based volumes

??? abstract "`cryojax.simulator.AbstractAtomVolume`"
    ::: cryojax.simulator.AbstractAtomVolume

::: cryojax.simulator.GaussianMixtureVolume

---

::: cryojax.simulator.GaussianFourierVolume

### Voxel-based volumes

#### Fourier-space

???+ abstract "`cryojax.simulator.AbstractVoxelVolume`"
    ::: cryojax.simulator.AbstractVoxelVolume

::: cryojax.simulator.FourierVoxelGridVolume


#### Real-space

!!! info "Real-space projections"
    The [`cryojax.simulator.RealVoxelGridVolume`][] does not have an associated
    method in cryoJAX for computing projections and therefore
    cannot be used with [`cryojax.simulator.make_image_model`][].

::: cryojax.simulator.RealVoxelGridVolume

## Volume rendering

???+ abstract "`cryojax.simulator.AbstractVolumeRenderFn`"
    ::: cryojax.simulator.AbstractVolumeRenderFn

---

::: cryojax.simulator.AutoVolumeRenderFn

---

::: cryojax.simulator.GaussianMixtureRenderFn

---

::: cryojax.simulator.GaussianFourierRenderFn
