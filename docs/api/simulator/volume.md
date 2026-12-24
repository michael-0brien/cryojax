# Modeling cryo-EM volumes

There are many different volume representations of biological structures for cryo-EM, including atomic models, voxel maps, and neural network representations. Further, there are many ways to generate these volumes, such as from protein generative modeling and molecular dynamics. The optimal implementation to use depends on the user's needs. Therefore, cryoJAX supports a variety of these representations as well as a modeling interface for usage downstream. This page discusses how to use this interface and documents the volumes included in the library.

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

!!! info "Fourier-space conventions"
    The `values` and `frequency_slice` arguments to
    `FourierVoxelGridVolume.__init__` should be loaded with the zero frequency
    component in the center of the box along its two full axes (the last axis is
    the `rfft` half-space).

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
