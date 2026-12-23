# Image and volume manipulation

`cryojax.ndimage` implements routines for image and volume arrays, such coordinate creation, downsampling, filters, and masks. This is a key submodule for supporting `cryojax.simulator`.

## Coordinate systems

This documentation is a collection of functions used to work with coordinate systems in `cryojax`'s conventions. The most important functions are `make_coordinate_grid` and `make_frequency_grid`.

### Creating coordinate systems

::: cryojax.ndimage.make_coordinate_grid

---

::: cryojax.ndimage.make_frequency_grid

---

::: cryojax.ndimage.make_radial_coordinate_grid

---

::: cryojax.ndimage.make_radial_frequency_grid

---

::: cryojax.ndimage.make_frequency_slice

---

::: cryojax.ndimage.make_1d_coordinate_grid

---

::: cryojax.ndimage.make_1d_frequency_grid


## Image transforms (e.g. filters and masks)

??? abstract "`cryojax.ndimage.AbstractImageTransform`"
    ::: cryojax.ndimage.AbstractImageTransform


### Filters

??? abstract "`cryojax.ndimage.AbstractFilter`"
    ::: cryojax.ndimage.AbstractFilter


::: cryojax.ndimage.LowpassFilter

---

::: cryojax.ndimage.HighpassFilter

---

::: cryojax.ndimage.WhiteningFilter

---

::: cryojax.ndimage.CustomFilter

**Other Fourier space operations:**

::: cryojax.ndimage.PhaseShiftFFT

::: cryojax.ndimage.RotateFFT

### Masks

??? abstract "`cryojax.ndimage.AbstractMask`"
    ::: cryojax.ndimage.AbstractMask

::: cryojax.ndimage.CircularCosineMask

---

::: cryojax.ndimage.SphericalCosineMask

---

::: cryojax.ndimage.SquareCosineMask

---

::: cryojax.ndimage.Rectangular2DCosineMask

---

::: cryojax.ndimage.Rectangular3DCosineMask

---

::: cryojax.ndimage.Cylindrical2DCosineMask

---

::: cryojax.ndimage.CustomMask


**Other real-space operations**

::: cryojax.ndimage.ScaleImage

## Operators

### Fourier-space

???+ abstract "`cryojax.ndimage.AbstractFourierOperator`"
    ::: cryojax.ndimage.AbstractFourierOperator


::: cryojax.ndimage.FourierGaussian

---

::: cryojax.ndimage.PeakedFourierGaussian

---

::: cryojax.ndimage.FourierConstant

---

::: cryojax.ndimage.FourierSinc

---

::: cryojax.ndimage.FourierPhaseShifts

---

::: cryojax.ndimage.CustomFourierOperator


### Real-space

???+ abstract "`cryojax.ndimage.AbstractRealOperator`"
    ::: cryojax.ndimage.AbstractRealOperator

::: cryojax.ndimage.RealGaussian

---

::: cryojax.ndimage.RealConstant

---


## Downsampling

::: cryojax.ndimage.block_reduce_downsample

::: cryojax.ndimage.fourier_crop_downsample

::: cryojax.ndimage.fourier_crop_to_shape

::: cryojax.ndimage.rescale_pixel_size

## Cropping and padding

::: cryojax.ndimage.crop_to_shape

::: cryojax.ndimage.pad_to_shape

::: cryojax.ndimage.resize_with_crop_or_pad

## Normalization

::: cryojax.ndimage.standardize_image

::: cryojax.ndimage.rescale_image

::: cryojax.ndimage.standardize_fft

::: cryojax.ndimage.rescale_fft

::: cryojax.ndimage.background_subtract_image

::: cryojax.ndimage.compute_edge_value

## Fourier statistics

::: cryojax.ndimage.compute_fourier_shell_correlation

::: cryojax.ndimage.compute_fourier_ring_correlation

::: cryojax.ndimage.compute_binned_powerspectrum

::: cryojax.ndimage.compute_binned_radial_average

::: cryojax.ndimage.radial_average_to_grid

## Fourier utilities

::: cryojax.ndimage.convert_fftn_to_rfftn

::: cryojax.ndimage.convert_rfftn_to_fftn

::: cryojax.ndimage.enforce_rfftn_self_conjugates

::: cryojax.ndimage.make_rfftn_multiplicity

## Interpolation

::: cryojax.ndimage.map_coordinates

::: cryojax.ndimage.map_frequencies

## Spreading

::: cryojax.ndimage.spread_gaussians_2d

::: cryojax.ndimage.spread_gaussians_3d

::: cryojax.ndimage.variance_to_nspread

## Non-uniform FFTs

::: cryojax.ndimage.dispatch_nufft1

## Fourier projection-slice extraction

::: cryojax.ndimage.prepare_sampling_fft

::: cryojax.ndimage.sample_fft_slice

::: cryojax.ndimage.ewald_sphere_from_slice
