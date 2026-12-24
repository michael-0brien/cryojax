# Filters, masks, and transformations

`cryojax.ndimage` implements routines for image and volume arrays, such as coordinate creation, downsampling, filters, and masks. This is a key submodule for supporting `cryojax.simulator`.

Transformations are applied to an image, in real or Fourier space.

??? abstract "`cryojax.ndimage.AbstractImageTransform`"
    ::: cryojax.ndimage.AbstractImageTransform

## Filters

??? abstract "`cryojax.ndimage.AbstractFilter`"
    ::: cryojax.ndimage.AbstractFilter

::: cryojax.ndimage.LowpassFilter

---

::: cryojax.ndimage.HighpassFilter

---

::: cryojax.ndimage.WhiteningFilter

---

::: cryojax.ndimage.CustomFilter

## Masks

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

## Other transformations

::: cryojax.ndimage.PhaseShiftFFT

---

::: cryojax.ndimage.RotateFFT

---

::: cryojax.ndimage.ScaleImage

## Functions for custom filters and noise models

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
