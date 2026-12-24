"""
Image formation models.
"""

from abc import abstractmethod
from typing import Literal
from typing_extensions import override

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Bool, Complex, Float, PRNGKeyArray

from .._internal import leaf_asarray
from ..jax_util import NDArrayLike
from ..ndimage import (
    AbstractFilter,
    AbstractImageTransform,
    AbstractMask,
    compute_edge_value,
    crop_to_shape,
    standardize_fft,
)
from ._detector import AbstractDetector
from ._image_config import AbstractImageConfig, DoseImageConfig
from ._internal import check_anisotropy_supported
from ._pose import AbstractPose
from ._scattering_theory import AbstractScatteringTheory
from ._transfer_theory import ContrastTransferTheory
from ._volume import (
    AbstractAtomVolume,
    AbstractVolumeIntegrator,
    AbstractVolumeParametrization,
    AbstractVolumeRepresentation,
    AutoVolumeProjection,
)


RealImageArray = Float[Array, "{self.image_config.y_dim} {self.image_config.x_dim}"]
FourierImageArray = Complex[
    Array, "{self.image_config.y_dim} {self.image_config.x_dim//2+1}"
]
PaddedRealImageArray = Float[
    Array,
    "{self.image_config.padded_y_dim} {self.image_config.padded_x_dim}",
]
PaddedFourierImageArray = Complex[
    Array,
    "{self.image_config.padded_y_dim} {self.image_config.padded_x_dim//2+1}",
]

ImageArray = RealImageArray | FourierImageArray
PaddedImageArray = PaddedRealImageArray | PaddedFourierImageArray


class AbstractImageModel(eqx.Module, strict=True):
    """Base class for an image formation model.

    Call an `AbstractImageModel`'s `simulate` routine.
    """

    image_config: eqx.AbstractVar[AbstractImageConfig]
    pose: eqx.AbstractVar[AbstractPose]

    image_transform: eqx.AbstractVar[AbstractImageTransform | None]

    signal_region: eqx.AbstractVar[Bool[NDArrayLike, "_ _"] | None]
    normalizes_signal: eqx.AbstractVar[bool]
    signal_centering: eqx.AbstractVar[Literal["bg", "mean"]]
    translate_mode: eqx.AbstractVar[Literal["fft", "atom", "none"]]

    def __check_init__(self):
        if self.signal_centering not in ["bg", "mean"]:
            raise ValueError(
                "Found invalid value for "
                f"`{self.__class__.__name__}(..., signal_centering=...)`. "
                "Values 'bg' and 'mean' are "
                f"supported, but got {self.signal_centering}."
            )
        if self.translate_mode not in ["fft", "atom", "none"]:
            raise ValueError(
                "Found invalid value for "
                f"`{self.__class__.__name__}(..., translate_mode=...)`. "
                "Values 'fft', 'atom', and 'none' are "
                f"supported, but got {self.translate_mode}."
            )

    def simulate(
        self,
        rng_key: PRNGKeyArray | None = None,
        *,
        outputs_real_space: bool = True,
        mask: AbstractMask | None = None,
        filter: AbstractFilter | None = None,
    ) -> Array:
        """Render an image.

        **Arguments:**

        - `rng_key`:
            The random number generator key. If not passed, render an image
            with no stochasticity.
        - `outputs_real_space`:
            If `True`, return the image in real space.
        - `mask`:
            Optionally apply a mask to the image.
        - `filter`:
            Optionally apply a filter to the image, of shape
            `image_config.padded_shape` in the layout of `jax.numpy.fft.rfftn`.
        """
        fourier_image = self.raw_simulate(rng_key, outputs_real_space=False)

        return self.postprocess(
            fourier_image,
            outputs_real_space=outputs_real_space,
            mask=mask,
            filter=filter,
        )

    @abstractmethod
    def raw_simulate(
        self,
        rng_key: PRNGKeyArray | None = None,
        *,
        outputs_real_space: bool = True,
    ) -> Array:
        """Render an image without postprocessing."""
        raise NotImplementedError

    def postprocess(
        self,
        fourier_image: Array,
        *,
        outputs_real_space: bool = True,
        mask: AbstractMask | None = None,
        filter: AbstractFilter | None = None,
    ) -> Array:
        """Return an image postprocessed with filters, cropping, masking,
        and normalization in either real or fourier space.

        A `filter` is given at `image_config.padded_shape` (as an `rfftn`
        array) and is applied in fourier space before cropping, so that it
        precedes normalization and masking.
        """
        image_config = self.image_config
        shape, padded_shape = image_config.shape, image_config.padded_shape
        config_name = image_config.__class__.__name__
        composed_mask, composed_filter = self._compose_transform(mask, filter)
        crops_image = padded_shape != shape
        padded_rfft_shape = (padded_shape[0], padded_shape[1] // 2 + 1)
        if filter is not None and filter.get().shape != padded_rfft_shape:
            raise ValueError(
                f"Found that the `filter` was shape {filter.get().shape}, but "
                f"expected it to be shape {padded_rfft_shape}. You may have "
                f"passed a filter according to the `{config_name}.shape`, when "
                f"the `{config_name}.padded_shape` was expected."
            )
        # ... masking, bg-centering, and normalizing over a `signal_region` all
        # read real-space pixels. Without them, every remaining step can be done
        # in fourier space.
        can_finish_in_fourier = composed_mask is None and (
            not self.normalizes_signal
            or (self.signal_centering == "mean" and self.signal_region is None)
        )
        # ... apply the filter in fourier space, before any crop
        if composed_filter is not None:
            fourier_image = composed_filter(fourier_image)
        # ... fast path: with no crop the image is already in fourier space at
        # `shape`, so avoid moving back and forth between real and fourier
        # space. Any normalization that remains is a plain zero-mean,
        # unit-standard-deviation rescaling, which `standardize_fft` reproduces
        # exactly in fourier space.
        if not crops_image and can_finish_in_fourier:
            if self.normalizes_signal:
                fourier_image = standardize_fft(fourier_image, real_shape=shape)
            return (
                jnp.fft.irfftn(fourier_image, s=shape)
                if outputs_real_space
                else fourier_image
            )
        # ... otherwise go to real space, both to crop and to make the padded
        # image available for background estimation
        padded_image = jnp.fft.irfftn(fourier_image, s=padded_shape)
        image = crop_to_shape(padded_image, shape) if crops_image else padded_image
        if self.normalizes_signal:
            if self.signal_centering == "mean":
                image = self._mean_subtract_normalize(image)
            elif self.signal_centering == "bg":
                # ... the filter is applied before the `irfftn` above, so the
                # padded image carries it and its background correctly describes
                # the filtered image
                image = self._bg_subtract_normalize(image, padded_image)
        if composed_mask is not None:
            image = composed_mask(image)
        return image if outputs_real_space else jnp.fft.rfftn(image)

    def _phase_shift_translate(self, fourier_image: Array) -> Array:
        # The magnification maps a specimen translation `t` to `D t`
        image_config = self.image_config
        return self.pose.translate_fft(
            fourier_image,
            image_config.padded_shape,
            image_config.pixel_size,
            image_config.anisotropy_matrix if image_config.is_anisotropic else None,
        )

    def _atom_translate(self, volrep: AbstractVolumeRepresentation) -> AbstractAtomVolume:
        if isinstance(volrep, AbstractAtomVolume):
            return volrep.translate_to_pose(self.pose)
        else:
            raise ValueError(
                "Tried to apply translation in `translate_mode = 'atom'`, but "
                "found a volume representation that was not an `AbstractAtomVolume`."
                f"Got a `{volrep.__class__.__name__}` class."
            )

    def _compose_transform(
        self, mask: AbstractMask | None, filter: AbstractFilter | None
    ) -> tuple[AbstractImageTransform | None, AbstractImageTransform | None]:
        if self.image_transform is None:
            return mask, filter
        else:
            if self.image_transform.is_real_space:
                if mask is None:
                    return self.image_transform, filter
                else:
                    return mask * self.image_transform, filter
            else:
                if filter is None:
                    return mask, self.image_transform
                else:
                    return mask, filter * self.image_transform

    def _mean_subtract_normalize(self, image: Array) -> Array:
        signal_region = (
            None if self.signal_region is None else jnp.asarray(self.signal_region)
        )
        mean, std = (
            jnp.mean(image, where=signal_region),
            jnp.std(image, where=signal_region),
        )
        image = (image - mean) / std

        return image

    def _bg_subtract_normalize(self, image: Array, background_image: Array) -> Array:
        """Subtract the background, then scale to unit root-mean-square about it
        within `signal_region`, so the signal's contrast against the background sets
        the scale. A `std` would measure spread about the region's own mean and
        discard that contrast."""
        signal_region = (
            None if self.signal_region is None else jnp.asarray(self.signal_region)
        )
        background_level = compute_edge_value(background_image)
        contrast = image - background_level
        contrast_rms = jnp.sqrt(jnp.mean(contrast**2, where=signal_region))
        return contrast / contrast_rms


class LinearImageModel(AbstractImageModel, strict=True):
    """A simple image model in linear image formation theory."""

    volume: AbstractVolumeParametrization
    pose: AbstractPose
    volume_integrator: AbstractVolumeIntegrator
    transfer_theory: ContrastTransferTheory
    image_config: AbstractImageConfig

    image_transform: AbstractImageTransform | None
    normalizes_signal: bool
    signal_region: Bool[NDArrayLike, "_ _"] | None
    signal_centering: Literal["bg", "mean"]
    translate_mode: Literal["fft", "atom", "none"]

    def __init__(
        self,
        volume: AbstractVolumeParametrization,
        pose: AbstractPose,
        image_config: AbstractImageConfig,
        transfer_theory: ContrastTransferTheory,
        volume_integrator: AbstractVolumeIntegrator = AutoVolumeProjection(),
        *,
        image_transform: AbstractImageTransform | None = None,
        normalizes_signal: bool = False,
        signal_region: Bool[NDArrayLike, "_ _"] | None = None,
        signal_centering: Literal["bg", "mean"] = "mean",
        translate_mode: Literal["fft", "atom", "none"] = "fft",
    ):
        """**Arguments:**

        - `volume`:
            The parametrization of an imaging volume.
        - `pose`:
            The pose of the volume.
        - `image_config`:
            The configuration of the instrument, such as for the pixel size
            and the wavelength.
        - `volume_integrator`: The method for integrating the volume onto the plane.
        - `transfer_theory`: The contrast transfer theory.
        - `image_transform`:
            A [`cryojax.ndimage.AbstractImageTransform`][] applied to the
            image after simulation.
        - `normalizes_signal`:
            Whether or not to normalize the output of `image_model.simulate()`.
            If `True`, see `signal_centering` for options.
        - `signal_region`:
            A boolean array that is 1 where there is signal,
            and 0 otherwise used to normalize the image.
            Must have shape equal to `AbstractImageConfig.shape`.
        - `signal_centering`:
            How to calculate the offset for normalization when
            `normalizes_signal = True`. Options are
            - 'mean':
                Normalize the image to be mean 0
                within `signal_region`.
            - 'bg':
                Subtract the median value at the image edges, then scale to
                unit root-mean-square about that background within `signal_region`.
                This makes the image fade to a background with values
                equal to zero. Requires that `image_config.padded_shape`
                is large enough so that the signal sufficiently decays.
            Ignored if `normalizes_signal = False`.
        - `translate_mode`:
            How to apply in-plane translation to the volume. Options are
            - 'fft':
                Apply phase shifts in the Fourier domain.
            - 'atom':
                Apply translation to atom positions before
                projection. For this method, the
                [`cryojax.simulator.AbstractVolumeParametrization`][]
                must be or return an [`cryojax.simulator.AbstractAtomVolume`][].
            - 'none':
                Do not apply the translation.
        """
        # Simulator components
        self.volume = volume
        self.pose = pose
        self.image_config = image_config
        self.volume_integrator = volume_integrator
        self.transfer_theory = transfer_theory
        # Options
        self.image_transform = image_transform
        self.translate_mode = translate_mode
        self.normalizes_signal = normalizes_signal
        self.signal_centering = signal_centering
        if signal_region is None:
            self.signal_region = None
        else:
            self.signal_region = leaf_asarray(signal_region, dtype=bool)

    @override
    def raw_simulate(
        self,
        rng_key: PRNGKeyArray | None = None,
        *,
        outputs_real_space: bool = True,
    ) -> PaddedFourierImageArray:
        # Get the representation of the volume
        if rng_key is None:
            volume_representation = self.volume.to_representation()
        else:
            this_key, rng_key = jr.split(rng_key)
            volume_representation = self.volume.to_representation(rng_key=this_key)
        # Rotate it to the lab frame
        volume_representation = volume_representation.rotate_to_pose(self.pose)
        # Translate if using atom translations
        if self.translate_mode == "atom":
            volume_representation = self._atom_translate(volume_representation)
        # Compute the projection image
        check_anisotropy_supported(self.volume_integrator, self.image_config)
        fourier_image = self.volume_integrator.integrate(
            volume_representation, self.image_config, outputs_real_space=False
        )
        # Compute the image
        fourier_image = self.transfer_theory.propagate_object(  # noqa: E501
            fourier_image,
            self.image_config,
            is_ewald_sphere=self.volume_integrator.outputs_ewald_sphere,
        )
        # Now for the in-plane translation if using phase shifts
        if self.translate_mode == "fft":
            fourier_image = self._phase_shift_translate(fourier_image)

        return (
            jnp.fft.irfftn(fourier_image, s=self.image_config.padded_shape)
            if outputs_real_space
            else fourier_image
        )


class ProjectionImageModel(AbstractImageModel, strict=True):
    """A simple image model for computing a projection. Does not support
    integrators that output an Ewald sphere.
    """

    volume: AbstractVolumeParametrization
    pose: AbstractPose
    volume_integrator: AbstractVolumeIntegrator
    image_config: AbstractImageConfig

    image_transform: AbstractImageTransform | None
    normalizes_signal: bool
    signal_region: Bool[NDArrayLike, "_ _"] | None
    signal_centering: Literal["bg", "mean"]
    translate_mode: Literal["fft", "atom", "none"]

    def __init__(
        self,
        volume: AbstractVolumeParametrization,
        pose: AbstractPose,
        image_config: AbstractImageConfig,
        volume_integrator: AbstractVolumeIntegrator = AutoVolumeProjection(),
        *,
        image_transform: AbstractImageTransform | None = None,
        normalizes_signal: bool = False,
        signal_region: Bool[NDArrayLike, "_ _"] | None = None,
        signal_centering: Literal["bg", "mean"] = "mean",
        translate_mode: Literal["fft", "atom", "none"] = "fft",
    ):
        """**Arguments:**

        - `volume`:
            The parametrization of the imaging volume
        - `pose`:
            The pose of the volume.
        - `image_config`:
            The configuration of the instrument, such as for the pixel size
            and the wavelength.
        - `volume_integrator`: The method for integrating the volume onto the plane.
        - `image_transform`:
            A [`cryojax.ndimage.AbstractImageTransform`][] applied to the
            image after simulation.
        - `normalizes_signal`:
            Whether or not to normalize the output of `image_model.simulate()`.
            If `True`, see `signal_centering` for options.
        - `signal_region`:
            A boolean array that is 1 where there is signal,
            and 0 otherwise used to normalize the image.
            Must have shape equal to `AbstractImageConfig.shape`.
        - `signal_centering`:
            How to calculate the offset for normalization when
            `normalizes_signal = True`. Options are
            - 'mean':
                Normalize the image to be mean 0
                within `signal_region`.
            - 'bg':
                Subtract the median value at the image edges, then scale to
                unit root-mean-square about that background within `signal_region`.
                This makes the image fade to a background with values
                equal to zero. Requires that `image_config.padded_shape`
                is large enough so that the signal sufficiently decays.
            Ignored if `normalizes_signal = False`.
        - `translate_mode`:
            How to apply in-plane translation to the volume. Options are
            - 'fft':
                Apply phase shifts in the Fourier domain.
            - 'atom':
                Apply translation to atom positions before
                projection. For this method, the
                [`cryojax.simulator.AbstractVolumeParametrization`][]
                must be or return an [`cryojax.simulator.AbstractAtomVolume`][].
            - 'none':
                Do not apply the translation.
        """
        if volume_integrator.outputs_ewald_sphere:
            raise ValueError(
                "`ProjectionImageModel` does not support volume integrators with "
                "`outputs_ewald_sphere = True`, whose output is a complex field. Got "
                f"`volume_integrator = {type(volume_integrator).__name__}(...)`."
            )
        # Simulator components
        self.volume = volume
        self.pose = pose
        self.image_config = image_config
        self.volume_integrator = volume_integrator
        # Options
        self.image_transform = image_transform
        self.translate_mode = translate_mode
        self.normalizes_signal = normalizes_signal
        self.signal_centering = signal_centering
        if signal_region is None:
            self.signal_region = None
        else:
            self.signal_region = leaf_asarray(signal_region, dtype=bool)

    @override
    def raw_simulate(
        self,
        rng_key: PRNGKeyArray | None = None,
        *,
        outputs_real_space: bool = True,
    ) -> ImageArray | PaddedImageArray:
        # Get the representation of the volume
        if rng_key is None:
            volume_representation = self.volume.to_representation()
        else:
            this_key, rng_key = jr.split(rng_key)
            volume_representation = self.volume.to_representation(rng_key=this_key)
        # Rotate it to the lab frame
        volume_representation = volume_representation.rotate_to_pose(self.pose)
        # Translate if using atom translations
        if self.translate_mode == "atom":
            volume_representation = self._atom_translate(volume_representation)
        # Compute the projection image
        check_anisotropy_supported(self.volume_integrator, self.image_config)
        fourier_image = self.volume_integrator.integrate(
            volume_representation, self.image_config, outputs_real_space=False
        )
        # Now for the in-plane translation
        if self.translate_mode == "fft":
            fourier_image = self._phase_shift_translate(fourier_image)

        return (
            jnp.fft.irfftn(fourier_image, s=self.image_config.padded_shape)
            if outputs_real_space
            else fourier_image
        )


class AbstractPhysicalImageModel(AbstractImageModel, strict=True):
    """An image formation model that simulates physical
    quantities. This uses the `AbstractScatteringTheory` class.
    """

    scattering_theory: eqx.AbstractVar[AbstractScatteringTheory]


class ContrastImageModel(AbstractPhysicalImageModel, strict=True):
    """An image formation model that returns the image contrast."""

    volume: AbstractVolumeParametrization
    pose: AbstractPose
    image_config: AbstractImageConfig
    scattering_theory: AbstractScatteringTheory

    image_transform: AbstractImageTransform | None
    normalizes_signal: bool
    signal_region: Bool[NDArrayLike, "_ _"] | None
    signal_centering: Literal["bg", "mean"]
    translate_mode: Literal["fft", "atom", "none"]

    def __init__(
        self,
        volume: AbstractVolumeParametrization,
        pose: AbstractPose,
        image_config: AbstractImageConfig,
        scattering_theory: AbstractScatteringTheory,
        *,
        image_transform: AbstractImageTransform | None = None,
        normalizes_signal: bool = False,
        signal_region: Bool[NDArrayLike, "_ _"] | None = None,
        signal_centering: Literal["bg", "mean"] = "mean",
        translate_mode: Literal["fft", "atom", "none"] = "fft",
    ):
        """**Arguments:**

        - `volume`:
            The parametrization of the imaging volume.
        - `pose`:
            The pose of the volume.
        - `image_config`:
            The configuration of the instrument, such as for the pixel size
            and the wavelength.
        - `scattering_theory`:
            The scattering theory.
        - `image_transform`:
            A [`cryojax.ndimage.AbstractImageTransform`][] applied to the
            image after simulation.
        - `normalizes_signal`:
            Whether or not to normalize the output of `image_model.simulate()`.
            If `True`, see `signal_centering` for options.
        - `signal_region`:
            A boolean array that is 1 where there is signal,
            and 0 otherwise used to normalize the image.
            Must have shape equal to `AbstractImageConfig.shape`.
        - `signal_centering`:
            How to calculate the offset for normalization when
            `normalizes_signal = True`. Options are
            - 'mean':
                Normalize the image to be mean 0
                within `signal_region`.
            - 'bg':
                Subtract the median value at the image edges, then scale to
                unit root-mean-square about that background within `signal_region`.
                This makes the image fade to a background with values
                equal to zero. Requires that `image_config.padded_shape`
                is large enough so that the signal sufficiently decays.
            Ignored if `normalizes_signal = False`.
        - `translate_mode`:
            How to apply in-plane translation to the volume. Options are
            - 'fft':
                Apply phase shifts in the Fourier domain.
            - 'atom':
                Apply translation to atom positions before
                projection. For this method, the
                [`cryojax.simulator.AbstractVolumeParametrization`][]
                must be or return an [`cryojax.simulator.AbstractAtomVolume`][].
            - 'none':
                Do not apply the translation.
        """
        self.volume = volume
        self.pose = pose
        self.image_config = image_config
        self.scattering_theory = scattering_theory
        self.image_transform = image_transform
        self.translate_mode = translate_mode
        self.normalizes_signal = normalizes_signal
        self.signal_centering = signal_centering
        if signal_region is None:
            self.signal_region = None
        else:
            self.signal_region = leaf_asarray(signal_region, dtype=bool)

    @override
    def raw_simulate(
        self,
        rng_key: PRNGKeyArray | None = None,
        *,
        outputs_real_space: bool = True,
    ) -> PaddedFourierImageArray:
        # Get the volume representation. Its data should be a scattering potential
        # to simulate in physical units
        if rng_key is None:
            volume_representation = self.volume.to_representation()
        else:
            this_key, rng_key = jr.split(rng_key)
            volume_representation = self.volume.to_representation(rng_key=this_key)
        # Rotate it to the lab frame
        volume_representation = volume_representation.rotate_to_pose(self.pose)
        # Translate if using atom translations
        if self.translate_mode == "atom":
            volume_representation = self._atom_translate(volume_representation)
        # Compute the contrast
        contrast_spectrum = self.scattering_theory.compute_contrast_spectrum(
            volume_representation,
            self.image_config,
            rng_key,
        )
        # Apply the translation
        if self.translate_mode == "fft":
            contrast_spectrum = self._phase_shift_translate(contrast_spectrum)

        return (
            jnp.fft.irfftn(contrast_spectrum, s=self.image_config.padded_shape)
            if outputs_real_space
            else contrast_spectrum
        )


class IntensityImageModel(AbstractPhysicalImageModel, strict=True):
    """An image formation model that returns an intensity distribution---or in other
    words a squared wavefunction.
    """

    volume: AbstractVolumeParametrization
    pose: AbstractPose
    image_config: AbstractImageConfig
    scattering_theory: AbstractScatteringTheory

    image_transform: AbstractImageTransform | None
    normalizes_signal: bool
    signal_region: Bool[NDArrayLike, "_ _"] | None
    signal_centering: Literal["bg", "mean"]
    translate_mode: Literal["fft", "atom", "none"]

    def __init__(
        self,
        volume: AbstractVolumeParametrization,
        pose: AbstractPose,
        image_config: AbstractImageConfig,
        scattering_theory: AbstractScatteringTheory,
        *,
        image_transform: AbstractImageTransform | None = None,
        normalizes_signal: bool = False,
        signal_region: Bool[NDArrayLike, "_ _"] | None = None,
        signal_centering: Literal["bg", "mean"] = "mean",
        translate_mode: Literal["fft", "atom", "none"] = "fft",
    ):
        """**Arguments:**

        - `volume`:
            The parametrization of the imaging volume.
        - `pose`:
            The pose of the volume.
        - `image_config`:
            The configuration of the instrument, such as for the pixel size
            and the wavelength.
        - `scattering_theory`:
            The scattering theory.
        - `image_transform`:
            A [`cryojax.ndimage.AbstractImageTransform`][] applied to the
            image after simulation.
        - `normalizes_signal`:
            Whether or not to normalize the output of `image_model.simulate()`.
            If `True`, see `signal_centering` for options.
        - `signal_region`:
            A boolean array that is 1 where there is signal,
            and 0 otherwise used to normalize the image.
            Must have shape equal to `AbstractImageConfig.shape`.
        - `signal_centering`:
            How to calculate the offset for normalization when
            `normalizes_signal = True`. Options are
            - 'mean':
                Normalize the image to be mean 0
                within `signal_region`.
            - 'bg':
                Subtract the median value at the image edges, then scale to
                unit root-mean-square about that background within `signal_region`.
                This makes the image fade to a background with values
                equal to zero. Requires that `image_config.padded_shape`
                is large enough so that the signal sufficiently decays.
            Ignored if `normalizes_signal = False`.
        - `translate_mode`:
            How to apply in-plane translation to the volume. Options are
            - 'fft':
                Apply phase shifts in the Fourier domain.
            - 'atom':
                Apply translation to atom positions before
                projection. For this method, the
                [`cryojax.simulator.AbstractVolumeParametrization`][]
                must be or return an [`cryojax.simulator.AbstractAtomVolume`][].
            - 'none':
                Do not apply the translation.
        """
        self.volume = volume
        self.pose = pose
        self.image_config = image_config
        self.scattering_theory = scattering_theory
        self.image_transform = image_transform
        self.translate_mode = translate_mode
        self.normalizes_signal = normalizes_signal
        self.signal_centering = signal_centering
        if signal_region is None:
            self.signal_region = None
        else:
            self.signal_region = leaf_asarray(signal_region, dtype=bool)

    @override
    def raw_simulate(
        self,
        rng_key: PRNGKeyArray | None = None,
        *,
        outputs_real_space: bool = True,
    ) -> PaddedFourierImageArray:
        # Get the volume representation. Its data should be a scattering potential
        # to simulate in physical units
        if rng_key is None:
            volume_representation = self.volume.to_representation()
        else:
            this_key, rng_key = jr.split(rng_key)
            volume_representation = self.volume.to_representation(rng_key=this_key)
        # Rotate it to the lab frame
        volume_representation = volume_representation.rotate_to_pose(self.pose)
        # Translate if using atom translations
        if self.translate_mode == "atom":
            volume_representation = self._atom_translate(volume_representation)
        # Compute the intensity spectrum
        intensity_spectrum = self.scattering_theory.compute_intensity_spectrum(
            volume_representation,
            self.image_config,
            rng_key,
        )
        if self.translate_mode == "fft":
            intensity_spectrum = self._phase_shift_translate(intensity_spectrum)

        return (
            jnp.fft.irfftn(intensity_spectrum, s=self.image_config.padded_shape)
            if outputs_real_space
            else intensity_spectrum
        )


class ElectronCountsImageModel(AbstractPhysicalImageModel, strict=True):
    """An image formation model that returns electron counts, given a
    model for the detector.
    """

    volume: AbstractVolumeParametrization
    pose: AbstractPose
    image_config: DoseImageConfig
    scattering_theory: AbstractScatteringTheory
    detector: AbstractDetector

    image_transform: AbstractImageTransform | None
    normalizes_signal: bool
    signal_region: Bool[NDArrayLike, "_ _"] | None
    signal_centering: Literal["bg", "mean"]
    translate_mode: Literal["fft", "atom", "none"]

    def __init__(
        self,
        volume: AbstractVolumeParametrization,
        pose: AbstractPose,
        image_config: DoseImageConfig,
        scattering_theory: AbstractScatteringTheory,
        detector: AbstractDetector,
        *,
        image_transform: AbstractImageTransform | None = None,
        normalizes_signal: bool = False,
        signal_region: Bool[NDArrayLike, "_ _"] | None = None,
        signal_centering: Literal["bg", "mean"] = "mean",
        translate_mode: Literal["fft", "atom", "none"] = "fft",
    ):
        """**Arguments:**

        - `volume`:
            The parametrization of the imaging volume.
        - `pose`:
            The pose of the volume.
        - `image_config`:
            The configuration of the instrument, such as for the pixel size
            and the wavelength.
        - `scattering_theory`:
            The scattering theory.
        - `detector`:
            The detector, which samples electron counts.
        - `image_transform`:
            A [`cryojax.ndimage.AbstractImageTransform`][] applied to the
            image after simulation.
        - `normalizes_signal`:
            Whether or not to normalize the output of `image_model.simulate()`.
            If `True`, see `signal_centering` for options.
        - `signal_region`:
            A boolean array that is 1 where there is signal,
            and 0 otherwise used to normalize the image.
            Must have shape equal to `AbstractImageConfig.shape`.
        - `signal_centering`:
            How to calculate the offset for normalization when
            `normalizes_signal = True`. Options are
            - 'mean':
                Normalize the image to be mean 0
                within `signal_region`.
            - 'bg':
                Subtract the median value at the image edges, then scale to
                unit root-mean-square about that background within `signal_region`.
                This makes the image fade to a background with values
                equal to zero. Requires that `image_config.padded_shape`
                is large enough so that the signal sufficiently decays.
            Ignored if `normalizes_signal = False`.
        - `translate_mode`:
            How to apply in-plane translation to the volume. Options are
            - 'fft':
                Apply phase shifts in the Fourier domain.
            - 'atom':
                Apply translation to atom positions before
                projection. For this method, the
                [`cryojax.simulator.AbstractVolumeParametrization`][]
                must be or return an [`cryojax.simulator.AbstractAtomVolume`][].
            - 'none':
                Do not apply the translation.
        """
        self.volume = volume
        self.pose = pose
        self.image_config = image_config
        self.scattering_theory = scattering_theory
        self.detector = detector
        self.image_transform = image_transform
        self.translate_mode = translate_mode
        self.normalizes_signal = normalizes_signal
        self.signal_centering = signal_centering
        if signal_region is None:
            self.signal_region = None
        else:
            self.signal_region = leaf_asarray(signal_region, dtype=bool)

    @override
    def raw_simulate(
        self,
        rng_key: PRNGKeyArray | None = None,
        *,
        outputs_real_space: bool = True,
    ) -> PaddedFourierImageArray:
        if rng_key is None:
            # Get the volume representation. Its data should be a scattering potential
            # to simulate in physical units
            volume_representation = self.volume.to_representation()
            # Rotate it to the lab frame
            volume_representation = volume_representation.rotate_to_pose(self.pose)
            # Translate if using atom translations
            if self.translate_mode == "atom":
                volume_representation = self._atom_translate(volume_representation)
            # Compute the intensity
            fourier_intensity = self.scattering_theory.compute_intensity_spectrum(
                volume_representation,
                self.image_config,
            )
            if self.translate_mode == "fft":
                fourier_intensity = self._phase_shift_translate(fourier_intensity)
            # ... now measure the expected electron events at the detector and return
            return self.detector.compute_expected_counts(
                fourier_intensity,
                self.image_config,
                outputs_real_space=outputs_real_space,
            )
        else:
            keys = jr.split(rng_key, 3)
            # Get the volume representation. Its data should be a scattering potential
            # to simulate in physical units
            volume_representation = self.volume.to_representation(keys[0])
            # Rotate it to the lab frame
            volume_representation = volume_representation.rotate_to_pose(self.pose)
            # Translate if using atom translations
            if self.translate_mode == "atom":
                volume_representation = self._atom_translate(volume_representation)
            # Compute the squared wavefunction
            fourier_intensity = self.scattering_theory.compute_intensity_spectrum(
                volume_representation,
                self.image_config,
                keys[1],
            )
            if self.translate_mode == "fft":
                fourier_intensity = self._phase_shift_translate(fourier_intensity)
            # ... now measure the detector readout
            return self.detector.sample_counts(
                keys[2],
                fourier_intensity,
                self.image_config,
                outputs_real_space=outputs_real_space,
            )
