import warnings
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Literal, Self
from typing_extensions import override

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jaxtyping import Array, Complex, Float, Int, PyTree

from ..._internal import error_if_not_positive, leaf_asarray
from ...constants import (
    EmpiricalScatteringFactorParameters,
    PengScatteringFactorParameters,
    b_factor_to_variance,
)
from ...jax_util import FloatLike, NDArrayLike, filter_bscan
from ...ndimage import (
    FourierGaussian,
    fourier_crop_to_shape,
    make_1d_coordinate_grid,
    make_coordinate_grid,
    make_frequency_grid,
    map_coordinates,
    resize_with_crop_or_pad,
    spread_gaussians_2d,
    spread_gaussians_3d,
)
from ...ndimage._internal import n_spread_per_variance
from ...ndimage._spreading import spread_gaussians_by_widths
from .._image_config import AbstractImageConfig
from .._internal import inverse_2x2
from .._pose import AbstractPose
from .base_volume import (
    AbstractAtomVolume,
    AbstractVolumeIntegrator,
    AbstractVolumeRenderFn,
    ProjectionArray,
    VoxelArray,
)
from .internal import eval_separable_impl, make_frequencies_1d


_MISSING = object()


def _leaf_broadcast_to(x, shape):
    """Broadcast an array leaf to `shape`, preserving its backend (NumPy stays
    on the host, JAX stays on-device)."""
    if isinstance(x, np.ndarray):
        return np.broadcast_to(x, shape)
    return jnp.broadcast_to(x, shape)


class GaussianMixtureVolume(AbstractAtomVolume, strict=True):
    r"""A representation of a volume as a mixture of
    gaussians, with multiple gaussians used per position.

    The convention of allowing multiple gaussians per position
    follows "Robust Parameterization of Elastic and Absorptive
    Electron Atomic Scattering Factors" by Peng et al. (1996). The
    $a$ and $b$ parameters in this work correspond to
    `amplitudes = a` and `variances = b / 8\pi^2`.

    !!! info
        Use the following to load a `GaussianMixtureVolume`
        from these tabulated electron scattering factors.

        ```python
        from cryojax.constants import PengScatteringFactorParameters
        from cryojax.io import read_atoms_from_pdb
        from cryojax.simulator import GaussianMixtureVolume

        # Load positions of atoms and atomic numbers
        atom_positions, atomic_numbers = read_atoms_from_pdb(...)
        parameters = PengScatteringFactorParameters(atomic_numbers)
        potential = GaussianMixtureVolume.from_tabulated_parameters(
            atom_positions, parameters
        )
        ```
    """

    positions: Float[NDArrayLike, "M 3"]
    amplitudes: Float[NDArrayLike, "M K"]
    variances: Float[NDArrayLike, " M K"]

    is_frame_rotation: ClassVar[bool] = False

    def __init__(
        self,
        positions: Float[NDArrayLike, "M 3"],
        amplitudes: (
            float
            | Float[NDArrayLike, ""]
            | Float[NDArrayLike, " M"]
            | Float[NDArrayLike, "M K"]
        ),
        variances: (
            float
            | Float[NDArrayLike, ""]
            | Float[NDArrayLike, " M"]
            | Float[NDArrayLike, "M K"]
        ),
    ):
        """**Arguments:**

        - `positions`:
            The coordinates of the gaussians in units of angstroms.
        - `amplitudes`:
            The amplitude for each gaussian.
            To simulate in physical units of a scattering potential,
            this should have units of angstroms.
        - `variances`:
            The variance for each gaussian. This has units of angstroms
            squared.
        """
        # Convert inputs to array leaves, preserving their backend (JAX arrays
        # stay on-device, NumPy arrays and Python scalars stay on the host).
        positions = leaf_asarray(positions, dtype=float)
        amplitudes = leaf_asarray(amplitudes, dtype=float)
        variances = leaf_asarray(variances, dtype=float)
        M = positions.shape[0]
        K = 1
        if amplitudes.ndim == 2:
            K = amplitudes.shape[-1]
        elif amplitudes.ndim == 1:
            amplitudes = amplitudes[:, None]
        elif amplitudes.ndim == 0:
            amplitudes = amplitudes[None, None]
        else:
            raise ValueError(
                "Passed `amplitudes` to `GaussianMixtureVolume` "
                f"with shape {amplitudes.shape}, but must be of "
                "shape `()`, `(M,)`, or "
                "`(M, K)`."
            )
        if variances.ndim == 2:
            K = variances.shape[-1]
        elif variances.ndim == 1:
            variances = variances[:, None]
        elif variances.ndim == 0:
            variances = variances[None, None]
        else:
            raise ValueError(
                "Passed `variances` to `GaussianMixtureVolume` "
                f"with shape {variances.shape}, but must be of "
                "shape `()`, `(M,)`, or "
                "`(M, K)`."
            )

        self.positions = positions
        self.amplitudes = _leaf_broadcast_to(amplitudes, (M, K))
        self.variances = _leaf_broadcast_to(variances, (M, K))

    def __check_init__(self):
        if not (
            self.positions.shape[0] == self.amplitudes.shape[0] == self.variances.shape[0]
        ):
            raise ValueError(
                "The number of positions in `GaussianMixtureVolume` was "
                f"{self.positions.shape[0]}, but `amplitudes` shape was "
                f"{self.amplitudes.shape} and `variances` shape was "
                f"{self.variances.shape}. The first dimension must be equal "
                "to the number of positions."
            )
        if not (self.amplitudes.shape == self.variances.shape):
            raise ValueError(
                "In `GaussianMixtureVolume`, `amplitudes` and "
                f"`variances` shape must be equal. Found shapes "
                f"{self.amplitudes.shape} and {self.variances.shape}, "
                "respectively."
            )

    @classmethod
    def from_tabulated_parameters(
        cls,
        atom_positions: Float[NDArrayLike, "n_atoms 3"],
        parameters: PengScatteringFactorParameters | EmpiricalScatteringFactorParameters,
        b_factors: FloatLike | Float[NDArrayLike, " n_atoms"] | None = None,
        *,
        occupancies: Float[NDArrayLike, " n_atoms"] | None = None,
        extra_b_factors: Any = _MISSING,
    ) -> Self:
        """Initialize a `GaussianMixtureVolume` from tabulated electron
        scattering factor parameters. This treats the scattering potential
        as a mixture of five gaussians per atom.

        **References:**

        - Peng, L-M. "Electron atomic scattering factors and scattering potentials of crystals."
            Micron 30.6 (1999): 625-648.
        - Peng, L-M., et al. "Robust parameterization of elastic and absorptive electron atomic
            scattering factors." Acta Crystallographica Section A: Foundations of Crystallography
            52.2 (1996): 257-276.
        - Shtyrov et al., PNAS (2026), doi:10.1073/pnas.2528758123.

        **Arguments:**

        - `atom_positions`:
            The coordinates of the atoms in units of angstroms.
        - `parameters`:
            The scattering factor parameters, from Peng et al. (1996) or
            Shtyrov et al. (2026).
        - `b_factors`:
            Per-atom B-factors added to `parameters.b`.
        - `occupancies`:
            Per-atom occupancies multiplying `parameters.a`.
        - `extra_b_factors`:
            Additional per-atom B-factors that are added to the values in
            `parameters.b`. Deprecated; use `b_factors`.
        """  # noqa: E501
        if extra_b_factors is not _MISSING:
            if b_factors is not None:
                raise ValueError(
                    "Passed both `b_factors` and the deprecated `extra_b_factors` "
                    "to `GaussianMixtureVolume.from_tabulated_parameters`. "
                    "Pass `b_factors` only."
                )
            warnings.warn(
                "`extra_b_factors` is deprecated and will be removed in cryoJAX "
                "0.7.0. Use `b_factors` instead.",
                FutureWarning,
                stacklevel=2,
            )
            b_factors = extra_b_factors
        amplitudes = leaf_asarray(parameters.a, dtype=float)
        if occupancies is not None:
            amplitudes = amplitudes * leaf_asarray(occupancies, dtype=float)[:, None]
        tabulated_b_factors = leaf_asarray(parameters.b, dtype=float)
        if b_factors is not None:
            b_factors = leaf_asarray(b_factors, dtype=float)
            if b_factors.ndim == 1:
                b_factors = b_factors[:, None]
            # Out of place: `leaf_asarray` may hand back the caller's own numpy table.
            tabulated_b_factors = tabulated_b_factors + b_factors
        return cls(atom_positions, amplitudes, b_factor_to_variance(tabulated_b_factors))

    @override
    def rotate_to_pose(self, pose: AbstractPose) -> Self:
        """Return a new potential with rotated `positions`."""
        positions = jnp.asarray(self.positions)
        return eqx.tree_at(
            lambda d: d.positions,
            self,
            pose.rotate_coordinates(positions, inverse=self.is_frame_rotation),
        )

    @override
    def translate_to_pose(self, pose: AbstractPose) -> Self:
        """Return a new potential with translated `positions`."""
        offset_in_angstroms = jnp.asarray(pose.offset_in_angstroms)
        if pose.offset_z_in_angstroms is None:
            offset_in_angstroms = jnp.concatenate(
                (offset_in_angstroms, jnp.atleast_1d(0.0))
            )
        return eqx.tree_at(
            lambda d: d.positions, self, jnp.asarray(self.positions) + offset_in_angstroms
        )


class GaussianMixtureProjection(
    AbstractVolumeIntegrator[GaussianMixtureVolume],
    strict=True,
):
    """Integrate a `GaussianMixtureVolume` onto the exit plane by spreading its
    gaussians onto the pixel grid, as pixel averages or band-limited.

    With an anisotropic magnification, the projection is resampled at `D⁻¹x` by cubic
    interpolation, whose error grows towards Nyquist; `GaussianFourierProjection`
    samples the spectrum at `Dᵀk` directly.

    !!! example "Spread gaussians instead of dense integrals"
        ```python
        volume_integrator = cxs.GaussianMixtureProjection.with_calibration(
            volume, image_config
        )
        ```

        Spreading is periodic: the grid must hold the volume and its windows, as
        dense integrals (`n_spread = None`) are not periodic. An integrator whose
        `n_spread` is a `dict` holds index arrays, so give it `None` in
        `eqx.filter_vmap`'s `in_axes` rather than mapping it by default.

    !!! example "Speed up gradients with GPU kernels"
        ```python
        volume_integrator = cxs.GaussianMixtureProjection(
            n_spread=7, enable_triton={"bwd": True}
        )
        ```

    **References:**

    - For `sampling_mode = 'average'`, see Section 3.1 from *Himes, Benjamin, and
      Nikolaus Grigorieff. "Cryo-TEM simulations of amorphous radiation-sensitive
      samples using multislice wave propagation." IUCrJ 8.6 (2021): 943-953.*
    """

    sampling_mode: Literal["average", "point"]
    shape: tuple[int, int] | None
    n_batches: int
    n_spread: int | tuple[int, ...] | dict[int, Int[Array, " _"]] | None
    enable_triton: bool | Mapping[str, bool] | None
    upsample_factor: int
    blur_variance: float

    outputs_ewald_sphere: ClassVar[bool] = False
    supports_anisotropy: ClassVar[bool] = True

    def __init__(
        self,
        *,
        shape: tuple[int, int] | None = None,
        sampling_mode: Literal["average", "point"] = "average",
        n_batches: int = 1,
        n_spread: int | tuple[int, ...] | dict[int, Int[Array, " _"]] | None = None,
        enable_triton: bool | Mapping[str, bool] | None = None,
        upsample_factor: int = 1,
        blur_variance: float = 0.0,
    ):
        """**Arguments:**

        - `shape`:
            The shape of the plane on which projections are computed before padding or
            cropping to the `AbstractImageConfig.padded_shape`. This argument is particularly
            useful if the `AbstractImageConfig.padded_shape` is much larger than the protein.
            Under an anisotropic magnification with `sampling_mode = 'point'`, the
            projection is resampled periodically within this box.
        - `sampling_mode`:
            If `'average'`, the average of the projected volume over each pixel,
            computed exactly with error functions. If `'point'`, the band-limited
            image; aliasing is controlled by `upsample_factor` and `blur_variance`
            (see `with_calibration`).
        - `n_batches`:
            The number of batches over groups of positions
            used to evaluate the projection. By default, `n_batches = 1`,
            which computes a projection for all positions at once.
            This is useful to decrease GPU memory usage. Applies to both
            the dense (`n_spread=None`) and spreading (`n_spread` set) backends.
        - `n_spread`:
            If `None` (default), compute the projection with dense gaussian
            integrals evaluated over the whole grid. If an `int`, instead
            directly spread each gaussian onto only the `n_spread` nearest
            grid points (per dimension), trading accuracy for speed.
            If a `tuple` of `int`s (one value per gaussian component, i.e. of
            length `GaussianMixtureVolume.amplitudes.shape[-1]`), spread each
            gaussian component with its own width instead of one shared
            width -- useful when a volume's gaussian components have widths
            spanning an order of magnitude or more (e.g. X-ray/electron
            scattering factors written as a sum of 5 gaussians), where a
            single `n_spread` would either truncate the widest components or
            waste computation spreading the narrowest ones too widely.
            If a `dict`, as [`GaussianMixtureProjection.with_calibration`][cryojax.simulator.GaussianMixtureProjection.with_calibration] builds it, spread each gaussian with its own
            width: each key is a width, and its value the indices, into
            `amplitudes.reshape(-1)` (`m * K + k` for atom `m`, component `k`),
            of the gaussians spread at that width; every gaussian appears once.
            See `with_calibration` to choose `n_spread` from
            `volume_representation.variances`. With `sampling_mode = 'point'`,
            these are points of the grid `upsample_factor` times finer.
        - `enable_triton`:
            Use GPU kernels (written in
            [Triton](https://triton-lang.org)) instead of pure-JAX for the
            `n_spread` spreading backend (ignored if `n_spread` is `None`). This is
            most advantageous for the *backward* pass -- `{"bwd": True}`. See
            [`cryojax.ndimage.spread_gaussians_2d`][]'s `enable_triton` for
            the full picture. `None` (default) defers to `CRYOJAX_ENABLE_TRITON`.
            To get started, see the [FAQ](https://michael-0brien.github.io/cryojax/faq/#how-do-i-use-cryojaxs-gpu-kernels).
        - `upsample_factor`:
            Gaussians are spread on a grid this many times finer, then Fourier
            cropped to the image grid. Under an anisotropic magnification, the
            projection is resampled on the finer grid, before the crop, where cubic
            interpolation is more accurate. Ignored if `sampling_mode = 'average'`.
        - `blur_variance`:
            The variance, in angstroms squared, of a gaussian blur added to every
            gaussian before spreading and divided out after the crop. Ignored if
            `sampling_mode = 'average'`.
        """  # noqa: E501
        if sampling_mode not in ["average", "point"]:
            raise ValueError(
                "`sampling_mode` in `GaussianMixtureProjection` must be either "
                "'average' for the pixel average or 'point' for the band-limited "
                "image. Got "
                f"`sampling_mode = {sampling_mode}`."
            )
        if not (isinstance(upsample_factor, int) and upsample_factor >= 1):
            raise ValueError(
                "`upsample_factor` in `GaussianMixtureProjection` must be an "
                f"integer of at least 1. Got `upsample_factor = {upsample_factor}`."
            )
        if blur_variance < 0:
            raise ValueError(
                "`blur_variance` in `GaussianMixtureProjection` must be "
                f"non-negative. Got `blur_variance = {blur_variance}`."
            )
        self.shape = shape
        self.sampling_mode = sampling_mode
        self.n_batches = n_batches
        if isinstance(n_spread, dict):
            _check_n_spread_dict(n_spread, type(self).__name__)
        self.n_spread = n_spread
        self.enable_triton = enable_triton
        self.upsample_factor = upsample_factor
        self.blur_variance = float(blur_variance)

    @classmethod
    def with_calibration(
        cls,
        volume: GaussianMixtureVolume,
        image_config: AbstractImageConfig,
        *,
        sampling_mode: Literal["average", "point"] = "average",
        cutoff_sigma: float = 4.0,
        max_buckets: int | Literal["auto"] = "auto",
        aliasing_tolerance: float = 1e-2,
        upsample_factor: int = 2,
        shape: tuple[int, int] | None = None,
        enable_triton: bool | Mapping[str, bool] | None = None,
    ) -> Self:
        """A `GaussianMixtureProjection` with `n_spread` and, for
        `sampling_mode = 'point'`, `blur_variance` chosen for `volume` at
        `image_config.pixel_size`: each gaussian gets its own spread width, rounded
        up into at most `max_buckets` widths. Call outside JIT.

        **Arguments:**

        For both sampling modes:

        - `volume`: Its variances, B-factor included, set `n_spread` and the blur.
        - `image_config`: For its pixel size.
        - `sampling_mode`: As in `GaussianMixtureProjection`.
        - `cutoff_sigma`: `n_spread` covers each gaussian, blur included, to this
            many standard deviations (`n_sigma` of
            [`cryojax.ndimage.variance_to_nspread`][]).
        - `max_buckets`: The most distinct widths `n_spread` may hold, or `"auto"`
            (default), one per gaussian of an atom (`volume.variances.shape[-1]`).
            Each width is one spread pass, and each gaussian is spread at the
            smallest width that covers it, the widths chosen to minimise the total
            work. More buckets pad gaussians less but cost a pass and a compiled
            kernel each: 1 is one width for every gaussian. Raise it when widths vary
            widely (3D, fine pixels, broad B-factors); lower it for a large grid and
            a small volume.

        For `sampling_mode = 'point'` only, ignored for `'average'`:

        - `aliasing_tolerance`: The largest error the finer grid's folded content
            may add in the image's band, relative to the signal. Two folds meet at
            the band's corners, so it is below 2.
        - `upsample_factor`: Defaults to 2, the least `'point'` allows here.

        The other arguments are those of `GaussianMixtureProjection`.
        """
        if not 0 < aliasing_tolerance < 2:
            raise ValueError(
                "`aliasing_tolerance` in `GaussianMixtureProjection.with_calibration` "
                "must be between 0 and 2. Got `aliasing_tolerance = "
                f"{aliasing_tolerance}`."
            )
        # Raises the constructor's errors before any arithmetic on the factor
        cls(
            shape=shape,
            sampling_mode=sampling_mode,
            upsample_factor=upsample_factor,
        )
        if sampling_mode == "point" and upsample_factor < 2:
            raise ValueError(
                "`GaussianMixtureProjection.with_calibration` with "
                "`sampling_mode = 'point'` requires `upsample_factor` of at least 2. "
                f"Got `upsample_factor = {upsample_factor}`."
            )
        pixel_size = float(image_config.pixel_size)
        blur_variance = 0.0
        spread_pixel_size = pixel_size
        if sampling_mode == "point":
            r = upsample_factor
            spread_pixel_size = pixel_size / r
            # The variance the finer grid needs, topped up from the narrowest gaussian
            required = (
                pixel_size**2
                * np.log(2 / aliasing_tolerance)
                / (2 * np.pi**2 * r * (r - 1))
            )
            blur_variance = max(0.0, required - float(np.min(volume.variances)))
        n_spread = _plan_n_spread(
            np.asarray(volume.variances) + blur_variance,
            spread_pixel_size,
            cutoff_sigma=cutoff_sigma,
            max_buckets=max_buckets,
            ndim=2,
        )
        return cls(
            shape=shape,
            sampling_mode=sampling_mode,
            n_spread=n_spread,
            enable_triton=enable_triton,
            upsample_factor=upsample_factor,
            blur_variance=blur_variance,
        )

    @override
    def integrate(
        self,
        volume_representation: GaussianMixtureVolume,
        image_config: AbstractImageConfig,
        outputs_real_space: bool = False,
    ) -> ProjectionArray:
        """Compute a projection from gaussians.

        **Arguments:**

        - `volume_representation`:
            The volume representation.
        - `image_config`:
            The image configuration.
        - `outputs_real_space`:
            If `True`, return the image in real space. Otherwise,
            return in Fourier.

        **Returns:**

        The volume projection in real or Fourier space at the
        `AbstractImageConfig.padded_shape` and the `image_config.pixel_size`.
        """  # noqa: E501
        # Grab the image configuration
        shape = image_config.padded_shape if self.shape is None else self.shape
        pixel_size = jnp.asarray(image_config.pixel_size)
        # Grab the gaussian amplitudes and widths, casting to JAX arrays
        positions = jnp.asarray(volume_representation.positions)
        amplitudes = jnp.asarray(volume_representation.amplitudes)
        variances = error_if_not_positive(jnp.asarray(volume_representation.variances))
        use_erf = self.sampling_mode == "average"
        context = (
            f"Error during projection using `{type(self).__name__}(..., n_batches=...)`"
        )
        # The band-limited image is spread, blurred, on a finer grid and cropped
        shape_u, pixel_size_u = shape, pixel_size
        if not use_erf:
            r = self.upsample_factor
            shape_u, pixel_size_u = (r * shape[0], r * shape[1]), pixel_size / r
            variances = variances + self.blur_variance
        # Compute the projection
        if self.n_spread is None:
            projection_integral = _gaussians_to_projection_dense(
                shape_u,
                pixel_size_u,
                positions,
                amplitudes,
                variances,
                use_erf,
                self.n_batches,
                context,
            )
        else:
            projection_integral = _gaussians_to_projection_spread(
                shape_u,
                pixel_size_u,
                positions,
                amplitudes,
                variances,
                use_erf,
                self.n_spread,
                self.n_batches,
                context,
                self.enable_triton,
            )
        if not use_erf:
            # Crop to the image's band and divide out the blur. Under an anisotropic
            # magnification, the finer grid is resampled before the crop, and the blur,
            # applied before the resampling, is divided out at `Dᵀk`
            if image_config.is_anisotropic:
                projection_fft = _resample_with_anisotropy_matrix(
                    projection_integral, image_config.anisotropy_matrix, shape
                )
            else:
                projection_fft = fourier_crop_to_shape(
                    projection_integral,
                    shape,
                    outputs_real_space=False,
                    preserve_mean=True,
                )
            if self.blur_variance > 0:
                blur_fn = FourierGaussian(b_factor=8 * jnp.pi**2 * self.blur_variance)
                if image_config.is_anisotropic:
                    # `Dᵀk`, elementwise so that XLA fuses it
                    k = make_frequency_grid(shape, pixel_size)
                    k_x, k_y = k[..., 0], k[..., 1]
                    D = image_config.anisotropy_matrix
                    frequency_grid = jnp.stack(
                        [k_x * D[0, 0] + k_y * D[1, 0], k_x * D[0, 1] + k_y * D[1, 1]],
                        axis=-1,
                    )
                    projection_fft /= blur_fn(frequency_grid)
                else:
                    frequencies_1d = make_frequencies_1d(
                        shape, pixel_size, modeord=1, outputs_rfft=True
                    )
                    projection_fft /= eval_separable_impl(blur_fn, frequencies_1d)
            if self.shape is None and not outputs_real_space:
                return projection_fft
            projection_integral = jnp.fft.irfftn(projection_fft, s=shape)
        if self.shape is not None:
            projection_integral = resize_with_crop_or_pad(
                projection_integral, image_config.padded_shape
            )
        if use_erf and image_config.is_anisotropic:
            fourier_projection = _resample_with_anisotropy_matrix(
                projection_integral, image_config.anisotropy_matrix
            )
            return (
                jnp.fft.irfftn(fourier_projection, s=image_config.padded_shape)
                if outputs_real_space
                else fourier_projection
            )
        return (
            projection_integral
            if outputs_real_space
            else jnp.fft.rfftn(projection_integral)
        )


class GaussianMixtureRenderFn(AbstractVolumeRenderFn[GaussianMixtureVolume], strict=True):
    r"""Render a voxel grid from the `GaussianMixtureVolume`.

    Each voxel holds the average of the gaussians over its volume: for the voxel at
    $\mathbf{r}_\ell$, with size $\Delta r$,

    $$U_\ell = \frac{1}{(2 \Delta r)^3} \sum_{m, k} a_{mk} \prod_{j = 1}^3
    \left[\textrm{erf}\left(\frac{r^\ell_j - r^m_j + \Delta r / 2}{\sqrt{2 \sigma^2_{mk}}}\right)
    - \textrm{erf}\left(\frac{r^\ell_j - r^m_j - \Delta r / 2}{\sqrt{2 \sigma^2_{mk}}}\right)\right],$$

    where $\mathbf{r}^m$ are the `positions`, and $a_{mk}$ and $\sigma^2_{mk}$ the
    `amplitudes` and `variances` (B-factors included), of the `GaussianMixtureVolume`.

    !!! example
        ```python
        render_fn = cxs.GaussianMixtureRenderFn.with_calibration(volume, shape, voxel_size)
        ```

        Spreading is periodic: the grid must hold the volume and its windows, as
        dense integrals (`n_spread = None`) are not periodic. An integrator whose
        `n_spread` is a `dict` holds index arrays, so give it `None` in
        `eqx.filter_vmap`'s `in_axes` rather than mapping it by default.

    !!! info "Rendering with `GaussianFourierVolume`"
        [`GaussianFourierRenderFn`][cryojax.simulator.GaussianFourierRenderFn] renders
        the gaussians with a non-uniform FFT (FINUFFT), band-limited rather than
        voxel-averaged: its spectrum is the gaussians' own up to Nyquist, as with
        `sampling_mode = 'point'`.
        It is generally faster for fine voxels, but takes B-factors per atom type,
        not per atom.

    **References:**

    - Section 3.1 of *Himes, Benjamin, and Nikolaus Grigorieff. "Cryo-TEM simulations
      of amorphous radiation-sensitive samples using multislice wave propagation."
      IUCrJ 8.6 (2021): 943-953.*
    - FINUFFT: *Barnett, Alexander H., Jeremy Magland, and Ludvig af Klinteberg.
      "A parallel nonuniform fast Fourier transform library based on an 'exponential
      of semicircle' kernel." SIAM Journal on Scientific Computing 41.5 (2019): C479-C504.*
    """  # noqa: E501

    shape: tuple[int, int, int]
    voxel_size: Float[NDArrayLike, "..."]
    sampling_mode: Literal["average", "point"]
    n_batches: int
    n_spread: int | tuple[int, ...] | dict[int, Int[Array, " _"]] | None
    enable_triton: bool | Mapping[str, bool] | None
    upsample_factor: int
    blur_variance: float

    def __init__(
        self,
        shape: tuple[int, int, int],
        voxel_size: FloatLike,
        *,
        sampling_mode: Literal["average", "point"] = "average",
        n_batches: int = 1,
        n_spread: int | tuple[int, ...] | dict[int, Int[Array, " _"]] | None = None,
        enable_triton: bool | Mapping[str, bool] | None = None,
        upsample_factor: int = 1,
        blur_variance: float = 0.0,
    ):
        """**Arguments:**

        - `shape`:
            The shape of the resulting voxel grid.
        - `voxel_size`:
            The voxel size of the resulting voxel grid.
        - `sampling_mode`:
            If `'average'`, the average of the volume over each voxel, computed
            exactly with error functions. If `'point'`, the band-limited voxel
            grid, whose spectrum is the volume's at every frequency of the grid,
            up to content past the Nyquist of the grid gaussians are spread on,
            which folds in unless `upsample_factor` is at least 2 and the
            narrowest gaussian plus `blur_variance` is wide enough.
        - `n_batches`:
            The number of batches over groups of positions used to render
            the voxel grid. By default, `n_batches = 1`, which renders the
            voxel grid for all positions at once. This is useful to decrease
            GPU memory usage. Applies to both the dense (`n_spread=None`) and
            spreading (`n_spread` set) backends.
        - `n_spread`:
            If `None` (default), render the voxel grid with dense gaussian
            integrals evaluated over the whole grid. If an `int`, instead
            directly spread each gaussian onto only the `n_spread` nearest
            grid points (per dimension), trading accuracy for speed.
            If a `tuple` of `int`s (one value per gaussian component, i.e. of
            length `GaussianMixtureVolume.amplitudes.shape[-1]`), spread each
            gaussian component with its own width instead of one shared
            width -- useful when a volume's gaussian components have widths
            spanning an order of magnitude or more (e.g. X-ray/electron
            scattering factors written as a sum of 5 gaussians), where a
            single `n_spread` would either truncate the widest components or
            waste computation spreading the narrowest ones too widely.
            If a `dict`, as [`GaussianMixtureRenderFn.with_calibration`][cryojax.simulator.GaussianMixtureRenderFn.with_calibration] builds it, spread each gaussian with its own
            width: each key is a width, and its value the indices, into
            `amplitudes.reshape(-1)` (`m * K + k` for atom `m`, component `k`),
            of the gaussians spread at that width; every gaussian appears once.
            See `with_calibration` to choose `n_spread` from
            `volume_representation.variances`. With `sampling_mode = 'point'`,
            these are points of the grid `upsample_factor` times finer.
        - `enable_triton`:
            Use GPU kernels (written in
            [Triton](https://triton-lang.org)) instead of pure-JAX for the
            `n_spread` spreading backend (ignored if `n_spread` is `None`). This is
            most advantageous for the *backward* pass -- `{"bwd": True}`. See
            [`cryojax.ndimage.spread_gaussians_3d`][]'s `enable_triton` for
            the full picture. `None` (default) defers to `CRYOJAX_ENABLE_TRITON`.
        - `upsample_factor`:
            Gaussians are spread on a grid this many times finer, then Fourier
            cropped to `shape`. Ignored if `sampling_mode = 'average'`.
        - `blur_variance`:
            The variance, in angstroms squared, of a gaussian blur added to every
            gaussian before spreading and divided out after the crop. Ignored if
            `sampling_mode = 'average'`.
        """  # noqa: E501
        if sampling_mode not in ["average", "point"]:
            raise ValueError(
                "`sampling_mode` in `GaussianMixtureRenderFn` must be either "
                "'average' for the voxel average or 'point' for the band-limited "
                f"voxel grid. Got `sampling_mode = {sampling_mode}`."
            )
        if not (isinstance(upsample_factor, int) and upsample_factor >= 1):
            raise ValueError(
                "`upsample_factor` in `GaussianMixtureRenderFn` must be an "
                f"integer of at least 1. Got `upsample_factor = {upsample_factor}`."
            )
        if blur_variance < 0:
            raise ValueError(
                "`blur_variance` in `GaussianMixtureRenderFn` must be "
                f"non-negative. Got `blur_variance = {blur_variance}`."
            )
        self.shape = shape
        self.voxel_size = leaf_asarray(voxel_size, dtype=float)
        self.sampling_mode = sampling_mode
        self.n_batches = n_batches
        if isinstance(n_spread, dict):
            _check_n_spread_dict(n_spread, type(self).__name__)
        self.n_spread = n_spread
        self.enable_triton = enable_triton
        self.upsample_factor = upsample_factor
        self.blur_variance = float(blur_variance)

    @classmethod
    def with_calibration(
        cls,
        volume: GaussianMixtureVolume,
        shape: tuple[int, int, int],
        voxel_size: FloatLike,
        *,
        sampling_mode: Literal["average", "point"] = "average",
        cutoff_sigma: float = 4.0,
        max_buckets: int | Literal["auto"] = "auto",
        aliasing_tolerance: float = 1e-2,
        upsample_factor: int = 2,
        enable_triton: bool | Mapping[str, bool] | None = None,
    ) -> Self:
        """A `GaussianMixtureRenderFn` with `n_spread` and, for
        `sampling_mode = 'point'`, `blur_variance` chosen for `volume` at
        `voxel_size`: each gaussian gets its own spread width, rounded up into at
        most `max_buckets` widths. Call outside JIT.

        **Arguments:**

        For both sampling modes:

        - `volume`: Its variances, B-factor included, set `n_spread` and the blur.
        - `shape`, `voxel_size`: As in `GaussianMixtureRenderFn`.
        - `sampling_mode`: As in `GaussianMixtureRenderFn`.
        - `cutoff_sigma`: `n_spread` covers each gaussian, blur included, to this
            many standard deviations (`n_sigma` of
            [`cryojax.ndimage.variance_to_nspread`][]).
        - `max_buckets`: The most distinct widths `n_spread` may hold, or `"auto"`
            (default), one per gaussian of an atom (`volume.variances.shape[-1]`).
            Each width is one spread pass, and each gaussian is spread at the
            smallest width that covers it, the widths chosen to minimise the total
            work. More buckets pad gaussians less but cost a pass and a compiled
            kernel each: 1 is one width for every gaussian. Raise it when widths vary
            widely (3D, fine pixels, broad B-factors); lower it for a large grid and
            a small volume.

        For `sampling_mode = 'point'` only, ignored for `'average'`:

        - `aliasing_tolerance`: The largest error the finer grid's folded content
            may add in the grid's band, relative to the signal. Three folds meet at
            the band's corners, so it is below 3.
        - `upsample_factor`: Defaults to 2, the least `'point'` allows here.

        The other arguments are those of `GaussianMixtureRenderFn`.
        """
        if not 0 < aliasing_tolerance < 3:
            raise ValueError(
                "`aliasing_tolerance` in `GaussianMixtureRenderFn.with_calibration` "
                "must be between 0 and 3. Got `aliasing_tolerance = "
                f"{aliasing_tolerance}`."
            )
        # Raises the constructor's errors before any arithmetic on the factor
        cls(
            shape,
            voxel_size,
            sampling_mode=sampling_mode,
            upsample_factor=upsample_factor,
        )
        if sampling_mode == "point" and upsample_factor < 2:
            raise ValueError(
                "`GaussianMixtureRenderFn.with_calibration` with "
                "`sampling_mode = 'point'` requires `upsample_factor` of at least 2. "
                f"Got `upsample_factor = {upsample_factor}`."
            )
        voxel_size = float(voxel_size)
        blur_variance = 0.0
        spread_voxel_size = voxel_size
        if sampling_mode == "point":
            r = upsample_factor
            spread_voxel_size = voxel_size / r
            # The variance the finer grid needs, topped up from the narrowest gaussian
            required = (
                voxel_size**2
                * np.log(3 / aliasing_tolerance)
                / (2 * np.pi**2 * r * (r - 1))
            )
            blur_variance = max(0.0, required - float(np.min(volume.variances)))
        n_spread = _plan_n_spread(
            np.asarray(volume.variances) + blur_variance,
            spread_voxel_size,
            cutoff_sigma=cutoff_sigma,
            max_buckets=max_buckets,
            ndim=3,
        )
        return cls(
            shape,
            voxel_size,
            sampling_mode=sampling_mode,
            n_spread=n_spread,
            enable_triton=enable_triton,
            upsample_factor=upsample_factor,
            blur_variance=blur_variance,
        )

    @override
    def __call__(
        self,
        volume_representation: GaussianMixtureVolume,
        *,
        outputs_real_space: bool = True,
        outputs_rfft: bool = False,
        fftshifted: bool = False,
    ) -> VoxelArray:
        """**Arguments:**

        - `volume_representation`:
            The `GaussianMixtureVolume`.
        - `outputs_real_space`:
            If `True`, return a voxel grid in real-space.
        - `outputs_rfft`:
            If `True`, return a fourier-space voxel grid transformed with
            `cryojax.ndimage.rfftn`. Otherwise, use `fftn`. Does nothing
            if `outputs_real_space = True`.
        - `fftshifted`:
            If `True`, return a fourier-space voxel grid with the zero
            frequency component in the center of the grid via
            `jax.numpy.fft.fftshift`. Otherwise, the zero frequency
            component is in the corner. Does nothing if
            `outputs_real_space = True`.
        """
        voxel_size = error_if_not_positive(jnp.asarray(self.voxel_size))
        positions = jnp.asarray(volume_representation.positions)
        amplitudes = jnp.asarray(volume_representation.amplitudes)
        variances = error_if_not_positive(jnp.asarray(volume_representation.variances))
        context = (
            f"Error during rendering using `{type(self).__name__}(..., n_batches=...)`"
        )
        use_erf = self.sampling_mode == "average"
        # The band-limited grid is spread, blurred, on a finer grid and cropped
        shape_u, voxel_size_u = self.shape, voxel_size
        if not use_erf:
            r = self.upsample_factor
            shape_u = (r * self.shape[0], r * self.shape[1], r * self.shape[2])
            voxel_size_u = voxel_size / r
            variances = variances + self.blur_variance
        if self.n_spread is None:
            real_voxel_grid = _gaussians_to_real_voxels_dense(
                shape_u,
                voxel_size_u,
                positions,
                amplitudes,
                variances,
                use_erf,
                self.n_batches,
                context,
            )
        else:
            real_voxel_grid = _gaussians_to_real_voxels_spread(
                shape_u,
                voxel_size_u,
                positions,
                amplitudes,
                variances,
                use_erf,
                self.n_spread,
                self.n_batches,
                context,
                self.enable_triton,
            )
        if not use_erf:
            spectrum = fourier_crop_to_shape(
                real_voxel_grid,
                self.shape,
                outputs_real_space=False,
                preserve_mean=True,
            )
            if self.blur_variance > 0:
                blur_fn = FourierGaussian(b_factor=8 * jnp.pi**2 * self.blur_variance)
                frequencies_1d = make_frequencies_1d(
                    self.shape, voxel_size, modeord=1, outputs_rfft=True
                )
                spectrum /= eval_separable_impl(blur_fn, frequencies_1d)
            # Fourier outputs are the spectrum of this real grid, as for the average
            real_voxel_grid = jnp.fft.irfftn(spectrum, s=self.shape)
        if outputs_real_space:
            return real_voxel_grid
        else:
            if outputs_rfft:
                return (
                    jnp.fft.fftshift(jnp.fft.rfftn(real_voxel_grid), axes=(0, 1))
                    if fftshifted
                    else jnp.fft.rfftn(real_voxel_grid)
                )
            else:
                return (
                    jnp.fft.fftshift(jnp.fft.fftn(real_voxel_grid))
                    if fftshifted
                    else jnp.fft.fftn(real_voxel_grid)
                )


# ============================================================================
# Shared atom-batching
# ============================================================================
#
# Both the dense and spreading backends, for both projection and rendering,
# reduce over atoms (and gaussian components) to produce a single
# image/voxel-grid contribution. `_sum_over_atom_batches` computes that
# reduction in `n_batches` chunks via a summing `filter_bscan` carry, which
# bounds peak memory to one chunk's worth of intermediates rather than all
# atoms at once. `n_batches = 1` (the default) skips batching/`scan` entirely.


def _sum_over_atom_batches(
    kernel_fn,
    xs: PyTree[Array],
    n_batches: int,
    output_shape: tuple[int, ...],
    *,
    context: str,
) -> Array:
    M = jax.tree.leaves(xs)[0].shape[0]
    if n_batches > M:
        raise ValueError(
            f"{context}: `n_batches` must be an integer less than or equal "
            f"to the number of positions, which is equal to {M}. Got "
            f"`n_batches = {n_batches}`."
        )
    if n_batches < 1:
        raise ValueError(
            f"{context}: `n_batches` must be an integer greater than or equal to 1."
        )
    if n_batches == 1:
        return kernel_fn(xs)

    batch_size = M // n_batches

    def f_scan(carry, xs_chunk):
        return carry + kernel_fn(xs_chunk), None

    total, _ = filter_bscan(f_scan, jnp.zeros(output_shape), xs, batch_size=batch_size)
    return total


def _gaussian_weight(r: Array, variance: Array) -> Array:
    """Normalized isotropic Gaussian marginal at physical offset `r`."""
    return jnp.exp(-0.5 * r**2 / variance) / jnp.sqrt(2 * jnp.pi * variance)


def _erf_weight(r: Array, variance: Array, width: Float[Array, ""]) -> Array:
    """Average of `_gaussian_weight` over a pixel/voxel of `width` centered at
    physical offset `r`."""
    scaling = 1.0 / jnp.sqrt(2 * variance)
    left, right = scaling * (r - width / 2), scaling * (r + width / 2)
    return (jsp.special.erf(right) - jsp.special.erf(left)) / (2 * width)


def _dense_axis_values(
    grid: Float[Array, " dim"],
    positions_1d: Float[Array, " M"],
    variance: Float[Array, "M K"],
    width: Float[Array, ""],
    *,
    use_erf: bool,
) -> Float[Array, "dim M K"]:
    """Evaluate the normalized 1D marginal kernel at every grid point, for every
    position and gaussian component."""
    r = grid[:, None, None] - positions_1d[None, :, None]
    variance = variance[None, :, :]
    return _erf_weight(r, variance, width) if use_erf else _gaussian_weight(r, variance)


#
# Projection: dense backend
#
def _gaussians_to_projection_dense(
    shape: tuple[int, int],
    pixel_size: Float[Array, ""],
    positions: Float[Array, "M 3"],
    amplitudes: Float[Array, "M K"],
    variances: Float[Array, "M K"],
    use_erf: bool,
    n_batches: int,
    context: str,
) -> Float[Array, "dim_y dim_x"]:
    grid_x = make_1d_coordinate_grid(shape[1], pixel_size)
    grid_y = make_1d_coordinate_grid(shape[0], pixel_size)

    def kernel_fn(xs):
        _positions, _amplitudes, _variances = xs
        return _gaussians_to_projection_dense_kernel(
            grid_x, grid_y, pixel_size, _positions, _amplitudes, _variances, use_erf
        )

    return _sum_over_atom_batches(
        kernel_fn, (positions, amplitudes, variances), n_batches, shape, context=context
    )


def _gaussians_to_projection_dense_kernel(
    grid_x: Float[Array, " dim_x"],
    grid_y: Float[Array, " dim_y"],
    pixel_size: Float[Array, ""],
    positions: Float[Array, "M 3"],
    amplitudes: Float[Array, "M K"],
    variances: Float[Array, "M K"],
    use_erf: bool,
) -> Float[Array, "dim_y dim_x"]:
    values_x = amplitudes[None, :, :] * _dense_axis_values(
        grid_x, positions[:, 0], variances, pixel_size, use_erf=use_erf
    )
    values_y = _dense_axis_values(
        grid_y, positions[:, 1], variances, pixel_size, use_erf=use_erf
    )
    return jnp.einsum(
        "ikl, jkl -> ij", values_y, values_x, precision=jax.lax.Precision.HIGHEST
    )


#
# Projection: spreading backend
#
def _gaussians_to_projection_spread(
    shape: tuple[int, int],
    pixel_size: Float[Array, ""],
    positions: Float[Array, "M 3"],
    amplitudes: Float[Array, "M K"],
    variances: Float[Array, "M K"],
    use_erf: bool,
    n_spread: int | tuple[int, ...] | dict[int, Int[Array, " _"]],
    n_batches: int,
    context: str,
    enable_triton: bool | Mapping[str, bool] | None,
) -> Float[Array, "dim_y dim_x"]:
    """Spread each gaussian component directly onto the `n_spread` nearest
    grid points, rather than
    evaluating dense gaussian integrals over the whole grid.
    """

    def spread(_positions, _amplitude, _variance, _n_spread):
        if isinstance(_n_spread, tuple):
            return spread_gaussians_by_widths(
                tuple(_positions[:, a] for a in range(2)),
                _amplitude,
                _variance,
                shape,
                pixel_size=pixel_size,
                runs=_n_spread,
                use_erf=use_erf,
                enable_triton=enable_triton,
            )
        return spread_gaussians_2d(
            _positions[:, 0],
            _positions[:, 1],
            _amplitude,
            _variance,
            shape,
            pixel_size=pixel_size,
            n_spread=_n_spread,
            use_erf=use_erf,
            enable_triton=enable_triton,
        )

    if isinstance(n_spread, dict):
        return _spread_buckets(
            spread, positions, amplitudes, variances, n_spread, n_batches, shape, context
        )

    def kernel_fn(xs):
        _positions, _amplitudes, _variances = xs
        return _spread_and_sum_gaussian_components(
            lambda a, v, n: spread(_positions, a, v, n), _amplitudes, _variances, n_spread
        )

    return _sum_over_atom_batches(
        kernel_fn, (positions, amplitudes, variances), n_batches, shape, context=context
    )


#
# Voxel rendering: dense backend
#
def _gaussians_to_real_voxels_dense(
    shape: tuple[int, int, int],
    voxel_size: Float[Array, ""],
    positions: Float[Array, "M 3"],
    amplitudes: Float[Array, "M K"],
    variances: Float[Array, "M K"],
    use_erf: bool,
    n_batches: int,
    context: str,
) -> Float[Array, "{shape[0]} {shape[1]} {shape[2]}"]:
    z_dim, y_dim, x_dim = shape
    grid_x, grid_y, grid_z = [
        make_1d_coordinate_grid(dim, voxel_size) for dim in [x_dim, y_dim, z_dim]
    ]

    def kernel_fn(xs):
        _positions, _amplitudes, _variances = xs
        return _gaussians_to_real_voxels_dense_kernel(
            grid_x,
            grid_y,
            grid_z,
            voxel_size,
            _positions,
            _amplitudes,
            _variances,
            use_erf,
        )

    return _sum_over_atom_batches(
        kernel_fn, (positions, amplitudes, variances), n_batches, shape, context=context
    )


def _gaussians_to_real_voxels_dense_kernel(
    grid_x: Float[Array, " dim_x"],
    grid_y: Float[Array, " dim_y"],
    grid_z: Float[Array, " dim_z"],
    voxel_size: Float[Array, ""],
    positions: Float[Array, "M 3"],
    amplitudes: Float[Array, "M K"],
    variances: Float[Array, "M K"],
    use_erf: bool,
) -> Float[Array, "dim_z dim_y dim_x"]:
    values_x = amplitudes[None, :, :] * _dense_axis_values(
        grid_x, positions[:, 0], variances, voxel_size, use_erf=use_erf
    )
    values_y = _dense_axis_values(
        grid_y, positions[:, 1], variances, voxel_size, use_erf=use_erf
    )
    values_z = _dense_axis_values(
        grid_z, positions[:, 2], variances, voxel_size, use_erf=use_erf
    )
    # Compute one z-plane at a time to avoid materializing the full 3D
    # correlation tensor at once.
    render_at_z_plane = lambda values_z_row: jnp.einsum(
        "ikl, jkl -> ij",
        values_y * values_z_row[None, :, :],
        values_x,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jax.lax.map(render_at_z_plane, values_z)


#
# Voxel rendering: spreading backend
#
def _gaussians_to_real_voxels_spread(
    shape: tuple[int, int, int],
    voxel_size: Float[Array, ""],
    positions: Float[Array, "M 3"],
    amplitudes: Float[Array, "M K"],
    variances: Float[Array, "M K"],
    use_erf: bool,
    n_spread: int | tuple[int, ...] | dict[int, Int[Array, " _"]],
    n_batches: int,
    context: str,
    enable_triton: bool | Mapping[str, bool] | None,
) -> Float[Array, "{shape[0]} {shape[1]} {shape[2]}"]:
    """Spread each gaussian component directly onto the `n_spread` nearest
    grid points, rather than
    evaluating dense gaussian integrals over the whole grid.
    """

    def spread(_positions, _amplitude, _variance, _n_spread):
        if isinstance(_n_spread, tuple):
            return spread_gaussians_by_widths(
                tuple(_positions[:, a] for a in range(3)),
                _amplitude,
                _variance,
                shape,
                pixel_size=voxel_size,
                runs=_n_spread,
                use_erf=use_erf,
                enable_triton=enable_triton,
            )
        return spread_gaussians_3d(
            _positions[:, 0],
            _positions[:, 1],
            _positions[:, 2],
            _amplitude,
            _variance,
            shape,
            voxel_size=voxel_size,
            n_spread=_n_spread,
            use_erf=use_erf,
            enable_triton=enable_triton,
        )

    if isinstance(n_spread, dict):
        return _spread_buckets(
            spread, positions, amplitudes, variances, n_spread, n_batches, shape, context
        )

    def kernel_fn(xs):
        _positions, _amplitudes, _variances = xs
        return _spread_and_sum_gaussian_components(
            lambda a, v, n: spread(_positions, a, v, n), _amplitudes, _variances, n_spread
        )

    return _sum_over_atom_batches(
        kernel_fn, (positions, amplitudes, variances), n_batches, shape, context=context
    )


def _spread_buckets(
    spread: Callable[[Array, Array, Array, int], Array],
    positions: Float[Array, "M 3"],
    amplitudes: Float[Array, "M K"],
    variances: Float[Array, "M K"],
    n_spread: dict[int, Int[Array, " _"]],
    n_batches: int,
    shape: tuple[int, ...],
    context: str,
) -> Array:
    """Spread the gaussians of each width in `n_spread` with `spread(positions,
    amplitudes, variances, width)`, in ascending width, and sum: with `n_batches` 1,
    in one call, `width` the runs `((width, count), ...)`."""
    n_gaussians = amplitudes.size
    n_planned = sum(np.shape(indices)[0] for indices in n_spread.values())
    if n_planned != n_gaussians:
        raise ValueError(
            f"{context}: `n_spread` gives widths to {n_planned} gaussians, but the "
            f"volume has {n_gaussians}. Was it planned for another volume?"
        )
    # The gaussians flattened atom-major, as `amplitudes.reshape(-1)`
    flat = (
        jnp.repeat(positions, amplitudes.shape[-1], axis=0),
        amplitudes.reshape(-1),
        variances.reshape(-1),
    )
    widths = [w for w in sorted(n_spread) if np.shape(n_spread[w])[0] > 0]
    if n_batches == 1 and widths:
        # One call: the GPU kernels bin every width's gaussians at once
        order = jnp.concatenate([jnp.asarray(n_spread[w]) for w in widths])
        xs = tuple(x.at[order].get(unique_indices=True) for x in flat)
        return spread(*xs, tuple((w, np.shape(n_spread[w])[0]) for w in widths))
    total = jnp.zeros(shape, dtype=amplitudes.dtype)
    for width in sorted(n_spread):
        indices = n_spread[width]
        n = np.shape(indices)[0]
        if n == 0:
            continue
        xs = tuple(x.at[indices].get(unique_indices=True) for x in flat)
        total = total + _sum_over_atom_batches(
            lambda xs, width=width: spread(*xs, width),
            xs,
            min(n_batches, n),
            shape,
            context=context,
        )
    return total


def _plan_n_spread(
    variances: np.ndarray,
    pixel_size: float,
    *,
    cutoff_sigma: float,
    max_buckets: int | Literal["auto"],
    ndim: int,
) -> dict[int, np.ndarray]:
    """Each gaussian's width, rounded up into at most `max_buckets` widths (`"auto"`:
    the gaussians per atom, `variances.shape[-1]`) that minimise the spreading work,
    `sum(count * width**ndim)`. With numpy only.

    Rounding up to the nearest chosen width puts contiguous runs of the sorted
    distinct widths in each bucket, so an exact dynamic program over them finds
    the optimum.
    """
    if max_buckets == "auto":
        max_buckets = np.shape(variances)[-1] if np.ndim(variances) > 1 else 1
    if not (
        isinstance(max_buckets, int)
        and not isinstance(max_buckets, bool)
        and max_buckets >= 1
    ):
        raise ValueError(
            "`max_buckets` in `with_calibration` must be an integer of at least 1 "
            'or "auto". '
            f"Got `max_buckets = {max_buckets}`."
        )
    widths = n_spread_per_variance(variances, pixel_size, cutoff_sigma).ravel()
    distinct, inverse, counts = np.unique(widths, return_inverse=True, return_counts=True)
    u = [int(w) for w in distinct]
    prefix = np.concatenate([[0], np.cumsum(counts)]).tolist()
    n_distinct, n_buckets = len(u), min(max_buckets, len(u))

    def work(i, j):
        # Distinct widths i..j spread at width u[j]
        return (prefix[j + 1] - prefix[i]) * u[j] ** ndim

    # least[k][j]: the least work for widths 0..j in k + 1 buckets, the last
    # starting at start[k][j] and ending at j
    least = [[work(0, j) for j in range(n_distinct)]]
    start = [[0] * n_distinct]
    for k in range(1, n_buckets):
        least.append([None] * n_distinct)
        start.append([None] * n_distinct)
        for j in range(k, n_distinct):
            i = min(range(k, j + 1), key=lambda i: least[k - 1][i - 1] + work(i, j))
            least[k][j] = least[k - 1][i - 1] + work(i, j)
            start[k][j] = i
    ends, j = [], n_distinct - 1
    for k in reversed(range(n_buckets)):
        ends.append(j)
        j = start[k][j] - 1
    ends = np.array(ends[::-1])
    # Each gaussian's bucket: the first end at or past its distinct width
    end = ends[np.searchsorted(ends, np.arange(n_distinct))][inverse.ravel()]
    return {u[e]: np.flatnonzero(end == e).astype(np.int32) for e in ends}


def _check_n_spread_dict(n_spread: dict, context: str) -> None:
    for width, indices in n_spread.items():
        if not (isinstance(width, int) and not isinstance(width, bool) and width > 0):
            raise ValueError(
                f"`n_spread` in `{context}` must have positive integer widths as "
                f"its keys. Got the key {width!r}."
            )
        if not (
            hasattr(indices, "dtype")
            and np.ndim(indices) == 1
            and np.issubdtype(indices.dtype, np.integer)
        ):
            raise ValueError(
                f"`n_spread` in `{context}` must have 1D integer arrays as its "
                f"values. Got a `{type(indices).__name__}` of shape "
                f"{np.shape(indices)} for the width {width}."
            )
    if any(isinstance(indices, jax.core.Tracer) for indices in n_spread.values()):
        return
    indices = np.concatenate([np.asarray(i) for i in n_spread.values()] + [[]])
    indices = indices.astype(int)
    n = indices.size
    counts = np.bincount(indices[(indices >= 0) & (indices < n)], minlength=n)
    missing, repeated = int(np.sum(counts == 0)), int(np.sum(np.maximum(counts - 1, 0)))
    if missing or repeated:
        raise ValueError(
            f"`n_spread` in `{context}` must give every gaussian exactly one width: "
            f"{missing} of its {n} gaussians have no width and {repeated} have more "
            "than one."
        )


def _spread_and_sum_gaussian_components(
    spread_one: Callable[[Array, Array, int], Array],
    amplitudes: Float[Array, "... n_gaussians"],
    variances: Float[Array, "... n_gaussians"],
    n_spread: int | tuple[int, ...],
) -> Array:
    """Spread each gaussian component -- indexed by the trailing axis of
    `amplitudes`/`variances` -- via `spread_one(amplitude, variance,
    n_spread)`, and sum the results. Used by `GaussianMixtureVolume` (where
    the leading axes are `(n_positions,)`).

    If `n_spread` is a single `int`, `spread_one` is `vmap`'d over the
    `n_gaussians` axis, sharing one compiled/traced call across every
    component -- fast, but every component, however narrow or wide, is
    spread with the same width.

    If `n_spread` is a `tuple` of length `n_gaussians` (one value per
    component), components
    are grouped by their shared `n_spread` value, and `spread_one` is
    `vmap`'d once per distinct value across that group -- not once per
    component. This is necessary to have per-component spread widths at all
    -- not just an optimization choice -- because `n_spread` fixes array
    shapes inside `spread_one` (see `cryojax.ndimage.spread_gaussians_2d`/
    `spread_gaussians_3d`), so components with different `n_spread` cannot
    share one `vmap`'d/traced call. But components that happen to share the
    same `n_spread` (common -- e.g. X-ray/electron scattering factors written
    as a sum of 5 Gaussians often have several components of similar width)
    still get to share a single `vmap`'d call, rather than each getting its
    own fully unrolled `spread_one` call.
    """
    n_gaussians = amplitudes.shape[-1]
    if isinstance(n_spread, int):
        contributions = jax.vmap(
            lambda a, v: spread_one(a, v, n_spread), in_axes=(-1, -1)
        )(amplitudes, variances)
        return jnp.sum(contributions, axis=0)
    if len(n_spread) != n_gaussians:
        raise ValueError(
            f"`n_spread` was a tuple of length {len(n_spread)}, but the "
            f"number of gaussian components was {n_gaussians}. These must "
            "be equal (one `n_spread` value per gaussian component)."
        )
    groups: dict[int, list[int]] = {}
    for i, n in enumerate(n_spread):
        groups.setdefault(n, []).append(i)

    def _spread_group(n: int, indices: list[int]) -> Array:
        idx = jnp.asarray(indices)
        contributions = jax.vmap(lambda a, v: spread_one(a, v, n), in_axes=(-1, -1))(
            amplitudes[..., idx], variances[..., idx]
        )
        return jnp.sum(contributions, axis=0)

    group_totals = [_spread_group(n, indices) for n, indices in groups.items()]
    total = group_totals[0]
    for group_total in group_totals[1:]:
        total = total + group_total
    return total


def _resample_with_anisotropy_matrix(
    image: Float[Array, "y_dim x_dim"],
    anisotropy_matrix: Float[Array, "2 2"],
    shape: tuple[int, int] | None = None,
) -> Complex[Array, "_ _"]:
    """Given a real-space image `p(x)`, return the `rfftn` of `p(D⁻¹x)` on the same
    pixel grid, for the `anisotropy_matrix` `D`, Fourier cropped to `shape` if given.
    Coordinates `x` are in pixels, about the center `N//2`.

    1. `p` is interpolated at `D⁻¹x` with a cubic B-spline, without a prefilter
       (`cryojax.ndimage.map_coordinates(..., order=3)`). The image is treated as
       periodic, as it is by the FFT: coordinates wrap modulo the shape.
    2. The result is transformed and cropped to `shape` with
       `cryojax.ndimage.fourier_crop_to_shape(..., preserve_mean=True)`, its `rfftn`
       at `image.shape`.
    3. The spectrum is divided by the response of the cubic B-spline sampled at the
       integers, `(2/3 + cos(2πq_x)/3)(2/3 + cos(2πq_y)/3)`, at `q = Dᵀk` for each
       kept frequency `k` in cycles per pixel of `image`.

    Step 3 undoes the blur of step 1, a circular convolution, so for `D = I` the output
    is the `rfftn` of `p` exactly. Otherwise, the error is aliasing that grows towards
    the Nyquist of `image`, so a `shape` well below it keeps it small.

    **Arguments:**

    - `image`:
        The image in real space.
    - `anisotropy_matrix`:
        The matrix `D`.
    - `shape`:
        The real-space shape to Fourier crop to. By default, `image.shape`.
    """
    y_dim, x_dim = image.shape
    # Interpolate at `D⁻¹x`, in index units wrapped into `[0, N)`. The cubic taps at
    # `floor(c) + [-1, 0, 1, 2]` then read from the image wrapped by one pixel below
    # and two above. Products with `D` are elementwise so that XLA fuses them
    coordinate_grid = make_coordinate_grid(image.shape)
    x, y = coordinate_grid[..., 0], coordinate_grid[..., 1]
    inverse = inverse_2x2(anisotropy_matrix)
    y_index = jnp.mod(inverse[1, 0] * x + inverse[1, 1] * y + y_dim // 2, y_dim)
    x_index = jnp.mod(inverse[0, 0] * x + inverse[0, 1] * y + x_dim // 2, x_dim)
    resampled = map_coordinates(
        jnp.pad(image, ((1, 2), (1, 2)), mode="wrap"),
        (y_index + 1, x_index + 1),
        order=3,
        mode="promise_in_bounds",
    )
    n_y, n_x = image.shape if shape is None else shape
    spectrum = fourier_crop_to_shape(
        resampled, (n_y, n_x), outputs_real_space=False, preserve_mean=True
    )
    # Divide out the B-spline's response at `Dᵀk`, for `k` in cycles per pixel of `image`
    frequency_grid = make_frequency_grid((n_y, n_x))
    k_x = frequency_grid[..., 0] * (n_x / x_dim)
    k_y = frequency_grid[..., 1] * (n_y / y_dim)
    q_x = anisotropy_matrix[0, 0] * k_x + anisotropy_matrix[1, 0] * k_y
    q_y = anisotropy_matrix[0, 1] * k_x + anisotropy_matrix[1, 1] * k_y
    response = _bspline_response(q_x) * _bspline_response(q_y)
    return spectrum / response


def _bspline_response(frequency: Float[Array, "..."]) -> Float[Array, "..."]:
    """The fourier response of the cubic B-spline sampled at the integers, at
    `frequency` in cycles per pixel."""
    return 2 / 3 + jnp.cos(2 * jnp.pi * frequency) / 3
