"""Private helpers shared by the simulator's submodules."""

from typing import TYPE_CHECKING

import jax.numpy as jnp
from jaxtyping import Array, Float


# Annotations only: `_image_config` and `_volume` import this module
if TYPE_CHECKING:
    from ._image_config import AbstractImageConfig
    from ._volume import AbstractVolumeIntegrator


def inverse_2x2(matrix: Float[Array, "2 2"]) -> Float[Array, "2 2"]:
    """The inverse of a 2x2 matrix, by its adjugate."""
    a, b = matrix[..., 0, 0], matrix[..., 0, 1]
    c, d = matrix[..., 1, 0], matrix[..., 1, 1]
    adjugate = jnp.stack(
        [jnp.stack([d, -b], axis=-1), jnp.stack([-c, a], axis=-1)], axis=-2
    )
    return adjugate / (a * d - b * c)[..., None, None]


def check_anisotropy_supported(
    volume_integrator: "AbstractVolumeIntegrator", image_config: "AbstractImageConfig"
) -> None:
    if image_config.is_anisotropic and not volume_integrator.supports_anisotropy:
        raise NotImplementedError(
            f"`{type(volume_integrator).__name__}` does not support an anisotropic "
            "magnification. Use a volume integrator that supports it, e.g. "
            "`GaussianMixtureProjection` or `FourierSliceExtraction`, or an image "
            "configuration without anisotropy."
        )
