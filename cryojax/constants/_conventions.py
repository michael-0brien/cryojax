import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from .._internal import leaf_asarray
from ..jax_util import NDArrayLike


def b_factor_to_variance(
    b_factor: Float[NDArrayLike, "..."] | float,
) -> Float[Array, "..."]:
    """Convert the B-factor of a gaussian to its variance,
    $\\sigma^2 = B / (8 \\pi^2)$.

    **Arguments:**

    - `b_factor`:
        The B-factor of the gaussian.

    **Returns:**

    The variance.
    """
    return leaf_asarray(b_factor / (8 * np.pi**2), dtype=float)


def variance_to_b_factor(
    variance: Float[NDArrayLike, "..."] | float,
) -> Float[Array, "..."]:
    """Convert the variance of a gaussian to its B-factor,
    $B = 8 \\pi^2 \\sigma^2$.

    **Arguments:**

    - `variance`:
        The variance of the gaussian.

    **Returns:**

    The B-factor.
    """
    return jnp.asarray((8 * np.pi**2) * variance)
