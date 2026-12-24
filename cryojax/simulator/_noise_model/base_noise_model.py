"""
Base class for a cryojax distribution.
"""

from abc import abstractmethod

import equinox as eqx
import jax
from jaxtyping import Array, Float, Inexact, PRNGKeyArray

from ...ndimage import AbstractFilter, AbstractMask
from .._detector import AbstractDetector


class AbstractNoiseModel(eqx.Module, strict=True):
    """An image formation model equipped with a noise model."""

    @abstractmethod
    def sample(
        self,
        rng_key: PRNGKeyArray,
        *,
        outputs_real_space: bool = True,
        mask: AbstractMask | None = None,
        filter: AbstractFilter | None = None,
    ) -> Inexact[Array, "y_dim x_dim"]:
        """Sample from the distribution.

        **Arguments:**

        - `rng_key`:
            The RNG key used to sample the noise model.
        - `outputs_real_space`:
            If `True`, return the image in real space.
        - `mask`:
            A mask to apply to the final image.
        - `filter`:
            A filter to apply to the final image.
        """
        raise NotImplementedError

    @abstractmethod
    def compute_signal(
        self,
        *,
        outputs_real_space: bool = True,
        mask: AbstractMask | None = None,
        filter: AbstractFilter | None = None,
    ) -> Inexact[Array, "y_dim x_dim"]:
        """Compute the signal of the image formation model. Arguments as for
        `sample`."""
        raise NotImplementedError


class AbstractLikelihoodNoiseModel(AbstractNoiseModel, strict=True):
    """A noise model equipped with a likelihood."""

    @abstractmethod
    def log_likelihood(
        self,
        observed: Inexact[Array, "y_dim x_dim"],
        *,
        mask: AbstractMask | None = None,
        filter: AbstractFilter | None = None,
    ) -> Float[Array, ""]:
        """Evaluate the log likelihood.

        **Arguments:**

        - `observed`: The observed data.
        - `mask`:
            A mask applied to the simulated image.
        - `filter`:
            A filter applied to the simulated image.
        """
        raise NotImplementedError


class AbstractEmpiricalNoiseModel(AbstractNoiseModel, strict=True):
    """A noise model that tries to empirically model the noise in
    the image. This class is not compatible with detector models.
    """

    def __check_init__(self):
        if _has_detector(self):
            cls_name = self.__class__.__name__
            raise ValueError(
                "Found an `AbstractDetector` class when instantiating "
                f"{cls_name}, but cryoJAX `AbstractEmpiricalNoiseModel`s are "
                "not compatible with detector classes."
            )


def _has_detector(pytree) -> bool:
    is_leaf = lambda x: isinstance(x, AbstractDetector)
    boolean_pytree = jax.tree.map(is_leaf, pytree, is_leaf=is_leaf)
    return jax.tree.reduce(lambda x, y: x or y, boolean_pytree)
