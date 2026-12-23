from collections.abc import Callable
from typing import TypeVar

import equinox as eqx
from jaxtyping import ArrayLike, Bool

from .._config import CRYOJAX_ENABLE_CHECKS


T = TypeVar("T")


def maybe_error_if(x: T, pred_fn: Callable[[T], Bool[ArrayLike, "..."]], msg: str) -> T:
    """[`equinox.error_if`](https://docs.kidger.site/equinox/api/errors/#equinox.error_if)
    with `pred = pred_fn(x)`, if the environment variable `CRYOJAX_ENABLE_CHECKS`
    is true; otherwise the identity, and `pred_fn` is never called.

    Checks are off by default, as they can slow down GPU code.
    """
    if CRYOJAX_ENABLE_CHECKS:
        return eqx.error_if(x, pred_fn(x), msg)
    else:
        return x
