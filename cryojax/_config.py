"""Environmental variables for configuring cryoJAX behavior."""

import os
import warnings


def _get_bool_var(varname: str, default: bool) -> bool:
    """Read an environmental variable and interpret it as a boolean.

    This function is modified from JAX:
    https://github.com/jax-ml/jax/blob/main/jax/_src/config.py.
    """
    val = os.getenv(varname, str(default))
    val = val.lower()
    if val in ("true", "1"):
        return True
    elif val in ("false", "0"):
        return False
    else:
        raise ValueError(
            f"Unrecognized value for `{varname}`. To enable `{varname}`, "
            "set to `true` or `1`. To disable, set to `false` or `0`."
        )


def _get_optional_int_var(varname: str) -> int | None:
    """Read an environmental variable and interpret it as an `int`, or
    `None` if unset."""
    val = os.getenv(varname)
    return None if val is None else int(val)


def _get_str_var(varname: str, default: str, choices: tuple[str, ...]) -> str:
    """Read an environmental variable and interpret it as one of `choices`."""
    val = os.getenv(varname, default)
    if val not in choices:
        raise ValueError(
            f"Unrecognized value for `{varname}`. Got `{varname} = {val}`, "
            f"but must be one of {choices}."
        )
    return val


def _get_optional_str_var(varname: str, choices: tuple[str, ...]) -> str | None:
    """Read an environmental variable and interpret it as one of `choices`, or
    `None` if unset or empty."""
    return _get_str_var(varname, "", choices) if os.getenv(varname) else None


CRYOJAX_ENABLE_CHECKS: bool = _get_bool_var("CRYOJAX_ENABLE_CHECKS", False)
CRYOJAX_ENABLE_TRITON: bool = _get_bool_var(
    "CRYOJAX_ENABLE_TRITON", _get_bool_var("CRYOJAX_ENABLE_PALLAS", False)
)
if "CRYOJAX_ENABLE_PALLAS" in os.environ:
    warnings.warn(
        "`CRYOJAX_ENABLE_PALLAS` is deprecated and will be removed in a future "
        "release. Use `CRYOJAX_ENABLE_TRITON` instead.",
        FutureWarning,
        stacklevel=2,
    )
CRYOJAX_TRITON_BLOCK_SIZE: int | None = _get_optional_int_var("CRYOJAX_TRITON_BLOCK_SIZE")
if CRYOJAX_TRITON_BLOCK_SIZE is None:
    CRYOJAX_TRITON_BLOCK_SIZE = _get_optional_int_var("CRYOJAX_PALLAS_BLOCK_SIZE")
if "CRYOJAX_PALLAS_BLOCK_SIZE" in os.environ:
    warnings.warn(
        "`CRYOJAX_PALLAS_BLOCK_SIZE` is deprecated and will be removed in a future "
        "release. Use `CRYOJAX_TRITON_BLOCK_SIZE` instead.",
        FutureWarning,
        stacklevel=2,
    )
CRYOJAX_FINUFFT_BACKEND: str = _get_str_var(
    "CRYOJAX_FINUFFT_BACKEND", "native", ("native", "jax-finufft")
)
# By cuFINUFFT's `gpu_method` numbers too: "per-point" (1, nupts-driven),
# "tiled-per-point" (2, subproblem-driven) and "tiled-per-cell" (3, output-driven);
# unset or empty is "auto"
_GPU_METHODS = {
    "0": "auto",
    "1": "per-point",
    "2": "tiled-per-point",
    "3": "tiled-per-cell",
}
_scatter_method = _get_optional_str_var(
    "CRYOJAX_SCATTER_METHOD", (*_GPU_METHODS.values(), *_GPU_METHODS)
)
CRYOJAX_SCATTER_METHOD: str = _GPU_METHODS.get(_scatter_method, _scatter_method or "auto")
CRYOJAX_GATHER_METHOD: str = (
    _get_optional_str_var("CRYOJAX_GATHER_METHOD", ("auto", "per-point", "per-cell"))
    or "auto"
)
