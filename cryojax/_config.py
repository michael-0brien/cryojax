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


# Not public API
CRYOJAX_ENABLE_CHECKS: bool = _get_bool_var("CRYOJAX_ENABLE_CHECKS", False)
# Not public API
CRYOJAX_ENABLE_GPU_KERNELS: bool = _get_bool_var(
    "CRYOJAX_ENABLE_GPU_KERNELS", _get_bool_var("CRYOJAX_ENABLE_PALLAS", False)
)
if "CRYOJAX_ENABLE_PALLAS" in os.environ:
    warnings.warn(
        "`CRYOJAX_ENABLE_PALLAS` is deprecated and will be removed in a future "
        "release. Use `CRYOJAX_ENABLE_GPU_KERNELS` instead.",
        FutureWarning,
        stacklevel=2,
    )
# Not public API
CRYOJAX_GPU_BLOCK_SIZE: int | None = _get_optional_int_var("CRYOJAX_GPU_BLOCK_SIZE")
# Not public API
CRYOJAX_FINUFFT_BACKEND: str = _get_str_var(
    "CRYOJAX_FINUFFT_BACKEND", "native", ("native", "jax-finufft")
)
# Not public API. Also FINUFFT's `gpu_method` numbers; 0 (auto) is as unset
_GPU_METHODS = {"0": None, "1": "nupts-driven", "2": "subprob"}
CRYOJAX_SPREAD_METHOD: str | None = _get_optional_str_var(
    "CRYOJAX_SPREAD_METHOD", ("nupts-driven", "subprob", *_GPU_METHODS)
)
CRYOJAX_SPREAD_METHOD = _GPU_METHODS.get(CRYOJAX_SPREAD_METHOD, CRYOJAX_SPREAD_METHOD)
