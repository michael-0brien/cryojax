# JAX and Equinox tools

Utilities missing from JAX and Equinox that cryoJAX relies on.

## Equinox extensions

### Helpers for filtering

Helpers for [filtering](https://docs.kidger.site/equinox/all-of-equinox/#2-filtering) with `equinox.partition` and `equinox.combine`.

::: cryojax.jax_util.make_filter_spec

### Batched loops

::: cryojax.jax_util.filter_bmap

::: cryojax.jax_util.filter_bscan

### Pytree transforms

??? abstract "`cryojax.jax_util.AbstractPyTreeTransform`"
    ::: cryojax.jax_util.AbstractPyTreeTransform

::: cryojax.jax_util.CustomTransform

::: cryojax.jax_util.StopGradientTransform

::: cryojax.jax_util.resolve_transforms

### Debugging and runtime errors

::: cryojax.jax_util.maybe_error_if


## Extra type hints using `jaxtyping`

::: cryojax.jax_util.NDArrayLike
    options:
        members: false
        show_symbol_type_heading: false

::: cryojax.jax_util.FloatLike
    options:
        members: false
        show_symbol_type_heading: false

::: cryojax.jax_util.ComplexLike
    options:
        members: false
        show_symbol_type_heading: false

::: cryojax.jax_util.InexactLike
    options:
        members: false
        show_symbol_type_heading: false

::: cryojax.jax_util.IntLike
    options:
        members: false
        show_symbol_type_heading: false

::: cryojax.jax_util.BoolLike
    options:
        members: false
        show_symbol_type_heading: false
