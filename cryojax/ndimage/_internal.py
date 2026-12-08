"""
Helpers shared by the radial averages and the Fourier correlations.
"""

import jax.numpy as jnp


def radial_digitize(radial_grid, bins):
    """Each element's bin: `i` for `bins[i - 1] < r <= bins[i]`, `bins.size` past the
    last bin. Unrolled: the default scan is ~5x slower on large grids.
    """
    return jnp.digitize(radial_grid, bins, right=True, method="scan_unrolled")


def bincount(indices, weights=None, *, length):
    """`jnp.bincount` into interleaved copies of the bins, summed after: a single copy
    serialises every GPU thread on a few bins, and one float32 sum per bin loses
    precision as it fills. As many copies as elements per bin, up to 1024, past which
    the contention is gone. `weights` may have trailing axes, each summed per bin: one
    index per row.
    """
    copies = max(1, min(1024, indices.size // length))
    lane = jnp.arange(indices.size, dtype=indices.dtype) % copies
    # Out-of-range indices are dropped, as `jnp.bincount` drops them.
    index = jnp.where(indices < length, lane * length + indices, copies * length)
    if weights is None or weights.ndim == 1:
        counts = jnp.bincount(index, weights=weights, length=copies * length)
    else:
        counts = jnp.zeros((copies * length, *weights.shape[1:]), weights.dtype)
        counts = counts.at[index].add(weights, mode="drop")
    return counts.reshape(copies, length, *counts.shape[1:]).sum(axis=0)
