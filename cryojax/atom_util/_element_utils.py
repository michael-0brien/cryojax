from typing import TypeVar

import jax
import numpy as np
from jaxtyping import Int, PyTree


T = TypeVar("T")


def split_atoms_by_element(
    atomic_numbers: Int[np.ndarray, " _"],
    atom_pytree: PyTree[np.ndarray, "T"],
    atom_axis: int = 0,
) -> tuple[PyTree[tuple[np.ndarray, ...], "T"], Int[np.ndarray, " _"]]:
    """Split a pytree of per-atom arrays by element.

    **Arguments:**

    - `atomic_numbers`:
        Atomic numbers as a numpy arrays.
    - `atom_pytree`:
        A pytree of numpy arrays,
    - `atom_axis`:
        The axis representing the atom index. Leading axes
        are assumed to be batched axes.

    **Returns:**

    The split pytree, where each array becomes a tuple with one entry per
    element, and the sorted unique atomic numbers.
    """
    unique_atomic_numbers = np.unique(atomic_numbers)
    split_pytree = jax.tree.map(
        lambda x: tuple(
            np.take(x, np.where(atomic_numbers == id)[0], axis=atom_axis)
            for id in unique_atomic_numbers
        ),
        atom_pytree,
    )
    return split_pytree, unique_atomic_numbers
