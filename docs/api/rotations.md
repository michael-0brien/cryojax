# Rotations in cryo-EM

`cryojax.rotations` implements an engine and utility functions for rotations in cryo-EM.

## Representing rotations

The engine for handling rotations in cryoJAX is the `cryojax.rotations.SO3` class. This is based on the implementation in the package [`jaxlie`](https://github.com/brentyi/jaxlie).

??? abstract "`cryojax.rotations.AbstractRotation`"
    ::: cryojax.rotations.AbstractRotation

??? abstract "`cryojax.rotations.AbstractMatrixLieGroup`"
    ::: cryojax.rotations.AbstractMatrixLieGroup

::: cryojax.rotations.SO3
        options:
            extra:
                developer: [parameters]

::: cryojax.rotations.SO2
        options:
            extra:
                developer: [parameters]

## Representing rigid-body transformations

::: cryojax.rotations.SE3
        options:
            extra:
                developer: [parameters]

::: cryojax.rotations.SE2
        options:
            extra:
                developer: [parameters]


## Grids of rotations

::: cryojax.rotations.SO3Grid

## Utilities for converting between angular parametrizations

::: cryojax.rotations.convert_quaternion_to_euler_angles
