"""
A uniform, hierarchical grid on SO3.
"""

from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from ..jax_util import NDArrayLike
from ._lie_group import SO3


class SO3Grid(eqx.Module, strict=True):
    r"""A uniform grid of $72 \cdot 8^{\textrm{order}}$ rotations on SO3, refining
    hierarchically with its order.

    The grid is the product of a HEALPix grid on the sphere $S^2$, at
    $N_{\textrm{side}} = 2^{\textrm{order}}$ in nested numbering, with
    $6 \cdot 2^{\textrm{order}}$ evenly spaced angles on the circle $S^1$
    (Yershova et al. 2010). Rotation `index` pairs the HEALPix pixel
    `index // (6 * 2**order)`, whose centre has colatitude $\theta$ and longitude
    $\phi$, with the angle $\gamma$ of `index % (6 * 2**order)`. It is the rotation
    $R_z(\phi) R_y(\theta) R_z(\gamma - \phi)$, carrying the $z$ axis to the pixel
    centre after an in-plane rotation by $\gamma$.

    The grid and its hierarchy are ported from `cryodrgn`
    ([Zhong et al. 2021](https://www.nature.com/articles/s41592-020-01049-4)), and
    its HEALPix routines from `healpix_cxx`
    ([Górski et al. 2005](https://iopscience.iop.org/article/10.1086/427976)).
    Where `cryodrgn` searches a fixed window of angles on $S^1$ about the query's
    own, the searches here centre each pixel's window on its angle nearest the
    query, which keeps them exact near $\theta = \pi$, where that angle changes
    quickly from pixel to pixel.

    *Reference*:

    Yershova, Jain, LaValle and Mitchell, "Generating uniform incremental grids on
    SO(3) using the Hopf fibration", *The International Journal of Robotics
    Research* 29(7), 2010.
    """

    order: int = eqx.field(static=True)

    def __init__(self, order: int):
        """**Arguments:**

        - `order`:
            The grid's order, which sets $72 \\cdot 8^{\\textrm{order}}$ rotations.
            At most 8, or 15 with 64-bit integers enabled.
        """
        max_order = 15 if jnp.asarray(0).dtype == jnp.int64 else 8
        if not isinstance(order, int) or not 0 <= order <= max_order:
            raise ValueError(
                f"`SO3Grid(order=...)` must be an integer in [0, {max_order}]. "
                f"Got {order}."
            )
        self.order = order

    @property
    def n_rotations(self) -> int:
        """The number of rotations in the grid."""
        return 72 * 8**self.order

    def rotations_at(self, indices: Int[NDArrayLike, "..."] | None = None) -> SO3:
        """The rotations at grid indices.

        **Arguments:**

        - `indices`:
            Grid indices, each in `[0, n_rotations)`. By default, every index.

        **Returns:**

        The rotations, batched with the shape of `indices`.
        """
        if indices is None:
            indices = jnp.arange(self.n_rotations)
        indices = jnp.asarray(indices, dtype=int)
        return SO3(_compute_quaternions(indices, self.order))

    def nearest_neighbors(
        self, indices: Int[NDArrayLike, "..."], n: int
    ) -> Int[Array, "... n"]:
        """The `n` nearest grid rotations to each grid index at the same order,
        excluding the rotation itself.

        **Arguments:**

        - `indices`:
            Grid indices, each in `[0, n_rotations)`.
        - `n`:
            The number of neighbors, at most 26.

        **Returns:**

        The neighbors' grid indices, of shape `(*indices.shape, n)`, nearest first.
        """
        _check_n(n, _MAX_NEIGHBORS, "nearest_neighbors")
        indices = jnp.asarray(indices, dtype=int)
        wxyz = _compute_quaternions(indices, self.order)
        pixels = _compute_disk_pixels(
            indices // _n_s1(self.order), _NEIGHBOR_RINGS, self.order
        )
        candidates = _compute_candidates(wxyz, pixels, _NEIGHBOR_HALF_WIDTH, self.order)
        is_valid = (candidates >= 0) & (candidates != indices[..., None])
        return _select_nearest(wxyz, candidates, is_valid, self.order, n)

    def nearest_children(
        self, indices: Int[NDArrayLike, "..."], n: int
    ) -> tuple[Self, Int[Array, "... n"]]:
        """The `n` nearest rotations at the next order to each grid index, on the
        four HEALPix pixels that subdivide its pixel.

        **Arguments:**

        - `indices`:
            Grid indices, each in `[0, n_rotations)`.
        - `n`:
            The number of children, at most 16.

        **Returns:**

        The grid at the next order, and the children's indices on it, of shape
        `(*indices.shape, n)`, nearest first.
        """
        _check_n(n, _MAX_CHILDREN, "nearest_children")
        finer_grid = type(self)(self.order + 1)
        indices = jnp.asarray(indices, dtype=int)
        wxyz = _compute_quaternions(indices, self.order)
        pixels = 4 * (indices // _n_s1(self.order))[..., None] + jnp.arange(4)
        candidates = _compute_candidates(
            wxyz, pixels, _CHILD_HALF_WIDTH, finer_grid.order
        )
        children = _select_nearest(wxyz, candidates, candidates >= 0, finer_grid.order, n)
        return finer_grid, children

    def nearest_index(self, rotations: SO3) -> Int[Array, "..."]:
        """The grid index nearest to each rotation.

        **Arguments:**

        - `rotations`:
            The rotations, with any batch shape.

        **Returns:**

        The nearest grid indices, with the batch shape of `rotations`.
        """
        rotations = rotations.normalize()
        wxyz = rotations.parameters
        z_axis = rotations.apply(jnp.asarray([0.0, 0.0, 1.0]))
        pixels = _compute_disk_pixels(
            _directions_to_pixels(z_axis, self.order), _INDEX_RINGS, self.order
        )
        candidates = _compute_candidates(wxyz, pixels, _INDEX_HALF_WIDTH, self.order)
        return _select_nearest(wxyz, candidates, candidates >= 0, self.order, 1)[..., 0]


# Candidate searches, set against an exhaustive search at orders 0 to 3: the
# rings of HEALPix neighbors and the half-width of the window of angles on S1
# around each pixel's nearest angle, and the largest `n` they return exactly
_NEIGHBOR_RINGS = 2
_NEIGHBOR_HALF_WIDTH = 2
_MAX_NEIGHBORS = 26
_CHILD_HALF_WIDTH = 2
_MAX_CHILDREN = 16
_INDEX_RINGS = 1
_INDEX_HALF_WIDTH = 1


def _check_n(n: int, max_n: int, name: str):
    if not isinstance(n, int) or not 1 <= n <= max_n:
        raise ValueError(
            f"`SO3Grid.{name}(..., n=...)` must be an integer in [1, {max_n}]. Got {n}."
        )


def _n_s1(order: int) -> int:
    return 6 * 2**order


def _compute_disk_pixels(
    pixels: Int[Array, "..."], n_rings: int, order: int
) -> Int[Array, "... p"]:
    """Pixels and their HEALPix neighbors out to `n_rings`; `-1` pads repeats and
    missing neighbors."""
    disk = pixels[..., None]
    for _ in range(n_rings):
        neighbors = _compute_neighbor_pixels(jnp.maximum(disk, 0), order)
        neighbors = jnp.where(disk[..., None] < 0, -1, neighbors)
        disk = _mask_repeats(
            jnp.concatenate([disk, neighbors.reshape(*disk.shape[:-1], -1)], axis=-1)
        )
    return disk


def _compute_candidates(
    wxyz: Float[Array, "... 4"],
    pixels: Int[Array, "... p"],
    half_width: int,
    order: int,
) -> Int[Array, "... c"]:
    """The grid rotations on each pixel at the `2 * half_width + 1` angles on S1
    nearest to its best angle for `wxyz`; `-1` pads repeats and missing pixels.

    On a pixel whose tilt is `t`, `|<t q_z(gamma), q>|` is largest at the twist
    `gamma` of `t^-1 q` about z and falls off with distance from it, so these are
    the pixel's nearest rotations to `wxyz`.
    """
    n_s1 = _n_s1(order)
    tilt = _compute_tilt_quaternions(jnp.maximum(pixels, 0), order)
    a, b, c = tilt[..., 0], tilt[..., 1], tilt[..., 2]
    w, x, y, z = (wxyz[..., None, i] for i in range(4))
    twist = 2.0 * jnp.arctan2(a * z - b * y + c * x, a * w + b * x + c * y)
    nearest = jnp.round(twist / (2.0 * jnp.pi / n_s1) - 0.5).astype(int)
    angles = (nearest[..., None] + jnp.arange(-half_width, half_width + 1)) % n_s1
    candidates = pixels[..., None] * n_s1 + angles
    candidates = jnp.where(pixels[..., None] < 0, -1, candidates)
    return _mask_repeats(candidates.reshape(*candidates.shape[:-2], -1))


def _mask_repeats(indices: Int[Array, "... k"]) -> Int[Array, "... k"]:
    """`indices` sorted, with repeats replaced by `-1`."""
    indices = jnp.sort(indices, axis=-1)
    is_repeat = jnp.concatenate(
        [
            jnp.zeros((*indices.shape[:-1], 1), dtype=bool),
            indices[..., 1:] == indices[..., :-1],
        ],
        axis=-1,
    )
    return jnp.where(is_repeat, -1, indices)


def _select_nearest(
    wxyz: Float[Array, "... 4"],
    candidates: Int[Array, "... c"],
    is_valid: Bool[Array, "... c"],
    order: int,
    n: int,
) -> Int[Array, "... n"]:
    """The `n` candidates nearest to `wxyz`, nearest first.

    Ranked by `|<q, p>|`, which decreases with the geodesic distance and is the
    same for `p` and `-p`.
    """
    candidate_wxyz = _compute_quaternions(jnp.maximum(candidates, 0), order)
    similarity = jnp.abs(jnp.sum(candidate_wxyz * wxyz[..., None, :], axis=-1))
    similarity = jnp.where(is_valid, similarity, -jnp.inf)
    _, nearest = jax.lax.top_k(similarity, n)
    return jnp.take_along_axis(candidates, nearest, axis=-1)


def _compute_tilt_quaternions(
    pixels: Int[Array, "..."], order: int
) -> Float[Array, "... 4"]:
    """The quaternions of the rotations carrying the z axis to pixel centres,
    about the axis perpendicular to both."""
    one_minus_z, one_plus_z, phi = _compute_pixel_centers(pixels, order)
    sin_half_theta = jnp.sqrt(0.5 * one_minus_z)
    return jnp.stack(
        [
            jnp.sqrt(0.5 * one_plus_z),
            -sin_half_theta * jnp.sin(phi),
            sin_half_theta * jnp.cos(phi),
            jnp.zeros_like(phi),
        ],
        axis=-1,
    )


def _compute_quaternions(indices: Int[Array, "..."], order: int) -> Float[Array, "... 4"]:
    """The quaternions of grid indices, the tilt of their pixel after the
    rotation about z by their angle."""
    n_s1 = _n_s1(order)
    tilt = _compute_tilt_quaternions(indices // n_s1, order)
    half_gamma = 0.5 * (indices % n_s1 + 0.5) * (2.0 * jnp.pi / n_s1)
    zero = jnp.zeros_like(half_gamma)
    in_plane = jnp.stack([jnp.cos(half_gamma), zero, zero, jnp.sin(half_gamma)], axis=-1)
    return (SO3(tilt) @ SO3(in_plane)).parameters


# HEALPix in nested numbering, ported from `healpix_cxx` (`healpix_base.cc` and
# `healpix_tables.cc`, GPL-2.0-or-later).

_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7])
_NB_XOFFSET = np.array([-1, -1, 0, 1, 1, 1, 0, -1])
_NB_YOFFSET = np.array([0, 1, 1, 1, 0, -1, -1, -1])
_NB_FACEARRAY = np.array(
    [
        [8, 9, 10, 11, -1, -1, -1, -1, 10, 11, 8, 9],  # S
        [5, 6, 7, 4, 8, 9, 10, 11, 9, 10, 11, 8],  # SE
        [-1, -1, -1, -1, 5, 6, 7, 4, -1, -1, -1, -1],  # E
        [4, 5, 6, 7, 11, 8, 9, 10, 11, 8, 9, 10],  # SW
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],  # center
        [1, 2, 3, 0, 0, 1, 2, 3, 5, 6, 7, 4],  # NE
        [-1, -1, -1, -1, 7, 4, 5, 6, -1, -1, -1, -1],  # W
        [3, 0, 1, 2, 3, 0, 1, 2, 4, 5, 6, 7],  # NW
        [2, 3, 0, 1, -1, -1, -1, -1, 0, 1, 2, 3],  # N
    ]
)
_NB_SWAPARRAY = np.array(
    [
        [0, 0, 3],  # S
        [0, 0, 6],  # SE
        [0, 0, 0],  # E
        [0, 0, 5],  # SW
        [0, 0, 0],  # center
        [5, 0, 0],  # NE
        [0, 0, 0],  # W
        [6, 0, 0],  # NW
        [3, 0, 0],  # N
    ]
)


def _compress_bits(v: Int[Array, "..."], order: int) -> Int[Array, "..."]:
    """The even bits of `v`, packed together."""
    out = jnp.zeros_like(v)
    for b in range(order):
        out = out | (((v >> (2 * b)) & 1) << b)
    return out


def _spread_bits(v: Int[Array, "..."], order: int) -> Int[Array, "..."]:
    """The bits of `v`, spread onto the even bits."""
    out = jnp.zeros_like(v)
    for b in range(order):
        out = out | (((v >> b) & 1) << (2 * b))
    return out


def _pixel_to_xyf(pixels: Int[Array, "..."], order: int):
    face = pixels >> (2 * order)
    face_pixels = pixels & (4**order - 1)
    return (
        _compress_bits(face_pixels, order),
        _compress_bits(face_pixels >> 1, order),
        face,
    )


def _xyf_to_pixel(x, y, face, order: int) -> Int[Array, "..."]:
    return (face << (2 * order)) + _spread_bits(x, order) + (_spread_bits(y, order) << 1)


def _compute_pixel_centers(pixels: Int[Array, "..."], order: int):
    """`(1 - z, 1 + z, phi)` of HEALPix pixel centres, `z = cos(theta)`.

    From `T_Healpix_Base::pix2loc`, returning `1 - z` and `1 + z` in place of its
    `sin(theta)` near the poles, which they keep as precise.
    """
    nside = 2**order
    x, y, face = _pixel_to_xyf(pixels, order)
    jr = (jnp.asarray(_JRLL)[face] << order) - x - y - 1
    is_north, is_south = jr < nside, jr > 3 * nside
    nr = jnp.where(is_north, jr, jnp.where(is_south, 4 * nside - jr, nside))
    fact2 = 4.0 / (12 * nside**2)
    fact1 = 2 * nside * fact2
    tmp = (nr * nr) * fact2
    z = (2 * nside - jr) * fact1
    one_minus_z = jnp.where(is_north, tmp, jnp.where(is_south, 2.0 - tmp, 1.0 - z))
    one_plus_z = jnp.where(is_north, 2.0 - tmp, jnp.where(is_south, tmp, 1.0 + z))
    t = jnp.asarray(_JPLL)[face] * nr + x - y
    t = jnp.where(t < 0, t + 8 * nr, t)
    phi = jnp.where(
        nr == nside,
        0.75 * (0.5 * jnp.pi) * t * fact1,
        (0.5 * (0.5 * jnp.pi) * t) / nr,
    )
    return one_minus_z, one_plus_z, phi


def _directions_to_pixels(
    directions: Float[Array, "... 3"], order: int
) -> Int[Array, "..."]:
    """The HEALPix pixels containing unit vectors, from `T_Healpix_Base::loc2pix`."""
    nside = 2**order
    z = directions[..., 2]
    sin_theta = jnp.hypot(directions[..., 0], directions[..., 1])
    phi = jnp.arctan2(directions[..., 1], directions[..., 0])
    za = jnp.abs(z)
    tt = jnp.mod(phi / (0.5 * jnp.pi), 4.0)
    # Equatorial region
    temp1 = nside * (0.5 + tt)
    temp2 = nside * (z * 0.75)
    jp = jnp.floor(temp1 - temp2).astype(int)
    jm = jnp.floor(temp1 + temp2).astype(int)
    ifp, ifm = jp >> order, jm >> order
    face_equator = jnp.where(ifp == ifm, ifp | 4, jnp.where(ifp < ifm, ifp, ifm + 8))
    x_equator = jm & (nside - 1)
    y_equator = nside - (jp & (nside - 1)) - 1
    # Polar caps
    ntt = jnp.minimum(3, jnp.floor(tt).astype(int))
    tp = tt - ntt
    tmp = jnp.where(
        za < 0.99,
        nside * jnp.sqrt(3.0 * (1.0 - za)),
        nside * sin_theta / jnp.sqrt((1.0 + za) / 3.0),
    )
    jp_polar = jnp.minimum(jnp.floor(tp * tmp).astype(int), nside - 1)
    jm_polar = jnp.minimum(jnp.floor((1.0 - tp) * tmp).astype(int), nside - 1)
    is_north = z >= 0
    x_polar = jnp.where(is_north, nside - jm_polar - 1, jp_polar)
    y_polar = jnp.where(is_north, nside - jp_polar - 1, jm_polar)
    face_polar = jnp.where(is_north, ntt, ntt + 8)
    is_equator = za <= 2.0 / 3.0
    return _xyf_to_pixel(
        jnp.where(is_equator, x_equator, x_polar),
        jnp.where(is_equator, y_equator, y_polar),
        jnp.where(is_equator, face_equator, face_polar),
        order,
    )


def _compute_neighbor_pixels(
    pixels: Int[Array, "..."], order: int
) -> Int[Array, "... 8"]:
    """The 8 HEALPix neighbors of pixels, `-1` where there are only 7, from
    `T_Healpix_Base::neighbors`."""
    nside = 2**order
    x, y, face = _pixel_to_xyf(pixels, order)
    x = x[..., None] + jnp.asarray(_NB_XOFFSET)
    y = y[..., None] + jnp.asarray(_NB_YOFFSET)
    neighbor_number = (
        4
        + jnp.where(x < 0, -1, jnp.where(x >= nside, 1, 0))
        + jnp.where(y < 0, -3, jnp.where(y >= nside, 3, 0))
    )
    x = jnp.where(x < 0, x + nside, jnp.where(x >= nside, x - nside, x))
    y = jnp.where(y < 0, y + nside, jnp.where(y >= nside, y - nside, y))
    face = face[..., None]
    neighbor_face = jnp.asarray(_NB_FACEARRAY)[neighbor_number, face]
    bits = jnp.asarray(_NB_SWAPARRAY)[neighbor_number, face >> 2]
    x = jnp.where(bits & 1, nside - x - 1, x)
    y = jnp.where(bits & 2, nside - y - 1, y)
    x, y = jnp.where(bits & 4, y, x), jnp.where(bits & 4, x, y)
    pixels = _xyf_to_pixel(x, y, jnp.maximum(neighbor_face, 0), order)
    return jnp.where(neighbor_face >= 0, pixels, -1)
