"""Tests for `cryojax.rotations.SO3Grid`.

The grid is checked against the HEALPix base pixels and its documented Euler
form, and its searches against an exhaustive search over the grid.
"""

import cryojax.simulator as cxs
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cryojax.rotations import SO3, SO3Grid


def _all_quaternions(grid):
    return grid.rotations_at().wxyz


def _similarities(wxyz, grid, indices):
    """`|<q, p>|`, which decreases with geodesic distance."""
    other = grid.rotations_at(indices).wxyz
    return jnp.abs(jnp.sum(other * wxyz[..., None, :], axis=-1))


def _exhaustive_similarities(wxyz, all_wxyz, n, exclude=None):
    similarity = jnp.abs(wxyz @ all_wxyz.T)
    if exclude is not None:
        similarity = similarity.at[jnp.arange(len(exclude)), exclude].set(-jnp.inf)
    return jax.lax.top_k(similarity, n)[0]


@pytest.mark.parametrize("order", [0, 1, 2])
def test_n_rotations(order):
    grid = SO3Grid(order)
    assert grid.n_rotations == 72 * 8**order
    assert _all_quaternions(grid).shape == (grid.n_rotations, 4)


def test_rotations_at_defaults_to_every_index():
    grid = SO3Grid(1)
    np.testing.assert_array_equal(
        grid.rotations_at().wxyz, grid.rotations_at(jnp.arange(grid.n_rotations)).wxyz
    )


@pytest.mark.parametrize("order", [-1, 1.0, 16])
def test_invalid_order_raises(order):
    with pytest.raises(ValueError):
        SO3Grid(order)


def test_invalid_n_raises():
    grid = SO3Grid(1)
    for n in (0, 27):
        with pytest.raises(ValueError):
            grid.nearest_neighbors(0, n)
    with pytest.raises(ValueError):
        grid.nearest_children(0, 17)


def test_order_zero_is_the_healpix_base_pixels_times_six_angles():
    # The 12 HEALPix base pixel centres, as `(z, phi)`
    z = np.repeat([2.0 / 3.0, 0.0, -2.0 / 3.0], 4)
    polar_phi, equatorial_phi = (
        np.pi / 4 + np.arange(4) * np.pi / 2,
        np.arange(4) * np.pi / 2,
    )
    phi = np.concatenate([polar_phi, equatorial_phi, polar_phi])
    gamma = (np.arange(6) + 0.5) * np.pi / 3
    theta, phi, gamma = (
        np.repeat(np.arccos(z), 6),
        np.repeat(phi, 6),
        np.tile(gamma, 12),
    )
    pose = cxs.EulerAnglePose(
        phi_angle=np.rad2deg(gamma - phi),
        theta_angle=np.rad2deg(theta),
        psi_angle=np.rad2deg(phi),
    )
    rotations = SO3Grid(0).rotations_at(jnp.arange(72))
    np.testing.assert_allclose(
        rotations.as_matrix(), pose.rotation.as_matrix(), atol=1e-12
    )
    # ... each carrying the z axis to its pixel centre
    np.testing.assert_allclose(
        rotations.apply(jnp.asarray([0.0, 0.0, 1.0])),
        np.stack(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
            axis=-1,
        ),
        atol=1e-12,
    )


@pytest.mark.parametrize("order", [1, 2])
def test_grid_is_uniform(order):
    grid = SO3Grid(order)
    wxyz = _all_quaternions(grid)
    similarity = jnp.abs(wxyz @ wxyz.T) - 2.0 * jnp.eye(grid.n_rotations)
    nearest = jnp.rad2deg(2.0 * jnp.arccos(jnp.clip(similarity.max(axis=-1), -1, 1)))
    spacing = 60.0 / 2**order  # the spacing of the angles on S1
    assert float(nearest.max()) <= spacing + 1e-9
    assert float(nearest.min()) >= 0.8 * spacing
    # The first moment of a uniform distribution on SO3 vanishes
    np.testing.assert_allclose(
        grid.rotations_at().as_matrix().mean(axis=0),
        np.zeros((3, 3)),
        atol=1e-12,
    )


@pytest.mark.parametrize("order", [0, 1, 2])
def test_nearest_neighbors_matches_exhaustive_search(order):
    grid = SO3Grid(order)
    indices = jnp.arange(grid.n_rotations)
    wxyz = _all_quaternions(grid)
    neighbors = grid.nearest_neighbors(indices, 26)
    assert neighbors.shape == (grid.n_rotations, 26)
    assert not bool(jnp.any(neighbors == indices[:, None]))
    np.testing.assert_allclose(
        _similarities(wxyz, grid, neighbors),
        _exhaustive_similarities(wxyz, wxyz, 26, exclude=indices),
        atol=1e-12,
    )


@pytest.mark.parametrize("order", [0, 1, 2])
def test_nearest_children_matches_exhaustive_search_on_child_pixels(order):
    grid = SO3Grid(order)
    indices = jnp.arange(grid.n_rotations)
    finer_grid, children = grid.nearest_children(indices, 16)
    assert isinstance(finer_grid, SO3Grid) and finer_grid.order == order + 1
    n_s1, finer_n_s1 = 6 * 2**order, 6 * 2 ** (order + 1)
    # On the four pixels subdividing the parent's pixel
    np.testing.assert_array_equal(
        children // finer_n_s1 // 4,
        np.broadcast_to((indices // n_s1)[:, None], (len(indices), 16)),
    )
    pixels = 4 * (indices // n_s1)[:, None] + jnp.arange(4)
    on_child_pixels = (pixels[:, :, None] * finer_n_s1 + jnp.arange(finer_n_s1)).reshape(
        len(indices), -1
    )
    wxyz = _all_quaternions(grid)
    expected = jax.lax.top_k(_similarities(wxyz, finer_grid, on_child_pixels), 16)[0]
    found = _similarities(wxyz, finer_grid, children)
    np.testing.assert_allclose(found, expected, atol=1e-12)
    # The nearest four are the nearest on the whole finer grid
    np.testing.assert_allclose(
        found[:, :4],
        _exhaustive_similarities(wxyz, _all_quaternions(finer_grid), 4),
        atol=1e-12,
    )


@pytest.mark.parametrize("order", [0, 1, 2])
def test_nearest_index_inverts_rotations_at(order):
    grid = SO3Grid(order)
    indices = jnp.arange(grid.n_rotations)
    wxyz = _all_quaternions(grid)
    np.testing.assert_array_equal(grid.nearest_index(SO3(wxyz)), indices)
    np.testing.assert_array_equal(grid.nearest_index(SO3(-wxyz)), indices)


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_nearest_index_matches_exhaustive_search(order):
    grid = SO3Grid(order)
    keys = jax.random.split(jax.random.PRNGKey(order), 2000)
    wxyz = jax.vmap(lambda key: SO3.sample_uniform(key).wxyz)(keys)
    found = grid.nearest_index(SO3(wxyz))
    np.testing.assert_allclose(
        _similarities(wxyz, grid, found[:, None])[:, 0],
        _exhaustive_similarities(wxyz, _all_quaternions(grid), 1)[:, 0],
        atol=1e-12,
    )


def test_methods_are_batched_and_jit_compatible():
    grid = SO3Grid(2)
    indices = jax.random.randint(jax.random.PRNGKey(0), (3, 5), 0, grid.n_rotations)
    rotations = grid.rotations_at(indices)
    assert rotations.wxyz.shape == (3, 5, 4)
    neighbors = grid.nearest_neighbors(indices, 8)
    finer_grid, children = grid.nearest_children(indices, 8)
    assert neighbors.shape == children.shape == (3, 5, 8)
    # Equidistant rotations may swap places at round-off, so compare as sets
    np.testing.assert_array_equal(
        jnp.sort(neighbors, axis=-1),
        jnp.sort(jax.vmap(lambda i: grid.nearest_neighbors(i, 8))(indices), axis=-1),
    )
    np.testing.assert_array_equal(
        jnp.sort(
            eqx.filter_jit(lambda g, i: g.nearest_children(i, 8)[1])(grid, indices),
            axis=-1,
        ),
        jnp.sort(children, axis=-1),
    )
    np.testing.assert_array_equal(
        eqx.filter_jit(lambda g, r: g.nearest_index(r))(grid, rotations), indices
    )


def test_hierarchical_search_finds_the_nearest_rotation():
    """A coarse-to-fine search, keeping the 8 best at each order, ends at the
    rotation `nearest_index` finds on the finest grid."""
    target = SO3.sample_uniform(jax.random.PRNGKey(1))
    grid = SO3Grid(1)
    indices = jax.lax.top_k(
        _similarities(target.wxyz, grid, jnp.arange(grid.n_rotations)), 8
    )[1]
    for _ in range(3):
        grid, children = grid.nearest_children(indices, 8)
        children = children.reshape(-1)
        best = jax.lax.top_k(_similarities(target.wxyz, grid, children), 8)[1]
        indices = children[best]
    assert grid.order == 4
    assert int(indices[0]) == int(grid.nearest_index(target))
