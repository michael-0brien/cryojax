"""Tests for `cryojax.rotations.SO3`, `SO2`, `SE3` and `SE2`.

The batched compute logic is validated against the ground truth of mapping the
unbatched implementation with `equinox.filter_vmap`, and standard group axioms
(identity, inverse, matrix round-trips) are checked as well. `SE3.exp` and
`SE2.exp` are checked against the matrix exponential of the twist.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cryojax.rotations import SE2, SE3, SO2, SO3
from jax.scipy.linalg import expm


BATCH = 7


def _random_quaternions(key, shape=(BATCH,)):
    q = jax.random.normal(key, (*shape, 4))
    return q / jnp.linalg.norm(q, axis=-1, keepdims=True)


def _random_unit_complex(key, shape=(BATCH,)):
    theta = jax.random.uniform(key, shape, minval=0.0, maxval=2 * jnp.pi)
    return jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=-1)


# ----------------------------------------------------------------------------
# Backend preservation (the `leaf_asarray` convention)
# ----------------------------------------------------------------------------


def test_so3_preserves_numpy_backend():
    R = SO3(np.array([1.0, 0.0, 0.0, 0.0]))
    assert isinstance(R.wxyz, np.ndarray)  # host-resident, not moved to device
    # ... but compute methods still return JAX arrays
    assert isinstance(R.as_matrix(), jax.Array)


def test_so2_preserves_numpy_backend():
    S = SO2(np.array([1.0, 0.0]))
    assert isinstance(S.unit_complex, np.ndarray)
    assert isinstance(S.as_matrix(), jax.Array)


def test_so3_python_scalar_sequence_is_host():
    R = SO3([1.0, 0.0, 0.0, 0.0])
    assert isinstance(R.wxyz, np.ndarray)


# ----------------------------------------------------------------------------
# Unbatched sanity checks
# ----------------------------------------------------------------------------


def test_so3_identity_and_roundtrips():
    R = SO3.identity()
    np.testing.assert_allclose(R.as_matrix(), np.eye(3), atol=1e-6)
    # matrix round-trip
    q = _random_quaternions(jax.random.PRNGKey(0), shape=())
    R = SO3(q)
    R2 = SO3.from_matrix(R.as_matrix())
    np.testing.assert_allclose(R.as_matrix(), R2.as_matrix(), atol=1e-5)
    # exp/log round-trip
    tangent = jax.random.normal(jax.random.PRNGKey(1), (3,)) * 0.5
    np.testing.assert_allclose(SO3.exp(tangent).log(), tangent, atol=1e-5)


def test_so3_inverse_is_group_inverse():
    q = _random_quaternions(jax.random.PRNGKey(2), shape=())
    R = SO3(q)
    np.testing.assert_allclose((R @ R.inverse()).as_matrix(), np.eye(3), atol=1e-5)


def test_so2_identity_and_roundtrips():
    S = SO2.identity()
    np.testing.assert_allclose(S.as_matrix(), np.eye(2), atol=1e-6)
    theta = 0.7
    S = SO2.from_radians(theta)
    np.testing.assert_allclose(S.as_radians(), theta, atol=1e-6)
    # `inverse` undoes `apply`
    v = jnp.asarray([1.0, 2.0])
    np.testing.assert_allclose(S.inverse().apply(S.apply(v)), v, atol=1e-6)
    # group inverse: `S @ S.inverse()` is the identity
    np.testing.assert_allclose((S @ S.inverse()).as_matrix(), np.eye(2), atol=1e-6)
    # `from_matrix` inverts `as_matrix`
    np.testing.assert_allclose(
        SO2.from_matrix(S.as_matrix()).as_radians(), theta, atol=1e-6
    )


def test_so2_compose_adds_angles():
    a, b = 0.3, 1.1
    composed = SO2.from_radians(a) @ SO2.from_radians(b)
    np.testing.assert_allclose(composed.as_radians(), a + b, atol=1e-6)


# ----------------------------------------------------------------------------
# Batched compute logic == vmap over the unbatched implementation
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    ["as_matrix", "log", "normalize_wxyz", "inverse_wxyz"],
)
def test_so3_unary_batched_matches_vmap(method):
    wxyz = _random_quaternions(jax.random.PRNGKey(3))
    R = SO3(wxyz)

    fns = {
        "as_matrix": lambda r: r.as_matrix(),
        "log": lambda r: r.log(),
        "normalize_wxyz": lambda r: r.normalize().wxyz,
        "inverse_wxyz": lambda r: r.inverse().wxyz,
    }
    fn = fns[method]
    batched = fn(R)
    vmapped = eqx.filter_vmap(lambda q: fn(SO3(q)))(wxyz)
    np.testing.assert_allclose(batched, vmapped, atol=1e-5)


def test_so3_compose_batched_matches_vmap():
    wxyz0 = _random_quaternions(jax.random.PRNGKey(4))
    wxyz1 = _random_quaternions(jax.random.PRNGKey(5))
    batched = SO3(wxyz0).compose(SO3(wxyz1)).wxyz
    vmapped = eqx.filter_vmap(lambda a, b: SO3(a).compose(SO3(b)).wxyz)(wxyz0, wxyz1)
    np.testing.assert_allclose(batched, vmapped, atol=1e-5)


def test_so3_apply_batched_matches_vmap():
    wxyz = _random_quaternions(jax.random.PRNGKey(6))
    targets = jax.random.normal(jax.random.PRNGKey(7), (BATCH, 3))
    batched = SO3(wxyz).apply(targets)
    vmapped = eqx.filter_vmap(lambda q, t: SO3(q).apply(t))(wxyz, targets)
    np.testing.assert_allclose(batched, vmapped, atol=1e-5)


def test_so3_exp_and_from_matrix_batched_matches_vmap():
    tangent = jax.random.normal(jax.random.PRNGKey(8), (BATCH, 3)) * 0.4
    np.testing.assert_allclose(
        SO3.exp(tangent).wxyz,
        eqx.filter_vmap(lambda t: SO3.exp(t).wxyz)(tangent),
        atol=1e-5,
    )
    wxyz = _random_quaternions(jax.random.PRNGKey(9))
    matrices = SO3(wxyz).as_matrix()
    np.testing.assert_allclose(
        SO3.from_matrix(matrices).wxyz,
        eqx.filter_vmap(lambda m: SO3.from_matrix(m).wxyz)(matrices),
        atol=1e-5,
    )


def test_so3_from_axis_radians_batched_matches_vmap():
    angles = jnp.linspace(-2.0, 2.0, BATCH)
    for ctor in (SO3.from_x_radians, SO3.from_y_radians, SO3.from_z_radians):
        np.testing.assert_allclose(
            ctor(angles).wxyz,
            eqx.filter_vmap(lambda a: ctor(a).wxyz)(angles),
            atol=1e-5,
        )


def test_so3_single_rotation_broadcasts_over_grid():
    # A single (unbatched) rotation applied to a coordinate grid must equal
    # nested vmaps over the grid axes. This is the `AbstractPose.rotate_coordinates`
    # usage pattern.
    R = SO3(_random_quaternions(jax.random.PRNGKey(10), shape=()))
    grid = jax.random.normal(jax.random.PRNGKey(11), (4, 5, 6, 3))
    batched = R.apply(grid)
    vmapped = jax.vmap(jax.vmap(jax.vmap(R.apply)))(grid)
    np.testing.assert_allclose(batched, vmapped, atol=1e-5)


@pytest.mark.parametrize(
    "method",
    ["as_matrix", "log", "normalize_uc", "inverse_uc"],
)
def test_so2_unary_batched_matches_vmap(method):
    uc = _random_unit_complex(jax.random.PRNGKey(12))
    S = SO2(uc)
    fns = {
        "as_matrix": lambda s: s.as_matrix(),
        "log": lambda s: s.log(),
        "normalize_uc": lambda s: s.normalize().unit_complex,
        "inverse_uc": lambda s: s.inverse().unit_complex,
    }
    fn = fns[method]
    np.testing.assert_allclose(
        fn(S), eqx.filter_vmap(lambda u: fn(SO2(u)))(uc), atol=1e-5
    )


def test_so2_compose_and_apply_batched_matches_vmap():
    uc0 = _random_unit_complex(jax.random.PRNGKey(13))
    uc1 = _random_unit_complex(jax.random.PRNGKey(14))
    np.testing.assert_allclose(
        SO2(uc0).compose(SO2(uc1)).unit_complex,
        eqx.filter_vmap(lambda a, b: SO2(a).compose(SO2(b)).unit_complex)(uc0, uc1),
        atol=1e-5,
    )
    targets = jax.random.normal(jax.random.PRNGKey(15), (BATCH, 2))
    np.testing.assert_allclose(
        SO2(uc0).apply(targets),
        eqx.filter_vmap(lambda u, t: SO2(u).apply(t))(uc0, targets),
        atol=1e-5,
    )


def test_so2_from_radians_and_from_matrix_batched_matches_vmap():
    angles = jnp.linspace(0.0, 2 * jnp.pi, BATCH)
    np.testing.assert_allclose(
        SO2.from_radians(angles).unit_complex,
        eqx.filter_vmap(lambda a: SO2.from_radians(a).unit_complex)(angles),
        atol=1e-5,
    )
    uc = _random_unit_complex(jax.random.PRNGKey(16))
    matrices = SO2(uc).as_matrix()
    np.testing.assert_allclose(
        SO2.from_matrix(matrices).unit_complex,
        eqx.filter_vmap(lambda m: SO2.from_matrix(m).unit_complex)(matrices),
        atol=1e-5,
    )


# ----------------------------------------------------------------------------
# Batched objects compose under vmap in a full pose usage
# ----------------------------------------------------------------------------


def test_batched_so3_apply_under_vmap_matches_loop():
    wxyz = _random_quaternions(jax.random.PRNGKey(17))
    grid = jax.random.normal(jax.random.PRNGKey(18), (3, 3, 3, 3))

    # Map a batch of rotations over a shared grid
    batched = eqx.filter_vmap(lambda q: SO3(q).apply(grid))(wxyz)
    expected = jnp.stack([SO3(wxyz[i]).apply(grid) for i in range(BATCH)], axis=0)
    np.testing.assert_allclose(batched, expected, atol=1e-5)


def test_so2_rotates_like_so3_about_z():
    theta = 0.7
    v = jnp.asarray([1.0, 2.0])
    expected = SO3.from_z_radians(theta).apply(jnp.asarray([1.0, 2.0, 0.0]))[:2]
    np.testing.assert_allclose(SO2.from_radians(theta).apply(v), expected, atol=1e-6)


# ----------------------------------------------------------------------------
# SE3 and SE2
# ----------------------------------------------------------------------------


def _hat_se3(tangent):
    """The twist `(v, w)` as a 4x4 element of the lie algebra."""
    vx, vy, vz, wx, wy, wz = tangent
    return jnp.array(
        [
            [0.0, -wz, wy, vx],
            [wz, 0.0, -wx, vy],
            [-wy, wx, 0.0, vz],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )


def _hat_se2(tangent):
    """The twist `(vx, vy, omega)` as a 3x3 element of the lie algebra."""
    vx, vy, omega = tangent
    return jnp.array([[0.0, -omega, vx], [omega, 0.0, vy], [0.0, 0.0, 0.0]])


def _random_se3_tangent(key, angle, shape=()):
    key_v, key_w = jax.random.split(key)
    v = jax.random.normal(key_v, (*shape, 3))
    w = jax.random.normal(key_w, (*shape, 3))
    w = angle * w / jnp.linalg.norm(w, axis=-1, keepdims=True)
    return jnp.concatenate([v, w], axis=-1)


def _random_se2_tangent(key, angle, shape=()):
    v = jax.random.normal(key, (*shape, 2))
    return jnp.concatenate([v, jnp.full((*shape, 1), angle)], axis=-1)


def _random_se3(key, shape=(BATCH,)):
    key_q, key_t = jax.random.split(key)
    return SE3.from_rotation_and_translation(
        SO3(_random_quaternions(key_q, shape)), jax.random.normal(key_t, (*shape, 3))
    )


def _random_se2(key, shape=(BATCH,)):
    key_r, key_t = jax.random.split(key)
    return SE2.from_rotation_and_translation(
        SO2(_random_unit_complex(key_r, shape)), jax.random.normal(key_t, (*shape, 2))
    )


# Angles in, and just past, the Taylor branches of `exp` and `log`
ANGLES = [1e-8, 1e-6, 2e-5, 1e-4, 1e-3, 0.5, 2.0, 3.1]


@pytest.mark.parametrize("angle", ANGLES)
def test_so3_exp_is_matrix_exponential(angle):
    omega = _random_se3_tangent(jax.random.PRNGKey(37), angle)[3:]
    np.testing.assert_allclose(
        SO3.exp(omega).as_matrix(),
        expm(_hat_se3(jnp.pad(omega, (3, 0)))[:3, :3]),
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.parametrize("angle", ANGLES)
def test_so3_log_inverts_exp(angle):
    omega = _random_se3_tangent(jax.random.PRNGKey(38), angle)[3:]
    np.testing.assert_allclose(SO3.exp(omega).log(), omega, rtol=1e-14, atol=0)


@pytest.mark.parametrize("angle", ANGLES)
def test_so2_exp_is_matrix_exponential_and_log_inverts_it(angle):
    np.testing.assert_allclose(
        SO2.exp(angle).as_matrix(),
        expm(_hat_se2(jnp.asarray([0.0, 0.0, angle])))[:2, :2],
        rtol=0,
        atol=1e-14,
    )
    np.testing.assert_allclose(SO2.exp(angle).log(), angle, rtol=1e-14, atol=0)


def test_se3_preserves_numpy_backend():
    T = SE3(np.array([1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0]))
    assert isinstance(T.wxyz_xyz, np.ndarray)
    assert isinstance(T.as_matrix(), jax.Array)
    assert isinstance(T.xyz, jax.Array)


def test_se2_preserves_numpy_backend():
    T = SE2(np.array([1.0, 0.0, 1.0, 2.0]))
    assert isinstance(T.unit_complex_xy, np.ndarray)
    assert isinstance(T.as_matrix(), jax.Array)
    assert isinstance(T.xy, jax.Array)


def test_se3_rejects_wrong_trailing_dimension():
    with pytest.raises(AttributeError):
        SE3(jnp.zeros(6))


def test_se2_rejects_wrong_trailing_dimension():
    with pytest.raises(AttributeError):
        SE2(jnp.zeros(3))


@pytest.mark.parametrize("angle", ANGLES)
def test_se3_exp_is_matrix_exponential(angle):
    tangent = _random_se3_tangent(jax.random.PRNGKey(19), angle)
    # Just past the Taylor branch, `(1 - cos) / theta^2` and `(theta - sin) / theta^3`
    # round to about `1e-16 / theta`
    np.testing.assert_allclose(
        SE3.exp(tangent).as_matrix(), expm(_hat_se3(tangent)), rtol=0, atol=1e-11
    )


@pytest.mark.parametrize("angle", ANGLES)
def test_se2_exp_is_matrix_exponential(angle):
    tangent = _random_se2_tangent(jax.random.PRNGKey(20), angle)
    np.testing.assert_allclose(
        SE2.exp(tangent).as_matrix(), expm(_hat_se2(tangent)), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("angle", ANGLES)
def test_se3_log_inverts_exp(angle):
    tangent = _random_se3_tangent(jax.random.PRNGKey(21), angle)
    np.testing.assert_allclose(SE3.exp(tangent).log(), tangent, rtol=0, atol=1e-10)


@pytest.mark.parametrize("angle", ANGLES)
def test_se2_log_inverts_exp(angle):
    tangent = _random_se2_tangent(jax.random.PRNGKey(22), angle)
    np.testing.assert_allclose(SE2.exp(tangent).log(), tangent, rtol=0, atol=1e-10)


def test_se3_exp_of_rotation_and_of_translation():
    w = jnp.asarray([0.3, -0.2, 0.5])
    v = jnp.asarray([1.0, 2.0, 3.0])
    rotation = SE3.exp(jnp.concatenate([jnp.zeros(3), w]))
    np.testing.assert_allclose(rotation.rotation.wxyz, SO3.exp(w).wxyz, atol=1e-12)
    np.testing.assert_allclose(rotation.xyz, jnp.zeros(3), atol=1e-12)
    translation = SE3.exp(jnp.concatenate([v, jnp.zeros(3)]))
    np.testing.assert_allclose(translation.rotation.as_matrix(), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(translation.xyz, v, atol=1e-12)


def test_se2_matches_se3_in_plane():
    vx, vy, omega = 0.7, -1.2, 0.9
    se2 = SE2.exp(jnp.asarray([vx, vy, omega]))
    se3 = SE3.exp(jnp.asarray([vx, vy, 0.0, 0.0, 0.0, omega]))
    matrix = se3.as_matrix()
    expected = matrix[jnp.ix_(jnp.array([0, 1, 3]), jnp.array([0, 1, 3]))]
    np.testing.assert_allclose(se2.as_matrix(), expected, atol=1e-12)


@pytest.mark.parametrize(
    "make, dimension",
    [(_random_se3, 3), (_random_se2, 2)],
)
def test_group_operations_match_matrices(make, dimension):
    a, b = make(jax.random.PRNGKey(23), shape=()), make(jax.random.PRNGKey(24), shape=())
    target = jax.random.normal(jax.random.PRNGKey(25), (dimension,))
    A, B = np.asarray(a.as_matrix()), np.asarray(b.as_matrix())
    np.testing.assert_allclose((a @ b).as_matrix(), A @ B, atol=1e-12)
    np.testing.assert_allclose(a.inverse().as_matrix(), np.linalg.inv(A), atol=1e-12)
    np.testing.assert_allclose(
        a @ target, (A @ np.append(target, 1.0))[:dimension], atol=1e-12
    )
    np.testing.assert_allclose(type(a).from_matrix(A).as_matrix(), A, atol=1e-12)
    np.testing.assert_allclose(
        type(a).identity().as_matrix(), np.eye(dimension + 1), atol=0
    )


@pytest.mark.parametrize("make", [_random_se3, _random_se2])
def test_rigid_inverse_is_group_inverse(make):
    a = make(jax.random.PRNGKey(26), shape=())
    identity = type(a).identity().as_matrix()
    np.testing.assert_allclose((a @ a.inverse()).as_matrix(), identity, atol=1e-12)
    np.testing.assert_allclose((a.inverse() @ a).as_matrix(), identity, atol=1e-12)


def test_rigid_transforms_do_not_compose_with_rotations():
    with pytest.raises(ValueError):
        SE3.identity() @ SO3.identity()
    with pytest.raises(ValueError):
        SO3.identity() @ SE3.identity()
    with pytest.raises(ValueError):
        SE2.identity() @ SO2.identity()


@pytest.mark.parametrize("group", [SE3, SE2])
def test_rigid_exp_log_differentiable_at_identity(group):
    tangent = jnp.zeros(group.tangent_dimension)
    jacobian = jax.jacfwd(lambda t: group.exp(t).log())(tangent)
    np.testing.assert_allclose(jacobian, np.eye(group.tangent_dimension), atol=1e-12)
    gradient = jax.grad(lambda t: group.exp(t).log().sum())(tangent)
    assert np.all(np.isfinite(gradient))


@pytest.mark.parametrize("group", [SE3, SE2])
def test_rigid_normalize_projects_rotation(group):
    a = (
        _random_se3(jax.random.PRNGKey(27), ())
        if group is SE3
        else _random_se2(jax.random.PRNGKey(27), ())
    )
    n = group.parameter_dimension - group.space_dimension
    scaled = group(a.parameters.at[:n].multiply(3.0))
    np.testing.assert_allclose(scaled.normalize().parameters, a.parameters, atol=1e-12)


@pytest.mark.parametrize("group", [SE3, SE2])
def test_rigid_sample_uniform_is_a_rigid_transform(group):
    sample = group.sample_uniform(jax.random.PRNGKey(28))
    rotation = sample.rotation.as_matrix()
    np.testing.assert_allclose(
        rotation @ rotation.T, np.eye(group.space_dimension), atol=1e-12
    )
    assert sample.parameters.shape == (group.parameter_dimension,)


_RIGID_UNARY = {
    "as_matrix": lambda T: T.as_matrix(),
    "log": lambda T: T.log(),
    "inverse": lambda T: T.inverse().parameters,
    "normalize": lambda T: T.normalize().parameters,
    "rotation": lambda T: T.rotation.parameters,
}


@pytest.mark.parametrize("method", list(_RIGID_UNARY))
@pytest.mark.parametrize(
    "group, make", [(SE3, _random_se3), (SE2, _random_se2)], ids=["SE3", "SE2"]
)
def test_rigid_unary_batched_matches_vmap(group, make, method):
    fn = _RIGID_UNARY[method]
    parameters = make(jax.random.PRNGKey(29)).parameters
    np.testing.assert_allclose(
        fn(group(parameters)),
        eqx.filter_vmap(lambda p: fn(group(p)))(parameters),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "group, make", [(SE3, _random_se3), (SE2, _random_se2)], ids=["SE3", "SE2"]
)
def test_rigid_compose_and_apply_batched_matches_vmap(group, make):
    p0 = make(jax.random.PRNGKey(30)).parameters
    p1 = make(jax.random.PRNGKey(31)).parameters
    np.testing.assert_allclose(
        group(p0).compose(group(p1)).parameters,
        eqx.filter_vmap(lambda a, b: group(a).compose(group(b)).parameters)(p0, p1),
        atol=1e-12,
    )
    targets = jax.random.normal(jax.random.PRNGKey(32), (BATCH, group.space_dimension))
    np.testing.assert_allclose(
        group(p0).apply(targets),
        eqx.filter_vmap(lambda p, t: group(p).apply(t))(p0, targets),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "group, make_tangent, make",
    [(SE3, _random_se3_tangent, _random_se3), (SE2, _random_se2_tangent, _random_se2)],
    ids=["SE3", "SE2"],
)
def test_rigid_exp_and_from_matrix_batched_matches_vmap(group, make_tangent, make):
    # One batch mixing the Taylor and exact branches
    angles = jnp.asarray([0.0, 1e-8, 1e-6, 1e-3, 0.5, 2.0, 3.1])
    tangent = jax.vmap(lambda k, a: make_tangent(k, a), in_axes=(0, 0))(
        jax.random.split(jax.random.PRNGKey(33), BATCH), angles
    )
    np.testing.assert_allclose(
        group.exp(tangent).parameters,
        eqx.filter_vmap(lambda t: group.exp(t).parameters)(tangent),
        atol=1e-12,
    )
    matrices = make(jax.random.PRNGKey(34)).as_matrix()
    np.testing.assert_allclose(
        group.from_matrix(matrices).parameters,
        eqx.filter_vmap(lambda m: group.from_matrix(m).parameters)(matrices),
        atol=1e-12,
    )


def test_se3_single_transform_broadcasts_over_grid():
    T = _random_se3(jax.random.PRNGKey(35), shape=())
    grid = jax.random.normal(jax.random.PRNGKey(36), (4, 5, 6, 3))
    np.testing.assert_allclose(
        T.apply(grid), jax.vmap(jax.vmap(jax.vmap(T.apply)))(grid), atol=1e-12
    )


def test_from_rotation_and_translation_broadcasts_batch_dimensions():
    rotations = SO3(_random_quaternions(jax.random.PRNGKey(39)))
    T = SE3.from_rotation_and_translation(rotations, jnp.asarray([1.0, 2.0, 3.0]))
    assert T.parameters.shape == (BATCH, 7)
    np.testing.assert_allclose(T.xyz, np.broadcast_to([1.0, 2.0, 3.0], (BATCH, 3)))
    S = SE2.from_rotation_and_translation(SO2.identity(), jnp.ones((BATCH, 2)))
    assert S.parameters.shape == (BATCH, 4)
