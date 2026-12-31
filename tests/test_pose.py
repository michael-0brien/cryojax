import cryojax.simulator as cxs
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cryojax.ndimage import (
    FourierPhaseShifts,
    enforce_rfftn_self_conjugates,
    make_frequency_grid,
)
from cryojax.rotations import SE3, SO3


def test_default_pose_arguments():
    euler = cxs.EulerAnglePose()
    quat = cxs.QuaternionPose()
    axis_angle = cxs.AxisAnglePose()
    np.testing.assert_allclose(euler.rotation.as_matrix(), quat.rotation.as_matrix())
    np.testing.assert_allclose(
        euler.rotation.as_matrix(), axis_angle.rotation.as_matrix()
    )


@pytest.mark.parametrize("shape", [(50, 3), (4, 5, 6, 3)])
def test_rotate_coordinates(shape):
    # `rotate_coordinates` applies the rotation matrix and must handle both a
    # coordinate list `(N, 3)` and a coordinate grid `(N1, N2, N3, 3)` with a
    # single (unbatched) pose, without explicit vmap.
    pose = cxs.EulerAnglePose(phi_angle=30.0, theta_angle=20.0, psi_angle=10.0)
    matrix = np.asarray(pose.rotation.as_matrix())
    coordinates = np.random.RandomState(0).standard_normal(shape)

    rotated = pose.rotate_coordinates(jnp.asarray(coordinates))
    assert rotated.shape == shape
    # ... each coordinate v is mapped to R @ v, i.e. coordinates @ R.T
    expected = coordinates @ matrix.T
    np.testing.assert_allclose(np.asarray(rotated), expected, atol=1e-5)

    # ... `inverse=True` applies the transpose (inverse) rotation
    rotated_inverse = pose.rotate_coordinates(jnp.asarray(coordinates), inverse=True)
    np.testing.assert_allclose(
        np.asarray(rotated_inverse), coordinates @ matrix, atol=1e-5
    )


def test_rotate_coordinates_matches_vmap_over_grid():
    # The simplified (vmap-free) implementation must agree with nested vmaps.
    pose = cxs.QuaternionPose(wxyz=np.array([0.5, 0.5, -0.5, 0.5]))
    grid = np.random.RandomState(1).standard_normal((3, 4, 5, 3))
    rotation = pose.rotation
    reference = jax.vmap(jax.vmap(jax.vmap(rotation.apply)))(jnp.asarray(grid))
    result = pose.rotate_coordinates(jnp.asarray(grid))
    np.testing.assert_allclose(np.asarray(result), np.asarray(reference), atol=1e-5)


@pytest.mark.parametrize(
    "tx, ty, shape, pixel_size",
    [
        (1.5, -2.3, (32, 32), 1.0),
        (0.0, 4.1, (33, 32), 0.5),
        (-3.0, 0.0, (32, 33), 2.0),
    ],
)
def test_translate_fft_applies_the_phase_shifts(tx, ty, shape, pixel_size):
    pose = cxs.EulerAnglePose(tx, ty)
    fourier_image = _random_rfft(shape)
    result = pose.translate_fft(fourier_image, shape, jnp.asarray(pixel_size))
    # Reference: evaluate FourierPhaseShifts on the full 2D rfft frequency grid
    frequency_grid = make_frequency_grid(shape, pixel_size)
    phase_shifts = FourierPhaseShifts(jnp.asarray([tx, ty]))(frequency_grid)
    expected = (
        enforce_rfftn_self_conjugates(
            fourier_image, shape, includes_dc=False, mode="zero"
        )
        * phase_shifts
    )
    np.testing.assert_allclose(np.asarray(result), np.asarray(expected), atol=1e-6)


@pytest.mark.parametrize(
    "tx, ty, shape, pixel_size",
    [
        (1.5, -2.3, (32, 32), 1.0),
        (0.0, 4.1, (33, 32), 0.5),
        (-3.0, 0.0, (32, 33), 2.0),
    ],
)
def test_translation_operator_separable(tx, ty, shape, pixel_size):
    pose = cxs.EulerAnglePose(tx, ty)
    # Separable implementation
    result = pose.compute_translation_operator(shape, jnp.asarray(pixel_size))
    # Reference: evaluate FourierPhaseShifts on the full 2D rfft frequency grid
    frequency_grid = make_frequency_grid(shape, pixel_size)
    expected = FourierPhaseShifts(jnp.asarray([tx, ty]))(frequency_grid)
    np.testing.assert_allclose(np.asarray(result), np.asarray(expected), atol=1e-6)


def test_translate_fft_with_a_anisotropy_matrix_translates_by_the_mapped_offset():
    shape, pixel_size, offset = (32, 33), 1.2, np.array([1.5, -2.3])
    D = np.array([[0.97, 0.02], [0.02, 1.03]])
    fourier_image = _random_rfft(shape)
    np.testing.assert_allclose(
        cxs.EulerAnglePose(*offset).translate_fft(
            fourier_image, shape, pixel_size, jnp.asarray(D)
        ),
        cxs.EulerAnglePose(*(D @ offset)).translate_fft(fourier_image, shape, pixel_size),
        atol=1e-12,
    )


def _random_rfft(shape):
    image = np.random.default_rng(0).normal(size=shape)
    return jnp.fft.rfftn(jnp.asarray(image))


def test_translation_agreement():
    rotation = SO3(jnp.asarray((1.0, 0.0, 0.0, 0.0)))
    offset = jnp.asarray((0.0, -1.4))
    quat = cxs.QuaternionPose.from_rotation_and_translation(rotation, offset)
    axis_angle = cxs.AxisAnglePose.from_rotation_and_translation(rotation, offset)
    np.testing.assert_allclose(quat.rotation.as_matrix(), axis_angle.rotation.as_matrix())
    np.testing.assert_allclose(quat.offset_in_angstroms, axis_angle.offset_in_angstroms)


def test_pose_conversion():
    wxyz = jnp.asarray((1.0, 2.0, 3.0, 0.5))
    rotation = SO3(wxyz).normalize()
    quat = cxs.QuaternionPose.from_rotation(rotation)
    euler = cxs.EulerAnglePose.from_rotation(rotation)
    axis_angle = cxs.AxisAnglePose.from_rotation(rotation)
    np.testing.assert_allclose(quat.rotation.as_matrix(), euler.rotation.as_matrix())
    np.testing.assert_allclose(quat.rotation.as_matrix(), axis_angle.rotation.as_matrix())


def test_invert_pose():
    wxyz = jnp.asarray((1.0, 2.0, 3.0, 0.5))
    offset = jnp.asarray((-1.0, 1.0))
    rotation = SO3(wxyz).normalize()
    quat = cxs.QuaternionPose.from_rotation_and_translation(rotation, offset)
    quat_inverse = quat.to_inverse_rotation()
    np.testing.assert_allclose(quat.wxyz, quat_inverse.wxyz.at[1:].mul(-1))
    np.testing.assert_allclose(quat.offset_in_angstroms, quat_inverse.offset_in_angstroms)


@pytest.mark.parametrize(
    "cls", [cxs.EulerAnglePose, cxs.QuaternionPose, cxs.AxisAnglePose]
)
def test_offset_leaves(cls):
    planar = cls(1.0, -2.0)
    assert planar.offset_z_in_angstroms is None
    np.testing.assert_allclose(planar.offset_xy_in_angstroms, (1.0, -2.0))
    np.testing.assert_allclose(planar.offset_in_angstroms, (1.0, -2.0))
    assert cls.from_translation(jnp.asarray((1.0, -2.0))).offset_z_in_angstroms is None

    pose = cls(1.0, -2.0, offset_z_in_angstroms=3.0)
    np.testing.assert_allclose(pose.offset_in_angstroms, (1.0, -2.0, 3.0))
    rotation = SO3(jnp.asarray((1.0, 0.0, 0.0, 0.0)))
    offset = jnp.asarray((1.0, -2.0, 3.0))
    for converted in (
        pose,
        cls.from_rotation_and_translation(rotation, offset),
        cls.from_translation(offset),
        pose.to_inverse_rotation(),
    ):
        np.testing.assert_allclose(converted.offset_xy_in_angstroms, (1.0, -2.0))
        np.testing.assert_allclose(converted.offset_z_in_angstroms, 3.0)


def test_batched_offset_leaves():
    x, y, z = np.arange(4.0), -np.arange(4.0), np.full(4, 3.0)
    pose = eqx.filter_vmap(
        lambda x, y, z: cxs.EulerAnglePose(x, y, offset_z_in_angstroms=z)
    )(x, y, z)
    np.testing.assert_allclose(pose.offset_x_in_angstroms, x)
    np.testing.assert_allclose(pose.offset_y_in_angstroms, y)
    np.testing.assert_allclose(pose.offset_in_angstroms, np.stack((x, y, z), axis=-1))


@pytest.mark.parametrize(
    "cls", [cxs.EulerAnglePose, cxs.QuaternionPose, cxs.AxisAnglePose]
)
def test_offset_xy_argument(cls):
    pose = cls(offset_xy_in_angstroms=(1.0, -2.0), offset_z_in_angstroms=3.0)
    assert eqx.tree_equal(pose, cls(1.0, -2.0, offset_z_in_angstroms=3.0))
    np.testing.assert_allclose(
        cls(offset_y_in_angstroms=2.0).offset_xy_in_angstroms, (0, 2)
    )
    np.testing.assert_allclose(cls().offset_xy_in_angstroms, (0, 0))
    for default in (0.0, 0):
        pose = cls(default, offset_xy_in_angstroms=(1.0, -2.0))
        np.testing.assert_allclose(pose.offset_xy_in_angstroms, (1, -2))
    for xy in ((3.0, -2.0), jnp.zeros(2), np.zeros(2)):
        with pytest.raises(ValueError, match="must be left at their default"):
            cls(1.0, offset_xy_in_angstroms=xy)
    with pytest.raises(ValueError, match="must be left at their default"):
        cls(jnp.asarray(0.0), offset_xy_in_angstroms=(1.0, -2.0))
    with pytest.raises(ValueError, match="must be left at their default"):
        jax.jit(lambda x: cls(x, offset_xy_in_angstroms=(1.0, -2.0)))(0.0)
    with pytest.raises(ValueError, match="Expected a trailing dimension of length 2"):
        cls(offset_xy_in_angstroms=(1.0, -2.0, 3.0))


def test_axis_angle_euler_agreement():
    angle = 2.0
    angle_in_radians = jnp.deg2rad(angle)
    rotation_x = SO3.from_x_radians(angle_in_radians)
    rotation_y = SO3.from_y_radians(angle_in_radians)
    rotation_z = SO3.from_z_radians(angle_in_radians)
    aa_x = cxs.AxisAnglePose(euler_vector=(angle, 0.0, 0.0))
    aa_y = cxs.AxisAnglePose(euler_vector=(0.0, angle, 0.0))
    aa_z = cxs.AxisAnglePose(euler_vector=(0.0, 0.0, angle))
    np.testing.assert_allclose(rotation_x.as_matrix(), aa_x.rotation.as_matrix())
    np.testing.assert_allclose(rotation_y.as_matrix(), aa_y.rotation.as_matrix())
    np.testing.assert_allclose(rotation_z.as_matrix(), aa_z.rotation.as_matrix())


@pytest.mark.parametrize(
    "phi, theta, psi",
    [
        (2.0, 15.0, -40.0),
        (10.0, 90.0, 170.0),
        (-10.0, 120.0, 140.0),
        (-120.0, 40.0, -80.0),
    ],
)
def test_euler_angle_conversion(phi, theta, psi):
    pose = cxs.EulerAnglePose(phi_angle=phi, theta_angle=theta, psi_angle=psi)
    converted_pose = cxs.EulerAnglePose.from_rotation(pose.rotation)
    np.testing.assert_allclose(
        np.asarray((phi, theta, psi)),
        np.asarray(
            (
                converted_pose.phi_angle,
                converted_pose.theta_angle,
                converted_pose.psi_angle,
            )
        ),
    )


@pytest.mark.parametrize("theta", [0.0, 180.0])
def test_euler_angle_conversion_at_gimbal_lock(theta):
    """At theta 0 or 180 degrees phi and psi turn about one axis: the conversion
    puts the whole turn in phi and psi at exactly 0, call after call."""
    rotation = cxs.EulerAnglePose(
        phi_angle=30.0, theta_angle=theta, psi_angle=25.0
    ).rotation
    for _ in range(3):
        pose = cxs.EulerAnglePose.from_rotation(rotation)
        assert float(pose.psi_angle) == 0.0
        np.testing.assert_allclose(
            pose.rotation.as_matrix(), rotation.as_matrix(), atol=1e-6
        )


@pytest.mark.parametrize(
    "wxyz",
    [
        (1.0, 0.0, 0.0, 0.0),
        (0.2, 0.4, 0.3, -0.1),
        (-0.1, -0.25, 0.6, -0.2),
    ],
)
def test_inverse(wxyz):
    wxyz = jnp.asarray(wxyz)
    wxyz = wxyz / jnp.linalg.norm(wxyz)
    euler = cxs.EulerAnglePose.from_rotation(SO3(wxyz))
    quat = cxs.QuaternionPose.from_rotation(SO3(wxyz))
    aa = cxs.AxisAnglePose.from_rotation(SO3(wxyz))
    wxyz_inverse = lambda pose: pose.to_inverse_rotation().rotation.wxyz
    check_quat_equal = lambda q1, q2: np.allclose(q1, q2) or np.allclose(q1, -q2)
    assert check_quat_equal(wxyz_inverse(euler), wxyz_inverse(quat))
    assert check_quat_equal(wxyz_inverse(quat), wxyz_inverse(aa))


_POSE_CLASSES = [cxs.EulerAnglePose, cxs.QuaternionPose, cxs.AxisAnglePose]


def _rotation_and_offset():
    rotation = SO3(jnp.asarray((1.0, 2.0, 3.0, 0.5))).normalize()
    return rotation, jnp.asarray((-1.0, 2.5, 0.7))


@pytest.mark.parametrize("cls", _POSE_CLASSES)
def test_transform_rotates_then_offsets(cls):
    rotation, offset = _rotation_and_offset()
    pose = cls.from_rotation_and_translation(rotation, offset)
    x = jax.random.normal(jax.random.PRNGKey(0), (5, 3))
    assert isinstance(pose.transform, SE3)
    np.testing.assert_allclose(
        pose.transform.apply(x), pose.rotate_coordinates(x) + offset, atol=1e-12
    )


@pytest.mark.parametrize("cls", _POSE_CLASSES)
def test_transform_of_a_planar_pose_has_zero_z(cls):
    rotation, offset = _rotation_and_offset()
    pose = cls.from_rotation_and_translation(rotation, offset[:2])
    np.testing.assert_allclose(pose.transform.xyz, [offset[0], offset[1], 0.0])


@pytest.mark.parametrize("cls", _POSE_CLASSES)
def test_from_transform_inverts_transform(cls):
    rotation, offset = _rotation_and_offset()
    transform = SE3.from_rotation_and_translation(rotation, offset)
    pose = cls.from_transform(transform)
    assert isinstance(pose, cls)
    np.testing.assert_allclose(
        pose.transform.as_matrix(), transform.as_matrix(), atol=1e-12
    )
    np.testing.assert_allclose(pose.offset_in_angstroms, offset, atol=1e-12)


def test_batched_pose_transform_matches_vmap():
    wxyz = jax.random.normal(jax.random.PRNGKey(1), (4, 4))
    rotation = SO3(wxyz).normalize()
    offsets = jax.random.normal(jax.random.PRNGKey(2), (4, 3))
    pose = cxs.QuaternionPose.from_rotation_and_translation(rotation, offsets)
    np.testing.assert_allclose(
        pose.transform.parameters,
        eqx.filter_vmap(lambda p: p.transform.parameters)(pose),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        cxs.QuaternionPose.from_transform(pose.transform).transform.as_matrix(),
        pose.transform.as_matrix(),
        atol=1e-12,
    )


def test_transform_broadcasts_batched_angles_over_default_offsets():
    angles = jnp.linspace(-30.0, 30.0, 5)
    pose = cxs.EulerAnglePose(phi_angle=angles, theta_angle=angles, psi_angle=angles)
    assert pose.transform.parameters.shape == (5, 7)
    np.testing.assert_allclose(pose.transform.xyz, np.zeros((5, 3)))
