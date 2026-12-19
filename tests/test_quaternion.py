import math
import pytest

import jugraph


def test_quaternion_axis_angle_rotates_vector():
    q = jugraph.Quaternion.from_axis_angle(jugraph.Vec3(0, 0, 1), math.pi / 2)
    rotated = q.rotate(jugraph.Vec3(1, 0, 0))
    assert rotated.x == pytest.approx(0.0, abs=1e-6)
    assert rotated.y == pytest.approx(1.0)
    assert rotated.z == pytest.approx(0.0, abs=1e-6)


def test_quaternion_composition_and_normalization():
    first = jugraph.Quaternion.from_axis_angle(jugraph.Vec3(0, 0, 1), math.pi / 2)
    second = jugraph.Quaternion.from_axis_angle(jugraph.Vec3(0, 1, 0), math.pi / 2)
    combined = (first * second).normalized()
    assert combined.length() == pytest.approx(1.0)
    assert jugraph.Quaternion.identity().rotate(jugraph.Vec3(2, 3, 4)) == jugraph.Vec3(2, 3, 4)


def test_quaternion_rejects_zero_axis_and_zero_normalization():
    with pytest.raises(ValueError, match="zero-length"):
        jugraph.Quaternion.from_axis_angle(jugraph.Vec3(), 1.0)
    with pytest.raises(ValueError, match="zero-length"):
        jugraph.Quaternion(0, 0, 0, 0).normalized()
