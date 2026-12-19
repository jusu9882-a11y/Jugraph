import pytest

import jugraph


def test_vec2_arithmetic_and_length():
    vector = jugraph.Vec2(3.0, 4.0)
    assert vector.length() == pytest.approx(5.0)
    assert vector + jugraph.Vec2(1.0, 2.0) == jugraph.Vec2(4.0, 6.0)
    assert vector * 2.0 == jugraph.Vec2(6.0, 8.0)
    assert vector.dot(jugraph.Vec2(2.0, 1.0)) == pytest.approx(10.0)


def test_vec2_normalization():
    vector = jugraph.Vec2(3.0, 4.0).normalized()
    assert vector.x == pytest.approx(0.6)
    assert vector.y == pytest.approx(0.8)
    assert vector.length() == pytest.approx(1.0)


def test_vec3_arithmetic_and_length():
    vector = jugraph.Vec3(1.0, 2.0, 2.0)
    assert vector.length() == pytest.approx(3.0)
    assert vector + jugraph.Vec3(2.0, 1.0, 0.0) == jugraph.Vec3(3.0, 3.0, 2.0)
    assert vector - jugraph.Vec3(1.0, 1.0, 1.0) == jugraph.Vec3(0.0, 1.0, 1.0)
    assert 2.0 * vector == jugraph.Vec3(2.0, 4.0, 4.0)


def test_vec3_dot_and_cross():
    x_axis = jugraph.Vec3(1.0, 0.0, 0.0)
    y_axis = jugraph.Vec3(0.0, 1.0, 0.0)
    assert x_axis.dot(y_axis) == pytest.approx(0.0)
    assert x_axis.cross(y_axis) == jugraph.Vec3(0.0, 0.0, 1.0)


def test_zero_vector_normalization_fails():
    with pytest.raises(ValueError, match="zero-length"):
        jugraph.Vec3().normalized()


def test_division_by_zero_fails():
    with pytest.raises(ValueError, match="zero"):
        jugraph.Vec2(1.0, 2.0) / 0.0
