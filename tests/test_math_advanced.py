import math
import pytest

import jugraph


def test_vec4_arithmetic_and_normalization():
    value = jugraph.Vec4(1.0, 2.0, 2.0, 4.0)
    assert value.length() == pytest.approx(math.sqrt(25.0))
    assert value.dot(jugraph.Vec4(1.0, 0.0, 1.0, 0.0)) == pytest.approx(3.0)
    assert value * 2.0 == jugraph.Vec4(2.0, 4.0, 4.0, 8.0)
    assert value.normalized().length() == pytest.approx(1.0)


def test_vec4_zero_normalization_and_division_fail():
    with pytest.raises(ValueError, match="zero-length"):
        jugraph.Vec4().normalized()
    with pytest.raises(ValueError, match="zero"):
        jugraph.Vec4(1, 2, 3, 4) / 0.0


def test_mat3_identity_translation_scaling_rotation():
    point = jugraph.Vec3(1.0, 2.0, 1.0)
    assert jugraph.Mat3.identity().transform(point) == point
    moved = jugraph.Mat3.translation(3.0, -1.0).transform(point)
    assert moved == jugraph.Vec3(4.0, 1.0, 1.0)
    scaled = jugraph.Mat3.scaling(2.0, 3.0).transform(point)
    assert scaled == jugraph.Vec3(2.0, 6.0, 1.0)
    rotated = jugraph.Mat3.rotation(math.pi / 2).transform(jugraph.Vec3(1, 0, 1))
    assert rotated.x == pytest.approx(0.0, abs=1e-6)
    assert rotated.y == pytest.approx(1.0)


def test_mat3_composition_and_bounds():
    combined = jugraph.Mat3.translation(2, 3) * jugraph.Mat3.scaling(2, 2)
    assert combined.transform(jugraph.Vec3(1, 1, 1)) == jugraph.Vec3(4, 5, 1)
    with pytest.raises(IndexError):
        combined.at(3, 0)


def test_mat4_translation_scaling_and_rotation():
    point = jugraph.Vec4(1, 2, 3, 1)
    assert jugraph.Mat4.translation(4, -1, 2).transform(point) == jugraph.Vec4(5, 1, 5, 1)
    assert jugraph.Mat4.scaling(2, 3, 4).transform(point) == jugraph.Vec4(2, 6, 12, 1)
    rotated = jugraph.Mat4.rotation_z(math.pi / 2).transform(jugraph.Vec4(1, 0, 0, 1))
    assert rotated.x == pytest.approx(0.0, abs=1e-6)
    assert rotated.y == pytest.approx(1.0)


def test_mat4_composition_and_perspective():
    combined = jugraph.Mat4.translation(1, 2, 3) * jugraph.Mat4.scaling(2, 2, 2)
    assert combined.transform(jugraph.Vec4(1, 1, 1, 1)) == jugraph.Vec4(3, 4, 5, 1)
    projection = jugraph.Mat4.perspective(math.pi / 2, 16 / 9, 0.1, 100.0)
    assert projection.at(0, 0) == pytest.approx(0.5625)
    assert projection.at(1, 1) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        jugraph.Mat4.perspective(math.pi, 1, 0.1, 100)
