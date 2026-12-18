import pytest

import jugraph
from jugraph import Mesh, Vec2, Vec3, Vec4, Vertex
from jugraph.morph import MorphTarget, deform_mesh


def _mesh():
    return Mesh([
        Vertex(Vec3(0, 0, 0), Vec3(0, 0, 1), Vec2(0, 0)),
        Vertex(Vec3(1, 0, 0), Vec3(0, 0, 1), Vec2(1, 0)),
        Vertex(Vec3(0, 1, 0), Vec3(0, 0, 1), Vec2(0, 1)),
    ], [0, 1, 2])


def test_morph_target_applies_weighted_position_deltas_without_mutating_source():
    mesh = _mesh()
    target = MorphTarget((Vec3(0, 0, 2), Vec3(0, 0, 2), Vec3(0, 0, 2)))
    result = deform_mesh(mesh, [target], [0.25])
    assert result.vertices[0].position == Vec3(0, 0, 0.5)
    assert mesh.vertices[0].position == Vec3(0, 0, 0)
    assert result.indices == mesh.indices


def test_morph_targets_accumulate_and_preserve_vertex_attributes():
    mesh = _mesh()
    mesh.vertices[0].joints = [3, 2, 1, 0]
    mesh.vertices[0].weights = Vec4(0.4, 0.3, 0.2, 0.1)
    first = MorphTarget((Vec3(1, 0, 0),) * 3)
    second = MorphTarget((Vec3(0, 2, 0),) * 3,
                         (Vec3(0, 0, -0.5),) * 3)
    result = deform_mesh(mesh, [first, second], [0.5, 0.25])
    assert result.vertices[0].position == Vec3(0.5, 0.5, 0)
    assert result.vertices[0].normal == Vec3(0, 0, 0.875)
    assert tuple(result.vertices[0].joints) == (3, 2, 1, 0)
    assert result.vertices[0].weights == mesh.vertices[0].weights
    assert result.vertices[0].uv == mesh.vertices[0].uv


def test_morph_target_validates_delta_data():
    with pytest.raises(ValueError, match="counts"):
        MorphTarget((Vec3(), Vec3()), (Vec3(),))
    with pytest.raises(ValueError, match="finite"):
        MorphTarget((Vec3(float("nan"), 0, 0),))


def test_deform_mesh_rejects_mismatched_targets_and_invalid_weights():
    mesh = _mesh()
    with pytest.raises(ValueError, match="vertex count"):
        deform_mesh(mesh, [MorphTarget((Vec3(),))], [1.0])
    target = MorphTarget((Vec3(),) * 3)
    with pytest.raises(ValueError, match="finite"):
        deform_mesh(mesh, [target], [float("inf")])
    with pytest.raises(ValueError, match="counts"):
        deform_mesh(mesh, [target], [])
