import math
import pytest

from jugraph import AABB, Mesh, Triangle, Vec2, Vec3, Vertex


def test_triangle_geometry():
    tri = Triangle(Vec3(0, 0, 0), Vec3(2, 0, 0), Vec3(0, 2, 0))
    assert tri.area() == pytest.approx(2.0)
    assert tri.normal() == Vec3(0, 0, 1)
    assert tri.centroid() == Vec3(2/3, 2/3, 0)


def test_aabb_queries_and_validation():
    bounds = AABB(Vec3(-1, -2, -3), Vec3(1, 2, 3))
    assert bounds.center() == Vec3()
    assert bounds.size() == Vec3(2, 4, 6)
    assert bounds.contains(Vec3(1, 0, 0))
    assert not bounds.contains(Vec3(2, 0, 0))
    with pytest.raises(ValueError):
        AABB(Vec3(1, 0, 0), Vec3(-1, 0, 0))


def test_mesh_validation_normals_and_bounds():
    mesh = Mesh(
        [Vertex(Vec3(0, 0, 0)), Vertex(Vec3(1, 0, 0)), Vertex(Vec3(0, 1, 0))],
        [0, 1, 2],
    )
    assert mesh.vertex_count == 3
    assert mesh.triangle_count == 1
    mesh.recalculate_normals()
    assert mesh.vertices[0].normal == Vec3(0, 0, 1)
    assert mesh.bounds.minimum == Vec3(0, 0, 0)
    assert mesh.bounds.maximum == Vec3(1, 1, 0)
    with pytest.raises(ValueError):
        Mesh([Vertex(Vec3())], [0, 1, 2])
    with pytest.raises(IndexError):
        Mesh([Vertex(Vec3())], [1, 0, 0])


def test_cube_primitive():
    cube = Mesh.cube(2.0)
    assert cube.vertex_count == 24
    assert cube.triangle_count == 12
    assert cube.bounds.size == Vec3(2, 2, 2)
    assert all(abs(vertex.normal.length() - 1.0) < 1e-6 for vertex in cube.vertices)
    assert all(vertex.normal.dot(vertex.position) > 0 for vertex in cube.vertices)
    with pytest.raises(ValueError):
        Mesh.cube(0)
