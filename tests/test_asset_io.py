import pytest

from jugraph import Mesh, Vec2, Vec3, Vertex, load_obj, save_obj


def test_load_obj_triangulates_quad_and_reads_attributes(tmp_path):
    path = tmp_path / "quad.obj"
    path.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "vn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\n",
        encoding="utf-8",
    )
    mesh = load_obj(path)
    assert mesh.vertex_count == 4
    assert mesh.triangle_count == 2
    assert mesh.vertices[2].uv == Vec2(1, 1)
    assert mesh.vertices[0].normal == Vec3(0, 0, 1)


def test_load_obj_supports_negative_indices_and_generates_normals(tmp_path):
    path = tmp_path / "negative.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n", encoding="utf-8")
    mesh = load_obj(path)
    assert mesh.triangle_count == 1
    assert mesh.vertices[0].normal == Vec3(0, 0, 1)


def test_load_obj_splits_vertices_at_uv_seams(tmp_path):
    path = tmp_path / "seam.obj"
    path.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\nvt 0.5 0.5\n"
        "f 1/1 2/2 3/3\nf 1/4 3/3 2/2\n",
        encoding="utf-8",
    )
    assert load_obj(path).vertex_count == 4


@pytest.mark.parametrize(
    "body",
    [
        "v 0 0 0\nf 1 2 3\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 2 3\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n",
        "v nan 0 0\n",
    ],
)
def test_load_obj_rejects_invalid_data(tmp_path, body):
    path = tmp_path / "invalid.obj"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        load_obj(path)


def test_load_obj_requires_faces(tmp_path):
    path = tmp_path / "points.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no faces"):
        load_obj(path)


def test_save_and_reload_obj_round_trip(tmp_path):
    mesh = Mesh(
        [
            Vertex(Vec3(0, 0, 0), Vec3(0, 0, 1), Vec2(0, 0)),
            Vertex(Vec3(1, 0, 0), Vec3(0, 0, 1), Vec2(1, 0)),
            Vertex(Vec3(0, 1, 0), Vec3(0, 0, 1), Vec2(0, 1)),
        ],
        [0, 1, 2],
    )
    destination = save_obj(mesh, tmp_path / "nested" / "triangle.obj")
    restored = load_obj(destination)
    assert restored.vertex_count == mesh.vertex_count
    assert restored.indices == mesh.indices
    for actual, expected in zip(restored.vertices, mesh.vertices):
        assert actual.position == expected.position
        assert actual.normal == expected.normal
        assert actual.uv == expected.uv


def test_save_obj_validates_mesh(tmp_path):
    with pytest.raises(TypeError):
        save_obj(object(), tmp_path / "bad.obj")
    with pytest.raises(ValueError):
        save_obj(Mesh([], []), tmp_path / "empty.obj")


def test_load_obj_preserves_supplied_normals_when_generating_missing_ones(tmp_path):
    path = tmp_path / "mixed-normals.obj"
    path.write_text(
        "v 0 0 0\\nv 1 0 0\\nv 0 1 0\\"
        "vn 0 1 0\\nf 1//1 2 3\\",
        encoding="utf-8",
    )
    mesh = load_obj(path)
    assert mesh.vertices[0].normal == Vec3(0, 1, 0)
    assert mesh.vertices[1].normal == Vec3(0, 0, 1)
    assert mesh.vertices[2].normal == Vec3(0, 0, 1)
