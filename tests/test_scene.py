import pytest

import jugraph


def test_transform_composes_translation_rotation_and_scale():
    transform = jugraph.Transform(
        position=jugraph.Vec3(2.0, 3.0, 4.0),
        scale=jugraph.Vec3(2.0, 2.0, 2.0),
    )
    matrix = transform.matrix()
    assert matrix.at(0, 3) == pytest.approx(2.0)
    assert matrix.at(1, 3) == pytest.approx(3.0)
    assert matrix.at(2, 3) == pytest.approx(4.0)
    assert matrix.at(0, 0) == pytest.approx(2.0)


def test_scene_node_parent_child_world_transform():
    parent = jugraph.SceneNode("parent", jugraph.Transform(position=jugraph.Vec3(2, 0, 0)))
    child = jugraph.SceneNode("child", jugraph.Transform(position=jugraph.Vec3(0, 3, 0)))
    parent.add_child(child)
    world = child.world_matrix()
    assert world.at(0, 3) == pytest.approx(2.0)
    assert world.at(1, 3) == pytest.approx(3.0)
    assert child.parent is parent


def test_scene_graph_reparenting_and_cycle_protection():
    root = jugraph.SceneNode("root")
    first = jugraph.SceneNode("first")
    second = jugraph.SceneNode("second")
    root.add_child(first)
    root.add_child(second)
    second.add_child(first)
    assert first.parent is second
    with pytest.raises(ValueError, match="cycle"):
        first.add_child(root)


def test_scene_node_remove_child():
    parent = jugraph.SceneNode()
    child = jugraph.SceneNode()
    parent.add_child(child)
    parent.remove_child(child)
    assert child.parent is None
    assert parent.children == []


def test_camera_view_projection_and_look_at():
    camera = jugraph.Camera(
        position=jugraph.Vec3(0, 0, 3),
        target=jugraph.Vec3(0, 0, 0),
        aspect=1.0,
    )
    view = camera.view_matrix()
    assert view.at(2, 3) == pytest.approx(-3.0)
    combined = camera.view_projection_matrix()
    assert combined.at(0, 0) > 0.0


def test_camera_rejects_invalid_aspect():
    with pytest.raises(ValueError, match="aspect"):
        jugraph.Camera(aspect=0.0)


def test_draw_scene_submits_each_node_with_world_mvp():
    class FakeRenderer:
        def __init__(self):
            self.uniforms = []
            self.draws = []

        def set_uniform_mat4(self, shader_id, name, matrix):
            self.uniforms.append((shader_id, name, matrix))

        def draw(self, mesh_id, shader_id):
            self.draws.append((mesh_id, shader_id))

    root = jugraph.SceneNode("root", jugraph.Transform(position=jugraph.Vec3(1, 0, 0)))
    first = jugraph.SceneNode("first", jugraph.Transform(position=jugraph.Vec3(0, 2, 0)))
    second = jugraph.SceneNode("second")
    first.mesh_id = 11
    second.mesh_id = 12
    root.add_child(first)
    root.add_child(second)
    camera = jugraph.Camera(aspect=1.0)
    renderer = FakeRenderer()

    count = jugraph.draw_scene(renderer, root, camera, 7)

    assert count == 2
    assert renderer.draws == [(11, 7), (12, 7)]
    assert [item[1] for item in renderer.uniforms] == ["u_mvp", "u_mvp"]
    expected = camera.view_projection_matrix() * first.world_matrix()
    actual = renderer.uniforms[0][2]
    for row in range(4):
        for column in range(4):
            assert actual.at(row, column) == pytest.approx(expected.at(row, column))


def test_draw_scene_skips_nodes_without_meshes():
    class FakeRenderer:
        def set_uniform_mat4(self, *args):
            raise AssertionError("No mesh means no uniform update")

        def draw(self, *args):
            raise AssertionError("No mesh means no draw call")

    root = jugraph.SceneNode()
    root.add_child(jugraph.SceneNode())
    assert jugraph.draw_scene(FakeRenderer(), root, jugraph.Camera(), 1) == 0


def test_draw_scene_rejects_invalid_root_and_uniform_name():
    with pytest.raises(TypeError, match="root"):
        jugraph.draw_scene(object(), object(), jugraph.Camera(), 1)
    with pytest.raises(ValueError, match="Uniform"):
        jugraph.draw_scene(object(), jugraph.SceneNode(), jugraph.Camera(), 1, "")
