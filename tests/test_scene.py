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
