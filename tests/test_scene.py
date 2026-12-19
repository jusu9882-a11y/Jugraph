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

        def set_uniform_int(self, *args):
            pass

        def set_uniform_vec3(self, *args):
            pass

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


def test_material_validates_and_exposes_surface_parameters():
    material = jugraph.Material(jugraph.Vec4(0.2, 0.4, 0.8, 1.0), roughness=0.35, metallic=0.7)
    assert material.base_color == jugraph.Vec4(0.2, 0.4, 0.8, 1.0)
    assert material.roughness == pytest.approx(0.35)
    assert material.metallic == pytest.approx(0.7)
    with pytest.raises(ValueError, match="roughness"):
        jugraph.Material(roughness=1.1)
    with pytest.raises(ValueError, match="metallic"):
        jugraph.Material(metallic=-0.1)


def test_directional_and_ambient_light_validation():
    light = jugraph.DirectionalLight(direction=jugraph.Vec3(0, -4, 0), intensity=2.0)
    assert light.direction.length() == pytest.approx(1.0)
    assert light.intensity == pytest.approx(2.0)
    with pytest.raises(ValueError, match="non-zero"):
        jugraph.DirectionalLight(direction=jugraph.Vec3())
    with pytest.raises(ValueError, match="intensity"):
        jugraph.AmbientLight(intensity=-1.0)


def test_draw_scene_uploads_material_and_light_uniforms():
    class FakeRenderer:
        def __init__(self):
            self.calls = []
        def set_uniform_mat4(self, *args):
            self.calls.append(("mat4", args))
        def set_uniform_int(self, *args):
            self.calls.append(("int", args))
        def set_uniform_vec3(self, *args):
            self.calls.append(("vec3", args))
        def set_uniform_vec4(self, *args):
            self.calls.append(("vec4", args))
        def set_uniform_float(self, *args):
            self.calls.append(("float", args))
        def set_uniform_int(self, *args):
            self.calls.append(("int", args))
        def bind_texture(self, *args):
            self.calls.append(("bind", args))
        def draw(self, *args):
            self.calls.append(("draw", args))

    root = jugraph.SceneNode()
    node = jugraph.SceneNode("lit-cube")
    node.mesh_id = 3
    node.material = jugraph.Material(jugraph.Vec4(0.8, 0.2, 0.1, 1.0), 0.4, 0.1)
    root.add_child(node)
    directional = jugraph.DirectionalLight()
    ambient = jugraph.AmbientLight(intensity=0.25)
    renderer = FakeRenderer()

    assert jugraph.draw_scene(renderer, root, jugraph.Camera(), 9,
                              directional_light=directional, ambient_light=ambient) == 1
    names = [call[1][1] for call in renderer.calls if call[0] in ("vec3", "vec4", "float")]
    assert names == [
        "u_light_direction", "u_light_color", "u_light_intensity",
        "u_ambient_color", "u_ambient_intensity",
        "u_camera_position", "u_base_color", "u_roughness", "u_metallic", "u_emissive_factor",
        "u_alpha_cutoff", "u_normal_scale", "u_occlusion_strength",
    ]
    assert renderer.calls[-1] == ("draw", (3, 9))



def test_draw_scene_optionally_uploads_world_model_matrix():
    class FakeRenderer:
        def __init__(self):
            self.uniforms = []
            self.draws = []

        def set_uniform_mat4(self, shader_id, name, matrix):
            self.uniforms.append((shader_id, name, matrix))

        def set_uniform_int(self, *args):
            pass

        def set_uniform_vec3(self, *args):
            pass

        def draw(self, mesh_id, shader_id):
            self.draws.append((mesh_id, shader_id))

    root = jugraph.SceneNode("root", jugraph.Transform(position=jugraph.Vec3(2, 0, 0)))
    node = jugraph.SceneNode("mesh", jugraph.Transform(position=jugraph.Vec3(0, 3, 0)))
    node.mesh_id = 5
    root.add_child(node)
    renderer = FakeRenderer()

    assert jugraph.draw_scene(
        renderer, root, jugraph.Camera(), 4, model_uniform_name="u_model"
    ) == 1
    assert [entry[1] for entry in renderer.uniforms] == ["u_mvp", "u_model"]
    model = renderer.uniforms[1][2]
    assert model.at(0, 3) == pytest.approx(2.0)
    assert model.at(1, 3) == pytest.approx(3.0)


def test_draw_scene_rejects_empty_model_uniform_name():
    with pytest.raises(ValueError, match="Model uniform"):
        jugraph.draw_scene(
            object(), jugraph.SceneNode(), jugraph.Camera(), 1, model_uniform_name=""
        )



def test_material_and_light_reject_wrong_vector_types():
    with pytest.raises(TypeError, match="base_color"):
        jugraph.Material(base_color=jugraph.Vec3())
    with pytest.raises(TypeError, match="direction and color"):
        jugraph.DirectionalLight(direction=(0, -1, 0))
    with pytest.raises(TypeError, match="Ambient light color"):
        jugraph.AmbientLight(color=(1, 1, 1))


def test_draw_scene_renders_all_mesh_handles_on_a_node():
    class FakeRenderer:
        def __init__(self):
            self.draws = []
            self.colors = []

        def set_uniform_mat4(self, *args):
            pass

        def set_uniform_vec4(self, shader_id, name, value):
            self.colors.append(value)

        def set_uniform_float(self, *args):
            pass

        def set_uniform_vec3(self, *args):
            pass

        def set_uniform_int(self, *args):
            pass

        def bind_texture(self, *args):
            pass

        def draw(self, mesh_id, shader_id):
            self.draws.append((mesh_id, shader_id))

    root = jugraph.SceneNode("root")
    node = jugraph.SceneNode("multi-primitive")
    node.mesh_ids = [11, 12]
    node.materials = [
        jugraph.Material(jugraph.Vec4(1, 0, 0, 1)),
        jugraph.Material(jugraph.Vec4(0, 1, 0, 1)),
    ]
    root.add_child(node)
    renderer = FakeRenderer()
    assert jugraph.draw_scene(renderer, root, jugraph.Camera(), 5) == 2
    assert renderer.draws == [(11, 5), (12, 5)]
    assert renderer.colors == [
        jugraph.Vec4(1, 0, 0, 1),
        jugraph.Vec4(0, 1, 0, 1),
    ]
