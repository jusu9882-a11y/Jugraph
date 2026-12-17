import pytest
import jugraph
from jugraph.gltf_scene import GLTFSkin
from jugraph.scene import _skin_palette


def test_skin_palette_combines_mesh_space_joint_world_and_inverse_bind():
    root = jugraph.SceneNode("root")
    mesh = jugraph.SceneNode("mesh", jugraph.Transform(position=jugraph.Vec3(2, 0, 0)))
    joint = jugraph.SceneNode("joint", jugraph.Transform(position=jugraph.Vec3(3, 0, 0)))
    root.add_child(mesh)
    root.add_child(joint)
    mesh.skin = GLTFSkin([joint], [(1, 0, 0, 0, 0, 1, 0, 0,
                                   0, 0, 1, 0, 0, 0, 0, 1)])

    palette = _skin_palette(mesh)

    assert len(palette) == 1
    assert palette[0].at(0, 3) == pytest.approx(1.0)
    assert palette[0].at(1, 3) == pytest.approx(0.0)


def test_skin_palette_rejects_singular_mesh_transform():
    mesh = jugraph.SceneNode("mesh", jugraph.Transform(scale=jugraph.Vec3(0, 1, 1)))
    joint = jugraph.SceneNode("joint")
    mesh.skin = GLTFSkin([joint], [(1, 0, 0, 0, 0, 1, 0, 0,
                                   0, 0, 1, 0, 0, 0, 0, 1)])
    with pytest.raises(ValueError, match="invertible"):
        _skin_palette(mesh)


def test_draw_scene_uploads_joint_palette_and_model_matrix():
    root = jugraph.SceneNode("root")
    mesh = jugraph.SceneNode("mesh")
    joint = jugraph.SceneNode("joint", jugraph.Transform(position=jugraph.Vec3(1, 0, 0)))
    root.add_child(mesh)
    root.add_child(joint)
    mesh.mesh_ids = [7]
    mesh.skin = GLTFSkin([joint], [(1, 0, 0, 0, 0, 1, 0, 0,
                                   0, 0, 1, 0, 0, 0, 0, 1)])

    class Renderer:
        def __init__(self):
            self.matrices = []
            self.flags = []
        def set_uniform_mat4(self, shader, name, value):
            self.matrices.append((name, value))
        def set_uniform_int(self, shader, name, value):
            self.flags.append((name, value))
        def draw(self, mesh_id, shader_id):
            pass

    renderer = Renderer()
    assert jugraph.draw_scene(renderer, root, jugraph.Camera(), 1) == 1
    assert ("u_skinning_enabled", 1) in renderer.flags
    assert any(name == "u_model" for name, _ in renderer.matrices)
    joint_matrices = [matrix for name, matrix in renderer.matrices if name == "u_joint_matrices[0]"]
    assert len(joint_matrices) == 1
    assert joint_matrices[0].at(0, 3) == pytest.approx(1.0)


def test_unskinned_scene_disables_skinning():
    root = jugraph.SceneNode("root")
    node = jugraph.SceneNode("mesh")
    node.mesh_ids = [3]
    root.add_child(node)

    class Renderer:
        def __init__(self):
            self.flags = []
        def set_uniform_int(self, shader, name, value):
            if name == "u_skinning_enabled":
                self.flags.append(value)
        def set_uniform_mat4(self, *args):
            pass
        def set_uniform_vec4(self, *args):
            pass
        def set_uniform_vec3(self, *args):
            pass
        def set_uniform_float(self, *args):
            pass
        def draw(self, *args):
            pass

    renderer = Renderer()
    jugraph.draw_scene(renderer, root, jugraph.Camera(), 1)
    assert renderer.flags == [0]
