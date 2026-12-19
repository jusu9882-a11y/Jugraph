from jugraph import Camera, MorphTarget, SceneNode, Vec3, draw_scene
from jugraph.gltf_scene import GLTFScene, GLTFSkin, upload_gltf_scene
from jugraph.shaders import GLTF_VERTEX_SHADER


class RecordingRenderer:
    def __init__(self):
        self.uniforms = {}
        self.uploaded = []
        self.drawn = []

    def set_uniform_int(self, shader, name, value): self.uniforms[name] = value
    def set_uniform_float(self, shader, name, value): self.uniforms[name] = value
    def set_uniform_vec4(self, shader, name, value): self.uniforms[name] = value
    def set_uniform_mat4(self, shader, name, value): self.uniforms[name] = value
    def set_uniform_vec3(self, *args): pass
    def bind_texture(self, *args): pass
    def draw(self, mesh_id, shader_id): self.drawn.append(mesh_id)
    def upload_texture(self, *args): raise AssertionError("No textures expected")
    def upload_mesh(self, mesh): return 17
    def upload_morph_targets(self, mesh_id, positions, normals): self.uploaded.append((mesh_id, positions, normals))
    def destroy_mesh(self, mesh_id): pass
    def destroy_texture(self, texture_id): pass


def test_builtin_vertex_shader_applies_morph_deltas_before_skinning():
    assert "layout(location = 12) in vec3 a_morph_normal_3;" in GLTF_VERTEX_SHADER
    assert "uniform vec4 u_morph_weights;" in GLTF_VERTEX_SHADER
    assert "morphed_position += a_morph_position_0*u_morph_weights.x" in GLTF_VERTEX_SHADER
    assert "a_morph_position_3*u_morph_weights.w" in GLTF_VERTEX_SHADER
    assert "vec4(morphed_position, 1.0)" in GLTF_VERTEX_SHADER


def test_draw_scene_uploads_per_node_morph_weights_and_disables_for_plain_mesh():
    renderer = RecordingRenderer()
    root = SceneNode("root")
    animated = SceneNode("animated")
    animated.mesh_ids = [1]
    animated.morph_targets = [[object()]]
    animated.morph_weights = [0.35]
    plain = SceneNode("plain")
    plain.mesh_ids = [2]
    root.add_child(animated)
    root.add_child(plain)

    assert draw_scene(renderer, root, Camera(), 3) == 2
    assert renderer.uniforms["u_morphing_enabled"] == 0
    weights = renderer.uniforms["u_morph_weights"]
    assert abs(weights.x - 0.35) < 1e-6
    assert renderer.drawn == [1, 2]


def test_gltf_scene_uploads_morph_buffers_for_each_primitive():
    from jugraph import Mesh

    root = SceneNode("root")
    node = SceneNode("morphed")
    node.meshes = [Mesh.cube()]
    node.morph_targets = [[MorphTarget((Vec3(0.0, 0.1, 0.0),) * 24)]]
    node.morph_weights = [0.5]
    root.add_child(node)
    scene = GLTFScene(root, [node.meshes[0]], [], [], [])
    renderer = RecordingRenderer()

    assert upload_gltf_scene(renderer, scene) == [17]
    assert len(renderer.uploaded) == 1
    mesh_id, positions, normals = renderer.uploaded[0]
    assert mesh_id == 17
    assert len(positions) == len(normals) == 1
    assert len(positions[0]) == 24
    assert normals[0] == []


def test_draw_scene_combines_gpu_morphing_and_skinning_for_same_primitive():
    class CombinedRenderer(RecordingRenderer):
        def __init__(self):
            super().__init__()
            self.matrices = []
            self.draw_states = []

        def set_uniform_mat4(self, shader, name, value):
            self.matrices.append((name, value))
            self.uniforms[name] = value

        def draw(self, mesh_id, shader_id):
            self.draw_states.append(dict(self.uniforms))
            self.drawn.append(mesh_id)

    root = SceneNode("root")
    mesh_node = SceneNode("character")
    joint = SceneNode("joint")
    root.add_child(mesh_node)
    root.add_child(joint)
    mesh_node.mesh_ids = [41]
    mesh_node.morph_targets = [[object()]]
    mesh_node.morph_weights = [0.6]
    mesh_node.skin = GLTFSkin(
        [joint],
        [(1, 0, 0, 0, 0, 1, 0, 0,
          0, 0, 1, 0, 0, 0, 0, 1)],
    )

    renderer = CombinedRenderer()
    assert draw_scene(renderer, root, Camera(), 9) == 1

    state = renderer.draw_states[0]
    assert state["u_morphing_enabled"] == 1
    assert state["u_skinning_enabled"] == 1
    weights = state["u_morph_weights"]
    assert abs(weights.x - 0.6) < 1e-6
    assert (weights.y, weights.z, weights.w) == (0.0, 0.0, 0.0)
    assert "u_joint_matrices[0]" in state
    assert renderer.uniforms["u_morphing_enabled"] == 0
    assert renderer.drawn == [41]


def test_builtin_shader_applies_morph_deltas_before_joint_skinning():
    morph_position = GLTF_VERTEX_SHADER.index("morphed_position += ")
    skin_transform = GLTF_VERTEX_SHADER.index("skin_matrix * vec4(morphed_position, 1.0)")
    assert morph_position < skin_transform
    assert "skin_matrix += u_joint_matrices[a_joints.x] * a_weights.x;" in GLTF_VERTEX_SHADER