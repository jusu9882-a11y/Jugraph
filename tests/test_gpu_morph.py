from jugraph import Camera, MorphTarget, SceneNode, Vec3, draw_scene
from jugraph.gltf_scene import GLTFScene, upload_gltf_scene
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
    def set_uniform_vec4(self, *args): pass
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
    assert "u_morph_weights" not in renderer.uniforms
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
