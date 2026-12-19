from io import BytesIO

import pytest
from PIL import Image

from jugraph import (
    Camera, GLTFImage, GLTFMaterial, GLTFScene, GLTFTexture,
    GLTFTextureInfo, SceneNode, Vec4, upload_gltf_scene, draw_scene,
)


def png_bytes():
    output = BytesIO()
    Image.new("RGB", (2, 1), (20, 40, 60)).save(output, format="PNG")
    return output.getvalue()


class TextureRenderer:
    def __init__(self, fail_mesh=False):
        self.next_id = 10
        self.uploaded_textures = []
        self.destroyed_textures = []
        self.fail_mesh = fail_mesh
        self.calls = []

    def upload_texture(self, width, height, channels, pixels, min_filter=9987, mag_filter=9729, wrap_s=10497, wrap_t=10497):
        texture_id = self.next_id
        self.next_id += 1
        self.uploaded_textures.append((texture_id, width, height, channels, pixels, min_filter, mag_filter, wrap_s, wrap_t))
        return texture_id

    def destroy_texture(self, texture_id):
        self.destroyed_textures.append(texture_id)

    def upload_mesh(self, mesh):
        if self.fail_mesh:
            raise RuntimeError("mesh upload failed")
        return 99

    def destroy_mesh(self, mesh_id):
        self.calls.append(("destroy_mesh", mesh_id))


def make_scene():
    image = GLTFImage(png_bytes(), "image/png", "test")
    texture = GLTFTexture(image)
    material = GLTFMaterial(
        base_color=Vec4(1, 1, 1, 1),
        base_color_texture=GLTFTextureInfo(0),
    )
    root = SceneNode("Root")
    child = SceneNode("MeshNode")
    child.materials = [material]
    root.add_child(child)
    return GLTFScene(root, [], [material], [image], [texture]), material, texture


def test_upload_gltf_scene_decodes_and_uploads_texture_pixels():
    scene, material, texture = make_scene()
    renderer = TextureRenderer()

    assert upload_gltf_scene(renderer, scene) == []
    assert texture.gpu_id == 10
    assert material.gpu_texture_ids == {"base_color": 10}
    uploaded = renderer.uploaded_textures[0]
    assert uploaded[1:4] == (2, 1, 4)
    assert len(uploaded[4]) == 8
    assert uploaded[5:] == (9987, 9729, 10497, 10497)
    assert uploaded[4][:4] == [20, 40, 60, 255]


def test_upload_gltf_scene_rolls_back_texture_if_mesh_upload_fails():
    scene, material, texture = make_scene()
    scene.root.meshes = [object()]
    renderer = TextureRenderer(fail_mesh=True)

    with pytest.raises(RuntimeError, match="mesh upload failed"):
        upload_gltf_scene(renderer, scene)

    assert renderer.destroyed_textures == [10]
    assert texture.gpu_id is None
    assert material.gpu_texture_ids == {}


def test_draw_scene_binds_material_textures_and_sampler_uniforms():
    scene, material, texture = make_scene()
    material.gpu_texture_ids = {
        "base_color": 10,
        "normal": 11,
        "emissive": 12,
    }
    scene.root.children[0].mesh_ids = [5]

    class DrawRenderer:
        def __init__(self):
            self.calls = []

        def set_uniform_vec4(self, *args):
            pass

        def set_uniform_vec3(self, *args):
            pass

        def set_uniform_float(self, *args):
            self.calls.append(("float", args[1], args[2]))

        def set_uniform_mat4(self, *args):
            pass

        def bind_texture(self, texture_id, unit):
            self.calls.append(("bind", texture_id, unit))

        def set_uniform_int(self, shader_id, name, value):
            self.calls.append(("sampler", name, value))

        def draw(self, *args):
            pass

    renderer = DrawRenderer()
    assert draw_scene(renderer, scene.root, Camera(), 1) == 1
    assert renderer.calls == [
        ("sampler", "u_skinning_enabled", 0),
        ("float", "u_light_intensity", 0.8),
        ("float", "u_ambient_intensity", 0.2),
        ("sampler", "u_skinning_enabled", 0),
        ("float", "u_roughness", 0.5),
        ("float", "u_metallic", 0.0),
        ("sampler", "u_alpha_mode", 0),
        ("float", "u_alpha_cutoff", 0.5),
        ("sampler", "u_double_sided", 0),
        ("float", "u_normal_scale", 1.0),
        ("float", "u_occlusion_strength", 1.0),
        ("sampler", "u_has_base_color_texture", 1),
        ("bind", 10, 0), ("sampler", "u_base_color_texture", 0),
        ("sampler", "u_has_metallic_roughness_texture", 0),
        ("sampler", "u_has_normal_texture", 1),
        ("bind", 11, 2), ("sampler", "u_normal_texture", 2),
        ("sampler", "u_has_occlusion_texture", 0),
        ("sampler", "u_has_emissive_texture", 1),
        ("bind", 12, 4), ("sampler", "u_emissive_texture", 4),
    ]


def test_invalid_glTF_image_bytes_fail_without_leaking_texture_handles():
    scene, material, texture = make_scene()
    texture.image.data = b"not an image"
    renderer = TextureRenderer()

    with pytest.raises(Exception):
        upload_gltf_scene(renderer, scene)

    assert renderer.uploaded_textures == []
    assert texture.gpu_id is None
