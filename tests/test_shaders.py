import jugraph


def test_builtin_gltf_shader_declares_all_material_texture_slots():
    fragment = jugraph.GLTF_FRAGMENT_SHADER
    for name in (
        "u_base_color_texture",
        "u_metallic_roughness_texture",
        "u_normal_texture",
        "u_occlusion_texture",
        "u_emissive_texture",
    ):
        assert name in fragment
    assert "u_has_base_color_texture" in fragment
    assert "u_has_normal_texture" in fragment


def test_create_gltf_shader_delegates_to_renderer():
    class FakeRenderer:
        def create_shader(self, vertex_source, fragment_source):
            assert vertex_source == jugraph.GLTF_VERTEX_SHADER
            assert fragment_source == jugraph.GLTF_FRAGMENT_SHADER
            return 42

    assert jugraph.create_gltf_shader(FakeRenderer()) == 42
