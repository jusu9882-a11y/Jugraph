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



def test_builtin_gltf_shader_uses_spec_srgb_transfer_and_material_controls():
    fragment = jugraph.GLTF_FRAGMENT_SHADER
    assert "0.04045" in fragment and "12.92" in fragment
    assert "2.4" in fragment and "0.0031308" in fragment
    assert "u_alpha_cutoff" in fragment and "discard;" in fragment
    assert "u_double_sided && !gl_FrontFacing" in fragment
    assert "mapped.xy *= u_normal_scale" in fragment
    assert "mix(1.0, sampled_occlusion, u_occlusion_strength)" in fragment
