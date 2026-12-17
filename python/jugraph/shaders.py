"""Built-in GLSL shaders for glTF metallic-roughness materials."""

GLTF_VERTEX_SHADER = """#version 330 core
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

uniform mat4 u_mvp;
uniform mat4 u_model;

out vec3 v_world_position;
out vec3 v_world_normal;
out vec2 v_uv;

void main() {
    vec4 world_position = u_model * vec4(a_position, 1.0);
    v_world_position = world_position.xyz;
    v_world_normal = mat3(transpose(inverse(u_model))) * a_normal;
    v_uv = a_uv;
    gl_Position = u_mvp * vec4(a_position, 1.0);
}
"""

GLTF_FRAGMENT_SHADER = """#version 330 core
in vec3 v_world_position;
in vec3 v_world_normal;
in vec2 v_uv;

out vec4 frag_color;

uniform vec4 u_base_color;
uniform float u_roughness;
uniform float u_metallic;
uniform vec3 u_emissive_factor;
uniform vec3 u_light_direction;
uniform vec3 u_light_color;
uniform float u_light_intensity;
uniform vec3 u_ambient_color;
uniform float u_ambient_intensity;

uniform sampler2D u_base_color_texture;
uniform sampler2D u_metallic_roughness_texture;
uniform sampler2D u_normal_texture;
uniform sampler2D u_occlusion_texture;
uniform sampler2D u_emissive_texture;

uniform bool u_has_base_color_texture;
uniform bool u_has_metallic_roughness_texture;
uniform bool u_has_normal_texture;
uniform bool u_has_occlusion_texture;
uniform bool u_has_emissive_texture;

vec3 srgb_to_linear(vec3 value) {
    return pow(max(value, vec3(0.0)), vec3(2.2));
}

vec3 linear_to_srgb(vec3 value) {
    return pow(max(value, vec3(0.0)), vec3(1.0 / 2.2));
}

void main() {
    vec4 base = u_base_color;
    if (u_has_base_color_texture) {
        vec4 texel = texture(u_base_color_texture, v_uv);
        base.rgb *= srgb_to_linear(texel.rgb);
        base.a *= texel.a;
    }

    float roughness = u_roughness;
    float metallic = u_metallic;
    if (u_has_metallic_roughness_texture) {
        vec4 mr = texture(u_metallic_roughness_texture, v_uv);
        roughness *= mr.g;
        metallic *= mr.b;
    }
    roughness = clamp(roughness, 0.04, 1.0);
    metallic = clamp(metallic, 0.0, 1.0);

    vec3 normal = normalize(v_world_normal);
    if (u_has_normal_texture) {
        vec3 dp1 = dFdx(v_world_position);
        vec3 dp2 = dFdy(v_world_position);
        vec2 duv1 = dFdx(v_uv);
        vec2 duv2 = dFdy(v_uv);
        vec3 tangent = normalize(dp1 * duv2.y - dp2 * duv1.y);
        vec3 bitangent = normalize(-dp1 * duv2.x + dp2 * duv1.x);
        vec3 mapped = texture(u_normal_texture, v_uv).xyz * 2.0 - 1.0;
        normal = normalize(mat3(tangent, bitangent, normal) * mapped);
    }

    float occlusion = 1.0;
    if (u_has_occlusion_texture) {
        occlusion = texture(u_occlusion_texture, v_uv).r;
    }

    vec3 light_dir = normalize(-u_light_direction);
    float diffuse_amount = max(dot(normal, light_dir), 0.0);
    vec3 diffuse = base.rgb * (1.0 - metallic) *
        (u_ambient_color * u_ambient_intensity * occlusion +
         u_light_color * u_light_intensity * diffuse_amount);

    vec3 emissive = u_emissive_factor;
    if (u_has_emissive_texture) {
        emissive *= srgb_to_linear(texture(u_emissive_texture, v_uv).rgb);
    }

    vec3 color = diffuse + emissive;
    frag_color = vec4(linear_to_srgb(color), base.a);
}
"""


def create_gltf_shader(renderer):
    """Create the built-in glTF material shader and return its renderer ID."""
    return renderer.create_shader(GLTF_VERTEX_SHADER, GLTF_FRAGMENT_SHADER)
