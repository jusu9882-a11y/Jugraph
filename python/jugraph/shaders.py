"""Built-in GLSL shaders for glTF metallic-roughness materials."""

GLTF_VERTEX_SHADER = """#version 330 core
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in uvec4 a_joints;
layout(location = 4) in vec4 a_weights;
layout(location = 5) in vec3 a_morph_position_0;
layout(location = 6) in vec3 a_morph_normal_0;
layout(location = 7) in vec3 a_morph_position_1;
layout(location = 8) in vec3 a_morph_normal_1;
layout(location = 9) in vec3 a_morph_position_2;
layout(location = 10) in vec3 a_morph_normal_2;
layout(location = 11) in vec3 a_morph_position_3;
layout(location = 12) in vec3 a_morph_normal_3;

uniform bool u_morphing_enabled;
uniform vec4 u_morph_weights;
uniform bool u_skinning_enabled;
uniform mat4 u_joint_matrices[64];

uniform mat4 u_mvp;
uniform mat4 u_model;

out vec3 v_world_position;
out vec3 v_world_normal;
out vec2 v_uv;

void main() {
    vec3 morphed_position=a_position;
    vec3 morphed_normal=a_normal;
    if(u_morphing_enabled){
        morphed_position += a_morph_position_0*u_morph_weights.x+a_morph_position_1*u_morph_weights.y+a_morph_position_2*u_morph_weights.z+a_morph_position_3*u_morph_weights.w;
        morphed_normal += a_morph_normal_0*u_morph_weights.x+a_morph_normal_1*u_morph_weights.y+a_morph_normal_2*u_morph_weights.z+a_morph_normal_3*u_morph_weights.w;
    }
    mat4 skin_matrix = mat4(1.0);
    if (u_skinning_enabled) {
        skin_matrix = mat4(0.0);
        skin_matrix += u_joint_matrices[a_joints.x] * a_weights.x;
        skin_matrix += u_joint_matrices[a_joints.y] * a_weights.y;
        skin_matrix += u_joint_matrices[a_joints.z] * a_weights.z;
        skin_matrix += u_joint_matrices[a_joints.w] * a_weights.w;
    }
    vec4 skinned_position = skin_matrix * vec4(morphed_position, 1.0);
    vec3 skinned_normal = mat3(skin_matrix) * morphed_normal;
    vec4 world_position = u_model * skinned_position;
    v_world_position = world_position.xyz;
    v_world_normal = mat3(transpose(inverse(u_model))) * skinned_normal;
    v_uv = a_uv;
    gl_Position = u_mvp * skinned_position;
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
uniform vec3 u_camera_position;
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
uniform int u_alpha_mode; // 0 = OPAQUE, 1 = MASK, 2 = BLEND
uniform float u_alpha_cutoff;
uniform bool u_double_sided;
uniform float u_normal_scale;
uniform float u_occlusion_strength;

vec3 srgb_to_linear(vec3 value) {
    value = max(value, vec3(0.0));
    bvec3 cutoff = lessThanEqual(value, vec3(0.04045));
    vec3 low = value / 12.92;
    vec3 high = pow((value + 0.055) / 1.055, vec3(2.4));
    return mix(high, low, cutoff);
}

vec3 linear_to_srgb(vec3 value) {
    value = max(value, vec3(0.0));
    bvec3 cutoff = lessThanEqual(value, vec3(0.0031308));
    vec3 low = value * 12.92;
    vec3 high = 1.055 * pow(value, vec3(1.0 / 2.4)) - 0.055;
    return mix(high, low, cutoff);
}

void main() {
    vec4 base = u_base_color;
    if (u_has_base_color_texture) {
        vec4 texel = texture(u_base_color_texture, v_uv);
        base.rgb *= srgb_to_linear(texel.rgb);
        base.a *= texel.a;
    }

    if (u_alpha_mode == 0) base.a = 1.0;
    if (u_alpha_mode == 1 && base.a < u_alpha_cutoff) discard;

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
        mapped.xy *= u_normal_scale;
        normal = normalize(mat3(tangent, bitangent, normal) * mapped);
    }

    float occlusion = 1.0;
    if (u_has_occlusion_texture) {
        float sampled_occlusion = texture(u_occlusion_texture, v_uv).r;
        occlusion = mix(1.0, sampled_occlusion, u_occlusion_strength);
    }

    if (u_double_sided && !gl_FrontFacing) normal = -normal;

    vec3 light_dir = normalize(-u_light_direction);
    vec3 view_dir = normalize(u_camera_position - v_world_position);
    vec3 halfway_dir = normalize(view_dir + light_dir);
    float n_dot_l = max(dot(normal, light_dir), 0.0);
    float n_dot_v = max(dot(normal, view_dir), 0.001);
    float n_dot_h = max(dot(normal, halfway_dir), 0.0);
    float v_dot_h = max(dot(view_dir, halfway_dir), 0.0);

    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;
    float denominator = n_dot_h * n_dot_h * (alpha2 - 1.0) + 1.0;
    float distribution = alpha2 / max(3.14159265 * denominator * denominator, 0.001);
    float geometry_k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    float geometry_v = n_dot_v / (n_dot_v * (1.0 - geometry_k) + geometry_k);
    float geometry_l = n_dot_l / (n_dot_l * (1.0 - geometry_k) + geometry_k);
    float geometry = geometry_v * geometry_l;

    vec3 f0 = mix(vec3(0.04), base.rgb, metallic);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - v_dot_h, 5.0);
    vec3 specular = distribution * geometry * fresnel /
        max(4.0 * n_dot_v * max(n_dot_l, 0.001), 0.001);
    vec3 diffuse_weight = (1.0 - fresnel) * (1.0 - metallic);
    vec3 direct = (diffuse_weight * base.rgb / 3.14159265 + specular) *
        u_light_color * u_light_intensity * n_dot_l;
    vec3 ambient = base.rgb * (1.0 - metallic) *
        u_ambient_color * u_ambient_intensity * occlusion;

    vec3 emissive = u_emissive_factor;
    if (u_has_emissive_texture) {
        emissive *= srgb_to_linear(texture(u_emissive_texture, v_uv).rgb);
    }

    vec3 color = direct + ambient + emissive;
    frag_color = vec4(linear_to_srgb(color), base.a);
}
"""


def create_gltf_shader(renderer):
    """Create the built-in glTF material shader and return its renderer ID."""
    return renderer.create_shader(GLTF_VERTEX_SHADER, GLTF_FRAGMENT_SHADER)
