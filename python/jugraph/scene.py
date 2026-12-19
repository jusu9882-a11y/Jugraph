"""Scene transforms, materials, lights, and camera helpers."""

from dataclasses import dataclass, field
import math
from typing import Optional

from ._native import Mat4, Vec3, Vec4


def _finite_vector(values, label):
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError(label + " components must be finite")


@dataclass
class Transform:
    """Local position, Euler rotation (radians), and scale."""

    position: Vec3 = field(default_factory=Vec3)
    rotation: Vec3 = field(default_factory=Vec3)
    scale: Vec3 = field(default_factory=lambda: Vec3(1.0, 1.0, 1.0))

    def matrix(self) -> Mat4:
        """Build a local transform using T * Rz * Ry * Rx * S."""
        return (
            Mat4.translation(self.position.x, self.position.y, self.position.z)
            * Mat4.rotation_z(self.rotation.z)
            * Mat4.rotation_y(self.rotation.y)
            * Mat4.rotation_x(self.rotation.x)
            * Mat4.scaling(self.scale.x, self.scale.y, self.scale.z)
        )


@dataclass
class Material:
    """Basic surface parameters consumed by a JUGRAPH-compatible shader.

    roughness and metallic are normalized to [0, 1]. The initial lighting
    example uses base_color; roughness and metallic are exposed for the
    physically based material pipeline planned for a later renderer phase.
    """

    base_color: Vec4 = field(default_factory=lambda: Vec4(1.0, 1.0, 1.0, 1.0))
    roughness: float = 0.5
    metallic: float = 0.0

    def __post_init__(self):
        if not isinstance(self.base_color, Vec4):
            raise TypeError("Material base_color must be a Vec4")
        _finite_vector(
            (self.base_color.x, self.base_color.y, self.base_color.z, self.base_color.w),
            "Material color",
        )
        self.roughness = float(self.roughness)
        self.metallic = float(self.metallic)
        if not math.isfinite(self.roughness) or not 0.0 <= self.roughness <= 1.0:
            raise ValueError("Material roughness must be between 0 and 1")
        if not math.isfinite(self.metallic) or not 0.0 <= self.metallic <= 1.0:
            raise ValueError("Material metallic must be between 0 and 1")


@dataclass
class DirectionalLight:
    """Directional light; direction points in the direction light rays travel."""

    direction: Vec3 = field(default_factory=lambda: Vec3(-0.5, -1.0, -0.3))
    color: Vec3 = field(default_factory=lambda: Vec3(1.0, 1.0, 1.0))
    intensity: float = 1.0

    def __post_init__(self):
        if not isinstance(self.direction, Vec3) or not isinstance(self.color, Vec3):
            raise TypeError("Directional light direction and color must be Vec3 values")
        _finite_vector((self.direction.x, self.direction.y, self.direction.z), "Light direction")
        _finite_vector((self.color.x, self.color.y, self.color.z), "Light color")
        if self.direction.length_squared() <= 1.0e-12:
            raise ValueError("Directional light direction must be non-zero")
        self.direction = self.direction.normalized()
        self.intensity = float(self.intensity)
        if not math.isfinite(self.intensity) or self.intensity < 0.0:
            raise ValueError("Light intensity must be finite and non-negative")


@dataclass
class AmbientLight:
    """Uniform ambient illumination."""

    color: Vec3 = field(default_factory=lambda: Vec3(1.0, 1.0, 1.0))
    intensity: float = 0.2

    def __post_init__(self):
        if not isinstance(self.color, Vec3):
            raise TypeError("Ambient light color must be a Vec3")
        _finite_vector((self.color.x, self.color.y, self.color.z), "Ambient color")
        self.intensity = float(self.intensity)
        if not math.isfinite(self.intensity) or self.intensity < 0.0:
            raise ValueError("Ambient intensity must be finite and non-negative")


class SceneNode:
    """A lightweight parent/child scene-graph node."""

    def __init__(self, name: str = "Node", transform: Optional[Transform] = None):
        if not isinstance(name, str) or not name:
            raise ValueError("Scene node name must be a non-empty string")
        self.name = name
        self.transform = transform if transform is not None else Transform()
        self.parent: Optional[SceneNode] = None
        self.children: list[SceneNode] = []
        self.mesh_id: Optional[int] = None
        self.mesh_ids: list = []
        self.meshes: list = []
        self.materials: list = []
        self.material: Optional[Material] = None
        # glTF mesh default morph weights, populated by load_gltf_scene.
        self.morph_weights: list[float] = []
        self.morph_targets: list = []

    def add_child(self, child: "SceneNode") -> None:
        if not isinstance(child, SceneNode):
            raise TypeError("child must be a SceneNode")
        if child is self:
            raise ValueError("A scene node cannot parent itself")
        ancestor: Optional[SceneNode] = self
        while ancestor is not None:
            if ancestor is child:
                raise ValueError("Adding this child would create a scene cycle")
            ancestor = ancestor.parent
        if child.parent is self:
            return
        if child.parent is not None:
            child.parent.remove_child(child)
        self.children.append(child)
        child.parent = self

    def remove_child(self, child: "SceneNode") -> None:
        if child not in self.children:
            raise ValueError("The supplied node is not a child of this node")
        self.children.remove(child)
        child.parent = None

    def world_matrix(self) -> Mat4:
        local = self.transform.matrix()
        return self.parent.world_matrix() * local if self.parent is not None else local


class Camera:
    """Perspective camera using a right-handed look-at view matrix."""

    def __init__(
        self,
        position: Optional[Vec3] = None,
        target: Optional[Vec3] = None,
        up: Optional[Vec3] = None,
        fov_y_radians: float = math.radians(60.0),
        aspect: float = 16.0 / 9.0,
        near: float = 0.1,
        far: float = 1000.0,
    ):
        self.position = position if position is not None else Vec3(0.0, 0.0, 3.0)
        self.target = target if target is not None else Vec3()
        self.up = up if up is not None else Vec3(0.0, 1.0, 0.0)
        self.fov_y_radians = float(fov_y_radians)
        self.aspect = float(aspect)
        self.near = float(near)
        self.far = float(far)
        self._validate_projection()

    def _validate_projection(self) -> None:
        if not math.isfinite(self.aspect) or self.aspect <= 0.0:
            raise ValueError("Camera aspect ratio must be positive and finite")
        if not math.isfinite(self.fov_y_radians) or not 0.0 < self.fov_y_radians < math.pi:
            raise ValueError("Camera field of view must be between zero and pi")
        if not (0.0 < self.near < self.far):
            raise ValueError("Camera clipping planes require 0 < near < far")

    def view_matrix(self) -> Mat4:
        return Mat4.look_at(self.position, self.target, self.up)

    def projection_matrix(self) -> Mat4:
        self._validate_projection()
        return Mat4.perspective(self.fov_y_radians, self.aspect, self.near, self.far)

    def view_projection_matrix(self) -> Mat4:
        return self.projection_matrix() * self.view_matrix()



def _inverse_matrix4(matrix):
    """Invert a nonsingular 4x4 matrix using pivoted Gauss-Jordan elimination."""
    rows = [[float(matrix.at(r, c)) for c in range(4)] +
            [1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    for column in range(4):
        pivot = max(range(column, 4), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) <= 1e-10:
            raise ValueError("Skinned mesh world transform must be invertible")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        rows[column] = [value / divisor for value in rows[column]]
        for row in range(4):
            if row == column:
                continue
            factor = rows[row][column]
            rows[row] = [a - factor * b for a, b in zip(rows[row], rows[column])]
    return Mat4([rows[r][c + 4] for r in range(4) for c in range(4)])


def _gltf_column_major_matrix(values):
    if len(values) != 16:
        raise ValueError("glTF inverse-bind matrix must contain 16 values")
    return Mat4([float(values[c * 4 + r]) for r in range(4) for c in range(4)])


def _skin_palette(mesh_node):
    skin = getattr(mesh_node, "skin", None)
    if skin is None:
        return ()
    joints = skin.joints
    inverse_binds = skin.inverse_bind_matrices
    if len(joints) != len(inverse_binds):
        raise ValueError("Skin joint and inverse-bind matrix counts do not match")
    if len(joints) > 64:
        raise ValueError("Built-in glTF shader supports at most 64 joints per skin")
    inverse_mesh = _inverse_matrix4(mesh_node.world_matrix())
    return tuple(
        inverse_mesh * joint.world_matrix() * _gltf_column_major_matrix(inverse_bind)
        for joint, inverse_bind in zip(joints, inverse_binds)
    )


def draw_scene(
    renderer,
    root: SceneNode,
    camera: Camera,
    shader_id: int,
    uniform_name: str = "u_mvp",
    directional_light: Optional[DirectionalLight] = None,
    ambient_light: Optional[AmbientLight] = None,
    model_uniform_name: Optional[str] = None,
) -> int:
    """Draw scene meshes and optionally upload lighting/material uniforms.

    Lighting uniform names are u_light_direction, u_light_color,
    u_light_intensity, u_ambient_color, and u_ambient_intensity.
    Per-node material names are u_base_color, u_roughness, and u_metallic.
    Set model_uniform_name (for example "u_model") to upload each world model
    matrix; GLSL can use mat3(transpose(inverse(u_model))) to transform normals.
    Returns the number of nodes drawn.
    """
    if not isinstance(root, SceneNode):
        raise TypeError("root must be a SceneNode")
    if not isinstance(camera, Camera):
        raise TypeError("camera must be a Camera")
    if not isinstance(uniform_name, str) or not uniform_name:
        raise ValueError("Uniform name must be a non-empty string")
    if model_uniform_name is not None and (not isinstance(model_uniform_name, str) or not model_uniform_name):
        raise ValueError("Model uniform name must be a non-empty string or None")
    if directional_light is not None and not isinstance(directional_light, DirectionalLight):
        raise TypeError("directional_light must be a DirectionalLight or None")
    if ambient_light is not None and not isinstance(ambient_light, AmbientLight):
        raise TypeError("ambient_light must be an AmbientLight or None")

    if directional_light is not None:
        renderer.set_uniform_vec3(shader_id, "u_light_direction", directional_light.direction)
        renderer.set_uniform_vec3(shader_id, "u_light_color", directional_light.color)
        renderer.set_uniform_float(shader_id, "u_light_intensity", directional_light.intensity)
    if ambient_light is not None:
        renderer.set_uniform_vec3(shader_id, "u_ambient_color", ambient_light.color)
        renderer.set_uniform_float(shader_id, "u_ambient_intensity", ambient_light.intensity)

    view_projection = camera.view_projection_matrix()
    stack = [root]
    drawn = 0
    while stack:
        node = stack.pop()
        mesh_ids = list(node.mesh_ids)
        if not mesh_ids and node.mesh_id is not None:
            mesh_ids = [node.mesh_id]
        if mesh_ids:
            model_matrix = node.world_matrix()
            model_view_projection = view_projection * model_matrix
            skin_palette = _skin_palette(node)
            renderer.set_uniform_int(shader_id, "u_skinning_enabled", int(bool(skin_palette)))
            if skin_palette:
                if model_uniform_name is None:
                    renderer.set_uniform_mat4(shader_id, "u_model", model_matrix)
                for joint_index, joint_matrix in enumerate(skin_palette):
                    renderer.set_uniform_mat4(shader_id, f"u_joint_matrices[{joint_index}]", joint_matrix)
            for mesh_index, mesh_id in enumerate(mesh_ids):
                primitive_targets = node.morph_targets[mesh_index] if mesh_index < len(node.morph_targets) else ()
                morphing = bool(primitive_targets)
                if morphing:
                    if len(primitive_targets) > 4:
                        raise ValueError("Built-in GPU morphing supports at most four targets per primitive")
                    if len(node.morph_weights) != len(primitive_targets):
                        raise ValueError("Node morph weights must match its primitive morph target count")
                    weights = list(node.morph_weights) + [0.0] * (4 - len(node.morph_weights))
                    renderer.set_uniform_vec4(shader_id, "u_morph_weights", Vec4(*weights))
                    renderer.set_uniform_int(shader_id, "u_morphing_enabled", 1)
                material = node.materials[mesh_index] if mesh_index < len(node.materials) else node.material
                if material is not None and not isinstance(material, Material):
                    raise TypeError("node material entries must be Material values")
                if material is None:
                    for flag in (
                        "u_has_base_color_texture",
                        "u_has_metallic_roughness_texture",
                        "u_has_normal_texture",
                        "u_has_occlusion_texture",
                        "u_has_emissive_texture",
                    ):
                        renderer.set_uniform_int(shader_id, flag, 0)
                renderer.set_uniform_mat4(shader_id, uniform_name, model_view_projection)
                if model_uniform_name is not None:
                    renderer.set_uniform_mat4(shader_id, model_uniform_name, model_matrix)
                if material is not None:
                    if directional_light is None:
                        renderer.set_uniform_vec3(shader_id, "u_light_direction", Vec3(-0.5, -1.0, -0.3).normalized())
                        renderer.set_uniform_vec3(shader_id, "u_light_color", Vec3(1.0, 1.0, 1.0))
                        renderer.set_uniform_float(shader_id, "u_light_intensity", 0.8)
                    if ambient_light is None:
                        renderer.set_uniform_vec3(shader_id, "u_ambient_color", Vec3(1.0, 1.0, 1.0))
                        renderer.set_uniform_float(shader_id, "u_ambient_intensity", 0.2)
                    renderer.set_uniform_vec3(shader_id, "u_camera_position", camera.position)
                    renderer.set_uniform_vec4(shader_id, "u_base_color", material.base_color)
                    renderer.set_uniform_float(shader_id, "u_roughness", material.roughness)
                    renderer.set_uniform_float(shader_id, "u_metallic", material.metallic)
                    renderer.set_uniform_vec3(
                        shader_id, "u_emissive_factor",
                        getattr(material, "emissive_factor", Vec3()),
                    )
                    alpha_mode = getattr(material, "alpha_mode", "OPAQUE")
                    renderer.set_uniform_int(
                        shader_id, "u_alpha_mode",
                        {"OPAQUE": 0, "MASK": 1, "BLEND": 2}.get(alpha_mode, 0),
                    )
                    renderer.set_uniform_float(
                        shader_id, "u_alpha_cutoff", getattr(material, "alpha_cutoff", 0.5)
                    )
                    renderer.set_uniform_int(
                        shader_id, "u_double_sided", int(getattr(material, "double_sided", False))
                    )
                    renderer.set_uniform_float(
                        shader_id, "u_normal_scale", getattr(material, "normal_scale", 1.0)
                    )
                    renderer.set_uniform_float(
                        shader_id, "u_occlusion_strength",
                        getattr(material, "occlusion_strength", 1.0),
                    )
                    texture_uniforms = (
                        ("base_color", "u_base_color_texture", "u_has_base_color_texture"),
                        ("metallic_roughness", "u_metallic_roughness_texture", "u_has_metallic_roughness_texture"),
                        ("normal", "u_normal_texture", "u_has_normal_texture"),
                        ("occlusion", "u_occlusion_texture", "u_has_occlusion_texture"),
                        ("emissive", "u_emissive_texture", "u_has_emissive_texture"),
                    )
                    for unit, (slot, uniform, has_uniform) in enumerate(texture_uniforms):
                        texture_id = getattr(material, "gpu_texture_ids", {}).get(slot)
                        renderer.set_uniform_int(shader_id, has_uniform, int(texture_id is not None))
                        if texture_id is not None:
                            renderer.bind_texture(texture_id, unit)
                            renderer.set_uniform_int(shader_id, uniform, unit)
                else:
                    for flag in (
                        "u_has_base_color_texture",
                        "u_has_metallic_roughness_texture",
                        "u_has_normal_texture",
                        "u_has_occlusion_texture",
                        "u_has_emissive_texture",
                    ):
                        renderer.set_uniform_int(shader_id, flag, 0)
                renderer.draw(mesh_id, shader_id)
                if morphing:
                    renderer.set_uniform_int(shader_id, "u_morphing_enabled", 0)
                drawn += 1
        stack.extend(reversed(node.children))
    return drawn
