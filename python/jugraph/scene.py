"""Scene transforms, hierarchical nodes, and camera helpers."""

from dataclasses import dataclass, field
import math
from typing import Optional

from ._native import Mat4, Vec3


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


class SceneNode:
    """A lightweight parent/child scene-graph node."""

    def __init__(self, name: str = "Node", transform: Optional[Transform] = None):
        if not isinstance(name, str) or not name:
            raise ValueError("Scene node name must be a non-empty string")
        self.name = name
        self.transform = transform if transform is not None else Transform()
        self.parent: Optional[SceneNode] = None
        self.children: list[SceneNode] = []
        self.mesh_id: int | None = None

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



def draw_scene(renderer, root: SceneNode, camera: Camera, shader_id: int, uniform_name: str = "u_mvp") -> int:
    """Draw uploaded meshes in a scene using each node's world transform.

    Assign each renderable node a GPU mesh handle returned by
    Renderer.upload_mesh(). Meshes are not re-uploaded during scene drawing.
    Returns the number of nodes drawn.
    """
    if not isinstance(root, SceneNode):
        raise TypeError("root must be a SceneNode")
    if not isinstance(camera, Camera):
        raise TypeError("camera must be a Camera")
    if not isinstance(uniform_name, str) or not uniform_name:
        raise ValueError("Uniform name must be a non-empty string")

    view_projection = camera.view_projection_matrix()
    stack = [root]
    drawn = 0
    while stack:
        node = stack.pop()
        if node.mesh_id is not None:
            model_view_projection = view_projection * node.world_matrix()
            renderer.set_uniform_mat4(shader_id, uniform_name, model_view_projection)
            renderer.draw(node.mesh_id, shader_id)
            drawn += 1
        stack.extend(reversed(node.children))
    return drawn
