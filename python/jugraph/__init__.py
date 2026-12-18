"""JUGRAPH: a Python-first 3D graphics library."""

from ._native import AABB, Engine, Renderer, Mat3, Mat4, Mesh, Quaternion, Triangle, Vec2, Vec3, Vec4, Vertex, Window
from .scene import AmbientLight, Camera, DirectionalLight, Material, SceneNode, Transform, draw_scene
from .animation import AnimationClip, AnimationTrack, Animator, Keyframe
from .animation_blending import AnimationLayer, AnimationMixer
from .io import load_obj, save_obj
from .gltf import load_gltf
from .gltf_scene import GLTFImage, GLTFMaterial, GLTFScene, GLTFSkin, GLTFTexture, GLTFTextureInfo, load_gltf_scene, upload_gltf_scene
from .shaders import GLTF_FRAGMENT_SHADER, GLTF_VERTEX_SHADER, create_gltf_shader
from .gltf_animation import load_gltf_animations
from .morph import MorphTarget, deform_mesh
from .gltf_morph import load_gltf_morph_targets

__version__ = "0.1.0"
__all__ = ["AnimationClip", "AnimationTrack", "Animator", "Keyframe", "AnimationLayer", "AnimationMixer", "AABB", "AmbientLight", "Camera", "DirectionalLight", "Material", "Engine", "Renderer", "SceneNode", "Transform", "draw_scene", "Mat3", "Mat4", "Mesh", "Quaternion", "Triangle", "Vec2", "Vec3", "Vec4", "Vertex", "Window", "load_obj", "save_obj", "load_gltf", "GLTFScene", "GLTFSkin", "GLTFImage", "GLTFMaterial", "GLTFTexture", "GLTFTextureInfo", "load_gltf_scene", "upload_gltf_scene", "load_gltf_animations", "GLTF_VERTEX_SHADER", "GLTF_FRAGMENT_SHADER", "create_gltf_shader", "MorphTarget", "deform_mesh", "load_gltf_morph_targets", "__version__"]
