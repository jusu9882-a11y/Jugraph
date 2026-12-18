"""CPU morph-target deformation primitives.

Morph deltas are stored relative to a base mesh, as specified by glTF 2.0.
The returned Mesh is independent; the source mesh and target data are never
mutated. GPU morph buffers and animated weight channels are subsequent steps.
"""
from dataclasses import dataclass
import math

from ._native import Mesh, Vec3, Vertex


@dataclass(frozen=True)
class MorphTarget:
    """One relative vertex morph target with optional normal deltas."""

    positions: tuple
    normals: tuple = ()

    def __post_init__(self):
        positions = tuple(self.positions)
        normals = tuple(self.normals)
        if not positions:
            raise ValueError("Morph target requires position deltas")
        if any(not isinstance(value, Vec3) for value in positions + normals):
            raise TypeError("Morph target deltas must be Vec3 values")
        for value in positions + normals:
            if not all(math.isfinite(float(component)) for component in
                       (value.x, value.y, value.z)):
                raise ValueError("Morph target deltas must be finite")
        if normals and len(normals) != len(positions):
            raise ValueError("Morph target normal and position counts must match")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "normals", normals)


def deform_mesh(mesh, targets, weights):
    """Return a CPU-deformed mesh using weighted relative morph deltas.

    Each target must have one delta per source vertex. Weights are finite
    scalars and are not clamped, allowing additive animation curves.
    """
    if not isinstance(mesh, Mesh):
        raise TypeError("mesh must be a jugraph.Mesh")
    if not isinstance(targets, (list, tuple)):
        raise TypeError("targets must be a list or tuple of MorphTarget values")
    if not isinstance(weights, (list, tuple)):
        raise TypeError("weights must be a list or tuple")
    if len(targets) != len(weights):
        raise ValueError("Morph target and weight counts must match")
    for target in targets:
        if not isinstance(target, MorphTarget):
            raise TypeError("targets entries must be MorphTarget values")
        if len(target.positions) != mesh.vertex_count:
            raise ValueError("Morph target vertex count does not match the mesh")
    normalized_weights = []
    for weight in weights:
        value = float(weight)
        if not math.isfinite(value):
            raise ValueError("Morph weights must be finite")
        normalized_weights.append(value)

    vertices = []
    for vertex_index, source in enumerate(mesh.vertices):
        px, py, pz = source.position.x, source.position.y, source.position.z
        nx, ny, nz = source.normal.x, source.normal.y, source.normal.z
        for target, weight in zip(targets, normalized_weights):
            delta = target.positions[vertex_index]
            px += delta.x * weight
            py += delta.y * weight
            pz += delta.z * weight
            if target.normals:
                delta = target.normals[vertex_index]
                nx += delta.x * weight
                ny += delta.y * weight
                nz += delta.z * weight
        vertex = Vertex(Vec3(px, py, pz), Vec3(nx, ny, nz), source.uv)
        vertex.joints = list(source.joints)
        vertex.weights = source.weights
        vertices.append(vertex)
    return Mesh(vertices, list(mesh.indices))
