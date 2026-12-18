"""glTF 2.0 morph-target accessor import."""

from pathlib import Path

from ._native import Vec3
from .gltf import _accessor_values, _load_buffers, _read_container
from .morph import MorphTarget


def load_gltf_morph_targets(path):
    """Return morph targets grouped by glTF mesh and primitive.

    Each primitive entry is a tuple of MorphTarget objects. POSITION deltas
    are required by glTF; NORMAL deltas are imported when present. Accessors
    must be FLOAT VEC3 and match the primitive's base POSITION vertex count.
    """
    source = Path(path)
    document, binary = _read_container(source)
    if (not isinstance(document, dict) or not isinstance(document.get("asset"), dict)
            or document["asset"].get("version") != "2.0"):
        raise ValueError(f"{source}: expected a glTF 2.0 asset document")
    buffers = _load_buffers(document, source, binary)
    grouped = []
    for mesh_index, mesh_desc in enumerate(document.get("meshes", [])):
        if not isinstance(mesh_desc, dict) or not isinstance(mesh_desc.get("primitives", []), list):
            raise ValueError(f"{source}: mesh {mesh_index} must contain a primitives array")
        primitive_targets = []
        for primitive_index, primitive in enumerate(mesh_desc.get("primitives", [])):
            label = f"{source}: mesh {mesh_index}, primitive {primitive_index}"
            if not isinstance(primitive, dict):
                raise ValueError(f"{label}: primitive must be an object")
            attributes = primitive.get("attributes", {})
            if not isinstance(attributes, dict) or "POSITION" not in attributes:
                raise ValueError(f"{label}: POSITION attribute is required")
            base_positions, base_type = _accessor_values(
                document, buffers, attributes["POSITION"], "VEC3", label
            )
            if base_type != 5126:
                raise ValueError(f"{label}: POSITION must use FLOAT components")
            descriptors = primitive.get("targets", [])
            if not isinstance(descriptors, list):
                raise ValueError(f"{label}: targets must be an array")
            targets = []
            for target_index, descriptor in enumerate(descriptors):
                target_label = f"{label}, morph target {target_index}"
                if not isinstance(descriptor, dict) or "POSITION" not in descriptor:
                    raise ValueError(f"{target_label}: POSITION delta is required")
                positions, position_type = _accessor_values(
                    document, buffers, descriptor["POSITION"], "VEC3", target_label
                )
                if position_type != 5126 or len(positions) != len(base_positions):
                    raise ValueError(f"{target_label}: POSITION deltas must be FLOAT VEC3 matching base vertices")
                normals = ()
                if "NORMAL" in descriptor:
                    values, normal_type = _accessor_values(
                        document, buffers, descriptor["NORMAL"], "VEC3", target_label
                    )
                    if normal_type != 5126 or len(values) != len(base_positions):
                        raise ValueError(f"{target_label}: NORMAL deltas must be FLOAT VEC3 matching base vertices")
                    normals = tuple(Vec3(*value) for value in values)
                if "TANGENT" in descriptor:
                    raise ValueError(f"{target_label}: TANGENT morph deltas are not supported yet")
                targets.append(MorphTarget(
                    tuple(Vec3(*value) for value in positions), normals
                ))
            primitive_targets.append(tuple(targets))
        grouped.append(tuple(primitive_targets))
    return tuple(grouped)
