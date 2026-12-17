"""glTF 2.0 mesh import support.

The first importer milestone reads triangle primitives and their POSITION,
NORMAL, TEXCOORD_0, and index accessors. Scene transforms, materials, skins,
and animations are handled by later asset-pipeline milestones.
"""

from pathlib import Path
import base64
import json
import math
import struct

from ._native import Mesh, Vec2, Vec3, Vec4, Vertex


_COMPONENTS = {
    5120: ("b", 1, True),
    5121: ("B", 1, False),
    5122: ("h", 2, True),
    5123: ("H", 2, False),
    5125: ("I", 4, False),
    5126: ("f", 4, None),
}
_TYPE_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
                "MAT2": 4, "MAT3": 9, "MAT4": 16}
_GLTF_MAGIC = b"glTF"
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942


def _read_container(path):
    raw = path.read_bytes()
    binary_chunk = None
    if path.suffix.lower() != ".glb":
        try:
            return json.loads(raw.decode("utf-8")), None
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid glTF JSON file {path}: {exc}") from exc

    if len(raw) < 12:
        raise ValueError(f"Invalid GLB file {path}: header is truncated")
    magic, version, declared_length = struct.unpack_from("<4sII", raw, 0)
    if magic != _GLTF_MAGIC or version != 2 or declared_length != len(raw):
        raise ValueError(f"Invalid GLB file {path}: invalid header or length")
    offset = 12
    document = None
    while offset < len(raw):
        if offset + 8 > len(raw):
            raise ValueError(f"Invalid GLB file {path}: truncated chunk header")
        chunk_length, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        end = offset + chunk_length
        if end > len(raw):
            raise ValueError(f"Invalid GLB file {path}: chunk exceeds file length")
        chunk = raw[offset:end]
        offset = end
        if chunk_type == _JSON_CHUNK:
            if document is not None:
                raise ValueError(f"Invalid GLB file {path}: duplicate JSON chunk")
            try:
                document = json.loads(chunk.rstrip(b" \t\r\n").decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid GLB JSON chunk: {exc}") from exc
        elif chunk_type == _BIN_CHUNK and binary_chunk is None:
            binary_chunk = chunk
    if document is None:
        raise ValueError(f"Invalid GLB file {path}: missing JSON chunk")
    return document, binary_chunk


def _load_buffers(document, path, glb_binary):
    buffers = []
    for index, descriptor in enumerate(document.get("buffers", [])):
        byte_length = descriptor.get("byteLength")
        if not isinstance(byte_length, int) or byte_length < 0:
            raise ValueError(f"glTF buffer {index} has an invalid byteLength")
        uri = descriptor.get("uri")
        if uri is not None and not isinstance(uri, str):
            raise ValueError(f"glTF buffer {index} has an invalid URI")
        if uri is None:
            if index != 0 or glb_binary is None:
                raise ValueError(f"glTF buffer {index} has no URI or GLB binary chunk")
            data = glb_binary
        elif uri.startswith("data:"):
            header, separator, payload = uri.partition(",")
            if not separator or ";base64" not in header:
                raise ValueError(f"glTF buffer {index} has an unsupported data URI")
            try:
                data = base64.b64decode(payload, validate=True)
            except (ValueError, base64.binascii.Error) as exc:
                raise ValueError(f"glTF buffer {index} has invalid base64 data") from exc
        else:
            if "://" in uri:
                raise ValueError("Remote glTF buffer URIs are not supported")
            from urllib.parse import unquote
            try:
                data = (path.parent / unquote(uri)).read_bytes()
            except OSError as exc:
                raise OSError(f"Unable to read glTF buffer {uri!r}: {exc}") from exc
        if len(data) < byte_length:
            raise ValueError(f"glTF buffer {index} is shorter than byteLength")
        buffers.append(data)
    return buffers


def _accessor_values(document, buffers, accessor_index, expected_type, path):
    accessors = document.get("accessors", [])
    views = document.get("bufferViews", [])
    if not isinstance(accessor_index, int) or accessor_index < 0 or accessor_index >= len(accessors):
        raise ValueError(f"{path}: accessor index is out of range")
    accessor = accessors[accessor_index]
    if accessor.get("type") != expected_type:
        raise ValueError(f"{path}: accessor {accessor_index} must have type {expected_type}")
    if "sparse" in accessor:
        raise ValueError(f"{path}: sparse accessors are not supported yet")
    view_index = accessor.get("bufferView")
    if not isinstance(view_index, int) or view_index < 0 or view_index >= len(views):
        raise ValueError(f"{path}: accessor {accessor_index} has an invalid bufferView")
    view = views[view_index]
    buffer_index = view.get("buffer")
    if not isinstance(buffer_index, int) or buffer_index < 0 or buffer_index >= len(buffers):
        raise ValueError(f"{path}: bufferView {view_index} has an invalid buffer")
    component_type = accessor.get("componentType")
    if component_type not in _COMPONENTS:
        raise ValueError(f"{path}: accessor {accessor_index} has an unsupported componentType")
    fmt, component_size, signed = _COMPONENTS[component_type]
    width = _TYPE_WIDTHS[expected_type]
    count = accessor.get("count")
    if not isinstance(count, int) or count < 0:
        raise ValueError(f"{path}: accessor {accessor_index} has an invalid count")
    packed_size = component_size * width
    stride = view.get("byteStride", packed_size)
    if not isinstance(stride, int) or stride < packed_size or stride % component_size:
        raise ValueError(f"{path}: bufferView {view_index} has an invalid byteStride")
    view_offset = view.get("byteOffset", 0)
    accessor_offset = accessor.get("byteOffset", 0)
    view_length = view.get("byteLength")
    if (not isinstance(view_offset, int) or not isinstance(accessor_offset, int)
            or not isinstance(view_length, int) or min(view_offset, accessor_offset, view_length) < 0):
        raise ValueError(f"{path}: bufferView/accessor offsets are invalid")
    start = view_offset + accessor_offset
    end = start if count == 0 else start + (count - 1) * stride + packed_size
    buffer = buffers[buffer_index]
    declared_buffer_length = document.get("buffers", [])[buffer_index].get("byteLength", 0)
    if (view_offset + view_length > declared_buffer_length
            or start % component_size != 0
            or end > view_offset + view_length or end > len(buffer)):
        raise ValueError(f"{path}: accessor {accessor_index} exceeds or misaligns its bufferView")
    normalized = accessor.get("normalized", False)
    if normalized and component_type == 5126:
        raise ValueError(f"{path}: floating-point accessors cannot be normalized")
    values = []
    for item in range(count):
        unpacked = struct.unpack_from("<" + fmt * width, buffer, start + item * stride)
        if normalized and signed:
            unpacked = tuple(max(value / ((1 << (component_size * 8 - 1)) - 1), -1.0)
                             for value in unpacked)
        elif normalized and signed is False:
            unpacked = tuple(value / ((1 << (component_size * 8)) - 1) for value in unpacked)
        if any(not math.isfinite(float(value)) for value in unpacked):
            raise ValueError(f"{path}: accessor {accessor_index} contains non-finite values")
        values.append(unpacked)
    return values, component_type


def load_gltf(path):
    """Load glTF 2.0 triangle primitives as a list of JUGRAPH Mesh objects.

    Supports .gltf JSON and .glb containers, external or base64-embedded
    buffers, interleaved buffer views, and POSITION/NORMAL/TEXCOORD_0
    attributes. Each mesh primitive is returned as a separate Mesh.
    """
    source = Path(path)
    try:
        document, glb_binary = _read_container(source)
    except OSError as exc:
        raise OSError(f"Unable to read glTF file {source}: {exc}") from exc
    if (not isinstance(document, dict) or not isinstance(document.get("asset"), dict)
            or document["asset"].get("version") != "2.0"):
        raise ValueError(f"{source}: expected a glTF 2.0 asset document")
    buffers = _load_buffers(document, source, glb_binary)
    result = []
    for mesh_number, gltf_mesh in enumerate(document.get("meshes", [])):
        for primitive_number, primitive in enumerate(gltf_mesh.get("primitives", [])):
            label = f"{source}: mesh {mesh_number}, primitive {primitive_number}"
            if primitive.get("mode", 4) != 4:
                raise ValueError(f"{label}: only TRIANGLES primitive mode is supported")
            attributes = primitive.get("attributes", {})
            if "POSITION" not in attributes:
                raise ValueError(f"{label}: POSITION attribute is required")
            positions, position_type = _accessor_values(
                document, buffers, attributes["POSITION"], "VEC3", label
            )
            if position_type != 5126:
                raise ValueError(f"{label}: POSITION must use FLOAT components")

            if "JOINTS_1" in attributes or "WEIGHTS_1" in attributes:
                raise ValueError(f"{label}: only the first four skin influences are supported")
            has_joints = "JOINTS_0" in attributes
            has_weights = "WEIGHTS_0" in attributes
            if has_joints != has_weights:
                raise ValueError(f"{label}: JOINTS_0 and WEIGHTS_0 must be provided together")
            joint_values = weight_values = None
            if has_joints:
                joint_values, joint_type = _accessor_values(
                    document, buffers, attributes["JOINTS_0"], "VEC4", label
                )
                weight_values, weight_type = _accessor_values(
                    document, buffers, attributes["WEIGHTS_0"], "VEC4", label
                )
                joint_accessor = document["accessors"][attributes["JOINTS_0"]]
                weight_accessor = document["accessors"][attributes["WEIGHTS_0"]]
                if joint_type not in (5121, 5123) or joint_accessor.get("normalized", False):
                    raise ValueError(f"{label}: JOINTS_0 must use unnormalized UNSIGNED_BYTE or UNSIGNED_SHORT")
                if weight_type not in (5126, 5121, 5123):
                    raise ValueError(f"{label}: WEIGHTS_0 must use FLOAT or normalized unsigned integers")
                if weight_type != 5126 and not weight_accessor.get("normalized", False):
                    raise ValueError(f"{label}: integer WEIGHTS_0 must be normalized")
                if len(joint_values) != len(positions) or len(weight_values) != len(positions):
                    raise ValueError(f"{label}: skin attribute counts must match POSITION")
            normals = None
            if "NORMAL" in attributes:
                normals, normal_type = _accessor_values(
                    document, buffers, attributes["NORMAL"], "VEC3", label
                )
                if normal_type != 5126 or len(normals) != len(positions):
                    raise ValueError(f"{label}: NORMAL must be FLOAT VEC3 matching POSITION")
            uvs = None
            if "TEXCOORD_0" in attributes:
                uvs, uv_type = _accessor_values(
                    document, buffers, attributes["TEXCOORD_0"], "VEC2", label
                )
                if uv_type not in (5126, 5121, 5123) or len(uvs) != len(positions):
                    raise ValueError(f"{label}: TEXCOORD_0 has an unsupported format or count")
            vertices = []
            for index, position in enumerate(positions):
                normal = Vec3(*normals[index]) if normals is not None else Vec3()
                uv = Vec2(*uvs[index]) if uvs is not None else Vec2()
                vertex = Vertex(Vec3(*position), normal, uv)
                if joint_values is not None:
                    joints = tuple(int(value) for value in joint_values[index])
                    weights = tuple(float(value) for value in weight_values[index])
                    total_weight = sum(weights)
                    if total_weight <= 1e-12:
                        raise ValueError(f"{label}: each skinned vertex must have a positive total weight")
                    vertex.joints = joints
                    vertex.weights = Vec4(*(value / total_weight for value in weights))
                vertices.append(vertex)
            if "indices" in primitive:
                indices_data, index_type = _accessor_values(
                    document, buffers, primitive["indices"], "SCALAR", label
                )
                if index_type not in (5121, 5123, 5125):
                    raise ValueError(f"{label}: indices must use an unsigned integer component type")
                indices = [value[0] for value in indices_data]
            else:
                indices = list(range(len(vertices)))
            if len(indices) % 3:
                raise ValueError(f"{label}: triangle index count must be divisible by three")
            if any(index >= len(vertices) for index in indices):
                raise ValueError(f"{label}: an index references a missing vertex")
            mesh = Mesh(vertices, indices)
            if normals is None:
                mesh.recalculate_normals()
            if indices:
                result.append(mesh)
    return result
