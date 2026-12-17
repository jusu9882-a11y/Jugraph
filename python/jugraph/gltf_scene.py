"""glTF scene hierarchy import."""
from dataclasses import dataclass
import math
from pathlib import Path

from ._native import Vec3, Vec4
from .gltf import _accessor_values, _load_buffers, _read_container, load_gltf
from .scene import Material, SceneNode, Transform


@dataclass
class GLTFScene:
    """Selected scene hierarchy and decoded primitive meshes."""
    root: SceneNode
    meshes: list
    materials: list


def _quaternion_euler(q, label):
    length = math.sqrt(sum(value * value for value in q))
    if length <= 1e-12:
        raise ValueError(f"{label}: rotation quaternion must be non-zero")
    x, y, z, w = (value / length for value in q)
    sx, cx = 2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)
    sy = 2.0 * (w * y - z * x)
    sz, cz = 2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)
    return Vec3(math.atan2(sx, cx),
                math.copysign(math.pi / 2.0, sy) if abs(sy) >= 1.0 else math.asin(sy),
                math.atan2(sz, cz))


def _transform(desc, label):
    if "matrix" in desc:
        if any(key in desc for key in ("translation", "rotation", "scale")):
            raise ValueError(f"{label}: matrix cannot be combined with TRS")
        matrix = desc["matrix"]
        if not isinstance(matrix, list) or len(matrix) != 16:
            raise ValueError(f"{label}: matrix must contain 16 values")
        try:
            m = [float(v) for v in matrix]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}: matrix contains non-numeric values") from exc
        if not all(math.isfinite(v) for v in m):
            raise ValueError(f"{label}: matrix values must be finite")
        if any(abs(m[i]) > 1e-6 for i in (3, 7, 11)) or abs(m[15] - 1.0) > 1e-6:
            raise ValueError(f"{label}: matrix must be affine")
        cols = [(m[0], m[1], m[2]), (m[4], m[5], m[6]), (m[8], m[9], m[10])]
        scales = [math.sqrt(sum(v * v for v in col)) for col in cols]
        if any(v <= 1e-12 for v in scales):
            raise ValueError(f"{label}: matrix has a zero scale axis")
        axes = [[v / scales[i] for v in cols[i]] for i in range(3)]
        dots = [sum(axes[a][k] * axes[b][k] for k in range(3))
                for a, b in ((0, 1), (0, 2), (1, 2))]
        if max(abs(v) for v in dots) > 1e-5:
            raise ValueError(f"{label}: matrix shear is not supported")
        a, b, c = axes
        det = (a[0] * (b[1] * c[2] - b[2] * c[1])
               - b[0] * (a[1] * c[2] - a[2] * c[1])
               + c[0] * (a[1] * b[2] - a[2] * b[1]))
        if det < 0:
            scales[0] = -scales[0]
            axes[0] = [-v for v in axes[0]]
        a, b, c = axes
        m00, m10, m20 = a
        m01, m11, m21 = b
        m02, m12, m22 = c
        trace = m00 + m11 + m22
        if trace > 0:
            f = math.sqrt(trace + 1.0) * 2.0
            q = ((m21-m12)/f, (m02-m20)/f, (m10-m01)/f, 0.25*f)
        elif m00 > m11 and m00 > m22:
            f = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
            q = (0.25*f, (m01+m10)/f, (m02+m20)/f, (m21-m12)/f)
        elif m11 > m22:
            f = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
            q = ((m01+m10)/f, 0.25*f, (m12+m21)/f, (m02-m20)/f)
        else:
            f = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
            q = ((m02+m20)/f, (m12+m21)/f, 0.25*f, (m10-m01)/f)
        return Transform(Vec3(m[12], m[13], m[14]), _quaternion_euler(q, label), Vec3(*scales))

    translation = desc.get("translation", [0.0, 0.0, 0.0])
    rotation = desc.get("rotation", [0.0, 0.0, 0.0, 1.0])
    scale = desc.get("scale", [1.0, 1.0, 1.0])
    if not isinstance(translation, list) or len(translation) != 3:
        raise ValueError(f"{label}: translation must contain three values")
    if not isinstance(rotation, list) or len(rotation) != 4:
        raise ValueError(f"{label}: rotation must contain four quaternion values")
    if not isinstance(scale, list) or len(scale) != 3:
        raise ValueError(f"{label}: scale must contain three values")
    try:
        translation = [float(v) for v in translation]
        rotation = [float(v) for v in rotation]
        scale = [float(v) for v in scale]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: TRS contains non-numeric values") from exc
    if not all(math.isfinite(v) for v in translation + rotation + scale):
        raise ValueError(f"{label}: TRS values must be finite")
    return Transform(Vec3(*translation), _quaternion_euler(rotation, label), Vec3(*scale))


def load_gltf_scene(path, scene_index=None):
    """Load the selected glTF scene; each node exposes its primitive meshes."""
    source = Path(path)
    try:
        document, binary = _read_container(source)
    except OSError as exc:
        raise OSError(f"Unable to read glTF file {source}: {exc}") from exc
    if (not isinstance(document, dict) or not isinstance(document.get("asset"), dict)
            or document["asset"].get("version") != "2.0"):
        raise ValueError(f"{source}: expected a glTF 2.0 asset document")
    for array_name in ("buffers", "bufferViews", "accessors", "meshes", "materials", "nodes", "scenes"):
        if array_name in document and not isinstance(document[array_name], list):
            raise ValueError(f"{source}: {array_name} must be an array")

    meshes = load_gltf(source)
    buffers = _load_buffers(document, source, binary)
    materials = []
    for material_index, material_desc in enumerate(document.get("materials", [])):
        if not isinstance(material_desc, dict):
            raise ValueError(f"{source}: material {material_index} must be an object")
        pbr = material_desc.get("pbrMetallicRoughness", {})
        if not isinstance(pbr, dict):
            raise ValueError(f"{source}: material {material_index} PBR data must be an object")
        color = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        if not isinstance(color, list) or len(color) != 4:
            raise ValueError(f"{source}: material {material_index} baseColorFactor must have four values")
        try:
            color = [float(value) for value in color]
            roughness = float(pbr.get("roughnessFactor", 1.0))
            metallic = float(pbr.get("metallicFactor", 1.0))
            materials.append(Material(Vec4(*color), roughness, metallic))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}: material {material_index} has invalid PBR factors: {exc}") from exc
    mesh_map, material_map, cursor = [], [], 0
    for mesh_index, mesh_desc in enumerate(document.get("meshes", [])):
        primitive_meshes, primitive_materials = [], []
        for primitive_index, primitive in enumerate(mesh_desc.get("primitives", [])):
            attrs = primitive.get("attributes", {})
            if "POSITION" not in attrs:
                raise ValueError(f"{source}: mesh {mesh_index} primitive {primitive_index} has no POSITION")
            positions, _ = _accessor_values(
                document, buffers, attrs["POSITION"], "VEC3",
                f"{source}: mesh {mesh_index}, primitive {primitive_index}",
            )
            has_indices = True
            if "indices" in primitive:
                index_values, _ = _accessor_values(
                    document, buffers, primitive["indices"], "SCALAR",
                    f"{source}: mesh {mesh_index}, primitive {primitive_index}",
                )
                has_indices = bool(index_values)
            material_index = primitive.get("material")
            if material_index is None:
                primitive_material = Material(Vec4(1.0, 1.0, 1.0, 1.0), 1.0, 1.0)
            else:
                if (not isinstance(material_index, int) or material_index < 0
                        or material_index >= len(materials)):
                    raise ValueError(f"{source}: mesh {mesh_index} primitive {primitive_index} has an invalid material")
                primitive_material = materials[material_index]
            if positions and has_indices:
                if cursor >= len(meshes):
                    raise ValueError(f"{source}: decoded mesh mapping is inconsistent")
                primitive_meshes.append(meshes[cursor])
                primitive_materials.append(primitive_material)
                cursor += 1
        mesh_map.append(primitive_meshes)
        material_map.append(primitive_materials)

    descriptors = document.get("nodes", [])
    nodes, parents = [], [None] * len(descriptors)
    for index, desc in enumerate(descriptors):
        if not isinstance(desc, dict):
            raise ValueError(f"{source}: node {index} must be an object")
        name = desc.get("name", f"Node_{index}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{source}: node {index} has an invalid name")
        node = SceneNode(name, _transform(desc, f"{source}: node {index}"))
        mesh_index = desc.get("mesh")
        if mesh_index is not None:
            if (not isinstance(mesh_index, int) or isinstance(mesh_index, bool)
                    or mesh_index < 0 or mesh_index >= len(mesh_map)):
                raise ValueError(f"{source}: node {index} has an invalid mesh index")
            node.meshes = list(mesh_map[mesh_index])
            node.materials = list(material_map[mesh_index])
            if len(node.materials) == 1:
                node.material = node.materials[0]
            node.gltf_mesh_index = mesh_index
        nodes.append(node)

    for parent_index, desc in enumerate(descriptors):
        children = desc.get("children", [])
        if not isinstance(children, list):
            raise ValueError(f"{source}: node {parent_index} children must be an array")
        for child_index in children:
            if (not isinstance(child_index, int) or isinstance(child_index, bool)
                    or child_index < 0 or child_index >= len(nodes)):
                raise ValueError(f"{source}: node {parent_index} has an invalid child index")
            if parents[child_index] is not None:
                raise ValueError(f"{source}: node {child_index} has multiple parents")
            parents[child_index] = parent_index
            nodes[parent_index].add_child(nodes[child_index])

    scenes = document.get("scenes", [])
    if scenes:
        if scene_index is None:
            scene_index = document.get("scene", 0)
        if not isinstance(scene_index, int) or scene_index < 0 or scene_index >= len(scenes):
            raise ValueError(f"{source}: selected scene index is out of range")
        if not isinstance(scenes[scene_index], dict):
            raise ValueError(f"{source}: selected scene must be an object")
        roots = scenes[scene_index].get("nodes", [])
        if not isinstance(roots, list):
            raise ValueError(f"{source}: scene roots must be an array")
    else:
        if scene_index is not None:
            raise ValueError(f"{source}: scene_index supplied but no scenes exist")
        roots = [i for i, parent in enumerate(parents) if parent is None]

    root = SceneNode("glTF Scene")
    selected_roots = set()
    for node_index in roots:
        if (not isinstance(node_index, int) or isinstance(node_index, bool)
                or node_index < 0 or node_index >= len(nodes)):
            raise ValueError(f"{source}: scene contains an invalid root node index")
        if node_index in selected_roots:
            raise ValueError(f"{source}: scene contains a duplicate root node")
        selected_roots.add(node_index)
        if parents[node_index] is not None:
            raise ValueError(f"{source}: scene root node already has a parent")
        root.add_child(nodes[node_index])
    return GLTFScene(root=root, meshes=meshes, materials=materials)


def upload_gltf_scene(renderer, scene):
    """Upload every primitive mesh and assign GPU handles to its scene node.

    Returns all created mesh handles. If an upload fails, previously created
    handles are destroyed before the exception is propagated.
    """
    if not isinstance(scene, GLTFScene):
        raise TypeError("scene must be a GLTFScene")
    uploaded = []
    stack = list(reversed(scene.root.children))
    nodes = []
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(reversed(node.children))
    if any(node.mesh_ids for node in nodes):
        raise RuntimeError("glTF scene already contains uploaded mesh handles")
    try:
        for node in nodes:
            node.mesh_ids = []
            for mesh in node.meshes:
                mesh_id = renderer.upload_mesh(mesh)
                node.mesh_ids.append(mesh_id)
                uploaded.append(mesh_id)
    except Exception:
        for mesh_id in reversed(uploaded):
            try:
                renderer.destroy_mesh(mesh_id)
            except Exception:
                pass
        for node in nodes:
            node.mesh_ids = []
        raise
    return uploaded
