"""glTF scene hierarchy import."""
from dataclasses import dataclass, field
import base64
import math
import mimetypes
from pathlib import Path
from urllib.parse import unquote_to_bytes

from ._native import Vec3, Vec4
from .gltf import _accessor_values, _load_buffers, _read_container, load_gltf
from .gltf_morph import load_gltf_morph_targets
from .scene import Material, SceneNode, Transform




@dataclass(frozen=True)
class GLTFTextureInfo:
    """Texture reference used by a glTF material."""
    index: int
    tex_coord: int = 0


@dataclass
class GLTFImage:
    """Encoded image payload and MIME type, ready for backend decoding."""
    data: bytes
    mime_type: str
    name: str = ""


@dataclass
class GLTFTexture:
    """Image plus the sampler settings selected by a glTF texture."""
    image: GLTFImage
    sampler: dict = field(default_factory=dict)
    name: str = ""
    gpu_id: object = None


@dataclass
class GLTFMaterial(Material):
    """Metallic-roughness material factors and texture references."""
    base_color_texture: object = None
    metallic_roughness_texture: object = None
    normal_texture: object = None
    occlusion_texture: object = None
    emissive_texture: object = None
    emissive_factor: Vec3 = field(default_factory=Vec3)
    gpu_texture_ids: dict = field(default_factory=dict)
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    normal_scale: float = 1.0
    occlusion_strength: float = 1.0


@dataclass
class GLTFSkin:
    """A glTF skin skeleton and its inverse-bind matrices.

    Matrices are retained as 16-value, column-major tuples so callers can
    upload or convert them without losing the source glTF representation.
    """
    joints: list
    inverse_bind_matrices: list
    skeleton: object = None
    name: str = ""


@dataclass
class GLTFScene:
    """Selected scene hierarchy and decoded primitive meshes."""
    root: SceneNode
    meshes: list
    materials: list
    images: list
    textures: list
    skins: list = field(default_factory=list)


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



def _load_images(document, buffers, path):
    images = []
    for image_index, descriptor in enumerate(document.get("images", [])):
        if not isinstance(descriptor, dict):
            raise ValueError(f"{path}: image {image_index} must be an object")
        mime_type = descriptor.get("mimeType")
        if "uri" in descriptor and "bufferView" in descriptor:
            raise ValueError(f"{path}: image {image_index} cannot specify both URI and bufferView")
        if "uri" in descriptor:
            uri = descriptor["uri"]
            if not isinstance(uri, str):
                raise ValueError(f"{path}: image {image_index} URI must be a string")
            if uri.startswith("data:"):
                header, separator, payload = uri.partition(",")
                if not separator:
                    raise ValueError(f"{path}: image {image_index} has an invalid data URI")
                mime_type = header[5:].split(";", 1)[0] or mime_type
                try:
                    data = (base64.b64decode(payload, validate=True)
                            if ";base64" in header else unquote_to_bytes(payload))
                except (ValueError, base64.binascii.Error) as exc:
                    raise ValueError(f"{path}: image {image_index} data URI is invalid") from exc
            else:
                if "://" in uri:
                    raise ValueError("Remote glTF image URIs are not supported")
                try:
                    relative_uri = unquote_to_bytes(uri).decode("utf-8")
                    data = (path.parent / relative_uri).read_bytes()
                except (OSError, UnicodeDecodeError) as exc:
                    raise OSError(f"Unable to read glTF image {uri!r}: {exc}") from exc
                if not mime_type:
                    mime_type = mimetypes.guess_type(relative_uri)[0]
        elif "bufferView" in descriptor:
            view_index = descriptor["bufferView"]
            views = document.get("bufferViews", [])
            if not isinstance(view_index, int) or isinstance(view_index, bool) or not 0 <= view_index < len(views):
                raise ValueError(f"{path}: image {image_index} has an invalid bufferView")
            view = views[view_index]
            if not isinstance(view, dict):
                raise ValueError(f"{path}: image {image_index} bufferView must be an object")
            buffer_index = view.get("buffer")
            offset = view.get("byteOffset", 0)
            length = view.get("byteLength")
            if (not isinstance(buffer_index, int) or isinstance(buffer_index, bool)
                    or not 0 <= buffer_index < len(buffers)
                    or not isinstance(offset, int) or not isinstance(length, int)
                    or offset < 0 or length < 0 or offset + length > len(buffers[buffer_index])):
                raise ValueError(f"{path}: image {image_index} bufferView exceeds its buffer")
            data = buffers[buffer_index][offset:offset + length]
        else:
            raise ValueError(f"{path}: image {image_index} needs a URI or bufferView")
        if not isinstance(mime_type, str) or not mime_type:
            raise ValueError(f"{path}: image {image_index} needs a MIME type")
        name = descriptor.get("name", "")
        if not isinstance(name, str):
            raise ValueError(f"{path}: image {image_index} name must be a string")
        images.append(GLTFImage(data=data, mime_type=mime_type, name=name))
    return images


def _texture_info(value, texture_count, label):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{label}: texture info must be an object")
    index = value.get("index")
    tex_coord = value.get("texCoord", 0)
    if (not isinstance(index, int) or isinstance(index, bool)
            or index < 0 or index >= texture_count):
        raise ValueError(f"{label}: texture index is out of range")
    if not isinstance(tex_coord, int) or isinstance(tex_coord, bool) or tex_coord < 0:
        raise ValueError(f"{label}: texCoord must be a non-negative integer")
    if tex_coord != 0:
        raise ValueError(f"{label}: only TEXCOORD_0 is currently supported")
    return GLTFTextureInfo(index, tex_coord)


def _morph_weights(values, target_count, label):
    if values is None:
        return [0.0] * target_count
    if not isinstance(values, list) or len(values) != target_count:
        raise ValueError(f"{label}: weights must contain {target_count} values")
    try:
        weights = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: weights must be numeric") from exc
    if not all(math.isfinite(value) for value in weights):
        raise ValueError(f"{label}: weights must be finite")
    return weights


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
    for array_name in ("buffers", "bufferViews", "accessors", "meshes", "materials", "nodes", "scenes", "images", "textures", "samplers", "skins"):
        if array_name in document and not isinstance(document[array_name], list):
            raise ValueError(f"{source}: {array_name} must be an array")

    meshes = load_gltf(source)
    imported_morph_targets = load_gltf_morph_targets(source)
    buffers = _load_buffers(document, source, binary)
    images = _load_images(document, buffers, source)
    textures = []
    sampler_descriptors = document.get("samplers", [])
    if not isinstance(sampler_descriptors, list):
        raise ValueError(f"{source}: samplers must be an array")
    for texture_index, texture_desc in enumerate(document.get("textures", [])):
        if not isinstance(texture_desc, dict):
            raise ValueError(f"{source}: texture {texture_index} must be an object")
        texture_name = texture_desc.get("name", "")
        if not isinstance(texture_name, str):
            raise ValueError(f"{source}: texture {texture_index} name must be a string")
        image_index = texture_desc.get("source")
        if (not isinstance(image_index, int) or isinstance(image_index, bool)
                or image_index < 0 or image_index >= len(images)):
            raise ValueError(f"{source}: texture {texture_index} has an invalid image source")
        sampler_index = texture_desc.get("sampler")
        if sampler_index is None:
            sampler = {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
        else:
            if (not isinstance(sampler_index, int) or isinstance(sampler_index, bool)
                    or sampler_index < 0 or sampler_index >= len(sampler_descriptors)):
                raise ValueError(f"{source}: texture {texture_index} has an invalid sampler")
            if not isinstance(sampler_descriptors[sampler_index], dict):
                raise ValueError(f"{source}: sampler {sampler_index} must be an object")
            sampler = dict(sampler_descriptors[sampler_index])
        textures.append(GLTFTexture(images[image_index], sampler, texture_name))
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
            emissive = material_desc.get("emissiveFactor", [0.0, 0.0, 0.0])
            if not isinstance(emissive, list) or len(emissive) != 3:
                raise ValueError("emissiveFactor must have three values")
            emissive = Vec3(*(float(value) for value in emissive))
            if not all(math.isfinite(value) for value in (emissive.x, emissive.y, emissive.z)):
                raise ValueError("emissiveFactor values must be finite")
            if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in color):
                raise ValueError("baseColorFactor values must be finite and between 0 and 1")
            if not math.isfinite(roughness) or not 0.0 <= roughness <= 1.0:
                raise ValueError("roughnessFactor must be between 0 and 1")
            if not math.isfinite(metallic) or not 0.0 <= metallic <= 1.0:
                raise ValueError("metallicFactor must be between 0 and 1")
            alpha_mode = material_desc.get("alphaMode", "OPAQUE")
            if alpha_mode not in ("OPAQUE", "MASK", "BLEND"):
                raise ValueError("alphaMode must be OPAQUE, MASK, or BLEND")
            alpha_cutoff = float(material_desc.get("alphaCutoff", 0.5))
            if not math.isfinite(alpha_cutoff) or not 0.0 <= alpha_cutoff <= 1.0:
                raise ValueError("alphaCutoff must be between 0 and 1")
            double_sided = material_desc.get("doubleSided", False)
            if not isinstance(double_sided, bool):
                raise ValueError("doubleSided must be a boolean")
            normal_desc = material_desc.get("normalTexture")
            occlusion_desc = material_desc.get("occlusionTexture")
            normal_scale = float(normal_desc.get("scale", 1.0)) if normal_desc is not None else 1.0
            occlusion_strength = float(occlusion_desc.get("strength", 1.0)) if occlusion_desc is not None else 1.0
            if not math.isfinite(normal_scale) or normal_scale < 0.0:
                raise ValueError("normalTexture scale must be finite and non-negative")
            if not math.isfinite(occlusion_strength) or not 0.0 <= occlusion_strength <= 1.0:
                raise ValueError("occlusionTexture strength must be between 0 and 1")
            material = GLTFMaterial(
                Vec4(*color), roughness, metallic,
                _texture_info(pbr.get("baseColorTexture"), len(textures), f"{source}: material {material_index} baseColorTexture"),
                _texture_info(pbr.get("metallicRoughnessTexture"), len(textures), f"{source}: material {material_index} metallicRoughnessTexture"),
                _texture_info(normal_desc, len(textures), f"{source}: material {material_index} normalTexture"),
                _texture_info(occlusion_desc, len(textures), f"{source}: material {material_index} occlusionTexture"),
                _texture_info(material_desc.get("emissiveTexture"), len(textures), f"{source}: material {material_index} emissiveTexture"),
                emissive,
            )
            material.alpha_mode = alpha_mode
            material.alpha_cutoff = alpha_cutoff
            material.double_sided = double_sided
            material.normal_scale = normal_scale
            material.occlusion_strength = occlusion_strength
            materials.append(material)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}: material {material_index} has invalid PBR factors: {exc}") from exc
    mesh_map, material_map, mesh_morph_map, mesh_morph_weights, cursor = [], [], [], [], 0
    for mesh_index, mesh_desc in enumerate(document.get("meshes", [])):
        if not isinstance(mesh_desc, dict) or not isinstance(mesh_desc.get("primitives", []), list):
            raise ValueError(f"{source}: mesh {mesh_index} must contain a primitives array")
        primitive_meshes, primitive_materials, primitive_morph_targets = [], [], []
        target_counts = []
        for primitive_index, primitive_desc in enumerate(mesh_desc.get("primitives", [])):
            if not isinstance(primitive_desc, dict):
                raise ValueError(f"{source}: mesh {mesh_index} primitive {primitive_index} must be an object")
            targets = primitive_desc.get("targets", [])
            if not isinstance(targets, list):
                raise ValueError(f"{source}: mesh {mesh_index} primitive {primitive_index} targets must be an array")
            target_counts.append(len(targets))
        target_count = target_counts[0] if target_counts else 0
        if any(count != target_count for count in target_counts):
            raise ValueError(f"{source}: mesh {mesh_index} primitives must have matching morph target counts")
        mesh_morph_weights.append(_morph_weights(
            mesh_desc.get("weights"), target_count, f"{source}: mesh {mesh_index}"
        ))
        for primitive_index, primitive in enumerate(mesh_desc.get("primitives", [])):
            if not isinstance(primitive, dict):
                raise ValueError(f"{source}: mesh {mesh_index} primitive {primitive_index} must be an object")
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
                primitive_morph_targets.append(imported_morph_targets[mesh_index][primitive_index])
                cursor += 1
        mesh_map.append(primitive_meshes)
        material_map.append(primitive_materials)
        mesh_morph_map.append(primitive_morph_targets)

    descriptors = document.get("nodes", [])
    nodes, parents = [], [None] * len(descriptors)
    for index, desc in enumerate(descriptors):
        if not isinstance(desc, dict):
            raise ValueError(f"{source}: node {index} must be an object")
        name = desc.get("name", f"Node_{index}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{source}: node {index} has an invalid name")
        node = SceneNode(name, _transform(desc, f"{source}: node {index}"))
        node.gltf_node_index = index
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
            node.morph_targets = list(mesh_morph_map[mesh_index])
            if "weights" in desc:
                node.morph_weights = _morph_weights(
                    desc["weights"], len(mesh_morph_weights[mesh_index]),
                    f"{source}: node {index}",
                )
            else:
                node.morph_weights = list(mesh_morph_weights[mesh_index])
        elif "weights" in desc:
            raise ValueError(f"{source}: node {index} specifies morph weights without a mesh")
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

    selected_nodes = {}
    stack = list(root.children)
    while stack:
        selected_node = stack.pop()
        selected_nodes[selected_node.gltf_node_index] = selected_node
        stack.extend(selected_node.children)

    skins = []
    for skin_index, skin_desc in enumerate(document.get("skins", [])):
        label = f"{source}: skin {skin_index}"
        if not isinstance(skin_desc, dict):
            raise ValueError(f"{label} must be an object")
        joint_indices = skin_desc.get("joints")
        if not isinstance(joint_indices, list) or not joint_indices:
            raise ValueError(f"{label} must contain a non-empty joints array")
        if any(not isinstance(joint_index, int) or isinstance(joint_index, bool)
               or joint_index < 0 or joint_index >= len(nodes)
               for joint_index in joint_indices):
            raise ValueError(f"{label} contains an invalid joint node index")
        if len(set(joint_indices)) != len(joint_indices):
            raise ValueError(f"{label} contains duplicate joints")
        joints = []
        for joint_index in joint_indices:
            joint = selected_nodes.get(joint_index)
            if joint is None:
                raise ValueError(f"{label} joint {joint_index} is outside the selected scene")
            joints.append(joint)
        skeleton_index = skin_desc.get("skeleton")
        skeleton = None
        if skeleton_index is not None:
            if (not isinstance(skeleton_index, int) or isinstance(skeleton_index, bool)
                    or skeleton_index < 0 or skeleton_index >= len(nodes)):
                raise ValueError(f"{label} has an invalid skeleton node")
            skeleton = selected_nodes.get(skeleton_index)
            if skeleton is None:
                raise ValueError(f"{label} skeleton node is outside the selected scene")
        inverse_index = skin_desc.get("inverseBindMatrices")
        if inverse_index is None:
            inverse_matrices = [
                (1.0, 0.0, 0.0, 0.0,
                 0.0, 1.0, 0.0, 0.0,
                 0.0, 0.0, 1.0, 0.0,
                 0.0, 0.0, 0.0, 1.0)
                for _ in joints
            ]
        else:
            values, component_type = _accessor_values(
                document, buffers, inverse_index, "MAT4", label
            )
            if component_type != 5126 or len(values) != len(joints):
                raise ValueError(f"{label} inverseBindMatrices must be FLOAT MAT4 data matching joints")
            inverse_matrices = [tuple(float(value) for value in matrix) for matrix in values]
        skin_name = skin_desc.get("name", "")
        if not isinstance(skin_name, str):
            raise ValueError(f"{label} name must be a string")
        skins.append(GLTFSkin(joints, inverse_matrices, skeleton, skin_name))

    for node_index, desc in enumerate(descriptors):
        skin_index = desc.get("skin")
        if skin_index is not None:
            if (not isinstance(skin_index, int) or isinstance(skin_index, bool)
                    or skin_index < 0 or skin_index >= len(skins)):
                raise ValueError(f"{source}: node {node_index} has an invalid skin index")
            node = selected_nodes.get(node_index)
            if node is not None:
                if node.gltf_mesh_index is None:
                    raise ValueError(f"{source}: node {node_index} has a skin but no mesh")
                skin = skins[skin_index]
                for primitive_index, mesh in enumerate(node.meshes):
                    for vertex_index, vertex in enumerate(mesh.vertices):
                        weights = vertex.weights
                        total_weight = weights.x + weights.y + weights.z + weights.w
                        if total_weight > 1e-12 and any(
                            joint_index >= len(skin.joints) for joint_index in vertex.joints
                        ):
                            raise ValueError(
                                f"{source}: node {node_index} primitive {primitive_index} "
                                f"vertex {vertex_index} references a joint outside skin {skin_index}"
                            )
                node.skin = skin
                node.gltf_skin_index = skin_index

    return GLTFScene(
        root=root, meshes=meshes, materials=materials, images=images,
        textures=textures, skins=skins,
    )


def upload_gltf_scene(renderer, scene):
    """Decode and upload scene images and primitive meshes to the GPU.

    Returns created mesh handles. Texture handles are stored on GLTFTexture
    objects and referenced materials for use by draw_scene.
    """
    if not isinstance(scene, GLTFScene):
        raise TypeError("scene must be a GLTFScene")
    uploaded = []
    uploaded_textures = []
    stack = [scene.root]
    nodes = []
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(reversed(node.children))
    if any(node.mesh_ids for node in nodes) or any(texture.gpu_id is not None for texture in scene.textures):
        raise RuntimeError("glTF scene already contains uploaded GPU resources")
    try:
        from io import BytesIO
        from PIL import Image

        for texture in scene.textures:
            with Image.open(BytesIO(texture.image.data)) as source_image:
                rgba = source_image.convert("RGBA")
                width, height = rgba.size
                pixels = list(rgba.tobytes())
            sampler = texture.sampler
            texture.gpu_id = renderer.upload_texture(
                width, height, 4, pixels,
                sampler.get("minFilter", 9987), sampler.get("magFilter", 9729),
                sampler.get("wrapS", 10497), sampler.get("wrapT", 10497),
            )
            uploaded_textures.append(texture.gpu_id)

        for material in scene.materials:
            material.gpu_texture_ids = {}
            texture_slots = (
                ("base_color", material.base_color_texture),
                ("metallic_roughness", material.metallic_roughness_texture),
                ("normal", material.normal_texture),
                ("occlusion", material.occlusion_texture),
                ("emissive", material.emissive_texture),
            )
            for slot, info in texture_slots:
                if info is not None:
                    texture_id = scene.textures[info.index].gpu_id
                    material.gpu_texture_ids[slot] = texture_id

        for node in nodes:
            node.mesh_ids = []
            for primitive_index, mesh in enumerate(node.meshes):
                mesh_id=renderer.upload_mesh(mesh)
                node.mesh_ids.append(mesh_id)
                uploaded.append(mesh_id)
                targets=node.morph_targets[primitive_index] if primitive_index < len(node.morph_targets) else ()
                if targets:
                    if len(targets)>4: raise ValueError("Built-in GPU morphing supports at most four targets per primitive")
                    renderer.upload_morph_targets(mesh_id,[list(t.positions) for t in targets],[list(t.normals) for t in targets])
    except Exception:
        for mesh_id in reversed(uploaded):
            try:
                renderer.destroy_mesh(mesh_id)
            except Exception:
                pass
        for texture_id in reversed(uploaded_textures):
            try:
                renderer.destroy_texture(texture_id)
            except Exception:
                pass
        for texture in scene.textures:
            texture.gpu_id = None
        for material in scene.materials:
            material.gpu_texture_ids = {}
        for node in nodes:
            node.mesh_ids = []
        raise
    return uploaded
