import base64
import json
import struct

import pytest

from jugraph import Vec2, Vec3, load_gltf, load_gltf_scene, upload_gltf_scene


def _triangle_document():
    binary = b"".join([
        struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0),
        struct.pack("<9f", 0, 0, 1, 0, 0, 1, 0, 0, 1),
        struct.pack("<6f", 0, 0, 1, 0, 0, 1),
        struct.pack("<3H", 0, 1, 2),
    ])
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36},
            {"buffer": 0, "byteOffset": 72, "byteLength": 24},
            {"buffer": 0, "byteOffset": 96, "byteLength": 6},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3,
        }]}],
    }
    return document, binary


def test_load_gltf_embedded_triangle_attributes(tmp_path):
    document, binary = _triangle_document()
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode("ascii")
    )
    path = tmp_path / "triangle.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    meshes = load_gltf(path)
    assert len(meshes) == 1
    mesh = meshes[0]
    assert mesh.vertex_count == 3
    assert mesh.triangle_count == 1
    assert mesh.vertices[1].position == Vec3(1, 0, 0)
    assert mesh.vertices[2].normal == Vec3(0, 0, 1)
    assert mesh.vertices[1].uv == Vec2(1, 0)


def test_load_gltf_supports_glb_binary_container(tmp_path):
    document, binary = _triangle_document()
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((4 - len(json_chunk) % 4) % 4)
    binary += b"\0" * ((4 - len(binary) % 4) % 4)
    document["buffers"][0]["byteLength"] = 102
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((4 - len(json_chunk) % 4) % 4)
    total_length = 12 + 8 + len(json_chunk) + 8 + len(binary)
    glb = (
        struct.pack("<4sII", b"glTF", 2, total_length)
        + struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
        + struct.pack("<II", len(binary), 0x004E4942) + binary
    )
    path = tmp_path / "triangle.glb"
    path.write_bytes(glb)
    assert load_gltf(path)[0].triangle_count == 1


def test_load_gltf_generates_normals_and_implicit_indices(tmp_path):
    document, binary = _triangle_document()
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary[:36]).decode("ascii")
    )
    document["buffers"][0]["byteLength"] = 36
    document["bufferViews"] = [document["bufferViews"][0]]
    document["accessors"] = [document["accessors"][0]]
    document["meshes"][0]["primitives"][0] = {"attributes": {"POSITION": 0}}
    path = tmp_path / "implicit.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    mesh = load_gltf(path)[0]
    assert mesh.indices == [0, 1, 2]
    assert mesh.vertices[0].normal == Vec3(0, 0, 1)


def test_load_gltf_rejects_invalid_index_reference(tmp_path):
    document, binary = _triangle_document()
    binary += struct.pack("<H", 3)
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode("ascii")
    )
    document["accessors"][3]["count"] = 4
    document["bufferViews"][3]["byteLength"] = 8
    document["buffers"][0]["byteLength"] += 2
    path = tmp_path / "bad-index.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError):
        load_gltf(path)


def test_load_gltf_rejects_non_triangle_mode(tmp_path):
    document, binary = _triangle_document()
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode("ascii")
    )
    document["meshes"][0]["primitives"][0]["mode"] = 1
    path = tmp_path / "lines.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="TRIANGLES"):
        load_gltf(path)


def test_load_gltf_rejects_non_v2_document(tmp_path):
    path = tmp_path / "old.gltf"
    path.write_text(json.dumps({"asset": {"version": "1.0"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="glTF 2.0"):
        load_gltf(path)


def test_load_gltf_reads_external_buffer_and_returns_each_primitive(tmp_path):
    document, binary = _triangle_document()
    document["buffers"][0]["uri"] = "mesh.bin"
    document["meshes"][0]["primitives"].append(
        {"attributes": {"POSITION": 0}, "indices": 3}
    )
    (tmp_path / "mesh.bin").write_bytes(binary)
    path = tmp_path / "external.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    meshes = load_gltf(path)
    assert len(meshes) == 2
    assert all(mesh.triangle_count == 1 for mesh in meshes)


def test_load_gltf_rejects_truncated_glb_header(tmp_path):
    path = tmp_path / "truncated.glb"
    path.write_bytes(b"glTF")
    with pytest.raises(ValueError, match="header is truncated"):
        load_gltf(path)


def _write_scene_gltf(tmp_path, nodes, scenes=None):
    document, binary = _triangle_document()
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode("ascii")
    )
    document["nodes"] = nodes
    if scenes is not None:
        document["scenes"] = scenes
        document["scene"] = 0
    path = tmp_path / "scene.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_load_gltf_scene_builds_hierarchy_and_attaches_meshes(tmp_path):
    path = _write_scene_gltf(
        tmp_path,
        [
            {"name": "Parent", "translation": [1, 0, 0], "children": [1]},
            {"name": "Triangle", "translation": [0, 2, 0], "mesh": 0},
        ],
        [{"nodes": [0]}],
    )
    scene = load_gltf_scene(path)
    parent = scene.root.children[0]
    child = parent.children[0]
    assert parent.name == "Parent"
    assert child.name == "Triangle"
    assert child.parent is parent
    assert child.transform.position == Vec3(0, 2, 0)
    assert len(child.meshes) == 1
    assert scene.meshes[0].triangle_count == 1


def test_load_gltf_scene_converts_quaternion_rotation(tmp_path):
    path = _write_scene_gltf(
        tmp_path,
        [{"name": "Rotated", "rotation": [0, 0, 0.7071067811865475, 0.7071067811865476]}],
    )
    node = load_gltf_scene(path).root.children[0]
    assert node.transform.rotation.z == pytest.approx(1.57079632679)


def test_load_gltf_scene_decomposes_matrix_transform(tmp_path):
    matrix = [
        2, 0, 0, 0,
        0, 3, 0, 0,
        0, 0, 4, 0,
        5, 6, 7, 1,
    ]
    path = _write_scene_gltf(tmp_path, [{"name": "MatrixNode", "matrix": matrix}])
    node = load_gltf_scene(path).root.children[0]
    assert node.transform.position == Vec3(5, 6, 7)
    assert node.transform.scale == Vec3(2, 3, 4)


def test_load_gltf_scene_rejects_multiple_parents(tmp_path):
    path = _write_scene_gltf(
        tmp_path,
        [{"children": [2]}, {"children": [2]}, {}],
        [{"nodes": [0, 1]}],
    )
    with pytest.raises(ValueError, match="multiple parents"):
        load_gltf_scene(path)


def test_load_gltf_scene_rejects_shear_matrix(tmp_path):
    matrix = [
        1, 0, 0, 0,
        0.5, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    ]
    path = _write_scene_gltf(tmp_path, [{"matrix": matrix}])
    with pytest.raises(ValueError, match="shear"):
        load_gltf_scene(path)


def test_load_gltf_scene_ignores_nodes_outside_selected_scene(tmp_path):
    path = _write_scene_gltf(
        tmp_path,
        [{"name": "Visible"}, {"name": "OtherSceneNode"}],
        [{"nodes": [0]}],
    )
    scene = load_gltf_scene(path)
    assert [node.name for node in scene.root.children] == ["Visible"]


def test_load_gltf_scene_rejects_duplicate_scene_roots(tmp_path):
    path = _write_scene_gltf(
        tmp_path,
        [{"name": "Repeated"}],
        [{"nodes": [0, 0]}],
    )
    with pytest.raises(ValueError, match="duplicate root"):
        load_gltf_scene(path)


def test_load_gltf_scene_does_not_misalign_empty_primitive_mapping(tmp_path):
    document, binary = _triangle_document()
    binary = binary[:96]
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode("ascii")
    )
    document["buffers"][0]["byteLength"] = len(binary)
    document["bufferViews"] = document["bufferViews"][:3]
    document["accessors"] = document["accessors"][:3]
    document["meshes"] = [
        {"primitives": [{"attributes": {"POSITION": 0}, "indices": 3}]},
        {"primitives": [{"attributes": {"POSITION": 0}}]},
    ]
    document["accessors"][0]["count"] = 3
    # An empty index accessor is legal and must not consume a decoded mesh slot.
    document["bufferViews"].append({"buffer": 0, "byteOffset": 0, "byteLength": 0})
    document["accessors"].append({
        "bufferView": 3, "componentType": 5123, "count": 0, "type": "SCALAR"
    })
    document["meshes"][0]["primitives"][0]["indices"] = 3
    document["nodes"] = [{"mesh": 1}]
    document["scenes"] = [{"nodes": [0]}]
    document["scene"] = 0
    path = tmp_path / "empty-primitive.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)
    assert len(scene.root.children[0].meshes) == 1
    assert scene.root.children[0].meshes[0].triangle_count == 1


def test_load_gltf_scene_imports_metallic_roughness_material(tmp_path):
    path = _write_scene_gltf(tmp_path, [{"name": "Surface", "mesh": 0}])
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"] = [{
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.2, 0.4, 0.6, 0.8],
            "metallicFactor": 0.75,
            "roughnessFactor": 0.25,
        }
    }]
    document["meshes"][0]["primitives"][0]["material"] = 0
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)
    node = scene.root.children[0]
    assert len(scene.materials) == 1
    assert node.material is scene.materials[0]
    assert node.material.base_color.x == pytest.approx(0.2)
    assert node.material.base_color.w == pytest.approx(0.8)
    assert node.material.metallic == pytest.approx(0.75)
    assert node.material.roughness == pytest.approx(0.25)


def test_load_gltf_scene_rejects_invalid_material_index(tmp_path):
    path = _write_scene_gltf(tmp_path, [{"name": "Surface", "mesh": 0}])
    document = json.loads(path.read_text(encoding="utf-8"))
    document["meshes"][0]["primitives"][0]["material"] = 7
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid material"):
        load_gltf_scene(path)


def test_load_gltf_scene_uses_glTF_default_material_for_unassigned_primitive(tmp_path):
    path = _write_scene_gltf(tmp_path, [{"name": "DefaultSurface", "mesh": 0}])
    node = load_gltf_scene(path).root.children[0]
    assert len(node.materials) == 1
    assert node.materials[0].base_color.x == 1.0
    assert node.materials[0].metallic == 1.0
    assert node.materials[0].roughness == 1.0


def test_upload_gltf_scene_assigns_handles_for_all_primitives(tmp_path):
    path = _write_scene_gltf(tmp_path, [{"name": "MultiPrimitive", "mesh": 0}])
    document = json.loads(path.read_text(encoding="utf-8"))
    document["meshes"][0]["primitives"].append(
        {"attributes": {"POSITION": 0}, "indices": 3}
    )
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)

    class FakeRenderer:
        def __init__(self):
            self.uploaded = []

        def upload_mesh(self, mesh):
            self.uploaded.append(mesh)
            return len(self.uploaded) + 40

    renderer = FakeRenderer()
    handles = upload_gltf_scene(renderer, scene)
    node = scene.root.children[0]
    assert handles == [41, 42]
    assert node.mesh_ids == [41, 42]
    assert len(renderer.uploaded) == 2


def test_upload_gltf_scene_rolls_back_partial_uploads(tmp_path):
    path = _write_scene_gltf(tmp_path, [{"name": "MultiPrimitive", "mesh": 0}])
    document = json.loads(path.read_text(encoding="utf-8"))
    document["meshes"][0]["primitives"].append(
        {"attributes": {"POSITION": 0}, "indices": 3}
    )
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)

    class FailingRenderer:
        def __init__(self):
            self.calls = 0
            self.destroyed = []

        def upload_mesh(self, mesh):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated upload failure")
            return 77

        def destroy_mesh(self, mesh_id):
            self.destroyed.append(mesh_id)

    renderer = FailingRenderer()
    with pytest.raises(RuntimeError, match="simulated upload failure"):
        upload_gltf_scene(renderer, scene)
    assert renderer.destroyed == [77]
    assert scene.root.children[0].mesh_ids == []


def test_load_gltf_scene_imports_embedded_image_sampler_and_texture_info(tmp_path):
    path = _write_scene_gltf(tmp_path, [{"name": "Textured", "mesh": 0}])
    document = json.loads(path.read_text(encoding="utf-8"))
    image_bytes = b"fake-png-payload"
    document["images"] = [{
        "name": "Albedo",
        "uri": "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii"),
    }]
    document["samplers"] = [{"wrapS": 33071, "wrapT": 33648, "magFilter": 9729}]
    document["textures"] = [{"name": "AlbedoTexture", "source": 0, "sampler": 0}]
    document["materials"] = [{
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0, "texCoord": 0},
        },
        "normalTexture": {"index": 0},
    }]
    document["meshes"][0]["primitives"][0]["material"] = 0
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)
    assert scene.images[0].data == image_bytes
    assert scene.images[0].mime_type == "image/png"
    assert scene.textures[0].sampler["wrapS"] == 33071
    material = scene.root.children[0].material
    assert material.base_color_texture.index == 0
    assert material.normal_texture.index == 0


def test_load_gltf_scene_reads_image_from_buffer_view(tmp_path):
    path = _write_scene_gltf(tmp_path, [{"name": "EmbeddedImage"}])
    document = json.loads(path.read_text(encoding="utf-8"))
    binary = base64.b64decode(document["buffers"][0]["uri"].split(",", 1)[1])
    image_bytes = b"buffer-view-image"
    offset = len(binary)
    binary += image_bytes
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode("ascii")
    )
    document["buffers"][0]["byteLength"] = len(binary)
    document["bufferViews"].append({
        "buffer": 0, "byteOffset": offset, "byteLength": len(image_bytes)
    })
    document["images"] = [{"bufferView": 4, "mimeType": "image/jpeg"}]
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)
    assert scene.images[0].data == image_bytes
    assert scene.images[0].mime_type == "image/jpeg"


def test_load_gltf_scene_rejects_invalid_texture_reference(tmp_path):
    path = _write_scene_gltf(tmp_path, [{"name": "BadTexture", "mesh": 0}])
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"] = [{
        "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}}
    }]
    document["meshes"][0]["primitives"][0]["material"] = 0
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="texture index"):
        load_gltf_scene(path)


def test_load_gltf_scene_reads_external_image_and_infers_mime_type(tmp_path):
    path = _write_scene_gltf(tmp_path, [{"name": "ExternalImage"}])
    image_bytes = b"external-image-data"
    (tmp_path / "albedo.png").write_bytes(image_bytes)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["images"] = [{"uri": "albedo.png"}]
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)
    assert scene.images[0].data == image_bytes
    assert scene.images[0].mime_type == "image/png"



def test_load_gltf_scene_imports_skin_joints_and_default_inverse_bind_matrices(tmp_path):
    path = _write_scene_gltf(
        tmp_path,
        [{"name": "Skeleton", "children": [1]}, {"name": "SkinnedMesh", "mesh": 0, "skin": 0}],
        [{"nodes": [0]}],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["skins"] = [{"name": "Humanoid", "joints": [0], "skeleton": 0}]
    path.write_text(json.dumps(document), encoding="utf-8")

    scene = load_gltf_scene(path)
    node = scene.root.children[0].children[0]
    assert len(scene.skins) == 1
    assert scene.skins[0].name == "Humanoid"
    assert scene.skins[0].joints == [scene.root.children[0]]
    assert scene.skins[0].skeleton is scene.root.children[0]
    assert node.skin is scene.skins[0]
    assert node.gltf_skin_index == 0
    assert scene.skins[0].inverse_bind_matrices[0] == pytest.approx((
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1
    ))


def test_load_gltf_scene_imports_skin_inverse_bind_matrices(tmp_path):
    path = _write_scene_gltf(
        tmp_path,
        [{"name": "Joint"}, {"name": "SkinnedMesh", "mesh": 0, "skin": 0}],
        [{"nodes": [0, 1]}],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    binary = base64.b64decode(document["buffers"][0]["uri"].split(",", 1)[1])
    # glTF FLOAT MAT4 accessors require 4-byte alignment.
    binary += b"\0" * ((4 - len(binary) % 4) % 4)
    inverse = (
        1, 0, 0, 0, 0, 1, 0, 0,
        0, 0, 1, 0, -2, -3, -4, 1,
    )
    offset = len(binary)
    binary += struct.pack("<16f", *inverse)
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode("ascii")
    )
    document["buffers"][0]["byteLength"] = len(binary)
    document["bufferViews"].append({
        "buffer": 0, "byteOffset": offset, "byteLength": 64,
    })
    document["accessors"].append({
        "bufferView": len(document["bufferViews"]) - 1,
        "componentType": 5126, "count": 1, "type": "MAT4",
    })
    document["skins"] = [{"joints": [0], "inverseBindMatrices": len(document["accessors"]) - 1}]
    path.write_text(json.dumps(document), encoding="utf-8")

    scene = load_gltf_scene(path)
    assert scene.skins[0].inverse_bind_matrices[0] == pytest.approx(inverse)


def test_load_gltf_scene_rejects_skin_joint_outside_selected_scene(tmp_path):
    path = _write_scene_gltf(
        tmp_path,
        [{"name": "Visible", "mesh": 0, "skin": 0}, {"name": "HiddenJoint"}],
        [{"nodes": [0]}],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["skins"] = [{"joints": [1]}]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="outside the selected scene"):
        load_gltf_scene(path)


def test_load_gltf_scene_rejects_duplicate_skin_joints(tmp_path):
    path = _write_scene_gltf(
        tmp_path,
        [{"name": "Joint"}, {"name": "SkinnedMesh", "mesh": 0, "skin": 0}],
        [{"nodes": [0, 1]}],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["skins"] = [{"joints": [0, 0]}]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate joints"):
        load_gltf_scene(path)


def _add_skin_attributes(document, binary, joints, weights, joint_component=5121, weight_component=5126, normalized=False):
    binary += b"\\0" * ((4 - len(binary) % 4) % 4)
    joint_offset = len(binary)
    joint_format = "B" if joint_component == 5121 else "H"
    binary += struct.pack("<" + joint_format * 12, *(value for row in joints for value in row))
    weight_offset = len(binary)
    if weight_component == 5126:
        weight_format = "f"
    elif weight_component == 5121:
        weight_format = "B"
    else:
        weight_format = "H"
    binary += struct.pack("<" + weight_format * 12, *(value for row in weights for value in row))
    for offset, size in ((joint_offset, len(joints) * 4 * struct.calcsize("<" + joint_format)),
                         (weight_offset, len(weights) * 4 * struct.calcsize("<" + weight_format))):
        document["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": size})
    document["accessors"].extend([
        {"bufferView": len(document["bufferViews"]) - 2, "componentType": joint_component,
         "count": len(joints), "type": "VEC4"},
        {"bufferView": len(document["bufferViews"]) - 1, "componentType": weight_component,
         "count": len(weights), "type": "VEC4", "normalized": normalized},
    ])
    attributes = document["meshes"][0]["primitives"][0]["attributes"]
    attributes["JOINTS_0"] = len(document["accessors"]) - 2
    attributes["WEIGHTS_0"] = len(document["accessors"]) - 1
    document["buffers"][0]["byteLength"] = len(binary)
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode("ascii")
    )


def test_load_gltf_imports_four_joint_influences_and_normalizes_weights(tmp_path):
    document, binary = _triangle_document()
    _add_skin_attributes(
        document, binary,
        [(0, 1, 2, 0), (1, 0, 0, 0), (2, 1, 0, 0)],
        [(2.0, 3.0, 5.0, 0.0), (1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 0.0, 0.0)],
    )
    path = tmp_path / "skinned.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    mesh = load_gltf(path)[0]
    assert tuple(mesh.vertices[0].joints) == (0, 1, 2, 0)
    assert (mesh.vertices[0].weights.x, mesh.vertices[0].weights.y,
            mesh.vertices[0].weights.z, mesh.vertices[0].weights.w) == pytest.approx((0.2, 0.3, 0.5, 0.0))
    assert mesh.vertices[1].weights.x == pytest.approx(1.0)


def test_load_gltf_imports_normalized_unsigned_byte_weights(tmp_path):
    document, binary = _triangle_document()
    _add_skin_attributes(
        document, binary,
        [(0, 0, 0, 0)] * 3,
        [(255, 0, 0, 0)] * 3,
        joint_component=5121, weight_component=5121, normalized=True,
    )
    path = tmp_path / "normalized-skin.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    mesh = load_gltf(path)[0]
    assert mesh.vertices[0].weights.x == pytest.approx(1.0)


def test_load_gltf_requires_joint_and_weight_attributes_together(tmp_path):
    document, binary = _triangle_document()
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode("ascii")
    )
    document["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"] = 0
    path = tmp_path / "incomplete-skin.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="provided together"):
        load_gltf(path)


def test_load_gltf_rejects_integer_weights_without_normalization(tmp_path):
    document, binary = _triangle_document()
    _add_skin_attributes(
        document, binary, [(0, 0, 0, 0)] * 3, [(255, 0, 0, 0)] * 3,
        joint_component=5121, weight_component=5121, normalized=False,
    )
    path = tmp_path / "unnormalized-skin.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="must be normalized"):
        load_gltf(path)


def test_load_gltf_rejects_zero_total_vertex_skin_weight(tmp_path):
    document, binary = _triangle_document()
    _add_skin_attributes(
        document, binary, [(0, 0, 0, 0)] * 3, [(0.0, 0.0, 0.0, 0.0)] * 3,
    )
    path = tmp_path / "zero-weight-skin.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="positive total weight"):
        load_gltf(path)


def test_load_gltf_scene_rejects_vertex_joint_outside_assigned_skin(tmp_path):
    document, binary = _triangle_document()
    _add_skin_attributes(
        document, binary,
        [(0, 1, 0, 0)] * 3,
        [(1.0, 0.0, 0.0, 0.0)] * 3,
    )
    document["nodes"] = [{"name": "Joint"}, {"name": "Skinned", "mesh": 0, "skin": 0}]
    document["scenes"] = [{"nodes": [0, 1]}]
    document["scene"] = 0
    document["skins"] = [{"joints": [0]}]
    path = tmp_path / "bad-joint-reference.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="references a joint outside skin"):
        load_gltf_scene(path)
