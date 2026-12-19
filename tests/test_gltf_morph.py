import base64
import json
import struct

import pytest

from jugraph import Vec3, load_gltf_morph_targets, load_gltf_scene


def _write_gltf(path, include_normal=True):
    base = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    positions = struct.pack("<9f", 0, 0, 1, 0, 0, 1, 0, 0, 1)
    normal = struct.pack("<9f", 0, 0, 0.1, 0, 0, 0.1, 0, 0, 0.1)
    chunks = [base, positions]
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": len(base)},
             {"buffer": 0, "byteOffset": len(base), "byteLength": len(positions)}]
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
    ]
    target = {"POSITION": 1}
    if include_normal:
        target["NORMAL"] = 2
        chunks.append(normal)
        views.append({"buffer": 0, "byteOffset": len(base) + len(positions),
                      "byteLength": len(normal)})
        accessors.append({"bufferView": 2, "componentType": 5126,
                          "count": 3, "type": "VEC3"})
    blob = b"".join(chunks)
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob),
                     "uri": "data:application/octet-stream;base64," +
                            base64.b64encode(blob).decode("ascii")}],
        "bufferViews": views,
        "accessors": accessors,
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0},
                                     "targets": [target]}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
    }
    path.write_text(json.dumps(document), encoding="utf-8")


def test_imports_position_and_normal_deltas(tmp_path):
    path = tmp_path / "morph.gltf"
    _write_gltf(path)
    result = load_gltf_morph_targets(path)
    assert len(result) == 1
    assert len(result[0]) == 1
    target = result[0][0][0]
    assert target.positions[0] == Vec3(0, 0, 1)
    assert target.normals[0] == Vec3(0, 0, 0.1)


def test_imports_position_deltas_without_optional_normals(tmp_path):
    path = tmp_path / "morph.gltf"
    _write_gltf(path, include_normal=False)
    target = load_gltf_morph_targets(path)[0][0][0]
    assert target.positions[2] == Vec3(0, 0, 1)
    assert target.normals == ()


def test_rejects_morph_target_vertex_count_mismatch(tmp_path):
    path = tmp_path / "morph.gltf"
    _write_gltf(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["accessors"][1]["count"] = 2
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="matching base vertices"):
        load_gltf_morph_targets(path)


def test_scene_imports_mesh_default_morph_weights(tmp_path):
    path = tmp_path / "morph.gltf"
    _write_gltf(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["meshes"][0]["weights"] = [0.65]
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)
    assert scene.root.children[0].morph_weights == [0.65]


def test_scene_defaults_missing_morph_weights_to_zero(tmp_path):
    path = tmp_path / "morph.gltf"
    _write_gltf(path)
    scene = load_gltf_scene(path)
    assert scene.root.children[0].morph_weights == [0.0]


@pytest.mark.parametrize("weights", [[0.1, 0.2], [float("nan")], ["bad"]])
def test_scene_rejects_invalid_mesh_morph_weights(tmp_path, weights):
    path = tmp_path / "morph.gltf"
    _write_gltf(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["meshes"][0]["weights"] = weights
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="weights"):
        load_gltf_scene(path)



def test_scene_node_morph_weights_override_mesh_defaults(tmp_path):
    path = tmp_path / "morph.gltf"
    _write_gltf(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["meshes"][0]["weights"] = [0.65]
    document["nodes"][0]["weights"] = [0.2]
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)
    assert scene.root.children[0].morph_weights == [0.2]


def test_scene_nodes_sharing_mesh_keep_independent_morph_weights(tmp_path):
    path = tmp_path / "morph.gltf"
    _write_gltf(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["meshes"][0]["weights"] = [0.6]
    document["nodes"] = [
        {"mesh": 0, "weights": [0.1]},
        {"mesh": 0, "weights": [0.9]},
    ]
    document["scenes"][0]["nodes"] = [0, 1]
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = load_gltf_scene(path)
    assert scene.root.children[0].morph_weights == [0.1]
    assert scene.root.children[1].morph_weights == [0.9]


@pytest.mark.parametrize("weights", [[0.1, 0.2], [float("inf")], ["bad"]])
def test_scene_rejects_invalid_node_morph_weights(tmp_path, weights):
    path = tmp_path / "morph.gltf"
    _write_gltf(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["nodes"][0]["weights"] = weights
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="weights"):
        load_gltf_scene(path)


def test_scene_rejects_node_morph_weights_without_mesh(tmp_path):
    path = tmp_path / "morph.gltf"
    _write_gltf(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["nodes"][0] = {"weights": [0.5]}
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="without a mesh"):
        load_gltf_scene(path)
