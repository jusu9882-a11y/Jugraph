import base64
import json
import math
import struct

import pytest

import jugraph


def write_animated_gltf(tmp_path, interpolation="LINEAR", target_node=0, rotation_target_node=0):
    payload = struct.pack(
        "<2f6f8f",
        0.0, 1.0,
        0.0, 0.0, 0.0,
        2.0, 4.0, 6.0,
        0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0),
    )
    views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": 8},
        {"buffer": 0, "byteOffset": 8, "byteLength": 24},
        {"buffer": 0, "byteOffset": 32, "byteLength": 32},
    ]
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"},
        {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC4"},
    ]
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{
            "byteLength": len(payload),
            "uri": "data:application/octet-stream;base64," + base64.b64encode(payload).decode("ascii"),
        }],
        "bufferViews": views,
        "accessors": accessors,
        "nodes": [{"name": "AnimatedNode"}, {"name": "SkeletonJoint"}],
        "scenes": [{"nodes": [0, 1]}],
        "scene": 0,
        "animations": [{
            "name": "MoveAndTurn",
            "samplers": [
                {"input": 0, "output": 1, "interpolation": interpolation},
                {"input": 0, "output": 2, "interpolation": "LINEAR"},
            ],
            "channels": [
                {"sampler": 0, "target": {"node": target_node, "path": "translation"}},
                {"sampler": 1, "target": {"node": rotation_target_node, "path": "rotation"}},
            ],
        }],
    }
    path = tmp_path / "animated.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_load_gltf_animations_binds_linear_channels_to_scene_nodes(tmp_path):
    path = write_animated_gltf(tmp_path)
    scene = jugraph.load_gltf_scene(path)
    clips = jugraph.load_gltf_animations(path, scene)

    assert len(clips) == 1
    assert clips[0].duration == pytest.approx(1.0)
    node = scene.root.children[0]
    animator = jugraph.Animator(clips[0], loop=False)
    animator.seek(0.5)

    assert node.transform.position == jugraph.Vec3(1.0, 2.0, 3.0)
    assert node.transform.rotation.z == pytest.approx(math.pi / 4.0)


def test_gltf_animation_rejects_unsupported_interpolation(tmp_path):
    path = write_animated_gltf(tmp_path, interpolation="CUBICSPLINE")
    scene = jugraph.load_gltf_scene(path)

    with pytest.raises(ValueError, match="not supported"):
        jugraph.load_gltf_animations(path, scene)


def test_gltf_animation_rejects_targets_outside_selected_scene(tmp_path):
    path = write_animated_gltf(tmp_path, target_node=4)
    scene = jugraph.load_gltf_scene(path)

    with pytest.raises(ValueError, match="outside the loaded scene"):
        jugraph.load_gltf_animations(path, scene)


def test_gltf_animation_requires_matching_float_key_counts(tmp_path):
    path = write_animated_gltf(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["accessors"][1]["count"] = 1
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = jugraph.load_gltf_scene(path)

    with pytest.raises(ValueError, match="key counts"):
        jugraph.load_gltf_animations(path, scene)



def test_gltf_animation_drives_skin_joint_palette(tmp_path):
    from jugraph.gltf_scene import GLTFSkin
    from jugraph.scene import _skin_palette

    path = write_animated_gltf(tmp_path, rotation_target_node=1)
    scene = jugraph.load_gltf_scene(path)
    mesh_node, joint_node = scene.root.children
    mesh_node.skin = GLTFSkin(
        [joint_node],
        [(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)],
    )

    clips = jugraph.load_gltf_animations(path, scene)
    animator = jugraph.Animator(clips[0], loop=False)
    animator.seek(0.5)

    assert joint_node.transform.rotation.z == pytest.approx(math.pi / 4.0)
    palette = _skin_palette(mesh_node)
    assert len(palette) == 1
    assert palette[0].at(0, 0) == pytest.approx(math.sqrt(0.5), abs=1e-6)
    assert palette[0].at(1, 0) == pytest.approx(math.sqrt(0.5), abs=1e-6)



def write_morph_weight_animation(tmp_path, weights=(0.0, 1.0), target_count=1):
    times = struct.pack("<2f", 0.0, 2.0)
    positions = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    deltas = struct.pack("<9f", 0, 0, 1, 0, 0, 1, 0, 0, 1)
    weight_data = struct.pack("<" + "f" * (2 * target_count), *weights)
    chunks = [times, positions, deltas, weight_data]
    offsets = [0]
    for chunk in chunks:
        offsets.append(offsets[-1] + len(chunk))
    blob = b"".join(chunks)
    views = [
        {"buffer": 0, "byteOffset": offsets[i], "byteLength": len(chunks[i])}
        for i in range(len(chunks))
    ]
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"},
        {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": 3, "componentType": 5126,
         "count": 2 * target_count, "type": "SCALAR"},
    ]
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob),
                     "uri": "data:application/octet-stream;base64,"
                            + base64.b64encode(blob).decode("ascii")}],
        "bufferViews": views,
        "accessors": accessors,
        "meshes": [{"weights": [0.0] * target_count,
                    "primitives": [{"attributes": {"POSITION": 1},
                                    "targets": [{"POSITION": 2}
                                                for _ in range(target_count)]}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "animations": [{
            "samplers": [{"input": 0, "output": 3, "interpolation": "LINEAR"}],
            "channels": [{"sampler": 0,
                          "target": {"node": 0, "path": "weights"}}],
        }],
    }
    path = tmp_path / "morph-animation.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_gltf_animation_imports_and_interpolates_morph_weights(tmp_path):
    path = write_morph_weight_animation(tmp_path, weights=(0.0, 1.0))
    scene = jugraph.load_gltf_scene(path)
    clips = jugraph.load_gltf_animations(path, scene)
    assert len(clips) == 1
    animator = jugraph.Animator(clips[0], loop=False)
    animator.seek(1.0)
    assert scene.root.children[0].morph_weights == pytest.approx([0.5])


def test_gltf_animation_imports_multiple_morph_weight_channels(tmp_path):
    path = write_morph_weight_animation(
        tmp_path, weights=(0.0, 0.25, 1.0, 0.75), target_count=2
    )
    scene = jugraph.load_gltf_scene(path)
    clips = jugraph.load_gltf_animations(path, scene)
    animator = jugraph.Animator(clips[0], loop=False)
    animator.seek(1.0)
    assert scene.root.children[0].morph_weights == pytest.approx([0.5, 0.5])


def test_gltf_animation_rejects_morph_weight_count_mismatch(tmp_path):
    path = write_morph_weight_animation(tmp_path, weights=(0.0, 1.0))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["accessors"][3]["count"] = 1
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = jugraph.load_gltf_scene(path)
    with pytest.raises(ValueError, match="output values"):
        jugraph.load_gltf_animations(path, scene)


def test_gltf_animation_rejects_weights_on_node_without_morph_targets(tmp_path):
    path = write_animated_gltf(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["animations"][0]["channels"][0]["target"]["path"] = "weights"
    path.write_text(json.dumps(document), encoding="utf-8")
    scene = jugraph.load_gltf_scene(path)
    with pytest.raises(ValueError, match="without morph targets"):
        jugraph.load_gltf_animations(path, scene)
