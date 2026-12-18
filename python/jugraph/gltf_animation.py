"""glTF animation channel import into JUGRAPH transform clips.

LINEAR translation/scale and quaternion rotation channels are supported.
STEP and CUBICSPLINE interpolation are rejected explicitly until the runtime
supports their exact sampling semantics.
"""
import math
from pathlib import Path

from ._native import Vec3
from .animation import AnimationClip, AnimationTrack, Keyframe
from .gltf import _accessor_values, _load_buffers, _read_container


def _rotation_to_euler(values, label):
    x, y, z, w = (float(value) for value in values)
    length = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(length) or length <= 1.0e-12:
        raise ValueError(f"{label}: rotation quaternion must be finite and non-zero")
    x, y, z, w = x/length, y/length, z/length, w/length
    sin_x = 2.0 * (w*x + y*z)
    cos_x = 1.0 - 2.0 * (x*x + y*y)
    sin_y = 2.0 * (w*y - z*x)
    sin_z = 2.0 * (w*z + x*y)
    cos_z = 1.0 - 2.0 * (y*y + z*z)
    return Vec3(
        math.atan2(sin_x, cos_x),
        math.copysign(math.pi / 2.0, sin_y) if abs(sin_y) >= 1.0 else math.asin(sin_y),
        math.atan2(sin_z, cos_z),
    )


def load_gltf_animations(path, scene):
    """Load glTF animation clips and bind channels to nodes in a GLTFScene.

    The returned list contains AnimationClip instances ready for Animator.
    The supplied scene must have been created by load_gltf_scene so each
    imported node retains its source glTF node index.
    """
    from .gltf_scene import GLTFScene

    if not isinstance(scene, GLTFScene):
        raise TypeError("scene must be a GLTFScene")
    source = Path(path)
    document, binary = _read_container(source)
    if (not isinstance(document, dict) or not isinstance(document.get("asset"), dict)
            or document["asset"].get("version") != "2.0"):
        raise ValueError(f"{source}: expected a glTF 2.0 asset document")
    buffers = _load_buffers(document, source, binary)

    node_by_index = {}
    stack = list(scene.root.children)
    while stack:
        node = stack.pop()
        node_index = getattr(node, "gltf_node_index", None)
        if node_index is not None:
            node_by_index[node_index] = node
        stack.extend(node.children)

    animations = document.get("animations", [])
    if not isinstance(animations, list):
        raise ValueError(f"{source}: animations must be an array")
    clips = []
    for animation_index, animation in enumerate(animations):
        label = f"{source}: animation {animation_index}"
        if not isinstance(animation, dict):
            raise ValueError(f"{label} must be an object")
        samplers = animation.get("samplers", [])
        channels = animation.get("channels", [])
        if not isinstance(samplers, list) or not isinstance(channels, list):
            raise ValueError(f"{label} samplers and channels must be arrays")
        channel_samples = {}
        for channel_index, channel in enumerate(channels):
            channel_label = f"{label}, channel {channel_index}"
            if not isinstance(channel, dict) or not isinstance(channel.get("target"), dict):
                raise ValueError(f"{channel_label} must contain a target object")
            target = channel["target"]
            node_index = target.get("node")
            path_name = target.get("path")
            if not isinstance(node_index, int) or isinstance(node_index, bool) or node_index < 0:
                raise ValueError(f"{channel_label} has an invalid target node")
            if path_name not in ("translation", "rotation", "scale", "weights"):
                raise ValueError(f"{channel_label} targets an unsupported path")
            node = node_by_index.get(node_index)
            if node is None:
                raise ValueError(f"{channel_label} targets a node outside the loaded scene")
            if path_name == "weights" and not node.morph_weights:
                raise ValueError(f"{channel_label} targets a node without morph targets")
            key = (node_index, path_name)
            if key in channel_samples:
                raise ValueError(f"{channel_label} duplicates a node animation path")
            sampler_index = channel.get("sampler")
            if not isinstance(sampler_index, int) or isinstance(sampler_index, bool) or not 0 <= sampler_index < len(samplers):
                raise ValueError(f"{channel_label} has an invalid sampler index")
            sampler = samplers[sampler_index]
            if not isinstance(sampler, dict):
                raise ValueError(f"{channel_label} sampler must be an object")
            interpolation = sampler.get("interpolation", "LINEAR")
            if interpolation != "LINEAR":
                raise ValueError(f"{channel_label}: {interpolation} interpolation is not supported yet")
            input_index, output_index = sampler.get("input"), sampler.get("output")
            times, time_type = _accessor_values(document, buffers, input_index, "SCALAR", channel_label)
            expected_type = ("SCALAR" if path_name == "weights"
                             else "VEC4" if path_name == "rotation" else "VEC3")
            values, value_type = _accessor_values(document, buffers, output_index, expected_type, channel_label)
            if time_type != 5126 or value_type != 5126:
                raise ValueError(f"{channel_label}: animation input and output accessors must use FLOAT")
            target_count = len(node.morph_weights) if path_name == "weights" else 1
            expected_value_count = len(times) * target_count
            if not times or len(values) != expected_value_count:
                raise ValueError(
                    f"{channel_label}: input/output key counts must match "
                    f"(expected {expected_value_count} output values)"
                )
            time_values = [float(sample[0]) for sample in times]
            if any(not math.isfinite(t) or t < 0.0 for t in time_values):
                raise ValueError(f"{channel_label}: key times must be finite and non-negative")
            if any(a >= b for a, b in zip(time_values, time_values[1:])):
                raise ValueError(f"{channel_label}: key times must be strictly increasing")
            converted = []
            if path_name == "weights":
                flat_weights = [float(sample[0]) for sample in values]
                if not all(math.isfinite(value) for value in flat_weights):
                    raise ValueError(f"{channel_label}: morph weights must be finite")
                converted = [
                    tuple(flat_weights[offset:offset + target_count])
                    for offset in range(0, len(flat_weights), target_count)
                ]
            else:
                for value in values:
                    converted.append(_rotation_to_euler(value, channel_label) if path_name == "rotation"
                                     else Vec3(*value))
            channel_samples[key] = (node, time_values, converted)

        node_channels = {}
        for (node_index, path_name), (node, times, values) in channel_samples.items():
            entry = node_channels.setdefault(node_index, {"node": node, "frames": {}})
            for time_value, value in zip(times, values):
                frame = entry["frames"].setdefault(time_value, {})
                frame[path_name] = value

        tracks = []
        for entry in node_channels.values():
            frames = []
            for time_value, channels_at_time in sorted(entry["frames"].items()):
                # glTF calls the translation channel "translation"; JUGRAPH's
                # Transform and Keyframe APIs call the same value "position".
                keyframe_channels = {}
                if "translation" in channels_at_time:
                    keyframe_channels["position"] = channels_at_time["translation"]
                if "rotation" in channels_at_time:
                    keyframe_channels["rotation"] = channels_at_time["rotation"]
                if "scale" in channels_at_time:
                    keyframe_channels["scale"] = channels_at_time["scale"]
                if "weights" in channels_at_time:
                    keyframe_channels["morph_weights"] = channels_at_time["weights"]
                frames.append(Keyframe(time_value, **keyframe_channels))
            tracks.append(AnimationTrack(entry["node"], frames))
        if tracks:
            clips.append(AnimationClip(tracks))
    return clips
