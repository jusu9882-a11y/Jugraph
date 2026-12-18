"""Weighted transform and morph animation layers with cross-fading."""

import math

from ._native import Vec3
from .animation import AnimationClip, _finite_time, _lerp_angle
from .scene import SceneNode


def _finite_weight(value):
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Animation layer weight must be finite and non-negative")
    return value


def _copy_vec3(value):
    return Vec3(float(value.x), float(value.y), float(value.z))


class AnimationLayer:
    """A playable weighted instance of an AnimationClip."""

    def __init__(self, clip, weight=1.0, loop=True):
        if not isinstance(clip, AnimationClip):
            raise TypeError("clip must be an AnimationClip")
        self.clip = clip
        self._weight = _finite_weight(weight)
        self.loop = bool(loop)
        self.time = 0.0
        self.is_playing = True
        self._fade_start = self._weight
        self._fade_target = self._weight
        self._fade_duration = 0.0
        self._fade_elapsed = 0.0

    @property
    def weight(self):
        return self._weight

    @weight.setter
    def weight(self, value):
        self._weight = _finite_weight(value)
        self._fade_start = self._weight
        self._fade_target = self._weight
        self._fade_duration = 0.0
        self._fade_elapsed = 0.0

    def fade_to(self, weight, duration):
        """Linearly transition to weight over duration seconds."""
        target = _finite_weight(weight)
        duration = _finite_time(duration, "Fade duration")
        self._fade_start = self._weight
        self._fade_target = target
        self._fade_duration = duration
        self._fade_elapsed = 0.0
        if duration == 0.0:
            self.weight = target

    def play(self):
        self.is_playing = True

    def pause(self):
        self.is_playing = False

    def seek(self, time):
        time = _finite_time(time, "Animation time")
        duration = self.clip.duration
        if duration > 0.0:
            self.time = time % duration if self.loop else min(time, duration)
        else:
            self.time = 0.0

    def stop(self, reset=True):
        self.is_playing = False
        if reset:
            self.time = 0.0

    def _update(self, delta_seconds):
        if self._fade_elapsed < self._fade_duration:
            self._fade_elapsed = min(self._fade_duration, self._fade_elapsed + delta_seconds)
            amount = self._fade_elapsed / self._fade_duration
            self._weight = self._fade_start + (self._fade_target - self._fade_start) * amount
        if not self.is_playing:
            return
        duration = self.clip.duration
        if duration <= 0.0:
            self.time = 0.0
            self.is_playing = False
        elif self.loop:
            self.time = (self.time + delta_seconds) % duration
        else:
            self.time = min(self.time + delta_seconds, duration)
            if self.time >= duration:
                self.is_playing = False


class AnimationMixer:
    """Blend multiple animation clips onto shared scene nodes.

    Each layer contributes according to its non-negative weight. Weights below
    one leave the remaining influence to the node's captured rest pose; weights
    above one are normalized. Rotation blends use shortest angular offsets from
    that rest pose, avoiding long-way interpolation around the wrap boundary.
    """

    _CHANNELS = ("position", "rotation", "scale")

    def __init__(self):
        self.layers = []
        self._rest_pose = {}
        self._rest_morph_weights = {}

    def add_layer(self, clip, weight=1.0, loop=True):
        layer = AnimationLayer(clip, weight=weight, loop=loop)
        for track in clip.tracks:
            node = track.node
            if node not in self._rest_pose:
                self._rest_pose[node] = {
                    channel: _copy_vec3(getattr(node.transform, channel))
                    for channel in self._CHANNELS
                }
            if node not in self._rest_morph_weights:
                values = [track._sample_morph_weights(0.0) for track in clip.tracks if track.node is node]
                count = len(values[0]) if values and values[0] is not None else len(node.morph_weights)
                if any(value is not None and len(value) != count for value in values):
                    raise ValueError("Morph weight animation tracks must have matching lengths")
                rest = list(node.morph_weights)
                if rest and len(rest) != count:
                    raise ValueError("Node rest morph weights must match animated target count")
                if not rest and count:
                    rest = [0.0] * count
                self._rest_morph_weights[node] = tuple(rest)
        self.layers.append(layer)
        return layer

    def remove_layer(self, layer):
        if layer not in self.layers:
            raise ValueError("Animation layer is not part of this mixer")
        self.layers.remove(layer)

    def clear(self):
        self.layers.clear()
        self._rest_pose.clear()
        self._rest_morph_weights.clear()

    def update(self, delta_seconds):
        delta_seconds = float(delta_seconds)
        if not math.isfinite(delta_seconds) or delta_seconds < 0.0:
            raise ValueError("Animation delta must be finite and non-negative")
        for layer in self.layers:
            layer._update(delta_seconds)
        return self.evaluate()

    def evaluate(self):
        """Apply the current weighted pose and return the number of nodes blended."""
        contributions = {}
        for layer in self.layers:
            if layer.weight <= 0.0:
                continue
            for track in layer.clip.tracks:
                node_values = contributions.setdefault(
                    track.node, {name: [] for name in self._CHANNELS} | {"morph_weights": []}
                )
                for channel in self._CHANNELS:
                    value = track._sample_channel(layer.time, channel)
                    if value is not None:
                        node_values[channel].append((layer.weight, value))
                morph_values = track._sample_morph_weights(layer.time)
                if morph_values is not None:
                    node_values["morph_weights"].append((layer.weight, morph_values))

        for node, rest_channels in self._rest_pose.items():
            node_values = contributions.get(node, {})
            for channel in self._CHANNELS:
                rest = rest_channels[channel]
                samples = node_values.get(channel, [])
                total = sum(weight for weight, _ in samples)
                if total <= 0.0:
                    result = rest
                else:
                    divisor = max(1.0, total)
                    rest_weight = max(0.0, 1.0 - total)
                    components = []
                    for axis in ("x", "y", "z"):
                        base = float(getattr(rest, axis)) * rest_weight
                        for weight, sample in samples:
                            sample_value = float(getattr(sample, axis))
                            if channel == "rotation":
                                sample_value = _lerp_angle(float(getattr(rest, axis)), sample_value, 1.0)
                                base += weight * sample_value
                            else:
                                base += weight * sample_value
                        components.append(base / divisor)
                    if channel == "rotation":
                        # The weighted sum above is expressed in absolute angles
                        # after shortest-path unwrapping around the rest pose.
                        result = Vec3(*components)
                    else:
                        result = Vec3(*components)
                setattr(node.transform, channel, _copy_vec3(result))

            morph_samples = node_values.get("morph_weights", [])
            rest = self._rest_morph_weights.get(node, ())
            if morph_samples or rest:
                count = len(morph_samples[0][1]) if morph_samples else len(rest)
                if any(len(values) != count for _, values in morph_samples):
                    raise ValueError("Blended morph weight channels must have matching lengths")
                if rest and len(rest) != count:
                    raise ValueError("Blended morph weights must match the node rest pose")
                if not rest:
                    rest = (0.0,) * count
                total = sum(weight for weight, _ in morph_samples)
                divisor = max(1.0, total)
                rest_weight = max(0.0, 1.0 - total)
                node.morph_weights = [
                    (rest[index] * rest_weight
                     + sum(weight * values[index] for weight, values in morph_samples))
                    / divisor
                    for index in range(count)
                ]
        return len(self._rest_pose)
