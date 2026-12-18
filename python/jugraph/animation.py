"""Keyframe-based transform animation for scene nodes."""

from dataclasses import dataclass
import math
from typing import List, Optional

from ._native import Vec3
from .scene import SceneNode


def _finite_time(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(label + " must be finite and non-negative")
    return value


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_angle(a: float, b: float, t: float) -> float:
    delta = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + delta * t


def _lerp_vec3(a: Vec3, b: Vec3, t: float, angular: bool = False) -> Vec3:
    fn = _lerp_angle if angular else _lerp
    return Vec3(fn(a.x, b.x, t), fn(a.y, b.y, t), fn(a.z, b.z, t))


@dataclass
class Keyframe:
    """A transform sample at a non-negative time in seconds."""

    time: float
    position: Optional[Vec3] = None
    rotation: Optional[Vec3] = None
    scale: Optional[Vec3] = None
    morph_weights: Optional[tuple] = None

    def __post_init__(self):
        self.time = _finite_time(self.time, "Keyframe time")
        if (self.position is None and self.rotation is None and self.scale is None
                and self.morph_weights is None):
            raise ValueError("A keyframe must contain at least one animation channel")
        for label, value in (
            ("position", self.position),
            ("rotation", self.rotation),
            ("scale", self.scale),
        ):
            if value is not None and not isinstance(value, Vec3):
                raise TypeError("Keyframe " + label + " must be a Vec3 or None")
            if value is not None and not all(math.isfinite(float(component)) for component in (value.x, value.y, value.z)):
                raise ValueError("Keyframe " + label + " components must be finite")
        if self.morph_weights is not None:
            if not isinstance(self.morph_weights, (list, tuple)) or not self.morph_weights:
                raise ValueError("Keyframe morph_weights must be a non-empty sequence")
            try:
                weights = tuple(float(value) for value in self.morph_weights)
            except (TypeError, ValueError) as exc:
                raise ValueError("Keyframe morph_weights must be numeric") from exc
            if not all(math.isfinite(value) for value in weights):
                raise ValueError("Keyframe morph_weights must be finite")
            self.morph_weights = weights


class AnimationTrack:
    """Keyframes that animate one SceneNode's transform."""

    def __init__(self, node: SceneNode, keyframes: List[Keyframe]):
        if not isinstance(node, SceneNode):
            raise TypeError("Animation track node must be a SceneNode")
        if not isinstance(keyframes, (list, tuple)) or not keyframes:
            raise ValueError("Animation track requires at least one keyframe")
        if any(not isinstance(frame, Keyframe) for frame in keyframes):
            raise TypeError("Animation track entries must be Keyframe values")
        ordered = sorted(keyframes, key=lambda frame: frame.time)
        if any(a.time == b.time for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Keyframe times must be unique within a track")
        self.node = node
        self.keyframes = tuple(ordered)

    @property
    def duration(self) -> float:
        return self.keyframes[-1].time

    def _sample_channel(self, time: float, channel: str):
        samples = [(frame.time, getattr(frame, channel)) for frame in self.keyframes
                   if getattr(frame, channel) is not None]
        if not samples:
            return None
        if time <= samples[0][0]:
            return samples[0][1]
        if time >= samples[-1][0]:
            return samples[-1][1]
        for (left_time, left), (right_time, right) in zip(samples, samples[1:]):
            if left_time <= time <= right_time:
                amount = (time - left_time) / (right_time - left_time)
                return _lerp_vec3(left, right, amount, angular=(channel == "rotation"))
        return samples[-1][1]

    def apply(self, time: float) -> None:
        time = _finite_time(time, "Animation time")
        for channel in ("position", "rotation", "scale"):
            value = self._sample_channel(time, channel)
            if value is not None:
                setattr(self.node.transform, channel, value)
        weight_samples = [(frame.time, frame.morph_weights) for frame in self.keyframes
                          if frame.morph_weights is not None]
        if weight_samples:
            if any(len(weights) != len(weight_samples[0][1])
                   for _, weights in weight_samples):
                raise ValueError("Morph weight keyframes must have matching lengths")
            if time <= weight_samples[0][0]:
                self.node.morph_weights = list(weight_samples[0][1])
            elif time >= weight_samples[-1][0]:
                self.node.morph_weights = list(weight_samples[-1][1])
            else:
                for (left_time, left), (right_time, right) in zip(
                        weight_samples, weight_samples[1:]):
                    if left_time <= time <= right_time:
                        amount = (time - left_time) / (right_time - left_time)
                        self.node.morph_weights = [
                            _lerp(a, b, amount) for a, b in zip(left, right)
                        ]
                        break


class AnimationClip:
    """A collection of node tracks with a duration derived from its keyframes."""

    def __init__(self, tracks: List[AnimationTrack]):
        if not isinstance(tracks, (list, tuple)) or not tracks:
            raise ValueError("Animation clip requires at least one track")
        if any(not isinstance(track, AnimationTrack) for track in tracks):
            raise TypeError("Animation clip entries must be AnimationTrack values")
        nodes = [track.node for track in tracks]
        if len({id(node) for node in nodes}) != len(nodes):
            raise ValueError("An animation clip may contain only one track per node")
        self.tracks = tuple(tracks)
        self.duration = max(track.duration for track in self.tracks)

    def apply(self, time: float) -> None:
        for track in self.tracks:
            track.apply(time)


class Animator:
    """Playback controller for an AnimationClip."""

    def __init__(self, clip: AnimationClip, loop: bool = True):
        if not isinstance(clip, AnimationClip):
            raise TypeError("clip must be an AnimationClip")
        self.clip = clip
        self.loop = bool(loop)
        self._time = 0.0
        self._playing = False

    @property
    def time(self) -> float:
        return self._time

    @property
    def is_playing(self) -> bool:
        return self._playing

    def play(self) -> None:
        self._playing = True

    def pause(self) -> None:
        self._playing = False

    def stop(self, reset: bool = True) -> None:
        self._playing = False
        if reset:
            self.seek(0.0)

    def seek(self, time: float) -> None:
        time = _finite_time(time, "Animation time")
        if self.clip.duration > 0.0:
            self._time = time % self.clip.duration if self.loop else min(time, self.clip.duration)
        else:
            self._time = 0.0
        self.clip.apply(self._time)

    def update(self, delta_seconds: float) -> float:
        delta_seconds = float(delta_seconds)
        if not math.isfinite(delta_seconds) or delta_seconds < 0.0:
            raise ValueError("Animation delta must be finite and non-negative")
        if self._playing:
            next_time = self._time + delta_seconds
            if self.clip.duration > 0.0:
                if self.loop:
                    next_time %= self.clip.duration
                else:
                    next_time = min(next_time, self.clip.duration)
                    if next_time >= self.clip.duration:
                        self._playing = False
            else:
                next_time = 0.0
                self._playing = False
            self._time = next_time
            self.clip.apply(self._time)
        return self._time
