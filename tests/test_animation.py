import math

import pytest

import jugraph


def make_track(node=None):
    node = node or jugraph.SceneNode("animated")
    return node, jugraph.AnimationTrack(
        node,
        [
            jugraph.Keyframe(0.0, position=jugraph.Vec3(0, 0, 0),
                             rotation=jugraph.Vec3(0, 0, math.radians(350))),
            jugraph.Keyframe(2.0, position=jugraph.Vec3(10, 4, 2),
                             rotation=jugraph.Vec3(0, 0, math.radians(10)),
                             scale=jugraph.Vec3(2, 2, 2)),
        ],
    )


def test_animation_track_interpolates_transform_channels():
    node, track = make_track()
    track.apply(1.0)
    assert node.transform.position.x == pytest.approx(5.0)
    assert node.transform.position.y == pytest.approx(2.0)
    assert node.transform.scale == jugraph.Vec3(2, 2, 2)
    assert node.transform.rotation.z == pytest.approx(2 * math.pi)


def test_animation_track_holds_first_and_last_samples():
    node, track = make_track()
    track.apply(0.0)
    assert node.transform.position == jugraph.Vec3(0, 0, 0)
    track.apply(8.0)
    assert node.transform.position == jugraph.Vec3(10, 4, 2)


def test_animation_clip_and_looping_animator():
    node, track = make_track()
    clip = jugraph.AnimationClip([track])
    animator = jugraph.Animator(clip)
    animator.play()
    assert animator.update(0.5) == pytest.approx(0.5)
    assert node.transform.position.x == pytest.approx(2.5)
    assert animator.update(2.0) == pytest.approx(0.5)
    assert animator.is_playing


def test_non_looping_animator_stops_at_clip_end():
    node, track = make_track()
    animator = jugraph.Animator(jugraph.AnimationClip([track]), loop=False)
    animator.play()
    assert animator.update(5.0) == pytest.approx(2.0)
    assert node.transform.position == jugraph.Vec3(10, 4, 2)
    assert not animator.is_playing


def test_animator_seek_pause_and_stop():
    node, track = make_track()
    animator = jugraph.Animator(jugraph.AnimationClip([track]), loop=False)
    animator.seek(1.0)
    assert node.transform.position.x == pytest.approx(5.0)
    animator.play()
    animator.pause()
    assert animator.update(0.5) == pytest.approx(1.0)
    animator.stop()
    assert animator.time == pytest.approx(0.0)
    assert node.transform.position == jugraph.Vec3(0, 0, 0)


def test_animation_rejects_invalid_keyframes_and_tracks():
    node = jugraph.SceneNode()
    with pytest.raises(ValueError, match="non-negative"):
        jugraph.Keyframe(-1.0, position=jugraph.Vec3())
    with pytest.raises(ValueError, match="at least one"):
        jugraph.Keyframe(0.0)
    with pytest.raises(TypeError, match="position"):
        jugraph.Keyframe(0.0, position=(0, 0, 0))
    with pytest.raises(ValueError, match="finite"):
        jugraph.Keyframe(0.0, position=jugraph.Vec3(float("nan"), 0, 0))
    with pytest.raises(ValueError, match="unique"):
        jugraph.AnimationTrack(node, [jugraph.Keyframe(1, position=jugraph.Vec3()),
                                      jugraph.Keyframe(1, scale=jugraph.Vec3(1, 1, 1))])


def test_animation_rejects_invalid_time_and_duplicate_node_tracks():
    node, track = make_track()
    with pytest.raises(ValueError, match="delta"):
        jugraph.Animator(jugraph.AnimationClip([track])).update(-0.1)
    with pytest.raises(ValueError, match="one track"):
        jugraph.AnimationClip([track, make_track(node)[1]])
