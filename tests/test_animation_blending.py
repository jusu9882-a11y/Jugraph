import math

import pytest

import jugraph


def make_clip(node, start, end=None, channel="position"):
    if end is None:
        end = start
    first = jugraph.Keyframe(0.0, **{channel: start})
    last = jugraph.Keyframe(1.0, **{channel: end})
    return jugraph.AnimationClip([jugraph.AnimationTrack(node, [first, last])])


def test_mixer_blends_two_clips_by_weight():
    node = jugraph.SceneNode("blend")
    mixer = jugraph.AnimationMixer()
    mixer.add_layer(make_clip(node, jugraph.Vec3(10, 0, 0)), weight=0.25)
    mixer.add_layer(make_clip(node, jugraph.Vec3(20, 0, 0)), weight=0.75)

    assert mixer.evaluate() == 1
    assert node.transform.position.x == pytest.approx(17.5)


def test_mixer_uses_rest_pose_for_unfilled_weight():
    node = jugraph.SceneNode(
        "rest",
        jugraph.Transform(position=jugraph.Vec3(2, 0, 0)),
    )
    mixer = jugraph.AnimationMixer()
    mixer.add_layer(make_clip(node, jugraph.Vec3(10, 0, 0)), weight=0.25)

    mixer.evaluate()
    assert node.transform.position.x == pytest.approx(4.0)


def test_mixer_normalizes_weights_above_one():
    node = jugraph.SceneNode("normalized")
    mixer = jugraph.AnimationMixer()
    mixer.add_layer(make_clip(node, jugraph.Vec3(10, 0, 0)), weight=2.0)
    mixer.add_layer(make_clip(node, jugraph.Vec3(20, 0, 0)), weight=2.0)

    mixer.evaluate()
    assert node.transform.position.x == pytest.approx(15.0)


def test_mixer_rotation_uses_shortest_angle_from_rest_pose():
    node = jugraph.SceneNode("rotation")
    clip = make_clip(
        node,
        jugraph.Vec3(0, 0, math.radians(350)),
        channel="rotation",
    )
    mixer = jugraph.AnimationMixer()
    mixer.add_layer(clip, weight=0.5)

    mixer.evaluate()
    assert node.transform.rotation.z == pytest.approx(math.radians(-5), abs=2e-7)


def test_layer_fade_crossfades_two_clips():
    node = jugraph.SceneNode("crossfade")
    mixer = jugraph.AnimationMixer()
    outgoing = mixer.add_layer(make_clip(node, jugraph.Vec3(10, 0, 0)), weight=1.0)
    incoming = mixer.add_layer(make_clip(node, jugraph.Vec3(20, 0, 0)), weight=0.0)
    outgoing.fade_to(0.0, 1.0)
    incoming.fade_to(1.0, 1.0)

    mixer.update(0.5)
    assert outgoing.weight == pytest.approx(0.5)
    assert incoming.weight == pytest.approx(0.5)
    assert node.transform.position.x == pytest.approx(15.0)


def test_layer_playback_pause_seek_and_non_looping_end():
    node = jugraph.SceneNode("playback")
    layer_clip = make_clip(node, jugraph.Vec3(0, 0, 0), jugraph.Vec3(10, 0, 0))
    mixer = jugraph.AnimationMixer()
    layer = mixer.add_layer(layer_clip, loop=False)
    layer.seek(0.5)
    mixer.evaluate()
    assert node.transform.position.x == pytest.approx(5.0)

    layer.pause()
    mixer.update(0.25)
    assert layer.time == pytest.approx(0.5)
    layer.play()
    mixer.update(0.75)
    assert layer.time == pytest.approx(1.0)
    assert not layer.is_playing
    assert node.transform.position.x == pytest.approx(10.0)


def test_mixer_rejects_invalid_layers_weights_and_deltas():
    node = jugraph.SceneNode("validation")
    clip = make_clip(node, jugraph.Vec3())
    mixer = jugraph.AnimationMixer()
    with pytest.raises(ValueError, match="weight"):
        mixer.add_layer(clip, weight=-1.0)
    layer = mixer.add_layer(clip)
    with pytest.raises(ValueError, match="Fade duration"):
        layer.fade_to(0.0, -1.0)
    with pytest.raises(ValueError, match="delta"):
        mixer.update(float("nan"))
    with pytest.raises(ValueError, match="not part"):
        mixer.remove_layer(jugraph.AnimationLayer(clip))



def make_morph_clip(node, start, end):
    track = jugraph.AnimationTrack(node, [
        jugraph.Keyframe(0.0, morph_weights=start),
        jugraph.Keyframe(1.0, morph_weights=end),
    ])
    return jugraph.AnimationClip([track])


def test_mixer_blends_morph_weights_between_layers():
    node = jugraph.SceneNode("morph-blend")
    node.morph_weights = [0.0, 0.0]
    mixer = jugraph.AnimationMixer()
    mixer.add_layer(make_morph_clip(node, [1.0, 0.0], [1.0, 0.0]), weight=0.25)
    mixer.add_layer(make_morph_clip(node, [0.0, 1.0], [0.0, 1.0]), weight=0.75)
    assert mixer.evaluate() == 1
    assert node.morph_weights == pytest.approx([0.25, 0.75])


def test_mixer_blends_morph_weights_with_rest_pose():
    node = jugraph.SceneNode("morph-rest")
    node.morph_weights = [0.2, 0.4]
    mixer = jugraph.AnimationMixer()
    mixer.add_layer(make_morph_clip(node, [1.0, 0.0], [1.0, 0.0]), weight=0.5)
    mixer.evaluate()
    assert node.morph_weights == pytest.approx([0.6, 0.2])


def test_mixer_normalizes_morph_weights_above_one():
    node = jugraph.SceneNode("morph-normalized")
    node.morph_weights = [0.0]
    mixer = jugraph.AnimationMixer()
    mixer.add_layer(make_morph_clip(node, [0.2], [0.2]), weight=2.0)
    mixer.add_layer(make_morph_clip(node, [0.8], [0.8]), weight=2.0)
    mixer.evaluate()
    assert node.morph_weights == pytest.approx([0.5])


def test_mixer_crossfades_morph_weights():
    node = jugraph.SceneNode("morph-crossfade")
    node.morph_weights = [0.0]
    mixer = jugraph.AnimationMixer()
    outgoing = mixer.add_layer(make_morph_clip(node, [0.0], [0.0]), weight=1.0)
    incoming = mixer.add_layer(make_morph_clip(node, [1.0], [1.0]), weight=0.0)
    outgoing.fade_to(0.0, 1.0)
    incoming.fade_to(1.0, 1.0)
    mixer.update(0.5)
    assert node.morph_weights == pytest.approx([0.5])


def test_mixer_rejects_mismatched_morph_weight_channels():
    node = jugraph.SceneNode("morph-invalid")
    mixer = jugraph.AnimationMixer()
    mixer.add_layer(make_morph_clip(node, [0.0], [0.0]))
    mixer.add_layer(make_morph_clip(node, [0.0, 0.0], [1.0, 1.0]))
    with pytest.raises(ValueError, match="matching lengths"):
        mixer.evaluate()



def test_mixer_restores_morph_rest_pose_when_all_layers_fade_out():
    node = jugraph.SceneNode("morph-restored")
    node.morph_weights = [0.3]
    mixer = jugraph.AnimationMixer()
    layer = mixer.add_layer(make_morph_clip(node, [1.0], [1.0]))
    mixer.evaluate()
    layer.fade_to(0.0, 1.0)
    mixer.update(1.0)
    assert node.morph_weights == pytest.approx([0.3])
