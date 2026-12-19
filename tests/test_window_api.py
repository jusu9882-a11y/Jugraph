import pytest

import jugraph


def test_window_type_is_exported_without_opening_a_display():
    assert hasattr(jugraph, "Window")
    assert callable(jugraph.Window)


@pytest.mark.parametrize("width,height", [(0, 720), (1280, 0), (-1, 720), (1280, -1)])
def test_window_rejects_non_positive_dimensions_before_display_initialization(width, height):
    with pytest.raises(ValueError, match="dimensions must be positive"):
        jugraph.Window(width, height, "JUGRAPH")


def test_window_rejects_empty_title_before_display_initialization():
    with pytest.raises(ValueError, match="title must not be empty"):
        jugraph.Window(1280, 720, "")



def test_renderer_type_is_exported_without_opening_a_display():
    assert hasattr(jugraph, "Renderer")
    assert callable(jugraph.Renderer)


def test_renderer_exposes_matrix_uniform_api():
    assert hasattr(jugraph.Renderer, "set_uniform_mat4")
    assert callable(jugraph.Renderer.set_uniform_mat4)


def test_mat4_identity_is_available_for_renderer_uniforms():
    identity = jugraph.Mat4.identity()
    assert identity.at(0, 0) == pytest.approx(1.0)
    assert identity.at(1, 1) == pytest.approx(1.0)
    assert identity.at(2, 2) == pytest.approx(1.0)
    assert identity.at(3, 3) == pytest.approx(1.0)


def test_renderer_exposes_material_and_lighting_uniform_apis():
    assert callable(jugraph.Renderer.set_uniform_vec3)
    assert callable(jugraph.Renderer.set_uniform_vec4)
    assert callable(jugraph.Renderer.set_uniform_float)
