import jugraph


def test_window_type_is_exported_without_opening_a_display():
    assert hasattr(jugraph, "Window")
    assert callable(jugraph.Window)
