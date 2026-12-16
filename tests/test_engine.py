import pytest

import jugraph


def test_package_version():
    assert jugraph.__version__ == "0.1.0"


def test_engine_lifecycle():
    engine = jugraph.Engine()
    assert engine.is_initialized is False

    engine.initialize()
    assert engine.is_initialized is True

    engine.shutdown()
    assert engine.is_initialized is False


def test_double_initialize_is_rejected():
    engine = jugraph.Engine()
    engine.initialize()
    with pytest.raises(RuntimeError, match="already initialized"):
        engine.initialize()


def test_shutdown_is_idempotent():
    engine = jugraph.Engine()
    engine.shutdown()
    engine.shutdown()
    assert engine.is_initialized is False


def test_native_version():
    assert jugraph.Engine().version == jugraph.__version__
