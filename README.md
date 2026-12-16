# JUGRAPH

**A native 3D graphics library for Python — JUSU TECH TEAM.**

JUGRAPH is a Python-first 3D graphics library backed by a native C++ core. The initial graphics backend uses GLFW for desktop windows and OpenGL 3.3 core contexts. The backend is designed to be replaceable as the library grows.

## Project status

JUGRAPH has completed its initial foundation, 3D math, and geometry work. **Phase 3 is in progress.** The current renderer foundation creates and manages desktop windows with OpenGL 3.3 contexts on Windows and Linux. GPU buffers, shader compilation, draw calls, scene management, and materials are not implemented yet.

## Development requirements

- Python 3.9+
- C++17 compiler
- CMake 3.18+
- Git (CMake fetches GLFW 3.4 during the native build)
- Windows or Linux
- A desktop display session to create a window (CI checks compile and import without opening a window)

On Linux, GLFW's X11 development dependencies are required. The CI workflow installs these automatically.

## Build and install

From the repository root:

```bash
python -m pip install --upgrade pip
python -m pip install ".[test]"
python -m pytest -v
```

CMake builds the native extension, pybind11 provides the Python bindings, and GLFW is fetched at the pinned 3.4 release.

## First smoke test

```python
import jugraph

engine = jugraph.Engine()
engine.initialize()
print(jugraph.__version__, engine.is_initialized)
engine.shutdown()
```

## Window and OpenGL context

Creating a window requires a working desktop display and graphics driver:

```python
import jugraph

with_window = jugraph.Window(1280, 720, "JUGRAPH")
try:
    while not with_window.should_close:
        with_window.poll_events()
        with_window.swap_buffers()
finally:
    with_window.request_close()
```

The current API also exposes `size`, `framebuffer_size`, `is_open`, `make_context_current()`, and `request_close()`. The window owns its GLFW handle and cannot be copied.

## Roadmap

1. Foundation and native/Python bridge — complete
2. 3D mathematics and geometry — complete
3. OpenGL renderer foundations — in progress
4. Scene and camera systems
5. Materials and lighting
6. Animation
7. Asset import/export
8. Physics and interaction
9. Advanced rendering
10. Extended ecosystem
11. Cross-platform expansion
12. 1.0 release

## Licensing

JUGRAPH is proprietary software. All rights are reserved by JUSU TECH TEAM. No license to use, copy, modify, or distribute this software is granted by publication of this repository. Third-party dependencies remain subject to their own licenses.
