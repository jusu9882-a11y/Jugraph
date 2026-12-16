# JUGRAPH

**A native 3D graphics library for Python — JUSU TECH TEAM.**

JUGRAPH is being developed as a Python-first 3D graphics library backed by a native C++ core. The initial renderer is planned around OpenGL 3.3+, with a replaceable backend architecture.

## Project status

JUGRAPH is in **Phase 1: Foundation**. This phase provides the package/build skeleton, a native engine lifecycle, Python bindings, and Windows/Linux CI. It does not yet provide a renderer, window, scene graph, or GPU features.

## Development requirements

- Python 3.9+
- C++17 compiler
- CMake 3.18+
- A supported platform: Windows or Linux

## Build and install

From the repository root:

\`\`\`bash
python -m pip install --upgrade pip
python -m pip install ".[test]"
pytest
\`\`\`

The build uses CMake and pybind11 to compile the native extension.

## First smoke test

\`\`\`python
import jugraph

engine = jugraph.Engine()
engine.initialize()
print(jugraph.__version__, engine.is_initialized)
engine.shutdown()
\`\`\`

## Roadmap

1. Foundation and native/Python bridge
2. 3D mathematics and geometry
3. OpenGL rendering backend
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
