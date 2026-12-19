# JUGRAPH

**A native 3D graphics library for Python — JUSU TECH TEAM.**

JUGRAPH is a Python-first 3D graphics library backed by a native C++ core. The initial graphics backend uses GLFW for desktop windows and OpenGL 3.3 core contexts. The backend is designed to be replaceable as the library grows.

## Project status

JUGRAPH has completed its initial foundation, 3D math, and geometry work. The OpenGL renderer, scene graph, camera, material/light data, and transform keyframe animation APIs are implemented. The asset pipeline supports Wavefront OBJ import/export and an initial glTF 2.0 importer for meshes, scene hierarchies, transforms, PBR material factors, image payloads, samplers, and texture references. The renderer foundation creates desktop windows with OpenGL 3.3 contexts on Windows and Linux. It exposes viewport/clear operations, depth testing, GLSL shader compilation/linking, indexed GPU mesh upload, draw calls, and matrix/scalar/vector uniforms. A scene graph, hierarchical transforms, perspective cameras, per-node materials, directional lights, ambient lights, and scene-to-renderer draw traversal are implemented. Material roughness and metallic values are exposed for the later physically based rendering pipeline; the initial lighting shader uses base colour and diffuse/ambient light.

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

## First renderer operations

After creating a window, construct a renderer while that window's OpenGL context is current:

```python
import jugraph

window = jugraph.Window(1280, 720, "JUGRAPH")
renderer = jugraph.Renderer(window)
mesh_id = renderer.upload_mesh(jugraph.Mesh.cube())
vertex_source = """#version 330 core
layout (location = 0) in vec3 position;
uniform mat4 u_mvp;
void main() {
    gl_Position = u_mvp * vec4(position, 1.0);
}
"""
fragment_source = """#version 330 core
out vec4 color;
void main() {
    color = vec4(0.25, 0.65, 0.95, 1.0);
}
"""
shader_id = renderer.create_shader(vertex_source, fragment_source)
try:
    while not window.should_close:
        window.poll_events()
        renderer.set_viewport(0, 0, *window.framebuffer_size)
        renderer.clear(0.08, 0.10, 0.14)
        projection = jugraph.Mat4.perspective(1.0, 1280.0 / 720.0, 0.1, 100.0)
        view = jugraph.Mat4.translation(0.0, 0.0, -3.0)
        renderer.set_uniform_mat4(shader_id, "u_mvp", projection * view)
        renderer.draw(mesh_id, shader_id)
        window.swap_buffers()
finally:
    renderer.destroy_mesh(mesh_id)
    renderer.destroy_shader(shader_id)
```

The vertex shader must consume vertex attributes at locations 0 (position), 1 (normal), and 2 (UV). Meshes are uploaded as indexed triangle lists. Resource IDs belong to the renderer that created them.

## Scene graph and camera

The Python scene layer currently provides `Transform`, `SceneNode`, and `Camera`:

```python
import jugraph

# Assumes window, renderer, and shader_id were created as in the renderer example.
root = jugraph.SceneNode("root")
model = jugraph.SceneNode(
    "cube",
    jugraph.Transform(position=jugraph.Vec3(1.0, 0.0, 0.0)),
)
root.add_child(model)

camera = jugraph.Camera(
    position=jugraph.Vec3(0.0, 0.0, 3.0),
    target=jugraph.Vec3(),
    aspect=16.0 / 9.0,
)
drawn = jugraph.draw_scene(renderer, root, camera, shader_id)  # returns 1
```

Transforms compose as translation × Z rotation × Y rotation × X rotation × scale. Set `node.mesh_id` to a mesh handle returned by `Renderer.upload_mesh()`, then call `draw_scene(renderer, root, camera, shader_id)` each frame. The traversal updates the `u_mvp` matrix and draws each assigned mesh without re-uploading it. Scene nodes support reparenting and reject cycles. Camera view matrices use a right-handed look-at convention; projection matrices use a perspective frustum.

## Materials, lighting, and transformed normals

The scene layer exposes `Material`, `DirectionalLight`, and `AmbientLight`.
When using materials or lights, the linked GLSL program must declare the
matching uniforms documented by `draw_scene`. For correct lighting when
objects rotate or use non-uniform scale, request the world model matrix:

```python
jugraph.draw_scene(
    renderer,
    root,
    camera,
    shader_id,
    directional_light=jugraph.DirectionalLight(),
    ambient_light=jugraph.AmbientLight(),
    model_uniform_name="u_model",
)
```

A vertex shader can transform normals with the inverse-transpose model matrix:

```glsl
#version 330 core
layout (location = 0) in vec3 position;
layout (location = 1) in vec3 normal;
uniform mat4 u_mvp;
uniform mat4 u_model;
out vec3 world_normal;
void main() {
    gl_Position = u_mvp * vec4(position, 1.0);
    world_normal = normalize(mat3(transpose(inverse(u_model))) * normal);
}
```

This provides the correct normal direction under non-uniform scaling. The
fragment shader remains responsible for its lighting equation; JUGRAPH currently
provides the uniform data and rendering calls, not a built-in PBR shader.

## Wavefront OBJ asset import and export

JUGRAPH can load and save triangulated meshes in Wavefront OBJ format:

```python
import jugraph

mesh = jugraph.load_obj("assets/model.obj")
print(mesh.vertex_count, mesh.triangle_count, mesh.bounds)
jugraph.save_obj(mesh, "build/model-copy.obj")
```

The importer supports vertex positions, UVs, normals, concave simple planar polygon triangulation (ear clipping), and positive/negative face indices. It splits vertices where OBJ position/UV/normal combinations differ, preserves supplied normals, and generates normals only where absent. Self-intersecting and degenerate polygons are rejected. The exporter writes positions, UVs, normals, and triangle faces. OBJ material libraries (MTL), textures, skeletal animation, and other formats are not yet imported.


## glTF 2.0 mesh import

The glTF 2.0 importer supports JSON `.gltf` and binary
`.glb` files. It reads external and base64-embedded buffers, buffer views,
interleaved attributes, and triangle primitives with POSITION, NORMAL,
TEXCOORD_0, and optional indices:

```python
import jugraph

meshes = jugraph.load_gltf("assets/model.glb")
for mesh in meshes:
    print(mesh.vertex_count, mesh.triangle_count)
```

Each glTF mesh primitive is returned as a separate `jugraph.Mesh` in a list.
Missing normals are generated. This mesh-only API does not construct the scene
hierarchy or attach materials; use `load_gltf_scene` for those capabilities.
Sparse accessors, more than four vertex influences, morph targets, and non-triangle primitive modes are not supported yet. The importer
reads `JOINTS_0` and `WEIGHTS_0` (four influences), normalizes positive weights,
and stores them in native vertex buffers. Scene-level skin skeleton metadata, joint references, and inverse-bind matrices are imported by `load_gltf_scene`. The built-in glTF vertex shader performs GPU skin deformation with up to 64 joints and four vertex influences. Remote buffer URIs are not
loaded.

### Scene hierarchy and transforms

Use `load_gltf_scene` to load the selected glTF scene as a JUGRAPH scene graph.
Each node's `meshes` list contains the decoded primitive meshes assigned to
that glTF node:

```python
import jugraph

scene = jugraph.load_gltf_scene("assets/model.glb")
root = scene.root
for node in root.children:
    print(node.name, len(node.meshes), node.world_matrix())
```

The importer supports glTF node hierarchies, translation, quaternion rotation,
scale, and decomposable affine node matrices. Matrix transforms containing
shear are rejected because the current Transform model is TRS-based. A node's
primitive meshes are exposed as CPU Mesh objects; upload them with
`renderer.upload_mesh` before rendering. The scene importer also reads glTF metallic-roughness material factors
(base color, metallic, and roughness) and associates materials with each
primitive in node.materials. Upload all node primitives with
`jugraph.upload_gltf_scene(renderer, scene)`; it returns the GPU handles and
assigns them to each node for multi-primitive rendering through
`jugraph.draw_scene`. Image payloads (external, data URI, or bufferView), sampler settings, and
base-color/metallic-roughness/normal/occlusion/emissive texture references are
also exposed as GLTFImage, GLTFTexture, and GLTFTextureInfo metadata. The
current OpenGL renderer does not yet create GPU texture objects or sample them
in shaders. Skin joint hierarchies, inverse-bind matrices, four-influence `JOINTS_0` / `WEIGHTS_0` vertex data, and native vertex attribute upload are implemented. The built-in glTF vertex shader now applies weighted joint matrices (up to 64 joints) on the GPU; `draw_scene` computes each palette as inverse(mesh world) × joint world × inverse-bind matrix. More than four influences and skins exceeding 64 joints remain unsupported.

## CPU morph-target deformation

JUGRAPH provides a CPU reference implementation for weighted relative morph
deltas. This is useful for validating blend-shape data and preparing deformed
meshes before upload:

```python
target = jugraph.MorphTarget(
    positions=[jugraph.Vec3(0, 0, 0.25)] * mesh.vertex_count,
)
deformed = jugraph.deform_mesh(mesh, [target], [0.75])
```

Targets contain one position delta per base vertex and may also contain one
normal delta per vertex. Multiple targets accumulate additively. The operation
returns a new mesh and preserves UVs and skin influence attributes; the source
mesh is unchanged. This is currently a CPU deformation API. glTF morph-target POSITION/NORMAL
accessors are imported by `load_gltf_morph_targets`. `load_gltf_scene` also
imports each glTF mesh's default morph weights onto its scene nodes (using
zero weights when omitted). A node's optional `weights` array overrides those
mesh defaults, and separate nodes sharing one mesh retain independent weight
arrays. glTF LINEAR `weights` animation channels are imported and applied to
node morph weights by the existing Animator. STEP/CUBICSPLINE weight channels
and GPU morph buffers are not yet supported.

## Keyframe animation

The initial animation layer supports transform keyframes on scene nodes,
linear position/scale interpolation, shortest-path Euler rotation interpolation,
looping playback, pause, stop, and seeking:

```python
import jugraph

node = jugraph.SceneNode("moving-cube")
track = jugraph.AnimationTrack(node, [
    jugraph.Keyframe(0.0, position=jugraph.Vec3(0, 0, 0)),
    jugraph.Keyframe(2.0, position=jugraph.Vec3(5, 0, 0)),
])
clip = jugraph.AnimationClip([track])
animator = jugraph.Animator(clip, loop=True)
animator.play()

# Call once per frame with elapsed seconds.
animator.update(delta_seconds)
```

A track targets one scene node. Each keyframe may provide position, rotation
(radians), scale, or any combination. Transform tracks can target glTF joint
nodes, which updates the GPU skin palette on the next draw.

### Animation blending and cross-fades

Use `AnimationMixer` to blend multiple clips that target the same scene nodes.
Weights are non-negative; weights below one blend the remaining influence from
the node's captured rest pose, while totals above one are normalized. Rotation
channels blend along the shortest angular path from the rest pose. Morph-weight
channels blend component-by-component using the same layer weights and rest-pose
contribution, including during cross-fades. A layer can be faded in or out with
`fade_to`:

```python
mixer = jugraph.AnimationMixer()
walk = mixer.add_layer(walk_clip, weight=1.0, loop=True)
run = mixer.add_layer(run_clip, weight=0.0, loop=True)

# Begin a one-second cross-fade from walking to running.
walk.fade_to(0.0, 1.0)
run.fade_to(1.0, 1.0)

# Update once per frame; this advances layers, fades weights, and applies pose.
mixer.update(delta_seconds)
```

Layers support play, pause, seek, stop, and direct weight changes. The mixer
captures each node's rest transform and morph weights when its first layer is
added. Animation events, STEP/CUBICSPLINE interpolation, and quaternion-native
rotation interpolation remain future work.

## glTF animation import

Linear glTF translation, scale, and rotation channels can be imported into the
scene node hierarchy and played with the existing Animator:

```python
scene = jugraph.load_gltf_scene("assets/character.gltf")
clips = jugraph.load_gltf_animations("assets/character.gltf", scene)
animator = jugraph.Animator(clips[0], loop=True)
animator.play()
animator.update(delta_seconds)
```

The importer currently handles LINEAR channels and converts glTF rotation
quaternions to the runtime's Euler representation. Channels targeting skin
joint nodes animate those joints directly; `draw_scene` then recalculates their
mesh-space joint matrices for GPU deformation each frame. STEP and CUBICSPLINE
channels are rejected explicitly rather than silently misinterpreted.

## Roadmap

1. Foundation and native/Python bridge — complete
2. 3D mathematics and geometry — complete
3. OpenGL renderer foundations — shader, GPU mesh, depth, matrix uniform, and draw APIs implemented; validation in progress
4. Scene and camera systems — hierarchy, transforms, camera, and renderer traversal implemented
5. Materials and lighting
6. Animation
7. Asset import/export — OBJ, glTF scene/material/texture import, GPU texture upload, LINEAR transform animation import, skin skeleton metadata, four-influence vertex weights, and native skin vertex attributes implemented; GPU deformation and morph targets remain open
8. Physics and interaction
9. Advanced rendering
10. Extended ecosystem
11. Cross-platform expansion
12. 1.0 release

## Licensing

JUGRAPH is proprietary software. All rights are reserved by JUSU TECH TEAM. No license to use, copy, modify, or distribute this software is granted by publication of this repository. Third-party dependencies remain subject to their own licenses.


### GPU textures

The OpenGL renderer can upload uncompressed 8-bit texture pixels with one, two,
three, or four channels. Pixel data is supplied as a flat sequence in row-major
order. Textures use linear filtering and clamp-to-edge wrapping.

```python
# RGBA pixels for a 2 × 2 texture
pixels = [
    255, 0, 0, 255,   0, 255, 0, 255,
    0, 0, 255, 255,   255, 255, 255, 255,
]
texture_id = renderer.upload_texture(2, 2, 4, pixels)
renderer.bind_texture(texture_id, unit=0)
# In GLSL: uniform sampler2D u_texture;
renderer.destroy_texture(texture_id)
```

Texture objects are explicitly managed by the renderer and are released when
destroyed or when the renderer is destroyed. `upload_gltf_scene(renderer, scene)`
decodes embedded or external glTF images with Pillow, uploads them as RGBA
textures, applies glTF min/mag filters and wrap modes, generates mipmaps when
requested, and associates GPU handles with material texture slots. `draw_scene()`
binds base-color, metallic-roughness, normal, occlusion, and emissive maps to
texture units 0–4 and sets sampler and presence uniforms.

JUGRAPH includes a starter metallic-roughness shader:

```python
shader = jugraph.create_gltf_shader(renderer)
jugraph.draw_scene(
    renderer, scene.root, camera, shader,
    model_uniform_name="u_model",
)
```

The built-in shader samples all five glTF texture slots and uses a GGX
metallic-roughness lighting model with directional and ambient illumination.
It is a foundation, not yet a complete reference implementation of the glTF
physically based rendering specification. Only `TEXCOORD_0` is supported;
alpha blending modes, KHR texture transforms, and compressed GPU texture formats
are not implemented.


### Combined GPU morphing and skeletal skinning

The built-in glTF vertex shader applies up to four weighted POSITION/NORMAL morph-target deltas before applying the vertex's four weighted joint matrices. A skinned character primitive can therefore use blend shapes and skeletal animation in the same draw call. `draw_scene` uploads the node's morph weights and skin joint palette independently. This path supports up to four morph targets per primitive and 64 joints per skin; TANGENT morph deltas and additional vertex influence sets remain unsupported.


### glTF PBR material compliance update

The built-in metallic-roughness shader uses the piecewise sRGB transfer functions
for base-colour/emissive texture decoding and output encoding. Imported material
state includes `alphaMode` (`OPAQUE`, `MASK`, or `BLEND`), `alphaCutoff`,
`doubleSided`, normal-texture `scale`, and occlusion-texture `strength`.
The shader forces opaque alpha, discards masked fragments below the cutoff,
flips normals for back-facing fragments on double-sided materials, scales
normal-map XY, and blends occlusion strength against full visibility.

For `BLEND` materials the shader outputs the computed base alpha, but the
application must enable the appropriate OpenGL blending state and sort transparent
draws; JUGRAPH's current renderer does not yet manage transparent sorting or
blend/depth-write state automatically. Double-sided materials require face
culling to be disabled by the application if its OpenGL state enables culling.
This is a material-compliance improvement, not a claim of full Khronos glTF
conformance; image-based lighting, punctual-light extensions, texture transforms,
and compressed texture formats remain future work.
