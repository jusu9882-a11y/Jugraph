#include "jugraph/renderer.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#define JUGRAPH_GL_CALL __stdcall
#else
#define JUGRAPH_GL_CALL
#endif

namespace jugraph {
namespace {
using GLenum = unsigned int;
using GLuint = unsigned int;
using GLint = int;
using GLsizei = int;
using GLchar = char;
using GLboolean = unsigned char;
using GLbitfield = unsigned int;
using GLfloat = float;
using GLsizeiptr = std::ptrdiff_t;

constexpr GLenum GL_ARRAY_BUFFER = 0x8892;
constexpr GLenum GL_ELEMENT_ARRAY_BUFFER = 0x8893;
constexpr GLenum GL_STATIC_DRAW = 0x88E4;
constexpr GLenum GL_FLOAT = 0x1406;
constexpr GLenum GL_FALSE = 0;
constexpr GLenum GL_TRIANGLES = 0x0004;
constexpr GLenum GL_UNSIGNED_INT = 0x1405;
constexpr GLenum GL_VERTEX_SHADER = 0x8B31;
constexpr GLenum GL_FRAGMENT_SHADER = 0x8B30;
constexpr GLenum GL_COMPILE_STATUS = 0x8B81;
constexpr GLenum GL_LINK_STATUS = 0x8B82;
constexpr GLenum GL_INFO_LOG_LENGTH = 0x8B84;
constexpr GLenum GL_COLOR_BUFFER_BIT = 0x00004000;
constexpr GLenum GL_DEPTH_BUFFER_BIT = 0x00000100;
constexpr GLenum GL_DEPTH_TEST = 0x0B71;
constexpr GLenum GL_LESS = 0x0201;
constexpr GLenum GL_TRUE = 1;

#define GL_FUNCTIONS(X) \
    X(void, GenVertexArrays, (GLsizei, GLuint*)) \
    X(void, BindVertexArray, (GLuint)) \
    X(void, DeleteVertexArrays, (GLsizei, const GLuint*)) \
    X(void, GenBuffers, (GLsizei, GLuint*)) \
    X(void, BindBuffer, (GLenum, GLuint)) \
    X(void, BufferData, (GLenum, GLsizeiptr, const void*, GLenum)) \
    X(void, DeleteBuffers, (GLsizei, const GLuint*)) \
    X(void, EnableVertexAttribArray, (GLuint)) \
    X(void, VertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const void*)) \
    X(GLuint, CreateShader, (GLenum)) \
    X(void, ShaderSource, (GLuint, GLsizei, const GLchar* const*, const GLint*)) \
    X(void, CompileShader, (GLuint)) \
    X(void, GetShaderiv, (GLuint, GLenum, GLint*)) \
    X(void, GetShaderInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
    X(void, DeleteShader, (GLuint)) \
    X(GLuint, CreateProgram, ()) \
    X(void, AttachShader, (GLuint, GLuint)) \
    X(void, LinkProgram, (GLuint)) \
    X(void, GetProgramiv, (GLuint, GLenum, GLint*)) \
    X(void, GetProgramInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
    X(void, DeleteProgram, (GLuint)) \
    X(void, UseProgram, (GLuint)) \
    X(GLint, GetUniformLocation, (GLuint, const GLchar*)) \
    X(void, UniformMatrix4fv, (GLint, GLsizei, GLboolean, const GLfloat*)) \
    X(void, Uniform3f, (GLint, GLfloat, GLfloat, GLfloat)) \
    X(void, Uniform4f, (GLint, GLfloat, GLfloat, GLfloat, GLfloat)) \
    X(void, Uniform1f, (GLint, GLfloat)) \
    X(void, Enable, (GLenum)) \
    X(void, DepthFunc, (GLenum)) \
    X(void, ClearDepth, (double)) \
    X(void, DrawElements, (GLenum, GLsizei, GLenum, const void*)) \
    X(void, Viewport, (GLint, GLint, GLsizei, GLsizei)) \
    X(void, ClearColor, (GLfloat, GLfloat, GLfloat, GLfloat)) \
    X(void, Clear, (GLbitfield))

struct GLApi {
#define DECLARE(return_type, name, args) using name##Fn = return_type (JUGRAPH_GL_CALL*) args; name##Fn name = nullptr;
    GL_FUNCTIONS(DECLARE)
#undef DECLARE

    template <typename T>
    static T load(const char* name) {
        auto address = glfwGetProcAddress(name);
        if (address == nullptr) throw std::runtime_error(std::string("OpenGL function unavailable: ") + name);
        return reinterpret_cast<T>(address);
    }

    void initialize() {
#define LOAD(return_type, name, args) name = load<name##Fn>("gl" #name);
        GL_FUNCTIONS(LOAD)
#undef LOAD
    }
};
#undef GL_FUNCTIONS

GLuint compile_shader(GLApi& gl, GLenum type, const std::string& source) {
    const GLuint shader = gl.CreateShader(type);
    if (shader == 0) throw std::runtime_error("OpenGL could not allocate a shader");
    const char* text = source.c_str();
    gl.ShaderSource(shader, 1, &text, nullptr);
    gl.CompileShader(shader);
    GLint success = 0;
    gl.GetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (success == 0) {
        GLint length = 0;
        gl.GetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(length > 1 ? length : 1), '\0');
        GLsizei written = 0;
        gl.GetShaderInfoLog(shader, static_cast<GLsizei>(log.size()), &written, log.data());
        gl.DeleteShader(shader);
        throw std::runtime_error("GLSL shader compilation failed: " + log);
    }
    return shader;
}
}  // namespace

struct Renderer::Impl {
    struct GpuMesh {
        GLuint vao = 0;
        GLuint vertex_buffer = 0;
        GLuint index_buffer = 0;
        GLsizei index_count = 0;
    };

    Window& window;
    GLApi gl;
    std::unordered_map<std::uint32_t, GLuint> shaders;
    std::unordered_map<std::uint32_t, GpuMesh> meshes;
    std::uint32_t next_shader_id = 1;
    std::uint32_t next_mesh_id = 1;

    explicit Impl(Window& owner) : window(owner) {
        if (!window.is_open()) throw std::invalid_argument("Renderer requires an open window");
        window.make_context_current();
        gl.initialize();
        gl.Enable(GL_DEPTH_TEST);
        gl.DepthFunc(GL_LESS);
    }
};

Renderer::Renderer(Window& window) : impl_(std::make_unique<Impl>(window)) {}

Renderer::~Renderer() {
    if (!impl_) return;
    try {
        if (impl_->window.is_open()) {
            impl_->window.make_context_current();
            for (const auto& item : impl_->meshes) {
                const auto& mesh = item.second;
                impl_->gl.DeleteBuffers(1, &mesh.index_buffer);
                impl_->gl.DeleteBuffers(1, &mesh.vertex_buffer);
                impl_->gl.DeleteVertexArrays(1, &mesh.vao);
            }
            for (const auto& item : impl_->shaders) impl_->gl.DeleteProgram(item.second);
        }
    } catch (...) {
        // Destructors must not throw; the owning context may already be unavailable.
    }
}

void Renderer::set_viewport(int x, int y, int width, int height) {
    if (width <= 0 || height <= 0) throw std::invalid_argument("Viewport dimensions must be positive");
    impl_->window.make_context_current();
    impl_->gl.Viewport(x, y, width, height);
}

void Renderer::clear(float red, float green, float blue, float alpha) {
    impl_->window.make_context_current();
    impl_->gl.ClearColor(red, green, blue, alpha);
    impl_->gl.ClearDepth(1.0);
    impl_->gl.Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

std::uint32_t Renderer::create_shader(const std::string& vertex_source, const std::string& fragment_source) {
    if (vertex_source.empty() || fragment_source.empty()) {
        throw std::invalid_argument("Vertex and fragment shader source must not be empty");
    }
    impl_->window.make_context_current();
    const GLuint vertex = compile_shader(impl_->gl, GL_VERTEX_SHADER, vertex_source);
    GLuint fragment = 0;
    GLuint program = 0;
    try {
        fragment = compile_shader(impl_->gl, GL_FRAGMENT_SHADER, fragment_source);
        program = impl_->gl.CreateProgram();
        if (program == 0) throw std::runtime_error("OpenGL could not allocate a shader program");
        impl_->gl.AttachShader(program, vertex);
        impl_->gl.AttachShader(program, fragment);
        impl_->gl.LinkProgram(program);
        GLint success = 0;
        impl_->gl.GetProgramiv(program, GL_LINK_STATUS, &success);
        if (success == 0) {
            GLint length = 0;
            impl_->gl.GetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
            std::string log(static_cast<std::size_t>(length > 1 ? length : 1), '\0');
            GLsizei written = 0;
            impl_->gl.GetProgramInfoLog(program, static_cast<GLsizei>(log.size()), &written, log.data());
            throw std::runtime_error("GLSL program linking failed: " + log);
        }
    } catch (...) {
        if (program != 0) impl_->gl.DeleteProgram(program);
        if (fragment != 0) impl_->gl.DeleteShader(fragment);
        impl_->gl.DeleteShader(vertex);
        throw;
    }
    impl_->gl.DeleteShader(vertex);
    impl_->gl.DeleteShader(fragment);
    const auto id = impl_->next_shader_id++;
    impl_->shaders.emplace(id, program);
    return id;
}

void Renderer::destroy_shader(std::uint32_t shader_id) {
    const auto found = impl_->shaders.find(shader_id);
    if (found == impl_->shaders.end()) throw std::out_of_range("Unknown JUGRAPH shader id");
    impl_->window.make_context_current();
    impl_->gl.DeleteProgram(found->second);
    impl_->shaders.erase(found);
}

std::uint32_t Renderer::upload_mesh(const Mesh& mesh) {
    if (mesh.empty()) throw std::invalid_argument("Cannot upload an empty mesh");
    if (mesh.indices().size() > static_cast<std::size_t>(std::numeric_limits<GLsizei>::max())) {
        throw std::length_error("Mesh has too many indices for OpenGL");
    }
    impl_->window.make_context_current();
    Impl::GpuMesh gpu;
    gpu.index_count = static_cast<GLsizei>(mesh.indices().size());
    impl_->gl.GenVertexArrays(1, &gpu.vao);
    impl_->gl.GenBuffers(1, &gpu.vertex_buffer);
    impl_->gl.GenBuffers(1, &gpu.index_buffer);
    if (gpu.vao == 0 || gpu.vertex_buffer == 0 || gpu.index_buffer == 0) {
        if (gpu.index_buffer) impl_->gl.DeleteBuffers(1, &gpu.index_buffer);
        if (gpu.vertex_buffer) impl_->gl.DeleteBuffers(1, &gpu.vertex_buffer);
        if (gpu.vao) impl_->gl.DeleteVertexArrays(1, &gpu.vao);
        throw std::runtime_error("OpenGL failed to allocate mesh buffers");
    }
    impl_->gl.BindVertexArray(gpu.vao);
    impl_->gl.BindBuffer(GL_ARRAY_BUFFER, gpu.vertex_buffer);
    impl_->gl.BufferData(GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(mesh.vertices().size() * sizeof(Vertex)),
        mesh.vertices().data(), GL_STATIC_DRAW);
    impl_->gl.BindBuffer(GL_ELEMENT_ARRAY_BUFFER, gpu.index_buffer);
    impl_->gl.BufferData(GL_ELEMENT_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(mesh.indices().size() * sizeof(std::uint32_t)),
        mesh.indices().data(), GL_STATIC_DRAW);
    impl_->gl.EnableVertexAttribArray(0);
    impl_->gl.VertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, static_cast<GLsizei>(sizeof(Vertex)),
        reinterpret_cast<const void*>(offsetof(Vertex, position)));
    impl_->gl.EnableVertexAttribArray(1);
    impl_->gl.VertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, static_cast<GLsizei>(sizeof(Vertex)),
        reinterpret_cast<const void*>(offsetof(Vertex, normal)));
    impl_->gl.EnableVertexAttribArray(2);
    impl_->gl.VertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, static_cast<GLsizei>(sizeof(Vertex)),
        reinterpret_cast<const void*>(offsetof(Vertex, uv)));
    impl_->gl.BindVertexArray(0);
    const auto id = impl_->next_mesh_id++;
    impl_->meshes.emplace(id, gpu);
    return id;
}

void Renderer::destroy_mesh(std::uint32_t mesh_id) {
    const auto found = impl_->meshes.find(mesh_id);
    if (found == impl_->meshes.end()) throw std::out_of_range("Unknown JUGRAPH mesh id");
    impl_->window.make_context_current();
    impl_->gl.DeleteBuffers(1, &found->second.index_buffer);
    impl_->gl.DeleteBuffers(1, &found->second.vertex_buffer);
    impl_->gl.DeleteVertexArrays(1, &found->second.vao);
    impl_->meshes.erase(found);
}

void Renderer::draw(std::uint32_t mesh_id, std::uint32_t shader_id) {
    const auto mesh = impl_->meshes.find(mesh_id);
    const auto shader = impl_->shaders.find(shader_id);
    if (mesh == impl_->meshes.end()) throw std::out_of_range("Unknown JUGRAPH mesh id");
    if (shader == impl_->shaders.end()) throw std::out_of_range("Unknown JUGRAPH shader id");
    impl_->window.make_context_current();
    impl_->gl.UseProgram(shader->second);
    impl_->gl.BindVertexArray(mesh->second.vao);
    impl_->gl.DrawElements(GL_TRIANGLES, mesh->second.index_count, GL_UNSIGNED_INT, nullptr);
    impl_->gl.BindVertexArray(0);
}

void Renderer::set_uniform_mat4(std::uint32_t shader_id, const std::string& name, const Mat4& value) {
    if (name.empty()) throw std::invalid_argument("Uniform name must not be empty");
    const auto shader = impl_->shaders.find(shader_id);
    if (shader == impl_->shaders.end()) throw std::out_of_range("Unknown JUGRAPH shader id");
    impl_->window.make_context_current();
    impl_->gl.UseProgram(shader->second);
    const GLint location = impl_->gl.GetUniformLocation(shader->second, name.c_str());
    if (location < 0) throw std::invalid_argument("Shader uniform not found: " + name);
    impl_->gl.UniformMatrix4fv(location, 1, GL_TRUE, value.values().data());
}

void Renderer::set_uniform_vec3(std::uint32_t shader_id, const std::string& name, const Vec3& value) {
    if (name.empty()) throw std::invalid_argument("Uniform name must not be empty");
    const auto shader = impl_->shaders.find(shader_id);
    if (shader == impl_->shaders.end()) throw std::out_of_range("Unknown JUGRAPH shader id");
    impl_->window.make_context_current();
    impl_->gl.UseProgram(shader->second);
    const GLint location = impl_->gl.GetUniformLocation(shader->second, name.c_str());
    if (location < 0) throw std::invalid_argument("Shader uniform not found: " + name);
    impl_->gl.Uniform3f(location, value.x, value.y, value.z);
}

void Renderer::set_uniform_vec4(std::uint32_t shader_id, const std::string& name, const Vec4& value) {
    if (name.empty()) throw std::invalid_argument("Uniform name must not be empty");
    const auto shader = impl_->shaders.find(shader_id);
    if (shader == impl_->shaders.end()) throw std::out_of_range("Unknown JUGRAPH shader id");
    impl_->window.make_context_current();
    impl_->gl.UseProgram(shader->second);
    const GLint location = impl_->gl.GetUniformLocation(shader->second, name.c_str());
    if (location < 0) throw std::invalid_argument("Shader uniform not found: " + name);
    impl_->gl.Uniform4f(location, value.x, value.y, value.z, value.w);
}

void Renderer::set_uniform_float(std::uint32_t shader_id, const std::string& name, float value) {
    if (name.empty()) throw std::invalid_argument("Uniform name must not be empty");
    const auto shader = impl_->shaders.find(shader_id);
    if (shader == impl_->shaders.end()) throw std::out_of_range("Unknown JUGRAPH shader id");
    impl_->window.make_context_current();
    impl_->gl.UseProgram(shader->second);
    const GLint location = impl_->gl.GetUniformLocation(shader->second, name.c_str());
    if (location < 0) throw std::invalid_argument("Shader uniform not found: " + name);
    impl_->gl.Uniform1f(location, value);
}

}  // namespace jugraph
