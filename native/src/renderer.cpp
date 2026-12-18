#include "jugraph/renderer.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <cstddef>
#include <cmath>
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
constexpr GLenum GL_TEXTURE_2D = 0x0DE1;
constexpr GLenum GL_TEXTURE0 = 0x84C0;
constexpr GLenum GL_TEXTURE_MIN_FILTER = 0x2801;
constexpr GLenum GL_TEXTURE_MAG_FILTER = 0x2800;
constexpr GLenum GL_TEXTURE_WRAP_S = 0x2802;
constexpr GLenum GL_TEXTURE_WRAP_T = 0x2803;
constexpr GLenum GL_NEAREST = 0x2600;
constexpr GLenum GL_LINEAR = 0x2601;
constexpr GLenum GL_NEAREST_MIPMAP_NEAREST = 0x2700;
constexpr GLenum GL_LINEAR_MIPMAP_NEAREST = 0x2701;
constexpr GLenum GL_NEAREST_MIPMAP_LINEAR = 0x2702;
constexpr GLenum GL_LINEAR_MIPMAP_LINEAR = 0x2703;
constexpr GLenum GL_REPEAT = 0x2901;
constexpr GLenum GL_MIRRORED_REPEAT = 0x8370;
constexpr GLenum GL_CLAMP_TO_EDGE = 0x812F;
constexpr GLenum GL_RED = 0x1903;
constexpr GLenum GL_RG = 0x8227;
constexpr GLenum GL_RGB = 0x1907;
constexpr GLenum GL_RGBA = 0x1908;
constexpr GLenum GL_UNSIGNED_BYTE = 0x1401;
constexpr GLenum GL_UNPACK_ALIGNMENT = 0x0CF5;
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
    X(void, VertexAttribIPointer, (GLuint, GLint, GLenum, GLsizei, const void*)) \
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
    X(void, Uniform1i, (GLint, GLint)) \
    X(void, Enable, (GLenum)) \
    X(void, DepthFunc, (GLenum)) \
    X(void, ClearDepth, (double)) \
    X(void, DrawElements, (GLenum, GLsizei, GLenum, const void*)) \
    X(void, Viewport, (GLint, GLint, GLsizei, GLsizei)) \
    X(void, ClearColor, (GLfloat, GLfloat, GLfloat, GLfloat)) \
    X(void, Clear, (GLbitfield)) \
    X(void, GenTextures, (GLsizei, GLuint*)) \
    X(void, DeleteTextures, (GLsizei, const GLuint*)) \
    X(void, BindTexture, (GLenum, GLuint)) \
    X(void, ActiveTexture, (GLenum)) \
    X(void, TexParameteri, (GLenum, GLenum, GLint)) \
    X(void, TexImage2D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*)) \
    X(void, PixelStorei, (GLenum, GLint)) \
    X(void, GenerateMipmap, (GLenum))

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
        std::vector<GLuint> morph_buffers;
        GLsizei index_count = 0;
        std::size_t vertex_count = 0;
    };

    Window& window;
    GLApi gl;
    std::unordered_map<std::uint32_t, GLuint> shaders;
    std::unordered_map<std::uint32_t, GpuMesh> meshes;
    std::unordered_map<std::uint32_t, GLuint> textures;
    std::uint32_t next_shader_id = 1;
    std::uint32_t next_mesh_id = 1;
    std::uint32_t next_texture_id = 1;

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
                if (!mesh.morph_buffers.empty()) impl_->gl.DeleteBuffers(static_cast<GLsizei>(mesh.morph_buffers.size()), mesh.morph_buffers.data());
                impl_->gl.DeleteBuffers(1, &mesh.index_buffer);
                impl_->gl.DeleteBuffers(1, &mesh.vertex_buffer);
                impl_->gl.DeleteVertexArrays(1, &mesh.vao);
            }
            for (const auto& item : impl_->shaders) impl_->gl.DeleteProgram(item.second);
            for (const auto& item : impl_->textures) impl_->gl.DeleteTextures(1, &item.second);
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
    gpu.vertex_count = mesh.vertices().size();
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
    impl_->gl.EnableVertexAttribArray(3);
    impl_->gl.VertexAttribIPointer(3, 4, GL_UNSIGNED_INT, static_cast<GLsizei>(sizeof(Vertex)),
        reinterpret_cast<const void*>(offsetof(Vertex, joints)));
    impl_->gl.EnableVertexAttribArray(4);
    impl_->gl.VertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, static_cast<GLsizei>(sizeof(Vertex)),
        reinterpret_cast<const void*>(offsetof(Vertex, weights)));
    impl_->gl.BindVertexArray(0);
    const auto id = impl_->next_mesh_id++;
    impl_->meshes.emplace(id, gpu);
    return id;
}

void Renderer::upload_morph_targets(std::uint32_t mesh_id, const std::vector<std::vector<Vec3>>& positions, const std::vector<std::vector<Vec3>>& normals) {
    constexpr std::size_t max_targets = 4;
    const auto found = impl_->meshes.find(mesh_id);
    if (found == impl_->meshes.end()) throw std::out_of_range("Unknown JUGRAPH mesh id");
    if (positions.empty() || positions.size() > max_targets || normals.size() != positions.size())
        throw std::invalid_argument("GPU morphing requires one to four matching position/normal target arrays");
    if (!found->second.morph_buffers.empty()) throw std::runtime_error("Morph targets are already uploaded for this mesh");
    impl_->window.make_context_current();
    std::vector<GLuint> buffers(positions.size() * 2, 0);
    impl_->gl.GenBuffers(static_cast<GLsizei>(buffers.size()), buffers.data());
    try {
        for (std::size_t target = 0; target < positions.size(); ++target) {
            if (positions[target].size() != found->second.vertex_count)
                throw std::invalid_argument("Morph target vertex count must match the uploaded mesh");
            if (!normals[target].empty() && normals[target].size() != positions[target].size())
                throw std::invalid_argument("Morph normal target vertex count must match positions");
            for (const auto& v : positions[target]) if (!std::isfinite(v.x)||!std::isfinite(v.y)||!std::isfinite(v.z)) throw std::invalid_argument("Morph position values must be finite");
            for (const auto& v : normals[target]) if (!std::isfinite(v.x)||!std::isfinite(v.y)||!std::isfinite(v.z)) throw std::invalid_argument("Morph normal values must be finite");
            if (!buffers[target*2] || !buffers[target*2+1]) throw std::runtime_error("OpenGL failed to allocate morph buffers");
            std::vector<Vec3> zero_normals;
            const std::vector<Vec3>* normal_data=&normals[target];
            if(normal_data->empty()){zero_normals.resize(positions[target].size());normal_data=&zero_normals;}
            impl_->gl.BindVertexArray(found->second.vao);
            impl_->gl.BindBuffer(GL_ARRAY_BUFFER,buffers[target*2]);
            impl_->gl.BufferData(GL_ARRAY_BUFFER,static_cast<GLsizeiptr>(positions[target].size()*sizeof(Vec3)),positions[target].data(),GL_STATIC_DRAW);
            const GLuint p=static_cast<GLuint>(5+target*2);
            impl_->gl.EnableVertexAttribArray(p);impl_->gl.VertexAttribPointer(p,3,GL_FLOAT,GL_FALSE,sizeof(Vec3),nullptr);
            impl_->gl.BindBuffer(GL_ARRAY_BUFFER,buffers[target*2+1]);
            impl_->gl.BufferData(GL_ARRAY_BUFFER,static_cast<GLsizeiptr>(normal_data->size()*sizeof(Vec3)),normal_data->data(),GL_STATIC_DRAW);
            const GLuint n=static_cast<GLuint>(6+target*2);
            impl_->gl.EnableVertexAttribArray(n);impl_->gl.VertexAttribPointer(n,3,GL_FLOAT,GL_FALSE,sizeof(Vec3),nullptr);
        }
        impl_->gl.BindVertexArray(0);
        found->second.morph_buffers=std::move(buffers);
    } catch (...) {
        impl_->gl.BindVertexArray(0);
        impl_->gl.DeleteBuffers(static_cast<GLsizei>(buffers.size()),buffers.data());
        throw;
    }
}

void Renderer::destroy_mesh(std::uint32_t mesh_id) {
    const auto found = impl_->meshes.find(mesh_id);
    if (found == impl_->meshes.end()) throw std::out_of_range("Unknown JUGRAPH mesh id");
    impl_->window.make_context_current();
    if (!found->second.morph_buffers.empty()) impl_->gl.DeleteBuffers(static_cast<GLsizei>(found->second.morph_buffers.size()), found->second.morph_buffers.data());
    impl_->gl.DeleteBuffers(1, &found->second.index_buffer);
    impl_->gl.DeleteBuffers(1, &found->second.vertex_buffer);
    impl_->gl.DeleteVertexArrays(1, &found->second.vao);
    impl_->meshes.erase(found);
}

std::uint32_t Renderer::upload_texture(int width, int height, int channels, const std::vector<std::uint8_t>& pixels, int min_filter, int mag_filter, int wrap_s, int wrap_t) {
    if (width <= 0 || height <= 0) throw std::invalid_argument("Texture dimensions must be positive");
    if (channels < 1 || channels > 4) throw std::invalid_argument("Texture channels must be between 1 and 4");
    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    const auto ch = static_cast<std::size_t>(channels);
    if (w > std::numeric_limits<std::size_t>::max() / h ||
        w * h > std::numeric_limits<std::size_t>::max() / ch || pixels.size() != w * h * ch)
        throw std::invalid_argument("Texture pixel data size does not match dimensions and channels");
    const auto map_filter = [](int value, bool minification) -> GLenum {
        switch (value) {
            case 9728: return GL_NEAREST;
            case 9729: return GL_LINEAR;
            case 9984: if (minification) return GL_NEAREST_MIPMAP_NEAREST; break;
            case 9985: if (minification) return GL_LINEAR_MIPMAP_NEAREST; break;
            case 9986: if (minification) return GL_NEAREST_MIPMAP_LINEAR; break;
            case 9987: if (minification) return GL_LINEAR_MIPMAP_LINEAR; break;
        }
        throw std::invalid_argument("Unsupported texture filter value");
    };
    const auto map_wrap = [](int value) -> GLenum {
        switch (value) {
            case 33071: return GL_CLAMP_TO_EDGE;
            case 33648: return GL_MIRRORED_REPEAT;
            case 10497: return GL_REPEAT;
        }
        throw std::invalid_argument("Unsupported texture wrap value");
    };
    const GLenum gl_min_filter = map_filter(min_filter, true);
    const GLenum gl_mag_filter = map_filter(mag_filter, false);
    const GLenum gl_wrap_s = map_wrap(wrap_s);
    const GLenum gl_wrap_t = map_wrap(wrap_t);
    impl_->window.make_context_current();
    GLuint texture = 0;
    impl_->gl.GenTextures(1, &texture);
    if (texture == 0) throw std::runtime_error("OpenGL failed to allocate texture");
    const GLenum formats[] = {0, GL_RED, GL_RG, GL_RGB, GL_RGBA};
    impl_->gl.BindTexture(GL_TEXTURE_2D, texture);
    impl_->gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, static_cast<GLint>(gl_min_filter));
    impl_->gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, static_cast<GLint>(gl_mag_filter));
    impl_->gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, static_cast<GLint>(gl_wrap_s));
    impl_->gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, static_cast<GLint>(gl_wrap_t));
    impl_->gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
    impl_->gl.TexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(formats[channels]),
        width, height, 0, formats[channels], GL_UNSIGNED_BYTE, pixels.data());
    impl_->gl.PixelStorei(GL_UNPACK_ALIGNMENT, 4);
    if (min_filter >= 9984 && min_filter <= 9987) impl_->gl.GenerateMipmap(GL_TEXTURE_2D);
    impl_->gl.BindTexture(GL_TEXTURE_2D, 0);
    const auto id = impl_->next_texture_id++;
    impl_->textures.emplace(id, texture);
    return id;
}

void Renderer::bind_texture(std::uint32_t texture_id, unsigned int unit) {
    const auto found = impl_->textures.find(texture_id);
    if (found == impl_->textures.end()) throw std::out_of_range("Unknown JUGRAPH texture id");
    if (unit > 31) throw std::invalid_argument("Texture unit must be between 0 and 31");
    impl_->window.make_context_current();
    impl_->gl.ActiveTexture(GL_TEXTURE0 + unit);
    impl_->gl.BindTexture(GL_TEXTURE_2D, found->second);
}

void Renderer::destroy_texture(std::uint32_t texture_id) {
    const auto found = impl_->textures.find(texture_id);
    if (found == impl_->textures.end()) throw std::out_of_range("Unknown JUGRAPH texture id");
    impl_->window.make_context_current();
    impl_->gl.DeleteTextures(1, &found->second);
    impl_->textures.erase(found);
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

void Renderer::set_uniform_int(std::uint32_t shader_id, const std::string& name, int value) {
    const auto found = impl_->shaders.find(shader_id);
    if (found == impl_->shaders.end()) throw std::out_of_range("Unknown JUGRAPH shader id");
    if (name.empty()) throw std::invalid_argument("Uniform name cannot be empty");
    impl_->window.make_context_current();
    impl_->gl.UseProgram(found->second);
    const GLint location = impl_->gl.GetUniformLocation(found->second, name.c_str());
    if (location >= 0) impl_->gl.Uniform1i(location, value);
}

}  // namespace jugraph
