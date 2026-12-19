#pragma once

#include "jugraph/geometry.hpp"
#include "jugraph/math.hpp"
#include "jugraph/window.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>

namespace jugraph {

class Renderer final {
public:
    explicit Renderer(Window& window);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    Renderer(Renderer&&) = delete;
    Renderer& operator=(Renderer&&) = delete;

    void set_viewport(int x, int y, int width, int height);
    void clear(float red, float green, float blue, float alpha = 1.0F);
    std::uint32_t create_shader(const std::string& vertex_source, const std::string& fragment_source);
    void destroy_shader(std::uint32_t shader_id);
    std::uint32_t upload_mesh(const Mesh& mesh);
    void upload_morph_targets(std::uint32_t mesh_id, const std::vector<std::vector<Vec3>>& positions, const std::vector<std::vector<Vec3>>& normals);
    void destroy_mesh(std::uint32_t mesh_id);
    std::uint32_t upload_texture(int width, int height, int channels, const std::vector<std::uint8_t>& pixels, int min_filter = 9987, int mag_filter = 9729, int wrap_s = 10497, int wrap_t = 10497);
    void bind_texture(std::uint32_t texture_id, unsigned int unit = 0);
    void destroy_texture(std::uint32_t texture_id);
    void draw(std::uint32_t mesh_id, std::uint32_t shader_id);
    void set_uniform_mat4(std::uint32_t shader_id, const std::string& name, const Mat4& value);
    void set_uniform_vec3(std::uint32_t shader_id, const std::string& name, const Vec3& value);
    void set_uniform_vec4(std::uint32_t shader_id, const std::string& name, const Vec4& value);
    void set_uniform_float(std::uint32_t shader_id, const std::string& name, float value);
    void set_uniform_int(std::uint32_t shader_id, const std::string& name, int value);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace jugraph
