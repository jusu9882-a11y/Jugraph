#pragma once

#include "jugraph/math.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace jugraph {

struct AABB {
    Vec3 minimum;
    Vec3 maximum;
    AABB() = default;
    AABB(const Vec3& min_value, const Vec3& max_value);
    Vec3 center() const noexcept;
    Vec3 size() const noexcept;
    bool contains(const Vec3& point) const noexcept;
};

struct Triangle {
    Vec3 a, b, c;
    Triangle() = default;
    Triangle(const Vec3& a_value, const Vec3& b_value, const Vec3& c_value) : a(a_value), b(b_value), c(c_value) {}
    Vec3 normal() const;
    float area() const noexcept;
    Vec3 centroid() const noexcept;
};

struct Vertex {
    Vec3 position;
    Vec3 normal;
    Vec2 uv;
    std::array<std::uint32_t, 4> joints{};
    Vec4 weights;
    Vertex() = default;
    explicit Vertex(const Vec3& position_value) : position(position_value) {}
    Vertex(const Vec3& position_value, const Vec3& normal_value, const Vec2& uv_value)
        : position(position_value), normal(normal_value), uv(uv_value) {}
};

class Mesh {
public:
    Mesh() = default;
    Mesh(std::vector<Vertex> vertices, std::vector<std::uint32_t> indices);
    const std::vector<Vertex>& vertices() const noexcept;
    const std::vector<std::uint32_t>& indices() const noexcept;
    std::size_t vertex_count() const noexcept;
    std::size_t triangle_count() const noexcept;
    bool empty() const noexcept;
    void recalculate_normals();
    AABB bounds() const;
    static Mesh cube(float size = 1.0F);
private:
    std::vector<Vertex> vertices_;
    std::vector<std::uint32_t> indices_;
    void validate() const;
};

} // namespace jugraph
