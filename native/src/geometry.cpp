#include "jugraph/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace jugraph {

AABB::AABB(const Vec3& min_value, const Vec3& max_value)
    : minimum(min_value), maximum(max_value) {
    if (minimum.x > maximum.x || minimum.y > maximum.y || minimum.z > maximum.z)
        throw std::invalid_argument("AABB minimum must not exceed maximum");
}
Vec3 AABB::center() const noexcept { return (minimum + maximum) * 0.5F; }
Vec3 AABB::size() const noexcept { return maximum - minimum; }
bool AABB::contains(const Vec3& p) const noexcept {
    return p.x >= minimum.x && p.x <= maximum.x &&
           p.y >= minimum.y && p.y <= maximum.y &&
           p.z >= minimum.z && p.z <= maximum.z;
}

Vec3 Triangle::normal() const { return (b - a).cross(c - a).normalized(); }
float Triangle::area() const noexcept { return (b - a).cross(c - a).length() * 0.5F; }
Vec3 Triangle::centroid() const noexcept { return (a + b + c) / 3.0F; }

Mesh::Mesh(std::vector<Vertex> vertices, std::vector<std::uint32_t> indices)
    : vertices_(std::move(vertices)), indices_(std::move(indices)) { validate(); }
const std::vector<Vertex>& Mesh::vertices() const noexcept { return vertices_; }
const std::vector<std::uint32_t>& Mesh::indices() const noexcept { return indices_; }
std::size_t Mesh::vertex_count() const noexcept { return vertices_.size(); }
std::size_t Mesh::triangle_count() const noexcept { return indices_.size() / 3; }
bool Mesh::empty() const noexcept { return vertices_.empty(); }

void Mesh::validate() const {
    if (indices_.size() % 3 != 0)
        throw std::invalid_argument("Mesh index count must be divisible by three");
    for (const auto index : indices_)
        if (index >= vertices_.size())
            throw std::out_of_range("Mesh index references a missing vertex");
}
void Mesh::recalculate_normals() {
    for (auto& vertex : vertices_) vertex.normal = Vec3{};
    for (std::size_t i = 0; i < indices_.size(); i += 3) {
        const auto a = indices_[i], b = indices_[i + 1], c = indices_[i + 2];
        const Vec3 face = (vertices_[b].position - vertices_[a].position)
                              .cross(vertices_[c].position - vertices_[a].position);
        vertices_[a].normal = vertices_[a].normal + face;
        vertices_[b].normal = vertices_[b].normal + face;
        vertices_[c].normal = vertices_[c].normal + face;
    }
    for (auto& vertex : vertices_)
        if (vertex.normal.length_squared() > 1.0e-12F)
            vertex.normal = vertex.normal.normalized();
}
AABB Mesh::bounds() const {
    if (vertices_.empty()) throw std::logic_error("Cannot calculate bounds of an empty mesh");
    Vec3 lo = vertices_.front().position, hi = lo;
    for (const auto& vertex : vertices_) {
        const auto& p = vertex.position;
        lo = {std::min(lo.x,p.x), std::min(lo.y,p.y), std::min(lo.z,p.z)};
        hi = {std::max(hi.x,p.x), std::max(hi.y,p.y), std::max(hi.z,p.z)};
    }
    return {lo, hi};
}
Mesh Mesh::cube(float size) {
    if (!(size > 0.0F) || !std::isfinite(size))
        throw std::invalid_argument("Cube size must be finite and positive");
    const float h = size * 0.5F;
    std::vector<Vertex> v;
    const Vec3 p[8] = {
        {-h,-h,-h},{h,-h,-h},{h,h,-h},{-h,h,-h},
        {-h,-h,h},{h,-h,h},{h,h,h},{-h,h,h}
    };
    const std::uint32_t faces[36] = {
        0,2,1,0,3,2, 4,5,6,4,6,7,
        0,1,5,0,5,4, 3,7,6,3,6,2,
        0,4,7,0,7,3, 1,2,6,1,6,5
    };
    // Duplicate corners per face so each cube face can have a hard normal.
    const std::uint32_t face_corners[6][4] = {
        {0,1,2,3},{4,5,6,7},{0,1,5,4},{3,7,6,2},{0,4,7,3},{1,2,6,5}
    };
    std::vector<std::uint32_t> indices;
    for (const auto& face : face_corners) {
        const auto base = static_cast<std::uint32_t>(v.size());
        for (int i=0;i<4;++i) v.emplace_back(p[face[i]], Vec3{}, Vec2{});
        indices.insert(indices.end(), {base,base+1,base+2,base,base+2,base+3});
    }
    (void)faces;
    Mesh mesh{std::move(v), std::move(indices)};
    mesh.recalculate_normals();
    return mesh;
}

} // namespace jugraph
