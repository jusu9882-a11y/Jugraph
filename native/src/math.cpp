#include "jugraph/math.hpp"

#include <cmath>
#include <stdexcept>

namespace jugraph {
namespace {
constexpr float kZeroLengthSquared = 1.0e-12F;
}

float Vec2::length_squared() const noexcept { return x * x + y * y; }
float Vec2::length() const noexcept { return std::sqrt(length_squared()); }
Vec2 Vec2::normalized() const {
    const float magnitude = length();
    if (magnitude * magnitude <= kZeroLengthSquared) {
        throw std::domain_error("Cannot normalize a zero-length Vec2");
    }
    return *this / magnitude;
}
float Vec2::dot(const Vec2& other) const noexcept {
    return x * other.x + y * other.y;
}
Vec2 Vec2::operator+(const Vec2& other) const noexcept {
    return {x + other.x, y + other.y};
}
Vec2 Vec2::operator-(const Vec2& other) const noexcept {
    return {x - other.x, y - other.y};
}
Vec2 Vec2::operator*(float scalar) const noexcept {
    return {x * scalar, y * scalar};
}
Vec2 Vec2::operator/(float scalar) const {
    if (std::abs(scalar) <= 1.0e-12F) {
        throw std::domain_error("Cannot divide Vec2 by zero");
    }
    return {x / scalar, y / scalar};
}
Vec2 Vec2::operator-() const noexcept { return {-x, -y}; }
bool Vec2::operator==(const Vec2& other) const noexcept {
    return x == other.x && y == other.y;
}

float Vec3::length_squared() const noexcept { return x * x + y * y + z * z; }
float Vec3::length() const noexcept { return std::sqrt(length_squared()); }
Vec3 Vec3::normalized() const {
    const float magnitude = length();
    if (magnitude * magnitude <= kZeroLengthSquared) {
        throw std::domain_error("Cannot normalize a zero-length Vec3");
    }
    return *this / magnitude;
}
float Vec3::dot(const Vec3& other) const noexcept {
    return x * other.x + y * other.y + z * other.z;
}
Vec3 Vec3::cross(const Vec3& other) const noexcept {
    return {y * other.z - z * other.y,
            z * other.x - x * other.z,
            x * other.y - y * other.x};
}
Vec3 Vec3::operator+(const Vec3& other) const noexcept {
    return {x + other.x, y + other.y, z + other.z};
}
Vec3 Vec3::operator-(const Vec3& other) const noexcept {
    return {x - other.x, y - other.y, z - other.z};
}
Vec3 Vec3::operator*(float scalar) const noexcept {
    return {x * scalar, y * scalar, z * scalar};
}
Vec3 Vec3::operator/(float scalar) const {
    if (std::abs(scalar) <= 1.0e-12F) {
        throw std::domain_error("Cannot divide Vec3 by zero");
    }
    return {x / scalar, y / scalar, z / scalar};
}
Vec3 Vec3::operator-() const noexcept { return {-x, -y, -z}; }
bool Vec3::operator==(const Vec3& other) const noexcept {
    return x == other.x && y == other.y && z == other.z;
}

Vec2 operator*(float scalar, const Vec2& vector) noexcept {
    return vector * scalar;
}
Vec3 operator*(float scalar, const Vec3& vector) noexcept {
    return vector * scalar;
}

}  // namespace jugraph
