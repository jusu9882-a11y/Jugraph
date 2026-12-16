#pragma once

namespace jugraph {

struct Vec2 {
    float x{0.0F};
    float y{0.0F};

    Vec2() = default;
    Vec2(float x_value, float y_value) : x(x_value), y(y_value) {}

    float length_squared() const noexcept;
    float length() const noexcept;
    Vec2 normalized() const;
    float dot(const Vec2& other) const noexcept;

    Vec2 operator+(const Vec2& other) const noexcept;
    Vec2 operator-(const Vec2& other) const noexcept;
    Vec2 operator*(float scalar) const noexcept;
    Vec2 operator/(float scalar) const;
    Vec2 operator-() const noexcept;
    bool operator==(const Vec2& other) const noexcept;
};

struct Vec3 {
    float x{0.0F};
    float y{0.0F};
    float z{0.0F};

    Vec3() = default;
    Vec3(float x_value, float y_value, float z_value)
        : x(x_value), y(y_value), z(z_value) {}

    float length_squared() const noexcept;
    float length() const noexcept;
    Vec3 normalized() const;
    float dot(const Vec3& other) const noexcept;
    Vec3 cross(const Vec3& other) const noexcept;

    Vec3 operator+(const Vec3& other) const noexcept;
    Vec3 operator-(const Vec3& other) const noexcept;
    Vec3 operator*(float scalar) const noexcept;
    Vec3 operator/(float scalar) const;
    Vec3 operator-() const noexcept;
    bool operator==(const Vec3& other) const noexcept;
};

Vec2 operator*(float scalar, const Vec2& vector) noexcept;
Vec3 operator*(float scalar, const Vec3& vector) noexcept;

}  // namespace jugraph
