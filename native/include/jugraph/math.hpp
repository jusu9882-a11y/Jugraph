#pragma once

#include <array>
#include <cstddef>

namespace jugraph {

struct Vec2 {
    float x{0.0F}, y{0.0F};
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
    float x{0.0F}, y{0.0F}, z{0.0F};
    Vec3() = default;
    Vec3(float x_value, float y_value, float z_value) : x(x_value), y(y_value), z(z_value) {}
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

struct Vec4 {
    float x{0.0F}, y{0.0F}, z{0.0F}, w{0.0F};
    Vec4() = default;
    Vec4(float x_value, float y_value, float z_value, float w_value)
        : x(x_value), y(y_value), z(z_value), w(w_value) {}
    float length_squared() const noexcept;
    float length() const noexcept;
    Vec4 normalized() const;
    float dot(const Vec4& other) const noexcept;
    Vec4 operator+(const Vec4& other) const noexcept;
    Vec4 operator-(const Vec4& other) const noexcept;
    Vec4 operator*(float scalar) const noexcept;
    Vec4 operator/(float scalar) const;
    Vec4 operator-() const noexcept;
    bool operator==(const Vec4& other) const noexcept;
};

Vec2 operator*(float scalar, const Vec2& vector) noexcept;
Vec3 operator*(float scalar, const Vec3& vector) noexcept;
Vec4 operator*(float scalar, const Vec4& vector) noexcept;

// Matrices use row-major storage and multiply column vectors: result = M * v.
class Mat3 {
public:
    Mat3();
    explicit Mat3(const std::array<float, 9>& values);
    static Mat3 identity();
    static Mat3 translation(float x, float y);
    static Mat3 scaling(float x, float y);
    static Mat3 rotation(float radians);
    float at(std::size_t row, std::size_t column) const;
    const std::array<float, 9>& values() const noexcept;
    Vec3 transform(const Vec3& vector) const noexcept;
    Mat3 operator*(const Mat3& other) const noexcept;
private:
    std::array<float, 9> values_;
};

class Mat4 {
public:
    Mat4();
    explicit Mat4(const std::array<float, 16>& values);
    static Mat4 identity();
    static Mat4 translation(float x, float y, float z);
    static Mat4 scaling(float x, float y, float z);
    static Mat4 rotation_x(float radians);
    static Mat4 rotation_y(float radians);
    static Mat4 rotation_z(float radians);
    static Mat4 perspective(float vertical_fov_radians, float aspect, float near_plane, float far_plane);
    static Mat4 look_at(const Vec3& eye, const Vec3& target, const Vec3& up);
    float at(std::size_t row, std::size_t column) const;
    const std::array<float, 16>& values() const noexcept;
    Vec4 transform(const Vec4& vector) const noexcept;
    Mat4 operator*(const Mat4& other) const noexcept;
private:
    std::array<float, 16> values_;
};

class Quaternion {
public:
    float x{0.0F}, y{0.0F}, z{0.0F}, w{1.0F};
    Quaternion() = default;
    Quaternion(float x_value, float y_value, float z_value, float w_value)
        : x(x_value), y(y_value), z(z_value), w(w_value) {}
    static Quaternion identity();
    static Quaternion from_axis_angle(const Vec3& axis, float radians);
    float length_squared() const noexcept;
    float length() const noexcept;
    Quaternion normalized() const;
    Quaternion conjugate() const noexcept;
    Quaternion operator*(const Quaternion& other) const noexcept;
    Vec3 rotate(const Vec3& vector) const;
};

}  // namespace jugraph
