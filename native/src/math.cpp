#include "jugraph/math.hpp"

#include <cmath>
#include <stdexcept>

namespace jugraph {
namespace {
constexpr float kEpsilon = 1.0e-12F;
void require_nonzero(float value, const char* message) {
    if (std::abs(value) <= kEpsilon) throw std::domain_error(message);
}
}

float Vec2::length_squared() const noexcept { return x*x + y*y; }
float Vec2::length() const noexcept { return std::sqrt(length_squared()); }
Vec2 Vec2::normalized() const { const float n=length(); require_nonzero(n,"Cannot normalize a zero-length Vec2"); return *this/n; }
float Vec2::dot(const Vec2& o) const noexcept { return x*o.x+y*o.y; }
Vec2 Vec2::operator+(const Vec2& o) const noexcept { return {x+o.x,y+o.y}; }
Vec2 Vec2::operator-(const Vec2& o) const noexcept { return {x-o.x,y-o.y}; }
Vec2 Vec2::operator*(float s) const noexcept { return {x*s,y*s}; }
Vec2 Vec2::operator/(float s) const { require_nonzero(s,"Cannot divide Vec2 by zero"); return {x/s,y/s}; }
Vec2 Vec2::operator-() const noexcept { return {-x,-y}; }
bool Vec2::operator==(const Vec2& o) const noexcept { return x==o.x&&y==o.y; }

float Vec3::length_squared() const noexcept { return x*x+y*y+z*z; }
float Vec3::length() const noexcept { return std::sqrt(length_squared()); }
Vec3 Vec3::normalized() const { const float n=length(); require_nonzero(n,"Cannot normalize a zero-length Vec3"); return *this/n; }
float Vec3::dot(const Vec3& o) const noexcept { return x*o.x+y*o.y+z*o.z; }
Vec3 Vec3::cross(const Vec3& o) const noexcept { return {y*o.z-z*o.y,z*o.x-x*o.z,x*o.y-y*o.x}; }
Vec3 Vec3::operator+(const Vec3& o) const noexcept { return {x+o.x,y+o.y,z+o.z}; }
Vec3 Vec3::operator-(const Vec3& o) const noexcept { return {x-o.x,y-o.y,z-o.z}; }
Vec3 Vec3::operator*(float s) const noexcept { return {x*s,y*s,z*s}; }
Vec3 Vec3::operator/(float s) const { require_nonzero(s,"Cannot divide Vec3 by zero"); return {x/s,y/s,z/s}; }
Vec3 Vec3::operator-() const noexcept { return {-x,-y,-z}; }
bool Vec3::operator==(const Vec3& o) const noexcept { return x==o.x&&y==o.y&&z==o.z; }

float Vec4::length_squared() const noexcept { return x*x+y*y+z*z+w*w; }
float Vec4::length() const noexcept { return std::sqrt(length_squared()); }
Vec4 Vec4::normalized() const { const float n=length(); require_nonzero(n,"Cannot normalize a zero-length Vec4"); return *this/n; }
float Vec4::dot(const Vec4& o) const noexcept { return x*o.x+y*o.y+z*o.z+w*o.w; }
Vec4 Vec4::operator+(const Vec4& o) const noexcept { return {x+o.x,y+o.y,z+o.z,w+o.w}; }
Vec4 Vec4::operator-(const Vec4& o) const noexcept { return {x-o.x,y-o.y,z-o.z,w-o.w}; }
Vec4 Vec4::operator*(float s) const noexcept { return {x*s,y*s,z*s,w*s}; }
Vec4 Vec4::operator/(float s) const { require_nonzero(s,"Cannot divide Vec4 by zero"); return {x/s,y/s,z/s,w/s}; }
Vec4 Vec4::operator-() const noexcept { return {-x,-y,-z,-w}; }
bool Vec4::operator==(const Vec4& o) const noexcept { return x==o.x&&y==o.y&&z==o.z&&w==o.w; }

Vec2 operator*(float s,const Vec2& v) noexcept { return v*s; }
Vec3 operator*(float s,const Vec3& v) noexcept { return v*s; }
Vec4 operator*(float s,const Vec4& v) noexcept { return v*s; }

Mat3::Mat3() : values_{1,0,0,0,1,0,0,0,1} {}
Mat3::Mat3(const std::array<float,9>& v) : values_(v) {}
Mat3 Mat3::identity() { return Mat3{}; }
Mat3 Mat3::translation(float x,float y) { return Mat3{{1,0,x,0,1,y,0,0,1}}; }
Mat3 Mat3::scaling(float x,float y) { return Mat3{{x,0,0,0,y,0,0,0,1}}; }
Mat3 Mat3::rotation(float r) { const float c=std::cos(r),s=std::sin(r); return Mat3{{c,-s,0,s,c,0,0,0,1}}; }
float Mat3::at(std::size_t r,std::size_t c) const { if(r>=3||c>=3) throw std::out_of_range("Mat3 index out of range"); return values_[r*3+c]; }
const std::array<float,9>& Mat3::values() const noexcept { return values_; }
Vec3 Mat3::transform(const Vec3& v) const noexcept {
    return {values_[0]*v.x+values_[1]*v.y+values_[2]*v.z,
            values_[3]*v.x+values_[4]*v.y+values_[5]*v.z,
            values_[6]*v.x+values_[7]*v.y+values_[8]*v.z};
}
Mat3 Mat3::operator*(const Mat3& o) const noexcept {
    std::array<float,9> out{};
    for(std::size_t r=0;r<3;++r) for(std::size_t c=0;c<3;++c)
        for(std::size_t k=0;k<3;++k) out[r*3+c]+=values_[r*3+k]*o.values_[k*3+c];
    return Mat3{out};
}

Mat4::Mat4() : values_{1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1} {}
Mat4::Mat4(const std::array<float,16>& v) : values_(v) {}
Mat4 Mat4::identity() { return Mat4{}; }
Mat4 Mat4::translation(float x,float y,float z) { return Mat4{{1,0,0,x,0,1,0,y,0,0,1,z,0,0,0,1}}; }
Mat4 Mat4::scaling(float x,float y,float z) { return Mat4{{x,0,0,0,0,y,0,0,0,0,z,0,0,0,0,1}}; }
Mat4 Mat4::rotation_x(float r) { const float c=std::cos(r),s=std::sin(r); return Mat4{{1,0,0,0,0,c,-s,0,0,s,c,0,0,0,0,1}}; }
Mat4 Mat4::rotation_y(float r) { const float c=std::cos(r),s=std::sin(r); return Mat4{{c,0,s,0,0,1,0,0,-s,0,c,0,0,0,0,1}}; }
Mat4 Mat4::rotation_z(float r) { const float c=std::cos(r),s=std::sin(r); return Mat4{{c,-s,0,0,s,c,0,0,0,0,1,0,0,0,0,1}}; }
Mat4 Mat4::perspective(float fov,float aspect,float near_p,float far_p) {
    if(!(fov>0.0F&&fov<3.14159265358979323846F)) throw std::invalid_argument("Field of view must be between 0 and pi radians");
    require_nonzero(aspect,"Aspect ratio must be non-zero");
    if(aspect<0||near_p<=0||far_p<=near_p) throw std::invalid_argument("Perspective requires positive aspect/near and far greater than near");
    const float f=1.0F/std::tan(fov*0.5F);
    return Mat4{{f/aspect,0,0,0,0,f,0,0,0,0,(far_p+near_p)/(near_p-far_p),(2*far_p*near_p)/(near_p-far_p),0,0,-1,0}};
}
Mat4 Mat4::look_at(const Vec3& eye, const Vec3& target, const Vec3& up) {
    const Vec3 forward = (target - eye).normalized();
    const Vec3 side = forward.cross(up).normalized();
    const Vec3 corrected_up = side.cross(forward);
    return Mat4{{
        side.x, side.y, side.z, -side.dot(eye),
        corrected_up.x, corrected_up.y, corrected_up.z, -corrected_up.dot(eye),
        -forward.x, -forward.y, -forward.z, forward.dot(eye),
        0, 0, 0, 1
    }};
}
float Mat4::at(std::size_t r,std::size_t c) const { if(r>=4||c>=4) throw std::out_of_range("Mat4 index out of range"); return values_[r*4+c]; }
const std::array<float,16>& Mat4::values() const noexcept { return values_; }
Vec4 Mat4::transform(const Vec4& v) const noexcept {
    return {values_[0]*v.x+values_[1]*v.y+values_[2]*v.z+values_[3]*v.w,
            values_[4]*v.x+values_[5]*v.y+values_[6]*v.z+values_[7]*v.w,
            values_[8]*v.x+values_[9]*v.y+values_[10]*v.z+values_[11]*v.w,
            values_[12]*v.x+values_[13]*v.y+values_[14]*v.z+values_[15]*v.w};
}
Mat4 Mat4::operator*(const Mat4& o) const noexcept {
    std::array<float,16> out{};
    for(std::size_t r=0;r<4;++r) for(std::size_t c=0;c<4;++c)
        for(std::size_t k=0;k<4;++k) out[r*4+c]+=values_[r*4+k]*o.values_[k*4+c];
    return Mat4{out};
}
Quaternion Quaternion::identity() { return {}; }
Quaternion Quaternion::from_axis_angle(const Vec3& axis, float radians) {
    const Vec3 unit = axis.normalized();
    const float half = radians * 0.5F;
    const float sine = std::sin(half);
    return Quaternion{unit.x*sine, unit.y*sine, unit.z*sine, std::cos(half)};
}
float Quaternion::length_squared() const noexcept { return x*x+y*y+z*z+w*w; }
float Quaternion::length() const noexcept { return std::sqrt(length_squared()); }
Quaternion Quaternion::normalized() const {
    const float n=length();
    require_nonzero(n,"Cannot normalize a zero-length Quaternion");
    return {x/n,y/n,z/n,w/n};
}
Quaternion Quaternion::conjugate() const noexcept { return {-x,-y,-z,w}; }
Quaternion Quaternion::operator*(const Quaternion& o) const noexcept {
    return {
        w*o.x+x*o.w+y*o.z-z*o.y,
        w*o.y-x*o.z+y*o.w+z*o.x,
        w*o.z+x*o.y-y*o.x+z*o.w,
        w*o.w-x*o.x-y*o.y-z*o.z
    };
}
Vec3 Quaternion::rotate(const Vec3& v) const {
    const Quaternion q=normalized();
    const Quaternion p{v.x,v.y,v.z,0.0F};
    const Quaternion result=q*p*q.conjugate();
    return {result.x,result.y,result.z};
}
} // namespace jugraph
