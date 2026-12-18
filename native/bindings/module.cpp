#include "jugraph/engine.hpp"
#include "jugraph/math.hpp"
#include "jugraph/geometry.hpp"
#include "jugraph/window.hpp"
#include "jugraph/renderer.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_native, module) {
    module.doc() = "JUGRAPH native C++ foundation";

    py::class_<jugraph::Renderer>(module, "Renderer")
        .def(py::init<jugraph::Window&>(), py::arg("window"), py::keep_alive<1, 2>())
        .def("set_viewport", &jugraph::Renderer::set_viewport, py::arg("x"), py::arg("y"), py::arg("width"), py::arg("height"))
        .def("clear", &jugraph::Renderer::clear, py::arg("red"), py::arg("green"), py::arg("blue"), py::arg("alpha") = 1.0F)
        .def("create_shader", &jugraph::Renderer::create_shader, py::arg("vertex_source"), py::arg("fragment_source"))
        .def("destroy_shader", &jugraph::Renderer::destroy_shader, py::arg("shader_id"))
        .def("upload_mesh", &jugraph::Renderer::upload_mesh, py::arg("mesh"))
        .def("upload_morph_targets", &jugraph::Renderer::upload_morph_targets, py::arg("mesh_id"), py::arg("positions"), py::arg("normals"))
        .def("destroy_mesh", &jugraph::Renderer::destroy_mesh, py::arg("mesh_id"))
        .def("draw", &jugraph::Renderer::draw, py::arg("mesh_id"), py::arg("shader_id"))
        .def("set_uniform_mat4", &jugraph::Renderer::set_uniform_mat4, py::arg("shader_id"), py::arg("name"), py::arg("value"))
        .def("set_uniform_vec3", &jugraph::Renderer::set_uniform_vec3, py::arg("shader_id"), py::arg("name"), py::arg("value"))
        .def("set_uniform_vec4", &jugraph::Renderer::set_uniform_vec4, py::arg("shader_id"), py::arg("name"), py::arg("value"))
        .def("set_uniform_float", &jugraph::Renderer::set_uniform_float, py::arg("shader_id"), py::arg("name"), py::arg("value"))
        .def("set_uniform_int", &jugraph::Renderer::set_uniform_int, py::arg("shader_id"), py::arg("name"), py::arg("value"));

    py::class_<jugraph::Window>(module, "Window")
        .def(py::init<int, int, std::string>(), py::arg("width"), py::arg("height"), py::arg("title") = "JUGRAPH")
        .def("poll_events", &jugraph::Window::poll_events)
        .def("swap_buffers", &jugraph::Window::swap_buffers)
        .def("make_context_current", &jugraph::Window::make_context_current)
        .def("request_close", &jugraph::Window::request_close)
        .def_property_readonly("should_close", &jugraph::Window::should_close)
        .def_property_readonly("size", &jugraph::Window::size)
        .def_property_readonly("framebuffer_size", &jugraph::Window::framebuffer_size)
        .def_property_readonly("is_open", &jugraph::Window::is_open);
    py::class_<jugraph::Engine>(module, "Engine")
        .def(py::init<>()).def("initialize", &jugraph::Engine::initialize)
        .def("shutdown", &jugraph::Engine::shutdown)
        .def_property_readonly("is_initialized", &jugraph::Engine::is_initialized)
        .def_property_readonly("version", &jugraph::Engine::version);

    py::class_<jugraph::Vec2>(module, "Vec2")
        .def(py::init<float,float>(), py::arg("x")=0.0F, py::arg("y")=0.0F)
        .def_readwrite("x",&jugraph::Vec2::x).def_readwrite("y",&jugraph::Vec2::y)
        .def("length_squared",&jugraph::Vec2::length_squared).def("length",&jugraph::Vec2::length)
        .def("normalized",&jugraph::Vec2::normalized).def("dot",&jugraph::Vec2::dot)
        .def("__add__",&jugraph::Vec2::operator+)
        .def("__sub__",[](const jugraph::Vec2&a,const jugraph::Vec2&b){return a-b;})
        .def("__mul__",&jugraph::Vec2::operator*)
        .def("__rmul__",[](const jugraph::Vec2&v,float s){return v*s;})
        .def("__truediv__",&jugraph::Vec2::operator/)
        .def("__neg__",[](const jugraph::Vec2&v){return -v;})
        .def("__eq__",&jugraph::Vec2::operator==);

    py::class_<jugraph::Vec3>(module, "Vec3")
        .def(py::init<float,float,float>(),py::arg("x")=0.0F,py::arg("y")=0.0F,py::arg("z")=0.0F)
        .def_readwrite("x",&jugraph::Vec3::x).def_readwrite("y",&jugraph::Vec3::y).def_readwrite("z",&jugraph::Vec3::z)
        .def("length_squared",&jugraph::Vec3::length_squared).def("length",&jugraph::Vec3::length)
        .def("normalized",&jugraph::Vec3::normalized).def("dot",&jugraph::Vec3::dot).def("cross",&jugraph::Vec3::cross)
        .def("__add__",&jugraph::Vec3::operator+)
        .def("__sub__",[](const jugraph::Vec3&a,const jugraph::Vec3&b){return a-b;})
        .def("__mul__",&jugraph::Vec3::operator*)
        .def("__rmul__",[](const jugraph::Vec3&v,float s){return v*s;})
        .def("__truediv__",&jugraph::Vec3::operator/)
        .def("__neg__",[](const jugraph::Vec3&v){return -v;})
        .def("__eq__",&jugraph::Vec3::operator==);

    py::class_<jugraph::Vec4>(module, "Vec4")
        .def(py::init<float,float,float,float>(),py::arg("x")=0.0F,py::arg("y")=0.0F,py::arg("z")=0.0F,py::arg("w")=0.0F)
        .def_readwrite("x",&jugraph::Vec4::x).def_readwrite("y",&jugraph::Vec4::y)
        .def_readwrite("z",&jugraph::Vec4::z).def_readwrite("w",&jugraph::Vec4::w)
        .def("length_squared",&jugraph::Vec4::length_squared).def("length",&jugraph::Vec4::length)
        .def("normalized",&jugraph::Vec4::normalized).def("dot",&jugraph::Vec4::dot)
        .def("__add__",&jugraph::Vec4::operator+)
        .def("__sub__",[](const jugraph::Vec4&a,const jugraph::Vec4&b){return a-b;})
        .def("__mul__",&jugraph::Vec4::operator*)
        .def("__rmul__",[](const jugraph::Vec4&v,float s){return v*s;})
        .def("__truediv__",&jugraph::Vec4::operator/)
        .def("__neg__",[](const jugraph::Vec4&v){return -v;})
        .def("__eq__",&jugraph::Vec4::operator==);

    py::class_<jugraph::Mat3>(module,"Mat3")
        .def(py::init<>()).def_static("identity",&jugraph::Mat3::identity)
        .def_static("translation",&jugraph::Mat3::translation)
        .def_static("scaling",&jugraph::Mat3::scaling)
        .def_static("rotation",&jugraph::Mat3::rotation)
        .def("at",&jugraph::Mat3::at).def_property_readonly("values",&jugraph::Mat3::values)
        .def("transform",&jugraph::Mat3::transform)
        .def("__mul__",[](const jugraph::Mat3&a,const jugraph::Mat3&b){return a*b;});

    py::class_<jugraph::Mat4>(module,"Mat4")
        .def(py::init<>()).def(py::init<const std::array<float, 16>&>(), py::arg("values")).def_static("identity",&jugraph::Mat4::identity)
        .def_static("translation",&jugraph::Mat4::translation)
        .def_static("scaling",&jugraph::Mat4::scaling)
        .def_static("rotation_x",&jugraph::Mat4::rotation_x)
        .def_static("rotation_y",&jugraph::Mat4::rotation_y)
        .def_static("rotation_z",&jugraph::Mat4::rotation_z)
        .def_static("perspective",&jugraph::Mat4::perspective)
        .def_static("look_at",&jugraph::Mat4::look_at)
        .def("at",&jugraph::Mat4::at).def_property_readonly("values",&jugraph::Mat4::values)
        .def("transform",&jugraph::Mat4::transform)
        .def("__mul__",[](const jugraph::Mat4&a,const jugraph::Mat4&b){return a*b;});
    py::class_<jugraph::Quaternion>(module,"Quaternion")
        .def(py::init<float,float,float,float>(),py::arg("x")=0.0F,py::arg("y")=0.0F,py::arg("z")=0.0F,py::arg("w")=1.0F)
        .def_readwrite("x",&jugraph::Quaternion::x).def_readwrite("y",&jugraph::Quaternion::y)
        .def_readwrite("z",&jugraph::Quaternion::z).def_readwrite("w",&jugraph::Quaternion::w)
        .def_static("identity",&jugraph::Quaternion::identity)
        .def_static("from_axis_angle",&jugraph::Quaternion::from_axis_angle)
        .def("length_squared",&jugraph::Quaternion::length_squared).def("length",&jugraph::Quaternion::length)
        .def("normalized",&jugraph::Quaternion::normalized).def("conjugate",&jugraph::Quaternion::conjugate)
        .def("rotate",&jugraph::Quaternion::rotate)
        .def("__mul__",[](const jugraph::Quaternion&a,const jugraph::Quaternion&b){return a*b;});
    py::class_<jugraph::AABB>(module,"AABB")
        .def(py::init<const jugraph::Vec3&,const jugraph::Vec3&>(),py::arg("minimum"),py::arg("maximum"))
        .def_readonly("minimum",&jugraph::AABB::minimum).def_readonly("maximum",&jugraph::AABB::maximum)
        .def("center",&jugraph::AABB::center).def_property_readonly("size",&jugraph::AABB::size)
        .def("contains",&jugraph::AABB::contains);
    py::class_<jugraph::Triangle>(module,"Triangle")
        .def(py::init<jugraph::Vec3,jugraph::Vec3,jugraph::Vec3>(),py::arg("a"),py::arg("b"),py::arg("c"))
        .def_readwrite("a",&jugraph::Triangle::a).def_readwrite("b",&jugraph::Triangle::b).def_readwrite("c",&jugraph::Triangle::c)
        .def("normal",&jugraph::Triangle::normal).def("area",&jugraph::Triangle::area).def("centroid",&jugraph::Triangle::centroid);
    py::class_<jugraph::Vertex>(module,"Vertex")
        .def(py::init<>()).def(py::init<const jugraph::Vec3&>(),py::arg("position"))
        .def(py::init<const jugraph::Vec3&,const jugraph::Vec3&,const jugraph::Vec2&>(),py::arg("position"),py::arg("normal"),py::arg("uv"))
        .def_readwrite("position",&jugraph::Vertex::position).def_readwrite("normal",&jugraph::Vertex::normal).def_readwrite("uv",&jugraph::Vertex::uv)
        .def_readwrite("joints",&jugraph::Vertex::joints).def_readwrite("weights",&jugraph::Vertex::weights);
    py::class_<jugraph::Mesh>(module,"Mesh")
        .def(py::init<std::vector<jugraph::Vertex>,std::vector<std::uint32_t>>(),py::arg("vertices"),py::arg("indices"))
        .def_property_readonly("vertices",&jugraph::Mesh::vertices)
        .def_property_readonly("indices",&jugraph::Mesh::indices)
        .def_property_readonly("vertex_count",&jugraph::Mesh::vertex_count)
        .def_property_readonly("triangle_count",&jugraph::Mesh::triangle_count)
        .def_property_readonly("empty",&jugraph::Mesh::empty)
        .def("recalculate_normals",&jugraph::Mesh::recalculate_normals)
        .def_property_readonly("bounds",&jugraph::Mesh::bounds)
        .def_static("cube",&jugraph::Mesh::cube,py::arg("size")=1.0F);

}
