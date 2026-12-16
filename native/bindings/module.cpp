#include "jugraph/engine.hpp"
#include "jugraph/math.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_native, module) {
    module.doc() = "JUGRAPH native C++ foundation";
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
        .def(py::init<>()).def_static("identity",&jugraph::Mat4::identity)
        .def_static("translation",&jugraph::Mat4::translation)
        .def_static("scaling",&jugraph::Mat4::scaling)
        .def_static("rotation_x",&jugraph::Mat4::rotation_x)
        .def_static("rotation_y",&jugraph::Mat4::rotation_y)
        .def_static("rotation_z",&jugraph::Mat4::rotation_z)
        .def_static("perspective",&jugraph::Mat4::perspective)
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
}
