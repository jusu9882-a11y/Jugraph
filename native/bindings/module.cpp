#include "jugraph/engine.hpp"
#include "jugraph/math.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(_native, module) {
    module.doc() = "JUGRAPH native C++ foundation";

    py::class_<jugraph::Engine>(module, "Engine")
        .def(py::init<>())
        .def("initialize", &jugraph::Engine::initialize)
        .def("shutdown", &jugraph::Engine::shutdown)
        .def_property_readonly("is_initialized", &jugraph::Engine::is_initialized)
        .def_property_readonly("version", &jugraph::Engine::version);

    py::class_<jugraph::Vec2>(module, "Vec2")
        .def(py::init<float, float>(), py::arg("x") = 0.0F, py::arg("y") = 0.0F)
        .def_readwrite("x", &jugraph::Vec2::x)
        .def_readwrite("y", &jugraph::Vec2::y)
        .def("length_squared", &jugraph::Vec2::length_squared)
        .def("length", &jugraph::Vec2::length)
        .def("normalized", &jugraph::Vec2::normalized)
        .def("dot", &jugraph::Vec2::dot, py::arg("other"))
        .def("__add__", &jugraph::Vec2::operator+)
        .def("__sub__", [](const jugraph::Vec2& a, const jugraph::Vec2& b) { return a - b; })
        .def("__mul__", &jugraph::Vec2::operator*)
        .def("__rmul__", [](const jugraph::Vec2& value, float scalar) { return value * scalar; })
        .def("__truediv__", &jugraph::Vec2::operator/)
        .def("__neg__", [](const jugraph::Vec2& value) { return -value; })
        .def("__eq__", &jugraph::Vec2::operator==);

    py::class_<jugraph::Vec3>(module, "Vec3")
        .def(py::init<float, float, float>(),
             py::arg("x") = 0.0F, py::arg("y") = 0.0F, py::arg("z") = 0.0F)
        .def_readwrite("x", &jugraph::Vec3::x)
        .def_readwrite("y", &jugraph::Vec3::y)
        .def_readwrite("z", &jugraph::Vec3::z)
        .def("length_squared", &jugraph::Vec3::length_squared)
        .def("length", &jugraph::Vec3::length)
        .def("normalized", &jugraph::Vec3::normalized)
        .def("dot", &jugraph::Vec3::dot, py::arg("other"))
        .def("cross", &jugraph::Vec3::cross, py::arg("other"))
        .def("__add__", &jugraph::Vec3::operator+)
        .def("__sub__", [](const jugraph::Vec3& a, const jugraph::Vec3& b) { return a - b; })
        .def("__mul__", &jugraph::Vec3::operator*)
        .def("__rmul__", [](const jugraph::Vec3& value, float scalar) { return value * scalar; })
        .def("__truediv__", &jugraph::Vec3::operator/)
        .def("__neg__", [](const jugraph::Vec3& value) { return -value; })
        .def("__eq__", &jugraph::Vec3::operator==);
}
