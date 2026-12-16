#include "jugraph/engine.hpp"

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
}
