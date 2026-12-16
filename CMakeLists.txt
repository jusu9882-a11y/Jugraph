cmake_minimum_required(VERSION 3.18)
project(jugraph_native VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_native
    native/bindings/module.cpp
    native/src/engine.cpp
    native/src/math.cpp
    native/src/geometry.cpp
)

target_include_directories(_native PRIVATE native/include)
target_compile_features(_native PRIVATE cxx_std_17)

install(TARGETS _native
    LIBRARY DESTINATION jugraph
    RUNTIME DESTINATION jugraph
)
