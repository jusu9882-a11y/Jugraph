cmake_minimum_required(VERSION 3.18)
project(jugraph_native VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(glfw)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_native
    native/bindings/module.cpp
    native/src/engine.cpp
    native/src/math.cpp
    native/src/geometry.cpp
    native/src/window.cpp
    native/src/renderer.cpp
)

target_include_directories(_native PRIVATE native/include)
target_link_libraries(_native PRIVATE glfw)
target_compile_features(_native PRIVATE cxx_std_17)

install(TARGETS _native
    LIBRARY DESTINATION jugraph
    RUNTIME DESTINATION jugraph
)
