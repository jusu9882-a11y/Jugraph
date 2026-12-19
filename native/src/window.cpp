#include "jugraph/window.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <mutex>
#include <stdexcept>
#include <utility>

namespace jugraph {
namespace {
std::mutex glfw_mutex;
unsigned int glfw_users = 0;
}

void Window::acquire_glfw() {
    std::lock_guard<std::mutex> lock(glfw_mutex);
    if (glfw_users == 0 && glfwInit() != GLFW_TRUE) {
        throw std::runtime_error("JUGRAPH could not initialize GLFW");
    }
    ++glfw_users;
}

void Window::release_glfw() noexcept {
    std::lock_guard<std::mutex> lock(glfw_mutex);
    if (glfw_users > 0) {
        --glfw_users;
        if (glfw_users == 0) {
            glfwTerminate();
        }
    }
}

Window::Window(int width, int height, std::string title) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Window dimensions must be positive");
    }
    if (title.empty()) {
        throw std::invalid_argument("Window title must not be empty");
    }

    acquire_glfw();
    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif

    handle_ = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
    if (handle_ == nullptr) {
        release_glfw();
        throw std::runtime_error("JUGRAPH could not create an OpenGL 3.3 window");
    }
    glfwMakeContextCurrent(handle_);
    glfwSwapInterval(1);
}

Window::~Window() {
    if (handle_ != nullptr) {
        glfwDestroyWindow(handle_);
        handle_ = nullptr;
        release_glfw();
    }
}

Window::Window(Window&& other) noexcept : handle_(other.handle_) {
    other.handle_ = nullptr;
}

Window& Window::operator=(Window&& other) noexcept {
    if (this != &other) {
        if (handle_ != nullptr) {
            glfwDestroyWindow(handle_);
            release_glfw();
        }
        handle_ = other.handle_;
        other.handle_ = nullptr;
    }
    return *this;
}

void Window::poll_events() {
    if (!is_open()) throw std::runtime_error("Window is not open");
    glfwPollEvents();
}

void Window::swap_buffers() {
    if (!is_open()) throw std::runtime_error("Window is not open");
    glfwSwapBuffers(handle_);
}

void Window::make_context_current() {
    if (!is_open()) throw std::runtime_error("Window is not open");
    glfwMakeContextCurrent(handle_);
}

void Window::request_close() {
    if (!is_open()) throw std::runtime_error("Window is not open");
    glfwSetWindowShouldClose(handle_, GLFW_TRUE);
}

bool Window::should_close() const {
    if (!is_open()) return true;
    return glfwWindowShouldClose(handle_) == GLFW_TRUE;
}

std::pair<int, int> Window::size() const {
    if (!is_open()) throw std::runtime_error("Window is not open");
    int width = 0, height = 0;
    glfwGetWindowSize(handle_, &width, &height);
    return {width, height};
}

std::pair<int, int> Window::framebuffer_size() const {
    if (!is_open()) throw std::runtime_error("Window is not open");
    int width = 0, height = 0;
    glfwGetFramebufferSize(handle_, &width, &height);
    return {width, height};
}

bool Window::is_open() const noexcept {
    return handle_ != nullptr;
}

}  // namespace jugraph
