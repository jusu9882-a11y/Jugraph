#pragma once

#include <string>
#include <utility>

struct GLFWwindow;

namespace jugraph {

class Window final {
public:
    Window(int width, int height, std::string title);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    Window(Window&& other) noexcept;
    Window& operator=(Window&& other) noexcept;

    void poll_events();
    void swap_buffers();
    void make_context_current();
    void request_close();

    bool should_close() const;
    std::pair<int, int> size() const;
    std::pair<int, int> framebuffer_size() const;
    bool is_open() const noexcept;

private:
    GLFWwindow* handle_{nullptr};
    static void acquire_glfw();
    static void release_glfw() noexcept;
};

}  // namespace jugraph
