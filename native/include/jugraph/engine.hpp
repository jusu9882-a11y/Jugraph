#pragma once

#include <string>

namespace jugraph {

class Engine final {
public:
    Engine() = default;

    void initialize();
    void shutdown() noexcept;
    bool is_initialized() const noexcept;
    std::string version() const;

private:
    bool initialized_{false};
};

}  // namespace jugraph
