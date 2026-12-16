#include "jugraph/engine.hpp"

#include <stdexcept>

namespace jugraph {

void Engine::initialize() {
    if (initialized_) {
        throw std::logic_error("JUGRAPH engine is already initialized");
    }
    initialized_ = true;
}

void Engine::shutdown() noexcept {
    initialized_ = false;
}

bool Engine::is_initialized() const noexcept {
    return initialized_;
}

std::string Engine::version() const {
    return "0.1.0";
}

}  // namespace jugraph
