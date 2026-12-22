#include "core/runtime/shared_cache.hpp"

namespace ee {
namespace {

struct Retention {
    std::mutex mu;
    std::size_t guards = 0;
    /// By address: a model handed out to every session is kept once.
    std::map<const void*, std::shared_ptr<const void>> kept;
};

Retention& retention() {
    static Retention r;
    return r;
}

}  // namespace

ModelRetention::Guard ModelRetention::hold() {
    Retention& r = retention();
    const std::lock_guard<std::mutex> lock(r.mu);
    ++r.guards;
    return Guard(true);
}

void ModelRetention::Guard::reset() noexcept {
    if (!std::exchange(held_, false)) return;
    Retention& r = retention();
    std::map<const void*, std::shared_ptr<const void>> released;
    {
        const std::lock_guard<std::mutex> lock(r.mu);
        if (--r.guards == 0) released.swap(r.kept);
    }
    // `released` ends here, outside the lock: a model no session holds is freed now.
}

void ModelRetention::keep(std::shared_ptr<const void> model) {
    if (!model) return;
    Retention& r = retention();
    const std::lock_guard<std::mutex> lock(r.mu);
    if (r.guards == 0) return;
    const void* const address = model.get();
    r.kept.try_emplace(address, std::move(model));
}

std::size_t ModelRetention::kept() {
    Retention& r = retention();
    const std::lock_guard<std::mutex> lock(r.mu);
    return r.kept.size();
}

}  // namespace ee
