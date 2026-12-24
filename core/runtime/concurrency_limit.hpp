#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include "core/runtime/params.hpp"

namespace ee {

/// At most N calls into a shared model at once, first come, first served. The engines of the
/// server's sessions share one through a SharedCache, like the model itself.
class ConcurrencyLimit {
public:
    explicit ConcurrencyLimit(std::size_t size) : size_(size) {
        if (size == 0) throw ConfigError("a concurrency limit must be at least 1");
    }
    ConcurrencyLimit(const ConcurrencyLimit&) = delete;
    ConcurrencyLimit& operator=(const ConcurrencyLimit&) = delete;

    /// One of the N places, given back when it ends (also when the call throws).
    class Slot {
    public:
        explicit Slot(ConcurrencyLimit& limit) noexcept : limit_(&limit) {}
        ~Slot() {
            if (limit_ != nullptr) limit_->release();
        }
        Slot(Slot&& other) noexcept : limit_(std::exchange(other.limit_, nullptr)) {}
        Slot(const Slot&) = delete;
        Slot& operator=(const Slot&) = delete;
        Slot& operator=(Slot&&) = delete;

    private:
        ConcurrencyLimit* limit_;
    };

    /// Waits while all N are taken. `waited_ms` is how long it waited.
    [[nodiscard]] Slot acquire(double& waited_ms) {
        const auto start = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(mu_);
        const std::uint64_t ticket = next_++;
        cv_.wait(lock, [&] { return ticket < released_ + size_; });
        waited_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return Slot(*this);
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    void release() noexcept {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            ++released_;
        }
        cv_.notify_all();  // whose turn it is depends on the ticket
    }

    const std::size_t size_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::uint64_t next_ = 0;      ///< the next caller's ticket
    std::uint64_t released_ = 0;  ///< calls finished: tickets below released_ + size_ may run
};

/// Reads a limit parameter: `auto` (or unset) = 0, no limit; else at least 1.
[[nodiscard]] inline std::size_t concurrency_limit(const Params& params, std::string_view key) {
    if (params.str(key, "auto") == "auto") return 0;
    const std::int64_t n = params.integer(key, 0);
    if (n < 1) throw ConfigError(std::string(key) + " must be auto or at least 1");
    return static_cast<std::size_t>(n);
}

}  // namespace ee
