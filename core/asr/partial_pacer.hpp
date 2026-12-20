#pragma once

#include "core/runtime/clock.hpp"

namespace ee {

/// Paces a live session's partial decodes by the time they take (`asr.partial_max_busy`). After a
/// partial that took d, the next one waits until d * (1 / max_busy - 1) has passed, so partials
/// use at most max_busy of the session's time. Alone on a GPU a partial of whisper small takes
/// tens of milliseconds and `partial_interval_ms` decides. When sessions contend for the GPU,
/// every decode slows down, the partials space out, and the GPU goes to everyone's finals: each
/// partial also costs a draft translation and holds up the final queued behind it.
class PartialPacer {
public:
    PartialPacer() = default;
    /// max_busy in (0, 1); anything else turns pacing off.
    explicit PartialPacer(double max_busy) noexcept
        : rest_per_busy_(max_busy > 0.0 && max_busy < 1.0 ? 1.0 / max_busy - 1.0 : 0.0) {}

    [[nodiscard]] bool enabled() const noexcept { return rest_per_busy_ > 0.0; }
    /// True if a partial may start at `now`.
    [[nodiscard]] bool ready(TimePoint now) const noexcept { return !enabled() || now >= ready_at_; }
    /// A partial decode ran from `start` to `end`.
    void decoded(TimePoint start, TimePoint end) noexcept {
        if (enabled()) ready_at_ = add_seconds(end, seconds_between(start, end) * rest_per_busy_);
    }

private:
    double rest_per_busy_ = 0.0;
    TimePoint ready_at_{};
};

}  // namespace ee
