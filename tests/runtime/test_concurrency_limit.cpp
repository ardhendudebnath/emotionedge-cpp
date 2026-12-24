// At most N calls into a shared model at once (tts.max_concurrent).
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include "core/runtime/concurrency_limit.hpp"

namespace ee {
namespace {

using namespace std::chrono_literals;

TEST(ConcurrencyLimit, NeverRunsMoreThanItsSize) {
    ConcurrencyLimit limit(3);
    std::atomic<int> running{0};
    std::atomic<int> most{0};
    std::atomic<int> calls{0};
    std::vector<std::thread> sessions;
    for (int s = 0; s < 12; ++s) {
        sessions.emplace_back([&] {
            for (int clause = 0; clause < 5; ++clause) {
                double waited_ms = -1.0;
                const ConcurrencyLimit::Slot slot = limit.acquire(waited_ms);
                EXPECT_GE(waited_ms, 0.0);
                const int now = ++running;
                int seen = most.load();
                while (now > seen && !most.compare_exchange_weak(seen, now)) {
                }
                std::this_thread::sleep_for(2ms);
                ++calls;
                --running;
            }
        });
    }
    for (std::thread& t : sessions) t.join();
    EXPECT_EQ(most.load(), 3);  // never more, and all three used
    EXPECT_EQ(calls.load(), 60);
}

TEST(ConcurrencyLimit, ACallThatThrowsGivesItsPlaceBack) {
    ConcurrencyLimit limit(1);
    double waited_ms = 0.0;
    for (int i = 0; i < 3; ++i) {
        EXPECT_THROW(
            {
                const ConcurrencyLimit::Slot slot = limit.acquire(waited_ms);
                throw std::runtime_error("synthesis failed");
            },
            std::runtime_error);
    }
    const ConcurrencyLimit::Slot slot = limit.acquire(waited_ms);  // would hang if a place were lost
    EXPECT_LT(waited_ms, 1000.0);
}

TEST(ConcurrencyLimit, ServesWaitersInOrder) {
    ConcurrencyLimit limit(1);
    double waited_ms = 0.0;
    std::optional<ConcurrencyLimit::Slot> held;
    held.emplace(limit.acquire(waited_ms));
    std::mutex mu;
    std::vector<int> order;
    std::vector<std::thread> sessions;
    for (int s = 0; s < 4; ++s) {
        sessions.emplace_back([&, s] {
            double waited = 0.0;
            const ConcurrencyLimit::Slot slot = limit.acquire(waited);
            const std::lock_guard<std::mutex> lock(mu);
            order.push_back(s);
        });
        std::this_thread::sleep_for(30ms);  // each is waiting before the next one asks
    }
    held.reset();
    for (std::thread& t : sessions) t.join();
    EXPECT_EQ(order, (std::vector<int>{0, 1, 2, 3}));
}

TEST(ConcurrencyLimit, ReadsAutoOrAtLeastOne) {
    Params params;
    EXPECT_EQ(concurrency_limit(params, "max_concurrent"), 0u);  // unset: no limit
    params.set("max_concurrent", "auto");
    EXPECT_EQ(concurrency_limit(params, "max_concurrent"), 0u);
    params.set("max_concurrent", "4");
    EXPECT_EQ(concurrency_limit(params, "max_concurrent"), 4u);
    for (const char* bad : {"0", "-1", "many", "2.5", ""}) {
        params.set("max_concurrent", bad);
        EXPECT_THROW((void)concurrency_limit(params, "max_concurrent"), ConfigError) << "'" << bad << "'";
    }
    EXPECT_THROW(ConcurrencyLimit(0), ConfigError);
}

}  // namespace
}  // namespace ee
