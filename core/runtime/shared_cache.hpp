#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace ee {

/// While a guard is held, every model a SharedCache hands out stays loaded, even when no session
/// holds it any more. The streaming server holds one while it serves.
///
/// Otherwise a model lives only while some session holds it, and a live session lets go of its
/// models when its pipeline finishes, while its client is still being played the last of its
/// speech. A full server keeps no warm session, so when its sessions finished together it freed
/// every model, then loaded them all again for the next client: whisper, NLLB, Kokoro,
/// emotion2vec+ and ECAPA (apps/README.md, "Sessions are kept warm").
class ModelRetention {
public:
    class Guard {
    public:
        Guard() noexcept = default;
        ~Guard() { reset(); }
        Guard(Guard&& other) noexcept : held_(std::exchange(other.held_, false)) {}
        Guard& operator=(Guard&& other) noexcept {
            if (this != &other) {
                reset();
                held_ = std::exchange(other.held_, false);
            }
            return *this;
        }
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;

        /// Lets go. When no guard is left, the kept models no session holds are freed at once,
        /// and the others with the last session holding them.
        void reset() noexcept;
        [[nodiscard]] bool held() const noexcept { return held_; }

    private:
        friend class ModelRetention;
        explicit Guard(bool held) noexcept : held_(held) {}
        bool held_ = false;
    };

    /// Models handed out from now until the last guard ends stay loaded until then.
    [[nodiscard]] static Guard hold();
    /// SharedCache passes each model it hands out: kept while a guard is held, else ignored.
    static void keep(std::shared_ptr<const void> model);
    /// How many models are kept now.
    [[nodiscard]] static std::size_t kept();
};

/// Models loaded once per process and shared by every session that asks for the same one:
/// the streaming server's sessions, or the emotion and consistency stages of one session.
/// An entry lives while any caller holds it, so the last session to end frees its models, unless
/// a ModelRetention guard is held.
///
/// `load` runs under the cache's lock: sessions built at the same time load a model once, and
/// the others wait for it instead of loading their own copy.
template <typename T>
class SharedCache {
public:
    template <typename Load>
    [[nodiscard]] std::shared_ptr<T> get(const std::string& key, Load&& load) {
        const std::lock_guard<std::mutex> lock(mu_);
        std::shared_ptr<T> model = entries_[key].lock();
        if (!model) {
            model = load();
            entries_[key] = model;
        }
        ModelRetention::keep(model);
        return model;
    }

private:
    std::mutex mu_;
    std::map<std::string, std::weak_ptr<T>> entries_;
};

}  // namespace ee
