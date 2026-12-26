#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>

struct server_decode_cancelled {};

// Main-loop controlled. The model owner must drain jobs before freeing a model.
template<class Executor> class server_decode_job {
public:
    struct result {
        uint64_t generation = 0;
        uint64_t id = 0;
        int token = -1;
        bool cancelled = false;
        std::exception_ptr error;
    };
    using observer = std::function<void(const char *, uint64_t, uint64_t)>;
    server_decode_job() = default;
    server_decode_job(const server_decode_job &) = delete;
    ~server_decode_job() { cancel_and_drain(); }
    bool pending() const { return future_.valid(); }
    bool current(const result & r) const {
        return r.generation == generation_ && r.id == last_id_ && !r.cancelled;
    }
    uint64_t submit(std::shared_ptr<Executor> owner, int budget, observer trace = {}) {
        if (pending()) throw std::logic_error("Decode executor already has an in-flight job");
        if (!owner) throw std::invalid_argument("Decode job requires an executor owner");
        cancelled_ = std::make_shared<std::atomic<bool>>(false);
        failure_requested_ = std::make_shared<std::atomic<bool>>(false);
        const auto cancel = cancelled_;
        const auto failure = failure_requested_;
        wake_cancel_ = [owner] { notify_cancel(*owner, 0); };
        const uint64_t generation = generation_, id = ++last_id_;
        if (trace) trace("CPU_JOB_CREATED", generation, id);
        future_ = std::async(std::launch::async, [owner, budget, cancel, failure, generation, id, trace] {
            result r; r.generation = generation; r.id = id;
            try {
                if (trace) trace("CPU_JOB_START", generation, id);
                bind_cancel(*owner, cancel, 0);
                r.token = owner->decode_next(budget);
                if (failure->load(std::memory_order_acquire))
                    throw std::runtime_error("Test-injected CPU Decode job exception");
            } catch (const server_decode_cancelled &) {
                if (!cancel->load(std::memory_order_acquire)) r.error = std::current_exception();
            } catch (...) { r.error = std::current_exception(); }
            try { bind_cancel(*owner, {}, 0); }
            catch (...) { if (!r.error) r.error = std::current_exception(); }
            r.cancelled = cancel->load(std::memory_order_acquire);
            try { if (trace) trace("CPU_RESULT_READY", generation, id); }
            catch (...) { if (!r.error) r.error = std::current_exception(); }
            return r;
        });
        return id;
    }
    std::optional<result> poll() {
        if (!pending() || future_.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
            return std::nullopt;
        auto r = future_.get();
        r.cancelled = r.cancelled || cancelled_->load(std::memory_order_acquire);
        cancelled_.reset();
        failure_requested_.reset();
        wake_cancel_ = {};
        return r;
    }
    void cancel() {
        if (cancelled_) cancelled_->store(true, std::memory_order_release);
        if (wake_cancel_) wake_cancel_();
    }
    void inject_failure_for_test() {
        if (failure_requested_) failure_requested_->store(true, std::memory_order_release);
    }
    void cancel_and_drain() noexcept {
        cancel();
        if (pending()) { try { future_.get(); } catch (...) {} }
        cancelled_.reset();
        failure_requested_.reset();
        wake_cancel_ = {};
        ++generation_;
    }
private:
    template<class T> static auto bind_cancel(T & owner, std::shared_ptr<std::atomic<bool>> token, int)
        -> decltype(owner.set_graph_cancel(token), void()) { owner.set_graph_cancel(std::move(token)); }
    template<class T> static void bind_cancel(T &, std::shared_ptr<std::atomic<bool>>, long) {}
    template<class T> static auto notify_cancel(T & owner, int)
        -> decltype(owner.notify_graph_cancel(), void()) { owner.notify_graph_cancel(); }
    template<class T> static void notify_cancel(T &, long) {}
    std::function<void()> wake_cancel_;
    uint64_t generation_ = 0, last_id_ = 0;
    std::shared_ptr<std::atomic<bool>> cancelled_;
    std::shared_ptr<std::atomic<bool>> failure_requested_;
    std::future<result> future_;
};
