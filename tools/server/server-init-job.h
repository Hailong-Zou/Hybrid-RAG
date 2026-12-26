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

// Main-loop owned, including the admission flag shared by all slots. A queued
// task owns its inputs; the worker never borrows a slot or a server container.
template<class Executor, class Handoff> class server_init_job {
public:
    enum class state { empty, pending, running, ready, failed, cancelled };
    struct result {
        uint64_t generation = 0;
        std::shared_ptr<Executor> owner;
        int token = -1;
        bool cancelled = false;
        int64_t ready_us = 0;
        std::exception_ptr error;
    };
    using factory = std::function<std::shared_ptr<Executor>()>;
    using observer = std::function<void(const char *, uint64_t)>;
    using clock = std::chrono::steady_clock;
    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                clock::now().time_since_epoch()).count();
    }
    server_init_job() = default;
    server_init_job(const server_init_job &) = delete;
    ~server_init_job() { cancel_and_drain(); }
    bool pending() const { return status_ != state::empty; }
    bool running() const { return future_.valid(); }
    state status() const { return status_; }
    uint64_t generation() const { return generation_; }
    bool current(const result & r) const { return r.generation == generation_ && !r.cancelled; }
    void queue(factory make, std::shared_ptr<const Handoff> handoff,
               observer trace = {}, std::function<void()> notify = {}) {
        if (pending() || !make || !handoff) throw std::logic_error("Invalid init submission");
        ++generation_;
        make_ = std::move(make);
        handoff_ = std::move(handoff);
        trace_ = std::move(trace);
        notify_ = std::move(notify);
        cancel_ = std::make_shared<std::atomic<bool>>(false);
        status_ = state::pending;
        emit("INIT_SUBMIT");
    }
    // admission is owned only by the control loop. The worker does not touch it.
    bool start(bool & admission) {
        if (status_ != state::pending || admission || cancel_->load()) return false;
        const auto make = make_;
        const auto handoff = handoff_;
        const auto cancel = cancel_;
        const auto trace = trace_;
        const auto generation = generation_;
        auto next = std::async(std::launch::async, [make, handoff, cancel, trace, generation] {
            result r; r.generation = generation;
            auto event = [&](const char * name) { if (trace) trace(name, generation); };
            try {
                event("INIT_START");
                if (!cancel->load(std::memory_order_acquire)) {
                    r.owner = make();
                    if (!r.owner) throw std::runtime_error("Init factory returned no executor");
                    r.owner->set_graph_cancel(cancel);
                    if (!cancel->load(std::memory_order_acquire)) {
                        event("INIT_BEGIN_START");
                        r.token = r.owner->begin(*handoff);
                        event("INIT_BEGIN_DONE");
                    }
                }
            } catch (...) { r.error = std::current_exception(); }
            r.cancelled = cancel->load(std::memory_order_acquire);
            r.ready_us = now_us();
            try { event(r.cancelled ? "INIT_CANCELLED" : r.error ? "INIT_FAILED" : "INIT_READY"); }
            catch (...) { if (!r.error) r.error = std::current_exception(); }
            return r;
        });
        future_ = std::move(next);
        status_ = state::running;
        admission = true;
        // The closure has independent copies, so no server/slot-owned captures
        // can be destroyed by release while its work is still running.
        make_ = {};
        handoff_.reset();
        return true;
    }
    std::optional<result> poll(bool & admission) {
        if (!pending()) return std::nullopt;
        result r;
        if (status_ == state::pending) {
            if (!cancel_->load()) return std::nullopt;
            r.generation = generation_; r.cancelled = true; r.ready_us = now_us();
        } else {
            if (future_.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
                return std::nullopt;
            r = future_.get();
            admission = false;
            r.cancelled = r.cancelled || cancel_->load(std::memory_order_acquire);
        }
        status_ = r.cancelled ? state::cancelled : r.error ? state::failed : state::ready;
        emit("INIT_COLLECT");
        clear();
        return r;
    }
    void cancel() noexcept {
        if (!pending()) return;
        cancel_->store(true, std::memory_order_release);
        try { emit("INIT_CANCEL"); if (notify_) notify_(); } catch (...) {}
    }
    void cancel_and_drain() noexcept {
        if (!pending()) return;
        cancel();
        if (future_.valid()) { try { future_.get(); } catch (...) {} }
        try { emit("INIT_DRAIN_DONE"); } catch (...) {}
        clear();
        ++generation_;
    }
private:
    void emit(const char * name) { if (trace_) trace_(name, generation_); }
    void clear() {
        status_ = state::empty;
        make_ = {}; handoff_.reset(); trace_ = {}; notify_ = {}; cancel_.reset();
    }
    state status_ = state::empty;
    uint64_t generation_ = 0;
    factory make_;
    std::shared_ptr<const Handoff> handoff_;
    observer trace_;
    std::function<void()> notify_;
    std::shared_ptr<std::atomic<bool>> cancel_;
    std::future<result> future_;
};
