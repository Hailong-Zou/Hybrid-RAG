#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>

class rag_graph_gate {
public:
    struct permit {
        rag_graph_gate * owner = nullptr;
        unsigned active = 0;
        unsigned depth = 0;
        permit() = default;
        permit(const permit &) = delete;
        permit & operator=(const permit &) = delete;
        ~permit() { if (owner) owner->release(); }
    };
    explicit rag_graph_gate(unsigned limit) : limit_(limit) {}
    bool acquire(permit & p, bool (*abort)(void *), void * data) {
        std::unique_lock<std::mutex> lock(mutex_);
        const uint64_t ticket = next_++;
        p.depth = unsigned(queue_.size());
        queue_.push_back(ticket);
        for (;;) {
            if (stopped_ || (abort && abort(data))) {
                queue_.erase(std::find(queue_.begin(), queue_.end(), ticket));
                cv_.notify_all();
                return false;
            }
            if (queue_.front() == ticket && active_ < limit_) {
                queue_.pop_front();
                p.owner = this;
                p.active = ++active_;
                cv_.notify_all();
                return true;
            }
            cv_.wait_for(lock, std::chrono::milliseconds(10));
        }
    }
    void notify() { cv_.notify_all(); }
    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        cv_.notify_all();
    }
    bool stopped() {
        std::lock_guard<std::mutex> lock(mutex_);
        return stopped_;
    }
    unsigned active() {
        std::lock_guard<std::mutex> lock(mutex_);
        return active_;
    }
    unsigned limit() const { return limit_; }
private:
    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        --active_;
        cv_.notify_all();
    }
    const unsigned limit_;
    unsigned active_ = 0;
    uint64_t next_ = 0;
    bool stopped_ = false;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<uint64_t> queue_;
};
