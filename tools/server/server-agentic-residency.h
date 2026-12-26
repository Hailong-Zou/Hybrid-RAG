#pragma once

#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace agentic_residency {
using json = nlohmann::ordered_json;
struct memory {
    uint64_t available = 0, swap_free = 0;
    uint64_t free = 0, cached = 0, anon = 0;
};
struct profile {
    // Request-relative MemAvailable-drop estimates, not RSS or physical residency.
    uint64_t resident = 0, load_peak = 0;
    bool qualified = false;
    bool complete_workload = false;
};

inline int expected_layer_chunks(bool generation) { return generation ? 9 : 0; }
inline bool paging_scope_matches(bool generation, const std::string & chunks) {
    return chunks == std::to_string(expected_layer_chunks(generation));
}

class manager {
    uint64_t budget_, margin_, diagnostic_hard_cap_;
    memory baseline_;
    uint64_t swap_tolerance_ = 0;
    std::map<std::string, profile> profiles_;
    std::vector<std::string> eviction_order_;
    std::map<std::string, bool> owned_;
    std::function<memory()> sample_;
    std::function<void(const std::string &)> load_, unload_;
    std::function<void(const json &)> log_;
    std::mutex mutex_;
    json history_ = json::array();

    uint64_t drop(const memory & m) const {
        return m.available < baseline_.available ? baseline_.available - m.available : 0;
    }
    uint64_t resident() const {
        uint64_t total = 0;
        for (const auto & x : owned_) total += profiles_.at(x.first).resident;
        return total;
    }
    void event(const std::string & kind, const std::string & model,
               const std::string & reason, const memory & m, uint64_t predicted = 0) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        json e = {{"event", kind}, {"model", model}, {"reason", reason},
            {"monotonic_ns", ns}, {"MemAvailable_B", m.available}, {"MemFree_B", m.free},
            {"Cached_B", m.cached}, {"AnonPages_B", m.anon}, {"SwapFree_B", m.swap_free},
            {"swap_free_baseline_B", baseline_.swap_free}, {"swap_free_drop_B", m.swap_free < baseline_.swap_free ? baseline_.swap_free - m.swap_free : 0},
            {"swap_free_drop_tolerance_bytes", swap_tolerance_}, {"system_drop_B", drop(m)}, {"predicted_upper_B", predicted},
            {"budget_B", budget_}, {"margin_B", margin_},
            {"diagnostic", diagnostic_hard_cap_ != 0}, {"diagnostic_hard_cap_B", diagnostic_hard_cap_}};
        e["loaded_models"] = json::array();
        for (const auto & x : owned_) e["loaded_models"].push_back(x.first);
        history_.push_back(e);
        if (log_) log_(e);
    }
    memory checked() {
        auto m = sample_();
        if (!m.available || !m.swap_free) throw std::runtime_error("residency memory sample invalid");
        if (swap_tolerance_ && m.swap_free < 1073741824ULL) {
            event("REFUSE", "", "absolute_swap_free_below_1GiB", m);
            throw std::runtime_error("absolute SwapFree below original 1GiB floor");
        }
        if (m.swap_free < baseline_.swap_free && baseline_.swap_free - m.swap_free > swap_tolerance_) {
            event("REFUSE", "", "system_swap_free_decreased", m);
            throw std::runtime_error("residency refuses possible swap-assisted budget compliance");
        }
        if (m.swap_free < baseline_.swap_free)
            event("SWAP_WARNING", "", "request_swap_free_drop_within_experiment_tolerance", m);
        if (drop(m) > (diagnostic_hard_cap_ ? diagnostic_hard_cap_ : budget_)) {
            event("REFUSE", "", diagnostic_hard_cap_ ? "diagnostic_hard_cap_exceeded" : "observed_system_budget_exceeded", m);
            throw std::runtime_error("residency system MemAvailable drop exceeded active hard limit");
        }
        if (diagnostic_hard_cap_ && drop(m) > budget_)
            event("BUDGET_WARNING", "", "diagnostic_only_not_budget_compliance", m);
        return m;
    }
    void release_locked(const std::string & model, const std::string & reason) {
        if (!owned_.count(model)) return;
        memory m;
        try { m = sample_(); } catch (...) { }
        event("UNLOAD_BEGIN", model, reason, m);
        unload_(model);
        owned_.erase(model);
        try { m = sample_(); } catch (...) { m = {}; }
        event("UNLOAD_END", model, reason, m);
        // Admission must use the observed post-unload memory, not predicted reclaim.
        event("RECLAIM_OBSERVED", model, reason, m);
    }
public:
    manager(uint64_t budget, uint64_t margin, std::map<std::string, profile> profiles,
            std::vector<std::string> order, std::function<memory()> sample,
            std::function<void(const std::string &)> load,
            std::function<void(const std::string &)> unload,
            std::function<void(const json &)> log = {}, uint64_t diagnostic_hard_cap = 0, uint64_t swap_free_drop_tolerance_bytes = 0, uint64_t request_swap_free_baseline_B = 0) :
        budget_(budget), margin_(margin), diagnostic_hard_cap_(diagnostic_hard_cap), profiles_(std::move(profiles)),
        eviction_order_(std::move(order)), sample_(std::move(sample)),
        load_(std::move(load)), unload_(std::move(unload)), log_(std::move(log)) {
        if (!budget || budget > 2500000000ULL || !margin || margin >= budget ||
                !sample_ || !load_ || !unload_) throw std::invalid_argument("invalid residency configuration");
        if (diagnostic_hard_cap_ && (diagnostic_hard_cap_ <= budget_ || diagnostic_hard_cap_ > 4000000000ULL))
            throw std::invalid_argument("diagnostic hard limit must be finite and at most 4GB");
        for (const auto & x : profiles_) {
            if (x.second.resident > x.second.load_peak || x.second.load_peak > budget_)
                throw std::invalid_argument("invalid or infeasible model bound");
        }
        if (swap_free_drop_tolerance_bytes > 268435456ULL)
            throw std::invalid_argument("experiment swap tolerance exceeds authorized256MiB");
        swap_tolerance_ = swap_free_drop_tolerance_bytes;
        baseline_ = sample_();
        if (request_swap_free_baseline_B) baseline_.swap_free = request_swap_free_baseline_B;
        if (!baseline_.available || !baseline_.swap_free) throw std::runtime_error("invalid residency baseline");
    }
    void ensure(const std::string & model) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto p = profiles_.find(model);
        auto m = checked();
        if (diagnostic_hard_cap_) {
            if (p == profiles_.end()) throw std::runtime_error("unknown diagnostic model");
            if (owned_.count(model)) {
                event("REUSE", model, "diagnostic_measured_not_profile_admitted", m);
                return;
            }
            event("LOAD_BEGIN", model, "diagnostic_missing_profile_explicitly_allowed", m);
            owned_[model] = true;
            try {
                load_(model);
                m = checked();
                event("LOAD_END", model, "diagnostic_ready", m);
            } catch (...) {
                release_locked(model, "diagnostic_failed_load_cleanup");
                throw;
            }
            return;
        }
        if (p == profiles_.end() || !p->second.qualified || !p->second.complete_workload || !p->second.load_peak) {
            event("REFUSE", model, "complete_workload_peak_bound_missing", m);
            throw std::runtime_error("complete workload peak bound missing for " + model);
        }
        if (owned_.count(model)) {
            const auto reserve = p->second.load_peak - p->second.resident;
            const auto used = std::max(resident(), drop(m));
            if (reserve > budget_ - margin_ || used > budget_ - margin_ - reserve) {
                event("REFUSE", model, "reuse_workload_reserve_exceeds_budget", m);
                throw std::runtime_error("resident reuse has no workload safety margin");
            }
            event("REUSE", model, "already_loaded_within_budget", m);
            return;
        }
        auto fits = [&] {
            const auto used = std::max(resident(), drop(m));
            return p->second.load_peak <= budget_ - margin_ &&
                used <= budget_ - margin_ - p->second.load_peak;
        };
        for (const auto & victim : eviction_order_) {
            if (fits()) break;
            if (victim != model && owned_.count(victim)) {
                event("EVICT", victim, "before_load_peak_admission", m);
                release_locked(victim, "before_load_peak_admission");
                m = checked();
            }
        }
        if (!fits()) {
            event("REFUSE", model, "predicted_peak_plus_margin_exceeds_budget", m);
            throw std::runtime_error("residency cannot admit model before loading " + model);
        }
        event("LOAD_BEGIN", model, "qualified_peak_admitted", m,
                std::max(resident(), drop(m)) + p->second.load_peak + margin_);
        owned_[model] = true;
        try {
            load_(model);
            m = checked();
            event("LOAD_END", model, "ready", m);
        } catch (...) {
            release_locked(model, "failed_load_cleanup");
            throw;
        }
    }
    void release(const std::string & model, const std::string & reason) {
        std::lock_guard<std::mutex> lock(mutex_);
        release_locked(model, reason);
    }
    void release_all(const std::string & reason) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string failures;
        auto copy = owned_;
        for (const auto & x : copy) {
            try { release_locked(x.first, reason); }
            catch (const std::exception & e) { failures += x.first + ":" + e.what() + ";"; }
        }
        if (!failures.empty()) throw std::runtime_error("residency cleanup incomplete: " + failures);
    }
    json history() {
        std::lock_guard<std::mutex> lock(mutex_);
        return history_;
    }
};
inline void ensure_retrieval(manager & policy, const std::string & model,
        const std::string & embedding, const std::string & reranker, bool exclusive) {
    if (exclusive && model == embedding)
        policy.release(reranker, "exclusive_before_query_embedding");
    if (exclusive && model == reranker)
        policy.release(embedding, "exclusive_before_reranking");
    policy.ensure(model);
}
} // namespace agentic_residency
