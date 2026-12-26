#pragma once
#include <cstddef>
#include <cctype>
#include <limits>
#include <string>

struct rag_candidate_selection {
    std::size_t index = std::numeric_limits<std::size_t>::max();
    const char * reason = "all_invalid";
};

// PowerServe merge_generation_candidates_v1 uses std::string::size(): UTF-8
// bytes, not tokens or Unicode code points. Whitespace trimming tests validity
// only; the 24-byte threshold and longest-subquery ordering use raw text bytes.
template<class Candidates>
rag_candidate_selection rag_select_generation_candidate(const Candidates & candidates) {
    const auto valid = [](const auto & c) {
        if (!c.success) return false;
        for (unsigned char ch : c.content) if (!std::isspace(ch)) return true;
        return false;
    };
    const auto normal_stop = [](const std::string & s) {
        // EOS / explicit stop correspond to PowerServe "stop". Budget limit
        // corresponds to "length", also accepted by v1, but is NOT EOS.
        return s == "eos" || s == "word" || s == "stop" || s == "length" || s == "limit";
    };
    rag_candidate_selection best;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        if (!valid(candidates[i])) continue;
        if (best.index == std::numeric_limits<std::size_t>::max() ||
            candidates[i].content.size() > candidates[best.index].content.size()) {
            best = {i, "longest_valid_subquery"};
        }
    }
    if (!candidates.empty() && valid(candidates[0])) {
        if (candidates[0].content.size() >= 24 && normal_stop(candidates[0].stop_reason))
            return {0, "original_valid_normal_min24"};
        // Original PowerServe retains C0 when no valid subquery exists even
        // if it is short or has an unrecognized stop. Failed/blank C0 is never
        // promoted to success (required safety adaptation to this DAG).
        if (best.index == std::numeric_limits<std::size_t>::max())
            return {0, "original_only_valid"};
    }
    return best;
}
