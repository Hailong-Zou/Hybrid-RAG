#include "llama-stream.h"

#include "ggml-backend-impl.h"
#include "llama-impl.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <cerrno>
#include <mutex>
#include <thread>
#include <unordered_map>

#ifndef _WIN32
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>
#endif

namespace {

constexpr int64_t STREAM_PAGE = 4096;

int64_t stream_align_down(int64_t v, int64_t a) { return v - (v % a); }
int64_t stream_align_up  (int64_t v, int64_t a) { return (v + a - 1) / a * a; }

// "blk.12.ffn_gate.weight" -> 12; -1 when the name carries no layer number
int stream_layer_of(const std::string & name) {
    if (name.compare(0, 4, "blk.") != 0) {
        return -1;
    }
    const char * p   = name.c_str() + 4;
    char *       end = nullptr;
    const long   il  = strtol(p, &end, 10);
    if (end == p || il < 0) {
        return -1;
    }
    return (int) il;
}

int64_t stream_now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch()).count();
}

// LLAMA_STREAM_DEBUG=1 traces the plan, every fetch and every wait. The plan dump
// is what catches a wrong slot or a wrong byte offset at a glance; the fetch trace
// shows whether a slot was refilled while the compute still needed it.
bool stream_debug() {
    static const bool enabled = getenv("LLAMA_STREAM_DEBUG") != nullptr;
    return enabled;
}

} // namespace

#ifndef _WIN32

namespace {

// Reads up to `want` bytes at `off` and reports success once `need` bytes have
// arrived. The last span of a model file can end exactly at EOF, so a read whose
// envelope runs past it legitimately comes up short: only the span's own bytes
// have to exist, trailing padding may be missing.
bool stream_pread_enough(int fd, char * buf, size_t want, size_t need, int64_t off) {
    size_t done = 0;
    while (done < want) {
        const ssize_t n = pread(fd, buf + done, want - done, off + (int64_t) done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            break; // EOF
        }
        done += (size_t) n;
        if (done >= need) return true;
    }
    return done >= need;
}

} // namespace

struct llama_stream::impl {
    struct file_t {
        std::string path;
        int64_t     size = 0;
        int         fd   = -1;
    };

    struct tensor_t {
        int32_t      file_idx = -1;
        int64_t      file_off = 0;
        size_t       nbytes   = 0;
        int          layer    = -1;
        int64_t      slot_off = 0; // byte offset of this tensor inside its layer's envelope
        ggml_tensor * tensor  = nullptr;
    };

    // One streamed layer: the file range its weights occupy, and the aligned
    // envelope the read actually asks for (O_DIRECT needs page aligned offsets
    // and lengths; the extra head and tail land in slot padding and are never
    // read by a tensor).
    struct layer_t {
        bool    used     = false;
        int32_t file_idx = -1;
        int64_t lo       = 0; // first byte of the layer's weights
        int64_t hi       = 0; // one past the last
        int64_t env_lo   = 0;
        int64_t env_len  = 0;
        int64_t required = 0; // env_len minus trailing padding
        int32_t slot     = -1; // -1 when the layer is not in the current plan
    };

    // One slot's worth of weights: `chunk` consecutive layers, read as a single
    // page-aligned envelope. chunk == 1 reproduces the original per-layer envelope
    // exactly (one group per layer), so the two are the same code path.
    //
    // Layers of a group are contiguous in the model file, so the envelope is the
    // union of their per-layer envelopes: [min env_lo, max hi) rounded up.
    struct group_t {
        bool    used     = false;
        int32_t file_idx = -1;
        int32_t rep      = -1;   // lowest registered layer; diagnostics only
        int64_t env_lo   = 0;
        int64_t hi       = 0;    // one past the last weight byte in the group
        int64_t env_len  = 0;
        int64_t required = 0;    // env_len minus trailing padding
        int32_t slot     = -1;   // -1 when the group is not in the current plan
    };

    struct slot_t {
        enum state_t { FREE, INFLIGHT, READY, FAILED } state = FREE;
        int32_t  group = -1;    // which group's bytes are here, or are being read in
        uint64_t visit = 0;     // which visit filled it (see cursor below)
    };

    // One context driving the ring. `pass` counts the graph computes it has opened
    // and `done_group` the highest grid group it has finished or passed during the
    // current one, so pass*n_group + done_group is a monotone position in visit units.
    struct consumer_t {
        bool     attached   = false;
        bool     in_window  = false;
        // The pass this consumer last finished, -1 if it has never opened a window.
        // There is ONE shared pass for the whole cohort (impl::cohort_pass): a consumer
        // may only open a window in a pass it has not finished yet. That both keeps
        // every consumer in the same pass and acts as the throttle -- a consumer that
        // finished the current pass waits for the laggards to finish it too, and a
        // consumer that never participated joins at whatever pass the cohort is on.
        uint64_t pass       = 0;  // windows this consumer has opened (its own lap count)
        int32_t  done_group = -1; // highest grid group done OR skipped this window
        std::vector<uint8_t> planned; // per grid group: does this consumer's graph read it

        // done_group is the consumer's position within its pass: it advances through
        // groups the graph skips too, so "done_group" means "never asks for any group
        // <= done_group again this window".
        void advance_skips(int32_t n_group) {
            if (planned.size() != (size_t) n_group) {
                return;
            }
            while (done_group + 1 < n_group && !planned[(size_t) (done_group + 1)]) {
                done_group++;
            }
        }
    };

    std::vector<file_t>   files;
    std::vector<tensor_t> tensors;
    std::unordered_map<const ggml_tensor *, int32_t> tensor_layer;
    std::vector<layer_t>  layers;
    std::vector<group_t>  groups;
    std::vector<slot_t>   slots;
    std::vector<char *>   mmap_bases;

    int32_t             n_layer = 0;
    int32_t             n_group = 0;
    int32_t             n_slots = 3;
    int32_t             chunk   = 1; // layers per slot (see group_t)
    enum llama_stream_io io      = LLAMA_STREAM_IO_DIRECT;
    bool                 layer_io = false; // read a group's layers one pread each (LLAMA_STREAM_LAYER_IO)

    bool prefetch = false;
    int32_t prefetch_depth = 0;

    char * ring        = nullptr;
    size_t slot_stride = 0;

    // Window state, guarded by mtx.
    //
    // Slots are addressed by a global visit index V = pass * n_group + group, which
    // increases by one for every group the reader hands out and never repeats. A
    // waiter asks for a specific V, so "is this the fill I need?" is exact and no
    // epoch stamping is needed: the visit IS the stamp, and the ambiguity the old
    // per-window epoch guarded against (a stale fill of the same group looking like
    // the current one) cannot arise because the two fills have different visits.
    //
    // The reader may hand out visit V only while V - n_slots <= the slowest
    // consumer's position, because that is what the slot it overwrites held. That
    // single rule generalises the old single-consumer watermark (`completed`) to a
    // cohort, and is what makes one ring shareable by several contexts.
    std::vector<consumer_t> consumers;
    uint64_t cursor = 0;      // diagnostics only (the reader is demand-driven now)
    bool     stop   = false;
    bool     failed = false;
    ggml_backend_buffer_type owned_buft {};
    std::vector<std::thread> readers;
    mutable std::mutex      mtx;
    std::condition_variable cv;

    uint64_t slot_reuses = 0;
    std::vector<uint64_t> slot_loads;
    int64_t last_diag_us = 0;
    void report_locked(const char * phase, bool force = false) {
        const int64_t now = stream_now_us();
        if (!force && last_diag_us && now - last_diag_us < 5000000) return;
        last_diag_us = now;
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        const size_t size = slot_stride * (size_t) n_slots;
        if (!ring || !size) return;
        std::vector<unsigned char> pages((size + page - 1) / page);
        const int rc = mincore(ring, size, pages.data());
        size_t resident = 0;
        std::string per_slot;
        if (rc == 0) {
            for (int s = 0; s < n_slots; ++s) {
                size_t bytes = 0;
                for (size_t i = (size_t)s * slot_stride / page;
                     i < (size_t)(s+1) * slot_stride / page; ++i) bytes += (pages[i] & 1) ? page : 0;
                resident += bytes;
                if (s) per_slot += ",";
                per_slot += std::to_string(bytes);
            }
        }
        fprintf(stderr, "RING_SAMPLE phase=%s mono_us=%lld stream=%p base=%p slots=%d allocated=%zu resident=%zu per_slot=%s mincore_rc=%d bytes_read=%llu fetches=%llu waits=%llu io_ms=%.3f wait_ms=%.3f idle_ms=%.3f computes=%d cursor=%llu reuses=%llu failures=%llu effective_io=%d\n",
                phase, (long long)now, (void *)this, (void *)ring, n_slots, size, resident,
                per_slot.c_str(), rc, (unsigned long long)bytes_read, (unsigned long long)fetches,
                (unsigned long long)waits, io_ms, wait_ms, idle_ms, n_computes,
                (unsigned long long)cursor, (unsigned long long)slot_reuses,
                (unsigned long long)read_failures, (int)io);
    }

    uint64_t bytes_read    = 0;
    uint64_t fetches       = 0;
    uint64_t waits         = 0;
    uint64_t read_failures = 0;
    double   io_ms         = 0.0; // reader thread: time inside a fetch
    double   idle_ms       = 0.0; // reader thread: time with nothing it may fetch yet
    double   wait_ms       = 0.0; // decode thread: time blocked in wait_ready
    double   window_ms     = 0.0; // decode thread: time inside begin_compute..end_compute
    int64_t  t_window_us   = 0;
    int      n_computes    = 0; // graph computes so far, for the periodic I/O report

    ~impl() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
            cv.notify_all();
        }
        for (auto & r : readers) {
            if (r.joinable()) {
                r.join();
            }
        }
        report_locked("final", true);
        size_t resident = 0;
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        const size_t size = slot_stride * (size_t) n_slots;
        std::vector<unsigned char> pages((size + page - 1) / page);
        const int rc = ring ? mincore(ring, size, pages.data()) : -1;
        if (rc == 0) { for (unsigned char p : pages) { resident += (p & 1) ? page : 0; } }
        fprintf(stderr, "RING_FINAL stream=%p base=%p slots=%d chunk=%d groups=%d allocated=%zu resident=%zu mincore_rc=%d bytes_read=%llu fetches=%llu waits=%llu io_ms=%.3f wait_ms=%.3f idle_ms=%.3f computes=%d cursor=%llu read_failures=%llu effective_io=%d\n",
                (void *) this, (void *) ring, n_slots, chunk, n_group, size, resident, rc,
                (unsigned long long) bytes_read, (unsigned long long) fetches,
                (unsigned long long) waits, io_ms, wait_ms, idle_ms, n_computes,
                (unsigned long long) cursor, (unsigned long long) read_failures, (int) io);
        // always reported: how many bytes actually left the storage is the number
        // the whole design is budgeted against, so it should not need a debug flag
        LLAMA_LOG_INFO("%s: stream totals: %.1f MiB read in %llu fetches, %llu waits (%.1f ms waiting), "
                       "%llu read failures, %.1f ms of reader time\n",
                       __func__, (double) bytes_read / (1024.0 * 1024.0), (unsigned long long) fetches,
                       (unsigned long long) waits, wait_ms, (unsigned long long) read_failures, io_ms);
        // The pipeline split of the same run: the decode thread's window (waiting vs
        // computing) against the reader thread's (fetching vs idle). Fetching that
        // lands inside the computing half is I/O the compute never paid for.
        LLAMA_LOG_INFO("%s: pipeline: decode window %.1f ms over %d computes = waiting %.1f + computing %.1f; "
                       "reader %.1f ms = fetching %.1f + idle %.1f\n",
                       __func__, window_ms, n_computes, wait_ms, window_ms - wait_ms,
                       io_ms + idle_ms, io_ms, idle_ms);
        for (auto & f : files) {
            if (f.fd >= 0) {
                close(f.fd);
            }
        }
        free(ring);
    }

    // Slots are a fixed grid: slot = group % n_slots, assigned once and never again.
    // That is what lets every tensor keep a constant address for the model's
    // lifetime (no re-pointing, so no need to quiesce the reader around a graph
    // rebuild) and lets several consumers share the ring.
    void assign_slots_locked() {
        for (int32_t g = 0; g < n_group; ++g) {
            groups[(size_t) g].slot = groups[(size_t) g].used ? (g % n_slots) : -1;
        }
    }

    bool any_window_locked() const {
        for (const auto & c : consumers) {
            if (c.attached && c.in_window) {
                return true;
            }
        }
        return false;
    }

    // Is group g read by some consumer that is inside a window? A group nobody reads
    // never has to be fetched, and the reader steps over its visit without touching a
    // slot. Consumers OUTSIDE a window are deliberately not counted: they hold no
    // group, and when they next open a window they join the current cohort pass, so
    // they cannot want the visit being overwritten. Counting them (their plan is stale
    // from the previous window) is what used to park the reader.
    bool needed_any_locked(int32_t g) const {
        if (g < 0 || g >= n_group) {
            return false;
        }
        for (const auto & c : consumers) {
            if (!c.attached || !c.in_window) {
                continue;
            }
            if (c.planned.size() == (size_t) n_group && !c.planned[(size_t) g]) {
                continue;
            }
            return true; // in-window and reads it (or undeclared, assumed to read all)
        }
        return false;
    }

    // called with mtx held: may the reader refill the slot it is pointed at?
    //
    // The reader fills visit V = cursor into slot (V % n_group) % n_slots. That slot
    // currently holds some earlier visit W (a previous lap's group). W may be thrown
    // away once no in-window consumer still needs W's group:
    //   - W is from a finished pass, or nobody plans W's group, or
    //   - every in-window consumer that plans W's group has marked past it
    //     (done_group > W's group). All in-window consumers are in the same cohort
    //     pass, so this is a simple per-consumer check with no cross-consumer waiting:
    //     a consumer that has not reached W's group is simply still using it, and its
    //     own mark_done releases it when it moves on.
    // The lowest group that some in-window consumer still needs next, or -1 if every
    // in-window consumer has finished the current pass. The reader is demand-driven:
    // it always fetches THIS group, which is the laggard's next need, so it can never
    // run ahead of the slowest consumer and a consumer that joins the pass late is
    // still served (the reader has not skipped over its group). This is what makes a
    // shared ring work for consumers that drift -- the 4 decode contexts in the server
    // are driven by independent async jobs and do not stay in lockstep.
    // The smallest (pass, group) visit that some in-window consumer still needs, or
    // UINT64_MAX if none. The reader fetches THIS, which is always the laggard's next
    // need -- so it can never run ahead and a late/慢 consumer is always served.
    uint64_t next_needed_visit_locked() const {
        uint64_t best = UINT64_MAX;
        for (const auto & c : consumers) {
            if (!c.attached || !c.in_window) {
                continue;
            }
            int32_t ng = c.done_group + 1;
            if (c.planned.size() == (size_t) n_group) {
                while (ng < n_group && !c.planned[(size_t) ng]) {
                    ng++;
                }
            }
            if (ng >= n_group) {
                continue;
            }
            best = std::min(best, c.pass * (uint64_t) n_group + (uint64_t) ng);
        }
        return best;
    }

    int32_t next_group_of_locked(const consumer_t & c) const {
        int32_t ng = c.done_group + 1;
        if (c.planned.size() == (size_t) n_group) {
            while (ng < n_group && !c.planned[(size_t) ng]) {
                ng++;
            }
        }
        return ng < n_group ? ng : -1;
    }

    uint64_t prefetch_target_locked() const {
        const uint64_t base = next_needed_visit_locked();
        if (base == UINT64_MAX) {
            return UINT64_MAX;
        }
        const uint64_t depth = prefetch_depth > 0 ? (uint64_t) prefetch_depth : (uint64_t) n_slots;
        const uint64_t limit = base + depth;
        for (uint64_t v = base; v < limit; ++v) {
            const int32_t g = (int32_t) (v % (uint64_t) n_group);
            const int32_t s = groups[(size_t) g].slot;
            if (s < 0) {
                continue;
            }
            const slot_t & sl = slots[(size_t) s];
            if (sl.visit == v) {
                continue; // already resident
            }
            bool needed = false;
            for (const auto & c : consumers) {
                if (!c.attached || !c.in_window) {
                    continue;
                }
                const int32_t ng = next_group_of_locked(c);
                if (ng >= 0 && c.pass * (uint64_t) n_group + (uint64_t) ng == sl.visit) {
                    needed = true;
                    break;
                }
            }
            if (needed) {
                continue;
            }
            return v;
        }
        return UINT64_MAX;
    }

    // called with mtx held: may the reader fetch the group it is pointed at?
    bool can_fetch() const {
        if (failed || n_group <= 0 || !any_window_locked()) {
            return false;
        }
        if (prefetch) {
            return prefetch_target_locked() != UINT64_MAX;
        }
        const uint64_t want = next_needed_visit_locked();
        if (want == UINT64_MAX) {
            return false;
        }
        const int32_t g = (int32_t) (want % (uint64_t) n_group);
        const int32_t s = groups[(size_t) g].slot;
        if (s < 0) {
            return false;
        }
        const slot_t & sl = slots[(size_t) s];
        if (sl.group < 0) {
            return true; // never filled: free
        }
        if (sl.visit == want) {
            return false; // already resident (some consumer is reading it)
        }
        // The slot's content is still in use only while some consumer needs it as its
        // NEXT visit. A consumer that will need it again later (group 2 after group 0,
        // both in the same slot) is not reading it now, so evicting it to serve the
        // laggard's earlier group is correct; it is re-fetched when it is that
        // consumer's turn.
        for (const auto & c : consumers) {
            if (!c.attached || !c.in_window) {
                continue;
            }
            int32_t ng = c.done_group + 1;
            if (c.planned.size() == (size_t) n_group) {
                while (ng < n_group && !c.planned[(size_t) ng]) {
                    ng++;
                }
            }
            if (ng >= n_group) {
                continue;
            }
            if (c.pass * (uint64_t) n_group + (uint64_t) ng == sl.visit) {
                return false; // a consumer needs this visit next
            }
        }
        return true;
    }

    bool read_group(int32_t g, int32_t slot, double * duration) {
        const group_t & G = groups[(size_t) g];
        const file_t & f = files[(size_t) G.file_idx];
        char * dst = ring + (size_t) slot * slot_stride;
        const int64_t t0 = stream_now_us();
        bool ok = false;
        if (layer_io) {
            // Read the group's layers one pread each, at their own offset in the slot.
            // Diagnostic: separates "the ring reads a whole chunk in one go" from "the
            // ring reads layer-by-layer", which have different I/O shapes and can pace
            // the compute differently.
            ok = f.fd >= 0;
            const int32_t lo = g * chunk;
            const int32_t hi = std::min((int32_t) ((g + 1) * chunk), n_layer);
            for (int32_t il = lo; ok && il < hi; ++il) {
                const layer_t & L = layers[(size_t) il];
                if (!L.used) {
                    continue;
                }
                ok = stream_pread_enough(f.fd, dst + (L.env_lo - G.env_lo),
                                         (size_t) L.env_len, (size_t) L.required, L.env_lo);
            }
        } else {
            ok = f.fd >= 0 && stream_pread_enough(f.fd, dst, (size_t)G.env_len, (size_t)G.required, G.env_lo);
        }
        const bool read_failed = !ok;
        if (ok) {
            const int rc = posix_fadvise(f.fd, (off_t)G.env_lo, (off_t)G.env_len, POSIX_FADV_DONTNEED);
            if (rc) LLAMA_LOG_WARN("STREAM_CACHE_ADVICE_ERROR path=%s rc=%d\n", f.path.c_str(), rc);
        } else {
            LLAMA_LOG_WARN("STREAM_READ_FALLBACK group=%d layer=%d path=%s errno=%d mode=mmap\n", g, G.rep, f.path.c_str(), errno);
            const char * base = mmap_bases.size() > (size_t)G.file_idx ? mmap_bases[G.file_idx] : nullptr;
            if (base && f.size - G.env_lo >= G.required) {
                memcpy(dst, base + G.env_lo, (size_t)G.required);
                if (G.env_len > G.required) memset(dst + G.required, 0, (size_t)(G.env_len-G.required));
                ok = true;
            }
        }
        *duration = (stream_now_us()-t0)/1000.0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            bytes_read += ok ? (uint64_t)G.required : 0;
            fetches++;
            read_failures += read_failed;
        }
        return ok;
    }

    // Debug: read each of the group's tensors back out of its slot and compare it
    // with the same bytes in the mapped file. This is the check that separates "the
    // reader put the wrong bytes in the slot" from "the compute read the right
    // bytes from the wrong place".
    //
    // Only ranges the stream itself declared are read back (see keep_mapped): the
    // loader unmaps the head and tail of each mapping once loading is done, so the
    // file header is deliberately not touched here.
    void verify_group(int32_t g, int32_t slot) const {
        const group_t & G = groups[(size_t) g];
        const char * src = mmap_bases.size() > (size_t) G.file_idx ? mmap_bases[(size_t) G.file_idx] : nullptr;
        if (src == nullptr) {
            return;
        }
        const char * slot_p = ring + (size_t) slot * slot_stride;
        for (const auto & t : tensors) {
            if (t.layer / chunk != g) {
                continue;
            }
            const int n = memcmp(slot_p + t.slot_off, src + t.file_off, t.nbytes);
            if (n != 0) {
                LLAMA_LOG_ERROR("%s: group %d (layer %d) tensor %s: slot differs from the file at %lld (offset %d of %zu)\n",
                                __func__, g, t.layer, by_name_rev(t), (long long) t.file_off, n, t.nbytes);
                break;
            }
        }
    }

    // debug helper: the name of a registered tensor
    const char * by_name_rev(const tensor_t & t) const {
        for (const auto & e : by_name) {
            if (&tensors[e.second] == &t) {
                return e.first.c_str();
            }
        }
        return "?";
    }

    void reader_main() {
        std::unique_lock<std::mutex> lk(mtx);
        while (true) {
            const int64_t t_idle = stream_now_us();
            // No skip loop: the reader fetches every visit in the pass, in order. The
            // prefetch bound in can_fetch keeps it from running ahead, and skipped groups
            // are simply fetched and immediately releasable (the release rule in
            // can_fetch sees nobody plans them). Skipping by advancing the cursor without
            // fetching used to strand a consumer that joins the pass later and needs a
            // group whose visit was stepped over -- the cursor is monotone, so it could
            // never be produced again.
            while (!stop && !can_fetch()) {
                static const bool dbg_reader = getenv("RING_DBG") != nullptr;
                if (dbg_reader) {
                    static int64_t last = 0;
                    const int64_t nw = stream_now_us();
                    if (nw - last > 300000) {
                        last = nw;
                        fprintf(stderr, "RING_DBG reader_idle cursor=%llu pass=%llu nslots=%d anywin=%d\n",
                                (unsigned long long) cursor, n_slots,
                                (int) any_window_locked());
                    }
                }
                cv.wait(lk);
            }
            // time the reader spent with nothing it was allowed to fetch: either the
            // slots ahead are all full, or the window has not opened yet. This is the
            // half of the pipeline accounting that io_ms cannot see.
            idle_ms += (stream_now_us() - t_idle) / 1000.0;
            if (stop) {
                return;
            }
            // Demand-driven: fetch the laggard's next needed group, at the current
            // cohort pass. The visit is pass * n_group + group, which uniquely names
            // this fill so a waiter can be exact and two fills are never confused.
            const uint64_t V = prefetch ? prefetch_target_locked() : next_needed_visit_locked();
            if (V == UINT64_MAX) {
                continue; // nothing to fetch (can_fetch was a false positive)
            }
            const int32_t g = (int32_t) (V % (uint64_t) n_group);
            const int32_t s = groups[(size_t) g].slot;
            if (slot_loads[(size_t)s]++ > 0) ++slot_reuses;
            slots[(size_t) s].state = slot_t::INFLIGHT;
            slots[(size_t) s].group = g;
            slots[(size_t) s].visit = V;
            lk.unlock();

            double dt = 0;
            const bool ok = read_group(g, s, &dt);

            lk.lock();
            io_ms += dt;
            slots[(size_t) s].state = ok ? slot_t::READY : slot_t::FAILED;
            if (!ok) failed = true;
            report_locked("reader");
            cv.notify_all();
        }
    }

    std::map<std::string, size_t> by_name;
};

#else // _WIN32

struct llama_stream::impl {
    std::map<std::string, size_t> by_name;
};

#endif // _WIN32

llama_stream::llama_stream() : pimpl(std::make_unique<impl>()) {}
llama_stream::~llama_stream() = default;

#ifndef _WIN32

bool llama_stream::enabled() const {
    return pimpl->ring != nullptr && n_streamed_layers() > 0;
}

int32_t llama_stream::n_streamed_layers() const {
    int32_t n = 0;
    for (const auto & L : pimpl->layers) {
        n += L.used ? 1 : 0;
    }
    return n;
}

int32_t llama_stream::n_slots() const { return pimpl->n_slots; }

int32_t llama_stream::chunk_layers() const { return pimpl->chunk; }

int32_t llama_stream::add_file(const std::string & path, int64_t size) {
    impl::file_t f;
    f.path = path;
    f.size = size;
    pimpl->files.push_back(std::move(f));
    return (int32_t) pimpl->files.size() - 1;
}

bool llama_stream::add_tensor(int32_t file_idx, int64_t file_off, size_t nbytes, const std::string & name,
                              ggml_tensor * tensor) {
    if (file_idx < 0 || (size_t) file_idx >= pimpl->files.size()) {
        LLAMA_LOG_ERROR("%s: bad file index %d for tensor %s\n", __func__, file_idx, name.c_str());
        return false;
    }
    const int il = stream_layer_of(name);
    if (il < 0) {
        LLAMA_LOG_ERROR("%s: tensor %s carries no layer number; only blk.N.* tensors can be streamed\n",
                        __func__, name.c_str());
        return false;
    }
    impl::tensor_t t;
    t.file_idx = file_idx;
    t.file_off = file_off;
    t.nbytes   = nbytes;
    t.layer    = il;
    t.tensor   = tensor;
    pimpl->by_name[name] = pimpl->tensors.size();
    pimpl->tensor_layer[tensor] = il;
    pimpl->tensors.push_back(t);
    return true;
}

bool llama_stream::is_streamed(const ggml_tensor * tensor) const {
    return pimpl->tensor_layer.count(tensor) != 0;
}

int32_t llama_stream::layer_of(const ggml_tensor * tensor) const {
    const auto it = pimpl->tensor_layer.find(tensor);
    return it == pimpl->tensor_layer.end() ? -1 : it->second;
}

bool llama_stream::finalize(int32_t n_layer, int32_t n_slots, enum llama_stream_io io_mode,
                            const std::vector<char *> & mmap_bases, int32_t chunk_layers) {
    if (n_layer <= 0) {
        LLAMA_LOG_ERROR("%s: no layers\n", __func__);
        return false;
    }
    if (chunk_layers < 1) {
        LLAMA_LOG_ERROR("%s: chunk_layers must be >= 1 (got %d)\n", __func__, chunk_layers);
        return false;
    }
    if (io_mode != LLAMA_STREAM_IO_PREAD && io_mode != LLAMA_STREAM_IO_PAGE_CACHE &&
        io_mode != LLAMA_STREAM_IO_DIRECT) {
        LLAMA_LOG_ERROR("%s: unknown io mode %d\n", __func__, (int) io_mode);
        return false;
    }

    pimpl->n_layer    = n_layer;
    pimpl->n_slots    = std::max(2, std::min(n_slots, 64));
    pimpl->chunk      = std::max(1, chunk_layers);
    pimpl->io         = io_mode;
    pimpl->layer_io   = getenv("LLAMA_STREAM_LAYER_IO") != nullptr;
    pimpl->prefetch = getenv("LLAMA_STREAM_PREFETCH") != nullptr;
    if (const char * pd = getenv("LLAMA_STREAM_PREFETCH_DEPTH")) {
        pimpl->prefetch_depth = std::max(0, atoi(pd));
    }
    fprintf(stderr, "RING_PREFETCH_CONFIG enabled=%d depth=%d source=3a5c3aeeb\n",
            (int) pimpl->prefetch, pimpl->prefetch_depth);
    pimpl->mmap_bases = mmap_bases;
    pimpl->layers.assign((size_t) n_layer, impl::layer_t());

    // Per-layer file range. A layer's weights have to be contiguous in one file:
    // the reader issues one read per layer, and a layer split across shards would
    // need a different plan than the one this is written for.
    for (const auto & t : pimpl->tensors) {
        if (t.layer >= n_layer) {
            LLAMA_LOG_ERROR("%s: tensor layer %d is past the model's %d layers\n", __func__, t.layer, n_layer);
            return false;
        }
        impl::layer_t & L = pimpl->layers[(size_t) t.layer];
        if (!L.used) {
            L.used     = true;
            L.file_idx = t.file_idx;
            L.lo       = t.file_off;
            L.hi       = t.file_off + (int64_t) t.nbytes;
        } else {
            if (L.file_idx != t.file_idx) {
                LLAMA_LOG_ERROR("%s: layer %d spans files %d and %d; streaming needs one file per layer\n",
                                __func__, t.layer, L.file_idx, t.file_idx);
                return false;
            }
            L.lo = std::min(L.lo, t.file_off);
            L.hi = std::max(L.hi, t.file_off + (int64_t) t.nbytes);
        }
    }

    // Per-layer envelopes first (page aligned), then their union per group: a group
    // is read as one contiguous span, and a group's layers are contiguous in the file.
    for (int il = 0; il < n_layer; ++il) {
        impl::layer_t & L = pimpl->layers[(size_t) il];
        if (!L.used) {
            continue;
        }
        L.env_lo   = stream_align_down(L.lo, STREAM_PAGE);
        L.env_len  = stream_align_up(L.hi, STREAM_PAGE) - L.env_lo;
        L.required = L.hi - L.env_lo;
    }

    const int32_t n_group = (n_layer + pimpl->chunk - 1) / pimpl->chunk;
    pimpl->groups.assign((size_t) n_group, impl::group_t());
    int32_t n_streamed = 0;
    for (int il = 0; il < n_layer; ++il) {
        const impl::layer_t & L = pimpl->layers[(size_t) il];
        if (!L.used) {
            continue;
        }
        impl::group_t & G = pimpl->groups[(size_t) (il / pimpl->chunk)];
        if (!G.used) {
            G.used     = true;
            G.file_idx = L.file_idx;
            G.rep      = il;
            G.env_lo   = L.env_lo;
            G.hi       = L.hi;
        } else {
            if (G.file_idx != L.file_idx) {
                LLAMA_LOG_ERROR("%s: layers %d and %d share one slot but live in files %d and %d; "
                                "a stream chunk must stay within one file\n",
                                __func__, G.rep, il, G.file_idx, L.file_idx);
                return false;
            }
            if (L.env_lo < G.env_lo) G.env_lo = L.env_lo;
            if (L.hi     > G.hi    ) G.hi     = L.hi;
        }
        n_streamed++;
    }
    if (n_streamed == 0) {
        LLAMA_LOG_ERROR("%s: nothing registered to stream\n", __func__);
        return false;
    }

    int64_t max_env       = 0;
    int32_t n_groups_used = 0;
    for (auto & G : pimpl->groups) {
        if (!G.used) {
            continue;
        }
        G.env_len  = stream_align_up(G.hi, STREAM_PAGE) - G.env_lo;
        G.required = G.hi - G.env_lo;
        max_env    = std::max(max_env, G.env_len);
        n_groups_used++;
    }

    pimpl->slot_stride = (size_t) stream_align_up(max_env, STREAM_PAGE);
    void * ring = nullptr;
    if (posix_memalign(&ring, STREAM_PAGE, pimpl->slot_stride * (size_t) pimpl->n_slots) != 0 || ring == nullptr) {
        LLAMA_LOG_ERROR("%s: cannot allocate %zu bytes for %d slots\n",
                        __func__, pimpl->slot_stride * (size_t) pimpl->n_slots, pimpl->n_slots);
        return false;
    }
    pimpl->ring = (char *) ring;
    pimpl->slots.assign((size_t) pimpl->n_slots, impl::slot_t());
    pimpl->slot_loads.assign((size_t) pimpl->n_slots, 0);

    // Fault the whole ring in now. A fresh anonymous page otherwise faults on the
    // reader's first write to it, i.e. inside the very fetch the compute is waiting
    // on - visible as per_slot=<one slot>,0,0,0 in the first RING_SAMPLE.
    // One store per page is enough; the kernel zeroes the page either way.
    {
        const size_t total = pimpl->slot_stride * (size_t) pimpl->n_slots;
        for (size_t off = 0; off < total; off += (size_t) STREAM_PAGE) {
            pimpl->ring[off] = 0;
        }
    }

    for (auto & t : pimpl->tensors) {
        const impl::group_t & G = pimpl->groups[(size_t) (t.layer / pimpl->chunk)];
        t.slot_off = t.file_off - G.env_lo;
    }

    pimpl->n_group = n_group;
    // slots only: the tensors still have no data pointer, which is what tells the
    // allocator below that they need the stream buffer. The slot of a group is fixed
    // from here on, so a tensor's address never changes again.
    pimpl->assign_slots_locked();

    // Diagnostic: the alignment the compute actually sees. A tensor's data pointer is
    // ring + slot*slot_stride + slot_off, and slot_stride/ring are both page aligned,
    // so the whole question reduces to slot_off = file_off - env_lo. If those offsets
    // are not a multiple of the vector width the CPU backend would fall back to its
    // scalar paths, which is a candidate for the ring's per-layer compute being ~6x
    // the resident path's.
    {
        int a64 = 0, a32 = 0, a16 = 0, a8 = 0, a4 = 0, a2 = 0, a1 = 0;
        for (const auto & t : pimpl->tensors) {
            const size_t o = (size_t) t.slot_off;
            if      (o % 64 == 0) a64++;
            else if (o % 32 == 0) a32++;
            else if (o % 16 == 0) a16++;
            else if (o %  8 == 0) a8++;
            else if (o %  4 == 0) a4++;
            else if (o %  2 == 0) a2++;
            else                  a1++;
        }
        LLAMA_LOG_INFO("%s: slot_off alignment over %zu tensors: 64+=%d 32=%d 16=%d 8=%d 4=%d 2=%d odd=%d; "
                       "ring%%4096=%zu slot_stride=%zu\n",
                       __func__, pimpl->tensors.size(), a64, a32, a16, a8, a4, a2, a1,
                       (size_t) ((uintptr_t) pimpl->ring % 4096), pimpl->slot_stride);
    }

    for (auto & f : pimpl->files) {
        const bool want_direct = io_mode == LLAMA_STREAM_IO_DIRECT;
        f.fd = open(f.path.c_str(), want_direct ? (O_RDONLY | O_DIRECT) : O_RDONLY);
        if (f.fd < 0 && want_direct) {
            LLAMA_LOG_WARN("%s: O_DIRECT unavailable on %s (%s); using buffered reads\n",
                           __func__, f.path.c_str(), strerror(errno));
            f.fd = open(f.path.c_str(), O_RDONLY);
            pimpl->io = LLAMA_STREAM_IO_PREAD;
        }
        if (f.fd < 0) {
            LLAMA_LOG_ERROR("%s: cannot open %s: %s\n", __func__, f.path.c_str(), strerror(errno));
            return false;
        }
    }

    fprintf(stderr, "RING_ALLOC stream=%p base=%p slots=%d chunk=%d groups=%d stride=%zu allocated=%zu effective_io=%d readers=1\n",
            (void *) pimpl.get(), (void *) pimpl->ring, pimpl->n_slots, pimpl->chunk, n_groups_used,
            pimpl->slot_stride, pimpl->slot_stride * (size_t) pimpl->n_slots, (int) pimpl->io);
    LLAMA_LOG_INFO("STREAM_EFFECTIVE_IO requested=%d actual=%d readers=1\n", (int)io_mode, (int)pimpl->io);
    LLAMA_LOG_INFO("%s: streaming %d layers in %d groups of <= %d, %d slots of %.1f MiB (%.1f MiB)\n",
                   __func__, n_streamed, n_groups_used, pimpl->chunk, pimpl->n_slots,
                   (double) pimpl->slot_stride / (1024.0 * 1024.0),
                   (double) (pimpl->slot_stride * (size_t) pimpl->n_slots) / (1024.0 * 1024.0));

    if (stream_debug()) {
        for (size_t i = 0; i < pimpl->files.size(); ++i) {
            const char * base = i < pimpl->mmap_bases.size() ? pimpl->mmap_bases[i] : nullptr;
            char first[5] = {};
            if (base != nullptr) {
                memcpy(first, base, 4);
                // The fallback source has to be the model file itself, and this is the
                // one moment the check can be made: the loader unmaps the header once
                // loading finishes, so a later read of offset 0 would fault.
                if (memcmp(first, "GGUF", 4) != 0) {
                    LLAMA_LOG_ERROR("%s: mapping base for file %zu does not start with GGUF (got %02x %02x %02x %02x)\n",
                                    __func__, i,
                                    (unsigned char) first[0], (unsigned char) first[1],
                                    (unsigned char) first[2], (unsigned char) first[3]);
                }
            }
            LLAMA_LOG_DEBUG("%s: file %zu: %s (%lld bytes), mapping %p starts with %.4s\n",
                            __func__, i, pimpl->files[i].path.c_str(),
                            (long long) pimpl->files[i].size, (const void *) base, first);
        }
        LLAMA_LOG_DEBUG("%s: plan (%zu tensors, slot stride %zu):\n", __func__, pimpl->tensors.size(), pimpl->slot_stride);
        for (const auto & t : pimpl->tensors) {
            const impl::group_t & G = pimpl->groups[(size_t) (t.layer / pimpl->chunk)];
            LLAMA_LOG_DEBUG("%s:   layer %d file_off %lld -> slot %d + %lld (group %d env_lo %lld)\n",
                            __func__, t.layer, (long long) t.file_off, G.slot, (long long) t.slot_off,
                            t.layer / pimpl->chunk, (long long) G.env_lo);
        }
    }

    const char * readers_env = getenv("LLAMA_STREAM_READERS");
    if (readers_env && strcmp(readers_env, "1") != 0) {
        LLAMA_LOG_ERROR("ring A requires LLAMA_STREAM_READERS=1\n");
        return false;
    }
    pimpl->readers.emplace_back([this] { pimpl->reader_main(); });
    return true;
}


void llama_stream::drop_file_cache() const {
    if (pimpl->io == LLAMA_STREAM_IO_DIRECT) {
        return; // these reads never touched the page cache
    }
    for (const auto & G : pimpl->groups) {
        if (!G.used) {
            continue;
        }
        const impl::file_t & f = pimpl->files[(size_t) G.file_idx];
        if (f.fd >= 0) {
            posix_fadvise(f.fd, (off_t) G.env_lo, (off_t) G.env_len, POSIX_FADV_DONTNEED);
        }
    }
}

bool llama_stream::map_tensor(const std::string & name, size_t nbytes, void ** data) const {
    const auto it = pimpl->by_name.find(name);
    if (it == pimpl->by_name.end()) {
        return false;
    }
    const impl::tensor_t & t = pimpl->tensors[it->second];
    if (t.nbytes != nbytes) {
        return false;
    }
    const int32_t s = pimpl->groups[(size_t) (t.layer / pimpl->chunk)].slot;
    if (s < 0) {
        // The layer is not in the plan installed so far. At load time no graph has
        // run yet, so the plan is every registered layer and this cannot happen;
        // returning a pointer into the ring keeps the tensor addressable without
        // claiming a slot it does not have.
        *data = pimpl->ring;
        return true;
    }
    *data = pimpl->ring + (size_t) s * pimpl->slot_stride + t.slot_off;
    return true;
}

void llama_stream::set_plan(int32_t cid, const std::vector<int32_t> & layers) {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    if (cid < 0 || (size_t) cid >= pimpl->consumers.size()) {
        return;
    }
    auto & c = pimpl->consumers[(size_t) cid];
    c.planned.assign((size_t) pimpl->n_group, 0);
    for (int32_t il : layers) {
        if (il < 0 || il >= pimpl->n_layer) {
            continue;
        }
        const int32_t g = il / pimpl->chunk;
        if (g >= 0 && g < pimpl->n_group) {
            c.planned[(size_t) g] = 1;
        }
    }
}

void llama_stream::begin_compute(int32_t cid) {
    std::unique_lock<std::mutex> lk(pimpl->mtx);
    if (cid < 0 || (size_t) cid >= pimpl->consumers.size()) {
        return;
    }
    auto & c = pimpl->consumers[(size_t) cid];
    if (c.in_window) {
        throw std::runtime_error("ring window already active for this consumer");
    }
    // No barrier: a consumer opens its own window, numbered by its own pass counter.
    // The reader serves the laggard's needs on demand, so consumers are free to drift
    // -- exactly what the server's four independent decode jobs do.
    bool others_open = false;
    for (size_t i = 0; i < pimpl->consumers.size(); ++i) {
        if (i != (size_t) cid && pimpl->consumers[i].attached && pimpl->consumers[i].in_window) {
            others_open = true;
            break;
        }
    }
    c.pass++;
    c.in_window  = true;
    c.done_group = -1;
    if (c.planned.size() != (size_t) pimpl->n_group) {
        c.planned.assign((size_t) pimpl->n_group, 1); // undeclared: assume it reads all
    }
    c.advance_skips(pimpl->n_group); // position starts just before the first needed group
    pimpl->failed = false;
    static const bool dbg_begin = getenv("RING_DBG") != nullptr;
    if (dbg_begin) {
        fprintf(stderr, "RING_DBG begin cid=%d pass=%llu cursor=%llu\n",
                cid, (unsigned long long) c.pass, (unsigned long long) pimpl->cursor);
    }
    if (!others_open) {
        pimpl->t_window_us = stream_now_us();
    }
    pimpl->cv.notify_all();
}

void llama_stream::wait_ready(int32_t cid, uint32_t layer) {
    const int32_t il = (int32_t) layer;
    if (il < 0 || il >= pimpl->n_layer || pimpl->ring == nullptr) {
        return;
    }
    std::unique_lock<std::mutex> lk(pimpl->mtx);
    if (cid < 0 || (size_t) cid >= pimpl->consumers.size()) {
        return;
    }
    const uint64_t pass = pimpl->consumers[(size_t) cid].pass;
    const int32_t g = il / pimpl->chunk;
    const int32_t s = pimpl->groups[(size_t) g].slot;
    if (s < 0) {
        return; // the group holds no registered tensor, so nothing to wait for
    }
    // NOTE: waiting for g must NOT advance this consumer's progress. The scheduler
    // asks for boundary b_g *before* computing the group that reads layer g-1's
    // weights (the mark for g-1 only arrives at the group's end), so "waiting for g
    // means g-1 is done" is false and would let the reader overwrite a group that is
    // about to be read. Progress moves in mark_done and end_compute only.
    const uint64_t want = pass * (uint64_t) pimpl->n_group + (uint64_t) g;
    const auto ready = [&] {
        const impl::slot_t & sl = pimpl->slots[(size_t) s];
        return sl.visit == want && sl.state == impl::slot_t::READY;
    };
    if (!ready()) {
        if (stream_debug()) {
            const impl::slot_t & sl = pimpl->slots[(size_t) s];
            LLAMA_LOG_DEBUG("%s: consumer %d layer %u (group %d) wants visit %llu, slot %d holds group %d visit %llu state %d -> waiting\n",
                            __func__, cid, layer, g, (unsigned long long) want, s, sl.group,
                            (unsigned long long) sl.visit, (int) sl.state);
        }
        pimpl->waits++;
        static const bool dbg_wait = getenv("RING_DBG") != nullptr;
        if (dbg_wait) {
            fprintf(stderr, "RING_DBG wait cid=%d g=%d want=%llu cursor=%llu pass=%llu nslots=%d\n",
                    cid, g, (unsigned long long) want, (unsigned long long) pimpl->cursor,
                    pimpl->n_slots);
        }
        const int64_t t0 = stream_now_us();
        static const bool dbg_wait2 = getenv("RING_DBG") != nullptr;
        while (!ready() && !pimpl->failed && !pimpl->stop) {
            pimpl->cv.wait_for(lk, std::chrono::milliseconds(1000));
            if (dbg_wait2) {
                const impl::slot_t & sl = pimpl->slots[(size_t) s];
                {
                    std::string cs;
                    for (const auto & cc : pimpl->consumers) {
                        if (!cc.attached) { cs += "-, "; continue; }
                        cs += std::to_string(cc.in_window ? 1 : 0);
                        cs += ":";
                        cs += std::to_string(cc.done_group);
                        cs += " "; // done_group; no pass per consumer any more
                    }
                    fprintf(stderr, "RING_DBG wait_still cid=%d g=%d want=%llu slot=%d sv=%llu sg=%d st=%d ready=%d cursor=%llu pass=%llu [%s]\n",
                            cid, g, (unsigned long long) want, s, (unsigned long long) sl.visit, sl.group, (int) sl.state,
                            (int) ready(), (unsigned long long) pimpl->cursor, cs.c_str());
                }
            }
        }
        if (!ready()) {
            throw std::runtime_error("ring weight read failed");
        }
        pimpl->wait_ms += (stream_now_us() - t0) / 1000.0;
    }
    if (stream_debug()) {
        // the bytes the compute is about to read: if they do not match the file,
        // the slot was refilled under it
        pimpl->verify_group(g, s);
    }
}

void llama_stream::mark_done(int32_t cid, uint32_t layer) {
    const int32_t il = (int32_t) layer;
    if (il < 0 || il >= pimpl->n_layer || pimpl->ring == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    if (cid < 0 || (size_t) cid >= pimpl->consumers.size()) {
        return;
    }
    const int32_t g = il / pimpl->chunk;
    if (pimpl->groups[(size_t) g].slot < 0) {
        return;
    }
    // Group atomic: this declares the whole group finished, which is what the caller
    // does when it marks at a group boundary. A caller that marks layer by layer
    // inside one group is over-declaring and must not do it -- with two or more
    // consumers the min-gate masks that, with one it would free a live slot.
    auto & c = pimpl->consumers[(size_t) cid];
    if (g > c.done_group) {
        c.done_group = g;
        c.advance_skips(pimpl->n_group);
    }
    static const bool dbg_done = getenv("RING_DBG") != nullptr;
    if (dbg_done) {
        fprintf(stderr, "RING_DBG done cid=%d g=%d cursor=%llu pass=%llu\n",
                cid, g, (unsigned long long) pimpl->cursor);
    }
    pimpl->cv.notify_all();
}

void llama_stream::end_compute(int32_t cid) {
    std::unique_lock<std::mutex> lk(pimpl->mtx);
    if (cid < 0 || (size_t) cid >= pimpl->consumers.size()) {
        return;
    }
    auto & c = pimpl->consumers[(size_t) cid];
    const bool was_open = c.in_window;
    c.in_window = false;
    if (was_open) {
        // every group is behind this consumer now, so the reader may wrap to the next
        // pass without waiting for it to walk the groups it never reads
        c.done_group = pimpl->n_group - 1;
    }
    pimpl->cv.notify_all();

    bool others_open = false;
    for (size_t i = 0; i < pimpl->consumers.size(); ++i) {
        if (i != (size_t) cid && pimpl->consumers[i].attached && pimpl->consumers[i].in_window) {
            others_open = true;
            break;
        }
    }
    // let an in-flight read finish, so a caller that is about to tear the ring down
    // does not race the reader
    pimpl->cv.wait(lk, [this] {
        for (const auto & s : pimpl->slots) {
            if (s.state == impl::slot_t::INFLIGHT) {
                return false;
            }
        }
        return true;
    });

    if (!was_open) {
        return;
    }
    if (!others_open && pimpl->t_window_us != 0) {
        pimpl->window_ms += (stream_now_us() - pimpl->t_window_us) / 1000.0;
        pimpl->t_window_us = 0;
    }

    // a running view of how much the storage is actually being asked for: this is
    // the number the whole design is budgeted against, and it is the first thing
    // to look at when the measured speed does not match bytes/bandwidth
    if (++pimpl->n_computes % 32 == 0) {
        LLAMA_LOG_INFO("%s: after %d graph computes: %.1f MiB read in %llu fetches (%.1f MiB/compute), "
                       "%llu waits totalling %.1f ms\n",
                       __func__, pimpl->n_computes, (double)pimpl->bytes_read / (1024.0*1024.0),
                       (unsigned long long)pimpl->fetches,
                       (double)pimpl->bytes_read / (1024.0*1024.0) / pimpl->n_computes,
                       (unsigned long long)pimpl->waits, pimpl->wait_ms);
    }
}

void llama_stream::get_stats(llama_stream_stats * out) const {
    if (out == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    out->allocated_bytes = pimpl->slot_stride * pimpl->n_slots;
    out->bytes_read         = pimpl->bytes_read;
    out->fetches            = pimpl->fetches;
    out->waits              = pimpl->waits;
    out->read_failures      = pimpl->read_failures;
    out->io_ms              = pimpl->io_ms;
    out->wait_ms            = pimpl->wait_ms;
    out->n_resident_layers  = 0; // every layer streams; kept for the stats layout
    out->n_streamed_layers  = n_streamed_layers();
    out->n_slots            = pimpl->n_slots;
}

void llama_stream::get_read_ranges(int32_t file_idx, std::vector<std::pair<int64_t, int64_t>> * out) const {
    if (out == nullptr) {
        return;
    }
    out->clear();
    for (const auto & G : pimpl->groups) {
        if (G.used && G.file_idx == file_idx) {
            out->emplace_back(G.env_lo, G.env_lo + G.env_len);
        }
    }
    std::sort(out->begin(), out->end());
}

int32_t llama_stream::attach_consumer() {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    // No alignment needed: a late joiner opens its first window in the current cohort
    // pass (last_pass == -1 passes the barrier), so it never wants a visit the reader
    // has already handed out.
    auto make = [&](impl::consumer_t & c) {
        c = impl::consumer_t();
        c.attached = true;
    };
    for (size_t i = 0; i < pimpl->consumers.size(); ++i) {
        if (!pimpl->consumers[i].attached) {
            make(pimpl->consumers[i]);
            return (int32_t) i;
        }
    }
    if (pimpl->consumers.size() >= LLAMA_STREAM_MAX_CONSUMERS) {
        return LLAMA_STREAM_CONSUMER_NONE;
    }
    pimpl->consumers.push_back(impl::consumer_t());
    make(pimpl->consumers.back());
    return (int32_t) pimpl->consumers.size() - 1;
}

void llama_stream::detach_consumer(int32_t cid) {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    if (cid < 0 || (size_t) cid >= pimpl->consumers.size()) {
        return;
    }
    // Freeing the entry also drops this consumer out of the reader's pacing gate;
    // leaving it in would stall every other consumer forever.
    pimpl->consumers[(size_t) cid] = impl::consumer_t();
    pimpl->cv.notify_all();
}

#else // _WIN32

// Weight streaming needs pread/O_DIRECT/posix_madvise, none of which this engine
// has a Windows path for. Everything compiles and reports itself unavailable, so
// a caller leaves the weights on the normal loading path.
bool llama_stream::enabled() const { return false; }

int32_t llama_stream::n_streamed_layers() const { return 0; }

int32_t llama_stream::n_slots() const { return 0; }

int32_t llama_stream::chunk_layers() const { return 1; }

int32_t llama_stream::add_file(const std::string &, int64_t) { return -1; }

bool llama_stream::add_tensor(int32_t, int64_t, size_t, const std::string &, ggml_tensor *) { return false; }

bool llama_stream::is_streamed(const ggml_tensor *) const { return false; }

int32_t llama_stream::layer_of(const ggml_tensor *) const { return -1; }

bool llama_stream::finalize(int32_t, int32_t, enum llama_stream_io, const std::vector<char *> &, int32_t) {
    LLAMA_LOG_WARN("%s: weight streaming is not implemented on Windows\n", __func__);
    return false;
}

void llama_stream::drop_file_cache() const {}

bool llama_stream::map_tensor(const std::string &, size_t, void **) const { return false; }

void llama_stream::begin_compute(int32_t) {}

void llama_stream::wait_ready(int32_t, uint32_t) {}

void llama_stream::mark_done(int32_t, uint32_t) {}

void llama_stream::end_compute(int32_t) {}

void llama_stream::get_stats(llama_stream_stats * out) const {
    if (out != nullptr) {
        *out = llama_stream_stats{};
    }
}

void llama_stream::get_read_ranges(int32_t, std::vector<std::pair<int64_t, int64_t>> * out) const {
    if (out != nullptr) {
        out->clear();
    }
}

int32_t llama_stream::attach_consumer() { return LLAMA_STREAM_CONSUMER_NONE; }

void llama_stream::detach_consumer(int32_t) {}

#endif // _WIN32

// ---------------------------------------------------------------------------
// buffer type
//
// Tensors routed here own no storage: their data pointer is resolved into the
// ring by llama_stream::map_tensor when the context allocator initialises them,
// and the reader fills the ring as the graph reaches each layer.
// ---------------------------------------------------------------------------

namespace {



size_t stream_buft_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * tensor) {
    return ggml_nbytes(tensor);
}

struct stream_layout_arena {
    void * base;
    size_t size;
};

size_t stream_buft_alignment(ggml_backend_buffer_type_t) { return (size_t) STREAM_PAGE; }

size_t stream_buft_max_size(ggml_backend_buffer_type_t) { return SIZE_MAX; }

bool stream_buft_is_host(ggml_backend_buffer_type_t) { return true; }

void stream_buf_free(ggml_backend_buffer_t buffer) {
    auto * arena = static_cast<stream_layout_arena *>(buffer->context);
    munmap(arena->base, arena->size);
    delete arena;
}

void * stream_buf_base(ggml_backend_buffer_t buffer) { return static_cast<stream_layout_arena *>(buffer->context)->base; }

enum ggml_status stream_buf_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    auto * owner = static_cast<llama_stream *>(buffer->buft->context);
    if (owner == nullptr) {
        LLAMA_LOG_ERROR("%s: no stream is bound to the stream buffer type\n", __func__);
        return GGML_STATUS_FAILED;
    }
    void * data = nullptr;
    if (!owner->map_tensor(std::string(ggml_get_name(tensor)), ggml_nbytes(tensor), &data)) {
        LLAMA_LOG_ERROR("%s: tensor %s is in the stream buffer but not in the plan\n",
                        __func__, ggml_get_name(tensor));
        return GGML_STATUS_FAILED;
    }
    tensor->data  = data;
    tensor->extra = nullptr; // never repacked: the bytes are the file's own
    return GGML_STATUS_SUCCESS;
}

void stream_buf_memset_tensor(ggml_backend_buffer_t, struct ggml_tensor * tensor, uint8_t value,
                              size_t offset, size_t size) {
    memset((char *) tensor->data + offset, value, size);
}

void stream_buf_set_tensor(ggml_backend_buffer_t, struct ggml_tensor *, const void *, size_t, size_t) {
    // The loader offers the file's bytes for every tensor while it fills the
    // resident ones. Taking them would copy the whole streamed set into the ring
    // at load, which is exactly the traffic this design exists to avoid: the
    // reader fills the ring on demand instead.
}

void stream_buf_get_tensor(ggml_backend_buffer_t, const struct ggml_tensor * tensor, void * data,
                           size_t offset, size_t size) {
    memcpy(data, (const char *) tensor->data + offset, size);
}

void stream_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * owner = static_cast<llama_stream *>(buffer->buft->context);
    memset(owner->ring_data(), value, owner->ring_bytes());
}

ggml_backend_buffer_t stream_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // Reserve allocator layout addresses, not another resident weight copy.
    // init_tensor redirects every weight to its real ring slot before use.
    if (size > SIZE_MAX - (size_t) STREAM_PAGE) return nullptr;
    const size_t reserve = std::max<size_t>(size, (size_t) STREAM_PAGE);
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
    flags |= MAP_NORESERVE;
#endif
    void * base = mmap(nullptr, reserve, PROT_NONE, flags, -1, 0);
    if (base == MAP_FAILED) return nullptr;
    auto * arena = new (std::nothrow) stream_layout_arena {base, reserve};
    if (!arena) { munmap(base, reserve); return nullptr; }
    LLAMA_LOG_INFO("STREAM_LAYOUT_ARENA: logical_bytes=%zu virtual_only=1 ring_bytes=%zu\n",
                   size, static_cast<llama_stream *>(buft->context)->ring_bytes());
    ggml_backend_buffer_i iface = {
        /* .free_buffer   = */ stream_buf_free,
        /* .get_base      = */ stream_buf_base,
        /* .init_tensor   = */ stream_buf_init_tensor,
        /* .memset_tensor = */ stream_buf_memset_tensor,
        /* .set_tensor    = */ stream_buf_set_tensor,
        /* .get_tensor    = */ stream_buf_get_tensor,
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ stream_buf_clear,
        /* .reset         = */ nullptr,
    };
    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft, iface, arena, size);
    if (buffer == nullptr) {
        munmap(base, reserve);
        delete arena;
    }
    return buffer;
}

const char * stream_buft_name(ggml_backend_buffer_type_t) { return "CPU_STREAM"; }

} // namespace

ggml_backend_buffer_type_t llama_stream::buffer_type() {
    auto & buft = pimpl->owned_buft;
    if (!buft.context) {
        buft = {{stream_buft_name, stream_buft_alloc_buffer, stream_buft_alignment,
                 stream_buft_max_size, stream_buft_alloc_size, stream_buft_is_host},
                ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), this};
    }
    return &buft;
}

ggml_backend_buffer_type_t llama_stream_buffer_type(llama_stream * stream) {
    return stream ? stream->buffer_type() : nullptr;
}

void * llama_stream::ring_data() const { return pimpl->ring; }
size_t llama_stream::ring_bytes() const { return pimpl->slot_stride * pimpl->n_slots; }
