#pragma once

// Whole-layer weight streaming for the CPU backend.
//
// Every weight tensor of a computed layer (blk.N.*: attention, FFN and the norms
// between them) is kept out of the normal buffers and read from the model file
// into a small ring of page-aligned slots as the graph reaches that layer. The
// resident set is therefore the non-layer tensors (token_embd, output, the global
// norms) rather than the model.
//
// Why explicit reads rather than letting the page cache do it: the page cache
// decides residency on its own, so the footprint is not ours to control and a
// warm cache hides exactly the traffic the design is trying to bound. A ring we
// own plus explicit reads makes both the footprint and the I/O deterministic.
//
// The graph is cut into groups at the first node that consumes a layer's weights,
// using the scheduler's eval callback; each boundary is a safe point to wait for
// the next layer's data and to hand the finished layer's slot back.
//
// Slots are assigned by position in the current plan, not by layer index. A plan
// is the set of layers one graph computes, which under the Conflayers skip graph
// is an arbitrary subset; with index-modulo assignment two simultaneously live
// layers could land on the same slot.

#include "llama.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct ggml_tensor;

class llama_stream {
public:
    llama_stream();
    ~llama_stream();

    llama_stream(const llama_stream &) = delete;
    llama_stream & operator = (const llama_stream &) = delete;

    // --- load time ---

    // Registers a model file. Returns its index, or -1 on failure. The path is
    // kept for the lifetime of the stream: the reader opens its own descriptor
    // (not a dup of the loader's, because O_DIRECT is a property of the open
    // file description and the loader's descriptor is also used for mmap).
    int32_t add_file(const std::string & path, int64_t size);

    // Registers one tensor to be streamed. `name` carries the layer number; the
    // byte range comes from the loader's weight table. `tensor` is the ggml tensor
    // that will be re-pointed into the ring whenever the plan changes.
    bool add_tensor(int32_t file_idx, int64_t file_off, size_t nbytes, const std::string & name, ggml_tensor * tensor);

    // Computes the per-layer spans, allocates the ring and starts the reader.
    // `mmap_bases` holds the mapping base per file, used as the fallback source
    // when a read fails. `chunk_layers` is how many consecutive layers share one
    // slot's envelope and one sync point; 1 is the original one-layer-per-slot
    // behaviour. Returns false (with a message logged) when the plan is not
    // usable, in which case the caller must not enable streaming.
    bool finalize(int32_t n_layer, int32_t n_slots, enum llama_stream_io io,
                  const std::vector<char *> & mmap_bases, int32_t chunk_layers = 1);

    // Called after loading: drops the streamed ranges from the page cache, since
    // the loader reads the whole mapping while filling the resident tensors.
    void drop_file_cache() const;

    // --- consumers ---
    //
    // A consumer is one context driving the ring. Several consumers share a ring:
    // the slots are a fixed grid (slot = group % n_slots) and the ring holds one
    // sliding window for the whole cohort, so a slot is only refilled once every
    // consumer has moved past what it held. Consumers therefore throttle each
    // other in the same way a single consumer's own progress does, and no slot is
    // ever overwritten while someone still needs it.
    //
    // Returns the id to use with begin_compute/wait_ready/mark_done/end_compute,
    // or LLAMA_STREAM_CONSUMER_NONE when the cohort is full.
    static const int32_t LLAMA_STREAM_CONSUMER_NONE = -1;
    static const size_t  LLAMA_STREAM_MAX_CONSUMERS = 8;
    int32_t attach_consumer();
    void    detach_consumer(int32_t cid);

    // Declares which layers this consumer's next graphs read, ascending. Groups it
    // does not declare are treated as passed once the consumer moves past them, which
    // is what lets the reader release their slots: a skipped group is never marked
    // done, so without a declaration the reader stalls behind it. Call after each
    // graph build, before begin_compute. Every group counts as planned until the
    // first call.
    void set_plan(int32_t cid, const std::vector<int32_t> & layers);

    // Opens this consumer's window for one graph compute. Every graph compute needs
    // one, and the visits a consumer waits for are derived from the window number,
    // so begin/end must bracket exactly the computes of the graph that reads the
    // streamed weights.
    void begin_compute(int32_t cid);

    // Blocks until the group holding `layer` is resident for this consumer's current
    // window. Waiting for a layer also declares that this consumer is finished with
    // everything before it, which is what lets the reader advance over layers the
    // graph does not read.
    void wait_ready(int32_t cid, uint32_t layer);


    // Marks `layer`'s group as consumed by this consumer.
    void mark_done(int32_t cid, uint32_t layer);

    // Closes the window. Declares the whole grid as passed, so the reader may wrap
    // around to the next window.
    void end_compute(int32_t cid);

    // --- tensor placement ---

    // Points a streamed tensor at its place in the ring. Called from the stream
    // buffer type's init_tensor. Returns false for a tensor that is not registered,
    // which the caller reports as a hard error: a tensor in this buffer that the
    // reader will never fill would read uninitialised memory.
    bool map_tensor(const std::string & name, size_t nbytes, void ** data) const;

    // Is this one of the tensors the ring owns? Used by the context to find the
    // layers a graph actually reads, which is what the plan is built from.
    bool is_streamed(const ggml_tensor * tensor) const;

    // The layer a registered tensor belongs to, or -1 when the ring does not own it.
    int32_t layer_of(const ggml_tensor * tensor) const;

    // --- compute time ---

    bool    enabled() const;
    int32_t n_streamed_layers() const;
    int32_t n_slots() const;

    // How many consecutive layers share one slot and one sync point (1 = one layer
    // per slot, i.e. layer granularity; K > 1 is chunk granularity). The context uses
    // this to build one graph boundary per group instead of per layer.
    int32_t chunk_layers() const;

    void get_stats(llama_stream_stats * out) const;
    ggml_backend_buffer_type_t buffer_type();
    void * ring_data() const;
    size_t ring_bytes() const;

    // The byte ranges this stream reads, for one file. Everything outside them is
    // resident, which is what a caller wanting to pin the resident set has to lock:
    // llama_mlock grows from the start of a mapping, so locking "everything below
    // the last resident tensor" would swallow the streamed spans of later layers.
    void get_read_ranges(int32_t file_idx, std::vector<std::pair<int64_t, int64_t>> * out) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// The buffer type that streamed tensors are placed in. Every tensor in it gets
// its data pointer from llama_stream::map_tensor, so it holds no weights itself.
// Each model owns its own buffer type and stream; contexts never share a ring.
ggml_backend_buffer_type_t llama_stream_buffer_type(llama_stream * stream);
