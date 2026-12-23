// Public interface of the Muse-Glimmer-1.5-30B inference engine (Metal, Apple silicon).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mg {

class GGUF;

struct EngineOptions {
    int max_ctx = 262144;      // hard limit on context length (tokens)
    int batch = 4096;          // prompt-processing batch size (tokens per GPU pass)
    int draft = 31;            // generation: max candidate tokens verified per pass (0..31; 0 = off)
    std::string draft_model;   // optional GGUF of the model's DFlash drafter (Muse-Glimmer-1.5-30B-dflash-*.gguf)
    int keep_wired_s = 1800;   // keep GPU memory wired this long after the last request (0 = never unwire)
    int keep_warm_s = 600;     // keep the GPU out of its idle power state this long after the last request
                               // (a ~20 us workload every 100 ms; 0 = off)
    bool low_mem = false;      // skip persistent INT8 prefill weights (~25 GB saved; on-the-fly INT8 prefill)
    bool precise = false;      // process prompts at full precision (FP16) instead of with INT8 weights; no INT8 copies are kept
    bool kv8 = false;          // store attention KV caches in INT8: half the memory per token of context, slightly less accurate
    int kv_sessions = 3;       // stashed KV sessions kept in RAM for instant switch-back on side requests (0 = off)
    bool verbose = false;
};

struct EngineTimings {
    double prompt_ms = 0;      // wall time spent in the last set_prompt()
    int prompt_tokens = 0;     // tokens actually evaluated by the last set_prompt()
    int prompt_cached = 0;     // tokens reused from the cache by the last set_prompt()
};

// The engine holds exactly one sequence.  It is NOT thread-safe: callers serialize access.
class Engine {
public:
    static std::unique_ptr<Engine> create(const GGUF & gguf, const EngineOptions & opt);   // throws std::runtime_error
    virtual ~Engine() = default;

    virtual int n_vocab() const = 0;   // number of logits (unpadded vocabulary)
    virtual int max_ctx() const = 0;
    virtual int n_embd() const = 0;    // width of an input embedding

    // Image input.  A prompt may contain image tokens: image_token(image, row) stands for row `row` of the image
    // embedding (see vision.h) that was registered with set_image().  The prompt cache compares these ids like any
    // other token, so an id must never be reused for different content.  Rows of an image must appear in order;
    // each row takes one sequence position, like a text token.
    static const int kMaxImages = 262144, kMaxImageRows = 8192;
    static int32_t image_token(int image, int row) { return -1 - (image * kMaxImageRows + row); }
    static bool is_image_token(int32_t t) { return t < 0; }
    virtual void set_image(int image, int nx, int ny, std::vector<float> rows) = 0;   // nx * ny rows of n_embd() floats
    virtual void drop_image(int image) = 0;                  // tokens of the image must not be evaluated after this

    // Make the model state correspond to exactly `tokens` (must be non-empty), reusing the longest
    // prefix shared with the current state.  `progress(done, total)` is called between batches with
    // the number of tokens evaluated so far; returning false aborts (the state stays valid, shorter).
    // Returns false if aborted.  On success logits() is the distribution of the next token.
    virtual bool set_prompt(const std::vector<int32_t> & tokens,
                            const std::function<bool(int done, int total)> & progress = nullptr) = 0;

    // Append one token to the sequence and evaluate it; logits() then predicts the following token.
    virtual void append(int32_t token) = 0;

    // n_vocab() floats, valid until the next set_prompt()/append()/reset().
    virtual const float * logits() = 0;

    virtual int n_ctx_used() const = 0;       // tokens currently in the sequence
    virtual const std::vector<int32_t> & tokens() const = 0;
    virtual void reset() = 0;
    virtual EngineTimings timings() const = 0;
};

}  // namespace mg
