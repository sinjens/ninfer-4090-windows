#pragma once

// Product-side adapter from one protocol-neutral generation request to the public Engine. Wire
// adapters normalize before this layer and render IDs, usage, and response events after it.

namespace spdlog {
class logger;
}

#include "ninfer/engine.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ninfer::serve {

struct RequestLifetime;
struct RequestCapacity;

struct GenerationMetrics {
    double prepare_seconds         = 0.0;
    double ttft_seconds            = 0.0;
    double vision_seconds          = 0.0;
    double prefill_seconds         = 0.0;
    double decode_seconds          = 0.0;
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
    ninfer::GenerationEngineTiming engine_timing;

    SpeculativeBackend speculative_backend    = SpeculativeBackend::None;
    std::uint32_t speculative_draft_window    = 0;
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    std::vector<std::uint64_t> speculative_accepted_per_position;
    std::uint32_t speculative_verify_window         = 0;
    std::uint64_t speculative_ngram_draft_tokens    = 0;
    std::uint64_t speculative_ngram_accepted_tokens = 0;
    std::uint64_t speculative_wide_rounds           = 0;
    std::uint32_t prefix_cache_hit_tokens     = 0;
    ninfer::PrefixReusePath prefix_reuse_path = ninfer::PrefixReusePath::Root;
    ninfer::MaterializationDiagnostics materialization;
};

struct GenerationOutcome {
    std::string text;
    std::string reasoning;
    std::vector<ninfer::GeneratedToolCall> tool_calls;
    ninfer::ToolCallParseDiagnostics tool_call_parse;
    int prompt_tokens     = 0;
    int completion_tokens = 0;
    int reasoning_tokens  = 0;
    ninfer::ThinkingBudgetStats thinking;
    ninfer::FinishReason finish_reason = ninfer::FinishReason::OutputLimit;
    std::optional<std::string> matched_stop_string;
    GenerationMetrics metrics;
    // Lane that served the request and the retained session's digest (empty when the lane did
    // not retain it) - the handle a client needs for /slots save operations.
    int id_slot = -1;
    std::string session_digest;
};

struct StreamSink {
    std::function<void(const ninfer::GenerationStart& start)> on_start;
    std::function<void(const ninfer::PromptProgress& progress)> on_progress;
    std::function<void(const ninfer::GenerationTimingObservation& timing)> on_timing;
    std::function<void(const std::string& delta_text)> on_content;
    std::function<void(const std::string& delta_text)> on_reasoning;
    std::function<bool()> is_cancelled;
};

enum class GenerationConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

// Translate Engine request failures into the shared protocol-neutral HTTP error contract.
ApiError request_error_to_api_error(const ninfer::RequestError& exception);

// Preparation ends by synchronously submitting the owning prompt to the Engine FIFO. The returned
// request keeps its ingress/response lifetime reservation until the HTTP response is released and
// is consumed exactly once by run().
struct PreparedRequest {
    // Keeps the Engine alive while the generation exists (declared first: destroyed last). An
    // unload never releases an Engine that a request still holds; see GenerationService::unload.
    std::shared_ptr<ninfer::Engine> engine;
    ninfer::GenerationHandle generation;
    ninfer::ResolvedSamplingParameters sampling;
    double prepare_seconds     = 0.0;
    double acquisition_seconds = 0.0;
    PromptPreparationStats preparation;
    int prompt_tokens    = 0;
    bool enable_thinking = true;
    std::optional<std::uint32_t> thinking_budget;
    std::optional<ninfer::ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::shared_ptr<RequestLifetime> lifetime;
};

class GenerationService {
public:
    // The logger is fork-local: the auto-save-on-eviction listener reports through it, and
    // that line is the only production evidence that eviction spills actually happen.
    explicit GenerationService(ServeOptions options, StartupObserver startup_observer = {},
                               std::shared_ptr<spdlog::logger> logger = {});
    ~GenerationService();
    GenerationService(const GenerationService&)            = delete;
    GenerationService& operator=(const GenerationService&) = delete;

    // Model residency, as llama.cpp's router offers it: unload() releases the Engine and with it all
    // of its device memory (weights, KV, workspaces), so another process can use the GPU; the next
    // request (or load()) builds it again from the artifact and warms it up. unload() refuses while
    // any request holds a lifetime (running, queued or streaming) and never interrupts one.
    enum class UnloadResult : std::uint8_t { Unloaded, AlreadyUnloaded, Busy };
    UnloadResult unload(std::string_view reason);
    void load();
    [[nodiscard]] bool loaded() const;
    // Incremented by every Engine build and every unload: the counters restart from zero (or read
    // zero while unloaded), so consumers of runtime_stats() deltas re-baseline when it changes.
    [[nodiscard]] std::uint64_t engine_epoch() const noexcept { return engine_epoch_.load(); }
    // runtime_stats() and the epoch they belong to, read as one consistent pair.
    struct StatsSnapshot {
        ninfer::RuntimeStats stats;
        std::uint64_t epoch = 0;
    };
    [[nodiscard]] StatsSnapshot stats_snapshot() const;

    [[nodiscard]] const ServeOptions& options() const noexcept { return options_; }

    // Engine owns the once-normalized startup configuration. Serving diagnostics must use this
    // value instead of reinterpreting optional defaults from ServeOptions.
    [[nodiscard]] const ninfer::EngineOptions& engine_options() const { return resolved_options_; }

    // Engine-automatic private long anchors stamped on every prepared prompt; see
    // resolve_automatic_private_anchors. Reported on the boot line and the server_start record.
    [[nodiscard]] std::uint32_t automatic_private_anchors() const noexcept {
        return automatic_private_anchors_;
    }

    [[nodiscard]] ninfer::LoadSummary load_summary() const;

    [[nodiscard]] ninfer::MemorySummary memory_summary() const;

    // Unloaded counts as healthy and available: the next request loads the model.
    [[nodiscard]] bool healthy() const;

    [[nodiscard]] ninfer::RuntimeStats runtime_stats() const;

    [[nodiscard]] bool is_available() const;

    [[nodiscard]] std::size_t active_request_count() const;

    [[nodiscard]] ninfer::MediaCacheSummary media_cache_summary() const;

    [[nodiscard]] ninfer::ModelSamplingDefaults sampling_defaults() const { return sampling_defaults_; }

    [[nodiscard]] ninfer::SlotSaveResult slot_save(std::uint32_t slot, const std::string& path,
                                                   const std::string& expected_digest = {}) {
        return engine()->save_slot(slot, path, expected_digest);
    }

    [[nodiscard]] ninfer::SlotRestoreResult slot_restore(std::uint32_t slot,
                                                         const std::string& path) {
        return engine()->restore_slot(slot, path);
    }

    std::uint32_t slot_erase(std::uint32_t slot, const std::string& expected_digest = {}) {
        return engine()->erase_slot(slot, expected_digest);
    }

    [[nodiscard]] std::vector<ninfer::SlotState> slot_states() const;

    // The slot id space of /slots operations: one slot per private continuation-catalog cell
    // (resolved at Engine construction; at least max_concurrency).
    [[nodiscard]] std::uint32_t slot_count() const {
        const ninfer::EngineOptions& options = resolved_options_;
        return options.context_cache.max_private_continuations.value_or(options.max_concurrency);
    }

    [[nodiscard]] PreparedRequest prepare(const GenerationRequest& req,
                                          GenerationConsumerMode consumer_mode,
                                          ninfer::GenerationObservationOptions observation = {},
                                          std::function<bool()> is_cancelled               = {},
                                          ContextCacheHints context_cache = {}) const;
    [[nodiscard]] int count_prompt_tokens(const GenerationRequest& req,
                                          std::function<bool()> is_cancelled = {}) const;

    // Consumes prepared.generation. A PreparedRequest is single-use.
    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                          std::function<bool()> is_cancelled = {});

    void warmup();

private:
    enum class CacheParticipation : std::uint8_t {
        Disabled,
        ReadWrite,
    };

    enum class DeadlinePolicy : std::uint8_t {
        ClientPendingTimeout,
        UnboundedStartup,
    };

    [[nodiscard]] PreparedRequest
    prepare_impl(const GenerationRequest& req, GenerationConsumerMode consumer_mode,
                 ninfer::GenerationObservationOptions observation,
                 std::function<bool()> is_cancelled, ContextCacheHints context_cache,
                 CacheParticipation cache_participation, DeadlinePolicy deadline_policy) const;
    [[nodiscard]] std::shared_ptr<RequestLifetime>
    acquire_request_lifetime(DeadlinePolicy deadline_policy) const;

    // The loaded Engine, building it first when it is unloaded (blocks for the load).
    [[nodiscard]] std::shared_ptr<ninfer::Engine> engine() const;
    // The loaded Engine or nullptr; never loads.
    [[nodiscard]] std::shared_ptr<ninfer::Engine> engine_if_loaded() const;
    // Builds the Engine; the caller holds load_mutex_. Warms up unless this is the first build
    // (main() runs and reports that warmup itself).
    void build_engine_locked(ninfer::StartupObserver observer, bool warm) const;
    void touch() const noexcept;
    void run_idle_watch();

    ServeOptions options_;
    std::shared_ptr<spdlog::logger> logger_;
    ninfer::EngineOptions engine_template_; // the options every (re)build starts from
    mutable ninfer::EngineOptions resolved_options_;
    mutable ninfer::ModelSamplingDefaults sampling_defaults_;
    mutable ninfer::LoadSummary load_summary_;
    mutable ninfer::MemorySummary memory_summary_;
    mutable std::mutex load_mutex_;   // one build or release at a time
    mutable std::mutex engine_mutex_; // guards the engine_ pointer only (held briefly)
    mutable std::shared_ptr<ninfer::Engine> engine_;
    mutable std::atomic<std::uint64_t> engine_epoch_{0};
    mutable std::chrono::steady_clock::time_point last_load_failure_{}; // guarded by load_mutex_
    mutable std::string last_load_error_;                              // guarded by load_mutex_
    mutable std::atomic<std::int64_t> last_activity_ms_{0};
    std::mutex idle_mutex_;
    std::condition_variable idle_cv_;
    bool idle_stopping_ = false;
    std::thread idle_thread_;
    std::uint32_t automatic_private_anchors_ = 0;
    std::shared_ptr<RequestCapacity> request_capacity_;
};

} // namespace ninfer::serve
