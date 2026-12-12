#include "serve/generation_service.h"

#include "product/media_acquire/acquire.h"
#include <spdlog/logger.h>
#include "serve/translate.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

ApiError request_error_to_api_error(const ninfer::RequestError& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninfer::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        break;
    case ninfer::RequestErrorKind::ThinkingBudgetCapacityInsufficient:
        error.param.clear();
        error.status = 400;
        error.code   = "thinking_budget_capacity_insufficient";
        break;
    case ninfer::RequestErrorKind::MediaBudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::RequestErrorKind::InvalidMedia:
        error.status = 400;
        error.code   = "invalid_media";
        break;
    case ninfer::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case ninfer::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::RequestErrorKind::Cancelled:
        error.param.clear();
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case ninfer::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    }
    return error;
}

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const ninfer::product::media_acquire::Error& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninfer::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception, const char* code) {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during media preparation";
    throw ApiException(std::move(error));
}

ninfer::OwnedMedia acquire_media(const ContentPart& part, Clock::time_point deadline,
                                 const std::function<bool()>& is_cancelled,
                                 std::size_t& remaining_bytes) {
    if (remaining_bytes == 0) {
        throw_media_error(ninfer::product::media_acquire::Error(
            ninfer::product::media_acquire::ErrorKind::BudgetExceeded,
            "request media exceeds aggregate byte limit"));
    }
    ninfer::product::media_acquire::Policy policy;
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> source_bytes;
    try {
        source_bytes = ninfer::product::media_acquire::acquire_bytes(part.source, policy);
    } catch (const ninfer::product::media_acquire::Error& exception) {
        throw_media_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_media");
    }

    remaining_bytes -= source_bytes.size();
    ninfer::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? ninfer::MediaKind::Image : ninfer::MediaKind::Video;
    media.media_type = part.source.media_type;
    switch (part.source.kind) {
    case ninfer::product::media_acquire::SourceKind::Path:
    case ninfer::product::media_acquire::SourceKind::Url:
        media.source_name = part.source.value;
        break;
    case ninfer::product::media_acquire::SourceKind::Data:
        media.source_name = "inline-data";
        break;
    case ninfer::product::media_acquire::SourceKind::Bytes:
        media.source_name = "inline-bytes";
        break;
    }
    media.bytes               = std::move(source_bytes);
    media.image_resize_policy = part.image_resize_policy;
    return media;
}

[[noreturn]] void throw_request_error(const ninfer::RequestError& exception) {
    throw ApiException(request_error_to_api_error(exception));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

class ServiceOutputSink final : public ninfer::OutputSink {
public:
    explicit ServiceOutputSink(const StreamSink& sink) : sink_(&sink) {}

    void start(ninfer::GenerationStart start) override {
        if (sink_->on_start) { sink_->on_start(start); }
    }

    void progress(ninfer::PromptProgress progress) override {
        if (sink_->on_progress) { sink_->on_progress(progress); }
    }

    void timing(ninfer::GenerationTimingObservation timing) override {
        if (sink_->on_timing) { sink_->on_timing(timing); }
    }

    void publish(ninfer::OutputDelta delta) override {
        if (delta.text.empty()) { return; }
        if (delta.channel == ninfer::OutputChannel::Reasoning) {
            if (sink_->on_reasoning) { sink_->on_reasoning(delta.text); }
        } else {
            if (sink_->on_content) { sink_->on_content(delta.text); }
        }
    }

private:
    const StreamSink* sink_ = nullptr;
};

} // namespace

GenerationService::GenerationService(ServeOptions options, StartupObserver startup_observer,
                                     std::shared_ptr<spdlog::logger> logger)
    : options_(std::move(options)), logger_(std::move(logger)) {
    ninfer::EngineOptions engine_options;
    engine_options.artifact_path            = options_.artifact_path;
    engine_options.chat_template_path       = options_.chat_template_path;
    engine_options.device                   = options_.device;
    engine_options.max_context              = options_.max_context;
    engine_options.kv_capacity              = options_.kv_capacity;
    engine_options.max_concurrency          = options_.max_concurrency;
    engine_options.max_pending_requests     = options_.max_pending_requests;
    engine_options.pending_timeout_ms       = options_.pending_timeout_ms;
    engine_options.prefill_chunk            = options_.prefill_chunk;
    engine_options.decode_rounds_per_prefill = options_.decode_rounds_per_prefill;
    engine_options.turn_checkpoint_ring     = options_.turn_checkpoint_ring;
    engine_options.auto_save_evicted        = options_.auto_save_evicted;
    if (options_.auto_save_evicted) {
        engine_options.auto_save_listener = [logger = logger_](
                                                const ninfer::SlotAutoSaveEvent& event) {
            if (!logger) { return; }
            if (event.skipped_behind_tokens) {
                logger->info("{}", "slot auto-save SKIPPED file=" + event.path +
                                       " n_spill=" + std::to_string(event.tokens) +
                                       " n_file=" + std::to_string(*event.skipped_behind_tokens) +
                                       " (a deeper snapshot already holds this file)");
            } else if (event.error.empty()) {
                logger->info("{}", "slot auto-save file=" + event.path +
                                       " n_saved=" + std::to_string(event.tokens) +
                                       " bytes=" + std::to_string(event.bytes));
            } else {
                logger->warn("{}",
                             "slot auto-save FAILED file=" + event.path + ": " + event.error);
            }
        };
    }
    engine_options.kv_cache                 = options_.kv_cache;
    engine_options.kv_host                  = options_.kv_host;
    engine_options.kv_host_cache_blocks     = options_.kv_host_cache_blocks;
    engine_options.kv_host_stage_blocks     = options_.kv_host_stage_blocks;
    engine_options.enable_vision            = options_.enable_vision;
    engine_options.vision_max_tokens        = options_.vision_max_tokens;
    engine_options.use_cuda_graph           = options_.use_cuda_graph;
    engine_options.speculative              = options_.speculative;
    engine_options.context_cache            = options_.context_cache;
    engine_options.context_cost.preset_path = options_.context_cost_presets;
    engine_options.media_cache_bytes        = options_.media_cache_bytes;
    engine_options.media_live_bytes         = options_.media_live_bytes;
    engine_options.media_preprocess_threads = options_.media_preprocess_threads;
    engine_template_ = std::move(engine_options);
    {
        const std::lock_guard load_lock(load_mutex_);
        build_engine_locked(std::move(startup_observer), false);
    }
    automatic_private_anchors_ =
        resolve_automatic_private_anchors(options_, resolved_options_.context_cache);
    request_capacity_ = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests);
    touch();
    if (options_.sleep_idle_seconds != 0) {
        idle_thread_ = std::thread([this] { run_idle_watch(); });
    }
}

GenerationService::~GenerationService() {
    {
        const std::lock_guard lock(idle_mutex_);
        idle_stopping_ = true;
    }
    idle_cv_.notify_all();
    if (idle_thread_.joinable()) { idle_thread_.join(); }
}

void GenerationService::touch() const noexcept {
    last_activity_ms_.store(std::chrono::duration_cast<std::chrono::milliseconds>(
                                Clock::now().time_since_epoch())
                                .count());
}

void GenerationService::build_engine_locked(ninfer::StartupObserver observer, bool warm) const {
    const auto started             = Clock::now();
    ninfer::EngineOptions options  = engine_template_;
    options.startup_observer       = std::move(observer);
    auto engine                    = std::make_shared<ninfer::Engine>(std::move(options));
    resolved_options_              = engine->options();
    resolved_options_.startup_observer = {};
    sampling_defaults_             = engine->sampling_defaults();
    load_summary_                  = engine->load_summary();
    memory_summary_                = engine->memory_summary();
    {
        const std::lock_guard lock(engine_mutex_);
        engine_ = std::move(engine);
        engine_epoch_.fetch_add(1); // with the swap, so stats_snapshot() pairs them consistently
    }
    if (warm) {
        // Same warmup main() runs at startup: the first real request then meets captured graphs.
        const_cast<GenerationService*>(this)->warmup();
    }
    touch();
    if (logger_ && engine_epoch_.load() > 1) {
        logger_->info("model loaded | {:.1f}s",
                      std::chrono::duration<double>(Clock::now() - started).count());
    }
}

std::shared_ptr<ninfer::Engine> GenerationService::engine_if_loaded() const {
    const std::lock_guard lock(engine_mutex_);
    return engine_;
}

std::shared_ptr<ninfer::Engine> GenerationService::engine() const {
    if (auto loaded_engine = engine_if_loaded()) { return loaded_engine; }
    const std::lock_guard load_lock(load_mutex_);
    if (auto loaded_engine = engine_if_loaded()) { return loaded_engine; } // another thread loaded it
    // After a load failed all its attempts, answer at once for a short while instead of letting every
    // queued request start another full load that would most likely fail the same way.
    constexpr auto kFailureCooldown = std::chrono::seconds(10);
    if (last_load_failure_ != Clock::time_point{} &&
        Clock::now() - last_load_failure_ < kFailureCooldown) {
        throw ninfer::RequestError(RequestErrorKind::Unavailable,
                                   "the model could not be loaded: " + last_load_error_);
    }
    if (logger_) { logger_->info("{}", "model loading (requested while unloaded)"); }
    // The device memory a load reserves is what is free right now, so another process briefly holding
    // a little more (a desktop, a browser) makes one attempt fail; it is usually back seconds later.
    constexpr int kAttempts = 3;
    for (int attempt = 1;; ++attempt) {
        try {
            build_engine_locked({}, true);
            last_load_failure_ = {};
            return engine_if_loaded();
        } catch (const std::exception& exception) {
            {
                const std::lock_guard lock(engine_mutex_);
                engine_.reset();
            }
            if (attempt < kAttempts) {
                if (logger_) {
                    logger_->warn("model load failed (attempt {} of {}), retrying in 3s | {}",
                                  attempt, kAttempts, exception.what());
                }
                std::this_thread::sleep_for(std::chrono::seconds(3));
                continue;
            }
            if (logger_) { logger_->error("model load failed | {}", exception.what()); }
            last_load_failure_ = Clock::now();
            last_load_error_   = exception.what();
            throw ninfer::RequestError(RequestErrorKind::Unavailable,
                                       std::string("the model could not be loaded: ") +
                                           exception.what());
        }
    }
}

bool GenerationService::loaded() const { return engine_if_loaded() != nullptr; }

void GenerationService::load() { (void)engine(); }

GenerationService::UnloadResult GenerationService::unload(std::string_view reason) {
    const auto started = Clock::now();
    // Holding load_mutex_ until the Engine is destroyed: a request arriving meanwhile waits and then
    // builds a fresh Engine into memory that is already free.
    const std::lock_guard load_lock(load_mutex_);
    std::shared_ptr<ninfer::Engine> released;
    {
        // Under the capacity lock no request can take a lifetime, so none can reach the Engine
        // between this check and the release.
        const std::lock_guard capacity_lock(request_capacity_->mutex);
        if (request_capacity_->active != 0) { return UnloadResult::Busy; }
        const std::lock_guard lock(engine_mutex_);
        if (!engine_) { return UnloadResult::AlreadyUnloaded; }
        released = std::move(engine_);
        engine_epoch_.fetch_add(1); // the counters now read zero: stats consumers re-baseline
    }
    // A stats reader, or a request object that has already given back its lifetime, may still hold a
    // reference for a moment; wait for it so the memory is free when unload returns and a reload
    // that follows does not find the old Engine's allocations still in place.
    const long holders      = released.use_count();
    const auto wait_until   = Clock::now() + std::chrono::seconds(10);
    while (released.use_count() > 1 && Clock::now() < wait_until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    released.reset();
    if (logger_) {
        logger_->info("model unloaded | {} | {:.1f}s{}", reason,
                      std::chrono::duration<double>(Clock::now() - started).count(),
                      holders > 1 ? " | released by its last reader" : "");
    }
    return UnloadResult::Unloaded;
}

void GenerationService::run_idle_watch() {
    const auto idle = std::chrono::milliseconds(
        static_cast<std::int64_t>(options_.sleep_idle_seconds) * 1000);
    std::unique_lock lock(idle_mutex_);
    while (!idle_cv_.wait_for(lock, std::chrono::seconds(1), [this] { return idle_stopping_; })) {
        if (!loaded() || active_request_count() != 0) { continue; }
        const std::int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        Clock::now().time_since_epoch())
                                        .count();
        if (now_ms - last_activity_ms_.load() < idle.count()) { continue; }
        lock.unlock();
        (void)unload("idle " + std::to_string(options_.sleep_idle_seconds) + "s");
        lock.lock();
    }
}

ninfer::LoadSummary GenerationService::load_summary() const { return load_summary_; }

ninfer::MemorySummary GenerationService::memory_summary() const {
    const auto e = engine_if_loaded();
    return e ? e->memory_summary() : memory_summary_;
}

bool GenerationService::healthy() const {
    const auto e = engine_if_loaded();
    return e ? e->healthy() : true;
}

bool GenerationService::is_available() const {
    const auto e = engine_if_loaded();
    return e ? e->is_available() : true;
}

GenerationService::StatsSnapshot GenerationService::stats_snapshot() const {
    std::shared_ptr<ninfer::Engine> e;
    std::uint64_t epoch = 0;
    {
        const std::lock_guard lock(engine_mutex_);
        e     = engine_;
        epoch = engine_epoch_.load();
    }
    return {e ? e->runtime_stats() : ninfer::RuntimeStats{}, epoch};
}

ninfer::RuntimeStats GenerationService::runtime_stats() const {
    const auto e = engine_if_loaded();
    return e ? e->runtime_stats() : ninfer::RuntimeStats{};
}

ninfer::MediaCacheSummary GenerationService::media_cache_summary() const {
    const auto e = engine_if_loaded();
    return e ? e->media_cache_summary() : ninfer::MediaCacheSummary{};
}

std::vector<ninfer::SlotState> GenerationService::slot_states() const {
    const auto e = engine_if_loaded();
    return e ? e->slot_states() : std::vector<ninfer::SlotState>{};
}

std::shared_ptr<RequestLifetime>
GenerationService::acquire_request_lifetime(DeadlinePolicy deadline_policy) const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (request_capacity_->active >= request_capacity_->maximum) {
            throw_request_error(ninfer::RequestError(RequestErrorKind::Overloaded,
                                                     "inference request queue is full"));
        }
        ++request_capacity_->active;
    }
    try {
        const Clock::time_point deadline =
            deadline_policy == DeadlinePolicy::UnboundedStartup
                ? Clock::time_point::max()
                : started + std::chrono::milliseconds(options_.pending_timeout_ms);
        return std::make_shared<RequestLifetime>(request_capacity_, started, deadline);
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        --request_capacity_->active;
        throw;
    }
}

std::size_t GenerationService::active_request_count() const {
    const std::lock_guard lock(request_capacity_->mutex);
    return request_capacity_->active;
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           GenerationConsumerMode consumer_mode,
                                           ninfer::GenerationObservationOptions observation,
                                           std::function<bool()> is_cancelled,
                                           ContextCacheHints context_cache) const {
    return prepare_impl(
        request, consumer_mode, observation, std::move(is_cancelled), std::move(context_cache),
        options_.allow_prefix_reuse ? CacheParticipation::ReadWrite : CacheParticipation::Disabled,
        DeadlinePolicy::ClientPendingTimeout);
}

PreparedRequest GenerationService::prepare_impl(const GenerationRequest& request,
                                                GenerationConsumerMode consumer_mode,
                                                ninfer::GenerationObservationOptions observation,
                                                std::function<bool()> is_cancelled,
                                                ContextCacheHints context_cache,
                                                CacheParticipation cache_participation,
                                                DeadlinePolicy deadline_policy) const {
    PreparedRequest prepared;
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    ninfer::RequestOptions request_options  = to_request_options(
        request, options_, semantics, cache_participation == CacheParticipation::ReadWrite);
    prepared.thinking_budget     = request_options.execution.thinking.budget;
    prepared.reasoning_effort    = semantics.reasoning_effort;
    prepared.preserve_thinking   = semantics.preserve_thinking;
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    // Load (if unloaded) before taking the lifetime, so the pending deadline doesn't include the
    // build; then confirm under the lifetime that it is still the loaded Engine (an unload may have
    // slipped in between, which the lifetime now blocks).
    for (;;) {
        try {
            prepared.engine = engine();
        } catch (const ninfer::RequestError& exception) { throw_request_error(exception); }
        prepared.lifetime = acquire_request_lifetime(deadline_policy);
        if (engine_if_loaded() == prepared.engine) { break; }
        prepared.lifetime.reset();
    }
    touch();

    try {
        const auto acquisition_started = Clock::now();
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, ninfer::kMaximumPromptMediaBytes);
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, prepared.lifetime->deadline, is_cancelled,
                                     remaining_media_bytes);
            });
        std::vector<PromptCacheMarker> protocol_markers = std::move(input.context_cache.markers);
        const bool protocol_allows_engine_automatic =
            input.context_cache.allow_engine_automatic_shared_prefixes;
        input.context_cache = std::move(context_cache);
        input.context_cache.markers.insert(input.context_cache.markers.end(),
                                           std::make_move_iterator(protocol_markers.begin()),
                                           std::make_move_iterator(protocol_markers.end()));
        input.context_cache.allow_engine_automatic_shared_prefixes =
            input.context_cache.allow_engine_automatic_shared_prefixes &&
            protocol_allows_engine_automatic;
        // Server policy, not protocol: every prompt gets the same trailing-boundary anchors
        // whichever endpoint it came through. Zero when reuse is off (prepare_impl then also
        // clears allow_prefix_reuse, so the Frontend ignores the hint either way).
        input.context_cache.automatic_private_anchors =
            cache_participation == CacheParticipation::ReadWrite ? automatic_private_anchors_ : 0U;
        prepared.acquisition_seconds =
            std::chrono::duration<double>(Clock::now() - acquisition_started).count();
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = prepared.lifetime->deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        ninfer::PreparedPrompt prompt = prepared.engine->prepare(std::move(input), control);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        prepared.enable_thinking = prompt.summary().starts_in_reasoning;
        if (!prepared.enable_thinking) {
            request_options.execution.thinking.budget.reset();
            prepared.thinking_budget.reset();
        }
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.preparation   = prompt.preparation_stats();
        prepared.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        prepared.generation = prepared.engine->submit(std::move(prompt), std::move(request_options),
                                              consumer_mode == GenerationConsumerMode::Streaming
                                                  ? ninfer::OutputConsumerMode::Streaming
                                                  : ninfer::OutputConsumerMode::Aggregate,
                                              observation, prepared.lifetime->deadline);
        prepared.sampling   = prepared.generation.resolved_sampling();
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    const Clock::time_point deadline =
        Clock::now() + std::chrono::milliseconds(options_.pending_timeout_ms);
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    try {
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, ninfer::kMaximumPromptMediaBytes);
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, deadline, is_cancelled, remaining_media_bytes);
            });
        check_preparation_control(deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        const int prompt_tokens =
            static_cast<int>(engine()->count_tokens(std::move(input), control));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) { output_sink = std::make_unique<ServiceOutputSink>(*sink); }
    ninfer::OutputSink* public_sink = output_sink.get();
    ninfer::CancellationView cancellation;
    if (is_cancelled || (sink != nullptr && sink->is_cancelled)) {
        cancellation = ninfer::CancellationView([external = std::move(is_cancelled), sink]() {
            return (external && external()) ||
                   (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
        });
    }

    ninfer::GenerationResult result;
    try {
        result = prepared.generation.wait(public_sink, cancellation);
    } catch (const ninfer::RequestError& exception) {
        touch();
        throw_request_error(exception);
    }
    touch();
    GenerationOutcome outcome;
    outcome.text                = std::move(result.content);
    outcome.reasoning           = std::move(result.reasoning);
    outcome.prompt_tokens       = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens   = static_cast<int>(result.generated_token_ids.size());
    outcome.reasoning_tokens    = static_cast<int>(result.reasoning_tokens);
    outcome.thinking            = result.thinking;
    outcome.finish_reason       = result.finish_reason;
    outcome.matched_stop_string = std::move(result.matched_stop_string);
    outcome.id_slot             = result.slot;
    outcome.session_digest      = std::move(result.session_digest);

    outcome.metrics.prepare_seconds = prepared.prepare_seconds;
    outcome.metrics.ttft_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    outcome.metrics.vision_seconds          = result.timings.vision_seconds;
    outcome.metrics.prefill_seconds         = result.timings.prefill_seconds;
    outcome.metrics.decode_seconds          = result.timings.decode_seconds;
    outcome.metrics.prompt_wall_seconds     = result.timings.prompt_wall_seconds;
    outcome.metrics.generation_wall_seconds = result.timings.generation_wall_seconds;
    outcome.metrics.total_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.total_seconds - result.timings.prepare_seconds);
    outcome.metrics.engine_timing               = result.engine_timing;
    outcome.metrics.prefix_cache_hit_tokens     = result.reused_prompt_tokens;
    outcome.metrics.prefix_reuse_path           = result.prefix_reuse_path;
    outcome.metrics.materialization             = result.materialization;
    outcome.metrics.speculative_backend         = result.speculative.backend;
    outcome.metrics.speculative_draft_window    = result.speculative.draft_window;
    outcome.metrics.speculative_rounds          = result.speculative.rounds;
    outcome.metrics.speculative_draft_tokens    = result.speculative.drafted_tokens;
    outcome.metrics.speculative_accepted_tokens = result.speculative.accepted_tokens;
    outcome.metrics.speculative_fallback_steps  = result.speculative.fallback_steps;
    outcome.metrics.speculative_accepted_per_position =
        std::move(result.speculative.accepted_per_position);
    outcome.metrics.speculative_verify_window         = result.speculative.verify_window;
    outcome.metrics.speculative_ngram_draft_tokens    = result.speculative.ngram_drafted_tokens;
    outcome.metrics.speculative_ngram_accepted_tokens = result.speculative.ngram_accepted_tokens;
    outcome.metrics.speculative_wide_rounds           = result.speculative.wide_rounds;

    outcome.tool_calls      = std::move(result.tool_calls);
    outcome.tool_call_parse = result.tool_call_parse;
    return outcome;
}

void GenerationService::warmup() {
    GenerationRequest request;
    ChatTurn turn;
    turn.role = ChatRole::User;
    ContentPart content;
    content.kind     = ContentKind::Text;
    content.text     = "hi";
    content.type_raw = "text";
    turn.content.push_back(std::move(content));
    request.messages.push_back(std::move(turn));
    request.max_tokens = 4;
    PreparedRequest prepared =
        prepare_impl(request, GenerationConsumerMode::Aggregate, {}, {}, {},
                     CacheParticipation::Disabled, DeadlinePolicy::UnboundedStartup);
    run(prepared, nullptr);
}

} // namespace ninfer::serve
