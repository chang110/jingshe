// Kernel-side contract shared by every NPU backend.
// The Python layer (src/jingshe/engine) mirrors this interface; keeping the two in
// step lets a backend move from Python to C++ without changing the service API.
#pragma once

#include <functional>
#include <memory>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace jingshe {

struct ModelSpec {
  std::string path;
  std::string alias;
  std::string device{"NPU"};
  std::string precision{"fp16"};
  int max_context{4096};
  // NPUW LLM static KV windows. Zero selects the backend default for the
  // detected NPU architecture; positive values are rounded up by NPUW to
  // 64-token boundaries.
  int npu_max_prompt_len{0};
  int npu_min_response_len{0};
  // NPU 3720 compiler dynamic quantization: -1 auto (off), 0 off, 1 on.
  int npu_compiler_dq{-1};
  // NPUW subgraph folding. Folding each transformer layer into a callable
  // function (NPUW_FOLD=YES) adds per-call prologue/epilogue overhead that
  // costs ~1s per decode step on NPU 3720; unfolding (NPUW_FOLD=NO) removes
  // it (~50ms/step) at the price of a ~3-minute first compile, so it needs a
  // persistent compile cache (NPUW_CACHE_DIR). -1 auto (unfold on 3720, keep
  // the driver default elsewhere), 0 unfold, 1 fold.
  int npu_fold{-1};
  // NPU speculative decoding: verify up to this many candidate tokens per
  // inference round (NPUW_LLM_MAX_GENERATION_TOKEN_LEN, aligned up to 8 by
  // NPUW when > 1). Candidates come from an n-gram suffix-lookup drafter and
  // each row of the multi-token logits is verified greedily, so the setting
  // only takes effect for greedy generation on NPU. 0 disables it.
  int npu_spec_tokens{0};
  // Force the driver's NPU_TILES compilation property. NPU 3720 has two
  // compute tiles but NPUW keeps single-tile baseline settings for it;
  // >0 forces that many tiles (benchmarking hook, own compile cache). 0
  // keeps the NPUW default.
  int npu_tiles{0};
  // NPUW_LLM_PREFILL_HINT override: "STATIC" forces the static prefill graph
  // (DYNAMIC + chunked is the driver default). Empty keeps the default.
  std::string npu_prefill_hint;
};

struct GenerationParams {
  int max_tokens{256};
  float temperature{0.7f};
  float top_p{1.0f};
  std::vector<std::string> stop;
  // Sampling chain (ported from jesdga95/basalt's sampler). Values are
  // validated by the Python request layer; the kernel assumes sane ranges.
  int top_k{0};                       // 0 / -1 / >= vocab: off
  float min_p{0.0f};                  // 0: off
  float repetition_penalty{1.0f};     // 1: off
  float presence_penalty{0.0f};
  float frequency_penalty{0.0f};
  int penalty_last_n{64};             // 0: penalties disabled
  int64_t seed{-1};                   // < 0: seed from entropy
  std::map<uint32_t, float> logit_bias;
  float tfs{0.0f};                    // 0 or 1: off (needs top_k 1..64)
  float typical{0.0f};                // 0 or 1: off (needs top_k 1..64)
  float top_a{0.0f};                  // 0: off (needs top_k 1..64)
  float xtc_probability{0.0f};
  float xtc_threshold{0.1f};
  float dynatemp_min{0.0f};
  float dynatemp_max{0.0f};
  float dynatemp_exponent{1.0f};
  float smoothing_factor{0.0f};
  float smoothing_curve{1.0f};
  bool logprobs{false};
  int top_logprobs{0};
  int max_context{4096};
  int max_prompt_length{0};  // optional, tighter than max_context for static NPUW prompt windows
  std::vector<int64_t> eos_token_ids;
};

using TokenCallback = std::function<bool(const std::string&)>;

// One generated token with its raw-distribution log probabilities. `text` is
// the incremental, UTF-8-stable suffix since the previous event.
struct TokenEvent {
  std::string text;
  int64_t id{-1};
  float logprob{0.0f};
  std::vector<std::pair<int64_t, float>> top_logprobs;
};

// Host-observed time spent in each part of a native generation. These are
// wall-clock durations, not CPU-time or hardware counters. `prefill_infer_ms`
// and `decode_infer_ms` cover only InferRequest::infer; sampling, detokenizing
// and the Python callback are reported separately.
struct GenerationProfile {
  double lock_ms{0.0};
  double tokenize_ms{0.0};
  double request_create_ms{0.0};
  double baseline_detokenize_ms{0.0};
  double input_prepare_ms{0.0};
  double input_set_ms{0.0};
  double prefill_infer_ms{0.0};
  double decode_infer_ms{0.0};
  double output_ms{0.0};
  double sample_ms{0.0};
  double detokenize_ms{0.0};
  double callback_ms{0.0};
  double wall_ms{0.0};
  // Speculative decoding (NPU greedy only; zero on the classic path):
  // rounds staged, candidate tokens proposed by the drafter, and tokens the
  // verifier accepted.
  int spec_rounds{0};
  int spec_proposed{0};
  int spec_accepted{0};
};

struct GenerationResult {
  bool ok{true};
  bool cancelled{false};
  std::string finish_reason{"stop"};  // stop | length | cancelled | error
  std::string error;
  int prompt_tokens{0};
  int completion_tokens{0};
  double prefill_ms{0.0};
  double decode_ms{0.0};
  double ttft_ms{0.0};
  GenerationProfile profile{};
};

using TokenEventCallback = std::function<bool(const TokenEvent&)>;

class Model {
 public:
  virtual ~Model() = default;
  // Context envelope actually enforced by this runtime. Zero means unknown.
  virtual int context_length() const { return 0; }
  // Optional compiled prompt cap (NPUW static prompt window). Zero: max_context only.
  virtual int max_prompt_length() const { return 0; }
  // Legacy text-only entry point. Returns false if the callback asked to stop.
  virtual bool generate(const std::string& prompt, const GenerationParams& params,
                        const TokenCallback& on_token) = 0;
  // Detailed entry point used by the service. The default adapts backends
  // that only implement legacy generate().
  virtual GenerationResult generate_detailed(const std::string& prompt, const GenerationParams& params,
                                             const TokenEventCallback& on_token) {
    GenerationResult result;
    std::string full;
    result.ok = generate(prompt, params, [&](const std::string& text) {
      full += text;
      TokenEvent event;
      event.text = text;
      if (!on_token(event)) {
        result.cancelled = true;
        return false;
      }
      return true;
    });
    result.finish_reason = result.cancelled ? "cancelled" : (result.ok ? "stop" : "error");
    result.prompt_tokens = static_cast<int>(prompt.size());
    result.completion_tokens = static_cast<int>(full.size());
    return result;
  }
  // Optional tokenizer surface. Backends without a tokenizer return empty
  // results; the service layer checks capabilities before exposing endpoints.
  virtual std::vector<int64_t> tokenize(const std::string&) { return {}; }
  virtual std::string detokenize(const std::vector<int64_t>&) { return {}; }
  virtual void close() {}
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual const char* name() const = 0;
  // Fills `reason` when unavailable (missing driver, library, or device).
  virtual bool available(std::string& reason) const = 0;
  virtual std::unique_ptr<Model> load(const ModelSpec& spec, std::string& error) = 0;
};

std::unique_ptr<Backend> make_mock_backend();
#ifdef JINGSHE_WITH_OPENVINO
std::unique_ptr<Backend> make_openvino_backend();
#endif

}  // namespace jingshe
