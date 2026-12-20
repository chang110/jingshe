// OpenVINO kernel: autoregressive generation for stateful (ReadValue/Assign KV
// cache) OpenVINO IR models such as the OpenVINO-int8-ov Qwen3 exports.
//
// The compiled model keeps the KV cache in Assign/ReadValue state; each
// generate() call creates a fresh InferRequest so it owns an independent
// cache. Tokenization/detokenization run through the companion
// openvino_tokenizer / openvino_detokenizer IR models on CPU.
//
// The sampling chain is a host port of jesdga95/basalt's CUDA sampler:
// bias -> penalties -> top_k -> top_a -> tfs -> typical -> top_p -> min_p ->
// dynamic temperature -> smoothing -> XTC -> Philox pick. XTC reads the
// probabilities after the temperature stage, as in basalt's sampled_tail_warp.
// Log probabilities
// are always computed from the raw head logits, before any of those stages.
#include "jingshe/backend.h"
#include "jingshe/spec/suffix_drafter.hpp"

#include <openvino/openvino.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace jingshe {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point since) {
  return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

std::string join_devices(const std::vector<std::string>& devices) {
  std::string out;
  for (size_t i = 0; i < devices.size(); ++i) {
    if (i) out += ", ";
    out += devices[i];
  }
  return out;
}

// --- Philox4x32-10 (basalt src/kernels/cuda/philox.cuh) --------------------
inline uint32_t mulhi32(uint32_t a, uint32_t b) { return static_cast<uint32_t>((uint64_t(a) * b) >> 32); }

float philox_uniform(uint64_t seed, uint64_t counter, uint32_t purpose) {
  uint32_t c0 = static_cast<uint32_t>(counter);
  uint32_t c1 = static_cast<uint32_t>(counter >> 32);
  uint32_t c2 = static_cast<uint32_t>(seed);
  uint32_t c3 = static_cast<uint32_t>(seed >> 32);
  for (uint32_t i = 0; i < 10; ++i) {
    const uint32_t hi0 = mulhi32(0x9E3779B9u, c0);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t hi1 = mulhi32(0xBB67AE85u, c2);
    const uint32_t lo1 = 0xBB67AE85u * c2;
    c0 = hi1 ^ c1 ^ i;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ purpose;
    c3 = lo0;
  }
  return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

void softmax_list(const std::vector<float>& x, std::vector<double>& p) {
  const size_t n = x.size();
  p.assign(n, 0.0);
  if (n == 0) return;
  double mx = x[0];
  for (size_t i = 0; i < n; ++i) {
    if (x[i] > mx) mx = x[i];
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    p[i] = std::exp(static_cast<double>(x[i]) - mx);
    sum += p[i];
  }
  if (sum > 0.0) {
    for (double& v : p) v /= sum;
  }
}

double entropy_of(const std::vector<double>& p) {
  double h = 0.0;
  for (double v : p) {
    if (v > 0.0) h -= v * std::log(v);
  }
  return h;
}

void truncate_keep(std::vector<int>& ids, std::vector<float>& vals, size_t keep) {
  ids.resize(keep);
  vals.resize(keep);
}

// Raw-distribution log probabilities: natural log softmax over the untouched
// head logits (temperature, penalties, bias and filters are NOT applied).
void raw_logprobs(const float* raw, size_t n, int64_t picked, int top_k, float& picked_lp,
                  std::vector<std::pair<int64_t, float>>& top) {
  float mx = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(raw[i]) && raw[i] > mx) mx = raw[i];
  }
  double sum = 0.0;
  if (std::isfinite(mx)) {
    for (size_t i = 0; i < n; ++i) {
      if (std::isfinite(raw[i])) sum += std::exp(static_cast<double>(raw[i]) - mx);
    }
  }
  if (!(sum > 0.0) || !std::isfinite(mx)) {
    picked_lp = -std::numeric_limits<float>::infinity();
    top.clear();
    return;
  }
  const double lse = static_cast<double>(mx) + std::log(sum);
  const double lp = static_cast<double>(raw[picked]) - lse;
  picked_lp = std::isfinite(lp) ? static_cast<float>(lp) : -std::numeric_limits<float>::infinity();
  top.clear();
  if (top_k <= 0) return;
  std::vector<size_t> order;
  order.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(raw[i])) order.push_back(i);
  }
  const size_t k = std::min(static_cast<size_t>(top_k), order.size());
  if (k == 0) return;
  std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](size_t a, size_t b) {
    if (raw[a] != raw[b]) return raw[a] > raw[b];
    return a < b;
  });
  // Descending logit, ties to the smaller token id.
  top.reserve(k);
  for (size_t i = 0; i < k; ++i) {
    const size_t id = order[i];
    float value = static_cast<float>(static_cast<double>(raw[id]) - lse);
    if (!std::isfinite(value)) value = -std::numeric_limits<float>::infinity();
    top.emplace_back(static_cast<int64_t>(id), value);
  }
}

// --- Sampling chain (port of basalt src/kernels/cuda/sampler*.cuh) ---------
// Greedy pick shared by sample_token and speculative verification: logit_bias
// plus the explicit penalties over the last penalty_last_n entries of
// `history`, then the finite maximum (ties take the smaller token id). The
// speculative verifier calls this per candidate row with a history extended
// by the already-accepted candidates, which is exactly the distribution the
// equivalent single-step greedy pick would have seen.
int64_t greedy_pick(const float* raw, size_t n, const GenerationParams& p, const std::vector<int64_t>& history) {
  std::vector<float> x(raw, raw + n);
  for (const auto& [id, bias] : p.logit_bias) {
    if (id >= 0 && static_cast<size_t>(id) < n) x[id] += bias;
  }
  const int h = std::min(p.penalty_last_n, static_cast<int>(history.size()));
  const bool has_penalty = h > 0 && (p.repetition_penalty != 1.0f || p.presence_penalty != 0.0f ||
                                     p.frequency_penalty != 0.0f);
  if (has_penalty) {
    std::unordered_map<int64_t, int> counts;
    counts.reserve(static_cast<size_t>(h) * 2 + 1);
    for (int i = static_cast<int>(history.size()) - h; i < static_cast<int>(history.size()); ++i) {
      const int64_t id = history[static_cast<size_t>(i)];
      if (id >= 0 && static_cast<size_t>(id) < n) ++counts[id];
    }
    for (const auto& [id, c] : counts) {
      float& l = x[static_cast<size_t>(id)];
      if (p.repetition_penalty != 1.0f) l = l <= 0.0f ? l * p.repetition_penalty : l / p.repetition_penalty;
      l -= static_cast<float>(c) * p.frequency_penalty + p.presence_penalty;
    }
  }
  int64_t best_id = 0;
  float best = -std::numeric_limits<float>::infinity();
  bool found = false;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(x[i])) continue;
    if (!found || x[i] > best) {
      found = true;
      best = x[i];
      best_id = static_cast<int64_t>(i);
    }
  }
  return best_id;
}

int sample_token(const float* raw, size_t n, const GenerationParams& p, const std::vector<int64_t>& history,
                 uint64_t counter, uint64_t seed, bool want_logprobs, float& picked_lp,
                 std::vector<std::pair<int64_t, float>>& top) {
  std::vector<float> x(raw, raw + n);
  // 1. logit_bias (added before penalties and sampling).
  for (const auto& [id, bias] : p.logit_bias) {
    if (id >= 0 && static_cast<size_t>(id) < n) x[id] += bias;
  }
  // 2. penalties over the last penalty_last_n history entries (prompt and
  // already generated tokens, by position, counting repeats).
  const int h = std::min(p.penalty_last_n, static_cast<int>(history.size()));
  const bool has_penalty = h > 0 && (p.repetition_penalty != 1.0f || p.presence_penalty != 0.0f ||
                                     p.frequency_penalty != 0.0f);
  if (has_penalty) {
    std::unordered_map<int64_t, int> counts;
    counts.reserve(static_cast<size_t>(h) * 2 + 1);
    for (int i = static_cast<int>(history.size()) - h; i < static_cast<int>(history.size()); ++i) {
      const int64_t id = history[static_cast<size_t>(i)];
      if (id >= 0 && static_cast<size_t>(id) < n) ++counts[id];
    }
    for (const auto& [id, c] : counts) {
      float& l = x[static_cast<size_t>(id)];
      if (p.repetition_penalty != 1.0f) l = l <= 0.0f ? l * p.repetition_penalty : l / p.repetition_penalty;
      l -= static_cast<float>(c) * p.frequency_penalty + p.presence_penalty;
    }
  }

  // Greedy: bias and explicit penalties still apply; max ties take smaller id.
  if (p.temperature <= 0.0f) {
    int64_t best_id = 0;
    float best = -std::numeric_limits<float>::infinity();
    bool found = false;
    for (size_t i = 0; i < n; ++i) {
      if (!std::isfinite(x[i])) continue;
      if (!found || x[i] > best) {
        found = true;
        best = x[i];
        best_id = static_cast<int64_t>(i);
      }
    }
    if (want_logprobs) raw_logprobs(raw, n, best_id, p.top_logprobs, picked_lp, top);
    return static_cast<int>(best_id);
  }

  // 3. top_k candidates sorted by (logit desc, id asc); top_k off => all finite.
  std::vector<size_t> order;
  order.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(x[i])) order.push_back(i);
  }
  const size_t k = (p.top_k > 0 && static_cast<size_t>(p.top_k) < n) ? static_cast<size_t>(p.top_k) : n;
  if (order.size() > k) {
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](size_t a, size_t b) {
      if (x[a] != x[b]) return x[a] > x[b];
      return a < b;
    });
    order.resize(k);
  } else {
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      if (x[a] != x[b]) return x[a] > x[b];
      return a < b;
    });
  }
  std::vector<int> ids;
  std::vector<float> vals;
  ids.reserve(order.size());
  vals.reserve(order.size());
  for (size_t idx : order) {
    ids.push_back(static_cast<int>(idx));
    vals.push_back(x[idx]);
  }
  if (ids.empty()) return 0;  // matches basalt: all-masked row emits token 0
  const size_t min_keep = 1;
  std::vector<double> probs;

  // 4. top_a: drop the tail below top_a * p_max^2.
  if (p.top_a > 0.0f && ids.size() > 1) {
    softmax_list(vals, probs);
    const float pmax = static_cast<float>(probs[0]);
    const float thresh = p.top_a * pmax * pmax;
    for (size_t i = min_keep; i < ids.size(); ++i) {
      if (static_cast<float>(probs[i]) < thresh) {
        truncate_keep(ids, vals, i);
        break;
      }
    }
  }

  // 5. tfs (tail-free sampling): cut on the second derivative of sorted probs.
  if (p.tfs > 0.0f && p.tfs < 1.0f && ids.size() > 2) {
    const size_t nk = ids.size();
    softmax_list(vals, probs);
    std::vector<double> d(nk - 2);
    double dsum = 0.0;
    for (size_t i = 0; i + 2 < nk; ++i) {
      d[i] = std::fabs((probs[i] - probs[i + 1]) - (probs[i + 1] - probs[i + 2]));
      dsum += d[i];
    }
    if (dsum > 1e-6) {
      double cum = 0.0;
      for (size_t i = 0; i + 2 < nk; ++i) {
        cum += d[i] / dsum;
        if (cum > static_cast<double>(p.tfs) && i >= min_keep) {
          truncate_keep(ids, vals, i);
          break;
        }
      }
    }
  }

  // 6. locally typical sampling.
  if (p.typical > 0.0f && p.typical < 1.0f && ids.size() > 1) {
    const size_t nk = ids.size();
    softmax_list(vals, probs);
    const double H = entropy_of(probs);
    std::vector<std::pair<float, size_t>> scored(nk);
    const float Hf = static_cast<float>(H);
    for (size_t i = 0; i < nk; ++i) {
      const float pi = static_cast<float>(probs[i]);
      scored[i] = {std::fabs(-std::log(pi) - Hf), i};
    }
    std::stable_sort(scored.begin(), scored.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    float cum = 0.0f;
    size_t keep_count = nk;
    for (size_t j = 0; j < nk; ++j) {
      cum += static_cast<float>(probs[scored[j].second]);
      if (cum > p.typical && j >= min_keep - 1) {
        keep_count = j + 1;
        break;
      }
    }
    if (keep_count < nk) {
      std::vector<bool> keep(nk, false);
      for (size_t j = 0; j < keep_count; ++j) keep[scored[j].second] = true;
      std::vector<int> ni;
      std::vector<float> nv;
      for (size_t i = 0; i < nk; ++i) {
        if (keep[i]) {
          ni.push_back(ids[i]);
          nv.push_back(vals[i]);
        }
      }
      ids.swap(ni);
      vals.swap(nv);
    }
  }

  // 7. nucleus: smallest prefix whose probability mass reaches top_p.
  if (p.top_p > 0.0f && p.top_p < 1.0f) {
    softmax_list(vals, probs);
    double cum = 0.0;
    size_t cut = ids.size();
    for (size_t i = 0; i < ids.size(); ++i) {
      cum += probs[i];
      if (cum >= static_cast<double>(p.top_p)) {
        cut = i + 1;
        break;
      }
    }
    cut = std::max(cut, std::min(min_keep, ids.size()));
    truncate_keep(ids, vals, std::min(cut, ids.size()));
  }

  // 8. min_p on the surviving sorted prefix.
  if (p.min_p > 0.0f && ids.size() > 1) {
    const float thresh = vals[0] + std::log(p.min_p);
    for (size_t i = 1; i < ids.size(); ++i) {
      if (vals[i] < thresh) {
        truncate_keep(ids, vals, i);
        break;
      }
    }
  }

  // 9. dynamic temperature / temperature (applied last).
  if (ids.size() > 1) {
    float temp = p.temperature;
    if (p.dynatemp_min != p.dynatemp_max) {
      softmax_list(vals, probs);
      const double H = entropy_of(probs);
      const float norm = static_cast<float>(H) / std::log(static_cast<float>(ids.size()));
      const float dyn = p.dynatemp_min + (p.dynatemp_max - p.dynatemp_min) *
                                              std::pow(std::max(norm, 0.0f), p.dynatemp_exponent);
      temp = std::max(dyn, 1e-6f);
    }
    const float scale = 1.0f / temp;
    if (scale != 1.0f) {
      for (float& v : vals) v *= scale;
    }
    // Smoothing: reshape logits relative to the current maximum after temp.
    if (p.smoothing_factor > 0.0f) {
      const float hmax = vals[0];
      const float kq = (3.0f - p.smoothing_curve) / 2.0f;
      const float sq = (p.smoothing_curve - 1.0f) / 2.0f;
      for (float& v : vals) {
        const float d = v - hmax;
        v = -(kq * p.smoothing_factor * d * d) + (sq * p.smoothing_factor * d * d * d) + hmax;
      }
    }
  }

  // 10. XTC reads the probabilities *after* the temperature stage (as
  // basalt's sampled_tail_warp does): with chance xtc_probability drop the
  // leading tokens whose probability is >= xtc_threshold, keeping the tail.
  // Its Philox purpose is separate, so toggling XTC does not shift the pick.
  if (p.xtc_probability > 0.0f && p.xtc_threshold <= 0.5f && ids.size() >= 2) {
    const float u = philox_uniform(seed, counter, 3);
    if (u <= p.xtc_probability) {
      softmax_list(vals, probs);
      size_t pos_last = 0;
      while (pos_last < probs.size() &&
             static_cast<float>(probs[pos_last]) >= p.xtc_threshold) {
        ++pos_last;
      }
      if (pos_last > 0 && ids.size() - pos_last >= min_keep) {
        ids.erase(ids.begin(), ids.begin() + static_cast<long>(pos_last));
        vals.erase(vals.begin(), vals.begin() + static_cast<long>(pos_last));
      }
    }
  }

  // 11. Categorical draw from the surviving list (Philox purpose 0).
  double base = vals[0];
  for (float value : vals) base = std::max(base, static_cast<double>(value));
  double sum = 0.0;
  std::vector<double> ex(vals.size());
  for (size_t i = 0; i < vals.size(); ++i) {
    ex[i] = std::exp(static_cast<double>(vals[i]) - base);
    sum += ex[i];
  }
  const float u = philox_uniform(seed, counter, 0);
  double cum = 0.0;
  int picked = ids.back();
  for (size_t i = 0; i < ids.size(); ++i) {
    cum += ex[i] / sum;
    if (static_cast<double>(u) < cum) {
      picked = ids[i];
      break;
    }
  }
  if (want_logprobs) raw_logprobs(raw, n, picked, p.top_logprobs, picked_lp, top);
  return picked;
}

class OpenVinoModel : public Model {
 public:
  OpenVinoModel(ov::CompiledModel compiled, ov::CompiledModel tokenizer, ov::CompiledModel detokenizer, bool is_npu,
                int context_length, int max_prompt_length, int spec_tokens)
      : compiled_(std::move(compiled)), tokenizer_(std::move(tokenizer)), detokenizer_(std::move(detokenizer)),
        is_npu_(is_npu), context_length_(context_length), max_prompt_length_(max_prompt_length),
        spec_tokens_(spec_tokens), debug_spec_(std::getenv("JINGSHE_SPEC_DEBUG") != nullptr) {}

  int context_length() const override { return context_length_; }
  int max_prompt_length() const override { return max_prompt_length_; }

  // Touch the NPU once at load and keep the request: the first infer of any
  // InferRequest pays ~1.0-1.3s on 3720 for driver-side graph/pipeline setup
  // and KV backing, and every fresh request pays it again. A single-token
  // infer only warms the generate fast path, so warm with a 2-token prefill
  // to also cover the NPUW prefill path initialization. Loading keeps one
  // pooled request, so the load pays the cold cost once and every user
  // request starts at the steady-state prefill cost. Best-effort: a failing
  // warmup only leaves the cold cost in place.
  void warmup() {
    if (!is_npu_) return;
    try {
      pooled_req_ = compiled_.create_infer_request();
      ov::Tensor in_ids(ov::element::i64, {1, 2});
      int64_t* ids_ptr = in_ids.data<int64_t>();
      ids_ptr[0] = 0;
      ids_ptr[1] = 0;
      ov::Tensor in_mask(ov::element::i64, {1, 2});
      in_mask.data<int64_t>()[0] = 1;
      in_mask.data<int64_t>()[1] = 1;
      ov::Tensor in_pos(ov::element::i64, {1, 2});
      in_pos.data<int64_t>()[0] = 0;
      in_pos.data<int64_t>()[1] = 1;
      pooled_req_.set_tensor(compiled_.inputs()[0], in_ids);
      pooled_req_.set_tensor(compiled_.inputs()[1], in_mask);
      pooled_req_.set_tensor(compiled_.inputs()[2], in_pos);
      if (compiled_.inputs().size() > 3) {
        ov::Tensor beam(ov::element::i32, {1});
        beam.data<int32_t>()[0] = 0;
        pooled_req_.set_tensor(compiled_.inputs()[3], beam);
      }
      pooled_req_.infer();
      // The single-token generate path has its own first-infer setup; warm
      // it too so both entry paths start steady-state.
      pooled_req_.reset_state();
      ov::Tensor g_ids(ov::element::i64, {1, 1});
      g_ids.data<int64_t>()[0] = 0;
      ov::Tensor g_mask(ov::element::i64, {1, 1});
      g_mask.data<int64_t>()[0] = 1;
      ov::Tensor g_pos(ov::element::i64, {1, 1});
      g_pos.data<int64_t>()[0] = 0;
      pooled_req_.set_tensor(compiled_.inputs()[0], g_ids);
      pooled_req_.set_tensor(compiled_.inputs()[1], g_mask);
      pooled_req_.set_tensor(compiled_.inputs()[2], g_pos);
      pooled_req_.infer();
      pooled_req_.reset_state();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[jingshe] warmup failed (spec=%d): %s\n", spec_tokens_, e.what());
      pooled_req_ = ov::InferRequest{};
      // Best-effort only.
    }
  }

  std::vector<int64_t> tokenize(const std::string& text) {
    std::lock_guard<std::mutex> lock(tok_mutex_);
    ov::InferRequest req = tokenizer_.create_infer_request();
    ov::Tensor in(ov::element::string, {1});
    *in.data<std::string>() = text;
    req.set_tensor(tokenizer_.inputs()[0], in);
    req.infer();
    auto out = req.get_tensor(tokenizer_.outputs()[0]);
    const int64_t* p = out.data<int64_t>();
    return std::vector<int64_t>(p, p + out.get_size());
  }

  std::string detokenize(const std::vector<int64_t>& ids) {
    std::lock_guard<std::mutex> lock(tok_mutex_);
    return detokenize_locked(ids);
  }

  bool generate(const std::string& prompt, const GenerationParams& params,
                const TokenCallback& on_token) override {
    GenerationResult result = generate_detailed(prompt, params, [&](const TokenEvent& event) {
      if (event.text.empty()) return true;
      return on_token(event.text);
    });
    return result.ok && !result.cancelled;
  }

  GenerationResult generate_detailed(const std::string& prompt, const GenerationParams& params,
                                     const TokenEventCallback& on_token) override {
    GenerationResult result;
    auto& profile = result.profile;
    const auto started = Clock::now();
    const auto lap = [](double& bucket, Clock::time_point since) { bucket += elapsed_ms(since); };
    try {
      std::unique_lock<std::mutex> infer_lock(infer_mutex_, std::defer_lock);
      auto phase = Clock::now();
      infer_lock.lock();
      lap(profile.lock_ms, phase);

      phase = Clock::now();
      std::vector<int64_t> ids = tokenize(prompt);
      lap(profile.tokenize_ms, phase);
      if (ids.empty()) {
        result.ok = false;
        result.finish_reason = "error";
        result.error = "tokenizer produced an empty prompt";
        return result;
      }
      const size_t prompt_tokens = ids.size();
      result.prompt_tokens = static_cast<int>(prompt_tokens);
      if (params.max_prompt_length > 0 && static_cast<int>(prompt_tokens) > params.max_prompt_length) {
        result.ok = false;
        result.finish_reason = "error";
        result.error = "prompt is " + std::to_string(prompt_tokens) + " tokens, exceeding max context prompt window " +
                       std::to_string(params.max_prompt_length);
        return result;
      }

      int allowed = params.max_tokens;
      const int remaining = params.max_context > 0 ? params.max_context - static_cast<int>(prompt_tokens) : allowed;
      if (params.max_context > 0 && remaining <= 0) {
        result.ok = false;
        result.finish_reason = "error";
        result.error = "prompt is " + std::to_string(prompt_tokens) + " tokens, exceeding max context " +
                       std::to_string(params.max_context);
        return result;
      }
      if (allowed <= 0) allowed = params.max_context > 0 ? remaining : 256;
      if (params.max_context > 0) allowed = std::min(allowed, remaining);
      if (allowed <= 0) {
        result.finish_reason = "length";
        return result;
      }

      std::vector<int64_t> eos = params.eos_token_ids;
      if (eos.empty()) eos = {151645, 151643};
      uint64_t seed = 0;
      if (params.seed >= 0) {
        seed = static_cast<uint64_t>(params.seed);
      } else {
        std::random_device rd;
        seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
      }

      // --- pooled InferRequest: reusing one request avoids the ~1.3s
      //     per-request first-infer cost on 3720; reset_state() restores a
      //     clean KV/stored-token state per generation ---
      phase = Clock::now();
      if (!pooled_req_) {
        pooled_req_ = compiled_.create_infer_request();
      }
      ov::InferRequest req = pooled_req_;
      req.reset_state();
      lap(profile.request_create_ms, phase);
      // The detokenizer decodes the complete token sequence, including the
      // prompt. Seed `emitted` with that baseline so the first event carries
      // only generated text, never the prompt.
      phase = Clock::now();
      std::string emitted = detokenize_locked(ids);
      lap(profile.baseline_detokenize_ms, phase);
      bool first_token = true;
      Clock::time_point after_prefill;
      result.finish_reason = "length";

      // ---- Speculative decoding (NPU, greedy, NPUW_LLM_MAX_GENERATION_TOKEN_LEN > 1) ----
      // Candidates come from an n-gram suffix-lookup drafter over prompt + accepted
      // output. Every round stages K tokens; the NPU verifies all of them in one
      // generate call and rolls the KV cache back to position_ids[0] at the next
      // call, so rejected tails cost nothing extra. Each row is verified with the
      // greedy distribution of the equivalent single step (bias + penalties over
      // the history extended by the accepted candidates), which makes this path
      // bit-exact with the classic greedy loop. Sampled generations (temperature
      // > 0) keep the classic path: verifying stochastic proposals needs the
      // per-candidate probabilities and a rejection scheme that is not wired yet.
      if (spec_tokens_ > 0 && is_npu_ && params.temperature <= 0.0f) {
        const int K = spec_tokens_;
        jingshe::spec::SuffixDrafter drafter(3, 32, 1u << 19);
        // Token ids for this vocab fit in int32 (max 151936); the drafter's
        // int32 history is therefore lossless.
        drafter.sync(reinterpret_cast<const int32_t*>(ids.data()), ids.size());
        const auto vocab_of = [&](const ov::Tensor& t) {
          const size_t total = t.get_size();
          const size_t rows = t.get_shape().size() > 1 ? t.get_shape()[1] : 1;
          return total / rows;
        };
        const auto emit_token = [&](const int64_t next, float picked_lp,
                                    std::vector<std::pair<int64_t, float>>&& top) -> bool {
          phase = Clock::now();
          const std::string text = detokenize_locked(ids);
          lap(profile.detokenize_ms, phase);
          size_t stable = text.size();
          while (stable >= 3 && static_cast<unsigned char>(text[stable - 3]) == 0xEF &&
                 static_cast<unsigned char>(text[stable - 2]) == 0xBF &&
                 static_cast<unsigned char>(text[stable - 1]) == 0xBD) {
            stable -= 3;
          }
          TokenEvent event;
          event.id = next;
          event.logprob = picked_lp;
          event.top_logprobs = std::move(top);
          if (stable >= emitted.size() && text.compare(0, emitted.size(), emitted) == 0) {
            event.text = text.substr(emitted.size(), stable - emitted.size());
            emitted.append(event.text);
          }
          if (first_token) {
            result.ttft_ms = elapsed_ms(started);
            first_token = false;
          }
          phase = Clock::now();
          const bool keep_going = on_token(event);
          lap(profile.callback_ms, phase);
          if (!keep_going) {
            result.cancelled = true;
            result.finish_reason = "cancelled";
          }
          return keep_going;
        };

        // --- prefill: same staging as the classic loop; the next-token
        // prediction is the LAST logits row of the prefill output. ---
        {
          const size_t seq_len = ids.size();
          const size_t position = ids.size() - 1;
          const size_t mask_len = position + 1;
          phase = Clock::now();
          ov::Tensor in_ids(ov::element::i64, {1, seq_len});
          ov::Tensor in_mask(ov::element::i64, {1, mask_len});
          ov::Tensor in_pos(ov::element::i64, {1, seq_len});
          ov::Tensor beam(ov::element::i32, {1});
          int64_t* idp = in_ids.data<int64_t>();
          int64_t* maskp = in_mask.data<int64_t>();
          int64_t* posp = in_pos.data<int64_t>();
          for (size_t i = 0; i < mask_len; ++i) maskp[i] = 1;
          for (size_t i = 0; i < seq_len; ++i) {
            posp[i] = static_cast<int64_t>(position - static_cast<long>(seq_len) + 1 + static_cast<long>(i));
            idp[i] = ids[ids.size() - seq_len + i];
          }
          beam.data<int32_t>()[0] = 0;
          lap(profile.input_prepare_ms, phase);
          phase = Clock::now();
          req.set_tensor(compiled_.inputs()[0], in_ids);
          req.set_tensor(compiled_.inputs()[1], in_mask);
          req.set_tensor(compiled_.inputs()[2], in_pos);
          if (compiled_.inputs().size() > 3) req.set_tensor(compiled_.inputs()[3], beam);
          lap(profile.input_set_ms, phase);
          phase = Clock::now();
          req.infer();
          const double infer_ms = elapsed_ms(phase);
          result.prefill_ms = infer_ms;
          profile.prefill_infer_ms += infer_ms;
          after_prefill = Clock::now();
          phase = Clock::now();
          ov::Tensor logits_out = req.get_tensor(compiled_.outputs()[0]);
          const float* logits = logits_out.data<float>();
          const size_t vocab = vocab_of(logits_out);
          const size_t rows = logits_out.get_shape().size() > 1 ? logits_out.get_shape()[1] : 1;
          const float* last = logits + (rows - 1) * vocab;
          lap(profile.output_ms, phase);
          float picked_lp = 0.0f;
          std::vector<std::pair<int64_t, float>> top;
          const int64_t next = sample_token(last, vocab, params, ids, 0, seed, params.logprobs, picked_lp, top);
          ids.push_back(next);
          ++result.completion_tokens;
          drafter.append(static_cast<int32_t>(next));
          if (std::find(eos.begin(), eos.end(), next) != eos.end()) {
            result.finish_reason = "stop";
          } else {
            if (!emit_token(next, picked_lp, std::move(top))) {
              result.decode_ms = result.prefill_ms > 0.0 ? elapsed_ms(after_prefill) : 0.0;
              profile.wall_ms = elapsed_ms(started);
              return result;
            }
          }
        }
        if (result.finish_reason != "length") {
          result.decode_ms = result.prefill_ms > 0.0 ? elapsed_ms(after_prefill) : 0.0;
          profile.wall_ms = elapsed_ms(started);
          return result;
        }

        // --- decode rounds: propose drafts, verify all rows in one shot ---
        // Row semantics: the input chain d[0..K-1] occupies positions p..p+K-1;
        // logits row i is the distribution AFTER d[i], i.e. the prediction for
        // position p+i+1. d[0] = ids.back() was already produced greedily by the
        // previous round (or the prefill), so it needs no verification; row i
        // therefore verifies cand[i] for i in 0..K-2, and row K-1 predicts one
        // token past the chain — its pick is a valid greedy output whenever the
        // full chain accepts.
        // NOTE: propose() emits the matched continuation through the CURRENT
        // history token (hist_[best_end+1 .. cur], cur included), so its output
        // is [draft_1 .. draft_m, last]; the trailing `last` is the chain anchor
        // already in ids, not a draft, and is stripped here.
        std::vector<int32_t> cand(static_cast<size_t>(K));
        const bool no_propose = std::getenv("JINGSHE_SPEC_NO_PROPOSE") != nullptr;
        while (result.completion_tokens < allowed) {
          const int proposed_raw = no_propose ? 0 : drafter.propose(K, cand.data());
          const int proposed = proposed_raw > 0 ? proposed_raw - 1 : 0;  // strip trailing last
          const int verify = std::min(proposed, K - 1);  // rows 0..verify-1 check cand
          ++profile.spec_rounds;
          profile.spec_proposed += proposed;
          if (proposed == 0) {
            // No match: fill the chain with the current token and verify
            // nothing; the round simply emits row 0's pick (one token), which
            // is exactly the K=1 greedy distribution. Fixed-width staging keeps
            // the fast path, unlike a 1-token round which repacks to the K-token
            // shape at ~3x the cost.
            std::fill(cand.begin(), cand.end(), static_cast<int32_t>(ids.back()));
          } else if (proposed < K - 1) {
            // Pad to the static width; rows proposed..K-2 are never verified,
            // and row K-1's pick is NOT emitted here (its distribution is
            // polluted by the pad token), so the round yields only the
            // proposed chain when everything accepts.
            std::fill(cand.begin() + proposed, cand.end(), cand[static_cast<size_t>(proposed) - 1]);
          }
          // First free KV position: the prompt occupies 0..ids.size()-2 and the
          // prefill already produced the token at ids.size()-1, whose KV entry is
          // written by this very round. past_len (the static-mask prefix that
          // NPUW copies into the KV mask) is therefore ids.size()-1.
          const size_t position = ids.size() - 1;  // next free position index
          const size_t mask_len = position + static_cast<size_t>(K);
          phase = Clock::now();
          ov::Tensor in_ids(ov::element::i64, {1, static_cast<size_t>(K)});
          ov::Tensor in_mask(ov::element::i64, {1, mask_len});
          ov::Tensor in_pos(ov::element::i64, {1, static_cast<size_t>(K)});
          ov::Tensor beam(ov::element::i32, {1});
          int64_t* idp = in_ids.data<int64_t>();
          int64_t* maskp = in_mask.data<int64_t>();
          int64_t* posp = in_pos.data<int64_t>();
          for (size_t i = 0; i < mask_len; ++i) maskp[i] = 1;
          idp[0] = static_cast<int64_t>(ids.back());
          posp[0] = static_cast<int64_t>(position);
          for (int i = 1; i < K; ++i) {
            idp[i] = cand[static_cast<size_t>(i) - 1];
            posp[i] = static_cast<int64_t>(position + static_cast<size_t>(i));
          }
          beam.data<int32_t>()[0] = 0;
          lap(profile.input_prepare_ms, phase);
          phase = Clock::now();
          req.set_tensor(compiled_.inputs()[0], in_ids);
          req.set_tensor(compiled_.inputs()[1], in_mask);
          req.set_tensor(compiled_.inputs()[2], in_pos);
          if (compiled_.inputs().size() > 3) req.set_tensor(compiled_.inputs()[3], beam);
          lap(profile.input_set_ms, phase);
          phase = Clock::now();
          req.infer();
          profile.decode_infer_ms += elapsed_ms(phase);
          phase = Clock::now();
          ov::Tensor logits_out = req.get_tensor(compiled_.outputs()[0]);
          const float* logits = logits_out.data<float>();
          const size_t vocab = vocab_of(logits_out);
          lap(profile.output_ms, phase);

          // Verify rows 0..verify-1 greedily against the history extended by
          // the accepted candidates. (token, logits row) pairs carry both the
          // accepted proposals and the correction row for emission below.
          phase = Clock::now();
          std::vector<int64_t> ext = ids;
          std::vector<std::pair<int64_t, size_t>> produced;
          produced.reserve(static_cast<size_t>(K) + 1);
          int accepted = 0;
          while (accepted < verify) {
            const float* row = logits + static_cast<size_t>(accepted) * vocab;
            const int64_t pick = greedy_pick(row, vocab, params, ext);
            if (pick != cand[static_cast<size_t>(accepted)]) break;
            ext.push_back(pick);
            produced.emplace_back(pick, static_cast<size_t>(accepted));
            ++accepted;
          }
          profile.spec_accepted += accepted;
          if (accepted < verify || verify == 0) {
            // Rejected at row `accepted` (or nothing to verify): that row's
            // greedy pick is the correction token that finishes the round.
            const float* row = logits + static_cast<size_t>(accepted) * vocab;
            const int64_t fix = greedy_pick(row, vocab, params, ext);
            produced.emplace_back(fix, static_cast<size_t>(accepted));
          } else if (verify == K - 1) {
            // Full chain accepted: row K-1 predicts position p+K from the
            // exact greedy history (KV + d[0..K-1]), so its pick extends the
            // round to K tokens.
            const float* row = logits + static_cast<size_t>(K - 1) * vocab;
            const int64_t extra = greedy_pick(row, vocab, params, ext);
            produced.emplace_back(extra, static_cast<size_t>(K - 1));
          }
          lap(profile.sample_ms, phase);

          if (debug_spec_) {
            std::fprintf(stderr, "[spec] pos=%zu proposed=%d verify=%d accepted=%d produced=%zu",
                         position, proposed, verify, accepted, produced.size());
            for (const auto& [tok, row] : produced) std::fprintf(stderr, " t%d@r%zu", static_cast<int>(tok), row);
            std::fprintf(stderr, "\n");
          }

          bool stop_round = false;
          for (const auto& [next, row] : produced) {
            if (result.completion_tokens >= allowed) {
              result.finish_reason = "length";
              stop_round = true;
              break;
            }
            ids.push_back(next);
            ++result.completion_tokens;
            drafter.append(static_cast<int32_t>(next));
            float picked_lp = 0.0f;
            std::vector<std::pair<int64_t, float>> top;
            if (params.logprobs) {
              raw_logprobs(logits + row * vocab, vocab, next, params.top_logprobs, picked_lp, top);
            }
            if (std::find(eos.begin(), eos.end(), next) != eos.end()) {
              result.finish_reason = "stop";
              stop_round = true;
              break;
            }
            if (!emit_token(next, picked_lp, std::move(top))) {
              stop_round = true;
              break;
            }
          }
          if (stop_round) break;
        }
        result.decode_ms = result.prefill_ms > 0.0 ? elapsed_ms(after_prefill) : 0.0;
        profile.wall_ms = elapsed_ms(started);
        return result;
      }

      for (int step = 0; step < allowed; ++step) {
        const size_t seq_len = step == 0 ? ids.size() : 1;
        const size_t position = ids.size() - 1;  // last occupied position
        // NPUW LLM generate-stage staging requires the mask to cover the stored
        // past plus the current token. The CPU/GPU dynamic graph only needs the
        // current step's seq_len entries.
        const size_t mask_len = is_npu_ ? position + 1 : seq_len;
        phase = Clock::now();
        ov::Tensor in_ids(ov::element::i64, {1, seq_len});
        ov::Tensor in_mask(ov::element::i64, {1, mask_len});
        ov::Tensor in_pos(ov::element::i64, {1, seq_len});
        ov::Tensor beam(ov::element::i32, {1});
        int64_t* idp = in_ids.data<int64_t>();
        int64_t* maskp = in_mask.data<int64_t>();
        int64_t* posp = in_pos.data<int64_t>();
        for (size_t i = 0; i < mask_len; ++i) maskp[i] = 1;
        for (size_t i = 0; i < seq_len; ++i) {
          posp[i] = static_cast<int64_t>(position - static_cast<long>(seq_len) + 1 + static_cast<long>(i));
          idp[i] = ids[ids.size() - seq_len + i];
        }
        beam.data<int32_t>()[0] = 0;
        lap(profile.input_prepare_ms, phase);

        phase = Clock::now();
        req.set_tensor(compiled_.inputs()[0], in_ids);
        req.set_tensor(compiled_.inputs()[1], in_mask);
        req.set_tensor(compiled_.inputs()[2], in_pos);
        if (compiled_.inputs().size() > 3) req.set_tensor(compiled_.inputs()[3], beam);
        lap(profile.input_set_ms, phase);

        phase = Clock::now();
        req.infer();
        const double infer_ms = elapsed_ms(phase);
        if (first_token) {
          result.prefill_ms = infer_ms;
          profile.prefill_infer_ms += infer_ms;
          after_prefill = Clock::now();
        } else {
          profile.decode_infer_ms += infer_ms;
        }

        phase = Clock::now();
        ov::Tensor logits_out = req.get_tensor(compiled_.outputs()[0]);
        const float* logits = logits_out.data<float>();
        const size_t vocab = logits_out.get_size();
        lap(profile.output_ms, phase);
        phase = Clock::now();
        float picked_lp = 0.0f;
        std::vector<std::pair<int64_t, float>> top;
        const uint64_t counter = static_cast<uint64_t>(result.completion_tokens);
        const int64_t next = sample_token(logits, vocab, params, ids, counter, seed, params.logprobs, picked_lp, top);
        lap(profile.sample_ms, phase);
        ids.push_back(next);
        ++result.completion_tokens;
        if (std::find(eos.begin(), eos.end(), next) != eos.end()) {
          result.finish_reason = "stop";
          break;
        }

        // Detokenize the full sequence and emit only the stable incremental
        // suffix. A trailing U+FFFD may be an incomplete UTF-8 byte sequence
        // split across tokens: hold it back until a later token completes it.
        phase = Clock::now();
        const std::string text = detokenize_locked(ids);
        lap(profile.detokenize_ms, phase);
        size_t stable = text.size();
        while (stable >= 3 && static_cast<unsigned char>(text[stable - 3]) == 0xEF &&
               static_cast<unsigned char>(text[stable - 2]) == 0xBF &&
               static_cast<unsigned char>(text[stable - 1]) == 0xBD) {
          stable -= 3;
        }
        TokenEvent event;
        event.id = next;
        event.logprob = picked_lp;
        event.top_logprobs = std::move(top);
        if (stable >= emitted.size() && text.compare(0, emitted.size(), emitted) == 0) {
          event.text = text.substr(emitted.size(), stable - emitted.size());
          emitted.append(event.text);
        }
        if (first_token) {
          result.ttft_ms = elapsed_ms(started);
          first_token = false;
        }
        phase = Clock::now();
        const bool keep_going = on_token(event);
        lap(profile.callback_ms, phase);
        if (!keep_going) {
          result.cancelled = true;
          result.finish_reason = "cancelled";
          break;
        }
      }
      result.decode_ms = result.prefill_ms > 0.0 ? elapsed_ms(after_prefill) : 0.0;
      profile.wall_ms = elapsed_ms(started);
      return result;
    } catch (const std::exception& e) {
      result.ok = false;
      result.finish_reason = "error";
      result.error = e.what();
      return result;
    } catch (...) {
      result.ok = false;
      result.finish_reason = "error";
      result.error = "unknown native inference error";
      return result;
    }
  }

  void close() override { closed_ = true; }

 private:
  std::string detokenize_locked(const std::vector<int64_t>& ids) {
    ov::InferRequest dreq = detokenizer_.create_infer_request();
    ov::Tensor d_in(ov::element::i64, {1, ids.size()});
    std::copy(ids.begin(), ids.end(), d_in.data<int64_t>());
    dreq.set_tensor(detokenizer_.inputs()[0], d_in);
    dreq.infer();
    auto d_out = dreq.get_tensor(detokenizer_.outputs()[0]);
    return *d_out.data<std::string>();
  }

  ov::CompiledModel compiled_;
  ov::CompiledModel tokenizer_;
  ov::CompiledModel detokenizer_;
  bool is_npu_ = false;
  int context_length_ = 4096;
  int max_prompt_length_ = 0;
  int spec_tokens_ = 0;
  bool debug_spec_ = false;
  bool closed_ = false;
  // Pooled NPU request: the first infer of any fresh InferRequest pays ~1.3s
  // on 3720 (driver graph setup + KV backing), so every user request reuses
  // this one and reset_state() before each generation. Guarded by
  // infer_mutex_ like all other request use.
  ov::InferRequest pooled_req_;
  std::mutex infer_mutex_;
  std::mutex tok_mutex_;
};

class OpenVinoBackend : public Backend {
 public:
  const char* name() const override { return "openvino"; }

  bool available(std::string& reason) const override {
    try {
      ov::Core core;
      const auto devices = core.get_available_devices();
      reason = devices.empty() ? "no OpenVINO device" : "openvino devices: " + join_devices(devices);
      return !devices.empty();
    } catch (const std::exception& e) {
      reason = e.what();
      return false;
    }
  }

  std::unique_ptr<Model> load(const ModelSpec& spec, std::string& error) override {
    try {
      ov::Core core;
      // openvino_tokenizer IR uses extension ops (SpecialTokensSplit etc.)
      // registered by the openvino_tokenizers shared library. openvino.genai
      // locates it via OPENVINO_TOKENIZERS_PATH_GENAI; we follow the same
      // convention (the Python layer sets it before calling load()).
      if (const char* tok_ext = std::getenv("OPENVINO_TOKENIZERS_PATH_GENAI"); tok_ext != nullptr && *tok_ext != '\0') {
        core.add_extension(tok_ext);
      }
      const std::string dir = spec.path;
      auto model = core.read_model(dir + "/openvino_model.xml", dir + "/openvino_model.bin");
      ov::AnyMap compile_props;
      int effective_context = spec.max_context > 0 ? spec.max_context : 4096;
      int compiled_prompt_limit = 0;
      int spec_tokens = 0;
      if (spec.device.find("NPU") != std::string::npos) {
        // NPU cannot compile the dynamic (?,?) IR directly ("Upper bounds are
        // not specified"); the official genai path compiles it as an NPUW LLM
        // graph with static-shape reshaping driven by these properties. KV
        // axes follow genai get_kv_axes_pos over the rank-4 ReadValue initial
        // state [?,8,0,128] (batch, kv_heads, seq, head_dim).
        size_t batch_axis = 0, seq_axis = 2;
        for (const auto& op : model->get_ops()) {
          if (op->get_type_name() != "ReadValue" || op->get_input_size() < 1) continue;
          const auto shape = op->get_input_partial_shape(0);
          if (shape.rank().is_dynamic() || shape.rank().get_length() != 4) continue;
          size_t cand_batch = batch_axis, cand_seq = seq_axis;
          bool has_seq = false;
          for (size_t i = 0; i < 4; i++) {
            if (shape[i] == 0) {
              cand_seq = i;
              has_seq = true;
            } else if (shape[i].is_dynamic()) {
              cand_batch = i;
            }
          }
          if (!has_seq) continue;
          batch_axis = cand_batch;
          seq_axis = cand_seq;
          break;
        }
        compile_props["NPU_USE_NPUW"] = std::string("YES");
        compile_props["NPUW_LLM"] = std::string("YES");
        compile_props["NPUW_LLM_BATCH_DIM"] = batch_axis;
        compile_props["NPUW_LLM_SEQ_LEN_DIM"] = seq_axis;
        if (spec.npu_max_prompt_len < 0 || spec.npu_min_response_len < 0 || spec.npu_compiler_dq < -1 ||
            spec.npu_compiler_dq > 1) {
          throw std::invalid_argument("invalid NPU LLM compilation settings");
        }
        // NPU 3720 (Meteor Lake) defaults to compiler dynamic quantization.
        // On this INT8 IR that path is ~3x slower per decode step than FP16
        // compute, with identical logits. Other architectures keep their
        // driver default; callers can tune the static KV windows explicitly
        // or force compiler dynamic quantization on/off for benchmarking.
        std::string arch;
        try {
          arch = core.get_property(spec.device, "DEVICE_ARCHITECTURE").as<std::string>();
        } catch (const std::exception&) {
          // Composite/virtual devices may not expose an architecture.
        }
        const bool legacy_npu = arch == "3720";
        if (spec.npu_compiler_dq == 1) {
          compile_props["NPU_COMPILER_DYNAMIC_QUANTIZATION"] = std::string("YES");
        } else if (spec.npu_compiler_dq == 0 || legacy_npu) {
          compile_props["NPU_COMPILER_DYNAMIC_QUANTIZATION"] = std::string("NO");
        }
        // NPUW_FOLD packs matched layers into callable functions. On NPU 3720
        // the per-call prologue/epilogue (tensor re-binding plus closure
        // unpack) dominates decode: measured 1.02s/step folded vs 0.047s
        // unfolded on Qwen3-1.7B. Unfolding compiles every layer inline, so
        // the first compile takes ~3min; the NPUW_CACHE_DIR below makes that
        // a one-time cost (~7s warm load).
        if (spec.npu_fold == 1) {
          compile_props["NPUW_FOLD"] = std::string("YES");
        } else if (spec.npu_fold == 0 || legacy_npu) {
          compile_props["NPUW_FOLD"] = std::string("NO");
        }
        // Persist NPUW compiler outputs next to the model. Without this the
        // unfolded graph would recompile on every process start. A read-only
        // model directory only costs the cache (loading still works). The
        // speculative K, the static KV windows, and the tile count all change
        // the compiled graph, so each combination gets its own directory: a
        // K=1 and a K=8 graph, or a 64-token and a 128-token window, must
        // never share one.
        std::error_code cache_ec;
        std::filesystem::path cache_dir = std::filesystem::path(dir) / "npu_cache";
        if (spec.npu_spec_tokens > 1) {
          spec_tokens = spec.npu_spec_tokens;
          compile_props["NPUW_LLM_MAX_GENERATION_TOKEN_LEN"] = static_cast<uint32_t>(spec_tokens);
          cache_dir = std::filesystem::path(dir) / ("npu_cache_spec" + std::to_string(spec_tokens));
        }
        // These windows are compile-time constants for the NPUW LLM graph;
        // neither genai's token-level attention hint nor PYRAMID generated a
        // faster graph here. NPUW rounds both dimensions up to 64. On 3720
        // the per-request prefill fixed cost scales with the prompt window
        // (measured 106ms@64, 147ms@128, 322ms@256, 645ms@512), so the
        // default prefers 256 tokens (~400-600 Chinese characters); raise
        // npu_max_prompt_len for longer prompts, paying the extra per-request
        // cost.
        const uint32_t default_prompt = legacy_npu ? 256 : 1024;
        const uint32_t default_response = legacy_npu ? 64 : 128;
        const uint32_t prompt_len =
            spec.npu_max_prompt_len > 0 ? static_cast<uint32_t>(spec.npu_max_prompt_len) : default_prompt;
        const uint32_t response_len =
            spec.npu_min_response_len > 0 ? static_cast<uint32_t>(spec.npu_min_response_len) : default_response;
        const auto align64 = [](uint32_t value) { return ((value + 63u) / 64u) * 64u; };
        const uint32_t compiled_prompt = align64(prompt_len);
        const uint32_t compiled_response = align64(response_len);
        // Name the cache after the exact compiled window so toggling
        // npu_max_prompt_len/npu_min_response_len never recompiles or, worse,
        // silently reuses a graph compiled for another window.
        cache_dir = std::filesystem::path(cache_dir.string() + "_w" + std::to_string(compiled_prompt) + "x" +
                                           std::to_string(compiled_response));
        // NPU 3720 has two compute tiles but NPUW keeps single-tile baseline
        // settings for it; npu_tiles>0 forces the driver's NPU_TILES value
        // (benchmarking hook, same cache-key treatment as the windows).
        if (spec.npu_tiles > 0) {
          compile_props["NPU_TILES"] = spec.npu_tiles;
          cache_dir = std::filesystem::path(cache_dir.string() + "_t" + std::to_string(spec.npu_tiles));
        }
        if (!spec.npu_prefill_hint.empty()) {
          compile_props["NPUW_LLM_PREFILL_HINT"] = spec.npu_prefill_hint;
          cache_dir = std::filesystem::path(cache_dir.string() + "_ph" + spec.npu_prefill_hint);
        }
        if (std::filesystem::create_directories(cache_dir, cache_ec) || !cache_ec) {
          compile_props["NPUW_CACHE_DIR"] = cache_dir.string();
        }
        compile_props["NPUW_LLM_MAX_PROMPT_LEN"] = compiled_prompt;
        compile_props["NPUW_LLM_MIN_RESPONSE_LEN"] = compiled_response;
        effective_context = static_cast<int>(compiled_prompt + compiled_response);
        compiled_prompt_limit = static_cast<int>(compiled_prompt);
      }
      auto compiled = core.compile_model(model, spec.device, compile_props);
      ov::CompiledModel tokenizer;
      ov::CompiledModel detokenizer;
      const bool has_tok = file_exists(dir + "/openvino_tokenizer.xml");
      const bool has_detok = file_exists(dir + "/openvino_detokenizer.xml");
      if (has_tok) tokenizer = core.compile_model(core.read_model(dir + "/openvino_tokenizer.xml"), "CPU");
      if (has_detok) detokenizer = core.compile_model(core.read_model(dir + "/openvino_detokenizer.xml"), "CPU");
      if (!has_tok || !has_detok) {
        error = "model dir lacks openvino_tokenizer/detokenizer IR: " + dir;
        return nullptr;
      }
      error.clear();
      const bool is_npu = spec.device.find("NPU") != std::string::npos;
      auto ovm = std::make_unique<OpenVinoModel>(std::move(compiled), std::move(tokenizer), std::move(detokenizer),
                                                is_npu, effective_context, compiled_prompt_limit, spec_tokens);
      ovm->warmup();
      return ovm;
    } catch (const std::exception& e) {
      error = std::string("load failed on ") + spec.device + ": " + e.what();
      return nullptr;
    }
  }

 private:
  static bool file_exists(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
  }
};

}  // namespace

std::unique_ptr<Backend> make_openvino_backend() { return std::make_unique<OpenVinoBackend>(); }

}  // namespace jingshe
