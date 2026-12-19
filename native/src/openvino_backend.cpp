// OpenVINO kernel: autoregressive generation for stateful (ReadValue/Assign KV
// cache) OpenVINO IR models such as the OpenVINO-int8-ov Qwen3 exports.
//
// The compiled model keeps the KV cache in Assign/ReadValue state; each
// generate() call creates a fresh InferRequest so it owns an independent
// cache. Tokenization/detokenization run through the companion
// openvino_tokenizer / openvino_detokenizer IR models on CPU.
#include "jingshe/backend.h"

#include <openvino/openvino.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace jingshe {
namespace {

// Qwen3 EOS token id (config.json eos_token_id).
constexpr int64_t kQwenEosTokenId = 151645;

std::string join_devices(const std::vector<std::string>& devices) {
  std::string out;
  for (size_t i = 0; i < devices.size(); ++i) {
    if (i) out += ", ";
    out += devices[i];
  }
  return out;
}

// Greedy when temperature <= 0; otherwise temperature-scaled sampling with
// optional nucleus (top_p) filtering.
int sample_token(const float* logits, size_t n, float temperature, float top_p) {
  if (temperature <= 0.0f) {
    return static_cast<int>(std::max_element(logits, logits + n) - logits);
  }
  std::vector<float> probs(n);
  float max_logit = *std::max_element(logits, logits + n);
  float sum = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    probs[i] = std::exp((logits[i] - max_logit) / temperature);
    sum += probs[i];
  }
  for (float& p : probs) p /= sum;

  if (top_p >= 1.0f) {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::mt19937 gen(std::random_device{}());
    float r = dist(gen);
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
      acc += probs[i];
      if (r <= acc) return static_cast<int>(i);
    }
    return static_cast<int>(n - 1);
  }

  // Nucleus: keep the smallest set of tokens whose cumulative mass >= top_p.
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return probs[a] > probs[b]; });
  std::vector<std::pair<size_t, float>> kept;
  float acc = 0.0f;
  for (size_t idx : order) {
    kept.emplace_back(idx, probs[idx]);
    acc += probs[idx];
    if (acc >= top_p) break;
  }
  float kept_sum = 0.0f;
  for (auto& [_, p] : kept) kept_sum += p;
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::mt19937 gen(std::random_device{}());
  float r = dist(gen) * kept_sum;
  acc = 0.0f;
  for (auto& [idx, p] : kept) {
    acc += p;
    if (r <= acc) return static_cast<int>(idx);
  }
  return static_cast<int>(kept.front().first);
}

class OpenVinoModel : public Model {
 public:
  OpenVinoModel(ov::CompiledModel compiled, ov::CompiledModel tokenizer, ov::CompiledModel detokenizer,
                bool is_npu)
      : compiled_(std::move(compiled)), tokenizer_(std::move(tokenizer)), detokenizer_(std::move(detokenizer)),
        is_npu_(is_npu) {}

  bool generate(const std::string& prompt, const GenerationParams& params,
                const TokenCallback& on_token) override {
    try {
      // --- tokenize prompt ---
      std::vector<int64_t> ids;
      {
        ov::InferRequest req = tokenizer_.create_infer_request();
        ov::Tensor in(ov::element::string, {1});
        *in.data<std::string>() = prompt;
        req.set_tensor(tokenizer_.inputs()[0], in);
        req.infer();
        auto out = req.get_tensor(tokenizer_.outputs()[0]);  // input_ids
        const int64_t* p = out.data<int64_t>();
        ids.assign(p, p + out.get_size());
      }
      if (ids.empty()) return false;

      // --- fresh InferRequest: owns an independent KV cache state ---
      ov::InferRequest req = compiled_.create_infer_request();

      std::string emitted;
      std::string prev_text;
      for (int step = 0; step < params.max_tokens; ++step) {
        const size_t seq_len = step == 0 ? ids.size() : 1;
        const size_t position = ids.size() - 1;  // last occupied position
        // NPUW LLM generate-stage staging requires the mask to cover the stored
        // past plus the current token (llm_infer_request.cpp:277). The plain
        // CPU/GPU dynamic graph only needs the current step's seq_len entries.
        const size_t mask_len = is_npu_ ? position + 1 : seq_len;
        ov::Tensor in_ids(ov::element::i64, {1, static_cast<size_t>(seq_len)});
        ov::Tensor in_mask(ov::element::i64, {1, mask_len});
        ov::Tensor in_pos(ov::element::i64, {1, static_cast<size_t>(seq_len)});
        ov::Tensor beam(ov::element::i32, {1});
        int64_t* idp = in_ids.data<int64_t>();
        int64_t* maskp = in_mask.data<int64_t>();
        int64_t* posp = in_pos.data<int64_t>();
        for (size_t i = 0; i < mask_len; ++i) maskp[i] = 1;
        for (size_t i = 0; i < seq_len; ++i) {
          posp[i] = static_cast<int64_t>(position - static_cast<long>(seq_len) + 1 + i);
          idp[i] = ids[ids.size() - static_cast<size_t>(seq_len) + i];
        }
        beam.data<int32_t>()[0] = 0;
        req.set_tensor(compiled_.inputs()[0], in_ids);
        req.set_tensor(compiled_.inputs()[1], in_mask);
        req.set_tensor(compiled_.inputs()[2], in_pos);
        if (compiled_.inputs().size() > 3) req.set_tensor(compiled_.inputs()[3], beam);
        req.infer();

        ov::Tensor logits_out = req.get_tensor(compiled_.outputs()[0]);
        const float* logits = logits_out.data<float>();
        const size_t vocab = logits_out.get_size();
        const int64_t next = sample_token(logits, vocab, params.temperature, params.top_p);
        ids.push_back(next);
        if (next == kQwenEosTokenId) break;

        // detokenize the full sequence and emit the incremental suffix
        std::string text;
        {
          ov::InferRequest dreq = detokenizer_.create_infer_request();
          ov::Tensor d_in(ov::element::i64, {1, ids.size()});
          std::copy(ids.begin(), ids.end(), d_in.data<int64_t>());
          dreq.set_tensor(detokenizer_.inputs()[0], d_in);
          dreq.infer();
          auto d_out = dreq.get_tensor(detokenizer_.outputs()[0]);
          text = *d_out.data<std::string>();
        }
        if (text.size() > prev_text.size() && text.compare(0, prev_text.size(), prev_text) == 0) {
          const std::string suffix = text.substr(prev_text.size());
          prev_text = text;
          emitted += suffix;
          if (!on_token(suffix)) return false;
          bool stopped = false;
          for (const auto& s : params.stop) {
            if (!s.empty() && emitted.find(s) != std::string::npos) { stopped = true; break; }
          }
          if (stopped) break;
        }
      }
      return true;
    } catch (const std::exception&) {
      return false;
    }
  }

 private:
  ov::CompiledModel compiled_;
  ov::CompiledModel tokenizer_;
  ov::CompiledModel detokenizer_;
  bool is_npu_ = false;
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
      if (const char* tok_ext = std::getenv("OPENVINO_TOKENIZERS_PATH_GENAI");
          tok_ext != nullptr && *tok_ext != '\0') {
        core.add_extension(tok_ext);
      }
      const std::string dir = spec.path;
      auto model = core.read_model(dir + "/openvino_model.xml", dir + "/openvino_model.bin");
      ov::AnyMap compile_props;
      if (spec.device.find("NPU") != std::string::npos) {
        // NPU cannot compile the dynamic (?,?) IR directly ("Upper bounds are
        // not specified"); the official genai path compiles it as an NPUW LLM
        // graph with static-shape reshaping driven by these properties
        // (openvino.genai utils.cpp update_npu_config + get_kv_axes_pos).
        // KV axes follow genai get_kv_axes_pos over the rank-4 ReadValue
        // initial state [?,8,0,128] (batch, kv_heads, seq, head_dim):
        // zero-length axis -> seq (2), dynamic axis -> batch (0).
        size_t batch_axis = 0, seq_axis = 2;
        for (const auto& op : model->get_ops()) {
          if (op->get_type_name() != "ReadValue" || op->get_input_size() < 1) continue;
          const auto shape = op->get_input_partial_shape(0);
          if (shape.rank().is_dynamic() || shape.rank().get_length() != 4) continue;
          size_t cand_batch = batch_axis, cand_seq = seq_axis;
          bool has_seq = false;
          for (size_t i = 0; i < 4; i++) {
            if (shape[i] == 0) { cand_seq = i; has_seq = true; }
            else if (shape[i].is_dynamic()) { cand_batch = i; }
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
        compile_props["NPUW_LLM_MAX_PROMPT_LEN"] = uint32_t(1024);
        compile_props["NPUW_LLM_MIN_RESPONSE_LEN"] = uint32_t(128);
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
      return std::make_unique<OpenVinoModel>(std::move(compiled), std::move(tokenizer), std::move(detokenizer),
                                             is_npu);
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
