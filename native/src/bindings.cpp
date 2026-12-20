// pybind11 bindings: exposes the C++ kernel contract to the Python service layer.
// The Python engine talks to this module; inference itself stays in C++.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "jingshe/backend.h"

namespace py = pybind11;

namespace {

struct PyGenerationParams {
  int max_tokens = 256;
  float temperature = 0.7f;
  float top_p = 1.0f;
  std::vector<std::string> stop;
  int top_k = 0;
  float min_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  int penalty_last_n = 64;
  int64_t seed = -1;
  std::map<uint32_t, float> logit_bias;
  float tfs = 0.0f;
  float typical = 0.0f;
  float top_a = 0.0f;
  float xtc_probability = 0.0f;
  float xtc_threshold = 0.1f;
  float dynatemp_min = 0.0f;
  float dynatemp_max = 0.0f;
  float dynatemp_exponent = 1.0f;
  float smoothing_factor = 0.0f;
  float smoothing_curve = 1.0f;
  bool logprobs = false;
  int top_logprobs = 0;
  int max_context = 4096;
  int max_prompt_length = 0;
  std::vector<int64_t> eos_token_ids;
};

jingshe::GenerationParams to_cpp(const PyGenerationParams& p) {
  jingshe::GenerationParams out;
  out.max_tokens = p.max_tokens;
  out.temperature = p.temperature;
  out.top_p = p.top_p;
  out.stop = p.stop;
  out.top_k = p.top_k;
  out.min_p = p.min_p;
  out.repetition_penalty = p.repetition_penalty;
  out.presence_penalty = p.presence_penalty;
  out.frequency_penalty = p.frequency_penalty;
  out.penalty_last_n = p.penalty_last_n;
  out.seed = p.seed;
  out.logit_bias = p.logit_bias;
  out.tfs = p.tfs;
  out.typical = p.typical;
  out.top_a = p.top_a;
  out.xtc_probability = p.xtc_probability;
  out.xtc_threshold = p.xtc_threshold;
  out.dynatemp_min = p.dynatemp_min;
  out.dynatemp_max = p.dynatemp_max;
  out.dynatemp_exponent = p.dynatemp_exponent;
  out.smoothing_factor = p.smoothing_factor;
  out.smoothing_curve = p.smoothing_curve;
  out.logprobs = p.logprobs;
  out.top_logprobs = p.top_logprobs;
  out.max_context = p.max_context;
  out.max_prompt_length = p.max_prompt_length;
  out.eos_token_ids = p.eos_token_ids;
  return out;
}

// Returns true to continue, false when Python explicitly returned False.
// A None return (e.g. list.append) counts as "keep going".
bool truthy_continue(const py::object& value) {
  if (value.is_none()) return true;
  return py::cast<bool>(value);
}

class PyModel {
 public:
  explicit PyModel(std::unique_ptr<jingshe::Model> model) : model_(std::move(model)) {}

  // Legacy text-only entry point. The GIL is released while C++ infers; the
  // callback briefly reacquires it for each produced token.
  bool generate(const std::string& prompt, const PyGenerationParams& params, const py::function& on_token) {
    std::string cb_error;
    bool callback_failed = false;
    bool ok = false;
    {
      py::gil_scoped_release release;
      ok = model_->generate(prompt, to_cpp(params), [&](const std::string& token) {
        py::gil_scoped_acquire gil;
        try {
          return truthy_continue(on_token(token));
        } catch (const py::error_already_set& e) {
          cb_error = e.what();
          callback_failed = true;
          return false;
        } catch (const std::exception& e) {
          cb_error = e.what();
          callback_failed = true;
          return false;
        }
      });
    }
    if (callback_failed) throw std::runtime_error("on_token callback failed: " + cb_error);
    return ok;
  }

  // Full sampler + per-token logprobs/timings. Returns a dict; token callback
  // receives {"text", "id", "logprob", "top_logprobs": [(id, logprob), ...]}.
  py::dict generate_detailed(const std::string& prompt, const PyGenerationParams& params,
                             const py::function& on_token) {
    jingshe::GenerationResult result;
    std::string cb_error;
    {
      py::gil_scoped_release release;
      result = model_->generate_detailed(prompt, to_cpp(params), [&](const jingshe::TokenEvent& event) {
        py::gil_scoped_acquire gil;
        try {
          py::dict payload;
          payload["text"] = event.text;
          payload["id"] = event.id;
          payload["logprob"] = event.logprob;
          py::list top;
          for (const auto& [id, lp] : event.top_logprobs) top.append(py::make_tuple(id, lp));
          payload["top_logprobs"] = top;
          return truthy_continue(on_token(payload));
        } catch (const py::error_already_set& e) {
          cb_error = e.what();
          return false;
        } catch (const std::exception& e) {
          cb_error = e.what();
          return false;
        }
      });
    }
    if (!cb_error.empty()) {
      result.ok = false;
      result.finish_reason = "error";
      result.error = "on_token callback failed: " + cb_error;
    }
    py::dict out;
    out["ok"] = result.ok;
    out["cancelled"] = result.cancelled;
    out["finish_reason"] = result.finish_reason;
    out["error"] = result.error;
    out["prompt_tokens"] = result.prompt_tokens;
    out["completion_tokens"] = result.completion_tokens;
    out["prefill_ms"] = result.prefill_ms;
    out["decode_ms"] = result.decode_ms;
    out["ttft_ms"] = result.ttft_ms;
    const auto& p = result.profile;
    py::dict profile;
    profile["lock_ms"] = p.lock_ms;
    profile["tokenize_ms"] = p.tokenize_ms;
    profile["request_create_ms"] = p.request_create_ms;
    profile["baseline_detokenize_ms"] = p.baseline_detokenize_ms;
    profile["input_prepare_ms"] = p.input_prepare_ms;
    profile["input_set_ms"] = p.input_set_ms;
    profile["prefill_infer_ms"] = p.prefill_infer_ms;
    profile["decode_infer_ms"] = p.decode_infer_ms;
    profile["output_ms"] = p.output_ms;
    profile["sample_ms"] = p.sample_ms;
    profile["detokenize_ms"] = p.detokenize_ms;
    profile["callback_ms"] = p.callback_ms;
    profile["wall_ms"] = p.wall_ms;
    profile["spec_rounds"] = p.spec_rounds;
    profile["spec_proposed"] = p.spec_proposed;
    profile["spec_accepted"] = p.spec_accepted;
    out["profile"] = profile;
    return out;
  }

  std::vector<int64_t> tokenize(const std::string& text) { return model_->tokenize(text); }

  std::string detokenize(const std::vector<int64_t>& ids) { return model_->detokenize(ids); }

  int context_length() const { return model_->context_length(); }

  int max_prompt_length() const { return model_->max_prompt_length(); }

  void close() { model_->close(); }

 private:
  std::unique_ptr<jingshe::Model> model_;
};

class PyBackend {
 public:
  explicit PyBackend(std::unique_ptr<jingshe::Backend> backend) : backend_(std::move(backend)) {}

  std::string name() const { return backend_->name(); }

  py::tuple available() const {
    std::string reason;
    const bool ok = backend_->available(reason);
    return py::make_tuple(ok, reason);
  }

  // Throws std::runtime_error (RuntimeError in Python) when loading fails.
  PyModel* load(const std::string& path, const std::string& alias, const std::string& device, int max_context,
                int npu_max_prompt_len, int npu_min_response_len, int npu_compiler_dq, int npu_fold,
                int npu_spec_tokens, int npu_tiles, const std::string& npu_prefill_hint) {
    jingshe::ModelSpec spec;
    spec.path = path;
    spec.alias = alias;
    spec.device = device;
    spec.max_context = max_context;
    spec.npu_max_prompt_len = npu_max_prompt_len;
    spec.npu_min_response_len = npu_min_response_len;
    spec.npu_compiler_dq = npu_compiler_dq;
    spec.npu_fold = npu_fold;
    spec.npu_spec_tokens = npu_spec_tokens;
    spec.npu_tiles = npu_tiles;
    spec.npu_prefill_hint = npu_prefill_hint;
    std::string error;
    auto model = backend_->load(spec, error);
    if (!model) {
      throw std::runtime_error(error.empty() ? "load failed" : error);
    }
    return new PyModel(std::move(model));
  }

 private:
  std::unique_ptr<jingshe::Backend> backend_;
};

}  // namespace

PYBIND11_MODULE(jingshe_kernel, m) {
  m.doc() = "jingshe native inference kernel";

  py::class_<PyGenerationParams>(m, "GenerationParams")
      .def(py::init<>())
      .def_readwrite("max_tokens", &PyGenerationParams::max_tokens)
      .def_readwrite("temperature", &PyGenerationParams::temperature)
      .def_readwrite("top_p", &PyGenerationParams::top_p)
      .def_readwrite("stop", &PyGenerationParams::stop)
      .def_readwrite("top_k", &PyGenerationParams::top_k)
      .def_readwrite("min_p", &PyGenerationParams::min_p)
      .def_readwrite("repetition_penalty", &PyGenerationParams::repetition_penalty)
      .def_readwrite("presence_penalty", &PyGenerationParams::presence_penalty)
      .def_readwrite("frequency_penalty", &PyGenerationParams::frequency_penalty)
      .def_readwrite("penalty_last_n", &PyGenerationParams::penalty_last_n)
      .def_readwrite("seed", &PyGenerationParams::seed)
      .def_readwrite("logit_bias", &PyGenerationParams::logit_bias)
      .def_readwrite("tfs", &PyGenerationParams::tfs)
      .def_readwrite("typical", &PyGenerationParams::typical)
      .def_readwrite("top_a", &PyGenerationParams::top_a)
      .def_readwrite("xtc_probability", &PyGenerationParams::xtc_probability)
      .def_readwrite("xtc_threshold", &PyGenerationParams::xtc_threshold)
      .def_readwrite("dynatemp_min", &PyGenerationParams::dynatemp_min)
      .def_readwrite("dynatemp_max", &PyGenerationParams::dynatemp_max)
      .def_readwrite("dynatemp_exponent", &PyGenerationParams::dynatemp_exponent)
      .def_readwrite("smoothing_factor", &PyGenerationParams::smoothing_factor)
      .def_readwrite("smoothing_curve", &PyGenerationParams::smoothing_curve)
      .def_readwrite("logprobs", &PyGenerationParams::logprobs)
      .def_readwrite("top_logprobs", &PyGenerationParams::top_logprobs)
      .def_readwrite("max_context", &PyGenerationParams::max_context)
      .def_readwrite("max_prompt_length", &PyGenerationParams::max_prompt_length)
      .def_readwrite("eos_token_ids", &PyGenerationParams::eos_token_ids);

  py::class_<PyModel>(m, "Model")
      .def("generate", &PyModel::generate)
      .def("generate_detailed", &PyModel::generate_detailed)
      .def("tokenize", &PyModel::tokenize)
      .def("detokenize", &PyModel::detokenize)
      .def("context_length", &PyModel::context_length)
      .def("max_prompt_length", &PyModel::max_prompt_length)
      .def("close", &PyModel::close);

  py::class_<PyBackend>(m, "Backend")
      .def("name", &PyBackend::name)
      .def("available", &PyBackend::available)
      .def("load", &PyBackend::load, py::arg("path"), py::arg("alias"), py::arg("device"), py::arg("max_context") = 4096,
           py::arg("npu_max_prompt_len") = 0, py::arg("npu_min_response_len") = 0, py::arg("npu_compiler_dq") = -1,
           py::arg("npu_fold") = -1, py::arg("npu_spec_tokens") = 0, py::arg("npu_tiles") = 0,
           py::arg("npu_prefill_hint") = "", py::return_value_policy::take_ownership);

  m.def("make_mock_backend", [] { return PyBackend(jingshe::make_mock_backend()); },
        py::return_value_policy::take_ownership);
#ifdef JINGSHE_WITH_OPENVINO
  m.def("make_openvino_backend", [] { return PyBackend(jingshe::make_openvino_backend()); },
        py::return_value_policy::take_ownership);
#endif
}
