// OpenVINO kernel placeholder: device probing and model compilation are wired,
// autoregressive generation is not yet implemented (see TODO below).
#include "jingshe/backend.h"

#include <openvino/core/model.hpp>
#include <openvino/openvino.hpp>

namespace jingshe {
namespace {

ov::Precision to_precision(const std::string& p) {
  if (p == "fp32") return ov::Precision::FP32;
  if (p == "int8") return ov::Precision::INT8;
  if (p == "int4") return ov::Precision::INT4;
  return ov::Precision::FP16;
}

class OpenVinoModel : public Model {
 public:
  OpenVinoModel(std::shared_ptr<ov::Model> model, ov::CompiledModel compiled)
      : model_(std::move(model)), compiled_(std::move(compiled)) {}

  bool generate(const std::string& prompt, const GenerationParams& params,
                const TokenCallback& on_token) override {
    (void)prompt;
    (void)params;
    (void)on_token;
    // TODO(native): run the decoder loop (KV cache, sampler, stop sequences).
    return false;
  }

 private:
  std::shared_ptr<ov::Model> model_;
  ov::CompiledModel compiled_;
};

class OpenVinoBackend : public Backend {
 public:
  const char* name() const override { return "openvino"; }

  bool available(std::string& reason) const override {
    try {
      ov::Core core;
      const auto devices = core.get_available_devices();
      reason = devices.empty() ? "no OpenVINO device" : "openvino devices: " + join(devices);
      return !devices.empty();
    } catch (const std::exception& e) {
      reason = e.what();
      return false;
    }
  }

  std::unique_ptr<Model> load(const ModelSpec& spec, std::string& error) override {
    try {
      ov::Core core;
      auto model = std::make_shared<ov::Model>(core.compile_model(spec.path, spec.device));
      auto compiled = core.compile_model(model, spec.device,
                                         {{ov::hint::model_precision(), to_precision(spec.precision)}});
      error.clear();
      return std::make_unique<OpenVinoModel>(model, std::move(compiled));
    } catch (const std::exception& e) {
      error = std::string("compile failed on ") + spec.device + ": " + e.what();
      return nullptr;
    }
  }

 private:
  static std::string join(const std::vector<std::string>& v) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
      if (i) out += ", ";
      out += v[i];
    }
    return out;
  }
};

}  // namespace

std::unique_ptr<Backend> make_openvino_backend() { return std::make_unique<OpenVinoBackend>(); }

}  // namespace jingshe