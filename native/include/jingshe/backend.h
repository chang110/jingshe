// Kernel-side contract shared by every NPU backend.
// The Python layer (src/jingshe/engine) mirrors this interface; keeping the two in
// step lets a backend move from Python to C++ without changing the service API.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace jingshe {

struct ModelSpec {
  std::string path;
  std::string alias;
  std::string device{"NPU"};
  std::string precision{"fp16"};
  int max_context{4096};
};

struct GenerationParams {
  int max_tokens{256};
  float temperature{0.7f};
  float top_p{1.0f};
  std::vector<std::string> stop;
};

using TokenCallback = std::function<bool(const std::string&)>;

class Model {
 public:
  virtual ~Model() = default;
  // Returns false if the callback asked to stop.
  virtual bool generate(const std::string& prompt, const GenerationParams& params,
                        const TokenCallback& on_token) = 0;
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