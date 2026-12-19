#include "jingshe/backend.h"

namespace jingshe {
namespace {

class MockModel : public Model {
 public:
  explicit MockModel(std::string alias) : alias_(std::move(alias)) {}

  bool generate(const std::string& prompt, const GenerationParams& params,
                const TokenCallback& on_token) override {
    (void)params;
    const std::string text = "[mock] echo: " + prompt;
    return on_token(text);
  }

 private:
  std::string alias_;
};

class MockBackend : public Backend {
 public:
  const char* name() const override { return "mock"; }

  bool available(std::string& reason) const override {
    reason = "always available";
    return true;
  }

  std::unique_ptr<Model> load(const ModelSpec& spec, std::string& error) override {
    error.clear();
    return std::make_unique<MockModel>(spec.alias.empty() ? spec.path : spec.alias);
  }
};

}  // namespace

std::unique_ptr<Backend> make_mock_backend() { return std::make_unique<MockBackend>(); }

}  // namespace jingshe