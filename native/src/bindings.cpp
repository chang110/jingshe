// pybind11 bindings: exposes the C++ kernel contract to the Python service layer.
// The Python engine talks to this module; inference itself stays in C++.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "jingshe/backend.h"

namespace py = pybind11;

namespace {

struct PyGenerationParams {
  int max_tokens = 256;
  float temperature = 0.7f;
  float top_p = 1.0f;
  std::vector<std::string> stop;
};

jingshe::GenerationParams to_cpp(const PyGenerationParams& p) {
  return jingshe::GenerationParams{p.max_tokens, p.temperature, p.top_p, p.stop};
}

class PyModel {
 public:
  explicit PyModel(std::unique_ptr<jingshe::Model> model) : model_(std::move(model)) {}

  // Runs generation, invoking on_token for each produced token. Returns false
  // if the backend stopped early (callback asked to stop or backend failure).
  bool generate(const std::string& prompt, const PyGenerationParams& params, const py::function& on_token) {
    py::gil_scoped_acquire gil;
    return model_->generate(prompt, to_cpp(params), [&](const std::string& token) {
      on_token(token);
      return true;
    });
  }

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
  PyModel* load(const std::string& path, const std::string& alias, const std::string& device) {
    jingshe::ModelSpec spec;
    spec.path = path;
    spec.alias = alias;
    spec.device = device;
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
      .def_readwrite("stop", &PyGenerationParams::stop);

  py::class_<PyModel>(m, "Model")
      .def("generate", &PyModel::generate)
      .def("close", &PyModel::close);

  py::class_<PyBackend>(m, "Backend")
      .def("name", &PyBackend::name)
      .def("available", &PyBackend::available)
      .def("load", &PyBackend::load, py::return_value_policy::take_ownership);

  m.def("make_mock_backend", [] { return PyBackend(jingshe::make_mock_backend()); },
        py::return_value_policy::take_ownership);
#ifdef JINGSHE_WITH_OPENVINO
  m.def("make_openvino_backend", [] { return PyBackend(jingshe::make_openvino_backend()); },
        py::return_value_policy::take_ownership);
#endif
}