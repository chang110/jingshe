# 开发

## 环境

要求 Python ≥ 3.11（本机验证于 3.14.2）。依赖很少：`fastapi`、`uvicorn`、`pydantic`；测试加 `pytest` + `httpx`；OpenVINO 是可选 extra。

```powershell
uv venv .venv
uv pip install -e ".[dev]"                    # 只跑 mock 链路
uv pip install -e ".[dev,openvino]"           # 需要 OpenVINO 时
```

包以 `src/` 布局安装，`pytest` 的 `pythonpath` 已指向 `src`，所以不装包也能跑测试（`pyproject.toml` 里 `[tool.pytest.ini_options]`）。

## 测试

```powershell
.venv\Scripts\python.exe -m pytest -q          # 全量，约 1 秒
.venv\Scripts\python.exe -m pytest tests/test_api.py -q
```

三个文件各管一层：

| 文件 | 覆盖 |
| --- | --- |
| `tests/test_config.py` | 示例配置能加载、别名默认取文件名、kebab-case 映射、未知字段被拒 |
| `tests/test_engine.py` | mock 生成与流式、未知模型报错、重复别名被拒、`health()` 不触发加载 |
| `tests/test_api.py` | `/health`、`/v1/models`、非流式与流式聊天、404、鉴权 |

测试用 `backend: "mock"`，不依赖任何设备或第三方库，CI 上可直接跑。改后端契约时，这三个文件是第一道回归网。

`fastapi.testclient` 在新版 httpx 下会打一条 `StarletteDeprecationWarning`，是上游弃用提示，与本项目无关。

## 原生内核

```powershell
cmake -S native -B native/build               # 只构建 mock 后端
cmake -S native -B native/build -DJINGSHE_WITH_OPENVINO=ON
cmake --build native/build
```

不开启 `JINGSHE_WITH_PYTHON` 时产出静态库 `libjingshe_kernel.a`。没装 OpenVINO 时 CMake 打印 `OpenVINO kernel: disabled (...)` 并跳过 `openvino_backend.cpp`，不会报错——这是有意的，让纯 Python 环境也能构建 mock 内核。

服务默认的 `backend: "native"` 需要 pybind11 扩展模块 `jingshe_kernel`（先装好 `pybind11` 和 OpenVINO extra；以下路径按 `.venv` 布局，用本机 CMake 与 Visual Studio 构建）：

```powershell
$py = (Resolve-Path .venv\Scripts\python.exe).Path
$site = (Resolve-Path .venv\Lib\site-packages).Path
cmake -S native -B native/build -DJINGSHE_WITH_OPENVINO=ON -DJINGSHE_WITH_PYTHON=ON `
  -DPython3_EXECUTABLE="$py" `
  -DOpenVINO_DIR="$site\openvino\cmake" `
  -Dpybind11_DIR="$site\pybind11\share\cmake\pybind11"
cmake --build native/build --config Release
```

产物在 `native/build/py/Release/jingshe_kernel*.pyd`，[engine/native.py](../../src/jingshe/engine/native.py) 会自动把它加入 `sys.path`；也可以设置 `PYTHONPATH` 指向该目录。`tests/test_kernel.py` 在模块未构建时自动跳过，只测 mock 内核契约；构建后会在 `.venv` 的 Python 上测试绑定。真机 NPU / CPU 生成没有纳入自动测试（慢且依赖设备），需要手工冒烟。

`native/build/` 已在 `.gitignore` 里。

## doctor 排障

```powershell
.venv\Scripts\jingshe.exe -c jingshe_config.json doctor
```

每个后端一行、每个模型一行：

```
[ok] backend mock: always available
[ok] model tiny: loaded on NPU
```

常见失败与处理：

| 输出 | 原因 | 处理 |
| --- | --- | --- |
| `openvino is not installed: No module named 'openvino'` | 没装 extra | `uv pip install -e ".[openvino]"` |
| `no OpenVINO device` | 装了库但没可用设备 | 检查 NPU/GPU 驱动，或把 `device` 改成 `CPU` 先验证链路 |
| `model 'x': path not found: ...` | `model` 路径写错 | 核对路径；相对路径相对于**启动时的工作目录** |
| `model 'x': compile failed on NPU: ...` | 设备与模型/精度不匹配 | 换 `device` 或降 `precision` |
| `[fail] config not found: ...` | 配置文件不存在（退出码 2） | 复制 `jingshe_config.example.json` |

注意 `doctor` 会真的加载模型（占设备和内存），跑完进程退出即释放。只想看状态不占资源就用 `GET /health`。

## 提交前

```powershell
.venv\Scripts\python.exe -m pytest -q
cmake -S native -B native/build && cmake --build native/build
```

改了 `engine/base.py` 或 `native/include/jingshe/backend.h` 的契约时，两侧都要改，并同步 [docs/zh/backends.md](backends.md) / [docs/en/backends.md](../en/backends.md) 里的契约片段。
