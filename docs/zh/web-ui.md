# Web 控制台

`jingshe serve` 启动后自带一个 Web 控制台：浏览器打开 <http://127.0.0.1:8080/ui/> 即可（根路径 `/` 会重定向到 `/ui/`）。

控制台是随包安装的静态文件（`src/jingshe/server/static/`），没有构建步骤、不依赖任何 CDN，离线环境同样可用。

## 鉴权

顶栏的 **API Key** 输入框会写入浏览器 `localStorage`（键名 `jingshe.apikey`），之后所有请求都带 `Authorization: Bearer <key>`。留空表示不鉴权，与配置里 `server.api-keys` 为空时的行为一致。

`/params` 与 `/config` 也走同一套鉴权；`/config` 返回的配置里 `api-keys` 会被替换成 `["***"]`，不会把真实密钥回传到浏览器。

## 页面

| 页面 | 内容 | 数据来源 |
| --- | --- | --- |
| 概览 | 服务状态、运行指标、实时吞吐曲线、延迟与吞吐、槽位与队列、全部计数器 | `/health`、`/metrics?format=json`、`/slots`、`/stats/live` |
| 对话 | 与任意端点对话，右侧实时调参 | `/v1/chat/completions`、`/v1/completions`、`/v1/messages` |
| 模型 | 每个配置模型的完整参数与生命周期操作、调度状态、服务端配置 | `/config`、`/health`、`/slots`、`/load`、`/unload`、`/sleep`、`/wake`、`/pause` |
| 工具 | 分词 / 反分词、token 计数、原始请求发送 | `/tokenize`、`/detokenize`、`/v1/messages/count_tokens` |
| 参数 | 全部请求参数与配置字段的目录，可搜索 | `/params` |

概览页与模型页每 3 秒自动刷新一次（模型页可用「自动刷新」开关关闭）。

### 实时吞吐

概览页顶部的两张图来自 `/stats/live`，每 1 秒轮询一次，展示最近 180 秒的解码与预填充速率（tok/s）。有请求在生成时，大数字与标签切换为「实时」，取当前槽位的逐 token 速率；空闲时回落到最近一次请求的结果，标签为「上次请求」，并附提示词长度、总耗时与缓存命中率。曲线是内存里的采样序列，重启服务后清空。

### 对话

- 端点下拉切换 OpenAI Chat Completions、OpenAI Completions 与 Anthropic Messages，请求体与响应解析随之切换。
- 「流式」勾选后走 SSE，响应区会分别渲染正文、thinking 内容、工具调用与最终 `usage`；结束后显示 prompt / decode 速度、首 token 延迟等 timings。
- 「原始 JSON」勾选后直接编辑请求体发送，用于绕过界面表单做边界验证。
- 右侧参数表单按端点 schema 生成，默认折叠高级分组（自适应采样、logprobs、工具、thinking、Anthropic 专有）；「仅改动项」打开时只提交与默认值不同的参数，关闭则提交全部可见参数。「高级」打开时显示全部分组。

### 模型

每个模型一张卡片，列出 `ModelConfig` 的全部字段（含 `npu-*`、`speculative` 等可选项），并提供 加载 / 卸载 / 休眠 / 唤醒恢复 / 暂停 五个操作按钮，以及「在对话中使用」跳转。下方是调度状态（槽位占用与等待队列）和服务端配置（`ServerConfig` + `ServiceConfig`）。

### 参数

参数目录覆盖三个推理端点的全部字段与 `ModelConfig` / `ServerConfig` / `ServiceConfig` 的全部字段，每项给出类型、默认值、取值范围与说明，可按来源筛选、按名称或说明搜索。

## 相关接口

| 接口 | 说明 |
| --- | --- |
| `GET /params` | 由 pydantic 模型生成的参数目录：分组、字段类型、默认值、取值范围、控件建议 |
| `GET /config` | 当前生效配置（`api-keys` 脱敏），每个模型附带解析后的 `name` |
| `GET /ui/` | 控制台静态资源 |

参数目录是从请求体 schema 现场推导的，因此采样链的所有参数（惩罚、top-k / top-a / top-p、min-p、TFS、typical、XTC、dynamic temperature、smoothing、seed、`logit_bias`、logprobs 等）在界面上都有对应控件，新增字段无需改前端。

## 当前限制

- 对话历史只存在内存里，刷新页面即清空。
- 指标与槽位反映的是当前进程的状态，没有历史曲线。
- 未提供 basalt 那样的压测、分享、并发锁定等页面能力。