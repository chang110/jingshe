# HTTP 接口

所有接口都在同一服务进程。除 `GET /health` 外，配置了 `api-keys` 时须带 `Authorization: Bearer <key>` 或 `x-api-key: <key>`。非法请求体返回 400，而不是 422。

## 路由一览

| 方法与路径 | 作用 |
| --- | --- |
| `GET /health` | 各模型加载/休眠/失败状态；不会触发加载（免鉴权） |
| `GET /v1/models` | OpenAI 模型列表 `{object:"list", data:[{id, object:"model", created, owned_by:"jingshe"}]}` |
| `POST /v1/chat/completions` | OpenAI Chat Completions，支持 SSE |
| `POST /v1/completions` | OpenAI 文本补全，支持 SSE、`echo`、`logprobs` |
| `POST /v1/messages`、`POST /messages` | Anthropic Messages，支持 SSE |
| `POST /v1/messages/count_tokens`、`POST /messages/count_tokens` | 渲染 system/messages/tools/thinking 后用模型 tokenizer 计数，返回 `{input_tokens}` |
| `POST /tokenize`、`POST /v1/tokenize` | `{model,text}` → `{tokens:[int]}` |
| `POST /detokenize`、`POST /v1/detokenize` | `{model,tokens:[int]}` → `{content}`；无 tokenizer 返回 400 |
| `GET /slots` | 每模型槽位、等待队列及准入/超时/拒绝计数 |
| `GET /stats/live` | `{now, slots, recent}`；`recent` 是最近完成的请求样本（`?window=` 限制条数，1–1000，默认 600），供界面画实时吞吐曲线 |
| `GET /status`、`GET /v1/status` | `{object:"status", health, slots}` |
| `GET /metrics` | 默认 JSON；`?format=prometheus` 或 `Accept: text/plain` 返回 Prometheus 文本 |

## 消息与模板

Chat 的 `messages` 支持 `system` / `developer`（归一为 `system`）/`user`/`assistant`/`tool`。`content` 可为字符串或 `[{"type":"text","text":"..."}]`；图片等其它 part 返回 400。assistant 可带 `reasoning_content` 与 `tool_calls`；tool 可带 `tool_call_id`、`name`。缺失/非法 role、空消息列表属于请求错误。

- 模型有 `chat_template`（来自模型目录 `tokenizer_config.json`）时，用 Jinja2 沙箱渲染，向模板提供 `messages`、`tools`、`enable_thinking`、`add_generation_prompt` 和 `raise_exception`。渲染失败返回 400。
- 模型没有模板时使用内置 ChatML 回退；这只适用于确实使用 ChatML 的模型，不会猜测其它系列的特殊 token。
- `tools` 为函数工具列表；OpenAI `tool_choice` 支持省略/`auto`/`none`，Anthropic 支持 `auto`/`none`；强制指定某个工具返回 400。`parallel_tool_calls` 等不支持的字段被忽略。
- `enable_thinking` 仅在模型 tokenizer 配置的模板含 `enable_thinking` 时生效；也可由 `chat_template_kwargs.enable_thinking` 或 `reasoning_effort`（非 `none`）开启。产生的推理区段进入 `reasoning_content`（OpenAI）或 `thinking` 内容块（Anthropic），不混入正文。
- 输出在服务层流式解析：先匹配客户端 stop（最多 4 个，非空；跨 token 片段会正确保留` 推理段，最后识别 `<tool_call>{"name":...,"arguments":...}</tool_call>` 工具调用（跨分片有效，参数可为对象并规范化为 JSON 字符串；非法 JSON 作为普通文本保留）。stop 命中后取消底层生成并排空流。

## 采样参数

Chat、Completions、Messages 共用下列字段（默认值 → 范围）：

| 字段 | 默认 → 范围 / 含义 |
| --- | --- |
| `max_tokens` | Chat、Completions、Messages 缺省均为 1024；`1..1000000`。Chat 的 `max_completion_tokens` 优先于 `max_tokens`。实际还受剩余上下文限制，用满时报 `finish_reason="length"`（控制台会在气泡下标出截断） |
| `temperature` | `0.7`，`0..5`；`0` 为贪心，仍应用 bias 与惩罚 |
| `top_p` | `1.0`，`0..1`；`0` 或 `1` 关闭核截断 |
| `top_k` | `0`（关闭），`0..1000000`；`0` 取全部有限 logits |
| `min_p` | `0`，`0..1`；相对最大概率截断 |
| `repetition_penalty` / `presence_penalty` / `frequency_penalty` | `1.0` / `0` / `0`；重复惩罚 `(0,10]`，presence/frequency `[-2,2]` |
| `penalty_last_n` | `64`，`-1..1000000`；历史窗口，`-1` 关闭惩罚；包含提示词与已生成 token |
| `seed` | 空；`0..2^64-1`，Philox 采样种子；省略则每次随机 |
| `logit_bias` | `null`；`{"<token_id>": bias}`，id 为非负整数，bias `[-100,100]`，加在 raw logit 上 |
| `logprobs` / `top_logprobs` | `false` / `0`；logprobs 为 bool 或 0..20 的整数；top 候选数 `0..20`，开启 top_logprobs 必须同时开 logprobs |
| `tfs` | `0`，`0..1`；tail-free sampling，需高级采样条件 |
| `typical` | `0`，`0..1`；locally typical sampling，需高级采样条件 |
| `top_a` | `0`，`0..1`；按 `top_a * p_max²` 截断，需高级采样条件 |
| `xtc_probability` / `xtc_threshold` | `0` / `0.1`；概率 `0..1`，阈值 `0..0.5`；开启 XTC 需高级采样条件 |
| `dynatemp_min` / `dynatemp_max` / `dynatemp_exponent` | `0` / `0` / `1`；min、max `0..5`，exponent `0..10`；按幸存集合的归一化熵调温 |
| `smoothing_factor` / `smoothing_curve` | `0` / `1`；factor `0..10`，curve `0..2`；温控后 logit 平滑 |
| `stop` | 字符串或字符串数组，Messages 另有 `stop_sequences`；总计最多 4 个 |

**高级采样条件**：`top_a`、`tfs`、`typical`、XTC、dynatemp 或 smoothing 任一开启时，`top_k` 必须在 `1..64`。`dynatemp_min > 0` 时 `dynatemp_max` 必须为正且不小于 min。`logit_bias` id 范围 `0..0xFFFFFFFF`。

采样链遵循 basalt 的 host 语义：原始 head logits 依次做 logit bias → 存在重复惩罚 → 贪心早退（温度 ≤0）→ top-k 排序 → top-a → TFS → typical → top-p → min-p → 动态温度/温度 → smoothing → XTC → 分类抽样。top-p 与 min-p 不参与贪心。XTC 的随机数使用独立 Philox purpose，抽取 token 使用另一 purpose。`logprobs` 永远是**未处理 head logits** 的自然对数 softmax（含被过滤 token），不随采样参数改变；当前流式输出的正文 logprobs 以每个产出文本片段为单位。

其它限制：`n` 只能为 1；`best_of` 只能省略或 1；不支持 `suffix`；Chat `response_format` 只接受 text/缺省（JSON mode 返回 400）；Anthropic 需要 `max_tokens`，当前支持 text/tool_use、thinking 输出块，`budget_tokens` 只是接受的元数据不额外限制长度。

## 非流式响应

### OpenAI Chat

`choices[0]` 包含 `index:0`、`message:{role:"assistant", content, ...}`、`finish_reason`（`stop` / `length` / `tool_calls`）。有推理时 message 带 `reasoning_content`；有工具调用时带 `tool_calls:[{id,type:"function",function:{name,arguments}}]` 且可无正文。请求开启 logprobs 时 `choices[0].logprobs.content` 是 `[{token,bytes,logprob,top_logprobs:[{token,bytes,logprob}]}]`。另返回 `usage`、`timings`、`id`、`created`、`model`。

### OpenAI Completions

`choices[0]` 为 `{text,index,finish_reason,logprobs}`。`echo:true` 时 text 前置原 prompt；logprobs 为 `{tokens, token_logprobs, top_logprobs, text_offset}`，未请求时 `logprobs:null`。`timings` 含 prompt/decode token 数与耗时、prefill/decode 速率、TTFT。

### Anthropic Messages

返回 `{id:"msg_…", type:"message", role:"assistant", model, content:[...], stop_reason, stop_sequence, usage:{input_tokens,output_tokens[,cache_read_input_tokens]}}`。content 块可为 `thinking:{type,thinking,signature}`、`text:{type,text}`、`tool_use:{type,id,name,input}`（input 解析为对象；非对象参数包装为 `raw` 或 `value`）。stop_reason 为 `end_turn` / `max_tokens` / `stop_sequence` / `tool_use`。

`usage` 中 prompt/completion token 来自 tokenizer/内核计数（mock 按字符）；OpenAI 还含 `prompt_tokens_details.cached_tokens`、`completion_tokens_details.reasoning_tokens`（目前缓存通常为 0；推理 token 按承载推理的文本事件粗略计数）。

## 流式（SSE）

- Chat：`text/event-stream`，先发 assistant 角色块，再发 `delta.content` 或 `delta.reasoning_content`（或 tool_calls 完整 name/arguments 的单个 delta），结束发 `finish_reason` 块，若 `stream_options.include_usage:true` 追加空 choices 的 usage 块，最后 `data: [DONE]`。
- Completions：每个文本片段为独立 `text_completion` 块，功能同上；最后 `[DONE]`。
- Messages：`message_start` → `content_block_start` → 多个 `content_block_delta`（`text_delta`、`thinking_delta` 或 `input_json_delta`）→ `content_block_stop` → `message_delta`（stop_reason 与 output_tokens）→ `message_stop`。
- 流开始后的错误以 SSE error 帧返回。客户端断开时释放槽位并记录取消；已开始的生成协作式停止。

## 控制接口

控制请求体可省略，字段为 `{model?, unload?}`。model 省略表示所有模型。

| 路径 | 成功响应与行为 |
| --- | --- |
| `POST /pause` | `{status:"paused", model, paused:[...], unloaded:[...]}`；`unload:true` 先暂停再卸载空闲模型，失败则恢复准入 |
| `POST /wake` | `{status:"awake", model, woken:[...], paused:[...]}`；清除休眠与暂停（不是立即加载） |
| `POST /sleep` | `{status:"asleep", model, models:[...]}`；关闭空闲已加载模型并置休眠；忙返回 409，未加载返回 503 |
| `POST /load`、`/v1/load`、`/models/load` | `{status:"loaded", model}`；显式加载，model 必填；休眠态返回 503，先 wake |
| `POST /unload`、`/v1/unload`、`/models/unload` | `{status:"unloaded", model, models:[...]}`；忙返回 409 |

## 错误

OpenAI 路径形状 `{"error":{"message","type","param":null,"code"}}`；Anthropic 路径形状 `{"type":"error","error":{"type","message"}}`。

| HTTP | `type` / `code` | 场景 |
| --- | --- | --- |
| 400 | `invalid_request_error`，可带 `context_length_exceeded` | body 字段非法、模板/工具参数错误、超上下文、tokenizer 不可用 |
| 401 | `invalid_request_error` | API key 缺失或无效 |
| 404 | `not_found_error`，`model_not_found` | 未配置的模型 |
| 409 | `model_busy` | 尝试卸载/休眠仍有活动或等待请求的模型 |
| 429 | `rate_limit_error`，`queue_full` | 等待队列达到 `max-queue`（附 `Retry-After: 1`） |
| 503 | `model_paused` / `queue_timeout` / server error | 暂停/休眠模型、排队超时、加载失败（附 Retry-After） |
| 500 | `server_error` | 原生推理失败等内部错误 |
| 499 | 仅内部指标 `cancelled` | 客户端断开/取消，不作为普通 HTTP 响应返回 |

## 指标

`GET /metrics` JSON 为 `{counters, histograms, gauges, health, uptime_seconds}`；Prometheus 文本含计数器样本、直方图前缀与 gauge 的 `# TYPE`。计数器：`jingshe_requests_finished_total{model_name,finished_reason}`、`jingshe_prompt_tokens_total`、`jingshe_generation_tokens_total`、`jingshe_reasoning_tokens_total`、`jingshe_request_errors_total{error_type}`。直方图（秒或 token/s）：`jingshe_request_queue_time_seconds`、`jingshe_request_duration_seconds`、`jingshe_time_to_first_token_seconds`、`jingshe_time_per_output_token_seconds`、`jingshe_prefill_seconds`、`jingshe_decode_seconds`、`jingshe_prefill_tokens_per_second`、`jingshe_decode_tokens_per_second`。gauge：`jingshe_requests_running`、`jingshe_requests_waiting`、`jingshe_request_slots`、`jingshe_model_state{model_name,state}`、`jingshe_max_context_tokens{model_name}`。指标只在进程内存中累计，重启清零。
