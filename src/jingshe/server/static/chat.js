/* 对话视图：消息编排、SSE 流式解析、参数表单与原始 JSON 模式。 */
(function (global) {
  "use strict";

  const state = {
    ctx: null,
    endpoint: "chat",
    messages: [],
    form: null,
    controller: null,
    busy: false,
  };

  const el = (id) => document.getElementById(id);

  function endpointSpec(id) {
    return state.ctx.catalog.endpoints.find((e) => e.id === id) || state.ctx.catalog.endpoints[0];
  }

  /* ---------- SSE ---------- */
  async function readSse(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let index;
      while ((index = buffer.indexOf("\n\n")) >= 0) {
        const raw = buffer.slice(0, index);
        buffer = buffer.slice(index + 2);
        let event = "message";
        const data = [];
        for (const line of raw.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).trim());
        }
        if (!data.length) continue;
        const text = data.join("\n");
        if (text === "[DONE]") return;
        let payload = null;
        try {
          payload = JSON.parse(text);
        } catch (err) {
          continue;
        }
        if (onEvent(event, payload) === false) return;
      }
    }
  }

  /* ---------- 对话渲染 ---------- */
  function renderConversation() {
    const box = el("chat-conversation");
    box.innerHTML = "";
    if (!state.messages.length) {
      box.innerHTML = '<div class="empty">发条消息试试已加载的模型。</div>';
      return;
    }
    for (const message of state.messages) {
      const assistant = message.role === "assistant";
      const node = document.createElement("div");
      node.className = "cm " + (assistant ? "a" : "u");

      const bubble = document.createElement("div");
      bubble.className = "bb";
      if (message.reasoning) {
        const think = document.createElement("details");
        think.className = "thk";
        think.open = Boolean(message.pending);
        const sum = document.createElement("summary");
        sum.textContent = "思考";
        const text = document.createElement("div");
        text.textContent = message.reasoning;
        think.append(sum, text);
        bubble.appendChild(think);
      }
      const body = document.createElement("div");
      body.className = "txt";
      body.textContent = message.content || "";
      bubble.appendChild(body);
      if (message.toolCalls && message.toolCalls.length) {
        const tools = document.createElement("div");
        tools.className = "tools";
        tools.textContent = message.toolCalls.map((c) => `${c.name} ${c.arguments || ""}`).join("\n");
        bubble.appendChild(tools);
      }
      node.appendChild(bubble);

      if (assistant) {
        if (message.raw) {
          const raw = document.createElement("details");
          raw.className = "raw";
          const sum = document.createElement("summary");
          sum.textContent = "响应 JSON";
          const pre = document.createElement("pre");
          pre.className = "code pre scroll";
          pre.textContent = message.raw;
          raw.append(sum, pre);
          node.appendChild(raw);
        }
        const st = document.createElement("div");
        const note = truncateNote(message);
        st.className = note ? "st warn" : "st";
        st.textContent = message.pending
          ? "生成中…"
          : [message.stats, note, message.error].filter(Boolean).join(" · ");
        node.appendChild(st);
      }
      box.appendChild(node);
    }
    box.scrollTop = box.scrollHeight;
  }

  function lastAssistant() {
    for (let i = state.messages.length - 1; i >= 0; i -= 1) {
      if (state.messages[i].role === "assistant" && state.messages[i].pending) return state.messages[i];
    }
    return null;
  }

  /* ---------- 参数面板：默认收起，点「参数」再展开 ---------- */
  function syncBadge() {
    const badge = el("chat-params-badge");
    if (!badge || !state.form) return;
    const count = state.form.changed().length;
    badge.textContent = count ? String(count) : "";
  }

  function toggleSide(force) {
    const side = el("chat-side");
    const open = force === undefined ? side.classList.contains("hidden") : Boolean(force);
    side.classList.toggle("hidden", !open);
    document.querySelector(".chat-main").classList.toggle("with-side", open);
    el("chat-params-btn").setAttribute("aria-expanded", open ? "true" : "false");
    if (open) syncBadge();
  }

  /* ---------- 请求体 ---------- */
  function buildBody() {
    const spec = endpointSpec(state.endpoint);
    const model = el("chat-model") ? el("chat-model").value : state.ctx.currentModel;
    const system = el("chat-system").value.trim();
    const body = state.form.build({ model: model || state.ctx.currentModel });
    if (spec.id === "chat") {
      const messages = [];
      if (system) messages.push({ role: "system", content: system });
      for (const message of state.messages) {
        if (message.role === "system") continue;
        const item = { role: message.role, content: message.content };
        if (message.toolCalls && message.toolCalls.length) item.tool_calls = message.toolCalls;
        messages.push(item);
      }
      body.messages = messages;
      delete body.prompt;
    } else if (spec.id === "completion") {
      const prompt = state.messages.map((m) => `${m.role}: ${m.content}`).join("\n");
      body.prompt = prompt + (state.messages.length ? "\nassistant:" : "");
      delete body.messages;
    } else {
      const messages = [];
      if (system) body.system = system;
      for (const message of state.messages) {
        if (message.role === "system") continue;
        messages.push({ role: message.role, content: message.content });
      }
      body.messages = messages;
      delete body.prompt;
      if (body.max_tokens === undefined) body.max_tokens = 1024;
    }
    body.stream = el("chat-stream").checked;
    // 流式默认要 usage，气泡下才能算出 token 数与速率
    if (body.stream && spec.id !== "messages") {
      body.stream_options = Object.assign({ include_usage: true }, body.stream_options || {});
    }
    return body;
  }

  function rawBodyText() {
    const spec = endpointSpec(state.endpoint);
    const body = buildBody();
    return JSON.stringify(body, null, 2);
  }

  /* ---------- 发送 ---------- */
  async function send() {
    if (state.busy) return;
    const spec = endpointSpec(state.endpoint);
    let body;
    if (el("chat-raw-mode").checked) {
      const text = el("chat-raw-body").value.trim();
      if (!text) return global.JSAPI.toast("原始请求体为空", "warn");
      try {
        body = JSON.parse(text);
      } catch (err) {
        return global.JSAPI.toast("原始请求体不是合法 JSON：" + err.message, "err");
      }
    } else {
      const input = el("chat-input").value.trim();
      if (!input && spec.id !== "completion") return;
      if (!el("chat-raw-mode").checked && input) {
        state.messages.push({ role: el("chat-role").value, content: input });
        el("chat-input").value = "";
      }
      state.messages.push({ role: "assistant", content: "", pending: true });
      try {
        body = buildBody();
      } catch (err) {
        state.messages.pop();
        return global.JSAPI.toast(err.message, "err");
      }
      renderConversation();
    }

    state.busy = true;
    el("chat-send").disabled = true;
    el("chat-stop").disabled = false;
    el("chat-status").textContent = "请求中…";
    state.controller = new AbortController();
    const started = performance.now();
    try {
      const response = await global.JSAPI.request(spec.path, {
        method: "POST",
        body: JSON.stringify(body),
        signal: state.controller.signal,
        stream: body.stream,
      });
      if (!response.ok) {
        const text = await response.text();
        let detail = text;
        try {
          const parsed = JSON.parse(text);
          detail = parsed.error ? parsed.error.message : parsed.detail || parsed.error?.message || text;
        } catch (err) { /* 保留原文 */ }
        throw new Error(`HTTP ${response.status}: ${detail}`);
      }
      if (body.stream) {
        await readSse(response, (event, payload) => handleStreamEvent(spec, payload, event));
        const last = state.messages[state.messages.length - 1];
        if (last) showStreamStats(last, started);
      } else {
        const text = await response.text();
        let parsed = null;
        try {
          parsed = JSON.parse(text);
        } catch (err) { /* 原样展示 */ }
        const pending = lastAssistant();
        if (pending) pending.raw = parsed ? JSON.stringify(parsed, null, 2) : text;
        absorbNonStream(spec, parsed);
        showTimings(parsed && (parsed.timings || parsed.usage), started, lastAssistant());
      }
      el("chat-status").textContent = "";
    } catch (err) {
      if (err.name === "AbortError") {
        el("chat-status").textContent = "已取消";
      } else {
        el("chat-status").textContent = "失败";
        global.JSAPI.toast(err.message, "err");
        const pending = lastAssistant();
        if (pending) {
          pending.content = pending.content || "";
          pending.pending = false;
          pending.error = err.message;
        }
      }
      renderConversation();
    } finally {
      state.busy = false;
      state.controller = null;
      el("chat-send").disabled = false;
      el("chat-stop").disabled = true;
      const pending = lastAssistant();
      if (pending) pending.pending = false;
      renderConversation();
      if (el("chat-raw-mode").checked) el("chat-raw-body").value = rawBodyText();
    }
  }

  function absorbNonStream(spec, parsed) {
    if (!parsed) return;
    const pending = lastAssistant();
    if (!pending) return;
    if (spec.id === "chat" && parsed.choices && parsed.choices[0]) {
      const message = parsed.choices[0].message || {};
      pending.finishReason = parsed.choices[0].finish_reason;
      pending.content = message.content || "";
      pending.reasoning = message.reasoning_content || "";
      pending.toolCalls = (message.tool_calls || []).map((c) => ({
        name: c.function && c.function.name,
        arguments: c.function && c.function.arguments,
      }));
    } else if (spec.id === "completion" && parsed.choices && parsed.choices[0]) {
      pending.finishReason = parsed.choices[0].finish_reason;
      pending.content = parsed.choices[0].text || "";
    } else if (parsed.content) {
      pending.stopReason = parsed.stop_reason;
      pending.content = parsed.content.filter((b) => b.type === "text").map((b) => b.text).join("");
      pending.reasoning = (parsed.content.find((b) => b.type === "thinking") || {}).thinking || "";
    }
  }

  function handleStreamEvent(spec, payload, event) {
    const pending = lastAssistant();
    if (!pending) return true;
    if (payload.error) {
      throw new Error(payload.error.message || "流式错误");
    }
    if (spec.id === "messages") {
      const delta = payload.delta || {};
      if (delta.type === "text_delta") pending.content += delta.text || "";
      else if (delta.type === "thinking_delta") pending.reasoning = (pending.reasoning || "") + (delta.thinking || "");
      else if (delta.type === "input_json_delta") {
        const block = (payload.content_block || {});
        pending.toolCalls = pending.toolCalls || [];
        pending.toolCalls.push({ name: block.name || "?", arguments: delta.partial_json || "" });
      }
      if (payload.usage) pending.usage = payload.usage;
      if (payload.stop_reason) pending.stopReason = payload.stop_reason;
    } else {
      const choice = (payload.choices || [])[0] || {};
      const delta = choice.delta || {};
      if (delta.content) pending.content += delta.content;
      if (delta.reasoning_content) pending.reasoning = (pending.reasoning || "") + delta.reasoning_content;
      for (const call of delta.tool_calls || []) {
        pending.toolCalls = pending.toolCalls || [];
        const index = call.index || 0;
        if (!pending.toolCalls[index]) pending.toolCalls[index] = { name: "", arguments: "" };
        if (call.function && call.function.name) pending.toolCalls[index].name = call.function.name;
        if (call.function && call.function.arguments) pending.toolCalls[index].arguments += call.function.arguments;
      }
      if (payload.usage) pending.usage = payload.usage;
      if (choice.finish_reason) pending.finishReason = choice.finish_reason;
    }
    if (pending.content && !pending.firstTokenAt) pending.firstTokenAt = performance.now();
    renderConversation();
    return true;
  }

  /* 被 max_tokens 截断时明确标出来，避免看成模型自己停了 */
  function truncateNote(message) {
    const reason = message.finishReason || message.stopReason;
    return reason === "length" || reason === "max_tokens" ? `已达 max_tokens 上限，输出被截断` : "";
  }

  /* 流式结束时，用累计 usage 与墙钟时间补一行气泡下的统计 */
  function showStreamStats(message, started) {
    const secs = (performance.now() - started) / 1000;
    const out = (message.usage || {}).completion_tokens || 0;
    const bits = [];
    if (out) {
      bits.push(`${out} tok`);
      if (secs > 0) bits.push(`${(out / secs).toFixed(1)} tok/s`);
    }
    if (message.firstTokenAt) bits.push(`TTFT ${Math.round(message.firstTokenAt - started)}ms`);
    const note = truncateNote(message);
    if (note) bits.push(note);
    const text = bits.join(" · ") || `${secs.toFixed(2)}s`;
    el("chat-timings").textContent = text;
    message.stats = bits.filter((bit) => bit !== note).join(" · ") || `${secs.toFixed(2)}s`;
  }

  function showTimings(info, started, message) {
    const bits = [];
    if (info) {
      const timing = info.timings || {};
      const usage = info.usage || {};
      if (timing.prompt_n) bits.push(`prompt ${timing.prompt_n} tok / ${Math.round(timing.prompt_per_second || 0)} t/s`);
      if (timing.predicted_n) bits.push(`decode ${timing.predicted_n} tok / ${(timing.predicted_per_second || 0).toFixed(1)} t/s`);
      if (timing.time_to_first_token_ms) bits.push(`TTFT ${Math.round(timing.time_to_first_token_ms)}ms`);
      if (usage.total_tokens) bits.push(`total ${usage.total_tokens} tok`);
    }
    const fallback = `${((performance.now() - started) / 1000).toFixed(2)}s`;
    const note = message ? truncateNote(message) : "";
    if (note) bits.push(note);
    el("chat-timings").textContent = bits.join(" · ") || fallback;
    if (message) message.stats = bits.filter((bit) => bit !== note).join(" · ") || fallback;
  }

  /* ---------- 初始化 ---------- */
  function init(ctx) {
    state.ctx = ctx;
    const select = el("chat-endpoint");
    select.innerHTML = "";
    for (const endpoint of ctx.catalog.endpoints) {
      const option = document.createElement("option");
      option.value = endpoint.id;
      option.textContent = `${endpoint.title} ${endpoint.path}`;
      select.appendChild(option);
    }
    select.value = state.endpoint;

    const modelSelect = el("chat-model");
    modelSelect.innerHTML = "";
    for (const name of ctx.models) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      modelSelect.appendChild(option);
    }
    if (ctx.models.includes(ctx.currentModel)) modelSelect.value = ctx.currentModel;

    state.form = new JSP.ParamsForm(el("chat-params"), {
      advanced: () => el("chat-advanced").checked,
      diffOnly: () => el("chat-diff").checked,
      countEl: el("chat-params-count"),
    });
    state.form.onChange((name) => {
      if (name === "stream") el("chat-stream").checked = Boolean(state.form.values.get("stream"));
      syncBadge();
      if (el("chat-raw-mode").checked) el("chat-raw-body").value = rawBodyText();
    });
    state.form.setCatalog(endpointSpec(state.endpoint));
    el("chat-stream").checked = true;
    syncBadge();
    el("chat-stream").onchange = () => {
      state.form.values.set("stream", el("chat-stream").checked);
      state.form.render();
    };

    select.onchange = () => {
      state.endpoint = select.value;
      state.form.setCatalog(endpointSpec(state.endpoint));
      syncBadge();
      if (el("chat-raw-mode").checked) el("chat-raw-body").value = rawBodyText();
    };
    el("chat-advanced").onchange = () => state.form.render();
    el("chat-diff").onchange = () => {
      state.form.updateCount();
      syncBadge();
    };
    el("chat-params-reset").onclick = () => state.form.resetAll();
    el("chat-params-btn").onclick = () => toggleSide();
    el("chat-send").onclick = send;
    el("chat-stop").onclick = () => state.controller && state.controller.abort();
    el("chat-clear").onclick = () => {
      state.messages = [];
      renderConversation();
      el("chat-timings").textContent = "";
    };
    el("chat-raw-mode").onchange = () => {
      const raw = el("chat-raw-mode").checked;
      el("chat-raw").classList.toggle("hidden", !raw);
      document.querySelector(".composer").classList.toggle("hidden", raw);
      if (raw) el("chat-raw-body").value = rawBodyText();
    };
    el("chat-input").addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        send();
      }
    });
    // Esc 先收参数面板，收完才轮到抽屉
    document.addEventListener(
      "keydown",
      (event) => {
        if (event.key !== "Escape" || el("chat-side").classList.contains("hidden")) return;
        event.stopImmediatePropagation();
        event.stopPropagation();
        toggleSide(false);
      },
      true,
    );
    document.addEventListener(
      "click",
      (event) => {
        const side = el("chat-side");
        if (side.classList.contains("hidden") || side.contains(event.target) || event.target.closest("#chat-params-btn")) return;
        toggleSide(false);
      },
      true,
    );
    renderConversation();
  }

  global.JSC = { init, send, state, rawBodyText };
})(window);