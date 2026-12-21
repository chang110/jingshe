/* 控制台主程序：连接管理、导航、概览、模型、工具与参数页。 */
(function (global) {
  "use strict";

  const el = (id) => document.getElementById(id);
  const state = {
    catalog: null,
    config: null,
    models: [],
    currentModel: "",
    health: null,
    metrics: null,
    slots: null,
    timer: null,
    view: "overview",
  };

  /* ---------- HTTP ---------- */
  function headers(stream) {
    const out = { "content-type": "application/json" };
    const key = el("api-key").value.trim();
    if (key) out.authorization = "Bearer " + key;
    if (stream) out.accept = "text/event-stream";
    return out;
  }

  async function request(path, options) {
    const opts = options || {};
    const response = await fetch(path, {
      method: opts.method || "GET",
      headers: headers(opts.stream),
      body: opts.body,
      signal: opts.signal,
    });
    return response;
  }

  async function api(path, options) {
    const response = await request(path, options);
    const text = await response.text();
    let parsed = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch (err) {
      parsed = null;
    }
    if (!response.ok) {
      const message = (parsed && ((parsed.error && parsed.error.message) || parsed.detail)) || text || `HTTP ${response.status}`;
      throw new Error(message);
    }
    return parsed;
  }

  function toast(message, kind) {
    const node = document.createElement("div");
    node.className = "toast " + (kind || "");
    node.textContent = message;
    el("toasts").appendChild(node);
    setTimeout(() => node.remove(), kind === "err" ? 9000 : 4500);
  }

  global.JSAPI = { api, request, toast, state };

  /* ---------- 小工具 ---------- */
  function pill(text, kind) {
    const span = document.createElement("span");
    span.className = "pill " + (kind || "muted");
    span.textContent = text;
    return span;
  }

  function kv(label, value) {
    const node = document.createElement("div");
    node.className = "kv";
    const k = document.createElement("span");
    k.className = "k";
    k.textContent = label;
    const v = document.createElement("span");
    v.className = "v";
    if (value === null || value === undefined) v.textContent = "—";
    else if (typeof value === "object") v.textContent = JSON.stringify(value);
    else v.textContent = String(value);
    node.append(k, v);
    return node;
  }

  function table(headers_, rows) {
    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    const tableEl = document.createElement("table");
    const thead = document.createElement("thead");
    const htr = document.createElement("tr");
    for (const text of headers_) {
      const th = document.createElement("th");
      th.textContent = text;
      htr.appendChild(th);
    }
    thead.appendChild(htr);
    const tbody = document.createElement("tbody");
    if (!rows.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.className = "empty";
      td.colSpan = headers_.length;
      td.textContent = "暂无数据";
      tr.appendChild(td);
      tbody.appendChild(tr);
    }
    for (const cells of rows) {
      const tr = document.createElement("tr");
      cells.forEach((cell, index) => {
        const td = document.createElement("td");
        if (typeof cell === "object" && cell.nodeType) td.appendChild(cell);
        else td.textContent = cell === null || cell === undefined ? "—" : String(cell);
        if (index > 0 && /^-?[\d.]+/.test(String(cell))) td.className = "num";
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    }
    tableEl.append(thead, tbody);
    wrap.appendChild(tableEl);
    return wrap;
  }

  function percentile(buckets, fraction) {
    const entries = Object.entries(buckets || {})
      .map(([bound, count]) => [bound === "+Inf" ? Infinity : Number(bound), count])
      .sort((a, b) => a[0] - b[0]);
    const total = entries.length ? entries[entries.length - 1][1] : 0;
    if (!total) return null;
    const target = total * fraction;
    let previousBound = 0;
    let previousCount = 0;
    for (const [bound, count] of entries) {
      if (count >= target) {
        if (bound === Infinity) return null;
        const span = count - previousCount;
        if (span <= 0) return bound;
        return previousBound + ((target - previousCount) / span) * (bound - previousBound);
      }
      previousBound = bound === Infinity ? previousBound : bound;
      previousCount = count;
    }
    return null;
  }

  function fmt(value, digits) {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    return Number(value).toFixed(digits === undefined ? 2 : digits);
  }

  function healthPill(value) {
    const text = String(value || "");
    if (text === "loaded") return pill("已加载", "ok");
    if (text === "ready") return pill("就绪", "ok");
    if (text === "asleep") return pill("休眠", "warn");
    if (text.startsWith("error")) return pill(text, "err");
    return pill(text, "muted");
  }

  /* ---------- 导航 ---------- */
  /* 聊天抽屉：顶栏「聊天」按钮开合，Esc 收起 */
  function toggleChat(force) {
    const drawer = el("chat");
    const open = force === undefined ? !drawer.classList.contains("open") : force;
    drawer.classList.toggle("open", open);
    drawer.inert = !open;
    const nav = document.querySelector('.nav-item[data-view="chat"]');
    nav.classList.toggle("active", open);
    nav.setAttribute("aria-expanded", String(open));
    if (open) setTimeout(() => el("chat-input").focus(), 0);
  }

  /* 抽屉贴在顶栏下沿，顶栏换行时高度会变 */
  function trackTopBar() {
    const bar = document.querySelector(".topbar");
    const apply = () => document.documentElement.style.setProperty("--topbar-h", bar.offsetHeight + "px");
    apply();
    if (global.ResizeObserver) new ResizeObserver(apply).observe(bar);
    else global.addEventListener("resize", apply);
  }

  function bindNav() {
    trackTopBar();
    for (const tab of document.querySelectorAll(".nav-item")) {
      tab.onclick = () => {
        if (tab.dataset.view === "chat") return toggleChat();
        toggleChat(false);
        for (const other of document.querySelectorAll(".nav-item")) other.classList.toggle("active", other === tab);
        state.view = tab.dataset.view;
        for (const view of document.querySelectorAll(".view")) view.classList.toggle("active", view.id === "view-" + state.view);
        refresh();
      };
    }
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") toggleChat(false);
    });
    for (const tab of document.querySelectorAll(".subtab")) {
      tab.onclick = () => {
        for (const other of document.querySelectorAll(".subtab")) other.classList.toggle("active", other === tab);
        for (const pane of document.querySelectorAll(".pane")) pane.classList.toggle("active", pane.id === "pane-" + tab.dataset.pane);
      };
    }
  }

  /* ---------- 顶栏模型选择 ---------- */
  function bindModelPicker() {
    const select = el("model-select");
    select.innerHTML = "";
    for (const name of state.models) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      select.appendChild(option);
    }
    select.value = state.currentModel;
    select.onchange = () => {
      state.currentModel = select.value;
      const chatModel = el("chat-model");
      if (chatModel) chatModel.value = select.value;
    };
  }

  /* ---------- 概览 ---------- */
  function renderOverview() {
    const health = state.health || { models: {} };
    const healthBox = el("ov-health");
    healthBox.innerHTML = "";
    healthBox.appendChild(kv("已加载模型", health.loaded ? "是" : "否"));
    healthBox.appendChild(kv("配置模型数", (state.config && state.config.models ? state.config.models.length : 0)));
    healthBox.appendChild(kv("监听", `${(state.config && state.config.server ? state.config.server.host : "")}:${(state.config && state.config.server ? state.config.server.port : "")}`));
    healthBox.appendChild(kv("日志级别", state.config ? state.config["log-level"] : ""));
    for (const [name, value] of Object.entries(health.models || {})) {
      const node = document.createElement("div");
      node.className = "kv";
      const k = document.createElement("span");
      k.className = "k";
      k.textContent = name;
      node.append(k, healthPill(value));
      healthBox.appendChild(node);
    }

    const metrics = state.metrics || {};
    const counters = metrics.counters || [];
    const gaugeValues = {};
    for (const [name, samples] of Object.entries(metrics.gauges || {})) {
      gaugeValues[name] = (samples || []).reduce((sum, item) => sum + (item.value || 0), 0);
    }
    const counterBox = el("ov-counters");
    counterBox.innerHTML = "";
    counterBox.appendChild(kv("运行中请求", gaugeValues.jingshe_requests_running || 0));
    counterBox.appendChild(kv("等待中请求", gaugeValues.jingshe_requests_waiting || 0));
    counterBox.appendChild(kv("执行槽位", gaugeValues.jingshe_request_slots || 0));
    for (const item of counters) {
      if (/tokens|requests|errors|cancelled/.test(item.name)) counterBox.appendChild(kv(item.name, fmt(item.value, 0)));
    }

    const histRows = [];
    for (const hist of metrics.histograms || []) {
      if (!hist.count) continue;
      histRows.push([
        hist.name,
        hist.count,
        fmt(hist.mean, 4),
        fmt(percentile(hist.buckets, 0.5), 4),
        fmt(percentile(hist.buckets, 0.95), 4),
      ]);
    }
    const histHost = el("ov-histograms");
    histHost.innerHTML = "";
    histHost.appendChild(table(["指标", "样本", "均值", "p50", "p95"], histRows));

    const slotRows = (state.slots && state.slots.data ? state.slots.data : []).map((slot) => [
      slot.model,
      slot.paused ? "已暂停" : "运行",
      `${slot.active}/${slot.max_num_seqs}`,
      `${slot.queued}${slot.max_queue ? "/" + slot.max_queue : ""}`,
      slot.admitted,
      slot.timed_out,
      slot.rejected_full,
      (slot.slots || []).map((item) => `${item.id}:${item.state}${item.task_id ? "(" + item.task_id.slice(-6) + ")" : ""}`).join(" "),
    ]);
    const slotHost = el("ov-slots");
    slotHost.innerHTML = "";
    slotHost.appendChild(table(["模型", "状态", "活跃/上限", "排队", "已准入", "超时", "拒满", "槽位"], slotRows));
    const totals = slotRows.reduce((acc, row) => [acc[0] + Number(row[2].split("/")[0]), acc[1] + Number(row[2].split("/")[1])], [0, 0]);
    el("ov-slot-count").textContent = `${totals[0]}/${totals[1]}`;

    const allHost = el("ov-all-counters");
    allHost.innerHTML = "";
    const showAll = el("ov-all").checked;
    const rows = counters
      .filter((item) => showAll || item.value !== 0)
      .map((item) => [item.name, item.labels && Object.keys(item.labels).length ? JSON.stringify(item.labels) : "", fmt(item.value, 2)]);
    allHost.appendChild(table(["计数器", "标签", "值"], rows));
    el("uptime").textContent = metrics.uptime_seconds ? `运行 ${fmt(metrics.uptime_seconds / 60, 1)} 分钟` : "";
  }

  /* ---------- 模型 ---------- */
  function modelFields() {
    return ((state.catalog || {}).config_models || {}).ModelConfig || [];
  }

  function renderModels() {
    const host = el("md-list");
    host.innerHTML = "";
    const models = (state.config && state.config.models) || [];
    if (!models.length) {
      host.innerHTML = '<div class="empty">配置文件里没有模型</div>';
      return;
    }
    const fields = modelFields();
    const health = (state.health || {}).models || {};
    const slots = {};
    for (const slot of (state.slots || {}).data || []) slots[slot.model] = slot;
    for (const model of models) {
      const card = document.createElement("div");
      card.className = "card";
      card.style.background = "#131a22";
      const head = document.createElement("div");
      head.className = "card-head";
      const title = document.createElement("h2");
      title.textContent = model.name;
      const right = document.createElement("div");
      right.className = "row end";
      right.appendChild(healthPill(health[model.name] || "unknown"));
      const slot = slots[model.name];
      if (slot) {
        right.appendChild(pill(`活跃 ${slot.active}/${slot.max_num_seqs}`, slot.active ? "ok" : "muted"));
        right.appendChild(pill(`排队 ${slot.queued}`, slot.queued ? "warn" : "muted"));
        if (slot.paused) right.appendChild(pill("已暂停", "warn"));
      }
      head.append(title, right);
      card.appendChild(head);

      const grid = document.createElement("div");
      grid.className = "kv-grid";
      for (const field of fields) {
        const value = model[field.alias || field.name];
        grid.appendChild(kv(field.name, value));
      }
      card.appendChild(grid);

      const actions = document.createElement("div");
      actions.className = "row end";
      actions.style.marginTop = "10px";
      const buttons = [
        ["加载", "/load", "primary"],
        ["卸载", "/unload", ""],
        ["休眠", "/sleep", ""],
        ["唤醒/恢复", "/wake", ""],
        ["暂停", "/pause", "danger"],
      ];
      for (const [label, path, kind] of buttons) {
        const button = document.createElement("button");
        button.className = "btn sm " + kind;
        button.textContent = label;
        button.onclick = async () => {
          try {
            const result = await api(path, { method: "POST", body: JSON.stringify({ model: model.name }) });
            toast(`${label} ${model.name}：${JSON.stringify(result)}`, "ok");
          } catch (err) {
            toast(`${label} ${model.name} 失败：${err.message}`, "err");
          }
          refresh();
        };
        actions.appendChild(button);
      }
      const use = document.createElement("button");
      use.className = "btn sm";
      use.textContent = "在对话中使用";
      use.onclick = () => {
        state.currentModel = model.name;
        for (const id of ["chat-model", "model-select"]) {
          const select = el(id);
          if (select) select.value = model.name;
        }
        document.querySelector('.nav-item[data-view="chat"]').click();
      };
      actions.appendChild(use);
      card.appendChild(actions);
      host.appendChild(card);
    }

    const slotRows = ((state.slots || {}).data || []).flatMap((slot) =>
      (slot.slots || []).map((item) => [
        slot.model,
        item.id,
        item.state,
        item.task_id || "",
        item.prompt_tokens || 0,
        item.completion_tokens || 0,
      ])
    );
    const queueRows = ((state.slots || {}).data || []).flatMap((slot) =>
      (slot.queue || []).map((item) => [item.model, item.id.slice(-8), item.priority, item.endpoint])
    );
    const slotHost = el("md-slots");
    slotHost.innerHTML = "";
    const slotTable = table(["模型", "槽位", "状态", "任务", "prompt tokens", "completion tokens"], slotRows);
    slotHost.appendChild(slotTable);
    const queueTitle = document.createElement("div");
    queueTitle.className = "hint";
    queueTitle.style.margin = "10px 0 6px";
    queueTitle.textContent = `等待队列（${queueRows.length}）`;
    slotHost.appendChild(queueTitle);
    slotHost.appendChild(table(["模型", "请求", "优先级", "端点"], queueRows));

    const serverHost = el("md-server");
    serverHost.innerHTML = "";
    const server = (state.config || {}).server || {};
    for (const field of ((state.catalog || {}).config_models || {}).ServerConfig || []) {
      serverHost.appendChild(kv(field.name, server[field.alias || field.name]));
    }
    for (const field of ((state.catalog || {}).config_models || {}).ServiceConfig || []) {
      if (field.name === "models" || field.name === "server") continue;
      serverHost.appendChild(kv(field.name, (state.config || {})[field.alias || field.name]));
    }
  }

  /* ---------- 工具 ---------- */
  function initTools() {
    const modelSelect = el("tl-model");
    modelSelect.innerHTML = "";
    for (const name of state.models) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      modelSelect.appendChild(option);
    }
    el("tl-tokenize").onclick = async () => {
      try {
        const result = await api("/tokenize", { method: "POST", body: JSON.stringify({ model: modelSelect.value, text: el("tl-text").value }) });
        el("tl-tokens").textContent = JSON.stringify(result.tokens);
      } catch (err) {
        toast(err.message, "err");
      }
    };
    el("tl-detokenize").onclick = async () => {
      const tokens = el("tl-ids").value.split(",").map((part) => Number(part.trim())).filter((value) => !Number.isNaN(value));
      try {
        const result = await api("/detokenize", { method: "POST", body: JSON.stringify({ model: modelSelect.value, tokens }) });
        el("tl-dtext").textContent = result.content;
      } catch (err) {
        toast(err.message, "err");
      }
    };
    el("ct-send").onclick = async () => {
      try {
        const messages = JSON.parse(el("ct-messages").value);
        const body = { model: modelSelect.value, messages };
        const system = el("ct-system").value.trim();
        if (system) body.system = system;
        const result = await api("/v1/messages/count_tokens", { method: "POST", body: JSON.stringify(body) });
        el("ct-result").textContent = JSON.stringify(result, null, 2);
      } catch (err) {
        el("ct-result").textContent = "错误：" + err.message;
      }
    };

    const rawSelect = el("raw-endpoint");
    rawSelect.innerHTML = "";
    for (const endpoint of state.catalog.endpoints) {
      const option = document.createElement("option");
      option.value = endpoint.id;
      option.textContent = `${endpoint.title} ${endpoint.path}`;
      rawSelect.appendChild(option);
    }
    const fill = () => {
      const endpoint = state.catalog.endpoints.find((item) => item.id === rawSelect.value);
      const body = JSC.state.form.build({ model: state.currentModel });
      const messages = JSC.state.messages.map((m) => ({ role: m.role, content: m.content }));
      if (endpoint.id === "completion") body.prompt = messages.map((m) => `${m.role}: ${m.content}`).join("\n");
      else body.messages = messages;
      el("raw-body").value = JSON.stringify(body, null, 2);
    };
    el("raw-fill").onclick = fill;
    rawSelect.onchange = fill;
    el("raw-send").onclick = async () => {
      let body;
      try {
        body = JSON.parse(el("raw-body").value);
      } catch (err) {
        toast("请求体不是合法 JSON：" + err.message, "err");
        return;
      }
      const endpoint = state.catalog.endpoints.find((item) => item.id === rawSelect.value);
      el("raw-status").textContent = "请求中…";
      try {
        const response = await request(endpoint.path, { method: "POST", body: JSON.stringify(body), stream: Boolean(body.stream) });
        const text = await response.text();
        el("raw-response").textContent = `HTTP ${response.status}\n${text}`;
        el("raw-status").textContent = "";
      } catch (err) {
        el("raw-status").textContent = "失败";
        toast(err.message, "err");
      }
    };
    fill();
  }

  /* ---------- 参数页 ---------- */
  function initParams() {
    const source = el("pm-source");
    source.innerHTML = "";
    const options = [["all", "全部"]];
    for (const endpoint of state.catalog.endpoints) {
      const title = `${endpoint.title} · ${endpoint.method} ${endpoint.path}`;
      options.push([title, title]);
    }
    for (const name of Object.keys(state.catalog.config_models || {})) options.push(["配置 · " + name, "配置 · " + name]);
    for (const [value, label] of options) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      source.appendChild(option);
    }
    const render = () => JSP.renderDoc(el("pm-body"), state.catalog, source.value, el("pm-search").value);
    source.onchange = render;
    el("pm-search").oninput = render;
    render();
  }

  /* ---------- 实时吞吐 ---------- */
  const Live = (() => {
    const WINDOW_SECONDS = 180;
    const CACHE_CELLS = 60;
    const decode = [];
    const prefill = [];
    let lastTs = 0;

    function push(series, t, v) {
      series.push({ t, v });
      while (series.length && t - series[0].t > WINDOW_SECONDS) series.shift();
    }

    function inFlight(slots) {
      const out = { decodeTps: 0, tokens: 0, generating: 0, queued: 0, active: 0, limit: 0, running: [] };
      for (const group of slots || []) {
        out.active += group.active || 0;
        out.queued += group.queued || 0;
        out.limit += group.max_num_seqs || 0;
        for (const slot of group.slots || []) {
          if (slot.state === "generating") {
            out.generating += 1;
            out.decodeTps += slot.tokens_per_second || 0;
            out.tokens += slot.completion_tokens || 0;
            out.running.push({ slot: slot.id, tokens: slot.completion_tokens || 0, tps: slot.tokens_per_second || 0 });
          }
        }
      }
      return out;
    }

    function niceMax(v) {
      if (!(v > 0)) return 1;
      const exp = Math.pow(10, Math.floor(Math.log10(v)));
      for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) {
        if (v <= m * exp) return m * exp;
      }
      return 10 * exp;
    }

    function scaleText(v) {
      return v >= 1000 ? Math.round(v / 1000) + "k" : String(Math.round(v * 10) / 10);
    }

    function draw(id, series, now) {
      const canvas = el(id);
      if (!canvas) return 1;
      const dpr = window.devicePixelRatio || 1;
      const width = canvas.clientWidth || 600;
      const height = canvas.clientHeight || 190;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      let peak = 0;
      for (const point of series) peak = Math.max(peak, point.v);
      const yMax = niceMax(peak);
      const start = now - WINDOW_SECONDS;
      const xOf = (t) => ((t - start) / WINDOW_SECONDS) * width;
      const yOf = (v) => height - (Math.min(v, yMax) / yMax) * (height - 6) - 1;
      ctx.strokeStyle = "#23262b";
      ctx.beginPath();
      ctx.moveTo(0, height - 1);
      ctx.lineTo(width, height - 1);
      ctx.stroke();
      if (!series.length) return yMax;
      ctx.beginPath();
      ctx.moveTo(xOf(series[0].t), height - 1);
      for (const point of series) ctx.lineTo(xOf(point.t), yOf(point.v));
      ctx.lineTo(xOf(series[series.length - 1].t), height - 1);
      ctx.closePath();
      ctx.fillStyle = "#ff6b3526";
      ctx.fill();
      ctx.beginPath();
      series.forEach((point, i) => (i ? ctx.lineTo(xOf(point.t), yOf(point.v)) : ctx.moveTo(xOf(point.t), yOf(point.v))));
      ctx.strokeStyle = "#ff6b35";
      ctx.lineWidth = 1.2;
      ctx.stroke();
      return yMax;
    }

    const clock = () => new Date().toTimeString().slice(0, 8);
    const clock2 = (ts) => new Date((ts || 0) * 1000).toTimeString().slice(0, 8);
    const hitRate = (sample) => (sample && sample.prompt_tokens ? Math.round(((sample.cached_tokens || 0) / sample.prompt_tokens) * 100) : 0);
    const fmtTokens = (n) => (n >= 10000 ? (n / 1000).toFixed(1) + "k" : String(n));
    const fmtBig = (n) => (n >= 1e9 ? (n / 1e9).toFixed(1) + "B" : n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(Math.round(n)));

    /* Dark to amber: one cell per recent request, brighter means a higher prompt-cache hit rate. */
    function heat(pct) {
      const t = Math.max(0, Math.min(1, pct / 100));
      return `hsl(${Math.round(18 + t * 24)}, ${Math.round(25 + t * 75)}%, ${Math.round(9 + t * 56)}%)`;
    }

    function paintCache(recent) {
      const last = recent.length ? recent[recent.length - 1] : null;
      el("cv-value").textContent = String(hitRate(last));
      el("cv-sub").textContent = last
        ? "上次提示词 " + (last.prompt_tokens || 0).toLocaleString("en-US") + " tok · " + (last.cached_tokens || 0).toLocaleString("en-US") + " tok 命中"
        : "暂无请求";
      const grid = el("cv-grid");
      while (grid.childElementCount < CACHE_CELLS) {
        const cell = document.createElement("div");
        cell.className = "cell";
        grid.appendChild(cell);
      }
      const cells = recent.slice(-CACHE_CELLS);
      const offset = CACHE_CELLS - cells.length;
      Array.from(grid.children).forEach((cell, i) => {
        const sample = cells[i - offset];
        if (sample === undefined) {
          cell.style.background = "";
          cell.title = "尚无请求";
          return;
        }
        cell.style.background = heat(hitRate(sample));
        cell.title = `${clock2(sample.ts)} · 命中 ${hitRate(sample)}%`;
      });
    }

    let paintedTable = 0;
    function paintRequests(recent) {
      const newest = recent.length ? recent[recent.length - 1].ts || 0 : 0;
      el("ov-req-count").textContent = String(recent.length);
      if (newest === paintedTable) return;
      paintedTable = newest;
      const rows = recent
        .slice(-40)
        .reverse()
        .map((s) => [
          clock2(s.ts),
          "req-" + String(s.id || "").slice(4, 10),
          s.slot >= 0 ? "s" + s.slot : "—",
          s.endpoint || "—",
          ((s.wall_ms || 0) / 1000).toFixed(1) + " s",
          fmtTokens(s.prompt_tokens || 0),
          hitRate(s) + "%",
          ((s.ttft_ms || 0) / 1000).toFixed(1) + " s",
          String(s.completion_tokens || 0),
          (s.decode_tps || 0).toFixed(1),
        ]);
      const host = el("ov-requests");
      host.innerHTML = "";
      host.appendChild(table(["时间", "ID", "槽位", "端点", "时长", "提示词", "缓存", "TTFT", "输出", "速率"], rows));
    }

    function paintStatus(flight) {
      el("sb-clock").textContent = clock();
      const parts = flight.running.map((item) => `s${item.slot} tg=${item.tokens} ${item.tps.toFixed(1)}/t`);
      const queueText = flight.generating
        ? `队列 live | ${parts.join(" | ")} | total ${flight.decodeTps.toFixed(1)}/t`
        : flight.queued
          ? `队列 ${flight.queued} 等待`
          : "队列 空";
      el("sb-queue").textContent = queueText;
      el("ov-req-note").textContent = queueText;
      const counters = {};
      for (const item of (state.metrics && state.metrics.counters) || []) {
        counters[item.name] = (counters[item.name] || 0) + (item.value || 0);
      }
      el("sb-totals").textContent = counters.jingshe_requests_finished_total
        ? `${fmtBig(counters.jingshe_requests_finished_total)} 个请求 · ${fmtBig(counters.jingshe_prompt_tokens_total || 0)} 提示词 · ${fmtBig(counters.jingshe_generation_tokens_total || 0)} 输出`
        : "";
    }

    function paint(flight, recent) {
      const last = recent.length ? recent[recent.length - 1] : null;
      const live = flight.generating > 0;
      const decodeValue = live ? flight.decodeTps : last ? last.decode_tps || 0 : 0;
      const prefillValue = live ? null : last ? last.prefill_tps || 0 : null;
      el("lv-decode").textContent = live
        ? (decodeValue >= 100 ? String(Math.round(decodeValue)) : decodeValue.toFixed(1))
        : last ? decodeValue.toFixed(1) : "—";
      el("lv-prefill").textContent = prefillValue === null ? "—" : Math.round(prefillValue).toLocaleString("en-US");
      el("lv-decode").parentNode.classList.toggle("idle", !live);
      el("lv-prefill").parentNode.classList.toggle("idle", !live);
      el("lv-decode-tag").textContent = live ? "实时" : "上次请求";
      el("lv-decode-tag").className = "tag" + (live ? " live" : "");
      el("lv-prefill-tag").textContent = live ? "实时" : "上次请求";
      el("lv-prefill-tag").className = "tag" + (live ? " live" : "");
      const slotsText = flight.limit + " 个槽位 · " + (live ? flight.generating + " 个忙" : "空闲");
      el("lv-decode-sub").textContent = live ? slotsText + " · 已生成 " + flight.tokens + " tok" : slotsText;
      if (last) {
        let sub = "上次提示词 " + (last.prompt_tokens || 0).toLocaleString("en-US") + " tok · 用时 " + ((last.wall_ms || 0) / 1000).toFixed(2) + " s";
        const cached = hitRate(last);
        if (cached > 0) sub += " · " + cached + "% 已缓存";
        el("lv-prefill-sub").textContent = sub;
      } else {
        el("lv-prefill-sub").textContent = "暂无请求";
      }
      const now = Date.now() / 1000;
      el("lv-decode-scale").textContent = scaleText(draw("lv-decode-chart", decode, now));
      el("lv-prefill-scale").textContent = scaleText(draw("lv-prefill-chart", prefill, now));
      paintCache(recent);
      paintRequests(recent);
      paintStatus(flight);
    }

    async function tick() {
      let data;
      try {
        data = await api("/stats/live");
      } catch (err) {
        return;
      }
      const now = data.now || Date.now() / 1000;
      const recent = data.recent || [];
      for (const sample of recent) {
        const ts = sample.ts || 0;
        if (ts <= lastTs) continue;
        lastTs = ts;
        push(decode, ts, sample.decode_tps || 0);
        push(prefill, ts, sample.prefill_tps || 0);
      }
      const flight = inFlight(data.slots);
      push(decode, now, flight.generating ? flight.decodeTps : 0);
      push(prefill, now, 0);
      paint(flight, recent);
    }

    return { start: () => tick(), tick };
  })();

  /* ---------- 刷新 ---------- */
  async function refresh() {
    try {
      const [health, metrics, slots] = await Promise.all([
        api("/health"),
        api("/metrics?format=json"),
        api("/slots"),
      ]);
      state.health = health;
      state.metrics = metrics;
      state.slots = slots;
      el("conn-state").textContent = "已连接";
      el("conn-state").className = "pill ok";
      if (state.view === "overview") renderOverview();
      if (state.view === "models") renderModels();
    } catch (err) {
      el("conn-state").textContent = "连接失败";
      el("conn-state").className = "pill err";
      if (state.view === "overview" || state.view === "models") toast("刷新失败：" + err.message, "err");
    }
  }

  async function boot() {
    bindNav();
    el("api-key").value = localStorage.getItem("jingshe.apikey") || "";
    el("api-key").onchange = () => {
      localStorage.setItem("jingshe.apikey", el("api-key").value.trim());
      refresh();
    };
    el("ov-all").onchange = renderOverview;
    try {
      state.catalog = await api("/params");
      state.config = await api("/config");
      state.models = (state.config.models || []).map((model) => model.name);
      state.currentModel = state.models[0] || "";
      bindModelPicker();
      JSC.init({ catalog: state.catalog, models: state.models, currentModel: state.currentModel });
      initTools();
      initParams();
      await refresh();
      state.timer = setInterval(() => {
        if (state.view === "overview" || (state.view === "models" && el("md-auto").checked)) refresh();
      }, 3000);
      setInterval(Live.tick, 1000);
    } catch (err) {
      el("conn-state").textContent = "未连接";
      el("conn-state").className = "pill err";
      toast("初始化失败：" + err.message, "err");
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})(window);