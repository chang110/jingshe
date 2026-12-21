/* 参数目录渲染：表单控件由 /params 的字段描述生成，保证与 API 定义一致。 */
(function (global) {
  "use strict";

  /* 请求体里由界面本身提供的字段，不在参数表单中重复出现 */
  const SKIP = new Set(["model", "messages", "prompt"]);

  function fmtDefault(value) {
    if (value === undefined) return "—";
    if (value === null) return "null";
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
  }

  function boundsText(field) {
    const parts = [];
    if (field.enum) return "枚举 " + field.enum.map((v) => JSON.stringify(v)).join(" / ");
    if (field.min !== undefined && field.max !== undefined) parts.push(`${field.min}..${field.max}`);
    else if (field.min !== undefined) parts.push(`>= ${field.min}`);
    else if (field.max !== undefined) parts.push(`<= ${field.max}`);
    if (field.exclusive_min !== undefined) parts.push(`> ${field.exclusive_min}`);
    if (field.exclusive_max !== undefined) parts.push(`< ${field.exclusive_max}`);
    if (field.multiple_of !== undefined) parts.push(`步长 ${field.multiple_of}`);
    return parts.join("，");
  }

  function kindText(field) {
    const base = field.kind + (field.nullable ? " | null" : "");
    return field.required ? base + "（必填）" : base;
  }

  /* ---------- 表单 ---------- */
  class ParamsForm {
    constructor(container, options) {
      this.container = container;
      this.options = options || {};
      this.sections = [];
      this.fields = new Map();
      this.values = new Map();
      this.listeners = [];
    }

    onChange(fn) {
      this.listeners.push(fn);
    }

    emit(name) {
      for (const fn of this.listeners) fn(name, this);
    }

    setCatalog(endpoint) {
      this.endpoint = endpoint;
      this.sections = endpoint.sections;
      this.fields = new Map();
      for (const section of this.sections)
        for (const field of section.fields) if (!SKIP.has(field.name)) this.fields.set(field.name, field);
      this.values = new Map();
      this.render();
    }

    reset(name) {
      const field = this.fields.get(name);
      if (!field) return;
      this.values.set(name, field.default);
      this.render();
      this.emit(name);
    }

    resetAll() {
      for (const [name] of this.fields) this.values.set(name, this.fields.get(name).default);
      this.render();
      this.emit(null);
    }

    changed() {
      const out = [];
      for (const [name, field] of this.fields) {
        const value = this.values.has(name) ? this.values.get(name) : field.default;
        if (JSON.stringify(value) !== JSON.stringify(field.default)) out.push(name);
      }
      return out;
    }

    render() {
      const advanced = this.options.advanced ? this.options.advanced() : false;
      this.container.innerHTML = "";
      for (const section of this.sections) {
        const visible = section.fields.filter((f) => !SKIP.has(f.name) && (advanced || !this.isAdvanced(f)));
        if (!visible.length) continue;
        const details = document.createElement("details");
        details.className = "pgroup";
        if (["request", "sampling"].includes(section.id)) details.open = true;
        const summary = document.createElement("summary");
        summary.innerHTML = `<span>${section.title}</span><span class="pval">${visible.length}</span>`;
        details.appendChild(summary);
        const body = document.createElement("div");
        body.className = "pbody";
        for (const field of visible) body.appendChild(this.renderRow(field));
        details.appendChild(body);
        this.container.appendChild(details);
      }
      this.updateCount();
    }

    isAdvanced(field) {
      return ["adaptive", "logprobs", "tools", "thinking", "anthropic"].includes(
        (this.sections.find((s) => s.fields.includes(field)) || {}).id || ""
      );
    }

    updateCount() {
      const el = this.options.countEl;
      if (!el) return;
      const changed = this.changed();
      el.textContent = `共 ${this.fields.size} 项，已改动 ${changed.length} 项` + (changed.length ? `：${changed.join(", ")}` : "");
    }

    renderRow(field) {
      const row = document.createElement("div");
      row.className = "prow";
      row.dataset.field = field.name;
      const has = this.values.has(field.name);
      const value = has ? this.values.get(field.name) : field.default;
      if (has && JSON.stringify(value) !== JSON.stringify(field.default)) row.classList.add("changed");

      const label = document.createElement("div");
      label.className = "plabel";
      const nameWrap = document.createElement("span");
      nameWrap.className = "pname";
      nameWrap.textContent = field.name;
      const right = document.createElement("span");
      right.style.display = "flex";
      right.style.gap = "6px";
      right.style.alignItems = "center";
      const val = document.createElement("span");
      val.className = "pval";
      val.textContent = fmtDefault(value);
      const reset = document.createElement("button");
      reset.className = "reset";
      reset.title = "恢复默认 " + fmtDefault(field.default);
      reset.textContent = "↺";
      reset.onclick = () => this.reset(field.name);
      right.append(val, reset);
      label.append(nameWrap, right);

      const desc = document.createElement("div");
      desc.className = "pdesc";
      desc.textContent = [kindText(field), boundsText(field), field.description].filter(Boolean).join(" · ");

      const ctrl = document.createElement("div");
      ctrl.className = "pctrl";
      ctrl.appendChild(this.renderControl(field, value));

      row.append(label, desc, ctrl);
      return row;
    }

    renderControl(field, value) {
      const self = this;
      const set = (raw) => {
        self.values.set(field.name, raw);
        const row = self.container.querySelector(`[data-field="${field.name}"]`);
        if (row) {
          const changed = JSON.stringify(raw) !== JSON.stringify(field.default);
          row.classList.toggle("changed", changed);
          const val = row.querySelector(".pval");
          if (val) val.textContent = fmtDefault(raw);
        }
        self.updateCount();
        self.emit(field.name);
      };

      if (field.widget === "switch") {
        const box = document.createElement("input");
        box.type = "checkbox";
        box.checked = Boolean(value);
        box.onchange = () => set(box.checked);
        return box;
      }
      if (field.widget === "select") {
        const select = document.createElement("select");
        for (const option of field.enum || []) {
          const el = document.createElement("option");
          el.value = String(option);
          el.textContent = String(option);
          if (String(option) === String(value)) el.selected = true;
          select.appendChild(el);
        }
        select.onchange = () => set(select.value);
        return select;
      }
      if (field.widget === "range") {
        const wrap = document.createElement("div");
        wrap.style.display = "flex";
        wrap.style.gap = "8px";
        wrap.style.alignItems = "center";
        wrap.style.flex = "1";
        const range = document.createElement("input");
        range.type = "range";
        range.min = field.min;
        range.max = field.max;
        range.step = field.kind === "integer" ? 1 : (field.max - field.min) / 1000 || 0.01;
        range.value = value === null || value === undefined ? field.min : value;
        const num = document.createElement("input");
        num.type = "number";
        num.style.maxWidth = "110px";
        num.min = field.min;
        num.max = field.max;
        num.step = range.step;
        num.value = value === null || value === undefined ? "" : value;
        range.oninput = () => { num.value = range.value; set(Number(range.value)); };
        num.onchange = () => set(num.value === "" ? null : Number(num.value));
        wrap.append(range, num);
        return wrap;
      }
      if (field.widget === "number") {
        const num = document.createElement("input");
        num.type = "number";
        if (field.min !== undefined) num.min = field.min;
        if (field.max !== undefined) num.max = field.max;
        num.step = field.kind === "integer" ? 1 : "any";
        num.value = value === null || value === undefined ? "" : value;
        num.placeholder = fmtDefault(field.default);
        num.onchange = () => set(num.value === "" ? null : Number(num.value));
        return num;
      }
      if (field.widget === "json") {
        const area = document.createElement("textarea");
        area.rows = 2;
        area.spellcheck = false;
        area.value = value === null || value === undefined ? "" : JSON.stringify(value);
        area.placeholder = fmtDefault(field.default);
        area.onchange = () => {
          const text = area.value.trim();
          if (!text) return set(null);
          try {
            set(JSON.parse(text));
            area.style.borderColor = "";
          } catch (err) {
            area.style.borderColor = "var(--err)";
          }
        };
        return area;
      }
      const text = document.createElement("input");
      text.type = "text";
      text.value = value === null || value === undefined ? "" : String(value);
      text.placeholder = fmtDefault(field.default);
      text.onchange = () => set(text.value);
      return text;
    }

    /* 构造请求体：默认只带必填项与用户改动过的参数 */
    build(extra) {
      const body = Object.assign({}, extra || {});
      const onlyChanged = this.options.diffOnly ? this.options.diffOnly() : true;
      for (const [name, field] of this.fields) {
        if (SKIP.has(name)) continue;
        const has = this.values.has(name);
        const value = has ? this.values.get(name) : field.default;
        if (onlyChanged && !has) continue;
        if (value === null || value === undefined) continue;
        if (field.widget === "json" && typeof value === "string") {
          try {
            body[name] = JSON.parse(value);
          } catch (err) {
            throw new Error(`参数 ${name} 不是合法 JSON：${err.message}`);
          }
        } else {
          body[name] = value;
        }
      }
      return body;
    }
  }

  /* ---------- 参数文档视图 ---------- */
  function renderDoc(container, catalog, source, query) {
    container.innerHTML = "";
    const needle = (query || "").trim().toLowerCase();
    const sources = [];
    for (const endpoint of catalog.endpoints) {
      sources.push({ title: `${endpoint.title} · ${endpoint.method} ${endpoint.path}`, sections: endpoint.sections });
    }
    for (const [name, fields] of Object.entries(catalog.config_models || {})) {
      sources.push({ title: `配置 · ${name}`, sections: [{ id: name, title: name, description: "", fields }] });
    }
    for (const source_ of sources) {
      if (source !== "all" && source_ !== sources.find((s) => s.title === source)) continue;
      const block = document.createElement("div");
      block.className = "doc-block";
      const head = document.createElement("h3");
      head.textContent = source_.title;
      block.appendChild(head);
      for (const section of source_.sections) {
        const fields = section.fields.filter((f) => {
          if (!needle) return true;
          return (f.name + " " + (f.description || "")).toLowerCase().includes(needle);
        });
        if (!fields.length) continue;
        const sub = document.createElement("div");
        sub.className = "desc";
        sub.textContent = `${section.title}${section.description ? " — " + section.description : ""}`;
        block.appendChild(sub);
        const wrap = document.createElement("div");
        wrap.className = "table-wrap";
        const table = document.createElement("table");
        table.innerHTML = "<thead><tr><th>参数</th><th>类型</th><th>默认</th><th>范围</th><th>说明</th></tr></thead>";
        const tbody = document.createElement("tbody");
        for (const field of fields) {
          const tr = document.createElement("tr");
          const cells = [
            field.name,
            kindText(field),
            field.has_default === false ? "—（必填）" : fmtDefault(field.default),
            boundsText(field) || "—",
            field.description || "",
          ];
          cells.forEach((text, index) => {
            const td = document.createElement("td");
            if (index === 0) td.style.fontFamily = "var(--mono)";
            td.textContent = text;
            if (needle && index < 4 && text.toLowerCase().includes(needle)) {
              const mark = document.createElement("mark");
              mark.textContent = text;
              td.textContent = "";
              td.appendChild(mark);
            }
            tr.appendChild(td);
          });
          tbody.appendChild(tr);
        }
        table.appendChild(tbody);
        wrap.appendChild(table);
        block.appendChild(wrap);
      }
      if (block.querySelector("table")) container.appendChild(block);
    }
    if (!container.childNodes.length) {
      container.innerHTML = '<div class="empty">没有匹配的参数</div>';
    }
  }

  global.JSP = { ParamsForm, renderDoc, boundsText, kindText, fmtDefault };
})(window);