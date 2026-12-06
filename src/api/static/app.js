/* Sentinel console - vanilla JS, no external dependencies (works offline).
 * SECURITY: every string from the API (evidence, ids, notes) is rendered via
 * textContent / createTextNode, never innerHTML, because evidence originates
 * from untrusted call transcripts.
 */
(() => {
  "use strict";

  // ---------- tiny DOM helpers ------------------------------------------------
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  // Styles are applied through the CSSOM (setProperty), which the strict CSP
  // (style-src 'self', no 'unsafe-inline') permits; style *attributes* would be blocked.
  function applyStyle(n, css) {
    for (const decl of String(css).split(";")) {
      const i = decl.indexOf(":");
      if (i > 0) n.style.setProperty(decl.slice(0, i).trim(), decl.slice(i + 1).trim());
    }
  }
  function el(tag, attrs = {}, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "style") applyStyle(n, v);
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? "" : String(v));
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      n.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return n;
  }
  const SVG = "http://www.w3.org/2000/svg";
  function sv(tag, attrs = {}, ...kids) {
    const n = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "style") applyStyle(n, v);
      else n.setAttribute(k, String(v));
    }
    for (const kid of kids.flat()) if (kid) n.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    return n;
  }
  const fmt = (n) => (n === null || n === undefined ? "–" : Number(n).toLocaleString());
  const pct = (x) => (x === null || x === undefined ? "–" : `${(x * 100).toFixed(1)}%`);
  const store = {
    get(k) { try { return sessionStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { sessionStorage.setItem(k, v); } catch { /* storage unavailable */ } },
  };

  // ---------- theme ----------------------------------------------------------
  try {
    const t = localStorage.getItem("sentinel-theme");
    if (t) document.documentElement.dataset.theme = t;
  } catch { /* ignore */ }
  $("#theme-toggle").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme
      || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("sentinel-theme", next); } catch { /* ignore */ }
  });

  // ---------- tooltip --------------------------------------------------------
  const tip = $("#tooltip");
  function showTip(evt, lines) {
    tip.replaceChildren(...lines.map((l, i) => el("div", i === 0 ? { style: "font-weight:600" } : {}, l)));
    tip.hidden = false;
    const x = Math.min(evt.clientX + 14, innerWidth - tip.offsetWidth - 8);
    const y = Math.min(evt.clientY + 14, innerHeight - tip.offsetHeight - 8);
    tip.style.left = `${x}px`; tip.style.top = `${y}px`;
  }
  const hideTip = () => { tip.hidden = true; };

  // ---------- API ------------------------------------------------------------
  let apiKey = store.get("sentinel-key") || "";
  $("#api-key").value = apiKey;
  async function api(path, opts = {}) {
    const res = await fetch(path, {
      ...opts,
      headers: { "Content-Type": "application/json", "X-API-Key": apiKey, ...(opts.headers || {}) },
    });
    if (!res.ok) {
      let msg = `${res.status}`;
      try { msg += ` – ${(await res.json()).detail}`; } catch { /* non-JSON */ }
      throw new Error(msg);
    }
    return res.json();
  }
  function notice(msg) { const n = $("#notice"); n.textContent = msg || ""; n.hidden = !msg; }

  // ---------- encodings ------------------------------------------------------
  const STATUS = [
    { key: "safe", label: "Safe", icon: "✓", color: "var(--good)" },
    { key: "flagged", label: "Flagged", icon: "!", color: "var(--serious)" },
    { key: "needs_review", label: "Needs review", icon: "?", color: "var(--warning)" },
    { key: "escalate", label: "Escalated", icon: "▲", color: "var(--critical)" },
    { key: "error", label: "Error", icon: "✕", color: "var(--neutral)" },
  ];
  const SEVERITY = [
    { key: "info", color: "var(--seq-1)" }, { key: "low", color: "var(--seq-2)" },
    { key: "medium", color: "var(--seq-3)" }, { key: "high", color: "var(--seq-4)" },
    { key: "critical", color: "var(--seq-5)" },
  ];
  const statusMeta = Object.fromEntries(STATUS.map((s) => [s.key, s]));
  function badge(status) {
    const m = statusMeta[status] || { label: status, icon: "" };
    return el("span", { class: `badge ${status}` }, el("span", { "aria-hidden": "true" }, m.icon), m.label);
  }

  // ---------- charts ---------------------------------------------------------
  function hbars(root, rows, colorFn, unit = "") {
    root.replaceChildren();
    if (!rows.length) { root.append(el("p", { class: "empty" }, "No data yet.")); return; }
    const max = Math.max(...rows.map((r) => r.value), 1);
    for (const r of rows) {
      const fill = el("div", { class: "hbar-fill", style: `width:${(r.value / max) * 100}%;background:${colorFn(r)}` });
      const row = el("div", { class: "hbar-row" },
        el("div", { class: "hbar-label", title: r.label }, r.label),
        el("div", { class: "hbar-track" }, fill),
        el("div", { class: "hbar-value" }, fmt(r.value) + unit));
      row.addEventListener("mousemove", (e) => showTip(e, [r.label, `${fmt(r.value)}${unit}${r.extra ? " · " + r.extra : ""}`]));
      row.addEventListener("mouseleave", hideTip);
      root.append(row);
    }
  }

  function statusChart(root, counts, total) {
    root.replaceChildren();
    if (!total) { root.append(el("p", { class: "empty" }, "No audits yet.")); return; }
    const stack = el("div", { class: "stack", role: "img", "aria-label": "Outcome mix" });
    for (const s of STATUS) {
      const v = counts[s.key] || 0;
      if (!v) continue;
      const seg = el("div", { style: `flex:${v};background:${s.color}` });
      seg.addEventListener("mousemove", (e) => showTip(e, [s.label, `${fmt(v)} (${pct(v / total)})`]));
      seg.addEventListener("mouseleave", hideTip);
      stack.append(seg);
    }
    const legend = el("div", { class: "legend" }, STATUS.map((s) =>
      el("span", {}, el("span", { class: "sw", style: `background:${s.color}` }),
        el("span", { class: "icon", "aria-hidden": "true" }, s.icon), `${s.label} `,
        el("b", {}, fmt(counts[s.key] || 0)))));
    root.append(stack, legend);
  }

  function lineChart(root, data, series) {
    root.replaceChildren();
    if (data.length < 2) { root.append(el("p", { class: "empty" }, "Trend appears once audits span two or more time buckets.")); return; }
    const W = 640, H = 230, m = { l: 40, r: 92, t: 10, b: 26 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const ymax = Math.max(1, ...data.flatMap((d) => series.map((s) => d[s.key])));
    const x = (i) => m.l + (i / (data.length - 1)) * iw;
    const y = (v) => m.t + ih - (v / ymax) * ih;
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Audit volume over time" });
    for (let k = 0; k <= 4; k++) {
      const v = Math.round((ymax * k) / 4);
      svg.append(sv("line", { class: k ? "gridline" : "baseline", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }),
        sv("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, fmt(v)));
    }
    const ticks = Math.min(6, data.length);
    for (let k = 0; k < ticks; k++) {
      const i = Math.round((k * (data.length - 1)) / Math.max(1, ticks - 1));
      svg.append(sv("text", { x: x(i), y: H - 6, "text-anchor": "middle" }, data[i].bucket.slice(5).replace("T", " ")));
    }
    for (const s of series) {
      const d = data.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p[s.key]).toFixed(1)}`).join("");
      svg.append(sv("path", { class: "series", d, style: `stroke:${s.color}` }));
      const last = data[data.length - 1];
      svg.append(sv("text", { class: "endlabel", x: W - m.r + 6, y: y(last[s.key]) + 4 }, `${s.label} ${fmt(last[s.key])}`));
    }
    const cross = sv("line", { class: "crosshair", y1: m.t, y2: m.t + ih, x1: -10, x2: -10 });
    const dots = series.map((s) => sv("circle", { r: 4, style: `fill:${s.color};stroke:var(--surface)`, "stroke-width": 2, cx: -10, cy: -10 }));
    svg.append(cross, ...dots);
    const hit = sv("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" });
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(data.length - 1, Math.round(((px - m.l) / iw) * (data.length - 1))));
      cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i));
      series.forEach((s, j) => { dots[j].setAttribute("cx", x(i)); dots[j].setAttribute("cy", y(data[i][s.key])); });
      showTip(e, [data[i].bucket, ...series.map((s) => `${s.label}: ${fmt(data[i][s.key])}`)]);
    });
    hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("x1", -10); cross.setAttribute("x2", -10); dots.forEach((d) => d.setAttribute("cx", -10)); });
    svg.append(hit);
    const legend = el("div", { class: "legend" }, series.map((s) =>
      el("span", {}, el("span", { class: "sw", style: `background:${s.color}` }), s.label)));
    root.append(legend, svg);
  }

  function table(root, columns, rows, onRow) {
    root.replaceChildren(el("thead", {}, el("tr", {}, columns.map((c) => el("th", {}, c.label)))));
    const body = el("tbody");
    if (!rows.length) body.append(el("tr", {}, el("td", { colspan: columns.length, class: "empty" }, "Nothing here.")));
    for (const r of rows) {
      const tr = el("tr", onRow ? { class: "clickable", tabindex: 0 } : {},
        columns.map((c) => el("td", { class: c.num ? "num" : "" }, c.render(r))));
      if (onRow) {
        tr.addEventListener("click", () => onRow(r));
        tr.addEventListener("keydown", (e) => { if (e.key === "Enter") onRow(r); });
      }
      body.append(tr);
    }
    root.append(body);
  }

  // ---------- renderers ------------------------------------------------------
  function tiles(s, chain) {
    const sc = s.status_counts;
    const items = [
      ["Conversations audited", fmt(s.total_conversations), `${Object.keys(s.policy_versions).length} policy version(s)`],
      ["Escalated", fmt(sc.escalate), pct(s.escalation_rate) + " of calls", "▲"],
      ["Needs human review", fmt(sc.needs_review + sc.error), `${fmt(sc.error)} evaluation errors`, "?"],
      ["Violation rate", pct(s.violation_rate), "calls with ≥1 finding"],
      ["Uncertain", pct(s.uncertain_rate), "flagged for review signals"],
      ["Latency p95", `${s.latency_ms.p95} ms`, `p50 ${s.latency_ms.p50} · p99 ${s.latency_ms.p99}`],
      ["Audit chain", chain.ok ? "Verified" : "BROKEN", chain.ok ? `${fmt(chain.checked)} records, hash-linked` : (chain.reason || ""), chain.ok ? "✓" : "✕"],
    ];
    $("#tiles").replaceChildren(...items.map(([label, value, foot, icon]) =>
      el("div", { class: "tile" }, el("div", { class: "label" }, icon ? el("span", { "aria-hidden": "true" }, icon) : null, label),
        el("div", { class: "value" }, value), el("div", { class: "foot" }, foot))));
  }

  async function loadOverview() {
    const [stats, chain] = await Promise.all([api("/v1/stats?bucket=minute"), api("/v1/integrity")]);
    const s = stats.summary;
    $("#versions").replaceChildren(
      ...Object.keys(s.policy_versions).map((v) => el("span", { class: "chip" }, `policy ${v}`)),
      ...Object.keys(s.model_versions).map((v) => el("span", { class: "chip" }, `model ${v}`)));
    tiles(s, chain);
    statusChart($("#status-chart"), s.status_counts, s.total_conversations);
    hbars($("#severity-chart"), SEVERITY.map((x) => ({ label: x.key, value: s.severity_distribution[x.key] || 0 })),
      (r) => SEVERITY.find((x) => x.key === r.label).color);
    hbars($("#category-chart"), Object.entries(s.violations_by_category).map(([k, v]) => ({
      label: k.replaceAll("_", " "), value: v,
      extra: `mean confidence ${s.mean_confidence_by_category[k] ?? "–"}`,
    })), () => "var(--series-1)");
    const series = [
      { key: "total", label: "Audited", color: "var(--series-1)" },
      { key: "violations", label: "With violations", color: "var(--series-2)" },
      { key: "escalations", label: "Escalated", color: "var(--series-3)" },
    ];
    lineChart($("#trend-chart"), stats.trend, series);
    table($("#trend-table"), [{ label: "Bucket", render: (r) => r.bucket }, ...series.map((x) => ({ label: x.label, num: true, render: (r) => fmt(r[x.key]) }))], stats.trend);
    const sel = $("#f-category");
    const cur = sel.value;
    sel.replaceChildren(el("option", { value: "" }, "All"), ...Object.keys(s.violations_by_category).sort().map((c) => el("option", { value: c }, c)));
    sel.value = cur;
  }

  async function loadRecords() {
    const q = new URLSearchParams({ limit: "100" });
    if ($("#f-status").value) q.set("status", $("#f-status").value);
    if ($("#f-category").value) q.set("category", $("#f-category").value);
    if ($("#f-uncertain").value) q.set("uncertain", $("#f-uncertain").value);
    const data = await api(`/v1/audits?${q}`);
    table($("#records-table"), [
      { label: "Conversation", render: (r) => el("span", { class: "mono" }, r.conversation_id) },
      { label: "Verdict", render: (r) => badge(r.status) },
      { label: "Max severity", render: (r) => el("span", { class: "sev" }, r.max_severity || "–") },
      { label: "Categories", render: (r) => r.categories.length ? r.categories.map((c) => el("span", { class: "tag" }, c)) : "–" },
      { label: "Uncertain", render: (r) => (r.uncertain ? "yes" : "no") },
      { label: "Latency ms", num: true, render: (r) => r.latency_ms.toFixed(1) },
    ], data.items, (r) => openDetail(r.conversation_id));
  }

  async function loadQueue() {
    const data = await api("/v1/review-queue?limit=200");
    const decide = async (r, decision) => {
      try {
        await api("/v1/reviews", { method: "POST", body: JSON.stringify({ conversation_id: r.conversation_id, decision, categories: r.categories }) });
        await Promise.all([loadQueue(), loadMonitor()]);
      } catch (e) { notice(`Review failed: ${e.message}`); }
    };
    table($("#queue-table"), [
      { label: "Conversation", render: (r) => el("button", { class: "link mono", type: "button", onclick: () => openDetail(r.conversation_id) }, r.conversation_id) },
      { label: "Verdict", render: (r) => badge(r.status) },
      { label: "Categories", render: (r) => r.categories.length ? r.categories.map((c) => el("span", { class: "tag" }, c)) : "–" },
      { label: "Decision", render: (r) => el("div", { class: "actions" },
        el("button", { type: "button", onclick: () => decide(r, "confirmed_violation") }, "Confirm"),
        el("button", { type: "button", class: "ghost", onclick: () => decide(r, "false_positive") }, "False positive"),
        el("button", { type: "button", class: "ghost", onclick: () => decide(r, "missed_violation") }, "Missed"),
        el("button", { type: "button", class: "ghost", onclick: () => decide(r, "confirmed_safe") }, "Safe")) },
    ], data.items);
  }

  function kv(pairs) {
    return el("dl", { class: "kv" }, pairs.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
  }

  async function loadMonitor() {
    const [drift, fb] = await Promise.all([api("/v1/drift?window=500"), api("/v1/feedback")]);
    $("#drift").replaceChildren(drift.ok ? kv([
      ["Windows", `${fmt(drift.n_reference)} vs ${fmt(drift.n_current)} records`],
      ["Status PSI", `${drift.status_psi.value} (${drift.status_psi.level})`],
      ["Category PSI", `${drift.category_psi.value} (${drift.category_psi.level})`],
      ["Uncertain-rate Δ", String(drift.uncertain_rate_delta)],
      ["ML score KS drift", Object.entries(drift.ml_score_ks).filter(([, v]) => v.drifted).map(([k]) => k).join(", ") || "none detected"],
      ["Alerts", drift.alerts.join(", ") || "none"],
    ]) : el("p", { class: "empty" }, drift.reason));
    const p = fb.observed_precision;
    $("#feedback").replaceChildren(kv([
      ["Reviews recorded", fmt(fb.reviews)],
      ["Observed precision", p.estimate === null ? "no reviewed flags yet" : `${p.estimate} (95% CI ${p.lo}–${p.hi}, n=${p.n})`],
      ["Missed violations reported", Object.entries(fb.missed_violations_reported).map(([k, v]) => `${k}: ${v}`).join(", ") || "none"],
    ]));
  }

  // ---------- detail drawer --------------------------------------------------
  async function openDetail(id) {
    let r;
    try { r = await api(`/v1/audits/${encodeURIComponent(id)}`); } catch (e) { notice(e.message); return; }
    $("#drawer-title").textContent = r.conversation_id;
    const body = $("#drawer-body");
    body.replaceChildren(...[
      el("div", {}, badge(r.status), " ", el("span", { class: "chip" }, `escalation: ${r.escalation_status}`),
        ...r.escalation_routes.map((x) => el("span", { class: "chip" }, x))),
      kv([
        ["Evaluated", r.evaluation_timestamp],
        ["Policy version", r.policy_version],
        ["Model version", r.model_version],
        ["Overall confidence", String(r.confidence)],
        ["Latency", `${r.latency_ms} ms`],
        ["Input hash", el("span", { class: "mono" }, r.input_hash.slice(0, 24) + "…")],
        ["Record hash", el("span", { class: "mono" }, r.record_hash.slice(0, 24) + "…")],
      ]),
      el("h3", {}, `Findings (${r.violations.length})`),
      ...(r.violations.length ? r.violations.map((v) => el("div", { class: "finding" },
        el("div", {}, el("b", {}, v.category), " · ", el("span", { class: "sev" }, v.severity), " · ", el("span", { class: "tag" }, v.detector), v.policy_id ? el("span", { class: "tag" }, v.policy_id) : null),
        el("div", { class: "hint" }, `turn(s) ${v.turn_indices.join(", ")} · confidence ${v.confidence}`),
        el("div", { class: "meter", "aria-hidden": "true" }, el("div", { style: `width:${v.confidence * 100}%` })),
        el("div", { class: "ev" }, v.evidence),
        el("div", { class: "hint" }, v.rationale))) : [el("p", { class: "empty" }, "No violations detected.")]),
      el("h3", {}, "Uncertainty indicators"),
      r.uncertainty_reasons.length ? el("div", {}, r.uncertainty_reasons.map((u) => el("span", { class: "tag" }, u))) : el("p", { class: "empty" }, "None."),
      r.errors.length ? el("div", {}, el("h3", {}, "Evaluation errors"), ...r.errors.map((e) => el("div", { class: "tag" }, e))) : null,
      el("h3", {}, "ML category scores"),
      Object.keys(r.ml_scores).length ? kv(Object.entries(r.ml_scores).map(([k, v]) => [k, String(v)])) : el("p", { class: "empty" }, "n/a"),
      el("h3", {}, `Reviews (${r.reviews.length})`),
      r.reviews.length ? kv(r.reviews.map((x) => [x.created_at.slice(0, 19), `${x.decision} by ${x.reviewer}`])) : el("p", { class: "empty" }, "Not reviewed yet."),
    ].filter((x) => x !== null && x !== undefined)); // replaceChildren would print "null"
    $("#drawer").classList.add("open");
    $("#drawer").setAttribute("aria-hidden", "false");
    $("#drawer-close").focus();
  }
  $("#drawer-close").addEventListener("click", () => { $("#drawer").classList.remove("open"); $("#drawer").setAttribute("aria-hidden", "true"); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#drawer-close").click(); });

  // ---------- wiring ---------------------------------------------------------
  $$(".tabs button").forEach((b) => b.addEventListener("click", () => {
    $$(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    $$("[data-panel]").forEach((p) => { p.hidden = p.dataset.panel !== b.dataset.tab; });
  }));
  $("#trend-table-toggle").addEventListener("click", (e) => {
    const t = $("#trend-table"); t.hidden = !t.hidden;
    e.target.textContent = t.hidden ? "show table" : "hide table";
  });
  $("#f-apply").addEventListener("click", () => loadRecords().catch((e) => notice(e.message)));
  $("#auth-form").addEventListener("submit", (e) => {
    e.preventDefault();
    apiKey = $("#api-key").value.trim();
    store.set("sentinel-key", apiKey);
    refresh();
  });

  async function refresh() {
    if (!apiKey) { notice("Enter an API key to load audit data (see README: demo keys for the local run)."); return; }
    try {
      notice("");
      await loadOverview();
      await loadRecords();
      await Promise.allSettled([loadQueue(), loadMonitor()]);
    } catch (e) { notice(`Could not load data: ${e.message}`); }
  }
  refresh();
  setInterval(() => { if (apiKey && !document.hidden) loadOverview().catch(() => {}); }, 15000);
})();
