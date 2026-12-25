/* NDR Desk — ops console (vanilla JS, no build step).
 *
 * Data comes from /api/ops/*. Live refresh uses the SSE stream at
 * /api/ops/stream and falls back to polling when SSE is unavailable.
 * All customer-provided text is rendered with textContent (never innerHTML).
 */
(() => {
  "use strict";

  const TOKEN_KEY = "dlv.ops.token";
  const AGENT_KEY = "dlv.ops.agent";
  const PAGE_SIZE = 100;
  const MAX_PAGE = 500;
  const POLL_FALLBACK_MS = 5000;
  const SSE_MAX_ERRORS = 3;
  const SSE_RETRY_MS = 10000;   // while polling, try to get the live stream back this often
  const WAITING_LATE_MIN = 15;
  const DEFAULT_AGENT = "Desk agent";
  const OPEN_STATUSES = new Set(["active", "needs_ops"]);

  const REASONS = {
    CUSTOMER_NOT_REACHABLE: "Not reachable",
    ADDRESS_ISSUE: "Address issue",
    FUTURE_DELIVERY_REQUESTED: "Future delivery",
    CUSTOMER_REFUSED: "Refused",
    COD_NOT_READY: "COD not ready",
  };
  const LANGS = { en: "English", hi: "हिन्दी", hinglish: "Hinglish", ta: "தமிழ்" };
  const STATUS_LABELS = {
    active: "Active", needs_ops: "Needs ops", resolved: "Resolved", closed: "Closed",
    opted_out: "Opted out",
  };
  const OUTCOME_LABELS = {
    reattempt: "Re-attempt", address_update: "Address updated", prepaid: "Prepaid", rto: "RTO",
    opt_out: "Opted out", closed_abuse: "Closed (abuse)", no_reply: "No reply",
    suppressed: "Suppressed (opted out earlier)", superseded: "Superseded (restarted)",
  };
  const ACTION_LABELS = {
    reattempt: "Re-attempt", address: "Address", payment_mode: "Prepaid", rto: "RTO", opt_out: "Opt-out",
  };
  /** What a successful write did, in words (outcome card and chat markers). */
  const WRITE_LABELS = {
    reattempt: "Re-attempt booked", address: "Address updated", payment_mode: "Switched to prepaid",
    rto: "Return to seller confirmed", opt_out: "Opt-out recorded",
  };
  const RESCUE_ACTIONS = new Set(["reattempt", "address", "payment_mode"]);
  const RTO_COST_INR = 175;  // midpoint of the ₹150–200 a brand pays per return (same as app/metrics.py)
  const STATE_LABELS = {
    GREETED: "Waiting for reply", COLLECTING: "Collecting details", CONFIRMING: "Awaiting customer's YES",
    DONE: "Done", CLOSED: "Closed",
  };
  const TMS_STATUS_LABELS = {
    NDR: "Delivery failed (NDR open)", REATTEMPT_SCHEDULED: "Re-attempt scheduled",
    RTO_CONFIRMED: "Returning to seller (RTO)", DELIVERED: "Delivered",
  };
  const TMS_EVENT_LABELS = {
    DELIVERY_FAILED: "Delivery failed", NDR: "Delivery failed", REATTEMPT_SCHEDULED: "Re-attempt scheduled",
    RTO_CONFIRMED: "Return to seller confirmed (RTO)", ADDRESS_UPDATED: "Address updated",
    PAYMENT_MODE_CHANGED: "Switched to prepaid", OPTED_OUT: "Customer opted out",
  };
  const PAYMENT_LABELS = {
    COD: "Cash on delivery", PREPAID: "Prepaid", PREPAID_PENDING: "Prepaid · payment pending",
    PREPAID_PAID: "Prepaid · paid",
  };
  const EVENT_LABELS = {
    NDR_INGESTED: "NDR received from the TMS", CONVERSATION_STARTED: "Conversation started",
    INTENT_DETECTED: "Customer's intent understood", CONFIRMATION_REQUESTED: "Asked the customer to confirm",
    PINCODE_CHECKED: "Pincode checked", WRITEBACK_REQUESTED: "Writing to the TMS",
    WRITEBACK_SUCCEEDED: "Written to the TMS", WRITEBACK_REJECTED: "TMS rejected the write",
    WRITEBACK_FAILED: "TMS write failed", REATTEMPT_SCHEDULED: "Re-attempt scheduled",
    RTO_CONFIRMED: "Return to seller confirmed (RTO)", HANDED_TO_OPS: "Handed to the desk",
    HUMAN_TAKEOVER: "Agent took over", HUMAN_RELEASED: "Handed back to the bot", REMINDER_SENT: "Reminder sent",
    CONVERSATION_CLOSED: "Conversation closed", OPTED_OUT: "Customer opted out (STOP)",
  };
  /** Events already visible as chat bubbles: hidden from "Our timeline" unless asked for. */
  const CHATTY_EVENTS = new Set(["MESSAGE_SENT", "MESSAGE_RECEIVED"]);
  const QUIET_DETAIL_KEYS = new Set(["message_id", "chars", "template", "language", "confidence", "source"]);
  const DEMO_NAMES = ["Asha Verma", "Rahul Mehta", "Kavya Iyer", "Imran Khan", "Meena Sundaram", "Arjun Nair"];
  const SLOTS = { morning: "Morning", afternoon: "Afternoon", evening: "Evening" };
  const GOOD_EVENTS = new Set(["WRITEBACK_SUCCEEDED", "REATTEMPT_SCHEDULED", "ADDRESS_UPDATED",
    "PAYMENT_MODE_CHANGED", "RTO_CONFIRMED", "OPTED_OUT"]);
  const BAD_EVENTS = new Set(["WRITEBACK_REJECTED", "WRITEBACK_FAILED"]);
  const WARN_EVENTS = new Set(["HANDED_TO_OPS", "HUMAN_TAKEOVER", "REMINDER_SENT", "CONVERSATION_CLOSED"]);

  const timeFmt = new Intl.DateTimeFormat("en-IN", { timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit" });
  const dayFmt = new Intl.DateTimeFormat("en-IN", { timeZone: "Asia/Kolkata", weekday: "short", day: "numeric", month: "short" });
  const dateOnlyFmt = new Intl.DateTimeFormat("en-IN", { timeZone: "UTC", weekday: "short", day: "numeric", month: "short" });

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    items: [],
    total: 0,
    selectedId: null,
    detail: null,      // last GET /conversations/{id}
    tms: null,         // last live TMS shipment (kept across background refreshes)
    tmsSig: "",        // write-back ledger fingerprint when `tms` was fetched; a change means reload it
    showAllEvents: false,
    offset: 0,
    refreshTimer: null,
    pollTimer: null,
    source: null,
    sseErrors: 0,
    sseStartedAt: 0,
    detailSeq: 0,      // increments per detail request; stale answers are dropped
    config: { voice_enabled: false },  // GET /api/ops/config (feature flags, no secrets)
  };

  // ------------------------------------------------------------------ utils

  /** Build an element: el("div", {class: "x", onclick: fn}, child, "text", ...). */
  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else if (k === "class") node.className = v;
      else if (k === "dataset") Object.assign(node.dataset, v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return node;
  }

  function chip(text, kind, plain) {
    return el("span", { class: `chip chip-${kind || "muted"}${plain ? " plain" : ""}` }, text);
  }

  function statusChip(status) {
    return chip(STATUS_LABELS[status] || status || "Unknown", status);
  }

  function fmtTime(iso) {
    return iso ? timeFmt.format(new Date(iso)) : "";
  }

  function fmtDay(iso) {
    return iso ? dayFmt.format(new Date(iso)) : "";
  }

  function fmtDateTime(iso) {
    return iso ? `${fmtDay(iso)}, ${fmtTime(iso)}` : "–";
  }

  /** "2026-12-23" → "Wed, 23 Dec" (the date is a calendar date, not an instant). */
  function fmtDate(ymd) {
    return ymd ? dateOnlyFmt.format(new Date(`${ymd}T00:00:00Z`)) : "";
  }

  function relTime(iso) {
    if (!iso) return "";
    const mins = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
    if (mins < 1) return "now";
    if (mins < 60) return `${mins}m`;
    if (mins < 24 * 60) return `${Math.floor(mins / 60)}h`;
    return fmtDay(iso);
  }

  function fmtMinutes(m) {
    if (m === null || m === undefined) return "–";
    if (m < 1) return "<1 min";
    if (m < 60) return `${Math.round(m)} min`;
    const h = Math.floor(m / 60);
    return `${h}h ${Math.round(m - h * 60)}m`;
  }

  function fmtInr(v) {
    return v === null || v === undefined ? "–" : `₹${Number(v).toLocaleString("en-IN", { maximumFractionDigits: 2 })}`;
  }

  function humanize(type) {
    return String(type || "").toLowerCase().replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase())
      .replace(/\b(ndr|tms|rto|awb|cod)\b/gi, (s) => s.toUpperCase());
  }

  function tmsStatusLabel(status) {
    return TMS_STATUS_LABELS[status] || humanize(status);
  }

  /** TMS status for the outcome card. After a successful address or prepaid fix the
   *  shipment stays "NDR" until the courier's next run, which is expected, not a failure. */
  function outcomeTmsLabel(status, writeback, kind) {
    if (status === "NDR" && kind === "ok" && (writeback.action === "address" || writeback.action === "payment_mode")) {
      return "Ready for the courier's next delivery attempt";
    }
    return tmsStatusLabel(status);
  }

  function paymentLabel(mode) {
    return mode ? (PAYMENT_LABELS[String(mode).toUpperCase()] || humanize(mode)) : "–";
  }

  function shortKey(key) {
    if (!key) return "";
    return key.length <= 12 ? key : `…${key.slice(-10)}`;
  }

  /** Fingerprint of the write-back ledger: when it changes, the live TMS view is out of date. */
  function writebackSig(rows) {
    return (rows || []).map((w) => `${w.idempotency_key}:${w.status}:${w.updated_at}`).join("|");
  }

  function latestFirst(a, b) {
    return String(b.updated_at || "").localeCompare(String(a.updated_at || ""));
  }

  /** Text with http(s) links turned into anchors, built as DOM nodes. */
  function linkify(text) {
    const frag = document.createDocumentFragment();
    const re = /https?:\/\/[^\s<>"']+[^\s<>"'.,;:!?)]/g;
    let last = 0;
    for (const m of text.matchAll(re)) {
      frag.append(text.slice(last, m.index));
      frag.append(el("a", { href: m[0], target: "_blank", rel: "noopener noreferrer" }, m[0]));
      last = m.index + m[0].length;
    }
    frag.append(text.slice(last));
    return frag;
  }

  /** IST calendar date today as a UTC-midnight Date. */
  function istToday() {
    const now = new Date(Date.now() + 330 * 60000);
    return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()));
  }

  /** Valid re-attempt dates: today..today+3 (IST), Sundays excluded. Returns "YYYY-MM-DD" strings. */
  function reattemptWindow() {
    const today = istToday();
    const out = [];
    for (let i = 0; i <= 3; i++) {
      const d = new Date(today.getTime() + i * 86400000);
      if (d.getUTCDay() !== 0) out.push(d.toISOString().slice(0, 10));
    }
    return out;
  }

  function toast(message, kind) {
    const node = el("div", { class: `toast${kind ? ` toast-${kind}` : ""}`, role: kind === "error" ? "alert" : "status" }, message);
    $("#toasts").append(node);
    setTimeout(() => node.remove(), kind === "error" ? 7000 : 4000);
  }

  // ------------------------------------------------------------------ auth + api

  let memoryToken = "";  // used when sessionStorage is unavailable

  function currentToken() {
    try { return sessionStorage.getItem(TOKEN_KEY) || memoryToken; } catch { return memoryToken; }
  }

  function setToken(value) {
    memoryToken = value;
    try { sessionStorage.setItem(TOKEN_KEY, value); } catch { /* storage disabled: token lives for this page only */ }
  }

  /** Pick up ?token= once, keep it in sessionStorage and strip it from the address bar. */
  function captureTokenFromUrl() {
    const url = new URL(location.href);
    const t = url.searchParams.get("token");
    if (t) {
      setToken(t);
      url.searchParams.delete("token");
      history.replaceState(null, "", url.pathname + url.search + url.hash);
    }
  }

  class ApiError extends Error {
    constructor(status, message) { super(message); this.status = status; }
  }

  async function api(path, { method = "GET", body } = {}) {
    const headers = { Accept: "application/json" };
    const t = currentToken();
    if (t) headers["X-Ops-Token"] = t;
    if (body !== undefined) headers["Content-Type"] = "application/json";
    let res;
    try {
      res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
    } catch {
      throw new ApiError(0, "Network error — is the server running?");
    }
    if (res.status === 401) {
      $("#token-banner").hidden = false;
      $("#token-input").focus();
      setLive("offline", "Locked");
      throw new ApiError(401, "Ops token required");
    }
    const data = await res.json().catch(() => null);
    if (!res.ok) {
      const detail = data && data.detail;
      const msg = typeof detail === "string" ? detail
        : Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : `HTTP ${res.status}`;
      throw new ApiError(res.status, msg);
    }
    return data;
  }

  function agentName() {
    const input = $("#agent-name");
    const name = input.value.trim();
    if (!name) {
      input.classList.add("needs-attention");
      input.focus();
      toast("Enter your name (top right) first — every action is recorded against it.", "error");
      return null;
    }
    input.classList.remove("needs-attention");
    return name;
  }

  // ------------------------------------------------------------------ KPIs

  async function loadMetrics() {
    const m = await api("/api/ops/metrics");
    $("#kpi-contacted").textContent = m.contacted.toLocaleString("en-IN");
    $("#kpi-resolved").textContent = m.resolved.toLocaleString("en-IN");
    $("#kpi-rescued").textContent = m.rescued.toLocaleString("en-IN");
    const saved = m.est_rto_cost_avoided_inr ?? m.rescued * RTO_COST_INR;
    const sub = `${fmtInr(saved)} RTO saved · ${m.rescued_pct}% of contacted`;
    // Two pieces, so a narrow tile wraps between them instead of cutting "5.6% of contacted" in half.
    $("#kpi-rescued-sub").replaceChildren(`${fmtInr(saved)} RTO saved · `, el("span", { class: "nowrap" }, `${m.rescued_pct}% of contacted`));
    $("#kpi-rescued-tile").title = `${m.rescued} shipments saved from return-to-origin (${sub}; ${m.rto_confirmed} returned to seller). `
      + "A rescue is a re-attempt, new address or prepaid switch confirmed in the TMS.";
    $("#kpi-ttr").textContent = fmtMinutes(m.median_time_to_resolve_minutes);
    $("#kpi-ttr-sub").textContent = m.p90_time_to_resolve_minutes === null ? "" : `p90 ${fmtMinutes(m.p90_time_to_resolve_minutes)}`;
    $("#kpi-cost").textContent = fmtInr(m.cost_per_rescued_inr);
    $("#kpi-cost-sub").textContent = `total ${fmtInr(m.total_cost_inr)}`;
    $("#kpi-needs").textContent = m.needs_ops;
    $("#kpi-human").textContent = m.human_active;
    $("#kpi-needs-ops").classList.toggle("kpi-warn", m.needs_ops > 0);
  }

  async function loadBrands() {
    const { items } = await api("/api/ops/brands");
    const select = $("#filter-brand");
    select.replaceChildren(el("option", { value: "" }, "Any"));
    for (const b of items) select.append(el("option", { value: b.name }, b.display_name));
  }

  // ------------------------------------------------------------------ list

  function filterParams() {
    const form = $("#filters");
    const params = new URLSearchParams();
    for (const [k, v] of new FormData(form).entries()) {
      if (String(v).trim()) params.set(k, String(v).trim());
    }
    return params;
  }

  async function loadList({ append = false } = {}) {
    const params = filterParams();
    const offset = append ? state.items.length : 0;
    params.set("limit", String(append ? PAGE_SIZE : Math.min(MAX_PAGE, Math.max(PAGE_SIZE, state.items.length))));
    params.set("offset", String(offset));
    const data = await api(`/api/ops/conversations?${params}`);
    state.items = append ? state.items.concat(data.items) : data.items;
    state.total = data.total;
    renderList();
  }

  function renderList() {
    const list = $("#conv-list");
    const scroll = list.scrollTop;
    list.replaceChildren(...state.items.map(renderListItem));
    if (!state.items.length) {
      list.append(el("li", { class: "list-empty" }, "No conversations match these filters."));
    }
    list.scrollTop = scroll;
    $("#list-count").textContent = `${state.items.length} of ${state.total}`;
    $("#btn-more").hidden = state.items.length >= state.total;
  }

  function renderListItem(c) {
    const who = { customer: "Customer", bot: "Bot", agent: "Agent", system: "System" };
    const preview = c.last_message
      ? [el("span", { class: "who" }, `${who[c.last_message.sender] || c.last_message.sender}: `), c.last_message.text]
      : ["No messages yet"];
    const waiting = c.minutes_waiting !== null && c.minutes_waiting !== undefined
      ? el("span", { class: `waiting${c.minutes_waiting >= WAITING_LATE_MIN ? " is-late" : ""}` },
        `waiting ${fmtMinutes(c.minutes_waiting)}`)
      : null;
    const chips = [statusChip(c.status)];
    const owner = ownerChip(c, false);
    if (owner) chips.push(owner);
    if (showOutcomeChip(c)) chips.push(chip(OUTCOME_LABELS[c.outcome] || c.outcome, "muted", true));
    chips.push(chip(REASONS[c.reason_code] || c.reason_code || "–", "muted", true));
    chips.push(chip(LANGS[c.language] || c.language, "muted", true));

    const button = el("button", {
      type: "button", class: "conv-item", "aria-current": c.id === state.selectedId ? "true" : "false",
      onclick: () => selectConversation(c.id),
    },
    el("span", { class: "conv-row" },
      el("span", { class: "conv-name" }, c.customer_first_name || "Customer"),
      el("span", { class: "conv-brand" }, `· ${c.brand || "–"}`),
      el("span", { class: "conv-time", title: fmtDateTime(c.updated_at) }, relTime(c.updated_at))),
    el("span", { class: "conv-row" }, el("span", { class: "mono" }, c.awb), waiting),
    el("span", { class: "conv-preview" }, ...preview),
    el("span", { class: "chips" }, ...chips));
    return el("li", {}, button);
  }

  /** Who holds the conversation: a named agent, nobody yet (bot handed it over), or the bot. */
  function ownership(c) {
    if (c.mode !== "human") return "bot";
    return c.assigned_to ? "agent" : "unassigned";
  }

  function ownerChip(c, withBot) {
    const open = OPEN_STATUSES.has(c.status);
    const who = ownership(c);
    if (who === "agent") return chip(`Human · ${c.assigned_to}`, "human");
    if (!open) return null;  // closed conversations: nobody is acting on them any more
    if (who === "unassigned") return chip("Waiting for agent", "needs_ops");
    return withBot ? chip("Bot", "active", true) : null;
  }

  /** The outcome chip, unless it only repeats the status chip ("Opted out" twice). */
  function showOutcomeChip(c) {
    return !!c.outcome && !(c.outcome === "opt_out" && c.status === "opted_out");
  }

  // ------------------------------------------------------------------ conversation

  async function selectConversation(id) {
    if (id !== state.selectedId) {
      // A half-typed reply belongs to the previous customer: never carry it across.
      const box = $("#composer-text");
      box.value = "";
      box.style.height = "";  // back to one row (autosize would read 0 while the pane is still hidden)
      state.showAllEvents = false;
      // A write dialog opened for the previous customer must not stay open over the next one.
      const dialog = $("#dialog");
      if (dialog.open && dialog.dataset.conv && dialog.dataset.conv !== id) dialog.close();
    }
    state.selectedId = id;
    state.tms = null;
    state.tmsSig = "";
    if (location.hash !== `#c=${id}`) history.replaceState(null, "", `#c=${id}`);
    renderList();
    markStale();
    showPane("chat-pane");
    await loadDetail({ includeTms: true });
  }

  /** While another conversation's detail is still on screen (the new one is loading), dim it and make it inert. */
  function markStale() {
    const stale = !!state.detail && state.detail.conversation.id !== state.selectedId;
    for (const node of [$("#chat"), $("#ship")]) {
      node.classList.toggle("is-stale", stale);
      node.setAttribute("aria-busy", String(stale));
    }
  }

  /**
   * Load the selected conversation. Only the latest request's answer is rendered.
   * `background` refreshes do not toast failures; they throw so the live badge can say "Offline".
   */
  async function loadDetail({ includeTms = false, background = false } = {}) {
    if (!state.selectedId) return;
    const id = state.selectedId;
    const seq = ++state.detailSeq;
    // Without a TMS snapshot yet (e.g. the first load was superseded), fetch it now.
    const withTms = includeTms || state.tms === null;
    try {
      const data = await api(`/api/ops/conversations/${encodeURIComponent(id)}?include_tms=${withTms}`);
      if (seq !== state.detailSeq) return;
      state.detail = data;
      const sig = writebackSig(data.writebacks);
      if (withTms) {
        state.tms = data.tms;
        state.tmsSig = sig;
      }
      renderDetail();
      // The bot or the customer wrote to the TMS since our snapshot (re-attempt, STOP, ...): fetch it again.
      if (!withTms && sig !== state.tmsSig) loadDetail({ includeTms: true, background: true }).catch(() => {});
    } catch (err) {
      if (seq !== state.detailSeq) return;
      if (err.status === 404) {
        toast("That conversation no longer exists.", "error");
        state.selectedId = null;
        state.detail = null;
        renderDetail();
      } else if (background) {
        throw err;
      } else {
        toast(err.message, "error");
      }
    }
  }

  function renderDetail() {
    const d = state.detail;
    $("#chat-empty").hidden = !!d;
    $("#chat").hidden = !d;
    $("#ship-empty").hidden = !!d;
    $("#ship").hidden = !d;
    markStale();
    if (!d) return;
    const c = d.conversation;
    const ndr = d.ndr || {};

    $("#chat-name").textContent = `${ndr.customer_name || "Customer"} · ${c.brand || ""}`;
    $("#chat-meta").replaceChildren(
      el("span", { class: "mono" }, c.awb), ` · ${REASONS[c.reason_code] || c.reason_code || ""}`,
      ` · ${LANGS[c.language] || c.language}`,
      c.status === "active" && c.mode !== "human" && c.state ? ` · ${STATE_LABELS[c.state] || humanize(c.state)}` : "");
    const chips = [statusChip(c.status)];
    const owner = ownerChip(c, true);
    if (owner) chips.push(owner);
    if (showOutcomeChip(c)) chips.push(chip(OUTCOME_LABELS[c.outcome] || c.outcome, "muted", true));
    $("#chat-chips").replaceChildren(...chips);
    $("#link-customer-view").href = `/chat/${encodeURIComponent(c.id)}`;

    // Only a named agent owns the chat. A hand-off from the bot (mode human, nobody assigned) still needs a takeover.
    const owned = ownership(c) === "agent";
    const unassigned = ownership(c) === "unassigned";
    const takeover = $("#btn-takeover");
    takeover.textContent = owned ? "Release to bot" : "Take over";
    takeover.classList.toggle("btn-primary", !owned);
    // The server says whether the customer is on the suppression list (STOP here or on another shipment).
    const silenced = c.suppressed === true || c.status === "opted_out";
    takeover.disabled = silenced && !owned;  // a person who already has the chat can still hand it back
    $("#optout-banner").hidden = !silenced;
    // Say where the STOP came from: this chat, or another parcel of the same customer.
    const oo = c.optout;
    $("#optout-banner").textContent = !oo || oo.here
      ? `Customer opted out (STOP)${oo ? ` on ${fmtDateTime(oo.at)}` : ""}. No messages or calls may be sent.`
      : `Customer opted out on another parcel, AWB ${oo.awb} (${fmtDateTime(oo.at)}).${c.outcome === "suppressed" ? " No greeting was sent for this one." : ""} No messages or calls may be sent.`;
    const call = $("#btn-call");
    call.hidden = !state.config.voice_enabled;
    call.disabled = silenced;
    const composerOn = owned && !silenced;
    $("#composer-text").disabled = !composerOn;
    $("#composer-send").disabled = !composerOn;
    $("#composer-text").placeholder = silenced ? "Customer opted out — no further messages"
      : composerOn ? `Reply as ${c.assigned_to}…`
        : unassigned ? "The bot handed this to the desk. Take over to reply." : "Take over to reply to the customer";
    // After a return to seller is confirmed the TMS refuses every change, so do not offer them.
    const returned = c.outcome === "rto" || (state.tms && state.tms.status === "RTO_CONFIRMED");
    $$(".quick-actions [data-action]").forEach((b) => {
      b.disabled = silenced || returned;
      b.title = silenced ? "The customer opted out" : returned ? "The parcel is going back to the seller; the TMS accepts no more changes" : "";
    });

    renderMessages(d.messages, d.writebacks);
    renderShipment(d);
  }

  function renderMessages(messages, writebacks) {
    const box = $("#messages");
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    // Successful TMS writes are shown in the thread too, so the whole story reads in one place.
    const items = messages.map((m) => ({ at: m.created_at, m }));
    for (const w of writebacks || []) {
      if (w.status === "succeeded") items.push({ at: w.updated_at, w });
    }
    items.sort((a, b) => String(a.at).localeCompare(String(b.at)));
    const nodes = [];
    let lastDay = "";
    for (const item of items) {
      const day = fmtDay(item.at);
      if (day !== lastDay) {
        nodes.push(el("li", { class: "day-sep", "aria-hidden": "true" }, day));
        lastDay = day;
      }
      if (item.w) {
        nodes.push(writeMarker(item.w));
        continue;
      }
      const m = item.m;
      const label = m.sender === "agent" ? `Agent${m.meta && m.meta.agent ? ` · ${m.meta.agent}` : ""}`
        : m.sender === "bot" ? "Bot" : m.sender === "customer" ? "Customer" : null;
      nodes.push(el("li", { class: `msg msg-${m.sender}` },
        label && m.sender !== "system" ? el("span", { class: "msg-who" }, label) : null,
        el("div", { class: "bubble", lang: bubbleLang(m.text) }, linkify(m.text)),
        el("time", { class: "msg-time", datetime: m.created_at }, fmtTime(m.created_at))));
    }
    box.replaceChildren(...nodes);
    if (nearBottom || box.dataset.conv !== state.selectedId) box.scrollTop = box.scrollHeight;
    box.dataset.conv = state.selectedId;
  }

  function writeMarker(w) {
    const summary = payloadSummary(w.action, w.payload);
    const text = `✓ ${WRITE_LABELS[w.action] || humanize(w.action)}${summary ? ` · ${summary}` : ""} — written to TMS`;
    return el("li", { class: "msg msg-system msg-write", title: `Idempotency key ${w.idempotency_key}` },
      el("div", { class: "bubble" }, text),
      el("time", { class: "msg-time", datetime: w.updated_at }, `${fmtTime(w.updated_at)} · key …${w.idempotency_key.slice(-8)}`));
  }

  /** Hint the script to assistive tech and font fallback. */
  function bubbleLang(text) {
    if (/[஀-௿]/.test(text)) return "ta";
    if (/[ऀ-ॿ]/.test(text)) return "hi";
    return null;
  }

  // ------------------------------------------------------------------ shipment panel

  function renderShipment(d) {
    const ndr = d.ndr;
    const facts = $("#ndr-facts");
    if (!ndr) {
      facts.replaceChildren(el("dt", {}, "NDR"), el("dd", {}, "Not found locally"));
    } else {
      const addr = ndr.address || {};
      const rows = [
        ["Reason", REASONS[ndr.reason_code] || ndr.reason_code],
        ["Courier", ndr.courier_remark],
        ["Attempt", `#${ndr.attempt_no ?? "–"} · ${fmtDateTime(ndr.attempted_at)}`],
        ["Payment", `${paymentLabel(ndr.payment_mode)} · ${fmtInr(ndr.cod_amount)}`],
        ["Customer", ndr.customer_name],
        ["Phone", ndr.phone || "–"],
        ["Language", ndr.preferred_language ? (LANGS[ndr.preferred_language] || ndr.preferred_language) : "Not set"],
        ["Address", [addr.line1, addr.landmark, addr.city, addr.pincode].filter(Boolean).join(", ")],
        ["Items", (ndr.items || []).map((i) => `${i.qty}× ${i.name}`).join(", ")],
        ["NDR id", ndr.ndr_id],
      ];
      facts.replaceChildren(...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v || "–")]));
    }
    renderOutcome(d);
    renderTms();
    renderLedger(d.writebacks);
    renderTimeline(d.timeline);
  }

  /** The latest write to the TMS (not the opt-out), as the first card of the shipment pane. */
  function renderOutcome(d) {
    const card = $("#outcome-card");
    const w = (d.writebacks || []).filter((r) => r.action !== "opt_out").sort(latestFirst)[0];
    if (!w) {
      card.hidden = true;
      card.replaceChildren();
      return;
    }
    const kind = w.status === "succeeded" ? "ok" : (w.status === "rejected" || w.status === "failed") ? "bad" : "pending";
    const head = {
      ok: "✓ Written to TMS",
      pending: "Being confirmed with the TMS…",
      bad: w.status === "rejected" ? "✗ The TMS rejected it" : "✗ The TMS write failed",
    }[kind];
    const summary = payloadSummary(w.action, w.payload);
    const tries = Number(w.attempts) || 0;
    const effect = kind !== "ok" ? null
      : RESCUE_ACTIONS.has(w.action) ? `Return to origin avoided · about ${fmtInr(RTO_COST_INR)} of return freight saved`
        : w.action === "rto" ? "The parcel goes back to the seller" : null;
    card.className = `card outcome outcome-${kind}`;
    card.replaceChildren(...[  // filter: replaceChildren would print a null as the text "null"
      el("p", { class: "outcome-head" }, head),
      el("p", { class: "outcome-what" }, WRITE_LABELS[w.action] || humanize(w.action), summary ? ` · ${summary}` : ""),
      effect ? el("p", { class: "outcome-line" }, effect) : null,
      state.tms && state.tms.status ? el("p", { class: "outcome-line" }, `TMS now: ${outcomeTmsLabel(state.tms.status, w, kind)}`) : null,
      kind === "bad" && w.last_error ? el("p", { class: "outcome-line" }, w.last_error) : null,
      el("p", { class: "outcome-key", title: w.idempotency_key },
        "Idempotency key ", el("span", { class: "mono" }, `…${w.idempotency_key.slice(-8)}`),
        ` · ${tries} ${tries === 1 ? "try" : "tries"} · safe to retry, never double-booked`),
    ].filter(Boolean));
    card.hidden = false;
  }

  function renderTms() {
    const body = $("#tms-body");
    const s = state.tms;
    if (!s) {
      body.replaceChildren(el("p", { class: "subtle" }, "Not loaded. Press Refresh."));
      return;
    }
    if (s.error) {
      body.replaceChildren(el("p", { class: "notice" }, s.error));
      return;
    }
    const addr = s.address || {};
    const statusKind = { NDR: "needs_ops", REATTEMPT_SCHEDULED: "succeeded", RTO_CONFIRMED: "failed" }[s.status];
    const rows = [
      ["Status", chip(tmsStatusLabel(s.status), statusKind)],
      // The TMS keeps the old slot after an RTO; it no longer means anything.
      s.status === "RTO_CONFIRMED" ? null
        : ["Next attempt", s.next_attempt ? `${fmtDate(s.next_attempt.date)} · ${SLOTS[s.next_attempt.slot] || s.next_attempt.slot}` : "–"],
      ["Payment", paymentLabel(s.payment_mode)],
      s.payment_link ? ["Payment link", el("a", { href: s.payment_link, target: "_blank", rel: "noopener noreferrer" }, s.payment_link)] : null,
      ["Opted out", s.opted_out ? chip("Yes", "opted_out") : "No"],
      ["Address", [addr.line1, addr.landmark, addr.city, addr.pincode].filter(Boolean).join(", ") || "–"],
    ].filter(Boolean);
    const facts = el("dl", { class: "facts" }, ...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
    const reattempts = (s.timeline || []).filter((e) => e.event === "REATTEMPT_SCHEDULED").length;
    const warn = reattempts > 1
      ? el("p", { class: "notice" }, `${reattempts} re-attempts booked in the TMS timeline — check for a double booking.`)
      : null;
    const tl = el("ol", { class: "timeline" }, ...(s.timeline || []).map((e) => {
      const detail = typeof e.detail === "string" ? (REASONS[e.detail] || e.detail) : e.detail ? JSON.stringify(e.detail) : "";
      return el("li", { class: GOOD_EVENTS.has(e.event) ? "tl-good" : "" },
        el("div", { class: "tl-type" }, TMS_EVENT_LABELS[e.event] || humanize(e.event)),
        el("div", { class: "tl-meta" }, fmtDateTime(e.at)),
        detail ? el("div", { class: "tl-detail" }, linkify(detail)) : null);
    }));
    // replaceChildren would print a null argument as the text "null": pass only real nodes.
    body.replaceChildren(...[facts, warn, el("h4", {}, "TMS timeline"), tl].filter(Boolean));
  }

  function renderLedger(rows) {
    const body = $("#wb-body");
    if (!rows || !rows.length) {
      body.replaceChildren(el("p", { class: "subtle" }, "No write-backs yet."));
      return;
    }
    const table = el("table", { class: "ledger" },
      el("thead", {}, el("tr", {}, el("th", {}, "Action"), el("th", {}, "Status"), el("th", {}, "Key"), el("th", {}, "Tries"))),
      el("tbody", {}, ...rows.map((w) => el("tr", {},
        el("td", {}, ACTION_LABELS[w.action] || w.action, el("div", { class: "tl-detail" }, payloadSummary(w.action, w.payload))),
        el("td", {}, chip(humanize(w.status), w.status), w.last_error ? el("div", { class: "tl-detail" }, w.last_error) : null),
        el("td", {}, el("button", {
          type: "button", class: "key-btn", title: `${w.idempotency_key}\n(click to copy)`,
          onclick: () => copy(w.idempotency_key),
        }, shortKey(w.idempotency_key))),
        el("td", {}, String(w.attempts ?? 0))))));
    body.replaceChildren(table);
  }

  function payloadSummary(action, p) {
    if (!p) return "";
    if (action === "reattempt") return `${fmtDate(p.date)} · ${SLOTS[p.slot] || p.slot || ""}`;
    if (action === "address") return [p.line1, p.landmark, p.pincode].filter(Boolean).join(", ");
    if (action === "payment_mode") return p.mode === "prepaid" ? "" : humanize(p.mode);
    if (action === "rto") return p.reason || "";
    return "";
  }

  function renderTimeline(events) {
    const list = $("#timeline");
    const toggle = $("#timeline-toggle");
    const all = events || [];
    const chatty = all.filter((e) => CHATTY_EVENTS.has(e.type)).length;
    toggle.hidden = chatty === 0;
    toggle.textContent = state.showAllEvents ? "Hide messages" : `Show all ${all.length} events`;
    toggle.setAttribute("aria-expanded", String(state.showAllEvents));
    const shown = state.showAllEvents ? all : all.filter((e) => !CHATTY_EVENTS.has(e.type));
    if (!shown.length) {
      list.replaceChildren(el("li", {}, el("span", { class: "subtle" }, "No events yet.")));
      return;
    }
    list.replaceChildren(...shown.map((e) => {
      const cls = GOOD_EVENTS.has(e.type) ? "tl-good" : BAD_EVENTS.has(e.type) ? "tl-bad" : WARN_EVENTS.has(e.type) ? "tl-warn" : "";
      const detail = detailSummary(e.detail);
      return el("li", { class: cls },
        el("div", { class: "tl-type" }, EVENT_LABELS[e.type] || humanize(e.type)),
        el("div", { class: "tl-meta" }, `${fmtDateTime(e.created_at)} · ${actorLabel(e.actor)}`),
        detail ? el("div", { class: "tl-detail" }, detail) : null);
    }));
  }

  function actorLabel(actor) {
    if (!actor) return "system";
    const m = /^agent:(.+)$/.exec(actor);
    return m ? m[1] : actor;
  }

  function detailSummary(detail) {
    if (!detail || typeof detail !== "object") return "";
    return Object.entries(detail)
      .filter(([k, v]) => v !== null && v !== "" && typeof v !== "object" && !QUIET_DETAIL_KEYS.has(k))
      .map(([k, v]) => `${humanize(k).toLowerCase().replace(/\b(ndr|tms|rto|awb|cod)\b/g, (s) => s.toUpperCase())}: ${REASONS[v] || v}`)
      .join(" · ");
  }

  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
      toast("Idempotency key copied");
    } catch {
      toast(text);
    }
  }

  // ------------------------------------------------------------------ dialog

  /**
   * Open the shared dialog for one step: {title, body: () => Node, ok, danger, submit}.
   * `submit()` (sync or async) returns {error} to stay on the step with a message, {next: step}
   * to move to a follow-up step (e.g. form -> confirmation), or nothing to close the dialog.
   */
  function openDialog(step) {
    const dialog = $("#dialog");
    const ok = $("#dialog-ok");
    $("#dialog-title").textContent = step.title;
    $("#dialog-body").replaceChildren(step.body());
    $("#dialog-error").textContent = "";
    ok.textContent = step.ok || "Confirm";
    ok.className = `btn ${step.danger ? "btn-danger" : "btn-primary"}`;
    ok.disabled = false;
    $("#dialog-form").onsubmit = async (ev) => {
      ev.preventDefault();
      ok.disabled = true;
      try {
        const result = await step.submit();
        if (result && result.error) {
          $("#dialog-error").textContent = result.error;
          ok.disabled = false;
        } else if (result && result.next) {
          openDialog(result.next);
          if (result.error) $("#dialog-error").textContent = result.error;  // e.g. back to the form after a TMS rejection
        } else {
          dialog.close();
        }
      } catch (err) {
        $("#dialog-error").textContent = err.message;
        ok.disabled = false;
      }
    };
    if (!dialog.open) dialog.showModal();
    const first = $("#dialog-body input, #dialog-body select, #dialog-body textarea");
    (first || ok).focus();
  }

  function field(label, control) {
    return el("label", { class: "field" }, el("span", {}, label), control);
  }

  /** Final step before a write. `back()` (optional) rebuilds the form step, shown again if the TMS rejects the write. */
  function confirmStep(convId, title, summary, payloadAction, payload, danger, back) {
    return {
      title,
      ok: "Confirm & write to TMS",
      danger,
      body: () => el("div", {},
        el("p", { class: "confirm-summary" }, summary),
        el("p", { class: "subtle" }, "This writes to the TMS with an idempotency key, so a retry can never book it twice. The courier app picks it up on its next run.")),
      submit: async () => {
        const result = await runAction(convId, payloadAction, payload);
        if (result && result.error && back) return { next: back(), error: result.error };
        return result;
      },
    };
  }

  /** Write to the TMS for `convId`: the conversation the dialog was opened for, even if the selection moved since. */
  async function runAction(convId, action, payload) {
    const agent = agentName();
    if (!agent) return { error: "Enter your name first." };
    const id = convId;
    const { result } = await api(`/api/ops/conversations/${encodeURIComponent(id)}/actions`,
      { method: "POST", body: { agent, action, payload } });
    if (result.ok) {
      toast(`${ACTION_LABELS[action]} written to TMS${result.replayed ? " (already done — replayed)" : ""}.`, "ok");
    } else {
      const why = [result.error_code, result.message].filter(Boolean).join(": ");
      if (result.status === "rejected") return { error: `TMS rejected it — ${why || "invalid request"}` };
      toast(`Write-back ${result.status}${why ? ` — ${why}` : ""}. It stays in the ledger for follow-up.`, "error");
    }
    await loadDetail({ includeTms: true });
    scheduleRefresh();
    return null;
  }

  function actionDialog(action) {
    if (!state.detail) return;
    if (!agentName()) return;
    const c = state.detail.conversation;
    $("#dialog").dataset.conv = c.id;  // cleared on close; selecting another conversation closes the dialog
    const ndr = state.detail.ndr || {};
    if (action === "reattempt") {
      const window_ = reattemptWindow();
      const dateInput = el("input", { type: "date", name: "date", required: true, min: window_[0], max: window_[window_.length - 1], value: window_[1] || window_[0] });
      const slot = el("select", { name: "slot", required: true },
        ...Object.entries(SLOTS).map(([v, l]) => el("option", { value: v }, l)));
      const quick = el("div", { class: "date-chips" }, ...window_.map((d) =>
        el("button", { type: "button", class: "btn btn-sm", onclick: () => { dateInput.value = d; } }, fmtDate(d))));
      openDialog({
        title: `Schedule re-attempt · ${c.awb}`,
        ok: "Review",
        body: () => el("div", { class: "stack" },
          el("div", { class: "field-row" }, field("Date (IST, no Sundays)", dateInput), field("Slot", slot)),
          el("p", { class: "subtle", style: "margin-top:8px" }, "Valid dates:"), quick),
        submit: () => {
          const date = dateInput.value;
          if (!window_.includes(date)) {
            return { error: `Pick one of: ${window_.map(fmtDate).join(", ")} (today to +3 days, no Sundays).` };
          }
          return { next: confirmStep(c.id, "Confirm re-attempt",
            `Re-attempt ${c.awb} on ${fmtDate(date)}, ${SLOTS[slot.value].toLowerCase()}.`,
            "reattempt", { date, slot: slot.value, note: `Scheduled by ops (${$("#agent-name").value.trim()})` }) };
        },
      });
    } else if (action === "address") {
      const addr = ndr.address || {};
      openDialog(addressStep(c, { line1: addr.line1 || "", landmark: addr.landmark || "", city: addr.city || "", pincode: addr.pincode || "" }));
    } else if (action === "payment_mode") {
      openDialog(confirmStep(c.id, `Switch to prepaid · ${c.awb}`,
        `Switch ${c.awb} from cash on delivery to prepaid. The TMS sends the customer a payment link.`,
        "payment_mode", { mode: "prepaid" }));
    } else if (action === "rto") {
      const reason = el("input", { name: "reason", required: true, maxlength: 200, value: "Customer declined delivery" });
      openDialog({
        title: `Confirm RTO · ${c.awb}`,
        ok: "Review",
        danger: true,
        body: () => el("div", {}, field("Reason", reason),
          el("p", { class: "subtle", style: "margin-top:8px" }, "Return to origin costs the brand ₹150–200. Only confirm if the customer insists.")),
        submit: () => reason.value.trim()
          ? { next: confirmStep(c.id, "Confirm return to origin", `Return ${c.awb} to origin: “${reason.value.trim()}”.`, "rto", { reason: reason.value.trim() }, true) }
          : { error: "Give a reason." },
      });
    }
  }

  /** Address form; `values` pre-fill it (the NDR address, or what the agent typed before a rejection). */
  function addressStep(c, values) {
    const line1 = el("input", { name: "line1", required: true, maxlength: 200, value: values.line1 });
    const landmark = el("input", { name: "landmark", required: true, maxlength: 120, value: values.landmark });
    const city = el("input", { name: "city", required: true, maxlength: 80, value: values.city });
    const pincode = el("input", { name: "pincode", required: true, inputmode: "numeric", pattern: "[0-9]{6}", maxlength: 6, value: values.pincode });
    return {
      title: `Update address · ${c.awb}`,
      ok: "Review",
      body: () => el("div", { class: "stack" },
        field("House / flat, building, street", line1),
        field("Landmark", landmark),
        el("div", { class: "field-row" }, field("City", city), field("Pincode", pincode))),
      submit: async () => {
        const v = { line1: line1.value.trim(), landmark: landmark.value.trim(), city: city.value.trim(), pincode: pincode.value.trim() };
        if (!v.line1 || !v.landmark || !v.city) return { error: "House/flat, landmark and city are all required." };
        if (!/^\d{6}$/.test(v.pincode)) return { error: "Pincode must be exactly 6 digits." };
        // Ask the TMS before the review step, so an unserviceable pincode is caught here, not at write time.
        try {
          const pin = await api(`/api/ops/conversations/${encodeURIComponent(c.id)}/pincodes/${v.pincode}`);
          if (!pin.valid) return { error: `Pincode ${v.pincode} does not exist. Check it with the customer.` };
          if (!pin.serviceable) return { error: `Pincode ${v.pincode} is not serviceable: the courier does not deliver there.` };
        } catch (err) {
          if (err.status === 401) throw err;
          // TMS unreachable: let the write itself decide.
        }
        return { next: confirmStep(c.id, "Confirm new address",
          `${v.line1}, near ${v.landmark}, ${v.city} ${v.pincode}`, "address", v, false, () => addressStep(c, v)) };
      },
    };
  }

  function simulateDialog() {
    const reason = el("select", { name: "reason_code" }, ...Object.entries(REASONS).map(([v, l]) => el("option", { value: v }, l)));
    const language = el("select", { name: "language" },
      el("option", { value: "en" }, "English"), el("option", { value: "hi" }, "Hindi"), el("option", { value: "ta" }, "Tamil"));
    const defaultName = DEMO_NAMES[Math.floor(Math.random() * DEMO_NAMES.length)];
    const name = el("input", { name: "customer_name", required: true, maxlength: 80, value: defaultName });
    openDialog({
      title: "Simulate an NDR (sandbox)",
      ok: "Create & open chat",
      body: () => el("div", {},
        el("div", { class: "field-row" }, field("Failure reason", reason), field("Preferred language", language)),
        field("Customer name", name),
        el("p", { class: "subtle", style: "margin-top:8px" }, "Creates a fresh NDR in the TMS sandbox and opens the customer's chat in a new tab.")),
      submit: async () => {
        if (!name.value.trim()) return { error: "Give the customer a name." };
        // Open the tab synchronously (inside the click) so popup blockers allow it.
        const tab = window.open("about:blank", "_blank");
        try {
          const res = await api("/api/ops/simulate", {
            method: "POST", body: { reason_code: reason.value, language: language.value, customer_name: name.value.trim() },
          });
          if (tab) tab.location.href = res.chat_url;
          else toast(`Chat ready at ${res.chat_url} (pop-up blocked)`);
          toast(`Sandbox NDR ${res.awb} created.`, "ok");
          await loadList();
          await selectConversation(res.conversation_id);
          return null;
        } catch (err) {
          if (tab) tab.close();
          throw err;
        }
      },
    });
  }

  // ------------------------------------------------------------------ actions

  async function toggleTakeover() {
    const d = state.detail;
    if (!d) return;
    const agent = agentName();
    if (!agent) return;
    // A bot hand-off (mode human, nobody assigned) is taken over, not released.
    const human = ownership(d.conversation) === "agent";
    const btn = $("#btn-takeover");
    btn.disabled = true;
    try {
      await api(`/api/ops/conversations/${encodeURIComponent(d.conversation.id)}/${human ? "release" : "takeover"}`,
        { method: "POST", body: { agent } });
      toast(human ? "Handed back to the bot." : "You have the conversation. The bot is silent.", "ok");
      await loadDetail({ includeTms: false });
      if (!human) $("#composer-text").focus();
      scheduleRefresh();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      renderDetail();  // re-derive the button state (it stays disabled for an opted-out customer)
    }
  }

  async function callCustomer() {
    const d = state.detail;
    if (!d) return;
    const agent = agentName();
    if (!agent) return;
    const ok = window.confirm("Call this customer now? They hear the voice menu: 1 morning, 2 evening, "
      + "3 talk to the team, 9 return the parcel. Their key press is written to the TMS.");
    if (!ok) return;
    const btn = $("#btn-call");
    btn.disabled = true;
    try {
      const res = await api(`/api/ops/conversations/${encodeURIComponent(d.conversation.id)}/call`,
        { method: "POST", body: { agent } });
      if (res.placed) toast(`Calling the customer (call ${res.sid || "placed"}).`, "ok");
      else toast(res.message || `The call was not placed (${res.reason}).`, "error");
      scheduleRefresh();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      renderDetail();
    }
  }

  async function loadConfig() {
    try {
      state.config = { ...state.config, ...(await api("/api/ops/config")) };
    } catch (err) {
      if (err.status === 401) throw err;
      // older server without /config: keep the defaults (no call button)
    }
  }

  async function sendAgentMessage(ev) {
    ev.preventDefault();
    const box = $("#composer-text");
    const text = box.value.trim();
    if (!text || !state.detail) return;
    const agent = agentName();
    if (!agent) return;
    $("#composer-send").disabled = true;
    try {
      await api(`/api/ops/conversations/${encodeURIComponent(state.detail.conversation.id)}/messages`,
        { method: "POST", body: { agent, text } });
      box.value = "";
      autosize(box);
      await loadDetail({ includeTms: false });
    } catch (err) {
      toast(err.message, "error");
    } finally {
      $("#composer-send").disabled = box.disabled;
    }
  }

  async function pollNow() {
    const btn = $("#btn-poll");
    btn.disabled = true;
    try {
      const { new_ndrs: n } = await api("/api/ops/poll", { method: "POST" });
      toast(n ? `${n} new NDR${n === 1 ? "" : "s"} ingested.` : "No new NDRs in the TMS.", "ok");
      scheduleRefresh();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  }

  function autosize(t) {
    t.style.height = "auto";
    if (t.scrollHeight) t.style.height = `${Math.min(t.scrollHeight, 160)}px`;  // 0 while hidden: keep "auto"
  }

  // ------------------------------------------------------------------ live refresh

  function scheduleRefresh() {
    clearTimeout(state.refreshTimer);
    state.refreshTimer = setTimeout(refreshAll, 300);
  }

  /**
   * Reload list, KPIs and the open conversation. The badge follows the result: a failure says
   * "Offline", the next success puts it back to "Live" (stream open) or "Polling" (and, while
   * polling, tries to get the stream back).
   */
  async function refreshAll() {
    try {
      await Promise.all([loadList(), loadMetrics(), loadDetail({ background: true })]);
    } catch (err) {
      if (err.status !== 401) setLive("offline", "Offline");
      return;
    }
    if (sseOpen()) {
      setLive("live", "Live");
    } else {
      setLive("polling", "Polling");
      if (!state.source && Date.now() - state.sseStartedAt >= SSE_RETRY_MS) startLive();
    }
  }

  function sseOpen() {
    return !!state.source && state.source.readyState === 1;  // EventSource.OPEN
  }

  function setLive(kind, text) {
    const ind = $("#live-indicator");
    ind.className = `live is-${kind}`;
    $("#live-text").textContent = text;
  }

  function stopLive() {
    if (state.source) state.source.close();
    state.source = null;
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }

  function startLive() {
    stopLive();  // exactly one live-refresh mechanism at a time
    state.sseStartedAt = Date.now();
    state.sseErrors = 0;
    if (!("EventSource" in window)) {
      startPolling();
      return;
    }
    const t = currentToken();
    const src = new EventSource(`/api/ops/stream${t ? `?token=${encodeURIComponent(t)}` : ""}`);
    state.source = src;
    src.onopen = () => { state.sseErrors = 0; setLive("live", "Live"); };
    src.onmessage = () => { state.sseErrors = 0; scheduleRefresh(); };
    src.onerror = () => {
      if (state.source !== src) return;
      state.sseErrors += 1;
      // CLOSED means the browser gave up (e.g. an HTTP error): it will not reconnect by itself.
      if (src.readyState === 2 || state.sseErrors >= SSE_MAX_ERRORS) {
        src.close();
        state.source = null;
        startPolling();
      } else {
        setLive("polling", "Reconnecting…");
      }
    };
  }

  /** Fallback: refresh every few seconds; refreshAll() retries the stream while this runs. */
  function startPolling() {
    setLive("polling", "Polling");
    clearInterval(state.pollTimer);
    state.pollTimer = setInterval(refreshAll, POLL_FALLBACK_MS);
  }

  /** The height above the desk, so the narrow layouts can size the panes to the screen. */
  function syncChromeHeight() {
    const top = $(".desk").getBoundingClientRect().top + window.scrollY;
    document.documentElement.style.setProperty("--chrome-h", `${Math.round(top)}px`);
  }

  // ------------------------------------------------------------------ layout (mobile tabs)

  function showPane(id) {
    $$(".pane").forEach((p) => p.classList.toggle("is-active", p.id === id));
    $$(".pane-tabs button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.pane === id)));
  }

  // ------------------------------------------------------------------ boot

  function bind() {
    const filters = $("#filters");
    let searchTimer = null;
    filters.addEventListener("change", () => loadList().catch((e) => toast(e.message, "error")));
    filters.addEventListener("input", (ev) => {
      if (ev.target.name !== "q") return;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => loadList().catch((e) => toast(e.message, "error")), 250);
    });
    filters.addEventListener("submit", (ev) => ev.preventDefault());
    filters.addEventListener("reset", () => setTimeout(() => loadList().catch((e) => toast(e.message, "error"))));

    $("#kpi-needs-ops").addEventListener("click", () => applyQuickFilter({ status: "needs_ops", mode: "" }));
    $("#kpi-human-active").addEventListener("click", () => applyQuickFilter({ status: "", mode: "human" }));

    $("#btn-more").addEventListener("click", () => loadList({ append: true }).catch((e) => toast(e.message, "error")));
    $("#btn-takeover").addEventListener("click", toggleTakeover);
    $("#btn-call").addEventListener("click", callCustomer);
    $("#btn-poll").addEventListener("click", pollNow);
    $("#btn-simulate").addEventListener("click", simulateDialog);
    $("#btn-refresh-tms").addEventListener("click", () => loadDetail({ includeTms: true }));
    $("#timeline-toggle").addEventListener("click", () => {
      state.showAllEvents = !state.showAllEvents;
      if (state.detail) renderTimeline(state.detail.timeline);
    });
    $$(".quick-actions [data-action]").forEach((b) => b.addEventListener("click", () => actionDialog(b.dataset.action)));
    $("#dialog-cancel").addEventListener("click", () => $("#dialog").close());
    $("#dialog").addEventListener("close", () => { delete $("#dialog").dataset.conv; });

    const composer = $("#composer-text");
    $("#composer").addEventListener("submit", sendAgentMessage);
    composer.addEventListener("input", () => autosize(composer));
    composer.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
        ev.preventDefault();
        $("#composer").requestSubmit();
      }
    });

    const agent = $("#agent-name");
    // A default name keeps the first click from failing; it is still recorded on every action and can be changed.
    agent.value = DEFAULT_AGENT;
    try { agent.value = localStorage.getItem(AGENT_KEY) || DEFAULT_AGENT; } catch { /* storage disabled */ }
    agent.addEventListener("change", () => {
      agent.classList.remove("needs-attention");
      try { localStorage.setItem(AGENT_KEY, agent.value.trim()); } catch { /* storage disabled */ }
    });

    $("#token-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      setToken($("#token-input").value.trim());
      $("#token-banner").hidden = true;
      stopLive();
      boot();
    });

    $$(".pane-tabs button").forEach((b) => b.addEventListener("click", () => showPane(b.dataset.pane)));

    // A pasted "#c=<id>" link switches the open conversation without a reload.
    window.addEventListener("hashchange", () => {
      const m = location.hash.match(/^#c=(.+)$/);
      const id = m && decodeURIComponent(m[1]);
      if (id && id !== state.selectedId) selectConversation(id);
    });

    // Network back after an outage: reconnect the stream at once instead of waiting for the next retry.
    window.addEventListener("online", () => { startLive(); scheduleRefresh(); });
    window.addEventListener("offline", () => setLive("offline", "Offline"));

    syncChromeHeight();
    window.addEventListener("resize", syncChromeHeight);
    if ("ResizeObserver" in window) {
      const ro = new ResizeObserver(syncChromeHeight);
      ro.observe($(".topbar"));
      ro.observe($("#token-banner"));
    }

    document.addEventListener("keydown", (ev) => {
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
      if (ev.key === "/" && !typing) {
        ev.preventDefault();
        $("#filters input[name=q]").focus();
      }
    });
  }

  function applyQuickFilter(values) {
    const form = $("#filters");
    for (const [k, v] of Object.entries(values)) form.elements[k].value = v;
    showPane("list-pane");
    loadList().catch((e) => toast(e.message, "error"));
  }

  async function boot() {
    try {
      await Promise.all([loadMetrics(), loadList(), loadBrands().catch(() => null), loadConfig()]);
      const m = location.hash.match(/^#c=(.+)$/);
      if (m) await selectConversation(decodeURIComponent(m[1]));
      startLive();
    } catch (err) {
      if (err.status !== 401) {
        toast(err.message, "error");
        setLive("offline", "Offline");
        startPolling();
      }
    }
  }

  captureTokenFromUrl();
  bind();
  boot();
})();
