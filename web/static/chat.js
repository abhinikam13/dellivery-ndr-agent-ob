/* Dellivery Assist — customer web chat.
 *
 * The page lives at /chat/{conversation_id}. It polls
 * GET /api/chat/{id}/messages?after={lastId} every 2 s and sends with
 * POST /api/chat/{id}/messages {"text"}; the POST answers with the bot's
 * replies once the agent has finished acting. Message text is always rendered
 * with text nodes (links are built as anchors), never as HTML.
 */
(() => {
  "use strict";

  const POLL_MS = 2000;
  const POLL_HIDDEN_MS = 10000;

  const conversationId = (() => {
    const fromPath = location.pathname.match(/\/chat\/([^/?#]+)/);
    if (fromPath) return decodeURIComponent(fromPath[1]);
    return new URLSearchParams(location.search).get("id");
  })();

  const els = {
    thread: document.getElementById("thread"),
    list: document.getElementById("messages"),
    typing: document.getElementById("typing"),
    banner: document.getElementById("banner"),
    form: document.getElementById("composer"),
    text: document.getElementById("text"),
    send: document.getElementById("send"),
    brand: document.getElementById("brand-name"),
    avatar: document.getElementById("brand-avatar"),
    status: document.getElementById("head-status"),
  };

  const state = {
    lastId: 0,
    seen: new Set(),     // server message ids already rendered
    pending: [],         // local customer bubbles awaiting their server id: {text, node}
    inFlight: 0,         // POSTs waiting for the agent's reply
    polling: false,
    stopped: false,
    lastDay: "",
    lastSide: "",
    timer: null,
  };

  const timeFmt = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
  const dayFmt = new Intl.DateTimeFormat(undefined, { weekday: "long", day: "numeric", month: "long" });

  // ------------------------------------------------------------------ rendering

  function linkify(text) {
    const frag = document.createDocumentFragment();
    const re = /https?:\/\/[^\s<>"']+[^\s<>"'.,;:!?)]/g;
    let last = 0;
    for (const m of text.matchAll(re)) {
      frag.append(text.slice(last, m.index));
      const a = document.createElement("a");
      a.href = m[0];
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = m[0];
      frag.append(a);
      last = m.index + m[0].length;
    }
    frag.append(text.slice(last));
    return frag;
  }

  function scriptLang(text) {
    if (/[஀-௿]/.test(text)) return "ta";
    if (/[ऀ-ॿ]/.test(text)) return "hi";
    return "";
  }

  function tickSvg() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 16 11");
    svg.setAttribute("class", "tick");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("fill", "currentColor");
    svg.append(path);
    return svg;
  }

  /** Delivery status of an outgoing bubble: "pending" (clock-ish single tick), "sent", "read", "failed". */
  function setTick(node, status) {
    const meta = node.querySelector(".meta");
    let tick = meta.querySelector(".tick");
    if (!tick) {
      tick = tickSvg();
      meta.append(tick);
    }
    const single = "M11.1 1.3 5.3 8.6 2.4 5.9 1.4 7l3.9 3.6 6.9-8.5z";
    const double = "M15.1 1.3 9.3 8.6l-.9-.8-1 1.1 2 1.7 6.8-8.5zM11.1 1.3 5.3 8.6 2.4 5.9 1.4 7l3.9 3.6 6.9-8.5z";
    tick.firstChild.setAttribute("d", status === "pending" ? single : double);
    tick.classList.toggle("read", status === "read");
    node.classList.toggle("failed", status === "failed");
    tick.style.display = status === "failed" ? "none" : "";
    const label = { pending: "Sending", sent: "Delivered", read: "Seen", failed: "Not sent" }[status];
    tick.setAttribute("aria-label", label);
    node.dataset.status = status;
  }

  function addDaySeparator(date) {
    const day = dayFmt.format(date);
    if (day === state.lastDay) return;
    state.lastDay = day;
    const sep = document.createElement("li");
    sep.className = "day";
    const today = dayFmt.format(new Date());
    sep.textContent = day === today ? "Today" : day;
    els.list.append(sep);
    state.lastSide = "";
  }

  function bubble({ text, sender, createdAt }) {
    const date = createdAt ? new Date(createdAt) : new Date();
    addDaySeparator(date);
    const side = sender === "customer" ? "out" : "in";
    const li = document.createElement("li");
    li.className = `msg ${side}${state.lastSide !== side ? " first-of-run" : ""}`;
    const lang = scriptLang(text);
    if (lang) li.lang = lang;
    if (sender === "agent" && state.lastSide !== "agent") {
      const who = document.createElement("span");
      who.className = "who";
      who.textContent = "Dellivery team";
      li.append(who);
    }
    li.append(linkify(text));
    const meta = document.createElement("span");
    meta.className = "meta";
    const time = document.createElement("time");
    time.dateTime = date.toISOString();
    time.textContent = timeFmt.format(date);
    meta.append(time);
    li.append(meta);
    els.list.append(li);
    state.lastSide = sender === "agent" ? "agent" : side;
    return li;
  }

  function nearBottom() {
    const t = els.thread;
    return t.scrollHeight - t.scrollTop - t.clientHeight < 120;
  }

  function scrollToEnd() {
    els.thread.scrollTop = els.thread.scrollHeight;
  }

  /** Mark every delivered outgoing bubble as read once the other side has answered after it. */
  function markRead() {
    for (const node of els.list.querySelectorAll(".msg.out[data-status=sent]")) setTick(node, "read");
  }

  /** Render server messages (dedupe by id; reconcile with locally-sent bubbles). */
  function addServerMessages(messages) {
    const stick = nearBottom();
    let sawReply = false;
    for (const m of messages) {
      if (m.sender === "system") continue;
      if (typeof m.id === "number") {
        if (state.seen.has(m.id)) continue;
        state.seen.add(m.id);
        state.lastId = Math.max(state.lastId, m.id);
      }
      if (m.sender === "customer") {
        const idx = state.pending.findIndex((p) => p.text === m.text);
        if (idx !== -1) {
          const [p] = state.pending.splice(idx, 1);
          if (p.node.dataset.status !== "read") setTick(p.node, "sent");
          continue;
        }
        setTick(bubble({ text: m.text, sender: "customer", createdAt: m.created_at }), "sent");
      } else {
        markRead();
        bubble({ text: m.text, sender: m.sender, createdAt: m.created_at });
        sawReply = true;
      }
    }
    if (sawReply || stick) scrollToEnd();
  }

  function setTyping(on) {
    els.typing.hidden = !on;
    els.status.textContent = on ? "typing…" : "Dellivery Assist";
    if (on && nearBottom()) scrollToEnd();
  }

  function showBanner(text) {
    els.banner.textContent = text;
    els.banner.hidden = !text;
  }

  function applyMeta(data) {
    const brand = data && (data.brand || (data.conversation && data.conversation.brand));
    if (!brand || els.brand.textContent === brand) return;
    els.brand.textContent = brand;
    els.avatar.textContent = brand.trim().charAt(0).toUpperCase();
    document.title = `${brand} · Dellivery Assist`;
  }

  // ------------------------------------------------------------------ network

  const apiBase = () => `/api/chat/${encodeURIComponent(conversationId)}/messages`;

  function messagesOf(data) {
    if (Array.isArray(data)) return data;
    return (data && Array.isArray(data.messages)) ? data.messages : [];
  }

  async function poll() {
    if (state.polling || state.stopped) return;
    state.polling = true;
    try {
      const res = await fetch(`${apiBase()}?after=${state.lastId}`, { headers: { Accept: "application/json" } });
      if (res.status === 404) {
        stop("This chat link is no longer active.");
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      applyMeta(data);
      addServerMessages(messagesOf(data));
      showBanner("");
      // After STOP nothing more is sent to this customer, so do not invite them to keep typing.
      if (data && data.conversation && data.conversation.status === "opted_out") {
        closeComposer("You opted out. We won't message you about this order again.");
      }
    } catch {
      showBanner("Connection lost. Retrying…");
    } finally {
      state.polling = false;
      schedule();
    }
  }

  function schedule() {
    clearTimeout(state.timer);
    if (!state.stopped) state.timer = setTimeout(poll, document.hidden ? POLL_HIDDEN_MS : POLL_MS);
  }

  function stop(message) {
    state.stopped = true;
    clearTimeout(state.timer);
    showBanner(message);
    closeComposer("This chat is closed");
  }

  function closeComposer(placeholder) {
    if (els.text.disabled && els.text.placeholder === placeholder) return;
    els.text.value = "";
    els.text.disabled = true;
    els.send.disabled = true;
    els.text.placeholder = placeholder;
    autosize();
  }

  async function send(text, existingNode) {
    const node = existingNode || bubble({ text, sender: "customer" });
    setTick(node, "pending");
    const entry = { text, node };
    state.pending.push(entry);
    // Entries stay after a successful POST so a poll racing the POST cannot render a duplicate;
    // keep only the most recent ones.
    if (state.pending.length > 50) state.pending.shift();
    scrollToEnd();
    state.inFlight += 1;
    setTyping(true);
    try {
      const res = await fetch(apiBase(), {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ text }),
      });
      if (res.status === 404) {
        stop("This chat link is no longer active.");
        throw new Error("gone");
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (node.dataset.status === "pending") setTick(node, "sent");
      const replies = messagesOf(data);
      if (replies.length && replies.every((m) => typeof m.id === "number")) {
        addServerMessages(replies);
      } else {
        // Replies without ids cannot be de-duplicated against the poll, so let the poll render them.
        clearTimeout(state.timer);
        poll();
      }
    } catch {
      const idx = state.pending.indexOf(entry);
      if (idx !== -1) state.pending.splice(idx, 1);
      markFailed(node, text);
    } finally {
      state.inFlight -= 1;
      setTyping(state.inFlight > 0);
    }
  }

  function markFailed(node, text) {
    setTick(node, "failed");
    const meta = node.querySelector(".meta");
    if (meta.querySelector(".retry")) return;
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "retry";
    retry.textContent = "Not sent · Retry";
    retry.addEventListener("click", () => {
      retry.remove();
      send(text, node);
    });
    meta.prepend(retry);
  }

  // ------------------------------------------------------------------ composer

  function autosize() {
    els.text.style.height = "auto";
    els.text.style.height = `${Math.min(els.text.scrollHeight, 130)}px`;
  }

  function bind() {
    els.text.addEventListener("input", () => {
      els.send.disabled = !els.text.value.trim() || state.stopped;
      autosize();
    });
    els.text.addEventListener("keydown", (ev) => {
      // Enter sends on desktop; on touch keyboards Enter inserts a newline like WhatsApp.
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing && !matchMedia("(pointer: coarse)").matches) {
        ev.preventDefault();
        els.form.requestSubmit();
      }
    });
    els.form.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const text = els.text.value.trim();
      if (!text || state.stopped) return;
      els.text.value = "";
      els.send.disabled = true;
      autosize();
      send(text);
      els.text.focus();
    });
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && !state.polling) {
        clearTimeout(state.timer);
        poll();
      }
    });
  }

  bind();
  if (!conversationId) {
    stop("This chat link is incomplete.");
  } else {
    poll();
  }
})();
