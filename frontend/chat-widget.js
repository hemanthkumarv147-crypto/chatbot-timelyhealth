(() => {
  "use strict";

  if (window.__TH_CHAT_WIDGET_LOADED__) return;
  window.__TH_CHAT_WIDGET_LOADED__ = true;

  const script = document.currentScript;
  const mount = document.getElementById(script?.dataset.mount || "");
  const inline = Boolean(mount);
  const scriptUrl = new URL(script?.src || "/static/chat-widget.js", document.baseURI);
  const config = {
    apiBaseUrl: script?.dataset.apiBase || scriptUrl.origin,
    chatEndpoint: "/chat",
    resetEndpoint: "/reset",
    readyEndpoint: "/ready",
    requestTimeoutMs: 90000,
    maxMessageChars: 500,
    inputMaxHeightMultiline: 120,
    storageKey: "th-chat-session",
    welcomeMessage: "Hello! Welcome to Timely Health. How can I help you today?",
    ...window.TH_CHAT_OVERRIDES,
  };
  const endpoint = (path) => String(config.apiBaseUrl).replace(/\/$/, "") + path;
  const icons = {
    heart: '<path d="M20.8 8.6c0 4.6-8.8 9.9-8.8 9.9S3.2 13.2 3.2 8.6a4.4 4.4 0 0 1 8.8-.8 4.4 4.4 0 0 1 8.8.8Z"/><path d="M7.5 12h2.6l1.2-2.2 1.6 4.4 1.1-2.2h2.5"/>',
    services: '<path d="M5 3v2m6-2v2M3 5v3a5 5 0 0 0 10 0V5m-10 0h2m6 0h2M8 13v2a5 5 0 0 0 10 0v-2"/><circle cx="18" cy="11" r="2"/>',
    products: '<rect x="3" y="7" width="18" height="14" rx="2"/><path d="M8 7V5a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2M3 12h18m-11 0v2h4v-2"/>',
    calendar: '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4m10-4v4M3 10h18m-9 3v5m-2.5-2.5h5"/>',
    membership: '<rect x="3" y="5" width="18" height="14" rx="3"/><circle cx="8.5" cy="11" r="1.4"/><path d="M6 16c0-2.5 5-2.5 5 0m3-6h4m-4 4h3"/>',
    phone: '<path d="m7 3 3 4-2 2c1.6 3.1 3.9 5.4 7 7l2-2 4 3-1 3c-.3.8-1 1-1.8 1C10.3 20.6 3.4 13.7 3 5.8 3 5 3.2 4.3 4 4l3-1Z"/>',
    faq: '<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 4.2 1.8c-1.2 1-1.7 1.5-1.7 2.7M12 17h.01"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    moon: '<path d="M20.8 14.3A9 9 0 0 1 9.7 3.2a9 9 0 1 0 11.1 11.1Z"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19m0-14-1.5 1.5m-11 11L5 19"/>',
    close: '<path d="m6 6 12 12M18 6 6 18"/>',
    send: '<path d="m3 11 17-7-6 17-3-7-8-3Zm8 3 9-10"/>',
  };
  const icon = (name) => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + icons[name] + "</svg>";
  const actions = [
    ["services", "Our Services", "Explore healthcare services", "What services does Timely Health offer?"],
    ["products", "Products Offering", "Explore available products", "What products does Timely Health offer?"],
    ["membership", "Membership", "Explore membership options", "What membership options does Timely Health offer?"],
    ["heart", "About Us", "Get to know Timely Health", "What is Timely Health and what is its mission?"],
    ["phone", "Contact Us", "Find ways to reach us", "How can I contact Timely Health?"],
    ["faq", "FAQs", "Browse common questions", "What are some common questions about Timely Health?"],
  ];

  const stylesheet = document.createElement("link");
  stylesheet.rel = "stylesheet";
  stylesheet.href = new URL("css/chat.css", scriptUrl).href;
  document.head.append(stylesheet);

  const root = document.createElement("div");
  root.className = "th-chat-root" + (inline ? " th-chat-inline" : "");
  const cssOptions = {
    buttonSize: "--th-launcher-size", buttonOffsetRight: "--th-launcher-right",
    buttonOffsetBottom: "--th-launcher-bottom", panelWidth: "--th-panel-width",
    panelHeight: "--th-panel-height", panelOffsetRight: "--th-panel-right",
    panelOffsetBottom: "--th-panel-bottom", panelRadius: "--th-panel-radius",
    siteButtonLift: "--th-lift",
  };
  for (const [key, property] of Object.entries(cssOptions)) {
    if (Number.isFinite(config[key])) root.style.setProperty(property, config[key] + "px");
  }
  if (config.panelMaxHeight) root.style.setProperty("--th-panel-max", config.panelMaxHeight);
  if (config.primaryColor) root.style.setProperty("--th-primary", config.primaryColor);

  root.innerHTML = [
    '<button class="th-chat-launcher" type="button" aria-label="Open Timely Health AI" aria-controls="th-chat-panel" aria-expanded="false" hidden>' + icon("heart") + '</button>',
    '<section id="th-chat-panel" class="th-chat-panel" aria-label="Timely Health AI" hidden>',
      '<header class="th-chat-header">',
        '<div class="th-chat-heading"><span class="th-chat-mark">' + icon("heart") + '</span><div>',
          '<span class="th-chat-brand">Timely Health AI</span>',
          '<span class="th-chat-status" role="status">Checking connection</span>',
        '</div></div>',
        '<div class="th-chat-actions">',
          '<button class="th-chat-control th-chat-new" type="button" aria-label="New conversation">' + icon("plus") + '<span>New chat</span></button>',
          '<button class="th-chat-control th-chat-theme" type="button" aria-label="Dark theme" aria-pressed="false">' + icon("moon") + '</button>',
          '<button class="th-chat-control th-chat-close" type="button" aria-label="Minimize chat">' + icon("close") + '</button>',
        '</div>',
      '</header>',
      '<div class="th-chat-body">',
        '<div class="th-chat-messages" aria-label="Conversation" tabindex="0">',
          '<div class="th-chat-welcome">',
            '<div class="th-chat-avatar">' + icon("heart") + '</div>',
            '<' + (inline ? 'h1' : 'h2') + '>Your Health, Our Priority</' + (inline ? 'h1' : 'h2') + '>',
            '<p class="th-chat-intro"></p>',
            '<p class="th-chat-subtitle">Explore our services, product offerings, memberships, and healthcare information.</p>',
            '<div class="th-chat-grid" role="group" aria-label="Suggested questions"></div>',
          '</div>',
          '<div class="th-chat-transcript" role="log" aria-label="Chat messages" aria-live="polite"></div>',
        '</div>',
        '<button class="th-chat-control th-chat-jump" type="button" hidden>Latest messages</button>',
      '</div>',
      '<footer class="th-chat-footer">',
        '<form aria-label="Send a message">',
          '<div class="th-chat-composer">',
            '<textarea class="th-chat-input" rows="1" placeholder="Ask anything about Timely Health..." aria-label="Ask anything about Timely Health"></textarea>',
            '<span class="th-chat-count" aria-hidden="true"></span>',
            '<button class="th-chat-control th-chat-stop" type="button" hidden>Stop</button>',
            '<button class="th-chat-send" type="submit" aria-label="Send message" disabled>' + icon("send") + '</button>',
          '</div>',
        '</form>',
        '<p class="th-chat-caption"><strong>Powered by Timely Health AI</strong><span>For general information only. Not for medical diagnosis or emergency care.</span></p>',
      '</footer>',
    '</section>',
  ].join("");
  (mount || document.body).append(root);

  const $ = (selector) => root.querySelector(selector);
  const panel = $(".th-chat-panel");
  const launcher = $(".th-chat-launcher");
  const close = $(".th-chat-close");
  const themeButton = $(".th-chat-theme");
  const status = $(".th-chat-status");
  const messages = $(".th-chat-messages");
  const transcript = $(".th-chat-transcript");
  const welcome = $(".th-chat-welcome");
  const input = $(".th-chat-input");
  const counter = $(".th-chat-count");
  const sendButton = $(".th-chat-send");
  const stop = $(".th-chat-stop");
  const jump = $(".th-chat-jump");
  const newChat = $(".th-chat-new");
  input.maxLength = config.maxMessageChars;
  $(".th-chat-intro").textContent = config.welcomeMessage;

  function newSession() {
    return window.crypto?.randomUUID?.() || "th-" + Date.now() + "-" + Math.random().toString(16).slice(2);
  }
  function getStored(storage, key) {
    try { return window[storage].getItem(key); } catch { return null; }
  }
  function storeValue(storage, key, value) {
    try { window[storage].setItem(key, value); } catch { /* Storage can be blocked on embedded sites. */ }
  }
  function setSession(id) {
    if (typeof id !== "string" || !id) return;
    sessionId = id;
    storeValue("sessionStorage", config.storageKey, id);
  }
  let sessionId = getStored("sessionStorage", config.storageKey) || newSession();
  setSession(sessionId);
  let activeRequest = null;
  let stickToBottom = true;
  let healthCheck = null;
  let lastHealthCheck = 0;
  let healthTimer = null;

  function setTheme(theme) {
    const dark = theme === "dark";
    root.dataset.theme = dark ? "dark" : "light";
    themeButton.setAttribute("aria-pressed", String(dark));
    themeButton.innerHTML = icon(dark ? "sun" : "moon");
  }
  setTheme(getStored("localStorage", "th-chat-theme"));
  themeButton.addEventListener("click", () => {
    const theme = root.dataset.theme === "dark" ? "light" : "dark";
    setTheme(theme);
    storeValue("localStorage", "th-chat-theme", theme);
  });

  function setStatus(state, label) {
    status.dataset.state = state;
    status.textContent = label;
  }
  function checkConnection(showPending = true) {
    if (healthCheck) return healthCheck;
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 4500);
    if (showPending) setStatus("checking", "Checking connection");
    healthCheck = fetch(endpoint(config.readyEndpoint), { signal: controller.signal, cache: "no-store" })
      .then(async (response) => {
        const data = await response.json();
        if (response.ok && data.status === "ok") setStatus("online", "Online");
        else setStatus("offline", "Unavailable");
      })
      .catch(() => setStatus("offline", "Offline"))
      .finally(() => {
        clearTimeout(timer);
        lastHealthCheck = Date.now();
        healthCheck = null;
      });
    return healthCheck;
  }

  function resizeViewport() {
    if (window.visualViewport && window.visualViewport.scale === 1) {
      root.style.setProperty("--th-viewport-height", window.visualViewport.height + "px");
    } else {
      root.style.removeProperty("--th-viewport-height");
    }
    scrollToBottom();
  }
  function openChat() {
    panel.hidden = false;
    launcher.hidden = true;
    launcher.setAttribute("aria-expanded", "true");
    checkConnection();
    if (healthTimer === null) {
      healthTimer = window.setInterval(() => {
        if (!document.hidden) checkConnection(false);
      }, 60000);
    }
    window.visualViewport?.addEventListener("resize", resizeViewport);
    resizeViewport();
    if (!inline) close.focus();
  }
  function closeChat() {
    panel.hidden = true;
    launcher.hidden = false;
    launcher.setAttribute("aria-expanded", "false");
    window.visualViewport?.removeEventListener("resize", resizeViewport);
    window.clearInterval(healthTimer);
    healthTimer = null;
    launcher.focus();
  }
  launcher.addEventListener("click", openChat);
  close.addEventListener("click", closeChat);
  root.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !inline && !panel.hidden) closeChat();
  });
  window.addEventListener("online", () => { if (!panel.hidden) checkConnection(); });
  window.addEventListener("offline", () => setStatus("offline", "Offline"));
  window.addEventListener("focus", () => {
    if (!panel.hidden && Date.now() - lastHealthCheck > 15000) checkConnection(false);
  });

  function scrollToBottom(force = false) {
    if (force || stickToBottom) messages.scrollTop = messages.scrollHeight;
  }
  messages.addEventListener("scroll", () => {
    stickToBottom = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 64;
    jump.hidden = stickToBottom || welcome.hidden === false;
  }, { passive: true });
  jump.addEventListener("click", () => {
    stickToBottom = true;
    scrollToBottom(true);
    jump.hidden = true;
    messages.focus({ preventScroll: true });
  });

  function addMessage(text, role) {
    const row = document.createElement("div");
    row.className = "th-chat-row" + (role === "user" ? " th-chat-user" : "");
    if (role === "assistant") {
      const mark = document.createElement("span");
      mark.className = "th-chat-mark";
      mark.innerHTML = icon("heart");
      row.append(mark);
    }
    const wrap = document.createElement("div");
    wrap.className = "th-chat-wrap";
    const bubble = document.createElement("div");
    bubble.className = "th-chat-bubble";
    bubble.textContent = text;
    const time = document.createElement("time");
    time.className = "th-chat-time";
    const now = new Date();
    time.dateTime = now.toISOString();
    time.textContent = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    wrap.append(bubble, time);
    row.append(wrap);
    transcript.append(row);
    while (transcript.children.length > 100) {
      const height = transcript.firstElementChild.getBoundingClientRect().height;
      transcript.firstElementChild.remove();
      if (!stickToBottom) messages.scrollTop -= height + 18;
    }
    scrollToBottom();
    return { row, wrap, bubble };
  }

  function safeLink(raw, label) {
    try {
      const url = new URL(raw);
      if (!["http:", "https:"].includes(url.protocol)) return null;
      const link = document.createElement("a");
      link.href = url.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = label || url.hostname.replace(/^www\./, "") + url.pathname.replace(/\/$/, "");
      return link;
    } catch { return null; }
  }

  function appendInline(parent, text) {
    const pattern = /(\*\*[^*\n]+\*\*|\[[^\]\n]+\]\([^\s)]+\)|https?:\/\/[^\s<]+|[\w.!+-]+@[\w.-]+\.[a-z]{2,}|\+\d[\d ()-]{5,20}\d)/gi;
    for (const part of text.split(pattern)) {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        const strong = document.createElement("strong");
        strong.textContent = part.slice(2, -2);
        parent.append(strong);
        continue;
      }
      const markdown = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      if (markdown) {
        parent.append(safeLink(markdown[2], markdown[1]) || document.createTextNode(part));
      } else if (/^https?:\/\//i.test(part)) {
        const url = part.replace(/[),.;!?]+$/, "");
        parent.append(safeLink(url, url) || document.createTextNode(url), document.createTextNode(part.slice(url.length)));
      } else if (/^[\w.!+-]+@[\w.-]+\.[a-z]{2,}$/i.test(part) || /^\+\d[\d ()-]{5,20}\d$/.test(part)) {
        const link = document.createElement("a");
        const number = part.replace(/\D/g, "");
        link.href = part.includes("@") ? "mailto:" + part : "tel:+" + number;
        link.textContent = part;
        parent.append(link);
      } else {
        parent.append(document.createTextNode(part));
      }
    }
  }

  function renderRich(element, text) {
    const fragment = document.createDocumentFragment();
    let list = null;
    for (const line of String(text).split(/\r?\n/)) {
      const value = line.trim();
      const item = value.match(/^([-*•]|\d+[.)])\s+(.+)$/);
      if (item) {
        const tag = /^\d/.test(item[1]) ? "ol" : "ul";
        if (!list || list.localName !== tag) {
          list = document.createElement(tag);
          if (tag === "ol") list.start = parseInt(item[1], 10);
          fragment.append(list);
        }
        const li = document.createElement("li");
        appendInline(li, item[2]);
        list.append(li);
        continue;
      }
      list = null;
      if (!value) continue;
      const heading = value.match(/^#{1,6}\s+(.+)$|^\*\*(.+)\*\*:?$/);
      const node = document.createElement(heading ? "h3" : "p");
      if (heading) node.className = "th-chat-answer-heading";
      appendInline(node, heading ? heading[1] || heading[2] : value);
      fragment.append(node);
    }
    element.replaceChildren(fragment);
  }

  function addSources(sources, wrap) {
    if (!Array.isArray(sources)) return;
    const seen = new Set();
    const list = document.createElement("ul");
    list.className = "th-chat-source-list";
    sources.forEach((source) => {
      const link = safeLink(String(source));
      if (!link) return;
      const url = new URL(link.href);
      const key = url.origin + url.pathname.replace(/\/$/, "") + url.search;
      if (seen.has(key)) return;
      seen.add(key);
      const item = document.createElement("li");
      item.append(link);
      list.append(item);
    });
    if (!seen.size) return;
    const container = document.createElement("div");
    container.className = "th-chat-sources";
    const label = document.createElement("strong");
    label.textContent = "Sources";
    container.append(label, list);
    wrap.append(container);
    scrollToBottom();
  }

  const cards = actions.map(([glyph, title, subtitle, question]) => {
    const button = document.createElement("button");
    button.className = "th-chat-card";
    button.type = "button";
    button.innerHTML = '<span class="th-chat-glyph">' + icon(glyph) + '</span><span><strong></strong><small></small></span>';
    button.querySelector("strong").textContent = title;
    button.querySelector("small").textContent = subtitle;
    button.addEventListener("click", () => sendMessage(question));
    $(".th-chat-grid").append(button);
    return button;
  });

  function updateComposer() {
    const busy = Boolean(activeRequest);
    const used = input.value.length;
    sendButton.disabled = busy || !input.value.trim();
    newChat.disabled = busy;
    stop.hidden = !busy;
    cards.forEach((card) => { card.disabled = busy; });
    counter.classList.toggle("th-chat-count-on", used >= Math.max(1, config.maxMessageChars - 80));
    counter.textContent = used + "/" + config.maxMessageChars;
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, config.inputMaxHeightMultiline) + "px";
  }

  async function readSse(response, onEvent) {
    if (!response.body) throw new Error("The server returned an empty response.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    function dispatch(frame) {
      const data = frame.split(/\r?\n/)
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).replace(/^ /, ""))
        .join("\n");
      return data ? onEvent(JSON.parse(data)) : false;
    }
    try {
      while (true) {
        const { value, done } = await reader.read();
        buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop();
        for (const frame of frames) {
          if (dispatch(frame)) return;
        }
        if (done) {
          if (buffer.trim() && dispatch(buffer)) return;
          throw new Error("The chatbot response ended early. Please retry.");
        }
      }
    } finally {
      try { await reader.cancel(); } catch { /* A network failure may already have closed the stream. */ }
      reader.releaseLock();
    }
  }

  function showError(message, question, retryDelay = 0) {
    const row = document.createElement("div");
    row.className = "th-chat-row";
    const box = document.createElement("div");
    box.className = "th-chat-error";
    box.setAttribute("role", "status");
    box.textContent = message;
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "th-chat-retry";
    retry.textContent = "Retry";
    if (retryDelay > 0) {
      retry.disabled = true;
      setTimeout(() => { retry.disabled = false; }, retryDelay);
    }
    retry.addEventListener("click", () => sendMessage(question, row));
    box.append(retry);
    row.append(box);
    transcript.append(row);
    scrollToBottom();
    return retry;
  }

  async function sendMessage(prefill, retryRow) {
    const question = String(prefill ?? input.value).trim();
    if (!question || activeRequest) return;
    if (question.length > config.maxMessageChars) return;

    if (!welcome.hidden || !retryRow) stickToBottom = true;
    welcome.hidden = true;
    if (retryRow) retryRow.remove();
    else addMessage(question, "user");
    if (!retryRow && prefill == null) input.value = "";

    const controller = new AbortController();
    const request = { controller, stopped: false, timedOut: false };
    activeRequest = request;
    const timer = setTimeout(() => { request.timedOut = true; controller.abort(); }, config.requestTimeoutMs);
    updateComposer();

    const { row, wrap, bubble } = addMessage("", "assistant");
    const indicator = document.createElement("span");
    indicator.className = "th-chat-thinking";
    indicator.textContent = "Question received\u2026";
    bubble.append(indicator);
    let assembled = "";
    let painted = "";
    let paintFrame = null;
    const paintAnswer = () => {
      paintFrame = null;
      if (painted === assembled) return;
      painted = assembled;
      renderRich(bubble, assembled);
      scrollToBottom();
    };
    const cancelPaint = () => {
      if (paintFrame !== null) cancelAnimationFrame(paintFrame);
      paintFrame = null;
    };
    let retryButton;
    let retryDelay = 0;
    function complete(event) {
      if (typeof event.answer !== "string") throw new Error("The server returned an invalid answer.");
      setSession(event.session_id);
      setStatus("online", "Online");
      cancelPaint();
      if (painted !== event.answer || indicator.isConnected) renderRich(bubble, event.answer);
      addSources(event.sources, wrap);
      scrollToBottom();
    }
    try {
      const response = await fetch(endpoint(config.chatEndpoint), {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream; progress=1, application/json" },
        body: JSON.stringify({ session_id: sessionId, message: question }),
        signal: controller.signal,
      });
      if (!response.ok) {
        const retryAfter = response.headers.get("Retry-After");
        if ((response.status === 503 || response.status === 429) && retryAfter !== null) {
          const seconds = /^\d+$/.test(retryAfter) ? Number(retryAfter) : (Date.parse(retryAfter) - Date.now()) / 1000;
          if (Number.isFinite(seconds) && seconds > 0) retryDelay = Math.min(seconds * 1000, 2147483647);
          throw new Error("The chatbot is busy. Please try again shortly.");
        }
        let detail = response.status >= 500 ? "The chatbot is unavailable. Please try again." : "The chatbot could not process your request.";
        try {
          const json = await response.json();
          if (typeof json.detail === "string") detail = json.detail;
        } catch { /* Keep the HTTP fallback. */ }
        if (response.status >= 500) setStatus("offline", "Unavailable");
        throw new Error(detail);
      }
      if (response.headers.get("content-type")?.includes("application/json")) {
        complete(await response.json());
      } else {
        await readSse(response, (event) => {
          setSession(event.session_id);
          if (event.type === "error") {
            checkConnection(false);
            throw new Error(event.message || "The chatbot could not process your request.");
          }
          if (event.type === "done") {
            complete(event);
            return true;
          }
          if (event.type === "progress" && indicator.isConnected) {
            const stages = {
              understand: "Understanding your question\u2026",
              retrieve: "Finding relevant website information\u2026",
              check_sources: "Checking sources and evidence\u2026",
              generate: "Preparing your answer\u2026",
              verify_answer: "Verifying the answer against sources\u2026",
            };
            if (Object.hasOwn(stages, event.stage)) indicator.textContent = stages[event.stage];
          }
          if (event.type === "token" || event.type === "replace") {
            const piece = typeof event.text === "string" ? event.text : "";
            assembled = event.type === "replace" ? piece : assembled + piece;
            if (paintFrame === null) paintFrame = requestAnimationFrame(paintAnswer);
          }
          return false;
        });
      }
    } catch (error) {
      row.remove();
      const offline = error instanceof TypeError && !controller.signal.aborted;
      if (offline) setStatus("offline", "Offline");
      const detail = request.stopped ? "Response stopped." : request.timedOut
        ? "The request timed out. Please try again." : offline
        ? "Could not reach the chatbot. Check your connection and retry."
        : error.message || "Something went wrong. Please try again.";
      retryButton = showError(detail, question, retryDelay);
    } finally {
      cancelPaint();
      clearTimeout(timer);
      const usedStop = document.activeElement === stop;
      activeRequest = null;
      updateComposer();
      if (usedStop && retryButton) retryButton.focus();
    }
  }

  stop.addEventListener("click", () => {
    if (!activeRequest) return;
    activeRequest.stopped = true;
    activeRequest.controller.abort();
  });
  input.addEventListener("input", updateComposer);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      sendMessage();
    }
  });
  $(".th-chat-footer form").addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage();
  });
  newChat.addEventListener("click", async () => {
    if (activeRequest) return;
    const oldSession = sessionId;
    setSession(newSession());
    transcript.replaceChildren();
    welcome.hidden = false;
    input.value = "";
    stickToBottom = true;
    jump.hidden = true;
    messages.scrollTop = 0;
    updateComposer();

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    try {
      await fetch(endpoint(config.resetEndpoint), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: oldSession }),
        signal: controller.signal,
      });
    } catch { /* The local conversation already has a fresh session. */ }
    finally { clearTimeout(timer); }
  });

  updateComposer();
  if (inline) {
    close.hidden = true;
    openChat();
  } else {
    panel.setAttribute("role", "dialog");
    launcher.hidden = false;
    if (script?.hasAttribute("data-open")) openChat();
  }
})();
