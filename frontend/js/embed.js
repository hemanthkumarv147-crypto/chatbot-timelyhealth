/*
 * Compatibility entry point for websites that already embed /static/js/embed.js.
 * The current popup uses the same script as /static/chat-widget.js.
 */
(function (window, document) {
  "use strict";

  const embed = document.currentScript;
  if (!embed || !embed.src || window.__TH_CHAT_WIDGET_LOADED__) return;

  const widgetUrl = new URL("../chat-widget.js", embed.src);
  const apiBase = String(embed.dataset.apiBase || "").trim();
  window.TH_CHAT_OVERRIDES = {
    ...(apiBase ? { apiBaseUrl: apiBase } : {}),
    ...(window.TH_CHAT_OVERRIDES || {}),
  };

  if (Array.from(document.scripts).some((script) => script.src === widgetUrl.href)) return;

  const script = document.createElement("script");
  script.src = widgetUrl.href;
  script.async = false;
  script.dataset.thWidgetEntry = "true";
  if (apiBase) script.dataset.apiBase = apiBase;
  if (embed.dataset.mount) script.dataset.mount = embed.dataset.mount;
  script.onerror = () => console.error("Could not load Timely Health AI widget.");
  (document.head || document.body).append(script);
})(window, document);
