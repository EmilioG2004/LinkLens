// Synthetic layouts only. OpenAI Codex assisted with this M0 browser probe.
(provider) => {
  const selectors = {
    gmail: 'main article[data-message-id][aria-expanded="true"] .a3s',
    outlook: '[data-reading-pane][aria-expanded="true"] [role="document"]',
  };
  const wrappers = new Map([
    ["https://redirect.example.org/url", "q"],
    ["https://safelinks.example.org/", "url"],
  ]);
  const wrapperHosts = new Set([...wrappers.keys()].map(key => new URL(key).hostname));
  const secretKey = /^(?:token|access_token|code|sig|signature|key|share_key|auth)$/i;
  const secretPath = /(?:^|\/)(?:reset|reset-password|signin|magic-link|share)(?:\/|$)/i;

  function inspect(raw) {
    let candidate = raw;
    for (let depth = 0; depth <= 2; depth++) {
      if (!/^https?:\/\//i.test(candidate)) return {status: depth ? "unknown" : "unsupported"};
      if (/\s/.test(candidate) || candidate.length > 2048) return {status: "unknown"};
      const url = URL.parse(candidate);
      if (!url) return {status: "unknown"};
      const fragment = new URLSearchParams(url.hash.slice(1));
      if (url.username || url.password || secretPath.test(url.pathname) ||
          [...url.searchParams.keys(), ...fragment.keys()].some(key => secretKey.test(key))) {
        return {status: "sensitive"};
      }
      if (url.hostname === "short.example.org") return {status: "unknown"};
      if (!wrapperHosts.has(url.hostname)) return {status: "eligible", target: url.href};
      const key = wrappers.get(url.origin + url.pathname);
      if (!key || url.searchParams.getAll(key).length !== 1) return {status: "unknown"};
      candidate = url.searchParams.get(key);
    }
    return {status: "unknown"};
  }

  const rows = [];
  for (const body of document.querySelectorAll(selectors[provider])) {
    for (const a of body.querySelectorAll("a[href]")) {
      if (!a.checkVisibility({visibilityProperty: true, opacityProperty: true})) continue;
      const raw = a.getAttribute("href");
      const result = inspect(raw);
      if (result.status !== "eligible") {
        rows.push({status: result.status});
        continue;
      }
      const label = a.innerText.trim();
      const displayHost = /^(?:[a-z0-9-]+\.)+[a-z]{2,}$/i.test(label) ? label.toLowerCase() : null;
      rows.push({...result, raw, serialized: a.href, label,
        mismatch: displayHost !== null && displayHost !== new URL(result.target).hostname});
    }
  }
  return rows;
}
