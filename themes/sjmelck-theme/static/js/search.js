document.addEventListener("DOMContentLoaded", async () => {
  const page = document.querySelector(".search-page");
  const input = document.getElementById("search-query");
  const status = document.getElementById("search-status");
  const results = document.getElementById("search-results");
  if (!page || !input || !status || !results) return;

  const escapeHTML = (value) => {
    const element = document.createElement("div");
    element.textContent = value ?? "";
    return element.innerHTML;
  };

  const render = (items, query) => {
    results.replaceChildren();
    if (!query) {
      status.textContent = "Enter a term to search the blog.";
      return;
    }
    if (!items.length) {
      status.textContent = `No articles found for “${query}”.`;
      return;
    }

    status.textContent = `${items.length} ${items.length === 1 ? "article" : "articles"} found for “${query}”.`;
    results.innerHTML = items.map((item) => {
      const tags = (item.tags || []).map((tag) => `<span class="tag-chip">${escapeHTML(tag)}</span>`).join("");
      const isCrosspost = Boolean(item.crosspost);
      const source = item.crosspostSource ? ` · ${escapeHTML(item.crosspostSource)}` : "";
      const badge = isCrosspost
        ? `<div class="crosspost-badge"><i class="bi bi-globe2" aria-hidden="true"></i><span>Cross-post${source}</span></div>`
        : "";
      const linkAttrs = isCrosspost ? ' target="_blank" rel="noopener noreferrer"' : "";
      const externalIcon = isCrosspost
        ? `<i class="bi bi-arrow-up-right post-card__external-icon" aria-hidden="true"></i><span class="visually-hidden"> (opens on ${escapeHTML(item.crosspostSource || "external site")})</span>`
        : "";
      const readingTime = item.readingTime
        ? `<span aria-hidden="true"> · </span><span>${item.readingTime} min read</span>`
        : "";
      const ai = item.aiUsage;
      const aiBadge = ai
        ? `<div class="ai-badge-row"><button type="button" class="ai-badge ai-badge--${escapeHTML(ai.proseTone)}" data-bs-toggle="popover" data-bs-trigger="hover focus" data-bs-placement="top" data-bs-custom-class="ai-popover" data-bs-title="AI usage disclosure" data-bs-content="${escapeHTML(ai.popoverText)}" aria-label="AI usage disclosure: ${escapeHTML(ai.summaryText)}"><i class="bi ${escapeHTML(ai.proseIcon)}" aria-hidden="true"></i><span class="ai-badge__label">${escapeHTML(ai.proseLabel)}</span><span class="ai-pips" aria-hidden="true">${(ai.pips || []).map((tone) => `<span class="ai-pip ai-pip--${escapeHTML(tone)}"></span>`).join("")}</span></button></div>`
        : "";
      return `<article class="post-card${isCrosspost ? " post-card--crosspost" : ""}"><div class="post-card__body">
        ${badge}
        <h2 class="post-card__title"><a href="${escapeHTML(item.permalink)}"${linkAttrs}>${escapeHTML(item.title)}${externalIcon}</a></h2>
        <p class="post-card__description">${escapeHTML(item.description)}</p>
        <div class="post-meta"><span>${escapeHTML(item.author)}</span><span aria-hidden="true"> · </span><time datetime="${escapeHTML(item.date)}">${escapeHTML(item.date)}</time>${readingTime}</div>
        ${aiBadge}
        ${tags ? `<div class="tag-list" aria-label="Tags">${tags}</div>` : ""}
      </div></article>`;
    }).join("");
    if (window.bootstrap && window.bootstrap.Popover) {
      results.querySelectorAll('[data-bs-toggle="popover"]').forEach((el) => new window.bootstrap.Popover(el));
    }
  };

  try {
    const response = await fetch(page.dataset.indexUrl);
    if (!response.ok) throw new Error(`Search index returned ${response.status}`);
    const documents = await response.json();
    const fuse = new Fuse(documents, {
      keys: [
        { name: "title", weight: 0.4 },
        { name: "tags", weight: 0.22 },
        { name: "description", weight: 0.18 },
        { name: "author", weight: 0.1 },
        { name: "content", weight: 0.1 }
      ],
      threshold: 0.35,
      ignoreLocation: true
    });

    const search = () => {
      const query = input.value.trim();
      const items = query ? fuse.search(query, { limit: 24 }).map(({ item }) => item) : [];
      render(items, query);
      const url = new URL(window.location.href);
      query ? url.searchParams.set("q", query) : url.searchParams.delete("q");
      window.history.replaceState({}, "", url);
    };

    input.value = new URLSearchParams(window.location.search).get("q") || "";
    input.addEventListener("input", search);
    search();
  } catch (error) {
    status.textContent = "Search is temporarily unavailable.";
    console.error(error);
  }
});
