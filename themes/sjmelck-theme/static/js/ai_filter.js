document.addEventListener("DOMContentLoaded", () => {
  const bar = document.querySelector(".ai-filter-bar");
  const grid = document.querySelector("[data-ai-grid]");
  if (!bar || !grid) return;

  const buttons = Array.from(bar.querySelectorAll("[data-ai-filter]"));
  const cards = Array.from(grid.querySelectorAll(".post-card[data-ai-prose]"));
  const status = bar.querySelector(".ai-filter-bar__status");
  const validFilters = new Set(buttons.map((button) => button.dataset.aiFilter));

  const applyFilter = (filter, updateUrl) => {
    const active = validFilters.has(filter) ? filter : "all";
    let visible = 0;

    cards.forEach((card) => {
      const show = active === "all" || card.dataset.aiProse === active;
      card.hidden = !show;
      if (show) visible += 1;
    });

    buttons.forEach((button) => {
      const isSelected = button.dataset.aiFilter === active;
      button.classList.toggle("is-active", isSelected);
      button.setAttribute("aria-pressed", String(isSelected));
    });

    if (status) {
      status.textContent = `Showing ${visible} of ${cards.length} ${cards.length === 1 ? "post" : "posts"}`;
    }

    if (updateUrl) {
      const url = new URL(window.location.href);
      if (active === "all") {
        url.searchParams.delete("authorship");
      } else {
        url.searchParams.set("authorship", active);
      }
      window.history.replaceState({}, "", url);
    }
  };

  buttons.forEach((button) => {
    button.addEventListener("click", () => applyFilter(button.dataset.aiFilter, true));
  });

  const initial = new URLSearchParams(window.location.search).get("authorship");
  if (initial && validFilters.has(initial)) {
    applyFilter(initial, false);
  }
});
