(() => {
  const storageKey = "posts-view";
  const container = document.getElementById("posts-list");
  const buttons = document.querySelectorAll("[data-view-option]");
  if (!container || !buttons.length) return;

  const applyView = (view) => {
    const resolved = view === "list" ? "list" : "grid";
    container.dataset.postsView = resolved;
    container.classList.toggle("post-grid--list", resolved === "list");
    buttons.forEach((button) => {
      const active = button.dataset.viewOption === resolved;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    });
  };

  let savedView = null;
  try {
    savedView = localStorage.getItem(storageKey);
  } catch {
    savedView = null;
  }
  applyView(savedView);

  buttons.forEach((button) => {
    button.addEventListener("click", () => {
      const nextView = button.dataset.viewOption;
      applyView(nextView);
      try {
        localStorage.setItem(storageKey, nextView);
      } catch {
        // Ignore storage failures in restricted browsing modes.
      }
    });
  });
})();
