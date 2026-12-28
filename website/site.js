(() => {
  const nav = document.querySelector(".site-nav");
  const toggle = document.querySelector(".menu-toggle");
  const product = document.querySelector(".nav-product");
  const path = location.pathname.split("/").pop() || "index.html";

  nav?.querySelectorAll("a").forEach((link) => {
    const href = link.getAttribute("href");
    if (href === "./" + path) {
      link.setAttribute("aria-current", "page");
      if (link.closest(".nav-product")) product?.querySelector("summary")?.setAttribute("aria-current", "page");
    }
  });

  const closeMenu = () => {
    nav?.classList.remove("is-open");
    toggle?.setAttribute("aria-expanded", "false");
    if (product) product.open = false;
  };

  toggle?.addEventListener("click", () => {
    const open = nav?.classList.toggle("is-open") ?? false;
    toggle.setAttribute("aria-expanded", String(open));
  });
  nav?.querySelectorAll("a").forEach((link) => link.addEventListener("click", closeMenu));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeMenu();
  });
  document.addEventListener("click", (event) => {
    if (product?.open && !product.contains(event.target)) product.open = false;
    if (nav?.classList.contains("is-open") && !nav.contains(event.target) && !toggle?.contains(event.target)) closeMenu();
  });

  const tabs = [...document.querySelectorAll("[role=tab][data-tab]")];
  const panels = [...document.querySelectorAll("[data-tab-panel]")];
  const activateTab = (tab, moveFocus = false) => {
    tabs.forEach((item) => {
      const selected = item === tab;
      item.setAttribute("aria-selected", String(selected));
      item.tabIndex = selected ? 0 : -1;
    });
    panels.forEach((panel) => { panel.hidden = panel.dataset.tabPanel !== tab.dataset.tab; });
    if (moveFocus) tab.focus();
  };
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
        : (index + (event.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
      activateTab(tabs[next], true);
    });
  });

  document.querySelectorAll("[data-copy-target]").forEach((button) => {
    const initial = button.textContent;
    button.addEventListener("click", async () => {
      const source = document.getElementById(button.dataset.copyTarget);
      if (!source) return;
      try {
        await navigator.clipboard.writeText(source.textContent.trim());
        button.textContent = "Copied";
        window.setTimeout(() => { button.textContent = initial; }, 1500);
      } catch {
        button.textContent = "Copy unavailable";
        window.setTimeout(() => { button.textContent = initial; }, 1800);
      }
    });
  });
})();
