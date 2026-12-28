(() => {
  const toggle = document.querySelector(".pro-menu");
  const nav = document.querySelector(".pro-nav");
  const productLabels = new Set(["Platform", "Control Center", "Engine", "Integrations", "Workflows", "CLI"]);

  if (nav) {
    const productLinks = [...nav.children].filter((node) => node.matches("a") && productLabels.has(node.textContent.trim()));
    if (productLinks.length) {
      const group = document.createElement("details");
      group.className = "pro-nav-group";
      const summary = document.createElement("summary");
      summary.textContent = "Product";
      const panel = document.createElement("div");
      panel.className = "product-links";
      productLinks.forEach((link) => panel.append(link));
      group.append(summary, panel);
      nav.prepend(group);

      if (![...nav.querySelectorAll("a")].some((link) => link.href.includes("github.com/Irven-Systems/Kriya-AI"))) {
        const github = document.createElement("a");
        github.href = "https://github.com/Irven-Systems/Kriya-AI";
        github.textContent = "GitHub ↗";
        github.target = "_blank";
        github.rel = "noopener";
        nav.append(github);
      }
    }
  }

  const path = location.pathname.split("/").pop() || "index.html";
  document.querySelectorAll(".pro-nav a").forEach((link) => {
    if (link.getAttribute("href") === "./" + path) {
      link.setAttribute("aria-current", "page");
      const group = link.closest(".pro-nav-group");
      if (group) {
        group.querySelector("summary").setAttribute("aria-current", "page");
      }
    }
  });

  const closeMenu = () => {
    if (!toggle || !nav) return;
    nav.classList.remove("is-open");
    toggle.setAttribute("aria-expanded", "false");
    const group = nav.querySelector(".pro-nav-group");
    if (group) group.open = false;
  };

  if (toggle && nav) {
    toggle.addEventListener("click", () => {
      const open = nav.classList.toggle("is-open");
      toggle.setAttribute("aria-expanded", String(open));
    });
    nav.querySelectorAll("a").forEach((link) => link.addEventListener("click", closeMenu));
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        closeMenu();
        const group = nav.querySelector(".pro-nav-group");
        if (group) group.open = false;
      }
    });
    document.addEventListener("click", (event) => {
      const group = nav.querySelector(".pro-nav-group");
      if (group?.open && !group.contains(event.target)) group.open = false;
      if (nav.classList.contains("is-open") && !nav.contains(event.target) && !toggle.contains(event.target)) closeMenu();
    });
  }

  const copyText = async (button, text) => {
    const initial = button.textContent;
    try {
      await navigator.clipboard.writeText(text.trim());
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copy unavailable";
    }
    window.setTimeout(() => { button.textContent = initial; }, 1600);
  };

  document.querySelectorAll("[data-copy-target]").forEach((button) => {
    button.addEventListener("click", () => {
      const node = document.getElementById(button.dataset.copyTarget);
      if (node) copyText(button, node.textContent);
    });
  });

  document.querySelectorAll(".kriya-site pre code").forEach((code) => {
    if (code.closest(".install")) return;
    const block = code.closest("pre");
    if (!block || block.querySelector(".copy-code")) return;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy-code";
    button.textContent = "Copy";
    button.setAttribute("aria-label", "Copy code block");
    button.addEventListener("click", () => copyText(button, code.textContent));
    block.classList.add("has-copy");
    block.append(button);
  });
})();
