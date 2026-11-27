/* Shared UI behaviour: sidebar, confirmation dialogs, loading overlay, page transitions. */
(function () {
  const csrf = document.querySelector('meta[name="csrf-token"]');
  window.CSRF_TOKEN = csrf ? csrf.content : "";

  // ---- mobile sidebar (button + backdrop) ----
  const sidebar = document.getElementById("appSidebar");
  document.querySelectorAll("[data-toggle-sidebar]").forEach((b) =>
    b.addEventListener("click", () => sidebar && sidebar.classList.toggle("show")));

  // ---- page transitions ----
  // Fade the content out before following an internal link; the next page's
  // content rises in through the .page-enter / .stagger CSS animations.
  {
    document.addEventListener("click", (e) => {
      const a = e.target.closest("a[href]");
      if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      const href = a.getAttribute("href");
      if (!href || href.startsWith("#") || a.target === "_blank" || a.hasAttribute("download") ||
          a.dataset.bsToggle || a.closest("[data-lang-menu]")) return;
      const url = new URL(a.href, location.href);
      if (url.origin !== location.origin || (url.pathname === location.pathname && url.search === location.search)) return;
      e.preventDefault();
      document.body.classList.add("page-leaving");
      setTimeout(() => { location.href = url.href; }, 150);
    });
  }
  window.addEventListener("pageshow", () => document.body.classList.remove("page-leaving"));

  // ---- confirmation dialogs (data-confirm="message") ----
  const modalEl = document.getElementById("confirmModal");
  let pendingForm = null;
  if (modalEl) {
    const modal = new bootstrap.Modal(modalEl);
    document.addEventListener("submit", (e) => {
      const form = e.target;
      const submitter = e.submitter;
      const msg = (submitter && submitter.dataset.confirm) || form.dataset.confirm;
      if (!msg || form.dataset.confirmed === "1") return;
      e.preventDefault();
      pendingForm = { form, submitter };
      modalEl.querySelector(".confirm-text").textContent = msg;
      modal.show();
    }, true);
    modalEl.querySelector(".confirm-yes").addEventListener("click", () => {
      if (!pendingForm) return;
      const { form, submitter } = pendingForm;
      form.dataset.confirmed = "1";
      if (submitter && submitter.name) {
        const h = document.createElement("input");
        h.type = "hidden"; h.name = submitter.name; h.value = submitter.value;
        form.appendChild(h);
      }
      modal.hide();
      if (form.reportValidity()) { showLoading(form.dataset.loading); form.submit(); }
      else { form.dataset.confirmed = ""; }
    });
  }

  // ---- loading overlay for long-running forms (data-loading="text") ----
  window.showLoading = function (text) {
    const o = document.getElementById("loadingOverlay");
    if (!o) return;
    if (text) o.querySelector(".loading-text").textContent = text;
    o.classList.add("show");
  };
  document.querySelectorAll("form[data-loading]").forEach((f) =>
    f.addEventListener("submit", (e) => {
      if (!f.dataset.confirm && f.checkValidity() && !e.defaultPrevented) showLoading(f.dataset.loading);
    }));
  window.addEventListener("pageshow", () => {
    const o = document.getElementById("loadingOverlay");
    if (o) o.classList.remove("show");
  });

  // ---- bootstrap tooltips ----
  document.querySelectorAll('[data-bs-toggle="tooltip"]').forEach((el) => new bootstrap.Tooltip(el));
})();
