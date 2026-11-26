/* Shared UI behaviour: sidebar toggle, confirmation dialogs, loading overlay. */
(function () {
  const csrf = document.querySelector('meta[name="csrf-token"]');
  window.CSRF_TOKEN = csrf ? csrf.content : "";

  // mobile sidebar
  document.querySelectorAll("[data-toggle-sidebar]").forEach((b) =>
    b.addEventListener("click", () => document.querySelector(".app-sidebar").classList.toggle("show")));

  // confirmation dialogs (data-confirm="message") using a Bootstrap modal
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

  // loading overlay for long-running forms (data-loading="text")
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

  // bootstrap tooltips
  document.querySelectorAll('[data-bs-toggle="tooltip"]').forEach((el) => new bootstrap.Tooltip(el));
})();
