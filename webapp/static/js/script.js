/* Employee Burnout Prediction System — Client Helpers */

document.addEventListener("DOMContentLoaded", () => {
  // Initialize Lucide icons when CDN script is available
  if (window.lucide && typeof window.lucide.createIcons === "function") {
    window.lucide.createIcons();
  }

  // Mobile sidebar drawer toggle
  const sidebar = document.getElementById("appSidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const toggleBtn = document.getElementById("sidebarToggle");

  const closeSidebar = () => {
    if (sidebar) sidebar.classList.remove("open");
    if (backdrop) backdrop.classList.remove("show");
  };

  if (toggleBtn && sidebar && backdrop) {
    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("show");
    });
    backdrop.addEventListener("click", closeSidebar);
  }

  // Optional live value readout for prediction range helper inputs
  const syncOutputs = [
    { inputId: "resource_allocation", outputId: "resourceAllocationBadge" },
    { inputId: "mental_fatigue_score", outputId: "mentalFatigueBadge" },
  ];

  syncOutputs.forEach(({ inputId, outputId }) => {
    const inputEl = document.getElementById(inputId);
    const badgeEl = document.getElementById(outputId);
    if (!inputEl || !badgeEl) return;

    const update = () => {
      const val = inputEl.value.trim();
      badgeEl.textContent = val === "" ? "—" : val;
    };
    inputEl.addEventListener("input", update);
    update();
  });

  // Confirm destructive clear-history form
  document.querySelectorAll("form[data-confirm]").forEach((form) => {
    form.addEventListener("submit", (event) => {
      const msg = form.getAttribute("data-confirm") || "Are you sure?";
      if (!window.confirm(msg)) {
        event.preventDefault();
      }
    });
  });
});
