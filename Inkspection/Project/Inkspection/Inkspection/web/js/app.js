// Hash router and shell.
import { api } from "./api.js";
import { renderAnalyse } from "./pages/analyse.js";
import { renderCase } from "./pages/case.js";
import { renderReview } from "./pages/review.js";
import { renderCompare } from "./pages/compare.js";
import { renderMethod } from "./pages/method.js";

const app = document.getElementById("app");
let cleanup = null;

const routes = [
  [/^#?\/?$/, "analyse", () => renderAnalyse(app)],
  [/^#\/case\/([\w-]+)$/, "analyse", (m) => renderCase(app, m[1])],
  [/^#\/review$/, "review", () => renderReview(app)],
  [/^#\/compare(?:\/([\w.-]+))?$/, "compare", (m) => renderCompare(app, m[1])],
  [/^#\/method$/, "method", () => renderMethod(app)],
];

async function route() {
  if (typeof cleanup === "function") cleanup();
  cleanup = null;
  const hash = location.hash || "#/";
  for (const [re, nav, fn] of routes) {
    const m = hash.match(re);
    if (m) {
      document.querySelectorAll(".nav a").forEach((a) => (a.dataset.route === nav ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
      app.className = "";
      app.replaceChildren();
      cleanup = await fn(m);
      app.focus({ preventScroll: true });
      return;
    }
  }
  location.hash = "#/";
}

async function modelPill() {
  const pill = document.getElementById("model-pill");
  const text = pill.querySelector("span:last-child");
  try {
    const s = await api.system();
    if (!s.model) {
      pill.className = "model-pill warn";
      text.textContent = "No trained model: scores are uncalibrated";
    } else if (s.model.synthetic) {
      pill.className = "model-pill warn";
      text.textContent = "Model trained on synthetic receipts";
    } else {
      pill.className = "model-pill ok";
      text.textContent = `Model: ${s.model.dataset}`;
    }
    pill.title = s.model ? s.model.name : "Run the benchmark to train a calibrated model";
  } catch (e) {
    pill.className = "model-pill warn";
    text.textContent = "Server not reachable";
  }
}

document.getElementById("theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("ink-theme", next); } catch (e) {}
  window.dispatchEvent(new Event("themechange"));
});

window.addEventListener("hashchange", route);
modelPill();
route();
