// Hand-drawn SVG charts (no chart library, so the app needs nothing from npm).
import { svg, h } from "./ui.js";

// Ours is always the UV colour; baselines use quiet, distinguishable tones plus dash patterns,
// so the chart never relies on colour alone.
export const SERIES_STYLE = {
  inkspection: { color: "var(--uv)", dash: "", width: 3 },
  naive_fusion: { color: "#7d8796", dash: "6 4", width: 2 },
  vision_only: { color: "#3f8f86", dash: "", width: 2 },
  rules_only: { color: "#b07a2a", dash: "2 3", width: 2 },
  ela_threshold: { color: "#a0a7b2", dash: "10 4 2 4", width: 2 },
};

export function prChart(systems) {
  const W = 520, H = 340, m = { l: 48, r: 16, t: 14, b: 40 };
  const x = (v) => m.l + v * (W - m.l - m.r);
  const y = (v) => H - m.b - v * (H - m.t - m.b);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Precision-recall curves for each system" });
  const grid = svg("g", { class: "grid" });
  for (let i = 0; i <= 5; i++) {
    const v = i / 5;
    grid.append(svg("line", { x1: x(0), x2: x(1), y1: y(v), y2: y(v) }), svg("line", { x1: x(v), x2: x(v), y1: y(0), y2: y(1) }));
    root.append(svg("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(1)), svg("text", { x: x(v), y: H - m.b + 16, "text-anchor": "middle" }, v.toFixed(1)));
  }
  root.prepend(grid);
  root.append(svg("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, "Recall"),
    svg("text", { x: 12, y: (m.t + H - m.b) / 2, transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})`, "text-anchor": "middle" }, "Precision"));
  const order = [...systems].sort((a) => (a.key === "inkspection" ? 1 : -1));   // ours drawn last, on top
  for (const s of order) {
    if (!s.pr_curve?.length) continue;
    const st = SERIES_STYLE[s.key] || { color: "#999", dash: "", width: 1.5 };
    const pts = [...s.pr_curve].sort((a, b) => a[0] - b[0]);
    const d = pts.map(([r, p], i) => `${i ? "L" : "M"}${x(r).toFixed(1)},${y(p).toFixed(1)}`).join("");
    root.append(svg("path", { d, fill: "none", stroke: st.color, "stroke-width": st.width, "stroke-dasharray": st.dash, "stroke-linejoin": "round" }));
  }
  return root;
}

export function legend(systems) {
  return h("div", { class: "legend" }, systems.map((s) => {
    const st = SERIES_STYLE[s.key] || { color: "#999" };
    return h("span", {}, h("i", { style: `background:${st.color}${st.dash ? ";opacity:.85" : ""}` }), s.label);
  }));
}

export function hbar(rows, { max = 1, format = (v) => `${Math.round(v * 100)}%`, label = "" } = {}) {
  const W = 520, rowH = 34, m = { l: 170, r: 56 };
  const H = rows.length * rowH + 8;
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label });
  rows.forEach((r, i) => {
    const yy = 4 + i * rowH;
    const w = Math.max(1, ((r.value ?? 0) / max) * (W - m.l - m.r));
    const ours = r.key === "inkspection";
    root.append(
      svg("text", { x: m.l - 10, y: yy + 20, "text-anchor": "end", style: ours ? "font-weight:600;fill:var(--ink)" : "" }, r.label),
      svg("rect", { x: m.l, y: yy + 7, width: W - m.l - m.r, height: 18, rx: 3, fill: "var(--bg)" }),
      svg("rect", { x: m.l, y: yy + 7, width: w, height: 18, rx: 3, fill: ours ? "var(--uv)" : "var(--rule-strong)" }),
      r.ci && r.ci[0] != null ? svg("line", { x1: m.l + (r.ci[0] / max) * (W - m.l - m.r), x2: m.l + (r.ci[1] / max) * (W - m.l - m.r), y1: yy + 16, y2: yy + 16, stroke: "var(--ink)", "stroke-width": 1.5 }) : null,
      svg("text", { x: W - m.r + 8, y: yy + 20, style: ours ? "font-weight:600;fill:var(--ink)" : "" }, r.value == null ? "–" : format(r.value)),
    );
  });
  return root;
}
