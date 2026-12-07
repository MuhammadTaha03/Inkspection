// Method: the research gap and how the agents close it.
import { api } from "../api.js";
import { h, svg } from "../ui.js";

function pipelineDiagram() {
  const W = 900, H = 250;
  const box = (x, y, w, hh, title, sub, accent) => svg("g", {},
    svg("rect", { x, y, width: w, height: hh, rx: 8, fill: accent ? "var(--uv-soft)" : "var(--surface)", stroke: accent ? "var(--uv)" : "var(--rule-strong)", "stroke-width": accent ? 2 : 1.25 }),
    svg("text", { x: x + w / 2, y: y + hh / 2 - 4, "text-anchor": "middle", style: "font-weight:600;font-size:15px;fill:var(--ink)" }, title),
    svg("text", { x: x + w / 2, y: y + hh / 2 + 16, "text-anchor": "middle", style: "font-size:12px;fill:var(--muted)" }, sub));
  const arrow = (x1, y1, x2, y2) => svg("path", { d: `M${x1},${y1} L${x2},${y2}`, stroke: "var(--muted)", "stroke-width": 1.25, fill: "none", "marker-end": "url(#arr)" });
  return svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Pipeline: the orchestrator feeds vision forensics and OCR in parallel; OCR feeds semantic logic; all evidence meets in the adjudicator" },
    svg("defs", {}, svg("marker", { id: "arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" },
      svg("path", { d: "M0 0L10 5L0 10z", fill: "var(--muted)" }))),
    svg("rect", { x: 200, y: 14, width: 230, height: 222, rx: 10, fill: "none", stroke: "var(--rule-strong)", "stroke-dasharray": "4 4" }),
    svg("text", { x: 315, y: 32, "text-anchor": "middle", style: "font-size:12px;fill:var(--muted)" }, "run at the same time"),
    box(14, 95, 160, 64, "Orchestrator", "original kept untouched"),
    box(220, 46, 190, 64, "Vision forensics", "original pixels"),
    box(220, 150, 190, 64, "OCR & layout", "words + typography"),
    box(470, 150, 170, 64, "Semantic logic", "totals, tax, dates"),
    box(690, 95, 196, 64, "Adjudicator", "word-level fusion", true),
    arrow(174, 115, 218, 82), arrow(174, 140, 218, 178),
    arrow(410, 182, 468, 182), arrow(410, 78, 688, 112), arrow(640, 182, 688, 142));
}

export async function renderMethod(root) {
  root.append(h("section", { class: "method-hero" },
    h("h1", {}, "Pixels and meaning, checked against each other"),
    h("p", { class: "muted" }, "A forger usually changes a few characters: one amount, one date. The edit can leave pixel traces, such as different compression or noise, and logical traces, such as items that no longer add up. Traditional detectors look at only one of these."),
  ));
  root.append(h("div", { class: "silo" },
    h("div", { class: "panel" }, h("h3", {}, "Pixel forensic tools"),
      h("p", { class: "small" }, "Error level analysis, noise and JPEG analysis find where pixels were touched."),
      h("p", { class: "small" }, h("span", { class: "miss" }, "Miss: "), "whether the edit makes the receipt wrong. Stamps, folds and pen marks also look like edits to them.")),
    h("div", { class: "panel" }, h("h3", {}, "Text and rule validators"),
      h("p", { class: "small" }, "OCR plus arithmetic, tax and date checks find documents that don't add up."),
      h("p", { class: "small" }, h("span", { class: "miss" }, "Miss: "), "a careful edit that keeps the maths consistent. OCR misreads also look like fraud to them.")),
    h("div", { class: "panel ours" }, h("h3", {}, "Inkspection"),
      h("p", { class: "small" }, "Four agents gather pixel, typographic and content evidence and attach it to the same words. A failed sum on an amount that is also thinner, darker and recompressed differently is strong evidence. A failed sum on a word OCR was unsure about is weak."),
      h("p", { class: "small" }, "Every flag cites its evidence, and the calibrated score decides what a person reviews.")),
  ));
  root.append(h("section", { class: "section" }, h("h2", {}, "How a document moves through the agents"),
    h("div", { class: "panel pad flow" }, pipelineDiagram())));

  root.append(h("section", { class: "section" }, h("h2", {}, "What each agent looks for"),
    h("div", { class: "panel", style: "overflow-x:auto" }, h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "Agent"), h("th", {}, "Works on"), h("th", {}, "Evidence it produces"))),
      h("tbody", {},
        [["Orchestrator", "The uploaded file", "Keeps the original untouched for forensics, makes a deskewed copy for OCR, notes PDF edit history"],
         ["Vision forensics", "Original pixels", "Error level analysis, noise inconsistency, JPEG ghosts and grid, copy-move, digital whiteout"],
         ["OCR & layout", "Deskewed copy", "Words, boxes and confidence; per-word height, stroke, ink darkness, edge sharpness, baseline and spacing compared with the same line"],
         ["Semantic logic", "OCR words", "Quantity × price, items sum, subtotal + tax = total, cash − total = change, tax rate, date validity"],
         ["Adjudicator", "All evidence", "Word-level fusion model, calibrated document score, review tier, regions and the audit report"]]
          .map((r) => h("tr", {}, r.map((c, i) => h("td", {}, i === 0 ? h("strong", {}, c) : c)))))))));

  const example = h("div", {});
  root.append(h("section", { class: "section" }, h("h2", {}, "See the gap on a real case"), example));
  try {
    const runs = await api.benchmarks();
    if (!runs.length) throw new Error("none");
    const r = await api.benchmark(runs[0].run_id);
    // the forged test receipt where Inkspection is most ahead of the best single-modality baseline
    const gap = (d) => d.scores.inkspection - Math.max(d.scores.vision_only, d.scores.rules_only, d.scores.ela_threshold ?? 0);
    const forged = Object.keys(r.docs).filter((k) => r.docs[k].forged);
    const pickId = r.galleries.only_ours[0] || forged.sort((a, b) => gap(r.docs[b]) - gap(r.docs[a]))[0];
    if (!pickId) throw new Error("none");
    const doc = r.docs[pickId];
    const scores = doc.scores;
    example.append(h("p", { class: "lead muted" },
      `From benchmark run ${r.run_id}${r.synthetic ? " (synthetic data)" : ""}: receipt ${pickId}, forged by ${doc.modifications.join(", ") || "an unspecified edit"}` +
      ` to the ${[...new Set(doc.entities)].join(", ") || "document"}. Scores: Inkspection ${Math.round(scores.inkspection * 100)}%, ` +
      `vision-only ${Math.round(scores.vision_only * 100)}%, rules-only ${Math.round(scores.rules_only * 100)}%.`),
      h("button", { class: "btn primary", type: "button", onclick: async () => {
        const { id } = await api.fromSample(r.dataset.name, doc.split, pickId);
        location.hash = `#/case/${id}`;
      } }, "Analyse this receipt"));
  } catch (e) {
    example.append(h("p", { class: "muted" }, "Run the benchmark and an example from the test split will appear here."));
  }
}
