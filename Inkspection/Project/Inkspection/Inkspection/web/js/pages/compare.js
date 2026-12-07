// Comparison: every number here is read from a benchmark run's results.json.
import { api } from "../api.js";
import { h, pct, num, errorBox } from "../ui.js";
import { prChart, legend, hbar } from "../charts.js";

export async function renderCompare(root, runId) {
  let runs;
  try {
    runs = await api.benchmarks();
  } catch (e) {
    root.append(errorBox(e.message));
    return;
  }
  if (!runs.length) {
    root.append(h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "Comparison"))),
      h("div", { class: "panel empty" }, h("h3", {}, "No benchmark run yet"),
        h("p", {}, "Run the benchmark to compare Inkspection with the traditional detectors on the same test data:"),
        h("pre", { class: "json", style: "display:inline-block;text-align:left" }, "python -m inkspection.bench.run --data data/findit")));
    return;
  }
  const id = runId || runs[0].run_id;
  let r;
  try {
    r = await api.benchmark(id);
  } catch (e) {
    root.append(errorBox(e.message));
    return;
  }
  const sel = h("select", { "aria-label": "Benchmark run", onchange: (e) => (location.hash = `#/compare/${e.target.value}`) },
    runs.map((x) => h("option", { value: x.run_id, selected: x.run_id === id }, `${x.created} · ${x.dataset}${x.synthetic ? " (synthetic)" : ""}`)));

  const sys = r.systems;
  const main = sys.filter((s) => s.kind !== "ablation");
  const ours = sys.find((s) => s.key === "inkspection");
  const bases = sys.filter((s) => s.kind === "baseline");
  const bestBase = [...bases].sort((a, b) => (b.metrics.doc.pr_auc ?? 0) - (a.metrics.doc.pr_auc ?? 0))[0];
  const testInfo = r.dataset.splits.test || {};
  const mc = r.mcnemar;

  root.append(h("div", { class: "page-head" },
    h("div", {}, h("h1", {}, "Comparison"),
      h("p", {}, `${r.dataset.name} test split: ${testInfo.images ?? "?"} documents, ${testInfo.forged ?? "?"} forged. Thresholds chosen on validation; test used once.`)),
    h("div", { class: "controls-row" }, sel)));

  if (r.synthetic) root.append(h("div", { class: "banner" }, h("p", {},
    h("strong", {}, "Synthetic data. "), "These numbers check that the pipeline works. They are not research results; run the benchmark on Find It Again! for the figures in your paper.")));

  // Headline sentence built only from the numbers in this run.
  const d = ours.metrics.doc, bd = bestBase.metrics.doc;
  const wl = ours.metrics.workload.review_share, bwl = bestBase.metrics.workload.review_share;
  const better = (d.pr_auc ?? 0) >= (bd.pr_auc ?? 0);
  root.append(h("p", { class: "headline-result" },
    "Inkspection reaches PR-AUC ", h("strong", {}, num(d.pr_auc, 3)), ` against ${num(bd.pr_auc, 3)} for the strongest traditional detector (${bestBase.label}), `,
    wl != null && bwl != null ? (wl <= bwl
      ? ["and sends ", h("strong", {}, pct(wl)), ` of documents to human review at 95% target recall, versus ${pct(bwl)}.`]
      : [`but sends more documents to human review at 95% target recall (${pct(wl)} vs ${pct(bwl)}).`]) : ".",
    better ? "" : " On this run the traditional detector is ahead on PR-AUC."));
  root.append(h("p", { class: "small muted" },
    `McNemar's test against ${bestBase.label}: p = ${mc.p_value.toPrecision(3)} (${mc.only_first_correct} documents only Inkspection got right, ${mc.only_second_correct} only the baseline got right).`));

  // Main table
  const best = (f) => Math.max(...main.map((s) => f(s) ?? -1));
  const low = (f) => Math.min(...main.map((s) => f(s) ?? 2));
  const cell = (v, isBest, ci, d = 1) => h("td", { class: `num ${isBest ? "best" : ""}` }, pct(v, d), ci && ci[0] != null ? h("span", { class: "ci" }, `${pct(ci[0], 1)} – ${pct(ci[1], 1)}`) : null);
  const getters = {
    f1: (s) => s.metrics.doc.f1, pr: (s) => s.metrics.doc.pr_auc, roc: (s) => s.metrics.doc.roc_auc,
    rev: (s) => s.metrics.workload.review_share, tok: (s) => s.metrics.token.f1, box: (s) => s.metrics.box["0.5"].f1,
  };
  root.append(h("section", { class: "section" },
    h("h2", {}, "Detection and localisation"),
    h("p", { class: "lead" }, "Brackets show 95% bootstrap confidence intervals. Review share is lower-is-better: the fraction of documents a human must check to catch 95% of forgeries (threshold set on validation)."),
    h("div", { class: "panel", style: "overflow-x:auto" }, h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "System"), h("th", { class: "num" }, "F1"), h("th", { class: "num" }, "PR-AUC"), h("th", { class: "num" }, "ROC-AUC"),
        h("th", { class: "num" }, "Review share"), h("th", { class: "num" }, "Word F1"), h("th", { class: "num" }, "Box F1 @ IoU 0.5"))),
      h("tbody", {}, main.map((s) => h("tr", { class: s.key === "inkspection" ? "ours" : "" },
        h("td", {}, s.label, h("span", { class: "ci" }, s.description)),
        cell(getters.f1(s), getters.f1(s) === best(getters.f1), s.metrics.ci.f1),
        cell(getters.pr(s), getters.pr(s) === best(getters.pr), s.metrics.ci.pr_auc),
        cell(getters.roc(s), getters.roc(s) === best(getters.roc)),
        cell(getters.rev(s), getters.rev(s) === low(getters.rev), s.metrics.ci.review_share),
        cell(getters.tok(s), getters.tok(s) === best(getters.tok), s.metrics.ci.token_f1),
        cell(getters.box(s), getters.box(s) === best(getters.box)))))))));

  // Charts
  root.append(h("section", { class: "section grid-2" },
    h("div", {}, h("h2", { style: "font-size:var(--step-1);margin-bottom:.4rem" }, "Precision and recall"),
      h("p", { class: "small muted" }, "Higher and further right is better."),
      h("div", { class: "panel pad chart" }, prChart(main), legend(main))),
    h("div", {}, h("h2", { style: "font-size:var(--step-1);margin-bottom:.4rem" }, "Human review workload"),
      h("p", { class: "small muted" }, "Share of documents sent to review at the 95%-recall threshold. Lines show 95% intervals."),
      h("div", { class: "panel pad chart" }, hbar(main.map((s) => ({ key: s.key, label: s.label, value: s.metrics.workload.review_share, ci: s.metrics.ci.review_share })), { label: "Review share per system" }),
        h("p", { class: "small muted", style: "margin-top:.6rem" }, "Recall actually achieved on test: ",
          main.map((s) => `${s.label} ${pct(s.metrics.workload.achieved_recall)}`).join(" · "))))));

  // Catch matrix
  const cm = r.catch_matrix;
  const keys = main.map((s) => s.key);
  const heat = (title, group) => {
    const rows = Object.entries(group || {});
    if (!rows.length) return null;
    return h("div", {}, h("h3", { style: "margin-bottom:.5rem" }, title),
      h("div", { class: "panel", style: "overflow-x:auto" }, h("table", { class: "data heat" },
        h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", { class: "num" }, "n"), main.map((s) => h("th", { class: "num" }, s.label)))),
        h("tbody", {}, rows.map(([k, v]) => h("tr", {}, h("td", {}, k.replaceAll("_", " ")), h("td", { class: "num" }, v.n),
          keys.map((key) => {
            const val = v.rates[key];
            const ours = key === "inkspection";
            return h("td", { class: "cell", style: `background: color-mix(in srgb, ${ours ? "var(--uv)" : "var(--ink)"} ${Math.round(val * (ours ? 30 : 18))}%, transparent)` }, pct(val));
          })))))));
  };
  root.append(h("section", { class: "section" }, h("h2", {}, "Which forgeries each system catches"),
    h("p", { class: "lead" }, "Share of forged test documents each system flags when every system is set to wrongly flag 10% of genuine validation documents, so no detector can look good by flagging everything. The last row shows genuine test documents wrongly flagged."),
    h("div", { class: "grid-2" }, heat("By modification", cm.by_modification), heat("By field changed", cm.by_entity))));

  // Ablation
  const abl = sys.filter((s) => s.kind !== "baseline");
  root.append(h("section", { class: "section" }, h("h2", {}, "What each agent contributes"),
    h("p", { class: "lead" }, "Inkspection retrained with one source of evidence removed."),
    h("div", { class: "panel", style: "overflow-x:auto" }, h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "Variant"), h("th", { class: "num" }, "F1"), h("th", { class: "num" }, "PR-AUC"), h("th", { class: "num" }, "Review share"), h("th", { class: "num" }, "Word F1"), h("th", { class: "num" }, "ECE"))),
      h("tbody", {}, abl.map((s) => h("tr", { class: s.key === "inkspection" ? "ours" : "" },
        h("td", {}, s.label), h("td", { class: "num" }, pct(s.metrics.doc.f1, 1)), h("td", { class: "num" }, pct(s.metrics.doc.pr_auc, 1)),
        h("td", { class: "num" }, pct(s.metrics.workload.review_share, 1)), h("td", { class: "num" }, pct(s.metrics.token.f1, 1)),
        h("td", { class: "num" }, num(s.metrics.ece, 3)))))))));

  // Galleries
  const g = r.galleries;
  const ds = r.dataset.name;
  const thumbs = (ids) => ids.length ? h("div", { class: "gallery" }, ids.slice(0, 12).map((x) => {
    const id = typeof x === "string" ? x : x.id;
    const doc = r.docs[id];
    const open = async () => { const { id: cid } = await api.fromSample(ds, doc.split, id); location.hash = `#/case/${cid}`; };
    return h("figure", {}, h("button", { class: "sample", type: "button", title: `Analyse ${id}`, onclick: open, style: "width:100%" },
      h("img", { src: api.thumb(ds, doc.split, id), alt: `Receipt ${id}`, loading: "lazy" })),
      h("figcaption", {}, typeof x === "string" ? ([...new Set(doc.modifications)].join(", ") || (doc.forged ? "forged" : (doc.artifacts.join(", ") || "genuine"))) : `caught by ${x.caught_by.join(", ")}`));
  })) : h("p", { class: "small muted" }, "None in this run.");
  root.append(h("section", { class: "section" }, h("h2", {}, "Cases behind the numbers"),
    h("p", { class: "lead" }, "Same equal false-alarm setting as above. Click a receipt to analyse it live; the failures are listed as plainly as the wins."),
    h("div", { class: "grid-2" },
      h("div", {}, h("h3", { style: "margin-bottom:.5rem" }, `Only Inkspection caught (${g.only_ours.length})`), thumbs(g.only_ours)),
      h("div", {}, h("h3", { style: "margin-bottom:.5rem" }, `A baseline caught, Inkspection missed (${g.baseline_only.length})`), thumbs(g.baseline_only)),
      h("div", {}, h("h3", { style: "margin-bottom:.5rem" }, `Every system missed (${g.all_missed.length})`), thumbs(g.all_missed)),
      h("div", {}, h("h3", { style: "margin-bottom:.5rem" }, `Inkspection false alarms (${g.ours_false_positives.length})`), thumbs(g.ours_false_positives)))));

  root.append(h("section", { class: "section" }, h("h2", {}, "For your paper"),
    h("p", { class: "lead" }, `Run ${r.run_id}, ${r.duration_minutes} min. Mean agent time per document: ` +
      Object.entries(r.latency_ms).map(([k, v]) => `${k} ${Math.round(v)} ms`).join(", ") + "."),
    h("div", { class: "downloads" },
      h("a", { class: "btn", href: `/api/benchmarks/${r.run_id}/tables.tex` }, "Download LaTeX tables"),
      h("a", { class: "btn", href: `/api/benchmarks/${r.run_id}/metrics.csv` }, "Download metrics CSV"),
      h("a", { class: "btn", href: `/api/benchmarks/${r.run_id}`, download: `${r.run_id}_results.json` }, "Download full results JSON"))));
}
