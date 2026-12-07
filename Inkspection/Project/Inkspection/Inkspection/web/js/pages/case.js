// Case view: live agent progress, the document on the inspection stage, and the evidence.
import { api } from "../api.js";
import { DocCanvas } from "../canvas.js";
import { h, pct, ms, tierBadge, errorBox, TIER_LABEL } from "../ui.js";

const AGENT_NAMES = {
  orchestrator: "Orchestrator", vision: "Vision forensics", ocr: "OCR & layout", semantic: "Semantic logic", adjudicator: "Adjudicator",
};
const PHASES = [["orchestrator"], ["vision", "ocr"], ["semantic"], ["adjudicator"]];
const KIND_LABEL = { pixel: "pixels", typography: "typography", semantic: "content logic", metadata: "file metadata" };
const DECISIONS = [["confirm_fraud", "Confirm fraud"], ["clear", "Clear as genuine"], ["escalate", "Escalate"]];

function pipelineStrip(agents) {
  return h("div", { class: "pipeline", "aria-label": "Agent progress" },
    PHASES.map((names) => h("div", { class: "phase" },
      names.map((n) => {
        const a = agents?.[n] || { status: "pending" };
        return h("div", { class: `agent ${a.status}`, title: a.error || a.summary || "" },
          h("span", { class: "st", "aria-hidden": "true" }),
          h("span", {}, AGENT_NAMES[n]),
          h("span", { class: "sr-only" }, ` ${a.status}`),
          h("span", { class: "ms" }, a.status === "done" || a.status === "failed" ? ms(a.duration_ms) : a.status === "running" ? "running" : ""));
      }))));
}

function scoreMeter(v) {
  if (!v || v.score === undefined) return h("span", { class: "muted small" }, "Scoring…");
  const t = v.thresholds || {};
  return h("div", { class: "score-meter", title: v.calibrated ? "Calibrated fraud probability" : "Uncalibrated score (no trained model)" },
    h("span", { class: "small muted" }, v.calibrated ? "Fraud probability" : "Score (uncalibrated)"),
    h("div", { class: "bar", role: "img", "aria-label": `Score ${pct(v.score)}; review from ${pct(t.review)}, high risk from ${pct(t.high)}` },
      h("div", { class: "fill", style: `width:${Math.min(100, v.score * 100)}%` }),
      t.review != null ? h("div", { class: "tick", style: `left:${t.review * 100}%`, title: "Review threshold" }) : null,
      t.high != null ? h("div", { class: "tick", style: `left:${t.high * 100}%`, title: "High-risk threshold" }) : null),
    h("span", { class: "val" }, pct(v.score)));
}

export async function renderCase(root, id) {
  root.className = "full";
  let es = null;
  let canvas = null;
  let c;
  try {
    c = await api.case(id);
  } catch (e) {
    root.append(h("main", {}, errorBox(e.message, "Go back to Analyse and upload the document again.")));
    return;
  }
  const head = h("div", { class: "case-head" });
  const strip = h("div", {});
  const body = h("div", {});
  root.append(head, strip, body);

  const renderHead = () => {
    const gt = c.ground_truth;
    head.replaceChildren(...[
      h("h1", { title: c.filename }, c.filename),
      c.status === "done" ? tierBadge(c.verdict?.tier) : h("span", { class: "tier pending" }, c.status === "failed" ? "Failed" : "Analysing"),
      scoreMeter(c.verdict),
      gt ? h("span", { class: "small muted" }, "Ground truth: ",
        h("strong", {}, gt.forged ? `forged (${[...new Set(gt.modifications)].join(", ") || "unspecified"})` : "genuine")) : null,
      h("span", { class: "spacer" }),
      c.verdict?.synthetic_model ? h("span", { class: "small muted" }, "Model trained on synthetic data") : null,
    ].filter(Boolean));
  };
  renderHead();
  strip.replaceChildren(pipelineStrip(c.agents));

  if (c.status === "queued" || c.status === "running") {
    body.replaceChildren(h("div", { class: "workbench" },
      h("div", { class: "stage" }, h("div", { class: "running-veil" }, h("p", {}, "Agents are inspecting the document…"))),
      h("aside", { class: "side" }, h("div", { class: "tabpanel" }, h("p", { class: "muted" }, "Results appear here as soon as the Adjudicator finishes.")))));
    await new Promise((resolve) => {
      es = api.events(id);
      es.onmessage = (ev) => {
        const d = JSON.parse(ev.data);
        c.agents = d.agents;
        c.status = d.status;
        strip.replaceChildren(pipelineStrip(d.agents));
      };
      es.addEventListener("end", () => { es.close(); resolve(); });
      es.onerror = () => { es.close(); resolve(); };
    });
    c = await api.case(id);
    renderHead();
    strip.replaceChildren(pipelineStrip(c.agents));
  }

  if (c.status === "failed" && !(c.layers && c.layers.length)) {
    body.replaceChildren(h("main", {}, errorBox(`Analysis failed: ${c.error || "unknown error"}`,
      "If the OCR engine is missing, run python scripts/check_env.py for install instructions.")));
    return () => es && es.close();
  }
  canvas = buildWorkbench(body, c, id, () => { renderHead(); });
  return () => { es && es.close(); canvas && canvas.destroy(); };
}

function buildWorkbench(body, c, id, refreshHead) {
  const stage = h("div", { class: "stage" }, h("div", { class: "viewport" }));
  const side = h("aside", { class: "side", "aria-label": "Evidence" });
  body.replaceChildren(h("div", { class: "workbench" }, stage, side));
  const canvas = new DocCanvas(stage, { width: c.width, height: c.height, imageUrl: api.file(id, "original.png") });
  const minConf = 0.6;
  const state = { active: null, uv: true, tokens: false, gt: !!c.ground_truth?.boxes?.length };

  // ----- layer chips -----
  const layers = Object.fromEntries((c.layers || []).map((l) => [l.name, l]));
  const chip = (label, cls, checked, onchange) => {
    const input = h("input", { type: "checkbox" });
    input.checked = checked;
    input.addEventListener("change", () => onchange(input.checked));
    return h("label", { class: `chip ${cls}` }, input, h("span", { class: "sw", "aria-hidden": "true" }), label);
  };
  const layerChip = (name, label, cls, on) => {
    if (!layers[name]) return null;
    if (on) canvas.setLayer(name, api.file(id, layers[name].file), true);
    return chip(label, cls, on, (v) => canvas.setLayer(name, api.file(id, layers[name].file), v));
  };
  const detectorList = ["ela", "noise", "jpeg_ghost", "jpeg_grid", "copy_move", "whiteout"].filter((n) => layers[n]);
  const details = h("details", { class: "chip", style: "position:relative" },
    h("summary", { style: "list-style:none;cursor:pointer" }, "Detectors"),
    h("div", { style: "position:absolute;top:2.2rem;left:0;display:flex;flex-direction:column;gap:6px;z-index:5" },
      detectorList.map((n) => layerChip(n, layers[n].label, "uv", false))));
  const layerbar = h("div", { class: "layerbar", role: "group", "aria-label": "Layers" },
    chip("UV view", "uv", true, (v) => canvas.setUv(v)),
    layerChip("final", "Final suspicion", "uv", true),
    layerChip("combined", "All pixel detectors", "uv", false),
    detectorList.length ? details : null,
    layerChip("typography", "Typography", "amber", false),
    chip("OCR words", "ocr", false, (v) => canvas.drawTokens(c.tokens, v, minConf)),
    state.gt ? chip("Ground truth", "ocr", false, (v) => canvas.drawGroundTruth(c.ground_truth.boxes, v)) : null,
  );
  canvas.setUv(true);
  const zoomLabel = h("span", {}, "100%");
  canvas.onzoom = (s) => (zoomLabel.textContent = `${Math.round(s * 100)}%`);
  const op = h("input", { type: "range", min: "0.2", max: "1", step: "0.05", value: "0.85", "aria-label": "Layer opacity" });
  op.addEventListener("input", () => canvas.setOpacity(Number(op.value)));
  stage.append(layerbar,
    h("div", { class: "opacity" }, h("span", {}, "Layer opacity"), op),
    h("div", { class: "zoombar" },
      h("button", { type: "button", "aria-label": "Zoom out", onclick: () => canvas.zoom(1 / 1.25) }, "−"),
      zoomLabel,
      h("button", { type: "button", "aria-label": "Zoom in", onclick: () => canvas.zoom(1.25) }, "+"),
      h("button", { type: "button", "aria-label": "Fit to screen", onclick: () => canvas.fit(), style: "width:auto;padding:0 .7rem" }, "Fit")));

  // ----- side panel -----
  const tabs = [["findings", "Findings"], ["checks", "Checks"], ["report", "Report"], ["agents", "Agents"], ["review", "Review"], ["data", "Data"]];
  const tabbar = h("div", { class: "tabs", role: "tablist" });
  const panel = h("div", { class: "tabpanel", role: "tabpanel", tabindex: "0" });
  side.append(tabbar, panel);
  let current = "findings";
  const evById = Object.fromEntries((c.evidence || []).map((e) => [e.id, e]));
  const regionById = Object.fromEntries((c.regions || []).map((r) => [r.id, r]));

  const pick = (rid, focus = true) => {
    state.active = state.active === rid && !focus ? null : rid;
    canvas.drawRegions(c.regions || [], state.active, (r) => { showTab("findings"); pick(r); });
    canvas.highlightEvidence(null);
    if (state.active && focus && regionById[state.active]) canvas.focusBox(regionById[state.active].box);
    if (current === "findings") renderTab();
    const el = panel.querySelector(`[data-region="${state.active}"]`);
    if (el) el.scrollIntoView({ block: "nearest" });
  };

  function renderTab() {
    tabbar.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === current));
    panel.replaceChildren(...(PANELS[current]() || []).flat().filter(Boolean));
  }
  function showTab(t) { current = t; renderTab(); }
  tabs.forEach(([key, label]) => tabbar.append(h("button", { role: "tab", type: "button", "data-tab": key, onclick: () => showTab(key) }, label)));

  const PANELS = {
    findings() {
      const rep = c.report || {};
      const out = [h("p", { class: "summary" }, rep.summary || "No report.")];
      if (!c.verdict?.calibrated) out.push(h("div", { class: "banner" }, h("p", { class: "small" }, "No trained model is active, so this score uses fixed weights. Run the benchmark to train and calibrate one.")));
      const findings = rep.findings || [];
      if (!findings.length) out.push(h("div", { class: "empty" }, h("h3", {}, "No altered regions found"), h("p", { class: "small" }, "Nothing crossed the localisation threshold. Check the Checks tab for content issues.")));
      for (const f of findings) {
        const active = state.active === f.region;
        out.push(h("div", { class: `finding ${active ? "active" : ""}`, "data-region": f.region },
          h("button", { type: "button", "aria-expanded": active, onclick: () => pick(f.region) },
            h("span", { class: "rid" }, f.region), h("span", { class: "lbl", title: f.label }, f.label), h("span", { class: "pct" }, pct(f.probability))),
          h("div", { class: "mods" },
            f.corroborated ? h("span", { class: "mod corr" }, "Corroborated") : null,
            f.modalities.map((m) => h("span", { class: "mod" }, KIND_LABEL[m] || m))),
          h("ul", { class: "reasons" }, f.reasons.map((r) => h("li", {},
            h("span", { class: "eid" }, r.evidence),
            h("button", { type: "button", onclick: () => { const e = evById[r.evidence]; if (e?.box) { canvas.highlightEvidence(e.box); canvas.focusBox(e.box); } } }, r.text))))));
      }
      const used = new Set(findings.flatMap((f) => f.reasons.map((r) => r.evidence)));
      const other = (c.evidence || []).filter((e) => !used.has(e.id));
      if (other.length) {
        out.push(h("details", {}, h("summary", { class: "small muted", style: "cursor:pointer;margin:.5rem 0" }, `${other.length} weaker signal(s) not tied to a region`),
          h("ul", { class: "reasons", style: "display:block;padding:0" }, other.map((e) => h("li", {},
            h("span", { class: "eid" }, e.id),
            h("button", { type: "button", onclick: () => { if (e.box) { canvas.highlightEvidence(e.box); canvas.focusBox(e.box); } } }, e.message))))));
      }
      return out;
    },
    checks() {
      const row = (ch, cls, mark) => h("li", { class: cls }, h("span", { class: "mark", "aria-hidden": "true" }, mark),
        h("div", {}, h("div", {}, h("strong", {}, ch.name)), h("div", { class: "muted" }, ch.message + (ch.misread_risk ? " Possible OCR misread." : ""))));
      const fails = c.checks.filter((x) => x.status === "fail");
      const passes = c.checks.filter((x) => x.status === "pass");
      const na = c.checks.filter((x) => x.status === "n/a");
      const f = c.fields || {};
      const val = (k) => (f[k] && f[k].length ? f[k].map((x) => x.text).join(", ") : "–");
      return [
        h("h3", { style: "margin-bottom:.5rem" }, `${fails.length} failed, ${passes.length} passed`),
        h("ul", { class: "checklist" }, fails.map((x) => row(x, "fail", "✕")), passes.map((x) => row(x, "pass", "✓")), na.map((x) => row(x, "na", "–"))),
        h("h3", { style: "margin-bottom:.5rem" }, "Extracted fields"),
        h("dl", { class: "kv" },
          ["subtotal", "tax", "rounding", "discount", "total", "cash", "change"].flatMap((k) => [h("dt", {}, k[0].toUpperCase() + k.slice(1)), h("dd", {}, val(k))]),
          h("dt", {}, "Items"), h("dd", {}, (f.items || []).map((i) => i.amount.toFixed(2)).join(", ") || "–"),
          h("dt", {}, "Dates"), h("dd", {}, (f.dates || []).map((d) => d.text).join(", ") || "–"),
          h("dt", {}, "Document type"), h("dd", {}, c.doc_type)),
      ];
    },
    report() {
      const r = c.report || {};
      return [
        h("h3", {}, r.headline || ""),
        h("p", { class: "small muted", style: "margin:.25rem 0 1rem" }, `${TIER_LABEL[c.verdict?.tier] || ""} · score ${pct(c.verdict?.score)} · ${r.generated_by || ""}`),
        h("p", {}, r.summary),
        ...(r.findings || []).map((f) => h("div", { style: "margin:1rem 0" },
          h("strong", {}, `${f.region} · ${f.label} (${pct(f.probability)})`),
          h("ul", { class: "small", style: "padding-left:1.1rem;margin:.35rem 0" }, f.reasons.map((x) => h("li", {}, `[${x.evidence}] ${x.text}`))))),
        r.limitations?.length ? h("div", {}, h("h3", { style: "margin:1.25rem 0 .4rem" }, "Limitations"),
          h("ul", { class: "small", style: "padding-left:1.1rem" }, r.limitations.map((l) => h("li", {}, l)))) : null,
        h("dl", { class: "kv", style: "margin-top:1rem" },
          h("dt", {}, "OCR engine"), h("dd", {}, r.engine?.ocr || "–"),
          h("dt", {}, "Scoring model"), h("dd", {}, r.engine?.model || "–")),
        h("a", { class: "btn", href: api.file(id, "case.json"), download: `inkspection_${id}.json` }, "Download case JSON"),
      ];
    },
    agents() {
      const runs = Object.values(c.agents || {});
      const t0 = Math.min(...runs.filter((a) => a.started).map((a) => a.started));
      const t1 = Math.max(...runs.filter((a) => a.ended).map((a) => a.ended));
      const span = Math.max(0.001, t1 - t0);
      return [
        h("p", { class: "small muted" }, "Vision forensics and OCR run at the same time; the semantic agent waits for OCR."),
        h("div", { class: "timeline" }, runs.map((a) => h("div", { class: "tl-row" },
          h("span", {}, AGENT_NAMES[a.name] || a.name),
          h("div", { class: "tl-track" }, a.started ? h("div", { class: `tl-bar ${a.status}`, style: `left:${((a.started - t0) / span) * 100}%;width:${Math.max(0.6, ((a.ended - a.started) / span) * 100)}%` }) : null),
          h("span", { class: "small muted", style: "text-align:right" }, ms(a.duration_ms))))),
        ...runs.map((a) => h("div", { style: "margin-bottom:.9rem" },
          h("strong", {}, AGENT_NAMES[a.name] || a.name), " ", h("span", { class: "small muted" }, a.status),
          h("div", { class: "small" }, a.summary || ""),
          a.error ? h("div", { class: "small", style: "color:var(--uv)" }, a.error) : null,
          (a.warnings || []).map((w) => h("div", { class: "small muted" }, w)))),
      ];
    },
    review() {
      const list = c.reviews || [];
      const status = h("p", { role: "status", class: "small" });
      const radios = DECISIONS.map(([v, l], i) => h("label", {}, h("input", { type: "radio", name: "decision", value: v, checked: i === 0 && c.verdict?.tier === "high" }), l));
      const reviewer = h("input", { type: "text", placeholder: "Your name", "aria-label": "Reviewer name", value: localStorage.getItem("ink-reviewer") || "" });
      const note = h("textarea", { rows: "3", placeholder: "What did you check? (optional)", "aria-label": "Review note" });
      const form = h("form", { class: "review-form" }, h("div", { class: "decisions", role: "radiogroup", "aria-label": "Decision" }, radios), reviewer, note,
        h("button", { class: "btn primary", type: "submit" }, "Save decision"), status);
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const decision = form.querySelector("input[name=decision]:checked")?.value;
        if (!decision) { status.textContent = "Choose a decision first."; return; }
        try {
          localStorage.setItem("ink-reviewer", reviewer.value);
          const row = await api.review(id, { decision, reviewer: reviewer.value, note: note.value });
          c.reviews = [row, ...list];
          status.textContent = "Decision saved.";
          renderTab();
        } catch (err) { status.textContent = err.message; }
      });
      return [
        h("p", { class: "small muted" }, "Record the human decision for this case. Decisions are saved and can be exported from the Review queue."),
        list.length ? h("ul", { class: "checklist" }, list.map((r) => h("li", { class: r.decision === "confirm_fraud" ? "fail" : "pass" },
          h("span", { class: "mark" }, r.decision === "confirm_fraud" ? "✕" : r.decision === "clear" ? "✓" : "!"),
          h("div", {}, h("strong", {}, DECISIONS.find((d) => d[0] === r.decision)?.[1] || r.decision), ` by ${r.reviewer}`,
            r.note ? h("div", { class: "muted" }, r.note) : null)))) : null,
        form,
      ];
    },
    data() {
      const slim = { verdict: c.verdict, doc_type: c.doc_type, size: [c.width, c.height], fields: c.fields,
        tokens: c.tokens.length, evidence: c.evidence.length, regions: c.regions };
      return [h("pre", { class: "json" }, JSON.stringify(slim, null, 2))];
    },
  };
  canvas.drawRegions(c.regions || [], null, (r) => { showTab("findings"); pick(r); });
  renderTab();
  stage.addEventListener("keydown", (e) => { if (e.key === "Escape") { state.active = null; pick(null, false); } });
  return canvas;
}
