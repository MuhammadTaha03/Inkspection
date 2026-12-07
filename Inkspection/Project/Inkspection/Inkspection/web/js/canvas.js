// Document canvas: the original image, colourised heat layers and an SVG overlay for
// boxes, with zoom and pan. All coordinates are original image pixels.
import { svg } from "./ui.js";

const LAYER_COLOR = {
  ela: [169, 139, 255], noise: [169, 139, 255], jpeg_ghost: [169, 139, 255], jpeg_grid: [169, 139, 255],
  copy_move: [169, 139, 255], whiteout: [169, 139, 255], combined: [169, 139, 255], final: [190, 150, 255],
  typography: [255, 200, 103],
};

export class DocCanvas {
  constructor(stage, { width, height, imageUrl }) {
    this.stage = stage;
    this.w = width;
    this.h = height;
    this.scale = 1;
    this.tx = 0;
    this.ty = 0;
    this.layerEls = new Map();
    this.opacity = 0.85;
    this.viewport = stage.querySelector(".viewport");
    this.paper = document.createElement("div");
    this.paper.className = "paper";
    this.paper.style.width = `${width}px`;
    this.paper.style.height = `${height}px`;
    this.img = new Image();
    this.img.src = imageUrl;
    this.img.alt = "Document under inspection";
    this.img.width = width;
    this.img.height = height;
    this.overlay = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" });
    this.gTokens = svg("g");
    this.gGt = svg("g");
    this.gRegions = svg("g");
    this.gEvidence = svg("g");
    this.overlay.append(this.gTokens, this.gGt, this.gRegions, this.gEvidence);
    this.paper.append(this.img, this.overlay);
    this.viewport.append(this.paper);
    this._bind();
    this.img.addEventListener("load", () => this.fit());
    this._ro = new ResizeObserver(() => this.fit());
    this._ro.observe(stage);
  }

  destroy() { this._ro.disconnect(); }

  fit() {
    const r = this.viewport.getBoundingClientRect();
    if (!r.width) return;
    const pad = 70;
    this.scale = Math.min((r.width - 40) / this.w, (r.height - pad - 20) / this.h);
    this.tx = (r.width - this.w * this.scale) / 2;
    this.ty = pad;
    this._apply();
  }

  zoom(f, cx, cy) {
    const r = this.viewport.getBoundingClientRect();
    cx = cx ?? r.width / 2;
    cy = cy ?? r.height / 2;
    const ns = Math.min(8, Math.max(0.1, this.scale * f));
    this.tx = cx - ((cx - this.tx) * ns) / this.scale;
    this.ty = cy - ((cy - this.ty) * ns) / this.scale;
    this.scale = ns;
    this._apply();
  }

  focusBox(b) {
    const r = this.viewport.getBoundingClientRect();
    const bw = b[2] - b[0], bh = b[3] - b[1];
    const target = Math.min(3, Math.max(this.scale, Math.min(r.width / (bw * 4), r.height / (bh * 8))));
    this.scale = target;
    this.tx = r.width / 2 - (b[0] + bw / 2) * target;
    this.ty = r.height / 2 - (b[1] + bh / 2) * target;
    this._apply();
  }

  _apply() {
    this.paper.style.transform = `translate(${this.tx}px, ${this.ty}px) scale(${this.scale})`;
    this.onzoom && this.onzoom(this.scale);
  }

  _bind() {
    let drag = null;
    this.viewport.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      drag = { x: e.clientX, y: e.clientY, tx: this.tx, ty: this.ty };
      this.viewport.setPointerCapture(e.pointerId);
      this.viewport.classList.add("dragging");
    });
    this.viewport.addEventListener("pointermove", (e) => {
      if (!drag) return;
      this.tx = drag.tx + e.clientX - drag.x;
      this.ty = drag.ty + e.clientY - drag.y;
      this._apply();
    });
    const end = () => { drag = null; this.viewport.classList.remove("dragging"); };
    this.viewport.addEventListener("pointerup", end);
    this.viewport.addEventListener("pointercancel", end);
    this.viewport.addEventListener("wheel", (e) => {
      e.preventDefault();
      const r = this.viewport.getBoundingClientRect();
      this.zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
  }

  // Heat layers arrive as grayscale PNGs; colour them here so one hue means "suspicious".
  async setLayer(name, url, on) {
    if (!on) {
      const el = this.layerEls.get(name);
      if (el) el.style.display = "none";
      return;
    }
    let el = this.layerEls.get(name);
    if (!el) {
      const img = new Image();
      img.src = url;
      await img.decode();
      el = document.createElement("canvas");
      el.width = this.w;
      el.height = this.h;
      const ctx = el.getContext("2d");
      ctx.drawImage(img, 0, 0, this.w, this.h);
      const data = ctx.getImageData(0, 0, this.w, this.h);
      const [r, g, b] = LAYER_COLOR[name] || [169, 139, 255];
      const p = data.data;
      for (let i = 0; i < p.length; i += 4) {
        const v = p[i];
        p[i] = r; p[i + 1] = g; p[i + 2] = b;
        p[i + 3] = v < 10 ? 0 : Math.min(255, 40 + v);
      }
      ctx.putImageData(data, 0, 0);
      el.style.width = `${this.w}px`;
      el.style.height = `${this.h}px`;
      this.paper.insertBefore(el, this.overlay);
      this.layerEls.set(name, el);
    }
    el.style.display = "";
    el.style.opacity = this.opacity;
  }

  setOpacity(v) {
    this.opacity = v;
    for (const el of this.layerEls.values()) el.style.opacity = v;
  }

  setUv(on) { this.stage.classList.toggle("uv-on", on); }

  drawTokens(tokens, show, minConf) {
    this.gTokens.replaceChildren();
    if (!show) return;
    for (const t of tokens) {
      const [x0, y0, x1, y1] = t.box;
      this.gTokens.append(svg("g", { class: `ov-token ${t.conf < minConf ? "low" : ""}` },
        svg("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }), svg("title", {}, `${t.text} (OCR ${Math.round(t.conf * 100)}%)`)));
    }
  }

  drawGroundTruth(boxes, show) {
    this.gGt.replaceChildren();
    if (!show) return;
    for (const [x0, y0, x1, y1] of boxes) this.gGt.append(svg("g", { class: "ov-gt" }, svg("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0 })));
  }

  drawRegions(regions, activeId, onPick) {
    this.gRegions.replaceChildren();
    for (const r of regions) {
      const [x0, y0, x1, y1] = r.box;
      const g = svg("g", { class: `ov-region ${r.id === activeId ? "active" : ""}`, style: "cursor:pointer" },
        svg("rect", { x: x0 - 3, y: y0 - 3, width: x1 - x0 + 6, height: y1 - y0 + 6, rx: 2 }),
        svg("text", { x: x0 - 3, y: y0 - 7 }, r.id));
      g.style.pointerEvents = "all";
      g.addEventListener("pointerdown", (e) => e.stopPropagation());
      g.addEventListener("click", () => onPick && onPick(r.id));
      this.gRegions.append(g);
    }
  }

  highlightEvidence(box) {
    this.gEvidence.replaceChildren();
    if (!box) return;
    const [x0, y0, x1, y1] = box;
    this.gEvidence.append(svg("g", { class: "ov-ev" }, svg("rect", { x: x0 - 2, y: y0 - 2, width: x1 - x0 + 4, height: y1 - y0 + 4 })));
  }
}
