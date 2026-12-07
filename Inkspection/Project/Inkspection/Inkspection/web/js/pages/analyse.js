// Analyse: upload a document, or pick a test sample; recent cases.
import { api } from "../api.js";
import { h, tierBadge, when, errorBox, pct } from "../ui.js";

const DOC_ICON = `<svg class="doc" viewBox="0 0 74 92" fill="none" aria-hidden="true">
  <rect x="1" y="1" width="72" height="90" rx="4" stroke="currentColor" stroke-opacity=".5" stroke-width="1.5"/>
  <rect x="12" y="16" width="50" height="3" rx="1.5" fill="currentColor" fill-opacity=".45"/>
  <rect x="12" y="26" width="34" height="3" rx="1.5" fill="currentColor" fill-opacity=".45"/>
  <rect x="12" y="40" width="50" height="10" rx="2" fill="#a98bff" fill-opacity=".85"/>
  <rect x="12" y="58" width="42" height="3" rx="1.5" fill="currentColor" fill-opacity=".45"/>
  <rect x="12" y="68" width="24" height="3" rx="1.5" fill="currentColor" fill-opacity=".45"/></svg>`;

export async function renderAnalyse(root) {
  const status = h("div", { role: "status", "aria-live": "polite", class: "small muted" });
  const input = h("input", { type: "file", accept: ".png,.jpg,.jpeg,.tif,.tiff,.pdf,.bmp,.webp", "aria-label": "Choose a document to analyse" });
  const drop = h("label", { class: "drop" },
    input,
    h("div", {},
      h("div", { html: DOC_ICON }),
      h("h2", {}, "Drop a receipt or invoice"),
      h("p", {}, "PNG, JPEG, TIFF or PDF up to 25 MB. Four agents check the pixels, the typography and the arithmetic, then mark where the document was altered."),
    ),
  );

  async function send(file) {
    if (!file) return;
    status.textContent = `Uploading ${file.name}…`;
    try {
      const { id } = await api.upload(file);
      location.hash = `#/case/${id}`;
    } catch (e) {
      status.replaceChildren(errorBox(e.message));
    }
  }
  input.addEventListener("change", () => send(input.files[0]));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => send(e.dataTransfer.files[0]));

  const samplesBox = h("div", {});
  const recentBox = h("div", {});
  root.append(
    h("section", { class: "intro" },
      h("div", {},
        h("h1", {}, "Find where a document was altered, and why"),
        h("p", { class: "muted" }, "Pixel forensics alone can't tell whether an edit makes a receipt wrong. Text checks alone can't see a clean edit. Inkspection cross-checks both on the same words."),
        drop, status,
      ),
      h("div", { class: "side-col" }, samplesBox, recentBox),
    ),
  );

  // test samples
  try {
    const sets = await api.datasets();
    if (!sets.length) {
      samplesBox.append(h("h3", {}, "Test samples"),
        h("p", { class: "small muted" }, "No dataset found. Put Find It Again! in data/findit, or generate synthetic receipts with: python -m inkspection.synth.make_dataset"));
    } else {
      const sel = h("select", { "aria-label": "Dataset" }, sets.map((s) => h("option", { value: s.name }, s.name + (s.synthetic ? " (synthetic)" : ""))));
      const grid = h("div", { class: "samples" });
      const load = async () => {
        grid.replaceChildren(h("p", { class: "small muted" }, "Loading…"));
        try {
          const list = await api.samples(sel.value, "test", 24);
          grid.replaceChildren(...list.map((s) => {
            const b = h("button", { class: "sample", type: "button", title: `${s.id}: ${s.forged ? "forged (" + s.modifications.join(", ") + ")" : "genuine"}` },
              h("img", { src: api.thumb(sel.value, "test", s.id), alt: "", loading: "lazy" }),
              h("span", { class: `tag ${s.forged ? "forged" : ""}` }, s.forged ? "Forged" : "Genuine"));
            b.addEventListener("click", async () => {
              status.textContent = `Analysing ${s.id}…`;
              try {
                const { id } = await api.fromSample(sel.value, "test", s.id);
                location.hash = `#/case/${id}`;
              } catch (e) { status.replaceChildren(errorBox(e.message)); }
            });
            return b;
          }));
        } catch (e) { grid.replaceChildren(errorBox(e.message)); }
      };
      sel.addEventListener("change", load);
      samplesBox.append(h("h3", {}, "Try a test sample"),
        h("div", { class: "controls-row" }, sel, h("span", { class: "small muted" }, "Ground truth is shown next to the result.")), grid);
      load();
    }
  } catch (e) {
    samplesBox.append(errorBox(e.message));
  }

  // recent
  try {
    const cases = await api.cases(8);
    recentBox.append(h("h3", {}, "Recent cases"));
    if (!cases.length) recentBox.append(h("p", { class: "small muted" }, "Nothing analysed yet."));
    else recentBox.append(h("ul", { class: "recent" }, cases.map((c) =>
      h("li", {}, h("a", { href: `#/case/${c.id}` },
        h("span", { class: "fname" }, c.filename),
        h("span", { class: "small muted" }, c.score != null ? pct(c.score) : c.status),
        tierBadge(c.status === "done" ? c.tier : null))))));
  } catch (e) {
    recentBox.append(errorBox(e.message));
  }
}
