// Review queue: cases the Adjudicator routed to a human, highest risk first.
import { api } from "../api.js";
import { h, pct, tierBadge, when, errorBox } from "../ui.js";

const LABEL = { confirm_fraud: "Confirmed fraud", clear: "Cleared as genuine", escalate: "Escalated" };

export async function renderReview(root) {
  let q;
  try {
    q = await api.queue();
  } catch (e) {
    root.append(errorBox(e.message));
    return;
  }
  root.append(h("div", { class: "page-head" },
    h("div", {}, h("h1", {}, "Review queue"),
      h("p", {}, "Documents scored Review or High risk wait here until someone records a decision.")),
    h("a", { class: "btn", href: "/api/reviews.csv" }, "Export decisions as CSV")));

  const pending = q.pending.length
    ? h("ul", { class: "queue-list" }, q.pending.map((c) => h("li", {}, h("a", { href: `#/case/${c.id}` },
        tierBadge(c.tier), h("span", {}, c.filename, h("span", { class: "small muted" }, ` · ${c.regions} region(s) · ${when(c.created)}`)),
        h("strong", {}, pct(c.score))))))
    : h("div", { class: "empty" }, h("h3", {}, "Nothing waiting"), h("p", { class: "small" }, "Every flagged document has a decision. New uploads that score Review or High risk will appear here."));

  const decided = q.decided.length
    ? h("table", { class: "data" },
        h("thead", {}, h("tr", {}, h("th", {}, "Document"), h("th", {}, "Decision"), h("th", {}, "Reviewer"), h("th", {}, "When"))),
        h("tbody", {}, q.decided.map((r) => h("tr", {},
          h("td", {}, h("a", { href: `#/case/${r.case_id}` }, r.filename || r.case_id), r.note ? h("span", { class: "ci" }, r.note) : null),
          h("td", {}, LABEL[r.decision] || r.decision), h("td", {}, r.reviewer), h("td", { class: "muted" }, when(r.created))))))
    : h("p", { class: "empty small" }, "No decisions recorded yet.");

  root.append(h("div", { class: "queue" },
    h("section", {}, h("h2", { style: "font-size:var(--step-1);margin-bottom:.75rem" }, `Waiting (${q.pending.length})`), h("div", { class: "panel" }, pending)),
    h("section", {}, h("h2", { style: "font-size:var(--step-1);margin-bottom:.75rem" }, `Decided (${q.decided.length})`), h("div", { class: "panel", style: "overflow-x:auto" }, decided))));
}
