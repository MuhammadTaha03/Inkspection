"""Builds the forensic audit report from evidence. The template version is the default:
it is deterministic and can only say what the evidence says. The optional LLM step may
reword the summary paragraph, and its output is rejected if it introduces any number
that does not appear in the evidence."""
from __future__ import annotations

import json
import os
import re
import urllib.request

from .config import Cfg
from .models import Case

TIER_TEXT = {
    "clear": "No action needed",
    "review": "Send to a human reviewer",
    "high": "High risk: hold and investigate",
}
KIND_TEXT = {"pixel": "pixel forensics", "typography": "typography", "semantic": "content logic", "metadata": "file metadata"}


def build_report(case: Case, cfg: Cfg, ocr_engine: str | None) -> dict:
    v = case.verdict
    ev = {e.id: e for e in case.evidence}
    findings = []
    for r in case.regions:
        reasons = [ev[i] for i in r.evidence_ids if i in ev]
        kinds = sorted({e.kind for e in reasons})
        findings.append({
            "region": r.id, "label": r.label, "probability": r.prob, "box": r.box,
            "modalities": kinds,
            "corroborated": len(kinds) >= 2,
            "reasons": [{"evidence": e.id, "kind": e.kind, "text": e.message, "score": round(e.score, 3)}
                        for e in sorted(reasons, key=lambda e: -e.score)],
        })
    passed = [c for c in case.checks if c["status"] == "pass"]
    failed = [c for c in case.checks if c["status"] == "fail"]
    skipped = [c for c in case.checks if c["status"] == "n/a"]

    n_corr = sum(f["corroborated"] for f in findings)
    score_txt = f"{v['score'] * 100:.0f}%" if v.get("calibrated") else f"{v['score']:.2f} (uncalibrated)"
    if findings:
        top = findings[0]
        lead = (f"{len(findings)} region{' looks' if len(findings) == 1 else 's look'} altered. The strongest is '{top['label']}', supported by "
                f"{', '.join(KIND_TEXT[k] for k in top['modalities']) or 'one signal'}.")
    else:
        lead = "No region crossed the localisation threshold."
    summary = (f"Fraud score {score_txt}. {lead} "
               f"{len(failed)} of {len(passed) + len(failed)} content checks failed"
               + (f", and {n_corr} of {len(findings)} region{'' if len(findings) == 1 else 's'} {'is' if n_corr == 1 else 'are'} supported by more than one independent signal." if findings else "."))

    limitations = []
    if not v.get("calibrated"):
        limitations.append("No trained model is installed, so the score comes from fixed weights and is not a calibrated probability. Run the benchmark to train one.")
    if v.get("synthetic_model"):
        limitations.append("The active model was trained on SYNTHETIC receipts. Train on Find It Again! before relying on scores.")
    for name, run in case.agents.items():
        if run.status == "failed":
            limitations.append(f"The {name} agent failed ({run.error}); its evidence is missing from this verdict.")
        limitations += [f"{name}: {w}" for w in run.warnings]
    if any(c.get("misread_risk") for c in failed):
        limitations.append("Some failed checks involve words read with low OCR confidence; they may be misreads rather than edits.")

    report = {
        "headline": TIER_TEXT[v["tier"]],
        "tier": v["tier"],
        "summary": summary,
        "findings": findings,
        "checks": {"failed": failed, "passed": passed, "not_applicable": skipped},
        "limitations": limitations,
        "engine": {"ocr": ocr_engine, "model": v.get("model")},
        "generated_by": "template",
    }
    llm = cfg.report.llm
    if llm.enabled and os.environ.get("GEMINI_API_KEY"):
        try:
            rewritten = _gemini_rewrite(summary, findings, llm.model)
            if rewritten and numbers_supported(rewritten, json.dumps(report)):
                report["summary_template"] = summary
                report["summary"] = rewritten
                report["generated_by"] = f"template + {llm.model} rewording"
        except Exception as exc:  # the template report is always kept
            report["llm_error"] = str(exc)
    return report


NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def numbers_supported(text: str, source: str) -> bool:
    """True when every number in `text` also appears in `source`."""
    src = set(NUM_RE.findall(source))
    return all(n in src for n in NUM_RE.findall(text))


def _gemini_rewrite(summary: str, findings: list, model: str) -> str | None:
    prompt = ("Rewrite this document-forensics summary as two clear sentences for a compliance officer. "
              "Use ONLY facts and numbers given here. Do not add claims.\n\nSUMMARY: " + summary +
              "\nFINDINGS: " + json.dumps([{k: f[k] for k in ("label", "probability", "modalities")} for f in findings]))
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={os.environ['GEMINI_API_KEY']}"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.load(resp)
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()
