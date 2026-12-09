"""Compare hybrid vs vector-only retrieval:  python -m docugraph.eval.run_eval --doc-id <id>"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from ..pipeline import DocuGraph
from .faithfulness import faithfulness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="eval/qa_set.jsonl")
    ap.add_argument("--doc-id", required=True)
    ap.add_argument("--out", default="eval/report.md")
    a = ap.parse_args()
    app = DocuGraph()
    rows = [json.loads(line) for line in Path(a.qa).read_text("utf-8").splitlines() if line.strip()]
    summary: dict[str, dict[str, list]] = {}
    for mode in ("vector", "hybrid"):
        m = summary.setdefault(mode, {"faith": [], "hit": [], "recall": [], "lat": []})
        for r in rows:
            ans = app.ask(r["question"], [a.doc_id], mode)
            ctx = [x.chunk.text for x in ans.retrieved]
            f = faithfulness(ans.text, ctx, app.llm) if ctx else {"score": None}
            if f["score"] is not None:
                m["faith"].append(f["score"])
            m["hit"].append(float(r["gold_contains"].lower() in ans.text.lower()))
            gold = set(r.get("gold_pages", []))
            if gold:
                m["recall"].append(len(gold & {c.page for c in ans.citations}) / len(gold))
            m["lat"].append(ans.latency_ms / 1000)
    mean = lambda xs: f"{st.mean(xs):.2f}" if xs else "n/a"  # noqa: E731
    lines = [f"# DocuGraph evaluation ({len(rows)} questions)", "",
             "| Mode | Answer contains gold | Faithfulness | Citation page recall | Avg latency (s) |", "|---|---|---|---|---|"]
    for mode, m in summary.items():
        lines.append(f"| {mode} | {mean(m['hit'])} | {mean(m['faith'])} | {mean(m['recall'])} | {mean(m['lat'])} |")
    Path(a.out).write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
