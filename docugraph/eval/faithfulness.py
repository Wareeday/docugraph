"""Faithfulness = share of the answer's atomic claims that are supported by the retrieved context.

Same definition as Ragas' faithfulness metric, implemented directly so it works with any Groq judge model
and does not break when Ragas changes its API.
"""
from __future__ import annotations

import re

CLAIMS_SYSTEM = (
    "Break the answer into atomic, self-contained factual claims. Ignore citation markers like [1]. "
    'Return JSON: {"claims":[str]}. If the answer says the information was not found, return {"claims":[]}.'
)
JUDGE_SYSTEM = (
    "You are a strict fact checker. For each claim decide whether it can be directly inferred from the "
    "context alone (no outside knowledge). "
    'Return JSON: {"verdicts":[{"claim":str,"supported":bool}]} with one verdict per claim, in order.'
)


def faithfulness(answer: str, contexts: list[str], llm) -> dict:
    clean = re.sub(r"\[\d+\]", "", answer).strip()
    claims = (llm.complete_json(CLAIMS_SYSTEM, clean) or {}).get("claims", [])
    if not claims:
        return {"score": None, "claims": 0, "supported": 0}
    ctx = "\n\n".join(contexts)
    user = f"Context:\n{ctx}\n\nClaims:\n" + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
    verdicts = (llm.complete_json(JUDGE_SYSTEM, user) or {}).get("verdicts", [])
    supported = sum(1 for v in verdicts[: len(claims)] if isinstance(v, dict) and v.get("supported") is True)
    return {"score": supported / len(claims), "claims": len(claims), "supported": supported}
