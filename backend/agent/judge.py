from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Optional

from agent.schema import FollowUpQuestion, Recipe
from agent.verify import normalize_text

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_JUDGE_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

_JUDGE_SYSTEM_PROMPT = """You are a strict recipe verification judge.
Given a spoken original-language quote and an extracted English claim (ingredient or step),
decide whether the quote genuinely supports the claim — checking for invented ingredients,
wrong cooking techniques, or cross-language meaning drift.

Return ONLY valid JSON:
{"verdict": "yes" | "no" | "unsure", "reason": string}
- "yes": the quote clearly supports this ingredient/step (even if translated from Hindi/Telugu).
- "no": the quote contradicts the claim or talks about something completely different.
- "unsure": the quote is too vague, garbled, or ambiguous to confirm."""


def _extract_json_object(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def _call_ollama_judge(item_type: str, claim: str, quote: str, model_id: str) -> tuple[str, str]:
    import httpx
    import ollama

    host = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    timeout = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)
    client = ollama.Client(host=host, timeout=timeout)

    user_prompt = (
        f"Type: {item_type}\n"
        f"Extracted English claim: {claim}\n"
        f"Spoken quote (original language): {quote}"
    )
    response = client.chat(
        model=model_id,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        format="json",
        options={"temperature": 0.0, "num_predict": 120},
        keep_alive="10m",
    )
    msg = response.get("message") if isinstance(response, dict) else getattr(response, "message", None)
    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
    parsed: dict[str, Any] = json.loads(_extract_json_object(content or "{}"))
    verdict = str(parsed.get("verdict") or "unsure").strip().lower()
    if verdict not in {"yes", "no", "unsure"}:
        verdict = "unsure"
    reason = str(parsed.get("reason") or "").strip()
    return verdict, reason


def run_support_judge(
    recipe: Recipe,
    judge_fn: Optional[Callable[[str, str, str], tuple[str, str]]] = None,
    model_id: str = DEFAULT_JUDGE_MODEL,
) -> tuple[Recipe, int]:
    """
    Runs a second-pass semantic check on every HEARD ingredient and step.
    Any item judged 'no' or 'unsure' is downgraded to UNCLEAR with a follow-up question.
    Returns (updated_recipe, flagged_count).
    """
    updated = recipe.model_copy(deep=True)
    existing_q_keys = {normalize_text(q.text) for q in updated.questions}
    flagged = 0

    def ask_if_new(text: str, target_type: str, target_index: int) -> None:
        key = normalize_text(text)
        if not key or key in existing_q_keys:
            return
        existing_q_keys.add(key)
        updated.questions.append(
            FollowUpQuestion(
                id=f"q{len(updated.questions) + 1}",
                text=text,
                answer=None,
                targetType=target_type,  # type: ignore[arg-type]
                targetIndex=target_index,
            )
        )

    checker = judge_fn or (lambda t, c, q: _call_ollama_judge(t, c, q, model_id=model_id))

    for idx, ing in enumerate(updated.ingredients):
        if ing.state != "HEARD":
            continue
        claim = f"{ing.quantity} {ing.name}".strip() if ing.quantity else ing.name
        try:
            verdict, reason = checker("ingredient", claim, ing.heardAs)
        except Exception as exc:
            logger.warning("Support judge skipped ingredient %d (%s)", idx, type(exc).__name__)
            continue
        if verdict in {"no", "unsure"}:
            ing.state = "UNCLEAR"
            flagged += 1
            detail = f" ({reason})" if reason else ""
            ask_if_new(
                f"Could you confirm '{ing.name}' from '{ing.heardAs}'?{detail}",
                "ingredient",
                idx,
            )

    for idx, step in enumerate(updated.steps):
        if step.state != "HEARD":
            continue
        try:
            verdict, reason = checker("step", step.text, step.quote)
        except Exception as exc:
            logger.warning("Support judge skipped step %d (%s)", idx, type(exc).__name__)
            continue
        if verdict in {"no", "unsure"}:
            step.state = "UNCLEAR"
            flagged += 1
            detail = f" ({reason})" if reason else ""
            ask_if_new(
                f"Does step {idx + 1} ('{step.text}') match what was said in '{step.quote}'?{detail}",
                "step",
                idx,
            )

    if flagged > 0:
        updated.status = "NEEDS_ANSWERS"
    return updated, flagged
