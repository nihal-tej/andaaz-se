from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
import re
from typing import Any, Callable, Optional

from agent import extract as _extract_mod
from agent.extract import DEFAULT_MODEL_ID, DEFAULT_REGION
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


def _parse_judge_json(raw_content: str) -> tuple[str, str]:
    parsed: dict[str, Any] = json.loads(_extract_json_object(raw_content or "{}"))
    verdict = str(parsed.get("verdict") or "unsure").strip().lower()
    if verdict not in {"yes", "no", "unsure"}:
        verdict = "unsure"
    reason = str(parsed.get("reason") or "").strip()
    return verdict, reason


def _judge_user_prompt(item_type: str, claim: str, quote: str) -> str:
    return (
        f"Type: {item_type}\n"
        f"Extracted English claim: {claim}\n"
        f"Spoken quote (original language): {quote}"
    )


def _call_ollama_judge(item_type: str, claim: str, quote: str, model_id: str) -> tuple[str, str]:
    import httpx
    import ollama

    host = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    timeout = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)
    client = ollama.Client(host=host, timeout=timeout)

    response = client.chat(
        model=model_id,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": _judge_user_prompt(item_type, claim, quote)},
        ],
        format="json",
        options={"temperature": 0.0, "num_predict": 120},
        keep_alive="10m",
    )
    msg = response.get("message") if isinstance(response, dict) else getattr(response, "message", None)
    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
    return _parse_judge_json(content)


def _call_bedrock_judge(
    item_type: str,
    claim: str,
    quote: str,
    model_id: str,
    region_name: str,
) -> tuple[str, str]:
    client = _extract_mod._get_bedrock_client(region_name)
    response = client.converse(
        modelId=model_id,
        system=[{"text": _JUDGE_SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": _judge_user_prompt(item_type, claim, quote)}]}],
        inferenceConfig={"temperature": 0.0, "maxTokens": 150},
    )
    blocks = response.get("output", {}).get("message", {}).get("content", [])
    content = "\n".join(
        b["text"] for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str)
    )
    return _parse_judge_json(content)


def run_support_judge(
    recipe: Recipe,
    judge_fn: Optional[Callable[[str, str, str], tuple[str, str]]] = None,
    model_id: Optional[str] = None,
    provider: Optional[str] = None,
    region_name: str = DEFAULT_REGION,
) -> tuple[Recipe, int]:
    """
    Runs a second-pass semantic check on every HEARD ingredient and step.
    Supports local Ollama, AWS Bedrock (with bounded concurrency), or an injected judge_fn.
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

    active_provider = (provider or os.environ.get("MODEL_PROVIDER", "ollama")).strip().lower()
    active_model = model_id or (
        os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
        if active_provider == "bedrock"
        else os.environ.get("OLLAMA_MODEL", DEFAULT_JUDGE_MODEL)
    )

    if judge_fn is not None:
        checker = judge_fn
        use_parallel = False
    elif active_provider == "bedrock":
        checker = lambda t, c, q: _call_bedrock_judge(
            t, c, q, model_id=active_model, region_name=region_name
        )
        use_parallel = True
    else:
        checker = lambda t, c, q: _call_ollama_judge(t, c, q, model_id=active_model)
        use_parallel = False

    tasks: list[tuple[str, int, str, str]] = []
    for idx, ing in enumerate(updated.ingredients):
        if ing.state == "HEARD":
            claim = f"{ing.quantity} {ing.name}".strip() if ing.quantity else ing.name
            tasks.append(("ingredient", idx, claim, ing.heardAs))
    for idx, step in enumerate(updated.steps):
        if step.state == "HEARD":
            tasks.append(("step", idx, step.text, step.quote))

    verdicts: dict[tuple[str, int], tuple[str, str]] = {}
    if use_parallel and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=4) as pool:
            future_map = {
                pool.submit(checker, item_type, claim, quote): (item_type, idx)
                for item_type, idx, claim, quote in tasks
            }
            for fut in as_completed(future_map, timeout=25):
                item_type, idx = future_map[fut]
                try:
                    verdicts[(item_type, idx)] = fut.result()
                except Exception as exc:
                    logger.warning(
                        "Support judge skipped %s %d (%s)", item_type, idx, type(exc).__name__
                    )
    else:
        for item_type, idx, claim, quote in tasks:
            try:
                verdicts[(item_type, idx)] = checker(item_type, claim, quote)
            except Exception as exc:
                logger.warning(
                    "Support judge skipped %s %d (%s)", item_type, idx, type(exc).__name__
                )

    for idx, ing in enumerate(updated.ingredients):
        res = verdicts.get(("ingredient", idx))
        if not res:
            continue
        verdict, reason = res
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
        res = verdicts.get(("step", idx))
        if not res:
            continue
        verdict, reason = res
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
