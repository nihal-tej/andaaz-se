from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Optional

from agent.schema import Recipe
from agent.verify import normalize_text

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_CURATE_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

_CURATE_SYSTEM_PROMPT = """You are Andaaz Se, a helpful recipe editor.
You are given a completed recipe's verified ingredients, extracted steps, answered cook questions, and optionally blocked items for extra context.
Your job is to write a CLEAR, beginner-friendly, numbered Method in English so the cook can follow the dish easily from start to finish.

Rules:
1. Return ONLY valid JSON with this exact shape:
   {"title": string, "steps": [{"text": string, "cue": string|null}]}
2. Write clear, logical, chronological cooking steps in plain English (no step numbers inside `text`).
3. Incorporate relevant quantities and clarifications from the cook's answered questions.
4. If a blocked item describes a genuine cooking step (e.g. frying, simmering, tempering) that is missing from the verified steps, include it cleanly in the right order. Ignore blocked items that are obvious errors or non-cooking chatter.
5. Never invent new ingredients, weights, or exact cooking times that were not mentioned in the ingredients, steps, answers, or blocked context.
6. Always return at least 1 clear step whenever ingredients or steps exist."""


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


def _build_curated_ingredients(recipe: Recipe) -> list[dict[str, Any]]:
    return [
        {"name": i.name, "quantity": i.quantity, "state": i.state}
        for i in recipe.ingredients
    ]


def _deterministic_curated_steps(recipe: Recipe) -> list[dict[str, Any]]:
    steps_out: list[dict[str, Any]] = []
    seen: set[str] = set()

    for s in recipe.steps:
        key = normalize_text(s.text)
        if not key or key in seen:
            continue
        seen.add(key)
        steps_out.append(
            {
                "step": len(steps_out) + 1,
                "text": s.text,
                "cue": s.cue,
                "state": s.state,
            }
        )

    # Pull genuine step context from blocked items if missing
    for b in recipe.blocked:
        if b.itemType != "step":
            continue
        text = (b.name or "").strip()
        key = normalize_text(text)
        if not key or key in seen:
            continue
        seen.add(key)
        steps_out.append(
            {
                "step": len(steps_out) + 1,
                "text": text,
                "cue": None,
                "state": "FROM_BLOCKED_CONTEXT",
            }
        )

    # If still empty, synthesize basic starter steps from ingredients and answers
    if not steps_out and recipe.ingredients:
        ing_parts = [
            f"{i.quantity} {i.name}".strip() if i.quantity else i.name
            for i in recipe.ingredients
        ]
        steps_out.append(
            {
                "step": 1,
                "text": f"Prepare and measure the ingredients: {', '.join(ing_parts)}.",
                "cue": None,
                "state": "GENERATED",
            }
        )
        steps_out.append(
            {
                "step": 2,
                "text": f"Combine and cook the ingredients according to the audio instructions to make {recipe.title}.",
                "cue": None,
                "state": "GENERATED",
            }
        )

    return steps_out


def _call_ollama_curate(recipe: Recipe, model_id: str) -> dict[str, Any]:
    import httpx
    import ollama

    ing_lines = [
        f"- {i.name}: {i.quantity or '[not said]'} (state={i.state})"
        for i in recipe.ingredients
    ]
    step_lines = [
        f"- {s.text}" + (f" [cue: {s.cue}]" if s.cue else "")
        for s in recipe.steps
    ]
    qa_lines = [
        f"- Q: {q.text} -> A: {q.answer}"
        for q in recipe.questions
        if q.answer
    ]
    blocked_lines = [
        f"- ({b.itemType}) {b.name}"
        + (f" | quote: {b.quote}" if b.quote else "")
        + f" | reason: {b.reason}"
        for b in recipe.blocked
    ]

    user_prompt = "\n".join(
        [
            f"Recipe Title: {recipe.title}",
            "",
            "Ingredients:",
            *(ing_lines or ["- None"]),
            "",
            "Verified Steps:",
            *(step_lines or ["- None"]),
            "",
            "Answered Questions from the Cook:",
            *(qa_lines or ["- None"]),
            "",
            "Blocked Items (for extra context only if genuinely part of cooking):",
            *(blocked_lines or ["- None"]),
        ]
    )

    host = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    timeout = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)
    client = ollama.Client(host=host, timeout=timeout)
    resp = client.chat(
        model=model_id,
        messages=[
            {"role": "system", "content": _CURATE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        format="json",
        options={"temperature": 0.0, "num_predict": 900},
        keep_alive="10m",
    )
    msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
    return json.loads(_extract_json_object(content or "{}"))


def generate_curated_recipe(
    recipe: Recipe,
    model_id: str = DEFAULT_CURATE_MODEL,
    use_llm: bool = True,
    llm_fn: Optional[Callable[[Recipe], dict[str, Any]]] = None,
) -> Optional[dict[str, Any]]:
    """
    Builds a clear, ready-to-cook curated recipe (ingredients + numbered Method steps)
    using verified items, cook answers, and relevant blocked-item context.
    Falls back deterministically if the LLM is disabled or unavailable.
    """
    all_answered = all(bool(q.answer) for q in recipe.questions)
    if recipe.status != "READY" or not all_answered:
        return None
    if not recipe.ingredients and not recipe.steps and not recipe.blocked:
        return None

    ingredients = _build_curated_ingredients(recipe)
    curated_steps: list[dict[str, Any]] = []
    curated_title = recipe.title

    if use_llm or llm_fn is not None:
        try:
            raw = llm_fn(recipe) if llm_fn is not None else _call_ollama_curate(recipe, model_id)
            if isinstance(raw, dict):
                maybe_title = str(raw.get("title") or "").strip()
                if maybe_title and maybe_title.lower() not in {"null", "none", "untitled recipe"}:
                    curated_title = maybe_title
                raw_steps = raw.get("steps") or []
                if isinstance(raw_steps, list):
                    for item in raw_steps:
                        if isinstance(item, str):
                            text = item.strip()
                            cue = None
                        elif isinstance(item, dict):
                            text = str(item.get("text") or "").strip()
                            raw_cue = item.get("cue")
                            cue = str(raw_cue).strip() if raw_cue else None
                            if cue and cue.lower() in {"null", "none", "n/a"}:
                                cue = None
                        else:
                            continue
                        text = re.sub(r"^\s*(?:step\s*)?\d+\s*[\.\):\-]\s*", "", text, flags=re.IGNORECASE).strip()
                        if not text:
                            continue
                        curated_steps.append(
                            {
                                "step": len(curated_steps) + 1,
                                "text": text,
                                "cue": cue,
                                "state": "CURATED",
                            }
                        )
        except Exception as exc:
            logger.warning("Curated method LLM failed (%s); using deterministic method", type(exc).__name__)

    if not curated_steps:
        curated_steps = _deterministic_curated_steps(recipe)

    return {
        "title": curated_title,
        "ingredients": ingredients,
        "steps": curated_steps,
        "usedBlockedContext": bool(any(b.itemType == "step" for b in recipe.blocked)),
    }
