from __future__ import annotations

import difflib
import json
import logging
import os
import re
from typing import Any, Callable, Optional

from agent import extract as _extract_mod
from agent.extract import DEFAULT_MODEL_ID, DEFAULT_REGION, extract_json_object
from agent.schema import FollowUpQuestion, Recipe
from agent.verify import normalize_text

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_FILTER_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

_ENGAGEMENT_NOISE_PATTERNS = (
    "subscribe",
    "bell icon",
    "like this video",
    "like this recipe",
    "do you like",
    "did you like",
    "did you enjoy",
    "comment below",
    "leave a comment",
    "share this video",
    "share this recipe",
    "follow my channel",
    "my channel",
    "hit the like",
    "thanks for watching",
    "thank you for watching",
)

_ACTION_NOT_INGREDIENT = {
    "mixing", "frying", "boiling", "chopping", "serving", "cooking", "stirring",
    "garnishing", "peeling", "mashing", "baking", "roasting", "sauteing", "grating",
    "slicing", "cutting", "steaming", "simmering", "whisking", "blending", "kneading",
    "marinating", "pouring", "adding", "heating", "cooling", "plating", "tasting",
}

_PURPOSE_SUFFIX_RE = re.compile(
    r"\s+\b(?:for\s+(?:frying|dipping|garnish|garnishing|serving|cooking|tadka|tempering|coating|greasing)|to\s+taste|if\s+using|optional)\b.*$",
    flags=re.IGNORECASE,
)

_QUESTION_STARTERS = (
    "how", "what", "which", "when", "where", "why", "who",
    "could", "can", "would", "should", "do", "does", "did", "is", "are", "was", "were",
    "please", "we couldn't verify", "we could not verify",
)

_LLM_FILTER_PROMPT = """You are filtering follow-up questions for a cooking recipe app.
Keep ONLY practical questions that help a cook clarify an ingredient amount, cooking step, timing, temperature, or audio uncertainty.
Remove questions that are:
- Social media/video chatter (subscribe, like, comment, share, channel promo, "do you like this recipe?")
- Not a real question or redundant with another question
- Asking "how much" for a verb/action (like "mixing", "frying") instead of an actual ingredient

Return ONLY valid JSON:
{"relevant": boolean, "reason": string}"""


def _base_ingredient_key(name: str) -> str:
    """Normalizes ingredient names (stripping purpose suffixes and plurals) for deduplication."""
    cleaned = _PURPOSE_SUFFIX_RE.sub("", name or "").strip()
    norm = normalize_text(cleaned)
    words = []
    for w in norm.split():
        if len(w) > 3 and w.endswith("es") and w[:-2].endswith(("o", "ch", "sh", "s", "x", "z")):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        words.append(w)
    return " ".join(words).strip()


def _looks_like_question(text: str) -> bool:
    """Returns True when `text` reads like a real question rather than a statement."""
    low = text.strip().lower()
    if len(low) < 10:
        return False
    if "?" in low:
        return True
    return any(low.startswith(prefix) for prefix in _QUESTION_STARTERS)


def _deterministic_drop_reason(
    q: FollowUpQuestion,
    recipe: Recipe,
    seen_q_norms: list[str],
    seen_target_keys: set[tuple[str, int]],
    seen_ing_bases: set[str],
) -> Optional[str]:
    """Returns a drop reason string for noise, action-verbs, or duplicate questions, else None."""
    low = (q.text or "").strip().lower()
    norm = normalize_text(q.text)

    if not norm or not _looks_like_question(q.text):
        return "not a valid follow-up question"

    if any(pat in low for pat in _ENGAGEMENT_NOISE_PATTERNS):
        return "channel/engagement chatter, not a recipe question"

    for prev in seen_q_norms:
        if norm == prev:
            return "duplicate question"
        if q.targetType is None and difflib.SequenceMatcher(None, norm, prev).ratio() >= 0.88:
            return "duplicate question"

    if q.targetType == "ingredient" and q.targetIndex is not None:
        if q.targetIndex < 0 or q.targetIndex >= len(recipe.ingredients):
            return "target ingredient no longer exists"
        ing = recipe.ingredients[q.targetIndex]
        ing_norm = normalize_text(ing.name)
        if ing_norm in _ACTION_NOT_INGREDIENT:
            return f"'{ing.name}' is an action, not an ingredient"
        if (q.targetType, q.targetIndex) in seen_target_keys:
            return "duplicate question for the same ingredient"
        base = _base_ingredient_key(ing.name)
        if base and base in seen_ing_bases:
            return f"duplicate question for ingredient '{base}'"
        if base:
            seen_ing_bases.add(base)
        seen_target_keys.add((q.targetType, q.targetIndex))
    elif q.targetType == "step" and q.targetIndex is not None:
        if q.targetIndex < 0 or q.targetIndex >= len(recipe.steps):
            return "target step no longer exists"
        if (q.targetType, q.targetIndex) in seen_target_keys:
            return "duplicate question for the same step"
        seen_target_keys.add((q.targetType, q.targetIndex))

    return None


def _llm_is_relevant(
    question_text: str,
    recipe_title: str,
    ingredient_names: list[str],
    model_id: str,
) -> bool:
    """Uses local Ollama to check whether an untargeted freeform question is recipe-relevant."""
    import httpx
    import ollama

    host = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    timeout = httpx.Timeout(connect=10.0, read=45.0, write=20.0, pool=10.0)
    client = ollama.Client(host=host, timeout=timeout)

    user_prompt = (
        f"Recipe: {recipe_title}\n"
        f"Ingredients: {', '.join(ingredient_names[:15])}\n"
        f"Question: {question_text}"
    )
    resp = client.chat(
        model=model_id,
        messages=[
            {"role": "system", "content": _LLM_FILTER_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        format="json",
        options={"temperature": 0.0, "num_predict": 80},
        keep_alive="10m",
    )
    msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
    parsed: dict[str, Any] = json.loads(extract_json_object(content or "{}"))
    return bool(parsed.get("relevant", True))


def _llm_is_relevant_bedrock(
    question_text: str,
    recipe_title: str,
    ingredient_names: list[str],
    model_id: str,
    region_name: str,
) -> bool:
    """Uses Bedrock Converse to check whether an untargeted freeform question is recipe-relevant."""
    client = _extract_mod._get_bedrock_client(region_name)
    user_prompt = (
        f"Recipe: {recipe_title}\n"
        f"Ingredients: {', '.join(ingredient_names[:15])}\n"
        f"Question: {question_text}"
    )
    resp = client.converse(
        modelId=model_id,
        system=[{"text": _LLM_FILTER_PROMPT}],
        messages=[{"role": "user", "content": [{"text": user_prompt}]}],
        inferenceConfig={"temperature": 0.0, "maxTokens": 80},
    )
    blocks = resp.get("output", {}).get("message", {}).get("content", [])
    content = "\n".join(
        b["text"] for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str)
    )
    parsed: dict[str, Any] = json.loads(extract_json_object(content or "{}"))
    return bool(parsed.get("relevant", True))


def filter_relevant_questions(
    recipe: Recipe,
    use_llm: bool = False,
    model_id: Optional[str] = None,
    llm_check_fn: Optional[Callable[[str, str, list[str]], bool]] = None,
    provider: Optional[str] = None,
    region_name: str = DEFAULT_REGION,
) -> tuple[Recipe, list[dict[str, str]]]:
    """
    Checks every follow-up question for relevance and removes non-questions,
    engagement/subscribe chatter, action-as-ingredient questions, and duplicates.
    Returns (updated_recipe, removed_records).
    """
    updated = recipe.model_copy(deep=True)
    kept: list[FollowUpQuestion] = []
    removed: list[dict[str, str]] = []
    seen_q_norms: list[str] = []
    seen_target_keys: set[tuple[str, int]] = set()
    seen_ing_bases: set[str] = set()
    ing_names = [i.name for i in updated.ingredients]

    active_provider = (provider or os.environ.get("MODEL_PROVIDER", "ollama")).strip().lower()
    active_model = model_id or (
        os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
        if active_provider == "bedrock"
        else os.environ.get("OLLAMA_MODEL", DEFAULT_FILTER_MODEL)
    )

    for q in updated.questions:
        drop_reason = _deterministic_drop_reason(
            q, updated, seen_q_norms, seen_target_keys, seen_ing_bases
        )
        if drop_reason is not None:
            removed.append({"question": q.text, "reason": drop_reason})
            continue

        # Run LLM check only on untargeted (freeform) questions to avoid dropping grounded verifier questions
        if q.targetType is None and (use_llm or llm_check_fn is not None):
            try:
                if llm_check_fn is not None:
                    is_rel = llm_check_fn(q.text, updated.title, ing_names)
                elif active_provider == "bedrock":
                    is_rel = _llm_is_relevant_bedrock(
                        q.text,
                        updated.title,
                        ing_names,
                        model_id=active_model,
                        region_name=region_name,
                    )
                else:
                    is_rel = _llm_is_relevant(
                        q.text, updated.title, ing_names, model_id=active_model
                    )
            except Exception as exc:
                logger.warning("Question relevance LLM skipped (%s)", type(exc).__name__)
                is_rel = True
            if not is_rel:
                removed.append({"question": q.text, "reason": "judged irrelevant to the recipe"})
                continue

        seen_q_norms.append(normalize_text(q.text))
        kept.append(q)

    # Re-index sequentially
    updated.questions = [
        q.model_copy(update={"id": f"q{idx + 1}"}) for idx, q in enumerate(kept)
    ]

    if updated.status == "NEEDS_ANSWERS":
        has_open_q = any(not q.answer for q in updated.questions)
        if not has_open_q:
            updated.status = "READY"

    return updated, removed
