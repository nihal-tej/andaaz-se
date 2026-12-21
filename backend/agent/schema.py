from __future__ import annotations

from decimal import Decimal
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

RecipeStatus = Literal[
    "UPLOADING",
    "TRANSCRIBING",
    "EXTRACTING",
    "NEEDS_ANSWERS",
    "READY",
    "FAILED",
]

ItemState = Literal["HEARD", "UNCLEAR", "FROM_FAMILY_ANSWER"]

_NULL_STRINGS = {
    "",
    "null",
    "none",
    "nil",
    "n/a",
    "na",
    "unknown",
    "unspecified",
    "not mentioned",
    "not specified",
}
_WS_RE = re.compile(r"\s+")


def _clean_text(value: Any) -> str:
    """Collapses internal whitespace and strips leading/trailing spaces."""
    if value is None:
        return ""
    return _WS_RE.sub(" ", str(value)).strip()


def _clean_optional_text(value: Any) -> Optional[str]:
    """Normalizes placeholder null-like strings (`'N/A'`, `'unknown'`, etc.) to `None`."""
    text = _clean_text(value)
    if text.lower() in _NULL_STRINGS:
        return None
    return text


def _coerce_list(value: Any) -> Any:
    """Converts LLM `null` lists into empty lists instead of failing validation."""
    if value is None:
        return []
    return value


def _coerce_bool(value: Any, *, default: bool = True) -> bool:
    """Coerces null or string booleans from small LLMs without failing structured output."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = _clean_text(value).lower()
    if text in _NULL_STRINGS:
        return default
    if text in {"false", "no", "n", "0"}:
        return False
    if text in {"true", "yes", "y", "1"}:
        return True
    return default


def _coerce_optional_int(value: Any) -> Optional[int]:
    """Safely coerces LLM segmentId values (e.g. null, '2', '[segmentId=2]') without crashing validation."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    text = _clean_text(value)
    if text.lower() in _NULL_STRINGS:
        return None
    match = re.search(r"-?\d+", text)
    return int(match.group(0)) if match else None


def _coerce_start_str(value: Any) -> str:
    """Normalizes timestamps to a clean string so DynamoDB never sees a Python float."""
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    if isinstance(value, (int, float)):
        return f"{value:g}"
    text = _clean_text(value)
    return text or "0.0"


def _to_dynamodb_safe(obj: Any) -> Any:
    """Recursively guarantees no raw Python floats enter DynamoDB."""
    if isinstance(obj, float):
        return Decimal(str(obj))
    if isinstance(obj, list):
        return [_to_dynamodb_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dynamodb_safe(v) for k, v in obj.items()}
    return obj


def _from_dynamodb_decimals(obj: Any) -> Any:
    """Recursively converts boto3 DynamoDB Decimal values back to int/float."""
    if isinstance(obj, Decimal):
        return int(obj) if obj % 1 == 0 else float(obj)
    if isinstance(obj, list):
        return [_from_dynamodb_decimals(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _from_dynamodb_decimals(v) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# Untrusted LLM draft models (intentionally exclude `start` timestamps)
# ---------------------------------------------------------------------------

class DraftIngredient(BaseModel):
    """Unverified ingredient extracted by the LLM (intentionally excludes timestamps)."""
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="Concise ingredient name in English.")
    quantity: Optional[str] = Field(
        default=None,
        description="Exact spoken amount and unit in English only if explicitly stated; otherwise null.",
    )
    heardAs: str = Field(
        description="Shortest exact verbatim phrase from the segment mentioning this ingredient in the original language."
    )
    segmentId: Optional[int] = Field(
        default=None,
        description="Exact integer ID of the audio_segment containing this quote.",
    )

    @field_validator("name", "heardAs", mode="before")
    @classmethod
    def _strip_required(cls, v: Any) -> str:
        return _clean_text(v)

    @field_validator("quantity", mode="before")
    @classmethod
    def _normalize_quantity(cls, v: Any) -> Optional[str]:
        return _clean_optional_text(v)

    @field_validator("segmentId", mode="before")
    @classmethod
    def _normalize_segment_id(cls, v: Any) -> Optional[int]:
        return _coerce_optional_int(v)


class DraftStep(BaseModel):
    """Unverified cooking step extracted by the LLM (intentionally excludes timestamps)."""
    model_config = ConfigDict(extra="ignore")

    text: str = Field(description="Clear, beginner-friendly cooking step in English.")
    quote: str = Field(
        description="Exact verbatim quote from the transcript segment supporting this step in the original language."
    )
    segmentId: Optional[int] = Field(
        default=None,
        description="Exact integer ID of the audio_segment containing this quote.",
    )
    cue: Optional[str] = Field(
        default=None,
        description="Visual, smell, or sound cue ONLY if explicitly spoken in this segment; otherwise null.",
    )

    @field_validator("text", "quote", mode="before")
    @classmethod
    def _strip_required(cls, v: Any) -> str:
        return _clean_text(v)

    @field_validator("cue", mode="before")
    @classmethod
    def _normalize_cue(cls, v: Any) -> Optional[str]:
        return _clean_optional_text(v)

    @field_validator("segmentId", mode="before")
    @classmethod
    def _normalize_segment_id(cls, v: Any) -> Optional[int]:
        return _coerce_optional_int(v)


class DraftQuestion(BaseModel):
    """Optional clarifying question emitted by the extraction LLM."""
    model_config = ConfigDict(extra="ignore")

    text: str = Field(
        description="Short, friendly question for the cook about a vague or missing detail."
    )
    relatedItem: Optional[str] = Field(
        default=None,
        description="Optional ingredient name or step keyword this question refers to.",
    )

    @field_validator("text", mode="before")
    @classmethod
    def _strip_text(cls, v: Any) -> str:
        return _clean_text(v)

    @field_validator("relatedItem", mode="before")
    @classmethod
    def _normalize_related(cls, v: Any) -> Optional[str]:
        return _clean_optional_text(v)


class DraftRecipe(BaseModel):
    """Untrusted LLM output container validated and timestamp-grounded by `verify_draft`."""
    model_config = ConfigDict(extra="ignore")

    title: str = Field(
        default="Untitled Recipe",
        description="Dish name explicitly spoken in the transcript, or 'Untitled Recipe' if unnamed.",
    )
    isCookingAudio: bool = Field(
        default=True,
        description="Set false if the transcript does not describe cooking or a recipe.",
    )
    ingredients: list[DraftIngredient] = Field(default_factory=list)
    steps: list[DraftStep] = Field(default_factory=list)
    questions: list[DraftQuestion] = Field(default_factory=list)

    @field_validator("title", mode="before")
    @classmethod
    def _normalize_title(cls, v: Any) -> str:
        return _clean_optional_text(v) or "Untitled Recipe"

    @field_validator("isCookingAudio", mode="before")
    @classmethod
    def _normalize_is_cooking(cls, v: Any) -> bool:
        return _coerce_bool(v, default=True)

    @field_validator("ingredients", "steps", "questions", mode="before")
    @classmethod
    def _normalize_lists(cls, v: Any) -> Any:
        return _coerce_list(v)


# ---------------------------------------------------------------------------
# Verified models persisted in DynamoDB and returned by GET /recipes/{id}
# ---------------------------------------------------------------------------

class VisualEvidence(BaseModel):
    """Grounded visual/gesture observation linked to an extracted video frame."""

    model_config = ConfigDict(extra="ignore")

    frameTime: str
    gesture: Optional[str] = None
    observation: Optional[str] = None
    frameUrl: Optional[str] = None

    @field_validator("frameTime", mode="before")
    @classmethod
    def _normalize_frame_time(cls, v: Any) -> str:
        return _coerce_start_str(v)

    @field_validator("gesture", "observation", "frameUrl", mode="before")
    @classmethod
    def _normalize_optional(cls, v: Any) -> Optional[str]:
        return _clean_optional_text(v)


class Ingredient(BaseModel):
    """Verified ingredient bound to a real transcript quote and start timestamp."""
    model_config = ConfigDict(extra="ignore")

    name: str
    quantity: Optional[str] = None
    heardAs: str
    segmentId: int = Field(ge=0)
    start: str  # Stored as string to avoid DynamoDB float serialization issues
    state: ItemState = "HEARD"
    visualEvidence: Optional[VisualEvidence] = None

    @field_validator("name", "heardAs", mode="before")
    @classmethod
    def _strip_required(cls, v: Any) -> str:
        return _clean_text(v)

    @field_validator("quantity", mode="before")
    @classmethod
    def _normalize_quantity(cls, v: Any) -> Optional[str]:
        return _clean_optional_text(v)

    @field_validator("start", mode="before")
    @classmethod
    def _normalize_start(cls, v: Any) -> str:
        return _coerce_start_str(v)


class Step(BaseModel):
    """Verified cooking step bound to a verbatim quote and start timestamp."""
    model_config = ConfigDict(extra="ignore")

    text: str
    quote: str
    segmentId: int = Field(ge=0)
    start: str
    state: ItemState = "HEARD"
    cue: Optional[str] = None
    visualEvidence: Optional[VisualEvidence] = None

    @field_validator("text", "quote", mode="before")
    @classmethod
    def _strip_required(cls, v: Any) -> str:
        return _clean_text(v)

    @field_validator("cue", mode="before")
    @classmethod
    def _normalize_cue(cls, v: Any) -> Optional[str]:
        return _clean_optional_text(v)

    @field_validator("start", mode="before")
    @classmethod
    def _normalize_start(cls, v: Any) -> str:
        return _coerce_start_str(v)


class FollowUpQuestion(BaseModel):
    """Actionable question for the cook linked to an ingredient, step, or blocked item."""
    model_config = ConfigDict(extra="ignore")

    id: str
    text: str
    answer: Optional[str] = None
    targetType: Optional[Literal["ingredient", "step"]] = None
    targetIndex: Optional[int] = Field(default=None, ge=0)

    @field_validator("id", "text", mode="before")
    @classmethod
    def _strip_required(cls, v: Any) -> str:
        return _clean_text(v)

    @field_validator("answer", mode="before")
    @classmethod
    def _normalize_answer(cls, v: Any) -> Optional[str]:
        return _clean_optional_text(v)


class BlockedItem(BaseModel):
    """An extracted item rejected by the deterministic grounding checker."""

    model_config = ConfigDict(extra="ignore")

    itemType: Literal["ingredient", "step"]
    name: str
    reason: str
    quote: Optional[str] = None
    segmentId: Optional[int] = None

    @field_validator("name", "reason", mode="before")
    @classmethod
    def _strip_required(cls, v: Any) -> str:
        return _clean_text(v)

    @field_validator("quote", mode="before")
    @classmethod
    def _normalize_quote(cls, v: Any) -> Optional[str]:
        return _clean_optional_text(v)


class AnswerSubmission(BaseModel):
    """Payload contract for POST /recipes/{id}/answers."""

    model_config = ConfigDict(extra="ignore")

    questionId: str = Field(min_length=1)
    answer: str = Field(min_length=1, max_length=200)

    @field_validator("questionId", "answer", mode="before")
    @classmethod
    def _strip_required(cls, v: Any) -> str:
        return _clean_text(v)


class Recipe(BaseModel):
    """Canonical recipe record stored in DynamoDB / local JSON and returned by API endpoints."""
    model_config = ConfigDict(extra="ignore")

    recipeId: str
    status: RecipeStatus
    title: str
    audioKey: str
    ingredients: list[Ingredient] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    questions: list[FollowUpQuestion] = Field(default_factory=list)
    blocked: list[BlockedItem] = Field(default_factory=list)
    removedQuestions: list[dict[str, str]] = Field(default_factory=list)
    curatedRecipe: Optional[dict[str, Any]] = None
    language: Optional[str] = None
    languageLabel: Optional[str] = None
    ownerUsername: Optional[str] = None
    ownerName: Optional[str] = None
    errorMessage: Optional[str] = None

    @field_validator("recipeId", "audioKey", mode="before")
    @classmethod
    def _strip_keys(cls, v: Any) -> str:
        return _clean_text(v)

    @field_validator("title", mode="before")
    @classmethod
    def _normalize_title(cls, v: Any) -> str:
        return _clean_optional_text(v) or "Untitled Recipe"

    @field_validator("errorMessage", mode="before")
    @classmethod
    def _normalize_error(cls, v: Any) -> Optional[str]:
        return _clean_optional_text(v)

    @field_validator("ingredients", "steps", "questions", "blocked", "removedQuestions", mode="before")
    @classmethod
    def _normalize_lists(cls, v: Any) -> Any:
        return _coerce_list(v)

    def to_dynamodb_item(self) -> dict[str, Any]:
        """Returns a pure JSON/DynamoDB-safe dict (no Python floats)."""
        return _to_dynamodb_safe(self.model_dump(mode="json"))

    @classmethod
    def from_dynamodb_item(cls, item: dict[str, Any]) -> Recipe:
        """Hydrates a Recipe safely from a boto3 DynamoDB get_item() response."""
        return cls.model_validate(_from_dynamodb_decimals(item))