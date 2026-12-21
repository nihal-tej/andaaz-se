from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.schema import (
    DraftRecipe,
    FollowUpQuestion,
    Ingredient,
    ItemState,
    Recipe,
    Step,
)

# ---------------------------------------------------------------------------
# Multilingual lexicons (English, Hindi/Hinglish, Telugu/Tenglish)
# ---------------------------------------------------------------------------

NUMBER_WORDS: dict[str, float] = {
    # English
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0,
    "five": 5.0, "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0,
    "ten": 10.0, "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0,
    "fourteen": 14.0, "fifteen": 15.0, "sixteen": 16.0, "seventeen": 17.0,
    "eighteen": 18.0, "nineteen": 19.0, "twenty": 20.0, "thirty": 30.0,
    "forty": 40.0, "fifty": 50.0, "sixty": 60.0, "seventy": 70.0,
    "eighty": 80.0, "ninety": 90.0, "hundred": 100.0, "thousand": 1000.0,
    "half": 0.5, "quarter": 0.25, "couple": 2.0, "dozen": 12.0,
    # Hindi / Hinglish (Latin)
    "ek": 1.0, "do": 2.0, "teen": 3.0, "tin": 3.0, "char": 4.0, "chaar": 4.0,
    "paanch": 5.0, "panch": 5.0, "chhe": 6.0, "che": 6.0, "cheh": 6.0,
    "saat": 7.0, "sat": 7.0, "aath": 8.0, "ath": 8.0, "nau": 9.0,
    "das": 10.0, "gyarah": 11.0, "barah": 12.0, "pandrah": 15.0,
    "bees": 20.0, "pachis": 25.0, "pachees": 25.0, "tees": 30.0,
    "chaalis": 40.0, "chalis": 40.0, "pachaas": 50.0, "pachas": 50.0,
    "sau": 100.0, "hazaar": 1000.0, "hazar": 1000.0,
    "aadha": 0.5, "adha": 0.5, "aadhi": 0.5, "adhi": 0.5,
    "paav": 0.25, "pao": 0.25, "pauna": 0.75, "sawa": 1.25,
    "dedh": 1.5, "dhai": 2.5, "dhaai": 2.5,
    # Hindi (Devanagari)
    "एक": 1.0, "दो": 2.0, "तीन": 3.0, "चार": 4.0, "पांच": 5.0, "पाँच": 5.0,
    "छह": 6.0, "सात": 7.0, "आठ": 8.0, "नौ": 9.0, "दस": 10.0,
    "पंद्रह": 15.0, "बीस": 20.0, "पच्चीस": 25.0, "तीस": 30.0, "पचास": 50.0,
    "सौ": 100.0, "आधा": 0.5, "आधी": 0.5, "पाव": 0.25, "डेढ़": 1.5, "ढाई": 2.5,
    # Telugu / Tenglish (Latin)
    "oka": 1.0, "okati": 1.0, "rendu": 2.0, "moodu": 3.0, "mudu": 3.0,
    "naalugu": 4.0, "nalugu": 4.0, "aidu": 5.0, "ayidu": 5.0,
    "aaru": 6.0, "aru": 6.0, "edu": 7.0, "yedu": 7.0, "enimidi": 8.0,
    "tommidi": 9.0, "padi": 10.0, "padhi": 10.0, "padhihenu": 15.0,
    "iravai": 20.0, "muppai": 30.0, "nalabhai": 40.0, "yabhai": 50.0,
    "vandha": 100.0, "vanda": 100.0, "vandhalu": 100.0, "vandalu": 100.0,
    "ara": 0.5, "paavu": 0.25, "muppaavu": 0.75,
    "okatinnara": 1.5, "rendunnara": 2.5,
    # Telugu script
    "ఒక": 1.0, "ఒకటి": 1.0, "రెండు": 2.0, "మూడు": 3.0, "నాలుగు": 4.0,
    "ఐదు": 5.0, "ఆరు": 6.0, "ఏడు": 7.0, "ఎనిమిది": 8.0, "తొమ్మిది": 9.0,
    "పది": 10.0, "ఇరవై": 20.0, "వంద": 100.0, "అర": 0.5, "పావు": 0.25,
}

HUNDRED_WORDS = {"hundred", "sau", "सौ", "vandha", "vanda", "vandhalu", "vandalu", "వంద"}
THOUSAND_WORDS = {"thousand", "hazaar", "hazar", "हजार", "हज़ार"}
SAADE_WORDS = {"saade", "sade", "साढ़े"}
PAUNE_WORDS = {"paune", "pone", "पौने"}
SAWA_PREFIX_WORDS = {"sawa", "sava", "सवा"}
TENS_VALUES = {20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0}

UNICODE_FRACTIONS: dict[str, float] = {
    "½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 0.333, "⅔": 0.667,
}

# Maps language variants -> canonical unit bucket for cross-lingual matching
UNIT_CANONICAL: dict[str, str] = {
    # Volume / spoons / bowls
    "tsp": "spoon", "teaspoon": "spoon", "teaspoons": "spoon",
    "tbsp": "spoon", "tablespoon": "spoon", "tablespoons": "spoon",
    "spoon": "spoon", "spoons": "spoon", "spoonful": "spoon", "spoonfuls": "spoon",
    "chammach": "spoon", "chamach": "spoon", "चम्मच": "spoon",
    "cup": "cup", "cups": "cup", "katori": "cup", "katoris": "cup",
    "कटोरी": "cup", "ginne": "cup", "గిన్నె": "cup", "bowl": "cup", "bowls": "cup",
    "glass": "glass", "glasses": "glass", "gilaas": "glass", "गिलास": "glass",
    "ml": "ml", "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "liter": "liter", "liters": "liter", "litre": "liter", "litres": "liter", "लीटर": "liter",
    # Weight
    "gm": "gram", "gms": "gram", "gram": "gram", "grams": "gram", "ग्राम": "gram",
    "kg": "kg", "kgs": "kg", "kilo": "kg", "kilos": "kg", "kilogram": "kg", "kilograms": "kg", "किलो": "kg",
    "oz": "oz", "ounce": "oz", "ounces": "oz", "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    # Informal / piece counts
    "pinch": "pinch", "pinches": "pinch", "chutki": "pinch", "चुटकी": "pinch",
    "chitikedu": "pinch", "చిటికెడు": "pinch", "dash": "pinch",
    "handful": "handful", "mutthi": "handful", "मुट्ठी": "handful", "cheyyi": "handful",
    "clove": "piece", "cloves": "piece", "pod": "piece", "pods": "piece",
    "piece": "piece", "pieces": "piece", "slice": "piece", "slices": "piece",
    "tukda": "piece", "mukka": "piece",
    "inch": "inch", "inches": "inch", "leaf": "leaf", "leaves": "leaf",
    "patta": "leaf", "patte": "leaf", "sprig": "sprig", "sprigs": "sprig",
    # Time & pressure-cooker counts
    "sec": "second", "secs": "second", "second": "second", "seconds": "second",
    "min": "minute", "mins": "minute", "minute": "minute", "minutes": "minute",
    "nimisham": "minute", "nimishalu": "minute", "నిమిషాలు": "minute", "मिनट": "minute",
    "hr": "hour", "hrs": "hour", "hour": "hour", "hours": "hour",
    "ghanta": "hour", "ghante": "hour", "घंटा": "hour", "ganta": "hour", "గంట": "hour",
    "whistle": "whistle", "whistles": "whistle", "seeti": "whistle", "siti": "whistle",
    "सीटी": "whistle", "విజిల్": "whistle",
    # Temperature
    "degree": "temp", "degrees": "temp", "celsius": "temp", "fahrenheit": "temp",
}

# Single-letter units only accepted when attached to or right after a number (e.g. "10g", "10 g", "180c")
NUMERIC_ADJACENT_UNITS: dict[str, str] = {
    "g": "gram",
    "l": "liter",
    "c": "temp",
    "f": "temp",
}

# Safe exact unit conversions allowed between spoken quote and English item
UNIT_CONVERSIONS: dict[str, list[tuple[str, float]]] = {
    "kg": [("gram", 1000.0)],
    "gram": [("kg", 0.001)],
    "liter": [("ml", 1000.0)],
    "ml": [("liter", 0.001)],
    "hour": [("minute", 60.0)],
    "minute": [("hour", 1.0 / 60.0), ("second", 60.0)],
    "second": [("minute", 1.0 / 60.0)],
}

# Vague quantity or timing cues that MUST trigger UNCLEAR + a follow-up question
VAGUE_PHRASES: tuple[str, ...] = (
    # English
    "to taste", "as needed", "as required", "some", "a little", "little bit",
    "a bit", "few", "handful", "pinch", "dash", "splash", "enough", "roughly",
    "approximately", "around", "about", "good amount", "generous",
    "until it looks right", "till it looks right", "till done", "until done",
    # Hindi / Hinglish
    "thoda sa", "thodi si", "thoda", "thodi", "thode", "zara sa", "jara sa",
    "andaaz se", "andaaze se", "andaz se", "andaze se", "hisaab se", "hisab se",
    "swaad anusar", "swad anusar", "zaroorat ke hisaab se", "kam zyada",
    "halka sa", "bas itna", "thoda bahut", "kuch", "mutthi bhar", "chutki bhar",
    "थोड़ा सा", "थोड़ा", "थोड़ी सी", "थोड़ी", "अंदाज़ से", "अंदाजे से", "स्वाद अनुसार", "ज़रा सा",
    # Telugu / Tenglish
    "koncham", "konchem", "koddi", "koddiga", "taginantha", "taginanta",
    "ruchi ki saripada", "ruchiki saripada", "saripada", "andaazuga",
    "andajuga", "kaasta", "kasta", "chitikedu",
    "కొంచెం", "కొద్దిగా", "తగినంత", "రుచికి సరిపడా", "చిటికెడు",
)

# Digit translation for Devanagari & Telugu numerals -> ASCII digits
INDIC_DIGITS = str.maketrans("०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯", "01234567890123456789")

PUNCT_RE = re.compile(r"[^\w\s/\.-]", flags=re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")
STEP_PREFIX_RE = re.compile(r"^\s*(?:step\s*)?\d+\s*[\.\):\-]\s*", flags=re.IGNORECASE)
SENTENCE_END_PUNCT = {".", "?", "!", "।"}


# ---------------------------------------------------------------------------
# Parsed Transcribe structures & verification result
# ---------------------------------------------------------------------------

@dataclass
class TranscriptSegment:
    """Normalized speech segment with word-level confidences and optional VLM notes."""
    id: int
    start_time: str
    end_time: str
    transcript: str
    word_confidences: list[tuple[str, float]] = field(default_factory=list)
    visual_note: str = ""


@dataclass
class RejectedItem:
    """Draft ingredient or step rejected during deterministic grounding verification."""
    item_type: str  # "ingredient" or "step"
    raw_item: dict[str, Any]
    reason: str


@dataclass
class VerificationStats:
    """Counters summarizing how many hallucinations or uncertainties the verifier caught."""
    total_ingredients: int = 0
    total_steps: int = 0
    rejected_items: int = 0
    blocked_quantities: int = 0
    vague_flagged: int = 0
    low_confidence_flagged: int = 0


@dataclass
class VerificationResult:
    """Combined output of `verify_draft`: verified `Recipe`, rejected items, and stats."""
    recipe: Recipe
    rejected: list[RejectedItem] = field(default_factory=list)
    stats: VerificationStats = field(default_factory=VerificationStats)


# ---------------------------------------------------------------------------
# Transcribe JSON parsing
# ---------------------------------------------------------------------------

def _extract_item_word_conf(item: dict[str, Any]) -> Optional[tuple[Optional[float], str, float]]:
    """Extracts `(start_time, word, confidence)` from a Transcribe `pronunciation` item."""
    if item.get("type") != "pronunciation":
        return None
    alts = item.get("alternatives") or []
    if not alts:
        return None
    content = str(alts[0].get("content", "")).strip()
    if not content:
        return None
    try:
        conf = float(alts[0].get("confidence", 1.0))
    except (TypeError, ValueError):
        conf = 1.0
    start_val: Optional[float] = None
    if item.get("start_time") is not None:
        try:
            start_val = float(item["start_time"])
        except (TypeError, ValueError):
            start_val = None
    return start_val, content, conf


def _synthesize_segments_from_items(raw_items: list[dict[str, Any]]) -> list[TranscriptSegment]:
    """
    Fallback when Amazon Transcribe output omits `results.audio_segments`
    (e.g., very short clips or custom transcription jobs).
    Groups `results.items` by sentence punctuation, >1.5s pauses, or ~25 words.
    """
    segments: list[TranscriptSegment] = []
    tokens: list[str] = []
    word_confs: list[tuple[str, float]] = []
    seg_start: Optional[str] = None
    seg_end: str = "0.0"
    last_end_float: Optional[float] = None

    def flush() -> None:
        nonlocal tokens, word_confs, seg_start, seg_end
        text = " ".join(tokens).strip()
        if text:
            segments.append(
                TranscriptSegment(
                    id=len(segments),
                    start_time=seg_start or "0.0",
                    end_time=seg_end or seg_start or "0.0",
                    transcript=text,
                    word_confidences=list(word_confs),
                )
            )
        tokens = []
        word_confs = []
        seg_start = None
        seg_end = "0.0"

    for item in raw_items:
        item_type = item.get("type")
        alts = item.get("alternatives") or []
        if not alts:
            continue
        content = str(alts[0].get("content", "")).strip()
        if not content:
            continue

        if item_type == "punctuation":
            if tokens:
                tokens[-1] = f"{tokens[-1]}{content}"
            if content in SENTENCE_END_PUNCT:
                flush()
            continue

        if item_type != "pronunciation":
            continue

        start_str = str(item.get("start_time", "0.0"))
        end_str = str(item.get("end_time", start_str))
        try:
            start_f = float(start_str)
            end_f = float(end_str)
        except ValueError:
            start_f, end_f = 0.0, 0.0

        if tokens and last_end_float is not None and (start_f - last_end_float) > 1.5:
            flush()

        if seg_start is None:
            seg_start = start_str
        seg_end = end_str
        last_end_float = end_f

        parsed = _extract_item_word_conf(item)
        if parsed is not None:
            tokens.append(parsed[1])
            word_confs.append((parsed[1], parsed[2]))

        if len(tokens) >= 25:
            flush()

    flush()
    return segments


def parse_transcribe_json(transcribe_data: dict[str, Any]) -> list[TranscriptSegment]:
    """
    Normalizes Amazon Transcribe JSON (`results.audio_segments` + `results.items`)
    into TranscriptSegment objects with word-level confidences attached.
    Also accepts simplified `{"audio_segments": [...]}` dicts for unit testing.
    """
    if not isinstance(transcribe_data, dict):
        return []

    results = transcribe_data.get("results", transcribe_data)
    if not isinstance(results, dict):
        return []

    raw_segments = results.get("audio_segments") or []
    raw_items = results.get("items") or []

    # Fallback 1: no audio_segments, synthesize from results.items
    if not raw_segments and raw_items:
        return _synthesize_segments_from_items(raw_items)

    # Fallback 2: raw transcript text only
    if not raw_segments and results.get("transcripts"):
        transcript_text = " ".join(
            str(t.get("transcript", "")).strip()
            for t in results["transcripts"]
            if isinstance(t, dict) and t.get("transcript")
        ).strip()
        if transcript_text:
            return [TranscriptSegment(id=0, start_time="0.0", end_time="0.0", transcript=transcript_text)]
        return []

    # Index timed pronunciation items for time-window slicing
    timed_words: list[tuple[float, str, float]] = []
    for item in raw_items:
        parsed = _extract_item_word_conf(item)
        if parsed is not None and parsed[0] is not None:
            timed_words.append((parsed[0], parsed[1], parsed[2]))

    segments: list[TranscriptSegment] = []
    for idx, seg in enumerate(raw_segments):
        if not isinstance(seg, dict):
            continue
        try:
            seg_id = int(seg.get("id", idx))
        except (TypeError, ValueError):
            seg_id = idx

        start_str = str(seg.get("start_time", "0.0")).strip() or "0.0"
        end_str = str(seg.get("end_time", start_str)).strip() or start_str
        text = str(seg.get("transcript", "")).strip()
        if not text:
            continue

        try:
            seg_start = float(start_str)
            seg_end = float(end_str)
        except ValueError:
            seg_start, seg_end = 0.0, 0.0

        # Priority 1: pre-attached word_confidences (unit tests)
        if "word_confidences" in seg and isinstance(seg["word_confidences"], list):
            word_confs = [(str(w), float(c)) for w, c in seg["word_confidences"]]
        # Priority 2: native Amazon Transcribe audio_segments[].items index references
        elif isinstance(seg.get("items"), list) and raw_items:
            word_confs = []
            for item_idx in seg["items"]:
                if isinstance(item_idx, int) and 0 <= item_idx < len(raw_items):
                    parsed = _extract_item_word_conf(raw_items[item_idx])
                    if parsed is not None:
                        word_confs.append((parsed[1], parsed[2]))
        # Priority 3: timestamp window slicing against results.items
        else:
            word_confs = [
                (w, c)
                for t, w, c in timed_words
                if (seg_start - 0.05) <= t <= (seg_end + 0.05)
            ]

        segments.append(
            TranscriptSegment(
                id=seg_id,
                start_time=start_str,
                end_time=end_str,
                transcript=text,
                word_confidences=word_confs,
                visual_note=str(seg.get("visual_note") or "").strip(),
            )
        )

    return segments


# ---------------------------------------------------------------------------
# Text normalization & deterministic check helpers
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Normalizes Unicode NFC, converts Indic digits to ASCII, lowercases, and strips punctuation."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.translate(INDIC_DIGITS).lower()
    text = PUNCT_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def quote_matches_segment(quote: str, segment_text: str, threshold: float = 0.72) -> bool:
    """
    Verifies that `quote` actually appears in `segment_text`.
    Checks normalized substring first, then a sliding-window fuzzy match
    so minor punctuation or Transcribe spelling quirks do not cause false rejects.
    """
    norm_quote = normalize_text(quote)
    norm_seg = normalize_text(segment_text)

    if len(norm_quote) < 2 or not norm_seg:
        return False

    if norm_quote in norm_seg:
        return True

    q_words = norm_quote.split()
    s_words = norm_seg.split()
    if not q_words or not s_words:
        return False

    # Very short 1-word quotes (<4 chars) must match as an exact token
    if len(q_words) == 1 and len(norm_quote) < 4:
        return norm_quote in s_words

    best_ratio = 0.0
    min_w = max(1, len(q_words) - 2)
    max_w = min(len(s_words), len(q_words) + 2)

    for win_size in range(min_w, max_w + 1):
        for i in range(0, len(s_words) - win_size + 1):
            window = " ".join(s_words[i : i + win_size])
            ratio = difflib.SequenceMatcher(None, norm_quote, window).ratio()
            if ratio >= threshold:
                return True
            if ratio > best_ratio:
                best_ratio = ratio

    if len(q_words) >= len(s_words):
        return difflib.SequenceMatcher(None, norm_quote, norm_seg).ratio() >= threshold

    return best_ratio >= threshold


def _parse_numeric_token(tok: str) -> Optional[float]:
    """Parses a single ASCII numeric token or multilingual number word into a float."""
    if tok in NUMBER_WORDS:
        return NUMBER_WORDS[tok]
    if re.fullmatch(r"\d+(?:\.\d+)?", tok):
        return round(float(tok), 3)
    return None


def _extract_compound_word_numbers(tokens: list[str]) -> set[float]:
    """
    Combines common spoken compound numbers across English, Hindi/Hinglish, and Telugu:
      - "two hundred" / "do sau" / "rendu vandalu" -> 200
      - "twenty five" -> 25
      - "one and a half" / "two and a half" -> 1.5 / 2.5
      - "saade teen" -> 3.5, "paune do" -> 1.75, "sawa do" -> 2.25
    """
    values: set[float] = set()
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]

        # Hindi fractional prefixes: saade (N + 0.5), paune (N - 0.25), sawa (N + 0.25)
        if tok in SAADE_WORDS and i + 1 < n:
            nxt = _parse_numeric_token(tokens[i + 1])
            if nxt is not None and nxt >= 1.0:
                values.add(round(nxt + 0.5, 3))
                i += 2
                continue
        if tok in PAUNE_WORDS and i + 1 < n:
            nxt = _parse_numeric_token(tokens[i + 1])
            if nxt is not None and nxt >= 1.0:
                values.add(round(nxt - 0.25, 3))
                i += 2
                continue
        if tok in SAWA_PREFIX_WORDS and i + 1 < n:
            nxt = _parse_numeric_token(tokens[i + 1])
            if nxt is not None and nxt >= 1.0:
                values.add(round(nxt + 0.25, 3))
                i += 2
                continue

        # "one and a half" / "2 and a half" / "one and half"
        base = _parse_numeric_token(tok)
        if base is not None and base >= 1.0:
            if i + 3 < n and tokens[i + 1] == "and" and tokens[i + 2] == "a" and tokens[i + 3] in ("half", "quarter"):
                values.add(round(base + (0.5 if tokens[i + 3] == "half" else 0.25), 3))
                i += 4
                continue
            if i + 2 < n and tokens[i + 1] == "and" and tokens[i + 2] in ("half", "quarter"):
                values.add(round(base + (0.5 if tokens[i + 2] == "half" else 0.25), 3))
                i += 3
                continue

            # "two hundred [fifty]" / "do sau" / "rendu vandalu"
            if i + 1 < n and tokens[i + 1] in HUNDRED_WORDS and 1.0 <= base < 100.0:
                total = base * 100.0
                step = 2
                if i + 2 < n and tokens[i + 2] == "and" and i + 3 < n:
                    rem = _parse_numeric_token(tokens[i + 3])
                    if rem is not None and rem < 100.0:
                        total += rem
                        step = 4
                elif i + 2 < n:
                    rem = _parse_numeric_token(tokens[i + 2])
                    if rem is not None and rem < 100.0:
                        total += rem
                        step = 3
                values.add(round(total, 3))
                i += step
                continue

            # "one thousand" / "ek hazaar"
            if i + 1 < n and tokens[i + 1] in THOUSAND_WORDS and 1.0 <= base < 1000.0:
                values.add(round(base * 1000.0, 3))
                i += 2
                continue

            # "twenty five" / "thirty two"
            if base in TENS_VALUES and i + 1 < n:
                nxt = _parse_numeric_token(tokens[i + 1])
                if nxt is not None and 1.0 <= nxt < 10.0:
                    values.add(round(base + nxt, 3))
                    i += 2
                    continue

        if tok in NUMBER_WORDS:
            values.add(NUMBER_WORDS[tok])
        i += 1

    return values


def extract_numbers_and_units(text: str) -> tuple[set[float], set[str]]:
    """
    Extracts canonical numeric values and unit buckets across English,
    Hindi/Hinglish, and Telugu/Tenglish.
    Example: 'do cup doodh' -> ({2.0}, {'cup'})
             '2 cups milk'  -> ({2.0}, {'cup'})
    """
    norm = normalize_text(text)
    numbers: set[float] = set()
    units: set[str] = set()

    if not norm:
        return numbers, units

    # 1. Unicode fractions (e.g. ½)
    for sym, val in UNICODE_FRACTIONS.items():
        if sym in text:
            numbers.add(val)

    # 2. Mixed fractions like "1 1/2"
    consumed_spans: list[tuple[int, int]] = []
    for m in re.finditer(r"(?<!\S)(\d+)\s+(\d+)\s*/\s*(\d+)(?!\S)", norm):
        whole, num, den = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if den != 0:
            numbers.add(round(whole + (num / den), 3))
            consumed_spans.append(m.span())

    # 3. Simple fractions like "1/2"
    for m in re.finditer(r"(?<!\S)(\d+)\s*/\s*(\d+)(?!\S)", norm):
        if any(s <= m.start() and m.end() <= e for s, e in consumed_spans):
            continue
        num, den = int(m.group(1)), int(m.group(2))
        if den != 0:
            numbers.add(round(num / den, 3))
            consumed_spans.append(m.span())

    # 4. Numeric ranges like "15-20" or "2-3"
    for m in re.finditer(r"(?<!\S)(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)(?!\S)", norm):
        numbers.add(round(float(m.group(1)), 3))
        numbers.add(round(float(m.group(2)), 3))
        consumed_spans.append(m.span())

    # 5. Plain numbers and attached units like "200g", "15min", "180c", "2.5"
    for m in re.finditer(r"(?<![\w/])(\d+(?:\.\d+)?)([a-zA-Z]*)", norm):
        if any(s <= m.start() and m.end() <= e for s, e in consumed_spans):
            continue
        numbers.add(round(float(m.group(1)), 3))
        suffix = m.group(2).lower()
        if suffix in UNIT_CANONICAL:
            units.add(UNIT_CANONICAL[suffix])
        elif suffix in NUMERIC_ADJACENT_UNITS:
            units.add(NUMERIC_ADJACENT_UNITS[suffix])

    # 6. Compound & single word numbers + units (safe for Indic combining marks)
    tokens = norm.replace("-", " ").split()
    numbers.update(_extract_compound_word_numbers(tokens))

    for i, tok in enumerate(tokens):
        if tok in UNIT_CANONICAL:
            units.add(UNIT_CANONICAL[tok])
            if i > 0 and tokens[i - 1] in ("a", "an"):
                numbers.add(1.0)
        elif tok in NUMERIC_ADJACENT_UNITS and i > 0:
            prev = tokens[i - 1]
            if _parse_numeric_token(prev) is not None or "/" in prev:
                units.add(NUMERIC_ADJACENT_UNITS[tok])

    # Explicit degree symbol implies temperature unit
    if "°" in text:
        units.add("temp")

    return numbers, units


def _expand_quote_equivalences(
    quote_nums: set[float],
    quote_units: set[str],
) -> tuple[set[float], set[str]]:
    """
    Expands exact unit conversions supported by the quote so legitimate
    translations like 'aadha kilo' -> '500 g' or 'half hour' -> '30 minutes' pass.
    """
    expanded_nums = set(quote_nums)
    expanded_units = set(quote_units)

    for unit in list(quote_units):
        for target_unit, factor in UNIT_CONVERSIONS.get(unit, []):
            expanded_units.add(target_unit)
            for num in list(quote_nums):
                expanded_nums.add(round(num * factor, 3))

    return expanded_nums, expanded_units


def find_vague_phrases(text: str) -> list[str]:
    """
    Matches vague phrases using whitespace-aware boundaries so Indic scripts
    with vowel signs (matras) match reliably without partial-word collisions.
    """
    norm = normalize_text(text)
    if not norm:
        return []

    padded = f" {norm} "
    found: list[str] = []
    for phrase in VAGUE_PHRASES:
        norm_phrase = normalize_text(phrase)
        if norm_phrase and f" {norm_phrase} " in padded:
            found.append(phrase)
    return found


def has_low_confidence(
    quote: str,
    segment: TranscriptSegment,
    avg_threshold: float = 0.70,
    min_word_threshold: float = 0.50,
) -> bool:
    """
    Inspects Transcribe word-level confidences for words overlapping the quote.
    Tries exact token match first, then close spelling match (>=0.80),
    falling back to segment-level confidence only if transliteration prevented overlap.
    """
    if not segment.word_confidences:
        return False

    quote_tokens = [t for t in normalize_text(quote).split() if t]
    quote_token_set = set(quote_tokens)

    matched_confs = [
        conf
        for word, conf in segment.word_confidences
        if normalize_text(word) in quote_token_set
    ]

    if not matched_confs and quote_tokens:
        for word, conf in segment.word_confidences:
            nw = normalize_text(word)
            if len(nw) >= 3 and any(
                difflib.SequenceMatcher(None, nw, qt).ratio() >= 0.80
                for qt in quote_tokens
            ):
                matched_confs.append(conf)

    confs = matched_confs if matched_confs else [c for _, c in segment.word_confidences]
    if not confs:
        return False

    avg_conf = sum(confs) / len(confs)
    min_conf = min(confs)
    return avg_conf < avg_threshold or min_conf < min_word_threshold


def _ingredient_named_in_quote(name: str, heard_as: str) -> bool:
    """
    Deterministic check that an English-only ingredient name is actually mentioned
    in an English-only quote (catching invented ingredients like 'ginger' in 'Boil the water').
    Cross-lingual Hindi/Telugu quotes pass through to the semantic support judge so valid
    translations (e.g. 'milk' <- 'do cup doodh') are never falsely rejected.
    """
    norm_name = normalize_text(name)
    norm_quote = normalize_text(heard_as)
    if not norm_name or not norm_quote:
        return False
    # Allow cross-lingual quotes (non-ASCII Indic script or Hinglish/Tenglish tokens)
    if not heard_as.isascii() or not name.isascii():
        return True
    name_words = [w for w in norm_name.split() if len(w) >= 3]
    quote_words = [w for w in norm_quote.split() if w]
    if not name_words:
        return True
    # Direct substring or fuzzy token match
    for nw in name_words:
        if nw in norm_quote:
            return True
        for qw in quote_words:
            if len(qw) >= 3 and difflib.SequenceMatcher(None, nw, qw).ratio() >= 0.72:
                return True
    # Known bilingual kitchen aliases so 'doodh' supports 'milk', 'gajar' supports 'carrots', etc.
    _bilingual_aliases = {
        "milk": ("doodh", "dudh", "paalu"),
        "carrot": ("gajar",), "carrots": ("gajar",),
        "oil": ("tel", "nune", "noone"),
        "ghee": ("neyyi",),
        "salt": ("namak", "uppu"),
        "sugar": ("cheeni", "chini", "chakkera"),
        "water": ("paani", "pani", "neellu"),
        "turmeric": ("haldi", "pasupu"),
        "chilli": ("mirch", "mirchi", "karam", "kaaram"),
        "chili": ("mirch", "mirchi", "karam", "kaaram"),
        "cumin": ("jeera", "jeelakarra"),
        "cardamom": ("elaichi", "yelakulu"),
        "ginger": ("adrak", "allam"),
        "garlic": ("lahsun", "lehsun", "vellulli"),
        "onion": ("pyaaz", "pyaz", "ullipaya"),
        "onions": ("pyaaz", "pyaz", "ullipaya"),
        "tomato": ("tamatar", "tamata"),
        "tomatoes": ("tamatar", "tamata"),
        "rice": ("chawal", "biyyam"),
        "flour": ("atta", "aata", "maida", "besan", "pindi"),
        "curd": ("dahi", "perugu"), "yogurt": ("dahi", "perugu"),
        "coriander": ("dhaniya", "kothimeera"),
        "mustard": ("rai", "aavalu"),
        "potato": ("aloo", "bangaladumpa"),
    }
    quote_word_set = set(quote_words)
    for nw in name_words:
        if any(alias in quote_word_set for alias in _bilingual_aliases.get(nw, ())):
            return True
    # If the quote contains any non-English common filler words, defer to the support judge
    _indic_latin_markers = {
        "daalo", "dalo", "daal", "daalna", "mein", "aur", "par", "hai", "hain",
        "thoda", "thodi", "ek", "do", "teen", "aadha", "swaad", "swad", "anusar",
        "katori", "chammach", "chamach", "kadhai", "kadai", "pani", "paani",
        "koncham", "konchem", "veyandi", "veyyandi", "vesukondi", "koddiga",
        "taginantha", "taginanta", "rendu", "oka", "okati", "mukkalu", "koora",
        "pappu", "uppu", "nune", "neyyi", "karam", "pasupu", "doodh", "gajar",
        "namak", "haldi", "mirchi", "jeera", "adrak", "lahsun", "besan", "elaichi",
    }
    if quote_word_set & _indic_latin_markers:
        return True
    return False


def _numbers_and_units_grounded(item_text: str, quote_text: str) -> tuple[bool, list[str]]:
    """
    Checks that every number and unit asserted in `item_text` is supported by `quote_text`
    (allowing exact metric/time conversions such as 0.5 kg <-> 500 g).
    """
    item_nums, item_units = extract_numbers_and_units(item_text)
    if not item_nums and not item_units:
        return True, []

    quote_nums, quote_units = extract_numbers_and_units(quote_text)
    allowed_nums, allowed_units = _expand_quote_equivalences(quote_nums, quote_units)
    ungrounded: list[str] = []

    for num in sorted(item_nums):
        tol = max(0.02, abs(num) * 0.01)
        if not any(abs(num - qn) <= tol for qn in allowed_nums):
            ungrounded.append(f"{num:g}")

    for unit in sorted(item_units):
        if unit not in allowed_units:
            ungrounded.append(unit)

    return len(ungrounded) == 0, ungrounded


# ---------------------------------------------------------------------------
# Main verifier
# ---------------------------------------------------------------------------

def verify_draft(
    draft: DraftRecipe,
    segments: list[TranscriptSegment],
    recipe_id: str,
    audio_key: str,
) -> VerificationResult:
    """
    Applies all five deterministic grounding checks to an LLM draft recipe
    and binds every surviving item to the exact Transcribe start timestamp.
    """
    stats = VerificationStats(
        total_ingredients=len(draft.ingredients),
        total_steps=len(draft.steps),
    )

    # Edge case 1: silent / empty transcript
    if not segments:
        return VerificationResult(
            recipe=Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title="Untitled Recipe",
                audioKey=audio_key,
                errorMessage="No speech was detected in this recording. Try recording closer to the speaker.",
            ),
            stats=stats,
        )

    # Edge case 2: non-cooking audio
    if not draft.isCookingAudio or (not draft.ingredients and not draft.steps):
        return VerificationResult(
            recipe=Recipe(
                recipeId=recipe_id,
                status="FAILED",
                title=draft.title or "Untitled Recipe",
                audioKey=audio_key,
                errorMessage="This audio does not appear to contain cooking instructions or ingredients.",
            ),
            stats=stats,
        )

    segments_by_id = {seg.id: seg for seg in segments}
    verified_ingredients: list[Ingredient] = []
    verified_steps: list[Step] = []
    rejected: list[RejectedItem] = []

    questions: list[FollowUpQuestion] = []
    seen_questions: set[str] = set()
    seen_ingredients: set[tuple[str, int]] = set()
    seen_steps: set[tuple[str, int]] = set()

    def add_question(
        text: str,
        target_type: Optional[str] = None,
        target_index: Optional[int] = None,
    ) -> None:
        key = normalize_text(text)
        if not key or key in seen_questions:
            return
        seen_questions.add(key)
        questions.append(
            FollowUpQuestion(
                id=f"q{len(questions) + 1}",
                text=text.strip(),
                answer=None,
                targetType=target_type,  # type: ignore[arg-type]
                targetIndex=target_index,
            )
        )

    covered_vague_by_seg: dict[int, set[str]] = {}
    covered_low_conf_segs: set[int] = set()

    # --- Check ingredients ---
    for item in draft.ingredients:
        if not item.name.strip() or not item.heardAs.strip():
            rejected.append(
                RejectedItem(
                    item_type="ingredient",
                    raw_item=item.model_dump(),
                    reason="ingredient name or heardAs quote is empty",
                )
            )
            stats.rejected_items += 1
            continue

        seg = segments_by_id.get(item.segmentId) if item.segmentId is not None else None
        if seg is None:
            reason = (
                "segmentId is missing or null"
                if item.segmentId is None
                else f"segmentId {item.segmentId} does not exist in transcript"
            )
            rejected.append(
                RejectedItem(
                    item_type="ingredient",
                    raw_item=item.model_dump(),
                    reason=reason,
                )
            )
            stats.rejected_items += 1
            continue

        if not quote_matches_segment(item.heardAs, seg.transcript):
            rejected.append(
                RejectedItem(
                    item_type="ingredient",
                    raw_item=item.model_dump(),
                    reason=f"quote '{item.heardAs}' not found in segment {seg.id}",
                )
            )
            stats.rejected_items += 1
            continue

        if not _ingredient_named_in_quote(item.name, item.heardAs):
            rejected.append(
                RejectedItem(
                    item_type="ingredient",
                    raw_item=item.model_dump(),
                    reason=f"ingredient '{item.name}' not named in quote '{item.heardAs}'",
                )
            )
            stats.rejected_items += 1
            continue

        dedup_key = (normalize_text(item.name), seg.id)
        if dedup_key in seen_ingredients:
            continue
        seen_ingredients.add(dedup_key)

        state: ItemState = "HEARD"
        quantity = item.quantity
        target_idx = len(verified_ingredients)

        # Check 3: Numbers & units must exist in quote
        check_target = f"{quantity or ''} {item.name}".strip()
        grounded, _bad_tokens = _numbers_and_units_grounded(check_target, item.heardAs)
        if not grounded:
            quantity = None
            state = "UNCLEAR"
            stats.blocked_quantities += 1

        # Check 4: Vague phrases in quote
        vague_hits = find_vague_phrases(item.heardAs)
        if vague_hits:
            quantity = None
            state = "UNCLEAR"
            stats.vague_flagged += 1
            covered_vague_by_seg.setdefault(seg.id, set()).update(vague_hits)

        # Check 5: Low Transcribe confidence
        low_conf = has_low_confidence(item.heardAs, seg)
        if low_conf:
            state = "UNCLEAR"
            stats.low_confidence_flagged += 1
            covered_low_conf_segs.add(seg.id)

        if quantity is None and state == "HEARD":
            state = "UNCLEAR"

        # Emit at most ONE consolidated question per ingredient
        if low_conf and (vague_hits or not grounded or quantity is None):
            add_question(
                f"Audio was unclear for {item.name} ('{item.heardAs}'). Please replay and confirm the exact amount.",
                target_type="ingredient",
                target_index=target_idx,
            )
        elif low_conf:
            add_question(
                f"Audio was unclear for {item.name} ('{item.heardAs}'). Please replay and confirm.",
                target_type="ingredient",
                target_index=target_idx,
            )
        elif vague_hits:
            add_question(
                f"How much {item.name} do you mean by '{item.heardAs}'?",
                target_type="ingredient",
                target_index=target_idx,
            )
        elif not grounded:
            add_question(
                f"How much {item.name} is needed? (The exact amount wasn't clearly stated.)",
                target_type="ingredient",
                target_index=target_idx,
            )
        elif quantity is None:
            add_question(
                f"How much {item.name} should be used?",
                target_type="ingredient",
                target_index=target_idx,
            )

        verified_ingredients.append(
            Ingredient(
                name=item.name.strip(),
                quantity=quantity,
                heardAs=item.heardAs.strip(),
                segmentId=seg.id,
                start=seg.start_time,  # Strictly from Transcribe
                state=state,
            )
        )

    # --- Check steps ---
    for step in draft.steps:
        if not step.text.strip() or not step.quote.strip():
            rejected.append(
                RejectedItem(
                    item_type="step",
                    raw_item=step.model_dump(),
                    reason="step text or quote is empty",
                )
            )
            stats.rejected_items += 1
            continue

        seg = segments_by_id.get(step.segmentId) if step.segmentId is not None else None
        if seg is None:
            reason = (
                "segmentId is missing or null"
                if step.segmentId is None
                else f"segmentId {step.segmentId} does not exist in transcript"
            )
            rejected.append(
                RejectedItem(
                    item_type="step",
                    raw_item=step.model_dump(),
                    reason=reason,
                )
            )
            stats.rejected_items += 1
            continue

        if not quote_matches_segment(step.quote, seg.transcript):
            rejected.append(
                RejectedItem(
                    item_type="step",
                    raw_item=step.model_dump(),
                    reason=f"quote '{step.quote}' not found in segment {seg.id}",
                )
            )
            stats.rejected_items += 1
            continue

        step_text = STEP_PREFIX_RE.sub("", step.text.strip()).strip()
        dedup_key = (normalize_text(step_text), seg.id)
        if dedup_key in seen_steps:
            continue
        seen_steps.add(dedup_key)

        state = "HEARD"
        target_idx = len(verified_steps)
        cue = step.cue.strip() if step.cue else None

        # Check 3a: Numbers, times, temperatures in step text must exist in quote
        grounded, bad_tokens = _numbers_and_units_grounded(step_text, step.quote)
        if not grounded:
            state = "UNCLEAR"
            stats.blocked_quantities += 1

        # Check 3b: Prevent invented numbers/times from leaking via step.cue
        if cue:
            cue_grounded, cue_bad = _numbers_and_units_grounded(cue, step.quote)
            if not cue_grounded:
                cue = None
                state = "UNCLEAR"
                stats.blocked_quantities += 1
                bad_tokens = sorted(set(bad_tokens + cue_bad))
                grounded = False

        # Check 4: Vague timing/amount words in quote
        vague_hits = find_vague_phrases(step.quote)
        uncovered_vague = [
            v for v in vague_hits if v not in covered_vague_by_seg.get(seg.id, set())
        ]
        if vague_hits:
            state = "UNCLEAR"
            stats.vague_flagged += 1

        # Check 5: Low Transcribe confidence
        low_conf = has_low_confidence(step.quote, seg)
        if low_conf:
            state = "UNCLEAR"
            stats.low_confidence_flagged += 1

        # Emit at most ONE step question, skipping repeats already covered by ingredients
        if not grounded:
            add_question(
                f"In step {target_idx + 1} ('{step_text}'), the exact timing or amount ({', '.join(bad_tokens)}) wasn't in the audio. What should it be?",
                target_type="step",
                target_index=target_idx,
            )
        elif low_conf and seg.id not in covered_low_conf_segs:
            add_question(
                f"Audio was unclear for step {target_idx + 1}. Please replay and confirm this step.",
                target_type="step",
                target_index=target_idx,
            )
        elif uncovered_vague:
            add_question(
                f"For step {target_idx + 1}, can you clarify '{step.quote}' (how long or how much)?",
                target_type="step",
                target_index=target_idx,
            )

        verified_steps.append(
            Step(
                text=step_text,
                quote=step.quote.strip(),
                segmentId=seg.id,
                start=seg.start_time,  # Strictly from Transcribe
                state=state,
                cue=cue,
            )
        )

    # Carry over non-duplicate questions the agent wrote (skip items already covered by checker)
    existing_targets = {
        normalize_text(ing.name)
        for idx, ing in enumerate(verified_ingredients)
        if any(q.targetType == "ingredient" and q.targetIndex == idx for q in questions)
    }
    for dq in draft.questions:
        related = normalize_text(dq.relatedItem or "")
        if related and related in existing_targets:
            continue
        add_question(dq.text)

    has_unclear = any(i.state == "UNCLEAR" for i in verified_ingredients) or any(
        s.state == "UNCLEAR" for s in verified_steps
    )
    status = "NEEDS_ANSWERS" if (questions or has_unclear) else "READY"

    recipe = Recipe(
        recipeId=recipe_id,
        status=status,
        title=draft.title.strip() or "Untitled Recipe",
        audioKey=audio_key,
        ingredients=verified_ingredients,
        steps=verified_steps,
        questions=questions,
    )
    return VerificationResult(recipe=recipe, rejected=rejected, stats=stats)


# ---------------------------------------------------------------------------
# Deterministic family-answer updater (used by POST /recipes/{id}/answers)
# ---------------------------------------------------------------------------

def apply_family_answer(recipe: Recipe, question_id: str, answer: str) -> Recipe:
    """
    Saves a cook's typed answer onto `question_id`, updates the linked ingredient
    or step to FROM_FAMILY_ANSWER, and transitions status to READY when all
    follow-up questions are resolved.
    """
    cleaned_answer = answer.strip()
    if not cleaned_answer:
        raise ValueError("Answer cannot be empty.")

    updated = recipe.model_copy(deep=True)
    target_q: Optional[FollowUpQuestion] = next(
        (q for q in updated.questions if q.id == question_id), None
    )
    if target_q is None:
        raise KeyError(f"Question '{question_id}' not found on recipe '{recipe.recipeId}'.")

    target_q.answer = cleaned_answer
    resolved_seg_id: Optional[int] = None

    if (
        target_q.targetType == "ingredient"
        and target_q.targetIndex is not None
        and 0 <= target_q.targetIndex < len(updated.ingredients)
    ):
        ing = updated.ingredients[target_q.targetIndex]
        ing.quantity = cleaned_answer
        ing.state = "FROM_FAMILY_ANSWER"
        resolved_seg_id = ing.segmentId
    elif (
        target_q.targetType == "step"
        and target_q.targetIndex is not None
        and 0 <= target_q.targetIndex < len(updated.steps)
    ):
        step = updated.steps[target_q.targetIndex]
        base_text = re.sub(r"\s*\(Clarified:.*?\)\s*$", "", step.text).strip()
        step.text = f"{base_text} (Clarified: {cleaned_answer})"
        step.state = "FROM_FAMILY_ANSWER"

    # If a companion step shared the same segment's vague/low-conf trigger with no
    # dedicated unanswered step question, mark it FROM_FAMILY_ANSWER once that
    # segment's ingredient questions are all answered.
    if resolved_seg_id is not None:
        seg_has_open_ing_q = any(
            q.answer is None
            and q.targetType == "ingredient"
            and q.targetIndex is not None
            and 0 <= q.targetIndex < len(updated.ingredients)
            and updated.ingredients[q.targetIndex].segmentId == resolved_seg_id
            for q in updated.questions
        )
        if not seg_has_open_ing_q:
            for s_idx, step in enumerate(updated.steps):
                if step.segmentId != resolved_seg_id or step.state != "UNCLEAR":
                    continue
                step_has_open_q = any(
                    q.answer is None and q.targetType == "step" and q.targetIndex == s_idx
                    for q in updated.questions
                )
                if not step_has_open_q:
                    step.state = "FROM_FAMILY_ANSWER"

    all_answered = all(q.answer is not None for q in updated.questions)
    updated.status = "READY" if all_answered else "NEEDS_ANSWERS"
    return updated