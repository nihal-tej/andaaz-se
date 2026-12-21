from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from agent.extract import (
    DEFAULT_MODEL_ID,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_REGION,
    extract_and_verify,
)
from agent.schema import (
    DraftIngredient,
    DraftQuestion,
    DraftRecipe,
    DraftStep,
    Recipe,
)
from agent.verify import parse_transcribe_json, verify_draft

SAMPLE_TRANSCRIBE_JSON = {
    "results": {
        "audio_segments": [
            {
                "id": 0,
                "start_time": "2.4",
                "end_time": "8.9",
                "transcript": "Aaj hum bana rahe hain dadi ka gajar ka halwa, kadhai mein thoda sa ghee daalo.",
            },
            {
                "id": 1,
                "start_time": "9.1",
                "end_time": "16.5",
                "transcript": "Phir ek kilo grated carrots daal ke bhuno jab tak colour bright orange ho jaye.",
            },
            {
                "id": 2,
                "start_time": "17.0",
                "end_time": "23.2",
                "transcript": "Ab ismein do cup doodh daalo aur halki aanch par pakao.",
            },
            {
                "id": 3,
                "start_time": "24.0",
                "end_time": "30.0",
                "transcript": "Last mein koncham elaichi powder aur sugar swaad anusar daal dena.",
            },
        ],
        "items": [
            {"type": "pronunciation", "start_time": "6.5", "alternatives": [{"content": "thoda", "confidence": "0.96"}]},
            {"type": "pronunciation", "start_time": "6.9", "alternatives": [{"content": "sa", "confidence": "0.95"}]},
            {"type": "pronunciation", "start_time": "7.2", "alternatives": [{"content": "ghee", "confidence": "0.98"}]},
            {"type": "pronunciation", "start_time": "10.0", "alternatives": [{"content": "ek", "confidence": "0.97"}]},
            {"type": "pronunciation", "start_time": "10.4", "alternatives": [{"content": "kilo", "confidence": "0.96"}]},
            {"type": "pronunciation", "start_time": "18.2", "alternatives": [{"content": "do", "confidence": "0.97"}]},
            {"type": "pronunciation", "start_time": "18.5", "alternatives": [{"content": "cup", "confidence": "0.99"}]},
            {"type": "pronunciation", "start_time": "25.0", "alternatives": [{"content": "koncham", "confidence": "0.62"}]},
            {"type": "pronunciation", "start_time": "25.8", "alternatives": [{"content": "elaichi", "confidence": "0.45"}]},
            {"type": "pronunciation", "start_time": "26.3", "alternatives": [{"content": "powder", "confidence": "0.94"}]},
            {"type": "pronunciation", "start_time": "26.8", "alternatives": [{"content": "aur", "confidence": "0.96"}]},
            {"type": "pronunciation", "start_time": "27.1", "alternatives": [{"content": "sugar", "confidence": "0.98"}]},
            {"type": "pronunciation", "start_time": "27.6", "alternatives": [{"content": "swaad", "confidence": "0.97"}]},
            {"type": "pronunciation", "start_time": "28.1", "alternatives": [{"content": "anusar", "confidence": "0.96"}]},
            {"type": "pronunciation", "start_time": "28.6", "alternatives": [{"content": "daal", "confidence": "0.97"}]},
            {"type": "pronunciation", "start_time": "29.0", "alternatives": [{"content": "dena", "confidence": "0.96"}]},
        ],
    }
}


def _mock_draft() -> DraftRecipe:
    """Simulated model draft with injected hallucinations to verify all grounding checks offline."""
    return DraftRecipe(
        title="Gajar ka Halwa",
        ingredients=[
            DraftIngredient(name="ghee", quantity="3 tbsp", heardAs="thoda sa ghee", segmentId=0),
            DraftIngredient(name="grated carrots", quantity="1 kg", heardAs="ek kilo grated carrots", segmentId=1),
            DraftIngredient(name="milk", quantity="2 cups", heardAs="do cup doodh", segmentId=2),
            DraftIngredient(name="cardamom powder", quantity=None, heardAs="koncham elaichi powder", segmentId=3),
        ],
        steps=[
            DraftStep(
                text="Add ghee to a kadhai.",
                quote="kadhai mein thoda sa ghee daalo",
                segmentId=0,
            ),
            DraftStep(
                text="Saute the grated carrots until they turn bright orange.",
                quote="ek kilo grated carrots daal ke bhuno jab tak colour bright orange ho jaye",
                segmentId=1,
                cue="colour turns bright orange",
            ),
            DraftStep(
                text="Pour in 2 cups milk and simmer for 20 minutes.",  # 20 minutes is hallucinated!
                quote="do cup doodh daalo aur halki aanch par pakao",
                segmentId=2,
            ),
        ],
        questions=[DraftQuestion(text="How much sugar should be added?", relatedItem="sugar")],
    )


def run_injection_benchmark() -> bool:
    """Injects 10 fake ingredient quantities + 2 step/cue hallucinations across EN/HI/TE."""
    fake_cases = [
        ("ghee", "2 tbsp", "thoda sa ghee daalo"),
        ("salt", "1 tsp", "namak swaad anusar"),
        ("oil", "3 tbsp", "koncham oil veyyandi"),
        ("water", "500 ml", "pani zaroorat ke hisaab se"),
        ("sugar", "1 cup", "sugar andaaz se daalna"),
        ("turmeric", "0.5 tsp", "haldi zara sa daalo"),
        ("chilli", "2 tsp", "mirchi koddiga veyyandi"),
        ("ginger", "15 g", "adrak thoda daal do"),
        ("milk", "3 cups", "doodh daal ke pakao"),
        ("jeera", "1 tbsp", "jeera daalo kadhai mein"),
    ]
    step_base = len(fake_cases)
    segments_json = {
        "audio_segments": [
            {"id": i, "start_time": str(i * 5.0), "end_time": str(i * 5.0 + 4.0), "transcript": quote}
            for i, (_, _, quote) in enumerate(fake_cases)
        ]
        + [
            {"id": step_base, "start_time": "50.0", "end_time": "54.0", "transcript": "Cook carrots until soft"},
            {"id": step_base + 1, "start_time": "55.0", "end_time": "59.0", "transcript": "Fry onions until golden"},
        ]
    }
    draft = DraftRecipe(
        title="Injection Test",
        ingredients=[
            DraftIngredient(name=name, quantity=fake_qty, heardAs=quote, segmentId=i)
            for i, (name, fake_qty, quote) in enumerate(fake_cases)
        ],
        steps=[
            DraftStep(
                text="Cook carrots for 20 minutes until soft.",
                quote="Cook carrots until soft",
                segmentId=step_base,
            ),
            DraftStep(
                text="Fry onions until golden.",
                quote="Fry onions until golden",
                segmentId=step_base + 1,
                cue="golden after 10 minutes",
            ),
        ],
    )
    result = verify_draft(draft, parse_transcribe_json(segments_json), "bench-1", "audio/bench.m4a")

    ing_total = len(fake_cases)
    ing_blocked = sum(
        1 for ing in result.recipe.ingredients if ing.quantity is None and ing.state == "UNCLEAR"
    )
    step_duration_caught = (
        len(result.recipe.steps) >= 1 and result.recipe.steps[0].state == "UNCLEAR"
    )
    cue_hallucination_caught = (
        len(result.recipe.steps) >= 2
        and result.recipe.steps[1].cue is None
        and result.recipe.steps[1].state == "UNCLEAR"
    )
    step_caught = int(step_duration_caught) + int(cue_hallucination_caught)

    ing_pct = (ing_blocked / ing_total) * 100
    print(f"Ingredient injection benchmark: blocked {ing_blocked}/{ing_total} fake quantities ({ing_pct:.0f}%)")
    print(f"Step/cue injection benchmark:   caught  {step_caught}/2 hallucinations")
    return ing_blocked == ing_total and step_caught == 2


def _load_transcript(path_str: str) -> dict:
    """Loads and validates a JSON transcript file from disk."""
    path = Path(path_str)
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except OSError as exc:
        print(f"Error reading transcript file '{path}': {exc}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as exc:
        print(f"Invalid JSON in '{path}': {exc}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(data, dict):
        print(f"Expected a JSON object in '{path}', got {type(data).__name__}.", file=sys.stderr)
        sys.exit(1)
    return data


def _resolve_provider_and_model(args: argparse.Namespace) -> tuple[str, str]:
    """Resolves active provider (`bedrock` or `ollama`) and model ID from CLI flags/env."""
    provider = (args.provider or os.environ.get("MODEL_PROVIDER", DEFAULT_PROVIDER)).lower()
    os.environ["MODEL_PROVIDER"] = provider

    if provider == "ollama":
        selected_model_id = args.model_id or os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
        # Override env var so explicit --model-id wins over a stale shell export
        os.environ["OLLAMA_MODEL"] = selected_model_id
    else:
        selected_model_id = args.model_id or DEFAULT_MODEL_ID

    return provider, selected_model_id


def main() -> None:
    """CLI entrypoint for running Andaaz Se extraction and verification locally."""
    parser = argparse.ArgumentParser(description="Run Andaaz Se extraction & verification locally.")
    parser.add_argument("transcript", nargs="?", help="Path to Amazon Transcribe JSON file.")
    parser.add_argument("--model", action="store_true", help="Call live LLM extraction (Bedrock or Ollama).")
    parser.add_argument(
        "--provider",
        choices=["bedrock", "ollama"],
        default=None,
        help="Model provider for --model (default: MODEL_PROVIDER env var or bedrock).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Model or Bedrock inference profile ID (overrides OLLAMA_MODEL / MODEL_ID).",
    )
    parser.add_argument("--region", default=DEFAULT_REGION, help="AWS region (default: ap-south-1).")
    parser.add_argument("--recipe-id", default="local-run", help="recipeId to stamp on the output.")
    parser.add_argument("--audio-key", default="audio/local-run.m4a", help="S3 audioKey to stamp on the output.")
    parser.add_argument("--output", "-o", default=None, help="Write verified recipe JSON cleanly to this file.")
    parser.add_argument("--show-rejected", action="store_true", help="Print rejected item reasons to stderr.")
    parser.add_argument("--inject-test", action="store_true", help="Run the fake-quantity and cue benchmark.")
    args = parser.parse_args()

    if args.inject_test:
        passed = run_injection_benchmark()
        sys.exit(0 if passed else 1)

    if args.transcript:
        data = _load_transcript(args.transcript)
    else:
        data = SAMPLE_TRANSCRIBE_JSON

    if args.model:
        provider, selected_model_id = _resolve_provider_and_model(args)
        print(f"Running live extraction: provider={provider}, model={selected_model_id}", file=sys.stderr)
        res = extract_and_verify(
            data,
            recipe_id=args.recipe_id,
            audio_key=args.audio_key,
            model_id=selected_model_id,
            region_name=args.region,
        )
    else:
        if args.provider:
            print("Note: --provider is ignored without --model (running offline mock draft).", file=sys.stderr)
        if args.transcript:
            print(
                "Warning: running offline mock Gajar ka Halwa draft against a custom transcript. Pass --model to extract from it.",
                file=sys.stderr,
            )
        res = verify_draft(
            _mock_draft(),
            parse_transcribe_json(data),
            recipe_id=args.recipe_id,
            audio_key=args.audio_key,
        )

    # Guarantee DynamoDB float-free round-trip compatibility before saving or printing
    Recipe.from_dynamodb_item(res.recipe.to_dynamodb_item())

    payload = json.dumps(
        res.recipe.model_dump(mode="json", exclude_none=False),
        indent=2,
        ensure_ascii=False,
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
        print(f"Saved verified recipe JSON to {out_path}", file=sys.stderr)
    else:
        print(payload)

    print("\n--- Stats ---", file=sys.stderr)
    print(res.stats, file=sys.stderr)

    if args.show_rejected and res.rejected:
        print("\n--- Rejected ---", file=sys.stderr)
        for item in res.rejected:
            print(f"- [{item.item_type}] {item.reason}", file=sys.stderr)


if __name__ == "__main__":
    main()