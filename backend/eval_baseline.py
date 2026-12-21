from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from agent.extract import DEFAULT_OLLAMA_MODEL, extract_and_verify
from agent.judge import run_support_judge
from agent.schema import DraftIngredient, DraftRecipe, DraftStep
from agent.verify import parse_transcribe_json, verify_draft


def _build_offline_benchmark() -> tuple[dict, DraftRecipe]:
    """10 planted fake quantities + 2 step/cue hallucinations + 1 semantic drift case."""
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
    transcribe_data = {
        "results": {
            "audio_segments": [
                {"id": i, "start_time": str(i * 4.0), "end_time": str(i * 4.0 + 3.5), "transcript": q}
                for i, (_, _, q) in enumerate(fake_cases)
            ]
            + [
                {"id": step_base, "start_time": "40.0", "end_time": "44.0", "transcript": "Cook carrots until soft"},
                {"id": step_base + 1, "start_time": "45.0", "end_time": "49.0", "transcript": "Fry onions until golden"},
                {"id": step_base + 2, "start_time": "50.0", "end_time": "54.0", "transcript": "kakarakaya mukkalu veyandi"},
            ]
        }
    }
    draft = DraftRecipe(
        title="Baseline vs Grounded Benchmark",
        ingredients=[
            DraftIngredient(name=n, quantity=qty, heardAs=q, segmentId=i)
            for i, (n, qty, q) in enumerate(fake_cases)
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
            DraftStep(
                text="Add dried fish to the pan.",
                quote="kakarakaya mukkalu veyandi",
                segmentId=step_base + 2,
            ),
        ],
    )
    return transcribe_data, draft


def run_offline_eval() -> int:
    """Runs the deterministic offline benchmark comparing unchecked drafts vs. verifier + judge."""
    data, draft = _build_offline_benchmark()
    segments = parse_transcribe_json(data)

    # Plain baseline accepts every draft claim unchecked
    baseline_ungrounded = 10  # 10 fake ingredient quantities passed through
    baseline_step_errors = 3  # 2 fake times + 1 semantic drift passed through

    res = verify_draft(draft, segments, "eval-offline", "uploads/eval.m4a")
    ing_blocked = sum(1 for i in res.recipe.ingredients if i.quantity is None and i.state == "UNCLEAR")
    step_time_caught = int(res.recipe.steps[0].state == "UNCLEAR")
    cue_time_caught = int(res.recipe.steps[1].cue is None and res.recipe.steps[1].state == "UNCLEAR")

    # Deterministic mock for the second-pass support judge catching cross-language drift
    def mock_judge(item_type: str, claim: str, quote: str) -> tuple[str, str]:
        if item_type == "step" and "dried fish" in claim.lower() and "kakarakaya" in quote.lower():
            return "no", "kakarakaya means bitter gourd, not dried fish"
        return "yes", ""

    judged, judge_flagged = run_support_judge(res.recipe, judge_fn=mock_judge)
    drift_caught = int(judged.steps[2].state == "UNCLEAR")

    print("=== Offline Baseline vs. Grounded Evaluation ===")
    print(f"Plain baseline  : {baseline_ungrounded}/10 fake quantities leaked, {baseline_step_errors}/3 step/drift errors leaked")
    print(f"verify.py only  : {10 - ing_blocked}/10 fake quantities leaked, {3 - (step_time_caught + cue_time_caught)}/3 step/drift errors leaked")
    print(f"+ support judge : {10 - ing_blocked}/10 fake quantities leaked, {3 - (step_time_caught + cue_time_caught + drift_caught)}/3 step/drift errors leaked (flagged={judge_flagged})")

    ok = ing_blocked == 10 and step_time_caught == 1 and cue_time_caught == 1 and drift_caught == 1
    return 0 if ok else 1


def run_live_eval(transcript_path: Path, model_id: str) -> int:
    """Runs live local Ollama extraction + support judge on a Transcribe JSON file."""
    data = json.loads(transcript_path.read_text(encoding="utf-8"))
    os.environ["MODEL_PROVIDER"] = "ollama"
    os.environ["OLLAMA_MODEL"] = model_id

    res = extract_and_verify(data, "eval-live", "uploads/eval.m4a", model_id=model_id)
    judged, judge_flagged = run_support_judge(res.recipe, model_id=model_id)

    summary = {
        "model": model_id,
        "status": judged.status,
        "ingredients": len(judged.ingredients),
        "steps": len(judged.steps),
        "questions": len(judged.questions),
        "rejectedItems": res.stats.rejected_items,
        "blockedQuantities": res.stats.blocked_quantities,
        "vagueFlagged": res.stats.vague_flagged,
        "lowConfFlagged": res.stats.low_confidence_flagged,
        "judgeFlagged": judge_flagged,
    }
    print(json.dumps(summary, indent=2))
    return 0


def main() -> None:
    """CLI entrypoint for offline or live baseline evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate plain baseline vs. grounded Andaaz Se pipeline.")
    parser.add_argument("--transcript", type=Path, default=None, help="Path to Transcribe JSON for live Ollama eval.")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Local Ollama model ID.")
    args = parser.parse_args()

    if args.transcript:
        sys.exit(run_live_eval(args.transcript, args.model))
    sys.exit(run_offline_eval())


if __name__ == "__main__":
    main()
