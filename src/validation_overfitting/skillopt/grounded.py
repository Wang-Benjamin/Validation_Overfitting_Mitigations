"""Training-only reference evidence and structured epoch-end guidance."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from ..datasets.base import reference_solution
from ..utils.io import _atomic_write, _json_bytes
from .context import OptimizerResponseError
from .longitudinal import fit_longitudinal_pairs
from .text_integrity import parse_optimizer_json, prepare_optimizer_messages, validate_generated_text


GROUNDED_ID_VERSION = "grounded_evidence_ids_v2"

GROUNDED_INSTRUCTIONS = (
    "Derive concise reusable mathematical rules from the supplied training examples, correct answers, "
    "and private reference explanations. Each rule must identify an observed error and supporting "
    "example_ids, an applicability condition (when), a concrete mathematical procedure, and a check. "
    "Avoid generic advice such as merely thinking carefully or breaking a problem into parts. "
    "Do not copy example-specific numbers, choice labels, answers, theorem statements, or proof sketches "
    "into the procedure. Evidence IDs and observed errors are optimizer metadata, not solver instructions. "
    "Use the exact supplied outcome counts. Identical skills provide no evidence of an effect of a skill "
    "change; derive hypotheses from the errors without claiming a longitudinal improvement. "
    "For example_ids, copy the exact canonical sample.id strings from allowed_example_ids. "
    "Use a nonempty JSON array of strings, even for one citation. Do not invent IDs, cite array "
    "positions, or use a task's choice label as its ID. "
    "Return JSON with decision (update or keep), reasoning, and rules. Each rule contains "
    "example_ids (a nonempty list), observed_error, when, procedure, and check (nonempty strings). "
    "Return at most four rules. An update replaces the whole previous slow guidance, so preserve any "
    "still-supported useful rules. If no supported improvement exists, return decision=keep and rules=[]."
)


def training_pairs(adapter, pairs: list[dict]) -> list[dict]:
    """Resolve IDs exclusively against the training split, never a held-out map."""
    examples = {ex.id: ex for ex in adapter.dataloader.bundle.train}
    items = {item["id"]: item for item in adapter.dataloader.train_items}
    view = deepcopy(pairs)
    seen = set()
    for pair in view:
        item = items.get(pair["id"])
        if item is None or item.get("split") != "train" or pair["id"] in seen:
            raise ValueError(f"Grounded reflection requires unique training IDs: {pair['id']}")
        seen.add(pair["id"])
        example = examples[item["example_id"]]
        answer = (example.grading_payload.get("answer_choice")
                  if example.grading_payload.get("format") == "choice"
                  else example.grading_payload.get("answer"))
        if answer is None or not str(answer).strip():
            raise ValueError(f"Missing training answer: {example.id}")
        pair["training_reference"] = {"example_id": example.id, "answer": str(answer),
                                      "solution": reference_solution(example)}
    return view


def grounded_messages(pairs: list[dict], *, prev_skill: str, curr_skill: str,
                      previous_memory: str, dataset: str) -> list[dict]:
    samples = [{key: pair[key] for key in ("id", "task", "category", "prev", "curr", "training_reference")}
               for pair in pairs]
    # Internal pair IDs are safe path segments; the optimizer sees one ID
    # namespace throughout the prompt. Retain internal IDs only in raw pairs.
    for sample in samples:
        sample["id"] = sample["training_reference"]["example_id"]
    payload = {"previous_skill": prev_skill, "current_skill": curr_skill,
               "allowed_example_ids": [sample["id"] for sample in samples],
               "skills_identical": prev_skill == curr_skill, "previous_guidance": previous_memory,
               "outcome_counts": {category: sum(pair["category"] == category for pair in pairs)
                                  for category in ("regressed", "persistent_fail", "improved", "stable_success")},
               "samples": samples}
    return prepare_optimizer_messages([
        {"role": "system", "content": GROUNDED_INSTRUCTIONS},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ], dataset=dataset)


def evidence_id_aliases(samples: list[dict]) -> dict[str, str]:
    """Only IDs explicitly attached to this sampled training evidence are aliases.

    This also reads historical requests whose sample.id was a filesystem ID.
    Never infer IDs by stripping hashes, changing punctuation, or searching the
    rest of the dataset: unsampled and held-out examples remain invalid.
    """
    aliases = {}
    for sample in samples:
        canonical = sample["training_reference"]["example_id"]
        for value in (canonical, sample["id"]):
            if not isinstance(value, str) or not value:
                raise ValueError("Training evidence IDs must be nonempty strings")
            if value in aliases and aliases[value] != canonical:
                raise ValueError(f"Ambiguous training evidence ID: {value!r}")
            aliases[value] = canonical
    return aliases


def normalize_grounded_result(value: dict, samples: list[dict]) -> dict:
    """Normalize exact declared aliases in metadata, leaving raw responses intact."""
    result = deepcopy(value)
    aliases = evidence_id_aliases(samples)
    if isinstance(result.get("rules"), list):
        for rule in result["rules"]:
            if isinstance(rule, dict) and isinstance(rule.get("example_ids"), list):
                rule["example_ids"] = [aliases.get(i, i) if isinstance(i, str) else i
                                       for i in rule["example_ids"]]
    validate_grounded_result(result, {sample["training_reference"]["example_id"] for sample in samples})
    return result


def validate_grounded_result(value: dict, example_ids: set[str]) -> None:
    if (not isinstance(value.get("decision"), str) or value["decision"] not in {"keep", "update"}
            or not isinstance(value.get("rules"), list)):
        raise OptimizerResponseError("Grounded guidance requires decision=keep/update and a rules list")
    rules = value["rules"]
    if (value["decision"] == "keep" and rules) or (value["decision"] == "update" and not 1 <= len(rules) <= 4):
        raise OptimizerResponseError("Keep requires no rules; update requires one to four rules")
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise OptimizerResponseError("Each grounded rule must be an object")
        ids = rule.get("example_ids")
        if (not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in example_ids for i in ids)):
            raise OptimizerResponseError(
                "Each grounded rule must cite supplied training example IDs. "
                f"rules[{index}].example_ids={json.dumps(ids, ensure_ascii=True)}; "
                "copy a nonempty array of exact strings from allowed_example_ids.")
        for field in ("observed_error", "when", "procedure", "check"):
            if not isinstance(rule.get(field), str) or not rule[field].strip():
                raise OptimizerResponseError(f"Grounded rule needs a nonempty {field}")
    validate_generated_text(value, field="$.grounded_guidance")


def run_grounded_slow_update(adapter, pairs: list[dict], *, prev_skill: str, curr_skill: str,
                             previous_memory: str, out_dir: str) -> dict:
    from skillopt.model import chat_optimizer

    enriched = training_pairs(adapter, pairs)
    dataset = adapter.dataloader.bundle.name
    completion_budget = int(adapter.model_config.get("optimizer_max_tokens", 4096))
    def render(view):
        return grounded_messages(view, prev_skill=prev_skill, curr_skill=curr_skill,
                                 previous_memory=previous_memory, dataset=dataset)
    fitted = fit_longitudinal_pairs(adapter, enriched, prev_skill=prev_skill, curr_skill=curr_skill,
        previous_memory=previous_memory, stage="slow_update", out_dir=out_dir, message_builder=render,
        max_tokens=completion_budget)
    messages = render(fitted)
    # Also save the exact request for backend-free fixtures and small evidence.
    root = Path(out_dir) / "evidence" / "slow_update"
    _atomic_write(root / "prompt.json", _json_bytes(messages))
    response, _ = chat_optimizer(system=messages[0]["content"], user=messages[1]["content"],
                                max_completion_tokens=completion_budget, stage="grounded_slow_update")
    result = parse_optimizer_json(response)
    result = normalize_grounded_result(result, fitted)
    # Do not expose error narratives or example identifiers in solver prompts.
    content = "\n\n".join(
        f"When {rule['when'].strip()}\n{rule['procedure'].strip()}\nCheck: {rule['check'].strip()}"
        for rule in result["rules"])
    return {**result, "slow_update_content": content}
