import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from statistics import mean, stdev

import Levenshtein
import torch
from transformers import set_seed


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.rmca_taxon_names.constraints import (  # noqa: E402
    matches_any_taxon_name,
    matches_any_taxon_name_prefix,
    load_taxon_name_set,
)
from experiments.rmca_taxon_names.dataset import DATA_DIR, load_example  # noqa: E402
from neurosymbolic_ocr.decoding.vlm_astar import A_star_decoding_VLM_single_variable  # noqa: E402
from neurosymbolic_ocr.evaluation.runners import VLM_inference  # noqa: E402
from neurosymbolic_ocr.models.qwen import DEFAULT_QWEN_VL_MODEL_ID  # noqa: E402


QWEN_EOS_TOKEN_ID = 151645
DEFAULT_PROMPT = """
Read the scientific bird taxon name written on top of this specimen label image.
The bird taxon name usually has the form Genus species or Genus species subspecies.
Return only the scientific taxon name. Do not include explanations, quotes, markdown, or JSON.
""".strip()


def clean_vlm_taxon_text(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:text)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip().strip('"\'')
    text = re.sub(r"^(?:taxon name|taxon_name|name)\s*:\s*", "", text, flags=re.IGNORECASE)
    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    return non_empty_lines[0] if non_empty_lines else ""


def vlm_token_sequence_to_string(token_ids, tokens):
    text_tokens = [
        token
        for token_id, token in zip(token_ids, tokens)
        if token_id != QWEN_EOS_TOKEN_ID and not token.startswith("<|")
    ]
    return clean_vlm_taxon_text(
        "".join(text_tokens)
        .replace("Ġ", " ")
        .replace("Ċ", "\n")
        .replace("▁", " ")
    )


def is_complete_vlm_sequence(token_ids):
    return len(token_ids) > 0 and token_ids[-1] == QWEN_EOS_TOKEN_ID


def is_consistent_vlm_taxon_name(node):
    token_ids = node.partial_sequences_token_ids[0]
    tokens = node.partial_sequences_tokens[0]
    prefix = vlm_token_sequence_to_string(token_ids, tokens)

    if prefix == "":
        return True
    if is_complete_vlm_sequence(token_ids):
        return matches_any_taxon_name(prefix)
    return matches_any_taxon_name_prefix(prefix)


def post_processing(neural_prediction, allowed_taxon_names):
    normalized_prediction = neural_prediction.lower()
    return min(
        allowed_taxon_names,
        key=lambda taxon_name: Levenshtein.distance(normalized_prediction, taxon_name.lower()),
    )


def prediction_matches_label(predicted_string, ground_truth_label):
    return predicted_string is not None and predicted_string.lower() == ground_truth_label.lower()


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_all_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def resize_for_vlm(image, max_side):
    if max_side is None:
        return image
    resized = image.copy()
    resized.thumbnail((max_side, max_side))
    return resized


def load_neural_vlm(config, device):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(config["model_id"])
    tokenizer = processor.tokenizer
    print(f"Loading model {config['model_id']} on device {device} with dtype {torch.float16}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        config["model_id"],
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    return model, processor, tokenizer


def make_run_dir(output_root):
    output_root = Path(output_root)
    for suffix in [""] + [f"_{i:03d}" for i in range(1, 1000)]:
        run_dir = output_root / f"{date.today().isoformat()}{suffix}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True)
            return run_dir
    raise RuntimeError(f"Could not create a unique run directory under {output_root}")


def output_root_for(data_partition):
    return PROJECT_ROOT / "outputs" / "rmca_taxon_names" / "inference_without_text_detection" / f"{data_partition}_vlm_results"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_examples(partition, nr_examples=None):
    annotation_paths = sorted((DATA_DIR / partition).glob("*/*.txt"))
    if nr_examples is not None:
        annotation_paths = annotation_paths[:nr_examples]
    return [load_example(partition, index) for index in range(len(annotation_paths))]


def run_neural(image, model, processor, config, device):
    output = VLM_inference(
        image,
        config["prompt"],
        model,
        processor,
        max_new_tokens=config["max_new_tokens"],
        enable_thinking=False,
        device=device,
    )
    return clean_vlm_taxon_text(output["output_text"]), output["output_text"]


def closest_taxon_names(query, allowed_taxon_names, n=50):
    normalized_query = query.lower()
    return sorted(
        allowed_taxon_names,
        key=lambda taxon_name: Levenshtein.distance(normalized_query, taxon_name.lower()),
    )[:n]


def build_prompt_with_closest_taxon_names(image, model, processor, allowed_taxon_names, ground_truth_label, config, device):
    vanilla_prompt = config["prompt"]
    start = time.perf_counter()
    vanilla_output = VLM_inference(
        image,
        vanilla_prompt,
        model,
        processor,
        max_new_tokens=config["max_new_tokens"],
        enable_thinking=False,
        device=device,
    )
    vanilla_runtime = time.perf_counter() - start
    vanilla_result = clean_vlm_taxon_text(vanilla_output["output_text"])
    candidates = closest_taxon_names(
        vanilla_result,
        allowed_taxon_names,
        n=config.get("closest_taxon_name_count", 50),
    )
    candidate_block = "\n".join(f"- {taxon_name}" for taxon_name in candidates)
    candidate_prompt = f"""
{vanilla_prompt}

The taxon name may be one of these candidate names:
{candidate_block}

If one of these candidates matches the label, return that candidate exactly.
If none of these candidates match the label, return your best reading of the scientific taxon name.
Return only the scientific taxon name. Do not include explanations, quotes, markdown, or JSON.
""".strip()

    return candidate_prompt, {
        "prompt": candidate_prompt,
        "vanilla_output": vanilla_result,
        "vanilla_raw_output": vanilla_output["output_text"],
        "vanilla_runtime": vanilla_runtime,
        "ground_truth_in_closest_taxon_names": ground_truth_label in candidates,
    }


def run_neurosymbolic(image, model, processor, neural_output, allowed_taxon_names, config, device):
    node = A_star_decoding_VLM_single_variable(
        model=model,
        processor=processor,
        image=image,
        prompt=config["prompt"],
        is_satisfiable=config["consistency_checker"],
        k=config["k"],
        heuristic=None,
        max_iterations=config["max_iterations"],
        max_time=config["max_time"],
        device=device,
        expand_type=config["expand_type"],
    )
    if node is None:
        if neural_output is None:
            neural_output, _ = run_neural(image, model, processor, config, device)
        return post_processing(neural_output, allowed_taxon_names), True, {}

    decoded = vlm_token_sequence_to_string(
        node.partial_sequences_token_ids[0],
        node.partial_sequences_tokens[0],
    )
    return decoded, False, {
        "token_ids": node.partial_sequences_token_ids[0],
        "tokens": node.partial_sequences_tokens[0],
        "g_score": node.g_score,
        "h_score": node.h_score,
        "f_score": node.f_score,
    }


def score_output(output, ground_truth_label, runtime, timed_out=False):
    return {
        "output": output,
        "runtime": runtime,
        "correct": prediction_matches_label(output, ground_truth_label),
        "timed_out": bool(timed_out),
    }


def evaluate_methods(example, model, processor, allowed_taxon_names, config, device):
    image = resize_for_vlm(example["image"], config["max_side"])
    ground_truth_label = example["ground_truth"]["label"]["taxon_name"]
    result = {
        "image_size": list(example["image"].size),
        "vlm_image_size": list(image.size),
        "candidate_prompt": None,
        "neural": None,
        "neural_post_processed": None,
        "neurosymbolic": None,
    }
    prompt_config = config
    if config.get("include_closest_taxon_names_in_prompt", False):
        candidate_prompt, candidate_prompt_metadata = build_prompt_with_closest_taxon_names(
            image,
            model,
            processor,
            allowed_taxon_names,
            ground_truth_label,
            config,
            device,
        )
        prompt_config = {**config, "prompt": candidate_prompt}
        result["candidate_prompt"] = candidate_prompt_metadata

    neural_output = None
    neural_runtime = None
    neural_raw_output = None
    if config["run_neural"] or config["run_post_processing"]:
        start = time.perf_counter()
        neural_output, neural_raw_output = run_neural(image, model, processor, prompt_config, device)
        neural_runtime = time.perf_counter() - start

    if config["run_neural"]:
        result["neural"] = score_output(neural_output, ground_truth_label, neural_runtime)
        result["neural"]["raw_output"] = neural_raw_output

    if config["run_post_processing"]:
        start = time.perf_counter()
        post_processed_output = post_processing(neural_output, allowed_taxon_names)
        post_processing_runtime = time.perf_counter() - start
        result["neural_post_processed"] = score_output(
            post_processed_output,
            ground_truth_label,
            neural_runtime + post_processing_runtime,
        )
        result["neural_post_processed"]["levenshtein_distance"] = Levenshtein.distance(
            neural_output.lower(),
            post_processed_output.lower(),
        )

    if config["run_neurosymbolic"]:
        start = time.perf_counter()
        neurosymbolic_output, timed_out, metadata = run_neurosymbolic(
            image,
            model,
            processor,
            neural_output,
            allowed_taxon_names,
            prompt_config,
            device,
        )
        runtime = time.perf_counter() - start
        result["neurosymbolic"] = score_output(
            neurosymbolic_output,
            ground_truth_label,
            runtime,
            timed_out=timed_out,
        )
        result["neurosymbolic"].update(metadata)

    return result


def summarize_method(rows, method_name):
    rows = [row[method_name] for row in rows if row[method_name] is not None]
    if not rows:
        return None

    total_time = sum(row["runtime"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    return {
        "n_examples": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "avg_time_per_example_seconds": total_time / len(rows),
        "timeout_rate": mean(row["timed_out"] for row in rows),
    }


def summarize_run(rows, seed):
    return {
        "seed": seed,
        "n_examples": len(rows),
        "neural": summarize_method(rows, "neural"),
        "neural_post_processed": summarize_method(rows, "neural_post_processed"),
        "neurosymbolic": summarize_method(rows, "neurosymbolic"),
    }


def mean_std(values):
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def aggregate_method(summaries, method_name):
    method_summaries = [summary[method_name] for summary in summaries if summary[method_name] is not None]
    if not method_summaries:
        return None

    return {
        metric: mean_std([summary[metric] for summary in method_summaries])
        for metric in ["accuracy", "avg_time_per_example_seconds", "timeout_rate"]
    }


def aggregate_summaries(summaries):
    return {
        "seeds": [summary["seed"] for summary in summaries],
        "n_runs": len(summaries),
        "neural": aggregate_method(summaries, "neural"),
        "neural_post_processed": aggregate_method(summaries, "neural_post_processed"),
        "neurosymbolic": aggregate_method(summaries, "neurosymbolic"),
    }


def evaluate_run(examples, model, processor, allowed_taxon_names, config, run_dir, seed, device):
    set_all_seeds(seed)
    rows = []
    per_example_path = run_dir / f"per_example_seed_{seed}.json"

    for example_idx, example in enumerate(examples):
        row = {
            "example_idx": example_idx,
            "seed": seed,
            "partition": example["partition"],
            "image_path": str(example["image_path"]),
            "specimen_id": example["ground_truth"]["specimen_id"],
            "label_taxon_name": example["ground_truth"]["label"]["taxon_name"],
            "database_taxon_name": example["ground_truth"]["database"]["taxon_name"],
            **evaluate_methods(example, model, processor, allowed_taxon_names, config, device),
        }
        rows.append(row)
        write_json(per_example_path, rows)
        print(f"Seed {seed}, example {example_idx} ({row['specimen_id']}) processed.")

    write_json(per_example_path, rows)
    summary = summarize_run(rows, seed)
    write_json(run_dir / f"summary_seed_{seed}.json", summary)
    return summary


def main(config):
    output_root = config.get("output_root") or output_root_for(config["data_partition"])
    run_dir = make_run_dir(output_root)
    device = torch.device(config["device"]) if config["device"] else select_device()
    config = {**config, "output_root": str(output_root), "run_dir": str(run_dir), "resolved_device": str(device)}
    config_for_json = {**config, "consistency_checker": config["consistency_checker"].__name__}
    write_json(run_dir / "config.json", config_for_json)

    examples = load_examples(config["data_partition"], config["nr_examples"])
    allowed_taxon_names = sorted(load_taxon_name_set(), key=str.lower)
    print(f"Writing RMCA taxon-name VLM inference outputs to {run_dir}")
    print(f"Loaded {len(examples)} examples from split '{config['data_partition']}'.")
    print(f"Loaded {len(allowed_taxon_names)} allowed taxon names.")

    model, processor, _ = load_neural_vlm(config, device)

    summaries = [
        evaluate_run(examples, model, processor, allowed_taxon_names, config, run_dir, seed, device)
        for seed in config["seeds"]
    ]
    aggregate = aggregate_summaries(summaries)
    write_json(run_dir / "aggregate_summary.json", aggregate)
    print(f"Wrote aggregate summary to {run_dir / 'aggregate_summary.json'}")
    return aggregate


if __name__ == "__main__":
    config = {
        "data_partition": "val",
        "model_id": DEFAULT_QWEN_VL_MODEL_ID,
        "nr_examples": 3,
        "seeds": [0],
        "run_neural": True,
        "run_post_processing": True,
        "run_neurosymbolic": True,
        "prompt": DEFAULT_PROMPT,
        "include_closest_taxon_names_in_prompt": True,
        "closest_taxon_name_count": 50,
        "max_side": 768,
        "max_new_tokens": 64,
        "k": 20,
        "max_iterations": None,
        "max_time": 120.0,
        "expand_type": "left-to-right",
        "consistency_checker": is_consistent_vlm_taxon_name,
        "device": None,  # Set manually, e.g. "cuda:3"; use None for auto-select.
        "output_root": None,
    }
    main(config)
