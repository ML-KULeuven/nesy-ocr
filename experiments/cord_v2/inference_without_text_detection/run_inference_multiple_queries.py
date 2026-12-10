import argparse
import sys
import time
from pathlib import Path

import torch

from experiments.cord_v2.inference_without_text_detection.constraints import (
    is_satisfiable_VLM_receipt_constraint,
    is_satisfiable_VLM_simple,
)
from experiments.cord_v2.inference_without_text_detection.evaluation_common import (
    aggregate_summaries,
    ground_truth_from_receipt,
    load_neural_vlm,
    load_receipt_image,
    load_receipts,
    make_run_dir,
    metric,
    post_process_VLM_output,
    post_process_VLM_output_neurosymbolic,
    summarize_results,
    write_json,
)
from neurosymbolic_ocr.evaluation.runners import (
    neural_VLM_evaluation,
    neurosymbolic_OCR_evaluation_VLM_multiple_variables,
)


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())


def build_inference_config_multiple_queries(
    neural_prompt,
    neurosymbolic_prompt_dict,
    data_partition="val",
    output_name="vlm_multiple_queries",
    model_id="Qwen/Qwen3-VL-4B-Instruct",
    enable_thinking=False,
    max_new_tokens=512,
    nr_tables=None,
    image_qualities=None,
    run_neural=True,
    run_neurosymbolic=True,
    k=20,
    max_iterations=None,
    max_time=120,
    heuristic=None,
    expand_type="left-to-right",
    device=None,
    seeds=None,
):
    return {
        "data_partition": data_partition,
        "output_root": str(
            PROJECT_ROOT
            / "outputs"
            / "cord_v2"
            / "inference_without_text_detection"
            / f"{data_partition}_results"
        ),
        "output_name": output_name,
        "model_id": model_id,
        "enable_thinking": enable_thinking,
        "neural_prompt": neural_prompt,
        "neurosymbolic_prompt_dict": neurosymbolic_prompt_dict,
        "run_neural": run_neural,
        "run_neurosymbolic": run_neurosymbolic,
        "max_new_tokens": max_new_tokens,
        "nr_tables": nr_tables,
        "image_qualities": image_qualities or [95],
        "k": k,
        "max_iterations": max_iterations,
        "max_time": max_time,
        "heuristic": heuristic,
        "expand_type": expand_type,
        "is_satisfiable": "is_satisfiable_VLM_receipt_constraint",
        "device": device,
        "seeds": seeds or [0],
    }


def parse_args(config, argv=None):
    def parse_int_list(values):
        items = []
        for value in values:
            items.extend(value.split(","))
        return [int(item) for item in items if item]

    parser = argparse.ArgumentParser(description="Run CORD V2 multiple-query VLM neurosymbolic inference.")
    parser.add_argument("--data-partition", default=config["data_partition"])
    parser.add_argument("--output-name", default=config["output_name"])
    parser.add_argument("--model-id", default=config["model_id"])
    parser.add_argument("--image-qualities", nargs="+", default=[str(q) for q in config["image_qualities"]])
    parser.add_argument("--seeds", nargs="+", default=[str(seed) for seed in config["seeds"]])
    parser.add_argument("--nr-tables", type=int, default=config["nr_tables"])
    parser.add_argument("--max-new-tokens", type=int, default=config["max_new_tokens"])
    parser.add_argument("--k", type=int, default=config["k"])
    parser.add_argument("--max-iterations", type=int, default=config["max_iterations"])
    parser.add_argument("--max-time", type=int, default=config["max_time"])
    parser.add_argument("--heuristic", default=config["heuristic"])
    parser.add_argument("--expand-type", default=config["expand_type"])
    parser.add_argument("--neural", action=argparse.BooleanOptionalAction, default=config["run_neural"])
    parser.add_argument("--neurosymbolic", action=argparse.BooleanOptionalAction, default=config["run_neurosymbolic"])
    parser.add_argument("--device", default=config["device"])
    args = parser.parse_args(argv)

    return build_inference_config_multiple_queries(
        neural_prompt=config["neural_prompt"],
        neurosymbolic_prompt_dict=config["neurosymbolic_prompt_dict"],
        data_partition=args.data_partition,
        output_name=args.output_name,
        model_id=args.model_id,
        nr_tables=args.nr_tables,
        image_qualities=parse_int_list(args.image_qualities),
        run_neural=args.neural,
        run_neurosymbolic=args.neurosymbolic,
        max_new_tokens=args.max_new_tokens,
        k=args.k,
        max_iterations=args.max_iterations,
        max_time=args.max_time,
        heuristic=args.heuristic,
        expand_type=args.expand_type,
        device=args.device,
        seeds=parse_int_list(args.seeds),
    )


def evaluate_method_pair(image, ground_truth, model, processor, config, device):
    result = {"neural": None, "neurosymbolic": None}

    if config["run_neural"]:
        start = time.time()
        total, correct, receipt_correct, _ = neural_VLM_evaluation(
            image,
            config["neural_prompt"],
            ground_truth,
            model,
            processor,
            post_process_VLM_output,
            config["max_new_tokens"],
            config["enable_thinking"],
            device,
        )
        result["neural"] = metric(time.time() - start, total, correct, receipt_correct)

    if config["run_neurosymbolic"]:
        start = time.time()
        total, correct, receipt_correct, _, defaulted = neurosymbolic_OCR_evaluation_VLM_multiple_variables(
            image,
            config["neural_prompt"],
            config["neurosymbolic_prompt_dict"],
            ground_truth,
            model,
            processor,
            is_satisfiable_VLM_simple,
            is_satisfiable_VLM_receipt_constraint,
            post_process_VLM_output_neurosymbolic,
            config["k"],
            config["max_iterations"],
            config["max_time"],
            config["heuristic"],
            device,
            config["expand_type"],
        )
        result["neurosymbolic"] = metric(time.time() - start, total, correct, receipt_correct, defaulted)

    return result


def evaluate_run(receipts, model, processor, config, run_dir, quality, seed, device):
    torch.manual_seed(seed)
    per_receipt_results = []

    for receipt_idx, example in enumerate(receipts):
        image = load_receipt_image(example, quality)
        ground_truth = ground_truth_from_receipt(example, quality)
        per_receipt_results.append(
            {
                "receipt_idx": receipt_idx,
                "image_quality": quality,
                "seed": seed,
                **evaluate_method_pair(image, ground_truth, model, processor, config, device),
            }
        )
        write_json(run_dir / f"per_receipt_quality_{quality}_seed_{seed}.json", per_receipt_results)
        print(f"Quality {quality}, seed {seed}, receipt {receipt_idx} processed.")

    summary = {
        "image_quality": quality,
        "seed": seed,
        **summarize_results(per_receipt_results),
    }
    write_json(run_dir / f"summary_quality_{quality}_seed_{seed}.json", summary)
    return summary


def main(config):
    run_dir = make_run_dir(config)
    config = {**config, "run_dir": str(run_dir)}
    write_json(run_dir / "config.json", config)

    receipts = load_receipts(config)
    print(f"Loaded {len(receipts)} receipts for evaluation.")
    model, processor, _, device = load_neural_vlm(config)
    print(f"Loaded model {config['model_id']} on device {device}.")

    run_summaries = [
        evaluate_run(receipts, model, processor, config, run_dir, quality, seed, device)
        for quality in config["image_qualities"]
        for seed in config["seeds"]
    ]
    aggregate = aggregate_summaries(run_summaries, config["image_qualities"])
    write_json(run_dir / "aggregate_summary.json", aggregate)
    return aggregate


if __name__ == "__main__":
    neural_prompt = """
    Extract the line totals for actual purchased product/service rows in this receipt image.

    Return only valid JSON in this format:
    {
    "line_totals": ["amount1", "amount2", "amount3"],
    "subtotal": "amount"
    }

    Rules:
    - "line_totals" must contain only the printed totals for purchased product/service rows.
    - If a purchased product/service row has a printed line total of 0 or equivalent, include it in "line_totals".
    - The subtotal is always printed on the receipt; it may be labeled "subtotal" or "total".
    - Do not include tax, payment, change, balance, tips, or standalone discount lines as product line totals.
    - Preserve amounts exactly as printed on the receipt when possible.
    - Return JSON only. Do not include any explanation.
    """.strip()

    line_totals_prompt = """
    Extract the line totals for actual purchased product/service rows in this receipt image.

    Return only valid JSON in this format:
    {
    "line_totals": ["amount1", "amount2", "amount3"]
    }

    Rules:
    - "line_totals" must contain only the printed totals for purchased product/service rows.
    - If a purchased product/service row has a printed line total of 0 or equivalent, include it.
    - Do not include tax, payment, change, balance, tips, or standalone discount lines as product line totals.
    - Preserve amounts exactly as printed on the receipt when possible.
    - Return JSON only. Do not include any explanation.
    """.strip()

    subtotal_prompt = """
    Extract the subtotal from this receipt image.

    Return only valid JSON in this format:
    {
    "subtotal": "amount"
    }

    Rules:
    - The subtotal is always printed on the receipt; it may be labeled "subtotal" or "total".
    - Do not return tax, payment, change, balance, or tip amounts.
    - Preserve the amount exactly as printed on the receipt when possible.
    - Return JSON only. Do not include any explanation.
    """.strip()

    config = build_inference_config_multiple_queries(
        neural_prompt=neural_prompt,
        neurosymbolic_prompt_dict={
            "line_totals": line_totals_prompt,
            "subtotal": subtotal_prompt,
        },
        data_partition="val",
        output_name="vlm_multiple_queries",
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        enable_thinking=False,
        max_new_tokens=512,
        nr_tables=3,
        image_qualities=[95, 20, 10],
        run_neural=True,
        run_neurosymbolic=True,
        k=20,
        max_iterations=None,
        max_time=120,
        heuristic=None,
        expand_type="left-to-right",
        device="mps",
        seeds=[0, 1, 2],
    )
    if len(sys.argv) > 1:
        config = parse_args(config)

    main(config)
