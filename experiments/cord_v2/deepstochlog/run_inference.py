import collections
import collections.abc
import io
import json
import math
import re
import signal
import subprocess
import sys
import time
from contextlib import nullcontext, redirect_stdout
from datetime import date
from pathlib import Path
from statistics import mean, stdev
from typing import Sequence

import torch
from torch import nn as nn
from transformers import set_seed


collections.Sized = collections.abc.Sized

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT, PROJECT_ROOT / "external" / "deepstochlog"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from deepstochlog.context import Context, ContextualizedTerm  # noqa: E402
from deepstochlog.model import DeepStochLogModel  # noqa: E402
from deepstochlog.network import Network, NetworkStore  # noqa: E402
from deepstochlog import tabled_tree_builder as deepstochlog_tree_builder  # noqa: E402
from deepstochlog.term import List, Term  # noqa: E402

from experiments.cord_v2.dataset import (  # noqa: E402
    clean_number,
    extract_relevant_crops,
    load_satisfying_examples_cord_v2,
)
from neurosymbolic_ocr.models.trocr import load_neural_ocr_model  # noqa: E402


class DeepStochLogTimeout(TimeoutError):
    pass


def install_noninteractive_prolog_runner():
    def _run_prolog(self, program):
        program_path = deepstochlog_tree_builder._temporary_filename(suffix="pl", text=True)
        with open(program_path, "w") as program_file:
            program_file.write(program)
            program_file.flush()

        command = [
            "swipl",
            "--on-error=halt",
            "--tty=false",
            "-q",
            "-f",
            program_path,
            "-t",
            "main",
        ]
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip() or f"SWI-Prolog exited with {completed.returncode}"
            raise RuntimeError(message)
        return [line for line in completed.stdout.splitlines()]

    deepstochlog_tree_builder.PrologSolver._run_prolog = _run_prolog


install_noninteractive_prolog_runner()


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


def make_run_dir(output_root):
    output_root = Path(output_root)
    for suffix in [""] + [f"_{i:03d}" for i in range(1, 1000)]:
        run_dir = output_root / f"{date.today().isoformat()}{suffix}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True)
            return run_dir
    raise RuntimeError(f"Could not create a unique run directory under {output_root}")


def output_root_for(data_partition):
    return PROJECT_ROOT / "outputs" / "cord_v2" / "deepstochlog" / f"{data_partition}_results"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def post_process_string(string):
    return string.upper().replace("—", "-").replace(".", ",").replace(" ", "")


def compute_accuracy_generated_amounts(
    generated_strings: Sequence[str],
    ground_truth_strings: Sequence[str],
) -> tuple[int, bool]:
    all_correct = True
    correct = 0

    for generated, ground_truth in zip(generated_strings, ground_truth_strings):
        generated_amount = post_process_string(generated)
        ground_truth_amount = post_process_string(ground_truth)
        if generated_amount == ground_truth_amount:
            correct += 1
        else:
            all_correct = False

    return correct, all_correct


def timeout_after(seconds):
    class TimeoutContext:
        def __enter__(self):
            self.old_handler = signal.getsignal(signal.SIGALRM)
            self.old_timer = signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self._handle_timeout)
            signal.setitimer(signal.ITIMER_REAL, seconds)
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            signal.setitimer(signal.ITIMER_REAL, 0)
            if self.old_timer[0] > 0:
                signal.setitimer(signal.ITIMER_REAL, *self.old_timer)
            signal.signal(signal.SIGALRM, self.old_handler)
            return False

        @staticmethod
        def _handle_timeout(signum, frame):
            raise DeepStochLogTimeout()

    return TimeoutContext()


def extract_number_crops_and_ground_truth(receipt, quality):
    menu_price_crops, subtotal_crop, menu_price_strings, subtotal_string = extract_relevant_crops(receipt, quality)
    if not menu_price_crops or subtotal_crop is None or subtotal_string is None:
        return None

    crops = menu_price_crops + [subtotal_crop]
    ground_truth = [post_process_string(text) for text in menu_price_strings + [subtotal_string]]
    return crops, ground_truth


def satisfies_formatting_constraints(text):
    if not re.fullmatch(r"[Ġ\d.,\-RpRprP]*", text):
        return False
    if re.search(r"\dĠ\d", text):
        return False

    if "-" in text and not text.startswith(("-", "Ġ-", "Rp-", "RP-", "ĠRp-", "ĠRP-")):
        return False
    if text.count("-") > 1:
        return False

    t = text.lstrip("Ġ")
    if t.startswith("(") and t.endswith(")"):
        t = t[1:-1]
        if "(" in t or ")" in t:
            return False
    if t.startswith("-"):
        t = t[1:]
    for sym in ("Rp.", "RP.", "Rp", "RP"):
        if t.startswith(sym):
            t = t[len(sym) :]
            break

    if re.search(r"[A-Za-z]", t):
        return False
    if t.startswith("."):
        return False
    if re.match(r"^0\d", t):
        return False

    return True


def amount_text_to_value(text):
    try:
        return float(clean_number(text))
    except Exception:
        return None


def neural_ocr_multiple_images(model, processor, images, device, max_new_tokens):
    outputs = []
    for image in images:
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
        with torch.inference_mode():
            generated = model.generate(pixel_values, max_new_tokens=max_new_tokens)
        outputs.append(processor.batch_decode(generated, skip_special_tokens=True)[0])
    return outputs


def top_k_number_domain(model, processor, crop, k, device, max_length):
    pixel_values = processor(images=crop, return_tensors="pt").pixel_values.to(device)
    with torch.inference_mode():
        generated = model.generate(
            pixel_values,
            num_beams=k,
            num_return_sequences=k,
            max_length=max_length,
            early_stopping=True,
            return_dict_in_generate=True,
            output_scores=True,
        )
        transition_scores = model.compute_transition_scores(
            generated.sequences,
            generated.scores,
            generated.beam_indices,
            normalize_logits=True,
        )

    texts = processor.batch_decode(generated.sequences, skip_special_tokens=True)
    sequence_probabilities = torch.exp(transition_scores.sum(dim=1)).detach().cpu().tolist()

    candidates = []
    raw_rows = []
    for rank, (text, probability) in enumerate(zip(texts, sequence_probabilities), start=1):
        formatted = satisfies_formatting_constraints(text)
        value = amount_text_to_value(text) if formatted else None
        raw_rows.append(
            {
                "rank": rank,
                "text": text,
                "value": value,
                "probability": probability,
                "passes_formatting": formatted,
            }
        )
        if not formatted or value is None:
            continue
        candidates.append({"rank": rank, "text": text, "value": value, "probability": probability})

    best_by_value = {}
    for candidate in candidates:
        value = candidate["value"]
        if value not in best_by_value or candidate["probability"] > best_by_value[value]["probability"]:
            best_by_value[value] = candidate

    kept_candidates = sorted(best_by_value.values(), key=lambda candidate: candidate["rank"])
    values = [candidate["value"] for candidate in kept_candidates]
    probabilities = [candidate["probability"] for candidate in kept_candidates]
    rows = [{"domain_index": domain_index, **candidate} for domain_index, candidate in enumerate(kept_candidates)]
    return values, probabilities, rows, raw_rows


def deepstochlog_summation(number_matrix, probability_matrix, device="cpu", verbose=False):
    if len(number_matrix) != len(probability_matrix):
        raise ValueError("number_matrix and probability_matrix must have the same number of rows")
    if len(number_matrix) < 2:
        raise ValueError("at least two rows are needed")

    for row_index, (domain, probabilities) in enumerate(zip(number_matrix, probability_matrix)):
        if len(domain) != len(probabilities):
            raise ValueError(f"row {row_index} has {len(domain)} values but {len(probabilities)} probabilities")
        if len(domain) == 0:
            return None, None

    domain_list = sorted(set(value for domain in number_matrix for value in domain))
    domain_to_index = {value: index for index, value in enumerate(domain_list)}
    large_probability_matrix = torch.zeros((len(number_matrix), len(domain_list)), dtype=torch.float)

    for row_index, (domain, probabilities) in enumerate(zip(number_matrix, probability_matrix)):
        for value, probability in zip(domain, probabilities):
            large_probability_matrix[row_index, domain_to_index[value]] = probability

    program = f"""
domain_number(Y) :- member(Y,{domain_list}).
nn(constant, [X], Y, domain_number) :: is_number(Y) --> [X].

valid_sum --> expression(Sum), is_number(LastNumber), {{Sum =:= LastNumber}}.
0.5 :: expression(Sum) --> is_number(Sum).
0.5 :: expression(Sum) --> expression(SumRest), is_number(Number), {{Sum is SumRest + Number}}.
"""

    class ConstantNet(nn.Module):
        def __init__(self, probability_matrix):
            super().__init__()
            self.probability_tensor = probability_matrix

        def forward(self, x):
            return self.probability_tensor[x.long().view(-1)]

    query_tokens = [Term(f"t{i}") for i in range(len(number_matrix))]
    query = Term("valid_sum", List(*query_tokens))
    network = Network("constant", ConstantNet(large_probability_matrix), index_list=[Term(str(value)) for value in domain_list])

    output_context = nullcontext() if verbose else redirect_stdout(io.StringIO())
    with output_context:
        try:
            dsl_model = DeepStochLogModel.from_string(
                program_str=program,
                query=query,
                networks=NetworkStore(network),
                device=device,
                verbose=verbose,
            )
            context = Context({token: torch.tensor([i]) for i, token in enumerate(query_tokens)})
            parse = list(dsl_model.predict_max_product_parse([ContextualizedTerm(context, query)])[0][1])
        except KeyError:
            return None, None

    chosen_by_row = {}
    for item in parse:
        term = getattr(item, "term", None)
        if term is not None and term.functor == "is_number":
            row_index = int(term.arguments[1][0].functor.removeprefix("t"))
            chosen_by_row[row_index] = float(term.arguments[0].functor)

    if len(chosen_by_row) != len(number_matrix):
        return None, None

    chosen_values = [chosen_by_row[i] for i in range(len(number_matrix))]
    try:
        chosen_indices = [domain.index(value) for domain, value in zip(number_matrix, chosen_values)]
    except ValueError:
        return None, None
    return chosen_values, chosen_indices


def run_deepstochlog_inference(crops, neural_outputs, model, processor, config, device):
    timeout_seconds = len(crops) * config["timeout_seconds_per_crop"]
    raw_rows = []
    domain_rows = []

    try:
        with timeout_after(timeout_seconds):
            number_matrix = []
            probability_matrix = []
            candidate_rows_by_crop = []

            for crop_index, crop in enumerate(crops):
                values, probabilities, candidate_rows, raw_candidate_rows = top_k_number_domain(
                    model,
                    processor,
                    crop,
                    config["k"],
                    device,
                    config["max_length"],
                )
                number_matrix.append(values)
                probability_matrix.append(probabilities)
                candidate_rows_by_crop.append(candidate_rows)
                raw_rows.extend({"crop_index": crop_index, **row} for row in raw_candidate_rows)
                domain_rows.extend({"crop_index": crop_index, **row} for row in candidate_rows)

            chosen_values, chosen_indices = deepstochlog_summation(number_matrix, probability_matrix)
            if chosen_values is None:
                return neural_outputs, True, False, True, False, None, raw_rows, domain_rows, None, None

            outputs = [
                candidate_rows_by_crop[crop_index][domain_index]["text"]
                for crop_index, domain_index in enumerate(chosen_indices)
            ]
            return outputs, False, False, False, False, None, raw_rows, domain_rows, chosen_values, chosen_indices
    except DeepStochLogTimeout:
        return neural_outputs, True, True, False, False, None, raw_rows, domain_rows, None, None
    except Exception as exc:
        return neural_outputs, True, False, False, True, repr(exc), raw_rows, domain_rows, None, None


def score_outputs(
    outputs,
    ground_truth_strings,
    runtime,
    defaulted_to_neural=False,
    timed_out=False,
    no_valid_parse=False,
    errored=False,
    error_message=None,
):
    correct, receipt_correct = compute_accuracy_generated_amounts(outputs, ground_truth_strings)
    return {
        "outputs": outputs,
        "runtime": runtime,
        "total_numbers": len(ground_truth_strings),
        "correct_numbers": correct,
        "number_accuracy": correct / len(ground_truth_strings) if ground_truth_strings else 0,
        "receipt_correct": receipt_correct,
        "defaulted_to_neural": bool(defaulted_to_neural),
        "timed_out": bool(timed_out),
        "no_valid_parse": bool(no_valid_parse),
        "errored": bool(errored),
        "error_message": error_message,
    }


def evaluate_methods(crops, ground_truth_strings, model, processor, config, device):
    result = {"neural": None, "deepstochlog": None}

    start = time.perf_counter()
    neural_outputs = neural_ocr_multiple_images(
        model,
        processor,
        crops,
        device,
        config.get("neural_max_new_tokens", config["max_length"]),
    )
    neural_runtime = time.perf_counter() - start
    result["neural"] = score_outputs(neural_outputs, ground_truth_strings, neural_runtime)

    if config["run_deepstochlog"]:
        start = time.perf_counter()
        (
            deepstochlog_outputs,
            defaulted,
            timed_out,
            no_valid_parse,
            errored,
            error_message,
            raw_rows,
            domain_rows,
            chosen_values,
            chosen_indices,
        ) = run_deepstochlog_inference(crops, neural_outputs, model, processor, config, device)
        deepstochlog_result = {
            **score_outputs(
                deepstochlog_outputs,
                ground_truth_strings,
                time.perf_counter() - start,
                defaulted_to_neural=defaulted,
                timed_out=timed_out,
                no_valid_parse=no_valid_parse,
                errored=errored,
                error_message=error_message,
            ),
            "chosen_values": chosen_values,
            "chosen_indices": chosen_indices,
        }
        if config.get("save_raw_top_k", False):
            deepstochlog_result["raw_top_k"] = raw_rows
        if config.get("save_filtered_domains", False):
            deepstochlog_result["filtered_domains"] = domain_rows
        result["deepstochlog"] = deepstochlog_result

    return result


def summarize_method(rows, method_name):
    rows = [row[method_name] for row in rows if row[method_name] is not None]
    if not rows:
        return None

    total_numbers = sum(row["total_numbers"] for row in rows)
    total_time = sum(row["runtime"] for row in rows)
    correct_numbers = sum(row["correct_numbers"] for row in rows)
    avg_runtime_per_receipt = total_time / len(rows)
    avg_runtime_per_ground_truth_number = total_time / total_numbers if total_numbers else 0
    return {
        "n_receipts": len(rows),
        "total_numbers": total_numbers,
        "correct_numbers": correct_numbers,
        "number_accuracy": correct_numbers / total_numbers if total_numbers else 0,
        "receipt_accuracy": mean(row["receipt_correct"] for row in rows),
        "avg_runtime_per_receipt_seconds": avg_runtime_per_receipt,
        "avg_runtime_per_ground_truth_number_seconds": avg_runtime_per_ground_truth_number,
        "default_rate": mean(row["defaulted_to_neural"] for row in rows),
        "timeout_rate": mean(row["timed_out"] for row in rows),
        "no_valid_parse_rate": mean(row["no_valid_parse"] for row in rows),
        "error_rate": mean(row["errored"] for row in rows),
    }


def summarize_run(rows, skipped_receipts, quality, seed):
    return {
        "quality": quality,
        "seed": seed,
        "n_receipts": len(rows),
        "n_skipped_receipts": len(skipped_receipts),
        "skipped_receipts": skipped_receipts,
        "neural": summarize_method(rows, "neural"),
        "deepstochlog": summarize_method(rows, "deepstochlog"),
    }


def mean_std(values):
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def aggregate_method(summaries, method_name):
    present = [summary[method_name] for summary in summaries if summary[method_name] is not None]
    if not present:
        return None

    metric_names = [
        "number_accuracy",
        "receipt_accuracy",
        "avg_runtime_per_receipt_seconds",
        "avg_runtime_per_ground_truth_number_seconds",
        "default_rate",
        "timeout_rate",
        "no_valid_parse_rate",
        "error_rate",
    ]
    return {name: mean_std([summary[name] for summary in present]) for name in metric_names}


def aggregate_summaries(summaries, qualities):
    return {
        "qualities": {
            str(quality): {
                "seeds": [summary["seed"] for summary in summaries if summary["quality"] == quality],
                "n_runs": sum(summary["quality"] == quality for summary in summaries),
                "neural": aggregate_method([summary for summary in summaries if summary["quality"] == quality], "neural"),
                "deepstochlog": aggregate_method(
                    [summary for summary in summaries if summary["quality"] == quality],
                    "deepstochlog",
                ),
            }
            for quality in qualities
        }
    }


def load_receipts(config):
    receipts = load_satisfying_examples_cord_v2(config["data_partition"])
    if config["nr_receipts"] is not None:
        receipts = receipts[: config["nr_receipts"]]
    return receipts


def evaluate_run(receipts, model, processor, config, run_dir, quality, seed, device):
    set_all_seeds(seed)
    rows = []
    skipped = []
    per_receipt_path = run_dir / f"per_receipt_quality_{quality}_seed_{seed}.json"

    for receipt_idx, receipt in enumerate(receipts):
        extracted = extract_number_crops_and_ground_truth(receipt, quality=quality)
        if extracted is None:
            skipped.append({"receipt_idx": receipt_idx})
            continue

        crops, ground_truth = extracted
        row = {
            "receipt_idx": receipt_idx,
            "quality": quality,
            "seed": seed,
            "ground_truth_strings": ground_truth,
            **evaluate_methods(crops, ground_truth, model, processor, config, device),
        }
        rows.append(row)
        write_json(per_receipt_path, rows)
        print(f"Quality {quality}, seed {seed}, receipt {receipt_idx} processed.")

    write_json(per_receipt_path, rows)
    summary = summarize_run(rows, skipped, quality, seed)
    write_json(run_dir / f"summary_quality_{quality}_seed_{seed}.json", summary)
    return summary


def main(config):
    output_root = config.get("output_root") or output_root_for(config["data_partition"])
    run_dir = make_run_dir(output_root)
    device = torch.device(config["device"]) if config["device"] else select_device()
    config = {**config, "output_root": str(output_root), "run_dir": str(run_dir), "resolved_device": str(device)}
    config_for_json = {**config, "model_name": str(config["model_name"])}
    write_json(run_dir / "config.json", config_for_json)

    receipts = load_receipts(config)
    print(f"Writing CORD-v2 DeepStochLog outputs to {run_dir}")
    print(f"Loaded {len(receipts)} receipts from CORD-v2 split '{config['data_partition']}'.")

    model, processor, _ = load_neural_ocr_model(device, model_name=config["model_name"])
    model.eval()

    summaries = [
        evaluate_run(receipts, model, processor, config, run_dir, quality, seed, device)
        for quality in config["qualities"]
        for seed in config["seeds"]
    ]
    aggregate = aggregate_summaries(summaries, config["qualities"])
    write_json(run_dir / "aggregate_summary.json", aggregate)
    print(f"Wrote aggregate summary to {run_dir / 'aggregate_summary.json'}")
    return aggregate


if __name__ == "__main__":
    config = {
        "data_partition": "val",
        "model_name": PROJECT_ROOT
        / "checkpoints"
        / "docile"
        / "finetuning"
        / "pretrained_trocr_base_printed"
        / "final_model",
        "nr_receipts": 50,
        "qualities": [10],
        "seeds": [0],
        "run_deepstochlog": True,
        "k": 5,
        "max_length": 20,
        "neural_max_new_tokens": 20,
        "timeout_seconds_per_crop": 1.0,
        "save_raw_top_k": False,
        "save_filtered_domains": False,
        "device": None,  # Set manually, e.g. "cuda:3"; use None for auto-select.
    }
    main(config)
