from cpmpy import *
import sys
from pathlib import Path

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    path = str(path)
    if path not in sys.path:
        sys.path.insert(0, path)

from neurosymbolic_ocr.constraints import Constraint, FormulaConstraint
from neurosymbolic_ocr.node import Node
import numpy as np
import re


##### Functions constraint checking #####


EOS_ID = 2  # </s>


def is_complete_sequence(partial_sequence_token_ids):
    return len(partial_sequence_token_ids) > 0 and partial_sequence_token_ids[-1] == EOS_ID


def to_int(s, default=None):
    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", str(s))
    return int(float(match.group().replace(",", ""))) if match else default


def is_satisfiable_VLM_simple(generated_dict):
    try:
        line_totals = [to_int(s) for s in generated_dict["line_totals"]]
        subtotal = to_int(generated_dict["subtotal"])
        return sum(line_totals) == subtotal
    except Exception:
        return False


def always_satisfiable(*args, **kwargs):
    return True


def get_single_query_satisfiability(name):
    if callable(name):
        return name
    if name == "always":
        return always_satisfiable
    if name == "receipt_sum":
        return is_satisfiable_vlm_receipt_single_query
    raise ValueError(f"Unknown single-query satisfiability constraint: {name}")


def create_vector_with_mask(prefix, name, length):
    vec = intvar(0, 9, shape=(length,), name=f"{name}_vec")
    mask = intvar(0, 1, shape=(length,), name=f"{name}_mask")
    assert isinstance(vec, np.ndarray), "Vector must be an array of IntVar, not a single IntVar." + f"{prefix}: prefix {length}: length"
    constraints = []

    for i, ch in enumerate(prefix):
        constraints.append(vec[i] == int(ch))
        constraints.append(mask[i] == 1)

    for i in range(1, length):
        constraints.append(mask[i] <= mask[i - 1])

    # constraints.append(vec[0] != 0)

    return vec, mask, constraints


def digit_value(vec, mask):
    val = 0
    for i in range(len(vec)):
        val *= (9 * mask[i] + 1)
        val += vec[i] * mask[i]
    return val
    

def line_totals_is_complete(line_totals):
    return "]" in line_totals


def subtotal_is_complete(subtotal):
    return "}" in subtotal


def token_list_to_string_vlm(token_list):
    return "".join(token_list).replace("Ġ", " ").replace("Ċ", "\n")


def extract_numbers_with_status(text: str) -> list[tuple[int, bool]]:
    """
    Extract numbers from a partially generated response.

    Returns:
        [(number_as_int, completed), ...]

    Non-digit characters inside numbers are removed before converting to int.
    A number is incomplete if it has no closing ".
    """
    results = []

    # Completed numbers: "123", "1,234", "12.34"
    for m in re.finditer(r'"([^"]*)"', text):
        digits = re.sub(r"\D", "", m.group(1))
        if digits:
            results.append((int(digits), True))

    # Incomplete number: last opening " with no closing "
    last_quote = text.rfind('"')
    if last_quote != -1 and text.count('"', last_quote) == 1:
        digits = re.sub(r"\D", "", text[last_quote + 1:])
        if digits:
            results.append((int(digits), False))

    return results
    

def is_satisfiable_VLM_receipt_constraint(node, max_summands=20, max_number_length=16):
    try: 
        # Extract numbers from strings
        line_totals_tokens = node.partial_sequences_tokens[0]
        generated_summands = extract_numbers_with_status("".join(line_totals_tokens))
        if line_totals_is_complete(("".join(line_totals_tokens))):
            max_summands = len(generated_summands)

        subtotal_tokens = node.partial_sequences_tokens[-1]
        extracted_subtotal = extract_numbers_with_status("".join(subtotal_tokens))
        if len(extracted_subtotal)==0:
            empty_subtotal = True
            if subtotal_is_complete("".join(subtotal_tokens)):
                return False
        else:
            empty_subtotal = False
            generated_subtotal, generated_subtotal_completed = extracted_subtotal[0]

        # Make CPMpy model
        constraints = []
        summands = []

        for summand, completed in generated_summands:
            if completed:
                summand_variable = intvar(0, 10 ** max_number_length - 1, name=f"{summand}_complete")
                constraints.append(summand_variable==summand)
                summands.append(summand_variable)
            else:
                vec, mask, constr = create_vector_with_mask(str(summand), f"{summand}_incomplete", max_number_length)
                constraints.extend(constr)
                val = digit_value(vec, mask)
                summands.append(val)
        
        for i in range(0, max_summands - len(summands)):
            summands.append(intvar(0, 10 ** max_number_length - 1, name=f"empty_summand_{i}"))

        if empty_subtotal:
            subtotal = intvar(0, 10 ** max_number_length - 1, name=f"subtotal")
        else:
            if generated_subtotal_completed:
                subtotal = intvar(0, 10 ** max_number_length - 1, name=f"subtotal")
                constraints.append(subtotal==generated_subtotal)
            else:
                vec, mask, constr = create_vector_with_mask(str(generated_subtotal), f"subtotal", max_number_length)
                constraints.extend(constr)
                subtotal = digit_value(vec, mask)

        constraints.append(sum(summands)==subtotal)

        # Constraint solving
        model = Model(constraints)
        if model.solve():
            # print("SATISFIABLE\n")
            # for val in summands:
            #     print(f"summand: {val.value()}")
            # print(f"subtotal: {subtotal.value()}")
            return True
        else:
            # print("UNSATISFIABLE")
            return False

    except Exception:
        return False
    

def extract_line_totals_segment(text):
    line_totals_match = re.search(r'"?line_totals"?\s*:\s*\[', text)
    if line_totals_match is None:
        return None, False, None

    list_start = line_totals_match.end()
    list_end = text.find("]", list_start)
    if list_end == -1:
        return text[list_start:], False, None

    return text[list_start:list_end], True, list_end + 1


def extract_subtotal_fragment(text, start=0):
    subtotal_match = re.search(r'"?subtotal"?\s*:', text[start:])
    if subtotal_match is None:
        return None, False

    value_start = start + subtotal_match.end()
    while value_start < len(text) and text[value_start].isspace():
        value_start += 1

    quoted = value_start < len(text) and text[value_start] == '"'
    if quoted:
        value_start += 1
        value_end = text.find('"', value_start)
        if value_end == -1:
            return text[value_start:], False
        return text[value_start:value_end], True

    value_end = value_start
    while value_end < len(text) and text[value_end] not in ",}":
        value_end += 1
    return text[value_start:value_end], value_end < len(text)


def amount_digits(text):
    return re.sub(r"\D", "", text)
    

def is_satisfiable_vlm_receipt_single_query(node):
    """
    Simple function when output query is single token sequence. 
    First try to extract all line_totals, then try to extract subtotal. 
    If line_totals is not complete, we return True, since we cannot yet check the constraint.
    If line_totals is complete but subtotal is not complete, we check if subtotal is a prefix of the sum of line_totals.
    If both are complete, we check if they are equal.
    """
    generated_tokens = node.partial_sequences_tokens[0]
    generated_text = token_list_to_string_vlm(generated_tokens)

    line_totals_segment, line_totals_complete, line_totals_end = extract_line_totals_segment(generated_text)
    if not line_totals_complete:
        return True

    line_totals = extract_numbers_with_status(line_totals_segment)
    if not line_totals or not all(completed for _, completed in line_totals):
        return False

    expected_subtotal = sum(amount for amount, _ in line_totals)
    expected_digits = str(expected_subtotal)

    subtotal_fragment, subtotal_complete = extract_subtotal_fragment(generated_text, line_totals_end)
    if subtotal_fragment is None:
        return True

    subtotal_digits = amount_digits(subtotal_fragment)
    if not subtotal_digits:
        return True

    if not subtotal_complete:
        return expected_digits.startswith(subtotal_digits)

    return subtotal_digits == expected_digits

if __name__ == "__main__":
    # Example usage
    node = Node([], [["10", "6", " , ", "32"], ["1", "12", "9"]])
    print(is_satisfiable_VLM_receipt_constraint(node))   # True
    node = Node([], [["10", "6", " ", "23", "3]"], ["1", "12", "9", "}"]])
    print(is_satisfiable_VLM_receipt_constraint(node))   # False
    node = Node([], [["10", "6", " , ", "32"], []])
    print(is_satisfiable_VLM_receipt_constraint(node))   # True

    print(extract_numbers_with_status('"test" "32", "2.3", "43", subtotal: "234,0'))
        
