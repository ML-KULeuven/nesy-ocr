from cpmpy import *
import sys
from pathlib import Path

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    path = str(path)
    if path not in sys.path:
        sys.path.insert(0, path)

from neurosymbolic_ocr.constraints import Constraint, FormulaConstraint, solve, ortools_presolve
from neurosymbolic_ocr.node import Node
import numpy as np
import re


##### Functions constraint checking #####


MAX_LEN = 11
FRACTIONAL_LEN = 3
EOS_ID = 2  # </s>


def is_complete_sequence(partial_sequence_token_ids):
    return len(partial_sequence_token_ids) > 0 and partial_sequence_token_ids[-1] == EOS_ID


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


def handle_prefix(prefix, name, is_complete=False):
    """
    Parses signed decimal prefix string and returns:
    - list of vecs and masks
    - list of constraints
    - scaled integer value (multiplied by 10^FRACTIONAL_LEN)
    """
    vecs = []
    masks = []
    constraints = []

    # Sign detection
    is_negative = prefix.startswith('-')
    if is_negative:
        prefix = prefix[1:]

    if "." in prefix:
        int_part, frac_part = prefix.split(".")
        frac_len = len(frac_part)
        if frac_len > FRACTIONAL_LEN:
                return None  # Exceeds allowed fractional length
        clean_prefix = int_part + frac_part

        if is_complete:
            clean_prefix += (FRACTIONAL_LEN - frac_len) * '0'
            total_len = len(int_part) + FRACTIONAL_LEN
        else:
            total_len = len(clean_prefix) - frac_len + FRACTIONAL_LEN

        vec, mask, constr = create_vector_with_mask(clean_prefix, f"{name}_total", total_len)
        vecs.append(vec)
        masks.append(mask)
        constraints.extend(constr)
        val = digit_value(vec, mask)

    else:
        if is_complete:
            vec_int, mask_int, constr_int = create_vector_with_mask(prefix, f"{name}_int", len(prefix))
            vecs.append(vec_int)
            masks.append(mask_int)
            constraints.extend(constr_int)
            val = digit_value(vec_int, mask_int) * 10 ** FRACTIONAL_LEN
        else:
            vec_int, mask_int, constr_int = create_vector_with_mask(prefix, f"{name}_int", MAX_LEN)
            vecs.append(vec_int)
            masks.append(mask_int)
            constraints.extend(constr_int)

            vec_frac, mask_frac, constr_frac = create_vector_with_mask("", f"{name}_frac", FRACTIONAL_LEN)
            vecs.append(vec_frac)
            masks.append(mask_frac)
            constraints.extend(constr_frac)

            val = digit_value(vec_int, mask_int) * 10 ** FRACTIONAL_LEN + digit_value(vec_frac, mask_frac)

    if is_negative:
        val = -val

    return vecs, masks, constraints, val


def to_number_string(token_sequence):
    joined = ''.join(token_sequence)
    cleaned = re.sub(r'[^0-9\-]', '', joined)
    if '(' in joined and not cleaned.startswith('-'):
        cleaned = '-' + cleaned
    if cleaned == '-' and token_sequence[-1] == '</s>':
        cleaned = '0'
    return cleaned


def generate_character_level_constraints(node, constraints):
    # Turn sequences of tokens into number strings and check completeness of each sequence
    number_strings = []
    for i, number_sequence in enumerate(node.partial_sequences_tokens):
        number_string = to_number_string(number_sequence)
        if len(number_string) > MAX_LEN:
            return False 
        if number_sequence[-1] == '</s>':
            number_strings.append((number_string, True))
        elif number_string == "":
            number_strings.append("empty_number_sequence")
        else:
            number_strings.append((number_string, False))

    # Create all constraints on number formatting
    all_vecs = []
    all_masks = []
    all_constraints = []
    all_values = []

    for i, prefix in enumerate(number_strings):
        if prefix == "empty_number_sequence":
            all_values.append(intvar(-10 ** MAX_LEN, 10 ** MAX_LEN, name=f"arg_{i}"))
        else:
            prefix_string, prefix_is_complete = prefix
            result = handle_prefix(prefix_string, f"arg_{i}", prefix_is_complete)
            if result is None:
                return False  # Invalid due to fractional length
            vecs, masks, number_constraints, val = result
            all_vecs.extend(vecs)
            all_masks.extend(masks)
            all_constraints.extend(number_constraints)
            all_values.append(val)

    # Create all other constraints
    for constraint in constraints:
        if constraint.constraint_type == "SUM":
            arguments = [all_values[i] for i in constraint.arguments]
            all_constraints += [sum(arguments) == all_values[constraint.result]]
        if constraint.constraint_type == "SUBTRACT":
            negative_arguments = [all_values[i] for i in constraint.arguments[1:]]
            all_constraints += [all_values[constraint.arguments[0]] - sum(negative_arguments) == all_values[constraint.result]]

    return all_constraints


def is_valid_partial_token_sequence(sequence):
    tokens = sequence
    if len(tokens) <= 1:
        return True
    core_tokens = tokens[1:]
    if not core_tokens:
        return True

    if core_tokens[-1] == '</s>':
        core_tokens = core_tokens[:-1]
        text = ''.join(core_tokens)
        try:
            int_number = int(to_number_string(tokens))
        except:
            return False
    else:
        text = ''.join(core_tokens)

    # Basic whitelist + no digit-Ġ-digit
    if not re.fullmatch(r"[Ġ\d.,\-RpRprP]*", text):
        return False
    if re.search(r"\dĠ\d", text):
        return False

    # Disallow misplaced '-'
    if '-' in text and not text.startswith(('-', 'Ġ-', 'Rp-', 'RP-', 'ĠRp-', 'ĠRP-')):
        return False
    if text.count('-')> 1:
        return False

    # Peel off Ġ, parens, minus & ONE currency prefix
    t = text.lstrip("Ġ")
    if t.startswith("(") and t.endswith(")"):
        t = t[1:-1]
        if "(" in t or ")" in t:
            return False
    if t.startswith("-"):
        t = t[1:]
    for sym in ("Rp.", "RP.", "Rp", "RP"):
        if t.startswith(sym):
            t = t[len(sym):]
            break

    # If there are *any* letters left at all, we fail
    if re.search(r"[A-Za-z]", t):
        return False

    # No bare leading dot
    if t.startswith("."):
        return False

    # Disallow numbers with a leading zero, except if the entire value is exactly "0"
    if re.match(r'^0\d', t):
        return False

    return True


##### Main functions to check consistency of constraints given the node's partial sequences #####


def is_satisfiable(node, constraints):
    """
    Checks if the node's partial sequences satisfy the given constraints.
    Returns True if satisfiable, False otherwise.
    """
    if any(not is_valid_partial_token_sequence(seq) for seq in node.partial_sequences_tokens):
        return False
    else:
        return solve(generate_character_level_constraints(node, constraints))


def is_satisfiable_simple(node, constraints):
    """
    Checks if the node's partial sequences satisfy the given constraints.
    Returns True if satisfiable, False otherwise.
    """
    def _constraint_checking_simple(node, constraints):
        """
        Checks if the node's partial sequences satisfy the given constraint.
        Returns True if satisfiable, False otherwise.
        """
        constraint = constraints[0]

        # Only check if the sequences are complete
        if any(not is_complete_sequence(node.partial_sequences_token_ids[i]) for i in constraint.arguments) or not is_complete_sequence(node.partial_sequences_token_ids[constraint.result]):
            return True

        numerical_values_arguments = [to_number_string(node.partial_sequences_tokens[i]) for i in constraint.arguments]
        numerical_value_result = to_number_string(node.partial_sequences_tokens[constraint.result])

        if constraint.constraint_type == "SUM":
            sum_value = sum([int(val) for val in numerical_values_arguments if val != ""])
            if sum_value == int(numerical_value_result):
                return True

        return False

    if any(not is_valid_partial_token_sequence(seq) for seq in node.partial_sequences_tokens):
        return False
    else:
        return _constraint_checking_simple(node, constraints)


def is_consistent_constraint_propagation(node, constraints):
    """
    Checks if the node's partial sequences are consistent with the given constraints.
    Returns True if consistent, False otherwise.
    """
    if any(not is_valid_partial_token_sequence(seq) for seq in node.partial_sequences_tokens):
        return False
    else:
        try:
            return ortools_presolve(generate_character_level_constraints(node, constraints))
        except Exception:
            return False
    

if __name__ == "__main__":
    constraint = FormulaConstraint("SUM", [0, 1], 2)

    # Example usage
    print("Testing full constraint solving:")
    node = Node([], [["10", "6"], ["-4"], ["104"], ["1", "12", "9"], ["-305"]])
    print(is_satisfiable(node, [constraint]))   # False
    node2 = Node([], [["10", "6"], ["2"], ["108"], ["1", "12g", "9"], ["-305"]])
    print(is_satisfiable(node2, [constraint]))  # False
    node3 = Node([], [["10", "6"], ["2"], ["10"], ["0"], ["0"]])
    print(is_satisfiable(node3, [constraint]))  # True

    # Example with simple constraints
    print("Testing simple constraint checking:")
    node = Node([[0, 3, 3, 2], [0, 3, 3, 2], [0, 3, 3, 2], [0, 3, 3, 2], [0, 3, 3, 2]], [["10", "6"], ["-4"], ["104"], ["1", "12", "9"], ["-305"]])
    print(is_satisfiable_simple(node, [constraint]))   # False
    node2 = Node([[0, 3, 3, 2], [0, 3, 3, 2], [0, 3, 3, 2], [0, 3, 3, 2], [0, 3, 3, 2]], [["10", "6"], ["-2"], ["104"], ["1", "12", "9"], ["-305"]])
    print(is_satisfiable_simple(node2, [constraint]))  # True
    node3 = Node([[0, 3, 3], [0, 3, 3, 2], [0, 3, 3, 2], [0, 3, 3, 2], [0, 3, 3, 2]], [["10"], ["2"], ["108"], ["1", "12", "9"], ["-305"]])
    print(is_satisfiable_simple(node3, [constraint]))  # True

    # Example with constraint propagation
    print("Testing constraint propagation:")
    node = Node([], [["10", "6"], ["-4"], ["104"], ["1", "12", "9"], ["305"]])
    print(is_consistent_constraint_propagation(node, [constraint]))
    node2 = Node([], [["10", "6"], ["2"], ["108"], ["1", "12g", "9"], ["-305"]])
    print(is_consistent_constraint_propagation(node2, [constraint]))  # False
    node3 = Node([], [["10", "6"], ["2"], ["10"], ["0"], ["0"]])
    print(is_consistent_constraint_propagation(node3, [constraint]))  # True
    node4 = Node([], [["10", "6", '</s>'], ["-4"], ["104"]])
    print(is_consistent_constraint_propagation(node4, [constraint]))   # False
