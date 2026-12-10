import sys
from pathlib import Path

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    path = str(path)
    if path not in sys.path:
        sys.path.insert(0, path)

from neurosymbolic_ocr.constraints import Constraint
from neurosymbolic_ocr.node import Node
import re


##### Functions constraint checking #####


EOS_ID = 2  # </s>


def is_complete_sequence(partial_sequence_token_ids):
    return len(partial_sequence_token_ids) > 0 and partial_sequence_token_ids[-1] == EOS_ID


def to_string(token_sequence):
    joined = ''.join(token_sequence)
    return joined


def is_satisfiable(node, constraints=None):
    prefix_0 = to_string(node.partial_sequences_tokens[0])
    prefix_1 = to_string(node.partial_sequences_tokens[1])
    return prefix_0.startswith(prefix_1) or prefix_1.startswith(prefix_0)


def is_satisfiable_simple(node, constraints=None):
    if not is_complete_sequence(node.partial_sequences_token_ids[0]) or not is_complete_sequence(node.partial_sequences_token_ids[1]):
        return True
    else:
        prefix_0 = to_string(node.partial_sequences_tokens[0])
        prefix_1 = to_string(node.partial_sequences_tokens[1])
        return prefix_0 == prefix_1
    

if __name__ == "__main__":
    # Example usage
    node = Node([[0, 3, 3], [0, 3, 3, 2]], [["10", "6"], ["-4"]])
    print(is_satisfiable(node))   # False
    print(is_satisfiable_simple(node))   # True

    node = Node([[0, 3, 3, 2], [0, 3, 3, 2]], [["10", "6"], ["1"]])
    print(is_satisfiable(node))   # True
    print(is_satisfiable_simple(node))   # False
