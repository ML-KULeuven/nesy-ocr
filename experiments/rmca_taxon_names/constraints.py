import json
from pathlib import Path

import regex


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
DATA_DIR = PROJECT_ROOT / "data" / "rmca_taxon_names"


def load_resource_taxon_names():
    path = DATA_DIR / "taxon_names.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data["all_taxon_names"])


def load_ground_truth_taxon_names(partitions=("val", "test")):
    taxon_names = set()
    for partition in partitions:
        for path in sorted((DATA_DIR / partition).glob("*/ground_truth.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            taxon_names.add(data["label"]["taxon_name"])
    return taxon_names


def load_taxon_name_set():
    return load_resource_taxon_names() | load_ground_truth_taxon_names()


def load_taxon_name_list():
    return sorted(load_taxon_name_set(), key=str.lower)


def taxon_name_to_pattern(taxon_name):
    pattern = []
    previous_was_alpha = False
    for character in taxon_name:
        is_word_initial = character.isalpha() and not previous_was_alpha
        lower = character.lower()
        upper = character.upper()
        if is_word_initial and len(lower) == 1 and len(upper) == 1 and lower != upper:
            pattern.append(f"[{regex.escape(lower)}{regex.escape(upper)}]")
        else:
            pattern.append(regex.escape(character))
        previous_was_alpha = character.isalpha()
    return "".join(pattern)


TAXON_NAME_SET = load_taxon_name_set()
TAXON_NAME_PATTERN = regex.compile(
    r"(?:{})".format("|".join(taxon_name_to_pattern(name) for name in sorted(TAXON_NAME_SET)))
)


def is_complete_sequence(token_ids, eos_token_id: int = 2) -> bool:
    return len(token_ids) > 0 and token_ids[-1] == eos_token_id


def token_sequence_to_string(tokens):
    return "".join(tokens).replace("Ġ", " ").replace("</s>", "").replace("<s>", "")


def matches_any_taxon_name(prefix, pattern=TAXON_NAME_PATTERN):
    return pattern.fullmatch(prefix, partial=False) is not None


def matches_any_taxon_name_prefix(prefix, pattern=TAXON_NAME_PATTERN):
    return pattern.fullmatch(prefix, partial=True) is not None


def is_consistent(node, constraints=None):
    token_id_sequence = node.partial_sequences_token_ids[0]
    prefix = token_sequence_to_string(node.partial_sequences_tokens[0])

    if is_complete_sequence(token_id_sequence):
        return matches_any_taxon_name(prefix)
    else:
        return matches_any_taxon_name_prefix(prefix)


if __name__ == "__main__":
    from neurosymbolic_ocr.node import Node

    taxon_name_set = load_taxon_name_set()
    print(len(taxon_name_set))

    examples = {
        "Gymnobucco bonapartei bonapartei": (True, True),
        "gymnobucco bonapartei bonapartei": (True, True),
        "Gymnobucco Bonapartei Bonapartei": (True, True),
        "Gymnobucco bona": (False, True),
        "gymnobucco Bona": (False, True),
        "Definitely not a taxon": (False, False),
    }

    for prefix, (expected_full, expected_prefix) in examples.items():
        full_result = matches_any_taxon_name(prefix)
        prefix_result = matches_any_taxon_name_prefix(prefix)
        print(f"{prefix!r}: full={full_result}, prefix={prefix_result}")
        assert full_result is expected_full
        assert prefix_result is expected_prefix

    node_examples = [
        (
            "valid partial prefix",
            Node([[0, 10]], [["Gymnobucco bona"]]),
            True,
        ),
        (
            "complete exact taxon name",
            Node([[0, 10, 2]], [["Gymnobucco bonapartei bonapartei"]]),
            True,
        ),
        (
            "complete prefix only",
            Node([[0, 10, 2]], [["Gymnobucco bona"]]),
            False,
        ),
        (
            "invalid prefix",
            Node([[0, 10]], [["Definitely not a taxon"]]),
            False,
        ),
        (
            "incomplete valid taxon name",
            Node([[0, 10]], [['<s>', 'Lim', 'n', 'oc', 'or', 'ax', 'ĠFl', 'av', 'iro', 'stra']]),
            True,
        ),
    ]

    for description, node, expected in node_examples:
        result = is_consistent(node)
        print(f"{description}: {result}")
        assert result is expected
