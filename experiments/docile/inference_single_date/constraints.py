from dataclasses import dataclass
from datetime import date, datetime
import re
from typing import Iterable

from dateutil import parser as date_parser
import regex


##### Constraints on date formatting and date_due >= date_issue #####


DATE_PATTERNS = [
    # Numeric month-first dates, e.g. "01/09/1999" and "1/9/1999".
    r"(?:0?[1-9]|1[0-2])(?:\s*[/|,\-]\s*|\s+)(?:0?[1-9]|[12]\d|3[01])(?:\s*[/|,\-]\s*|\s+)(?:19[5-9]\d|20(?:0\d|1\d|2[0-6]))",
    # Numeric month-first dates with two-digit years, e.g. "01/09/99" and "1/9/99".
    r"(?:0?[1-9]|1[0-2])(?:\s*[/|,\-]\s*|\s+)(?:0?[1-9]|[12]\d|3[01])(?:\s*[/|,\-]\s*|\s+)(?:[5-9]\d|[01]\d|2[0-6])",
    # Numeric day-first dates, e.g. "17.07.2001" and "17/07/2001".
    r"(?:0?[1-9]|[12]\d|3[01])(?:\s*[./|,\-]\s*|\s+)(?:0?[1-9]|1[0-2])(?:\s*[./|,\-]\s*|\s+)(?:19[5-9]\d|20(?:0\d|1\d|2[0-6]))",
    # Numeric day-first dates with two-digit years, e.g. "17.07.01".
    r"(?:0?[1-9]|[12]\d|3[01])(?:\s*[./|,\-]\s*|\s+)(?:0?[1-9]|1[0-2])(?:\s*[./|,\-]\s*|\s+)(?:[5-9]\d|[01]\d|2[0-6])",
    # Month-name-first dates with four-digit years, e.g. "January 9, 1999".
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s*(?:[/|,\-]\s*)?(?:0?[1-9]|[12]\d|3[01])(?:\s*[/|,\-]\s*|\s+)(?:19[5-9]\d|20(?:0\d|1\d|2[0-6]))",
    # Month-name-first dates with two-digit years, e.g. "Jan 9/99" and "JAN9/99".
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s*(?:[/|,\-]\s*)?(?:0?[1-9]|[12]\d|3[01])(?:\s*[/|,\-]\s*|\s+)(?:[5-9]\d|[01]\d|2[0-6])",
    # Month-name-first dates with ordinal suffixes, e.g. "Jan 12th, 1999".
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s*(?:[/|,\-]\s*)?(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)(?:\s*[/|,\-]\s*|\s+)(?:19[5-9]\d|20(?:0\d|1\d|2[0-6]))",
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s*(?:[/|,\-]\s*)?(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)(?:\s*[/|,\-]\s*|\s+)(?:[5-9]\d|[01]\d|2[0-6])",
    # Day-first dates with a month name, e.g. "9-Jan-99" and "09-JAN-1999".
    r"(?:0?[1-9]|[12]\d|3[01])(?:\s*[/|,\-]\s*|\s+)(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s*[/|,\-]\s*|\s+)(?:19[5-9]\d|20(?:0\d|1\d|2[0-6]))",
    r"(?:0?[1-9]|[12]\d|3[01])(?:\s*[/|,\-]\s*|\s+)(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s*[/|,\-]\s*|\s+)(?:[5-9]\d|[01]\d|2[0-6])",
    # Day-first dates with ordinal suffixes, e.g. "15th November, 1999".
    r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s*[/|,\-]\s*|\s+)(?:19[5-9]\d|20(?:0\d|1\d|2[0-6]))",
    r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s*[/|,\-]\s*|\s+)(?:[5-9]\d|[01]\d|2[0-6])",
    # Year-first dates, e.g. "2002-01-31".
    r"(?:19[5-9]\d|20(?:0\d|1\d|2[0-6]))\s*[/|,\-]\s*(?:0?[1-9]|1[0-2])\s*[/|,\-]\s*(?:0?[1-9]|[12]\d|3[01])",
    # Month and year only, interpreted as the first day of the month, e.g. "December 1999".
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(?:19[5-9]\d|20(?:0\d|1\d|2[0-6]))",
]
DATE_PATTERNS = [regex.compile(pattern, regex.IGNORECASE) for pattern in DATE_PATTERNS]


def matches_any_date_prefix(
    prefix: str,
    patterns: Iterable[regex.Pattern]=DATE_PATTERNS,
) -> bool:
    """Return whether a prefix can match at least one complete date pattern.

    A complete match also returns ``True`` because every complete date is a
    valid prefix at the end of decoding. The caller must provide text without
    model-specific special tokens.
    """
    return any(pattern.fullmatch(prefix, partial=True) is not None for pattern in patterns)


def normalize_date_text(text: str) -> str:
    text = text.replace("Ġ", " ").replace("</s>", "").replace("<s>", "")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r",(?=\d{2,4}\b)", ", ", text)
    text = re.sub(r"(?i)\bDUE\s+ON\s+OR\s+BEFORE\b", "", text).strip()
    text = re.sub(r"(?i)^([A-Z]{3,9})(\d{1,2})/(\d{2,4})$", r"\1 \2 \3", text)
    if re.fullmatch(r"\d{1,2}(?:\s*[|l]\s*|\s+)\d{1,2}(?:\s*[|l]\s*|\s+)\d{2,4}", text):
        text = re.sub(r"\s*[|l]\s*|\s+", "/", text)
    return text


def parse_date_text(text: str) -> date | None:
    """Parse a DocILE date label into a calendar date.

    The parser accepts common numeric and written date formats after applying
    ``normalize_date_text``. Ambiguous numeric dates use month/day/year order,
    so ``"12/09/99"`` becomes ``date(1999, 12, 9)``. Unambiguous
    day/month/year dates, such as ``"17.07.01"``, can still parse as
    day-first because month 17 is impossible.

    Returns:
        A ``datetime.date`` value, whose ISO string representation is
        ``YYYY-MM-DD`` (for example, ``1999-12-09``), or ``None`` when the
        input cannot be interpreted as a complete date.
    """
    text = normalize_date_text(text)
    if not text or not re.search(r"\d", text):
        return None

    try:
        parsed = date_parser.parse(
            text,
            dayfirst=False,
            yearfirst=bool(re.match(r"^\d{4}[-/]", text)),
            fuzzy=False,
            default=datetime(2000, 1, 1),
        )
    except (OverflowError, ValueError):
        return None
    return parsed.date()


def is_complete_sequence(token_ids, eos_token_id: int = 2) -> bool:
    return len(token_ids) > 0 and token_ids[-1] == eos_token_id


def token_sequence_to_string(tokens):
    return "".join(tokens).replace("Ġ", " ").replace("</s>", "").replace("<s>", "")


def is_consistent(node, constraints):
    """Check formatting of date prefixes. If date is complete, check range

    ``constraints`` is accepted for compatibility with the shared constrained
    decoding API but is intentionally unused.
    """
    for i, partial_token_sequence in enumerate(node.partial_sequences_tokens):
        date_prefix = token_sequence_to_string(partial_token_sequence)

        if not matches_any_date_prefix(date_prefix, DATE_PATTERNS):
            return False
        
        if is_complete_sequence(node.partial_sequences_token_ids[i]):
            generated_date = parse_date_text(date_prefix)
            if generated_date is None:
                return False
            if not date(1950, 1, 1) <= generated_date <= date(2026, 1, 1):
                return False
            
    return True


def is_consistent_formatting_only(node, constraints):
    """Check formatting of date prefixes.

    ``constraints`` is accepted for compatibility with the shared constrained
    decoding API but is intentionally unused.
    """
    for i, partial_token_sequence in enumerate(node.partial_sequences_tokens):
        date_prefix = token_sequence_to_string(partial_token_sequence)

        if not matches_any_date_prefix(date_prefix, DATE_PATTERNS):
            return False
            
    return True


if __name__ == "__main__":
    from neurosymbolic_ocr.node import Node

    examples = {
        # Complete dates
        "01/09/1999": True,
        "1/9/1999": True,
        "January 9, 1999": True,
        "Mar. 27, 2022": True,
        "AUG. 30,2020": True,
        "JUN 10 2001": True,
        "Jan 9/99": True,
        "Jan 12th, 1999": True,
        "JAN9/99": True,
        "01/09/99": True,
        "12 26 01": True,
        "13/09/1999": True,
        "17.07.01": True,
        "17/07/2001": True,
        "9-Jan-99": True,
        "30 JUL 99": True,
        "15th November, 1999": True,
        "09-JAN-1999": True,
        "2002-01-31": True,
        "December 1999": True,
        "JUN 10 2001": True,
        "OCTOBER 9, 1999": True,
        # Alternative separators
        "1|9|1999": True,
        "Jan-9-99": True,
        "9|JAN|1999": True,
        # Valid decoding prefixes
        "Janu": True,
        "January 9, 19": True,
        "Mar. 27, 20": True,
        "JUN 10 20": True,
        "2002-01-": True,
        "01/09/20": True,
        "12 26 0": True,
        "30 JUL 9": True,
        # Prefixes that cannot become a supported date
        "01/32/1999": False,
        "01/09/2027": False,
        "not a date": False,
    }

    for prefix, expected in examples.items():
        result = matches_any_date_prefix(prefix)
        print(f"{prefix!r}: {result} (expected {expected})")
        assert result is expected

    assert parse_date_text("AUG. 30,2020") == date(2020, 8, 30)
    assert parse_date_text("Jan 12th, 1999") == date(1999, 1, 12)
    assert parse_date_text("15th November, 1999") == date(1999, 11, 15)
    assert parse_date_text("December 1999") == date(1999, 12, 1)
    assert parse_date_text("13/09/1999") == date(1999, 9, 13)
    assert parse_date_text("17.07.01") == date(2001, 7, 17)
    assert parse_date_text("10/04/2019") == date(2019, 10, 4)
