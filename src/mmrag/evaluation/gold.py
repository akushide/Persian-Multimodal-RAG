"""Gold annotation parsing and validation helpers."""
from __future__ import annotations

from collections.abc import Mapping, Sequence


SCORABLE_STATUSES = {"reviewed", "adjudicated"}
REQUIRED_FIELDS = {"qid", "question", "gold_answer", "gold_evidence_ids", "annotation_status"}


def parse_evidence_ids(value) -> list[str]:
    """Accept CSV semicolon-delimited strings or JSON/list values."""
    if value is None:
        return []
    if isinstance(value, str):
        values = value.split(";")
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = value
    else:
        raise ValueError("gold_evidence_ids must be a semicolon string or a list")
    result = []
    seen = set()
    for item in values:
        evidence_id = str(item).strip()
        if evidence_id and evidence_id not in seen:
            seen.add(evidence_id)
            result.append(evidence_id)
    return result


def validate_question_record(record: Mapping) -> list[str]:
    """Return validation errors for one question/gold record."""
    errors = []
    missing = sorted(field for field in REQUIRED_FIELDS if field not in record)
    if missing:
        errors.append("missing required fields: " + ", ".join(missing))
        return errors
    if not str(record.get("qid", "")).strip():
        errors.append("qid must not be empty")
    if not str(record.get("question", "")).strip():
        errors.append("question must not be empty")
    try:
        evidence_ids = parse_evidence_ids(record.get("gold_evidence_ids"))
    except ValueError as exc:
        errors.append(str(exc))
        evidence_ids = []
    status = str(record.get("annotation_status", "")).strip().lower()
    if status in SCORABLE_STATUSES and not evidence_ids:
        errors.append("reviewed/adjudicated records require at least one gold evidence ID")
    if status not in {"draft", "reviewed", "adjudicated", "illustrative"}:
        errors.append("annotation_status must be draft, reviewed, adjudicated, or illustrative")
    return errors


def is_scorable(record: Mapping) -> bool:
    return str(record.get("annotation_status", "")).strip().lower() in SCORABLE_STATUSES
