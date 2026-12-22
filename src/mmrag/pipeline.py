from .common import read_jsonl, write_jsonl
from .retrievers import TextRetriever, ClipPageRetriever, rrf_fuse


VALID_METHODS = {"text", "visual", "hybrid"}


def validate_retrieval_config(method, retrieval_k, final_k):
    """Validate method and candidate/final depths before loading any models."""
    if method not in VALID_METHODS:
        raise ValueError("method must be text, visual, or hybrid")

    for name, value in (("retrieval_k", retrieval_k), ("final_k", final_k)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    if final_k > retrieval_k:
        raise ValueError("final_k cannot exceed retrieval_k")


def validate_corpus_rows(rows):
    """Validate fields required for stable evidence-level retrieval output."""
    if not rows:
        raise ValueError("Corpus is empty")

    seen = set()
    errors = []

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"Corpus row {index} must be an object")
            continue

        evidence_id = str(row.get("evidence_id", "")).strip()
        if not evidence_id:
            errors.append(f"Corpus row {index} has an empty/missing evidence_id")
        elif evidence_id in seen:
            errors.append(f"Duplicate evidence_id in corpus: {evidence_id}")
        else:
            seen.add(evidence_id)

        for field in ("page_number", "document_id"):
            if field not in row or str(row[field]).strip() == "":
                errors.append(f"Corpus row {index} has an empty/missing {field}")

    if errors:
        preview = "; ".join(errors[:10])
        if len(errors) > 10:
            preview += f"; ... ({len(errors)} total errors)"
        raise ValueError("Invalid corpus: " + preview)

    return seen


def validate_question_table(questions):
    """Check the minimum columns and non-empty identifiers/text."""
    required = {"qid", "question"}
    missing = sorted(required - set(questions.columns))
    if missing:
        raise ValueError("Questions file missing required columns: " + ", ".join(missing))

    if questions.empty:
        raise ValueError("Questions file is empty")

    for field in ("qid", "question"):
        empty = questions[field].astype(str).str.strip().eq("")
        if empty.any():
            raise ValueError(
                f"Questions file contains {int(empty.sum())} empty {field} value(s)"
            )


def run(
    corpus_path,
    questions_path,
    method="text",
    top_k=10,
    output_path="out/run.jsonl",
    retrieval_k=None,
    final_k=None,
):
    import pandas as pd

    # Backward compatibility with previous calls.
    if retrieval_k is None:
        retrieval_k = top_k
    if final_k is None:
        final_k = top_k

    validate_retrieval_config(method, retrieval_k, final_k)

    rows = read_jsonl(corpus_path)
    validate_corpus_rows(rows)

    questions = pd.read_csv(questions_path, dtype=str).fillna("")
    validate_question_table(questions)

    text_ret = (
        TextRetriever(rows)
        if method in ("text", "hybrid")
        else None
    )
    visual_ret = (
        ClipPageRetriever(rows)
        if method in ("visual", "hybrid")
        else None
    )

    outputs = []
    for _, qrow in questions.iterrows():
        qid = str(qrow["qid"]).strip()
        query = str(qrow["question"]).strip()

        t = text_ret.search(query, retrieval_k) if text_ret else []
        v = visual_ret.search(query, retrieval_k) if visual_ret else []

        if method == "text":
            ranked = t[:final_k]
        elif method == "visual":
            ranked = v[:final_k]
        else:
            ranked = rrf_fuse(t, v, k=60, top_k=final_k)

        result_rows = []
        for index, score in ranked:
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError(f"Retriever returned invalid corpus index: {index!r}")
            if index < 0 or index >= len(rows):
                raise ValueError(f"Retriever returned out-of-range corpus index: {index}")
            row = rows[index]
            result_rows.append({
                "evidence_id": row["evidence_id"],
                "score": float(score),
                "page_number": row["page_number"],
                "document_id": row["document_id"],
            })

        outputs.append({
            "qid": qid,
            "method": method,
            "results": result_rows,
        })

    write_jsonl(output_path, outputs)

    print(f"Wrote {len(outputs)} query runs to {output_path}")
    print(f"Method: {method}")
    print(f"Retrieval depth: {retrieval_k}")
    print(f"Final output depth: {final_k}")
