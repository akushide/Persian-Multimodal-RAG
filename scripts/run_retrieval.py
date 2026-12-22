import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmrag.pipeline import run, validate_retrieval_config


p = argparse.ArgumentParser(
    description="Run Text, Visual, or Hybrid RAG retrieval."
)
p.add_argument("--questions", required=True)
p.add_argument("--corpus", default="data/processed/pages.jsonl")
p.add_argument(
    "--method",
    choices=["text", "visual", "hybrid"],
    required=True,
)
# Legacy option retained for backward compatibility.
p.add_argument("--top-k", type=int, default=None)
p.add_argument("--retrieval-k", type=int, default=None)
p.add_argument("--final-k", type=int, default=None)
p.add_argument("--output", default=None)

a = p.parse_args()

retrieval_k = a.retrieval_k
final_k = a.final_k

if a.top_k is not None:
    if retrieval_k is None:
        retrieval_k = a.top_k
    if final_k is None:
        final_k = a.top_k

if retrieval_k is None:
    retrieval_k = 10
if final_k is None:
    final_k = 10

try:
    validate_retrieval_config(a.method, retrieval_k, final_k)
except ValueError as exc:
    p.error(str(exc))

out_path = a.output or f"out/{a.method}_run.jsonl"

run(
    corpus_path=a.corpus,
    questions_path=a.questions,
    method=a.method,
    top_k=final_k,
    output_path=out_path,
    retrieval_k=retrieval_k,
    final_k=final_k,
)
