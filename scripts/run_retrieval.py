import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mmrag.pipeline import run

p = argparse.ArgumentParser()
p.add_argument("--questions", required=True)
p.add_argument("--corpus", default="data/processed/pages.jsonl")
p.add_argument("--method", choices=["text", "visual", "hybrid"], required=True)
p.add_argument("--top-k", type=int, default=10)
p.add_argument("--output", default=None)
a = p.parse_args()
out = a.output or f"out/{a.method}_run.jsonl"
run(a.corpus, a.questions, a.method, a.top_k, out)
