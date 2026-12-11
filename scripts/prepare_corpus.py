import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mmrag.ingest import ingest_pdf_dir

p = argparse.ArgumentParser()
p.add_argument("--input", default="data/corpus")
p.add_argument("--output", default="data/processed")
p.add_argument("--dpi", type=int, default=120)
a = p.parse_args()
ingest_pdf_dir(a.input, a.output, a.dpi)
