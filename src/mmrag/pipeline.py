from .common import read_jsonl, write_jsonl
from .retrievers import TextRetriever, ClipPageRetriever, rrf_fuse

def run(corpus_path, questions_path, method="text", top_k=10, output_path="out/run.jsonl"):
    import pandas as pd
    rows = read_jsonl(corpus_path)
    questions = pd.read_csv(questions_path).fillna("")
    text_ret = TextRetriever(rows) if method in ("text", "hybrid") else None
    visual_ret = ClipPageRetriever(rows) if method in ("visual", "hybrid") else None
    outputs = []
    for _, qrow in questions.iterrows():
        qid, query = str(qrow["qid"]), str(qrow["question"])
        t = text_ret.search(query, top_k) if text_ret else []
        v = visual_ret.search(query, top_k) if visual_ret else []
        if method == "text":
            ranked = t
        elif method == "visual":
            ranked = v
        elif method == "hybrid":
            ranked = rrf_fuse(t, v, top_k=top_k)
        else:
            raise ValueError("method must be text, visual, or hybrid")
        outputs.append({
            "qid": qid,
            "method": method,
            "results": [
                {"evidence_id": rows[i]["evidence_id"], "score": float(s),
                 "page_number": rows[i]["page_number"], "document_id": rows[i]["document_id"]}
                for i, s in ranked
            ]
        })
    write_jsonl(output_path, outputs)
    print(f"Wrote {len(outputs)} query runs to {output_path}")
