"""Test: describe selected page images with a Groq vision model (needs GROQ_API_KEY)."""
import argparse, base64, json, os, sys, time
from pathlib import Path
import requests

MODEL = "qwen/qwen3.8-27b"
URL = "https://api.groq.com/openai/v1/chat/completions"
PROMPT = """This is one page of a Persian building regulation.
Write in Persian. Transcribe every table as a Markdown table, keeping all values, units and footnotes.
For every figure or chart, give its number, title, labels and what it shows, in the order shown.
Also list the headings and clause numbers. Do not explain or add anything that is not on the page.
Write [ناخوانا] where you cannot read something. Never guess a number."""

p = argparse.ArgumentParser()
p.add_argument("--corpus", default="data/processed/pages.jsonl")
p.add_argument("--pages", default="61,62,63,64,72,83,84,98,99,100")
p.add_argument("--output", default="out/groq_pages.jsonl")
p.add_argument("--pdf", help="re-render pages from this PDF instead of using saved images")
p.add_argument("--dpi", type=int, default=220)
p.add_argument("--reasoning", action="store_true", help="leave model reasoning on")
a = p.parse_args()

key = os.environ.get("GROQ_API_KEY")
if not key:
    sys.exit("Set GROQ_API_KEY first.")
wanted = [int(x) for x in a.pages.split(",")]
with open(a.corpus, encoding="utf-8") as f:
    rows = {r["page_number"]: r for r in map(json.loads, filter(str.strip, f))}

out = Path(a.output)
out.parent.mkdir(parents=True, exist_ok=True)
done = {}
if out.exists():
    done = {r["page_number"]: r for r in map(json.loads, filter(str.strip, out.read_text(encoding="utf-8").splitlines()))}

def ask(image_path):
    data = base64.b64encode(Path(image_path).read_bytes()).decode()
    body = {"model": MODEL, "temperature": 0, "max_completion_tokens": 3000, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}]}]}
    if a.reasoning:
        body.pop("reasoning_effort")
        body["max_completion_tokens"] = 5000
    for attempt in range(6):
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
        if r.status_code == 400 and "reasoning_effort" in r.text and "reasoning_effort" in body:
            del body["reasoning_effort"]
            continue
        if r.status_code == 429 or r.status_code >= 500:
            wait = float(r.headers.get("retry-after", 60))
            if wait > 600:
                sys.exit(f"Daily limit reached. Run again in about {wait / 3600:.1f} hours.")
            print(f"  waiting {wait:.0f} s ...")
            time.sleep(wait + 1)
            continue
        if not r.ok:
            sys.exit(f"Error {r.status_code}: {r.text[:500]}")
        choice = r.json()["choices"][0]
        text = choice["message"]["content"] or ""
        return text.split("</think>")[-1].strip(), choice["finish_reason"]
    sys.exit("Still failing after several attempts. Try again later.")

for n in wanted:
    if n in done:
        continue
    if n not in rows:
        print("Page not found:", n)
        continue
    print("Page", n)
    image = rows[n]["image_path"]
    if a.pdf:
        import pymupdf
        image = out.parent / f"groq_page_{n}_{a.dpi}dpi.png"
        with pymupdf.open(a.pdf) as doc:
            doc[n - 1].get_pixmap(dpi=a.dpi).save(image)
        if image.stat().st_size > 2_900_000:
            sys.exit(f"{image} is too large to send; use a lower --dpi.")
    text, reason = ask(image)
    done[n] = {"page_number": n, "evidence_id": rows[n]["evidence_id"], "model": MODEL,
               "finish_reason": reason, "description": text}
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(done[n], ensure_ascii=False) + "\n")
    if reason == "length":
        print("  warning: the answer was cut off")
    time.sleep(30)

review = out.with_suffix(".md")
review.write_text("\n\n".join(f"# Page {n}\n\n{done[n]['description']}" for n in wanted if n in done),
                  encoding="utf-8-sig")
print("Review file:", review)
