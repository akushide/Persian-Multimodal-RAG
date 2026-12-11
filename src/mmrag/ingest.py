from pathlib import Path
import fitz
from .common import write_jsonl

def ingest_pdf_dir(input_dir, output_dir, dpi=120):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    image_dir = output_dir / "page_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pdf_path in sorted(input_dir.glob("*.pdf")):
        doc_id = pdf_path.stem
        pdf = fitz.open(pdf_path)
        for page_index, page in enumerate(pdf):
            page_no = page_index + 1
            evidence_id = f"{doc_id}:p{page_no:04d}"
            pix = page.get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72), alpha=False)
            image_path = image_dir / f"{doc_id}_p{page_no:04d}.png"
            pix.save(image_path)
            rows.append({
                "evidence_id": evidence_id,
                "document_id": doc_id,
                "source_file": pdf_path.name,
                "page_number": page_no,
                "text": page.get_text("text"),
                "image_path": str(image_path.as_posix()),
                "domain": "unspecified",
                "document_version": "",
                "effective_date": ""
            })
        pdf.close()
    write_jsonl(output_dir / "pages.jsonl", rows)
    print(f"Extracted {len(rows)} pages into {output_dir / 'pages.jsonl'}")
