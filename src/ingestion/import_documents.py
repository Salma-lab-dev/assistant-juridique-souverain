"""
BF1 - Import des documents juridiques bruts.

Extrait le texte du PDF page par page (on garde la notion de page,
utile pour retrouver la référence légale / le numéro de Bulletin Officiel
plus tard, et pour déboguer si un article est mal découpé).

Usage:
    python src/ingestion/import_documents.py
"""
import json
from pathlib import Path

import pdfplumber

RAW_PDF = Path("data/raw/code-du-travail.pdf")
OUTPUT = Path("data/processed/code_du_travail_pages.json")

def extract_pages(pdf_path: Path) -> list[dict]:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            pages.append({"page_number": i + 1, "text": text})
    return pages


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pages = extract_pages(RAW_PDF)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)
    print(f"{len(pages)} pages extraites -> {OUTPUT}")


if __name__ == "__main__":
    main()