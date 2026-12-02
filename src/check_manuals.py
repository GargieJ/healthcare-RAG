
from pathlib import Path
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent
MANUALS_DIR = BASE_DIR / "data" / "manuals"

files = sorted(
    MANUALS_DIR.glob("*.pdf"),
    key=lambda p: int(p.stem.replace("Philips", ""))
)

print(f"{'FILE':<16} {'PAGES':>7} {'EMPTY':>7} {'TOTAL CHARS':>14}")
print("-" * 50)

for pdf_path in files:
    reader = PdfReader(str(pdf_path))

    texts = [
        page.extract_text() or ""
        for page in reader.pages
    ]

    empty_pages = sum(not text.strip() for text in texts)
    total_chars = sum(len(text) for text in texts)

    print(
        f"{pdf_path.name:<16} "
        f"{len(reader.pages):>7} "
        f"{empty_pages:>7} "
        f"{total_chars:>14}"
    )

print("\nPDF extraction check completed.")
