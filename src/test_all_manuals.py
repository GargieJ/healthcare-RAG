
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
MANUALS_DIR = BASE_DIR / "data" / "manuals"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True
)

pdf_files = sorted(
    MANUALS_DIR.glob("*.pdf"),
    key=lambda p: int(p.stem.replace("Philips", ""))
)

total_pages = 0
total_empty_pages = 0
total_chunks = 0

print(f"{'FILE':<16} {'PAGES':>7} {'EMPTY':>7} {'CHUNKS':>8}")
print("-" * 45)

for pdf_path in pdf_files:
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    total_pages += len(pages)

    empty_pages = sum(
        not page.page_content.strip()
        for page in pages
    )

    total_empty_pages += empty_pages

    # Exclude pages with no extractable text.
    non_empty_pages = [
        page for page in pages
        if page.page_content.strip()
    ]

    chunks = splitter.split_documents(non_empty_pages)

    total_chunks += len(chunks)

    print(
        f"{pdf_path.name:<16} "
        f"{len(pages):>7} "
        f"{empty_pages:>7} "
        f"{len(chunks):>8}"
    )

print("-" * 45)
print("TOTAL PAGES:", total_pages)
print("EMPTY PAGES:", total_empty_pages)
print("INDEXABLE PAGES:", total_pages - total_empty_pages)
print("TOTAL CHUNKS:", total_chunks)
